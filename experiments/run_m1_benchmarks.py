"""Round 2 M1: Authoritative Quality, Exactness, 13-Task RULER, Post-Fork QA,
Long-Document Perplexity, and Real-Model Track T2 Anti-Swamping Benchmarks.

Sub-modes (`--mode`):
- `logit_audit`: Forced-trajectory logit comparison verifying
  `max_logit_rel_err_vs_pllm < 0.005` (0.5%) and error vs `official_seq` FP32 oracle.
- `ruler13`: All 13 official RULER task builders with exact token budgeting,
  STRICTLY independent greedy generation (zero teacher forcing), exact accuracy,
  and 95% bootstrap CIs.
- `post_fork_qa`: Shared prefix -> fork -> k in {1, 2, 4} post-fork committed chunks
  with unique facts -> paired QA comparing `static`, `prefix_only_ttt`, and full TTT.
- `longbench_or_ppl`: Chunk-by-chunk long-document perplexity (PG-19 / WikiText-103
  with deterministic fallback) and optional QA subset.
- `t2_antiswamp`: Real-model Track T2 (`clip_norm=1e-5`) anti-swamping & logit audit.
- `all`: Run all sub-modes sequentially within `--max-batch-seconds` / `--wall-budget-s`.

Collects full L1–L4 logs (`records.jsonl`, `generations.jsonl.gz`,
`step_traces.jsonl.gz`, `meta.json`) with per-record `fsync` and `--resume`.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import random
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    append_jsonl,
    append_jsonl_gz,
    clear_cuda_memory,
    collect_run_metadata,
    detect_degeneration,
    get_peak_vram_mb,
    load_completed_keys,
    write_json,
)
from r2_utils import (  # noqa: E402
    EMBEDDED_CORPUS_PARAGRAPHS,
    WallBudget,
    bootstrap_ci,
    clone_config,
    dtype_from_str,
    extract_actual_path,
    is_oom_error,
    load_long_docs,
    load_qa_pool,
    load_shared_llama,
    load_shared_qwen3,
    parse_float_list,
    parse_int_list,
    parse_optional_int_list,
    parse_str_list,
    rel_err_stats,
    release_model_obj,
)

from dualpage import (  # noqa: E402
    DualPageConfig,
    LlamaTTTNTPDualPageEngine,
    Qwen3DualPageEngine,
    get_kernel_telemetry,
)


ALL_RULER13_TASKS: Tuple[str, ...] = (
    "niah_single_1",
    "niah_single_2",
    "niah_single_3",
    "niah_multikey_1",
    "niah_multikey_2",
    "niah_multikey_3",
    "niah_multivalue",
    "niah_multiquery",
    "vt",
    "cwe",
    "fwe",
    "qa_1",
    "qa_2",
)

L4_HARD_RULER_TASKS: Tuple[str, ...] = (
    "niah_multikey_2",
    "niah_multikey_3",
    "niah_multivalue",
    "niah_multiquery",
    "vt",
    "cwe",
    "qa_2",
)

RULER_WORDS: List[str] = [
    "amber", "anchor", "apple", "atlas", "badge", "basin", "beacon", "birch",
    "boulder", "bridge", "canyon", "cargo", "cedar", "cipher", "citadel", "cloud",
    "cobalt", "comet", "compass", "copper", "coral", "crane", "crest", "crystal",
    "dagger", "delta", "desert", "drift", "ember", "falcon", "ferry", "flint",
    "forest", "forge", "fossil", "frost", "garden", "glacier", "granite", "grove",
    "harbor", "haven", "hawk", "horizon", "island", "ivory", "jasper", "kernel",
    "lagoon", "lantern", "laurel", "ledger", "linden", "lotus", "magnet", "marble",
    "meadow", "mercury", "meteor", "mirror", "monolith", "nebula", "nickel", "oasis",
    "ochre", "olive", "onyx", "orchid", "origin", "osprey", "paddle", "pebble",
    "pelican", "petal", "pillar", "pine", "planet", "plaza", "pollen", "portal",
    "prairie", "prism", "pulsar", "quartz", "quiver", "radar", "raven", "reef",
    "relic", "ridge", "ripple", "river", "rocket", "saffron", "sail", "salmon",
    "sandal", "saturn", "scarab", "sierra", "signal", "silver", "slate", "sparrow",
    "spire", "spruce", "summit", "symbol", "temple", "thistle", "timber", "topaz",
    "tower", "trail", "tundra", "tunnel", "valley", "vector", "velvet", "vertex",
    "vessel", "violet", "voyage", "walnut", "willow", "window", "winter", "zephyr",
]

FILLER_SENTENCE = (
    "The grass is green. The sky is blue. The sun is yellow. Here we go. "
    "There and back again. Distributed systems study memory bandwidth and caching. "
)


def _det_uuid(rng: random.Random) -> str:
    return str(uuid.UUID(int=rng.getrandbits(128), version=4))


def _slice_token_pool(pool: Sequence[int], length: int, offset: int = 0) -> List[int]:
    """Return `length` tokens from `pool` starting at `offset`, wrapping only if needed."""
    if length <= 0:
        return []
    n = len(pool)
    if n == 0:
        return []
    start = int(offset) % n
    if length <= n - start:
        return list(pool[start : start + length])
    tail = list(pool[start:])
    rem = length - len(tail)
    reps = (rem // n) + 2
    return (tail + list(pool) * reps)[:length]


def _tokenize_prose_docs(tokenizer: Any, docs: Sequence[Dict[str, str]]) -> List[int]:
    """Tokenize loaded English prose documents once into a single flat token pool."""
    toks: List[int] = []
    sep = list(tokenizer.encode("\n\n", add_special_tokens=False))
    for i, d in enumerate(docs):
        if i > 0 and sep:
            toks.extend(sep)
        toks.extend(tokenizer.encode(d.get("text", ""), add_special_tokens=False))
    return toks


def _insert_needles_exact(
    tokenizer: Any,
    prompt_len: int,
    needles: Sequence[Tuple[str, float]],
    question_text: str,
    filler_text: str = FILLER_SENTENCE,
    *,
    filler_token_pool: Optional[Sequence[int]] = None,
    pool_offset: int = 0,
    required_substrings: Sequence[str] = (),
) -> Tuple[torch.Tensor, int]:
    """Token-budgeted prompt builder guaranteeing zero truncation & exact needle placement.

    Returns `(full_ids_1d, query_start_idx)` where `full_ids_1d[query_start_idx:]` is `question_text`.
    When `filler_token_pool` is provided and non-empty, draws non-repeating tokens starting at
    `pool_offset` (wrapping modulo only if `filler_budget` exceeds the entire pool).
    """
    bos_id = getattr(tokenizer, "bos_token_id", None)
    prefix_ids: List[int] = [int(bos_id)] if bos_id is not None else []
    question_ids: List[int] = list(tokenizer.encode(question_text, add_special_tokens=False))
    needle_token_lists: List[Tuple[List[int], float]] = [
        (list(tokenizer.encode(txt, add_special_tokens=False)), float(depth))
        for txt, depth in needles
    ]
    total_needle_toks = sum(len(ids) for ids, _ in needle_token_lists)
    filler_budget = int(prompt_len) - len(prefix_ids) - total_needle_toks - len(question_ids)

    if filler_budget < 0:
        raise ValueError(
            f"prompt_len={prompt_len} too small for prefix({len(prefix_ids)}) + "
            f"needles({total_needle_toks}) + question({len(question_ids)})"
        )

    if filler_token_pool:
        filler_pool = _slice_token_pool(filler_token_pool, filler_budget, offset=pool_offset)
    else:
        unit_ids: List[int] = list(tokenizer.encode(filler_text, add_special_tokens=False))
        if not unit_ids:
            raise ValueError("Tokenizer returned empty filler IDs.")
        reps = (filler_budget // len(unit_ids)) + 2
        filler_pool = (unit_ids * reps)[:filler_budget]

    # Sort needles by fractional insertion depth in filler_pool
    ordered = sorted(needle_token_lists, key=lambda x: x[1])
    parts: List[int] = list(prefix_ids)
    prev_pos = 0
    for n_ids, depth in ordered:
        ins_pos = max(prev_pos, min(filler_budget, int(round(filler_budget * depth))))
        parts.extend(filler_pool[prev_pos:ins_pos])
        parts.extend(n_ids)
        prev_pos = ins_pos
    parts.extend(filler_pool[prev_pos:])
    query_start_idx = len(parts)
    parts.extend(question_ids)

    assert len(parts) == prompt_len, f"Expected prompt_len={prompt_len}, got {len(parts)}"
    decoded = tokenizer.decode(parts, skip_special_tokens=True)
    tail = decoded.rstrip()
    assert tail.endswith("Answer:") or tail.endswith(question_text.strip()[-12:]), (
        f"Question suffix truncated! Tail={tail[-80:]!r}"
    )
    for sub in required_substrings:
        assert sub in decoded, f"Required needle substring missing: {sub!r}"

    return torch.tensor(parts, dtype=torch.long), query_start_idx


def _make_word_key(rng: random.Random, used: set[str]) -> str:
    for _ in range(500):
        k = f"{rng.choice(RULER_WORDS)}-{rng.choice(RULER_WORDS)}"
        if k not in used:
            used.add(k)
            return k
    k = f"{rng.choice(RULER_WORDS)}-{rng.randint(1000, 999999)}"
    used.add(k)
    return k


def _build_unique_kv_distractor_pool(
    tokenizer: Any,
    rng: random.Random,
    target_tokens: int,
    *,
    kind: str,
    used_keys: set[str],
) -> List[int]:
    """Generate unique distractor magic-number or UUID-to-UUID needle lines covering target_tokens."""
    chunks: List[str] = []
    toks: List[int] = []
    while len(toks) < target_tokens:
        chunks.clear()
        for _ in range(32):
            if kind == "num":
                k = _make_word_key(rng, used_keys)
                v = str(rng.randint(1000000, 9999999))
                chunks.append(f"\nOne of the special magic numbers for {k} is: {v}.\n")
            else:
                u1 = _det_uuid(rng)
                u2 = _det_uuid(rng)
                while u1 in used_keys:
                    u1 = _det_uuid(rng)
                used_keys.add(u1)
                chunks.append(f"\nOne of the special magic uuids for {u1} is: {u2}.\n")
        toks.extend(tokenizer.encode("".join(chunks), add_special_tokens=False))
    return toks


def _build_qa_distractor_pool(
    tokenizer: Any,
    target_tokens: int,
    pool: Sequence[Dict[str, str]],
    *,
    gold_ctx: str,
    start_idx: int,
    prose_token_pool: Sequence[int],
    pool_offset: int,
) -> List[int]:
    """Build distractor Wikipedia paragraphs excluding the gold context, falling back to prose."""
    toks: List[int] = []
    seen_ctx: set[str] = {gold_ctx[:160]}
    if pool:
        n = len(pool)
        doc_num = 1
        for step in range(n):
            item = pool[(start_idx + step) % n]
            ctx = str(item.get("context", "")).strip()
            if not ctx:
                continue
            sig = ctx[:160]
            if sig in seen_ctx:
                continue
            seen_ctx.add(sig)
            toks.extend(tokenizer.encode(f"\nDocument {doc_num}: {ctx}\n", add_special_tokens=False))
            doc_num += 1
            if len(toks) >= target_tokens:
                break
    if len(toks) < target_tokens and prose_token_pool:
        need = target_tokens - len(toks)
        toks.extend(_slice_token_pool(prose_token_pool, need, offset=pool_offset))
    return toks


def _build_word_haystack_pool(
    tokenizer: Any,
    rng: random.Random,
    target_tokens: int,
    *,
    kind: str,
    exclude_words: set[str],
) -> List[int]:
    """Generate diverse random/Zipfian word lists (keeping distractor frequencies below targets)."""
    toks: List[int] = []
    used_words: set[str] = set(exclude_words)
    line_idx = 0
    while len(toks) < target_tokens:
        lines: List[str] = []
        for _ in range(16):
            words: List[str] = []
            for _w in range(12):
                if kind == "cwe":
                    # Unique suffixed tokens prevent background words from exceeding target frequency
                    cand = f"{rng.choice(RULER_WORDS)}{rng.randint(10, 9999)}"
                    if cand in used_words:
                        cand = f"{rng.choice(RULER_WORDS)}{line_idx}_{len(words)}"
                    used_words.add(cand)
                    words.append(cand)
                else:
                    cand = f"cw{rng.randint(1000, 999999)}"
                    if cand in used_words:
                        cand = f"cw{1000000 + line_idx * 16 + len(words)}"
                    used_words.add(cand)
                    words.append(cand)
            prefix = "OTHER" if kind == "cwe" else "CODE"
            lines.append(f"\n{prefix}: {' '.join(words)}.\n")
            line_idx += 1
        toks.extend(tokenizer.encode("".join(lines), add_special_tokens=False))
    return toks


def build_ruler13_sample(
    task: str,
    tokenizer: Any,
    prompt_len: int,
    sample_idx: int,
    *,
    squad_pool: Sequence[Dict[str, str]] = (),
    hotpot_pool: Sequence[Dict[str, str]] = (),
    prose_token_pool: Sequence[int] = (),
    seed: int = 2026,
) -> Dict[str, Any]:
    """Build one exact-length sample for any of the 13 official RULER tasks."""
    if task not in ALL_RULER13_TASKS:
        raise ValueError(f"Unknown RULER task {task!r}; valid={ALL_RULER13_TASKS}")
    rng = random.Random(seed * 100003 + ALL_RULER13_TASKS.index(task) * 1009 + sample_idx * 37)
    used_keys: set[str] = set()
    compact = prompt_len < 1536

    # Pick depth deterministically across sample_idx
    depth_base = [0.15, 0.40, 0.65, 0.85][sample_idx % 4]
    filler_pool: Optional[Sequence[int]] = None
    pool_offset = sample_idx * 4099

    if task == "niah_single_1":
        # Faithful to official RULER: repeated FILLER_SENTENCE haystack
        key = _make_word_key(rng, used_keys)
        val = str(rng.randint(100000, 999999))
        needles = [(f"\nOne of the special magic numbers for {key} is: {val}.\n", depth_base)]
        q = f"\nQuestion: What is the special magic number for {key} mentioned in the provided text? Answer:"
        expected = [val]
        req = [key, val]
    elif task == "niah_single_2":
        key = _make_word_key(rng, used_keys)
        val = str(rng.randint(1000000, 9999999))
        needles = [(f"\nOne of the special magic numbers for {key} is: {val}.\n", depth_base)]
        q = f"\nQuestion: What is the special magic number for {key}? Answer:"
        expected = [val]
        req = [key, val]
        filler_pool = prose_token_pool or None
    elif task == "niah_single_3":
        key = _make_word_key(rng, used_keys)
        val = _det_uuid(rng)
        needles = [(f"\nOne of the special magic uuids for {key} is: {val}.\n", depth_base)]
        q = f"\nQuestion: What is the special magic uuid for {key}? Answer:"
        expected = [val]
        req = [key, val]
        filler_pool = prose_token_pool or None
    elif task == "niah_multikey_1":
        n_keys = 2 if compact else 4
        pairs = [(_make_word_key(rng, used_keys), str(rng.randint(100000, 999999))) for _ in range(n_keys)]
        target_idx = sample_idx % n_keys
        depths = [round(0.1 + 0.8 * (i + 0.5) / n_keys, 3) for i in range(n_keys)]
        needles = [(f"\nOne of the special magic numbers for {k} is: {v}.\n", d) for (k, v), d in zip(pairs, depths)]
        tk, tv = pairs[target_idx]
        q = f"\nQuestion: What is the special magic number for {tk}? Answer:"
        expected = [tv]
        req = [tk, tv]
        filler_pool = prose_token_pool or None
    elif task == "niah_multikey_2":
        tk = _make_word_key(rng, used_keys)
        tv = str(rng.randint(1000000, 9999999))
        needles = [(f"\nOne of the special magic numbers for {tk} is: {tv}.\n", depth_base)]
        q = f"\nQuestion: What is the special magic number for {tk}? Answer:"
        expected = [tv]
        req = [tk, tv]
        filler_pool = _build_unique_kv_distractor_pool(
            tokenizer, rng, prompt_len, kind="num", used_keys=used_keys
        )
        pool_offset = 0
    elif task == "niah_multikey_3":
        tk = _det_uuid(rng)
        tv = _det_uuid(rng)
        used_keys.add(tk)
        needles = [(f"\nOne of the special magic uuids for {tk} is: {tv}.\n", depth_base)]
        q = f"\nQuestion: What is the special magic uuid for {tk}? Answer:"
        expected = [tv]
        req = [tk, tv]
        filler_pool = _build_unique_kv_distractor_pool(
            tokenizer, rng, prompt_len, kind="uuid", used_keys=used_keys
        )
        pool_offset = 0
    elif task == "niah_multivalue":
        key = _make_word_key(rng, used_keys)
        n_vals = 2 if compact else 4
        vals = [str(rng.randint(100000, 999999)) for _ in range(n_vals)]
        depths = [round(0.12 + 0.76 * i / max(1, n_vals - 1), 3) for i in range(n_vals)]
        needles = [(f"\nOne of the special magic numbers for {key} is: {v}.\n", d) for v, d in zip(vals, depths)]
        q = f"\nQuestion: What are all the special magic numbers for {key} mentioned in the text? Answer:"
        expected = vals
        req = [key] + vals
        filler_pool = prose_token_pool or None
    elif task == "niah_multiquery":
        n_q = 2 if compact else 4
        pairs = [(_make_word_key(rng, used_keys), str(rng.randint(100000, 999999))) for _ in range(n_q)]
        depths = [round(0.12 + 0.76 * i / max(1, n_q - 1), 3) for i in range(n_q)]
        needles = [(f"\nOne of the special magic numbers for {k} is: {v}.\n", d) for (k, v), d in zip(pairs, depths)]
        k_str = ", ".join(k for k, _ in pairs)
        q = f"\nQuestion: What are all the special magic numbers for {k_str}? Answer:"
        expected = [v for _, v in pairs]
        req = [k for k, _ in pairs] + [v for _, v in pairs]
        filler_pool = prose_token_pool or None
    elif task == "vt":
        chain_len = 2 if compact else 5
        val = str(rng.randint(10000, 99999))
        var_names = [f"V{i}" for i in range(chain_len)]
        needles = [(f"\nVAR {var_names[0]} = {val}\n", 0.1)]
        for i in range(1, chain_len):
            d = round(0.1 + 0.8 * i / chain_len, 3)
            needles.append((f"\nVAR {var_names[i]} = VAR {var_names[i - 1]}\n", d))
        q = f"\nQuestion: Find all variables assigned the value {val}. Answer:"
        expected = var_names
        req = [val, var_names[0], var_names[-1]]
        filler_pool = prose_token_pool or None
    elif task == "cwe":
        n_common = 3 if compact else 10
        pool = list(RULER_WORDS)
        rng.shuffle(pool)
        common_words = pool[:n_common]
        rare_words = pool[n_common : n_common + (6 if compact else 30)]
        needles = []
        reps = 3 if compact else 10
        for r in range(reps):
            d = round(0.05 + 0.88 * r / max(1, reps), 3)
            line = " ".join(common_words)
            needles.append((f"\nWORDS: {line}.\n", d))
        if rare_words:
            needles.append((f"\nOTHER: {' '.join(rare_words)}.\n", 0.5))
        q = f"\nQuestion: List the {n_common} most common words in the WORDS lines. Answer:"
        expected = common_words
        req = common_words[:3]
        filler_pool = _build_word_haystack_pool(
            tokenizer, rng, prompt_len, kind="cwe", exclude_words=set(common_words) | set(rare_words)
        )
        pool_offset = 0
    elif task == "fwe":
        n_top = 2 if compact else 3
        pool = [f"cw{rng.randint(100, 999)}" for _ in range(12 if compact else 20)]
        top_words = pool[:n_top]
        tail_words = pool[n_top:]
        needles = []
        top_reps = 4 if compact else 12
        for r in range(top_reps):
            d = round(0.05 + 0.88 * r / max(1, top_reps), 3)
            needles.append((f"\nCODE: {' '.join(top_words)}.\n", d))
        if tail_words:
            needles.append((f"\nCODE: {' '.join(tail_words)}.\n", 0.45))
        q = f"\nQuestion: What are the {n_top} most frequent coded words in the CODE lines? Answer:"
        expected = top_words
        req = top_words
        filler_pool = _build_word_haystack_pool(
            tokenizer, rng, prompt_len, kind="fwe", exclude_words=set(pool)
        )
        pool_offset = 0
    elif task == "qa_1":
        item = squad_pool[sample_idx % len(squad_pool)] if squad_pool else {
            "context": "Dr. Elena Alvarez directed the Aurora observatory in 1998.",
            "question": "Who directed the Aurora observatory?",
            "answer": "Elena Alvarez",
        }
        ctx = item["context"] if not compact else item["context"][:160]
        needles = [(f"\nDocument: {ctx}\n", depth_base)]
        q = f"\nQuestion: {item['question']} Answer:"
        expected = [item["answer"]]
        req = [item["answer"]] if item["answer"] in ctx else []
        filler_pool = _build_qa_distractor_pool(
            tokenizer, prompt_len, squad_pool,
            gold_ctx=item["context"], start_idx=sample_idx + 1,
            prose_token_pool=prose_token_pool, pool_offset=pool_offset,
        ) or None
        pool_offset = 0
    else:  # qa_2
        item = hotpot_pool[sample_idx % len(hotpot_pool)] if hotpot_pool else {
            "context": "Helios Robotics built carts powered at station Delta-7 in Rotterdam.",
            "question": "Which charging station powers the Helios carts?",
            "answer": "Delta-7",
        }
        ctx = item["context"] if not compact else item["context"][:180]
        needles = [(f"\nDocument: {ctx}\n", depth_base)]
        q = f"\nQuestion: {item['question']} Answer:"
        expected = [item["answer"]]
        req = [item["answer"]] if item["answer"] in ctx else []
        filler_pool = _build_qa_distractor_pool(
            tokenizer, prompt_len, hotpot_pool,
            gold_ctx=item["context"], start_idx=sample_idx + 1,
            prose_token_pool=prose_token_pool, pool_offset=pool_offset,
        ) or None
        pool_offset = 0

    # Guard for tiny synthetic prompt lengths: trim QA context gracefully only if needed
    try:
        prompt_ids, q_start = _insert_needles_exact(
            tokenizer, prompt_len, needles, q,
            filler_token_pool=filler_pool, pool_offset=pool_offset,
            required_substrings=req,
        )
    except ValueError:
        if task in ("qa_1", "qa_2") and needles:
            txt0, d0 = needles[0]
            trimmed = txt0[: max(24, prompt_len // 2)]
            prompt_ids, q_start = _insert_needles_exact(
                tokenizer, prompt_len, [(trimmed, d0)], q,
                filler_token_pool=filler_pool, pool_offset=pool_offset,
                required_substrings=(),
            )
        else:
            raise

    return {
        "task": task,
        "sample_idx": sample_idx,
        "prompt_len": prompt_len,
        "depth_base": depth_base,
        "prompt_ids": prompt_ids,
        "query_start_idx": q_start,
        "question_text": q,
        "expected": expected,
        "haystack_mode": "official_ruler_diverse",
    }


def score_ruler_output(task: str, decoded: str, expected: Sequence[str]) -> Tuple[float, bool]:
    """Compute exact RULER recall/match score in [0, 1] and binary pass."""
    if not expected:
        return 0.0, False
    low = decoded.lower()
    hits = 0
    for exp in expected:
        e_low = exp.strip().lower()
        if not e_low:
            continue
        if task in ("niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1", "niah_multikey_2", "niah_multikey_3", "niah_multivalue", "niah_multiquery", "vt", "cwe", "fwe"):
            if e_low in low:
                hits += 1
        else:
            # QA tasks: exact substring or token overlap match
            if e_low in low:
                hits += 1
            else:
                e_toks = set(re.findall(r"\w+", e_low))
                d_toks = set(re.findall(r"\w+", low))
                if e_toks and (len(e_toks & d_toks) / float(len(e_toks))) >= 0.8:
                    hits += 1
    score = hits / float(len(expected))
    return round(score, 6), (score >= 0.999999)


def paired_bootstrap_ci(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, Any]:
    """Deterministic pure-Python paired percentile bootstrap CI for `mean(scores_a - scores_b)`."""
    if len(scores_a) != len(scores_b):
        raise ValueError(
            f"paired_bootstrap_ci requires equal lengths, got {len(scores_a)} vs {len(scores_b)}"
        )
    if n_boot <= 0:
        raise ValueError(f"n_boot must be positive, got {n_boot}")
    n = len(scores_a)
    if n == 0:
        return {
            "n_pairs": 0,
            "mean_a": 0.0,
            "mean_b": 0.0,
            "mean_diff": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "ci_excludes_zero": False,
            "n_boot": int(n_boot),
            "alpha": float(alpha),
            "seed": int(seed),
        }

    vals_a = [float(x) for x in scores_a]
    vals_b = [float(x) for x in scores_b]
    diffs = [a - b for a, b in zip(vals_a, vals_b)]
    inv_n = 1.0 / float(n)
    mean_a = sum(vals_a) * inv_n
    mean_b = sum(vals_b) * inv_n
    mean_diff = sum(diffs) * inv_n
    if n == 1:
        return {
            "n_pairs": 1,
            "mean_a": round(mean_a, 6),
            "mean_b": round(mean_b, 6),
            "mean_diff": round(mean_diff, 6),
            "ci_low": round(mean_diff, 6),
            "ci_high": round(mean_diff, 6),
            "ci_excludes_zero": bool(mean_diff != 0.0),
            "n_boot": int(n_boot),
            "alpha": float(alpha),
            "seed": int(seed),
        }

    rng = random.Random(seed)
    randrange = rng.randrange
    boot_means: List[float] = []
    for _ in range(int(n_boot)):
        s = 0.0
        for _ in range(n):
            s += diffs[randrange(n)]
        boot_means.append(s * inv_n)
    boot_means.sort()
    lo_idx = max(0, min(n_boot - 1, int(math.floor((alpha / 2.0) * (n_boot - 1)))))
    hi_idx = max(0, min(n_boot - 1, int(math.ceil((1.0 - alpha / 2.0) * (n_boot - 1)))))
    ci_low = boot_means[lo_idx]
    ci_high = boot_means[hi_idx]
    return {
        "n_pairs": n,
        "mean_a": round(mean_a, 6),
        "mean_b": round(mean_b, 6),
        "mean_diff": round(mean_diff, 6),
        "ci_low": round(ci_low, 6),
        "ci_high": round(ci_high, 6),
        "ci_excludes_zero": bool(ci_low > 0.0 or ci_high < 0.0),
        "n_boot": int(n_boot),
        "alpha": float(alpha),
        "seed": int(seed),
    }


def exact_mcnemar_pvalue(
    pass_a: Sequence[bool],
    pass_b: Sequence[bool],
) -> Dict[str, Any]:
    """Exact two-sided McNemar binomial test in log-space (overflow/underflow safe)."""
    if len(pass_a) != len(pass_b):
        raise ValueError(
            f"exact_mcnemar_pvalue requires equal lengths, got {len(pass_a)} vs {len(pass_b)}"
        )
    b_only = 0
    c_only = 0
    for a, bb in zip(pass_a, pass_b):
        ba = bool(a)
        bbb = bool(bb)
        if ba and not bbb:
            b_only += 1
        elif (not ba) and bbb:
            c_only += 1
    n_disc = b_only + c_only
    if n_disc == 0:
        p_val = 1.0
    else:
        k = min(b_only, c_only)
        log_n_fact = math.lgamma(n_disc + 1)
        log_half_n = n_disc * math.log(2.0)
        log_terms = [
            log_n_fact - math.lgamma(i + 1) - math.lgamma(n_disc - i + 1) - log_half_n
            for i in range(k + 1)
        ]
        m_log = max(log_terms)
        p_one = math.exp(m_log) * sum(math.exp(lt - m_log) for lt in log_terms)
        p_val = min(1.0, 2.0 * p_one)
    return {
        "n_pairs": len(pass_a),
        "b_a_only": b_only,
        "c_b_only": c_only,
        "n_discordant": n_disc,
        "p_value": round(p_val, 10),
    }


def _normalize_m1_key(key_fields: Sequence[str], vals: Sequence[Any]) -> Tuple[Any, ...]:
    out: List[Any] = []
    for k, v in zip(key_fields, vals):
        if k == "ttt_update_mode":
            out.append("chunk_sgd" if v is None else str(v))
        elif k == "select_hard_threshold":
            out.append(None if v is None else float(v))
        elif k == "select_top_k":
            out.append(None if v is None else int(v))
        else:
            out.append(v)
    return tuple(out)


def _load_m1_done_keys(path: Path, key_fields: Sequence[str]) -> set[Tuple[Any, ...]]:
    """Load completed JSONL keys with legacy normalization (e.g. missing ttt_update_mode -> chunk_sgd)."""
    raw = load_completed_keys(path, key_fields)
    return {_normalize_m1_key(key_fields, tup) for tup in raw}


def _compute_ruler_paired_stats(
    rec_path: Path,
    model_kind: str,
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute paired Bootstrap 95% CIs and exact McNemar p-values vs static and soft_select."""
    if not rec_path.exists():
        return {"model_kind": model_kind, "n_boot": int(n_boot), "seed": int(seed), "overall": {}, "by_prompt_len": {}}

    rows: List[Dict[str, Any]] = []
    with open(rec_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("status") == "ok" and row.get("model_kind") == model_kind and row.get("mode", "ruler13") == "ruler13":
                rows.append(row)

    by_var: Dict[str, Dict[Tuple[int, str, int], Tuple[float, bool]]] = {}
    soft_candidates: List[Tuple[int, str]] = []
    seen_soft: set[str] = set()
    all_plens: set[int] = set()

    for r in rows:
        var = str(r["variant"])
        plen = int(r["prompt_len"])
        all_plens.add(plen)
        pk = (plen, str(r["task"]), int(r["sample_idx"]))
        by_var.setdefault(var, {})[pk] = (float(r["accuracy"]), bool(r.get("exact_pass", float(r["accuracy"]) >= 0.999999)))
        is_soft = (
            var != "static"
            and r.get("select_top_k") is None
            and r.get("select_hard_threshold") is None
            and (
                var == "soft_select"
                or var.startswith("soft_select")
                or (model_kind == "qwen3_select_ttt" and (var == "dualpage" or var.startswith("dualpage_tau")))
            )
        )
        if is_soft and var not in seen_soft:
            seen_soft.add(var)
            # Prefer explicit soft_select, then tau=2.0, then others deterministically
            prio = 0 if var == "soft_select" else (1 if "tau2.0" in var else 2)
            soft_candidates.append((prio, var))

    soft_ref: Optional[str] = sorted(soft_candidates)[0][1] if soft_candidates else None
    refs: Dict[str, str] = {}
    if "static" in by_var:
        refs["vs_static"] = "static"
    if soft_ref is not None:
        refs["vs_soft_select"] = soft_ref

    def _pair_block(filter_plen: Optional[int]) -> Dict[str, Any]:
        block: Dict[str, Any] = {}
        for var in sorted(by_var.keys()):
            v_map = by_var[var]
            entry: Dict[str, Any] = {}
            for ref_label, ref_var in refs.items():
                if var == ref_var:
                    continue
                r_map = by_var[ref_var]
                common_keys = sorted(
                    k for k in (set(v_map.keys()) & set(r_map.keys()))
                    if (filter_plen is None or k[0] == filter_plen)
                )
                if not common_keys:
                    continue
                sa = [v_map[k][0] for k in common_keys]
                sb = [r_map[k][0] for k in common_keys]
                pa = [v_map[k][1] for k in common_keys]
                pb = [r_map[k][1] for k in common_keys]
                entry[ref_label] = {
                    "ref_variant": ref_var,
                    "paired_bootstrap": paired_bootstrap_ci(sa, sb, n_boot=n_boot, seed=seed),
                    "exact_mcnemar": exact_mcnemar_pvalue(pa, pb),
                }
            if entry:
                block[var] = entry
        return block

    return {
        "model_kind": model_kind,
        "n_boot": int(n_boot),
        "seed": int(seed),
        "soft_select_ref": soft_ref,
        "overall": _pair_block(None),
        "by_prompt_len": {str(pl): _pair_block(pl) for pl in sorted(all_plens)},
    }


def _resolve_ttt_update_mode(args: argparse.Namespace) -> str:
    if getattr(args, "llama_ridge_patch", False) and args.model_kind == "llama3_ttt_ntp":
        return "closed_form_ridge"
    return "chunk_sgd"


def _build_ridge_kwargs(args: argparse.Namespace) -> Optional[Dict[str, Any]]:
    if _resolve_ttt_update_mode(args) != "closed_form_ridge":
        return None
    raw_last_k = getattr(args, "ridge_last_k", 2048)
    last_k = None if (raw_last_k is None or int(raw_last_k) <= 0) else int(raw_last_k)
    return {
        "ttt_update_mode": "closed_form_ridge",
        "ridge_eta": float(getattr(args, "ridge_eta", 0.5)),
        "ridge_lam": float(getattr(args, "ridge_lam", 1.0)),
        "ridge_shift": int(getattr(args, "ridge_shift", 1)),
        "ridge_last_k": last_k,
        "ridge_per_layer_eta": bool(getattr(args, "ridge_per_layer_eta", True)),
        "ridge_eta_target": float(getattr(args, "ridge_eta_target", 0.1)),
        "ridge_norm_preserve": bool(getattr(args, "ridge_norm_preserve", True)),
    }


def _extract_ridge_telemetry(engine: Any, ttt_update_mode: str) -> Optional[Dict[str, Any]]:
    if ttt_update_mode != "closed_form_ridge":
        return None
    try:
        tel = engine.get_telemetry()
    except Exception:
        return None
    ttt_tel = tel.get("ttt", {}) if isinstance(tel, dict) else {}
    if not isinstance(ttt_tel, dict):
        return None
    keys = (
        "ttt_update_mode",
        "ridge_last_delta_alloc_bytes",
        "ridge_eta_used",
        "ridge_raw_ratio",
        "ridge_solve_ms",
        "ridge_layer_stats",
        "ridge_layers",
        "actual_execution_path",
    )
    found = {k: ttt_tel[k] for k in keys if k in ttt_tel}
    return found or None


def _create_engine_for_model(
    model_kind: str,
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: Sequence[Any],
    proj_w: Sequence[Optional[torch.Tensor]],
    *,
    variant: str,
    chunk_size: int,
    max_kv_len: int,
    device: torch.device,
    dtype: torch.dtype,
    track: str = "T1",
    clip_norm: float = 1e-5,
    ttt_update_mode: str = "chunk_sgd",
    ridge_kwargs: Optional[Dict[str, Any]] = None,
    max_batch_size: int = 2,
) -> Any:
    """Create Qwen3 or Llama engine for a specific backend variant without copying model weights."""
    is_llama = model_kind == "llama3_ttt_ntp"
    use_ridge = is_llama and ttt_update_mode == "closed_form_ridge"

    if variant == "static":
        backend = "static_llama" if is_llama else "static_qwen3"
    elif variant == "prefix_only_ttt":
        # Prefix-only TTT uses DualPage for prefix, then freezes weights into a static engine
        backend = "dualpage"
    elif use_ridge and variant == "dualpage_ridge":
        valid_b = getattr(LlamaTTTNTPDualPageEngine, "VALID_BACKENDS", ())
        backend = "dualpage_ridge" if "dualpage_ridge" in valid_b else "dualpage"
    elif use_ridge and variant == "official_ridge_ref":
        valid_b = getattr(LlamaTTTNTPDualPageEngine, "VALID_BACKENDS", ())
        if "official_ridge_ref" not in valid_b:
            raise ValueError(
                f"LlamaTTTNTPDualPageEngine does not expose backend='official_ridge_ref' "
                f"(VALID_BACKENDS={valid_b})"
            )
        backend = "official_ridge_ref"
    else:
        backend = variant

    phys_page_size: Optional[int] = None
    rk_peek = ridge_kwargs or {}
    r_last_k = rk_peek.get("ridge_last_k", None)
    if use_ridge and r_last_k is not None and int(r_last_k) > 0:
        if device.type == "cuda" and chunk_size >= 256 and (chunk_size % 128 == 0):
            phys_page_size = 128
        sub = chunk_size // (phys_page_size or chunk_size)
        ridge_chunks = max(1, (int(r_last_k) + chunk_size - 1) // chunk_size)
        # Dual ridge only stores <= ceil(ridge_last_k / chunk_size) chunks at a time (+2 lookahead subpages)
        n_pages = ridge_chunks * sub + 2
        pool_sz = max(4, n_pages * max(1, int(max_batch_size)) + 2)
        max_pages_req = max(4, n_pages + 2)
    else:
        n_pages = max(2, ((max_kv_len + chunk_size - 1) // chunk_size) + 2)
        pool_sz = max(8, n_pages + 4)
        max_pages_req = max(8, n_pages + 2)

    overrides: Dict[str, Any] = dict(
        chunk_size=chunk_size,
        max_batch_size=max(1, int(max_batch_size)),
        page_pool_size=pool_sz,
        max_pages_per_request=max_pages_req,
        promotion_policy="always_dual",
        track=track,
        clip_norm=clip_norm,
        split_t=min(16, max(2, n_pages)),
    )
    if phys_page_size is not None:
        overrides["physical_page_size"] = phys_page_size
    if is_llama:
        overrides.update(
            ttt_conv=False,
            ttt_predict_mode="next",
            ttt_inner_opt="specnorm",
            ttt_norm_preserve=True,
        )

    extra_init_kwargs: Dict[str, Any] = {}
    if use_ridge and variant != "static":
        rk = dict(ridge_kwargs or {})
        rk.setdefault("ttt_update_mode", "closed_form_ridge")
        cfg_fields = set(getattr(DualPageConfig, "__dataclass_fields__", {}).keys())
        init_params = inspect.signature(LlamaTTTNTPDualPageEngine.__init__).parameters
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in init_params.values())
        for k, v in rk.items():
            if k in cfg_fields:
                overrides[k] = v
            if (k in init_params) or accepts_var_kw:
                extra_init_kwargs[k] = v

    cfg = clone_config(base_cfg, **overrides)
    if is_llama:
        return LlamaTTTNTPDualPageEngine(
            model=model,
            config=cfg,
            proj_w_layers=proj_w,
            conv_w_layers=conv_w,
            backend=backend,
            max_kv_len=max_kv_len,
            device=device,
            dtype=dtype,
            **extra_init_kwargs,
        )
    return Qwen3DualPageEngine(
        model=model,
        config=cfg,
        conv_w_layers=conv_w,  # type: ignore[arg-type]
        proj_w_layers=proj_w,
        backend=backend,
        max_kv_len=max_kv_len,
        device=device,
        dtype=dtype,
    )


def _ensure_bos_prefix(
    tokenizer: Any,
    prompt_ids: torch.Tensor,
    *positions: int,
) -> Tuple[torch.Tensor, Tuple[int, ...]]:
    """Prepend tokenizer.bos_token_id once when present and missing; shift position indices."""
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if bos_id is None or prompt_ids.numel() == 0 or int(prompt_ids[0].item()) == int(bos_id):
        return prompt_ids, positions
    bos_t = torch.tensor([int(bos_id)], dtype=prompt_ids.dtype)
    return torch.cat([bos_t, prompt_ids], dim=0), tuple(p + 1 for p in positions)


def _resolve_m1_chunk_size(args: argparse.Namespace) -> int:
    if args.chunk_size is not None:
        c = int(args.chunk_size)
    elif args.model_kind == "llama3_ttt_ntp" and not args.synthetic:
        c = 1024
    else:
        c = 16 if args.synthetic else 1024
    if args.model_kind == "llama3_ttt_ntp" and c != 1024:
        print(
            f"[M1:WARN] llama3_ttt_ntp running with chunk_size={c} (default trained chunk_size is 1024)",
            file=sys.stderr,
            flush=True,
        )
    return c


def _check_stop_newline(tokenizer: Any, next_tok: int, seen_non_ws: bool) -> Tuple[bool, bool]:
    """Return `(updated_seen_non_ws, should_stop)` after emitting `next_tok`."""
    if tokenizer is None:
        return seen_non_ws, False
    piece = tokenizer.decode([next_tok], skip_special_tokens=True)
    if not piece:
        return seen_non_ws, False
    if seen_non_ws and ("\n" in piece):
        return True, True
    if piece.strip():
        # Handle single token containing non-whitespace followed by trailing newline
        stripped = piece.lstrip()
        if "\n" in stripped:
            return True, True
        return True, False
    return seen_non_ws, False


def _greedy_run_independent(
    model_kind: str,
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: Sequence[Any],
    proj_w: Sequence[Optional[torch.Tensor]],
    *,
    variant: str,
    chunk_size: int,
    prompt_ids: torch.Tensor,
    gen_tokens: int,
    device: torch.device,
    dtype: torch.dtype,
    eos_id: Optional[int],
    query_start_idx: Optional[int] = None,
    select_tau: float = 1.0,
    select_rho: float = 0.1,
    select_top_k: Optional[int] = None,
    select_hard_threshold: Optional[float] = None,
    prefix_len_for_freeze: Optional[int] = None,
    tokenizer: Any = None,
    stop_on_newline: bool = False,
    ttt_update_mode: str = "chunk_sgd",
    ridge_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run STRICTLY independent greedy generation (zero teacher forcing)."""
    clear_cuda_memory()
    prompt_len = int(prompt_ids.shape[0])
    max_kv = prompt_len + gen_tokens + 32

    if variant == "prefix_only_ttt":
        # 1) Prefill prefix with DualPage TTT active
        p_len = (
            int(prefix_len_for_freeze)
            if prefix_len_for_freeze is not None
            else (int(query_start_idx) if query_start_idx is not None else prompt_len)
        )
        p_len = max(1, min(prompt_len, p_len))
        eng_pre = _create_engine_for_model(
            model_kind, model, base_cfg, conv_w, proj_w,
            variant="dualpage", chunk_size=chunk_size, max_kv_len=max_kv, device=device, dtype=dtype,
            ttt_update_mode=ttt_update_mode, ridge_kwargs=ridge_kwargs,
            max_batch_size=1,
        )
        try:
            eng_pre.register_request(0, reserve_pages=max(2, (p_len // chunk_size) + 2))
            logits_p = eng_pre.prefill(prompt_ids[:p_len].to(device), req_id=0)
            frozen_w = [
                eng_pre.ttt_backend.get_effective_weight_fp32(0, t_idx).to(dtype).detach().clone()
                for t_idx in range(eng_pre.config.num_ttt_layers)
            ]
            k_prefix = eng_pre.kv_cache.k_cache[:, 0:1, :, :p_len, :].clone()
            v_prefix = eng_pre.kv_cache.v_cache[:, 0:1, :, :p_len, :].clone()
        finally:
            eng_pre.close()
            del eng_pre
            clear_cuda_memory()

        # 2) Run suffix + greedy decode on static engine with frozen W_prefix (TTT off after prefix)
        eng_s = _create_engine_for_model(
            model_kind, model, base_cfg, conv_w, proj_w,
            variant="static", chunk_size=chunk_size, max_kv_len=max_kv, device=device, dtype=dtype,
            max_batch_size=1,
        )
        try:
            eng_s.ttt_backend.w_down_0 = frozen_w
            eng_s.register_request(0)
            eng_s.kv_cache.k_cache[:, 0:1, :, :p_len, :].copy_(k_prefix)
            eng_s.kv_cache.v_cache[:, 0:1, :, :p_len, :].copy_(v_prefix)
            eng_s.kv_cache.seq_lens[0] = p_len
            del k_prefix, v_prefix, frozen_w

            if p_len < prompt_len:
                logits = eng_s.prefill(prompt_ids[p_len:].to(device), req_id=0)
            else:
                logits = logits_p

            next_tok = int(torch.argmax(logits[0]).item())
            gen_ids = [next_tok]
            step_max = [float(logits[0, next_tok].item())]
            hit_eos = eos_id is not None and next_tok == eos_id
            seen_non_ws, hit_stop_nl = (
                _check_stop_newline(tokenizer, next_tok, False) if stop_on_newline else (False, False)
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_dec0 = time.perf_counter()
            for _ in range(gen_tokens - 1):
                if hit_eos or hit_stop_nl:
                    break
                logits = eng_s.decode_step(torch.tensor([next_tok], device=device, dtype=torch.long), [0])
                next_tok = int(torch.argmax(logits[0]).item())
                gen_ids.append(next_tok)
                step_max.append(float(logits[0, next_tok].item()))
                if eos_id is not None and next_tok == eos_id:
                    hit_eos = True
                    break
                if stop_on_newline:
                    seen_non_ws, hit_stop_nl = _check_stop_newline(tokenizer, next_tok, seen_non_ws)
                    if hit_stop_nl:
                        break
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_dec1 = time.perf_counter()
            n_dec = max(0, len(gen_ids) - 1)
            dec_ms_tok = round(((t_dec1 - t_dec0) * 1000.0) / n_dec, 4) if n_dec > 0 else 0.0
            peak_mb = get_peak_vram_mb()
            actual_path = "prefix_only_ttt_frozen_static"
            return {
                "generated_ids": gen_ids,
                "step_max_logits": [round(x, 5) for x in step_max],
                "hit_eos": hit_eos,
                "hit_stop_newline": hit_stop_nl,
                "num_generated": len(gen_ids),
                "decode_ms_per_tok": dec_ms_tok,
                "peak_vram_mb": round(peak_mb, 2),
                "actual_path": actual_path,
                "select_ttt_info": None,
                "ridge_telemetry": None,
            }
        finally:
            eng_s.close()
            del eng_s
            clear_cuda_memory()

    # Standard variants, Llama ridge variants, or Select-TTT drop-in
    needs_two_slots = (
        model_kind == "qwen3_select_ttt"
        and variant == "dualpage"
        and query_start_idx is not None
        and query_start_idx >= chunk_size
    )
    eng = _create_engine_for_model(
        model_kind, model, base_cfg, conv_w, proj_w,
        variant=variant, chunk_size=chunk_size, max_kv_len=max_kv, device=device, dtype=dtype,
        ttt_update_mode=ttt_update_mode, ridge_kwargs=ridge_kwargs,
        max_batch_size=2 if needs_two_slots else 1,
    )
    select_info: Optional[Dict[str, Any]] = None
    try:
        if (
            model_kind == "qwen3_select_ttt"
            and variant == "dualpage"
            and query_start_idx is not None
            and query_start_idx >= chunk_size
        ):
            doc_len = (int(query_start_idx) // chunk_size) * chunk_size
            doc_ids = prompt_ids[:doc_len].to(device)
            tail_and_q = prompt_ids[doc_len:].to(device)
            q_score_ids = prompt_ids[int(query_start_idx) :].to(device)
            eng.prefill_shared_doc_for_select_ttt(doc_ids, doc_req_id=0, lse_chunk_size=min(256, chunk_size))
            if select_hard_threshold is not None:
                sig = inspect.signature(eng.attach_select_ttt_query)
                if "hard_threshold" in sig.parameters:
                    sel = eng.attach_select_ttt_query(
                        doc_req_id=0,
                        query_req_id=1,
                        query_token_ids=q_score_ids,
                        temperature=select_tau,
                        rho=select_rho,
                        top_k_chunks=select_top_k,
                        hard_threshold=select_hard_threshold,
                    )
                else:
                    from dualpage.select_ttt import attach_query_to_shared_dual_doc

                    sig_helper = inspect.signature(attach_query_to_shared_dual_doc)
                    if "hard_threshold" not in sig_helper.parameters:
                        raise RuntimeError(
                            "--select-hard-threshold requested, but neither "
                            "attach_select_ttt_query nor attach_query_to_shared_dual_doc "
                            "accepts hard_threshold."
                        )
                    doc_entry = eng._select_ttt_docs[0]
                    sel = attach_query_to_shared_dual_doc(
                        engine=eng,
                        doc_req_id=0,
                        query_req_id=1,
                        query_token_ids=q_score_ids,
                        normed_h=doc_entry["normed_h"],
                        doc_lse=doc_entry["doc_lse"],
                        temperature=select_tau,
                        rho=select_rho,
                        top_k_chunks=select_top_k,
                        hard_threshold=select_hard_threshold,
                    )
            else:
                sel = eng.attach_select_ttt_query(
                    doc_req_id=0,
                    query_req_id=1,
                    query_token_ids=q_score_ids,
                    temperature=select_tau,
                    rho=select_rho,
                    top_k_chunks=select_top_k,
                )
            eff_etas = sel["effective_etas"].detach().cpu().tolist()
            n_cand = len(eff_etas)
            n_zero = sum(1 for e in eff_etas if abs(e) < 1e-12)
            skip_r = (n_zero / float(n_cand)) if n_cand > 0 else 0.0
            if tail_and_q.numel() > 0:
                logits = eng.prefill(tail_and_q, req_id=1)
            else:
                logits = eng._select_ttt_docs[0]["logits"]
            next_tok = int(torch.argmax(logits[0]).item())
            gen_ids = [next_tok]
            step_max = [float(logits[0, next_tok].item())]
            hit_eos = eos_id is not None and next_tok == eos_id
            seen_non_ws, hit_stop_nl = (
                _check_stop_newline(tokenizer, next_tok, False) if stop_on_newline else (False, False)
            )
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_dec0 = time.perf_counter()
            for _ in range(gen_tokens - 1):
                if hit_eos or hit_stop_nl:
                    break
                logits = eng.decode_step(torch.tensor([next_tok], device=device, dtype=torch.long), [1])
                next_tok = int(torch.argmax(logits[0]).item())
                gen_ids.append(next_tok)
                step_max.append(float(logits[0, next_tok].item()))
                if eos_id is not None and next_tok == eos_id:
                    hit_eos = True
                    break
                if stop_on_newline:
                    seen_non_ws, hit_stop_nl = _check_stop_newline(tokenizer, next_tok, seen_non_ws)
                    if hit_stop_nl:
                        break
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_dec1 = time.perf_counter()
            n_dec = max(0, len(gen_ids) - 1)
            dec_ms_tok = round(((t_dec1 - t_dec0) * 1000.0) / n_dec, 4) if n_dec > 0 else 0.0
            tel = eng.get_telemetry()
            ttt_tel = tel.get("ttt", {}) if isinstance(tel, dict) else {}
            select_info = {
                "doc_chunks": n_cand,
                "total_candidate_chunks": n_cand,
                "zero_skipped_chunks": n_zero,
                "skip_ratio": round(skip_r, 6),
                "manager_zero_skipped_chunks": ttt_tel.get("zero_skipped_chunks") if isinstance(ttt_tel, dict) else None,
                "manager_total_candidate_chunks": ttt_tel.get("total_candidate_chunks") if isinstance(ttt_tel, dict) else None,
                "manager_effective_skip_ratio": ttt_tel.get("effective_skip_ratio") if isinstance(ttt_tel, dict) else None,
                "tau": select_tau,
                "rho": select_rho,
                "top_k": select_top_k,
                "hard_threshold": select_hard_threshold,
                "mult_min": round(float(sel["multipliers"].min().item()), 5) if eff_etas else 0.0,
                "mult_max": round(float(sel["multipliers"].max().item()), 5) if eff_etas else 0.0,
            }
            res = {
                "generated_ids": gen_ids,
                "step_max_logits": [round(x, 5) for x in step_max],
                "hit_eos": hit_eos,
                "hit_stop_newline": hit_stop_nl,
                "num_generated": len(gen_ids),
                "decode_ms_per_tok": dec_ms_tok,
            }
        elif stop_on_newline and tokenizer is not None:
            eng.register_request(0)
            logits = eng.prefill(prompt_ids.to(device), req_id=0)
            next_tok = int(torch.argmax(logits[0]).item())
            gen_ids = [next_tok]
            step_max = [float(logits[0, next_tok].item())]
            hit_eos = eos_id is not None and next_tok == eos_id
            seen_non_ws, hit_stop_nl = _check_stop_newline(tokenizer, next_tok, False)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_dec0 = time.perf_counter()
            for _ in range(gen_tokens - 1):
                if hit_eos or hit_stop_nl:
                    break
                logits = eng.decode_step(torch.tensor([next_tok], device=device, dtype=torch.long), [0])
                next_tok = int(torch.argmax(logits[0]).item())
                gen_ids.append(next_tok)
                step_max.append(float(logits[0, next_tok].item()))
                if eos_id is not None and next_tok == eos_id:
                    hit_eos = True
                    break
                seen_non_ws, hit_stop_nl = _check_stop_newline(tokenizer, next_tok, seen_non_ws)
                if hit_stop_nl:
                    break
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_dec1 = time.perf_counter()
            n_dec = max(0, len(gen_ids) - 1)
            dec_ms_tok = round(((t_dec1 - t_dec0) * 1000.0) / n_dec, 4) if n_dec > 0 else 0.0
            res = {
                "generated_ids": gen_ids,
                "step_max_logits": [round(x, 5) for x in step_max],
                "hit_eos": hit_eos,
                "hit_stop_newline": hit_stop_nl,
                "num_generated": len(gen_ids),
                "decode_ms_per_tok": dec_ms_tok,
            }
        else:
            eng.register_request(0)
            res = eng.generate_greedy(
                prompt_ids.to(device), max_new_tokens=gen_tokens, req_id=0, eos_token_id=eos_id
            )
            res["step_max_logits"] = [round(float(x), 5) for x in res["step_max_logits"]]
            res["hit_stop_newline"] = False
            res["decode_ms_per_tok"] = None
        res["peak_vram_mb"] = round(get_peak_vram_mb(), 2)
        res["actual_path"] = extract_actual_path(eng)
        res["select_ttt_info"] = select_info
        res["ridge_telemetry"] = _extract_ridge_telemetry(eng, ttt_update_mode)
        return res
    finally:
        eng.close()
        clear_cuda_memory()


def _run_forced_logit_trace(
    model_kind: str,
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: Sequence[Any],
    proj_w: Sequence[Optional[torch.Tensor]],
    *,
    variant: str,
    chunk_size: int,
    prompt_ids: torch.Tensor,
    forced_tokens: Sequence[int],
    device: torch.device,
    dtype: torch.dtype,
    track: str = "T1",
    clip_norm: float = 1e-5,
    ttt_update_mode: str = "chunk_sgd",
    ridge_kwargs: Optional[Dict[str, Any]] = None,
) -> Tuple[List[torch.Tensor], str, float]:
    """Forced-trajectory logit collection (STRICTLY for `logit_audit` & `t2_antiswamp`)."""
    clear_cuda_memory()
    max_kv = int(prompt_ids.shape[0]) + len(forced_tokens) + 32
    eng = _create_engine_for_model(
        model_kind, model, base_cfg, conv_w, proj_w,
        variant=variant, chunk_size=chunk_size, max_kv_len=max_kv,
        device=device, dtype=dtype, track=track, clip_norm=clip_norm,
        ttt_update_mode=ttt_update_mode, ridge_kwargs=ridge_kwargs,
        max_batch_size=1,
    )
    logits_list: List[torch.Tensor] = []
    try:
        eng.register_request(0)
        l0 = eng.prefill(prompt_ids.to(device), req_id=0)
        logits_list.append(l0[0].detach().float().cpu())
        for tok in forced_tokens:
            lt = eng.decode_step(torch.tensor([int(tok)], device=device, dtype=torch.long), [0])
            logits_list.append(lt[0].detach().float().cpu())
        return logits_list, extract_actual_path(eng), get_peak_vram_mb()
    finally:
        eng.close()
        clear_cuda_memory()


def run_logit_audit(
    args: argparse.Namespace,
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: Sequence[Any],
    proj_w: Sequence[Optional[torch.Tensor]],
    tokenizer: Any,
    *,
    out_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    budget: WallBudget,
) -> List[Dict[str, Any]]:
    """Forced-trajectory logit audit: DualPage vs pLLM FP32 (< 0.5%) & official_seq FP32 oracle."""
    rec_path = out_dir / "m1_logit_audit_records.jsonl"
    key_fields = ("model_kind", "mode", "prompt_len", "chunk_size")
    done = load_completed_keys(rec_path, key_fields) if args.resume else set()

    if args.lengths:
        lengths = parse_int_list(args.lengths, [2048])
    elif args.preset == "cpu_smoke":
        lengths = [32, 64]
    elif args.preset == "l4_pilot":
        lengths = [2048, 4096]
    else:
        lengths = [2048, 4096, 8192]

    chunk_size = args.chunk_size if args.chunk_size is not None else (16 if args.synthetic else 1024)
    gen_steps = min(args.gen_tokens, 8 if args.synthetic else 16)
    records: List[Dict[str, Any]] = []

    for plen in lengths:
        key = (args.model_kind, "logit_audit", plen, chunk_size)
        if key in done:
            continue
        if budget.check_exhausted(reserve_s=15.0):
            break

        text = " ".join(EMBEDDED_CORPUS_PARAGRAPHS) * max(2, (plen // 64) + 2)
        toks = tokenizer.encode(text, add_special_tokens=False)
        prompt_ids = torch.tensor(toks[:plen], dtype=torch.long)
        forced = [int(toks[min(len(toks) - 1, plen + i)]) for i in range(gen_steps)]

        dp_logits, dp_path, dp_vram = _run_forced_logit_trace(
            args.model_kind, model, base_cfg, conv_w, proj_w,
            variant="dualpage", chunk_size=chunk_size, prompt_ids=prompt_ids,
            forced_tokens=forced, device=device, dtype=dtype,
        )
        pllm_logits, pllm_path, _ = _run_forced_logit_trace(
            args.model_kind, model, base_cfg, conv_w, proj_w,
            variant="pllm_fp32", chunk_size=chunk_size, prompt_ids=prompt_ids,
            forced_tokens=forced, device=device, dtype=dtype,
        )
        oracle_logits, oracle_path, _ = _run_forced_logit_trace(
            args.model_kind, model, base_cfg, conv_w, proj_w,
            variant="official_seq", chunk_size=chunk_size, prompt_ids=prompt_ids,
            forced_tokens=forced, device=device, dtype=dtype,
        )

        dp_t = torch.stack(dp_logits, dim=0)
        pllm_t = torch.stack(pllm_logits, dim=0)
        oracle_t = torch.stack(oracle_logits, dim=0)
        err_pllm = rel_err_stats(dp_t, pllm_t)
        err_oracle = rel_err_stats(dp_t, oracle_t)
        top1_match_pllm = float((dp_t.argmax(dim=-1) == pllm_t.argmax(dim=-1)).float().mean().item())
        top1_match_oracle = float((dp_t.argmax(dim=-1) == oracle_t.argmax(dim=-1)).float().mean().item())

        rec = {
            "model_kind": args.model_kind,
            "mode": "logit_audit",
            "prompt_len": plen,
            "chunk_size": chunk_size,
            "forced_steps": gen_steps,
            "max_logit_rel_err_vs_pllm": round(err_pllm["max_rel_err"], 6),
            "mean_logit_abs_err_vs_pllm": round(err_pllm["mean_abs_err"], 6),
            "cosine_vs_pllm": round(err_pllm["cosine_sim"], 6),
            "top1_match_vs_pllm": round(top1_match_pllm, 4),
            "max_logit_rel_err_vs_oracle": round(err_oracle["max_rel_err"], 6),
            "mean_logit_abs_err_vs_oracle": round(err_oracle["mean_abs_err"], 6),
            "cosine_vs_oracle": round(err_oracle["cosine_sim"], 6),
            "top1_match_vs_oracle": round(top1_match_oracle, 4),
            "pass_pllm_0p5pct": err_pllm["max_rel_err"] < 0.005,
            "dualpage_path": dp_path,
            "pllm_path": pllm_path,
            "oracle_path": oracle_path,
            "peak_vram_mb": round(dp_vram, 2),
        }
        append_jsonl(rec_path, rec)
        records.append(rec)
    return records


def run_ruler13(
    args: argparse.Namespace,
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: Sequence[Any],
    proj_w: Sequence[Optional[torch.Tensor]],
    tokenizer: Any,
    *,
    out_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    budget: WallBudget,
) -> Dict[str, Any]:
    """All 13 RULER tasks with strictly independent greedy generation & paired/bootstrap stats."""
    rec_path = out_dir / "m1_ruler13_records.jsonl"
    gen_path = out_dir / "m1_ruler13_generations.jsonl.gz"
    trace_path = out_dir / "m1_ruler13_step_traces.jsonl.gz"
    key_fields = (
        "model_kind",
        "mode",
        "task",
        "prompt_len",
        "sample_idx",
        "variant",
        "select_top_k",
        "select_hard_threshold",
        "ttt_update_mode",
    )
    done = _load_m1_done_keys(rec_path, key_fields) if args.resume else set()

    if args.model_kind == "qwen3_select_ttt" and getattr(args, "select_tasks", None):
        tasks = parse_str_list(args.select_tasks, ALL_RULER13_TASKS)
    elif args.tasks:
        tasks = parse_str_list(args.tasks, ALL_RULER13_TASKS)
    elif args.preset == "cpu_smoke":
        tasks = list(ALL_RULER13_TASKS)
    elif args.preset == "l4_pilot":
        tasks = list(L4_HARD_RULER_TASKS)
    else:
        tasks = list(ALL_RULER13_TASKS)

    if args.lengths:
        lengths = parse_int_list(args.lengths, [4096])
    elif args.preset == "cpu_smoke":
        lengths = [640]
    elif args.preset == "l4_pilot":
        lengths = [4096]
    elif args.preset == "a100_control":
        lengths = [4096, 8192]
    elif args.preset == "qwen4b_48k_64k":
        lengths = [49152, 65536]
    else:
        lengths = [4096, 8192, 16384]

    n_samples = args.samples_per_task if args.samples_per_task is not None else (1 if args.preset == "cpu_smoke" else 4)
    chunk_size = _resolve_m1_chunk_size(args)
    gen_tokens = args.gen_tokens
    ttt_update_mode = _resolve_ttt_update_mode(args)
    ridge_kwargs = _build_ridge_kwargs(args)

    if args.model_kind == "qwen3_baseline":
        variants = ["static"]
    elif args.model_kind == "qwen3_select_ttt":
        variants = parse_str_list(args.variants, ["dualpage"])
    elif args.model_kind == "llama3_ttt_ntp" and ttt_update_mode == "closed_form_ridge":
        variants = parse_str_list(args.variants, ["static", "official_ridge_ref", "dualpage_ridge"])
    else:
        variants = parse_str_list(
            args.variants,
            ["dualpage", "static"] if args.preset == "cpu_smoke" else ["static", "prefix_only_ttt", "dualpage", "pllm_fp32", "official_seq_bf16"],
        )

    min_prose_chars = 0 if args.synthetic else max(80000, max(lengths) * 6)
    long_docs, prose_src = load_long_docs(8, min_chars=min_prose_chars, offline_only=args.synthetic)
    prose_token_pool = _tokenize_prose_docs(tokenizer, long_docs)
    qa_pool_size = max(64, n_samples * 10)
    squad_pool, squad_src = load_qa_pool("squad", qa_pool_size, offline_only=args.synthetic)
    hotpot_pool, hotpot_src = load_qa_pool("hotpot_qa", qa_pool_size, offline_only=args.synthetic)
    eos_id = getattr(tokenizer, "eos_token_id", None)

    is_select = args.model_kind == "qwen3_select_ttt"
    tau_list = parse_float_list(args.select_tau, [1.0]) if is_select else [1.0]
    top_k_list = parse_optional_int_list(args.select_top_k, [None]) if is_select else [None]
    hard_thr_cfg: Optional[float] = (
        float(args.select_hard_threshold)
        if (is_select and args.select_hard_threshold is not None)
        else None
    )

    # Build flat deterministic work list so --shard-idx/--num-shards works cleanly.
    # Tuple: (task, plen, s_idx, tau, top_k, hard_thr, raw_variant, v_tag)
    work_items: List[Tuple[str, int, int, float, Optional[int], Optional[float], str, str]] = []
    for plen in lengths:
        for task in tasks:
            for s_idx in range(n_samples):
                for var in variants:
                    if is_select and var == "dualpage":
                        for tau in tau_list:
                            for tk in top_k_list:
                                if (
                                    len(tau_list) == 1
                                    and len(top_k_list) == 1
                                    and tk is None
                                    and hard_thr_cfg is None
                                ):
                                    v_tag = "dualpage"
                                else:
                                    parts = [f"tau{tau}"]
                                    if tk is not None:
                                        parts.append(f"k{tk}")
                                    if hard_thr_cfg is not None:
                                        parts.append(f"thr{hard_thr_cfg}")
                                    v_tag = "dualpage_" + "_".join(parts)
                                work_items.append((task, plen, s_idx, tau, tk, hard_thr_cfg, var, v_tag))
                    else:
                        work_items.append((task, plen, s_idx, 1.0, None, None, var, var))

    my_items = [
        item for idx, item in enumerate(work_items) if (idx % max(1, args.num_shards)) == args.shard_idx
    ]

    newly_written = 0
    scores_by_task_var: Dict[Tuple[str, str], List[float]] = {}
    sample_cache: Dict[Tuple[str, int, int], Dict[str, Any]] = {}

    for task, plen, s_idx, tau, top_k, hard_thr, raw_variant, v_tag in my_items:
        key = _normalize_m1_key(
            key_fields,
            (args.model_kind, "ruler13", task, plen, s_idx, v_tag, top_k, hard_thr, ttt_update_mode),
        )
        if key in done:
            continue
        if budget.check_exhausted(reserve_s=12.0):
            break

        ck = (task, plen, s_idx)
        if ck not in sample_cache:
            s_obj = build_ruler13_sample(
                task, tokenizer, plen, s_idx,
                squad_pool=squad_pool, hotpot_pool=hotpot_pool,
                prose_token_pool=prose_token_pool, seed=args.seed,
            )
            if args.model_kind == "llama3_ttt_ntp":
                p_ids, (q_idx,) = _ensure_bos_prefix(tokenizer, s_obj["prompt_ids"], s_obj["query_start_idx"])
                s_obj["prompt_ids"] = p_ids
                s_obj["query_start_idx"] = q_idx
            sample_cache[ck] = s_obj
        sample = sample_cache[ck]

        try:
            gen_res = _greedy_run_independent(
                args.model_kind, model, base_cfg, conv_w, proj_w,
                variant=raw_variant,
                chunk_size=chunk_size,
                prompt_ids=sample["prompt_ids"],
                gen_tokens=gen_tokens,
                device=device,
                dtype=dtype,
                eos_id=eos_id,
                query_start_idx=sample["query_start_idx"],
                select_tau=tau,
                select_rho=args.select_rho,
                select_top_k=top_k,
                select_hard_threshold=hard_thr,
                tokenizer=tokenizer,
                stop_on_newline=True,
                ttt_update_mode=ttt_update_mode,
                ridge_kwargs=ridge_kwargs,
            )
            decoded = tokenizer.decode(gen_res["generated_ids"], skip_special_tokens=True)
            acc_score, exact_pass = score_ruler_output(task, decoded, sample["expected"])
            degen = detect_degeneration(gen_res["generated_ids"], eos_token_id=eos_id)
            sel_info = gen_res.get("select_ttt_info")
            rec = {
                "model_kind": args.model_kind,
                "mode": "ruler13",
                "haystack_mode": "official_ruler_diverse",
                "task": task,
                "prompt_len": plen,
                "sample_idx": s_idx,
                "variant": v_tag,
                "chunk_size": chunk_size,
                "ttt_update_mode": ttt_update_mode,
                "select_tau": tau if (is_select and raw_variant == "dualpage") else None,
                "select_top_k": top_k,
                "select_hard_threshold": hard_thr,
                "zero_skipped_chunks": int(sel_info["zero_skipped_chunks"]) if sel_info else 0,
                "total_candidate_chunks": int(sel_info["total_candidate_chunks"]) if sel_info else 0,
                "skip_ratio": float(sel_info["skip_ratio"]) if sel_info else 0.0,
                "decode_ms_per_tok": gen_res.get("decode_ms_per_tok"),
                "depth_base": sample["depth_base"],
                "accuracy": acc_score,
                "exact_pass": exact_pass,
                "num_generated": gen_res["num_generated"],
                "hit_eos": gen_res["hit_eos"],
                "hit_stop_newline": gen_res.get("hit_stop_newline", False),
                "is_degenerate": degen["is_degenerate"],
                "unique_ratio": degen["unique_ratio"],
                "peak_vram_mb": gen_res["peak_vram_mb"],
                "actual_path": gen_res["actual_path"],
                "select_ttt_info": sel_info,
                "ridge_params": ridge_kwargs if ttt_update_mode == "closed_form_ridge" else None,
                "ridge_telemetry": gen_res.get("ridge_telemetry"),
                "status": "ok",
            }
            append_jsonl(rec_path, rec)
            append_jsonl_gz(
                gen_path,
                {
                    "model_kind": args.model_kind,
                    "haystack_mode": "official_ruler_diverse",
                    "task": task,
                    "prompt_len": plen,
                    "sample_idx": s_idx,
                    "variant": v_tag,
                    "ttt_update_mode": ttt_update_mode,
                    "select_top_k": top_k,
                    "select_hard_threshold": hard_thr,
                    "expected": sample["expected"],
                    "generated_ids": gen_res["generated_ids"],
                    "decoded_text": decoded,
                    "accuracy": acc_score,
                },
            )
            append_jsonl_gz(
                trace_path,
                {
                    "model_kind": args.model_kind,
                    "task": task,
                    "prompt_len": plen,
                    "sample_idx": s_idx,
                    "variant": v_tag,
                    "ttt_update_mode": ttt_update_mode,
                    "select_top_k": top_k,
                    "select_hard_threshold": hard_thr,
                    "token_ids": gen_res["generated_ids"],
                    "step_max_logits": gen_res["step_max_logits"],
                },
            )
            scores_by_task_var.setdefault((task, v_tag), []).append(acc_score)
            newly_written += 1
        except Exception as exc:
            if is_oom_error(exc):
                clear_cuda_memory()
                rec = {
                    "model_kind": args.model_kind,
                    "mode": "ruler13",
                    "haystack_mode": "official_ruler_diverse",
                    "task": task,
                    "prompt_len": plen,
                    "sample_idx": s_idx,
                    "variant": v_tag,
                    "chunk_size": chunk_size,
                    "ttt_update_mode": ttt_update_mode,
                    "select_top_k": top_k,
                    "select_hard_threshold": hard_thr,
                    "status": "oom",
                    "error": str(exc)[:300],
                }
                append_jsonl(rec_path, rec)
                newly_written += 1
            else:
                raise

    # Aggregate 95% bootstrap CIs and paired tests from complete L1 JSONL
    all_task_var_scores: Dict[str, List[float]] = {}
    if rec_path.exists():
        with open(rec_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if row.get("status") == "ok" and row.get("model_kind") == args.model_kind:
                    k = f"{row['task']}|{row['variant']}"
                    all_task_var_scores.setdefault(k, []).append(float(row["accuracy"]))

    ci_summary = {k: bootstrap_ci(v) for k, v in sorted(all_task_var_scores.items())}
    paired_stats = _compute_ruler_paired_stats(
        rec_path,
        args.model_kind,
        n_boot=int(getattr(args, "bootstrap_n", 10000)),
        seed=int(args.seed),
    )
    return {
        "newly_written": newly_written,
        "haystack_mode": "official_ruler_diverse",
        "prose_source": prose_src,
        "squad_source": squad_src,
        "hotpot_source": hotpot_src,
        "tasks": tasks,
        "lengths": lengths,
        "ttt_update_mode": ttt_update_mode,
        "bootstrap_ci_95": ci_summary,
        "paired_stats": paired_stats,
    }


def run_post_fork_qa(
    args: argparse.Namespace,
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: Sequence[Any],
    proj_w: Sequence[Optional[torch.Tensor]],
    tokenizer: Any,
    *,
    out_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    budget: WallBudget,
) -> Dict[str, Any]:
    """Post-fork QA: shared prefix -> fork -> k in {1, 2, 4} post-fork chunks with unique facts."""
    rec_path = out_dir / "m1_post_fork_qa_records.jsonl"
    gen_path = out_dir / "m1_post_fork_qa_generations.jsonl.gz"
    trace_path = out_dir / "m1_post_fork_qa_step_traces.jsonl.gz"
    key_fields = ("model_kind", "mode", "prefix_len", "k_post_chunks", "sample_idx", "variant", "ttt_update_mode")
    done = _load_m1_done_keys(rec_path, key_fields) if args.resume else set()
    ttt_update_mode = _resolve_ttt_update_mode(args)

    chunk_size = _resolve_m1_chunk_size(args)
    difficulty = (
        args.post_fork_difficulty
        if getattr(args, "post_fork_difficulty", None) is not None
        else ("easy" if (args.synthetic or args.preset == "cpu_smoke") else "hard")
    )
    prefix_len = (
        parse_int_list(args.lengths, [64])[0]
        if args.lengths
        else (32 if args.synthetic else (4096 if args.preset == "l4_pilot" else 8192))
    )
    k_values = [1, 2] if args.preset == "cpu_smoke" else [1, 2, 4]
    n_samples = args.samples_per_task if args.samples_per_task is not None else (1 if args.preset == "cpu_smoke" else 4)
    variants = (
        ["static"]
        if args.model_kind == "qwen3_baseline"
        else parse_str_list(args.variants, ["static", "prefix_only_ttt", "dualpage"] if args.preset == "cpu_smoke" else ["static", "prefix_only_ttt", "dualpage", "pllm_fp32", "official_seq_bf16"])
    )
    eos_id = getattr(tokenizer, "eos_token_id", None)
    long_docs, prose_src = load_long_docs(8, min_chars=80000, offline_only=args.synthetic)
    prose_token_pool = _tokenize_prose_docs(tokenizer, long_docs)
    newly_written = 0

    for k_chunks in k_values:
        for s_idx in range(n_samples):
            rng = random.Random(args.seed + k_chunks * 101 + s_idx * 17)
            used_keys: set[str] = set()
            key = _make_word_key(rng, used_keys)
            val = str(rng.randint(100000, 999999))
            stale_val = str(rng.randint(100000, 999999))
            while stale_val == val:
                stale_val = str(rng.randint(100000, 999999))

            filler_unit = FILLER_SENTENCE
            unit_ids = tokenizer.encode(filler_unit, add_special_tokens=False)
            pre_offset = (k_chunks * 1009 + s_idx * 4099)
            post_offset = pre_offset + prefix_len + 1301

            if difficulty == "hard":
                # Plant stale code + 4 distractor KV facts inside diverse prose shared prefix
                pre_distractors = [
                    (f"\nRECORD: For {_make_word_key(rng, used_keys)}, the code is {rng.randint(100000, 999999)}.\n", 0.15 + 0.18 * d)
                    for d in range(4)
                ]
                pre_needles = pre_distractors + [(f"\nEARLIER RECORD: For {key}, the code is {stale_val}.\n", 0.52)]
                p_need_toks = sum(len(tokenizer.encode(txt, add_special_tokens=False)) for txt, _ in pre_needles)
                if prefix_len >= p_need_toks + 4:
                    prefix_ids_t, _ = _insert_needles_exact(
                        tokenizer, prefix_len, pre_needles, "",
                        filler_text=filler_unit,
                        filler_token_pool=prose_token_pool or None,
                        pool_offset=pre_offset,
                        required_substrings=[stale_val],
                    )
                    prefix_ids = prefix_ids_t.tolist()
                else:
                    prefix_ids = (
                        _slice_token_pool(prose_token_pool, prefix_len, offset=pre_offset)
                        if prose_token_pool
                        else (unit_ids * ((prefix_len // len(unit_ids)) + 2))[:prefix_len]
                    )
                # Post-fork committed chunks: UPDATED fact + 4 post-fork distractors interleaved in diverse prose
                post_len = k_chunks * chunk_size
                fact_txt = f"\nUPDATED POST-FORK FACT: For {key}, the code is now {val} (supersedes earlier code).\n"
                post_dist_txts = [
                    f"\nPOST-FORK NOTE: For {_make_word_key(rng, used_keys)}, the code is {rng.randint(100000, 999999)}.\n"
                    for _ in range(4)
                ]
                all_post_facts = [(fact_txt, 0.2)] + [(dt, 0.35 + 0.15 * i) for i, dt in enumerate(post_dist_txts)]
                q_txt = f"\nQuestion: What is the latest updated POST-FORK code for {key}? Answer:"
                fact_tok_lists = [(list(tokenizer.encode(txt, add_special_tokens=False)), d) for txt, d in all_post_facts]
                total_pf_toks = sum(len(ids) for ids, _ in fact_tok_lists)
                if total_pf_toks > post_len:
                    # Fallback if caller forces tiny post_len < hard distractors
                    fact_tok_lists = [(list(tokenizer.encode(fact_txt, add_special_tokens=False)), 0.2)]
                    total_pf_toks = len(fact_tok_lists[0][0])
                f_budget = max(0, post_len - total_pf_toks)
                f_pool = (
                    _slice_token_pool(prose_token_pool, f_budget, offset=post_offset)
                    if prose_token_pool
                    else (unit_ids * ((f_budget // max(1, len(unit_ids))) + 2))[:f_budget]
                )
                ordered_pf = sorted(fact_tok_lists, key=lambda x: x[1])
                post_ids_list: List[int] = []
                prev_pos = 0
                for n_ids, depth in ordered_pf:
                    ins = max(prev_pos, min(f_budget, int(round(f_budget * depth))))
                    post_ids_list.extend(f_pool[prev_pos:ins])
                    post_ids_list.extend(n_ids)
                    prev_pos = ins
                post_ids_list.extend(f_pool[prev_pos:])
                q_ids = list(tokenizer.encode(q_txt, add_special_tokens=False))
                q_rel_start = len(post_ids_list)
                full_post_ids = torch.tensor(post_ids_list + q_ids, dtype=torch.long)
            else:
                # Easy mode: filler-only shared prefix, fact strictly post-fork
                prefix_ids = (unit_ids * ((prefix_len // len(unit_ids)) + 2))[:prefix_len]
                post_len = k_chunks * chunk_size
                fact_txt = f"\nPOST-FORK FACT: For {key}, the code is {val}.\n"
                q_txt = f"\nQuestion: What is the POST-FORK code for {key}? Answer:"
                if post_len <= len(tokenizer.encode(fact_txt, add_special_tokens=False)) + 1:
                    fact_txt = f" {key}={val} "
                    if post_len < len(tokenizer.encode(fact_txt, add_special_tokens=False)):
                        fact_txt = f" {val} "
                fact_ids = list(tokenizer.encode(fact_txt, add_special_tokens=False))
                q_ids = list(tokenizer.encode(q_txt, add_special_tokens=False))
                f_budget = max(0, post_len - len(fact_ids))
                f_pool = (unit_ids * ((f_budget // max(1, len(unit_ids))) + 2))[:f_budget]
                before_f = min(f_budget, int(round(f_budget * 0.2)))
                post_ids_list = f_pool[:before_f] + fact_ids + f_pool[before_f:]
                q_rel_start = len(post_ids_list)
                full_post_ids = torch.tensor(post_ids_list + q_ids, dtype=torch.long)

            decoded_check = tokenizer.decode(full_post_ids.tolist(), skip_special_tokens=True)
            assert val in decoded_check, f"Post-fork fact missing: {val}"
            assert decoded_check.rstrip().endswith("Answer:"), "Post-fork question truncated"
            full_ids = torch.cat([torch.tensor(prefix_ids, dtype=torch.long), full_post_ids], dim=0)
            q_abs_start = prefix_len + q_rel_start
            freeze_len = prefix_len
            if args.model_kind == "llama3_ttt_ntp":
                full_ids, (q_abs_start, freeze_len) = _ensure_bos_prefix(
                    tokenizer, full_ids, q_abs_start, freeze_len
                )

            for var in variants:
                rkey = _normalize_m1_key(
                    key_fields,
                    (args.model_kind, "post_fork_qa", prefix_len, k_chunks, s_idx, var, ttt_update_mode),
                )
                if rkey in done:
                    continue
                if budget.check_exhausted(reserve_s=12.0):
                    return {"newly_written": newly_written, "budget_exhausted": True}

                gen_res = _greedy_run_independent(
                    args.model_kind, model, base_cfg, conv_w, proj_w,
                    variant=var,
                    chunk_size=chunk_size,
                    prompt_ids=full_ids,
                    gen_tokens=args.gen_tokens,
                    device=device,
                    dtype=dtype,
                    eos_id=eos_id,
                    query_start_idx=q_abs_start,
                    prefix_len_for_freeze=freeze_len,
                    tokenizer=tokenizer,
                    stop_on_newline=True,
                    ttt_update_mode=ttt_update_mode,
                    ridge_kwargs=_build_ridge_kwargs(args),
                )
                decoded = tokenizer.decode(gen_res["generated_ids"], skip_special_tokens=True)
                score, exact_pass = score_ruler_output("niah_single_1", decoded, [val])
                degen = detect_degeneration(gen_res["generated_ids"], eos_token_id=eos_id)
                rec = {
                    "model_kind": args.model_kind,
                    "mode": "post_fork_qa",
                    "haystack_mode": "official_ruler_diverse",
                    "post_fork_difficulty": difficulty,
                    "prefix_len": prefix_len,
                    "k_post_chunks": k_chunks,
                    "sample_idx": s_idx,
                    "variant": var,
                    "chunk_size": chunk_size,
                    "ttt_update_mode": ttt_update_mode,
                    "decode_ms_per_tok": gen_res.get("decode_ms_per_tok"),
                    "accuracy": score,
                    "exact_pass": exact_pass,
                    "num_generated": gen_res["num_generated"],
                    "hit_eos": gen_res["hit_eos"],
                    "hit_stop_newline": gen_res.get("hit_stop_newline", False),
                    "is_degenerate": degen["is_degenerate"],
                    "peak_vram_mb": gen_res["peak_vram_mb"],
                    "actual_path": gen_res["actual_path"],
                    "status": "ok",
                }
                append_jsonl(rec_path, rec)
                append_jsonl_gz(
                    gen_path,
                    {
                        "model_kind": args.model_kind,
                        "haystack_mode": "official_ruler_diverse",
                        "post_fork_difficulty": difficulty,
                        "prefix_len": prefix_len,
                        "k_post_chunks": k_chunks,
                        "sample_idx": s_idx,
                        "variant": var,
                        "ttt_update_mode": ttt_update_mode,
                        "expected": [val],
                        "stale_val": stale_val if difficulty == "hard" else None,
                        "generated_ids": gen_res["generated_ids"],
                        "decoded_text": decoded,
                        "accuracy": score,
                    },
                )
                append_jsonl_gz(
                    trace_path,
                    {
                        "model_kind": args.model_kind,
                        "prefix_len": prefix_len,
                        "k_post_chunks": k_chunks,
                        "sample_idx": s_idx,
                        "variant": var,
                        "ttt_update_mode": ttt_update_mode,
                        "token_ids": gen_res["generated_ids"],
                        "step_max_logits": gen_res["step_max_logits"],
                    },
                )
                newly_written += 1

    return {"newly_written": newly_written, "haystack_mode": "official_ruler_diverse", "prose_source": prose_src}


@torch.no_grad()
def _eval_doc_chunk_ppl(
    model_kind: str,
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: Sequence[Any],
    proj_w: Sequence[Optional[torch.Tensor]],
    *,
    variant: str,
    chunk_size: int,
    doc_ids: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
    ttt_update_mode: str = "chunk_sgd",
    ridge_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute causal next-token NLL/PPL chunk-by-chunk across a long document."""
    clear_cuda_memory()
    total_len = int(doc_ids.shape[0])
    eng = _create_engine_for_model(
        model_kind, model, base_cfg, conv_w, proj_w,
        variant=variant, chunk_size=chunk_size, max_kv_len=total_len + 32, device=device, dtype=dtype,
        ttt_update_mode=ttt_update_mode, ridge_kwargs=ridge_kwargs,
        max_batch_size=1,
    )
    chunk_nlls: List[float] = []
    chunk_counts: List[int] = []
    try:
        eng.register_request(0)
        if model_kind == "llama3_ttt_ntp":
            slot_id = eng._get_slot(0)
            is_ridge_eval = (
                eng.backend_name == "official_ridge_ref"
                or (
                    eng.backend_name in ("dualpage", "dualpage_ridge")
                    and getattr(eng, "ttt_update_mode", "chunk_sgd") == "closed_form_ridge"
                )
            )
            if is_ridge_eval:
                # Chunk-by-chunk causal ridge adaptation: chunk 0 uses W_0; chunk c >= 1 uses
                # ridge state fit on chunks 0..c-1 (trimmed to last_k + shift tokens).
                n_full_c = max(1, (total_len + chunk_size - 1) // chunk_size)
                n_ttt = eng.config.num_ttt_layers
                rk = ridge_kwargs or {}
                r_last_k = rk.get("ridge_last_k", getattr(eng.ttt_backend, "ridge_last_k", None))
                r_shift = int(rk.get("ridge_shift", getattr(eng.ttt_backend, "ridge_shift", 1)))
                keep_hist = (int(r_last_k) + max(0, r_shift)) if r_last_k is not None else None
                hist_dev = torch.device("cpu") if device.type == "cuda" else device
                z_hist: List[Optional[torch.Tensor]] = [None] * n_ttt
                t_hist: List[Optional[torch.Tensor]] = [None] * n_ttt
                h_chunks: List[torch.Tensor] = []
                slot_1 = torch.tensor([slot_id], device=device, dtype=torch.int32)

                for c_idx in range(n_full_c):
                    s0 = c_idx * chunk_size
                    s1 = min(total_len, (c_idx + 1) * chunk_size)
                    ids_c = doc_ids[s0:s1].unsqueeze(0).to(device)
                    input_embeds_c = eng.model.model.embed_tokens(ids_c)
                    hidden = input_embeds_c
                    new_z_c: List[torch.Tensor] = []
                    new_t_c: List[torch.Tensor] = []

                    for layer_idx, layer in enumerate(eng.model.model.layers):
                        residual = hidden
                        hidden = residual + eng._attention_prefill(
                            layer, layer_idx, layer.input_layernorm(hidden), slot_id, s0
                        )
                        residual = hidden
                        x = layer.post_attention_layernorm(hidden)
                        if layer_idx in eng.ttt_layer_to_idx:
                            t_idx = eng.ttt_layer_to_idx[layer_idx]
                            mlp = layer.mlp
                            z = (F.silu(mlp.gate_proj(x)) * mlp.up_proj(x)).squeeze(0)
                            target = (
                                x.squeeze(0)
                                if eng.config.ttt_target == "hidden_states"
                                else input_embeds_c.squeeze(0)
                            )
                            new_z_c.append(z.detach().to(hist_dev))
                            new_t_c.append(target.detach().to(hist_dev))
                            if c_idx == 0:
                                mlp_out = torch.matmul(z, eng.ttt_backend.w_down_0[t_idx].T)
                            elif eng.backend_name == "official_ridge_ref":
                                mlp_out = eng.ttt_backend.eval_sequence(0, t_idx, z)
                            else:
                                meta = eng.ttt_backend._get_meta(0)
                                n_comm = int(eng.ttt_backend.page_pool.num_committed_pages[slot_id].item())
                                pids = [
                                    int(eng.ttt_backend.page_pool.page_table[slot_id, p].item())
                                    for p in range(n_comm)
                                ]
                                ez, ey, ee = eng.ttt_backend._assemble_existing_chunks(t_idx, pids)
                                unscaled = eng.ttt_backend._eval_dual_unscaled(
                                    t_idx, meta.anchor_id, z, ez, ey, ee
                                )
                                mlp_out = eng.ttt_backend._apply_norm_preserve(
                                    t_idx, slot_1, unscaled
                                ).to(z.dtype)
                            hidden = residual + mlp_out.unsqueeze(0)
                        else:
                            hidden = residual + layer.mlp(x)
                    h_chunks.append(hidden[0].detach())

                    for t_idx in range(n_ttt):
                        zc = new_z_c[t_idx]
                        tc = new_t_c[t_idx]
                        z_cat = zc if z_hist[t_idx] is None else torch.cat([z_hist[t_idx], zc], dim=0)
                        t_cat = tc if t_hist[t_idx] is None else torch.cat([t_hist[t_idx], tc], dim=0)
                        if keep_hist is not None and z_cat.shape[0] > keep_hist:
                            z_cat = z_cat[-keep_hist:]
                            t_cat = t_cat[-keep_hist:]
                        z_hist[t_idx] = z_cat
                        t_hist[t_idx] = t_cat
                    del new_z_c, new_t_c

                    if (c_idx < n_full_c - 1) or (n_full_c == 1):
                        if eng.backend_name == "official_ridge_ref":
                            eng.ttt_backend.fit_prefill(
                                req_id=0,
                                z_by_layer=z_hist,  # type: ignore[arg-type]
                                t_by_layer=t_hist,  # type: ignore[arg-type]
                            )
                        else:
                            eng.ttt_backend.commit_closed_form_ridge_prefill(
                                req_id=0,
                                z_by_layer=z_hist,  # type: ignore[arg-type]
                                t_by_layer=t_hist,  # type: ignore[arg-type]
                            )
                h_pre = torch.cat(h_chunks, dim=0)
                # Run a 4-token decode_step probe after prefill so CUDA compiles & verifies
                # `triton_flash_dual_ttt` end-to-end and enables exact logit parity vs official_ridge_ref.
                eng.kv_cache.seq_lens[slot_id] = total_len
                probe_toks = doc_ids[-min(4, total_len):].to(device)
                probe_logits: List[torch.Tensor] = []
                for pt in probe_toks:
                    lg = eng.decode_step(pt.view(1), [0], use_cuda_graph=False)
                    probe_logits.append(lg[0].detach().float().cpu())
                decode_probe_logits: Optional[torch.Tensor] = (
                    torch.stack(probe_logits, dim=0) if probe_logits else None
                )
            else:
                decode_probe_logits = None
                # LlamaTTTNTPDualPageEngine.prefill invokes layer submodules directly without calling
                # Layer.forward(), so execute the exact layer loop to obtain all-token pre-norm states.
                ids = doc_ids.unsqueeze(0).to(device)
                input_embeds = eng.model.model.embed_tokens(ids)
                hidden = input_embeds
                for layer_idx, layer in enumerate(eng.model.model.layers):
                    residual = hidden
                    hidden = residual + eng._attention_prefill(
                        layer, layer_idx, layer.input_layernorm(hidden), slot_id, 0
                    )
                    residual = hidden
                    x = layer.post_attention_layernorm(hidden)
                    if layer_idx in eng.ttt_layer_to_idx:
                        t_idx = eng.ttt_layer_to_idx[layer_idx]
                        mlp = layer.mlp
                        z = (F.silu(mlp.gate_proj(x)) * mlp.up_proj(x)).squeeze(0)
                        target = (
                            x.squeeze(0)
                            if eng.config.ttt_target == "hidden_states"
                            else input_embeds.squeeze(0)
                        )
                        if eng.backend_name == "static_llama":
                            mlp_out = torch.matmul(z, eng.ttt_backend.w_down_0[t_idx].T)
                        elif eng.backend_name in ("official_seq", "official_seq_bf16"):
                            mlp_out = eng.ttt_backend[t_idx].forward_sequence(z, target, req_id=0)
                        elif eng.backend_name in ("pllm_fp32", "cow_pllm_fp32", "rw_ttt_bf16", "cow_rw_ttt_bf16"):
                            mlp_out = eng.ttt_backend.prefill_single_layer(
                                t_idx, 0, z, target, update_chunk_pos=(t_idx == eng.config.num_ttt_layers - 1)
                            )
                        else:
                            mlp_out = eng._prefill_dualpage_single_layer(t_idx, 0, z, target)[0]
                        hidden = residual + mlp_out.unsqueeze(0)
                    else:
                        hidden = residual + layer.mlp(x)
                h_pre = hidden[0].detach()
        else:
            decode_probe_logits = None
            _, h_pre = eng.prefill(doc_ids.to(device), req_id=0, return_hidden_pre_norm=True)

        normed_h = eng.model.model.norm(h_pre)
        lm_w = eng.model.lm_head.weight
        lm_b = getattr(eng.model.lm_head, "bias", None)
        n_chunks = total_len // chunk_size
        targets = doc_ids.to(device)
        for c_idx in range(n_chunks):
            s0 = c_idx * chunk_size
            s1 = (c_idx + 1) * chunk_size
            # Predict target[s0+1:s1] from normed_h[s0:s1-1]
            if s1 - s0 <= 1:
                continue
            sum_nll = 0.0
            cnt = 0
            # Sequence sub-tiling prevents huge [C, V] activations on 151K vocab
            step_t = 128
            for p0 in range(s0, s1 - 1, step_t):
                p1 = min(s1 - 1, p0 + step_t)
                logits_blk = F.linear(normed_h[p0:p1], lm_w, lm_b).float()
                nll_blk = F.cross_entropy(logits_blk, targets[p0 + 1 : p1 + 1], reduction="sum")
                sum_nll += float(nll_blk.item())
                cnt += (p1 - p0)
            chunk_nlls.append(sum_nll / max(1, cnt))
            chunk_counts.append(cnt)
        total_cnt = sum(chunk_counts)
        total_nll = sum(n * c for n, c in zip(chunk_nlls, chunk_counts)) / max(1, total_cnt)
        ppl = float(math.exp(min(30.0, total_nll)))
        out: Dict[str, Any] = {
            "mean_nll": round(total_nll, 6),
            "ppl": round(ppl, 4),
            "chunk_nlls": [round(x, 6) for x in chunk_nlls],
            "chunk_ppls": [round(float(math.exp(min(30.0, x))), 4) for x in chunk_nlls],
            "num_chunks": len(chunk_nlls),
            "tokens_scored": total_cnt,
            "actual_path": extract_actual_path(eng),
            "ridge_telemetry": _extract_ridge_telemetry(eng, ttt_update_mode),
            "peak_vram_mb": round(get_peak_vram_mb(), 2),
        }
        if decode_probe_logits is not None:
            out["decode_probe_tokens"] = int(decode_probe_logits.shape[0])
            out["_decode_probe_logits"] = decode_probe_logits
        return out
    finally:
        eng.close()
        clear_cuda_memory()


def run_longbench_or_ppl(
    args: argparse.Namespace,
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: Sequence[Any],
    proj_w: Sequence[Optional[torch.Tensor]],
    tokenizer: Any,
    *,
    out_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    budget: WallBudget,
) -> Dict[str, Any]:
    """Long-document chunk-by-chunk perplexity (PG-19 / WikiText-103 with fallback)."""
    rec_path = out_dir / "m1_ppl_records.jsonl"
    key_fields = ("model_kind", "mode", "doc_id", "doc_len", "variant", "ttt_update_mode")
    done = _load_m1_done_keys(rec_path, key_fields) if args.resume else set()

    max_docs = args.max_docs if args.max_docs is not None else (2 if args.preset == "cpu_smoke" else 4)
    chunk_size = _resolve_m1_chunk_size(args)
    ttt_update_mode = _resolve_ttt_update_mode(args)
    ridge_kwargs = _build_ridge_kwargs(args)

    default_ppl_len = 64 if args.synthetic else (4096 if args.preset == "l4_pilot" else 8192)
    if getattr(args, "ppl_lengths", None):
        doc_lengths = parse_int_list(args.ppl_lengths, [default_ppl_len])
    elif args.lengths:
        doc_lengths = parse_int_list(args.lengths, [default_ppl_len])
    else:
        doc_lengths = [default_ppl_len]

    docs, doc_src = load_long_docs(
        max_docs,
        min_chars=0 if args.synthetic else max(doc_lengths) * 6,
        offline_only=args.synthetic,
    )
    if args.model_kind == "qwen3_baseline":
        variants = ["static"]
    elif args.model_kind == "llama3_ttt_ntp" and ttt_update_mode == "closed_form_ridge":
        variants = parse_str_list(args.variants, ["static", "official_ridge_ref", "dualpage_ridge"])
    else:
        variants = parse_str_list(
            args.variants,
            ["static", "dualpage"] if args.preset == "cpu_smoke" else ["static", "dualpage", "pllm_fp32", "official_seq_bf16"],
        )
    newly_written = 0
    ref_decode_logits: Dict[Tuple[str, int], torch.Tensor] = {}

    for doc_len in doc_lengths:
        for doc in docs:
            toks = tokenizer.encode(doc["text"], add_special_tokens=False)
            if len(toks) < doc_len:
                reps = (doc_len // max(1, len(toks))) + 2
                toks = (toks * reps)[:doc_len]
            else:
                toks = toks[:doc_len]
            doc_ids = torch.tensor(toks, dtype=torch.long)
            if args.model_kind == "llama3_ttt_ntp":
                doc_ids, _ = _ensure_bos_prefix(tokenizer, doc_ids)
                doc_ids = doc_ids[:doc_len]

            for var in variants:
                rkey = _normalize_m1_key(
                    key_fields,
                    (args.model_kind, "longbench_or_ppl", doc["doc_id"], doc_len, var, ttt_update_mode),
                )
                if rkey in done:
                    continue
                if budget.check_exhausted(reserve_s=15.0):
                    return {
                        "newly_written": newly_written,
                        "doc_source": doc_src,
                        "doc_lengths": doc_lengths,
                        "ttt_update_mode": ttt_update_mode,
                        "budget_exhausted": True,
                    }

                res = _eval_doc_chunk_ppl(
                    args.model_kind, model, base_cfg, conv_w, proj_w,
                    variant=var, chunk_size=chunk_size, doc_ids=doc_ids, device=device, dtype=dtype,
                    ttt_update_mode=ttt_update_mode, ridge_kwargs=ridge_kwargs,
                )
                probe_t = res.pop("_decode_probe_logits", None)
                doc_key = (str(doc["doc_id"]), int(doc_len))
                if probe_t is not None:
                    if var == "official_ridge_ref":
                        ref_decode_logits[doc_key] = probe_t
                    elif var == "dualpage_ridge" and doc_key in ref_decode_logits:
                        ref_t = ref_decode_logits[doc_key]
                        diff = (probe_t - ref_t).float()
                        res["decode_logit_max_abs_err"] = round(float(diff.abs().max().item()), 6)
                        res["decode_logit_rel_l2"] = round(
                            float(diff.norm().item() / max(1e-9, float(ref_t.norm().item()))), 6
                        )
                        res["decode_probe_top1_match"] = round(
                            float((probe_t.argmax(dim=-1) == ref_t.argmax(dim=-1)).float().mean().item()), 4
                        )
                delta_first_to_last = (
                    round(res["chunk_nlls"][-1] - res["chunk_nlls"][0], 6)
                    if len(res["chunk_nlls"]) >= 2
                    else 0.0
                )
                rec = {
                    "model_kind": args.model_kind,
                    "mode": "longbench_or_ppl",
                    "doc_id": doc["doc_id"],
                    "doc_source": doc_src,
                    "doc_len": doc_len,
                    "chunk_size": chunk_size,
                    "variant": var,
                    "ttt_update_mode": ttt_update_mode,
                    "ridge_params": ridge_kwargs if ttt_update_mode == "closed_form_ridge" else None,
                    "chunk_delta_nll": delta_first_to_last,
                    **res,
                    "status": "ok",
                }
                append_jsonl(rec_path, rec)
                newly_written += 1

    return {
        "newly_written": newly_written,
        "doc_source": doc_src,
        "doc_lengths": doc_lengths,
        "ttt_update_mode": ttt_update_mode,
    }


def run_t2_antiswamp(
    args: argparse.Namespace,
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: Sequence[Any],
    proj_w: Sequence[Optional[torch.Tensor]],
    tokenizer: Any,
    *,
    out_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    budget: WallBudget,
) -> Dict[str, Any]:
    """Real-model Track T2 (clip_norm=1e-5) anti-swamping & logit parity audit."""
    rec_path = out_dir / "m1_t2_antiswamp_records.jsonl"
    key_fields = ("model_kind", "mode", "prompt_len", "chunk_size", "clip_norm", "ttt_update_mode")
    done = _load_m1_done_keys(rec_path, key_fields) if args.resume else set()

    chunk_size = args.chunk_size if args.chunk_size is not None else (16 if args.synthetic else 1024)
    default_plen = 3 * chunk_size if args.synthetic else 4 * chunk_size
    if getattr(args, "t2_lengths", None):
        lengths = parse_int_list(args.t2_lengths, [default_plen])
    elif args.lengths:
        lengths = parse_int_list(args.lengths, [default_plen])
    else:
        lengths = [default_plen]

    ttt_update_mode = _resolve_ttt_update_mode(args)
    ridge_kwargs = _build_ridge_kwargs(args)
    clip_norm = 1e-5
    forced_steps = 4 if args.synthetic else 16
    records: List[Dict[str, Any]] = []
    budget_hit = False

    for plen in lengths:
        rkey = _normalize_m1_key(
            key_fields,
            (args.model_kind, "t2_antiswamp", plen, chunk_size, clip_norm, ttt_update_mode),
        )
        if rkey in done:
            continue
        if budget.check_exhausted(reserve_s=15.0):
            budget_hit = True
            break

        text = " ".join(EMBEDDED_CORPUS_PARAGRAPHS) * max(4, (plen // 64) + 2)
        toks = tokenizer.encode(text, add_special_tokens=False)
        if len(toks) < plen + forced_steps + 1:
            reps = ((plen + forced_steps + 1) // max(1, len(toks))) + 2
            toks = toks * reps
        prompt_ids = torch.tensor(toks[:plen], dtype=torch.long)
        forced = [int(toks[min(len(toks) - 1, plen + i)]) for i in range(forced_steps)]

        # Compare DualPage, pLLM FP32, and official_seq_bf16 under Track T2
        dp_logits, dp_path, dp_vram = _run_forced_logit_trace(
            args.model_kind, model, base_cfg, conv_w, proj_w,
            variant="dualpage", chunk_size=chunk_size, prompt_ids=prompt_ids,
            forced_tokens=forced, device=device, dtype=dtype, track="T2", clip_norm=clip_norm,
            ttt_update_mode=ttt_update_mode, ridge_kwargs=ridge_kwargs,
        )
        pllm_logits, _, _ = _run_forced_logit_trace(
            args.model_kind, model, base_cfg, conv_w, proj_w,
            variant="pllm_fp32", chunk_size=chunk_size, prompt_ids=prompt_ids,
            forced_tokens=forced, device=device, dtype=dtype, track="T2", clip_norm=clip_norm,
        )
        bf16_logits, _, _ = _run_forced_logit_trace(
            args.model_kind, model, base_cfg, conv_w, proj_w,
            variant="official_seq_bf16", chunk_size=chunk_size, prompt_ids=prompt_ids,
            forced_tokens=forced, device=device, dtype=dtype, track="T2", clip_norm=clip_norm,
        )
        static_logits, _, _ = _run_forced_logit_trace(
            args.model_kind, model, base_cfg, conv_w, proj_w,
            variant="static", chunk_size=chunk_size, prompt_ids=prompt_ids,
            forced_tokens=forced, device=device, dtype=dtype, track="T2", clip_norm=clip_norm,
        )

        dp_t = torch.stack(dp_logits, dim=0)
        pllm_t = torch.stack(pllm_logits, dim=0)
        bf16_t = torch.stack(bf16_logits, dim=0)
        st_t = torch.stack(static_logits, dim=0)

        # Update retention proxy: cosine similarity of (variant - static) vs (pllm_fp32 - static)
        dp_delta = dp_t - st_t
        pllm_delta = pllm_t - st_t
        bf16_delta = bf16_t - st_t
        dp_norm = float(dp_delta.norm().item())
        pllm_norm = float(pllm_delta.norm().item())
        bf16_norm = float(bf16_delta.norm().item())

        cos_dp_pllm = (
            float(F.cosine_similarity(dp_delta.flatten(), pllm_delta.flatten(), dim=0).item())
            if (dp_norm > 1e-12 and pllm_norm > 1e-12)
            else 1.0
        )
        cos_bf16_pllm = (
            float(F.cosine_similarity(bf16_delta.flatten(), pllm_delta.flatten(), dim=0).item())
            if (bf16_norm > 1e-12 and pllm_norm > 1e-12)
            else 0.0
        )

        rec = {
            "model_kind": args.model_kind,
            "mode": "t2_antiswamp",
            "prompt_len": plen,
            "chunk_size": chunk_size,
            "clip_norm": clip_norm,
            "ttt_update_mode": ttt_update_mode,
            "forced_steps": forced_steps,
            "dp_vs_pllm_logit": rel_err_stats(dp_t, pllm_t),
            "bf16_vs_pllm_logit": rel_err_stats(bf16_t, pllm_t),
            "dp_update_norm_vs_static": round(dp_norm, 6),
            "pllm_update_norm_vs_static": round(pllm_norm, 6),
            "bf16_update_norm_vs_static": round(bf16_norm, 6),
            "dp_retention_ratio": round(dp_norm / max(1e-12, pllm_norm), 6),
            "bf16_retention_ratio": round(bf16_norm / max(1e-12, pllm_norm), 6),
            "dp_delta_cosine_vs_pllm": round(cos_dp_pllm, 6),
            "bf16_delta_cosine_vs_pllm": round(cos_bf16_pllm, 6),
            "dualpage_path": dp_path,
            "peak_vram_mb": round(dp_vram, 2),
        }
        append_jsonl(rec_path, rec)
        records.append(rec)

    res: Dict[str, Any] = {
        "newly_written": len(records),
        "lengths": lengths,
        "ttt_update_mode": ttt_update_mode,
        "records": records,
    }
    if len(records) == 1:
        res["record"] = records[0]
    if budget_hit:
        res["budget_exhausted"] = True
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="DualPage Round 2/3 M1 Benchmarks")
    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=("logit_audit", "ruler13", "post_fork_qa", "longbench_or_ppl", "t2_antiswamp", "all"),
    )
    parser.add_argument(
        "--model-kind",
        type=str,
        default="qwen3_ttt",
        choices=("qwen3_ttt", "qwen3_baseline", "qwen3_select_ttt", "llama3_ttt_ntp"),
    )
    parser.add_argument("--model", type=str, default=None, help="Optional HF model path override")
    parser.add_argument(
        "--preset",
        type=str,
        default="cpu_smoke" if not torch.cuda.is_available() else "l4_pilot",
        choices=("cpu_smoke", "l4_pilot", "g4_marathon", "a100_control", "h100_marathon", "qwen4b_48k_64k"),
    )
    parser.add_argument("--wave", type=str, default="default")
    parser.add_argument("--part", type=str, default="default")
    parser.add_argument("--out-dir", type=str, default="results/m1_benchmarks")
    parser.add_argument("--tasks", type=str, default=None)
    parser.add_argument("--select-tasks", type=str, default=None, help="Optional comma-separated RULER subset for Select-TTT")
    parser.add_argument("--lengths", type=str, default=None)
    parser.add_argument("--t2-lengths", type=str, default=None, help="Comma-separated lengths for t2_antiswamp sweep")
    parser.add_argument("--ppl-lengths", type=str, default=None, help="Comma-separated doc lengths for longbench_or_ppl sweep")
    parser.add_argument("--variants", type=str, default=None)
    parser.add_argument("--samples-per-task", type=int, default=None)
    parser.add_argument("--gen-tokens", type=int, default=48)
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--post-fork-difficulty", type=str, default=None, choices=("easy", "hard"))
    parser.add_argument("--max-docs", type=int, default=None)
    parser.add_argument("--select-tau", type=str, default="0.5,1.0,2.0")
    parser.add_argument("--select-rho", type=float, default=0.1)
    parser.add_argument(
        "--select-top-k",
        type=str,
        default=None,
        help="Comma-separated hard-sparse top-k chunk counts (e.g. '4,8,12' or 'none,4,8,12'); empty for soft",
    )
    parser.add_argument(
        "--select-hard-threshold",
        type=float,
        default=None,
        help="Optional multiplier threshold below which chunks are zeroed (keeping at least 1 chunk)",
    )
    parser.add_argument("--bootstrap-n", type=int, default=10000, help="Bootstrap resamples for paired CI")
    parser.add_argument("--llama-ridge-patch", action="store_true", help="Enable closed-form ridge mode for Llama-3.1-8B-NHS")
    parser.add_argument("--ridge-eta", type=float, default=0.5)
    parser.add_argument("--ridge-lam", type=float, default=1.0)
    parser.add_argument("--ridge-shift", type=int, default=1)
    parser.add_argument("--ridge-last-k", type=int, default=2048, help="Window size for ridge solve (<=0 means full length)")
    parser.add_argument("--ridge-per-layer-eta", action="store_true", default=True)
    parser.add_argument("--no-ridge-per-layer-eta", dest="ridge_per_layer_eta", action="store_false")
    parser.add_argument("--ridge-eta-target", type=float, default=0.1)
    parser.add_argument("--ridge-norm-preserve", action="store_true", default=True)
    parser.add_argument("--no-ridge-norm-preserve", dest="ridge_norm_preserve", action="store_false")
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-batch-seconds", "--wall-budget-s", dest="max_batch_seconds", type=float, default=0.0)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    dtype = dtype_from_str(args.dtype)
    budget = WallBudget(args.max_batch_seconds if args.max_batch_seconds > 0 else (480.0 if device.type == "cuda" else 0.0))

    default_models = {
        "qwen3_ttt": "zhongweixie/inplace-ttt-qwen3-4b-64k-ttt",
        "qwen3_baseline": "zhongweixie/inplace-ttt-qwen3-4b-64k-baseline",
        "qwen3_select_ttt": "zhongweixie/inplace-ttt-qwen3-4b-64k-ttt",
        "llama3_ttt_ntp": "YoungXuan/Llama-3.1-8B-NHS",
    }
    model_name = args.model or default_models[args.model_kind]

    if args.model_kind == "llama3_ttt_ntp":
        model, base_cfg, conv_w, proj_w, tokenizer = load_shared_llama(
            model_name, device=device, dtype=dtype, synthetic=args.synthetic
        )
    else:
        model, base_cfg, conv_w, proj_w, tokenizer = load_shared_qwen3(
            model_name,
            device=device,
            dtype=dtype,
            synthetic=args.synthetic,
            load_ttt_weights=(args.model_kind != "qwen3_baseline"),
        )

    modes = (
        ["logit_audit", "ruler13", "post_fork_qa", "longbench_or_ppl", "t2_antiswamp"]
        if args.mode == "all"
        else [args.mode]
    )

    summary: Dict[str, Any] = {
        "meta": collect_run_metadata({"args": vars(args), "resolved_model": model_name}),
        "modes": {},
    }

    try:
        for m in modes:
            if budget.check_exhausted(reserve_s=5.0):
                break
            if m == "logit_audit" and args.model_kind != "qwen3_baseline":
                recs = run_logit_audit(
                    args, model, base_cfg, conv_w, proj_w, tokenizer,
                    out_dir=out_dir, device=device, dtype=dtype, budget=budget,
                )
                summary["modes"]["logit_audit"] = {"newly_written": len(recs)}
            elif m == "ruler13":
                r13_res = run_ruler13(
                    args, model, base_cfg, conv_w, proj_w, tokenizer,
                    out_dir=out_dir, device=device, dtype=dtype, budget=budget,
                )
                summary["modes"]["ruler13"] = r13_res
                if "paired_stats" in r13_res:
                    summary["paired_stats"] = r13_res["paired_stats"]
            elif m == "post_fork_qa":
                summary["modes"]["post_fork_qa"] = run_post_fork_qa(
                    args, model, base_cfg, conv_w, proj_w, tokenizer,
                    out_dir=out_dir, device=device, dtype=dtype, budget=budget,
                )
            elif m == "longbench_or_ppl":
                summary["modes"]["longbench_or_ppl"] = run_longbench_or_ppl(
                    args, model, base_cfg, conv_w, proj_w, tokenizer,
                    out_dir=out_dir, device=device, dtype=dtype, budget=budget,
                )
            elif m == "t2_antiswamp" and args.model_kind != "qwen3_baseline":
                summary["modes"]["t2_antiswamp"] = run_t2_antiswamp(
                    args, model, base_cfg, conv_w, proj_w, tokenizer,
                    out_dir=out_dir, device=device, dtype=dtype, budget=budget,
                )
    finally:
        release_model_obj(model)

    summary["budget"] = budget.to_dict()
    summary["budget_exhausted"] = budget.exhausted_flag
    summary["kernel_telemetry"] = get_kernel_telemetry()
    meta_name = f"m1_meta_{args.model_kind}_{args.mode}_{args.preset}.json"
    write_json(out_dir / meta_name, summary)
    print(
        f"[M1:{args.model_kind}:{args.mode}:{args.preset}] Done "
        f"exhausted={budget.exhausted_flag} elapsed={budget.elapsed_s():.2f}s -> {out_dir}"
    )


if __name__ == "__main__":
    main()
