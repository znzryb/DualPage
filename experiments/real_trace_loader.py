#!/usr/bin/env python3
"""Production Real-Trace Loader for DualPage Round 7 (Mooncake Tool-Agent & Qwen-Bailian Coder).

Implements deterministic, zero-truncation, unbiased slicing and collision-free
`hash_id -> token_ids` mapping for:
  1. Mooncake FAST'25 Tool-Agent (`toolagent_trace.jsonl`, 512-tok blocks):
     Contiguous cold-start slices S1@15%, S2@45%, S3@75% (`n=100`, `in+out <= 16384`).
  2. Qwen-Bailian Coder (`qwen_coder_blksz_16.jsonl`, 16-tok blocks):
     Unbiased whole-session random downsampling across single-turn + multi-turn sessions
     (`seeds={42, 123, 777}`, `n >= 40`, `in+out <= 16384`), merged chronologically.

Guarantees:
  - 100% raw `output_length` preserved (`max_new_tokens == raw["output_length"]`, zero truncation).
  - Exact proportional scaling of raw arrival timestamps to `target_qps` (starting at `0.0 ms`).
  - Mathematically collision-free, stateless base-B + splitmix64 `hash_id -> tokens` bijection.
  - Causal `C=1024`-aligned longest shared `prefix_key` extraction (cold-start requests carry
    `prefix_key=None`) plus causal `publish_prefixes` on first-seen publisher requests for
    zero-double-prefill multi-turn & shared-prefix caching.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

EXP_DIR = Path(__file__).resolve().parent
SRC_DIR = EXP_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dualpage.serving_engine import RequestSpec


WORKLOAD_MOONCAKE = "Mooncake-ToolAgent"
WORKLOAD_QWEN_CODER = "Qwen-Bailian-Coder"

CHUNK_SIZE_C = 1024
MAX_CONTEXT_TOKENS = 16384
QWEN3_VOCAB_SIZE = 151936

MOONCAKE_BLOCK_SIZE = 512
QWEN_CODER_BLOCK_SIZE = 16

MOONCAKE_SLICE_FRACS: Dict[str, float] = {
    "S1": 0.15,
    "S2": 0.45,
    "S3": 0.75,
}

RAW_TRACE_SHA256: Dict[str, str] = {
    "toolagent_trace.jsonl": "48a2db1a13d3bc05e6330140c64f604ba366df20d3c9e128b5c35a01c1fa5f71",
    "qwen_coder_blksz_16.jsonl": "3d74974cebb7bccb69b1ca6ea210a44d9a3033443c0271ed015327284dea1aff",
}

# In-process cache keyed by (resolved_path, size, mtime_ns) so repeated slice loads are instant
_RAW_FILE_CACHE: Dict[Tuple[str, int, int], Tuple[str, List[Dict[str, Any]]]] = {}
_QWEN_SESSION_CACHE: Dict[
    Tuple[str, int, int],
    Tuple[Dict[Any, List[int]], Dict[int, Any]],
] = {}
_BLOCK_TOKEN_CACHE: Dict[Tuple[Any, int, int], Tuple[int, ...]] = {}


def sha256_file(path: Union[str, Path]) -> str:
    """Compute lowercase 64-hex SHA-256 of a file."""
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            buf = f.read(1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _load_raw_jsonl_cached(path: Union[str, Path]) -> Tuple[str, List[Dict[str, Any]]]:
    p = Path(path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Trace file not found: {p}")
    st = p.stat()
    cache_key = (str(p), int(st.st_size), int(st.st_mtime_ns))
    cached = _RAW_FILE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    h = hashlib.sha256()
    rows: List[Dict[str, Any]] = []
    with p.open("rb") as f:
        for line_no, raw_bytes in enumerate(f, start=1):
            h.update(raw_bytes)
            text = raw_bytes.decode("utf-8").strip()
            if not text:
                continue
            obj = json.loads(text)
            if not isinstance(obj, dict):
                raise ValueError(f"{p}:{line_no}: expected JSON object, got {type(obj).__name__}")
            rows.append(obj)
    digest = h.hexdigest()
    _RAW_FILE_CACHE[cache_key] = (digest, rows)
    return digest, rows


def _normalize_hid_to_uint(hid: Any) -> int:
    """Deterministic injective map from integer/string hash_id to a non-negative integer."""
    if isinstance(hid, int) and not isinstance(hid, bool):
        # Zigzag encode signed ints injectively into non-negative ints (non-negative -> 2*h)
        return (hid << 1) if hid >= 0 else ((-hid << 1) - 1)
    digest = hashlib.blake2b(f"str:{hid!r}".encode("utf-8"), digest_size=8).digest()
    # Set high bit to avoid colliding with small integer hash_ids
    return (1 << 63) | int.from_bytes(digest, "little")


def hash_id_to_tokens(
    hid: Any,
    block_size: int,
    *,
    vocab_size: int = QWEN3_VOCAB_SIZE,
) -> Tuple[int, ...]:
    """Deterministic, mathematically collision-free `hash_id -> token_ids` bijection.

    Encodes the normalized integer `u` in base `base` across the first `min(8, block_size)`
    token slots (providing > 510^8 > 2^64 distinct codes even at `vocab_size=512`), then fills
    the remaining block tokens with a deterministic splitmix64 stream in `[lo, lo + base - 1]`.
    """
    blk_sz = int(block_size)
    v_sz = int(vocab_size)
    if blk_sz <= 0:
        raise ValueError(f"block_size must be positive, got {blk_sz}")
    if v_sz < 16:
        raise ValueError(f"vocab_size must be >= 16, got {v_sz}")

    cache_key = (hid, blk_sz, v_sz)
    cached = _BLOCK_TOKEN_CACHE.get(cache_key)
    if cached is not None:
        return cached

    if v_sz >= 1000:
        lo = 100
        hi = v_sz - 100
    else:
        lo = 1
        hi = v_sz - 1
    base = max(2, hi - lo)

    u = _normalize_hid_to_uint(hid)
    n_digits = min(8, blk_sz)
    toks: List[int] = [0] * blk_sz
    rem_u = u
    for i in range(n_digits):
        toks[i] = lo + int(rem_u % base)
        rem_u //= base

    # Deterministic splitmix64 fill for remaining tokens
    state = (u ^ 0x9E3779B97F4A7C15 ^ (blk_sz * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
    for i in range(n_digits, blk_sz):
        state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z = z ^ (z >> 31)
        toks[i] = lo + int(z % base)

    tup = tuple(toks)
    _BLOCK_TOKEN_CACHE[cache_key] = tup
    return tup


def reconstruct_prompt_ids(
    row: Dict[str, Any],
    *,
    block_size: int,
    vocab_size: int = QWEN3_VOCAB_SIZE,
    row_index: int = 0,
) -> List[int]:
    """Reconstruct exact-length `prompt_ids` from `input_length` and `hash_ids`."""
    in_len = int(row["input_length"])
    hids = row.get("hash_ids")
    if not isinstance(hids, list):
        raise ValueError(f"Row {row_index} missing list field `hash_ids`")
    if in_len <= 0:
        raise ValueError(f"Row {row_index} has non-positive input_length={in_len}")

    n_full = in_len // block_size
    rem = in_len - n_full * block_size
    if len(hids) < n_full:
        raise ValueError(
            f"Row {row_index}: hash_ids len {len(hids)} < required full blocks {n_full}"
        )

    prompt: List[int] = []
    for b_idx in range(n_full):
        prompt.extend(hash_id_to_tokens(hids[b_idx], block_size, vocab_size=vocab_size))

    if rem > 0:
        if n_full < len(hids):
            tail_blk = hash_id_to_tokens(hids[n_full], block_size, vocab_size=vocab_size)
            prompt.extend(tail_blk[:rem])
        else:
            # Synthesize deterministic partial tail if trace omits final partial block hash_id
            synth_tail_hid = ("__tail__", int(row_index), int(n_full), int(rem))
            tail_blk = hash_id_to_tokens(synth_tail_hid, block_size, vocab_size=vocab_size)
            prompt.extend(tail_blk[:rem])

    if len(prompt) != in_len:
        raise AssertionError(f"Prompt length mismatch: {len(prompt)} != {in_len}")
    return prompt


def reconstruct_qwen_sessions(
    raw_rows: Sequence[Dict[str, Any]],
) -> Tuple[Dict[Any, List[int]], Dict[int, Any]]:
    """Reconstruct complete Qwen-Bailian sessions from `chat_id` & `parent_chat_id`."""
    parent_by_chat: Dict[Any, Any] = {}
    chat_by_idx: List[Any] = []
    for idx, row in enumerate(raw_rows):
        cid = row.get("chat_id", idx)
        pid = row.get("parent_chat_id")
        chat_by_idx.append(cid)
        if cid not in parent_by_chat:
            parent_by_chat[cid] = pid

    root_cache: Dict[Any, Any] = {}

    def _find_root(cid: Any) -> Any:
        if cid in root_cache:
            return root_cache[cid]
        path: List[Any] = []
        cur = cid
        seen: Set[Any] = set()
        while True:
            if cur in root_cache:
                root = root_cache[cur]
                break
            seen.add(cur)
            path.append(cur)
            par = parent_by_chat.get(cur)
            if par in (None, -1, "") or par == cur or par in seen:
                root = cur
                break
            if par not in parent_by_chat:
                root = ("parent_root", par)
                break
            cur = par
        for node in path:
            root_cache[node] = root
        return root

    sessions: Dict[Any, List[int]] = {}
    row_to_session: Dict[int, Any] = {}
    for idx, cid in enumerate(chat_by_idx):
        root = _find_root(cid)
        sessions.setdefault(root, []).append(idx)
        row_to_session[idx] = root
    return sessions, row_to_session


def _scale_arrival_times_ms(raw_timestamps: Sequence[float], target_qps: float) -> List[float]:
    """Proportionally scale raw timestamps to exact `target_qps`, starting at `0.0 ms`."""
    qps = float(target_qps)
    if qps <= 0.0:
        raise ValueError(f"target_qps must be > 0, got {target_qps}")
    n = len(raw_timestamps)
    if n == 0:
        return []
    if n == 1:
        return [0.0]

    ts = [float(t) for t in raw_timestamps]
    t0 = ts[0]
    raw_span = ts[-1] - t0
    target_span_ms = (float(n - 1) / qps) * 1000.0
    if raw_span > 0.0:
        out = [((t - t0) / raw_span) * target_span_ms for t in ts]
        out[0] = 0.0
        # Enforce non-decreasing against floating-point noise
        for i in range(1, n):
            if out[i] < out[i - 1]:
                out[i] = out[i - 1]
        return out
    return [(float(i) / qps) * 1000.0 for i in range(n)]


def _chunk_signature(tokens: Sequence[int]) -> bytes:
    """Fast collision-resistant digest of one `chunk_size` token chunk."""
    h = hashlib.blake2b(digest_size=16)
    h.update(",".join(str(t) for t in tokens).encode("ascii"))
    return h.digest()


def _make_prefix_key(trace_tag: str, prefix_tuple: Tuple[bytes, ...]) -> Tuple[str, str]:
    h = hashlib.blake2b(digest_size=8)
    for dig in prefix_tuple:
        h.update(dig)
    return (trace_tag, f"c{len(prefix_tuple)}_{h.hexdigest()}")


def build_causal_trace_specs(
    selected_rows: Sequence[Dict[str, Any]],
    selected_line_indices: Sequence[int],
    *,
    workload: str,
    trace_tag: str,
    block_size: int,
    target_qps: float,
    chunk_size: int = CHUNK_SIZE_C,
    vocab_size: int = QWEN3_VOCAB_SIZE,
) -> Tuple[List[RequestSpec], Dict[Tuple[Any, ...], List[int]], Dict[str, Any]]:
    """Convert selected chronological raw trace rows into `RequestSpec`s with causal `publish_prefixes`."""
    n = len(selected_rows)
    if n != len(selected_line_indices):
        raise ValueError("selected_rows and selected_line_indices must have equal length")

    prompts: List[List[int]] = []
    outputs: List[int] = []
    raw_ts: List[float] = []
    for raw_idx, row in zip(selected_line_indices, selected_rows):
        in_len = int(row["input_length"])
        out_len = int(row["output_length"])
        if out_len <= 0:
            raise ValueError(f"Row {raw_idx} has non-positive output_length={out_len}")
        prompts.append(
            reconstruct_prompt_ids(row, block_size=block_size, vocab_size=vocab_size, row_index=raw_idx)
        )
        outputs.append(out_len)
        raw_ts.append(float(row["timestamp"]))

    arrivals_ms = _scale_arrival_times_ms(raw_ts, target_qps=target_qps)

    # Pass 1: Causal longest-prefix match at exact `chunk_size` granularity
    c_sz = int(chunk_size)
    seen_owner: Dict[Tuple[bytes, ...], int] = {}
    matched_prefix: List[Optional[Tuple[bytes, ...]]] = [None] * n
    hit_prefixes: Set[Tuple[bytes, ...]] = set()

    hits = 0
    sub_cnt = 0
    c1_2_cnt = 0
    c3_plus_cnt = 0
    miss_cnt = 0
    tot_in_toks = 0
    tot_reused_toks = 0

    for i, prompt in enumerate(prompts):
        in_len = len(prompt)
        tot_in_toks += in_len
        n_full_c = in_len // c_sz
        sigs = tuple(_chunk_signature(prompt[k * c_sz : (k + 1) * c_sz]) for k in range(n_full_c))

        matched_c = 0
        matched_pt: Optional[Tuple[bytes, ...]] = None
        for p in range(n_full_c, 0, -1):
            pt = sigs[:p]
            if pt in seen_owner:
                matched_c = p
                matched_pt = pt
                break

        if matched_c > 0 and matched_pt is not None:
            hits += 1
            matched_prefix[i] = matched_pt
            hit_prefixes.add(matched_pt)
            reused = matched_c * c_sz
            tot_reused_toks += reused
            suf_c = (in_len - reused) // c_sz
            if suf_c == 0:
                sub_cnt += 1
            elif suf_c <= 2:
                c1_2_cnt += 1
            else:
                c3_plus_cnt += 1
        else:
            miss_cnt += 1

        for p in range(1, n_full_c + 1):
            pt = sigs[:p]
            if pt not in seen_owner:
                seen_owner[pt] = i

    # Pass 2: Assign canonical prefix keys, `common_prefixes`, and causal `publish_prefixes`
    pt_to_key: Dict[Tuple[bytes, ...], Tuple[Any, ...]] = {}
    common_prefixes: Dict[Tuple[Any, ...], List[int]] = {}
    publish_by_req: Dict[int, List[Tuple[int, Tuple[Any, ...]]]] = {}

    for pt in sorted(hit_prefixes, key=lambda x: (seen_owner[x], len(x))):
        pk = _make_prefix_key(trace_tag, pt)
        pt_to_key[pt] = pk
        owner_i = seen_owner[pt]
        pub_len = len(pt) * c_sz
        common_prefixes[pk] = list(prompts[owner_i][:pub_len])
        publish_by_req.setdefault(owner_i, []).append((pub_len, pk))

    specs: List[RequestSpec] = []
    for i in range(n):
        mp = matched_prefix[i]
        pk = pt_to_key[mp] if mp is not None else None
        pubs_raw = publish_by_req.get(i)
        pubs = sorted(pubs_raw, key=lambda x: x[0]) if pubs_raw else None
        specs.append(
            RequestSpec(
                req_id=i,
                prefix_key=pk,
                prompt_ids=prompts[i],
                max_new_tokens=int(outputs[i]),
                arrival_step=i,
                arrival_time_ms=float(arrivals_ms[i]),
                fork_parent_id=None,
                rollback_steps=0,
                rollback_at_step=None,
                expected_remaining_steps=int(outputs[i]),
                publish_prefixes=pubs,
            )
        )

    tok_reuse_pct = (100.0 * float(tot_reused_toks) / float(tot_in_toks)) if tot_in_toks > 0 else 0.0
    out_mean = (sum(outputs) / float(n)) if n > 0 else 0.0
    stats_summary = {
        "workload": workload,
        "num_requests": n,
        "hits": hits,
        "tok_reuse_pct": round(tok_reuse_pct, 3),
        "sub": sub_cnt,
        "c1_2": c1_2_cnt,
        "c3_plus": c3_plus_cnt,
        "miss": miss_cnt,
        "raw_input_max": max((len(p) for p in prompts), default=0),
        "raw_output_max": max(outputs, default=0),
        "raw_output_mean": round(out_mean, 3),
        "raw_context_max": max((len(p) + o for p, o in zip(prompts, outputs)), default=0),
        "num_unique_shared_prefixes": len(common_prefixes),
        "expected_prefix_hits": hits,
        "expected_cold_starts": miss_cnt,
    }
    return specs, common_prefixes, stats_summary


def load_mooncake_slice(
    path: Union[str, Path],
    slice_id: str,
    target_qps: float = 1.0,
    *,
    max_context: int = MAX_CONTEXT_TOKENS,
    num_requests: int = 100,
    vocab_size: int = QWEN3_VOCAB_SIZE,
    chunk_size: int = CHUNK_SIZE_C,
) -> Tuple[List[RequestSpec], Dict[Tuple[Any, ...], List[int]], Dict[str, Any]]:
    """Load an unbiased contiguous Mooncake FAST'25 Tool-Agent slice (`S1`, `S2`, or `S3`)."""
    sid = str(slice_id).strip().upper()
    if sid not in MOONCAKE_SLICE_FRACS:
        raise ValueError(
            f"Unknown Mooncake slice_id={slice_id!r}; expected one of {tuple(MOONCAKE_SLICE_FRACS.keys())}"
        )
    if int(num_requests) <= 0:
        raise ValueError(f"num_requests must be > 0, got {num_requests}")
    if int(max_context) <= 0:
        raise ValueError(f"max_context must be > 0, got {max_context}")

    src_sha, raw_rows = _load_raw_jsonl_cached(path)
    n_raw = len(raw_rows)
    frac = MOONCAKE_SLICE_FRACS[sid]
    start_idx = int(n_raw * frac)

    selected_indices: List[int] = []
    selected_rows: List[Dict[str, Any]] = []
    for idx in range(start_idx, n_raw):
        r = raw_rows[idx]
        if int(r["input_length"]) + int(r["output_length"]) <= int(max_context):
            selected_indices.append(idx)
            selected_rows.append(r)
            if len(selected_rows) >= int(num_requests):
                break

    if len(selected_rows) < int(num_requests):
        raise ValueError(
            f"Mooncake slice {sid}@{frac} yielded only {len(selected_rows)} < {num_requests} eligible rows"
        )

    specs, common_prefixes, stats_summary = build_causal_trace_specs(
        selected_rows,
        selected_indices,
        workload=WORKLOAD_MOONCAKE,
        trace_tag=f"mc_{sid}",
        block_size=MOONCAKE_BLOCK_SIZE,
        target_qps=float(target_qps),
        chunk_size=int(chunk_size),
        vocab_size=int(vocab_size),
    )
    meta: Dict[str, Any] = {
        "workload": WORKLOAD_MOONCAKE,
        "slice_id": sid,
        "start_frac": frac,
        "start_offset": start_idx,
        "source_path": str(Path(path).resolve()),
        "source_sha256": src_sha,
        "selected_line_indices": selected_indices,
        "zero_output_truncation": True,
        "truncated_requests": 0,
        "max_context_tokens": int(max_context),
        "target_qps": float(target_qps),
        "chunk_size": int(chunk_size),
        "block_size": MOONCAKE_BLOCK_SIZE,
        **stats_summary,
    }
    return specs, common_prefixes, meta


def load_qwen_coder_slice(
    path: Union[str, Path],
    seed: int,
    target_qps: float = 0.5,
    *,
    max_context: int = MAX_CONTEXT_TOKENS,
    min_requests: int = 40,
    vocab_size: int = QWEN3_VOCAB_SIZE,
    chunk_size: int = CHUNK_SIZE_C,
) -> Tuple[List[RequestSpec], Dict[Tuple[Any, ...], List[int]], Dict[str, Any]]:
    """Load an unbiased whole-session random-downsampled Qwen-Bailian Coder slice."""
    sd = int(seed)
    if int(min_requests) <= 0:
        raise ValueError(f"min_requests must be > 0, got {min_requests}")
    if int(max_context) <= 0:
        raise ValueError(f"max_context must be > 0, got {max_context}")

    p = Path(path).resolve()
    src_sha, raw_rows = _load_raw_jsonl_cached(p)
    st = p.stat()
    sess_cache_key = (str(p), int(st.st_size), int(st.st_mtime_ns))
    cached_sess = _QWEN_SESSION_CACHE.get(sess_cache_key)
    if cached_sess is None:
        cached_sess = reconstruct_qwen_sessions(raw_rows)
        _QWEN_SESSION_CACHE[sess_cache_key] = cached_sess
    sessions_map, _ = cached_sess

    # Keep only complete sessions whose every turn fits within physical max_context (<= 16384)
    eligible_sessions: List[Any] = [
        sk
        for sk, idxs in sessions_map.items()
        if all(
            int(raw_rows[i]["input_length"]) + int(raw_rows[i]["output_length"]) <= int(max_context)
            for i in idxs
        )
    ]
    if not eligible_sessions:
        raise ValueError(f"No eligible Qwen-Coder sessions within max_context={max_context}")

    rng = random.Random(sd)
    shuffled = list(eligible_sessions)
    rng.shuffle(shuffled)

    picked_sessions: List[Any] = []
    selected_indices: List[int] = []
    for sk in shuffled:
        picked_sessions.append(sk)
        selected_indices.extend(sessions_map[sk])
        if len(selected_indices) >= int(min_requests):
            break

    # Chronologically merge all selected turns (exact raw arrival order)
    selected_indices.sort(key=lambda i: (float(raw_rows[i]["timestamp"]), i))
    selected_rows = [raw_rows[i] for i in selected_indices]

    num_sessions = len(picked_sessions)
    num_multi_turn = sum(1 for sk in picked_sessions if len(sessions_map[sk]) >= 2)
    num_single_turn = sum(1 for sk in picked_sessions if len(sessions_map[sk]) == 1)

    specs, common_prefixes, stats_summary = build_causal_trace_specs(
        selected_rows,
        selected_indices,
        workload=WORKLOAD_QWEN_CODER,
        trace_tag=f"qc_s{sd}",
        block_size=QWEN_CODER_BLOCK_SIZE,
        target_qps=float(target_qps),
        chunk_size=int(chunk_size),
        vocab_size=int(vocab_size),
    )
    meta: Dict[str, Any] = {
        "workload": WORKLOAD_QWEN_CODER,
        "slice_id": f"seed{sd}",
        "seed": sd,
        "num_sessions": num_sessions,
        "num_multi_turn_sessions": num_multi_turn,
        "num_single_turn_sessions": num_single_turn,
        "source_path": str(p),
        "source_sha256": src_sha,
        "selected_line_indices": selected_indices,
        "zero_output_truncation": True,
        "truncated_requests": 0,
        "max_context_tokens": int(max_context),
        "target_qps": float(target_qps),
        "chunk_size": int(chunk_size),
        "block_size": QWEN_CODER_BLOCK_SIZE,
        **stats_summary,
    }
    return specs, common_prefixes, meta


__all__ = [
    "CHUNK_SIZE_C",
    "MAX_CONTEXT_TOKENS",
    "MOONCAKE_BLOCK_SIZE",
    "MOONCAKE_SLICE_FRACS",
    "QWEN3_VOCAB_SIZE",
    "QWEN_CODER_BLOCK_SIZE",
    "RAW_TRACE_SHA256",
    "WORKLOAD_MOONCAKE",
    "WORKLOAD_QWEN_CODER",
    "build_causal_trace_specs",
    "hash_id_to_tokens",
    "load_mooncake_slice",
    "load_qwen_coder_slice",
    "reconstruct_prompt_ids",
    "reconstruct_qwen_sessions",
    "sha256_file",
]
