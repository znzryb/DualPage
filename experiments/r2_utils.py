"""Shared utilities for DualPage Round 2 experiment scripts (M1–M5).

Keeps existing E1–E6 scripts and `common.py` untouched while providing:
- `WallBudget` for graceful <540s Colab batch exits with `budget_exhausted: true`
- `SyntheticTokenizer` (lossless byte-level tokenizer inside vocab_size=512)
- `bootstrap_ci`, `rel_err_stats`, `clone_config`, `is_oom_error`
- Shared single-load helpers for Qwen3-4B (TTT / baseline), Qwen3-14B, and Llama-3.1-8B-NHS
- Safe real-dataset loaders (`squad`, `hotpot_qa`, `wikitext`/`pg19`, LongBench-v2)
  with deterministic embedded-corpus fallbacks when offline or `--synthetic`
- Fair `SharedPrefixKVCache` sizing helpers and L1-L4 path builders
"""

from __future__ import annotations

import gc
import math
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from common import (
    REPO_DUALPAGE_ROOT,
    clear_cuda_memory,
)

from dualpage import (
    DualPageConfig,
    LlamaTTTNTPDualPageEngine,
    Qwen3DualPageEngine,
    load_llama_ttt_weights_from_checkpoint,
    load_ttt_weights_from_checkpoint,
)


def parse_int_list(raw: Optional[str], default: Sequence[int]) -> List[int]:
    if raw is None or not str(raw).strip():
        return list(default)
    return [int(x.strip()) for x in str(raw).split(",") if x.strip()]


def parse_float_list(raw: Optional[str], default: Sequence[float]) -> List[float]:
    if raw is None or not str(raw).strip():
        return [float(x) for x in default]
    return [float(x.strip()) for x in str(raw).split(",") if x.strip()]


def parse_str_list(raw: Optional[str], default: Sequence[str]) -> List[str]:
    if raw is None or not str(raw).strip():
        return list(default)
    return [x.strip() for x in str(raw).split(",") if x.strip()]


def parse_optional_int_list(raw: Optional[str], default: Sequence[Optional[int]]) -> List[Optional[int]]:
    if raw is None or not str(raw).strip():
        return list(default)
    out: List[Optional[int]] = []
    for tok in str(raw).split(","):
        s = tok.strip().lower()
        if not s:
            continue
        if s in ("none", "full", "all", "-1"):
            out.append(None)
        else:
            out.append(int(s))
    return out


def is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return ("out of memory" in msg) or ("cuda error: out of memory" in msg)


def gpu_vram_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.get_device_properties(0).total_memory) / (1024.0 ** 3)


def dtype_from_str(name: str) -> torch.dtype:
    m = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    key = name.lower()
    if key not in m:
        raise ValueError(f"Unsupported dtype {name!r}")
    return m[key]


class WallBudget:
    """Graceful wall-clock budget tracker for <540s Colab batches."""

    def __init__(self, max_seconds: Optional[float]) -> None:
        self.start = time.perf_counter()
        self.max_seconds = None if (max_seconds is None or max_seconds <= 0) else float(max_seconds)
        self.exhausted_flag = False

    def elapsed_s(self) -> float:
        return time.perf_counter() - self.start

    def remaining_s(self) -> Optional[float]:
        if self.max_seconds is None:
            return None
        return max(0.0, self.max_seconds - self.elapsed_s())

    def check_exhausted(self, reserve_s: float = 0.0) -> bool:
        if self.max_seconds is None:
            return False
        if (self.elapsed_s() + reserve_s) >= self.max_seconds:
            self.exhausted_flag = True
            return True
        return False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_batch_seconds": self.max_seconds,
            "elapsed_s": round(self.elapsed_s(), 3),
            "budget_exhausted": self.exhausted_flag,
        }


def clone_config(base_cfg: DualPageConfig, **overrides: Any) -> DualPageConfig:
    """Rebuild a DualPageConfig with clean field overrides."""
    data = asdict(base_cfg)
    data.update(overrides)
    if "ttt_layers" in data:
        data["ttt_layers"] = tuple(int(x) for x in data["ttt_layers"])
    return DualPageConfig(**data)


def rel_err_stats(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-6) -> Dict[str, float]:
    af = a.detach().float()
    bf = b.detach().float()
    diff = (af - bf).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    denom = torch.clamp(bf.abs().max(), min=eps)
    max_rel = float((diff.max() / denom).item())
    cos = float(F.cosine_similarity(af.flatten(), bf.flatten(), dim=0).item())
    return {
        "max_abs_err": max_abs,
        "mean_abs_err": mean_abs,
        "max_rel_err": max_rel,
        "cosine_sim": cos,
    }


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, float]:
    """Deterministic percentile bootstrap CI for a sequence of scalar scores."""
    vals = [float(v) for v in values]
    n = len(vals)
    if n == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0}
    mean_v = sum(vals) / float(n)
    if n == 1:
        return {"mean": mean_v, "ci_low": mean_v, "ci_high": mean_v, "n": 1}

    rng = random.Random(seed)
    means: List[float] = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += vals[rng.randrange(n)]
        means.append(s / float(n))
    means.sort()
    lo_idx = max(0, min(n_boot - 1, int(math.floor((alpha / 2.0) * (n_boot - 1)))))
    hi_idx = max(0, min(n_boot - 1, int(math.ceil((1.0 - alpha / 2.0) * (n_boot - 1)))))
    return {
        "mean": round(mean_v, 6),
        "ci_low": round(means[lo_idx], 6),
        "ci_high": round(means[hi_idx], 6),
        "n": n,
    }


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(float(v) for v in values)
    if len(s) == 1:
        return s[0]
    pos = (float(q) / 100.0) * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def extract_vram_breakdown(engine: Any) -> Dict[str, float]:
    """Compute exact allocated pool bytes for TTT state vs KV cache (in MiB)."""
    mb = 1024.0 ** 2
    kv_bytes = int(engine.kv_cache.memory_bytes()) if getattr(engine, "kv_cache", None) is not None else 0
    sh_kv_bytes = (
        int(engine.shared_kv_cache.memory_bytes())
        if getattr(engine, "shared_kv_cache", None) is not None
        else 0
    )
    tb = engine.ttt_backend
    ttt_bytes = 0
    effective_ttt_bytes = 0
    if hasattr(tb, "memory_bytes"):
        ttt_bytes = int(tb.memory_bytes())
        effective_ttt_bytes = ttt_bytes
    elif hasattr(tb, "page_pool"):
        pool_bytes = int(tb.page_pool.memory_bytes())
        anchor_bytes = int(tb.anchor_pool.memory_bytes(include_base=False)) if hasattr(tb, "anchor_pool") else 0
        slab_bytes = 0
        if getattr(tb, "anchor_slab", None) is not None:
            slab_bytes += int(tb.anchor_slab.numel() * tb.anchor_slab.element_size())
        if getattr(tb, "delta_slab", None) is not None:
            slab_bytes += int(tb.delta_slab.numel() * tb.delta_slab.element_size())
        ttt_bytes = pool_bytes + anchor_bytes + slab_bytes
        # Effective bytes = actually referenced physical pages + non-base anchors
        if tb.page_pool.pool_size > 0:
            used_frac = float(tb.page_pool.num_used_pages) / float(tb.page_pool.pool_size)
            effective_ttt_bytes = int(round(used_frac * pool_bytes)) + anchor_bytes
        else:
            effective_ttt_bytes = anchor_bytes
    return {
        "ttt_state_mb": round(ttt_bytes / mb, 3),
        "ttt_effective_mb": round(effective_ttt_bytes / mb, 3),
        "kv_cache_mb": round((kv_bytes + sh_kv_bytes) / mb, 3),
        "static_kv_mb": round(kv_bytes / mb, 3),
        "shared_kv_mb": round(sh_kv_bytes / mb, 3),
    }


def extract_actual_path(engine: Any) -> str:
    tel = engine.get_telemetry()
    ttt = tel.get("ttt", {})
    if isinstance(ttt, dict):
        return str(ttt.get("actual_execution_path", engine.backend_name))
    return engine.backend_name


class SyntheticTokenizer:
    """Lossless byte-level tokenizer fitting inside `vocab_size=512` for `--synthetic` runs."""

    def __init__(self, vocab_size: int = 512) -> None:
        self.vocab_size = int(vocab_size)
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        raw = text.encode("utf-8", errors="replace")
        ids = [4 + int(b) for b in raw]
        if add_special_tokens:
            ids = [self.bos_token_id] + ids
        return ids

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        bs = bytearray()
        for tid in token_ids:
            i = int(tid)
            if skip_special_tokens and i < 4:
                continue
            if 4 <= i < 260:
                bs.append(i - 4)
        return bs.decode("utf-8", errors="replace")


# Deterministic embedded fallback corpus (offline-safe & reproducible)
EMBEDDED_CORPUS_PARAGRAPHS: List[str] = [
    (
        "Distributed language model serving systems must balance HBM bandwidth, KV cache capacity, "
        "and dynamic batching under tight latency SLOs. When requests share long system prompts or "
        "documents, prefix caching eliminates redundant prefill compute and reduces duplicated attention state."
    ),
    (
        "Test-time training layers maintain fast weights updated across chunks of context tokens. "
        "In-Place TTT applies chunk-wise outer-product updates to MLP down-projection matrices using "
        "five-tap intra-chunk convolutions and learned target projections, enabling linear-time state evolution."
    ),
    (
        "Primal-Dual virtualization represents a fast-weight delta as a paged sum of rank-chunk factors. "
        "Reading Dual pages directly avoids materializing per-request dense weight matrices during early "
        "generation, while promoting to a Primal anchor becomes advantageous once committed tokens exceed the crossover."
    ),
    (
        "Continuous batching interleaves incoming prefill requests with running decode iterations. "
        "Phase skew arises when concurrent requests reach chunk boundaries on different steps, turning "
        "batched matrix multiplications into fragmented updates unless boundary commits are decoupled."
    ),
    (
        "Speculative decoding verifies draft trees against target models and rejects invalid branches. "
        "Rolling back stateful layers typically requires dense snapshots or replay, whereas immutable "
        "Dual page chains rewind in constant time by decrementing reference counts and resetting pointers."
    ),
    (
        "Long-context benchmarks probe retrieval, variable tracking, aggregation, and multi-hop QA. "
        "Needle-in-a-haystack tests evaluate whether rare key-value pairs buried at arbitrary depths "
        "remain accessible after tens of thousands of distractor tokens and multiple chunk transitions."
    ),
    (
        "Modern GPU accelerators exhibit rising compute-to-bandwidth ratios across generations. "
        "On Ada, Ampere, and Blackwell architectures, tiled split-reduction kernels maximize SM occupancy "
        "by dividing long page histories across threadblocks and exploiting L2 cache broadcast for shared pages."
    ),
    (
        "Query-conditioned selective test-time training scores document chunks against prompt tokens using "
        "blockwise log-sum-exp normalization. Each concurrent query can weight or skip chunks independently "
        "while sharing a single physical copy of the document representations in Dual page memory."
    ),
]


EMBEDDED_QA_PAIRS: List[Dict[str, str]] = [
    {
        "context": (
            "The Aurora observatory opened in 1998 in northern Chile under director Dr. Elena Alvarez. "
            "Its primary mirror spans 6.5 meters and uses adaptive optics calibrated every night."
        ),
        "question": "Who directed the Aurora observatory when it opened?",
        "answer": "Elena Alvarez",
    },
    {
        "context": (
            "Helios Robotics delivered 42 autonomous warehouse carts to the Rotterdam port facility. "
            "Each cart runs on solid-state lithium packs charged at station Delta-7."
        ),
        "question": "Which charging station powers the autonomous carts?",
        "answer": "Delta-7",
    },
    {
        "context": (
            "During the 2019 Baltic oceanographic survey, the research vessel Meridian recorded a "
            "peak salinity reading of 14.3 PSU near the Gotland Deep trench at midnight."
        ),
        "question": "What peak salinity reading did the Meridian record?",
        "answer": "14.3 PSU",
    },
    {
        "context": (
            "Professor Kenji Sato published the lattice cryptography standard known as KyberLite "
            "at the Zurich Security Symposium, reducing public key sizes to 640 bytes."
        ),
        "question": "What is the public key size of KyberLite?",
        "answer": "640 bytes",
    },
    {
        "context": (
            "The cedar bridge in Maple Valley was rebuilt by engineer Marcus Hale after the spring flood. "
            "Local records list its total steel span as 188 meters painted dark emerald."
        ),
        "question": "Who rebuilt the cedar bridge in Maple Valley?",
        "answer": "Marcus Hale",
    },
    {
        "context": (
            "Astronomers tracking comet Halcyon-B predicted its closest solar approach on October 14 "
            "from the Canberra deep-space dish using an orbital period of 73 years."
        ),
        "question": "What is the orbital period of comet Halcyon-B?",
        "answer": "73 years",
    },
]


def load_qa_pool(dataset_name: str, max_items: int, *, offline_only: bool = False) -> Tuple[List[Dict[str, str]], str]:
    """Load real HF `squad` or `hotpot_qa` QA items with deterministic embedded fallback."""
    if not offline_only:
        try:
            from datasets import load_dataset

            items: List[Dict[str, str]] = []
            if dataset_name == "squad":
                ds = load_dataset("rajpurkar/squad", split="validation")
                for row in ds:
                    answers = row.get("answers", {}).get("text", [])
                    if not answers:
                        continue
                    items.append(
                        {
                            "context": str(row["context"]),
                            "question": str(row["question"]),
                            "answer": str(answers[0]),
                        }
                    )
                    if len(items) >= max_items:
                        break
            elif dataset_name == "hotpot_qa":
                ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
                for row in ds:
                    ctx_titles = row.get("context", {}).get("title", [])
                    ctx_sents = row.get("context", {}).get("sentences", [])
                    parts = [
                        f"{t}: {' '.join(ss)}"
                        for t, ss in zip(ctx_titles, ctx_sents)
                    ]
                    ans = str(row.get("answer", "")).strip()
                    if not ans or not parts:
                        continue
                    items.append(
                        {
                            "context": "\n".join(parts),
                            "question": str(row["question"]),
                            "answer": ans,
                        }
                    )
                    if len(items) >= max_items:
                        break
            if items:
                return items, f"hf:{dataset_name}"
        except Exception:
            pass
    # Deterministic fallback
    out: List[Dict[str, str]] = []
    for i in range(max_items):
        out.append(dict(EMBEDDED_QA_PAIRS[i % len(EMBEDDED_QA_PAIRS)]))
    return out, f"fallback_embedded:{dataset_name}"


def load_long_docs(
    max_docs: int,
    *,
    min_chars: int = 0,
    offline_only: bool = False,
) -> Tuple[List[Dict[str, str]], str]:
    """Load real long documents (PG-19 / WikiText-103) with deterministic fallback."""
    target_chars = max(0, int(min_chars))
    if not offline_only:
        for ds_name, cfg_name, split, text_key in (
            ("emozilla/pg19-test", None, "test", "text"),
            ("Salesforce/wikitext", "wikitext-103-raw-v1", "validation", "text"),
        ):
            try:
                from datasets import load_dataset

                ds = (
                    load_dataset(ds_name, split=split, streaming=True)
                    if cfg_name is None
                    else load_dataset(ds_name, cfg_name, split=split, streaming=True)
                )
                docs: List[Dict[str, str]] = []
                buf: List[str] = []
                pg19_min = max(4000, target_chars)
                pg19_cap = max(120000, target_chars)
                wt_min = max(40000, target_chars)
                for row in ds:
                    t = str(row.get(text_key, "")).strip()
                    if not t:
                        continue
                    if ds_name.endswith("pg19-test"):
                        if len(t) >= pg19_min:
                            docs.append({"doc_id": f"pg19_{len(docs)}", "text": t[:pg19_cap]})
                    else:
                        buf.append(t)
                        if sum(len(x) for x in buf) >= wt_min:
                            docs.append({"doc_id": f"wt103_{len(docs)}", "text": "\n".join(buf)})
                            buf = []
                    if len(docs) >= max_docs:
                        break
                if docs:
                    return docs, f"hf:{ds_name}"
            except Exception:
                continue

    docs = []
    base = "\n\n".join(EMBEDDED_CORPUS_PARAGRAPHS)
    for i in range(max_docs):
        rotated = (
            EMBEDDED_CORPUS_PARAGRAPHS[i % len(EMBEDDED_CORPUS_PARAGRAPHS) :]
            + EMBEDDED_CORPUS_PARAGRAPHS[: i % len(EMBEDDED_CORPUS_PARAGRAPHS)]
        )
        chunk = "\n\n".join(rotated) + "\n\n"
        reps = max(25, (target_chars // max(1, len(chunk))) + 2)
        text = chunk * reps + base
        docs.append({"doc_id": f"embedded_doc_{i}", "text": text})
    return docs, "fallback_embedded:long_docs"


def load_shared_qwen3(
    model_name: str,
    device: torch.device,
    dtype: torch.dtype,
    *,
    synthetic: bool = False,
    load_ttt_weights: bool = True,
    strict_ttt: bool = False,
    seed: int = 99,
) -> Tuple[Any, DualPageConfig, List[torch.Tensor], List[Optional[torch.Tensor]], Any]:
    """Load real Qwen3-4B (TTT or baseline) ONCE, or construct a tiny synthetic Qwen3 model."""
    if strict_ttt and (synthetic or not load_ttt_weights):
        raise ValueError("Strict TTT requires real checkpoint weights")
    if synthetic:
        cfg = DualPageConfig.tiny_test(
            d_model=64,
            d_ff=128,
            num_hidden_layers=4,
            ttt_layers=(0, 2),
            chunk_size=16,
            max_batch_size=32,
            page_pool_size=256,
            max_pages_per_request=32,
        )
        eng = Qwen3DualPageEngine.from_synthetic(
            cfg, vocab_size=512, backend="static_qwen3", max_kv_len=1024, device=device, dtype=dtype, seed=seed
        )
        model = eng.model
        conv_w = eng.conv_w_layers
        proj_w = eng.proj_w_layers
        eng.kv_cache = None  # type: ignore[assignment]
        eng.ttt_backend = None
        return model, cfg, conv_w, proj_w, SyntheticTokenizer(vocab_size=512)

    from transformers import AutoConfig, AutoTokenizer, Qwen3ForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    hf_cfg = AutoConfig.from_pretrained(model_name, trust_remote_code=False)
    dp_cfg = DualPageConfig.from_hf_config(hf_cfg)
    model = Qwen3ForCausalLM.from_pretrained(
        model_name,
        config=hf_cfg,
        torch_dtype=dtype,
    ).to(device=device, dtype=dtype).eval()

    if load_ttt_weights:
        try:
            conv_w, proj_w = load_ttt_weights_from_checkpoint(
                model_name,
                dp_cfg.ttt_layers,
                device=device,
                dtype=dtype,
            )
        except Exception:
            if strict_ttt:
                raise
            # Graceful fallback for no-TTT baseline checkpoints
            conv_w = [
                torch.zeros((dp_cfg.d_model, 1, 5), device=device, dtype=dtype)
                for _ in dp_cfg.ttt_layers
            ]
            proj_w = [None for _ in dp_cfg.ttt_layers]
    else:
        conv_w = [
            torch.zeros((dp_cfg.d_model, 1, 5), device=device, dtype=dtype)
            for _ in dp_cfg.ttt_layers
        ]
        proj_w = [None for _ in dp_cfg.ttt_layers]

    if strict_ttt:
        from b1_checkpoint import verify_weights

        if not dp_cfg.ttt_mode or not dp_cfg.ttt_proj or not dp_cfg.ttt_conv:
            raise ValueError("B1 requires active TTT convolution and projection")
        verify_weights(conv_w, proj_w, dp_cfg.ttt_layers)
    return model, dp_cfg, conv_w, proj_w, tokenizer


def load_shared_qwen3_14b(
    model_name: str,
    device: torch.device,
    dtype: torch.dtype,
    *,
    synthetic: bool = False,
    seed: int = 123,
) -> Tuple[Any, DualPageConfig, List[torch.Tensor], List[Optional[torch.Tensor]], Any, bool]:
    """Load real Qwen/Qwen3-14B with documented random-init TTT adapter weights (scaling test)."""
    if synthetic:
        cfg = DualPageConfig.tiny_test(
            d_model=64,
            d_ff=128,
            num_hidden_layers=6,
            ttt_layers=(0, 2, 4),
            chunk_size=16,
            max_batch_size=32,
            page_pool_size=256,
            max_pages_per_request=32,
        )
        eng = Qwen3DualPageEngine.from_synthetic(
            cfg, vocab_size=512, backend="static_qwen3", max_kv_len=1024, device=device, dtype=dtype, seed=seed
        )
        model = eng.model
        gen = torch.Generator(device="cpu").manual_seed(seed)
        scale_p = 1.0 / (cfg.d_model ** 0.5)
        conv_w = [
            (torch.randn((cfg.d_model, 1, 5), generator=gen) * 0.2).to(device=device, dtype=dtype).contiguous()
            for _ in range(cfg.num_hidden_layers)
        ]
        proj_w = [
            (torch.randn((cfg.d_model, cfg.d_model), generator=gen) * scale_p).to(device=device, dtype=dtype).contiguous()
            for _ in range(cfg.num_hidden_layers)
        ]
        eng.kv_cache = None  # type: ignore[assignment]
        eng.ttt_backend = None
        return model, cfg, conv_w, proj_w, SyntheticTokenizer(vocab_size=512), True

    from transformers import AutoConfig, AutoTokenizer, Qwen3ForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    hf_cfg = AutoConfig.from_pretrained(model_name, trust_remote_code=False)
    dp_cfg = DualPageConfig.from_hf_config(hf_cfg, ttt_layers=(0, 6, 12, 18, 24, 30), chunk_size=1024)
    model = Qwen3ForCausalLM.from_pretrained(
        model_name,
        config=hf_cfg,
        torch_dtype=dtype,
    ).to(device=device, dtype=dtype).eval()

    # No public 14B In-Place TTT checkpoint exists; synthesize deterministic adapters matching 4B init stats
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n_all = dp_cfg.num_hidden_layers
    conv_w = [
        (torch.randn((dp_cfg.d_model, 1, 5), generator=gen) * 0.2).to(device=device, dtype=dtype).contiguous()
        for _ in range(n_all)
    ]
    scale_p = 1.0 / (dp_cfg.d_model ** 0.5)
    proj_w: List[Optional[torch.Tensor]] = [
        (torch.randn((dp_cfg.d_model, dp_cfg.d_model), generator=gen) * scale_p).to(device=device, dtype=dtype).contiguous()
        for _ in range(n_all)
    ]
    return model, dp_cfg, conv_w, proj_w, tokenizer, True


def load_shared_llama(
    model_name: str,
    device: torch.device,
    dtype: torch.dtype,
    *,
    synthetic: bool = False,
    seed: int = 99,
) -> Tuple[Any, DualPageConfig, List[Optional[torch.Tensor]], List[Optional[torch.Tensor]], Any]:
    """Load real `YoungXuan/Llama-3.1-8B-NHS` ONCE, or construct a tiny synthetic Llama-TTT-NTP model."""
    if synthetic:
        cfg = DualPageConfig.tiny_test(
            d_model=64,
            d_ff=128,
            num_hidden_layers=4,
            ttt_layers=(0, 2),
            chunk_size=16,
            max_batch_size=32,
            page_pool_size=256,
            max_pages_per_request=32,
            ttt_lr=0.3,
            ttt_conv=False,
            ttt_predict_mode="next",
            ttt_inner_opt="specnorm",
            ttt_norm_preserve=True,
            rms_norm_eps=1e-5,
        )
        eng = LlamaTTTNTPDualPageEngine.from_synthetic(
            cfg, vocab_size=512, backend="static_llama", max_kv_len=1024, device=device, dtype=dtype, seed=seed
        )
        model = eng.model
        conv_w = eng.conv_w_layers
        proj_w = eng.proj_w_layers
        eng.kv_cache = None  # type: ignore[assignment]
        eng.ttt_backend = None
        return model, cfg, conv_w, proj_w, SyntheticTokenizer(vocab_size=512)

    from transformers import AutoConfig, AutoTokenizer, LlamaForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    hf_cfg = AutoConfig.from_pretrained(model_name, trust_remote_code=False)
    dp_cfg = DualPageConfig.from_hf_config(
        hf_cfg,
        ttt_conv=False,
        ttt_predict_mode="next",
        ttt_inner_opt="specnorm",
        ttt_norm_preserve=True,
    )
    # Match preset default if checkpoint config doesn't define ttt_lr
    if not hasattr(hf_cfg, "ttt_lr") and (not isinstance(hf_cfg, dict) or "ttt_lr" not in hf_cfg):
        dp_cfg = clone_config(dp_cfg, ttt_lr=0.3)

    model = LlamaForCausalLM.from_pretrained(
        model_name,
        config=hf_cfg,
        torch_dtype=dtype,
    ).to(device=device, dtype=dtype).eval()
    conv_w, proj_w = load_llama_ttt_weights_from_checkpoint(
        model_name,
        dp_cfg.ttt_layers,
        load_conv=False,
        device=device,
        dtype=dtype,
    )
    return model, dp_cfg, conv_w, proj_w, tokenizer


def release_model_obj(model: Any) -> None:
    if model is not None and hasattr(model, "to"):
        try:
            model.to("cpu")
        except Exception:
            pass
    del model
    gc.collect()
    clear_cuda_memory()


def build_shared_kv_prefix_len_safe(prompt_len: int, suffix_headroom: int, max_kv_len: int) -> int:
    return max(suffix_headroom, max_kv_len - prompt_len + 16)
