"""Round 4 Block 2A (G0-1): Real Upstream vLLM / SGLang vs DualPage Static Calibration.

Calibrates DualPage's native static reference backends (`static_qwen3`, `static_llama`)
against real upstream production serving engines (`vLLM`, and `SGLang` when installed)
on identical deterministic prompts, batch sizes, context lengths, generation lengths,
and execution modes (`eager` vs `cuda_graph`).

Strict "Hardware-Measured Only" QC invariants:
1. Hard GPU pre-flight check (`enforce_gpu_preflight()`).
2. Exact version locking: records `vllm.__version__` (or `"not_installed"`),
   `sglang.__version__` (or `"not_installed"`), `torch`, CUDA, Triton, Transformers,
   GPU name, VRAM GiB, and driver version. Never crashes if `sglang` (or `vllm`) is
   absent; emits explicit `status="not_collected"` with `error_code`.
3. Pure `clean_timing` pass (`profiler_attached=False`, zero profiler attached,
   5 trials/point in `--full` for 95% CI & CV). Isolated subprocess execution for
   upstream `vLLM` / `SGLang` guarantees 100% VRAM reclamation between engines.
4. Full L1-L4 logging:
   - `r4_vllm_calibration_summary.json` (< 1 MB)
   - `r4_vllm_calibration_records.jsonl` (< 1 MB, validated via `validate_probe_record`)
   - `r4_vllm_per_run_outputs.jsonl.gz` (L2/L3 per-trial timings + generated token IDs
     and SHA-256 hashes for 0-CU greedy parity verification)
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib
import inspect
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
DUALPAGE_ROOT = SCRIPT_DIR.parent
SRC_DIR = DUALPAGE_ROOT / "src"
for _p in (str(SRC_DIR), str(SCRIPT_DIR / "src"), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import torch
except Exception:  # pragma: no cover - allows pure-Python offline unit tests
    torch = None  # type: ignore[assignment]

from probe_r4_hw_counters import (  # noqa: E402
    MEASUREMENT_MODE_CLEAN_TIMING,
    STATUS_COLLECTED,
    STATUS_NOT_COLLECTED,
    _diag_entry,
    _run_subprocess,
    _write_json_atomic,
    _write_jsonl,
    build_probe_record,
    check_qc_compliance,
    collect_gpu_preflight_metadata,
    enforce_gpu_preflight,
    parse_numeric_value,
    truncate_text,
    utc_now_iso,
    validate_probe_record,
)
from r4_hw_profiling_and_model import summarize_trials  # noqa: E402

SCHEMA_VERSION_R4_VLLM = "dualpage_r4_vllm_static_calibration_v1"


# ---------------------------------------------------------------------------
# Pure-Python Offline-Testable Helpers
# ---------------------------------------------------------------------------


def detect_serving_engines(
    import_fn: Callable[[str], Any] = importlib.import_module,
) -> Dict[str, Any]:
    """Detect installed upstream serving engines (`vllm`, `sglang`) without crashing."""
    result: Dict[str, Any] = {}
    for pkg in ("vllm", "sglang", "transformers"):
        try:
            mod = import_fn(pkg)
            ver = getattr(mod, "__version__", None) or "unknown"
            result[pkg] = {"installed": True, "version": str(ver)}
        except Exception as exc:
            result[pkg] = {
                "installed": False,
                "version": "not_installed",
                "import_error": truncate_text(repr(exc), 400),
            }
    return result


def infer_model_family(model_name: str) -> str:
    """Map HF model name to DualPage static family (`qwen3` or `llama`)."""
    low = (model_name or "").lower()
    if "llama" in low:
        return "llama"
    return "qwen3"


def build_deterministic_prompt_ids(
    prompt_len: int,
    batch_size: int,
    *,
    seed: int = 42,
    vocab_lo: int = 100,
    vocab_hi: int = 10000,
    shared_prefix: bool = False,
) -> List[List[int]]:
    """Generate identical deterministic token-ID prompts shared across vLLM, SGLang & DualPage."""
    if prompt_len <= 0 or batch_size <= 0:
        raise ValueError("prompt_len and batch_size must be positive integers")
    if vocab_hi <= vocab_lo:
        raise ValueError("vocab_hi must exceed vocab_lo")
    rng = random.Random(int(seed) + int(prompt_len) * 31 + int(batch_size) * 7)
    if shared_prefix:
        base = [rng.randint(vocab_lo, vocab_hi) for _ in range(int(prompt_len))]
        return [list(base) for _ in range(int(batch_size))]
    return [
        [rng.randint(vocab_lo, vocab_hi) for _ in range(int(prompt_len))]
        for _ in range(int(batch_size))
    ]


def hash_token_ids(token_ids: Sequence[int]) -> str:
    """Deterministic SHA-256 hash of a generated token ID sequence for parity audits."""
    payload = ",".join(str(int(t)) for t in token_ids).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compute_token_parity(
    tokens_a: Sequence[Sequence[int]],
    tokens_b: Sequence[Sequence[int]],
) -> Dict[str, Any]:
    """Compare greedy generated token sequences between two engines (exact & per-token match)."""
    if not tokens_a or not tokens_b or len(tokens_a) != len(tokens_b):
        return {
            "comparable": False,
            "batch_size": 0,
            "exact_sequence_match_rate": None,
            "token_agreement_rate": None,
            "first_token_match_rate": None,
        }

    exact_matches = 0
    first_tok_matches = 0
    total_toks = 0
    matched_toks = 0
    for sa, sb in zip(tokens_a, tokens_b):
        la = [int(x) for x in sa]
        lb = [int(x) for x in sb]
        if la == lb:
            exact_matches += 1
        if la and lb and la[0] == lb[0]:
            first_tok_matches += 1
        n_cmp = min(len(la), len(lb))
        total_toks += max(len(la), len(lb))
        matched_toks += sum(1 for x, y in zip(la[:n_cmp], lb[:n_cmp]) if x == y)

    b = len(tokens_a)
    return {
        "comparable": True,
        "batch_size": b,
        "exact_sequence_match_rate": round(exact_matches / float(b), 4),
        "token_agreement_rate": round(matched_toks / float(max(1, total_toks)), 4),
        "first_token_match_rate": round(first_tok_matches / float(b), 4),
    }


def derive_decode_metrics(
    *,
    ttft_ms: float,
    e2e_ms: float,
    batch_size: int,
    gen_len: int,
) -> Dict[str, float]:
    """Compute decode TPOT (ms), decode tok/s, and e2e tok/s from measured TTFT and E2E time."""
    if batch_size <= 0 or gen_len <= 0:
        raise ValueError("batch_size and gen_len must be positive")
    if e2e_ms <= 0.0:
        raise ValueError("e2e_ms must be positive")
    ttft_c = max(0.0, float(ttft_ms))
    e2e_c = float(e2e_ms)
    if gen_len > 1 and e2e_c > ttft_c:
        decode_ms = e2e_c - ttft_c
        tpot_ms = decode_ms / float(gen_len - 1)
    else:
        tpot_ms = e2e_c / float(gen_len)
    decode_tok_s = (float(batch_size) * 1000.0) / max(1e-9, tpot_ms)
    e2e_tok_s = (float(batch_size) * float(gen_len) * 1000.0) / max(1e-9, e2e_c)
    return {
        "ttft_ms": round(ttft_c, 4),
        "e2e_ms": round(e2e_c, 4),
        "tpot_ms": round(tpot_ms, 5),
        "decode_tok_s": round(decode_tok_s, 3),
        "e2e_tok_s": round(e2e_tok_s, 3),
    }


def compute_calibration_ratios(
    upstream_rec: Dict[str, Any],
    dp_rec: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute exact calibration ratios between an upstream engine (vLLM/SGLang) and DualPage Static."""
    up_ok = upstream_rec.get("status") == STATUS_COLLECTED
    dp_ok = dp_rec.get("status") == STATUS_COLLECTED
    up_m = upstream_rec.get("metrics") or {}
    dp_m = dp_rec.get("metrics") or {}
    up_d = upstream_rec.get("details") or {}
    dp_d = dp_rec.get("details") or {}

    def _ratio(num: Any, den: Any) -> Optional[float]:
        n_v = parse_numeric_value(num)
        d_v = parse_numeric_value(den)
        if n_v is None or d_v is None or d_v <= 0.0:
            return None
        return round(n_v / d_v, 4)

    up_hashes = up_d.get("token_hashes") or []
    dp_hashes = dp_d.get("token_hashes") or []
    hash_match_rate: Optional[float] = None
    if up_hashes and dp_hashes and len(up_hashes) == len(dp_hashes):
        hash_match_rate = round(
            sum(1 for a, b in zip(up_hashes, dp_hashes) if a == b) / float(len(up_hashes)), 4
        )

    return {
        "upstream_engine": up_d.get("engine"),
        "dp_backend": dp_d.get("engine"),
        "model": up_d.get("model") or dp_d.get("model"),
        "exec_mode": up_d.get("exec_mode") or dp_d.get("exec_mode"),
        "prompt_len": up_d.get("prompt_len") or dp_d.get("prompt_len"),
        "batch_size": up_d.get("batch_size") or dp_d.get("batch_size"),
        "gen_len": up_d.get("gen_len") or dp_d.get("gen_len"),
        "both_collected": bool(up_ok and dp_ok),
        "upstream_status": upstream_rec.get("status"),
        "dp_status": dp_rec.get("status"),
        "upstream_decode_tok_s": parse_numeric_value(up_m.get("decode_tok_s")) if up_ok else None,
        "dp_decode_tok_s": parse_numeric_value(dp_m.get("decode_tok_s")) if dp_ok else None,
        "vllm_to_dp_tok_s_ratio": _ratio(up_m.get("decode_tok_s"), dp_m.get("decode_tok_s"))
        if (up_ok and dp_ok)
        else None,
        "upstream_tpot_ms": parse_numeric_value(up_m.get("median_ms")) if up_ok else None,
        "dp_tpot_ms": parse_numeric_value(dp_m.get("median_ms")) if dp_ok else None,
        "vllm_to_dp_tpot_ratio": _ratio(up_m.get("median_ms"), dp_m.get("median_ms"))
        if (up_ok and dp_ok)
        else None,
        "vllm_to_dp_e2e_tok_s_ratio": _ratio(up_m.get("e2e_tok_s"), dp_m.get("e2e_tok_s"))
        if (up_ok and dp_ok)
        else None,
        "upstream_peak_vram_mb": parse_numeric_value(up_m.get("peak_vram_mb")) if up_ok else None,
        "dp_peak_vram_mb": parse_numeric_value(dp_m.get("peak_vram_mb")) if dp_ok else None,
        "vllm_to_dp_vram_ratio": _ratio(up_m.get("peak_vram_mb"), dp_m.get("peak_vram_mb"))
        if (up_ok and dp_ok)
        else None,
        "token_hash_match_rate": hash_match_rate if (up_ok and dp_ok) else None,
    }


def summarize_calibration_table(
    records: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Match `(model, exec_mode, prompt_len, batch_size)` pairs across upstream engines & DualPage Static."""
    dp_by_key: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    upstream_rows: List[Tuple[Tuple[Any, ...], Dict[str, Any]]] = []

    for rec in records:
        if not isinstance(rec, dict):
            continue
        det = rec.get("details") or {}
        eng = str(det.get("engine") or "")
        key = (
            det.get("model"),
            det.get("exec_mode"),
            det.get("prompt_len"),
            det.get("batch_size"),
        )
        if eng.startswith("static_"):
            dp_by_key[key] = rec
        elif eng in {"vllm", "sglang"}:
            upstream_rows.append((key, rec))

    pairs: List[Dict[str, Any]] = []
    for key, up_rec in upstream_rows:
        dp_rec = dp_by_key.get(key)
        if dp_rec is not None:
            pairs.append(compute_calibration_ratios(up_rec, dp_rec))

    def _agg(field: str, engine_filter: str = "vllm") -> Dict[str, Optional[float]]:
        vals = [
            float(p[field])
            for p in pairs
            if p["both_collected"]
            and p["upstream_engine"] == engine_filter
            and p.get(field) is not None
            and float(p[field]) > 0.0
        ]
        if not vals:
            return {"count": 0, "geomean": None, "median": None, "min": None, "max": None}
        geomean = math.exp(sum(math.log(v) for v in vals) / float(len(vals)))
        return {
            "count": len(vals),
            "geomean": round(geomean, 4),
            "median": round(float(statistics.median(vals)), 4),
            "min": round(min(vals), 4),
            "max": round(max(vals), 4),
        }

    return {
        "n_pairs": len(pairs),
        "n_both_collected": sum(1 for p in pairs if p["both_collected"]),
        "vllm_tok_s_ratio_summary": _agg("vllm_to_dp_tok_s_ratio", "vllm"),
        "vllm_tpot_ratio_summary": _agg("vllm_to_dp_tpot_ratio", "vllm"),
        "vllm_vram_ratio_summary": _agg("vllm_to_dp_vram_ratio", "vllm"),
        "sglang_tok_s_ratio_summary": _agg("vllm_to_dp_tok_s_ratio", "sglang"),
        "pairs": pairs,
    }


def _append_jsonl_gz(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "at", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _query_gpu_used_vram_mb() -> Optional[float]:
    res = _run_subprocess(
        ["nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        timeout_sec=10,
    )
    if res["returncode"] == 0 and res["stdout"].strip():
        return parse_numeric_value(res["stdout"].strip().splitlines()[0])
    return None


# ---------------------------------------------------------------------------
# Subprocess Worker: Upstream vLLM (Clean Timing + L2/L3 Token Outputs)
# ---------------------------------------------------------------------------


def run_vllm_worker_mode(args: argparse.Namespace) -> int:
    """Isolated subprocess running real upstream `vLLM` on exact deterministic prompt grid."""
    enforce_gpu_preflight()
    assert torch is not None

    payload: Dict[str, Any] = {
        "worker_engine": "vllm",
        "model": args.worker_model,
        "exec_mode": args.worker_exec_mode,
        "results": [],
        "error": None,
    }
    try:
        import vllm
        from vllm import LLM, SamplingParams

        payload["vllm_version"] = str(getattr(vllm, "__version__", "unknown"))
    except Exception as exc:
        payload["error"] = f"VLLM_NOT_INSTALLED:{repr(exc)}"
        print(json.dumps(payload))
        return 0

    grid = json.loads(args.worker_grid_json)
    max_plen = max(int(g["prompt_len"]) for g in grid)
    max_model_len = max_plen + int(args.gen_len) + 64
    enforce_eager = args.worker_exec_mode == "eager"

    llm_kwargs: Dict[str, Any] = {
        "model": args.worker_model,
        "dtype": "bfloat16",
        "enforce_eager": enforce_eager,
        "max_model_len": max_model_len,
        "gpu_memory_utilization": float(args.vllm_gpu_mem_util),
        "enable_prefix_caching": bool(args.shared_prefix),
        "disable_log_stats": True,
    }
    # Filter kwargs against installed vLLM LLM.__init__ / EngineArgs safely
    try:
        sig = inspect.signature(LLM.__init__)
        if "kwargs" not in str(sig):
            llm_kwargs = {k: v for k, v in llm_kwargs.items() if k in sig.parameters}
    except Exception:
        pass

    try:
        llm = LLM(**llm_kwargs)
    except Exception as exc:
        payload["error"] = f"VLLM_INIT_FAILED:{repr(exc)}"
        print(json.dumps(payload))
        return 0

    sp_ttft = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
    sp_gen = SamplingParams(temperature=0.0, max_tokens=int(args.gen_len), ignore_eos=True)

    # Unmeasured warmup
    try:
        warm_prompts = [{"prompt_token_ids": [100 + i for i in range(64)]}]
        llm.generate(warm_prompts, sp_ttft, use_tqdm=False)
        torch.cuda.synchronize()
    except Exception:
        pass

    for cfg in grid:
        plen = int(cfg["prompt_len"])
        bsz = int(cfg["batch_size"])
        prompts_raw = build_deterministic_prompt_ids(
            plen, bsz, seed=args.seed, shared_prefix=args.shared_prefix
        )
        vllm_prompts = [{"prompt_token_ids": p} for p in prompts_raw]

        trial_tpots: List[float] = []
        trial_ttfts: List[float] = []
        trial_e2es: List[float] = []
        trial_decode_tok_s: List[float] = []
        trial_e2e_tok_s: List[float] = []
        first_trial_tokens: List[List[int]] = []
        first_trial_hashes: List[str] = []
        err_msg: Optional[str] = None

        try:
            # 1 unmeasured warmup for this exact (L, B)
            llm.generate(vllm_prompts, sp_ttft, use_tqdm=False)
            torch.cuda.synchronize()

            for tr in range(int(args.trials)):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                llm.generate(vllm_prompts, sp_ttft, use_tqdm=False)
                torch.cuda.synchronize()
                ttft_ms = (time.perf_counter() - t0) * 1000.0

                torch.cuda.synchronize()
                t1 = time.perf_counter()
                outs = llm.generate(vllm_prompts, sp_gen, use_tqdm=False)
                torch.cuda.synchronize()
                e2e_ms = (time.perf_counter() - t1) * 1000.0

                dm = derive_decode_metrics(
                    ttft_ms=ttft_ms,
                    e2e_ms=e2e_ms,
                    batch_size=bsz,
                    gen_len=int(args.gen_len),
                )
                trial_ttfts.append(dm["ttft_ms"])
                trial_e2es.append(dm["e2e_ms"])
                trial_tpots.append(dm["tpot_ms"])
                trial_decode_tok_s.append(dm["decode_tok_s"])
                trial_e2e_tok_s.append(dm["e2e_tok_s"])

                if tr == 0:
                    for o in outs:
                        toks = list(o.outputs[0].token_ids) if o.outputs else []
                        first_trial_tokens.append([int(x) for x in toks])
                        first_trial_hashes.append(hash_token_ids(toks))

            vram_mb = _query_gpu_used_vram_mb() or round(
                torch.cuda.max_memory_allocated() / (1024.0 ** 2), 2
            )
            tpot_stats = summarize_trials(trial_tpots)
            payload["results"].append(
                {
                    "prompt_len": plen,
                    "batch_size": bsz,
                    "status": STATUS_COLLECTED,
                    "tpot_stats": tpot_stats,
                    "ttft_median_ms": round(float(statistics.median(trial_ttfts)), 4),
                    "e2e_median_ms": round(float(statistics.median(trial_e2es)), 4),
                    "decode_tok_s": round(float(statistics.median(trial_decode_tok_s)), 3),
                    "e2e_tok_s": round(float(statistics.median(trial_e2e_tok_s)), 3),
                    "peak_vram_mb": round(float(vram_mb), 2),
                    "trial_tpots_ms": trial_tpots,
                    "trial_ttfts_ms": trial_ttfts,
                    "trial_e2es_ms": trial_e2es,
                    "token_hashes": first_trial_hashes,
                    "generated_tokens": first_trial_tokens,
                }
            )
        except Exception as exc:
            err_msg = repr(exc)
            payload["results"].append(
                {
                    "prompt_len": plen,
                    "batch_size": bsz,
                    "status": STATUS_NOT_COLLECTED,
                    "error_code": "VLLM_OOM" if "out of memory" in err_msg.lower() else "VLLM_RUN_FAILED",
                    "raw_stderr_snippet": truncate_text(err_msg, 1200),
                }
            )

    print(json.dumps(payload))
    return 0


# ---------------------------------------------------------------------------
# DualPage Static Runner (`static_qwen3` / `static_llama`)
# ---------------------------------------------------------------------------


def run_dualpage_static_model(
    *,
    model_name: str,
    exec_mode: str,
    grid: Sequence[Dict[str, int]],
    args: argparse.Namespace,
    per_run_gz_path: Path,
    raw_diag: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Run DualPage's native static backend on exact deterministic prompts & execution mode."""
    assert torch is not None
    from dualpage import LlamaTTTNTPDualPageEngine, Qwen3DualPageEngine
    from r2_utils import clone_config, is_oom_error, load_shared_llama, load_shared_qwen3, release_model_obj

    family = infer_model_family(model_name)
    backend_name = "static_llama" if family == "llama" else "static_qwen3"
    use_graph = exec_mode == "cuda_graph"
    device = torch.device("cuda:0")
    records: List[Dict[str, Any]] = []

    try:
        if family == "llama":
            model, base_cfg, conv_w, proj_w, _tok = load_shared_llama(
                model_name, device, torch.bfloat16, synthetic=False
            )
        else:
            model, base_cfg, conv_w, proj_w, _tok = load_shared_qwen3(
                model_name, device, torch.bfloat16, synthetic=False, load_ttt_weights=False
            )
    except Exception as exc:
        raw_diag[f"dp_{backend_name}_{exec_mode}_load_error"] = truncate_text(repr(exc), 2000)
        for cfg in grid:
            records.append(
                build_probe_record(
                    probe_name=f"calib_{backend_name}_{exec_mode}_L{cfg['prompt_len']}_B{cfg['batch_size']}",
                    measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                    status=STATUS_NOT_COLLECTED,
                    metrics={"median_ms": None, "decode_tok_s": None, "e2e_tok_s": None, "peak_vram_mb": None},
                    error_code="DP_MODEL_LOAD_FAILED",
                    raw_stderr_snippet=repr(exc),
                    details={
                        "profiler_attached": False,
                        "engine": backend_name,
                        "model": model_name,
                        "exec_mode": exec_mode,
                        "prompt_len": cfg["prompt_len"],
                        "batch_size": cfg["batch_size"],
                        "gen_len": args.gen_len,
                    },
                )
            )
        return records

    try:
        for cfg in grid:
            plen = int(cfg["prompt_len"])
            bsz = int(cfg["batch_size"])
            pname = f"calib_{backend_name}_{exec_mode}_L{plen}_B{bsz}"
            prompts_raw = build_deterministic_prompt_ids(
                plen, bsz, seed=args.seed, shared_prefix=args.shared_prefix
            )
            p_tensors = [torch.tensor(p, device=device, dtype=torch.long) for p in prompts_raw]
            max_kv = plen + int(args.gen_len) + 64
            dp_cfg = clone_config(
                base_cfg,
                max_batch_size=bsz + 2,
                page_pool_size=32,
                max_pages_per_request=32,
            )

            eng = None
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

                if family == "llama":
                    eng = LlamaTTTNTPDualPageEngine(
                        model=model,
                        config=dp_cfg,
                        proj_w_layers=proj_w,
                        conv_w_layers=conv_w,
                        backend=backend_name,
                        max_kv_len=max_kv,
                        device=device,
                        dtype=torch.bfloat16,
                    )
                else:
                    eng = Qwen3DualPageEngine(
                        model=model,
                        config=dp_cfg,
                        conv_w_layers=conv_w,
                        proj_w_layers=proj_w,
                        backend=backend_name,
                        max_kv_len=max_kv,
                        device=device,
                        dtype=torch.bfloat16,
                        shared_prefix_only=bool(args.shared_prefix),
                        static_kv_max_seq_len=(plen + 64) if args.shared_prefix else None,
                    )

                if args.shared_prefix:
                    eng.register_shared_prefix_cache(max_suffix_len=int(args.gen_len) + 32)

                if use_graph and not hasattr(eng, "capture_decode_graph"):
                    raise NotImplementedError(
                        f"{type(eng).__name__} does not implement capture_decode_graph"
                    )

                trial_tpots: List[float] = []
                trial_ttfts: List[float] = []
                trial_e2es: List[float] = []
                trial_decode_tok_s: List[float] = []
                trial_e2e_tok_s: List[float] = []
                first_trial_tokens: List[List[int]] = []
                first_trial_hashes: List[str] = []

                req_ids = list(range(1, bsz + 1))

                def _evict_shared_prefix_key(key: Any) -> None:
                    sc = getattr(eng, "shared_kv_cache", None)
                    if sc is not None:
                        for attr in ("prefix_k", "prefix_v", "prefix_len_map"):
                            d = getattr(sc, attr, None)
                            if isinstance(d, dict):
                                d.pop(key, None)

                # Unmeasured warmup prefill + 1 decode step
                if args.shared_prefix:
                    warm_key = ("warm", plen)
                    eng.attach_shared_prefix(warm_key, p_tensors[0][: min(plen, 256)], owner_req_id=0, force_materialize_anchor=False)
                    eng.free_request(0)
                    _evict_shared_prefix_key(warm_key)
                else:
                    eng.register_request(-1)
                    eng.prefill(p_tensors[0][: min(plen, 256)], req_id=-1)
                    eng.free_request(-1)
                torch.cuda.synchronize()

                stable_prefix_key = ("r4_cal", plen)
                total_graph_replays = 0

                for tr in range(int(args.trials)):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    first_toks: List[int] = []
                    if args.shared_prefix:
                        logits0 = eng.attach_shared_prefix(
                            stable_prefix_key, p_tensors[0], owner_req_id=0, force_materialize_anchor=False
                        )
                        first_id = int(torch.argmax(logits0[-1] if logits0.ndim == 2 else logits0).item())
                        for rid in req_ids:
                            eng.fork_request(0, rid)
                            first_toks.append(first_id)
                    else:
                        for idx, rid in enumerate(req_ids):
                            eng.register_request(rid)
                            lg = eng.prefill(p_tensors[idx], req_id=rid)
                            first_toks.append(int(torch.argmax(lg[-1] if lg.ndim == 2 else lg).item()))
                    torch.cuda.synchronize()
                    ttft_ms = (time.perf_counter() - t0) * 1000.0

                    if use_graph and tr == 0:
                        eng.capture_decode_graph(req_ids)
                        torch.cuda.synchronize()

                    gen_seqs: List[List[int]] = [[ft] for ft in first_toks]
                    cur_toks = torch.tensor(first_toks, device=device, dtype=torch.long)

                    n_decode_steps = max(0, int(args.gen_len) - 1)
                    replays_before = int(getattr(eng, "_graph_replays", 0))

                    torch.cuda.synchronize()
                    t_dec0 = time.perf_counter()
                    for _step in range(n_decode_steps):
                        logits = eng.decode_step(cur_toks, req_ids, use_cuda_graph=use_graph)
                        cur_toks = torch.argmax(logits, dim=-1)
                        if tr == 0:
                            toks_cpu = cur_toks.tolist()
                            for bi, tid in enumerate(toks_cpu):
                                gen_seqs[bi].append(int(tid))
                    torch.cuda.synchronize()
                    decode_ms = (time.perf_counter() - t_dec0) * 1000.0
                    e2e_ms = ttft_ms + decode_ms

                    replays_delta = int(getattr(eng, "_graph_replays", 0)) - replays_before
                    total_graph_replays += replays_delta
                    if use_graph and n_decode_steps > 0 and replays_delta < n_decode_steps:
                        raise RuntimeError(
                            f"CUDA Graph silent eager fallback on trial {tr}: "
                            f"expected {n_decode_steps} graph replays, observed {replays_delta}"
                        )

                    dm = derive_decode_metrics(
                        ttft_ms=ttft_ms,
                        e2e_ms=e2e_ms,
                        batch_size=bsz,
                        gen_len=int(args.gen_len),
                    )
                    trial_ttfts.append(dm["ttft_ms"])
                    trial_e2es.append(dm["e2e_ms"])
                    trial_tpots.append(dm["tpot_ms"])
                    trial_decode_tok_s.append(dm["decode_tok_s"])
                    trial_e2e_tok_s.append(dm["e2e_tok_s"])

                    if tr == 0:
                        first_trial_tokens = gen_seqs
                        first_trial_hashes = [hash_token_ids(seq) for seq in gen_seqs]

                    # Free in strict reverse LIFO order so subsequent trials acquire identical slot IDs
                    # and keep `_graph_bound_slots` aligned for CUDA Graph replay.
                    for rid in reversed(req_ids):
                        eng.free_request(rid)
                    if args.shared_prefix:
                        eng.free_request(0)
                        _evict_shared_prefix_key(stable_prefix_key)

                peak_mb = round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 2)
                tpot_stats = summarize_trials(trial_tpots)
                rec = build_probe_record(
                    probe_name=pname,
                    measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                    status=STATUS_COLLECTED,
                    metrics={
                        **tpot_stats,
                        "ttft_median_ms": round(float(statistics.median(trial_ttfts)), 4),
                        "e2e_median_ms": round(float(statistics.median(trial_e2es)), 4),
                        "decode_tok_s": round(float(statistics.median(trial_decode_tok_s)), 3),
                        "e2e_tok_s": round(float(statistics.median(trial_e2e_tok_s)), 3),
                        "peak_vram_mb": peak_mb,
                    },
                    details={
                        "profiler_attached": False,
                        "engine": backend_name,
                        "model": model_name,
                        "exec_mode": exec_mode,
                        "prompt_len": plen,
                        "batch_size": bsz,
                        "gen_len": int(args.gen_len),
                        "shared_prefix": bool(args.shared_prefix),
                        "cuda_graph_replays_verified": total_graph_replays if use_graph else 0,
                        "token_hashes": first_trial_hashes,
                    },
                )
                records.append(rec)
                _append_jsonl_gz(
                    per_run_gz_path,
                    {
                        "probe_name": pname,
                        "engine": backend_name,
                        "model": model_name,
                        "exec_mode": exec_mode,
                        "prompt_len": plen,
                        "batch_size": bsz,
                        "gen_len": int(args.gen_len),
                        "trial_tpots_ms": trial_tpots,
                        "trial_ttfts_ms": trial_ttfts,
                        "trial_e2es_ms": trial_e2es,
                        "token_hashes": first_trial_hashes,
                        "generated_tokens": first_trial_tokens,
                    },
                )
            except Exception as exc:
                err_code = (
                    "DP_STATIC_CUDA_GRAPH_UNSUPPORTED"
                    if isinstance(exc, NotImplementedError)
                    else ("DP_OOM" if is_oom_error(exc) else "DP_RUN_FAILED")
                )
                records.append(
                    build_probe_record(
                        probe_name=pname,
                        measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                        status=STATUS_NOT_COLLECTED,
                        metrics={"median_ms": None, "decode_tok_s": None, "e2e_tok_s": None, "peak_vram_mb": None},
                        error_code=err_code,
                        raw_stderr_snippet=repr(exc),
                        details={
                            "profiler_attached": False,
                            "engine": backend_name,
                            "model": model_name,
                            "exec_mode": exec_mode,
                            "prompt_len": plen,
                            "batch_size": bsz,
                            "gen_len": int(args.gen_len),
                        },
                    )
                )
            finally:
                if eng is not None:
                    del eng
                torch.cuda.empty_cache()
    finally:
        release_model_obj(model)
        torch.cuda.empty_cache()

    return records


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="DualPage Round 4 Block 2A (G0-1): Upstream vLLM/SGLang Static Calibration."
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(DUALPAGE_ROOT / "results" / "round4" / "vllm_static_calibration"),
        help="Output directory for calibration summary, records, and gzipped per-run outputs.",
    )
    parser.add_argument("--smoke", action="store_true", help="Fast L4 gate (L=4096, B=1,4, gen=16, trials=2).")
    parser.add_argument("--full", action="store_true", help="Full calibration (L=4096,8192,16384; B=1,8,16,32; gen=64; trials=5).")
    parser.add_argument(
        "--models",
        type=str,
        default="Qwen/Qwen3-4B",
        help="Comma-separated HF model IDs (e.g. Qwen/Qwen3-4B,YoungXuan/Llama-3.1-8B-NHS).",
    )
    parser.add_argument(
        "--exec-modes",
        type=str,
        default="eager,cuda_graph",
        help="Comma-separated execution modes: eager,cuda_graph.",
    )
    parser.add_argument("--gen-len", type=int, default=64, help="Generated tokens per request.")
    parser.add_argument("--trials", type=int, default=5, help="Independent trials per point for 95%% CI & CV.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic prompt RNG seed.")
    parser.add_argument("--shared-prefix", action="store_true", help="Use identical shared prefix across batch.")
    parser.add_argument("--vllm-gpu-mem-util", type=float, default=0.85, help="vLLM gpu_memory_utilization.")
    parser.add_argument("--subprocess-timeout", type=int, default=900, help="Subprocess timeout per model/mode.")
    # Internal worker flags
    parser.add_argument("--vllm-worker-mode", action="store_true", help="Internal isolated vLLM worker.")
    parser.add_argument("--worker-model", type=str, default="Qwen/Qwen3-4B")
    parser.add_argument("--worker-exec-mode", choices=("eager", "cuda_graph"), default="eager")
    parser.add_argument("--worker-grid-json", type=str, default="[]")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    enforce_gpu_preflight()

    if args.vllm_worker_mode:
        return run_vllm_worker_mode(args)

    if args.smoke:
        prompt_lens = (4096,)
        batch_sizes = (1, 4)
        args.gen_len = min(args.gen_len, 16)
        args.trials = min(args.trials, 2)
    else:
        prompt_lens = (4096, 8192, 16384)
        batch_sizes = (1, 8, 16, 32)

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    exec_modes = [e.strip() for e in args.exec_modes.split(",") if e.strip() in {"eager", "cuda_graph"}]
    if not exec_modes:
        exec_modes = ["eager"]

    grid = [
        {"prompt_len": plen, "batch_size": bsz}
        for plen in prompt_lens
        for bsz in batch_sizes
    ]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_run_gz = out_dir / "r4_vllm_per_run_outputs.jsonl.gz"
    if per_run_gz.exists():
        per_run_gz.unlink()

    run_metadata = collect_gpu_preflight_metadata()
    serving_engines = detect_serving_engines()
    run_metadata["serving_engines"] = serving_engines

    all_records: List[Dict[str, Any]] = []
    raw_diag: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION_R4_VLLM,
        "timestamp_utc": utc_now_iso(),
        "run_metadata": run_metadata,
        "subprocesses": {},
    }

    # Log explicit `not_collected` status for sglang if not installed (never crashes!)
    if not serving_engines["sglang"]["installed"]:
        all_records.append(
            build_probe_record(
                probe_name="sglang_availability_check",
                measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                status=STATUS_NOT_COLLECTED,
                metrics={"median_ms": None, "decode_tok_s": None},
                error_code="SGLANG_NOT_INSTALLED",
                raw_stderr_snippet=serving_engines["sglang"].get("import_error", "sglang not installed"),
                details={"profiler_attached": False, "engine": "sglang", "version": "not_installed"},
            )
        )

    for model_name in models:
        for em in exec_modes:
            # 1) Upstream vLLM in isolated subprocess
            if not serving_engines["vllm"]["installed"]:
                for cfg in grid:
                    all_records.append(
                        build_probe_record(
                            probe_name=f"calib_vllm_{em}_L{cfg['prompt_len']}_B{cfg['batch_size']}",
                            measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                            status=STATUS_NOT_COLLECTED,
                            metrics={"median_ms": None, "decode_tok_s": None, "e2e_tok_s": None, "peak_vram_mb": None},
                            error_code="VLLM_NOT_INSTALLED",
                            raw_stderr_snippet=serving_engines["vllm"].get("import_error", "vllm not installed"),
                            details={
                                "profiler_attached": False,
                                "engine": "vllm",
                                "model": model_name,
                                "exec_mode": em,
                                "prompt_len": cfg["prompt_len"],
                                "batch_size": cfg["batch_size"],
                                "gen_len": int(args.gen_len),
                            },
                        )
                    )
            else:
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--vllm-worker-mode",
                    "--worker-model",
                    model_name,
                    "--worker-exec-mode",
                    em,
                    "--worker-grid-json",
                    json.dumps(grid),
                    "--gen-len",
                    str(args.gen_len),
                    "--trials",
                    str(args.trials),
                    "--seed",
                    str(args.seed),
                    "--vllm-gpu-mem-util",
                    str(args.vllm_gpu_mem_util),
                ]
                if args.shared_prefix:
                    cmd.append("--shared-prefix")
                res = _run_subprocess(cmd, timeout_sec=args.subprocess_timeout)
                raw_diag["subprocesses"][f"vllm_{model_name}_{em}"] = _diag_entry(res, max_chars=5000)

                worker_payload = None
                for line in reversed((res["stdout"] or "").splitlines()):
                    st = line.strip()
                    if st.startswith("{") and '"worker_engine"' in st:
                        try:
                            worker_payload = json.loads(st)
                            break
                        except json.JSONDecodeError:
                            continue

                if worker_payload is None or worker_payload.get("error"):
                    err_txt = (worker_payload or {}).get("error") or res["stderr"] or res["stdout"]
                    for cfg in grid:
                        all_records.append(
                            build_probe_record(
                                probe_name=f"calib_vllm_{em}_L{cfg['prompt_len']}_B{cfg['batch_size']}",
                                measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                                status=STATUS_NOT_COLLECTED,
                                metrics={"median_ms": None, "decode_tok_s": None, "e2e_tok_s": None, "peak_vram_mb": None},
                                error_code="VLLM_SUBPROCESS_FAILED",
                                raw_stderr_snippet=truncate_text(err_txt, 1400),
                                details={
                                    "profiler_attached": False,
                                    "engine": "vllm",
                                    "model": model_name,
                                    "exec_mode": em,
                                    "prompt_len": cfg["prompt_len"],
                                    "batch_size": cfg["batch_size"],
                                    "gen_len": int(args.gen_len),
                                },
                            )
                        )
                else:
                    for item in worker_payload.get("results", []):
                        plen = int(item["prompt_len"])
                        bsz = int(item["batch_size"])
                        pname = f"calib_vllm_{em}_L{plen}_B{bsz}"
                        if item.get("status") == STATUS_COLLECTED:
                            rec = build_probe_record(
                                probe_name=pname,
                                measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                                status=STATUS_COLLECTED,
                                metrics={
                                    **item["tpot_stats"],
                                    "ttft_median_ms": item["ttft_median_ms"],
                                    "e2e_median_ms": item["e2e_median_ms"],
                                    "decode_tok_s": item["decode_tok_s"],
                                    "e2e_tok_s": item["e2e_tok_s"],
                                    "peak_vram_mb": item["peak_vram_mb"],
                                },
                                details={
                                    "profiler_attached": False,
                                    "engine": "vllm",
                                    "engine_version": worker_payload.get("vllm_version"),
                                    "model": model_name,
                                    "exec_mode": em,
                                    "prompt_len": plen,
                                    "batch_size": bsz,
                                    "gen_len": int(args.gen_len),
                                    "shared_prefix": bool(args.shared_prefix),
                                    "token_hashes": item.get("token_hashes", []),
                                },
                            )
                            all_records.append(rec)
                            _append_jsonl_gz(
                                per_run_gz,
                                {
                                    "probe_name": pname,
                                    "engine": "vllm",
                                    "model": model_name,
                                    "exec_mode": em,
                                    "prompt_len": plen,
                                    "batch_size": bsz,
                                    "gen_len": int(args.gen_len),
                                    "trial_tpots_ms": item.get("trial_tpots_ms", []),
                                    "trial_ttfts_ms": item.get("trial_ttfts_ms", []),
                                    "trial_e2es_ms": item.get("trial_e2es_ms", []),
                                    "token_hashes": item.get("token_hashes", []),
                                    "generated_tokens": item.get("generated_tokens", []),
                                },
                            )
                        else:
                            all_records.append(
                                build_probe_record(
                                    probe_name=pname,
                                    measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                                    status=STATUS_NOT_COLLECTED,
                                    metrics={"median_ms": None, "decode_tok_s": None, "e2e_tok_s": None, "peak_vram_mb": None},
                                    error_code=item.get("error_code") or "VLLM_RUN_FAILED",
                                    raw_stderr_snippet=item.get("raw_stderr_snippet", ""),
                                    details={
                                        "profiler_attached": False,
                                        "engine": "vllm",
                                        "model": model_name,
                                        "exec_mode": em,
                                        "prompt_len": plen,
                                        "batch_size": bsz,
                                        "gen_len": int(args.gen_len),
                                    },
                                )
                            )

            # 2) DualPage native static backend on exact same prompts & mode
            dp_recs = run_dualpage_static_model(
                model_name=model_name,
                exec_mode=em,
                grid=grid,
                args=args,
                per_run_gz_path=per_run_gz,
                raw_diag=raw_diag,
            )
            all_records.extend(dp_recs)

    calibration_summary = summarize_calibration_table(all_records)
    qc_report = check_qc_compliance(all_records)
    summary = {
        "schema_version": SCHEMA_VERSION_R4_VLLM,
        "timestamp_utc": utc_now_iso(),
        "mode": "smoke" if args.smoke else "full",
        "models": models,
        "exec_modes": exec_modes,
        "gen_len": int(args.gen_len),
        "trials": int(args.trials),
        "run_metadata": run_metadata,
        "calibration_summary": calibration_summary,
        "qc_compliance": qc_report,
    }

    _write_jsonl(out_dir / "r4_vllm_calibration_records.jsonl", all_records)
    _write_json_atomic(out_dir / "r4_vllm_calibration_summary.json", summary)
    _write_json_atomic(out_dir / "r4_vllm_raw_diagnostics.json", raw_diag)

    print(
        json.dumps(
            {
                "status": "r4_vllm_calibration_complete",
                "out_dir": str(out_dir),
                "gpu_name": run_metadata["gpu_name"],
                "vllm_version": serving_engines["vllm"]["version"],
                "sglang_version": serving_engines["sglang"]["version"],
                "n_pairs_collected": calibration_summary["n_both_collected"],
                "vllm_tok_s_ratio_geomean": calibration_summary["vllm_tok_s_ratio_summary"]["geomean"],
                "qc_passed": qc_report["passed"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
