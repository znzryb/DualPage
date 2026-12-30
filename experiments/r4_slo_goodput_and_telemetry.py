"""Round 4 Block 2C: Real-Distribution Multi-QPS Serving, 90% Joint Tail-Latency SLO Goodput,
Long-Horizon Fragmentation, and Decoupled NVML Energy/Utilization Telemetry.

Key QC invariants:
1. Strict `measurement_mode` separation:
   - `clean_timing`: zero NVML polling, zero profiler, zero step callbacks; pure open-loop
     wall-clock serving timing (`arrival_mode="wall_clock"`). Hardware energy/NVML fields are
     strictly `None`.
   - `hw_counter`: dedicated telemetry pass on 1-2 representative steady-state QPS points
     with a low-overhead `pynvml` background thread (`100 ms` polling) + event markers
     (`prefill_spike`, `dual_to_primal_promo`, `speculative_rollback`, `hbm_ceiling`),
     real trapezoidal `J/tok` integration, and explicit NVML overhead ratio vs `clean_timing`.
   - Fail-closed: if `pynvml` is unavailable or fails, `hw_counter` records
     `status="not_collected"` with all hardware fields strictly `None` (zero synthetic power!).
2. Three real-distribution trace families with saved empirical CDF summaries:
   - `sharegpt`: real ShareGPT multi-turn shared-prefix traces (HF/local JSONL if reachable;
     otherwise clearly tagged calibrated empirical fallback).
   - `azure_conv` & `azure_code`: Azure Conversation steady + Azure Code bursty arrival/length
     distributions (real CSV if provided/cached; otherwise clearly tagged calibrated fallback).
   - `code_agent`: multi-turn ReAct/Reflection/Plan-and-Execute tree forks + settlement
     rollbacks + think-time (aligned with SC26 CoreFlow/Grape).
3. Full L1-L4 logging:
   - L1: `r4_slo_records.jsonl` (fsync per run)
   - L2: `r4_per_request_metrics.jsonl.gz` (per-request TTFT, mean/p50/p95/p99 TPOT for 0-CU re-scoring)
   - L3: `r4_nvml_and_frag_timelines.jsonl.gz` (100ms NVML timeline + fragmentation time-series)
   - L4: `r4_slo_summary.json` (metadata, trace CDFs, 90% joint SLO Goodput table, overhead audit)
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (  # noqa: E402
    append_jsonl,
    append_jsonl_gz,
    clear_cuda_memory,
    collect_run_metadata,
    load_completed_keys,
    write_json,
)
from r2_utils import (  # noqa: E402
    WallBudget,
    clone_config,
    dtype_from_str,
    extract_vram_breakdown,
    is_oom_error,
    load_shared_qwen3,
    parse_float_list,
    parse_str_list,
    percentile,
    release_model_obj,
)
from run_m3_continuous_serving import (  # noqa: E402
    _estimate_dualpage_pool_bytes,
    _resolve_phys_page_size,
    _warmup_engine_for_serving,
)

from dualpage import (  # noqa: E402
    ContinuousBatchingDriver,
    DualPageConfig,
    Qwen3DualPageEngine,
    RequestSpec,
    get_kernel_telemetry,
    recommended_split_t,
)
from dualpage.serving_engine import (  # noqa: E402
    DEFAULT_SLO_GRID,
    DEFAULT_SLO_TIERS,
    compute_mfu,
    lookup_gpu_peak_bf16_tflops,
)


# ---------------------------------------------------------------------------
# Constants & Schema Contract
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "dualpage_r4_slo_telemetry_v1"

MEASUREMENT_MODE_CLEAN_TIMING = "clean_timing"
MEASUREMENT_MODE_HW_COUNTER = "hw_counter"
MEASUREMENT_MODE_OVERHEAD_AUDIT = "overhead_audit"
VALID_MEASUREMENT_MODES = frozenset(
    {
        MEASUREMENT_MODE_CLEAN_TIMING,
        MEASUREMENT_MODE_HW_COUNTER,
        MEASUREMENT_MODE_OVERHEAD_AUDIT,
    }
)

STATUS_COLLECTED = "collected"
STATUS_NOT_COLLECTED = "not_collected"
STATUS_OOM = "oom"

VALID_TRACES: Tuple[str, ...] = (
    "sharegpt",
    "azure_conv",
    "azure_code",
    "code_agent",
)

BASELINE_SPECS: Dict[str, Dict[str, Any]] = {
    "dualpage_cost_aware": {
        "backend": "dualpage",
        "promotion_policy": "cost_aware",
        "fixed_merge_k": 2,
        "auto_promote_shared_prefix": True,
        "async_promotion": True,
    },
    "dualpage_autopromo": {
        "backend": "dualpage",
        "promotion_policy": "always_dual",
        "fixed_merge_k": 2,
        "auto_promote_shared_prefix": True,
        "async_promotion": False,
    },
    "dualpage_always_dual": {
        "backend": "dualpage",
        "promotion_policy": "always_dual",
        "fixed_merge_k": 2,
        "auto_promote_shared_prefix": False,
        "async_promotion": False,
    },
    "cow_pllm_fp32": {
        "backend": "cow_pllm_fp32",
        "promotion_policy": "always_primal",
        "fixed_merge_k": 1,
        "auto_promote_shared_prefix": False,
        "async_promotion": False,
    },
    "pllm_fp32": {
        "backend": "pllm_fp32",
        "promotion_policy": "always_primal",
        "fixed_merge_k": 1,
        "auto_promote_shared_prefix": False,
        "async_promotion": False,
    },
    "cow_rw_ttt_bf16": {
        "backend": "cow_rw_ttt_bf16",
        "promotion_policy": "always_primal",
        "fixed_merge_k": 1,
        "auto_promote_shared_prefix": False,
        "async_promotion": False,
    },
    "static_qwen3": {
        "backend": "static_qwen3",
        "promotion_policy": "always_dual",
        "fixed_merge_k": 1,
        "auto_promote_shared_prefix": False,
        "async_promotion": False,
    },
}

DEFAULT_BASELINES: Tuple[str, ...] = (
    "dualpage_cost_aware",
    "dualpage_autopromo",
    "dualpage_always_dual",
    "cow_pllm_fp32",
    "pllm_fp32",
    "static_qwen3",
)

SMOKE_BASELINES: Tuple[str, ...] = (
    "dualpage_cost_aware",
    "dualpage_autopromo",
    "dualpage_always_dual",
    "cow_pllm_fp32",
    "static_qwen3",
)

MODE_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "smoke": {
        "num_reqs": 24,
        "qps_list": (0.25, 0.75),
        "prefix_len": 2048,
        "chunk_size": 1024,
        "max_conc": 8,
        "n_prefixes": 3,
        "n_repos": 2,
        "cap_gib": 6.0,
        "max_suffix_cap": 1536,
        "max_gen_cap": 128,
        "hw_qps_count": 1,
    },
    "full": {
        "num_reqs": 500,
        "qps_list": (0.25, 0.50, 1.00, 1.50, 2.50),
        "prefix_len": 4096,
        "chunk_size": 1024,
        "max_conc": 16,
        "n_prefixes": 6,
        "n_repos": 3,
        "cap_gib": 24.0,
        "max_suffix_cap": 3072,
        "max_gen_cap": 256,
        "hw_qps_count": 2,
    },
}

SYNTHETIC_DEFAULTS: Dict[str, Any] = {
    "prefix_len": 32,
    "chunk_size": 16,
    "max_conc": 4,
    "n_prefixes": 3,
    "n_repos": 2,
    "cap_gib": 1.0,
    "max_suffix_cap": 48,
    "max_gen_cap": 32,
}

# Hardware-measured NVML fields that MUST remain None in clean_timing or not_collected records
NVML_HARDWARE_FIELDS: Tuple[str, ...] = (
    "total_energy_j",
    "j_per_tok",
    "power_w_mean",
    "power_w_max",
    "sm_util_pct_mean",
    "sm_util_pct_max",
    "vram_pct_max",
    "nvml_sample_count",
    "nvml_overhead_ratio_wall",
    "nvml_overhead_ratio_tpot",
)


# ---------------------------------------------------------------------------
# Pure-Python Offline-Testable Helpers (Metrics, Energy, SLO Goodput, CDFs)
# ---------------------------------------------------------------------------


def compute_empirical_cdf(
    values: Sequence[float],
    quantiles: Sequence[float] = (0, 10, 25, 50, 75, 90, 95, 99, 100),
) -> Dict[str, Any]:
    """Compute empirical CDF quantiles, mean, std, and CV for a numeric sample."""
    vals = [float(v) for v in values]
    n = len(vals)
    if n == 0:
        return {
            "count": 0,
            "mean": 0.0,
            "std": 0.0,
            "cv": 0.0,
            "quantiles": {f"p{int(q)}": 0.0 for q in quantiles},
        }
    mean_v = sum(vals) / float(n)
    var_v = sum((v - mean_v) ** 2 for v in vals) / float(max(1, n - 1)) if n > 1 else 0.0
    std_v = math.sqrt(max(0.0, var_v))
    cv_v = (std_v / mean_v) if mean_v > 1e-12 else 0.0
    q_map = {f"p{int(q)}": round(percentile(vals, float(q)), 3) for q in quantiles}
    return {
        "count": n,
        "mean": round(mean_v, 3),
        "std": round(std_v, 3),
        "cv": round(cv_v, 4),
        "quantiles": q_map,
    }


def compute_tokens_per_gb_s(achieved_tok_s: float, peak_vram_gib: float) -> float:
    """Compute memory-efficiency throughput metric `Tokens/(GB·s)` (`achieved_tok_s / peak_vram_gib`)."""
    tok_s = float(achieved_tok_s)
    vram_gb = float(peak_vram_gib)
    if tok_s <= 0.0 or vram_gb <= 0.0:
        return 0.0
    return float(tok_s / vram_gb)


def integrate_nvml_energy_j(
    timeline_samples: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute real trapezoidal GPU energy (Joules) and utilization summary from NVML timeline samples.

    Each sample is expected to contain `elapsed_s` and optional `power_w`, `sm_util_pct`, `vram_pct`.
    Returns `valid=False` and `None` fields if insufficient finite power samples exist.
    """
    valid_power_pts: List[Tuple[float, float]] = []
    sm_vals: List[float] = []
    vram_vals: List[float] = []

    for s in timeline_samples:
        t_s = s.get("elapsed_s")
        pw = s.get("power_w")
        if t_s is not None and pw is not None:
            tf = float(t_s)
            pf = float(pw)
            if math.isfinite(tf) and math.isfinite(pf) and pf >= 0.0:
                valid_power_pts.append((tf, pf))
        sm = s.get("sm_util_pct")
        if sm is not None and math.isfinite(float(sm)):
            sm_vals.append(float(sm))
        vp = s.get("vram_pct")
        if vp is not None and math.isfinite(float(vp)):
            vram_vals.append(float(vp))

    valid_power_pts.sort(key=lambda x: x[0])
    if len(valid_power_pts) < 2:
        return {
            "valid": False,
            "total_energy_j": None,
            "duration_s": 0.0,
            "power_w_mean": round(valid_power_pts[0][1], 3) if valid_power_pts else None,
            "power_w_max": round(valid_power_pts[0][1], 3) if valid_power_pts else None,
            "sm_util_pct_mean": round(sum(sm_vals) / len(sm_vals), 2) if sm_vals else None,
            "sm_util_pct_max": round(max(sm_vals), 2) if sm_vals else None,
            "vram_pct_max": round(max(vram_vals), 2) if vram_vals else None,
            "n_power_samples": len(valid_power_pts),
        }

    energy_j = 0.0
    for i in range(1, len(valid_power_pts)):
        t0, p0 = valid_power_pts[i - 1]
        t1, p1 = valid_power_pts[i]
        dt = max(0.0, t1 - t0)
        energy_j += 0.5 * (p0 + p1) * dt

    dur_s = max(0.0, valid_power_pts[-1][0] - valid_power_pts[0][0])
    pw_vals = [p for _, p in valid_power_pts]
    return {
        "valid": bool(dur_s > 0.0 and energy_j >= 0.0),
        "total_energy_j": round(energy_j, 4),
        "duration_s": round(dur_s, 4),
        "power_w_mean": round(sum(pw_vals) / len(pw_vals), 3),
        "power_w_max": round(max(pw_vals), 3),
        "sm_util_pct_mean": round(sum(sm_vals) / len(sm_vals), 2) if sm_vals else None,
        "sm_util_pct_max": round(max(sm_vals), 2) if sm_vals else None,
        "vram_pct_max": round(max(vram_vals), 2) if vram_vals else None,
        "n_power_samples": len(valid_power_pts),
    }


def compute_joules_per_token(
    total_energy_j: Optional[float],
    total_output_tokens: int,
) -> Optional[float]:
    """Compute energy per output token (`J/tok`). Returns `None` if energy is unavailable."""
    if total_energy_j is None or int(total_output_tokens) <= 0:
        return None
    ej = float(total_energy_j)
    if not math.isfinite(ej) or ej < 0.0:
        return None
    return round(ej / float(int(total_output_tokens)), 6)


def compute_nvml_overhead_ratio(
    clean_value: Optional[float],
    hw_value: Optional[float],
) -> Optional[float]:
    """Compute `hw_value / clean_value` overhead ratio for NVML telemetry audit."""
    if clean_value is None or hw_value is None:
        return None
    c = float(clean_value)
    h = float(hw_value)
    if not (math.isfinite(c) and math.isfinite(h)) or c <= 0.0:
        return None
    return round(h / c, 5)


def compute_max_qps_at_slo(
    sweep_records: Sequence[Dict[str, Any]],
    *,
    slo_tier: str = "SLO1",
    percentile_key: str = "joint_slo_attainment_p95",
    threshold: float = 0.90,
) -> Dict[str, Any]:
    """Find max QPS achieving `>= threshold` (default 90%) joint tail-latency SLO attainment.

    Only inspects `measurement_mode == "clean_timing"` records with `status == "collected"`.
    Reports both discrete max QPS and piecewise-linear interpolated crossing QPS.
    """
    pts: List[Tuple[float, float]] = []
    for rec in sweep_records:
        if rec.get("measurement_mode") != MEASUREMENT_MODE_CLEAN_TIMING:
            continue
        if rec.get("status") != STATUS_COLLECTED:
            continue
        qps_raw = rec.get("target_qps")
        if qps_raw is None:
            continue
        tiers = rec.get("slo_tiers") or {}
        tier_info = tiers.get(slo_tier)
        if isinstance(tier_info, dict) and percentile_key in tier_info:
            att = float(tier_info[percentile_key])
        elif percentile_key in rec:
            att = float(rec[percentile_key])
        else:
            continue
        pts.append((float(qps_raw), att))

    pts.sort(key=lambda x: x[0])
    if not pts:
        return {
            "slo_tier": slo_tier,
            "percentile_key": percentile_key,
            "threshold": float(threshold),
            "num_qps_points": 0,
            "max_qps_discrete": 0.0,
            "interpolated_qps_at_threshold": 0.0,
            "attained_at_max_qps": 0.0,
            "all_points_below_threshold": True,
            "all_points_above_threshold": False,
        }

    passing = [(q, a) for q, a in pts if a >= float(threshold)]
    if not passing:
        return {
            "slo_tier": slo_tier,
            "percentile_key": percentile_key,
            "threshold": float(threshold),
            "num_qps_points": len(pts),
            "max_qps_discrete": 0.0,
            "interpolated_qps_at_threshold": 0.0,
            "attained_at_max_qps": round(pts[0][1], 6),
            "all_points_below_threshold": True,
            "all_points_above_threshold": False,
        }

    max_q, att_at_max = passing[-1]
    all_above = len(passing) == len(pts)

    # Piecewise-linear interpolation at the first downward crossing below threshold after max_q
    interp_q = max_q
    for i in range(len(pts) - 1):
        q0, a0 = pts[i]
        q1, a1 = pts[i + 1]
        if q0 >= max_q and a0 >= threshold > a1 and q1 > q0:
            frac = (a0 - threshold) / max(1e-12, a0 - a1)
            interp_q = q0 + frac * (q1 - q0)
            break

    return {
        "slo_tier": slo_tier,
        "percentile_key": percentile_key,
        "threshold": float(threshold),
        "num_qps_points": len(pts),
        "max_qps_discrete": round(max_q, 4),
        "interpolated_qps_at_threshold": round(interp_q, 4),
        "attained_at_max_qps": round(att_at_max, 6),
        "all_points_below_threshold": False,
        "all_points_above_threshold": all_above,
    }


def validate_r4_slo_record(record: Dict[str, Any]) -> List[str]:
    """Validate QC invariants on an R4 SLO/telemetry record.

    Returns a list of violation strings (empty list means valid).
    """
    errors: List[str] = []
    mode = record.get("measurement_mode")
    if mode not in VALID_MEASUREMENT_MODES:
        errors.append(f"Invalid measurement_mode: {mode!r}")

    status = record.get("status")
    if status not in (STATUS_COLLECTED, STATUS_NOT_COLLECTED, STATUS_OOM):
        errors.append(f"Invalid status: {status!r}")

    if mode == MEASUREMENT_MODE_CLEAN_TIMING:
        if record.get("nvml_attached") is not False:
            errors.append("clean_timing record must have nvml_attached=False")
        if record.get("profiler_attached") is not False:
            errors.append("clean_timing record must have profiler_attached=False")
        for hw_k in NVML_HARDWARE_FIELDS:
            if record.get(hw_k) is not None:
                errors.append(f"clean_timing record must not populate hardware field {hw_k!r}")

    if mode == MEASUREMENT_MODE_HW_COUNTER and status == STATUS_COLLECTED:
        if record.get("nvml_attached") is not True:
            errors.append("collected hw_counter record must have nvml_attached=True")
        for req_k in ("total_energy_j", "power_w_mean"):
            val = record.get(req_k)
            if (
                val is None
                or isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
                or float(val) < 0.0
            ):
                errors.append(f"collected hw_counter record requires finite non-negative {req_k!r}")

    if mode == MEASUREMENT_MODE_HW_COUNTER and status == STATUS_NOT_COLLECTED:
        for hw_k in NVML_HARDWARE_FIELDS:
            if record.get(hw_k) is not None:
                errors.append(f"not_collected hw_counter record must keep {hw_k!r}=None")
        if not record.get("error_code"):
            errors.append("not_collected hw_counter record must include error_code")

    return errors


# ---------------------------------------------------------------------------
# Trace Loaders & Real-Distribution Generators (3 Families, Saved CDFs)
# ---------------------------------------------------------------------------


def _zipf_cdf(num_items: int, exponent: float) -> List[float]:
    weights = [1.0 / ((i + 1) ** float(exponent)) for i in range(max(1, num_items))]
    total = sum(weights)
    cdf: List[float] = []
    acc = 0.0
    for w in weights:
        acc += w / total
        cdf.append(acc)
    cdf[-1] = 1.0
    return cdf


def _sample_zipf(rng: random.Random, cdf: Sequence[float]) -> int:
    u = rng.random()
    for i, c in enumerate(cdf):
        if u <= c:
            return i
    return len(cdf) - 1


def _sample_lognormal_int(
    rng: random.Random,
    *,
    mu: float,
    sigma: float,
    low: int,
    high: int,
) -> int:
    val = int(round(math.exp(rng.gauss(mu, sigma))))
    return max(int(low), min(int(high), val))


def _make_shared_prefixes(
    rng: random.Random,
    prefix_tag: str,
    num_prefixes: int,
    prefix_len: int,
) -> Tuple[List[Tuple[Any, ...]], Dict[Tuple[Any, ...], List[int]]]:
    keys: List[Tuple[Any, ...]] = []
    mapping: Dict[Tuple[Any, ...], List[int]] = {}
    for i in range(max(1, num_prefixes)):
        pk = (prefix_tag, i, prefix_len)
        keys.append(pk)
        mapping[pk] = [rng.randint(10, 200) for _ in range(prefix_len)]
    return keys, mapping


def _try_load_real_sharegpt_lengths(
    num_reqs: int,
    *,
    trace_file: Optional[str] = None,
    allow_network: bool = True,
) -> Tuple[Optional[List[Tuple[int, int]]], Optional[str]]:
    """Attempt to load real ShareGPT `(prompt_tokens, gen_tokens)` length pairs from file or HF."""
    pairs: List[Tuple[int, int]] = []
    if trace_file:
        p = Path(trace_file)
        if p.is_file():
            try:
                raw_text = p.read_text(encoding="utf-8")
                if p.suffix.lower() == ".jsonl":
                    items = [json.loads(line) for line in raw_text.splitlines() if line.strip()]
                else:
                    items = json.loads(raw_text)
                for row in items:
                    if not isinstance(row, dict):
                        continue
                    if "prompt_tokens" in row and "gen_tokens" in row:
                        pairs.append((max(4, int(row["prompt_tokens"])), max(4, int(row["gen_tokens"]))))
                    elif "conversations" in row and isinstance(row["conversations"], list):
                        convs = row["conversations"]
                        for idx in range(0, len(convs) - 1, 2):
                            u_txt = str(convs[idx].get("value", ""))
                            a_txt = str(convs[idx + 1].get("value", ""))
                            p_est = max(4, len(u_txt.split()) * 4 // 3)
                            g_est = max(4, len(a_txt.split()) * 4 // 3)
                            pairs.append((p_est, g_est))
                            if len(pairs) >= num_reqs:
                                break
                    if len(pairs) >= num_reqs:
                        break
                if pairs:
                    return pairs[:num_reqs], f"real_file:{p.name}"
            except Exception:
                pass

    if not allow_network:
        return None, None

    for repo_id in (
        "Aeala/ShareGPT_Vicuna_unfiltered",
        "anon8231489123/ShareGPT_Vicuna_unfiltered",
    ):
        try:
            from datasets import load_dataset

            ds = load_dataset(repo_id, split="train", streaming=True)
            for row in ds:
                convs = row.get("conversations") if isinstance(row, dict) else None
                if not isinstance(convs, list) or len(convs) < 2:
                    continue
                for idx in range(0, len(convs) - 1, 2):
                    u_txt = str(convs[idx].get("value", ""))
                    a_txt = str(convs[idx + 1].get("value", ""))
                    if not u_txt or not a_txt:
                        continue
                    p_est = max(4, (len(u_txt) + 3) // 4)
                    g_est = max(4, (len(a_txt) + 3) // 4)
                    pairs.append((p_est, g_est))
                    if len(pairs) >= num_reqs:
                        break
                if len(pairs) >= num_reqs:
                    break
            if pairs:
                return pairs[:num_reqs], f"real_hf:{repo_id}"
        except Exception:
            continue

    return None, None


def _try_load_real_azure_csv(
    csv_path: Optional[str],
    num_reqs: int,
) -> Tuple[Optional[List[Tuple[float, int, int]]], Optional[str]]:
    """Load real Microsoft Azure LLM Inference Trace CSV `(rel_arrival_s, ctx_toks, gen_toks)`."""
    if not csv_path:
        return None, None
    p = Path(csv_path)
    if not p.is_file():
        return None, None
    rows: List[Tuple[float, int, int]] = []
    try:
        with open(p, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            t0_s: Optional[float] = None
            for idx, r in enumerate(reader):
                ctx = int(float(r.get("ContextTokens", r.get("context_tokens", 128))))
                gen = int(float(r.get("GeneratedTokens", r.get("generated_tokens", 64))))
                ts_raw = r.get("TIMESTAMP", r.get("timestamp", ""))
                if ts_raw:
                    try:
                        # Support float seconds or ISO-8601 timestamps
                        t_val = float(ts_raw)
                    except ValueError:
                        from datetime import datetime

                        t_val = datetime.fromisoformat(ts_raw.replace("Z", "+00:00")).timestamp()
                    if t0_s is None:
                        t0_s = t_val
                    rel_s = max(0.0, t_val - t0_s)
                else:
                    rel_s = float(idx)
                rows.append((rel_s, max(4, ctx), max(4, gen)))
                if len(rows) >= num_reqs:
                    break
        if rows:
            return rows, f"real_file:{p.name}"
    except Exception:
        pass
    return None, None


def build_r4_trace_specs(
    trace_name: str,
    *,
    num_reqs: int,
    target_qps: float,
    prefix_len: int,
    chunk_size: int,
    max_conc: int,
    max_suffix_cap: int,
    max_gen_cap: int,
    n_prefixes: int = 4,
    n_repos: int = 2,
    seed: int = 2027,
    synthetic_tiny: bool = False,
    trace_file: Optional[str] = None,
    allow_network: bool = False,
) -> Tuple[List[RequestSpec], Dict[Tuple[Any, ...], List[int]], int, str]:
    """Deterministically build `(specs, default_prefixes, max_suffix_len, trace_source)` for R4 traces.

    Supports:
    - `sharegpt`: real ShareGPT multi-turn shared-prefix distribution (real file/HF if reachable,
      otherwise explicitly tagged calibrated empirical fallback).
    - `azure_conv`: Azure Conversation steady arrivals & balanced length distribution.
    - `azure_code`: Azure Code bursty ON-OFF arrivals & heavy-context/short-output distribution.
    - `code_agent`: multi-turn ReAct/Reflection/Plan-and-Execute tree forks + settlement rollbacks
      + think-time delays.
    """
    if trace_name not in VALID_TRACES:
        raise ValueError(f"Unknown trace {trace_name!r}; expected one of {VALID_TRACES}")
    if float(target_qps) <= 0.0:
        raise ValueError(f"target_qps must be > 0, got {target_qps}")

    n_reqs = max(1, int(num_reqs))
    qps = float(target_qps)
    salt = {"sharegpt": 107, "azure_conv": 211, "azure_code": 307, "code_agent": 409}[trace_name]
    rng = random.Random(int(seed) * 1009 + salt + int(round(qps * 1000.0)) * 13)
    step_dt_s = 0.05

    if trace_name == "sharegpt":
        p_keys, default_prefixes = _make_shared_prefixes(rng, "sharegpt", n_prefixes, prefix_len)
        cdf = _zipf_cdf(n_prefixes, exponent=1.2)
        real_pairs, real_src = (
            (None, None)
            if synthetic_tiny
            else _try_load_real_sharegpt_lengths(n_reqs, trace_file=trace_file, allow_network=allow_network)
        )
        trace_source = real_src if real_src is not None else "calibrated_synthetic_fallback:sharegpt_empirical"
        suf_mu = math.log(max(8.0, min(max_suffix_cap, max(chunk_size // 2, 16))))
        gen_mu = math.log(max(6.0, min(max_gen_cap, max(chunk_size // 3, 12))))

        specs: List[RequestSpec] = []
        max_suf_seen = 0
        t_s = 0.0
        for i in range(n_reqs):
            if i > 0:
                t_s += rng.expovariate(qps)
            pk = p_keys[_sample_zipf(rng, cdf)]
            if real_pairs is not None:
                raw_p, raw_g = real_pairs[i % len(real_pairs)]
                suf_len = max(4, min(max_suffix_cap, raw_p))
                gen_len = max(4, min(max_gen_cap, raw_g))
            else:
                suf_len = _sample_lognormal_int(rng, mu=suf_mu, sigma=0.85, low=4, high=max_suffix_cap)
                gen_len = _sample_lognormal_int(rng, mu=gen_mu, sigma=0.78, low=4, high=max_gen_cap)
            prompt_ids = default_prefixes[pk] + [rng.randint(10, 200) for _ in range(suf_len)]
            max_suf_seen = max(max_suf_seen, suf_len + gen_len + 32)
            specs.append(
                RequestSpec(
                    req_id=i,
                    prefix_key=pk,
                    prompt_ids=prompt_ids,
                    max_new_tokens=gen_len,
                    arrival_step=int(math.floor(t_s / step_dt_s)),
                    arrival_time_ms=round(t_s * 1000.0, 3),
                    expected_remaining_steps=gen_len,
                )
            )
        return specs, default_prefixes, max_suf_seen + 32, trace_source

    if trace_name == "azure_conv":
        p_keys, default_prefixes = _make_shared_prefixes(rng, "azure_conv", n_prefixes, prefix_len)
        cdf = _zipf_cdf(n_prefixes, exponent=1.05)
        real_rows, real_src = (
            (None, None) if synthetic_tiny else _try_load_real_azure_csv(trace_file, n_reqs)
        )
        trace_source = real_src if real_src is not None else "calibrated_synthetic_fallback:azure_conv_2024"
        # Azure Conversation: steady near-Poisson/Gamma arrivals, balanced context + longer replies
        suf_mu = math.log(max(8.0, min(max_suffix_cap, max(int(chunk_size * 0.45), 14))))
        gen_mu = math.log(max(8.0, min(max_gen_cap, max(int(chunk_size * 0.40), 16))))

        specs = []
        max_suf_seen = 0
        t_s = 0.0
        raw_dur = (real_rows[-1][0] - real_rows[0][0]) if (real_rows and len(real_rows) >= 2) else 0.0
        target_dur = (n_reqs - 1) / qps if n_reqs > 1 else 1.0
        time_scale = (target_dur / raw_dur) if raw_dur > 0.0 else 1.0

        for i in range(n_reqs):
            pk = p_keys[_sample_zipf(rng, cdf)]
            if real_rows is not None:
                rel_s, raw_ctx, raw_gen = real_rows[i % len(real_rows)]
                t_cur = rel_s * time_scale
                suf_len = max(4, min(max_suffix_cap, raw_ctx))
                gen_len = max(4, min(max_gen_cap, raw_gen))
            else:
                if i > 0:
                    # Gamma(shape=1.5) steady inter-arrival with mean 1/qps (CV ~ 0.82)
                    t_s += rng.gammavariate(1.5, 1.0 / (1.5 * qps))
                t_cur = t_s
                suf_len = _sample_lognormal_int(rng, mu=suf_mu, sigma=0.65, low=4, high=max_suffix_cap)
                gen_len = _sample_lognormal_int(rng, mu=gen_mu, sigma=0.65, low=6, high=max_gen_cap)
            prompt_ids = default_prefixes[pk] + [rng.randint(10, 200) for _ in range(suf_len)]
            max_suf_seen = max(max_suf_seen, suf_len + gen_len + 32)
            specs.append(
                RequestSpec(
                    req_id=i,
                    prefix_key=pk,
                    prompt_ids=prompt_ids,
                    max_new_tokens=gen_len,
                    arrival_step=int(math.floor(t_cur / step_dt_s)),
                    arrival_time_ms=round(t_cur * 1000.0, 3),
                    expected_remaining_steps=gen_len,
                )
            )
        return specs, default_prefixes, max_suf_seen + 32, trace_source

    if trace_name == "azure_code":
        p_keys, default_prefixes = _make_shared_prefixes(rng, "azure_code", max(2, n_prefixes - 1), prefix_len)
        cdf = _zipf_cdf(len(p_keys), exponent=1.15)
        real_rows, real_src = (
            (None, None) if synthetic_tiny else _try_load_real_azure_csv(trace_file, n_reqs)
        )
        trace_source = real_src if real_src is not None else "calibrated_synthetic_fallback:azure_code_2024"
        # Azure Code: bursty ON-OFF arrival waves + heavier context + shorter code outputs
        base_qps = max(0.05, qps * 0.45)
        suf_mu = math.log(max(10.0, min(max_suffix_cap, max(int(chunk_size * 0.70), 20))))
        gen_mu = math.log(max(6.0, min(max_gen_cap, max(int(chunk_size * 0.22), 10))))

        specs = []
        max_suf_seen = 0
        t_s = 0.0
        in_burst = False
        rem_phase = rng.randint(4, 7)
        cur_mult = 1.0
        raw_dur = (real_rows[-1][0] - real_rows[0][0]) if (real_rows and len(real_rows) >= 2) else 0.0
        target_dur = (n_reqs - 1) / qps if n_reqs > 1 else 1.0
        time_scale = (target_dur / raw_dur) if raw_dur > 0.0 else 1.0

        for i in range(n_reqs):
            pk = p_keys[_sample_zipf(rng, cdf)]
            if real_rows is not None:
                rel_s, raw_ctx, raw_gen = real_rows[i % len(real_rows)]
                t_cur = rel_s * time_scale
                suf_len = max(4, min(max_suffix_cap, raw_ctx))
                gen_len = max(4, min(max_gen_cap, raw_gen))
            else:
                if rem_phase <= 0:
                    in_burst = not in_burst
                    if in_burst:
                        cur_mult = rng.uniform(3.5, 5.0)
                        rem_phase = rng.randint(6, 12)
                    else:
                        cur_mult = 1.0
                        rem_phase = rng.randint(4, 8)
                if i > 0:
                    t_s += rng.expovariate(max(0.05, base_qps * cur_mult))
                rem_phase -= 1
                t_cur = t_s
                tail_boost = 1.30 if in_burst else 1.0
                suf_len = _sample_lognormal_int(
                    rng, mu=suf_mu + math.log(tail_boost), sigma=0.92, low=4, high=max_suffix_cap
                )
                gen_len = _sample_lognormal_int(rng, mu=gen_mu, sigma=0.72, low=4, high=max_gen_cap)
            prompt_ids = default_prefixes[pk] + [rng.randint(10, 200) for _ in range(suf_len)]
            max_suf_seen = max(max_suf_seen, suf_len + gen_len + 32)
            specs.append(
                RequestSpec(
                    req_id=i,
                    prefix_key=pk,
                    prompt_ids=prompt_ids,
                    max_new_tokens=gen_len,
                    arrival_step=int(math.floor(t_cur / step_dt_s)),
                    arrival_time_ms=round(t_cur * 1000.0, 3),
                    expected_remaining_steps=gen_len,
                )
            )
        return specs, default_prefixes, max_suf_seen + 32, trace_source

    # code_agent: multi-turn ReAct / Reflection / Plan-and-Execute tree forks + rollbacks + think-time
    trace_source = "calibrated_agentic:coreflow_grape_tree"
    p_keys, default_prefixes = _make_shared_prefixes(rng, "agent_repo", n_repos, prefix_len)
    cdf = _zipf_cdf(n_repos, exponent=1.0)
    max_branch = max(2, min(4, max_conc - 1))
    mean_group_sz = 1.0 + 0.5 * (1.0 + float(max_branch))
    group_qps = max(0.05, qps / mean_group_sz)
    think_time_base_ms = 20.0 if synthetic_tiny else 180.0

    specs = []
    max_suf_seen = 0
    cur_id = 0
    cur_step = 0
    t_group_s = 0.0
    rb_assigned = 0
    while cur_id < n_reqs:
        if cur_id > 0:
            t_group_s += rng.expovariate(group_qps)
        root_arr_ms = round(t_group_s * 1000.0, 3)
        pk = p_keys[_sample_zipf(rng, cdf)]
        rem = n_reqs - cur_id
        branch_n = min(rem - 1, rng.randint(1, max_branch)) if rem > 1 else 0
        root_suf = _sample_lognormal_int(
            rng,
            mu=math.log(max(8.0, min(max_suffix_cap // 2, max(chunk_size // 2, 16)))),
            sigma=0.65,
            low=4,
            high=max(8, max_suffix_cap - max_gen_cap),
        )
        root_gen = _sample_lognormal_int(
            rng,
            mu=math.log(max(12.0, min(max_gen_cap, max(chunk_size // 2, 16)))),
            sigma=0.50,
            low=12,
            high=max(16, max_gen_cap),
        )
        root_id = cur_id
        if rng.random() < 0.25:
            rb_steps = max(2, min(16, root_gen // 4))
            rb_at: Optional[int] = max(rb_steps, min(root_gen - 2, max(4, chunk_size // 2 if chunk_size <= 64 else 24)))
            rb_assigned += 1
        else:
            rb_steps = 0
            rb_at = None

        specs.append(
            RequestSpec(
                req_id=root_id,
                prefix_key=pk,
                prompt_ids=default_prefixes[pk] + [rng.randint(10, 200) for _ in range(root_suf)],
                max_new_tokens=root_gen,
                arrival_step=cur_step,
                arrival_time_ms=root_arr_ms,
                rollback_at_step=rb_at,
                rollback_steps=rb_steps,
                expected_remaining_steps=root_gen,
            )
        )
        max_suf_seen = max(max_suf_seen, root_suf + root_gen + 32)
        cur_id += 1

        # ReAct / Reflection / Plan-and-Execute tree forks with explicit tool think-time
        for b in range(branch_n):
            child_gen = _sample_lognormal_int(
                rng,
                mu=math.log(max(10.0, min(max_gen_cap, max(chunk_size // 2, 14)))),
                sigma=0.55,
                low=8,
                high=max(12, max_gen_cap),
            )
            if rng.random() < 0.25:
                c_rb_steps = max(2, min(16, child_gen // 4))
                c_rb_at: Optional[int] = max(2, min(child_gen - 2, max(4, chunk_size // 2 if chunk_size <= 64 else 20)))
                rb_assigned += 1
            else:
                c_rb_steps = 0
                c_rb_at = None
            think_delay = think_time_base_ms * (1.0 + 0.5 * b) * rng.uniform(0.75, 1.35)
            child_arr_ms = round(root_arr_ms + think_delay, 3)
            fork_offset = 1 if b < 2 else 2
            specs.append(
                RequestSpec(
                    req_id=cur_id,
                    fork_parent_id=root_id,
                    max_new_tokens=child_gen,
                    arrival_step=cur_step + min(fork_offset, max(1, root_gen - 3)),
                    arrival_time_ms=child_arr_ms,
                    rollback_at_step=c_rb_at,
                    rollback_steps=c_rb_steps,
                    expected_remaining_steps=child_gen,
                )
            )
            max_suf_seen = max(max_suf_seen, root_suf + child_gen + 32)
            cur_id += 1

        cur_step += rng.randint(4, 12)

    if n_reqs >= 5 and rb_assigned == 0:
        sp0 = specs[0]
        rb_steps = max(2, min(16, sp0.max_new_tokens // 4))
        sp0.rollback_steps = rb_steps
        sp0.rollback_at_step = max(2, min(sp0.max_new_tokens - 2, rb_steps))

    return specs, default_prefixes, max_suf_seen + 32, trace_source


def summarize_r4_trace(
    trace_name: str,
    specs: Sequence[RequestSpec],
    default_prefixes: Dict[Tuple[Any, ...], List[int]],
    prefix_len: int,
    *,
    target_qps: float,
    trace_source: str,
) -> Dict[str, Any]:
    """Build saved empirical CDF summary for length & inter-arrival distributions."""
    prompt_lens: List[float] = []
    suffix_lens: List[float] = []
    gen_lens: List[float] = []
    arrivals_ms = sorted(float(r.arrival_time_ms or 0.0) for r in specs)
    inter_arrivals_ms = [arrivals_ms[i] - arrivals_ms[i - 1] for i in range(1, len(arrivals_ms))]
    dur_s = round((arrivals_ms[-1] - arrivals_ms[0]) / 1000.0, 4) if len(arrivals_ms) >= 2 else 0.0
    eff_qps = round((len(specs) - 1) / dur_s, 4) if dur_s > 0.0 else 0.0

    forks = 0
    rollbacks = 0
    fanout: Dict[str, int] = {}
    for r in specs:
        if r.fork_parent_id is not None:
            forks += 1
        else:
            pl = len(r.prompt_ids) if r.prompt_ids is not None else 0
            prompt_lens.append(float(pl))
            suffix_lens.append(float(max(0, pl - prefix_len)))
        gen_lens.append(float(r.max_new_tokens))
        if r.rollback_at_step is not None:
            rollbacks += 1
        if r.prefix_key is not None:
            k = str(r.prefix_key)
            fanout[k] = fanout.get(k, 0) + 1

    return {
        "trace_name": trace_name,
        "trace_source": trace_source,
        "num_reqs": len(specs),
        "num_shared_prefixes": len(default_prefixes),
        "prefix_len": int(prefix_len),
        "target_qps": round(float(target_qps), 4),
        "effective_qps": eff_qps,
        "trace_duration_s": dur_s,
        "fork_count": forks,
        "rollback_count": rollbacks,
        "rollback_frac": round(rollbacks / float(max(1, len(specs))), 4),
        "prefix_fanout_top": sorted(fanout.values(), reverse=True)[:5],
        "prompt_len_cdf": compute_empirical_cdf(prompt_lens),
        "suffix_len_cdf": compute_empirical_cdf(suffix_lens),
        "gen_len_cdf": compute_empirical_cdf(gen_lens),
        "inter_arrival_ms_cdf": compute_empirical_cdf(inter_arrivals_ms),
    }


# ---------------------------------------------------------------------------
# Low-Overhead Background NVML Timeline Monitor (hw_counter pass ONLY)
# ---------------------------------------------------------------------------


class NVMLTimelineMonitor:
    """100 ms background `pynvml` sampler with synchronized serving event markers.

    Fail-closed: if `pynvml` cannot initialize, `available` is `False` and `error_code`
    is set; no synthetic power/utilization data is ever emitted.
    """

    def __init__(self, device_index: int = 0, poll_interval_s: float = 0.10) -> None:
        self.device_index = int(device_index)
        self.poll_interval_s = max(0.02, float(poll_interval_s))
        self.available: bool = False
        self.error_code: Optional[str] = None
        self.error_detail: Optional[str] = None
        self._pynvml: Any = None
        self._handle: Any = None
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._t0: float = 0.0
        self._pending_event: Optional[str] = None
        self.samples: List[Dict[str, Any]] = []
        self.event_markers: List[Dict[str, Any]] = []

    def init(self) -> bool:
        if not torch.cuda.is_available():
            self.available = False
            self.error_code = "CUDA_UNAVAILABLE"
            self.error_detail = "torch.cuda.is_available() is False"
            return False
        try:
            import pynvml as _pynvml

            _pynvml.nvmlInit()
            self._handle = _pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            self._pynvml = _pynvml
            self.available = True
            return True
        except Exception as exc:
            self.available = False
            self.error_code = "PYNVML_UNAVAILABLE"
            self.error_detail = repr(exc)[:300]
            return False

    def mark_event(self, event_tag: str, info: Optional[Dict[str, Any]] = None) -> None:
        with self._lock:
            self._pending_event = str(event_tag)
            elapsed = round(max(0.0, time.perf_counter() - self._t0), 4) if self._t0 > 0.0 else 0.0
            entry: Dict[str, Any] = {"elapsed_s": elapsed, "event_tag": str(event_tag)}
            if info:
                entry["info"] = dict(info)
            self.event_markers.append(entry)

    def _sample_once(self) -> Optional[Dict[str, Any]]:
        if not self.available or self._pynvml is None or self._handle is None:
            return None
        elapsed_s = round(max(0.0, time.perf_counter() - self._t0), 4)
        power_w: Optional[float] = None
        sm_util_pct: Optional[float] = None
        vram_pct: Optional[float] = None

        try:
            power_w = round(self._pynvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0, 3)
        except Exception:
            power_w = None
        try:
            util = self._pynvml.nvmlDeviceGetUtilizationRates(self._handle)
            sm_util_pct = float(util.gpu)
        except Exception:
            sm_util_pct = None
        try:
            mem = self._pynvml.nvmlDeviceGetMemoryInfo(self._handle)
            if mem.total > 0:
                vram_pct = round(100.0 * float(mem.used) / float(mem.total), 2)
        except Exception:
            vram_pct = None

        with self._lock:
            ev_tag = self._pending_event
            self._pending_event = None
        return {
            "elapsed_s": elapsed_s,
            "sm_util_pct": sm_util_pct,
            "power_w": power_w,
            "vram_pct": vram_pct,
            "event_tag": ev_tag,
        }

    def _worker(self) -> None:
        while not self._stop_evt.is_set():
            s = self._sample_once()
            if s is not None:
                self.samples.append(s)
            self._stop_evt.wait(self.poll_interval_s)

    def start(self) -> None:
        if not self.available:
            return
        self.samples = []
        self.event_markers = []
        self._pending_event = None
        self._stop_evt.clear()
        self._t0 = time.perf_counter()
        # Capture initial sample at t=0
        first = self._sample_once()
        if first is not None:
            self.samples.append(first)
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._thread is not None:
            self._stop_evt.set()
            self._thread.join(timeout=5.0)
            self._thread = None
        if self.available:
            last = self._sample_once()
            if last is not None:
                self.samples.append(last)

    def shutdown(self) -> None:
        self.stop()
        if self._pynvml is not None:
            with contextlib.suppress(Exception):
                self._pynvml.nvmlShutdown()
            self._pynvml = None
            self._handle = None
            self.available = False


# ---------------------------------------------------------------------------
# Engine Sizing & Execution Helpers
# ---------------------------------------------------------------------------


def _compute_pool_pages(
    specs: Sequence[RequestSpec],
    *,
    num_shared_prefixes: int,
    prefix_len: int,
    chunk_size: int,
    phys_size: int,
    max_conc: int,
    cap_gib: float,
    base_cfg: DualPageConfig,
    prefix_promoted: bool = False,
) -> Tuple[int, int]:
    sub = max(1, chunk_size // phys_size)
    shared_p = (
        0
        if prefix_promoted
        else (max(1, num_shared_prefixes) * ((prefix_len + phys_size - 1) // phys_size) if prefix_len > 0 else 0)
    )
    priv_pages_list: List[int] = []
    for sp in specs:
        suf_toks = max(0, len(sp.prompt_ids) - prefix_len) if sp.prompt_ids is not None else 0
        priv_toks = suf_toks + max(0, sp.max_new_tokens)
        priv_pages_list.append((priv_toks + phys_size - 1) // phys_size)
    priv_pages_list.sort(reverse=True)
    top_conc_priv = sum(priv_pages_list[: max(1, max_conc)])
    max_priv_single = priv_pages_list[0] if priv_pages_list else sub
    staging_margin = max_conc * 2 + max(2, num_shared_prefixes) + 2
    pool_pages = max(16, shared_p + top_conc_priv + staging_margin)
    max_pages_req = max(8, ((prefix_len + phys_size - 1) // phys_size) + max_priv_single + max(2, sub) + 2)

    per_page_bytes = _estimate_dualpage_pool_bytes(base_cfg, 1, phys_size)
    if per_page_bytes > 0:
        max_cap_pages = max(16, int((float(cap_gib) * (1024 ** 3)) // per_page_bytes))
        pool_pages = min(pool_pages, max_cap_pages)
    return int(pool_pages), int(max_pages_req)


def _make_engine(
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: Sequence[torch.Tensor],
    proj_w: Sequence[Optional[torch.Tensor]],
    b_name: str,
    *,
    num_prefixes: int,
    chunk_size: int,
    physical_page_size: int,
    max_batch_slots: int,
    max_kv_len: int,
    max_suffix_len: int,
    pool_pages: int,
    max_pages_per_req: int,
    device: torch.device,
    dtype: torch.dtype,
    auto_promote_enabled: bool,
    static_kv_max_seq_len: Optional[int] = None,
) -> Qwen3DualPageEngine:
    spec = BASELINE_SPECS[b_name]
    policy = spec["promotion_policy"]
    if policy == "always_dual" and not auto_promote_enabled:
        anchor_pool_sz = max(4, 1 + num_prefixes + 2)
    else:
        anchor_pool_sz = max(12, 1 + num_prefixes + max_batch_slots + 4)

    cfg = clone_config(
        base_cfg,
        chunk_size=chunk_size,
        physical_page_size=physical_page_size,
        max_batch_size=max_batch_slots,
        anchor_pool_size=anchor_pool_sz,
        page_pool_size=max(16, pool_pages),
        max_pages_per_request=max(8, max_pages_per_req),
        promotion_policy=policy,
        fixed_merge_k=spec["fixed_merge_k"],
        split_t=recommended_split_t(max(1, max_batch_slots - num_prefixes - 2)),
    )
    eng = Qwen3DualPageEngine(
        model=model,
        config=cfg,
        conv_w_layers=conv_w,
        proj_w_layers=proj_w,
        backend=spec["backend"],
        max_kv_len=max_kv_len,
        device=device,
        dtype=dtype,
        shared_prefix_only=True,
        static_kv_max_seq_len=static_kv_max_seq_len,
    )
    eng.register_shared_prefix_cache(max_suffix_len=max_suffix_len)
    return eng


def _select_representative_hw_qps(qps_list: Sequence[float], count: int) -> List[float]:
    """Select 1-2 representative steady-state QPS points from the sweep for the hw_counter pass."""
    if not qps_list or count <= 0:
        return []
    uniq = sorted(set(float(q) for q in qps_list))
    if len(uniq) <= count:
        return uniq
    mid_idx = len(uniq) // 2
    if count == 1:
        return [uniq[mid_idx]]
    # Pick low-mid steady state and upper-mid operating point
    idx_a = max(0, mid_idx - 1)
    idx_b = min(len(uniq) - 1, mid_idx + 1)
    if idx_a == idx_b:
        return [uniq[idx_a]]
    return [uniq[idx_a], uniq[idx_b]]


def _count_model_params(model: Any) -> int:
    try:
        return int(sum(p.numel() for p in model.parameters()))
    except Exception:
        return 0


def _build_record_from_run(
    *,
    trace_name: str,
    trace_source: str,
    baseline: str,
    target_qps: float,
    measurement_mode: str,
    num_reqs: int,
    prefix_len: int,
    chunk_size: int,
    phys_size: int,
    pool_pages: int,
    res: Dict[str, Any],
    vram_bd: Dict[str, float],
    warmup_done: bool,
    model_params: int,
    mean_seq_len: int,
    peak_bf16_tflops: Optional[float],
    num_layers: int,
    d_model: int,
    hw_fields: Optional[Dict[str, Any]] = None,
    status: str = STATUS_COLLECTED,
    error_code: Optional[str] = None,
) -> Dict[str, Any]:
    tok_s = float(res["throughput_tok_per_s"])
    peak_vram_gib = float(res["peak_vram_gib"])
    tok_per_gb_s = compute_tokens_per_gb_s(tok_s, peak_vram_gib)
    mfu_val = (
        round(
            compute_mfu(
                tok_s,
                model_params,
                mean_seq_len,
                peak_bf16_tflops,
                num_layers=num_layers,
                d_model=d_model,
            ),
            6,
        )
        if (peak_bf16_tflops is not None and peak_bf16_tflops > 0.0 and model_params > 0)
        else None
    )
    frag = res.get("fragmentation_telemetry", {})
    nvml_attached = measurement_mode == MEASUREMENT_MODE_HW_COUNTER

    base_hw = {k: None for k in NVML_HARDWARE_FIELDS}
    if hw_fields and measurement_mode == MEASUREMENT_MODE_HW_COUNTER and status == STATUS_COLLECTED:
        for k in NVML_HARDWARE_FIELDS:
            if k in hw_fields:
                base_hw[k] = hw_fields[k]

    rec: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "measurement_mode": measurement_mode,
        "status": status,
        "error_code": error_code,
        "profiler_attached": False,
        "nvml_attached": nvml_attached,
        "trace": trace_name,
        "trace_source": trace_source,
        "baseline": baseline,
        "arrival_mode": res["arrival_mode"],
        "target_qps": round(float(target_qps), 4),
        "num_reqs": int(num_reqs),
        "completed_requests": int(res["completed_requests"]),
        "prefix_len": int(prefix_len),
        "chunk_size": int(chunk_size),
        "physical_page_size": int(phys_size),
        "pool_pages": int(pool_pages),
        "total_generated_tokens": int(res["total_generated_tokens"]),
        "total_wall_ms": round(float(res["total_wall_ms"]), 3),
        "sim_total_ms": round(float(res["sim_total_ms"]), 3),
        "idle_fast_forward_ms": round(float(res["idle_fast_forward_ms"]), 3),
        "throughput_tok_per_s": round(tok_s, 3),
        "tokens_per_gb_s": round(tok_per_gb_s, 4),
        "mfu": mfu_val,
        "ttft_p50_ms": round(float(res["ttft_p50_ms"]), 3),
        "ttft_p95_ms": round(float(res["ttft_p95_ms"]), 3),
        "ttft_p99_ms": round(float(res["ttft_p99_ms"]), 3),
        "tpot_p50_ms": round(float(res["tpot_p50_ms"]), 3),
        "tpot_p95_ms": round(float(res["tpot_p95_ms"]), 3),
        "tpot_p99_ms": round(float(res["tpot_p99_ms"]), 3),
        "req_tpot_p50_ms": round(float(res["req_tpot_p50_ms"]), 3),
        "req_tpot_p95_ms": round(float(res["req_tpot_p95_ms"]), 3),
        "req_tpot_p99_ms": round(float(res["req_tpot_p99_ms"]), 3),
        "goodput_frac_mean": round(float(res["goodput_frac"]), 6),
        "joint_slo_attainment_p95": res["joint_slo_attainment_p95"],
        "joint_slo_attainment_p99": res["joint_slo_attainment_p99"],
        "slo_tiers": res["slo_tiers"],
        "goodput_grid": res["goodput_grid"],
        "peak_vram_gib": round(peak_vram_gib, 5),
        "peak_vram_mb": round(float(res["peak_vram_bytes"]) / (1024.0 ** 2), 2),
        "mean_internal_frag_ratio": frag.get("mean_internal_frag_ratio", 0.0),
        "max_internal_frag_ratio": frag.get("max_internal_frag_ratio", 0.0),
        "mean_external_frag_ratio": frag.get("mean_external_frag_ratio", 0.0),
        "max_external_frag_ratio": frag.get("max_external_frag_ratio", 0.0),
        "peak_active_pages": frag.get("peak_active_pages", 0),
        "min_free_pages": frag.get("min_free_pages", 0),
        "promotions": int(res["promotions"]),
        "auto_promoted_prefixes": int(res["auto_promoted_prefixes"]),
        "async_promotions": int(res["async_promotions"]),
        "rollbacks": int(res["rollbacks"]),
        "zero_flop_commits": int(res["zero_flop_commits"]),
        "timings": {k: round(float(v), 3) for k, v in res["timings"].items()},
        "warmup_done": bool(warmup_done),
        **vram_bd,
        **base_hw,
    }
    return rec


def resolve_caps_and_guard_smoke(
    *,
    is_full: bool,
    is_smoke: bool,
    synthetic: bool,
    num_reqs: int,
    max_suffix_cap: Optional[int],
    max_gen_cap: Optional[int],
    pdef: Dict[str, Any],
) -> Tuple[str, bool, int, int]:
    """Resolve `(run_profile, smoke_flag, resolved_max_suffix_cap, resolved_max_gen_cap)` with INC-028 guard.

    Prevents `--smoke` (or omitted mode flag) implicit truncation (`max_suffix_cap=1536, max_gen_cap=128`)
    from silently masquerading as a main-experiment sweep (`num_reqs >= 50` on non-synthetic runs).
    """
    if is_full and is_smoke:
        raise ValueError("Cannot specify both --full and --smoke.")
    run_profile = "full" if is_full else "smoke"
    smoke_flag = run_profile == "smoke"
    resolved_suffix_cap = int(pdef["max_suffix_cap"] if max_suffix_cap is None else max_suffix_cap)
    resolved_gen_cap = int(pdef["max_gen_cap"] if max_gen_cap is None else max_gen_cap)
    if resolved_suffix_cap <= 0:
        raise ValueError(f"--max-suffix-cap must be positive, got {resolved_suffix_cap}")
    if resolved_gen_cap <= 0:
        raise ValueError(f"--max-gen-cap must be positive, got {resolved_gen_cap}")

    # INC-028 guard: disallow --smoke (or implicit smoke) from masquerading as a main experiment
    if smoke_flag and (not synthetic) and int(num_reqs) >= 50:
        if max_suffix_cap is None or max_gen_cap is None:
            raise ValueError(
                f"INC-028 violation: --smoke (or implicit smoke profile) with main-experiment scale "
                f"num_reqs={num_reqs} would silently truncate max_suffix_cap={resolved_suffix_cap} / "
                f"max_gen_cap={resolved_gen_cap}. Pass --full for main experiments or explicitly specify "
                "both --max-suffix-cap and --max-gen-cap."
            )
    return run_profile, smoke_flag, resolved_suffix_cap, resolved_gen_cap


def main() -> None:
    parser = argparse.ArgumentParser(
        description="DualPage Round 4 Block 2C: Real-Trace Multi-QPS SLO Goodput & NVML Telemetry"
    )
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument("--smoke", action="store_true", default=False, help="Fast L4 gate (n=24, 2 QPS)")
    mode_grp.add_argument("--full", action="store_true", default=False, help="Full sweep (n=500, 5 QPS)")
    parser.add_argument("--traces", type=str, default=",".join(VALID_TRACES))
    parser.add_argument("--baselines", type=str, default=None)
    parser.add_argument("--qps-list", type=str, default=None, help="Comma-separated QPS sweep points")
    parser.add_argument("--hw-telemetry-qps", type=str, default=None, help="Optional explicit QPS list for hw_counter pass")
    parser.add_argument("--num-reqs", type=int, default=None)
    parser.add_argument("--model", type=str, default="zhongweixie/inplace-ttt-qwen3-4b-64k-ttt")
    parser.add_argument("--out-dir", type=str, default="results/round4/r4_slo_goodput")
    parser.add_argument("--prefix-len", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--physical-page-size", type=int, default=None)
    parser.add_argument("--max-concurrency", type=int, default=None)
    parser.add_argument(
        "--max-suffix-cap",
        type=int,
        default=None,
        help="Explicit maximum private suffix token cap (prevents INC-028 --smoke implicit truncation).",
    )
    parser.add_argument(
        "--max-gen-cap",
        type=int,
        default=None,
        help="Explicit maximum generated token cap (prevents INC-028 --smoke implicit truncation).",
    )
    parser.add_argument("--slo1-ttft-ms", type=float, default=DEFAULT_SLO_TIERS["SLO1"][0])
    parser.add_argument("--slo1-tpot-ms", type=float, default=DEFAULT_SLO_TIERS["SLO1"][1])
    parser.add_argument("--slo2-ttft-ms", type=float, default=DEFAULT_SLO_TIERS["SLO2"][0])
    parser.add_argument("--slo2-tpot-ms", type=float, default=DEFAULT_SLO_TIERS["SLO2"][1])
    parser.add_argument("--nvml-poll-ms", type=float, default=100.0)
    parser.add_argument("--skip-hw-pass", action="store_true", default=False)
    parser.add_argument("--sharegpt-file", type=str, default=None)
    parser.add_argument("--azure-conv-csv", type=str, default=None)
    parser.add_argument("--azure-code-csv", type=str, default=None)
    parser.add_argument("--offline-traces", action="store_true", default=False)
    parser.add_argument("--trace-stats-only", action="store_true", default=False)
    parser.add_argument("--synthetic", action="store_true", default=False)
    parser.add_argument("--peak-bf16-tflops", type=float, default=None)
    parser.add_argument("--max-batch-seconds", "--wall-budget-s", dest="max_batch_seconds", type=float, default=None)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    args = parser.parse_args()

    prelim_profile = "full" if args.full else "smoke"
    pdef = dict(MODE_DEFAULTS[prelim_profile])
    if args.synthetic:
        pdef.update(SYNTHETIC_DEFAULTS)

    num_reqs = int(pdef["num_reqs"] if args.num_reqs is None else args.num_reqs)
    run_profile, smoke_flag, resolved_max_suffix_cap, resolved_max_gen_cap = resolve_caps_and_guard_smoke(
        is_full=bool(args.full),
        is_smoke=bool(args.smoke),
        synthetic=bool(args.synthetic),
        num_reqs=num_reqs,
        max_suffix_cap=args.max_suffix_cap,
        max_gen_cap=args.max_gen_cap,
        pdef=pdef,
    )
    qps_list = parse_float_list(args.qps_list, pdef["qps_list"])
    prefix_len = int(pdef["prefix_len"] if args.prefix_len is None else args.prefix_len)
    chunk_size = int(pdef["chunk_size"] if args.chunk_size is None else args.chunk_size)
    max_conc = int(pdef["max_conc"] if args.max_concurrency is None else args.max_concurrency)
    traces = parse_str_list(args.traces, list(VALID_TRACES))
    for tr in traces:
        if tr not in VALID_TRACES:
            raise ValueError(f"Unknown trace {tr!r}; valid={VALID_TRACES}")
    default_bl = SMOKE_BASELINES if run_profile == "smoke" else DEFAULT_BASELINES
    baselines = parse_str_list(args.baselines, list(default_bl))
    for b in baselines:
        if b not in BASELINE_SPECS:
            raise ValueError(f"Unknown baseline {b!r}; valid={tuple(BASELINE_SPECS.keys())}")

    slo_tiers: Dict[str, Tuple[float, float]] = {
        "SLO1": (float(args.slo1_ttft_ms), float(args.slo1_tpot_ms)),
        "SLO2": (float(args.slo2_ttft_ms), float(args.slo2_tpot_ms)),
    }

    hw_qps_list = (
        parse_float_list(args.hw_telemetry_qps, [])
        if args.hw_telemetry_qps is not None
        else _select_representative_hw_qps(qps_list, int(pdef["hw_qps_count"]))
    )

    trace_file_map = {
        "sharegpt": args.sharegpt_file,
        "azure_conv": args.azure_conv_csv,
        "azure_code": args.azure_code_csv,
        "code_agent": None,
    }
    allow_net = not (args.offline_traces or args.synthetic)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Trace-stats-only mode (fast zero-GPU CDF generation & determinism audit)
    if args.trace_stats_only:
        cdf_report: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "profile": run_profile,
            "smoke": smoke_flag,
            "resolved_max_suffix_cap": resolved_max_suffix_cap,
            "resolved_max_gen_cap": resolved_max_gen_cap,
            "num_reqs": num_reqs,
            "qps_list": qps_list,
            "prefix_len": prefix_len,
            "chunk_size": chunk_size,
            "seed": args.seed,
            "traces": {},
        }
        for tr in traces:
            tr_cdfs: Dict[str, Any] = {}
            for q in qps_list:
                specs, dp, max_suf, tr_src = build_r4_trace_specs(
                    tr,
                    num_reqs=num_reqs,
                    target_qps=q,
                    prefix_len=prefix_len,
                    chunk_size=chunk_size,
                    max_conc=max_conc,
                    max_suffix_cap=resolved_max_suffix_cap,
                    max_gen_cap=resolved_max_gen_cap,
                    n_prefixes=int(pdef["n_prefixes"]),
                    n_repos=int(pdef["n_repos"]),
                    seed=args.seed,
                    synthetic_tiny=args.synthetic,
                    trace_file=trace_file_map[tr],
                    allow_network=allow_net,
                )
                tr_cdfs[f"qps_{q}"] = summarize_r4_trace(
                    tr, specs, dp, prefix_len, target_qps=q, trace_source=tr_src
                )
                tr_cdfs[f"qps_{q}"]["max_suffix_len"] = max_suf
            cdf_report["traces"][tr] = tr_cdfs
        write_json(out_dir / "r4_trace_cdf_summaries.json", cdf_report)
        print(f"[R4SLO:trace-stats-only] Wrote CDF summaries for {traces} -> {out_dir}")
        return

    device = torch.device(args.device)
    dtype = dtype_from_str(args.dtype)
    budget = WallBudget(
        float(args.max_batch_seconds)
        if args.max_batch_seconds is not None
        else (480.0 if device.type == "cuda" else 0.0)
    )
    phys_size = _resolve_phys_page_size(chunk_size, args.physical_page_size, device, args.synthetic)
    auto_min_pref = min(512, max(16, prefix_len)) if args.synthetic else 512

    meta_env = collect_run_metadata()
    gpu_name = str(meta_env.get("gpu_name", "cpu"))
    peak_bf16_tflops = (
        float(args.peak_bf16_tflops)
        if args.peak_bf16_tflops is not None
        else lookup_gpu_peak_bf16_tflops(gpu_name)
    )

    model, base_cfg, conv_w, proj_w, _tok = load_shared_qwen3(
        args.model, device=device, dtype=dtype, synthetic=args.synthetic
    )
    model_params = _count_model_params(model)

    rec_path = out_dir / "r4_slo_records.jsonl"
    per_req_path = out_dir / "r4_per_request_metrics.jsonl.gz"
    timeline_path = out_dir / "r4_nvml_and_frag_timelines.jsonl.gz"

    key_fields = ("measurement_mode", "trace", "baseline", "target_qps", "num_reqs", "prefix_len")
    done_keys = load_completed_keys(rec_path, key_fields) if args.resume else set()

    all_records: List[Dict[str, Any]] = []
    if rec_path.exists():
        with open(rec_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    with contextlib.suppress(json.JSONDecodeError):
                        all_records.append(json.loads(line))

    clean_ref_lookup: Dict[Tuple[str, str, float], Dict[str, Any]] = {}
    for r in all_records:
        if r.get("measurement_mode") == MEASUREMENT_MODE_CLEAN_TIMING and r.get("status") == STATUS_COLLECTED:
            clean_ref_lookup[(str(r["trace"]), str(r["baseline"]), float(r["target_qps"]))] = r

    trace_cdf_summaries: Dict[str, Any] = {}
    newly_written = 0
    oom_count = 0

    def _run_one_pass(
        *,
        tr: str,
        b_name: str,
        qps: float,
        specs: List[RequestSpec],
        default_prefixes: Dict[Tuple[Any, ...], List[int]],
        max_suf: int,
        tr_src: str,
        measurement_mode: str,
    ) -> Optional[Dict[str, Any]]:
        nonlocal newly_written, oom_count
        rkey = (measurement_mode, tr, b_name, round(float(qps), 4), num_reqs, prefix_len)
        if rkey in done_keys:
            return None

        b_spec = BASELINE_SPECS[b_name]
        auto_promo = bool(b_spec["auto_promote_shared_prefix"])
        async_promo = bool(b_spec["async_promotion"])
        b_prefix_promoted = bool(auto_promo or b_spec["promotion_policy"] != "always_dual")
        pool_pages, max_pages_req = _compute_pool_pages(
            specs,
            num_shared_prefixes=len(default_prefixes),
            prefix_len=prefix_len,
            chunk_size=chunk_size,
            phys_size=phys_size,
            max_conc=max_conc,
            cap_gib=float(pdef["cap_gib"]),
            base_cfg=base_cfg,
            prefix_promoted=b_prefix_promoted,
        )
        max_kv = prefix_len + max_suf + 64
        slot_margin = 3

        nvml_mon: Optional[NVMLTimelineMonitor] = None
        if measurement_mode == MEASUREMENT_MODE_HW_COUNTER:
            nvml_mon = NVMLTimelineMonitor(device_index=0, poll_interval_s=args.nvml_poll_ms / 1000.0)
            if not nvml_mon.init():
                # Fail-closed: record explicit not_collected with all HW fields None
                fail_rec: Dict[str, Any] = {
                    "schema_version": SCHEMA_VERSION,
                    "measurement_mode": MEASUREMENT_MODE_HW_COUNTER,
                    "smoke": smoke_flag,
                    "resolved_max_suffix_cap": resolved_max_suffix_cap,
                    "resolved_max_gen_cap": resolved_max_gen_cap,
                    "status": STATUS_NOT_COLLECTED,
                    "error_code": nvml_mon.error_code or "PYNVML_UNAVAILABLE",
                    "error_detail": nvml_mon.error_detail,
                    "profiler_attached": False,
                    "nvml_attached": False,
                    "trace": tr,
                    "trace_source": tr_src,
                    "baseline": b_name,
                    "target_qps": round(float(qps), 4),
                    "num_reqs": int(num_reqs),
                    "prefix_len": int(prefix_len),
                    **{k: None for k in NVML_HARDWARE_FIELDS},
                }
                append_jsonl(rec_path, fail_rec)
                all_records.append(fail_rec)
                done_keys.add(rkey)
                newly_written += 1
                return fail_rec

        clear_cuda_memory()
        eng: Optional[Qwen3DualPageEngine] = None
        warmup_done = False
        try:
            eng = _make_engine(
                model,
                base_cfg,
                conv_w,
                proj_w,
                b_name,
                num_prefixes=len(default_prefixes),
                chunk_size=chunk_size,
                physical_page_size=phys_size,
                max_batch_slots=max_conc + len(default_prefixes) + slot_margin,
                max_kv_len=max_kv,
                max_suffix_len=max_suf + 32,
                pool_pages=pool_pages,
                max_pages_per_req=max_pages_req,
                device=device,
                dtype=dtype,
                auto_promote_enabled=auto_promo,
                static_kv_max_seq_len=prefix_len + 64,
            )
            warmup_done = _warmup_engine_for_serving(
                eng,
                prefix_len=prefix_len,
                chunk_size=chunk_size,
                max_conc=max_conc,
                max_suffix_len=max_suf + 32,
                device=device,
            )
            ev_cb: Optional[Callable[[str, Dict[str, Any]], None]] = (
                nvml_mon.mark_event if nvml_mon is not None else None
            )
            driver = ContinuousBatchingDriver(
                eng,
                max_concurrency=max_conc,
                ttft_slo_ms=slo_tiers["SLO1"][0],
                tpot_slo_ms=slo_tiers["SLO1"][1],
                default_prefix_ids=default_prefixes,
                auto_promote_shared_prefix=auto_promo,
                auto_promote_min_prefix_len=auto_min_pref,
                auto_promote_min_fanout=2,
                async_promotion=async_promo,
                slo_grid=DEFAULT_SLO_GRID,
                slo_tiers=slo_tiers,
                arrival_mode="wall_clock",
                frag_sample_interval_steps=8 if run_profile == "smoke" else 16,
                step_event_callback=ev_cb,
            )

            if nvml_mon is not None:
                nvml_mon.start()
            res = driver.run(specs)
            if nvml_mon is not None:
                nvml_mon.stop()

            vram_bd = extract_vram_breakdown(eng)
            prompt_lens = [len(s.prompt_ids) for s in specs if s.prompt_ids is not None]
            mean_seq = int(round((sum(prompt_lens) / max(1, len(prompt_lens))) + (res["total_generated_tokens"] / max(1, res["completed_requests"]))))

            hw_fields: Optional[Dict[str, Any]] = None
            rec_status = STATUS_COLLECTED
            rec_err: Optional[str] = None
            if nvml_mon is not None:
                e_sum = integrate_nvml_energy_j(nvml_mon.samples)
                if not e_sum["valid"]:
                    rec_status = STATUS_NOT_COLLECTED
                    rec_err = "NVML_INSUFFICIENT_POWER_SAMPLES"
                else:
                    clean_ref = clean_ref_lookup.get((tr, b_name, round(float(qps), 4)))
                    ov_wall = compute_nvml_overhead_ratio(
                        clean_ref["total_wall_ms"] if clean_ref else None,
                        res["total_wall_ms"],
                    )
                    ov_tpot = compute_nvml_overhead_ratio(
                        clean_ref["tpot_p50_ms"] if clean_ref else None,
                        res["tpot_p50_ms"],
                    )
                    hw_fields = {
                        "total_energy_j": e_sum["total_energy_j"],
                        "j_per_tok": compute_joules_per_token(
                            e_sum["total_energy_j"], res["total_generated_tokens"]
                        ),
                        "power_w_mean": e_sum["power_w_mean"],
                        "power_w_max": e_sum["power_w_max"],
                        "sm_util_pct_mean": e_sum["sm_util_pct_mean"],
                        "sm_util_pct_max": e_sum["sm_util_pct_max"],
                        "vram_pct_max": e_sum["vram_pct_max"],
                        "nvml_sample_count": len(nvml_mon.samples),
                        "nvml_overhead_ratio_wall": ov_wall,
                        "nvml_overhead_ratio_tpot": ov_tpot,
                    }

            rec = _build_record_from_run(
                trace_name=tr,
                trace_source=tr_src,
                baseline=b_name,
                target_qps=qps,
                measurement_mode=measurement_mode,
                num_reqs=num_reqs,
                prefix_len=prefix_len,
                chunk_size=chunk_size,
                phys_size=phys_size,
                pool_pages=pool_pages,
                res=res,
                vram_bd=vram_bd,
                warmup_done=warmup_done,
                model_params=model_params,
                mean_seq_len=mean_seq,
                peak_bf16_tflops=peak_bf16_tflops,
                num_layers=base_cfg.num_hidden_layers,
                d_model=base_cfg.d_model,
                hw_fields=hw_fields,
                status=rec_status,
                error_code=rec_err,
            )
            rec["smoke"] = smoke_flag
            rec["resolved_max_suffix_cap"] = resolved_max_suffix_cap
            rec["resolved_max_gen_cap"] = resolved_max_gen_cap
            append_jsonl(rec_path, rec)
            all_records.append(rec)
            done_keys.add(rkey)
            newly_written += 1

            if measurement_mode == MEASUREMENT_MODE_CLEAN_TIMING and rec_status == STATUS_COLLECTED:
                clean_ref_lookup[(tr, b_name, round(float(qps), 4))] = rec

            # L2: per-request latency & tail TPOT log (for 0-CU re-scoring)
            append_jsonl_gz(
                per_req_path,
                {
                    "measurement_mode": measurement_mode,
                    "smoke": smoke_flag,
                    "resolved_max_suffix_cap": resolved_max_suffix_cap,
                    "resolved_max_gen_cap": resolved_max_gen_cap,
                    "trace": tr,
                    "baseline": b_name,
                    "target_qps": round(float(qps), 4),
                    "num_reqs": int(num_reqs),
                    "per_request_metrics": res["per_request_metrics"],
                },
            )
            # L3: fragmentation time-series & NVML 100ms timeline
            append_jsonl_gz(
                timeline_path,
                {
                    "measurement_mode": measurement_mode,
                    "smoke": smoke_flag,
                    "trace": tr,
                    "baseline": b_name,
                    "target_qps": round(float(qps), 4),
                    "num_reqs": int(num_reqs),
                    "fragmentation_samples": res["fragmentation_telemetry"]["samples"],
                    "nvml_timeline": nvml_mon.samples if nvml_mon is not None else [],
                    "event_markers": nvml_mon.event_markers if nvml_mon is not None else [],
                },
            )
            print(
                f"  [{measurement_mode}][{tr}:{b_name} qps={qps}] "
                f"tok/s={rec['throughput_tok_per_s']:.1f} tok/(GB*s)={rec['tokens_per_gb_s']:.2f} "
                f"SLO1_p95={rec['slo_tiers']['SLO1']['joint_slo_attainment_p95']*100:.1f}% "
                f"SLO2_p95={rec['slo_tiers']['SLO2']['joint_slo_attainment_p95']*100:.1f}% "
                f"frag_int/ext={rec['mean_internal_frag_ratio']:.3f}/{rec['mean_external_frag_ratio']:.3f}"
                + (f" J/tok={rec['j_per_tok']} ov={rec['nvml_overhead_ratio_wall']}" if nvml_mon else ""),
                flush=True,
            )
            return rec
        except Exception as exc:
            if is_oom_error(exc):
                oom_count += 1
                oom_rec = {
                    "schema_version": SCHEMA_VERSION,
                    "measurement_mode": measurement_mode,
                    "smoke": smoke_flag,
                    "resolved_max_suffix_cap": resolved_max_suffix_cap,
                    "resolved_max_gen_cap": resolved_max_gen_cap,
                    "status": STATUS_OOM,
                    "error_code": "CUDA_OOM",
                    "error_detail": str(exc)[:300],
                    "profiler_attached": False,
                    "nvml_attached": measurement_mode == MEASUREMENT_MODE_HW_COUNTER,
                    "trace": tr,
                    "trace_source": tr_src,
                    "baseline": b_name,
                    "target_qps": round(float(qps), 4),
                    "num_reqs": int(num_reqs),
                    "prefix_len": int(prefix_len),
                    **{k: None for k in NVML_HARDWARE_FIELDS},
                }
                append_jsonl(rec_path, oom_rec)
                all_records.append(oom_rec)
                done_keys.add(rkey)
                newly_written += 1
                return oom_rec
            raise
        finally:
            if nvml_mon is not None:
                nvml_mon.shutdown()
            if eng is not None:
                eng.close()
            clear_cuda_memory()

    try:
        for tr in traces:
            if budget.check_exhausted(reserve_s=15.0):
                break
            trace_cdf_summaries[tr] = {}
            for qps in qps_list:
                if budget.check_exhausted(reserve_s=15.0):
                    break
                specs, default_prefixes, max_suf, tr_src = build_r4_trace_specs(
                    tr,
                    num_reqs=num_reqs,
                    target_qps=qps,
                    prefix_len=prefix_len,
                    chunk_size=chunk_size,
                    max_conc=max_conc,
                    max_suffix_cap=resolved_max_suffix_cap,
                    max_gen_cap=resolved_max_gen_cap,
                    n_prefixes=int(pdef["n_prefixes"]),
                    n_repos=int(pdef["n_repos"]),
                    seed=args.seed,
                    synthetic_tiny=args.synthetic,
                    trace_file=trace_file_map[tr],
                    allow_network=allow_net,
                )
                trace_cdf_summaries[tr][f"qps_{qps}"] = summarize_r4_trace(
                    tr, specs, default_prefixes, prefix_len, target_qps=qps, trace_source=tr_src
                )

                # Pass 1: clean_timing across all baselines
                for b_name in baselines:
                    if budget.check_exhausted(reserve_s=15.0):
                        break
                    _run_one_pass(
                        tr=tr,
                        b_name=b_name,
                        qps=qps,
                        specs=specs,
                        default_prefixes=default_prefixes,
                        max_suf=max_suf,
                        tr_src=tr_src,
                        measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                    )

                # Pass 2: decoupled hw_counter NVML timeline on 1-2 representative QPS points
                if not args.skip_hw_pass and any(abs(qps - hq) < 1e-6 for hq in hw_qps_list):
                    for b_name in baselines:
                        if budget.check_exhausted(reserve_s=15.0):
                            break
                        _run_one_pass(
                            tr=tr,
                            b_name=b_name,
                            qps=qps,
                            specs=specs,
                            default_prefixes=default_prefixes,
                            max_suf=max_suf,
                            tr_src=tr_src,
                            measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                        )
    finally:
        release_model_obj(model)

    # Aggregate 90% joint SLO Goodput summary across every (trace, baseline)
    goodput_90_summary: Dict[str, Dict[str, Any]] = {}
    for tr in traces:
        goodput_90_summary[tr] = {}
        for b_name in baselines:
            subset = [
                r for r in all_records
                if r.get("trace") == tr and r.get("baseline") == b_name
            ]
            goodput_90_summary[tr][b_name] = {
                "SLO1_p95": compute_max_qps_at_slo(
                    subset, slo_tier="SLO1", percentile_key="joint_slo_attainment_p95", threshold=0.90
                ),
                "SLO1_p99": compute_max_qps_at_slo(
                    subset, slo_tier="SLO1", percentile_key="joint_slo_attainment_p99", threshold=0.90
                ),
                "SLO2_p95": compute_max_qps_at_slo(
                    subset, slo_tier="SLO2", percentile_key="joint_slo_attainment_p95", threshold=0.90
                ),
                "SLO2_p99": compute_max_qps_at_slo(
                    subset, slo_tier="SLO2", percentile_key="joint_slo_attainment_p99", threshold=0.90
                ),
            }

    write_json(out_dir / "r4_trace_cdf_summaries.json", trace_cdf_summaries)
    summary_payload: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "meta": collect_run_metadata(
            {
                "profile": run_profile,
                "smoke": smoke_flag,
                "args": vars(args),
                "resolved_num_reqs": num_reqs,
                "resolved_qps_list": qps_list,
                "resolved_hw_qps_list": hw_qps_list,
                "resolved_prefix_len": prefix_len,
                "resolved_chunk_size": chunk_size,
                "resolved_physical_page_size": phys_size,
                "resolved_max_suffix_cap": resolved_max_suffix_cap,
                "resolved_max_gen_cap": resolved_max_gen_cap,
                "slo_tiers": {k: list(v) for k, v in slo_tiers.items()},
                "model_params": model_params,
                "peak_bf16_tflops": peak_bf16_tflops,
            }
        ),
        "newly_written": newly_written,
        "total_records": len(all_records),
        "oom_count": oom_count,
        "goodput_90pct_summary": goodput_90_summary,
        "budget": budget.to_dict(),
        "kernel_telemetry": get_kernel_telemetry(),
    }
    write_json(out_dir / "r4_slo_summary.json", summary_payload)
    print(
        f"[R4SLO:{run_profile}] Done newly={newly_written} total={len(all_records)} "
        f"ooms={oom_count} elapsed={budget.elapsed_s():.2f}s -> {out_dir}"
    )


if __name__ == "__main__":
    main()
