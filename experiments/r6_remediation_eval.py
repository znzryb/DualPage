"""Round 6 Option B v2.1 Unified Remediation Evaluation & Gate Runner.

Implements modular, resumable, fail-closed L1-L4 experiment execution for all
Option B v2.1 stages across NVIDIA L4 (G1-G3 gates), NVIDIA A100-40GB, and
NVIDIA RTX PRO 6000 Blackwell Server Edition (`g4` platform tag):

  - `g1_parity_04375`: Layer-by-layer (0..35) Qwen3-4B parity diagnostic
      (`DualPage` vs `PLLMFP32Baseline` vs `official_seq` / `official_seq_bf16`),
      separating teacher-forced 16-step top-1 match from free autoregressive
      divergence (`r4_multifamily_ttt_quality.py:1813`, `reference.py:193,230`).
  - `g1_correctness`: `rb=0` zero CoW snapshot verification, 5-state full
      rollback exactness (`top1==1.0`, `max_logit_diff==0.0`, zero refcount leak),
      all 5 auxiliary Triton kernels + block GEMM accuracy and `n_spills == 0`,
      and shared-anchor `B=16/32` pointer-table SIMT GEMV vs cuBLAS comparison.
  - `g2_bucketed_cg`: Shared `graph_pool_handle()` Decode+Prefill VRAM gate,
      `pad_slot` 2,000-step zero dirty page-0 audit, `B=1,3,5,9` Eager parity,
      DualPage/CoW `cg_replay_frac >= 0.90`, 36L `B<=4` CG TPOT `<= 50 ms`,
      `S=256` Prefill CG vs Eager speedup, and `Tree-Agent-Divergent (n=100)`
      empirical CU calibration & auto-trim advisor.
  - `g3_controller` / `b3_controller`: `w5_mixed_2guard_t1` exact wave-by-wave
      8-policy orthogonal ablation (with `#13` guardrails #1 and #2), 5-point
      `A3b` (`alpha_sr in {0.25, 0.50, 1.00, 1.50, 2.50}`) at full same scale,
      1-min Track T1 (`b_w=2` BF16) 1-layer A3a paired kernel sweep, and 0-CU
      offline FP32 A3a `(64, 256)` recomputation.
  - `b0_parity_rerun`: Aligned Qwen3-4B `parity_audit` refresh for Fig. 9(c).
  - `b1_h2h`: Clean subprocess-isolated upstream `pLLM v0.6.0` + fair CG local
      head-to-head across `disjoint / pc=0 / pc=1 / pc=2` (`r3_pllm_head2head.py`).
  - `b2_slo_sweep`: 148 symmetric runs/GPU across `Tree-Agent-Divergent`,
      `Code-Agent-LongFork`, and `ShareGPT-Boundary` with true E2E `itl_ms`,
      Sarathi-Serve `chunk=256 / max_prefill_tokens_per_step=256`, graph reuse
      via `engine.reset_serving_state()`, and strict 40-field L1 + L2 logging.
  - `b4_nvml_and_rollback`: Isolated `measurement_mode="hw_counter"` CG NVML
      energy benchmark (`J/tok`, `nvml_overhead_ratio`) + online 5-state full
      rollback serving audit.
  - `a3a_offline`: Pure 0-CU offline recomputation of archived Round 5 A3a.

All primary L1 JSONL records are validated against the exact 40-field Option B
v2.1 schema (`validate_r6_l1_record`) and protected by the anti-INC-029 plot
homogeneity gate (`assert_homogeneous_plot_records`).
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import inspect
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, TypeVar

import torch
import torch.nn.functional as F

EXP_DIR = Path(__file__).resolve().parent
DUALPAGE_ROOT = EXP_DIR.parent
SRC_DIR = DUALPAGE_ROOT / "src"
for _p in (str(EXP_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common import (  # noqa: E402
    append_jsonl,
    append_jsonl_gz,
    clear_cuda_memory,
    collect_run_metadata,
    ensure_dir,
    get_git_commit,
    get_peak_vram_mb,
    load_completed_keys,
    write_json,
)
from r2_utils import (  # noqa: E402
    WallBudget,
    clone_config,
    dtype_from_str,
    extract_actual_path,
    extract_vram_breakdown,
    is_oom_error,
    load_shared_qwen3,
    parse_str_list,
    percentile,
    rel_err_stats,
    release_model_obj,
)
from r4_slo_goodput_and_telemetry import (  # noqa: E402
    MEASUREMENT_MODE_CLEAN_TIMING,
    MEASUREMENT_MODE_HW_COUNTER,
    MEASUREMENT_MODE_OVERHEAD_AUDIT,
    NVMLTimelineMonitor,
    VALID_MEASUREMENT_MODES as R4_VALID_MEASUREMENT_MODES,
    compute_joules_per_token,
    compute_nvml_overhead_ratio,
    integrate_nvml_energy_j,
)
from r5_ablations import (  # noqa: E402
    detect_gpu_tag,
    evaluate_non_cancelling_noise_sweep,
    extract_kernel_spills,
    recompute_r5_a3a_offline,
)

from dualpage import (  # noqa: E402
    ContinuousBatchingDriver,
    DualPageConfig,
    Qwen3DualPageEngine,
    RequestSpec,
    flash_dual_ttt,
    get_kernel_telemetry,
    recommended_split_t,
)
from dualpage.config import (  # noqa: E402
    NCU_CALIBRATED_HW_PARAMS,
    get_ncu_calibrated_hw_params,
)
from dualpage.kernels.flash_dual_ttt import (  # noqa: E402
    AUX_KERNEL_NAMES,
    flash_decode_indexed_suffix_reduce,
    flash_decode_multiprefix_indexed_gqa,
    flash_decode_multiprefix_split,
    flash_prefill_multiprefix_2pass,
    get_kernel_spills_summary,
    get_max_kernel_spills,
    paged_primal_bf16_ptr_readout,
    paged_primal_block_gemm_ptr,
    paged_primal_fp32_ptr_readout,
    scatter_prefill_suffix_kv,
)
from dualpage.serving_engine import (  # noqa: E402
    DEFAULT_SLO_TIERS,
    ITL_DEFINITION as SE_ITL_DEFINITION,
    R6_L1_REQUIRED_FIELDS as SE_R6_L1_REQUIRED_FIELDS,
    R6_L1_SCHEMA_VERSION as SE_R6_L1_SCHEMA_VERSION,
)

T = TypeVar("T")

# ---------------------------------------------------------------------------
# Constants & Exact 40-Field Option B v2.1 L1 Schema
# ---------------------------------------------------------------------------

SCHEMA_VERSION_R6 = "dualpage_r6_option_b_v2_1"
ITL_DEFINITION_V1 = "e2e_tok_to_tok_v1"
assert SCHEMA_VERSION_R6 == SE_R6_L1_SCHEMA_VERSION
assert ITL_DEFINITION_V1 == SE_ITL_DEFINITION

VALID_MEASUREMENT_MODES = frozenset(
    {
        MEASUREMENT_MODE_CLEAN_TIMING,
        MEASUREMENT_MODE_HW_COUNTER,
        MEASUREMENT_MODE_OVERHEAD_AUDIT,
    }
)
assert VALID_MEASUREMENT_MODES == R4_VALID_MEASUREMENT_MODES

DEFAULT_PROFILER_BACKEND_BY_MODE: Dict[str, str] = {
    MEASUREMENT_MODE_CLEAN_TIMING: "none_clean_timing",
    MEASUREMENT_MODE_HW_COUNTER: "nvml_polling_isolated",
    MEASUREMENT_MODE_OVERHEAD_AUDIT: "cpu_perf_counter_audit",
}
DEFAULT_BUCKET_TAXONOMY = "r6_option_b_v2_1_e2e_serving"
DEFAULT_BAR_HEIGHT_BASIS = "clean_wall_ms"

# Exact 40 required L1 JSONL fields (8 + 3 + 6 + 10 + 13 = 40; Option B v2.1 §5)
R6_L1_REQUIRED_FIELDS: Tuple[str, ...] = (
    # Identity & physical口径 (8)
    "schema_version",
    "git_commit",
    "smoke",
    "track",
    "internal_primal_bytes_per_elem",
    "primal_bytes_per_elem",
    "concurrency_scale",
    "measurement_mode",
    # Anti-INC-029 cross-mode homogeneity metadata (3)
    "profiler_backend",
    "bucket_taxonomy",
    "bar_height_basis",
    # Truncation & dual latency口径 (6)
    "resolved_max_suffix_cap",
    "resolved_max_gen_cap",
    "itl_definition",
    "itl_p50_ms",
    "itl_p95_ms",
    "decode_step_tpot_p95_ms",
    # Controller white-box telemetry (10)
    "promotions",
    "auto_promoted_prefixes",
    "guard_a_crossover_blocks",
    "guard_a_skirental_blocks",
    "guard_b_vram_blocks",
    "guard_b_pool_fasttracks",
    "max_live_vram_util_frac",
    "t_promo_linear_ab",
    "controller_total_us_per_step",
    "controller_decision_only_us_per_step",
    # CG / CoW / pLLM / NVML / rollback / spills (13)
    "cg_replay_frac",
    "cg_bucket_replays_by_size",
    "cg_eager_fallback_steps",
    "cg_graph_pool_vram_gib",
    "cg_bucket_capture_ms",
    "cow_write_commits",
    "cow_snapshot_bytes_peak",
    "pllm_ttt_state_bytes",
    "nvml_overhead_ratio",
    "rollback_count",
    "rollback_top1_match_rate",
    "rollback_max_logit_diff",
    "n_spills",
)
assert len(R6_L1_REQUIRED_FIELDS) == 40
assert R6_L1_REQUIRED_FIELDS == tuple(SE_R6_L1_REQUIRED_FIELDS)

FORBIDDEN_FAKE_QUOTA_KEYS = frozenset({"vram_budget_gib", "fake_vram_quota_gib"})
FORBIDDEN_PROFILER_BACKENDS = frozenset({"cuda_events_5bucket"})

VALID_STAGES: Tuple[str, ...] = (
    "g1_parity_04375",
    "g1_correctness",
    "g2_bucketed_cg",
    "g3_controller",
    "b0_parity_rerun",
    "b1_h2h",
    "b2_slo_sweep",
    "b3_controller",
    "b4_nvml_and_rollback",
    "a3a_offline",
)

GPU_DISPLAY_NAMES: Dict[str, str] = {
    "l4": "NVIDIA L4",
    "a100": "NVIDIA A100-SXM4-40GB",
    "g4": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
}

COLAB_CU_RATES_PER_HOUR: Dict[str, float] = {
    "l4": 2.73,
    "a100": 9.59,
    "g4": 12.35,
}

# ---------------------------------------------------------------------------
# Schema Validation & Anti-INC-029 Plot Homogeneity Gate
# ---------------------------------------------------------------------------


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _is_nonneg_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def validate_r6_l1_record(
    rec: Dict[str, Any],
    *,
    allow_smoke: bool = False,
    raise_on_error: bool = False,
) -> List[str]:
    """Strict 40-field Option B v2.1 L1 JSONL schema validator.

    Returns a list of violation strings (empty list means strictly valid).
    Set `raise_on_error=True` to fail closed with `ValueError`.
    """
    errors: List[str] = []
    if not isinstance(rec, dict):
        msg = f"Record must be a dict, got {type(rec).__name__}"
        if raise_on_error:
            raise ValueError(msg)
        return [msg]

    # 1) Exact presence of all 40 required keys
    for key in R6_L1_REQUIRED_FIELDS:
        if key not in rec:
            errors.append(f"missing_required_field:{key}")

    # 2) Zero fake-quota residual keys
    for fk in FORBIDDEN_FAKE_QUOTA_KEYS:
        if fk in rec and rec[fk] is not None:
            errors.append(f"forbidden_fake_quota_field:{fk}={rec[fk]!r}")

    if errors:
        if raise_on_error:
            raise ValueError("R6 L1 schema validation failed: " + "; ".join(errors))
        return errors

    # 3) Identity & physical口径
    if rec["schema_version"] != SCHEMA_VERSION_R6:
        errors.append(f"invalid_schema_version:{rec['schema_version']!r} (expected {SCHEMA_VERSION_R6!r})")
    if not isinstance(rec["git_commit"], str) or not rec["git_commit"].strip():
        errors.append(f"invalid_git_commit:{rec['git_commit']!r}")
    if not isinstance(rec["smoke"], bool):
        errors.append(f"smoke_must_be_bool:{rec['smoke']!r}")
    elif (not allow_smoke) and rec["smoke"] is not False:
        errors.append("main_experiment_smoke_must_be_false")

    track = rec["track"]
    if track not in ("T1", "T2"):
        errors.append(f"invalid_track:{track!r}")
    expected_int_b = 2 if track == "T1" else 4
    if not _is_nonneg_int(rec["internal_primal_bytes_per_elem"]) or rec["internal_primal_bytes_per_elem"] != expected_int_b:
        errors.append(
            f"internal_primal_bytes_per_elem_mismatch: got {rec['internal_primal_bytes_per_elem']!r} for track={track!r}"
        )
    if not _is_nonneg_int(rec["primal_bytes_per_elem"]) or rec["primal_bytes_per_elem"] not in (2, 4):
        errors.append(f"invalid_primal_bytes_per_elem:{rec['primal_bytes_per_elem']!r}")
    if not _is_nonneg_int(rec["concurrency_scale"]) or rec["concurrency_scale"] < 1:
        errors.append(f"invalid_concurrency_scale:{rec['concurrency_scale']!r}")

    mmode = rec["measurement_mode"]
    if mmode not in VALID_MEASUREMENT_MODES:
        errors.append(f"invalid_measurement_mode:{mmode!r}")

    # 4) Anti-INC-029 metadata
    for mk in ("profiler_backend", "bucket_taxonomy", "bar_height_basis"):
        val = rec[mk]
        if not isinstance(val, str) or not val.strip():
            errors.append(f"invalid_homogeneity_metadata:{mk}={val!r}")
    if rec["profiler_backend"] in FORBIDDEN_PROFILER_BACKENDS:
        errors.append(f"forbidden_profiler_backend:{rec['profiler_backend']!r}")

    # 5) Truncation & dual latency口径
    if not _is_nonneg_int(rec["resolved_max_suffix_cap"]) or rec["resolved_max_suffix_cap"] <= 0:
        errors.append(f"invalid_resolved_max_suffix_cap:{rec['resolved_max_suffix_cap']!r}")
    if not _is_nonneg_int(rec["resolved_max_gen_cap"]) or rec["resolved_max_gen_cap"] <= 0:
        errors.append(f"invalid_resolved_max_gen_cap:{rec['resolved_max_gen_cap']!r}")
    if rec["itl_definition"] != ITL_DEFINITION_V1:
        errors.append(f"invalid_itl_definition:{rec['itl_definition']!r} (expected {ITL_DEFINITION_V1!r})")

    status = str(rec.get("status", "collected")).lower()
    is_failed_cell = status in ("oom", "pool_exhausted", "not_collected")

    if not is_failed_cell:
        for lk in ("itl_p50_ms", "itl_p95_ms", "decode_step_tpot_p95_ms"):
            if not _is_finite_number(rec[lk]) or float(rec[lk]) < 0.0:
                errors.append(f"invalid_latency_metric:{lk}={rec[lk]!r}")

    # 6) Controller white-box telemetry
    for ck in (
        "promotions",
        "auto_promoted_prefixes",
        "guard_a_crossover_blocks",
        "guard_a_skirental_blocks",
        "guard_b_vram_blocks",
        "guard_b_pool_fasttracks",
        "cg_eager_fallback_steps",
        "cow_write_commits",
        "cow_snapshot_bytes_peak",
        "pllm_ttt_state_bytes",
        "rollback_count",
        "n_spills",
    ):
        if not _is_nonneg_int(rec[ck]):
            errors.append(f"invalid_nonneg_int:{ck}={rec[ck]!r}")

    if not _is_finite_number(rec["max_live_vram_util_frac"]) or not (0.0 <= float(rec["max_live_vram_util_frac"]) <= 1.5):
        errors.append(f"invalid_max_live_vram_util_frac:{rec['max_live_vram_util_frac']!r}")

    ab = rec["t_promo_linear_ab"]
    if not (isinstance(ab, (list, tuple)) and len(ab) == 2 and all(_is_finite_number(x) for x in ab)):
        errors.append(f"invalid_t_promo_linear_ab:{ab!r}")

    for uk in ("controller_total_us_per_step", "controller_decision_only_us_per_step"):
        if not _is_finite_number(rec[uk]) or float(rec[uk]) < 0.0:
            errors.append(f"invalid_controller_us:{uk}={rec[uk]!r}")

    # 7) CG / CoW / NVML / Rollback fields
    if not _is_finite_number(rec["cg_replay_frac"]) or not (0.0 <= float(rec["cg_replay_frac"]) <= 1.0):
        errors.append(f"invalid_cg_replay_frac:{rec['cg_replay_frac']!r}")
    if not isinstance(rec["cg_bucket_replays_by_size"], dict):
        errors.append(f"invalid_cg_bucket_replays_by_size:{type(rec['cg_bucket_replays_by_size']).__name__}")
    for fk in ("cg_graph_pool_vram_gib", "cg_bucket_capture_ms"):
        if not _is_finite_number(rec[fk]) or float(rec[fk]) < 0.0:
            errors.append(f"invalid_cg_float:{fk}={rec[fk]!r}")

    nvml_ov = rec["nvml_overhead_ratio"]
    if nvml_ov is not None and (not _is_finite_number(nvml_ov) or float(nvml_ov) < 0.0):
        errors.append(f"invalid_nvml_overhead_ratio:{nvml_ov!r}")

    rb_cnt = rec["rollback_count"]
    rb_top1 = rec["rollback_top1_match_rate"]
    rb_diff = rec["rollback_max_logit_diff"]
    if rb_top1 is not None and (not _is_finite_number(rb_top1) or not (0.0 <= float(rb_top1) <= 1.0)):
        errors.append(f"invalid_rollback_top1_match_rate:{rb_top1!r}")
    if rb_diff is not None and (not _is_finite_number(rb_diff) or float(rb_diff) < 0.0):
        errors.append(f"invalid_rollback_max_logit_diff:{rb_diff!r}")
    if isinstance(rb_cnt, int) and rb_cnt > 0 and (rb_top1 is None or rb_diff is None):
        errors.append("rollback_metrics_required_when_rollback_count_gt_0")

    if raise_on_error and errors:
        raise ValueError("R6 L1 schema validation failed: " + "; ".join(errors))
    return errors


def assert_homogeneous_plot_records(
    records: Sequence[Dict[str, Any]],
    *,
    allow_smoke: bool = False,
    expected_measurement_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Fail-closed anti-INC-029 plotting homogeneity gate.

    Verifies that every record in `records` has:
      - `smoke == False` (unless `allow_smoke=True`),
      - valid non-empty `measurement_mode`, `profiler_backend`, `bucket_taxonomy`,
        `bar_height_basis`, and `itl_definition`,
      - zero legacy `cuda_events_5bucket` rows, and
      - 100% homogeneous (single unique value across all rows) provenance for all
        five fields.

    Raises `ValueError` on empty input or any violation.
    """
    if not records:
        raise ValueError("INC-029 plot gate failed: cannot plot empty records sequence.")

    homogeneity_fields = (
        "measurement_mode",
        "profiler_backend",
        "bucket_taxonomy",
        "bar_height_basis",
        "itl_definition",
    )
    seen: Dict[str, Set[str]] = {k: set() for k in homogeneity_fields}

    for idx, rec in enumerate(records):
        tag = str(rec.get("record_key") or f"row[{idx}]")
        if not isinstance(rec, dict):
            raise ValueError(f"INC-029 plot gate failed on {tag}: record is not a dict.")

        smoke_val = rec.get("smoke")
        if not isinstance(smoke_val, bool):
            raise ValueError(f"INC-029 plot gate failed on {tag}: missing/non-bool smoke={smoke_val!r}")
        if (not allow_smoke) and smoke_val is not False:
            raise ValueError(f"INC-029 plot gate failed on {tag}: smoke=True record forbidden in main plots.")

        for fk in FORBIDDEN_FAKE_QUOTA_KEYS:
            if fk in rec and rec[fk] is not None:
                raise ValueError(f"INC-029 plot gate failed on {tag}: forbidden fake quota {fk}={rec[fk]!r}")

        for hf in homogeneity_fields:
            val = rec.get(hf)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"INC-029 plot gate failed on {tag}: missing or empty {hf!r}")
            if hf == "measurement_mode" and val not in VALID_MEASUREMENT_MODES:
                raise ValueError(f"INC-029 plot gate failed on {tag}: invalid measurement_mode={val!r}")
            if hf == "profiler_backend" and val in FORBIDDEN_PROFILER_BACKENDS:
                raise ValueError(
                    f"INC-029 plot gate failed on {tag}: forbidden legacy profiler_backend={val!r}"
                )
            seen[hf].add(val)

    for hf, vals in seen.items():
        if len(vals) != 1:
            raise ValueError(
                f"INC-029 plot gate failed: heterogeneous {hf!r} values mixed in same plot: {sorted(vals)}"
            )

    resolved = {hf: next(iter(vals)) for hf, vals in seen.items()}
    if expected_measurement_mode is not None and resolved["measurement_mode"] != expected_measurement_mode:
        raise ValueError(
            f"INC-029 plot gate failed: expected measurement_mode={expected_measurement_mode!r}, "
            f"got {resolved['measurement_mode']!r}"
        )
    resolved["smoke"] = bool(records[0]["smoke"])
    resolved["n_records"] = len(records)
    return resolved


# ---------------------------------------------------------------------------
# Batch Slicing, Telemetry & Circuit-Breaker Utilities
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _release_cuda_and_gc() -> None:
    """Force Python GC and CUDA cache release between phases/engines to prevent zombie VRAM."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    clear_cuda_memory()


def parse_batch_slice(raw: Optional[str], total: int) -> Tuple[int, int]:
    """Parse `--batch-slice <start>:<end>` into clamped `(start, end)` indices."""
    n = max(0, int(total))
    if not raw or not str(raw).strip():
        return 0, n
    text = str(raw).strip()
    if ":" not in text:
        raise ValueError(f"Invalid --batch-slice {raw!r}; expected '<start>:<end>' (e.g. '0:12' or '12:').")
    s_part, e_part = text.split(":", 1)
    start = int(s_part) if s_part.strip() else 0
    end = int(e_part) if e_part.strip() else n
    if start < 0:
        start = max(0, n + start)
    if end < 0:
        end = max(0, n + end)
    start = min(start, n)
    end = min(max(end, start), n)
    return start, end


def slice_jobs(jobs: Sequence[T], batch_slice: Optional[str]) -> Tuple[List[T], Tuple[int, int]]:
    s, e = parse_batch_slice(batch_slice, len(jobs))
    return list(jobs[s:e]), (s, e)


def query_gpu_clock_and_vram_telemetry() -> Dict[str, Any]:
    """Query live GPU SM/memory clocks and VRAM usage (best-effort NVML + torch)."""
    info: Dict[str, Any] = {
        "cuda_available": bool(torch.cuda.is_available()),
        "device_name": None,
        "torch_allocated_gib": 0.0,
        "torch_reserved_gib": 0.0,
        "torch_peak_allocated_gib": 0.0,
        "nvml_used_gib": None,
        "nvml_total_gib": None,
        "sm_clock_mhz": None,
        "mem_clock_mhz": None,
        "power_w": None,
        "temp_c": None,
    }
    if not torch.cuda.is_available():
        return info
    if torch.cuda.is_initialized():
        info["device_name"] = torch.cuda.get_device_name(0)
        info["torch_allocated_gib"] = round(float(torch.cuda.memory_allocated(0)) / (1024.0 ** 3), 4)
        info["torch_reserved_gib"] = round(float(torch.cuda.memory_reserved(0)) / (1024.0 ** 3), 4)
        info["torch_peak_allocated_gib"] = round(float(torch.cuda.max_memory_allocated(0)) / (1024.0 ** 3), 4)
    try:
        import pynvml as _pynvml

        _pynvml.nvmlInit()
        try:
            h = _pynvml.nvmlDeviceGetHandleByIndex(0)
            name = _pynvml.nvmlDeviceGetName(h)
            info["device_name"] = name.decode("utf-8") if isinstance(name, bytes) else str(name)
            mem = _pynvml.nvmlDeviceGetMemoryInfo(h)
            info["nvml_used_gib"] = round(float(mem.used) / (1024.0 ** 3), 4)
            info["nvml_total_gib"] = round(float(mem.total) / (1024.0 ** 3), 4)
            info["sm_clock_mhz"] = int(_pynvml.nvmlDeviceGetClockInfo(h, _pynvml.NVML_CLOCK_SM))
            info["mem_clock_mhz"] = int(_pynvml.nvmlDeviceGetClockInfo(h, _pynvml.NVML_CLOCK_MEM))
            info["power_w"] = round(float(_pynvml.nvmlDeviceGetPowerUsage(h)) / 1000.0, 2)
            info["temp_c"] = int(_pynvml.nvmlDeviceGetTemperature(h, _pynvml.NVML_TEMPERATURE_GPU))
        finally:
            _pynvml.nvmlShutdown()
    except Exception:
        pass
    return info


class DualPageCircuitBreaker:
    """Halts run after >3 consecutive unexpected DualPage OOM/runtime failures.

    Explicitly exempts expected OOM baselines (e.g. `cow_pllm_fp32` on A100
    `Code-Agent-LongFork`) and expected fixed-pool `PoolExhausted` rows.
    """

    def __init__(self, max_consecutive: int = 3) -> None:
        self.max_consecutive = int(max_consecutive)
        self.consecutive_failures = 0
        self.total_unexpected_failures = 0
        self.tripped = False
        self.last_error: Optional[str] = None

    def record_success(self) -> None:
        self.consecutive_failures = 0

    def record_failure(self, err: str, *, expected_exempt: bool = False) -> None:
        if expected_exempt:
            return
        self.consecutive_failures += 1
        self.total_unexpected_failures += 1
        self.last_error = str(err)[:400]
        if self.consecutive_failures > self.max_consecutive:
            self.tripped = True

    def check(self) -> None:
        if self.tripped:
            raise RuntimeError(
                f"CircuitBreaker tripped: {self.consecutive_failures} consecutive unexpected DualPage "
                f"failures (> {self.max_consecutive}); last_error={self.last_error}"
            )


def _is_pool_exhausted_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return (
        "pool exhausted" in msg
        or "no free pages" in msg
        or "page pool" in msg
        or "out of pages" in msg
        or "poolexhausted" in msg
        or "anchor pool" in msg
    )


def print_batch_summary(
    stage: str,
    records: Sequence[Dict[str, Any]],
    *,
    allow_smoke: bool = False,
) -> Dict[str, Any]:
    """Validate all L1 records in `records` and print a compact end-of-batch audit."""
    n_valid = 0
    n_invalid = 0
    sample_errors: List[str] = []
    max_spills = 0
    for idx, rec in enumerate(records):
        if "schema_version" not in rec or rec.get("schema_version") != SCHEMA_VERSION_R6:
            continue
        errs = validate_r6_l1_record(rec, allow_smoke=allow_smoke)
        if errs:
            n_invalid += 1
            if len(sample_errors) < 5:
                sample_errors.append(f"{rec.get('record_key', idx)}: {errs[:4]}")
        else:
            n_valid += 1
        sp = rec.get("n_spills")
        if isinstance(sp, int) and not isinstance(sp, bool):
            max_spills = max(max_spills, sp)

    gpu_tel = query_gpu_clock_and_vram_telemetry()
    summary = {
        "stage": stage,
        "l1_validated": n_valid,
        "l1_invalid": n_invalid,
        "sample_errors": sample_errors,
        "max_n_spills": max_spills,
        "gpu_telemetry": gpu_tel,
    }
    print(
        f"[R6:{stage}] L1_40field_QC valid={n_valid} invalid={n_invalid} "
        f"max_n_spills={max_spills} gpu={gpu_tel.get('device_name')} "
        f"sm_clk={gpu_tel.get('sm_clock_mhz')}MHz "
        f"vram_alloc={gpu_tel.get('torch_allocated_gib')}GiB "
        f"nvml_used={gpu_tel.get('nvml_used_gib')}GiB",
        flush=True,
    )
    if sample_errors:
        print(f"[R6:{stage}] Schema errors: {sample_errors}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# Hardcoded Option B v2.1 Workloads & Policies (§2.2, §2.3, §4.2, #13)
# ---------------------------------------------------------------------------

W5_POLICY_SPECS: Dict[str, Dict[str, Any]] = {
    "dp_ca_skirental": {
        "backend": "dualpage",
        "promotion_policy": "cost_aware",
        "cost_aware_mode": "skirental",
        "fixed_merge_k": 2,
        "auto_promote_shared_prefix": True,
        "enable_crossover_guard": True,
        "enable_vram_guard": True,
        "enable_pool_fasttrack_guard": True,
        "enable_amortization_guard": True,
        "use_live_vram_util": True,
        "use_calibrated_amortization": True,
        "include_oracle_hint": False,
        "expect_fixed_pool_exhaust": False,
    },
    "dp_ca_oracle": {
        "backend": "dualpage",
        "promotion_policy": "cost_aware",
        "cost_aware_mode": "oracle",
        "fixed_merge_k": 2,
        "auto_promote_shared_prefix": True,
        "enable_crossover_guard": True,
        "enable_vram_guard": True,
        "enable_pool_fasttrack_guard": True,
        "enable_amortization_guard": True,
        "use_live_vram_util": True,
        "use_calibrated_amortization": True,
        "include_oracle_hint": True,
        "expect_fixed_pool_exhaust": False,
    },
    "dp_ca_wo_b1": {
        "backend": "dualpage",
        "promotion_policy": "cost_aware",
        "cost_aware_mode": "skirental",
        "fixed_merge_k": 2,
        "auto_promote_shared_prefix": True,
        "enable_crossover_guard": True,
        "enable_vram_guard": False,
        "enable_pool_fasttrack_guard": True,
        "enable_amortization_guard": True,
        "use_live_vram_util": True,
        "use_calibrated_amortization": True,
        "include_oracle_hint": False,
        "expect_fixed_pool_exhaust": False,
    },
    "dp_ca_wo_b2": {
        "backend": "dualpage",
        "promotion_policy": "cost_aware",
        "cost_aware_mode": "skirental",
        "fixed_merge_k": 2,
        "auto_promote_shared_prefix": True,
        "enable_crossover_guard": True,
        "enable_vram_guard": True,
        "enable_pool_fasttrack_guard": False,
        "enable_amortization_guard": True,
        "use_live_vram_util": True,
        "use_calibrated_amortization": True,
        "include_oracle_hint": False,
        "expect_fixed_pool_exhaust": True,
    },
    "dualpage_autopromo": {
        "backend": "dualpage",
        "promotion_policy": "always_dual",
        "cost_aware_mode": "skirental",
        "fixed_merge_k": 2,
        "auto_promote_shared_prefix": True,
        "enable_crossover_guard": True,
        "enable_vram_guard": False,
        "enable_pool_fasttrack_guard": False,
        "enable_amortization_guard": False,
        "use_live_vram_util": True,
        "use_calibrated_amortization": False,
        "include_oracle_hint": False,
        "expect_fixed_pool_exhaust": True,
    },
    "dualpage_always_dual": {
        "backend": "dualpage",
        "promotion_policy": "always_dual",
        "cost_aware_mode": "skirental",
        "fixed_merge_k": 2,
        "auto_promote_shared_prefix": False,
        "enable_crossover_guard": True,
        "enable_vram_guard": False,
        "enable_pool_fasttrack_guard": False,
        "enable_amortization_guard": False,
        "use_live_vram_util": True,
        "use_calibrated_amortization": False,
        "include_oracle_hint": False,
        "expect_fixed_pool_exhaust": True,
    },
    "fixed_k2": {
        "backend": "dualpage",
        "promotion_policy": "fixed_k",
        "cost_aware_mode": "skirental",
        "fixed_merge_k": 2,
        "auto_promote_shared_prefix": True,
        "enable_crossover_guard": False,
        "enable_vram_guard": False,
        "enable_pool_fasttrack_guard": False,
        "enable_amortization_guard": False,
        "use_live_vram_util": True,
        "use_calibrated_amortization": False,
        "include_oracle_hint": False,
        "expect_fixed_pool_exhaust": False,
    },
    "cow_pllm_fp32": {
        "backend": "cow_pllm_fp32",
        "promotion_policy": "always_primal",
        "cost_aware_mode": "skirental",
        "fixed_merge_k": 1,
        "auto_promote_shared_prefix": False,
        "enable_crossover_guard": False,
        "enable_vram_guard": False,
        "enable_pool_fasttrack_guard": False,
        "enable_amortization_guard": False,
        "use_live_vram_util": True,
        "use_calibrated_amortization": False,
        "include_oracle_hint": False,
        "expect_fixed_pool_exhaust": False,
    },
}

W5_POLICY_ORDER: Tuple[str, ...] = (
    "dp_ca_skirental",
    "dp_ca_oracle",
    "dp_ca_wo_b1",
    "dp_ca_wo_b2",
    "dualpage_autopromo",
    "dualpage_always_dual",
    "fixed_k2",
    "cow_pllm_fp32",
)

# Exact #13 Guardrail #1 & #2 MinFeas pool table (chunks @ C=1024, P_phys=128 -> x8 subpages):
#   - L4: ONLY AutoPromo MinFeas (27ch = 18.89 GiB, +1.45 GiB net headroom). NO wo_b2 MinFeas on L4!
#   - A100: AutoPromo MinFeas = 64ch (lookahead=2 margin), wo_b2 MinFeas = 55ch (staging margin), AlwaysDual = 92ch.
#   - Blackwell (g4): AutoPromo MinFeas = 179ch (lookahead=2 margin), wo_b2 MinFeas = 136ch (staging margin).
#     (AlwaysDual MinFeas = 303ch -> 100.88 GiB OOM on 95 GiB card, explicitly omitted.)
W5_MINFEAS_POOLS_CHUNKS: Dict[str, Dict[str, int]] = {
    "l4": {
        "dualpage_autopromo": 27,
    },
    "a100": {
        "dualpage_autopromo": 64,
        "dp_ca_wo_b2": 55,
        "dualpage_always_dual": 92,
    },
    "g4": {
        "dualpage_autopromo": 179,
        "dp_ca_wo_b2": 136,
    },
}

W5_A3B_ALPHA_GRID: Tuple[float, ...] = (0.25, 0.50, 1.00, 1.50, 2.50)

W5_GPU_PARAMS: Dict[str, Dict[str, Any]] = {
    "l4": {
        "gpu_name": GPU_DISPLAY_NAMES["l4"],
        "n_reqs": 31,
        "max_conc": 5,
        "prefix_len": 1024,
        "max_suffix_len": 5536,
        "fixed_pool_chunks": 12,
        "n_prefixes": 5,
        "chunk_size": 1024,
        "physical_page_size": 128,
        "cg_buckets": (1, 2, 4, 8),
    },
    "a100": {
        "gpu_name": GPU_DISPLAY_NAMES["a100"],
        "n_reqs": 54,
        "max_conc": 10,
        "prefix_len": 4096,
        "max_suffix_len": 6464,
        "fixed_pool_chunks": 30,
        "n_prefixes": 9,
        "chunk_size": 1024,
        "physical_page_size": 128,
        "cg_buckets": (1, 2, 4, 8, 16),
    },
    "g4": {
        "gpu_name": GPU_DISPLAY_NAMES["g4"],
        "n_reqs": 136,
        "max_conc": 28,
        "prefix_len": 8192,
        "max_suffix_len": 6464,
        "fixed_pool_chunks": 72,
        "n_prefixes": 20,
        "chunk_size": 1024,
        "physical_page_size": 128,
        "cg_buckets": (1, 2, 4, 8, 16, 32),
    },
}


def build_w5_mixed_2guard_t1_specs(
    gpu_tag: str,
    *,
    seed: int = 42,
    synthetic: bool = False,
    include_oracle_hint: bool = False,
) -> Tuple[List[RequestSpec], Dict[Tuple[Any, ...], List[int]], Dict[str, Any]]:
    """Build exact Option B v2.1 §2.2 wave-by-wave `w5_mixed_2guard_t1` specs.

    Every group size divides `B_a`, `v_max_ba == 1` (zero overlap across V waves),
    `fanout(p_V*) == 2`, and `default_prefix_ids=None` lazy mounting is expected
    by callers so Wave 1 stays `< 80%` VRAM and Waves W6/W4b/W5 cross `>= 80%`.
    """
    tag = str(gpu_tag).lower()
    if tag not in W5_GPU_PARAMS:
        raise ValueError(f"Unsupported gpu_tag {gpu_tag!r}; expected one of {tuple(W5_GPU_PARAMS)}")

    rng = random.Random(int(seed) * 1009 + 701)
    gp = dict(W5_GPU_PARAMS[tag])

    if synthetic:
        c = 16
        p_phys = 2
        prefix_len = 32
        max_conc = 5
        fixed_pool_chunks = 12
        # Compact synthetic equivalent preserving all 6 request classes (M1/M2/M3/S/L/V) & wave ordering
        prefix_names = ("p_1", "p_2", "p_3", "p_4", "p_V1")
        # Each tuple: (req_class, prefix_name, k_chunks, gen_tokens, arrival_step)
        wave_entries: List[Tuple[str, str, int, int, int]] = [
            *[("M1", "p_1", 2, 6, 0) for _ in range(4)],
            *[("M2", "p_2", 2, 10, 8) for _ in range(4)],
            *[("M3", "p_3", 3, 8, 20) for _ in range(2)],
            ("L", "p_4", 4, 16, 22),
            ("L", "p_4", 4, 16, 24),
            *[("S", "p_1", 1, 6, 44) for _ in range(4)],
            ("L", "p_2", 4, 18, 52),
            ("L", "p_3", 4, 18, 54),
            ("V", "p_V1", 1, 16, 56),
            ("L", "p_4", 4, 18, 76),
            ("V", "p_V1", 1, 16, 80),
        ]
        suf_tail = 4
        max_suffix_len = 4 * c + suf_tail + 20 + 16
    elif tag == "l4":
        c = 1024
        p_phys = 128
        prefix_len = 1024
        max_conc = 5
        fixed_pool_chunks = 12
        max_suffix_len = 5536
        suf_tail = 16
        prefix_names = ("p_1", "p_2", "p_3", "p_4", "p_V1")
        wave_entries = [
            # W1 (t=0): 4x M1 (p_1, 2c, g=46)
            *[("M1", "p_1", 2, 46, 0) for _ in range(4)],
            # W2 (t=50): 4x M2 (p_2, 2c, g=92)
            *[("M2", "p_2", 2, 92, 50) for _ in range(4)],
            # W3 (t=146..150): 2x M3 (p_3, 3c, g=76) @146 + 2x L (p_4, 5c, g=196) @148, @150
            *[("M3", "p_3", 3, 76, 146) for _ in range(2)],
            ("L", "p_4", 5, 196, 148),
            ("L", "p_4", 5, 196, 150),
            # W4 (t=350..358, step=2): 5x L (p_1, p_1, p_2, p_2, p_3; 5c, g=196)
            ("L", "p_1", 5, 196, 350),
            ("L", "p_1", 5, 196, 352),
            ("L", "p_2", 5, 196, 354),
            ("L", "p_2", 5, 196, 356),
            ("L", "p_3", 5, 196, 358),
            # W5 (t=560): 4x S (p_1, 1c, g=48)
            *[("S", "p_1", 1, 48, 560) for _ in range(4)],
            # W6 (t=612..650): 4x L (p_2, p_2, p_3, p_4; 5c, g=230) @612..618 + 1x V (p_V1, 1c, g=184) @650
            ("L", "p_2", 5, 230, 612),
            ("L", "p_2", 5, 230, 614),
            ("L", "p_3", 5, 230, 616),
            ("L", "p_4", 5, 230, 618),
            ("V", "p_V1", 1, 184, 650),
            # W7 (t=850..886): 4x L (p_1..p_4; 5c, g=230) @850..856 + 1x V (p_V1, 1c, g=184) @886
            ("L", "p_1", 5, 230, 850),
            ("L", "p_2", 5, 230, 852),
            ("L", "p_3", 5, 230, 854),
            ("L", "p_4", 5, 230, 856),
            ("V", "p_V1", 1, 184, 886),
        ]
        assert len(wave_entries) == 31
    elif tag == "a100":
        c = 1024
        p_phys = 128
        prefix_len = 4096
        max_conc = 10
        fixed_pool_chunks = 30
        max_suffix_len = 6464
        suf_tail = 16
        prefix_names = ("p_1", "p_2", "p_3", "p_4", "p_5", "p_6", "p_7", "p_V1", "p_V2")
        wave_entries = [
            # W1 (t=0..4): 4x M1 (p_1, 2c, 46) @0 + 4x M2 (p_2, 2c, 92) @0 + 2x L (p_3, 6c, 180) @2, @4
            *[("M1", "p_1", 2, 46, 0) for _ in range(4)],
            *[("M2", "p_2", 2, 92, 0) for _ in range(4)],
            ("L", "p_3", 6, 180, 2),
            ("L", "p_3", 6, 180, 4),
            # W2 (t=96..102): 4x M3 (p_4, 3c, 96) @96 + 4x S (p_5, 1c, 48) @96 + 2x L (p_6, 6c, 180) @100, @102
            *[("M3", "p_4", 3, 96, 96) for _ in range(4)],
            *[("S", "p_5", 1, 48, 96) for _ in range(4)],
            ("L", "p_6", 6, 180, 100),
            ("L", "p_6", 6, 180, 102),
            # W3 (t=290..302, step=3): 5x (2 L) on p_1, p_2, p_3, p_4, p_7 (6c, 180)
            *[
                ("L", pk, 6, 180, 290 + 3 * idx)
                for idx, pk in enumerate(("p_1", "p_2", "p_3", "p_4", "p_7"))
                for _ in range(2)
            ],
            # W4a (t=490): 4x S (p_6, 1c, 48)
            *[("S", "p_6", 1, 48, 490) for _ in range(4)],
            # W4b (t=545..585): 4x (2 L) on p_1..p_4 @545..554 + 2x V (p_V1, p_V2, 1c, 184) @585
            *[
                ("L", pk, 6, 250, 545 + 3 * idx)
                for idx, pk in enumerate(("p_1", "p_2", "p_3", "p_4"))
                for _ in range(2)
            ],
            ("V", "p_V1", 1, 184, 585),
            ("V", "p_V2", 1, 184, 585),
            # W5 (t=810..850): 4x (2 L) on p_5, p_6, p_7, p_1 @810..819 + 2x V (p_V1, p_V2, 1c, 184) @850
            *[
                ("L", pk, 6, 250, 810 + 3 * idx)
                for idx, pk in enumerate(("p_5", "p_6", "p_7", "p_1"))
                for _ in range(2)
            ],
            ("V", "p_V1", 1, 184, 850),
            ("V", "p_V2", 1, 184, 850),
        ]
        assert len(wave_entries) == 54
    else:  # g4 (RTX PRO 6000 Blackwell Scheme 2: authentic physical VRAM, N=136)
        c = 1024
        p_phys = 128
        prefix_len = 8192
        max_conc = 28
        fixed_pool_chunks = 72
        max_suffix_len = 6464
        suf_tail = 16
        prefix_names = (
            "p_M1a", "p_M1b",
            "p_M2a", "p_M2b",
            "p_M3a", "p_M3b",
            "p_S1", "p_S2",
            "p_L1", "p_L2", "p_L3", "p_L4", "p_L5", "p_L6", "p_L7", "p_L8",
            "p_V1", "p_V2", "p_V3", "p_V4",
        )
        assert len(prefix_names) == 20
        wave_entries = [
            # W1 (t=0..8): 2x4 M1 @0, 2x4 M2 @0, 6x2 L (p_L1..L6) @2,2,5,5,8,8
            *[("M1", pk, 2, 46, 0) for pk in ("p_M1a", "p_M1b") for _ in range(4)],
            *[("M2", pk, 2, 92, 0) for pk in ("p_M2a", "p_M2b") for _ in range(4)],
            *[
                ("L", pk, 6, 180, step_t)
                for pk, step_t in (
                    ("p_L1", 2),
                    ("p_L2", 2),
                    ("p_L3", 5),
                    ("p_L4", 5),
                    ("p_L5", 8),
                    ("p_L6", 8),
                )
                for _ in range(2)
            ],
            # W2 (t=96..104): 2x4 M3 @96, 2x4 S @96, 4x2 L (p_L7,L8,L1,L2) @100,100,104,104
            *[("M3", pk, 3, 96, 96) for pk in ("p_M3a", "p_M3b") for _ in range(4)],
            *[("S", pk, 1, 48, 96) for pk in ("p_S1", "p_S2") for _ in range(4)],
            *[
                ("L", pk, 6, 180, step_t)
                for pk, step_t in (
                    ("p_L7", 100),
                    ("p_L8", 100),
                    ("p_L1", 104),
                    ("p_L2", 104),
                )
                for _ in range(2)
            ],
            # W3 (t=290..308, step=3): 7x4 L (p_L3..p_L8, p_L1)
            *[
                ("L", pk, 6, 180, 290 + 3 * idx)
                for idx, pk in enumerate(("p_L3", "p_L4", "p_L5", "p_L6", "p_L7", "p_L8", "p_L1"))
                for _ in range(4)
            ],
            # W4a (t=495): 2x4 S (p_S1, p_S2)
            *[("S", pk, 1, 48, 495) for pk in ("p_S1", "p_S2") for _ in range(4)],
            # W4b (t=550..590): 5x4 L (p_L2..p_L6) @550..562 + 4x1 V (p_V1..V4) @590
            *[
                ("L", pk, 6, 250, 550 + 3 * idx)
                for idx, pk in enumerate(("p_L2", "p_L3", "p_L4", "p_L5", "p_L6"))
                for _ in range(4)
            ],
            *[("V", pk, 1, 184, 590) for pk in ("p_V1", "p_V2", "p_V3", "p_V4")],
            # W5 (t=820..860): 5x4 L (p_L7,L8,L1,L2,L3) @820..832 + 4x1 V (p_V1..V4) @860
            *[
                ("L", pk, 6, 250, 820 + 3 * idx)
                for idx, pk in enumerate(("p_L7", "p_L8", "p_L1", "p_L2", "p_L3"))
                for _ in range(4)
            ],
            *[("V", pk, 1, 184, 860) for pk in ("p_V1", "p_V2", "p_V3", "p_V4")],
        ]
        assert len(wave_entries) == 136

    common_prefixes: Dict[Tuple[Any, ...], List[int]] = {}
    for p_idx, pname in enumerate(prefix_names):
        pkey = ("w5_t1", tag, pname)
        # Distinct leading tokens guarantee zero accidental prefix collision, strictly < 512 vocab
        common_prefixes[pkey] = [50 + (p_idx * 7 + j) % 250 for j in range(prefix_len)]

    specs: List[RequestSpec] = []
    class_counts: Dict[str, int] = {}
    max_suf_obs = 0
    max_gen_obs = 0
    for rid, (rcls, pname, k_ch, gen_toks, arr_step) in enumerate(wave_entries):
        pkey = ("w5_t1", tag, pname)
        p_ids = common_prefixes[pkey]
        suf_len = k_ch * c + suf_tail
        priv_suffix = [200 + ((rid + 1) * 19 + j * 3 + rng.randint(0, 7)) % 250 for j in range(suf_len)]
        max_suf_obs = max(max_suf_obs, suf_len)
        max_gen_obs = max(max_gen_obs, gen_toks)
        class_counts[rcls] = class_counts.get(rcls, 0) + 1
        specs.append(
            RequestSpec(
                req_id=rid,
                prefix_key=pkey,
                prompt_ids=p_ids + priv_suffix,
                max_new_tokens=int(gen_toks),
                arrival_step=int(arr_step),
                # Strict anti-Oracle isolation: None unless explicitly building dp_ca_oracle!
                expected_remaining_steps=int(gen_toks) if include_oracle_hint else None,
            )
        )

    subpages_per_chunk = max(1, c // p_phys)
    meta = {
        "workload": "w5_mixed_2guard_t1",
        "gpu_tag": tag,
        "gpu_name": gp["gpu_name"],
        "synthetic": bool(synthetic),
        "num_requests": len(specs),
        "max_conc": int(max_conc),
        "prefix_len": int(prefix_len),
        "chunk_size": int(c),
        "physical_page_size": int(p_phys),
        "subpages_per_chunk": int(subpages_per_chunk),
        "fixed_pool_chunks": int(fixed_pool_chunks),
        "fixed_pool_subpages": int(fixed_pool_chunks * subpages_per_chunk),
        "n_prefixes": len(common_prefixes),
        "max_suffix_len": int(max_suffix_len),
        "resolved_max_suffix_cap": int(max_suffix_len),
        "resolved_max_gen_cap": int(max_gen_obs),
        "max_suffix_prompt_observed": int(max_suf_obs),
        "class_counts": class_counts,
        "cg_buckets": tuple(gp["cg_buckets"]),
        "include_oracle_hint": bool(include_oracle_hint),
    }
    return specs, common_prefixes, meta


# ---------------------------------------------------------------------------
# B-2 Hardcoded Workload Specs (148 Symmetric Runs/GPU, #11 §4.2)
# ---------------------------------------------------------------------------

B2_BASELINES: Tuple[str, ...] = (
    "dp_ca_skirental",
    "dualpage_autopromo",
    "cow_pllm_fp32",
    "cow_rw_ttt_bf16",
)

B2_BASELINE_SPECS: Dict[str, Dict[str, Any]] = {
    "dp_ca_skirental": {
        "backend": "dualpage",
        "promotion_policy": "cost_aware",
        "cost_aware_mode": "skirental",
        "auto_promote_shared_prefix": True,
        "enable_vram_guard": True,
        "enable_pool_fasttrack_guard": True,
        "use_live_vram_util": True,
        "use_calibrated_amortization": True,
        "pool_key": "dp_pool_chunks",
    },
    "dualpage_autopromo": {
        "backend": "dualpage",
        "promotion_policy": "always_dual",
        "cost_aware_mode": "skirental",
        "auto_promote_shared_prefix": True,
        "enable_vram_guard": False,
        "enable_pool_fasttrack_guard": False,
        "use_live_vram_util": True,
        "use_calibrated_amortization": False,
        "pool_key": "auto_pool_chunks",
    },
    "cow_pllm_fp32": {
        "backend": "cow_pllm_fp32",
        "promotion_policy": "always_primal",
        "cost_aware_mode": "skirental",
        "auto_promote_shared_prefix": False,
        "enable_vram_guard": False,
        "enable_pool_fasttrack_guard": False,
        "use_live_vram_util": True,
        "use_calibrated_amortization": False,
        "pool_key": "dp_pool_chunks",
    },
    "cow_rw_ttt_bf16": {
        "backend": "cow_rw_ttt_bf16",
        "promotion_policy": "always_primal",
        "cost_aware_mode": "skirental",
        "auto_promote_shared_prefix": False,
        "enable_vram_guard": False,
        "enable_pool_fasttrack_guard": False,
        "use_live_vram_util": True,
        "use_calibrated_amortization": False,
        "pool_key": "dp_pool_chunks",
    },
}

B2_WORKLOAD_CONFIGS: Dict[str, Dict[str, Dict[str, Any]]] = {
    "Tree-Agent-Divergent": {
        "a100": {
            "prefix_len": 4096,
            "n_prefixes": 6,
            "max_conc": 20,
            "max_suffix_len": 2336,
            "dp_pool_chunks": 34,
            "auto_pool_chunks": 38,
            "qps_list": (0.5, 0.75, 1.0, 2.0, 4.0),
            "seeds": (42, 123, 777),
            "primary_slo": "SLO1",
            "max_gen_cap": 80,
            "cg_buckets": (1, 2, 4, 8, 16, 32),
        },
        "g4": {
            "prefix_len": 8192,
            "n_prefixes": 12,
            "max_conc": 32,
            "max_suffix_len": 2336,
            "dp_pool_chunks": 54,
            "auto_pool_chunks": 60,
            "qps_list": (0.75, 1.25, 2.0, 3.5, 6.0),
            "seeds": (42, 123, 777),
            "primary_slo": "SLO1",
            "max_gen_cap": 80,
            "cg_buckets": (1, 2, 4, 8, 16, 32),
        },
        "l4": {
            # G2 empirical calibrator profile on NVIDIA L4
            "prefix_len": 1024,
            "n_prefixes": 4,
            "max_conc": 8,
            "max_suffix_len": 2336,
            "dp_pool_chunks": 16,
            "auto_pool_chunks": 18,
            "qps_list": (0.5,),
            "seeds": (42,),
            "primary_slo": "SLO1",
            "max_gen_cap": 80,
            "cg_buckets": (1, 2, 4, 8, 16),
        },
    },
    "Code-Agent-LongFork": {
        "a100": {
            "prefix_len": 4096,
            "n_prefixes": 4,
            "max_conc": 16,
            "max_suffix_len": 6464,
            "dp_pool_chunks": 32,
            "auto_pool_chunks": 54,
            "qps_list": (0.5, 1.0, 2.0, 3.5),
            "seeds": (42, 123, 777),
            "primary_slo": "SLO2",
            "max_gen_cap": 160,
            "cg_buckets": (1, 2, 4, 8, 16),
        },
        "g4": {
            "prefix_len": 8192,
            "n_prefixes": 10,
            "max_conc": 28,
            "max_suffix_len": 6464,
            "dp_pool_chunks": 68,
            "auto_pool_chunks": 104,
            "qps_list": (1.0, 2.0, 4.0, 7.0),
            "seeds": (42, 123, 777),
            "primary_slo": "SLO2",
            "max_gen_cap": 160,
            "cg_buckets": (1, 2, 4, 8, 16, 32),
        },
        "l4": {
            "prefix_len": 1024,
            "n_prefixes": 2,
            "max_conc": 4,
            "max_suffix_len": 6464,
            "dp_pool_chunks": 16,
            "auto_pool_chunks": 24,
            "qps_list": (0.5,),
            "seeds": (42,),
            "primary_slo": "SLO2",
            "max_gen_cap": 160,
            "cg_buckets": (1, 2, 4, 8),
        },
    },
    "ShareGPT-Boundary": {
        "a100": {
            "prefix_len": 2048,
            "n_prefixes": 8,
            "max_conc": 24,
            "max_suffix_len": 1056,
            "dp_pool_chunks": 26,
            "auto_pool_chunks": 26,
            "qps_list": (2.0, 4.0, 6.0, 8.0, 10.0),
            "seeds": (42, 123),
            "primary_slo": "SLO1",
            "max_gen_cap": 64,
            "cg_buckets": (1, 2, 4, 8, 16, 32),
        },
        "g4": {
            "prefix_len": 2048,
            "n_prefixes": 16,
            "max_conc": 32,
            "max_suffix_len": 1056,
            "dp_pool_chunks": 34,
            "auto_pool_chunks": 34,
            "qps_list": (2.0, 4.0, 6.0, 10.0, 14.0),
            "seeds": (42, 123),
            "primary_slo": "SLO1",
            "max_gen_cap": 64,
            "cg_buckets": (1, 2, 4, 8, 16, 32),
        },
        "l4": {
            "prefix_len": 1024,
            "n_prefixes": 4,
            "max_conc": 8,
            "max_suffix_len": 1056,
            "dp_pool_chunks": 12,
            "auto_pool_chunks": 12,
            "qps_list": (2.0,),
            "seeds": (42,),
            "primary_slo": "SLO1",
            "max_gen_cap": 64,
            "cg_buckets": (1, 2, 4, 8),
        },
    },
}


def build_b2_workload_specs(
    workload_name: str,
    gpu_tag: str,
    *,
    qps: float,
    seed: int = 42,
    num_reqs: int = 100,
    synthetic: bool = False,
) -> Tuple[List[RequestSpec], Dict[Tuple[Any, ...], List[int]], Dict[str, Any]]:
    """Build exact B-2 workload request specs with Poisson arrivals (`n=100`)."""
    if workload_name not in B2_WORKLOAD_CONFIGS:
        raise ValueError(f"Unknown B-2 workload {workload_name!r}; expected {tuple(B2_WORKLOAD_CONFIGS)}")
    tag = str(gpu_tag).lower()
    if tag not in B2_WORKLOAD_CONFIGS[workload_name]:
        raise ValueError(f"Unsupported gpu_tag {gpu_tag!r} for B-2 workload {workload_name!r}")

    wcfg = dict(B2_WORKLOAD_CONFIGS[workload_name][tag])
    rng = random.Random(int(seed) * 2053 + zlib.crc32(workload_name.encode("utf-8")) % 997)

    if synthetic:
        c = 16
        p_phys = 4
        prefix_len = 32
        n_prefixes = min(3, int(wcfg["n_prefixes"]))
        max_conc = min(6, int(wcfg["max_conc"]))
        n_req = min(int(num_reqs), 12)
        dp_pool_chunks = 16
        auto_pool_chunks = 24
        max_suffix_len = 128
        max_gen_cap = 20
    else:
        c = 1024
        p_phys = 128
        prefix_len = int(wcfg["prefix_len"])
        n_prefixes = int(wcfg["n_prefixes"])
        max_conc = int(wcfg["max_conc"])
        n_req = int(num_reqs)
        dp_pool_chunks = int(wcfg["dp_pool_chunks"])
        auto_pool_chunks = int(wcfg["auto_pool_chunks"])
        max_suffix_len = int(wcfg["max_suffix_len"])
        max_gen_cap = int(wcfg["max_gen_cap"])

    common_prefixes: Dict[Tuple[Any, ...], List[int]] = {}
    prefix_keys: List[Tuple[Any, ...]] = []
    for p_idx in range(n_prefixes):
        pk = ("b2", workload_name, tag, p_idx)
        prefix_keys.append(pk)
        common_prefixes[pk] = [50 + (p_idx * 11 + j) % 250 for j in range(prefix_len)]

    specs: List[RequestSpec] = []
    t_arr_s = 0.0
    rate = max(1e-6, float(qps))
    max_suf_obs = 0
    max_gen_obs = 0
    pc_hist: Dict[int, int] = {}

    for rid in range(n_req):
        if rid > 0:
            t_arr_s += rng.expovariate(rate)
        pk = prefix_keys[rid % n_prefixes] if rid < n_prefixes else rng.choice(prefix_keys)
        p_ids = common_prefixes[pk]

        u = rng.random()
        if workload_name == "Tree-Agent-Divergent":
            if synthetic:
                pc = 1 if u < 0.60 else 2
                suf_len = pc * c + 4
                gen_toks = rng.randint(6, 12)
            else:
                pc = 1 if u < 0.60 else 2
                suf_len = 1040 if pc == 1 else 2064
                gen_toks = rng.randint(48, 80)
        elif workload_name == "Code-Agent-LongFork":
            if synthetic:
                if u < 0.35:
                    pc, suf_len, gen_toks = 1, 1 * c + 4, rng.randint(6, 10)
                elif u < 0.60:
                    pc, suf_len, gen_toks = 2, 2 * c + 4, rng.randint(8, 12)
                elif u < 0.80:
                    pc, suf_len, gen_toks = 3, 3 * c + 4, rng.randint(10, 14)
                else:
                    pc, suf_len, gen_toks = 4, 4 * c + 4, rng.randint(12, 16)
            else:
                if u < 0.35:
                    pc, suf_len, gen_toks = 1, 1040, rng.randint(40, 56)
                elif u < 0.60:
                    pc, suf_len, gen_toks = 2, 2064, rng.randint(48, 64)
                elif u < 0.80:
                    pc, suf_len, gen_toks = 4, 4112, rng.randint(96, 128)
                else:
                    pc, suf_len, gen_toks = 6, 6160, rng.randint(128, 160)
        else:  # ShareGPT-Boundary: 100% pc=0, U[256, 768] < 1024, gen U[32, 64]
            pc = 0
            if synthetic:
                suf_len = rng.randint(4, c - 4)
                gen_toks = rng.randint(4, 10)
            else:
                suf_len = rng.randint(256, 768)
                gen_toks = rng.randint(32, 64)

        pc_hist[pc] = pc_hist.get(pc, 0) + 1
        max_suf_obs = max(max_suf_obs, suf_len)
        max_gen_obs = max(max_gen_obs, gen_toks)
        priv_suffix = [200 + ((rid + 1) * 23 + j * 5) % 250 for j in range(suf_len)]
        specs.append(
            RequestSpec(
                req_id=rid,
                prefix_key=pk,
                prompt_ids=p_ids + priv_suffix,
                max_new_tokens=int(gen_toks),
                arrival_time_ms=round(t_arr_s * 1000.0, 4),
                arrival_step=0,
                expected_remaining_steps=None,
            )
        )

    subpages_per_chunk = max(1, c // p_phys)
    meta = {
        "workload": workload_name,
        "gpu_tag": tag,
        "gpu_name": GPU_DISPLAY_NAMES.get(tag, tag),
        "synthetic": bool(synthetic),
        "num_requests": len(specs),
        "qps": float(qps),
        "seed": int(seed),
        "prefix_len": int(prefix_len),
        "n_prefixes": int(n_prefixes),
        "max_conc": int(max_conc),
        "chunk_size": int(c),
        "physical_page_size": int(p_phys),
        "subpages_per_chunk": int(subpages_per_chunk),
        "dp_pool_chunks": int(dp_pool_chunks),
        "auto_pool_chunks": int(auto_pool_chunks),
        "max_suffix_len": int(max_suffix_len),
        "resolved_max_suffix_cap": int(max_suffix_len),
        "resolved_max_gen_cap": int(max_gen_cap),
        "max_suffix_prompt_observed": int(max_suf_obs),
        "max_gen_observed": int(max_gen_obs),
        "primary_slo": str(wcfg["primary_slo"]),
        "cg_buckets": tuple(wcfg["cg_buckets"]),
        "pc_histogram": pc_hist,
    }
    return specs, common_prefixes, meta


def enumerate_b2_jobs(
    gpu_tag: str,
    *,
    workloads: Optional[Sequence[str]] = None,
    baselines: Optional[Sequence[str]] = None,
    code_first_qps: Optional[float] = None,
    include_autopromo_same_pool_ref: bool = True,
) -> List[Dict[str, Any]]:
    """Enumerate B-2 jobs grouped by `(workload, baseline)` for optimal graph reuse.

    Core symmetric matrix on A100 / Blackwell (`g4`):
      - Tree-Agent-Divergent: 4 x 5 x 3 = 60
      - Code-Agent-LongFork:  4 x 4 x 3 = 48
      - ShareGPT-Boundary:    4 x 5 x 2 = 40
      Total core runs = 148 per GPU.
    """
    tag = str(gpu_tag).lower()
    wl_list = list(workloads) if workloads else [
        "Tree-Agent-Divergent",
        "Code-Agent-LongFork",
        "ShareGPT-Boundary",
    ]
    bl_list = list(baselines) if baselines else list(B2_BASELINES)

    jobs: List[Dict[str, Any]] = []
    for wl in wl_list:
        wcfg = B2_WORKLOAD_CONFIGS[wl][tag]
        qps_list = list(wcfg["qps_list"])
        if wl == "Code-Agent-LongFork" and code_first_qps is not None and qps_list:
            qps_list[0] = float(code_first_qps)
        seeds = list(wcfg["seeds"])
        for bl in bl_list:
            bspec = B2_BASELINE_SPECS[bl]
            pool_chunks = int(wcfg[bspec["pool_key"]])
            expected_oom = bool(
                tag == "a100" and wl == "Code-Agent-LongFork" and bl == "cow_pllm_fp32"
            )
            for qps in qps_list:
                for sd in seeds:
                    jobs.append(
                        {
                            "record_key": f"b2_{tag}_{wl}_{bl}_q{qps}_s{sd}_p{pool_chunks}ch",
                            "workload": wl,
                            "baseline": bl,
                            "qps": float(qps),
                            "seed": int(sd),
                            "pool_chunks": pool_chunks,
                            "pool_regime": "safe_pool" if bl == "dualpage_autopromo" else "standard_pool",
                            "expected_oom_allowed": expected_oom,
                            "expect_pool_exhaust": False,
                        }
                    )
            if (
                include_autopromo_same_pool_ref
                and wl == "Code-Agent-LongFork"
                and bl == "dualpage_autopromo"
                and int(wcfg["dp_pool_chunks"]) < int(wcfg["auto_pool_chunks"])
            ):
                same_ch = int(wcfg["dp_pool_chunks"])
                jobs.append(
                    {
                        "record_key": f"b2_{tag}_{wl}_{bl}_samepool_q{qps_list[0]}_s{seeds[0]}_p{same_ch}ch",
                        "workload": wl,
                        "baseline": bl,
                        "qps": float(qps_list[0]),
                        "seed": int(seeds[0]),
                        "pool_chunks": same_ch,
                        "pool_regime": "same_pool_overflow_ref",
                        "expected_oom_allowed": False,
                        "expect_pool_exhaust": True,
                    }
                )
    return jobs


# ---------------------------------------------------------------------------
# Engine, Graph Capture & Driver Wrappers (40-Field L1 + L2 Extraction)
# ---------------------------------------------------------------------------


def _build_r6_engine(
    *,
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: Sequence[torch.Tensor],
    proj_w: Sequence[Optional[torch.Tensor]],
    backend: str,
    promotion_policy: str,
    cost_aware_mode: str,
    hw_params: Dict[str, Any],
    chunk_size: int,
    physical_page_size: int,
    max_conc: int,
    num_prefixes: int,
    prefix_len: int,
    max_suffix_len: int,
    pool_chunks: int,
    device: torch.device,
    dtype: torch.dtype,
    alpha_sr: float = 1.0,
    fixed_merge_k: int = 2,
    auto_promote_shared_prefix: bool = True,
    enable_crossover_guard: bool = True,
    enable_vram_guard: bool = True,
    enable_pool_fasttrack_guard: bool = True,
    enable_amortization_guard: bool = True,
    use_calibrated_amortization: bool = True,
    enable_rollback: bool = False,
    single_anchor_fastpath: bool = True,
    track: str = "T1",
) -> Qwen3DualPageEngine:
    """Build a Qwen3DualPageEngine strictly following Option B v2.1 §2.1 & §3."""
    subpages_per_chunk = max(1, int(chunk_size) // int(physical_page_size))
    pool_subpages = max(16, int(pool_chunks) * subpages_per_chunk)
    prefix_subpages = (int(prefix_len) + int(physical_page_size) - 1) // int(physical_page_size)
    suf_subpages = (int(max_suffix_len) + int(physical_page_size) - 1) // int(physical_page_size)
    max_pages_per_req = max(16, prefix_subpages + suf_subpages + subpages_per_chunk + 8)

    # Dynamic anchor pool sizing with NO min(32) hard cap: 1 (W_0) + n_prefixes + max_conc + 4 (+ rollback)
    rollback_extra = int(max_conc) if enable_rollback else 0
    if promotion_policy == "always_dual" and not auto_promote_shared_prefix:
        anchor_pool_sz = max(4, 1 + int(num_prefixes) + 2)
    else:
        anchor_pool_sz = max(16, 1 + int(num_prefixes) + int(max_conc) + 4 + rollback_extra)

    cfg_kwargs: Dict[str, Any] = dict(
        track=str(track),
        chunk_size=int(chunk_size),
        physical_page_size=int(physical_page_size),
        max_batch_size=int(max_conc),  # Dummy prefix owners do NOT occupy SuffixKV slots
        anchor_pool_size=int(anchor_pool_sz),
        page_pool_size=int(pool_subpages),
        max_pages_per_request=int(max_pages_per_req),
        promotion_policy=str(promotion_policy),
        cost_aware_mode=str(cost_aware_mode),
        fixed_merge_k=int(fixed_merge_k),
        cost_aware_alpha=float(alpha_sr),
        alpha_sr=float(alpha_sr),
        promo_latency_ms=float(hw_params["seed_promo_latency_ms"]),
        t_promo_intercept_ms=float(hw_params["t_promo_intercept_ms"]),
        t_promo_slope_ms_per_chunk=float(hw_params["t_promo_slope_ms_per_chunk"]),
        enable_crossover_guard=bool(enable_crossover_guard),
        enable_vram_guard=bool(enable_vram_guard),
        enable_pool_fasttrack_guard=bool(enable_pool_fasttrack_guard),
        enable_amortization_guard=bool(enable_amortization_guard),
        use_calibrated_amortization=bool(use_calibrated_amortization),
        hw_bw_hbm_gbs=float(hw_params["bw_hbm_gbs"]),
        hw_bw_l2_gbs=float(hw_params["bw_l2_gbs"]),
        hw_rho_l2=float(hw_params["rho_l2"]),
        hw_t_launch_ms=float(hw_params["t_launch_ms"]),
        hw_num_ttt_layers=int(base_cfg.num_ttt_layers),
        split_t=recommended_split_t(max(1, int(max_conc))),
    )
    cfg = clone_config(base_cfg, **cfg_kwargs)

    eng_sig = inspect.signature(Qwen3DualPageEngine.__init__).parameters
    eng_extra: Dict[str, Any] = {}
    if "single_anchor_fastpath" in eng_sig:
        eng_extra["single_anchor_fastpath"] = bool(single_anchor_fastpath)
    if "static_kv_max_seq_len" in eng_sig:
        eng_extra["static_kv_max_seq_len"] = int(prefix_len) + 64

    eng = Qwen3DualPageEngine(
        model=model,
        config=cfg,
        conv_w_layers=conv_w,
        proj_w_layers=proj_w,
        backend=str(backend),
        max_kv_len=int(prefix_len) + int(max_suffix_len) + 64,
        device=device,
        dtype=dtype,
        shared_prefix_only=True,
        **eng_extra,
    )
    eng.register_shared_prefix_cache(
        max_suffix_len=int(max_suffix_len),
        **({"max_prefixes": max(16, int(num_prefixes) + 4)} if "max_prefixes" in inspect.signature(eng.register_shared_prefix_cache).parameters else {}),
    )
    return eng


def _capture_r6_graphs(
    eng: Qwen3DualPageEngine,
    *,
    buckets: Sequence[int],
    prefill_chunk_size: int = 256,
    device: torch.device,
    single_anchor_fastpath: bool = True,
) -> Dict[str, Any]:
    """Capture shared-pool bucketed Decode CG + static `S=256` Prefill CG on CUDA."""
    info: Dict[str, Any] = {
        "decode_cg_captured": False,
        "prefill_cg_captured": False,
        "capture_ms": 0.0,
        "graph_pool_vram_gib": 0.0,
        "buckets_requested": [int(b) for b in buckets if int(b) <= int(eng.config.max_batch_size) or int(b) == 1],
        "error": None,
    }
    if device.type != "cuda":
        return info

    valid_buckets = sorted({min(int(b), int(eng.config.max_batch_size)) for b in buckets if int(b) >= 1})
    if not valid_buckets:
        valid_buckets = [1]
    info["buckets_requested"] = valid_buckets

    torch.cuda.synchronize(device)
    mem_before = int(torch.cuda.memory_allocated(device))
    t0 = time.perf_counter()
    try:
        cap_res = eng.capture_bucketed_decode_graphs(
            buckets=tuple(valid_buckets),
            use_shared_kv=True,
            capture_prefill_chunk_size=(int(prefill_chunk_size) if prefill_chunk_size > 0 else None),
            single_anchor_fastpath=bool(single_anchor_fastpath),
        )
        info["decode_cg_captured"] = True
        if prefill_chunk_size > 0:
            if isinstance(cap_res, dict) and cap_res.get("prefill_chunk_captured"):
                info["prefill_cg_captured"] = True
            elif hasattr(eng, "capture_prefill_chunk_graph"):
                eng.capture_prefill_chunk_graph(chunk_size=int(prefill_chunk_size))
                info["prefill_cg_captured"] = True
    except Exception as exc:
        info["error"] = repr(exc)[:400]

    torch.cuda.synchronize(device)
    info["capture_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    mem_after = int(torch.cuda.memory_allocated(device))
    tel_after = eng.get_telemetry() if hasattr(eng, "get_telemetry") else {}
    tel_pool = float(tel_after.get("cg_graph_pool_vram_gib", 0.0) or 0.0)
    delta_pool = round(max(0, mem_after - mem_before) / (1024.0 ** 3), 4)
    info["graph_pool_vram_gib"] = round(max(tel_pool, delta_pool), 4)
    return info


def _extract_engine_cg_cow_pllm_metrics(eng: Qwen3DualPageEngine) -> Dict[str, Any]:
    """Read CG / CoW / pLLM telemetry fields cleanly from engine and its backend."""
    tel = eng.get_telemetry() if hasattr(eng, "get_telemetry") else {}
    btel = eng.ttt_backend.get_telemetry() if hasattr(getattr(eng, "ttt_backend", None), "get_telemetry") else {}
    if not isinstance(tel, dict):
        tel = {}
    if not isinstance(btel, dict):
        btel = {}

    vram_bd = extract_vram_breakdown(eng)
    ttt_bytes = 0
    for vk in ("vram_page_pool_mb", "vram_anchors_mb", "vram_ttt_state_mb", "vram_cow_pool_mb", "vram_primal_deltas_mb"):
        val = vram_bd.get(vk)
        if isinstance(val, (int, float)) and val > 0:
            ttt_bytes += int(round(float(val) * (1024.0 ** 2)))

    return {
        "cg_replay_frac": float(tel.get("cg_replay_frac", 0.0) or 0.0),
        "cg_bucket_replays_by_size": dict(tel.get("cg_bucket_replays_by_size", {}) or {}),
        "cg_eager_fallback_steps": int(tel.get("cg_eager_fallback_steps", 0) or 0),
        "cg_graph_pool_vram_gib": float(tel.get("cg_graph_pool_vram_gib", 0.0) or 0.0),
        "cg_bucket_capture_ms": float(tel.get("cg_bucket_capture_ms", 0.0) or 0.0),
        "prefill_cg_replays": int(tel.get("prefill_cg_replays", 0) or 0),
        "prefill_cg_eager_fallbacks": int(tel.get("prefill_cg_eager_fallbacks", 0) or 0),
        "cow_write_commits": int(btel.get("cow_write_commits", tel.get("cow_write_commits", 0)) or 0),
        "cow_snapshot_bytes_peak": int(btel.get("cow_snapshot_bytes_peak", tel.get("cow_snapshot_bytes_peak", 0)) or 0),
        "pllm_ttt_state_bytes": int(tel.get("pllm_ttt_state_bytes", ttt_bytes) or ttt_bytes),
        "vram_breakdown": vram_bd,
    }


def build_r6_l1_record(
    *,
    record_key: str,
    stage: str,
    gpu_tag: str,
    smoke: bool,
    config: DualPageConfig,
    concurrency_scale: int,
    measurement_mode: str,
    resolved_max_suffix_cap: int,
    resolved_max_gen_cap: int,
    driver_res: Optional[Dict[str, Any]] = None,
    eng_metrics: Optional[Dict[str, Any]] = None,
    cg_capture_info: Optional[Dict[str, Any]] = None,
    nvml_overhead_ratio: Optional[float] = None,
    rollback_override: Optional[Dict[str, Any]] = None,
    profiler_backend: Optional[str] = None,
    bucket_taxonomy: str = DEFAULT_BUCKET_TAXONOMY,
    bar_height_basis: str = DEFAULT_BAR_HEIGHT_BASIS,
    status: str = "collected",
    extra: Optional[Dict[str, Any]] = None,
    allow_smoke_validation: bool = False,
) -> Dict[str, Any]:
    """Assemble and strictly validate a 40-field Option B v2.1 L1 JSONL record."""
    dres = dict(driver_res or {})
    emet = dict(eng_metrics or {})
    cinfo = dict(cg_capture_info or {})
    rb = dict(rollback_override or {})

    spills = extract_kernel_spills(include_live_aux=True)
    n_spills = int(dres.get("n_spills", spills["max_n_spills"]))
    if spills["max_n_spills"] > n_spills:
        n_spills = int(spills["max_n_spills"])

    track = str(dres.get("track", getattr(config, "track", "T1")))
    int_b = int(getattr(config, "internal_primal_bytes_per_elem", 2 if track == "T1" else 4))
    ext_b = int(dres.get("primal_bytes_per_elem", getattr(config, "primal_bytes_per_elem", 4)))

    ab_raw = dres.get("t_promo_linear_ab")
    if isinstance(ab_raw, (list, tuple)) and len(ab_raw) == 2:
        t_promo_ab = [round(float(ab_raw[0]), 6), round(float(ab_raw[1]), 6)]
    else:
        t_promo_ab = [
            round(float(getattr(config, "t_promo_intercept_ms", 5.05)), 6),
            round(float(getattr(config, "t_promo_slope_ms_per_chunk", 1.91)), 6),
        ]

    # Prefer driver-reported values, falling back cleanly to engine telemetry & capture info
    cg_replay_frac = float(dres.get("cg_replay_frac", emet.get("cg_replay_frac", 0.0)) or 0.0)
    cg_buckets_map = dres.get("cg_bucket_replays_by_size", emet.get("cg_bucket_replays_by_size", {}))
    if not isinstance(cg_buckets_map, dict):
        cg_buckets_map = {}
    cg_buckets_map = {str(k): int(v) for k, v in cg_buckets_map.items()}
    cg_eager_fb = int(dres.get("cg_eager_fallback_steps", emet.get("cg_eager_fallback_steps", 0)) or 0)
    cg_pool_gib = float(
        dres.get("cg_graph_pool_vram_gib")
        or emet.get("cg_graph_pool_vram_gib")
        or cinfo.get("graph_pool_vram_gib", 0.0)
        or 0.0
    )
    cg_cap_ms = float(
        dres.get("cg_bucket_capture_ms")
        or emet.get("cg_bucket_capture_ms")
        or cinfo.get("capture_ms", 0.0)
        or 0.0
    )

    rb_count = int(rb.get("rollback_count", dres.get("rollback_count", 0)) or 0)
    rb_top1 = rb.get("rollback_top1_match_rate", dres.get("rollback_top1_match_rate", None))
    rb_diff = rb.get("rollback_max_logit_diff", dres.get("rollback_max_logit_diff", None))

    rec: Dict[str, Any] = {
        # Metadata context keys (outside the 40 required fields, helpful for indexing)
        "record_key": str(record_key),
        "stage": str(stage),
        "gpu_tag": str(gpu_tag),
        "gpu_name": GPU_DISPLAY_NAMES.get(str(gpu_tag).lower(), str(gpu_tag)),
        "timestamp_utc": utc_now_iso(),
        "status": str(status),
        # --- 1..8: Identity & physical口径 ---
        "schema_version": SCHEMA_VERSION_R6,
        "git_commit": get_git_commit(),
        "smoke": bool(smoke),
        "track": track,
        "internal_primal_bytes_per_elem": int_b,
        "primal_bytes_per_elem": ext_b,
        "concurrency_scale": int(concurrency_scale),
        "measurement_mode": str(measurement_mode),
        # --- 9..11: Anti-INC-029 cross-mode homogeneity metadata ---
        "profiler_backend": str(profiler_backend or DEFAULT_PROFILER_BACKEND_BY_MODE.get(measurement_mode, "none_clean_timing")),
        "bucket_taxonomy": str(bucket_taxonomy),
        "bar_height_basis": str(bar_height_basis),
        # --- 12..17: Truncation & dual latency口径 ---
        "resolved_max_suffix_cap": int(resolved_max_suffix_cap),
        "resolved_max_gen_cap": int(resolved_max_gen_cap),
        "itl_definition": str(dres.get("itl_definition", ITL_DEFINITION_V1)),
        "itl_p50_ms": round(float(dres.get("itl_p50_ms", dres.get("tpot_p50_ms", 0.0)) or 0.0), 4),
        "itl_p95_ms": round(float(dres.get("itl_p95_ms", dres.get("tpot_p95_ms", 0.0)) or 0.0), 4),
        "decode_step_tpot_p95_ms": round(
            float(dres.get("decode_step_tpot_p95_ms", dres.get("tpot_p95_ms", 0.0)) or 0.0), 4
        ),
        # --- 18..27: Controller white-box telemetry ---
        "promotions": int(dres.get("promotions", 0) or 0),
        "auto_promoted_prefixes": int(dres.get("auto_promoted_prefixes", 0) or 0),
        "guard_a_crossover_blocks": int(
            dres.get("guard_a_crossover_blocks", dres.get("crossover_guard_blocks", 0)) or 0
        ),
        "guard_a_skirental_blocks": int(
            dres.get("guard_a_skirental_blocks", dres.get("amort_guard_blocks", 0)) or 0
        ),
        "guard_b_vram_blocks": int(
            dres.get("guard_b_vram_blocks", dres.get("vram_guard_blocks", 0)) or 0
        ),
        "guard_b_pool_fasttracks": int(dres.get("guard_b_pool_fasttracks", 0) or 0),
        "max_live_vram_util_frac": round(float(dres.get("max_live_vram_util_frac", 0.0) or 0.0), 6),
        "t_promo_linear_ab": t_promo_ab,
        "controller_total_us_per_step": round(float(dres.get("controller_total_us_per_step", 0.0) or 0.0), 4),
        "controller_decision_only_us_per_step": round(
            float(
                dres.get(
                    "controller_decision_only_us_per_step",
                    dres.get("controller_decision_us_per_step", 0.0),
                )
                or 0.0
            ),
            4,
        ),
        # --- 28..40: CG / CoW / pLLM / NVML / rollback / spills ---
        "cg_replay_frac": round(cg_replay_frac, 6),
        "cg_bucket_replays_by_size": cg_buckets_map,
        "cg_eager_fallback_steps": cg_eager_fb,
        "cg_graph_pool_vram_gib": round(cg_pool_gib, 4),
        "cg_bucket_capture_ms": round(cg_cap_ms, 3),
        "cow_write_commits": int(dres.get("cow_write_commits", emet.get("cow_write_commits", 0)) or 0),
        "cow_snapshot_bytes_peak": int(
            dres.get("cow_snapshot_bytes_peak", emet.get("cow_snapshot_bytes_peak", 0)) or 0
        ),
        "pllm_ttt_state_bytes": int(dres.get("pllm_ttt_state_bytes", emet.get("pllm_ttt_state_bytes", 0)) or 0),
        "nvml_overhead_ratio": (
            round(float(nvml_overhead_ratio), 6) if nvml_overhead_ratio is not None else dres.get("nvml_overhead_ratio", None)
        ),
        "rollback_count": rb_count,
        "rollback_top1_match_rate": (round(float(rb_top1), 6) if rb_top1 is not None else None),
        "rollback_max_logit_diff": (round(float(rb_diff), 8) if rb_diff is not None else None),
        "n_spills": int(n_spills),
    }

    if extra:
        for k, v in extra.items():
            if k in FORBIDDEN_FAKE_QUOTA_KEYS:
                continue
            if k not in R6_L1_REQUIRED_FIELDS:
                rec[k] = v

    # Remove any accidental forbidden key before validation
    for fk in FORBIDDEN_FAKE_QUOTA_KEYS:
        rec.pop(fk, None)

    validate_r6_l1_record(rec, allow_smoke=allow_smoke_validation or smoke, raise_on_error=True)
    return rec


def _run_driver_pass(
    eng: Qwen3DualPageEngine,
    specs: Sequence[RequestSpec],
    common_prefixes: Dict[Tuple[Any, ...], List[int]],
    *,
    max_conc: int,
    arrival_mode: str,
    auto_promote_shared_prefix: bool,
    use_live_vram_util: bool,
    use_calibrated_amortization: bool,
    use_cuda_graph: bool,
    chunked_suffix_prefill_tokens: int,
    max_prefill_tokens_per_step: int,
    measurement_mode: str,
    device: torch.device,
    nvml_mon: Optional[NVMLTimelineMonitor] = None,
    lazy_prefix_mount: bool = True,
    slo_tiers: Optional[Dict[str, Tuple[float, float]]] = None,
    use_prefill_cuda_graph: Optional[bool] = None,
    smoke: bool = False,
    resolved_max_suffix_cap: Optional[int] = None,
    resolved_max_gen_cap: Optional[int] = None,
    calibrate_t_promo_on_start: bool = False,
) -> Dict[str, Any]:
    """Invoke `ContinuousBatchingDriver` cleanly aligned with Option B v2.1 APIs."""
    pref_cg = bool(use_cuda_graph and chunked_suffix_prefill_tokens > 0) if use_prefill_cuda_graph is None else bool(use_prefill_cuda_graph)
    kw: Dict[str, Any] = {
        "max_concurrency": int(max_conc),
        "ttft_slo_ms": float((slo_tiers or DEFAULT_SLO_TIERS)["SLO1"][0]),
        "tpot_slo_ms": float((slo_tiers or DEFAULT_SLO_TIERS)["SLO1"][1]),
        "use_live_vram_util": bool(use_live_vram_util),
        "use_calibrated_amortization": bool(use_calibrated_amortization),
        "auto_promote_shared_prefix": bool(auto_promote_shared_prefix),
        "auto_promote_min_prefix_len": 16,
        "auto_promote_min_fanout": 2,
        "async_promotion": False,  # Honest synchronous promotion only
        "arrival_mode": str(arrival_mode),
        "slo_tiers": slo_tiers or DEFAULT_SLO_TIERS,
        "step_event_callback": (nvml_mon.mark_event if nvml_mon is not None else None),
        "default_prefix_ids": None if lazy_prefix_mount else common_prefixes,
        "common_prefixes": common_prefixes if lazy_prefix_mount else None,
        "use_cuda_graph": bool(use_cuda_graph),
        "use_prefill_cuda_graph": pref_cg,
        "chunked_suffix_prefill_tokens": int(chunked_suffix_prefill_tokens),
        "max_prefill_tokens_per_step": int(max_prefill_tokens_per_step) if max_prefill_tokens_per_step > 0 else None,
        "calibrate_t_promo_on_start": bool(calibrate_t_promo_on_start and device.type == "cuda"),
        "controller_use_cuda_graph_model": bool(use_cuda_graph),
        "schema_version": SCHEMA_VERSION_R6,
        "git_commit": get_git_commit(),
        "smoke": bool(smoke),
        "measurement_mode": str(measurement_mode),
        "profiler_backend": DEFAULT_PROFILER_BACKEND_BY_MODE.get(measurement_mode, "none_clean_timing"),
        "bucket_taxonomy": DEFAULT_BUCKET_TAXONOMY,
        "bar_height_basis": DEFAULT_BAR_HEIGHT_BASIS,
        "resolved_max_suffix_cap": resolved_max_suffix_cap,
        "resolved_max_gen_cap": resolved_max_gen_cap,
        "concurrency_scale": int(max_conc),
    }

    driver = ContinuousBatchingDriver(eng, **kw)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    if nvml_mon is not None:
        nvml_mon.start()
    try:
        res = driver.run(list(specs))
    finally:
        if nvml_mon is not None:
            nvml_mon.stop()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return res


def _extract_l2_per_request_rows(
    driver_res: Dict[str, Any],
    *,
    record_key: str,
    stage: str,
    measurement_mode: str,
) -> List[Dict[str, Any]]:
    """Extract L2 per-request trajectories with explicit R6 fields."""
    raw_reqs = (
        driver_res.get("per_request_metrics")
        or driver_res.get("per_request")
        or driver_res.get("requests")
        or []
    )
    out: List[Dict[str, Any]] = []
    for r in raw_reqs:
        if not isinstance(r, dict):
            continue
        row = dict(r)
        row.setdefault("speculative_wasted_steps", int(r.get("speculative_wasted_steps", 0) or 0))
        row.setdefault("prefill_chunks_executed", int(r.get("prefill_chunks_executed", 0) or 0))
        row.setdefault("first_token_time_ms", r.get("first_token_time_ms", r.get("ttft_ms")))
        row.setdefault("per_req_itl_p95_ms", r.get("per_req_itl_p95_ms", r.get("p95_itl_ms")))
        row.setdefault(
            "per_req_decode_tpot_p95_ms",
            r.get("per_req_decode_tpot_p95_ms", r.get("decode_step_p95_tpot_ms", r.get("p95_tpot_ms"))),
        )
        row["record_key"] = record_key
        row["stage"] = stage
        row["measurement_mode"] = measurement_mode
        out.append(row)
    return out


# ---------------------------------------------------------------------------
# Stage 1: G1 Parity 0.4375 Root-Cause Diagnostic (L4, 8 min)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _run_layer_and_token_parity_probe(
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: Sequence[torch.Tensor],
    proj_w: Sequence[Optional[torch.Tensor]],
    *,
    audit_ids: torch.Tensor,
    gen_steps: int,
    chunk_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, Any]:
    """Compare DualPage vs PLLMFP32Baseline vs official_seq vs official_seq_bf16.

    Measures:
      1. Layer-by-layer (Layer 0..N-1) hidden-state divergence on the final prompt token.
      2. Teacher-forced 16-step top-1 token match & max logit diff (zero cascade).
      3. Free autoregressive 16-step token match (matching `r4_multifamily_ttt_quality.py:1813`),
         first divergence step, and top1-vs-top2 logit margin at divergence.
    """
    audit_len = int(audit_ids.shape[0])
    max_kv = audit_len + gen_steps + 64
    max_pages = max(16, (max_kv // max(1, chunk_size)) + 8)
    variants = ("dualpage", "pllm_fp32", "official_seq", "official_seq_bf16")

    captured: Dict[str, Dict[str, Any]] = {}
    def _run_parity_free_variant(var: str) -> Dict[str, Any]:
        cfg = clone_config(
            base_cfg,
            chunk_size=int(chunk_size),
            physical_page_size=int(chunk_size),
            max_batch_size=1,
            anchor_pool_size=4,
            page_pool_size=max(16, max_pages * 2),
            max_pages_per_request=max_pages,
            promotion_policy="always_dual" if var == "dualpage" else "always_primal",
        )
        eng: Optional[Qwen3DualPageEngine] = Qwen3DualPageEngine(
            model=model,
            config=cfg,
            conv_w_layers=conv_w,
            proj_w_layers=proj_w,
            backend=var,
            max_kv_len=max_kv,
            device=device,
            dtype=dtype,
            shared_prefix_only=False,
        )
        layer_hiddens: Dict[int, torch.Tensor] = {}
        hooks: List[Any] = []

        def _make_hook(l_idx: int) -> Callable[..., None]:
            def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                h = out[0] if isinstance(out, tuple) else out
                if isinstance(h, torch.Tensor) and h.ndim >= 2:
                    layer_hiddens[l_idx] = h[0, -1].detach().float().cpu()
            return _hook

        for l_idx, layer in enumerate(model.model.layers):
            hooks.append(layer.register_forward_hook(_make_hook(l_idx)))

        try:
            eng.register_request(0)
            pref_logits = eng.prefill(audit_ids.to(device), req_id=0)
            last_logits = pref_logits[-1].detach().float().cpu()
            prefill_layer_hiddens = dict(layer_hiddens)
            for hk in hooks:
                hk.remove()
            hooks.clear()

            # Free autoregressive generation (matching r4_multifamily_ttt_quality.py:1813)
            free_toks: List[int] = []
            free_margins: List[float] = []
            cur_logits = last_logits
            for _ in range(gen_steps):
                top2 = torch.topk(cur_logits, k=min(2, cur_logits.numel()))
                tok = int(top2.indices[0].item())
                margin = float((top2.values[0] - top2.values[1]).item()) if top2.values.numel() >= 2 else 0.0
                free_toks.append(tok)
                free_margins.append(round(margin, 6))
                step_lg = eng.decode_step(
                    torch.tensor([tok], device=device, dtype=torch.long),
                    [0],
                    use_cuda_graph=False,
                )
                cur_logits = step_lg[0].detach().float().cpu()

            return {
                "last_logits": last_logits,
                "layer_hiddens": prefill_layer_hiddens,
                "free_tokens": free_toks,
                "free_top1_top2_margins": free_margins,
                "actual_path": extract_actual_path(eng),
            }
        finally:
            for hk in hooks:
                hk.remove()
            hooks.clear()
            if eng is not None:
                eng.close()
                eng = None

    def _run_parity_tf_variant(var: str, driver_tokens: Sequence[int]) -> Dict[str, Any]:
        cfg = clone_config(
            base_cfg,
            chunk_size=int(chunk_size),
            physical_page_size=int(chunk_size),
            max_batch_size=1,
            anchor_pool_size=4,
            page_pool_size=max(16, max_pages * 2),
            max_pages_per_request=max_pages,
            promotion_policy="always_dual" if var == "dualpage" else "always_primal",
        )
        eng: Optional[Qwen3DualPageEngine] = Qwen3DualPageEngine(
            model=model,
            config=cfg,
            conv_w_layers=conv_w,
            proj_w_layers=proj_w,
            backend=var,
            max_kv_len=max_kv,
            device=device,
            dtype=dtype,
            shared_prefix_only=False,
        )
        try:
            eng.register_request(0)
            pref_logits = eng.prefill(audit_ids.to(device), req_id=0)
            step_logits = [pref_logits[-1].detach().float().cpu()]
            step_top1 = [int(torch.argmax(step_logits[0]).item())]
            for s_idx in range(max(0, gen_steps - 1)):
                tok_in = driver_tokens[s_idx]
                lg = eng.decode_step(
                    torch.tensor([tok_in], device=device, dtype=torch.long),
                    [0],
                    use_cuda_graph=False,
                )[0].detach().float().cpu()
                step_logits.append(lg)
                step_top1.append(int(torch.argmax(lg).item()))
            return {"step_logits": step_logits, "step_top1": step_top1}
        finally:
            if eng is not None:
                eng.close()
                eng = None

    for var in variants:
        _release_cuda_and_gc()
        captured[var] = _run_parity_free_variant(var)
        _release_cuda_and_gc()

    # Teacher-forced 16-step pass using official_seq's greedy tokens as ground-truth trajectory
    tf_driver_tokens = list(captured["official_seq"]["free_tokens"])
    tf_results: Dict[str, Dict[str, Any]] = {}
    for var in variants:
        _release_cuda_and_gc()
        tf_results[var] = _run_parity_tf_variant(var, tf_driver_tokens)
        _release_cuda_and_gc()

    def _compare_pair(a_name: str, b_name: str) -> Dict[str, Any]:
        a_cap, b_cap = captured[a_name], captured[b_name]
        a_tf, b_tf = tf_results[a_name], tf_results[b_name]

        # Layer-by-layer trace
        layer_rows: List[Dict[str, Any]] = []
        ttt_set = set(base_cfg.ttt_layers)
        common_layers = sorted(set(a_cap["layer_hiddens"]).intersection(b_cap["layer_hiddens"]))
        max_layer_rel = 0.0
        for l_idx in common_layers:
            st = rel_err_stats(a_cap["layer_hiddens"][l_idx], b_cap["layer_hiddens"][l_idx])
            max_layer_rel = max(max_layer_rel, float(st["rel_l2"]))
            layer_rows.append(
                {
                    "layer_idx": int(l_idx),
                    "is_ttt_layer": l_idx in ttt_set,
                    "max_abs": round(float(st["max_abs"]), 6),
                    "rel_l2": round(float(st["rel_l2"]), 6),
                    "cosine": round(float(st["cosine"]), 6),
                }
            )

        # Free autoregressive match
        fa, fb = a_cap["free_tokens"], b_cap["free_tokens"]
        free_matches = sum(int(x == y) for x, y in zip(fa, fb))
        first_div_step = next((i for i, (x, y) in enumerate(zip(fa, fb)) if x != y), None)

        # Teacher-forced 16-step match & logit diff
        ta, tb = a_tf["step_top1"], b_tf["step_top1"]
        tf_matches = sum(int(x == y) for x, y in zip(ta, tb))
        tf_max_diffs = [
            float((la - lb).abs().max().item()) for la, lb in zip(a_tf["step_logits"], b_tf["step_logits"])
        ]
        tf_cosines = [
            float(F.cosine_similarity(la.unsqueeze(0), lb.unsqueeze(0)).item())
            for la, lb in zip(a_tf["step_logits"], b_tf["step_logits"])
        ]

        return {
            "pair": f"{a_name}_vs_{b_name}",
            "prefill_last_logit_stats": {
                k: round(float(v), 6) for k, v in rel_err_stats(a_cap["last_logits"], b_cap["last_logits"]).items()
            },
            "teacher_forced_steps": len(ta),
            "teacher_forced_top1_match_rate": round(tf_matches / max(1, len(ta)), 4),
            "teacher_forced_max_logit_diff": round(max(tf_max_diffs) if tf_max_diffs else 0.0, 6),
            "teacher_forced_mean_logit_cosine": round(statistics.mean(tf_cosines) if tf_cosines else 1.0, 6),
            "free_gen_steps": len(fa),
            "free_gen_token_match_rate": round(free_matches / max(1, len(fa)), 4),
            "free_gen_first_divergence_step": first_div_step,
            "free_gen_margin_at_div": (
                a_cap["free_top1_top2_margins"][first_div_step]
                if first_div_step is not None and first_div_step < len(a_cap["free_top1_top2_margins"])
                else None
            ),
            "max_layer_rel_l2": round(max_layer_rel, 6),
            "layer_trace": layer_rows,
        }

    cmp_dp_pllm = _compare_pair("dualpage", "pllm_fp32")
    cmp_dp_oracle = _compare_pair("dualpage", "official_seq")
    cmp_dp_bf16 = _compare_pair("dualpage", "official_seq_bf16")
    cmp_pllm_oracle = _compare_pair("pllm_fp32", "official_seq")

    # Root-cause attribution
    dp_matches_pllm = (
        cmp_dp_pllm["teacher_forced_top1_match_rate"] >= 0.9375
        and cmp_dp_pllm["max_layer_rel_l2"] <= 0.05
    )
    if dp_matches_pllm:
        diagnosis = "reference_precision_mismatch_and_free_gen_cascade"
        gate_decision = "PASS_PROCEED_TO_B0"
    else:
        diagnosis = "dualpage_core_numerical_bug"
        gate_decision = "HARD_STOP_NO_BIG_GPU"

    return {
        "schema_version": SCHEMA_VERSION_R6,
        "timestamp_utc": utc_now_iso(),
        "audit_len": audit_len,
        "chunk_size": int(chunk_size),
        "gen_steps": int(gen_steps),
        "diagnosis": diagnosis,
        "gate_decision": gate_decision,
        "suspected_locations_checked": [
            "experiments/r4_multifamily_ttt_quality.py:1813 (_greedy_generate free autoregressive cascade)",
            "src/dualpage/reference.py:193 (BF16 v_chunk target projection cast)",
            "src/dualpage/reference.py:230 (fp32_oracle FP32 W_0 GEMM vs BF16 W_0 GEMM)",
        ],
        "comparisons": {
            "dualpage_vs_pllm_fp32": cmp_dp_pllm,
            "dualpage_vs_official_seq": cmp_dp_oracle,
            "dualpage_vs_official_seq_bf16": cmp_dp_bf16,
            "pllm_fp32_vs_official_seq": cmp_pllm_oracle,
        },
        "n_spills": int(extract_kernel_spills(include_live_aux=True)["max_n_spills"]),
    }


def run_stage_g1_parity_04375(
    args: argparse.Namespace,
    *,
    gpu_tag: str,
    device: torch.device,
    dtype: torch.dtype,
    out_dir: Path,
) -> Dict[str, Any]:
    """L4 G1 hard-blocking 8-min root-cause diagnostic for Qwen3-4B 0.4375 match rate."""
    stage_dir = ensure_dir(out_dir / "g1_parity_04375")
    model, base_cfg, conv_w, proj_w, _tok = load_shared_qwen3(
        args.model, device=device, dtype=dtype, synthetic=bool(args.synthetic)
    )
    try:
        chunk_size = 16 if args.synthetic else 1024
        audit_len = 64 if args.synthetic else 4096
        gen_steps = 8 if args.synthetic else 16
        rng = random.Random(int(args.seed))
        vocab_lim = min(1000, int(getattr(model.config, "vocab_size", 1000)) - 10)
        audit_ids = torch.tensor(
            [10 + rng.randint(0, max(16, vocab_lim)) for _ in range(audit_len)],
            dtype=torch.long,
        )
        report = _run_layer_and_token_parity_probe(
            model,
            base_cfg,
            conv_w,
            proj_w,
            audit_ids=audit_ids,
            gen_steps=gen_steps,
            chunk_size=chunk_size,
            device=device,
            dtype=dtype,
        )
        report["gpu_tag"] = gpu_tag
        report["gpu_name"] = GPU_DISPLAY_NAMES.get(gpu_tag, gpu_tag)
        report["model"] = args.model
        report["synthetic"] = bool(args.synthetic)
        write_json(stage_dir / "g1_parity_04375_report.json", report)
        print(
            f"[R6:g1_parity_04375] diagnosis={report['diagnosis']} gate={report['gate_decision']} "
            f"dp_vs_pllm_tf={report['comparisons']['dualpage_vs_pllm_fp32']['teacher_forced_top1_match_rate']} "
            f"dp_vs_oracle_free={report['comparisons']['dualpage_vs_official_seq']['free_gen_token_match_rate']}",
            flush=True,
        )
        return report
    finally:
        release_model_obj(model)
        clear_cuda_memory()


# ---------------------------------------------------------------------------
# Stage 2: G1 Correctness (rb=0, 5-State Rollback, 5 Aux Kernels, B=16/32 GEMV vs cuBLAS)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _bench_aux_kernels_and_gemv_vs_cublas(
    *,
    device: torch.device,
    dtype: torch.dtype,
    synthetic: bool,
) -> Dict[str, Any]:
    """Verify accuracy + `n_spills==0` for all 5 auxiliary kernels and benchmark B=16/32 GEMV vs cuBLAS."""
    d_ff = 128 if synthetic else 9728
    d_model = 64 if synthetic else 2560
    num_q_heads = 4 if synthetic else 32
    num_kv_heads = 2 if synthetic else 8
    head_dim = 16 if synthetic else 128
    pref_len = 32 if synthetic else 1024
    suf_len = 24 if synthetic else 256

    kernel_checks: Dict[str, Dict[str, Any]] = {}

    # 1 & 2) Kernel 1 (FP32 ptr GEMV) & Kernel 2 (BF16 ptr GEMV)
    b_test = 4
    z_bf16 = torch.randn((b_test, d_ff), device=device, dtype=torch.bfloat16)
    w_fp32_list = [torch.randn((d_model, d_ff), device=device, dtype=torch.float32) * 0.02 for _ in range(b_test)]
    w_bf16_list = [w.to(torch.bfloat16) for w in w_fp32_list]
    ptrs_fp32 = torch.tensor([w.data_ptr() for w in w_fp32_list] + [0], device=device, dtype=torch.int64)
    ptrs_bf16 = torch.tensor([w.data_ptr() for w in w_bf16_list] + [0], device=device, dtype=torch.int64)
    slot_ids = torch.tensor([0, 1, 2, 4], device=device, dtype=torch.int32)  # slot 4 = NULL pad_slot

    out_fp32 = paged_primal_fp32_ptr_readout(
        z_bf16, ptrs_fp32, slot_ids, d_model=d_model, fallback_tensors=w_fp32_list + [None]
    )
    ref_fp32 = paged_primal_fp32_ptr_readout(
        z_bf16, ptrs_fp32, slot_ids, d_model=d_model, fallback_tensors=w_fp32_list + [None], force_pytorch=True
    )
    kernel_checks["paged_primal_fp32_ptr_readout"] = {
        **{k: round(float(v), 6) for k, v in rel_err_stats(out_fp32, ref_fp32).items()},
        "null_slot_zero": bool(out_fp32[3].abs().max().item() == 0.0),
    }

    out_bf16 = paged_primal_bf16_ptr_readout(
        z_bf16, ptrs_bf16, slot_ids, d_model=d_model, fallback_tensors=w_bf16_list + [None]
    )
    ref_bf16 = paged_primal_bf16_ptr_readout(
        z_bf16, ptrs_bf16, slot_ids, d_model=d_model, fallback_tensors=w_bf16_list + [None], force_pytorch=True
    )
    kernel_checks["paged_primal_bf16_ptr_readout"] = {
        **{k: round(float(v), 6) for k, v in rel_err_stats(out_bf16, ref_bf16).items()},
        "null_slot_zero": bool(out_bf16[3].abs().max().item() == 0.0),
    }

    # Block GEMM (Prefill CG Tensor Core, #12 Guardrail #2)
    s_blk = 32 if synthetic else 256
    z_chunk = torch.randn((s_blk, d_ff), device=device, dtype=torch.bfloat16)
    slot_dev = torch.tensor([0], device=device, dtype=torch.int32)
    out_bg_bf16 = paged_primal_block_gemm_ptr(
        z_chunk, ptrs_bf16, slot_dev, d_model=d_model, is_fp32=False, fallback_tensors=w_bf16_list + [None]
    )
    ref_bg_bf16 = paged_primal_block_gemm_ptr(
        z_chunk, ptrs_bf16, slot_dev, d_model=d_model, is_fp32=False, fallback_tensors=w_bf16_list + [None], force_pytorch=True
    )
    kernel_checks["paged_primal_block_gemm_ptr_bf16"] = {
        k: round(float(v), 6) for k, v in rel_err_stats(out_bg_bf16, ref_bg_bf16).items()
    }
    out_bg_fp32 = paged_primal_block_gemm_ptr(
        z_chunk, ptrs_fp32, slot_dev, d_model=d_model, is_fp32=True, fallback_tensors=w_fp32_list + [None]
    )
    ref_bg_fp32 = paged_primal_block_gemm_ptr(
        z_chunk, ptrs_fp32, slot_dev, d_model=d_model, is_fp32=True, fallback_tensors=w_fp32_list + [None], force_pytorch=True
    )
    kernel_checks["paged_primal_block_gemm_ptr_fp32"] = {
        k: round(float(v), 6) for k, v in rel_err_stats(out_bg_fp32, ref_bg_fp32).items()
    }

    # 3 & 4) Kernel 3 + Kernel 4 (Multi-prefix split + slot-indexed suffix reduce)
    n_pref = 2
    max_slots = b_test + 1
    k_prefs = [
        torch.randn((num_kv_heads, pref_len, head_dim), device=device, dtype=dtype),
        torch.randn((num_kv_heads, pref_len // 2, head_dim), device=device, dtype=dtype),
    ]
    v_prefs = [
        torch.randn((num_kv_heads, pref_len, head_dim), device=device, dtype=dtype),
        torch.randn((num_kv_heads, pref_len // 2, head_dim), device=device, dtype=dtype),
    ]
    pk_ptrs = torch.tensor([t.data_ptr() for t in k_prefs], device=device, dtype=torch.int64)
    pv_ptrs = torch.tensor([t.data_ptr() for t in v_prefs], device=device, dtype=torch.int64)
    pref_lens_dev = torch.tensor([pref_len, pref_len // 2], device=device, dtype=torch.int32)
    slot_pref_idx = torch.tensor([0, 1, -1, 0, -1], device=device, dtype=torch.int32)
    k_suf = torch.randn((max_slots, num_kv_heads, suf_len + s_blk, head_dim), device=device, dtype=dtype)
    v_suf = torch.randn((max_slots, num_kv_heads, suf_len + s_blk, head_dim), device=device, dtype=dtype)
    suf_lens = torch.tensor([suf_len, suf_len // 2, suf_len // 2, 16, 0], device=device, dtype=torch.int32)
    q_dec = torch.randn((b_test, num_q_heads, head_dim), device=device, dtype=dtype)
    dec_slots = torch.tensor([0, 1, 2, 3], device=device, dtype=torch.int32)

    out_mp = flash_decode_multiprefix_indexed_gqa(
        q_dec,
        k_suf,
        v_suf,
        suf_lens,
        dec_slots,
        prefix_k_ptrs_layer=pk_ptrs,
        prefix_v_ptrs_layer=pv_ptrs,
        prefix_lens_dev=pref_lens_dev,
        slot_prefix_idx=slot_pref_idx,
        fallback_prefix_k=k_prefs,
        fallback_prefix_v=v_prefs,
    )
    ref_mp = flash_decode_multiprefix_indexed_gqa(
        q_dec,
        k_suf,
        v_suf,
        suf_lens,
        dec_slots,
        prefix_k_ptrs_layer=pk_ptrs,
        prefix_v_ptrs_layer=pv_ptrs,
        prefix_lens_dev=pref_lens_dev,
        slot_prefix_idx=slot_pref_idx,
        fallback_prefix_k=k_prefs,
        fallback_prefix_v=v_prefs,
        force_pytorch=True,
    )
    kernel_checks["flash_decode_multiprefix_indexed_gqa"] = {
        k: round(float(v), 6) for k, v in rel_err_stats(out_mp, ref_mp).items()
    }

    # 5) Kernel 5 (2-Pass online LSE chunk prefill) + scatter_prefill_suffix_kv with partial valid_s < S
    valid_s = 16 if not synthetic else 10
    q_pre = torch.randn((1, num_q_heads, s_blk, head_dim), device=device, dtype=dtype)
    k_new = torch.randn((1, num_kv_heads, s_blk, head_dim), device=device, dtype=dtype)
    v_new = torch.randn((1, num_kv_heads, s_blk, head_dim), device=device, dtype=dtype)
    suf_before_dev = torch.tensor([16], device=device, dtype=torch.int32)
    valid_s_dev = torch.tensor([valid_s], device=device, dtype=torch.int32)
    k_suf_ref = k_suf.clone()
    v_suf_ref = v_suf.clone()
    scatter_prefill_suffix_kv(k_new, v_new, k_suf, v_suf, slot_dev, suf_before_dev, valid_s_dev)
    scatter_prefill_suffix_kv(k_new, v_new, k_suf_ref, v_suf_ref, slot_dev, suf_before_dev, valid_s_dev, force_pytorch=True)
    kernel_checks["scatter_prefill_suffix_kv"] = {
        "k_max_abs": round(float((k_suf - k_suf_ref).abs().max().item()), 6),
        "v_max_abs": round(float((v_suf - v_suf_ref).abs().max().item()), 6),
    }

    out_k5 = flash_prefill_multiprefix_2pass(
        q_pre,
        k_suf,
        v_suf,
        slot_dev,
        suf_before_dev,
        valid_s_dev,
        prefix_k_ptrs_layer=pk_ptrs,
        prefix_v_ptrs_layer=pv_ptrs,
        prefix_lens_dev=pref_lens_dev,
        slot_prefix_idx=slot_pref_idx,
        fallback_prefix_k=k_prefs,
        fallback_prefix_v=v_prefs,
    )
    ref_k5 = flash_prefill_multiprefix_2pass(
        q_pre,
        k_suf_ref,
        v_suf_ref,
        slot_dev,
        suf_before_dev,
        valid_s_dev,
        prefix_k_ptrs_layer=pk_ptrs,
        prefix_v_ptrs_layer=pv_ptrs,
        prefix_lens_dev=pref_lens_dev,
        slot_prefix_idx=slot_pref_idx,
        fallback_prefix_k=k_prefs,
        fallback_prefix_v=v_prefs,
        force_pytorch=True,
    )
    kernel_checks["flash_prefill_multiprefix_2pass"] = {
        k: round(float(v), 6) for k, v in rel_err_stats(out_k5[:, :, :valid_s, :], ref_k5[:, :, :valid_s, :]).items()
    }

    # Shared-anchor B=16/32 SIMT ptr GEMV vs cuBLAS matmul benchmark
    gemv_vs_cublas: Dict[str, Any] = {}
    max_deg_pct = 0.0
    shared_w_bf16 = w_bf16_list[0]
    for b_cmp in (4, 8) if synthetic else (16, 32):
        zb = torch.randn((b_cmp, d_ff), device=device, dtype=torch.bfloat16)
        ptrs_same = torch.full((b_cmp,), shared_w_bf16.data_ptr(), device=device, dtype=torch.int64)
        sids = torch.arange(b_cmp, device=device, dtype=torch.int32)
        fb_same = [shared_w_bf16] * b_cmp

        def _time_fn(fn: Callable[[], Any], n_warm: int = 5, n_it: int = 20) -> float:
            for _ in range(n_warm):
                fn()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(n_it):
                fn()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            return ((time.perf_counter() - t0) * 1000.0) / float(n_it)

        simt_ms = _time_fn(
            lambda: paged_primal_bf16_ptr_readout(zb, ptrs_same, sids, d_model=d_model, fallback_tensors=fb_same)
        )
        cublas_ms = _time_fn(lambda: torch.matmul(zb, shared_w_bf16.T))
        deg_pct = ((simt_ms / max(1e-6, cublas_ms)) - 1.0) * 100.0
        max_deg_pct = max(max_deg_pct, deg_pct)
        gemv_vs_cublas[f"B{b_cmp}"] = {
            "simt_ptr_gemv_ms": round(simt_ms, 5),
            "cublas_matmul_ms": round(cublas_ms, 5),
            "degradation_pct": round(deg_pct, 2),
        }

    spills_summary = get_kernel_spills_summary()
    all_spills = extract_kernel_spills(include_live_aux=True)

    return {
        "kernel_checks": kernel_checks,
        "aux_kernel_spills": spills_summary,
        "max_n_spills": int(all_spills["max_n_spills"]),
        "all_zero_spills": bool(int(all_spills["max_n_spills"]) == 0),
        "shared_anchor_gemv_vs_cublas": gemv_vs_cublas,
        "recommend_single_anchor_cublas_fastpath": bool(max_deg_pct > 5.0),
    }


def _run_g1_rb0_case(
    *,
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: Sequence[torch.Tensor],
    proj_w: Sequence[Optional[torch.Tensor]],
    bname: str,
    hw_params: Dict[str, Any],
    c: int,
    p_phys: int,
    pref_len: int,
    max_suf: int,
    specs_rb0: Sequence[RequestSpec],
    common_pref: Dict[Tuple[Any, ...], List[int]],
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, Any]:
    """Run one rb=0 zero-snapshot case in an isolated stack frame."""
    eng: Optional[Qwen3DualPageEngine] = _build_r6_engine(
        model=model,
        base_cfg=base_cfg,
        conv_w=conv_w,
        proj_w=proj_w,
        backend=bname,
        promotion_policy="always_primal",
        cost_aware_mode="skirental",
        hw_params=hw_params,
        chunk_size=c,
        physical_page_size=p_phys,
        max_conc=4,
        num_prefixes=1,
        prefix_len=pref_len,
        max_suffix_len=max_suf,
        pool_chunks=12,
        device=device,
        dtype=dtype,
    )
    try:
        dres = _run_driver_pass(
            eng,
            specs_rb0,
            common_pref,
            max_conc=4,
            arrival_mode="logical_step",
            auto_promote_shared_prefix=False,
            use_live_vram_util=False,
            use_calibrated_amortization=False,
            use_cuda_graph=False,
            chunked_suffix_prefill_tokens=0,
            max_prefill_tokens_per_step=0,
            measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
            device=device,
        )
        emet = _extract_engine_cg_cow_pllm_metrics(eng)
        snap_peak = int(dres.get("cow_snapshot_bytes_peak", emet["cow_snapshot_bytes_peak"]))
        return {
            "cow_snapshot_bytes_peak": snap_peak,
            "cow_write_commits": int(dres.get("cow_write_commits", emet["cow_write_commits"])),
            "passed_zero_snapshot": bool(snap_peak == 0),
        }
    finally:
        if eng is not None:
            eng.close()
            eng = None


def _run_g1_rollback_case(
    *,
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: Sequence[torch.Tensor],
    proj_w: Sequence[Optional[torch.Tensor]],
    bname: str,
    pol: str,
    promote_during_spec: bool,
    hw_params: Dict[str, Any],
    c: int,
    p_phys: int,
    pref_len: int,
    suf_len: int,
    max_suf: int,
    pref_ids: Sequence[int],
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, Any]:
    """Run one 5-state rollback exactness audit in an isolated stack frame.

    When `promote_during_spec=True`, explicitly executes `eng.ttt_backend.promote_to_primal(1)`
    during the speculative branch (no `hasattr` silent bypass), asserts anchor promotion,
    and asserts exact rollback back to pre-promotion anchor + bit-identical logits.
    """
    eng: Optional[Qwen3DualPageEngine] = _build_r6_engine(
        model=model,
        base_cfg=base_cfg,
        conv_w=conv_w,
        proj_w=proj_w,
        backend=bname,
        promotion_policy=pol,
        cost_aware_mode="skirental",
        hw_params=hw_params,
        chunk_size=c,
        physical_page_size=p_phys,
        max_conc=4,
        num_prefixes=1,
        prefix_len=pref_len,
        max_suffix_len=max_suf,
        pool_chunks=16,
        device=device,
        dtype=dtype,
        fixed_merge_k=1,
        enable_rollback=True,
    )
    ckpt = None
    try:
        p_t = torch.tensor(pref_ids, device=device, dtype=torch.long)
        s_t = torch.tensor([200 + (j * 7) % 250 for j in range(suf_len)], device=device, dtype=torch.long)
        eng.attach_shared_prefix(
            ("g1_rb",),
            p_t,
            owner_req_id=0,
            force_materialize_anchor=(pol != "always_dual"),
            detach_owner=True,
        )
        eng.fork_request(0, 1)
        eng.prefill(s_t, req_id=1, force_dual=bool(promote_during_spec))

        pre_anchor_id: Optional[int] = None
        post_promo_anchor_id: Optional[int] = None
        restored_anchor_id: Optional[int] = None
        promoted_during_spec_flag = False

        if promote_during_spec:
            pre_anchor_id = int(eng.ttt_backend.get_anchor_id(1))

        # Capture 5-state checkpoint at t_ckpt
        ckpt = eng.capture_rollback_checkpoint(1)
        probe_toks = [42, 43, 44, 45]
        ref_logits_list: List[torch.Tensor] = []
        for tk in probe_toks:
            lg = eng.decode_step(torch.tensor([tk], device=device, dtype=torch.long), [1], use_cuda_graph=False)
            ref_logits_list.append(lg[0].detach().float().cpu())

        if promote_during_spec:
            # Restore to t_ckpt, run speculative Dual->Primal promotion via real promote_to_primal(1), then roll back!
            eng.restore_rollback_checkpoint(1, ckpt)
            eng.decode_step(torch.tensor([99], device=device, dtype=torch.long), [1], use_cuda_graph=False)
            post_promo_anchor_id = int(eng.ttt_backend.promote_to_primal(1))
            cur_after_promo = int(eng.ttt_backend.get_anchor_id(1))
            if post_promo_anchor_id == pre_anchor_id or cur_after_promo != post_promo_anchor_id:
                raise AssertionError(
                    f"dualpage_post_promo failed to promote during speculative branch: "
                    f"pre_anchor_id={pre_anchor_id}, post_promo_anchor_id={post_promo_anchor_id}, "
                    f"live_anchor_id={cur_after_promo}"
                )
            promoted_during_spec_flag = True
            eng.decode_step(torch.tensor([98], device=device, dtype=torch.long), [1], use_cuda_graph=False)

        # Restore checkpoint and replay exact same tokens
        eng.restore_rollback_checkpoint(1, ckpt)
        if promote_during_spec:
            restored_anchor_id = int(eng.ttt_backend.get_anchor_id(1))
            if restored_anchor_id != pre_anchor_id:
                raise AssertionError(
                    f"dualpage_post_promo rollback did not restore pre-promotion anchor: "
                    f"expected {pre_anchor_id}, got {restored_anchor_id}"
                )

        replay_logits_list: List[torch.Tensor] = []
        for tk in probe_toks:
            lg = eng.decode_step(torch.tensor([tk], device=device, dtype=torch.long), [1], use_cuda_graph=False)
            replay_logits_list.append(lg[0].detach().float().cpu())

        top1_matches = sum(
            int(torch.argmax(a).item() == torch.argmax(b).item())
            for a, b in zip(ref_logits_list, replay_logits_list)
        )
        max_diff = max(
            float((a - b).abs().max().item()) for a, b in zip(ref_logits_list, replay_logits_list)
        )

        eng.release_rollback_checkpoint(ckpt)
        ckpt = None
        eng.free_request(1)
        if hasattr(eng, "reset_serving_state"):
            eng.reset_serving_state()

        # Check zero refcount / snapshot leak after reset
        btel_after = eng.ttt_backend.get_telemetry() if hasattr(eng.ttt_backend, "get_telemetry") else {}
        leak_check = {
            "active_snapshots": int(btel_after.get("active_snapshots", 0) or 0),
            "active_rollback_checkpoints": int(btel_after.get("active_rollback_checkpoints", 0) or 0),
        }
        return {
            "steps_checked": len(probe_toks),
            "rollback_top1_match_rate": round(top1_matches / max(1, len(probe_toks)), 6),
            "rollback_max_logit_diff": round(max_diff, 8),
            "promoted_during_spec": bool(promoted_during_spec_flag),
            "pre_anchor_id": pre_anchor_id,
            "post_promo_anchor_id": post_promo_anchor_id,
            "restored_anchor_id": restored_anchor_id,
            "leak_check_after_reset": leak_check,
            "passed": bool(
                top1_matches == len(probe_toks)
                and max_diff == 0.0
                and (not promote_during_spec or (promoted_during_spec_flag and restored_anchor_id == pre_anchor_id))
                and leak_check["active_snapshots"] == 0
                and leak_check["active_rollback_checkpoints"] == 0
            ),
        }
    finally:
        if ckpt is not None and eng is not None:
            try:
                eng.release_rollback_checkpoint(ckpt)
            except Exception:
                pass
            ckpt = None
        if eng is not None:
            eng.close()
            eng = None


def run_stage_g1_correctness(
    args: argparse.Namespace,
    *,
    gpu_tag: str,
    device: torch.device,
    dtype: torch.dtype,
    out_dir: Path,
) -> Dict[str, Any]:
    """L4 G1 correctness gate: rb=0 zero snapshot, 5-state rollback, 5 aux kernels, GEMV vs cuBLAS."""
    stage_dir = ensure_dir(out_dir / "g1_correctness")
    hw_params = get_ncu_calibrated_hw_params(gpu_tag)
    kernel_report = _bench_aux_kernels_and_gemv_vs_cublas(
        device=device, dtype=dtype, synthetic=bool(args.synthetic)
    )
    _release_cuda_and_gc()

    model, base_cfg, conv_w, proj_w, _tok = load_shared_qwen3(
        args.model, device=device, dtype=dtype, synthetic=bool(args.synthetic)
    )
    rb0_results: Dict[str, Any] = {}
    rollback_results: Dict[str, Any] = {}
    try:
        c = 16 if args.synthetic else 1024
        p_phys = 16 if args.synthetic else 128
        pref_len = 32 if args.synthetic else 1024
        suf_len = c + (4 if args.synthetic else 16)
        max_suf = suf_len + 64

        # 1) rb=0 zero CoW snapshot audit across cow_pllm_fp32 and cow_rw_ttt_bf16
        pref_ids = [100 + (j % 250) for j in range(pref_len)]
        common_pref = {("g1_rb0",): pref_ids}
        specs_rb0 = [
            RequestSpec(
                req_id=i,
                prefix_key=("g1_rb0",),
                prompt_ids=pref_ids + [200 + ((i + 1) * 13 + j) % 250 for j in range(suf_len)],
                max_new_tokens=8 if args.synthetic else 16,
                arrival_step=0,
                rollback_at_step=None,
            )
            for i in range(4)
        ]
        for bname in ("cow_pllm_fp32", "cow_rw_ttt_bf16"):
            _release_cuda_and_gc()
            rb0_results[bname] = _run_g1_rb0_case(
                model=model,
                base_cfg=base_cfg,
                conv_w=conv_w,
                proj_w=proj_w,
                bname=bname,
                hw_params=hw_params,
                c=c,
                p_phys=p_phys,
                pref_len=pref_len,
                max_suf=max_suf,
                specs_rb0=specs_rb0,
                common_pref=common_pref,
                device=device,
                dtype=dtype,
            )
            _release_cuda_and_gc()

        # 2) 5-State Full Rollback Exactness Audit (DualPage dual, DualPage post-promo, CoW FP32, CoW BF16)
        rb_cases = [
            ("dualpage_dual", "dualpage", "always_dual", False),
            ("dualpage_post_promo", "dualpage", "fixed_k", True),
            ("cow_pllm_fp32", "cow_pllm_fp32", "always_primal", False),
            ("cow_rw_ttt_bf16", "cow_rw_ttt_bf16", "always_primal", False),
        ]
        for case_name, bname, pol, promote_during_spec in rb_cases:
            _release_cuda_and_gc()
            rollback_results[case_name] = _run_g1_rollback_case(
                model=model,
                base_cfg=base_cfg,
                conv_w=conv_w,
                proj_w=proj_w,
                bname=bname,
                pol=pol,
                promote_during_spec=promote_during_spec,
                hw_params=hw_params,
                c=c,
                p_phys=p_phys,
                pref_len=pref_len,
                suf_len=suf_len,
                max_suf=max_suf,
                pref_ids=pref_ids,
                device=device,
                dtype=dtype,
            )
            _release_cuda_and_gc()
    finally:
        release_model_obj(model)
        _release_cuda_and_gc()

    all_passed = (
        kernel_report["all_zero_spills"]
        and all(v["passed_zero_snapshot"] for v in rb0_results.values())
        and all(v["passed"] for v in rollback_results.values())
    )
    report = {
        "schema_version": SCHEMA_VERSION_R6,
        "timestamp_utc": utc_now_iso(),
        "gpu_tag": gpu_tag,
        "gpu_name": GPU_DISPLAY_NAMES.get(gpu_tag, gpu_tag),
        "synthetic": bool(args.synthetic),
        "all_passed": bool(all_passed),
        "rb0_zero_snapshot": rb0_results,
        "rollback_5state": rollback_results,
        "aux_kernels_and_gemv": kernel_report,
    }
    write_json(stage_dir / "g1_correctness_report.json", report)
    print(
        f"[R6:g1_correctness] all_passed={all_passed} max_n_spills={kernel_report['max_n_spills']} "
        f"recommend_cublas_fastpath={kernel_report['recommend_single_anchor_cublas_fastpath']}",
        flush=True,
    )
    return report


# ---------------------------------------------------------------------------
# Stage 3: G2 Bucketed Decode+Prefill CG Gate & L4 Empirical CU Calibrator
# ---------------------------------------------------------------------------


def _run_g2_phase1_graph_pool_and_pad_audit(
    *,
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: Sequence[torch.Tensor],
    proj_w: Sequence[Optional[torch.Tensor]],
    hw_params: Dict[str, Any],
    c: int,
    p_phys: int,
    pref_len: int,
    prefill_s: int,
    buckets: Sequence[int],
    max_conc: int,
    max_suf: int,
    synthetic: bool,
    single_anchor_fastpath: bool,
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, Any]:
    """G2 Phase 1 (isolated frame): shared graph pool, B=1/3/5/9 parity, 2000-step pad_slot audit, Prefill CG speedup."""
    eng: Optional[Qwen3DualPageEngine] = _build_r6_engine(
        model=model,
        base_cfg=base_cfg,
        conv_w=conv_w,
        proj_w=proj_w,
        backend="dualpage",
        promotion_policy="cost_aware",
        cost_aware_mode="skirental",
        hw_params=hw_params,
        chunk_size=c,
        physical_page_size=p_phys,
        max_conc=max_conc,
        num_prefixes=4,
        prefix_len=pref_len,
        max_suffix_len=max_suf,
        pool_chunks=48 if synthetic else 20,
        device=device,
        dtype=dtype,
        single_anchor_fastpath=single_anchor_fastpath,
    )
    cg_info: Dict[str, Any] = {}
    pad_audit: Dict[str, Any] = {}
    parity_by_b: Dict[str, Any] = {}
    prefill_speedup: Dict[str, Any] = {}
    tpot_b4_ms = 0.0
    try:
        cg_info = _capture_r6_graphs(
            eng,
            buckets=buckets,
            prefill_chunk_size=prefill_s,
            device=device,
            single_anchor_fastpath=single_anchor_fastpath,
        )
        # Attach two heterogeneous-length shared prefixes
        p1 = torch.tensor([100 + (j % 250) for j in range(pref_len)], device=device, dtype=torch.long)
        p2 = torch.tensor([150 + (j % 250) for j in range(max(16, pref_len // 2))], device=device, dtype=torch.long)
        eng.attach_shared_prefix(("g2_p1",), p1, owner_req_id=0, force_materialize_anchor=True, detach_owner=True)
        eng.attach_shared_prefix(("g2_p2",), p2, owner_req_id=1, force_materialize_anchor=True, detach_owner=True)

        # Register requests for B in {1, 3, 5, 9} (clamped to max_conc)
        pp = eng.ttt_backend.page_pool
        test_bs = [b for b in (1, 3, 5, 9) if b <= max_conc]
        active_rids = list(range(10, 10 + max(test_bs)))
        suf_tail_len = min(16, max(4, c // 4))
        for idx, rid in enumerate(active_rids):
            eng.fork_request(0 if idx % 2 == 0 else 1, rid)
            suf_toks = torch.tensor([200 + (rid * 11 + j) % 250 for j in range(c + suf_tail_len)], device=device, dtype=torch.long)
            eng.prefill(suf_toks, req_id=rid)

        # Greedy parity vs Eager for non-power-of-two batch sizes B in {1, 3, 5, 9}
        for b_val in test_bs:
            sub_rids = active_rids[:b_val]
            tok_in = torch.tensor([50 + i for i in range(b_val)], device=device, dtype=torch.long)
            ckpts = {r: eng.capture_rollback_checkpoint(r) for r in sub_rids}
            lg_eager = eng.decode_step(tok_in, sub_rids, use_cuda_graph=False).detach().float().cpu()
            for r, ck in ckpts.items():
                eng.restore_rollback_checkpoint(r, ck)
            lg_cg = eng.decode_step(tok_in, sub_rids, use_cuda_graph=(device.type == "cuda")).detach().float().cpu()
            for ck in ckpts.values():
                eng.release_rollback_checkpoint(ck)
            ckpts.clear()
            top1_eq = int((torch.argmax(lg_eager, dim=-1) == torch.argmax(lg_cg, dim=-1)).sum().item())
            parity_by_b[f"B{b_val}"] = {
                "top1_match_rate": round(top1_eq / float(b_val), 6),
                "max_logit_diff": round(float((lg_eager - lg_cg).abs().max().item()), 6),
            }

        # Snapshot committed physical page 0 right BEFORE 2000-step pad_slot audit (after prefill!)
        z_page0_before = pp.z_pages[:, 0].detach().clone()
        y_page0_before = pp.y_pages[:, 0].detach().clone()

        # 2000-step pad_slot dirty-write audit (reduced steps on CPU synthetic)
        n_pad_steps = 40 if synthetic else 2000
        restore_period = min(32, max(4, c // 2))
        b_pad_test = min(3, max_conc)
        pad_rids = active_rids[:b_pad_test]
        tok_pad = torch.tensor([60 + i for i in range(b_pad_test)], device=device, dtype=torch.long)
        ck_pad = {r: eng.capture_rollback_checkpoint(r) for r in pad_rids}
        for st_i in range(n_pad_steps):
            if st_i > 0 and st_i % restore_period == 0:
                for r, ck in ck_pad.items():
                    eng.restore_rollback_checkpoint(r, ck)
            eng.decode_step(tok_pad, pad_rids, use_cuda_graph=(device.type == "cuda"))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        for ck in ck_pad.values():
            eng.release_rollback_checkpoint(ck)
        ck_pad.clear()

        z_dirty = float((pp.z_pages[:, 0] - z_page0_before).abs().max().item())
        y_dirty = float((pp.y_pages[:, 0] - y_page0_before).abs().max().item())
        dummy_pid = int(getattr(pp, "dummy_pid", pp.pool_size))
        pad_pt_ok = bool((pp.page_table[pp.pad_slot] == dummy_pid).all().item())
        pad_cnt_ok = bool(
            int(pp.num_committed_pages[pp.pad_slot].item()) == 0
            and int(pp.chunk_pos[pp.pad_slot].item()) <= 1
        )
        pad_audit = {
            "steps_executed": n_pad_steps,
            "page0_z_max_diff": round(z_dirty, 8),
            "page0_y_max_diff": round(y_dirty, 8),
            "pad_slot_points_to_dummy_pid": pad_pt_ok,
            "pad_slot_counters_zero": pad_cnt_ok,
            "zero_dirty_write": bool(z_dirty == 0.0 and y_dirty == 0.0 and pad_pt_ok and pad_cnt_ok),
        }

        # Dedicated clean B<=4 CG TPOT benchmark (warmed up, zero checkpoint restores)
        b4_sz = min(4, len(active_rids))
        b4_rids = active_rids[:b4_sz]
        tok_b4 = torch.tensor([70 + i for i in range(b4_sz)], device=device, dtype=torch.long)
        ck_b4 = {r: eng.capture_rollback_checkpoint(r) for r in b4_rids}
        for _ in range(4):
            eng.decode_step(tok_b4, b4_rids, use_cuda_graph=(device.type == "cuda"))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        b4_times_ms: List[float] = []
        for _ in range(16 if synthetic else 32):
            t0_s = time.perf_counter()
            eng.decode_step(tok_b4, b4_rids, use_cuda_graph=(device.type == "cuda"))
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            b4_times_ms.append((time.perf_counter() - t0_s) * 1000.0)
        for r, ck in ck_b4.items():
            eng.restore_rollback_checkpoint(r, ck)
            eng.release_rollback_checkpoint(ck)
        ck_b4.clear()
        tpot_b4_ms = round(statistics.median(b4_times_ms) if b4_times_ms else 0.0, 4)

        # S=256 Prefill CG vs Eager speedup (including partial tail valid_s=16 < 256!)
        if hasattr(eng, "reset_serving_state"):
            eng.reset_serving_state()
        eng.attach_shared_prefix(("g2_pre",), p1, owner_req_id=0, force_materialize_anchor=True, detach_owner=True)
        eng.fork_request(0, 100)
        chunk_toks = torch.tensor([220 + (j % 200) for j in range(prefill_s)], device=device, dtype=torch.long)
        tail_toks = torch.tensor([220 + (j % 200) for j in range(min(16, prefill_s))], device=device, dtype=torch.long)

        def _time_prefill_chunk(toks_1d: torch.Tensor, use_cg: bool, n_reps: int = 5) -> float:
            times = []
            for _ in range(n_reps):
                if hasattr(eng, "reset_serving_state"):
                    eng.reset_serving_state()
                eng.attach_shared_prefix(("g2_pre",), p1, owner_req_id=0, force_materialize_anchor=True, detach_owner=True)
                eng.fork_request(0, 100)
                pkw: Dict[str, Any] = {"req_id": 100, "use_prefill_cuda_graph": bool(use_cg)}
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t0_p = time.perf_counter()
                eng.prefill_suffix_chunk(toks_1d, **pkw)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                times.append((time.perf_counter() - t0_p) * 1000.0)
            return round(statistics.median(times), 4)

        eager_256_ms = _time_prefill_chunk(chunk_toks, use_cg=False, n_reps=3 if synthetic else 5)
        cg_256_ms = _time_prefill_chunk(chunk_toks, use_cg=(device.type == "cuda"), n_reps=3 if synthetic else 5)
        cg_tail16_ms = _time_prefill_chunk(tail_toks, use_cg=(device.type == "cuda"), n_reps=3)
        prefill_speedup = {
            "chunk_tokens": prefill_s,
            "eager_chunk_ms": eager_256_ms,
            "cg_chunk_ms": cg_256_ms,
            "cg_tail16_ms": cg_tail16_ms,
            "speedup_x": round(eager_256_ms / max(1e-6, cg_256_ms), 3),
        }
        return {
            "cg_info": cg_info,
            "pad_audit": pad_audit,
            "parity_by_b": parity_by_b,
            "decode_b_le_4_cg_tpot_ms": tpot_b4_ms,
            "prefill_speedup": prefill_speedup,
        }
    finally:
        if eng is not None:
            eng.close()
            eng = None


def _run_g2_phase2_baseline_replay_check(
    *,
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: Sequence[torch.Tensor],
    proj_w: Sequence[Optional[torch.Tensor]],
    bl_name: str,
    gpu_tag: str,
    hw_params: Dict[str, Any],
    num_reqs: int,
    synthetic: bool,
    single_anchor_fastpath: bool,
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, Any]:
    """G2 Phase 2 (isolated frame): single baseline serving CG replay_frac gate."""
    bspec = B2_BASELINE_SPECS[bl_name]
    specs_cal, prefs_cal, meta_cal = build_b2_workload_specs(
        "Tree-Agent-Divergent",
        gpu_tag,
        qps=0.5,
        seed=42,
        num_reqs=num_reqs,
        synthetic=synthetic,
    )
    eng_b: Optional[Qwen3DualPageEngine] = _build_r6_engine(
        model=model,
        base_cfg=base_cfg,
        conv_w=conv_w,
        proj_w=proj_w,
        backend=str(bspec["backend"]),
        promotion_policy=str(bspec["promotion_policy"]),
        cost_aware_mode=str(bspec["cost_aware_mode"]),
        hw_params=hw_params,
        chunk_size=int(meta_cal["chunk_size"]),
        physical_page_size=int(meta_cal["physical_page_size"]),
        max_conc=int(meta_cal["max_conc"]),
        num_prefixes=int(meta_cal["n_prefixes"]),
        prefix_len=int(meta_cal["prefix_len"]),
        max_suffix_len=int(meta_cal["max_suffix_len"]),
        pool_chunks=int(meta_cal[bspec["pool_key"]]),
        device=device,
        dtype=dtype,
        auto_promote_shared_prefix=bool(bspec["auto_promote_shared_prefix"]),
        enable_vram_guard=bool(bspec["enable_vram_guard"]),
        enable_pool_fasttrack_guard=bool(bspec["enable_pool_fasttrack_guard"]),
        use_calibrated_amortization=bool(bspec["use_calibrated_amortization"]),
        single_anchor_fastpath=single_anchor_fastpath,
    )
    try:
        cap_b = _capture_r6_graphs(
            eng_b,
            buckets=meta_cal["cg_buckets"],
            prefill_chunk_size=16 if synthetic else 256,
            device=device,
            single_anchor_fastpath=single_anchor_fastpath,
        )
        t0_cal = time.perf_counter()
        dres_b = _run_driver_pass(
            eng_b,
            specs_cal,
            prefs_cal,
            max_conc=int(meta_cal["max_conc"]),
            arrival_mode="wall_clock",
            auto_promote_shared_prefix=bool(bspec["auto_promote_shared_prefix"]),
            use_live_vram_util=bool(bspec["use_live_vram_util"]),
            use_calibrated_amortization=bool(bspec["use_calibrated_amortization"]),
            use_cuda_graph=(device.type == "cuda"),
            use_prefill_cuda_graph=(device.type == "cuda"),
            chunked_suffix_prefill_tokens=16 if synthetic else 256,
            max_prefill_tokens_per_step=16 if synthetic else 256,
            measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
            device=device,
            smoke=synthetic,
            resolved_max_suffix_cap=int(meta_cal["resolved_max_suffix_cap"]),
            resolved_max_gen_cap=int(meta_cal["resolved_max_gen_cap"]),
        )
        wall_b = time.perf_counter() - t0_cal
        emet_b = _extract_engine_cg_cow_pllm_metrics(eng_b)
        rfrac = float(dres_b.get("cg_replay_frac", emet_b["cg_replay_frac"]) or 0.0)
        return {
            "num_reqs": int(num_reqs),
            "wall_s": round(wall_b, 3),
            "cg_replay_frac": round(rfrac, 6),
            "cg_graph_pool_vram_gib": cap_b["graph_pool_vram_gib"],
            "itl_p95_ms": round(float(dres_b.get("itl_p95_ms", 0.0) or 0.0), 3),
            "decode_step_tpot_p95_ms": round(float(dres_b.get("decode_step_tpot_p95_ms", 0.0) or 0.0), 3),
            "passed_replay_gate": bool(rfrac >= 0.90) if device.type == "cuda" else True,
        }
    finally:
        if eng_b is not None:
            eng_b.close()
            eng_b = None


def _run_g2_phase3_tree_agent_cu_calibrator(
    *,
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: Sequence[torch.Tensor],
    proj_w: Sequence[Optional[torch.Tensor]],
    gpu_tag: str,
    hw_params: Dict[str, Any],
    synthetic: bool,
    single_anchor_fastpath: bool,
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, Any]:
    """G2 Phase 3 (isolated frame): Tree-Agent-Divergent (n=100) dp_ca_skirental empirical CU calibrator."""
    n_req_cal = 12 if synthetic else 100
    return _run_g2_phase2_baseline_replay_check(
        model=model,
        base_cfg=base_cfg,
        conv_w=conv_w,
        proj_w=proj_w,
        bl_name="dp_ca_skirental",
        gpu_tag=gpu_tag,
        hw_params=hw_params,
        num_reqs=n_req_cal,
        synthetic=synthetic,
        single_anchor_fastpath=single_anchor_fastpath,
        device=device,
        dtype=dtype,
    )


def run_stage_g2_bucketed_cg(
    args: argparse.Namespace,
    *,
    gpu_tag: str,
    device: torch.device,
    dtype: torch.dtype,
    out_dir: Path,
) -> Dict[str, Any]:
    """L4 G2 gate: shared graph pool, pad_slot 2000-step audit, CG replay >= 0.90, Prefill CG speedup, CU calibrator."""
    stage_dir = ensure_dir(out_dir / "g2_bucketed_cg")
    hw_params = get_ncu_calibrated_hw_params(gpu_tag)
    model, base_cfg, conv_w, proj_w, _tok = load_shared_qwen3(
        args.model, device=device, dtype=dtype, synthetic=bool(args.synthetic)
    )
    try:
        c = 16 if args.synthetic else 1024
        p_phys = 16 if args.synthetic else 128
        pref_len = 32 if args.synthetic else 1024
        prefill_s = 16 if args.synthetic else 256
        buckets = (1, 2, 4, 8) if args.synthetic else ((1, 2, 4, 8, 16) if gpu_tag == "l4" else (1, 2, 4, 8, 16, 32))
        max_conc = max(buckets)
        max_suf = (128 if args.synthetic else 2336)

        # Phase 1: Shared graph pool + pad_slot 2000-step audit + B=1/3/5/9 parity + Prefill CG speedup
        _release_cuda_and_gc()
        p1_res = _run_g2_phase1_graph_pool_and_pad_audit(
            model=model,
            base_cfg=base_cfg,
            conv_w=conv_w,
            proj_w=proj_w,
            hw_params=hw_params,
            c=c,
            p_phys=p_phys,
            pref_len=pref_len,
            prefill_s=prefill_s,
            buckets=buckets,
            max_conc=max_conc,
            max_suf=max_suf,
            synthetic=bool(args.synthetic),
            single_anchor_fastpath=bool(args.single_anchor_fastpath),
            device=device,
            dtype=dtype,
        )
        _release_cuda_and_gc()

        cg_info = p1_res["cg_info"]
        pad_audit = p1_res["pad_audit"]
        parity_by_b = p1_res["parity_by_b"]
        tpot_b4_ms = float(p1_res["decode_b_le_4_cg_tpot_ms"])
        prefill_speedup = p1_res["prefill_speedup"]

        # Phase 3 (calibrator, dp_ca_skirental n=100) + Phase 2 (CoW baselines n=24), each in its own stack frame
        replay_checks: Dict[str, Any] = {}
        dp_cal = _run_g2_phase3_tree_agent_cu_calibrator(
            model=model,
            base_cfg=base_cfg,
            conv_w=conv_w,
            proj_w=proj_w,
            gpu_tag=gpu_tag,
            hw_params=hw_params,
            synthetic=bool(args.synthetic),
            single_anchor_fastpath=bool(args.single_anchor_fastpath),
            device=device,
            dtype=dtype,
        )
        replay_checks["dp_ca_skirental"] = dp_cal
        calibrator_wall_s = float(dp_cal["wall_s"])
        _release_cuda_and_gc()

        for bl_name in ("cow_pllm_fp32", "cow_rw_ttt_bf16"):
            replay_checks[bl_name] = _run_g2_phase2_baseline_replay_check(
                model=model,
                base_cfg=base_cfg,
                conv_w=conv_w,
                proj_w=proj_w,
                bl_name=bl_name,
                gpu_tag=gpu_tag,
                hw_params=hw_params,
                num_reqs=12 if args.synthetic else 24,
                synthetic=bool(args.synthetic),
                single_anchor_fastpath=bool(args.single_anchor_fastpath),
                device=device,
                dtype=dtype,
            )
            _release_cuda_and_gc()

        # Extrapolate total Option B v2.1 CU budget from empirical L4 Tree-Agent (n=100) calibration
        expected_ref_l4_s = 235.0 if not args.synthetic else 1.0
        scale_ratio = max(0.5, calibrator_wall_s / max(1e-3, expected_ref_l4_s)) if calibrator_wall_s > 0 else 1.0
        projected_baseline_cu = round(3.3670 + (45.7123 + 51.2525) * min(2.0, scale_ratio), 4)
        projected_hardcap_cu = round(projected_baseline_cu * 1.20, 4)
        trim_recommendation = (
            "KEEP_FULL_148_MATRIX"
            if projected_baseline_cu <= 103.0
            else "TRIM_CODE_AGENT_LONGFORK_TO_2_SEEDS (saves ~8.4 CU to stay <= 103.00 CU baseline / <= 124.00 CU hard cap)"
        )

        vram_pool_limit = 0.80 if gpu_tag == "l4" else 1.20
        gate_passed = (
            pad_audit.get("zero_dirty_write", False)
            and all(v["top1_match_rate"] == 1.0 for v in parity_by_b.values())
            and (cg_info.get("graph_pool_vram_gib", 0.0) < vram_pool_limit)
            and all(v["passed_replay_gate"] for v in replay_checks.values())
            and (device.type != "cuda" or tpot_b4_ms <= 50.0)
        )
        report = {
            "schema_version": SCHEMA_VERSION_R6,
            "timestamp_utc": utc_now_iso(),
            "gpu_tag": gpu_tag,
            "gpu_name": GPU_DISPLAY_NAMES.get(gpu_tag, gpu_tag),
            "synthetic": bool(args.synthetic),
            "gate_passed": bool(gate_passed),
            "cg_capture_info": cg_info,
            "graph_pool_vram_limit_gib": vram_pool_limit,
            "pad_slot_audit": pad_audit,
            "eager_parity_by_batch": parity_by_b,
            "decode_b_le_4_cg_tpot_ms": tpot_b4_ms,
            "prefill_s256_speedup": prefill_speedup,
            "serving_replay_checks": replay_checks,
            "cu_calibrator": {
                "tree_agent_n100_wall_s": round(calibrator_wall_s, 3),
                "empirical_scale_ratio": round(scale_ratio, 4),
                "projected_baseline_cu": projected_baseline_cu,
                "projected_hardcap_cu": projected_hardcap_cu,
                "budget_cap_cu": 103.00,
                "hard_stop_cap_cu": 124.00,
                "recommendation": trim_recommendation,
            },
            "n_spills": int(extract_kernel_spills(include_live_aux=True)["max_n_spills"]),
        }
        write_json(stage_dir / "g2_bucketed_cg_report.json", report)
        print(
            f"[R6:g2_bucketed_cg] gate_passed={gate_passed} pool={cg_info.get('graph_pool_vram_gib')}GiB "
            f"tpot_b<=4={tpot_b4_ms}ms prefill_x={prefill_speedup.get('speedup_x')} "
            f"proj_cu={projected_baseline_cu} ({trim_recommendation})",
            flush=True,
        )
        return report
    finally:
        release_model_obj(model)
        _release_cuda_and_gc()


# ---------------------------------------------------------------------------
# Stage 4: G3 / B-3 Controller Orthogonal Ablations, A3b, T1 A3a & Offline FP32 A3a
# ---------------------------------------------------------------------------


@torch.no_grad()
def _run_t1_bf16_1layer_a3a_sweep(
    *,
    gpu_tag: str,
    device: torch.device,
    out_dir: Path,
    synthetic: bool,
    seed: int = 42,
) -> Dict[str, Any]:
    """1-minute Track T1 (`b_w=2` BF16) 1-layer paired kernel A3a sweep (Option B v2.1 §2.4)."""
    from r5_ablations import AnchorDualModelParams, _make_dual_tensors, _measure_1layer_promo_ms, _time_cuda_trials

    hp = get_ncu_calibrated_hw_params(gpu_tag)
    d_ff = 128 if synthetic else 9728
    d_model = 64 if synthetic else 2560
    chunk_size = 16 if synthetic else 1024
    b_list = (1, 2, 4) if synthetic else (1, 4, 8, 16)
    l_list = (32, 64) if synthetic else (1024, 2048, 4096, 8192)
    l_rem_vals = (16, 64) if synthetic else (64, 256)

    paired_pts: List[Dict[str, Any]] = []
    if device.type == "cuda":
        w0_mat = torch.randn((d_model, d_ff), device=device, dtype=torch.bfloat16)
        w_target_mat = torch.randn((d_model, d_model), device=device, dtype=torch.bfloat16)
        promo_cache: Dict[int, float] = {}
        primal_cache: Dict[int, float] = {}
        for l_ctx in l_list:
            clear_cuda_memory()
            promo_cache[l_ctx] = _measure_1layer_promo_ms(
                context_len=l_ctx, chunk_size=chunk_size, d_ff=d_ff, d_model=d_model,
                device=device, warmup=2, iters=5, trials=3,
            )
        for b_sz in b_list:
            clear_cuda_memory()
            z_b = torch.randn((b_sz, d_ff), device=device, dtype=torch.bfloat16)
            w_list = [torch.randn((d_model, d_ff), device=device, dtype=torch.bfloat16) for _ in range(b_sz)]
            ptrs = torch.tensor([w.data_ptr() for w in w_list], device=device, dtype=torch.int64)
            sids = torch.arange(b_sz, device=device, dtype=torch.int32)
            # Track T1 BF16 primal reads full W_a (no separate W_0 read)
            p_lat = _time_cuda_trials(
                lambda: paged_primal_bf16_ptr_readout(z_b, ptrs, sids, d_model=d_model, out_dtype=torch.float32),
                warmup=4, iters_per_trial=10, n_trials=3,
            )
            primal_cache[b_sz] = float(p_lat["median_ms"])
            del w_list, z_b, ptrs, sids
            clear_cuda_memory()

        for b_sz in b_list:
            g_opts = (1,) if b_sz == 1 else (1, b_sz)
            for g_d in g_opts:
                for l_ctx in l_list:
                    td = _make_dual_tensors(
                        batch_size=b_sz,
                        context_len=l_ctx,
                        num_groups=g_d,
                        chunk_size=chunk_size,
                        d_ff=d_ff,
                        d_model=d_model,
                        page_size=128 if not synthetic else chunk_size,
                    )

                    def _call_dual_t1() -> torch.Tensor:
                        base_o = torch.matmul(td["z"], w0_mat.T).float()
                        u_f32 = flash_dual_ttt(
                            td["z"],
                            td["z_pages"],
                            td["y_pages"],
                            td["eta_pages"],
                            td["page_table"],
                            td["num_committed"],
                            td["slot_ids"],
                            slot_eta_table=td["slot_eta_table"],
                            subpages_per_chunk=td["subpages_per_chunk"],
                            split_t=td["split_t"],
                            partial_buf=td["partial_buf"],
                            out_buf=td["out_buf"],
                            out_dtype=torch.float32,
                        )
                        dual_o = torch.matmul(u_f32, w_target_mat.float())
                        return (base_o + dual_o).to(torch.bfloat16)

                    d_lat = _time_cuda_trials(_call_dual_t1, warmup=4, iters_per_trial=10, n_trials=3)
                    paired_pts.append(
                        {
                            "batch_size": b_sz,
                            "context_len": l_ctx,
                            "g_dual": g_d,
                            "g_primal": b_sz,
                            "d_ff": d_ff,
                            "d_model": d_model,
                            "dual_actual_ms": round(float(d_lat["median_ms"]), 5),
                            "primal_actual_ms": round(float(primal_cache[b_sz]), 5),
                            "promo_actual_ms": round(float(promo_cache[l_ctx]), 5),
                        }
                    )
                    del td
                    clear_cuda_memory()
        del w0_mat, w_target_mat
        clear_cuda_memory()
    else:
        # Pure-CPU synthetic fallback for offline plumbing check
        for b_sz in b_list:
            for g_d in ((1,) if b_sz == 1 else (1, b_sz)):
                for l_ctx in l_list:
                    dual_ms = 0.05 + 0.002 * b_sz * (l_ctx / float(chunk_size))
                    primal_ms = 0.08 + 0.008 * b_sz
                    promo_ms = 0.4 + 0.1 * (l_ctx / float(chunk_size))
                    paired_pts.append(
                        {
                            "batch_size": b_sz,
                            "context_len": l_ctx,
                            "g_dual": g_d,
                            "g_primal": b_sz,
                            "d_ff": d_ff,
                            "d_model": d_model,
                            "dual_actual_ms": round(dual_ms, 5),
                            "primal_actual_ms": round(primal_ms, 5),
                            "promo_actual_ms": round(promo_ms, 5),
                        }
                    )

    params = AnchorDualModelParams(
        bw_hbm_gbs=float(hp["bw_hbm_gbs"]),
        bw_l2_gbs=float(hp["bw_l2_gbs"]),
        rho_l2=float(hp["rho_l2"]),
        t_launch_ms=float(hp["t_launch_ms"]),
    )
    eval_res = evaluate_non_cancelling_noise_sweep(
        params,
        paired_pts,
        noise_magnitudes=(0.0, 0.05, 0.10, 0.20, 0.40),
        l_rem_values=l_rem_vals,
        n_monte_carlo=50,
        seed=seed,
        b_w=2,  # Track T1 BF16 width
        scale_promo_by_batch=True,
    )
    out = {
        "schema_version": SCHEMA_VERSION_R6,
        "timestamp_utc": utc_now_iso(),
        "gpu_tag": gpu_tag,
        "gpu_name": GPU_DISPLAY_NAMES.get(gpu_tag, gpu_tag),
        "track": "T1",
        "b_w": 2,
        "synthetic": bool(synthetic),
        "paired_points": paired_pts,
        "noise_eval": eval_res,
        "n_spills": int(extract_kernel_spills(include_live_aux=True)["max_n_spills"]),
    }
    write_json(out_dir / f"a3a_track_t1_bf16_{gpu_tag}.json", out)
    return out


def run_stage_controller(
    args: argparse.Namespace,
    *,
    stage_name: str,
    gpu_tag: str,
    device: torch.device,
    dtype: torch.dtype,
    out_dir: Path,
    budget: WallBudget,
) -> Dict[str, Any]:
    """Run G3 (L4) or B-3 (A100 / RTX PRO 6000 Blackwell) controller ablations + A3b + A3a."""
    stage_dir = ensure_dir(out_dir / stage_name)
    rec_path = stage_dir / f"{stage_name}_l1_records.jsonl"
    l2_path = stage_dir / f"{stage_name}_l2_requests.jsonl.gz"
    done_keys = load_completed_keys(rec_path, ("record_key",)) if args.resume else set()
    hw_params = get_ncu_calibrated_hw_params(gpu_tag)
    smoke_flag = bool(args.synthetic or args.allow_smoke)

    # Always generate 0-CU offline FP32 A3a recomputation report (0 CU cost, aligns #11 §2.4)
    a3a_offline_rep = recompute_r5_a3a_offline(
        out_path=stage_dir / "a3a_offline_fp32_recompute.json",
    )

    # Build ordered job list: (1) 8 fixed-pool policies, (2) #13-compliant MinFeas runs, (3) 5-point A3b sweep
    gp = W5_GPU_PARAMS[gpu_tag]
    fixed_ch = int(gp["fixed_pool_chunks"])
    jobs: List[Dict[str, Any]] = []
    for pol_name in W5_POLICY_ORDER:
        pspec = W5_POLICY_SPECS[pol_name]
        jobs.append(
            {
                "record_key": f"{stage_name}_{gpu_tag}_w5_{pol_name}_fixed{fixed_ch}ch",
                "sub_exp": "a2_v2_fixed_pool",
                "policy_name": pol_name,
                "pool_chunks": fixed_ch,
                "alpha_sr": 1.0,
                "expect_pool_exhaust": bool(pspec["expect_fixed_pool_exhaust"]),
            }
        )
    # #13 Guardrail #1 (L4: ONLY AutoPromo 27ch; NO wo_b2 27ch) & #2 (A100 64ch / Blackwell 179ch)
    for pol_name, mf_ch in W5_MINFEAS_POOLS_CHUNKS.get(gpu_tag, {}).items():
        jobs.append(
            {
                "record_key": f"{stage_name}_{gpu_tag}_w5_{pol_name}_minfeas{mf_ch}ch",
                "sub_exp": "a2_v2_minfeas",
                "policy_name": pol_name,
                "pool_chunks": int(mf_ch),
                "alpha_sr": 1.0,
                "expect_pool_exhaust": False,
            }
        )
    # 5-point A3b alpha_sr sweep at FULL same scale (Blackwell N=136, A100 N=54, L4 N=31!)
    for alpha in W5_A3B_ALPHA_GRID:
        jobs.append(
            {
                "record_key": f"{stage_name}_{gpu_tag}_a3b_alpha{alpha:.2f}_pool{fixed_ch}ch",
                "sub_exp": "a3b_alpha_sweep",
                "policy_name": "dp_ca_skirental",
                "pool_chunks": fixed_ch,
                "alpha_sr": float(alpha),
                "expect_pool_exhaust": False,
            }
        )

    sliced_jobs, slice_bounds = slice_jobs(jobs, args.batch_slice)
    breaker = DualPageCircuitBreaker(max_consecutive=3)
    written_records: List[Dict[str, Any]] = []

    model, base_cfg, conv_w, proj_w, _tok = load_shared_qwen3(
        args.model, device=device, dtype=dtype, synthetic=bool(args.synthetic)
    )
    try:
        def _run_controller_single_job(job: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
            rk = job["record_key"]
            pol_name = job["policy_name"]
            pspec = W5_POLICY_SPECS[pol_name]
            specs, common_prefixes, meta = build_w5_mixed_2guard_t1_specs(
                gpu_tag,
                seed=int(args.seed),
                synthetic=bool(args.synthetic),
                include_oracle_hint=bool(pspec["include_oracle_hint"]),
            )
            eng: Optional[Qwen3DualPageEngine] = None
            try:
                eng = _build_r6_engine(
                    model=model,
                    base_cfg=base_cfg,
                    conv_w=conv_w,
                    proj_w=proj_w,
                    backend=str(pspec["backend"]),
                    promotion_policy=str(pspec["promotion_policy"]),
                    cost_aware_mode=str(pspec["cost_aware_mode"]),
                    hw_params=hw_params,
                    chunk_size=int(meta["chunk_size"]),
                    physical_page_size=int(meta["physical_page_size"]),
                    max_conc=int(meta["max_conc"]),
                    num_prefixes=int(meta["n_prefixes"]),
                    prefix_len=int(meta["prefix_len"]),
                    max_suffix_len=int(meta["max_suffix_len"]),
                    pool_chunks=int(job["pool_chunks"]),
                    device=device,
                    dtype=dtype,
                    alpha_sr=float(job["alpha_sr"]),
                    fixed_merge_k=int(pspec["fixed_merge_k"]),
                    auto_promote_shared_prefix=bool(pspec["auto_promote_shared_prefix"]),
                    enable_crossover_guard=bool(pspec["enable_crossover_guard"]),
                    enable_vram_guard=bool(pspec["enable_vram_guard"]),
                    enable_pool_fasttrack_guard=bool(pspec["enable_pool_fasttrack_guard"]),
                    enable_amortization_guard=bool(pspec["enable_amortization_guard"]),
                    use_calibrated_amortization=bool(pspec["use_calibrated_amortization"]),
                    single_anchor_fastpath=bool(args.single_anchor_fastpath),
                )
                cap_info = _capture_r6_graphs(
                    eng,
                    buckets=meta["cg_buckets"],
                    prefill_chunk_size=0,  # w5 uses logical_step with single-pass Q-tiled prefill
                    device=device,
                    single_anchor_fastpath=bool(args.single_anchor_fastpath),
                )
                dres = _run_driver_pass(
                    eng,
                    specs,
                    common_prefixes,
                    max_conc=int(meta["max_conc"]),
                    arrival_mode="logical_step",
                    auto_promote_shared_prefix=bool(pspec["auto_promote_shared_prefix"]),
                    use_live_vram_util=bool(pspec["use_live_vram_util"]),
                    use_calibrated_amortization=bool(pspec["use_calibrated_amortization"]),
                    use_cuda_graph=(device.type == "cuda"),
                    use_prefill_cuda_graph=False,
                    chunked_suffix_prefill_tokens=0,
                    max_prefill_tokens_per_step=0,
                    measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                    device=device,
                    lazy_prefix_mount=True,
                    smoke=smoke_flag,
                    resolved_max_suffix_cap=int(meta["resolved_max_suffix_cap"]),
                    resolved_max_gen_cap=int(meta["resolved_max_gen_cap"]),
                    calibrate_t_promo_on_start=(
                        pol_name in ("dp_ca_skirental", "dp_ca_oracle", "dp_ca_wo_b1", "dp_ca_wo_b2")
                        and device.type == "cuda"
                    ),
                )
                emet = _extract_engine_cg_cow_pllm_metrics(eng)
                peak_gib = round(get_peak_vram_mb() / 1024.0, 4)
                rec = build_r6_l1_record(
                    record_key=rk,
                    stage=stage_name,
                    gpu_tag=gpu_tag,
                    smoke=smoke_flag,
                    config=eng.config,
                    concurrency_scale=int(meta["max_conc"]),
                    measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                    resolved_max_suffix_cap=int(meta["resolved_max_suffix_cap"]),
                    resolved_max_gen_cap=int(meta["resolved_max_gen_cap"]),
                    driver_res=dres,
                    eng_metrics=emet,
                    cg_capture_info=cap_info,
                    status="collected",
                    allow_smoke_validation=smoke_flag,
                    extra={
                        "sub_exp": job["sub_exp"],
                        "workload": "w5_mixed_2guard_t1",
                        "policy_name": pol_name,
                        "pool_chunks": int(job["pool_chunks"]),
                        "alpha_sr": float(job["alpha_sr"]),
                        "num_requests": int(meta["num_requests"]),
                        "completed_requests": int(dres.get("completed_requests", 0) or 0),
                        "peak_vram_gib": peak_gib,
                        "total_wall_ms": round(float(dres.get("total_wall_ms", 0.0) or 0.0), 3),
                        "achieved_tok_s": round(float(dres.get("throughput_tok_per_s", 0.0) or 0.0), 2),
                        "actual_path": extract_actual_path(eng),
                    },
                )
                l2_rows = _extract_l2_per_request_rows(
                    dres, record_key=rk, stage=stage_name, measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING
                )
                breaker.record_success()
                return rec, l2_rows
            except Exception as exc:
                is_pe = _is_pool_exhausted_error(exc)
                is_oom = is_oom_error(exc)
                if is_pe or is_oom:
                    st_str = "pool_exhausted" if is_pe else "oom"
                    exempt = bool(job["expect_pool_exhaust"] or pol_name == "cow_pllm_fp32")
                    breaker.record_failure(repr(exc), expected_exempt=exempt)
                    rec = build_r6_l1_record(
                        record_key=rk,
                        stage=stage_name,
                        gpu_tag=gpu_tag,
                        smoke=smoke_flag,
                        config=eng.config if eng is not None else base_cfg,
                        concurrency_scale=int(meta["max_conc"]),
                        measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                        resolved_max_suffix_cap=int(meta["resolved_max_suffix_cap"]),
                        resolved_max_gen_cap=int(meta["resolved_max_gen_cap"]),
                        status=st_str,
                        allow_smoke_validation=smoke_flag,
                        extra={
                            "sub_exp": job["sub_exp"],
                            "workload": "w5_mixed_2guard_t1",
                            "policy_name": pol_name,
                            "pool_chunks": int(job["pool_chunks"]),
                            "alpha_sr": float(job["alpha_sr"]),
                            "num_requests": int(meta["num_requests"]),
                            "completed_requests": 0,
                            "peak_vram_gib": round(get_peak_vram_mb() / 1024.0, 4),
                            "error_detail": str(exc)[:300],
                        },
                    )
                    return rec, []
                breaker.record_failure(repr(exc), expected_exempt=False)
                raise
            finally:
                if eng is not None:
                    eng.close()
                    eng = None

        for job in sliced_jobs:
            rk = job["record_key"]
            if (rk,) in done_keys:
                continue
            if budget.check_exhausted(reserve_s=20.0):
                break
            breaker.check()
            _release_cuda_and_gc()
            rec, l2_rows = _run_controller_single_job(job)
            _release_cuda_and_gc()
            append_jsonl(rec_path, rec)
            written_records.append(rec)
            done_keys.add((rk,))
            for l2_row in l2_rows:
                append_jsonl_gz(l2_path, l2_row)
    finally:
        release_model_obj(model)
        _release_cuda_and_gc()

    # Optional 1-min Track T1 (b_w=2 BF16) 1-layer paired kernel A3a sweep (always run on b3_controller unless skipped)
    t1_a3a_rep: Optional[Dict[str, Any]] = None
    if (stage_name == "b3_controller" or not args.skip_t1_a3a) and not args.skip_t1_a3a and not budget.check_exhausted(reserve_s=15.0):
        t1_a3a_rep = _run_t1_bf16_1layer_a3a_sweep(
            gpu_tag=gpu_tag,
            device=device,
            out_dir=stage_dir,
            synthetic=bool(args.synthetic),
            seed=int(args.seed),
        )

    # Load all accumulated L1 records for this stage to evaluate complete G3 / G4(b) gate criteria
    all_stage_recs: List[Dict[str, Any]] = []
    if rec_path.exists():
        for line in rec_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    all_stage_recs.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

    by_sub_pol = {(r.get("sub_exp"), r.get("policy_name")): r for r in all_stage_recs}
    dp_rec = by_sub_pol.get(("a2_v2_fixed_pool", "dp_ca_skirental"))
    ap_fixed = by_sub_pol.get(("a2_v2_fixed_pool", "dualpage_autopromo"))
    wob2_fixed = by_sub_pol.get(("a2_v2_fixed_pool", "dp_ca_wo_b2"))
    ap_mf = by_sub_pol.get(("a2_v2_minfeas", "dualpage_autopromo"))
    a3b_rows = sorted(
        [r for r in all_stage_recs if r.get("sub_exp") == "a3b_alpha_sweep" and r.get("status") == "collected"],
        key=lambda x: float(x.get("alpha_sr", 0.0)),
    )
    a3b_proms = [int(r.get("promotions", 0)) for r in a3b_rows]
    a3b_distinct = len(set(a3b_proms))
    a3b_mono = all(a3b_proms[i] >= a3b_proms[i + 1] for i in range(max(0, len(a3b_proms) - 1)))

    ctrl_gate: Dict[str, Any] = {
        "dp_ca_fixed_survived": bool(dp_rec and dp_rec.get("status") == "collected"),
        "autopromo_fixed_exhausted": bool(ap_fixed and ap_fixed.get("status") == "pool_exhausted"),
        "wo_b2_fixed_exhausted": bool(wob2_fixed and wob2_fixed.get("status") == "pool_exhausted"),
        "a3b_promotions_curve": a3b_proms,
        "a3b_distinct_levels": a3b_distinct,
        "a3b_monotone_nonincreasing": a3b_mono,
        "passed_a3b_ge_3_levels": bool(a3b_distinct >= 3 and a3b_mono),
    }
    if dp_rec and dp_rec.get("status") == "collected":
        five_counts = {
            "promotions": int(dp_rec["promotions"]),
            "guard_a_crossover_blocks": int(dp_rec["guard_a_crossover_blocks"]),
            "guard_a_skirental_blocks": int(dp_rec["guard_a_skirental_blocks"]),
            "guard_b_vram_blocks": int(dp_rec["guard_b_vram_blocks"]),
            "guard_b_pool_fasttracks": int(dp_rec["guard_b_pool_fasttracks"]),
        }
        us_limit = 20.0 if gpu_tag == "l4" else 15.0
        ctrl_gate["dp_ca_5_counts"] = five_counts
        ctrl_gate["all_5_counts_gt_0"] = all(v > 0 for v in five_counts.values())
        ctrl_gate["controller_total_us_per_step"] = float(dp_rec["controller_total_us_per_step"])
        ctrl_gate["passed_overhead_us"] = bool(float(dp_rec["controller_total_us_per_step"]) < us_limit)
        ctrl_gate["dp_ca_itl_p95_ms"] = float(dp_rec["itl_p95_ms"])
        ctrl_gate["dp_ca_decode_step_tpot_p95_ms"] = float(dp_rec["decode_step_tpot_p95_ms"])
        if ap_mf and ap_mf.get("status") == "collected":
            dp_pk = float(dp_rec.get("peak_vram_gib", 0.0) or 0.0)
            ap_pk = float(ap_mf.get("peak_vram_gib", 0.0) or 0.0)
            hbm_red = ((ap_pk - dp_pk) / ap_pk * 100.0) if ap_pk > 0.0 else 0.0
            dp_tpot = float(dp_rec["decode_step_tpot_p95_ms"])
            ap_tpot = float(ap_mf["decode_step_tpot_p95_ms"])
            tpot_red = ((ap_tpot - dp_tpot) / ap_tpot * 100.0) if ap_tpot > 0.0 else 0.0
            ctrl_gate["minfeas_hbm_reduction_pct"] = round(hbm_red, 3)
            ctrl_gate["passed_hbm_ge_5pct"] = bool(hbm_red >= 5.0)
            ctrl_gate["decode_step_tpot_p95_reduction_pct"] = round(tpot_red, 3)
            ctrl_gate["passed_decode_tpot_ge_3pct"] = bool(tpot_red >= 3.0)
            ctrl_gate["autopromo_minfeas_itl_p95_ms"] = float(ap_mf["itl_p95_ms"])

    batch_qc = print_batch_summary(stage_name, written_records, allow_smoke=smoke_flag)
    summary = {
        "schema_version": SCHEMA_VERSION_R6,
        "timestamp_utc": utc_now_iso(),
        "stage": stage_name,
        "gpu_tag": gpu_tag,
        "slice_bounds": list(slice_bounds),
        "newly_written": len(written_records),
        "controller_gate_check": ctrl_gate,
        "a3a_offline_fp32_summary": {
            g: {
                "status": v.get("status"),
                "old_oracle_dual_frac": v.get("old_unscaled_oracle_dual_frac"),
                "oracle_dual_frac": v.get("oracle_dual_frac"),
            }
            for g, v in a3a_offline_rep.get("gpus", {}).items()
        },
        "t1_bf16_a3a_oracle_dual_frac": (
            t1_a3a_rep["noise_eval"].get("oracle_dual_frac") if t1_a3a_rep is not None else None
        ),
        "batch_qc": batch_qc,
    }
    write_json(stage_dir / f"{stage_name}_summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Stage 5: B-0 Parity Rerun (Blackwell 4 min, Refresh Fig. 9(c))
# ---------------------------------------------------------------------------


def run_stage_b0_parity_rerun(
    args: argparse.Namespace,
    *,
    gpu_tag: str,
    device: torch.device,
    dtype: torch.dtype,
    out_dir: Path,
) -> Dict[str, Any]:
    """Blackwell B-0 (4 min): refresh Qwen3-4B parity_audit with dual TF + free metrics."""
    stage_dir = ensure_dir(out_dir / "b0_parity_rerun")
    model, base_cfg, conv_w, proj_w, _tok = load_shared_qwen3(
        args.model, device=device, dtype=dtype, synthetic=bool(args.synthetic)
    )
    try:
        chunk_size = 16 if args.synthetic else 1024
        audit_len = 64 if args.synthetic else 4096
        gen_steps = 8 if args.synthetic else 16
        rng = random.Random(int(args.seed))
        vocab_lim = min(1000, int(getattr(model.config, "vocab_size", 1000)) - 10)
        audit_ids = torch.tensor(
            [10 + rng.randint(0, max(16, vocab_lim)) for _ in range(audit_len)],
            dtype=torch.long,
        )
        rep = _run_layer_and_token_parity_probe(
            model,
            base_cfg,
            conv_w,
            proj_w,
            audit_ids=audit_ids,
            gen_steps=gen_steps,
            chunk_size=chunk_size,
            device=device,
            dtype=dtype,
        )
        rep["stage"] = "b0_parity_rerun"
        rep["gpu_tag"] = gpu_tag
        rep["gpu_name"] = GPU_DISPLAY_NAMES.get(gpu_tag, gpu_tag)
        rep["model"] = args.model
        write_json(stage_dir / "b0_parity_rerun_report.json", rep)
        print(
            f"[R6:b0_parity_rerun] diagnosis={rep['diagnosis']} "
            f"dp_vs_pllm_tf={rep['comparisons']['dualpage_vs_pllm_fp32']['teacher_forced_top1_match_rate']} "
            f"dp_vs_bf16_tf={rep['comparisons']['dualpage_vs_official_seq_bf16']['teacher_forced_top1_match_rate']}",
            flush=True,
        )
        return rep
    finally:
        release_model_obj(model)
        clear_cuda_memory()


# ---------------------------------------------------------------------------
# Stage 6: B-1 Head-to-Head (`r3_pllm_head2head.py` Subprocess-Isolated Driver)
# ---------------------------------------------------------------------------


def run_stage_b1_h2h(
    args: argparse.Namespace,
    *,
    gpu_tag: str,
    out_dir: Path,
) -> Dict[str, Any]:
    """Keep the isolated upstream, local CG, and local eager evidence separate."""
    import b1_checkpoint as b1

    if args.skip_upstream and args.skip_local:
        raise ValueError("B1 requires at least one of upstream or local")
    if not args.synthetic:
        b1.validate_model(args.model)
        if args.device not in (None, "cuda") or args.dtype != "bfloat16":
            raise ValueError("B1 requires real CUDA BF16 inference")
    preset = ("cpu_smoke" if args.synthetic else
              {"a100": "a100_b1", "g4": "blackwell_b1", "l4": "l4_gate"}[gpu_tag])
    base = [sys.executable, str(EXP_DIR / "r3_pllm_head2head.py"), "--model", args.model,
            "--preset", preset, "--gpu-tag", gpu_tag]
    if not args.resume:
        base.append("--no-resume")
    if not args.synthetic:
        base.extend(["--strict-b1", "--revision", b1.REVISION])
    all_modes = ["--prompt-modes", "disjoint,pc=0,pc=1,pc=2"]
    jobs = []
    if args.synthetic:
        flags = ["--synthetic", "--device", "cpu", *all_modes, "--pllm-dtypes", args.pllm_dtypes]
        if args.skip_upstream:
            flags.append("--skip-upstream")
        if args.skip_local:
            flags.append("--skip-local")
        jobs.append((out_dir / "b1_h2h", flags))
    else:
        if not args.skip_upstream:
            upstream = ["--skip-local", *all_modes, "--pllm-venv", args.pllm_venv,
                        "--pllm-repo-dir", args.pllm_repo_dir, "--pllm-extra", args.pllm_extra,
                        "--pllm-dtypes", args.pllm_dtypes]
            if args.install_upstream:
                upstream.append("--install-upstream")
            jobs.append((out_dir / "b1_upstream", upstream))
        if not args.skip_local:
            replay = out_dir / "b1_replay"
            local = ["--skip-upstream", "--local-backends", ",".join(b1.BACKENDS)]
            if gpu_tag == "l4":
                jobs.append((replay, [*local, "--prompt-modes", "pc=1", "--prompt-lens", "4096",
                                      "--batches", "2"]))
            elif gpu_tag == "g4":
                jobs.append((replay / "shared", [*local, "--prompt-modes", "pc=0,pc=1,pc=2"]))
                jobs.append((replay / "disjoint", ["--skip-upstream", "--local-enforce-eager",
                             "--local-backends", "cow_rw_ttt_bf16", "--prompt-modes", "disjoint",
                             "--prompt-lens", "8192", "--batches", "32"]))
            else:
                jobs.append((replay, [*local, *all_modes]))

    # A split invocation shares one wall-clock allowance across all children.
    budget = WallBudget(args.max_batch_seconds if args.max_batch_seconds > 0 else 480.0)
    results = []
    for directory, flags in jobs:
        if budget.check_exhausted(reserve_s=15.0):
            break
        command = [*base, *flags, "--out-dir", str(directory),
                   "--max-batch-seconds", str(budget.remaining_s())]
        print(f"[R6:b1_h2h] Launching isolated child for {directory.name}", flush=True)
        child = subprocess.run(command, check=False)
        results.append({"directory": str(directory.relative_to(out_dir)), "returncode": child.returncode})
        if child.returncode:
            break
        meta = directory / f"r3_pllm_head2head_meta_{preset}.json"
        if meta.is_file() and json.loads(meta.read_text())["budget_exhausted"]:
            budget.exhausted_flag = True
            break
    res = {
        "schema_version": SCHEMA_VERSION_R6,
        "timestamp_utc": utc_now_iso(),
        "stage": "b1_h2h",
        "gpu_tag": gpu_tag,
        "preset": preset,
        "children": results,
        "returncode": results[-1]["returncode"] if results else 0,
        "budget_exhausted": budget.exhausted_flag,
    }
    write_json(out_dir / "b1_h2h_launcher_summary.json", res)
    if res["returncode"]:
        raise RuntimeError(f"b1_h2h child failed: {results[-1]}")
    return res


# ---------------------------------------------------------------------------
# Stage 7: B-2 SLO Goodput Sweep (148 Symmetric Runs/GPU, True E2E `itl_ms`)
# ---------------------------------------------------------------------------


def run_stage_b2_slo_sweep(
    args: argparse.Namespace,
    *,
    gpu_tag: str,
    device: torch.device,
    dtype: torch.dtype,
    out_dir: Path,
    budget: WallBudget,
) -> Dict[str, Any]:
    """Run B-2 148-run symmetric SLO sweep with graph reuse via `engine.reset_serving_state()`."""
    stage_dir = ensure_dir(out_dir / "b2_slo_sweep")
    rec_path = stage_dir / f"b2_slo_l1_records_{gpu_tag}.jsonl"
    l2_path = stage_dir / f"b2_slo_l2_requests_{gpu_tag}.jsonl.gz"
    done_keys = load_completed_keys(rec_path, ("record_key",)) if args.resume else set()
    hw_params = get_ncu_calibrated_hw_params(gpu_tag)
    smoke_flag = bool(args.synthetic or args.allow_smoke)

    wl_filter = parse_str_list(args.workloads, []) if args.workloads else None
    bl_filter = parse_str_list(args.baselines, []) if args.baselines else None
    all_jobs = enumerate_b2_jobs(
        gpu_tag,
        workloads=wl_filter,
        baselines=bl_filter,
        code_first_qps=args.b2_code_first_qps,
        include_autopromo_same_pool_ref=True,
    )
    sliced_jobs, slice_bounds = slice_jobs(all_jobs, args.batch_slice)
    breaker = DualPageCircuitBreaker(max_consecutive=3)
    written_records: List[Dict[str, Any]] = []

    # Group contiguous jobs by (workload, baseline, pool_chunks) to capture CG ONCE & reuse across (QPS, seed)
    groups: List[Tuple[Tuple[str, str, int], List[Dict[str, Any]]]] = []
    for job in sliced_jobs:
        if (job["record_key"],) in done_keys:
            continue
        gkey = (job["workload"], job["baseline"], int(job["pool_chunks"]))
        if not groups or groups[-1][0] != gkey:
            groups.append((gkey, [job]))
        else:
            groups[-1][1].append(job)

    model, base_cfg, conv_w, proj_w, _tok = load_shared_qwen3(
        args.model, device=device, dtype=dtype, synthetic=bool(args.synthetic)
    )
    try:
        def _run_b2_engine_group(
            wl_name: str,
            bl_name: str,
            pool_ch: int,
            g_jobs: List[Dict[str, Any]],
        ) -> None:
            bspec = B2_BASELINE_SPECS[bl_name]
            wcfg = B2_WORKLOAD_CONFIGS[wl_name][gpu_tag]
            _, _, sample_meta = build_b2_workload_specs(
                wl_name,
                gpu_tag,
                qps=g_jobs[0]["qps"],
                seed=g_jobs[0]["seed"],
                num_reqs=12 if args.synthetic else 100,
                synthetic=bool(args.synthetic),
            )
            eng: Optional[Qwen3DualPageEngine] = None
            cap_info: Dict[str, Any] = {}
            init_oom_exc: Optional[Exception] = None
            try:
                eng = _build_r6_engine(
                    model=model,
                    base_cfg=base_cfg,
                    conv_w=conv_w,
                    proj_w=proj_w,
                    backend=str(bspec["backend"]),
                    promotion_policy=str(bspec["promotion_policy"]),
                    cost_aware_mode=str(bspec["cost_aware_mode"]),
                    hw_params=hw_params,
                    chunk_size=int(sample_meta["chunk_size"]),
                    physical_page_size=int(sample_meta["physical_page_size"]),
                    max_conc=int(sample_meta["max_conc"]),
                    num_prefixes=int(sample_meta["n_prefixes"]),
                    prefix_len=int(sample_meta["prefix_len"]),
                    max_suffix_len=int(sample_meta["max_suffix_len"]),
                    pool_chunks=int(pool_ch),
                    device=device,
                    dtype=dtype,
                    auto_promote_shared_prefix=bool(bspec["auto_promote_shared_prefix"]),
                    enable_vram_guard=bool(bspec["enable_vram_guard"]),
                    enable_pool_fasttrack_guard=bool(bspec["enable_pool_fasttrack_guard"]),
                    use_calibrated_amortization=bool(bspec["use_calibrated_amortization"]),
                    single_anchor_fastpath=bool(args.single_anchor_fastpath),
                )
                cap_info = _capture_r6_graphs(
                    eng,
                    buckets=sample_meta["cg_buckets"],
                    prefill_chunk_size=16 if args.synthetic else 256,
                    device=device,
                    single_anchor_fastpath=bool(args.single_anchor_fastpath),
                )
            except Exception as exc:
                if is_oom_error(exc):
                    init_oom_exc = exc
                else:
                    if eng is not None:
                        eng.close()
                        eng = None
                    raise

            try:
                for j_idx, job in enumerate(g_jobs):
                    if budget.check_exhausted(reserve_s=20.0):
                        break
                    breaker.check()
                    rk = job["record_key"]
                    specs, common_prefixes, meta = build_b2_workload_specs(
                        wl_name,
                        gpu_tag,
                        qps=float(job["qps"]),
                        seed=int(job["seed"]),
                        num_reqs=12 if args.synthetic else 100,
                        synthetic=bool(args.synthetic),
                    )
                    if init_oom_exc is not None:
                        breaker.record_failure(repr(init_oom_exc), expected_exempt=bool(job["expected_oom_allowed"]))
                        rec = build_r6_l1_record(
                            record_key=rk,
                            stage="b2_slo_sweep",
                            gpu_tag=gpu_tag,
                            smoke=smoke_flag,
                            config=eng.config if eng is not None else base_cfg,
                            concurrency_scale=int(meta["max_conc"]),
                            measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                            resolved_max_suffix_cap=int(meta["resolved_max_suffix_cap"]),
                            resolved_max_gen_cap=int(meta["resolved_max_gen_cap"]),
                            status="oom",
                            allow_smoke_validation=smoke_flag,
                            extra={
                                "workload": wl_name,
                                "baseline": bl_name,
                                "pool_chunks": int(pool_ch),
                                "pool_regime": job["pool_regime"],
                                "qps": float(job["qps"]),
                                "seed": int(job["seed"]),
                                "primary_slo": wcfg["primary_slo"],
                                "goodput_slo1": 0.0,
                                "goodput_slo2": 0.0,
                                "slo1_attainment": 0.0,
                                "slo2_attainment": 0.0,
                                "expected_oom_allowed": bool(job["expected_oom_allowed"]),
                                "error_detail": str(init_oom_exc)[:300],
                            },
                        )
                        append_jsonl(rec_path, rec)
                        written_records.append(rec)
                        done_keys.add((rk,))
                        continue

                    assert eng is not None
                    if j_idx > 0 and hasattr(eng, "reset_serving_state"):
                        eng.reset_serving_state()

                    try:
                        dres = _run_driver_pass(
                            eng,
                            specs,
                            common_prefixes,
                            max_conc=int(meta["max_conc"]),
                            arrival_mode="wall_clock",
                            auto_promote_shared_prefix=bool(bspec["auto_promote_shared_prefix"]),
                            use_live_vram_util=bool(bspec["use_live_vram_util"]),
                            use_calibrated_amortization=bool(bspec["use_calibrated_amortization"]),
                            use_cuda_graph=(device.type == "cuda"),
                            use_prefill_cuda_graph=(device.type == "cuda"),
                            chunked_suffix_prefill_tokens=16 if args.synthetic else 256,
                            max_prefill_tokens_per_step=16 if args.synthetic else 256,
                            measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                            device=device,
                            lazy_prefix_mount=True,
                            smoke=smoke_flag,
                            resolved_max_suffix_cap=int(meta["resolved_max_suffix_cap"]),
                            resolved_max_gen_cap=int(meta["resolved_max_gen_cap"]),
                            calibrate_t_promo_on_start=(bl_name == "dp_ca_skirental" and j_idx == 0 and device.type == "cuda"),
                        )
                        emet = _extract_engine_cg_cow_pllm_metrics(eng)
                        slo_tiers_res = dres.get("slo_tiers") or {}
                        slo1_info = slo_tiers_res.get("SLO1") or {}
                        slo2_info = slo_tiers_res.get("SLO2") or {}
                        slo1_att = float(
                            slo1_info.get("joint_slo_attainment_p95", dres.get("joint_slo_attainment_p95", 0.0)) or 0.0
                        )
                        slo2_att = float(
                            slo2_info.get("joint_slo_attainment_p95", slo1_att) or 0.0
                        )
                        slo1_gp = float(
                            slo1_info.get("goodput_req_per_s_p95", float(job["qps"]) * slo1_att) or 0.0
                        )
                        slo2_gp = float(
                            slo2_info.get("goodput_req_per_s_p95", float(job["qps"]) * slo2_att) or 0.0
                        )
                        rec = build_r6_l1_record(
                            record_key=rk,
                            stage="b2_slo_sweep",
                            gpu_tag=gpu_tag,
                            smoke=smoke_flag,
                            config=eng.config,
                            concurrency_scale=int(meta["max_conc"]),
                            measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                            resolved_max_suffix_cap=int(meta["resolved_max_suffix_cap"]),
                            resolved_max_gen_cap=int(meta["resolved_max_gen_cap"]),
                            driver_res=dres,
                            eng_metrics=emet,
                            cg_capture_info=cap_info,
                            status="collected",
                            allow_smoke_validation=smoke_flag,
                            extra={
                                "workload": wl_name,
                                "baseline": bl_name,
                                "pool_chunks": int(pool_ch),
                                "pool_regime": job["pool_regime"],
                                "qps": float(job["qps"]),
                                "seed": int(job["seed"]),
                                "num_requests": int(meta["num_requests"]),
                                "completed_requests": int(dres.get("completed_requests", 0) or 0),
                                "primary_slo": wcfg["primary_slo"],
                                "slo1_attainment": round(slo1_att, 6),
                                "slo2_attainment": round(slo2_att, 6),
                                "goodput_slo1": round(slo1_gp, 6),
                                "goodput_slo2": round(slo2_gp, 6),
                                "slo_tiers": slo_tiers_res,
                                "ttft_p50_ms": round(float(dres.get("ttft_p50_ms", 0.0) or 0.0), 4),
                                "ttft_p95_ms": round(float(dres.get("ttft_p95_ms", 0.0) or 0.0), 4),
                                "achieved_tok_s": round(float(dres.get("throughput_tok_per_s", 0.0) or 0.0), 2),
                                "total_wall_ms": round(float(dres.get("total_wall_ms", 0.0) or 0.0), 3),
                                "peak_vram_gib": round(get_peak_vram_mb() / 1024.0, 4),
                                "actual_path": extract_actual_path(eng),
                            },
                        )
                        append_jsonl(rec_path, rec)
                        written_records.append(rec)
                        done_keys.add((rk,))
                        for l2_row in _extract_l2_per_request_rows(
                            dres, record_key=rk, stage="b2_slo_sweep", measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING
                        ):
                            append_jsonl_gz(l2_path, l2_row)
                        breaker.record_success()
                    except Exception as exc:
                        is_oom = is_oom_error(exc)
                        is_pe = _is_pool_exhausted_error(exc)
                        if is_oom or is_pe:
                            st_str = "oom" if is_oom else "pool_exhausted"
                            exempt = bool(
                                (is_oom and job["expected_oom_allowed"])
                                or (is_pe and job["expect_pool_exhaust"])
                            )
                            breaker.record_failure(repr(exc), expected_exempt=exempt)
                            rec = build_r6_l1_record(
                                record_key=rk,
                                stage="b2_slo_sweep",
                                gpu_tag=gpu_tag,
                                smoke=smoke_flag,
                                config=eng.config,
                                concurrency_scale=int(meta["max_conc"]),
                                measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                                resolved_max_suffix_cap=int(meta["resolved_max_suffix_cap"]),
                                resolved_max_gen_cap=int(meta["resolved_max_gen_cap"]),
                                status=st_str,
                                allow_smoke_validation=smoke_flag,
                                extra={
                                    "workload": wl_name,
                                    "baseline": bl_name,
                                    "pool_chunks": int(pool_ch),
                                    "pool_regime": job["pool_regime"],
                                    "qps": float(job["qps"]),
                                    "seed": int(job["seed"]),
                                    "primary_slo": wcfg["primary_slo"],
                                    "slo1_attainment": 0.0,
                                    "slo2_attainment": 0.0,
                                    "goodput_slo1": 0.0,
                                    "goodput_slo2": 0.0,
                                    "expected_oom_allowed": bool(job["expected_oom_allowed"]),
                                    "error_detail": str(exc)[:300],
                                },
                            )
                            append_jsonl(rec_path, rec)
                            written_records.append(rec)
                            done_keys.add((rk,))
                            if hasattr(eng, "reset_serving_state"):
                                eng.reset_serving_state()
                        else:
                            breaker.record_failure(repr(exc), expected_exempt=False)
                            raise
            finally:
                if eng is not None:
                    eng.close()
                    eng = None

        for (wl_name, bl_name, pool_ch), g_jobs in groups:
            if budget.check_exhausted(reserve_s=25.0):
                break
            breaker.check()
            _release_cuda_and_gc()
            _run_b2_engine_group(wl_name, bl_name, pool_ch, g_jobs)
            _release_cuda_and_gc()
    finally:
        release_model_obj(model)
        _release_cuda_and_gc()

    batch_qc = print_batch_summary("b2_slo_sweep", written_records, allow_smoke=smoke_flag)
    summary = {
        "schema_version": SCHEMA_VERSION_R6,
        "timestamp_utc": utc_now_iso(),
        "stage": "b2_slo_sweep",
        "gpu_tag": gpu_tag,
        "total_jobs_in_matrix": len(all_jobs),
        "slice_bounds": list(slice_bounds),
        "newly_written": len(written_records),
        "circuit_breaker_tripped": breaker.tripped,
        "batch_qc": batch_qc,
    }
    write_json(stage_dir / f"b2_slo_summary_{gpu_tag}.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Stage 8: B-4 Isolated CG NVML Energy + Online 5-State Rollback Serving
# ---------------------------------------------------------------------------


def run_stage_b4_nvml_and_rollback(
    args: argparse.Namespace,
    *,
    gpu_tag: str,
    device: torch.device,
    dtype: torch.dtype,
    out_dir: Path,
    budget: WallBudget,
) -> Dict[str, Any]:
    """Run strictly isolated `hw_counter` CG NVML energy audit + online 5-state rollback serving."""
    stage_dir = ensure_dir(out_dir / "b4_nvml_and_rollback")
    rec_path = stage_dir / f"b4_l1_records_{gpu_tag}.jsonl"
    l2_path = stage_dir / f"b4_l2_requests_{gpu_tag}.jsonl.gz"
    done_keys = load_completed_keys(rec_path, ("record_key",)) if args.resume else set()
    hw_params = get_ncu_calibrated_hw_params(gpu_tag)
    smoke_flag = bool(args.synthetic or args.allow_smoke)

    # Representative QPS from Tree-Agent-Divergent for clean_timing vs hw_counter NVML overhead audit
    rep_qps = 1.0 if gpu_tag == "a100" else (2.0 if gpu_tag == "g4" else 0.5)
    b4_baselines = ("dp_ca_skirental", "dualpage_autopromo", "cow_pllm_fp32", "cow_rw_ttt_bf16")
    written_records: List[Dict[str, Any]] = []

    model, base_cfg, conv_w, proj_w, _tok = load_shared_qwen3(
        args.model, device=device, dtype=dtype, synthetic=bool(args.synthetic)
    )
    try:
        def _run_b4_nvml_single_baseline(bl_name: str, rk_clean: str, rk_hw: str) -> None:
            bspec = B2_BASELINE_SPECS[bl_name]
            specs, common_prefixes, meta = build_b2_workload_specs(
                "Tree-Agent-Divergent",
                gpu_tag,
                qps=rep_qps,
                seed=42,
                num_reqs=12 if args.synthetic else 60,
                synthetic=bool(args.synthetic),
            )
            eng: Optional[Qwen3DualPageEngine] = _build_r6_engine(
                model=model,
                base_cfg=base_cfg,
                conv_w=conv_w,
                proj_w=proj_w,
                backend=str(bspec["backend"]),
                promotion_policy=str(bspec["promotion_policy"]),
                cost_aware_mode=str(bspec["cost_aware_mode"]),
                hw_params=hw_params,
                chunk_size=int(meta["chunk_size"]),
                physical_page_size=int(meta["physical_page_size"]),
                max_conc=int(meta["max_conc"]),
                num_prefixes=int(meta["n_prefixes"]),
                prefix_len=int(meta["prefix_len"]),
                max_suffix_len=int(meta["max_suffix_len"]),
                pool_chunks=int(meta[bspec["pool_key"]]),
                device=device,
                dtype=dtype,
                auto_promote_shared_prefix=bool(bspec["auto_promote_shared_prefix"]),
                enable_vram_guard=bool(bspec["enable_vram_guard"]),
                enable_pool_fasttrack_guard=bool(bspec["enable_pool_fasttrack_guard"]),
                use_calibrated_amortization=bool(bspec["use_calibrated_amortization"]),
                single_anchor_fastpath=bool(args.single_anchor_fastpath),
            )
            try:
                cap_info = _capture_r6_graphs(
                    eng,
                    buckets=meta["cg_buckets"],
                    prefill_chunk_size=16 if args.synthetic else 256,
                    device=device,
                    single_anchor_fastpath=bool(args.single_anchor_fastpath),
                )
                # 1) Clean timing reference (NO NVML attached)
                dres_clean = _run_driver_pass(
                    eng,
                    specs,
                    common_prefixes,
                    max_conc=int(meta["max_conc"]),
                    arrival_mode="wall_clock",
                    auto_promote_shared_prefix=bool(bspec["auto_promote_shared_prefix"]),
                    use_live_vram_util=bool(bspec["use_live_vram_util"]),
                    use_calibrated_amortization=bool(bspec["use_calibrated_amortization"]),
                    use_cuda_graph=(device.type == "cuda"),
                    use_prefill_cuda_graph=(device.type == "cuda"),
                    chunked_suffix_prefill_tokens=16 if args.synthetic else 256,
                    max_prefill_tokens_per_step=16 if args.synthetic else 256,
                    measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                    device=device,
                    nvml_mon=None,
                    smoke=smoke_flag,
                    resolved_max_suffix_cap=int(meta["resolved_max_suffix_cap"]),
                    resolved_max_gen_cap=int(meta["resolved_max_gen_cap"]),
                )
                emet_clean = _extract_engine_cg_cow_pllm_metrics(eng)
                clean_wall_ms = float(dres_clean.get("total_wall_ms", 0.0) or 0.0)
                if (rk_clean,) not in done_keys:
                    rec_c = build_r6_l1_record(
                        record_key=rk_clean,
                        stage="b4_nvml_and_rollback",
                        gpu_tag=gpu_tag,
                        smoke=smoke_flag,
                        config=eng.config,
                        concurrency_scale=int(meta["max_conc"]),
                        measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                        resolved_max_suffix_cap=int(meta["resolved_max_suffix_cap"]),
                        resolved_max_gen_cap=int(meta["resolved_max_gen_cap"]),
                        driver_res=dres_clean,
                        eng_metrics=emet_clean,
                        cg_capture_info=cap_info,
                        nvml_overhead_ratio=None,
                        status="collected",
                        allow_smoke_validation=smoke_flag,
                        extra={
                            "sub_exp": "b4_nvml_clean_ref",
                            "baseline": bl_name,
                            "qps": rep_qps,
                            "total_wall_ms": round(clean_wall_ms, 3),
                            "total_generated_tokens": int(dres_clean.get("total_generated_tokens", 0) or 0),
                        },
                    )
                    append_jsonl(rec_path, rec_c)
                    written_records.append(rec_c)
                    done_keys.add((rk_clean,))

                # 2) Isolated hw_counter NVML pass (reusing same captured CG pool after clean reset)
                if hasattr(eng, "reset_serving_state"):
                    eng.reset_serving_state()
                nvml_mon = NVMLTimelineMonitor(device_index=0, poll_interval_s=0.05)
                nvml_ok = bool(nvml_mon.init()) if device.type == "cuda" else False
                try:
                    dres_hw = _run_driver_pass(
                        eng,
                        specs,
                        common_prefixes,
                        max_conc=int(meta["max_conc"]),
                        arrival_mode="wall_clock",
                        auto_promote_shared_prefix=bool(bspec["auto_promote_shared_prefix"]),
                        use_live_vram_util=bool(bspec["use_live_vram_util"]),
                        use_calibrated_amortization=bool(bspec["use_calibrated_amortization"]),
                        use_cuda_graph=(device.type == "cuda"),
                        use_prefill_cuda_graph=(device.type == "cuda"),
                        chunked_suffix_prefill_tokens=16 if args.synthetic else 256,
                        max_prefill_tokens_per_step=16 if args.synthetic else 256,
                        measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                        device=device,
                        nvml_mon=nvml_mon if nvml_ok else None,
                        smoke=smoke_flag,
                        resolved_max_suffix_cap=int(meta["resolved_max_suffix_cap"]),
                        resolved_max_gen_cap=int(meta["resolved_max_gen_cap"]),
                    )
                    emet_hw = _extract_engine_cg_cow_pllm_metrics(eng)
                    hw_wall_ms = float(dres_hw.get("total_wall_ms", 0.0) or 0.0)
                    ov_ratio = compute_nvml_overhead_ratio(clean_wall_ms, hw_wall_ms) if clean_wall_ms > 0 else 1.0
                    e_sum = integrate_nvml_energy_j(nvml_mon.samples) if nvml_ok else {"valid": False, "total_energy_j": None, "power_w_mean": None}
                finally:
                    nvml_mon.shutdown()
                gen_toks = int(dres_hw.get("total_generated_tokens", 0) or 0)
                j_per_tok = (
                    compute_joules_per_token(float(e_sum["total_energy_j"]), gen_toks)
                    if e_sum.get("valid") and gen_toks > 0
                    else None
                )
                hw_status = "collected" if (e_sum.get("valid") or device.type != "cuda") else "not_collected"
                if (rk_hw,) not in done_keys:
                    rec_h = build_r6_l1_record(
                        record_key=rk_hw,
                        stage="b4_nvml_and_rollback",
                        gpu_tag=gpu_tag,
                        smoke=smoke_flag,
                        config=eng.config,
                        concurrency_scale=int(meta["max_conc"]),
                        measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                        resolved_max_suffix_cap=int(meta["resolved_max_suffix_cap"]),
                        resolved_max_gen_cap=int(meta["resolved_max_gen_cap"]),
                        driver_res=dres_hw,
                        eng_metrics=emet_hw,
                        cg_capture_info=cap_info,
                        nvml_overhead_ratio=ov_ratio,
                        status=hw_status,
                        allow_smoke_validation=smoke_flag,
                        extra={
                            "sub_exp": "b4_nvml_hw_counter",
                            "baseline": bl_name,
                            "qps": rep_qps,
                            "total_wall_ms": round(hw_wall_ms, 3),
                            "total_generated_tokens": gen_toks,
                            "total_energy_j": e_sum.get("total_energy_j"),
                            "power_w_mean": e_sum.get("power_w_mean"),
                            "joules_per_generated_token": j_per_tok,
                        },
                    )
                    append_jsonl(rec_path, rec_h)
                    written_records.append(rec_h)
                    done_keys.add((rk_hw,))
            finally:
                if eng is not None:
                    eng.close()
                    eng = None

        def _run_b4_rollback_single_baseline(bl_name: str, rk_rb: str) -> None:
            bspec = B2_BASELINE_SPECS[bl_name]
            specs_rb, prefs_rb, meta_rb = build_b2_workload_specs(
                "Tree-Agent-Divergent",
                gpu_tag,
                qps=rep_qps,
                seed=777,
                num_reqs=10 if args.synthetic else 32,
                synthetic=bool(args.synthetic),
            )
            rb_steps = 2 if args.synthetic else 4
            rb_specs_injected: List[RequestSpec] = []
            for idx, sp in enumerate(specs_rb):
                if idx % 2 == 0 and sp.max_new_tokens >= (rb_steps + 4):
                    rb_at = max(rb_steps + 2, sp.max_new_tokens // 2)
                    rb_specs_injected.append(
                        dataclasses.replace(sp, rollback_at_step=rb_at, rollback_steps=rb_steps)
                    )
                else:
                    rb_specs_injected.append(sp)

            eng: Optional[Qwen3DualPageEngine] = _build_r6_engine(
                model=model,
                base_cfg=base_cfg,
                conv_w=conv_w,
                proj_w=proj_w,
                backend=str(bspec["backend"]),
                promotion_policy=str(bspec["promotion_policy"]),
                cost_aware_mode=str(bspec["cost_aware_mode"]),
                hw_params=hw_params,
                chunk_size=int(meta_rb["chunk_size"]),
                physical_page_size=int(meta_rb["physical_page_size"]),
                max_conc=int(meta_rb["max_conc"]),
                num_prefixes=int(meta_rb["n_prefixes"]),
                prefix_len=int(meta_rb["prefix_len"]),
                max_suffix_len=int(meta_rb["max_suffix_len"]),
                pool_chunks=int(meta_rb[bspec["pool_key"]]),
                device=device,
                dtype=dtype,
                auto_promote_shared_prefix=bool(bspec["auto_promote_shared_prefix"]),
                enable_vram_guard=bool(bspec["enable_vram_guard"]),
                enable_pool_fasttrack_guard=bool(bspec["enable_pool_fasttrack_guard"]),
                use_calibrated_amortization=bool(bspec["use_calibrated_amortization"]),
                enable_rollback=True,
                single_anchor_fastpath=bool(args.single_anchor_fastpath),
            )
            ck_p = None
            try:
                cap_info = _capture_r6_graphs(
                    eng,
                    buckets=meta_rb["cg_buckets"],
                    prefill_chunk_size=16 if args.synthetic else 256,
                    device=device,
                    single_anchor_fastpath=bool(args.single_anchor_fastpath),
                )
                dres_rb = _run_driver_pass(
                    eng,
                    rb_specs_injected,
                    prefs_rb,
                    max_conc=int(meta_rb["max_conc"]),
                    arrival_mode="wall_clock",
                    auto_promote_shared_prefix=bool(bspec["auto_promote_shared_prefix"]),
                    use_live_vram_util=bool(bspec["use_live_vram_util"]),
                    use_calibrated_amortization=bool(bspec["use_calibrated_amortization"]),
                    use_cuda_graph=(device.type == "cuda"),
                    use_prefill_cuda_graph=(device.type == "cuda"),
                    chunked_suffix_prefill_tokens=16 if args.synthetic else 256,
                    max_prefill_tokens_per_step=16 if args.synthetic else 256,
                    measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                    device=device,
                    smoke=smoke_flag,
                    resolved_max_suffix_cap=int(meta_rb["resolved_max_suffix_cap"]),
                    resolved_max_gen_cap=int(meta_rb["resolved_max_gen_cap"]),
                )
                emet_rb = _extract_engine_cg_cow_pllm_metrics(eng)
                rb_cnt = int(dres_rb.get("rollback_count", 0) or 0)
                rb_top1 = dres_rb.get("rollback_top1_match_rate")
                rb_diff = dres_rb.get("rollback_max_logit_diff")
                if rb_cnt > 0 and (rb_top1 is None or rb_diff is None):
                    if hasattr(eng, "reset_serving_state"):
                        eng.reset_serving_state()
                    first_pk = next(iter(prefs_rb.keys()))
                    p_probe = torch.tensor(prefs_rb[first_pk], device=device, dtype=torch.long)
                    eng.attach_shared_prefix(
                        ("b4_rb_probe",), p_probe, owner_req_id=0, force_materialize_anchor=True, detach_owner=True
                    )
                    eng.fork_request(0, 999)
                    s_probe = torch.tensor(
                        rb_specs_injected[0].prompt_ids[len(prefs_rb[first_pk]):],
                        device=device,
                        dtype=torch.long,
                    )
                    if s_probe.numel() > 0:
                        eng.prefill(s_probe, req_id=999)
                    ck_p = eng.capture_rollback_checkpoint(999)
                    probe_toks = [40 + i for i in range(max(2, rb_steps))]
                    ref_lgs = [
                        eng.decode_step(torch.tensor([tk], device=device, dtype=torch.long), [999], use_cuda_graph=(device.type == "cuda"))[0]
                        .detach()
                        .float()
                        .cpu()
                        for tk in probe_toks
                    ]
                    eng.restore_rollback_checkpoint(999, ck_p)
                    rep_lgs = [
                        eng.decode_step(torch.tensor([tk], device=device, dtype=torch.long), [999], use_cuda_graph=(device.type == "cuda"))[0]
                        .detach()
                        .float()
                        .cpu()
                        for tk in probe_toks
                    ]
                    eng.release_rollback_checkpoint(ck_p)
                    ck_p = None
                    eng.free_request(999)
                    rb_top1 = sum(
                        int(torch.argmax(a).item() == torch.argmax(b).item()) for a, b in zip(ref_lgs, rep_lgs)
                    ) / float(len(probe_toks))
                    rb_diff = max(float((a - b).abs().max().item()) for a, b in zip(ref_lgs, rep_lgs))
                rb_override = {
                    "rollback_count": rb_cnt,
                    "rollback_top1_match_rate": rb_top1,
                    "rollback_max_logit_diff": rb_diff,
                }
                rec_rb = build_r6_l1_record(
                    record_key=rk_rb,
                    stage="b4_nvml_and_rollback",
                    gpu_tag=gpu_tag,
                    smoke=smoke_flag,
                    config=eng.config,
                    concurrency_scale=int(meta_rb["max_conc"]),
                    measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                    resolved_max_suffix_cap=int(meta_rb["resolved_max_suffix_cap"]),
                    resolved_max_gen_cap=int(meta_rb["resolved_max_gen_cap"]),
                    driver_res=dres_rb,
                    eng_metrics=emet_rb,
                    cg_capture_info=cap_info,
                    rollback_override=rb_override,
                    status="collected",
                    allow_smoke_validation=smoke_flag,
                    extra={
                        "sub_exp": "b4_online_rollback",
                        "baseline": bl_name,
                        "rollback_steps_per_event": rb_steps,
                        "total_wall_ms": round(float(dres_rb.get("total_wall_ms", 0.0) or 0.0), 3),
                        "peak_vram_gib": round(get_peak_vram_mb() / 1024.0, 4),
                    },
                )
                append_jsonl(rec_path, rec_rb)
                written_records.append(rec_rb)
                done_keys.add((rk_rb,))
                for l2_row in _extract_l2_per_request_rows(
                    dres_rb, record_key=rk_rb, stage="b4_nvml_and_rollback", measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING
                ):
                    append_jsonl_gz(l2_path, l2_row)
            finally:
                if ck_p is not None and eng is not None:
                    try:
                        eng.release_rollback_checkpoint(ck_p)
                    except Exception:
                        pass
                    ck_p = None
                if eng is not None:
                    eng.close()
                    eng = None

        # Part A: Strictly isolated clean_timing baseline + hw_counter NVML energy pass (same CG config)
        for bl_name in b4_baselines:
            if budget.check_exhausted(reserve_s=20.0):
                break
            rk_clean = f"b4_{gpu_tag}_nvml_clean_{bl_name}_q{rep_qps}"
            rk_hw = f"b4_{gpu_tag}_nvml_hw_{bl_name}_q{rep_qps}"
            if (rk_clean,) in done_keys and (rk_hw,) in done_keys:
                continue
            _release_cuda_and_gc()
            _run_b4_nvml_single_baseline(bl_name, rk_clean, rk_hw)
            _release_cuda_and_gc()

        # Part B: Online 5-state full rollback serving benchmark (dp_ca_skirental vs cow_pllm_fp32 vs cow_rw_ttt_bf16)
        for bl_name in ("dp_ca_skirental", "cow_pllm_fp32", "cow_rw_ttt_bf16"):
            if budget.check_exhausted(reserve_s=20.0):
                break
            rk_rb = f"b4_{gpu_tag}_online_rollback_{bl_name}"
            if (rk_rb,) in done_keys:
                continue
            _release_cuda_and_gc()
            _run_b4_rollback_single_baseline(bl_name, rk_rb)
            _release_cuda_and_gc()
    finally:
        release_model_obj(model)
        _release_cuda_and_gc()

    batch_qc = print_batch_summary("b4_nvml_and_rollback", written_records, allow_smoke=smoke_flag)
    summary = {
        "schema_version": SCHEMA_VERSION_R6,
        "timestamp_utc": utc_now_iso(),
        "stage": "b4_nvml_and_rollback",
        "gpu_tag": gpu_tag,
        "newly_written": len(written_records),
        "batch_qc": batch_qc,
    }
    write_json(stage_dir / f"b4_summary_{gpu_tag}.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Stage 9: 0-CU Offline A3a Recompute
# ---------------------------------------------------------------------------


def run_stage_a3a_offline(out_dir: Path) -> Dict[str, Any]:
    """Pure 0-CU offline recomputation of archived Round 5 A3a sweeps."""
    stage_dir = ensure_dir(out_dir / "a3a_offline")
    out_file = stage_dir / "a3a_offline_fp32_recompute.json"
    rep = recompute_r5_a3a_offline(out_path=out_file)
    for tag, g in rep.get("gpus", {}).items():
        if g.get("status") == "collected":
            print(
                f"[R6:a3a_offline:{tag}] n_tuples={g['n_eval_tuples']} "
                f"oracle_dual_frac={g['old_unscaled_oracle_dual_frac']}->{g['oracle_dual_frac']}",
                flush=True,
            )
    return rep


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="DualPage Round 6 Option B v2.1 Unified Remediation Evaluation & Gate Runner"
    )
    p.add_argument("--stage", required=True, choices=VALID_STAGES, help="Remediation stage to execute.")
    p.add_argument("--gpu-tag", type=str, default=None, choices=("l4", "a100", "g4"), help="Override GPU tag.")
    p.add_argument("--model", type=str, default="zhongweixie/inplace-ttt-qwen3-4b-64k-ttt")
    p.add_argument("--out-dir", type=str, default=str(DUALPAGE_ROOT / "results" / "round6_remediation"))
    p.add_argument(
        "--batch-slice",
        type=str,
        default=None,
        help="Optional '<start>:<end>' job slice for Batch 1 (<=8m) / Batch 2 gated execution.",
    )
    p.add_argument("--max-batch-seconds", type=float, default=0.0, help="Soft wall-clock budget in seconds (0=unlimited).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workloads", type=str, default=None, help="Optional comma-separated B-2 workload subset.")
    p.add_argument("--baselines", type=str, default=None, help="Optional comma-separated B-2 baseline subset.")
    p.add_argument(
        "--b2-code-first-qps",
        type=float,
        default=None,
        help="Optional override for Code-Agent-LongFork lowest QPS tier (e.g. 0.35 on A100 / 0.75 on Blackwell).",
    )
    p.add_argument("--skip-t1-a3a", action="store_true", help="Skip 1-min Track T1 BF16 1-layer A3a kernel sweep.")
    p.add_argument("--skip-upstream", action="store_true", help="Skip upstream pLLM subprocesses in b1_h2h.")
    p.add_argument("--skip-local", action="store_true", help="Only run the upstream B1 subprocesses.")
    p.add_argument("--install-upstream", action="store_true", help="Provision /content/pllm_venv in b1_h2h.")
    p.add_argument("--pllm-venv", type=str, default="/content/pllm_venv")
    p.add_argument("--pllm-repo-dir", type=str, default="/content/pLLM_upstream")
    p.add_argument("--pllm-extra", type=str, default="auto", choices=("auto", "vllm032", "vllm034"))
    p.add_argument(
        "--pllm-dtypes",
        type=str,
        default="fp32",
        help="Comma-separated upstream pLLM TTT dtypes for b1_h2h (default 'fp32'; InPlaceTTTWorkload runs float32 internally).",
    )
    p.add_argument("--single-anchor-fastpath", dest="single_anchor_fastpath", action="store_true", default=True)
    p.add_argument("--no-single-anchor-fastpath", dest="single_anchor_fastpath", action="store_false")
    p.add_argument("--allow-smoke", action="store_true", default=False, help="Mark records smoke=True (non-main gate runs).")
    p.add_argument("--resume", dest="resume", action="store_true", default=True)
    p.add_argument("--no-resume", dest="resume", action="store_false")
    p.add_argument("--synthetic", action="store_true", help="Tiny synthetic CPU/GPU model for offline verification.")
    p.add_argument("--device", type=str, default=None, help="Override torch device ('cuda' or 'cpu').")
    p.add_argument("--dtype", type=str, default="bfloat16")
    return p.parse_args(argv)


def _detect_gpu_tag_no_cuda() -> str:
    """Detect `{l4, a100, g4}` via `nvidia-smi` WITHOUT initializing PyTorch CUDA context (INC-027)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        first_line = out.splitlines()[0].strip() if out else ""
        if first_line:
            return detect_gpu_tag(first_line)
    except Exception:
        pass
    return "l4"


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    out_dir = ensure_dir(Path(args.out_dir))

    # 0-CU and INC-027 stages MUST NOT initialize CUDA in parent process!
    if args.stage == "a3a_offline":
        run_stage_a3a_offline(out_dir)
        return

    if args.stage == "b1_h2h":
        gpu_tag = args.gpu_tag or ("l4" if args.synthetic else _detect_gpu_tag_no_cuda())
        run_stage_b1_h2h(args, gpu_tag=gpu_tag, out_dir=out_dir)
        return

    dev_str = args.device or ("cpu" if args.synthetic else ("cuda" if torch.cuda.is_available() else "cpu"))
    device = torch.device(dev_str)
    dtype = torch.float32 if (device.type == "cpu" and args.synthetic) else dtype_from_str(args.dtype)
    gpu_tag = args.gpu_tag or detect_gpu_tag()
    budget = WallBudget(float(args.max_batch_seconds))

    if args.stage == "g1_parity_04375":
        run_stage_g1_parity_04375(args, gpu_tag=gpu_tag, device=device, dtype=dtype, out_dir=out_dir)
    elif args.stage == "g1_correctness":
        run_stage_g1_correctness(args, gpu_tag=gpu_tag, device=device, dtype=dtype, out_dir=out_dir)
    elif args.stage == "g2_bucketed_cg":
        run_stage_g2_bucketed_cg(args, gpu_tag=gpu_tag, device=device, dtype=dtype, out_dir=out_dir)
    elif args.stage in ("g3_controller", "b3_controller"):
        run_stage_controller(
            args,
            stage_name=args.stage,
            gpu_tag=gpu_tag,
            device=device,
            dtype=dtype,
            out_dir=out_dir,
            budget=budget,
        )
    elif args.stage == "b0_parity_rerun":
        run_stage_b0_parity_rerun(args, gpu_tag=gpu_tag, device=device, dtype=dtype, out_dir=out_dir)
    elif args.stage == "b2_slo_sweep":
        run_stage_b2_slo_sweep(
            args,
            gpu_tag=gpu_tag,
            device=device,
            dtype=dtype,
            out_dir=out_dir,
            budget=budget,
        )
    elif args.stage == "b4_nvml_and_rollback":
        run_stage_b4_nvml_and_rollback(
            args,
            gpu_tag=gpu_tag,
            device=device,
            dtype=dtype,
            out_dir=out_dir,
            budget=budget,
        )
    else:
        raise ValueError(f"Unhandled stage: {args.stage!r}")


if __name__ == "__main__":
    main()
