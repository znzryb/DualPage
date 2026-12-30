#!/usr/bin/env python3
"""DualPage Round 5 Ablations Runner.

Implements all four Round 5 ablation suites with strict `experiment-full-logging` compliance:
  - A1 (`a1_breakdown`): Qwen3-4B 36L E2E decode-step 5-component breakdown on Eager and
    CUDA Graph using unified `torch.profiler.ProfilerActivity.CUDA` (CUPTI) kernel bucketization
    (`cupti_kernel_regex_v2`, `clean_ref_plus_cupti_v2`), strictly decoupled from `clean_timing`
    baseline with explicit `overhead_vs_clean_ratio` and cross-mode physical invariant gates.
  - A2 (`a2_guards`): 3-Guard serving ablation (`dp_ca_full` vs `w/o Crossover`, `w/o VRAM`,
    `w/o Amort`, `Fixed-K2`, `Always-Dual`, `AutoPromo`) on `w5_guard_stress` (engineered so all
    3 guards fire non-trivially with live GPU VRAM >= 80% and calibrated amortization) plus
    high-pressure `sharegpt_guard_openloop` (with `cow_pllm_fp32`, L2 per-request `.jsonl.gz`,
    and decoupled NVML `J/tok`).
  - A3 (`a3_noise`):
      * A3a: Near-boundary non-cancelling kernel sweep (`L` x `B_a`, `G_dual=1` shared Dual vs
        `G_primal=B_a` diverged CoW Primal + real measured promotion latency amortized over
        `L_rem in {32, 128}`) evaluated under +/-5%, +/-10%, +/-20%, +/-40% parameter noise
        (16 deterministic corners + 50 Monte Carlo draws), checking `oracle_dual_frac in (0.15, 0.85)`.
      * A3b: Live GPU serving `cost_aware_alpha in {0.8, 0.9, 1.0, 1.1, 1.2}` sweep on
        `w5_guard_stress`.
  - A4 (`a4_stage3_fix`): Clock-locked 4-stage kernel ladder (`S0 Naive PyTorch -> S1 +Triton
    Split-T -> S2 +L2 Shared Broadcast -> S3 +Subpage P_phys=128 + Real 2-Graph Track T2 Gram
    Clipping`) with exact `page_size=128` and controlled `1-Graph T2` vs `2-Graph T2` vs `1-Graph T1`
    comparison on identical `(B, L, P_phys=128)`.

Usage:
    python3 experiments/r5_ablations.py --part all --mode smoke --gpu-tag l4 \
        --out-dir results/round5/l4_gate
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
import math
import random
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
DUALPAGE_ROOT = SCRIPT_DIR.parent
SRC_DIR = DUALPAGE_ROOT / "src"
for _p in (str(SRC_DIR), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common import (  # noqa: E402
    append_jsonl,
    append_jsonl_gz,
    clear_cuda_memory,
    collect_run_metadata,
    ensure_dir,
    load_completed_keys,
    write_json,
)
from dualpage import (  # noqa: E402
    ContinuousBatchingDriver,
    DualPageConfig,
    DualPageStateManager,
    Qwen3DualPageEngine,
    RequestSpec,
    flash_dual_ttt,
    get_kernel_telemetry,
    paged_primal_fp32_readout,
    recommended_split_t,
)
from dualpage.config import (  # noqa: E402
    NCU_CALIBRATED_HW_PARAMS,
    get_ncu_calibrated_hw_params,
)
from dualpage.kernels.flash_dual_ttt import (  # noqa: E402
    get_kernel_spills_summary,
    get_max_kernel_spills,
)
from dualpage.serving_engine import (  # noqa: E402
    DEFAULT_SLO_TIERS,
    compute_mfu,
    lookup_gpu_peak_bf16_tflops,
)
from probe_r4_hw_counters import (  # noqa: E402
    MEASUREMENT_MODE_ANALYTIC_BOUND,
    MEASUREMENT_MODE_CLEAN_TIMING,
    MEASUREMENT_MODE_HW_COUNTER,
    STATUS_COLLECTED,
    STATUS_NOT_COLLECTED,
    _call_proton_start,
    _run_subprocess,
    enforce_gpu_preflight,
    parse_clock_lock_result,
    parse_proton_hatchet,
    truncate_text,
)
from r2_utils import (  # noqa: E402
    clone_config,
    is_oom_error,
    load_shared_qwen3,
    percentile,
    release_model_obj,
)
from r4_hw_profiling_and_model import (  # noqa: E402
    AnchorDualModelParams,
    _make_dual_tensors,
    _make_primal_tensors,
    _time_cuda_trials,
)
from r4_slo_goodput_and_telemetry import (  # noqa: E402
    NVMLTimelineMonitor,
    _compute_pool_pages,
    build_r4_trace_specs,
    compute_joules_per_token,
    compute_nvml_overhead_ratio,
    compute_tokens_per_gb_s,
    integrate_nvml_energy_j,
    summarize_r4_trace,
)
from run_m3_continuous_serving import (  # noqa: E402
    _estimate_dualpage_pool_bytes,
    _warmup_engine_for_serving,
)

# ---------------------------------------------------------------------------
# Constants, Schema & Round 4 Calibrated HW Fits
# ---------------------------------------------------------------------------

SCHEMA_VERSION_R5 = "dualpage_r5_ablations_v1"
MEASUREMENT_MODE_COMPONENT_PROFILE = "component_profile"
STATUS_OOM = "oom"
STATUS_SKIPPED_VRAM_GUARD = "skipped_vram_guard"

A1_PROFILER_BACKEND_CUDA = "torch_profiler_cuda"
A1_PROFILER_BACKEND_CPU = "cpu_perf_counter"
A1_BUCKET_TAXONOMY_CUDA = "cupti_kernel_regex_v2"
A1_BUCKET_TAXONOMY_CPU = "cpu_region_timer_v1"
A1_BAR_HEIGHT_BASIS_CUDA = "clean_ref_plus_cupti_v2"
A1_BAR_HEIGHT_BASIS_CPU = "cpu_wall_total"
A1_TOP_KERNELS_LIMIT = 50

VALID_MEASUREMENT_MODES_R5 = frozenset(
    {
        MEASUREMENT_MODE_CLEAN_TIMING,
        MEASUREMENT_MODE_COMPONENT_PROFILE,
        MEASUREMENT_MODE_HW_COUNTER,
        MEASUREMENT_MODE_ANALYTIC_BOUND,
    }
)

# Exact ncu_informed 4-parameter hardware model constants (synced verbatim with dualpage.config.NCU_CALIBRATED_HW_PARAMS)
R4_CALIBRATED_HW_PARAMS: Dict[str, Dict[str, Any]] = {
    tag: dict(params) for tag, params in NCU_CALIBRATED_HW_PARAMS.items()
}

A2_POLICY_SPECS: Dict[str, Dict[str, Any]] = {
    "dp_ca_full": {
        "backend": "dualpage",
        "promotion_policy": "cost_aware",
        "fixed_merge_k": 2,
        "auto_promote_shared_prefix": True,
        "enable_crossover_guard": True,
        "enable_vram_guard": True,
        "enable_amortization_guard": True,
        "use_live_vram_util": True,
        "use_calibrated_amortization": True,
    },
    "dp_ca_wo_crossover": {
        "backend": "dualpage",
        "promotion_policy": "cost_aware",
        "fixed_merge_k": 2,
        "auto_promote_shared_prefix": True,
        "enable_crossover_guard": False,
        "enable_vram_guard": True,
        "enable_amortization_guard": True,
        "use_live_vram_util": True,
        "use_calibrated_amortization": True,
    },
    "dp_ca_wo_vram": {
        "backend": "dualpage",
        "promotion_policy": "cost_aware",
        "fixed_merge_k": 2,
        "auto_promote_shared_prefix": True,
        "enable_crossover_guard": True,
        "enable_vram_guard": False,
        "enable_amortization_guard": True,
        "use_live_vram_util": True,
        "use_calibrated_amortization": True,
    },
    "dp_ca_wo_amort": {
        "backend": "dualpage",
        "promotion_policy": "cost_aware",
        "fixed_merge_k": 2,
        "auto_promote_shared_prefix": True,
        "enable_crossover_guard": True,
        "enable_vram_guard": True,
        "enable_amortization_guard": False,
        "use_live_vram_util": True,
        "use_calibrated_amortization": True,
    },
    "dualpage_fixed_k2": {
        "backend": "dualpage",
        "promotion_policy": "fixed_k",
        "fixed_merge_k": 2,
        "auto_promote_shared_prefix": True,
        "enable_crossover_guard": True,
        "enable_vram_guard": True,
        "enable_amortization_guard": True,
        "use_live_vram_util": True,
        "use_calibrated_amortization": False,
    },
    "dualpage_always_dual": {
        "backend": "dualpage",
        "promotion_policy": "always_dual",
        "fixed_merge_k": 2,
        "auto_promote_shared_prefix": False,
        "enable_crossover_guard": True,
        "enable_vram_guard": True,
        "enable_amortization_guard": True,
        "use_live_vram_util": True,
        "use_calibrated_amortization": False,
    },
    "dualpage_autopromo": {
        "backend": "dualpage",
        "promotion_policy": "always_dual",
        "fixed_merge_k": 2,
        "auto_promote_shared_prefix": True,
        "enable_crossover_guard": True,
        "enable_vram_guard": True,
        "enable_amortization_guard": True,
        "use_live_vram_util": True,
        "use_calibrated_amortization": False,
    },
    "cow_pllm_fp32": {
        "backend": "cow_pllm_fp32",
        "promotion_policy": "always_primal",
        "fixed_merge_k": 1,
        "auto_promote_shared_prefix": False,
        "enable_crossover_guard": True,
        "enable_vram_guard": True,
        "enable_amortization_guard": True,
        "use_live_vram_util": True,
        "use_calibrated_amortization": False,
    },
}

W5_POLICIES: Tuple[str, ...] = (
    "dp_ca_full",
    "dp_ca_wo_crossover",
    "dp_ca_wo_vram",
    "dp_ca_wo_amort",
    "dualpage_fixed_k2",
    "dualpage_always_dual",
    "dualpage_autopromo",
)

SHAREGPT_POLICIES: Tuple[str, ...] = (
    "dp_ca_full",
    "dp_ca_wo_vram",
    "dp_ca_wo_amort",
    "dualpage_fixed_k2",
    "dualpage_always_dual",
    "dualpage_autopromo",
    "cow_pllm_fp32",
)


# ---------------------------------------------------------------------------
# Pure-Python Offline-Testable Helpers
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def detect_gpu_tag(gpu_name: Optional[str] = None) -> str:
    """Infer `{l4, a100, g4}` tag from GPU device string."""
    if gpu_name is None:
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
        else:
            return "l4"
    upper = (gpu_name or "").upper()
    if "A100" in upper:
        return "a100"
    if "PRO 6000" in upper or "BLACKWELL" in upper or "G4" in upper or "B200" in upper:
        return "g4"
    return "l4"


def get_calibrated_hw_params(gpu_tag: str) -> Dict[str, Any]:
    try:
        return dict(get_ncu_calibrated_hw_params(gpu_tag))
    except KeyError as exc:
        raise ValueError(
            f"Unknown gpu_tag {gpu_tag!r}; expected one of {tuple(R4_CALIBRATED_HW_PARAMS)}"
        ) from exc


def extract_kernel_spills(
    ktel: Optional[Dict[str, Any]] = None,
    *,
    include_live_aux: Optional[bool] = None,
) -> Dict[str, Any]:
    """Recursively extract real kernel register spills from `get_kernel_telemetry()` output.

    Avoids reading a non-existent top-level `n_spills` key that silently masks nested
    `ktel["kernels"][name]["n_spills"]` spills.
    """
    use_live = (ktel is None) if include_live_aux is None else bool(include_live_aux)
    raw = get_kernel_telemetry() if ktel is None else ktel
    by_kernel: Dict[str, int] = {}

    def _walk(obj: Any, prefix: str = "") -> None:
        if not isinstance(obj, dict):
            return
        if "n_spills" in obj and obj["n_spills"] is not None and not isinstance(obj["n_spills"], bool):
            if isinstance(obj["n_spills"], (int, float)):
                kname = prefix or "__root__"
                by_kernel[kname] = max(by_kernel.get(kname, 0), int(obj["n_spills"]))
        for k, v in obj.items():
            if k == "n_spills":
                continue
            if isinstance(v, dict):
                child_prefix = str(k) if (not prefix or prefix == "kernels") else f"{prefix}.{k}"
                if k == "kernels" and not prefix:
                    child_prefix = "kernels"
                _walk(v, child_prefix)
            elif isinstance(v, (list, tuple)):
                for idx, item in enumerate(v):
                    if isinstance(item, dict):
                        _walk(item, f"{prefix}.{k}[{idx}]" if prefix else f"{k}[{idx}]")

    _walk(raw)
    if use_live:
        try:
            aux_sum = get_kernel_spills_summary()
            aux_by_k = aux_sum.get("by_kernel", {}) if isinstance(aux_sum, dict) else {}
            if isinstance(aux_by_k, dict):
                for kname, info in aux_by_k.items():
                    sp = info.get("n_spills") if isinstance(info, dict) else info
                    if isinstance(sp, (int, float)) and not isinstance(sp, bool):
                        by_kernel[str(kname)] = max(by_kernel.get(str(kname), 0), int(sp))
            aux_max = int(get_max_kernel_spills())
            if aux_max > (max(by_kernel.values()) if by_kernel else 0):
                by_kernel["__aux_kernels_max__"] = max(by_kernel.get("__aux_kernels_max__", 0), aux_max)
        except Exception:
            pass
    max_spills = max(by_kernel.values()) if by_kernel else 0
    total_spills = sum(by_kernel.values())
    return {
        "max_n_spills": int(max_spills),
        "total_n_spills": int(total_spills),
        "by_kernel": by_kernel,
    }


def make_r5_record(
    *,
    part: str,
    record_key: str,
    gpu_tag: str,
    mode: str,
    measurement_mode: str,
    status: str,
    payload: Dict[str, Any],
    error_code: Optional[str] = None,
    error_detail: Optional[str] = None,
) -> Dict[str, Any]:
    """Construct a schema-validated Round 5 JSONL record with mandatory `measurement_mode`."""
    if measurement_mode not in VALID_MEASUREMENT_MODES_R5:
        raise ValueError(
            f"Invalid measurement_mode {measurement_mode!r}; expected one of {sorted(VALID_MEASUREMENT_MODES_R5)}"
        )
    rec: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION_R5,
        "timestamp_utc": utc_now_iso(),
        "part": str(part),
        "record_key": str(record_key),
        "gpu_tag": str(gpu_tag),
        "mode": str(mode),
        "measurement_mode": str(measurement_mode),
        "status": str(status),
        "error_code": error_code,
        "error_detail": error_detail,
    }
    rec.update(payload)
    return rec


def classify_cuda_kernel_bucket(kernel_name: str) -> str:
    """Classify a CUDA / Triton kernel name into an A1 decode-step GPU bucket (`cupti_kernel_regex_v2`).

    Buckets: `"flash_dual_ttt"`, `"attention"`, `"base_mlp"`, `"embed_norm_lmhead"`, `"other_gpu"`.

    Precedence is strictly ordered to avoid cross-bucket collisions:
      1. FlashDualTTT (`_flash_dual_ttt_split_kernel`, conv1d/chunk/T2 helpers)
      2. Attention core (`fmha_cutlassF_*`, `_flash_decode_*`, SDPA/FlashAttention — BEFORE `cutlass`/`reduce_kernel`)
      3. Linear GEMM / cuBLAS / CUTLASS / Primal readout (`cublasLt::splitKreduce_kernel`, `cutlass::Kernel2`,
         `ampere_bf16_*gemm*`, `internal::gemvx::kernel`, `nvjet` — STRICTLY ABOVE generic `reduce_kernel`)
      4. Norm / RoPE / Embed / Index / Copy (`rmsnorm`, `rsqrt`, `MeanOps`/`reduce_kernel`, `rotary`/`rope`,
         `indexSelectSmallIndex`, `vectorized_gather_kernel`, `CatArrayBatchedCopy`, `index_put`, `copy_kernel`)
      5. Remaining MLP activations & elementwise ops (`silu`, `swiglu`, `elementwise_kernel`, `BinaryFunctor`, `add_kernel`)
      6. Fallback: `"other_gpu"`
    """
    low = (kernel_name or "").lower()
    if any(
        tok in low
        for tok in (
            "flash_dual_ttt",
            "_flash_dual_ttt",
            "dual_ttt",
            "stage_conv1d",
            "streaming_conv1d",
            "advance_chunk",
            "t2_eta",
            "dualpage",
        )
    ):
        return "flash_dual_ttt"
    if any(
        tok in low
        for tok in (
            "flash_decode",
            "flash_prefill",
            "flash_attn",
            "flash_fwd",
            "fmha",
            "efficient_attention",
            "sdpa",
            "attention",
            "softmax",
            "kv_cache",
            "paged_attn",
        )
    ):
        return "attention"
    # GEMM / cuBLAS / CUTLASS / Primal readout MUST precede generic `reduce_kernel`
    # so `cublasLt::splitKreduce_kernel` classifies into `base_mlp` (Linear GEMM + MLP).
    if any(
        tok in low
        for tok in (
            "cublas",
            "cutlass",
            "splitkreduce",
            "gemm",
            "gemv",
            "nvjet",
            "ampere_bf16",
            "sm80_",
            "sm89_",
            "sm90_",
            "sm120_",
            "paged_anchor",
            "paged_primal",
        )
    ):
        return "base_mlp"
    if any(
        tok in low
        for tok in (
            "rmsnorm",
            "rms_norm",
            "layernorm",
            "layer_norm",
            "rsqrt",
            "reduce_kernel",
            "meanops",
            "rotary",
            "rope",
            "embedding",
            "index_select",
            "indexselect",
            "index_put",
            "index_elementwise",
            "scatter",
            "gather",
            "argmax",
            "catarraybatchedcopy",
            "copy_kernel",
            "direct_copy",
            "bfloat16_copy",
            "memcpy",
            "memset",
            "fill_kernel",
            "arange",
            "cast_kernel",
        )
    ):
        return "embed_norm_lmhead"
    if any(
        tok in low
        for tok in (
            "silu",
            "swiglu",
            "elementwise_kernel",
            "vectorized_elementwise",
            "unrolled_elementwise",
            "mul_kernel",
            "add_kernel",
            "binaryfunctor",
            "cudafunctor",
        )
    ):
        return "base_mlp"
    return "other_gpu"


def validate_a1_cross_mode_invariants(
    records: Sequence[Dict[str, Any]],
    *,
    require_cuda_pairs: bool = False,
    expected_configs: Optional[Sequence[Tuple[int, int, int]]] = None,
) -> Dict[str, Any]:
    """Validate physical & instrumentation invariants across A1 `component_profile` records.

    Checks:
      - Raises `ValueError` immediately if any `(batch_size, context_len, num_groups, exec_mode)`
        key appears more than once among collected `component_profile` rows (prevents silent overwrite).
      - Rejects unpaired `(batch_size, context_len, num_groups)` rows where `eager` is missing its
        `cuda_graph` counterpart or vice versa (except CPU-synthetic `cpu_perf_counter` eager rows
        when `require_cuda_pairs=False`).
      - When `expected_configs` is provided, rejects any missing `(B, L, G)` pair.
      - Rejects any collected legacy `cuda_events_5bucket` record.
      - When `require_cuda_pairs=True` (enforced automatically on CUDA runs):
          - Rejects any `component_profile` row with `status != "collected"` (anti-vacuous-pass).
          - Rejects `num_pairs_checked == 0` (anti-vacuous-pass).
      - On every collected CUDA CUPTI (`torch_profiler_cuda`) row:
          (5) `profile_vs_clean_residual_ms >= -0.05 * clean_wall_ms_ref - 0.5`.
      - On every paired `(eager, cuda_graph)` on identical `(batch_size, context_len/seq_len, num_groups/g_chunk)`
        where both are `collected`:
          (1) Identical `profiler_backend` (`torch_profiler_cuda`), non-empty identical
              `bucket_taxonomy`, and non-empty identical `bar_height_basis`.
          (2) `host_python_dispatch_ms(CG) <= host_python_dispatch_ms(Eag) + 0.5`.
          (3) Each GPU compute bucket (`attention_ms`, `base_mlp_ms`, `flash_dual_ttt_ms`,
              `embed_norm_lmhead_ms`, `other_gpu_ms`) satisfies `bucket(CG) <= bucket(Eag) * 1.15 + 0.5`.
          (4) If `clean_wall_ms_ref(Eag) - clean_wall_ms_ref(CG) > 5.0`,
              `host_python_dispatch_ms(Eag) >= 0.5 * (clean_wall_ms_ref(Eag) - clean_wall_ms_ref(CG))`.
    """
    violations: List[str] = []
    by_cfg: Dict[Tuple[int, int, int], Dict[str, Dict[str, Any]]] = {}
    cupti_rows_checked = 0

    for rec in records:
        if rec.get("measurement_mode", MEASUREMENT_MODE_COMPONENT_PROFILE) != MEASUREMENT_MODE_COMPONENT_PROFILE:
            continue
        exec_mode = str(rec.get("exec_mode", ""))
        b = int(rec.get("batch_size", 0))
        l_ctx = int(rec["context_len"] if "context_len" in rec else rec.get("seq_len", 0))
        g = int(rec["num_groups"] if "num_groups" in rec else rec.get("g_chunk", 1))
        cfg_key = (b, l_ctx, g)
        cfg_tag = f"B{b}_L{l_ctx}_G{g}"

        status_val = rec.get("status", STATUS_COLLECTED)
        if status_val != STATUS_COLLECTED:
            if require_cuda_pairs:
                violations.append(
                    f"[{cfg_tag}/{exec_mode}] non_collected_profile: status={status_val!r} "
                    f"(error_code={rec.get('error_code')!r})"
                )
            continue
        if exec_mode not in ("eager", "cuda_graph"):
            continue

        cfg_modes = by_cfg.setdefault(cfg_key, {})
        if exec_mode in cfg_modes:
            raise ValueError(
                f"Duplicate A1 component_profile key detected: ({cfg_tag}, exec_mode={exec_mode!r}); "
                "refusing silent overwrite of prior record."
            )
        cfg_modes[exec_mode] = rec

        pb = str(rec.get("profiler_backend") or "")
        if pb == "cuda_events_5bucket":
            violations.append(
                f"[{cfg_tag}/{exec_mode}] forbidden_legacy_profiler: profiler_backend='cuda_events_5bucket'"
            )

        if pb in (A1_PROFILER_BACKEND_CUDA, "torch.profiler.CUDA"):
            cupti_rows_checked += 1
            clean_ref = float(rec.get("clean_wall_ms_ref") or 0.0)
            gpu_tot = float(rec.get("gpu_total_ms") or 0.0)
            if rec.get("profile_vs_clean_residual_ms") is not None:
                residual = float(rec["profile_vs_clean_residual_ms"])
            else:
                residual = clean_ref - gpu_tot
            if clean_ref <= 0.0:
                violations.append(
                    f"[{cfg_tag}/{exec_mode}] invalid_clean_wall_ms_ref: clean_wall_ms_ref={clean_ref:.4f}"
                )
            else:
                min_allowed = -0.05 * clean_ref - 0.5
                if residual < min_allowed:
                    violations.append(
                        f"[{cfg_tag}/{exec_mode}] cupti_exceeds_clean_wall: "
                        f"profile_vs_clean_residual_ms={residual:.4f} < {min_allowed:.4f} "
                        f"(clean_wall_ms_ref={clean_ref:.4f}, gpu_total_ms={gpu_tot:.4f})"
                    )

    pairs_checked = 0
    unpaired_configs: List[str] = []
    for (b, l_ctx, g), modes in sorted(by_cfg.items()):
        cfg_tag = f"B{b}_L{l_ctx}_G{g}"
        if "eager" not in modes or "cuda_graph" not in modes:
            present = sorted(modes.keys())
            missing = "cuda_graph" if "eager" in modes else "eager"
            lone_pb = str(modes[present[0]].get("profiler_backend") or "")
            is_cpu_only_fallback = (
                not require_cuda_pairs
                and present == ["eager"]
                and lone_pb == A1_PROFILER_BACKEND_CPU
            )
            if not is_cpu_only_fallback:
                unpaired_configs.append(cfg_tag)
                violations.append(
                    f"[{cfg_tag}] unpaired_exec_mode: present={present}, missing={missing!r}"
                )
            continue
        eag = modes["eager"]
        cg = modes["cuda_graph"]
        pairs_checked += 1

        # (1) Identical profiler_backend, bucket_taxonomy, bar_height_basis
        e_pb = str(eag.get("profiler_backend") or "")
        g_pb = str(cg.get("profiler_backend") or "")
        if e_pb != g_pb or e_pb != A1_PROFILER_BACKEND_CUDA:
            violations.append(
                f"[{cfg_tag}] profiler_backend_mismatch: eager={e_pb!r}, cuda_graph={g_pb!r} "
                f"(expected both {A1_PROFILER_BACKEND_CUDA!r})"
            )

        e_tax = str(eag.get("bucket_taxonomy") or "")
        g_tax = str(cg.get("bucket_taxonomy") or "")
        if not e_tax or e_tax != g_tax:
            violations.append(
                f"[{cfg_tag}] bucket_taxonomy_mismatch: eager={e_tax!r}, cuda_graph={g_tax!r}"
            )

        e_bhb = str(eag.get("bar_height_basis") or "")
        g_bhb = str(cg.get("bar_height_basis") or "")
        if not e_bhb or e_bhb != g_bhb:
            violations.append(
                f"[{cfg_tag}] bar_height_basis_mismatch: eager={e_bhb!r}, cuda_graph={g_bhb!r}"
            )

        # (2) Host dispatch monotonicity: CG must not have >0.5 ms more host dispatch than Eager
        e_host = float(eag.get("host_python_dispatch_ms") or 0.0)
        g_host = float(cg.get("host_python_dispatch_ms") or 0.0)
        if g_host > e_host + 0.5:
            violations.append(
                f"[{cfg_tag}] host_dispatch_inversion: CG={g_host:.4f} ms > Eag={e_host:.4f} ms + 0.5"
            )

        # (3) GPU compute bucket monotonicity: CG cannot be >1.15x + 0.5 ms larger than Eager
        for bk in ("attention_ms", "base_mlp_ms", "flash_dual_ttt_ms", "embed_norm_lmhead_ms", "other_gpu_ms"):
            e_val = float(eag.get(bk) or 0.0)
            g_val = float(cg.get(bk) or 0.0)
            limit = e_val * 1.15 + 0.5
            if g_val > limit:
                violations.append(
                    f"[{cfg_tag}] gpu_bucket_inflation({bk}): CG={g_val:.4f} ms > "
                    f"1.15*Eag({e_val:.4f}) + 0.5 = {limit:.4f} ms"
                )

        # (4) Eager host dispatch must explain >=50% of large (>5 ms) Eager-vs-CG clean speedup
        e_clean = float(eag.get("clean_wall_ms_ref") or 0.0)
        g_clean = float(cg.get("clean_wall_ms_ref") or 0.0)
        delta_clean = e_clean - g_clean
        if delta_clean > 5.0 and e_host < 0.5 * delta_clean:
            violations.append(
                f"[{cfg_tag}] eager_host_dispatch_swallowed: host_python_dispatch_ms(Eag)={e_host:.4f} ms "
                f"< 0.5 * (clean_Eag={e_clean:.4f} - clean_CG={g_clean:.4f}) = {0.5 * delta_clean:.4f} ms"
            )

    if expected_configs is not None:
        for exp_cfg in expected_configs:
            eb, el, eg = int(exp_cfg[0]), int(exp_cfg[1]), int(exp_cfg[2])
            modes = by_cfg.get((eb, el, eg), {})
            if "eager" not in modes or "cuda_graph" not in modes:
                violations.append(
                    f"[B{eb}_L{el}_G{eg}] missing_expected_config: present={sorted(modes.keys())}"
                )

    if require_cuda_pairs and pairs_checked == 0:
        violations.append(
            "zero_cuda_pairs_checked: require_cuda_pairs=True but 0 collected (eager, cuda_graph) pairs were found"
        )

    return {
        "passed": len(violations) == 0,
        "num_pairs_checked": pairs_checked,
        "num_cupti_rows_checked": cupti_rows_checked,
        "unpaired_configs": unpaired_configs,
        "violations": violations,
    }


def estimate_a1_vram_gib(
    cfg: DualPageConfig,
    batch_size: int,
    context_len: int,
    num_groups: int,
    *,
    weights_gib: float = 8.4,
    extra_headroom_gib: float = 2.8,
) -> float:
    """Conservative VRAM estimate (GiB) for Qwen3-4B A1 decode breakdown config `(B, L, G)`."""
    b = max(1, int(batch_size))
    l_ctx = max(1, int(context_len))
    g = min(b, max(1, int(num_groups)))
    chunks_per_group = max(1, (l_ctx + cfg.chunk_size - 1) // cfg.chunk_size)
    # KV cache: 2 (K,V) * num_layers * kv_heads * head_dim * 2B (BF16)
    kv_bytes_per_tok = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * cfg.head_dim * 2
    if g == 1:
        # SharedPrefixKVCache + single-slot staging
        kv_bytes = (l_ctx + 128 + b * 128 + (l_ctx + 128)) * kv_bytes_per_tok
    else:
        # StaticKVCache for G > 1 CUDA Graph compatibility
        kv_bytes = (b + 2) * (l_ctx + 128) * kv_bytes_per_tok
    pool_pages = g * chunks_per_group + b * 4 + 12
    pool_bytes = _estimate_dualpage_pool_bytes(cfg, pool_pages, cfg.chunk_size)
    return float(weights_gib + (kv_bytes + pool_bytes) / (1024.0 ** 3) + extra_headroom_gib)


def build_a1_configs(mode: str, *, synthetic: bool = False) -> List[Dict[str, int]]:
    """Build deterministic `(batch_size, context_len, num_groups)` list for A1."""
    if synthetic:
        b_list = (1, 4)
        l_list = (32, 64)
    elif mode == "smoke":
        b_list = (1, 8)
        l_list = (1024, 4096)
    else:
        b_list = (1, 8, 16, 32)
        l_list = (1024, 4096, 8192)
    out: List[Dict[str, int]] = []
    seen = set()
    for b in b_list:
        for l_ctx in l_list:
            for g in (1, b):
                key = (b, l_ctx, g)
                if key in seen:
                    continue
                seen.add(key)
                out.append({"batch_size": b, "context_len": l_ctx, "num_groups": g})
    return out


def build_w5_guard_stress_specs(
    *,
    mode: str,
    gpu_tag: str,
    seed: int = 42,
    chunk_size: int = 1024,
    synthetic: bool = False,
) -> Tuple[List[RequestSpec], Dict[Tuple[Any, ...], List[int]], Dict[str, Any]]:
    """Construct `w5_guard_stress` workload engineered to trigger ALL 3 Guards non-trivially.

    Design invariants (directly addressing Gotcha #1):
      - Shared-prefix groups with fanout `B_a in {3, 4}` (so `T*_eff(3)=2524`, `T*_eff(4)=2907`
        at `C=1024, b_w=4`, strictly below `T*_bw=4053.33`).
      - Four distinct request archetypes per group:
          1. Guard 1 target (Crossover): `1-2` private suffix chunks (`< T*_eff(B_a)`), `gen=64-96`.
             `dp_ca_full` blocks via `crossover_guard`; `dp_ca_wo_crossover` promotes prematurely.
          2. Guard 2 target (VRAM): `3` private suffix chunks (`T*_eff(B_a) <= 3*C < T*_bw`),
             `gen=128` (long gen, passes Guard 1 & Guard 3). Under live GPU VRAM >= 80%,
             `dp_ca_full` blocks via `vram_guard`; `dp_ca_wo_vram` promotes and spikes VRAM.
          3. Guard 3 target (Amortization): `4` private suffix chunks (`4*C = 4096 > T*_bw=4053.33`,
             so Guard 2 intentionally passes!) with `short_gen=12-16`. `dp_ca_full` blocks via
             `amortization_guard`; `dp_ca_wo_amort` pays full promotion latency for <= 16 decode steps.
          4. Positive Control: `4` private suffix chunks (`4096 > T*_bw`) with `long_gen=128`.
             Passes all 3 guards and promotes legitimately.
    """
    rng = random.Random(int(seed) * 1009 + 503)
    if synthetic:
        c = int(chunk_size)
        prefix_len = 2 * c
        n_groups = 2
        max_conc = 8
        short_gen = 4
        long_gen = 24
        mid_gen = 16
    elif mode == "smoke" or gpu_tag == "l4":
        # L4-22GB authentic fit: 2 groups x 4 reqs (B_a=4), max_conc=4 -> init ~18.4 GiB (~83.6% < 85%)
        c = int(chunk_size)
        prefix_len = 1024
        n_groups = 2
        max_conc = 4
        short_gen = 12
        long_gen = 192
        mid_gen = 48
    else:
        # A100-40GB authentic fit: 4 groups x 4 reqs (B_a=4), max_conc=9 -> init ~78.7% (<80% before
        # Wave 2 prefixes & positive_promote), crossing >=80.5% cleanly once anchors allocate.
        # G4-95GB uses identical authentic sizing (zero fake empty-page ballast!).
        c = int(chunk_size)
        prefix_len = 4096
        n_groups = 4
        max_conc = 9
        short_gen = 12
        long_gen = 192
        mid_gen = 64

    default_prefixes: Dict[Tuple[Any, ...], List[int]] = {}
    specs: List[RequestSpec] = []
    req_id = 0
    max_suffix_seen = 0
    archetype_counts = {"g1_crossover": 0, "g2_vram": 0, "g3_amort_short": 0, "positive_promote": 0}

    for g_idx in range(n_groups):
        p_key = ("w5_guard_prefix", g_idx)
        p_ids = [rng.randint(10, 200) for _ in range(prefix_len)]
        default_prefixes[p_key] = p_ids

        # 4 requests per shared prefix -> B_a = 4 (T*_eff(4) = 2906.7, T*_bw = 4053.3)
        # g1_crossover uses 1 chunk (1024 tok -> saved_ms == 0.0 across L4/A100/G4 so Guard 3
        # never sabotages dp_ca_wo_crossover!). Ordering places g1_crossover before positive_promote,
        # then positive_promote pushes real live VRAM >= 80% so g2_vram hits Guard 2, while
        # g3_amort_short (4096 >= 4053.3, gen=12) bypasses Guard 2 & hits Guard 3.
        group_plan = [
            # (archetype, num_chunks, gen_tokens)
            ("g1_crossover", 1, mid_gen),          # 1024 < 2906.7, saved_ms=0 -> Guard 1 blocks; w/o Cross promotes!
            ("positive_promote", 4, long_gen),     # 4096 >= 4053.3, gen=192 -> Promotes!
            ("g2_vram", 3, long_gen),              # 2906.7 <= 3072 < 4053.3 -> Guard 2 blocks at >=80% VRAM
            ("g3_amort_short", 4, short_gen),      # 4096 >= 4053.3, gen=12 -> Guard 3 blocks
        ]
        # Stagger arrival of groups slightly only in logical steps (all admitted together for B_a=4)
        arr_step = 0 if g_idx < 2 else 1
        for arch, n_chunks, gen_toks in group_plan:
            suf_len = n_chunks * c + min(16, max(2, c // 16))
            max_suffix_seen = max(max_suffix_seen, suf_len + gen_toks + 32)
            prompt_ids = p_ids + [rng.randint(10, 200) for _ in range(suf_len)]
            specs.append(
                RequestSpec(
                    req_id=req_id,
                    prefix_key=p_key,
                    prompt_ids=prompt_ids,
                    max_new_tokens=gen_toks,
                    arrival_step=arr_step,
                    expected_remaining_steps=gen_toks,
                )
            )
            archetype_counts[arch] += 1
            req_id += 1

    meta = {
        "workload": "w5_guard_stress",
        "prefix_len": prefix_len,
        "chunk_size": c,
        "n_groups": n_groups,
        "group_fanout": 4,
        "max_conc": max_conc,
        "num_requests": len(specs),
        "max_suffix_len": max_suffix_seen + 32,
        "short_gen": short_gen,
        "long_gen": long_gen,
        "archetype_counts": archetype_counts,
    }
    return specs, default_prefixes, meta


def compute_w5_pool_pages(
    specs: Sequence[RequestSpec],
    *,
    prefix_len: int,
    chunk_size: int,
    max_conc: int,
) -> int:
    """Tightly size DualPage `page_pool_size` to real peak concurrent chunk demand (zero ballast).

    Accounts for top `max_conc` concurrent request chunks, `lookahead=2` staging pages per active
    request, and distinct shared-prefix Dual chunks required by `dualpage_always_dual`.
    """
    c = max(1, int(chunk_size))
    per_req_chunks: List[int] = []
    prefix_keys = set()
    for sp in specs:
        if sp.prefix_key is not None:
            prefix_keys.add(tuple(sp.prefix_key))
        suf = max(0, (len(sp.prompt_ids) if sp.prompt_ids is not None else 0) - int(prefix_len))
        per_req_chunks.append((suf + max(0, int(sp.max_new_tokens))) // c)
    actual_chunks = sum(per_req_chunks)
    top_conc = sum(sorted(per_req_chunks, reverse=True)[: max(1, int(max_conc))])
    shared_pref_chunks = len(prefix_keys) * (int(prefix_len) // c)
    # Tight authentic cap: peak concurrent + shared Dual prefixes + lookahead=2 staging + 2 margin
    return int(max(16, min(actual_chunks, top_conc) + shared_pref_chunks + 2 * max(1, int(max_conc)) + 2))


def build_r5_sharegpt_long_specs(
    *,
    num_reqs: int,
    target_qps: float,
    prefix_len: int,
    chunk_size: int,
    max_conc: int,
    max_suffix_cap: int,
    max_gen_cap: int,
    n_prefixes: int = 4,
    seed: int = 42,
    synthetic_tiny: bool = False,
    allow_network: bool = True,
    min_long_frac: float = 0.35,
) -> Tuple[List[RequestSpec], Dict[Tuple[Any, ...], List[int]], int, str]:
    """Build multi-turn ShareGPT open-loop trace guaranteeing >= `min_long_frac` long suffixes.

    Streams real multi-turn conversations from `Aeala/ShareGPT_Vicuna_unfiltered` (accumulating
    multi-turn conversation history so real prompts span `[chunk_size, max_suffix_cap]`) and
    stratifies so >= `min_long_frac` (default 35%, strictly >= 25%) of requests have private
    suffixes in `[chunk_size, max_suffix_cap]` (exercising dynamic Dual->Primal promotion).
    Falls back cleanly to calibrated empirical multi-turn lengths when offline.
    """
    n_reqs = max(1, int(num_reqs))
    c = max(1, int(chunk_size))
    qps = float(target_qps)
    rng = random.Random(int(seed) * 1009 + 613 + int(round(qps * 1000.0)) * 13)

    # Shared prefixes + Zipf routing (matching build_r4_trace_specs)
    p_keys: List[Tuple[Any, ...]] = [("sharegpt_r5_prefix", i) for i in range(max(1, int(n_prefixes)))]
    default_prefixes: Dict[Tuple[Any, ...], List[int]] = {
        pk: [rng.randint(10, 200) for _ in range(int(prefix_len))] for pk in p_keys
    }
    weights = [1.0 / ((i + 1) ** 1.2) for i in range(len(p_keys))]
    w_tot = sum(weights)
    cdf: List[float] = []
    acc = 0.0
    for w in weights:
        acc += w / w_tot
        cdf.append(acc)

    def _pick_pk() -> Tuple[Any, ...]:
        u = rng.random()
        for idx, thresh in enumerate(cdf):
            if u <= thresh:
                return p_keys[idx]
        return p_keys[-1]

    long_pairs: List[Tuple[int, int]] = []
    short_pairs: List[Tuple[int, int]] = []
    src_tag = "calibrated_synthetic_fallback:sharegpt_multiturn_long"
    target_long = max(1, int(math.ceil(n_reqs * float(min_long_frac))))
    target_short = max(0, n_reqs - target_long)

    if allow_network and not synthetic_tiny:
        for repo_id in (
            "Aeala/ShareGPT_Vicuna_unfiltered",
            "anon8231489123/ShareGPT_Vicuna_unfiltered",
        ):
            try:
                from datasets import load_dataset

                ds = load_dataset(repo_id, split="train", streaming=True)
                scanned = 0
                for row in ds:
                    scanned += 1
                    if scanned > 2500:
                        break
                    convs = row.get("conversations") if isinstance(row, dict) else None
                    if not isinstance(convs, list) or len(convs) < 2:
                        continue
                    cum_prompt_toks = 0
                    for idx in range(0, len(convs) - 1, 2):
                        u_txt = str(convs[idx].get("value", ""))
                        a_txt = str(convs[idx + 1].get("value", ""))
                        if not u_txt or not a_txt:
                            continue
                        u_toks = max(4, (len(u_txt) + 3) // 4)
                        a_toks = max(4, (len(a_txt) + 3) // 4)
                        cum_prompt_toks += u_toks
                        if cum_prompt_toks >= c and len(long_pairs) < target_long * 3:
                            long_pairs.append(
                                (min(int(max_suffix_cap), cum_prompt_toks), max(8, min(int(max_gen_cap), a_toks)))
                            )
                        elif cum_prompt_toks < c and len(short_pairs) < max(8, target_short * 2):
                            short_pairs.append(
                                (max(8, cum_prompt_toks), max(8, min(int(max_gen_cap), a_toks)))
                            )
                        cum_prompt_toks += a_toks
                    if len(long_pairs) >= target_long * 2 and len(short_pairs) >= max(4, target_short):
                        break
                if len(long_pairs) >= target_long:
                    src_tag = f"real_hf_multiturn_stratified:{repo_id}"
                    break
            except Exception:
                continue

    chosen_pairs: List[Tuple[int, int]] = []
    if len(long_pairs) >= target_long:
        rng.shuffle(long_pairs)
        rng.shuffle(short_pairs)
        chosen_pairs.extend(long_pairs[:target_long])
        if short_pairs:
            for i in range(target_short):
                chosen_pairs.append(short_pairs[i % len(short_pairs)])
        else:
            for i in range(target_short):
                chosen_pairs.append(long_pairs[(target_long + i) % len(long_pairs)])
    else:
        # Calibrated multi-turn ShareGPT fallback preserving >= min_long_frac long suffixes in [c, max_suffix_cap]
        src_tag = "calibrated_synthetic_fallback:sharegpt_multiturn_long"
        hi_suf = max(c + 16, int(max_suffix_cap))
        for _ in range(target_long):
            # Mix 1-chunk, 2-chunk, and 3-chunk suffixes + varied short/long gen lengths
            suf_tok = rng.randint(c + max(4, c // 16), hi_suf)
            gen_tok = rng.randint(max(8, min(16, max_gen_cap)), max(16, int(max_gen_cap)))
            chosen_pairs.append((suf_tok, gen_tok))
        for _ in range(target_short):
            suf_tok = rng.randint(max(8, c // 8), max(16, c - max(4, c // 16)))
            gen_tok = rng.randint(max(8, min(16, max_gen_cap)), max(16, int(max_gen_cap)))
            chosen_pairs.append((suf_tok, gen_tok))

    rng.shuffle(chosen_pairs)
    specs: List[RequestSpec] = []
    max_suf_seen = 0
    t_s = 0.0
    for i, (suf_len, gen_len) in enumerate(chosen_pairs[:n_reqs]):
        if i > 0:
            t_s += rng.expovariate(qps)
        pk = _pick_pk()
        prompt_ids = default_prefixes[pk] + [rng.randint(10, 200) for _ in range(int(suf_len))]
        max_suf_seen = max(max_suf_seen, int(suf_len) + int(gen_len) + 32)
        specs.append(
            RequestSpec(
                req_id=i,
                prefix_key=pk,
                prompt_ids=prompt_ids,
                max_new_tokens=int(gen_len),
                arrival_step=int(t_s / 0.05),
                arrival_time_ms=round(t_s * 1000.0, 3),
                expected_remaining_steps=int(gen_len),
            )
        )
    return specs, default_prefixes, max_suf_seen, src_tag


def build_a3a_grid(mode: str, *, synthetic: bool = False) -> List[Dict[str, int]]:
    """Build near-boundary A3a `(batch_size, context_len, g_dual, g_primal)` grid.

    Covers BOTH partial L2 sharing (`g_dual = max(1, B // 2)`) and unshared private Dual pages
    (`g_dual = B`) against diverged CoW-Primal (`g_primal = B`) across `L` straddling `T*_eff`
    and `T*_bw` so `oracle_dual_frac` strictly lies in `(0.15, 0.85)` across L4, A100, and G4.
    """
    if synthetic:
        l_grid: Tuple[int, ...] = (16, 32, 48, 64)
        b_grid: Tuple[int, ...] = (2, 4)
    elif mode == "smoke":
        l_grid = (1024, 2048, 3072, 4096, 5120, 6144, 7168)
        b_grid = (2, 4, 8)
    else:
        l_grid = (1024, 2048, 3072, 3584, 3840, 4096, 4352, 5120, 6144, 7168)
        b_grid = (2, 4, 8, 16)

    grid: List[Dict[str, int]] = []
    for b in b_grid:
        g_dual_opts = sorted({max(1, b // 2), b})
        for gd in g_dual_opts:
            for l_ctx in l_grid:
                grid.append(
                    {
                        "batch_size": int(b),
                        "context_len": int(l_ctx),
                        "g_dual": int(gd),
                        "g_primal": int(b),
                    }
                )
    return grid


def predict_non_cancelling_layer_ms(
    params: AnchorDualModelParams,
    *,
    batch_size: int,
    context_len: int,
    g_dual: int = 1,
    g_primal: Optional[int] = None,
    d_ff: int = 9728,
    d_model: int = 2560,
    b_w: int = 4,
    ttt_proj: bool = True,
) -> Tuple[float, float]:
    """Non-cancelling 1-layer Dual vs diverged CoW-Primal latency prediction (ms).

    Dual (`g_dual` shared prefix groups):
      - Shared BF16 base anchor `W_0` (`2 * d_ff * d_model`, read once)
      - Shared `W_target` (`2 * d_model^2`, read once when `ttt_proj=True`)
      - Dual pages (`Z, Y`) with `g_dual` unique groups and `B - g_dual` L2-reused streams (`rho_l2`)
      - Launch overhead `t_launch_ms` (FlashDualTTT + W_target + W_0)
    Diverged CoW-Primal (`g_primal = B` unshared FP32 deltas + shared BF16 `W_0`):
      - Shared BF16 `W_0` + `g_primal` unique FP32 deltas (`b_w * d_ff * d_model`) + `(B - g_primal)` L2-reused
      - Launch overhead `0.5 * t_launch_ms` (dense readout without FlashDualTTT/W_target)

    Because `g_dual != g_primal`, `W_target` is Dual-only, and launch/amortization terms do not cancel,
    all 4 parameters `(bw_hbm_gbs, bw_l2_gbs, rho_l2, t_launch_ms)` actively influence the decision boundary!
    """
    b = max(1, int(batch_size))
    gd = min(b, max(1, int(g_dual)))
    gp = b if g_primal is None else min(b, max(1, int(g_primal)))
    rho = max(0.0, min(1.0, float(params.rho_l2)))
    bw_hbm = max(1e-6, float(params.bw_hbm_gbs))
    bw_l2 = max(1e-6, float(params.bw_l2_gbs))
    t_launch = max(0.0, float(params.t_launch_ms))

    m_w0 = 2.0 * float(d_ff) * float(d_model)
    m_delta = float(b_w) * float(d_ff) * float(d_model)
    m_proj = (2.0 * float(d_model) * float(d_model)) if ttt_proj else 0.0
    m_tok = 2.0 * float(d_ff + d_model)
    io_overhead = float(b) * (2.0 * float(d_ff) + 4.0 * float(d_model))

    # Dual: W_0 + W_target + FlashDualTTT(G=g_dual)
    u_d = float(gd) * float(context_len) * m_tok
    r_d = float(max(0, b - gd)) * float(context_len) * m_tok
    dram_d = m_w0 + m_proj + u_d + (1.0 - rho) * r_d + io_overhead
    l2_d = rho * r_d
    t_dual = t_launch + ((dram_d / 1e9) / bw_hbm + (l2_d / 1e9) / bw_l2) * 1000.0

    # Diverged CoW-Primal: W_0 + paged_primal(G=g_primal)
    u_p = float(gp) * m_delta
    r_p = float(max(0, b - gp)) * m_delta
    dram_p = m_w0 + u_p + (1.0 - rho) * r_p + io_overhead
    l2_p = rho * r_p
    t_primal = 0.5 * t_launch + ((dram_p / 1e9) / bw_hbm + (l2_p / 1e9) / bw_l2) * 1000.0

    return float(t_dual), float(t_primal)


def evaluate_non_cancelling_noise_sweep(
    base_params: AnchorDualModelParams,
    paired_points: Sequence[Dict[str, Any]],
    *,
    noise_magnitudes: Sequence[float] = (0.0, 0.05, 0.10, 0.20, 0.40),
    l_rem_values: Sequence[int] = (32, 128),
    n_monte_carlo: int = 50,
    seed: int = 42,
    b_w: int = 4,
    scale_promo_by_batch: bool = True,
) -> Dict[str, Any]:
    """Evaluate non-cancelling 4-param promotion controller under +/-5%..+/-40% parameter noise.

    Each item in `paired_points` provides:
      `batch_size`, `context_len`, `g_dual`, `g_primal`, `d_ff`, `d_model`,
      `dual_actual_ms`, `primal_actual_ms`, `promo_actual_ms`.

    When `scale_promo_by_batch=True` (corrected Option B v2.1 formula), promoting all `B`
    diverged requests in the batch pays `(B * promo_actual_ms) / L_rem` per decode step.

    For each non-zero noise level `mag`, evaluates ALL 16 deterministic corners `{+/-mag}^4`
    plus `n_monte_carlo` (50) uniform random draws in `[-mag, +mag]^4`, across all
    `(paired_point, L_rem)` tuples. Verifies whether `oracle_dual_frac` straddles `(0.15, 0.85)`.
    """
    valid = [
        p
        for p in paired_points
        if p.get("dual_actual_ms") is not None
        and p.get("primal_actual_ms") is not None
        and float(p["dual_actual_ms"]) > 0.0
        and float(p["primal_actual_ms"]) > 0.0
    ]
    if not valid:
        return {
            "n_paired_points": 0,
            "n_eval_tuples": 0,
            "oracle_dual_frac": 0.0,
            "straddles_crossover": False,
            "noise_sweep": [],
        }

    # Build expanded (point, L_rem) oracle ground-truth tuples
    eval_tuples: List[Dict[str, Any]] = []
    oracle_dual_cnt = 0
    for pt in valid:
        b_sz = max(1, int(pt["batch_size"]))
        dual_act = float(pt["dual_actual_ms"])
        primal_act = float(pt["primal_actual_ms"])
        promo_act = max(0.0, float(pt.get("promo_actual_ms", 0.0)))
        promo_mult = float(b_sz) if scale_promo_by_batch else 1.0
        for l_rem in l_rem_values:
            lr = max(1, int(l_rem))
            primal_eff_act = primal_act + (promo_mult * promo_act) / float(lr)
            o_choice = "dual" if dual_act <= primal_eff_act else "primal"
            if o_choice == "dual":
                oracle_dual_cnt += 1
            eval_tuples.append(
                {
                    "batch_size": b_sz,
                    "context_len": int(pt["context_len"]),
                    "g_dual": int(pt.get("g_dual", 1)),
                    "g_primal": int(pt.get("g_primal", b_sz)),
                    "d_ff": int(pt.get("d_ff", 9728)),
                    "d_model": int(pt.get("d_model", 2560)),
                    "l_rem": lr,
                    "dual_actual_ms": dual_act,
                    "primal_eff_actual_ms": primal_eff_act,
                    "promo_actual_ms": promo_act,
                    "promo_mult": promo_mult,
                    "oracle_choice": o_choice,
                    "oracle_best_ms": min(dual_act, primal_eff_act),
                }
            )

    oracle_dual_frac = float(oracle_dual_cnt) / float(max(1, len(eval_tuples)))
    straddles = bool(0.15 < oracle_dual_frac < 0.85)
    rng = random.Random(int(seed))
    sweep_rows: List[Dict[str, Any]] = []

    for mag_raw in noise_magnitudes:
        mag = abs(float(mag_raw))
        variants: List[Tuple[str, AnchorDualModelParams]] = []
        if mag == 0.0:
            variants.append(("nominal", base_params))
        else:
            # All 16 deterministic corners { -mag, +mag }^4
            for s1, s2, s3, s4 in itertools.product((-mag, mag), repeat=4):
                variants.append(
                    (
                        "corner",
                        AnchorDualModelParams(
                            bw_hbm_gbs=max(1.0, base_params.bw_hbm_gbs * (1.0 + s1)),
                            bw_l2_gbs=max(1.0, base_params.bw_l2_gbs * (1.0 + s2)),
                            rho_l2=max(0.0, min(1.0, base_params.rho_l2 * (1.0 + s3))),
                            t_launch_ms=max(0.0, base_params.t_launch_ms * (1.0 + s4)),
                        ),
                    )
                )
            # 50 Monte Carlo draws uniform in [-mag, +mag]^4
            for _ in range(max(1, int(n_monte_carlo))):
                d1 = rng.uniform(-mag, mag)
                d2 = rng.uniform(-mag, mag)
                d3 = rng.uniform(-mag, mag)
                d4 = rng.uniform(-mag, mag)
                variants.append(
                    (
                        "mc",
                        AnchorDualModelParams(
                            bw_hbm_gbs=max(1.0, base_params.bw_hbm_gbs * (1.0 + d1)),
                            bw_l2_gbs=max(1.0, base_params.bw_l2_gbs * (1.0 + d2)),
                            rho_l2=max(0.0, min(1.0, base_params.rho_l2 * (1.0 + d3))),
                            t_launch_ms=max(0.0, base_params.t_launch_ms * (1.0 + d4)),
                        ),
                    )
                )

        correct = 0
        total = 0
        pred_dual_cnt = 0
        regrets: List[float] = []
        corner_regrets: List[float] = []
        mc_regrets: List[float] = []

        for kind, pv in variants:
            for item in eval_tuples:
                p_dual, p_primal = predict_non_cancelling_layer_ms(
                    pv,
                    batch_size=item["batch_size"],
                    context_len=item["context_len"],
                    g_dual=item["g_dual"],
                    g_primal=item["g_primal"],
                    d_ff=item["d_ff"],
                    d_model=item["d_model"],
                    b_w=b_w,
                )
                # Amortized predicted promotion cost: (B * t_promo) / L_rem when scale_promo_by_batch=True
                p_primal_eff = p_primal + (item["promo_mult"] * item["promo_actual_ms"]) / float(item["l_rem"])
                pred_choice = "dual" if p_dual <= p_primal_eff else "primal"
                if pred_choice == "dual":
                    pred_dual_cnt += 1
                chosen_act = (
                    item["dual_actual_ms"] if pred_choice == "dual" else item["primal_eff_actual_ms"]
                )
                regret_pct = (chosen_act - item["oracle_best_ms"]) / item["oracle_best_ms"] * 100.0
                regrets.append(regret_pct)
                if kind == "corner":
                    corner_regrets.append(regret_pct)
                elif kind == "mc":
                    mc_regrets.append(regret_pct)
                if pred_choice == item["oracle_choice"]:
                    correct += 1
                total += 1

        sweep_rows.append(
            {
                "noise_pct": round(mag * 100.0, 2),
                "n_param_variants": len(variants),
                "n_evaluations": total,
                "pred_dual_frac": round(float(pred_dual_cnt) / float(max(1, total)), 4),
                "decision_accuracy_pct": round(100.0 * float(correct) / float(max(1, total)), 3),
                "mean_tpot_regret_pct": round(sum(regrets) / float(max(1, len(regrets))), 4),
                "p95_tpot_regret_pct": round(percentile(regrets, 95), 4),
                "max_tpot_regret_pct": round(max(regrets) if regrets else 0.0, 4),
                "corner_mean_regret_pct": round(
                    sum(corner_regrets) / float(max(1, len(corner_regrets))), 4
                )
                if corner_regrets
                else 0.0,
                "mc_mean_regret_pct": round(sum(mc_regrets) / float(max(1, len(mc_regrets))), 4)
                if mc_regrets
                else 0.0,
            }
        )

    return {
        "n_paired_points": len(valid),
        "n_eval_tuples": len(eval_tuples),
        "l_rem_values": [int(x) for x in l_rem_values],
        "scale_promo_by_batch": bool(scale_promo_by_batch),
        "b_w": int(b_w),
        "oracle_dual_frac": round(oracle_dual_frac, 4),
        "straddles_crossover": straddles,
        "noise_sweep": sweep_rows,
    }


def recompute_r5_a3a_offline(
    results_root: Optional[Path] = None,
    *,
    gpu_tags: Sequence[str] = ("a100", "g4", "l4"),
    l_rem_values: Sequence[int] = (64, 256),
    noise_magnitudes: Sequence[float] = (0.0, 0.05, 0.10, 0.20, 0.40),
    n_monte_carlo: int = 50,
    seed: int = 42,
    b_w: int = 4,
    out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """0-CU offline recomputation of archived Round 5 A3a kernel sweeps (Option B v2.1 §2.4).

    Re-evaluates archived A100, NVIDIA RTX PRO 6000 Blackwell (`g4`), and NVIDIA L4
    `r5_a3_records.jsonl` paired kernel latencies using:
      - real archived `l_rem_values=(64, 256)` (with L4 `(32, 128)` reported separately),
      - corrected batch-scaled amortization `primal_act + (B * promo_act) / L_rem`,
      - exact `ncu_informed` hardware parameters (`NCU_CALIBRATED_HW_PARAMS`), and
      - `b_w=4` matching the archived FP32 primal kernel measurements.
    """
    root = Path(results_root) if results_root is not None else (DUALPAGE_ROOT / "results" / "round5")
    candidate_relpaths: Dict[str, Tuple[str, ...]] = {
        "a100": ("a100/a3_noise/r5_a3_records.jsonl",),
        "g4": ("g4/a3_noise/r5_a3_records.jsonl",),
        "l4": ("l4_gate/a3/r5_a3_records.jsonl", "l4/a3_noise/r5_a3_records.jsonl"),
    }
    report: Dict[str, Any] = {
        "schema_version": "dualpage_r6_a3a_offline_recompute_v2_1",
        "measurement_mode": MEASUREMENT_MODE_ANALYTIC_BOUND,
        "results_root": str(root),
        "l_rem_values": [int(x) for x in l_rem_values],
        "b_w": int(b_w),
        "hw_param_source": "ncu_informed",
        "gpus": {},
    }
    for raw_tag in gpu_tags:
        tag = str(raw_tag).lower()
        hp = get_calibrated_hw_params(tag)
        params = AnchorDualModelParams(
            bw_hbm_gbs=float(hp["bw_hbm_gbs"]),
            bw_l2_gbs=float(hp["bw_l2_gbs"]),
            rho_l2=float(hp["rho_l2"]),
            t_launch_ms=float(hp["t_launch_ms"]),
        )
        found_path: Optional[Path] = None
        for rel in candidate_relpaths.get(tag, (f"{tag}/a3_noise/r5_a3_records.jsonl",)):
            p = root / rel
            if p.is_file():
                found_path = p
                break
        if found_path is None:
            report["gpus"][tag] = {
                "gpu_name": hp.get("gpu_name", tag),
                "status": STATUS_NOT_COLLECTED,
                "source_path": None,
            }
            continue

        paired_pts = [
            r
            for r in _load_jsonl_records(found_path)
            if str(r.get("record_key", "")).startswith("a3a_pair_")
            and r.get("status") == STATUS_COLLECTED
        ]
        old_eval = evaluate_non_cancelling_noise_sweep(
            params,
            paired_pts,
            noise_magnitudes=(0.0,),
            l_rem_values=l_rem_values,
            n_monte_carlo=n_monte_carlo,
            seed=seed,
            b_w=b_w,
            scale_promo_by_batch=False,
        )
        new_eval = evaluate_non_cancelling_noise_sweep(
            params,
            paired_pts,
            noise_magnitudes=noise_magnitudes,
            l_rem_values=l_rem_values,
            n_monte_carlo=n_monte_carlo,
            seed=seed,
            b_w=b_w,
            scale_promo_by_batch=True,
        )
        # Focused (0.20, 0.40) sweep matching the exact §2.4 seed-42 verification table
        focused_20_40 = evaluate_non_cancelling_noise_sweep(
            params,
            paired_pts,
            noise_magnitudes=(0.20, 0.40),
            l_rem_values=l_rem_values,
            n_monte_carlo=n_monte_carlo,
            seed=seed,
            b_w=b_w,
            scale_promo_by_batch=True,
        )
        gpu_entry: Dict[str, Any] = {
            "gpu_name": hp.get("gpu_name", tag),
            "status": STATUS_COLLECTED,
            "source_path": str(found_path),
            "n_paired_points": len(paired_pts),
            "n_eval_tuples": int(new_eval["n_eval_tuples"]),
            "hw_params": hp,
            "old_unscaled_oracle_dual_frac": old_eval["oracle_dual_frac"],
            "oracle_dual_frac": new_eval["oracle_dual_frac"],
            "straddles_crossover": new_eval["straddles_crossover"],
            "eval_full": new_eval,
            "eval_focused_20_40": focused_20_40,
        }
        if tag == "l4":
            # L4 was originally archived with [32, 128]; report cleanly in a dedicated field
            old_l4_32_128 = evaluate_non_cancelling_noise_sweep(
                params,
                paired_pts,
                noise_magnitudes=(0.0,),
                l_rem_values=(32, 128),
                n_monte_carlo=n_monte_carlo,
                seed=seed,
                b_w=b_w,
                scale_promo_by_batch=False,
            )
            new_l4_32_128 = evaluate_non_cancelling_noise_sweep(
                params,
                paired_pts,
                noise_magnitudes=noise_magnitudes,
                l_rem_values=(32, 128),
                n_monte_carlo=n_monte_carlo,
                seed=seed,
                b_w=b_w,
                scale_promo_by_batch=True,
            )
            gpu_entry["l4_archived_l_rem_32_128"] = {
                "old_unscaled_oracle_dual_frac": old_l4_32_128["oracle_dual_frac"],
                "oracle_dual_frac": new_l4_32_128["oracle_dual_frac"],
                "eval_full": new_l4_32_128,
            }
        report["gpus"][tag] = gpu_entry

    if out_path is not None:
        write_json(Path(out_path), report)
    return report


def compute_a4_amortized_t2_ms(g_fast_ms: float, g_t2_ms: float, chunk_size: int = 1024) -> float:
    """Exact steady-state amortized 2-Graph Track T2 decode latency: ((C-1)/C)*G_fast + (1/C)*G_T2."""
    c = max(1, int(chunk_size))
    return float(((c - 1) * float(g_fast_ms) + float(g_t2_ms)) / float(c))


def _trial_stats(samples_ms: Sequence[float]) -> Dict[str, Any]:
    vals = [float(x) for x in samples_ms if x is not None]
    if not vals:
        return {"median_ms": None, "mean_ms": None, "std_ms": None, "cv_pct": None, "p95_ms": None, "n_trials": 0}
    med = statistics.median(vals)
    mean_v = statistics.mean(vals)
    std_v = statistics.stdev(vals) if len(vals) > 1 else 0.0
    cv_pct = (std_v / mean_v * 100.0) if mean_v > 1e-12 else 0.0
    return {
        "median_ms": round(med, 5),
        "mean_ms": round(mean_v, 5),
        "std_ms": round(std_v, 5),
        "cv_pct": round(cv_pct, 4),
        "p95_ms": round(percentile(vals, 95), 5),
        "n_trials": len(vals),
    }


def _extract_cv_pct(lat: Dict[str, Any]) -> Optional[float]:
    """Normalize CV (%) from either `_trial_stats` (`cv_pct`) or `_time_cuda_trials` (`cv`)."""
    if lat.get("cv_pct") is not None:
        return round(float(lat["cv_pct"]), 4)
    if lat.get("cv") is not None:
        return round(float(lat["cv"]) * 100.0, 4)
    return None


def _budget_exceeded(start_t: float, max_batch_seconds: float) -> bool:
    return float(max_batch_seconds) > 0.0 and (time.monotonic() - float(start_t)) >= float(max_batch_seconds)


def _try_lock_clocks() -> Dict[str, Any]:
    """Attempt GPU SM/memory clock lock via nvidia-smi (fail-graceful on virtualized Colab)."""
    q_res = _run_subprocess(["nvidia-smi", "--query-gpu=clocks.max.sm", "--format=csv,noheader,nounits"])
    rc = int(q_res.get("returncode", -1))
    out = str(q_res.get("stdout", ""))
    err = str(q_res.get("stderr", ""))
    if rc != 0 or not out.strip():
        return {"locked": False, "permitted": False, "reason": "query_failed", "stderr": truncate_text(err, 200)}
    try:
        max_sm = int(out.strip().splitlines()[0].strip())
    except Exception:
        return {"locked": False, "permitted": False, "reason": "parse_failed", "stdout": truncate_text(out, 200)}
    l_res = _run_subprocess(["nvidia-smi", "-lgc", f"{max_sm},{max_sm}"])
    parsed = parse_clock_lock_result(
        str(l_res.get("stdout", "")),
        str(l_res.get("stderr", "")),
        int(l_res.get("returncode", -1)),
    )
    parsed["locked"] = bool(parsed.get("permitted", False))
    parsed["target_sm_mhz"] = max_sm
    return parsed


def _try_unlock_clocks() -> None:
    _run_subprocess(["nvidia-smi", "-rgc"])


# ---------------------------------------------------------------------------
# Part A1: E2E Decode-Step Component Breakdown (Eager + CUDA Graph)
# ---------------------------------------------------------------------------


def _profile_cuda_step_with_torch_profiler(
    step_fn: Callable[[], Any],
    *,
    n_steps: int,
    clean_wall_ms: float,
    top_k: int = A1_TOP_KERNELS_LIMIT,
) -> Dict[str, Any]:
    """Profile decode steps (Eager or CUDA Graph) with unified `torch.profiler` (`ProfilerActivity.CUDA`).

    Uses `cupti_kernel_regex_v2` and `clean_ref_plus_cupti_v2` identically across Eager and CUDA Graph:
      - `gpu_total_ms` = sum of per-step GPU kernel execution buckets
      - `profile_vs_clean_residual_ms` = signed `clean_wall_ms_ref - gpu_total_ms`
      - `host_python_dispatch_ms` = `max(0.0, clean_wall_ms_ref - gpu_total_ms)`
      - `wall_total_ms` = `gpu_total_ms + host_python_dispatch_ms`
    """
    buckets_us: Dict[str, float] = {
        "attention_ms": 0.0,
        "base_mlp_ms": 0.0,
        "flash_dual_ttt_ms": 0.0,
        "embed_norm_lmhead_ms": 0.0,
        "other_gpu_ms": 0.0,
    }
    kernel_top: List[Dict[str, Any]] = []
    steps = max(1, int(n_steps))

    try:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA],
            record_shapes=False,
            with_stack=False,
        ) as prof:
            for _ in range(steps):
                step_fn()
            torch.cuda.synchronize()
        wall_total_ms = (time.perf_counter() - t0) * 1000.0 / float(steps)

        events = prof.key_averages()
        kernel_count = 0
        for ev in events:
            # Handle PyTorch 2.x attribute naming (`self_device_time_total` vs `self_cuda_time_total`)
            cuda_us = float(
                getattr(ev, "self_device_time_total", 0.0)
                or getattr(ev, "self_cuda_time_total", 0.0)
                or 0.0
            )
            if cuda_us <= 0.0:
                continue
            kname = str(getattr(ev, "key", ""))
            # Skip high-level CUDA runtime API wrappers when device kernels are present
            if kname.startswith(
                (
                    "cudaLaunch",
                    "cudaGraph",
                    "cudaStream",
                    "cudaEvent",
                    "cudaDevice",
                    "cudaFunc",
                    "cudaOccupancy",
                )
            ) or (kname.startswith("cuda") and "kernel" not in kname.lower()):
                continue
            bucket = classify_cuda_kernel_bucket(kname)
            buckets_us[f"{bucket}_ms"] += cuda_us
            kernel_count += 1
            kernel_top.append(
                {
                    "kernel": kname[:160],
                    "bucket": bucket,
                    "per_step_ms": round((cuda_us / 1000.0) / float(steps), 5),
                    "calls": int(getattr(ev, "count", 0)),
                }
            )

        if kernel_count == 0:
            return {
                "status": STATUS_NOT_COLLECTED,
                "profiler_backend": A1_PROFILER_BACKEND_CUDA,
                "bucket_taxonomy": A1_BUCKET_TAXONOMY_CUDA,
                "bar_height_basis": A1_BAR_HEIGHT_BASIS_CUDA,
                "error_code": "ZERO_CUDA_KERNELS_RECORDED",
                "error_detail": "torch.profiler returned 0 device kernels during CUDA decode profiling",
            }

        per_step_ms = {k: round((v / 1000.0) / float(steps), 6) for k, v in buckets_us.items()}
        gpu_total_ms = (
            per_step_ms["attention_ms"]
            + per_step_ms["base_mlp_ms"]
            + per_step_ms["flash_dual_ttt_ms"]
            + per_step_ms["embed_norm_lmhead_ms"]
            + per_step_ms["other_gpu_ms"]
        )
        prof_wall_ms = float(wall_total_ms)
        ref_clean_ms = float(clean_wall_ms) if float(clean_wall_ms) > 0.0 else prof_wall_ms
        residual_ms = ref_clean_ms - gpu_total_ms
        host_dispatch_ms = max(0.0, residual_ms)
        effective_wall_ms = gpu_total_ms + host_dispatch_ms
        overhead_ratio = round(prof_wall_ms / max(1e-6, ref_clean_ms), 4)
        dw = max(1e-6, effective_wall_ms)
        kernel_top.sort(key=lambda x: x["per_step_ms"], reverse=True)
        return {
            "status": STATUS_COLLECTED,
            "profiler_backend": A1_PROFILER_BACKEND_CUDA,
            "bucket_taxonomy": A1_BUCKET_TAXONOMY_CUDA,
            "bar_height_basis": A1_BAR_HEIGHT_BASIS_CUDA,
            "steps": steps,
            "attention_ms": per_step_ms["attention_ms"],
            "base_mlp_ms": per_step_ms["base_mlp_ms"],
            "flash_dual_ttt_ms": per_step_ms["flash_dual_ttt_ms"],
            "embed_norm_lmhead_ms": per_step_ms["embed_norm_lmhead_ms"],
            "other_gpu_ms": per_step_ms["other_gpu_ms"],
            "gpu_total_ms": round(gpu_total_ms, 6),
            "clean_wall_ms_ref": round(ref_clean_ms, 6),
            "profile_vs_clean_residual_ms": round(residual_ms, 6),
            "host_python_dispatch_ms": round(host_dispatch_ms, 6),
            "wall_total_ms": round(effective_wall_ms, 6),
            "raw_profile_wall_ms": round(prof_wall_ms, 6),
            "profile_wall_ms": round(prof_wall_ms, 6),
            "overhead_vs_clean_ratio": overhead_ratio,
            "profile_overhead_ratio": overhead_ratio,
            "pct_attention": round(100.0 * per_step_ms["attention_ms"] / dw, 2),
            "pct_base_mlp": round(100.0 * per_step_ms["base_mlp_ms"] / dw, 2),
            "pct_flash_dual_ttt": round(100.0 * per_step_ms["flash_dual_ttt_ms"] / dw, 2),
            "pct_embed_norm_lmhead": round(100.0 * per_step_ms["embed_norm_lmhead_ms"] / dw, 2),
            "pct_other_gpu": round(100.0 * per_step_ms["other_gpu_ms"] / dw, 2),
            "pct_host_dispatch": round(100.0 * host_dispatch_ms / dw, 2),
            "kernel_count": kernel_count,
            "top_kernels": kernel_top[: max(1, int(top_k))],
        }
    except Exception as exc:
        return {
            "status": STATUS_NOT_COLLECTED,
            "profiler_backend": A1_PROFILER_BACKEND_CUDA,
            "bucket_taxonomy": A1_BUCKET_TAXONOMY_CUDA,
            "bar_height_basis": A1_BAR_HEIGHT_BASIS_CUDA,
            "error_code": "TORCH_PROFILER_FAILED",
            "error_detail": repr(exc),
        }


def _profile_cuda_graph_with_torch_profiler(
    replay_fn: Callable[[], Any],
    *,
    n_steps: int,
    clean_wall_ms: float,
    top_k: int = A1_TOP_KERNELS_LIMIT,
) -> Dict[str, Any]:
    """Backward-compatible wrapper forwarding to unified `_profile_cuda_step_with_torch_profiler`."""
    return _profile_cuda_step_with_torch_profiler(
        replay_fn,
        n_steps=n_steps,
        clean_wall_ms=clean_wall_ms,
        top_k=top_k,
    )


def _profile_cuda_graph_with_proton(
    replay_fn: Callable[[], Any],
    *,
    n_steps: int,
    clean_wall_ms: float,
) -> Dict[str, Any]:
    """Attempt Triton Proton CUPTI profiling on CUDA Graph replay; returns fail-closed status if unavailable."""
    try:
        import triton.profiler as proton
    except Exception as exc:
        return {
            "status": STATUS_NOT_COLLECTED,
            "profiler_backend": "triton_proton_cupti",
            "bucket_taxonomy": A1_BUCKET_TAXONOMY_CUDA,
            "bar_height_basis": A1_BAR_HEIGHT_BASIS_CUDA,
            "error_code": "PROTON_IMPORT_FAILED",
            "error_detail": repr(exc),
        }

    steps = max(1, int(n_steps))
    try:
        with tempfile.TemporaryDirectory(prefix="r5_proton_a1_") as tmpdir:
            p_base = str(Path(tmpdir) / "proton_a1_graph")
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _call_proton_start(proton, name=p_base, backend="cupti", data="tree")
            for _ in range(steps):
                replay_fn()
            torch.cuda.synchronize()
            proton.finalize()
            wall_total_ms = (time.perf_counter() - t0) * 1000.0 / float(steps)

            hatchet_files = list(Path(tmpdir).glob("*.hatchet"))
            if not hatchet_files:
                return {
                    "status": STATUS_NOT_COLLECTED,
                    "profiler_backend": "triton_proton_cupti",
                    "bucket_taxonomy": A1_BUCKET_TAXONOMY_CUDA,
                    "bar_height_basis": A1_BAR_HEIGHT_BASIS_CUDA,
                    "error_code": "PROTON_NO_HATCHET",
                    "error_detail": "No .hatchet file emitted by Proton CUPTI",
                }
            raw_txt = hatchet_files[0].read_text(encoding="utf-8", errors="replace")
            parsed = parse_proton_hatchet(raw_txt)
            entries = parsed.get("kernel_entries", [])
            if not entries:
                return {
                    "status": STATUS_NOT_COLLECTED,
                    "profiler_backend": "triton_proton_cupti",
                    "bucket_taxonomy": A1_BUCKET_TAXONOMY_CUDA,
                    "bar_height_basis": A1_BAR_HEIGHT_BASIS_CUDA,
                    "error_code": "PROTON_ZERO_KERNELS",
                    "error_detail": "Proton CUPTI parsed 0 kernel entries on full model graph",
                }
            buckets_ns: Dict[str, float] = {
                "attention_ms": 0.0,
                "base_mlp_ms": 0.0,
                "flash_dual_ttt_ms": 0.0,
                "embed_norm_lmhead_ms": 0.0,
                "other_gpu_ms": 0.0,
            }
            for ent in entries:
                kname = str(ent.get("name", ""))
                ns_val = float(ent.get("time_ns", 0.0) or 0.0)
                if ns_val <= 0.0:
                    continue
                bkt = classify_cuda_kernel_bucket(kname)
                buckets_ns[f"{bkt}_ms"] += ns_val
            per_step_ms = {k: round((v / 1e6) / float(steps), 6) for k, v in buckets_ns.items()}
            gpu_total_ms = sum(per_step_ms.values())
            prof_wall_ms = float(wall_total_ms)
            ref_clean_ms = float(clean_wall_ms) if float(clean_wall_ms) > 0.0 else prof_wall_ms
            residual_ms = ref_clean_ms - gpu_total_ms
            host_dispatch_ms = max(0.0, residual_ms)
            effective_wall_ms = gpu_total_ms + host_dispatch_ms
            overhead_ratio = round(prof_wall_ms / max(1e-6, ref_clean_ms), 4)
            return {
                "status": STATUS_COLLECTED,
                "profiler_backend": "triton_proton_cupti",
                "bucket_taxonomy": A1_BUCKET_TAXONOMY_CUDA,
                "bar_height_basis": A1_BAR_HEIGHT_BASIS_CUDA,
                "steps": steps,
                "attention_ms": per_step_ms["attention_ms"],
                "base_mlp_ms": per_step_ms["base_mlp_ms"],
                "flash_dual_ttt_ms": per_step_ms["flash_dual_ttt_ms"],
                "embed_norm_lmhead_ms": per_step_ms["embed_norm_lmhead_ms"],
                "other_gpu_ms": per_step_ms["other_gpu_ms"],
                "gpu_total_ms": round(gpu_total_ms, 6),
                "clean_wall_ms_ref": round(ref_clean_ms, 6),
                "profile_vs_clean_residual_ms": round(residual_ms, 6),
                "host_python_dispatch_ms": round(host_dispatch_ms, 6),
                "wall_total_ms": round(effective_wall_ms, 6),
                "raw_profile_wall_ms": round(prof_wall_ms, 6),
                "profile_wall_ms": round(prof_wall_ms, 6),
                "overhead_vs_clean_ratio": overhead_ratio,
                "profile_overhead_ratio": overhead_ratio,
                "kernel_count": len(entries),
            }
    except Exception as exc:
        return {
            "status": STATUS_NOT_COLLECTED,
            "profiler_backend": "triton_proton_cupti",
            "bucket_taxonomy": A1_BUCKET_TAXONOMY_CUDA,
            "bar_height_basis": A1_BAR_HEIGHT_BASIS_CUDA,
            "error_code": "PROTON_RUNTIME_FAILED",
            "error_detail": repr(exc),
        }


def run_a1_breakdown(
    *,
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: Sequence[torch.Tensor],
    proj_w: Sequence[Optional[torch.Tensor]],
    device: torch.device,
    dtype: torch.dtype,
    gpu_tag: str,
    mode: str,
    out_dir: Path,
    seed: int,
    synthetic: bool,
    resume: bool,
    max_batch_seconds: float = 0.0,
    start_monotonic: Optional[float] = None,
    a1_max_configs: int = 0,
) -> Dict[str, Any]:
    """Run Round 5 Part A1: Qwen3-4B 36L E2E decode-step 5-component breakdown (unified CUPTI Eager + CG)."""
    a1_dir = ensure_dir(out_dir / "a1_breakdown")
    rec_path = a1_dir / "r5_a1_records.jsonl"
    sum_path = a1_dir / "r5_a1_summary.json"
    if not resume and rec_path.exists():
        rec_path.unlink()
    completed = load_completed_keys(rec_path, ("record_key",)) if resume else set()
    clean_wall_ref_by_key: Dict[str, float] = {}
    if resume and rec_path.exists():
        for prev in _load_jsonl_records(rec_path):
            if prev.get("measurement_mode") == MEASUREMENT_MODE_CLEAN_TIMING and prev.get("status") == STATUS_COLLECTED:
                w_med = (prev.get("wall_ms") or {}).get("median_ms")
                if w_med is not None and float(w_med) > 0.0:
                    clean_wall_ref_by_key[str(prev.get("record_key", ""))] = float(w_med)

    t_start = time.monotonic() if start_monotonic is None else float(start_monotonic)

    total_vram_gib = (
        float(torch.cuda.get_device_properties(device).total_memory) / (1024.0 ** 3)
        if device.type == "cuda"
        else 64.0
    )
    configs = build_a1_configs(mode, synthetic=synthetic)
    n_trials = 3 if (mode == "smoke" or synthetic) else 10
    steps_per_trial = 3 if (mode == "smoke" or synthetic) else 5
    warmup_steps = 3 if (mode == "smoke" or synthetic) else 5
    profile_steps = 5 if (mode == "smoke" or synthetic) else 10
    cupti_profile_steps = min(5, profile_steps)
    chunk_size = base_cfg.chunk_size
    max_cfgs = max(0, int(a1_max_configs))
    executed_cfgs = 0

    all_records: List[Dict[str, Any]] = []

    for c_cfg in configs:
        if _budget_exceeded(t_start, max_batch_seconds):
            break
        if max_cfgs > 0 and executed_cfgs >= max_cfgs:
            break
        b = c_cfg["batch_size"]
        l_ctx = c_cfg["context_len"]
        g = c_cfg["num_groups"]
        cfg_tag = f"B{b}_L{l_ctx}_G{g}"

        est_vram = estimate_a1_vram_gib(base_cfg, b, l_ctx, g) if not synthetic else 0.5
        if device.type == "cuda" and est_vram > total_vram_gib * 0.90:
            for exec_mode in ("eager", "cuda_graph"):
                rk = f"a1_{cfg_tag}_{exec_mode}_clean"
                if (rk,) not in completed:
                    rec = make_r5_record(
                        part="a1_breakdown",
                        record_key=rk,
                        gpu_tag=gpu_tag,
                        mode=mode,
                        measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                        status=STATUS_SKIPPED_VRAM_GUARD,
                        payload={
                            "batch_size": b,
                            "context_len": l_ctx,
                            "num_groups": g,
                            "exec_mode": exec_mode,
                            "estimated_vram_gib": round(est_vram, 2),
                            "total_vram_gib": round(total_vram_gib, 2),
                        },
                    )
                    append_jsonl(rec_path, rec)
                    all_records.append(rec)
            continue

        # Skip constructing engine if all required records for this (B, L, G) are already done
        expected_modes = ("eager", "cuda_graph") if device.type == "cuda" else ("eager",)
        needed_keys = [
            f"a1_{cfg_tag}_{em}_{mm}"
            for em in expected_modes
            for mm in ("clean", "profile")
        ]
        if all((k,) in completed for k in needed_keys):
            continue

        executed_cfgs += 1
        clear_cuda_memory()
        engine: Optional[Qwen3DualPageEngine] = None
        try:
            chunks_per_group = max(1, (l_ctx + chunk_size - 1) // chunk_size)
            pool_pages = max(16, g * chunks_per_group + b * 4 + 12)
            max_pages_req = max(8, chunks_per_group + 8)
            cfg = clone_config(
                base_cfg,
                chunk_size=chunk_size,
                max_batch_size=b + 2,
                anchor_pool_size=max(8, g + 4),
                page_pool_size=pool_pages,
                max_pages_per_request=max_pages_req,
                promotion_policy="always_dual",
                split_t=recommended_split_t(b, d_ff=base_cfg.d_ff, d_model=base_cfg.d_model),
            )
            use_shared_kv = g == 1
            engine = Qwen3DualPageEngine(
                model=model,
                config=cfg,
                conv_w_layers=conv_w,
                proj_w_layers=proj_w,
                backend="dualpage",
                max_kv_len=l_ctx + 128,
                device=device,
                dtype=dtype,
                shared_prefix_only=use_shared_kv,
                profile_breakdown=False,
            )
            rng = random.Random(int(seed) + b * 31 + l_ctx * 7 + g)
            req_ids = list(range(b))

            if use_shared_kv:
                engine.register_shared_prefix_cache(max_suffix_len=128)
                p_key = ("a1_shared", 0)
                p_ids = torch.tensor(
                    [rng.randint(10, 500) for _ in range(l_ctx)], device=device, dtype=torch.long
                )
                engine.attach_shared_prefix(
                    p_key, p_ids, owner_req_id=-1, force_materialize_anchor=False
                )
                for rid in req_ids:
                    engine.fork_request(-1, rid)
            else:
                # G == B: each request has its own Dual-committed prefix of length L
                for rid in req_ids:
                    engine.register_request(rid)
                    p_ids = torch.tensor(
                        [rng.randint(10, 500) for _ in range(l_ctx)], device=device, dtype=torch.long
                    )
                    engine.prefill(p_ids, req_id=rid, force_materialize_anchor=False)

            tok_batch = torch.tensor([rng.randint(10, 500) for _ in range(b)], device=device, dtype=torch.long)
            slots = [engine._get_slot(r) for r in req_ids]
            snap_init = engine._snapshot_mutable_state_for_capture(
                slots, warmup_iters=0, capture_boundary_graph=False
            )

            # ---- EAGER: clean_timing + unified CUPTI component_profile (CPU fallback on non-CUDA) ----
            rk_ec = f"a1_{cfg_tag}_eager_clean"
            eager_clean_wall_ms = float(clean_wall_ref_by_key.get(rk_ec, 0.0))
            if (rk_ec,) not in completed:
                engine.set_profile_breakdown(False)
                for _ in range(warmup_steps):
                    engine.decode_step(tok_batch, req_ids, use_cuda_graph=False)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                engine._restore_mutable_state_after_capture(snap_init, slots)

                gpu_trials: List[float] = []
                wall_trials: List[float] = []
                for _ in range(n_trials):
                    engine._restore_mutable_state_after_capture(snap_init, slots)
                    if device.type == "cuda":
                        ev0 = torch.cuda.Event(enable_timing=True)
                        ev1 = torch.cuda.Event(enable_timing=True)
                        torch.cuda.synchronize(device)
                        wt0 = time.perf_counter()
                        ev0.record()
                        for _ in range(steps_per_trial):
                            engine.decode_step(tok_batch, req_ids, use_cuda_graph=False)
                        ev1.record()
                        torch.cuda.synchronize(device)
                        wt1 = time.perf_counter()
                        gpu_trials.append(float(ev0.elapsed_time(ev1)) / float(steps_per_trial))
                        wall_trials.append((wt1 - wt0) * 1000.0 / float(steps_per_trial))
                    else:
                        wt0 = time.perf_counter()
                        for _ in range(steps_per_trial):
                            engine.decode_step(tok_batch, req_ids, use_cuda_graph=False)
                        dt = (time.perf_counter() - wt0) * 1000.0 / float(steps_per_trial)
                        gpu_trials.append(dt)
                        wall_trials.append(dt)

                gpu_st = _trial_stats(gpu_trials)
                wall_st = _trial_stats(wall_trials)
                eager_clean_wall_ms = float(wall_st["median_ms"] or 1e-6)
                clean_wall_ref_by_key[rk_ec] = eager_clean_wall_ms
                rec = make_r5_record(
                    part="a1_breakdown",
                    record_key=rk_ec,
                    gpu_tag=gpu_tag,
                    mode=mode,
                    measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                    status=STATUS_COLLECTED,
                    payload={
                        "batch_size": b,
                        "context_len": l_ctx,
                        "num_groups": g,
                        "exec_mode": "eager",
                        "gpu_ms": gpu_st,
                        "wall_ms": wall_st,
                        "peak_vram_gib": round(
                            (torch.cuda.max_memory_allocated(device) / (1024.0 ** 3))
                            if device.type == "cuda"
                            else 0.0,
                            4,
                        ),
                    },
                )
                append_jsonl(rec_path, rec)
                all_records.append(rec)

            rk_ep = f"a1_{cfg_tag}_eager_profile"
            if (rk_ep,) not in completed:
                engine._restore_mutable_state_after_capture(snap_init, slots)
                if device.type == "cuda":
                    # Unified CUPTI profiling path — strictly identical to CUDA Graph (never cuda_events_5bucket!)
                    engine.set_profile_breakdown(False)

                    def _eager_step_once() -> Any:
                        return engine.decode_step(tok_batch, req_ids, use_cuda_graph=False)

                    ep_res = _profile_cuda_step_with_torch_profiler(
                        _eager_step_once,
                        n_steps=cupti_profile_steps,
                        clean_wall_ms=max(1e-6, eager_clean_wall_ms),
                    )
                    st_val = ep_res.pop("status")
                    err_c = ep_res.pop("error_code", None)
                    err_d = ep_res.pop("error_detail", None)
                    ep_res.update(
                        {
                            "batch_size": b,
                            "context_len": l_ctx,
                            "num_groups": g,
                            "exec_mode": "eager",
                        }
                    )
                    rec = make_r5_record(
                        part="a1_breakdown",
                        record_key=rk_ep,
                        gpu_tag=gpu_tag,
                        mode=mode,
                        measurement_mode=MEASUREMENT_MODE_COMPONENT_PROFILE,
                        status=st_val,
                        payload=ep_res,
                        error_code=err_c,
                        error_detail=err_d,
                    )
                else:
                    # CPU-only fallback for offline/synthetic runs
                    engine.set_profile_breakdown(True)
                    engine.reset_breakdown_stats()
                    for _ in range(profile_steps):
                        engine.decode_step(tok_batch, req_ids, use_cuda_graph=False)
                    bstats = engine.get_breakdown_stats()
                    engine.set_profile_breakdown(False)
                    prof_wall = float(bstats["wall_total_ms"])
                    denom_w = max(1e-6, prof_wall)
                    ovh_ratio = (
                        round(prof_wall / max(1e-6, eager_clean_wall_ms), 4)
                        if eager_clean_wall_ms > 0.0
                        else None
                    )
                    rec = make_r5_record(
                        part="a1_breakdown",
                        record_key=rk_ep,
                        gpu_tag=gpu_tag,
                        mode=mode,
                        measurement_mode=MEASUREMENT_MODE_COMPONENT_PROFILE,
                        status=STATUS_COLLECTED,
                        payload={
                            "batch_size": b,
                            "context_len": l_ctx,
                            "num_groups": g,
                            "exec_mode": "eager",
                            "profiler_backend": A1_PROFILER_BACKEND_CPU,
                            "bucket_taxonomy": A1_BUCKET_TAXONOMY_CPU,
                            "bar_height_basis": A1_BAR_HEIGHT_BASIS_CPU,
                            "steps": bstats["steps"],
                            "attention_ms": bstats["attention_ms"],
                            "base_mlp_ms": bstats["base_mlp_ms"],
                            "flash_dual_ttt_ms": bstats["flash_dual_ttt_ms"],
                            "embed_norm_lmhead_ms": bstats["embed_norm_lmhead_ms"],
                            "other_gpu_ms": 0.0,
                            "host_python_dispatch_ms": bstats["host_python_dispatch_ms"],
                            "gpu_total_ms": bstats["gpu_total_ms"],
                            "wall_total_ms": prof_wall,
                            "raw_profile_wall_ms": round(prof_wall, 6),
                            "profile_wall_ms": round(prof_wall, 6),
                            "clean_wall_ms_ref": round(eager_clean_wall_ms, 6),
                            "profile_vs_clean_residual_ms": round(
                                eager_clean_wall_ms - float(bstats["gpu_total_ms"]), 6
                            )
                            if eager_clean_wall_ms > 0.0
                            else 0.0,
                            "overhead_vs_clean_ratio": ovh_ratio,
                            "profile_overhead_ratio": ovh_ratio,
                            "pct_attention": round(100.0 * bstats["attention_ms"] / denom_w, 2),
                            "pct_base_mlp": round(100.0 * bstats["base_mlp_ms"] / denom_w, 2),
                            "pct_flash_dual_ttt": round(100.0 * bstats["flash_dual_ttt_ms"] / denom_w, 2),
                            "pct_embed_norm_lmhead": round(100.0 * bstats["embed_norm_lmhead_ms"] / denom_w, 2),
                            "pct_other_gpu": 0.0,
                            "pct_host_dispatch": round(100.0 * bstats["host_python_dispatch_ms"] / denom_w, 2),
                        },
                    )
                append_jsonl(rec_path, rec)
                all_records.append(rec)

            # ---- CUDA GRAPH: clean_timing + unified CUPTI component_profile (GPU only) ----
            rk_gc = f"a1_{cfg_tag}_cuda_graph_clean"
            rk_gp = f"a1_{cfg_tag}_cuda_graph_profile"
            if device.type == "cuda":
                engine._restore_mutable_state_after_capture(snap_init, slots)
                engine.set_profile_breakdown(False)
                graph_clean_wall_ms = float(clean_wall_ref_by_key.get(rk_gc, 0.0))
                try:
                    engine.capture_decode_graph(
                        req_ids,
                        single_anchor_id=0 if g == 1 else None,
                        multi_anchor=(g > 1),
                        warmup_iters=3,
                        capture_boundary_graph=False,
                    )
                    if (rk_gc,) not in completed:
                        for _ in range(warmup_steps):
                            engine.decode_step(tok_batch, req_ids, use_cuda_graph=True)
                        torch.cuda.synchronize(device)
                        gpu_trials = []
                        wall_trials = []
                        for _ in range(n_trials):
                            engine._restore_mutable_state_after_capture(snap_init, slots)
                            ev0 = torch.cuda.Event(enable_timing=True)
                            ev1 = torch.cuda.Event(enable_timing=True)
                            torch.cuda.synchronize(device)
                            wt0 = time.perf_counter()
                            ev0.record()
                            for _ in range(steps_per_trial):
                                engine.decode_step(tok_batch, req_ids, use_cuda_graph=True)
                            ev1.record()
                            torch.cuda.synchronize(device)
                            wt1 = time.perf_counter()
                            gpu_trials.append(float(ev0.elapsed_time(ev1)) / float(steps_per_trial))
                            wall_trials.append((wt1 - wt0) * 1000.0 / float(steps_per_trial))
                        gpu_st = _trial_stats(gpu_trials)
                        wall_st = _trial_stats(wall_trials)
                        graph_clean_wall_ms = float(wall_st["median_ms"] or 1e-6)
                        clean_wall_ref_by_key[rk_gc] = graph_clean_wall_ms
                        rec = make_r5_record(
                            part="a1_breakdown",
                            record_key=rk_gc,
                            gpu_tag=gpu_tag,
                            mode=mode,
                            measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                            status=STATUS_COLLECTED,
                            payload={
                                "batch_size": b,
                                "context_len": l_ctx,
                                "num_groups": g,
                                "exec_mode": "cuda_graph",
                                "gpu_ms": gpu_st,
                                "wall_ms": wall_st,
                                "peak_vram_gib": round(
                                    torch.cuda.max_memory_allocated(device) / (1024.0 ** 3), 4
                                ),
                            },
                        )
                        append_jsonl(rec_path, rec)
                        all_records.append(rec)

                    if (rk_gp,) not in completed:
                        engine._restore_mutable_state_after_capture(snap_init, slots)

                        def _replay_once() -> Any:
                            return engine.decode_step(tok_batch, req_ids, use_cuda_graph=True)

                        # Unified CUPTI profiling path — fail-closed if torch.profiler yields 0 kernels
                        # (no silent fallback to an incompatible backend).
                        gp_res = _profile_cuda_step_with_torch_profiler(
                            _replay_once,
                            n_steps=cupti_profile_steps,
                            clean_wall_ms=max(1e-6, graph_clean_wall_ms),
                        )

                        st_val = gp_res.pop("status")
                        err_c = gp_res.pop("error_code", None)
                        err_d = gp_res.pop("error_detail", None)
                        gp_res.update(
                            {
                                "batch_size": b,
                                "context_len": l_ctx,
                                "num_groups": g,
                                "exec_mode": "cuda_graph",
                            }
                        )
                        rec = make_r5_record(
                            part="a1_breakdown",
                            record_key=rk_gp,
                            gpu_tag=gpu_tag,
                            mode=mode,
                            measurement_mode=MEASUREMENT_MODE_COMPONENT_PROFILE,
                            status=st_val,
                            payload=gp_res,
                            error_code=err_c,
                            error_detail=err_d,
                        )
                        append_jsonl(rec_path, rec)
                        all_records.append(rec)
                    engine.release_cuda_graph()
                except Exception as exc:
                    st_fail = STATUS_OOM if is_oom_error(exc) else STATUS_NOT_COLLECTED
                    for rk_f, mm_f in (
                        (rk_gc, MEASUREMENT_MODE_CLEAN_TIMING),
                        (rk_gp, MEASUREMENT_MODE_COMPONENT_PROFILE),
                    ):
                        if (rk_f,) not in completed:
                            rec = make_r5_record(
                                part="a1_breakdown",
                                record_key=rk_f,
                                gpu_tag=gpu_tag,
                                mode=mode,
                                measurement_mode=mm_f,
                                status=st_fail,
                                payload={
                                    "batch_size": b,
                                    "context_len": l_ctx,
                                    "num_groups": g,
                                    "exec_mode": "cuda_graph",
                                },
                                error_code="CUDA_GRAPH_FAILED",
                                error_detail=repr(exc),
                            )
                            append_jsonl(rec_path, rec)
                            all_records.append(rec)
            else:
                # CPU synthetic mode: mark cuda_graph cleanly as not_collected
                for rk_f, mm_f in (
                    (rk_gc, MEASUREMENT_MODE_CLEAN_TIMING),
                    (rk_gp, MEASUREMENT_MODE_COMPONENT_PROFILE),
                ):
                    if (rk_f,) not in completed:
                        rec = make_r5_record(
                            part="a1_breakdown",
                            record_key=rk_f,
                            gpu_tag=gpu_tag,
                            mode=mode,
                            measurement_mode=mm_f,
                            status=STATUS_NOT_COLLECTED,
                            payload={
                                "batch_size": b,
                                "context_len": l_ctx,
                                "num_groups": g,
                                "exec_mode": "cuda_graph",
                            },
                            error_code="NO_CUDA_DEVICE",
                            error_detail="CUDA Graph requires CUDA device",
                        )
                        append_jsonl(rec_path, rec)
                        all_records.append(rec)
        except Exception as exc:
            st_fail = STATUS_OOM if is_oom_error(exc) else STATUS_NOT_COLLECTED
            rec = make_r5_record(
                part="a1_breakdown",
                record_key=f"a1_{cfg_tag}_error",
                gpu_tag=gpu_tag,
                mode=mode,
                measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                status=st_fail,
                payload={"batch_size": b, "context_len": l_ctx, "num_groups": g},
                error_code="A1_CONFIG_FAILED",
                error_detail=repr(exc),
            )
            append_jsonl(rec_path, rec)
            all_records.append(rec)
        finally:
            if engine is not None:
                try:
                    engine.release_cuda_graph()
                except Exception:
                    pass
                del engine
            clear_cuda_memory()

    # Reload full JSONL for summary and run mandatory cross-mode physical invariant QC
    loaded = _load_jsonl_records(rec_path)
    qc_res = validate_a1_cross_mode_invariants(loaded, require_cuda_pairs=(device.type == "cuda"))
    summary = {
        "schema_version": SCHEMA_VERSION_R5,
        "timestamp_utc": utc_now_iso(),
        "part": "a1_breakdown",
        "gpu_tag": gpu_tag,
        "mode": mode,
        "num_records": len(loaded),
        "cross_mode_qc_passed": bool(qc_res["passed"]),
        "cross_mode_qc_violations": list(qc_res["violations"]),
        "cross_mode_qc_pairs_checked": int(qc_res["num_pairs_checked"]),
        "cross_mode_qc_cupti_rows_checked": int(qc_res["num_cupti_rows_checked"]),
        "records": loaded,
    }
    write_json(sum_path, summary)
    return summary


# ---------------------------------------------------------------------------
# Part A2: 3-Guard Serving Ablation + Open-Loop ShareGPT
# ---------------------------------------------------------------------------


def _build_a2_engine(
    *,
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: Sequence[torch.Tensor],
    proj_w: Sequence[Optional[torch.Tensor]],
    policy_name: str,
    hw_params: Dict[str, Any],
    chunk_size: int,
    max_batch_slots: int,
    num_prefixes: int,
    prefix_len: int,
    max_kv_len: int,
    max_suffix_len: int,
    pool_pages: int,
    max_pages_per_req: int,
    device: torch.device,
    dtype: torch.dtype,
    cost_aware_alpha: float = 1.0,
    enable_rollback: bool = False,
) -> Qwen3DualPageEngine:
    pspec = A2_POLICY_SPECS[policy_name]
    pol = pspec["promotion_policy"]
    # Dynamic anchor pool sizing without min(32) hard cap: 1 (W_0) + n_prefixes + max_conc + 4 (+ rollback)
    rollback_extra = int(max_batch_slots) if enable_rollback else 0
    anchor_pool_sz = (
        max(4, 1 + int(num_prefixes) + 2)
        if (pol == "always_dual" and not pspec["auto_promote_shared_prefix"])
        else max(16, 1 + int(num_prefixes) + int(max_batch_slots) + 4 + rollback_extra)
    )
    cfg = clone_config(
        base_cfg,
        chunk_size=chunk_size,
        max_batch_size=max_batch_slots,
        anchor_pool_size=anchor_pool_sz,
        page_pool_size=max(16, pool_pages),
        max_pages_per_request=max(8, max_pages_per_req),
        promotion_policy=pol,
        fixed_merge_k=int(pspec["fixed_merge_k"]),
        cost_aware_alpha=float(cost_aware_alpha),
        alpha_sr=float(cost_aware_alpha),
        promo_latency_ms=float(hw_params["seed_promo_latency_ms"]),
        t_promo_intercept_ms=float(hw_params.get("t_promo_intercept_ms", 5.05)),
        t_promo_slope_ms_per_chunk=float(hw_params.get("t_promo_slope_ms_per_chunk", 1.91)),
        enable_crossover_guard=bool(pspec["enable_crossover_guard"]),
        enable_vram_guard=bool(pspec["enable_vram_guard"]),
        enable_amortization_guard=bool(pspec["enable_amortization_guard"]),
        enable_pool_fasttrack_guard=bool(pspec.get("enable_pool_fasttrack_guard", True)),
        hw_bw_hbm_gbs=float(hw_params["bw_hbm_gbs"]),
        hw_bw_l2_gbs=float(hw_params["bw_l2_gbs"]),
        hw_rho_l2=float(hw_params["rho_l2"]),
        hw_t_launch_ms=float(hw_params["t_launch_ms"]),
        hw_num_ttt_layers=int(base_cfg.num_ttt_layers),
        split_t=recommended_split_t(max(1, int(max_batch_slots))),
    )
    eng = Qwen3DualPageEngine(
        model=model,
        config=cfg,
        conv_w_layers=conv_w,
        proj_w_layers=proj_w,
        backend=str(pspec["backend"]),
        max_kv_len=max_kv_len,
        device=device,
        dtype=dtype,
        shared_prefix_only=True,
        static_kv_max_seq_len=int(prefix_len) + 64,
    )
    eng.register_shared_prefix_cache(max_suffix_len=max_suffix_len)
    return eng


def _run_serving_policy_once(
    *,
    engine: Qwen3DualPageEngine,
    policy_name: str,
    specs: Sequence[RequestSpec],
    default_prefixes: Optional[Dict[Tuple[Any, ...], List[int]]],
    max_conc: int,
    arrival_mode: str,
    hw_counter_pass: bool,
    device: torch.device,
    vram_util_override: float = 0.0,
    lazy_prefix_mount: bool = True,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """Execute one ContinuousBatchingDriver pass (either clean_timing or hw_counter NVML)."""
    import inspect as _inspect

    pspec = A2_POLICY_SPECS[policy_name]
    nvml_mon: Optional[NVMLTimelineMonitor] = None
    nvml_ok = False
    step_cb = None
    if hw_counter_pass:
        nvml_mon = NVMLTimelineMonitor(device_index=0, poll_interval_s=0.10)
        nvml_ok = nvml_mon.init()
        if nvml_ok:
            step_cb = nvml_mon.mark_event

    drv_params = _inspect.signature(ContinuousBatchingDriver.__init__).parameters
    prefix_kwargs: Dict[str, Any] = {}
    if lazy_prefix_mount and "common_prefixes" in drv_params:
        prefix_kwargs["default_prefix_ids"] = None
        prefix_kwargs["common_prefixes"] = default_prefixes
    else:
        prefix_kwargs["default_prefix_ids"] = default_prefixes

    driver = ContinuousBatchingDriver(
        engine,
        max_concurrency=max_conc,
        ttft_slo_ms=DEFAULT_SLO_TIERS["SLO1"][0],
        tpot_slo_ms=DEFAULT_SLO_TIERS["SLO1"][1],
        vram_util_frac=float(vram_util_override),
        use_live_vram_util=bool(pspec["use_live_vram_util"]),
        use_calibrated_amortization=bool(pspec["use_calibrated_amortization"]),
        auto_promote_shared_prefix=bool(pspec["auto_promote_shared_prefix"]),
        auto_promote_min_prefix_len=16,
        auto_promote_min_fanout=2,
        async_promotion=False,  # Option B v2.1: honest synchronous promotion only
        arrival_mode=arrival_mode,
        slo_tiers=DEFAULT_SLO_TIERS,
        step_event_callback=step_cb,
        **prefix_kwargs,
    )

    if nvml_mon is not None and nvml_ok:
        nvml_mon.start()
    try:
        res = driver.run(specs)
    finally:
        nvml_payload: Optional[Dict[str, Any]] = None
        if nvml_mon is not None:
            if nvml_ok:
                nvml_mon.stop()
                samples = list(nvml_mon.samples)
                energy_stats = integrate_nvml_energy_j(samples)
                j_tok = compute_joules_per_token(
                    energy_stats.get("total_energy_j"), int(res.get("total_generated_tokens", 0))
                )
                nvml_payload = {
                    "nvml_available": True,
                    "total_energy_j": energy_stats.get("total_energy_j"),
                    "j_per_tok": j_tok,
                    "power_w_mean": energy_stats.get("power_w_mean"),
                    "power_w_max": energy_stats.get("power_w_max"),
                    "sm_util_pct_mean": energy_stats.get("sm_util_pct_mean"),
                    "sm_util_pct_max": energy_stats.get("sm_util_pct_max"),
                    "vram_pct_max": energy_stats.get("vram_pct_max"),
                    "nvml_sample_count": len(samples),
                }
            else:
                nvml_payload = {"nvml_available": False, "error": "pynvml_unavailable"}
            nvml_mon.shutdown()
    return res, nvml_payload


def _extract_a2_metrics(
    res: Dict[str, Any],
    *,
    workload: str,
    policy_name: str,
    seed: int,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    slo1 = res.get("slo_tiers", {}).get("SLO1", {})
    slo2 = res.get("slo_tiers", {}).get("SLO2", {})
    tok_s = float(res.get("throughput_tok_per_s", 0.0))
    peak_gib = float(res.get("peak_vram_gib", 0.0))
    out: Dict[str, Any] = {
        "workload": workload,
        "policy": policy_name,
        "backend": res.get("backend"),
        "promotion_policy": res.get("promotion_policy"),
        "seed": int(seed),
        "num_requests": int(res.get("num_requests", 0)),
        "completed_requests": int(res.get("completed_requests", 0)),
        "total_generated_tokens": int(res.get("total_generated_tokens", 0)),
        "total_wall_ms": round(float(res.get("total_wall_ms", 0.0)), 3),
        "throughput_tok_per_s": round(tok_s, 3),
        "tokens_per_gb_s": round(compute_tokens_per_gb_s(tok_s, peak_gib), 4),
        "ttft_p50_ms": round(float(res.get("ttft_p50_ms", 0.0)), 3),
        "ttft_p95_ms": round(float(res.get("ttft_p95_ms", 0.0)), 3),
        "queue_wait_p50_ms": round(float(res.get("queue_wait_p50_ms", 0.0)), 3),
        "queue_wait_p95_ms": round(float(res.get("queue_wait_p95_ms", 0.0)), 3),
        "tpot_p50_ms": round(float(res.get("tpot_p50_ms", 0.0)), 3),
        "tpot_p95_ms": round(float(res.get("tpot_p95_ms", 0.0)), 3),
        "tpot_p99_ms": round(float(res.get("tpot_p99_ms", 0.0)), 3),
        "req_tpot_p95_ms": round(float(res.get("req_tpot_p95_ms", 0.0)), 3),
        "peak_vram_gib": round(peak_gib, 4),
        "slo1_attainment_p95": slo1.get("joint_slo_attainment_p95", 0.0),
        "slo1_goodput_p95_req_s": slo1.get("goodput_req_per_s_p95", 0.0),
        "slo2_attainment_p95": slo2.get("joint_slo_attainment_p95", 0.0),
        "slo2_goodput_p95_req_s": slo2.get("goodput_req_per_s_p95", 0.0),
        "promotions": int(res.get("promotions", 0)),
        "auto_promoted_prefixes": int(res.get("auto_promoted_prefixes", 0)),
        "zero_flop_commits": int(res.get("zero_flop_commits", 0)),
        "promote_ms": round(float(res.get("timings", {}).get("promote_ms", 0.0)), 3),
        "decode_ms": round(float(res.get("timings", {}).get("decode_ms", 0.0)), 3),
        "prefill_ms": round(float(res.get("timings", {}).get("prefill_ms", 0.0)), 3),
        "crossover_guard_blocks": int(res.get("crossover_guard_blocks", 0)),
        "vram_guard_blocks": int(res.get("vram_guard_blocks", 0)),
        "amort_guard_blocks": int(res.get("amort_guard_blocks", 0)),
        "controller_decision_calls": int(res.get("controller_decision_calls", 0)),
        "controller_decision_us_total": float(res.get("controller_decision_us_total", 0.0)),
        "controller_decision_us_per_step": float(res.get("controller_decision_us_per_step", 0.0)),
        "controller_metadata_bytes": int(res.get("controller_metadata_bytes", 0)),
        "max_live_vram_util_frac": float(res.get("max_live_vram_util_frac", 0.0)),
        "final_ema_promo_latency_ms": float(res.get("final_ema_promo_latency_ms", 0.0)),
    }
    if extra:
        out.update(extra)
    return out


def run_a2_guards(
    *,
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: Sequence[torch.Tensor],
    proj_w: Sequence[Optional[torch.Tensor]],
    device: torch.device,
    dtype: torch.dtype,
    gpu_tag: str,
    mode: str,
    out_dir: Path,
    seed: int,
    synthetic: bool,
    resume: bool,
    a2_workload: str = "all",
    max_batch_seconds: float = 0.0,
    start_monotonic: Optional[float] = None,
) -> Dict[str, Any]:
    """Run Round 5 Part A2: 3-Guard serving ablation on `w5_guard_stress` + `sharegpt_guard_openloop`."""
    a2_dir = ensure_dir(out_dir / "a2_guards")
    rec_path = a2_dir / "r5_a2_records.jsonl"
    l2_path = a2_dir / "r5_a2_per_request.jsonl.gz"
    sum_path = a2_dir / "r5_a2_summary.json"
    if not resume:
        for p in (rec_path, l2_path):
            if p.exists():
                p.unlink()
    completed = load_completed_keys(rec_path, ("record_key",)) if resume else set()
    clean_wall_ref: Dict[Tuple[str, str, int], Tuple[float, float]] = {}
    if resume and rec_path.exists():
        for prev in _load_jsonl_records(rec_path):
            if prev.get("measurement_mode") == MEASUREMENT_MODE_CLEAN_TIMING and prev.get("status") == STATUS_COLLECTED:
                wl_p = str(prev.get("workload", ""))
                pol_p = str(prev.get("policy", ""))
                s_p = prev.get("seed")
                tw = prev.get("total_wall_ms")
                tp = prev.get("tpot_p95_ms")
                if wl_p and pol_p and s_p is not None and tw is not None and tp is not None:
                    clean_wall_ref[(wl_p, pol_p, int(s_p))] = (float(tw), float(tp))

    t_start = time.monotonic() if start_monotonic is None else float(start_monotonic)
    hw_params = get_calibrated_hw_params(gpu_tag)
    chunk_size = base_cfg.chunk_size

    # --- Workload 1: w5_guard_stress ---
    w5_seeds = (
        []
        if a2_workload == "sharegpt"
        else ([seed] if (mode == "smoke" or synthetic) else [seed, seed + 1, seed + 2])
    )

    for s_val in w5_seeds:
        if _budget_exceeded(t_start, max_batch_seconds):
            break
        specs, default_prefixes, w5_meta = build_w5_guard_stress_specs(
            mode=mode, gpu_tag=gpu_tag, seed=s_val, chunk_size=chunk_size, synthetic=synthetic
        )
        max_conc = int(w5_meta["max_conc"])
        n_prefixes = len(default_prefixes)
        prefix_len = int(w5_meta["prefix_len"])
        max_suf = int(w5_meta["max_suffix_len"])
        # Dummy prefix owners do NOT occupy active user SuffixKV slots (SharedPrefixKVCache adds +1 pad_slot)
        max_batch_slots = max_conc
        pool_pages = compute_w5_pool_pages(
            specs, prefix_len=prefix_len, chunk_size=chunk_size, max_conc=max_conc
        )
        max_pages_req = max(12, (prefix_len + max_suf) // chunk_size + 6)
        # In synthetic CPU mode (no GPU memory), supply 0.85 so Guard 2 is also exercisable in unit tests
        vram_fallback = 0.85 if synthetic else 0.0

        for pol in W5_POLICIES:
            if _budget_exceeded(t_start, max_batch_seconds):
                break
            rk_clean = f"a2_w5_{pol}_s{s_val}_clean"
            if (rk_clean,) not in completed:
                clear_cuda_memory()
                eng: Optional[Qwen3DualPageEngine] = None
                try:
                    eng = _build_a2_engine(
                        model=model,
                        base_cfg=base_cfg,
                        conv_w=conv_w,
                        proj_w=proj_w,
                        policy_name=pol,
                        hw_params=hw_params,
                        chunk_size=chunk_size,
                        max_batch_slots=max_batch_slots,
                        num_prefixes=n_prefixes,
                        prefix_len=prefix_len,
                        max_kv_len=prefix_len + max_suf + 64,
                        max_suffix_len=max_suf + 32,
                        pool_pages=pool_pages,
                        max_pages_per_req=max_pages_req,
                        device=device,
                        dtype=dtype,
                    )
                    if device.type == "cuda":
                        _warmup_engine_for_serving(
                            eng,
                            prefix_len=prefix_len,
                            chunk_size=chunk_size,
                            max_conc=max_conc,
                            max_suffix_len=max_suf + 32,
                            device=device,
                        )
                    res, _ = _run_serving_policy_once(
                        engine=eng,
                        policy_name=pol,
                        specs=specs,
                        default_prefixes=default_prefixes,
                        max_conc=max_conc,
                        arrival_mode="logical_step",
                        hw_counter_pass=False,
                        device=device,
                        vram_util_override=vram_fallback,
                    )
                    payload = _extract_a2_metrics(
                        res,
                        workload="w5_guard_stress",
                        policy_name=pol,
                        seed=s_val,
                        extra={"workload_meta": w5_meta, "pool_pages": pool_pages},
                    )
                    clean_wall_ref[("w5_guard_stress", pol, s_val)] = (
                        float(res["total_wall_ms"]),
                        float(res["tpot_p95_ms"]),
                    )
                    rec = make_r5_record(
                        part="a2_guards",
                        record_key=rk_clean,
                        gpu_tag=gpu_tag,
                        mode=mode,
                        measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                        status=STATUS_COLLECTED,
                        payload=payload,
                    )
                    append_jsonl(rec_path, rec)
                    append_jsonl_gz(
                        l2_path,
                        {
                            "record_key": rk_clean,
                            "workload": "w5_guard_stress",
                            "policy": pol,
                            "seed": s_val,
                            "per_request_metrics": res.get("per_request_metrics", []),
                        },
                    )
                except Exception as exc:
                    st_fail = STATUS_OOM if is_oom_error(exc) else STATUS_NOT_COLLECTED
                    append_jsonl(
                        rec_path,
                        make_r5_record(
                            part="a2_guards",
                            record_key=rk_clean,
                            gpu_tag=gpu_tag,
                            mode=mode,
                            measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                            status=st_fail,
                            payload={"workload": "w5_guard_stress", "policy": pol, "seed": s_val},
                            error_code="A2_W5_FAILED",
                            error_detail=repr(exc),
                        ),
                    )
                finally:
                    if eng is not None:
                        del eng
                    clear_cuda_memory()

            # Decoupled NVML hw_counter pass on first seed only
            if s_val == w5_seeds[0] and not _budget_exceeded(t_start, max_batch_seconds):
                rk_hw = f"a2_w5_{pol}_s{s_val}_nvml"
                if (rk_hw,) not in completed:
                    clear_cuda_memory()
                    eng = None
                    try:
                        eng = _build_a2_engine(
                            model=model,
                            base_cfg=base_cfg,
                            conv_w=conv_w,
                            proj_w=proj_w,
                            policy_name=pol,
                            hw_params=hw_params,
                            chunk_size=chunk_size,
                            max_batch_slots=max_batch_slots,
                            num_prefixes=n_prefixes,
                            prefix_len=prefix_len,
                            max_kv_len=prefix_len + max_suf + 64,
                            max_suffix_len=max_suf + 32,
                            pool_pages=pool_pages,
                            max_pages_per_req=max_pages_req,
                            device=device,
                            dtype=dtype,
                        )
                        if device.type == "cuda":
                            _warmup_engine_for_serving(
                                eng,
                                prefix_len=prefix_len,
                                chunk_size=chunk_size,
                                max_conc=max_conc,
                                max_suffix_len=max_suf + 32,
                                device=device,
                            )
                        res_hw, nvml_info = _run_serving_policy_once(
                            engine=eng,
                            policy_name=pol,
                            specs=specs,
                            default_prefixes=default_prefixes,
                            max_conc=max_conc,
                            arrival_mode="logical_step",
                            hw_counter_pass=True,
                            device=device,
                            vram_util_override=vram_fallback,
                        )
                        nvml_ok = bool(nvml_info and nvml_info.get("nvml_available"))
                        cw, ct = clean_wall_ref.get(("w5_guard_stress", pol, s_val), (0.0, 0.0))
                        ov_wall = compute_nvml_overhead_ratio(cw, res_hw["total_wall_ms"]) if cw > 0 else None
                        ov_tpot = compute_nvml_overhead_ratio(ct, res_hw["tpot_p95_ms"]) if ct > 0 else None
                        extra_hw = {
                            "nvml_overhead_ratio_wall": ov_wall,
                            "nvml_overhead_ratio_tpot": ov_tpot,
                        }
                        if nvml_ok and nvml_info is not None:
                            extra_hw.update(nvml_info)
                        payload_hw = _extract_a2_metrics(
                            res_hw,
                            workload="w5_guard_stress",
                            policy_name=pol,
                            seed=s_val,
                            extra=extra_hw,
                        )
                        append_jsonl(
                            rec_path,
                            make_r5_record(
                                part="a2_guards",
                                record_key=rk_hw,
                                gpu_tag=gpu_tag,
                                mode=mode,
                                measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                                status=STATUS_COLLECTED if nvml_ok else STATUS_NOT_COLLECTED,
                                payload=payload_hw,
                                error_code=None if nvml_ok else "NVML_UNAVAILABLE",
                                error_detail=None if nvml_ok else "pynvml unavailable or init failed",
                            ),
                        )
                    except Exception as exc:
                        st_fail = STATUS_OOM if is_oom_error(exc) else STATUS_NOT_COLLECTED
                        append_jsonl(
                            rec_path,
                            make_r5_record(
                                part="a2_guards",
                                record_key=rk_hw,
                                gpu_tag=gpu_tag,
                                mode=mode,
                                measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                                status=st_fail,
                                payload={"workload": "w5_guard_stress", "policy": pol, "seed": s_val},
                                error_code="A2_W5_NVML_FAILED",
                                error_detail=repr(exc),
                            ),
                        )
                    finally:
                        if eng is not None:
                            del eng
                        clear_cuda_memory()

    # --- Workload 2: sharegpt_guard_openloop ---
    if synthetic:
        sg_seeds = [seed]
        sg_n_reqs = 12
        sg_prefix_len = 2 * chunk_size
        sg_max_suf = 3 * chunk_size
        sg_max_gen = 24
        sg_max_conc = 6
        sg_qps = 2.0
        sg_n_prefixes = 3
        sg_cap_gib = 1.0
    elif mode == "smoke" or gpu_tag == "l4":
        sg_seeds = [seed]
        sg_n_reqs = 24
        sg_prefix_len = 2048
        sg_max_suf = 3072
        sg_max_gen = 128
        sg_max_conc = 8
        sg_qps = 0.75
        sg_n_prefixes = 3
        sg_cap_gib = 6.5
    else:
        sg_seeds = [seed, seed + 1]
        sg_n_reqs = 64
        sg_prefix_len = 4096
        sg_max_suf = 3072
        sg_max_gen = 256
        sg_max_conc = 16
        sg_qps = 1.0
        sg_n_prefixes = 4
        sg_cap_gib = 16.0

    if a2_workload == "w5":
        sg_seeds = []

    for s_val in sg_seeds:
        if _budget_exceeded(t_start, max_batch_seconds):
            break
        sg_specs, sg_prefixes, sg_max_suf_seen, sg_source = build_r5_sharegpt_long_specs(
            num_reqs=sg_n_reqs,
            target_qps=sg_qps,
            prefix_len=sg_prefix_len,
            chunk_size=chunk_size,
            max_conc=sg_max_conc,
            max_suffix_cap=sg_max_suf,
            max_gen_cap=sg_max_gen,
            n_prefixes=sg_n_prefixes,
            seed=s_val,
            synthetic_tiny=synthetic,
            allow_network=True if not synthetic else False,
            min_long_frac=0.35,
        )
        sg_cdf = summarize_r4_trace(
            "sharegpt",
            sg_specs,
            sg_prefixes,
            sg_prefix_len,
            target_qps=sg_qps,
            trace_source=sg_source,
        )
        # Dummy prefix owners do NOT occupy active user SuffixKV slots
        max_batch_slots = sg_max_conc
        pool_pages, max_pages_req = _compute_pool_pages(
            sg_specs,
            num_shared_prefixes=sg_n_prefixes,
            prefix_len=sg_prefix_len,
            chunk_size=chunk_size,
            phys_size=chunk_size,
            max_conc=sg_max_conc,
            cap_gib=sg_cap_gib,
            base_cfg=base_cfg,
            prefix_promoted=False,
        )

        for pol in SHAREGPT_POLICIES:
            if _budget_exceeded(t_start, max_batch_seconds):
                break
            rk_clean = f"a2_sharegpt_{pol}_s{s_val}_clean"
            if (rk_clean,) not in completed:
                clear_cuda_memory()
                eng = None
                try:
                    eng = _build_a2_engine(
                        model=model,
                        base_cfg=base_cfg,
                        conv_w=conv_w,
                        proj_w=proj_w,
                        policy_name=pol,
                        hw_params=hw_params,
                        chunk_size=chunk_size,
                        max_batch_slots=max_batch_slots,
                        num_prefixes=sg_n_prefixes,
                        prefix_len=sg_prefix_len,
                        max_kv_len=sg_prefix_len + sg_max_suf_seen + 64,
                        max_suffix_len=sg_max_suf_seen + 32,
                        pool_pages=pool_pages,
                        max_pages_per_req=max_pages_req,
                        device=device,
                        dtype=dtype,
                    )
                    if device.type == "cuda":
                        _warmup_engine_for_serving(
                            eng,
                            prefix_len=sg_prefix_len,
                            chunk_size=chunk_size,
                            max_conc=sg_max_conc,
                            max_suffix_len=sg_max_suf_seen + 32,
                            device=device,
                        )
                    res, _ = _run_serving_policy_once(
                        engine=eng,
                        policy_name=pol,
                        specs=sg_specs,
                        default_prefixes=sg_prefixes,
                        max_conc=sg_max_conc,
                        arrival_mode="wall_clock",
                        hw_counter_pass=False,
                        device=device,
                    )
                    payload = _extract_a2_metrics(
                        res,
                        workload="sharegpt_guard_openloop",
                        policy_name=pol,
                        seed=s_val,
                        extra={
                            "qps": sg_qps,
                            "prefix_len": sg_prefix_len,
                            "max_suffix_cap": sg_max_suf,
                            "max_conc": sg_max_conc,
                            "trace_source": sg_source,
                            "trace_cdf": sg_cdf,
                        },
                    )
                    clean_wall_ref[("sharegpt_guard_openloop", pol, s_val)] = (
                        float(res["total_wall_ms"]),
                        float(res["tpot_p95_ms"]),
                    )
                    append_jsonl(
                        rec_path,
                        make_r5_record(
                            part="a2_guards",
                            record_key=rk_clean,
                            gpu_tag=gpu_tag,
                            mode=mode,
                            measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                            status=STATUS_COLLECTED,
                            payload=payload,
                        ),
                    )
                    append_jsonl_gz(
                        l2_path,
                        {
                            "record_key": rk_clean,
                            "workload": "sharegpt_guard_openloop",
                            "policy": pol,
                            "seed": s_val,
                            "per_request_metrics": res.get("per_request_metrics", []),
                        },
                    )
                except Exception as exc:
                    st_fail = STATUS_OOM if is_oom_error(exc) else STATUS_NOT_COLLECTED
                    append_jsonl(
                        rec_path,
                        make_r5_record(
                            part="a2_guards",
                            record_key=rk_clean,
                            gpu_tag=gpu_tag,
                            mode=mode,
                            measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                            status=st_fail,
                            payload={"workload": "sharegpt_guard_openloop", "policy": pol, "seed": s_val},
                            error_code="A2_SHAREGPT_FAILED",
                            error_detail=repr(exc),
                        ),
                    )
                finally:
                    if eng is not None:
                        del eng
                    clear_cuda_memory()

            # Decoupled NVML pass on first seed
            if s_val == sg_seeds[0] and not _budget_exceeded(t_start, max_batch_seconds):
                rk_hw = f"a2_sharegpt_{pol}_s{s_val}_nvml"
                if (rk_hw,) not in completed:
                    clear_cuda_memory()
                    eng = None
                    try:
                        eng = _build_a2_engine(
                            model=model,
                            base_cfg=base_cfg,
                            conv_w=conv_w,
                            proj_w=proj_w,
                            policy_name=pol,
                            hw_params=hw_params,
                            chunk_size=chunk_size,
                            max_batch_slots=max_batch_slots,
                            num_prefixes=sg_n_prefixes,
                            prefix_len=sg_prefix_len,
                            max_kv_len=sg_prefix_len + sg_max_suf_seen + 64,
                            max_suffix_len=sg_max_suf_seen + 32,
                            pool_pages=pool_pages,
                            max_pages_per_req=max_pages_req,
                            device=device,
                            dtype=dtype,
                        )
                        if device.type == "cuda":
                            _warmup_engine_for_serving(
                                eng,
                                prefix_len=sg_prefix_len,
                                chunk_size=chunk_size,
                                max_conc=sg_max_conc,
                                max_suffix_len=sg_max_suf_seen + 32,
                                device=device,
                            )
                        res_hw, nvml_info = _run_serving_policy_once(
                            engine=eng,
                            policy_name=pol,
                            specs=sg_specs,
                            default_prefixes=sg_prefixes,
                            max_conc=sg_max_conc,
                            arrival_mode="wall_clock",
                            hw_counter_pass=True,
                            device=device,
                        )
                        nvml_ok = bool(nvml_info and nvml_info.get("nvml_available"))
                        cw, ct = clean_wall_ref.get(("sharegpt_guard_openloop", pol, s_val), (0.0, 0.0))
                        extra_hw = {
                            "qps": sg_qps,
                            "nvml_overhead_ratio_wall": compute_nvml_overhead_ratio(cw, res_hw["total_wall_ms"])
                            if cw > 0
                            else None,
                            "nvml_overhead_ratio_tpot": compute_nvml_overhead_ratio(ct, res_hw["tpot_p95_ms"])
                            if ct > 0
                            else None,
                        }
                        if nvml_ok and nvml_info is not None:
                            extra_hw.update(nvml_info)
                        payload_hw = _extract_a2_metrics(
                            res_hw,
                            workload="sharegpt_guard_openloop",
                            policy_name=pol,
                            seed=s_val,
                            extra=extra_hw,
                        )
                        append_jsonl(
                            rec_path,
                            make_r5_record(
                                part="a2_guards",
                                record_key=rk_hw,
                                gpu_tag=gpu_tag,
                                mode=mode,
                                measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                                status=STATUS_COLLECTED if nvml_ok else STATUS_NOT_COLLECTED,
                                payload=payload_hw,
                                error_code=None if nvml_ok else "NVML_UNAVAILABLE",
                                error_detail=None if nvml_ok else "pynvml unavailable or init failed",
                            ),
                        )
                    except Exception as exc:
                        st_fail = STATUS_OOM if is_oom_error(exc) else STATUS_NOT_COLLECTED
                        append_jsonl(
                            rec_path,
                            make_r5_record(
                                part="a2_guards",
                                record_key=rk_hw,
                                gpu_tag=gpu_tag,
                                mode=mode,
                                measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                                status=st_fail,
                                payload={"workload": "sharegpt_guard_openloop", "policy": pol, "seed": s_val},
                                error_code="A2_SHAREGPT_NVML_FAILED",
                                error_detail=repr(exc),
                            ),
                        )
                    finally:
                        if eng is not None:
                            del eng
                        clear_cuda_memory()

    loaded = _load_jsonl_records(rec_path)
    summary = {
        "schema_version": SCHEMA_VERSION_R5,
        "timestamp_utc": utc_now_iso(),
        "part": "a2_guards",
        "gpu_tag": gpu_tag,
        "mode": mode,
        "calibrated_hw_params": hw_params,
        "num_records": len(loaded),
        "records": loaded,
    }
    write_json(sum_path, summary)
    return summary


# ---------------------------------------------------------------------------
# Part A3: Near-Boundary Non-Cancelling Kernel Sweep + Live Alpha Sweep
# ---------------------------------------------------------------------------


def _measure_1layer_promo_ms(
    *,
    context_len: int,
    chunk_size: int,
    d_ff: int,
    d_model: int,
    device: torch.device,
    warmup: int = 3,
    iters: int = 8,
    trials: int = 5,
) -> float:
    """Measure real 1-layer Dual -> Primal promotion latency (ms) matching `manager.py` BF16 TC GEMM."""
    t_len = max(1, int(context_len))
    t_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    z_cat = torch.randn((t_len, d_ff), device=device, dtype=t_dtype)
    y_cat = torch.randn((t_len, d_model), device=device, dtype=t_dtype)
    proj_w = torch.randn((d_model, d_model), device=device, dtype=t_dtype)
    w0 = torch.randn((d_model, d_ff), device=device, dtype=t_dtype)

    def _promo_1l() -> torch.Tensor:
        # Matches manager._materialize_chunks_into_anchor Track T1 BF16 Tensor-Core GEMM path
        v_cat = torch.mm(y_cat, proj_w)
        delta_f32 = torch.mm(v_cat.T, z_cat).float()
        return (w0.float() + delta_f32).to(t_dtype)

    if device.type == "cuda":
        lat = _time_cuda_trials(_promo_1l, warmup=warmup, iters_per_trial=iters, n_trials=trials)
        val = float(lat["median_ms"])
    else:
        for _ in range(2):
            _promo_1l()
        t0 = time.perf_counter()
        for _ in range(3):
            _promo_1l()
        val = (time.perf_counter() - t0) * 1000.0 / 3.0
    del z_cat, y_cat, proj_w, w0
    return val


def run_a3_noise(
    *,
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: Sequence[torch.Tensor],
    proj_w: Sequence[Optional[torch.Tensor]],
    device: torch.device,
    dtype: torch.dtype,
    gpu_tag: str,
    mode: str,
    out_dir: Path,
    seed: int,
    synthetic: bool,
    resume: bool,
    max_batch_seconds: float = 0.0,
    start_monotonic: Optional[float] = None,
) -> Dict[str, Any]:
    """Run Round 5 Part A3: A3a near-boundary non-cancelling kernel sweep + A3b live alpha sweep."""
    a3_dir = ensure_dir(out_dir / "a3_noise")
    rec_path = a3_dir / "r5_a3_records.jsonl"
    sum_path = a3_dir / "r5_a3_summary.json"
    if not resume and rec_path.exists():
        rec_path.unlink()
    completed = load_completed_keys(rec_path, ("record_key",)) if resume else set()
    t_start = time.monotonic() if start_monotonic is None else float(start_monotonic)

    hw_params = get_calibrated_hw_params(gpu_tag)
    model_params = AnchorDualModelParams(
        bw_hbm_gbs=hw_params["bw_hbm_gbs"],
        bw_l2_gbs=hw_params["bw_l2_gbs"],
        rho_l2=hw_params["rho_l2"],
        t_launch_ms=hw_params["t_launch_ms"],
    )
    d_ff = base_cfg.d_ff
    d_model = base_cfg.d_model
    chunk_size = base_cfg.chunk_size

    # ---- A3a: Near-Boundary Non-Cancelling Kernel Sweep ----
    grid = build_a3a_grid(mode, synthetic=synthetic)
    if synthetic:
        trials, iters, warmup = 3, 3, 2
    elif mode == "smoke":
        trials, iters, warmup = 5, 8, 5
    else:
        trials, iters, warmup = 7, 10, 5

    # Hydrate already-measured paired_points from disk on resume so GPU work is never repeated
    paired_by_key: Dict[str, Dict[str, Any]] = {}
    if resume and rec_path.exists():
        for prev in _load_jsonl_records(rec_path):
            rk_p = str(prev.get("record_key", ""))
            if rk_p.startswith("a3a_pair_") and prev.get("status") == STATUS_COLLECTED:
                paired_by_key[rk_p] = {
                    "batch_size": int(prev["batch_size"]),
                    "context_len": int(prev["context_len"]),
                    "g_dual": int(prev["g_dual"]),
                    "g_primal": int(prev["g_primal"]),
                    "d_ff": int(prev.get("d_ff", d_ff)),
                    "d_model": int(prev.get("d_model", d_model)),
                    "dual_actual_ms": float(prev["dual_actual_ms"]),
                    "primal_actual_ms": float(prev["primal_actual_ms"]),
                    "promo_actual_ms": float(prev.get("promo_actual_ms", 0.0)),
                }

    missing_items = [
        it
        for it in grid
        if f"a3a_pair_B{it['batch_size']}_G{it['g_dual']}_L{it['context_len']}" not in paired_by_key
    ]

    promo_cache: Dict[int, float] = {}
    primal_cache: Dict[int, float] = {}

    if device.type == "cuda" and missing_items:
        w0_mat = torch.randn((d_model, d_ff), device=device, dtype=torch.bfloat16)
        w_target_mat = torch.randn((d_model, d_model), device=device, dtype=torch.bfloat16)
        needed_ls = sorted({it["context_len"] for it in missing_items})
        needed_bs = sorted({it["batch_size"] for it in missing_items})

        for l_ctx in needed_ls:
            if _budget_exceeded(t_start, max_batch_seconds):
                break
            clear_cuda_memory()
            promo_cache[l_ctx] = _measure_1layer_promo_ms(
                context_len=l_ctx,
                chunk_size=chunk_size,
                d_ff=d_ff,
                d_model=d_model,
                device=device,
                warmup=3,
                iters=6,
                trials=5,
            )

        for b_a in needed_bs:
            if _budget_exceeded(t_start, max_batch_seconds):
                break
            clear_cuda_memory()
            tp = _make_primal_tensors(
                batch_size=b_a,
                num_groups=b_a,  # Diverged CoW Primal: G_primal = B_a
                d_ff=d_ff,
                d_model=d_model,
            )

            def _call_primal_full() -> torch.Tensor:
                base_out = torch.matmul(tp["z"], w0_mat.T).float()
                delta_out = paged_primal_fp32_readout(
                    tp["z"],
                    tp["delta_pool"],
                    tp["slot_ids"],
                    index_map=tp["index_map"],
                    out_dtype=torch.float32,
                )
                return (base_out + delta_out).to(torch.bfloat16)

            p_lat = _time_cuda_trials(_call_primal_full, warmup=warmup, iters_per_trial=iters, n_trials=trials)
            primal_cache[b_a] = float(p_lat["median_ms"])
            del tp
            clear_cuda_memory()

        for it in missing_items:
            if _budget_exceeded(t_start, max_batch_seconds):
                break
            b_a = it["batch_size"]
            g_dual = it["g_dual"]
            l_ctx = it["context_len"]
            if b_a not in primal_cache or l_ctx not in promo_cache:
                continue
            rk = f"a3a_pair_B{b_a}_G{g_dual}_L{l_ctx}"
            ps = 256 if (l_ctx % chunk_size != 0) else chunk_size
            td = _make_dual_tensors(
                batch_size=b_a,
                context_len=l_ctx,
                num_groups=g_dual,
                chunk_size=chunk_size,
                d_ff=d_ff,
                d_model=d_model,
                page_size=ps,
            )

            def _call_dual_full() -> torch.Tensor:
                base_out = torch.matmul(td["z"], w0_mat.T).float()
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
                dual_out = torch.matmul(u_f32.to(torch.bfloat16), w_target_mat).float()
                return (base_out + dual_out).to(torch.bfloat16)

            d_lat = _time_cuda_trials(_call_dual_full, warmup=warmup, iters_per_trial=iters, n_trials=trials)
            dual_ms = float(d_lat["median_ms"])
            primal_ms = primal_cache[b_a]
            promo_ms = promo_cache[l_ctx]
            pt = {
                "batch_size": b_a,
                "context_len": l_ctx,
                "g_dual": g_dual,
                "g_primal": b_a,
                "d_ff": d_ff,
                "d_model": d_model,
                "dual_actual_ms": round(dual_ms, 5),
                "primal_actual_ms": round(primal_ms, 5),
                "promo_actual_ms": round(promo_ms, 5),
                "dual_cv_pct": _extract_cv_pct(d_lat),
            }
            paired_by_key[rk] = pt
            if (rk,) not in completed:
                append_jsonl(
                    rec_path,
                    make_r5_record(
                        part="a3_noise",
                        record_key=rk,
                        gpu_tag=gpu_tag,
                        mode=mode,
                        measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                        status=STATUS_COLLECTED,
                        payload=pt,
                    ),
                )
            del td
            clear_cuda_memory()
        del w0_mat, w_target_mat
        clear_cuda_memory()
    elif device.type != "cuda" and missing_items:
        # CPU synthetic path for offline pipeline check
        for l_ctx in sorted({it["context_len"] for it in missing_items}):
            promo_cache[l_ctx] = _measure_1layer_promo_ms(
                context_len=l_ctx, chunk_size=chunk_size, d_ff=d_ff, d_model=d_model, device=device
            )
        for it in missing_items:
            b_a = it["batch_size"]
            g_dual = it["g_dual"]
            l_ctx = it["context_len"]
            rk = f"a3a_pair_B{b_a}_G{g_dual}_L{l_ctx}"
            td_p, tp_p = predict_non_cancelling_layer_ms(
                model_params,
                batch_size=b_a,
                context_len=l_ctx,
                g_dual=g_dual,
                g_primal=b_a,
                d_ff=d_ff,
                d_model=d_model,
            )
            pt = {
                "batch_size": b_a,
                "context_len": l_ctx,
                "g_dual": g_dual,
                "g_primal": b_a,
                "d_ff": d_ff,
                "d_model": d_model,
                "dual_actual_ms": round(max(1e-4, td_p), 5),
                "primal_actual_ms": round(max(1e-4, tp_p), 5),
                "promo_actual_ms": round(promo_cache[l_ctx], 5),
            }
            paired_by_key[rk] = pt

    paired_points = [
        paired_by_key[f"a3a_pair_B{it['batch_size']}_G{it['g_dual']}_L{it['context_len']}"]
        for it in grid
        if f"a3a_pair_B{it['batch_size']}_G{it['g_dual']}_L{it['context_len']}" in paired_by_key
    ]

    noise_eval = evaluate_non_cancelling_noise_sweep(
        model_params,
        paired_points,
        noise_magnitudes=(0.0, 0.05, 0.10, 0.20, 0.40),
        l_rem_values=(64, 256),
        n_monte_carlo=50,
        seed=seed,
    )
    rk_noise = "a3a_noise_sweep_summary"
    if len(paired_points) == len(grid) and (rk_noise,) not in completed:
        append_jsonl(
            rec_path,
            make_r5_record(
                part="a3_noise",
                record_key=rk_noise,
                gpu_tag=gpu_tag,
                mode=mode,
                measurement_mode=MEASUREMENT_MODE_ANALYTIC_BOUND,
                status=STATUS_COLLECTED,
                payload=noise_eval,
            ),
        )

    # ---- A3b: Live GPU Serving `alpha` Sweep on `w5_guard_stress` ----
    alpha_values = (0.8, 0.9, 1.0, 1.1, 1.2)
    specs, default_prefixes, w5_meta = build_w5_guard_stress_specs(
        mode=mode, gpu_tag=gpu_tag, seed=seed, chunk_size=chunk_size, synthetic=synthetic
    )
    max_conc = int(w5_meta["max_conc"])
    n_prefixes = len(default_prefixes)
    prefix_len = int(w5_meta["prefix_len"])
    max_suf = int(w5_meta["max_suffix_len"])
    # Dummy prefix owners do NOT occupy active user SuffixKV slots
    max_batch_slots = max_conc
    pool_pages = compute_w5_pool_pages(
        specs, prefix_len=prefix_len, chunk_size=chunk_size, max_conc=max_conc
    )
    max_pages_req = max(12, (prefix_len + max_suf) // chunk_size + 6)
    vram_fallback = 0.85 if synthetic else 0.0

    alpha_records: List[Dict[str, Any]] = []
    for alpha in alpha_values:
        if _budget_exceeded(t_start, max_batch_seconds):
            break
        rk_a = f"a3b_alpha_{alpha:.1f}"
        if (rk_a,) in completed:
            continue
        clear_cuda_memory()
        eng: Optional[Qwen3DualPageEngine] = None
        try:
            eng = _build_a2_engine(
                model=model,
                base_cfg=base_cfg,
                conv_w=conv_w,
                proj_w=proj_w,
                policy_name="dp_ca_full",
                hw_params=hw_params,
                chunk_size=chunk_size,
                max_batch_slots=max_batch_slots,
                num_prefixes=n_prefixes,
                prefix_len=prefix_len,
                max_kv_len=prefix_len + max_suf + 64,
                max_suffix_len=max_suf + 32,
                pool_pages=pool_pages,
                max_pages_per_req=max_pages_req,
                device=device,
                dtype=dtype,
                cost_aware_alpha=alpha,
            )
            if device.type == "cuda":
                _warmup_engine_for_serving(
                    eng,
                    prefix_len=prefix_len,
                    chunk_size=chunk_size,
                    max_conc=max_conc,
                    max_suffix_len=max_suf + 32,
                    device=device,
                )
            res, _ = _run_serving_policy_once(
                engine=eng,
                policy_name="dp_ca_full",
                specs=specs,
                default_prefixes=default_prefixes,
                max_conc=max_conc,
                arrival_mode="logical_step",
                hw_counter_pass=False,
                device=device,
                vram_util_override=vram_fallback,
            )
            payload = _extract_a2_metrics(
                res,
                workload="w5_guard_stress",
                policy_name="dp_ca_full",
                seed=seed,
                extra={"cost_aware_alpha": float(alpha)},
            )
            rec = make_r5_record(
                part="a3_noise",
                record_key=rk_a,
                gpu_tag=gpu_tag,
                mode=mode,
                measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                status=STATUS_COLLECTED,
                payload=payload,
            )
            append_jsonl(rec_path, rec)
            alpha_records.append(rec)
        except Exception as exc:
            st_fail = STATUS_OOM if is_oom_error(exc) else STATUS_NOT_COLLECTED
            append_jsonl(
                rec_path,
                make_r5_record(
                    part="a3_noise",
                    record_key=rk_a,
                    gpu_tag=gpu_tag,
                    mode=mode,
                    measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                    status=st_fail,
                    payload={"cost_aware_alpha": float(alpha)},
                    error_code="A3B_ALPHA_FAILED",
                    error_detail=repr(exc),
                ),
            )
        finally:
            if eng is not None:
                del eng
            clear_cuda_memory()

    loaded = _load_jsonl_records(rec_path)
    summary = {
        "schema_version": SCHEMA_VERSION_R5,
        "timestamp_utc": utc_now_iso(),
        "part": "a3_noise",
        "gpu_tag": gpu_tag,
        "mode": mode,
        "calibrated_hw_params": hw_params,
        "a3a_noise_eval": noise_eval,
        "num_records": len(loaded),
        "records": loaded,
    }
    write_json(sum_path, summary)
    return summary


# ---------------------------------------------------------------------------
# Part A4: Clock-Locked 4-Stage Kernel Ladder (P_phys=128 + Real 2-Graph T2)
# ---------------------------------------------------------------------------


def _build_single_layer_manager(
    *,
    batch_size: int,
    context_len: int,
    chunk_size: int,
    physical_page_size: int,
    d_ff: int,
    d_model: int,
    track: str,
    device: torch.device,
) -> Tuple[DualPageStateManager, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct a 1-layer `DualPageStateManager` with `context_len` shared Dual tokens & `P_phys`."""
    sub = chunk_size // physical_page_size
    n_chunks = max(1, context_len // chunk_size)
    t_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    dtype_str = "bfloat16" if device.type == "cuda" else "float32"
    cfg = DualPageConfig(
        d_model=d_model,
        d_ff=d_ff,
        num_hidden_layers=1,
        num_attention_heads=max(4, d_model // 128),
        num_key_value_heads=max(2, d_model // 512),
        head_dim=min(128, d_model // 4),
        ttt_layers=(0,),
        chunk_size=chunk_size,
        physical_page_size=physical_page_size,
        track=track,
        dtype=dtype_str,
        promotion_policy="always_dual",
        max_batch_size=batch_size + 2,
        anchor_pool_size=4,
        page_pool_size=max(64, (n_chunks + 4) * sub + batch_size * (sub * 3 + 4)),
        max_pages_per_request=max(16, (n_chunks + 4) * sub + sub * 3 + 4),
        split_t=recommended_split_t(batch_size, d_ff=d_ff, d_model=d_model),
    )
    w0 = [torch.randn((d_model, d_ff), device=device, dtype=t_dtype) * 0.02]
    cw = [torch.randn((d_model, 1, 5), device=device, dtype=t_dtype) * 0.02]
    pw = [torch.randn((d_model, d_model), device=device, dtype=t_dtype) * 0.02]
    mgr = DualPageStateManager(
        config=cfg,
        w_down_0_layers=w0,
        conv_w_layers=cw,
        proj_w_layers=pw,
        device=device,
        dtype=t_dtype,
    )
    # Populate shared prefix Dual pages (owner req 0, forked zero-copy to 1..B-1)
    mgr.register_request(0)
    z_pre = [torch.randn((context_len, d_ff), device=device, dtype=t_dtype) * 0.02]
    t_pre = [torch.randn((context_len, d_model), device=device, dtype=t_dtype) * 0.02]
    mgr.prefill_chunks(0, z_pre, t_pre, force_dual=True)
    for rid in range(1, batch_size):
        mgr.fork_request(0, rid)
    mgr.ensure_staging_capacity(list(range(batch_size)), lookahead=sub * 2 + 2)
    slots = [mgr._get_meta(rid).slot_id for rid in range(batch_size)]
    slot_ids = torch.tensor(slots, device=device, dtype=torch.int32)
    z_b = torch.randn((batch_size, d_ff), device=device, dtype=t_dtype) * 0.02
    t_b = torch.randn((batch_size, d_model), device=device, dtype=t_dtype) * 0.02
    return mgr, z_b, t_b, slot_ids


def run_a4_stage3_fix(
    *,
    base_cfg: DualPageConfig,
    device: torch.device,
    gpu_tag: str,
    mode: str,
    out_dir: Path,
    lock_clock: bool,
    synthetic: bool,
    resume: bool,
) -> Dict[str, Any]:
    """Run Round 5 Part A4: Clock-locked 4-stage ladder (`P_phys=128` + real 2-Graph T2 Gram clip)
    plus controlled `1-Graph T2` vs `2-Graph T2` vs `1-Graph T1` comparison.
    """
    a4_dir = ensure_dir(out_dir / "a4_stage3_fix")
    rec_path = a4_dir / "r5_a4_records.jsonl"
    sum_path = a4_dir / "r5_a4_summary.json"
    if not resume and rec_path.exists():
        rec_path.unlink()
    completed = load_completed_keys(rec_path, ("record_key",)) if resume else set()

    clock_info: Dict[str, Any] = {"requested": bool(lock_clock), "locked": False}
    if lock_clock and device.type == "cuda":
        clock_info = _try_lock_clocks()
        clock_info["requested"] = True

    d_ff = base_cfg.d_ff
    d_model = base_cfg.d_model
    chunk_size = base_cfg.chunk_size
    if synthetic:
        lad_b, lad_l, p_phys = 4, 64, max(4, chunk_size // 4)
        warmup, iters, trials = 2, 3, 3
    elif mode == "smoke" or gpu_tag == "l4":
        lad_b, lad_l, p_phys = 4, 4096, 128
        warmup, iters, trials = 5, 10, 7
    else:
        lad_b, lad_l, p_phys = 8, 8192, 128
        warmup, iters, trials = 5, 15, 10

    ladder_summary: Dict[str, Any] = {}
    t2_comparison: Dict[str, Any] = {}

    try:
        if device.type != "cuda":
            rec = make_r5_record(
                part="a4_stage3_fix",
                record_key="a4_cpu_not_collected",
                gpu_tag=gpu_tag,
                mode=mode,
                measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                status=STATUS_NOT_COLLECTED,
                payload={"batch_size": lad_b, "context_len": lad_l, "page_size": p_phys},
                error_code="NO_CUDA_DEVICE",
                error_detail="A4 kernel ladder requires CUDA GPU",
            )
            append_jsonl(rec_path, rec)
        else:
            # --- Stages S0, S1, S2 (pure kernel ladder) ---
            simple_stages = [
                (0, "S0_naive_pytorch_dual", dict(g=lad_b, force_pytorch=True, ps=chunk_size)),
                (1, "S1_triton_split_t", dict(g=lad_b, force_pytorch=False, ps=chunk_size)),
                (2, "S2_l2_shared_broadcast", dict(g=1, force_pytorch=False, ps=chunk_size)),
            ]
            s0_med_ms: Optional[float] = None
            for st_idx, st_name, st_cfg in simple_stages:
                rk = f"a4_{st_name}"
                if (rk,) in completed:
                    continue
                clear_cuda_memory()
                try:
                    t = _make_dual_tensors(
                        batch_size=lad_b,
                        context_len=lad_l,
                        num_groups=st_cfg["g"],
                        chunk_size=chunk_size,
                        d_ff=d_ff,
                        d_model=d_model,
                        page_size=st_cfg["ps"],
                    )

                    def _call_s() -> Any:
                        return flash_dual_ttt(
                            t["z"],
                            t["z_pages"],
                            t["y_pages"],
                            t["eta_pages"],
                            t["page_table"],
                            t["num_committed"],
                            t["slot_ids"],
                            slot_eta_table=t["slot_eta_table"],
                            subpages_per_chunk=t["subpages_per_chunk"],
                            split_t=t["split_t"],
                            partial_buf=t["partial_buf"],
                            out_buf=t["out_buf"],
                            out_dtype=torch.float32,
                            force_pytorch=st_cfg["force_pytorch"],
                        )

                    lat = _time_cuda_trials(
                        _call_s,
                        warmup=min(3, warmup) if st_cfg["force_pytorch"] else warmup,
                        iters_per_trial=min(5, iters) if st_cfg["force_pytorch"] else iters,
                        n_trials=trials,
                    )
                    ktel = get_kernel_telemetry()
                    spills_info = extract_kernel_spills(ktel, include_live_aux=True)
                    n_spills = int(spills_info["max_n_spills"])
                    if st_idx == 0:
                        s0_med_ms = float(lat["median_ms"])
                    payload = {
                        "stage_idx": st_idx,
                        "stage_name": st_name,
                        "batch_size": lad_b,
                        "context_len": lad_l,
                        "num_groups": st_cfg["g"],
                        "page_size": st_cfg["ps"],
                        "force_pytorch": st_cfg["force_pytorch"],
                        "used_cuda_graph": False,
                        "median_ms": lat["median_ms"],
                        "mean_ms": lat["mean_ms"],
                        "std_ms": lat.get("std_ms"),
                        "cv_pct": _extract_cv_pct(lat),
                        "n_spills": n_spills,
                        "n_spills_total": int(spills_info["total_n_spills"]),
                        "n_spills_by_kernel": dict(spills_info["by_kernel"]),
                        "speedup_vs_s0": round(s0_med_ms / max(1e-6, float(lat["median_ms"])), 3)
                        if s0_med_ms
                        else 1.0,
                    }
                    ladder_summary[st_name] = payload
                    append_jsonl(
                        rec_path,
                        make_r5_record(
                            part="a4_stage3_fix",
                            record_key=rk,
                            gpu_tag=gpu_tag,
                            mode=mode,
                            measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                            status=STATUS_COLLECTED,
                            payload=payload,
                        ),
                    )
                    del t
                except Exception as exc:
                    append_jsonl(
                        rec_path,
                        make_r5_record(
                            part="a4_stage3_fix",
                            record_key=rk,
                            gpu_tag=gpu_tag,
                            mode=mode,
                            measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                            status=STATUS_NOT_COLLECTED,
                            payload={"stage_idx": st_idx, "stage_name": st_name},
                            error_code="A4_STAGE_FAILED",
                            error_detail=repr(exc),
                        ),
                    )
                finally:
                    clear_cuda_memory()

            # --- Stage S3 (+Subpage P_phys=128 + Real 2-Graph T2 Gram Clipping) AND T1/T2 Comparison ---
            rk_s3 = "a4_S3_subpage128_2graph_t2"
            if (rk_s3,) not in completed:
                clear_cuda_memory()
                try:
                    # 1) Track T2 with exact P_phys=128 (subpages_per_chunk = 8)
                    mgr_t2, z_b, t_b, slot_ids = _build_single_layer_manager(
                        batch_size=lad_b,
                        context_len=lad_l,
                        chunk_size=chunk_size,
                        physical_page_size=p_phys,
                        d_ff=d_ff,
                        d_model=d_model,
                        track="T2",
                        device=device,
                    )
                    slots_l = slot_ids.to(torch.long)
                    snap_cp = mgr_t2.page_pool.chunk_pos.clone()
                    snap_nc = mgr_t2.page_pool.num_committed_pages.clone()
                    snap_eta = mgr_t2.page_pool.eta_pages.clone()
                    snap_th = mgr_t2.page_pool.t_hist.clone()

                    def _restore_t2(at_boundary: bool) -> None:
                        mgr_t2.page_pool.chunk_pos.copy_(snap_cp)
                        mgr_t2.page_pool.num_committed_pages.copy_(snap_nc)
                        mgr_t2.page_pool.eta_pages.copy_(snap_eta)
                        mgr_t2.page_pool.t_hist.copy_(snap_th)
                        if at_boundary:
                            mgr_t2.page_pool.chunk_pos[slots_l] = chunk_size - 1

                    def _step_t2(boundary: bool) -> torch.Tensor:
                        out = mgr_t2.decode_layer_step(
                            layer_idx=0,
                            z_batch=z_b,
                            t_batch=t_b,
                            slot_ids=slot_ids,
                            single_anchor_id=0,
                            advance_state=False,
                        )
                        mgr_t2.finish_decode_step(
                            slot_ids,
                            in_cuda_graph=True,
                            boundary_commit_in_graph=boundary,
                        )
                        return out

                    # Warmup on side stream
                    s = torch.cuda.Stream(device=device)
                    s.wait_stream(torch.cuda.current_stream(device=device))
                    with torch.cuda.stream(s):
                        _restore_t2(False)
                        for _ in range(3):
                            _step_t2(False)
                        _restore_t2(True)
                        for _ in range(3):
                            _step_t2(True)
                    torch.cuda.current_stream(device=device).wait_stream(s)

                    # Capture G_fast (non-boundary)
                    _restore_t2(False)
                    g_fast = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_fast):
                        _step_t2(False)
                    _restore_t2(False)

                    # Capture G_T2 (real boundary Gram clipping on C=1024 = 8 x 128 subpages!)
                    _restore_t2(True)
                    g_t2 = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_t2):
                        _step_t2(True)
                    _restore_t2(False)

                    # Verify zero host sync on BOTH graphs
                    torch.cuda.synchronize(device)
                    sync_err = None
                    torch.cuda.set_sync_debug_mode("error")
                    try:
                        g_fast.replay()
                        g_t2.replay()
                    except Exception as exc_s:
                        sync_err = repr(exc_s)
                    finally:
                        torch.cuda.set_sync_debug_mode("default")
                    torch.cuda.synchronize(device)

                    # Clean timing of G_fast and G_T2 separately (resetting state before each trial)
                    def _time_graph_with_reset(g_obj: torch.cuda.CUDAGraph, is_bnd: bool) -> Dict[str, Any]:
                        trial_meds: List[float] = []
                        _restore_t2(is_bnd)
                        for _ in range(warmup):
                            g_obj.replay()
                        torch.cuda.synchronize(device)
                        ev0 = torch.cuda.Event(enable_timing=True)
                        ev1 = torch.cuda.Event(enable_timing=True)
                        for _ in range(trials):
                            _restore_t2(is_bnd)
                            torch.cuda.synchronize(device)
                            ev0.record()
                            for _ in range(iters):
                                g_obj.replay()
                            ev1.record()
                            torch.cuda.synchronize(device)
                            trial_meds.append(float(ev0.elapsed_time(ev1)) / float(iters))
                        return _trial_stats(trial_meds)

                    lat_g_fast = _time_graph_with_reset(g_fast, False)
                    lat_g_t2 = _time_graph_with_reset(g_t2, True)
                    t2_amort_med = compute_a4_amortized_t2_ms(
                        float(lat_g_fast["median_ms"]), float(lat_g_t2["median_ms"]), chunk_size=chunk_size
                    )
                    t2_amort_mean = compute_a4_amortized_t2_ms(
                        float(lat_g_fast["mean_ms"]), float(lat_g_t2["mean_ms"]), chunk_size=chunk_size
                    )
                    del g_fast, g_t2, mgr_t2, z_b, t_b, slot_ids
                    clear_cuda_memory()

                    # 2) Controlled 1-Graph Track T1 on exact same (B, L, P_phys=128)
                    mgr_t1, z_b1, t_b1, slot_ids1 = _build_single_layer_manager(
                        batch_size=lad_b,
                        context_len=lad_l,
                        chunk_size=chunk_size,
                        physical_page_size=p_phys,
                        d_ff=d_ff,
                        d_model=d_model,
                        track="T1",
                        device=device,
                    )
                    snap_cp1 = mgr_t1.page_pool.chunk_pos.clone()
                    snap_nc1 = mgr_t1.page_pool.num_committed_pages.clone()
                    snap_th1 = mgr_t1.page_pool.t_hist.clone()

                    def _restore_t1() -> None:
                        mgr_t1.page_pool.chunk_pos.copy_(snap_cp1)
                        mgr_t1.page_pool.num_committed_pages.copy_(snap_nc1)
                        mgr_t1.page_pool.t_hist.copy_(snap_th1)

                    def _step_t1() -> torch.Tensor:
                        out = mgr_t1.decode_layer_step(
                            layer_idx=0,
                            z_batch=z_b1,
                            t_batch=t_b1,
                            slot_ids=slot_ids1,
                            single_anchor_id=0,
                            advance_state=False,
                        )
                        mgr_t1.finish_decode_step(slot_ids1, in_cuda_graph=True, boundary_commit_in_graph=False)
                        return out

                    s1 = torch.cuda.Stream(device=device)
                    s1.wait_stream(torch.cuda.current_stream(device=device))
                    with torch.cuda.stream(s1):
                        _restore_t1()
                        for _ in range(3):
                            _step_t1()
                    torch.cuda.current_stream(device=device).wait_stream(s1)
                    _restore_t1()
                    g_t1 = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_t1):
                        _step_t1()
                    _restore_t1()
                    t1_trials: List[float] = []
                    for _ in range(warmup):
                        g_t1.replay()
                    torch.cuda.synchronize(device)
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    for _ in range(trials):
                        _restore_t1()
                        torch.cuda.synchronize(device)
                        ev0.record()
                        for _ in range(iters):
                            g_t1.replay()
                        ev1.record()
                        torch.cuda.synchronize(device)
                        t1_trials.append(float(ev0.elapsed_time(ev1)) / float(iters))
                    lat_g_t1 = _trial_stats(t1_trials)
                    del g_t1, mgr_t1, z_b1, t_b1, slot_ids1
                    clear_cuda_memory()

                    # 3) Apples-to-apples Stage 3 kernel ladder: pure flash_dual_ttt (P_phys=128, CUDA Graph)
                    #    + amortized Track T2 Gram-clipping delta (1/C)*(g_t2 - g_fast)
                    t_s3 = _make_dual_tensors(
                        batch_size=lad_b,
                        context_len=lad_l,
                        num_groups=1,
                        chunk_size=chunk_size,
                        d_ff=d_ff,
                        d_model=d_model,
                        page_size=p_phys,
                    )

                    def _call_s3_kernel() -> Any:
                        return flash_dual_ttt(
                            t_s3["z"],
                            t_s3["z_pages"],
                            t_s3["y_pages"],
                            t_s3["eta_pages"],
                            t_s3["page_table"],
                            t_s3["num_committed"],
                            t_s3["slot_ids"],
                            slot_eta_table=t_s3["slot_eta_table"],
                            subpages_per_chunk=t_s3["subpages_per_chunk"],
                            split_t=t_s3["split_t"],
                            partial_buf=t_s3["partial_buf"],
                            out_buf=t_s3["out_buf"],
                            out_dtype=torch.float32,
                            force_pytorch=False,
                        )

                    s_k = torch.cuda.Stream(device=device)
                    s_k.wait_stream(torch.cuda.current_stream(device=device))
                    with torch.cuda.stream(s_k):
                        for _ in range(3):
                            _call_s3_kernel()
                    torch.cuda.current_stream(device=device).wait_stream(s_k)
                    g_s3_kernel = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_s3_kernel):
                        _call_s3_kernel()
                    torch.cuda.synchronize(device)
                    lat_s3_kernel = _time_cuda_trials(
                        g_s3_kernel.replay,
                        warmup=warmup,
                        iters_per_trial=iters,
                        n_trials=trials,
                    )
                    del g_s3_kernel, t_s3
                    clear_cuda_memory()

                    t2_clip_delta_med = (
                        max(0.0, float(lat_g_t2["median_ms"]) - float(lat_g_fast["median_ms"]))
                        / float(chunk_size)
                    )
                    t2_clip_delta_mean = (
                        max(0.0, float(lat_g_t2["mean_ms"]) - float(lat_g_fast["mean_ms"]))
                        / float(chunk_size)
                    )
                    s3_ladder_med = float(lat_s3_kernel["median_ms"]) + t2_clip_delta_med
                    s3_ladder_mean = float(lat_s3_kernel["mean_ms"]) + t2_clip_delta_mean

                    ktel = get_kernel_telemetry()
                    spills_info_s3 = extract_kernel_spills(ktel, include_live_aux=True)
                    n_spills = int(spills_info_s3["max_n_spills"])
                    s3_payload = {
                        "stage_idx": 3,
                        "stage_name": "S3_subpage128_2graph_t2",
                        "batch_size": lad_b,
                        "context_len": lad_l,
                        "num_groups": 1,
                        "page_size": p_phys,
                        "subpages_per_chunk": chunk_size // p_phys,
                        "used_cuda_graph": True,
                        "zero_sync_verified": sync_err is None,
                        "sync_error": sync_err,
                        "s3_kernel_graph_ms": {
                            "median_ms": lat_s3_kernel["median_ms"],
                            "mean_ms": lat_s3_kernel["mean_ms"],
                            "cv_pct": _extract_cv_pct(lat_s3_kernel),
                        },
                        "t2_clip_amort_delta_ms": round(t2_clip_delta_med, 6),
                        "full_layer_g_fast_ms": lat_g_fast,
                        "full_layer_g_t2_gram_clip_ms": lat_g_t2,
                        "full_layer_t2_amort_median_ms": round(t2_amort_med, 5),
                        "median_ms": round(s3_ladder_med, 5),
                        "mean_ms": round(s3_ladder_mean, 5),
                        "cv_pct": _extract_cv_pct(lat_s3_kernel),
                        "n_spills": n_spills,
                        "n_spills_total": int(spills_info_s3["total_n_spills"]),
                        "n_spills_by_kernel": dict(spills_info_s3["by_kernel"]),
                        "speedup_vs_s0": round(s0_med_ms / max(1e-6, s3_ladder_med), 3) if s0_med_ms else None,
                    }
                    ladder_summary["S3_subpage128_2graph_t2"] = s3_payload
                    append_jsonl(
                        rec_path,
                        make_r5_record(
                            part="a4_stage3_fix",
                            record_key=rk_s3,
                            gpu_tag=gpu_tag,
                            mode=mode,
                            measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                            status=STATUS_COLLECTED,
                            payload=s3_payload,
                        ),
                    )

                    t2_comparison = {
                        "batch_size": lad_b,
                        "context_len": lad_l,
                        "chunk_size": chunk_size,
                        "page_size": p_phys,
                        "one_graph_t1_ms": lat_g_t1,
                        "two_graph_t2_g_fast_ms": lat_g_fast,
                        "two_graph_t2_g_boundary_ms": lat_g_t2,
                        "two_graph_t2_amortized_median_ms": round(t2_amort_med, 5),
                        "one_graph_t2_always_masked_median_ms": lat_g_t2["median_ms"],
                        "two_graph_vs_one_graph_t2_speedup": round(
                            float(lat_g_t2["median_ms"]) / max(1e-6, t2_amort_med), 3
                        ),
                        "two_graph_t2_overhead_vs_t1_pct": round(
                            (t2_amort_med - float(lat_g_t1["median_ms"]))
                            / max(1e-6, float(lat_g_t1["median_ms"]))
                            * 100.0,
                            3,
                        ),
                        "n_spills": n_spills,
                        "n_spills_total": int(spills_info_s3["total_n_spills"]),
                        "n_spills_by_kernel": dict(spills_info_s3["by_kernel"]),
                    }
                    append_jsonl(
                        rec_path,
                        make_r5_record(
                            part="a4_stage3_fix",
                            record_key="a4_t1_vs_1graph_t2_vs_2graph_t2",
                            gpu_tag=gpu_tag,
                            mode=mode,
                            measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                            status=STATUS_COLLECTED,
                            payload=t2_comparison,
                        ),
                    )
                except Exception as exc:
                    append_jsonl(
                        rec_path,
                        make_r5_record(
                            part="a4_stage3_fix",
                            record_key=rk_s3,
                            gpu_tag=gpu_tag,
                            mode=mode,
                            measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                            status=STATUS_NOT_COLLECTED,
                            payload={"stage_idx": 3, "page_size": p_phys},
                            error_code="A4_STAGE3_FAILED",
                            error_detail=repr(exc),
                        ),
                    )
                finally:
                    clear_cuda_memory()
    finally:
        if clock_info.get("locked"):
            _try_unlock_clocks()

    loaded = _load_jsonl_records(rec_path)
    summary = {
        "schema_version": SCHEMA_VERSION_R5,
        "timestamp_utc": utc_now_iso(),
        "part": "a4_stage3_fix",
        "gpu_tag": gpu_tag,
        "mode": mode,
        "clock_lock_info": clock_info,
        "ladder_summary": ladder_summary,
        "t1_vs_t2_comparison": t2_comparison,
        "num_records": len(loaded),
        "records": loaded,
    }
    write_json(sum_path, summary)
    return summary


# ---------------------------------------------------------------------------
# Utilities & Main CLI
# ---------------------------------------------------------------------------


def _load_jsonl_records(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DualPage Round 5 Ablations Runner (A1/A2/A3/A4)")
    p.add_argument(
        "--part",
        choices=("a1_breakdown", "a2_guards", "a3_noise", "a4_stage3_fix", "all"),
        default="all",
        help="Which Round 5 ablation part to run.",
    )
    p.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    p.add_argument("--out-dir", type=str, default=None, help="Output directory for Round 5 artifacts.")
    p.add_argument("--gpu-tag", choices=("l4", "a100", "g4"), default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lock-clock", action="store_true", help="Attempt GPU SM clock lock for A4.")
    p.add_argument(
        "--a2-workload",
        choices=("w5", "sharegpt", "all"),
        default="all",
        help="Optional workload filter for Part A2 (`w5`, `sharegpt`, or `all`).",
    )
    p.add_argument(
        "--max-batch-seconds",
        type=float,
        default=0.0,
        help="Soft wall-clock budget in seconds (0 = unlimited; e.g. 420 for <540s Colab batches).",
    )
    p.add_argument(
        "--a1-max-configs",
        type=int,
        default=0,
        help="Optional max number of uncompleted A1 configs to execute in this call (0 = all; supports warm-kernel Batch 1 + --resume Batch 2).",
    )
    p.add_argument(
        "--strict-a1-qc",
        action="store_true",
        help="Exit non-zero if `validate_a1_cross_mode_invariants()` reports any violation.",
    )
    p.add_argument(
        "--qwen3-model",
        type=str,
        default="zhongweixie/inplace-ttt-qwen3-4b-64k-ttt",
        help="HuggingFace model ID or local path for Qwen3-4B TTT.",
    )
    p.add_argument(
        "--synthetic",
        action="store_true",
        help="Use tiny synthetic Qwen3 model (for fast offline/CPU verification).",
    )
    p.add_argument("--resume", dest="resume", action="store_true", default=True, help="Resume from existing JSONL records.")
    p.add_argument("--no-resume", dest="resume", action="store_false", help="Overwrite existing JSONL instead of resuming.")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    t_start = time.monotonic()
    max_batch_sec = max(0.0, float(args.max_batch_seconds))
    if not args.synthetic:
        enforce_gpu_preflight()
        free_b, total_b = torch.cuda.mem_get_info(0)
        if free_b < int(8.0 * (1024 ** 3)):
            raise RuntimeError(
                f"Insufficient free GPU VRAM: {free_b / (1024 ** 3):.2f} GiB free "
                f"(total {total_b / (1024 ** 3):.2f} GiB; need >= 8.0 GiB)"
            )

    device = torch.device("cuda:0" if (torch.cuda.is_available() and not args.synthetic) else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    gpu_tag = args.gpu_tag or detect_gpu_tag()
    out_dir = Path(args.out_dir) if args.out_dir else (DUALPAGE_ROOT / "results" / "round5" / gpu_tag)
    ensure_dir(out_dir)
    resume = bool(args.resume)

    run_meta = collect_run_metadata(
        extra={
            "schema_version": SCHEMA_VERSION_R5,
            "part": args.part,
            "mode": args.mode,
            "gpu_tag": gpu_tag,
            "seed": args.seed,
            "lock_clock": bool(args.lock_clock),
            "a2_workload": args.a2_workload,
            "a1_max_configs": int(args.a1_max_configs),
            "strict_a1_qc": bool(args.strict_a1_qc),
            "max_batch_seconds": max_batch_sec,
            "synthetic": bool(args.synthetic),
            "qwen3_model": args.qwen3_model,
            "calibrated_hw_params": get_calibrated_hw_params(gpu_tag),
        }
    )
    write_json(out_dir / "r5_run_metadata.json", run_meta)

    parts_to_run = (
        ("a1_breakdown", "a2_guards", "a3_noise", "a4_stage3_fix")
        if args.part == "all"
        else (args.part,)
    )
    needs_qwen3 = any(p in ("a1_breakdown", "a2_guards", "a3_noise") for p in parts_to_run)

    model: Any = None
    base_cfg: DualPageConfig
    conv_w: Sequence[torch.Tensor] = ()
    proj_w: Sequence[Optional[torch.Tensor]] = ()
    a1_qc_failed = False

    try:
        if needs_qwen3:
            model, base_cfg, conv_w, proj_w, _tok = load_shared_qwen3(
                args.qwen3_model,
                device,
                dtype,
                synthetic=bool(args.synthetic),
                load_ttt_weights=not bool(args.synthetic),
            )
        else:
            base_cfg = DualPageConfig.tiny_test(chunk_size=16) if args.synthetic else DualPageConfig.qwen3_4b_6layer()

        results_overview: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION_R5,
            "timestamp_utc": utc_now_iso(),
            "gpu_tag": gpu_tag,
            "mode": args.mode,
            "parts": {},
        }

        if "a1_breakdown" in parts_to_run and not _budget_exceeded(t_start, max_batch_sec):
            s1 = run_a1_breakdown(
                model=model,
                base_cfg=base_cfg,
                conv_w=conv_w,
                proj_w=proj_w,
                device=device,
                dtype=dtype,
                gpu_tag=gpu_tag,
                mode=args.mode,
                out_dir=out_dir,
                seed=args.seed,
                synthetic=bool(args.synthetic),
                resume=resume,
                max_batch_seconds=max_batch_sec,
                start_monotonic=t_start,
                a1_max_configs=int(args.a1_max_configs),
            )
            results_overview["parts"]["a1_breakdown"] = {
                "num_records": s1["num_records"],
                "cross_mode_qc_passed": s1["cross_mode_qc_passed"],
                "cross_mode_qc_violations": s1["cross_mode_qc_violations"],
            }
            if bool(args.strict_a1_qc) and not bool(s1["cross_mode_qc_passed"]):
                a1_qc_failed = True

        if "a2_guards" in parts_to_run and not _budget_exceeded(t_start, max_batch_sec):
            s2 = run_a2_guards(
                model=model,
                base_cfg=base_cfg,
                conv_w=conv_w,
                proj_w=proj_w,
                device=device,
                dtype=dtype,
                gpu_tag=gpu_tag,
                mode=args.mode,
                out_dir=out_dir,
                seed=args.seed,
                synthetic=bool(args.synthetic),
                resume=resume,
                a2_workload=str(args.a2_workload),
                max_batch_seconds=max_batch_sec,
                start_monotonic=t_start,
            )
            results_overview["parts"]["a2_guards"] = {"num_records": s2["num_records"]}

        if "a3_noise" in parts_to_run and not _budget_exceeded(t_start, max_batch_sec):
            s3 = run_a3_noise(
                model=model,
                base_cfg=base_cfg,
                conv_w=conv_w,
                proj_w=proj_w,
                device=device,
                dtype=dtype,
                gpu_tag=gpu_tag,
                mode=args.mode,
                out_dir=out_dir,
                seed=args.seed,
                synthetic=bool(args.synthetic),
                resume=resume,
                max_batch_seconds=max_batch_sec,
                start_monotonic=t_start,
            )
            results_overview["parts"]["a3_noise"] = {
                "num_records": s3["num_records"],
                "oracle_dual_frac": s3["a3a_noise_eval"].get("oracle_dual_frac"),
                "straddles_crossover": s3["a3a_noise_eval"].get("straddles_crossover"),
            }

        # Release full Qwen3 model before A4 standalone kernel ladder to guarantee clean VRAM
        if model is not None:
            release_model_obj(model)
            model = None
            clear_cuda_memory()

        if "a4_stage3_fix" in parts_to_run and not _budget_exceeded(t_start, max_batch_sec):
            s4 = run_a4_stage3_fix(
                base_cfg=base_cfg,
                device=device,
                gpu_tag=gpu_tag,
                mode=args.mode,
                out_dir=out_dir,
                lock_clock=bool(args.lock_clock),
                synthetic=bool(args.synthetic),
                resume=resume,
            )
            results_overview["parts"]["a4_stage3_fix"] = {"num_records": s4["num_records"]}

        results_overview["batch_budget_reached"] = _budget_exceeded(t_start, max_batch_sec)
        write_json(out_dir / "r5_overview.json", results_overview)
        print(json.dumps(results_overview, indent=2))
        if a1_qc_failed:
            print(
                "STRICT A1 QC FAILED: cross-mode physical invariant violations detected:\n"
                + "\n".join(
                    f"  - {v}"
                    for v in results_overview["parts"]["a1_breakdown"]["cross_mode_qc_violations"]
                ),
                file=sys.stderr,
            )
            raise SystemExit(2)
    finally:
        if model is not None:
            release_model_obj(model)
        clear_cuda_memory()


if __name__ == "__main__":
    main()
