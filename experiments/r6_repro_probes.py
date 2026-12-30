#!/usr/bin/env python3
"""DualPage Round 6 Empirical Reproduction & Diagnostic Probe Suite.

Reproduces BOTH the exact current buggy behavior AND clean/fair counterfactuals
on real GPUs (L4 / A100-40GB / RTX PRO 6000 Blackwell) without modifying any
production files under `src/dualpage/` or any tests under `tests/`.

All A/B diagnostic toggles are implemented as explicit, self-restoring context
managers / scoped wrappers inside this script so every comparison is isolated,
fair, and zero-leak.

Probes (`--probes`):
  - P1 (`p1` / `p1_snapshot_ab`):
      A/B reproduction of `serving_engine.py:719` unconditional `snapshot_request()`
      (`current_buggy` vs `fair_no_unused_snapshot` with refcount CoW pinning) across
      `cow_pllm_fp32`, `cow_rw_ttt_bf16`, `dualpage_cost_aware`, `dualpage_autopromo`.
  - P2 (`p2` / `p2_h2h_and_divergent_fork`):
      Fair continuous 64-token E2E decode (no state reset, no `TTFT + 63*median`
      extrapolation) vs old extrapolated method across:
        (a) 0 private chunks (R3 H2H regime), and
        (b) 1 & 2 divergent post-fork private chunks (`1024` / `2048` unique tokens
            per branch), testing BOTH Eager and CUDA Graph where supported.
  - P3 (`p3` / `p3_cow_eager_and_cg_serving`):
      (a) `cow_pllm_fp32` Eager `cow_groups=None` (`.tolist()` GPU->CPU sync + serial
          GEMMs) vs pre-cached `cow_groups` vs batched FP32 Triton readout on divergent
          branches (`B in {8, 16, 32}`);
      (b) Full 36L `Qwen3-4B` decode TPOT across `B in {1, 2, 4, 8, 16}` in Eager vs
          CUDA Graph to quantify exact `SLO1 (50 ms)` headroom.
  - P4 (`p4` / `p4_online_rollback_fidelity`):
      Real `Qwen3-4B` online rollback inside `ContinuousBatchingDriver` on BOTH
      un-promoted (chunk-aligned & cross-chunk) and promoted requests, comparing
      `current_incomplete_rollback` (TTT-only rewind, KV untouched, silent no-op
      after promotion) vs `true_full_state_rollback` (restoring KV `seq_lens`/
      `suffix_lens` + `next_token` + `generated_tokens` + pre-promotion `anchor_id`
      + staging tail) against an un-speculated clean reference.
  - P5 (`p5` / `p5_real_n_spills_a4`):
      Runs R5 A4 kernels (`P_phys=128` + `1024`, S1/S2/S3 + 2-Graph T2 + 1-Graph T1)
      and inspects actual `get_kernel_telemetry()["kernels"][k]["n_spills"]` vs the
      buggy top-level `.get("n_spills", 0)` lookup.
  - P6 (`p6` / `p6_guard3_and_timer_overhead`):
      Runs `w5_guard_stress` comparing `current_fail_open_guard3` vs `fixed_guard3`
      (`saved_ms <= 0` blocks) vs `dualpage_autopromo`, AND measures FULL controller
      decision overhead (VRAM poll, `get_num_committed_pages` `.item()` GPU->CPU sync,
      `anchor_counts`, `estimate_saved_ms_per_step`) vs the narrow `1.29 us/step` timer.

Usage:
    python3 experiments/r6_repro_probes.py \\
        --probes p1,p2,p3,p4,p5,p6 --gpu-tag l4 \\
        --out-dir results/round6_repro/l4
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import gc
import json
import math
import random
import statistics
import subprocess
import sys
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
    clear_cuda_memory,
    collect_run_metadata,
    ensure_dir,
    load_completed_keys,
    measure_latency_ms,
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
from dualpage.baselines import CoWPLLMFP32Baseline, CoWRWTTTBaseline  # noqa: E402
from dualpage.kernels.flash_dual_ttt import reset_kernel_telemetry  # noqa: E402
from dualpage.serving_engine import DEFAULT_SLO_TIERS  # noqa: E402
from probe_r4_hw_counters import enforce_gpu_preflight  # noqa: E402
from r2_utils import (  # noqa: E402
    clone_config,
    extract_actual_path,
    extract_vram_breakdown,
    is_oom_error,
    load_shared_qwen3,
    percentile,
    release_model_obj,
)
from r3_online_traces import (  # noqa: E402
    _compute_trace_pool_pages,
    build_trace_specs,
)
from r4_hw_profiling_and_model import (  # noqa: E402
    _make_dual_tensors,
    _time_cuda_trials,
)
from r4_slo_goodput_and_telemetry import (  # noqa: E402
    _compute_pool_pages as _compute_r4_pool_pages,
    build_r4_trace_specs,
    compute_tokens_per_gb_s,
)
from r5_ablations import (  # noqa: E402
    A2_POLICY_SPECS,
    _build_a2_engine,
    _build_single_layer_manager,
    _extract_cv_pct,
    _trial_stats,
    build_r5_sharegpt_long_specs,
    build_w5_guard_stress_specs,
    compute_a4_amortized_t2_ms,
    compute_w5_pool_pages,
    detect_gpu_tag,
    get_calibrated_hw_params,
)
from run_m3_continuous_serving import (  # noqa: E402
    _build_workload_specs as _build_m3_workload_specs,
    _compute_workload_pool_pages as _compute_m3_pool_pages,
    _warmup_engine_for_serving,
)

# ---------------------------------------------------------------------------
# Constants, Probe Registry & GPU Preflight / Metadata
# ---------------------------------------------------------------------------

SCHEMA_VERSION_R6 = "dualpage_r6_repro_audit_v1"
STATUS_COLLECTED = "collected"
STATUS_OOM = "oom"
STATUS_ERROR = "error"
STATUS_SKIPPED = "skipped"

CANONICAL_PROBES: Tuple[str, ...] = (
    "p1_snapshot_ab",
    "p2_h2h_and_divergent_fork",
    "p3_cow_eager_and_cg_serving",
    "p4_online_rollback_fidelity",
    "p5_real_n_spills_a4",
    "p6_guard3_and_timer_overhead",
)

PROBE_ALIASES: Dict[str, str] = {
    "p1": "p1_snapshot_ab",
    "p1_snapshot_ab": "p1_snapshot_ab",
    "p2": "p2_h2h_and_divergent_fork",
    "p2_h2h_and_divergent_fork": "p2_h2h_and_divergent_fork",
    "p3": "p3_cow_eager_and_cg_serving",
    "p3_cow_eager_and_cg_serving": "p3_cow_eager_and_cg_serving",
    "p4": "p4_online_rollback_fidelity",
    "p4_online_rollback_fidelity": "p4_online_rollback_fidelity",
    "p5": "p5_real_n_spills_a4",
    "p5_real_n_spills_a4": "p5_real_n_spills_a4",
    "p6": "p6_guard3_and_timer_overhead",
    "p6_guard3_and_timer_overhead": "p6_guard3_and_timer_overhead",
}

P1_BASELINE_SPECS: Dict[str, Dict[str, Any]] = {
    "cow_pllm_fp32": {
        "backend": "cow_pllm_fp32",
        "promotion_policy": "always_primal",
        "fixed_merge_k": 1,
        "auto_promote_shared_prefix": False,
        "async_promotion": False,
        "has_snapshot_bug": True,
    },
    "cow_rw_ttt_bf16": {
        "backend": "cow_rw_ttt_bf16",
        "promotion_policy": "always_primal",
        "fixed_merge_k": 1,
        "auto_promote_shared_prefix": False,
        "async_promotion": False,
        "has_snapshot_bug": True,
    },
    "dualpage_cost_aware": {
        "backend": "dualpage",
        "promotion_policy": "cost_aware",
        "fixed_merge_k": 2,
        "auto_promote_shared_prefix": True,
        "async_promotion": False,
        "has_snapshot_bug": False,
    },
    "dualpage_autopromo": {
        "backend": "dualpage",
        "promotion_policy": "always_dual",
        "fixed_merge_k": 2,
        "auto_promote_shared_prefix": True,
        "async_promotion": False,
        "has_snapshot_bug": False,
    },
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_probes_arg(raw: str) -> List[str]:
    """Parse `--probes` accepting `all`, `p1..p6`, or canonical probe names."""
    val = (raw or "").strip().lower()
    if not val or val == "all":
        return list(CANONICAL_PROBES)
    out: List[str] = []
    seen = set()
    for tok in val.split(","):
        t = tok.strip()
        if not t:
            continue
        if t == "all":
            return list(CANONICAL_PROBES)
        if t not in PROBE_ALIASES:
            raise ValueError(
                f"Unknown probe {t!r}; expected 'all' or subset of {sorted(PROBE_ALIASES)}"
            )
        canon = PROBE_ALIASES[t]
        if canon not in seen:
            seen.add(canon)
            out.append(canon)
    if not out:
        raise ValueError("No valid probes selected via --probes")
    return out


def query_gpu_clock_snapshot() -> Dict[str, Any]:
    """Query live GPU SM/memory clocks, power, and temperature via `nvidia-smi`."""
    if not torch.cuda.is_available():
        return {"cuda_available": False}
    props = torch.cuda.get_device_properties(0)
    snap: Dict[str, Any] = {
        "cuda_available": True,
        "gpu_name": props.name,
        "sm_count": int(props.multi_processor_count),
        "total_vram_gib": round(float(props.total_memory) / (1024.0 ** 3), 4),
        "compute_cap": f"{props.major}.{props.minor}",
        "clocks_sm_mhz": None,
        "clocks_mem_mhz": None,
        "clocks_max_sm_mhz": None,
        "power_draw_w": None,
        "temperature_c": None,
    }
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=clocks.sm,clocks.mem,clocks.max.sm,power.draw,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 5:
                def _f(s: str) -> Optional[float]:
                    try:
                        return float(s)
                    except ValueError:
                        return None

                snap["clocks_sm_mhz"] = _f(parts[0])
                snap["clocks_mem_mhz"] = _f(parts[1])
                snap["clocks_max_sm_mhz"] = _f(parts[2])
                snap["power_draw_w"] = _f(parts[3])
                snap["temperature_c"] = _f(parts[4])
    except Exception:
        pass
    return snap


def enforce_r6_gpu_guard(*, synthetic: bool, min_free_gib: float = 8.0) -> None:
    """Strict fail-closed CUDA guard preventing silent CPU fallback on real GPU runs."""
    if synthetic:
        return
    enforce_gpu_preflight()
    if not torch.cuda.is_available():
        raise RuntimeError(
            "R6 GPU guard FAILED: torch.cuda.is_available() is False. "
            "Pass --synthetic ONLY for explicit CPU dry-run verification."
        )
    free_b, total_b = torch.cuda.mem_get_info(0)
    free_gib = float(free_b) / (1024.0 ** 3)
    total_gib = float(total_b) / (1024.0 ** 3)
    if free_gib < float(min_free_gib):
        raise RuntimeError(
            f"R6 GPU guard FAILED: only {free_gib:.2f} GiB free VRAM "
            f"(total {total_gib:.2f} GiB; need >= {min_free_gib:.1f} GiB)."
        )


def _budget_exceeded(start_t: float, max_batch_seconds: float) -> bool:
    return float(max_batch_seconds) > 0.0 and (time.monotonic() - float(start_t)) >= float(max_batch_seconds)


def _load_jsonl_records(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError:
                continue
    return rows


def make_r6_record(
    *,
    probe: str,
    record_key: str,
    gpu_tag: str,
    status: str,
    payload: Dict[str, Any],
    error_code: Optional[str] = None,
    error_detail: Optional[str] = None,
) -> Dict[str, Any]:
    """Construct a schema-tagged Round 6 reproduction L1 JSONL record."""
    rec: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION_R6,
        "timestamp_utc": utc_now_iso(),
        "probe": str(probe),
        "record_key": str(record_key),
        "gpu_tag": str(gpu_tag),
        "status": str(status),
        "error_code": error_code,
        "error_detail": error_detail,
    }
    rec.update(payload)
    return rec


# ---------------------------------------------------------------------------
# Scoped, Zero-Leak A/B Counterfactual Context Managers (Zero src/ Edits)
# ---------------------------------------------------------------------------


class SnapshotModePatch:
    """Scoped A/B wrapper for `serving_engine.py:719` `snapshot_request()` behavior.

    Modes:
      - `"current_buggy"`: Executes the exact unmodified `snapshot_request()` path
        while non-invasively counting calls & measuring peak snapshot tensor bytes.
      - `"fair_no_unused_snapshot"`:
          1. Skips `snapshot_request(req_id)` entirely whenever `req_id` has
             `rollback_at_step is None` (zero wasted snapshot clones on `rb=0`).
          2. For `CoWPLLMFP32Baseline` and `CoWRWTTTBaseline` when a request DOES
             have `rollback_at_step is not None`, uses O(1) refcount CoW pinning
             (`_acquire_cow(cid)`) instead of deep-cloning dense matrices, and
             restores/releases the pinned `cid` cleanly on rollback/free.
    """

    def __init__(
        self,
        engine: Qwen3DualPageEngine,
        specs: Sequence[RequestSpec],
        mode: str,
    ) -> None:
        if mode not in ("current_buggy", "fair_no_unused_snapshot"):
            raise ValueError(f"Unknown snapshot mode: {mode!r}")
        self.engine = engine
        self.mode = mode
        self.rollback_req_ids = {sp.req_id for sp in specs if sp.rollback_at_step is not None}
        self._orig_snapshot: Optional[Callable[..., Any]] = None
        self._orig_rollback: Optional[Callable[..., Any]] = None
        self._orig_free: Optional[Callable[..., Any]] = None
        self._cow_ref_snaps: Dict[int, int] = {}
        self.stats: Dict[str, Any] = {
            "snapshot_mode": mode,
            "has_snapshot_method": False,
            "snapshot_calls": 0,
            "snapshot_executed": 0,
            "snapshot_skipped_unused": 0,
            "cow_refcount_snapshots": 0,
            "peak_snapshot_bytes": 0,
            "end_snapshot_bytes": 0,
        }

    @staticmethod
    def _current_snapshot_bytes(tb: Any) -> int:
        snaps = getattr(tb, "_snapshots", None)
        if not isinstance(snaps, dict):
            return 0
        total = 0
        for lst in snaps.values():
            if isinstance(lst, (list, tuple)):
                for t in lst:
                    if isinstance(t, torch.Tensor):
                        total += int(t.numel() * t.element_size())
        return total

    def __enter__(self) -> "SnapshotModePatch":
        tb = getattr(self.engine, "ttt_backend", None)
        if tb is None or not hasattr(tb, "snapshot_request"):
            return self
        self.stats["has_snapshot_method"] = True
        self._orig_snapshot = tb.snapshot_request
        self._orig_rollback = getattr(tb, "rollback_request", None)
        self._orig_free = getattr(tb, "free_request", None)
        is_cow = isinstance(tb, (CoWPLLMFP32Baseline, CoWRWTTTBaseline))
        stats = self.stats
        orig_snap = self._orig_snapshot
        orig_rb = self._orig_rollback
        orig_free = self._orig_free
        rb_ids = self.rollback_req_ids
        cow_ref_snaps = self._cow_ref_snaps
        mode = self.mode

        def _wrapped_snapshot(req_id: int) -> None:
            stats["snapshot_calls"] += 1
            if mode == "current_buggy":
                orig_snap(req_id)
                stats["snapshot_executed"] += 1
                cur_b = self._current_snapshot_bytes(tb)
                if cur_b > stats["peak_snapshot_bytes"]:
                    stats["peak_snapshot_bytes"] = cur_b
                return

            # fair_no_unused_snapshot
            if req_id not in rb_ids:
                stats["snapshot_skipped_unused"] += 1
                return
            if is_cow:
                prev_cid = cow_ref_snaps.pop(req_id, None)
                if prev_cid is not None:
                    tb._release_cow(prev_cid)
                cid = tb._req_cow_id[req_id]
                tb._acquire_cow(cid)
                cow_ref_snaps[req_id] = cid
                stats["snapshot_executed"] += 1
                stats["cow_refcount_snapshots"] += 1
                return
            orig_snap(req_id)
            stats["snapshot_executed"] += 1
            cur_b = self._current_snapshot_bytes(tb)
            if cur_b > stats["peak_snapshot_bytes"]:
                stats["peak_snapshot_bytes"] = cur_b

        def _wrapped_rollback(req_id: int, *args: Any, **kwargs: Any) -> Any:
            if mode == "fair_no_unused_snapshot" and is_cow and req_id in cow_ref_snaps:
                slot = tb._requests[req_id]
                saved_cid = cow_ref_snaps[req_id]
                cur_cid = tb._req_cow_id[req_id]
                if cur_cid != saved_cid:
                    tb._acquire_cow(saved_cid)
                    tb._release_cow(cur_cid)
                    tb._req_cow_id[req_id] = saved_cid
                tb.chunk_pos[slot] = 0
                tb._rollbacks += 1
                return None
            assert orig_rb is not None
            return orig_rb(req_id, *args, **kwargs)

        def _wrapped_free(req_id: int) -> None:
            saved_cid = cow_ref_snaps.pop(req_id, None)
            if saved_cid is not None:
                tb._release_cow(saved_cid)
            if orig_free is not None:
                orig_free(req_id)

        tb.snapshot_request = _wrapped_snapshot  # type: ignore[method-assign]
        if orig_rb is not None:
            tb.rollback_request = _wrapped_rollback  # type: ignore[method-assign]
        if orig_free is not None:
            tb.free_request = _wrapped_free  # type: ignore[method-assign]
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb_exc: Any) -> None:
        tb = getattr(self.engine, "ttt_backend", None) if self.engine is not None else None
        if tb is not None:
            self.stats["end_snapshot_bytes"] = self._current_snapshot_bytes(tb)
            for saved_cid in list(self._cow_ref_snaps.values()):
                with contextlib.suppress(Exception):
                    tb._release_cow(saved_cid)
            self._cow_ref_snaps.clear()
            if self._orig_snapshot is not None:
                tb.snapshot_request = self._orig_snapshot  # type: ignore[method-assign]
            if self._orig_rollback is not None:
                tb.rollback_request = self._orig_rollback  # type: ignore[method-assign]
            if self._orig_free is not None:
                tb.free_request = self._orig_free  # type: ignore[method-assign]
        self._orig_snapshot = None
        self._orig_rollback = None
        self._orig_free = None
        self.engine = None  # type: ignore[assignment]


class CoWGroupsEagerPatch:
    """Scoped patch injecting pre-cached `cow_groups` into `CoWPLLMFP32Baseline.decode_layer_step`."""

    def __init__(
        self,
        backend: CoWPLLMFP32Baseline,
        cow_groups: Sequence[Tuple[int, Optional[torch.Tensor]]],
    ) -> None:
        self.backend = backend
        self.cow_groups = list(cow_groups)
        self._orig_decode_layer: Optional[Callable[..., torch.Tensor]] = None

    def __enter__(self) -> "CoWGroupsEagerPatch":
        self._orig_decode_layer = self.backend.decode_layer_step
        orig = self._orig_decode_layer
        cached_groups = self.cow_groups

        def _patched(
            layer_idx: int,
            z_batch: torch.Tensor,
            t_batch: torch.Tensor,
            slot_ids: torch.Tensor,
            *,
            cow_groups: Optional[Sequence[Tuple[int, Optional[torch.Tensor]]]] = None,
            **kwargs: Any,
        ) -> torch.Tensor:
            eff_groups = cached_groups if cow_groups is None else cow_groups
            return orig(layer_idx, z_batch, t_batch, slot_ids, cow_groups=eff_groups, **kwargs)

        self.backend.decode_layer_step = _patched  # type: ignore[method-assign]
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb_exc: Any) -> None:
        if self.backend is not None and self._orig_decode_layer is not None:
            self.backend.decode_layer_step = self._orig_decode_layer  # type: ignore[method-assign]
        self._orig_decode_layer = None
        self.cow_groups = []
        self.backend = None  # type: ignore[assignment]


def evaluate_fixed_guard3_decision(
    cfg: DualPageConfig,
    *,
    committed_tokens: int,
    batch_sharing_anchor: int,
    remaining_expected_steps: int = 64,
    promo_latency_ms: float = 8.0,
    saved_ms_per_step: float = 0.0,
    vram_util_frac: float = 0.0,
    bytes_per_elem: Optional[int] = None,
    block_nonpositive_saving: bool = True,
) -> Tuple[bool, str]:
    """Fixed Guard 3 semantics: when `enable_amortization_guard` & `promo_latency_ms > 0`,
    non-positive `saved_ms_per_step <= 0.0` (Dual >= Primal speed) BLOCKS promotion
    with `"amortization_guard"` instead of failing open!
    """
    if int(committed_tokens) <= 0 or float(committed_tokens) < float(cfg.chunk_size):
        return False, "min_chunk"

    b_w = cfg.primal_bytes_per_elem if bytes_per_elem is None else bytes_per_elem
    if batch_sharing_anchor <= 1 and b_w > 2:
        base_threshold = (1.0 - cfg.gamma_w(b_w)) * cfg.t_star_bw(b_w)
    else:
        base_threshold = cfg.t_star_eff(batch_sharing_anchor, bytes_per_elem)
    effective_threshold = float(cfg.cost_aware_alpha) * base_threshold

    if cfg.enable_crossover_guard and float(committed_tokens) < effective_threshold:
        return False, "crossover_guard"

    if (
        cfg.enable_vram_guard
        and float(vram_util_frac) >= cfg.vram_pressure_threshold
        and float(committed_tokens) < cfg.t_star_bw(bytes_per_elem, for_memory=True)
    ):
        return False, "vram_guard"

    if cfg.enable_amortization_guard and float(promo_latency_ms) > 0.0:
        if block_nonpositive_saving:
            if float(saved_ms_per_step) <= 0.0:
                return False, "amortization_guard"
            if float(remaining_expected_steps) * float(saved_ms_per_step) <= float(promo_latency_ms):
                return False, "amortization_guard"
        else:
            if float(saved_ms_per_step) > 0.0:
                if float(remaining_expected_steps) * float(saved_ms_per_step) <= float(promo_latency_ms):
                    return False, "amortization_guard"

    return True, "ok"


class Guard3ModePatch:
    """Scoped instance-level patch on `DualPageConfig.evaluate_cost_aware_decision`.

    Compares `current_fail_open_guard3` (exact `config.py:418-425`) vs `fixed_guard3`
    (`saved_ms_per_step <= 0.0` blocks with `"amortization_guard"`), while recording
    exact counts of `zero_saving_calls`, `zero_saving_blocked`, and `zero_saving_fail_open_allowed`.
    """

    def __init__(self, cfg: DualPageConfig, mode: str) -> None:
        if mode not in ("current_fail_open_guard3", "fixed_guard3"):
            raise ValueError(f"Unknown guard3 mode: {mode!r}")
        self.cfg = cfg
        self.mode = mode
        self._had_instance_attr = False
        self._orig_instance_attr: Any = None
        self.stats: Dict[str, Any] = {
            "guard3_mode": mode,
            "total_eval_calls": 0,
            "zero_saving_calls_reaching_guard3": 0,
            "zero_saving_blocked_by_guard3": 0,
            "zero_saving_fail_open_allowed": 0,
        }

    def __enter__(self) -> "Guard3ModePatch":
        if "evaluate_cost_aware_decision" in self.cfg.__dict__:
            self._had_instance_attr = True
            self._orig_instance_attr = self.cfg.__dict__["evaluate_cost_aware_decision"]
        cfg = self.cfg
        mode = self.mode
        stats = self.stats

        def _patched_eval(
            committed_tokens: int,
            batch_sharing_anchor: int,
            remaining_expected_steps: int = 64,
            promo_latency_ms: float = 8.0,
            saved_ms_per_step: float = 0.0,
            vram_util_frac: float = 0.0,
            bytes_per_elem: Optional[int] = None,
        ) -> Tuple[bool, str]:
            stats["total_eval_calls"] += 1
            # Check if Guards 1 & 2 passed and we actually reach Guard 3 with saved_ms <= 0
            dec_fixed, r_fixed = evaluate_fixed_guard3_decision(
                cfg,
                committed_tokens=committed_tokens,
                batch_sharing_anchor=batch_sharing_anchor,
                remaining_expected_steps=remaining_expected_steps,
                promo_latency_ms=promo_latency_ms,
                saved_ms_per_step=saved_ms_per_step,
                vram_util_frac=vram_util_frac,
                bytes_per_elem=bytes_per_elem,
                block_nonpositive_saving=True,
            )
            dec_buggy, r_buggy = evaluate_fixed_guard3_decision(
                cfg,
                committed_tokens=committed_tokens,
                batch_sharing_anchor=batch_sharing_anchor,
                remaining_expected_steps=remaining_expected_steps,
                promo_latency_ms=promo_latency_ms,
                saved_ms_per_step=saved_ms_per_step,
                vram_util_frac=vram_util_frac,
                bytes_per_elem=bytes_per_elem,
                block_nonpositive_saving=False,
            )
            if (
                cfg.enable_amortization_guard
                and float(promo_latency_ms) > 0.0
                and float(saved_ms_per_step) <= 0.0
                and r_fixed == "amortization_guard"
                and r_buggy == "ok"
            ):
                stats["zero_saving_calls_reaching_guard3"] += 1
                if mode == "fixed_guard3":
                    stats["zero_saving_blocked_by_guard3"] += 1
                else:
                    stats["zero_saving_fail_open_allowed"] += 1
            return (dec_fixed, r_fixed) if mode == "fixed_guard3" else (dec_buggy, r_buggy)

        self.cfg.evaluate_cost_aware_decision = _patched_eval  # type: ignore[method-assign]
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb_exc: Any) -> None:
        if self.cfg is not None:
            if self._had_instance_attr:
                self.cfg.__dict__["evaluate_cost_aware_decision"] = self._orig_instance_attr
            else:
                self.cfg.__dict__.pop("evaluate_cost_aware_decision", None)
        self._orig_instance_attr = None
        self.cfg = None  # type: ignore[assignment]


class _DecodeStepCounter:
    """Zero-overhead wrapper counting exact `engine.decode_step()` invocations inside `driver.run()`."""

    def __init__(self, engine: Any) -> None:
        self.engine = engine
        self._orig_decode_step: Optional[Callable[..., Any]] = None
        self.steps: int = 0

    def __enter__(self) -> "_DecodeStepCounter":
        self._orig_decode_step = self.engine.decode_step
        orig = self._orig_decode_step
        counter = self

        def _counted_decode(*args: Any, **kwargs: Any) -> Any:
            counter.steps += 1
            return orig(*args, **kwargs)

        self.engine.decode_step = _counted_decode
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb_exc: Any) -> None:
        if self.engine is not None and self._orig_decode_step is not None:
            self.engine.decode_step = self._orig_decode_step
        self._orig_decode_step = None
        self.engine = None


class ControllerOverheadProfiler:
    """Non-invasive instrumentation measuring FULL controller overhead inside `ContinuousBatchingDriver`.

    Times every directly-wrappable component omitted by `serving_engine.py:1015-1025`'s narrow timer
    AND counts exact `decode_steps_executed` via `engine.decode_step`:
      1. `_poll_live_vram_util_frac` (every decode step + post-promo)
      2. `get_num_committed_pages` (`.item()` GPU->CPU syncs before & after decode!)
      3. `estimate_saved_ms_per_step` (4-param HW roofline model calls)
      4. `should_promote_to_primal` (narrow decision function itself)
    """

    def __init__(self, driver: ContinuousBatchingDriver) -> None:
        self.driver = driver
        self._orig_decode_step: Optional[Callable[..., Any]] = None
        self._orig_vram_poll: Optional[Callable[..., float]] = None
        self._orig_get_comm: Optional[Callable[..., int]] = None
        self._orig_est_saved: Optional[Callable[..., float]] = None
        self._orig_should_prom: Optional[Callable[..., bool]] = None
        self._had_est_attr = False
        self._had_should_attr = False
        self.stats: Dict[str, Any] = {
            "decode_steps_executed": 0,
            "vram_poll_ns": 0,
            "vram_poll_calls": 0,
            "get_committed_pages_ns": 0,
            "get_committed_pages_calls": 0,
            "estimate_saved_ms_ns": 0,
            "estimate_saved_ms_calls": 0,
            "should_promote_ns": 0,
            "should_promote_calls": 0,
        }

    def __enter__(self) -> "ControllerOverheadProfiler":
        drv = self.driver
        eng = drv.engine
        tb = getattr(eng, "ttt_backend", None)
        cfg = eng.config
        st = self.stats

        self._orig_decode_step = eng.decode_step
        orig_ds = self._orig_decode_step

        def _wrap_ds(*args: Any, **kwargs: Any) -> Any:
            st["decode_steps_executed"] += 1
            return orig_ds(*args, **kwargs)

        eng.decode_step = _wrap_ds  # type: ignore[method-assign]

        self._orig_vram_poll = drv._poll_live_vram_util_frac
        orig_vp = self._orig_vram_poll

        def _wrap_vp(use_live: bool) -> float:
            t0 = time.perf_counter_ns()
            res = orig_vp(use_live)
            st["vram_poll_ns"] += time.perf_counter_ns() - t0
            st["vram_poll_calls"] += 1
            return res

        drv._poll_live_vram_util_frac = _wrap_vp  # type: ignore[method-assign]

        if tb is not None and hasattr(tb, "get_num_committed_pages"):
            self._orig_get_comm = tb.get_num_committed_pages
            orig_gc = self._orig_get_comm

            def _wrap_gc(req_id: int) -> int:
                t0 = time.perf_counter_ns()
                val = orig_gc(req_id)
                st["get_committed_pages_ns"] += time.perf_counter_ns() - t0
                st["get_committed_pages_calls"] += 1
                return val

            tb.get_num_committed_pages = _wrap_gc  # type: ignore[method-assign]

        if "estimate_saved_ms_per_step" in cfg.__dict__:
            self._had_est_attr = True
            self._orig_est_saved = cfg.__dict__["estimate_saved_ms_per_step"]
        else:
            self._orig_est_saved = cfg.estimate_saved_ms_per_step
        orig_est = self._orig_est_saved

        def _wrap_est(*args: Any, **kwargs: Any) -> float:
            t0 = time.perf_counter_ns()
            val = orig_est(*args, **kwargs)
            st["estimate_saved_ms_ns"] += time.perf_counter_ns() - t0
            st["estimate_saved_ms_calls"] += 1
            return val

        cfg.estimate_saved_ms_per_step = _wrap_est  # type: ignore[method-assign]

        if "should_promote_to_primal" in cfg.__dict__:
            self._had_should_attr = True
            self._orig_should_prom = cfg.__dict__["should_promote_to_primal"]
        else:
            self._orig_should_prom = cfg.should_promote_to_primal
        orig_sp = self._orig_should_prom

        def _wrap_sp(*args: Any, **kwargs: Any) -> bool:
            t0 = time.perf_counter_ns()
            val = orig_sp(*args, **kwargs)
            st["should_promote_ns"] += time.perf_counter_ns() - t0
            st["should_promote_calls"] += 1
            return val

        cfg.should_promote_to_primal = _wrap_sp  # type: ignore[method-assign]
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb_exc: Any) -> None:
        drv = self.driver
        if drv is not None:
            eng = drv.engine
            tb = getattr(eng, "ttt_backend", None)
            cfg = eng.config
            if self._orig_decode_step is not None:
                eng.decode_step = self._orig_decode_step  # type: ignore[method-assign]
            if self._orig_vram_poll is not None:
                drv._poll_live_vram_util_frac = self._orig_vram_poll  # type: ignore[method-assign]
            if tb is not None and self._orig_get_comm is not None:
                tb.get_num_committed_pages = self._orig_get_comm  # type: ignore[method-assign]
            if self._had_est_attr:
                cfg.__dict__["estimate_saved_ms_per_step"] = self._orig_est_saved
            else:
                cfg.__dict__.pop("estimate_saved_ms_per_step", None)
            if self._had_should_attr:
                cfg.__dict__["should_promote_to_primal"] = self._orig_should_prom
            else:
                cfg.__dict__.pop("should_promote_to_primal", None)
        self._orig_decode_step = None
        self._orig_vram_poll = None
        self._orig_get_comm = None
        self._orig_est_saved = None
        self._orig_should_prom = None
        self.driver = None  # type: ignore[assignment]


def extract_real_kernel_spills(ktel: Dict[str, Any]) -> Dict[str, Any]:
    """Extract REAL per-kernel register/spill/SMEM telemetry from `get_kernel_telemetry()`.

    Exposes the R5 A4 bug where `ktel.get("n_spills", 0)` always returned `0` because
    `n_spills` actually resides inside `ktel["kernels"][kernel_name]["n_spills"]`.
    """
    buggy_top_level = ktel.get("n_spills", 0) if isinstance(ktel, dict) else None
    kernels_raw = ktel.get("kernels", {}) if isinstance(ktel, dict) else {}
    per_kernel: Dict[str, Dict[str, Any]] = {}
    spill_vals: List[int] = []
    reg_vals: List[int] = []
    for kname, info in sorted(kernels_raw.items()):
        if not isinstance(info, dict):
            continue
        sp = info.get("n_spills")
        rg = info.get("n_regs")
        if sp is not None:
            spill_vals.append(int(sp))
        if rg is not None:
            reg_vals.append(int(rg))
        per_kernel[str(kname)] = {
            "backend": info.get("backend"),
            "n_regs": int(rg) if rg is not None else None,
            "n_spills": int(sp) if sp is not None else None,
            "shared_bytes": int(info["shared_bytes"]) if info.get("shared_bytes") is not None else None,
            "num_warps": int(info["num_warps"]) if info.get("num_warps") is not None else None,
            "num_stages": int(info["num_stages"]) if info.get("num_stages") is not None else None,
            "extra": {
                k: v
                for k, v in info.items()
                if k not in ("backend", "n_regs", "n_spills", "shared_bytes", "num_warps", "num_stages")
            },
        }
    return {
        "buggy_top_level_n_spills": buggy_top_level,
        "num_kernels_recorded": len(per_kernel),
        "real_total_n_spills": int(sum(spill_vals)) if spill_vals else 0,
        "real_max_n_spills": int(max(spill_vals)) if spill_vals else 0,
        "real_max_n_regs": int(max(reg_vals)) if reg_vals else None,
        "any_spill_detected": bool(any(s > 0 for s in spill_vals)),
        "kernels": per_kernel,
    }


# ---------------------------------------------------------------------------
# Probe P1: `serving_engine.py:719` Unconditional `snapshot_request()` A/B
# ---------------------------------------------------------------------------


def _build_p1_workloads(
    gpu_tag: str,
    *,
    base_cfg: DualPageConfig,
    seed: int,
    synthetic: bool,
    selected_workloads: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Build exact P1 workload specs matching historical L4/A100/G4 zero-rollback configs."""
    workloads: List[Dict[str, Any]] = []
    if synthetic:
        c = base_cfg.chunk_size
        specs, prefixes, max_suf, src = build_r4_trace_specs(
            "sharegpt",
            num_reqs=8,
            target_qps=2.0,
            prefix_len=2 * c,
            chunk_size=c,
            max_conc=4,
            max_suffix_cap=3 * c,
            max_gen_cap=20,
            n_prefixes=2,
            seed=2027,
            synthetic_tiny=True,
            allow_network=False,
        )
        workloads.append(
            {
                "name": "syn_sharegpt_qps2",
                "specs": specs,
                "default_prefixes": prefixes,
                "prefix_len": 2 * c,
                "chunk_size": c,
                "phys_size": c,
                "max_conc": 4,
                "max_suf": max_suf,
                "cap_gib": 1.0,
                "arrival_mode": "wall_clock",
                "qps": 2.0,
                "vram_util_frac": 0.0,
                "chunked_suffix_tokens": 0,
                "trace_source": src,
            }
        )
    elif gpu_tag == "l4":
        for qps in (1.0, 2.0):
            specs, prefixes, max_suf, src = build_r4_trace_specs(
                "sharegpt",
                num_reqs=16,
                target_qps=qps,
                prefix_len=2048,
                chunk_size=1024,
                max_conc=8,
                max_suffix_cap=1536,
                max_gen_cap=128,
                n_prefixes=3,
                seed=2027,
                synthetic_tiny=False,
                allow_network=True,
            )
            workloads.append(
                {
                    "name": f"l4_sharegpt_qps{int(qps)}",
                    "specs": specs,
                    "default_prefixes": prefixes,
                    "prefix_len": 2048,
                    "chunk_size": 1024,
                    "phys_size": 128,
                    "max_conc": 8,
                    "max_suf": max_suf,
                    "cap_gib": 6.0,
                    "arrival_mode": "wall_clock",
                    "qps": qps,
                    "vram_util_frac": 0.0,
                    "chunked_suffix_tokens": 0,
                    "trace_source": src,
                }
            )
    elif gpu_tag == "a100":
        # 1) Exact R3 M3 W5 (w5_hetero_mixed, prefix=8192, 18 reqs, vram_util=0.88)
        m3_specs, m3_prefixes, m3_conc, m3_suf = _build_m3_workload_specs(
            "w5_hetero_mixed",
            preset="a100_control",
            chunk_size=1024,
            prefix_len=8192,
            qps=1.0,
            reject_rate=0.2,
            seed=2027,
        )
        workloads.append(
            {
                "name": "r3_m3_w5",
                "specs": m3_specs,
                "default_prefixes": m3_prefixes,
                "prefix_len": 8192,
                "chunk_size": 1024,
                "phys_size": 128,
                "max_conc": m3_conc,
                "max_suf": m3_suf,
                "cap_gib": 16.0,
                "arrival_mode": "logical_step",
                "qps": None,
                "vram_util_frac": 0.88,
                "chunked_suffix_tokens": 512,
                "trace_source": "r3_m3_w5_hetero_mixed",
                "pool_mode": "m3",
            }
        )
        # 2) Exact R3 trace_sharegpt (a100_control, 150 reqs, qps=0.65, prefix=4096)
        r3_specs, r3_prefixes, r3_conc, r3_suf = build_trace_specs(
            "trace_sharegpt",
            preset="a100_control",
            num_reqs=150,
            chunk_size=1024,
            prefix_len=4096,
            seed=2027,
            qps_override=0.65,
        )
        workloads.append(
            {
                "name": "r3_trace_sharegpt",
                "specs": r3_specs,
                "default_prefixes": r3_prefixes,
                "prefix_len": 4096,
                "chunk_size": 1024,
                "phys_size": 128,
                "max_conc": r3_conc,
                "max_suf": r3_suf,
                "cap_gib": 16.0,
                "arrival_mode": "wall_clock",
                "qps": 0.65,
                "vram_util_frac": 0.0,
                "chunked_suffix_tokens": 0,
                "trace_source": "r3_trace_sharegpt_n150",
                "pool_mode": "r3_trace",
            }
        )
        # 3) Exact R5 A2 sharegpt_guard_openloop seed=42 (64 reqs, qps=1.0, prefix=4096, phys=1024)
        r5_specs, r5_prefixes, r5_suf, r5_src = build_r5_sharegpt_long_specs(
            num_reqs=64,
            target_qps=1.0,
            prefix_len=4096,
            chunk_size=1024,
            max_conc=16,
            max_suffix_cap=3072,
            max_gen_cap=256,
            n_prefixes=4,
            seed=42,
            synthetic_tiny=False,
            allow_network=True,
            min_long_frac=0.35,
        )
        workloads.append(
            {
                "name": "r5_a2_sharegpt_s42",
                "specs": r5_specs,
                "default_prefixes": r5_prefixes,
                "prefix_len": 4096,
                "chunk_size": 1024,
                "phys_size": 1024,
                "max_conc": 16,
                "max_suf": r5_suf,
                "cap_gib": 16.0,
                "arrival_mode": "wall_clock",
                "qps": 1.0,
                "vram_util_frac": 0.0,
                "chunked_suffix_tokens": 0,
                "trace_source": r5_src,
                "use_live_vram_util": True,
                "use_calibrated_amortization": True,
            }
        )
        # 4) Exact R4 ShareGPT QPS=1.0 & QPS=2.0 (32 reqs, prefix=2048, phys=128)
        for qps in (1.0, 2.0):
            r4_specs, r4_prefixes, r4_suf, r4_src = build_r4_trace_specs(
                "sharegpt",
                num_reqs=32,
                target_qps=qps,
                prefix_len=2048,
                chunk_size=1024,
                max_conc=8,
                max_suffix_cap=1536,
                max_gen_cap=128,
                n_prefixes=3,
                seed=2027,
                synthetic_tiny=False,
                allow_network=True,
            )
            workloads.append(
                {
                    "name": f"r4_sharegpt_qps{int(qps)}",
                    "specs": r4_specs,
                    "default_prefixes": r4_prefixes,
                    "prefix_len": 2048,
                    "chunk_size": 1024,
                    "phys_size": 128,
                    "max_conc": 8,
                    "max_suf": r4_suf,
                    "cap_gib": 6.0,
                    "arrival_mode": "wall_clock",
                    "qps": qps,
                    "vram_util_frac": 0.0,
                    "chunked_suffix_tokens": 0,
                    "trace_source": r4_src,
                }
            )
    else:
        # RTX PRO 6000 Blackwell (g4): R4 ShareGPT QPS=4 & Azure-Code QPS=1 (rb=0)
        for trace_name, qps, w_name in (
            ("sharegpt", 4.0, "r4_sharegpt_qps4"),
            ("azure_code", 1.0, "r4_azure_code_qps1"),
        ):
            r4_specs, r4_prefixes, r4_suf, r4_src = build_r4_trace_specs(
                trace_name,
                num_reqs=32,
                target_qps=qps,
                prefix_len=2048,
                chunk_size=1024,
                max_conc=8,
                max_suffix_cap=1536,
                max_gen_cap=128,
                n_prefixes=3,
                seed=2027,
                synthetic_tiny=False,
                allow_network=True,
            )
            workloads.append(
                {
                    "name": w_name,
                    "specs": r4_specs,
                    "default_prefixes": r4_prefixes,
                    "prefix_len": 2048,
                    "chunk_size": 1024,
                    "phys_size": 128,
                    "max_conc": 8,
                    "max_suf": r4_suf,
                    "cap_gib": 6.0,
                    "arrival_mode": "wall_clock",
                    "qps": qps,
                    "vram_util_frac": 0.0,
                    "chunked_suffix_tokens": 0,
                    "trace_source": r4_src,
                }
            )

    if selected_workloads:
        wanted = {w.strip() for w in selected_workloads if w.strip()}
        workloads = [w for w in workloads if w["name"] in wanted]
    return workloads


def _make_p1_engine(
    *,
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: Sequence[torch.Tensor],
    proj_w: Sequence[Optional[torch.Tensor]],
    b_name: str,
    wl: Dict[str, Any],
    hw_params: Dict[str, float],
    device: torch.device,
    dtype: torch.dtype,
    gpu_tag: str,
) -> Qwen3DualPageEngine:
    bspec = P1_BASELINE_SPECS[b_name]
    specs = wl["specs"]
    prefixes = wl["default_prefixes"]
    prefix_len = int(wl["prefix_len"])
    chunk_size = int(wl["chunk_size"])
    phys_size = int(wl["phys_size"])
    max_conc = int(wl["max_conc"])
    max_suf = int(wl["max_suf"])
    n_prefixes = len(prefixes)
    max_batch_slots = max_conc + n_prefixes + 2
    pool_mode = wl.get("pool_mode", "r4")
    prefix_promoted = bool(bspec["auto_promote_shared_prefix"] or bspec["promotion_policy"] != "always_dual")

    if pool_mode == "m3":
        pool_pages, max_pages_req = _compute_m3_pool_pages(
            specs,
            prefix_len=prefix_len,
            chunk_size=chunk_size,
            phys_size=phys_size,
            max_conc=max_conc,
            preset="a100_control",
            base_cfg=base_cfg,
            prefix_promoted=prefix_promoted,
        )
    elif pool_mode == "r3_trace":
        pool_pages, max_pages_req = _compute_trace_pool_pages(
            specs,
            num_shared_prefixes=n_prefixes,
            prefix_len=prefix_len,
            chunk_size=chunk_size,
            phys_size=phys_size,
            max_conc=max_conc,
            preset="a100_control",
            base_cfg=base_cfg,
            prefix_promoted=prefix_promoted,
        )
    else:
        pool_pages, max_pages_req = _compute_r4_pool_pages(
            specs,
            num_shared_prefixes=n_prefixes,
            prefix_len=prefix_len,
            chunk_size=chunk_size,
            phys_size=phys_size,
            max_conc=max_conc,
            cap_gib=float(wl["cap_gib"]),
            base_cfg=base_cfg,
            prefix_promoted=False,
        )

    pol = str(bspec["promotion_policy"])
    if pol == "always_dual" and not bspec["auto_promote_shared_prefix"]:
        anchor_pool_sz = 4
    elif gpu_tag == "l4":
        anchor_pool_sz = max(8, min(16, n_prefixes + max_batch_slots + 2))
    else:
        anchor_pool_sz = max(16, min(32, n_prefixes + max_batch_slots + 4))

    cfg_kwargs: Dict[str, Any] = dict(
        chunk_size=chunk_size,
        physical_page_size=phys_size,
        max_batch_size=max_batch_slots,
        anchor_pool_size=anchor_pool_sz,
        page_pool_size=max(16, pool_pages),
        max_pages_per_request=max(8, max_pages_req),
        promotion_policy=pol,
        fixed_merge_k=int(bspec["fixed_merge_k"]),
        split_t=recommended_split_t(max(1, max_conc)),
    )
    if wl.get("use_calibrated_amortization"):
        cfg_kwargs.update(
            promo_latency_ms=float(hw_params["seed_promo_latency_ms"]),
            hw_bw_hbm_gbs=float(hw_params["bw_hbm_gbs"]),
            hw_bw_l2_gbs=float(hw_params["bw_l2_gbs"]),
            hw_rho_l2=float(hw_params["rho_l2"]),
            hw_t_launch_ms=float(hw_params["t_launch_ms"]),
            hw_num_ttt_layers=int(base_cfg.num_ttt_layers),
        )
    cfg = clone_config(base_cfg, **cfg_kwargs)
    eng = Qwen3DualPageEngine(
        model=model,
        config=cfg,
        conv_w_layers=conv_w,
        proj_w_layers=proj_w,
        backend=str(bspec["backend"]),
        max_kv_len=prefix_len + max_suf + 64,
        device=device,
        dtype=dtype,
        shared_prefix_only=True,
        static_kv_max_seq_len=prefix_len + 64,
    )
    eng.register_shared_prefix_cache(max_suffix_len=max_suf + 32)
    return eng


def run_p1_snapshot_ab(
    *,
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: Sequence[torch.Tensor],
    proj_w: Sequence[Optional[torch.Tensor]],
    device: torch.device,
    dtype: torch.dtype,
    gpu_tag: str,
    out_dir: Path,
    seed: int,
    synthetic: bool,
    resume: bool,
    selected_workloads: Optional[Sequence[str]] = None,
    max_batch_seconds: float = 0.0,
    start_monotonic: Optional[float] = None,
) -> Dict[str, Any]:
    """Probe P1: A/B reproduction of `serving_engine.py:719` `snapshot_request()` bug."""
    rec_path = out_dir / "p1_snapshot_ab.jsonl"
    if not resume and rec_path.exists():
        rec_path.unlink()
    completed = load_completed_keys(rec_path, ("record_key",)) if resume else set()
    t_start = time.monotonic() if start_monotonic is None else float(start_monotonic)
    hw_params = get_calibrated_hw_params(gpu_tag)
    workloads = _build_p1_workloads(
        gpu_tag,
        base_cfg=base_cfg,
        seed=seed,
        synthetic=synthetic,
        selected_workloads=selected_workloads,
    )
    backends = ("cow_pllm_fp32", "cow_rw_ttt_bf16", "dualpage_cost_aware", "dualpage_autopromo")

    for wl in workloads:
        if _budget_exceeded(t_start, max_batch_seconds):
            break
        wname = wl["name"]
        specs: List[RequestSpec] = wl["specs"]
        rb_count = sum(1 for sp in specs if sp.rollback_at_step is not None)
        for b_name in backends:
            bspec = P1_BASELINE_SPECS[b_name]
            modes = ("current_buggy", "fair_no_unused_snapshot") if bspec["has_snapshot_bug"] else ("fair_no_unused_snapshot",)
            for snap_mode in modes:
                if _budget_exceeded(t_start, max_batch_seconds):
                    break
                rk = f"p1_{wname}_{b_name}_{snap_mode}"
                if (rk,) in completed:
                    continue
                clear_cuda_memory()
                eng: Optional[Qwen3DualPageEngine] = None
                driver: Optional[ContinuousBatchingDriver] = None
                snap_patch: Optional[SnapshotModePatch] = None
                try:
                    eng = _make_p1_engine(
                        model=model,
                        base_cfg=base_cfg,
                        conv_w=conv_w,
                        proj_w=proj_w,
                        b_name=b_name,
                        wl=wl,
                        hw_params=hw_params,
                        device=device,
                        dtype=dtype,
                        gpu_tag=gpu_tag,
                    )
                    if device.type == "cuda":
                        _warmup_engine_for_serving(
                            eng,
                            prefix_len=int(wl["prefix_len"]),
                            chunk_size=int(wl["chunk_size"]),
                            max_conc=int(wl["max_conc"]),
                            max_suffix_len=int(wl["max_suf"]) + 32,
                            device=device,
                        )
                    driver = ContinuousBatchingDriver(
                        eng,
                        max_concurrency=int(wl["max_conc"]),
                        ttft_slo_ms=DEFAULT_SLO_TIERS["SLO1"][0],
                        tpot_slo_ms=DEFAULT_SLO_TIERS["SLO1"][1],
                        vram_util_frac=float(wl["vram_util_frac"]),
                        use_live_vram_util=bool(wl.get("use_live_vram_util", False)),
                        use_calibrated_amortization=bool(wl.get("use_calibrated_amortization", False)),
                        default_prefix_ids=wl["default_prefixes"],
                        auto_promote_shared_prefix=bool(bspec["auto_promote_shared_prefix"]),
                        auto_promote_min_prefix_len=16 if synthetic else 512,
                        auto_promote_min_fanout=2,
                        chunked_suffix_prefill_tokens=int(wl.get("chunked_suffix_tokens", 0)),
                        async_promotion=bool(bspec["async_promotion"]),
                        arrival_mode=str(wl["arrival_mode"]),
                        slo_tiers=DEFAULT_SLO_TIERS,
                    )
                    with SnapshotModePatch(eng, specs, snap_mode) as snap_patch:
                        res = driver.run(specs)
                        snap_stats = dict(snap_patch.stats)

                    tok_s = float(res["throughput_tok_per_s"])
                    peak_gib = float(res["peak_vram_gib"])
                    tok_gb_s = compute_tokens_per_gb_s(tok_s, peak_gib)
                    vram_bd = extract_vram_breakdown(eng)
                    tb_tel = eng.get_telemetry().get("ttt", {})
                    slo1 = res.get("slo_tiers", {}).get("SLO1", {})
                    rec = make_r6_record(
                        probe="p1_snapshot_ab",
                        record_key=rk,
                        gpu_tag=gpu_tag,
                        status=STATUS_COLLECTED,
                        payload={
                            "workload": wname,
                            "trace_source": wl.get("trace_source"),
                            "baseline": b_name,
                            "backend": bspec["backend"],
                            "snapshot_mode": snap_mode,
                            "dualpage_snapshot_invariant": not bool(bspec["has_snapshot_bug"]),
                            "arrival_mode": wl["arrival_mode"],
                            "qps": wl["qps"],
                            "num_requests": len(specs),
                            "rollback_requests": rb_count,
                            "completed_requests": int(res["completed_requests"]),
                            "prefix_len": int(wl["prefix_len"]),
                            "chunk_size": int(wl["chunk_size"]),
                            "physical_page_size": int(wl["phys_size"]),
                            "max_conc": int(wl["max_conc"]),
                            "oom": False,
                            "peak_vram_gib": round(peak_gib, 5),
                            "throughput_tok_per_s": round(tok_s, 3),
                            "tokens_per_gb_s": round(tok_gb_s, 4),
                            "total_wall_ms": round(float(res["total_wall_ms"]), 3),
                            "ttft_p50_ms": round(float(res["ttft_p50_ms"]), 3),
                            "ttft_p95_ms": round(float(res["ttft_p95_ms"]), 3),
                            "tpot_p50_ms": round(float(res["tpot_p50_ms"]), 3),
                            "tpot_p95_ms": round(float(res["tpot_p95_ms"]), 3),
                            "tpot_p99_ms": round(float(res["tpot_p99_ms"]), 3),
                            "slo1_attainment_p95": slo1.get("joint_slo_attainment_p95", 0.0),
                            "promotions": int(res.get("promotions", 0)),
                            "auto_promoted_prefixes": int(res.get("auto_promoted_prefixes", 0)),
                            "cow_copies": tb_tel.get("cow_copies"),
                            "cow_materialized_slots": tb_tel.get("cow_materialized_slots"),
                            "snapshot_stats": snap_stats,
                            "vram_breakdown": vram_bd,
                            "gpu_clock_snapshot": query_gpu_clock_snapshot(),
                        },
                    )
                    append_jsonl(rec_path, rec)
                    print(
                        f"[P1] {wname} | {b_name} ({snap_mode}): "
                        f"vram={peak_gib:.3f} GiB tok/s={tok_s:.2f} Tok/(GB*s)={tok_gb_s:.3f} "
                        f"p95_tpot={res['tpot_p95_ms']:.2f}ms snap_peak={snap_stats['peak_snapshot_bytes']/(1024**3):.3f}GiB",
                        flush=True,
                    )
                except Exception as exc:
                    is_oom = is_oom_error(exc)
                    peak_gib = (
                        float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
                        if device.type == "cuda"
                        else 0.0
                    )
                    rec = make_r6_record(
                        probe="p1_snapshot_ab",
                        record_key=rk,
                        gpu_tag=gpu_tag,
                        status=STATUS_OOM if is_oom else STATUS_ERROR,
                        payload={
                            "workload": wname,
                            "baseline": b_name,
                            "backend": bspec["backend"],
                            "snapshot_mode": snap_mode,
                            "num_requests": len(specs),
                            "rollback_requests": rb_count,
                            "oom": bool(is_oom),
                            "peak_vram_gib": round(peak_gib, 5),
                            "throughput_tok_per_s": None,
                            "tokens_per_gb_s": None,
                            "tpot_p95_ms": None,
                        },
                        error_code="CUDA_OOM" if is_oom else "P1_RUN_ERROR",
                        error_detail=repr(exc)[:800],
                    )
                    append_jsonl(rec_path, rec)
                    print(
                        f"[P1] {wname} | {b_name} ({snap_mode}): {'OOM' if is_oom else 'ERROR'} "
                        f"peak_vram={peak_gib:.3f} GiB -> {repr(exc)[:180]}",
                        flush=True,
                    )
                finally:
                    if eng is not None:
                        with contextlib.suppress(Exception):
                            eng.close()
                    snap_patch = None
                    driver = None
                    eng = None
                    clear_cuda_memory()

    loaded = _load_jsonl_records(rec_path)
    return {"probe": "p1_snapshot_ab", "num_records": len(loaded), "records": loaded}


# ---------------------------------------------------------------------------
# Probe P2: Fair E2E 64-tok Continuous Decode + Divergent Post-Fork Chunks
# ---------------------------------------------------------------------------


def _build_p2_grid(
    gpu_tag: str,
    *,
    chunk_size: int,
    synthetic: bool,
    regimes: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Build P2 `(regime, prefix_len, batch_size, private_chunks)` matrix."""
    grid: List[Dict[str, Any]] = []
    if synthetic:
        grid = [
            {"regime": "zero_private", "prefix_len": 2 * chunk_size, "batch_size": 2, "private_chunks": 0, "max_new": 8},
            {"regime": "divergent_1c", "prefix_len": 2 * chunk_size, "batch_size": 2, "private_chunks": 1, "max_new": 8},
            {"regime": "divergent_2c", "prefix_len": 2 * chunk_size, "batch_size": 2, "private_chunks": 2, "max_new": 8},
        ]
    elif gpu_tag == "l4":
        grid = [
            {"regime": "zero_private", "prefix_len": 4096, "batch_size": 8, "private_chunks": 0, "max_new": 64},
            {"regime": "divergent_1c", "prefix_len": 2048, "batch_size": 8, "private_chunks": 1, "max_new": 64},
            {"regime": "divergent_2c", "prefix_len": 2048, "batch_size": 8, "private_chunks": 2, "max_new": 64},
        ]
    elif gpu_tag == "a100":
        # (a) Exact R3 H2H regime: 0 private chunks at 8K B=16/32
        for b in (16, 32):
            grid.append({"regime": "zero_private", "prefix_len": 8192, "batch_size": b, "private_chunks": 0, "max_new": 64})
        # (b) 1 & 2 divergent post-fork private chunks at 4K/8K B=8/16/32
        for plen in (4096, 8192):
            for b in (8, 16, 32):
                for pc in (1, 2):
                    grid.append(
                        {
                            "regime": f"divergent_{pc}c",
                            "prefix_len": plen,
                            "batch_size": b,
                            "private_chunks": pc,
                            "max_new": 64,
                        }
                    )
    else:
        # RTX PRO 6000 Blackwell (g4)
        # (a) Exact R3 H2H regime: 0 private chunks at 16K B=32
        grid.append({"regime": "zero_private", "prefix_len": 16384, "batch_size": 32, "private_chunks": 0, "max_new": 64})
        # (b) 1 & 2 divergent post-fork private chunks at 8K/16K B=16/32
        for plen in (8192, 16384):
            for b in (16, 32):
                for pc in (1, 2):
                    grid.append(
                        {
                            "regime": f"divergent_{pc}c",
                            "prefix_len": plen,
                            "batch_size": b,
                            "private_chunks": pc,
                            "max_new": 64,
                        }
                    )
    if regimes:
        wanted = {r.strip() for r in regimes if r.strip()}
        grid = [g for g in grid if g["regime"] in wanted]
    return grid


def run_p2_h2h_and_divergent_fork(
    *,
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: Sequence[torch.Tensor],
    proj_w: Sequence[Optional[torch.Tensor]],
    device: torch.device,
    dtype: torch.dtype,
    gpu_tag: str,
    out_dir: Path,
    seed: int,
    synthetic: bool,
    resume: bool,
    regimes: Optional[Sequence[str]] = None,
    max_batch_seconds: float = 0.0,
    start_monotonic: Optional[float] = None,
) -> Dict[str, Any]:
    """Probe P2: Fair E2E 64-tok continuous decode vs old extrapolation on 0/1/2 private chunks."""
    rec_path = out_dir / "p2_h2h_and_divergent_fork.jsonl"
    if not resume and rec_path.exists():
        rec_path.unlink()
    completed = load_completed_keys(rec_path, ("record_key",)) if resume else set()
    t_start = time.monotonic() if start_monotonic is None else float(start_monotonic)

    chunk_size = base_cfg.chunk_size
    phys_size = 128 if (device.type == "cuda" and not synthetic and chunk_size >= 1024) else chunk_size
    sub = chunk_size // phys_size
    grid = _build_p2_grid(gpu_tag, chunk_size=chunk_size, synthetic=synthetic, regimes=regimes)
    rng = random.Random(int(seed) * 1009 + 701)

    backend_variants = (
        ("dualpage_always_dual", "dualpage", False),
        ("dualpage_autopromo", "dualpage", True),
        ("cow_pllm_fp32", "cow_pllm_fp32", True),
        ("cow_rw_ttt_bf16", "cow_rw_ttt_bf16", True),
    )
    exec_modes = ("eager", "cuda_graph") if device.type == "cuda" else ("eager",)

    for cell in grid:
        if _budget_exceeded(t_start, max_batch_seconds):
            break
        plen = int(cell["prefix_len"])
        bsz = int(cell["batch_size"])
        priv_chunks = int(cell["private_chunks"])
        max_new = int(cell["max_new"])
        regime = str(cell["regime"])
        priv_toks = priv_chunks * chunk_size

        prefix_t = torch.tensor(
            [100 + (j % 400) for j in range(plen)], device=device, dtype=torch.long
        )
        priv_suffixes = [
            torch.tensor(
                [100 + ((i * 37 + j * 7 + rng.randint(0, 5)) % 400) for j in range(priv_toks)],
                device=device,
                dtype=torch.long,
            )
            for i in range(bsz)
        ] if priv_toks > 0 else []

        for label, backend_name, mat_prefix_anchor in backend_variants:
            for exec_mode in exec_modes:
                if _budget_exceeded(t_start, max_batch_seconds):
                    break
                rk = f"p2_{regime}_L{plen}_B{bsz}_pc{priv_chunks}_{label}_{exec_mode}"
                if (rk,) in completed:
                    continue
                clear_cuda_memory()
                eng: Optional[Qwen3DualPageEngine] = None
                try:
                    decode_headroom = max(32, max_new + 32)
                    max_suf_len = priv_toks + decode_headroom + 32
                    max_kv_len = plen + max_suf_len + 64
                    prefix_pages = (plen + phys_size - 1) // phys_size if not mat_prefix_anchor else 0
                    priv_pages_each = (priv_toks + phys_size - 1) // phys_size
                    staging_each = max(sub + 2, (max_new + phys_size - 1) // phys_size + 4)
                    pool_pages = max(16, prefix_pages + 4 + bsz * (priv_pages_each + staging_each) + 8)
                    max_pages_req = max(16, ((plen + phys_size - 1) // phys_size) + priv_pages_each + staging_each + 4)

                    cfg = clone_config(
                        base_cfg,
                        chunk_size=chunk_size,
                        physical_page_size=phys_size,
                        max_batch_size=bsz + 3,
                        anchor_pool_size=8 if (backend_name == "dualpage") else 4,
                        page_pool_size=pool_pages,
                        max_pages_per_request=max_pages_req,
                        promotion_policy="always_dual",
                        split_t=recommended_split_t(bsz),
                    )
                    eng = Qwen3DualPageEngine(
                        model=model,
                        config=cfg,
                        conv_w_layers=conv_w,
                        proj_w_layers=proj_w,
                        backend=backend_name,
                        max_kv_len=max_kv_len,
                        device=device,
                        dtype=dtype,
                        shared_prefix_only=True,
                        static_kv_max_seq_len=plen + 64,
                    )
                    eng.register_shared_prefix_cache(max_suffix_len=max_suf_len)

                    # Unmeasured Triton JIT warmup so compile spikes never distort TTFT/TPOT
                    warm_len = min(plen, chunk_size)
                    eng.attach_shared_prefix(
                        ("__p2_warm__", plen),
                        prefix_t[:warm_len],
                        owner_req_id=-1,
                        force_materialize_anchor=mat_prefix_anchor,
                    )
                    eng.decode_step(torch.tensor([42], device=device, dtype=torch.long), [-1], use_cuda_graph=False)
                    eng.free_request(-1)
                    if eng.shared_kv_cache is not None:
                        eng.shared_kv_cache.prefix_k.pop(("__p2_warm__", plen), None)
                        eng.shared_kv_cache.prefix_v.pop(("__p2_warm__", plen), None)
                        eng.shared_kv_cache.prefix_len_map.pop(("__p2_warm__", plen), None)
                    if backend_name == "dualpage":
                        eng.ttt_backend.anchor_pool.evict_unreferenced()
                        eng.ttt_backend._sync_slab_evictions()
                    elif isinstance(getattr(eng.ttt_backend, "_prefix_index", None), dict):
                        w_cid = eng.ttt_backend._prefix_index.pop(("__p2_warm__", plen), None)
                        if w_cid and w_cid in eng.ttt_backend._cow_slots:
                            eng.ttt_backend._cow_slots.pop(w_cid, None)
                        eng.ttt_backend._cow_copies = 0

                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                        torch.cuda.reset_peak_memory_stats(device)

                    # Prefill shared prefix + fork B branches + optional divergent private suffixes
                    req_ids = list(range(1, bsz + 1))
                    t0_prefill = time.perf_counter()
                    p_res = eng.attach_shared_prefix(
                        ("p2_pref", plen, priv_chunks),
                        prefix_t,
                        owner_req_id=0,
                        force_materialize_anchor=mat_prefix_anchor,
                    )
                    first_toks = [int(torch.argmax(p_res["logits"][0]).item())] * bsz
                    for idx, rid in enumerate(req_ids):
                        eng.fork_request(0, rid)
                        if priv_toks > 0:
                            lg = eng.prefill(priv_suffixes[idx], req_id=rid)
                            first_toks[idx] = int(torch.argmax(lg[0]).item())
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    ttft_ms = (time.perf_counter() - t0_prefill) * 1000.0

                    # Capture CUDA Graph if requested (captured ONCE right after prefill, before decode!)
                    cg_capture_ms = 0.0
                    use_cg = exec_mode == "cuda_graph" and device.type == "cuda"
                    if use_cg:
                        t_cg0 = time.perf_counter()
                        eng.capture_decode_graph(
                            req_ids,
                            warmup_iters=3,
                            capture_boundary_graph=(backend_name == "dualpage" and cfg.track == "T2"),
                        )
                        torch.cuda.synchronize(device)
                        cg_capture_ms = (time.perf_counter() - t_cg0) * 1000.0

                    # Save post-prefill state so BOTH old_extrapolated AND fair_e2e_64tok start identically
                    slots = [eng._get_slot(r) for r in req_ids]
                    init_seq = eng.kv_cache.seq_lens.clone()
                    init_suf = eng.shared_kv_cache.suffix_lens.clone() if eng.shared_kv_cache is not None else None
                    init_cp = (
                        eng.ttt_backend.page_pool.chunk_pos.clone()
                        if backend_name == "dualpage"
                        else eng.ttt_backend.chunk_pos.clone()
                    )
                    init_nc = (
                        eng.ttt_backend.page_pool.num_committed_pages.clone()
                        if backend_name == "dualpage"
                        else None
                    )
                    init_th = (
                        eng.ttt_backend.page_pool.t_hist.clone()
                        if backend_name == "dualpage"
                        else None
                    )

                    init_shadow_pos = dict(eng._pllm_shadow_pos) if use_cg else {}

                    def _restore_post_prefill() -> None:
                        eng.kv_cache.seq_lens.copy_(init_seq)
                        if eng.shared_kv_cache is not None and init_suf is not None:
                            eng.shared_kv_cache.suffix_lens.copy_(init_suf)
                        if backend_name == "dualpage":
                            eng.ttt_backend.page_pool.chunk_pos.copy_(init_cp)
                            assert init_nc is not None and init_th is not None
                            eng.ttt_backend.page_pool.num_committed_pages.copy_(init_nc)
                            eng.ttt_backend.page_pool.t_hist.copy_(init_th)
                        else:
                            eng.ttt_backend.chunk_pos.copy_(init_cp)
                        if use_cg:
                            eng._pllm_shadow_pos = dict(init_shadow_pos)

                    # (1) Old R3 H2H extrapolated method (reset state every step + median * (max_new-1))
                    tok_fixed = torch.tensor(first_toks, device=device, dtype=torch.long)

                    def _extrap_step() -> None:
                        _restore_post_prefill()
                        eng.decode_step(tok_fixed, req_ids, use_cuda_graph=use_cg)

                    lat_extrap = measure_latency_ms(
                        _extrap_step, warmup=2, iters=3 if synthetic else 8
                    )
                    extrap_tpot_med = float(lat_extrap["median_ms"])
                    extrap_decode_tok_s = (bsz * 1000.0) / max(1e-6, extrap_tpot_med)
                    extrap_e2e_ms = ttft_ms + max(0, max_new - 1) * extrap_tpot_med
                    extrap_e2e_tok_s = (bsz * max_new * 1000.0) / max(1e-6, extrap_e2e_ms)

                    # (2) Fair E2E continuous `max_new`-token decode (NO state reset, real KV growth!)
                    _restore_post_prefill()
                    n_dec_steps = max(1, max_new - 1)
                    # Pre-generate deterministic next-token sequence or feed argmax without host sync
                    # Using GPU argmax directly into `cur_toks` keeps continuous decode 100% async on GPU!
                    cur_toks = torch.tensor(first_toks, device=device, dtype=torch.long)
                    ev_starts = [torch.cuda.Event(enable_timing=True) for _ in range(n_dec_steps)] if device.type == "cuda" else []
                    ev_ends = [torch.cuda.Event(enable_timing=True) for _ in range(n_dec_steps)] if device.type == "cuda" else []
                    cpu_step_ms: List[float] = []

                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    t0_dec = time.perf_counter()
                    for s_i in range(n_dec_steps):
                        if device.type == "cuda":
                            ev_starts[s_i].record()
                            lg_b = eng.decode_step(cur_toks, req_ids, use_cuda_graph=use_cg)
                            cur_toks = torch.argmax(lg_b, dim=-1)
                            ev_ends[s_i].record()
                        else:
                            ts0 = time.perf_counter()
                            lg_b = eng.decode_step(cur_toks, req_ids, use_cuda_graph=False)
                            cur_toks = torch.argmax(lg_b, dim=-1)
                            cpu_step_ms.append((time.perf_counter() - ts0) * 1000.0)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    fair_decode_total_ms = (time.perf_counter() - t0_dec) * 1000.0

                    if device.type == "cuda":
                        step_ms = [float(ev_starts[i].elapsed_time(ev_ends[i])) for i in range(n_dec_steps)]
                    else:
                        step_ms = cpu_step_ms

                    fair_tpot_mean_ms = fair_decode_total_ms / float(n_dec_steps)
                    fair_tpot_p50_ms = float(statistics.median(step_ms)) if step_ms else fair_tpot_mean_ms
                    fair_tpot_p95_ms = float(percentile(step_ms, 95)) if step_ms else fair_tpot_mean_ms
                    fair_decode_tok_s = (bsz * n_dec_steps * 1000.0) / max(1e-6, fair_decode_total_ms)
                    fair_e2e_total_ms = ttft_ms + fair_decode_total_ms
                    fair_e2e_tok_s = (bsz * max_new * 1000.0) / max(1e-6, fair_e2e_total_ms)
                    extrap_bias_e2e_pct = (
                        (extrap_e2e_tok_s - fair_e2e_tok_s) / max(1e-6, fair_e2e_tok_s) * 100.0
                    )
                    extrap_bias_tpot_pct = (
                        (extrap_tpot_med - fair_tpot_mean_ms) / max(1e-6, fair_tpot_mean_ms) * 100.0
                    )

                    peak_vram_gib = (
                        float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
                        if device.type == "cuda"
                        else 0.0
                    )
                    vram_bd = extract_vram_breakdown(eng)
                    tel = eng.get_telemetry()
                    tb_tel = tel.get("ttt", {})

                    rec = make_r6_record(
                        probe="p2_h2h_and_divergent_fork",
                        record_key=rk,
                        gpu_tag=gpu_tag,
                        status=STATUS_COLLECTED,
                        payload={
                            "regime": regime,
                            "prefix_len": plen,
                            "batch_size": bsz,
                            "private_chunks": priv_chunks,
                            "private_tokens_per_branch": priv_toks,
                            "max_new_tokens": max_new,
                            "chunk_size": chunk_size,
                            "physical_page_size": phys_size,
                            "variant": label,
                            "backend": backend_name,
                            "prefix_materialized_anchor": mat_prefix_anchor,
                            "exec_mode": exec_mode,
                            "oom": False,
                            "ttft_ms": round(ttft_ms, 4),
                            "cg_capture_ms": round(cg_capture_ms, 4),
                            "extrap_tpot_median_ms": round(extrap_tpot_med, 4),
                            "extrap_decode_tok_s": round(extrap_decode_tok_s, 3),
                            "extrap_e2e_ms": round(extrap_e2e_ms, 4),
                            "extrap_e2e_tok_s": round(extrap_e2e_tok_s, 3),
                            "fair_decode_total_ms": round(fair_decode_total_ms, 4),
                            "fair_tpot_mean_ms": round(fair_tpot_mean_ms, 4),
                            "fair_tpot_p50_ms": round(fair_tpot_p50_ms, 4),
                            "fair_tpot_p95_ms": round(fair_tpot_p95_ms, 4),
                            "fair_decode_tok_s": round(fair_decode_tok_s, 3),
                            "fair_e2e_total_ms": round(fair_e2e_total_ms, 4),
                            "fair_e2e_tok_s": round(fair_e2e_tok_s, 3),
                            "extrap_bias_e2e_tok_s_pct": round(extrap_bias_e2e_pct, 3),
                            "extrap_bias_tpot_pct": round(extrap_bias_tpot_pct, 3),
                            "peak_vram_gib": round(peak_vram_gib, 5),
                            "fair_tokens_per_gb_s": round(compute_tokens_per_gb_s(fair_e2e_tok_s, peak_vram_gib), 4),
                            "cuda_graph_replays": int(tel.get("cuda_graph_replays", 0)),
                            "cow_copies": tb_tel.get("cow_copies"),
                            "cow_materialized_slots": tb_tel.get("cow_materialized_slots"),
                            "actual_path": extract_actual_path(eng),
                            "vram_breakdown": vram_bd,
                            "gpu_clock_snapshot": query_gpu_clock_snapshot(),
                        },
                    )
                    append_jsonl(rec_path, rec)
                    print(
                        f"[P2] {regime} L={plen} B={bsz} pc={priv_chunks} | {label} ({exec_mode}): "
                        f"fair_e2e={fair_e2e_tok_s:.1f} tok/s (extrap={extrap_e2e_tok_s:.1f}, bias={extrap_bias_e2e_pct:+.1f}%) "
                        f"tpot={fair_tpot_mean_ms:.2f}ms vram={peak_vram_gib:.2f}GiB",
                        flush=True,
                    )
                except Exception as exc:
                    is_oom = is_oom_error(exc)
                    peak_gib = (
                        float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
                        if device.type == "cuda"
                        else 0.0
                    )
                    rec = make_r6_record(
                        probe="p2_h2h_and_divergent_fork",
                        record_key=rk,
                        gpu_tag=gpu_tag,
                        status=STATUS_OOM if is_oom else STATUS_ERROR,
                        payload={
                            "regime": regime,
                            "prefix_len": plen,
                            "batch_size": bsz,
                            "private_chunks": priv_chunks,
                            "variant": label,
                            "backend": backend_name,
                            "exec_mode": exec_mode,
                            "oom": bool(is_oom),
                            "peak_vram_gib": round(peak_gib, 5),
                        },
                        error_code="CUDA_OOM" if is_oom else "P2_RUN_ERROR",
                        error_detail=repr(exc)[:800],
                    )
                    append_jsonl(rec_path, rec)
                    print(
                        f"[P2] {regime} L={plen} B={bsz} pc={priv_chunks} | {label} ({exec_mode}): "
                        f"{'OOM' if is_oom else 'ERROR'} peak_vram={peak_gib:.2f}GiB",
                        flush=True,
                    )
                finally:
                    if eng is not None:
                        with contextlib.suppress(Exception):
                            eng.close()
                        del eng
                    clear_cuda_memory()

    loaded = _load_jsonl_records(rec_path)
    return {"probe": "p2_h2h_and_divergent_fork", "num_records": len(loaded), "records": loaded}


# ---------------------------------------------------------------------------
# Probe P3: `cow_pllm_fp32` Eager Sync/Serial Penalty & Full 36L Eager vs CG
# ---------------------------------------------------------------------------


def run_p3_cow_eager_and_cg_serving(
    *,
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: Sequence[torch.Tensor],
    proj_w: Sequence[Optional[torch.Tensor]],
    device: torch.device,
    dtype: torch.dtype,
    gpu_tag: str,
    out_dir: Path,
    seed: int,
    synthetic: bool,
    resume: bool,
    max_batch_seconds: float = 0.0,
    start_monotonic: Optional[float] = None,
) -> Dict[str, Any]:
    """Probe P3: (a) `cow_pllm_fp32` Eager `cow_groups=None` vs pre-cached vs batched readout;
    (b) Full 36L `Qwen3-4B` Eager vs CUDA Graph decode TPOT across `B in {1,2,4,8,16}` for SLO1.
    """
    rec_path = out_dir / "p3_cow_eager_and_cg_serving.jsonl"
    if not resume and rec_path.exists():
        rec_path.unlink()
    completed = load_completed_keys(rec_path, ("record_key",)) if resume else set()
    t_start = time.monotonic() if start_monotonic is None else float(start_monotonic)

    # --- Part P3(a): Isolated 6-layer CoWPLLMFP32Baseline divergent readout comparison ---
    p3a_batches = (2, 4) if synthetic else ((8, 16) if gpu_tag == "l4" else (8, 16, 32))
    warmup_3a = 2 if synthetic else 5
    iters_3a = 4 if synthetic else 15
    trials_3a = 3 if synthetic else 7

    w_down_0 = [
        model.model.layers[l].mlp.down_proj.weight.detach().to(device=device, dtype=dtype)
        for l in base_cfg.ttt_layers
    ]

    for bsz in p3a_batches:
        if _budget_exceeded(t_start, max_batch_seconds):
            break
        rk = f"p3a_cow_6l_divergent_B{bsz}"
        if (rk,) not in completed:
            clear_cuda_memory()
            cow_be: Optional[CoWPLLMFP32Baseline] = None
            stacked_deltas: Optional[List[torch.Tensor]] = None
            try:
                cfg_3a = clone_config(base_cfg, max_batch_size=bsz + 2)
                cow_be = CoWPLLMFP32Baseline(
                    config=cfg_3a,
                    w_down_0_layers=w_down_0,
                    conv_w_layers=conv_w,
                    proj_w_layers=proj_w,
                    device=device,
                    dtype=dtype,
                )
                req_ids = list(range(bsz))
                for rid in req_ids:
                    cow_be.register_request(rid)
                    # Force each branch to have its own unique divergent FP32 delta matrix (G = B)
                    cid = cow_be._materialize_private_copy(rid)
                    for l in range(cfg_3a.num_ttt_layers):
                        cow_be._cow_slots[cid].tensors[l].normal_(mean=0.0, std=1e-4)

                slots = [cow_be.get_slot_id(r) for r in req_ids]
                slot_ids_t = torch.tensor(slots, device=device, dtype=torch.int32)
                cow_groups_cached = cow_be.build_static_cow_groups(slots)
                z_b = torch.randn((bsz, cfg_3a.d_ff), device=device, dtype=dtype) * 0.02
                t_b = torch.randn((bsz, cfg_3a.d_model), device=device, dtype=dtype) * 0.02

                # Contiguous stacked FP32 deltas for fair batched Triton readout comparison
                stacked_deltas = [
                    torch.stack(
                        [cow_be._cow_slots[cow_be._req_cow_id[r]].tensors[l] for r in req_ids],
                        dim=0,
                    ).contiguous()
                    for l in range(cfg_3a.num_ttt_layers)
                ]
                contig_slot_ids = torch.arange(bsz, device=device, dtype=torch.int32)
                delta_out_buf = torch.empty((bsz, cfg_3a.d_model), device=device, dtype=torch.float32)

                def _run_cow_none() -> torch.Tensor:
                    out = None
                    for l in range(cfg_3a.num_ttt_layers):
                        out = cow_be.decode_layer_step(l, z_b, t_b, slot_ids_t, cow_groups=None)
                    assert out is not None
                    return out

                def _run_cow_cached() -> torch.Tensor:
                    out = None
                    for l in range(cfg_3a.num_ttt_layers):
                        out = cow_be.decode_layer_step(l, z_b, t_b, slot_ids_t, cow_groups=cow_groups_cached)
                    assert out is not None
                    return out

                def _run_batched_triton() -> torch.Tensor:
                    out = None
                    for l in range(cfg_3a.num_ttt_layers):
                        base_o = torch.matmul(z_b, cow_be.w_down_0[l].T).float()
                        d_o = paged_primal_fp32_readout(
                            z=z_b,
                            delta_pool=stacked_deltas[l],
                            slot_ids=contig_slot_ids,
                            out_buf=delta_out_buf,
                            out_dtype=torch.float32,
                            force_pytorch=(device.type != "cuda"),
                        )
                        out = (base_o + d_o).to(dtype)
                    assert out is not None
                    return out

                # Verify mathematical equivalence across all 3 readout paths first!
                o_none = _run_cow_none().float()
                o_cached = _run_cow_cached().float()
                o_batched = _run_batched_triton().float()
                diff_cached = float((o_none - o_cached).abs().max().item())
                diff_batched = float((o_none - o_batched).abs().max().item())

                if device.type == "cuda":
                    lat_none = _time_cuda_trials(_run_cow_none, warmup=warmup_3a, iters_per_trial=iters_3a, n_trials=trials_3a)
                    lat_cached = _time_cuda_trials(_run_cow_cached, warmup=warmup_3a, iters_per_trial=iters_3a, n_trials=trials_3a)
                    lat_batched = _time_cuda_trials(_run_batched_triton, warmup=warmup_3a, iters_per_trial=iters_3a, n_trials=trials_3a)
                    # Also measure wall time (captures GPU->CPU .tolist() host sync stall directly!)
                    def _wall_trials(fn: Callable[[], Any]) -> Dict[str, Any]:
                        for _ in range(warmup_3a):
                            fn()
                        torch.cuda.synchronize(device)
                        vals: List[float] = []
                        for _ in range(trials_3a):
                            torch.cuda.synchronize(device)
                            tw0 = time.perf_counter()
                            for _ in range(iters_3a):
                                fn()
                            torch.cuda.synchronize(device)
                            vals.append((time.perf_counter() - tw0) * 1000.0 / float(iters_3a))
                        return _trial_stats(vals)

                    wall_none = _wall_trials(_run_cow_none)
                    wall_cached = _wall_trials(_run_cow_cached)
                    wall_batched = _wall_trials(_run_batched_triton)
                else:
                    wall_none = measure_latency_ms(_run_cow_none, warmup=1, iters=3)
                    wall_cached = measure_latency_ms(_run_cow_cached, warmup=1, iters=3)
                    wall_batched = measure_latency_ms(_run_batched_triton, warmup=1, iters=3)
                    lat_none, lat_cached, lat_batched = wall_none, wall_cached, wall_batched

                w_none = float(wall_none["median_ms"])
                w_cached = float(wall_cached["median_ms"])
                w_batched = float(wall_batched["median_ms"])

                rec = make_r6_record(
                    probe="p3_cow_eager_and_cg_serving",
                    record_key=rk,
                    gpu_tag=gpu_tag,
                    status=STATUS_COLLECTED,
                    payload={
                        "subprobe": "p3a_cow_6l_divergent_readout",
                        "batch_size": bsz,
                        "num_divergent_groups": bsz,
                        "num_ttt_layers": cfg_3a.num_ttt_layers,
                        "eager_cow_groups_none_wall_ms": wall_none,
                        "eager_cow_groups_none_gpu_ms": lat_none,
                        "eager_precached_cow_groups_wall_ms": wall_cached,
                        "eager_precached_cow_groups_gpu_ms": lat_cached,
                        "batched_triton_fp32_wall_ms": wall_batched,
                        "batched_triton_fp32_gpu_ms": lat_batched,
                        "speedup_precached_vs_none": round(w_none / max(1e-6, w_cached), 4),
                        "speedup_batched_vs_none": round(w_none / max(1e-6, w_batched), 4),
                        "speedup_batched_vs_precached": round(w_cached / max(1e-6, w_batched), 4),
                        "max_abs_diff_cached_vs_none": round(diff_cached, 6),
                        "max_abs_diff_batched_vs_none": round(diff_batched, 6),
                        "gpu_clock_snapshot": query_gpu_clock_snapshot(),
                    },
                )
                append_jsonl(rec_path, rec)
                print(
                    f"[P3a] 6L CoW-pLLM divergent B={bsz}: "
                    f"none={w_none:.3f}ms cached={w_cached:.3f}ms ({w_none/max(1e-6,w_cached):.2f}x) "
                    f"batched={w_batched:.3f}ms ({w_none/max(1e-6,w_batched):.2f}x)",
                    flush=True,
                )
            except Exception as exc:
                is_oom = is_oom_error(exc)
                append_jsonl(
                    rec_path,
                    make_r6_record(
                        probe="p3_cow_eager_and_cg_serving",
                        record_key=rk,
                        gpu_tag=gpu_tag,
                        status=STATUS_OOM if is_oom else STATUS_ERROR,
                        payload={"subprobe": "p3a_cow_6l_divergent_readout", "batch_size": bsz, "oom": is_oom},
                        error_code="CUDA_OOM" if is_oom else "P3A_FAILED",
                        error_detail=repr(exc)[:800],
                    ),
                )
            finally:
                del stacked_deltas, cow_be
                clear_cuda_memory()

    # --- Part P3(b): Full 36L Qwen3-4B Decode TPOT across B in {1,2,4,8,16} Eager vs CUDA Graph ---
    chunk_size = base_cfg.chunk_size
    phys_size = 128 if (device.type == "cuda" and not synthetic and chunk_size >= 1024) else chunk_size
    if synthetic:
        p3b_batches = (1, 2, 4)
        p3b_plens = (2 * chunk_size,)
    elif gpu_tag == "l4":
        p3b_batches = (1, 2, 4, 8)
        p3b_plens = (2048,)
    else:
        p3b_batches = (1, 2, 4, 8, 16)
        p3b_plens = (2048, 4096)

    p3b_variants = (
        ("dualpage_autopromo", "dualpage", True),
        ("dualpage_always_dual", "dualpage", False),
        ("cow_pllm_fp32", "cow_pllm_fp32", True),
    )

    for plen in p3b_plens:
        prefix_t = torch.tensor([100 + (j % 400) for j in range(plen)], device=device, dtype=torch.long)
        for bsz in p3b_batches:
            for label, backend_name, mat_prefix in p3b_variants:
                if _budget_exceeded(t_start, max_batch_seconds):
                    break
                rk = f"p3b_36l_L{plen}_B{bsz}_{label}"
                if (rk,) in completed:
                    continue
                clear_cuda_memory()
                eng: Optional[Qwen3DualPageEngine] = None
                try:
                    prefix_pages = (plen + phys_size - 1) // phys_size if not mat_prefix else 0
                    sub = chunk_size // phys_size
                    pool_pages = max(16, prefix_pages + bsz * (sub + 4) + 8)
                    cfg = clone_config(
                        base_cfg,
                        chunk_size=chunk_size,
                        physical_page_size=phys_size,
                        max_batch_size=bsz + 3,
                        anchor_pool_size=8,
                        page_pool_size=pool_pages,
                        max_pages_per_request=max(16, prefix_pages + sub + 8),
                        promotion_policy="always_dual",
                        split_t=recommended_split_t(bsz),
                    )
                    eng = Qwen3DualPageEngine(
                        model=model,
                        config=cfg,
                        conv_w_layers=conv_w,
                        proj_w_layers=proj_w,
                        backend=backend_name,
                        max_kv_len=plen + 128,
                        device=device,
                        dtype=dtype,
                        shared_prefix_only=True,
                        static_kv_max_seq_len=plen + 64,
                    )
                    eng.register_shared_prefix_cache(max_suffix_len=128)
                    eng.attach_shared_prefix(
                        ("p3b_pref", plen), prefix_t, owner_req_id=0, force_materialize_anchor=mat_prefix
                    )
                    req_ids = list(range(1, bsz + 1))
                    for rid in req_ids:
                        eng.fork_request(0, rid)

                    tok_b = torch.randint(10, 200, (bsz,), device=device, dtype=torch.long)
                    init_seq = eng.kv_cache.seq_lens.clone()
                    init_suf = eng.shared_kv_cache.suffix_lens.clone() if eng.shared_kv_cache is not None else None
                    init_cp = (
                        eng.ttt_backend.page_pool.chunk_pos.clone()
                        if backend_name == "dualpage"
                        else eng.ttt_backend.chunk_pos.clone()
                    )

                    def _reset_3b() -> None:
                        eng.kv_cache.seq_lens.copy_(init_seq)
                        if eng.shared_kv_cache is not None and init_suf is not None:
                            eng.shared_kv_cache.suffix_lens.copy_(init_suf)
                        if backend_name == "dualpage":
                            eng.ttt_backend.page_pool.chunk_pos.copy_(init_cp)
                        else:
                            eng.ttt_backend.chunk_pos.copy_(init_cp)

                    # Measure Eager TPOT (exact `serving_engine.py:949` path)
                    def _step_eager() -> None:
                        _reset_3b()
                        eng.decode_step(tok_b, req_ids, use_cuda_graph=False)

                    n_w = 2 if synthetic else 3
                    n_it = 3 if synthetic else 10
                    eager_lat = measure_latency_ms(_step_eager, warmup=n_w, iters=n_it)

                    # For cow_pllm_fp32, also measure Eager with pre-cached cow_groups (no .tolist() sync)
                    eager_precached_lat: Optional[Dict[str, Any]] = None
                    if backend_name == "cow_pllm_fp32":
                        slots_3b = [eng._get_slot(r) for r in req_ids]
                        cg_groups = eng.ttt_backend.build_static_cow_groups(slots_3b)
                        with CoWGroupsEagerPatch(eng.ttt_backend, cg_groups):
                            eager_precached_lat = measure_latency_ms(_step_eager, warmup=n_w, iters=n_it)

                    # Measure CUDA Graph TPOT
                    cg_lat: Optional[Dict[str, Any]] = None
                    cg_capture_ms: Optional[float] = None
                    cg_err: Optional[str] = None
                    if device.type == "cuda":
                        try:
                            _reset_3b()
                            t0_c = time.perf_counter()
                            eng.capture_decode_graph(req_ids, warmup_iters=3, capture_boundary_graph=False)
                            torch.cuda.synchronize(device)
                            cg_capture_ms = round((time.perf_counter() - t0_c) * 1000.0, 3)

                            init_shadow_pos_3b = dict(eng._pllm_shadow_pos)

                            def _step_cg() -> None:
                                _reset_3b()
                                eng._pllm_shadow_pos = dict(init_shadow_pos_3b)
                                eng.decode_step(tok_b, req_ids, use_cuda_graph=True)

                            cg_lat = measure_latency_ms(_step_cg, warmup=n_w, iters=n_it)
                        except Exception as exc_cg:
                            cg_err = repr(exc_cg)[:400]

                    eag_med = float(eager_lat["median_ms"])
                    cg_med = float(cg_lat["median_ms"]) if cg_lat is not None else None
                    slo1_ms = float(DEFAULT_SLO_TIERS["SLO1"][1])  # 50.0 ms
                    rec = make_r6_record(
                        probe="p3_cow_eager_and_cg_serving",
                        record_key=rk,
                        gpu_tag=gpu_tag,
                        status=STATUS_COLLECTED,
                        payload={
                            "subprobe": "p3b_36l_eager_vs_cg_tpot",
                            "prefix_len": plen,
                            "batch_size": bsz,
                            "variant": label,
                            "backend": backend_name,
                            "eager_tpot_ms": eager_lat,
                            "eager_precached_cow_tpot_ms": eager_precached_lat,
                            "cuda_graph_tpot_ms": cg_lat,
                            "cuda_graph_capture_ms": cg_capture_ms,
                            "cuda_graph_error": cg_err,
                            "eager_meets_slo1_50ms": bool(eag_med <= slo1_ms),
                            "eager_slo1_headroom_ms": round(slo1_ms - eag_med, 4),
                            "cg_meets_slo1_50ms": bool(cg_med <= slo1_ms) if cg_med is not None else None,
                            "cg_slo1_headroom_ms": round(slo1_ms - cg_med, 4) if cg_med is not None else None,
                            "cg_speedup_vs_eager": round(eag_med / max(1e-6, cg_med), 4) if cg_med is not None else None,
                            "peak_vram_gib": round(
                                float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3), 5
                            )
                            if device.type == "cuda"
                            else 0.0,
                            "gpu_clock_snapshot": query_gpu_clock_snapshot(),
                        },
                    )
                    append_jsonl(rec_path, rec)
                    cg_str = f"{cg_med:.2f}ms ({eag_med/max(1e-6,cg_med):.2f}x)" if cg_med is not None else f"N/A({cg_err})"
                    print(
                        f"[P3b] 36L L={plen} B={bsz} {label}: eager={eag_med:.2f}ms (SLO1={'PASS' if eag_med<=50 else 'FAIL'}) "
                        f"CG={cg_str}",
                        flush=True,
                    )
                except Exception as exc:
                    is_oom = is_oom_error(exc)
                    append_jsonl(
                        rec_path,
                        make_r6_record(
                            probe="p3_cow_eager_and_cg_serving",
                            record_key=rk,
                            gpu_tag=gpu_tag,
                            status=STATUS_OOM if is_oom else STATUS_ERROR,
                            payload={
                                "subprobe": "p3b_36l_eager_vs_cg_tpot",
                                "prefix_len": plen,
                                "batch_size": bsz,
                                "variant": label,
                                "oom": is_oom,
                            },
                            error_code="CUDA_OOM" if is_oom else "P3B_FAILED",
                            error_detail=repr(exc)[:800],
                        ),
                    )
                finally:
                    if eng is not None:
                        with contextlib.suppress(Exception):
                            eng.close()
                        del eng
                    clear_cuda_memory()

    loaded = _load_jsonl_records(rec_path)
    return {"probe": "p3_cow_eager_and_cg_serving", "num_records": len(loaded), "records": loaded}


# ---------------------------------------------------------------------------
# Probe P4: Online Rollback Fidelity Inside `ContinuousBatchingDriver`
# ---------------------------------------------------------------------------


def _build_p4_engine(
    *,
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: Sequence[torch.Tensor],
    proj_w: Sequence[Optional[torch.Tensor]],
    promotion_policy: str,
    fixed_merge_k: int,
    prefix_len: int,
    max_suffix_len: int,
    phys_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Qwen3DualPageEngine:
    chunk_size = base_cfg.chunk_size
    sub = chunk_size // phys_size
    need_pages = ((prefix_len + max_suffix_len) // phys_size) + 4 * sub + 16
    cfg = clone_config(
        base_cfg,
        chunk_size=chunk_size,
        physical_page_size=phys_size,
        max_batch_size=6,
        anchor_pool_size=8,
        page_pool_size=max(32, need_pages),
        max_pages_per_request=max(24, need_pages),
        promotion_policy=promotion_policy,
        fixed_merge_k=fixed_merge_k,
        split_t=recommended_split_t(1),
    )
    eng = Qwen3DualPageEngine(
        model=model,
        config=cfg,
        conv_w_layers=conv_w,
        proj_w_layers=proj_w,
        backend="dualpage",
        max_kv_len=prefix_len + max_suffix_len + 64,
        device=device,
        dtype=dtype,
        shared_prefix_only=True,
        static_kv_max_seq_len=prefix_len + 64,
    )
    eng.register_shared_prefix_cache(max_suffix_len=max_suffix_len)
    return eng


def _run_p4_true_full_rollback(
    eng: Qwen3DualPageEngine,
    *,
    prefix_key: Tuple[Any, ...],
    prefix_ids: List[int],
    suffix_ids: List[int],
    rollback_at_step: int,
    continuation_steps: int,
    promotion_policy: str,
    fixed_merge_k: int,
) -> Dict[str, Any]:
    """Execute the exact `ContinuousBatchingDriver` lifecycle WITH complete rollback state restoration.

    Saves & restores:
      - Pre-speculation `anchor_id` (pinned via `anchor_pool.acquire`)
      - Pre-speculation committed Dual pages (pinned via `page_pool.incref`) + `num_committed_pages`
      - Pre-speculation active staging partial tail (`z_pages`, `y_pages`, `chunk_pos`, `t_hist`)
      - KV cache `kv_cache.seq_lens[slot]` AND `shared_kv_cache.suffix_lens[slot]`
      - `next_token` AND `generated_tokens`
    """
    device = eng.device
    tb: DualPageStateManager = eng.ttt_backend
    sub = tb.page_pool.subpages_per_chunk
    ps = tb.page_pool.page_size
    c = eng.config.chunk_size

    # Prefill shared prefix (keep Dual so all Dual/Primal rollback paths are cleanly testable)
    p_res = eng.attach_shared_prefix(
        prefix_key,
        torch.tensor(prefix_ids, device=device, dtype=torch.long),
        owner_req_id=-1,
        force_materialize_anchor=False,
    )
    eng.fork_request(-1, 0)
    if suffix_ids:
        logits0 = eng.prefill(torch.tensor(suffix_ids, device=device, dtype=torch.long), req_id=0)
    else:
        logits0 = p_res["logits"]
    tok0 = int(torch.argmax(logits0[0]).item())

    # Capture complete pre-speculation checkpoint right at admission (`generated_tokens = 1`)
    meta = tb._get_meta(0)
    slot = meta.slot_id
    saved_anchor = int(meta.anchor_id)
    tb.anchor_pool.acquire(saved_anchor)
    saved_m = int(tb.page_pool.num_committed_pages[slot].item())
    saved_committed_pids = [int(pid) for pid in meta.assigned_pages[:saved_m]]
    for pid in saved_committed_pids:
        tb.page_pool.incref(pid)
    saved_chunk_pos = int(tb.page_pool.chunk_pos[slot].item())
    saved_t_hist = tb.page_pool.t_hist[:, slot].clone()

    # Save any partial staging subpages for intra-chunk tail (`saved_chunk_pos > 0`)
    saved_partial_subpages: List[Tuple[torch.Tensor, torch.Tensor]] = []
    if saved_chunk_pos > 0:
        n_partial_sp = (saved_chunk_pos + ps - 1) // ps
        for sp_i in range(n_partial_sp):
            pid = int(meta.assigned_pages[saved_m + sp_i])
            z_cp = tb.page_pool.z_pages[:, pid].clone()
            y_cp = tb.page_pool.y_pages[:, pid].clone()
            saved_partial_subpages.append((z_cp, y_cp))

    saved_kv_seq = int(eng.kv_cache.seq_lens[slot].item())
    saved_kv_suf = int(eng.shared_kv_cache.suffix_lens[slot].item()) if eng.shared_kv_cache is not None else 0
    saved_next_tok = tok0
    saved_gen_tokens = 1

    # Speculative decode until `generated_tokens >= rollback_at_step` (mirroring ContinuousBatchingDriver)
    next_tok = tok0
    gen_tokens = 1
    promoted_before_rb = False
    while gen_tokens < rollback_at_step:
        prev_m = tb.get_num_committed_pages(0)
        lg = eng.decode_step(torch.tensor([next_tok], device=device, dtype=torch.long), [0], use_cuda_graph=False)
        next_tok = int(torch.argmax(lg[0]).item())
        gen_tokens += 1
        cur_m = tb.get_num_committed_pages(0)
        if cur_m > prev_m and promotion_policy == "fixed_k":
            committed_toks = (cur_m // sub) * c
            if eng.config.should_promote_to_primal(committed_toks, batch_sharing_anchor=1):
                tb.promote_to_primal(0)
                promoted_before_rb = True

    pre_rb_anchor = int(tb.get_anchor_id(0))
    pre_rb_kv_seq = int(eng.kv_cache.seq_lens[slot].item())
    pre_rb_kv_suf = int(eng.shared_kv_cache.suffix_lens[slot].item()) if eng.shared_kv_cache is not None else 0
    pre_rb_m = int(tb.get_num_committed_pages(0))

    # --- TRUE FULL-STATE ROLLBACK ---
    # 1) Release current post-speculation anchor & all current assigned pages
    cur_anchor = int(meta.anchor_id)
    if cur_anchor != saved_anchor:
        tb.anchor_pool.release(cur_anchor)
        meta.anchor_id = saved_anchor
        tb.page_pool.anchor_ids[slot] = saved_anchor
        tb._sync_req_slab_id(meta)
    else:
        # Release our extra checkpoint pin since meta already holds one ref
        tb.anchor_pool.release(saved_anchor)
    meta.mode = "dual" if saved_m > 0 else ("primal" if saved_anchor != 0 else "dual")

    for pid in meta.assigned_pages:
        tb.page_pool.decref(pid)
    # Restore pinned committed pages (transfer checkpoint pin ownership to meta.assigned_pages)
    meta.assigned_pages = list(saved_committed_pids)
    # Allocate fresh staging pages for any saved partial intra-chunk tail
    for z_cp, y_cp in saved_partial_subpages:
        new_pid = tb.page_pool.alloc_page()
        tb.page_pool.z_pages[:, new_pid].copy_(z_cp)
        tb.page_pool.y_pages[:, new_pid].copy_(y_cp)
        meta.assigned_pages.append(new_pid)

    meta.last_known_committed = saved_m
    tb.page_pool.num_committed_pages[slot] = saved_m
    tb.page_pool.chunk_pos[slot] = saved_chunk_pos
    tb.page_pool.t_hist[:, slot].copy_(saved_t_hist)
    tb._sync_slot_page_table(meta)
    tb.ensure_staging_capacity([0], lookahead=max(2, sub))

    # 2) Restore KV cache lengths + next_token + generated_tokens
    eng.kv_cache.seq_lens[slot] = saved_kv_seq
    if eng.shared_kv_cache is not None:
        eng.shared_kv_cache.suffix_lens[slot] = saved_kv_suf
    next_tok = saved_next_tok
    gen_tokens = saved_gen_tokens

    post_rb_anchor = int(tb.get_anchor_id(0))
    post_rb_kv_seq = int(eng.kv_cache.seq_lens[slot].item())
    post_rb_kv_suf = int(eng.shared_kv_cache.suffix_lens[slot].item()) if eng.shared_kv_cache is not None else 0
    post_rb_m = int(tb.get_num_committed_pages(0))
    post_rb_weights_cpu = [
        tb.get_effective_weight_fp32(0, l).detach().cpu() for l in range(eng.config.num_ttt_layers)
    ]

    # 3) Continue decoding `continuation_steps` tokens from the restored checkpoint
    cont_logits_cpu: List[torch.Tensor] = []
    cont_tokens: List[int] = []
    for _ in range(continuation_steps):
        lg = eng.decode_step(torch.tensor([next_tok], device=device, dtype=torch.long), [0], use_cuda_graph=False)
        cont_logits_cpu.append(lg[0].detach().float().cpu())
        next_tok = int(torch.argmax(lg[0]).item())
        cont_tokens.append(next_tok)
        gen_tokens += 1

    return {
        "promoted_before_rb": promoted_before_rb,
        "expected_anchor_id": saved_anchor,
        "pre_rb_anchor_id": pre_rb_anchor,
        "post_rb_anchor_id": post_rb_anchor,
        "expected_kv_seq_len": saved_kv_seq,
        "pre_rb_kv_seq_len": pre_rb_kv_seq,
        "post_rb_kv_seq_len": post_rb_kv_seq,
        "expected_kv_suf_len": saved_kv_suf,
        "pre_rb_kv_suf_len": pre_rb_kv_suf,
        "post_rb_kv_suf_len": post_rb_kv_suf,
        "expected_num_committed_pages": saved_m,
        "pre_rb_num_committed_pages": pre_rb_m,
        "post_rb_num_committed_pages": post_rb_m,
        "post_rb_weights_cpu": post_rb_weights_cpu,
        "cont_logits_cpu": cont_logits_cpu,
        "cont_tokens": cont_tokens,
    }


def _run_p4_current_driver_rollback(
    eng: Qwen3DualPageEngine,
    *,
    prefix_key: Tuple[Any, ...],
    prefix_ids: List[int],
    suffix_ids: List[int],
    rollback_at_step: int,
    continuation_steps: int,
) -> Dict[str, Any]:
    """Run UNMODIFIED `ContinuousBatchingDriver` and capture exact post-rollback state & logits."""
    tb: DualPageStateManager = eng.ttt_backend
    spec = RequestSpec(
        req_id=0,
        prefix_key=prefix_key,
        prompt_ids=prefix_ids + suffix_ids,
        max_new_tokens=rollback_at_step + continuation_steps,
        arrival_step=0,
        rollback_at_step=rollback_at_step,
        rollback_steps=rollback_at_step - 1,
        expected_remaining_steps=rollback_at_step + continuation_steps,
    )

    state_box: Dict[str, Any] = {
        "rb_seen": False,
        "promoted_before_rb": False,
        "pre_rb_anchor_id": None,
        "post_rb_anchor_id": None,
        "pre_rb_kv_seq_len": None,
        "post_rb_kv_seq_len": None,
        "pre_rb_kv_suf_len": None,
        "post_rb_kv_suf_len": None,
        "pre_rb_num_committed_pages": None,
        "post_rb_num_committed_pages": None,
        "post_rb_weights_cpu": None,
        "cont_logits_cpu": [],
        "cont_tokens": [],
    }

    orig_decode = eng.decode_step
    orig_rb = tb.rollback_request

    def _obs_rb(req_id: int, to_page_count: int) -> None:
        slot = eng._get_slot(req_id)
        state_box["pre_rb_anchor_id"] = int(tb.get_anchor_id(req_id))
        state_box["pre_rb_kv_seq_len"] = int(eng.kv_cache.seq_lens[slot].item())
        state_box["pre_rb_kv_suf_len"] = (
            int(eng.shared_kv_cache.suffix_lens[slot].item()) if eng.shared_kv_cache is not None else 0
        )
        state_box["pre_rb_num_committed_pages"] = int(tb.get_num_committed_pages(req_id))
        orig_rb(req_id, to_page_count)
        state_box["post_rb_anchor_id"] = int(tb.get_anchor_id(req_id))
        state_box["post_rb_kv_seq_len"] = int(eng.kv_cache.seq_lens[slot].item())
        state_box["post_rb_kv_suf_len"] = (
            int(eng.shared_kv_cache.suffix_lens[slot].item()) if eng.shared_kv_cache is not None else 0
        )
        state_box["post_rb_num_committed_pages"] = int(tb.get_num_committed_pages(req_id))
        state_box["post_rb_weights_cpu"] = [
            tb.get_effective_weight_fp32(req_id, l).detach().cpu() for l in range(eng.config.num_ttt_layers)
        ]

    def _obs_decode(token_ids: torch.Tensor, req_ids: Sequence[int], **kwargs: Any) -> torch.Tensor:
        out = orig_decode(token_ids, req_ids, **kwargs)
        if state_box["rb_seen"] and 0 in req_ids and len(state_box["cont_logits_cpu"]) < continuation_steps:
            idx = list(req_ids).index(0)
            state_box["cont_logits_cpu"].append(out[idx].detach().float().cpu())
            state_box["cont_tokens"].append(int(torch.argmax(out[idx]).item()))
        return out

    def _on_event(tag: str, info: Dict[str, Any]) -> None:
        if tag == "dual_to_primal_promo" and not state_box["rb_seen"]:
            state_box["promoted_before_rb"] = True
        elif tag == "speculative_rollback":
            state_box["rb_seen"] = True

    eng.decode_step = _obs_decode  # type: ignore[method-assign]
    tb.rollback_request = _obs_rb  # type: ignore[method-assign]
    try:
        driver = ContinuousBatchingDriver(
            eng,
            max_concurrency=2,
            default_prefix_ids={prefix_key: prefix_ids},
            auto_promote_shared_prefix=False,
            async_promotion=False,
            arrival_mode="logical_step",
            step_event_callback=_on_event,
        )
        driver.run([spec])
    finally:
        eng.decode_step = orig_decode  # type: ignore[method-assign]
        tb.rollback_request = orig_rb  # type: ignore[method-assign]

    return state_box


def run_p4_online_rollback_fidelity(
    *,
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: Sequence[torch.Tensor],
    proj_w: Sequence[Optional[torch.Tensor]],
    device: torch.device,
    dtype: torch.dtype,
    gpu_tag: str,
    out_dir: Path,
    seed: int,
    synthetic: bool,
    resume: bool,
) -> Dict[str, Any]:
    """Probe P4: Online rollback fidelity inside `ContinuousBatchingDriver` (un-promoted & promoted)."""
    rec_path = out_dir / "p4_online_rollback_fidelity.jsonl"
    if not resume and rec_path.exists():
        rec_path.unlink()
    completed = load_completed_keys(rec_path, ("record_key",)) if resume else set()

    c = base_cfg.chunk_size
    phys_size = 128 if (device.type == "cuda" and not synthetic and c >= 1024) else c
    cont_steps = 6 if synthetic else 8
    rng = random.Random(int(seed) * 1009 + 404)

    prefix_len = c
    prefix_ids = [rng.randint(10, 200) for _ in range(prefix_len)]

    # Three crisp scenarios isolating every failure mode of `serving_engine.py:1073-1097`:
    #   1. unpromoted_chunk_aligned: suffix = 1*C (chunk_pos=0), rb_at=6 -> isolates KV + next_token bug
    #   2. unpromoted_cross_chunk: suffix = C + (C - 4), rb_at=8 -> commits speculative chunk on step 4,
    #      then rolls back -> tests Dual page rewind + chunk_pos/tail loss + KV + next_token
    #   3. promoted_after_spec_commit: suffix = C + (C - 4), fixed_merge_k=2, rb_at=8 -> commits spec
    #      chunk on step 4 AND promotes into Primal anchor (cur_m=0), so current rollback is silent NO-OP!
    scenarios = [
        {
            "name": "unpromoted_chunk_aligned",
            "policy": "always_dual",
            "fixed_merge_k": 2,
            "suffix_len": c,
            "rollback_at_step": 6,
        },
        {
            "name": "unpromoted_cross_chunk",
            "policy": "always_dual",
            "fixed_merge_k": 2,
            "suffix_len": c + (c - 4),
            "rollback_at_step": 8,
        },
        {
            "name": "promoted_after_spec_commit",
            "policy": "fixed_k",
            "fixed_merge_k": 2,
            "suffix_len": c + (c - 4),
            "rollback_at_step": 8,
        },
    ]

    for sc in scenarios:
        sname = sc["name"]
        suffix_ids = [rng.randint(10, 200) for _ in range(int(sc["suffix_len"]))]
        rb_at = int(sc["rollback_at_step"])
        max_suf = int(sc["suffix_len"]) + rb_at + cont_steps + 64
        pk = ("p4_rb", sname)

        # Skip only if BOTH modes for this scenario are already completed
        rk_cur = f"p4_{sname}_current_incomplete_rollback"
        rk_fix = f"p4_{sname}_true_full_state_rollback"
        if (rk_cur,) in completed and (rk_fix,) in completed:
            continue

        # 1) Ground-truth clean un-speculated reference (prefill -> decode `cont_steps` tokens)
        clear_cuda_memory()
        eng_ref = _build_p4_engine(
            model=model,
            base_cfg=base_cfg,
            conv_w=conv_w,
            proj_w=proj_w,
            promotion_policy="always_dual",
            fixed_merge_k=2,
            prefix_len=prefix_len,
            max_suffix_len=max_suf,
            phys_size=phys_size,
            device=device,
            dtype=dtype,
        )
        try:
            p_res = eng_ref.attach_shared_prefix(
                pk, torch.tensor(prefix_ids, device=device, dtype=torch.long), owner_req_id=-1, force_materialize_anchor=False
            )
            eng_ref.fork_request(-1, 0)
            lg0 = eng_ref.prefill(torch.tensor(suffix_ids, device=device, dtype=torch.long), req_id=0)
            ref_tok = int(torch.argmax(lg0[0]).item())
            ref_slot = eng_ref._get_slot(0)
            ref_anchor = int(eng_ref.ttt_backend.get_anchor_id(0))
            ref_kv_seq = int(eng_ref.kv_cache.seq_lens[ref_slot].item())
            ref_kv_suf = int(eng_ref.shared_kv_cache.suffix_lens[ref_slot].item()) if eng_ref.shared_kv_cache is not None else 0
            ref_m = int(eng_ref.ttt_backend.get_num_committed_pages(0))
            ref_weights_cpu = [
                eng_ref.ttt_backend.get_effective_weight_fp32(0, l).detach().cpu()
                for l in range(eng_ref.config.num_ttt_layers)
            ]
            ref_logits_cpu: List[torch.Tensor] = []
            ref_tokens: List[int] = []
            for _ in range(cont_steps):
                lg = eng_ref.decode_step(torch.tensor([ref_tok], device=device, dtype=torch.long), [0], use_cuda_graph=False)
                ref_logits_cpu.append(lg[0].detach().float().cpu())
                ref_tok = int(torch.argmax(lg[0]).item())
                ref_tokens.append(ref_tok)
        finally:
            eng_ref.close()
            del eng_ref
            clear_cuda_memory()

        def _score_and_log(mode_name: str, rk: str, obs: Dict[str, Any]) -> None:
            obs_w = obs.get("post_rb_weights_cpu") or []
            max_w_diff = 0.0
            for wr, wb in zip(ref_weights_cpu, obs_w):
                max_w_diff = max(max_w_diff, float((wr - wb).abs().max().item()))
            obs_logits = obs.get("cont_logits_cpu") or []
            obs_tokens = obs.get("cont_tokens") or []
            step_diffs = [
                float((lr - lb).abs().max().item()) for lr, lb in zip(ref_logits_cpu, obs_logits)
            ]
            max_l_diff = max(step_diffs) if step_diffs else float("nan")
            step0_diff = step_diffs[0] if step_diffs else float("nan")
            matches = [int(a == b) for a, b in zip(ref_tokens, obs_tokens)]
            top1_rate = float(sum(matches)) / float(max(1, len(ref_tokens)))
            first_div = next((i for i, m in enumerate(matches) if m == 0), -1)

            rec = make_r6_record(
                probe="p4_online_rollback_fidelity",
                record_key=rk,
                gpu_tag=gpu_tag,
                status=STATUS_COLLECTED,
                payload={
                    "scenario": sname,
                    "rollback_mode": mode_name,
                    "promotion_policy": sc["policy"],
                    "fixed_merge_k": int(sc["fixed_merge_k"]),
                    "chunk_size": c,
                    "physical_page_size": phys_size,
                    "prefix_len": prefix_len,
                    "suffix_len": int(sc["suffix_len"]),
                    "rollback_at_step": rb_at,
                    "continuation_steps": cont_steps,
                    "promoted_before_rollback": bool(obs.get("promoted_before_rb", False)),
                    "expected_anchor_id": ref_anchor,
                    "pre_rollback_anchor_id": obs.get("pre_rb_anchor_id"),
                    "post_rollback_anchor_id": obs.get("post_rb_anchor_id"),
                    "anchor_restored_exact": bool(obs.get("post_rb_anchor_id") == ref_anchor),
                    "expected_kv_seq_len": ref_kv_seq,
                    "pre_rollback_kv_seq_len": obs.get("pre_rb_kv_seq_len"),
                    "post_rollback_kv_seq_len": obs.get("post_rb_kv_seq_len"),
                    "kv_seq_len_restored_exact": bool(obs.get("post_rb_kv_seq_len") == ref_kv_seq),
                    "expected_kv_suf_len": ref_kv_suf,
                    "post_rollback_kv_suf_len": obs.get("post_rb_kv_suf_len"),
                    "expected_num_committed_pages": ref_m,
                    "pre_rollback_num_committed_pages": obs.get("pre_rb_num_committed_pages"),
                    "post_rollback_num_committed_pages": obs.get("post_rb_num_committed_pages"),
                    "effective_ttt_weight_max_diff": round(max_w_diff, 6),
                    "step0_logit_abs_diff": round(step0_diff, 6),
                    "max_logit_abs_diff": round(max_l_diff, 6),
                    "per_step_logit_abs_diffs": [round(x, 6) for x in step_diffs],
                    "top1_match_rate": round(top1_rate, 4),
                    "first_divergent_step": first_div,
                    "ref_tokens": ref_tokens,
                    "observed_tokens": obs_tokens,
                },
            )
            append_jsonl(rec_path, rec)
            print(
                f"[P4] {sname} | {mode_name}: promoted={obs.get('promoted_before_rb')} "
                f"kv={obs.get('post_rb_kv_seq_len')}/{ref_kv_seq} anchor={obs.get('post_rb_anchor_id')}/{ref_anchor} "
                f"w_diff={max_w_diff:.5f} max_logit_diff={max_l_diff:.4f} top1={top1_rate:.2%}",
                flush=True,
            )

        # 2) Current incomplete rollback inside unmodified `ContinuousBatchingDriver`
        if (rk_cur,) not in completed:
            clear_cuda_memory()
            eng_cur = _build_p4_engine(
                model=model,
                base_cfg=base_cfg,
                conv_w=conv_w,
                proj_w=proj_w,
                promotion_policy=str(sc["policy"]),
                fixed_merge_k=int(sc["fixed_merge_k"]),
                prefix_len=prefix_len,
                max_suffix_len=max_suf,
                phys_size=phys_size,
                device=device,
                dtype=dtype,
            )
            try:
                obs_cur = _run_p4_current_driver_rollback(
                    eng_cur,
                    prefix_key=pk,
                    prefix_ids=prefix_ids,
                    suffix_ids=suffix_ids,
                    rollback_at_step=rb_at,
                    continuation_steps=cont_steps,
                )
                _score_and_log("current_incomplete_rollback", rk_cur, obs_cur)
            finally:
                eng_cur.close()
                del eng_cur
                clear_cuda_memory()

        # 3) True full-state rollback counterfactual
        if (rk_fix,) not in completed:
            clear_cuda_memory()
            eng_fix = _build_p4_engine(
                model=model,
                base_cfg=base_cfg,
                conv_w=conv_w,
                proj_w=proj_w,
                promotion_policy=str(sc["policy"]),
                fixed_merge_k=int(sc["fixed_merge_k"]),
                prefix_len=prefix_len,
                max_suffix_len=max_suf,
                phys_size=phys_size,
                device=device,
                dtype=dtype,
            )
            try:
                obs_fix = _run_p4_true_full_rollback(
                    eng_fix,
                    prefix_key=pk,
                    prefix_ids=prefix_ids,
                    suffix_ids=suffix_ids,
                    rollback_at_step=rb_at,
                    continuation_steps=cont_steps,
                    promotion_policy=str(sc["policy"]),
                    fixed_merge_k=int(sc["fixed_merge_k"]),
                )
                _score_and_log("true_full_state_rollback", rk_fix, obs_fix)
            finally:
                eng_fix.close()
                del eng_fix
                clear_cuda_memory()

    loaded = _load_jsonl_records(rec_path)
    return {"probe": "p4_online_rollback_fidelity", "num_records": len(loaded), "records": loaded}


# ---------------------------------------------------------------------------
# Probe P5: Real Triton Kernel `n_spills` Inspection on R5 A4 Kernels
# ---------------------------------------------------------------------------


def run_p5_real_n_spills_a4(
    *,
    base_cfg: DualPageConfig,
    device: torch.device,
    gpu_tag: str,
    out_dir: Path,
    synthetic: bool,
    resume: bool,
) -> Dict[str, Any]:
    """Probe P5: Run exact R5 A4 kernels (`P_phys=128` + `1024`, 2-Graph T2) and inspect real `n_spills`."""
    rec_path = out_dir / "p5_real_n_spills_a4.jsonl"
    if not resume and rec_path.exists():
        rec_path.unlink()
    completed = load_completed_keys(rec_path, ("record_key",)) if resume else set()

    if device.type != "cuda":
        rk = "p5_cpu_no_triton_spills"
        if (rk,) not in completed:
            reset_kernel_telemetry()
            ktel = get_kernel_telemetry()
            spill_info = extract_real_kernel_spills(ktel)
            append_jsonl(
                rec_path,
                make_r6_record(
                    probe="p5_real_n_spills_a4",
                    record_key=rk,
                    gpu_tag=gpu_tag,
                    status=STATUS_SKIPPED,
                    payload={"reason": "Triton CUDA kernel compilation requires CUDA GPU", **spill_info},
                ),
            )
        loaded = _load_jsonl_records(rec_path)
        return {"probe": "p5_real_n_spills_a4", "num_records": len(loaded), "records": loaded}

    d_ff = base_cfg.d_ff
    d_model = base_cfg.d_model
    chunk_size = base_cfg.chunk_size
    if gpu_tag == "l4":
        configs = [(4, 4096, 128), (4, 4096, 1024), (8, 4096, 128)]
        warmup, iters, trials = 3, 8, 5
    else:
        configs = [(8, 8192, 128), (8, 8192, 1024), (16, 8192, 128)]
        warmup, iters, trials = 5, 10, 7

    # 1) Pure FlashDualTTT stages (S1 unshared G=B, S2 shared G=1) across P_phys=128 & P_phys=1024
    for lad_b, lad_l, p_phys in configs:
        for stage_tag, g_val in (("S1_triton_split_t", lad_b), ("S2_l2_shared_broadcast", 1)):
            rk = f"p5_{stage_tag}_B{lad_b}_L{lad_l}_P{p_phys}"
            if (rk,) in completed:
                continue
            clear_cuda_memory()
            reset_kernel_telemetry()
            try:
                t = _make_dual_tensors(
                    batch_size=lad_b,
                    context_len=lad_l,
                    num_groups=g_val,
                    chunk_size=chunk_size,
                    d_ff=d_ff,
                    d_model=d_model,
                    page_size=p_phys,
                )

                def _call_fdt() -> Any:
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
                        force_pytorch=False,
                    )

                lat = _time_cuda_trials(_call_fdt, warmup=warmup, iters_per_trial=iters, n_trials=trials)
                ktel = get_kernel_telemetry()
                spill_info = extract_real_kernel_spills(ktel)
                rec = make_r6_record(
                    probe="p5_real_n_spills_a4",
                    record_key=rk,
                    gpu_tag=gpu_tag,
                    status=STATUS_COLLECTED,
                    payload={
                        "stage": stage_tag,
                        "batch_size": lad_b,
                        "context_len": lad_l,
                        "num_groups": g_val,
                        "page_size": p_phys,
                        "subpages_per_chunk": chunk_size // p_phys,
                        "median_ms": lat["median_ms"],
                        "mean_ms": lat["mean_ms"],
                        "cv_pct": _extract_cv_pct(lat),
                        **spill_info,
                        "telemetry_warning": (
                            "ZERO_KERNELS_RECORDED" if spill_info["num_kernels_recorded"] == 0 else None
                        ),
                        "gpu_clock_snapshot": query_gpu_clock_snapshot(),
                    },
                )
                append_jsonl(rec_path, rec)
                print(
                    f"[P5] {stage_tag} B={lad_b} L={lad_l} P={p_phys}: med={lat['median_ms']:.4f}ms "
                    f"buggy_top={spill_info['buggy_top_level_n_spills']} real_total_spills={spill_info['real_total_n_spills']} "
                    f"max_regs={spill_info['real_max_n_regs']} n_kernels={spill_info['num_kernels_recorded']}",
                    flush=True,
                )
                del t
            except Exception as exc:
                append_jsonl(
                    rec_path,
                    make_r6_record(
                        probe="p5_real_n_spills_a4",
                        record_key=rk,
                        gpu_tag=gpu_tag,
                        status=STATUS_ERROR,
                        payload={"stage": stage_tag, "batch_size": lad_b, "context_len": lad_l, "page_size": p_phys},
                        error_code="P5_STAGE_ERROR",
                        error_detail=repr(exc)[:800],
                    ),
                )
            finally:
                clear_cuda_memory()

    # 2) Exact R5 A4 Stage S3 (P_phys=128, 2-Graph Track T2 G_fast + G_T2 Gram Clip + 1-Graph T1)
    lad_b_s3, lad_l_s3, p_phys_s3 = (4, 4096, 128) if gpu_tag == "l4" else (8, 8192, 128)
    rk_s3 = f"p5_S3_2graph_t2_B{lad_b_s3}_L{lad_l_s3}_P{p_phys_s3}"
    if (rk_s3,) not in completed:
        clear_cuda_memory()
        reset_kernel_telemetry()
        try:
            mgr_t2, z_b, t_b, slot_ids = _build_single_layer_manager(
                batch_size=lad_b_s3,
                context_len=lad_l_s3,
                chunk_size=chunk_size,
                physical_page_size=p_phys_s3,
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

            def _restore_t2(at_bnd: bool) -> None:
                mgr_t2.page_pool.chunk_pos.copy_(snap_cp)
                mgr_t2.page_pool.num_committed_pages.copy_(snap_nc)
                mgr_t2.page_pool.eta_pages.copy_(snap_eta)
                mgr_t2.page_pool.t_hist.copy_(snap_th)
                if at_bnd:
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
                mgr_t2.finish_decode_step(slot_ids, in_cuda_graph=True, boundary_commit_in_graph=boundary)
                return out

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

            _restore_t2(False)
            g_fast = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_fast):
                _step_t2(False)
            _restore_t2(True)
            g_t2 = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_t2):
                _step_t2(True)
            _restore_t2(False)
            torch.cuda.synchronize(device)

            def _time_g(g_obj: torch.cuda.CUDAGraph, is_bnd: bool) -> Dict[str, Any]:
                _restore_t2(is_bnd)
                for _ in range(warmup):
                    g_obj.replay()
                torch.cuda.synchronize(device)
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                meds: List[float] = []
                for _ in range(trials):
                    _restore_t2(is_bnd)
                    torch.cuda.synchronize(device)
                    ev0.record()
                    for _ in range(iters):
                        g_obj.replay()
                    ev1.record()
                    torch.cuda.synchronize(device)
                    meds.append(float(ev0.elapsed_time(ev1)) / float(iters))
                return _trial_stats(meds)

            lat_fast = _time_g(g_fast, False)
            lat_t2 = _time_g(g_t2, True)
            amort_ms = compute_a4_amortized_t2_ms(float(lat_fast["median_ms"]), float(lat_t2["median_ms"]), chunk_size)
            ktel = get_kernel_telemetry()
            spill_info = extract_real_kernel_spills(ktel)

            rec = make_r6_record(
                probe="p5_real_n_spills_a4",
                record_key=rk_s3,
                gpu_tag=gpu_tag,
                status=STATUS_COLLECTED,
                payload={
                    "stage": "S3_subpage128_2graph_t2",
                    "batch_size": lad_b_s3,
                    "context_len": lad_l_s3,
                    "page_size": p_phys_s3,
                    "subpages_per_chunk": chunk_size // p_phys_s3,
                    "g_fast_ms": lat_fast,
                    "g_t2_gram_clip_ms": lat_t2,
                    "amortized_t2_median_ms": round(amort_ms, 5),
                    **spill_info,
                    "telemetry_warning": (
                        "ZERO_KERNELS_RECORDED" if spill_info["num_kernels_recorded"] == 0 else None
                    ),
                    "gpu_clock_snapshot": query_gpu_clock_snapshot(),
                },
            )
            append_jsonl(rec_path, rec)
            print(
                f"[P5] S3 2-Graph T2 B={lad_b_s3} L={lad_l_s3} P={p_phys_s3}: "
                f"g_fast={lat_fast['median_ms']:.4f}ms g_t2={lat_t2['median_ms']:.4f}ms "
                f"real_total_spills={spill_info['real_total_n_spills']} max_regs={spill_info['real_max_n_regs']}",
                flush=True,
            )
            del g_fast, g_t2, mgr_t2, z_b, t_b, slot_ids
        except Exception as exc:
            append_jsonl(
                rec_path,
                make_r6_record(
                    probe="p5_real_n_spills_a4",
                    record_key=rk_s3,
                    gpu_tag=gpu_tag,
                    status=STATUS_ERROR,
                    payload={"stage": "S3_subpage128_2graph_t2", "batch_size": lad_b_s3, "context_len": lad_l_s3},
                    error_code="P5_S3_ERROR",
                    error_detail=repr(exc)[:800],
                ),
            )
        finally:
            clear_cuda_memory()

    # 3) Also check `paged_primal_fp32_readout` kernel register spills
    rk_primal = f"p5_paged_primal_fp32_B{lad_b_s3}"
    if (rk_primal,) not in completed:
        clear_cuda_memory()
        reset_kernel_telemetry()
        try:
            z_p = torch.randn((lad_b_s3, d_ff), device=device, dtype=torch.bfloat16) * 0.02
            d_pool = torch.randn((lad_b_s3, d_model, d_ff), device=device, dtype=torch.float32) * 1e-4
            s_ids = torch.arange(lad_b_s3, device=device, dtype=torch.int32)
            o_buf = torch.empty((lad_b_s3, d_model), device=device, dtype=torch.float32)
            lat_p = _time_cuda_trials(
                lambda: paged_primal_fp32_readout(z_p, d_pool, s_ids, out_buf=o_buf, out_dtype=torch.float32),
                warmup=warmup,
                iters_per_trial=iters,
                n_trials=trials,
            )
            ktel = get_kernel_telemetry()
            spill_info = extract_real_kernel_spills(ktel)
            append_jsonl(
                rec_path,
                make_r6_record(
                    probe="p5_real_n_spills_a4",
                    record_key=rk_primal,
                    gpu_tag=gpu_tag,
                    status=STATUS_COLLECTED,
                    payload={
                        "stage": "paged_primal_fp32_readout",
                        "batch_size": lad_b_s3,
                        "median_ms": lat_p["median_ms"],
                        **spill_info,
                    },
                ),
            )
            del z_p, d_pool, s_ids, o_buf
        except Exception as exc:
            append_jsonl(
                rec_path,
                make_r6_record(
                    probe="p5_real_n_spills_a4",
                    record_key=rk_primal,
                    gpu_tag=gpu_tag,
                    status=STATUS_ERROR,
                    payload={"stage": "paged_primal_fp32_readout", "batch_size": lad_b_s3},
                    error_code="P5_PRIMAL_ERROR",
                    error_detail=repr(exc)[:800],
                ),
            )
        finally:
            clear_cuda_memory()

    loaded = _load_jsonl_records(rec_path)
    return {"probe": "p5_real_n_spills_a4", "num_records": len(loaded), "records": loaded}


# ---------------------------------------------------------------------------
# Probe P6: Guard 3 Fail-Open vs Fixed + Full Controller Overhead Audit
# ---------------------------------------------------------------------------


def run_p6_guard3_and_timer_overhead(
    *,
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: Sequence[torch.Tensor],
    proj_w: Sequence[Optional[torch.Tensor]],
    device: torch.device,
    dtype: torch.dtype,
    gpu_tag: str,
    out_dir: Path,
    seed: int,
    synthetic: bool,
    resume: bool,
    max_batch_seconds: float = 0.0,
    start_monotonic: Optional[float] = None,
) -> Dict[str, Any]:
    """Probe P6: `w5_guard_stress` comparing `current_fail_open_guard3` vs `fixed_guard3`
    vs `dualpage_autopromo`, PLUS decoupled full controller decision overhead audit.
    """
    rec_path = out_dir / "p6_guard3_and_timer_overhead.jsonl"
    if not resume and rec_path.exists():
        rec_path.unlink()
    completed = load_completed_keys(rec_path, ("record_key",)) if resume else set()
    t_start = time.monotonic() if start_monotonic is None else float(start_monotonic)

    hw_params = get_calibrated_hw_params(gpu_tag)
    mode_w5 = "smoke" if (synthetic or gpu_tag == "l4") else "full"
    chunk_size = base_cfg.chunk_size
    specs, default_prefixes, w5_meta = build_w5_guard_stress_specs(
        mode=mode_w5, gpu_tag=gpu_tag, seed=seed, chunk_size=chunk_size, synthetic=synthetic
    )
    max_conc = int(w5_meta["max_conc"])
    n_prefixes = len(default_prefixes)
    prefix_len = int(w5_meta["prefix_len"])
    max_suf = int(w5_meta["max_suffix_len"])
    max_batch_slots = max_conc + n_prefixes + 2
    pool_pages = compute_w5_pool_pages(
        specs, prefix_len=prefix_len, chunk_size=chunk_size, max_conc=max_conc
    )
    max_pages_req = max(12, (prefix_len + max_suf) // chunk_size + 6)
    vram_fallback = 0.85 if synthetic else 0.0

    # Matrix:
    #   - dp_ca_full (current_fail_open_guard3 vs fixed_guard3)
    #   - dp_ca_wo_crossover (current_fail_open_guard3 vs fixed_guard3) -> exposes fail-open on A100!
    #   - dp_ca_wo_cross_wo_vram (Guard 1=OFF, Guard 2=OFF, Guard 3=ON) -> isolates Guard 3 fail-open even on L4 >=80% VRAM!
    #   - dp_ca_wo_vram (current_fail_open_guard3 vs fixed_guard3)
    #   - dualpage_autopromo (baseline reference)
    run_plan: List[Tuple[str, Optional[str], bool, bool]] = [
        # (base_policy_name, guard3_mode, do_overhead_audit, disable_vram_guard_override)
        ("dp_ca_full", "current_fail_open_guard3", True, False),
        ("dp_ca_full", "fixed_guard3", True, False),
        ("dp_ca_wo_crossover", "current_fail_open_guard3", False, False),
        ("dp_ca_wo_crossover", "fixed_guard3", False, False),
        ("dp_ca_wo_crossover", "current_fail_open_guard3", False, True),
        ("dp_ca_wo_crossover", "fixed_guard3", False, True),
        ("dp_ca_wo_vram", "current_fail_open_guard3", False, False),
        ("dp_ca_wo_vram", "fixed_guard3", False, False),
        ("dualpage_autopromo", None, False, False),
    ]

    for pol, g3_mode, do_overhead_audit, disable_vram_ov in run_plan:
        if _budget_exceeded(t_start, max_batch_seconds):
            break
        pol_label = "dp_ca_wo_cross_wo_vram" if disable_vram_ov else pol
        mode_tag = g3_mode or "baseline_ref"
        rk_clean = f"p6_w5_{pol_label}_{mode_tag}_clean"
        if (rk_clean,) not in completed:
            clear_cuda_memory()
            eng: Optional[Qwen3DualPageEngine] = None
            driver: Optional[ContinuousBatchingDriver] = None
            step_ctr: Optional[_DecodeStepCounter] = None
            g3_patch: Optional[Guard3ModePatch] = None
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
                if disable_vram_ov:
                    eng.config.enable_vram_guard = False
                if device.type == "cuda":
                    _warmup_engine_for_serving(
                        eng,
                        prefix_len=prefix_len,
                        chunk_size=chunk_size,
                        max_conc=max_conc,
                        max_suffix_len=max_suf + 32,
                        device=device,
                    )
                pspec = A2_POLICY_SPECS[pol]
                driver = ContinuousBatchingDriver(
                    eng,
                    max_concurrency=max_conc,
                    ttft_slo_ms=DEFAULT_SLO_TIERS["SLO1"][0],
                    tpot_slo_ms=DEFAULT_SLO_TIERS["SLO1"][1],
                    vram_util_frac=vram_fallback,
                    use_live_vram_util=bool(pspec["use_live_vram_util"]),
                    use_calibrated_amortization=bool(pspec["use_calibrated_amortization"]),
                    default_prefix_ids=default_prefixes,
                    auto_promote_shared_prefix=bool(pspec["auto_promote_shared_prefix"]),
                    auto_promote_min_prefix_len=16,
                    auto_promote_min_fanout=2,
                    async_promotion=False,
                    arrival_mode="logical_step",
                    slo_tiers=DEFAULT_SLO_TIERS,
                )
                with _DecodeStepCounter(eng) as step_ctr:
                    if g3_mode is not None:
                        with Guard3ModePatch(eng.config, g3_mode) as g3_patch:
                            res = driver.run(specs)
                            g3_stats = dict(g3_patch.stats)
                    else:
                        res = driver.run(specs)
                        g3_stats = {"guard3_mode": "not_applicable"}
                p6a_dec_steps = int(step_ctr.steps)
                assert p6a_dec_steps > 1, f"Expected decode_steps_executed > 1, got {p6a_dec_steps}"

                tok_s = float(res["throughput_tok_per_s"])
                peak_gib = float(res["peak_vram_gib"])
                rec = make_r6_record(
                    probe="p6_guard3_and_timer_overhead",
                    record_key=rk_clean,
                    gpu_tag=gpu_tag,
                    status=STATUS_COLLECTED,
                    payload={
                        "subprobe": "p6a_guard3_ab",
                        "measurement_mode": "clean_timing",
                        "workload": "w5_guard_stress",
                        "policy": pol_label,
                        "guard3_mode": mode_tag,
                        "seed": seed,
                        "num_requests": int(res["num_requests"]),
                        "completed_requests": int(res["completed_requests"]),
                        "total_wall_ms": round(float(res["total_wall_ms"]), 3),
                        "throughput_tok_per_s": round(tok_s, 3),
                        "tokens_per_gb_s": round(compute_tokens_per_gb_s(tok_s, peak_gib), 4),
                        "peak_vram_gib": round(peak_gib, 5),
                        "tpot_p50_ms": round(float(res["tpot_p50_ms"]), 3),
                        "tpot_p95_ms": round(float(res["tpot_p95_ms"]), 3),
                        "promotions": int(res.get("promotions", 0)),
                        "auto_promoted_prefixes": int(res.get("auto_promoted_prefixes", 0)),
                        "promote_ms": round(float(res.get("timings", {}).get("promote_ms", 0.0)), 3),
                        "crossover_guard_blocks": int(res.get("crossover_guard_blocks", 0)),
                        "vram_guard_blocks": int(res.get("vram_guard_blocks", 0)),
                        "amort_guard_blocks": int(res.get("amort_guard_blocks", 0)),
                        "narrow_controller_us_total": float(res.get("controller_decision_us_total", 0.0)),
                        "narrow_controller_us_per_step": float(res.get("controller_decision_us_per_step", 0.0)),
                        "controller_decision_calls": int(res.get("controller_decision_calls", 0)),
                        "decode_steps_executed": p6a_dec_steps,
                        "max_live_vram_util_frac": float(res.get("max_live_vram_util_frac", 0.0)),
                        "guard3_stats": g3_stats,
                        "gpu_clock_snapshot": query_gpu_clock_snapshot(),
                    },
                )
                append_jsonl(rec_path, rec)
                print(
                    f"[P6a] {pol_label} ({mode_tag}): steps={p6a_dec_steps} promos={res.get('promotions',0)} "
                    f"G1/G2/G3={res.get('crossover_guard_blocks',0)}/{res.get('vram_guard_blocks',0)}/{res.get('amort_guard_blocks',0)} "
                    f"zero_save_blk={g3_stats.get('zero_saving_blocked_by_guard3',0)} "
                    f"zero_save_open={g3_stats.get('zero_saving_fail_open_allowed',0)} "
                    f"vram={peak_gib:.3f}GiB tok/s={tok_s:.2f}",
                    flush=True,
                )
            except Exception as exc:
                is_oom = is_oom_error(exc)
                append_jsonl(
                    rec_path,
                    make_r6_record(
                        probe="p6_guard3_and_timer_overhead",
                        record_key=rk_clean,
                        gpu_tag=gpu_tag,
                        status=STATUS_OOM if is_oom else STATUS_ERROR,
                        payload={"subprobe": "p6a_guard3_ab", "policy": pol_label, "guard3_mode": mode_tag, "oom": is_oom},
                        error_code="CUDA_OOM" if is_oom else "P6A_ERROR",
                        error_detail=repr(exc)[:800],
                    ),
                )
            finally:
                if eng is not None:
                    with contextlib.suppress(Exception):
                        eng.close()
                step_ctr = None
                g3_patch = None
                driver = None
                eng = None
                clear_cuda_memory()

        # Decoupled full controller overhead profiling pass (strictly separated from clean_timing!)
        if do_overhead_audit and g3_mode is not None and not _budget_exceeded(t_start, max_batch_seconds):
            rk_ov = f"p6_w5_{pol_label}_{mode_tag}_controller_overhead"
            if (rk_ov,) not in completed:
                clear_cuda_memory()
                eng = None
                driver = None
                tb = None
                ov_prof = None
                g3_patch = None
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
                    pspec = A2_POLICY_SPECS[pol]
                    driver = ContinuousBatchingDriver(
                        eng,
                        max_concurrency=max_conc,
                        ttft_slo_ms=DEFAULT_SLO_TIERS["SLO1"][0],
                        tpot_slo_ms=DEFAULT_SLO_TIERS["SLO1"][1],
                        vram_util_frac=vram_fallback,
                        use_live_vram_util=bool(pspec["use_live_vram_util"]),
                        use_calibrated_amortization=bool(pspec["use_calibrated_amortization"]),
                        default_prefix_ids=default_prefixes,
                        auto_promote_shared_prefix=bool(pspec["auto_promote_shared_prefix"]),
                        auto_promote_min_prefix_len=16,
                        auto_promote_min_fanout=2,
                        async_promotion=False,
                        arrival_mode="logical_step",
                        slo_tiers=DEFAULT_SLO_TIERS,
                    )
                    with Guard3ModePatch(eng.config, g3_mode) as g3_patch, ControllerOverheadProfiler(driver) as ov_prof:
                        res_ov = driver.run(specs)
                        ov = dict(ov_prof.stats)

                    # Microbenchmark exact in-loop `.item()` + `anchor_counts` dict construction
                    tb = eng.ttt_backend
                    sync_item_ns_samples: List[int] = []
                    for _ in range(20):
                        t0 = time.perf_counter_ns()
                        _ = int(tb.page_pool.num_committed_pages[0].item())
                        sync_item_ns_samples.append(time.perf_counter_ns() - t0)
                    item_sync_med_ns = float(statistics.median(sync_item_ns_samples))

                    fake_reqs = {i: i % max(1, n_prefixes) for i in range(max_conc)}
                    ac_ns_samples: List[int] = []
                    for _ in range(50):
                        t0 = time.perf_counter_ns()
                        ac: Dict[int, int] = {}
                        for aid in fake_reqs.values():
                            ac[aid] = ac.get(aid, 0) + 1
                        ac_ns_samples.append(time.perf_counter_ns() - t0)
                    anchor_counts_med_ns = float(statistics.median(ac_ns_samples))

                    dec_steps = int(ov["decode_steps_executed"])
                    assert dec_steps > 1, f"Expected decode_steps_executed > 1, got {dec_steps}"
                    narrow_us_total = float(res_ov.get("controller_decision_us_total", 0.0))
                    narrow_us_step = float(res_ov.get("controller_decision_us_per_step", 0.0))
                    if narrow_us_total > 0.0:
                        recomputed_narrow_step = narrow_us_total / float(dec_steps)
                        assert abs(recomputed_narrow_step - narrow_us_step) < 0.05, (
                            f"decode_steps_executed cross-check failed: "
                            f"narrow_us_total/dec_steps={recomputed_narrow_step:.4f} != "
                            f"driver narrow_us_step={narrow_us_step:.4f} (dec_steps={dec_steps})"
                        )

                    # 1) Directly measured in-run controller components (100% timed inside driver.run)
                    vram_us_total = ov["vram_poll_ns"] / 1000.0
                    get_comm_us_total = ov["get_committed_pages_ns"] / 1000.0
                    est_saved_us_total = ov["estimate_saved_ms_ns"] / 1000.0
                    should_prom_us_total = ov["should_promote_ns"] / 1000.0
                    measured_inrun_us_total = (
                        vram_us_total
                        + get_comm_us_total
                        + est_saved_us_total
                        + should_prom_us_total
                    )
                    measured_inrun_us_step = measured_inrun_us_total / float(dec_steps)
                    measured_ratio = (
                        measured_inrun_us_step / max(1e-6, narrow_us_step) if narrow_us_step > 0.0 else None
                    )

                    # 2) Separate microbench-estimated in-loop extras (`:992` `.item()` + `:986` `anchor_counts`)
                    inloop_item_us_total = (ov["should_promote_calls"] * item_sync_med_ns) / 1000.0
                    anchor_counts_us_total = (
                        max(1, ov["should_promote_calls"] // max(1, max_conc)) * anchor_counts_med_ns
                    ) / 1000.0
                    est_inloop_extras_us_total = inloop_item_us_total + anchor_counts_us_total
                    full_with_est_us_total = measured_inrun_us_total + est_inloop_extras_us_total
                    full_with_est_us_step = full_with_est_us_total / float(dec_steps)
                    full_with_est_ratio = (
                        full_with_est_us_step / max(1e-6, narrow_us_step) if narrow_us_step > 0.0 else None
                    )

                    rec = make_r6_record(
                        probe="p6_guard3_and_timer_overhead",
                        record_key=rk_ov,
                        gpu_tag=gpu_tag,
                        status=STATUS_COLLECTED,
                        payload={
                            "subprobe": "p6b_full_controller_overhead",
                            "measurement_mode": "overhead_audit",
                            "workload": "w5_guard_stress",
                            "policy": pol_label,
                            "guard3_mode": mode_tag,
                            "decode_steps_executed": dec_steps,
                            "narrow_timer_us_total": round(narrow_us_total, 4),
                            "narrow_timer_us_per_step": round(narrow_us_step, 4),
                            "narrow_timer_crosscheck_us_per_step": round(narrow_us_total / float(dec_steps), 4),
                            "vram_poll_calls": ov["vram_poll_calls"],
                            "vram_poll_us_total": round(vram_us_total, 4),
                            "vram_poll_us_per_step": round(vram_us_total / dec_steps, 4),
                            "get_committed_pages_sync_calls": ov["get_committed_pages_calls"],
                            "get_committed_pages_sync_us_total": round(get_comm_us_total, 4),
                            "get_committed_pages_sync_us_per_step": round(get_comm_us_total / dec_steps, 4),
                            "estimate_saved_ms_calls": ov["estimate_saved_ms_calls"],
                            "estimate_saved_ms_us_total": round(est_saved_us_total, 4),
                            "estimate_saved_ms_us_per_step": round(est_saved_us_total / dec_steps, 4),
                            "should_promote_calls": ov["should_promote_calls"],
                            "should_promote_us_total": round(should_prom_us_total, 4),
                            "should_promote_us_per_step": round(should_prom_us_total / dec_steps, 4),
                            "measured_inrun_controller_overhead_us_total": round(measured_inrun_us_total, 4),
                            "measured_inrun_controller_overhead_us_per_step": round(measured_inrun_us_step, 4),
                            "measured_inrun_vs_narrow_ratio": round(measured_ratio, 3) if measured_ratio is not None else None,
                            "measured_inrun_pct_of_tpot_p50": round(
                                (measured_inrun_us_step / 1000.0) / max(1e-6, float(res_ov["tpot_p50_ms"])) * 100.0, 4
                            ),
                            "inloop_item_sync_est_us_total": round(inloop_item_us_total, 4),
                            "anchor_counts_build_est_us_total": round(anchor_counts_us_total, 4),
                            "est_inloop_extras_us_total": round(est_inloop_extras_us_total, 4),
                            "full_with_est_inloop_us_total": round(full_with_est_us_total, 4),
                            "full_with_est_inloop_us_per_step": round(full_with_est_us_step, 4),
                            "full_with_est_inloop_vs_narrow_ratio": (
                                round(full_with_est_ratio, 3) if full_with_est_ratio is not None else None
                            ),
                            "full_with_est_inloop_pct_of_tpot_p50": round(
                                (full_with_est_us_step / 1000.0) / max(1e-6, float(res_ov["tpot_p50_ms"])) * 100.0, 4
                            ),
                        },
                    )
                    append_jsonl(rec_path, rec)
                    print(
                        f"[P6b] {pol_label} ({mode_tag}) steps={dec_steps}: narrow={narrow_us_step:.2f} us/step "
                        f"vs MEASURED_INRUN={measured_inrun_us_step:.2f} us/step ({measured_ratio if measured_ratio is not None else 0:.1f}x) "
                        f"| FULL+EST={full_with_est_us_step:.2f} us/step ({full_with_est_ratio if full_with_est_ratio is not None else 0:.1f}x) "
                        f"[vram={vram_us_total/dec_steps:.2f}, sync={get_comm_us_total/dec_steps:.2f}, "
                        f"est={est_saved_us_total/dec_steps:.2f} us/step]",
                        flush=True,
                    )
                except Exception as exc:
                    append_jsonl(
                        rec_path,
                        make_r6_record(
                            probe="p6_guard3_and_timer_overhead",
                            record_key=rk_ov,
                            gpu_tag=gpu_tag,
                            status=STATUS_ERROR,
                            payload={"subprobe": "p6b_full_controller_overhead", "policy": pol_label, "guard3_mode": mode_tag},
                            error_code="P6B_ERROR",
                            error_detail=repr(exc)[:800],
                        ),
                    )
                finally:
                    if eng is not None:
                        with contextlib.suppress(Exception):
                            eng.close()
                    tb = None
                    ov_prof = None
                    g3_patch = None
                    driver = None
                    eng = None
                    clear_cuda_memory()

    loaded = _load_jsonl_records(rec_path)
    return {"probe": "p6_guard3_and_timer_overhead", "num_records": len(loaded), "records": loaded}


# ---------------------------------------------------------------------------
# Main CLI Entry Point
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="DualPage Round 6 Empirical Reproduction & Diagnostic Probe Suite (P1-P6)"
    )
    p.add_argument(
        "--probes",
        type=str,
        default="p1,p2,p3,p4,p5,p6",
        help="Comma-separated probes to run: p1..p6, canonical names, or 'all'.",
    )
    p.add_argument(
        "--gpu-tag",
        choices=("l4", "a100", "g4"),
        default=None,
        help="Target GPU profile tag (auto-detected if omitted).",
    )
    p.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output directory for L1 JSONL records and summaries.",
    )
    p.add_argument(
        "--model",
        type=str,
        default="zhongweixie/inplace-ttt-qwen3-4b-64k-ttt",
        help="HuggingFace model ID or local path for Qwen3-4B TTT.",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--p1-workloads",
        type=str,
        default=None,
        help="Optional comma-separated filter of P1 workload names (e.g. r3_m3_w5,r4_sharegpt_qps1).",
    )
    p.add_argument(
        "--p2-regimes",
        type=str,
        default=None,
        help="Optional comma-separated filter of P2 regimes (zero_private,divergent_1c,divergent_2c).",
    )
    p.add_argument(
        "--max-batch-seconds",
        type=float,
        default=0.0,
        help="Soft wall-clock budget in seconds (0 = unlimited; e.g. 420 for <540s Colab batches).",
    )
    p.add_argument(
        "--resume",
        dest="resume",
        action="store_true",
        default=True,
        help="Resume from existing JSONL records (default: True).",
    )
    p.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        help="Overwrite existing JSONL files instead of resuming.",
    )
    p.add_argument(
        "--synthetic",
        action="store_true",
        help="Explicit opt-in tiny synthetic Qwen3 model for offline CPU dry-run verification ONLY.",
    )
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    t_start = time.monotonic()
    probes = parse_probes_arg(args.probes)
    enforce_r6_gpu_guard(synthetic=bool(args.synthetic))

    device = torch.device("cuda:0" if (torch.cuda.is_available() and not args.synthetic) else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    gpu_tag = args.gpu_tag or detect_gpu_tag()
    out_dir = Path(args.out_dir) if args.out_dir else (DUALPAGE_ROOT / "results" / "round6_repro" / gpu_tag)
    ensure_dir(out_dir)

    p1_filter = [x.strip() for x in args.p1_workloads.split(",") if x.strip()] if args.p1_workloads else None
    p2_filter = [x.strip() for x in args.p2_regimes.split(",") if x.strip()] if args.p2_regimes else None
    max_batch_sec = max(0.0, float(args.max_batch_seconds))

    run_meta = collect_run_metadata(
        extra={
            "schema_version": SCHEMA_VERSION_R6,
            "probes": probes,
            "gpu_tag": gpu_tag,
            "seed": int(args.seed),
            "model": args.model,
            "synthetic": bool(args.synthetic),
            "p1_workloads": p1_filter,
            "p2_regimes": p2_filter,
            "max_batch_seconds": max_batch_sec,
            "gpu_clock_snapshot": query_gpu_clock_snapshot(),
        }
    )
    write_json(out_dir / "r6_run_metadata.json", run_meta)

    needs_qwen3 = any(p != "p5_real_n_spills_a4" for p in probes)
    model: Any = None
    conv_w: Sequence[torch.Tensor] = ()
    proj_w: Sequence[Optional[torch.Tensor]] = ()
    summary: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION_R6,
        "timestamp_utc": utc_now_iso(),
        "gpu_tag": gpu_tag,
        "synthetic": bool(args.synthetic),
        "probes_requested": probes,
        "probes": {},
    }

    try:
        if needs_qwen3:
            model, base_cfg, conv_w, proj_w, _tok = load_shared_qwen3(
                args.model,
                device,
                dtype,
                synthetic=bool(args.synthetic),
                load_ttt_weights=not bool(args.synthetic),
            )
        else:
            base_cfg = DualPageConfig.tiny_test(chunk_size=16) if args.synthetic else DualPageConfig.qwen3_4b_6layer()

        if "p1_snapshot_ab" in probes and not _budget_exceeded(t_start, max_batch_sec):
            s1 = run_p1_snapshot_ab(
                model=model,
                base_cfg=base_cfg,
                conv_w=conv_w,
                proj_w=proj_w,
                device=device,
                dtype=dtype,
                gpu_tag=gpu_tag,
                out_dir=out_dir,
                seed=int(args.seed),
                synthetic=bool(args.synthetic),
                resume=bool(args.resume),
                selected_workloads=p1_filter,
                max_batch_seconds=max_batch_sec,
                start_monotonic=t_start,
            )
            summary["probes"]["p1_snapshot_ab"] = {"num_records": s1["num_records"]}

        if "p2_h2h_and_divergent_fork" in probes and not _budget_exceeded(t_start, max_batch_sec):
            s2 = run_p2_h2h_and_divergent_fork(
                model=model,
                base_cfg=base_cfg,
                conv_w=conv_w,
                proj_w=proj_w,
                device=device,
                dtype=dtype,
                gpu_tag=gpu_tag,
                out_dir=out_dir,
                seed=int(args.seed),
                synthetic=bool(args.synthetic),
                resume=bool(args.resume),
                regimes=p2_filter,
                max_batch_seconds=max_batch_sec,
                start_monotonic=t_start,
            )
            summary["probes"]["p2_h2h_and_divergent_fork"] = {"num_records": s2["num_records"]}

        if "p3_cow_eager_and_cg_serving" in probes and not _budget_exceeded(t_start, max_batch_sec):
            s3 = run_p3_cow_eager_and_cg_serving(
                model=model,
                base_cfg=base_cfg,
                conv_w=conv_w,
                proj_w=proj_w,
                device=device,
                dtype=dtype,
                gpu_tag=gpu_tag,
                out_dir=out_dir,
                seed=int(args.seed),
                synthetic=bool(args.synthetic),
                resume=bool(args.resume),
                max_batch_seconds=max_batch_sec,
                start_monotonic=t_start,
            )
            summary["probes"]["p3_cow_eager_and_cg_serving"] = {"num_records": s3["num_records"]}

        if "p4_online_rollback_fidelity" in probes and not _budget_exceeded(t_start, max_batch_sec):
            s4 = run_p4_online_rollback_fidelity(
                model=model,
                base_cfg=base_cfg,
                conv_w=conv_w,
                proj_w=proj_w,
                device=device,
                dtype=dtype,
                gpu_tag=gpu_tag,
                out_dir=out_dir,
                seed=int(args.seed),
                synthetic=bool(args.synthetic),
                resume=bool(args.resume),
            )
            summary["probes"]["p4_online_rollback_fidelity"] = {"num_records": s4["num_records"]}

        if "p6_guard3_and_timer_overhead" in probes and not _budget_exceeded(t_start, max_batch_sec):
            s6 = run_p6_guard3_and_timer_overhead(
                model=model,
                base_cfg=base_cfg,
                conv_w=conv_w,
                proj_w=proj_w,
                device=device,
                dtype=dtype,
                gpu_tag=gpu_tag,
                out_dir=out_dir,
                seed=int(args.seed),
                synthetic=bool(args.synthetic),
                resume=bool(args.resume),
                max_batch_seconds=max_batch_sec,
                start_monotonic=t_start,
            )
            summary["probes"]["p6_guard3_and_timer_overhead"] = {"num_records": s6["num_records"]}

        # Release full Qwen3 model before P5 standalone Triton kernel spill inspection
        if model is not None:
            release_model_obj(model)
            model = None
            clear_cuda_memory()

        if "p5_real_n_spills_a4" in probes and not _budget_exceeded(t_start, max_batch_sec):
            s5 = run_p5_real_n_spills_a4(
                base_cfg=base_cfg,
                device=device,
                gpu_tag=gpu_tag,
                out_dir=out_dir,
                synthetic=bool(args.synthetic),
                resume=bool(args.resume),
            )
            summary["probes"]["p5_real_n_spills_a4"] = {"num_records": s5["num_records"]}

        summary["batch_budget_reached"] = _budget_exceeded(t_start, max_batch_sec)
        write_json(out_dir / "r6_repro_summary.json", summary)
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        if model is not None:
            release_model_obj(model)
        clear_cuda_memory()


if __name__ == "__main__":
    main()
