"""Round 4 Blocks 2B & 3A: Real-GPU Hardware Profiling, Optimization Ladder,
Anchor-Dual Performance Model, +/-20% Robustness, and 2D Contention Phase Diagram.

Follows "Hardware-Measured Only" QC rules (reusing verified schema
and parser primitives from `probe_r4_hw_counters.py`):
- Hard GPU pre-flight check (`torch.cuda.is_available()` & Triton CUDA backend).
- Strict `measurement_mode` separation on every JSONL record:
    * `clean_timing`: Part 1 (zero profiler attached, optional GPU clock locking,
      5 trials/point for 95% CI & CV).
    * `hw_counter`: Part 2 (strictly decoupled single-kernel `ncu` with
      `--profile-from-start off` + `cudaProfilerStart/Stop`, `--set roofline`,
      `--graph-profiling node`, plus end-to-end `Triton Proton` CUPTI & PC sampling
      with explicit overhead inflation ratio against Part 1 `clean_timing`).
    * `analytic_bound`: Anchor-Dual analytical model predictions, +/-20% profiling
      error robustness, 2D phase diagram analytical boundary, and Stencil Table 2
      model-vs-measured error comparisons (NEVER backfills `hw_counter` fields).
- Explicit `not_collected` with exact `error_code` and `raw_stderr_snippet` on any
  tool/permission/OOM failure, with every metric in `metrics` set strictly to `None`.
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import json
import math
import os
import random
import statistics
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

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
    HARDWARE_METRIC_KEYS,
    MEASUREMENT_MODE_ANALYTIC_BOUND,
    MEASUREMENT_MODE_CLEAN_TIMING,
    MEASUREMENT_MODE_HW_COUNTER,
    NCU_SEARCH_GLOBS,
    NCU_TARGET_METRICS,
    STATUS_COLLECTED,
    STATUS_NOT_COLLECTED,
    STATUS_REFERENCE_ONLY,
    VALID_MEASUREMENT_MODES,
    _call_proton_start,
    _cuda_profiler_start,
    _cuda_profiler_stop,
    _diag_entry,
    _run_subprocess,
    _write_json_atomic,
    _write_jsonl,
    build_probe_record,
    check_qc_compliance,
    classify_permission_error,
    collect_gpu_preflight_metadata,
    compute_overhead_inflation_ratio,
    enforce_gpu_preflight,
    locate_binary,
    lookup_gpu_peak_bw_gbs,
    parse_clock_lock_result,
    parse_ncu_csv,
    parse_numeric_value,
    parse_proton_hatchet,
    truncate_text,
    utc_now_iso,
    validate_probe_record,
)

SCHEMA_VERSION_R4_HW = "dualpage_r4_hw_profiling_model_v1"

# Extended NCU metrics including DRAM & SM SOL % for Stencil Table 2 & Roofline
NCU_R4_TARGET_METRICS: Tuple[str, ...] = (
    "dram__bytes.sum",
    "lts__t_sector_hit_rate.pct",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
)

# Student-t critical values for two-sided 95% CI (df = n - 1)
_T_CRIT_95: Dict[int, float] = {
    1: 12.7062,
    2: 4.3027,
    3: 3.1824,
    4: 2.7764,
    5: 2.5706,
    6: 2.4469,
    7: 2.3646,
    8: 2.3060,
    9: 2.2622,
    10: 2.2281,
    15: 2.1314,
    20: 2.0860,
    30: 2.0423,
}


# ---------------------------------------------------------------------------
# Pure-Python Offline-Testable Statistics, Analytical Model & Error Helpers
# ---------------------------------------------------------------------------


def _t_crit_95(df: int) -> float:
    if df <= 0:
        return 0.0
    if df in _T_CRIT_95:
        return _T_CRIT_95[df]
    if df > 30:
        return 1.96
    # Linear interpolation between closest tabulated df
    keys = sorted(_T_CRIT_95.keys())
    for lo, hi in zip(keys[:-1], keys[1:]):
        if lo <= df <= hi:
            frac = (df - lo) / float(hi - lo)
            return _T_CRIT_95[lo] + frac * (_T_CRIT_95[hi] - _T_CRIT_95[lo])
    return 1.96


def summarize_trials(samples_ms: Sequence[float]) -> Dict[str, Any]:
    """Compute median, mean, std, CV, 95% Student-t CI, p95, min, max across trials."""
    clean = [float(x) for x in samples_ms if x is not None and math.isfinite(float(x))]
    if not clean:
        raise ValueError("summarize_trials requires at least one finite timing sample")
    clean_sorted = sorted(clean)
    n = len(clean_sorted)
    mean_v = sum(clean_sorted) / float(n)
    med_v = float(statistics.median(clean_sorted))
    std_v = float(statistics.stdev(clean_sorted)) if n >= 2 else 0.0
    cv_v = (std_v / mean_v) if mean_v > 0.0 else 0.0
    se_v = std_v / math.sqrt(float(n)) if n >= 2 else 0.0
    half_ci = _t_crit_95(n - 1) * se_v if n >= 2 else 0.0
    p95_idx = min(n - 1, int(math.floor(0.95 * (n - 1))))
    return {
        "n_trials": n,
        "median_ms": round(med_v, 5),
        "mean_ms": round(mean_v, 5),
        "std_ms": round(std_v, 5),
        "cv": round(cv_v, 5),
        "ci95_low_ms": round(max(0.0, mean_v - half_ci), 5),
        "ci95_high_ms": round(mean_v + half_ci, 5),
        "p95_ms": round(clean_sorted[p95_idx], 5),
        "min_ms": round(clean_sorted[0], 5),
        "max_ms": round(clean_sorted[-1], 5),
    }


def build_grid_configs(
    *,
    batch_sizes: Sequence[int],
    context_lens: Sequence[int],
    group_specs: Sequence[Union[int, str]] = (1, 4, "B"),
) -> List[Dict[str, int]]:
    """Build deduplicated `(B, L, G)` grid covering unshared vs L2 shared-prefix broadcast."""
    seen = set()
    configs: List[Dict[str, int]] = []
    for b in batch_sizes:
        b_i = int(b)
        if b_i <= 0:
            continue
        for seq_l in context_lens:
            l_i = int(seq_l)
            if l_i <= 0:
                continue
            for gs in group_specs:
                g_i = b_i if str(gs).upper() == "B" else min(b_i, max(1, int(gs)))
                key = (b_i, l_i, g_i)
                if key in seen:
                    continue
                seen.add(key)
                configs.append(
                    {
                        "batch_size": b_i,
                        "context_len": l_i,
                        "num_groups": g_i,
                        "shared_branch_factor": round(b_i / float(g_i), 4),
                    }
                )
    return configs


@dataclass
class AnchorDualModelParams:
    """Four-constant physical Anchor-Dual analytical performance model."""

    bw_hbm_gbs: float
    bw_l2_gbs: float
    rho_l2: float
    t_launch_ms: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "bw_hbm_gbs": round(float(self.bw_hbm_gbs), 4),
            "bw_l2_gbs": round(float(self.bw_l2_gbs), 4),
            "rho_l2": round(float(self.rho_l2), 5),
            "t_launch_ms": round(float(self.t_launch_ms), 6),
        }


def predict_dual_point(
    params: AnchorDualModelParams,
    *,
    batch_size: int,
    context_len: int,
    num_groups: int,
    d_ff: int,
    d_model: int,
    skip_ratio: float = 0.0,
) -> Dict[str, float]:
    """Predict FlashDualTTT DRAM bytes, L2 hit rate (%), and latency (ms)."""
    b = max(1, int(batch_size))
    g = min(b, max(1, int(num_groups)))
    l_eff = max(0.0, float(context_len) * (1.0 - max(0.0, min(1.0, float(skip_ratio)))))
    rho = max(0.0, min(1.0, float(params.rho_l2)))

    page_bytes_per_tok = 2.0 * float(d_ff + d_model)  # BF16 Z_pages + Y_pages
    bytes_unique = float(g) * l_eff * page_bytes_per_tok
    bytes_logical = float(b) * l_eff * page_bytes_per_tok
    bytes_reused = max(0.0, bytes_logical - bytes_unique)
    io_overhead_bytes = float(b) * (2.0 * float(d_ff) + 4.0 * float(d_model))

    pred_l2_bytes = rho * bytes_reused
    pred_dram_bytes = bytes_unique + (1.0 - rho) * bytes_reused + io_overhead_bytes
    pred_l2_hit_pct = (
        100.0 * pred_l2_bytes / max(1.0, bytes_logical + io_overhead_bytes)
    )

    hbm_ms = (pred_dram_bytes / 1e9) / max(1e-6, float(params.bw_hbm_gbs)) * 1000.0
    l2_ms = (pred_l2_bytes / 1e9) / max(1e-6, float(params.bw_l2_gbs)) * 1000.0
    pred_ms = max(0.0, float(params.t_launch_ms)) + hbm_ms + l2_ms

    return {
        "pred_dram_bytes": round(pred_dram_bytes, 3),
        "pred_l2_bytes": round(pred_l2_bytes, 3),
        "pred_logical_bytes": round(bytes_logical + io_overhead_bytes, 3),
        "pred_l2_hit_pct": round(pred_l2_hit_pct, 4),
        "pred_ms": round(pred_ms, 5),
        "pred_hbm_ms": round(hbm_ms, 5),
        "pred_l2_ms": round(l2_ms, 5),
    }


def predict_primal_point(
    params: AnchorDualModelParams,
    *,
    batch_size: int,
    num_groups: int,
    d_ff: int,
    d_model: int,
    state_bytes_per_elem: int = 4,
) -> Dict[str, float]:
    """Predict CoW-pLLM FP32 Primal readout DRAM bytes, L2 hit rate (%), and latency (ms)."""
    b = max(1, int(batch_size))
    g = min(b, max(1, int(num_groups)))
    rho = max(0.0, min(1.0, float(params.rho_l2)))

    delta_bytes = float(state_bytes_per_elem) * float(d_model) * float(d_ff)
    bytes_unique = float(g) * delta_bytes
    bytes_logical = float(b) * delta_bytes
    bytes_reused = max(0.0, bytes_logical - bytes_unique)
    io_overhead_bytes = float(b) * (2.0 * float(d_ff) + 4.0 * float(d_model))

    pred_l2_bytes = rho * bytes_reused
    pred_dram_bytes = bytes_unique + (1.0 - rho) * bytes_reused + io_overhead_bytes
    pred_l2_hit_pct = (
        100.0 * pred_l2_bytes / max(1.0, bytes_logical + io_overhead_bytes)
    )

    hbm_ms = (pred_dram_bytes / 1e9) / max(1e-6, float(params.bw_hbm_gbs)) * 1000.0
    l2_ms = (pred_l2_bytes / 1e9) / max(1e-6, float(params.bw_l2_gbs)) * 1000.0
    pred_ms = max(0.0, float(params.t_launch_ms)) + hbm_ms + l2_ms

    return {
        "pred_dram_bytes": round(pred_dram_bytes, 3),
        "pred_l2_bytes": round(pred_l2_bytes, 3),
        "pred_logical_bytes": round(bytes_logical + io_overhead_bytes, 3),
        "pred_l2_hit_pct": round(pred_l2_hit_pct, 4),
        "pred_ms": round(pred_ms, 5),
    }


def _solve_linear_3x3(a: List[List[float]], b: List[float]) -> Optional[List[float]]:
    """Solve small 3x3 linear system via Gaussian elimination with partial pivoting."""
    n = len(b)
    mat = [list(a[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(mat[r][col]))
        if abs(mat[piv][col]) < 1e-18:
            return None
        mat[col], mat[piv] = mat[piv], mat[col]
        div = mat[col][col]
        for j in range(col, n + 1):
            mat[col][j] /= div
        for r in range(n):
            if r == col:
                continue
            factor = mat[r][col]
            for j in range(col, n + 1):
                mat[r][j] -= factor * mat[col][j]
    return [mat[i][n] for i in range(n)]


def _fit_nonneg_linear(
    features: List[Tuple[float, float, float]],
    targets: List[float],
    weights: List[float],
) -> Tuple[float, float, float, float]:
    """Exact active-set weighted NNLS for 3 non-negative parameters (c0, c1, c2)."""
    best_loss = float("inf")
    best_x = (0.0, 1e-3, 1e-4)

    # Enumerate all 7 non-empty active subsets of {0, 1, 2}
    for mask in range(1, 8):
        active = [idx for idx in range(3) if (mask & (1 << idx))]
        k = len(active)
        ata = [[0.0] * k for _ in range(k)]
        atb = [0.0] * k
        for feat, y, w in zip(features, targets, weights):
            row = [feat[idx] for idx in active]
            for i in range(k):
                atb[i] += w * row[i] * y
                for j in range(k):
                    ata[i][j] += w * row[i] * row[j]
        # Tiny ridge for numerical stability on degenerate subsets
        for i in range(k):
            ata[i][i] += 1e-12
        sol = _solve_linear_3x3(ata, atb)
        if sol is None:
            continue
        if any(v < 0.0 or not math.isfinite(v) for v in sol):
            continue
        cand = [0.0, 0.0, 0.0]
        for idx, val in zip(active, sol):
            cand[idx] = val
        # Require positive HBM inverse bandwidth (c1 > 0) and L2 bandwidth >= HBM (c2 <= c1)
        if cand[1] <= 1e-9:
            continue
        if cand[2] > cand[1]:
            cand[2] = cand[1]
        loss = 0.0
        for feat, y, w in zip(features, targets, weights):
            pred = cand[0] * feat[0] + cand[1] * feat[1] + cand[2] * feat[2]
            diff = pred - y
            loss += w * diff * diff
        if loss < best_loss:
            best_loss = loss
            best_x = (cand[0], cand[1], cand[2])

    return best_x[0], best_x[1], best_x[2], best_loss


def select_calibration_split(
    points: Sequence[Dict[str, Any]],
    *,
    max_calib: int = 4,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministically select a small well-conditioned calibration subset (min/max unshared & shared).

    Returns `(calib_points, heldout_points)`.
    """
    pts = list(points)
    if len(pts) <= 2:
        return pts, pts

    target_k = min(max_calib, max(2, len(pts) // 3))
    unshared = [
        (i, p) for i, p in enumerate(pts) if int(p.get("num_groups", 1)) == int(p.get("batch_size", 1))
    ]
    shared = [
        (i, p)
        for i, p in enumerate(pts)
        if int(p.get("batch_size", 1)) > 1 and int(p.get("num_groups", 1)) == 1
    ]

    def _work_key(item: Tuple[int, Dict[str, Any]]) -> Tuple[int, int]:
        p = item[1]
        return (int(p.get("batch_size", 1)) * int(p.get("context_len", 1)), item[0])

    chosen_idx: List[int] = []
    for bucket in (unshared, shared):
        if not bucket:
            continue
        ordered = sorted(bucket, key=_work_key)
        for cand_i in (ordered[0][0], ordered[-1][0]):
            if cand_i not in chosen_idx and len(chosen_idx) < target_k:
                chosen_idx.append(cand_i)

    # Fill any remaining calibration slots evenly across points
    if len(chosen_idx) < target_k:
        for i in range(len(pts)):
            if i not in chosen_idx:
                chosen_idx.append(i)
                if len(chosen_idx) >= target_k:
                    break

    chosen_set = set(chosen_idx)
    calib = [pts[i] for i in sorted(chosen_set)]
    heldout = [p for i, p in enumerate(pts) if i not in chosen_set]
    if not heldout:
        heldout = list(pts)
    return calib, heldout


def fit_anchor_dual_model(
    calib_points: Sequence[Dict[str, Any]],
    *,
    rho_grid_steps: int = 50,
    peak_bw_gbs_hint: Optional[float] = None,
) -> AnchorDualModelParams:
    """Calibrate `(bw_hbm_gbs, bw_l2_gbs, rho_l2, t_launch_ms)` on a small calibration subset.

    Each item in `calib_points` must provide:
    `batch_size`, `context_len`, `num_groups`, `d_ff`, `d_model`, `actual_ms`
    (and optionally `skip_ratio`, `kernel_kind` in `{"dual", "primal"}`).
    """
    valid_pts = [
        p
        for p in calib_points
        if parse_numeric_value(p.get("actual_ms")) is not None
        and float(p["actual_ms"]) > 0.0
    ]
    if len(valid_pts) < 2:
        raise ValueError("fit_anchor_dual_model requires at least 2 valid calibration points")

    best_params: Optional[AnchorDualModelParams] = None
    best_obj = float("inf")

    for step in range(rho_grid_steps + 1):
        rho = step / float(max(1, rho_grid_steps))
        feats: List[Tuple[float, float, float]] = []
        targets: List[float] = []
        weights: List[float] = []
        for p in valid_pts:
            b = max(1, int(p["batch_size"]))
            g = min(b, max(1, int(p["num_groups"])))
            d_ff = int(p["d_ff"])
            d_model = int(p["d_model"])
            kind = str(p.get("kernel_kind", "dual")).lower()
            if kind == "primal":
                unit_bytes = 4.0 * float(d_model) * float(d_ff)
                bytes_unique = float(g) * unit_bytes
                bytes_logical = float(b) * unit_bytes
            else:
                skip = max(0.0, min(1.0, float(p.get("skip_ratio", 0.0))))
                l_eff = max(0.0, float(p["context_len"]) * (1.0 - skip))
                page_bytes = 2.0 * float(d_ff + d_model)
                bytes_unique = float(g) * l_eff * page_bytes
                bytes_logical = float(b) * l_eff * page_bytes
            bytes_reused = max(0.0, bytes_logical - bytes_unique)
            io_bytes = float(b) * (2.0 * float(d_ff) + 4.0 * float(d_model))

            # Express bytes in GB so coefficients are ms/GB (= 1000 / BW_GBs)
            gb_dram = (bytes_unique + (1.0 - rho) * bytes_reused + io_bytes) / 1e9
            gb_l2 = (rho * bytes_reused) / 1e9
            y = float(p["actual_ms"])
            feats.append((1.0, gb_dram, gb_l2))
            targets.append(y)
            # Relative-error weighting (1 / y^2) aligns calibration directly with MAPE
            weights.append(1.0 / max(1e-6, y * y))

        c0, c1, c2, loss = _fit_nonneg_linear(feats, targets, weights)
        bw_hbm = 1000.0 / max(1e-6, c1)
        # If c2 == 0 (no L2-latency separation observable), anchor L2 BW at 4x HBM BW
        bw_l2 = (1000.0 / c2) if c2 > 1e-6 else (4.0 * bw_hbm)
        bw_l2 = max(bw_hbm, min(bw_l2, 20.0 * bw_hbm))
        if loss < best_obj:
            best_obj = loss
            best_params = AnchorDualModelParams(
                bw_hbm_gbs=bw_hbm,
                bw_l2_gbs=bw_l2,
                rho_l2=rho,
                t_launch_ms=c0,
            )

    if best_params is None:
        fallback_bw = float(peak_bw_gbs_hint or 300.0) * 0.8
        best_params = AnchorDualModelParams(
            bw_hbm_gbs=fallback_bw,
            bw_l2_gbs=fallback_bw * 3.0,
            rho_l2=0.85,
            t_launch_ms=0.05,
        )
    return best_params


def evaluate_model_accuracy(
    params: AnchorDualModelParams,
    eval_points: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Evaluate held-out MAPE (%), R^2, RMSE, and max relative error across a `(B, L, G)` grid."""
    actuals: List[float] = []
    preds: List[float] = []
    rel_errs: List[float] = []
    rows: List[Dict[str, Any]] = []

    for p in eval_points:
        act = parse_numeric_value(p.get("actual_ms"))
        if act is None or act <= 0.0:
            continue
        kind = str(p.get("kernel_kind", "dual")).lower()
        if kind == "primal":
            pred_info = predict_primal_point(
                params,
                batch_size=int(p["batch_size"]),
                num_groups=int(p["num_groups"]),
                d_ff=int(p["d_ff"]),
                d_model=int(p["d_model"]),
            )
        else:
            pred_info = predict_dual_point(
                params,
                batch_size=int(p["batch_size"]),
                context_len=int(p["context_len"]),
                num_groups=int(p["num_groups"]),
                d_ff=int(p["d_ff"]),
                d_model=int(p["d_model"]),
                skip_ratio=float(p.get("skip_ratio", 0.0)),
            )
        pred_ms = pred_info["pred_ms"]
        rel_err = abs(pred_ms - act) / act * 100.0
        actuals.append(act)
        preds.append(pred_ms)
        rel_errs.append(rel_err)
        rows.append(
            {
                "batch_size": int(p["batch_size"]),
                "context_len": int(p["context_len"]),
                "num_groups": int(p["num_groups"]),
                "kernel_kind": kind,
                "actual_ms": round(act, 5),
                "pred_ms": pred_ms,
                "rel_err_pct": round(rel_err, 3),
                "pred_dram_bytes": pred_info["pred_dram_bytes"],
                "pred_l2_hit_pct": pred_info["pred_l2_hit_pct"],
            }
        )

    n = len(actuals)
    if n == 0:
        return {
            "n_points": 0,
            "mape_pct": None,
            "r2": None,
            "rmse_ms": None,
            "max_rel_err_pct": None,
            "meets_mape_target": False,
            "meets_r2_target": False,
            "rows": [],
        }

    mape = sum(rel_errs) / float(n)
    mean_y = sum(actuals) / float(n)
    ss_res = sum((a - pr) ** 2 for a, pr in zip(actuals, preds))
    ss_tot = sum((a - mean_y) ** 2 for a in actuals)
    r2 = (1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else (1.0 if ss_res < 1e-12 else 0.0)
    rmse = math.sqrt(ss_res / float(n))

    return {
        "n_points": n,
        "mape_pct": round(mape, 4),
        "r2": round(r2, 5),
        "rmse_ms": round(rmse, 5),
        "max_rel_err_pct": round(max(rel_errs), 4),
        "meets_mape_target": mape < 10.0,
        "meets_r2_target": r2 > 0.95,
        "rows": rows,
    }


def evaluate_profiling_error_robustness(
    params: AnchorDualModelParams,
    paired_points: Sequence[Dict[str, Any]],
    *,
    perturbations: Sequence[float] = (-0.20, -0.10, -0.05, 0.0, 0.05, 0.10, 0.20),
    n_monte_carlo: int = 20,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate `DualPage-CostAware` promotion accuracy & TPOT degradation under +/-20% profiling noise.

    Each item in `paired_points` provides:
    `batch_size`, `context_len`, `num_groups`, `d_ff`, `d_model`,
    `dual_actual_ms`, `primal_actual_ms`.
    """
    valid = [
        p
        for p in paired_points
        if parse_numeric_value(p.get("dual_actual_ms")) is not None
        and parse_numeric_value(p.get("primal_actual_ms")) is not None
        and float(p["dual_actual_ms"]) > 0.0
        and float(p["primal_actual_ms"]) > 0.0
    ]
    if not valid:
        return {"n_paired_points": 0, "perturbation_sweep": []}

    rng = random.Random(seed)
    sweep_rows: List[Dict[str, Any]] = []

    for eps in perturbations:
        eps_f = float(eps)
        if eps_f == 0.0:
            param_variants = [params]
        else:
            # Deterministic worst-case bias + Monte Carlo draws bounded by |eps|
            mag = abs(eps_f)
            param_variants = [
                AnchorDualModelParams(
                    bw_hbm_gbs=max(1.0, params.bw_hbm_gbs * (1.0 + eps_f)),
                    bw_l2_gbs=max(1.0, params.bw_l2_gbs * (1.0 - eps_f)),
                    rho_l2=max(0.0, min(1.0, params.rho_l2 * (1.0 + eps_f))),
                    t_launch_ms=max(0.0, params.t_launch_ms * (1.0 + eps_f)),
                )
            ]
            for _ in range(max(1, n_monte_carlo)):
                d1 = rng.uniform(-mag, mag)
                d2 = rng.uniform(-mag, mag)
                d3 = rng.uniform(-mag, mag)
                d4 = rng.uniform(-mag, mag)
                param_variants.append(
                    AnchorDualModelParams(
                        bw_hbm_gbs=max(1.0, params.bw_hbm_gbs * (1.0 + d1)),
                        bw_l2_gbs=max(1.0, params.bw_l2_gbs * (1.0 + d2)),
                        rho_l2=max(0.0, min(1.0, params.rho_l2 * (1.0 + d3))),
                        t_launch_ms=max(0.0, params.t_launch_ms * (1.0 + d4)),
                    )
                )

        correct = 0
        total = 0
        degradations: List[float] = []
        for pv in param_variants:
            for pt in valid:
                dual_act = float(pt["dual_actual_ms"])
                primal_act = float(pt["primal_actual_ms"])
                oracle_choice = "dual" if dual_act <= primal_act else "primal"
                oracle_best = min(dual_act, primal_act)

                p_dual = predict_dual_point(
                    pv,
                    batch_size=int(pt["batch_size"]),
                    context_len=int(pt["context_len"]),
                    num_groups=int(pt["num_groups"]),
                    d_ff=int(pt["d_ff"]),
                    d_model=int(pt["d_model"]),
                )["pred_ms"]
                p_primal = predict_primal_point(
                    pv,
                    batch_size=int(pt["batch_size"]),
                    num_groups=int(pt["num_groups"]),
                    d_ff=int(pt["d_ff"]),
                    d_model=int(pt["d_model"]),
                )["pred_ms"]
                pred_choice = "dual" if p_dual <= p_primal else "primal"
                chosen_act = dual_act if pred_choice == "dual" else primal_act

                total += 1
                if pred_choice == oracle_choice:
                    correct += 1
                degradations.append((chosen_act - oracle_best) / oracle_best * 100.0)

        sweep_rows.append(
            {
                "perturbation_pct": round(eps_f * 100.0, 2),
                "n_evaluations": total,
                "decision_accuracy_pct": round(100.0 * correct / max(1, total), 3),
                "mean_tpot_degradation_pct": round(sum(degradations) / max(1, len(degradations)), 4),
                "max_tpot_degradation_pct": round(max(degradations) if degradations else 0.0, 4),
            }
        )

    return {
        "n_paired_points": len(valid),
        "perturbation_sweep": sweep_rows,
    }


def build_2d_phase_diagram(
    paired_points: Sequence[Dict[str, Any]],
    params: AnchorDualModelParams,
    *,
    vram_budget_gib: float = 24.0,
    num_ttt_layers: int = 36,
    d_ff: int = 9728,
    d_model: int = 2560,
    crossover_band_pct: float = 10.0,
) -> Dict[str, Any]:
    """Build RACER Fig. 16-style 2D Dual-State HBM Contention Phase Diagram.

    Classifies each `(shared_branch_factor B_g, context_len L)` cell into:
    - `All-Dual`
    - `Hybrid-Cost-Aware` (within +/-crossover_band_pct)
    - `All-Primal` (honest negative-speedup boundary for Dual)
    - `Dual-Only-VRAM-Feasible` (Primal exceeds VRAM budget while Dual fits)
    """
    cells: List[Dict[str, Any]] = []
    band = crossover_band_pct / 100.0

    # Analytical crossover context length (where Dual logical bytes == Primal FP32 delta bytes):
    # 2 * L * (d_ff + d_model) == 4 * d_model * d_ff  =>  L_star = 2 * d_model * d_ff / (d_ff + d_model)
    l_star_exact = 2.0 * float(d_model) * float(d_ff) / max(1.0, float(d_ff + d_model))

    for pt in paired_points:
        b = int(pt["batch_size"])
        g = int(pt["num_groups"])
        seq_l = int(pt["context_len"])
        b_g = round(b / float(max(1, g)), 4)

        dual_vram_gib = (
            float(num_ttt_layers) * float(g) * float(seq_l) * 2.0 * float(d_ff + d_model)
            / (1024.0 ** 3)
        )
        primal_vram_gib = (
            float(num_ttt_layers) * float(g) * 4.0 * float(d_model) * float(d_ff)
            / (1024.0 ** 3)
        )

        p_dual = predict_dual_point(
            params, batch_size=b, context_len=seq_l, num_groups=g, d_ff=d_ff, d_model=d_model
        )["pred_ms"]
        p_primal = predict_primal_point(
            params, batch_size=b, num_groups=g, d_ff=d_ff, d_model=d_model
        )["pred_ms"]

        def _classify(d_ms: float, p_ms: float) -> str:
            if primal_vram_gib > vram_budget_gib and dual_vram_gib <= vram_budget_gib:
                return "Dual-Only-VRAM-Feasible"
            ratio = d_ms / max(1e-9, p_ms)
            if ratio < (1.0 - band):
                return "All-Dual"
            if ratio > (1.0 + band):
                return "All-Primal"
            return "Hybrid-Cost-Aware"

        analytic_regime = _classify(p_dual, p_primal)
        dual_act = parse_numeric_value(pt.get("dual_actual_ms"))
        primal_act = parse_numeric_value(pt.get("primal_actual_ms"))
        empirical_regime = (
            _classify(dual_act, primal_act)
            if (dual_act is not None and primal_act is not None)
            else None
        )
        speedup_dual_vs_primal = (
            round(primal_act / dual_act, 4)
            if (dual_act is not None and primal_act is not None and dual_act > 0.0)
            else None
        )

        cells.append(
            {
                "batch_size": b,
                "num_groups": g,
                "shared_branch_factor": b_g,
                "context_len": seq_l,
                "dual_actual_ms": dual_act,
                "primal_actual_ms": primal_act,
                "dual_pred_ms": p_dual,
                "primal_pred_ms": p_primal,
                "speedup_dual_vs_primal": speedup_dual_vs_primal,
                "dual_ttt_state_gib": round(dual_vram_gib, 4),
                "primal_ttt_state_gib": round(primal_vram_gib, 4),
                "analytic_regime": analytic_regime,
                "empirical_regime": empirical_regime,
                "negative_speedup_for_dual": bool(
                    speedup_dual_vs_primal is not None and speedup_dual_vs_primal < 1.0
                ),
            }
        )

    regime_counts: Dict[str, int] = {}
    for c in cells:
        r = c["empirical_regime"] or c["analytic_regime"]
        regime_counts[r] = regime_counts.get(r, 0) + 1

    return {
        "vram_budget_gib": vram_budget_gib,
        "num_ttt_layers": num_ttt_layers,
        "analytic_crossover_context_len": round(l_star_exact, 2),
        "crossover_band_pct": crossover_band_pct,
        "regime_counts": regime_counts,
        "cells": cells,
    }


def build_stencil_table2_error_comparison(
    ncu_records: Sequence[Dict[str, Any]],
    params: AnchorDualModelParams,
) -> Dict[str, Any]:
    """Build StencilTensorCore Table 2 style model-vs-ncu hardware counter error table.

    Strictly skips `not_collected` NCU records — NEVER substitutes analytic values.
    """
    rows: List[Dict[str, Any]] = []
    dram_errs: List[float] = []
    l2_abs_errs: List[float] = []

    for rec in ncu_records:
        if not isinstance(rec, dict) or rec.get("measurement_mode") != MEASUREMENT_MODE_HW_COUNTER:
            continue
        det = rec.get("details") or {}
        if "batch_size" not in det or "context_len" not in det or "num_groups" not in det:
            continue
        b = int(det["batch_size"])
        seq_l = int(det["context_len"])
        g = int(det["num_groups"])
        d_ff = int(det.get("d_ff", 9728))
        d_model = int(det.get("d_model", 2560))
        skip_ratio = float(det.get("skip_ratio", 0.0))
        kind = str(det.get("kernel_kind", "dual")).lower()

        if "primal" in kind:
            pred = predict_primal_point(
                params, batch_size=b, num_groups=g, d_ff=d_ff, d_model=d_model
            )
        else:
            pred = predict_dual_point(
                params,
                batch_size=b,
                context_len=seq_l,
                num_groups=g,
                d_ff=d_ff,
                d_model=d_model,
                skip_ratio=skip_ratio,
            )

        if rec.get("status") != STATUS_COLLECTED:
            rows.append(
                {
                    "probe_name": rec.get("probe_name"),
                    "kernel_kind": kind,
                    "batch_size": b,
                    "context_len": seq_l,
                    "num_groups": g,
                    "skip_ratio": skip_ratio,
                    "status": STATUS_NOT_COLLECTED,
                    "error_code": rec.get("error_code"),
                    "measured_dram_bytes": None,
                    "pred_dram_bytes": pred["pred_dram_bytes"],
                    "dram_rel_err_pct": None,
                    "measured_l2_hit_pct": None,
                    "pred_l2_hit_pct": pred["pred_l2_hit_pct"],
                    "l2_abs_err_pp": None,
                }
            )
            continue

        m = rec.get("metrics") or {}
        meas_dram = parse_numeric_value(m.get("dram__bytes.sum"))
        meas_l2 = parse_numeric_value(m.get("lts__t_sector_hit_rate.pct"))
        meas_occ = parse_numeric_value(m.get("sm__warps_active.avg.pct_of_peak_sustained_active"))

        dram_err_pct: Optional[float] = None
        if meas_dram is not None and meas_dram > 0.0:
            dram_err_pct = round(abs(pred["pred_dram_bytes"] - meas_dram) / meas_dram * 100.0, 3)
            dram_errs.append(dram_err_pct)

        l2_err_pp: Optional[float] = None
        if meas_l2 is not None:
            l2_err_pp = round(abs(pred["pred_l2_hit_pct"] - meas_l2), 3)
            l2_abs_errs.append(l2_err_pp)

        rows.append(
            {
                "probe_name": rec.get("probe_name"),
                "kernel_kind": kind,
                "batch_size": b,
                "context_len": seq_l,
                "num_groups": g,
                "skip_ratio": skip_ratio,
                "status": STATUS_COLLECTED,
                "measured_dram_bytes": meas_dram,
                "pred_dram_bytes": pred["pred_dram_bytes"],
                "dram_rel_err_pct": dram_err_pct,
                "measured_l2_hit_pct": meas_l2,
                "pred_l2_hit_pct": pred["pred_l2_hit_pct"],
                "l2_abs_err_pp": l2_err_pp,
                "measured_sm_warps_active_pct": meas_occ,
                "dram_throughput_pct_peak": parse_numeric_value(m.get("dram_throughput_pct_peak")),
                "sm_throughput_pct_peak": parse_numeric_value(m.get("sm_throughput_pct_peak")),
                "n_regs": det.get("n_regs"),
                "n_spills": det.get("n_spills"),
            }
        )

    return {
        "n_total_points": len(rows),
        "n_collected_points": sum(1 for r in rows if r["status"] == STATUS_COLLECTED),
        "mean_dram_mape_pct": round(sum(dram_errs) / len(dram_errs), 3) if dram_errs else None,
        "mean_l2_mae_pp": round(sum(l2_abs_errs) / len(l2_abs_errs), 3) if l2_abs_errs else None,
        "rows": rows,
    }


def summarize_optimization_ladder(
    stage_records: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Summarize 4-stage SMaT Fig. 2 optimization ladder speedups from clean_timing records."""
    stages_ordered = sorted(
        [
            r
            for r in stage_records
            if isinstance(r, dict)
            and r.get("measurement_mode") == MEASUREMENT_MODE_CLEAN_TIMING
            and r.get("status") == STATUS_COLLECTED
        ],
        key=lambda r: int((r.get("details") or {}).get("stage_idx", 99)),
    )
    if not stages_ordered:
        return {"stages": [], "total_speedup_vs_stage0": None}

    base_ms = float(stages_ordered[0]["metrics"]["median_ms"])
    prev_ms = base_ms
    out_stages: List[Dict[str, Any]] = []
    for rec in stages_ordered:
        med = float(rec["metrics"]["median_ms"])
        det = rec.get("details") or {}
        out_stages.append(
            {
                "stage_idx": det.get("stage_idx"),
                "stage_name": rec.get("probe_name"),
                "median_ms": med,
                "ci95_low_ms": rec["metrics"].get("ci95_low_ms"),
                "ci95_high_ms": rec["metrics"].get("ci95_high_ms"),
                "cv": rec["metrics"].get("cv"),
                "speedup_vs_stage0": round(base_ms / med, 4) if med > 0.0 else None,
                "speedup_vs_prev": round(prev_ms / med, 4) if med > 0.0 else None,
            }
        )
        prev_ms = med

    return {
        "stages": out_stages,
        "total_speedup_vs_stage0": out_stages[-1]["speedup_vs_stage0"],
    }


def extract_proton_stall_breakdown(
    hatchet_content: Union[str, Dict[str, Any], List[Any]],
) -> Dict[str, Any]:
    """Extract normalized PC-sampling warp stall distribution from a Proton `.hatchet` payload."""
    parsed = parse_proton_hatchet(hatchet_content)
    if not parsed["valid"]:
        return {
            "valid": False,
            "error_code": parsed["error_code"],
            "total_stalled_samples": None,
            "stall_counts": {},
            "stall_pct": {},
        }

    _aggregate_stall_keys = {
        "stalled",
        "total_stalled",
        "num_stalled_samples",
        "total_stalled_samples",
        "stalled_samples",
        "all_stalled_samples",
    }
    stall_counts: Dict[str, float] = {}
    entries = parsed["dualpage_kernel_entries"] or parsed["kernel_entries"]
    for ent in entries:
        for mk, mv in (ent.get("metrics") or {}).items():
            mk_low = str(mk).lower().strip()
            if mk_low in _aggregate_stall_keys:
                continue
            if mk_low.startswith(("num_", "total_")) and "stall" in mk_low:
                continue
            if mk_low.startswith(("stalled_", "stall_")) or "stall" in mk_low:
                stall_counts[mk] = stall_counts.get(mk, 0.0) + float(mv)

    total_stalled = sum(stall_counts.values())
    if total_stalled <= 0.0:
        return {
            "valid": False,
            "error_code": "PROTON_NO_STALL_BREAKDOWN",
            "total_stalled_samples": None,
            "stall_counts": {},
            "stall_pct": {},
        }

    ordered = sorted(stall_counts.items(), key=lambda kv: kv[1], reverse=True)
    return {
        "valid": True,
        "error_code": None,
        "total_stalled_samples": round(total_stalled, 2),
        "stall_counts": {k: round(v, 2) for k, v in ordered},
        "stall_pct": {k: round(100.0 * v / total_stalled, 3) for k, v in ordered},
        "dominant_stall": ordered[0][0],
        "dominant_stall_pct": round(100.0 * ordered[0][1] / total_stalled, 3),
    }


# ---------------------------------------------------------------------------
# GPU Clock Locking Context Manager (Guaranteed Reset)
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def gpu_clock_lock(enabled: bool, target_mhz: Optional[int] = None) -> Any:
    """Optionally lock GPU graphics clock during clean timing and ALWAYS reset `-rgc` on exit."""
    info: Dict[str, Any] = {
        "requested": bool(enabled),
        "locked": False,
        "target_mhz": target_mhz,
        "error_code": None,
        "reset_returncode": None,
    }
    if not enabled:
        yield info
        return

    clk = target_mhz
    if clk is None:
        q = _run_subprocess(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=clocks.max.graphics,clocks.current.graphics",
                "--format=csv,noheader,nounits",
            ],
            timeout_sec=10,
        )
        if q["returncode"] == 0 and q["stdout"].strip():
            parts = [p.strip() for p in q["stdout"].strip().splitlines()[0].split(",")]
            val = parse_numeric_value(parts[0]) or (
                parse_numeric_value(parts[1]) if len(parts) > 1 else None
            )
            if val is not None:
                clk = int(round(val))
    info["target_mhz"] = clk

    if clk is None:
        info["error_code"] = "CLOCK_QUERY_FAILED"
        yield info
        return

    res = _run_subprocess(["nvidia-smi", "-i", "0", "-lgc", f"{clk},{clk}"], timeout_sec=15)
    parsed = parse_clock_lock_result(res["stdout"], res["stderr"], res["returncode"])
    if parsed["status"] == STATUS_COLLECTED:
        info["locked"] = True
        try:
            yield info
        finally:
            rgc = _run_subprocess(["nvidia-smi", "-i", "0", "-rgc"], timeout_sec=15)
            info["reset_returncode"] = rgc["returncode"]
    else:
        info["error_code"] = parsed["error_code"]
        yield info


# ---------------------------------------------------------------------------
# Real GPU Kernel Benchmarks & Subprocess Workers
# ---------------------------------------------------------------------------


def _time_cuda_trials(
    fn: Callable[[], Any],
    *,
    warmup: int = 8,
    iters_per_trial: int = 20,
    n_trials: int = 5,
) -> Dict[str, Any]:
    """Run `n_trials` independent CUDA-event timing trials and return CI/CV summary."""
    assert torch is not None
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    trial_medians: List[float] = []
    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    for _ in range(max(1, n_trials)):
        per_iter: List[float] = []
        for _ in range(max(1, iters_per_trial)):
            start_ev.record()
            fn()
            end_ev.record()
            torch.cuda.synchronize()
            per_iter.append(float(start_ev.elapsed_time(end_ev)))
        trial_medians.append(float(statistics.median(per_iter)))

    stats = summarize_trials(trial_medians)
    stats["iters_per_trial"] = int(iters_per_trial)
    stats["warmup"] = int(warmup)
    return stats


def _make_dual_tensors(
    *,
    batch_size: int,
    context_len: int,
    num_groups: int,
    chunk_size: int,
    d_ff: int,
    d_model: int,
    page_size: Optional[int] = None,
    skip_ratio: float = 0.0,
) -> Dict[str, Any]:
    """Allocate real CUDA tensors for FlashDualTTT with `(B, L, G)` sharing & optional skip."""
    assert torch is not None
    from dualpage.kernels import recommended_split_t

    device = torch.device("cuda:0")
    ps = int(page_size or chunk_size)
    subpages_per_chunk = max(1, int(chunk_size) // ps)
    n_pages = max(1, int(context_len) // ps)
    n_chunks = max(1, (n_pages + subpages_per_chunk - 1) // subpages_per_chunk)
    g = min(batch_size, max(1, num_groups))
    pool_pages = max(1, g * n_pages)
    s_split = recommended_split_t(batch_size, d_ff=d_ff, d_model=d_model)

    torch.manual_seed(42)
    z = torch.randn((batch_size, d_ff), device=device, dtype=torch.bfloat16) * 0.1
    z_pages = torch.randn((pool_pages, ps, d_ff), device=device, dtype=torch.bfloat16) * 0.1
    y_pages = torch.randn((pool_pages, ps, d_model), device=device, dtype=torch.bfloat16) * 0.1
    eta_pages = torch.full((pool_pages,), 0.25, device=device, dtype=torch.float32)

    page_table = torch.empty((batch_size, n_pages), device=device, dtype=torch.int32)
    for b in range(batch_size):
        grp = b % g
        base = grp * n_pages
        page_table[b] = torch.arange(base, base + n_pages, device=device, dtype=torch.int32)

    num_committed = torch.full((batch_size,), n_pages, device=device, dtype=torch.int32)
    slot_ids = torch.arange(batch_size, device=device, dtype=torch.int32)
    partial_buf = torch.empty((batch_size, s_split, d_model), device=device, dtype=torch.float32)
    out_buf = torch.empty((batch_size, d_model), device=device, dtype=torch.float32)

    slot_eta_table = None
    if skip_ratio > 0.0 or subpages_per_chunk > 1:
        slot_eta_table = torch.full(
            (batch_size, n_chunks), 0.25, device=device, dtype=torch.float32
        )
        n_skip = int(round(n_chunks * max(0.0, min(1.0, skip_ratio))))
        if n_skip > 0:
            slot_eta_table[:, :n_skip] = 0.0

    return {
        "z": z,
        "z_pages": z_pages,
        "y_pages": y_pages,
        "eta_pages": eta_pages,
        "page_table": page_table,
        "num_committed": num_committed,
        "slot_ids": slot_ids,
        "slot_eta_table": slot_eta_table,
        "subpages_per_chunk": subpages_per_chunk,
        "split_t": s_split,
        "partial_buf": partial_buf,
        "out_buf": out_buf,
        "n_pages": n_pages,
        "pool_pages": pool_pages,
    }


def _make_primal_tensors(
    *,
    batch_size: int,
    num_groups: int,
    d_ff: int,
    d_model: int,
) -> Dict[str, Any]:
    """Allocate real CUDA tensors for CoW-pLLM FP32 Primal readout."""
    assert torch is not None
    device = torch.device("cuda:0")
    g = min(batch_size, max(1, num_groups))
    torch.manual_seed(42)
    z = torch.randn((batch_size, d_ff), device=device, dtype=torch.bfloat16) * 0.1
    delta_pool = torch.randn((g, d_model, d_ff), device=device, dtype=torch.float32) * 0.05
    slot_ids = torch.arange(batch_size, device=device, dtype=torch.int32)
    index_map = torch.tensor([b % g for b in range(batch_size)], device=device, dtype=torch.int32)
    out_buf = torch.empty((batch_size, d_model), device=device, dtype=torch.float32)
    return {
        "z": z,
        "delta_pool": delta_pool,
        "slot_ids": slot_ids,
        "index_map": index_map,
        "out_buf": out_buf,
    }


def run_ncu_worker_mode(args: argparse.Namespace) -> int:
    """Isolated single-kernel runner gated by `cudaProfilerStart/Stop` for `ncu`."""
    enforce_gpu_preflight()
    assert torch is not None
    from dualpage.kernels import (
        flash_dual_ttt,
        get_kernel_telemetry,
        paged_primal_fp32_readout,
        reset_kernel_telemetry,
    )

    kind = args.worker_kernel_kind
    reset_kernel_telemetry()

    if kind == "cow_pllm_primal":
        t = _make_primal_tensors(
            batch_size=args.batch_size,
            num_groups=args.num_groups,
            d_ff=args.d_ff,
            d_model=args.d_model,
        )

        def _launch() -> Any:
            return paged_primal_fp32_readout(
                t["z"],
                t["delta_pool"],
                t["slot_ids"],
                index_map=t["index_map"],
                out_buf=t["out_buf"],
                out_dtype=torch.float32,
            )

        # Warmup outside profiler range
        _launch()
        torch.cuda.synchronize()
        _cuda_profiler_start()
        try:
            _launch()
            torch.cuda.synchronize()
        finally:
            _cuda_profiler_stop()
    else:
        ps = args.page_size if kind == "flash_dual_ttt_t2_subpage" else args.chunk_size
        t = _make_dual_tensors(
            batch_size=args.batch_size,
            context_len=args.context_len,
            num_groups=args.num_groups,
            chunk_size=args.chunk_size,
            d_ff=args.d_ff,
            d_model=args.d_model,
            page_size=ps,
            skip_ratio=args.skip_ratio,
        )

        def _launch_dual() -> Any:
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
            )

        # Warmup outside profiler range
        _launch_dual()
        torch.cuda.synchronize()

        if kind in {"flash_dual_ttt_cuda_graph", "flash_dual_ttt_t2_subpage"}:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    _launch_dual()
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                _launch_dual()
            torch.cuda.synchronize()
            _cuda_profiler_start()
            try:
                g.replay()
                torch.cuda.synchronize()
            finally:
                _cuda_profiler_stop()
        else:
            _cuda_profiler_start()
            try:
                _launch_dual()
                torch.cuda.synchronize()
            finally:
                _cuda_profiler_stop()

    ktel = get_kernel_telemetry()
    print(json.dumps({"worker_ok": True, "kernel_kind": kind, "kernel_telemetry": ktel}))
    return 0


def run_part1_clean_timing(
    args: argparse.Namespace,
    grid_configs: Sequence[Dict[str, int]],
    raw_diag: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Part 1 (`clean_timing`): `(B, L, G)` grid + 4-stage ladder + optional Qwen3-4B decode step."""
    assert torch is not None
    from dualpage.kernels import (
        flash_dual_ttt,
        get_kernel_telemetry,
        paged_primal_fp32_readout,
        reset_kernel_telemetry,
    )

    records: List[Dict[str, Any]] = []
    dual_points: List[Dict[str, Any]] = []
    primal_cache: Dict[Tuple[int, int], float] = {}
    paired_points: List[Dict[str, Any]] = []
    ladder_records: List[Dict[str, Any]] = []
    clean_refs_for_proton: Dict[str, Any] = {}

    for cfg in grid_configs:
        b = cfg["batch_size"]
        seq_l = cfg["context_len"]
        g = cfg["num_groups"]
        tag = f"B{b}_L{seq_l}_G{g}"

        # 1) FlashDualTTT clean timing
        try:
            torch.cuda.empty_cache()
            reset_kernel_telemetry()
            t = _make_dual_tensors(
                batch_size=b,
                context_len=seq_l,
                num_groups=g,
                chunk_size=args.chunk_size,
                d_ff=args.d_ff,
                d_model=args.d_model,
            )

            def _run_dual() -> Any:
                return flash_dual_ttt(
                    t["z"],
                    t["z_pages"],
                    t["y_pages"],
                    t["eta_pages"],
                    t["page_table"],
                    t["num_committed"],
                    t["slot_ids"],
                    split_t=t["split_t"],
                    partial_buf=t["partial_buf"],
                    out_buf=t["out_buf"],
                    out_dtype=torch.float32,
                )

            lat = _time_cuda_trials(
                _run_dual,
                warmup=args.warmup,
                iters_per_trial=args.iters,
                n_trials=args.trials,
            )
            ktel = get_kernel_telemetry().get("kernels", {}).get("flash_dual_ttt_split", {})
            rec = build_probe_record(
                probe_name=f"clean_grid_dual_{tag}",
                measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                status=STATUS_COLLECTED,
                metrics=lat,
                details={
                    "profiler_attached": False,
                    "kernel_kind": "dual",
                    "batch_size": b,
                    "context_len": seq_l,
                    "num_groups": g,
                    "shared_branch_factor": cfg["shared_branch_factor"],
                    "d_ff": args.d_ff,
                    "d_model": args.d_model,
                    "n_regs": ktel.get("n_regs"),
                    "n_spills": ktel.get("n_spills"),
                    "shared_bytes": ktel.get("shared_bytes"),
                },
            )
            records.append(rec)
            dual_ms = float(lat["median_ms"])
            dual_points.append(
                {
                    "batch_size": b,
                    "context_len": seq_l,
                    "num_groups": g,
                    "d_ff": args.d_ff,
                    "d_model": args.d_model,
                    "kernel_kind": "dual",
                    "actual_ms": dual_ms,
                }
            )
            del t
            torch.cuda.empty_cache()
        except Exception as exc:
            dual_ms = None
            records.append(
                build_probe_record(
                    probe_name=f"clean_grid_dual_{tag}",
                    measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                    status=STATUS_NOT_COLLECTED,
                    metrics={"median_ms": None, "mean_ms": None},
                    error_code="CUDA_OOM" if "out of memory" in repr(exc).lower() else "DUAL_TIMING_FAILED",
                    raw_stderr_snippet=repr(exc),
                    details={
                        "profiler_attached": False,
                        "kernel_kind": "dual",
                        "batch_size": b,
                        "context_len": seq_l,
                        "num_groups": g,
                    },
                )
            )
            torch.cuda.empty_cache()

        # 2) CoW-pLLM FP32 Primal clean timing (independent of L, cached by (B, G))
        primal_key = (b, g)
        if primal_key not in primal_cache:
            try:
                reset_kernel_telemetry()
                pt = _make_primal_tensors(
                    batch_size=b, num_groups=g, d_ff=args.d_ff, d_model=args.d_model
                )

                def _run_primal() -> Any:
                    return paged_primal_fp32_readout(
                        pt["z"],
                        pt["delta_pool"],
                        pt["slot_ids"],
                        index_map=pt["index_map"],
                        out_buf=pt["out_buf"],
                        out_dtype=torch.float32,
                    )

                plat = _time_cuda_trials(
                    _run_primal,
                    warmup=args.warmup,
                    iters_per_trial=args.iters,
                    n_trials=args.trials,
                )
                pktel = get_kernel_telemetry().get("kernels", {}).get("paged_primal_fp32_readout", {})
                primal_cache[primal_key] = float(plat["median_ms"])
                records.append(
                    build_probe_record(
                        probe_name=f"clean_grid_primal_B{b}_G{g}",
                        measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                        status=STATUS_COLLECTED,
                        metrics=plat,
                        details={
                            "profiler_attached": False,
                            "kernel_kind": "primal",
                            "batch_size": b,
                            "context_len": seq_l,
                            "num_groups": g,
                            "shared_branch_factor": cfg["shared_branch_factor"],
                            "d_ff": args.d_ff,
                            "d_model": args.d_model,
                            "n_regs": pktel.get("n_regs"),
                            "n_spills": pktel.get("n_spills"),
                        },
                    )
                )
                del pt
                torch.cuda.empty_cache()
            except Exception as exc:
                primal_cache[primal_key] = -1.0
                records.append(
                    build_probe_record(
                        probe_name=f"clean_grid_primal_B{b}_G{g}",
                        measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                        status=STATUS_NOT_COLLECTED,
                        metrics={"median_ms": None, "mean_ms": None},
                        error_code="CUDA_OOM" if "out of memory" in repr(exc).lower() else "PRIMAL_TIMING_FAILED",
                        raw_stderr_snippet=repr(exc),
                        details={
                            "profiler_attached": False,
                            "kernel_kind": "primal",
                            "batch_size": b,
                            "num_groups": g,
                        },
                    )
                )
                torch.cuda.empty_cache()

        primal_ms = primal_cache.get(primal_key)
        if dual_ms is not None and primal_ms is not None and primal_ms > 0.0:
            paired_points.append(
                {
                    "batch_size": b,
                    "context_len": seq_l,
                    "num_groups": g,
                    "d_ff": args.d_ff,
                    "d_model": args.d_model,
                    "dual_actual_ms": dual_ms,
                    "primal_actual_ms": primal_ms,
                }
            )

    # 3) 4-Stage Kernel Optimization Ladder (SMaT Fig. 2 style)
    lad_b = 4 if args.smoke else 8
    lad_l = 4096 if args.smoke else 8192
    ladder_specs = [
        (0, "ladder_stage0_naive_pytorch_dual", dict(g=lad_b, force_pytorch=True, subpage=False, graph=False)),
        (1, "ladder_stage1_triton_split_t", dict(g=lad_b, force_pytorch=False, subpage=False, graph=False)),
        (2, "ladder_stage2_l2_shared_prefix_broadcast", dict(g=1, force_pytorch=False, subpage=False, graph=False)),
        (3, "ladder_stage3_subpage_zero_sync_2graph_t2", dict(g=1, force_pytorch=False, subpage=True, graph=True)),
    ]
    for st_idx, st_name, st_cfg in ladder_specs:
        try:
            torch.cuda.empty_cache()
            ps = 256 if st_cfg["subpage"] else args.chunk_size
            t = _make_dual_tensors(
                batch_size=lad_b,
                context_len=lad_l,
                num_groups=st_cfg["g"],
                chunk_size=args.chunk_size,
                d_ff=args.d_ff,
                d_model=args.d_model,
                page_size=ps,
            )

            def _call_stage() -> Any:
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

            sync_err = None
            used_graph = False
            if st_cfg["graph"]:
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(3):
                        _call_stage()
                torch.cuda.current_stream().wait_stream(s)
                g_a = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_a):
                    _call_stage()
                g_b = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_b):
                    _call_stage()
                torch.cuda.synchronize()
                torch.cuda.set_sync_debug_mode("error")
                try:
                    g_a.replay()
                    g_b.replay()
                except Exception as exc:
                    sync_err = repr(exc)
                finally:
                    torch.cuda.set_sync_debug_mode("default")
                torch.cuda.synchronize()
                used_graph = sync_err is None
                # Measure single replay to keep 1:1 comparable with Stages 0-2,
                # and also record 2-Graph pair timing for Proton overhead ratio!
                lat = _time_cuda_trials(
                    g_a.replay,
                    warmup=args.warmup,
                    iters_per_trial=args.iters,
                    n_trials=args.trials,
                )
                pair_lat = _time_cuda_trials(
                    lambda: (g_a.replay(), g_b.replay()),
                    warmup=args.warmup,
                    iters_per_trial=args.iters,
                    n_trials=min(3, args.trials),
                )
                clean_refs_for_proton["cuda_graph_pair"] = {
                    "batch_size": lad_b,
                    "context_len": lad_l,
                    "num_groups": 1,
                    "median_ms": pair_lat["median_ms"],
                    "mean_ms": pair_lat["mean_ms"],
                }
                del g_a, g_b
            else:
                lat = _time_cuda_trials(
                    _call_stage,
                    warmup=min(3, args.warmup) if st_cfg["force_pytorch"] else args.warmup,
                    iters_per_trial=min(5, args.iters) if st_cfg["force_pytorch"] else args.iters,
                    n_trials=args.trials,
                )
                if st_idx == 2:
                    clean_refs_for_proton["eager"] = {
                        "batch_size": lad_b,
                        "context_len": lad_l,
                        "num_groups": 1,
                        "median_ms": lat["median_ms"],
                        "mean_ms": lat["mean_ms"],
                    }

            rec = build_probe_record(
                probe_name=st_name,
                measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                status=STATUS_COLLECTED,
                metrics=lat,
                details={
                    "profiler_attached": False,
                    "stage_idx": st_idx,
                    "batch_size": lad_b,
                    "context_len": lad_l,
                    "num_groups": st_cfg["g"],
                    "force_pytorch": st_cfg["force_pytorch"],
                    "subpage_size": ps,
                    "used_cuda_graph": used_graph,
                    "sync_error": sync_err,
                },
            )
            records.append(rec)
            ladder_records.append(rec)
            del t
            torch.cuda.empty_cache()
        except Exception as exc:
            records.append(
                build_probe_record(
                    probe_name=st_name,
                    measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                    status=STATUS_NOT_COLLECTED,
                    metrics={"median_ms": None, "mean_ms": None},
                    error_code="LADDER_STAGE_FAILED",
                    raw_stderr_snippet=repr(exc),
                    details={"profiler_attached": False, "stage_idx": st_idx},
                )
            )
            torch.cuda.empty_cache()

    # 4) Optional Real Qwen3-4B Decode Step Clean Timing (when --qwen3-model specified)
    if args.qwen3_model and not args.skip_qwen3_e2e:
        try:
            from r2_utils import clone_config, load_shared_qwen3, release_model_obj
            from dualpage import Qwen3DualPageEngine
            from dualpage.kernels import recommended_split_t

            device = torch.device("cuda:0")
            model, base_cfg, conv_w, proj_w, _tok = load_shared_qwen3(
                args.qwen3_model, device, torch.bfloat16, synthetic=False, load_ttt_weights=False
            )
            q_b = 4 if args.smoke else 8
            q_l = 4096
            q_cfg = clone_config(
                base_cfg,
                chunk_size=args.chunk_size,
                max_batch_size=q_b + 2,
                page_pool_size=max(32, (q_l // args.chunk_size) * 4),
                max_pages_per_request=max(16, q_l // args.chunk_size + 4),
                promotion_policy="always_dual",
                split_t=recommended_split_t(q_b),
            )
            eng = Qwen3DualPageEngine(
                model=model,
                config=q_cfg,
                conv_w_layers=conv_w,
                proj_w_layers=proj_w,
                backend="dualpage",
                max_kv_len=q_l + 64,
                device=device,
                dtype=torch.bfloat16,
                shared_prefix_only=True,
                static_kv_max_seq_len=q_l + 64,
            )
            eng.register_shared_prefix_cache(max_suffix_len=64)
            prefix_ids = torch.randint(10, 200, (q_l,), device=device, dtype=torch.long)
            eng.attach_shared_prefix(("r4_hw", q_l), prefix_ids, owner_req_id=0, force_materialize_anchor=False)
            req_ids = list(range(1, q_b + 1))
            for rid in req_ids:
                eng.fork_request(0, rid)
            tok_b = torch.randint(10, 200, (q_b,), device=device, dtype=torch.long)
            init_seq = eng.kv_cache.seq_lens.clone()
            init_suf = eng.shared_kv_cache.suffix_lens.clone()
            init_cp = eng.ttt_backend.page_pool.chunk_pos.clone()

            def _qwen_step() -> None:
                eng.kv_cache.seq_lens.copy_(init_seq)
                eng.shared_kv_cache.suffix_lens.copy_(init_suf)
                eng.ttt_backend.page_pool.chunk_pos.copy_(init_cp)
                eng.decode_step(tok_b, req_ids, use_cuda_graph=False)

            qlat = _time_cuda_trials(
                _qwen_step, warmup=3, iters_per_trial=10, n_trials=min(3, args.trials)
            )
            records.append(
                build_probe_record(
                    probe_name="clean_qwen3_4b_decode_step",
                    measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                    status=STATUS_COLLECTED,
                    metrics=qlat,
                    details={
                        "profiler_attached": False,
                        "model": args.qwen3_model,
                        "batch_size": q_b,
                        "context_len": q_l,
                        "num_groups": 1,
                    },
                )
            )
            del eng
            release_model_obj(model)
            torch.cuda.empty_cache()
        except Exception as exc:
            raw_diag["qwen3_decode_error"] = truncate_text(repr(exc), 2000)
            records.append(
                build_probe_record(
                    probe_name="clean_qwen3_4b_decode_step",
                    measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                    status=STATUS_NOT_COLLECTED,
                    metrics={"median_ms": None, "mean_ms": None},
                    error_code="QWEN3_DECODE_STEP_FAILED",
                    raw_stderr_snippet=repr(exc),
                    details={"profiler_attached": False, "model": args.qwen3_model},
                )
            )

    return records, dual_points, paired_points, {
        "ladder_records": ladder_records,
        "clean_refs_for_proton": clean_refs_for_proton,
    }


def run_part2_hw_profiling(
    args: argparse.Namespace,
    clean_refs_for_proton: Dict[str, Any],
    raw_diag: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Part 2 (`hw_counter`): Dedicated `ncu` + `Triton Proton` CUPTI & PC Sampling."""
    assert torch is not None
    records: List[Dict[str, Any]] = []
    ncu_records: List[Dict[str, Any]] = []
    proton_summary: Dict[str, Any] = {}

    ncu_path = locate_binary("ncu", extra_globs=NCU_SEARCH_GLOBS)
    raw_diag["ncu"] = {"binary_path": ncu_path, "runs": {}}

    # Representative NCU point matrix (6-12 points in --full, 4 fast points in --smoke)
    if args.smoke:
        ncu_specs = [
            ("ncu_unshared_B4_L4096_G4", "flash_dual_ttt_eager", 4, 4096, 4, 0.0, True),
            ("ncu_shared_B4_L4096_G1", "flash_dual_ttt_eager", 4, 4096, 1, 0.0, True),
            ("ncu_hardsparse_skip50_B4_L4096_G4", "flash_dual_ttt_eager", 4, 4096, 4, 0.50, False),
            ("ncu_cow_pllm_B4_G1", "cow_pllm_primal", 4, 4096, 1, 0.0, False),
        ]
    else:
        ncu_specs = [
            ("ncu_unshared_B4_L4096_G4", "flash_dual_ttt_eager", 4, 4096, 4, 0.0, True),
            ("ncu_unshared_B8_L8192_G8", "flash_dual_ttt_eager", 8, 8192, 8, 0.0, False),
            ("ncu_shared_B8_L8192_G1", "flash_dual_ttt_eager", 8, 8192, 1, 0.0, True),
            ("ncu_shared_B16_L8192_G1", "flash_dual_ttt_eager", 16, 8192, 1, 0.0, False),
            ("ncu_t2_subpage_graph_B8_L8192_G1", "flash_dual_ttt_t2_subpage", 8, 8192, 1, 0.0, False),
            ("ncu_cow_pllm_B8_G1", "cow_pllm_primal", 8, 8192, 1, 0.0, False),
            ("ncu_cow_pllm_B8_G8", "cow_pllm_primal", 8, 8192, 8, 0.0, False),
            ("ncu_hardsparse_skip0_B8_L8192_G8", "flash_dual_ttt_eager", 8, 8192, 8, 0.0, False),
            ("ncu_hardsparse_skip50_B8_L8192_G8", "flash_dual_ttt_eager", 8, 8192, 8, 0.50, False),
            ("ncu_hardsparse_skip75_B8_L8192_G8", "flash_dual_ttt_eager", 8, 8192, 8, 0.75, False),
        ]

    if not ncu_path:
        for name, kind, b, seq_l, g, skip, _rf in ncu_specs:
            rec = build_probe_record(
                probe_name=name,
                measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                status=STATUS_NOT_COLLECTED,
                metrics={
                    "dram__bytes.sum": None,
                    "lts__t_sector_hit_rate.pct": None,
                    "sm__warps_active.avg.pct_of_peak_sustained_active": None,
                },
                error_code="NCU_NOT_FOUND",
                raw_stderr_snippet="ncu binary not found.",
                details={
                    "kernel_kind": kind,
                    "batch_size": b,
                    "context_len": seq_l,
                    "num_groups": g,
                    "skip_ratio": skip,
                    "d_ff": args.d_ff,
                    "d_model": args.d_model,
                },
            )
            records.append(rec)
            ncu_records.append(rec)
    else:
        perm_blocked_err: Optional[str] = None
        perm_blocked_snip = ""
        for name, kind, b, seq_l, g, skip, run_roofline in ncu_specs:
            if perm_blocked_err is not None:
                rec = build_probe_record(
                    probe_name=name,
                    measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                    status=STATUS_NOT_COLLECTED,
                    metrics={
                        "dram__bytes.sum": None,
                        "lts__t_sector_hit_rate.pct": None,
                        "sm__warps_active.avg.pct_of_peak_sustained_active": None,
                    },
                    error_code=perm_blocked_err,
                    raw_stderr_snippet=perm_blocked_snip,
                    details={
                        "kernel_kind": kind,
                        "batch_size": b,
                        "context_len": seq_l,
                        "num_groups": g,
                        "skip_ratio": skip,
                        "d_ff": args.d_ff,
                        "d_model": args.d_model,
                        "skipped_reason": "previous ncu invocation hit permission denial",
                    },
                )
                records.append(rec)
                ncu_records.append(rec)
                continue

            kern_regex = (
                "regex:_paged_primal_fp32_readout"
                if kind == "cow_pllm_primal"
                else "regex:_flash_dual_ttt"
            )
            worker_cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--ncu-worker-mode",
                "--worker-kernel-kind",
                kind,
                "--batch-size",
                str(b),
                "--context-len",
                str(seq_l),
                "--num-groups",
                str(g),
                "--chunk-size",
                str(args.chunk_size),
                "--page-size",
                "256" if kind == "flash_dual_ttt_t2_subpage" else str(args.chunk_size),
                "--d-ff",
                str(args.d_ff),
                "--d-model",
                str(args.d_model),
                "--skip-ratio",
                str(skip),
            ]
            cmd = [
                ncu_path,
                "--csv",
                "--profile-from-start",
                "off",
                "--target-processes",
                "all",
                "--kernel-name",
                kern_regex,
                "--launch-count",
                "4",
                "--metrics",
                ",".join(NCU_R4_TARGET_METRICS),
            ]
            if kind in {"flash_dual_ttt_cuda_graph", "flash_dual_ttt_t2_subpage"}:
                cmd.extend(["--graph-profiling", "node"])
            cmd.extend(worker_cmd)

            res = _run_subprocess(cmd, timeout_sec=args.subprocess_timeout)
            raw_diag["ncu"]["runs"][name] = _diag_entry(res, max_chars=4000)
            parsed = parse_ncu_csv(
                res["stdout"], res["stderr"], res["returncode"], requested_metrics=NCU_TARGET_METRICS
            )

            # Extract Triton compiler regs/spills emitted by worker stdout JSON
            n_regs, n_spills = None, None
            for line in reversed((res["stdout"] or "").splitlines()):
                st = line.strip()
                if st.startswith("{") and '"worker_ok"' in st:
                    try:
                        wp = json.loads(st)
                        kmap = (wp.get("kernel_telemetry") or {}).get("kernels", {})
                        kinfo = (
                            kmap.get("paged_primal_fp32_readout")
                            if kind == "cow_pllm_primal"
                            else kmap.get("flash_dual_ttt_split")
                        ) or {}
                        n_regs = kinfo.get("n_regs")
                        n_spills = kinfo.get("n_spills")
                    except Exception:
                        pass
                    break

            if parsed["error_code"] in {"ERR_NVGPUCTRPERM", "CAP_SYS_ADMIN_REQUIRED"}:
                perm_blocked_err = parsed["error_code"]
                perm_blocked_snip = parsed["raw_stderr_snippet"]

            rec = build_probe_record(
                probe_name=name,
                measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                status=parsed["status"],
                metrics=parsed["metrics"],
                error_code=parsed["error_code"],
                raw_stderr_snippet=parsed["raw_stderr_snippet"],
                details={
                    "kernel_kind": kind,
                    "batch_size": b,
                    "context_len": seq_l,
                    "num_groups": g,
                    "skip_ratio": skip,
                    "d_ff": args.d_ff,
                    "d_model": args.d_model,
                    "n_regs": n_regs,
                    "n_spills": n_spills,
                    "kernels_profiled": parsed["kernels_profiled"],
                    "elapsed_sec": res["elapsed_sec"],
                },
            )
            records.append(rec)
            ncu_records.append(rec)

            # Optional `--set roofline` pass on anchor points
            if run_roofline and parsed["status"] == STATUS_COLLECTED:
                rf_cmd = [
                    ncu_path,
                    "--csv",
                    "--profile-from-start",
                    "off",
                    "--target-processes",
                    "all",
                    "--kernel-name",
                    kern_regex,
                    "--launch-count",
                    "2",
                    "--set",
                    "roofline",
                    *worker_cmd,
                ]
                rf_res = _run_subprocess(rf_cmd, timeout_sec=args.subprocess_timeout)
                raw_diag["ncu"]["runs"][f"{name}_roofline"] = _diag_entry(rf_res, max_chars=4000)
                rf_parsed = parse_ncu_csv(
                    rf_res["stdout"], rf_res["stderr"], rf_res["returncode"], requested_metrics=()
                )
                records.append(
                    build_probe_record(
                        probe_name=f"{name}_roofline",
                        measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                        status=rf_parsed["status"],
                        metrics=rf_parsed["metrics"],
                        error_code=rf_parsed["error_code"],
                        raw_stderr_snippet=rf_parsed["raw_stderr_snippet"],
                        details={
                            "section_set": "roofline",
                            "kernel_kind": kind,
                            "batch_size": b,
                            "context_len": seq_l,
                            "num_groups": g,
                            "unique_metric_names": rf_parsed["unique_metric_names"][:32],
                        },
                    )
                )

    # Part 2B: End-to-End Triton Proton CUPTI + PC Sampling (strictly decoupled!)
    raw_diag["triton_proton"] = {}
    try:
        import triton.profiler as proton
        from dualpage.kernels import flash_dual_ttt

        scope_ctx = getattr(proton, "scope", None)
        ref_e = clean_refs_for_proton.get("eager") or {
            "batch_size": 4,
            "context_len": 4096,
            "num_groups": 1,
            "median_ms": None,
        }
        t = _make_dual_tensors(
            batch_size=int(ref_e["batch_size"]),
            context_len=int(ref_e["context_len"]),
            num_groups=int(ref_e["num_groups"]),
            chunk_size=args.chunk_size,
            d_ff=args.d_ff,
            d_model=args.d_model,
        )

        def _p_eager() -> Any:
            return flash_dual_ttt(
                t["z"],
                t["z_pages"],
                t["y_pages"],
                t["eta_pages"],
                t["page_table"],
                t["num_committed"],
                t["slot_ids"],
                split_t=t["split_t"],
                partial_buf=t["partial_buf"],
                out_buf=t["out_buf"],
                out_dtype=torch.float32,
            )

        with tempfile.TemporaryDirectory(prefix="r4_proton_") as tmpdir:
            # 1) Proton CUPTI eager pass
            p_base = str(Path(tmpdir) / "proton_cupti_eager")
            _call_proton_start(proton, name=p_base, backend="cupti", data="tree")
            ctx = scope_ctx("r4_eager") if callable(scope_ctx) else contextlib.nullcontext()
            with ctx:
                prof_lat = _time_cuda_trials(_p_eager, warmup=3, iters_per_trial=args.iters, n_trials=2)
            torch.cuda.synchronize()
            proton.finalize()
            h_files = sorted(glob.glob(f"{p_base}*"))
            chosen = next((f for f in h_files if os.path.isfile(f) and os.path.getsize(f) > 0), None)
            ratio = compute_overhead_inflation_ratio(ref_e.get("median_ms"), prof_lat["median_ms"])
            if chosen is not None:
                raw_txt = Path(chosen).read_text(encoding="utf-8", errors="replace")
                parsed = parse_proton_hatchet(raw_txt)
                raw_diag["triton_proton"]["cupti_eager_excerpt"] = truncate_text(raw_txt, 2500)
                if parsed["valid"]:
                    rec = build_probe_record(
                        probe_name="r4_proton_cupti_eager",
                        measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                        status=STATUS_COLLECTED,
                        metrics={
                            "proton_kernel_count": len(parsed["kernel_entries"]),
                            "proton_dualpage_kernel_count": len(parsed["dualpage_kernel_entries"]),
                            "proton_total_kernel_ns": parsed["total_kernel_ns"],
                        },
                        details={
                            "clean_median_ms": ref_e.get("median_ms"),
                            "profiled_median_ms": prof_lat["median_ms"],
                            "overhead_inflation_ratio": ratio,
                            "metric_keys": parsed["metric_keys"],
                        },
                    )
                    records.append(rec)
                    proton_summary["cupti_eager_overhead_ratio"] = ratio
                else:
                    records.append(
                        build_probe_record(
                            probe_name="r4_proton_cupti_eager",
                            measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                            status=STATUS_NOT_COLLECTED,
                            metrics={"proton_kernel_count": None, "proton_total_kernel_ns": None},
                            error_code=parsed["error_code"] or "PROTON_PARSE_FAILED",
                            raw_stderr_snippet=truncate_text(raw_txt, 1000),
                        )
                    )
            else:
                records.append(
                    build_probe_record(
                        probe_name="r4_proton_cupti_eager",
                        measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                        status=STATUS_NOT_COLLECTED,
                        metrics={"proton_kernel_count": None, "proton_total_kernel_ns": None},
                        error_code="PROTON_NO_OUTPUT_FILE",
                        raw_stderr_snippet="No non-empty Proton .hatchet file generated.",
                    )
                )

            # 2) Proton CUPTI 2-Graph CUDA Graph replay pass (strictly decoupled from Part 1)
            ref_g = clean_refs_for_proton.get("cuda_graph_pair")
            if ref_g is not None:
                try:
                    t_g = _make_dual_tensors(
                        batch_size=int(ref_g["batch_size"]),
                        context_len=int(ref_g["context_len"]),
                        num_groups=int(ref_g["num_groups"]),
                        chunk_size=args.chunk_size,
                        d_ff=args.d_ff,
                        d_model=args.d_model,
                        page_size=256,
                    )

                    def _g_call() -> Any:
                        return flash_dual_ttt(
                            t_g["z"],
                            t_g["z_pages"],
                            t_g["y_pages"],
                            t_g["eta_pages"],
                            t_g["page_table"],
                            t_g["num_committed"],
                            t_g["slot_ids"],
                            slot_eta_table=t_g["slot_eta_table"],
                            subpages_per_chunk=t_g["subpages_per_chunk"],
                            split_t=t_g["split_t"],
                            partial_buf=t_g["partial_buf"],
                            out_buf=t_g["out_buf"],
                            out_dtype=torch.float32,
                        )

                    s_g = torch.cuda.Stream()
                    s_g.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(s_g):
                        for _ in range(3):
                            _g_call()
                    torch.cuda.current_stream().wait_stream(s_g)
                    ga = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(ga):
                        _g_call()
                    gb = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(gb):
                        _g_call()
                    torch.cuda.synchronize()

                    pg_base = str(Path(tmpdir) / "proton_cupti_2graph")
                    _call_proton_start(proton, name=pg_base, backend="cupti", data="tree")
                    ctx_g = scope_ctx("r4_2graph") if callable(scope_ctx) else contextlib.nullcontext()
                    with ctx_g:
                        pg_lat = _time_cuda_trials(
                            lambda: (ga.replay(), gb.replay()),
                            warmup=3,
                            iters_per_trial=args.iters,
                            n_trials=2,
                        )
                    torch.cuda.synchronize()
                    proton.finalize()
                    hg_files = sorted(glob.glob(f"{pg_base}*"))
                    hg_chosen = next(
                        (f for f in hg_files if os.path.isfile(f) and os.path.getsize(f) > 0), None
                    )
                    ratio_g = compute_overhead_inflation_ratio(
                        ref_g.get("median_ms"), pg_lat["median_ms"]
                    )
                    if hg_chosen is not None:
                        raw_g = Path(hg_chosen).read_text(encoding="utf-8", errors="replace")
                        parsed_g = parse_proton_hatchet(raw_g)
                        raw_diag["triton_proton"]["cupti_2graph_excerpt"] = truncate_text(raw_g, 2500)
                        if parsed_g["valid"]:
                            records.append(
                                build_probe_record(
                                    probe_name="r4_proton_cupti_cuda_graph",
                                    measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                                    status=STATUS_COLLECTED,
                                    metrics={
                                        "proton_kernel_count": len(parsed_g["kernel_entries"]),
                                        "proton_dualpage_kernel_count": len(
                                            parsed_g["dualpage_kernel_entries"]
                                        ),
                                        "proton_total_kernel_ns": parsed_g["total_kernel_ns"],
                                    },
                                    details={
                                        "clean_median_ms": ref_g.get("median_ms"),
                                        "profiled_median_ms": pg_lat["median_ms"],
                                        "overhead_inflation_ratio": ratio_g,
                                        "metric_keys": parsed_g["metric_keys"],
                                    },
                                )
                            )
                            proton_summary["cupti_cuda_graph_overhead_ratio"] = ratio_g
                        else:
                            records.append(
                                build_probe_record(
                                    probe_name="r4_proton_cupti_cuda_graph",
                                    measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                                    status=STATUS_NOT_COLLECTED,
                                    metrics={
                                        "proton_kernel_count": None,
                                        "proton_total_kernel_ns": None,
                                    },
                                    error_code=parsed_g["error_code"] or "PROTON_PARSE_FAILED",
                                    raw_stderr_snippet=truncate_text(raw_g, 1000),
                                )
                            )
                    else:
                        records.append(
                            build_probe_record(
                                probe_name="r4_proton_cupti_cuda_graph",
                                measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                                status=STATUS_NOT_COLLECTED,
                                metrics={
                                    "proton_kernel_count": None,
                                    "proton_total_kernel_ns": None,
                                },
                                error_code="PROTON_NO_OUTPUT_FILE",
                                raw_stderr_snippet="No non-empty Proton 2-Graph .hatchet file generated.",
                            )
                        )
                    del ga, gb, t_g
                    torch.cuda.empty_cache()
                except Exception as exc:
                    with contextlib.suppress(Exception):
                        proton.finalize()
                    records.append(
                        build_probe_record(
                            probe_name="r4_proton_cupti_cuda_graph",
                            measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                            status=STATUS_NOT_COLLECTED,
                            metrics={"proton_kernel_count": None, "proton_total_kernel_ns": None},
                            error_code=classify_permission_error(repr(exc))
                            or "PROTON_2GRAPH_FAILED",
                            raw_stderr_snippet=repr(exc),
                        )
                    )

            # 3) Proton PC Sampling (`backend="cupti", mode=PCSampling()`)
            pc_base = str(Path(tmpdir) / "proton_pcsampling")
            pc_mode_mod = getattr(proton, "mode", None)
            pc_cls = getattr(pc_mode_mod, "PCSampling", None) if pc_mode_mod is not None else None
            try:
                pc_mode_obj = pc_cls() if pc_cls is not None else None
                _call_proton_start(
                    proton,
                    name=pc_base,
                    backend="cupti" if pc_mode_obj is not None else "cupti_pcsampling",
                    data="tree",
                    mode=pc_mode_obj,
                )
                ctx2 = scope_ctx("r4_pcsampling") if callable(scope_ctx) else contextlib.nullcontext()
                with ctx2:
                    for _ in range(12):
                        _p_eager()
                torch.cuda.synchronize()
                proton.finalize()
                pc_files = sorted(glob.glob(f"{pc_base}*"))
                pc_chosen = next(
                    (f for f in pc_files if os.path.isfile(f) and os.path.getsize(f) > 0), None
                )
                if pc_chosen is not None:
                    pc_txt = Path(pc_chosen).read_text(encoding="utf-8", errors="replace")
                    pc_parsed = parse_proton_hatchet(pc_txt)
                    stall_bd = extract_proton_stall_breakdown(pc_txt)
                    raw_diag["triton_proton"]["pcsampling_excerpt"] = truncate_text(pc_txt, 2500)
                    if pc_parsed["valid"] and pc_parsed["pcsampling_sample_count"] is not None:
                        records.append(
                            build_probe_record(
                                probe_name="r4_proton_pcsampling",
                                measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                                status=STATUS_COLLECTED,
                                metrics={
                                    "proton_kernel_count": len(pc_parsed["kernel_entries"]),
                                    "proton_total_kernel_ns": pc_parsed["total_kernel_ns"],
                                    "proton_pcsampling_samples": pc_parsed["pcsampling_sample_count"],
                                },
                                details={
                                    "stall_breakdown": stall_bd,
                                    "metric_keys": pc_parsed["metric_keys"],
                                },
                            )
                        )
                        proton_summary["pcsampling_stall_breakdown"] = stall_bd
                    else:
                        records.append(
                            build_probe_record(
                                probe_name="r4_proton_pcsampling",
                                measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                                status=STATUS_NOT_COLLECTED,
                                metrics={"proton_pcsampling_samples": None},
                                error_code="PROTON_PCSAMPLING_NO_STALL_METRICS",
                                raw_stderr_snippet=truncate_text(pc_txt, 1000),
                            )
                        )
                else:
                    records.append(
                        build_probe_record(
                            probe_name="r4_proton_pcsampling",
                            measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                            status=STATUS_NOT_COLLECTED,
                            metrics={"proton_pcsampling_samples": None},
                            error_code="PROTON_PCSAMPLING_NO_OUTPUT_FILE",
                            raw_stderr_snippet="No non-empty Proton PC sampling file generated.",
                        )
                    )
            except Exception as exc:
                with contextlib.suppress(Exception):
                    proton.finalize()
                records.append(
                    build_probe_record(
                        probe_name="r4_proton_pcsampling",
                        measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                        status=STATUS_NOT_COLLECTED,
                        metrics={"proton_pcsampling_samples": None},
                        error_code=classify_permission_error(repr(exc)) or "PROTON_PCSAMPLING_FAILED",
                        raw_stderr_snippet=repr(exc),
                    )
                )
        del t
        torch.cuda.empty_cache()
    except Exception as exc:
        raw_diag["triton_proton"]["import_or_run_error"] = repr(exc)
        for pname in ("r4_proton_cupti_eager", "r4_proton_cupti_cuda_graph", "r4_proton_pcsampling"):
            records.append(
                build_probe_record(
                    probe_name=pname,
                    measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                    status=STATUS_NOT_COLLECTED,
                    metrics={"proton_kernel_count": None, "proton_total_kernel_ns": None},
                    error_code="PROTON_UNAVAILABLE",
                    raw_stderr_snippet=repr(exc),
                )
            )

    return records, ncu_records, proton_summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="DualPage Round 4 Blocks 2B & 3A: Hardware Profiling & Analytical Performance Model."
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(DUALPAGE_ROOT / "results" / "round4" / "hw_profiling_model"),
        help="Output directory for compact < 1 MB JSON/JSONL artifacts.",
    )
    parser.add_argument("--smoke", action="store_true", help="Fast L4 gate subset (< 3 min).")
    parser.add_argument("--full", action="store_true", help="Full A100/G4/L4 grid & NCU matrix.")
    parser.add_argument("--lock-clock", action="store_true", help="Lock GPU clock during clean timing (always resets -rgc).")
    parser.add_argument("--clock-mhz", type=int, default=None, help="Optional explicit clock MHz for --lock-clock.")
    parser.add_argument("--d-ff", type=int, default=9728, help="MLP intermediate dim (Qwen3-4B=9728).")
    parser.add_argument("--d-model", type=int, default=2560, help="Hidden dim (Qwen3-4B=2560).")
    parser.add_argument("--chunk-size", type=int, default=1024, help="TTT chunk size C.")
    parser.add_argument("--page-size", type=int, default=1024, help="Physical page size for worker mode.")
    parser.add_argument("--warmup", type=int, default=8, help="CUDA warmup iterations.")
    parser.add_argument("--iters", type=int, default=20, help="Iterations per trial.")
    parser.add_argument("--trials", type=int, default=5, help="Independent trials per point for 95%% CI & CV.")
    parser.add_argument("--subprocess-timeout", type=int, default=240, help="Subprocess timeout for ncu.")
    parser.add_argument("--qwen3-model", type=str, default=None, help="Optional real HF Qwen3-4B model for decode step timing.")
    parser.add_argument("--skip-qwen3-e2e", action="store_true", help="Skip Qwen3-4B full-model decode step timing.")
    parser.add_argument("--vram-budget-gib", type=float, default=24.0, help="VRAM budget for 2D phase diagram.")
    parser.add_argument("--num-ttt-layers", type=int, default=36, help="Number of TTT layers for 2D phase diagram.")
    # Internal NCU worker flags
    parser.add_argument("--ncu-worker-mode", action="store_true", help="Internal single-kernel runner for ncu.")
    parser.add_argument(
        "--worker-kernel-kind",
        choices=(
            "flash_dual_ttt_eager",
            "flash_dual_ttt_cuda_graph",
            "flash_dual_ttt_t2_subpage",
            "cow_pllm_primal",
        ),
        default="flash_dual_ttt_eager",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--context-len", type=int, default=4096)
    parser.add_argument("--num-groups", type=int, default=4)
    parser.add_argument("--skip-ratio", type=float, default=0.0)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    enforce_gpu_preflight()

    if args.ncu_worker_mode:
        return run_ncu_worker_mode(args)

    if args.smoke:
        batch_sizes = (1, 4, 8)
        context_lens = (4096, 8192)
        group_specs: Tuple[Union[int, str], ...] = (1, "B")
        args.trials = min(args.trials, 3)
        args.iters = min(args.iters, 15)
    else:
        batch_sizes = (1, 4, 8, 16, 32)
        context_lens = (4096, 8192, 16384)
        group_specs = (1, 4, "B")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_metadata = collect_gpu_preflight_metadata()
    grid_configs = build_grid_configs(
        batch_sizes=batch_sizes, context_lens=context_lens, group_specs=group_specs
    )

    all_records: List[Dict[str, Any]] = []
    raw_diag: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION_R4_HW,
        "timestamp_utc": utc_now_iso(),
        "run_metadata": run_metadata,
    }

    # Part 1: Clean Timing Pass (zero profiler attached, optional clock lock)
    with gpu_clock_lock(args.lock_clock, args.clock_mhz) as clk_info:
        raw_diag["clock_lock_info"] = clk_info
        p1_records, dual_points, paired_points, p1_extra = run_part1_clean_timing(
            args, grid_configs, raw_diag
        )
    all_records.extend(p1_records)

    # Fit Anchor-Dual Analytical Model on small calibration subset & evaluate held-out grid
    calib_subset, heldout_subset = select_calibration_split(dual_points, max_calib=4)

    model_params = fit_anchor_dual_model(
        calib_subset, peak_bw_gbs_hint=run_metadata.get("peak_bw_gbs_ref")
    )
    heldout_eval = evaluate_model_accuracy(model_params, heldout_subset)
    full_eval = evaluate_model_accuracy(model_params, dual_points)
    robustness = evaluate_profiling_error_robustness(model_params, paired_points)
    phase_diagram = build_2d_phase_diagram(
        paired_points,
        model_params,
        vram_budget_gib=args.vram_budget_gib,
        num_ttt_layers=args.num_ttt_layers,
        d_ff=args.d_ff,
        d_model=args.d_model,
    )
    ladder_summary = summarize_optimization_ladder(p1_extra["ladder_records"])

    # Emit strictly separated `analytic_bound` model evaluation record
    all_records.append(
        build_probe_record(
            probe_name="analytic_anchor_dual_model_eval",
            measurement_mode=MEASUREMENT_MODE_ANALYTIC_BOUND,
            status=STATUS_REFERENCE_ONLY,
            metrics={
                "analytic_heldout_mape_pct": heldout_eval["mape_pct"],
                "analytic_heldout_r2": heldout_eval["r2"],
                "analytic_full_mape_pct": full_eval["mape_pct"],
                "analytic_full_r2": full_eval["r2"],
                "analytic_crossover_context_len": phase_diagram["analytic_crossover_context_len"],
            },
            details={
                "calibrated_params": model_params.to_dict(),
                "n_calib": len(calib_subset),
                "n_heldout": heldout_eval["n_points"],
                "meets_mape_target": heldout_eval["meets_mape_target"],
                "meets_r2_target": heldout_eval["meets_r2_target"],
            },
        )
    )

    # Part 2: Dedicated Hardware Profiling Pass (`ncu` + `Triton Proton`)
    p2_records, ncu_records, proton_summary = run_part2_hw_profiling(
        args, p1_extra["clean_refs_for_proton"], raw_diag
    )
    all_records.extend(p2_records)

    stencil_table2 = build_stencil_table2_error_comparison(ncu_records, model_params)
    qc_report = check_qc_compliance(all_records)

    summary = {
        "schema_version": SCHEMA_VERSION_R4_HW,
        "timestamp_utc": utc_now_iso(),
        "mode": "smoke" if args.smoke else "full",
        "run_metadata": run_metadata,
        "clock_lock_info": raw_diag.get("clock_lock_info"),
        "optimization_ladder": ladder_summary,
        "anchor_dual_model": {
            "calibrated_params": model_params.to_dict(),
            "heldout_eval": heldout_eval,
            "full_grid_eval": full_eval,
        },
        "profiling_error_robustness": robustness,
        "phase_diagram_2d": phase_diagram,
        "stencil_table2_ncu_vs_model": stencil_table2,
        "proton_summary": proton_summary,
        "qc_compliance": qc_report,
    }

    _write_jsonl(out_dir / "r4_hw_records.jsonl", all_records)
    _write_json_atomic(out_dir / "r4_hw_summary.json", summary)
    _write_json_atomic(out_dir / "r4_hw_raw_diagnostics.json", raw_diag)

    print(
        json.dumps(
            {
                "status": "r4_hw_complete",
                "out_dir": str(out_dir),
                "gpu_name": run_metadata["gpu_name"],
                "heldout_mape_pct": heldout_eval["mape_pct"],
                "heldout_r2": heldout_eval["r2"],
                "ncu_collected": stencil_table2["n_collected_points"],
                "qc_passed": qc_report["passed"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
