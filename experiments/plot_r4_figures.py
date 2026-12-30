#!/usr/bin/env python3
"""Generate 4 publication-grade 300 DPI figures & offline summary for DualPage Round 4.

Reads 100% verbatim data directly from raw Round 4 JSON/JSONL/JSONL.GZ artifacts under
`results/round4/{l4_gate,a100,g4}/`. Zero hardcoded numbers.

Gracefully handles partially present GPU directories (e.g., dry-run on `l4_gate/` + `a100/`
before `g4/` lands, then automatically includes `g4/` once Wave 3 artifacts arrive).

Also computes a 0-CU offline `ncu`-informed rho_L2 calibration check alongside the
latency-only Anchor-Dual fit (reported transparently side-by-side in Fig 1 and
`r4_plot_summary.json`).

Usage:
    python3 experiments/plot_r4_figures.py --out-dir /tmp/r4_figs_preview
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
DUALPAGE_ROOT = SCRIPT_DIR.parent
DEFAULT_R4_ROOT = DUALPAGE_ROOT / "results" / "round4"
for _p in (str(SCRIPT_DIR), str(DUALPAGE_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from r4_hw_profiling_and_model import (  # noqa: E402
    AnchorDualModelParams,
    _fit_nonneg_linear,
    build_stencil_table2_error_comparison,
    evaluate_model_accuracy,
    predict_dual_point,
    select_calibration_split,
)

# Okabe-Ito colorblind-safe publication palette (ACM sigconf)
C_BLUE = "#0072B2"       # DualPage primary / A100
C_SKY = "#56B4E9"        # DualPage secondary / autopromo / L4
C_VERMILION = "#D55E00"  # Upstream vLLM / Official TTT / G4 / alert
C_AMBER = "#E69F00"      # DualPage always-dual / secondary highlight
C_GREEN = "#009E73"      # CoW-pLLM / optimal positive
C_PURPLE = "#CC79A7"     # pLLM FP32 / Proton PC sampling
C_GRAY = "#5C646C"       # Static baseline
C_DARK = "#222222"       # Reference lines / text

GPU_META: Dict[str, Dict[str, Any]] = {
    "l4_gate": {"label": "L4 (22 GB)", "short": "L4", "color": C_SKY, "cu_per_hr": 2.73},
    "a100": {"label": "A100-SXM4 (40 GB)", "short": "A100", "color": C_BLUE, "cu_per_hr": 9.59},
    "g4": {"label": "G4 Blackwell (95 GB)", "short": "G4", "color": C_VERMILION, "cu_per_hr": 12.35},
}

BASELINE_STYLE: Dict[str, Tuple[str, str, str, str]] = {
    "dualpage_cost_aware": ("DualPage Cost-Aware", C_BLUE, "o", "-"),
    "dualpage_autopromo": ("DualPage AutoPromo", C_SKY, "s", "--"),
    "dualpage_always_dual": ("DualPage Always-Dual", C_AMBER, "^", "-."),
    "cow_pllm_fp32": ("CoW-pLLM FP32", C_GREEN, "D", "-"),
    "pllm_fp32": ("pLLM FP32", C_PURPLE, "v", ":"),
    "static_qwen3": ("Static (No TTT)", C_GRAY, "x", "--"),
}

TRACE_LABELS: Dict[str, str] = {
    "sharegpt": "ShareGPT",
    "azure_conv": "Azure-Conv",
    "azure_code": "Azure-Code",
    "code_agent": "Code-Agent",
}

FAMILY_LABELS: Dict[str, str] = {
    "qwen3_4b_ttt": "Qwen3-4B-TTT",
    "llama8b_nhs": "Llama-3.1-8B-NHS",
    "mistral7b_nhs": "Mistral-7B-v0.3-NHS",
}


def setup_style() -> None:
    """Configure ACM sigconf clean publication styling at 300 DPI."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.8,
            "axes.titlesize": 9.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.8,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.5,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CCCCCC",
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
        }
    )


def _clean_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, alpha=0.28, linestyle="--")


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    out: List[Dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError:
            continue
    return out


def _load_jsonl_gz(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    out: List[Dict[str, Any]] = []
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    out.append(json.loads(ln))
                except json.JSONDecodeError:
                    continue
    except Exception:
        return []
    return out


# ---------------------------------------------------------------------------
# 0-CU Offline ncu-Informed rho_L2 Calibration Check
# ---------------------------------------------------------------------------


def calibrate_ncu_informed_model(
    hw_summary: Dict[str, Any],
    hw_records: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compare latency-only Anchor-Dual fit vs 0-CU offline `ncu`-informed rho_L2 fit.

    Solves hardware rho_L2 directly from real shared-prefix `ncu` `dram__bytes.sum`,
    then fits `(bw_hbm_gbs, bw_l2_gbs, t_launch_ms)` with rho_L2 fixed to `rho_l2_ncu`.
    """
    latency_only = (hw_summary.get("anchor_dual_model") or {}).get("calibrated_params") or {}
    heldout_lat = (hw_summary.get("anchor_dual_model") or {}).get("heldout_eval") or {}
    full_lat = (hw_summary.get("anchor_dual_model") or {}).get("full_grid_eval") or {}
    stencil_lat = hw_summary.get("stencil_table2_ncu_vs_model") or {}

    ncu_records = [
        r
        for r in hw_records
        if isinstance(r, dict)
        and r.get("measurement_mode") == "hw_counter"
        and str(r.get("probe_name", "")).startswith("ncu_")
        and not str(r.get("probe_name", "")).endswith("_roofline")
    ]

    # Estimate rho_L2 directly from real shared-prefix (G < B) FlashDualTTT ncu DRAM bytes
    rho_estimates: List[float] = []
    for rec in ncu_records:
        if rec.get("status") != "collected":
            continue
        det = rec.get("details") or {}
        kind = str(det.get("kernel_kind", "")).lower()
        if "primal" in kind:
            continue
        b = int(det.get("batch_size", 1))
        g = int(det.get("num_groups", b))
        if g >= b:
            continue
        seq_l = int(det.get("context_len", 0))
        d_ff = int(det.get("d_ff", 9728))
        d_model = int(det.get("d_model", 2560))
        skip = float(det.get("skip_ratio", 0.0))
        meas_dram = (rec.get("metrics") or {}).get("dram__bytes.sum")
        if meas_dram is None or float(meas_dram) <= 0.0:
            continue
        l_eff = float(seq_l) * (1.0 - skip)
        page_bytes = 2.0 * float(d_ff + d_model)
        b_unique = float(g) * l_eff * page_bytes
        b_reused = float(b - g) * l_eff * page_bytes
        b_io = float(b) * (2.0 * float(d_ff) + 4.0 * float(d_model))
        if b_reused > 0.0:
            rho_est = 1.0 - (float(meas_dram) - b_unique - b_io) / b_reused
            rho_estimates.append(max(0.0, min(1.0, rho_est)))

    # Rebuild dual clean_timing points from raw records
    dual_points: List[Dict[str, Any]] = []
    for rec in hw_records:
        if (
            isinstance(rec, dict)
            and rec.get("measurement_mode") == "clean_timing"
            and rec.get("status") == "collected"
            and str(rec.get("probe_name", "")).startswith("clean_grid_dual_")
        ):
            det = rec.get("details") or {}
            med = (rec.get("metrics") or {}).get("median_ms")
            if med is not None and float(med) > 0.0:
                dual_points.append(
                    {
                        "batch_size": int(det["batch_size"]),
                        "context_len": int(det["context_len"]),
                        "num_groups": int(det["num_groups"]),
                        "d_ff": int(det.get("d_ff", 9728)),
                        "d_model": int(det.get("d_model", 2560)),
                        "kernel_kind": "dual",
                        "actual_ms": float(med),
                    }
                )

    result: Dict[str, Any] = {
        "latency_only": {
            "params": latency_only,
            "heldout_mape_pct": heldout_lat.get("mape_pct"),
            "heldout_r2": heldout_lat.get("r2"),
            "full_mape_pct": full_lat.get("mape_pct"),
            "full_r2": full_lat.get("r2"),
            "ncu_dram_mape_pct": stencil_lat.get("mean_dram_mape_pct"),
        },
        "ncu_informed": None,
    }

    if not rho_estimates or len(dual_points) < 2:
        return result

    rho_ncu = float(statistics.median(rho_estimates))
    calib_pts, heldout_pts = select_calibration_split(dual_points, max_calib=4)

    feats: List[Tuple[float, float, float]] = []
    targets: List[float] = []
    weights: List[float] = []
    for p in calib_pts:
        b = int(p["batch_size"])
        g = min(b, max(1, int(p["num_groups"])))
        seq_l = float(p["context_len"])
        d_ff = float(p["d_ff"])
        d_model = float(p["d_model"])
        page_bytes = 2.0 * (d_ff + d_model)
        b_unique = float(g) * seq_l * page_bytes
        b_logical = float(b) * seq_l * page_bytes
        b_reused = max(0.0, b_logical - b_unique)
        b_io = float(b) * (2.0 * d_ff + 4.0 * d_model)
        gb_dram = (b_unique + (1.0 - rho_ncu) * b_reused + b_io) / 1e9
        gb_l2 = (rho_ncu * b_reused) / 1e9
        y = float(p["actual_ms"])
        feats.append((1.0, gb_dram, gb_l2))
        targets.append(y)
        weights.append(1.0 / max(1e-6, y * y))

    c0, c1, c2, _loss = _fit_nonneg_linear(feats, targets, weights)
    bw_hbm = 1000.0 / max(1e-6, c1)
    bw_l2 = (1000.0 / c2) if c2 > 1e-6 else (4.0 * bw_hbm)
    bw_l2 = max(bw_hbm, min(bw_l2, 20.0 * bw_hbm))
    ncu_params = AnchorDualModelParams(
        bw_hbm_gbs=bw_hbm,
        bw_l2_gbs=bw_l2,
        rho_l2=rho_ncu,
        t_launch_ms=c0,
    )

    held_ev = evaluate_model_accuracy(ncu_params, heldout_pts)
    full_ev = evaluate_model_accuracy(ncu_params, dual_points)
    ncu_stencil = build_stencil_table2_error_comparison(ncu_records, ncu_params)

    result["ncu_informed"] = {
        "params": ncu_params.to_dict(),
        "rho_l2_ncu_samples": [round(r, 5) for r in rho_estimates],
        "heldout_mape_pct": held_ev["mape_pct"],
        "heldout_r2": held_ev["r2"],
        "full_mape_pct": full_ev["mape_pct"],
        "full_r2": full_ev["r2"],
        "ncu_dram_mape_pct": ncu_stencil["mean_dram_mape_pct"],
        "stencil_table2": ncu_stencil,
        "full_eval_rows": full_ev["rows"],
    }
    return result


# ---------------------------------------------------------------------------
# Artifact Discovery (Graceful for Partial Directories)
# ---------------------------------------------------------------------------


def discover_round4_artifacts(r4_root: Path) -> Dict[str, Any]:
    """Load all available Round 4 raw artifacts across `l4_gate`, `a100`, `g4`."""
    data: Dict[str, Any] = {
        "hw_model": {},
        "vllm_cal": {},
        "slo_nvml": {},
        "quality": {},
    }

    for gpu_key in ("l4_gate", "a100", "g4"):
        gdir = r4_root / gpu_key
        if not gdir.is_dir():
            continue

        # 1) hw_model
        hw_sum = _load_json(gdir / "hw_model" / "r4_hw_summary.json")
        hw_recs = _load_jsonl(gdir / "hw_model" / "r4_hw_records.jsonl")
        if hw_sum is not None:
            data["hw_model"][gpu_key] = {
                "summary": hw_sum,
                "records": hw_recs,
                "ncu_calibration": calibrate_ncu_informed_model(hw_sum, hw_recs),
            }

        # 2) vllm_cal (support both direct dir and nested subdirs like smoke_qwen3_4b / eager / cuda_graph)
        vllm_dir = gdir / "vllm_cal"
        if vllm_dir.is_dir():
            cal_pairs: List[Dict[str, Any]] = []
            vllm_meta: Dict[str, Any] = {}
            for sp in sorted(vllm_dir.rglob("r4_vllm_calibration_summary.json")):
                s = _load_json(sp)
                if not s:
                    continue
                if not vllm_meta:
                    vllm_meta = s.get("run_metadata") or {}
                for p in (s.get("calibration_summary") or {}).get("pairs") or []:
                    if p.get("both_collected"):
                        cal_pairs.append({**p, "_source": sp.parent.name})
            if cal_pairs:
                data["vllm_cal"][gpu_key] = {
                    "meta": vllm_meta,
                    "pairs": cal_pairs,
                }

        # 3) slo_nvml (support both flat dir like l4_gate/slo_nvml and per-trace subdirs like a100/slo_nvml/<trace>)
        slo_dir = gdir / "slo_nvml"
        if slo_dir.is_dir():
            slo_recs: List[Dict[str, Any]] = []
            timelines: List[Dict[str, Any]] = []
            for rp in sorted(slo_dir.rglob("r4_slo_records.jsonl")):
                slo_recs.extend(_load_jsonl(rp))
            for tp in sorted(slo_dir.rglob("r4_nvml_and_frag_timelines.jsonl.gz")):
                timelines.extend(_load_jsonl_gz(tp))
            if slo_recs:
                data["slo_nvml"][gpu_key] = {
                    "records": slo_recs,
                    "timelines": timelines,
                }

    # 4) quality across priority tiers: g4/quality_full > g4/quality_scout > l4_gate/quality_scout
    quality_search_order = [
        ("g4_full", r4_root / "g4" / "quality_full"),
        ("g4_scout", r4_root / "g4" / "quality_scout"),
        ("l4_scout", r4_root / "l4_gate" / "quality_scout"),
    ]
    for tier_label, qroot in quality_search_order:
        if not qroot.is_dir():
            continue
        for sp in sorted(qroot.rglob("r4_quality_summary.json")):
            qsum = _load_json(sp)
            if not qsum:
                continue
            qrecs = _load_jsonl(sp.parent / "r4_quality_records.jsonl")
            # Determine family from records or folder name
            fam = None
            for r in qrecs:
                if r.get("model_family"):
                    fam = str(r["model_family"])
                    break
            if not fam:
                fam = sp.parent.name
            # Keep highest-priority tier per family
            if fam not in data["quality"]:
                data["quality"][fam] = {
                    "tier": tier_label,
                    "summary": qsum,
                    "records": qrecs,
                    "source_dir": str(sp.parent.relative_to(r4_root)),
                }
        # Capture any OOM notes for honest reporting if family wasn't run on G4 yet
        for op in sorted(qroot.rglob("*oom_note*.json")):
            note = _load_json(op)
            if note:
                fam = op.parent.name
                if fam not in data["quality"]:
                    data["quality"][fam] = {
                        "tier": tier_label,
                        "oom_note": note,
                        "summary": None,
                        "records": [],
                    }

    return data


# ---------------------------------------------------------------------------
# Figure 1: Cross-Gen ncu Roofline / DRAM / Hard-Sparse / SMaT Ladder / Model
# ---------------------------------------------------------------------------


def plot_fig1_ncu_roofline_and_ladder(data: Dict[str, Any], out_dir: Path) -> Tuple[Path, Dict[str, Any]]:
    hw_map = data["hw_model"]
    gpus = [g for g in ("l4_gate", "a100", "g4") if g in hw_map]
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.6), constrained_layout=True)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    fig_stats: Dict[str, Any] = {"gpus_included": gpus}

    # --- Panel (a): Stencil Table 2 — Real ncu DRAM Bytes vs Model Predictions ---
    primary_gpu = "g4" if "g4" in hw_map else ("a100" if "a100" in hw_map else (gpus[0] if gpus else None))
    if primary_gpu:
        hw_info = hw_map[primary_gpu]
        ncu_cal = hw_info["ncu_calibration"]
        rows_lat = (hw_info["summary"].get("stencil_table2_ncu_vs_model") or {}).get("rows") or []
        rows_ncu = ((ncu_cal.get("ncu_informed") or {}).get("stencil_table2") or {}).get("rows") or []
        ncu_pred_by_name = {r["probe_name"]: r["pred_dram_bytes"] for r in rows_ncu}

        # Pick representative non-hard-sparse configs (or all collected)
        picked = [
            r
            for r in rows_lat
            if r.get("status") == "collected"
            and r.get("measured_dram_bytes") is not None
            and "hardsparse" not in str(r.get("probe_name", ""))
        ]
        if not picked:
            picked = [r for r in rows_lat if r.get("status") == "collected"]

        labels = []
        meas_mib = []
        lat_mib = []
        ncu_mib = []
        for r in picked[:7]:
            nm = str(r["probe_name"])
            short = (
                nm.replace("ncu_", "")
                .replace("t2_subpage_graph_", "T2-Graph\n")
                .replace("cow_pllm_", "CoW-pLLM\n")
                .replace("unshared_", "Unshared\n")
                .replace("shared_", "Shared\n")
                .replace("_", " ")
            )
            labels.append(short)
            meas_mib.append(float(r["measured_dram_bytes"]) / (1024.0 ** 2))
            lat_mib.append(float(r["pred_dram_bytes"]) / (1024.0 ** 2))
            np_b = ncu_pred_by_name.get(nm)
            ncu_mib.append((float(np_b) / (1024.0 ** 2)) if np_b is not None else float("nan"))

        x = np.arange(len(labels))
        w = 0.27
        ax_a.bar(x - w, meas_mib, width=w, color=C_BLUE, edgecolor="#222222", linewidth=0.5, label="Real ncu DRAM")
        ax_a.bar(x, lat_mib, width=w, color=C_AMBER, edgecolor="#222222", linewidth=0.5, alpha=0.9, label="Model (Latency-Only)")
        if any(not math.isnan(v) for v in ncu_mib):
            ax_a.bar(x + w, ncu_mib, width=w, color=C_GREEN, edgecolor="#222222", linewidth=0.5, alpha=0.9, label="Model (ncu-Calibrated ρ_L2)")

        for xi, mv in zip(x, meas_mib):
            ax_a.text(xi - w, mv + max(meas_mib) * 0.015, f"{mv:.0f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_BLUE)

        lat_mape = ncu_cal["latency_only"].get("ncu_dram_mape_pct")
        ncu_mape = (ncu_cal.get("ncu_informed") or {}).get("ncu_dram_mape_pct")
        subtitle = f"{GPU_META[primary_gpu]['short']}: Lat-only MAPE={lat_mape:.1f}%" if lat_mape is not None else ""
        if ncu_mape is not None:
            subtitle += f" → ncu-cal MAPE={ncu_mape:.1f}%"
        ax_a.set_xticks(x)
        ax_a.set_xticklabels(labels, fontsize=7.2)
        ax_a.set_ylabel("DRAM Traffic (MiB / launch)")
        ax_a.set_title(f"(a) Real ncu DRAM vs Analytical Model ({subtitle})")
        ax_a.legend(loc="upper right", frameon=True)
        _clean_ax(ax_a)
        fig_stats["panel_a_gpu"] = primary_gpu
        fig_stats["panel_a_lat_dram_mape"] = lat_mape
        fig_stats["panel_a_ncu_dram_mape"] = ncu_mape
    else:
        ax_a.text(0.5, 0.5, "No hw_model ncu artifacts", ha="center", va="center", transform=ax_a.transAxes)
        _clean_ax(ax_a)

    # --- Panel (b): Hard-Sparse Linear HBM Reduction & Cross-Gen L2 Hit Rate ---
    has_b_data = False
    for idx_g, gkey in enumerate(gpus):
        rows = (hw_map[gkey]["summary"].get("stencil_table2_ncu_vs_model") or {}).get("rows") or []
        hs_rows = [
            r
            for r in rows
            if r.get("status") == "collected"
            and ("hardsparse" in str(r.get("probe_name", "")) or (float(r.get("skip_ratio", 0.0)) > 0))
            and r.get("measured_dram_bytes") is not None
        ]
        # For L4 smoke which only has skip=0.0 (unshared) + skip=0.50, pair unshared skip=0 with skip=0.50
        if len(hs_rows) == 1:
            unsh = [
                r
                for r in rows
                if r.get("status") == "collected"
                and "unshared" in str(r.get("probe_name", ""))
                and r.get("batch_size") == hs_rows[0].get("batch_size")
                and r.get("context_len") == hs_rows[0].get("context_len")
            ]
            if unsh:
                hs_rows = [unsh[0]] + hs_rows
        hs_rows.sort(key=lambda r: float(r.get("skip_ratio", 0.0)))
        if len(hs_rows) >= 2:
            skips = [float(r.get("skip_ratio", 0.0)) * 100.0 for r in hs_rows]
            drams_mb = [float(r["measured_dram_bytes"]) / 1e6 for r in hs_rows]
            # Normalize to skip=0% so cross-gen L4/A100/G4 align cleanly on linear (1-skip) curve!
            base_mb = drams_mb[0]
            rel_pct = [100.0 * d / base_mb for d in drams_mb]
            ax_b.plot(
                skips,
                rel_pct,
                marker="o" if gkey == "a100" else ("s" if gkey == "g4" else "^"),
                linewidth=2.2,
                markersize=6.5,
                color=GPU_META[gkey]["color"],
                label=f"{GPU_META[gkey]['short']} real ncu (0%={base_mb:.0f} MB)",
            )
            for sx, ry, mb in zip(skips, rel_pct, drams_mb):
                if gkey == primary_gpu:
                    ax_b.annotate(
                        f"{mb:.0f} MB\n({ry:.1f}%)",
                        (sx, ry),
                        textcoords="offset points",
                        xytext=(6, 6),
                        fontsize=7.2,
                        color=GPU_META[gkey]["color"],
                        fontweight="bold",
                    )
            has_b_data = True

    if has_b_data:
        ideal_x = np.array([0.0, 25.0, 50.0, 75.0])
        ax_b.plot(ideal_x, 100.0 - ideal_x, linestyle=":", color=C_DARK, linewidth=1.3, label="Ideal linear (1 − skip)")
        # Annotate real shared-prefix L2 hit rate jump on primary GPU
        p_rows = (hw_map[primary_gpu]["summary"].get("stencil_table2_ncu_vs_model") or {}).get("rows") or []
        l2_notes = []
        for r in p_rows:
            if r.get("status") == "collected" and r.get("measured_l2_hit_pct") is not None:
                if "unshared_B8" in str(r["probe_name"]) or "shared_B8" in str(r["probe_name"]) or "shared_B16" in str(r["probe_name"]):
                    l2_notes.append(f"{str(r['probe_name']).replace('ncu_', '')}: L2={r['measured_l2_hit_pct']:.1f}%")
        if l2_notes:
            ax_b.text(
                0.03,
                0.06,
                f"Real {GPU_META[primary_gpu]['short']} ncu L2 hit:\n" + "\n".join(l2_notes[:3]),
                transform=ax_b.transAxes,
                fontsize=7.2,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#F7F9FB", edgecolor="#CCCCCC"),
            )
        ax_b.set_xlabel("Hard-Sparse Zero-Skip Ratio (%)")
        ax_b.set_ylabel("Measured ncu DRAM Traffic (% of Skip=0%)")
        ax_b.set_title("(b) Hard-Sparse Real ncu Linear DRAM Reduction & L2 Broadcast")
        ax_b.set_ylim(0, 115)
        ax_b.set_xlim(-5, 85)
        ax_b.legend(loc="upper right", frameon=True)
    else:
        ax_b.text(0.5, 0.5, "No Hard-Sparse ncu points", ha="center", va="center", transform=ax_b.transAxes)
    _clean_ax(ax_b)

    # --- Panel (c): 4-Stage Kernel Optimization Ladder (SMaT Fig. 2 style) ---
    stage_labels = ["S0: Naive\nPyTorch", "S1: +Triton\nSplit-T", "S2: +L2 Shared\nBroadcast", "S3: +Subpage\n2-Graph T2"]
    x_s = np.arange(4)
    n_g = max(1, len(gpus))
    bar_w = 0.72 / n_g
    for idx_g, gkey in enumerate(gpus):
        stages = (hw_map[gkey]["summary"].get("optimization_ladder") or {}).get("stages") or []
        if len(stages) < 4:
            continue
        meds = [float(s["median_ms"]) for s in stages[:4]]
        errs = [
            max(0.0, float(s.get("ci95_high_ms", s["median_ms"])) - float(s["median_ms"]))
            for s in stages[:4]
        ]
        tot_sp = (hw_map[gkey]["summary"].get("optimization_ladder") or {}).get("total_speedup_vs_stage0")
        offset = (idx_g - (n_g - 1) / 2.0) * bar_w
        bars = ax_c.bar(
            x_s + offset,
            meds,
            yerr=errs,
            capsize=2.5,
            width=bar_w * 0.92,
            color=GPU_META[gkey]["color"],
            edgecolor="#222222",
            linewidth=0.5,
            label=f"{GPU_META[gkey]['short']} (total {tot_sp:.2f}×)" if tot_sp else GPU_META[gkey]["short"],
        )
        for bi, (bar, mv, st) in enumerate(zip(bars, meds, stages[:4])):
            sp = st.get("speedup_vs_stage0")
            lbl = f"{mv:.2f}ms" if bi == 0 else f"{mv:.2f}\n({sp:.1f}×)"
            ax_c.text(
                bar.get_x() + bar.get_width() / 2.0,
                mv * 1.12,
                lbl,
                ha="center",
                va="bottom",
                fontsize=6.7,
                color=GPU_META[gkey]["color"],
                fontweight="bold" if bi == 3 else "normal",
            )
    ax_c.set_yscale("log")
    ax_c.set_xticks(x_s)
    ax_c.set_xticklabels(stage_labels, fontsize=7.8)
    ax_c.set_ylabel("Clean Timing Median Latency (ms, log)")
    ax_c.set_title("(c) 4-Stage Kernel Optimization Ladder (SMaT Fig. 2 Style)")
    ax_c.legend(loc="upper right", frameon=True)
    _clean_ax(ax_c)

    # --- Panel (d): Anchor-Dual Analytical Model Predicted vs Measured Latency ---
    all_vals: List[float] = []
    cal_summary_out: Dict[str, Any] = {}
    for gkey in gpus:
        hw_info = hw_map[gkey]
        ncu_cal = hw_info["ncu_calibration"]
        cal_summary_out[gkey] = {
            "latency_only": ncu_cal["latency_only"],
            "ncu_informed": {
                k: v for k, v in (ncu_cal.get("ncu_informed") or {}).items()
                if k not in {"stencil_table2", "full_eval_rows"}
            } if ncu_cal.get("ncu_informed") else None,
        }
        rows_eval = ((hw_info["summary"].get("anchor_dual_model") or {}).get("full_grid_eval") or {}).get("rows") or []
        if not rows_eval:
            continue
        acts = [float(r["actual_ms"]) for r in rows_eval]
        preds = [float(r["pred_ms"]) for r in rows_eval]
        all_vals.extend(acts)
        all_vals.extend(preds)
        ho = (hw_info["summary"].get("anchor_dual_model") or {}).get("heldout_eval") or {}
        ncu_inf = ncu_cal.get("ncu_informed") or {}
        lbl = f"{GPU_META[gkey]['short']} lat-fit: R²={ho.get('r2', 0):.3f}, MAPE={ho.get('mape_pct', 0):.1f}%"
        if ncu_inf.get("heldout_r2") is not None:
            lbl += f" | ncu-ρ={ncu_inf['params']['rho_l2']:.2f} R²={ncu_inf['heldout_r2']:.3f}"
        ax_d.scatter(
            acts,
            preds,
            s=36,
            alpha=0.88,
            color=GPU_META[gkey]["color"],
            edgecolors="#222222",
            linewidths=0.4,
            label=lbl,
        )

    if all_vals:
        lo = max(0.05, min(all_vals) * 0.75)
        hi = max(all_vals) * 1.15
        xs = np.linspace(lo, hi, 100)
        ax_d.plot(xs, xs, color=C_DARK, linewidth=1.2, linestyle="-", label="Ideal y = x")
        ax_d.fill_between(xs, xs * 0.90, xs * 1.10, color="#CCCCCC", alpha=0.28, label="±10% error band")
        ax_d.set_xscale("log")
        ax_d.set_yscale("log")
        ax_d.set_xlim(lo, hi)
        ax_d.set_ylim(lo, hi)
    ax_d.set_xlabel("Measured Clean-Timing Latency (ms, log)")
    ax_d.set_ylabel("Anchor–Dual Model Predicted Latency (ms, log)")
    ax_d.set_title("(d) Anchor–Dual Analytical Model Parity (Latency-Only & ncu-Calibrated)")
    ax_d.legend(loc="upper left", fontsize=6.8, frameon=True)
    _clean_ax(ax_d, grid_axis="both")

    fig.suptitle(
        "DualPage Round 4 — Real ncu Hardware Counters, Optimization Ladder & Anchor–Dual Model",
        fontsize=11.5,
        fontweight="bold",
    )
    out_path = out_dir / "fig1_r4_ncu_roofline_and_ladder.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    fig_stats["calibration_comparison"] = cal_summary_out
    return out_path, fig_stats


# ---------------------------------------------------------------------------
# Figure 2: Proton PC Sampling + 2D Phase Diagram + ±20% Robustness + vLLM
# ---------------------------------------------------------------------------


def plot_fig2_proton_phase_and_vllm(data: Dict[str, Any], out_dir: Path) -> Tuple[Path, Dict[str, Any]]:
    hw_map = data["hw_model"]
    vllm_map = data["vllm_cal"]
    gpus = [g for g in ("l4_gate", "a100", "g4") if g in hw_map]
    primary_gpu = "g4" if "g4" in hw_map else ("a100" if "a100" in hw_map else (gpus[0] if gpus else None))

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.6), constrained_layout=True)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    fig_stats: Dict[str, Any] = {}

    # --- Panel (a): Triton Proton PC Sampling Warp Stalls & CUPTI Overhead ---
    stall_cats: List[str] = []
    gpu_stall_pcts: Dict[str, Dict[str, float]] = {}
    overhead_notes: List[str] = []
    for gkey in gpus:
        ps = hw_map[gkey]["summary"].get("proton_summary") or {}
        eo = ps.get("cupti_eager_overhead_ratio")
        go = ps.get("cupti_cuda_graph_overhead_ratio")
        if eo is not None or go is not None:
            overhead_notes.append(
                f"{GPU_META[gkey]['short']} Proton CUPTI overhead: eager={eo:.3f}×"
                + (f", 2-Graph={go:.3f}×" if go is not None else "")
            )
        bd = ps.get("pcsampling_stall_breakdown") or {}
        if bd.get("valid") and bd.get("stall_pct"):
            gpu_stall_pcts[gkey] = bd["stall_pct"]
            for k in list(bd["stall_pct"].keys())[:5]:
                if k not in stall_cats:
                    stall_cats.append(k)

    if gpu_stall_pcts and stall_cats:
        top_cats = stall_cats[:5]
        short_cats = [c.replace("stalled_", "") for c in top_cats]
        y_pos = np.arange(len(gpu_stall_pcts))
        palette = [C_BLUE, C_VERMILION, C_AMBER, C_GREEN, C_PURPLE, C_GRAY]
        left = np.zeros(len(gpu_stall_pcts))
        g_order = list(gpu_stall_pcts.keys())
        for ci, (cat, scat) in enumerate(zip(top_cats, short_cats)):
            vals = np.array([gpu_stall_pcts[g].get(cat, 0.0) for g in g_order])
            ax_a.barh(y_pos, vals, left=left, height=0.52, color=palette[ci % len(palette)], edgecolor="#FFFFFF", linewidth=0.6, label=scat)
            for yi, (lv, v) in enumerate(zip(left, vals)):
                if v >= 9.0:
                    ax_a.text(lv + v / 2.0, yi, f"{v:.1f}%", ha="center", va="center", fontsize=7.5, color="white", fontweight="bold")
            left += vals
        other = np.maximum(0.0, 100.0 - left)
        if np.any(other > 0.5):
            ax_a.barh(y_pos, other, left=left, height=0.52, color="#B8B8B8", edgecolor="#FFFFFF", linewidth=0.6, label="other")
        ax_a.set_yticks(y_pos)
        ax_a.set_yticklabels([GPU_META[g]["short"] for g in g_order])
        ax_a.set_ylim(-0.5, len(g_order) + 0.45)
        ax_a.set_xlim(0, 102)
        ax_a.set_xlabel("Share of Stalled Warp Samples (%)")
        ax_a.set_title("(a) Triton Proton PC Sampling Stalls & Overhead Ratio")
        ax_a.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=3, fontsize=7.0, frameon=True)
        if overhead_notes:
            ax_a.text(
                0.02,
                0.97,
                "\n".join(overhead_notes),
                transform=ax_a.transAxes,
                va="top",
                fontsize=7.1,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#F7F9FB", edgecolor="#CCCCCC"),
            )
        fig_stats["proton_overheads"] = overhead_notes
    else:
        ax_a.text(0.5, 0.5, "No Proton PC sampling artifacts", ha="center", va="center", transform=ax_a.transAxes)
    _clean_ax(ax_a, grid_axis="x")

    # --- Panel (b): 2D Dual-State HBM Contention Phase Diagram (RACER Fig. 16 style) ---
    if primary_gpu:
        pd2 = hw_map[primary_gpu]["summary"].get("phase_diagram_2d") or {}
        cells = pd2.get("cells") or []
        if cells:
            bgs = sorted({round(float(c["shared_branch_factor"]), 2) for c in cells})
            lens = sorted({int(c["context_len"]) for c in cells})
            mat = np.full((len(lens), len(bgs)), np.nan)
            cell_lookup: Dict[Tuple[int, float], List[float]] = defaultdict(list)
            for c in cells:
                sp = c.get("speedup_dual_vs_primal")
                if sp is not None:
                    cell_lookup[(int(c["context_len"]), round(float(c["shared_branch_factor"]), 2))].append(float(sp))
            for ri, seq_l in enumerate(lens):
                for ci, bg in enumerate(bgs):
                    vals = cell_lookup.get((seq_l, bg))
                    if vals:
                        mat[ri, ci] = float(statistics.median(vals))

            im = ax_b.imshow(mat, aspect="auto", origin="lower", cmap="RdYlBu", vmin=0.3, vmax=2.0)
            cbar = fig.colorbar(im, ax=ax_b, fraction=0.046, pad=0.03)
            cbar.set_label("Dual Speedup vs CoW-pLLM (×)", fontsize=7.8)
            for ri in range(len(lens)):
                for ci in range(len(bgs)):
                    v = mat[ri, ci]
                    if not math.isnan(v):
                        regime = "Dual" if v >= 1.1 else ("Primal" if v <= 0.9 else "Hyb")
                        txt_col = "white" if (v < 0.65 or v > 1.55) else "#111111"
                        ax_b.text(ci, ri, f"{v:.2f}×\n{regime}", ha="center", va="center", fontsize=6.7, color=txt_col, fontweight="bold")
            ax_b.set_xticks(np.arange(len(bgs)))
            ax_b.set_xticklabels([f"{bg:g}" for bg in bgs])
            ax_b.set_yticks(np.arange(len(lens)))
            ax_b.set_yticklabels([f"{l // 1024}K" for l in lens])
            ax_b.set_xlabel("Shared Branch Factor $B_g = B / G$")
            ax_b.set_ylabel("Committed Context Length $L$")
            l_star = pd2.get("analytic_crossover_context_len")
            ax_b.set_title(
                f"(b) 2D Contention Phase Diagram ({GPU_META[primary_gpu]['short']}, $L^*={l_star:.0f}$ tok)"
                if l_star
                else f"(b) 2D Contention Phase Diagram ({GPU_META[primary_gpu]['short']})"
            )
            fig_stats["phase_diagram_gpu"] = primary_gpu
            fig_stats["phase_diagram_regimes"] = pd2.get("regime_counts")

    # --- Panel (c): ±20% Profiling Error Robustness (Hetis Fig. 16b style) ---
    ax_c2 = ax_c.twinx()
    plotted_rob = False
    for gkey in gpus:
        rob = hw_map[gkey]["summary"].get("profiling_error_robustness") or {}
        sweep = rob.get("perturbation_sweep") or []
        if not sweep:
            continue
        xs = [float(s["perturbation_pct"]) for s in sweep]
        accs = [float(s["decision_accuracy_pct"]) for s in sweep]
        degs = [float(s["mean_tpot_degradation_pct"]) for s in sweep]
        ax_c.plot(xs, accs, marker="o", linewidth=2.0, color=GPU_META[gkey]["color"], label=f"{GPU_META[gkey]['short']} Acc (%)")
        ax_c2.plot(xs, degs, marker="s", linestyle="--", linewidth=1.6, color=GPU_META[gkey]["color"], alpha=0.75, label=f"{GPU_META[gkey]['short']} TPOT Deg (%)")
        plotted_rob = True

    if plotted_rob:
        ax_c.set_xlabel("Injected Parameter Profiling Noise (%)")
        ax_c.set_ylabel("Cost-Aware Decision Accuracy (%)")
        ax_c2.set_ylabel("Mean TPOT Degradation vs Oracle (%)")
        ax_c.set_ylim(70, 105)
        ax_c2.set_ylim(-0.5, max(5.0, ax_c2.get_ylim()[1] * 1.2))
        ax_c.set_title("(c) ±20% Profiling Noise Robustness (Hetis Fig. 16b Style)")
        h1, l1 = ax_c.get_legend_handles_labels()
        h2, l2 = ax_c2.get_legend_handles_labels()
        ax_c.legend(h1 + h2, l1 + l2, loc="center", fontsize=7.2, ncol=2, frameon=True)
    else:
        ax_c.text(0.5, 0.5, "No robustness sweep data", ha="center", va="center", transform=ax_c.transAxes)
    ax_c.spines["top"].set_visible(False)
    ax_c2.spines["top"].set_visible(False)
    ax_c.grid(True, axis="y", alpha=0.28, linestyle="--")

    # --- Panel (d): Real Upstream vLLM vs DualPage Static Calibration (G0-1) ---
    vllm_gpus = [g for g in ("l4_gate", "a100", "g4") if g in vllm_map]
    if vllm_gpus:
        labels_d: List[str] = []
        vllm_vals: List[float] = []
        dp_vals: List[float] = []
        ratios_d: List[float] = []
        for gkey in vllm_gpus:
            pairs = vllm_map[gkey]["pairs"]
            # Sort cleanly by (exec_mode, prompt_len, batch_size)
            pairs_sorted = sorted(
                pairs,
                key=lambda p: (str(p.get("exec_mode", "")), int(p.get("prompt_len", 0)), int(p.get("batch_size", 0))),
            )
            # Limit per-GPU bars if many configs so chart stays crisp
            step = max(1, len(pairs_sorted) // 4) if len(pairs_sorted) > 5 else 1
            for p in pairs_sorted[::step][:5]:
                em = "Graph" if p.get("exec_mode") == "cuda_graph" else "Eager"
                lbl = f"{GPU_META[gkey]['short']}\n{em} L{int(p['prompt_len'])//1024}K B{p['batch_size']}"
                labels_d.append(lbl)
                vllm_vals.append(float(p["upstream_decode_tok_s"]))
                dp_vals.append(float(p["dp_decode_tok_s"]))
                ratios_d.append(float(p["vllm_to_dp_tok_s_ratio"]))

        xd = np.arange(len(labels_d))
        wd = 0.36
        ax_d.bar(xd - wd / 2, vllm_vals, width=wd, color=C_VERMILION, edgecolor="#222222", linewidth=0.5, label="Upstream vLLM (Real)")
        ax_d.bar(xd + wd / 2, dp_vals, width=wd, color=C_BLUE, edgecolor="#222222", linewidth=0.5, label="DualPage Static")
        for xi, vv, rat in zip(xd, vllm_vals, ratios_d):
            ax_d.text(xi, max(vv, dp_vals[xi]) * 1.04, f"{rat:.2f}×", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_DARK)
        ax_d.set_xticks(xd)
        ax_d.set_xticklabels(labels_d, fontsize=7.0)
        ax_d.set_ylabel("Decode Throughput (tok/s)")
        ax_d.set_ylim(0, max(vllm_vals + dp_vals) * 1.22)
        v_ver = ((vllm_map[vllm_gpus[-1]].get("meta") or {}).get("serving_engines") or {}).get("vllm", {}).get("version", "")
        ax_d.set_title(f"(d) Real Upstream vLLM {v_ver} vs DualPage Static (sglang: not_installed)")
        ax_d.legend(loc="upper left", frameon=True)
        fig_stats["vllm_gpus"] = vllm_gpus
        fig_stats["vllm_geomean_ratio"] = round(
            math.exp(sum(math.log(r) for r in ratios_d if r > 0) / max(1, len(ratios_d))), 4
        )
    else:
        ax_d.text(0.5, 0.5, "No vLLM calibration pairs", ha="center", va="center", transform=ax_d.transAxes)
    _clean_ax(ax_d)

    fig.suptitle(
        "DualPage Round 4 — Proton Stall Diagnostics, 2D Contention Phase, Noise Robustness & vLLM Calibration",
        fontsize=11.2,
        fontweight="bold",
    )
    out_path = out_dir / "fig2_r4_proton_phase_and_vllm.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path, fig_stats


# ---------------------------------------------------------------------------
# Figure 3: Multi-QPS SLO Goodput + Tokens/(GB·s) + HPC-R1 NVML Timeline + J/tok
# ---------------------------------------------------------------------------


def plot_fig3_slo_goodput_nvml_pareto(data: Dict[str, Any], out_dir: Path) -> Tuple[Path, Dict[str, Any]]:
    slo_map = data["slo_nvml"]
    primary_gpu = "g4" if "g4" in slo_map else ("a100" if "a100" in slo_map else ("l4_gate" if "l4_gate" in slo_map else None))

    fig = plt.figure(figsize=(14.2, 9.2), constrained_layout=True)
    outer = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.15])
    ax_a = fig.add_subplot(outer[0, 0])
    ax_b = fig.add_subplot(outer[0, 1])
    nvml_gs = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=outer[1, 0], hspace=0.14)
    ax_n1 = fig.add_subplot(nvml_gs[0])
    ax_n2 = fig.add_subplot(nvml_gs[1], sharex=ax_n1)
    ax_n3 = fig.add_subplot(nvml_gs[2], sharex=ax_n1)
    ax_d = fig.add_subplot(outer[1, 1])

    fig_stats: Dict[str, Any] = {"primary_gpu": primary_gpu}

    if not primary_gpu:
        for ax in (ax_a, ax_b, ax_n1, ax_d):
            ax.text(0.5, 0.5, "No SLO/NVML artifacts", ha="center", va="center", transform=ax.transAxes)
        out_path = out_dir / "fig3_r4_slo_goodput_nvml_pareto.png"
        fig.savefig(out_path, dpi=300)
        plt.close(fig)
        return out_path, fig_stats

    recs = slo_map[primary_gpu]["records"]
    clean_recs = [r for r in recs if r.get("measurement_mode") == "clean_timing" and r.get("status") == "collected"]
    hw_recs = [r for r in recs if r.get("measurement_mode") == "hw_counter" and r.get("status") == "collected"]

    # Determine whether SLO1 has any non-zero attainment; otherwise display SLO2 honestly (with explicit label!)
    has_slo1_nonzero = any(
        float(((r.get("slo_tiers") or {}).get("SLO1") or {}).get("joint_slo_attainment_p95", 0.0)) > 0.0
        for r in clean_recs
    )
    tier_key = "SLO1" if has_slo1_nonzero else "SLO2"
    fig_stats["slo_tier_plotted"] = tier_key

    # --- Panel (a): Multi-QPS Joint TTFT + P95 TPOT SLO Attainment ---
    # Prefer sharegpt (or code_agent if richer QPS) on primary GPU
    traces_avail = sorted({str(r.get("trace")) for r in clean_recs if r.get("trace")})
    focus_trace = "sharegpt" if "sharegpt" in traces_avail else (traces_avail[0] if traces_avail else None)
    if focus_trace:
        by_base: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
        for r in clean_recs:
            if r.get("trace") != focus_trace:
                continue
            bname = str(r.get("baseline"))
            qps = float(r.get("target_qps", 0.0))
            att = float(((r.get("slo_tiers") or {}).get(tier_key) or {}).get("joint_slo_attainment_p95", 0.0)) * 100.0
            by_base[bname].append((qps, att))

        for bname, (blbl, bcol, bmk, bls) in BASELINE_STYLE.items():
            pts = sorted(by_base.get(bname, []), key=lambda x: x[0])
            if not pts:
                continue
            ax_a.plot([p[0] for p in pts], [p[1] for p in pts], marker=bmk, linestyle=bls, linewidth=2.0, markersize=5.5, color=bcol, label=blbl)
        ax_a.axhline(90.0, color="#C0392B", linestyle=":", linewidth=1.3, label="90% SLO Goodput threshold")
        slo_meta = (((clean_recs[0].get("slo_tiers") or {}).get(tier_key)) or {})
        ttft_slo = slo_meta.get("ttft_slo_ms", 1000)
        tpot_slo = slo_meta.get("tpot_slo_ms", 100)
        ax_a.set_xlabel("Target Arrival Rate (QPS)")
        ax_a.set_ylabel(f"Joint {tier_key} P95 Attainment (%)")
        ax_a.set_ylim(-4, 108)
        ax_a.set_title(
            f"(a) Joint {tier_key} P95 SLO Curve ({GPU_META[primary_gpu]['short']} · {TRACE_LABELS.get(focus_trace, focus_trace)}, "
            f"TTFT≤{ttft_slo:.0f}ms, P95≤{tpot_slo:.0f}ms)"
        )
        ax_a.legend(loc="best", fontsize=7.0, ncol=2, frameon=True)
    _clean_ax(ax_a)

    # --- Panel (b): Memory Efficiency Tokens/(GB·s) across Real Traces (at QPS=1.0 or median QPS) ---
    traces_ordered = [t for t in ("sharegpt", "azure_conv", "azure_code", "code_agent") if t in traces_avail]
    if traces_ordered:
        # Choose QPS=1.0 if present across traces, else median available QPS
        qps_vals = sorted({float(r.get("target_qps", 0.0)) for r in clean_recs})
        target_q = 1.0 if 1.0 in qps_vals else qps_vals[len(qps_vals) // 2]
        plot_bases = [b for b in ("dualpage_cost_aware", "dualpage_autopromo", "dualpage_always_dual", "cow_pllm_fp32", "static_qwen3") if any(r.get("baseline") == b for r in clean_recs)]
        xt = np.arange(len(traces_ordered))
        wb = 0.78 / max(1, len(plot_bases))
        lookup_tgb: Dict[Tuple[str, str], float] = {}
        for r in clean_recs:
            if abs(float(r.get("target_qps", 0.0)) - target_q) < 1e-6:
                val = r.get("tokens_per_gb_s")
                if val is not None:
                    lookup_tgb[(str(r["trace"]), str(r["baseline"]))] = float(val)
        for bi, bname in enumerate(plot_bases):
            blbl, bcol, _bmk, _bls = BASELINE_STYLE[bname]
            vals = [lookup_tgb.get((tr, bname), 0.0) for tr in traces_ordered]
            off = (bi - (len(plot_bases) - 1) / 2.0) * wb
            bars = ax_b.bar(xt + off, vals, width=wb * 0.92, color=bcol, edgecolor="#222222", linewidth=0.45, label=blbl)
            if bname == "dualpage_cost_aware":
                for bar, v, tr in zip(bars, vals, traces_ordered):
                    cow_v = lookup_tgb.get((tr, "cow_pllm_fp32"), 0.0)
                    gain = f"\n+{100.0 * (v - cow_v) / cow_v:.0f}%" if cow_v > 0 else ""
                    ax_b.text(bar.get_x() + bar.get_width() / 2.0, v + 0.08, f"{v:.2f}{gain}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=C_BLUE)
        ax_b.set_xticks(xt)
        ax_b.set_xticklabels([TRACE_LABELS.get(t, t) for t in traces_ordered])
        ax_b.set_ylabel("Memory Efficiency — Tokens / (GB·s)")
        ax_b.set_title(f"(b) Memory-Normalized Throughput Across Real Traces ({GPU_META[primary_gpu]['short']}, QPS={target_q:g})")
        ax_b.legend(loc="upper left", fontsize=6.9, ncol=2, frameon=True)
    _clean_ax(ax_b)

    # --- Panel (c): HPC-R1 Style 3-Row Real NVML Timeline (SM%, Power W, VRAM%) ---
    timelines = slo_map[primary_gpu]["timelines"]
    chosen_tl = None
    for pref_base in ("dualpage_cost_aware", "dualpage_autopromo"):
        for tl in timelines:
            if tl.get("measurement_mode") == "hw_counter" and tl.get("baseline") == pref_base and tl.get("nvml_timeline"):
                chosen_tl = tl
                break
        if chosen_tl is not None:
            break
    if chosen_tl is None:
        chosen_tl = next((tl for tl in timelines if tl.get("measurement_mode") == "hw_counter" and tl.get("nvml_timeline")), None)

    if chosen_tl is not None:
        pts_nvml = chosen_tl["nvml_timeline"]
        ts = np.array([float(p["elapsed_s"]) for p in pts_nvml])
        sms = np.array([float(p["sm_util_pct"]) if p.get("sm_util_pct") is not None else np.nan for p in pts_nvml])
        pws = np.array([float(p["power_w"]) if p.get("power_w") is not None else np.nan for p in pts_nvml])
        vrs = np.array([float(p["vram_pct"]) if p.get("vram_pct") is not None else np.nan for p in pts_nvml])

        ax_n1.plot(ts, sms, color=C_BLUE, linewidth=1.2)
        ax_n1.fill_between(ts, 0, sms, color=C_BLUE, alpha=0.14)
        ax_n1.set_ylabel("SM (%)")
        ax_n1.set_ylim(0, 108)
        ax_n1.set_title(
            f"(c) Real NVML Telemetry Timeline ({GPU_META[primary_gpu]['short']} · "
            f"{TRACE_LABELS.get(chosen_tl.get('trace', ''), chosen_tl.get('trace', ''))} · {chosen_tl.get('baseline')}, QPS={chosen_tl.get('target_qps')})",
            fontsize=9.2,
        )

        ax_n2.plot(ts, pws, color=C_VERMILION, linewidth=1.2)
        ax_n2.fill_between(ts, np.nanmin(pws) * 0.9, pws, color=C_VERMILION, alpha=0.14)
        ax_n2.set_ylabel("Power (W)")

        ax_n3.plot(ts, vrs, color=C_GREEN, linewidth=1.3)
        ax_n3.set_ylabel("VRAM (%)")
        ax_n3.set_xlabel("Wall-Clock Elapsed Time (s)")

        # Overlay physical event markers (downsampled so spikes remain legible)
        ev_colors = {
            "prefill_spike": "#D55E00",
            "dual_to_primal_promo": "#0072B2",
            "speculative_rollback": "#CC79A7",
            "hbm_ceiling": "#C0392B",
        }
        markers = chosen_tl.get("event_markers") or []
        seen_tags = set()
        for idx_m, ev in enumerate(markers):
            tag = str(ev.get("event_tag", ""))
            et = float(ev.get("elapsed_s", -1.0))
            if et < 0:
                continue
            # Plot all promo/rollback/ceiling events, thin dense prefill_spike to max 10 vertical ticks
            if tag == "prefill_spike" and idx_m % max(1, len(markers) // 10) != 0:
                continue
            col = ev_colors.get(tag, C_GRAY)
            lbl = tag if tag not in seen_tags else None
            seen_tags.add(tag)
            ax_n1.axvline(et, color=col, linestyle=":", linewidth=0.9, alpha=0.65, label=lbl)
            ax_n2.axvline(et, color=col, linestyle=":", linewidth=0.9, alpha=0.65)
            ax_n3.axvline(et, color=col, linestyle=":", linewidth=0.9, alpha=0.65)
        if seen_tags:
            ax_n1.legend(loc="upper right", fontsize=6.6, ncol=2, frameon=True)
        for axn in (ax_n1, ax_n2, ax_n3):
            _clean_ax(axn)
        plt.setp(ax_n1.get_xticklabels(), visible=False)
        plt.setp(ax_n2.get_xticklabels(), visible=False)
        fig_stats["nvml_timeline_samples"] = len(pts_nvml)
        fig_stats["nvml_timeline_events"] = len(markers)
    else:
        ax_n1.text(0.5, 0.5, "No NVML timeline samples", ha="center", va="center", transform=ax_n1.transAxes)
        for axn in (ax_n1, ax_n2, ax_n3):
            _clean_ax(axn)

    # --- Panel (d): Real NVML Energy per Token (J/tok) & Overhead Ratio ---
    if hw_recs:
        hw_traces = [t for t in ("sharegpt", "azure_conv", "azure_code", "code_agent") if any(r.get("trace") == t for r in hw_recs)]
        hw_bases = [b for b in ("dualpage_cost_aware", "dualpage_autopromo", "dualpage_always_dual", "cow_pllm_fp32", "static_qwen3") if any(r.get("baseline") == b for r in hw_recs)]
        lookup_j: Dict[Tuple[str, str], float] = {}
        overheads: List[float] = []
        for r in hw_recs:
            jpt = r.get("j_per_tok")
            if jpt is not None:
                lookup_j[(str(r["trace"]), str(r["baseline"]))] = float(jpt)
            ov = r.get("nvml_overhead_ratio_wall")
            if ov is not None and float(ov) > 0:
                overheads.append(float(ov))

        xd = np.arange(len(hw_traces))
        wd = 0.78 / max(1, len(hw_bases))
        for bi, bname in enumerate(hw_bases):
            blbl, bcol, _bmk, _bls = BASELINE_STYLE[bname]
            vals = [lookup_j.get((tr, bname), 0.0) for tr in hw_traces]
            off = (bi - (len(hw_bases) - 1) / 2.0) * wd
            bars = ax_d.bar(xd + off, vals, width=wd * 0.92, color=bcol, edgecolor="#222222", linewidth=0.45, label=blbl)
            if bname == "dualpage_cost_aware":
                for bar, v, tr in zip(bars, vals, hw_traces):
                    ad_v = lookup_j.get((tr, "dualpage_always_dual"), 0.0)
                    sav = f"\n−{100.0 * (ad_v - v) / ad_v:.0f}%" if ad_v > 0 and ad_v > v else ""
                    ax_d.text(bar.get_x() + bar.get_width() / 2.0, v + 0.04, f"{v:.2f}{sav}", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=C_BLUE)
        ax_d.set_xticks(xd)
        ax_d.set_xticklabels([TRACE_LABELS.get(t, t) for t in hw_traces])
        ax_d.set_ylabel("Hardware Energy per Token (J/tok, lower is better)")
        max_j = max(lookup_j.values()) if lookup_j else 2.5
        ax_d.set_ylim(0, max_j * 1.32)
        ov_str = f"NVML overhead {min(overheads):.3f}–{max(overheads):.3f}×" if overheads else ""
        ax_d.set_title(f"(d) Real NVML Energy Efficiency (J/tok · {ov_str})")
        ax_d.legend(loc="upper right", fontsize=6.9, ncol=2, frameon=True)
        fig_stats["nvml_overhead_range"] = [round(min(overheads), 4), round(max(overheads), 4)] if overheads else None
    else:
        ax_d.text(0.5, 0.5, "No NVML J/tok records", ha="center", va="center", transform=ax_d.transAxes)
    _clean_ax(ax_d)

    fig.suptitle(
        f"DualPage Round 4 — Joint Tail-Latency SLO Goodput, Memory Efficiency & Real NVML Energy ({GPU_META[primary_gpu]['label']})",
        fontsize=11.3,
        fontweight="bold",
    )
    out_path = out_dir / "fig3_r4_slo_goodput_nvml_pareto.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path, fig_stats


# ---------------------------------------------------------------------------
# Figure 4: 3-Family Streaming PPL, LongBench-v2, Hard Fork QA & Parity Audit
# ---------------------------------------------------------------------------


def plot_fig4_multifamily_ttt_quality(data: Dict[str, Any], out_dir: Path) -> Tuple[Path, Dict[str, Any]]:
    qmap = data["quality"]
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.2), constrained_layout=True)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    fams_present = [f for f in ("qwen3_4b_ttt", "llama8b_nhs", "mistral7b_nhs") if f in qmap and qmap[f].get("summary")]
    fig_stats: Dict[str, Any] = {
        "families_with_data": fams_present,
        "tiers": {f: qmap[f]["tier"] for f in fams_present},
    }

    # --- Panel (a): Streaming Cross-Domain Per-Chunk NLL Curve (TIDE Fig. 11 style) ---
    var_style = {
        "static": ("Static (No TTT)", C_GRAY, "--", "x"),
        "official_ttt": ("Official Dense TTT", C_VERMILION, "-", "s"),
        "dualpage": ("DualPage (Ours)", C_BLUE, ":", "o"),
    }
    plotted_a = False
    max_chunks = 0
    for fi, fam in enumerate(fams_present):
        recs = qmap[fam]["records"]
        by_var_chunks: Dict[str, List[List[float]]] = defaultdict(list)
        for r in recs:
            if r.get("benchmark") == "domain_shift_ppl" and r.get("chunk_nlls"):
                by_var_chunks[str(r["variant"])].append([float(x) for x in r["chunk_nlls"]])
        if not by_var_chunks:
            continue
        for var in ("static", "official_ttt", "dualpage"):
            curves = by_var_chunks.get(var)
            if not curves:
                continue
            min_len = min(len(c) for c in curves)
            max_chunks = max(max_chunks, min_len)
            arr = np.array([c[:min_len] for c in curves], dtype=float)
            mean_curve = arr.mean(axis=0)
            xs = np.arange(1, min_len + 1)
            vlbl, vcol, vls, vmk = var_style[var]
            prefix = f"{FAMILY_LABELS.get(fam, fam)} " if len(fams_present) > 1 else ""
            ax_a.plot(xs, mean_curve, linestyle=vls, marker=vmk, markersize=5.0, linewidth=2.0, color=vcol, alpha=0.92 - 0.12 * fi, label=f"{prefix}{vlbl}")
            plotted_a = True
    if plotted_a:
        if max_chunks > 0:
            step = max(1, max_chunks // 8)
            ax_a.set_xticks(list(range(1, max_chunks + 1, step)))
        ax_a.set_xlabel("Streaming Context Chunk Index (1K tok / chunk)")
        ax_a.set_ylabel("Mean Cross-Domain Chunk NLL (lower is better)")
        ax_a.set_title("(a) Streaming Cross-Domain Adaptation Curve (TIDE Fig. 11 Style)")
        ax_a.legend(loc="best", fontsize=7.0, frameon=True)
    else:
        ax_a.text(0.5, 0.5, "Pending G4 multi-family domain_shift_ppl", ha="center", va="center", transform=ax_a.transAxes)
    _clean_ax(ax_a)

    # --- Panel (b): LongBench-v2 Hard Long-Context Accuracy (with 95% CIs) ---
    if fams_present:
        xf = np.arange(len(fams_present))
        wf = 0.25
        for vi, (var, vlbl, vcol) in enumerate([("static", "Static", C_GRAY), ("official_ttt", "Official TTT", C_VERMILION), ("dualpage", "DualPage (Ours)", C_BLUE)]):
            vals = []
            for fam in fams_present:
                lb = (qmap[fam]["summary"].get("benchmark_summaries") or {}).get("longbench_v2") or {}
                m = (lb.get("mean_score_by_variant") or {}).get(var)
                vals.append(float(m) * 100.0 if m is not None else 0.0)
            bars = ax_b.bar(xf + (vi - 1) * wf, vals, width=wf * 0.92, color=vcol, edgecolor="#222222", linewidth=0.5, label=vlbl)
            for bar, v in zip(bars, vals):
                ax_b.text(bar.get_x() + bar.get_width() / 2.0, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2)
        xlbls = []
        for fam in fams_present:
            lb = (qmap[fam]["summary"].get("benchmark_summaries") or {}).get("longbench_v2") or {}
            n_it = lb.get("num_items", 0)
            pval = (lb.get("mcnemar_dp_vs_static") or {}).get("p_value")
            p_txt = f", p={pval:.2g}" if pval is not None else ""
            xlbls.append(f"{FAMILY_LABELS.get(fam, fam)}\n({qmap[fam]['tier']}, n={n_it}{p_txt})")
        ax_b.set_xticks(xf)
        ax_b.set_xticklabels(xlbls, fontsize=7.6)
        ax_b.set_ylabel("LongBench-v2 Accuracy (%)")
        ax_b.set_ylim(0, 112)
        ax_b.set_title("(b) LongBench-v2 Hard Long-Context Accuracy")
        ax_b.legend(loc="upper right", frameon=True)
    else:
        ax_b.text(0.5, 0.5, "Pending G4 LongBench-v2 results", ha="center", va="center", transform=ax_b.transAxes)
    _clean_ax(ax_b)

    # --- Panel (c): Hard Fork QA Accuracy & Cross-Talk Rate ---
    if fams_present:
        xf = np.arange(len(fams_present))
        wf = 0.22
        variants_c = [
            ("dualpage", "DualPage Acc", C_BLUE),
            ("official_ttt", "Official TTT Acc", C_VERMILION),
            ("prefix_only_ttt", "Prefix-Only Acc", C_AMBER),
            ("static", "Static Acc", C_GRAY),
        ]
        for vi, (var, vlbl, vcol) in enumerate(variants_c):
            vals = []
            for fam in fams_present:
                hf = (qmap[fam]["summary"].get("benchmark_summaries") or {}).get("hard_fork_qa") or {}
                v = (hf.get("mean_acc_by_variant") or {}).get(var)
                vals.append(float(v) * 100.0 if v is not None else 0.0)
            off = (vi - 1.5) * wf
            ax_c.bar(xf + off, vals, width=wf * 0.9, color=vcol, edgecolor="#222222", linewidth=0.45, label=vlbl)
        # Annotate exact cross-talk rate per family
        for fi, fam in enumerate(fams_present):
            hf = (qmap[fam]["summary"].get("benchmark_summaries") or {}).get("hard_fork_qa") or {}
            ct = hf.get("dualpage_crosstalk_rate")
            if ct is not None:
                ax_c.text(fi, 104, f"DualPage cross-talk: {float(ct) * 100:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_GREEN)
        ax_c.set_xticks(xf)
        ax_c.set_xticklabels([f"{FAMILY_LABELS.get(f, f)}\n({qmap[f]['tier']})" for f in fams_present], fontsize=7.8)
        ax_c.set_ylabel("Hard Fork QA Exact-Match Accuracy (%)")
        ax_c.set_ylim(0, 118)
        ax_c.set_title("(c) Hard Fork QA Accuracy & Zero Branch Cross-Talk Audit")
        ax_c.legend(loc="lower right", fontsize=7.0, ncol=2, frameon=True)
    else:
        ax_c.text(0.5, 0.5, "Pending G4 hard_fork_qa results", ha="center", va="center", transform=ax_c.transAxes)
    _clean_ax(ax_c)

    # --- Panel (d): DualPage vs Official Dense TTT Exact Parity Audit ---
    if fams_present:
        xf = np.arange(len(fams_present))
        max_dnll = []
        logit_cos = []
        d_cos = []
        tok_match = []
        for fam in fams_present:
            ps = qmap[fam]["summary"].get("parity_summary") or {}
            max_dnll.append(float(ps.get("max_abs_delta_nll") or 0.0))
            logit_cos.append(float(ps.get("logit_cosine") or 0.0) * 100.0)
            d_cos.append(float(ps.get("delta_cosine") or 0.0) * 100.0)
            tok_match.append(float(ps.get("token_match_rate") or 0.0) * 100.0)

        wd = 0.24
        ax_d.bar(xf - wd, tok_match, width=wd * 0.92, color=C_BLUE, edgecolor="#222222", linewidth=0.5, label="Greedy Token Match (%)")
        ax_d.bar(xf, logit_cos, width=wd * 0.92, color=C_GREEN, edgecolor="#222222", linewidth=0.5, label="Logit Cosine (%)")
        ax_d.bar(xf + wd, d_cos, width=wd * 0.92, color=C_SKY, edgecolor="#222222", linewidth=0.5, label="TTT Δ-Shift Cosine (%)")
        for xi, dn, tm, lc in zip(xf, max_dnll, tok_match, logit_cos):
            ax_d.text(xi, max(tm, lc) + 1.8, f"max|ΔNLL|={dn:.4f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_DARK)

        # Honest note for any family pending G4 (placed cleanly in top headroom)
        pending_notes = []
        for fam in ("qwen3_4b_ttt", "llama8b_nhs", "mistral7b_nhs"):
            if fam not in fams_present:
                oom_note = (qmap.get(fam) or {}).get("oom_note")
                if oom_note:
                    pending_notes.append(f"{FAMILY_LABELS[fam]}: L4 22GB VRAM ceiling → queued for G4 95GB")
                else:
                    pending_notes.append(f"{FAMILY_LABELS[fam]}: pending G4 Wave 3")
        if pending_notes:
            ax_d.text(
                0.02,
                0.97,
                "\n".join(pending_notes),
                transform=ax_d.transAxes,
                va="top",
                fontsize=7.0,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF8E7", edgecolor="#E69F00"),
            )
            ax_d.set_ylim(0, 134)
        else:
            ax_d.set_ylim(0, 122)
        ax_d.set_xticks(xf)
        ax_d.set_xticklabels([f"{FAMILY_LABELS.get(f, f)}\n({qmap[f]['tier']})" for f in fams_present], fontsize=7.8)
        ax_d.set_ylabel("Parity Score (%)")
        ax_d.set_title("(d) DualPage vs Official Dense TTT Exact Parity Audit")
        ax_d.legend(loc="lower right", fontsize=7.0, frameon=True)
    else:
        ax_d.text(0.5, 0.5, "Pending G4 multi-family parity audit", ha="center", va="center", transform=ax_d.transAxes)
    _clean_ax(ax_d)

    fig.suptitle(
        "DualPage Round 4 — Multi-Family Real-Weight TTT Quality, Fork Isolation & Exact Parity",
        fontsize=11.3,
        fontweight="bold",
    )
    out_path = out_dir / "fig4_r4_multifamily_ttt_quality.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path, fig_stats


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate 4 publication-grade 300 DPI Round 4 figures from raw JSON/JSONL artifacts."
    )
    parser.add_argument(
        "--results-root",
        type=str,
        default=str(DEFAULT_R4_ROOT),
        help="Path to Round 4 results root containing l4_gate/, a100/, g4/.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="/tmp/r4_figs_preview",
        help="Output directory for 300 DPI PNG figures (never commit PNGs to business branch).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    setup_style()

    r4_root = Path(args.results_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = discover_round4_artifacts(r4_root)
    p1, s1 = plot_fig1_ncu_roofline_and_ladder(data, out_dir)
    p2, s2 = plot_fig2_proton_phase_and_vllm(data, out_dir)
    p3, s3 = plot_fig3_slo_goodput_nvml_pareto(data, out_dir)
    p4, s4 = plot_fig4_multifamily_ttt_quality(data, out_dir)

    summary = {
        "results_root": str(r4_root),
        "out_dir": str(out_dir),
        "figures": {
            "fig1": {"path": str(p1), "bytes": p1.stat().st_size, "stats": s1},
            "fig2": {"path": str(p2), "bytes": p2.stat().st_size, "stats": s2},
            "fig3": {"path": str(p3), "bytes": p3.stat().st_size, "stats": s3},
            "fig4": {"path": str(p4), "bytes": p4.stat().st_size, "stats": s4},
        },
    }
    summary_path = out_dir / "r4_plot_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
