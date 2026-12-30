#!/usr/bin/env python3
"""Generate publication-grade 300 DPI figures for DualPage Round 5 Ablations.

Reads 100% verbatim data directly from Round 5 JSON/JSONL artifacts under
`--r5-root` (default: `results/round5/{a100,g4,l4_gate,l4}/`). Zero hardcoded numbers.

Supports both unified GPU layouts (`{a1_breakdown,a2_guards,a3_noise,a4_stage3_fix}/`) and
Wave 1 `l4_gate/` layouts (`{a1,a2_w5,a2_sg,a3,a4}/`).

Outputs:
  - `fig10_r5_ablations_3panel.{pdf,png}`: double-column 3-panel `figure*`
      (a) A1 E2E decode-step 5-component breakdown (A100 & G4, Eager vs CUDA Graph)
      (b) A2 3-Guard & policy ablation (Peak VRAM, J/tok, white-box guard counts)
      (c) A3 near-boundary +/-5..40% non-cancelling noise regret + live alpha sensitivity
  - Standalone high-res PNGs for visual review & Chinese technical report:
      `r5_a1_breakdown.png`, `r5_a2_guards.png`, `r5_a3_noise.png`, `r5_a4_ladder.png`
  - `r5_plot_summary.json`: machine-readable summary of all plotted values.

Usage:
    python3 experiments/plot_r5_figures.py \
        --r5-root results/round5 \
        --out-dir /tmp/r5_pr_figs
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
DUALPAGE_ROOT = SCRIPT_DIR.parent
DEFAULT_R5_ROOT = DUALPAGE_ROOT / "results" / "round5"
DEFAULT_R6_ROOT = DUALPAGE_ROOT / "results" / "round6_remediation"

for _p in (str(SCRIPT_DIR), str(DUALPAGE_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from r6_remediation_eval import (  # noqa: E402
    assert_homogeneous_plot_records,
    validate_r6_l1_record,
)

# Okabe-Ito colorblind-safe publication palette (consistent with gen_paper_figures.py & plot_r4_figures.py)
C_BLUE = "#0072B2"
C_SKY = "#56B4E9"
C_VERMILION = "#D55E00"
C_AMBER = "#E69F00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_GRAY = "#6B7280"
C_DARK = "#222222"
C_RED = "#CC3311"

BUCKET_STYLE: List[Tuple[str, str, str]] = [
    ("attention_ms", "Attn Core (SDPA/Flash)", C_BLUE),
    ("base_mlp_ms", "Linear GEMM + MLP", C_GREEN),
    ("flash_dual_ttt_ms", "FlashDualTTT (Ours)", C_VERMILION),
    ("embed_norm_lmhead_ms", "Norm / RoPE / Embed", C_AMBER),
    ("other_gpu_ms", "Other GPU", C_PURPLE),
    ("host_python_dispatch_ms", "Host Launch / Bubble", C_GRAY),
]

FORBIDDEN_A1_PROFILER_BACKENDS = frozenset({"cuda_events_5bucket"})

POLICY_LABELS: Dict[str, str] = {
    "dp_ca_full": "DP-CA\n(Full)",
    "dp_ca_skirental": "DP-CA\n(72ch)",
    "dp_ca_oracle": "Oracle\n(72ch)",
    "dp_ca_wo_b1": "w/o B1\n(72ch)",
    "dp_ca_wo_b2": "w/o B2\n(72ch)",
    "dp_ca_wo_crossover": "w/o\nCross.",
    "dp_ca_wo_vram": "w/o\nVRAM",
    "dp_ca_wo_amort": "w/o\nAmort.",
    "dualpage_fixed_k2": "Fixed-\nK2",
    "fixed_k2": "Fixed-\nK2",
    "dualpage_always_dual": "Always-\nDual",
    "dualpage_autopromo": "Auto-\nPromo",
    "cow_pllm_fp32": "CoW-\npLLM",
}

POLICY_COLORS: Dict[str, str] = {
    "dp_ca_full": C_BLUE,
    "dp_ca_skirental": C_VERMILION,
    "dp_ca_oracle": C_SKY,
    "dp_ca_wo_b1": C_AMBER,
    "dp_ca_wo_b2": C_RED,
    "dp_ca_wo_crossover": C_SKY,
    "dp_ca_wo_vram": C_VERMILION,
    "dp_ca_wo_amort": C_AMBER,
    "dualpage_fixed_k2": C_PURPLE,
    "fixed_k2": C_PURPLE,
    "dualpage_always_dual": C_GRAY,
    "dualpage_autopromo": C_GREEN,
    "cow_pllm_fp32": C_BLUE,
}

GPU_DISPLAY: Dict[str, str] = {
    "a100": "A100-40GB",
    "g4": "RTX PRO 6000 Blackwell",
    "l4": "L4-22GB",
    "l4_gate": "L4-22GB",
}

GPU_SHORT: Dict[str, str] = {
    "a100": "A100",
    "g4": "RTX PRO 6000",
    "l4": "L4",
    "l4_gate": "L4",
}


def setup_style() -> None:
    """Configure ACM sigconf publication styling at 300 DPI."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.6,
            "axes.titlesize": 8.4,
            "axes.titleweight": "bold",
            "axes.labelsize": 7.6,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.75,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.2,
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
        ax.grid(True, axis=grid_axis, zorder=0)
        ax.set_axisbelow(True)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.is_file():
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


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _has_r5_artifacts(d: Path) -> bool:
    part_dirs = (
        "a1_breakdown",
        "a2_guards",
        "a3_noise",
        "a4_stage3_fix",
        "a1",
        "a2_w5",
        "a2_sg",
        "a3",
        "a4",
    )
    return any((d / sub).is_dir() for sub in part_dirs)


def discover_gpu_dirs(r5_root: Path) -> Dict[str, Path]:
    """Discover GPU artifact directories under `r5_root` (supports unified & l4_gate layouts)."""
    found: Dict[str, Path] = {}
    if not r5_root.exists():
        return found
    if _has_r5_artifacts(r5_root):
        meta = _read_json(r5_root / "r5_run_metadata.json")
        tag = str(meta.get("gpu_tag", r5_root.name)).lower() if meta else r5_root.name.lower()
        found[tag] = r5_root
        return found
    for sub in sorted(r5_root.iterdir()):
        if not sub.is_dir():
            continue
        if _has_r5_artifacts(sub):
            meta = _read_json(sub / "r5_run_metadata.json")
            if meta is None:
                for cand in ("a1/r5_run_metadata.json", "a4/r5_run_metadata.json"):
                    meta = _read_json(sub / cand)
                    if meta:
                        break
            tag = str(meta.get("gpu_tag", sub.name)).lower() if meta else sub.name.lower()
            if tag not in found or sub.name in ("a100", "g4"):
                found[tag] = sub
    return found


def _load_first_jsonl(gdir: Path, rel_paths: Sequence[str]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for rp in rel_paths:
        p = gdir / rp
        if p.is_file():
            rows.extend(_read_jsonl(p))
    return rows


def _load_first_json(gdir: Path, rel_paths: Sequence[str]) -> Dict[str, Any]:
    for rp in rel_paths:
        d = _read_json(gdir / rp)
        if d is not None:
            return d
    return {}


def load_r5_bundle(r5_root: Path) -> Dict[str, Dict[str, Any]]:
    """Load all available Round 5 artifacts per GPU tag strictly from disk."""
    gpu_dirs = discover_gpu_dirs(r5_root)
    bundle: Dict[str, Dict[str, Any]] = {}
    for tag, gdir in gpu_dirs.items():
        bundle[tag] = {
            "dir": str(gdir),
            "meta": _load_first_json(gdir, ("r5_run_metadata.json", "a1/r5_run_metadata.json", "a4/r5_run_metadata.json")),
            "a1_records": _load_first_jsonl(gdir, ("a1_breakdown/r5_a1_records.jsonl", "a1/r5_a1_records.jsonl")),
            "a2_records": _load_first_jsonl(
                gdir,
                (
                    "a2_guards/r5_a2_records.jsonl",
                    "a2_w5/r5_a2_records.jsonl",
                    "a2_sg/r5_a2_records.jsonl",
                ),
            ),
            "a3_records": _load_first_jsonl(gdir, ("a3_noise/r5_a3_records.jsonl", "a3/r5_a3_records.jsonl")),
            "a3_summary": _load_first_json(gdir, ("a3_noise/r5_a3_summary.json", "a3/r5_a3_summary.json")),
            "a4_records": _load_first_jsonl(gdir, ("a4_stage3_fix/r5_a4_records.jsonl", "a4/r5_a4_records.jsonl")),
            "a4_summary": _load_first_json(gdir, ("a4_stage3_fix/r5_a4_summary.json", "a4/r5_a4_summary.json")),
        }
    return bundle


def _pick_primary_gpu(bundle: Dict[str, Dict[str, Any]], key: str) -> Optional[str]:
    order = ["a100", "g4", "l4", "l4_gate"] + [k for k in bundle if k not in ("a100", "g4", "l4", "l4_gate")]
    for tag in order:
        if tag in bundle and bundle[tag].get(key):
            return tag
    return None


def _draw_empty_panel(ax: plt.Axes, title: str, msg: str) -> None:
    ax.set_title(title)
    ax.text(0.5, 0.5, msg, ha="center", va="center", fontsize=7.8, color=C_GRAY, transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])
    _clean_ax(ax, grid_axis="")


# ---------------------------------------------------------------------------
# A1: E2E 36L Decode-Step 5-Component Breakdown
# ---------------------------------------------------------------------------


def _select_a1_bars_for_panel(bundle: Dict[str, Dict[str, Any]], *, compact: bool) -> List[Dict[str, Any]]:
    """Select clean cross-GPU representative A1 `component_profile` rows."""
    gpu_order = [t for t in ("a100", "g4") if t in bundle and bundle[t].get("a1_records")]
    if not gpu_order:
        gpu_order = [t for t in ("l4", "l4_gate") if t in bundle and bundle[t].get("a1_records")]
    if not gpu_order:
        gpu_order = [t for t in bundle if bundle[t].get("a1_records")]

    rows: List[Dict[str, Any]] = []
    # Compact Fig 10(a): per GPU show B8_L4K_G1 Eager, B8_L4K_G1 CG, B32_L8K_G1 CG (6 bars total)
    targets_compact = [
        (8, 4096, 1, "eager"),
        (8, 4096, 1, "cuda_graph"),
        (32, 8192, 1, "cuda_graph"),
    ]
    targets_full = [
        (1, 4096, 1, "eager"),
        (1, 4096, 1, "cuda_graph"),
        (8, 4096, 1, "eager"),
        (8, 4096, 1, "cuda_graph"),
        (8, 4096, 8, "cuda_graph"),
        (16, 8192, 1, "cuda_graph"),
        (32, 8192, 1, "cuda_graph"),
    ]
    targets = targets_compact if compact else targets_full

    for tag in gpu_order:
        profs = [
            r
            for r in bundle[tag]["a1_records"]
            if r.get("measurement_mode") == "component_profile" and r.get("status") == "collected"
        ]
        if not profs:
            continue
        by_spec = {
            (int(r["batch_size"]), int(r["context_len"]), int(r["num_groups"]), str(r["exec_mode"])): r
            for r in profs
        }
        matched: List[Dict[str, Any]] = []
        for spec in targets:
            if spec in by_spec:
                rc = dict(by_spec[spec])
                rc["_gpu_tag"] = tag
                matched.append(rc)
        if not matched:
            # Fallback for smoke/synthetic datasets
            fallback = sorted(
                profs,
                key=lambda r: (int(r.get("batch_size", 0)), int(r.get("context_len", 0)), 0 if r.get("exec_mode") == "eager" else 1),
                reverse=True,
            )[: (3 if compact else 6)]
            for r in fallback:
                rc = dict(r)
                rc["_gpu_tag"] = tag
                matched.append(rc)
        rows.extend(matched)
    return rows


def validate_a1_plot_records(rows: Sequence[Dict[str, Any]]) -> Dict[str, str]:
    """Fail-closed Plot-Time Instrument & Taxonomy Homogeneity Gate for A1 stacked bars.

    Raises `ValueError` if any plotted A1 panel:
      - contains legacy `cuda_events_5bucket` records,
      - is missing `profiler_backend`, `bucket_taxonomy`, or `bar_height_basis`, or
      - mixes multiple `profiler_backend`, `bucket_taxonomy`, or `bar_height_basis` values.
    """
    if not rows:
        return {}

    backends = set()
    taxonomies = set()
    bases = set()
    for idx, r in enumerate(rows):
        rk = r.get("record_key") or f"row[{idx}]"
        pb = r.get("profiler_backend")
        bt = r.get("bucket_taxonomy")
        bhb = r.get("bar_height_basis")
        if not pb or not isinstance(pb, str):
            raise ValueError(f"A1 plot gate failed on {rk}: missing profiler_backend")
        if pb in FORBIDDEN_A1_PROFILER_BACKENDS:
            raise ValueError(
                f"A1 plot gate failed on {rk}: forbidden legacy profiler_backend={pb!r} "
                f"(contiguous stream CUDA events swallow host bubbles and cannot be plotted alongside CUPTI)"
            )
        if not bt or not isinstance(bt, str):
            raise ValueError(f"A1 plot gate failed on {rk}: missing bucket_taxonomy")
        if not bhb or not isinstance(bhb, str):
            raise ValueError(f"A1 plot gate failed on {rk}: missing bar_height_basis")
        backends.add(pb)
        taxonomies.add(bt)
        bases.add(bhb)

    if len(backends) > 1:
        raise ValueError(
            f"A1 plot gate failed: mixed profiler_backend values in single panel: {sorted(backends)}"
        )
    if len(taxonomies) > 1:
        raise ValueError(
            f"A1 plot gate failed: mixed bucket_taxonomy values in single panel: {sorted(taxonomies)}"
        )
    if len(bases) > 1:
        raise ValueError(
            f"A1 plot gate failed: mixed bar_height_basis values in single panel: {sorted(bases)}"
        )

    return {
        "profiler_backend": next(iter(backends)),
        "bucket_taxonomy": next(iter(taxonomies)),
        "bar_height_basis": next(iter(bases)),
    }


def draw_a1_panel(ax: plt.Axes, bundle: Dict[str, Dict[str, Any]], *, compact: bool = False) -> Dict[str, Any]:
    rows = _select_a1_bars_for_panel(bundle, compact=compact)
    title = "(a) 36-Layer Decode Breakdown" if compact else "36-Layer Qwen3-4B Decode-Step 5-Component Breakdown (Unified CUPTI)"
    if not rows:
        _draw_empty_panel(ax, title, "No A1 component_profile data")
        return {"plotted_bars": 0}

    # Fail-closed homogeneity gate: never render mixed profiler backends or legacy CUDA events
    provenance = validate_a1_plot_records(rows)

    tags_seq = [r["_gpu_tag"] for r in rows]
    if compact and len(tags_seq) > 1:
        pos_list: List[float] = []
        cur = 0.0
        for i, tg in enumerate(tags_seq):
            if i > 0 and tg != tags_seq[i - 1]:
                cur += 0.55
            pos_list.append(cur)
            cur += 1.28
        x = np.array(pos_list, dtype=float)
    else:
        x = np.arange(len(rows), dtype=float)
    bottoms = np.zeros(len(rows), dtype=float)
    labels: List[str] = []
    for r in rows:
        b = int(r["batch_size"])
        l_k = int(r["context_len"]) // 1024
        g = int(r["num_groups"])
        em = "Eager" if r.get("exec_mode") == "eager" else "Graph"
        if compact:
            labels.append(f"B={b}\n{em}")
        else:
            l_str = f"{l_k}K" if l_k >= 1 else str(r["context_len"])
            labels.append(f"B={b}, L={l_str}\nG={g}, {em}")

    plotted_buckets = 0
    for b_key, b_label, b_color in BUCKET_STYLE:
        vals = np.array([max(0.0, float(r.get(b_key, 0.0) or 0.0)) for r in rows], dtype=float)
        if np.all(vals <= 1e-9):
            continue
        ax.bar(
            x,
            vals,
            bottom=bottoms,
            width=0.68 if compact else 0.58,
            label=b_label,
            color=b_color,
            edgecolor="white",
            linewidth=0.45,
            zorder=3,
        )
        bottoms += vals
        plotted_buckets += 1

    ymax = float(max(bottoms)) if len(bottoms) else 1.0
    for i, r in enumerate(rows):
        tot = float(bottoms[i])
        ttt_ms = float(r.get("flash_dual_ttt_ms", 0.0) or 0.0)
        ttt_pct = 100.0 * ttt_ms / max(1e-6, tot)
        ax.text(
            float(x[i]),
            tot + 0.02 * ymax,
            f"{tot:.1f}\n({ttt_pct:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=5.05 if compact else 6.4,
            color=C_DARK,
        )

    # Vertical separator between A100 and RTX PRO 6000 if both are present
    for i in range(1, len(tags_seq)):
        if tags_seq[i] != tags_seq[i - 1]:
            ax.axvline(0.5 * (float(x[i - 1]) + float(x[i])), color="#999999", linestyle=":", linewidth=0.9, zorder=2)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=4.65 if compact else 6.4, linespacing=1.05)
    if tags_seq:
        # Place clean centered GPU group headers below the 2-line bar ticks (zero overlap)
        start = 0
        for i in range(1, len(tags_seq) + 1):
            if i == len(tags_seq) or tags_seq[i] != tags_seq[start]:
                center = 0.5 * (float(x[start]) + float(x[i - 1]))
                g_hdr = GPU_SHORT.get(tags_seq[start], tags_seq[start].upper()) if compact else GPU_DISPLAY.get(tags_seq[start], tags_seq[start].upper())
                ax.text(
                    center,
                    -0.19 if compact else -0.15,
                    g_hdr,
                    ha="center",
                    va="top",
                    transform=ax.get_xaxis_transform(),
                    fontsize=5.8 if compact else 7.6,
                    fontweight="bold",
                    color=C_DARK,
                )
                start = i
    ax.set_ylabel("Step Latency (ms)")
    ax.set_title(title, fontsize=7.1 if compact else 8.6)
    ax.set_ylim(0, ymax * (1.70 if compact else 1.34))
    if compact:
        ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.50, 1.00) if compact else None,
        ncol=2 if compact else (3 if plotted_buckets == 6 else max(1, min(5, plotted_buckets))),
        frameon=True,
        handlelength=0.8 if compact else 1.0,
        handletextpad=0.30 if compact else 0.45,
        columnspacing=0.40 if compact else 0.75,
        labelspacing=0.22 if compact else 0.3,
        borderpad=0.20 if compact else 0.3,
        fontsize=4.55 if compact else 6.4,
    )
    _clean_ax(ax, grid_axis="y")
    return {
        "plotted_bars": len(rows),
        "profiler_backend": provenance["profiler_backend"],
        "bucket_taxonomy": provenance["bucket_taxonomy"],
        "bar_height_basis": provenance["bar_height_basis"],
        "bars": [
            {
                "gpu": r["_gpu_tag"],
                "B": r.get("batch_size"),
                "L": r.get("context_len"),
                "G": r.get("num_groups"),
                "exec_mode": r.get("exec_mode"),
                "wall_total_ms": r.get("wall_total_ms"),
                "flash_dual_ttt_ms": r.get("flash_dual_ttt_ms"),
                "host_python_dispatch_ms": r.get("host_python_dispatch_ms"),
            }
            for r in rows
        ],
    }


# ---------------------------------------------------------------------------
# A2: 3-Guard & Policy Serving Ablation
# ---------------------------------------------------------------------------


def _aggregate_a2_by_policy(records: Sequence[Dict[str, Any]], workload: str) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str]]:
    by_pol: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    nvml_by_pol: Dict[str, Dict[str, Any]] = {}
    fail_notes: Dict[str, str] = {}
    for r in records:
        if r.get("workload") != workload:
            continue
        pol = str(r.get("policy", ""))
        if r.get("status") != "collected":
            if r.get("measurement_mode") == "clean_timing":
                if r.get("status") == "oom":
                    fail_notes[pol] = "OOM"
                elif "DualPagePool exhausted" in str(r.get("error_detail", "")):
                    fail_notes[pol] = "Pool\nExh."
            continue
        if r.get("measurement_mode") == "clean_timing":
            by_pol[pol].append(r)
        elif r.get("measurement_mode") == "hw_counter":
            nvml_by_pol[pol] = r

    agg: Dict[str, Dict[str, Any]] = {}
    for pol, rows in by_pol.items():
        def _avg(k: str) -> float:
            vals = [float(x[k]) for x in rows if x.get(k) is not None]
            return statistics.mean(vals) if vals else 0.0

        nv = nvml_by_pol.get(pol, {})
        agg[pol] = {
            "n_seeds": len(rows),
            "tpot_p95_ms": round(_avg("tpot_p95_ms"), 3),
            "tpot_p50_ms": round(_avg("tpot_p50_ms"), 3),
            "ttft_p95_ms": round(_avg("ttft_p95_ms"), 3),
            "peak_vram_gib": round(_avg("peak_vram_gib"), 3),
            "max_live_vram_util_frac": round(_avg("max_live_vram_util_frac"), 4),
            "slo1_goodput_p95_req_s": round(_avg("slo1_goodput_p95_req_s"), 4),
            "tokens_per_gb_s": round(_avg("tokens_per_gb_s"), 4),
            "promotions": round(_avg("promotions"), 2),
            "crossover_guard_blocks": round(_avg("crossover_guard_blocks"), 1),
            "vram_guard_blocks": round(_avg("vram_guard_blocks"), 1),
            "amort_guard_blocks": round(_avg("amort_guard_blocks"), 1),
            "controller_decision_us_per_step": round(_avg("controller_decision_us_per_step"), 3),
            "controller_metadata_bytes": int(round(_avg("controller_metadata_bytes"))),
            "j_per_tok": nv.get("j_per_tok"),
            "nvml_overhead_ratio_wall": nv.get("nvml_overhead_ratio_wall"),
            "fail_note": fail_notes.get(pol),
        }
    return agg, fail_notes


def draw_a2_panel(
    ax: plt.Axes,
    bundle: Dict[str, Dict[str, Any]],
    *,
    workload: str = "w5_guard_stress",
    compact: bool = False,
) -> Dict[str, Any]:
    tag = _pick_primary_gpu(bundle, "a2_records")
    title = (
        "(b) 3-Guard Ablation (A100)"
        if compact
        else f"A2: {workload.replace('_', ' ')} ({GPU_DISPLAY.get(tag or '', '')})"
    )
    if tag is None:
        _draw_empty_panel(ax, title, "No A2 guard ablation data")
        return {"plotted_policies": 0}

    agg, fail_notes = _aggregate_a2_by_policy(bundle[tag]["a2_records"], workload)
    if not agg:
        alt = "sharegpt_guard_openloop" if workload == "w5_guard_stress" else "w5_guard_stress"
        agg, fail_notes = _aggregate_a2_by_policy(bundle[tag]["a2_records"], alt)
        workload = alt
    if not agg:
        _draw_empty_panel(ax, title, "No collected A2 rows")
        return {"plotted_policies": 0}

    pol_order = [
        p
        for p in (
            "dp_ca_full",
            "dp_ca_wo_crossover",
            "dp_ca_wo_vram",
            "dp_ca_wo_amort",
            "dualpage_fixed_k2",
            "dualpage_autopromo",
            "dualpage_always_dual",
            "cow_pllm_fp32",
        )
        if p in agg
    ]
    x = np.arange(len(pol_order))
    vrams = [agg[p]["peak_vram_gib"] for p in pol_order]
    j_toks = [agg[p]["j_per_tok"] for p in pol_order]
    colors = [POLICY_COLORS.get(p, C_GRAY) for p in pol_order]

    # Plot Peak VRAM (GiB) bars — directly reveals Guard 2/3 & Fixed-K2 memory blowup & CoW-pLLM OOM
    has_real_vram = max(vrams) > 0.5
    bar_vals = vrams if has_real_vram else [agg[p]["tpot_p95_ms"] for p in pol_order]
    y_label = "Peak VRAM (GiB)" if has_real_vram else "P95 TPOT (ms)"

    bars = ax.bar(x, bar_vals, width=0.58, color=colors, edgecolor="#222222", linewidth=0.5, zorder=3)
    for i, p in enumerate(pol_order):
        if fail_notes.get(p) == "OOM":
            bars[i].set_hatch("///")
    ax.set_xticks(x)
    ax.set_xticklabels([POLICY_LABELS.get(p, p) for p in pol_order], fontsize=5.9 if compact else 7.0)
    ax.set_ylabel(y_label, color=C_DARK)

    vmin, vmax = min(bar_vals), max(bar_vals)
    if has_real_vram:
        y_lo = max(0.0, math.floor(vmin - 2.0))
        y_hi = vmax + max(2.2, (vmax - y_lo) * 0.42)
        ax.set_ylim(y_lo, y_hi)
    else:
        ax.set_ylim(0, vmax * 1.32 if vmax > 0 else 1.0)
    _clean_ax(ax, grid_axis="y")

    # Annotate exact values + promotions / OOM marker
    for i, (b_obj, p) in enumerate(zip(bars, pol_order)):
        val = bar_vals[i]
        fn = fail_notes.get(p)
        prom = agg[p]["promotions"]
        if fn == "OOM":
            lbl = f"{val:.1f}\n(OOM*)"
        elif has_real_vram:
            lbl = f"{val:.2f}" if compact else f"{val:.2f}\n(p={prom:.0f})"
        else:
            lbl = f"{val:.1f}"
        ax.text(
            b_obj.get_x() + b_obj.get_width() / 2.0,
            val + (0.025 * (ax.get_ylim()[1] - ax.get_ylim()[0])),
            lbl,
            ha="center",
            va="bottom",
            fontsize=5.6 if compact else 6.6,
            color="#B91C1C" if fn == "OOM" else C_DARK,
            fontweight="bold" if (p == "dp_ca_full" or fn == "OOM") else "normal",
        )

    # Secondary axis: NVML J/tok scaled into lower bar band so diamonds never collide with bar-top text
    valid_j = [(i, float(v)) for i, v in enumerate(j_toks) if v is not None]
    if valid_j:
        ax2 = ax.twinx()
        jx = [iv[0] for iv in valid_j]
        jy = [iv[1] for iv in valid_j]
        ax2.plot(
            jx,
            jy,
            color=C_DARK,
            marker="D",
            markersize=3.6,
            linewidth=1.15,
            linestyle="--",
            label="NVML J/tok",
            zorder=5,
        )
        ax2.set_ylabel("Energy (J/tok)", color=C_DARK)
        ax2.spines["top"].set_visible(False)
        jmin, jmax = min(jy), max(jy)
        jspan = max(0.05, jmax - jmin)
        # Map J/tok markers cleanly into the lower ~10%..42% vertical band (below bar-top annotations)
        ax2.set_ylim(max(0.0, jmin - 0.35 * jspan), jmax + 1.95 * jspan)
        ax2.legend(
            loc="upper right",
            frameon=True,
            fontsize=5.5 if compact else 6.5,
            handlelength=1.4,
            borderpad=0.25,
        )

    if "dp_ca_full" in agg and has_real_vram:
        ca = agg["dp_ca_full"]
        note_txt = (
            f"G1={ca['crossover_guard_blocks']:.0f}, G2={ca['vram_guard_blocks']:.0f}, "
            f"G3={ca['amort_guard_blocks']:.0f}\n{ca['controller_decision_us_per_step']:.2f} µs/step"
            if compact
            else (
                f"DP-CA blocks: G1={ca['crossover_guard_blocks']:.0f}, "
                f"G2={ca['vram_guard_blocks']:.0f}, G3={ca['amort_guard_blocks']:.0f} | "
                f"{ca['controller_decision_us_per_step']:.2f} µs/step"
            )
        )
        ax.text(
            0.02,
            0.97,
            note_txt,
            ha="left",
            va="top",
            transform=ax.transAxes,
            fontsize=5.3 if compact else 6.4,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#F8FAFC", edgecolor="#CBD5E1", alpha=0.94),
        )

    ax.set_title(title)
    return {"gpu": tag, "workload": workload, "policies": {p: agg[p] for p in pol_order}}


# ---------------------------------------------------------------------------
# A3: Near-Boundary Non-Cancelling ±5-40% Noise Regret + Live Alpha Sweep
# ---------------------------------------------------------------------------


def _extract_a3_for_gpu(gdata: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    noise_eval = (gdata.get("a3_summary") or {}).get("a3a_noise_eval", {})
    if not noise_eval or not noise_eval.get("noise_sweep"):
        for r in gdata.get("a3_records", []):
            if r.get("record_key") == "a3a_noise_sweep_summary":
                noise_eval = r
                break
    alpha_rows = sorted(
        [
            r
            for r in gdata.get("a3_records", [])
            if str(r.get("record_key", "")).startswith("a3b_alpha_") and r.get("status") == "collected"
        ],
        key=lambda r: float(r.get("cost_aware_alpha", 1.0)),
    )
    return noise_eval, alpha_rows


def draw_a3_panel(ax: plt.Axes, bundle: Dict[str, Dict[str, Any]], *, compact: bool = False) -> Dict[str, Any]:
    gpu_tags = [t for t in ("a100", "g4") if t in bundle and bundle[t].get("a3_records")]
    if not gpu_tags:
        p = _pick_primary_gpu(bundle, "a3_records")
        gpu_tags = [p] if p else []

    title = (
        "(c) ±5–40% Noise Regret (A100 & RTX PRO 6000)"
        if compact
        else "A3a: Non-Cancelling 4-Param ±5–40% Noise Regret"
    )
    if not gpu_tags:
        _draw_empty_panel(ax, title, "No A3 noise data")
        return {"plotted": False}

    gpu_style = {
        "a100": (C_BLUE, "o", "A100"),
        "g4": (C_VERMILION, "s", "RTX PRO 6000"),
        "l4": (C_SKY, "^", "L4"),
        "l4_gate": (C_SKY, "^", "L4"),
    }

    lines = []
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    all_reg: List[float] = []
    all_acc: List[float] = []
    out_meta: Dict[str, Any] = {"gpus": {}}
    xs_ref: List[float] = []

    for tag in gpu_tags:
        ne, a_rows = _extract_a3_for_gpu(bundle[tag])
        sweep = ne.get("noise_sweep", [])
        if not sweep:
            continue
        xs = [float(s["noise_pct"]) for s in sweep]
        xs_ref = xs
        x_pos = np.arange(len(xs), dtype=float)
        mean_reg = [float(s["mean_tpot_regret_pct"]) for s in sweep]
        p95_reg = [float(s["p95_tpot_regret_pct"]) for s in sweep]
        acc = [float(s["decision_accuracy_pct"]) for s in sweep]
        col, mk, lbl = gpu_style.get(tag, (C_BLUE, "o", tag.upper()))
        all_reg.extend(mean_reg if compact else p95_reg)
        all_acc.extend(acc)

        l_m = ax.plot(x_pos, mean_reg, color=col, marker=mk, linewidth=1.5, markersize=4.2, label=f"{lbl} Mean Reg.")
        lines.extend(l_m)
        if not compact:
            l_p = ax.plot(
                x_pos,
                p95_reg,
                color=col,
                marker=mk,
                linewidth=1.0,
                linestyle="--",
                markersize=3.4,
                alpha=0.72,
                label=f"{lbl} P95 Reg.",
            )
            lines.extend(l_p)
        l_a = ax2.plot(
            x_pos,
            acc,
            color=col,
            marker="^" if mk != "^" else "d",
            linewidth=1.1,
            linestyle=":",
            markersize=3.5,
            alpha=0.85,
            label=f"{lbl} Acc.",
        )
        lines.extend(l_a)
        out_meta["gpus"][tag] = {
            "oracle_dual_frac": ne.get("oracle_dual_frac"),
            "straddles_crossover": ne.get("straddles_crossover"),
            "noise_sweep": sweep,
            "alpha_rows": [
                {
                    "alpha": r.get("cost_aware_alpha"),
                    "tpot_p95_ms": r.get("tpot_p95_ms"),
                    "peak_vram_gib": r.get("peak_vram_gib"),
                    "promotions": r.get("promotions"),
                }
                for r in a_rows
            ],
        }

    if not xs_ref:
        _draw_empty_panel(ax, title, "No A3a noise sweep rows")
        return {"plotted": False}

    x_ticks = np.arange(len(xs_ref), dtype=float)
    ax.set_xlabel("Profiling Parameter Noise (±%)")
    ax.set_ylabel("TPOT Regret vs Oracle (%)")
    ax.set_xticks(x_ticks)
    ax.set_xticklabels([f"±{int(v)}%" if v > 0 else "0%" for v in xs_ref])
    ax.set_ylim(0, max(2.2, max(all_reg) * 1.38))
    _clean_ax(ax, grid_axis="y")

    ax2.set_ylabel("Decision Acc. (%)", color=C_DARK)
    ax2.set_ylim(max(50.0, min(all_acc) - 8.5), 103.5)

    ax.legend(
        lines,
        [ln.get_label() for ln in lines],
        loc="upper left",
        ncol=2 if len(lines) >= 4 else 1,
        frameon=True,
        handlelength=1.1 if compact else 1.4,
        handletextpad=0.35 if compact else 0.5,
        columnspacing=0.45 if compact else 0.6,
        borderpad=0.25 if compact else 0.3,
        fontsize=4.9 if compact else 6.4,
    )

    # Compact oracle-straddle summary placed in clean open white space
    prim = gpu_tags[0]
    prim_info = out_meta["gpus"][prim]
    note_parts = []
    for tag in gpu_tags:
        odf = out_meta["gpus"][tag].get("oracle_dual_frac")
        if odf is not None:
            note_parts.append(f"{GPU_SHORT.get(tag, tag.upper())} D={float(odf)*100:.0f}%")
    if note_parts:
        bx, by, bha, bva = (0.98, 0.04, "right", "bottom") if compact else (0.03, 0.72, "left", "top")
        ax.text(
            bx,
            by,
            "Oracle: " + ", ".join(note_parts),
            ha=bha,
            va=bva,
            transform=ax.transAxes,
            fontsize=5.5 if compact else 6.5,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#CCCCCC", alpha=0.92),
        )
    ax.set_title(title)

    # Preserve top-level keys expected by summary/tests
    out_meta["gpu"] = prim
    out_meta["oracle_dual_frac"] = prim_info.get("oracle_dual_frac")
    out_meta["straddles_crossover"] = prim_info.get("straddles_crossover")
    out_meta["noise_sweep"] = prim_info.get("noise_sweep")
    out_meta["alpha_rows"] = prim_info.get("alpha_rows")
    return out_meta


# ---------------------------------------------------------------------------
# A4: Standalone 4-Stage P_phys=128 Kernel Ladder + 3-GPU T1 vs 2-Graph T2
# ---------------------------------------------------------------------------


def draw_a4_standalone(out_path: Path, bundle: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Generate standalone high-res PNG for A4 4-Stage Kernel Ladder (A100 & G4) + 3-GPU T1/T2 comparison."""
    ladder_gpus = [t for t in ("a100", "g4") if t in bundle and bundle[t].get("a4_records")]
    if not ladder_gpus:
        p = _pick_primary_gpu(bundle, "a4_records")
        ladder_gpus = [p] if p else []

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.7), constrained_layout=True)
    if not ladder_gpus:
        _draw_empty_panel(ax1, "A4: 4-Stage Kernel Ladder (P_phys=128)", "No A4 data yet")
        _draw_empty_panel(ax2, "A4: 1-Graph T1 vs 2-Graph T2 vs 1-Graph T2", "No A4 data yet")
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return {"plotted": False}

    stage_label_map = {
        0: "S0\nNaive PyTorch",
        1: "S1\n+Triton Split-T",
        2: "S2\n+L2 Broadcast",
        3: "S3\n+Subpage128\n+2-Graph T2",
    }
    gpu_colors = {"a100": C_BLUE, "g4": C_VERMILION, "l4": C_SKY, "l4_gate": C_SKY}

    # Left: grouped 4-stage ladder (log scale)
    all_stage_idxs: List[int] = []
    stages_by_gpu: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for tag in ladder_gpus:
        srows = [
            r
            for r in bundle[tag]["a4_records"]
            if r.get("stage_idx") is not None and r.get("status") == "collected"
        ]
        if srows:
            stages_by_gpu[tag] = {int(r["stage_idx"]): r for r in srows}
            for idx in stages_by_gpu[tag]:
                if idx not in all_stage_idxs:
                    all_stage_idxs.append(idx)
    all_stage_idxs.sort()

    if all_stage_idxs and stages_by_gpu:
        x = np.arange(len(all_stage_idxs))
        n_g = len(stages_by_gpu)
        width = 0.64 / max(1, n_g)
        for gi, (tag, smap) in enumerate(stages_by_gpu.items()):
            offs = (gi - (n_g - 1) / 2.0) * width
            meds = [float(smap[i]["median_ms"]) if i in smap else 0.0 for i in all_stage_idxs]
            bars = ax1.bar(
                x + offs,
                meds,
                width=width * 0.92,
                color=gpu_colors.get(tag, C_BLUE),
                edgecolor=C_DARK,
                linewidth=0.55,
                label=f"{GPU_DISPLAY.get(tag, tag.upper())} (B=8, L=8K)",
                zorder=3,
            )
            for b_obj, idx in zip(bars, all_stage_idxs):
                if idx not in smap:
                    continue
                m = float(smap[idx]["median_ms"])
                sp = smap[idx].get("speedup_vs_s0")
                txt = f"{m:.2f}\n({sp:.1f}×)" if sp else f"{m:.2f}"
                ax1.text(
                    b_obj.get_x() + b_obj.get_width() / 2.0,
                    m * 1.14,
                    txt,
                    ha="center",
                    va="bottom",
                    fontsize=6.4,
                    color=C_DARK,
                )
        ax1.set_xticks(x)
        ax1.set_xticklabels([stage_label_map.get(i, f"S{i}") for i in all_stage_idxs])
        ax1.set_ylabel("Kernel Latency (ms, log)")
        ax1.set_yscale("log")
        ax1.set_ylim(0.2, max(float(r["median_ms"]) for sm in stages_by_gpu.values() for r in sm.values()) * 3.2)
        ax1.set_title("Clock-Locked 4-Stage Kernel Ladder (P_phys = 128)")
        ax1.legend(loc="upper right", frameon=True)
        _clean_ax(ax1, grid_axis="y")
    else:
        _draw_empty_panel(ax1, "4-Stage Kernel Ladder", "No collected ladder stages")

    # Right: 3-GPU (L4, A100, G4) 1-Graph T1 vs 2-Graph T2 vs 1-Graph T2
    cmp_gpus = [t for t in ("l4", "l4_gate", "a100", "g4") if t in bundle and bundle[t].get("a4_records")]
    cmp_rows: List[Tuple[str, Dict[str, Any]]] = []
    for tag in cmp_gpus:
        row = next(
            (
                r
                for r in bundle[tag]["a4_records"]
                if r.get("record_key") == "a4_t1_vs_1graph_t2_vs_2graph_t2" and r.get("status") == "collected"
            ),
            None,
        )
        if row is not None:
            cmp_rows.append((tag, row))

    if cmp_rows:
        x2 = np.arange(len(cmp_rows))
        w2 = 0.25
        t1_vals = [float(r["one_graph_t1_ms"]["median_ms"]) for _, r in cmp_rows]
        t2_2g_vals = [float(r["two_graph_t2_amortized_median_ms"]) for _, r in cmp_rows]
        t2_1g_vals = [float(r["one_graph_t2_always_masked_median_ms"]) for _, r in cmp_rows]

        b1 = ax2.bar(x2 - w2, t1_vals, width=w2 * 0.92, color=C_GREEN, edgecolor=C_DARK, linewidth=0.5, label="1-Graph T1", zorder=3)
        b2 = ax2.bar(x2, t2_2g_vals, width=w2 * 0.92, color=C_BLUE, edgecolor=C_DARK, linewidth=0.5, label="2-Graph T2 (Amortized)", zorder=3)
        b3 = ax2.bar(x2 + w2, t2_1g_vals, width=w2 * 0.92, color=C_VERMILION, edgecolor=C_DARK, linewidth=0.5, label="1-Graph T2 (Masked)", zorder=3)

        for i, (_, r) in enumerate(cmp_rows):
            ax2.text(b1[i].get_x() + b1[i].get_width() / 2.0, t1_vals[i] * 1.12, f"{t1_vals[i]:.2f}", ha="center", va="bottom", fontsize=6.2)
            ax2.text(b2[i].get_x() + b2[i].get_width() / 2.0, t2_2g_vals[i] * 1.12, f"{t2_2g_vals[i]:.2f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=C_BLUE)
            sp_2g = float(r["two_graph_vs_one_graph_t2_speedup"])
            ax2.text(
                b3[i].get_x() + b3[i].get_width() / 2.0,
                t2_1g_vals[i] * 1.12,
                f"{t2_1g_vals[i]:.1f}\n({sp_2g:.1f}×)",
                ha="center",
                va="bottom",
                fontsize=6.2,
                color=C_VERMILION,
            )

        ax2.set_xticks(x2)
        ax2.set_xticklabels([GPU_DISPLAY.get(t, t.upper()) for t, _ in cmp_rows])
        ax2.set_ylabel("Full-Layer Step Latency (ms, log)")
        ax2.set_yscale("log")
        ax2.set_ylim(0.25, max(t2_1g_vals) * 3.4)
        ax2.set_title("Track T2: 2-Graph Split vs. Always-Masked 1-Graph")
        ax2.legend(loc="upper left", frameon=True, ncol=3, fontsize=6.0)
        _clean_ax(ax2, grid_axis="y")
    else:
        _draw_empty_panel(ax2, "1-Graph T2 vs. 2-Graph T2 vs. T1", "No T1/T2 comparison row")

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    prim = ladder_gpus[0]
    prim_stages = [
        {"stage_name": r.get("stage_name"), "median_ms": r.get("median_ms"), "speedup_vs_s0": r.get("speedup_vs_s0")}
        for r in sorted(
            [x for x in bundle[prim]["a4_records"] if x.get("stage_idx") is not None and x.get("status") == "collected"],
            key=lambda x: int(x["stage_idx"]),
        )
    ]
    prim_cmp = next((r for t, r in cmp_rows if t == prim), cmp_rows[0][1] if cmp_rows else None)
    return {
        "gpu": prim,
        "stages": prim_stages,
        "t1_vs_t2": prim_cmp,
        "all_gpus_t1_vs_t2": {t: r for t, r in cmp_rows},
    }


# ---------------------------------------------------------------------------
# Round 6 Option B v2.1 Controller & Dual-Track A3a Loaders / Panels
# ---------------------------------------------------------------------------


def load_r6_controller_bundle(r6_root: Path) -> Dict[str, Any]:
    """Load Round 6 Option B v2.1 L4/A100/RTX PRO 6000 Blackwell controller & A3a artifacts.

    Enforces fail-closed 40-field `validate_r6_l1_record(allow_smoke=False)` and
    anti-INC-029 `assert_homogeneous_plot_records` on all loaded L1 JSONL records.
    """
    bundle: Dict[str, Any] = {
        "gpus": {},
        "offline_fp32_a3a": None,
        "sources": [],
    }
    if not r6_root.exists():
        return bundle

    gpu_paths = {
        "l4": (
            r6_root / "l4" / "g3_controller" / "g3_controller_l1_records.jsonl",
            r6_root / "l4" / "g3_controller" / "a3a_track_t1_bf16_l4.json",
        ),
        "a100": (
            r6_root / "a100" / "b3_controller" / "b3_controller_l1_records.jsonl",
            r6_root / "a100" / "b3_controller" / "a3a_track_t1_bf16_a100.json",
        ),
        "g4": (
            r6_root / "g4" / "b3_controller" / "b3_controller_l1_records.jsonl",
            r6_root / "g4" / "b3_controller" / "a3a_track_t1_bf16_g4.json",
        ),
    }
    for tag, (l1_path, t1_path) in gpu_paths.items():
        g_entry: Dict[str, Any] = {"l1_records": [], "t1_a3a": None}
        if l1_path.exists():
            rows = _read_jsonl(l1_path)
            for rec in rows:
                validate_r6_l1_record(rec, allow_smoke=False, raise_on_error=True)
            collected = [r for r in rows if r.get("status") == "collected"]
            if collected:
                assert_homogeneous_plot_records(
                    collected,
                    allow_smoke=False,
                    expected_measurement_mode="clean_timing",
                )
            g_entry["l1_records"] = rows
            bundle["sources"].append(str(l1_path))
        if t1_path.exists():
            t1_obj = _read_json(t1_path)
            if t1_obj and t1_obj.get("noise_eval"):
                g_entry["t1_a3a"] = t1_obj
                bundle["sources"].append(str(t1_path))
        if g_entry["l1_records"] or g_entry["t1_a3a"]:
            bundle["gpus"][tag] = g_entry

    off_path = r6_root / "offline_a3a" / "a3a_offline" / "a3a_offline_fp32_recompute.json"
    if off_path.exists():
        bundle["offline_fp32_a3a"] = _read_json(off_path)
        bundle["sources"].append(str(off_path))

    return bundle


def draw_r6_a2_panel(
    ax: plt.Axes,
    r6_bundle: Dict[str, Any],
    *,
    compact: bool = False,
) -> Dict[str, Any]:
    """Fig. 10(b): Dual-Guard orthogonal ablation on RTX PRO 6000 Blackwell (N=136) + 3-GPU summary."""
    gpus = r6_bundle.get("gpus") or {}
    prim = "g4" if ("g4" in gpus and gpus["g4"].get("l1_records")) else ("a100" if "a100" in gpus else ("l4" if "l4" in gpus else None))
    title = (
        "(b) Guard Ablation (RTX PRO 6000)"
        if (compact and prim == "g4")
        else f"Dual-Guard Ablation ({GPU_DISPLAY.get(prim or '', '')}, Pool Size in Chunks)"
    )
    if prim is None:
        _draw_empty_panel(ax, title, "No Round 6 controller records")
        return {"plotted_policies": 0}

    rows = gpus[prim]["l1_records"]
    by_sub_pol = {(r.get("sub_exp"), r.get("policy_name")): r for r in rows}

    # Fixed-pool size read straight from records
    dp_rec = by_sub_pol[("a2_v2_fixed_pool", "dp_ca_skirental")]
    fixed_ch = int(dp_rec["pool_chunks"])
    ap_mf_rec = by_sub_pol.get(("a2_v2_minfeas", "dualpage_autopromo"))
    ap_mf_ch = int(ap_mf_rec["pool_chunks"]) if ap_mf_rec else fixed_ch

    # 7 orthogonal bars cleanly showing fixed-pool survival, Guard B1/B2 necessity, and HBM savings
    ap_lbl_fixed = f"w/o Ctrl ({fixed_ch})" if compact else f"DualPage w/o Ctrl\n({fixed_ch})"
    ap_lbl_mf = f"w/o Ctrl ({ap_mf_ch})" if compact else f"DualPage w/o Ctrl\n({ap_mf_ch})"
    dp_lbl = f"DualPage ({fixed_ch})" if compact else f"DualPage\n({fixed_ch})"
    slot_specs = [
        ("a2_v2_fixed_pool", "dp_ca_skirental",    dp_lbl,                C_VERMILION, "///"),
        ("a2_v2_fixed_pool", "dp_ca_oracle",       f"Oracle ({fixed_ch})" if compact else f"Oracle\n({fixed_ch})", C_SKY,     ""),
        ("a2_v2_fixed_pool", "dp_ca_wo_b1",        f"w/o B1 ({fixed_ch})" if compact else f"w/o B1\n({fixed_ch})", C_AMBER,   "\\\\"),
        ("a2_v2_fixed_pool", "dp_ca_wo_b2",        f"w/o B2 ({fixed_ch})" if compact else f"w/o B2\n({fixed_ch})", C_RED,     "xxx"),
        ("a2_v2_fixed_pool", "dualpage_autopromo", ap_lbl_fixed,          "#B91C1C",   "xxx"),
        ("a2_v2_minfeas",    "dualpage_autopromo", ap_lbl_mf,             C_GREEN,     "..."),
        ("a2_v2_fixed_pool", "cow_pllm_fp32",      "CoW-pLLM" if compact else "CoW-\npLLM",          C_BLUE,      ""),
    ]

    bar_vals: List[float] = []
    statuses: List[str] = []
    xlbls: List[str] = []
    cols: List[str] = []
    hatches: List[str] = []
    plotted_map: Dict[str, Any] = {}

    for sub_k, pol_k, lbl, col, ht in slot_specs:
        rec = by_sub_pol.get((sub_k, pol_k))
        if rec is None:
            continue
        st = str(rec.get("status", "collected"))
        pk = float(rec.get("peak_vram_gib", 0.0) or 0.0)
        bar_vals.append(pk if st == "collected" else 0.0)
        statuses.append(st)
        xlbls.append(lbl)
        cols.append(col)
        hatches.append(ht)
        plotted_map[f"{sub_k}:{pol_k}"] = {
            "status": st,
            "peak_vram_gib": pk,
            "pool_chunks": int(rec["pool_chunks"]),
            "promotions": int(rec["promotions"]),
            "decode_step_tpot_p95_ms": float(rec["decode_step_tpot_p95_ms"]),
            "itl_p95_ms": float(rec["itl_p95_ms"]),
        }

    xs = np.arange(len(bar_vals))
    alive_vals = [v for v, s in zip(bar_vals, statuses) if s == "collected" and v > 0.0]
    y_lo = max(0.0, math.floor(min(alive_vals) - 10.0)) if alive_vals else 0.0
    y_hi = (max(alive_vals) + max(7.0, (max(alive_vals) - y_lo) * (0.40 if compact else 0.52))) if alive_vals else 100.0

    bars = ax.bar(xs, bar_vals, width=0.60, color=cols, edgecolor="#222222", linewidth=0.55, zorder=3)
    for b_obj, ht, st in zip(bars, hatches, statuses):
        if ht and st == "collected":
            b_obj.set_hatch(ht)

    for i, (b_obj, v, st) in enumerate(zip(bars, bar_vals, statuses)):
        cx = b_obj.get_x() + b_obj.get_width() / 2.0
        if st != "collected":
            y_mark = y_lo + 0.07 * (y_hi - y_lo)
            ax.plot(cx, y_mark, marker="x", color=C_RED, markersize=5.2, markeredgewidth=1.4, zorder=6)
            ax.text(
                cx,
                y_mark + 0.055 * (y_hi - y_lo),
                "Pool\nFull",
                ha="center",
                va="bottom",
                fontsize=5.4 if compact else 6.3,
                fontweight="bold",
                color=C_RED,
                linespacing=0.95,
            )
        else:
            is_hero = i == 0
            ax.text(
                cx,
                v + 0.015 * (y_hi - y_lo),
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=5.5 if compact else 6.5,
                fontweight="bold" if is_hero else "normal",
                color=C_VERMILION if is_hero else C_DARK,
            )

    # Compute exact 3-GPU HBM savings vs minimum-feasible DualPage w/o Ctrl (Ablation) and alpha staircase from disk
    sav_parts: List[str] = []
    for g_tag, g_lbl in (("l4", "L4"), ("a100", "A100"), ("g4", "RTX PRO 6000")):
        if g_tag not in gpus or not gpus[g_tag].get("l1_records"):
            continue
        lu_g = {(r.get("sub_exp"), r.get("policy_name")): r for r in gpus[g_tag]["l1_records"]}
        d_g = lu_g.get(("a2_v2_fixed_pool", "dp_ca_skirental"))
        a_g = lu_g.get(("a2_v2_minfeas", "dualpage_autopromo"))
        if d_g and a_g and d_g.get("status") == "collected" and a_g.get("status") == "collected":
            pct = (float(a_g["peak_vram_gib"]) - float(d_g["peak_vram_gib"])) / float(a_g["peak_vram_gib"]) * 100.0
            sav_parts.append(f"{g_lbl} -{pct:.1f}%")

    a3b_rows = sorted(
        [r for r in rows if r.get("sub_exp") == "a3b_alpha_sweep" and r.get("status") == "collected"],
        key=lambda r: float(r.get("alpha_sr", 0.0)),
    )
    a3b_proms = [int(r["promotions"]) for r in a3b_rows]
    dp_us = float(dp_rec["controller_total_us_per_step"])

    # In standalone report figure, show full human-readable guard counts; in compact paper panel, keep one crisp savings box!
    if not compact:
        note_lines = [
            f"Guards: Crossover={int(dp_rec['guard_a_crossover_blocks'])}, Ski-Rental={int(dp_rec['guard_a_skirental_blocks'])}, "
            f"Guard B1 (VRAM)={int(dp_rec['guard_b_vram_blocks'])}, Guard B2 (Pool)={int(dp_rec['guard_b_pool_fasttracks'])}",
            f"Controller Overhead: {dp_us:.2f} µs/step  |  3-GPU HBM Savings vs. w/o Ctrl (Abl.): {', '.join(sav_parts)}",
        ]
        ax.text(
            0.50,
            0.975,
            "\n".join(note_lines),
            ha="center",
            va="top",
            transform=ax.transAxes,
            fontsize=5.8,
            linespacing=1.22,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD5E1", alpha=0.96),
        )

    if ap_mf_rec and ap_mf_rec.get("status") == "collected":
        hbm_diff = float(ap_mf_rec["peak_vram_gib"]) - float(dp_rec["peak_vram_gib"])
        hbm_pct = hbm_diff / float(ap_mf_rec["peak_vram_gib"]) * 100.0
        tpot_pct = (
            (float(ap_mf_rec["decode_step_tpot_p95_ms"]) - float(dp_rec["decode_step_tpot_p95_ms"]))
            / float(ap_mf_rec["decode_step_tpot_p95_ms"])
            * 100.0
        )
        badge_txt = (
            f"vs. w/o Ctrl ({ap_mf_ch} ch, Abl.):\n"
            f"−{hbm_diff:.1f} GiB (−{hbm_pct:.1f}% HBM)\n"
            f"−{tpot_pct:.1f}% P95 TPOT · {dp_us:.1f} µs/step"
            if compact
            else f"−{hbm_diff:.1f} GiB (−{hbm_pct:.1f}%)\nP95 TPOT −{tpot_pct:.1f}%"
        )
        ax.text(
            0.03,
            0.96 if compact else 0.75,
            badge_txt,
            ha="left",
            va="top",
            transform=ax.transAxes,
            fontsize=5.05 if compact else 6.1,
            fontweight="bold",
            color=C_VERMILION,
            linespacing=1.18,
            bbox=dict(boxstyle="round,pad=0.20", facecolor="#FFF7ED", edgecolor=C_VERMILION, lw=0.55, alpha=0.96),
        )

    ax.set_xticks(xs)
    if compact:
        ax.set_xticklabels(xlbls, fontsize=4.8, rotation=26, ha="right", rotation_mode="anchor")
        ax.set_xlabel("Policy (Pool Chunks)", fontsize=6.2, labelpad=1.5)
    else:
        ax.set_xticklabels(xlbls, fontsize=6.4, linespacing=0.95)
    ax.set_ylabel("Peak GPU HBM (GiB)", color=C_DARK)
    ax.set_ylim(y_lo, y_hi)
    if y_hi >= 95.0 and y_lo <= 70.0:
        ax.set_yticks([70, 75, 80, 85, 90, 95])
    _clean_ax(ax, grid_axis="y")
    ax.set_title(title, fontsize=7.1 if compact else 8.4)

    return {
        "gpu": prim,
        "policies": plotted_map,
        "a3b_promotions": a3b_proms,
        "three_gpu_hbm_savings": sav_parts,
    }


def draw_r6_a3_panel(
    ax: plt.Axes,
    r6_bundle: Dict[str, Any],
    *,
    compact: bool = False,
) -> Dict[str, Any]:
    """Fig. 10(c): Offline FP32 (b_w=4) overlaid with 3-GPU live Track T1 BF16 (b_w=2) parameter-noise regret."""
    off = r6_bundle.get("offline_fp32_a3a") or {}
    off_gpus = off.get("gpus") or {}
    r6_gpus = r6_bundle.get("gpus") or {}

    title = (
        "(c) Noise Regret (±5–40%)"
        if compact
        else "Non-Cancelling ±5–40% Parameter-Noise Regret (Track T1 BF16 & FP32)"
    )

    series_plotted: List[Dict[str, Any]] = []
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    lines: List[Any] = []
    all_reg: List[float] = []
    all_acc: List[float] = []
    xs_ref: List[float] = []

    # 1) Track T1 BF16 (b_w=2) real 1-layer paired kernel curves (solid lines)
    t1_styles = [
        ("g4",   C_VERMILION, "o", "-",  "RTX PRO 6000 (T1)" if compact else "RTX PRO 6000 (Track T1)"),
        ("a100", C_BLUE,      "s", "-",  "A100 (T1)" if compact else "A100 (Track T1)"),
        ("l4",   C_SKY,       "^", "-",  "L4 (T1)" if compact else "L4 (Track T1)"),
    ]
    for tag, col, mk, ls, lbl in t1_styles:
        t1_obj = (r6_gpus.get(tag) or {}).get("t1_a3a")
        if not t1_obj:
            continue
        ne = t1_obj.get("noise_eval") or {}
        sw = ne.get("noise_sweep") or []
        if not sw:
            continue
        xs = [float(s["noise_pct"]) for s in sw]
        xs_ref = xs
        x_pos = np.arange(len(xs), dtype=float)
        m_reg = [float(s["mean_tpot_regret_pct"]) for s in sw]
        acc = [float(s["decision_accuracy_pct"]) for s in sw]
        all_reg.extend(m_reg)
        all_acc.extend(acc)
        ln = ax.plot(x_pos, m_reg, color=col, marker=mk, linestyle=ls, linewidth=1.55, markersize=3.6, label=lbl)
        lines.extend(ln)
        if tag in ("g4", "a100"):
            la = ax2.plot(
                x_pos, acc, color=col, marker=mk, linestyle=":", linewidth=1.05,
                markersize=2.8, alpha=0.82, label=f"{'RTX PRO' if tag == 'g4' else 'A100'} Acc. (R)",
            )
            lines.extend(la)
        series_plotted.append({
            "track": "T1_bf16",
            "gpu": tag,
            "oracle_dual_frac": ne.get("oracle_dual_frac"),
            "regret_20": next((float(s["mean_tpot_regret_pct"]) for s in sw if abs(float(s["noise_pct"]) - 20.0) < 1e-6), None),
            "acc_20": next((float(s["decision_accuracy_pct"]) for s in sw if abs(float(s["noise_pct"]) - 20.0) < 1e-6), None),
        })

    # 2) Offline FP32 (b_w=4) overlay (dashed lines for A100 & RTX PRO 6000)
    fp32_styles = [
        ("g4",   C_VERMILION, "D", "--", "RTX PRO 6000 (FP32)"),
        ("a100", C_BLUE,      "v", "--", "A100 (FP32)"),
    ]
    for tag, col, mk, ls, lbl in fp32_styles:
        g_off = off_gpus.get(tag)
        if not g_off or g_off.get("status") != "collected":
            continue
        ef = g_off.get("eval_full") or {}
        sw = ef.get("noise_sweep") or []
        if not sw:
            continue
        xs = [float(s["noise_pct"]) for s in sw]
        xs_ref = xs_ref or xs
        x_pos = np.arange(len(xs), dtype=float)
        m_reg = [float(s["mean_tpot_regret_pct"]) for s in sw]
        acc = [float(s["decision_accuracy_pct"]) for s in sw]
        all_reg.extend(m_reg)
        all_acc.extend(acc)
        ln = ax.plot(
            x_pos, m_reg, color=col, marker=mk, linestyle=ls, linewidth=1.2,
            markersize=3.2, markerfacecolor="white", alpha=0.92, label=lbl,
        )
        lines.extend(ln)
        series_plotted.append({
            "track": "T2_fp32_offline",
            "gpu": tag,
            "oracle_dual_frac": ef.get("oracle_dual_frac"),
            "regret_20": next((float(s["mean_tpot_regret_pct"]) for s in sw if abs(float(s["noise_pct"]) - 20.0) < 1e-6), None),
            "acc_20": next((float(s["decision_accuracy_pct"]) for s in sw if abs(float(s["noise_pct"]) - 20.0) < 1e-6), None),
        })

    if not xs_ref:
        _draw_empty_panel(ax, title, "No Round 6 A3a data")
        return {"plotted": False}

    x_ticks = np.arange(len(xs_ref), dtype=float)
    ax.set_xlabel("Profiling Parameter Noise (±%)")
    ax.set_ylabel("Mean TPOT Regret (%)")
    ax.set_xticks(x_ticks)
    ax.set_xticklabels([f"±{int(v)}%" if v > 0 else "0%" for v in xs_ref], fontsize=5.8 if compact else 6.6)
    # Open pure white band at top so legend never touches accuracy curves
    ax.set_ylim(0.0, max(12.8 if compact else 12.2, max(all_reg) * 1.68))
    ax.set_yticks([0, 2, 4, 6, 8, 10])
    _clean_ax(ax, grid_axis="y")

    ax2.set_ylabel("Decision Accuracy (%)", color=C_DARK)
    ax2.set_ylim(68.0, 114.0 if compact else 111.5)
    ax2.set_yticks([70, 80, 90, 100])

    ax.legend(
        lines,
        [ln.get_label() for ln in lines],
        loc="upper center",
        ncol=2,
        frameon=True,
        handlelength=0.95 if compact else 1.4,
        handletextpad=0.25,
        columnspacing=0.35,
        labelspacing=0.20,
        borderpad=0.18,
        fontsize=4.25 if compact else 5.9,
    )

    # Clean ±20% summary box in mid-left open corridor
    g4_t1 = next((s for s in series_plotted if s["track"] == "T1_bf16" and s["gpu"] == "g4"), None)
    g4_fp = next((s for s in series_plotted if s["track"] == "T2_fp32_offline" and s["gpu"] == "g4"), None)
    a1_fp = next((s for s in series_plotted if s["track"] == "T2_fp32_offline" and s["gpu"] == "a100"), None)
    box_lines = []
    if g4_t1 and g4_t1["regret_20"] is not None:
        box_lines.append(f"±20% T1 RTX: {g4_t1['regret_20']:.2f}% ({g4_t1['acc_20']:.1f}% acc)")
    if g4_fp and a1_fp and g4_fp["regret_20"] is not None and a1_fp["regret_20"] is not None:
        box_lines.append(f"±20% FP32: {a1_fp['regret_20']:.2f}% / {g4_fp['regret_20']:.2f}%")
    if box_lines:
        ax.text(
            0.03,
            0.30,
            "\n".join(box_lines),
            ha="left",
            va="center",
            transform=ax.transAxes,
            fontsize=4.75 if compact else 5.9,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#CBD5E1", alpha=0.95),
        )

    ax.set_title(title, fontsize=7.1 if compact else 8.4)
    return {"plotted": True, "series": series_plotted}


def generate_all_r5_figures(
    r5_root: Path,
    out_dir: Path,
    *,
    r6_root: Optional[Path] = None,
    paper_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Generate 3-panel `fig10` + 4 standalone PNGs + JSON summary strictly from disk artifacts."""
    setup_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = load_r5_bundle(r5_root)
    r6_bundle = load_r6_controller_bundle(r6_root) if (r6_root is not None and r6_root.exists()) else None
    use_r6_panels = bool(r6_bundle and r6_bundle.get("gpus"))

    # 1) double-column 3-panel figure* at native full width (7.00 in, crisp ~7pt typography)
    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1, 3, figsize=(7.00, 2.32), gridspec_kw={"width_ratios": [1.04, 1.24, 1.06]}, constrained_layout=True
    )
    fig.set_constrained_layout_pads(w_pad=0.05, h_pad=0.04, wspace=0.06)
    s_a1 = draw_a1_panel(ax_a, bundle, compact=True)
    if use_r6_panels:
        assert r6_bundle is not None
        s_a2 = draw_r6_a2_panel(ax_b, r6_bundle, compact=True)
        s_a3 = draw_r6_a3_panel(ax_c, r6_bundle, compact=True)
    else:
        s_a2 = draw_a2_panel(ax_b, bundle, workload="w5_guard_stress", compact=True)
        s_a3 = draw_a3_panel(ax_c, bundle, compact=True)

    fig.savefig(out_dir / "fig10_r5_ablations_3panel.pdf", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "fig10_r5_ablations_3panel.png", dpi=300, bbox_inches="tight")
    if paper_dir is not None:
        paper_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(paper_dir / "fig10_r5_ablations_3panel.pdf", dpi=300, bbox_inches="tight")
        fig.savefig(paper_dir / "fig10_r5_ablations_3panel.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2) Standalone high-res PNGs for visual review & Chinese technical report
    fig1, ax1 = plt.subplots(figsize=(10.6, 4.1), constrained_layout=True)
    draw_a1_panel(ax1, bundle, compact=False)
    fig1.savefig(out_dir / "r5_a1_breakdown.png", dpi=300, bbox_inches="tight")
    plt.close(fig1)

    if use_r6_panels:
        assert r6_bundle is not None
        # Standalone Dual-Guard + 3-GPU Ski-Rental alpha staircase side-by-side
        fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(11.2, 4.1), constrained_layout=True)
        draw_r6_a2_panel(ax2a, r6_bundle, compact=False)
        col_map = {"a100": C_BLUE, "g4": C_VERMILION, "l4": C_SKY}
        mk_map = {"a100": "s", "g4": "o", "l4": "^"}
        for tag in ("l4", "a100", "g4"):
            g_entry = (r6_bundle.get("gpus") or {}).get(tag) or {}
            a3b_rows = sorted(
                [r for r in g_entry.get("l1_records", []) if r.get("sub_exp") == "a3b_alpha_sweep" and r.get("status") == "collected"],
                key=lambda r: float(r.get("alpha_sr", 0.0)),
            )
            if not a3b_rows:
                continue
            alphas = [float(r["alpha_sr"]) for r in a3b_rows]
            proms = [int(r["promotions"]) for r in a3b_rows]
            ax2b.plot(
                alphas, proms, color=col_map[tag], marker=mk_map[tag],
                linewidth=1.7, markersize=5.2, label=f"{GPU_DISPLAY[tag]} (N={int(a3b_rows[0]['num_requests'])})",
            )
            for al, pr in zip(alphas, proms):
                ax2b.text(al, pr + 2.5, str(pr), ha="center", va="bottom", fontsize=6.6, color=col_map[tag], fontweight="bold")
        ax2b.set_xlabel("Ski-Rental Multiplier $\\alpha_{\\mathrm{sr}}$")
        ax2b.set_ylabel("Promotions Executed (Monotonic Staircase)")
        ax2b.set_xticks([0.25, 0.5, 1.0, 1.5, 2.5])
        ax2b.set_ylim(0, 128)
        ax2b.set_title("3-GPU Live Ski-Rental Multiplier $\\alpha_{\\mathrm{sr}}$ Sensitivity")
        ax2b.legend(loc="upper right", frameon=True)
        _clean_ax(ax2b, grid_axis="y")
        fig2.savefig(out_dir / "r5_a2_guards.png", dpi=300, bbox_inches="tight")
        plt.close(fig2)

        fig3, ax3a = plt.subplots(figsize=(6.8, 4.0), constrained_layout=True)
        draw_r6_a3_panel(ax3a, r6_bundle, compact=False)
        fig3.savefig(out_dir / "r5_a3_noise.png", dpi=300, bbox_inches="tight")
        plt.close(fig3)
    else:
        fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(10.8, 3.9), constrained_layout=True)
        draw_a2_panel(ax2a, bundle, workload="w5_guard_stress", compact=False)
        draw_a2_panel(ax2b, bundle, workload="sharegpt_guard_openloop", compact=False)
        fig2.savefig(out_dir / "r5_a2_guards.png", dpi=300, bbox_inches="tight")
        plt.close(fig2)

        fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(9.8, 3.8), constrained_layout=True)
        s_a3_full = draw_a3_panel(ax3a, bundle, compact=False)
        gpu_alpha_series = [
            (t, info.get("alpha_rows", []))
            for t, info in (s_a3_full.get("gpus") or {}).items()
            if info.get("alpha_rows")
        ]
        if gpu_alpha_series:
            col_map = {"a100": C_BLUE, "g4": C_VERMILION, "l4": C_SKY, "l4_gate": C_SKY}
            mk_map = {"a100": "o", "g4": "s", "l4": "^", "l4_gate": "^"}
            all_t: List[float] = []
            alphas_ref: List[float] = []
            for tag, arows in gpu_alpha_series:
                alphas = [float(r["alpha"]) for r in arows]
                alphas_ref = alphas
                t95 = [float(r["tpot_p95_ms"]) for r in arows]
                all_t.extend(t95)
                ax3b.plot(
                    alphas,
                    t95,
                    color=col_map.get(tag, C_BLUE),
                    marker=mk_map.get(tag, "o"),
                    linewidth=1.6,
                    markersize=5.0,
                    label=f"{GPU_DISPLAY.get(tag, tag.upper())} P95 TPOT",
                )
                for al, tv in zip(alphas, t95):
                    ax3b.text(al, tv + max(1.5, 0.03 * max(t95)), f"{tv:.1f}", ha="center", va="bottom", fontsize=6.5, color=col_map.get(tag, C_DARK))
            ax3b.set_xlabel("Controller Multiplier α")
            ax3b.set_ylabel("Live E2E P95 TPOT (ms)")
            ax3b.set_xticks(alphas_ref)
            ax3b.set_ylim(0, max(all_t) * 1.25 if all_t else 1.0)
            ax3b.set_title("A3b: Live GPU Serving α Sensitivity (w5_guard_stress)")
            ax3b.legend(loc="center right", frameon=True)
            _clean_ax(ax3b, grid_axis="y")
        else:
            _draw_empty_panel(ax3b, "A3b: Live GPU Serving α Sensitivity", "No A3b alpha rows yet")
        fig3.savefig(out_dir / "r5_a3_noise.png", dpi=300, bbox_inches="tight")
        plt.close(fig3)

    # A4 standalone
    s_a4 = draw_a4_standalone(out_dir / "r5_a4_ladder.png", bundle)

    summary = {
        "r5_root": str(r5_root),
        "r6_root": str(r6_root) if r6_root is not None else None,
        "used_r6_panels": use_r6_panels,
        "out_dir": str(out_dir),
        "paper_dir": str(paper_dir) if paper_dir is not None else None,
        "gpus_found": sorted(bundle.keys()),
        "r6_gpus_found": sorted((r6_bundle or {}).get("gpus", {}).keys()),
        "a1": s_a1,
        "a2": s_a2,
        "a3": s_a3,
        "a4": s_a4,
    }
    with open(out_dir / "r5_plot_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Generate DualPage Round 5/6 Ablation Figures")
    p.add_argument("--r5-root", type=str, default=str(DEFAULT_R5_ROOT))
    p.add_argument("--r6-root", type=str, default=str(DEFAULT_R6_ROOT), help="Optional Round 6 Option B v2.1 root (pass '' to disable).")
    p.add_argument("--out-dir", type=str, default=str(DEFAULT_R5_ROOT / "figures"))
    p.add_argument("--paper-dir", type=str, default=None, help="Optional paper/figures output directory for fig10_r5_ablations_3panel.{pdf,png}.")
    args = p.parse_args(argv)
    r6_p = Path(args.r6_root) if (args.r6_root and str(args.r6_root).strip()) else None
    paper_p = Path(args.paper_dir) if args.paper_dir else None
    summary = generate_all_r5_figures(Path(args.r5_root), Path(args.out_dir), r6_root=r6_p, paper_dir=paper_p)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
