#!/usr/bin/env python3
"""Generate publication-grade figures (vector PDF + 300-DPI PNG) and
Chinese technical report figures for DualPage.

100% hardware-measured data loaded directly from raw JSON/JSONL/JSONL.GZ
artifacts under `results/` (Rounds 1-4 across NVIDIA L4,
A100-SXM4-40GB, and RTX PRO 6000 Blackwell 95GB). Analytical byte models and
crossover curves are explicitly labeled as analytical.

Usage:
    python3 paper/scripts/gen_paper_figures.py
    python3 paper/scripts/gen_paper_figures.py --paper-only
    python3 paper/scripts/gen_paper_figures.py --report-only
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
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PAPER_DIR = SCRIPT_DIR.parent
DUALPAGE_ROOT = PAPER_DIR.parent
EXPERIMENTS_DIR = DUALPAGE_ROOT / "experiments"

for _p in (str(EXPERIMENTS_DIR), str(DUALPAGE_ROOT / "src"), str(DUALPAGE_ROOT / "artifact")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from b1_comparison import b1_sources, load_b1  # noqa: E402
from plot_r4_figures import calibrate_ncu_informed_model  # noqa: E402
from r6_remediation_eval import (  # noqa: E402
    assert_homogeneous_plot_records,
    validate_r6_l1_record,
)

# ---------------------------------------------------------------------------
# ACM sigconf Exact Physical Dimensions & Unified Okabe-Ito Palette
# ---------------------------------------------------------------------------
COL_W = 3.33    # \columnwidth = 241.15 pt
FULL_W = 7.00   # \textwidth   = 505.89 pt

# Unified DualPage Semantic Palette (Style Guide §4.3)
C_DP       = "#D55E00"  # DualPage (Ours) - Vermilion focal hero
C_DP_ALT   = "#E69F00"  # DualPage variant (AlwaysDual / AutoPromo) - Amber
C_COW_PLLM = "#0072B2"  # CoW-pLLM-FP32 / pLLM v0.6.0 FP32 - Deep Blue
C_PLLM     = "#56B4E9"  # pLLM-FP32 (In-Engine) / pLLM v0.6.0 BF16 - Sky Blue
C_COW_RW   = "#009E73"  # CoW-RW-TTT-BF16 / Positive - Pine Green
C_RW       = "#888888"  # RW-TTT-BF16 - Neutral Gray
C_STATIC   = "#222222"  # Ref. Bound / Base Model (No TTT UPD) - Charcoal
C_PURPLE   = "#CC79A7"  # Secondary accent
C_RED      = "#CC3311"  # OOM / SLO / HBM ceiling alert ONLY

BF16_LABEL = "BF16 (Precision-Relaxed Baseline)"
COW_RW_LABEL = f"CoW-RW-TTT {BF16_LABEL}"

GPU_STYLE = {
    "l4_gate": {"short": "L4 (Ada)", "tag": "L4", "color": "#56B4E9", "marker": "^", "hatch": "..."},
    "a100":    {"short": "A100 (Ampere)", "tag": "A100", "color": "#0072B2", "marker": "s", "hatch": "\\\\"},
    "g4":      {"short": "RTX PRO 6000 Blackwell", "tag": "RTX PRO 6000", "color": "#D55E00", "marker": "o", "hatch": "///"},
}


def apply_paper_style() -> None:
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "mathtext.fontset": "dejavusans",
        "font.size": 7.4,
        "axes.titlesize": 7.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.3,
        "xtick.labelsize": 6.6,
        "ytick.labelsize": 6.6,
        "legend.fontsize": 6.4,
        "legend.frameon": False,
        "axes.linewidth": 0.65,
        "axes.edgecolor": "#222222",
        "grid.linewidth": 0.4,
        "grid.linestyle": "--",
        "grid.alpha": 0.28,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "lines.linewidth": 1.35,
        "lines.markersize": 3.9,
        "patch.linewidth": 0.55,
        "patch.edgecolor": "#222222",
        "hatch.linewidth": 0.45,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def apply_zh_report_style() -> None:
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["Noto Sans CJK SC", "WenQuanYi Zen Hei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 8.8,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.6,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#CCCCCC",
        "axes.linewidth": 0.75,
        "axes.edgecolor": "#333333",
        "grid.linewidth": 0.45,
        "grid.linestyle": "--",
        "grid.alpha": 0.28,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    })


def clean_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, alpha=0.28, linestyle="--", linewidth=0.4)
    else:
        ax.grid(False)


def mark_oom_bar(ax: plt.Axes, x: float, y_base: float = 0.0, fontsize: float = 5.8, dy: float = 0.0) -> None:
    ax.plot(x, y_base, marker="x", color=C_RED, markersize=4.5, markeredgewidth=1.2, zorder=6, clip_on=False)
    ax.text(x, y_base + dy, " OOM", color=C_RED, fontsize=fontsize, fontweight="bold",
            rotation=90, ha="center", va="bottom", zorder=6)


def soft_rdylbu_cmap() -> LinearSegmentedColormap:
    """Muted RdYlBu colormap (truncated to [0.14, 0.88]) to prevent harsh contrast jumps."""
    base = plt.get_cmap("RdYlBu")
    colors = base(np.linspace(0.14, 0.88, 256))
    return LinearSegmentedColormap.from_list("SoftRdYlBu", colors)


def contrast_text_color(rgba: Tuple[float, float, float, float], threshold: float = 0.44) -> str:
    """Choose crisp white or dark text using perceptual relative luminance."""
    r, g, b = rgba[:3]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    return "white" if lum < threshold else "#111111"


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_jsonl_gz(path: Path) -> List[Dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def dedup_b1_records(rows: List[Dict[str, Any]]) -> Dict[Tuple[str, str, int, int], Dict[str, Any]]:
    """Deduplicate B-1 H2H JSONL records by `(backend, prompt_mode, prompt_len, batch_size)` keeping last row.

    Enforces fail-closed `decode_steps == 63` (`max_new_tokens - 1`) on all `status == "ok"` records.
    """
    dedup: Dict[Tuple[str, str, int, int], Dict[str, Any]] = {}
    for r in rows:
        k = (str(r["backend"]), str(r["prompt_mode"]), int(r["prompt_len"]), int(r["batch_size"]))
        dedup[k] = r
    for k, r in dedup.items():
        if r.get("status") == "ok":
            dsteps = int(r.get("decode_steps", 0) or 0)
            max_new = int(r.get("max_new_tokens", 64) or 64)
            if dsteps != max(1, max_new - 1):
                raise ValueError(f"B-1 decode_steps mismatch for {k}: got {dsteps}, expected {max_new - 1}")
    return dedup


def load_validated_r6_l1(
    path: Path,
    *,
    expected_measurement_mode: str = "clean_timing",
    allow_smoke: bool = False,
) -> List[Dict[str, Any]]:
    """Load Round 6 L1 JSONL with strict 40-field schema & fail-closed anti-INC-029 homogeneity gate."""
    rows = load_jsonl(path)
    for rec in rows:
        validate_r6_l1_record(rec, allow_smoke=allow_smoke, raise_on_error=True)
    collected = [r for r in rows if r.get("status") == "collected" and r.get("measurement_mode") == expected_measurement_mode]
    if collected:
        assert_homogeneous_plot_records(
            collected,
            allow_smoke=allow_smoke,
            expected_measurement_mode=expected_measurement_mode,
        )
    return rows


def load_merged_r6_l1(
    paths: List[Path],
    *,
    expected_measurement_mode: str = "clean_timing",
    allow_smoke: bool = False,
) -> List[Dict[str, Any]]:
    """Load and merge multiple Round 6 L1 JSONL files with cross-file homogeneity enforcement."""
    merged: List[Dict[str, Any]] = []
    for p in paths:
        merged.extend(
            load_validated_r6_l1(
                p,
                expected_measurement_mode=expected_measurement_mode,
                allow_smoke=allow_smoke,
            )
        )
    collected = [r for r in merged if r.get("status") == "collected" and r.get("measurement_mode") == expected_measurement_mode]
    if collected:
        assert_homogeneous_plot_records(
            collected,
            allow_smoke=allow_smoke,
            expected_measurement_mode=expected_measurement_mode,
        )
    return merged


def assert_equal_seed_sets(
    rows: List[Dict[str, Any]],
    *,
    group_key: str = "qps",
    policy_key: str = "baseline",
    expected_policies: List[str] | Tuple[str, ...] | None = None,
    allowed_excluded_policies: set[str] | None = None,
    expected_seeds_by_group: Dict[Any, set[int]] | None = None,
    context: str = "",
) -> Dict[Any, set[int]]:
    """Fail-closed equal-seed & baseline-whitelist guard (experiment-symmetry-contract Rule 5).

    Verifies before any aggregation or plotting that:
      1. `rows` is non-empty and every row carries an explicit integer `seed`.
      2. Observed policy names match `expected_policies` (+ any explicitly documented
         `allowed_excluded_policies`), preventing silent omission of baselines.
      3. No duplicate `(group, policy, seed)` rows exist.
      4. Within every `group_key` bucket, all compared policies share the EXACT same
         `seed` set (and match `expected_seeds_by_group[group]` when specified).

    Raises `ValueError` on any violation.
    """
    prefix = f"[{context}] " if context else ""
    if not rows:
        raise ValueError(f"{prefix}Equal-seed guard failed: empty record list.")

    excluded = set(allowed_excluded_policies or ())
    observed_all = {str(r.get(policy_key)) for r in rows}
    if expected_policies is not None:
        exp_set = set(expected_policies)
        unknown = observed_all - exp_set - excluded
        if unknown:
            raise ValueError(
                f"{prefix}Baseline whitelist reconciliation failed: undocumented policies in JSONL: {sorted(unknown)}"
            )
        missing_global = exp_set - observed_all
        if missing_global:
            raise ValueError(
                f"{prefix}Baseline whitelist reconciliation failed: missing expected policies: {sorted(missing_global)}"
            )
        target_policies = list(expected_policies)
    else:
        target_policies = sorted(observed_all - excluded)

    seeds_map: Dict[Any, Dict[str, set[int]]] = defaultdict(lambda: defaultdict(set))
    for idx, r in enumerate(rows):
        pol = str(r.get(policy_key))
        if pol in excluded:
            continue
        raw_g = r.get(group_key)
        gval = round(float(raw_g), 6) if group_key == "qps" else raw_g
        seed_raw = r.get("seed")
        if not isinstance(seed_raw, int) or isinstance(seed_raw, bool):
            raise ValueError(
                f"{prefix}Row {idx} ({pol}, {group_key}={gval}) missing valid integer seed: {seed_raw!r}"
            )
        if seed_raw in seeds_map[gval][pol]:
            raise ValueError(
                f"{prefix}Duplicate ({group_key}={gval}, {policy_key}={pol}, seed={seed_raw}) record."
            )
        seeds_map[gval][pol].add(seed_raw)

    resolved: Dict[Any, set[int]] = {}
    if expected_seeds_by_group is not None:
        norm_exp = {
            (round(float(k), 6) if group_key == "qps" else k): set(v)
            for k, v in expected_seeds_by_group.items()
        }
        missing_groups = set(norm_exp) - set(seeds_map)
        if missing_groups:
            raise ValueError(f"{prefix}Missing expected {group_key} groups: {sorted(missing_groups)}")
    else:
        norm_exp = None

    for gval, pol_seeds in sorted(seeds_map.items()):
        ref_pol = target_policies[0]
        ref_set = set(pol_seeds.get(ref_pol, set()))
        if not ref_set:
            raise ValueError(f"{prefix}Missing policy {ref_pol!r} at {group_key}={gval}.")
        for pol in target_policies:
            cur_set = set(pol_seeds.get(pol, set()))
            if cur_set != ref_set:
                raise ValueError(
                    f"{prefix}Mismatched seed sets at {group_key}={gval}: "
                    f"{ref_pol}={sorted(ref_set)} vs {pol}={sorted(cur_set)}"
                )
        if norm_exp is not None and gval in norm_exp and ref_set != norm_exp[gval]:
            raise ValueError(
                f"{prefix}Unexpected seed set at {group_key}={gval}: "
                f"got {sorted(ref_set)}, expected {sorted(norm_exp[gval])}"
            )
        resolved[gval] = ref_set
    return resolved


def _extract_b1_ttt_gib(rec: Dict[str, Any]) -> float:
    """Extract pure TTT state footprint in binary GiB from a B-1 H2H record."""
    b_raw = int(rec.get("pllm_ttt_state_bytes") or 0)
    if b_raw > 0:
        return float(b_raw) / (1024.0 ** 3)
    mb_raw = float(rec.get("ttt_state_mb") or 0.0)
    return mb_raw / 1024.0


def _rel_or_str(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(DUALPAGE_ROOT.resolve()))
    except ValueError:
        return str(p)


def save_dual(fig: plt.Figure, out_dir: Path, stem: str, manifest: List[Dict[str, Any]], sources: List[str], desc: str) -> None:
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    w_in, h_in = fig.get_size_inches()
    plt.close(fig)
    manifest.append({
        "stem": stem,
        "pdf": _rel_or_str(pdf_path),
        "png": _rel_or_str(png_path),
        "figsize_in": [round(float(w_in), 2), round(float(h_in), 2)],
        "pdf_bytes": pdf_path.stat().st_size,
        "png_bytes": png_path.stat().st_size,
        "sources": sources,
        "description": desc,
    })


# ===========================================================================
# PAPER FIGURES (English, ACM sigconf exact widths, vector PDF + 300-DPI PNG)
# ===========================================================================

# ---------------------------------------------------------------------------
# Fig. 1 (Single-Column Teaser, Page 1 Right Top): Live Fair B-1 Wall & Speedup
# ---------------------------------------------------------------------------
def gen_fig01_teaser(out_dir: Path, manifest: List[Dict[str, Any]]) -> None:
    """Page 1 Teaser: Equal-length 64-token k_priv=1 scaling on A100-40GB + RTX PRO 6000 callout."""
    r6 = DUALPAGE_ROOT / "results/round6_remediation"
    sources = [_rel_or_str(p) for gpu in ("a100", "g4") for p in b1_sources(r6, gpu)]
    lu_a = dedup_b1_records(load_b1(r6, "a100"))
    lu_g = dedup_b1_records(load_b1(r6, "g4"))

    batches = [1, 4, 8, 16, 32]
    x = np.arange(len(batches))
    plen, pmode = 8192, "pc=1"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(COL_W, 2.24), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.05, h_pad=0.03, wspace=0.07)

    series = [
        ("dp_ca_skirental",    "DualPage (Ours)",  C_DP,       "o", "-",  1.65),
        ("cow_pllm_fp32",      "CoW-pLLM FP32",    C_COW_RW,   "^", "--", 1.25),
        ("upstream_pllm_fp32", "pLLM v0.6.0 FP32", C_COW_PLLM, "s", "-",  1.30),
    ]
    for bk, lbl, col, mk, ls, lw in series:
        xv, yv, xe, ye = [], [], [], []
        for i, b in enumerate(batches):
            rec = lu_a.get((bk, pmode, plen, b))
            if rec and rec.get("status") == "ok":
                xv.append(i); yv.append(float(rec["peak_vram_mb"]) / 1024.0)
                xe.append(i); ye.append(float(rec["e2e_tok_s"]))
        ax1.plot(xv, yv, color=col, marker=mk, ls=ls, lw=lw, ms=3.6, label=lbl)
        ax2.plot(xe, ye, color=col, marker=mk, ls=ls, lw=lw, ms=3.6, label=lbl)

    # Mark A100 40GB ceiling & pLLM v0.6.0 OOM at B=32
    ax1.axhline(39.49, color=C_RED, ls=":", lw=0.9)
    ax1.text(-0.22, 40.9, "A100 40 GB", color=C_RED, fontsize=5.1, fontweight="bold", ha="left", va="bottom")
    ax1.scatter([4], [39.49], marker="x", s=34, color=C_RED, linewidths=1.35, zorder=6)
    ax1.text(4.30, 40.9, "pLLM OOM", color=C_RED, fontsize=5.1, fontweight="bold", ha="right", va="bottom")

    dp32_a = lu_a[("dp_ca_skirental", pmode, plen, 32)]
    cw32_a = lu_a[("cow_pllm_fp32", pmode, plen, 32)]
    dp16_a = lu_a[("dp_ca_skirental", pmode, plen, 16)]
    up16_a = lu_a[("upstream_pllm_fp32", pmode, plen, 16)]
    dp32_g = lu_g[("dp_ca_skirental", pmode, plen, 32)]
    up32_g = lu_g[("upstream_pllm_fp32", pmode, plen, 32)]

    vram_save_cow = (float(cw32_a["peak_vram_mb"]) - float(dp32_a["peak_vram_mb"])) / 1024.0
    e2e_x_g = float(dp32_g["e2e_tok_s"]) / float(up32_g["e2e_tok_s"])
    e2e_x_a16 = float(dp16_a["e2e_tok_s"]) / float(up16_a["e2e_tok_s"])

    ax1.annotate(
        f"−{vram_save_cow:.1f} GiB\nvs. CoW-pLLM",
        xy=(3.96, float(dp32_a["peak_vram_mb"]) / 1024.0 - 0.8),
        xytext=(2.60, 2.2),
        fontsize=5.0, fontweight="bold", color=C_DP, ha="center", va="bottom",
        arrowprops=dict(arrowstyle="->", color=C_DP, lw=0.85, shrinkA=1.5, shrinkB=2.2),
    )

    ax2.scatter([4], [12.0], marker="x", s=34, color=C_RED, linewidths=1.35, zorder=6)
    ax2.text(4.0, 21.0, "pLLM\nOOM", color=C_RED, fontsize=4.8, fontweight="bold", ha="center", va="bottom", linespacing=0.95)
    ax2.annotate(
        f"{e2e_x_a16:.2f}× (B=16)\nRTX PRO 6000 (B=32) {e2e_x_g:.2f}×",
        xy=(3.0, float(dp16_a["e2e_tok_s"]) + 2.0),
        xytext=(0.05, 114.0),
        fontsize=4.75, fontweight="bold", color=C_DP, ha="left", va="bottom",
        arrowprops=dict(arrowstyle="->", color=C_DP, lw=0.85, shrinkA=1.5, shrinkB=2.2),
    )

    for ax, title, ylabel in [
        (ax1, "(a) Peak HBM (L=8K, $k_{\\mathrm{priv}}=1$)", "Peak HBM (GiB)"),
        (ax2, "(b) E2E Throughput", "Throughput (tok/s)"),
    ]:
        ax.set_title(title, pad=3, fontsize=6.7)
        ax.set_ylabel(ylabel, fontsize=6.5)
        ax.set_xlabel("Batch Size $B$", fontsize=6.3)
        ax.set_xticks(x)
        ax.set_xticklabels([str(b) for b in batches], fontsize=6.0)
        clean_ax(ax)

    ax1.set_xlim(-0.35, 4.45)
    ax1.set_ylim(0, 48.0)
    ax2.set_xlim(-0.35, 4.45)
    ax2.set_ylim(0, 148.0)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.13),
               ncol=2, columnspacing=0.75, handletextpad=0.35, fontsize=5.6)

    save_dual(fig, out_dir, "fig01_teaser_wall", manifest, sources,
              "Page 1 Teaser: A100-40GB L=8K k_priv=1 equal-length 64-tok Peak HBM & E2E Throughput vs CoW-pLLM FP32 and live pLLM v0.6.0")


# ---------------------------------------------------------------------------
# Fig. 2 (Double-Column Motivation, Page 3): Memory Wall, Swamping, Stalls
# ---------------------------------------------------------------------------
def gen_fig02_motivation(out_dir: Path, manifest: List[Dict[str, Any]]) -> None:
    s_t2_a = "results/round3/a100/w5/m1_tails/m1_t2_antiswamp_records.jsonl"
    s_t2_g = "results/round3/g4/w5/m1_tails/m1_t2_antiswamp_records.jsonl"
    s_hw_l = "results/round4/l4_gate/hw_model/r4_hw_summary.json"
    s_hw_a = "results/round4/a100/hw_model/r4_hw_summary.json"
    s_hw_g = "results/round4/g4/hw_model/r4_hw_summary.json"

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(FULL_W, 2.22), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.07, h_pad=0.04, wspace=0.07)

    # (a) Analytical Fast-Weight Memory Wall (6 TTT layers, C=1024)
    models = [
        ("Qwen3-4B",  2560, 9728),
        ("Llama-8B",  4096, 14336),
        ("Qwen3-14B", 5120, 17408),
    ]
    primal_fp32 = [6 * dm * df * 4 / (1024 ** 2) for _, dm, df in models]
    primal_bf16 = [6 * dm * df * 2 / (1024 ** 2) for _, dm, df in models]
    dual_1k     = [6 * 1024 * (dm + df) * 2 / (1024 ** 2) for _, dm, df in models]

    xm = np.arange(len(models))
    w = 0.27
    bw = 0.23
    b1 = ax1.bar(xm - w, primal_fp32, width=bw, color=C_COW_PLLM, hatch="...", label="Primal FP32 (pLLM)")
    b2 = ax1.bar(xm,     primal_bf16, width=bw, color=C_COW_RW,   hatch="xxx", label="Primal BF16 (RW-TTT)")
    b3 = ax1.bar(xm + w, dual_1k,     width=bw, color=C_DP,       hatch="///", label="Dual Page (C=1K, Ours)")
    for bars, col, dx in [(b1, C_COW_PLLM, 0.0), (b2, C_COW_RW, 0.0), (b3, C_DP, 0.035)]:
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2 + dx, h + 38, f"{h:.0f}", ha="center", va="bottom",
                     fontsize=5.4, color=col, fontweight="bold" if col == C_DP else "normal")
    ax1.annotate("7.7×\nsmaller", xy=(2 + w, dual_1k[2] + 220), xytext=(2.32, 1340),
                 ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=C_DP,
                 bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.90),
                 arrowprops=dict(arrowstyle="->", color=C_DP, lw=0.85, shrinkA=1.5, shrinkB=2.0))
    ax1.set_xticks(xm)
    ax1.set_xticklabels([m[0] for m in models], fontsize=6.4)
    ax1.set_xlim(-0.50, 2.66)
    ax1.set_ylabel("Per-Request State (MiB)")
    ax1.set_ylim(0, 2520)
    ax1.set_title("(a) State Size (6 TTT Layers)", pad=4, fontsize=7.3)
    ax1.legend(loc="upper left", fontsize=5.4, handlelength=1.15)
    clean_ax(ax1)

    # (b) Real 36-Layer BF16 Mantissa Swamping (4K - 64K)
    t2_rows = sorted(load_jsonl(DUALPAGE_ROOT / s_t2_a) + load_jsonl(DUALPAGE_ROOT / s_t2_g),
                     key=lambda r: int(r["prompt_len"]))
    t2_lens = [int(r["prompt_len"]) for r in t2_rows]
    dp_cos = [float(r["dp_delta_cosine_vs_pllm"]) for r in t2_rows]
    bf_cos = [float(r["bf16_delta_cosine_vs_pllm"]) for r in t2_rows]
    xt = np.arange(len(t2_lens))

    ax2.plot(xt, dp_cos, marker="o", color=C_DP, lw=1.7, ms=4.2, label="DualPage (FP32 Accum.)")
    ax2.plot(xt, bf_cos, marker="s", ls="--", color=C_COW_PLLM, lw=1.45, ms=3.9, label="BF16 Primal")
    ax2.fill_between(xt, bf_cos, dp_cos, color=C_RED, alpha=0.09)
    pt_pos = {
        0: (0.08,  bf_cos[0] + 0.055, "left",   "bottom"),
        1: (1.06,  bf_cos[1] + 0.055, "center", "bottom"),
        2: (2.22,  bf_cos[2] - 0.030, "left",   "top"),
        3: (3.00,  bf_cos[3] + 0.058, "center", "bottom"),
        4: (4.00,  bf_cos[4] - 0.065, "center", "top"),
    }
    for i, yc in enumerate(bf_cos):
        tx, ty, ha, va = pt_pos[i]
        ax2.text(tx, ty, f"{yc:.2f}", ha=ha, va=va, fontsize=5.7, color=C_COW_PLLM, fontweight="bold")
    ax2.text(2.0, 1.055, "Exact parity: max|Δlogit| = 0.0", ha="center", va="bottom", fontsize=5.7,
             color=C_DP, fontweight="bold")
    ax2.set_xticks(xt)
    ax2.set_xticklabels([f"{L // 1024}K" for L in t2_lens])
    ax2.set_xlim(-0.48, 4.48)
    ax2.set_xlabel("Context Length (36-Layer Qwen3-4B)")
    ax2.set_ylabel("ΔW Cosine vs. FP32 Oracle")
    ax2.set_ylim(0.0, 1.18)
    ax2.set_title("(b) BF16 Swamping (4K–64K)", pad=4, fontsize=7.3)
    ax2.legend(loc="lower left", bbox_to_anchor=(0.0, 0.0), fontsize=5.3, handlelength=1.2)
    clean_ax(ax2)

    # (c) Real Triton Proton PC Sampling Warp Stalls across 3 GPUs
    hw_l = load_json(DUALPAGE_ROOT / s_hw_l)
    hw_a = load_json(DUALPAGE_ROOT / s_hw_a)
    hw_g = load_json(DUALPAGE_ROOT / s_hw_g)
    gpu_entries = [("L4", hw_l), ("A100", hw_a), ("RTX PRO\n6000", hw_g)]
    cats = ["stalled_long_scoreboard", "stalled_short_scoreboard", "stalled_barrier"]
    cat_labels = ["Long Scoreboard (Mem.)", "Short Scoreboard", "Barrier", "Other"]
    cat_colors = [C_DP, C_COW_PLLM, C_DP_ALT, "#CCCCCC"]

    yp = np.arange(len(gpu_entries))
    left = np.zeros(len(gpu_entries))
    for ci, cat in enumerate(cats):
        vals = np.array([
            float((hw["proton_summary"]["pcsampling_stall_breakdown"]["stall_pct"]).get(cat, 0.0))
            for _, hw in gpu_entries
        ])
        ax3.barh(yp, vals, left=left, height=0.50, color=cat_colors[ci], edgecolor="white", lw=0.5, label=cat_labels[ci])
        for yi, (lv, v) in enumerate(zip(left, vals)):
            if v >= 14.5:
                fs_lbl = 4.9 if v < 17.5 else 5.9
                ax3.text(lv + v / 2.0, yi, f"{v:.1f}%", ha="center", va="center",
                         fontsize=fs_lbl, color="white", fontweight="bold")
        left += vals
    other = np.maximum(0.0, 100.0 - left)
    ax3.barh(yp, other, left=left, height=0.50, color=cat_colors[3], edgecolor="white", lw=0.5, label=cat_labels[3])

    ax3.set_yticks(yp)
    ax3.set_yticklabels([g for g, _ in gpu_entries], fontsize=6.2)
    ax3.set_xlim(0, 100)
    ax3.set_ylim(-0.55, 2.95)
    ax3.set_xlabel("Proton PC-Sampled Warp Stalls (%)")
    ax3.set_title("(c) Memory-Stall Dominance", pad=4, fontsize=7.3)
    ax3.legend(loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=2, fontsize=5.2, columnspacing=0.5, handlelength=1.0)
    clean_ax(ax3, grid_axis="x")

    save_dual(fig, out_dir, "fig02_motivation_walls", manifest,
              [s_t2_a, s_t2_g, s_hw_l, s_hw_a, s_hw_g],
              "Motivation 3-panel: (a) Analytical fast-weight footprint, (b) Real 36-layer 4K-64K BF16 swamping, (c) Real Triton Proton PC-sampled warp stalls")


# ---------------------------------------------------------------------------
# Fig. 3 (Double-Column System Architecture Overview, Page 4)
# ---------------------------------------------------------------------------
def gen_fig03_architecture(out_dir: Path, manifest: List[Dict[str, Any]]) -> None:
    fig, ax = plt.subplots(figsize=(FULL_W, 2.95))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")

    def box(x, y, w, h, fc, ec, lw=0.85, ls="-", r=0.7):
        p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.22,rounding_size={r}",
                           facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls)
        ax.add_patch(p)
        return p

    def badge(x, y, num, fc="#1B365D"):
        ax.add_patch(mpatches.Circle((x, y), radius=1.35, facecolor=fc, edgecolor="white", lw=0.6, zorder=8))
        ax.text(x, y, num, ha="center", va="center", color="white", fontsize=6.0, fontweight="bold", zorder=9)

    def arrow(x1, y1, x2, y2, col="#333333", ls="-", lw=0.9):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.25", color=col, lw=lw, ls=ls))

    # Tier 1: Serving Workload / Continuous Batching Frontend
    box(0.8, 37.2, 98.4, 6.0, "#F4F7FA", "#5C646C", lw=0.8)
    ax.text(2.4, 41.3, "Continuous-Batching TTT Workloads", fontsize=7.0, fontweight="bold", color="#1B365D")
    ax.text(2.4, 38.6, "Shared-Prefix Trees (Best-of-N)   |   Speculative Rollback   |   Open-Loop Heterogeneous Streams   |   Select-TTT & Ridge-TTT",
            fontsize=5.8, color="#333333")
    badge(96.8, 40.3, "1")

    # Tier 2 Left: Analytical Model & Cost-Aware Control Plane (§3 & §5)
    box(0.8, 17.5, 42.2, 16.8, "#FFF8F3", C_DP, lw=0.95)
    ax.text(2.4, 32.4, "Cost-Aware Control Plane (§3, §5)", fontsize=6.9, fontweight="bold", color=C_DP)
    badge(40.8, 32.5, "2", fc=C_DP)

    box(2.2, 25.0, 18.8, 5.8, "white", C_DP, lw=0.65)
    ax.text(11.6, 29.0, "Crossover Model", ha="center", fontsize=6.0, fontweight="bold", color="#222222")
    ax.text(11.6, 26.5, "$T^*_{\\mathrm{eff}}(B_a)$ & $\\rho_{\\mathrm{L2}}^{\\mathrm{ncu}}$", ha="center", fontsize=5.6, color="#444444")

    box(22.4, 25.0, 19.2, 5.8, "white", C_DP, lw=0.65)
    ax.text(32.0, 29.0, "Online Ski-Rental", ha="center", fontsize=6.0, fontweight="bold", color="#222222")
    ax.text(32.0, 26.5, "Zero-Oracle + Dual Guards", ha="center", fontsize=5.3, color="#444444")

    box(2.2, 18.6, 39.4, 5.2, "#FFF0E5", C_DP_ALT, lw=0.65)
    ax.text(21.9, 22.1, "Sync Anchor Promotion & Hard-Sparse Mask", ha="center", fontsize=5.8, fontweight="bold", color="#8A4B08")
    ax.text(21.9, 19.9, "Zero-copy fork (ref++)  •  Exact rollback (ref--)  •  Top-k skip", ha="center", fontsize=5.3, color="#444444")

    # Tier 2 Right: Unified Dual-Representation Paged HBM Pool (§4.1)
    box(45.2, 17.5, 54.0, 16.8, "#F1F6FA", C_COW_PLLM, lw=0.95)
    ax.text(46.8, 32.4, "Unified Dual-Representation HBM Pool (§4.1)", fontsize=6.9, fontweight="bold", color=C_COW_PLLM)
    badge(96.8, 32.5, "3", fc=C_COW_PLLM)

    ax.text(46.6, 28.4, "HBM:", fontsize=5.8, fontweight="bold", color="#333333", va="center")
    box(52.2, 26.8, 11.2, 3.2, "#D9E8F5", C_COW_PLLM, lw=0.6, r=0.3)
    ax.text(57.8, 28.4, "KV Pages", ha="center", va="center", fontsize=5.6, fontweight="bold", color="#1B365D")
    box(64.2, 26.8, 12.2, 3.2, "#FDE4D3", C_DP, lw=0.6, r=0.3)
    ax.text(70.3, 28.4, "Anchors $W_a$", ha="center", va="center", fontsize=5.6, fontweight="bold", color=C_DP)
    box(77.2, 26.8, 12.2, 3.2, "#D8F3E8", C_COW_RW, lw=0.6, r=0.3)
    ax.text(83.3, 28.4, "Dual Pages", ha="center", va="center", fontsize=5.6, fontweight="bold", color="#0F5C56")
    box(90.2, 26.8, 7.6, 3.2, "#EEEEEE", "#666666", lw=0.6, ls="--", r=0.3)
    ax.text(94.0, 28.4, "Tail", ha="center", va="center", fontsize=5.6, color="#444444")

    box(46.6, 18.6, 51.2, 7.0, "white", "#9AA5B1", lw=0.6, r=0.4)
    ax.text(47.6, 24.0, "Dual Page Table ($P_{\\mathrm{phys}}=128$ tok, 18 MiB/sub-page, immutable):",
            fontsize=5.4, fontweight="bold", color="#1B365D")
    ax.text(47.6, 21.8, "Req A -> Anchor W0(ref=2) + [P0(ref=2), P1(ref=1)] + Tail T1",
            fontsize=5.15, family="monospace", color="#222222")
    ax.text(47.6, 19.7, "Req B -> Anchor W0(ref=2) + [P0(ref=2), P2(ref=1)] + Tail T2",
            fontsize=5.15, family="monospace", color="#222222")

    # Tier 3: FlashDualTTT Kernel & Zero-Sync 2-Graph Execution Layer (§4.2-4.3)
    box(0.8, 1.2, 98.4, 13.0, "#F2FAF7", C_COW_RW, lw=0.95)
    ax.text(2.4, 12.4, "GPU Execution Layer: FlashDualTTT Kernel & Zero-Sync 2-Graph Dispatcher (§4.2–§4.3)",
            fontsize=6.9, fontweight="bold", color="#0F5C56")
    badge(96.8, 12.4, "4", fc="#0F5C56")

    box(2.2, 2.3, 30.8, 8.6, "white", C_COW_RW, lw=0.7)
    ax.text(17.6, 9.3, "FlashDualTTT (Triton, 0 Spills)", ha="center", fontsize=5.9, fontweight="bold", color="#0F5C56")
    ax.text(17.6, 6.4, "L2 Shared Broadcast ($\\rho_{\\mathrm{L2}}\\approx 0.99$)\nSplit-T • FP32 Reg Accum",
            ha="center", va="center", fontsize=5.3, color="#333333")
    ax.text(17.6, 3.3, "7.75× less DRAM • 153–405% HBM", ha="center", fontsize=5.2, fontweight="bold", color=C_DP)

    box(34.6, 2.3, 30.8, 8.6, "white", C_COW_PLLM, lw=0.7)
    ax.text(50.0, 9.3, "Zero-Sync 2-Graph Dispatcher", ha="center", fontsize=5.9, fontweight="bold", color=C_COW_PLLM)
    ax.text(50.0, 6.4, "G1: Fast Decode (0-FLOP commit)\nG2: Boundary Exact FP32 Clipping",
            ha="center", va="center", fontsize=5.3, color="#333333")
    ax.text(50.0, 3.3, "Removes 17.29× stall • 0 syncs", ha="center", fontsize=5.2, fontweight="bold", color=C_COW_PLLM)

    box(67.0, 2.3, 30.8, 8.6, "white", "#5C646C", lw=0.7)
    ax.text(82.4, 9.3, "Algorithm–System Co-Design", ha="center", fontsize=5.9, fontweight="bold", color="#222222")
    ax.text(82.4, 6.4, "Hard-Sparse Select-TTT (Linear)\nClosed-Form Ridge Anchor (0 B ΔW)",
            ha="center", va="center", fontsize=5.3, color="#333333")
    ax.text(82.4, 3.3, "Qwen3 • Llama-8B • Mistral-7B", ha="center", fontsize=5.2, fontweight="bold", color="#444444")

    arrow(21.9, 37.0, 21.9, 34.5, "#333333")
    arrow(72.2, 37.0, 72.2, 34.5, "#333333")
    arrow(43.2, 26.0, 45.0, 26.0, C_DP)
    arrow(50.0, 17.3, 50.0, 14.5, C_COW_PLLM)
    arrow(17.6, 17.3, 17.6, 14.5, C_COW_RW)
    arrow(3.4, 14.5, 3.4, 17.3, C_DP, ls="--", lw=0.85)
    ax.text(4.3, 15.6, "Online Telemetry", fontsize=5.2, color=C_DP, style="italic")

    save_dual(fig, out_dir, "fig03_architecture_overview", manifest,
              ["src/dualpage/memory/manager.py", "src/dualpage/kernels/flash_dual_ttt.py"],
              "DualPage 3-tier system architecture overview with unified HBM pool bar, concrete page table, and telemetry feedback")


# ---------------------------------------------------------------------------
# Fig. 4 (Single-Column 2D Phase Diagram, Page 4): Contention & Crossover
# ---------------------------------------------------------------------------
def gen_fig04_phase_diagram(out_dir: Path, manifest: List[Dict[str, Any]]) -> None:
    s_hw_g = "results/round4/g4/hw_model/r4_hw_summary.json"
    hw_g = load_json(DUALPAGE_ROOT / s_hw_g)
    pd2 = hw_g["phase_diagram_2d"]
    cells = pd2["cells"]

    bgs = sorted({round(float(c["shared_branch_factor"]), 2) for c in cells})
    lens = sorted({int(c["context_len"]) for c in cells})
    mat = np.full((len(lens), len(bgs)), np.nan)
    cell_lu: Dict[Tuple[int, float], List[float]] = defaultdict(list)
    for c in cells:
        sp = c.get("speedup_dual_vs_primal")
        if sp is not None:
            cell_lu[(int(c["context_len"]), round(float(c["shared_branch_factor"]), 2))].append(float(sp))
    for ri, L in enumerate(lens):
        for ci, bg in enumerate(bgs):
            vals = cell_lu.get((L, bg))
            if vals:
                mat[ri, ci] = float(statistics.median(vals))

    fig, ax = plt.subplots(figsize=(COL_W, 2.52), constrained_layout=True)
    cmap = soft_rdylbu_cmap()
    vmin, vmax = 0.10, 1.90
    im = ax.imshow(mat, aspect="auto", origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
    cbar = fig.colorbar(im, ax=ax, fraction=0.055, pad=0.03)
    cbar.set_label("Dual / CoW-pLLM Speedup (×)", fontsize=6.4)
    cbar.ax.tick_params(labelsize=6.0)

    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    for ri in range(len(lens)):
        for ci in range(len(bgs)):
            v = mat[ri, ci]
            if not math.isnan(v):
                reg = "Dual" if v >= 1.1 else ("Primal" if v <= 0.9 else "Hybrid")
                txt_col = contrast_text_color(cmap(norm(v)), threshold=0.45)
                ax.text(ci, ri, f"{v:.2f}×\n{reg}", ha="center", va="center",
                        fontsize=5.35, color=txt_col, fontweight="bold")

    l_star = float(pd2.get("analytic_crossover_context_len", 4053.33))
    ax.axhspan(-0.84, -0.50, facecolor="#EBF4FB", edgecolor="none", zorder=0)
    ax.axhline(-0.50, color="#222222", ls="--", lw=1.15, zorder=3)
    ax.text((len(bgs) - 1) / 2.0, -0.67,
            f"Analytical $L^*_{{\\mathrm{{FP32}}}}={l_star:,.0f}$ tok  (Dual < $L^*$)",
            ha="center", va="center", fontsize=5.2, fontweight="bold", color="#1B365D", zorder=4)

    ax.set_xlim(-0.5, len(bgs) - 0.5)
    ax.set_ylim(-0.84, len(lens) - 0.5)
    ax.set_xticks(np.arange(len(bgs)))
    ax.set_xticklabels([f"{bg:g}" for bg in bgs], fontsize=6.4)
    ax.set_yticks(np.arange(len(lens)))
    ax.set_yticklabels([f"{L // 1024}K" for L in lens], fontsize=6.4)
    ax.set_xlabel("Shared Branch Factor $B_g = B / G$")
    ax.set_ylabel("Committed Context Length $L$")
    ax.set_title("2D Dual–Primal Phase (RTX PRO 6000)", pad=4, fontsize=7.0)
    ax.grid(False)

    save_dual(fig, out_dir, "fig04_phase_diagram_model", manifest, [s_hw_g],
              "2D Dual-vs-Primal hardware-measured contention phase diagram on RTX PRO 6000 with analytical crossover L*=4053 tok")


# ---------------------------------------------------------------------------
# Fig. 5b (Standalone Right-Half Vector Bar Chart for Double-Column Fig. 5)
# Pairs beside PaperBanana fig05a_kernel_microarch
# ---------------------------------------------------------------------------
def gen_fig05b_2graph_overhead(out_dir: Path, manifest: List[Dict[str, Any]]) -> None:
    s_l4_p = "results/round2/l4_pilot/m5/m5_t1_vs_t2_records.jsonl"
    s_l4_v = "results/round2/l4_verify/m5/m5_t1_vs_t2_records.jsonl"
    s_a100 = "results/round2/a100_control/m5/m5_t1_vs_t2_records.jsonl"
    s_g4   = "results/round2/g4_marathon/m5/m5_t1_vs_t2_records.jsonl"

    l4_p   = {(r["track"], r["chunk_size"]): r for r in load_jsonl(DUALPAGE_ROOT / s_l4_p)}
    l4_v   = {(r["track"], r["chunk_size"]): r for r in load_jsonl(DUALPAGE_ROOT / s_l4_v)}
    a100_r = {(r["track"], r["chunk_size"], r["batch_size"]): r for r in load_jsonl(DUALPAGE_ROOT / s_a100)}
    g4_r   = {(r["track"], r["chunk_size"], r["batch_size"]): r for r in load_jsonl(DUALPAGE_ROOT / s_g4)}

    groups = [
        ("L4\n(1-Graph)", float(l4_p[("T1", 1024)]["amortized_tpot_ms"]), float(l4_p[("T2", 1024)]["amortized_tpot_ms"])),
        ("L4\n(2-Graph)", float(l4_v[("T1", 1024)]["amortized_tpot_ms"]), float(l4_v[("T2", 1024)]["amortized_tpot_ms"])),
        ("A100\n(2-Graph)", float(a100_r[("T1", 1024, 16)]["amortized_tpot_ms"]), float(a100_r[("T2", 1024, 16)]["amortized_tpot_ms"])),
        ("RTX PRO 6000\n(2-Graph)", float(g4_r[("T1", 1024, 16)]["amortized_tpot_ms"]), float(g4_r[("T2", 1024, 16)]["amortized_tpot_ms"])),
    ]
    xg = np.arange(len(groups))
    wb = 0.34
    t1_vals = [g[1] for g in groups]
    t2_vals = [g[2] for g in groups]

    fig, ax_bar = plt.subplots(figsize=(2.60, 2.35), constrained_layout=True)

    ax_bar.bar(xg - wb / 2, t1_vals, width=wb, color=C_COW_PLLM, hatch="...", label="Track T1 (0-FLOP)")
    ax_bar.bar(xg + wb / 2, t2_vals, width=wb, color=C_DP,       hatch="///", label="Track T2 (FP32 Clip)")

    for i, (nm, v1, v2) in enumerate(groups):
        ratio = v2 / v1
        lbl = f"{ratio:.2f}×" if ratio > 2.0 else f"+{(ratio - 1.0) * 100:.1f}%"
        col = C_RED if ratio > 2.0 else C_DP
        ax_bar.text(i + wb / 2, v2 * 1.18, lbl, ha="center", va="bottom",
                    fontsize=5.6, fontweight="bold", color=col)

    sp_l4 = t2_vals[0] / t2_vals[1]
    ax_bar.annotate(
        f"{sp_l4:.2f}×\nfaster",
        xy=(1 + wb / 2, t2_vals[1] * 1.78),
        xytext=(1.32, 145.0),
        fontsize=5.8, fontweight="bold", color=C_DP, ha="center", va="bottom",
        arrowprops=dict(arrowstyle="->", color=C_DP, lw=0.9, shrinkA=1.5, shrinkB=2.0),
    )

    ax_bar.set_yscale("log")
    ax_bar.set_ylim(1.2, 1450)
    ax_bar.set_xlim(-0.52, 3.55)
    ax_bar.set_xticks(xg)
    ax_bar.set_xticklabels([g[0] for g in groups], fontsize=5.3)
    ax_bar.set_ylabel("Amortized Latency (ms, log)", fontsize=6.7)
    ax_bar.set_title("(b) Track T2 Overhead (C=1024, B=16)", pad=4, fontsize=7.0)
    ax_bar.legend(loc="upper right", fontsize=5.4, handlelength=1.15)
    clean_ax(ax_bar)

    save_dual(fig, out_dir, "fig05b_2graph_overhead", manifest, [s_l4_p, s_l4_v, s_a100, s_g4],
              "Standalone Fig. 5(b): Track T1 vs T2 amortized overhead across L4 (1-Graph vs 2-Graph), A100, and RTX PRO 6000")


# ---------------------------------------------------------------------------
# Fig. 5 (Legacy Combined Diagram+Bar, only generated with --legacy-diagrams)
# ---------------------------------------------------------------------------
def gen_fig05_kernel_microarch(out_dir: Path, manifest: List[Dict[str, Any]]) -> None:
    s_l4_p = "results/round2/l4_pilot/m5/m5_t1_vs_t2_records.jsonl"
    s_l4_v = "results/round2/l4_verify/m5/m5_t1_vs_t2_records.jsonl"
    s_a100 = "results/round2/a100_control/m5/m5_t1_vs_t2_records.jsonl"
    s_g4   = "results/round2/g4_marathon/m5/m5_t1_vs_t2_records.jsonl"

    fig = plt.figure(figsize=(FULL_W, 2.40), constrained_layout=True)
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.25, 1.0])
    ax_diag = fig.add_subplot(gs[0, 0])
    ax_bar = fig.add_subplot(gs[0, 1])

    ax_diag.set_xlim(0, 100)
    ax_diag.set_ylim(0, 50)
    ax_diag.axis("off")
    ax_diag.set_title("(a) FlashDualTTT Tile & Zero-Sync 2-Graph Dispatch", pad=3, fontsize=7.4)

    def dbox(x, y, w, h, fc, ec, txt, sub="", fs=5.5, bold=True, ls="-"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.22,rounding_size=0.8",
                           facecolor=fc, edgecolor=ec, lw=0.75, linestyle=ls)
        ax_diag.add_patch(p)
        if sub:
            ax_diag.text(x + w / 2, y + h * 0.67, txt, ha="center", va="center",
                         fontsize=fs, fontweight="bold" if bold else "normal", color="#111111")
            ax_diag.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center",
                         fontsize=fs - 0.55, color="#444444")
        else:
            ax_diag.text(x + w / 2, y + h / 2, txt, ha="center", va="center",
                         fontsize=fs, fontweight="bold" if bold else "normal", color="#111111")

    dbox(0.8, 31.0, 21.6, 14.8, "#F0F6FA", C_COW_PLLM, "Paged Read", "BF16 $(Z_p,Y_p)$\nL2 Broadcast", fs=5.4)
    dbox(26.2, 31.0, 21.8, 14.8, "#FFF4EC", C_DP, "Phase 1: Dot", "$s_p = z_r Z_{r,p}^\\top$\nBT=8, K=512", fs=5.4)
    dbox(51.8, 31.0, 23.0, 14.8, "#E8F8F2", C_COW_RW, "Phase 2: FP32", "$acc += \\eta_p s_p Y_p$\n0 Spills, 2KB SMEM", fs=5.3)
    dbox(78.6, 31.0, 20.6, 14.8, "#F5F5F5", "#444444", "Split-T Red.", "$\\times W_{\\mathrm{tgt}} + z W_a^\\top$\nB×S≈512 CTAs", fs=5.3)

    for x1, x2 in [(22.7, 25.9), (48.3, 51.5), (75.1, 78.3)]:
        ax_diag.annotate("", xy=(x2, 38.4), xytext=(x1, 38.4),
                         arrowprops=dict(arrowstyle="-|>,head_length=0.38,head_width=0.22", color="#333333", lw=0.85))

    ax_diag.plot([0.8, 99.2], [26.8, 26.8], color="#CCCCCC", ls="--", lw=0.6)

    ax_diag.text(1.2, 23.3, "1-Graph (Host Sync Fallback):", fontsize=5.6, fontweight="bold", color=C_RED)
    for i in range(4):
        dbox(1.2 + i * 24.4, 15.6, 10.6, 5.6, "#FADBD8", C_RED, "Sync", fs=5.0, bold=True)
        dbox(12.6 + i * 24.4, 15.6, 11.4, 5.6, "#EEEEEE", "#666666", "Eager T2", fs=4.9, bold=False)

    ax_diag.text(1.2, 11.4, "DualPage 2-Graph (Zero-Sync Fast Path):", fontsize=5.6, fontweight="bold", color=C_DP)
    for i in range(6):
        dbox(1.2 + i * 13.5, 3.0, 12.6, 6.2, "#FDE4D3", C_DP, f"G1 (t={i+1})", fs=5.1, bold=True)
    dbox(82.8, 3.0, 16.2, 6.2, "#D9E8F5", C_COW_PLLM, "G2: Clip", "t mod C=0", fs=5.0, bold=True)

    # (b) Real Track T2 1-Graph vs 2-Graph & Cross-Gen Amortized Overhead
    l4_p   = {(r["track"], r["chunk_size"]): r for r in load_jsonl(DUALPAGE_ROOT / s_l4_p)}
    l4_v   = {(r["track"], r["chunk_size"]): r for r in load_jsonl(DUALPAGE_ROOT / s_l4_v)}
    a100_r = {(r["track"], r["chunk_size"], r["batch_size"]): r for r in load_jsonl(DUALPAGE_ROOT / s_a100)}
    g4_r   = {(r["track"], r["chunk_size"], r["batch_size"]): r for r in load_jsonl(DUALPAGE_ROOT / s_g4)}

    groups = [
        ("L4\n(1-Graph)", float(l4_p[("T1", 1024)]["amortized_tpot_ms"]), float(l4_p[("T2", 1024)]["amortized_tpot_ms"])),
        ("L4\n(2-Graph)", float(l4_v[("T1", 1024)]["amortized_tpot_ms"]), float(l4_v[("T2", 1024)]["amortized_tpot_ms"])),
        ("A100\n(2-Graph)", float(a100_r[("T1", 1024, 16)]["amortized_tpot_ms"]), float(a100_r[("T2", 1024, 16)]["amortized_tpot_ms"])),
        ("Blackwell\n(2-Graph)", float(g4_r[("T1", 1024, 16)]["amortized_tpot_ms"]), float(g4_r[("T2", 1024, 16)]["amortized_tpot_ms"])),
    ]
    xg = np.arange(len(groups))
    wb = 0.34
    t1_vals = [g[1] for g in groups]
    t2_vals = [g[2] for g in groups]

    ax_bar.bar(xg - wb / 2, t1_vals, width=wb, color=C_COW_PLLM, hatch="...", label="Track T1 (0-FLOP)")
    ax_bar.bar(xg + wb / 2, t2_vals, width=wb, color=C_DP,       hatch="///", label="Track T2 (FP32 Clip)")

    for i, (nm, v1, v2) in enumerate(groups):
        ratio = v2 / v1
        lbl = f"{ratio:.2f}×" if ratio > 2.0 else f"+{(ratio - 1.0) * 100:.1f}%"
        col = C_RED if ratio > 2.0 else C_DP
        ax_bar.text(i + wb / 2, v2 * 1.15, lbl, ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=col)

    sp_l4 = t2_vals[0] / t2_vals[1]
    ax_bar.annotate(f"{sp_l4:.2f}×\nfaster", xy=(1 + wb / 2, t2_vals[1] * 1.68), xytext=(1.15, 130.0),
                    fontsize=6.0, fontweight="bold", color=C_DP, ha="center",
                    arrowprops=dict(arrowstyle="->", color=C_DP, lw=0.9))

    ax_bar.set_yscale("log")
    ax_bar.set_ylim(1.5, 950)
    ax_bar.set_xticks(xg)
    ax_bar.set_xticklabels([g[0] for g in groups], fontsize=6.2)
    ax_bar.set_ylabel("Amortized Latency (ms, log)")
    ax_bar.set_title("(b) Track T2 Overhead (C=1024, B=16)", pad=3, fontsize=7.4)
    ax_bar.legend(loc="upper right", fontsize=5.8)
    clean_ax(ax_bar)

    save_dual(fig, out_dir, "fig05_kernel_microarch", manifest, [s_l4_p, s_l4_v, s_a100, s_g4],
              "FlashDualTTT streaming tile & 2-Graph dispatch microarchitecture + real T1 vs T2 overhead across L4, A100, Blackwell")


# ---------------------------------------------------------------------------
# Fig. 6 (Double-Column Kernel Roofline, ncu Calibration & Optimization Ladder)
# ---------------------------------------------------------------------------
def gen_fig06_hw_counters_roofline_ladder(out_dir: Path, manifest: List[Dict[str, Any]]) -> None:
    s_hw = {
        "l4_gate": ("results/round4/l4_gate/hw_model/r4_hw_summary.json", "results/round4/l4_gate/hw_model/r4_hw_records.jsonl"),
        "a100":    ("results/round4/a100/hw_model/r4_hw_summary.json",    "results/round4/a100/hw_model/r4_hw_records.jsonl"),
        "g4":      ("results/round4/g4/hw_model/r4_hw_summary.json",      "results/round4/g4/hw_model/r4_hw_records.jsonl"),
    }
    s_rf = {
        "l4_gate": "results/round2/l4_pilot/m5/m5_roofline_records.jsonl",
        "a100":    "results/round2/a100_control/m5/m5_roofline_records.jsonl",
        "g4":      "results/round2/g4_marathon/m5/m5_roofline_records.jsonl",
    }

    hw_summaries = {g: load_json(DUALPAGE_ROOT / sp) for g, (sp, _) in s_hw.items()}
    hw_records   = {g: load_jsonl(DUALPAGE_ROOT / rp) for g, (_, rp) in s_hw.items()}
    ncu_cals     = {g: calibrate_ncu_informed_model(hw_summaries[g], hw_records[g]) for g in s_hw}

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(FULL_W, 2.20), gridspec_kw={"width_ratios": [0.95, 1.18, 0.98]}, constrained_layout=True
    )
    fig.set_constrained_layout_pads(w_pad=0.06, h_pad=0.04, wspace=0.07)

    # (a) 4-Stage Kernel Optimization Ladder (SMaT Fig. 2 style)
    stage_lbls = ["S0\nNaive", "S1\n+Triton", "S2\n+L2", "S3\n+2-Graph"]
    xs = np.arange(4)
    w = 0.25
    for gi, gkey in enumerate(["l4_gate", "a100", "g4"]):
        st = hw_summaries[gkey]["optimization_ladder"]["stages"][:4]
        tot = hw_summaries[gkey]["optimization_ladder"]["total_speedup_vs_stage0"]
        meds = [float(s["median_ms"]) for s in st]
        errs = [max(0.0, float(s.get("ci95_high_ms", s["median_ms"])) - float(s["median_ms"])) for s in st]
        off = (gi - 1) * w
        ax1.bar(xs + off, meds, yerr=errs, capsize=1.5, width=w * 0.92,
                color=GPU_STYLE[gkey]["color"], hatch=GPU_STYLE[gkey]["hatch"],
                label=f"{GPU_STYLE[gkey]['tag']} ({tot:.1f}×)")
        ax1.text(xs[3] + off, meds[3] * 1.28, f"{meds[3]:.2f}", ha="center", va="bottom",
                 fontsize=5.4, fontweight="bold", color=GPU_STYLE[gkey]["color"], rotation=90)
    ax1.set_yscale("log")
    ax1.set_ylim(0.18, 44)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(stage_lbls, fontsize=5.8)
    ax1.set_ylabel("Median Latency (ms, log)")
    ax1.set_title("(a) 4-Stage Kernel Ladder", pad=4, fontsize=7.2)
    ax1.legend(loc="upper right", fontsize=5.1, handlelength=1.1)
    clean_ax(ax1)

    # (b) Real ncu DRAM Bytes vs Model (RTX PRO 6000) + 3-GPU honest held-out R^2 & MAPE box
    rows_lat = hw_summaries["g4"]["stencil_table2_ncu_vs_model"]["rows"]
    rows_ncu = ncu_cals["g4"]["ncu_informed"]["stencil_table2"]["rows"]
    ncu_pred = {r["probe_name"]: r["pred_dram_bytes"] for r in rows_ncu}
    keep_names = [
        ("ncu_unshared_B8_L8192_G8",         "No Share\nB=8"),
        ("ncu_shared_B8_L8192_G1",           "Shared\nB=8"),
        ("ncu_shared_B16_L8192_G1",          "Shared\nB=16"),
        ("ncu_t2_subpage_graph_B8_L8192_G1", "Track T2\nB=8"),
        ("ncu_hardsparse_skip50_B8_L8192_G8", "Sparse\n50%"),
        ("ncu_hardsparse_skip75_B8_L8192_G8", "Sparse\n75%"),
    ]
    lu_lat = {r["probe_name"]: r for r in rows_lat}
    meas_mb, lat_mb, cal_mb, xlbls = [], [], [], []
    for pname, short in keep_names:
        r = lu_lat.get(pname)
        if not r or r.get("measured_dram_bytes") is None:
            continue
        xlbls.append(short)
        meas_mb.append(float(r["measured_dram_bytes"]) / 1e6)
        lat_mb.append(float(r["pred_dram_bytes"]) / 1e6)
        cal_mb.append(float(ncu_pred.get(pname, r["pred_dram_bytes"])) / 1e6)

    g4_lat_err = float(ncu_cals["g4"]["latency_only"]["ncu_dram_mape_pct"])
    g4_cal_err = float(ncu_cals["g4"]["ncu_informed"]["ncu_dram_mape_pct"])
    dram_drop_x = meas_mb[0] / max(1e-6, meas_mb[1])
    sh_b8_l2 = float(lu_lat["ncu_shared_B8_L8192_G1"].get("measured_l2_hit_pct") or 0.0)

    xn = np.arange(len(xlbls))
    wn = 0.26
    ax2.bar(xn - wn, meas_mb, width=wn, color=C_COW_PLLM, hatch="...", label="Measured ncu DRAM")
    ax2.bar(xn,      lat_mb,  width=wn, color=C_DP_ALT,   hatch="\\\\", label=f"Latency-Only ({g4_lat_err:.1f}% err)")
    ax2.bar(xn + wn, cal_mb,  width=wn, color=C_DP,       hatch="///", label=f"ncu-Calibrated ({g4_cal_err:.2f}% err)")
    ax2.annotate(
        f"−{dram_drop_x:.2f}× DRAM\n(L2 hit {sh_b8_l2:.1f}%)",
        xy=(1 - wn, meas_mb[1] + 25),
        xytext=(1 - wn - 0.16, 860),
        fontsize=5.0, fontweight="bold", color=C_DP, ha="left", va="bottom",
        arrowprops=dict(arrowstyle="->", color=C_DP, lw=0.85, relpos=(0.08, 0.0), shrinkA=1.5, shrinkB=2.0),
    )

    l4_ni = ncu_cals["l4_gate"]["ncu_informed"]
    l4_lo = ncu_cals["l4_gate"]["latency_only"]
    a1_ni = ncu_cals["a100"]["ncu_informed"]
    g4_ni = ncu_cals["g4"]["ncu_informed"]
    l4_dr2 = float(l4_ni["heldout_r2"]) - float(l4_lo["heldout_r2"])
    cal_box = (
        f"Held-out (ncu-cal):\n"
        f"L4 $R^2$={l4_ni['heldout_r2']:.4f} ({l4_dr2:+.4f})\n"
        f"A100 / RTX MAPE: {a1_ni['heldout_mape_pct']:.2f}% / {g4_ni['heldout_mape_pct']:.2f}%"
    )
    ax2.text(
        0.98, 0.69, cal_box, transform=ax2.transAxes,
        ha="right", va="top", fontsize=4.65, linespacing=1.18,
        bbox=dict(boxstyle="round,pad=0.18", fc="#F7F9FB", ec="#CBD5E1", lw=0.5),
    )

    ax2.set_xticks(xn)
    ax2.set_xticklabels(xlbls, fontsize=5.0)
    ax2.set_ylabel("DRAM Traffic (MB / launch)")
    ax2.set_ylim(0, 2320)
    ax2.set_title("(b) ncu DRAM (RTX PRO 6000)", pad=4, fontsize=7.2)
    ax2.legend(loc="upper right", fontsize=4.9, handlelength=1.05)
    clean_ax(ax2)

    # (c) 3-Gen Roofline Effective Bandwidth
    gpu_order = [("l4_gate", "L4\n(300 GB/s)", 300.0), ("a100", "A100\n(1,555 GB/s)", 1555.0), ("g4", "RTX PRO 6000\n(1,792 GB/s)", 1792.0)]
    nonsh_bw, bcast_bw, hbm_peaks = [], [], []
    for gkey, _, pk in gpu_order:
        rows = load_jsonl(DUALPAGE_ROOT / s_rf[gkey])
        ns = max(float(r["effective_bw_gbps"]) for r in rows if r.get("subtest") in ("split_sweep", "tile_sweep") and r.get("status") == "ok")
        bc = max(float(r["effective_bw_gbps"]) for r in rows if r.get("subtest") == "l2_broadcast" and r.get("status") == "ok")
        nonsh_bw.append(ns); bcast_bw.append(bc); hbm_peaks.append(pk)

    xr = np.arange(len(gpu_order))
    wr = 0.27
    bw = 0.22
    ax3.bar(xr - wr, hbm_peaks, width=bw, color="#CCCCCC", label="HBM Peak Spec")
    ax3.bar(xr,      nonsh_bw,  width=bw, color=C_COW_PLLM, hatch="...", label="Unshared Split-T")
    ax3.bar(xr + wr, bcast_bw,  width=bw, color=C_DP,       hatch="///", label="Shared L2 Broadcast")
    for i, (pk, ns, bc) in enumerate(zip(hbm_peaks, nonsh_bw, bcast_bw)):
        ax3.text(i + wr, bc + 90, f"{bc:.0f}\n({bc/pk*100:.0f}%)", ha="center", va="bottom",
                 fontsize=5.3, fontweight="bold", color=C_DP)
        dx_ns = -0.045 if i in (0, 2) else -0.015
        ax3.text(i + dx_ns, ns + 85, f"{ns/pk*100:.0f}%", ha="center", va="bottom",
                 fontsize=4.75, fontweight="bold", color=C_COW_PLLM)
    ax3.set_xticks(xr)
    ax3.set_xticklabels([x[1] for x in gpu_order], fontsize=5.5)
    ax3.set_xlim(-0.55, 2.55)
    ax3.set_ylabel("Effective Bandwidth (GB/s)")
    ax3.set_ylim(0, 5550)
    ax3.set_title("(c) 3-Gen Roofline (0 Spills)", pad=4, fontsize=7.2)
    ax3.legend(loc="upper left", fontsize=5.2, handlelength=1.15)
    clean_ax(ax3)

    srcs = [v[0] for v in s_hw.values()] + [v[1] for v in s_hw.values()] + list(s_rf.values())
    save_dual(fig, out_dir, "fig06_hw_counters_roofline_ladder", manifest, srcs,
              "Kernel evaluation: (a) 4-stage clock-locked optimization ladder, (b) Real ncu DRAM & 3-GPU held-out R2/MAPE, (c) 3-gen roofline effective bandwidth")


# ---------------------------------------------------------------------------
# Fig. 7 (Double-Column Equal-Length 64-tok H2H vs pLLM v0.6.0 & Pure TTT Memory)
# ---------------------------------------------------------------------------
def gen_fig07_upstream_pllm_and_vllm(out_dir: Path, manifest: List[Dict[str, Any]]) -> None:
    """Equal-length 64-token 4-regime head-to-head on A100 + RTX PRO 6000 Blackwell."""
    r6 = DUALPAGE_ROOT / "results/round6_remediation"
    sources = [_rel_or_str(p) for gpu in ("a100", "g4") for p in b1_sources(r6, gpu)]
    s_vllm = "results/round4/a100/vllm_cal/smoke_qwen3_4b/r4_vllm_calibration_summary.json"

    lu_a = dedup_b1_records(load_b1(r6, "a100"))
    lu_g = dedup_b1_records(load_b1(r6, "g4"))
    vsum = load_json(DUALPAGE_ROOT / s_vllm)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(FULL_W, 2.26), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.06, h_pad=0.04, wspace=0.07)

    # --- (a) RTX PRO 6000 4-Regime E2E Throughput & TTFT Attribution (B=32) ---
    # Shared regimes lead on the left; zero-sharing Disjoint boundary sits on the far right past a dashed separator.
    regimes = [
        ("pc=0",     16384, "$k_{\\mathrm{priv}}=0$\n(L=16K)"),
        ("pc=1",     16384, "$k_{\\mathrm{priv}}=1$\n(L=16K)"),
        ("pc=2",     16384, "$k_{\\mathrm{priv}}=2$\n(L=16K)"),
        ("disjoint", 8192,  "Disjoint\n(L=8K)"),
    ]
    bks_a = [
        ("dp_ca_skirental",    "DualPage (Ours)",              C_DP,       "///"),
        ("cow_pllm_fp32",      "CoW-pLLM FP32",                C_COW_PLLM, "..."),
        ("cow_rw_ttt_bf16",    COW_RW_LABEL,                  C_COW_RW,   "\\\\"),
        ("upstream_pllm_fp32", "pLLM v0.6.0",                  C_PLLM,     ""),
    ]
    # Fail-closed weight-hash & revision lock across all local RTX B=32 regimes (incl. 5-backend disjoint 8K backfill)
    local_bks_fig7 = ("dp_ca_skirental", "cow_pllm_fp32", "cow_rw_ttt_bf16")
    seen_wsha, seen_revs = set(), set()
    for pm, plen, _ in regimes:
        for bk in local_bks_fig7:
            rec = lu_g.get((bk, pm, plen, 32))
            if not rec or rec.get("status") != "ok":
                raise ValueError(f"[Fig7a] Missing/failed local RTX B=32 cell: {(bk, pm, plen, 32)}")
            if rec.get("ttt_weights_verified") is not True:
                raise ValueError(f"[Fig7a] Unverified adapter provenance for {(bk, pm, plen, 32)}")
            if int(rec.get("n_spills", 0) or 0) != 0:
                raise ValueError(f"[Fig7a] Non-zero spills on {(bk, pm, plen, 32)}: {rec.get('n_spills')}")
            seen_wsha.add(rec.get("ttt_weights_sha256"))
            seen_revs.add(rec.get("model_revision"))
    if len(seen_wsha) != 1 or len(seen_revs) != 1:
        raise ValueError(f"[Fig7a] Heterogeneous local adapter provenance: sha={seen_wsha}, rev={seen_revs}")

    xa = np.array([0.0, 1.0, 2.0, 3.22])
    wa = 0.19
    group_max = [0.0] * len(regimes)
    for bi, (bk, lbl, col, ht) in enumerate(bks_a):
        vals = []
        for ri, (pm, plen, _) in enumerate(regimes):
            r = lu_g.get((bk, pm, plen, 32))
            v = float(r["e2e_tok_s"]) if (r and r.get("status") == "ok") else 0.0
            vals.append(v)
            group_max[ri] = max(group_max[ri], v)
        off = (bi - 1.5) * wa
        if bk == "cow_rw_ttt_bf16":
            ax1.bar(
                xa + off, vals, width=wa * 0.90,
                facecolor="#D7F3EA", edgecolor=col, linestyle="--", linewidth=0.75,
                hatch=ht, label=lbl, zorder=3,
            )
        else:
            ax1.bar(xa + off, vals, width=wa * 0.90, color=col, hatch=ht, label=lbl, zorder=3)
    ax1.axvline(2.61, color="#6B7280", ls="--", lw=0.85, zorder=2)
    ax1.text(
        3.22, 248.0, "No-Sharing\nBoundary", ha="center", va="top",
        fontsize=4.55, style="italic", color="#4B5563", linespacing=1.05,
        bbox=dict(boxstyle="round,pad=0.14", fc="#F9FAFB", ec="#D1D5DB", lw=0.45),
    )
    for ri, (pm, plen, _) in enumerate(regimes):
        r_dp = lu_g.get(("dp_ca_skirental", pm, plen, 32))
        r_up = lu_g.get(("upstream_pllm_fp32", pm, plen, 32))
        if r_dp and r_up and r_dp.get("status") == "ok" and r_up.get("status") == "ok":
            e2e_x = float(r_dp["e2e_tok_s"]) / float(r_up["e2e_tok_s"])
            ttft_x = float(r_up["ttft_ms"]) / float(r_dp["ttft_ms"])
            lbl_top = f"{e2e_x:.2f}×" if pm == "disjoint" else f"{e2e_x:.2f}×\n({ttft_x:.1f}× TTFT)"
            ax1.text(
                float(xa[ri]),
                group_max[ri] + 5.5,
                lbl_top,
                ha="center", va="bottom",
                fontsize=4.65, fontweight="bold", color=C_DP, linespacing=0.95,
            )
    ax1.set_xticks(xa)
    ax1.set_xticklabels([r[2] for r in regimes], fontsize=5.3)
    ax1.set_ylabel("E2E Throughput (tok/s)")
    ax1.set_ylim(0, 278)
    ax1.set_title("(a) RTX PRO 6000 4-Regime (B=32)", pad=4, fontsize=7.0)
    clean_ax(ax1)

    # --- (b) Pure Decode TPOT vs Batch Size on A100 8K & RTX PRO 6000 16K ---
    batches = [1, 4, 8, 16, 32]
    xb = np.arange(len(batches))
    tpot_series = [
        (lu_g, "dp_ca_skirental",    "pc=1", 16384, "RTX PRO 6000 DualPage (16K)", C_DP,       "o", "-",  1.65),
        (lu_g, "upstream_pllm_fp32", "pc=1", 16384, "RTX PRO 6000 pLLM (16K)",     C_PLLM,     "s", "--", 1.35),
        (lu_a, "dp_ca_skirental",    "pc=1", 8192,  "A100 DualPage (8K)",          C_COW_RW,   "^", "-",  1.40),
        (lu_a, "upstream_pllm_fp32", "pc=1", 8192,  "A100 pLLM (8K)",              C_COW_PLLM, "D", ":",  1.25),
    ]
    for lu_src, bk, pm, plen, lbl, col, mk, ls, lw in tpot_series:
        xt, yt = [], []
        for i, b in enumerate(batches):
            r = lu_src.get((bk, pm, plen, b))
            if r and r.get("status") == "ok":
                xt.append(i); yt.append(float(r["decode_tpot_ms"]))
        ax2.plot(xt, yt, color=col, marker=mk, ls=ls, lw=lw, ms=3.5, label=lbl)

    g_dp32 = lu_g[("dp_ca_skirental", "pc=1", 16384, 32)]
    g_up32 = lu_g[("upstream_pllm_fp32", "pc=1", 16384, 32)]
    tpot_x_g = float(g_up32["decode_tpot_ms"]) / float(g_dp32["decode_tpot_ms"])
    ax2.annotate(
        f"{tpot_x_g:.2f}× lower\nTPOT (B=32)",
        xy=(4.0, float(g_dp32["decode_tpot_ms"]) + 4.5),
        xytext=(2.35, 198.0),
        fontsize=5.0, fontweight="bold", color=C_DP, ha="center", va="bottom",
        arrowprops=dict(arrowstyle="->", color=C_DP, lw=0.85, shrinkA=1.5, shrinkB=2.2),
    )
    ax2.scatter([4], [296.0], marker="x", s=28, color=C_RED, lw=1.3, zorder=6)
    ax2.text(3.86, 296.0, "A100 pLLM\nOOM (B=32)", color=C_RED, fontsize=4.65, fontweight="bold", ha="right", va="center", linespacing=0.95)

    ax2.set_xticks(xb)
    ax2.set_xticklabels([str(b) for b in batches], fontsize=5.9)
    ax2.set_xlabel("Concurrent Batch Size $B$ ($k_{\\mathrm{priv}}=1$)")
    ax2.set_ylabel("Decode TPOT (ms)")
    ax2.set_ylim(0, 355)
    ax2.set_title("(b) Decode TPOT vs. Batch Size", pad=4, fontsize=7.0)
    ax2.legend(loc="upper left", fontsize=4.55, handlelength=1.15, borderpad=0.2, frameon=True)
    clean_ax(ax2)

    # --- (c) Peak HBM & Pure TTT State Footprint (Unified Binary GiB, B=32) ---
    mem_slots = [
        (lu_a, "pc=1", 8192,  "$k_{\\mathrm{priv}}=1$"),
        (lu_a, "pc=2", 8192,  "$k_{\\mathrm{priv}}=2$"),
        (lu_g, "pc=0", 16384, "$k_{\\mathrm{priv}}=0$"),
        (lu_g, "pc=1", 16384, "$k_{\\mathrm{priv}}=1$"),
        (lu_g, "pc=2", 16384, "$k_{\\mathrm{priv}}=2$"),
    ]
    mem_bks = [
        ("dp_ca_skirental",    "DualPage (Ours)", C_DP,       "///"),
        ("cow_pllm_fp32",      "CoW-pLLM FP32",   C_COW_PLLM, "..."),
        ("upstream_pllm_fp32", "pLLM v0.6.0",     C_PLLM,     ""),
    ]
    xc = np.array([0.0, 1.0, 2.25, 3.25, 4.25])
    wc = 0.25
    for bi, (bk, lbl, col, ht) in enumerate(mem_bks):
        tot_gib, ttt_gib, sts = [], [], []
        for lu_src, pm, plen, _ in mem_slots:
            r = lu_src.get((bk, pm, plen, 32))
            if r and r.get("status") == "ok":
                tot_gib.append(float(r["peak_vram_mb"]) / 1024.0)
                ttt_gib.append(_extract_b1_ttt_gib(r))
                sts.append("ok")
            else:
                tot_gib.append(0.0)
                ttt_gib.append(0.0)
                sts.append("oom")
        off = (bi - 1) * wc
        bars = ax3.bar(xc + off, tot_gib, width=wc * 0.88, color=col, hatch=ht, alpha=0.92)
        ax3.bar(xc + off, ttt_gib, width=wc * 0.88, color="#1F2937", alpha=0.25, edgecolor="none", zorder=4)
        for ci, (b_obj, tv, st) in enumerate(zip(bars, tot_gib, sts)):
            cx = b_obj.get_x() + b_obj.get_width() / 2.0
            if st == "oom":
                mark_oom_bar(ax3, cx, y_base=2.2, fontsize=4.6, dy=2.2)
            elif bk in ("dp_ca_skirental", "upstream_pllm_fp32") and ci >= 2:
                ax3.text(cx, tv + 1.4, f"{tv:.0f}", ha="center", va="bottom",
                         fontsize=4.7, fontweight="bold" if bk == "dp_ca_skirental" else "normal",
                         color=C_DP if bk == "dp_ca_skirental" else "#1E3A8A")

    ax3.axvline(1.625, color="#999999", ls=":", lw=0.85, zorder=2)
    ax3.text(0.50, -0.16, "A100 (L=8K)", ha="center", va="top", transform=ax3.get_xaxis_transform(),
             fontsize=5.5, fontweight="bold", color="#222222")
    ax3.text(3.25, -0.16, "RTX PRO 6000 (L=16K)", ha="center", va="top", transform=ax3.get_xaxis_transform(),
             fontsize=5.5, fontweight="bold", color="#222222")

    up_ttt_bytes = int(lu_g[("upstream_pllm_fp32", "pc=0", 16384, 32)]["pllm_ttt_state_bytes"])
    up_ttt_gib = up_ttt_bytes / (1024.0 ** 3)
    up_ttt_gb = up_ttt_bytes / 1e9
    pairs = [p for p in vsum["calibration_summary"]["pairs"] if p.get("both_collected")]
    rats = [float(p["vllm_to_dp_tok_s_ratio"]) for p in pairs]
    vllm_gm = math.exp(sum(math.log(r) for r in rats) / len(rats)) if rats else 1.0
    ax3.text(
        0.02, 0.97,
        f"Shaded = pure TTT state\npLLM (B=32): {up_ttt_gib:.1f} GiB ({up_ttt_gb:.1f} GB)\n"
        f"vLLM 0.36 (No TTT UPD): {vllm_gm:.2f}×",
        transform=ax3.transAxes, ha="left", va="top", fontsize=4.55, linespacing=1.15,
        bbox=dict(boxstyle="round,pad=0.18", fc="#F7F9FB", ec="#CBD5E1", lw=0.5),
    )
    ax3.set_xticks(xc)
    ax3.set_xticklabels([m[3] for m in mem_slots], fontsize=5.1)
    ax3.set_ylabel("Peak HBM (GiB)")
    ax3.set_ylim(0, 108)
    ax3.set_title("(c) HBM & Pure TTT State (B=32)", pad=4, fontsize=7.0)
    clean_ax(ax3)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.11),
               ncol=4, columnspacing=0.9, handletextpad=0.35, fontsize=5.8)

    save_dual(fig, out_dir, "fig07_upstream_pllm_and_vllm", manifest, [*sources, s_vllm],
              "Equal-length 64-tok 4-regime H2H vs pLLM v0.6.0 & CoW baselines on A100 + RTX PRO 6000 Blackwell")


# ---------------------------------------------------------------------------
# Round 7 Real Production Trace Fail-Closed Loader (76 Dual-GPU Runs + L2)
# ---------------------------------------------------------------------------
R7_EXPECTED_MODEL_REV = "db3abb638f0af403413c190401e986ebe6033580"
R7_EXPECTED_WEIGHTS_SHA = "d397b47ae30264277d15ebb4ceb3d878faa9a7c26307ba7eea272295be030d61"
R7_ALLOWED_BASELINES = {"dp_ca_skirental", "cow_pllm_fp32", "cow_rw_ttt_bf16", "dualpage_autopromo"}


def _resolve_r7_l2_path(gpu_tag: str) -> Path:
    candidates = [
        DUALPAGE_ROOT / f"results/round7_real_trace/{gpu_tag}/r7_l2_requests_{gpu_tag}.jsonl.gz",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Round 7 L2 file missing for {gpu_tag}. Place a local replay "
        f"in results/round7_real_trace/{gpu_tag}/r7_l2_requests_{gpu_tag}.jsonl.gz."
    )


def load_validated_r7_dual_gpu() -> Dict[str, Dict[str, Any]]:
    """Fail-closed loader for Round 7 dual-GPU (RTX PRO 6000 + A100-40GB) 76-run matrix."""
    out: Dict[str, Dict[str, Any]] = {}
    for gpu_tag in ("g4", "a100"):
        l1_rel = f"results/round7_real_trace/{gpu_tag}/r7_l1_records_{gpu_tag}.jsonl"
        l1_path = DUALPAGE_ROOT / l1_rel
        if not l1_path.exists():
            raise FileNotFoundError(f"Missing Round 7 L1 artifact: {l1_path}")
        l1 = load_jsonl(l1_path)
        if len(l1) != 38:
            raise ValueError(f"Fail-closed R7 symmetry error ({gpu_tag}): expected 38 L1 rows, got {len(l1)}")

        git_commits = set()
        pe_count = 0
        for r in l1:
            if r.get("model_revision") != R7_EXPECTED_MODEL_REV:
                raise ValueError(f"R7 provenance mismatch ({gpu_tag}): model_revision={r.get('model_revision')}")
            if r.get("ttt_weights_sha256") != R7_EXPECTED_WEIGHTS_SHA or not r.get("ttt_weights_verified"):
                raise ValueError(f"R7 weights SHA mismatch ({gpu_tag}): {r.get('record_key')}")
            if r.get("baseline") not in R7_ALLOWED_BASELINES:
                raise ValueError(f"R7 unexpected baseline ({gpu_tag}): {r.get('baseline')}")
            if not r.get("zero_output_truncation") or int(r.get("truncated_requests", -1)) != 0:
                raise ValueError(f"R7 truncation violation ({gpu_tag}): {r.get('record_key')}")
            if int(r.get("n_spills", -1)) != 0:
                raise ValueError(f"R7 nonzero spill ({gpu_tag}): {r.get('record_key')} spills={r.get('n_spills')}")
            if int(r.get("cow_snapshot_bytes_peak", -1)) != 0:
                raise ValueError(f"R7 nonzero CoW snapshot ({gpu_tag}): {r.get('record_key')}")
            git_commits.add(r.get("git_commit"))
            if r.get("status") == "pool_exhausted":
                if r.get("baseline") != "dualpage_autopromo" or r.get("pool_regime") != "same_pool":
                    raise ValueError(f"R7 unexpected pool_exhausted ({gpu_tag}): {r.get('record_key')}")
                pe_count += 1
            elif r.get("status") == "collected":
                if float(r.get("cg_replay_frac", 0.0)) < 0.95:
                    raise ValueError(f"R7 low CG replay ({gpu_tag}): {r.get('record_key')}")
            else:
                raise ValueError(f"R7 invalid status ({gpu_tag}): {r.get('record_key')} -> {r.get('status')}")

        if len(git_commits) != 1 or pe_count != 1:
            raise ValueError(f"R7 commit/exhaustion invariant failed ({gpu_tag}): commits={git_commits}, pe={pe_count}")

        # Verify exact 3-slice Mooncake knee and 3-seed Qwen-Coder knee symmetry across 3 core policies
        core_3 = {"dp_ca_skirental", "cow_pllm_fp32", "cow_rw_ttt_bf16"}
        for wl, exp_slices in (
            ("Mooncake-ToolAgent", {"S1", "S2", "S3"}),
            ("Qwen-Bailian-Coder", {"seed42", "seed123", "seed777"}),
        ):
            knee = [r for r in l1 if r["workload"] == wl and r["is_knee"] and r["pool_regime"] == "standard_pool"]
            for bk in core_3:
                got = {str(r["slice_id"]) for r in knee if r["baseline"] == bk}
                if got != exp_slices:
                    raise ValueError(f"R7 knee symmetry failed ({gpu_tag} {wl} {bk}): {got} != {exp_slices}")

        l2_path = _resolve_r7_l2_path(gpu_tag)
        l2 = load_jsonl_gz(l2_path)
        if len(l2) != 2631:
            raise ValueError(f"Fail-closed R7 L2 row count ({gpu_tag}): expected 2631, got {len(l2)}")
        l2_by_rk: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for row in l2:
            l2_by_rk[row["record_key"]].append(row)

        out[gpu_tag] = {"l1": l1, "l2": l2, "l2_by_rk": l2_by_rk, "l1_rel": l1_rel}
    return out


def _r7_itl_slo_pct(l2_rows: List[Dict[str, Any]], thresh_ms: float) -> float:
    vals = [float(x["per_req_itl_p95_ms"]) for x in l2_rows if x.get("per_req_itl_p95_ms") is not None]
    if not vals:
        raise ValueError("Empty L2 per_req_itl_p95_ms list")
    return sum(1 for v in vals if v <= thresh_ms) / len(vals) * 100.0


# ---------------------------------------------------------------------------
# Fig. 8 (Double-Column Serving: Round 7 Real Production Traces — Heterogeneous 3-Panel)
# ---------------------------------------------------------------------------
def gen_fig08_slo_goodput_and_serving(out_dir: Path, manifest: List[Dict[str, Any]]) -> None:
    """Round 7 real production trace serving (experiment specification heterogeneous 3-panel):
    (a) Mooncake FAST'25 Tool-Agent ribbon line plot (ITL-SLO <=60ms, RTX PRO 6000);
    (b) Qwen-Bailian Coder pooled 3-seed E2E ITL ECDF (n=127, RTX PRO 6000);
    (c) Cross-trace Peak HBM & dual-GPU tight-pool controller ablation (w/o Ctrl).
    """
    r7 = load_validated_r7_dual_gpu()
    g4_l1, g4_l2 = r7["g4"]["l1"], r7["g4"]["l2_by_rk"]
    a1_l1, a1_l2 = r7["a100"]["l1"], r7["a100"]["l2_by_rk"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(FULL_W, 2.34), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.06, h_pad=0.04, wspace=0.07)

    core_styles = [
        ("dp_ca_skirental", "DualPage (Ours)",              C_DP,       "o", "-",  1.75, 1.00),
        ("cow_pllm_fp32",   "CoW-pLLM FP32",                C_COW_PLLM, "s", "-",  1.35, 0.95),
        ("cow_rw_ttt_bf16", COW_RW_LABEL,                  C_COW_RW,   "^", "--", 1.10, 0.80),
    ]

    # ------------------------------------------------------------------
    # (a) Mooncake FAST'25 Tool-Agent Ribbon Line Plot (RTX PRO 6000)
    # ------------------------------------------------------------------
    mc_g4 = [r for r in g4_l1 if r["workload"] == "Mooncake-ToolAgent" and r["pool_regime"] == "standard_pool"]
    mc_qps = sorted({float(r["qps"]) for r in mc_g4})
    knee_q_mc = 1.00
    slo_thresh_g4 = 60.0

    mc_stats: Dict[str, Dict[float, Tuple[float, float]]] = defaultdict(dict)
    for bk, bl, col, mk, ls, lw, alp in core_styles:
        xs, ys = [], []
        for q in mc_qps:
            rows_q = [r for r in mc_g4 if r["baseline"] == bk and abs(float(r["qps"]) - q) < 1e-6]
            vals = [_r7_itl_slo_pct(g4_l2[r["record_key"]], slo_thresh_g4) for r in rows_q]
            mu = statistics.mean(vals)
            sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
            mc_stats[bk][q] = (mu, sd)
            xs.append(q)
            ys.append(mu)

        ax1.plot(
            xs, ys, color=col, marker=mk, ls=ls, lw=lw, alpha=alp,
            ms=3.6 if bk == "dp_ca_skirental" else 3.1,
            markeredgecolor="white", markeredgewidth=0.4,
            label=bl, zorder=5 if bk == "dp_ca_skirental" else 4,
        )
        # Soft translucent confidence ribbon centered cleanly at the 3-slice knee (zero vertical error-bar clutter)
        mu_k, sd_k = mc_stats[bk][knee_q_mc]
        dx_rib = {"dp_ca_skirental": -0.025, "cow_pllm_fp32": 0.025, "cow_rw_ttt_bf16": 0.0}[bk]
        half_w = 0.085 if bk != "cow_rw_ttt_bf16" else 0.065
        ax1.fill_between(
            [knee_q_mc + dx_rib - half_w, knee_q_mc + dx_rib + half_w],
            [mu_k - sd_k, mu_k - sd_k],
            [mu_k + sd_k, mu_k + sd_k],
            color=col, alpha=0.17 if bk != "cow_rw_ttt_bf16" else 0.09,
            edgecolor=col if bk != "cow_rw_ttt_bf16" else "none",
            linewidth=0.55, linestyle="-" if bk == "dp_ca_skirental" else "--",
            zorder=2 if bk != "cow_rw_ttt_bf16" else 1,
        )

    # Highlight 3-slice knee zone cleanly at top right of vertical line
    ax1.axvline(knee_q_mc, color="#94A3B8", ls=":", lw=0.75, zorder=1)
    ax1.text(knee_q_mc + 0.04, 92.0, "3-slice knee\n(S1–S3 ±SD)", fontsize=4.4, color="#475569", ha="left", va="top", linespacing=1.08)

    dp_k_mu, dp_k_sd = mc_stats["dp_ca_skirental"][knee_q_mc]
    cw_k_mu, cw_k_sd = mc_stats["cow_pllm_fp32"][knee_q_mc]
    dp_mc_itl = statistics.mean(r["itl_p95_ms"] for r in mc_g4 if r["baseline"] == "dp_ca_skirental" and r["is_knee"])
    cw_mc_itl = statistics.mean(r["itl_p95_ms"] for r in mc_g4 if r["baseline"] == "cow_pllm_fp32" and r["is_knee"])
    mc_a1_dp = [_r7_itl_slo_pct(a1_l2[r["record_key"]], 100.0) for r in a1_l1 if r["workload"] == "Mooncake-ToolAgent" and r["is_knee"] and r["baseline"] == "dp_ca_skirental"]
    mc_a1_cw = [_r7_itl_slo_pct(a1_l2[r["record_key"]], 100.0) for r in a1_l1 if r["workload"] == "Mooncake-ToolAgent" and r["is_knee"] and r["baseline"] == "cow_pllm_fp32"]

    ax1.text(
        0.03, 0.04,
        f"Knee: {dp_k_mu:.1f}±{dp_k_sd:.1f}% vs. {cw_k_mu:.1f}±{cw_k_sd:.1f}% ({dp_k_mu / cw_k_mu:.2f}×)\n"
        f"E2E ITL P95: {dp_mc_itl:.1f} vs. {cw_mc_itl:.1f} ms (−{(1 - dp_mc_itl / cw_mc_itl)*100:.1f}%)\n"
        f"A100 (≤100 ms): {statistics.mean(mc_a1_dp):.0f}% vs. {statistics.mean(mc_a1_cw):.0f}% (+{statistics.mean(mc_a1_dp)-statistics.mean(mc_a1_cw):.1f} pp)",
        transform=ax1.transAxes, ha="left", va="bottom", fontsize=4.25, linespacing=1.18, color="#1F2937",
        bbox=dict(boxstyle="round,pad=0.17", fc="#FFF7ED", ec=C_DP, lw=0.55, alpha=0.95),
    )
    ax1.set_xticks(mc_qps)
    ax1.set_xticklabels([f"{q:.2f}{'*' if abs(q - knee_q_mc) < 1e-6 else ''}" for q in mc_qps], fontsize=5.8)
    ax1.set_xlim(0.25, 1.62)
    ax1.set_ylim(2, 95)
    ax1.set_xlabel("Scaled Arrival Rate (QPS; * = 3-slice)")
    ax1.set_ylabel("Per-Req ITL ≤ 60 ms (%)")
    ax1.set_title("(a) Mooncake FAST'25 Tool-Agent (RTX)", pad=4, fontsize=6.9)
    clean_ax(ax1)

    # ------------------------------------------------------------------
    # (b) Qwen-Bailian Coder Aggregated E2E ITL ECDF (Pooled 3 Seeds, n=127)
    # ------------------------------------------------------------------
    qc_g4_knee = [
        r for r in g4_l1
        if r["workload"] == "Qwen-Bailian-Coder" and r["is_knee"] and r["pool_regime"] == "standard_pool"
    ]
    pooled_g4: Dict[str, np.ndarray] = {}
    for bk, bl, col, mk, ls, lw, alp in core_styles:
        vals: List[float] = []
        for r in qc_g4_knee:
            if r["baseline"] == bk:
                vals.extend(float(x["per_req_itl_p95_ms"]) for x in g4_l2[r["record_key"]])
        if len(vals) != 127:
            raise ValueError(f"Expected n=127 pooled Qwen-Coder requests for {bk}, got {len(vals)}")
        arr = np.sort(np.array(vals, dtype=float))
        pooled_g4[bk] = arr
        cdf = np.arange(1, len(arr) + 1) / len(arr) * 100.0
        ax2.step(
            arr, cdf, where="post", color=col, ls=ls, lw=lw, alpha=alp,
            zorder=5 if bk == "dp_ca_skirental" else 4,
        )

    # Vertical SLO threshold reference lines
    ax2.axvline(60.0, color=C_RED, ls=":", lw=0.95, zorder=3)
    ax2.text(58.8, 96.5, "60 ms", color=C_RED, fontsize=4.8, fontweight="bold", ha="right", va="top")
    ax2.axvline(75.0, color="#64748B", ls=":", lw=0.75, zorder=2)
    ax2.text(76.0, 26.0, "75 ms", color="#64748B", fontsize=4.5, ha="left", va="bottom")

    dp_arr, cw_arr = pooled_g4["dp_ca_skirental"], pooled_g4["cow_pllm_fp32"]
    dp_le60 = float(np.mean(dp_arr <= 60.0) * 100.0)
    cw_le60 = float(np.mean(cw_arr <= 60.0) * 100.0)
    dp_p50, cw_p50 = float(np.percentile(dp_arr, 50)), float(np.percentile(cw_arr, 50))
    dp_p95, cw_p95 = float(np.percentile(dp_arr, 95)), float(np.percentile(cw_arr, 95))
    dp_s1 = [float(r["slo1_attainment"]) * 100.0 for r in qc_g4_knee if r["baseline"] == "dp_ca_skirental"]
    cw_s1 = [float(r["slo1_attainment"]) * 100.0 for r in qc_g4_knee if r["baseline"] == "cow_pllm_fp32"]

    ax2.annotate(
        f"+{dp_le60 - cw_le60:.1f} pp\n({dp_le60:.1f}% vs. {cw_le60:.1f}%)",
        xy=(60.0, (dp_le60 + cw_le60) / 2.0),
        xytext=(24.5, 67.0),
        fontsize=4.65, fontweight="bold", color=C_DP, ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.16", fc="#FFF7ED", ec=C_DP, lw=0.55),
        arrowprops=dict(arrowstyle="->", color=C_DP, lw=0.8, shrinkA=1.5, shrinkB=2.0),
    )
    ax2.text(
        0.97, 0.06,
        f"Pooled 3 seeds (n=127, 0% trunc.):\n"
        f"P50: {dp_p50:.1f} vs. {cw_p50:.1f} ms (−{(1 - dp_p50/cw_p50)*100:.1f}%)\n"
        f"P95: {dp_p95:.1f} vs. {cw_p95:.1f} ms (−{(1 - dp_p95/cw_p95)*100:.1f}%)\n"
        f"Joint SLO1: {statistics.mean(dp_s1):.1f}% vs. {statistics.mean(cw_s1):.1f}% (3/3)",
        transform=ax2.transAxes, ha="right", va="bottom", fontsize=4.25, linespacing=1.18, color="#1F2937",
        bbox=dict(boxstyle="round,pad=0.17", fc="#F8FAFC", ec="#CBD5E1", lw=0.5, alpha=0.95),
    )
    ax2.set_xlim(18, 92)
    ax2.set_ylim(0, 104)
    ax2.set_xlabel("Per-Request E2E P95 ITL (ms)")
    ax2.set_ylabel("Cumulative Requests (%)")
    ax2.set_title("(b) Qwen-Bailian Coder ECDF (RTX, n=127)", pad=4, fontsize=6.9)
    clean_ax(ax2)

    # ------------------------------------------------------------------
    # (c) Cross-Trace Peak HBM & Dual-GPU Tight-Pool Controller Ablation
    # ------------------------------------------------------------------
    g4_mc_dp_v = statistics.mean(r["peak_vram_gib"] for r in mc_g4 if r["baseline"] == "dp_ca_skirental" and r["is_knee"])
    g4_mc_cw_v = statistics.mean(r["peak_vram_gib"] for r in mc_g4 if r["baseline"] == "cow_pllm_fp32" and r["is_knee"])

    def _find_qc_s42(l1_rows: List[Dict[str, Any]], bk: str, preg: str) -> Dict[str, Any]:
        hits = [
            r for r in l1_rows
            if r["workload"] == "Qwen-Bailian-Coder" and r["is_knee"]
            and r["slice_id"] == "seed42" and r["baseline"] == bk and r["pool_regime"] == preg
        ]
        if len(hits) != 1:
            raise ValueError(f"Expected 1 Qwen-Coder s42 knee row for ({bk}, {preg}), got {len(hits)}")
        return hits[0]

    g4_qc_dp = _find_qc_s42(g4_l1, "dp_ca_skirental", "standard_pool")
    g4_qc_pe = _find_qc_s42(g4_l1, "dualpage_autopromo", "same_pool")
    g4_qc_sf = _find_qc_s42(g4_l1, "dualpage_autopromo", "safe_pool")
    g4_qc_cw = _find_qc_s42(g4_l1, "cow_pllm_fp32", "standard_pool")

    a1_qc_dp = _find_qc_s42(a1_l1, "dp_ca_skirental", "standard_pool")
    a1_qc_pe = _find_qc_s42(a1_l1, "dualpage_autopromo", "same_pool")
    a1_qc_sf = _find_qc_s42(a1_l1, "dualpage_autopromo", "safe_pool")
    a1_qc_cw = _find_qc_s42(a1_l1, "cow_pllm_fp32", "standard_pool")

    if g4_qc_pe["status"] != "pool_exhausted" or a1_qc_pe["status"] != "pool_exhausted":
        raise ValueError("Expected same_pool DualPage w/o Ctrl (Ablation) to report pool_exhausted on both GPUs")

    # 3 compact groups: Mooncake (RTX), Qwen-Coder (RTX), Qwen-Coder (A100)
    w3 = 0.195
    # Group 0 (Mooncake RTX, 2 lossless bars centered at x=0.0)
    x_mc = 0.0
    ax3.bar([x_mc - w3 * 0.55], [g4_mc_dp_v], width=w3 * 0.90, color=C_DP, hatch="///", zorder=3)
    ax3.bar([x_mc + w3 * 0.55], [g4_mc_cw_v], width=w3 * 0.90, color=C_COW_PLLM, hatch="...", zorder=3)
    ax3.text(x_mc - w3 * 0.55, g4_mc_dp_v + 1.2, f"{g4_mc_dp_v:.1f}", ha="center", va="bottom", fontsize=4.65, fontweight="bold", color=C_DP, rotation=90)
    ax3.text(x_mc + w3 * 0.55, g4_mc_cw_v + 1.2, f"{g4_mc_cw_v:.1f}", ha="center", va="bottom", fontsize=4.65, color=C_COW_PLLM, rotation=90)

    # Divider between cross-trace HBM and tight-pool ablation
    ax3.axvline(0.47, color="#CBD5E1", ls="--", lw=0.7, zorder=1)

    # Group 1 (Qwen-Coder RTX at x=1.08) and Group 2 (Qwen-Coder A100 at x=2.12)
    abl_groups = [
        (1.08, g4_qc_dp, g4_qc_pe, g4_qc_sf, g4_qc_cw),
        (2.12, a1_qc_dp, a1_qc_pe, a1_qc_sf, a1_qc_cw),
    ]
    for gx, r_dp, r_pe, r_sf, r_cw in abl_groups:
        offs = [-1.5 * w3, -0.5 * w3, 0.5 * w3, 1.5 * w3]
        v_dp = float(r_dp["peak_vram_gib"])
        ax3.bar([gx + offs[0]], [v_dp], width=w3 * 0.88, color=C_DP, hatch="///", zorder=3)
        ax3.text(gx + offs[0], v_dp + 1.2, f"{v_dp:.1f}", ha="center", va="bottom", fontsize=4.65, fontweight="bold", color=C_DP, rotation=90)

        cx_pe = gx + offs[1]
        ax3.plot(cx_pe, 3.8, marker="x", color=C_RED, ms=4.8, mew=1.45, zorder=6)
        ax3.text(cx_pe, 7.8, "Pool\nFull", ha="center", va="bottom", fontsize=4.35, fontweight="bold", color=C_RED, rotation=90, linespacing=0.92)

        v_sf = float(r_sf["peak_vram_gib"])
        ax3.bar([gx + offs[2]], [v_sf], width=w3 * 0.88, color=C_DP_ALT, hatch="\\\\\\", zorder=3)
        ax3.text(gx + offs[2], v_sf + 1.2, f"{v_sf:.1f}", ha="center", va="bottom", fontsize=4.65, color="#92400E", rotation=90)

        v_cw = float(r_cw["peak_vram_gib"])
        ax3.bar([gx + offs[3]], [v_cw], width=w3 * 0.88, color=C_COW_PLLM, hatch="...", zorder=3)
        ax3.text(gx + offs[3], v_cw + 1.2, f"{v_cw:.1f}", ha="center", va="bottom", fontsize=4.65, color=C_COW_PLLM, rotation=90)

    # Place ablation legend cleanly in empty upper-left above Mooncake bars; savings box in empty upper-right above A100 bars
    p_safe = mpatches.Patch(facecolor=C_DP_ALT, edgecolor="#222222", hatch="\\\\\\", linewidth=0.55, label="w/o Ctrl (Safe 76/46ch)")
    p_full = Line2D([0], [0], color="none", marker="x", markeredgecolor=C_RED, ms=4.6, mew=1.35, label="w/o Ctrl (Same Pool)")
    ax3.legend(handles=[p_safe, p_full], loc="upper left", bbox_to_anchor=(0.0, 1.00),
               fontsize=4.2, handlelength=1.0, handletextpad=0.32, borderpad=0.18)

    sav_rtx = float(g4_qc_sf["peak_vram_gib"]) - float(g4_qc_dp["peak_vram_gib"])
    sav_a1 = float(a1_qc_sf["peak_vram_gib"]) - float(a1_qc_dp["peak_vram_gib"])
    p_rtx = (1.0 - float(g4_qc_dp["pool_chunks"]) / float(g4_qc_sf["pool_chunks"])) * 100.0
    p_a1 = (1.0 - float(a1_qc_dp["pool_chunks"]) / float(a1_qc_sf["pool_chunks"])) * 100.0
    ax3.text(
        0.98, 0.97,
        f"vs. w/o Ctrl Safe:\nRTX −{sav_rtx:.1f} GiB (−{p_rtx:.0f}% pool)\nA100 −{sav_a1:.1f} GiB (−{p_a1:.0f}% pool)",
        transform=ax3.transAxes, ha="right", va="top", fontsize=3.95, linespacing=1.16, color="#1F2937",
        bbox=dict(boxstyle="round,pad=0.14", fc="#FFF7ED", ec=C_DP, lw=0.5, alpha=0.95),
    )
    ax3.set_xticks([x_mc, 1.08, 2.12])
    ax3.set_xticklabels(["Mooncake\n(RTX)", "Qwen-Coder\n(RTX, 24ch)", "Qwen-Coder\n(A100, 14ch)"], fontsize=5.2)
    ax3.set_xlim(-0.42, 2.60)
    ax3.set_ylim(0, 96.0)
    ax3.set_ylabel("Peak GPU HBM (GiB)")
    ax3.set_title("(c) Peak HBM & Tight-Pool Ablation", pad=4, fontsize=6.9)
    clean_ax(ax3)

    # Top shared figure legend: ONLY the 3 core serving policies (no AutoPromo pollution)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.11),
               ncol=3, columnspacing=1.35, handletextpad=0.4, fontsize=6.0)

    srcs = [r7["g4"]["l1_rel"], r7["a100"]["l1_rel"]]
    save_dual(
        fig, out_dir, "fig08_slo_goodput_and_serving", manifest, srcs,
        "Round 7 real production trace serving (0% output truncation, 100% unbiased sampling): "
        "(a) Mooncake FAST'25 Tool-Agent ribbon line plot, (b) Qwen-Bailian Coder pooled 3-seed E2E ITL ECDF (n=127), "
        "(c) cross-trace Peak HBM and dual-GPU tight-pool controller ablation (DualPage w/o Ctrl)."
    )



# ---------------------------------------------------------------------------
# Fig. 9 (Double-Column Quality & Algorithmic Generalization, Page 9)
# ---------------------------------------------------------------------------
def gen_fig09_quality_and_generalization(out_dir: Path, manifest: List[Dict[str, Any]]) -> None:
    s_sel = "results/round3/a100/w3/m1_select/m1_ruler13_generations.jsonl.gz"
    s_rid = "results/round3/a100/w4/llama_ridge/m1_ruler13_generations.jsonl.gz"
    s_b0  = "results/round6_remediation/g4/b0_parity_rerun/b0_parity_rerun_report.json"
    s_l8b = "results/round4/g4/quality_scout/llama8b_nhs/r4_quality_summary.json"
    s_m7b = "results/round4/g4/quality_scout/mistral7b_nhs/r4_quality_summary.json"
    s_4864 = "results/round3/g4/w5/m1_ruler_48k_64k/m1_ruler13_records.jsonl"

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(FULL_W, 2.20), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.06, h_pad=0.04, wspace=0.07)

    # (a) Hard-Sparse Select-TTT Accuracy vs Chunk Skip Ratio (preserves No TTT UPD verbatim!)
    sel_rows = load_jsonl_gz(DUALPAGE_ROOT / s_sel)
    skip_map = {
        (16384, "dualpage_tau2.0"): 0.0,
        (16384, "dualpage_tau2.0_k8"): (15 - 8) / 15.0 * 100.0,
        (16384, "dualpage_tau2.0_k4"): (15 - 4) / 15.0 * 100.0,
        (32768, "dualpage_tau2.0"): 0.0,
        (32768, "dualpage_tau2.0_k8"): (31 - 8) / 31.0 * 100.0,
        (32768, "dualpage_tau2.0_k4"): (31 - 4) / 31.0 * 100.0,
    }
    pt_cfg = {
        (16384, "Soft"): (1.5,  0.52, "left",   "bottom"),
        (16384, "k=8"):  (0.0,  0.55, "center", "bottom"),
        (16384, "k=4"):  (2.5,  0.48, "left",   "bottom"),
        (32768, "Soft"): (1.0, -0.58, "left",   "top"),
        (32768, "k=8"):  (-4.0,-0.62, "right",  "top"),
        (32768, "k=4"):  (-1.0,-0.62, "center", "top"),
    }
    for plen, col, mk, lbl in [(16384, C_DP, "o", "L=16K (n=104)"), (32768, C_COW_PLLM, "s", "L=32K (n=208)")]:
        sub = [r for r in sel_rows if int(r["prompt_len"]) == plen]
        st_acc = np.mean([float(r["accuracy"]) for r in sub if r["variant"] == "static"]) * 100.0
        ax1.axhline(st_acc, color=col, ls=":", lw=0.95, alpha=0.85)
        ax1.text(99.5, st_acc + (-0.28 if plen == 16384 else 0.16),
                 f"{st_acc:.1f}%", fontsize=4.9, color=col, ha="right",
                 va="top" if plen == 16384 else "bottom", alpha=0.92)
        xs_s, ys_s, tgs = [], [], []
        for vk, tg in [("dualpage_tau2.0", "Soft"), ("dualpage_tau2.0_k8", "k=8"), ("dualpage_tau2.0_k4", "k=4")]:
            acc = np.mean([float(r["accuracy"]) for r in sub if r["variant"] == vk]) * 100.0
            xs_s.append(skip_map[(plen, vk)]); ys_s.append(acc); tgs.append(tg)
        ax1.plot(xs_s, ys_s, color=col, marker=mk, lw=1.6, ms=4.2, label=lbl)
        for xi, yi, tg in zip(xs_s, ys_s, tgs):
            dx, dy, ha, va = pt_cfg[(plen, tg)]
            ax1.text(xi + dx, yi + dy, f"{tg}: {yi:.1f}%", fontsize=5.1, color=col,
                     ha=ha, va=va, fontweight="bold" if tg == "k=8" else "normal")
    h1, l1 = ax1.get_legend_handles_labels()
    h1.append(Line2D([0], [0], color="#555555", ls=":", lw=1.0))
    l1.append("Base (No TTT UPD)")
    ax1.set_xlim(-6, 102); ax1.set_ylim(77.4, 88.6)
    ax1.set_xlabel("Zero-Skipped TTT Chunks (%)")
    ax1.set_ylabel("RULER-13 Accuracy (%)")
    ax1.set_title("(a) Hard-Sparse Select-TTT", pad=4, fontsize=7.2)
    ax1.legend(h1, l1, loc="lower left", fontsize=5.1, handlelength=1.2)
    clean_ax(ax1)

    # (b) 32-Layer Llama-3.1-8B-NHS Closed-Form Ridge RULER-13 (preserves No TTT UPD verbatim!)
    rid_rows = load_jsonl_gz(DUALPAGE_ROOT / s_rid)
    lens_r = [8192, 16384, 32768]
    xr = np.arange(len(lens_r)); wr = 0.27
    r_specs = [
        ("dualpage_ridge",     "DualPage Ridge (0 B ΔW)", C_DP, "///"),
        ("official_ridge_ref", "Dense Ref. (1.41 GB)",    C_COW_PLLM, "..."),
        ("static",             "Base Model (No TTT UPD)", "#888888", ""),
    ]
    for vi, (vk, vl, col, ht) in enumerate(r_specs):
        vals = [np.mean([float(r["accuracy"]) for r in rid_rows if int(r["prompt_len"]) == L and r["variant"] == vk]) * 100.0
                for L in lens_r]
        bars = ax2.bar(xr + (vi - 1) * wr, vals, width=wr * 0.88, color=col, hatch=ht, label=vl)
        for bar, v in zip(bars, vals):
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.35, f"{v:.1f}",
                     ha="center", va="bottom", rotation=90,
                     fontsize=5.0, fontweight="bold" if vk == "dualpage_ridge" else "normal", color=col)
    dp32_r = np.mean([float(r["accuracy"]) for r in rid_rows if int(r["prompt_len"]) == 32768 and r["variant"] == "dualpage_ridge"]) * 100.0
    st32_r = np.mean([float(r["accuracy"]) for r in rid_rows if int(r["prompt_len"]) == 32768 and r["variant"] == "static"]) * 100.0
    ax2.annotate(
        f"+{dp32_r - st32_r:.2f} pp\n(155/156)",
        xy=(2 - wr, dp32_r + 3.6),
        xytext=(1.96, 98.2),
        ha="center", va="bottom", fontsize=5.0, fontweight="bold", color=C_DP,
        arrowprops=dict(arrowstyle="->", color=C_DP, lw=0.8, shrinkA=1.0, shrinkB=1.5),
    )
    ax2.set_xticks(xr); ax2.set_xticklabels(["8K", "16K", "32K"])
    ax2.set_xlim(-0.55, 2.55)
    ax2.set_xlabel("Context Length (RULER-13)")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_ylim(78, 104.0)
    ax2.set_title("(b) Llama-8B Ridge RULER-13", pad=4, fontsize=7.2)
    ax2.legend(loc="upper left", fontsize=4.85, handlelength=1.05)
    clean_ax(ax2)

    # (c) Exact Parity (Teacher-Forced 16/16 vs Free-Gen) + 3-Family & 64K Audit
    b0 = load_json(DUALPAGE_ROOT / s_b0)
    l8 = load_json(DUALPAGE_ROOT / s_l8b)
    m7 = load_json(DUALPAGE_ROOT / s_m7b)
    cmp_pllm = b0["comparisons"]["dualpage_vs_pllm_fp32"]
    cmp_off  = b0["comparisons"]["dualpage_vs_official_seq"]

    c_labels = ["Qwen3-4B\nvs. Seq. (FP32)", "Qwen3-4B\nvs. pLLM", "Llama-8B\nRidge", "Mistral-7B\nNHS"]
    tf_vals = [
        float(cmp_off["teacher_forced_top1_match_rate"]) * 100.0,
        float(cmp_pllm["teacher_forced_top1_match_rate"]) * 100.0,
        float(l8["parity_summary"]["logit_cosine"]) * 100.0,
        float(m7["parity_summary"]["logit_cosine"]) * 100.0,
    ]
    free_or_dcos = [
        float(cmp_off["free_gen_token_match_rate"]) * 100.0,
        float(cmp_pllm["free_gen_token_match_rate"]) * 100.0,
        float(l8["parity_summary"]["delta_cosine"]) * 100.0,
        float(m7["parity_summary"]["delta_cosine"]) * 100.0,
    ]
    xf = np.arange(len(c_labels)); wf = 0.34
    ax3.bar(xf - wf / 2, tf_vals, width=wf * 0.90, color=C_DP, hatch="///", label="Teacher-Forced / Logit Cos")
    ax3.bar(xf + wf / 2, free_or_dcos, width=wf * 0.90, color=C_COW_PLLM, hatch="...", label="Free-Gen / ΔW Cos")
    for i, (tv, fv) in enumerate(zip(tf_vals, free_or_dcos)):
        ax3.text(i - wf * 0.56, tv + 1.8, f"{tv:.0f}", ha="center", va="bottom",
                 fontsize=4.8, fontweight="bold", color=C_DP)
        ax3.text(i + wf * 0.56, fv + 1.8, f"{fv:.1f}%" if fv < 99.0 else f"{fv:.0f}",
                 ha="center", va="bottom", fontsize=4.8,
                 color=C_RED if (i == 1 and fv < 50.0) else C_COW_PLLM,
                 fontweight="bold" if (i == 1 and fv < 50.0) else "normal")

    r4864 = load_jsonl(DUALPAGE_ROOT / s_4864)
    a48 = np.mean([float(r["accuracy"]) for r in r4864 if r["prompt_len"] == 49152 and r["variant"] == "dualpage"]) * 100.0
    a64 = np.mean([float(r["accuracy"]) for r in r4864 if r["prompt_len"] == 65536 and r["variant"] == "dualpage"]) * 100.0
    ax3.text(
        0.50, 0.86,
        f"vs. pLLM: 16/16 TF match (TF cos {cmp_pllm['teacher_forced_mean_logit_cosine']:.4f})\n"
        f"Free-Gen: step-{cmp_pllm['free_gen_first_divergence_step']} BF16 tie · 64K: {a64:.1f}% (48K: {a48:.1f}%)",
        transform=ax3.transAxes, ha="center", va="top", fontsize=4.35, linespacing=1.15,
        bbox=dict(boxstyle="round,pad=0.18", fc="#F7F9FB", ec="#BBBBBB", lw=0.5, alpha=0.96),
    )
    ax3.set_xticks(xf)
    ax3.set_xticklabels(c_labels, fontsize=4.85)
    ax3.set_ylim(0, 154)
    ax3.set_yticks([0, 25, 50, 75, 100])
    ax3.set_ylabel("Match / Cosine (%)")
    ax3.set_title("(c) Exact Parity & 64K Audit", pad=4, fontsize=7.2)
    ax3.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=4.55, columnspacing=0.40, handlelength=0.95)
    clean_ax(ax3)

    save_dual(fig, out_dir, "fig09_quality_and_generalization", manifest,
              [s_sel, s_rid, s_b0, s_l8b, s_m7b, s_4864],
              "Algorithmic generalization: (a) Hard-Sparse Select-TTT, (b) Llama-8B closed-form ridge RULER-13, (c) Teacher-forced 16/16 vs free-gen parity & 3-family 64K audit")


# ---------------------------------------------------------------------------
# Fig. 10 (Single-Column Sensitivity & Noise Robustness, Page 10)
# ---------------------------------------------------------------------------
def gen_fig10_robustness_and_sensitivity(out_dir: Path, manifest: List[Dict[str, Any]]) -> None:
    s_hw_l = "results/round4/l4_gate/hw_model/r4_hw_summary.json"
    s_hw_a = "results/round4/a100/hw_model/r4_hw_summary.json"
    s_hw_g = "results/round4/g4/hw_model/r4_hw_summary.json"
    s_sen_a = "results/round2/a100_control/m5/m5_sensitivity_records.jsonl"
    s_sen_g = "results/round2/g4_marathon/m5/m5_sensitivity_records.jsonl"

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(COL_W, 3.06), constrained_layout=True)

    # (a) ±20% Profiling Noise Robustness
    ax1b = ax1.twinx()
    for gkey, sp in [("l4_gate", s_hw_l), ("a100", s_hw_a), ("g4", s_hw_g)]:
        sw = load_json(DUALPAGE_ROOT / sp)["profiling_error_robustness"]["perturbation_sweep"]
        xs = [float(s["perturbation_pct"]) for s in sw]
        accs = [float(s["decision_accuracy_pct"]) for s in sw]
        degs = [float(s["mean_tpot_degradation_pct"]) for s in sw]
        ax1.plot(xs, accs, color=GPU_STYLE[gkey]["color"], marker=GPU_STYLE[gkey]["marker"],
                 lw=1.35, ms=3.5, label=f"{GPU_STYLE[gkey]['tag']} Acc")
        ax1b.plot(xs, degs, color=GPU_STYLE[gkey]["color"], ls="--", lw=1.0, alpha=0.8)

    ax1.set_ylim(85, 114)
    ax1.set_yticks([85, 90, 95, 100])
    ax1b.set_ylim(-0.6, 5.2)
    ax1b.set_yticks([0, 2, 4])
    ax1.set_ylabel("Policy Acc (%)", fontsize=6.5)
    ax1b.set_ylabel("TPOT Deg (%)", fontsize=6.3, color="#555555")
    ax1b.tick_params(axis="y", labelsize=5.9, colors="#555555")
    ax1.set_xlabel("Injected Parameter Profiling Noise (%)", fontsize=6.4)
    ax1.set_title("(a) ±20% Profiling Noise Robustness (3 GPUs)", pad=3, fontsize=7.2)
    ax1.text(0.0, 93.2, "100% policy accuracy & 0.0% TPOT loss\nacross ±20% noise on all 3 GPUs",
             ha="center", va="center", fontsize=5.4, fontweight="bold", color=C_DP,
             bbox=dict(boxstyle="round,pad=0.18", fc="#FFF4EC", ec=C_DP, lw=0.5))
    h1a, l1a = ax1.get_legend_handles_labels()
    h1a.append(Line2D([0], [0], color="#555555", ls="--", lw=1.05))
    l1a.append("TPOT Deg (R)")
    ax1.legend(h1a, l1a, loc="upper center", ncol=2, fontsize=5.0, columnspacing=0.8, handlelength=1.15)
    ax1.spines["top"].set_visible(False)
    ax1b.spines["top"].set_visible(False)
    ax1.grid(True, axis="y", alpha=0.25, ls="--", lw=0.4)

    # (b) Physical Sub-Page Size Sensitivity (P_phys = 32..1024)
    sen_a = sorted([r for r in load_jsonl(DUALPAGE_ROOT / s_sen_a) if r.get("axis") == "physical_page_size"], key=lambda r: int(r["value"]))
    sen_g = sorted([r for r in load_jsonl(DUALPAGE_ROOT / s_sen_g) if r.get("axis") == "physical_page_size"], key=lambda r: int(r["value"]))

    pvals = [int(r["value"]) for r in sen_a]
    xp = np.arange(len(pvals))
    bw_a = [float(r["effective_bw_gbps"]) for r in sen_a]
    bw_g = [float(r["effective_bw_gbps"]) for r in sen_g]
    frag = [float(r["expected_frag_mb"]) for r in sen_a]

    ax2b = ax2.twinx()
    # Ensure lines & markers on ax2 render ABOVE the gray fragmentation bars on ax2b
    ax2.set_zorder(ax2b.get_zorder() + 1)
    ax2.patch.set_visible(False)

    ax2.plot(xp, bw_g, color=C_DP, marker="o", lw=1.5, ms=3.8, zorder=5, label="RTX PRO 6000 BW")
    ax2.plot(xp, bw_a, color=C_COW_PLLM, marker="s", lw=1.35, ms=3.6, zorder=5, label="A100 BW")
    ax2b.bar(xp, frag, width=0.42, color="#CCCCCC", alpha=0.45, edgecolor="#888888", lw=0.4, zorder=1, label="Exp. Frag (R)")
    idx_128 = pvals.index(128)
    ax2.axvline(idx_128, color=C_COW_RW, ls=":", lw=1.1, zorder=4)
    ax2.text(idx_128 + 0.14, 1690, "Sweet spot\n$P_{\\mathrm{phys}}=128$", fontsize=5.4, fontweight="bold", color=C_COW_RW, zorder=6)

    ax2.set_xticks(xp)
    ax2.set_xticklabels([str(v) for v in pvals], fontsize=6.2)
    ax2.set_xlabel("Physical Sub-Page Size $P_{\\mathrm{phys}}$ (tokens)", fontsize=6.4)
    ax2.set_ylabel("Effective BW (GB/s)", fontsize=6.5)
    ax2b.set_ylabel("Fragmentation (MiB)", fontsize=6.3, color="#555555")
    ax2b.tick_params(axis="y", labelsize=5.9, colors="#555555")
    ax2.set_ylim(750, 2060)
    ax2.set_title("(b) Sub-Page Size $P_{\\mathrm{phys}}$ Sensitivity", pad=3, fontsize=7.2)
    h2a, l2a = ax2.get_legend_handles_labels()
    h2b, l2b = ax2b.get_legend_handles_labels()
    ax2.legend(h2a + h2b, l2a + l2b, loc="upper left", fontsize=5.0, handlelength=1.15)
    ax2.spines["top"].set_visible(False)
    ax2b.spines["top"].set_visible(False)
    ax2.grid(True, axis="y", alpha=0.25, ls="--", lw=0.4)

    save_dual(fig, out_dir, "fig10_robustness_and_sensitivity", manifest,
              [s_hw_l, s_hw_a, s_hw_g, s_sen_a, s_sen_g],
              "Sensitivity & robustness: (a) ±20% parameter profiling error robustness, (b) Physical sub-page size P_phys bandwidth vs fragmentation")


# ---------------------------------------------------------------------------
# Fig. 11 (Legacy Single-Column Scaling): Kept clean for backward compatibility
# ---------------------------------------------------------------------------
def gen_fig11_multimodel_scaling(out_dir: Path, manifest: List[Dict[str, Any]]) -> None:
    s_l8 = "results/round3/a100/w4/m4_llama8b/m4_llama8b_records.jsonl"
    s_q14 = "results/round3/g4/w5/m4_qwen14b/m4_qwen14b_records.jsonl"

    l8_rows = [r for r in load_jsonl(DUALPAGE_ROOT / s_l8) if r.get("mode") != "parity_audit"]
    q14_rows = [r for r in load_jsonl(DUALPAGE_ROOT / s_q14) if r.get("prompt_len") == 4096]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(COL_W, 2.18), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.05, h_pad=0.03, wspace=0.06)

    bs_l8 = [1, 4, 8, 16, 32]
    x1 = np.arange(len(bs_l8))
    for bk, lbl, col, mk, ls in [
        ("dualpage", "DualPage", C_DP, "o", "-"),
        ("cow_pllm_fp32", "CoW-pLLM", C_COW_PLLM, "s", "--"),
        ("pllm_fp32", "pLLM FP32", C_PLLM, "^", ":"),
    ]:
        bmap = {int(r["batch_size"]): r for r in l8_rows if r.get("backend") == bk}
        xs, ys = [], []
        for i, b in enumerate(bs_l8):
            r = bmap.get(b)
            if r and r.get("status") == "ok":
                xs.append(i); ys.append(float(r["throughput_tok_s"]))
            elif r and r.get("status") == "oom":
                ax1.scatter([i], [28 if bk == "pllm_fp32" else 76], marker="x", s=28, color=C_RED, lw=1.25, zorder=6)
        ax1.plot(xs, ys, color=col, marker=mk, ls=ls, lw=1.4 if bk == "dualpage" else 1.15, ms=3.5, label=lbl)
    ax1.text(4.32, 108, "pLLM &\nCoW-pLLM\nOOM", ha="right", va="bottom", fontsize=4.8, fontweight="bold", color=C_RED)
    ax1.annotate("Sole TTT\n510 tok/s", xy=(4, 509.6), xytext=(1.1, 468),
                 fontsize=5.4, fontweight="bold", color=C_DP,
                 arrowprops=dict(arrowstyle="->", color=C_DP, lw=0.85, shrinkA=1.5, shrinkB=2.0))
    ax1.set_xticks(x1); ax1.set_xticklabels([str(b) for b in bs_l8], fontsize=6.0)
    ax1.set_xlim(-0.35, 4.45)
    ax1.set_xlabel("Batch Size $B$"); ax1.set_ylabel("Decode (tok/s)")
    ax1.set_ylim(0, 625)
    ax1.set_title("(a) Llama-8B (A100 40 GB)", pad=3, fontsize=6.8)
    clean_ax(ax1)

    bs_14 = [1, 4, 8, 16, 32, 48]
    x2 = np.arange(len(bs_14))
    for nt, bk, lbl, col, mk, ls in [
        (6,  "dualpage",  "DualPage (6 TTT)", C_DP, "o", "-"),
        (6,  "pllm_fp32", "pLLM (6 TTT)",     C_COW_PLLM, "s", "--"),
        (40, "dualpage",  "DualPage (40 TTT)", C_COW_RW, "D", "-"),
    ]:
        bmap = {int(r["batch_size"]): r for r in q14_rows if r.get("ttt_layers_count") == nt and r.get("backend") == bk}
        xs, ys = [], []
        for i, b in enumerate(bs_14):
            r = bmap.get(b)
            if r and r.get("status") == "ok":
                xs.append(i); ys.append(float(r["throughput_tok_s"]))
        ax2.plot(xs, ys, color=col, marker=mk, ls=ls, lw=1.4 if bk == "dualpage" else 1.15, ms=3.4, label=lbl)
    ax2.scatter([4], [32], marker="x", s=28, color=C_RED, lw=1.25, zorder=6)
    ax2.text(4.0, 68, "pLLM\nOOM", ha="center", va="bottom", fontsize=5.1, fontweight="bold", color=C_RED)
    ax2.set_xticks(x2); ax2.set_xticklabels([str(b) for b in bs_14], fontsize=5.8)
    ax2.set_xlabel("Batch Size $B$"); ax2.set_ylim(0, 785)
    ax2.set_title("(b) Qwen3-14B† (RTX PRO 6000)", pad=3, fontsize=6.5)
    ax2.legend(loc="upper left", fontsize=4.8, handlelength=1.1)
    clean_ax(ax2)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.12),
               ncol=3, columnspacing=0.65, handletextpad=0.32, fontsize=5.8)

    save_dual(fig, out_dir, "fig11_multimodel_scaling", manifest, [s_l8, s_q14],
              "Multi-model scaling: (a) Llama-3.1-8B-NHS A100 40 GB concurrency wall, (b) Qwen3-14B arch scaling on RTX PRO 6000")


# ===========================================================================
# ARXIV EXTENDED APPENDIX FIGURES (Full-Width 3-Panel, 100% Disk-Loaded)
# ===========================================================================

def gen_fig_app_multimodel_scaling(out_dir: Path, manifest: List[Dict[str, Any]]) -> None:
    """arXiv Appendix A: Spacious 3-panel Llama-8B & Qwen3-14B scaling + Peak HBM comparison."""
    s_l8_a = "results/round3/a100/w4/m4_llama8b/m4_llama8b_records.jsonl"
    s_l8_g = "results/round2/g4_marathon/m4/m4_llama8b_records.jsonl"
    s_q14  = "results/round3/g4/w5/m4_qwen14b/m4_qwen14b_records.jsonl"

    l8_a = [r for r in load_jsonl(DUALPAGE_ROOT / s_l8_a) if r.get("mode") != "parity_audit" and r.get("prompt_len") == 4096]
    l8_g = [r for r in load_jsonl(DUALPAGE_ROOT / s_l8_g) if r.get("mode") != "parity_audit" and r.get("prompt_len") == 4096]
    q14  = [r for r in load_jsonl(DUALPAGE_ROOT / s_q14)  if r.get("prompt_len") == 4096]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(FULL_W, 2.30), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.06, h_pad=0.04, wspace=0.07)

    # (a) Llama-3.1-8B-NHS on A100 40 GB (L=4K)
    bs_l8 = [1, 4, 8, 16, 32]
    x1 = np.arange(len(bs_l8))
    for bk, lbl, col, mk, ls in [
        ("dualpage",       "DualPage (Ours)",         C_DP,       "o", "-"),
        ("cow_pllm_fp32",  "CoW-pLLM FP32",           C_COW_PLLM, "s", "--"),
        ("pllm_fp32",      "pLLM FP32",               C_PLLM,     "^", ":"),
        ("static_llama",   "Base Model (No TTT UPD)", C_STATIC,   "x", "-."),
    ]:
        bmap = {int(r["batch_size"]): r for r in l8_a if r.get("backend") == bk}
        xs, ys = [], []
        for i, b in enumerate(bs_l8):
            r = bmap.get(b)
            if r and r.get("status") == "ok":
                xs.append(i); ys.append(float(r["throughput_tok_s"]))
            elif r and r.get("status") == "oom":
                ax1.scatter([i], [30 if bk == "pllm_fp32" else 78], marker="x", s=28, color=C_RED, lw=1.25, zorder=6)
        ax1.plot(xs, ys, color=col, marker=mk, ls=ls, lw=1.6 if bk == "dualpage" else 1.2, ms=3.8, label=lbl)
    dp32 = next(r for r in l8_a if r.get("backend") == "dualpage" and int(r["batch_size"]) == 32)
    ax1.text(4.28, 108, "pLLM &\nCoW-pLLM\nOOM (B=32)", ha="right", va="bottom", fontsize=4.8, fontweight="bold", color=C_RED)
    ax1.annotate(f"Sole TTT survivor:\n{float(dp32['throughput_tok_s']):.0f} tok/s",
                 xy=(4.0, float(dp32["throughput_tok_s"]) - 8), xytext=(1.55, 430),
                 fontsize=5.0, fontweight="bold", color=C_DP, ha="center",
                 arrowprops=dict(arrowstyle="->", color=C_DP, lw=0.85, shrinkA=1.5, shrinkB=2.0))
    ax1.set_xticks(x1); ax1.set_xticklabels([str(b) for b in bs_l8])
    ax1.set_xlim(-0.35, 4.45); ax1.set_ylim(0, 720)
    ax1.set_xlabel("Batch Size $B$ (L=4K)")
    ax1.set_ylabel("Decode Throughput (tok/s)")
    ax1.set_title("(a) Llama-8B-NHS (A100 40 GB)", pad=4, fontsize=7.1)
    ax1.legend(loc="upper left", fontsize=4.8, handlelength=1.15)
    clean_ax(ax1)

    # (b) Qwen3-14B† Layer-Depth Scaling on RTX PRO 6000 (L=4K)
    bs_14 = [1, 4, 8, 16, 32, 48]
    x2 = np.arange(len(bs_14))
    for nt, bk, lbl, col, mk, ls in [
        (6,  "dualpage",  "DualPage (6 TTT layers)",  C_DP,       "o", "-"),
        (6,  "pllm_fp32", "pLLM FP32 (6 TTT layers)", C_COW_PLLM, "s", "--"),
        (12, "dualpage",  "DualPage (12 TTT layers)", C_DP_ALT,   "^", "-"),
        (40, "dualpage",  "DualPage (40 TTT layers)", C_COW_RW,   "D", "-"),
    ]:
        bmap = {int(r["batch_size"]): r for r in q14 if r.get("ttt_layers_count") == nt and r.get("backend") == bk}
        xs, ys = [], []
        for i, b in enumerate(bs_14):
            r = bmap.get(b)
            if r and r.get("status") == "ok":
                xs.append(i); ys.append(float(r["throughput_tok_s"]))
        ax2.plot(xs, ys, color=col, marker=mk, ls=ls, lw=1.55 if (bk == "dualpage" and nt == 6) else 1.25, ms=3.6, label=lbl)
    ax2.scatter([4], [32], marker="x", s=28, color=C_RED, lw=1.25, zorder=6)
    ax2.text(4.0, 68, "pLLM (6 TTT)\nOOM (B=32)", ha="center", va="bottom", fontsize=4.8, fontweight="bold", color=C_RED)
    ax2.set_xticks(x2); ax2.set_xticklabels([str(b) for b in bs_14])
    ax2.set_xlabel("Batch Size $B$ (L=4K)")
    ax2.set_ylabel("Decode Throughput (tok/s)")
    ax2.set_ylim(0, 820)
    ax2.set_title("(b) Qwen3-14B† (RTX PRO 6000)", pad=4, fontsize=7.1)
    ax2.legend(loc="upper left", fontsize=4.7, handlelength=1.15)
    clean_ax(ax2)

    # (c) Peak GPU HBM Across Llama-8B & Qwen3-14B Configurations (GiB)
    def _vram_gib(rows: List[Dict[str, Any]], bk: str, b: int, nt: int | None = None) -> float | None:
        for r in rows:
            if r.get("backend") == bk and int(r.get("batch_size", -1)) == b:
                if nt is not None and r.get("ttt_layers_count") != nt:
                    continue
                if r.get("status") == "ok" and r.get("peak_vram_mb") is not None:
                    return float(r["peak_vram_mb"]) / 1024.0
                return None
        return None

    hbm_cases = [
        ("Llama-8B\nA100\nB=16",    l8_a, 16, None, "static_llama"),
        ("Llama-8B\nRTX\nB=32",     l8_g, 32, None, "static_llama"),
        ("Qwen-14B\n6 TTT\nB=16",   q14,  16, 6,    "static_qwen3"),
        ("Qwen-14B\n40 TTT\nB=8",   q14,  8,  40,   "static_qwen3"),
    ]
    x3 = np.arange(len(hbm_cases))
    w3 = 0.20
    bar_specs = [
        ("dualpage",      "DualPage",        C_DP,       "///"),
        ("cow_pllm_fp32", "CoW-pLLM FP32",   C_COW_PLLM, "..."),
        ("pllm_fp32",     "pLLM FP32",       C_PLLM,     ""),
        ("static",        "No TTT UPD",      C_STATIC,   ""),
    ]
    for bi, (bk, lbl, col, ht) in enumerate(bar_specs):
        vals, ooms = [], []
        for _, rows_src, b_sz, nt_c, st_bk in hbm_cases:
            v = _vram_gib(rows_src, st_bk if bk == "static" else bk, b_sz, nt_c)
            if v is not None:
                vals.append(v); ooms.append(False)
            else:
                vals.append(0.0); ooms.append(True)
        off = (bi - 1.5) * w3
        bars = ax3.bar(x3 + off, vals, width=w3 * 0.88, color=col, hatch=ht, label=lbl)
        for bar, v, is_oom in zip(bars, vals, ooms):
            cx = bar.get_x() + bar.get_width() / 2.0
            if is_oom:
                mark_oom_bar(ax3, cx, y_base=2.2, fontsize=4.5, dy=2.2)
            elif bk in ("dualpage", "pllm_fp32"):
                ax3.text(cx, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=4.6,
                         fontweight="bold" if bk == "dualpage" else "normal",
                         color=C_DP if bk == "dualpage" else "#1E3A8A")
    ax3.set_xticks(x3); ax3.set_xticklabels([c[0] for c in hbm_cases], fontsize=4.9, linespacing=1.08)
    ax3.set_ylabel("Peak GPU HBM (GiB)")
    ax3.set_ylim(0, 108)
    ax3.set_title("(c) Peak HBM (8B & 14B Models)", pad=4, fontsize=7.1)
    ax3.legend(loc="upper left", ncol=2, fontsize=4.5, columnspacing=0.45, handlelength=1.0)
    clean_ax(ax3)

    save_dual(fig, out_dir, "fig_app_multimodel_scaling", manifest, [s_l8_a, s_l8_g, s_q14],
              "arXiv Appendix A: Full 3-panel Llama-8B & Qwen3-14B multi-model scaling and Peak HBM comparison")


def gen_fig_app_subpage_and_ladder(out_dir: Path, manifest: List[Dict[str, Any]]) -> None:
    """arXiv Appendix B: Sub-page P_phys sensitivity + exact P_phys=128 4-stage ladder + 3-GPU 2-Graph T2."""
    s_sen_a = "results/round2/a100_control/m5/m5_sensitivity_records.jsonl"
    s_sen_g = "results/round2/g4_marathon/m5/m5_sensitivity_records.jsonl"
    s_a4_l  = "results/round5/l4_gate/a4/r5_a4_records.jsonl"
    s_a4_a  = "results/round5/a100/a4_stage3_fix/r5_a4_records.jsonl"
    s_a4_g  = "results/round5/g4/a4_stage3_fix/r5_a4_records.jsonl"

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(FULL_W, 2.30), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.06, h_pad=0.04, wspace=0.08)

    # (a) Physical Sub-Page Size Sensitivity (P_phys = 32..1024)
    sen_a = sorted([r for r in load_jsonl(DUALPAGE_ROOT / s_sen_a) if r.get("axis") == "physical_page_size"], key=lambda r: int(r["value"]))
    sen_g = sorted([r for r in load_jsonl(DUALPAGE_ROOT / s_sen_g) if r.get("axis") == "physical_page_size"], key=lambda r: int(r["value"]))
    pvals = [int(r["value"]) for r in sen_a]
    xp = np.arange(len(pvals))
    bw_a = [float(r["effective_bw_gbps"]) for r in sen_a]
    bw_g = [float(r["effective_bw_gbps"]) for r in sen_g]
    frag = [float(r["expected_frag_mb"]) for r in sen_a]

    ax1b = ax1.twinx()
    ax1.set_zorder(ax1b.get_zorder() + 1)
    ax1.patch.set_visible(False)
    ax1.plot(xp, bw_g, color=C_DP, marker="o", lw=1.5, ms=3.8, zorder=5, label="RTX PRO 6000 BW")
    ax1.plot(xp, bw_a, color=C_COW_PLLM, marker="s", lw=1.35, ms=3.6, zorder=5, label="A100 BW")
    ax1b.bar(xp, frag, width=0.42, color="#CCCCCC", alpha=0.45, edgecolor="#888888", lw=0.4, zorder=1, label="Exp. Frag. (R)")
    idx_128 = pvals.index(128)
    ax1.axvline(idx_128, color=C_COW_RW, ls=":", lw=1.1, zorder=4)
    ax1.text(idx_128 + 0.14, 1730, "Sweet spot\n$P_{\\mathrm{phys}}=128$", fontsize=5.1, fontweight="bold", color=C_COW_RW, zorder=6)
    ax1.set_xticks(xp); ax1.set_xticklabels([str(v) for v in pvals], fontsize=5.6)
    ax1.set_xlabel("Sub-Page Size $P_{\\mathrm{phys}}$ (tokens)")
    ax1.set_ylabel("Effective BW (GB/s)")
    ax1b.set_ylabel("Fragmentation (MiB)", fontsize=6.0, color="#555555")
    ax1b.tick_params(axis="y", labelsize=5.6, colors="#555555")
    ax1.set_ylim(750, 2120)
    ax1.set_title("(a) Sub-Page $P_{\\mathrm{phys}}$ Sensitivity", pad=4, fontsize=7.0)
    h1a, l1a = ax1.get_legend_handles_labels()
    h1b, l1b = ax1b.get_legend_handles_labels()
    ax1.legend(h1a + h1b, l1a + l1b, loc="upper left", fontsize=4.6, handlelength=1.1)
    ax1.spines["top"].set_visible(False); ax1b.spines["top"].set_visible(False)
    ax1.grid(True, axis="y", alpha=0.25, ls="--", lw=0.4)

    # (b) Exact P_phys=128 4-Stage Kernel Ladder (A100 & RTX PRO 6000)
    a4_a = {int(r["stage_idx"]): r for r in load_jsonl(DUALPAGE_ROOT / s_a4_a) if r.get("stage_idx") is not None and r.get("status") == "collected"}
    a4_g = {int(r["stage_idx"]): r for r in load_jsonl(DUALPAGE_ROOT / s_a4_g) if r.get("stage_idx") is not None and r.get("status") == "collected"}
    st_idxs = [0, 1, 2, 3]
    st_lbls = ["S0\nNaive", "S1\n+Split-T", "S2\n+L2", "S3\n+SubPage\n+2-Graph"]
    x2 = np.arange(len(st_idxs)); w2 = 0.34
    for gi, (smap, lbl, col, ht) in enumerate([
        (a4_a, "A100 (B=8, L=8K)",         C_COW_PLLM, "..."),
        (a4_g, "RTX PRO 6000 (B=8, L=8K)", C_DP,       "///"),
    ]):
        meds = [float(smap[i]["median_ms"]) for i in st_idxs]
        off = (gi - 0.5) * w2
        bars = ax2.bar(x2 + off, meds, width=w2 * 0.90, color=col, hatch=ht, label=lbl)
        for bar, idx in zip(bars, st_idxs):
            m = float(smap[idx]["median_ms"])
            sp = float(smap[idx]["speedup_vs_s0"])
            txt = f"{m:.2f}\n({sp:.1f}×)" if idx in (1, 3) else f"{m:.2f}"
            dx = (-0.11 if gi == 0 else 0.11) if idx in (1, 3) else 0.0
            ym = 1.24 if (gi == 0 and idx in (1, 3)) else 1.14
            ax2.text(bar.get_x() + bar.get_width() / 2.0 + dx, m * ym, txt, ha="center", va="bottom",
                     fontsize=4.25, fontweight="bold" if idx == 3 else "normal", color=col)
    ax2.set_yscale("log"); ax2.set_ylim(0.22, 55)
    ax2.set_xticks(x2); ax2.set_xticklabels(st_lbls, fontsize=5.2)
    ax2.set_ylabel("Kernel Latency (ms, log)")
    ax2.set_title("(b) Exact $P_{\\mathrm{phys}}=128$ Ladder", pad=4, fontsize=7.0)
    ax2.legend(loc="upper right", fontsize=4.8, handlelength=1.1)
    clean_ax(ax2)

    # (c) 3-GPU Track T2: 2-Graph Split vs. Always-Masked 1-Graph
    cmp_entries = []
    for glbl, sp in [("L4", s_a4_l), ("A100", s_a4_a), ("RTX PRO\n6000", s_a4_g)]:
        row = next(r for r in load_jsonl(DUALPAGE_ROOT / sp) if r.get("record_key") == "a4_t1_vs_1graph_t2_vs_2graph_t2" and r.get("status") == "collected")
        cmp_entries.append((glbl, row))
    x3 = np.arange(len(cmp_entries)); w3 = 0.25
    t1_v = [float(r["one_graph_t1_ms"]["median_ms"]) for _, r in cmp_entries]
    t2_2g = [float(r["two_graph_t2_amortized_median_ms"]) for _, r in cmp_entries]
    t2_1g = [float(r["one_graph_t2_always_masked_median_ms"]) for _, r in cmp_entries]
    b1 = ax3.bar(x3 - w3, t1_v, width=w3 * 0.90, color=C_COW_RW, hatch="xxx", label="1-Graph T1")
    b2 = ax3.bar(x3,      t2_2g, width=w3 * 0.90, color=C_COW_PLLM, hatch="...", label="2-Graph T2")
    b3 = ax3.bar(x3 + w3, t2_1g, width=w3 * 0.90, color=C_DP, hatch="///", label="1-Graph T2 (Masked)")
    for i, (_, r) in enumerate(cmp_entries):
        sp = float(r["two_graph_vs_one_graph_t2_speedup"])
        ax3.text(b2[i].get_x() + b2[i].get_width() / 2.0, t2_2g[i] * 1.15, f"{t2_2g[i]:.2f}",
                 ha="center", va="bottom", fontsize=4.8, fontweight="bold", color=C_COW_PLLM)
        ax3.text(b3[i].get_x() + b3[i].get_width() / 2.0, t2_1g[i] * 1.14, f"{t2_1g[i]:.1f}\n({sp:.1f}×)",
                 ha="center", va="bottom", fontsize=4.8, fontweight="bold", color=C_DP)
    ax3.set_yscale("log"); ax3.set_ylim(0.25, 135)
    ax3.set_xticks(x3); ax3.set_xticklabels([g for g, _ in cmp_entries], fontsize=5.6)
    ax3.set_ylabel("Full-Layer Step (ms, log)")
    ax3.set_title("(c) 2-Graph vs. 1-Graph Track T2", pad=4, fontsize=7.0)
    ax3.legend(loc="upper right", ncol=1, fontsize=4.45, handlelength=1.0)
    clean_ax(ax3)

    save_dual(fig, out_dir, "fig_app_subpage_and_ladder", manifest, [s_sen_a, s_sen_g, s_a4_l, s_a4_a, s_a4_g],
              "arXiv Appendix B: Sub-page P_phys sensitivity, exact P_phys=128 4-stage ladder, and 3-GPU 2-Graph Track T2 speedup")


def gen_fig_app_controller_3gpu(out_dir: Path, manifest: List[Dict[str, Any]]) -> None:
    """arXiv Appendix C: 3-GPU live Ski-Rental alpha staircase (post-fix A100), HBM savings, and P95 TPOT/ITL."""
    s_map = {
        "l4":   ("L4 (N=31)",           "results/round6_remediation/l4/g3_controller/g3_controller_l1_records.jsonl",   "#56B4E9", "^"),
        "a100": ("A100 (N=54)",         "results/round6_remediation/a100/b3_controller/b3_controller_l1_records.jsonl", C_COW_PLLM, "s"),
        "g4":   ("RTX PRO 6000 (N=136)", "results/round6_remediation/g4/b3_controller/b3_controller_l1_records.jsonl",  C_DP,      "o"),
    }
    s_a100_post = "results/round6_remediation/symmetry_backfill/a100/a100_b3_postfix/b3_controller_l1_records.jsonl"
    recs_by_gpu = {
        g: load_validated_r6_l1(DUALPAGE_ROOT / sp, expected_measurement_mode="clean_timing")
        for g, (_, sp, _, _) in s_map.items()
    }
    # Overlay verified post-fix A100 B-3 backfill rows (vram_epoch fix: [42,34,34,30,30] & 10.36 us/step)
    a100_post = load_validated_r6_l1(DUALPAGE_ROOT / s_a100_post, expected_measurement_mode="clean_timing")
    post_by_key = {
        (r.get("sub_exp"), r.get("policy_name"), round(float(r.get("alpha_sr", 1.0)), 4)): r
        for r in a100_post
    }
    merged_a100: List[Dict[str, Any]] = []
    seen_post = set()
    for r in recs_by_gpu["a100"]:
        k = (r.get("sub_exp"), r.get("policy_name"), round(float(r.get("alpha_sr", 1.0)), 4))
        if k in post_by_key:
            merged_a100.append(post_by_key[k])
            seen_post.add(k)
        else:
            merged_a100.append(r)
    for k, r in post_by_key.items():
        if k not in seen_post:
            merged_a100.append(r)
    assert_homogeneous_plot_records(
        [r for r in merged_a100 if r.get("status") == "collected"],
        expected_measurement_mode="clean_timing",
    )
    recs_by_gpu["a100"] = merged_a100

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(FULL_W, 2.28), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.06, h_pad=0.04, wspace=0.07)

    # (a) 3-GPU Live Ski-Rental Multiplier alpha_sr Monotone Staircase
    for g, (glbl, _, col, mk) in s_map.items():
        a3b = sorted([r for r in recs_by_gpu[g] if r.get("sub_exp") == "a3b_alpha_sweep" and r.get("status") == "collected"],
                     key=lambda r: float(r["alpha_sr"]))
        xs = [float(r["alpha_sr"]) for r in a3b]
        ys = [int(r["promotions"]) for r in a3b]
        ax1.plot(xs, ys, color=col, marker=mk, lw=1.6, ms=4.0, label=glbl)
        for xi, yi in zip(xs, ys):
            if g == "l4":
                ax1.text(xi, yi - 4.2, str(yi), ha="center", va="top", fontsize=4.9, fontweight="bold", color=col)
            else:
                ax1.text(xi, yi + 3.2, str(yi), ha="center", va="bottom", fontsize=5.0, fontweight="bold", color=col)
    ax1.set_xticks([0.25, 0.5, 1.0, 1.5, 2.5])
    ax1.set_xticklabels(["0.25", "0.5", "1.0", "1.5", "2.5"], fontsize=5.6)
    ax1.set_ylim(0, 134)
    ax1.set_xlabel("Ski-Rental Multiplier $\\alpha_{\\mathrm{sr}}$")
    ax1.set_ylabel("Executed Promotions")
    ax1.set_title("(a) 3-GPU $\\alpha_{\\mathrm{sr}}$ Staircase", pad=4, fontsize=7.0)
    ax1.legend(loc="center right", fontsize=4.9, handlelength=1.15)
    clean_ax(ax1)

    # (b) 3-GPU Peak GPU HBM: DualPage vs. Minimum-Feasible AutoPromo
    gpus = ["l4", "a100", "g4"]
    g_short = ["L4\n(12 vs. 27)", "A100\n(30 vs. 64)", "RTX PRO 6000\n(72 vs. 179)"]
    x2 = np.arange(len(gpus)); w2 = 0.34
    dp_hbm, ap_hbm = [], []
    dp_tpot, ap_tpot, dp_itl, ap_itl = [], [], [], []
    dp_ctrl_us: Dict[str, float] = {}
    for g in gpus:
        lu = {(r["sub_exp"], r["policy_name"]): r for r in recs_by_gpu[g]}
        d = lu[("a2_v2_fixed_pool", "dp_ca_skirental")]
        a = lu[("a2_v2_minfeas", "dualpage_autopromo")]
        dp_hbm.append(float(d["peak_vram_gib"])); ap_hbm.append(float(a["peak_vram_gib"]))
        dp_tpot.append(float(d["decode_step_tpot_p95_ms"])); ap_tpot.append(float(a["decode_step_tpot_p95_ms"]))
        dp_itl.append(float(d["itl_p95_ms"])); ap_itl.append(float(a["itl_p95_ms"]))
        dp_ctrl_us[g] = float(d["controller_total_us_per_step"])

    b_dp = ax2.bar(x2 - w2 / 2, dp_hbm, width=w2 * 0.90, color=C_DP, hatch="///", label="DualPage (Fixed Pool)")
    b_ap = ax2.bar(x2 + w2 / 2, ap_hbm, width=w2 * 0.90, color=C_COW_RW, hatch="...", label="w/o Ctrl (Min. Feas., Abl.)")
    for i in range(len(gpus)):
        pct = (ap_hbm[i] - dp_hbm[i]) / ap_hbm[i] * 100.0
        ax2.text(x2[i] - w2 / 2 - 0.11, dp_hbm[i] + 1.8, f"{dp_hbm[i]:.1f}\n(−{pct:.1f}%)",
                 ha="center", va="bottom", fontsize=4.3, fontweight="bold", color=C_DP)
        ax2.text(x2[i] + w2 / 2 + 0.04, ap_hbm[i] + 1.8, f"{ap_hbm[i]:.1f}",
                 ha="center", va="bottom", fontsize=4.65, color="#0F5C56")
    ax2.set_xticks(x2); ax2.set_xticklabels(g_short, fontsize=5.2)
    ax2.set_xlabel("GPU (DualPage vs. w/o Ctrl Chunks)", fontsize=6.2)
    ax2.set_ylabel("Peak GPU HBM (GiB)")
    ax2.set_ylim(0, 112)
    ax2.set_title("(b) 3-GPU HBM vs. w/o Ctrl (Abl.)", pad=4, fontsize=7.0)
    ax2.legend(loc="upper left", fontsize=4.7, handlelength=1.1)
    clean_ax(ax2)

    # (c) 3-GPU Simultaneous P95 TPOT & P95 ITL Reductions (%) + Post-Fix Controller Overhead
    tpot_sav = [(a - d) / a * 100.0 for d, a in zip(dp_tpot, ap_tpot)]
    itl_sav  = [(a - d) / a * 100.0 for d, a in zip(dp_itl, ap_itl)]
    x3 = np.arange(len(gpus)); w3 = 0.34
    ax3.bar(x3 - w3 / 2, tpot_sav, width=w3 * 0.90, color=C_DP, hatch="///", label="P95 TPOT Reduction (%)")
    ax3.bar(x3 + w3 / 2, itl_sav,  width=w3 * 0.90, color=C_COW_PLLM, hatch="...", label="P95 ITL Reduction (%)")
    for i in range(len(gpus)):
        ax3.text(x3[i] - w3 / 2 - 0.04, tpot_sav[i] + 0.45, f"−{tpot_sav[i]:.1f}%", ha="center", va="bottom", fontsize=4.65, fontweight="bold", color=C_DP)
        ax3.text(x3[i] + w3 / 2 + 0.04, itl_sav[i] + 0.45,  f"−{itl_sav[i]:.1f}%",  ha="center", va="bottom", fontsize=4.65, fontweight="bold", color=C_COW_PLLM)
    ax3.text(
        0.97, 0.72,
        f"Post-fix ctrl (µs/step):\n"
        f"L4: {dp_ctrl_us['l4']:.2f} · A100: {dp_ctrl_us['a100']:.2f}\n"
        f"RTX PRO 6000: {dp_ctrl_us['g4']:.2f}",
        transform=ax3.transAxes, ha="right", va="top", fontsize=4.3, linespacing=1.18, color="#1F2937",
        bbox=dict(boxstyle="round,pad=0.20", fc="#F7F9FB", ec="#CBD5E1", lw=0.5, alpha=0.96),
    )
    ax3.set_xticks(x3); ax3.set_xticklabels(["L4", "A100", "RTX PRO 6000"], fontsize=5.8)
    ax3.set_xlabel("GPU Platform", fontsize=6.2)
    ax3.set_ylabel("Tail-Latency Reduction (%)")
    ax3.set_ylim(0, 22.8)
    ax3.set_title("(c) Simultaneous Tail-Latency Win", pad=4, fontsize=7.0)
    ax3.legend(loc="upper right", fontsize=4.8, handlelength=1.1)
    clean_ax(ax3)

    save_dual(fig, out_dir, "fig_app_controller_3gpu", manifest, [sp for _, sp, _, _ in s_map.values()] + [s_a100_post],
              "arXiv Appendix C: 3-GPU live Ski-Rental alpha staircase (post-fix A100 [42,34,34,30,30]), HBM savings, and simultaneous P95 TPOT/ITL reductions with post-fix overhead")


def gen_fig_app_nvml_vllm_and_slo(out_dir: Path, manifest: List[Dict[str, Any]]) -> None:
    """arXiv Appendix D: A100 vLLM 0.36.0 calibration, isolated NVML J/tok, and A100 Tree-Agent SLO2 sweep (s=42 + 3-seed)."""
    s_vllm = "results/round4/a100/vllm_cal/smoke_qwen3_4b/r4_vllm_calibration_summary.json"
    s_b4_a = "results/round6_remediation/a100/b4_nvml_and_rollback/b4_l1_records_a100.jsonl"
    s_b4_g = "results/round6_remediation/g4/b4_nvml_and_rollback/b4_l1_records_g4.jsonl"
    s_b2_a = "results/round6_remediation/a100/b2_slo_sweep/b2_slo_l1_records_a100.jsonl"
    s_b2_a_ms = "results/round6_remediation/symmetry_backfill/a100/a100_tree_multiseed/b2_slo_l1_records_a100.jsonl"

    vsum = load_json(DUALPAGE_ROOT / s_vllm)
    a100_b4 = load_validated_r6_l1(DUALPAGE_ROOT / s_b4_a, expected_measurement_mode="hw_counter")
    g4_b4   = load_validated_r6_l1(DUALPAGE_ROOT / s_b4_g, expected_measurement_mode="hw_counter")
    a100_b2 = load_merged_r6_l1(
        [DUALPAGE_ROOT / s_b2_a, DUALPAGE_ROOT / s_b2_a_ms],
        expected_measurement_mode="clean_timing",
    )

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(FULL_W, 2.28), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.06, h_pad=0.04, wspace=0.07)

    # (a) A100 vLLM 0.36.0 vs DualPage (No TTT UPD) Calibration (L=4K)
    pairs = sorted([p for p in vsum["calibration_summary"]["pairs"] if p.get("both_collected")],
                   key=lambda p: (p["exec_mode"], int(p["batch_size"])))
    xl_1 = [f"{'Eager' if p['exec_mode']=='eager' else 'Graph'}\nB={p['batch_size']}" for p in pairs]
    vt = [float(p["upstream_decode_tok_s"]) for p in pairs]
    dt = [float(p["dp_decode_tok_s"]) for p in pairs]
    rats = [float(p["vllm_to_dp_tok_s_ratio"]) for p in pairs]
    x1 = np.arange(len(pairs)); w1 = 0.36
    ax1.bar(x1 - w1 / 2, vt, width=w1 * 0.90, color=C_COW_PLLM, hatch="...", label="vLLM 0.36.0")
    ax1.bar(x1 + w1 / 2, dt, width=w1 * 0.90, color=C_DP,       hatch="///", label="DualPage (No TTT UPD)")
    for i, (v, d, r) in enumerate(zip(vt, dt, rats)):
        ax1.text(i, max(v, d) + 10, f"{r:.2f}×", ha="center", va="bottom", fontsize=5.0, fontweight="bold")
    gm = math.exp(sum(math.log(r) for r in rats) / len(rats))
    ax1.text(0.97, 0.72, f"Geomean: {gm:.2f}×\nPeak HBM:\n28–33% of vLLM",
             transform=ax1.transAxes, ha="right", va="top", fontsize=4.75,
             bbox=dict(boxstyle="round,pad=0.18", fc="#F7F9FB", ec="#CBD5E1", lw=0.5))
    ax1.set_xticks(x1); ax1.set_xticklabels(xl_1, fontsize=5.1)
    ax1.set_ylabel("Decode Throughput (tok/s)")
    ax1.set_ylim(0, 445)
    ax1.set_title("(a) vLLM 0.36.0 Calibration (A100)", pad=4, fontsize=7.0)
    ax1.legend(loc="upper right", fontsize=4.65, handlelength=1.05)
    clean_ax(ax1)

    # (b) Isolated NVML Energy per Generated Token (J/tok)
    b4_gpus = [("A100 40 GB", a100_b4), ("RTX PRO 6000", g4_b4)]
    b4_bks = [
        ("dp_ca_skirental",    "DualPage",          C_DP,       "///"),
        ("dualpage_autopromo", "w/o Ctrl (Abl.)",   C_DP_ALT,   "\\\\"),
        ("cow_pllm_fp32",      "CoW-pLLM FP32",     C_COW_PLLM, "..."),
        ("cow_rw_ttt_bf16",    BF16_LABEL,          C_COW_RW,   ""),
    ]
    x2 = np.arange(len(b4_gpus)); w2 = 0.19
    for bi, (bk, lbl, col, ht) in enumerate(b4_bks):
        jvals = []
        for _, rows_b4 in b4_gpus:
            r = next((x for x in rows_b4 if x.get("sub_exp") == "b4_nvml_hw_counter" and x.get("baseline") == bk and x.get("status") == "collected"), None)
            jvals.append(float(r["joules_per_generated_token"]) if r else 0.0)
        off = (bi - 1.5) * w2
        bars = ax2.bar(x2 + off, jvals, width=w2 * 0.88, color=col, hatch=ht, label=lbl,
                       alpha=0.60 if bk == "cow_rw_ttt_bf16" else 1.0,
                       linestyle="--" if bk == "cow_rw_ttt_bf16" else "-")
        for bar, jv in zip(bars, jvals):
            ax2.text(bar.get_x() + bar.get_width() / 2.0, jv + 0.09, f"{jv:.2f}",
                     ha="center", va="bottom", fontsize=4.6, fontweight="bold" if bk == "dp_ca_skirental" else "normal", color=col)
    j_dp_g = next(float(x["joules_per_generated_token"]) for x in g4_b4 if x.get("sub_exp") == "b4_nvml_hw_counter" and x.get("baseline") == "dp_ca_skirental")
    j_cw_g = next(float(x["joules_per_generated_token"]) for x in g4_b4 if x.get("sub_exp") == "b4_nvml_hw_counter" and x.get("baseline") == "cow_pllm_fp32")
    j_sav_g = (j_cw_g - j_dp_g) / j_cw_g * 100.0
    ax2.text(0.50, 0.97, f"RTX PRO 6000: −{j_sav_g:.2f}% vs. CoW-pLLM\n(NVML isolated from clean timing)",
             transform=ax2.transAxes, ha="center", va="top", fontsize=4.5, fontweight="bold", color=C_DP,
             bbox=dict(boxstyle="round,pad=0.16", fc="#FFF7ED", ec=C_DP, lw=0.5))
    ax2.set_xticks(x2); ax2.set_xticklabels([g[0] for g in b4_gpus], fontsize=5.8)
    ax2.set_ylabel("Energy per Token (J/tok)")
    ax2.set_ylim(0, 6.25)
    ax2.set_yticks([0, 1, 2, 3, 4, 5])
    ax2.set_title("(b) Isolated NVML Energy", pad=4, fontsize=7.0)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.50, 0.80), ncol=2, fontsize=4.25, columnspacing=1.0, handlelength=0.95)
    clean_ax(ax2)

    # (c) A100 Tree-Agent-Divergent True E2E ITL SLO2 Sweep (paired s=42 + 3-seed q=0.50, 0.75 mean±SD)
    a1_ta = [r for r in a100_b2 if r.get("workload") == "Tree-Agent-Divergent" and r.get("status") == "collected"]
    a1_styles = [
        ("dp_ca_skirental",    "DualPage",          C_DP,       "o", "-"),
        ("dualpage_autopromo", "w/o Ctrl (Abl.)",   C_DP_ALT,   "D", "--"),
        ("cow_pllm_fp32",      "CoW-pLLM FP32",     C_COW_PLLM, "s", "-"),
        ("cow_rw_ttt_bf16",    BF16_LABEL,          C_COW_RW,   "^", ":"),
    ]
    a1_policies = [s[0] for s in a1_styles]
    a1_ta_s42 = [r for r in a1_ta if r.get("seed") == 42]
    assert_equal_seed_sets(
        a1_ta_s42,
        expected_policies=a1_policies,
        expected_seeds_by_group={q: {42} for q in (0.5, 0.75, 1.0, 2.0, 4.0)},
        context="Fig14c A100 Tree-Agent s=42",
    )
    a1_ms_qps = (0.5, 0.75)
    a1_ta_ms = [r for r in a1_ta if round(float(r["qps"]), 6) in a1_ms_qps]
    assert_equal_seed_sets(
        a1_ta_ms,
        expected_policies=a1_policies,
        expected_seeds_by_group={q: {42, 123, 777} for q in a1_ms_qps},
        context="Fig14c A100 Tree-Agent 3-seed",
    )
    for bk, bl, col, mk, ls in a1_styles:
        pts = sorted(
            (float(r["qps"]), float(r["slo2_attainment"]) * 100.0)
            for r in a1_ta_s42 if r.get("baseline") == bk
        )
        if pts:
            ax3.plot(
                [p[0] for p in pts], [p[1] for p in pts],
                color=col, marker=mk, ls=ls, alpha=0.76,
                lw=1.55 if bk == "dp_ca_skirental" else 1.20, ms=2.8, label=bl, zorder=3,
            )
    dx_a1 = {
        "dp_ca_skirental": -0.055,
        "dualpage_autopromo": -0.018,
        "cow_pllm_fp32": 0.018,
        "cow_rw_ttt_bf16": 0.055,
    }
    for bk, _, col, mk, _ in a1_styles:
        xs_m, ys_m, sd_m = [], [], []
        for q in a1_ms_qps:
            vals = [float(r["slo2_attainment"]) * 100.0 for r in a1_ta_ms if r["baseline"] == bk and abs(float(r["qps"]) - q) < 1e-6]
            xs_m.append(q + dx_a1[bk])
            ys_m.append(statistics.mean(vals))
            sd_m.append(statistics.stdev(vals))
        ax3.errorbar(
            xs_m, ys_m, yerr=sd_m, fmt=mk, color=col,
            markersize=3.6, markeredgecolor="white", markeredgewidth=0.4,
            elinewidth=1.0, capsize=1.8, capthick=0.85, zorder=6,
        )
    ax3.axhline(90.0, color=C_RED, ls=":", lw=0.9)
    ax3.text(0.98, 0.87, "90% SLO2", transform=ax3.transAxes, color=C_RED, fontsize=4.8, fontweight="bold", ha="right", va="bottom")
    a_dp075_42 = next(r for r in a1_ta_s42 if r["baseline"] == "dp_ca_skirental" and abs(float(r["qps"]) - 0.75) < 1e-6)
    a_cw075_42 = next(r for r in a1_ta_s42 if r["baseline"] == "cow_pllm_fp32" and abs(float(r["qps"]) - 0.75) < 1e-6)
    a_gain_42 = (float(a_dp075_42["goodput_slo2"]) / float(a_cw075_42["goodput_slo2"]) - 1.0) * 100.0
    a_dp075_3s = statistics.mean(float(r["goodput_slo2"]) for r in a1_ta_ms if r["baseline"] == "dp_ca_skirental" and abs(float(r["qps"]) - 0.75) < 1e-6)
    a_cw075_3s = statistics.mean(float(r["goodput_slo2"]) for r in a1_ta_ms if r["baseline"] == "cow_pllm_fp32" and abs(float(r["qps"]) - 0.75) < 1e-6)
    a_gain_3s = (a_dp075_3s / a_cw075_3s - 1.0) * 100.0
    ax3.text(
        0.97, 0.79,
        f"QPS=0.75 (3/3 seeds win):\n"
        f"+{a_gain_3s:.1f}% 3-seed GP (+{a_gain_42:.1f}% s=42)\n"
        f"Lines: s=42 · Bars: 3-seed ±SD",
        transform=ax3.transAxes, ha="right", va="top", fontsize=4.25, linespacing=1.18,
        fontweight="bold", color=C_DP,
        bbox=dict(boxstyle="round,pad=0.18", fc="#FFF7ED", ec=C_DP, lw=0.5),
    )
    ax3.set_xlabel("Arrival Rate (QPS)")
    ax3.set_ylabel("Joint SLO2 P95 Attainment (%)")
    ax3.set_xlim(0.32, 4.20)
    ax3.set_ylim(-4, 108)
    ax3.set_title("(c) Synthetic Tree-Agent (A100 40 GB)", pad=4, fontsize=6.9)
    ax3.legend(loc="center right", bbox_to_anchor=(0.99, 0.50), fontsize=4.35, handlelength=1.1)
    clean_ax(ax3)

    save_dual(fig, out_dir, "fig_app_nvml_vllm_and_slo", manifest, [s_vllm, s_b4_a, s_b4_g, s_b2_a, s_b2_a_ms],
              "arXiv Appendix D: A100 vLLM 0.36.0 calibration, isolated NVML energy, and A100 synthetic Tree-Agent SLO2 sweep (paired s=42 + 3-seed mean±SD)")


def gen_fig_app_r7_a100_real_traces(out_dir: Path, manifest: List[Dict[str, Any]]) -> None:
    """arXiv Appendix E: Symmetric Round 7 Real Production Traces on NVIDIA A100-SXM4-40GB + Dual-GPU E2E P95 ITL overview."""
    r7 = load_validated_r7_dual_gpu()
    g4_l1 = r7["g4"]["l1"]
    a1_l1, a1_l2 = r7["a100"]["l1"], r7["a100"]["l2_by_rk"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(FULL_W, 2.34), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.06, h_pad=0.04, wspace=0.07)

    core_styles = [
        ("dp_ca_skirental", "DualPage (Ours)",              C_DP,       "o", "-",  1.75, 1.00),
        ("cow_pllm_fp32",   "CoW-pLLM FP32",                C_COW_PLLM, "s", "-",  1.35, 0.95),
        ("cow_rw_ttt_bf16", COW_RW_LABEL,                  C_COW_RW,   "^", "--", 1.10, 0.80),
    ]

    # (a) Mooncake FAST'25 Tool-Agent on A100-40GB (ITL-SLO <=100ms, 3-slice knee 0.65 QPS)
    mc_a1 = [r for r in a1_l1 if r["workload"] == "Mooncake-ToolAgent" and r["pool_regime"] == "standard_pool"]
    mc_qps = sorted({float(r["qps"]) for r in mc_a1})
    knee_q = 0.65
    mc_stats: Dict[str, Dict[float, Tuple[float, float]]] = defaultdict(dict)
    for bk, bl, col, mk, ls, lw, alp in core_styles:
        xs, ys = [], []
        for q in mc_qps:
            rows_q = [r for r in mc_a1 if r["baseline"] == bk and abs(float(r["qps"]) - q) < 1e-6]
            vals = [_r7_itl_slo_pct(a1_l2[r["record_key"]], 100.0) for r in rows_q]
            mu = statistics.mean(vals)
            sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
            mc_stats[bk][q] = (mu, sd)
            xs.append(q); ys.append(mu)
        ax1.plot(xs, ys, color=col, marker=mk, ls=ls, lw=lw, alpha=alp,
                 ms=3.6 if bk == "dp_ca_skirental" else 3.1,
                 markeredgecolor="white", markeredgewidth=0.4, label=bl,
                 zorder=5 if bk == "dp_ca_skirental" else 4)
        mu_k, sd_k = mc_stats[bk][knee_q]
        ax1.fill_between(
            [knee_q - 0.09, knee_q + 0.09],
            [mu_k - sd_k, mu_k - sd_k], [mu_k + sd_k, mu_k + sd_k],
            color=col, alpha=0.17 if bk != "cow_rw_ttt_bf16" else 0.09,
            edgecolor=col if bk != "cow_rw_ttt_bf16" else "none", linewidth=0.55, zorder=2,
        )
    ax1.axvline(knee_q, color="#94A3B8", ls=":", lw=0.75, zorder=1)
    ax1.text(knee_q + 0.03, 47.0, "3-slice knee\n(S1–S3 ±SD)", fontsize=4.35, color="#475569", ha="left", va="center", linespacing=1.08)
    dp_k_mu, dp_k_sd = mc_stats["dp_ca_skirental"][knee_q]
    cw_k_mu, cw_k_sd = mc_stats["cow_pllm_fp32"][knee_q]
    dp_itl = statistics.mean(r["itl_p95_ms"] for r in mc_a1 if r["baseline"] == "dp_ca_skirental" and r["is_knee"])
    cw_itl = statistics.mean(r["itl_p95_ms"] for r in mc_a1 if r["baseline"] == "cow_pllm_fp32" and r["is_knee"])
    ax1.text(
        0.04, 0.05,
        f"Knee 0.65* (3 slices):\n"
        f"{dp_k_mu:.1f}±{dp_k_sd:.1f}% vs. {cw_k_mu:.1f}±{cw_k_sd:.1f}% (+{dp_k_mu - cw_k_mu:.1f} pp)\n"
        f"E2E ITL P95: {dp_itl:.1f} vs. {cw_itl:.1f} ms (−{(1 - dp_itl/cw_itl)*100:.1f}%)",
        transform=ax1.transAxes, ha="left", va="bottom", fontsize=4.3, linespacing=1.18, color="#1F2937",
        bbox=dict(boxstyle="round,pad=0.17", fc="#FFF7ED", ec=C_DP, lw=0.55, alpha=0.95),
    )
    ax1.set_xticks(mc_qps)
    ax1.set_xticklabels([f"{q:.2f}{'*' if abs(q - knee_q) < 1e-6 else ''}" for q in mc_qps], fontsize=5.8)
    ax1.set_xlim(0.12, 1.08)
    ax1.set_ylim(18, 108)
    ax1.set_xlabel("Scaled Arrival Rate (QPS; * = 3-slice)")
    ax1.set_ylabel("Per-Req ITL ≤ 100 ms (%)")
    ax1.set_title("(a) Mooncake Tool-Agent (A100-40GB)", pad=4, fontsize=6.9)
    clean_ax(ax1)

    # (b) Qwen-Bailian Coder Pooled 3-Seed E2E ITL ECDF on A100-40GB (n=127)
    qc_a1_knee = [r for r in a1_l1 if r["workload"] == "Qwen-Bailian-Coder" and r["is_knee"] and r["pool_regime"] == "standard_pool"]
    pooled_a1: Dict[str, np.ndarray] = {}
    for bk, bl, col, mk, ls, lw, alp in core_styles:
        vals: List[float] = []
        for r in qc_a1_knee:
            if r["baseline"] == bk:
                vals.extend(float(x["per_req_itl_p95_ms"]) for x in a1_l2[r["record_key"]])
        arr = np.sort(np.array(vals, dtype=float))
        pooled_a1[bk] = arr
        cdf = np.arange(1, len(arr) + 1) / len(arr) * 100.0
        ax2.step(arr, cdf, where="post", color=col, ls=ls, lw=lw, alpha=alp, zorder=5 if bk == "dp_ca_skirental" else 4)
    ax2.axvline(75.0, color=C_RED, ls=":", lw=0.95, zorder=3)
    ax2.text(73.5, 96.5, "75 ms", color=C_RED, fontsize=4.8, fontweight="bold", ha="right", va="top")
    ax2.axvline(100.0, color="#64748B", ls=":", lw=0.75, zorder=2)
    ax2.text(101.5, 28.0, "100 ms", color="#64748B", fontsize=4.5, ha="left", va="bottom")

    dp_arr, cw_arr = pooled_a1["dp_ca_skirental"], pooled_a1["cow_pllm_fp32"]
    dp_le75 = float(np.mean(dp_arr <= 75.0) * 100.0)
    cw_le75 = float(np.mean(cw_arr <= 75.0) * 100.0)
    dp_p50, cw_p50 = float(np.percentile(dp_arr, 50)), float(np.percentile(cw_arr, 50))
    dp_p95, cw_p95 = float(np.percentile(dp_arr, 95)), float(np.percentile(cw_arr, 95))
    dp_s2 = [float(r["slo2_attainment"]) * 100.0 for r in qc_a1_knee if r["baseline"] == "dp_ca_skirental"]
    cw_s2 = [float(r["slo2_attainment"]) * 100.0 for r in qc_a1_knee if r["baseline"] == "cow_pllm_fp32"]

    ax2.annotate(
        f"+{dp_le75 - cw_le75:.1f} pp\n({dp_le75:.1f}% vs. {cw_le75:.1f}%)",
        xy=(75.0, (dp_le75 + cw_le75) / 2.0),
        xytext=(24.0, 74.0),
        fontsize=4.55, fontweight="bold", color=C_DP, ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.15", fc="#FFF7ED", ec=C_DP, lw=0.55),
        arrowprops=dict(arrowstyle="->", color=C_DP, lw=0.8, shrinkA=1.5, shrinkB=2.0),
    )
    ax2.text(
        0.97, 0.06,
        f"A100 3 seeds (n=127, 0% trunc.):\n"
        f"P50: {dp_p50:.1f} vs. {cw_p50:.1f} ms (−{(1 - dp_p50/cw_p50)*100:.1f}%)\n"
        f"P95: {dp_p95:.1f} vs. {cw_p95:.1f} ms (−{(1 - dp_p95/cw_p95)*100:.1f}%)\n"
        f"Joint SLO2: {statistics.mean(dp_s2):.1f}% vs. {statistics.mean(cw_s2):.1f}% (3/3)",
        transform=ax2.transAxes, ha="right", va="bottom", fontsize=4.2, linespacing=1.18, color="#1F2937",
        bbox=dict(boxstyle="round,pad=0.16", fc="#F8FAFC", ec="#CBD5E1", lw=0.5, alpha=0.95),
    )
    ax2.set_xlim(18, 134)
    ax2.set_ylim(0, 104)
    ax2.set_xlabel("Per-Request E2E P95 ITL (ms)")
    ax2.set_ylabel("Cumulative Requests (%)")
    ax2.set_title("(b) Qwen-Bailian Coder ECDF (A100, n=127)", pad=4, fontsize=6.9)
    clean_ax(ax2)

    # (c) Dual-GPU Cross-Trace Knee E2E P95 ITL (3-slice/3-seed means, 24/24 Pareto wins)
    c_groups = [
        ("RTX\nMooncake", g4_l1, "Mooncake-ToolAgent"),
        ("RTX\nCoder",    g4_l1, "Qwen-Bailian-Coder"),
        ("A100\nMooncake", a1_l1, "Mooncake-ToolAgent"),
        ("A100\nCoder",    a1_l1, "Qwen-Bailian-Coder"),
    ]
    x3 = np.arange(len(c_groups))
    w3 = 0.25
    for bi, (bk, col, ht, is_lossy) in enumerate([
        ("dp_ca_skirental", C_DP,       "///", False),
        ("cow_pllm_fp32",   C_COW_PLLM, "...", False),
        ("cow_rw_ttt_bf16", C_COW_RW,   "",    True),
    ]):
        vals = []
        for _, src_l1, wl in c_groups:
            rows = [r for r in src_l1 if r["workload"] == wl and r["is_knee"] and r["pool_regime"] == "standard_pool" and r["baseline"] == bk]
            vals.append(statistics.mean(float(r["itl_p95_ms"]) for r in rows))
        off = (bi - 1) * w3
        bars = ax3.bar(
            x3 + off, vals, width=w3 * 0.88,
            color="#E6F5F0" if is_lossy else col,
            edgecolor=col if is_lossy else "#222222",
            hatch=ht,
            linestyle="--" if is_lossy else "-",
            linewidth=0.75 if is_lossy else 0.55,
            zorder=3,
        )
        for gi, (bar, v) in enumerate(zip(bars, vals)):
            ax3.text(bar.get_x() + bar.get_width() / 2.0, v + 2.0, f"{v:.1f}",
                     ha="center", va="bottom", fontsize=4.4, rotation=90,
                     fontweight="bold" if bk == "dp_ca_skirental" else "normal",
                     color=col)
    ax3.text(
        0.03, 0.97,
        "24/24 paired configs:\nDualPage strictly beats CoW-pLLM\nin ITL P95, Peak HBM & wall time",
        transform=ax3.transAxes, ha="left", va="top", fontsize=4.25, linespacing=1.18, color="#1F2937",
        bbox=dict(boxstyle="round,pad=0.16", fc="#FFF7ED", ec=C_DP, lw=0.5, alpha=0.95),
    )
    ax3.set_xticks(x3)
    ax3.set_xticklabels([g[0] for g in c_groups], fontsize=5.3)
    ax3.set_ylim(0, 158)
    ax3.set_ylabel("Mean Knee E2E P95 ITL (ms)")
    ax3.set_title("(c) Dual-GPU Knee E2E P95 ITL", pad=4, fontsize=6.9)
    clean_ax(ax3)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.11),
               ncol=3, columnspacing=1.35, handletextpad=0.4, fontsize=6.0)

    save_dual(
        fig, out_dir, "fig_app_r7_a100_real_traces", manifest,
        [r7["g4"]["l1_rel"], r7["a100"]["l1_rel"]],
        "arXiv Appendix E: Symmetric Round 7 Real Production Traces on NVIDIA A100-SXM4-40GB "
        "(Mooncake Tool-Agent ribbon, Qwen-Bailian Coder pooled ECDF) and Dual-GPU Knee E2E P95 ITL overview."
    )



# ===========================================================================
# CHINESE REPORT FIGURES (docs/report/figures/, crisp Noto Sans CJK SC)
# ===========================================================================

def gen_report_fig1_r3_pllm(out_dir: Path, manifest: List[Dict[str, Any]]) -> None:
    s1 = "results/round3/a100/w1/r3_pllm/r3_pllm_head2head_records.jsonl"
    s2 = "results/round3/a100/w1/r3_pllm_b32/r3_pllm_head2head_records.jsonl"
    s3 = "results/round3/g4/w1/r3_pllm_16k/r3_pllm_head2head_records.jsonl"

    a100_8k = [r for r in (load_jsonl(DUALPAGE_ROOT / s1) + load_jsonl(DUALPAGE_ROOT / s2)) if r.get("prompt_len") == 8192]
    g4_16k  = [r for r in load_jsonl(DUALPAGE_ROOT / s3) if r.get("prompt_len") == 16384]

    fig, axes = plt.subplots(2, 3, figsize=(11.4, 6.4), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.08, h_pad=0.06, wspace=0.06, hspace=0.08)
    configs = [
        (0, a100_8k, [1, 4, 8, 16, 32], 39.49, "A100 40 GB · L=8K"),
        (1, g4_16k,  [1, 4, 8, 16, 32, 64], 94.97, "RTX PRO 6000 95 GB · L=16K"),
    ]
    series = [
        ("dualpage", "DualPage（本文，Eager）", C_DP, "o", "-", 2.1),
        ("upstream_pllm_fp32", "pLLM FP32 (v0.6.0)", C_COW_PLLM, "s", "-", 1.8),
        ("upstream_pllm_bf16", "pLLM BF16 (v0.6.0)", C_PLLM, "^", "--", 1.5),
        ("pllm_fp32", "pLLM FP32（同框架复现）", C_COW_RW, "v", ":", 1.4),
        ("static_qwen3", "参考界（无 TTT 更新）", C_STATIC, "x", "-.", 1.3),
    ]

    for r_idx, rows, batches, cap, rtitle in configs:
        by_b: Dict[str, Dict[int, Dict[str, Any]]] = defaultdict(dict)
        for r in rows:
            by_b[r["backend"]][int(r["batch_size"])] = r
        xp = np.arange(len(batches))
        ax_t, ax_e, ax_v = axes[r_idx]

        for bk, lbl, col, mk, ls, lw in series:
            xt, yt, xe, ye, xv, yv = [], [], [], [], [], []
            oom_x = []
            for i, b in enumerate(batches):
                rec = by_b.get(bk, {}).get(b)
                if not rec:
                    continue
                if rec.get("status") == "ok":
                    xt.append(i); yt.append(float(rec["ttft_ms"]))
                    xe.append(i); ye.append(float(rec["e2e_tok_s"]))
                    xv.append(i); yv.append(float(rec["peak_vram_mb"]) / 1024.0)
                elif rec.get("status") == "oom":
                    oom_x.append(i)
            ax_t.plot(xt, yt, color=col, marker=mk, ls=ls, lw=lw, ms=5.0, label=lbl)
            ax_e.plot(xe, ye, color=col, marker=mk, ls=ls, lw=lw, ms=5.0, label=lbl)
            ax_v.plot(xv, yv, color=col, marker=mk, ls=ls, lw=lw, ms=5.0, label=lbl)
            if oom_x and bk == "upstream_pllm_fp32":
                ox = oom_x[0]
                ax_v.scatter([ox], [cap * 0.985], marker="X", s=72, color=C_RED, zorder=6)
                # Place OOM badge cleanly ABOVE ceiling line on the right (zero overlap with blue curve!)
                ax_v.annotate(
                    f"pLLM OOM (B={batches[ox]})",
                    xy=(ox, cap * 0.99),
                    xytext=(ox - 0.15, cap * 1.11),
                    ha="right", va="bottom", fontsize=7.3, fontweight="bold", color=C_RED,
                    bbox=dict(boxstyle="round,pad=0.20", fc="#FDEDEC", ec=C_RED, lw=0.7),
                    arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.9, shrinkA=1.5, shrinkB=2.5),
                )

        ref_b = 16 if r_idx == 0 else 32
        ref_i = batches.index(ref_b)
        dp_r = by_b["dualpage"][ref_b]; up_r = by_b["upstream_pllm_fp32"][ref_b]
        tx = float(up_r["ttft_ms"]) / float(dp_r["ttft_ms"])
        ex = float(dp_r["e2e_tok_s"]) / float(up_r["e2e_tok_s"])
        vx = float(up_r["peak_vram_mb"]) / float(dp_r["peak_vram_mb"])

        # (a)/(d) TTFT badge cleanly centered in wide gap between DualPage and pLLM blue curve
        ax_t.annotate(
            f"首字延迟快 {tx:.1f}×\n(B={ref_b})",
            xy=(ref_i, float(dp_r["ttft_ms"]) * 1.10),
            xytext=(2.35 if r_idx == 0 else 2.85, float(dp_r["ttft_ms"]) * (3.0 if r_idx == 0 else 4.2)),
            ha="center", va="center", fontsize=7.5, fontweight="bold", color=C_DP,
            bbox=dict(boxstyle="round,pad=0.20", fc="#FFF4EC", ec=C_DP, lw=0.7),
            arrowprops=dict(arrowstyle="->", color=C_DP, lw=0.9, shrinkA=1.5, shrinkB=2.5),
        )
        # (b)/(e) E2E badge cleanly in wide open space BELOW rising orange curve and ABOVE blue curve
        ax_e.annotate(
            f"端到端快 {ex:.2f}×\n(B={ref_b})",
            xy=(ref_i, float(dp_r["e2e_tok_s"]) - (8.0 if r_idx == 0 else 12.0)),
            xytext=(3.20 if r_idx == 0 else 3.55, 118.0 if r_idx == 0 else 175.0),
            ha="center", va="center", fontsize=7.5, fontweight="bold", color=C_DP,
            bbox=dict(boxstyle="round,pad=0.20", fc="#FFF4EC", ec=C_DP, lw=0.7),
            arrowprops=dict(arrowstyle="->", color=C_DP, lw=0.9, shrinkA=1.5, shrinkB=2.5),
        )
        ax_v.axhline(cap, color=C_RED, ls=":", lw=1.1)
        ax_v.text(-0.22, cap * 1.03, f"显存上限 {cap:.1f} GiB", fontsize=7.1, color=C_RED, ha="left", va="bottom")
        # (c)/(f) VRAM badge inside open wedge between DualPage (orange) and in-engine pLLM (green dotted) — zero line crossing!
        dp_gib = float(dp_r["peak_vram_mb"]) / 1024.0
        if r_idx == 0:
            v_xytext = (3.72, 22.8)
        else:
            v_xytext = (4.82, 34.5)
        ax_v.annotate(
            f"显存低 {vx:.2f}×",
            xy=(ref_i + 0.04, dp_gib + 0.5),
            xytext=v_xytext,
            ha="center", va="center", fontsize=7.4, fontweight="bold", color=C_DP,
            bbox=dict(boxstyle="round,pad=0.20", fc="#FFF4EC", ec=C_DP, lw=0.7),
            arrowprops=dict(arrowstyle="->", color=C_DP, lw=0.9, shrinkA=1.5, shrinkB=2.5),
        )

        ax_t.set_yscale("log"); ax_t.set_ylabel("首字延迟 TTFT (ms, 对数)")
        ax_e.set_ylabel("端到端吞吐 (tok/s)")
        ax_e.set_ylim(0, 480 if r_idx == 0 else 790)
        ax_v.set_ylabel("峰值显存 (GiB)")
        ax_v.set_ylim(0, cap * 1.26)
        ax_v.set_xlim(-0.35, len(batches) - (0.55 if r_idx == 0 else 0.35))
        titles = [f"({'a' if r_idx==0 else 'd'}) {rtitle} · 首字延迟",
                  f"({'b' if r_idx==0 else 'e'}) {rtitle} · 端到端吞吐",
                  f"({'c' if r_idx==0 else 'f'}) {rtitle} · 峰值显存与 OOM"]
        for ax, t in zip(axes[r_idx], titles):
            ax.set_title(t, pad=4)
            ax.set_xticks(xp); ax.set_xticklabels([f"B={b}" for b in batches])
            ax.set_xlabel("并发批大小（共享前缀）")
            clean_ax(ax)

    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 1.055), ncol=5, fontsize=7.8)
    save_dual(fig, out_dir, "fig_r3_pllm_head2head", manifest, [s1, s2, s3],
              "中文报告图：Round 3 官方 pLLM v0.6.0 对称对决（A100 8K & Blackwell 16K）")


def gen_report_fig2_r3_serving_generalization(out_dir: Path, manifest: List[Dict[str, Any]]) -> None:
    s_m3  = "results/round3/a100/w2/m3/m3_serving_records.jsonl"
    s_tr  = "results/round3/a100/w2/r3_traces/r3_online_trace_records.jsonl"
    s_sel = "results/round3/a100/w3/m1_select/m1_ruler13_generations.jsonl.gz"
    s_rid = "results/round3/a100/w4/llama_ridge/m1_ruler13_generations.jsonl.gz"

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.9), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.08, h_pad=0.06, wspace=0.06, hspace=0.08)
    ax1, ax2, ax3, ax4 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # (a) A100 M3 Peak VRAM across W1-W5
    m3_lu = {(r["workload"], r["param_tag"], r["baseline"]): r for r in load_jsonl(DUALPAGE_ROOT / s_m3)}
    v_cases = [
        ("w1_fork_chunks", "default", "W1 分叉"),
        ("w2_poisson_qps", "qps_4.0", "W2 泊松"),
        ("w3_tree_bo16", "default", "W3 Bo16"),
        ("w4_settlement_rollback", "rej_0.4", "W4 回滚"),
        ("w5_hetero_mixed", "default", "W5 异构"),
    ]
    bks = [
        ("dualpage_cost_aware", "DualPage 成本感知", C_DP, "///"),
        ("dualpage_always_dual", "DualPage 常驻对偶", C_DP_ALT, "\\\\"),
        ("cow_pllm_fp32", "CoW-pLLM FP32", C_COW_PLLM, "..."),
        ("pllm_fp32", "pLLM FP32（同框架）", C_PLLM, ""),
    ]
    xv = np.arange(len(v_cases)); wv = 0.19
    for bi, (bk, bl, col, ht) in enumerate(bks):
        vals, ooms = [], []
        for wl, pt, _ in v_cases:
            rec = m3_lu.get((wl, pt, bk))
            if rec and rec.get("status") == "ok":
                vals.append(float(rec["peak_vram_mb"]) / 1024.0); ooms.append(False)
            else:
                vals.append(0.0); ooms.append(True)
        off = (bi - 1.5) * wv
        bars = ax1.bar(xv + off, vals, width=wv * 0.90, color=col, hatch=ht, label=bl)
        for bar, o in zip(bars, ooms):
            if o:
                mark_oom_bar(ax1, bar.get_x() + bar.get_width() / 2, y_base=1.5, fontsize=6.6, dy=1.5)
    ax1.axhline(39.49, color=C_RED, ls=":", lw=1.1)
    ax1.text(-0.38, 40.6, "A100 39.49 GiB 显存上限", fontsize=7.2, color=C_RED, fontweight="bold")
    ax1.set_xticks(xv); ax1.set_xticklabels([c[2] for c in v_cases])
    ax1.set_ylabel("峰值显存 (GiB)"); ax1.set_ylim(0, 48.5)
    ax1.set_title("(a) A100 连续批处理 W1–W5 峰值显存（DualPage 50/50 零 OOM）")
    ax1.legend(loc="upper right", ncol=2, fontsize=6.8)
    clean_ax(ax1)

    # (b) True Open-Loop Wall-Clock Online Traces (unified DualPage prefix & no redundant 's')
    tr_rows = [r for r in load_jsonl(DUALPAGE_ROOT / s_tr) if r.get("num_reqs") == 150 and r.get("arrival_mode") == "wall_clock"]
    tr_lu = {(r["workload"], r["baseline"]): r for r in tr_rows}
    wls = [("trace_sharegpt", "ShareGPT\n(4 前缀)"), ("trace_burstgpt", "BurstGPT\n(突发波)"), ("trace_code_agent", "Code-Agent\n(107分叉/35回滚)")]
    tbks = [
        ("dualpage_always_dual_autopromo", "DualPage 自动晋升", C_DP, "///"),
        ("dualpage_cost_aware", "DualPage 成本感知", C_DP_ALT, "\\\\"),
        ("dualpage_always_dual", "DualPage 常驻对偶", C_PURPLE, ""),
        ("cow_pllm_fp32", "CoW-pLLM FP32", C_COW_PLLM, "..."),
    ]
    xt = np.arange(len(wls)); wt = 0.20
    for bi, (bk, bl, col, ht) in enumerate(tbks):
        vals, ooms = [], []
        for wl, _ in wls:
            rec = tr_lu.get((wl, bk))
            if rec and rec.get("status") == "ok":
                vals.append(float(rec["queue_wait_p50_ms"]) / 1000.0); ooms.append(False)
            else:
                vals.append(0.0); ooms.append(True)
        off = (bi - 1.5) * wt
        bars = ax2.bar(xt + off, vals, width=wt * 0.88, color=col, hatch=ht, label=bl)
        for bar, v, o in zip(bars, vals, ooms):
            if o:
                mark_oom_bar(ax2, bar.get_x() + bar.get_width() / 2, y_base=1.5, fontsize=6.6, dy=1.5)
            else:
                ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.1f}",
                         ha="center", va="bottom", fontsize=6.3)
    ax2.set_xticks(xt); ax2.set_xticklabels([w[1] for w in wls])
    ax2.set_ylabel("真开环中位排队延迟 (s)"); ax2.set_ylim(0, 68)
    ax2.set_title("(b) A100 真开环在线 Trace（0.65 QPS · ShareGPT 处 CoW OOM）")
    ax2.legend(loc="upper right", ncol=2, fontsize=6.7)
    clean_ax(ax2)

    # (c) Hard-Sparse Select-TTT Accuracy vs Skip Ratio
    sel_rows = load_jsonl_gz(DUALPAGE_ROOT / s_sel)
    skip_map = {
        (16384, "dualpage_tau2.0"): 0.0, (16384, "dualpage_tau2.0_k8"): 7 / 15 * 100, (16384, "dualpage_tau2.0_k4"): 11 / 15 * 100,
        (32768, "dualpage_tau2.0"): 0.0, (32768, "dualpage_tau2.0_k8"): 23 / 31 * 100, (32768, "dualpage_tau2.0_k4"): 27 / 31 * 100,
    }
    zh_offs = {
        (16384, "软加权"):    (2.5,  0.38),
        (16384, "硬稀疏 k=8"): (0.0,  0.45),
        (16384, "硬稀疏 k=4"): (-2.0, 0.52),
        (32768, "软加权"):    (2.5, -0.82),
        (32768, "硬稀疏 k=8"): (-16.0,-0.82),
        (32768, "硬稀疏 k=4"): (-18.5,-0.88),
    }
    for plen, col, mk, lbl in [(16384, C_DP, "o", "16K (n=104/组)"), (32768, C_COW_PLLM, "s", "32K (n=208/组)")]:
        sub = [r for r in sel_rows if int(r["prompt_len"]) == plen]
        st = np.mean([float(r["accuracy"]) for r in sub if r["variant"] == "static"]) * 100.0
        ax3.axhline(st, color=col, ls=":", lw=1.0, alpha=0.85)
        ax3.text(2.0 if plen == 16384 else 22.0, st + (-0.52 if plen == 16384 else 0.22),
                 f"基座 {plen//1024}K（无 TTT 更新）: {st:.2f}%", fontsize=6.8, color=col)
        xs_s, ys_s, tgs = [], [], []
        for vk, tg in [("dualpage_tau2.0", "软加权"), ("dualpage_tau2.0_k8", "硬稀疏 k=8"), ("dualpage_tau2.0_k4", "硬稀疏 k=4")]:
            xs_s.append(skip_map[(plen, vk)])
            ys_s.append(np.mean([float(r["accuracy"]) for r in sub if r["variant"] == vk]) * 100.0)
            tgs.append(tg)
        ax3.plot(xs_s, ys_s, color=col, marker=mk, lw=2.0, ms=6.0, label=lbl)
        for xi, yi, tg in zip(xs_s, ys_s, tgs):
            dx, dy = zh_offs[(plen, tg)]
            ax3.text(xi + dx, yi + dy, f"{tg} ({yi:.2f}%)", fontsize=6.9, color=col,
                     fontweight="bold" if "k=8" in tg else "normal")
    h3, l3 = ax3.get_legend_handles_labels()
    h3.append(Line2D([0], [0], color="#555555", ls=":", lw=1.1))
    l3.append("基座模型（无 TTT 更新）")
    ax3.set_xlim(-5, 100); ax3.set_ylim(78.0, 88.6)
    ax3.set_xlabel("硬稀疏跳过分块比例 (%)"); ax3.set_ylabel("RULER-13 精确准确率 (%)")
    ax3.set_title("(c) 硬稀疏 Select-TTT 准确率与跳块率（A100, 1,248 样本全通）")
    ax3.legend(h3, l3, loc="lower left", fontsize=7.0)
    clean_ax(ax3)

    # (d) 32-Layer Llama-3.1-8B-NHS Closed-Form Ridge RULER-13
    rid_rows = load_jsonl_gz(DUALPAGE_ROOT / s_rid)
    lens_r = [8192, 16384, 32768]
    xr = np.arange(len(lens_r)); wr = 0.26
    for vi, (vk, vl, col, ht) in enumerate([
        ("dualpage_ridge", "DualPage 岭回归（0 B ΔW）", C_DP, "///"),
        ("official_ridge_ref", "官方稠密参考（1.41 GB）", C_COW_PLLM, "..."),
        ("static", "基座模型（No TTT UPD）", "#888888", ""),
    ]):
        vals = [np.mean([float(r["accuracy"]) for r in rid_rows if int(r["prompt_len"]) == L and r["variant"] == vk]) * 100.0 for L in lens_r]
        bars = ax4.bar(xr + (vi - 1) * wr, vals, width=wr * 0.86, color=col, hatch=ht, label=vl)
        for bar, v in zip(bars, vals):
            ax4.text(bar.get_x() + bar.get_width() / 2, v + 0.30, f"{v:.1f}",
                     ha="center", va="bottom", fontsize=6.5,
                     fontweight="bold" if vk == "dualpage_ridge" else "normal", color=col if vk != "static" else "#444444")
    ax4.annotate(
        "32K 领先基座（No TTT UPD）+2.70 pp\n(155/156 与官方稠密完全一致)",
        xy=(2 - wr, 91.55),
        xytext=(0.50, 93.4),
        fontsize=7.0, fontweight="bold", color=C_DP,
        bbox=dict(boxstyle="round,pad=0.20", fc="#FFF4EC", ec=C_DP, lw=0.7),
        arrowprops=dict(arrowstyle="->", color=C_DP, lw=0.9, shrinkA=1.5, shrinkB=2.0),
    )
    ax4.set_xticks(xr); ax4.set_xticklabels(["8K", "16K", "32K"])
    ax4.set_xlim(-0.55, 2.55)
    ax4.set_xlabel("上下文长度"); ax4.set_ylabel("RULER-13 准确率 (%)")
    ax4.set_ylim(78, 100.8)
    ax4.set_title("(d) 32 层 Llama-3.1-8B-NHS 闭式岭回归 RULER-13（468 样本全通）")
    ax4.legend(loc="upper center", ncol=3, fontsize=6.3, columnspacing=0.6, handlelength=1.1)
    clean_ax(ax4)

    save_dual(fig, out_dir, "fig_r3_serving_and_generalization", manifest, [s_m3, s_tr, s_sel, s_rid],
              "中文报告图：Round 3 连续批处理、真开环在线 Trace、硬稀疏 Select-TTT 与 Llama-8B 闭式岭回归")


def gen_report_fig3_r4_hw_model(out_dir: Path, manifest: List[Dict[str, Any]]) -> None:
    s_hw = {
        "l4_gate": ("results/round4/l4_gate/hw_model/r4_hw_summary.json", "results/round4/l4_gate/hw_model/r4_hw_records.jsonl"),
        "a100":    ("results/round4/a100/hw_model/r4_hw_summary.json",    "results/round4/a100/hw_model/r4_hw_records.jsonl"),
        "g4":      ("results/round4/g4/hw_model/r4_hw_summary.json",      "results/round4/g4/hw_model/r4_hw_records.jsonl"),
    }
    hw_s = {g: load_json(DUALPAGE_ROOT / sp) for g, (sp, _) in s_hw.items()}
    hw_r = {g: load_jsonl(DUALPAGE_ROOT / rp) for g, (_, rp) in s_hw.items()}
    ncu_c = {g: calibrate_ncu_informed_model(hw_s[g], hw_r[g]) for g in s_hw}

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.9), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.08, h_pad=0.06, wspace=0.06, hspace=0.08)
    ax1, ax2, ax3, ax4 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    st_lbls = ["S0 朴素\nPyTorch", "S1 +Triton\nSplit-T", "S2 +L2\n共享广播", "S3 +子页\n双图 T2"]
    xs = np.arange(4); w = 0.25
    g_zh = {"l4_gate": "L4 22 GB", "a100": "A100 40 GB", "g4": "RTX PRO 6000 95 GB"}
    for gi, gk in enumerate(["l4_gate", "a100", "g4"]):
        st = hw_s[gk]["optimization_ladder"]["stages"][:4]
        tot = hw_s[gk]["optimization_ladder"]["total_speedup_vs_stage0"]
        meds = [float(s["median_ms"]) for s in st]
        bars = ax1.bar(xs + (gi - 1) * w, meds, width=w * 0.90,
                       color=GPU_STYLE[gk]["color"], hatch=GPU_STYLE[gk]["hatch"],
                       label=f"{g_zh[gk]} (总加速 {tot:.2f}×)")
        for bi, (bar, mv) in enumerate(zip(bars, meds)):
            if bi in (0, 3):
                dx_l = -0.05 if (bi == 0 and gi == 0) else 0.0
                ax1.text(bar.get_x() + bar.get_width() / 2 + dx_l, mv * 1.15, f"{mv:.2f}",
                         ha="center", va="bottom", fontsize=6.4, color=GPU_STYLE[gk]["color"],
                         fontweight="bold" if bi == 3 else "normal")
    ax1.set_yscale("log"); ax1.set_ylim(0.2, 38)
    ax1.set_xticks(xs); ax1.set_xticklabels(st_lbls)
    ax1.set_ylabel("锁频中位延迟 (ms, 对数)")
    ax1.set_title("(a) 跨三代 GPU 四级内核优化阶梯（锁频实测）")
    ax1.legend(loc="upper right", fontsize=7.0)
    clean_ax(ax1)

    rows_lat = hw_s["g4"]["stencil_table2_ncu_vs_model"]["rows"]
    rows_ncu = ncu_c["g4"]["ncu_informed"]["stencil_table2"]["rows"]
    ncu_p = {r["probe_name"]: r["pred_dram_bytes"] for r in rows_ncu}
    lu_lat = {r["probe_name"]: r for r in rows_lat}
    picks = [
        ("ncu_unshared_B8_L8192_G8", "独享\nB=8"),
        ("ncu_shared_B8_L8192_G1", "共享\nB=8"),
        ("ncu_shared_B16_L8192_G1", "共享\nB=16"),
        ("ncu_t2_subpage_graph_B8_L8192_G1", "T2 双图\nB=8"),
        ("ncu_hardsparse_skip50_B8_L8192_G8", "硬稀疏\n50%"),
        ("ncu_hardsparse_skip75_B8_L8192_G8", "硬稀疏\n75%"),
    ]
    mm, lm, cm, lbs = [], [], [], []
    for pn, sh in picks:
        r = lu_lat.get(pn)
        if not r or r.get("measured_dram_bytes") is None:
            continue
        lbs.append(sh)
        mm.append(float(r["measured_dram_bytes"]) / 1e6)
        lm.append(float(r["pred_dram_bytes"]) / 1e6)
        cm.append(float(ncu_p.get(pn, r["pred_dram_bytes"])) / 1e6)
    xn = np.arange(len(lbs)); wn = 0.26
    ax2.bar(xn - wn, mm, width=wn, color=C_COW_PLLM, hatch="...", label="实测 ncu DRAM")
    ax2.bar(xn,      lm, width=wn, color=C_DP_ALT,   hatch="\\\\", label="仅计时拟合 (误差 75.8%)")
    ax2.bar(xn + wn, cm, width=wn, color=C_DP,       hatch="///", label="ncu 校准 ρ_L2 (误差 1.86%)")
    ax2.annotate(
        "共享前缀 DRAM 锐降 7.75×\nL2 命中率 9.8% → 46.7%",
        xy=(1 - wn, mm[1] + 25),
        xytext=(1 - wn - 0.14, 1100),
        ha="left", va="bottom", fontsize=7.1, fontweight="bold", color=C_DP,
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFF4EC", ec=C_DP, lw=0.7),
        arrowprops=dict(arrowstyle="->", color=C_DP, lw=0.9, relpos=(0.06, 0.0), shrinkA=1.5, shrinkB=2.5),
    )
    ax2.set_xticks(xn); ax2.set_xticklabels(lbs)
    ax2.set_ylabel("单次启动 DRAM 流量 (MB)"); ax2.set_ylim(0, 2060)
    ax2.set_title("(b) 真实 ncu 硬件计数器与解析模型校准（RTX PRO 6000）")
    ax2.legend(loc="upper right", fontsize=6.7)
    clean_ax(ax2)

    cats = ["stalled_long_scoreboard", "stalled_short_scoreboard", "stalled_barrier"]
    clbls = ["长记分牌（访存延迟）", "短记分牌", "同步屏障", "其他"]
    ccols = [C_DP, C_COW_PLLM, C_DP_ALT, "#CCCCCC"]
    g_ord = ["l4_gate", "a100", "g4"]
    yp = np.arange(len(g_ord)); left = np.zeros(len(g_ord))
    for ci, cat in enumerate(cats):
        vals = np.array([float(hw_s[g]["proton_summary"]["pcsampling_stall_breakdown"]["stall_pct"].get(cat, 0.0)) for g in g_ord])
        ax3.barh(yp, vals, left=left, height=0.52, color=ccols[ci], edgecolor="white", lw=0.6, label=clbls[ci])
        for yi, (lv, v) in enumerate(zip(left, vals)):
            if v >= 7.5:
                fs_v = 6.5 if v < 11.5 else 7.4
                ax3.text(lv + v / 2, yi, f"{v:.1f}%", ha="center", va="center",
                         fontsize=fs_v, color="white", fontweight="bold")
        left += vals
    other = np.maximum(0.0, 100.0 - left)
    ax3.barh(yp, other, left=left, height=0.52, color=ccols[3], edgecolor="white", lw=0.6, label=clbls[3])
    for yi, (lv, v) in enumerate(zip(left, other)):
        if v >= 12.0:
            ax3.text(lv + v / 2, yi, f"{v:.1f}%", ha="center", va="center",
                     fontsize=7.0, color="#333333", fontweight="bold")
    ax3.set_yticks(yp); ax3.set_yticklabels(["L4 22 GB", "A100 40 GB", "RTX PRO 6000"])
    ax3.set_xlim(0, 100); ax3.set_ylim(-0.5, 3.0)
    ax3.set_xlabel("Warp 停顿样本占比 (%)")
    ax3.set_title("(c) Triton Proton PC 采样停顿诊断（CUPTI 膨胀仅 1.003–1.044×）")
    ax3.legend(loc="upper center", ncol=2, fontsize=6.9)
    clean_ax(ax3, grid_axis="x")

    pd2 = hw_s["g4"]["phase_diagram_2d"]
    cells = pd2["cells"]
    bgs = sorted({round(float(c["shared_branch_factor"]), 2) for c in cells})
    lens = sorted({int(c["context_len"]) for c in cells})
    mat = np.full((len(lens), len(bgs)), np.nan)
    lu = defaultdict(list)
    for c in cells:
        if c.get("speedup_dual_vs_primal") is not None:
            lu[(int(c["context_len"]), round(float(c["shared_branch_factor"]), 2))].append(float(c["speedup_dual_vs_primal"]))
    for ri, L in enumerate(lens):
        for ci, bg in enumerate(bgs):
            if lu.get((L, bg)):
                mat[ri, ci] = statistics.median(lu[(L, bg)])
    cmap = soft_rdylbu_cmap()
    vmin, vmax = 0.10, 1.90
    im = ax4.imshow(mat, aspect="auto", origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
    cbar = fig.colorbar(im, ax=ax4, fraction=0.048, pad=0.03)
    cbar.set_label("Dual / CoW-pLLM 加速比 (×)", fontsize=7.6)
    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    for ri in range(len(lens)):
        for ci in range(len(bgs)):
            v = mat[ri, ci]
            if not math.isnan(v):
                reg = "对偶优" if v >= 1.1 else ("原态优" if v <= 0.9 else "混合")
                tc = contrast_text_color(cmap(norm(v)), threshold=0.45)
                ax4.text(ci, ri, f"{v:.2f}×\n{reg}", ha="center", va="center", fontsize=6.7, color=tc, fontweight="bold")
    l_star = float(pd2.get("analytic_crossover_context_len", 4053.33))
    ax4.axhspan(-0.84, -0.50, facecolor="#EBF4FB", edgecolor="none", zorder=0)
    ax4.axhline(-0.50, color="#222222", ls="--", lw=1.2, zorder=3)
    ax4.text((len(bgs) - 1) / 2.0, -0.67,
             f"解析临界交点 $L^*_{{\\mathrm{{FP32}}}}={l_star:,.0f}$ tok（$L < L^*$ 时对偶更优）",
             ha="center", va="center", fontsize=6.7, fontweight="bold", color="#1B365D", zorder=4)
    ax4.set_xlim(-0.5, len(bgs) - 0.5)
    ax4.set_ylim(-0.84, len(lens) - 0.5)
    ax4.set_xticks(np.arange(len(bgs))); ax4.set_xticklabels([f"{bg:g}" for bg in bgs])
    ax4.set_yticks(np.arange(len(lens))); ax4.set_yticklabels([f"{L//1024}K" for L in lens])
    ax4.set_xlabel("共享分支度 $B_g = B / G$"); ax4.set_ylabel("已提交上下文长度 $L$")
    ax4.set_title("(d) 二维原/对偶争用相图（RTX PRO 6000，理论交点 $L^*=4,053$ tok）")
    ax4.grid(False)

    srcs = [v[0] for v in s_hw.values()] + [v[1] for v in s_hw.values()]
    save_dual(fig, out_dir, "fig_r4_hw_counters_and_model", manifest, srcs,
              "中文报告图：Round 4 四级优化阶梯、真实 ncu 计数器校准、Proton PC 采样与二维相图")


def gen_report_fig4_r4_slo_vllm_quality(out_dir: Path, manifest: List[Dict[str, Any]]) -> None:
    s_g4_sg = "results/round4/g4/slo_nvml/sharegpt/r4_slo_records.jsonl"
    s_g4_ca = "results/round4/g4/slo_nvml/code_agent/r4_slo_records.jsonl"
    s_a100_slo = [f"results/round4/a100/slo_nvml/{t}/r4_slo_records.jsonl"
                  for t in ("sharegpt", "azure_conv", "azure_code", "code_agent")]
    s_vllm = "results/round4/a100/vllm_cal/smoke_qwen3_4b/r4_vllm_calibration_summary.json"
    s_q4b = "results/round4/g4/quality_scout/qwen3_4b_ttt/r4_quality_summary.json"
    s_l8b = "results/round4/g4/quality_scout/llama8b_nhs/r4_quality_summary.json"
    s_m7b = "results/round4/g4/quality_scout/mistral7b_nhs/r4_quality_summary.json"

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.9), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.08, h_pad=0.06, wspace=0.06, hspace=0.08)
    ax1, ax2, ax3, ax4 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # (a) RTX PRO 6000 ShareGPT SLO1_p95 Crossing 90%
    g4_sg = [r for r in load_jsonl(DUALPAGE_ROOT / s_g4_sg) if r.get("measurement_mode") == "clean_timing" and r.get("status") == "collected"]
    for bk, bl, col, mk, ls in [
        ("dualpage_cost_aware", "DualPage 成本感知", C_DP, "o", "-"),
        ("dualpage_autopromo", "DualPage 自动晋升", C_DP_ALT, "D", "--"),
        ("dualpage_always_dual", "DualPage 常驻对偶", C_PURPLE, "^", ":"),
        ("cow_pllm_fp32", "CoW-pLLM FP32", C_COW_PLLM, "s", "-"),
        ("static_qwen3", "基座参考（No TTT UPD）", C_STATIC, "x", "-."),
    ]:
        pts = sorted([(float(r["target_qps"]), float(r["slo_tiers"]["SLO1"]["joint_slo_attainment_p95"]) * 100.0)
                      for r in g4_sg if r.get("baseline") == bk])
        if pts:
            ax1.plot([p[0] for p in pts], [p[1] for p in pts], color=col, marker=mk, ls=ls,
                     lw=2.0 if bk == "dualpage_cost_aware" else 1.5, ms=5.2, label=bl)
    ax1.axhline(90.0, color=C_RED, ls=":", lw=1.2)
    ax1.text(3.98, 92.2, "90% 联合 SLO 门限", color=C_RED, fontsize=7.3, fontweight="bold", ha="right")
    ax1.text(0.55, 42.0,
             "注：5 条曲线达标率重合（maxQ = 2.0 QPS）\n但 DualPage 显存低 30%（13.3 vs 18.9 GiB）",
             fontsize=7.0, color="#222222", va="center",
             bbox=dict(boxstyle="round,pad=0.25", fc="#FFF8F3", ec=C_DP, lw=0.6))
    ax1.set_xlabel("到达率 (QPS)"); ax1.set_ylabel("联合 SLO1 P95 达标率 (%)")
    ax1.set_xlim(0.35, 4.15)
    ax1.set_ylim(-5, 108)
    ax1.set_title("(a) RTX PRO 6000 ShareGPT 联合尾延迟 SLO1（≤500 ms, P95≤50 ms）")
    ax1.legend(loc="lower left", fontsize=6.8, ncol=2)
    clean_ax(ax1)

    # (b) A100 Real NVML Energy per Token (J/tok)
    a100_hw = []
    for p in s_a100_slo:
        a100_hw.extend([r for r in load_jsonl(DUALPAGE_ROOT / p) if r.get("measurement_mode") == "hw_counter" and r.get("status") == "collected"])
    tr_ord = [("sharegpt", "ShareGPT"), ("azure_conv", "Azure-Conv"), ("azure_code", "Azure-Code"), ("code_agent", "Code-Agent")]
    x2 = np.arange(len(tr_ord)); w2 = 0.26
    lu_j = {(r["trace"], r["baseline"]): float(r["j_per_tok"]) for r in a100_hw if r.get("j_per_tok") is not None}
    for bi, (bk, bl, col, ht) in enumerate([
        ("dualpage_cost_aware", "DualPage 成本感知", C_DP, "///"),
        ("dualpage_always_dual", "DualPage 常驻对偶", C_DP_ALT, "\\\\"),
        ("cow_pllm_fp32", "CoW-pLLM FP32", C_COW_PLLM, "..."),
    ]):
        vals = [lu_j.get((t, bk), 0.0) for t, _ in tr_ord]
        bars = ax2.bar(x2 + (bi - 1) * w2, vals, width=w2 * 0.85, color=col, hatch=ht, label=bl)
        if bk == "dualpage_cost_aware":
            for bar, (t, _), v in zip(bars, tr_ord, vals):
                ad = lu_j.get((t, "dualpage_always_dual"), 0.0)
                sav = (ad - v) / ad * 100.0 if ad > 0 else 0.0
                ax2.text(bar.get_x() + bar.get_width() / 2 - 0.035, v + 0.06, f"{v:.2f}\n(−{sav:.0f}%)",
                         ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=C_DP)
    ax2.set_xticks(x2); ax2.set_xticklabels([t[1] for t in tr_ord])
    ax2.set_xlim(-0.55, 3.55)
    ax2.set_ylabel("真实 NVML 单 Token 能耗 (J/tok，越低越好)"); ax2.set_ylim(0, 3.45)
    ax2.set_title("(b) A100 四族真实轨迹 NVML 能效（括号为相对常驻对偶降幅）")
    ax2.legend(loc="upper right", fontsize=6.8)
    clean_ax(ax2)

    # (c) A100 vLLM 0.36.0 No TTT UPD Calibration
    vsum = load_json(DUALPAGE_ROOT / s_vllm)
    pairs = sorted([p for p in vsum["calibration_summary"]["pairs"] if p.get("both_collected")],
                   key=lambda p: (p["exec_mode"], int(p["batch_size"])))
    xl_c = [f"{'Eager' if p['exec_mode']=='eager' else 'CUDA Graph'}\nB={p['batch_size']}" for p in pairs]
    vt = [float(p["upstream_decode_tok_s"]) for p in pairs]
    dt = [float(p["dp_decode_tok_s"]) for p in pairs]
    rats = [float(p["vllm_to_dp_tok_s_ratio"]) for p in pairs]
    x3 = np.arange(len(pairs)); w3 = 0.34
    ax3.bar(x3 - w3 / 2, vt, width=w3, color=C_COW_PLLM, hatch="...", label="vLLM 0.36.0")
    ax3.bar(x3 + w3 / 2, dt, width=w3, color=C_DP,       hatch="///", label="DualPage（No TTT UPD）")
    for i, (v, d, r) in enumerate(zip(vt, dt, rats)):
        ax3.text(i, max(v, d) + 10, f"{r:.2f}×", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    gm = math.exp(sum(math.log(r) for r in rats) / len(rats))
    ax3.text(0.98, 0.95, f"几何均值比: {gm:.2f}×\nDualPage 峰值显存仅占\nvLLM 的 28%–33%",
             transform=ax3.transAxes, va="top", ha="right", fontsize=7.1,
             bbox=dict(boxstyle="round,pad=0.25", fc="#F7F9FB", ec="#CCCCCC"))
    ax3.set_xticks(x3); ax3.set_xticklabels(xl_c)
    ax3.set_ylabel("解码吞吐 (tok/s)"); ax3.set_ylim(0, 445)
    ax3.set_title("(c) A100 vLLM 0.36.0 基座校准（No TTT UPD, L=4K, 30/30 图回放）")
    ax3.legend(loc="upper right", bbox_to_anchor=(0.99, 0.68), fontsize=6.9)
    clean_ax(ax3)

    # (d) 3-Family Exact Parity Audit (RTX PRO 6000)
    fams = [
        ("Qwen3-4B\nTTT", load_json(DUALPAGE_ROOT / s_q4b)),
        ("Llama-3.1-8B\nNHS 岭回归", load_json(DUALPAGE_ROOT / s_l8b)),
        ("Mistral-7B\nv0.3-NHS", load_json(DUALPAGE_ROOT / s_m7b)),
    ]
    x4 = np.arange(len(fams)); w4 = 0.24
    lcos = [float(f["parity_summary"]["logit_cosine"]) * 100.0 for _, f in fams]
    dcos = [float(f["parity_summary"]["delta_cosine"]) * 100.0 for _, f in fams]
    tmat = [float(f["parity_summary"]["token_match_rate"]) * 100.0 for _, f in fams]
    dnll = [float(f["parity_summary"]["max_abs_delta_nll"]) for _, f in fams]
    ax4.bar(x4 - w4, lcos, width=w4 * 0.92, color=C_DP,       hatch="///", label="Logit 余弦 (%)")
    ax4.bar(x4,      dcos, width=w4 * 0.92, color=C_COW_PLLM, hatch="...", label="TTT Δ 余弦 (%)")
    ax4.bar(x4 + w4, tmat, width=w4 * 0.92, color=C_COW_RW,   hatch="xxx", label="贪心 Token 一致 (%)")
    for i, (lc, dn) in enumerate(zip(lcos, dnll)):
        ax4.text(i, lc + 2.0, f"max|ΔNLL|={dn:.4f}\n串扰=0.0%", ha="center", va="bottom",
                 fontsize=6.9, fontweight="bold", color="#222222")
    ax4.set_xticks(x4); ax4.set_xticklabels([f[0] for f in fams])
    ax4.set_ylabel("与官方稠密参考一致性 (%)"); ax4.set_ylim(0, 134)
    ax4.set_yticks([0, 20, 40, 60, 80, 100])
    ax4.set_title("(d) 三家族真实预训练权重精确等价与零分支串扰审计（RTX PRO 6000）")
    ax4.legend(loc="upper center", ncol=3, fontsize=6.7, columnspacing=0.65, handlelength=1.15)
    clean_ax(ax4)

    save_dual(fig, out_dir, "fig_r4_slo_vllm_and_multifamily", manifest,
              [s_g4_sg, s_g4_ca] + s_a100_slo + [s_vllm, s_q4b, s_l8b, s_m7b],
              "中文报告图：Round 4 多 QPS 联合 SLO、NVML 能效、vLLM 0.36.0 校准与三家族精确等价审计")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate DualPage paper figures & Chinese report figures.")
    parser.add_argument("--paper-dir", type=Path, default=PAPER_DIR / "figures")
    parser.add_argument("--report-dir", type=Path, default=DUALPAGE_ROOT / "docs" / "report" / "figures")
    parser.add_argument("--paper-only", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument(
        "--figs",
        type=str,
        default="all",
        help="Comma-separated paper figure IDs to generate (e.g. '6,7,9,app1' or '1,8'; default 'all'). Never overwrites fig03 unless --legacy-diagrams is passed.",
    )
    parser.add_argument(
        "--legacy-diagrams",
        action="store_true",
        help="Also regenerate legacy matplotlib fig03_architecture_overview and combined fig05_kernel_microarch (disabled by default to protect PaperBanana diagrams).",
    )
    args = parser.parse_args()

    selected_figs = None if args.figs.strip().lower() == "all" else {s.strip().lower() for s in args.figs.split(",") if s.strip()}

    def _want(fid: str) -> bool:
        return selected_figs is None or fid.lower() in selected_figs

    paper_manifest: List[Dict[str, Any]] = []
    report_manifest: List[Dict[str, Any]] = []

    if not args.report_only:
        args.paper_dir.mkdir(parents=True, exist_ok=True)
        apply_paper_style()
        if _want("1"):
            gen_fig01_teaser(args.paper_dir, paper_manifest)
        if _want("2"):
            gen_fig02_motivation(args.paper_dir, paper_manifest)
        if args.legacy_diagrams and _want("3"):
            gen_fig03_architecture(args.paper_dir, paper_manifest)
        if _want("4"):
            gen_fig04_phase_diagram(args.paper_dir, paper_manifest)
        if _want("5b"):
            gen_fig05b_2graph_overhead(args.paper_dir, paper_manifest)
        if args.legacy_diagrams and _want("5"):
            gen_fig05_kernel_microarch(args.paper_dir, paper_manifest)
        if _want("6"):
            gen_fig06_hw_counters_roofline_ladder(args.paper_dir, paper_manifest)
        if _want("7"):
            gen_fig07_upstream_pllm_and_vllm(args.paper_dir, paper_manifest)
        if _want("8"):
            gen_fig08_slo_goodput_and_serving(args.paper_dir, paper_manifest)
        if _want("9"):
            gen_fig09_quality_and_generalization(args.paper_dir, paper_manifest)
        if _want("10_sens"):
            gen_fig10_robustness_and_sensitivity(args.paper_dir, paper_manifest)
        if _want("11"):
            gen_fig11_multimodel_scaling(args.paper_dir, paper_manifest)
        if _want("app1"):
            gen_fig_app_multimodel_scaling(args.paper_dir, paper_manifest)
        if _want("app2"):
            gen_fig_app_subpage_and_ladder(args.paper_dir, paper_manifest)
        if _want("app3"):
            gen_fig_app_controller_3gpu(args.paper_dir, paper_manifest)
        if _want("app4"):
            gen_fig_app_nvml_vllm_and_slo(args.paper_dir, paper_manifest)
        if _want("app5"):
            gen_fig_app_r7_a100_real_traces(args.paper_dir, paper_manifest)

    if not args.paper_only:
        args.report_dir.mkdir(parents=True, exist_ok=True)
        apply_zh_report_style()
        gen_report_fig1_r3_pllm(args.report_dir, report_manifest)
        gen_report_fig2_r3_serving_generalization(args.report_dir, report_manifest)
        gen_report_fig3_r4_hw_model(args.report_dir, report_manifest)
        gen_report_fig4_r4_slo_vllm_quality(args.report_dir, report_manifest)

    out = {"paper_figures": paper_manifest, "report_figures": report_manifest}
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
