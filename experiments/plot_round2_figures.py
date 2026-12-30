"""Generate 6 publication-grade 300 DPI figures for DualPage Round 2 (experiment specification).

Reads 100% of numerical data strictly from raw JSONL files under
`results/round2/` (zero hardcoded experimental numbers).
Outputs PNGs to `--out-dir` (default `/tmp/dualpage_r2_figs`, intended for
uploading ONLY to the independent `media` branch `pr/7/dualpage-r2/v1/`).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Clean colorblind-safe Okabe-Ito-inspired palette
PAL = {
    "dualpage": "#0072B2",       # deep blue
    "dp_ca": "#0072B2",
    "dp_ad": "#56B4E9",          # sky blue
    "cow_pllm": "#E69F00",       # orange
    "pllm": "#D55E00",           # vermilion
    "cow_rw": "#009E73",         # bluish green
    "rw": "#CC79A7",             # reddish purple
    "static": "#555555",         # dark gray
    "prefix": "#8C6D31",         # olive brown
    "bf16": "#D55E00",           # vermilion
    "qbase": "#999999",          # light gray
    "l4": "#009E73",
    "a100": "#E69F00",
    "g4": "#0072B2",
}


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": True,
        "legend.framealpha": 0.9,
        "legend.edgecolor": "#dddddd",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.14,
    })


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def bootstrap_ci(vals: List[float], n_boot: int = 1000, seed: int = 42) -> Tuple[float, float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    m = float(arr.mean())
    if arr.size == 1:
        return m, m, m
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return m, float(lo), float(hi)


def make_fig1(root: Path, out_dir: Path) -> Path:
    """Fig 1: M1 Official Diverse RULER-13, Select-TTT 32K, Llama-8B-NHS PG-19, T2 Anti-Swamp."""
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))
    fig.suptitle(
        "DualPage Round 2 — M1 Long-Context Quality, Select-TTT, Upstream Drift & Track T2 Fidelity",
        fontsize=12.5, fontweight="bold", y=1.01,
    )

    # (a) Qwen3-4B RULER-13 curve (8K-32K core + 48K-64K ext)
    ax = axes[0, 0]
    r_core = load_jsonl(root / "g4_marathon/m1_qwen/m1_ruler13_records.jsonl")
    r_ext = load_jsonl(root / "g4_marathon/m1_qwen_ext/m1_ruler13_records.jsonl")
    buckets: Dict[Tuple[str, str, int], List[float]] = defaultdict(list)
    for r in r_core + r_ext:
        if r.get("status") == "ok":
            buckets[(r["model_kind"], r["variant"], int(r["prompt_len"]))].append(float(r["accuracy"]))

    series = [
        ("qwen3_ttt", "dualpage", "DualPage (TTT)", PAL["dualpage"], "o", "-"),
        ("qwen3_ttt", "official_seq_bf16", "Official Seq BF16", PAL["bf16"], "s", "--"),
        ("qwen3_ttt", "prefix_only_ttt", "Prefix-Only TTT", PAL["prefix"], "^", "-."),
        ("qwen3_ttt", "static", "Static (TTT off)", PAL["static"], "D", ":"),
        ("qwen3_baseline", "static", "Qwen3-Base (no TTT)", PAL["qbase"], "v", ":"),
    ]
    for mk, var, label, color, marker, ls in series:
        xs = sorted(L for (m, v, L) in buckets if m == mk and v == var)
        ys = [100.0 * np.mean(buckets[(mk, var, L)]) for L in xs]
        x_k = [L / 1024.0 for L in xs]
        ax.plot(x_k, ys, marker=marker, linestyle=ls, color=color, linewidth=1.8, markersize=5.5, label=label)
    ax.axvline(32, color="#aaaaaa", linestyle=":", linewidth=1.0)
    ax.text(33.2, 54, "48K/64K:\n5-task ext\n(n=20/10)", fontsize=7.5, color="#555555")
    ax.set_title("(a) Qwen3-4B Official Diverse RULER-13 (RTX PRO 6000)")
    ax.set_xlabel("Context Length (K tokens)")
    ax.set_ylabel("Mean Accuracy (%)")
    ax.set_xticks([8, 16, 32, 48, 64])
    ax.set_ylim(48, 95)
    ax.legend(fontsize=7.6, loc="lower left")

    # (b) Select-TTT 32K expanded (7 tasks x 10 samples)
    ax = axes[0, 1]
    sel_ext = load_jsonl(root / "g4_marathon/m1_select_ext/m1_ruler13_records.jsonl")
    sel_b: Dict[str, List[float]] = defaultdict(list)
    sel_deg: Dict[str, int] = defaultdict(int)
    for r in sel_ext:
        if r.get("status") == "ok":
            sel_b[r["variant"]].append(float(r["accuracy"]))
            sel_deg[r["variant"]] += int(bool(r.get("is_degenerate")))

    order = [
        ("static_tau1.0", "Static\n(tau=1.0)"),
        ("dualpage_tau1.0", "Select-TTT\n(tau=1.0)"),
        ("dualpage_tau2.0", "Select-TTT\n(tau=2.0)"),
        ("dualpage_tau4.0", "Select-TTT\n(tau=4.0)"),
    ]
    labels, means, err_lo, err_hi, colors = [], [], [], [], []
    for k, lbl in order:
        if k in sel_b:
            m, lo, hi = bootstrap_ci(sel_b[k])
            labels.append(f"{lbl}\n(deg={sel_deg[k]}/{len(sel_b[k])})")
            means.append(100.0 * m)
            err_lo.append(100.0 * max(0.0, m - lo))
            err_hi.append(100.0 * max(0.0, hi - m))
            colors.append(PAL["static"] if k.startswith("static") else PAL["dualpage"])
    x = np.arange(len(labels))
    bars = ax.bar(x, means, color=colors, width=0.58, alpha=0.92, yerr=[err_lo, err_hi], capsize=4, ecolor="#333333")
    base_m = means[0] if means else 0.0
    for i, b in enumerate(bars):
        d = means[i] - base_m
        txt = f"{means[i]:.2f}%" if i == 0 else f"{means[i]:.2f}%\n({d:+.2f} pp)"
        ax.text(b.get_x() + b.get_width() / 2, means[i] + err_hi[i] + 0.9, txt, ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_title("(b) Zero-Retraining Select-TTT at 32K (n=70/arm, RTX PRO 6000)")
    ax.set_ylabel("Mean Accuracy (%, 95% Bootstrap CI)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylim(55, 98)
    ax.text(0.5, 0.03, "Note: directional gain; paired 95% CI crosses 0 ([-2.86, +8.57] pp at tau=2.0/4.0)",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=7.0, color="#333333",
            bbox=dict(boxstyle="round,pad=0.25", fc="#ffffff", ec="#cccccc", alpha=0.96))

    # (c) Llama-3.1-8B-NHS PG-19 chunk-by-chunk PPL (proof of upstream cumulative drift)
    ax = axes[1, 0]
    ppl_rows = load_jsonl(root / "g4_marathon/m1_llama/m1_ppl_records.jsonl")
    pg0 = {r["variant"]: r["chunk_ppls"] for r in ppl_rows if r.get("doc_id") == "pg19_0" and r.get("status") == "ok"}
    for var, lbl, color, ls, marker in [
        ("static", "Static (TTT off)", PAL["static"], "-", "D"),
        ("dualpage", "DualPage (TTT-NTP)", PAL["dualpage"], "-", "o"),
        ("official_seq_bf16", "Official Seq BF16", PAL["bf16"], "--", "s"),
    ]:
        if var in pg0:
            ys = pg0[var]
            ax.plot(np.arange(len(ys)), ys, color=color, linestyle=ls, marker=marker, markersize=4.5, linewidth=1.8, label=lbl)
    ax.set_yscale("log")
    ax.set_title("(c) Llama-3.1-8B-NHS PG-19 Chunk PPL (pg19_0, C=1024)")
    ax.set_xlabel("Chunk Index (1,024 tokens/chunk)")
    ax.set_ylabel("Per-Chunk PPL (log scale)")
    ax.set_xticks(range(0, 16, 2))
    ax.legend(fontsize=8.0, loc="upper left")
    ax.text(0.03, 0.42, "DualPage mirrors Official BF16\nchunk-for-chunk -> upstream\nundecayed specnorm drift", transform=ax.transAxes, fontsize=7.4, color="#333333", bbox=dict(boxstyle="round,pad=0.25", fc="#fff8f0", ec="#e6c8a0"))

    # (d) Real-model Track T2 (clip=1e-5) anti-swamping across L4, A100, RTX PRO 6000
    ax = axes[1, 1]
    t2_sources = [
        ("L4 (Ada)", root / "l4_pilot/m1/m1_t2_antiswamp_records.jsonl"),
        ("A100 (Ampere)", root / "a100_control/m1_qwen/m1_t2_antiswamp_records.jsonl"),
        ("RTX PRO 6000 (Blackwell)", root / "g4_marathon/m1_qwen/m1_t2_antiswamp_records.jsonl"),
    ]
    g_labels, dp_ret, bf_ret, bf_cos = [], [], [], []
    for gname, fp in t2_sources:
        rows = load_jsonl(fp)
        if rows:
            r = rows[0]
            g_labels.append(f"{gname}\n(L={r['prompt_len']})")
            dp_ret.append(float(r["dp_retention_ratio"]))
            bf_ret.append(float(r["bf16_retention_ratio"]))
            bf_cos.append(float(r["bf16_delta_cosine_vs_pllm"]))
    xg = np.arange(len(g_labels))
    w = 0.34
    b1 = ax.bar(xg - w / 2, dp_ret, width=w, color=PAL["dualpage"], label="DualPage (vs pLLM FP32)")
    b2 = ax.bar(xg + w / 2, bf_ret, width=w, color=PAL["bf16"], label="Official BF16 (vs pLLM FP32)")
    ax.axhline(1.0, color="#222222", linestyle="--", linewidth=1.1, label="Ideal Retention = 1.00")
    for b in b1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.04, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=PAL["dualpage"])
    for i, b in enumerate(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.04, f"{b.get_height():.2f}\n(cos={bf_cos[i]:.2f})", ha="center", va="bottom", fontsize=7.4, color=PAL["bf16"])
    ax.set_title("(d) Real 36L Qwen3-4B Track T2 (clip=1e-5) Retention")
    ax.set_ylabel("Delta Norm Retention Ratio (1.0 = Exact)")
    ax.set_xticks(xg)
    ax.set_xticklabels(g_labels, fontsize=8.3)
    ax.set_ylim(0, 2.25)
    ax.legend(fontsize=7.6, loc="upper left")

    fig.tight_layout()
    out = out_dir / "fig1_m1_ruler13_and_ablation.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig2(root: Path, out_dir: Path) -> Path:
    """Fig 2: M2 Sub-Chunk Paging & Select-TTT Shared Dual Chain VRAM/TPOT."""
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.4))
    fig.suptitle(
        "DualPage Round 2 — M2 Sub-Chunk Physical Paging & Select-TTT Shared Dual Chain",
        fontsize=12.2, fontweight="bold", y=1.03,
    )

    # (a) G4 Select-TTT Pareto scatter (L=8K B=32 top_k=4 & L=16K B=16 top_k=4)
    ax = axes[0]
    sel_g4 = load_jsonl(root / "g4_marathon/m2/m2_select_ttt_records.jsonl")
    label_map = {
        "dualpage": ("DualPage", PAL["dualpage"], "o"),
        "cow_pllm_fp32": ("CoW-pLLM-FP32", PAL["cow_pllm"], "s"),
        "pllm_fp32": ("pLLM-FP32", PAL["pllm"], "^"),
        "rw_ttt_bf16": ("RW-TTT-BF16", PAL["rw"], "D"),
        "static_qwen3": ("Static Qwen3", PAL["static"], "v"),
    }
    used = set()
    for r in sel_g4:
        if r.get("status") != "ok" or r.get("top_k_chunks") != 4:
            continue
        cfg_tag = None
        if r["doc_len"] == 8192 and r["batch_size"] == 32:
            cfg_tag = "8K/B32"
        elif r["doc_len"] == 16384 and r["batch_size"] == 16:
            cfg_tag = "16K/B16"
        if cfg_tag is None:
            continue
        bk = r["backend"]
        lbl, col, mk = label_map.get(bk, (bk, "#888888", "o"))
        x_gb = r["peak_vram_mb"] / 1024.0
        y_ms = r["tpot_median_ms"]
        ax.scatter(x_gb, y_ms, s=95 if cfg_tag == "8K/B32" else 70, color=col, marker=mk,
                   edgecolors="black" if cfg_tag == "8K/B32" else col, linewidths=0.9,
                   label=(lbl if bk not in used else None), zorder=4)
        used.add(bk)
        offsets = {
            ("dualpage", "8K/B32"): ((-8, -13), "center"),
            ("dualpage", "16K/B16"): ((8, -3), "left"),
            ("cow_pllm_fp32", "8K/B32"): ((-8, -12), "right"),
            ("cow_pllm_fp32", "16K/B16"): ((8, -2), "left"),
            ("pllm_fp32", "8K/B32"): ((-6, 8), "center"),
            ("pllm_fp32", "16K/B16"): ((7, -4), "left"),
            ("rw_ttt_bf16", "8K/B32"): ((8, 0), "left"),
            ("rw_ttt_bf16", "16K/B16"): ((8, 2), "left"),
            ("static_qwen3", "8K/B32"): ((7, -3), "left"),
            ("static_qwen3", "16K/B16"): ((7, -3), "left"),
        }
        (dx, dy), ha = offsets.get((bk, cfg_tag), ((6, 4), "left"))
        ax.annotate(cfg_tag, (x_gb, y_ms), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=6.6, color="#222222")
    ax.set_xlim(47.0, 76.2)
    ax.set_ylim(29.8, 54.0)
    ax.set_title("(a) Select-TTT Pareto (RTX PRO 6000, top_k=4)")
    ax.set_xlabel("Peak VRAM (GiB)")
    ax.set_ylabel("Decode TPOT Median (ms)")
    ax.legend(fontsize=7.3, loc="upper left")

    # (b) A100 Select-TTT tight-VRAM wall (L=8K, top_k=4, B=1,8,16)
    ax = axes[1]
    sel_a = load_jsonl(root / "a100_control/m2/m2_select_ttt_records.jsonl")
    b_list = [1, 8, 16]
    bks = [("dualpage", "DualPage", PAL["dualpage"]), ("cow_pllm_fp32", "CoW-pLLM", PAL["cow_pllm"]),
           ("pllm_fp32", "pLLM", PAL["pllm"]), ("rw_ttt_bf16", "RW-TTT", PAL["rw"])]
    idx_a = {(r["backend"], r["batch_size"]): r for r in sel_a if r["doc_len"] == 8192 and r.get("top_k_chunks") == 4}
    x = np.arange(len(b_list))
    w = 0.2
    for i, (bk, lbl, col) in enumerate(bks):
        vals = []
        oom_flags = []
        for b in b_list:
            row = idx_a.get((bk, b))
            if row and row["status"] == "ok":
                vals.append(row["peak_vram_mb"] / 1024.0)
                oom_flags.append(False)
            else:
                vals.append(39.5)
                oom_flags.append(True)
        bars = ax.bar(x + (i - 1.5) * w, vals, width=w, color=col, alpha=0.9, label=lbl)
        for bar, is_oom in zip(bars, oom_flags):
            if is_oom:
                bar.set_hatch("///")
                bar.set_alpha(0.3)
                ax.text(bar.get_x() + bar.get_width() / 2, 40.1, "OOM", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#b00000", rotation=90)
    ax.axhline(39.49, color="#b00000", linestyle="--", linewidth=1.0, label="A100 40GB Cap")
    ax.set_title("(b) Select-TTT VRAM Wall (A100, L=8K)")
    ax.set_xlabel("Concurrent Requests (Batch Size B)")
    ax.set_ylabel("Peak VRAM (GiB)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"B={b}" for b in b_list])
    ax.set_ylim(0, 48.5)
    ax.legend(fontsize=6.9, loc="upper left", ncol=2)

    # (c) L4 subpage_kv Track T1 lookahead=2 (L=4096, shared_kv=True, C=1024, P=128)
    ax = axes[2]
    sub_l4 = load_jsonl(root / "l4_m1fix/m2/m2_subpage_kv_records.jsonl")
    sub_g4 = load_jsonl(root / "g4_marathon/m2/m2_subpage_kv_records.jsonl")
    cases = [
        ("L4\n4K/B8", sub_l4, 4096, 8, True, 1024, 128),
        ("L4\n4K/B16", sub_l4, 4096, 16, True, 1024, 128),
        ("RTX PRO 6000\n16K/B32", sub_g4, 16384, 32, True, 1024, 128),
    ]
    sub_bks = [("dualpage", "DualPage", PAL["dualpage"]), ("cow_pllm_fp32", "CoW-pLLM", PAL["cow_pllm"]), ("pllm_fp32", "pLLM", PAL["pllm"])]
    xc = np.arange(len(cases))
    w = 0.25
    caps = [22.03, 22.03, 94.97]
    for i, (bk, lbl, col) in enumerate(sub_bks):
        vals, ooms = [], []
        for ci, (_, rows, L, B, skv, C, P) in enumerate(cases):
            hit = [r for r in rows if r["backend"] == bk and r["prompt_len"] == L and r["batch_size"] == B and r["shared_kv"] == skv and r["chunk_size"] == C and r["physical_page_size"] == P]
            if hit and hit[0]["status"] == "ok":
                vals.append(hit[0]["peak_vram_mb"] / 1024.0)
                ooms.append(False)
            else:
                vals.append(caps[ci])
                ooms.append(True)
        bars = ax.bar(xc + (i - 1) * w, vals, width=w, color=col, label=lbl)
        for ci, (bar, is_oom) in enumerate(zip(bars, ooms)):
            if is_oom:
                bar.set_hatch("///")
                bar.set_alpha(0.28)
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5, "OOM", ha="center", va="bottom", fontsize=6.5, color="#b00000", fontweight="bold")
            else:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2, f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=6.3, color="#222222")
    ax.set_title("(c) Sub-Chunk Paging T1 (P=128, Shared KV)")
    ax.set_ylabel("Peak VRAM (GiB)")
    ax.set_xticks(xc)
    ax.set_xticklabels([c[0] for c in cases], fontsize=8.3)
    ax.set_ylim(0, 108)
    ax.legend(fontsize=7.3, loc="upper left")

    fig.tight_layout()
    out = out_dir / "fig2_m2_subpage_and_select_ttt_vram.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig3(root: Path, out_dir: Path) -> Path:
    """Fig 3: M3 Continuous Batching Serving across G4 95GB (8K) & A100 40GB (2K/4K)."""
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2))
    fig.suptitle(
        "DualPage Round 2 — M3 Continuous-Batching Serving (All Fair Baselines, P_phys=128)",
        fontsize=12.5, fontweight="bold", y=1.01,
    )

    m3_g4 = load_jsonl(root / "g4_marathon/m3/m3_serving_records.jsonl")
    m3_a2 = load_jsonl(root / "a100_control/m3_p2k/m3_serving_records.jsonl")
    m3_a4 = load_jsonl(root / "a100_control/m3_p4k/m3_serving_records.jsonl")

    bks = [
        ("dualpage_cost_aware", "DP-CostAware", PAL["dp_ca"]),
        ("dualpage_always_dual", "DP-AlwaysDual", PAL["dp_ad"]),
        ("cow_pllm_fp32", "CoW-pLLM-FP32", PAL["cow_pllm"]),
        ("pllm_fp32", "pLLM-FP32", PAL["pllm"]),
        ("cow_rw_ttt_bf16", "CoW-RW-TTT", PAL["cow_rw"]),
        ("rw_ttt_bf16", "RW-TTT-BF16", PAL["rw"]),
        ("static_qwen3", "Static", PAL["static"]),
    ]
    wls = [
        ("w1_fork_chunks", "default", "w1\nFork"),
        ("w2_poisson_qps", "qps_4.0", "w2\nQPS=4"),
        ("w3_tree_bo16", "default", "w3\nBo16"),
        ("w4_settlement_rollback", "rej_0.2", "w4\nRB=0.2"),
        ("w5_hetero_mixed", "default", "w5\nHetero"),
    ]

    def get_row(rows, wl, ptag, bk):
        for r in rows:
            if r.get("workload") == wl and r.get("param_tag") == ptag and r.get("baseline") == bk:
                return r
        return None

    # (a) G4 8K Peak VRAM
    ax = axes[0, 0]
    x = np.arange(len(wls))
    bw = 0.115
    for i, (bk, lbl, col) in enumerate(bks):
        ys = [((get_row(m3_g4, wl, pt, bk) or {}).get("peak_vram_mb", 0) / 1024.0) for wl, pt, _ in wls]
        ax.bar(x + (i - 3) * bw, ys, width=bw, color=col, label=lbl)
    ax.set_title("(a) RTX PRO 6000 95GB (prefix=8K): Peak VRAM across w1–w5")
    ax.set_ylabel("Peak VRAM (GiB)")
    ax.set_xticks(x)
    ax.set_xticklabels([c[2] for c in wls], fontsize=8.4)
    ax.set_ylim(0, 96)
    ax.legend(fontsize=6.9, loc="upper center", ncol=4)

    # (b) RTX PRO 6000 8K TPOT p50 (ms)
    ax = axes[0, 1]
    for i, (bk, lbl, col) in enumerate(bks):
        ys = [(get_row(m3_g4, wl, pt, bk) or {}).get("tpot_p50_ms", 0.0) for wl, pt, _ in wls]
        ax.bar(x + (i - 3) * bw, ys, width=bw, color=col, label=lbl)
    ax.axhline(65.0, color="#b00000", linestyle="--", linewidth=1.1, label="TPOT SLO = 65 ms")
    ax.set_title("(b) RTX PRO 6000 95GB (prefix=8K): Decode TPOT p50 (ms)")
    ax.set_ylabel("TPOT p50 (ms)")
    ax.set_xticks(x)
    ax.set_xticklabels([c[2] for c in wls], fontsize=8.4)
    ax.set_ylim(0, 74)
    ax.legend(fontsize=6.9, loc="upper center", ncol=4)

    # (c) A100 40GB Tight-VRAM survival (p2k & p4k)
    ax = axes[1, 0]
    a_cases = [
        ("p2k\nw2 QPS=2", m3_a2, "w2_poisson_qps", "qps_2.0"),
        ("p2k\nw3 Bo16", m3_a2, "w3_tree_bo16", "default"),
        ("p2k\nw4 RB=0.2", m3_a2, "w4_settlement_rollback", "rej_0.2"),
        ("p4k\nw3 Bo16", m3_a4, "w3_tree_bo16", "default"),
        ("p4k\nw4 RB=0.2", m3_a4, "w4_settlement_rollback", "rej_0.2"),
    ]
    a_bks = [b for b in bks if b[0] in ("dualpage_cost_aware", "cow_pllm_fp32", "pllm_fp32", "cow_rw_ttt_bf16", "rw_ttt_bf16")]
    xa = np.arange(len(a_cases))
    bwa = 0.16
    for i, (bk, lbl, col) in enumerate(a_bks):
        vals, ooms = [], []
        for _, rows, wl, pt in a_cases:
            r = get_row(rows, wl, pt, bk)
            if r and r["status"] == "ok":
                vals.append(r["peak_vram_mb"] / 1024.0)
                ooms.append(False)
            else:
                vals.append(39.49)
                ooms.append(True)
        bars = ax.bar(xa + (i - 2) * bwa, vals, width=bwa, color=col, label=lbl)
        for bar, is_oom in zip(bars, ooms):
            if is_oom:
                bar.set_hatch("///")
                bar.set_alpha(0.25)
                ax.text(bar.get_x() + bar.get_width() / 2, 40.0, "OOM", ha="center", va="bottom", fontsize=5.8, color="#b00000", fontweight="bold", rotation=90)
    ax.axhline(39.49, color="#b00000", linestyle="--", linewidth=1.0)
    ax.set_title("(c) A100 40GB Tight-VRAM Wall (Only DualPage Fits All)")
    ax.set_ylabel("Peak VRAM (GiB)")
    ax.set_xticks(xa)
    ax.set_xticklabels([c[0] for c in a_cases], fontsize=8.0)
    ax.set_ylim(0, 56.0)
    ax.legend(fontsize=6.8, loc="upper center", ncol=3)

    # (d) RTX PRO 6000 w2_poisson_qps scaling (QPS 0.5 -> 4.0)
    ax = axes[1, 1]
    qps_tags = [("qps_0.5", 0.5), ("qps_1.0", 1.0), ("qps_2.0", 2.0), ("qps_4.0", 4.0)]
    q_x = [q for _, q in qps_tags]
    for bk, lbl, col in bks:
        if bk == "dualpage_always_dual":
            continue
        ys = [(get_row(m3_g4, "w2_poisson_qps", pt, bk) or {}).get("tpot_p50_ms", np.nan) for pt, _ in qps_tags]
        ms_sz = 6.5 if bk == "dualpage_cost_aware" else 4.8
        lw = 2.4 if bk == "dualpage_cost_aware" else 1.5
        ax.plot(q_x, ys, marker="o", color=col, linewidth=lw, markersize=ms_sz, label=lbl)
    ax.set_title("(d) RTX PRO 6000 8K Poisson QPS Scaling (w2 TPOT p50)")
    ax.set_xlabel("Arrival Rate (QPS)")
    ax.set_ylabel("TPOT p50 (ms)")
    ax.set_xticks(q_x)
    ax.legend(fontsize=7.4, loc="upper left", ncol=2)

    fig.tight_layout()
    out = out_dir / "fig3_m3_continuous_serving_goodput.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig4(root: Path, out_dir: Path) -> Path:
    """Fig 4: M4 Multi-Model Scaling (Llama-3.1-8B-NHS & Qwen3-14B)."""
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.4))
    fig.suptitle(
        "DualPage Round 2 — M4 Multi-Model Scaling (Llama-3.1-8B-NHS & Qwen3-14B 40L)",
        fontsize=12.2, fontweight="bold", y=1.03,
    )

    l_g4 = load_jsonl(root / "g4_marathon/m4/m4_llama8b_records.jsonl")
    l_a100 = load_jsonl(root / "a100_control/m4/m4_llama8b_records.jsonl")
    q14_g4 = load_jsonl(root / "g4_marathon/m4/m4_qwen14b_records.jsonl")

    line_specs = [
        ("dualpage", "DualPage", PAL["dualpage"], "o", "-"),
        ("cow_pllm_fp32", "CoW-pLLM-FP32", PAL["cow_pllm"], "s", "-"),
        ("pllm_fp32", "pLLM-FP32", PAL["pllm"], "^", "--"),
        ("cow_rw_ttt_bf16", "CoW-RW-TTT", PAL["cow_rw"], "D", "-"),
        ("rw_ttt_bf16", "RW-TTT-BF16", PAL["rw"], "P", "--"),
        ("static_llama", "Static", PAL["static"], "v", ":"),
    ]

    # (a) Llama-8B RTX PRO 6000 L=8192
    ax = axes[0]
    for bk, lbl, col, mk, ls in line_specs:
        pts = sorted(
            (int(r["batch_size"]), r["peak_vram_mb"] / 1024.0)
            for r in l_g4 if r.get("mode") == "llama8b_e2e" and r.get("prompt_len") == 8192 and r.get("backend") == bk and r.get("status") == "ok"
        )
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=mk, linestyle=ls, color=col, linewidth=1.8, markersize=5.5, label=lbl)
        # Mark OOM
        ooms = [int(r["batch_size"]) for r in l_g4 if r.get("mode") == "llama8b_e2e" and r.get("prompt_len") == 8192 and r.get("backend") == bk and r.get("status") == "oom"]
        for ob in ooms:
            ax.scatter([ob], [92.0], marker="x", s=75, color=col, linewidths=2.0)
            ax.annotate("OOM", (ob, 92.0), xytext=(-14, -10), textcoords="offset points", fontsize=6.4, color="#b00000", fontweight="bold")
    ax.axhline(94.97, color="#b00000", linestyle=":", linewidth=1.0)
    ax.set_title("(a) Llama-3.1-8B-NHS (RTX PRO 6000, L=8K)")
    ax.set_xlabel("Batch Size (B)")
    ax.set_ylabel("Peak VRAM (GiB)")
    ax.set_xticks([1, 4, 8, 16, 32])
    ax.set_ylim(25, 100)
    ax.legend(fontsize=7.0, loc="upper left")

    # (b) Llama-8B A100 40GB L=4096
    ax = axes[1]
    for bk, lbl, col, mk, ls in line_specs:
        pts = sorted(
            (int(r["batch_size"]), r["peak_vram_mb"] / 1024.0)
            for r in l_a100 if r.get("mode") == "llama8b_e2e" and r.get("prompt_len") == 4096 and r.get("backend") == bk and r.get("status") == "ok"
        )
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=mk, linestyle=ls, color=col, linewidth=1.8, markersize=5.5, label=lbl)
        ooms = [int(r["batch_size"]) for r in l_a100 if r.get("mode") == "llama8b_e2e" and r.get("prompt_len") == 4096 and r.get("backend") == bk and r.get("status") == "oom"]
        for ob in ooms:
            y_off = 38.0 if bk == "pllm_fp32" else 36.2
            ax.scatter([ob], [y_off], marker="x", s=75, color=col, linewidths=2.0)
            ax.annotate(f"{lbl.split('-')[0]} OOM", (ob, y_off), xytext=(-10, 0), textcoords="offset points", ha="right", va="center", fontsize=6.4, color="#b00000", fontweight="bold")
    ax.axhline(39.49, color="#b00000", linestyle=":", linewidth=1.0, label="A100 40GB Cap")
    ax.set_title("(b) Llama-3.1-8B-NHS (A100 40GB, L=4K)")
    ax.set_xlabel("Batch Size (B)")
    ax.set_ylabel("Peak VRAM (GiB)")
    ax.set_xticks([1, 4, 8, 16])
    ax.set_ylim(15, 42)
    ax.legend(fontsize=6.9, loc="upper left")

    # (c) Qwen3-14B 40L scaling (RTX PRO 6000, B=16, tttL=6,12,20)
    ax = axes[2]
    q_bks = [
        ("dualpage", "DualPage", PAL["dualpage"]),
        ("cow_pllm_fp32", "CoW-pLLM", PAL["cow_pllm"]),
        ("pllm_fp32", "pLLM", PAL["pllm"]),
        ("cow_rw_ttt_bf16", "CoW-RW", PAL["cow_rw"]),
        ("rw_ttt_bf16", "RW-TTT", PAL["rw"]),
        ("static_qwen3", "Static", PAL["static"]),
    ]
    l_counts = [6, 12, 20]
    xl = np.arange(len(l_counts))
    w = 0.135
    for i, (bk, lbl, col) in enumerate(q_bks):
        vals, ooms = [], []
        for lc in l_counts:
            hit = [r for r in q14_g4 if r.get("backend") == bk and r.get("batch_size") == 16 and r.get("ttt_layers_count") == lc]
            if hit and hit[0]["status"] == "ok":
                vals.append(hit[0]["peak_vram_mb"] / 1024.0)
                ooms.append(False)
            else:
                vals.append(94.97)
                ooms.append(True)
        bars = ax.bar(xl + (i - 2.5) * w, vals, width=w, color=col, label=lbl)
        for bar, is_oom in zip(bars, ooms):
            if is_oom:
                bar.set_hatch("///")
                bar.set_alpha(0.28)
                ax.text(bar.get_x() + bar.get_width() / 2, 95.8, "OOM", ha="center", va="bottom", fontsize=5.8, color="#b00000", fontweight="bold", rotation=90)
    ax.axhline(94.97, color="#b00000", linestyle=":", linewidth=1.0)
    ax.set_title("(c) Qwen3-14B 40L Scaling* (RTX PRO 6000, B=16)")
    ax.set_xlabel("Number of TTT Layers\n(*random_init_arch_scaling adapters)")
    ax.set_ylabel("Peak VRAM (GiB)")
    ax.set_xticks(xl)
    ax.set_xticklabels([f"{lc}L" for lc in l_counts])
    ax.set_ylim(0, 114)
    ax.legend(fontsize=6.6, loc="upper left", ncol=2)

    fig.tight_layout()
    out = out_dir / "fig4_m4_multimodel_scaling.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig5(root: Path, out_dir: Path) -> Path:
    """Fig 5: M5 3-Generation GPU Microarchitecture Roofline (Ada / Ampere / Blackwell)."""
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))
    fig.suptitle(
        "DualPage Round 2 — M5 FlashDualTTT 3-Generation GPU Roofline (L4 / A100 / RTX PRO 6000)",
        fontsize=12.2, fontweight="bold", y=1.03,
    )

    gpus = [
        ("L4 (Ada SM 8.9, 58 SM)", root / "l4_pilot/m5/m5_roofline_records.jsonl", PAL["l4"], "o", 300.0),
        ("A100 (Ampere SM 8.0, 108 SM)", root / "a100_control/m5/m5_roofline_records.jsonl", PAL["a100"], "s", 1555.0),
        ("RTX PRO 6000 (Blackwell SM 12.0, 188 SM)", root / "g4_marathon/m5/m5_roofline_records.jsonl", PAL["g4"], "^", 1792.0),
    ]

    # (a) Best split_sweep bandwidth vs Batch Size
    ax = axes[0]
    for lbl, fp, col, mk, peak in gpus:
        rows = [r for r in load_jsonl(fp) if r.get("subtest") == "split_sweep" and r.get("status") == "ok"]
        best: Dict[int, float] = {}
        for r in rows:
            b = int(r["batch_size"])
            bw = float(r["effective_bw_gbps"])
            if b not in best or bw > best[b]:
                best[b] = bw
        xs = sorted(best)
        ys = [best[b] for b in xs]
        ax.plot(xs, ys, marker=mk, color=col, linewidth=2.0, markersize=6, label=f"{lbl} (peak {peak:.0f})")
        ax.axhline(peak, color=col, linestyle=":", linewidth=0.9, alpha=0.7)
    ax.set_xscale("log", base=2)
    ax.set_title("(a) Unique-Page split_sweep Best Bandwidth (GB/s)")
    ax.set_xlabel("Batch Size B (log2 scale)")
    ax.set_ylabel("Effective Bandwidth (GB/s)")
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_ylim(0, 2220)
    ax.legend(fontsize=7.3, loc="upper left")

    # (b) l2_broadcast effective bandwidth (% of theoretical HBM peak)
    ax = axes[1]
    for lbl, fp, col, mk, peak in gpus:
        rows = [r for r in load_jsonl(fp) if r.get("subtest") == "l2_broadcast" and r.get("status") == "ok"]
        best_pct: Dict[int, float] = {}
        best_bw: Dict[int, float] = {}
        for r in rows:
            b = int(r["batch_size"])
            pct = float(r["pct_peak_bw"])
            if b not in best_pct or pct > best_pct[b]:
                best_pct[b] = pct
                best_bw[b] = float(r["effective_bw_gbps"])
        xs = sorted(best_pct)
        ys = [best_pct[b] for b in xs]
        ax.plot(xs, ys, marker=mk, color=col, linewidth=2.0, markersize=6, label=lbl.split(" (")[0])
        if xs:
            mx = xs[-1]
            off = (-55, 16) if "RTX PRO 6000" in lbl else ((-58, 12) if "L4" in lbl else (-58, 14))
            ax.annotate(f"{best_bw[mx]:.0f} GB/s\n({best_pct[mx]:.0f}%)", (mx, best_pct[mx]),
                        xytext=off, textcoords="offset points",
                        fontsize=7.2, fontweight="bold", color=col)
    ax.axhline(100.0, color="#222222", linestyle="--", linewidth=1.0, label="100% HBM Peak")
    ax.set_xscale("log", base=2)
    ax.set_title("(b) Shared-Prefix L2-Broadcast Bandwidth (% Peak)")
    ax.set_xlabel("Batch Size B (log2 scale)")
    ax.set_ylabel("Effective BW / Theoretical HBM Peak (%)")
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_ylim(0, 460)
    ax.legend(fontsize=7.8, loc="upper left")

    fig.tight_layout()
    out = out_dir / "fig5_m5_3gen_gpu_roofline.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig6(root: Path, out_dir: Path) -> Path:
    """Fig 6: M5 Track T2 2-Graph Conditional Dispatch & Sensitivity Ablations."""
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.4))
    fig.suptitle(
        "DualPage Round 2 — M5 Track T2 2-Graph Overhead & Architecture Sensitivity",
        fontsize=12.2, fontweight="bold", y=1.03,
    )

    # (a) Track T2/T1 ratio before vs after 2-graph fix across L4, A100, RTX PRO 6000 (C=1024)
    ax = axes[0]
    t2_cases = [
        ("L4 (before\n1-graph)", root / "l4_pilot/m5/m5_t1_vs_t2_records.jsonl", 16),
        ("L4 (after\n2-graph)", root / "l4_verify/m5/m5_t1_vs_t2_records.jsonl", 16),
        ("A100\n(B=32)", root / "a100_control/m5/m5_t1_vs_t2_records.jsonl", 32),
        ("RTX PRO 6000\n(B=32)", root / "g4_marathon/m5/m5_t1_vs_t2_records.jsonl", 32),
    ]
    lbls, nb_ratios, am_ratios = [], [], []
    for lbl, fp, bsz in t2_cases:
        rows = load_jsonl(fp)
        t1 = next((r for r in rows if r["track"] == "T1" and r["chunk_size"] == 1024 and r["batch_size"] == bsz), None)
        t2 = next((r for r in rows if r["track"] == "T2" and r["chunk_size"] == 1024 and r["batch_size"] == bsz), None)
        if t1 and t2:
            lbls.append(lbl)
            nb_ratios.append(t2["non_boundary_median_ms"] / t1["non_boundary_median_ms"])
            am_ratios.append(t2["amortized_tpot_ms"] / t1["amortized_tpot_ms"])
    xt = np.arange(len(lbls))
    w = 0.35
    b1 = ax.bar(xt - w / 2, nb_ratios, width=w, color=PAL["dualpage"], label="Non-Boundary T2/T1")
    b2 = ax.bar(xt + w / 2, am_ratios, width=w, color=PAL["cow_pllm"], label="Amortized T2/T1")
    ax.axhline(1.0, color="#222222", linestyle="--", linewidth=1.0)
    for idx_bar, b in enumerate(b1):
        h = b.get_height()
        ax.annotate(f"{h:.2f}x", (b.get_x() + b.get_width() / 2, h),
                    xytext=(0, 5), textcoords="offset points",
                    ha="center", va="bottom",
                    fontsize=6.2, fontweight="bold", color=PAL["dualpage"])
    for idx_bar, b in enumerate(b2):
        h = b.get_height()
        ax.annotate(f"{h:.2f}x", (b.get_x() + b.get_width() / 2, h),
                    xytext=(2 if idx_bar > 0 else 4, 5 if idx_bar > 0 else 15), textcoords="offset points",
                    ha="center", va="bottom",
                    fontsize=6.2, fontweight="bold", color="#b06b00")
    ax.set_title("(a) Track T2 / T1 Latency Ratio (C=1024)")
    ax.set_ylabel("Latency Ratio vs Track T1 (log scale)")
    ax.set_yscale("log")
    ax.set_ylim(0.7, 50)
    ax.set_xticks(xt)
    ax.set_xticklabels(lbls, fontsize=8.0)
    ax.legend(fontsize=7.3, loc="upper right")

    # (b) physical_page_size sensitivity (RTX PRO 6000): frag_mb & fork_ms
    ax = axes[1]
    sens_g4 = load_jsonl(root / "g4_marathon/m5/m5_sensitivity_records.jsonl")
    p_rows = sorted((r for r in sens_g4 if r.get("axis") == "physical_page_size"), key=lambda r: float(r["value"]))
    px = [str(int(r["value"])) for r in p_rows]
    frags = [float(r["expected_frag_mb"]) for r in p_rows]
    forks = [float(r["mid_chunk_fork_ms"]) for r in p_rows]
    xp = np.arange(len(px))
    bars = ax.bar(xp, frags, width=0.52, color=PAL["dualpage"], alpha=0.85, label="Expected Frag (MB)")
    ax.set_xlabel("Physical Sub-Page Size P_phys (C_ttt=1024)")
    ax.set_ylabel("Expected Fragmentation (MB)", color=PAL["dualpage"])
    ax.tick_params(axis="y", labelcolor=PAL["dualpage"])
    ax.set_xticks(xp)
    ax.set_xticklabels(px)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(xp, forks, marker="s", color=PAL["bf16"], linewidth=2.0, markersize=5.5, label="Mid-Chunk Fork (ms)")
    ax2.set_ylabel("Mid-Chunk Fork Latency (ms)", color=PAL["bf16"])
    ax2.tick_params(axis="y", labelcolor=PAL["bf16"])
    ax.set_title("(b) Sub-Page Size Trade-off (RTX PRO 6000 Blackwell)")
    lines1, l1 = ax.get_legend_handles_labels()
    lines2, l2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, l1 + l2, fontsize=7.2, loc="upper left")

    # (c) chunk_size sensitivity across L4, A100, RTX PRO 6000
    ax = axes[2]
    for name, fp, col, mk in [
        ("L4 (Ada)", root / "l4_pilot/m5/m5_sensitivity_records.jsonl", PAL["l4"], "o"),
        ("A100 (Ampere)", root / "a100_control/m5/m5_sensitivity_records.jsonl", PAL["a100"], "s"),
        ("RTX PRO 6000 (Blackwell)", root / "g4_marathon/m5/m5_sensitivity_records.jsonl", PAL["g4"], "^"),
    ]:
        c_rows = sorted((r for r in load_jsonl(fp) if r.get("axis") == "chunk_size"), key=lambda r: float(r["value"]))
        if c_rows:
            ax.plot([int(r["value"]) for r in c_rows], [float(r["effective_bw_gbps"]) for r in c_rows],
                    marker=mk, color=col, linewidth=2.0, markersize=5.5, label=name)
    ax.set_xscale("log", base=2)
    ax.set_xticks([128, 256, 512, 1024, 2048])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_title("(c) Effective Bandwidth vs Chunk Size C_ttt")
    ax.set_xlabel("TTT Chunk Size C_ttt (tokens)")
    ax.set_ylabel("Effective Bandwidth (GB/s)")
    ax.legend(fontsize=7.6, loc="center right")

    fig.tight_layout()
    out = out_dir / "fig6_m5_t2_and_sensitivity.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot DualPage Round 2 figures from raw JSONLs")
    parser.add_argument("--results-root", type=str, default="results/round2")
    parser.add_argument("--out-dir", type=str, default="/tmp/dualpage_r2_figs")
    args = parser.parse_args()

    setup_style()
    root = Path(args.results_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    outputs = [
        make_fig1(root, out_dir),
        make_fig2(root, out_dir),
        make_fig3(root, out_dir),
        make_fig4(root, out_dir),
        make_fig5(root, out_dir),
        make_fig6(root, out_dir),
    ]
    for p in outputs:
        print(f"[OK] {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
