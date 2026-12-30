#!/usr/bin/env python3
"""Standalone, resumable, batch-safe Round 6 GPU symmetry backfill runner.

Executes all 5 Route-1 GPU symmetry patches across two Colab sessions
(`NVIDIA A100-SXM4-40GB` [`--gpu-tag a100`] and
`NVIDIA RTX PRO 6000 Blackwell Server Edition` [`--gpu-tag g4`]) by strictly
reusing verified DualPage modules (`r6_remediation_eval.py`,
`r3_pllm_head2head.py`, `b1_checkpoint.py`, `serving_engine.py`,
`qwen3_engine.py`) with zero duplication of core engine logic and zero edits
to `src/dualpage/`.

Stages
------
NVIDIA A100-SXM4-40GB (`--gpu-tag a100`):
  1. `a100_sharegpt_b2`       : Post-`026e4b0` `ShareGPT-Boundary` sweep
                                (`dp_pool_chunks=26`, 5 QPS x 4 baselines,
                                `seed=42`, 20 cells, 40-field R6 L1 schema).
  2. `a100_b3_postfix`        : Post-`026e4b0` A100 B-3 `dp_ca_skirental` +
                                `dp_ca_oracle` (and optional 5-point
                                `a3b_alpha_sweep`) on `w5_mixed_2guard_t1`
                                (`pool=30ch`) to replace pre-fix `vram_epoch`
                                overhead (`113.05 us/step` -> `<15 us/step`).
  3. `a100_tree_multiseed`    : Strict SEED-OUTERMOST (`seed in (123, 777)` ->
                                `qps in (0.5, 0.75)` -> all 4 baselines)
                                `Tree-Agent-Divergent` completion, skipping
                                `(workload, baseline, qps, seed)` already
                                collected in archived A100 B-2 JSONL.
  4. `a100_fixed_k2_t2_stress`: Compact R6 Bucketed-CG Track **T2** stress test
                                (`T*_bw,mem(T2) = 4,053.33` tok; FP32 delta
                                anchor = `570 MiB` -> `+282 MiB/req` net at
                                `2C=2048`) comparing `dp_ca_skirental` vs
                                `fixed_k2` (and `dp_ca_wo_b1` Guard-B1
                                ablation) under tight A100-40GB VRAM headroom.

NVIDIA RTX PRO 6000 Blackwell Server Edition (`--gpu-tag g4`):
  5. `g4_b1_disjoint_8k`      : Exact 5-cell `disjoint 8K B=32` checkpoint-
                                verified replay across all 5 `b1.BACKENDS`
                                via `r3_pllm_head2head.py --strict-b1`
                                (pinned revision `db3abb63...`, 12-tensor BF16
                                SHA-256 verification, 3-trial trace & median).
  6. `g4_b2_multiseed`        : Strict SEED-OUTERMOST (`seed in (123, 777)` ->
                                `(workload, qps)` in `[ShareGPT q=6.0,
                                Tree-Agent q=0.75, 1.25, 2.0]` -> all 4
                                baselines) paired 3-seed completion (32 cells).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch

EXP_DIR = Path(__file__).resolve().parent
DUALPAGE_ROOT = EXP_DIR.parent
SRC_DIR = DUALPAGE_ROOT / "src"
for _p in (str(EXP_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import b1_checkpoint as b1  # noqa: E402
from common import (  # noqa: E402
    append_jsonl,
    append_jsonl_gz,
    clear_cuda_memory,
    ensure_dir,
    get_git_commit as _get_git_commit,
    get_peak_vram_mb,
    write_json,
)


def get_git_commit() -> str:
    import os
    sha = _get_git_commit()
    return os.environ.get("DUALPAGE_CODE_GIT_SHA", "unknown") if sha == "unknown" else sha
from dualpage import (  # noqa: E402
    DualPageConfig,
    Qwen3DualPageEngine,
    RequestSpec,
)
from dualpage.config import get_ncu_calibrated_hw_params  # noqa: E402
from r2_utils import (  # noqa: E402
    WallBudget,
    clone_config,
    dtype_from_str,
    extract_actual_path,
    is_oom_error,
    load_shared_qwen3,
    parse_str_list,
    release_model_obj,
)
from r4_slo_goodput_and_telemetry import MEASUREMENT_MODE_CLEAN_TIMING  # noqa: E402
from r6_remediation_eval import (  # noqa: E402
    B2_BASELINES,
    B2_BASELINE_SPECS,
    B2_WORKLOAD_CONFIGS,
    COLAB_CU_RATES_PER_HOUR,
    GPU_DISPLAY_NAMES,
    R6_L1_REQUIRED_FIELDS,
    SCHEMA_VERSION_R6,
    W5_A3B_ALPHA_GRID,
    W5_GPU_PARAMS,
    W5_POLICY_SPECS,
    DualPageCircuitBreaker,
    _build_r6_engine,
    _capture_r6_graphs,
    _detect_gpu_tag_no_cuda,
    _extract_engine_cg_cow_pllm_metrics,
    _extract_l2_per_request_rows,
    _is_pool_exhausted_error,
    _release_cuda_and_gc,
    _run_driver_pass,
    build_b2_workload_specs,
    build_r6_l1_record,
    build_w5_mixed_2guard_t1_specs,
    print_batch_summary,
    utc_now_iso,
    validate_r6_l1_record,
)

# ---------------------------------------------------------------------------
# Stage Registry, Operating Points & Colab Billing / Timing Calibration
# ---------------------------------------------------------------------------

A100_STAGES: Tuple[str, ...] = (
    "a100_sharegpt_b2",
    "a100_b3_postfix",
    "a100_tree_multiseed",
    "a100_fixed_k2_t2_stress",
)
G4_STAGES: Tuple[str, ...] = (
    "g4_b1_disjoint_8k",
    "g4_b2_multiseed",
)
ALL_STAGES: Tuple[str, ...] = A100_STAGES + G4_STAGES

STAGE_TO_GPU_TAG: Dict[str, str] = {
    **{s: "a100" for s in A100_STAGES},
    **{s: "g4" for s in G4_STAGES},
}

# Nominal Colab rates cited in planning plus exact measured Round 6 billing rates
NOMINAL_COLAB_CU_RATES_PER_HOUR: Dict[str, float] = {
    "a100": 9.50,
    "g4": 12.50,
}

# Multi-seed completion grids (strictly paired with archived seed=42)
MULTISEED_NEW_SEEDS: Tuple[int, ...] = (123, 777)
A100_TREE_MULTISEED_QPS: Tuple[float, ...] = (0.5, 0.75)
G4_B2_MULTISEED_OPERATING_POINTS: Tuple[Tuple[str, float], ...] = (
    ("ShareGPT-Boundary", 6.0),
    ("Tree-Agent-Divergent", 0.75),
    ("Tree-Agent-Divergent", 1.25),
    ("Tree-Agent-Divergent", 2.0),
)

# Exact 5 canonical checkpoint-verified B-1 local backends (`b1_checkpoint.BACKENDS`)
B1_DISJOINT_8K_BACKENDS: Tuple[str, ...] = tuple(b1.BACKENDS)
B1_DISJOINT_PROMPT_LEN: int = 8192
B1_DISJOINT_BATCH_SIZE: int = 32
B1_DISJOINT_PROMPT_MODE: str = "disjoint"

# Track T2 stress test configuration on NVIDIA A100-SXM4-40GB (39.49 GiB total HBM):
#   - 12 prefixes x 2048 prefix KV = 3.48 GiB + 12 T2 FP32 prefix anchors = 6.68 GiB
#   - 21 suffix KV slots x 2336    = 6.74 GiB + 54ch DualPage pool        = 7.59 GiB
#   - Model + runtime + CG buffers ~ 8.45 GiB
#   -> DualPage live VRAM ~ 32.94 GiB (83.4% >= 80% Guard B1 threshold; peak ~ 33.8 GiB, safe!)
#   -> Fixed-K2 materializes 20 concurrent 2C private T2 anchors (+11.13 GiB) -> ~44.07 GiB (OOM!)
T2_STRESS_A100_PARAMS: Dict[str, Any] = {
    "workload": "w5_t2_fixed_k2_stress",
    "track": "T2",
    "gpu_tag": "a100",
    "gpu_name": GPU_DISPLAY_NAMES["a100"],
    "chunk_size": 1024,
    "physical_page_size": 128,
    "prefix_len": 2048,
    "n_prefixes": 12,
    "max_conc": 20,
    "max_suffix_len": 2336,
    "pool_chunks": 54,
    "suffix_chunks": 2,
    "suffix_tail": 16,
    "short_gen": 24,
    "long_gen": 112,
    "wave2_step": 116,
    "cg_buckets": (1, 2, 4, 8, 16, 20),
}

DEFAULT_EXISTING_B2_PATHS: Dict[str, Path] = {
    "a100": DUALPAGE_ROOT / "results" / "round6_remediation" / "a100" / "b2_slo_sweep" / "b2_slo_l1_records_a100.jsonl",
    "g4": DUALPAGE_ROOT / "results" / "round6_remediation" / "g4" / "b2_slo_sweep" / "b2_slo_l1_records_g4.jsonl",
}

# Recommended `--max-cells-per-call` values keeping every Colab call safely < 540s
RECOMMENDED_MAX_CELLS_PER_CALL: Dict[str, int] = {
    "a100_sharegpt_b2": 8,
    "a100_b3_postfix": 3,
    "a100_tree_multiseed": 3,
    "a100_fixed_k2_t2_stress": 3,
    "g4_b1_disjoint_8k": 2,
    "g4_b2_multiseed": 4,
}


# ---------------------------------------------------------------------------
# Pure Workload & Job Plan Builders (Zero CUDA Init)
# ---------------------------------------------------------------------------


def build_t2_fixed_k2_stress_specs(
    *,
    seed: int = 42,
    synthetic: bool = False,
) -> Tuple[List[RequestSpec], Dict[Tuple[Any, ...], List[int]], Dict[str, Any]]:
    """Build deterministic 2-wave Track T2 stress specs comparing DualPage vs Fixed-K2.

    Every request carries a `2C` private suffix (`2,064` tokens in full mode),
    strictly below `T*_bw,mem(T2) = 4,053.33` tokens so promoting at `2C` adds
    `+282 MiB/req` net (`+570 MiB` FP32 delta anchor vs `288 MiB` Dual chunks).
    Every shared prefix has `fanout >= 3` across Wave 1 + Wave 2 so all prefixes
    auto-promote cleanly, while Wave 1 and Wave 2 create `B_a = 1` long survivors
    (`gen=112`) that cross Ski-Rental regret and exercise Guard B1 under `>= 80%`
    live A100 VRAM.
    """
    rng = random.Random(int(seed) * 3137 + 919)
    if synthetic:
        c = 16
        p_phys = 4
        prefix_len = 32
        n_prefixes = 4
        max_conc = 6
        pool_chunks = 18
        max_suffix_len = 64
        suf_chunks = 2
        suf_tail = 4
        short_gen = 4
        long_gen = 12
        wave2_step = 14
        cg_buckets = (1, 2, 4, 6)
        prefix_names = tuple(f"p_{i}" for i in range(n_prefixes))
        # Wave 1 (t=0): p_0, p_1 have (short, long); p_2, p_3 have (long) -> 6 concurrent
        # Wave 2 (t=14): p_0, p_1 have (long); p_2, p_3 have (short, long) -> 6 concurrent
        wave_entries: List[Tuple[str, str, int, int, int]] = [
            *[("T2_S", f"p_{i}", suf_chunks, short_gen, 0) for i in range(2)],
            *[("T2_L", f"p_{i}", suf_chunks, long_gen, 0) for i in range(2)],
            *[("T2_L1", f"p_{i}", suf_chunks, long_gen, 0) for i in range(2, 4)],
            *[("T2_L1", f"p_{i}", suf_chunks, long_gen, wave2_step) for i in range(2)],
            *[("T2_S", f"p_{i}", suf_chunks, short_gen, wave2_step) for i in range(2, 4)],
            *[("T2_L", f"p_{i}", suf_chunks, long_gen, wave2_step) for i in range(2, 4)],
        ]
        assert len(wave_entries) == 12
    else:
        p = T2_STRESS_A100_PARAMS
        c = int(p["chunk_size"])
        p_phys = int(p["physical_page_size"])
        prefix_len = int(p["prefix_len"])
        n_prefixes = int(p["n_prefixes"])
        max_conc = int(p["max_conc"])
        pool_chunks = int(p["pool_chunks"])
        max_suffix_len = int(p["max_suffix_len"])
        suf_chunks = int(p["suffix_chunks"])
        suf_tail = int(p["suffix_tail"])
        short_gen = int(p["short_gen"])
        long_gen = int(p["long_gen"])
        wave2_step = int(p["wave2_step"])
        cg_buckets = tuple(p["cg_buckets"])
        prefix_names = tuple(f"p_{i}" for i in range(n_prefixes))
        # Wave 1 (t=0): p_0..p_7 get (1 short + 1 long) [16]; p_8..p_11 get (1 long) [4] -> 20 concurrent
        # Wave 2 (t=116): p_0..p_7 get (1 long) [8]; p_8..p_11 get (2 short + 1 long) [12] -> 20 concurrent
        wave_entries = [
            *[("T2_S", f"p_{i}", suf_chunks, short_gen, 0) for i in range(8)],
            *[("T2_L", f"p_{i}", suf_chunks, long_gen, 0) for i in range(8)],
            *[("T2_L1", f"p_{i}", suf_chunks, long_gen, 0) for i in range(8, 12)],
            *[("T2_L1", f"p_{i}", suf_chunks, long_gen, wave2_step) for i in range(8)],
            *[("T2_S", f"p_{i}", suf_chunks, short_gen, wave2_step) for i in range(8, 12) for _ in range(2)],
            *[("T2_L", f"p_{i}", suf_chunks, long_gen, wave2_step) for i in range(8, 12)],
        ]
        assert len(wave_entries) == 40

    common_prefixes: Dict[Tuple[Any, ...], List[int]] = {}
    for p_idx, pname in enumerate(prefix_names):
        pkey = ("w5_t2_stress", "a100", pname)
        common_prefixes[pkey] = [50 + (p_idx * 9 + j) % 250 for j in range(prefix_len)]

    specs: List[RequestSpec] = []
    class_counts: Dict[str, int] = {}
    prefix_fanout: Dict[str, int] = {}
    max_suf_obs = 0
    max_gen_obs = 0
    for rid, (rcls, pname, k_ch, gen_toks, arr_step) in enumerate(wave_entries):
        pkey = ("w5_t2_stress", "a100", pname)
        p_ids = common_prefixes[pkey]
        suf_len = k_ch * c + suf_tail
        priv_suffix = [200 + ((rid + 1) * 17 + j * 3 + rng.randint(0, 7)) % 250 for j in range(suf_len)]
        max_suf_obs = max(max_suf_obs, suf_len)
        max_gen_obs = max(max_gen_obs, gen_toks)
        class_counts[rcls] = class_counts.get(rcls, 0) + 1
        prefix_fanout[pname] = prefix_fanout.get(pname, 0) + 1
        specs.append(
            RequestSpec(
                req_id=rid,
                prefix_key=pkey,
                prompt_ids=p_ids + priv_suffix,
                max_new_tokens=int(gen_toks),
                arrival_step=int(arr_step),
                expected_remaining_steps=None,
            )
        )

    subpages_per_chunk = max(1, c // p_phys)
    meta = {
        "workload": "w5_t2_fixed_k2_stress",
        "track": "T2",
        "gpu_tag": "a100",
        "gpu_name": GPU_DISPLAY_NAMES["a100"],
        "synthetic": bool(synthetic),
        "seed": int(seed),
        "num_requests": len(specs),
        "max_conc": int(max_conc),
        "prefix_len": int(prefix_len),
        "n_prefixes": len(common_prefixes),
        "chunk_size": int(c),
        "physical_page_size": int(p_phys),
        "subpages_per_chunk": int(subpages_per_chunk),
        "pool_chunks": int(pool_chunks),
        "pool_subpages": int(pool_chunks * subpages_per_chunk),
        "max_suffix_len": int(max_suffix_len),
        "resolved_max_suffix_cap": int(max_suffix_len),
        "resolved_max_gen_cap": int(max_gen_obs),
        "max_suffix_prompt_observed": int(max_suf_obs),
        "class_counts": class_counts,
        "prefix_fanout": prefix_fanout,
        "cg_buckets": cg_buckets,
    }
    return specs, common_prefixes, meta


def build_stage_jobs(
    stage: str,
    *,
    include_a3b: bool = True,
    include_wo_b1: bool = True,
    seed: int = 42,
    synthetic: bool = False,
) -> List[Dict[str, Any]]:
    """Return the exact ordered job list for one backfill stage.

    All B-2 sweeps strictly enforce **seed-outermost -> (workload, qps) -> baseline**
    ordering so any interrupted batch leaves every completed `(seed, workload, qps)`
    slice 100% paired across all 4 baselines.
    """
    if stage not in STAGE_TO_GPU_TAG:
        raise ValueError(f"Unknown stage {stage!r}; valid={ALL_STAGES}")

    jobs: List[Dict[str, Any]] = []

    if stage == "a100_sharegpt_b2":
        wcfg = B2_WORKLOAD_CONFIGS["ShareGPT-Boundary"]["a100"]
        assert int(wcfg["dp_pool_chunks"]) == 26
        for sd in (int(seed),):
            for qps in wcfg["qps_list"]:
                for bl in B2_BASELINES:
                    bspec = B2_BASELINE_SPECS[bl]
                    pool_ch = int(wcfg[bspec["pool_key"]])
                    jobs.append(
                        {
                            "stage": stage,
                            "kind": "b2",
                            "gpu_tag": "a100",
                            "record_key": f"b2_a100_ShareGPT-Boundary_{bl}_q{float(qps)}_s{sd}_p{pool_ch}ch",
                            "workload": "ShareGPT-Boundary",
                            "baseline": bl,
                            "qps": float(qps),
                            "seed": int(sd),
                            "pool_chunks": pool_ch,
                            "pool_regime": "safe_pool" if bl == "dualpage_autopromo" else "standard_pool",
                            "expected_oom_allowed": False,
                            "expect_pool_exhaust": False,
                            "dedup_existing_b2": False,  # Never skip legacy pre-026e4b0 p16ch rows!
                        }
                    )
        return jobs

    if stage == "a100_b3_postfix":
        fixed_ch = int(W5_GPU_PARAMS["a100"]["fixed_pool_chunks"])  # 30
        for pol_name in ("dp_ca_skirental", "dp_ca_oracle"):
            jobs.append(
                {
                    "stage": stage,
                    "kind": "b3",
                    "gpu_tag": "a100",
                    "record_key": f"b3_controller_a100_w5_{pol_name}_fixed{fixed_ch}ch",
                    "sub_exp": "a2_v2_fixed_pool",
                    "workload": "w5_mixed_2guard_t1",
                    "policy_name": pol_name,
                    "pool_chunks": fixed_ch,
                    "alpha_sr": 1.0,
                    "seed": int(seed),
                    "track": "T1",
                    "expect_pool_exhaust": False,
                    "expected_oom_allowed": False,
                }
            )
        if include_a3b:
            for alpha in W5_A3B_ALPHA_GRID:
                jobs.append(
                    {
                        "stage": stage,
                        "kind": "b3",
                        "gpu_tag": "a100",
                        "record_key": f"b3_controller_a100_a3b_alpha{float(alpha):.2f}_pool{fixed_ch}ch",
                        "sub_exp": "a3b_alpha_sweep",
                        "workload": "w5_mixed_2guard_t1",
                        "policy_name": "dp_ca_skirental",
                        "pool_chunks": fixed_ch,
                        "alpha_sr": float(alpha),
                        "seed": int(seed),
                        "track": "T1",
                        "expect_pool_exhaust": False,
                        "expected_oom_allowed": False,
                    }
                )
        return jobs

    if stage == "a100_tree_multiseed":
        wcfg = B2_WORKLOAD_CONFIGS["Tree-Agent-Divergent"]["a100"]
        # STRICT SEED-OUTERMOST: for seed in (123, 777): for qps in (0.5, 0.75): for baseline in B2_BASELINES
        for sd in MULTISEED_NEW_SEEDS:
            for qps in A100_TREE_MULTISEED_QPS:
                for bl in B2_BASELINES:
                    bspec = B2_BASELINE_SPECS[bl]
                    pool_ch = int(wcfg[bspec["pool_key"]])  # 34 (or 38 for autopromo)
                    jobs.append(
                        {
                            "stage": stage,
                            "kind": "b2",
                            "gpu_tag": "a100",
                            "record_key": f"b2_a100_Tree-Agent-Divergent_{bl}_q{float(qps)}_s{sd}_p{pool_ch}ch",
                            "workload": "Tree-Agent-Divergent",
                            "baseline": bl,
                            "qps": float(qps),
                            "seed": int(sd),
                            "pool_chunks": pool_ch,
                            "pool_regime": "safe_pool" if bl == "dualpage_autopromo" else "standard_pool",
                            "expected_oom_allowed": False,
                            "expect_pool_exhaust": False,
                            "dedup_existing_b2": True,
                        }
                    )
        return jobs

    if stage == "a100_fixed_k2_t2_stress":
        pool_ch = int(T2_STRESS_A100_PARAMS["pool_chunks"])
        policies: List[str] = ["dp_ca_skirental", "fixed_k2"]
        if include_wo_b1:
            policies.append("dp_ca_wo_b1")
        for pol_name in policies:
            jobs.append(
                {
                    "stage": stage,
                    "kind": "b3_t2",
                    "gpu_tag": "a100",
                    "record_key": f"b3_t2_stress_a100_{pol_name}_pool{pool_ch}ch_s{int(seed)}",
                    "sub_exp": "t2_fixed_k2_stress",
                    "workload": "w5_t2_fixed_k2_stress",
                    "policy_name": pol_name,
                    "pool_chunks": pool_ch,
                    "alpha_sr": 1.0,
                    "seed": int(seed),
                    "track": "T2",
                    "expect_pool_exhaust": False,
                    # Fixed-K2 (+11.13 GiB) and w/o-Guard-B1 are expected to trigger OOM on A100-40GB
                    "expected_oom_allowed": pol_name in ("fixed_k2", "dp_ca_wo_b1"),
                }
            )
        return jobs

    if stage == "g4_b1_disjoint_8k":
        plen = 32 if synthetic else B1_DISJOINT_PROMPT_LEN
        bsz = 2 if synthetic else B1_DISJOINT_BATCH_SIZE
        preset = "cpu_smoke" if synthetic else "blackwell_b1"
        iters = 2 if synthetic else 3
        for backend in B1_DISJOINT_8K_BACKENDS:
            jobs.append(
                {
                    "stage": stage,
                    "kind": "b1",
                    "gpu_tag": "g4",
                    "record_key": f"b1_g4_{backend}_{B1_DISJOINT_PROMPT_MODE}_{plen}_b{bsz}",
                    "backend": backend,
                    "prompt_mode": B1_DISJOINT_PROMPT_MODE,
                    "prompt_len": plen,
                    "batch_size": bsz,
                    "enforce_eager": True,
                    "seed": int(seed),
                    "warmup": 1,
                    "iters": iters,
                    "preset": preset,
                }
            )
        return jobs

    if stage == "g4_b2_multiseed":
        # STRICT SEED-OUTERMOST: for seed in (123, 777): for (wl, qps) in G4_B2_MULTISEED_OPERATING_POINTS: for bl in B2_BASELINES
        for sd in MULTISEED_NEW_SEEDS:
            for wl, qps in G4_B2_MULTISEED_OPERATING_POINTS:
                wcfg = B2_WORKLOAD_CONFIGS[wl]["g4"]
                for bl in B2_BASELINES:
                    bspec = B2_BASELINE_SPECS[bl]
                    pool_ch = int(wcfg[bspec["pool_key"]])
                    jobs.append(
                        {
                            "stage": stage,
                            "kind": "b2",
                            "gpu_tag": "g4",
                            "record_key": f"b2_g4_{wl}_{bl}_q{float(qps)}_s{sd}_p{pool_ch}ch",
                            "workload": wl,
                            "baseline": bl,
                            "qps": float(qps),
                            "seed": int(sd),
                            "pool_chunks": pool_ch,
                            "pool_regime": "safe_pool" if bl == "dualpage_autopromo" else "standard_pool",
                            "expected_oom_allowed": False,
                            "expect_pool_exhaust": False,
                            "dedup_existing_b2": True,
                        }
                    )
        return jobs

    raise ValueError(f"Unhandled stage {stage!r}")


def verify_seed_outermost_order(jobs: Sequence[Dict[str, Any]]) -> None:
    """Assert strict seed-outermost -> (workload, qps) -> baseline ordering for B-2 jobs.

    Raises `ValueError` if any seed reappears after a different seed, or if any
    `(seed, workload, qps)` group is split across non-contiguous positions.
    """
    b2_jobs = [j for j in jobs if j.get("kind") == "b2"]
    if not b2_jobs:
        return

    seen_seeds: Set[int] = set()
    cur_seed: Optional[int] = None
    seen_groups: Set[Tuple[int, str, float]] = set()
    cur_group: Optional[Tuple[int, str, float]] = None

    for idx, job in enumerate(b2_jobs):
        sd = int(job["seed"])
        grp = (sd, str(job["workload"]), round(float(job["qps"]), 6))
        if cur_seed != sd:
            if sd in seen_seeds:
                raise ValueError(
                    f"Seed-outermost violation at job[{idx}]: seed={sd} reappeared after another seed"
                )
            seen_seeds.add(sd)
            cur_seed = sd
        if cur_group != grp:
            if grp in seen_groups:
                raise ValueError(
                    f"Paired-group contiguity violation at job[{idx}]: group={grp} reappeared non-contiguously"
                )
            seen_groups.add(grp)
            cur_group = grp


# ---------------------------------------------------------------------------
# Empirically Calibrated Timing & CU Estimator
# ---------------------------------------------------------------------------


def estimate_cell_seconds(job: Dict[str, Any]) -> float:
    """Estimate single-cell wall-clock seconds from archived Round 6 A100/G4 logs.

    Includes per-cell CUDA Graph capture / warmup overhead so session estimates
    and Colab batch budgets remain conservative.
    """
    kind = job["kind"]
    gpu_tag = job["gpu_tag"]
    if kind == "b2":
        wl = job["workload"]
        qps = float(job["qps"])
        if gpu_tag == "a100":
            if wl == "ShareGPT-Boundary":
                # Post-fix ShareGPT-Boundary (100 Poisson reqs + ~5s CG capture)
                by_qps = {2.0: 60.0, 4.0: 40.0, 6.0: 31.0, 8.0: 27.0, 10.0: 25.0}
                return by_qps.get(qps, 35.0)
            if wl == "Tree-Agent-Divergent":
                # Archived A100 Tree-Agent: q=0.5 avg 125s + 8s CG; q=0.75 avg 110s + 8s CG
                by_qps = {0.5: 133.0, 0.75: 118.0, 1.0: 106.0, 2.0: 82.0, 4.0: 82.0}
                return by_qps.get(qps, 115.0)
        elif gpu_tag == "g4":
            if wl == "ShareGPT-Boundary":
                # Archived G4 ShareGPT q=6.0: 19.3s + 2.5s CG
                by_qps = {2.0: 45.5, 4.0: 30.5, 6.0: 22.0, 10.0: 16.5, 14.0: 16.5}
                return by_qps.get(qps, 25.0)
            if wl == "Tree-Agent-Divergent":
                # Archived G4 Tree-Agent: q=0.75 97s, q=1.25 79s, q=2.0 60s + ~3s CG
                by_qps = {0.75: 100.0, 1.25: 82.0, 2.0: 63.0, 3.5: 61.0, 6.0: 61.0}
                return by_qps.get(qps, 80.0)
        return 90.0

    if kind == "b3":
        # Archived A100 w5_mixed_2guard_t1: 107.1..108.5s + ~4s CG
        return 112.0

    if kind == "b3_t2":
        # Track T2 N=40 2-wave stress (~55s collected, ~20s if early OOM)
        return 25.0 if job.get("expected_oom_allowed") else 60.0

    if kind == "b1":
        # Archived G4 b1_replay disjoint 8K B=32 (cow_rw_ttt_bf16=76.2s incl load; DualPage ~90s)
        return 90.0

    return 60.0


# ---------------------------------------------------------------------------
# Deduplication & Output Paths
# ---------------------------------------------------------------------------


def stage_output_paths(out_dir: Path, stage: str) -> Dict[str, Path]:
    """Return canonical output file paths for a backfill stage."""
    gpu_tag = STAGE_TO_GPU_TAG[stage]
    stage_dir = out_dir / stage
    if stage in ("a100_sharegpt_b2", "a100_tree_multiseed", "g4_b2_multiseed"):
        return {
            "dir": stage_dir,
            "l1": stage_dir / f"b2_slo_l1_records_{gpu_tag}.jsonl",
            "l2": stage_dir / f"b2_slo_l2_requests_{gpu_tag}.jsonl.gz",
            "summary": stage_dir / f"{stage}_summary.json",
        }
    if stage == "a100_b3_postfix":
        return {
            "dir": stage_dir,
            "l1": stage_dir / "b3_controller_l1_records.jsonl",
            "l2": stage_dir / "b3_controller_l2_requests.jsonl.gz",
            "summary": stage_dir / f"{stage}_summary.json",
        }
    if stage == "a100_fixed_k2_t2_stress":
        return {
            "dir": stage_dir,
            "l1": stage_dir / "t2_fixed_k2_stress_l1_records.jsonl",
            "l2": stage_dir / "t2_fixed_k2_stress_l2_requests.jsonl.gz",
            "summary": stage_dir / f"{stage}_summary.json",
        }
    if stage == "g4_b1_disjoint_8k":
        # CRITICAL: Keep `stage_dir` exclusively owned by `r3_pllm_head2head.py --strict-b1`
        # (`b1_checkpoint.locked_output` rejects foreign files in an unmarked directory).
        return {
            "dir": stage_dir,
            "l1": stage_dir / b1.RECORDS,
            "ledger": out_dir / f"{stage}_ledger.jsonl",
            "summary": out_dir / f"{stage}_backfill_summary.json",
        }
    raise ValueError(f"Unknown stage {stage!r}")


def load_existing_b2_collected_keys(path: Optional[Path]) -> Set[Tuple[str, str, float, int]]:
    """Load `(workload, baseline, round(qps, 6), seed)` for `status == 'collected'` B-2 rows."""
    found: Set[Tuple[str, str, float, int]] = set()
    if path is None or not path.is_file():
        return found
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if str(rec.get("status", "")).lower() != "collected":
            continue
        wl = rec.get("workload")
        bl = rec.get("baseline")
        qps = rec.get("qps")
        sd = rec.get("seed")
        if wl is None or bl is None or qps is None or sd is None:
            continue
        found.add((str(wl), str(bl), round(float(qps), 6), int(sd)))
    return found


def load_stage_completed_keys(paths: Dict[str, Path], stage: str) -> Set[Any]:
    """Load completed keys from a backfill stage's own output JSONL."""
    rec_path = paths["l1"]
    if not rec_path.is_file():
        return set()
    done: Set[Any] = set()
    for line in rec_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        st = str(rec.get("status", "")).lower()
        if st == "skipped_budget":
            continue
        if stage == "g4_b1_disjoint_8k":
            if st == "ok":
                done.add(
                    (
                        str(rec.get("backend")),
                        str(rec.get("prompt_mode")),
                        int(rec.get("prompt_len", 0)),
                        int(rec.get("batch_size", 0)),
                    )
                )
        else:
            rk = rec.get("record_key")
            if rk:
                done.add(str(rk))
    return done


def filter_pending_jobs(
    jobs: Sequence[Dict[str, Any]],
    *,
    stage: str,
    out_dir: Path,
    resume: bool = True,
    existing_b2_path: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Filter already-completed cells while strictly preserving original job order."""
    paths = stage_output_paths(out_dir, stage)
    stage_done = load_stage_completed_keys(paths, stage) if resume else set()

    use_archived_b2 = any(bool(j.get("dedup_existing_b2")) for j in jobs)
    archived_b2_done = load_existing_b2_collected_keys(existing_b2_path) if use_archived_b2 else set()

    pending: List[Dict[str, Any]] = []
    skipped_existing = 0
    skipped_resume = 0

    for job in jobs:
        if stage == "g4_b1_disjoint_8k":
            key = (
                str(job["backend"]),
                str(job["prompt_mode"]),
                int(job["prompt_len"]),
                int(job["batch_size"]),
            )
            if key in stage_done:
                skipped_resume += 1
                continue
        else:
            rk = str(job["record_key"])
            if rk in stage_done:
                skipped_resume += 1
                continue
            if job.get("dedup_existing_b2"):
                sem_key = (
                    str(job["workload"]),
                    str(job["baseline"]),
                    round(float(job["qps"]), 6),
                    int(job["seed"]),
                )
                if sem_key in archived_b2_done:
                    skipped_existing += 1
                    continue
        pending.append(job)

    counts = {
        "total_grid_cells": len(jobs),
        "skipped_existing_cells": skipped_existing,
        "skipped_resume_cells": skipped_resume,
        "remaining_cells": len(pending),
    }
    return pending, counts


# ---------------------------------------------------------------------------
# B-1 Subprocess Command Builder (Strict Checkpoint Pinning)
# ---------------------------------------------------------------------------


def build_b1_disjoint_8k_command(
    *,
    backends: Sequence[str],
    b1_out_dir: Path,
    model: str = b1.MODEL_ID,
    revision: str = b1.REVISION,
    max_batch_seconds: float = 480.0,
    resume: bool = True,
    synthetic: bool = False,
) -> List[str]:
    """Construct the exact `r3_pllm_head2head.py` command for `g4_b1_disjoint_8k`.

    Real GPU mode invokes `--strict-b1 --revision db3abb63... --preset blackwell_b1
    --gpu-tag g4 --skip-upstream --local-enforce-eager --prompt-modes disjoint
    --prompt-lens 8192 --batches 32` so 12-tensor BF16 SHA-256 verification,
    3-trial compressed traces, and `judge_b1.py` manifest/invocation ledgers are
    produced with zero custom duplication.
    """
    if not backends:
        raise ValueError("backends must be non-empty")
    unknown = [b for b in backends if b not in B1_DISJOINT_8K_BACKENDS]
    if unknown:
        raise ValueError(f"Unsupported B-1 backend(s): {unknown}; expected subset of {B1_DISJOINT_8K_BACKENDS}")

    cmd: List[str] = [
        sys.executable,
        str(EXP_DIR / "r3_pllm_head2head.py"),
        "--model",
        str(model),
        "--skip-upstream",
        "--local-enforce-eager",
        "--local-backends",
        ",".join(backends),
        "--prompt-modes",
        B1_DISJOINT_PROMPT_MODE,
        "--out-dir",
        str(b1_out_dir),
    ]
    if not resume:
        cmd.append("--no-resume")
    if synthetic:
        cmd.extend(
            [
                "--synthetic",
                "--device",
                "cpu",
                "--dtype",
                "float32",
                "--preset",
                "cpu_smoke",
                "--prompt-lens",
                "32",
                "--batches",
                "2",
                "--warmup",
                "1",
                "--iters",
                "2",
            ]
        )
    else:
        cmd.extend(
            [
                "--strict-b1",
                "--revision",
                str(revision),
                "--preset",
                "blackwell_b1",
                "--gpu-tag",
                "g4",
                "--dtype",
                "bfloat16",
                "--prompt-lens",
                str(B1_DISJOINT_PROMPT_LEN),
                "--batches",
                str(B1_DISJOINT_BATCH_SIZE),
                "--max-batch-seconds",
                f"{max(60.0, float(max_batch_seconds)):.1f}",
            ]
        )
    return cmd


# ---------------------------------------------------------------------------
# Dry-Run Planner & Formatter
# ---------------------------------------------------------------------------


def resolve_stages_and_gpu(
    gpu_tag: Optional[str],
    stage_arg: str,
) -> Tuple[str, List[str]]:
    """Resolve `(gpu_tag, stages)` cleanly with fail-closed mismatch detection."""
    raw = str(stage_arg or "all").strip()
    if raw.lower() == "all":
        tag = str(gpu_tag).lower() if gpu_tag else _detect_gpu_tag_no_cuda()
        if tag == "a100":
            return "a100", list(A100_STAGES)
        if tag == "g4":
            return "g4", list(G4_STAGES)
        raise ValueError(
            f"--stage all requires --gpu-tag a100 or --gpu-tag g4 (resolved {tag!r})"
        )

    stages = parse_str_list(raw, [])
    if not stages:
        raise ValueError("--stage cannot be empty")
    for st in stages:
        if st not in STAGE_TO_GPU_TAG:
            raise ValueError(f"Unknown stage {st!r}; valid={ALL_STAGES}")

    stage_tags = {STAGE_TO_GPU_TAG[st] for st in stages}
    if len(stage_tags) > 1:
        raise ValueError(
            f"Requested stages span multiple GPUs ({sorted(stage_tags)}): {stages}. "
            "Run A100 stages and RTX PRO 6000 Blackwell (g4) stages in separate sessions."
        )
    inferred_tag = next(iter(stage_tags))
    if gpu_tag is not None and str(gpu_tag).lower() != inferred_tag:
        raise ValueError(
            f"--gpu-tag {gpu_tag!r} conflicts with stage(s) {stages} (expected --gpu-tag {inferred_tag!r})"
        )
    return inferred_tag, stages


def build_dry_run_plan(
    *,
    gpu_tag: str,
    stages: Sequence[str],
    out_dir: Path,
    existing_b2_path: Optional[Path] = None,
    resume: bool = True,
    include_a3b: bool = True,
    include_wo_b1: bool = True,
    seed: int = 42,
    max_cells_per_call: int = 0,
    synthetic: bool = False,
) -> Dict[str, Any]:
    """Build exact dry-run execution plan with cell counts, wall-clock, and CU estimates."""
    rate_measured = float(COLAB_CU_RATES_PER_HOUR[gpu_tag])
    rate_nominal = float(NOMINAL_COLAB_CU_RATES_PER_HOUR[gpu_tag])
    gpu_name = GPU_DISPLAY_NAMES[gpu_tag]

    stage_plans: List[Dict[str, Any]] = []
    total_grid = 0
    total_skip_existing = 0
    total_skip_resume = 0
    total_remaining = 0
    total_est_sec = 0.0

    # One-time model load & warm-start overhead per session (~60s)
    session_overhead_s = 60.0

    for st in stages:
        jobs = build_stage_jobs(
            st,
            include_a3b=include_a3b,
            include_wo_b1=include_wo_b1,
            seed=seed,
            synthetic=synthetic,
        )
        verify_seed_outermost_order(jobs)
        pending, counts = filter_pending_jobs(
            jobs,
            stage=st,
            out_dir=out_dir,
            resume=resume,
            existing_b2_path=existing_b2_path,
        )
        est_sec = sum(estimate_cell_seconds(j) for j in pending)
        est_min = est_sec / 60.0
        est_cu_measured = (est_sec / 3600.0) * rate_measured
        est_cu_nominal = (est_sec / 3600.0) * rate_nominal
        rec_batch = RECOMMENDED_MAX_CELLS_PER_CALL[st]
        eff_batch = max_cells_per_call if max_cells_per_call > 0 else rec_batch
        n_batches = math.ceil(len(pending) / eff_batch) if pending else 0

        stage_plans.append(
            {
                "stage": st,
                "gpu_tag": gpu_tag,
                "gpu_name": gpu_name,
                **counts,
                "est_wall_s": round(est_sec, 1),
                "est_wall_min": round(est_min, 2),
                "est_cu_measured_rate": round(est_cu_measured, 3),
                "est_cu_nominal_rate": round(est_cu_nominal, 3),
                "recommended_max_cells_per_call": rec_batch,
                "planned_colab_batches": n_batches,
                "seed_outermost_verified": True,
                "pending_keys": [j["record_key"] for j in pending],
            }
        )
        total_grid += counts["total_grid_cells"]
        total_skip_existing += counts["skipped_existing_cells"]
        total_skip_resume += counts["skipped_resume_cells"]
        total_remaining += counts["remaining_cells"]
        total_est_sec += est_sec

    session_wall_s = (total_est_sec + session_overhead_s) if total_remaining > 0 else 0.0
    return {
        "schema_version": SCHEMA_VERSION_R6,
        "git_commit": get_git_commit(),
        "model": b1.MODEL_ID,
        "model_revision": b1.REVISION,
        "gpu_tag": gpu_tag,
        "gpu_name": gpu_name,
        "colab_rate_measured_cu_per_hr": rate_measured,
        "colab_rate_nominal_cu_per_hr": rate_nominal,
        "existing_b2_path": str(existing_b2_path) if existing_b2_path else None,
        "out_dir": str(out_dir),
        "include_a3b": bool(include_a3b),
        "include_wo_b1": bool(include_wo_b1),
        "stages": stage_plans,
        "totals": {
            "total_grid_cells": total_grid,
            "skipped_existing_cells": total_skip_existing,
            "skipped_resume_cells": total_skip_resume,
            "remaining_cells": total_remaining,
            "session_overhead_s": session_overhead_s if total_remaining > 0 else 0.0,
            "est_wall_s": round(session_wall_s, 1),
            "est_wall_min": round(session_wall_s / 60.0, 2),
            "est_cu_measured_rate": round((session_wall_s / 3600.0) * rate_measured, 3),
            "est_cu_nominal_rate": round((session_wall_s / 3600.0) * rate_nominal, 3),
        },
    }


def format_dry_run_report(plan: Dict[str, Any]) -> str:
    """Format a concise human-readable dry-run plan table."""
    lines: List[str] = [
        f"=== Round 6 Symmetry Backfill Dry-Run ({plan['gpu_name']} [tag={plan['gpu_tag']}]) ===",
        f"Model    : {plan['model']} @ {plan['model_revision']}",
        f"Code SHA : {plan['git_commit']} | Out dir: {plan['out_dir']}",
        (
            f"CU Rates : measured={plan['colab_rate_measured_cu_per_hr']:.2f} CU/h, "
            f"nominal={plan['colab_rate_nominal_cu_per_hr']:.2f} CU/h"
        ),
        "",
        f"{'Stage':26s} {'Grid':>5s} {'SkipArc':>7s} {'SkipRes':>7s} {'Run':>5s} "
        f"{'EstMin':>7s} {'CU(meas)':>8s} {'CU(nom)':>8s} {'BatchSz':>7s} {'Calls':>5s}",
        "-" * 96,
    ]
    for sp in plan["stages"]:
        lines.append(
            f"{sp['stage']:26s} {sp['total_grid_cells']:5d} {sp['skipped_existing_cells']:7d} "
            f"{sp['skipped_resume_cells']:7d} {sp['remaining_cells']:5d} "
            f"{sp['est_wall_min']:7.2f} {sp['est_cu_measured_rate']:8.3f} "
            f"{sp['est_cu_nominal_rate']:8.3f} {sp['recommended_max_cells_per_call']:7d} "
            f"{sp['planned_colab_batches']:5d}"
        )
    tot = plan["totals"]
    lines.append("-" * 96)
    lines.append(
        f"{'SESSION TOTAL (+1m load)':26s} {tot['total_grid_cells']:5d} "
        f"{tot['skipped_existing_cells']:7d} {tot['skipped_resume_cells']:7d} "
        f"{tot['remaining_cells']:5d} {tot['est_wall_min']:7.2f} "
        f"{tot['est_cu_measured_rate']:8.3f} {tot['est_cu_nominal_rate']:8.3f}"
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Pinned Model Loader & Provenance
# ---------------------------------------------------------------------------


def load_pinned_backfill_model(
    *,
    model_id: str,
    revision: Optional[str],
    device: torch.device,
    dtype: torch.dtype,
    synthetic: bool,
) -> Tuple[Tuple[Any, DualPageConfig, List[torch.Tensor], List[Optional[torch.Tensor]], Any], Dict[str, Any]]:
    """Load the model once and verify 12-tensor BF16 TTT adapter SHA-256 on real runs."""
    if synthetic:
        loaded = load_shared_qwen3(model_id, device=device, dtype=dtype, synthetic=True)
        prov = {
            "model": str(model_id),
            "model_revision": "synthetic",
            "weight_sha256": None,
            "ttt_weights_verified": False,
        }
        return loaded, prov

    if model_id == b1.MODEL_ID:
        snapshot_path, resolved_rev = b1.resolve_snapshot(revision or b1.REVISION)
        loaded = load_shared_qwen3(
            snapshot_path,
            device=device,
            dtype=dtype,
            synthetic=False,
            strict_ttt=True,
        )
        _, base_cfg, conv_w, proj_w, _tok = loaded
        w_info = b1.verify_weights(conv_w, proj_w, base_cfg.ttt_layers)
        prov = {
            "model": str(model_id),
            "model_revision": str(resolved_rev),
            "weight_sha256": str(w_info["ttt_weights_sha256"]),
            "ttt_weights_verified": True,
        }
        return loaded, prov

    loaded = load_shared_qwen3(model_id, device=device, dtype=dtype, synthetic=False)
    _, base_cfg, conv_w, proj_w, _tok = loaded
    weight_sha: Optional[str] = None
    verified = False
    if tuple(base_cfg.ttt_layers) == b1.LAYERS and dtype == torch.bfloat16:
        try:
            w_info = b1.verify_weights(conv_w, proj_w, base_cfg.ttt_layers)
            weight_sha = str(w_info["ttt_weights_sha256"])
            verified = True
        except Exception:
            weight_sha = None
    prov = {
        "model": str(model_id),
        "model_revision": str(revision or "unpinned"),
        "weight_sha256": weight_sha,
        "ttt_weights_verified": verified,
    }
    return loaded, prov


def _resolve_gpu_name(gpu_tag: str, device: torch.device) -> str:
    if device.type == "cuda" and torch.cuda.is_available():
        try:
            return str(torch.cuda.get_device_name(device))
        except Exception:
            pass
    return GPU_DISPLAY_NAMES.get(gpu_tag, gpu_tag)


# ---------------------------------------------------------------------------
# Stage Execution Helpers
# ---------------------------------------------------------------------------


def run_b2_backfill_stage(
    *,
    stage: str,
    gpu_tag: str,
    pending_jobs: Sequence[Dict[str, Any]],
    loaded_model: Tuple[Any, DualPageConfig, List[torch.Tensor], List[Optional[torch.Tensor]], Any],
    provenance: Dict[str, Any],
    out_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    budget: WallBudget,
    max_cells_remaining: Optional[int],
    synthetic: bool,
    allow_smoke: bool,
    single_anchor_fastpath: bool,
    num_reqs_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute B-2 backfill jobs strictly in seed-outermost order with per-row fsync."""
    verify_seed_outermost_order(pending_jobs)
    paths = stage_output_paths(out_dir, stage)
    ensure_dir(paths["dir"])
    rec_path = paths["l1"]
    l2_path = paths["l2"]
    hw_params = get_ncu_calibrated_hw_params(gpu_tag)
    smoke_flag = bool(synthetic or allow_smoke)
    code_git_sha = get_git_commit()
    live_gpu_name = _resolve_gpu_name(gpu_tag, device)
    model, base_cfg, conv_w, proj_w, _tok = loaded_model
    breaker = DualPageCircuitBreaker(max_consecutive=3)

    written: List[Dict[str, Any]] = []
    eng: Optional[Qwen3DualPageEngine] = None
    eng_sig_key: Optional[Tuple[str, str, int]] = None
    cap_info: Dict[str, Any] = {}
    init_oom_exc: Optional[Exception] = None
    n_reqs = int(num_reqs_override) if num_reqs_override is not None else (12 if synthetic else 100)

    try:
        for idx, job in enumerate(pending_jobs):
            if max_cells_remaining is not None and len(written) >= max_cells_remaining:
                break
            if idx > 0 and budget.check_exhausted(reserve_s=25.0):
                break
            breaker.check()

            wl_name = str(job["workload"])
            bl_name = str(job["baseline"])
            pool_ch = int(job["pool_chunks"])
            qps = float(job["qps"])
            sd = int(job["seed"])
            rk = str(job["record_key"])
            bspec = B2_BASELINE_SPECS[bl_name]
            wcfg = B2_WORKLOAD_CONFIGS[wl_name][gpu_tag]

            cell_t0 = time.perf_counter()
            specs, common_prefixes, meta = build_b2_workload_specs(
                wl_name,
                gpu_tag,
                qps=qps,
                seed=sd,
                num_reqs=n_reqs,
                synthetic=synthetic,
            )

            desired_sig = (wl_name, bl_name, pool_ch)
            reused_engine = (eng is not None) and (eng_sig_key == desired_sig) and (init_oom_exc is None)
            if not reused_engine:
                if eng is not None:
                    eng.close()
                    eng = None
                _release_cuda_and_gc()
                eng_sig_key = desired_sig
                cap_info = {}
                init_oom_exc = None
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
                        chunk_size=int(meta["chunk_size"]),
                        physical_page_size=int(meta["physical_page_size"]),
                        max_conc=int(meta["max_conc"]),
                        num_prefixes=int(meta["n_prefixes"]),
                        prefix_len=int(meta["prefix_len"]),
                        max_suffix_len=int(meta["max_suffix_len"]),
                        pool_chunks=pool_ch,
                        device=device,
                        dtype=dtype,
                        auto_promote_shared_prefix=bool(bspec["auto_promote_shared_prefix"]),
                        enable_vram_guard=bool(bspec["enable_vram_guard"]),
                        enable_pool_fasttrack_guard=bool(bspec["enable_pool_fasttrack_guard"]),
                        use_calibrated_amortization=bool(bspec["use_calibrated_amortization"]),
                        single_anchor_fastpath=bool(single_anchor_fastpath),
                    )
                    cap_info = _capture_r6_graphs(
                        eng,
                        buckets=meta["cg_buckets"],
                        prefill_chunk_size=16 if synthetic else 256,
                        device=device,
                        single_anchor_fastpath=bool(single_anchor_fastpath),
                    )
                except Exception as exc:
                    if is_oom_error(exc):
                        init_oom_exc = exc
                    else:
                        if eng is not None:
                            eng.close()
                            eng = None
                        raise
            else:
                assert eng is not None
                if hasattr(eng, "reset_serving_state"):
                    eng.reset_serving_state()

            common_prov_extra = {
                "backfill_stage": stage,
                "code_git_sha": code_git_sha,
                "model": provenance["model"],
                "model_revision": provenance["model_revision"],
                "weight_sha256": provenance["weight_sha256"],
                "ttt_weights_verified": provenance["ttt_weights_verified"],
                "workload": wl_name,
                "baseline": bl_name,
                "pool_chunks": pool_ch,
                "pool_regime": job["pool_regime"],
                "qps": qps,
                "seed": sd,
                "primary_slo": wcfg["primary_slo"],
            }

            if init_oom_exc is not None:
                cell_wall_s = round(time.perf_counter() - cell_t0, 3)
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
                        **common_prov_extra,
                        "num_requests": int(meta["num_requests"]),
                        "completed_requests": 0,
                        "goodput_slo1": 0.0,
                        "goodput_slo2": 0.0,
                        "slo1_attainment": 0.0,
                        "slo2_attainment": 0.0,
                        "total_wall_ms": round(cell_wall_s * 1000.0, 3),
                        "cell_wall_s": cell_wall_s,
                        "peak_vram_gib": round(get_peak_vram_mb() / 1024.0, 4),
                        "expected_oom_allowed": bool(job["expected_oom_allowed"]),
                        "error_detail": str(init_oom_exc)[:300],
                    },
                )
                rec["gpu_name"] = live_gpu_name
                append_jsonl(rec_path, rec)
                written.append(rec)
                continue

            assert eng is not None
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
                    chunked_suffix_prefill_tokens=16 if synthetic else 256,
                    max_prefill_tokens_per_step=16 if synthetic else 256,
                    measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                    device=device,
                    lazy_prefix_mount=True,
                    smoke=smoke_flag,
                    resolved_max_suffix_cap=int(meta["resolved_max_suffix_cap"]),
                    resolved_max_gen_cap=int(meta["resolved_max_gen_cap"]),
                    calibrate_t_promo_on_start=(
                        bl_name == "dp_ca_skirental" and (not reused_engine) and device.type == "cuda"
                    ),
                )
                cell_wall_s = round(time.perf_counter() - cell_t0, 3)
                emet = _extract_engine_cg_cow_pllm_metrics(eng)
                slo_tiers_res = dres.get("slo_tiers") or {}
                slo1_info = slo_tiers_res.get("SLO1") or {}
                slo2_info = slo_tiers_res.get("SLO2") or {}
                slo1_att = float(
                    slo1_info.get("joint_slo_attainment_p95", dres.get("joint_slo_attainment_p95", 0.0)) or 0.0
                )
                slo2_att = float(slo2_info.get("joint_slo_attainment_p95", slo1_att) or 0.0)
                slo1_gp = float(slo1_info.get("goodput_req_per_s_p95", qps * slo1_att) or 0.0)
                slo2_gp = float(slo2_info.get("goodput_req_per_s_p95", qps * slo2_att) or 0.0)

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
                        **common_prov_extra,
                        "num_requests": int(meta["num_requests"]),
                        "completed_requests": int(dres.get("completed_requests", 0) or 0),
                        "slo1_attainment": round(slo1_att, 6),
                        "slo2_attainment": round(slo2_att, 6),
                        "goodput_slo1": round(slo1_gp, 6),
                        "goodput_slo2": round(slo2_gp, 6),
                        "slo_tiers": slo_tiers_res,
                        "ttft_p50_ms": round(float(dres.get("ttft_p50_ms", 0.0) or 0.0), 4),
                        "ttft_p95_ms": round(float(dres.get("ttft_p95_ms", 0.0) or 0.0), 4),
                        "achieved_tok_s": round(float(dres.get("throughput_tok_per_s", 0.0) or 0.0), 2),
                        "total_wall_ms": round(float(dres.get("total_wall_ms", 0.0) or 0.0), 3),
                        "cell_wall_s": cell_wall_s,
                        "peak_vram_gib": round(get_peak_vram_mb() / 1024.0, 4),
                        "actual_path": extract_actual_path(eng),
                    },
                )
                rec["gpu_name"] = live_gpu_name
                append_jsonl(rec_path, rec)
                written.append(rec)
                for l2_row in _extract_l2_per_request_rows(
                    dres, record_key=rk, stage="b2_slo_sweep", measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING
                ):
                    append_jsonl_gz(l2_path, l2_row)
                breaker.record_success()
                print(
                    f"[Backfill:{stage}] {rk} status=collected slo1={slo1_att:.3f} "
                    f"itl_p95={rec['itl_p95_ms']:.2f}ms peak={rec['peak_vram_gib']:.2f}GiB "
                    f"wall={cell_wall_s:.1f}s",
                    flush=True,
                )
            except Exception as exc:
                is_oom = is_oom_error(exc)
                is_pe = _is_pool_exhausted_error(exc)
                if is_oom or is_pe:
                    cell_wall_s = round(time.perf_counter() - cell_t0, 3)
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
                            **common_prov_extra,
                            "num_requests": int(meta["num_requests"]),
                            "completed_requests": 0,
                            "slo1_attainment": 0.0,
                            "slo2_attainment": 0.0,
                            "goodput_slo1": 0.0,
                            "goodput_slo2": 0.0,
                            "total_wall_ms": round(cell_wall_s * 1000.0, 3),
                            "cell_wall_s": cell_wall_s,
                            "peak_vram_gib": round(get_peak_vram_mb() / 1024.0, 4),
                            "expected_oom_allowed": bool(job["expected_oom_allowed"]),
                            "error_detail": str(exc)[:300],
                        },
                    )
                    rec["gpu_name"] = live_gpu_name
                    append_jsonl(rec_path, rec)
                    written.append(rec)
                    if hasattr(eng, "reset_serving_state"):
                        eng.reset_serving_state()
                else:
                    breaker.record_failure(repr(exc), expected_exempt=False)
                    raise
    finally:
        if eng is not None:
            eng.close()
            eng = None
        _release_cuda_and_gc()

    batch_qc = print_batch_summary(stage, written, allow_smoke=smoke_flag)
    summary = {
        "schema_version": SCHEMA_VERSION_R6,
        "timestamp_utc": utc_now_iso(),
        "stage": stage,
        "gpu_tag": gpu_tag,
        "gpu_name": live_gpu_name,
        "code_git_sha": code_git_sha,
        **provenance,
        "newly_written": len(written),
        "remaining_after_call": max(0, len(pending_jobs) - len(written)),
        "budget_exhausted": budget.exhausted_flag,
        "batch_qc": batch_qc,
    }
    write_json(paths["summary"], summary)
    return summary


def run_b3_backfill_stage(
    *,
    stage: str,
    gpu_tag: str,
    pending_jobs: Sequence[Dict[str, Any]],
    loaded_model: Tuple[Any, DualPageConfig, List[torch.Tensor], List[Optional[torch.Tensor]], Any],
    provenance: Dict[str, Any],
    out_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    budget: WallBudget,
    max_cells_remaining: Optional[int],
    synthetic: bool,
    allow_smoke: bool,
    single_anchor_fastpath: bool,
) -> Dict[str, Any]:
    """Execute B-3 (`a100_b3_postfix` or `a100_fixed_k2_t2_stress`) jobs with per-row fsync."""
    paths = stage_output_paths(out_dir, stage)
    ensure_dir(paths["dir"])
    rec_path = paths["l1"]
    l2_path = paths["l2"]
    hw_params = get_ncu_calibrated_hw_params(gpu_tag)
    smoke_flag = bool(synthetic or allow_smoke)
    code_git_sha = get_git_commit()
    live_gpu_name = _resolve_gpu_name(gpu_tag, device)
    model, base_cfg, conv_w, proj_w, _tok = loaded_model
    breaker = DualPageCircuitBreaker(max_consecutive=3)

    written: List[Dict[str, Any]] = []

    for idx, job in enumerate(pending_jobs):
        if max_cells_remaining is not None and len(written) >= max_cells_remaining:
            break
        if idx > 0 and budget.check_exhausted(reserve_s=25.0):
            break
        breaker.check()

        rk = str(job["record_key"])
        pol_name = str(job["policy_name"])
        pspec = W5_POLICY_SPECS[pol_name]
        track = str(job["track"])
        sd = int(job["seed"])
        pool_ch = int(job["pool_chunks"])
        alpha_sr = float(job["alpha_sr"])

        cell_t0 = time.perf_counter()
        if track == "T2":
            specs, common_prefixes, meta = build_t2_fixed_k2_stress_specs(
                seed=sd,
                synthetic=synthetic,
            )
            eff_pool_ch = int(meta["pool_chunks"])
        else:
            specs, common_prefixes, meta = build_w5_mixed_2guard_t1_specs(
                gpu_tag,
                seed=sd,
                synthetic=synthetic,
                include_oracle_hint=bool(pspec["include_oracle_hint"]),
            )
            eff_pool_ch = int(meta["fixed_pool_chunks"]) if synthetic else pool_ch

        common_prov_extra = {
            "backfill_stage": stage,
            "code_git_sha": code_git_sha,
            "model": provenance["model"],
            "model_revision": provenance["model_revision"],
            "weight_sha256": provenance["weight_sha256"],
            "ttt_weights_verified": provenance["ttt_weights_verified"],
            "sub_exp": job["sub_exp"],
            "workload": job["workload"],
            "policy_name": pol_name,
            "pool_chunks": eff_pool_ch,
            "alpha_sr": alpha_sr,
            "seed": sd,
            "num_requests": int(meta["num_requests"]),
        }

        _release_cuda_and_gc()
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
                pool_chunks=eff_pool_ch,
                device=device,
                dtype=dtype,
                alpha_sr=alpha_sr,
                fixed_merge_k=int(pspec["fixed_merge_k"]),
                auto_promote_shared_prefix=bool(pspec["auto_promote_shared_prefix"]),
                enable_crossover_guard=bool(pspec["enable_crossover_guard"]),
                enable_vram_guard=bool(pspec["enable_vram_guard"]),
                enable_pool_fasttrack_guard=bool(pspec["enable_pool_fasttrack_guard"]),
                enable_amortization_guard=bool(pspec["enable_amortization_guard"]),
                use_calibrated_amortization=bool(pspec["use_calibrated_amortization"]),
                single_anchor_fastpath=bool(single_anchor_fastpath),
                track=track,
            )
            cap_info = _capture_r6_graphs(
                eng,
                buckets=meta["cg_buckets"],
                prefill_chunk_size=0,
                device=device,
                single_anchor_fastpath=bool(single_anchor_fastpath),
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
            cell_wall_s = round(time.perf_counter() - cell_t0, 3)
            emet = _extract_engine_cg_cow_pllm_metrics(eng)
            peak_gib = round(get_peak_vram_mb() / 1024.0, 4)
            rec = build_r6_l1_record(
                record_key=rk,
                stage="b3_controller",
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
                    **common_prov_extra,
                    "completed_requests": int(dres.get("completed_requests", 0) or 0),
                    "peak_vram_gib": peak_gib,
                    "total_wall_ms": round(float(dres.get("total_wall_ms", 0.0) or 0.0), 3),
                    "cell_wall_s": cell_wall_s,
                    "achieved_tok_s": round(float(dres.get("throughput_tok_per_s", 0.0) or 0.0), 2),
                    "actual_path": extract_actual_path(eng),
                },
            )
            rec["gpu_name"] = live_gpu_name
            append_jsonl(rec_path, rec)
            written.append(rec)
            for l2_row in _extract_l2_per_request_rows(
                dres, record_key=rk, stage="b3_controller", measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING
            ):
                append_jsonl_gz(l2_path, l2_row)
            breaker.record_success()
            print(
                f"[Backfill:{stage}] {rk} status=collected track={track} "
                f"ctrl_us={rec['controller_total_us_per_step']:.2f} "
                f"prom={rec['promotions']} gb_vram={rec['guard_b_vram_blocks']} "
                f"peak={peak_gib:.2f}GiB wall={cell_wall_s:.1f}s",
                flush=True,
            )
        except Exception as exc:
            is_pe = _is_pool_exhausted_error(exc)
            is_oom = is_oom_error(exc)
            if is_pe or is_oom:
                cell_wall_s = round(time.perf_counter() - cell_t0, 3)
                st_str = "pool_exhausted" if is_pe else "oom"
                exempt = bool(job.get("expect_pool_exhaust") or job.get("expected_oom_allowed"))
                breaker.record_failure(repr(exc), expected_exempt=exempt)
                fallback_cfg = eng.config if eng is not None else clone_config(base_cfg, track=track)
                rec = build_r6_l1_record(
                    record_key=rk,
                    stage="b3_controller",
                    gpu_tag=gpu_tag,
                    smoke=smoke_flag,
                    config=fallback_cfg,
                    concurrency_scale=int(meta["max_conc"]),
                    measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                    resolved_max_suffix_cap=int(meta["resolved_max_suffix_cap"]),
                    resolved_max_gen_cap=int(meta["resolved_max_gen_cap"]),
                    status=st_str,
                    allow_smoke_validation=smoke_flag,
                    extra={
                        **common_prov_extra,
                        "completed_requests": 0,
                        "peak_vram_gib": round(get_peak_vram_mb() / 1024.0, 4),
                        "total_wall_ms": round(cell_wall_s * 1000.0, 3),
                        "cell_wall_s": cell_wall_s,
                        "expected_oom_allowed": bool(job.get("expected_oom_allowed")),
                        "error_detail": str(exc)[:300],
                    },
                )
                rec["gpu_name"] = live_gpu_name
                append_jsonl(rec_path, rec)
                written.append(rec)
                print(
                    f"[Backfill:{stage}] {rk} status={st_str} track={track} "
                    f"peak={rec['peak_vram_gib']:.2f}GiB wall={cell_wall_s:.1f}s",
                    flush=True,
                )
            else:
                breaker.record_failure(repr(exc), expected_exempt=False)
                raise
        finally:
            if eng is not None:
                eng.close()
                eng = None
            _release_cuda_and_gc()

    batch_qc = print_batch_summary(stage, written, allow_smoke=smoke_flag)
    summary = {
        "schema_version": SCHEMA_VERSION_R6,
        "timestamp_utc": utc_now_iso(),
        "stage": stage,
        "gpu_tag": gpu_tag,
        "gpu_name": live_gpu_name,
        "code_git_sha": code_git_sha,
        **provenance,
        "newly_written": len(written),
        "remaining_after_call": max(0, len(pending_jobs) - len(written)),
        "budget_exhausted": budget.exhausted_flag,
        "batch_qc": batch_qc,
    }
    write_json(paths["summary"], summary)
    return summary


def run_g4_b1_disjoint_8k_stage(
    *,
    pending_jobs: Sequence[Dict[str, Any]],
    out_dir: Path,
    model: str,
    revision: str,
    budget: WallBudget,
    max_cells_remaining: Optional[int],
    resume: bool,
    synthetic: bool,
) -> Dict[str, Any]:
    """Run checkpoint-verified 5-cell `disjoint 8K B=32` replay via `r3_pllm_head2head.py`."""
    stage = "g4_b1_disjoint_8k"
    paths = stage_output_paths(out_dir, stage)
    b1_dir = paths["dir"]
    code_git_sha = get_git_commit()

    selected_jobs = list(pending_jobs)
    if max_cells_remaining is not None:
        selected_jobs = selected_jobs[: max(0, int(max_cells_remaining))]

    if not selected_jobs:
        summary = {
            "schema_version": SCHEMA_VERSION_R6,
            "timestamp_utc": utc_now_iso(),
            "stage": stage,
            "gpu_tag": "g4",
            "gpu_name": GPU_DISPLAY_NAMES["g4"],
            "code_git_sha": code_git_sha,
            "model": model,
            "model_revision": "synthetic" if synthetic else revision,
            "newly_written": 0,
            "remaining_after_call": 0,
            "returncode": 0,
            "budget_exhausted": budget.exhausted_flag,
        }
        write_json(paths["summary"], summary)
        return summary

    selected_backends = [str(j["backend"]) for j in selected_jobs]
    rem_s = budget.remaining_s()
    child_budget_s = float(rem_s) if rem_s is not None else 480.0
    cmd = build_b1_disjoint_8k_command(
        backends=selected_backends,
        b1_out_dir=b1_dir,
        model=model,
        revision=revision,
        max_batch_seconds=child_budget_s,
        resume=resume,
        synthetic=synthetic,
    )

    before_count = 0
    if paths["l1"].is_file():
        before_count = len([l for l in paths["l1"].read_text(encoding="utf-8").splitlines() if l.strip()])

    t0 = time.perf_counter()
    print(f"[Backfill:{stage}] Launching isolated B-1 replay for backends={selected_backends}", flush=True)
    proc = subprocess.run(cmd, check=False)
    wall_s = round(time.perf_counter() - t0, 3)

    new_rows: List[Dict[str, Any]] = []
    if paths["l1"].is_file():
        all_rows = [
            json.loads(line)
            for line in paths["l1"].read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        new_rows = all_rows[before_count:]

    for row in new_rows:
        ledger_entry = {
            "stage": stage,
            "record_key": (
                f"b1_g4_{row.get('backend')}_{row.get('prompt_mode')}_"
                f"{row.get('prompt_len')}_b{row.get('batch_size')}"
            ),
            "timestamp_utc": utc_now_iso(),
            "code_git_sha": code_git_sha,
            "model": row.get("model", model),
            "model_revision": row.get("model_revision", "synthetic" if synthetic else revision),
            "weight_sha256": row.get("ttt_weights_sha256"),
            "gpu_name": row.get("gpu_name", GPU_DISPLAY_NAMES["g4"]),
            "seed": int(selected_jobs[0]["seed"]),
            "backend": row.get("backend"),
            "prompt_mode": row.get("prompt_mode"),
            "prompt_len": row.get("prompt_len"),
            "batch_size": row.get("batch_size"),
            "status": row.get("status"),
            "e2e_wall_ms": row.get("e2e_wall_ms"),
            "decode_tok_s": row.get("decode_tok_s"),
            "peak_vram_mb": row.get("peak_vram_mb"),
            "trace_file": row.get("trace_file"),
            "trace_sha256": row.get("trace_sha256"),
            "config_sha256": row.get("config_sha256"),
            "batch_wall_s": wall_s,
            "cell_wall_s": round(wall_s / max(1, len(new_rows)), 3),
        }
        append_jsonl(paths["ledger"], ledger_entry)

    meta_preset = "cpu_smoke" if synthetic else "blackwell_b1"
    meta_path = b1_dir / f"r3_pllm_head2head_meta_{meta_preset}.json"
    if meta_path.is_file():
        try:
            if json.loads(meta_path.read_text(encoding="utf-8")).get("budget_exhausted"):
                budget.exhausted_flag = True
        except Exception:
            pass

    summary = {
        "schema_version": SCHEMA_VERSION_R6,
        "timestamp_utc": utc_now_iso(),
        "stage": stage,
        "gpu_tag": "g4",
        "gpu_name": GPU_DISPLAY_NAMES["g4"],
        "code_git_sha": code_git_sha,
        "model": model,
        "model_revision": "synthetic" if synthetic else revision,
        "selected_backends": selected_backends,
        "newly_written": len(new_rows),
        "remaining_after_call": max(0, len(pending_jobs) - len(new_rows)),
        "wall_s": wall_s,
        "returncode": int(proc.returncode),
        "budget_exhausted": budget.exhausted_flag,
        "b1_dir": str(b1_dir),
    }
    write_json(paths["summary"], summary)
    if proc.returncode != 0:
        raise RuntimeError(f"g4_b1_disjoint_8k child failed with returncode={proc.returncode}")
    return summary


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DualPage Round 6 Standalone GPU Symmetry Backfill Runner"
    )
    parser.add_argument(
        "--gpu-tag",
        type=str,
        default=None,
        choices=("a100", "g4"),
        help="Target GPU session tag: a100 (NVIDIA A100-SXM4-40GB) or g4 (NVIDIA RTX PRO 6000 Blackwell)",
    )
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        help=f"Stage name, comma-separated list, or 'all'. Valid: {', '.join(ALL_STAGES)}",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Output directory for backfill JSONLs and summaries (default: results/round6_remediation/symmetry_backfill/<gpu_tag>)",
    )
    parser.add_argument(
        "--existing-b2-jsonl",
        type=str,
        default=None,
        help="Archived B-2 L1 JSONL for multi-seed deduplication (default: results/round6_remediation/<gpu_tag>/b2_slo_sweep/b2_slo_l1_records_<gpu_tag>.jsonl)",
    )
    parser.add_argument(
        "--max-cells-per-call",
        type=int,
        default=0,
        help="Maximum pending cells to execute in this invocation (0 = bounded only by --max-batch-seconds)",
    )
    parser.add_argument(
        "--max-batch-seconds",
        "--wall-budget-s",
        dest="max_batch_seconds",
        type=float,
        default=480.0,
        help="Soft wall-clock budget per Colab invocation in seconds (default: 480s < 540s)",
    )
    parser.add_argument("--resume", action="store_true", default=True, help="Skip cells already recorded (default: True)")
    parser.add_argument("--no-resume", dest="resume", action="store_false", help="Disable resume skipping")
    parser.add_argument("--dry-run", action="store_true", help="Print exact cell plan, timing & CU estimates without GPU/writes")
    parser.add_argument("--json", action="store_true", help="With --dry-run, emit pure JSON plan to stdout")
    parser.add_argument("--model", type=str, default=b1.MODEL_ID, help="Pinned HF checkpoint ID")
    parser.add_argument("--revision", type=str, default=b1.REVISION, help="Pinned HF commit SHA")
    parser.add_argument("--include-a3b", action="store_true", default=True, help="Include 5-point a3b_alpha_sweep in a100_b3_postfix (default: True)")
    parser.add_argument("--no-include-a3b", dest="include_a3b", action="store_false", help="Run only core dp_ca_skirental + dp_ca_oracle in a100_b3_postfix")
    parser.add_argument("--include-wo-b1", action="store_true", default=True, help="Include dp_ca_wo_b1 ablation in a100_fixed_k2_t2_stress (default: True)")
    parser.add_argument("--no-include-wo-b1", dest="include_wo_b1", action="store_false", help="Run only dp_ca_skirental + fixed_k2 in a100_fixed_k2_t2_stress")
    parser.add_argument("--seed", type=int, default=42, help="Seed for single-seed stages (default: 42)")
    parser.add_argument("--num-reqs", type=int, default=None, help="Override request count for B-2 stages (default: 100 real, 12 synthetic)")
    parser.add_argument("--synthetic", action="store_true", help="Run tiny synthetic CPU/smoke model")
    parser.add_argument("--allow-smoke", action="store_true", help="Allow smoke=True L1 records")
    parser.add_argument("--device", type=str, default=None, help="Execution device (cuda or cpu)")
    parser.add_argument("--dtype", type=str, default=None, help="Execution dtype (bfloat16 on CUDA, float32 on CPU/synthetic)")
    parser.add_argument("--single-anchor-fastpath", action="store_true", default=True)
    parser.add_argument("--no-single-anchor-fastpath", dest="single_anchor_fastpath", action="store_false")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)
    if args.max_cells_per_call < 0:
        raise ValueError(f"--max-cells-per-call must be >= 0, got {args.max_cells_per_call}")

    gpu_tag, stages = resolve_stages_and_gpu(args.gpu_tag, args.stage)
    out_dir = (
        Path(args.out_dir)
        if args.out_dir is not None
        else (DUALPAGE_ROOT / "results" / "round6_remediation" / "symmetry_backfill" / gpu_tag)
    )
    existing_b2_path = (
        Path(args.existing_b2_jsonl)
        if args.existing_b2_jsonl is not None
        else DEFAULT_EXISTING_B2_PATHS.get(gpu_tag)
    )

    plan = build_dry_run_plan(
        gpu_tag=gpu_tag,
        stages=stages,
        out_dir=out_dir,
        existing_b2_path=existing_b2_path,
        resume=bool(args.resume),
        include_a3b=bool(args.include_a3b),
        include_wo_b1=bool(args.include_wo_b1),
        seed=int(args.seed),
        max_cells_per_call=int(args.max_cells_per_call),
        synthetic=bool(args.synthetic),
    )

    if args.dry_run:
        if args.json:
            print(json.dumps(plan, indent=2, ensure_ascii=False))
        else:
            print(format_dry_run_report(plan))
        return plan

    device_str = args.device or ("cpu" if args.synthetic else ("cuda" if torch.cuda.is_available() else "cpu"))
    device = torch.device(device_str)
    dtype_str = args.dtype or ("float32" if (args.synthetic or device.type != "cuda") else "bfloat16")
    dtype = dtype_from_str(dtype_str)
    eff_budget_s = float(args.max_batch_seconds) if (args.max_batch_seconds > 0 and device.type == "cuda") else 0.0
    budget = WallBudget(eff_budget_s)

    max_cells_cap: Optional[int] = int(args.max_cells_per_call) if args.max_cells_per_call > 0 else None
    cells_executed_total = 0
    stage_summaries: Dict[str, Any] = {}

    # 1) Execute isolated subprocess B-1 replay FIRST while parent process holds 0 B VRAM (INC-027!)
    if "g4_b1_disjoint_8k" in stages:
        b1_jobs = build_stage_jobs("g4_b1_disjoint_8k", seed=int(args.seed), synthetic=bool(args.synthetic))
        b1_pending, _ = filter_pending_jobs(
            b1_jobs,
            stage="g4_b1_disjoint_8k",
            out_dir=out_dir,
            resume=bool(args.resume),
        )
        rem_cap = None if max_cells_cap is None else max(0, max_cells_cap - cells_executed_total)
        b1_sum = run_g4_b1_disjoint_8k_stage(
            pending_jobs=b1_pending,
            out_dir=out_dir,
            model=str(args.model),
            revision=str(args.revision),
            budget=budget,
            max_cells_remaining=rem_cap,
            resume=bool(args.resume),
            synthetic=bool(args.synthetic),
        )
        stage_summaries["g4_b1_disjoint_8k"] = b1_sum
        cells_executed_total += int(b1_sum.get("newly_written", 0))

    # 2) Execute in-process B-2 / B-3 / Track-T2 stages sharing one pinned model load
    inproc_stages = [s for s in stages if s != "g4_b1_disjoint_8k"]
    inproc_pending_map: Dict[str, List[Dict[str, Any]]] = {}
    for st in inproc_stages:
        jobs = build_stage_jobs(
            st,
            include_a3b=bool(args.include_a3b),
            include_wo_b1=bool(args.include_wo_b1),
            seed=int(args.seed),
            synthetic=bool(args.synthetic),
        )
        verify_seed_outermost_order(jobs)
        pending, _ = filter_pending_jobs(
            jobs,
            stage=st,
            out_dir=out_dir,
            resume=bool(args.resume),
            existing_b2_path=existing_b2_path,
        )
        inproc_pending_map[st] = pending

    any_inproc_pending = any(len(v) > 0 for v in inproc_pending_map.values())
    within_cap = (max_cells_cap is None) or (cells_executed_total < max_cells_cap)

    if any_inproc_pending and within_cap and not budget.check_exhausted(reserve_s=15.0):
        loaded_model, provenance = load_pinned_backfill_model(
            model_id=str(args.model),
            revision=str(args.revision),
            device=device,
            dtype=dtype,
            synthetic=bool(args.synthetic),
        )
        try:
            for st in inproc_stages:
                pending = inproc_pending_map[st]
                if not pending:
                    stage_summaries[st] = {"stage": st, "newly_written": 0, "remaining_after_call": 0}
                    continue
                rem_cap = None if max_cells_cap is None else max(0, max_cells_cap - cells_executed_total)
                if rem_cap == 0:
                    stage_summaries[st] = {
                        "stage": st,
                        "newly_written": 0,
                        "remaining_after_call": len(pending),
                    }
                    continue
                if cells_executed_total > 0 and budget.check_exhausted(reserve_s=25.0):
                    stage_summaries[st] = {
                        "stage": st,
                        "newly_written": 0,
                        "remaining_after_call": len(pending),
                        "budget_exhausted": True,
                    }
                    break
                if st in ("a100_sharegpt_b2", "a100_tree_multiseed", "g4_b2_multiseed"):
                    st_sum = run_b2_backfill_stage(
                        stage=st,
                        gpu_tag=gpu_tag,
                        pending_jobs=pending,
                        loaded_model=loaded_model,
                        provenance=provenance,
                        out_dir=out_dir,
                        device=device,
                        dtype=dtype,
                        budget=budget,
                        max_cells_remaining=rem_cap,
                        synthetic=bool(args.synthetic),
                        allow_smoke=bool(args.allow_smoke),
                        single_anchor_fastpath=bool(args.single_anchor_fastpath),
                        num_reqs_override=args.num_reqs,
                    )
                else:
                    st_sum = run_b3_backfill_stage(
                        stage=st,
                        gpu_tag=gpu_tag,
                        pending_jobs=pending,
                        loaded_model=loaded_model,
                        provenance=provenance,
                        out_dir=out_dir,
                        device=device,
                        dtype=dtype,
                        budget=budget,
                        max_cells_remaining=rem_cap,
                        synthetic=bool(args.synthetic),
                        allow_smoke=bool(args.allow_smoke),
                        single_anchor_fastpath=bool(args.single_anchor_fastpath),
                    )
                stage_summaries[st] = st_sum
                cells_executed_total += int(st_sum.get("newly_written", 0))
        finally:
            release_model_obj(loaded_model[0])
            _release_cuda_and_gc()
    else:
        for st in inproc_stages:
            stage_summaries[st] = {
                "stage": st,
                "newly_written": 0,
                "remaining_after_call": len(inproc_pending_map[st]),
            }

    overall = {
        "schema_version": SCHEMA_VERSION_R6,
        "timestamp_utc": utc_now_iso(),
        "git_commit": get_git_commit(),
        "gpu_tag": gpu_tag,
        "gpu_name": _resolve_gpu_name(gpu_tag, device),
        "stages_requested": list(stages),
        "cells_executed_this_call": cells_executed_total,
        "budget": budget.to_dict(),
        "stage_summaries": stage_summaries,
    }
    ensure_dir(out_dir)
    write_json(out_dir / f"backfill_session_summary_{gpu_tag}.json", overall)
    return overall


if __name__ == "__main__":
    main()
