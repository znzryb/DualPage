"""Independent adversarial & anti-regression test suite for DualPage Round 5 Ablations (A1-A4).

Owned exclusively by `verifier`. Never duplicates production logic; adversarially challenges:
  1. 3-Guard non-vacuity, white-box telemetry, and authentic (no fake ballast / no OOM) w5 VRAM sizing.
  2. A3a anti-tautology (all 4 HW params actively move boundary; grid straddles crossover on L4/A100/G4).
  3. A4 exact P_phys=128 + genuine Track T2 Frobenius Gram clipping (not duplicate flash_dual_ttt graphs).
  4. A1 5-bucket disjointness, zero-event clean_timing isolation, CUDA Graph capture safety, fail-closed schema.
  5. Colab <540s batch safety (--max-batch-seconds / workload split), resume overhead hydration, NVML ratio order.
  6. plot_r5_figures.py strict disk-only reading (zero hardcoded numbers) & missing-stage label resilience.
"""

from __future__ import annotations

import ast
import inspect
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import pytest
import torch

from dualpage.config import DualPageConfig
from dualpage.manager import DualPageStateManager
from dualpage.qwen3_engine import Qwen3DualPageEngine
from dualpage.serving_engine import ContinuousBatchingDriver, RequestSpec
from r2_utils import load_shared_qwen3
from r4_hw_profiling_and_model import AnchorDualModelParams
from r4_slo_goodput_and_telemetry import build_r4_trace_specs, compute_nvml_overhead_ratio
from run_m3_continuous_serving import _estimate_dualpage_pool_bytes
import plot_r5_figures
import r5_ablations


# ---------------------------------------------------------------------------
# 1. 3-Guard Non-Vacuity, White-Box Telemetry & Authentic VRAM Sizing
# ---------------------------------------------------------------------------


def test_three_guards_independently_flip_and_report_exact_reasons() -> None:
    """Each of the 3 Guards must independently flip promotion decisions with exact reason tags."""
    hp = r5_ablations.get_calibrated_hw_params("a100")
    base_kwargs = dict(
        promotion_policy="cost_aware",
        promo_latency_ms=hp["seed_promo_latency_ms"],
        hw_bw_hbm_gbs=hp["bw_hbm_gbs"],
        hw_bw_l2_gbs=hp["bw_l2_gbs"],
        hw_rho_l2=hp["rho_l2"],
        hw_t_launch_ms=hp["t_launch_ms"],
        hw_num_ttt_layers=6,
    )
    cfg_full = DualPageConfig.qwen3_4b_6layer(**base_kwargs)
    cfg_wo_cross = DualPageConfig.qwen3_4b_6layer(enable_crossover_guard=False, **base_kwargs)
    cfg_wo_vram = DualPageConfig.qwen3_4b_6layer(enable_vram_guard=False, **base_kwargs)
    cfg_wo_amort = DualPageConfig.qwen3_4b_6layer(enable_amortization_guard=False, **base_kwargs)

    # Min chunk (< 1024) always blocked regardless of guards
    dec_min, r_min = cfg_wo_cross.evaluate_cost_aware_decision(512, batch_sharing_anchor=4)
    assert (dec_min, r_min) == (False, "min_chunk")

    # Guard 1 (Crossover) & Fail-Closed Guard 3:
    # (a) 1 chunk (1024) at B_a=4 has saved_ms == 0.0 -> MUST fail closed even when enable_crossover_guard=False!
    s1_zero = cfg_full.estimate_saved_ms_per_step(1024, active_batch=4, g_dual=4, g_primal=4, shared_anchor_groups=1, per_request=True)
    assert s1_zero == 0.0
    assert cfg_full.evaluate_cost_aware_decision(1024, 4, remaining_expected_steps=64, promo_latency_ms=8.0, saved_ms_per_step=s1_zero, vram_util_frac=0.75) == (False, "crossover_guard")
    assert cfg_wo_cross.evaluate_cost_aware_decision(1024, 4, remaining_expected_steps=64, promo_latency_ms=8.0, saved_ms_per_step=s1_zero, vram_util_frac=0.75) == (False, "crossover_guard")
    # (b) 2 chunks (2048 < T*_eff_fp32(4)=2906.7) has positive T1 saved_ms > 0 -> disabling crossover flips to (True, "ok")!
    s1_pos = cfg_full.estimate_saved_ms_per_step(2048, active_batch=4, g_dual=4, g_primal=4, shared_anchor_groups=1, per_request=True)
    assert s1_pos > 0.0
    assert cfg_full.evaluate_cost_aware_decision(2048, 4, remaining_expected_steps=192, promo_latency_ms=8.0, saved_ms_per_step=s1_pos, vram_util_frac=0.75) == (False, "crossover_guard")
    assert cfg_wo_cross.evaluate_cost_aware_decision(2048, 4, remaining_expected_steps=192, promo_latency_ms=8.0, saved_ms_per_step=s1_pos, vram_util_frac=0.75) == (True, "ok")

    # Guard 2 (VRAM): 3 chunks (3072) in [T*_eff(4)=2906.7, T*_bw=4053.3), long gen=192, VRAM >= 0.80
    s2 = cfg_full.estimate_saved_ms_per_step(3072, active_batch=4, g_dual=4, g_primal=4, shared_anchor_groups=1, per_request=True)
    assert s2 > 0.0
    assert cfg_full.evaluate_cost_aware_decision(3072, 4, remaining_expected_steps=192, promo_latency_ms=8.0, saved_ms_per_step=s2, vram_util_frac=0.82) == (False, "vram_guard")
    assert cfg_wo_vram.evaluate_cost_aware_decision(3072, 4, remaining_expected_steps=192, promo_latency_ms=8.0, saved_ms_per_step=s2, vram_util_frac=0.82) == (True, "ok")

    # Guard 3 (Amortization): 4 chunks (4096 >= T*_bw=4053.3, passes Guard 2 even at high VRAM), short gen=12
    s3 = cfg_full.estimate_saved_ms_per_step(4096, active_batch=4, g_dual=4, g_primal=4, shared_anchor_groups=1, per_request=True)
    assert s3 > 0.0
    assert 12 * s3 <= 8.0
    assert cfg_full.evaluate_cost_aware_decision(4096, 4, remaining_expected_steps=12, promo_latency_ms=8.0, saved_ms_per_step=s3, vram_util_frac=0.85) == (False, "amortization_guard")
    assert cfg_wo_amort.evaluate_cost_aware_decision(4096, 4, remaining_expected_steps=12, promo_latency_ms=8.0, saved_ms_per_step=s3, vram_util_frac=0.85) == (True, "ok")

    # Positive control: 4 chunks + long gen=192 passes all 3 guards
    reason_box: Dict[str, Any] = {}
    ok = cfg_full.should_promote_to_primal(
        4096,
        batch_sharing_anchor=4,
        remaining_expected_steps=192,
        promo_latency_ms=8.0,
        saved_ms_per_step=s3,
        vram_util_frac=0.85,
        reason_out=reason_box,
    )
    assert ok is True
    assert reason_box["reason"] == "ok"


def test_driver_whitebox_guard_counters_and_toggling_in_serving() -> None:
    """ContinuousBatchingDriver must record exact per-guard block counts & flip promotions when guards are disabled (Option B v2.1 Track T1 Unified-CG)."""
    device = torch.device("cpu")
    dtype = torch.float32
    model, base_cfg, conv_w, proj_w, _ = load_shared_qwen3(
        "synthetic", device, dtype, synthetic=True, load_ttt_weights=False
    )
    # Option B v2.1 Track T1 Unified-CG tiny geometry (d_model=64, d_ff=128, b_w_int=2, C=16):
    # T*_bw_int = 42.67 tok (2.67 chunks), T*_eff_cg(1) = 0.0, T*_eff_cg(4) = 32.0 tok (2 chunks).
    c = base_cfg.chunk_size  # 16
    hp = {
        "bw_hbm_gbs": 0.005,
        "bw_l2_gbs": 0.05,
        "rho_l2": 0.85,
        "t_launch_ms": 0.2,
        "seed_promo_latency_ms": 40.0,
    }
    p_shared = ("p_shared",)
    p_solo = ("p_solo",)
    p_ids_shared = list(range(10, 10 + 2 * c))
    p_ids_solo = list(range(100, 100 + 2 * c))
    common_prefixes = {p_shared: p_ids_shared, p_solo: p_ids_solo}

    # Requests exercising ALL guards cleanly under Unified-CG Track T1:
    # - req 0..3 sharing p_shared (B_a=4):
    #   * req 0: 1 chunk (16 < T*_eff_cg(4)=32) -> Guard A Crossover (saved_ms == 0)
    #   * req 1: 3 chunks (48 > 32, saved_ms~2.46ms/step), gen=4 -> Guard A Ski-Rental (regret < 40ms)
    #   * req 2: 3 chunks (48 > 32), gen=4 -> Guard A Ski-Rental
    #   * req 3: 5 chunks (80 > 42.67, saved_ms~7.37ms/step), gen=18 -> Positive control (promotes!)
    # - req 4 solo on p_solo (B_a=1, 1 chunk = 16 < T*_bw_int=42.67, saved_ms~2.46ms/step), gen=22:
    #   passes Guard A (regret reaches 40ms around step 17) -> blocked by Guard B1 VRAM at vram=0.85!
    specs = [
        RequestSpec(req_id=0, prefix_key=p_shared, prompt_ids=p_ids_shared + [15] * (1 * c + 2), max_new_tokens=3, arrival_step=0),
        RequestSpec(req_id=1, prefix_key=p_shared, prompt_ids=p_ids_shared + [16] * (3 * c + 2), max_new_tokens=5, arrival_step=0),
        RequestSpec(req_id=2, prefix_key=p_shared, prompt_ids=p_ids_shared + [17] * (3 * c + 2), max_new_tokens=5, arrival_step=0),
        RequestSpec(req_id=3, prefix_key=p_shared, prompt_ids=p_ids_shared + [18] * (5 * c + 2), max_new_tokens=18, arrival_step=0),
        RequestSpec(req_id=4, prefix_key=p_solo, prompt_ids=p_ids_solo + [19] * (1 * c + 2), max_new_tokens=22, arrival_step=0),
    ]

    def _run_pol(en_v: bool, en_a: bool, vram: float = 0.85) -> Dict[str, Any]:
        cfg = DualPageConfig.tiny_test(
            chunk_size=c,
            page_pool_size=96,
            anchor_pool_size=12,
            max_batch_size=8,
            max_pages_per_request=24,
            promotion_policy="cost_aware",
            cost_aware_mode="skirental",
            promo_latency_ms=hp["seed_promo_latency_ms"],
            t_promo_intercept_ms=hp["seed_promo_latency_ms"],
            t_promo_slope_ms_per_chunk=0.0,
            enable_crossover_guard=True,
            enable_vram_guard=en_v,
            enable_pool_fasttrack_guard=False,
            enable_amortization_guard=en_a,
            hw_bw_hbm_gbs=hp["bw_hbm_gbs"],
            hw_bw_l2_gbs=hp["bw_l2_gbs"],
            hw_rho_l2=hp["rho_l2"],
            hw_t_launch_ms=hp["t_launch_ms"],
            hw_num_ttt_layers=2,
        )
        eng = Qwen3DualPageEngine(
            model=model,
            config=cfg,
            conv_w_layers=conv_w,
            proj_w_layers=proj_w,
            backend="dualpage",
            max_kv_len=2 * c + 5 * c + 64,
            device=device,
            dtype=dtype,
            shared_prefix_only=True,
        )
        eng.register_shared_prefix_cache(max_suffix_len=5 * c + 64)
        drv = ContinuousBatchingDriver(
            eng,
            max_concurrency=5,
            promo_latency_ms=hp["seed_promo_latency_ms"],
            t_promo_intercept_ms=hp["seed_promo_latency_ms"],
            t_promo_slope_ms_per_chunk=0.0,
            vram_util_frac=vram,
            use_live_vram_util=False,
            use_calibrated_amortization=True,
            controller_use_cuda_graph_model=True,
            common_prefixes=common_prefixes,
            auto_promote_shared_prefix=True,
            auto_promote_min_prefix_len=8,
            auto_promote_min_fanout=1,
            arrival_mode="logical_step",
        )
        return drv.run(specs)

    res_full = _run_pol(True, True, vram=0.85)
    assert res_full["guard_a_crossover_blocks"] >= 1
    assert res_full["guard_b_vram_blocks"] >= 1
    assert res_full["guard_a_skirental_blocks"] >= 1
    assert res_full["promotions"] >= 1  # positive control
    assert res_full["controller_decision_calls"] >= 4
    assert res_full["controller_total_us_per_step"] >= 0.0
    assert res_full["controller_decision_only_us_per_step"] >= 0.0

    res_wo_vram = _run_pol(False, True, vram=0.85)
    assert res_wo_vram["guard_b_vram_blocks"] == 0
    assert res_wo_vram["promotions"] > res_full["promotions"]

    res_wo_amort = _run_pol(True, False, vram=0.85)
    assert res_wo_amort["guard_a_skirental_blocks"] == 0
    assert res_wo_amort["promotions"] > res_full["promotions"]


def test_w5_guard_stress_no_oom_and_no_fake_ballast_on_l4_a100_g4() -> None:
    """Adversarial VRAM & Guard-activation audit of w5_guard_stress on L4 (22GB), A100 (40GB), G4 (95GB).

    Catches:
      (a) Guaranteed OOM where weights + KV + pool + shared_anchors > 85% of total GPU VRAM on L4/A100.
      (b) Fake empty-page pool ballast (>2x real concurrent chunk demand on G4/A100/L4).
      (c) Silent Guard-3 interference blocking `g1_crossover` under `dp_ca_wo_crossover`.
    """
    cfg = DualPageConfig.qwen3_4b_6layer()
    kv_per_tok = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * cfg.head_dim * 2
    weights_gib = 8.05

    # Inspect actual pool sizing logic used in run_a2_guards
    for gpu, tot_gib, mode in [("l4", 22.03, "smoke"), ("a100", 39.49, "full"), ("g4", 94.97, "full")]:
        specs, prefixes, meta = r5_ablations.build_w5_guard_stress_specs(
            mode=mode, gpu_tag=gpu, seed=42, chunk_size=1024, synthetic=False
        )
        max_conc = int(meta["max_conc"])
        n_pref = len(prefixes)
        prefix_len = int(meta["prefix_len"])
        max_suf = int(meta["max_suffix_len"])
        max_slots = max_conc + n_pref + 2
        actual_chunks = sum(max(0, (len(s.prompt_ids) - prefix_len) // 1024) for s in specs)

        # Check pool pages helper if present, or meta-recommended pool pages
        if hasattr(r5_ablations, "compute_w5_pool_pages"):
            pool_pages = r5_ablations.compute_w5_pool_pages(
                specs, prefix_len=prefix_len, chunk_size=1024, max_conc=max_conc
            )
        elif hasattr(r5_ablations, "compute_vram_targeted_pool_pages"):
            min_pool_pages = max(24, sum(4 for _ in specs) + max_conc * 2 + 8)
            pool_pages = r5_ablations.compute_vram_targeted_pool_pages(
                cfg,
                min_pool_pages=min_pool_pages,
                max_batch_slots=max_slots,
                num_prefixes=n_pref,
                prefix_len=prefix_len,
                max_suffix_len=max_suf,
                total_vram_bytes=int(tot_gib * (1024 ** 3)),
                target_util_frac=0.795,
            )
        else:
            pool_pages = actual_chunks + max_conc + 8

        kv_gib = (
            n_pref * prefix_len
            + max_slots * (max_suf + 32)
            + (prefix_len + max_suf + 64)
        ) * kv_per_tok / (1024.0 ** 3)
        pool_gib = _estimate_dualpage_pool_bytes(cfg, pool_pages, 1024) / (1024.0 ** 3)
        anc_gib = (n_pref * cfg.num_ttt_layers * 2 * cfg.d_ff * cfg.d_model) / (1024.0 ** 3)
        init_gib = weights_gib + kv_gib + pool_gib + anc_gib
        init_frac = init_gib / tot_gib

        # (a) Must NOT exceed 85% of GPU VRAM at init (leaves safe headroom for runtime anchors/activations)
        assert init_frac < 0.85, (
            f"{gpu} w5_guard_stress OOM risk: init_vram={init_gib:.2f} GiB "
            f"({init_frac*100:.1f}% of {tot_gib:.2f} GiB; kv={kv_gib:.2f}, pool={pool_gib:.2f})"
        )

        # (b) Must NOT pad page_pool_size with massive fake empty-page ballast
        max_authentic_pages = int(actual_chunks * 1.8) + max_conc * 2 + 16
        assert pool_pages <= max_authentic_pages, (
            f"{gpu} fake VRAM ballast detected: pool_pages={pool_pages} ({pool_gib:.2f} GiB) "
            f"vs actual_chunks={actual_chunks} (max authentic={max_authentic_pages})"
        )

        # (c) Option B v2.1 fail-closed invariant: when g1_crossover (1024 tok, B_a=4) yields saved == 0.0,
        # Guard 3 MUST fail closed (False, "crossover_guard") even if enable_crossover_guard=False (no fail-open!).
        hp = r5_ablations.get_calibrated_hw_params(gpu)
        cfg_wo_cross = DualPageConfig.qwen3_4b_6layer(
            promotion_policy="cost_aware",
            promo_latency_ms=hp["seed_promo_latency_ms"],
            enable_crossover_guard=False,
            enable_vram_guard=True,
            enable_amortization_guard=True,
            hw_bw_hbm_gbs=hp["bw_hbm_gbs"],
            hw_bw_l2_gbs=hp["bw_l2_gbs"],
            hw_rho_l2=hp["rho_l2"],
            hw_t_launch_ms=hp["t_launch_ms"],
            hw_num_ttt_layers=6,
        )
        g1_spec = specs[0]
        g1_chunks = (len(g1_spec.prompt_ids) - prefix_len) // 1024
        g1_toks = g1_chunks * 1024
        g1_rem = g1_spec.expected_remaining_steps - 1
        saved = cfg_wo_cross.estimate_saved_ms_per_step(
            g1_toks, active_batch=4, g_dual=4, g_primal=4, shared_anchor_groups=1, per_request=True
        )
        dec, reason = cfg_wo_cross.evaluate_cost_aware_decision(
            g1_toks,
            batch_sharing_anchor=4,
            remaining_expected_steps=g1_rem,
            promo_latency_ms=hp["seed_promo_latency_ms"],
            saved_ms_per_step=saved,
            vram_util_frac=0.78,
        )
        assert saved == 0.0
        assert (dec, reason) == (False, "crossover_guard"), (
            f"{gpu} fail-open regression on g1_crossover ({g1_toks} tok, rem={g1_rem}, "
            f"saved={saved:.4f}ms): expected fail-closed (False, 'crossover_guard'), got ({dec}, {reason!r})!"
        )


def test_sharegpt_openloop_offline_fallback_and_multichunk() -> None:
    """sharegpt_guard_openloop must not crash without HF network and must include >=2-chunk suffixes."""
    specs, prefixes, max_suf, src = build_r4_trace_specs(
        "sharegpt",
        num_reqs=32,
        target_qps=1.0,
        prefix_len=2048,
        chunk_size=1024,
        max_conc=8,
        max_suffix_cap=3072,
        max_gen_cap=128,
        n_prefixes=3,
        seed=42,
        synthetic_tiny=False,
        allow_network=False,
    )
    assert len(specs) == 32
    assert len(prefixes) == 3
    assert "fallback" in src or "sharegpt" in src
    # Must contain requests with >= 2048 private suffix tokens so dynamic promotions can actually trigger
    ge_2c = sum(1 for s in specs if (len(s.prompt_ids) - 2048) >= 2048)
    assert ge_2c >= 1, "No requests >= 2 committed chunks in ShareGPT open-loop trace!"


# ---------------------------------------------------------------------------
# 2. A3a Anti-Tautology & Cross-GPU Crossover Straddling
# ---------------------------------------------------------------------------


def test_a3a_non_cancelling_all_four_params_affect_decision_gap() -> None:
    """Perturbing EACH of (bw_hbm, bw_l2, rho_l2, t_launch) must change (t_dual - t_primal) non-trivially."""
    hp = r5_ablations.get_calibrated_hw_params("a100")
    base = AnchorDualModelParams(hp["bw_hbm_gbs"], hp["bw_l2_gbs"], hp["rho_l2"], hp["t_launch_ms"])
    # Partial sharing (g_dual = 2, g_primal = 4) ensures L2 reuse term is non-zero in Dual and zero in Primal
    td0, tp0 = r5_ablations.predict_non_cancelling_layer_ms(base, batch_size=4, context_len=4096, g_dual=2, g_primal=4)
    gap0 = td0 - tp0

    for field in ("bw_hbm_gbs", "bw_l2_gbs", "rho_l2", "t_launch_ms"):
        kwargs = dict(
            bw_hbm_gbs=base.bw_hbm_gbs,
            bw_l2_gbs=base.bw_l2_gbs,
            rho_l2=base.rho_l2,
            t_launch_ms=base.t_launch_ms,
        )
        kwargs[field] = kwargs[field] * 1.20 if field != "rho_l2" else min(0.99, kwargs[field] * 1.20)
        alt = AnchorDualModelParams(**kwargs)
        td1, tp1 = r5_ablations.predict_non_cancelling_layer_ms(alt, batch_size=4, context_len=4096, g_dual=2, g_primal=4)
        gap1 = td1 - tp1
        assert abs(gap1 - gap0) > 1e-6, f"Parameter {field} cancelled out in predict_non_cancelling_layer_ms!"


def test_a3a_actual_grid_straddles_crossover_on_all_three_gpus() -> None:
    """A3a's actual (L, B_a, g_dual) grid must straddle (0.15, 0.85) with non-zero ±20%/±40% regret on L4, A100, G4."""
    # Check using the exact grid builder/helper used by run_a3_noise
    for mode in ("smoke", "full"):
        for gpu in ("l4", "a100", "g4"):
            hp = r5_ablations.get_calibrated_hw_params(gpu)
            params = AnchorDualModelParams(hp["bw_hbm_gbs"], hp["bw_l2_gbs"], hp["rho_l2"], hp["t_launch_ms"])
            if hasattr(r5_ablations, "build_a3a_grid"):
                grid = r5_ablations.build_a3a_grid(mode, synthetic=False)
            else:
                # Mirror current run_a3_noise hardcoded grid to expose non-straddling bug!
                l_grid = (1024, 2048, 3072, 3840, 4096, 5120) if mode == "smoke" else (1024, 2048, 3072, 3584, 3840, 4096, 4352, 5120)
                b_grid = (2, 4, 8) if mode == "smoke" else (2, 4, 8, 16)
                grid = [{"batch_size": b, "context_len": l, "g_dual": 1, "g_primal": b} for b in b_grid for l in l_grid]

            pts = []
            for item in grid:
                td, tp = r5_ablations.predict_non_cancelling_layer_ms(
                    params,
                    batch_size=item["batch_size"],
                    context_len=item["context_len"],
                    g_dual=item["g_dual"],
                    g_primal=item["g_primal"],
                )
                pts.append(
                    {
                        "batch_size": item["batch_size"],
                        "context_len": item["context_len"],
                        "g_dual": item["g_dual"],
                        "g_primal": item["g_primal"],
                        "d_ff": 9728,
                        "d_model": 2560,
                        "dual_actual_ms": td,
                        "primal_actual_ms": tp,
                        "promo_actual_ms": hp["seed_promo_latency_ms"] / 6.0,
                    }
                )
            ev = r5_ablations.evaluate_non_cancelling_noise_sweep(params, pts)
            assert ev["straddles_crossover"] is True, (
                f"A3a {mode}/{gpu} failed straddles_crossover: oracle_dual_frac={ev['oracle_dual_frac']} "
                f"(must be strictly in (0.15, 0.85)!)"
            )
            row_40 = [r for r in ev["noise_sweep"] if abs(r["noise_pct"] - 40.0) < 1e-6][0]
            assert row_40["mean_tpot_regret_pct"] > 0.0, f"A3a {mode}/{gpu} has 0.0% regret at ±40% noise!"
            assert row_40["decision_accuracy_pct"] < 100.0, f"A3a {mode}/{gpu} has tautological 100% acc at ±40%!"


# ---------------------------------------------------------------------------
# 3. A4 Exact P_phys=128 + Real Track T2 Gram Clipping
# ---------------------------------------------------------------------------


def test_a4_exact_page_size_128_and_real_t2_gram_clip() -> None:
    """Verify A4 uses P_phys=128, real amortized formula, and genuine Track T2 Gram clipping."""
    # Exact amortized formula
    assert math.isclose(r5_ablations.compute_a4_amortized_t2_ms(0.40, 2.40, chunk_size=1024), (1023 * 0.40 + 2.40) / 1024.0, rel_tol=1e-9)

    # Verify source of run_a4_stage3_fix sets p_phys = 128 for both smoke and full (never 256!)
    a4_src = inspect.getsource(r5_ablations.run_a4_stage3_fix)
    assert "4096, 128" in a4_src and "8192, 128" in a4_src
    assert 'track="T2"' in a4_src
    assert "boundary_commit_in_graph=boundary" in a4_src or "boundary_commit_in_graph=True" in a4_src

    # Empirically verify _build_single_layer_manager itself runs cleanly (no missing mgr.prefill!)
    # and genuinely clips eta below ttt_lr at chunk boundary when Gram norm is large!
    mgr, z_b, t_b, slot_t = r5_ablations._build_single_layer_manager(
        batch_size=2,
        context_len=16,
        chunk_size=16,
        physical_page_size=4,
        d_ff=128,
        d_model=64,
        track="T2",
        device=torch.device("cpu"),
    )
    assert mgr.config.effective_physical_page_size == 4
    assert mgr.config.track == "T2"
    assert mgr.page_pool.num_committed_pages[slot_t[0].item()].item() == 4
    # Force boundary commit with high-magnitude tokens to verify real T2 Frobenius Gram clipping
    mgr.config.clip_norm = 1e-3
    mgr.page_pool.chunk_pos[slot_t.to(torch.long)] = 15
    mgr.decode_layer_step(0, z_b * 100.0, t_b * 100.0, slot_t, single_anchor_id=0, advance_state=False)
    mgr.finish_decode_step(slot_t, in_cuda_graph=True, boundary_commit_in_graph=True)
    # Second committed chunk (subpages 4..7) must have eta clipped strictly below ttt_lr=3.0
    m0 = mgr._get_meta(0)
    committed_eta = float(mgr.page_pool.eta_pages[0, m0.assigned_pages[4]].item())
    assert 0.0 < committed_eta < mgr.config.ttt_lr, f"Expected T2 Gram clipping eta < {mgr.config.ttt_lr}, got {committed_eta}"


# ---------------------------------------------------------------------------
# 4. A1 Breakdown Disjointness, clean_timing Isolation & Fail-Closed Schema
# ---------------------------------------------------------------------------


def test_a1_breakdown_disjointness_and_zero_overhead_when_off() -> None:
    """profile_breakdown=False must allocate zero events; True must yield 5 strictly disjoint buckets; capture skips events."""
    device = torch.device("cpu")
    dtype = torch.float32
    model, base_cfg, conv_w, proj_w, _ = load_shared_qwen3(
        "synthetic", device, dtype, synthetic=True, load_ttt_weights=False
    )
    eng = Qwen3DualPageEngine(
        model=model,
        config=base_cfg,
        conv_w_layers=conv_w,
        proj_w_layers=proj_w,
        backend="dualpage",
        max_kv_len=128,
        device=device,
        dtype=dtype,
        profile_breakdown=False,
    )
    eng.register_request(0)
    eng.prefill(torch.randint(10, 50, (base_cfg.chunk_size,)), req_id=0, force_materialize_anchor=False)
    tok = torch.tensor([12], dtype=torch.long)

    # 1) Off by default -> zero events, 0 recorded steps
    eng.decode_step(tok, [0], use_cuda_graph=False)
    assert eng._breakdown_events is None
    st_off = eng.get_breakdown_stats()
    assert st_off["enabled"] is False
    assert st_off["steps"] == 0

    # 2) On -> 5 strictly disjoint regions summing exactly to gpu_total_ms
    eng.set_profile_breakdown(True)
    eng.reset_breakdown_stats()
    for _ in range(3):
        eng.decode_step(tok, [0], use_cuda_graph=False)
    st_on = eng.get_breakdown_stats()
    assert st_on["enabled"] is True
    assert st_on["steps"] == 3
    part_sum = (
        st_on["attention_ms"]
        + st_on["base_mlp_ms"]
        + st_on["flash_dual_ttt_ms"]
        + st_on["embed_norm_lmhead_ms"]
    )
    assert math.isclose(part_sum, st_on["gpu_total_ms"], rel_tol=1e-4, abs_tol=1e-4)
    assert math.isclose(
        st_on["host_python_dispatch_ms"],
        max(0.0, st_on["wall_total_ms"] - st_on["gpu_total_ms"]),
        rel_tol=1e-4,
        abs_tol=1e-4,
    )
    assert st_on["attention_ms"] > 0.0
    assert st_on["base_mlp_ms"] > 0.0
    assert st_on["flash_dual_ttt_ms"] > 0.0
    assert st_on["embed_norm_lmhead_ms"] > 0.0

    # 3) Guard against CUDA Graph capture: in_cuda_graph=True must NOT record breakdown steps!
    eng.reset_breakdown_stats()
    slots = torch.tensor([eng._get_slot(0)], dtype=torch.int32)
    eng._decode_forward_core(tok, slots, in_cuda_graph=True)
    assert eng.get_breakdown_stats()["steps"] == 0, "Breakdown recorded events during in_cuda_graph=True!"


def test_r5_schema_measurement_mode_enforcement() -> None:
    """make_r5_record must enforce valid measurement_mode and fail closed on unknown modes."""
    with pytest.raises(ValueError, match="measurement_mode"):
        r5_ablations.make_r5_record(
            part="a1_breakdown",
            record_key="bad",
            gpu_tag="l4",
            mode="smoke",
            measurement_mode="fake_mode",
            status="collected",
            payload={},
        )


# ---------------------------------------------------------------------------
# 5. Colab <540s Batch Safety, NVML Ratio Order & Resume Hydration
# ---------------------------------------------------------------------------


def test_nvml_overhead_ratio_argument_order_not_swapped() -> None:
    """compute_nvml_overhead_ratio(clean, hw) returns hw/clean; r5_ablations.py MUST pass clean first!"""
    assert compute_nvml_overhead_ratio(100.0, 105.0) == 1.05
    src = Path(r5_ablations.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "compute_nvml_overhead_ratio":
            calls.append((node.lineno, ast.unparse(node)))
    assert len(calls) >= 2, "Expected compute_nvml_overhead_ratio calls in r5_ablations.py"
    for lineno, call_str in calls:
        # First argument must be clean reference (cw / ct / clean_*), NOT res_hw[...]!
        first_arg = call_str.split("(", 1)[1].split(",", 1)[0].strip()
        assert "res_hw" not in first_arg and "hw_" not in first_arg, (
            f"Swapped compute_nvml_overhead_ratio args at L{lineno}: {call_str} "
            f"(must pass clean_value FIRST, hw_value SECOND!)"
        )


def test_colab_batch_budget_cli_and_resume_preserves_overhead_refs(tmp_path: Path) -> None:
    """r5_ablations.py must support <540s batch budgeting and preserve overhead ratios across resume."""
    # 1) CLI must expose --max-batch-seconds for safe <540s Colab chunking
    args = r5_ablations.parse_args(["--part", "a2_guards", "--mode", "smoke", "--max-batch-seconds", "420"])
    assert float(args.max_batch_seconds) == 420.0

    # 2) Run synthetic A1 completely, then delete ONLY eager_profile record and resume ->
    #    profile_overhead_ratio must NOT become None (must hydrate eager_clean_wall_ms from disk)!
    out_dir = tmp_path / "r5_resume_test"
    r5_ablations.main(["--part", "a1_breakdown", "--mode", "smoke", "--gpu-tag", "l4", "--synthetic", "--out-dir", str(out_dir)])
    rec_path = out_dir / "a1_breakdown" / "r5_a1_records.jsonl"
    rows = [json.loads(l) for l in rec_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert any(r["record_key"].endswith("_eager_profile") and r["profile_overhead_ratio"] is not None for r in rows)

    # Remove all *_eager_profile records to simulate mid-run timeout right after *_eager_clean completed
    kept = [r for r in rows if not r["record_key"].endswith("_eager_profile")]
    rec_path.write_text("\n".join(json.dumps(r) for r in kept) + "\n", encoding="utf-8")

    # Resume
    r5_ablations.main(["--part", "a1_breakdown", "--mode", "smoke", "--gpu-tag", "l4", "--synthetic", "--out-dir", str(out_dir)])
    rows_after = [json.loads(l) for l in rec_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    resumed_profs = [r for r in rows_after if r["record_key"].endswith("_eager_profile")]
    assert len(resumed_profs) >= 1
    for r in resumed_profs:
        assert r["clean_wall_ms_ref"] > 0.0, f"Resume lost clean_wall_ms_ref on {r['record_key']}"
        assert r["profile_overhead_ratio"] is not None, f"Resume lost profile_overhead_ratio on {r['record_key']}"


def test_gpu_only_helper_contracts_no_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    """Catch GPU-only API mismatches before spending Colab CU:
      - `_warmup_engine_for_serving` requires prefix_len, chunk_size, max_conc, max_suffix_len, device.
      - `_try_lock_clocks` must unpack `_run_subprocess` dict (NOT 3-tuple) and call `parse_clock_lock_result(stdout, stderr, rc)`.
      - `_run_serving_policy_once` must read `nvml_mon.samples` after `nvml_mon.stop()` (which returns None).
    """
    src = Path(r5_ablations.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)

    # 1) All calls to _warmup_engine_for_serving must pass all 5 required keyword args
    req_kw = {"prefix_len", "chunk_size", "max_conc", "max_suffix_len", "device"}
    warm_calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_warmup_engine_for_serving"
    ]
    assert len(warm_calls) >= 1
    for node in warm_calls:
        kw_names = {kw.arg for kw in node.keywords if kw.arg is not None}
        missing = req_kw - kw_names
        assert not missing, f"_warmup_engine_for_serving at L{node.lineno} missing required kwargs: {sorted(missing)}"

    # 2) _try_lock_clocks must work cleanly with _run_subprocess's real dict return schema
    def _fake_subproc(cmd: Any, **kwargs: Any) -> Dict[str, Any]:
        if "--query-gpu=clocks.max.sm" in cmd:
            return {"cmd": cmd, "returncode": 0, "stdout": "1410\n", "stderr": "", "elapsed_sec": 0.01, "timed_out": False}
        return {"cmd": cmd, "returncode": 0, "stdout": "GPU clocks set to 1410", "stderr": "", "elapsed_sec": 0.01, "timed_out": False}

    monkeypatch.setattr(r5_ablations, "_run_subprocess", _fake_subproc)
    clk = r5_ablations._try_lock_clocks()
    assert clk.get("locked") is True or clk.get("permitted") is True
    assert clk.get("target_sm_mhz") == 1410

    # 3) _run_serving_policy_once must NEVER do `samples = nvml_mon.stop()` (stop() returns None!)
    rso_src = inspect.getsource(r5_ablations._run_serving_policy_once)
    assert "= nvml_mon.stop()" not in rso_src, "NVMLTimelineMonitor.stop() returns None; read nvml_mon.samples instead!"
    assert "nvml_mon.samples" in rso_src, "_run_serving_policy_once must pass nvml_mon.samples to integrate_nvml_energy_j!"


# ---------------------------------------------------------------------------
# 6. plot_r5_figures.py Strict Disk-Only Audit & Missing-Stage Resilience
# ---------------------------------------------------------------------------


def test_plot_r5_figures_disk_only_and_zero_hardcoded_numbers(tmp_path: Path) -> None:
    """plot_r5_figures.py must render empty panels with 0 bars on empty dirs and match disk JSON verbatim."""
    # 1) Empty root -> zero fabricated bars/policies
    empty_out = tmp_path / "figs_empty"
    s_empty = plot_r5_figures.generate_all_r5_figures(tmp_path / "does_not_exist", empty_out)
    assert s_empty["gpus_found"] == []
    assert s_empty["a1"]["plotted_bars"] == 0
    assert s_empty["a2"]["plotted_policies"] == 0
    assert s_empty["a3"]["plotted"] is False
    assert s_empty["a4"]["plotted"] is False

    # 2) Full synthetic run -> all figures generated and values match disk JSONL verbatim
    r5_dir = tmp_path / "r5_syn"
    r5_ablations.main(["--part", "all", "--mode", "smoke", "--gpu-tag", "l4", "--synthetic", "--out-dir", str(r5_dir)])
    fig_dir = tmp_path / "figs_syn"
    s_syn = plot_r5_figures.generate_all_r5_figures(r5_dir, fig_dir)

    for fname in (
        "fig10_r5_ablations_3panel.pdf",
        "fig10_r5_ablations_3panel.png",
        "r5_a1_breakdown.png",
        "r5_a2_guards.png",
        "r5_a3_noise.png",
        "r5_a4_ladder.png",
        "r5_plot_summary.json",
    ):
        p = fig_dir / fname
        assert p.is_file() and p.stat().st_size > 1000, f"Missing or empty figure artifact: {p}"

    # Verify every JSONL record emitted by synthetic run has valid measurement_mode
    for jp in r5_dir.rglob("*.jsonl"):
        for line in jp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            assert rec["measurement_mode"] in r5_ablations.VALID_MEASUREMENT_MODES_R5

    assert s_syn["a1"]["plotted_bars"] >= 1
    assert len(s_syn["a2"]["policies"]) >= 5
    assert s_syn["a3"]["oracle_dual_frac"] is not None


# ---------------------------------------------------------------------------
# 7. Pre-A100 L4-Gate Regression Assertions (#21/#22/#23)
# ---------------------------------------------------------------------------


def _make_unified_cupti_pair(
    *,
    batch_size: int = 8,
    context_len: int = 4096,
    num_groups: int = 1,
    eag_clean: float = 84.30,
    cg_clean: float = 21.66,
    eag_buckets: Dict[str, float] | None = None,
    cg_buckets: Dict[str, float] | None = None,
) -> List[Dict[str, Any]]:
    """Build a realistic paired (eager, cuda_graph) unified CUPTI record fixture."""
    eb = dict(
        eag_buckets
        or {
            "attention_ms": 5.30,
            "base_mlp_ms": 11.50,
            "flash_dual_ttt_ms": 2.25,
            "embed_norm_lmhead_ms": 2.60,
            "other_gpu_ms": 0.0,
        }
    )
    cb = dict(
        cg_buckets
        or {
            "attention_ms": 5.22,
            "base_mlp_ms": 11.48,
            "flash_dual_ttt_ms": 2.24,
            "embed_norm_lmhead_ms": 2.60,
            "other_gpu_ms": 0.0,
        }
    )
    out: List[Dict[str, Any]] = []
    for em, clean_ref, bkts in (("eager", eag_clean, eb), ("cuda_graph", cg_clean, cb)):
        gpu_tot = sum(bkts.values())
        residual = clean_ref - gpu_tot
        host = max(0.0, residual)
        wall = gpu_tot + host
        out.append(
            {
                "part": "a1_breakdown",
                "record_key": f"a1_B{batch_size}_L{context_len}_G{num_groups}_{em}_profile",
                "measurement_mode": r5_ablations.MEASUREMENT_MODE_COMPONENT_PROFILE,
                "status": r5_ablations.STATUS_COLLECTED,
                "batch_size": batch_size,
                "context_len": context_len,
                "num_groups": num_groups,
                "exec_mode": em,
                "profiler_backend": r5_ablations.A1_PROFILER_BACKEND_CUDA,
                "bucket_taxonomy": r5_ablations.A1_BUCKET_TAXONOMY_CUDA,
                "bar_height_basis": r5_ablations.A1_BAR_HEIGHT_BASIS_CUDA,
                "clean_wall_ms_ref": clean_ref,
                "gpu_total_ms": round(gpu_tot, 6),
                "profile_vs_clean_residual_ms": round(residual, 6),
                "host_python_dispatch_ms": round(host, 6),
                "wall_total_ms": round(wall, 6),
                "raw_profile_wall_ms": round(wall * 1.8, 6),
                "overhead_vs_clean_ratio": 1.8,
                **bkts,
            }
        )
    return out


def test_a1_cupti_kernel_bucket_precedence_and_unified_wiring() -> None:
    """Verify cupti_kernel_regex_v2 precedence (incl. splitKreduce & fmha_cutlassF) and unified Eag+CG wiring."""
    expected = [
        # FlashDualTTT
        ("_flash_dual_ttt_split_kernel", "flash_dual_ttt"),
        # Attention core MUST beat generic cutlass/reduce_kernel
        ("_flash_decode_prefix_split_kernel", "attention"),
        ("_flash_decode_prefix_suffix_reduce_kernel", "attention"),
        (
            "fmha_cutlassF_bf16_aligned_64x128_rf_sm80(PyTorchMemEffAttention::AttentionKernel<cutlass::bfloat16_t>)",
            "attention",
        ),
        # GEMM / cuBLAS / CUTLASS MUST beat generic reduce_kernel (fixes G4 splitKreduce bug!)
        (
            "void cublasLt::splitKreduce_kernel<32, 16, int, float, __nv_bfloat16, float, __nv_bfloat16, false>",
            "base_mlp",
        ),
        (
            "void cublasLt::splitKreduce_kernel<32, 16, int, __nv_bfloat16, __nv_bfloat16, float>",
            "base_mlp",
        ),
        ("internal::gemvx::kernel<int, int, __nv_bfloat16>", "base_mlp"),
        ("ampere_bf16_s16816gemm_bf16_128x64_ldg8_f2f_stages_64x4_tn", "base_mlp"),
        ("void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_tn_align8>", "base_mlp"),
        ("_paged_anchor_bf16_readout_kernel", "base_mlp"),
        # Norm / RoPE / Embed / Index / Copy
        ("void at::native::vectorized_elementwise_kernel<4, at::native::rsqrt_kernel_cuda>", "embed_norm_lmhead"),
        ("void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float, at::native::MeanOps<float>>>", "embed_norm_lmhead"),
        ("void at::native::indexSelectSmallIndex<c10::BFloat16, long>", "embed_norm_lmhead"),
        ("void at::native::vectorized_gather_kernel<16, long>", "embed_norm_lmhead"),
        ("void at::native::index_elementwise_kernel<128, 4, at::native::gpu_index_kernel<at::native::index_put_kernel_impl>>", "embed_norm_lmhead"),
        ("void at::native::(anonymous namespace)::CatArrayBatchedCopy<OpaqueType<2u>>", "embed_norm_lmhead"),
        ("void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda>", "embed_norm_lmhead"),
        ("void at::native::vectorized_elementwise_kernel<4, at::native::bfloat16_copy_kernel_cuda>", "embed_norm_lmhead"),
    ]
    for kname, exp_bucket in expected:
        assert r5_ablations.classify_cuda_kernel_bucket(kname) == exp_bucket, f"Misclassified {kname!r}"

    a1_src = inspect.getsource(r5_ablations.run_a1_breakdown)
    assert "b * 4 + 12" in a1_src, "A1 pool_pages must keep b * 4 + 12 headroom for B>=8 CUDA Graph capture!"
    a1_literals = {
        node.value
        for node in ast.walk(ast.parse(a1_src))
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    assert "cuda_events_5bucket" not in a1_literals, (
        "Legacy 'cuda_events_5bucket' string literal must not appear in run_a1_breakdown!"
    )
    assert a1_src.count("_profile_cuda_step_with_torch_profiler(") >= 2, (
        "Both Eager and CUDA Graph CUDA branches must call the unified _profile_cuda_step_with_torch_profiler helper!"
    )

    step_src = inspect.getsource(r5_ablations._profile_cuda_step_with_torch_profiler)
    assert "ref_clean_ms - gpu_total_ms" in step_src
    assert "profile_vs_clean_residual_ms" in step_src


def test_a1_cross_mode_invariants_accepts_unified_and_rejects_mutations() -> None:
    """Adversarial mutation test for validate_a1_cross_mode_invariants (blocks INC-029 failure modes)."""
    # 1) Realistic unified CUPTI pair must pass strictly
    good = _make_unified_cupti_pair()
    res_good = r5_ablations.validate_a1_cross_mode_invariants(good, require_cuda_pairs=True)
    assert res_good["passed"] is True, f"Valid unified CUPTI pair rejected: {res_good}"
    assert res_good["num_pairs_checked"] == 1
    assert res_good["num_cupti_rows_checked"] == 2

    # 2) Legacy cuda_events_5bucket + swallowed host bubble must fail
    legacy = _make_unified_cupti_pair()
    legacy[0]["profiler_backend"] = "cuda_events_5bucket"
    legacy[0]["host_python_dispatch_ms"] = 0.04
    res_legacy = r5_ablations.validate_a1_cross_mode_invariants(legacy)
    assert res_legacy["passed"] is False
    joined_legacy = "\n".join(res_legacy["violations"])
    assert "forbidden_legacy_profiler" in joined_legacy
    assert "profiler_backend_mismatch" in joined_legacy
    assert "eager_host_dispatch_swallowed" in joined_legacy

    # 3) Host dispatch inversion: host(CG) > host(Eag) + 0.5 (G4 INC-029 signature)
    inv = _make_unified_cupti_pair(eag_clean=23.02, cg_clean=16.86)
    inv[0]["host_python_dispatch_ms"] = 0.017
    inv[1]["host_python_dispatch_ms"] = 1.120
    res_inv = r5_ablations.validate_a1_cross_mode_invariants(inv)
    assert res_inv["passed"] is False
    assert any("host_dispatch_inversion" in v for v in res_inv["violations"])

    # 4) GPU bucket inflation under CG: mlp(CG) >> mlp(Eag) and other_gpu(CG) >> other_gpu(Eag)
    infl = _make_unified_cupti_pair(
        eag_buckets={"attention_ms": 5.3, "base_mlp_ms": 5.29, "flash_dual_ttt_ms": 1.5, "embed_norm_lmhead_ms": 2.0, "other_gpu_ms": 0.0},
        cg_buckets={"attention_ms": 5.2, "base_mlp_ms": 9.13, "flash_dual_ttt_ms": 1.45, "embed_norm_lmhead_ms": 1.5, "other_gpu_ms": 1.2},
    )
    res_infl = r5_ablations.validate_a1_cross_mode_invariants(infl)
    assert res_infl["passed"] is False
    assert any("gpu_bucket_inflation(base_mlp_ms)" in v for v in res_infl["violations"])
    assert any("gpu_bucket_inflation(other_gpu_ms)" in v for v in res_infl["violations"])

    # 5) Taxonomy & bar_height_basis mismatch must fail
    tax_bad = _make_unified_cupti_pair()
    tax_bad[0]["bucket_taxonomy"] = "region_v1"
    tax_bad[0]["bar_height_basis"] = "profile_wall_ms"
    res_tax = r5_ablations.validate_a1_cross_mode_invariants(tax_bad)
    assert res_tax["passed"] is False
    assert any("bucket_taxonomy_mismatch" in v for v in res_tax["violations"])
    assert any("bar_height_basis_mismatch" in v for v in res_tax["violations"])

    # 6) Negative residual exceeding -5% - 0.5 ms must fail
    neg = _make_unified_cupti_pair(cg_clean=20.0)
    neg[1]["gpu_total_ms"] = 22.0
    neg[1]["profile_vs_clean_residual_ms"] = -2.0
    res_neg = r5_ablations.validate_a1_cross_mode_invariants(neg)
    assert res_neg["passed"] is False
    assert any("cupti_exceeds_clean_wall" in v for v in res_neg["violations"])

    # 7) Anti-vacuous-pass on CUDA: empty records or non-collected profile must fail when require_cuda_pairs=True
    res_empty = r5_ablations.validate_a1_cross_mode_invariants([], require_cuda_pairs=True)
    assert res_empty["passed"] is False
    assert any("zero_cuda_pairs_checked" in v for v in res_empty["violations"])

    not_col = _make_unified_cupti_pair()
    not_col[1]["status"] = r5_ablations.STATUS_NOT_COLLECTED
    not_col[1]["error_code"] = "ZERO_CUDA_KERNELS_RECORDED"
    res_nc = r5_ablations.validate_a1_cross_mode_invariants(not_col, require_cuda_pairs=True)
    assert res_nc["passed"] is False
    assert any("non_collected_profile" in v for v in res_nc["violations"])
    assert any("zero_cuda_pairs_checked" in v for v in res_nc["violations"])


def test_plot_a1_fail_closed_homogeneity_gate_and_honest_labels(tmp_path: Path) -> None:
    """Verify plot_r5_figures.py enforces fail-closed homogeneity, honest labels, and renders tall Eager caps cleanly."""
    labels_by_key = {k: lbl for k, lbl, _ in plot_r5_figures.BUCKET_STYLE}
    assert labels_by_key["attention_ms"] == "Attn Core (SDPA/Flash)"
    assert labels_by_key["base_mlp_ms"] == "Linear GEMM + MLP"
    assert labels_by_key["flash_dual_ttt_ms"] == "FlashDualTTT (Ours)"
    assert labels_by_key["embed_norm_lmhead_ms"] == "Norm / RoPE / Embed"
    assert labels_by_key["host_python_dispatch_ms"] == "Host Launch / Bubble"

    good = _make_unified_cupti_pair()
    prov = plot_r5_figures.validate_a1_plot_records(good)
    assert prov == {
        "profiler_backend": r5_ablations.A1_PROFILER_BACKEND_CUDA,
        "bucket_taxonomy": r5_ablations.A1_BUCKET_TAXONOMY_CUDA,
        "bar_height_basis": r5_ablations.A1_BAR_HEIGHT_BASIS_CUDA,
    }

    # Forbidden legacy backend
    bad_legacy = _make_unified_cupti_pair()
    bad_legacy[0]["profiler_backend"] = "cuda_events_5bucket"
    with pytest.raises(ValueError, match="forbidden legacy profiler_backend"):
        plot_r5_figures.validate_a1_plot_records(bad_legacy)

    # Missing taxonomy / basis
    bad_missing = _make_unified_cupti_pair()
    bad_missing[0].pop("bucket_taxonomy")
    with pytest.raises(ValueError, match="missing bucket_taxonomy"):
        plot_r5_figures.validate_a1_plot_records(bad_missing)

    # Mixed profiler_backend
    bad_mix_pb = _make_unified_cupti_pair()
    bad_mix_pb[0]["profiler_backend"] = "cpu_perf_counter"
    with pytest.raises(ValueError, match="mixed profiler_backend"):
        plot_r5_figures.validate_a1_plot_records(bad_mix_pb)

    # Mixed bucket_taxonomy
    bad_mix_tax = _make_unified_cupti_pair()
    bad_mix_tax[0]["bucket_taxonomy"] = "legacy_v1"
    with pytest.raises(ValueError, match="mixed bucket_taxonomy"):
        plot_r5_figures.validate_a1_plot_records(bad_mix_tax)

    # Mixed bar_height_basis
    bad_mix_bhb = _make_unified_cupti_pair()
    bad_mix_bhb[0]["bar_height_basis"] = "raw_profile_wall"
    with pytest.raises(ValueError, match="mixed bar_height_basis"):
        plot_r5_figures.validate_a1_plot_records(bad_mix_bhb)

    # End-to-end figure generation on realistic unified CUPTI A100+G4 fixture (with tall ~62 ms grey Eager cap)
    r5_root = tmp_path / "r5_unified"
    for gpu, eag_c, cg_c in (("a100", 84.30, 21.66), ("g4", 23.02, 16.86)):
        d = r5_root / gpu / "a1_breakdown"
        d.mkdir(parents=True, exist_ok=True)
        rows = _make_unified_cupti_pair(batch_size=8, context_len=4096, num_groups=1, eag_clean=eag_c, cg_clean=cg_c)
        rows.extend(_make_unified_cupti_pair(batch_size=32, context_len=8192, num_groups=1, eag_clean=eag_c + 20.0, cg_clean=cg_c + 22.0))
        (d / "r5_a1_records.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    out_figs = tmp_path / "out_figs"
    summary = plot_r5_figures.generate_all_r5_figures(r5_root, out_figs)
    assert summary["a1"]["plotted_bars"] == 6
    assert summary["a1"]["profiler_backend"] == r5_ablations.A1_PROFILER_BACKEND_CUDA
    assert summary["a1"]["bucket_taxonomy"] == r5_ablations.A1_BUCKET_TAXONOMY_CUDA
    assert summary["a1"]["bar_height_basis"] == r5_ablations.A1_BAR_HEIGHT_BASIS_CUDA
    assert (out_figs / "fig10_r5_ablations_3panel.png").stat().st_size > 1000
    assert (out_figs / "r5_a1_breakdown.png").stat().st_size > 1000

    # Mixing a legacy cuda_events_5bucket row into disk JSONL must fail closed during plotting
    g4_path = r5_root / "g4" / "a1_breakdown" / "r5_a1_records.jsonl"
    g4_rows = [json.loads(l) for l in g4_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    g4_rows[0]["profiler_backend"] = "cuda_events_5bucket"
    g4_path.write_text("\n".join(json.dumps(r) for r in g4_rows) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="forbidden legacy profiler_backend"):
        plot_r5_figures.generate_all_r5_figures(r5_root, tmp_path / "out_figs_bad")


def test_a1_max_configs_batching_resume_and_strict_qc_exit(tmp_path: Path) -> None:
    """Verify --a1-max-configs + --resume advances cleanly and --strict-a1-qc exits non-zero on violation."""
    out_dir = tmp_path / "r5_batch"

    # Batch 1: first 2 configs (CPU synthetic -> 2 eager + 2 NO_CUDA_DEVICE cuda_graph = 4 rows/cfg -> 8 rows)
    r5_ablations.main(
        [
            "--part", "a1_breakdown",
            "--mode", "smoke",
            "--gpu-tag", "l4",
            "--synthetic",
            "--no-resume",
            "--a1-max-configs", "2",
            "--strict-a1-qc",
            "--out-dir", str(out_dir),
        ]
    )
    rec_path = out_dir / "a1_breakdown" / "r5_a1_records.jsonl"
    sum_path = out_dir / "a1_breakdown" / "r5_a1_summary.json"
    rows1 = [json.loads(l) for l in rec_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows1) == 8, f"Expected 8 rows after Batch 1 (--a1-max-configs 2), got {len(rows1)}"
    assert sum(1 for r in rows1 if r["status"] == r5_ablations.STATUS_COLLECTED) == 4
    assert json.loads(sum_path.read_text(encoding="utf-8"))["cross_mode_qc_passed"] is True

    # Batch 2: --resume --a1-max-configs 2 must advance to 4 configs (16 rows), NOT recount Batch 1
    r5_ablations.main(
        [
            "--part", "a1_breakdown",
            "--mode", "smoke",
            "--gpu-tag", "l4",
            "--synthetic",
            "--resume",
            "--a1-max-configs", "2",
            "--strict-a1-qc",
            "--out-dir", str(out_dir),
        ]
    )
    rows2 = [json.loads(l) for l in rec_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows2) == 16, f"Expected 16 rows after Batch 2 (--resume --a1-max-configs 2), got {len(rows2)}"
    assert sum(1 for r in rows2 if r["status"] == r5_ablations.STATUS_COLLECTED) == 8

    # Batch 3: --resume without limit finishes all 6 synthetic configs (24 rows)
    r5_ablations.main(
        [
            "--part", "a1_breakdown",
            "--mode", "smoke",
            "--gpu-tag", "l4",
            "--synthetic",
            "--resume",
            "--strict-a1-qc",
            "--out-dir", str(out_dir),
        ]
    )
    rows3 = [json.loads(l) for l in rec_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows3) == 24, f"Expected 24 rows after completing all 6 synthetic configs, got {len(rows3)}"
    assert sum(1 for r in rows3 if r["status"] == r5_ablations.STATUS_COLLECTED) == 12

    # Poison JSONL with legacy cuda_events_5bucket -> --strict-a1-qc must exit with code 2
    poisoned = dict(rows3[1])
    poisoned["record_key"] = "a1_B99_L4096_G1_eager_profile"
    poisoned["batch_size"] = 99
    poisoned["profiler_backend"] = "cuda_events_5bucket"
    with open(rec_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(poisoned) + "\n")

    with pytest.raises(SystemExit) as exc_info:
        r5_ablations.main(
            [
                "--part", "a1_breakdown",
                "--mode", "smoke",
                "--gpu-tag", "l4",
                "--synthetic",
                "--resume",
                "--strict-a1-qc",
                "--out-dir", str(out_dir),
            ]
        )
    assert exc_info.value.code == 2
    s_bad = json.loads(sum_path.read_text(encoding="utf-8"))
    assert s_bad["cross_mode_qc_passed"] is False
    assert any("forbidden_legacy_profiler" in v for v in s_bad["cross_mode_qc_violations"])



def test_a3a_bf16_tc_promo_and_lrem_64_256() -> None:
    """Verify _measure_1layer_promo_ms matches manager.py BF16 TC torch.mm and run_a3_noise uses l_rem=(64, 256)."""
    psrc = inspect.getsource(r5_ablations._measure_1layer_promo_ms)
    assert "torch.mm(y_cat, proj_w)" in psrc
    assert "y_c[ci].float()" not in psrc
    a3_src = inspect.getsource(r5_ablations.run_a3_noise)
    assert "l_rem_values=(64, 256)" in a3_src


def test_a4_s3_apples_to_apples_kernel_graph_plus_amort_t2_delta() -> None:
    """Verify A4 Stage 3 measures apples-to-apples kernel graph + amortized T2 Gram-clip delta alongside full-layer T1/T2 table."""
    a4_src = inspect.getsource(r5_ablations.run_a4_stage3_fix)
    assert "s3_kernel_graph_ms" in a4_src
    assert "t2_clip_amort_delta_ms" in a4_src
    assert "a4_t1_vs_1graph_t2_vs_2graph_t2" in a4_src


def test_a2_sharegpt_long_specs_ge25pct_multichunk() -> None:
    """Verify build_r5_sharegpt_long_specs produces >=25% >=1-chunk suffixes and >=4 >=2-chunk suffixes."""
    specs, prefixes, max_suf, src = r5_ablations.build_r5_sharegpt_long_specs(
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
        allow_network=False,
    )
    assert len(specs) == 64
    assert len(prefixes) == 4
    sufs = [len(s.prompt_ids) - 4096 for s in specs]
    ge_1c = sum(x >= 1024 for x in sufs)
    ge_2c = sum(x >= 2048 for x in sufs)
    assert ge_1c >= 16, f"Expected >=25% (>=16/64) multi-chunk requests, got {ge_1c}/64"
    assert ge_2c >= 4, f"Expected >=4 >=2-chunk requests for Fixed-K2/dp_ca separation, got {ge_2c}/64"

