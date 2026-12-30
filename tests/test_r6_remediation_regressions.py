"""Round 6 Option B v2.1 Remediation — Independent Adversarial Regression Suite (G0).

Owned exclusively by independent verifier `audit-ctrl` (strict 4-role isolation).
Never modifies `src/` or `experiments/`. Tests run on CPU (0 CU) and verify:

  1. R6-REG-1: Zero CoW snapshot clones when `rollback_at_step=None` (`cow_snapshot_bytes_peak == 0`).
  2. R6-REG-2: Online 5-state rollback (unpromoted AND promoted-before-rollback) restores KV/suffix/pos/
               anchor/t_hist/eta with `max_logit_diff == 0.0`, `top1 == 1.0`, and zero refcount leaks.
  3. R6-REG-3: Fail-closed Guard 3 / Guard A (`saved_ms <= 0.0`), Track T1 internal BF16 decoupling
               (`b_w_int=2`, `285 MiB`, `T*_bw=2026.67`), Unified-CG `gamma_{W,CG}=0` exact crossover
               (`1013.33` / `1520.0` / `1773.33`), fail-fast missing HW params, `shared_conv`, and
               unified `b_a == 1`.
  4. R6-REG-4: Recursive nested `n_spills` extraction in `r5_ablations.py` + `validate_a1_cross_mode_invariants`
               hard rejection of duplicate keys, unpaired rows, and incomplete `expected_configs`.
  5. R6-REG-5: Honest synchronous-only promotion (`async=False`) and full-path controller timing
               (`controller_total_us_per_step >= controller_decision_only_us_per_step`).
  6. R6-REG-6: `RadixAnchorPool.release()` immediately reclaims unnamed private anchors at `refcount == 0`
               (zero zombie HBM accumulation) while preserving named shared-prefix cache entries.
  7. R6-REG-7: Active-only `anchor_counts` (dummy prefix owners NEVER inflate `b_a` by +1; promotion
               immediately decrements `b_a` for remaining co-tenants).
  8. R6-REG-8: Orthogonal `dp_ca_skirental` (zero Oracle!) vs `dp_ca_oracle` vs `w/o B1` vs `w/o B2`
               ablations, non-trivial activation of all 5 counters, and strict Guard B2 anti-hijack
               (`u_pool >= 0.75` & `committed_tokens >= 3*C` NEVER fast-tracks `2c` requests).
  9. R6-REG-9: Ski-Rental zero-chunk -> first-chunk transition MUST NOT credit retroactive phantom regret
               for decode steps spent with 0 committed chunks.
 10. R6-REG-10: Lazy prefix mounting (`default_prefix_ids=None` + `common_prefixes`) and `SuffixKV` slot
                decoupling (`k_suffix.shape[1] == max_batch_size + 1`, dummy owners consume 0 user slots).
 11. R6-REG-11: AST static scan forbidding `mem_get_info`, `vram_budget_gib`, hot-path
                `enable_multi_anchor_slab`, and hot-path `get_effective_weight_fp32`, plus exact 40-field
                L1 schema check.
"""

from __future__ import annotations

import ast
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest
import torch

DUALPAGE_ROOT = Path(__file__).resolve().parents[1]
if str(DUALPAGE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(DUALPAGE_ROOT / "src"))
if str(DUALPAGE_ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(DUALPAGE_ROOT / "experiments"))

from dualpage.config import (
    NCU_CALIBRATED_HW_PARAMS,
    DualPageConfig,
    get_ncu_calibrated_hw_params,
)
from dualpage.qwen3_engine import Qwen3DualPageEngine
from dualpage.serving_engine import (
    R6_L1_REQUIRED_FIELDS,
    ContinuousBatchingDriver,
    RequestSpec,
)
from r2_utils import load_shared_qwen3
import r5_ablations


def _build_tiny_engine(
    backend: str = "dualpage",
    *,
    promotion_policy: str = "always_dual",
    cost_aware_mode: str = "skirental",
    fixed_merge_k: int = 2,
    max_batch_size: int = 8,
    max_kv_len: int = 192,
    max_suffix_len: int = 128,
    page_pool_size: Optional[int] = None,
    anchor_pool_size: int = 16,
    use_shared_kv: bool = True,
    chunk_size: int = 16,
    physical_page_size: Optional[int] = None,
    **cfg_overrides: Any,
) -> Tuple[Qwen3DualPageEngine, DualPageConfig]:
    device = torch.device("cpu")
    dtype = torch.float32
    torch.manual_seed(1234)
    model, base_cfg, conv_w, proj_w, _ = load_shared_qwen3(
        "synthetic", device, dtype, synthetic=True, load_ttt_weights=False
    )
    eff_c = int(chunk_size)
    eff_p = eff_c if physical_page_size is None else int(physical_page_size)
    sub = eff_c // eff_p
    pool_sz = (max_batch_size * 8 * sub + 16) if page_pool_size is None else int(page_pool_size)
    cfg = DualPageConfig.tiny_test(
        d_model=base_cfg.d_model,
        d_ff=base_cfg.d_ff,
        num_hidden_layers=base_cfg.num_hidden_layers,
        ttt_layers=base_cfg.ttt_layers,
        chunk_size=eff_c,
        physical_page_size=eff_p,
        page_pool_size=pool_sz,
        anchor_pool_size=anchor_pool_size,
        max_batch_size=max_batch_size,
        max_pages_per_request=max(16, 12 * sub),
        promotion_policy=promotion_policy,
        cost_aware_mode=cost_aware_mode,
        fixed_merge_k=fixed_merge_k,
        **cfg_overrides,
    )
    eng = Qwen3DualPageEngine(
        model=model,
        config=cfg,
        backend=backend,
        conv_w_layers=conv_w,
        proj_w_layers=proj_w,
        max_kv_len=max_kv_len,
        shared_prefix_only=use_shared_kv,
        device=device,
        dtype=dtype,
    )
    if use_shared_kv:
        eng.register_shared_prefix_cache(max_suffix_len=max_suffix_len)
    return eng, cfg


# ---------------------------------------------------------------------------
# R6-REG-1: Zero CoW snapshot cloning on non-rollback workloads (reverses R-CPU-1)
# ---------------------------------------------------------------------------


def test_r6_reg_1_zero_cow_snapshot_on_non_rollback() -> None:
    """When `rollback_at_step=None`, neither CoWPLLMFP32 nor CoWRWTTT ever snapshots."""
    # 1) CoWPLLMFP32Baseline with shared prefix (cid != 0) & zero rollbacks
    eng_pllm, cfg = _build_tiny_engine("cow_pllm_fp32", max_batch_size=8, use_shared_kv=True)
    c = cfg.chunk_size
    p_key = ("shared_p0",)
    p_ids = list(range(10, 10 + 2 * c))
    specs_shared = [
        RequestSpec(
            req_id=i,
            prompt_ids=p_ids + [20 + i, 21 + i],
            max_new_tokens=4,
            arrival_step=0,
            prefix_key=p_key,
            rollback_at_step=None,
        )
        for i in range(4)
    ]

    orig_snap = eng_pllm.ttt_backend.snapshot_request
    snap_calls = 0

    def _spy_snap(req_id: int) -> None:
        nonlocal snap_calls
        snap_calls += 1
        orig_snap(req_id)

    eng_pllm.ttt_backend.snapshot_request = _spy_snap  # type: ignore[method-assign]
    drv_pllm = ContinuousBatchingDriver(
        eng_pllm,
        default_prefix_ids={p_key: p_ids},
        max_concurrency=4,
        arrival_mode="logical_step",
    )
    res_pllm = drv_pllm.run(specs_shared)

    assert res_pllm["rollback_count"] == 0
    assert snap_calls == 0, f"snapshot_request must NOT be called when rb=0, got {snap_calls}"
    assert res_pllm["cow_snapshot_bytes_peak"] == 0
    assert res_pllm["cow_write_commits"] == 0
    assert eng_pllm.ttt_backend.cow_snapshot_bytes_peak == 0

    # 2) CoWRWTTTBaseline with disjoint prompts & zero rollbacks
    eng_rw, _ = _build_tiny_engine("cow_rw_ttt_bf16", max_batch_size=8, use_shared_kv=False)
    specs_disjoint = [
        RequestSpec(
            req_id=i,
            prompt_ids=[30 + i, 31 + i, 32 + i],
            max_new_tokens=4,
            arrival_step=0,
            rollback_at_step=None,
        )
        for i in range(3)
    ]
    orig_snap_rw = eng_rw.ttt_backend.snapshot_request
    snap_calls_rw = 0

    def _spy_snap_rw(req_id: int) -> None:
        nonlocal snap_calls_rw
        snap_calls_rw += 1
        orig_snap_rw(req_id)

    eng_rw.ttt_backend.snapshot_request = _spy_snap_rw  # type: ignore[method-assign]
    drv_rw = ContinuousBatchingDriver(eng_rw, max_concurrency=3, arrival_mode="logical_step")
    res_rw = drv_rw.run(specs_disjoint)

    assert res_rw["rollback_count"] == 0
    assert snap_calls_rw == 0
    assert res_rw["cow_snapshot_bytes_peak"] == 0
    assert eng_rw.ttt_backend.cow_snapshot_bytes_peak == 0


# ---------------------------------------------------------------------------
# R6-REG-2: Online 5-state rollback exact parity (reverses R-CPU-2)
# ---------------------------------------------------------------------------


def test_r6_reg_2_online_five_state_rollback_exact_parity_across_promotion() -> None:
    """Both unpromoted AND promoted-before-rollback DualPage requests rewind all 5 states
    and match a clean reference engine to `max_logit_diff == 0.0` with zero refcount leaks.
    """
    for case_name, policy, fixed_k, use_shared_kv in (
        ("unpromoted_shared_kv", "always_dual", 2, True),
        ("promoted_before_rollback", "fixed_k", 1, False),
    ):
        eng_rb, cfg = _build_tiny_engine(
            "dualpage",
            promotion_policy=policy,
            fixed_merge_k=fixed_k,
            use_shared_kv=use_shared_kv,
            chunk_size=16,
            physical_page_size=8,
        )
        eng_ref, _ = _build_tiny_engine(
            "dualpage",
            promotion_policy=policy,
            fixed_merge_k=fixed_k,
            use_shared_kv=use_shared_kv,
            chunk_size=16,
            physical_page_size=8,
        )
        # Ensure identical weights on both engines
        eng_ref.model.load_state_dict(eng_rb.model.state_dict())
        for l_idx in range(len(eng_rb.conv_w_layers)):
            eng_ref.conv_w_layers[l_idx].copy_(eng_rb.conv_w_layers[l_idx])
            if eng_rb.proj_w_layers[l_idx] is not None and eng_ref.proj_w_layers[l_idx] is not None:
                eng_ref.proj_w_layers[l_idx].copy_(eng_rb.proj_w_layers[l_idx])
        eng_ref.ttt_backend.w_down_0 = [w.clone() for w in eng_rb.ttt_backend.w_down_0]
        eng_ref.ttt_backend.anchor_pool._anchors[0].layer_tensors = eng_ref.ttt_backend.w_down_0

        c = cfg.chunk_size  # 16
        if use_shared_kv:
            p_key: Optional[Tuple[Any, ...]] = ("rb_p0",)
            p_ids = list(range(10, 10 + c))
            prompt_ids = p_ids + [50, 51, 52]
            rb_at = c + 3  # crosses chunk commit during decode
            rb_steps = c + 2  # t_ckpt = max(1, rb_at - rb_steps) = 1
            max_new = rb_at + 4
            def_pref = {p_key: p_ids}
        else:
            p_key = None
            prompt_ids = list(range(10, 10 + c - 2))  # 14 tokens: promotes at step 2 under fixed_k=1!
            rb_at = 6
            rb_steps = 5  # t_ckpt = 1 (before promotion at step 2!)
            max_new = 10
            def_pref = None

        # Spy on logits emitted on EVERY decode step after rollback (and matching clean steps on ref)
        rb_post_logits: List[torch.Tensor] = []
        ref_logits: List[torch.Tensor] = []
        rb_happened = False
        anchor_before_prom: Optional[int] = None
        anchor_after_prom: Optional[int] = None
        anchor_after_rb: Optional[int] = None
        kv_after_rb: Optional[int] = None
        kv_before_rb: Optional[int] = None

        orig_decode_rb = eng_rb.decode_step
        orig_restore_rb = eng_rb.restore_rollback_checkpoint
        orig_prom_rb = eng_rb.ttt_backend.promote_to_primal

        def _spy_prom(rid: int, *a: Any, **kw: Any) -> int:
            nonlocal anchor_before_prom, anchor_after_prom
            if anchor_before_prom is None:
                anchor_before_prom = eng_rb.ttt_backend.get_anchor_id(rid)
            new_aid = orig_prom_rb(rid, *a, **kw)
            if anchor_after_prom is None:
                anchor_after_prom = new_aid
            return new_aid

        def _spy_restore(rid: int, ckpt: Any) -> None:
            nonlocal rb_happened, anchor_after_rb, kv_before_rb, kv_after_rb
            slot = eng_rb.ttt_backend.get_slot_id(rid)
            kv_before_rb = int(eng_rb.kv_cache.seq_lens[slot].item())
            orig_restore_rb(rid, ckpt)
            kv_after_rb = int(eng_rb.kv_cache.seq_lens[slot].item())
            anchor_after_rb = eng_rb.ttt_backend.get_anchor_id(rid)
            rb_happened = True

        def _spy_decode_rb(toks: torch.Tensor, rids: List[int], **kw: Any) -> torch.Tensor:
            out = orig_decode_rb(toks, rids, **kw)
            if rb_happened:
                rb_post_logits.append(out.detach().clone())
            return out

        eng_rb.ttt_backend.promote_to_primal = _spy_prom  # type: ignore[method-assign]
        eng_rb.restore_rollback_checkpoint = _spy_restore  # type: ignore[method-assign]
        eng_rb.decode_step = _spy_decode_rb  # type: ignore[method-assign]

        orig_decode_ref = eng_ref.decode_step

        def _spy_decode_ref(toks: torch.Tensor, rids: List[int], **kw: Any) -> torch.Tensor:
            out = orig_decode_ref(toks, rids, **kw)
            ref_logits.append(out.detach().clone())
            return out

        eng_ref.decode_step = _spy_decode_ref  # type: ignore[method-assign]

        spec_rb = RequestSpec(
            req_id=1,
            prefix_key=p_key,
            prompt_ids=prompt_ids,
            max_new_tokens=max_new,
            arrival_step=0,
            rollback_at_step=rb_at,
            rollback_steps=rb_steps,
        )
        spec_ref = RequestSpec(
            req_id=1,
            prefix_key=p_key,
            prompt_ids=prompt_ids,
            max_new_tokens=max_new,
            arrival_step=0,
            rollback_at_step=None,
        )

        drv_rb = ContinuousBatchingDriver(
            eng_rb, default_prefix_ids=def_pref, max_concurrency=4, arrival_mode="logical_step"
        )
        drv_ref = ContinuousBatchingDriver(
            eng_ref, default_prefix_ids=def_pref, max_concurrency=4, arrival_mode="logical_step"
        )
        res_rb = drv_rb.run([spec_rb])
        res_ref = drv_ref.run([spec_ref])

        assert res_rb["rollback_count"] == 1, f"[{case_name}] rollback did not fire"
        assert kv_before_rb is not None and kv_after_rb is not None
        assert kv_after_rb < kv_before_rb, f"[{case_name}] KV seq_len was not rewound!"
        if case_name == "promoted_before_rollback":
            assert anchor_before_prom is not None and anchor_after_prom is not None
            assert anchor_after_prom != anchor_before_prom
            assert anchor_after_rb == anchor_before_prom, (
                f"Post-promotion rollback failed to restore anchor_id: "
                f"after_rb={anchor_after_rb} != before_prom={anchor_before_prom}"
            )
        # Exact continuation match against clean reference from t_ckpt=1 through max_new
        assert len(rb_post_logits) == len(ref_logits) == max_new - 1
        max_diff = max(
            float((a - b).abs().max().item()) for a, b in zip(rb_post_logits, ref_logits)
        )
        top1_matches = sum(
            int(torch.argmax(a, dim=-1).item() == torch.argmax(b, dim=-1).item())
            for a, b in zip(rb_post_logits, ref_logits)
        )
        assert max_diff == 0.0, f"[{case_name}] expected exact 0.0 logit diff, got {max_diff}"
        assert top1_matches == len(ref_logits)

        # Zero refcount / page / checkpoint leaks after completion
        assert eng_rb.ttt_backend.page_pool.num_used_pages == 0
        assert eng_rb.ttt_backend.get_telemetry()["active_rollback_checkpoints"] == 0
        assert res_rb["per_request_metrics"][0]["speculative_wasted_steps"] == rb_at - 1


# ---------------------------------------------------------------------------
# R6-REG-3: Fail-closed guards, Track T1 BF16 decoupling, Unified-CG gamma=0
# ---------------------------------------------------------------------------


def test_r6_reg_3_fail_closed_track_t1_decoupling_and_unified_cg_crossover() -> None:
    """Verifies Guard 3/A fail-closed, Track T1 internal b_w=2 (285 MiB), Unified-CG gamma=0,
    fail-fast missing HW params, `shared_conv` fix, and unified `b_a == 1`.
    """
    a100 = get_ncu_calibrated_hw_params("a100")
    assert abs(a100["bw_hbm_gbs"] - 1295.9718) < 1e-4
    assert abs(a100["bw_l2_gbs"] - 2669.3949) < 1e-4
    assert abs(a100["rho_l2"] - 0.99064) < 1e-5
    assert abs(a100["t_launch_ms"] - 0.256579) < 1e-6

    cfg_t1 = DualPageConfig.qwen3_4b_6layer(
        track="T1",
        promotion_policy="cost_aware",
        enable_crossover_guard=False,  # even with legacy G1 off, saved_ms <= 0 MUST fail closed!
        enable_vram_guard=True,
        enable_amortization_guard=True,
        hw_bw_hbm_gbs=a100["bw_hbm_gbs"],
        hw_bw_l2_gbs=a100["bw_l2_gbs"],
        hw_rho_l2=a100["rho_l2"],
        hw_t_launch_ms=a100["t_launch_ms"],
        hw_num_ttt_layers=6,
    )

    # 1) External vs Internal decoupling (Track T1 BF16 285 MiB, T*_bw = 2026.6667)
    assert cfg_t1.primal_bytes_per_elem == 4
    assert cfg_t1.internal_primal_bytes_per_elem == 2
    assert cfg_t1.internal_primal_matrix_bytes() * 6 == 285 * 1024 * 1024
    assert abs(cfg_t1.internal_t_star_bw(for_memory=True) - 2026.666667) < 1e-3
    assert abs(cfg_t1.t_star_bw(bytes_per_elem=4) - 4053.333333) < 1e-3

    # Track T2 uses 4B FP32 (570 MiB, T*_bw = 4053.3333)
    cfg_t2 = DualPageConfig.qwen3_4b_6layer(track="T2")
    assert cfg_t2.internal_primal_bytes_per_elem == 4
    assert cfg_t2.internal_primal_matrix_bytes() * 6 == 570 * 1024 * 1024
    assert abs(cfg_t2.internal_t_star_bw(for_memory=True) - 4053.333333) < 1e-3

    # 2) Unified-CG exact crossover with gamma_{W,CG} = 0 (proj_w cancels!)
    assert abs(cfg_t1.internal_t_star_eff_cg(1) - 0.0) < 1e-6
    assert abs(cfg_t1.internal_t_star_eff_cg(2) - 1013.333333) < 1e-3
    assert abs(cfg_t1.internal_t_star_eff_cg(4) - 1520.0) < 1e-3
    assert abs(cfg_t1.internal_t_star_eff_cg(8) - 1773.333333) < 1e-3

    # At L=1024, B_a=4 -> below 1520.0 -> saved_ms == 0.0
    sv_s = cfg_t1.estimate_saved_ms_per_step(
        committed_tokens=1024,
        active_batch=4,
        g_dual=4,
        g_primal=4,
        shared_anchor_groups=1,
        per_request=True,
        use_cuda_graph=True,
        internal_track=True,
    )
    assert sv_s == 0.0

    # At L=2048, B_a=4 -> exact closed form: 6 * 24576 * (2048 - 1520) / (1295.9718e9) * 1000
    sv_m = cfg_t1.estimate_saved_ms_per_step(
        committed_tokens=2048,
        active_batch=4,
        g_dual=4,
        g_primal=4,
        shared_anchor_groups=1,
        per_request=True,
        use_cuda_graph=True,
        internal_track=True,
    )
    expected_sv_m = 6.0 * 24576.0 * (2048.0 - 1520.0) / (a100["bw_hbm_gbs"] * 1e6)
    assert abs(sv_m - expected_sv_m) < 1e-7, f"Unified-CG sv mismatch: {sv_m} vs {expected_sv_m}"

    # 3) Fail-closed across legacy, Ski-Rental, and Oracle when saved_ms <= 0.0
    for sv_bad in (0.0, -0.05):
        assert cfg_t1.evaluate_cost_aware_decision(
            committed_tokens=1024,
            batch_sharing_anchor=4,
            remaining_expected_steps=1,
            promo_latency_ms=8.0,
            saved_ms_per_step=sv_bad,
            vram_util_frac=0.50,
        ) == (False, "crossover_guard")

        assert cfg_t1.evaluate_skirental_decision(
            committed_tokens=1024,
            regret_ms=999.0,
            saved_ms_per_step=sv_bad,
            t_promo_ms=6.96,
            vram_util_frac=0.50,
            pool_util_frac=0.50,
        ) == (False, "guard_a_crossover")

        assert cfg_t1.evaluate_oracle_decision(
            committed_tokens=1024,
            remaining_steps=999,
            saved_ms_per_step=sv_bad,
            t_promo_ms=6.96,
            vram_util_frac=0.50,
            pool_util_frac=0.50,
        ) == (False, "guard_a_crossover")

    # 4) Fail-fast when use_calibrated_amortization=True without hw_bw_hbm_gbs
    with pytest.raises(ValueError, match="hw_bw_hbm_gbs"):
        DualPageConfig.qwen3_4b_6layer(use_calibrated_amortization=True, hw_bw_hbm_gbs=None)

    cfg_no_hw = DualPageConfig.qwen3_4b_6layer(promotion_policy="cost_aware", hw_bw_hbm_gbs=None)
    with pytest.raises(ValueError, match="hw_bw_hbm_gbs"):
        cfg_no_hw.estimate_dual_and_primal_step_ms(2048, 4, use_calibrated_amortization=True)

    eng_no_hw, _ = _build_tiny_engine("dualpage", promotion_policy="cost_aware", hw_bw_hbm_gbs=None)
    drv_no_hw = ContinuousBatchingDriver(
        eng_no_hw, use_calibrated_amortization=True, max_concurrency=2, arrival_mode="logical_step"
    )
    with pytest.raises(ValueError, match="hw_bw_hbm_gbs"):
        drv_no_hw.run([RequestSpec(req_id=0, prompt_ids=[1, 2, 3, 4], max_new_tokens=2)])

    # 5) Fix #3-L13: dual_token_mem_bytes checks shared_conv
    cfg_in = DualPageConfig.qwen3_4b_6layer(ttt_target="input_embed")
    assert cfg_in.dual_token_mem_bytes(shared_conv=True) < cfg_in.dual_token_mem_bytes(shared_conv=False)
    assert cfg_in.dual_token_mem_bytes(shared_conv=False) == float(2 * (cfg_in.d_ff + cfg_in.d_model))

    # 6) Fix #3-L14: unified b_a == 1 across auto & cost_aware (no stale 3520 special branch)
    cfg_auto = DualPageConfig.qwen3_4b_6layer(promotion_policy="auto")
    assert cfg_auto.t_star_eff(1) == 0.0
    assert cfg_auto.should_promote_to_primal(committed_tokens=1024, batch_sharing_anchor=1) is True


# ---------------------------------------------------------------------------
# R6-REG-4: Nested n_spills & A1 invariants hard gates (reverses R-CPU-4)
# ---------------------------------------------------------------------------


def _make_valid_cupti_pair(b: int = 8, l_ctx: int = 4096, g: int = 1) -> List[Dict[str, Any]]:
    base = {
        "measurement_mode": r5_ablations.MEASUREMENT_MODE_COMPONENT_PROFILE,
        "status": r5_ablations.STATUS_COLLECTED,
        "batch_size": b,
        "context_len": l_ctx,
        "num_groups": g,
        "profiler_backend": r5_ablations.A1_PROFILER_BACKEND_CUDA,
        "bucket_taxonomy": r5_ablations.A1_BUCKET_TAXONOMY_CUDA,
        "bar_height_basis": r5_ablations.A1_BAR_HEIGHT_BASIS_CUDA,
        "attention_ms": 5.2,
        "base_mlp_ms": 10.4,
        "flash_dual_ttt_ms": 2.2,
        "embed_norm_lmhead_ms": 4.0,
        "other_gpu_ms": 0.02,
        "gpu_total_ms": 21.82,
    }
    eag = dict(
        base,
        exec_mode="eager",
        clean_wall_ms_ref=84.74,
        host_python_dispatch_ms=62.92,
        profile_vs_clean_residual_ms=62.92,
    )
    cg = dict(
        base,
        exec_mode="cuda_graph",
        clean_wall_ms_ref=21.85,
        host_python_dispatch_ms=0.03,
        profile_vs_clean_residual_ms=0.03,
    )
    return [eag, cg]


def test_r6_reg_4_nested_n_spills_and_a1_invariants_hard_gates() -> None:
    """`extract_kernel_spills` catches nested spills; `validate_a1_cross_mode_invariants`
    rejects duplicates (`ValueError`), unpaired rows, and incomplete `expected_configs`.
    """
    mock_spilled = {
        "triton_available": True,
        "cuda_available": True,
        "kernels": {
            "flash_dual_ttt_split": {"n_spills": 12, "n_regs": 128},
            "paged_primal_bf16_ptr": {"n_spills": 3, "n_regs": 64},
        },
    }
    sp = r5_ablations.extract_kernel_spills(mock_spilled, include_live_aux=False)
    assert sp["max_n_spills"] == 12
    assert sp["total_n_spills"] == 15
    assert sp["by_kernel"]["flash_dual_ttt_split"] == 12
    assert sp["by_kernel"]["paged_primal_bf16_ptr"] == 3

    # Source check: zero buggy top-level `ktel.get("n_spills", 0)` calls in r5_ablations.py
    r5_src = (DUALPAGE_ROOT / "experiments" / "r5_ablations.py").read_text(encoding="utf-8")
    assert 'ktel.get("n_spills", 0)' not in r5_src

    pair_ok = _make_valid_cupti_pair(8, 4096, 1)
    assert r5_ablations.validate_a1_cross_mode_invariants(pair_ok, require_cuda_pairs=True)["passed"] is True

    # 1) Duplicate (B, L, G, exec_mode) key MUST raise ValueError (prevents silent overwrite)
    bad_eag = dict(pair_ok[0], host_python_dispatch_ms=0.01)
    with pytest.raises(ValueError, match="Duplicate"):
        r5_ablations.validate_a1_cross_mode_invariants([bad_eag, pair_ok[0], pair_ok[1]], require_cuda_pairs=True)

    # 2) Unpaired eager-only or cuda_graph-only row MUST fail
    orphan_eag = _make_valid_cupti_pair(1, 1024, 1)[0]
    res_unpaired_e = r5_ablations.validate_a1_cross_mode_invariants(pair_ok + [orphan_eag], require_cuda_pairs=True)
    assert res_unpaired_e["passed"] is False
    assert "B1_L1024_G1" in res_unpaired_e["unpaired_configs"]

    orphan_cg = _make_valid_cupti_pair(2, 1024, 1)[1]
    res_unpaired_g = r5_ablations.validate_a1_cross_mode_invariants(pair_ok + [orphan_cg], require_cuda_pairs=True)
    assert res_unpaired_g["passed"] is False
    assert "B2_L1024_G1" in res_unpaired_g["unpaired_configs"]

    # 3) Missing expected_configs MUST fail
    res_inc = r5_ablations.validate_a1_cross_mode_invariants(
        pair_ok,
        require_cuda_pairs=True,
        expected_configs=[(8, 4096, 1), (16, 4096, 1)],
    )
    assert res_inc["passed"] is False
    assert any("missing_expected_config" in v for v in res_inc["violations"])


# ---------------------------------------------------------------------------
# R6-REG-5: Honest sync-only promotion & full-path controller timer (reverses R-CPU-5)
# ---------------------------------------------------------------------------


def test_r6_reg_5_sync_only_promotion_and_full_controller_timer() -> None:
    """`promote_request_async` reports honest `async=False` and `ContinuousBatchingDriver`
    tracks both `controller_total_us_per_step >= controller_decision_only_us_per_step`.
    """
    a100 = get_ncu_calibrated_hw_params("a100")
    eng, cfg = _build_tiny_engine(
        "dualpage",
        promotion_policy="cost_aware",
        cost_aware_mode="skirental",
        use_shared_kv=False,
        hw_bw_hbm_gbs=a100["bw_hbm_gbs"],
        hw_bw_l2_gbs=a100["bw_l2_gbs"],
        hw_rho_l2=a100["rho_l2"],
        hw_t_launch_ms=a100["t_launch_ms"],
        hw_num_ttt_layers=2,
    )
    c = cfg.chunk_size
    eng.register_request(0, reserve_pages=4)
    eng.prefill(torch.arange(10, 10 + c + 2, dtype=torch.long), req_id=0)
    res_p = eng.promote_request_async(0)
    assert res_p["promoted"] is True
    assert res_p["async"] is False
    eng.free_request(0)

    drv = ContinuousBatchingDriver(
        eng,
        max_concurrency=4,
        use_calibrated_amortization=True,
        arrival_mode="logical_step",
        t_promo_intercept_ms=0.001,
        t_promo_slope_ms_per_chunk=0.001,
    )
    res = drv.run(
        [
            RequestSpec(
                req_id=10,
                prompt_ids=list(range(10, 10 + 2 * c + 2)),
                max_new_tokens=6,
                arrival_step=0,
            )
        ]
    )
    assert res["controller_total_us_per_step"] > 0.0
    assert res["controller_total_us_per_step"] >= res["controller_decision_only_us_per_step"] >= 0.0


# ---------------------------------------------------------------------------
# R6-REG-6: RadixAnchorPool immediate private anchor reclamation (#3-H2)
# ---------------------------------------------------------------------------


def test_r6_reg_6_radix_anchor_pool_immediate_private_reclamation() -> None:
    """Unnamed private promoted anchors (`prefix_key=()`) are popped immediately at `refcount == 0`,
    preventing zombie HBM accumulation, while named shared-prefix anchors remain cached.
    """
    eng, cfg = _build_tiny_engine("dualpage", promotion_policy="always_dual", anchor_pool_size=16, use_shared_kv=True)
    tb = eng.ttt_backend
    c = cfg.chunk_size

    # Register 1 named shared prefix anchor
    p_key = ("named_shared",)
    p_ids = torch.arange(10, 10 + c, dtype=torch.long)
    eng.attach_shared_prefix(p_key, p_ids, owner_req_id=-1, force_materialize_anchor=True, detach_owner=True)
    assert tb.anchor_pool.stats()["num_anchors"] == 2  # base 0 + named_shared

    # Repeatedly promote & free 12 unnamed private requests across waves (exceeding 16 if leaked!)
    for rid in range(12):
        eng.register_request(rid, prefix_key=p_key)
        eng.prefill(torch.arange(100 + rid, 100 + rid + 2 * c, dtype=torch.long), req_id=rid)
        new_aid = tb.promote_to_primal(rid)
        assert new_aid != 0
        assert tb.anchor_pool.get(new_aid).prefix_key == ()
        eng.free_request(rid)
        # Immediately reclaimed — only base 0 + named_shared stay in pool!
        assert new_aid not in tb.anchor_pool._anchors
        assert tb.anchor_pool.stats()["num_anchors"] == 2

    st = tb.anchor_pool.stats()
    assert st["reclaimed_private_anchors"] == 12
    # Named shared prefix anchor is STILL cached and lookupable
    found_aid, matched_len = tb.anchor_pool.lookup_longest_prefix(p_key)
    assert found_aid != 0 and matched_len == 1


# ---------------------------------------------------------------------------
# R6-REG-7: Active-only anchor_counts (no dummy owner +1; immediate decrement)
# ---------------------------------------------------------------------------


def test_r6_reg_7_active_only_anchor_counts_and_immediate_decrement() -> None:
    """Dummy prefix owners MUST NOT inflate `b_a` by +1; when 1 of 2 co-tenants promotes,
    the remaining co-tenant immediately sees `b_a == 1`.
    """
    a100 = get_ncu_calibrated_hw_params("a100")
    eng, cfg = _build_tiny_engine(
        "dualpage",
        promotion_policy="cost_aware",
        cost_aware_mode="skirental",
        use_shared_kv=True,
        chunk_size=16,
        hw_bw_hbm_gbs=a100["bw_hbm_gbs"],
        hw_bw_l2_gbs=a100["bw_l2_gbs"],
        hw_rho_l2=a100["rho_l2"],
        hw_t_launch_ms=a100["t_launch_ms"],
        hw_num_ttt_layers=2,
        enable_pool_fasttrack_guard=False,
        enable_vram_guard=False,
    )
    c = cfg.chunk_size  # 16
    p_key = ("p_ba",)
    p_ids = list(range(10, 10 + c))

    # Spy on every active_batch passed to estimate_saved_ms_per_step
    seen_calls: List[Tuple[int, int]] = []  # (committed_tokens, active_batch)
    orig_est = cfg.estimate_saved_ms_per_step

    def _spy_est(*args: Any, **kwargs: Any) -> float:
        ct = int(kwargs.get("committed_tokens", args[0] if args else 0))
        ab = int(kwargs.get("active_batch", args[1] if len(args) > 1 else 0))
        seen_calls.append((ct, ab))
        return orig_est(*args, **kwargs)

    cfg.estimate_saved_ms_per_step = _spy_est  # type: ignore[method-assign]

    # Tiny model T*_bw,T1 = (2 * 64 * 128) / (2 * 192) = 42.667 tok (~2.67 chunks)
    # Req 0 has 4 chunks (64 tok > T*_eff(2)=21.33, high sv -> promotes fast);
    # Req 1 has 2 chunks (32 tok > T*_eff(2)=21.33, lower sv -> stays Dual when Req 0 promotes, then sees b_a=1!).
    specs = [
        RequestSpec(req_id=0, prefix_key=p_key, prompt_ids=p_ids + list(range(100, 100 + 4 * c + 1)), max_new_tokens=10, arrival_step=0),
        RequestSpec(req_id=1, prefix_key=p_key, prompt_ids=p_ids + list(range(200, 200 + 2 * c + 1)), max_new_tokens=10, arrival_step=0),
    ]
    # Calibrate tiny t_promo so req 0 promotes in ~2 steps while req 1 takes >4 steps at b_a=2
    sv_r0_ba2 = orig_est(4 * c, 2, g_dual=2, g_primal=2, shared_anchor_groups=1, per_request=True, use_cuda_graph=True, internal_track=True)
    assert sv_r0_ba2 > 0.0
    drv = ContinuousBatchingDriver(
        eng,
        default_prefix_ids={p_key: p_ids},
        auto_promote_shared_prefix=True,
        auto_promote_min_prefix_len=c,
        auto_promote_min_fanout=2,
        use_calibrated_amortization=True,
        controller_use_cuda_graph_model=True,
        t_promo_intercept_ms=sv_r0_ba2 * 1.5,
        t_promo_slope_ms_per_chunk=0.0,
        max_concurrency=4,
        arrival_mode="logical_step",
    )
    res = drv.run(specs)
    assert res["promotions"] >= 1
    active_batches_seen = [ab for _, ab in seen_calls]
    # NEVER 3 (which would mean dummy prefix owner was counted!)
    assert 3 not in active_batches_seen, f"Dummy prefix owner polluted anchor_counts! seen={seen_calls}"
    assert 2 in active_batches_seen, f"Expected initial b_a=2 for 2 co-tenants, seen={seen_calls}"
    # After req 0 promoted, req 1 MUST see b_a == 1!
    assert (2 * c, 1) in seen_calls, f"After req 0 promoted, req 1 did not see decremented b_a=1! seen={seen_calls}"


# ---------------------------------------------------------------------------
# R6-REG-8: Orthogonal Ski-Rental vs Oracle vs w/o B1 vs w/o B2 & no 2c fast-track
# ---------------------------------------------------------------------------


def test_r6_reg_8_orthogonal_skirental_oracle_b1_b2_and_no_2c_fasttrack() -> None:
    """Verifies zero-Oracle Ski-Rental, all 5 counters > 0, orthogonal w/o B1 and w/o B2 ablations,
    and strict Guard B2 rule: `u_pool >= 0.75 & L >= 3*C` NEVER fast-tracks `2c` requests.
    """
    a100 = get_ncu_calibrated_hw_params("a100")
    c = 16
    # On tiny_test (d_model=64, d_ff=128): T*_bw,T1 = 42.667 tok (2.67 chunks)
    #   - T*_eff,CG(4) = 0.75 * 42.667 = 32.0 tok (2 chunks exact!) -> 1c (16 tok) has sv == 0 (Guard A crossover!)
    #   - T*_eff,CG(2) = 0.50 * 42.667 = 21.33 tok -> 2c (32 tok) has sv > 0, and 32 < 42.67 (Guard B1 VRAM target!)
    #   - T*_eff,CG(1) = 0.0 -> 1c (16 tok) has sv > 0, and 16 < 42.67 (Guard B1 VRAM target!)
    #   - 3c (48 tok) and 4c (64 tok) >= 3*C = 48 > 42.67 -> Guard B2 pool fast-track eligible!
    p_s = ("p_s",)
    p_sr = ("p_sr",)
    p_v = ("p_v",)
    p_l = ("p_l",)
    common_prefs = {
        p_s: list(range(10, 10 + c)),
        p_sr: list(range(40, 40 + c)),
        p_v: list(range(70, 70 + c)),
        p_l: list(range(100, 100 + c)),
    }

    # Compute exact tiny sv for calibrating t_promo so:
    #   - Class S  (2 reqs on p_s, 1c=16 < T*_eff(2)=21.33): sv == 0 -> Guard A crossover!
    #   - Class SR (1 req on p_sr, 3c=48, gen=4): sv > 0, but regret over 3 steps < t_promo -> Guard A skirental!
    #   - Class V  (1 req on p_v, 1c=16 < 42.67, gen=14): reaches regret >= t_promo under vram=0.85 -> Guard B1 VRAM block!
    #   - Class L  (2 reqs on p_l, 4c=64, gen=12): pushes tight pool >= 75% -> Guard B2 pool fast-track!
    probe_cfg = DualPageConfig.tiny_test(
        chunk_size=c,
        hw_bw_hbm_gbs=a100["bw_hbm_gbs"],
        hw_bw_l2_gbs=a100["bw_l2_gbs"],
        hw_rho_l2=a100["rho_l2"],
        hw_t_launch_ms=a100["t_launch_ms"],
        hw_num_ttt_layers=2,
    )
    sv_v = probe_cfg.estimate_saved_ms_per_step(
        1 * c, 1, g_dual=1, g_primal=1, shared_anchor_groups=1, per_request=True, use_cuda_graph=True, internal_track=True
    )
    sv_sr = probe_cfg.estimate_saved_ms_per_step(
        3 * c, 1, g_dual=1, g_primal=1, shared_anchor_groups=1, per_request=True, use_cuda_graph=True, internal_track=True
    )
    assert sv_v > 0.0 and sv_sr > sv_v
    # Pick t_promo so:
    #   - Class S  (2 reqs on p_s, 1c=16 < T*_eff(2)=21.33): sv == 0 -> Guard A crossover!
    #   - Class SR (1 req on p_sr, 3c=48, arrives after S finishes so u_pool < 0.75, gen=3 -> 2 decode steps):
    #     regret = 2*sv_sr = 6*sv_v < t_promo(3) = 9*sv_v -> blocked by Guard A Ski-Rental / Oracle!
    #   - Class V  (1 req on p_v, 1c=16 < 42.67, gen=20): crosses regret >= t_promo(1) even under 3x RLS clamp
    #     (9*sv_v) AND Oracle rem_steps=18 >= 9 -> reaches Guard B1 VRAM block!
    #   - Class L  (2 reqs on p_l, 4c=64 each -> 8 + 4 staging > 0.75*11): triggers Guard B2 pool fast-track!
    t_a = 2.25 * sv_v
    t_b = 2.25 * sv_v  # t_promo(1)=4.5*sv_v, t_promo(3)=9.0*sv_v, t_promo(4)=11.25*sv_v

    def _make_specs() -> List[RequestSpec]:
        return [
            # Wave 1 (t=0..5): 2x Class S on p_s (B_a=2, 1c=16 < T*_eff(2)=21.33 -> sv == 0)
            RequestSpec(req_id=0, prefix_key=p_s, prompt_ids=common_prefs[p_s] + list(range(100, 100 + c + 1)), max_new_tokens=6, arrival_step=0, expected_remaining_steps=0),
            RequestSpec(req_id=1, prefix_key=p_s, prompt_ids=common_prefs[p_s] + list(range(130, 130 + c + 1)), max_new_tokens=6, arrival_step=0, expected_remaining_steps=0),
            # Wave 2 (t=7..9): 1x Class SR on p_sr (B_a=1, 3c=48, u_pool=5/11=45% < 75%, gen=3 -> blocked by GA!)
            RequestSpec(req_id=2, prefix_key=p_sr, prompt_ids=common_prefs[p_sr] + list(range(160, 160 + 3 * c + 1)), max_new_tokens=3, arrival_step=7, expected_remaining_steps=0),
            # Wave 3 (t=11..30): 1x Class V on p_v (B_a=1, 1c=16 < 42.67, gen=20 -> Guard B1 VRAM block!)
            RequestSpec(req_id=3, prefix_key=p_v, prompt_ids=common_prefs[p_v] + list(range(220, 220 + c + 1)), max_new_tokens=20, arrival_step=11, expected_remaining_steps=0),
            # Wave 4 (t=33..41): 2x Class L on p_l (4c=64 each -> pushes tight pool_size=11 >= 75% -> Guard B2 fast-track!)
            RequestSpec(req_id=4, prefix_key=p_l, prompt_ids=common_prefs[p_l] + list(range(250, 250 + 4 * c + 1)), max_new_tokens=10, arrival_step=33, expected_remaining_steps=0),
            RequestSpec(req_id=5, prefix_key=p_l, prompt_ids=common_prefs[p_l] + list(range(330, 330 + 4 * c + 1)), max_new_tokens=10, arrival_step=34, expected_remaining_steps=0),
        ]

    def _run_variant(mode: str, enable_b1: bool, enable_b2: bool, pool_sz: int) -> Dict[str, Any]:
        eng, _ = _build_tiny_engine(
            "dualpage",
            promotion_policy="cost_aware",
            cost_aware_mode=mode,
            max_batch_size=6,
            page_pool_size=pool_sz,
            use_shared_kv=True,
            chunk_size=c,
            physical_page_size=c,
            hw_bw_hbm_gbs=a100["bw_hbm_gbs"],
            hw_bw_l2_gbs=a100["bw_l2_gbs"],
            hw_rho_l2=a100["rho_l2"],
            hw_t_launch_ms=a100["t_launch_ms"],
            hw_num_ttt_layers=2,
            enable_vram_guard=enable_b1,
            enable_pool_fasttrack_guard=enable_b2,
        )
        drv = ContinuousBatchingDriver(
            eng,
            default_prefix_ids=None,
            common_prefixes=common_prefs,
            auto_promote_shared_prefix=True,
            auto_promote_min_prefix_len=c,
            auto_promote_min_fanout=1,
            vram_util_frac=0.85,  # triggers Guard B1 on 1c < 42.67
            use_live_vram_util=False,
            use_calibrated_amortization=True,
            controller_use_cuda_graph_model=True,
            t_promo_intercept_ms=t_a,
            t_promo_slope_ms_per_chunk=t_b,
            max_concurrency=6,
            arrival_mode="logical_step",
        )
        return drv.run(_make_specs())

    # 1) Full dp_ca_skirental on tight pool_size=11 (all 5 counters > 0, zero Oracle dependency!)
    res_sr = _run_variant("skirental", enable_b1=True, enable_b2=True, pool_sz=11)
    assert res_sr["guard_a_crossover_blocks"] == 2
    assert res_sr["guard_a_skirental_blocks"] == 1
    assert res_sr["guard_b_vram_blocks"] == 1
    assert res_sr["guard_b_pool_fasttracks"] >= 1
    assert res_sr["promotions"] == 2

    # 2) dp_ca_oracle upper bound matches same guard counts
    res_or = _run_variant("oracle", enable_b1=True, enable_b2=True, pool_sz=11)
    assert res_or["guard_a_crossover_blocks"] == 2
    assert res_or["guard_a_skirental_blocks"] == 1
    assert res_or["guard_b_vram_blocks"] == 1
    assert res_or["promotions"] == 2

    # 3) Orthogonal w/o B1: Class V is no longer blocked -> V=0 and promotions increases by +1!
    res_wo_b1 = _run_variant("skirental", enable_b1=False, enable_b2=True, pool_sz=11)
    assert res_wo_b1["guard_b_vram_blocks"] == 0
    assert res_wo_b1["promotions"] == res_sr["promotions"] + 1

    # 4) Orthogonal w/o B2 on tight pool_size=11: exhausts DualPagePool!
    with pytest.raises(RuntimeError, match="DualPagePool exhausted"):
        _run_variant("skirental", enable_b1=True, enable_b2=False, pool_sz=11)

    # 5) Strict Guard B2 anti-hijack: 2c requests MUST NEVER be fast-tracked even when u_pool >= 0.75!
    eng_2c, _ = _build_tiny_engine(
        "dualpage",
        promotion_policy="cost_aware",
        cost_aware_mode="skirental",
        max_batch_size=6,
        page_pool_size=10,  # 2 reqs x (2c + 2 staging) = 8/10 = 80% >= 75%!
        use_shared_kv=False,
        chunk_size=c,
        physical_page_size=c,
        hw_bw_hbm_gbs=a100["bw_hbm_gbs"],
        hw_bw_l2_gbs=a100["bw_l2_gbs"],
        hw_rho_l2=a100["rho_l2"],
        hw_t_launch_ms=a100["t_launch_ms"],
        hw_num_ttt_layers=2,
        enable_vram_guard=True,
        enable_pool_fasttrack_guard=True,
        pool_fasttrack_threshold=0.75,
        pool_fasttrack_min_chunks=3,
    )
    drv_2c = ContinuousBatchingDriver(
        eng_2c,
        use_calibrated_amortization=True,
        controller_use_cuda_graph_model=True,
        t_promo_intercept_ms=1e6,  # disable Ski-Rental promotion so only B2 could fire
        t_promo_slope_ms_per_chunk=0.0,
        max_concurrency=4,
        arrival_mode="logical_step",
    )
    specs_2c = [
        RequestSpec(req_id=0, prompt_ids=list(range(10, 10 + 2 * c + 1)), max_new_tokens=5, arrival_step=0),
        RequestSpec(req_id=1, prompt_ids=list(range(60, 60 + 2 * c + 1)), max_new_tokens=5, arrival_step=0),
    ]
    res_2c = drv_2c.run(specs_2c)
    assert res_2c["guard_b_pool_fasttracks"] == 0, "Guard B2 hijacked 2c requests!"
    assert res_2c["promotions"] == 0


# ---------------------------------------------------------------------------
# R6-REG-9: Ski-Rental zero-chunk -> first-chunk transition MUST NOT credit phantom regret
# ---------------------------------------------------------------------------


def test_r6_reg_9_skirental_no_retroactive_phantom_regret_on_first_chunk_commit() -> None:
    """Adversarial edge case: a request starting with 0 committed chunks decodes 12 steps
    before committing chunk 1. On the step chunk 1 commits, Ski-Rental regret MUST be
    at most 1 * saved_ms (NOT 12 * saved_ms of retroactive phantom regret from 0-chunk steps!).
    """
    a100 = get_ncu_calibrated_hw_params("a100")
    c = 16
    eng, cfg = _build_tiny_engine(
        "dualpage",
        promotion_policy="cost_aware",
        cost_aware_mode="skirental",
        max_batch_size=4,
        use_shared_kv=False,
        chunk_size=c,
        physical_page_size=c,
        hw_bw_hbm_gbs=a100["bw_hbm_gbs"],
        hw_bw_l2_gbs=a100["bw_l2_gbs"],
        hw_rho_l2=a100["rho_l2"],
        hw_t_launch_ms=a100["t_launch_ms"],
        hw_num_ttt_layers=2,
        enable_vram_guard=False,
        enable_pool_fasttrack_guard=False,
    )
    sv_1c = cfg.estimate_saved_ms_per_step(
        c, 1, g_dual=1, g_primal=1, shared_anchor_groups=1, per_request=True, use_cuda_graph=True, internal_track=True
    )
    assert sv_1c > 0.0

    # Prompt len = 4 -> commits chunk 1 after 12 decode steps (at generated_tokens == 13).
    # Set t_promo = 6.0 * sv_1c so it MUST wait 6 steps AFTER committing chunk 1 (i.e. step >= 18),
    # whereas retroactive phantom regret would credit 12 * sv_1c >= 6 * sv_1c immediately at step 12!
    # With max_new_tokens = 15 (only 2 steps after chunk 1 commit), promotions MUST be 0!
    drv = ContinuousBatchingDriver(
        eng,
        use_calibrated_amortization=True,
        controller_use_cuda_graph_model=True,
        t_promo_intercept_ms=6.0 * sv_1c,
        t_promo_slope_ms_per_chunk=0.0,
        max_concurrency=2,
        arrival_mode="logical_step",
    )
    res = drv.run(
        [
            RequestSpec(
                req_id=0,
                prompt_ids=[10, 11, 12, 13],  # 0 committed chunks initially; commits chunk 1 at decode step 12
                max_new_tokens=15,  # only 2 steps with 1 committed chunk -> regret = 2*sv_1c < 6*sv_1c
                arrival_step=0,
            )
        ]
    )
    assert res["promotions"] == 0, (
        "Ski-Rental credited retroactive phantom regret for decode steps spent at 0 committed chunks! "
        f"Expected promotions=0, got {res['promotions']}"
    )
    assert res["guard_a_skirental_blocks"] == 1


# ---------------------------------------------------------------------------
# R6-REG-10: Lazy prefix mount & SuffixKV slot decoupling (#11 §2.1)
# ---------------------------------------------------------------------------


def test_r6_reg_10_lazy_prefix_mount_and_suffix_kv_slot_decoupling() -> None:
    """With `default_prefix_ids=None` + `common_prefixes`, prefixes mount lazily on first
    arrival and detached dummy owners occupy ZERO user SuffixKV slots.
    """
    max_b = 4
    eng, cfg = _build_tiny_engine(
        "dualpage",
        promotion_policy="always_dual",
        max_batch_size=max_b,
        max_suffix_len=64,
        use_shared_kv=True,
        chunk_size=16,
    )
    # SuffixKV allocates ONLY max_batch_size + 1 (user slots + pad_slot)
    assert eng.shared_kv_cache is not None
    assert eng.shared_kv_cache.k_suffix.shape[1] == max_b + 1

    c = cfg.chunk_size
    p0 = ("lazy_p0",)
    p1 = ("lazy_p1",)
    p0_ids = list(range(10, 10 + c))
    p1_ids = list(range(50, 50 + c))

    attached_order: List[Tuple[Tuple[Any, ...], int]] = []
    orig_attach = eng.attach_shared_prefix

    def _spy_attach(pk: Tuple[Any, ...], *a: Any, **kw: Any) -> Dict[str, Any]:
        attached_order.append((tuple(pk), len(eng.ttt_backend._requests)))
        return orig_attach(pk, *a, **kw)

    eng.attach_shared_prefix = _spy_attach  # type: ignore[method-assign]

    # Fill ALL max_b=4 concurrent user slots across 2 lazy prefixes (would crash if owners kept user slots!)
    specs = [
        RequestSpec(req_id=0, prefix_key=p0, prompt_ids=p0_ids + [101, 102], max_new_tokens=8, arrival_step=0),
        RequestSpec(req_id=1, prefix_key=p0, prompt_ids=p0_ids + [103, 104], max_new_tokens=8, arrival_step=0),
        RequestSpec(req_id=2, prefix_key=p1, prompt_ids=p1_ids + [105, 106], max_new_tokens=4, arrival_step=3),
        RequestSpec(req_id=3, prefix_key=p1, prompt_ids=p1_ids + [107, 108], max_new_tokens=4, arrival_step=3),
    ]
    drv = ContinuousBatchingDriver(
        eng,
        default_prefix_ids=None,
        common_prefixes={p0: p0_ids, p1: p1_ids},
        auto_promote_shared_prefix=True,
        auto_promote_min_prefix_len=c,
        auto_promote_min_fanout=2,
        max_concurrency=max_b,
        arrival_mode="logical_step",
    )
    res = drv.run(specs)
    assert res["completed_requests"] == 4
    assert res["auto_promoted_prefixes"] == 2
    # p0 mounted at step 0 when 0 user reqs active; p1 mounted lazily at step 3 when 2 user reqs active!
    assert attached_order[0] == (p0, 0)
    assert attached_order[1] == (p1, 2)


# ---------------------------------------------------------------------------
# R6-REG-11: AST static scan forbidding banned hot-path calls & exact 40-field L1 schema
# ---------------------------------------------------------------------------


def test_r6_reg_11_ast_static_scan_and_40_field_l1_schema() -> None:
    """AST-scans all `src/dualpage/` production files for forbidden APIs and verifies
    exact 40-field L1 schema contract.
    """
    src_files = [
        DUALPAGE_ROOT / "src" / "dualpage" / "config.py",
        DUALPAGE_ROOT / "src" / "dualpage" / "manager.py",
        DUALPAGE_ROOT / "src" / "dualpage" / "baselines.py",
        DUALPAGE_ROOT / "src" / "dualpage" / "qwen3_engine.py",
        DUALPAGE_ROOT / "src" / "dualpage" / "serving_engine.py",
        DUALPAGE_ROOT / "src" / "dualpage" / "kernels" / "flash_dual_ttt.py",
    ]
    hotpath_only = {"qwen3_engine.py", "serving_engine.py"}

    for path in src_files:
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=str(path))
        for node in ast.walk(tree):
            # 1) mem_get_info banned everywhere in src/dualpage/
            if isinstance(node, ast.Attribute) and node.attr == "mem_get_info":
                pytest.fail(f"Forbidden `mem_get_info` attribute in {path.name}:{node.lineno}")
            if isinstance(node, ast.Name) and node.id == "mem_get_info":
                pytest.fail(f"Forbidden `mem_get_info` name in {path.name}:{node.lineno}")
            # 2) vram_budget_gib banned everywhere in src/dualpage/
            if isinstance(node, ast.Constant) and node.value == "vram_budget_gib":
                pytest.fail(f"Forbidden fake quota string `vram_budget_gib` in {path.name}:{node.lineno}")
            if isinstance(node, ast.Name) and node.id == "vram_budget_gib":
                pytest.fail(f"Forbidden fake quota var `vram_budget_gib` in {path.name}:{node.lineno}")
            # 3) enable_multi_anchor_slab & get_effective_weight_fp32 banned in serving hot paths
            if path.name in hotpath_only and isinstance(node, ast.Call):
                fn = node.func
                attr = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
                assert attr != "enable_multi_anchor_slab", (
                    f"Forbidden call `enable_multi_anchor_slab` in {path.name}:{node.lineno}"
                )
                assert attr != "get_effective_weight_fp32", (
                    f"Forbidden call `get_effective_weight_fp32` in {path.name}:{node.lineno}"
                )

    # 4) Verify enable_multi_anchor_slab hard-blocks on production Qwen3-4B dimensions (> 64 MiB)
    cfg_4b = DualPageConfig.qwen3_4b_6layer(anchor_pool_size=16)
    from dualpage.manager import DualPageStateManager

    # Instantiate lightweight dummy manager check via direct size guard test
    class _StubMgr:
        config = cfg_4b
        dtype = torch.bfloat16
        num_ttt_layers = 6

    with pytest.raises(RuntimeError, match="deprecated and disabled"):
        DualPageStateManager.enable_multi_anchor_slab(_StubMgr())  # type: ignore[arg-type]

    # 5) Exact 40 unique L1 required fields in serving_engine.R6_L1_REQUIRED_FIELDS
    assert len(R6_L1_REQUIRED_FIELDS) == 40
    assert len(set(R6_L1_REQUIRED_FIELDS)) == 40
    assert "vram_budget_gib" not in R6_L1_REQUIRED_FIELDS
    for must_have in (
        "profiler_backend",
        "bucket_taxonomy",
        "bar_height_basis",
        "itl_definition",
        "itl_p95_ms",
        "decode_step_tpot_p95_ms",
        "guard_a_crossover_blocks",
        "guard_a_skirental_blocks",
        "guard_b_vram_blocks",
        "guard_b_pool_fasttracks",
        "controller_total_us_per_step",
        "controller_decision_only_us_per_step",
    ):
        assert must_have in R6_L1_REQUIRED_FIELDS

    # Run a tiny serving pass and verify all 40 keys are emitted
    eng, _ = _build_tiny_engine("dualpage", promotion_policy="always_dual", use_shared_kv=False)
    drv = ContinuousBatchingDriver(eng, max_concurrency=2, arrival_mode="logical_step")
    out = drv.run([RequestSpec(req_id=0, prompt_ids=[1, 2, 3, 4], max_new_tokens=3)])
    missing = [k for k in R6_L1_REQUIRED_FIELDS if k not in out]
    assert not missing, f"ContinuousBatchingDriver.run() missing L1 keys: {missing}"


# ---------------------------------------------------------------------------
# R6-REG-12: Pre-admission Guard B2 exact `lookahead=2` never hijacks M3 (#58/#59)
# ---------------------------------------------------------------------------


def test_r6_reg_12_preadmit_b2_exact_lookahead2_never_hijacks_m3() -> None:
    """Reproduces exact L4 W3 subpage geometry (`sub_per_chunk=8, pool=96 subpages`):
    2x M3 (`3c` = 24+2 = 26 sub each -> 52 sub) are active when L #1 (`5c` = 40+2 = 42 sub) arrives.
    With exact `est_need = 40 + 2 = 42`, `52 + 42 = 94 <= 96`, so L #1 enters FIRST and ONLY
    L #1 (`5c > 3c`) is fast-tracked by post-admit Guard B2 — M3 is NEVER hijacked!
    """
    a100 = get_ncu_calibrated_hw_params("a100")
    c = 16
    p_phys = 2  # sub_per_chunk == 8 (exact L4/A100/Blackwell ratio!)
    eng, _ = _build_tiny_engine(
        "dualpage",
        promotion_policy="cost_aware",
        cost_aware_mode="skirental",
        max_batch_size=5,
        page_pool_size=12 * 8,  # 96 subpages (12 chunks)
        max_kv_len=256,
        max_suffix_len=128,
        use_shared_kv=True,
        chunk_size=c,
        physical_page_size=p_phys,
        hw_bw_hbm_gbs=a100["bw_hbm_gbs"],
        hw_bw_l2_gbs=a100["bw_l2_gbs"],
        hw_rho_l2=a100["rho_l2"],
        hw_t_launch_ms=a100["t_launch_ms"],
        hw_num_ttt_layers=2,
        enable_vram_guard=False,
        enable_pool_fasttrack_guard=True,
        pool_fasttrack_threshold=0.75,
        pool_fasttrack_min_chunks=3,
    )
    p_m3 = ("p_m3",)
    p_l = ("p_l",)
    common_prefs = {
        p_m3: list(range(10, 10 + c)),
        p_l: list(range(40, 40 + c)),
    }

    promoted_rids: List[int] = []
    orig_prom = eng.ttt_backend.promote_to_primal

    def _spy_prom(rid: int, *a: Any, **kw: Any) -> int:
        promoted_rids.append(int(rid))
        return orig_prom(rid, *a, **kw)

    eng.ttt_backend.promote_to_primal = _spy_prom  # type: ignore[method-assign]

    specs = [
        # 2x M3 (3c each -> 2 * 26 = 52 subpages)
        RequestSpec(req_id=0, prefix_key=p_m3, prompt_ids=common_prefs[p_m3] + list(range(100, 100 + 3 * c + 1)), max_new_tokens=6, arrival_step=0),
        RequestSpec(req_id=1, prefix_key=p_m3, prompt_ids=common_prefs[p_m3] + list(range(160, 160 + 3 * c + 1)), max_new_tokens=6, arrival_step=0),
        # 1x L (5c -> 40 + 2 = 42 subpages; 52 + 42 = 94 <= 96!)
        RequestSpec(req_id=2, prefix_key=p_l, prompt_ids=common_prefs[p_l] + list(range(220, 220 + 5 * c + 1)), max_new_tokens=6, arrival_step=1),
    ]
    drv = ContinuousBatchingDriver(
        eng,
        default_prefix_ids=None,
        common_prefixes=common_prefs,
        auto_promote_shared_prefix=True,
        auto_promote_min_prefix_len=c,
        auto_promote_min_fanout=1,
        use_calibrated_amortization=True,
        controller_use_cuda_graph_model=True,
        t_promo_intercept_ms=1e6,  # disable Ski-Rental so only Guard B2 can promote
        t_promo_slope_ms_per_chunk=0.0,
        max_concurrency=5,
        arrival_mode="logical_step",
    )
    res = drv.run(specs)
    assert res["completed_requests"] == 3
    assert promoted_rids == [2], f"Pre-admission Guard B2 hijacked M3 instead of fast-tracking 5c L! promoted={promoted_rids}"
    assert res["guard_b_pool_fasttracks"] == 1


# ---------------------------------------------------------------------------
# R6-REG-13: Per-capture CG pool delta ignores intervening lazy prefix VRAM (#57/#59)
# ---------------------------------------------------------------------------


def test_r6_reg_13_cg_graph_pool_delta_ignores_intervening_lazy_prefixes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifies `Qwen3DualPageEngine._begin_cg_capture_mem_delta` +
    `_record_cg_capture_mem_delta` accumulate only net per-capture GPU memory deltas,
    never misattributing intervening lazy shared-prefix allocations (`+2.09 GiB`) to
    `cg_graph_pool_vram_gib`.
    """
    eng, _ = _build_tiny_engine("dualpage", promotion_policy="always_dual", use_shared_kv=False)

    fake_res = [8 * (1024 ** 3)]
    fake_alloc = [8 * (1024 ** 3)]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev=None: None)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev=None: fake_res[0])
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda dev=None: fake_alloc[0])
    eng.device = torch.device("cuda:0")

    # Capture 1: bucketed decode capture adds +200 MiB
    snap1 = eng._begin_cg_capture_mem_delta()
    fake_res[0] += 200 * (1024 ** 2)
    fake_alloc[0] += 200 * (1024 ** 2)
    eng._record_cg_capture_mem_delta(snap1)

    # Intervening lazy prefix mounts & private anchors during serving: +2.09 GiB!
    fake_res[0] += int(2.09 * (1024 ** 3))
    fake_alloc[0] += int(2.09 * (1024 ** 3))

    # Capture 2: lazy single-anchor capture adds only +12 MiB
    snap2 = eng._begin_cg_capture_mem_delta()
    fake_res[0] += 12 * (1024 ** 2)
    fake_alloc[0] += 12 * (1024 ** 2)
    eng._record_cg_capture_mem_delta(snap2)

    expected_gib = (200 + 12) / 1024.0  # 0.207031 GiB, NOT 2.297 GiB!
    reported_gib = float(eng._cg_graph_pool_bytes) / (1024.0 ** 3)
    assert abs(reported_gib - expected_gib) < 1e-6, (
        f"cg_graph_pool_vram_gib polluted by intervening lazy prefixes: got {reported_gib:.6f} != {expected_gib:.6f}"
    )


# ---------------------------------------------------------------------------
# R6-REG-14: Concurrent Class V zero vram_epoch ping-pong & dynamic unblock (#79/#98/#102)
# ---------------------------------------------------------------------------


def test_r6_reg_14_concurrent_v_no_vram_epoch_pingpong_and_dynamic_unblock() -> None:
    """Verifies that:
    (A) 4 concurrent Class V requests hitting Guard B1 under steady live VRAM `0.85` do NOT
        ping-pong `vram_epoch` / `_poll_live_vram_util_frac` on every decode step;
    (B) When a structural VRAM drop (`0.85 -> 0.72`) occurs upon another request completing,
        previously blocked Class V requests immediately wake up and promote.
    """
    a100 = get_ncu_calibrated_hw_params("a100")
    c = 16
    probe_cfg = DualPageConfig.tiny_test(
        chunk_size=c,
        hw_bw_hbm_gbs=a100["bw_hbm_gbs"],
        hw_bw_l2_gbs=a100["bw_l2_gbs"],
        hw_rho_l2=a100["rho_l2"],
        hw_t_launch_ms=a100["t_launch_ms"],
        hw_num_ttt_layers=2,
    )
    sv_1c = probe_cfg.estimate_saved_ms_per_step(
        c, 1, g_dual=1, g_primal=1, shared_anchor_groups=1, per_request=True, use_cuda_graph=True, internal_track=True
    )
    assert sv_1c > 0.0

    # --- Part A: 4 concurrent Class V requests over 25 decode steps (zero ping-pong!) ---
    eng_a, _ = _build_tiny_engine(
        "dualpage",
        promotion_policy="cost_aware",
        cost_aware_mode="skirental",
        max_batch_size=6,
        page_pool_size=64,
        use_shared_kv=True,
        chunk_size=c,
        physical_page_size=c,
        hw_bw_hbm_gbs=a100["bw_hbm_gbs"],
        hw_bw_l2_gbs=a100["bw_l2_gbs"],
        hw_rho_l2=a100["rho_l2"],
        hw_t_launch_ms=a100["t_launch_ms"],
        hw_num_ttt_layers=2,
        enable_vram_guard=True,
        enable_pool_fasttrack_guard=False,
    )
    prefs_a = {("pv", i): list(range(10 + i * 20, 10 + i * 20 + c)) for i in range(4)}
    specs_a = [
        RequestSpec(
            req_id=i,
            prefix_key=("pv", i),
            prompt_ids=prefs_a[("pv", i)] + list(range(200 + i * 30, 200 + i * 30 + c + 1)),
            max_new_tokens=25,
            arrival_step=0,
            expected_remaining_steps=None,
        )
        for i in range(4)
    ]
    drv_a = ContinuousBatchingDriver(
        eng_a,
        default_prefix_ids=None,
        common_prefixes=prefs_a,
        auto_promote_shared_prefix=True,
        auto_promote_min_prefix_len=c,
        auto_promote_min_fanout=1,
        vram_util_frac=0.85,
        use_live_vram_util=True,
        use_calibrated_amortization=True,
        controller_use_cuda_graph_model=True,
        t_promo_intercept_ms=3.0 * sv_1c,
        t_promo_slope_ms_per_chunk=0.0,
        max_concurrency=6,
        arrival_mode="logical_step",
    )
    poll_calls_a = 0

    def _fake_poll_steady(use_live: bool) -> float:
        nonlocal poll_calls_a
        poll_calls_a += 1
        return 0.85

    drv_a._poll_live_vram_util_frac = _fake_poll_steady  # type: ignore[method-assign]
    res_a = drv_a.run(specs_a)
    assert res_a["guard_b_vram_blocks"] == 4
    assert res_a["promotions"] == 0
    # Structural events: 1 init + 4 lazy prefix mounts + 4 admissions + 4 completions = 13;
    # plus at most 1-2 Guard B1 polls across ALL 24 decode steps (old ping-pong was > 90 calls!).
    assert poll_calls_a <= 18, f"Guard B1 vram_epoch ping-pong detected! total polls={poll_calls_a}"

    # --- Part B: Dynamic unblock when VRAM drops (0.85 -> 0.72) on completion of short req ---
    eng_b, _ = _build_tiny_engine(
        "dualpage",
        promotion_policy="cost_aware",
        cost_aware_mode="skirental",
        max_batch_size=6,
        page_pool_size=64,
        use_shared_kv=True,
        chunk_size=c,
        physical_page_size=c,
        hw_bw_hbm_gbs=a100["bw_hbm_gbs"],
        hw_bw_l2_gbs=a100["bw_l2_gbs"],
        hw_rho_l2=a100["rho_l2"],
        hw_t_launch_ms=a100["t_launch_ms"],
        hw_num_ttt_layers=2,
        enable_vram_guard=True,
        enable_pool_fasttrack_guard=False,
    )
    prefs_b = {("pvb", i): list(range(10 + i * 20, 10 + i * 20 + c)) for i in range(3)}
    specs_b = [
        RequestSpec(req_id=0, prefix_key=("pvb", 0), prompt_ids=prefs_b[("pvb", 0)] + list(range(200, 200 + c + 1)), max_new_tokens=16, arrival_step=0),
        RequestSpec(req_id=1, prefix_key=("pvb", 1), prompt_ids=prefs_b[("pvb", 1)] + list(range(230, 230 + c + 1)), max_new_tokens=16, arrival_step=0),
        # Short request exits at step 8 -> triggers structural free -> VRAM drops 0.85 -> 0.72!
        RequestSpec(req_id=2, prefix_key=("pvb", 2), prompt_ids=prefs_b[("pvb", 2)] + [301, 302], max_new_tokens=8, arrival_step=0),
    ]
    drv_b = ContinuousBatchingDriver(
        eng_b,
        default_prefix_ids=None,
        common_prefixes=prefs_b,
        auto_promote_shared_prefix=True,
        auto_promote_min_prefix_len=c,
        auto_promote_min_fanout=1,
        vram_util_frac=0.85,
        use_live_vram_util=True,
        use_calibrated_amortization=True,
        controller_use_cuda_graph_model=True,
        t_promo_intercept_ms=3.0 * sv_1c,
        t_promo_slope_ms_per_chunk=0.0,
        max_concurrency=6,
        arrival_mode="logical_step",
    )
    orig_free_b = eng_b.free_request
    vram_dropped = [False]

    def _spy_free_b(rid: int) -> None:
        orig_free_b(rid)
        if rid == 2:
            vram_dropped[0] = True

    eng_b.free_request = _spy_free_b  # type: ignore[method-assign]
    drv_b._poll_live_vram_util_frac = lambda use_live: (0.72 if vram_dropped[0] else 0.85)  # type: ignore[method-assign]
    res_b = drv_b.run(specs_b)
    assert vram_dropped[0] is True
    assert res_b["promotions"] == 2, f"Class V failed to dynamically unblock after VRAM dropped! res={res_b}"
    assert res_b["guard_b_vram_blocks"] == 0


