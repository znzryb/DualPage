"""Round 6 Empirical Reproduction Audit — CPU (0-CU) Deterministic Repro Harness.

Owned exclusively by `verifier` (strict 4-role isolation).
These 6 tests originally reproduced the 6 offline-provable defects discovered
during the DualPage code/paper audit BEFORE production remediation. Probes
R-CPU-1 through R-CPU-5 have since been fixed and are guarded by positive
post-fix assertions in `tests/test_r6_remediation_regressions.py`; they are
marked `@pytest.mark.xfail(strict=True)` here so that the artifact test suite
passes cleanly while immediately failing (XPASS) if any historical bug regresses.
Probe R-CPU-6 remains an active passing audit of archived Round 4 L4/A100/RTX
`ncu`-informed calibration numbers:

  - R-CPU-1: `serving_engine.py:719` unconditional `snapshot_request()` clones full
    fast-weight matrices on non-rollback workloads (`rollback_at_step=None`) for
    `CoWPLLMFP32Baseline` (`cid != 0`) and `CoWRWTTTBaseline` (even `cid == 0`).
  - R-CPU-2: `serving_engine.py:1073` serving rollback leaves `kv_cache.seq_lens` /
    `shared_kv_cache.suffix_lens` / `generated_tokens` unrestored AND silently turns
    into a no-op if a DualPage request was promoted before `rollback_at_step`.
  - R-CPU-3: `config.py:420` Guard 3 fail-open returns `(True, "ok")` when
    `saved_ms == 0.0` (Dual faster than Primal), plus exact 99.6 MB/layer DRAM
    formula mismatch between `config.py:322-345` and `r5_ablations.py:827-846`.
  - R-CPU-4: experiment specification `r5_ablations.py` `ktel.get("n_spills", 0)` always returns `0`
    on nested `{"kernels": {k: {"n_spills": 12}}}`, AND `validate_a1_cross_mode_invariants`
    passes when rows are unpaired, duplicated/overwritten, or incomplete.
  - R-CPU-5: `qwen3_engine.py:2439` `promote_request_async` immediately calls
    `finish_async_promotion` (zero overlap, blocking sync) while reporting `async=True`,
    AND `serving_engine.py:985-1026` decision timer excludes `.item()` sync and
    `estimate_saved_ms_per_step()`.
  - R-CPU-6: `plot_r4_figures.calibrate_ncu_informed_model()` drops L4 held-out R²
    from `0.95629` to `0.81341` (`-0.1429`), while preserving A100 (`0.98196`) and
    RTX PRO 6000 Blackwell (`0.96966`).
"""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path
from typing import Any, Dict, List

import pytest
import torch

from dualpage.config import DualPageConfig
from dualpage.kernels.flash_dual_ttt import get_kernel_telemetry
from dualpage.qwen3_engine import Qwen3DualPageEngine
from dualpage.serving_engine import ContinuousBatchingDriver, RequestSpec
from r2_utils import load_shared_qwen3
from r4_hw_profiling_and_model import AnchorDualModelParams
import plot_r4_figures
import r5_ablations


DUALPAGE_ROOT = Path(__file__).resolve().parents[1]


def _build_synthetic_engine(
    backend: str,
    *,
    promotion_policy: str = "always_dual",
    fixed_merge_k: int = 2,
    max_batch_size: int = 8,
    max_kv_len: int = 128,
    use_shared_kv: bool = True,
) -> tuple[Qwen3DualPageEngine, DualPageConfig]:
    device = torch.device("cpu")
    dtype = torch.float32
    model, base_cfg, conv_w, proj_w, _ = load_shared_qwen3(
        "synthetic", device, dtype, synthetic=True, load_ttt_weights=False
    )
    cfg = DualPageConfig.tiny_test(
        chunk_size=base_cfg.chunk_size,
        physical_page_size=base_cfg.chunk_size,
        page_pool_size=max_batch_size * 12 + 16,
        anchor_pool_size=12,
        max_batch_size=max_batch_size,
        max_pages_per_request=12,
        promotion_policy=promotion_policy,
        fixed_merge_k=fixed_merge_k,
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
        eng.register_shared_prefix_cache(max_suffix_len=max_kv_len)
    return eng, cfg


# ---------------------------------------------------------------------------
# R-CPU-1: Unconditional snapshot_request() clones full fast weights on rb=0
# ---------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason="Historical pre-fix reproduction probe; remediated and guarded by test_r6_remediation_regressions.py",
)
def test_r_cpu_1_unconditional_snapshot_request_clones_on_non_rollback() -> None:
    """Reproduces P0 bug at `serving_engine.py:719-720` & `baselines.py:1989,1475`.

    Even when EVERY request has `rollback_at_step=None` (zero rollbacks) and ZERO
    divergent post-fork chunk commits occur, `ContinuousBatchingDriver._finalize_admitted`
    unconditionally invokes `snapshot_request()`, causing:
      - `CoWPLLMFP32Baseline` (`cid != 0`) to clone all FP32 fast-weight layers per req;
      - `CoWRWTTTBaseline` to clone all fast-weight layers per req even when `cid == 0`;
      - `DualPageStateManager` to allocate 0 snapshot bytes (has no `snapshot_request`).
    """
    # 1) CoWPLLMFP32Baseline on shared-prefix workload with rollback_at_step=None & 0 divergent commits
    eng_cow_pllm, cfg = _build_synthetic_engine("cow_pllm_fp32", max_batch_size=8, use_shared_kv=True)
    c = cfg.chunk_size
    p_key = ("shared_p0",)
    p_ids = list(range(10, 10 + 2 * c))  # 2 chunks -> shared anchor cid != 0
    specs_shared = [
        RequestSpec(
            req_id=i,
            prompt_ids=p_ids + [20 + i, 21 + i],  # suffix len 2 << c -> 0 private chunk commits
            max_new_tokens=3,
            arrival_step=0,
            prefix_key=p_key,
            rollback_at_step=None,  # ZERO rollbacks!
        )
        for i in range(4)
    ]

    orig_snap_pllm = eng_cow_pllm.ttt_backend.snapshot_request
    snap_calls_pllm = 0
    peak_snap_bytes_pllm = 0

    def _spy_snap_pllm(req_id: int) -> None:
        nonlocal snap_calls_pllm, peak_snap_bytes_pllm
        orig_snap_pllm(req_id)
        snap_calls_pllm += 1
        cur_bytes = sum(
            t.numel() * t.element_size()
            for snaps in eng_cow_pllm.ttt_backend._snapshots.values()
            for t in snaps
        )
        peak_snap_bytes_pllm = max(peak_snap_bytes_pllm, cur_bytes)

    eng_cow_pllm.ttt_backend.snapshot_request = _spy_snap_pllm  # type: ignore[method-assign]
    drv_pllm = ContinuousBatchingDriver(
        eng_cow_pllm,
        default_prefix_ids={p_key: p_ids},
        max_concurrency=4,
        arrival_mode="logical_step",
    )
    res_pllm = drv_pllm.run(specs_shared)

    expected_one_fp32_req_bytes = eng_cow_pllm.ttt_backend.num_ttt_layers * cfg.d_model * cfg.d_ff * 4
    assert res_pllm["rollbacks"] == 0
    # Exactly 1 shared prefix anchor created; ZERO per-request divergent CoW copies!
    assert eng_cow_pllm.ttt_backend._cow_copies == 1
    # BUG REPRODUCED: 4 unnecessary full FP32 clones allocated while all 4 requests are active!
    assert snap_calls_pllm == 4
    assert peak_snap_bytes_pllm == 4 * expected_one_fp32_req_bytes

    # 2) CoWRWTTTBaseline clones even with NO shared prefix (cid == 0) and rollback_at_step=None!
    eng_cow_rw, cfg_rw = _build_synthetic_engine("cow_rw_ttt_bf16", max_batch_size=8, use_shared_kv=False)
    specs_disjoint = [
        RequestSpec(
            req_id=i,
            prompt_ids=[30 + i, 31 + i, 32 + i],  # < chunk_size -> cid == 0 (base W_0)
            max_new_tokens=3,
            arrival_step=0,
            rollback_at_step=None,
        )
        for i in range(3)
    ]
    orig_snap_rw = eng_cow_rw.ttt_backend.snapshot_request
    snap_calls_rw = 0
    peak_snap_bytes_rw = 0

    def _spy_snap_rw(req_id: int) -> None:
        nonlocal snap_calls_rw, peak_snap_bytes_rw
        orig_snap_rw(req_id)
        snap_calls_rw += 1
        cur_bytes = sum(
            t.numel() * t.element_size()
            for snaps in eng_cow_rw.ttt_backend._snapshots.values()
            for t in snaps
        )
        peak_snap_bytes_rw = max(peak_snap_bytes_rw, cur_bytes)

    eng_cow_rw.ttt_backend.snapshot_request = _spy_snap_rw  # type: ignore[method-assign]
    drv_rw = ContinuousBatchingDriver(eng_cow_rw, max_concurrency=3, arrival_mode="logical_step")
    res_rw = drv_rw.run(specs_disjoint)

    expected_one_rw_req_bytes = eng_cow_rw.ttt_backend.num_ttt_layers * cfg_rw.d_model * cfg_rw.d_ff * 4  # cpu float32
    assert res_rw["rollbacks"] == 0
    assert snap_calls_rw == 3
    assert peak_snap_bytes_rw == 3 * expected_one_rw_req_bytes

    # 3) Asymmetry: DualPageStateManager has no snapshot_request (0 phantom bytes)
    eng_dp, _ = _build_synthetic_engine("dualpage", max_batch_size=8, use_shared_kv=True)
    assert not hasattr(eng_dp.ttt_backend, "snapshot_request")


# ---------------------------------------------------------------------------
# R-CPU-2: Online serving rollback omits KV/pos restore & no-ops after promo
# ---------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason="Historical pre-fix reproduction probe; remediated and guarded by test_r6_remediation_regressions.py",
)
def test_r_cpu_2_serving_rollback_leaves_kv_unrestored_and_noops_after_promotion() -> None:
    """Reproduces P0/P1 bug at `serving_engine.py:1073-1096`.

    Part A: During online rollback of an un-promoted DualPage request, `rollback_request`
    rewinds committed TTT pages, but `kv_cache.seq_lens` (and `shared_kv_cache.suffix_lens`)
    and `st.generated_tokens` are NEVER rewound.
    Part B: If a request promotes to a Primal anchor BEFORE `rollback_at_step`, `cur_m`
    resets to `0`, `target_m = min(saved_rollback_pages, 0) == 0`, and `anchor_id` is NOT
    restored to the pre-promotion anchor — turning rollback into a silent no-op.
    """
    # Part A: Un-promoted DualPage rollback leaves KV cache & generated_tokens untouched
    eng_a, cfg_a = _build_synthetic_engine("dualpage", promotion_policy="always_dual", use_shared_kv=True)
    c = cfg_a.chunk_size  # 16
    p_key = ("rb_p0",)
    p_ids = list(range(10, 10 + c))  # 1 chunk prefix
    rb_step = c + 2  # crosses 1 extra chunk commit during decode before rollback
    spec_a = RequestSpec(
        req_id=1,
        prompt_ids=p_ids + [50, 51],
        max_new_tokens=rb_step + 2,
        arrival_step=0,
        prefix_key=p_key,
        rollback_at_step=rb_step,
        rollback_steps=c,
    )

    tb_a = eng_a.ttt_backend
    orig_rb_a = tb_a.rollback_request
    observed_a: Dict[str, Any] = {}

    def _spy_rb_a(req_id: int, to_page_count: int) -> None:
        slot = tb_a._get_meta(req_id).slot_id
        observed_a["pages_before"] = tb_a.get_num_committed_pages(req_id)
        observed_a["target_pages"] = to_page_count
        observed_a["kv_seq_before"] = int(eng_a.kv_cache.seq_lens[slot].item())
        observed_a["shared_suf_before"] = int(eng_a.shared_kv_cache.suffix_lens[slot].item())
        orig_rb_a(req_id, to_page_count)
        observed_a["pages_after"] = tb_a.get_num_committed_pages(req_id)
        observed_a["kv_seq_after"] = int(eng_a.kv_cache.seq_lens[slot].item())
        observed_a["shared_suf_after"] = int(eng_a.shared_kv_cache.suffix_lens[slot].item())

    tb_a.rollback_request = _spy_rb_a  # type: ignore[method-assign]
    drv_a = ContinuousBatchingDriver(
        eng_a,
        default_prefix_ids={p_key: p_ids},
        max_concurrency=4,
        arrival_mode="logical_step",
    )
    res_a = drv_a.run([spec_a])

    assert res_a["rollbacks"] == 1
    assert observed_a["pages_before"] > observed_a["pages_after"] == observed_a["target_pages"]
    # BUG REPRODUCED: KV cache positions were NOT rewound at all!
    assert observed_a["kv_seq_after"] == observed_a["kv_seq_before"]
    assert observed_a["shared_suf_after"] == observed_a["shared_suf_before"]
    assert observed_a["shared_suf_after"] >= rb_step  # never rewound by rollback_steps

    # Part B: Promoted-before-rollback becomes silent no-op (anchor_id not restored, cur_m == 0)
    eng_b, cfg_b = _build_synthetic_engine(
        "dualpage",
        promotion_policy="fixed_k",
        fixed_merge_k=1,
        use_shared_kv=False,
    )
    c_b = cfg_b.chunk_size  # 16
    spec_b = RequestSpec(
        req_id=2,
        prompt_ids=list(range(10, 10 + c_b - 2)),  # 2 tokens shy of chunk 1 -> promotes during decode at step 2!
        max_new_tokens=8,
        arrival_step=0,
        rollback_at_step=6,  # fires AFTER decode-time promotion has moved state into new Primal anchor
        rollback_steps=5,
    )

    tb_b = eng_b.ttt_backend
    orig_prom_b = tb_b.promote_to_primal
    orig_rb_b = tb_b.rollback_request
    observed_b: Dict[str, Any] = {}

    def _spy_prom_b(req_id: int, *args: Any, **kwargs: Any) -> Any:
        observed_b["anchor_before_prom"] = tb_b._get_meta(req_id).anchor_id
        out = orig_prom_b(req_id, *args, **kwargs)
        observed_b["anchor_after_prom"] = tb_b._get_meta(req_id).anchor_id
        return out

    def _spy_rb_b(req_id: int, to_page_count: int) -> None:
        observed_b["rb_cur_m"] = tb_b.get_num_committed_pages(req_id)
        observed_b["rb_target_m"] = to_page_count
        observed_b["anchor_before_rb"] = tb_b._get_meta(req_id).anchor_id
        orig_rb_b(req_id, to_page_count)
        observed_b["anchor_after_rb"] = tb_b._get_meta(req_id).anchor_id

    tb_b.promote_to_primal = _spy_prom_b  # type: ignore[method-assign]
    tb_b.rollback_request = _spy_rb_b  # type: ignore[method-assign]
    drv_b = ContinuousBatchingDriver(eng_b, max_concurrency=4, async_promotion=False, arrival_mode="logical_step")
    res_b = drv_b.run([spec_b])

    assert res_b["promotions"] == 1
    assert res_b["rollbacks"] == 1
    assert observed_b["anchor_after_prom"] != observed_b["anchor_before_prom"]
    # BUG REPRODUCED: post-promotion rollback sees cur_m == 0, rewinds 0 pages, leaves promoted anchor intact!
    assert observed_b["rb_cur_m"] == 0
    assert observed_b["rb_target_m"] == 0
    assert observed_b["anchor_after_rb"] == observed_b["anchor_after_prom"]
    assert observed_b["anchor_after_rb"] != observed_b["anchor_before_prom"]


# ---------------------------------------------------------------------------
# R-CPU-3: Guard 3 fail-open bug + 99.6 MB/layer DRAM formula mismatch
# ---------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason="Historical pre-fix reproduction probe; remediated and guarded by test_r6_remediation_regressions.py",
)
def test_r_cpu_3_guard3_fail_open_and_dram_formula_mismatch() -> None:
    """Reproduces P0/P1 defects in `config.py:322-345,420` vs `r5_ablations.py:541,827`.

    Part A: When Dual is strictly faster than Primal (`saved_ms == 0.0`), Guard 3
    (`config.py:420`: `and float(saved_ms_per_step) > 0.0`) fails open and returns
    `(True, "ok")`, even for `remaining_expected_steps=1`. `r5_ablations.py` explicitly
    relies on this bug for `dp_ca_wo_crossover`.
    Part B: Live controller (`config.py:330,341`) and R5 A3a (`r5_ablations.py:836,843`)
    differ in `dram_primal - dram_dual` by exactly 1 FP32 matrix (`99,614,720 B` = `95.0 MiB`
    per layer on Qwen3-4B).
    """
    hp = r5_ablations.get_calibrated_hw_params("a100")
    cfg_wo_g1 = DualPageConfig.qwen3_4b_6layer(
        promotion_policy="cost_aware",
        enable_crossover_guard=False,
        enable_vram_guard=True,
        enable_amortization_guard=True,
        promo_latency_ms=hp["seed_promo_latency_ms"],
        hw_bw_hbm_gbs=hp["bw_hbm_gbs"],
        hw_bw_l2_gbs=hp["bw_l2_gbs"],
        hw_rho_l2=hp["rho_l2"],
        hw_t_launch_ms=hp["t_launch_ms"],
        hw_num_ttt_layers=6,
    )

    # Part A: At 1024 tokens (B_a=4), Dual is strictly faster than Primal -> saved_ms == 0.0
    t_dual, t_primal = cfg_wo_g1.estimate_dual_and_primal_step_ms(
        committed_tokens=1024, active_batch=4, g_dual=4, g_primal=4, shared_anchor_groups=1
    )
    assert t_dual < t_primal, "At 1024 tok B_a=4, Dual must be faster than Primal"
    saved_ms = cfg_wo_g1.estimate_saved_ms_per_step(
        committed_tokens=1024, active_batch=4, g_dual=4, g_primal=4, shared_anchor_groups=1, per_request=True
    )
    assert saved_ms == 0.0

    # BUG REPRODUCED: Guard 3 is ENABLED, remaining_expected_steps=1, saved_ms=0.0, yet it returns (True, "ok")!
    dec, reason = cfg_wo_g1.evaluate_cost_aware_decision(
        committed_tokens=1024,
        batch_sharing_anchor=4,
        remaining_expected_steps=1,
        promo_latency_ms=hp["seed_promo_latency_ms"],
        saved_ms_per_step=saved_ms,
        vram_util_frac=0.50,
    )
    assert (dec, reason) == (True, "ok")

    # Confirm r5_ablations.py comment explicitly relies on this fail-open behavior
    r5_src = (DUALPAGE_ROOT / "experiments" / "r5_ablations.py").read_text(encoding="utf-8")
    assert "saved_ms == 0.0" in r5_src and "dp_ca_wo_crossover" in r5_src

    # Part B: Exact 1-matrix (4 * 2560 * 9728 = 99,614,720 B/layer) DRAM delta mismatch
    cfg_1l = DualPageConfig.qwen3_4b_6layer(
        hw_bw_hbm_gbs=hp["bw_hbm_gbs"],
        hw_bw_l2_gbs=hp["bw_l2_gbs"],
        hw_rho_l2=hp["rho_l2"],
        hw_t_launch_ms=hp["t_launch_ms"],
        hw_num_ttt_layers=1,
    )
    td_cfg, tp_cfg = cfg_1l.estimate_dual_and_primal_step_ms(
        committed_tokens=2048, active_batch=4, g_dual=4, g_primal=4, shared_anchor_groups=1
    )
    params = AnchorDualModelParams(
        bw_hbm_gbs=hp["bw_hbm_gbs"],
        bw_l2_gbs=hp["bw_l2_gbs"],
        rho_l2=hp["rho_l2"],
        t_launch_ms=hp["t_launch_ms"],
    )
    td_r5, tp_r5 = r5_ablations.predict_non_cancelling_layer_ms(
        params,
        batch_size=4,
        context_len=2048,
        g_dual=4,
        g_primal=4,
        d_model=2560,
        d_ff=9728,
        b_w=4,
        ttt_proj=True,
    )
    # In config.py: dram_primal - dram_dual includes (gp - ga)*m_w = 3*m_w (no separate m_w0).
    # In r5_ablations.py: dram_primal - dram_dual includes gp*m_delta = 4*m_w (m_w0 cancels).
    # Exact difference in (t_primal - t_dual) per layer = 1 * m_w / (bw_hbm * 1e6) ms!
    expected_m_w_bytes = 4.0 * 2560.0 * 9728.0  # 99,614,720 B = 95.0 MiB
    expected_delta_ms = (expected_m_w_bytes / 1e9) / hp["bw_hbm_gbs"] * 1000.0
    actual_delta_ms = (tp_r5 - td_r5) - (tp_cfg - td_cfg)
    assert expected_m_w_bytes == 99_614_720.0
    assert abs(actual_delta_ms - expected_delta_ms) < 1e-6


# ---------------------------------------------------------------------------
# R-CPU-4: experiment specification n_spills always 0 & validate_a1_cross_mode_invariants leaks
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


@pytest.mark.xfail(
    strict=True,
    reason="Historical pre-fix reproduction probe; remediated and guarded by test_r6_remediation_regressions.py",
)
def test_r_cpu_4_n_spills_always_zero_and_a1_qc_leaks() -> None:
    """Reproduces P1 bugs in experiment specification `r5_ablations.py`:

    Part A: `get_kernel_telemetry()` returns nested `{"kernels": {name: {"n_spills": ...}}}`
    with NO top-level `"n_spills"`; `r5_ablations.py` calls `ktel.get("n_spills", 0)` which
    silently returns `0` even when a kernel has `n_spills=12`.
    Part B: `validate_a1_cross_mode_invariants(require_cuda_pairs=True)` passes silently when:
      (1) an orphan half-paired (`eager`-only) config is present;
      (2) a duplicate `(B, L, G, exec_mode)` row overwrites a violating earlier row;
      (3) only 1 pair is present instead of a full expected config grid.
    """
    # Part A: Top-level ktel.get("n_spills", 0) ignores nested kernels[...]["n_spills"]
    real_tel = get_kernel_telemetry()
    assert "kernels" in real_tel and "n_spills" not in real_tel

    r5_src = (DUALPAGE_ROOT / "experiments" / "r5_ablations.py").read_text(encoding="utf-8")
    assert 'ktel.get("n_spills", 0)' in r5_src

    mock_spilled_ktel = {
        "triton_available": True,
        "cuda_available": True,
        "kernels": {"flash_dual_ttt_split": {"n_spills": 12, "n_regs": 128}},
    }
    # BUG REPRODUCED: returns 0 despite 12 register spills!
    assert mock_spilled_ktel.get("n_spills", 0) == 0

    # Part B-1: Orphan unpaired row (missing cuda_graph for B1_L1024_G1) silently passes!
    pair_ok = _make_valid_cupti_pair(8, 4096, 1)
    orphan_eag = _make_valid_cupti_pair(1, 1024, 1)[0]
    res_unpaired = r5_ablations.validate_a1_cross_mode_invariants(
        pair_ok + [orphan_eag], require_cuda_pairs=True
    )
    assert res_unpaired["passed"] is True
    assert res_unpaired["num_pairs_checked"] == 1

    # Part B-2: Duplicate row overwrites violating earlier row and silently passes!
    bad_eag = dict(pair_ok[0], host_python_dispatch_ms=0.01)  # violates host bubble rule if kept
    res_bad_alone = r5_ablations.validate_a1_cross_mode_invariants(
        [bad_eag, pair_ok[1]], require_cuda_pairs=True
    )
    assert res_bad_alone["passed"] is False  # confirms bad_eag is genuinely violating
    res_dup_overwrite = r5_ablations.validate_a1_cross_mode_invariants(
        [bad_eag, pair_ok[0], pair_ok[1]], require_cuda_pairs=True
    )
    # BUG REPRODUCED: duplicate good row overwrites bad_eag in `by_cfg` and QC passes!
    assert res_dup_overwrite["passed"] is True

    # Part B-3: Signature lacks `expected_configs` parameter (1 pair passes as if full grid)
    sig = inspect.signature(r5_ablations.validate_a1_cross_mode_invariants)
    assert "expected_configs" not in sig.parameters
    res_single = r5_ablations.validate_a1_cross_mode_invariants(pair_ok, require_cuda_pairs=True)
    assert res_single["passed"] is True and res_single["num_pairs_checked"] == 1


# ---------------------------------------------------------------------------
# R-CPU-5: Fake zero-overlap async promotion & narrow controller timer scope
# ---------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason="Historical pre-fix reproduction probe; remediated and guarded by test_r6_remediation_regressions.py",
)
def test_r_cpu_5_fake_async_promotion_and_narrow_controller_timer() -> None:
    """Reproduces P1 bugs in `qwen3_engine.py:2439-2447` & `serving_engine.py:985-1026`.

    Part A: `promote_request_async()` immediately calls `finish_async_promotion()` on
    the very next line with zero overlapped decode steps, while returning `async=True`.
    Part B: `controller_decision_ns_total` timer wraps ONLY `should_promote_to_primal()`,
    excluding VRAM polling, `anchor_counts`, GPU->CPU `.item()` sync, and
    `estimate_saved_ms_per_step()`.
    """
    # Part A: Runtime & source proof of zero-overlap promote_request_async
    eng, cfg = _build_synthetic_engine("dualpage", promotion_policy="cost_aware", use_shared_kv=False)
    c = cfg.chunk_size
    eng.register_request(0, reserve_pages=4)
    eng.prefill(torch.arange(10, 10 + c + 2, dtype=torch.long), req_id=0)

    call_log: List[str] = []
    orig_start = eng.start_async_promotion
    orig_finish = eng.finish_async_promotion

    def _spy_start(*args: Any, **kwargs: Any) -> Any:
        call_log.append("start")
        return orig_start(*args, **kwargs)

    def _spy_finish(*args: Any, **kwargs: Any) -> Any:
        call_log.append("finish")
        return orig_finish(*args, **kwargs)

    eng.start_async_promotion = _spy_start  # type: ignore[method-assign]
    eng.finish_async_promotion = _spy_finish  # type: ignore[method-assign]

    res = eng.promote_request_async(0)
    # BUG REPRODUCED: start -> immediate finish with zero decode steps in between!
    assert call_log == ["start", "finish"]
    assert res["promoted"] is True
    # On CUDA, finish_async_promotion immediately blocks on done_ev.synchronize() yet reports async=True
    prom_async_src = inspect.getsource(Qwen3DualPageEngine.promote_request_async)
    fin_async_src = inspect.getsource(Qwen3DualPageEngine.finish_async_promotion)
    assert "self.start_async_promotion(" in prom_async_src
    assert "return self.finish_async_promotion(handle)" in prom_async_src
    assert "done_ev.synchronize()" in fin_async_src
    assert '"async": True' in fin_async_src

    # Part B: Source/AST proof that dec_t0 wraps ONLY should_promote_to_primal
    run_src = inspect.getsource(ContinuousBatchingDriver.run)
    idx_item = run_src.index(".num_committed_pages[m_meta.slot_id].item()")
    idx_est = run_src.index("estimate_saved_ms_per_step(")
    idx_t0 = run_src.index("dec_t0 = time.perf_counter_ns()")
    idx_call = run_src.index("should_promote_to_primal(")
    idx_t1 = run_src.index("controller_decision_ns_total += time.perf_counter_ns() - dec_t0")

    # BUG REPRODUCED: .item() sync and estimate_saved_ms_per_step occur strictly BEFORE dec_t0!
    assert idx_item < idx_est < idx_t0 < idx_call < idx_t1
    timed_block = run_src[idx_t0:idx_t1]
    assert "estimate_saved_ms_per_step" not in timed_block
    assert ".item()" not in timed_block
    assert "_poll_live_vram_util_frac" not in timed_block


# ---------------------------------------------------------------------------
# R-CPU-6: L4 ncu-informed calibration collapses held-out R² (0.9563 -> 0.8134)
# ---------------------------------------------------------------------------


def test_r_cpu_6_l4_ncu_calibration_drops_heldout_r2() -> None:
    """Reproduces P0 paper contradiction on archived Round 4 hardware model data.

    `03_overview_model.tex:48`, `07_evaluation.tex:33`, and `docs/report/main.tex:616`
    claim `ncu`-informed calibration preserves L4 held-out R² at `0.9563`. Running
    `plot_r4_figures.calibrate_ncu_informed_model()` directly on the archived Round 4
    JSONLs proves L4 held-out R² actually drops to `0.81341` (`-0.1429`), whereas A100
    (`0.98196`) and RTX PRO 6000 Blackwell (`0.96966`) ARE genuinely preserved.
    """
    results: Dict[str, Dict[str, Any]] = {}
    for gpu in ("l4_gate", "a100", "g4"):
        hw_dir = DUALPAGE_ROOT / "results" / "round4" / gpu / "hw_model"
        hw_sum = json.loads((hw_dir / "r4_hw_summary.json").read_text(encoding="utf-8"))
        hw_recs = [
            json.loads(line)
            for line in (hw_dir / "r4_hw_records.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        results[gpu] = plot_r4_figures.calibrate_ncu_informed_model(hw_sum, hw_recs)

    # BUG REPRODUCED on L4: held-out R² drops from 0.95629 to 0.81341!
    l4_lo = results["l4_gate"]["latency_only"]
    l4_ni = results["l4_gate"]["ncu_informed"]
    assert abs(l4_lo["heldout_r2"] - 0.95629) < 1e-4
    assert abs(l4_ni["heldout_r2"] - 0.81341) < 1e-4
    assert (l4_lo["heldout_r2"] - l4_ni["heldout_r2"]) > 0.14
    assert abs(l4_ni["ncu_dram_mape_pct"] - 7.500) < 0.05

    # Contrast: A100 and RTX PRO 6000 Blackwell held-out R² ARE preserved
    assert abs(results["a100"]["ncu_informed"]["heldout_r2"] - 0.98196) < 1e-4
    assert abs(results["a100"]["ncu_informed"]["ncu_dram_mape_pct"] - 2.153) < 0.05
    assert abs(results["g4"]["ncu_informed"]["heldout_r2"] - 0.96966) < 1e-4
    assert abs(results["g4"]["ncu_informed"]["ncu_dram_mape_pct"] - 1.861) < 0.05
