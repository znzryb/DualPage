"""Round 3 independent adversarial & mutation tests for Hard-Sparse Select-TTT,
Decay-TTT / LaCT, zero-sync CUDA Graph contracts, kernel config tuning, and H100 detection.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import math
import pathlib
import sys
from typing import Any, List, Optional, Sequence

import pytest
import torch

from dualpage import DualPageConfig, DualPageStateManager
from dualpage import manager as mgr_mod
from dualpage import select_ttt as sel_mod
from dualpage.reference import compute_chunk_eta_eff, intra_chunk_conv1d

fdt_mod = importlib.import_module("dualpage.kernels.flash_dual_ttt")

ROOT_DP = pathlib.Path(__file__).resolve().parents[1]
EXP_DIR = ROOT_DP / "experiments"


def _load_exp(name: str, filename: str) -> Any:
    if str(EXP_DIR) not in sys.path:
        sys.path.insert(0, str(EXP_DIR))
    spec = importlib.util.spec_from_file_location(name, EXP_DIR / filename)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _independent_decay_ttt_oracle(
    w_down_0: torch.Tensor,
    z_seq: torch.Tensor,
    t_seq: torch.Tensor,
    conv_w: Optional[torch.Tensor],
    proj_w: Optional[torch.Tensor],
    *,
    chunk_size: int,
    ttt_lr: float,
    decay_gamma: float,
    track: str = "T1",
    clip_norm: float = 1e-5,
    base_etas: Optional[Sequence[float]] = None,
) -> tuple[torch.Tensor, torch.Tensor, List[float]]:
    """Completely independent FP32 dense decayed sequential TTT oracle."""
    w = w_down_0.detach().float().clone()
    s_len = int(z_seq.shape[0])
    n_full = s_len // chunk_size
    rem = s_len % chunk_size
    outs: List[torch.Tensor] = []
    etas_used: List[float] = []

    for c in range(n_full):
        s0 = c * chunk_size
        s1 = s0 + chunk_size
        zc = z_seq[s0:s1].float()
        tc = t_seq[s0:s1].float()
        outs.append(zc @ w.T)

        yc = intra_chunk_conv1d(tc, conv_w).float() if conv_w is not None else tc
        vc = (yc @ proj_w.float()) if proj_w is not None else yc
        if base_etas is not None:
            eta_c = float(base_etas[c])
        elif track == "T1":
            eta_c = float(ttt_lr)
        else:
            raw = vc.T @ zc
            eta_c = compute_chunk_eta_eff(
                v_chunk=vc,
                z_chunk=zc,
                ttt_lr=ttt_lr,
                track=track,
                clip_norm=clip_norm,
                delta_raw_fp32=raw,
            )
        etas_used.append(eta_c)
        w = float(decay_gamma) * w + eta_c * (vc.T @ zc)

    if rem > 0:
        zt = z_seq[n_full * chunk_size :].float()
        outs.append(zt @ w.T)

    out_cat = torch.cat(outs, dim=0) if outs else z_seq.new_empty((0, w.shape[0]), dtype=torch.float32)
    return out_cat, w, etas_used


def _make_manager(
    *,
    d_model: int = 24,
    d_ff: int = 40,
    num_ttt_layers: int = 2,
    chunk_size: int = 8,
    phys_page_size: int = 8,
    track: str = "T1",
    ttt_lr: float = 0.2,
    clip_norm: float = 1e-4,
    ttt_decay_gamma: float = 1.0,
    seed: int = 17,
) -> tuple[DualPageStateManager, List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
    gen = torch.Generator().manual_seed(seed)
    ttt_layers = tuple(range(num_ttt_layers))
    cfg = DualPageConfig.tiny_test(
        d_model=d_model,
        d_ff=d_ff,
        num_hidden_layers=max(2, num_ttt_layers),
        ttt_layers=ttt_layers,
        chunk_size=chunk_size,
        physical_page_size=phys_page_size,
        ttt_lr=ttt_lr,
        track=track,
        clip_norm=clip_norm,
        ttt_conv=True,
        ttt_proj=True,
        max_batch_size=8,
        page_pool_size=128,
        max_pages_per_request=32,
        promotion_policy="always_dual",
        dtype="float32",
        ttt_decay_gamma=ttt_decay_gamma,
    )
    w0 = [torch.randn((d_model, d_ff), generator=gen) * 0.05 for _ in range(num_ttt_layers)]
    cw = [torch.randn((d_model, 1, 5), generator=gen) * 0.2 for _ in range(num_ttt_layers)]
    pw = [torch.randn((d_model, d_model), generator=gen) * 0.25 for _ in range(num_ttt_layers)]
    mgr = DualPageStateManager(cfg, w0, cw, pw, device=torch.device("cpu"), dtype=torch.float32)
    return mgr, w0, cw, pw


# ---------------------------------------------------------------------------
# 1. Hard-Sparse Select-TTT
# ---------------------------------------------------------------------------


def test_select_ttt_hard_threshold_exact_equivalence_and_keep_at_least_one() -> None:
    scores = torch.tensor([0.5, 1.2, 3.0, 2.1, 0.9, 4.5], dtype=torch.float32)
    n = scores.numel()
    temp = 1.5
    ttt_lr = 3.0

    # Soft reference: softmax(-s / T) * N
    logits = -scores / temp
    soft_w = torch.softmax(logits, dim=0) * n

    # Case A: hard_threshold keeps subset, renormalize=True
    thr = 1.1
    mult_a, eta_a = sel_mod.compute_select_ttt_multipliers(
        scores, temperature=temp, ttt_lr=ttt_lr, renormalize=True, hard_threshold=thr
    )
    keep_a = soft_w >= thr
    assert int(keep_a.sum().item()) in range(2, n)
    exp_a = torch.softmax(logits.masked_fill(~keep_a, -float("inf")), dim=0) * n
    torch.testing.assert_close(mult_a, exp_a, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(eta_a, exp_a * ttt_lr, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(mult_a.sum(), torch.tensor(float(n)), atol=1e-5, rtol=1e-5)
    stats_a = sel_mod.count_skipped_chunks(mult_a)
    assert stats_a["zero_skipped_chunks"] == n - int(keep_a.sum().item())
    assert stats_a["total_candidate_chunks"] == n
    assert stats_a["effective_skip_ratio"] == pytest.approx(stats_a["zero_skipped_chunks"] / n)

    # Case B: hard_threshold with renormalize=False leaves kept weights unchanged
    mult_b, _ = sel_mod.compute_select_ttt_multipliers(
        scores, temperature=temp, ttt_lr=ttt_lr, renormalize=False, hard_threshold=thr
    )
    exp_b = torch.where(keep_a, soft_w, torch.zeros_like(soft_w))
    torch.testing.assert_close(mult_b, exp_b, atol=1e-6, rtol=1e-6)

    # Case C: absurdly high hard_threshold -> keeps EXACTLY 1 chunk (lowest CE: idx 0)
    mult_c, eta_c = sel_mod.compute_select_ttt_multipliers(
        scores, temperature=temp, ttt_lr=ttt_lr, renormalize=True, hard_threshold=100.0
    )
    assert int((mult_c > 0.0).sum().item()) == 1
    assert float(mult_c[0].item()) == pytest.approx(float(n), abs=1e-5)
    assert float((mult_c[1:] == 0.0).all())
    assert sel_mod.count_skipped_chunks(mult_c)["zero_skipped_chunks"] == n - 1
    torch.testing.assert_close(eta_c, mult_c * ttt_lr, atol=1e-6, rtol=1e-6)

    # Case D: combined top_k_chunks + high hard_threshold -> keeps 1 chunk strictly inside top_k
    # Force top_k to pick indices [2, 5] only if we give low scores to non-top-k? Use scores2 where
    # idx 0 is lowest CE and idx 4 is 2nd lowest; restrict top_k=2 and check keep-at-least-1 stays inside {0,4}.
    mult_d, _ = sel_mod.compute_select_ttt_multipliers(
        scores, temperature=temp, top_k_chunks=2, ttt_lr=ttt_lr, renormalize=False, hard_threshold=100.0
    )
    nz = torch.nonzero(mult_d > 0.0, as_tuple=False).flatten().tolist()
    assert nz == [0]
    assert mult_d[0].item() > 0.0

    # Case E: invalid thresholds rejected
    for bad_thr in (-0.1, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            sel_mod.compute_select_ttt_multipliers(scores, hard_threshold=bad_thr)
    with pytest.raises(ValueError):
        sel_mod.compute_select_ttt_multipliers(scores, temperature=0.0)


def test_manager_zero_skip_counter_exact_single_and_batched() -> None:
    mgr, _, _, _ = _make_manager(chunk_size=8, phys_page_size=8, ttt_lr=0.3, num_ttt_layers=1)
    gen = torch.Generator().manual_seed(42)

    # Commit 4 chunks on req 0 and req 1 (32 tokens each)
    z0 = torch.randn((32, mgr.config.d_ff), generator=gen) * 0.2
    t0 = torch.randn((32, mgr.config.d_model), generator=gen) * 0.2
    mgr.register_request(0)
    mgr.prefill_chunks(0, [z0], [t0])
    mgr.register_request(1)
    mgr.prefill_chunks(1, [z0], [t0])

    # req 0 has 3/4 chunks zeroed; req 1 has 0/4 chunks zeroed
    mgr.set_request_chunk_etas(0, [0.0, 0.4, 0.0, 0.0])
    assert mgr.get_telemetry()["last_installed_skip_stats"] == {
        "req_id": 0,
        "slot_id": mgr.get_slot_id(0),
        "zero_skipped_chunks": 3,
        "total_candidate_chunks": 4,
        "effective_skip_ratio": 0.75,
    }
    mgr.set_request_chunk_etas(1, [0.2, 0.2, 0.2, 0.2])

    # Run 3 batched decode steps (does not cross chunk boundary at C=8)
    for _ in range(3):
        zd = torch.randn((2, mgr.config.d_ff), generator=gen) * 0.1
        td = torch.randn((2, mgr.config.d_model), generator=gen) * 0.1
        mgr.decode_step([0, 1], [zd], [td])

    tel = mgr.get_telemetry()
    # 3 steps * (4 + 4) = 24 candidate chunks; 3 steps * (3 + 0) = 9 zero-skipped chunks
    assert tel["total_candidate_chunks"] == 24
    assert tel["zero_skipped_chunks"] == 9
    assert tel["effective_skip_ratio"] == pytest.approx(9.0 / 24.0)
    assert tel["round1plus"]["zero_skipped_chunks"] == 9

    # Fresh manager with NO zeros must report zero_skipped_chunks == 0
    mgr2, _, _, _ = _make_manager(chunk_size=8, phys_page_size=8, ttt_lr=0.3, num_ttt_layers=1)
    mgr2.register_request(0)
    mgr2.prefill_chunks(0, [z0], [t0])
    mgr2.set_request_chunk_etas(0, [0.3, 0.3, 0.3, 0.3])
    for _ in range(2):
        mgr2.decode_step([0], [torch.randn((1, mgr2.config.d_ff)) * 0.1], [torch.randn((1, mgr2.config.d_model)) * 0.1])
    tel2 = mgr2.get_telemetry()
    assert tel2["total_candidate_chunks"] == 8
    assert tel2["zero_skipped_chunks"] == 0
    assert tel2["effective_skip_ratio"] == 0.0


def test_mutation_fake_zero_skip_counter_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mutation test: verify our independent counter check catches a hardcoded/fake zero-skip count."""
    def _verify_skip_counter(m: DualPageStateManager, req_ids: Sequence[int], steps: int) -> None:
        sub = m.page_pool.subpages_per_chunk
        expected_cand = 0
        expected_skip = 0
        for _ in range(steps):
            for rid in req_ids:
                sl = m.get_slot_id(rid)
                mc = int(m.page_pool.num_committed_pages[sl].item()) // sub
                row = m.page_pool.slot_eta_table[sl, :mc]
                expected_cand += mc
                expected_skip += int((row == 0.0).sum().item())
            m.decode_step(
                list(req_ids),
                [torch.randn((len(req_ids), m.config.d_ff)) * 0.1],
                [torch.randn((len(req_ids), m.config.d_model)) * 0.1],
            )
        tel = m.get_telemetry()
        assert tel["total_candidate_chunks"] == expected_cand
        assert tel["zero_skipped_chunks"] == expected_skip

    mgr_ok, _, _, _ = _make_manager(chunk_size=8, phys_page_size=8, ttt_lr=0.3, num_ttt_layers=1)
    mgr_ok.register_request(0)
    mgr_ok.prefill_chunks(0, [torch.randn((24, mgr_ok.config.d_ff)) * 0.2], [torch.randn((24, mgr_ok.config.d_model)) * 0.2])
    mgr_ok.set_request_chunk_etas(0, [0.0, 0.5, 0.0])
    _verify_skip_counter(mgr_ok, [0], steps=2)

    # Inject fake hardcoded non-zero etas in host-only telemetry helper
    monkeypatch.setattr(
        DualPageStateManager,
        "_get_effective_cpu_etas_for_slot",
        lambda self, slot_id, num_chunks, layer_idx=0: [0.3] * num_chunks,
    )
    mgr_bad, _, _, _ = _make_manager(chunk_size=8, phys_page_size=8, ttt_lr=0.3, num_ttt_layers=1)
    mgr_bad.register_request(0)
    mgr_bad.prefill_chunks(0, [torch.randn((24, mgr_bad.config.d_ff)) * 0.2], [torch.randn((24, mgr_bad.config.d_model)) * 0.2])
    mgr_bad.set_request_chunk_etas(0, [0.0, 0.5, 0.0])
    with pytest.raises(AssertionError):
        _verify_skip_counter(mgr_bad, [0], steps=2)


def test_flash_dual_ttt_zero_eta_ignores_poisoned_pages() -> None:
    """When slot_eta_table marks chunks 0.0, even NaN/Inf poisoned page contents must be skipped."""
    gen = torch.Generator().manual_seed(77)
    d_ff, d_model, ps, n_pages = 32, 16, 4, 4
    z = torch.randn((1, d_ff), generator=gen)
    z_pages = torch.randn((n_pages, ps, d_ff), generator=gen)
    y_pages = torch.randn((n_pages, ps, d_model), generator=gen)
    # Poison pages 0 and 2 with NaN/Inf
    z_pages[0].fill_(float("nan"))
    y_pages[0].fill_(float("inf"))
    z_pages[2].fill_(float("inf"))
    y_pages[2].fill_(float("nan"))

    page_table = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32)
    num_committed = torch.tensor([4], dtype=torch.int32)
    slot_eta = torch.tensor([[0.0, 0.5, 0.0, 0.25]], dtype=torch.float32)

    out = fdt_mod.flash_dual_ttt(
        z, z_pages, y_pages, torch.ones((n_pages,)), page_table, num_committed,
        slot_ids=torch.tensor([0], dtype=torch.int32),
        slot_eta_table=slot_eta,
        force_pytorch=True,
    )
    assert torch.isfinite(out).all()
    ref = (
        0.5 * (z @ z_pages[1].T @ y_pages[1])
        + 0.25 * (z @ z_pages[3].T @ y_pages[3])
    )
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 2. Decay-TTT / LaCT
# ---------------------------------------------------------------------------


def test_decay_ttt_config_validation() -> None:
    for bad_gamma in (0.0, -0.1, 1.01, 2.0):
        with pytest.raises(ValueError):
            DualPageConfig.tiny_test(ttt_decay_gamma=bad_gamma)
    for good_gamma in (0.8, 0.9, 0.95, 1.0):
        cfg = DualPageConfig.tiny_test(ttt_decay_gamma=good_gamma)
        assert cfg.ttt_decay_gamma == pytest.approx(good_gamma)


@pytest.mark.parametrize("gamma", [1.0, 0.9, 0.8])
@pytest.mark.parametrize("track", ["T1", "T2"])
@pytest.mark.parametrize("chunk_size,phys_page_size", [(8, 8), (8, 4), (12, 4)])
def test_decay_ttt_exact_parity_commit_fork_rollback_promote(
    gamma: float, track: str, chunk_size: int, phys_page_size: int
) -> None:
    gen = torch.Generator().manual_seed(321)
    mgr, w0, cw, pw = _make_manager(
        chunk_size=chunk_size,
        phys_page_size=phys_page_size,
        track=track,
        ttt_lr=0.25,
        clip_norm=1e-4,
        ttt_decay_gamma=gamma,
        num_ttt_layers=1,
    )
    assert mgr.config.ttt_decay_gamma == pytest.approx(gamma)
    if gamma < 1.0:
        assert mgr._use_slot_eta is True

    s_pre = chunk_size * 2 + 3
    s_shared_dec = chunk_size + 2
    s_branch_a = chunk_size + 1
    s_branch_b = chunk_size * 2 + 1
    s_post_prom = chunk_size + 3
    s_tot_a = s_pre + s_shared_dec + s_branch_a + s_post_prom
    s_tot_b = s_pre + s_shared_dec + s_branch_b

    z_base = torch.randn((s_pre + s_shared_dec, mgr.config.d_ff), generator=gen) * 0.25
    t_base = torch.randn((s_pre + s_shared_dec, mgr.config.d_model), generator=gen) * 0.25
    z_a = torch.randn((s_branch_a, mgr.config.d_ff), generator=gen) * 0.25
    t_a = torch.randn((s_branch_a, mgr.config.d_model), generator=gen) * 0.25
    z_b = torch.randn((s_branch_b, mgr.config.d_ff), generator=gen) * 0.25
    t_b = torch.randn((s_branch_b, mgr.config.d_model), generator=gen) * 0.25
    z_post = torch.randn((s_post_prom, mgr.config.d_ff), generator=gen) * 0.25
    t_post = torch.randn((s_post_prom, mgr.config.d_model), generator=gen) * 0.25

    seq_a_z = torch.cat([z_base, z_a, z_post], dim=0)
    seq_a_t = torch.cat([t_base, t_a, t_post], dim=0)
    seq_b_z = torch.cat([z_base, z_b], dim=0)
    seq_b_t = torch.cat([t_base, t_b], dim=0)

    ref_a, ref_w_a, _ = _independent_decay_ttt_oracle(
        w0[0], seq_a_z, seq_a_t, cw[0], pw[0],
        chunk_size=chunk_size, ttt_lr=0.25, decay_gamma=gamma, track=track, clip_norm=1e-4
    )
    ref_b, ref_w_b, _ = _independent_decay_ttt_oracle(
        w0[0], seq_b_z, seq_b_t, cw[0], pw[0],
        chunk_size=chunk_size, ttt_lr=0.25, decay_gamma=gamma, track=track, clip_norm=1e-4
    )

    # Prefill + shared decode
    mgr.register_request(0)
    out_pre = mgr.prefill_chunks(0, [z_base[:s_pre]], [t_base[:s_pre]])[0]
    torch.testing.assert_close(out_pre, ref_a[:s_pre], atol=1e-4, rtol=1e-4)

    outs_sh = [
        mgr.decode_step([0], [z_base[i : i + 1]], [t_base[i : i + 1]])[0]
        for i in range(s_pre, s_pre + s_shared_dec)
    ]
    torch.testing.assert_close(torch.cat(outs_sh, dim=0), ref_a[s_pre : s_pre + s_shared_dec], atol=1e-4, rtol=1e-4)

    # Fork child 1 at committed boundary (save page count before branch_b)
    saved_pages = mgr.get_num_committed_pages(0)
    saved_pages_b_start = saved_pages
    mgr.fork_request(0, 1)

    # Snapshot shared physical page contents to prove decay NEVER mutates shared pages
    snap_z_pages = mgr.page_pool.z_pages.clone()
    snap_y_pages = mgr.page_pool.y_pages.clone()

    # Decode branch A on req 0 and branch B on req 1
    outs_a = [
        mgr.decode_step([0], [z_a[i : i + 1]], [t_a[i : i + 1]])[0]
        for i in range(s_branch_a)
    ]
    # Advance req 1 with garbage, then rollback to saved_pages_b_start and replay branch B!
    for i in range(chunk_size * 2):
        mgr.decode_step([1], [torch.randn((1, mgr.config.d_ff), generator=gen) * 0.5], [torch.randn((1, mgr.config.d_model), generator=gen) * 0.5])
    mgr.rollback_request(1, to_page_count=saved_pages_b_start)
    # Feed exact partial tail of shared_dec (s_shared_dec tokens after last committed chunk)
    tail_len = (s_pre + s_shared_dec) % chunk_size
    if tail_len > 0:
        t_start = s_pre + s_shared_dec - tail_len
        for i in range(t_start, s_pre + s_shared_dec):
            mgr.decode_step([1], [z_base[i : i + 1]], [t_base[i : i + 1]])
    outs_b = [
        mgr.decode_step([1], [z_b[i : i + 1]], [t_b[i : i + 1]])[0]
        for i in range(s_branch_b)
    ]

    # Verify shared physical pages untouched (only newly written pages may differ)
    sub = mgr.page_pool.subpages_per_chunk
    for p_idx in range(saved_pages):
        pid = int(mgr.page_pool.page_table[mgr.get_slot_id(0), p_idx].item())
        torch.testing.assert_close(mgr.page_pool.z_pages[0, pid], snap_z_pages[0, pid])
        torch.testing.assert_close(mgr.page_pool.y_pages[0, pid], snap_y_pages[0, pid])

    torch.testing.assert_close(
        torch.cat(outs_a, dim=0), ref_a[s_pre + s_shared_dec : s_pre + s_shared_dec + s_branch_a], atol=1e-4, rtol=1e-4
    )
    torch.testing.assert_close(
        torch.cat(outs_b, dim=0), ref_b[s_pre + s_shared_dec : s_tot_b], atol=1e-4, rtol=1e-4
    )
    torch.testing.assert_close(mgr.get_effective_weight_fp32(1, 0), ref_w_b, atol=1e-4, rtol=1e-4)

    # Promote req 0 to Primal and continue decoding post-promotion chunks
    mgr.promote_to_primal(0)
    assert mgr.get_num_committed_pages(0) == 0
    outs_post = [
        mgr.decode_step([0], [z_post[i : i + 1]], [t_post[i : i + 1]])[0]
        for i in range(s_post_prom)
    ]
    torch.testing.assert_close(
        torch.cat(outs_post, dim=0), ref_a[s_pre + s_shared_dec + s_branch_a : s_tot_a], atol=1e-4, rtol=1e-4
    )
    torch.testing.assert_close(mgr.get_effective_weight_fp32(0, 0), ref_w_a, atol=1e-4, rtol=1e-4)
    # Confirm sibling req 1 remained completely intact after req 0 promotion
    torch.testing.assert_close(mgr.get_effective_weight_fp32(1, 0), ref_w_b, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("track", ["T1", "T2"])
def test_decay_ttt_in_cuda_graph_matches_host_path(track: str) -> None:
    gen = torch.Generator().manual_seed(55)
    c_size = 8
    z_seq = torch.randn((c_size * 3 + 2, 40), generator=gen) * 0.25
    t_seq = torch.randn((c_size * 3 + 2, 24), generator=gen) * 0.25

    mgr_host, w0, cw, pw = _make_manager(chunk_size=c_size, phys_page_size=4, track=track, clip_norm=1e-2, ttt_decay_gamma=0.8, seed=99)
    mgr_dev, _, _, _ = _make_manager(chunk_size=c_size, phys_page_size=4, track=track, clip_norm=1e-2, ttt_decay_gamma=0.8, seed=99)

    for m in (mgr_host, mgr_dev):
        m.register_request(0, reserve_pages=12)
        m.prefill_chunks(0, [z_seq[:c_size], z_seq[:c_size]], [t_seq[:c_size], t_seq[:c_size]])
        m.ensure_staging_capacity([0], lookahead=10)

    slots_t = torch.tensor([mgr_dev.get_slot_id(0)], dtype=torch.int32)
    outs_host, outs_dev = [], []
    for i in range(c_size, z_seq.shape[0]):
        zb = z_seq[i : i + 1]
        tb = t_seq[i : i + 1]
        oh = mgr_host.decode_layer_step(0, zb, tb, slots_t, advance_state=False)
        mgr_host.decode_layer_step(1, zb, tb, slots_t, advance_state=False)
        mgr_host.finish_decode_step(slots_t, in_cuda_graph=False)

        od = mgr_dev.decode_layer_step(0, zb, tb, slots_t, advance_state=False)
        mgr_dev.decode_layer_step(1, zb, tb, slots_t, advance_state=False)
        mgr_dev.finish_decode_step(slots_t, in_cuda_graph=True, boundary_commit_in_graph=True)

        outs_host.append(oh)
        outs_dev.append(od)

    torch.testing.assert_close(torch.cat(outs_dev, dim=0), torch.cat(outs_host, dim=0), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(mgr_dev.get_effective_weight_fp32(0, 0), mgr_host.get_effective_weight_fp32(0, 0), atol=1e-5, rtol=1e-5)
    ref_out, ref_w, _ = _independent_decay_ttt_oracle(
        w0[0], z_seq, t_seq, cw[0], pw[0], chunk_size=c_size, ttt_lr=0.2, decay_gamma=0.8, track=track, clip_norm=1e-2
    )
    torch.testing.assert_close(torch.cat(outs_dev, dim=0), ref_out[c_size:], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(mgr_dev.get_effective_weight_fp32(0, 0), ref_w, atol=1e-5, rtol=1e-5)


def test_mutation_missing_device_decay_in_graph_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mutation test: omitting decay inside in_cuda_graph=True must fail exact parity check."""
    monkeypatch.setattr(
        DualPageStateManager,
        "_apply_decay_to_slot_eta_device",
        lambda self, slots_l, committed_mask, new_m_chunks: None,
    )
    with pytest.raises(AssertionError):
        test_decay_ttt_in_cuda_graph_matches_host_path("T1")


def test_decay_ttt_custom_per_layer_etas_and_rollback() -> None:
    gen = torch.Generator().manual_seed(11)
    c_size = 8
    mgr, w0, cw, pw = _make_manager(chunk_size=c_size, phys_page_size=4, ttt_decay_gamma=0.85, num_ttt_layers=2)
    z_seq = torch.randn((c_size * 3, 40), generator=gen) * 0.2
    t_seq = torch.randn((c_size * 3, 24), generator=gen) * 0.2
    mgr.register_request(0)
    mgr.prefill_chunks(0, [z_seq, z_seq], [t_seq, t_seq])

    # Custom 2D per-layer undecayed base etas (includes zero-skip!)
    etas_2d = [[0.1, 0.0, 0.4], [0.5, 0.2, 0.0]]
    mgr.set_request_chunk_etas(0, etas_2d)

    for l in range(2):
        _, ref_w, _ = _independent_decay_ttt_oracle(
            w0[l], z_seq, t_seq, cw[l], pw[l],
            chunk_size=c_size, ttt_lr=0.2, decay_gamma=0.85, base_etas=etas_2d[l]
        )
        torch.testing.assert_close(mgr.get_effective_weight_fp32(0, l), ref_w, atol=1e-4, rtol=1e-4)

    # Rollback from 3 chunks -> 2 chunks (subpages_per_chunk=2 => 4 pages)
    mgr.rollback_request(0, to_page_count=4)
    for l in range(2):
        _, ref_w2, _ = _independent_decay_ttt_oracle(
            w0[l], z_seq[: c_size * 2], t_seq[: c_size * 2], cw[l], pw[l],
            chunk_size=c_size, ttt_lr=0.2, decay_gamma=0.85, base_etas=etas_2d[l][:2]
        )
        torch.testing.assert_close(mgr.get_effective_weight_fp32(0, l), ref_w2, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# 3. Zero-Sync CUDA Graph AST Audit, Kernel Configs, & H100 Detection
# ---------------------------------------------------------------------------


def test_zero_sync_ast_audit_in_cuda_graph_hot_paths() -> None:
    """Mechanically prove zero .item()/.tolist()/.cpu()/nonzero() in graph-captured functions."""
    mgr_src = (ROOT_DP / "src" / "dualpage" / "manager.py").read_text(encoding="utf-8")
    tree = ast.parse(mgr_src)
    forbidden_attrs = {"item", "tolist", "cpu", "nonzero"}

    targets = {"_apply_decay_to_slot_eta_device", "_apply_t2_eta_masked_device"}
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in targets:
            found.add(node.name)
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                    assert sub.func.attr not in forbidden_attrs, (
                        f"Forbidden host-sync call `.{sub.func.attr}()` in {node.name}:{sub.lineno}"
                    )
        elif isinstance(node, ast.FunctionDef) and node.name == "decode_layer_step":
            found.add(node.name)
            for stmt in node.body:
                if isinstance(stmt, ast.If) and isinstance(stmt.test, ast.Compare):
                    src_seg = ast.unparse(stmt.test)
                    if "single_anchor_id" in src_seg:
                        # Audit `if single_anchor_id is not None:` and `elif multi_anchor_graph_safe:` only
                        check_nodes = list(stmt.body)
                        for ostmt in stmt.orelse:
                            if isinstance(ostmt, ast.If) and "multi_anchor_graph_safe" in ast.unparse(ostmt.test):
                                check_nodes.extend(ostmt.body)
                        for cn in check_nodes:
                            for sub in ast.walk(cn):
                                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                                    assert sub.func.attr not in forbidden_attrs, (
                                        f"Forbidden host-sync `.{sub.func.attr}()` in graph-safe decode_layer_step:{sub.lineno}"
                                    )
                        continue
                for sub in ast.walk(stmt):
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                        assert sub.func.attr not in forbidden_attrs, (
                            f"Forbidden host-sync `.{sub.func.attr}()` in decode_layer_step:{sub.lineno}"
                        )
        elif isinstance(node, ast.FunctionDef) and node.name == "finish_decode_step":
            found.add(node.name)
            for stmt in node.body:
                if (
                    isinstance(stmt, ast.If)
                    and isinstance(stmt.test, ast.Name)
                    and stmt.test.id == "in_cuda_graph"
                ):
                    for sub in ast.walk(ast.Module(body=stmt.body, type_ignores=[])):
                        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                            assert sub.func.attr not in forbidden_attrs, (
                                f"Forbidden host-sync `.{sub.func.attr}()` inside in_cuda_graph branch at line {sub.lineno}"
                            )
    assert found == targets | {"decode_layer_step", "finish_decode_step"}


def test_kernel_config_tuning_and_h100_peak_bw_detection() -> None:
    cfg_q4 = fdt_mod.select_flash_dual_ttt_config(
        batch_size=1, d_ff=9728, d_model=2560, block_t=None, block_k=None, block_v=None
    )
    assert cfg_q4["is_large_dim"] == 0
    assert cfg_q4["est_smem_bytes"] < 48 * 1024

    cfg_l8 = fdt_mod.select_flash_dual_ttt_config(
        batch_size=1, d_ff=14336, d_model=4096, block_t=None, block_k=None, block_v=None
    )
    assert cfg_l8["is_large_dim"] == 1
    assert cfg_l8["split_t"] == 128
    assert cfg_l8["block_k"] == 256 and cfg_l8["block_v"] == 128 and cfg_l8["num_stages"] == 2
    assert cfg_l8["est_smem_bytes"] < 48 * 1024

    # Wide tiles on large dims auto-scale to 8 warps
    cfg_l8_wide = fdt_mod.select_flash_dual_ttt_config(
        batch_size=2, d_ff=14336, d_model=4096, block_t=8, block_k=512, block_v=256
    )
    assert cfg_l8_wide["num_warps"] == 8

    # Llama/Qwen14B preset defaults updated
    assert DualPageConfig.llama3_8b_6layer().block_k == 256
    assert DualPageConfig.qwen3_14b_6layer().block_v == 128

    # H100 detection in run_m5_arch_roofline_and_ablations.py
    m5 = _load_exp("r3_m5_mod", "run_m5_arch_roofline_and_ablations.py")
    assert m5._resolve_peak_bw_gbs("NVIDIA H100 80GB HBM3") == 3350.0
    assert m5._resolve_peak_bw_gbs("NVIDIA H100 SXM5 80GB") == 3350.0
    assert m5._resolve_peak_bw_gbs("NVIDIA H100 PCIe") == 2000.0
    assert m5._resolve_peak_bw_gbs("NVIDIA H100-PCIE-80GB") == 2000.0
