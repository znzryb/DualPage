"""Independent adversarial tests for Round 2 Upgrade A: subpage paging & FP32 proj_w precision.

All expected values are derived from first principles (explicit 5-tap F.conv1d, dense
matrix arithmetic, OfficialSequentialTTTReference) without reusing production logic.
"""

from __future__ import annotations

import importlib

import pytest
import torch
import torch.nn.functional as F

from dualpage import (
    DualPageConfig,
    DualPagePool,
    DualPageStateManager,
    OfficialSequentialTTTReference,
    streaming_conv1d_stage_update,
)
from dualpage import manager as mgr_mod

fdt_mod = importlib.import_module("dualpage.kernels.flash_dual_ttt")


def _make_asymmetric_proj(d_model: int, gen: torch.Generator, dtype: torch.dtype) -> torch.Tensor:
    base = torch.randn((d_model, d_model), generator=gen, dtype=torch.float32) * (1.0 / d_model**0.5)
    asym = base + torch.triu(torch.ones((d_model, d_model), dtype=torch.float32), diagonal=1) * 0.08
    return asym.to(dtype)


def _fp_conv1d_oracle(t_chunk: torch.Tensor, conv_w: torch.Tensor) -> torch.Tensor:
    """First-principles strictly intra-chunk 5-tap depthwise conv1d via F.conv1d."""
    x = t_chunk.float().transpose(0, 1).unsqueeze(0).contiguous()
    w = conv_w.float()
    y = F.conv1d(x, w, bias=None, stride=1, padding=2, groups=t_chunk.shape[-1])
    return y.squeeze(0).transpose(0, 1).contiguous()


def _dense_oracle_step_by_step(
    z_seq: torch.Tensor,
    t_seq: torch.Tensor,
    w0: torch.Tensor,
    conv_w: torch.Tensor,
    proj_w: torch.Tensor | None,
    *,
    chunk_size: int,
    ttt_lr: float,
    track: str = "T1",
    clip_norm: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, list[float]]:
    """First-principles FP32 oracle with zero dependency on DualPage reference helpers."""
    w = w0.float().clone()
    S = z_seq.shape[0]
    outs: list[torch.Tensor] = []
    etas: list[float] = []
    for s0 in range(0, S, chunk_size):
        s1 = min(S, s0 + chunk_size)
        z_c = z_seq[s0:s1].float()
        outs.append(z_c @ w.T)
        if (s1 - s0) == chunk_size:
            t_c = t_seq[s0:s1]
            y_c = _fp_conv1d_oracle(t_c, conv_w)
            v_c = (y_c @ proj_w.float()) if proj_w is not None else y_c
            dw_raw = v_c.T @ z_c
            if track == "T1":
                eta = float(ttt_lr)
            else:
                frob = float(torch.linalg.norm(dw_raw).item())
                eta = float(ttt_lr) * min(1.0, float(clip_norm) / max(frob, float(clip_norm)))
            w = w + eta * dw_raw
            etas.append(eta)
    return torch.cat(outs, dim=0), w, etas


# ---------------------------------------------------------------------------
# 1. Track T1 FP32 proj_w readout precision
# ---------------------------------------------------------------------------

def _measure_proj_readout_errors(
    *,
    delta_scale: float,
    seed: int = 2026,
    force_disable_fp32_hack: bool = False,
) -> tuple[float, float, float, float]:
    """Compare DualPage (fp32_proj_readout=True vs False) against FP32 oracle in BF16."""
    gen = torch.Generator().manual_seed(seed)
    d_model, d_ff, C = 64, 128, 8
    n_chunks = 4
    S = n_chunks * C + 3

    w0_bf16 = (torch.randn((d_model, d_ff), generator=gen, dtype=torch.float32) * 0.03).to(torch.bfloat16)
    cw_bf16 = (torch.randn((d_model, 1, 5), generator=gen, dtype=torch.float32) * 0.25).to(torch.bfloat16)
    pw_bf16 = _make_asymmetric_proj(d_model, gen, torch.bfloat16)

    # Multi-chunk stream with BF16-scale activations and tiny delta_scale targets to stress mantissa rounding
    z_seq = (torch.randn((S, d_ff), generator=gen, dtype=torch.float32) * 0.8).to(torch.bfloat16)
    t_seq = (torch.randn((S, d_model), generator=gen, dtype=torch.float32) * delta_scale).to(torch.bfloat16)

    cfg_fp32 = DualPageConfig.tiny_test(
        d_model=d_model,
        d_ff=d_ff,
        num_hidden_layers=2,
        ttt_layers=(0,),
        chunk_size=C,
        ttt_lr=1.0,
        track="T1",
        promotion_policy="always_dual",
        dtype="bfloat16",
        fp32_proj_readout=True,
    )
    cfg_bf16 = DualPageConfig.tiny_test(
        d_model=d_model,
        d_ff=d_ff,
        num_hidden_layers=2,
        ttt_layers=(0,),
        chunk_size=C,
        ttt_lr=1.0,
        track="T1",
        promotion_policy="always_dual",
        dtype="bfloat16",
        fp32_proj_readout=False,
    )

    mgr_fp32 = DualPageStateManager(cfg_fp32, [w0_bf16], [cw_bf16], [pw_bf16], dtype=torch.bfloat16)
    mgr_bf16 = DualPageStateManager(cfg_bf16, [w0_bf16], [cw_bf16], [pw_bf16], dtype=torch.bfloat16)
    if force_disable_fp32_hack:
        mgr_fp32.proj_w_fp32 = [None]

    oracle = OfficialSequentialTTTReference(w0_bf16, cw_bf16, pw_bf16, cfg_fp32, mode="fp32_oracle")

    mgr_fp32.register_request(0)
    mgr_bf16.register_request(0)
    oracle.register_request(0)

    # Prefill 2 full chunks, then decode remaining tokens one-by-one in FP32-output readout
    # Compare raw dual_contrib before final BF16 cast AND final decode outputs
    p_len = 2 * C
    mgr_fp32.prefill_chunks(0, [z_seq[:p_len]], [t_seq[:p_len]])
    mgr_bf16.prefill_chunks(0, [z_seq[:p_len]], [t_seq[:p_len]])
    oracle.forward_sequence(z_seq[:p_len], t_seq[:p_len], req_id=0)

    # Directly evaluate raw FP32 dual contribution vs oracle dual contribution (eliminates BF16 output quantization floor)
    slot_t = torch.tensor([mgr_fp32.get_slot_id(0)], dtype=torch.int32)
    z_q = z_seq[p_len : p_len + 1]
    u_fp32 = fdt_mod.flash_dual_ttt(
        z=z_q,
        z_pages=mgr_fp32.page_pool.z_pages[0],
        y_pages=mgr_fp32.page_pool.y_pages[0],
        eta_pages=mgr_fp32.page_pool.eta_pages[0],
        page_table=mgr_fp32.page_pool.page_table,
        num_committed_pages=mgr_fp32.page_pool.num_committed_pages,
        slot_ids=slot_t,
        out_dtype=torch.float32,
        force_pytorch=True,
    )
    if mgr_fp32.proj_w_fp32[0] is not None:
        dual_fp32 = u_fp32 @ mgr_fp32.proj_w_fp32[0]
    else:
        dual_fp32 = (u_fp32.to(torch.bfloat16) @ mgr_fp32.proj_w[0]).float()
    dual_bf16 = (u_fp32.to(torch.bfloat16) @ mgr_bf16.proj_w[0]).float()
    oracle_delta = oracle.get_delta_fp32(0)
    dual_oracle = z_q.float() @ oracle_delta.T
    # Exact FP32 reference using the stored BF16 Dual pages (isolates stage-3 proj_w rounding purely)
    s_id = int(slot_t[0].item())
    n_p = int(mgr_fp32.page_pool.num_committed_pages[s_id].item())
    u_exact_ref = torch.zeros((1, d_model), dtype=torch.float32)
    for p_i in range(n_p):
        pid = int(mgr_fp32.page_pool.page_table[s_id, p_i].item())
        sc = (z_q.float() @ mgr_fp32.page_pool.z_pages[0, pid].float().T) * float(mgr_fp32.page_pool.eta_pages[0, pid].item())
        u_exact_ref += sc @ mgr_fp32.page_pool.y_pages[0, pid].float()
    dual_exact_from_pages = u_exact_ref @ mgr_fp32.proj_w[0].float()

    # Also run full decode trajectory and measure end-to-end max abs err vs oracle
    outs_fp32, outs_bf16, outs_or = [], [], []
    for i in range(p_len, S):
        zi = z_seq[i : i + 1]
        ti = t_seq[i : i + 1]
        outs_fp32.append(mgr_fp32.decode_step([0], [zi], [ti], force_pytorch=True)[0].float())
        outs_bf16.append(mgr_bf16.decode_step([0], [zi], [ti], force_pytorch=True)[0].float())
        outs_or.append(oracle.decode_step(zi, ti, req_id=0).float())

    raw_err_fp32 = float((dual_fp32 - dual_oracle).abs().max().item())
    raw_err_bf16 = float((dual_bf16 - dual_oracle).abs().max().item())
    stage3_err_fp32 = float((dual_fp32 - dual_exact_from_pages).abs().max().item())
    stage3_err_bf16 = float((dual_bf16 - dual_exact_from_pages).abs().max().item())
    e2e_err_fp32 = float((torch.cat(outs_fp32) - torch.cat(outs_or)).abs().max().item())
    e2e_err_bf16 = float((torch.cat(outs_bf16) - torch.cat(outs_or)).abs().max().item())
    return raw_err_fp32, raw_err_bf16, stage3_err_fp32, stage3_err_bf16, e2e_err_fp32, e2e_err_bf16


@pytest.mark.parametrize("delta_scale", [1e-4, 1e-5, 0.2])
def test_t1_fp32_proj_readout_beats_bf16_against_oracle(delta_scale: float) -> None:
    raw_f32, raw_b16, s3_f32, s3_b16, e2e_f32, e2e_b16 = _measure_proj_readout_errors(delta_scale=delta_scale)
    # fp32_proj_readout=True must strictly beat BF16 rounding of u_f32 both vs oracle and in isolated stage 3
    assert raw_f32 < raw_b16, f"Expected fp32 proj readout ({raw_f32}) < bf16 ({raw_b16}) at scale={delta_scale}"
    assert s3_f32 < 0.01 * s3_b16, f"Expected isolated stage-3 err fp32 ({s3_f32}) << bf16 ({s3_b16})"
    assert e2e_f32 <= e2e_b16 + 1e-6


def test_t1_fp32_proj_readout_mutation_is_caught() -> None:
    """Mutation: silently clearing proj_w_fp32 degrades stage-3 precision to BF16 level."""
    raw_ok_f32, raw_ok_b16, s3_ok_f32, s3_ok_b16, _, _ = _measure_proj_readout_errors(
        delta_scale=1e-4, force_disable_fp32_hack=False
    )
    assert raw_ok_f32 < raw_ok_b16 and s3_ok_f32 < 0.01 * s3_ok_b16

    raw_mut_f32, raw_mut_b16, s3_mut_f32, s3_mut_b16, _, _ = _measure_proj_readout_errors(
        delta_scale=1e-4, force_disable_fp32_hack=True
    )
    with pytest.raises(AssertionError):
        assert raw_mut_f32 < raw_mut_b16 and s3_mut_f32 < 0.01 * s3_mut_b16


def test_t1_fp32_proj_w_unrounded_input_consistency_check() -> None:
    """Post-fix P2-1: proj_w_fp32 matches proj_w.float() and T2 eager/device eta agree identically."""
    gen = torch.Generator().manual_seed(77)
    d_model, d_ff, C = 32, 64, 8
    cfg = DualPageConfig.tiny_test(
        d_model=d_model,
        d_ff=d_ff,
        num_hidden_layers=2,
        ttt_layers=(0,),
        chunk_size=C,
        ttt_lr=1.0,
        track="T1",
        promotion_policy="always_dual",
        dtype="bfloat16",
        fp32_proj_readout=True,
    )
    w0 = (torch.randn((d_model, d_ff), generator=gen, dtype=torch.float32) * 0.02).to(torch.bfloat16)
    cw = (torch.randn((d_model, 1, 5), generator=gen, dtype=torch.float32) * 0.2).to(torch.bfloat16)
    pw_f32 = _make_asymmetric_proj(d_model, gen, torch.float32)

    mgr = DualPageStateManager(cfg, [w0], [cw], [pw_f32], dtype=torch.bfloat16)
    assert mgr.proj_w_fp32[0] is not None
    assert torch.equal(mgr.proj_w_fp32[0], mgr.proj_w[0].float())
    u = torch.randn((1, d_model), generator=gen, dtype=torch.float32) * 1e-3
    torch.testing.assert_close(u @ mgr.proj_w_fp32[0], mgr._project_target(0, u), atol=0.0, rtol=0.0)

    # T2 eager vs device-masked eta must match exactly even when FP32 proj_w is passed with dtype='bfloat16'
    cfg_t2 = DualPageConfig.tiny_test(
        d_model=d_model,
        d_ff=d_ff,
        num_hidden_layers=2,
        ttt_layers=(0,),
        chunk_size=4,
        physical_page_size=2,
        ttt_lr=3.0,
        track="T2",
        clip_norm=1e-5,
        promotion_policy="always_dual",
        dtype="bfloat16",
        fp32_proj_readout=True,
    )
    z_seq = (torch.randn((4, d_ff), generator=gen, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    t_seq = (torch.randn((4, d_model), generator=gen, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    m_e = DualPageStateManager(cfg_t2, [w0], [cw], [pw_f32], dtype=torch.bfloat16)
    m_d = DualPageStateManager(cfg_t2, [w0], [cw], [pw_f32], dtype=torch.bfloat16)
    for m in (m_e, m_d):
        m.register_request(0)
        s_id = torch.tensor([m.get_slot_id(0)], dtype=torch.int32)
        for k in range(4):
            m.decode_layer_step(0, z_seq[k : k + 1], t_seq[k : k + 1], s_id, single_anchor_id=0, force_pytorch=True)
            if k < 3:
                m.finish_decode_step(s_id, in_cuda_graph=False)
    m_e.finish_decode_step(torch.tensor([m_e.get_slot_id(0)], dtype=torch.int32), in_cuda_graph=False)
    m_d.finish_decode_step(torch.tensor([m_d.get_slot_id(0)], dtype=torch.int32), in_cuda_graph=True)
    p_e = int(m_e.page_pool.page_table[m_e.get_slot_id(0), 0].item())
    p_d = int(m_d.page_pool.page_table[m_d.get_slot_id(0), 0].item())
    assert float(m_e.page_pool.eta_pages[0, p_e].item()) == pytest.approx(
        float(m_d.page_pool.eta_pages[0, p_d].item()), rel=1e-6, abs=1e-12
    )


# ---------------------------------------------------------------------------
# 2. Decoupled sub-chunk physical paging exactness
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("chunk_size,phys_page_size", [(16, 4), (16, 2), (12, 4)])
def test_subpage_streaming_exactness_and_seams(chunk_size: int, phys_page_size: int) -> None:
    gen = torch.Generator().manual_seed(100 + chunk_size * 10 + phys_page_size)
    d_model, d_ff = 32, 64
    sub = chunk_size // phys_page_size
    cfg = DualPageConfig.tiny_test(
        d_model=d_model,
        d_ff=d_ff,
        num_hidden_layers=2,
        ttt_layers=(0, 1),
        chunk_size=chunk_size,
        physical_page_size=phys_page_size,
        ttt_lr=1.5,
        track="T1",
        promotion_policy="always_dual",
        dtype="float32",
        page_pool_size=64,
        max_pages_per_request=32,
    )
    w0 = [torch.randn((d_model, d_ff), generator=gen, dtype=torch.float32) * 0.05 for _ in range(2)]
    cw = [torch.randn((d_model, 1, 5), generator=gen, dtype=torch.float32) * 0.25 for _ in range(2)]
    pw = [_make_asymmetric_proj(d_model, gen, torch.float32) for _ in range(2)]

    S = 2 * chunk_size + phys_page_size + 3
    z_seq = [torch.randn((S, d_ff), generator=gen, dtype=torch.float32) * 0.3 for _ in range(2)]
    t_seq = [torch.randn((S, d_model), generator=gen, dtype=torch.float32) * 0.3 for _ in range(2)]

    mgr = DualPageStateManager(cfg, w0, cw, pw, dtype=torch.float32)
    refs = [OfficialSequentialTTTReference(w0[l], cw[l], pw[l], cfg, mode="fp32_oracle") for l in range(2)]

    mgr.register_request(0)
    for l in range(2):
        refs[l].register_request(0)

    dp_outs = [[], []]
    ref_outs = [[], []]
    for step in range(S):
        out_l = mgr.decode_step(
            [0],
            [z_seq[l][step : step + 1] for l in range(2)],
            [t_seq[l][step : step + 1] for l in range(2)],
            force_pytorch=True,
        )
        for l in range(2):
            dp_outs[l].append(out_l[l])
            ref_outs[l].append(refs[l].decode_step(z_seq[l][step : step + 1], t_seq[l][step : step + 1], req_id=0))

        # Verify committed page counter advances strictly by subpages_per_chunk ONLY at pos == chunk_size - 1
        expected_chunks = (step + 1) // chunk_size
        expected_pages = expected_chunks * sub
        expected_pos = (step + 1) % chunk_size
        assert mgr.get_num_committed_pages(0) == expected_pages
        assert mgr.get_num_committed_chunks(0) == expected_chunks
        assert mgr.get_chunk_pos(0) == expected_pos

    slot = mgr.get_slot_id(0)
    num_chunks = S // chunk_size
    for l in range(2):
        dp_all = torch.cat(dp_outs[l], dim=0)
        ref_all = torch.cat(ref_outs[l], dim=0)
        or_all, or_w, _ = _dense_oracle_step_by_step(
            z_seq[l], t_seq[l], w0[l], cw[l], pw[l], chunk_size=chunk_size, ttt_lr=cfg.ttt_lr
        )
        torch.testing.assert_close(dp_all, ref_all, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(dp_all, or_all, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(mgr.get_effective_weight_fp32(0, l), or_w, atol=1e-4, rtol=1e-4)

        # Verify z_pages and y_pages across every subpage seam
        for c in range(num_chunks):
            pids = [int(mgr.page_pool.page_table[slot, c * sub + s].item()) for s in range(sub)]
            z_cat = torch.cat([mgr.page_pool.z_pages[l, p] for p in pids], dim=0)
            y_cat = torch.cat([mgr.page_pool.y_pages[l, p] for p in pids], dim=0)
            z_exp = z_seq[l][c * chunk_size : (c + 1) * chunk_size]
            y_exp = _fp_conv1d_oracle(t_seq[l][c * chunk_size : (c + 1) * chunk_size], cw[l])
            assert torch.equal(z_cat, z_exp)
            torch.testing.assert_close(y_cat, y_exp, atol=1e-5, rtol=1e-5)

    mgr.free_request(0)
    assert mgr.page_pool.num_free_pages == cfg.page_pool_size


@pytest.mark.parametrize("chunk_size,phys_page_size", [(16, 4), (16, 2), (12, 4)])
def test_streaming_conv1d_stage_update_scrambled_noncontiguous_subpages(
    chunk_size: int, phys_page_size: int
) -> None:
    """Direct PyTorch fallback test with scrambled physical page IDs across seams."""
    gen = torch.Generator().manual_seed(300 + chunk_size + phys_page_size)
    d_model, d_ff = 24, 48
    sub = chunk_size // phys_page_size
    pool_size = 32
    z_pages = torch.zeros((pool_size, phys_page_size, d_ff), dtype=torch.float32)
    y_pages = torch.zeros((pool_size, phys_page_size, d_model), dtype=torch.float32)
    t_hist = torch.zeros((2, 4, d_model), dtype=torch.float32)
    page_table = torch.full((2, sub * 3), -1, dtype=torch.int32)
    # Deliberately scrambled physical page IDs for slot 1
    perm_pages = torch.randperm(pool_size, generator=gen)[: sub * 2].tolist()
    page_table[1, : sub * 2] = torch.tensor(perm_pages, dtype=torch.int32)
    num_committed = torch.zeros((2,), dtype=torch.int32)
    chunk_pos = torch.zeros((2,), dtype=torch.int32)

    cw = torch.randn((d_model, 1, 5), generator=gen, dtype=torch.float32) * 0.3
    z_all = torch.randn((chunk_size * 2, d_ff), generator=gen, dtype=torch.float32)
    t_all = torch.randn((chunk_size * 2, d_model), generator=gen, dtype=torch.float32)
    slot_ids = torch.tensor([1], dtype=torch.int32)

    for step in range(chunk_size * 2):
        streaming_conv1d_stage_update(
            z_cur=z_all[step : step + 1],
            t_cur=t_all[step : step + 1],
            conv_w=cw,
            t_hist=t_hist,
            z_pages=z_pages,
            y_pages=y_pages,
            page_table=page_table,
            num_committed_pages=num_committed,
            chunk_pos=chunk_pos,
            slot_ids=slot_ids,
            chunk_size=chunk_size,
            write_y=True,
            advance_state=True,
            force_pytorch=True,
        )

    assert int(num_committed[1].item()) == sub * 2
    assert int(chunk_pos[1].item()) == 0
    for c in range(2):
        pids = perm_pages[c * sub : (c + 1) * sub]
        z_got = torch.cat([z_pages[p] for p in pids], dim=0)
        y_got = torch.cat([y_pages[p] for p in pids], dim=0)
        y_exp = _fp_conv1d_oracle(t_all[c * chunk_size : (c + 1) * chunk_size], cw)
        assert torch.equal(z_got, z_all[c * chunk_size : (c + 1) * chunk_size])
        torch.testing.assert_close(y_got, y_exp, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 3. Adversarial mid-chunk fork subpage isolation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fork_pos", [3, 4, 5, 6])
def test_adversarial_mid_chunk_fork_subpage_isolation(fork_pos: int) -> None:
    """Fork at pos in {3,4,5,6} (pos % 4 in {3,0,1,2}) and diverge violently through commit."""
    chunk_size, phys_page_size = 16, 4
    sub = chunk_size // phys_page_size
    gen = torch.Generator().manual_seed(500 + fork_pos)
    d_model, d_ff = 32, 64
    cfg = DualPageConfig.tiny_test(
        d_model=d_model,
        d_ff=d_ff,
        num_hidden_layers=2,
        ttt_layers=(0, 1),
        chunk_size=chunk_size,
        physical_page_size=phys_page_size,
        ttt_lr=1.5,
        track="T1",
        promotion_policy="always_dual",
        dtype="float32",
        page_pool_size=64,
        max_pages_per_request=32,
    )
    w0 = [torch.randn((d_model, d_ff), generator=gen, dtype=torch.float32) * 0.05 for _ in range(2)]
    cw = [torch.randn((d_model, 1, 5), generator=gen, dtype=torch.float32) * 0.25 for _ in range(2)]
    pw = [_make_asymmetric_proj(d_model, gen, torch.float32) for _ in range(2)]

    mgr = DualPageStateManager(cfg, w0, cw, pw, dtype=torch.float32)
    refs = [OfficialSequentialTTTReference(w0[l], cw[l], pw[l], cfg, mode="fp32_oracle") for l in range(2)]

    pre_len = chunk_size + fork_pos
    z_pre = [torch.randn((pre_len, d_ff), generator=gen, dtype=torch.float32) * 0.3 for _ in range(2)]
    t_pre = [torch.randn((pre_len, d_model), generator=gen, dtype=torch.float32) * 0.3 for _ in range(2)]

    mgr.register_request(0)
    mgr.prefill_chunks(0, z_pre, t_pre)
    for l in range(2):
        refs[l].register_request(0)
        refs[l].forward_sequence(z_pre[l], t_pre[l], req_id=0)

    assert mgr.get_num_committed_pages(0) == sub
    assert mgr.get_chunk_pos(0) == fork_pos

    # Record committed page IDs before fork
    src_slot = mgr.get_slot_id(0)
    committed_pids_before = [int(mgr.page_pool.page_table[src_slot, p].item()) for p in range(sub)]
    z_commit_snap = [mgr.page_pool.z_pages[l, committed_pids_before].clone() for l in range(2)]
    y_commit_snap = [mgr.page_pool.y_pages[l, committed_pids_before].clone() for l in range(2)]

    # Fork src(0) -> dst(1)
    mgr.fork_request(0, 1)
    dst_slot = mgr.get_slot_id(1)
    for l in range(2):
        refs[l].fork_request(0, 1)

    # Committed chunk 0 pages MUST be shared (zero-copy)
    for p in range(sub):
        assert int(mgr.page_pool.page_table[dst_slot, p].item()) == committed_pids_before[p]

    # Feed COMPLETELY DIFFERENT (large opposite-sign) tokens through chunk 1 commit and into chunk 2
    rem_steps = (chunk_size - fork_pos) + 6
    z_src = [torch.randn((rem_steps, d_ff), generator=gen, dtype=torch.float32) * 0.9 + 1.5 for _ in range(2)]
    t_src = [torch.randn((rem_steps, d_model), generator=gen, dtype=torch.float32) * 0.9 + 1.5 for _ in range(2)]
    z_dst = [-torch.randn((rem_steps, d_ff), generator=gen, dtype=torch.float32) * 0.9 - 2.5 for _ in range(2)]
    t_dst = [-torch.randn((rem_steps, d_model), generator=gen, dtype=torch.float32) * 0.9 - 2.5 for _ in range(2)]

    for step in range(rem_steps):
        dp_out = mgr.decode_step(
            [0, 1],
            [torch.cat([z_src[l][step : step + 1], z_dst[l][step : step + 1]], dim=0) for l in range(2)],
            [torch.cat([t_src[l][step : step + 1], t_dst[l][step : step + 1]], dim=0) for l in range(2)],
            force_pytorch=True,
        )
        for l in range(2):
            r_src = refs[l].decode_step(z_src[l][step : step + 1], t_src[l][step : step + 1], req_id=0)
            r_dst = refs[l].decode_step(z_dst[l][step : step + 1], t_dst[l][step : step + 1], req_id=1)
            torch.testing.assert_close(dp_out[l][0:1], r_src, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(dp_out[l][1:2], r_dst, atol=1e-4, rtol=1e-4)

    # Verify zero corruption of shared committed chunk 0 pages
    for l in range(2):
        assert torch.equal(mgr.page_pool.z_pages[l, committed_pids_before], z_commit_snap[l])
        assert torch.equal(mgr.page_pool.y_pages[l, committed_pids_before], y_commit_snap[l])

        # Verify full chunk 1 z_pages & y_pages for src and dst separately against exact F.conv1d
        t_src_c1 = torch.cat([t_pre[l][chunk_size:], t_src[l][: chunk_size - fork_pos]], dim=0)
        t_dst_c1 = torch.cat([t_pre[l][chunk_size:], t_dst[l][: chunk_size - fork_pos]], dim=0)
        z_src_c1 = torch.cat([z_pre[l][chunk_size:], z_src[l][: chunk_size - fork_pos]], dim=0)
        z_dst_c1 = torch.cat([z_pre[l][chunk_size:], z_dst[l][: chunk_size - fork_pos]], dim=0)

        p_src = [int(mgr.page_pool.page_table[src_slot, sub + s].item()) for s in range(sub)]
        p_dst = [int(mgr.page_pool.page_table[dst_slot, sub + s].item()) for s in range(sub)]
        assert torch.equal(torch.cat([mgr.page_pool.z_pages[l, p] for p in p_src], dim=0), z_src_c1)
        assert torch.equal(torch.cat([mgr.page_pool.z_pages[l, p] for p in p_dst], dim=0), z_dst_c1)
        torch.testing.assert_close(
            torch.cat([mgr.page_pool.y_pages[l, p] for p in p_src], dim=0),
            _fp_conv1d_oracle(t_src_c1, cw[l]),
            atol=1e-5,
            rtol=1e-5,
        )
        torch.testing.assert_close(
            torch.cat([mgr.page_pool.y_pages[l, p] for p in p_dst], dim=0),
            _fp_conv1d_oracle(t_dst_c1, cw[l]),
            atol=1e-5,
            rtol=1e-5,
        )

        # Verify effective weights match independent reference forks
        torch.testing.assert_close(mgr.get_effective_weight_fp32(0, l), refs[l].get_weight(0), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(mgr.get_effective_weight_fp32(1, l), refs[l].get_weight(1), atol=1e-4, rtol=1e-4)

    mgr.free_request(0)
    mgr.free_request(1)
    assert mgr.page_pool.num_free_pages == cfg.page_pool_size


@pytest.mark.parametrize("fork_pos", [1, 2, 3])
def test_fork_isolation_pphys_1_conv5_exposes_two_subpage_lookback(fork_pos: int) -> None:
    """Post-fix P1-1: P_phys=1, C=4, conv5 fork at pos in {1,2,3} isolates all mutated subpages."""
    gen = torch.Generator().manual_seed(600 + fork_pos)
    d_model, d_ff, C, P = 16, 32, 4, 1
    cfg = DualPageConfig.tiny_test(
        d_model=d_model,
        d_ff=d_ff,
        num_hidden_layers=2,
        ttt_layers=(0,),
        chunk_size=C,
        physical_page_size=P,
        ttt_lr=1.0,
        track="T1",
        promotion_policy="always_dual",
        dtype="float32",
        page_pool_size=32,
        max_pages_per_request=16,
    )
    w0 = [torch.randn((d_model, d_ff), generator=gen) * 0.05]
    cw = [torch.randn((d_model, 1, 5), generator=gen) * 0.3]
    pw = [_make_asymmetric_proj(d_model, gen, torch.float32)]
    mgr = DualPageStateManager(cfg, w0, cw, pw, dtype=torch.float32)
    ref = OfficialSequentialTTTReference(w0[0], cw[0], pw[0], cfg, mode="fp32_oracle")

    z_pre = torch.randn((fork_pos, d_ff), generator=gen) * 0.3
    t_pre = torch.randn((fork_pos, d_model), generator=gen) * 0.3
    mgr.register_request(0)
    mgr.prefill_chunks(0, [z_pre], [t_pre])
    ref.register_request(0)
    ref.forward_sequence(z_pre, t_pre, req_id=0)

    mgr.fork_request(0, 1)
    ref.fork_request(0, 1)

    steps = (C - fork_pos) + 3
    z_s = torch.randn((steps, d_ff), generator=gen) + 2.0
    t_s = torch.randn((steps, d_model), generator=gen) + 2.0
    z_d = -torch.randn((steps, d_ff), generator=gen) - 3.0
    t_d = -torch.randn((steps, d_model), generator=gen) - 3.0

    for step in range(steps):
        out = mgr.decode_step(
            [0, 1],
            [torch.cat([z_s[step : step + 1], z_d[step : step + 1]], 0)],
            [torch.cat([t_s[step : step + 1], t_d[step : step + 1]], 0)],
            force_pytorch=True,
        )[0]
        r0 = ref.decode_step(z_s[step : step + 1], t_s[step : step + 1], req_id=0)
        r1 = ref.decode_step(z_d[step : step + 1], t_d[step : step + 1], req_id=1)
        torch.testing.assert_close(out[0:1], r0, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(out[1:2], r1, atol=1e-4, rtol=1e-4)

    mgr.free_request(0)
    mgr.free_request(1)
    assert mgr.page_pool.num_free_pages == cfg.page_pool_size


def test_t2_mid_chunk_fork_subpage_eta_isolation() -> None:
    """P0/P1 regression: Track T2 C=16, P_phys=4 mid-chunk fork at pos=6 must NOT share mutable chunk eta across branches."""
    gen = torch.Generator().manual_seed(991)
    d_model, d_ff, C, P = 16, 32, 16, 4
    cfg = DualPageConfig.tiny_test(
        d_model=d_model,
        d_ff=d_ff,
        num_hidden_layers=2,
        ttt_layers=(0,),
        chunk_size=C,
        physical_page_size=P,
        ttt_lr=3.0,
        track="T2",
        clip_norm=1e-5,
        promotion_policy="always_dual",
        dtype="float32",
        page_pool_size=32,
        max_pages_per_request=16,
    )
    w0 = [torch.randn((d_model, d_ff), generator=gen) * 0.05]
    cw = [torch.randn((d_model, 1, 5), generator=gen) * 0.3]
    pw = [_make_asymmetric_proj(d_model, gen, torch.float32)]
    mgr = DualPageStateManager(cfg, w0, cw, pw, dtype=torch.float32)
    ref = OfficialSequentialTTTReference(w0[0], cw[0], pw[0], cfg, mode="fp32_oracle")

    zp = torch.randn((6, d_ff), generator=gen) * 0.4
    tp = torch.randn((6, d_model), generator=gen) * 0.4
    mgr.register_request(0)
    ref.register_request(0)
    mgr.prefill_chunks(0, [zp], [tp])
    ref.forward_sequence(zp, tp, req_id=0)

    mgr.fork_request(0, 1)
    ref.fork_request(0, 1)

    steps = 12
    zs = torch.randn((steps, d_ff), generator=gen) * 0.2
    ts = torch.randn((steps, d_model), generator=gen) * 0.2
    zd = torch.randn((steps, d_ff), generator=gen) * 5.0
    td = torch.randn((steps, d_model), generator=gen) * 5.0
    for k in range(steps):
        out = mgr.decode_step(
            [0, 1],
            [torch.cat([zs[k : k + 1], zd[k : k + 1]], dim=0)],
            [torch.cat([ts[k : k + 1], td[k : k + 1]], dim=0)],
            force_pytorch=True,
        )[0]
        r0 = ref.decode_step(zs[k : k + 1], ts[k : k + 1], req_id=0)
        r1 = ref.decode_step(zd[k : k + 1], td[k : k + 1], req_id=1)
        torch.testing.assert_close(out[0:1], r0, atol=1e-6, rtol=1e-4)
        torch.testing.assert_close(out[1:2], r1, atol=1e-6, rtol=1e-4)

    torch.testing.assert_close(mgr.get_effective_weight_fp32(0, 0), ref.get_weight(0), atol=1e-6, rtol=1e-4)
    torch.testing.assert_close(mgr.get_effective_weight_fp32(1, 0), ref.get_weight(1), atol=1e-6, rtol=1e-4)
    mgr.free_request(0)
    mgr.free_request(1)
    assert mgr.page_pool.num_free_pages == cfg.page_pool_size


# ---------------------------------------------------------------------------
# 4. On-demand subpage memory verification
# ---------------------------------------------------------------------------

def test_on_demand_subpage_memory_ratio() -> None:
    """C=1024, P_phys=128 allocates <= 25% staging bytes compared to C=1024, P_phys=1024 (~288 MiB)."""
    # Use pool_size=2 to stay fast on CPU while measuring exact Qwen3-4B 6-layer page tensors
    cfg_full = DualPageConfig.qwen3_4b_6layer(
        chunk_size=1024, physical_page_size=1024, page_pool_size=2, max_batch_size=2, max_pages_per_request=2
    )
    cfg_sub = DualPageConfig.qwen3_4b_6layer(
        chunk_size=1024, physical_page_size=128, page_pool_size=2, max_batch_size=2, max_pages_per_request=16
    )
    # Use meta device so zero RAM is wasted while verifying exact tensor shapes/element_sizes
    pool_full = DualPagePool(cfg_full, device=torch.device("meta"), dtype=torch.bfloat16)
    pool_sub = DualPagePool(cfg_sub, device=torch.device("meta"), dtype=torch.bfloat16)

    bytes_per_page_full = (
        pool_full.z_pages[:, 0].numel() * pool_full.z_pages.element_size()
        + pool_full.y_pages[:, 0].numel() * pool_full.y_pages.element_size()
    )
    bytes_per_page_sub = (
        pool_sub.z_pages[:, 0].numel() * pool_sub.z_pages.element_size()
        + pool_sub.y_pages[:, 0].numel() * pool_sub.y_pages.element_size()
    )
    # 6 layers * 1024 * (9728 + 2560) * 2 bytes = 150,994,944 bytes = 144.0 MiB/page (288.0 MiB for 2-page staging)
    assert bytes_per_page_full == 144 * 1024 * 1024
    assert bytes_per_page_sub == 18 * 1024 * 1024
    assert 2 * bytes_per_page_full == 288 * 1024 * 1024
    assert 2 * bytes_per_page_sub == 36 * 1024 * 1024
    assert bytes_per_page_sub <= 0.25 * bytes_per_page_full


# ---------------------------------------------------------------------------
# 5. Rollback alignment & promote with subpages
# ---------------------------------------------------------------------------

def test_subpage_rollback_alignment_and_promote_exactness() -> None:
    gen = torch.Generator().manual_seed(707)
    d_model, d_ff, C, P = 32, 64, 16, 4
    sub = C // P
    for track in ("T1", "T2"):
        cfg = DualPageConfig.tiny_test(
            d_model=d_model,
            d_ff=d_ff,
            num_hidden_layers=2,
            ttt_layers=(0, 1),
            chunk_size=C,
            physical_page_size=P,
            ttt_lr=1.5 if track == "T1" else 3.0,
            track=track,
            clip_norm=1e-5,
            promotion_policy="always_dual",
            dtype="float32",
            page_pool_size=64,
            max_pages_per_request=32,
        )
        w0 = [torch.randn((d_model, d_ff), generator=gen) * 0.05 for _ in range(2)]
        cw = [torch.randn((d_model, 1, 5), generator=gen) * 0.25 for _ in range(2)]
        pw = [_make_asymmetric_proj(d_model, gen, torch.float32) for _ in range(2)]

        mgr = DualPageStateManager(cfg, w0, cw, pw, dtype=torch.float32)
        refs = [OfficialSequentialTTTReference(w0[l], cw[l], pw[l], cfg, mode="fp32_oracle") for l in range(2)]

        z_seq = [torch.randn((2 * C + 5, d_ff), generator=gen) * 0.4 for _ in range(2)]
        t_seq = [torch.randn((2 * C + 5, d_model), generator=gen) * 0.4 for _ in range(2)]
        mgr.register_request(0)
        mgr.prefill_chunks(0, z_seq, t_seq)
        for l in range(2):
            refs[l].register_request(0)
            refs[l].forward_sequence(z_seq[l], t_seq[l], req_id=0)

        assert mgr.get_num_committed_pages(0) == 2 * sub
        # Misaligned rollbacks must raise ValueError
        for bad_target in (1, 2, 3, 5, 6, 7, -1, 2 * sub + 1):
            with pytest.raises(ValueError):
                mgr.rollback_request(0, bad_target)

        # Fork sibling keeping 2 chunks before rolling back req 0 to 1 chunk
        mgr.fork_request(0, 1)
        mgr.rollback_request(0, sub)
        assert mgr.get_num_committed_pages(0) == sub
        assert mgr.get_chunk_pos(0) == 0

        # Sibling retains full 2 chunks untouched and promotes accurately across subpages
        w_before = [mgr.get_effective_weight_fp32(1, l) for l in range(2)]
        new_aid = mgr.promote_to_primal(1)
        assert new_aid != 0
        assert mgr.get_num_committed_pages(1) == 0
        assert mgr.get_chunk_pos(1) == 5  # partial tail preserved!
        for l in range(2):
            w_after = mgr.get_effective_weight_fp32(1, l)
            torch.testing.assert_close(w_before[l], refs[l].get_weight(0), atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(w_after, refs[l].get_weight(0), atol=1e-4, rtol=1e-4)

        # Verify zero leaks on free
        mgr.free_request(0)
        mgr.free_request(1)
        assert mgr.page_pool.num_free_pages == cfg.page_pool_size


# ---------------------------------------------------------------------------
# 6. Track T2 with subpages: eager vs device-side CUDA-Graph masked path
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("chunk_size,phys_page_size", [(12, 4), (16, 4)])
def test_t2_subpage_eager_vs_device_masked_exact_parity(chunk_size: int, phys_page_size: int) -> None:
    sub = chunk_size // phys_page_size
    gen = torch.Generator().manual_seed(808 + chunk_size)
    d_model, d_ff = 32, 64
    cfg = DualPageConfig.tiny_test(
        d_model=d_model,
        d_ff=d_ff,
        num_hidden_layers=2,
        ttt_layers=(0, 1),
        chunk_size=chunk_size,
        physical_page_size=phys_page_size,
        ttt_lr=3.0,
        track="T2",
        clip_norm=1e-5,
        promotion_policy="always_dual",
        dtype="float32",
        page_pool_size=64,
        max_pages_per_request=32,
    )
    w0 = [torch.randn((d_model, d_ff), generator=gen) * 0.05 for _ in range(2)]
    cw = [torch.randn((d_model, 1, 5), generator=gen) * 0.25 for _ in range(2)]
    pw = [_make_asymmetric_proj(d_model, gen, torch.float32) for _ in range(2)]

    z0 = [torch.randn((chunk_size, d_ff), generator=gen) * 0.5 for _ in range(2)]
    t0 = [torch.randn((chunk_size, d_model), generator=gen) * 0.5 for _ in range(2)]
    z1 = [torch.randn((chunk_size - 2, d_ff), generator=gen) * 0.5 for _ in range(2)]
    t1 = [torch.randn((chunk_size - 2, d_model), generator=gen) * 0.5 for _ in range(2)]

    def _build_pair():
        m = DualPageStateManager(cfg, w0, cw, pw, dtype=torch.float32)
        m.register_request(0)
        m.register_request(1)
        # Stage chunk_size - 1 tokens for req 0, fewer for req 1
        m.prefill_chunks(0, [z0[l][: chunk_size - 1] for l in range(2)], [t0[l][: chunk_size - 1] for l in range(2)])
        m.prefill_chunks(1, [z1[l] for l in range(2)], [t1[l] for l in range(2)])
        m.ensure_staging_capacity([0, 1], lookahead=2)
        slots = torch.tensor([m.get_slot_id(0), m.get_slot_id(1)], dtype=torch.int32)
        for l in range(2):
            m.decode_layer_step(
                l,
                torch.cat([z0[l][-1:], z0[l][-1:]], dim=0),
                torch.cat([t0[l][-1:], t0[l][-1:]], dim=0),
                slots,
                single_anchor_id=0,
                advance_state=False,
                force_pytorch=True,
            )
        return m, slots

    mgr_eager, slots_e = _build_pair()
    mgr_dev, slots_d = _build_pair()

    cm_e = mgr_eager.finish_decode_step(slots_e, in_cuda_graph=False)
    cm_d = mgr_dev.finish_decode_step(slots_d, in_cuda_graph=True)

    assert cm_e.tolist() == [True, False]
    assert cm_d.tolist() == [True, False]
    assert mgr_eager.get_num_committed_pages(0) == sub
    assert mgr_dev.get_num_committed_pages(0) == sub
    assert mgr_eager.get_num_committed_pages(1) == 0
    assert mgr_dev.get_num_committed_pages(1) == 0

    s0_e, s0_d = mgr_eager.get_slot_id(0), mgr_dev.get_slot_id(0)
    s1_e, s1_d = mgr_eager.get_slot_id(1), mgr_dev.get_slot_id(1)
    for l in range(2):
        _, _, exp_etas = _dense_oracle_step_by_step(
            z0[l], t0[l], w0[l], cw[l], pw[l], chunk_size=chunk_size, ttt_lr=3.0, track="T2", clip_norm=1e-5
        )
        eta_exp = exp_etas[0]
        pids0_e = [int(mgr_eager.page_pool.page_table[s0_e, p].item()) for p in range(sub)]
        pids0_d = [int(mgr_dev.page_pool.page_table[s0_d, p].item()) for p in range(sub)]
        for p_e, p_d in zip(pids0_e, pids0_d):
            val_e = float(mgr_eager.page_pool.eta_pages[l, p_e].item())
            val_d = float(mgr_dev.page_pool.eta_pages[l, p_d].item())
            assert val_e == pytest.approx(val_d, rel=1e-6, abs=1e-12)
            assert val_e == pytest.approx(eta_exp, rel=1e-4, abs=1e-12)
            assert val_e < 1e-3  # clipping genuinely active!

        # Uncommitted request 1 staging page eta untouched (still raw ttt_lr=3.0)
        p1_e = int(mgr_eager.page_pool.page_table[s1_e, 0].item())
        p1_d = int(mgr_dev.page_pool.page_table[s1_d, 0].item())
        assert float(mgr_eager.page_pool.eta_pages[l, p1_e].item()) == pytest.approx(3.0)
        assert float(mgr_dev.page_pool.eta_pages[l, p1_d].item()) == pytest.approx(3.0)


# ---------------------------------------------------------------------------
# 7. Mutation checks for subpages & isolate_prev
# ---------------------------------------------------------------------------

def test_mutation_broken_subpages_per_chunk_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fault: advance_chunk_pointers commits only 1 subpage instead of subpages_per_chunk."""
    def broken_advance(num_committed_pages, chunk_pos, slot_ids, chunk_size, subpages_per_chunk=1):
        slots_l = slot_ids.to(torch.long)
        pos = chunk_pos.index_select(0, slots_l)
        is_boundary = pos == (chunk_size - 1)
        inc = is_boundary.to(num_committed_pages.dtype) * 1  # BUG: ignores subpages_per_chunk!
        num_committed_pages[slots_l] = num_committed_pages.index_select(0, slots_l) + inc
        chunk_pos[slots_l] = torch.where(is_boundary, torch.zeros_like(pos), pos + 1)
        return is_boundary

    monkeypatch.setattr(mgr_mod, "advance_chunk_pointers", broken_advance)
    with pytest.raises(AssertionError):
        test_subpage_streaming_exactness_and_seams(chunk_size=16, phys_page_size=4)


def test_mutation_broken_isolate_prev_subpage_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fault: disable isolate_prev_sub in fork_request at pos=4 (mutates sibling's subpage 0!)."""
    orig_fork = DualPageStateManager.fork_request

    def broken_fork(self, src_id: int, dst_id: int, *, reserve_pages=None) -> int:
        slot = orig_fork(self, src_id, dst_id, reserve_pages=reserve_pages)
        # Re-link dst's previous subpage (index sub) back to src's live subpage (BUG!)
        sub = self.page_pool.subpages_per_chunk
        src_slot = self.get_slot_id(src_id)
        src_prev_pid = self._requests[src_id].assigned_pages[sub]
        dst_meta = self._requests[dst_id]
        dst_prev_pid = dst_meta.assigned_pages[sub]
        self.page_pool.decref(dst_prev_pid)
        self.page_pool.incref(src_prev_pid)
        dst_meta.assigned_pages[sub] = src_prev_pid
        self._sync_slot_page_table(dst_meta)
        return slot

    monkeypatch.setattr(DualPageStateManager, "fork_request", broken_fork)
    with pytest.raises(AssertionError):
        test_adversarial_mid_chunk_fork_subpage_isolation(fork_pos=4)
