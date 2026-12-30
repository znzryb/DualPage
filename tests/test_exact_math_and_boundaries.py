"""Independent exact-math, Conv1D boundary, asymmetric proj_w, visibility, and Track T1/T2 tests.

All ground-truth oracles in this file are implemented from first principles (without
calling production helpers like `intra_chunk_conv1d` or `OfficialSequentialTTTReference`)
to prevent circular self-verification.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import pytest
import torch
import torch.nn.functional as F

from dualpage import (
    DualPageConfig,
    DualPageStateManager,
    OfficialSequentialTTTReference,
    PLLMFP32Baseline,
    RWTTTBaseline,
    compute_chunk_frobenius_norm_dual,
    flash_dual_ttt,
    intra_chunk_conv1d,
    streaming_conv1d_stage_update,
)
from dualpage.kernels.flash_dual_ttt import advance_chunk_pointers


# ---------------------------------------------------------------------------
# Independent from-scratch first-principles oracle (zero production code shared)
# ---------------------------------------------------------------------------


def oracle_intra_chunk_conv1d(t_chunk: torch.Tensor, conv_w: torch.Tensor) -> torch.Tensor:
    """Explicit loop-based 5-tap depthwise intra-chunk Conv1D with strict zero padding."""
    C, D = t_chunk.shape
    t_f = t_chunk.float()
    w_f = conv_w[:, 0, :].float()  # [D, 5]
    out = torch.zeros((C, D), dtype=torch.float32, device=t_chunk.device)
    for pos in range(C):
        acc = torch.zeros((D,), dtype=torch.float32, device=t_chunk.device)
        for tap, offset in enumerate((-2, -1, 0, 1, 2)):
            src = pos + offset
            if 0 <= src < C:
                acc = acc + t_f[src] * w_f[:, tap]
        out[pos] = acc
    return out.to(t_chunk.dtype)


def oracle_ttt_sequence(
    z_seq: torch.Tensor,
    t_seq: torch.Tensor,
    w_down_0: torch.Tensor,
    conv_w: torch.Tensor,
    proj_w: Optional[torch.Tensor],
    *,
    chunk_size: int,
    ttt_lr: float,
    track: str = "T1",
    clip_norm: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor, List[float]]:
    """Independent FP32 first-principles oracle for single-layer In-Place TTT.

    Enforces:
    - Strictly intra-chunk 5-tap depthwise Conv1D (zero-padded at chunk edges)
    - Asymmetric proj_w: v = t_conv @ proj_w (NO transpose)
    - Read-old-within-chunk visibility: tokens 0..C-1 read W_{k-1}, commit at C-1
    - Track T1 unclipped vs Track T2 exact Frobenius clip ||v^T @ z||_F <= clip_norm
    """
    S, _ = z_seq.shape
    w_f32 = w_down_0.float().clone()
    outs = []
    etas: List[float] = []

    z_buf: List[torch.Tensor] = []
    t_buf: List[torch.Tensor] = []

    for i in range(S):
        # Always read with weight from strictly prior completed chunks
        o_i = (z_seq[i : i + 1].float() @ w_f32.T).to(z_seq.dtype)
        outs.append(o_i)
        z_buf.append(z_seq[i])
        t_buf.append(t_seq[i])

        if len(z_buf) == chunk_size:
            zc = torch.stack(z_buf, dim=0)
            tc = torch.stack(t_buf, dim=0)
            t_conv = oracle_intra_chunk_conv1d(tc, conv_w)
            vc = (t_conv.float() @ proj_w.float()) if proj_w is not None else t_conv.float()
            delta_raw = vc.T @ zc.float()
            if track == "T1":
                eta = float(ttt_lr)
            else:
                fnorm = float(torch.linalg.norm(delta_raw).item())
                denom = max(fnorm, clip_norm)
                eta = float(ttt_lr) * min(1.0, clip_norm / denom)
            w_f32 = w_f32 + eta * delta_raw
            etas.append(eta)
            z_buf.clear()
            t_buf.clear()

    return torch.cat(outs, dim=0), w_f32, etas


def make_strongly_asymmetric_proj(d_model: int, gen: torch.Generator, dtype: torch.dtype) -> torch.Tensor:
    """Create a strongly asymmetric matrix (W != W^T) so transposing proj_w causes huge error."""
    base = torch.randn((d_model, d_model), generator=gen, dtype=torch.float32)
    upper = torch.triu(base, diagonal=1) * 2.5
    lower = -torch.tril(base, diagonal=-1) * 0.4
    diag = torch.diag(torch.linspace(0.5, 1.5, d_model))
    w = (upper + lower + diag) / (d_model ** 0.5)
    assert torch.linalg.norm(w - w.T) > 0.5 * torch.linalg.norm(w)
    return w.to(dtype)


# ---------------------------------------------------------------------------
# 1. Strictly intra-chunk 5-tap Conv1D & zero cross-chunk leakage
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 4, 5, 8, 13, 16])
def test_streaming_conv1d_exact_all_chunk_sizes_and_no_cross_chunk_leakage(chunk_size: int) -> None:
    """Verify streaming 5-tap Conv1D matches F.conv1d and explicit oracle across chunk edges.

    Chunk 0 uses huge magnitude (+500.0) while chunk 1 uses small magnitude (~0.01) to
    amplify ANY stale leakage from chunk 0's t_hist into chunk 1's pos=0, 1 outputs.
    """
    gen = torch.Generator().manual_seed(100 + chunk_size)
    d_model = 32
    d_ff = 48
    conv_w = torch.randn((d_model, 1, 5), generator=gen, dtype=torch.float32)

    # Chunk 0: adversarial huge values; Chunk 1: tiny values
    t_chunk0 = torch.randn((chunk_size, d_model), generator=gen, dtype=torch.float32) * 500.0
    t_chunk1 = torch.randn((chunk_size, d_model), generator=gen, dtype=torch.float32) * 0.01
    z_all = torch.randn((2 * chunk_size, d_ff), generator=gen, dtype=torch.float32)

    expected_y0 = oracle_intra_chunk_conv1d(t_chunk0, conv_w)
    expected_y1 = oracle_intra_chunk_conv1d(t_chunk1, conv_w)

    # Cross-check production intra_chunk_conv1d against independent oracle
    torch.testing.assert_close(intra_chunk_conv1d(t_chunk0, conv_w), expected_y0, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(intra_chunk_conv1d(t_chunk1, conv_w), expected_y1, atol=1e-5, rtol=1e-5)

    # Run streaming updater across 2 consecutive chunks WITHOUT resetting t_hist between chunks
    z_pages = torch.full((4, chunk_size, d_ff), float("nan"), dtype=torch.float32)
    y_pages = torch.full((4, chunk_size, d_model), float("nan"), dtype=torch.float32)
    t_hist = torch.full((1, 4, d_model), 9999.0, dtype=torch.float32)  # adversarial garbage init!
    page_table = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32)
    num_committed = torch.zeros((1,), dtype=torch.int32)
    chunk_pos = torch.zeros((1,), dtype=torch.int32)
    slots = torch.tensor([0], dtype=torch.int32)

    t_seq = torch.cat([t_chunk0, t_chunk1], dim=0)
    for step in range(2 * chunk_size):
        streaming_conv1d_stage_update(
            z_cur=z_all[step : step + 1],
            t_cur=t_seq[step : step + 1],
            conv_w=conv_w,
            t_hist=t_hist,
            z_pages=z_pages,
            y_pages=y_pages,
            page_table=page_table,
            num_committed_pages=num_committed,
            chunk_pos=chunk_pos,
            slot_ids=slots,
            write_y=True,
            advance_state=True,
            force_pytorch=True,
        )

    assert int(num_committed[0].item()) == 2
    assert int(chunk_pos[0].item()) == 0
    # Chunk 0 must be completely unaffected by initial garbage 9999.0 in t_hist
    torch.testing.assert_close(y_pages[0], expected_y0, atol=1e-3, rtol=1e-5)
    # Chunk 1 must have ZERO leakage from chunk 0's 500.0 values
    torch.testing.assert_close(y_pages[1], expected_y1, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(z_pages[0], z_all[:chunk_size], atol=0.0, rtol=0.0)
    torch.testing.assert_close(z_pages[1], z_all[chunk_size:], atol=0.0, rtol=0.0)


# ---------------------------------------------------------------------------
# 2. Asymmetric proj_w orientation across ALL components
# ---------------------------------------------------------------------------


def test_asymmetric_proj_w_no_transpose_all_components() -> None:
    """Strongly asymmetric proj_w must match v = t_conv @ proj_w (NO transpose) everywhere."""
    gen = torch.Generator().manual_seed(777)
    C = 8
    d_model = 48
    d_ff = 64
    dtype = torch.float32  # FP32 so any transpose mistake is unmistakable

    cfg = DualPageConfig.tiny_test(
        d_model=d_model,
        d_ff=d_ff,
        num_hidden_layers=2,
        ttt_layers=(0,),
        chunk_size=C,
        ttt_lr=1.5,
        track="T1",
        promotion_policy="always_dual",
        dtype="float32",
    )
    w0 = [torch.randn((d_model, d_ff), generator=gen, dtype=dtype) * 0.05]
    cw = [torch.randn((d_model, 1, 5), generator=gen, dtype=dtype) * 0.2]
    pw = [make_strongly_asymmetric_proj(d_model, gen, dtype)]

    S = 2 * C + 3
    z_seq = torch.randn((S, d_ff), generator=gen, dtype=dtype) * 0.3
    t_seq = torch.randn((S, d_model), generator=gen, dtype=dtype) * 0.3

    oracle_out, oracle_w, _ = oracle_ttt_sequence(
        z_seq, t_seq, w0[0], cw[0], pw[0], chunk_size=C, ttt_lr=cfg.ttt_lr, track="T1"
    )
    # Verify transposed proj_w would produce a massively different result
    wrong_out, _, _ = oracle_ttt_sequence(
        z_seq, t_seq, w0[0], cw[0], pw[0].T.contiguous(), chunk_size=C, ttt_lr=cfg.ttt_lr, track="T1"
    )
    assert float((oracle_out[C:] - wrong_out[C:]).abs().max().item()) > 0.1

    ref = OfficialSequentialTTTReference(w0[0], cw[0], pw[0], cfg, mode="fp32_oracle")
    dp = DualPageStateManager(cfg, w0, cw, pw, dtype=dtype)
    pllm = PLLMFP32Baseline(cfg, w0, cw, pw, dtype=dtype)
    rw = RWTTTBaseline(cfg, w0, cw, pw, dtype=dtype)

    dp.register_request(0)
    pllm.register_request(0)
    rw.register_request(0)

    # Split into prefill (C+1) + decode (C+2) to test BOTH prefill and decode paths!
    split = C + 1
    ref_out = torch.cat(
        [
            ref.forward_sequence(z_seq[:split], t_seq[:split], req_id=0),
            torch.cat(
                [ref.decode_step(z_seq[i : i + 1], t_seq[i : i + 1], req_id=0) for i in range(split, S)],
                dim=0,
            ),
        ],
        dim=0,
    )
    dp_pre = dp.prefill_chunks(0, [z_seq[:split]], [t_seq[:split]])[0]
    dp_dec = torch.cat(
        [dp.decode_step([0], [z_seq[i : i + 1]], [t_seq[i : i + 1]])[0] for i in range(split, S)],
        dim=0,
    )
    dp_out = torch.cat([dp_pre, dp_dec], dim=0)

    pllm_pre = pllm.prefill_chunks(0, [z_seq[:split]], [t_seq[:split]])[0]
    pllm_dec = torch.cat(
        [pllm.decode_step([0], [z_seq[i : i + 1]], [t_seq[i : i + 1]])[0] for i in range(split, S)],
        dim=0,
    )
    pllm_out = torch.cat([pllm_pre, pllm_dec], dim=0)

    rw_pre = rw.prefill_chunks(0, [z_seq[:split]], [t_seq[:split]])[0]
    rw_dec = torch.cat(
        [rw.decode_step([0], [z_seq[i : i + 1]], [t_seq[i : i + 1]])[0] for i in range(split, S)],
        dim=0,
    )
    rw_out = torch.cat([rw_pre, rw_dec], dim=0)

    torch.testing.assert_close(ref_out, oracle_out, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(dp_out, oracle_out, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(pllm_out, oracle_out, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(rw_out, oracle_out, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(dp.get_effective_weight_fp32(0, 0), oracle_w, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# 3. ALL mid-chunk prefill + decode offsets (C-2, C-1, C, C+1, C+2, C+3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prefill_offset", [-2, -1, 0, 1, 2, 3])
@pytest.mark.parametrize("ttt_target", ["hidden_states", "input_embed"])
@pytest.mark.parametrize("track", ["T1", "T2"])
def test_all_mid_chunk_prefill_decode_offsets(
    prefill_offset: int,
    ttt_target: str,
    track: str,
) -> None:
    """Prefill ending at C-2, C-1, C, C+1, C+2, C+3 followed by decode across 2+ boundaries."""
    C = 8
    s_prefill = C + prefill_offset
    s_decode = 2 * C + 4
    S = s_prefill + s_decode
    d_model, d_ff = 32, 64
    dtype = torch.float32

    gen = torch.Generator().manual_seed(1000 + prefill_offset * 17 + (0 if track == "T1" else 3))
    cfg = DualPageConfig.tiny_test(
        d_model=d_model,
        d_ff=d_ff,
        num_hidden_layers=4,
        ttt_layers=(0, 2),
        chunk_size=C,
        ttt_lr=2.0,
        ttt_target=ttt_target,
        track=track,
        clip_norm=1e-5,
        promotion_policy="always_dual",
        dtype="float32",
    )

    w0 = [torch.randn((d_model, d_ff), generator=gen, dtype=dtype) * 0.03 for _ in range(2)]
    cw_shared = torch.randn((d_model, 1, 5), generator=gen, dtype=dtype) * 0.2
    # Test distinct conv_w across layers under hidden_states, shared under input_embed
    cw = [cw_shared, cw_shared.clone()] if ttt_target == "input_embed" else [
        cw_shared,
        torch.randn((d_model, 1, 5), generator=gen, dtype=dtype) * 0.2,
    ]
    pw = [make_strongly_asymmetric_proj(d_model, gen, dtype) for _ in range(2)]

    z_full = [torch.randn((S, d_ff), generator=gen, dtype=dtype) * 0.25 for _ in range(2)]
    t_shared = torch.randn((S, d_model), generator=gen, dtype=dtype) * 0.25
    t_full = [t_shared, t_shared] if ttt_target == "input_embed" else [
        t_shared,
        torch.randn((S, d_model), generator=gen, dtype=dtype) * 0.25,
    ]

    dp = DualPageStateManager(cfg, w0, cw, pw, dtype=dtype)
    dp.register_request(0)

    dp_pre = dp.prefill_chunks(
        0,
        [z_full[l][:s_prefill] for l in range(2)],
        [t_full[l][:s_prefill] for l in range(2)],
    )
    dp_dec = [[], []]
    for step in range(s_prefill, S):
        o_step = dp.decode_step(
            [0],
            [z_full[l][step : step + 1] for l in range(2)],
            [t_full[l][step : step + 1] for l in range(2)],
        )
        for l in range(2):
            dp_dec[l].append(o_step[l])

    for l in range(2):
        dp_all = torch.cat([dp_pre[l]] + dp_dec[l], dim=0)
        oracle_all, oracle_w, _ = oracle_ttt_sequence(
            z_full[l],
            t_full[l],
            w0[l],
            cw[l],
            pw[l],
            chunk_size=C,
            ttt_lr=cfg.ttt_lr,
            track=track,
            clip_norm=cfg.clip_norm,
        )
        torch.testing.assert_close(dp_all, oracle_all, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(dp.get_effective_weight_fp32(0, l), oracle_w, atol=1e-4, rtol=1e-4)

    assert dp.get_num_committed_pages(0) == S // C
    assert dp.get_chunk_pos(0) == S % C


def test_input_embed_with_distinct_per_layer_conv_w_does_not_corrupt_y_pages() -> None:
    """When ttt_target='input_embed' but conv_w differs across layers, y_pages must NOT alias."""
    C = 8
    d_model, d_ff = 32, 64
    dtype = torch.float32
    gen = torch.Generator().manual_seed(2026)

    cfg = DualPageConfig.tiny_test(
        d_model=d_model,
        d_ff=d_ff,
        num_hidden_layers=4,
        ttt_layers=(0, 2),
        chunk_size=C,
        ttt_target="input_embed",
        track="T1",
        promotion_policy="always_dual",
        dtype="float32",
    )
    w0 = [torch.randn((d_model, d_ff), generator=gen, dtype=dtype) * 0.03 for _ in range(2)]
    cw = [torch.randn((d_model, 1, 5), generator=gen, dtype=dtype) * 0.25 for _ in range(2)]
    pw = [make_strongly_asymmetric_proj(d_model, gen, dtype) for _ in range(2)]

    dp = DualPageStateManager(cfg, w0, cw, pw, dtype=dtype)
    assert dp.page_pool.num_y_banks == 2, "Distinct conv_w must disable shared_y_bank!"

    dp.register_request(0)
    S = 2 * C + 2
    z_full = [torch.randn((S, d_ff), generator=gen, dtype=dtype) * 0.3 for _ in range(2)]
    t_shared = torch.randn((S, d_model), generator=gen, dtype=dtype) * 0.3

    dp_pre = dp.prefill_chunks(0, [z_full[l][: C + 3] for l in range(2)], [t_shared[: C + 3]] * 2)
    dp_dec = [[], []]
    for step in range(C + 3, S):
        o = dp.decode_step([0], [z_full[l][step : step + 1] for l in range(2)], [t_shared[step : step + 1]] * 2)
        for l in range(2):
            dp_dec[l].append(o[l])

    for l in range(2):
        dp_all = torch.cat([dp_pre[l]] + dp_dec[l], dim=0)
        oracle_all, _, _ = oracle_ttt_sequence(
            z_full[l], t_shared, w0[l], cw[l], pw[l], chunk_size=C, ttt_lr=cfg.ttt_lr, track="T1"
        )
        torch.testing.assert_close(dp_all, oracle_all, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# 4. Exact chunk visibility ("chunk-updated, read-old-within-chunk")
# ---------------------------------------------------------------------------


def test_exact_chunk_visibility_token_c_minus_1_reads_old_token_c_reads_new() -> None:
    """Tokens 0..C-1 MUST see W_0 (zero delta); token C MUST see W_0 + delta_0."""
    C = 8
    d_model, d_ff = 32, 64
    dtype = torch.float32
    gen = torch.Generator().manual_seed(303)

    cfg = DualPageConfig.tiny_test(
        d_model=d_model,
        d_ff=d_ff,
        num_hidden_layers=2,
        ttt_layers=(0,),
        chunk_size=C,
        ttt_lr=3.0,
        track="T1",
        promotion_policy="always_dual",
        dtype="float32",
    )
    w0 = [torch.randn((d_model, d_ff), generator=gen, dtype=dtype) * 0.05]
    cw = [torch.randn((d_model, 1, 5), generator=gen, dtype=dtype) * 0.3]
    pw = [make_strongly_asymmetric_proj(d_model, gen, dtype)]

    dp = DualPageStateManager(cfg, w0, cw, pw, dtype=dtype)
    dp.register_request(0)

    z_seq = torch.randn((C + 2, d_ff), generator=gen, dtype=dtype) * 0.5
    t_seq = torch.randn((C + 2, d_model), generator=gen, dtype=dtype) * 0.5

    outs = []
    for i in range(C + 2):
        o_i = dp.decode_step([0], [z_seq[i : i + 1]], [t_seq[i : i + 1]])[0]
        outs.append(o_i)
        if i < C - 1:
            assert dp.get_num_committed_pages(0) == 0
        else:
            assert dp.get_num_committed_pages(0) == 1

    # Every token in chunk 0 (including token C-1!) MUST equal z_i @ W_0^T strictly
    base_outs = z_seq @ w0[0].T
    for i in range(C):
        torch.testing.assert_close(outs[i], base_outs[i : i + 1], atol=1e-5, rtol=1e-5)

    # Token C MUST diverge significantly from base_outs[C] and match oracle with chunk 0 committed
    oracle_all, _, _ = oracle_ttt_sequence(
        z_seq, t_seq, w0[0], cw[0], pw[0], chunk_size=C, ttt_lr=cfg.ttt_lr, track="T1"
    )
    assert float((outs[C] - base_outs[C : C + 1]).abs().max().item()) > 0.5
    torch.testing.assert_close(outs[C], oracle_all[C : C + 1], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(outs[C + 1], oracle_all[C + 1 : C + 2], atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# 5. Track T2 Frobenius norm dual identity, prefill+decode clipping, & anti-swamping
# ---------------------------------------------------------------------------


def test_frobenius_norm_dual_matches_dense() -> None:
    """Dual Gram identity ||V^T Z||_F must match dense torch.linalg.norm(V.T @ Z) in FP32."""
    gen = torch.Generator().manual_seed(404)
    for C, d_model, d_ff in [(8, 32, 64), (16, 64, 192), (32, 128, 384)]:
        v = torch.randn((C, d_model), generator=gen, dtype=torch.bfloat16)
        z = torch.randn((C, d_ff), generator=gen, dtype=torch.bfloat16)
        dense_norm = torch.linalg.norm(v.float().T @ z.float())
        dual_norm = compute_chunk_frobenius_norm_dual(v, z)
        rel = float((dense_norm - dual_norm).abs().item() / max(float(dense_norm.item()), 1e-12))
        assert rel < 1e-5, f"Dual Frobenius norm error {rel} too large for C={C}"


def test_track_t2_anti_swamping_via_live_decode_hotpath() -> None:
    """Verify DualPage retains >= 99% of 1e-5 Track T2 updates THROUGH LIVE decode_layer_step!

    Unlike E1.2 which only tested `get_effective_weight_fp32`, this tests the live
    `flash_dual_ttt` + deferred `proj_w_fp32` readout path against BF16 swamping.
    Also verifies T2 clipping on BOTH prefill AND decode chunk commits.
    """
    gen = torch.Generator().manual_seed(505)
    C = 16
    d_model, d_ff = 128, 256
    dtype = torch.bfloat16

    cfg = DualPageConfig.tiny_test(
        d_model=d_model,
        d_ff=d_ff,
        num_hidden_layers=2,
        ttt_layers=(0,),
        chunk_size=C,
        ttt_lr=1.0,
        track="T2",
        clip_norm=1e-5,
        promotion_policy="always_dual",
        page_pool_size=32,
        max_pages_per_request=24,
        dtype="bfloat16",
    )
    w0 = [torch.randn((d_model, d_ff), generator=gen, dtype=dtype) * 0.02]
    cw = [torch.randn((d_model, 1, 5), generator=gen, dtype=dtype) * 0.2]
    pw = [make_strongly_asymmetric_proj(d_model, gen, dtype)]

    ref_oracle = OfficialSequentialTTTReference(w0[0], cw[0], pw[0], cfg, mode="fp32_oracle")
    ref_bf16 = OfficialSequentialTTTReference(w0[0], cw[0], pw[0], cfg, mode="bf16_official")
    dp = DualPageStateManager(cfg, w0, cw, pw, dtype=dtype)
    pllm = PLLMFP32Baseline(cfg, w0, cw, pw, dtype=dtype)
    dp.register_request(0)
    pllm.register_request(0)

    # 6 prefill chunks + 4 decode chunks (tests T2 clipping in BOTH prefill AND decode!)
    s_pre = 6 * C
    s_dec = 4 * C
    z_pre = torch.randn((s_pre, d_ff), generator=gen, dtype=dtype)
    t_pre = torch.randn((s_pre, d_model), generator=gen, dtype=dtype)
    z_dec = torch.randn((s_dec, d_ff), generator=gen, dtype=dtype)
    t_dec = torch.randn((s_dec, d_model), generator=gen, dtype=dtype)

    ref_oracle.forward_sequence(z_pre, t_pre, req_id=0)
    ref_bf16.forward_sequence(z_pre, t_pre, req_id=0)
    dp.prefill_chunks(0, [z_pre], [t_pre])
    pllm.prefill_chunks(0, [z_pre], [t_pre])

    for i in range(s_dec):
        ref_oracle.decode_step(z_dec[i : i + 1], t_dec[i : i + 1], req_id=0)
        ref_bf16.decode_step(z_dec[i : i + 1], t_dec[i : i + 1], req_id=0)
        dp.decode_step([0], [z_dec[i : i + 1]], [t_dec[i : i + 1]])
        pllm.decode_step([0], [z_dec[i : i + 1]], [t_dec[i : i + 1]])

    assert dp.get_num_committed_pages(0) == 10
    # Verify EVERY page (both 6 prefill pages AND 4 decode pages) got clipped eta << 1.0!
    for p in range(10):
        pid = int(dp.page_pool.page_table[0, p].item())
        eta_p = float(dp.page_pool.eta_pages[0, pid].item())
        assert 0.0 < eta_p < 1e-4, f"Page {p} was not T2-clipped: eta={eta_p}"

    # Now probe LIVE flash_dual_ttt hot path directly (NOT just get_effective_weight_fp32!)
    z_probe = torch.randn((16, d_ff), generator=gen, dtype=dtype)
    slots = torch.zeros((16,), dtype=torch.int32)
    u_live = flash_dual_ttt(
        z=z_probe,
        z_pages=dp.page_pool.z_pages[0],
        y_pages=dp.page_pool.y_pages[0],
        eta_pages=dp.page_pool.eta_pages[0],
        page_table=dp.page_pool.page_table,
        num_committed_pages=dp.page_pool.num_committed_pages,
        slot_ids=slots,
        out_dtype=torch.float32,
        force_pytorch=True,
    )
    y_dp_live = u_live @ dp.proj_w_fp32[0]
    y_oracle = z_probe.float() @ ref_oracle.get_delta_fp32(0).T
    y_bf16 = z_probe.float() @ ref_bf16.get_delta_fp32(0).T
    y_pllm = z_probe.float() @ pllm.delta_pool[0, pllm.get_slot_id(0)].T

    oracle_norm = float(torch.linalg.norm(y_oracle).item())
    assert oracle_norm > 0.0
    dp_retention = float(torch.linalg.norm(y_dp_live).item()) / oracle_norm
    pllm_retention = float(torch.linalg.norm(y_pllm).item()) / oracle_norm
    bf16_retention = float(torch.linalg.norm(y_bf16).item()) / oracle_norm
    dp_cos = float(F.cosine_similarity(y_dp_live.flatten(), y_oracle.flatten(), dim=0).item())

    assert dp_retention >= 0.99, f"Live FlashDualTTT retention {dp_retention} < 0.99"
    assert dp_cos >= 0.999, f"Live FlashDualTTT cosine {dp_cos} < 0.999"
    assert pllm_retention >= 0.99, f"pLLM FP32 retention {pllm_retention} < 0.99"
    # Official BF16 in-place accumulation suffers severe swamping (>80% amplitude loss)
    assert bf16_retention < 0.25, f"Expected severe BF16 swamping, got retention={bf16_retention}"


def test_track_t2_cuda_graph_decode_commit_applies_clipping() -> None:
    """ADVERSARIAL BUG CHECK: Track T2 chunk commit inside `in_cuda_graph=True` MUST clip eta!

    If `finish_decode_step(..., in_cuda_graph=True)` skips `_apply_t2_eta_for_committed`,
    a newly committed chunk retains unclipped `eta = ttt_lr` (100,000x magnitude explosion!).
    """
    gen = torch.Generator().manual_seed(606)
    C = 4
    d_model, d_ff = 32, 64
    dtype = torch.float32

    cfg = DualPageConfig.tiny_test(
        d_model=d_model,
        d_ff=d_ff,
        num_hidden_layers=2,
        ttt_layers=(0,),
        chunk_size=C,
        ttt_lr=3.0,
        track="T2",
        clip_norm=1e-5,
        promotion_policy="always_dual",
        dtype="float32",
    )
    w0 = [torch.randn((d_model, d_ff), generator=gen, dtype=dtype) * 0.02]
    cw = [torch.randn((d_model, 1, 5), generator=gen, dtype=dtype) * 0.2]
    pw = [make_strongly_asymmetric_proj(d_model, gen, dtype)]

    dp = DualPageStateManager(cfg, w0, cw, pw, dtype=dtype)
    slot = dp.register_request(0)
    slots = torch.tensor([slot], dtype=torch.int32)

    for _ in range(C):
        z_t = torch.randn((1, d_ff), generator=gen, dtype=dtype)
        t_t = torch.randn((1, d_model), generator=gen, dtype=dtype)
        dp.decode_layer_step(0, z_t, t_t, slots, single_anchor_id=0, advance_state=False)
        dp.finish_decode_step(slots, in_cuda_graph=True)

    assert dp.get_num_committed_pages(0) == 1
    pid = int(dp.page_pool.page_table[slot, 0].item())
    eta_committed = float(dp.page_pool.eta_pages[0, pid].item())
    # Must be clipped far below ttt_lr=3.0!
    assert eta_committed < 1e-3, (
        f"P0 BUG: Track T2 decode chunk commit with in_cuda_graph=True left eta UNCLIPPED "
        f"(eta={eta_committed}, expected << 1e-3)!"
    )
