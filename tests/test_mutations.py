"""Mutation testing (fault injection via monkeypatch only) proving our test suite catches real bugs.

Every test injects a realistic, silent-failure fault via `monkeypatch` (ZERO edits to production
files) and asserts that our independent verification assertions FAIL with AssertionError.
"""

from __future__ import annotations

import importlib

import pytest
import torch

from dualpage import DualPageConfig, DualPageStateManager
from dualpage import manager as mgr_mod

fdt_mod = importlib.import_module("dualpage.kernels.flash_dual_ttt")

from test_exact_math_and_boundaries import (
    make_strongly_asymmetric_proj,
    oracle_ttt_sequence,
)


def _run_dualpage_vs_oracle(
    *,
    chunk_size: int = 8,
    track: str = "T1",
    s_prefill: int = 11,
    s_decode: int = 12,
    seed: int = 900,
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    d_model, d_ff = 32, 64
    dtype = torch.float32
    cfg = DualPageConfig.tiny_test(
        d_model=d_model,
        d_ff=d_ff,
        num_hidden_layers=2,
        ttt_layers=(0,),
        chunk_size=chunk_size,
        ttt_lr=2.0,
        track=track,
        clip_norm=1e-5,
        promotion_policy="always_dual",
        dtype="float32",
    )
    w0 = [torch.randn((d_model, d_ff), generator=gen, dtype=dtype) * 0.05]
    cw = [torch.randn((d_model, 1, 5), generator=gen, dtype=dtype) * 0.25]
    pw = [make_strongly_asymmetric_proj(d_model, gen, dtype)]

    S = s_prefill + s_decode
    z_seq = torch.randn((S, d_ff), generator=gen, dtype=dtype) * 0.3
    t_seq = torch.randn((S, d_model), generator=gen, dtype=dtype) * 0.3

    dp = DualPageStateManager(cfg, w0, cw, pw, dtype=dtype)
    dp.register_request(0)
    dp_pre = dp.prefill_chunks(0, [z_seq[:s_prefill]], [t_seq[:s_prefill]])[0]
    dp_dec = torch.cat(
        [dp.decode_step([0], [z_seq[i : i + 1]], [t_seq[i : i + 1]])[0] for i in range(s_prefill, S)],
        dim=0,
    )
    dp_all = torch.cat([dp_pre, dp_dec], dim=0)
    oracle_all, _, _ = oracle_ttt_sequence(
        z_seq, t_seq, w0[0], cw[0], pw[0], chunk_size=chunk_size, ttt_lr=cfg.ttt_lr, track=track, clip_norm=cfg.clip_norm
    )
    return dp_all, oracle_all


def test_mutation_1_transposed_proj_w_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fault 1: Accidentally transpose proj_w (W_proj.T) in DualPageStateManager._project_target."""
    # Baseline passes cleanly
    dp_ok, oracle_ok = _run_dualpage_vs_oracle()
    torch.testing.assert_close(dp_ok, oracle_ok, atol=1e-4, rtol=1e-4)

    def broken_project(self, layer_idx: int, y: torch.Tensor) -> torch.Tensor:
        pw = self.proj_w[layer_idx]
        if pw is None:
            return y
        return y.float() @ pw.float().T  # BUG: wrong transpose!

    monkeypatch.setattr(DualPageStateManager, "_project_target", broken_project)
    dp_bad, oracle_bad = _run_dualpage_vs_oracle()
    with pytest.raises(AssertionError):
        torch.testing.assert_close(dp_bad, oracle_bad, atol=1e-4, rtol=1e-4)


def test_mutation_2_ghost_paging_zero_dual_delta_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fault 2 (INC-002): flash_dual_ttt silently returns zeros (bypassing Dual pages)."""
    def ghost_flash_dual_ttt(z, z_pages, y_pages, *args, out_dtype=None, **kwargs):
        d_model = y_pages.shape[-1]
        return torch.zeros((z.shape[0], d_model), device=z.device, dtype=out_dtype or z.dtype)

    monkeypatch.setattr(mgr_mod, "flash_dual_ttt", ghost_flash_dual_ttt)
    dp_bad, oracle_bad = _run_dualpage_vs_oracle()
    with pytest.raises(AssertionError):
        torch.testing.assert_close(dp_bad, oracle_bad, atol=1e-4, rtol=1e-4)


def test_mutation_3_wrong_chunk_visibility_off_by_one_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fault 3: Commit one token too early (pos == chunk_size - 2 instead of chunk_size - 1)."""
    def early_advance(num_committed_pages, chunk_pos, slot_ids, chunk_size):
        slots_l = slot_ids.to(torch.long)
        pos = chunk_pos.index_select(0, slots_l)
        is_boundary = pos == (chunk_size - 2)  # BUG: off-by-one visibility!
        inc = is_boundary.to(num_committed_pages.dtype)
        num_committed_pages[slots_l] = num_committed_pages.index_select(0, slots_l) + inc
        chunk_pos[slots_l] = torch.where(is_boundary, torch.zeros_like(pos), pos + 1)
        return is_boundary

    monkeypatch.setattr(mgr_mod, "advance_chunk_pointers", early_advance)
    dp_bad, oracle_bad = _run_dualpage_vs_oracle()
    with pytest.raises(AssertionError):
        torch.testing.assert_close(dp_bad, oracle_bad, atol=1e-4, rtol=1e-4)


def test_mutation_4_cross_chunk_conv1d_bleed_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fault 4: Remove pos >= 3 / pos >= 4 boundary masks in streaming Conv1D (leaks prior chunk!)."""
    orig_fn = fdt_mod.streaming_conv1d_stage_update

    def leaky_streaming_conv(
        z_cur, t_cur, conv_w, t_hist, z_pages, y_pages, page_table,
        num_committed_pages, chunk_pos, slot_ids=None, *, write_y=True, advance_state=False, force_pytorch=False
    ):
        B = z_cur.shape[0]
        _, chunk_size, _ = y_pages.shape
        if slot_ids is None:
            slot_ids = torch.arange(B, device=z_cur.device, dtype=torch.int32)
        slots_l = slot_ids.to(torch.long)
        n_pages = num_committed_pages.index_select(0, slots_l).to(torch.long)
        pos = chunk_pos.index_select(0, slots_l).to(torch.long)
        staging_pages = page_table[slots_l, n_pages].to(torch.long)
        z_pages[staging_pages, pos] = z_cur.to(z_pages.dtype)
        if write_y:
            w = conv_w[:, 0, :].float()
            w0, w1, w2, w3, w4 = w[:, 0], w[:, 1], w[:, 2], w[:, 3], w[:, 4]
            hist_b = t_hist.index_select(0, slots_l).float()
            h0, h1, h2, h3 = hist_b[:, 0], hist_b[:, 1], hist_b[:, 2], hist_b[:, 3]
            tc = t_cur.float()
            # BUG: omit m4 and m3 zero-padding masks -> leaks h0/h1 from previous chunk!
            write_m2 = pos >= 2
            safe_m2 = torch.clamp(pos - 2, min=0)
            y_m2 = (h0 * w0 + h1 * w1 + h2 * w2 + h3 * w3 + tc * w4).to(y_pages.dtype)
            y_pages[staging_pages, safe_m2] = torch.where(write_m2[:, None], y_m2, y_pages[staging_pages, safe_m2])
            is_boundary = pos == (chunk_size - 1)
            y_cm2 = (h1 * w0 + h2 * w1 + h3 * w2 + tc * w3).to(y_pages.dtype)
            c_m2 = torch.full_like(pos, chunk_size - 2)
            y_pages[staging_pages, c_m2] = torch.where(is_boundary[:, None], y_cm2, y_pages[staging_pages, c_m2])
            y_cm1 = (h2 * w0 + h3 * w1 + tc * w2).to(y_pages.dtype)
            c_m1 = torch.full_like(pos, chunk_size - 1)
            y_pages[staging_pages, c_m1] = torch.where(is_boundary[:, None], y_cm1, y_pages[staging_pages, c_m1])
            t_hist[slots_l] = torch.stack([h1, h2, h3, tc], dim=1).to(t_hist.dtype)
        if advance_state:
            fdt_mod.advance_chunk_pointers(num_committed_pages, chunk_pos, slot_ids, chunk_size)

    assert orig_fn is not None
    monkeypatch.setattr(mgr_mod, "streaming_conv1d_stage_update", leaky_streaming_conv)
    # Cross 2 decode chunk boundaries so chunk 2 leaks chunk 1's t_hist!
    dp_bad, oracle_bad = _run_dualpage_vs_oracle(s_prefill=8, s_decode=20)
    with pytest.raises(AssertionError):
        torch.testing.assert_close(dp_bad, oracle_bad, atol=1e-4, rtol=1e-4)


def test_mutation_5_unclipped_track_t2_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fault 5: Track T2 silently skips Frobenius 1e-5 clipping and returns raw ttt_lr."""
    dp_ok, oracle_ok = _run_dualpage_vs_oracle(track="T2")
    torch.testing.assert_close(dp_ok, oracle_ok, atol=1e-4, rtol=1e-4)

    def unclipped_eta(v_chunk, z_chunk, ttt_lr, track="T1", clip_norm=1e-5, delta_raw_fp32=None):
        return float(ttt_lr)  # BUG: ignores Track T2 clipping!

    monkeypatch.setattr(mgr_mod, "compute_chunk_eta_eff", unclipped_eta)
    dp_bad, oracle_bad = _run_dualpage_vs_oracle(track="T2")
    with pytest.raises(AssertionError):
        torch.testing.assert_close(dp_bad, oracle_bad, atol=1e-4, rtol=1e-4)
