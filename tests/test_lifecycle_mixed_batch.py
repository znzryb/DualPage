"""Lifecycle, heterogeneous mixed batches, phase skew, mid-chunk promotion, fork, rollback, and Radix Anchor tests."""

from __future__ import annotations

import pytest
import torch

from dualpage import DualPageConfig, DualPageStateManager, OfficialSequentialTTTReference


def _make_setup(
    *,
    chunk_size: int = 8,
    d_model: int = 32,
    d_ff: int = 64,
    num_ttt_layers: int = 2,
    track: str = "T1",
    promotion_policy: str = "always_dual",
    anchor_pool_size: int = 8,
    page_pool_size: int = 128,
    seed: int = 42,
):
    gen = torch.Generator().manual_seed(seed)
    dtype = torch.float32
    cfg = DualPageConfig.tiny_test(
        d_model=d_model,
        d_ff=d_ff,
        num_hidden_layers=4,
        ttt_layers=tuple(range(0, 2 * num_ttt_layers, 2)),
        chunk_size=chunk_size,
        ttt_lr=1.5,
        track=track,
        clip_norm=1e-5,
        promotion_policy=promotion_policy,
        anchor_pool_size=anchor_pool_size,
        page_pool_size=page_pool_size,
        max_batch_size=16,
        max_pages_per_request=24,
        dtype="float32",
    )
    w0 = [torch.randn((d_model, d_ff), generator=gen, dtype=dtype) * 0.05 for _ in range(num_ttt_layers)]
    cw = [torch.randn((d_model, 1, 5), generator=gen, dtype=dtype) * 0.2 for _ in range(num_ttt_layers)]
    pw = []
    for _ in range(num_ttt_layers):
        raw = torch.randn((d_model, d_model), generator=gen, dtype=dtype)
        # Asymmetric proj_w
        p = (torch.triu(raw, 1) * 2.0 - torch.tril(raw, -1) * 0.5 + torch.eye(d_model)) / (d_model ** 0.5)
        pw.append(p)
    dp = DualPageStateManager(cfg, w0, cw, pw, dtype=dtype)
    refs = [OfficialSequentialTTTReference(w0[l], cw[l], pw[l], cfg, mode="fp32_oracle") for l in range(num_ttt_layers)]
    return cfg, dp, refs, gen


# ---------------------------------------------------------------------------
# 1. Heterogeneous mixed batch + phase-skewed chunk commits
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("track", ["T1", "T2"])
def test_heterogeneous_mixed_batch_anchors_pages_and_phase_skew(track: str) -> None:
    """Single decode_step with 4 heterogeneous requests:
    - req 0: 0 pages, Anchor 0 (W_0), chunk_pos = 0
    - req 1: 2 Dual pages, Anchor 0, chunk_pos = 2
    - req 2: Promoted Primal Anchor 1 + 1 Dual page, chunk_pos = 4
    - req 3: 1 Dual page, Anchor 0, chunk_pos = C - 1 (commits on step 0 while others don't!)
    """
    C = 8
    cfg, dp, refs, gen = _make_setup(chunk_size=C, track=track, seed=11 if track == "T1" else 12)
    L = cfg.num_ttt_layers

    for rid in range(4):
        dp.register_request(rid)
        for l in range(L):
            refs[l].register_request(rid)

    def _prefill_both(rid: int, length: int, force_anchor: bool = False):
        if length == 0:
            return
        z = [torch.randn((length, cfg.d_ff), generator=gen) * 0.25 for _ in range(L)]
        t = [torch.randn((length, cfg.d_model), generator=gen) * 0.25 for _ in range(L)]
        dp_o = dp.prefill_chunks(rid, z, t, force_materialize_anchor=force_anchor)
        for l in range(L):
            ref_o = refs[l].forward_sequence(z[l], t[l], req_id=rid)
            torch.testing.assert_close(dp_o[l], ref_o, atol=1e-4, rtol=1e-4)

    # req 0: 0 pages, pos 0
    # req 1: 2 Dual pages, pos 2
    _prefill_both(1, 2 * C + 2, force_anchor=False)
    # req 2: 2 chunks materialized into Anchor 1, then 1 Dual chunk + pos 4
    _prefill_both(2, 2 * C, force_anchor=True)
    _prefill_both(2, C + 4, force_anchor=False)
    # req 3: 1 Dual page, pos C - 1 (will commit on very first decode step!)
    _prefill_both(3, C + (C - 1), force_anchor=False)

    assert dp.get_anchor_id(0) == 0 and dp.get_num_committed_pages(0) == 0 and dp.get_chunk_pos(0) == 0
    assert dp.get_anchor_id(1) == 0 and dp.get_num_committed_pages(1) == 2 and dp.get_chunk_pos(1) == 2
    assert dp.get_anchor_id(2) > 0 and dp.get_num_committed_pages(2) == 1 and dp.get_chunk_pos(2) == 4
    assert dp.get_anchor_id(3) == 0 and dp.get_num_committed_pages(3) == 1 and dp.get_chunk_pos(3) == C - 1

    # Run 2 * C + 3 mixed-batch decode steps so EVERY request crosses 2+ staggered chunk boundaries!
    req_ids = [0, 1, 2, 3]
    for step in range(2 * C + 3):
        z_b = [torch.randn((4, cfg.d_ff), generator=gen) * 0.25 for _ in range(L)]
        t_b = [torch.randn((4, cfg.d_model), generator=gen) * 0.25 for _ in range(L)]
        dp_outs = dp.decode_step(req_ids, z_b, t_b)
        for l in range(L):
            ref_out = refs[l].decode_batch(z_b[l], t_b[l], req_ids)
            torch.testing.assert_close(
                dp_outs[l],
                ref_out,
                atol=1e-4,
                rtol=1e-4,
                msg=f"Mismatch at step={step}, layer={l}, track={track}",
            )
        if step == 0:
            # Verify ONLY req 3 committed on step 0!
            assert dp.get_num_committed_pages(3) == 2 and dp.get_chunk_pos(3) == 0
            assert dp.get_num_committed_pages(0) == 0 and dp.get_chunk_pos(0) == 1
            assert dp.get_num_committed_pages(1) == 2 and dp.get_chunk_pos(1) == 3
            assert dp.get_num_committed_pages(2) == 1 and dp.get_chunk_pos(2) == 5


# ---------------------------------------------------------------------------
# 2. Mid-chunk Dual -> Primal promotion across EVERY intra-chunk offset
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mid_pos", [0, 1, 2, 3, 6, 7])
@pytest.mark.parametrize("track", ["T1", "T2"])
def test_mid_chunk_promotion_preserves_staging_and_conv_history(mid_pos: int, track: str) -> None:
    """Promoting at chunk_pos in {0, 1, 2, 3, C-2, C-1} must seamlessly complete the partial chunk."""
    C = 8
    cfg, dp, refs, gen = _make_setup(chunk_size=C, track=track, seed=200 + mid_pos)
    L = cfg.num_ttt_layers

    dp.register_request(0)
    for l in range(L):
        refs[l].register_request(0)

    s_pre = 2 * C + mid_pos
    z_pre = [torch.randn((s_pre, cfg.d_ff), generator=gen) * 0.25 for _ in range(L)]
    t_pre = [torch.randn((s_pre, cfg.d_model), generator=gen) * 0.25 for _ in range(L)]
    dp.prefill_chunks(0, z_pre, t_pre)
    for l in range(L):
        refs[l].forward_sequence(z_pre[l], t_pre[l], req_id=0)

    assert dp.get_num_committed_pages(0) == 2
    assert dp.get_chunk_pos(0) == mid_pos
    used_before = dp.page_pool.num_used_pages

    new_aid = dp.promote_to_primal(0)
    assert new_aid > 0
    assert dp.get_anchor_id(0) == new_aid
    assert dp.get_num_committed_pages(0) == 0
    assert dp.get_chunk_pos(0) == mid_pos
    # The 2 committed Dual pages must have been returned to the pool!
    assert dp.page_pool.num_used_pages == used_before - 2

    # Continue decoding across 2 more chunk boundaries and compare step-by-step
    for step in range(2 * C + 2):
        z_s = [torch.randn((1, cfg.d_ff), generator=gen) * 0.25 for _ in range(L)]
        t_s = [torch.randn((1, cfg.d_model), generator=gen) * 0.25 for _ in range(L)]
        dp_o = dp.decode_step([0], z_s, t_s)
        for l in range(L):
            ref_o = refs[l].decode_step(z_s[l], t_s[l], req_id=0)
            torch.testing.assert_close(dp_o[l], ref_o, atol=1e-4, rtol=1e-4)

    for l in range(L):
        torch.testing.assert_close(dp.get_effective_weight_fp32(0, l), refs[l].get_weight(0), atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# 3. Fork + independent divergence (zero cross-contamination)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fork_pos", [0, 1, 2, 3, 7])
def test_fork_independent_divergence_zero_cross_contamination(fork_pos: int) -> None:
    """Fork src -> dst at boundary or mid-chunk, then diverge completely across chunk boundaries."""
    C = 8
    cfg, dp, refs, gen = _make_setup(chunk_size=C, track="T2", seed=300 + fork_pos)
    L = cfg.num_ttt_layers

    dp.register_request(0)
    for l in range(L):
        refs[l].register_request(0)

    s_pre = 2 * C + fork_pos
    z_pre = [torch.randn((s_pre, cfg.d_ff), generator=gen) * 0.25 for _ in range(L)]
    t_pre = [torch.randn((s_pre, cfg.d_model), generator=gen) * 0.25 for _ in range(L)]
    dp.prefill_chunks(0, z_pre, t_pre)
    for l in range(L):
        refs[l].forward_sequence(z_pre[l], t_pre[l], req_id=0)

    # Record shared page IDs before fork to verify zero-copy refcount sharing
    src_committed_pids = [int(dp.page_pool.page_table[dp.get_slot_id(0), p].item()) for p in range(2)]
    dp.fork_request(0, 1)
    for l in range(L):
        refs[l].fork_request(0, 1)

    dst_committed_pids = [int(dp.page_pool.page_table[dp.get_slot_id(1), p].item()) for p in range(2)]
    assert src_committed_pids == dst_committed_pids
    for pid in src_committed_pids:
        assert dp.page_pool._refcount[pid] == 2
    # Staging pages MUST be distinct!
    src_stage = int(dp.page_pool.page_table[dp.get_slot_id(0), 2].item())
    dst_stage = int(dp.page_pool.page_table[dp.get_slot_id(1), 2].item())
    assert src_stage != dst_stage

    # Feed radically different tokens to src (scale +1.0) and dst (scale -3.0) across 2 boundaries!
    for step in range(2 * C + 2):
        z0 = [torch.randn((1, cfg.d_ff), generator=gen) * 0.3 for _ in range(L)]
        t0 = [torch.randn((1, cfg.d_model), generator=gen) * 0.3 for _ in range(L)]
        z1 = [torch.randn((1, cfg.d_ff), generator=gen) * -1.2 for _ in range(L)]
        t1 = [torch.randn((1, cfg.d_model), generator=gen) * -1.2 for _ in range(L)]

        z_b = [torch.cat([z0[l], z1[l]], dim=0) for l in range(L)]
        t_b = [torch.cat([t0[l], t1[l]], dim=0) for l in range(L)]
        outs = dp.decode_step([0, 1], z_b, t_b)

        for l in range(L):
            ref_b = refs[l].decode_batch(z_b[l], t_b[l], [0, 1])
            torch.testing.assert_close(outs[l], ref_b, atol=1e-4, rtol=1e-4)

    # Confirm the two branches actually diverged
    w0_eff = dp.get_effective_weight_fp32(0, 0)
    w1_eff = dp.get_effective_weight_fp32(1, 0)
    assert float((w0_eff - w1_eff).abs().max().item()) > 1e-7

    # Free src and verify dst still works with exact refcounts
    dp.free_request(0)
    for pid in src_committed_pids:
        assert dp.page_pool._refcount[pid] == 1
    z_after = [torch.randn((1, cfg.d_ff), generator=gen) * 0.3 for _ in range(L)]
    t_after = [torch.randn((1, cfg.d_model), generator=gen) * 0.3 for _ in range(L)]
    o_after = dp.decode_step([1], z_after, t_after)
    for l in range(L):
        r_after = refs[l].decode_step(z_after[l], t_after[l], req_id=1)
        torch.testing.assert_close(o_after[l], r_after, atol=1e-4, rtol=1e-4)

    dp.free_request(1)
    assert dp.page_pool.num_used_pages == 0


# ---------------------------------------------------------------------------
# 4. Settlement O(1) rollback (from mid-chunk and from boundary)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tail_tokens", [0, 3, 7])
@pytest.mark.parametrize("rollback_to", [0, 1])
def test_rollback_exact_rewind_and_continuation(tail_tokens: int, rollback_to: int) -> None:
    """Rolling back to page `rollback_to` and continuing must match never seeing rolled-back tokens."""
    C = 8
    cfg, dp, refs, gen = _make_setup(chunk_size=C, track="T2", seed=400 + tail_tokens * 5 + rollback_to)
    L = cfg.num_ttt_layers

    dp.register_request(0)
    for l in range(L):
        refs[l].register_request(0)

    # Prefix chunks kept after rollback
    s_keep = rollback_to * C
    # Speculative chunks + partial tail that will be ROLLED BACK
    s_spec = 2 * C + tail_tokens
    # New replacement tokens fed after rollback
    s_new = 2 * C + 3

    z_keep = [torch.randn((s_keep, cfg.d_ff), generator=gen) * 0.25 for _ in range(L)]
    t_keep = [torch.randn((s_keep, cfg.d_model), generator=gen) * 0.25 for _ in range(L)]
    z_spec = [torch.randn((s_spec, cfg.d_ff), generator=gen) * 0.5 for _ in range(L)]
    t_spec = [torch.randn((s_spec, cfg.d_model), generator=gen) * 0.5 for _ in range(L)]
    z_new = [torch.randn((s_new, cfg.d_ff), generator=gen) * 0.25 for _ in range(L)]
    t_new = [torch.randn((s_new, cfg.d_model), generator=gen) * 0.25 for _ in range(L)]

    # DualPage sees keep + spec
    z_pre = [torch.cat([z_keep[l], z_spec[l]], dim=0) for l in range(L)]
    t_pre = [torch.cat([t_keep[l], t_spec[l]], dim=0) for _ in range(L)]
    dp.prefill_chunks(0, z_pre, t_pre)
    assert dp.get_num_committed_pages(0) == rollback_to + 2
    assert dp.get_chunk_pos(0) == tail_tokens

    # Oracle ONLY ever sees keep!
    if s_keep > 0:
        for l in range(L):
            refs[l].forward_sequence(z_keep[l], t_keep[l], req_id=0)

    # Roll back DualPage to `rollback_to`
    pages_before = dp.page_pool.num_used_pages
    dp.rollback_request(0, to_page_count=rollback_to)
    assert dp.get_num_committed_pages(0) == rollback_to
    assert dp.get_chunk_pos(0) == 0
    assert dp.page_pool.num_used_pages == pages_before - 2

    # Feed new tokens step-by-step to both and verify EXACT match
    for step in range(s_new):
        o_dp = dp.decode_step([0], [z_new[l][step : step + 1] for l in range(L)], [t_new[l][step : step + 1] for l in range(L)])
        for l in range(L):
            o_ref = refs[l].decode_step(z_new[l][step : step + 1], t_new[l][step : step + 1], req_id=0)
            torch.testing.assert_close(o_dp[l], o_ref, atol=1e-4, rtol=1e-4)

    dp.free_request(0)
    assert dp.page_pool.num_used_pages == 0


# ---------------------------------------------------------------------------
# 5. Radix Anchor sharing, refcount lifecycle & LRU eviction safety
# ---------------------------------------------------------------------------


def test_radix_anchor_sharing_refcount_and_lru_eviction() -> None:
    """Verify prefix sharing, zero use-after-free, pinned anchor 0, and LRU eviction."""
    C = 8
    cfg, dp, _, gen = _make_setup(chunk_size=C, anchor_pool_size=3, seed=500)
    L = cfg.num_ttt_layers

    # Materialize prefix A into anchor 1
    dp.register_request(0, prefix_key=("sys", "docA"))
    z_a = [torch.randn((2 * C, cfg.d_ff), generator=gen) * 0.2 for _ in range(L)]
    t_a = [torch.randn((2 * C, cfg.d_model), generator=gen) * 0.2 for _ in range(L)]
    dp.prefill_chunks(0, z_a, t_a, prefix_key=("sys", "docA"), force_materialize_anchor=True)
    aid_a = dp.get_anchor_id(0)
    assert aid_a == 1
    assert dp.anchor_pool.get(aid_a).refcount == 1

    # Register req 1 with longer key ("sys", "docA", "q1") -> must hit deepest radix anchor aid_a!
    dp.register_request(1, prefix_key=("sys", "docA", "q1"))
    assert dp.get_anchor_id(1) == aid_a
    assert dp.anchor_pool.get(aid_a).refcount == 2

    # Register req 2 with prefix B -> materialize anchor 2 (pool now has 3 anchors: 0, 1, 2 = FULL)
    dp.register_request(2, prefix_key=("sys", "docB"))
    dp.prefill_chunks(2, z_a, t_a, prefix_key=("sys", "docB"), force_materialize_anchor=True)
    aid_b = dp.get_anchor_id(2)
    assert aid_b == 2
    assert dp.anchor_pool.stats()["num_anchors"] == 3

    # All 3 anchors are actively referenced -> registering anchor 3 MUST raise RuntimeError (no UAF!)
    dp.register_request(3)
    with pytest.raises(RuntimeError, match="RadixAnchorPool full"):
        dp.prefill_chunks(3, z_a, t_a, prefix_key=("sys", "docC"), force_materialize_anchor=True)

    # Free req 2 so aid_b drops to refcount 0; anchor 0 (pinned) and aid_a (ref=2) stay protected
    dp.free_request(2)
    assert dp.anchor_pool.get(aid_b).refcount == 0
    dp.prefill_chunks(3, z_a, t_a, prefix_key=("sys", "docC"), force_materialize_anchor=True)
    aid_c = dp.get_anchor_id(3)
    assert aid_c == 3
    assert aid_b not in dp.anchor_pool._anchors
    assert 0 in dp.anchor_pool._anchors
    assert aid_a in dp.anchor_pool._anchors

    # Free remaining requests -> all refcounts drop to 0 (except pinned anchor 0) and all pages freed
    for rid in (0, 1, 3):
        dp.free_request(rid)
    assert dp.page_pool.num_used_pages == 0
    assert dp.anchor_pool.get(0).refcount == 1
    assert dp.anchor_pool.get(aid_a).refcount == 0
    assert dp.anchor_pool.get(aid_c).refcount == 0
    assert dp.anchor_pool.evict_unreferenced() == 2
    assert dp.anchor_pool.stats()["num_anchors"] == 1
