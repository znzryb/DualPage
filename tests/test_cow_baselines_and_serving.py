"""Independent adversarial tests for Round 2 Upgrade C: SharedPrefixKVCache, CoW baselines,
multi-anchor slab, promotion controllers, and ContinuousBatchingDriver.

All reference values come from first principles (concatenated FP32 SDPA, OfficialSequentialTTTReference).
"""

from __future__ import annotations

import ast
import pathlib

import pytest
import torch
import torch.nn.functional as F

from dualpage import (
    ContinuousBatchingDriver,
    CoWPLLMFP32Baseline,
    CoWRWTTTBaseline,
    DualPageConfig,
    DualPageStateManager,
    LlamaTTTNTPDualPageEngine,
    OfficialSequentialTTTReference,
    Qwen3DualPageEngine,
    RequestSpec,
    flash_decode_prefix_suffix_gqa,
)


def _concat_fp32_sdpa_oracle(
    q: torch.Tensor,
    k_prefix: torch.Tensor,
    v_prefix: torch.Tensor,
    k_suffix: torch.Tensor | None,
    v_suffix: torch.Tensor | None,
    *,
    suffix_valid_lens: torch.Tensor | None = None,
    suffix_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """First-principles concatenated FP32 SDPA reference (no online-LSE)."""
    keep_4d = q.ndim == 4
    q_3d = q.squeeze(2) if keep_4d else q
    B, H_q, D = q_3d.shape
    kp = k_prefix.squeeze(0) if k_prefix.ndim == 4 else k_prefix
    vp = v_prefix.squeeze(0) if v_prefix.ndim == 4 else v_prefix
    H_kv, L_p, _ = kp.shape
    rep = H_q // H_kv

    kp_b = kp.unsqueeze(0).expand(B, H_kv, L_p, D).repeat_interleave(rep, dim=1).float()
    vp_b = vp.unsqueeze(0).expand(B, H_kv, L_p, D).repeat_interleave(rep, dim=1).float()
    if k_suffix is not None and v_suffix is not None and k_suffix.shape[2] > 0:
        L_s = k_suffix.shape[2]
        ks_b = k_suffix.repeat_interleave(rep, dim=1).float()
        vs_b = v_suffix.repeat_interleave(rep, dim=1).float()
        k_cat = torch.cat([kp_b, ks_b], dim=2)
        v_cat = torch.cat([vp_b, vs_b], dim=2)
        if suffix_mask is not None:
            s_ok = suffix_mask.bool()
        elif suffix_valid_lens is not None:
            pos = torch.arange(L_s, dtype=suffix_valid_lens.dtype)
            s_ok = pos[None, :] < suffix_valid_lens[:, None]
        else:
            s_ok = torch.ones((B, L_s), dtype=torch.bool)
        p_ok = torch.ones((B, L_p), dtype=torch.bool)
        full_mask = torch.cat([p_ok, s_ok], dim=1)[:, None, None, :]
    else:
        k_cat, v_cat = kp_b, vp_b
        full_mask = None

    if L_p == 0 and (full_mask is None or not bool(full_mask.any().item())):
        out = torch.zeros((B, H_q, D), dtype=torch.float32)
    else:
        # Handle per-row all-masked safely
        out = torch.zeros((B, H_q, D), dtype=torch.float32)
        for b in range(B):
            if full_mask is not None and not bool(full_mask[b].any().item()):
                continue
            m_b = full_mask[b : b + 1] if full_mask is not None else None
            o_b = F.scaled_dot_product_attention(
                q_3d[b : b + 1].unsqueeze(2).float(),
                k_cat[b : b + 1],
                v_cat[b : b + 1],
                attn_mask=m_b,
            )
            out[b] = o_b[0, :, 0, :]
    return out.unsqueeze(2) if keep_4d else out


# ---------------------------------------------------------------------------
# 1. SharedPrefixKVCache & flash_decode_prefix_suffix_gqa
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "B,H_q,H_kv,L_p,L_s,D,dtype",
    [
        (4, 8, 2, 37, 13, 32, torch.float32),   # GQA 4:1 non-aligned lengths
        (3, 4, 4, 16, 8, 24, torch.float32),    # MHA non-power-of-2 D
        (4, 8, 2, 0, 7, 16, torch.float32),     # Empty prefix edge case
        (4, 8, 2, 29, 0, 32, torch.float32),    # Empty suffix edge case
        (4, 8, 2, 41, 15, 32, torch.bfloat16),  # BF16 tolerance check
    ],
)
def test_flash_decode_prefix_suffix_gqa_matches_concat_sdpa(
    B: int, H_q: int, H_kv: int, L_p: int, L_s: int, D: int, dtype: torch.dtype
) -> None:
    gen = torch.Generator().manual_seed(3100 + B + L_p + L_s + D)
    q = torch.randn((B, H_q, 1, D), generator=gen, dtype=dtype)
    kp = torch.randn((1, H_kv, L_p, D), generator=gen, dtype=dtype)
    vp = torch.randn((1, H_kv, L_p, D), generator=gen, dtype=dtype)
    ks = torch.randn((B, H_kv, L_s, D), generator=gen, dtype=dtype) if L_s > 0 else None
    vs = torch.randn((B, H_kv, L_s, D), generator=gen, dtype=dtype) if L_s > 0 else None

    if L_s > 0:
        # Mix 0-len, 1-len, partial, and full-len in one batch!
        lens = torch.tensor([0, 1, max(1, L_s // 2), L_s][:B], dtype=torch.int32)
        got_lens = flash_decode_prefix_suffix_gqa(
            q, kp, vp, ks, vs, suffix_valid_lens=lens, force_pytorch=True
        )
        exp_lens = _concat_fp32_sdpa_oracle(q, kp, vp, ks, vs, suffix_valid_lens=lens).to(dtype)
        tol = 1e-4 if dtype == torch.float32 else 2e-2
        torch.testing.assert_close(got_lens, exp_lens, atol=tol, rtol=tol)

        # Explicit non-contiguous suffix_mask (holes in middle + all-False row 0!)
        mask = torch.rand((B, L_s), generator=gen) > 0.4
        mask[0].zero_()
        mask[-1].fill_(True)
        got_mask = flash_decode_prefix_suffix_gqa(
            q, kp, vp, ks, vs, suffix_mask=mask, force_pytorch=True
        )
        exp_mask = _concat_fp32_sdpa_oracle(q, kp, vp, ks, vs, suffix_mask=mask).to(dtype)
        torch.testing.assert_close(got_mask, exp_mask, atol=tol, rtol=tol)
    else:
        got = flash_decode_prefix_suffix_gqa(q, kp, vp, None, None, force_pytorch=True)
        exp = _concat_fp32_sdpa_oracle(q, kp, vp, None, None).to(dtype)
        tol = 1e-4 if dtype == torch.float32 else 2e-2
        torch.testing.assert_close(got, exp, atol=tol, rtol=tol)


def test_qwen3_and_llama_shared_prefix_kv_cache_parity_vs_static() -> None:
    prefix_ids = torch.randint(1, 200, (16,), generator=torch.Generator().manual_seed(1))
    suffix_a = torch.randint(1, 200, (6,), generator=torch.Generator().manual_seed(2))
    suffix_b = torch.randint(1, 200, (9,), generator=torch.Generator().manual_seed(3))
    dec_toks_a = [5, 17, 29, 41, 53]
    dec_toks_b = [9, 23, 37, 51, 65]
    p_key = ("sys", 1)

    # --- Qwen3 ---
    q_cfg = DualPageConfig.tiny_test(
        d_model=64, d_ff=128, num_hidden_layers=2, ttt_layers=(0, 1), chunk_size=8,
        promotion_policy="auto", dtype="float32", page_pool_size=64, max_pages_per_request=32,
    )
    eng_static = Qwen3DualPageEngine.from_synthetic(q_cfg, vocab_size=256, backend="dualpage", max_kv_len=128, dtype=torch.float32, seed=17)
    eng_shared = Qwen3DualPageEngine.from_synthetic(q_cfg, vocab_size=256, backend="dualpage", max_kv_len=128, dtype=torch.float32, seed=17)
    eng_shared.register_shared_prefix_cache(max_suffix_len=64)
    eng_shared.attach_shared_prefix(p_key, prefix_ids, owner_req_id=-1, force_materialize_anchor=True)

    eng_static.register_request(1)
    eng_static.register_request(2)
    la_s = eng_static.prefill(torch.cat([prefix_ids, suffix_a]), req_id=1)
    lb_s = eng_static.prefill(torch.cat([prefix_ids, suffix_b]), req_id=2)

    eng_shared.register_request(1, prefix_key=p_key)
    eng_shared.register_request(2, prefix_key=p_key)
    la_p = eng_shared.prefill(suffix_a, req_id=1)
    lb_p = eng_shared.prefill(suffix_b, req_id=2)

    torch.testing.assert_close(la_p, la_s, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(lb_p, lb_s, atol=1e-4, rtol=1e-4)
    for t_a, t_b in zip(dec_toks_a, dec_toks_b):
        toks = torch.tensor([t_a, t_b], dtype=torch.long)
        os_step = eng_static.decode_step(toks, [1, 2])
        op_step = eng_shared.decode_step(toks, [1, 2])
        torch.testing.assert_close(op_step, os_step, atol=1e-4, rtol=1e-4)
    eng_static.close()
    eng_shared.close()

    # --- Llama TTT-NTP ---
    l_cfg = DualPageConfig.tiny_test(
        d_model=64, d_ff=128, num_hidden_layers=2, ttt_layers=(0, 1), chunk_size=8,
        ttt_lr=0.3, ttt_conv=False, ttt_predict_mode="next", ttt_inner_opt="specnorm", ttt_norm_preserve=True,
        promotion_policy="auto", dtype="float32", page_pool_size=64, max_pages_per_request=32,
    )
    ll_static = LlamaTTTNTPDualPageEngine.from_synthetic(l_cfg, vocab_size=256, backend="dualpage", max_kv_len=128, dtype=torch.float32, seed=29)
    ll_shared = LlamaTTTNTPDualPageEngine.from_synthetic(l_cfg, vocab_size=256, backend="dualpage", max_kv_len=128, dtype=torch.float32, seed=29)
    ll_shared.register_shared_prefix_cache(max_suffix_len=64)
    ll_shared.attach_shared_prefix(p_key, prefix_ids, owner_req_id=-1, force_materialize_anchor=True)

    ll_static.register_request(1)
    ll_static.register_request(2)
    la_s = ll_static.prefill(torch.cat([prefix_ids, suffix_a]), req_id=1)
    lb_s = ll_static.prefill(torch.cat([prefix_ids, suffix_b]), req_id=2)

    ll_shared.register_request(1, prefix_key=p_key)
    ll_shared.register_request(2, prefix_key=p_key)
    la_p = ll_shared.prefill(suffix_a, req_id=1)
    lb_p = ll_shared.prefill(suffix_b, req_id=2)

    torch.testing.assert_close(la_p, la_s, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(lb_p, lb_s, atol=1e-4, rtol=1e-4)
    for t_a, t_b in zip(dec_toks_a, dec_toks_b):
        toks = torch.tensor([t_a, t_b], dtype=torch.long)
        os_step = ll_static.decode_step(toks, [1, 2])
        op_step = ll_shared.decode_step(toks, [1, 2])
        torch.testing.assert_close(op_step, os_step, atol=1e-4, rtol=1e-4)
    ll_static.close()
    ll_shared.close()


# ---------------------------------------------------------------------------
# 2. Fair CoW baselines (CoWPLLMFP32Baseline, CoWRWTTTBaseline)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cls", [CoWPLLMFP32Baseline, CoWRWTTTBaseline])
def test_cow_baselines_zero_copy_lazy_materialize_isolation_and_telemetry(cls) -> None:
    gen = torch.Generator().manual_seed(3300)
    d_model, d_ff, C = 32, 64, 6
    cfg = DualPageConfig.tiny_test(
        d_model=d_model, d_ff=d_ff, num_hidden_layers=2, ttt_layers=(0, 1),
        chunk_size=C, ttt_lr=1.2, track="T1", dtype="float32", max_batch_size=8,
    )
    w0 = [torch.randn((d_model, d_ff), generator=gen) * 0.05 for _ in range(2)]
    cw = [torch.randn((d_model, 1, 5), generator=gen) * 0.25 for _ in range(2)]
    pw = [torch.randn((d_model, d_model), generator=gen) * (1.0 / d_model**0.5) for _ in range(2)]

    bl = cls(cfg, w0, cw, pw, dtype=torch.float32)
    refs = [OfficialSequentialTTTReference(w0[l], cw[l], pw[l], cfg, mode="fp32_oracle") for l in range(2)]

    # Register 3 requests on shared base anchor 0: ZERO duplicate weight copy!
    bl.register_request(0)
    bl.register_request(1)
    bl.register_request(2)
    for l in range(2):
        for rid in (0, 1, 2):
            refs[l].register_request(rid)

    # Decode C-1 steps (no commit yet!): cow_materialized_slots == 0, shared_anchor_reads > 0
    z_shared = [torch.randn((C - 1, d_ff), generator=gen) * 0.4 for _ in range(2)]
    t_shared = [torch.randn((C - 1, d_model), generator=gen) * 0.4 for _ in range(2)]
    for step in range(C - 1):
        out = bl.decode_step(
            [0, 1, 2],
            [z_shared[l][step : step + 1].expand(3, -1).contiguous() for l in range(2)],
            [t_shared[l][step : step + 1].expand(3, -1).contiguous() for l in range(2)],
        )
        for l in range(2):
            r = refs[l].decode_step(z_shared[l][step : step + 1], t_shared[l][step : step + 1], req_id=0)
            for b in range(3):
                torch.testing.assert_close(out[l][b : b + 1], r, atol=1e-4, rtol=1e-4)
            refs[l].decode_step(z_shared[l][step : step + 1], t_shared[l][step : step + 1], req_id=1)
            refs[l].decode_step(z_shared[l][step : step + 1], t_shared[l][step : step + 1], req_id=2)

    tel0 = bl.get_telemetry()
    assert tel0["cow_materialized_slots"] == 0
    assert tel0["cow_copies"] == 0
    assert tel0["shared_anchor_reads"] > 0
    base_mem = bl.memory_bytes()
    assert base_mem > 0  # Honest tail buffer accounting (zero phantom free memory)

    # Fork req 0 -> req 3 mid-chunk (still 0 materialized copies!)
    bl.fork_request(0, 3)
    for l in range(2):
        refs[l].fork_request(0, 3)
    assert bl.cow_materialized_slots == 0
    assert bl.get_telemetry()["forks"] == 1

    # Commit divergent chunk ONLY on req 0 (others stay at pos 0? No, req 0 advances to commit while 1,2,3 stay on shared anchor!)
    bl.snapshot_request(0)
    z0_div = [torch.randn((C + 2, d_ff), generator=gen) * 0.8 + 1.0 for _ in range(2)]
    t0_div = [torch.randn((C + 2, d_model), generator=gen) * 0.8 + 1.0 for _ in range(2)]
    out0 = bl.decode_step([0], [z0_div[l][0:1] for l in range(2)], [t0_div[l][0:1] for l in range(2)])
    for l in range(2):
        r0 = refs[l].decode_step(z0_div[l][0:1], t0_div[l][0:1], req_id=0)
        torch.testing.assert_close(out0[l], r0, atol=1e-4, rtol=1e-4)

    # Lazy CoW materialization MUST trigger on first divergent commit!
    assert bl.cow_materialized_slots == 1
    assert bl.get_telemetry()["cow_copies"] == 1
    mem_after_cow = bl.memory_bytes()
    per_slot_bytes = 2 * d_model * d_ff * 4  # FP32 tensors
    assert mem_after_cow >= base_mem + per_slot_bytes, (
        f"Expected memory_bytes to reflect CoW allocation: {mem_after_cow} vs {base_mem}+{per_slot_bytes}"
    )

    # Verify req 0 diverged cleanly while req 1 & 3 are completely isolated and match refs!
    out01 = bl.decode_step(
        [0, 1, 3],
        [torch.cat([z0_div[l][1:2], torch.zeros((2, d_ff))], dim=0) for l in range(2)],
        [torch.cat([t0_div[l][1:2], torch.zeros((2, d_model))], dim=0) for l in range(2)],
    )
    for l in range(2):
        r0_next = refs[l].decode_step(z0_div[l][1:2], t0_div[l][1:2], req_id=0)
        r1_next = refs[l].decode_step(torch.zeros((1, d_ff)), torch.zeros((1, d_model)), req_id=1)
        r3_next = refs[l].decode_step(torch.zeros((1, d_ff)), torch.zeros((1, d_model)), req_id=3)
        torch.testing.assert_close(out01[l][0:1], r0_next, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(out01[l][1:2], r1_next, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(out01[l][2:3], r3_next, atol=1e-4, rtol=1e-4)

    # Rollback req 0 restores base anchor 0 output
    bl.rollback_request(0)
    assert bl.get_telemetry()["rollbacks"] == 1
    out0_rb = bl.decode_step([0], [z0_div[l][1:2] for l in range(2)], [t0_div[l][1:2] for l in range(2)])
    for l in range(2):
        expected_w0 = z0_div[l][1:2] @ w0[l].T
        torch.testing.assert_close(out0_rb[l], expected_w0, atol=1e-4, rtol=1e-4)

    # set_query_eta_scale test on fresh req 4
    bl.register_request(4)
    bl.set_query_eta_scale(4, [0.0, 2.0])
    z_q = [torch.randn((2 * C, d_ff), generator=gen) * 0.4 for _ in range(2)]
    t_q = [torch.randn((2 * C, d_model), generator=gen) * 0.4 for _ in range(2)]
    p_out = bl.prefill_chunks(4, z_q, t_q)
    # Chunk 0 read uses W_0; chunk 1 read ALSO uses W_0 because eta_scale[0] == 0.0!
    for l in range(2):
        torch.testing.assert_close(p_out[l], z_q[l] @ w0[l].T, atol=1e-4, rtol=1e-4)

    for rid in (0, 1, 2, 3, 4):
        bl.free_request(rid)
    assert bl.cow_materialized_slots == 0


# ---------------------------------------------------------------------------
# 3. Multi-anchor slab (graph-safe zero-sync) & Promotion Controllers
# ---------------------------------------------------------------------------

def test_multi_anchor_slab_mixed_t1_t2_anchors_and_no_host_sync_ast() -> None:
    """Mix anchor 0 (base), T1 BF16 anchor, and T2 FP32 delta anchor in one slab batch."""
    gen = torch.Generator().manual_seed(3500)
    d_model, d_ff, C = 32, 64, 4
    cfg = DualPageConfig.tiny_test(
        d_model=d_model, d_ff=d_ff, num_hidden_layers=2, ttt_layers=(0, 1),
        chunk_size=C, ttt_lr=1.0, track="T1", promotion_policy="always_dual", dtype="float32",
        anchor_pool_size=8, page_pool_size=64, max_pages_per_request=32,
    )
    w0 = [torch.randn((d_model, d_ff), generator=gen) * 0.05 for _ in range(2)]
    cw = [torch.randn((d_model, 1, 5), generator=gen) * 0.25 for _ in range(2)]
    pw = [torch.randn((d_model, d_model), generator=gen) * (1.0 / d_model**0.5) for _ in range(2)]

    mgr = DualPageStateManager(cfg, w0, cw, pw, dtype=torch.float32)
    # Req 0: stays on base anchor 0
    mgr.register_request(0)
    # Req 1: promoted T1 anchor (is_delta_fp32=False)
    t1_w = [w0[l] + torch.randn((d_model, d_ff), generator=gen) * 0.08 for l in range(2)]
    aid_t1 = mgr.anchor_pool.register_anchor(t1_w, is_delta_fp32=False, acquire_ref=False)
    mgr.register_request(1, anchor_id=aid_t1)
    # Req 2: T2 FP32 delta anchor (is_delta_fp32=True)
    t2_delta = [torch.randn((d_model, d_ff), generator=gen) * 1e-4 for l in range(2)]
    aid_t2 = mgr.anchor_pool.register_anchor(t2_delta, is_delta_fp32=True, acquire_ref=False)
    mgr.register_request(2, anchor_id=aid_t2)

    mgr.enable_multi_anchor_slab(allocate_delta_slab=True)
    slots = torch.tensor([mgr.get_slot_id(0), mgr.get_slot_id(1), mgr.get_slot_id(2)], dtype=torch.int32)
    z_q = [torch.randn((3, d_ff), generator=gen) * 0.5 for _ in range(2)]
    t_q = [torch.randn((3, d_model), generator=gen) * 0.5 for _ in range(2)]

    for l in range(2):
        out_slab = mgr.decode_layer_step(
            l, z_q[l], t_q[l], slots, multi_anchor_graph_safe=True, advance_state=False, force_pytorch=True
        )
        out_dyn = mgr.decode_layer_step(
            l, z_q[l], t_q[l], slots, multi_anchor_graph_safe=False, advance_state=False, force_pytorch=True
        )
        torch.testing.assert_close(out_slab, out_dyn, atol=1e-5, rtol=1e-5)

        # Also check first-principles dense matrix outputs per slot
        torch.testing.assert_close(out_slab[0], z_q[l][0] @ w0[l].T, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(out_slab[1], z_q[l][1] @ t1_w[l].T, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(out_slab[2], z_q[l][2] @ (w0[l] + t2_delta[l]).T, atol=1e-5, rtol=1e-5)

    # Static AST check: multi_anchor_graph_safe branch in manager.py contains ZERO .item()/.tolist()/.cpu()
    mgr_src = pathlib.Path(__file__).resolve().parents[1] / "src/dualpage/manager.py"
    tree = ast.parse(mgr_src.read_text(encoding="utf-8"))
    sync_calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "multi_anchor_graph_safe":
            for stmt in node.body:
                for sub in ast.walk(stmt):
                    if isinstance(sub, ast.Attribute) and sub.attr in ("item", "tolist", "cpu"):
                        sync_calls.append((sub.lineno, sub.attr))
    assert not sync_calls, f"Found host-sync calls inside multi_anchor_graph_safe branch: {sync_calls}"


def test_promotion_controllers_fixed_k_and_cost_aware() -> None:
    # --- fixed_k promotes strictly every K chunks ---
    K = 2
    cfg_fk = DualPageConfig.tiny_test(
        d_model=32, d_ff=64, num_hidden_layers=2, ttt_layers=(0,), chunk_size=4,
        promotion_policy="fixed_k", fixed_merge_k=K, dtype="float32",
    )
    gen = torch.Generator().manual_seed(3600)
    w0 = [torch.randn((32, 64), generator=gen) * 0.05]
    cw = [torch.randn((32, 1, 5), generator=gen) * 0.2]
    pw = [torch.randn((32, 32), generator=gen) * 0.1]
    mgr = DualPageStateManager(cfg_fk, w0, cw, pw, dtype=torch.float32)
    mgr.register_request(0)

    promo_steps = []
    for step in range(1, 21):
        before = mgr.get_telemetry()["round1plus"]["promotions"]
        mgr.decode_step(
            [0],
            [torch.randn((1, 64), generator=gen) * 0.2],
            [torch.randn((1, 32), generator=gen) * 0.2],
            auto_promote=True,
        )
        after = mgr.get_telemetry()["round1plus"]["promotions"]
        if after > before:
            promo_steps.append(step)
    assert promo_steps == [8, 16], f"Expected promotions strictly at steps [8, 16] (every K=2 chunks), got {promo_steps}"

    # --- cost_aware guards ---
    cfg_ca = DualPageConfig.qwen3_4b_6layer(
        chunk_size=1024, promotion_policy="cost_aware", vram_pressure_threshold=0.80, primal_bytes_per_elem=4
    )
    t_mem = cfg_ca.t_star_bw(bytes_per_elem=4, for_memory=True)
    # High VRAM pressure below memory crossover -> MUST stay Dual!
    assert cfg_ca.should_promote_to_primal(
        committed_tokens=int(t_mem) - 100,
        batch_sharing_anchor=8,
        remaining_expected_steps=500,
        promo_latency_ms=8.0,
        saved_ms_per_step=1.0,
        vram_util_frac=0.85,
    ) is False
    # High VRAM pressure ABOVE memory crossover + good amortization -> promotes!
    assert cfg_ca.should_promote_to_primal(
        committed_tokens=int(t_mem) + 1024,
        batch_sharing_anchor=8,
        remaining_expected_steps=500,
        promo_latency_ms=8.0,
        saved_ms_per_step=1.0,
        vram_util_frac=0.85,
    ) is True
    # Low VRAM pressure, BUT remaining * saved <= promo_ms -> skips promotion!
    assert cfg_ca.should_promote_to_primal(
        committed_tokens=4096,
        batch_sharing_anchor=8,
        remaining_expected_steps=4,
        promo_latency_ms=8.0,
        saved_ms_per_step=2.0,  # 4 * 2.0 == 8.0 <= 8.0!
        vram_util_frac=0.30,
    ) is False
    # Strictly positive net saving -> promotes!
    assert cfg_ca.should_promote_to_primal(
        committed_tokens=4096,
        batch_sharing_anchor=8,
        remaining_expected_steps=5,
        promo_latency_ms=8.0,
        saved_ms_per_step=2.0,  # 5 * 2.0 == 10.0 > 8.0!
        vram_util_frac=0.30,
    ) is True


# ---------------------------------------------------------------------------
# 4. ContinuousBatchingDriver end-to-end across 5 workload patterns & 7 configs
# ---------------------------------------------------------------------------

def _build_5_workloads() -> dict[str, list[RequestSpec]]:
    p1 = [1, 2, 3, 4, 5, 6, 7, 8]
    p2 = [11, 12, 13, 14, 15, 16, 17, 18]
    return {
        "independent_cold": [
            RequestSpec(req_id=1, prompt_ids=p1, max_new_tokens=10, arrival_step=0),
            RequestSpec(req_id=2, prompt_ids=p2, max_new_tokens=8, arrival_step=2),
        ],
        "shared_prefix_fanout": [
            RequestSpec(req_id=1, prefix_key=("sys",), prompt_ids=p1 + [21, 22], max_new_tokens=9, arrival_step=0),
            RequestSpec(req_id=2, prefix_key=("sys",), prompt_ids=p1 + [31, 32], max_new_tokens=9, arrival_step=0),
        ],
        "tree_fork": [
            RequestSpec(req_id=1, prompt_ids=p1, max_new_tokens=10, arrival_step=0),
            RequestSpec(req_id=2, fork_parent_id=1, max_new_tokens=6, arrival_step=3),
        ],
        "settlement_rollback": [
            RequestSpec(req_id=1, prompt_ids=p1, max_new_tokens=10, arrival_step=0, rollback_at_step=5, rollback_steps=4),
            RequestSpec(req_id=2, prompt_ids=p2, max_new_tokens=8, arrival_step=1),
        ],
        "concurrency_bounded_promote": [
            RequestSpec(req_id=1, prompt_ids=p1, max_new_tokens=12, arrival_step=0, expected_remaining_steps=64),
            RequestSpec(req_id=2, prompt_ids=p2, max_new_tokens=12, arrival_step=0, expected_remaining_steps=64),
            RequestSpec(req_id=3, prompt_ids=p1, max_new_tokens=10, arrival_step=1, expected_remaining_steps=64),
        ],
    }


@pytest.mark.parametrize(
    "backend,policy",
    [
        ("dualpage", "always_dual"),
        ("dualpage", "fixed_k"),
        ("dualpage", "cost_aware"),
        ("cow_pllm_fp32", "auto"),
        ("pllm_fp32", "auto"),
        ("cow_rw_ttt_bf16", "auto"),
        ("rw_ttt_bf16", "auto"),
    ],
)
def test_continuous_batching_driver_five_workloads(backend: str, policy: str) -> None:
    workloads = _build_5_workloads()
    cfg = DualPageConfig.tiny_test(
        d_model=32, d_ff=64, num_hidden_layers=2, ttt_layers=(0,),
        chunk_size=4, physical_page_size=2, ttt_lr=0.5,
        promotion_policy=policy, fixed_merge_k=2, dtype="float32",
        page_pool_size=64, max_pages_per_request=32, max_batch_size=8,
    )
    for wname, specs in workloads.items():
        eng = Qwen3DualPageEngine.from_synthetic(
            cfg, vocab_size=128, backend=backend, max_kv_len=64, dtype=torch.float32, seed=55
        )
        default_prefixes = {}
        if wname == "shared_prefix_fanout":
            eng.register_shared_prefix_cache(max_suffix_len=32)
            default_prefixes[("sys",)] = [1, 2, 3, 4, 5, 6, 7, 8]
        driver = ContinuousBatchingDriver(
            eng,
            max_concurrency=2,
            ttft_slo_ms=10_000.0,
            tpot_slo_ms=5_000.0,
            promo_latency_ms=1.0,
            saved_ms_per_step=1.0,
            vram_util_frac=0.2,
            default_prefix_ids=default_prefixes,
        )
        res = driver.run(specs)
        assert res["completed_requests"] == len(specs), f"{backend}/{policy}/{wname} incomplete"
        assert res["total_wall_ms"] > 0.0
        assert res["throughput_tok_per_s"] > 0.0
        assert res["ttft_p50_ms"] >= 0.0
        assert res["ttft_p95_ms"] >= res["ttft_p50_ms"]
        assert res["tpot_p50_ms"] >= 0.0
        assert res["tpot_p95_ms"] >= res["tpot_p50_ms"]
        assert res["tpot_p99_ms"] >= res["tpot_p95_ms"]
        assert 0.0 <= res["goodput_frac"] <= 1.0
        assert res["peak_vram_bytes"] > 0
        for v in res["timings"].values():
            assert v >= 0.0
        if wname == "settlement_rollback":
            assert res["rollbacks"] == 1
        if backend == "dualpage":
            if wname == "independent_cold":
                assert res["zero_flop_commits"] > 0
            if policy == "fixed_k" and wname == "concurrency_bounded_promote":
                assert res["promotions"] > 0
        eng.close()


def test_continuous_batching_driver_always_dual_shared_prefix_loses_ttt_anchor_repro() -> None:
    """Post-fix P1-4: always_dual + SharedPrefixKVCache preserves prefix Dual pages and matches unshared full prefill."""
    prefix = [1, 2, 3, 4, 5, 6, 7, 8]
    suffix_a = [21, 22]
    suffix_b = [31, 32]
    cfg = DualPageConfig.tiny_test(
        d_model=32, d_ff=64, num_hidden_layers=2, ttt_layers=(0,),
        chunk_size=4, physical_page_size=2, ttt_lr=1.0, promotion_policy="always_dual", dtype="float32",
        page_pool_size=64, max_pages_per_request=32,
    )
    # 1) Shared prefix under always_dual with ContinuousBatchingDriver
    eng_sh = Qwen3DualPageEngine.from_synthetic(cfg, vocab_size=128, backend="dualpage", max_kv_len=64, dtype=torch.float32, seed=88)
    eng_sh.register_shared_prefix_cache(max_suffix_len=32)
    eng_sh.attach_shared_prefix(
        ("sys",),
        torch.tensor(prefix, dtype=torch.long),
        owner_req_id=-1,
        force_materialize_anchor=False,
    )
    # Direct fork verification
    eng_sh.fork_request(-1, 99)
    assert int(eng_sh.shared_kv_cache.prefix_lens[eng_sh._get_slot(99)].item()) == 8
    assert eng_sh.ttt_backend.get_anchor_id(99) == 0
    assert eng_sh.ttt_backend.get_num_committed_pages(99) == 4  # 2 chunks * 2 subpages preserved!
    eng_sh.free_request(99)
    eng_sh.free_request(-1)

    # Full end-to-end driver parity vs unshared full prefill + greedy decode across chunk boundaries
    eng_drv = Qwen3DualPageEngine.from_synthetic(cfg, vocab_size=128, backend="dualpage", max_kv_len=64, dtype=torch.float32, seed=88)
    eng_drv.register_shared_prefix_cache(max_suffix_len=32)
    # Capture first logits produced during prefill/decode for exactness check
    recorded_drv: dict[int, list[torch.Tensor]] = {1: [], 2: []}
    orig_prefill = eng_drv.prefill
    orig_decode = eng_drv.decode_step

    def spy_prefill(input_ids, req_id=0, **kw):
        out = orig_prefill(input_ids, req_id=req_id, **kw)
        if req_id in recorded_drv:
            recorded_drv[req_id].append(out.clone())
        return out

    def spy_decode(toks, req_ids, **kw):
        out = orig_decode(toks, req_ids, **kw)
        for i, rid in enumerate(req_ids):
            if rid in recorded_drv:
                recorded_drv[rid].append(out[i : i + 1].clone())
        return out

    eng_drv.prefill = spy_prefill
    eng_drv.decode_step = spy_decode
    drv = ContinuousBatchingDriver(
        eng_drv,
        max_concurrency=4,
        default_prefix_ids={("sys",): prefix},
    )
    specs = [
        RequestSpec(req_id=1, prefix_key=("sys",), prompt_ids=prefix + suffix_a, max_new_tokens=9, arrival_step=0),
        RequestSpec(req_id=2, prefix_key=("sys",), prompt_ids=prefix + suffix_b, max_new_tokens=9, arrival_step=0),
    ]
    res = drv.run(specs)
    assert res["completed_requests"] == 2
    assert eng_drv.ttt_backend.page_pool.num_free_pages == cfg.page_pool_size

    # Compare against independent unshared full-prefill runs (exact same greedy tokens!)
    for rid, suf in ((1, suffix_a), (2, suffix_b)):
        eng_ref = Qwen3DualPageEngine.from_synthetic(cfg, vocab_size=128, backend="dualpage", max_kv_len=64, dtype=torch.float32, seed=88)
        eng_ref.register_request(0)
        l0 = eng_ref.prefill(torch.tensor(prefix + suf, dtype=torch.long), req_id=0)
        torch.testing.assert_close(recorded_drv[rid][0], l0, atol=1e-4, rtol=1e-4)
        nxt = int(torch.argmax(l0[0]).item())
        for step_idx in range(1, len(recorded_drv[rid])):
            ls = eng_ref.decode_step(torch.tensor([nxt], dtype=torch.long), [0])
            torch.testing.assert_close(recorded_drv[rid][step_idx], ls, atol=1e-4, rtol=1e-4)
            nxt = int(torch.argmax(ls[0]).item())
        eng_ref.close()

    eng_sh.close()
    eng_drv.close()


def test_pllm_fp32_next_mode_in_cuda_graph_zero_sync_and_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Post-fix P1-2: PLLMFP32Baseline finish_decode_step(in_cuda_graph=True, boundary_commit_in_graph=True)
    in ttt_predict_mode='next' (with specnorm + norm_preserve) performs ZERO .tolist/.item/.cpu syncs
    and matches eager PLLMFP32Baseline and TTTNTPSequentialReference exactly.
    """
    from dualpage import PLLMFP32Baseline, TTTNTPSequentialReference

    gen = torch.Generator().manual_seed(4201)
    d_model, d_ff, C = 32, 64, 6
    cfg = DualPageConfig.tiny_test(
        d_model=d_model, d_ff=d_ff, num_hidden_layers=2, ttt_layers=(0, 1),
        chunk_size=C, ttt_lr=0.3, ttt_conv=False, ttt_predict_mode="next",
        ttt_inner_opt="specnorm", ttt_norm_preserve=True, dtype="float32", max_batch_size=8,
    )
    w0 = [torch.randn((d_model, d_ff), generator=gen) * 0.06 for _ in range(2)]
    pw = [torch.randn((d_model, d_model), generator=gen) * (1.0 / d_model**0.5) for _ in range(2)]

    bl_graph = PLLMFP32Baseline(cfg, w0, [None, None], pw, dtype=torch.float32)
    bl_eager = PLLMFP32Baseline(cfg, w0, [None, None], pw, dtype=torch.float32)
    refs = [TTTNTPSequentialReference(w0[l], pw[l], cfg, mode="fp32_oracle") for l in range(2)]

    z0 = [torch.randn((C, d_ff), generator=gen) * 0.5 for _ in range(2)]
    t0 = [torch.randn((C, d_model), generator=gen) * 0.5 for _ in range(2)]
    z1 = [torch.randn((C - 2, d_ff), generator=gen) * 0.5 for _ in range(2)]
    t1 = [torch.randn((C - 2, d_model), generator=gen) * 0.5 for _ in range(2)]

    for bl in (bl_graph, bl_eager):
        bl.register_request(0)
        bl.register_request(1)
        bl.prefill_chunks(0, [z0[l][: C - 1] for l in range(2)], [t0[l][: C - 1] for l in range(2)])
        bl.prefill_chunks(1, [z1[l] for l in range(2)], [t1[l] for l in range(2)])
    for l in range(2):
        refs[l].register_request(0)
        refs[l].forward_sequence(z0[l][: C - 1], t0[l][: C - 1], req_id=0)
        refs[l].register_request(1)
        refs[l].forward_sequence(z1[l], t1[l], req_id=1)

    slots_g = torch.tensor([bl_graph.get_slot_id(0), bl_graph.get_slot_id(1)], dtype=torch.int32)
    slots_e = torch.tensor([bl_eager.get_slot_id(0), bl_eager.get_slot_id(1)], dtype=torch.int32)
    for l in range(2):
        bl_graph.decode_layer_step(l, torch.cat([z0[l][-1:], z0[l][-1:]], 0), torch.cat([t0[l][-1:], t0[l][-1:]], 0), slots_g)
        bl_eager.decode_layer_step(l, torch.cat([z0[l][-1:], z0[l][-1:]], 0), torch.cat([t0[l][-1:], t0[l][-1:]], 0), slots_e)
        refs[l].decode_step(z0[l][-1:], t0[l][-1:], req_id=0)
        refs[l].decode_step(z0[l][-1:], t0[l][-1:], req_id=1)

    # Forbid ANY host sync during graph-mode boundary commit!
    def _forbid(*args, **kwargs):
        raise AssertionError("HOST SYNC FORBIDDEN inside finish_decode_step(in_cuda_graph=True)!")

    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "tolist", _forbid)
        mp.setattr(torch.Tensor, "item", _forbid)
        mp.setattr(torch.Tensor, "cpu", _forbid)
        bl_graph.finish_decode_step(slots_g, in_cuda_graph=True, boundary_commit_in_graph=True)

    bl_eager.finish_decode_step(slots_e, in_cuda_graph=False)

    for l in range(2):
        # Slot 0 committed -> exact parity across graph, eager, and oracle!
        s0_g, s0_e = bl_graph.get_slot_id(0), bl_eager.get_slot_id(0)
        s1_g, s1_e = bl_graph.get_slot_id(1), bl_eager.get_slot_id(1)
        torch.testing.assert_close(bl_graph.delta_pool[l, s0_g], bl_eager.delta_pool[l, s0_e], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(bl_graph.delta_pool[l, s0_g], refs[l].get_delta_fp32(0), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(bl_graph.row_norm_sq[l, s0_g], bl_eager.row_norm_sq[l, s0_e], atol=1e-5, rtol=1e-5)
        # Slot 1 did NOT hit boundary -> delta untouched (zeros) and row_norm_sq unchanged!
        torch.testing.assert_close(bl_graph.delta_pool[l, s1_g], torch.zeros_like(bl_graph.delta_pool[l, s1_g]), atol=0.0, rtol=0.0)
        torch.testing.assert_close(bl_graph.row_norm_sq[l, s1_g], bl_eager.row_norm_sq[l, s1_e], atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("engine_cls", [Qwen3DualPageEngine, LlamaTTTNTPDualPageEngine])
@pytest.mark.parametrize("backend", ["cow_pllm_fp32", "cow_rw_ttt_bf16"])
def test_cow_attach_shared_prefix_zero_double_billing(engine_cls, backend: str) -> None:
    """Post-fix P2-2: attach_shared_prefix repoints owner to shared anchor so cow_materialized_slots == 0."""
    is_llama = engine_cls is LlamaTTTNTPDualPageEngine
    cfg = DualPageConfig.tiny_test(
        d_model=32, d_ff=64, num_hidden_layers=2, ttt_layers=(0, 1), chunk_size=4,
        ttt_lr=0.3 if is_llama else 0.5,
        ttt_conv=not is_llama,
        ttt_predict_mode="next" if is_llama else "conv5",
        ttt_inner_opt="specnorm" if is_llama else "sgd",
        ttt_norm_preserve=is_llama,
        dtype="float32", max_batch_size=8,
    )
    eng = engine_cls.from_synthetic(cfg, vocab_size=128, backend=backend, max_kv_len=64, dtype=torch.float32, seed=42)
    eng.register_shared_prefix_cache(max_suffix_len=32)
    prefix = torch.randint(1, 100, (8,), generator=torch.Generator().manual_seed(12))
    eng.attach_shared_prefix(("p0",), prefix, owner_req_id=-1, force_materialize_anchor=True)

    tel = eng.ttt_backend.get_telemetry()
    assert tel["cow_materialized_slots"] == 0, f"Double-billed owner private copy: {tel}"
    assert tel["shared_anchors"] == 1

    # Followers share the exact same anchor ID with zero CoW copies
    eng.register_request(1, prefix_key=("p0",))
    eng.register_request(2, prefix_key=("p0",))
    assert eng.ttt_backend.get_anchor_id(1) == eng.ttt_backend.get_anchor_id(-1)
    assert eng.ttt_backend.get_anchor_id(2) == eng.ttt_backend.get_anchor_id(-1)
    assert eng.ttt_backend.cow_materialized_slots == 0

    eng.free_request(1)
    eng.free_request(2)
    eng.free_request(-1)
    eng.close()


def test_serving_driver_cpu_vram_includes_anchor_and_delta_slab() -> None:
    """Post-fix P2-5: ContinuousBatchingDriver._current_vram_bytes includes anchor_slab & delta_slab."""
    cfg = DualPageConfig.tiny_test(
        d_model=32, d_ff=64, num_hidden_layers=2, ttt_layers=(0, 1), chunk_size=4,
        dtype="float32", anchor_pool_size=4, page_pool_size=32, max_pages_per_request=16,
    )
    eng = Qwen3DualPageEngine.from_synthetic(cfg, vocab_size=128, backend="dualpage", max_kv_len=64, dtype=torch.float32, seed=9)
    drv = ContinuousBatchingDriver(eng)
    mem_before = drv._current_vram_bytes()
    eng.ttt_backend.enable_multi_anchor_slab(allocate_delta_slab=True)
    mem_after = drv._current_vram_bytes()
    expected_slab = (
        eng.ttt_backend.anchor_slab.numel() * eng.ttt_backend.anchor_slab.element_size()
        + eng.ttt_backend.delta_slab.numel() * eng.ttt_backend.delta_slab.element_size()
    )
    assert mem_after - mem_before == expected_slab
    eng.close()
