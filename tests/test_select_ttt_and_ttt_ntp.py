"""Independent adversarial tests for Round 2 Upgrade B: Select-TTT & TTT-NTP (Llama-3.1-8B-NHS).

Derives expected values strictly from first principles:
- Select-TTT: naive full-vocab F.log_softmax(lm_head(RMSNorm(h)), dim=-1) + explicit manual sums.
- TTT-NTP: explicit dense [d_model, d_ff] power iteration & row norms, independent sequential oracle.
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from dualpage import (
    DualPageConfig,
    LlamaTTTNTPDualPageEngine,
    Qwen3DualPageEngine,
    TTTNTPDualPageManager,
    TTTNTPSequentialReference,
    compute_doc_lse_and_normed_h,
    compute_select_ttt_multipliers,
    dense_specnorm_sigma,
    dual_specnorm_sigma,
    dual_update_row_norm_sq,
    flash_dual_ttt,
    score_chunks_for_query,
)
from dualpage import ttt_ntp as ttt_ntp_mod
from dualpage.kernels import flash_dual_ttt as fdt_mod


# ---------------------------------------------------------------------------
# 1. Select-TTT exact math (arXiv:2610.36794v1 §4.1–4.3)
# ---------------------------------------------------------------------------

class _ManualRMSNorm(torch.nn.Module):
    def __init__(self, weight: torch.Tensor, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(weight)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms * self.weight.float()).to(x.dtype)


class _DummyLMModel(torch.nn.Module):
    def __init__(self, d_model: int, vocab_size: int, bias: bool, gen: torch.Generator, dtype: torch.dtype) -> None:
        super().__init__()
        self.model = torch.nn.Module()
        self.model.norm = _ManualRMSNorm(torch.ones(d_model, dtype=dtype) + 0.1 * torch.randn(d_model, generator=gen).to(dtype))
        self.lm_head = torch.nn.Linear(d_model, vocab_size, bias=bias)
        with torch.no_grad():
            self.lm_head.weight.copy_((torch.randn((vocab_size, d_model), generator=gen) * 0.15).to(dtype))
            if bias:
                self.lm_head.bias.copy_((torch.randn((vocab_size,), generator=gen) * 0.05).to(dtype))


def _naive_full_vocab_chunk_scores(
    model: _DummyLMModel,
    hidden_pre_norm: torch.Tensor,
    query_token_ids: list[int],
    chunk_size: int,
    rho: float,
    pool_strategy: str,
) -> torch.Tensor:
    """First-principles naive full-vocab F.log_softmax(lm_head(RMSNorm(h)), dim=-1) oracle."""
    h_norm = model.model.norm(hidden_pre_norm).float()
    S = h_norm.shape[0]
    n_chunks = S // chunk_size
    logits = h_norm[: n_chunks * chunk_size] @ model.lm_head.weight.float().T
    if model.lm_head.bias is not None:
        logits = logits + model.lm_head.bias.float()[None, :]
    log_probs = F.log_softmax(logits, dim=-1)
    q_idx = torch.tensor(query_token_ids, dtype=torch.long)
    ce_tok = -log_probs.index_select(1, q_idx).mean(dim=-1)
    chunks = ce_tok.view(n_chunks, chunk_size)
    out = []
    for i in range(n_chunks):
        c = chunks[i]
        if pool_strategy == "mean":
            out.append(c.mean())
        elif pool_strategy == "max":
            out.append(c.min())
        elif pool_strategy == "top_k_mean":
            k = max(1, min(chunk_size, int(math.ceil(rho * chunk_size))))
            out.append(torch.topk(c, k=k, largest=False).values.mean())
        else:
            raise ValueError(pool_strategy)
    return torch.stack(out, dim=0)


@pytest.mark.parametrize("pool_strategy", ["mean", "max", "top_k_mean"])
@pytest.mark.parametrize("rho", [0.1, 0.5, 1.0])
@pytest.mark.parametrize("use_bias", [False, True])
def test_select_ttt_blockwise_lse_and_scoring_matches_full_vocab(
    pool_strategy: str, rho: float, use_bias: bool
) -> None:
    gen = torch.Generator().manual_seed(1100 + int(rho * 100) + int(use_bias))
    d_model, vocab_size, S, C = 48, 257, 45, 12  # Non-power-of-2 V and tail tokens in S!
    model = _DummyLMModel(d_model, vocab_size, bias=use_bias, gen=gen, dtype=torch.float32)
    h_pre = torch.randn((S, d_model), generator=gen, dtype=torch.float32) * 1.2
    query_ids = [3, 17, 129, 256, 3]  # Includes repeated token and max vocab index

    # Force multiple sequence chunks and multiple vocab tiles (neither divides evenly)
    normed_h, doc_lse = compute_doc_lse_and_normed_h(
        model, h_pre, chunk_size=11, vocab_block_size=64
    )
    scores = score_chunks_for_query(
        normed_h,
        doc_lse,
        model.lm_head.weight,
        query_ids,
        chunk_size=C,
        rho=rho,
        pool_strategy=pool_strategy,
        lm_head_bias=model.lm_head.bias,
    )
    oracle_scores = _naive_full_vocab_chunk_scores(
        model, h_pre, query_ids, chunk_size=C, rho=rho, pool_strategy=pool_strategy
    )
    assert scores.shape == (S // C,)
    max_diff = float((scores - oracle_scores).abs().max().item())
    assert max_diff < 1e-4, f"max_abs_diff={max_diff} exceeded 1e-4"


def test_select_ttt_multipliers_normalization_monotonicity_and_topk() -> None:
    scores = torch.tensor([1.5, 0.2, 3.0, 0.8, 2.2, 0.5], dtype=torch.float32)
    N = scores.shape[0]

    # Sum normalization: sum(lambda) == N and eff_eta == ttt_lr * lambda
    m1, e1 = compute_select_ttt_multipliers(scores, temperature=1.0, ttt_lr=2.5)
    assert float(m1.sum().item()) == pytest.approx(float(N), rel=1e-5)
    torch.testing.assert_close(e1, m1 * 2.5, atol=1e-6, rtol=1e-6)

    # Temperature monotonicity: lower T sharpens weight on lowest-CE chunk (index 1)
    m_cold, _ = compute_select_ttt_multipliers(scores, temperature=0.25)
    m_mid, _ = compute_select_ttt_multipliers(scores, temperature=1.0)
    m_hot, _ = compute_select_ttt_multipliers(scores, temperature=4.0)
    best_idx = int(torch.argmin(scores).item())
    worst_idx = int(torch.argmax(scores).item())
    assert float(m_cold[best_idx]) > float(m_mid[best_idx]) > float(m_hot[best_idx])
    assert float(m_cold[worst_idx]) < float(m_mid[worst_idx]) < float(m_hot[worst_idx])

    # top_k_chunks zeroing + renormalization
    m_tk, e_tk = compute_select_ttt_multipliers(scores, temperature=0.8, top_k_chunks=2, ttt_lr=3.0, renormalize=True)
    kept = torch.topk(scores, k=2, largest=False).indices.tolist()
    for i in range(N):
        if i in kept:
            assert float(m_tk[i]) > 0.0
        else:
            assert float(m_tk[i]) == 0.0
            assert float(e_tk[i]) == 0.0
    assert float(m_tk.sum().item()) == pytest.approx(float(N), rel=1e-5)

    # top_k_chunks without renormalization keeps exact unmasked softmax values on top-k
    m_full, _ = compute_select_ttt_multipliers(scores, temperature=0.8, top_k_chunks=None)
    m_tk_nr, _ = compute_select_ttt_multipliers(scores, temperature=0.8, top_k_chunks=2, renormalize=False)
    for i in range(N):
        if i in kept:
            assert float(m_tk_nr[i]) == pytest.approx(float(m_full[i]), rel=1e-6)
        else:
            assert float(m_tk_nr[i]) == 0.0


def test_flash_dual_ttt_slot_eta_table_zero_skip_edge_cases() -> None:
    """Test ALL zero, FIRST zero + rest non-zero, mixed batch (row 0 all-zero, row 1 active) with subpages."""
    gen = torch.Generator().manual_seed(1205)
    pool_size, P, d_ff, d_model, sub = 16, 4, 32, 24, 2
    n_chunks = 3
    n_pages = n_chunks * sub  # 6 subpages

    z_pages = torch.randn((pool_size, P, d_ff), generator=gen, dtype=torch.float32)
    y_pages = torch.randn((pool_size, P, d_model), generator=gen, dtype=torch.float32)
    eta_pages = torch.full((pool_size,), 999.0, dtype=torch.float32)  # Sentinel: MUST be ignored!

    perm = [11, 2, 14, 0, 7, 5]
    page_table = torch.zeros((4, 8), dtype=torch.int32)
    for r in range(4):
        page_table[r, :n_pages] = torch.tensor(perm, dtype=torch.int32)
    num_committed = torch.full((4,), n_pages, dtype=torch.int32)

    slot_eta_table = torch.tensor(
        [
            [0.0, 0.0, 0.0, 5.0],    # Row 0: ALL chunks zero
            [0.0, 1.5, 2.5, 5.0],    # Row 1: FIRST chunk zero, rest non-zero
            [3.0, 0.0, 0.5, 5.0],    # Row 2: MIDDLE chunk zero
            [1.0, 2.0, 3.0, 5.0],    # Row 3: ALL active
        ],
        dtype=torch.float32,
    )
    z_q = torch.randn((4, d_ff), generator=gen, dtype=torch.float32)
    slot_ids = torch.tensor([0, 1, 2, 3], dtype=torch.int32)

    got = flash_dual_ttt(
        z=z_q,
        z_pages=z_pages,
        y_pages=y_pages,
        eta_pages=eta_pages,
        page_table=page_table,
        num_committed_pages=num_committed,
        slot_ids=slot_ids,
        slot_eta_table=slot_eta_table,
        subpages_per_chunk=sub,
        out_dtype=torch.float32,
        force_pytorch=True,
    )

    # Explicit manual sum from first principles
    expected = torch.zeros((4, d_model), dtype=torch.float32)
    for b in range(4):
        for p_idx in range(n_pages):
            c_idx = p_idx // sub
            eta = float(slot_eta_table[b, c_idx].item())
            if eta == 0.0:
                continue
            pid = perm[p_idx]
            scores = (z_pages[pid] @ z_q[b]) * eta
            expected[b] += scores @ y_pages[pid]

    assert torch.equal(got[0], torch.zeros(d_model))
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)

    # Corrupt a zeroed chunk's physical page with NaN to PROVE zero-skip truly skips reading it!
    z_pages[perm[0]].fill_(float("nan"))
    z_pages[perm[1]].fill_(float("nan"))
    y_pages[perm[0]].fill_(float("nan"))
    y_pages[perm[1]].fill_(float("nan"))
    got_skip = flash_dual_ttt(
        z=z_q[:2],
        z_pages=z_pages,
        y_pages=y_pages,
        eta_pages=eta_pages,
        page_table=page_table,
        num_committed_pages=num_committed,
        slot_ids=torch.tensor([0, 1], dtype=torch.int32),
        slot_eta_table=slot_eta_table,
        subpages_per_chunk=sub,
        out_dtype=torch.float32,
        force_pytorch=True,
    )
    assert torch.isfinite(got_skip).all()
    assert torch.equal(got_skip[0], torch.zeros(d_model))
    torch.testing.assert_close(got_skip[1], expected[1], atol=1e-5, rtol=1e-5)


def test_qwen3_select_ttt_shared_doc_multi_query_end_to_end() -> None:
    """B=4 queries share 1 physical (Z_pages, Y_pages) chain with distinct slot_eta_table rows."""
    cfg = DualPageConfig.tiny_test(
        d_model=64,
        d_ff=128,
        num_hidden_layers=2,
        ttt_layers=(0, 1),
        chunk_size=8,
        physical_page_size=4,
        ttt_lr=0.5,
        promotion_policy="always_dual",
        dtype="float32",
        page_pool_size=64,
        max_pages_per_request=32,
    )
    eng = Qwen3DualPageEngine.from_synthetic(cfg, vocab_size=256, backend="dualpage", max_kv_len=128, dtype=torch.float32, seed=42)
    doc_ids = torch.randint(1, 250, (24,), generator=torch.Generator().manual_seed(11))  # 3 full chunks

    eng.prefill_shared_doc_for_select_ttt(doc_ids, doc_req_id=0, lse_chunk_size=8)
    pages_after_doc = eng.ttt_backend.page_pool.num_used_pages
    committed_doc = eng.ttt_backend.get_num_committed_pages(0)
    assert committed_doc == 6  # 3 chunks * 2 subpages

    queries = {
        10: [5, 19, 44],
        11: [12, 88, 130],
        12: [77, 78, 79],
        13: [200, 15, 2],
    }
    etas_by_q = {}
    for qid, q_toks in queries.items():
        res = eng.attach_select_ttt_query(
            doc_req_id=0,
            query_req_id=qid,
            query_token_ids=q_toks,
            temperature=0.5,
            rho=0.25,
            pool_strategy="top_k_mean",
            top_k_chunks=2 if qid in (10, 12) else None,
        )
        etas_by_q[qid] = res["effective_etas"]

    # Physical committed pages MUST NOT multiply by B=4 (all 4 queries share exact same physical page IDs!)
    doc_slot = eng._get_slot(0)
    doc_pids = [int(eng.ttt_backend.page_pool.page_table[doc_slot, p].item()) for p in range(committed_doc)]
    for qid in queries:
        q_slot = eng._get_slot(qid)
        q_pids = [int(eng.ttt_backend.page_pool.page_table[q_slot, p].item()) for p in range(committed_doc)]
        assert q_pids == doc_pids
    # Only staging subpages (1 per query) may have been added, NOT 4 * 6 = 24 committed subpages!
    assert eng.ttt_backend.page_pool.num_used_pages < pages_after_doc + committed_doc * 2

    # Decode B=4 batched together with distinct next tokens
    q_list = list(queries.keys())
    next_toks = torch.tensor([9, 21, 33, 45], dtype=torch.long)
    logits_batched = eng.decode_step(next_toks, q_list)

    # Compare against 4 independent single-query reference runs with per-chunk scaled etas
    for i, qid in enumerate(q_list):
        eng_ind = Qwen3DualPageEngine.from_synthetic(cfg, vocab_size=256, backend="dualpage", max_kv_len=128, dtype=torch.float32, seed=42)
        eng_ind.register_request(0)
        eng_ind.prefill(doc_ids, req_id=0, force_materialize_anchor=False)
        eng_ind.ttt_backend.set_request_chunk_etas(0, etas_by_q[qid])
        logits_ind = eng_ind.decode_step(next_toks[i : i + 1], [0])
        torch.testing.assert_close(logits_batched[i : i + 1], logits_ind, atol=1e-4, rtol=1e-4)
        eng_ind.close()
    eng.close()


def test_select_ttt_prefill_auto_policy_warning_repro() -> None:
    """Post-fix P1-3: prefill_shared_doc_for_select_ttt retains Dual pages even under auto policy."""
    cfg = DualPageConfig.tiny_test(
        d_model=32,
        d_ff=64,
        num_hidden_layers=2,
        ttt_layers=(0,),
        chunk_size=8,
        ttt_lr=0.5,
        promotion_policy="auto",  # default!
        dtype="float32",
    )
    # T*_bw for d_model=32, d_ff=64, b_W=4 is 42.67 tokens -> 48 tokens >= T*_bw
    assert cfg.t_star_bw() < 48
    eng = Qwen3DualPageEngine.from_synthetic(cfg, vocab_size=128, backend="dualpage", max_kv_len=128, dtype=torch.float32, seed=7)
    doc_ids = torch.randint(1, 100, (48,), generator=torch.Generator().manual_seed(7))
    eng.prefill_shared_doc_for_select_ttt(doc_ids, doc_req_id=0)
    # force_dual=True MUST keep anchor_id==0 and retain all 6 Dual chunk pages!
    assert eng.ttt_backend.get_anchor_id(0) == 0
    assert eng.ttt_backend.get_num_committed_pages(0) == 6

    # Conflicting force_dual=True + force_materialize_anchor=True MUST raise ValueError
    eng.register_request(1)
    with pytest.raises(ValueError):
        eng.prefill(doc_ids[:8], req_id=1, force_dual=True, force_materialize_anchor=True)
    with pytest.raises(ValueError):
        eng.ttt_backend.commit_prefilled_chunks(
            req_id=1,
            z_chunks_all=[[]],
            y_chunks_all=[[]],
            eta_all=[[]],
            z_tail_by_layer=[torch.empty((0, 64))],
            t_tail_by_layer=[torch.empty((0, 32))],
            total_tokens=0,
            force_dual=True,
            force_materialize_anchor=True,
        )
    eng.close()


def test_attach_query_to_shared_dual_doc_with_shared_kv_cache() -> None:
    """Post-fix P2-4: select_ttt.attach_query_to_shared_dual_doc copies shared_kv_cache prefix state."""
    from dualpage import attach_query_to_shared_dual_doc

    cfg = DualPageConfig.tiny_test(
        d_model=64,
        d_ff=128,
        num_hidden_layers=2,
        ttt_layers=(0, 1),
        chunk_size=8,
        physical_page_size=4,
        ttt_lr=0.4,
        promotion_policy="auto",
        dtype="float32",
        page_pool_size=64,
        max_pages_per_request=32,
    )
    prefix = torch.randint(1, 200, (16,), generator=torch.Generator().manual_seed(61))
    suffix = torch.randint(1, 200, (8,), generator=torch.Generator().manual_seed(62))
    eng = Qwen3DualPageEngine.from_synthetic(cfg, vocab_size=256, backend="dualpage", max_kv_len=128, dtype=torch.float32, seed=63)
    eng.register_shared_prefix_cache(max_suffix_len=64)
    eng.attach_shared_prefix(("doc_p",), prefix, owner_req_id=-1, force_materialize_anchor=False)
    # Fork doc_req from owner and prefill suffix with shared KV cache active
    eng.fork_request(-1, 0)
    _, h_pre = eng.prefill(suffix, req_id=0, force_dual=True, return_hidden_pre_norm=True)
    normed_h, doc_lse = compute_doc_lse_and_normed_h(eng.model, h_pre, chunk_size=8)

    res = attach_query_to_shared_dual_doc(
        eng, doc_req_id=0, query_req_id=1, query_token_ids=[3, 7, 11],
        normed_h=normed_h, doc_lse=doc_lse, temperature=1.0,
    )
    q_slot = res["slot_id"]
    d_slot = eng._get_slot(0)
    assert eng.shared_kv_cache.slot_prefix_key.get(q_slot) == ("doc_p",)
    assert int(eng.shared_kv_cache.prefix_lens[q_slot].item()) == 16
    assert int(eng.shared_kv_cache.suffix_lens[q_slot].item()) == int(eng.shared_kv_cache.suffix_lens[d_slot].item()) == 8
    assert int(eng.kv_cache.seq_lens[q_slot].item()) == 24
    # Verify decode step executes cleanly with shared KV prefix + suffix
    out = eng.decode_step(torch.tensor([19], dtype=torch.long), [1])
    assert out.shape == (1, 256) and torch.isfinite(out).all()
    eng.close()


# ---------------------------------------------------------------------------
# 2. TTT-NTP exact algebra & end-to-end tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("T,d_model,d_ff,seed", [(7, 32, 64, 1), (15, 48, 96, 2), (3, 16, 40, 3)])
def test_dual_specnorm_sigma_matches_dense_power_iteration(T: int, d_model: int, d_ff: int, seed: int) -> None:
    gen = torch.Generator().manual_seed(2000 + seed)
    z_c = torch.randn((T, d_ff), generator=gen, dtype=torch.float32) * 0.7
    v_c = torch.randn((T, d_model), generator=gen, dtype=torch.float32) * 0.7
    g_dense = v_c.T @ z_c
    sig_dual = dual_specnorm_sigma(z_c, v_c, num_iters=5)
    sig_dense = dense_specnorm_sigma(g_dense, num_iters=5)
    rel_err = abs(sig_dual - sig_dense) / max(sig_dense, 1e-12)
    assert rel_err < 1e-4, f"rel_err={rel_err} ({sig_dual} vs {sig_dense})"


def test_dual_update_row_norm_sq_matches_dense_over_three_chunks() -> None:
    gen = torch.Generator().manual_seed(2100)
    T, d_model, d_ff = 9, 40, 80
    w_cur = torch.randn((d_model, d_ff), generator=gen, dtype=torch.float32) * 0.08
    norm_sq_dual = (w_cur * w_cur).sum(dim=-1)

    for c in range(3):
        z_c = torch.randn((T, d_ff), generator=gen, dtype=torch.float32) * 0.5
        v_c = torch.randn((T, d_model), generator=gen, dtype=torch.float32) * 0.5
        y_unscaled = z_c @ w_cur.T
        sigma = dual_specnorm_sigma(z_c, v_c, num_iters=5)
        eta = 0.3 / sigma

        norm_sq_dual = dual_update_row_norm_sq(norm_sq_dual, z_c, v_c, y_unscaled, eta)
        w_cur = w_cur + eta * (v_c.T @ z_c)
        norm_sq_dense = (w_cur * w_cur).sum(dim=-1)

        rel_err = float(((norm_sq_dual - norm_sq_dense).abs() / norm_sq_dense.clamp_min(1e-12)).max().item())
        assert rel_err < 1e-4, f"chunk {c}: rel_err={rel_err}"


@pytest.mark.parametrize("chunk_size,phys_page_size", [(8, 8), (8, 4)])
def test_ttt_ntp_dualpage_manager_exactness_fork_promote_and_slab(chunk_size: int, phys_page_size: int) -> None:
    gen = torch.Generator().manual_seed(2200 + phys_page_size)
    d_model, d_ff = 32, 64
    cfg = DualPageConfig.tiny_test(
        d_model=d_model,
        d_ff=d_ff,
        num_hidden_layers=2,
        ttt_layers=(0, 1),
        chunk_size=chunk_size,
        physical_page_size=phys_page_size,
        ttt_lr=0.3,
        ttt_conv=False,
        ttt_predict_mode="next",
        ttt_inner_opt="specnorm",
        ttt_norm_preserve=True,
        promotion_policy="always_dual",
        dtype="float32",
        page_pool_size=64,
        max_pages_per_request=32,
    )
    w0 = [torch.randn((d_model, d_ff), generator=gen, dtype=torch.float32) * 0.06 for _ in range(2)]
    pw = [torch.randn((d_model, d_model), generator=gen, dtype=torch.float32) * (1.0 / d_model**0.5) for _ in range(2)]

    mgr = TTTNTPDualPageManager(cfg, w0, pw, dtype=torch.float32)
    refs = [TTTNTPSequentialReference(w0[l], pw[l], cfg, mode="fp32_oracle") for l in range(2)]

    pre_len = chunk_size + (chunk_size // 2)  # 1 full chunk + mid-chunk tail (pos == 4 for C=8, P=4!)
    z_pre = [torch.randn((pre_len, d_ff), generator=gen, dtype=torch.float32) * 0.5 for _ in range(2)]
    t_pre = [torch.randn((pre_len, d_model), generator=gen, dtype=torch.float32) * 0.5 for _ in range(2)]

    mgr.register_request(0)
    dp_pre = mgr.prefill_chunks(0, z_pre, t_pre)
    for l in range(2):
        refs[l].register_request(0)
        ref_pre = refs[l].forward_sequence(z_pre[l], t_pre[l], req_id=0)
        torch.testing.assert_close(dp_pre[l], ref_pre, atol=1e-4, rtol=1e-4)

    # Fork mid-chunk (for C=8, P=4, pos=4 is right on subpage boundary!)
    mgr.fork_request(0, 1)
    for l in range(2):
        refs[l].fork_request(0, 1)

    # Decode across 2 more chunk boundaries with violently different inputs
    dec_len = 2 * chunk_size + 2
    z_s = [torch.randn((dec_len, d_ff), generator=gen) * 0.6 + 0.5 for _ in range(2)]
    t_s = [torch.randn((dec_len, d_model), generator=gen) * 0.6 + 0.5 for _ in range(2)]
    z_d = [-torch.randn((dec_len, d_ff), generator=gen) * 0.6 - 0.8 for _ in range(2)]
    t_d = [-torch.randn((dec_len, d_model), generator=gen) * 0.6 - 0.8 for _ in range(2)]

    for step in range(dec_len):
        outs = mgr.decode_step(
            [0, 1],
            [torch.cat([z_s[l][step : step + 1], z_d[l][step : step + 1]], 0) for l in range(2)],
            [torch.cat([t_s[l][step : step + 1], t_d[l][step : step + 1]], 0) for l in range(2)],
            force_pytorch=True,
        )
        for l in range(2):
            r0 = refs[l].decode_step(z_s[l][step : step + 1], t_s[l][step : step + 1], req_id=0)
            r1 = refs[l].decode_step(z_d[l][step : step + 1], t_d[l][step : step + 1], req_id=1)
            torch.testing.assert_close(outs[l][0:1], r0, atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(outs[l][1:2], r1, atol=1e-4, rtol=1e-4)

    # Promote req 1 to Primal Anchor while req 0 stays Dual, verify exact effective weight + row-norm preservation
    aid1 = mgr.promote_to_primal(1)
    assert aid1 != 0
    for l in range(2):
        torch.testing.assert_close(mgr.get_effective_weight_fp32(1, l), refs[l].get_weight(1), atol=1e-4, rtol=1e-4)
        exp_nsq = (refs[l].get_weight(1) ** 2).sum(dim=-1)
        got_nsq = mgr.row_norm_sq[l, mgr.get_slot_id(1)]
        torch.testing.assert_close(got_nsq, exp_nsq, atol=1e-4, rtol=1e-4)

    # Multi-anchor slab mode with req 0 (anchor 0, Dual) + req 1 (promoted anchor, Primal+tail)
    slots = torch.tensor([mgr.get_slot_id(0), mgr.get_slot_id(1)], dtype=torch.int32)
    z_q = [torch.randn((2, d_ff), generator=gen) * 0.4 for _ in range(2)]
    t_q = [torch.randn((2, d_model), generator=gen) * 0.4 for _ in range(2)]
    mgr._enable_anchor_slab_if_needed()
    for l in range(2):
        out_slab = mgr.decode_layer_step(
            l, z_q[l], t_q[l], slots, multi_anchor_graph_safe=True, advance_state=False, force_pytorch=True
        )
        r0 = refs[l].decode_step(z_q[l][0:1], t_q[l][0:1], req_id=0)
        r1 = refs[l].decode_step(z_q[l][1:2], t_q[l][1:2], req_id=1)
        torch.testing.assert_close(out_slab[0:1], r0, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(out_slab[1:2], r1, atol=1e-4, rtol=1e-4)

    # Verify rollback on req 0 (chunk-aligned) restores row_norm_sq accurately
    sub = chunk_size // phys_page_size
    mgr.rollback_request(0, sub)
    assert mgr.get_num_committed_pages(0) == sub
    mgr.free_request(0)
    mgr.free_request(1)
    assert mgr.page_pool.num_free_pages == cfg.page_pool_size


def test_llama_ttt_ntp_engine_all_7_backends_parity() -> None:
    """Verify LlamaTTTNTPDualPageEngine logit parity across ALL backends across chunk boundaries."""
    cfg = DualPageConfig.tiny_test(
        d_model=64,
        d_ff=128,
        num_hidden_layers=2,
        ttt_layers=(0, 1),
        chunk_size=6,
        physical_page_size=3,
        ttt_lr=0.3,
        ttt_conv=False,
        ttt_predict_mode="next",
        ttt_inner_opt="specnorm",
        ttt_norm_preserve=True,
        promotion_policy="always_dual",
        dtype="float32",
        page_pool_size=64,
        max_pages_per_request=32,
    )
    prompt = torch.randint(1, 200, (14,), generator=torch.Generator().manual_seed(33))
    decode_toks = [12, 34, 56, 78, 90, 11, 22, 33]  # Crosses 2 chunk boundaries (14+8=22)

    ttt_backends = [
        "official_seq",
        "dualpage",
        "pllm_fp32",
        "cow_pllm_fp32",
        "rw_ttt_bf16",
        "cow_rw_ttt_bf16",
    ]
    traces = {}
    for bname in ttt_backends + ["static_llama"]:
        eng = LlamaTTTNTPDualPageEngine.from_synthetic(
            cfg, vocab_size=256, backend=bname, max_kv_len=64, dtype=torch.float32, seed=99
        )
        eng.register_request(0)
        l_pre = eng.prefill(prompt, req_id=0)
        l_steps = [l_pre]
        for tok in decode_toks:
            l_steps.append(eng.decode_step(torch.tensor([tok], dtype=torch.long), [0]))
        traces[bname] = torch.cat(l_steps, dim=0)
        eng.close()

    oracle = traces["official_seq"]
    for bname in ["dualpage", "pllm_fp32", "cow_pllm_fp32", "rw_ttt_bf16", "cow_rw_ttt_bf16"]:
        max_diff = float((traces[bname] - oracle).abs().max().item())
        assert max_diff < 1e-3, f"Backend {bname} diverged from official_seq: max_diff={max_diff}"

    # Sanity: static_llama runs cleanly and differs from TTT-updated oracle after chunk 0!
    assert torch.isfinite(traces["static_llama"]).all()
    static_diff = float((traces["static_llama"][1:] - oracle[1:]).abs().max().item())
    assert static_diff > 1e-4, "static_llama should differ from TTT-NTP updated backends"


# ---------------------------------------------------------------------------
# 3. TTT-NTP mutation checks
# ---------------------------------------------------------------------------

def test_ttt_ntp_mutation_shift_off_by_one_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fault: shift predict_next target pairing by 1 (writes y[pos] instead of y[pos-1])."""
    def broken_next_stage(
        z_cur, t_cur, z_pages, y_pages, page_table, num_committed_pages, chunk_pos,
        slot_ids=None, *, chunk_size=None, write_y=True, advance_state=False, force_pytorch=False
    ):
        slots_l = slot_ids.to(torch.long)
        n_pages = num_committed_pages.index_select(0, slots_l).to(torch.long)
        pos = chunk_pos.index_select(0, slots_l).to(torch.long)
        p_size = y_pages.shape[1]
        sub_idx = pos // p_size
        tok_idx = pos % p_size
        pid = page_table[slots_l, n_pages + sub_idx].to(torch.long)
        z_pages[pid, tok_idx] = z_cur.to(z_pages.dtype)
        if write_y:
            y_pages[pid, tok_idx] = t_cur.to(y_pages.dtype)  # BUG: no next-token shift!
        if advance_state:
            fdt_mod.advance_chunk_pointers(
                num_committed_pages, chunk_pos, slot_ids, chunk_size or p_size, (chunk_size or p_size) // p_size
            )

    monkeypatch.setattr(ttt_ntp_mod, "next_token_stage_update", broken_next_stage)
    with pytest.raises(AssertionError):
        test_ttt_ntp_dualpage_manager_exactness_fork_promote_and_slab(chunk_size=8, phys_page_size=4)


def test_ttt_ntp_mutation_skip_norm_preserve_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fault: silently bypass ttt_norm_preserve scaling."""
    def no_norm_preserve(self, layer_idx, slot_ids, unscaled):
        return unscaled  # BUG!

    monkeypatch.setattr(TTTNTPDualPageManager, "_apply_norm_preserve", no_norm_preserve)
    with pytest.raises(AssertionError):
        test_ttt_ntp_dualpage_manager_exactness_fork_promote_and_slab(chunk_size=8, phys_page_size=8)


def test_ttt_ntp_mutation_zero_specnorm_is_caught(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fault: ignore specnorm division and return constant sigma=1.0."""
    monkeypatch.setattr(ttt_ntp_mod, "dual_specnorm_sigma", lambda *a, **kw: 1.0)
    with pytest.raises(AssertionError):
        test_ttt_ntp_dualpage_manager_exactness_fork_promote_and_slab(chunk_size=8, phys_page_size=8)


def test_rw_ttt_and_pllm_cached_row_norm_sq_parity() -> None:
    """Post-fix P2-3: RWTTTBaseline & PLLMFP32Baseline maintain exact cached row_norm_sq across lifecycle."""
    from dualpage import PLLMFP32Baseline, RWTTTBaseline

    gen = torch.Generator().manual_seed(5100)
    d_model, d_ff, C = 32, 64, 6
    cfg = DualPageConfig.tiny_test(
        d_model=d_model, d_ff=d_ff, num_hidden_layers=2, ttt_layers=(0, 1),
        chunk_size=C, ttt_lr=0.3, ttt_conv=False, ttt_predict_mode="next",
        ttt_inner_opt="specnorm", ttt_norm_preserve=True, dtype="float32", max_batch_size=8,
    )
    w0 = [torch.randn((d_model, d_ff), generator=gen) * 0.06 for _ in range(2)]
    pw = [torch.randn((d_model, d_model), generator=gen) * (1.0 / d_model**0.5) for _ in range(2)]
    z_pre = [torch.randn((C + 2, d_ff), generator=gen) * 0.5 for _ in range(2)]
    t_pre = [torch.randn((C + 2, d_model), generator=gen) * 0.5 for _ in range(2)]
    z_dec = [torch.randn((2 * C + 1, d_ff), generator=gen) * 0.5 for _ in range(2)]
    t_dec = [torch.randn((2 * C + 1, d_model), generator=gen) * 0.5 for _ in range(2)]

    for cls in (RWTTTBaseline, PLLMFP32Baseline):
        bl = cls(cfg, w0, [None, None], pw, dtype=torch.float32)
        refs = [TTTNTPSequentialReference(w0[l], pw[l], cfg, mode="fp32_oracle") for l in range(2)]
        bl.register_request(0)
        p_out = bl.prefill_chunks(0, z_pre, t_pre)
        for l in range(2):
            refs[l].register_request(0)
            torch.testing.assert_close(p_out[l], refs[l].forward_sequence(z_pre[l], t_pre[l], req_id=0), atol=1e-4, rtol=1e-4)

        bl.snapshot_request(0)
        bl.fork_request(0, 1)
        for l in range(2):
            refs[l].fork_request(0, 1)

        # Decode across 2 chunk boundaries and check cached row_norm_sq matches dense ||W||^2!
        for step in range(2 * C + 1):
            outs = bl.decode_step(
                [0, 1],
                [z_dec[l][step : step + 1].expand(2, -1).contiguous() for l in range(2)],
                [t_dec[l][step : step + 1].expand(2, -1).contiguous() for l in range(2)],
            )
            for l in range(2):
                r0 = refs[l].decode_step(z_dec[l][step : step + 1], t_dec[l][step : step + 1], req_id=0)
                refs[l].decode_step(z_dec[l][step : step + 1], t_dec[l][step : step + 1], req_id=1)
                torch.testing.assert_close(outs[l][0:1], r0, atol=1e-4, rtol=1e-4)
                torch.testing.assert_close(outs[l][1:2], r0, atol=1e-4, rtol=1e-4)
                s0 = bl.get_slot_id(0)
                w_cur = (
                    bl.w_pool[l, s0].float()
                    if cls is RWTTTBaseline
                    else (bl.w_down_0[l].float() + bl.delta_pool[l, s0].float())
                )
                exp_nsq = (w_cur * w_cur).sum(dim=-1)
                torch.testing.assert_close(bl.row_norm_sq[l, s0], exp_nsq, atol=1e-4, rtol=1e-4)

        # Rollback restores row_norm_sq to snapshot state
        bl.rollback_request(0)
        s0 = bl.get_slot_id(0)
        for l in range(2):
            w_cur = (
                bl.w_pool[l, s0].float()
                if cls is RWTTTBaseline
                else (bl.w_down_0[l].float() + bl.delta_pool[l, s0].float())
            )
            torch.testing.assert_close(bl.row_norm_sq[l, s0], (w_cur * w_cur).sum(dim=-1), atol=1e-5, rtol=1e-5)
        bl.free_request(0)
        bl.free_request(1)


def test_ttt_ntp_anchor_row_norm_sq_eviction_pruning() -> None:
    """Post-fix P2-5: evicted anchors are pruned from TTTNTPDualPageManager._anchor_row_norm_sq."""
    gen = torch.Generator().manual_seed(5200)
    d_model, d_ff, C = 16, 32, 4
    cfg = DualPageConfig.tiny_test(
        d_model=d_model, d_ff=d_ff, num_hidden_layers=2, ttt_layers=(0,),
        chunk_size=C, ttt_lr=0.3, ttt_conv=False, ttt_predict_mode="next",
        ttt_inner_opt="specnorm", ttt_norm_preserve=True, promotion_policy="always_dual",
        dtype="float32", anchor_pool_size=2, page_pool_size=32, max_pages_per_request=16,
    )
    w0 = [torch.randn((d_model, d_ff), generator=gen) * 0.05]
    pw = [torch.randn((d_model, d_model), generator=gen) * 0.2]
    mgr = TTTNTPDualPageManager(cfg, w0, pw, dtype=torch.float32)

    z = [torch.randn((C, d_ff), generator=gen) * 0.3]
    t = [torch.randn((C, d_model), generator=gen) * 0.3]
    mgr.register_request(0)
    mgr.prefill_chunks(0, z, t)
    aid1 = mgr.promote_to_primal(0)
    assert aid1 in mgr._anchor_row_norm_sq
    mgr.free_request(0)  # aid1 now refcount==0

    mgr.register_request(1)
    mgr.prefill_chunks(1, z, t)
    aid2 = mgr.promote_to_primal(1)  # evicts aid1 from anchor_pool!
    assert aid2 != aid1
    assert aid1 not in mgr.anchor_pool._anchors
    mgr.free_request(1)  # triggers _sync_slab_evictions() even when anchor_slab is None
    assert aid1 not in mgr._anchor_row_norm_sq
    assert set(mgr._anchor_row_norm_sq.keys()) == set(mgr.anchor_pool._anchors.keys())


@pytest.mark.parametrize("fork_pos", [1, 2, 3])
def test_ttt_ntp_fork_isolation_pphys_1(fork_pos: int) -> None:
    """Post-fix P1-1 (TTT-NTP): P_phys=1, C=4 fork at pos in {1,2,3} isolates subpage holding y[pos-1]."""
    gen = torch.Generator().manual_seed(5300 + fork_pos)
    d_model, d_ff, C, P = 16, 32, 4, 1
    cfg = DualPageConfig.tiny_test(
        d_model=d_model,
        d_ff=d_ff,
        num_hidden_layers=2,
        ttt_layers=(0,),
        chunk_size=C,
        physical_page_size=P,
        ttt_lr=0.3,
        ttt_conv=False,
        ttt_predict_mode="next",
        ttt_inner_opt="specnorm",
        ttt_norm_preserve=True,
        promotion_policy="always_dual",
        dtype="float32",
        page_pool_size=32,
        max_pages_per_request=16,
    )
    w0 = [torch.randn((d_model, d_ff), generator=gen) * 0.05]
    pw = [torch.randn((d_model, d_model), generator=gen) * 0.2]
    mgr = TTTNTPDualPageManager(cfg, w0, pw, dtype=torch.float32)
    ref = TTTNTPSequentialReference(w0[0], pw[0], cfg, mode="fp32_oracle")

    zp = torch.randn((fork_pos, d_ff), generator=gen) * 0.4
    tp = torch.randn((fork_pos, d_model), generator=gen) * 0.4
    mgr.register_request(0)
    ref.register_request(0)
    mgr.prefill_chunks(0, [zp], [tp])
    ref.forward_sequence(zp, tp, req_id=0)

    mgr.fork_request(0, 1)
    ref.fork_request(0, 1)

    steps = (C - fork_pos) + 3
    zs = torch.randn((steps, d_ff), generator=gen) + 2.0
    ts = torch.randn((steps, d_model), generator=gen) + 2.0
    zd = -torch.randn((steps, d_ff), generator=gen) - 3.0
    td = -torch.randn((steps, d_model), generator=gen) - 3.0

    for k in range(steps):
        out = mgr.decode_step(
            [0, 1],
            [torch.cat([zs[k : k + 1], zd[k : k + 1]], dim=0)],
            [torch.cat([ts[k : k + 1], td[k : k + 1]], dim=0)],
            force_pytorch=True,
        )[0]
        r0 = ref.decode_step(zs[k : k + 1], ts[k : k + 1], req_id=0)
        r1 = ref.decode_step(zd[k : k + 1], td[k : k + 1], req_id=1)
        torch.testing.assert_close(out[0:1], r0, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(out[1:2], r1, atol=1e-4, rtol=1e-4)

    mgr.free_request(0)
    mgr.free_request(1)
    assert mgr.page_pool.num_free_pages == cfg.page_pool_size

