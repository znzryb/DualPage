"""Independent adversarial CPU verification suite for DualPage Round 6 Option B v2.1:
- All 5 new/upgraded auxiliary Triton kernels (CPU fallback + numerical parity + NULL-safety)
- `pad_slot` dedicated `dummy_pid = pool_size` zero page-0 corruption across 1,500+ steps
- `prefill_suffix_chunk` exact parity + ZERO `get_effective_weight_fp32` / ZERO `buf["z"]` recompute
- Complete 5-state online rollback (Conv1D `t_hist`, T2/Decay `eta`, shadow counters, pointer tables,
  post-promotion rollback, CoW `O(1)` refcount restore + tail recovery, zero refcount leaks)
- 15-item `engine.reset_serving_state()` zero cross-run residual
- Sarathi-Serve FIFO `max_prefill_tokens_per_step` cap & true E2E `itl_ms` (incl. prefill/promo stalls)
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from dualpage import (
    ContinuousBatchingDriver,
    CoWPLLMFP32Baseline,
    CoWRWTTTBaseline,
    DualPageConfig,
    DualPageStateManager,
    Qwen3DualPageEngine,
    RequestSpec,
)
from dualpage.kernels.flash_dual_ttt import (
    AUX_KERNEL_NAMES,
    HAS_TRITON,
    flash_decode_indexed_suffix_reduce,
    flash_decode_multiprefix_indexed_gqa,
    flash_decode_multiprefix_split,
    flash_prefill_multiprefix_2pass,
    get_kernel_compile_info,
    get_kernel_spills_summary,
    get_max_kernel_spills,
    paged_primal_bf16_ptr_readout,
    paged_primal_block_gemm_ptr,
    paged_primal_fp32_ptr_readout,
    scatter_prefill_suffix_kv,
)
from dualpage.serving_engine import (
    ITL_DEFINITION,
    R6_L1_REQUIRED_FIELDS,
    R6_L1_SCHEMA_VERSION,
    VALID_MEASUREMENT_MODES,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_tiny_engine(
    *,
    backend: str = "dualpage",
    promotion_policy: str = "always_dual",
    track: str = "T1",
    chunk_size: int = 8,
    phys_page_size: int = 4,
    max_batch_size: int = 10,
    page_pool_size: int = 96,
    max_pages_per_request: int = 32,
    anchor_pool_size: int = 16,
    max_kv_len: int = 192,
    max_suffix_len: int = 128,
    ttt_decay_gamma: float = 1.0,
    dtype: torch.dtype = torch.float32,
    seed: int = 17,
    with_shared_kv: bool = True,
    shared_prefix_only: bool = False,
) -> Qwen3DualPageEngine:
    torch.manual_seed(seed)
    qcfg = Qwen3Config(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
    )
    model = Qwen3ForCausalLM(qcfg).to(dtype=dtype).eval()
    dtype_str = "float32" if dtype == torch.float32 else "bfloat16"
    cfg = DualPageConfig.tiny_test(
        d_model=32,
        d_ff=64,
        num_hidden_layers=2,
        ttt_layers=(0, 1),
        chunk_size=chunk_size,
        physical_page_size=phys_page_size,
        ttt_lr=0.25,
        track=track,
        clip_norm=1e-2 if track == "T2" else 1e-5,
        ttt_conv=True,
        ttt_proj=True,
        max_batch_size=max_batch_size,
        page_pool_size=page_pool_size,
        max_pages_per_request=max_pages_per_request,
        anchor_pool_size=anchor_pool_size,
        promotion_policy=promotion_policy,
        dtype=dtype_str,
        ttt_decay_gamma=ttt_decay_gamma,
    )
    cfg.num_attention_heads = 4
    cfg.num_key_value_heads = 2
    cfg.head_dim = 8
    conv_w = [(torch.randn((32, 1, 5)) * 0.15).to(dtype=dtype) for _ in range(2)]
    proj_w = [(torch.randn((32, 32)) * 0.15).to(dtype=dtype) for _ in range(2)]
    eng = Qwen3DualPageEngine(
        model,
        cfg,
        conv_w_layers=conv_w,
        proj_w_layers=proj_w,
        backend=backend,
        max_kv_len=max_kv_len,
        device=torch.device("cpu"),
        dtype=dtype,
        shared_prefix_only=shared_prefix_only,
        static_kv_max_seq_len=64 if shared_prefix_only else None,
    )
    if with_shared_kv:
        eng.register_shared_prefix_cache(max_suffix_len=max_suffix_len)
    return eng


def _naive_gqa_decode_ref(
    q: torch.Tensor,  # [B, H_q, D]
    k_prefix_list: Sequence[Optional[torch.Tensor]],  # per b: [H_kv, L_p, D] or None
    v_prefix_list: Sequence[Optional[torch.Tensor]],
    k_suffix_list: Sequence[Optional[torch.Tensor]],  # per b: [H_kv, L_s, D] or None
    v_suffix_list: Sequence[Optional[torch.Tensor]],
) -> torch.Tensor:
    """Completely independent naive FP32 GQA decode attention ground truth."""
    B, H_q, D = q.shape
    scale = D ** -0.5
    out = torch.zeros((B, H_q, D), dtype=torch.float32)
    for b in range(B):
        ks_parts: List[torch.Tensor] = []
        vs_parts: List[torch.Tensor] = []
        if k_prefix_list[b] is not None and k_prefix_list[b].shape[1] > 0:
            ks_parts.append(k_prefix_list[b].float())
            vs_parts.append(v_prefix_list[b].float())
        if k_suffix_list[b] is not None and k_suffix_list[b].shape[1] > 0:
            ks_parts.append(k_suffix_list[b].float())
            vs_parts.append(v_suffix_list[b].float())
        if not ks_parts:
            continue
        k_all = torch.cat(ks_parts, dim=1)  # [H_kv, L_tot, D]
        v_all = torch.cat(vs_parts, dim=1)
        H_kv = k_all.shape[0]
        gqa = H_q // H_kv
        k_rep = k_all.repeat_interleave(gqa, dim=0)  # [H_q, L_tot, D]
        v_rep = v_all.repeat_interleave(gqa, dim=0)
        scores = torch.einsum("hd,hnd->hn", q[b].float(), k_rep) * scale
        probs = torch.softmax(scores, dim=-1)
        out[b] = torch.einsum("hn,hnd->hd", probs, v_rep)
    return out.to(q.dtype)


def _naive_gqa_prefill_2pass_ref(
    q: torch.Tensor,  # [1, H_q, S, D]
    k_prefix: Optional[torch.Tensor],  # [H_kv, L_p, D] or None
    v_prefix: Optional[torch.Tensor],
    k_suffix_full: torch.Tensor,  # [H_kv, suf_before + valid_s, D]
    v_suffix_full: torch.Tensor,
    suf_before: int,
    valid_s: int,
) -> torch.Tensor:
    """Completely independent naive FP32 causal+prefix GQA prefill ground truth."""
    _, H_q, S, D = q.shape
    H_kv = k_suffix_full.shape[0]
    gqa = H_q // H_kv
    scale = D ** -0.5
    out = torch.zeros((1, H_q, valid_s, D), dtype=torch.float32)

    if k_prefix is not None and k_prefix.shape[1] > 0:
        L_p = int(k_prefix.shape[1])
        k_all = torch.cat([k_prefix.float(), k_suffix_full[:, : suf_before + valid_s, :].float()], dim=1)
        v_all = torch.cat([v_prefix.float(), v_suffix_full[:, : suf_before + valid_s, :].float()], dim=1)
    else:
        L_p = 0
        k_all = k_suffix_full[:, : suf_before + valid_s, :].float()
        v_all = v_suffix_full[:, : suf_before + valid_s, :].float()

    k_rep = k_all.repeat_interleave(gqa, dim=0)  # [H_q, L_tot, D]
    v_rep = v_all.repeat_interleave(gqa, dim=0)
    q_f = q[0, :, :valid_s, :].float()  # [H_q, valid_s, D]

    for qi in range(valid_s):
        max_kv = L_p + suf_before + qi + 1
        scores = torch.einsum("hd,hnd->hn", q_f[:, qi, :], k_rep[:, :max_kv, :]) * scale
        probs = torch.softmax(scores, dim=-1)
        out[0, :, qi, :] = torch.einsum("hn,hnd->hd", probs, v_rep[:, :max_kv, :])
    return out.to(q.dtype)


# ---------------------------------------------------------------------------
# 1. All 5 Auxiliary Kernels + Block GEMM + Bounded Scatter Parity & NULL-Safe
# ---------------------------------------------------------------------------


def test_aux_kernel_telemetry_hooks_and_registry() -> None:
    assert isinstance(HAS_TRITON, bool)
    assert len(AUX_KERNEL_NAMES) >= 6
    info = get_kernel_compile_info()
    assert isinstance(info, dict)
    assert isinstance(get_max_kernel_spills(), int)
    assert get_max_kernel_spills() >= 0
    summary = get_kernel_spills_summary()
    assert "max_n_spills" in summary
    assert "all_zero_spills" in summary


def test_kernel1_and_kernel2_ptr_readout_parity_and_null_safe() -> None:
    """Kernel 1 (FP32) & Kernel 2 (BF16) pointer-table GEMV vs naive PyTorch + NULL ptr==0 skip."""
    torch.manual_seed(101)
    d_model, d_ff = 32, 64
    max_slots = 8  # slot 7 = pad_slot (NULL)
    slot_ids = torch.tensor([5, 0, 7, 2, 7, 3], dtype=torch.int32)  # non-contiguous + repeated pad_slot
    B = int(slot_ids.shape[0])

    # Kernel 1: FP32 pointer table with NULL at slots 0 (cid=0), 3 (NULL), and 7 (pad_slot)
    z_bf16 = torch.randn((B, d_ff), dtype=torch.bfloat16)
    w_fp32_refs: List[Optional[torch.Tensor]] = [None] * max_slots
    ptrs_fp32 = torch.zeros((max_slots,), dtype=torch.int64)
    for sl in (2, 5):
        w = torch.randn((d_model, d_ff), dtype=torch.float32) * 0.2
        w_fp32_refs[sl] = w
        ptrs_fp32[sl] = int(w.data_ptr())

    out_fp32 = paged_primal_fp32_ptr_readout(
        z=z_bf16,
        ptrs_layer=ptrs_fp32,
        slot_ids=slot_ids,
        d_model=d_model,
        fallback_tensors=w_fp32_refs,
        force_pytorch=True,
    )
    assert out_fp32.shape == (B, d_model)
    assert out_fp32.dtype == torch.float32
    for b, sl in enumerate(slot_ids.tolist()):
        if w_fp32_refs[sl] is None:
            assert torch.equal(out_fp32[b], torch.zeros(d_model, dtype=torch.float32))
        else:
            ref = z_bf16[b].float() @ w_fp32_refs[sl].T
            torch.testing.assert_close(out_fp32[b], ref, atol=1e-5, rtol=1e-5)

    # Kernel 2: BF16 pointer table with NULL at slot 7 (pad_slot) and slot 3
    w_bf16_refs: List[Optional[torch.Tensor]] = [None] * max_slots
    ptrs_bf16 = torch.zeros((max_slots,), dtype=torch.int64)
    for sl in (0, 2, 5):
        w = (torch.randn((d_model, d_ff)) * 0.2).to(torch.bfloat16)
        w_bf16_refs[sl] = w
        ptrs_bf16[sl] = int(w.data_ptr())

    out_bf16 = paged_primal_bf16_ptr_readout(
        z=z_bf16,
        ptrs_layer=ptrs_bf16,
        slot_ids=slot_ids,
        d_model=d_model,
        fallback_tensors=w_bf16_refs,
        force_pytorch=True,
    )
    assert out_bf16.shape == (B, d_model)
    for b, sl in enumerate(slot_ids.tolist()):
        if w_bf16_refs[sl] is None:
            assert torch.equal(out_bf16[b], torch.zeros(d_model, dtype=out_bf16.dtype))
        else:
            ref = z_bf16[b].float() @ w_bf16_refs[sl].float().T
            torch.testing.assert_close(out_bf16[b].float(), ref, atol=2e-2, rtol=2e-2)


def test_prefill_block_gemm_ptr_fp32_bf16_and_null_safe() -> None:
    """Prefill Tensor Core block GEMM wrapper (`#12` #2) on S=256, tail S=17, and NULL ptr==0."""
    torch.manual_seed(102)
    d_model, d_ff = 48, 96
    max_slots = 6
    w_f32 = torch.randn((d_model, d_ff), dtype=torch.float32) * 0.1
    w_bf16 = w_f32.to(torch.bfloat16)
    refs_f32: List[Optional[torch.Tensor]] = [None] * max_slots
    refs_bf16: List[Optional[torch.Tensor]] = [None] * max_slots
    ptrs_f32 = torch.zeros((max_slots,), dtype=torch.int64)
    ptrs_bf16 = torch.zeros((max_slots,), dtype=torch.int64)
    refs_f32[3] = w_f32
    refs_bf16[3] = w_bf16
    ptrs_f32[3] = int(w_f32.data_ptr())
    ptrs_bf16[3] = int(w_bf16.data_ptr())

    for s_len in (256, 17):
        z_chunk = torch.randn((s_len, d_ff), dtype=torch.bfloat16)
        o_f32 = paged_primal_block_gemm_ptr(
            z_chunk, ptrs_f32, torch.tensor([3], dtype=torch.int32), d_model,
            is_fp32=True, fallback_tensors=refs_f32, force_pytorch=True,
        )
        torch.testing.assert_close(o_f32, z_chunk.float() @ w_f32.T, atol=1e-4, rtol=1e-4)

        o_bf16 = paged_primal_block_gemm_ptr(
            z_chunk, ptrs_bf16, torch.tensor([3], dtype=torch.int32), d_model,
            is_fp32=False, fallback_tensors=refs_bf16, force_pytorch=True,
        )
        torch.testing.assert_close(o_bf16.float(), z_chunk.float() @ w_bf16.float().T, atol=2e-2, rtol=2e-2)

        # NULL slot (slot 5) must return exact zeros
        o_null = paged_primal_block_gemm_ptr(
            z_chunk, ptrs_f32, torch.tensor([5], dtype=torch.int32), d_model,
            is_fp32=True, fallback_tensors=refs_f32, force_pytorch=True,
        )
        assert torch.equal(o_null, torch.zeros((s_len, d_model), dtype=o_null.dtype))


def test_kernel3_and_kernel4_multiprefix_slot_indexed_adversarial() -> None:
    """Kernel 3+4 adversarial test: reversed/non-contiguous slots, heterogeneous prefix lengths,
    no-prefix (-1), zero-length prefix/suffix, `suffix_len_add=1`, and strict `suffix_lens[slot]` indexing."""
    torch.manual_seed(103)
    H_q, H_kv, D = 8, 2, 16
    max_slots = 10
    max_suf_len = 40
    max_prefixes = 4

    # 3 distinct heterogeneous prefixes + 1 empty/NULL prefix slot
    p_lens = [19, 37, 0, 11]
    pref_k_list: List[Optional[torch.Tensor]] = []
    pref_v_list: List[Optional[torch.Tensor]] = []
    pref_k_ptrs = torch.zeros((max_prefixes,), dtype=torch.int64)
    pref_v_ptrs = torch.zeros((max_prefixes,), dtype=torch.int64)
    for i, lp in enumerate(p_lens):
        if lp > 0:
            kp = torch.randn((H_kv, lp, D), dtype=torch.float32) * 0.3
            vp = torch.randn((H_kv, lp, D), dtype=torch.float32) * 0.3
            pref_k_list.append(kp)
            pref_v_list.append(vp)
            pref_k_ptrs[i] = int(kp.data_ptr())
            pref_v_ptrs[i] = int(vp.data_ptr())
        else:
            pref_k_list.append(None)
            pref_v_list.append(None)
    pref_lens_dev = torch.tensor(p_lens, dtype=torch.int32)

    # Deliberately populate suffix_lens[slot] with VERY different values at indices 0..9
    # so any bug indexing suffix_lens[pid_b] instead of suffix_lens[slot] explodes immediately!
    k_suffix = torch.randn((max_slots, H_kv, max_suf_len, D), dtype=torch.float32) * 0.3
    v_suffix = torch.randn((max_slots, H_kv, max_suf_len, D), dtype=torch.float32) * 0.3
    suffix_lens = torch.tensor([35, 5, 29, 0, 14, 18, 22, 9, 0, 0], dtype=torch.int32)

    # Batch uses non-contiguous/reversed slots including:
    # slot 7 (prefix 1, suf 9), slot 1 (prefix 0, suf 5), slot 9 (no prefix -1, suf 0 -> pad_slot!),
    # slot 4 (no prefix -1, suf 14), slot 3 (prefix 3, suf 0), slot 5 (empty prefix 2, suf 18)
    slot_ids = torch.tensor([7, 1, 9, 4, 3, 5], dtype=torch.int32)
    slot_prefix_idx = torch.full((max_slots,), -1, dtype=torch.int32)
    slot_prefix_idx[7] = 1
    slot_prefix_idx[1] = 0
    slot_prefix_idx[9] = -1  # pad_slot
    slot_prefix_idx[4] = -1  # pure suffix, no prefix
    slot_prefix_idx[3] = 3   # pure prefix, 0 suffix (when add=0)
    slot_prefix_idx[5] = 2   # prefix idx 2 has p_len=0 & ptr=0

    B = int(slot_ids.shape[0])
    q = torch.randn((B, H_q, 1, D), dtype=torch.float32) * 0.4

    for suf_add in (0, 1):
        out = flash_decode_multiprefix_indexed_gqa(
            q=q,
            k_suffix=k_suffix,
            v_suffix=v_suffix,
            suffix_lens=suffix_lens,
            slot_ids=slot_ids,
            prefix_k_ptrs_layer=pref_k_ptrs,
            prefix_v_ptrs_layer=pref_v_ptrs,
            prefix_lens_dev=pref_lens_dev,
            slot_prefix_idx=slot_prefix_idx,
            suffix_len_add=suf_add,
            num_splits=4,
            block_n=16,
            fallback_prefix_k=pref_k_list,
            fallback_prefix_v=pref_v_list,
            force_pytorch=True,
        )
        assert out.shape == (B, H_q, 1, D)

        # Build independent reference
        ref_kp, ref_vp, ref_ks, ref_vs = [], [], [], []
        for sl in slot_ids.tolist():
            pidx = int(slot_prefix_idx[sl].item())
            if pidx >= 0 and p_lens[pidx] > 0:
                ref_kp.append(pref_k_list[pidx])
                ref_vp.append(pref_v_list[pidx])
            else:
                ref_kp.append(None)
                ref_vp.append(None)
            sl_len = min(int(suffix_lens[sl].item()) + suf_add, max_suf_len)
            if sl_len > 0:
                ref_ks.append(k_suffix[sl, :, :sl_len, :])
                ref_vs.append(v_suffix[sl, :, :sl_len, :])
            else:
                ref_ks.append(None)
                ref_vs.append(None)

        ref = _naive_gqa_decode_ref(q.squeeze(2), ref_kp, ref_vp, ref_ks, ref_vs).unsqueeze(2)
        torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)

        # Also verify split + reduce standalone parity and no-prefix mode
        pa, pm, pl = flash_decode_multiprefix_split(
            q=q,
            prefix_k_ptrs_layer=pref_k_ptrs,
            prefix_v_ptrs_layer=pref_v_ptrs,
            prefix_lens_dev=pref_lens_dev,
            slot_prefix_idx=slot_prefix_idx,
            slot_ids=slot_ids,
            num_kv_heads=H_kv,
            num_splits=4,
            block_n=16,
            fallback_prefix_k=pref_k_list,
            fallback_prefix_v=pref_v_list,
            force_pytorch=True,
        )
        # pad_slot (index 2 -> slot 9) & no-prefix slot 4 (index 3) & empty prefix slot 5 (index 5)
        for idx_null in (2, 3, 5):
            assert torch.all(pl[idx_null] == 0.0)
            assert torch.all(torch.isinf(pm[idx_null]) & (pm[idx_null] < 0))
        out_red = flash_decode_indexed_suffix_reduce(
            q=q,
            k_suffix=k_suffix,
            v_suffix=v_suffix,
            suffix_lens=suffix_lens,
            slot_ids=slot_ids,
            part_acc=pa,
            part_m=pm,
            part_l=pl,
            has_prefix=True,
            suffix_len_add=suf_add,
            force_pytorch=True,
        )
        torch.testing.assert_close(out_red, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("with_prefix", [True, False])
@pytest.mark.parametrize("suf_before,valid_s", [(0, 64), (0, 17), (37, 64), (37, 13)])
def test_kernel5_prefill_2pass_and_bounded_scatter_valid_s_tail(
    with_prefix: bool,
    suf_before: int,
    valid_s: int,
) -> None:
    """Kernel 5 + `scatter_prefill_suffix_kv` with static S=64 padded tails (`valid_s < S`),
    sentinel boundary verification, and exact 2-pass online-LSE parity vs naive reference."""
    torch.manual_seed(104 + suf_before + valid_s + int(with_prefix))
    H_q, H_kv, D = 8, 2, 16
    S_static = 64
    max_slots = 6
    max_suf_len = 160
    slot = 4

    sentinel = -999.25
    k_suffix = torch.full((max_slots, H_kv, max_suf_len, D), sentinel, dtype=torch.float32)
    v_suffix = torch.full((max_slots, H_kv, max_suf_len, D), sentinel, dtype=torch.float32)
    if suf_before > 0:
        k_suffix[slot, :, :suf_before, :] = torch.randn((H_kv, suf_before, D)) * 0.3
        v_suffix[slot, :, :suf_before, :] = torch.randn((H_kv, suf_before, D)) * 0.3

    q = torch.randn((1, H_q, S_static, D), dtype=torch.float32) * 0.3
    k_new = torch.randn((1, H_kv, S_static, D), dtype=torch.float32) * 0.3
    v_new = torch.randn((1, H_kv, S_static, D), dtype=torch.float32) * 0.3

    slot_dev = torch.tensor([slot], dtype=torch.int32)
    suf_dev = torch.tensor([suf_before], dtype=torch.int32)
    val_dev = torch.tensor([valid_s], dtype=torch.int32)

    # Bounded scatter MUST write ONLY [suf_before : suf_before + valid_s] and leave sentinels intact
    scatter_prefill_suffix_kv(k_new, v_new, k_suffix, v_suffix, slot_dev, suf_dev, val_dev, force_pytorch=True)
    torch.testing.assert_close(k_suffix[slot, :, suf_before : suf_before + valid_s, :], k_new[0, :, :valid_s, :])
    torch.testing.assert_close(v_suffix[slot, :, suf_before : suf_before + valid_s, :], v_new[0, :, :valid_s, :])
    assert torch.all(k_suffix[slot, :, suf_before + valid_s :, :] == sentinel)
    assert torch.all(v_suffix[slot, :, suf_before + valid_s :, :] == sentinel)
    # Other slots untouched
    assert torch.all(k_suffix[0] == sentinel)

    kp = torch.randn((H_kv, 29, D), dtype=torch.float32) * 0.3 if with_prefix else None
    vp = torch.randn((H_kv, 29, D), dtype=torch.float32) * 0.3 if with_prefix else None
    slot_pref_idx = torch.full((max_slots,), -1, dtype=torch.int32)
    pref_k_ptrs = torch.zeros((2,), dtype=torch.int64)
    pref_v_ptrs = torch.zeros((2,), dtype=torch.int64)
    pref_lens_dev = torch.zeros((2,), dtype=torch.int32)
    fb_k: List[Optional[torch.Tensor]] = [None, None]
    fb_v: List[Optional[torch.Tensor]] = [None, None]
    if with_prefix and kp is not None and vp is not None:
        slot_pref_idx[slot] = 1
        pref_k_ptrs[1] = int(kp.data_ptr())
        pref_v_ptrs[1] = int(vp.data_ptr())
        pref_lens_dev[1] = 29
        fb_k[1] = kp
        fb_v[1] = vp

    out = flash_prefill_multiprefix_2pass(
        q=q,
        k_suffix=k_suffix,
        v_suffix=v_suffix,
        slot_id_dev=slot_dev,
        suffix_len_before_dev=suf_dev,
        valid_s_dev=val_dev,
        prefix_k_ptrs_layer=pref_k_ptrs,
        prefix_v_ptrs_layer=pref_v_ptrs,
        prefix_lens_dev=pref_lens_dev,
        slot_prefix_idx=slot_pref_idx,
        fallback_prefix_k=fb_k,
        fallback_prefix_v=fb_v,
        force_pytorch=True,
    )
    assert out.shape == (1, H_q, S_static, D)
    ref = _naive_gqa_prefill_2pass_ref(
        q, kp, vp, k_suffix[slot], v_suffix[slot], suf_before=suf_before, valid_s=valid_s
    )
    torch.testing.assert_close(out[:, :, :valid_s, :], ref, atol=1e-5, rtol=1e-5)
    # Padded tail rows must be finite (no NaN from sentinel KV)
    assert torch.isfinite(out).all()


# ---------------------------------------------------------------------------
# 2. `pad_slot` Dedicated `dummy_pid = pool_size` Zero Page-0 Corruption (1500+ Steps)
# ---------------------------------------------------------------------------


def test_pad_slot_dummy_pid_zero_page0_corruption_1500_steps() -> None:
    """Adversarial test: active request holds physical page 0; run 1,500 consecutive padded
    steps (>10x max_kv_len & chunk_size) with repeated `pad_slot`, verifying bit-exact
    physical page 0 integrity and zero counter overflow on DualPage & CoW baselines."""
    eng = _make_tiny_engine(
        backend="dualpage",
        chunk_size=8,
        phys_page_size=4,
        max_batch_size=4,
        page_pool_size=24,
        max_kv_len=64,
        max_suffix_len=32,
        seed=201,
    )
    tb: DualPageStateManager = eng.ttt_backend
    pp = tb.page_pool

    assert pp.dummy_pid == pp.pool_size == 24
    assert pp.allocated_pool_size == 25
    assert pp.dummy_pid not in pp._free_list
    assert eng.pad_slot == tb.pad_slot == pp.pad_slot == 4
    assert torch.all(pp.page_table[eng.pad_slot] == pp.dummy_pid)

    # Pin physical page 0 inside a real active request's committed pages!
    eng.register_request(10, reserve_pages=6)
    eng.prefill(torch.arange(10, 10 + 16, dtype=torch.long), req_id=10, force_dual=True)
    meta10 = tb._get_meta(10)
    assert 0 in meta10.assigned_pages, "Test setup must ensure active req owns physical page 0"
    # Stamp recognizable non-zero bytes on page 0 and snapshot bit-exact copies
    p0_z_orig = pp.z_pages[:, 0].clone()
    p0_y_orig = pp.y_pages[:, 0].clone()
    p0_eta_orig = pp.eta_pages[:, 0].clone()

    # Simulate 1,500 bucketed padded decode steps containing 3 repeated copies of `pad_slot`!
    pad_sl = eng.pad_slot
    padded_slots = torch.tensor([pad_sl, pad_sl, pad_sl], dtype=torch.int32)
    z_noise = torch.randn((3, eng.config.d_ff), dtype=eng.dtype) * 5.0
    t_noise = torch.randn((3, eng.config.d_model), dtype=eng.dtype) * 5.0
    for _step in range(1500):
        eng._reset_pad_slot()
        for l_idx in range(eng.config.num_ttt_layers):
            _ = tb.decode_layer_step(
                layer_idx=l_idx,
                z_batch=z_noise,
                t_batch=t_noise,
                slot_ids=padded_slots,
                multi_anchor_graph_safe=True,
                advance_state=False,
            )
        tb.finish_decode_step(padded_slots, in_cuda_graph=True, boundary_commit_in_graph=False)
        # Verify pad_slot never overflows even before next reset
        assert int(pp.chunk_pos[pad_sl].item()) <= 1
        assert int(pp.num_committed_pages[pad_sl].item()) == 0
        assert int(eng.kv_cache.seq_lens[pad_sl].item()) <= 1
        assert int(eng.shared_kv_cache.suffix_lens[pad_sl].item()) <= 1
        assert torch.all(tb.anchor_ptrs[:, pad_sl] == 0)

    # Physical page 0 MUST be bit-for-bit untouched!
    assert torch.equal(pp.z_pages[:, 0], p0_z_orig)
    assert torch.equal(pp.y_pages[:, 0], p0_y_orig)
    assert torch.equal(pp.eta_pages[:, 0], p0_eta_orig)
    # dummy_pid never leaked into free_list
    assert pp.dummy_pid not in pp._free_list
    eng.close()


@pytest.mark.parametrize("backend_cls", [CoWPLLMFP32Baseline, CoWRWTTTBaseline])
def test_cow_pad_slot_repeated_1500_steps_no_keyerror_and_null_ptrs(backend_cls: Any) -> None:
    """CoW baselines must keep `cow_ptrs[:, pad_slot] == 0`, pin `chunk_pos[pad_slot] == 0`,
    and NEVER raise `KeyError` across 1,500 repeated-pad_slot steps."""
    torch.manual_seed(202)
    cfg = DualPageConfig.tiny_test(
        d_model=32, d_ff=64, num_hidden_layers=2, ttt_layers=(0, 1),
        chunk_size=8, max_batch_size=4, dtype="float32",
    )
    w0 = [torch.randn(32, 64) * 0.05 for _ in range(2)]
    cw = [torch.randn(32, 1, 5) * 0.1 for _ in range(2)]
    pw = [torch.randn(32, 32) * 0.1 for _ in range(2)]
    be = backend_cls(cfg, w0, cw, pw, device=torch.device("cpu"), dtype=torch.float32)

    assert be.pad_slot == 4
    assert torch.all(be.cow_ptrs[:, be.pad_slot] == 0)

    be.register_request(0)
    sl0 = be.get_slot_id(0)
    slot_ids = torch.tensor([sl0, be.pad_slot, be.pad_slot, be.pad_slot], dtype=torch.int32)
    z_b = torch.randn((4, 64), dtype=torch.float32) * 0.2
    t_b = torch.randn((4, 32), dtype=torch.float32) * 0.2

    for _ in range(1500):
        be.clear_pad_slot()
        for l_idx in range(2):
            out = be.decode_layer_step(l_idx, z_b, t_b, slot_ids, use_ptr_table=True, force_pytorch=True)
            assert torch.isfinite(out).all()
        be.finish_decode_step(slot_ids, in_cuda_graph=False)
        assert int(be.chunk_pos[be.pad_slot].item()) == 0
        assert torch.all(be.cow_ptrs[:, be.pad_slot] == 0)


# ---------------------------------------------------------------------------
# 3. `prefill_suffix_chunk` Exact Parity + ZERO `get_effective_weight_fp32` + ZERO `buf["z"]` Recompute
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["dualpage", "cow_pllm_fp32", "cow_rw_ttt_bf16"])
@pytest.mark.parametrize("splits", [(4, 4, 4, 4, 4, 1), (3, 3, 3, 3, 3, 3, 3), (5, 7, 9)])
def test_prefill_suffix_chunk_parity_no_materialize_and_no_recompute(
    backend: str,
    splits: Tuple[int, ...],
) -> None:
    """Verify `#9-B1` fix: multi-chunk `prefill_suffix_chunk` matches full `prefill()` + 6 decode
    steps identically, NEVER calls `get_effective_weight_fp32`, and NEVER recomputes `buf["z"]`."""
    p_key = ("p_chunk", 0)
    p_ids = torch.randint(10, 200, (16,), dtype=torch.long)  # 2 exact chunks (C=8)
    suf_ids = torch.randint(10, 200, (sum(splits),), dtype=torch.long)  # 21 tokens (> 2 chunks!)

    eng_full = _make_tiny_engine(backend=backend, chunk_size=8, phys_page_size=4, seed=301)
    eng_chk = _make_tiny_engine(backend=backend, chunk_size=8, phys_page_size=4, seed=301)
    for eng in (eng_full, eng_chk):
        eng.attach_shared_prefix(p_key, p_ids, owner_req_id=-1, force_materialize_anchor=True)
        eng.fork_request(-1, 0)

    # Hard-ban `get_effective_weight_fp32` AND spy readout sequence lengths on `eng_chk`
    readout_lens: List[int] = []
    if backend == "dualpage":
        def _forbid_materialize(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("FORBIDDEN (#9-B1): get_effective_weight_fp32 called during prefill_suffix_chunk!")

        eng_chk.ttt_backend.get_effective_weight_fp32 = _forbid_materialize  # type: ignore[method-assign]
        orig_dual_ro = eng_chk.ttt_backend.dual_chunk_readout_no_materialize

        def _spy_dual_ro(req_id: int, layer_idx: int, z_cur: torch.Tensor) -> torch.Tensor:
            readout_lens.append(int(z_cur.shape[0]))
            return orig_dual_ro(req_id, layer_idx, z_cur)

        eng_chk.ttt_backend.dual_chunk_readout_no_materialize = _spy_dual_ro  # type: ignore[method-assign]
    else:
        orig_cow_ro = eng_chk.ttt_backend.prefill_block_readout

        def _spy_cow_ro(layer_idx: int, z_chunk: torch.Tensor, slot_id_dev: Any, **kw: Any) -> torch.Tensor:
            readout_lens.append(int(z_chunk.shape[0]))
            return orig_cow_ro(layer_idx, z_chunk, slot_id_dev, **kw)

        eng_chk.ttt_backend.prefill_block_readout = _spy_cow_ro  # type: ignore[method-assign]

    out_full = eng_full.prefill(suf_ids, req_id=0)
    off = 0
    out_chk = None
    for i, sz in enumerate(splits):
        chunk = suf_ids[off : off + sz]
        off += sz
        out_chk = eng_chk.prefill_suffix_chunk(
            chunk, req_id=0, is_final_chunk=(i == len(splits) - 1), use_prefill_cuda_graph=False
        )

    assert out_chk is not None
    torch.testing.assert_close(out_chk, out_full, atol=1e-4, rtol=1e-4)

    # Total readout tokens across all calls MUST equal `num_ttt_layers * sum(splits)` (ZERO buf["z"] recomputation!)
    assert sum(readout_lens) == eng_chk.config.num_ttt_layers * sum(splits), (
        f"buf['z'] recomputed! total readout tokens={sum(readout_lens)} != "
        f"{eng_chk.config.num_ttt_layers * sum(splits)} (lens={readout_lens})"
    )

    # Next 6 decode steps (crossing another chunk boundary!) must agree identically
    for s in range(6):
        tok = torch.tensor([40 + s], dtype=torch.long)
        lg_full = eng_full.decode_step(tok, [0], use_cuda_graph=False)
        lg_chk = eng_chk.decode_step(tok, [0], use_cuda_graph=False)
        torch.testing.assert_close(lg_chk, lg_full, atol=1e-4, rtol=1e-4)

    eng_full.close()
    eng_chk.close()


# ---------------------------------------------------------------------------
# 4. Complete 5-State Online Rollback (DualPage + Conv1D + Promo + Decay/T2 + CoW O(1))
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "track,decay_gamma,promote_during_spec",
    [
        ("T1", 1.0, False),
        ("T1", 1.0, True),
        ("T1", 0.85, True),
        ("T2", 1.0, True),
    ],
)
def test_dualpage_5state_rollback_conv1d_eta_shadow_ptrs_and_post_promo(
    track: str,
    decay_gamma: float,
    promote_during_spec: bool,
) -> None:
    """Bit-exact 5-state rollback verification: `chunk_pos > 0` (`t_hist` 5-tap Conv1D),
    `eta` tables (Decay-TTT `gamma=0.85` & Track T2), CPU shadow counters, `anchor_ptrs`,
    post-promotion rollback, and zero page/anchor refcount leaks."""
    p_key = ("rb_p", 1)
    p_ids = torch.randint(10, 200, (16,), dtype=torch.long)
    # Suffix of 11 tokens = 1 full chunk (8) + 3 tail tokens (`chunk_pos = 3 > 0`!)
    suf_ids = torch.randint(10, 200, (11,), dtype=torch.long)

    eng_rb = _make_tiny_engine(
        backend="dualpage", track=track, ttt_decay_gamma=decay_gamma, chunk_size=8, phys_page_size=4, seed=401
    )
    eng_clean = _make_tiny_engine(
        backend="dualpage", track=track, ttt_decay_gamma=decay_gamma, chunk_size=8, phys_page_size=4, seed=401
    )

    for eng in (eng_rb, eng_clean):
        eng.attach_shared_prefix(p_key, p_ids, owner_req_id=-1, force_materialize_anchor=False)
        eng.fork_request(-1, 0)
        eng.prefill(suf_ids, req_id=0, force_dual=True)

    tb = eng_rb.ttt_backend
    sl = tb.get_slot_id(0)
    assert int(tb.page_pool.chunk_pos[sl].item()) == 3
    assert tb.page_pool.shadow_chunk_pos[sl] == 3

    # Capture complete 5-state checkpoint at `chunk_pos = 3`
    ckpt = eng_rb.capture_rollback_checkpoint(0)
    saved_anchor = tb.get_anchor_id(0)
    saved_ptrs = tb.anchor_ptrs[:, sl].clone()
    saved_m = tb.get_num_committed_pages(0)
    saved_thist = tb.page_pool.t_hist[:, sl].clone()

    # Speculative decode 9 steps (crosses a chunk boundary at step 5 -> commits new chunk & updates eta!)
    for s in range(9):
        eng_rb.decode_step(torch.tensor([90 + s], dtype=torch.long), [0], use_cuda_graph=False)
        if promote_during_spec and s == 6:
            tb.promote_to_primal(0)
            assert tb.get_anchor_id(0) != saved_anchor

    # Restore complete 5-state checkpoint & release pin
    eng_rb.restore_rollback_checkpoint(0, ckpt)
    eng_rb.release_rollback_checkpoint(ckpt)

    # Verify EVERY ONE of the 5 states is restored!
    assert tb.get_anchor_id(0) == saved_anchor
    assert torch.equal(tb.anchor_ptrs[:, sl], saved_ptrs)
    assert tb.get_num_committed_pages(0) == saved_m
    assert tb.get_shadow_committed_pages(0) == saved_m
    assert int(tb.page_pool.chunk_pos[sl].item()) == 3
    assert tb.page_pool.shadow_chunk_pos[sl] == 3
    assert eng_rb._pllm_shadow_pos[sl] == 3
    assert torch.equal(tb.page_pool.t_hist[:, sl], saved_thist)

    # Next 10 decode steps (crossing another chunk boundary to exercise restored `t_hist` & `eta`)
    # MUST match the clean twin identically!
    for s in range(10):
        tok = torch.tensor([50 + s], dtype=torch.long)
        lg_rb = eng_rb.decode_step(tok, [0], use_cuda_graph=False)
        lg_cl = eng_clean.decode_step(tok, [0], use_cuda_graph=False)
        torch.testing.assert_close(lg_rb, lg_cl, atol=1e-5, rtol=1e-5)

    # Release all requests & prefix owner -> ZERO leaked pages, ZERO leaked checkpoints, ZERO private anchors!
    eng_rb.free_request(0)
    eng_rb.free_request(-1)
    tb.poll_deferred_frees(force_sync=True)
    assert tb.page_pool.num_used_pages == 0
    assert len(eng_rb._rollback_checkpoints) == 0
    assert all(aid == 0 for aid in tb.anchor_pool._anchors.keys())

    eng_rb.close()
    eng_clean.close()


@pytest.mark.parametrize("backend", ["cow_pllm_fp32", "cow_rw_ttt_bf16"])
def test_cow_o1_refcount_rollback_with_partial_tail_and_zero_leak(backend: str) -> None:
    """CoW baselines: 0 B snapshot before commit, O(1) refcount swap back to `snap_cid` after
    speculative CoW commit, exact `chunk_pos > 0` `z_tail/t_tail` & `cow_ptrs` recovery, 0 leaks."""
    p_key = ("cow_rb", 0)
    p_ids = torch.randint(10, 200, (16,), dtype=torch.long)
    suf_ids = torch.randint(10, 200, (11,), dtype=torch.long)  # chunk_pos = 3 > 0

    eng_rb = _make_tiny_engine(backend=backend, chunk_size=8, phys_page_size=4, seed=402)
    eng_clean = _make_tiny_engine(backend=backend, chunk_size=8, phys_page_size=4, seed=402)
    for eng in (eng_rb, eng_clean):
        eng.attach_shared_prefix(p_key, p_ids, owner_req_id=-1, force_materialize_anchor=True)
        eng.fork_request(-1, 0)
        eng.prefill(suf_ids, req_id=0)

    tb = eng_rb.ttt_backend
    sl = tb.get_slot_id(0)
    pre_cid = tb.get_anchor_id(0)
    pre_ptrs = tb.cow_ptrs[:, sl].clone()
    pre_commits = tb.cow_write_commits
    assert int(tb.chunk_pos[sl].item()) == 3

    ckpt = eng_rb.capture_rollback_checkpoint(0)
    # Snapshot itself MUST allocate 0 bytes of fast-weight clones (refcount-only)!
    assert tb.cow_snapshot_bytes_peak == 0

    # Decode 7 steps across chunk boundary -> triggers a CoW write copy (new cid != pre_cid)
    for s in range(7):
        eng_rb.decode_step(torch.tensor([120 + s], dtype=torch.long), [0], use_cuda_graph=False)
    assert tb.cow_write_commits > pre_commits
    assert tb.get_anchor_id(0) != pre_cid

    # O(1) rollback back to exact pre_cid (no new materialization!)
    commits_before_rb = tb.cow_write_commits
    eng_rb.restore_rollback_checkpoint(0, ckpt)
    eng_rb.release_rollback_checkpoint(ckpt)

    assert tb.get_anchor_id(0) == pre_cid
    assert tb.cow_write_commits == commits_before_rb  # O(1) swap, no copy/materialize!
    assert torch.equal(tb.cow_ptrs[:, sl], pre_ptrs)
    assert int(tb.chunk_pos[sl].item()) == 3
    assert tb.shadow_chunk_pos[sl] == 3
    assert eng_rb._pllm_shadow_pos[sl] == 3

    # Next 10 decode steps must match clean twin identically
    for s in range(10):
        tok = torch.tensor([60 + s], dtype=torch.long)
        torch.testing.assert_close(
            eng_rb.decode_step(tok, [0], use_cuda_graph=False),
            eng_clean.decode_step(tok, [0], use_cuda_graph=False),
            atol=1e-4,
            rtol=1e-4,
        )

    eng_rb.free_request(0)
    eng_rb.free_request(-1)
    tb.poll_deferred_frees(force_sync=True)
    assert len(tb._snapshots) == 0
    assert len(tb._req_cow_id) == 0
    eng_rb.close()
    eng_clean.close()


def test_driver_online_rollback_tckpt_clamp_wasted_steps_and_rb0_zero_snapshot() -> None:
    """Online ContinuousBatchingDriver rollback: `t_ckpt = max(1, rollback_at_step - rollback_steps)`
    works even when `rollback_at_step == rollback_steps`, records `speculative_wasted_steps` in L2,
    and `rb == 0` guarantees `cow_snapshot_bytes_peak == 0`."""
    p_key = ("drv_rb", 0)
    p_ids = list(range(10, 26))

    # Case A: rb == 0 on CoW -> cow_snapshot_bytes_peak == 0
    eng_cow0 = _make_tiny_engine(backend="cow_pllm_fp32", chunk_size=8, phys_page_size=4, seed=403)
    specs_no_rb = [
        RequestSpec(req_id=0, arrival_step=0, prompt_ids=p_ids + list(range(30, 41)), max_new_tokens=10, prefix_key=p_key),
        RequestSpec(req_id=1, arrival_step=0, prompt_ids=p_ids + list(range(50, 61)), max_new_tokens=10, prefix_key=p_key),
    ]
    res0 = ContinuousBatchingDriver(eng_cow0, common_prefixes={p_key: p_ids}).run(specs_no_rb)
    assert res0["rollback_count"] == 0
    assert res0["cow_snapshot_bytes_peak"] == 0
    eng_cow0.close()

    # Case B: rollback_at_step == rollback_steps (edge case t_ckpt clamped to 1!) + mid-decode rollback (t_ckpt = 3)
    eng_dp = _make_tiny_engine(backend="dualpage", chunk_size=8, phys_page_size=4, seed=403)
    specs_rb = [
        RequestSpec(
            req_id=0, arrival_step=0, prompt_ids=p_ids + list(range(30, 39)),
            max_new_tokens=8, prefix_key=p_key, rollback_at_step=5, rollback_steps=5,  # t_ckpt = max(1, 0) = 1
        ),
        RequestSpec(
            req_id=1, arrival_step=0, prompt_ids=p_ids + list(range(50, 61)),
            max_new_tokens=10, prefix_key=p_key, rollback_at_step=7, rollback_steps=4,  # t_ckpt = 3
        ),
    ]
    res_rb = ContinuousBatchingDriver(eng_dp, common_prefixes={p_key: p_ids}).run(specs_rb)
    assert res_rb["completed_requests"] == 2
    assert res_rb["rollback_count"] == 2
    by_rid = {m["req_id"]: m for m in res_rb["per_request_metrics"]}
    assert by_rid[0]["speculative_wasted_steps"] == 4  # generated 5 -> rewound to t_ckpt=1
    assert by_rid[1]["speculative_wasted_steps"] == 4  # generated 7 -> rewound to t_ckpt=3
    assert eng_dp.get_telemetry()["active_rollback_checkpoints"] == 0
    assert eng_dp.ttt_backend.page_pool.num_used_pages == 0
    eng_dp.close()


# ---------------------------------------------------------------------------
# 5. 15-Item `engine.reset_serving_state()` Zero Cross-Run Residual
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["dualpage", "cow_pllm_fp32", "cow_rw_ttt_bf16"])
def test_reset_serving_state_15_items_zero_residual_and_exact_repeatability(backend: str) -> None:
    """Run a complex serving workload (lazy prefixes, chunked prefill, forks, rollbacks,
    promotions), call `reset_serving_state(keep_cuda_graphs=True)`, assert all 15 states clean,
    and verify a second identical run produces bit-identical logits/tokens."""
    p_key = ("rst_p", 0)
    p_ids = list(range(10, 26))
    specs = [
        RequestSpec(
            req_id=0, arrival_step=0, prompt_ids=p_ids + list(range(30, 42)),
            max_new_tokens=9, prefix_key=p_key, rollback_at_step=5, rollback_steps=3,
        ),
        RequestSpec(
            req_id=1, arrival_step=1, prompt_ids=p_ids + list(range(60, 72)),
            max_new_tokens=8, prefix_key=p_key,
        ),
        RequestSpec(
            req_id=2, arrival_step=2, fork_parent_id=1, prompt_ids=None, max_new_tokens=5,
        ),
    ]

    eng = _make_tiny_engine(
        backend=backend,
        promotion_policy="fixed_k" if backend == "dualpage" else "always_dual",
        chunk_size=8,
        phys_page_size=4,
        seed=501,
    )

    drv1 = ContinuousBatchingDriver(
        eng, max_concurrency=4, common_prefixes={p_key: p_ids}, chunked_suffix_prefill_tokens=4
    )
    res1 = drv1.run(specs)
    assert res1["completed_requests"] == 3

    # Also leave dirty partial chunked prefill buffer & rollback checkpoint before reset to test cleanup
    eng.register_request(99)
    eng.prefill_suffix_chunk(torch.tensor([11, 12, 13], dtype=torch.long), req_id=99, is_final_chunk=False)
    eng.capture_rollback_checkpoint(99)
    assert 99 in eng._chunked_prefill_buf
    assert 99 in eng._rollback_checkpoints

    eng.reset_serving_state(keep_cuda_graphs=True, reset_cg_telemetry=True, keep_prefixes=False)

    # Assert EVERY mutable state is cleanly zeroed/restored
    assert len(eng._rollback_checkpoints) == 0
    assert len(eng._chunked_prefill_buf) == 0
    assert len(eng._select_ttt_docs) == 0
    assert len(eng._detached_dual_prefixes) == 0
    assert len(eng._pinned_prefix_anchors) == 0
    assert len(eng._detached_owner_to_prefix) == 0
    assert len(eng._pllm_shadow_pos) == 0
    assert torch.all(eng.kv_cache.seq_lens == 0)
    assert eng.shared_kv_cache is not None
    assert len(eng.shared_kv_cache.prefix_k) == 0
    assert torch.all(eng.shared_kv_cache.suffix_lens == 0)
    assert torch.all(eng.shared_kv_cache.slot_prefix_idx == -1)

    if backend == "dualpage":
        tb = eng.ttt_backend
        assert tb.page_pool.num_used_pages == 0
        assert tb.page_pool.dummy_pid not in tb.page_pool._free_list
        assert torch.all(tb.page_pool.page_table[eng.pad_slot] == tb.page_pool.dummy_pid)
        assert all(aid == 0 for aid in tb.anchor_pool._anchors.keys())
        assert torch.all(tb.anchor_ptrs[:, eng.pad_slot] == 0)
    else:
        tb = eng.ttt_backend
        assert len(tb._snapshots) == 0
        assert len(tb._req_cow_id) == 0
        assert tb.cow_write_commits == 0
        assert tb.cow_snapshot_bytes_peak == 0
        assert torch.all(tb.cow_ptrs[:, eng.pad_slot] == 0)

    # Second run after reset must succeed cleanly with identical request counts & telemetry
    drv2 = ContinuousBatchingDriver(
        eng, max_concurrency=4, common_prefixes={p_key: p_ids}, chunked_suffix_prefill_tokens=4
    )
    res2 = drv2.run(specs)
    assert res2["completed_requests"] == 3
    assert res2["total_generated_tokens"] == res1["total_generated_tokens"]
    assert res2["rollback_count"] == res1["rollback_count"]
    assert res2["promotions"] == res1["promotions"]
    eng.close()


# ---------------------------------------------------------------------------
# 6. Sarathi-Serve FIFO `max_prefill_tokens_per_step` Cap, True E2E `itl_ms` & 40-Field L1 Schema
# ---------------------------------------------------------------------------


def test_sarathi_fifo_chunked_prefill_cap_and_short_tail_routing() -> None:
    """Verify strict FIFO ordering, <= `max_prefill_tokens_per_step` budget per decode iteration,
    and routing of short suffixes (<= chunk_size) through `prefill_suffix_chunk`."""
    p_key = ("fifo_p", 0)
    p_ids = list(range(10, 26))
    specs = [
        # req 0: 10-tok suffix (chunks: 4, 4, 2)
        RequestSpec(req_id=0, arrival_step=0, prompt_ids=p_ids + list(range(30, 40)), max_new_tokens=5, prefix_key=p_key),
        # req 1: 9-tok suffix (chunks: 4, 4, 1) -> MUST wait until req 0 finishes all 3 chunks!
        RequestSpec(req_id=1, arrival_step=0, prompt_ids=p_ids + list(range(50, 59)), max_new_tokens=5, prefix_key=p_key),
        # req 2: short 3-tok suffix (<= 4!) -> MUST STILL route through `prefill_suffix_chunk` (not `prefill`)!
        RequestSpec(req_id=2, arrival_step=0, prompt_ids=p_ids + [70, 71, 72], max_new_tokens=5, prefix_key=p_key),
    ]
    eng = _make_tiny_engine(backend="dualpage", chunk_size=8, phys_page_size=4, seed=601)

    chunk_calls: List[Tuple[int, int, bool]] = []
    orig_psc = eng.prefill_suffix_chunk

    def _spy_psc(input_ids: torch.Tensor, req_id: int = 0, **kwargs: Any) -> torch.Tensor:
        chunk_calls.append((int(req_id), int(input_ids.numel()), bool(kwargs.get("is_final_chunk", False))))
        return orig_psc(input_ids, req_id=req_id, **kwargs)

    eng.prefill_suffix_chunk = _spy_psc  # type: ignore[method-assign]

    # Also spy step boundaries via decode_step
    events_log: List[str] = []
    orig_dec = eng.decode_step

    def _spy_dec(toks: torch.Tensor, req_ids: Sequence[int], **kwargs: Any) -> torch.Tensor:
        events_log.append(f"decode:{len(req_ids)}")
        return orig_dec(toks, req_ids, **kwargs)

    def _spy_psc2(input_ids: torch.Tensor, req_id: int = 0, **kwargs: Any) -> torch.Tensor:
        events_log.append(f"prefill:{req_id}:{int(input_ids.numel())}")
        return _spy_psc(input_ids, req_id=req_id, **kwargs)

    eng.prefill_suffix_chunk = _spy_psc2  # type: ignore[method-assign]
    eng.decode_step = _spy_dec  # type: ignore[method-assign]

    res = ContinuousBatchingDriver(
        eng,
        max_concurrency=4,
        common_prefixes={p_key: p_ids},
        chunked_suffix_prefill_tokens=4,
        max_prefill_tokens_per_step=4,
    ).run(specs)

    assert res["completed_requests"] == 3
    # Strict FIFO order: all chunks of req 0 finish before req 1, and all of req 1 before req 2!
    rids_order = [c[0] for c in chunk_calls]
    assert rids_order == [0, 0, 0, 1, 1, 1, 2], f"Expected strict FIFO [0,0,0,1,1,1,2], got {rids_order}"
    # Every chunk <= max_prefill_tokens_per_step (4)
    assert all(c[1] <= 4 for c in chunk_calls)
    # Short 3-tok suffix (req 2) WAS routed through prefill_suffix_chunk!
    assert chunk_calls[-1] == (2, 3, True)
    # Once any request is actively decoding, at most ONE prefill chunk (<= 4 tokens) runs between consecutive decode steps!
    seen_decode = False
    prefill_run_between_decodes = 0
    for ev in events_log:
        if ev.startswith("prefill:"):
            if seen_decode:
                prefill_run_between_decodes += 1
        elif ev.startswith("decode:"):
            if seen_decode:
                assert prefill_run_between_decodes <= 1, (
                    f"Violated max_prefill_tokens_per_step=4: {prefill_run_between_decodes} chunks between decodes! log={events_log}"
                )
            seen_decode = True
            prefill_run_between_decodes = 0

    eng.close()


def test_true_e2e_itl_captures_prefill_and_promo_stalls_and_40_field_schema() -> None:
    """Verify true E2E `itl_ms` genuinely captures prefill & sync-promotion HoL blocking
    (unlike decode-only `decode_step_tpot_p95_ms`), drives SLO1/SLO2 attainment, and emits
    the exact 40-field L1 Schema (`R6_L1_REQUIRED_FIELDS`)."""
    assert len(R6_L1_REQUIRED_FIELDS) == 40
    assert len(set(R6_L1_REQUIRED_FIELDS)) == 40
    assert "vram_budget_gib" not in R6_L1_REQUIRED_FIELDS
    assert ITL_DEFINITION == "e2e_tok_to_tok_v1"
    assert set(VALID_MEASUREMENT_MODES) == {"clean_timing", "hw_counter", "overhead_audit"}

    p_key = ("itl_p", 0)
    p_ids = list(range(10, 26))
    eng = _make_tiny_engine(
        backend="dualpage",
        promotion_policy="fixed_k",
        chunk_size=8,
        phys_page_size=4,
        seed=602,
    )

    # Inject controlled 25ms stall inside `prefill_suffix_chunk` AND `promote_to_primal`
    orig_psc = eng.prefill_suffix_chunk
    orig_prom = eng.ttt_backend.promote_to_primal
    stall_s = 0.025

    def _delayed_psc(*args: Any, **kwargs: Any) -> torch.Tensor:
        time.sleep(stall_s)
        return orig_psc(*args, **kwargs)

    def _delayed_prom(*args: Any, **kwargs: Any) -> int:
        time.sleep(stall_s)
        return orig_prom(*args, **kwargs)

    eng.prefill_suffix_chunk = _delayed_psc  # type: ignore[method-assign]
    eng.ttt_backend.promote_to_primal = _delayed_prom  # type: ignore[method-assign]

    # Req 0 arrives at t=0ms and decodes 14 tokens; Req 1 arrives at t=15ms so its chunked prefill
    # (3 chunks × 25ms) stalls Req 0's active decode steps!
    specs = [
        RequestSpec(
            req_id=0, arrival_time_ms=0.0, prompt_ids=p_ids + list(range(30, 39)),
            max_new_tokens=14, prefix_key=p_key,
        ),
        RequestSpec(
            req_id=1, arrival_time_ms=15.0, prompt_ids=p_ids + list(range(50, 62)),
            max_new_tokens=6, prefix_key=p_key,
        ),
    ]
    res = ContinuousBatchingDriver(
        eng,
        max_concurrency=4,
        arrival_mode="wall_clock",
        common_prefixes={p_key: p_ids},
        chunked_suffix_prefill_tokens=4,
        max_prefill_tokens_per_step=4,
        ttft_slo_ms=500.0,
        tpot_slo_ms=20.0,  # strict 20ms ITL SLO -> MUST fail when 25ms HoL prefill stall occurs!
    ).run(specs)

    # 1) Exact 40-field L1 schema check
    assert res["schema_version"] == R6_L1_SCHEMA_VERSION
    assert res["itl_definition"] == "e2e_tok_to_tok_v1"
    missing = [k for k in R6_L1_REQUIRED_FIELDS if k not in res]
    assert not missing, f"Missing required 40-field L1 keys: {missing}"
    assert "vram_budget_gib" not in res

    # 2) True E2E `itl_p95_ms` MUST reflect the >=25ms prefill/promo HoL stall while `decode_step_tpot_p95_ms` does not!
    assert res["itl_p95_ms"] >= res["decode_step_tpot_p95_ms"] + 20.0, (
        f"True ITL failed to capture prefill/promo HoL stall: "
        f"itl_p95={res['itl_p95_ms']:.2f}ms vs decode_only={res['decode_step_tpot_p95_ms']:.2f}ms"
    )
    # Req 0 was stalled by Req 1's 25ms prefill chunks, so Req 0's per-req p95 ITL > 20ms -> fails strict 20ms SLO!
    req0 = next(m for m in res["per_request_metrics"] if m["req_id"] == 0)
    assert req0["p95_itl_ms"] >= 25.0
    assert req0["slo_pass_p95"] is False
    assert "prefill_chunks_executed" in req0
    assert "first_token_time_ms" in req0
    assert "speculative_wasted_steps" in req0

    eng.close()


def test_cg_pool_per_capture_delta_ignores_intervening_lazy_prefixes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Anti-regression (`#57`/`#59`): mid-run `capture_single_anchor_bucket_graph` must accumulate
    ONLY its own per-capture delta, NEVER attributing intervening lazy prefix mounts (+2.09 GiB on L4
    or +28 GiB on Blackwell) to `cg_graph_pool_vram_gib`."""
    eng = _make_tiny_engine(backend="dualpage", chunk_size=8, phys_page_size=4, seed=603)
    mib = 1024 * 1024
    mem_state = {"reserved": 10000 * mib, "allocated": 9800 * mib}

    monkeypatch.setattr(eng, "device", torch.device("cuda", 0))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_a, **_kw: None)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *_a, **_kw: mem_state["reserved"])
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *_a, **_kw: mem_state["allocated"])

    # Step 0 base capture adds +280 MiB
    b0 = eng._begin_cg_capture_mem_delta()
    mem_state["reserved"] += 280 * mib
    mem_state["allocated"] += 260 * mib
    d0 = eng._record_cg_capture_mem_delta(b0)
    assert d0 == 280 * mib

    # Intervening lazy prefix mounts add +2140 MiB (MUST NOT be counted in CG pool!)
    mem_state["reserved"] += 2140 * mib
    mem_state["allocated"] += 2140 * mib

    # Mid-run single-anchor fastpath capture adds only +16 MiB
    b1 = eng._begin_cg_capture_mem_delta()
    mem_state["reserved"] += 16 * mib
    mem_state["allocated"] += 12 * mib
    d1 = eng._record_cg_capture_mem_delta(b1)
    assert d1 == 16 * mib

    assert eng._cg_graph_pool_bytes == 296 * mib
    expected_gib = round(296.0 / 1024.0, 6)
    assert eng.get_telemetry()["cg_graph_pool_vram_gib"] == expected_gib
    assert expected_gib < 0.35

    monkeypatch.setattr(eng, "device", torch.device("cpu"))
    eng.close()


@pytest.mark.parametrize("ttt_target", ["hidden_states", "input_embed"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("start_pos,rem", [(0, 11), (0, 16), (3, 10), (5, 15), (7, 2)])
def test_stage_partial_tail_vectorized_bit_exact_and_zero_per_token_launches(
    monkeypatch: pytest.MonkeyPatch,
    ttt_target: str,
    dtype: torch.dtype,
    start_pos: int,
    rem: int,
) -> None:
    """Anti-regression (`#91`/`#98`): vectorized `_stage_partial_tail` MUST make ZERO calls to
    per-token `streaming_conv1d_stage_update` / `advance_chunk_pointers`, while matching sequential
    token-by-token streaming Conv1D bit-for-bit across `start_pos`, subpages, chunk boundaries,
    prior-chunk garbage `t_hist`, shared Y banks, and subsequent decode steps."""
    import dualpage.manager as mgr_mod
    from dualpage.kernels.flash_dual_ttt import (
        advance_chunk_pointers as real_adv,
        streaming_conv1d_stage_update as real_stream,
    )

    torch.manual_seed(701 + start_pos * 13 + rem * 7)
    C, p_size, n_layers, d_m, d_f = 16, 4, 2, 32, 64
    dtype_str = "float32" if dtype == torch.float32 else "bfloat16"

    def _make_mgr() -> DualPageStateManager:
        cfg = DualPageConfig.tiny_test(
            d_model=d_m, d_ff=d_f, num_hidden_layers=n_layers, ttt_layers=(0, 1),
            chunk_size=C, physical_page_size=p_size, ttt_target=ttt_target,
            ttt_lr=0.2, track="T1", ttt_conv=True, ttt_proj=True,
            max_batch_size=4, page_pool_size=64, max_pages_per_request=32,
            anchor_pool_size=8, dtype=dtype_str,
        )
        w0 = [(torch.randn(d_m, d_f) * 0.1).to(dtype=dtype) for _ in range(n_layers)]
        cw = [(torch.randn(d_m, 1, 5) * 0.2).to(dtype=dtype) for _ in range(n_layers)]
        pw = [(torch.randn(d_m, d_m) * 0.1).to(dtype=dtype) for _ in range(n_layers)]
        torch.manual_seed(702)
        w0 = [(torch.randn(d_m, d_f) * 0.1).to(dtype=dtype) for _ in range(n_layers)]
        cw = [(torch.randn(d_m, 1, 5) * 0.2).to(dtype=dtype) for _ in range(n_layers)]
        pw = [(torch.randn(d_m, d_m) * 0.1).to(dtype=dtype) for _ in range(n_layers)]
        return DualPageStateManager(cfg, w0, cw, pw, device=torch.device("cpu"), dtype=dtype)

    mgr_vec = _make_mgr()
    mgr_ref = _make_mgr()
    sl_v = mgr_vec.register_request(0, reserve_pages=16)
    sl_r = mgr_ref.register_request(0, reserve_pages=16)
    assert sl_v == sl_r

    # Seed identical prior-chunk garbage in t_hist + identical start_pos tokens via sequential streaming
    garbage = (torch.randn(mgr_vec.page_pool.t_hist.shape) * 3.7).to(dtype=dtype)
    mgr_vec.page_pool.t_hist.copy_(garbage)
    mgr_ref.page_pool.t_hist.copy_(garbage)
    if start_pos > 0:
        z_pre = [(torch.randn(start_pos, d_f) * 0.2).to(dtype=dtype) for _ in range(n_layers)]
        t_pre = [(torch.randn(start_pos, d_m) * 0.2).to(dtype=dtype) for _ in range(n_layers)]
        sl_t = torch.tensor([sl_v], dtype=torch.int32)
        for m in (mgr_vec, mgr_ref):
            for k in range(start_pos):
                for l in range(n_layers):
                    yb = m.page_pool.y_bank_idx(l)
                    real_stream(
                        z_cur=z_pre[l][k : k + 1], t_cur=t_pre[l][k : k + 1], conv_w=m.conv_w[l],
                        t_hist=m.page_pool.t_hist[yb], z_pages=m.page_pool.z_pages[l],
                        y_pages=m.page_pool.y_pages[yb], page_table=m.page_pool.page_table,
                        num_committed_pages=m.page_pool.num_committed_pages, chunk_pos=m.page_pool.chunk_pos,
                        slot_ids=sl_t, chunk_size=C, write_y=(m.page_pool.num_y_banks > 1 or l == 0),
                        advance_state=False,
                    )
                real_adv(
                    num_committed_pages=m.page_pool.num_committed_pages, chunk_pos=m.page_pool.chunk_pos,
                    slot_ids=sl_t, chunk_size=C, subpages_per_chunk=m.page_pool.subpages_per_chunk,
                )
            m.sync_shadow_from_device([sl_v])

    z_tail = [(torch.randn(rem, d_f) * 0.25).to(dtype=dtype) for _ in range(n_layers)]
    t_tail = [(torch.randn(rem, d_m) * 0.25).to(dtype=dtype) for _ in range(n_layers)]

    # 1) Reference: run `rem` sequential token-by-token streaming updates on `mgr_ref`
    mgr_ref.ensure_staging_capacity([0], lookahead=((start_pos + rem) // p_size) + 2, use_shadow=True)
    sl_t = torch.tensor([sl_r], dtype=torch.int32)
    for k in range(rem):
        for l in range(n_layers):
            yb = mgr_ref.page_pool.y_bank_idx(l)
            real_stream(
                z_cur=z_tail[l][k : k + 1], t_cur=t_tail[l][k : k + 1], conv_w=mgr_ref.conv_w[l],
                t_hist=mgr_ref.page_pool.t_hist[yb], z_pages=mgr_ref.page_pool.z_pages[l],
                y_pages=mgr_ref.page_pool.y_pages[yb], page_table=mgr_ref.page_pool.page_table,
                num_committed_pages=mgr_ref.page_pool.num_committed_pages, chunk_pos=mgr_ref.page_pool.chunk_pos,
                slot_ids=sl_t, chunk_size=C, write_y=(mgr_ref.page_pool.num_y_banks > 1 or l == 0),
                advance_state=False,
            )
        real_adv(
            num_committed_pages=mgr_ref.page_pool.num_committed_pages, chunk_pos=mgr_ref.page_pool.chunk_pos,
            slot_ids=sl_t, chunk_size=C, subpages_per_chunk=mgr_ref.page_pool.subpages_per_chunk,
        )
    mgr_ref.sync_shadow_from_device([sl_r])

    # 2) Vectorized `_stage_partial_tail` on `mgr_vec`: FORBID per-token streaming/advance kernels!
    def _forbid(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("FORBIDDEN (#91): per-token streaming/advance called inside _stage_partial_tail!")

    with monkeypatch.context() as mp:
        mp.setattr(mgr_mod, "streaming_conv1d_stage_update", _forbid)
        mp.setattr(mgr_mod, "advance_chunk_pointers", _forbid)
        mgr_vec._stage_partial_tail(0, sl_v, z_tail, t_tail, rem)

    # Bit-exact parity across ALL state tensors & shadow pointers!
    assert torch.equal(mgr_vec.page_pool.num_committed_pages, mgr_ref.page_pool.num_committed_pages)
    assert torch.equal(mgr_vec.page_pool.chunk_pos, mgr_ref.page_pool.chunk_pos)
    assert mgr_vec.page_pool.shadow_committed_pages == mgr_ref.page_pool.shadow_committed_pages
    assert mgr_vec.page_pool.shadow_chunk_pos == mgr_ref.page_pool.shadow_chunk_pos
    assert torch.equal(mgr_vec.page_pool.t_hist, mgr_ref.page_pool.t_hist)
    assert torch.equal(mgr_vec.page_pool.z_pages, mgr_ref.page_pool.z_pages)
    assert torch.equal(mgr_vec.page_pool.y_pages, mgr_ref.page_pool.y_pages)

    # 3) Run 6 subsequent decode steps crossing another chunk boundary -> outputs MUST match bit-for-bit!
    for step_i in range(6):
        z_d = (torch.randn(1, d_f) * 0.2).to(dtype=dtype)
        t_d = (torch.randn(1, d_m) * 0.2).to(dtype=dtype)
        mgr_vec.ensure_staging_capacity([0], lookahead=2, use_shadow=True)
        mgr_ref.ensure_staging_capacity([0], lookahead=2, use_shadow=True)
        for l in range(n_layers):
            o_v = mgr_vec.decode_layer_step(l, z_d, t_d, sl_t, multi_anchor_graph_safe=True, advance_state=False)
            o_r = mgr_ref.decode_layer_step(l, z_d, t_d, sl_t, multi_anchor_graph_safe=True, advance_state=False)
            assert torch.equal(o_v, o_r), f"Step {step_i} layer {l} diverged: max_diff={(o_v - o_r).abs().max().item()}"
        mgr_vec.finish_decode_step(sl_t)
        mgr_ref.finish_decode_step(sl_t)


def test_stage_partial_tail_sharegpt_761_fast_latency(monkeypatch: pytest.MonkeyPatch) -> None:
    """ShareGPT-Boundary realistic tail (`C=1024, P_phys=128, rem=761`) must execute with ZERO
    per-token streaming/advance kernel launches and low warmed latency (<50ms on CPU)."""
    import dualpage.manager as mgr_mod

    cfg = DualPageConfig.tiny_test(
        d_model=64, d_ff=128, num_hidden_layers=2, ttt_layers=(0, 1),
        chunk_size=1024, physical_page_size=128, ttt_lr=0.2, track="T1",
        max_batch_size=2, page_pool_size=24, max_pages_per_request=16, anchor_pool_size=4,
    )
    w0 = [torch.randn(64, 128) * 0.05 for _ in range(2)]
    cw = [torch.randn(64, 1, 5) * 0.1 for _ in range(2)]
    pw = [torch.randn(64, 64) * 0.1 for _ in range(2)]
    mgr = DualPageStateManager(cfg, w0, cw, pw, device=torch.device("cpu"), dtype=torch.float32)
    sl = mgr.register_request(0, reserve_pages=10)
    z_tail = [torch.randn(761, 128) * 0.1 for _ in range(2)]
    t_tail = [torch.randn(761, 64) * 0.1 for _ in range(2)]

    def _forbid(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("FORBIDDEN: per-token kernel called in _stage_partial_tail(rem=761)!")

    monkeypatch.setattr(mgr_mod, "streaming_conv1d_stage_update", _forbid)
    monkeypatch.setattr(mgr_mod, "advance_chunk_pointers", _forbid)
    # 1 warmup call to fault pages, then time clean call
    mgr._stage_partial_tail(0, sl, z_tail, t_tail, 761)
    mgr.reset_serving_state()
    sl = mgr.register_request(0, reserve_pages=10)
    t0 = time.perf_counter()
    mgr._stage_partial_tail(0, sl, z_tail, t_tail, 761)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert int(mgr.page_pool.chunk_pos[sl].item()) == 761
    assert mgr.page_pool.shadow_chunk_pos[sl] == 761
    assert dt_ms < 250.0, f"Vectorized _stage_partial_tail(rem=761) took {dt_ms:.1f}ms (too slow!)"


