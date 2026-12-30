"""FlashDualTTT Triton kernels, fair pLLM FP32 streaming kernel, and branchless Conv1D staging.

All GPU kernels are 100% CUDA-Graph-safe:
- Fixed grids with device-side early exit (no host sync, no dynamic shapes).
- Power-of-2 tiling (BLOCK_T=16, BLOCK_K=256, BLOCK_V=256) keeping SMEM compact
  (~32-46 KB/CTA) across L4 (SM 8.9), A100 (SM 8.0), H100 (SM 9.0), and G4 Blackwell (SM 12.0).
- Strict FP32 accumulation for scores and weighted Dual output before shared W_target projection.
- Graceful PyTorch FP32-accumulated fallback when Triton or CUDA is unavailable.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:  # pragma: no cover - CPU environment without triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False

HAS_TRITON: bool = TRITON_AVAILABLE


# Real runtime telemetry captured directly from Triton CompiledKernel objects
_KERNEL_TELEMETRY: Dict[str, Dict[str, Any]] = {}

AUX_KERNEL_NAMES: Tuple[str, ...] = (
    "paged_primal_fp32_ptr_readout",
    "paged_primal_bf16_ptr_readout",
    "paged_primal_block_gemm_ptr_bf16",
    "paged_primal_block_gemm_ptr_fp32",
    "flash_decode_multiprefix_split",
    "flash_decode_indexed_suffix_reduce",
    "flash_prefill_multiprefix_2pass",
    "scatter_prefill_suffix_kv",
)


def reset_kernel_telemetry() -> None:
    """Clear recorded kernel compilation telemetry."""
    _KERNEL_TELEMETRY.clear()


def _record_triton_compiled(name: str, compiled: Any, extra: Optional[Dict[str, Any]] = None) -> None:
    """Extract real n_regs, n_spills, and shared_bytes from a Triton CompiledKernel."""
    if compiled is None:
        return
    meta = getattr(compiled, "metadata", None)
    shared = getattr(compiled, "shared", None)
    if shared is None and meta is not None:
        shared = getattr(meta, "shared", None)
    n_regs = getattr(compiled, "n_regs", None)
    n_spills = getattr(compiled, "n_spills", None)
    num_warps = getattr(meta, "num_warps", None) if meta is not None else None
    num_stages = getattr(meta, "num_stages", None) if meta is not None else None
    entry: Dict[str, Any] = {
        "backend": "triton_cuda",
        "n_regs": int(n_regs) if n_regs is not None else None,
        "n_spills": int(n_spills) if n_spills is not None else None,
        "shared_bytes": int(shared) if shared is not None else None,
        "num_warps": int(num_warps) if num_warps is not None else None,
        "num_stages": int(num_stages) if num_stages is not None else None,
    }
    if extra:
        entry.update(extra)
    _KERNEL_TELEMETRY[name] = entry


def get_kernel_telemetry() -> Dict[str, Any]:
    """Return runtime-observed Triton compilation & execution telemetry."""
    return {
        "triton_available": TRITON_AVAILABLE,
        "cuda_available": torch.cuda.is_available(),
        "kernels": {k: dict(v) for k, v in _KERNEL_TELEMETRY.items()},
    }


def get_kernel_compile_info(kernel_name: Optional[str] = None) -> Dict[str, Any]:
    """Return compiled kernel metadata (n_regs, n_spills, shared_bytes) for one or all kernels."""
    if kernel_name is not None:
        info = _KERNEL_TELEMETRY.get(kernel_name)
        return dict(info) if info is not None else {}
    return {k: dict(v) for k, v in _KERNEL_TELEMETRY.items()}


def get_max_kernel_spills(kernel_names: Optional[Sequence[str]] = None) -> int:
    """Return max observed register spills across recorded kernels (0 when none spill)."""
    items = (
        [(k, _KERNEL_TELEMETRY[k]) for k in kernel_names if k in _KERNEL_TELEMETRY]
        if kernel_names is not None
        else list(_KERNEL_TELEMETRY.items())
    )
    max_spills = 0
    for _, info in items:
        sp = info.get("n_spills")
        if sp is not None and int(sp) > max_spills:
            max_spills = int(sp)
    return max_spills


def get_kernel_spills_summary(kernel_names: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Structured nested spill summary for L1 telemetry & G1/G4 n_spills == 0 gating."""
    items = (
        [(k, _KERNEL_TELEMETRY[k]) for k in kernel_names if k in _KERNEL_TELEMETRY]
        if kernel_names is not None
        else list(_KERNEL_TELEMETRY.items())
    )
    by_kernel: Dict[str, Dict[str, Any]] = {}
    max_spills = 0
    total_spills = 0
    for k, info in items:
        sp = info.get("n_spills")
        sp_int = int(sp) if sp is not None else 0
        if sp_int > max_spills:
            max_spills = sp_int
        total_spills += sp_int
        by_kernel[k] = {
            "n_spills": sp,
            "n_regs": info.get("n_regs"),
            "shared_bytes": info.get("shared_bytes"),
            "num_warps": info.get("num_warps"),
            "num_stages": info.get("num_stages"),
        }
    return {
        "max_n_spills": max_spills,
        "total_n_spills": total_spills,
        "all_zero_spills": max_spills == 0,
        "compiled_kernel_count": len(by_kernel),
        "by_kernel": by_kernel,
    }


def reset_triton_kernel_stats() -> None:
    """Reset recorded Triton kernel compilation stats (`n_regs`, `n_spills`, `shared_bytes`)."""
    reset_kernel_telemetry()


def get_triton_kernel_stats(kernel_names: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Return per-kernel `(n_regs, n_spills, shared_bytes)` summary across compiled Triton kernels."""
    return get_kernel_spills_summary(kernel_names=kernel_names)


if TRITON_AVAILABLE:

    @triton.jit
    def _flash_dual_ttt_split_kernel(
        z_ptr,
        z_pages_ptr,
        y_pages_ptr,
        eta_pages_ptr,
        slot_eta_ptr,
        page_table_ptr,
        num_pages_ptr,
        slot_ids_ptr,
        partial_ptr,
        stride_zb,
        stride_zk,
        stride_zp_p,
        stride_zp_t,
        stride_zp_k,
        stride_yp_p,
        stride_yp_t,
        stride_yp_v,
        stride_se_b,
        stride_se_p,
        stride_pt_b,
        stride_pt_p,
        stride_pb,
        stride_ps,
        stride_pv,
        D_FF: tl.constexpr,
        D_MODEL: tl.constexpr,
        CHUNK_SIZE: tl.constexpr,
        S_SPLIT: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
        SUBPAGES_PER_CHUNK: tl.constexpr = 1,
        USE_SLOT_ETA: tl.constexpr = False,
    ):
        """Stage 1 of FlashDualTTT: fixed grid (B, S_SPLIT), 2-phase tiled contraction.

        Supports:
        - Sub-chunk physical paging (`CHUNK_SIZE = P_phys`, `SUBPAGES_PER_CHUNK = C_ttt // P_phys`).
        - Optional per-request `slot_eta_table` (`USE_SLOT_ETA=True`) with exact zero-skip
          before Phase 1 / Phase 2 HBM loads (zero uninitialized `partial_buf` reads).
        """
        pid_b = tl.program_id(0).to(tl.int64)
        pid_s = tl.program_id(1).to(tl.int64)

        slot = tl.load(slot_ids_ptr + pid_b).to(tl.int64)
        n_pages = tl.load(num_pages_ptr + slot)
        if n_pages <= 0:
            return

        tiles_per_page = (CHUNK_SIZE + BLOCK_T - 1) // BLOCK_T
        total_tiles = n_pages * tiles_per_page
        tiles_per_split = (total_tiles + S_SPLIT - 1) // S_SPLIT
        tile_start = pid_s.to(tl.int32) * tiles_per_split
        tile_end = tl.minimum(tile_start + tiles_per_split, total_tiles)
        if tile_start >= tile_end:
            return

        t_rel = tl.arange(0, BLOCK_T)
        k_rel = tl.arange(0, BLOCK_K)
        v_rel = tl.arange(0, BLOCK_V)

        z_row_ptr = z_ptr + pid_b * stride_zb
        partial_row_ptr = partial_ptr + pid_b * stride_pb + pid_s * stride_ps

        has_written = tl.zeros((), dtype=tl.int32)
        for tile_idx in range(tile_start, tile_end):
            page_logical = tile_idx // tiles_per_page
            tok_in_page = (tile_idx - page_logical * tiles_per_page) * BLOCK_T

            if USE_SLOT_ETA:
                chunk_logical = page_logical // SUBPAGES_PER_CHUNK
                eta_val = tl.load(
                    slot_eta_ptr + slot * stride_se_b + chunk_logical.to(tl.int64) * stride_se_p
                ).to(tl.float32)
            else:
                phys_page = tl.load(
                    page_table_ptr + slot * stride_pt_b + page_logical.to(tl.int64) * stride_pt_p
                ).to(tl.int64)
                eta_val = tl.load(eta_pages_ptr + phys_page).to(tl.float32)

            if eta_val != 0.0:
                if USE_SLOT_ETA:
                    phys_page = tl.load(
                        page_table_ptr + slot * stride_pt_b + page_logical.to(tl.int64) * stride_pt_p
                    ).to(tl.int64)

                t_offs = tok_in_page + t_rel
                t_mask = t_offs < CHUNK_SIZE
                t_offs_i64 = t_offs.to(tl.int64)

                # Phase 1: score vector s[0..BLOCK_T-1] = (Z_tile @ z_b) in FP32 registers
                scores = tl.zeros((BLOCK_T,), dtype=tl.float32)
                zp_base = z_pages_ptr + phys_page * stride_zp_p + t_offs_i64[:, None] * stride_zp_t
                for k_start in range(0, D_FF, BLOCK_K):
                    k_offs = k_start + k_rel
                    k_mask = k_offs < D_FF
                    k_offs_i64 = k_offs.to(tl.int64)
                    z_k = tl.load(
                        z_row_ptr + k_offs_i64 * stride_zk,
                        mask=k_mask,
                        other=0.0,
                        eviction_policy="evict_last",
                    ).to(tl.float32)
                    Z_tile = tl.load(
                        zp_base + k_offs_i64[None, :] * stride_zp_k,
                        mask=t_mask[:, None] & k_mask[None, :],
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    scores += tl.sum(Z_tile * z_k[None, :], axis=1)

                scores = scores * eta_val

                # Phase 2: accumulate u += scores @ Y_tile in FP32 across BLOCK_V tiles
                yp_base = y_pages_ptr + phys_page * stride_yp_p + t_offs_i64[:, None] * stride_yp_t
                for v_start in range(0, D_MODEL, BLOCK_V):
                    v_offs = v_start + v_rel
                    v_mask = v_offs < D_MODEL
                    v_offs_i64 = v_offs.to(tl.int64)
                    Y_tile = tl.load(
                        yp_base + v_offs_i64[None, :] * stride_yp_v,
                        mask=t_mask[:, None] & v_mask[None, :],
                        other=0.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    du_v = tl.sum(scores[:, None] * Y_tile, axis=0)
                    p_ptrs = partial_row_ptr + v_offs_i64 * stride_pv
                    if has_written == 0:
                        tl.store(p_ptrs, du_v, mask=v_mask)
                    else:
                        prev = tl.load(p_ptrs, mask=v_mask, other=0.0)
                        tl.store(p_ptrs, prev + du_v, mask=v_mask)
                has_written = tl.full((), 1, dtype=tl.int32)

        # Guarantee initialized output row when every tile in this split was skipped (eta == 0)
        if has_written == 0:
            zeros_v = tl.zeros((BLOCK_V,), dtype=tl.float32)
            for v_start in range(0, D_MODEL, BLOCK_V):
                v_offs = v_start + v_rel
                v_mask = v_offs < D_MODEL
                p_ptrs = partial_row_ptr + v_offs.to(tl.int64) * stride_pv
                tl.store(p_ptrs, zeros_v, mask=v_mask)

    @triton.jit
    def _flash_dual_ttt_reduce_kernel(
        partial_ptr,
        num_pages_ptr,
        slot_ids_ptr,
        out_ptr,
        stride_pb,
        stride_ps,
        stride_pv,
        stride_ob,
        stride_ov,
        D_MODEL: tl.constexpr,
        CHUNK_SIZE: tl.constexpr,
        S_SPLIT: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """Stage 2 of FlashDualTTT: reduce active Split-T FP32 partials -> out[B, d_model]."""
        pid_b = tl.program_id(0).to(tl.int64)
        pid_v = tl.program_id(1).to(tl.int64)

        v_offs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V).to(tl.int64)
        v_mask = v_offs < D_MODEL

        slot = tl.load(slot_ids_ptr + pid_b).to(tl.int64)
        n_pages = tl.load(num_pages_ptr + slot)

        acc = tl.zeros((BLOCK_V,), dtype=tl.float32)
        if n_pages > 0:
            tiles_per_page = (CHUNK_SIZE + BLOCK_T - 1) // BLOCK_T
            total_tiles = n_pages * tiles_per_page
            tiles_per_split = (total_tiles + S_SPLIT - 1) // S_SPLIT
            active_splits = tl.minimum(
                S_SPLIT, (total_tiles + tiles_per_split - 1) // tiles_per_split
            )
            base_ptr = partial_ptr + pid_b * stride_pb + v_offs * stride_pv
            for s in range(0, S_SPLIT):
                if s < active_splits:
                    acc += tl.load(
                        base_ptr + tl.full((), s, tl.int64) * stride_ps,
                        mask=v_mask,
                        other=0.0,
                    )

        out_ptrs = out_ptr + pid_b * stride_ob + v_offs * stride_ov
        tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=v_mask)

    @triton.jit
    def _paged_primal_fp32_readout_kernel(
        z_ptr,
        delta_pool_ptr,
        slot_ids_ptr,
        index_map_ptr,
        out_ptr,
        stride_zb,
        stride_zk,
        stride_db,
        stride_dm,
        stride_dk,
        stride_ob,
        stride_om,
        D_MODEL: tl.constexpr,
        D_FF: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        USE_INDEX_MAP: tl.constexpr = False,
    ):
        """Fair high-bandwidth streaming FP32 GEMV readout (optional indirect index_map).

        Computes out[b, m] = sum_k delta_pool[idx, m, k] * z[b, k] in FP32 with int64
        pointer arithmetic (safe for large multi-anchor slabs).
        """
        pid_b = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)

        slot = tl.load(slot_ids_ptr + pid_b).to(tl.int64)
        pool_idx = (
            tl.load(index_map_ptr + slot).to(tl.int64) if USE_INDEX_MAP else slot
        )
        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        m_mask = m_offs < D_MODEL
        k_rel = tl.arange(0, BLOCK_K).to(tl.int64)

        acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        d_base = delta_pool_ptr + pool_idx * stride_db + m_offs[:, None] * stride_dm
        z_base = z_ptr + pid_b * stride_zb

        for k_start in range(0, D_FF, BLOCK_K):
            k_offs = k_start + k_rel
            k_mask = k_offs < D_FF
            z_k = tl.load(z_base + k_offs * stride_zk, mask=k_mask, other=0.0).to(tl.float32)
            d_tile = tl.load(
                d_base + k_offs[None, :] * stride_dk,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(d_tile * z_k[None, :], axis=1)

        out_ptrs = out_ptr + pid_b * stride_ob + m_offs * stride_om
        tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=m_mask)

    @triton.jit
    def _paged_anchor_bf16_readout_kernel(
        z_ptr,
        anchor_slab_ptr,
        anchor_ids_ptr,
        slot_ids_ptr,
        out_ptr,
        stride_zb,
        stride_zk,
        stride_sa,
        stride_sm,
        stride_sk,
        stride_ob,
        stride_om,
        D_MODEL: tl.constexpr,
        D_FF: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Zero-host-sync multi-anchor BF16 GEMV readout with FP32 accumulation & int64 offsets."""
        pid_b = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)

        slot = tl.load(slot_ids_ptr + pid_b).to(tl.int64)
        aid = tl.load(anchor_ids_ptr + slot).to(tl.int64)

        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        m_mask = m_offs < D_MODEL
        k_rel = tl.arange(0, BLOCK_K).to(tl.int64)

        acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        a_base = anchor_slab_ptr + aid * stride_sa + m_offs[:, None] * stride_sm
        z_base = z_ptr + pid_b * stride_zb

        for k_start in range(0, D_FF, BLOCK_K):
            k_offs = k_start + k_rel
            k_mask = k_offs < D_FF
            z_k = tl.load(z_base + k_offs * stride_zk, mask=k_mask, other=0.0).to(tl.float32)
            a_tile = tl.load(
                a_base + k_offs[None, :] * stride_sk,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(a_tile * z_k[None, :], axis=1)

        out_ptrs = out_ptr + pid_b * stride_ob + m_offs * stride_om
        tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=m_mask)

    @triton.jit
    def _streaming_stage_z_kernel(
        z_cur_ptr,
        z_pages_ptr,
        page_table_ptr,
        num_pages_ptr,
        chunk_pos_ptr,
        slot_ids_ptr,
        stride_zcb,
        stride_zck,
        stride_zp_p,
        stride_zp_t,
        stride_zp_k,
        stride_pt_b,
        stride_pt_p,
        D_FF: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        BLOCK_K: tl.constexpr,
        ZERO_AT_BOUNDARY: tl.constexpr = False,
        CHUNK_SIZE: tl.constexpr = 1,
    ):
        """Write z_cur[b, :] into Z_pages[staging_subpage, tok_idx, :] (CUDA-Graph-safe)."""
        pid_b = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1).to(tl.int64)

        slot = tl.load(slot_ids_ptr + pid_b).to(tl.int64)
        n_pages = tl.load(num_pages_ptr + slot).to(tl.int64)
        pos = tl.load(chunk_pos_ptr + slot).to(tl.int64)
        sub_idx = pos // PAGE_SIZE
        tok_idx = pos - sub_idx * PAGE_SIZE
        staging_page = tl.load(
            page_table_ptr + slot * stride_pt_b + (n_pages + sub_idx) * stride_pt_p
        ).to(tl.int64)

        k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
        k_mask = k_offs < D_FF
        if ZERO_AT_BOUNDARY:
            if pos == (CHUNK_SIZE - 1):
                z_val = tl.zeros((BLOCK_K,), dtype=tl.float32)
            else:
                z_val = tl.load(
                    z_cur_ptr + pid_b * stride_zcb + k_offs * stride_zck, mask=k_mask, other=0.0
                ).to(tl.float32)
        else:
            z_val = tl.load(
                z_cur_ptr + pid_b * stride_zcb + k_offs * stride_zck, mask=k_mask, other=0.0
            )
        dst = (
            z_pages_ptr
            + staging_page * stride_zp_p
            + tok_idx * stride_zp_t
            + k_offs * stride_zp_k
        )
        tl.store(dst, z_val.to(z_pages_ptr.dtype.element_ty), mask=k_mask)

    @triton.jit
    def _streaming_next_stage_y_kernel(
        t_cur_ptr,
        y_pages_ptr,
        page_table_ptr,
        num_pages_ptr,
        chunk_pos_ptr,
        slot_ids_ptr,
        stride_tcb,
        stride_tcv,
        stride_yp_p,
        stride_yp_t,
        stride_yp_v,
        stride_pt_b,
        stride_pt_p,
        D_MODEL: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        CHUNK_SIZE: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """Stage TTT-NTP shifted targets: y[pos-1] = t_cur (pos >= 1), y[C-1] = 0."""
        pid_b = tl.program_id(0).to(tl.int64)
        pid_v = tl.program_id(1).to(tl.int64)

        slot = tl.load(slot_ids_ptr + pid_b).to(tl.int64)
        n_pages = tl.load(num_pages_ptr + slot).to(tl.int64)
        pos = tl.load(chunk_pos_ptr + slot).to(tl.int64)

        v_offs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V).to(tl.int64)
        v_mask = v_offs < D_MODEL

        if pos >= 1:
            t_cur = tl.load(
                t_cur_ptr + pid_b * stride_tcb + v_offs * stride_tcv, mask=v_mask, other=0.0
            )
            ym1_pos = pos - 1
            ym1_sub = ym1_pos // PAGE_SIZE
            ym1_tok = ym1_pos - ym1_sub * PAGE_SIZE
            ym1_page = tl.load(
                page_table_ptr + slot * stride_pt_b + (n_pages + ym1_sub) * stride_pt_p
            ).to(tl.int64)
            dst_m1 = (
                y_pages_ptr
                + ym1_page * stride_yp_p
                + ym1_tok * stride_yp_t
                + v_offs * stride_yp_v
            )
            tl.store(dst_m1, t_cur.to(y_pages_ptr.dtype.element_ty), mask=v_mask)

        if pos == (CHUNK_SIZE - 1):
            cm1_pos = tl.full((), CHUNK_SIZE - 1, tl.int64)
            cm1_sub = cm1_pos // PAGE_SIZE
            cm1_tok = cm1_pos - cm1_sub * PAGE_SIZE
            cm1_page = tl.load(
                page_table_ptr + slot * stride_pt_b + (n_pages + cm1_sub) * stride_pt_p
            ).to(tl.int64)
            dst_end = (
                y_pages_ptr
                + cm1_page * stride_yp_p
                + cm1_tok * stride_yp_t
                + v_offs * stride_yp_v
            )
            tl.store(
                dst_end,
                tl.zeros((BLOCK_V,), dtype=y_pages_ptr.dtype.element_ty),
                mask=v_mask,
            )

    @triton.jit
    def _streaming_conv1d_stage_y_kernel(
        t_cur_ptr,
        conv_w_ptr,
        t_hist_ptr,
        y_pages_ptr,
        page_table_ptr,
        num_pages_ptr,
        chunk_pos_ptr,
        slot_ids_ptr,
        stride_tcb,
        stride_tcv,
        stride_cw_v,
        stride_cw_k,
        stride_th_b,
        stride_th_s,
        stride_th_v,
        stride_yp_p,
        stride_yp_t,
        stride_yp_v,
        stride_pt_b,
        stride_pt_p,
        D_MODEL: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        CHUNK_SIZE: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """Exact branchless streaming 5-tap intra-chunk Conv1D into subpaged Y_pages."""
        pid_b = tl.program_id(0).to(tl.int64)
        pid_v = tl.program_id(1).to(tl.int64)

        slot = tl.load(slot_ids_ptr + pid_b).to(tl.int64)
        n_pages = tl.load(num_pages_ptr + slot).to(tl.int64)
        pos = tl.load(chunk_pos_ptr + slot).to(tl.int64)

        v_offs = pid_v * BLOCK_V + tl.arange(0, BLOCK_V).to(tl.int64)
        v_mask = v_offs < D_MODEL

        t_cur = tl.load(
            t_cur_ptr + pid_b * stride_tcb + v_offs * stride_tcv, mask=v_mask, other=0.0
        ).to(tl.float32)

        th_base = t_hist_ptr + slot * stride_th_b + v_offs * stride_th_v
        h0 = tl.load(th_base + 0 * stride_th_s, mask=v_mask, other=0.0).to(tl.float32)
        h1 = tl.load(th_base + 1 * stride_th_s, mask=v_mask, other=0.0).to(tl.float32)
        h2 = tl.load(th_base + 2 * stride_th_s, mask=v_mask, other=0.0).to(tl.float32)
        h3 = tl.load(th_base + 3 * stride_th_s, mask=v_mask, other=0.0).to(tl.float32)

        cw_base = conv_w_ptr + v_offs * stride_cw_v
        w0 = tl.load(cw_base + 0 * stride_cw_k, mask=v_mask, other=0.0).to(tl.float32)
        w1 = tl.load(cw_base + 1 * stride_cw_k, mask=v_mask, other=0.0).to(tl.float32)
        w2 = tl.load(cw_base + 2 * stride_cw_k, mask=v_mask, other=0.0).to(tl.float32)
        w3 = tl.load(cw_base + 3 * stride_cw_k, mask=v_mask, other=0.0).to(tl.float32)
        w4 = tl.load(cw_base + 4 * stride_cw_k, mask=v_mask, other=0.0).to(tl.float32)

        # Emit y[pos - 2] when pos >= 2 into its exact physical subpage
        if pos >= 2:
            m4 = tl.where(pos >= 4, 1.0, 0.0)
            m3 = tl.where(pos >= 3, 1.0, 0.0)
            y_m2 = h0 * m4 * w0 + h1 * m3 * w1 + h2 * w2 + h3 * w3 + t_cur * w4
            ym2_pos = pos - 2
            ym2_sub = ym2_pos // PAGE_SIZE
            ym2_tok = ym2_pos - ym2_sub * PAGE_SIZE
            ym2_page = tl.load(
                page_table_ptr + slot * stride_pt_b + (n_pages + ym2_sub) * stride_pt_p
            ).to(tl.int64)
            tl.store(
                y_pages_ptr
                + ym2_page * stride_yp_p
                + ym2_tok * stride_yp_t
                + v_offs * stride_yp_v,
                y_m2.to(y_pages_ptr.dtype.element_ty),
                mask=v_mask,
            )

        # At chunk boundary (pos == CHUNK_SIZE - 1), finalize y[C-2] and y[C-1] across subpages
        if pos == (CHUNK_SIZE - 1):
            if CHUNK_SIZE >= 2:
                mc4 = 1.0 if CHUNK_SIZE >= 4 else 0.0
                mc3 = 1.0 if CHUNK_SIZE >= 3 else 0.0
                y_cm2 = h1 * mc4 * w0 + h2 * mc3 * w1 + h3 * w2 + t_cur * w3
                cm2_pos = tl.full((), CHUNK_SIZE - 2, tl.int64)
                cm2_sub = cm2_pos // PAGE_SIZE
                cm2_tok = cm2_pos - cm2_sub * PAGE_SIZE
                cm2_page = tl.load(
                    page_table_ptr + slot * stride_pt_b + (n_pages + cm2_sub) * stride_pt_p
                ).to(tl.int64)
                tl.store(
                    y_pages_ptr
                    + cm2_page * stride_yp_p
                    + cm2_tok * stride_yp_t
                    + v_offs * stride_yp_v,
                    y_cm2.to(y_pages_ptr.dtype.element_ty),
                    mask=v_mask,
                )
            mc3_end = 1.0 if CHUNK_SIZE >= 3 else 0.0
            mc2_end = 1.0 if CHUNK_SIZE >= 2 else 0.0
            y_cm1 = h2 * mc3_end * w0 + h3 * mc2_end * w1 + t_cur * w2
            cm1_pos = tl.full((), CHUNK_SIZE - 1, tl.int64)
            cm1_sub = cm1_pos // PAGE_SIZE
            cm1_tok = cm1_pos - cm1_sub * PAGE_SIZE
            cm1_page = tl.load(
                page_table_ptr + slot * stride_pt_b + (n_pages + cm1_sub) * stride_pt_p
            ).to(tl.int64)
            tl.store(
                y_pages_ptr
                + cm1_page * stride_yp_p
                + cm1_tok * stride_yp_t
                + v_offs * stride_yp_v,
                y_cm1.to(y_pages_ptr.dtype.element_ty),
                mask=v_mask,
            )

        # Shift 4-token sliding history in place
        hist_dtype = t_hist_ptr.dtype.element_ty
        tl.store(th_base + 0 * stride_th_s, h1.to(hist_dtype), mask=v_mask)
        tl.store(th_base + 1 * stride_th_s, h2.to(hist_dtype), mask=v_mask)
        tl.store(th_base + 2 * stride_th_s, h3.to(hist_dtype), mask=v_mask)
        tl.store(th_base + 3 * stride_th_s, t_cur.to(hist_dtype), mask=v_mask)

    @triton.jit
    def _flash_decode_prefix_split_kernel(
        q_ptr,
        kp_ptr,
        vp_ptr,
        part_acc_ptr,
        part_m_ptr,
        part_l_ptr,
        stride_qb,
        stride_qh,
        stride_qd,
        stride_kph,
        stride_kpn,
        stride_kpd,
        stride_vph,
        stride_vpn,
        stride_vpd,
        stride_pab,
        stride_pah,
        stride_pas,
        stride_pad,
        stride_pmb,
        stride_pmh,
        stride_pms,
        L_P,
        scale,
        GQA_GROUP: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_N: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
    ):
        """Pass 1 of Cascade FlashDecoding GQA: split shared prefix KV across NUM_SPLITS CTAs."""
        pid_b = tl.program_id(0).to(tl.int64)
        pid_hq = tl.program_id(1).to(tl.int64)
        pid_s = tl.program_id(2).to(tl.int64)
        pid_hkv = pid_hq // GQA_GROUP

        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < HEAD_DIM
        n_rel = tl.arange(0, BLOCK_N).to(tl.int64)

        blocks_total = (L_P + BLOCK_N - 1) // BLOCK_N
        blocks_per_split = (blocks_total + NUM_SPLITS - 1) // NUM_SPLITS
        blk_start = pid_s.to(tl.int32) * blocks_per_split
        blk_end = tl.minimum(blk_start + blocks_per_split, blocks_total)

        m_i = tl.full((), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((), dtype=tl.float32)
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

        if blk_start < blk_end:
            q_vec = tl.load(
                q_ptr + pid_b * stride_qb + pid_hq * stride_qh + d_offs * stride_qd,
                mask=d_mask,
                other=0.0,
            ).to(tl.float32)
            kp_base = kp_ptr + pid_hkv * stride_kph
            vp_base = vp_ptr + pid_hkv * stride_vph
            for blk in range(blk_start, blk_end):
                n_offs = (blk * BLOCK_N) + n_rel
                n_mask = n_offs < L_P
                k_tile = tl.load(
                    kp_base + n_offs[:, None] * stride_kpn + d_offs[None, :] * stride_kpd,
                    mask=n_mask[:, None] & d_mask[None, :],
                    other=0.0,
                    eviction_policy="evict_last",
                ).to(tl.float32)
                scores = tl.sum(k_tile * q_vec[None, :], axis=1) * scale
                scores = tl.where(n_mask, scores, -float("inf"))

                m_blk = tl.max(scores, axis=0)
                m_new = tl.maximum(m_i, m_blk)
                safe_m_new = tl.where(m_new == -float("inf"), 0.0, m_new)
                alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - safe_m_new))
                p = tl.where(n_mask, tl.exp(scores - safe_m_new), 0.0)

                v_tile = tl.load(
                    vp_base + n_offs[:, None] * stride_vpn + d_offs[None, :] * stride_vpd,
                    mask=n_mask[:, None] & d_mask[None, :],
                    other=0.0,
                    eviction_policy="evict_last",
                ).to(tl.float32)
                acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
                l_i = l_i * alpha + tl.sum(p, axis=0)
                m_i = m_new

        pa_ptr = (
            part_acc_ptr
            + pid_b * stride_pab
            + pid_hq * stride_pah
            + pid_s * stride_pas
            + d_offs * stride_pad
        )
        tl.store(pa_ptr, acc, mask=d_mask)
        pm_off = pid_b * stride_pmb + pid_hq * stride_pmh + pid_s * stride_pms
        tl.store(part_m_ptr + pm_off, m_i)
        tl.store(part_l_ptr + pm_off, l_i)

    @triton.jit
    def _flash_decode_prefix_suffix_reduce_kernel(
        q_ptr,
        ks_ptr,
        vs_ptr,
        suffix_lens_ptr,
        suffix_mask_ptr,
        part_acc_ptr,
        part_m_ptr,
        part_l_ptr,
        out_ptr,
        stride_qb,
        stride_qh,
        stride_qd,
        stride_ksb,
        stride_ksh,
        stride_ksn,
        stride_ksd,
        stride_vsb,
        stride_vsh,
        stride_vsn,
        stride_vsd,
        stride_smb,
        stride_smn,
        stride_pab,
        stride_pah,
        stride_pas,
        stride_pad,
        stride_pmb,
        stride_pmh,
        stride_pms,
        stride_ob,
        stride_oh,
        stride_od,
        L_S,
        scale,
        GQA_GROUP: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_N: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        HAS_SUFFIX: tl.constexpr,
        USE_SUFFIX_MASK: tl.constexpr,
    ):
        """Pass 2 of Cascade FlashDecoding GQA: combine prefix splits + private suffix online LSE."""
        pid_b = tl.program_id(0).to(tl.int64)
        pid_hq = tl.program_id(1).to(tl.int64)
        pid_hkv = pid_hq // GQA_GROUP

        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < HEAD_DIM

        m_i = tl.full((), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((), dtype=tl.float32)
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

        # Combine NUM_SPLITS prefix online-softmax partials
        pa_base = part_acc_ptr + pid_b * stride_pab + pid_hq * stride_pah + d_offs * stride_pad
        pm_base = part_m_ptr + pid_b * stride_pmb + pid_hq * stride_pmh
        pl_base = part_l_ptr + pid_b * stride_pmb + pid_hq * stride_pmh
        for s in range(0, NUM_SPLITS):
            s_i64 = tl.full((), s, tl.int64)
            m_s = tl.load(pm_base + s_i64 * stride_pms)
            l_s = tl.load(pl_base + s_i64 * stride_pms)
            if l_s > 0.0:
                acc_s = tl.load(pa_base + s_i64 * stride_pas, mask=d_mask, other=0.0)
                m_new = tl.maximum(m_i, m_s)
                safe_m_new = tl.where(m_new == -float("inf"), 0.0, m_new)
                alpha_i = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - safe_m_new))
                alpha_s = tl.exp(m_s - safe_m_new)
                acc = acc * alpha_i + acc_s * alpha_s
                l_i = l_i * alpha_i + l_s * alpha_s
                m_i = m_new

        # Fold in per-request private suffix KV with exact online LSE rescaling
        if HAS_SUFFIX:
            n_rel = tl.arange(0, BLOCK_N).to(tl.int64)
            q_vec = tl.load(
                q_ptr + pid_b * stride_qb + pid_hq * stride_qh + d_offs * stride_qd,
                mask=d_mask,
                other=0.0,
            ).to(tl.float32)
            ks_base = ks_ptr + pid_b * stride_ksb + pid_hkv * stride_ksh
            vs_base = vs_ptr + pid_b * stride_vsb + pid_hkv * stride_vsh
            suf_len = L_S if USE_SUFFIX_MASK else tl.load(suffix_lens_ptr + pid_b)
            n_blocks = (L_S + BLOCK_N - 1) // BLOCK_N
            for blk in range(0, n_blocks):
                n_offs = (blk * BLOCK_N) + n_rel
                if USE_SUFFIX_MASK:
                    in_bounds = n_offs < L_S
                    sm = tl.load(
                        suffix_mask_ptr + pid_b * stride_smb + n_offs * stride_smn,
                        mask=in_bounds,
                        other=0,
                    )
                    n_mask = in_bounds & (sm != 0)
                else:
                    n_mask = (n_offs < L_S) & (n_offs < suf_len.to(tl.int64))
                k_tile = tl.load(
                    ks_base + n_offs[:, None] * stride_ksn + d_offs[None, :] * stride_ksd,
                    mask=n_mask[:, None] & d_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                scores = tl.sum(k_tile * q_vec[None, :], axis=1) * scale
                scores = tl.where(n_mask, scores, -float("inf"))

                m_blk = tl.max(scores, axis=0)
                m_new = tl.maximum(m_i, m_blk)
                safe_m_new = tl.where(m_new == -float("inf"), 0.0, m_new)
                alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - safe_m_new))
                p = tl.where(n_mask, tl.exp(scores - safe_m_new), 0.0)

                v_tile = tl.load(
                    vs_base + n_offs[:, None] * stride_vsn + d_offs[None, :] * stride_vsd,
                    mask=n_mask[:, None] & d_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
                l_i = l_i * alpha + tl.sum(p, axis=0)
                m_i = m_new

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        o_ptrs = out_ptr + pid_b * stride_ob + pid_hq * stride_oh + d_offs * stride_od
        tl.store(o_ptrs, (acc * inv_l).to(out_ptr.dtype.element_ty), mask=d_mask)

    @triton.jit
    def _paged_primal_fp32_ptr_readout_kernel(
        z_ptr,
        ptrs_layer_ptr,
        slot_ids_ptr,
        out_ptr,
        stride_zb,
        stride_zk,
        stride_p,
        stride_ob,
        stride_om,
        D_MODEL: tl.constexpr,
        D_FF: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Kernel 1: NULL-safe int64 pointer-table FP32 GEMV readout (CUDA-Graph-safe).

        Computes out[b, m] = sum_k W_slot[m, k] * z[b, k] in FP32 where W_slot is loaded
        via int64 ptrs_layer[slot_ids[b]]. When ptr == 0 (cid == 0, anchor == 0, or pad_slot),
        skips HBM loads completely and writes exact 0.0.
        """
        pid_b = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)

        slot = tl.load(slot_ids_ptr + pid_b).to(tl.int64)
        raw_ptr = tl.load(ptrs_layer_ptr + slot * stride_p).to(tl.int64)

        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        m_mask = m_offs < D_MODEL

        acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        if raw_ptr != 0:
            w_ptr = tl.cast(raw_ptr, tl.pointer_type(tl.float32))
            k_rel = tl.arange(0, BLOCK_K).to(tl.int64)
            w_base = w_ptr + m_offs[:, None] * D_FF
            z_base = z_ptr + pid_b * stride_zb
            for k_start in range(0, D_FF, BLOCK_K):
                k_offs = k_start + k_rel
                k_mask = k_offs < D_FF
                z_k = tl.load(
                    z_base + k_offs * stride_zk,
                    mask=k_mask,
                    other=0.0,
                    eviction_policy="evict_last",
                ).to(tl.float32)
                w_tile = tl.load(
                    w_base + k_offs[None, :],
                    mask=m_mask[:, None] & k_mask[None, :],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                acc += tl.sum(w_tile * z_k[None, :], axis=1)

        out_ptrs = out_ptr + pid_b * stride_ob + m_offs * stride_om
        tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=m_mask)

    @triton.jit
    def _paged_primal_bf16_ptr_readout_kernel(
        z_ptr,
        ptrs_layer_ptr,
        slot_ids_ptr,
        out_ptr,
        stride_zb,
        stride_zk,
        stride_p,
        stride_ob,
        stride_om,
        D_MODEL: tl.constexpr,
        D_FF: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Kernel 2: NULL-safe int64 pointer-table BF16 GEMV + FP32 accumulation (CUDA-Graph-safe).

        Shared symmetrically by DualPage Track T1 primal anchor readout and CoW-RW-TTT-BF16.
        When ptr == 0 (e.g., pad_slot), skips HBM loads and writes exact 0.0.
        """
        pid_b = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)

        slot = tl.load(slot_ids_ptr + pid_b).to(tl.int64)
        raw_ptr = tl.load(ptrs_layer_ptr + slot * stride_p).to(tl.int64)

        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        m_mask = m_offs < D_MODEL

        acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        if raw_ptr != 0:
            w_ptr = tl.cast(raw_ptr, tl.pointer_type(tl.bfloat16))
            k_rel = tl.arange(0, BLOCK_K).to(tl.int64)
            w_base = w_ptr + m_offs[:, None] * D_FF
            z_base = z_ptr + pid_b * stride_zb
            for k_start in range(0, D_FF, BLOCK_K):
                k_offs = k_start + k_rel
                k_mask = k_offs < D_FF
                z_k = tl.load(
                    z_base + k_offs * stride_zk,
                    mask=k_mask,
                    other=0.0,
                    eviction_policy="evict_last",
                ).to(tl.float32)
                w_tile = tl.load(
                    w_base + k_offs[None, :],
                    mask=m_mask[:, None] & k_mask[None, :],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                acc += tl.sum(w_tile * z_k[None, :], axis=1)

        out_ptrs = out_ptr + pid_b * stride_ob + m_offs * stride_om
        tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=m_mask)

    @triton.jit
    def _paged_primal_block_gemm_ptr_kernel(
        z_ptr,
        ptrs_layer_ptr,
        slot_id_dev_ptr,
        out_ptr,
        S_LEN,
        stride_zm,
        stride_zk,
        stride_p,
        stride_om,
        stride_on,
        D_MODEL: tl.constexpr,
        D_FF: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        IS_FP32: tl.constexpr,
    ):
        """Prefill Tensor Core pointer-indirect block GEMM: [S, D_FF] @ W_slot[D_MODEL, D_FF]^T.

        Designed for B=1 chunked prefill (e.g. S=256 inside static Prefill CUDA Graph).
        NULL-safe (ptr == 0 writes exact 0.0). Supports BF16 Tensor Core tl.dot and
        exact IEEE FP32 tl.dot (<1e-4 accuracy gate).
        """
        pid_m = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)

        slot = tl.load(slot_id_dev_ptr).to(tl.int64)
        raw_ptr = tl.load(ptrs_layer_ptr + slot * stride_p).to(tl.int64)

        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        m_mask = m_offs < S_LEN
        n_mask = n_offs < D_MODEL

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        if raw_ptr != 0:
            k_rel = tl.arange(0, BLOCK_K).to(tl.int64)
            if IS_FP32:
                w_ptr = tl.cast(raw_ptr, tl.pointer_type(tl.float32))
                for k_start in range(0, D_FF, BLOCK_K):
                    k_offs = k_start + k_rel
                    k_mask = k_offs < D_FF
                    a_tile = tl.load(
                        z_ptr + m_offs[:, None] * stride_zm + k_offs[None, :] * stride_zk,
                        mask=m_mask[:, None] & k_mask[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    b_tile = tl.load(
                        w_ptr + n_offs[None, :] * D_FF + k_offs[:, None],
                        mask=k_mask[:, None] & n_mask[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    acc = tl.dot(a_tile, b_tile, acc=acc, input_precision="ieee")
            else:
                w_ptr = tl.cast(raw_ptr, tl.pointer_type(tl.bfloat16))
                for k_start in range(0, D_FF, BLOCK_K):
                    k_offs = k_start + k_rel
                    k_mask = k_offs < D_FF
                    a_tile = tl.load(
                        z_ptr + m_offs[:, None] * stride_zm + k_offs[None, :] * stride_zk,
                        mask=m_mask[:, None] & k_mask[None, :],
                        other=0.0,
                    ).to(tl.bfloat16)
                    b_tile = tl.load(
                        w_ptr + n_offs[None, :] * D_FF + k_offs[:, None],
                        mask=k_mask[:, None] & n_mask[None, :],
                        other=0.0,
                    ).to(tl.bfloat16)
                    acc = tl.dot(a_tile, b_tile, acc=acc)

        out_ptrs = out_ptr + m_offs[:, None] * stride_om + n_offs[None, :] * stride_on
        tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])

    @triton.jit
    def _flash_decode_multiprefix_split_kernel(
        q_ptr,
        prefix_k_ptrs_ptr,
        prefix_v_ptrs_ptr,
        prefix_lens_ptr,
        slot_prefix_idx_ptr,
        slot_ids_ptr,
        part_acc_ptr,
        part_m_ptr,
        part_l_ptr,
        stride_qb,
        stride_qh,
        stride_qd,
        stride_pab,
        stride_pah,
        stride_pas,
        stride_pad,
        stride_pmb,
        stride_pmh,
        stride_pms,
        scale,
        GQA_GROUP: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_N: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
    ):
        """Kernel 3: Branchless multi-prefix heterogeneous-length GQA FlashDecoding split.

        Uses static device pointer tables `prefix_k_ptrs_layer[max_prefixes]` and
        `prefix_v_ptrs_layer[max_prefixes]` (each pointing to contiguous `[H_kv, L_p, D]`
        matching `q.dtype`) plus `prefix_lens_dev[max_prefixes]` and
        `slot_prefix_idx[max_slots]`. NULL-safe: `slot_prefix_idx < 0`, `p_len <= 0`,
        or `ptr == 0` skips HBM loads and writes `(acc=0, m=-inf, l=0)`.
        """
        pid_b = tl.program_id(0).to(tl.int64)
        pid_hq = tl.program_id(1).to(tl.int64)
        pid_s = tl.program_id(2).to(tl.int64)
        pid_hkv = pid_hq // GQA_GROUP

        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < HEAD_DIM

        slot = tl.load(slot_ids_ptr + pid_b).to(tl.int64)
        pref_idx = tl.load(slot_prefix_idx_ptr + slot).to(tl.int64)

        m_i = tl.full((), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((), dtype=tl.float32)
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

        if pref_idx >= 0:
            p_len = tl.load(prefix_lens_ptr + pref_idx).to(tl.int32)
            raw_kp = tl.load(prefix_k_ptrs_ptr + pref_idx).to(tl.int64)
            raw_vp = tl.load(prefix_v_ptrs_ptr + pref_idx).to(tl.int64)
            has_kv = (p_len > 0) & (raw_kp != 0) & (raw_vp != 0)
            if has_kv:
                blocks_total = (p_len + BLOCK_N - 1) // BLOCK_N
                blocks_per_split = (blocks_total + NUM_SPLITS - 1) // NUM_SPLITS
                blk_start = pid_s.to(tl.int32) * blocks_per_split
                blk_end = tl.minimum(blk_start + blocks_per_split, blocks_total)
                if blk_start < blk_end:
                    kp_ptr = tl.cast(raw_kp, q_ptr.dtype)
                    vp_ptr = tl.cast(raw_vp, q_ptr.dtype)
                    q_vec = tl.load(
                        q_ptr + pid_b * stride_qb + pid_hq * stride_qh + d_offs * stride_qd,
                        mask=d_mask,
                        other=0.0,
                    ).to(tl.float32)
                    p_len_i64 = p_len.to(tl.int64)
                    head_off = pid_hkv * p_len_i64 * HEAD_DIM
                    kp_base = kp_ptr + head_off
                    vp_base = vp_ptr + head_off
                    n_rel = tl.arange(0, BLOCK_N).to(tl.int64)
                    for blk in range(blk_start, blk_end):
                        n_offs = blk.to(tl.int64) * BLOCK_N + n_rel
                        n_mask = n_offs < p_len_i64
                        kv_offs = n_offs[:, None] * HEAD_DIM + d_offs[None, :]
                        k_tile = tl.load(
                            kp_base + kv_offs,
                            mask=n_mask[:, None] & d_mask[None, :],
                            other=0.0,
                            eviction_policy="evict_last",
                        ).to(tl.float32)
                        scores = tl.sum(k_tile * q_vec[None, :], axis=1) * scale
                        scores = tl.where(n_mask, scores, -float("inf"))

                        m_blk = tl.max(scores, axis=0)
                        m_new = tl.maximum(m_i, m_blk)
                        safe_m_new = tl.where(m_new == -float("inf"), 0.0, m_new)
                        alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - safe_m_new))
                        p = tl.where(n_mask, tl.exp(scores - safe_m_new), 0.0)

                        v_tile = tl.load(
                            vp_base + kv_offs,
                            mask=n_mask[:, None] & d_mask[None, :],
                            other=0.0,
                            eviction_policy="evict_last",
                        ).to(tl.float32)
                        acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
                        l_i = l_i * alpha + tl.sum(p, axis=0)
                        m_i = m_new

        pa_ptr = (
            part_acc_ptr
            + pid_b * stride_pab
            + pid_hq * stride_pah
            + pid_s * stride_pas
            + d_offs * stride_pad
        )
        tl.store(pa_ptr, acc, mask=d_mask)
        pm_off = pid_b * stride_pmb + pid_hq * stride_pmh + pid_s * stride_pms
        tl.store(part_m_ptr + pm_off, m_i)
        tl.store(part_l_ptr + pm_off, l_i)

    @triton.jit
    def _flash_decode_indexed_suffix_reduce_kernel(
        q_ptr,
        ks_ptr,
        vs_ptr,
        suffix_lens_ptr,
        slot_ids_ptr,
        part_acc_ptr,
        part_m_ptr,
        part_l_ptr,
        out_ptr,
        stride_qb,
        stride_qh,
        stride_qd,
        stride_ksb,
        stride_ksh,
        stride_ksn,
        stride_ksd,
        stride_vsb,
        stride_vsh,
        stride_vsn,
        stride_vsd,
        stride_pab,
        stride_pah,
        stride_pas,
        stride_pad,
        stride_pmb,
        stride_pmh,
        stride_pms,
        stride_ob,
        stride_oh,
        stride_od,
        MAX_SUFFIX_LEN,
        scale,
        GQA_GROUP: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_N: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        HAS_PREFIX: tl.constexpr,
        SUFFIX_LEN_ADD: tl.constexpr = 0,
    ):
        """Kernel 4: Slot-indexed 4D suffix KV reduce + exact online LSE merge (zero index_select).

        Indexes 4D `k_suffix/v_suffix[max_slots, H_kv, max_suffix_len, D]` AND
        `suffix_lens[max_slots]` directly via `slot = tl.load(slot_ids_ptr + pid_b)`.
        Uses dynamic loop bound `n_blocks = (suf_len + BLOCK_N - 1) // BLOCK_N`.
        Handles no-prefix (`HAS_PREFIX=False` or `part_l == 0 / part_m == -inf`) seamlessly.
        """
        pid_b = tl.program_id(0).to(tl.int64)
        pid_hq = tl.program_id(1).to(tl.int64)
        pid_hkv = pid_hq // GQA_GROUP

        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < HEAD_DIM
        slot = tl.load(slot_ids_ptr + pid_b).to(tl.int64)

        m_i = tl.full((), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((), dtype=tl.float32)
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

        if HAS_PREFIX:
            pa_base = part_acc_ptr + pid_b * stride_pab + pid_hq * stride_pah + d_offs * stride_pad
            pm_base = part_m_ptr + pid_b * stride_pmb + pid_hq * stride_pmh
            pl_base = part_l_ptr + pid_b * stride_pmb + pid_hq * stride_pmh
            for s in range(0, NUM_SPLITS):
                s_i64 = tl.full((), s, tl.int64)
                m_s = tl.load(pm_base + s_i64 * stride_pms)
                l_s = tl.load(pl_base + s_i64 * stride_pms)
                if l_s > 0.0:
                    acc_s = tl.load(pa_base + s_i64 * stride_pas, mask=d_mask, other=0.0)
                    m_new = tl.maximum(m_i, m_s)
                    safe_m_new = tl.where(m_new == -float("inf"), 0.0, m_new)
                    alpha_i = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - safe_m_new))
                    alpha_s = tl.where(m_s == -float("inf"), 0.0, tl.exp(m_s - safe_m_new))
                    acc = acc * alpha_i + acc_s * alpha_s
                    l_i = l_i * alpha_i + l_s * alpha_s
                    m_i = m_new

        suf_len = tl.load(suffix_lens_ptr + slot).to(tl.int32) + SUFFIX_LEN_ADD
        suf_len = tl.minimum(suf_len, MAX_SUFFIX_LEN)
        if suf_len > 0:
            n_rel = tl.arange(0, BLOCK_N).to(tl.int64)
            q_vec = tl.load(
                q_ptr + pid_b * stride_qb + pid_hq * stride_qh + d_offs * stride_qd,
                mask=d_mask,
                other=0.0,
            ).to(tl.float32)
            ks_base = ks_ptr + slot * stride_ksb + pid_hkv * stride_ksh
            vs_base = vs_ptr + slot * stride_vsb + pid_hkv * stride_vsh
            suf_len_i64 = suf_len.to(tl.int64)
            n_blocks = (suf_len + BLOCK_N - 1) // BLOCK_N
            for blk in range(0, n_blocks):
                n_offs = blk.to(tl.int64) * BLOCK_N + n_rel
                n_mask = n_offs < suf_len_i64
                k_tile = tl.load(
                    ks_base + n_offs[:, None] * stride_ksn + d_offs[None, :] * stride_ksd,
                    mask=n_mask[:, None] & d_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                scores = tl.sum(k_tile * q_vec[None, :], axis=1) * scale
                scores = tl.where(n_mask, scores, -float("inf"))

                m_blk = tl.max(scores, axis=0)
                m_new = tl.maximum(m_i, m_blk)
                safe_m_new = tl.where(m_new == -float("inf"), 0.0, m_new)
                alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - safe_m_new))
                p = tl.where(n_mask, tl.exp(scores - safe_m_new), 0.0)

                v_tile = tl.load(
                    vs_base + n_offs[:, None] * stride_vsn + d_offs[None, :] * stride_vsd,
                    mask=n_mask[:, None] & d_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
                l_i = l_i * alpha + tl.sum(p, axis=0)
                m_i = m_new

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        o_ptrs = out_ptr + pid_b * stride_ob + pid_hq * stride_oh + d_offs * stride_od
        tl.store(o_ptrs, (acc * inv_l).to(out_ptr.dtype.element_ty), mask=d_mask)

    @triton.jit
    def _scatter_prefill_suffix_kv_kernel(
        k_new_ptr,
        v_new_ptr,
        ks_ptr,
        vs_ptr,
        slot_id_dev_ptr,
        suffix_len_before_dev_ptr,
        valid_s_dev_ptr,
        stride_knh,
        stride_kns,
        stride_knd,
        stride_vnh,
        stride_vns,
        stride_vnd,
        stride_ksb,
        stride_ksh,
        stride_ksn,
        stride_ksd,
        stride_vsb,
        stride_vsh,
        stride_vsn,
        stride_vsd,
        S_LEN,
        MAX_SUFFIX_LEN,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """CUDA-Graph-safe bounded scatter of `[H_kv, S, D]` into 4D suffix KV for `pos < valid_s_dev`."""
        pid_h = tl.program_id(0).to(tl.int64)
        pid_s = tl.program_id(1).to(tl.int64)
        valid_s = tl.minimum(tl.load(valid_s_dev_ptr).to(tl.int32), S_LEN)
        if pid_s >= valid_s.to(tl.int64):
            return
        slot = tl.load(slot_id_dev_ptr).to(tl.int64)
        suf_before = tl.maximum(tl.load(suffix_len_before_dev_ptr).to(tl.int32), 0).to(tl.int64)
        dst_pos = suf_before + pid_s
        if dst_pos >= MAX_SUFFIX_LEN:
            return
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < HEAD_DIM
        k_val = tl.load(
            k_new_ptr + pid_h * stride_knh + pid_s * stride_kns + d_offs * stride_knd,
            mask=d_mask,
            other=0.0,
        )
        v_val = tl.load(
            v_new_ptr + pid_h * stride_vnh + pid_s * stride_vns + d_offs * stride_vnd,
            mask=d_mask,
            other=0.0,
        )
        tl.store(
            ks_ptr
            + slot * stride_ksb
            + pid_h * stride_ksh
            + dst_pos * stride_ksn
            + d_offs * stride_ksd,
            k_val.to(ks_ptr.dtype.element_ty),
            mask=d_mask,
        )
        tl.store(
            vs_ptr
            + slot * stride_vsb
            + pid_h * stride_vsh
            + dst_pos * stride_vsn
            + d_offs * stride_vsd,
            v_val.to(vs_ptr.dtype.element_ty),
            mask=d_mask,
        )

    @triton.jit
    def _flash_prefill_multiprefix_2pass_kernel(
        q_ptr,
        prefix_k_ptrs_ptr,
        prefix_v_ptrs_ptr,
        prefix_lens_ptr,
        slot_prefix_idx_ptr,
        ks_ptr,
        vs_ptr,
        slot_id_dev_ptr,
        suffix_len_before_dev_ptr,
        valid_s_dev_ptr,
        out_ptr,
        stride_qh,
        stride_qm,
        stride_qd,
        stride_ksb,
        stride_ksh,
        stride_ksn,
        stride_ksd,
        stride_vsb,
        stride_vsh,
        stride_vsn,
        stride_vsd,
        stride_oh,
        stride_om,
        stride_od,
        S_LEN,
        MAX_SUFFIX_LEN,
        scale,
        GQA_GROUP: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_PREFIX: tl.constexpr,
        IS_FP32: tl.constexpr,
    ):
        """Kernel 5: 2-Pass register-resident online-LSE chunked prefill FlashAttention.

        Handles static `S=256` (inside Prefill CUDA Graph) and general `Q_tile` lengths:
        - `valid_s_dev: int32[1]` keeps padded tail chunks (`1 <= valid_s < S`) inside CG.
        - Pass 1: Non-causal FA over shared `prefix_k/v` (skipped if `slot_prefix_idx < 0` or `ptr == 0`).
        - Pass 2: Causal FA over `k_suffix/v_suffix[slot, :suffix_len_before + valid_s]`, merging
          directly into the same `(m_i, l_i, acc)` FP32 registers (zero boolean mask allocation).
        """
        pid_m = tl.program_id(0).to(tl.int64)
        pid_hq = tl.program_id(1).to(tl.int64)
        pid_hkv = pid_hq // GQA_GROUP

        q_start = (pid_m * BLOCK_M).to(tl.int32)
        q_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        d_offs = tl.arange(0, BLOCK_D).to(tl.int64)
        d_mask = d_offs < HEAD_DIM
        q_store_mask = q_offs < S_LEN

        raw_valid_s = tl.load(valid_s_dev_ptr).to(tl.int32)
        valid_s = tl.maximum(tl.minimum(raw_valid_s, S_LEN), 0)

        acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

        if q_start < valid_s:
            q_valid_mask = q_offs < valid_s.to(tl.int64)
            q_tile = tl.load(
                q_ptr + pid_hq * stride_qh + q_offs[:, None] * stride_qm + d_offs[None, :] * stride_qd,
                mask=q_valid_mask[:, None] & d_mask[None, :],
                other=0.0,
            ).to(ks_ptr.dtype.element_ty)

            m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
            l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)

            slot = tl.load(slot_id_dev_ptr).to(tl.int64)
            n_rel = tl.arange(0, BLOCK_N).to(tl.int64)

            # Pass 1: Shared Prefix KV (non-causal)
            if HAS_PREFIX:
                pref_idx = tl.load(slot_prefix_idx_ptr + slot).to(tl.int64)
                if pref_idx >= 0:
                    p_len = tl.load(prefix_lens_ptr + pref_idx).to(tl.int32)
                    raw_kp = tl.load(prefix_k_ptrs_ptr + pref_idx).to(tl.int64)
                    raw_vp = tl.load(prefix_v_ptrs_ptr + pref_idx).to(tl.int64)
                    has_pref_kv = (p_len > 0) & (raw_kp != 0) & (raw_vp != 0)
                    if has_pref_kv:
                        kp_ptr = tl.cast(raw_kp, ks_ptr.dtype)
                        vp_ptr = tl.cast(raw_vp, vs_ptr.dtype)
                        p_len_i64 = p_len.to(tl.int64)
                        head_off = pid_hkv * p_len_i64 * HEAD_DIM
                        kp_base = kp_ptr + head_off
                        vp_base = vp_ptr + head_off
                        n_p_blocks = (p_len + BLOCK_N - 1) // BLOCK_N
                        for blk in range(0, n_p_blocks):
                            n_offs = blk.to(tl.int64) * BLOCK_N + n_rel
                            n_mask = n_offs < p_len_i64
                            kv_offs = n_offs[:, None] * HEAD_DIM + d_offs[None, :]
                            k_tile = tl.load(
                                kp_base + kv_offs,
                                mask=n_mask[:, None] & d_mask[None, :],
                                other=0.0,
                            )
                            if IS_FP32:
                                qk = tl.dot(
                                    q_tile,
                                    tl.trans(k_tile),
                                    input_precision="ieee",
                                    out_dtype=tl.float32,
                                )
                            else:
                                qk = tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32)
                            qk = qk * scale
                            p_mask = n_mask[None, :] & q_valid_mask[:, None]
                            qk = tl.where(p_mask, qk, -float("inf"))

                            m_blk = tl.max(qk, axis=1)
                            m_new = tl.maximum(m_i, m_blk)
                            safe_m_new = tl.where(m_new == -float("inf"), 0.0, m_new)
                            alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - safe_m_new))
                            p = tl.where(p_mask, tl.exp(qk - safe_m_new[:, None]), 0.0)
                            l_i = l_i * alpha + tl.sum(p, axis=1)
                            acc = acc * alpha[:, None]

                            v_tile = tl.load(
                                vp_base + kv_offs,
                                mask=n_mask[:, None] & d_mask[None, :],
                                other=0.0,
                            )
                            if IS_FP32:
                                acc = tl.dot(
                                    p.to(tl.float32),
                                    v_tile,
                                    acc=acc,
                                    input_precision="ieee",
                                )
                            else:
                                acc = tl.dot(p.to(vs_ptr.dtype.element_ty), v_tile, acc=acc)
                            m_i = m_new

            # Pass 2: Private Suffix KV (causal, online LSE merged into same FP32 registers)
            suf_before = tl.maximum(tl.load(suffix_len_before_dev_ptr).to(tl.int32), 0)
            total_suf = tl.minimum(suf_before + valid_s, MAX_SUFFIX_LEN)
            q_max_valid = tl.minimum(q_start + BLOCK_M - 1, valid_s - 1)
            cta_kv_end = tl.minimum(suf_before + q_max_valid + 1, total_suf)
            if cta_kv_end > 0:
                ks_base = ks_ptr + slot * stride_ksb + pid_hkv * stride_ksh
                vs_base = vs_ptr + slot * stride_vsb + pid_hkv * stride_vsh
                total_suf_i64 = total_suf.to(tl.int64)
                q_suf_pos = suf_before.to(tl.int64) + q_offs
                n_s_blocks = (cta_kv_end + BLOCK_N - 1) // BLOCK_N
                for blk in range(0, n_s_blocks):
                    n_offs = blk.to(tl.int64) * BLOCK_N + n_rel
                    n_in_bounds = n_offs < total_suf_i64
                    k_tile = tl.load(
                        ks_base + n_offs[:, None] * stride_ksn + d_offs[None, :] * stride_ksd,
                        mask=n_in_bounds[:, None] & d_mask[None, :],
                        other=0.0,
                    )
                    if IS_FP32:
                        qk = tl.dot(
                            q_tile,
                            tl.trans(k_tile),
                            input_precision="ieee",
                            out_dtype=tl.float32,
                        )
                    else:
                        qk = tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32)
                    qk = qk * scale
                    causal_mask = (
                        n_in_bounds[None, :]
                        & (n_offs[None, :] <= q_suf_pos[:, None])
                        & q_valid_mask[:, None]
                    )
                    qk = tl.where(causal_mask, qk, -float("inf"))

                    m_blk = tl.max(qk, axis=1)
                    m_new = tl.maximum(m_i, m_blk)
                    safe_m_new = tl.where(m_new == -float("inf"), 0.0, m_new)
                    alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - safe_m_new))
                    p = tl.where(causal_mask, tl.exp(qk - safe_m_new[:, None]), 0.0)
                    l_i = l_i * alpha + tl.sum(p, axis=1)
                    acc = acc * alpha[:, None]

                    v_tile = tl.load(
                        vs_base + n_offs[:, None] * stride_vsn + d_offs[None, :] * stride_vsd,
                        mask=n_in_bounds[:, None] & d_mask[None, :],
                        other=0.0,
                    )
                    if IS_FP32:
                        acc = tl.dot(
                            p.to(tl.float32),
                            v_tile,
                            acc=acc,
                            input_precision="ieee",
                        )
                    else:
                        acc = tl.dot(p.to(vs_ptr.dtype.element_ty), v_tile, acc=acc)
                    m_i = m_new

            inv_l = tl.where((l_i > 0.0) & q_valid_mask, 1.0 / l_i, 0.0)
            acc = acc * inv_l[:, None]

        o_ptrs = out_ptr + pid_hq * stride_oh + q_offs[:, None] * stride_om + d_offs[None, :] * stride_od
        tl.store(o_ptrs, acc.to(out_ptr.dtype.element_ty), mask=q_store_mask[:, None] & d_mask[None, :])


def _flash_dual_ttt_pytorch_fallback(
    z: torch.Tensor,
    z_pages: torch.Tensor,
    y_pages: torch.Tensor,
    eta_pages: torch.Tensor,
    page_table: torch.Tensor,
    num_committed_pages: torch.Tensor,
    slot_ids: torch.Tensor,
    out_dtype: Optional[torch.dtype] = None,
    slot_eta_table: Optional[torch.Tensor] = None,
    subpages_per_chunk: int = 1,
) -> torch.Tensor:
    """Exact PyTorch FP32-accumulated reference implementation of FlashDualTTT."""
    B, _ = z.shape
    d_model = y_pages.shape[-1]
    target_dtype = z.dtype if out_dtype is None else out_dtype
    out = torch.zeros((B, d_model), device=z.device, dtype=torch.float32)

    z_f = z.float()
    slots = slot_ids.to(torch.long)
    counts = num_committed_pages.index_select(0, slots)
    max_p = int(counts.max().item()) if B > 0 else 0
    if max_p == 0:
        return out.to(target_dtype)

    sub = max(1, int(subpages_per_chunk))
    for b in range(B):
        s = int(slots[b].item())
        n_p = int(counts[b].item())
        if n_p <= 0:
            continue
        if slot_eta_table is not None:
            chunk_idx = torch.arange(n_p, device=z.device, dtype=torch.long) // sub
            eta_b = slot_eta_table[s].index_select(0, chunk_idx).float()
        else:
            pids_all = page_table[s, :n_p].to(torch.long)
            eta_b = eta_pages.index_select(0, pids_all).float()

        nz_mask = eta_b != 0.0
        if not bool(nz_mask.any().item()):
            continue
        nz_logical = torch.nonzero(nz_mask, as_tuple=False).flatten()
        pids = page_table[s].index_select(0, nz_logical).to(torch.long)
        eta_nz = eta_b.index_select(0, nz_logical)

        Z_b = z_pages.index_select(0, pids).float()
        Y_b = y_pages.index_select(0, pids).float()
        scores = torch.einsum("pcd,d->pc", Z_b, z_f[b]) * eta_nz[:, None]
        out[b] = torch.einsum("pc,pcd->d", scores, Y_b)

    return out.to(target_dtype)


def recommended_split_t(
    batch_size: int,
    *,
    d_ff: Optional[int] = None,
    d_model: Optional[int] = None,
) -> int:
    """Static CUDA-Graph-safe Split-T count targeting ~512 CTAs to saturate A100/G4/H100 SMs.

    For large-dimension models (e.g. Llama-3.1-8B `d_ff=14336, d_model=4096` or
    Qwen3-14B `d_ff=17408, d_model=5120`), scales `B <= 2` up to `128` CTAs to keep
    Hopper H100 (132 SMs) and Blackwell G4 (188 SMs) well utilized.
    """
    b = int(batch_size)
    is_large = (d_ff is not None and int(d_ff) >= 12288) or (
        d_model is not None and int(d_model) >= 4096
    )
    if is_large and b <= 2:
        return 128
    if b <= 8:
        return 64
    if b <= 16:
        return 32
    if b <= 32:
        return 16
    if b <= 64:
        return 8
    return 4


def select_flash_dual_ttt_config(
    batch_size: int,
    d_ff: int = 9728,
    d_model: int = 2560,
    page_size: int = 1024,
    *,
    split_t: Optional[int] = None,
    block_t: Optional[int] = None,
    block_k: Optional[int] = None,
    block_v: Optional[int] = None,
    num_warps: Optional[int] = None,
    num_stages: Optional[int] = None,
) -> Dict[str, int]:
    """Dimension-aware tile/split/warp/stage selector keeping SMEM compact and n_spills == 0.

    Targets L4 (SM 8.9), A100 (SM 8.0), H100 (SM 9.0), and G4 Blackwell (SM 12.0).
    When `d_ff >= 12288` or `d_model >= 4096` (e.g. Llama-3.1-8B `14336/4096`),
    defaults to `BLOCK_T=8, BLOCK_K=256, BLOCK_V=128, num_stages=2` (and `num_warps=8`
    if a caller explicitly passes wider tiles) to avoid register spilling and keep
    shared memory comfortably under 48 KB/CTA.
    """
    b = max(1, int(batch_size))
    df = int(d_ff)
    dm = int(d_model)
    ps = max(1, int(page_size))
    is_large = (df >= 12288) or (dm >= 4096)

    s_split = (
        recommended_split_t(b, d_ff=df, d_model=dm)
        if split_t is None
        else max(1, int(split_t))
    )

    if block_t is None:
        bt = 8
    else:
        bt = max(1, int(block_t))
    if ps < bt:
        bt = max(1, 1 << (ps.bit_length() - 1))

    if block_k is None:
        bk = 256 if is_large else 512
    else:
        bk = int(block_k)

    if block_v is None:
        bv = 128 if is_large else 256
    else:
        bv = int(block_v)

    if df < 64:
        bk = min(bk, 32)
    elif df < 128:
        bk = min(bk, 64)
    elif df < 256:
        bk = min(bk, 128)
    elif df < 512:
        bk = min(bk, 256)

    if dm < 64:
        bv = min(bv, 32)
    elif dm < 128:
        bv = min(bv, 64)
    elif dm < 256:
        bv = min(bv, 128)

    if num_stages is None:
        stages = 2 if is_large else 3
    else:
        stages = max(1, int(num_stages))

    if num_warps is None:
        warps = 8 if (is_large and (bt * bk >= 8 * 512 or bt * bv >= 8 * 256)) else 4
    else:
        warps = max(1, int(num_warps))

    tile_bytes_bf16 = max(bt * bk, bt * bv) * 2
    est_smem_bytes = tile_bytes_bf16 * stages + (bk + bv) * 4

    return {
        "split_t": s_split,
        "block_t": bt,
        "block_k": bk,
        "block_v": bv,
        "num_warps": warps,
        "num_stages": stages,
        "is_large_dim": int(is_large),
        "est_smem_bytes": int(est_smem_bytes),
    }


def flash_dual_ttt(
    z: torch.Tensor,
    z_pages: torch.Tensor,
    y_pages: torch.Tensor,
    eta_pages: torch.Tensor,
    page_table: torch.Tensor,
    num_committed_pages: torch.Tensor,
    slot_ids: Optional[torch.Tensor] = None,
    *,
    slot_eta_table: Optional[torch.Tensor] = None,
    subpages_per_chunk: int = 1,
    split_t: Optional[int] = None,
    block_t: Optional[int] = 8,
    block_k: Optional[int] = 512,
    block_v: Optional[int] = 256,
    num_warps: Optional[int] = None,
    num_stages: Optional[int] = None,
    partial_buf: Optional[torch.Tensor] = None,
    out_buf: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    force_pytorch: bool = False,
) -> torch.Tensor:
    """Compute Dual contraction u_b = sum_{p < m_b} eta_{b,p} * (z_b @ Z_p^T) @ Y_p.

    Supports both per-page `eta_pages` and per-request `slot_eta_table`
    (`[max_batch, max_chunks]`, indexed by `page_logical // subpages_per_chunk`)
    with exact zero-skipping before HBM page reads.
    Passing `block_t=None` / `block_k=None` / `block_v=None` enables automatic
    dimension-aware tile selection via `select_flash_dual_ttt_config`.
    """
    B, d_ff = z.shape
    _, page_size, d_model = y_pages.shape
    target_dtype = z.dtype if out_dtype is None else out_dtype
    tcfg = select_flash_dual_ttt_config(
        batch_size=B,
        d_ff=d_ff,
        d_model=d_model,
        page_size=page_size,
        split_t=split_t,
        block_t=block_t,
        block_k=block_k,
        block_v=block_v,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    s_split = tcfg["split_t"]
    sub = max(1, int(subpages_per_chunk))

    if slot_ids is None:
        slot_ids = torch.arange(B, device=z.device, dtype=torch.int32)
    else:
        slot_ids = slot_ids.to(device=z.device, dtype=torch.int32)

    use_triton = (
        TRITON_AVAILABLE
        and not force_pytorch
        and z.is_cuda
        and z_pages.is_cuda
        and y_pages.is_cuda
    )
    if not use_triton:
        res = _flash_dual_ttt_pytorch_fallback(
            z=z,
            z_pages=z_pages,
            y_pages=y_pages,
            eta_pages=eta_pages,
            page_table=page_table,
            num_committed_pages=num_committed_pages,
            slot_ids=slot_ids,
            out_dtype=target_dtype,
            slot_eta_table=slot_eta_table,
            subpages_per_chunk=sub,
        )
        if out_buf is not None:
            out_buf[:B].copy_(res)
            return out_buf[:B]
        return res

    z_c = z.contiguous()
    pt_i32 = page_table if page_table.dtype == torch.int32 else page_table.to(torch.int32)
    np_i32 = (
        num_committed_pages
        if num_committed_pages.dtype == torch.int32
        else num_committed_pages.to(torch.int32)
    )
    eta_f32 = eta_pages if eta_pages.dtype == torch.float32 else eta_pages.float()
    use_slot_eta = slot_eta_table is not None
    if use_slot_eta:
        se_f32 = (
            slot_eta_table
            if slot_eta_table.dtype == torch.float32
            else slot_eta_table.float()
        )
    else:
        se_f32 = eta_f32.view(1, -1)

    bt = tcfg["block_t"]
    bk = tcfg["block_k"]
    bv = tcfg["block_v"]
    split_warps = tcfg["num_warps"]
    split_stages = tcfg["num_stages"]

    if partial_buf is not None and partial_buf.ndim == 2 and partial_buf.shape[0] >= B * s_split and partial_buf.shape[1] >= d_model:
        partial = partial_buf[: B * s_split, :d_model].view(B, s_split, d_model)
    elif partial_buf is not None and partial_buf.ndim == 3 and partial_buf.shape[0] >= B and partial_buf.shape[1] >= s_split and partial_buf.shape[2] >= d_model:
        partial = partial_buf[:B, :s_split, :d_model]
    else:
        partial = torch.empty((B, s_split, d_model), device=z.device, dtype=torch.float32)

    if out_buf is None or out_buf.shape[0] < B or out_buf.dtype != target_dtype:
        out = torch.empty((B, d_model), device=z.device, dtype=target_dtype)
    else:
        out = out_buf[:B, :d_model]

    c1 = _flash_dual_ttt_split_kernel[(B, s_split)](
        z_c,
        z_pages,
        y_pages,
        eta_f32,
        se_f32,
        pt_i32,
        np_i32,
        slot_ids,
        partial,
        z_c.stride(0),
        z_c.stride(1),
        z_pages.stride(0),
        z_pages.stride(1),
        z_pages.stride(2),
        y_pages.stride(0),
        y_pages.stride(1),
        y_pages.stride(2),
        se_f32.stride(0),
        se_f32.stride(1),
        pt_i32.stride(0),
        pt_i32.stride(1),
        partial.stride(0),
        partial.stride(1),
        partial.stride(2),
        D_FF=d_ff,
        D_MODEL=d_model,
        CHUNK_SIZE=page_size,
        S_SPLIT=s_split,
        BLOCK_T=bt,
        BLOCK_K=bk,
        BLOCK_V=bv,
        SUBPAGES_PER_CHUNK=sub,
        USE_SLOT_ETA=use_slot_eta,
        num_warps=split_warps,
        num_stages=split_stages,
    )
    _record_triton_compiled(
        "flash_dual_ttt_split",
        c1,
        extra={
            "D_FF": d_ff,
            "D_MODEL": d_model,
            "CHUNK_SIZE": page_size,
            "SUBPAGES_PER_CHUNK": sub,
            "USE_SLOT_ETA": use_slot_eta,
            "S_SPLIT": s_split,
            "BLOCK_T": bt,
            "BLOCK_K": bk,
            "BLOCK_V": bv,
        },
    )

    grid_v = (d_model + bv - 1) // bv
    c2 = _flash_dual_ttt_reduce_kernel[(B, grid_v)](
        partial,
        np_i32,
        slot_ids,
        out,
        partial.stride(0),
        partial.stride(1),
        partial.stride(2),
        out.stride(0),
        out.stride(1),
        D_MODEL=d_model,
        CHUNK_SIZE=page_size,
        S_SPLIT=s_split,
        BLOCK_T=bt,
        BLOCK_V=bv,
        num_warps=4,
    )
    _record_triton_compiled(
        "flash_dual_ttt_reduce",
        c2,
        extra={"D_MODEL": d_model, "S_SPLIT": s_split, "BLOCK_V": bv},
    )
    return out


def paged_primal_fp32_readout(
    z: torch.Tensor,
    delta_pool: torch.Tensor,
    slot_ids: Optional[torch.Tensor] = None,
    *,
    index_map: Optional[torch.Tensor] = None,
    out_buf: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    block_m: int = 32,
    block_k: int = 256,
    force_pytorch: bool = False,
) -> torch.Tensor:
    """Fair high-bandwidth FP32 delta readout (supports indirect `index_map` for slabs).

    Computes out[b] = z[b].float() @ delta_pool[idx[b]].T where idx[b] is
    `index_map[slot_ids[b]]` if `index_map` is provided else `slot_ids[b]`.
    """
    B, d_ff = z.shape
    d_model = delta_pool.shape[1]
    target_dtype = z.dtype if out_dtype is None else out_dtype

    if slot_ids is None:
        slot_ids = torch.arange(B, device=z.device, dtype=torch.int32)
    else:
        slot_ids = slot_ids.to(device=z.device, dtype=torch.int32)

    use_index_map = index_map is not None
    use_triton = TRITON_AVAILABLE and not force_pytorch and z.is_cuda and delta_pool.is_cuda
    if not use_triton:
        pool_idx = (
            index_map.index_select(0, slot_ids.to(torch.long)).to(torch.long)
            if use_index_map and index_map is not None
            else slot_ids.to(torch.long)
        )
        deltas = delta_pool.index_select(0, pool_idx)
        res = torch.bmm(deltas.float(), z.float().unsqueeze(-1)).squeeze(-1).to(target_dtype)
        if out_buf is not None:
            out_buf[:B].copy_(res)
            return out_buf[:B]
        return res

    z_c = z.contiguous()
    if out_buf is None or out_buf.shape[0] < B or out_buf.dtype != target_dtype:
        out = torch.empty((B, d_model), device=z.device, dtype=target_dtype)
    else:
        out = out_buf[:B, :d_model]

    im_i32 = (
        (index_map if index_map.dtype == torch.int32 else index_map.to(torch.int32))
        if use_index_map and index_map is not None
        else slot_ids
    )

    bm = int(block_m)
    bk = int(block_k)
    if d_ff < 64:
        bk = 32
    elif d_ff < 128:
        bk = 64
    if d_model < 32:
        bm = 16

    grid_m = (d_model + bm - 1) // bm
    c = _paged_primal_fp32_readout_kernel[(B, grid_m)](
        z_c,
        delta_pool,
        slot_ids,
        im_i32,
        out,
        z_c.stride(0),
        z_c.stride(1),
        delta_pool.stride(0),
        delta_pool.stride(1),
        delta_pool.stride(2),
        out.stride(0),
        out.stride(1),
        D_MODEL=d_model,
        D_FF=d_ff,
        BLOCK_M=bm,
        BLOCK_K=bk,
        USE_INDEX_MAP=use_index_map,
        num_warps=4,
        num_stages=2,
    )
    _record_triton_compiled(
        "paged_primal_fp32_readout",
        c,
        extra={
            "D_MODEL": d_model,
            "D_FF": d_ff,
            "BLOCK_M": bm,
            "BLOCK_K": bk,
            "USE_INDEX_MAP": use_index_map,
        },
    )
    return out


def paged_anchor_bf16_readout(
    z: torch.Tensor,
    anchor_slab: torch.Tensor,
    anchor_ids: torch.Tensor,
    slot_ids: Optional[torch.Tensor] = None,
    *,
    out_buf: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    block_m: int = 32,
    block_k: int = 256,
    force_pytorch: bool = False,
) -> torch.Tensor:
    """Zero-host-sync multi-anchor BF16 GEMV readout with FP32 accumulation.

    Computes out[b, m] = sum_k anchor_slab[anchor_ids[slot_ids[b]], m, k] * z[b, k].
    Uses int64 pointer arithmetic so slabs exceeding 2^31 elements (e.g. 14B multi-anchor)
    never overflow.
    """
    B, d_ff = z.shape
    d_model = anchor_slab.shape[1]
    target_dtype = z.dtype if out_dtype is None else out_dtype

    if slot_ids is None:
        slot_ids = torch.arange(B, device=z.device, dtype=torch.int32)
    else:
        slot_ids = slot_ids.to(device=z.device, dtype=torch.int32)
    aids_i32 = anchor_ids if anchor_ids.dtype == torch.int32 else anchor_ids.to(torch.int32)

    use_triton = TRITON_AVAILABLE and not force_pytorch and z.is_cuda and anchor_slab.is_cuda
    if not use_triton:
        pool_idx = aids_i32.index_select(0, slot_ids.to(torch.long)).to(torch.long)
        weights = anchor_slab.index_select(0, pool_idx)
        res = torch.bmm(weights.float(), z.float().unsqueeze(-1)).squeeze(-1).to(target_dtype)
        if out_buf is not None:
            out_buf[:B].copy_(res)
            return out_buf[:B]
        return res

    z_c = z.contiguous()
    if out_buf is None or out_buf.shape[0] < B or out_buf.dtype != target_dtype:
        out = torch.empty((B, d_model), device=z.device, dtype=target_dtype)
    else:
        out = out_buf[:B, :d_model]

    bm = int(block_m)
    bk = int(block_k)
    if d_ff < 64:
        bk = 32
    elif d_ff < 128:
        bk = 64
    if d_model < 32:
        bm = 16

    grid_m = (d_model + bm - 1) // bm
    c = _paged_anchor_bf16_readout_kernel[(B, grid_m)](
        z_c,
        anchor_slab,
        aids_i32,
        slot_ids,
        out,
        z_c.stride(0),
        z_c.stride(1),
        anchor_slab.stride(0),
        anchor_slab.stride(1),
        anchor_slab.stride(2),
        out.stride(0),
        out.stride(1),
        D_MODEL=d_model,
        D_FF=d_ff,
        BLOCK_M=bm,
        BLOCK_K=bk,
        num_warps=4,
        num_stages=2,
    )
    _record_triton_compiled(
        "paged_anchor_bf16_readout",
        c,
        extra={"D_MODEL": d_model, "D_FF": d_ff, "BLOCK_M": bm, "BLOCK_K": bk},
    )
    return out


def streaming_conv1d_stage_update(
    z_cur: torch.Tensor,
    t_cur: torch.Tensor,
    conv_w: torch.Tensor,
    t_hist: torch.Tensor,
    z_pages: torch.Tensor,
    y_pages: torch.Tensor,
    page_table: torch.Tensor,
    num_committed_pages: torch.Tensor,
    chunk_pos: torch.Tensor,
    slot_ids: Optional[torch.Tensor] = None,
    *,
    chunk_size: Optional[int] = None,
    write_y: bool = True,
    advance_state: bool = False,
    force_pytorch: bool = False,
) -> None:
    """Vectorized branchless streaming intra-chunk 5-tap Conv1D staging updater.

    Supports decoupled sub-chunk physical paging (`page_size = y_pages.shape[1]`,
    logical `chunk_size` divisible by `page_size`).
    """
    B, d_ff = z_cur.shape
    _, page_size, d_model = y_pages.shape
    c_ttt = page_size if chunk_size is None else int(chunk_size)
    if c_ttt % page_size != 0:
        raise ValueError(f"chunk_size ({c_ttt}) must be divisible by page_size ({page_size})")
    subpages_per_chunk = c_ttt // page_size

    if slot_ids is None:
        slot_ids = torch.arange(B, device=z_cur.device, dtype=torch.int32)
    else:
        slot_ids = slot_ids.to(device=z_cur.device, dtype=torch.int32)

    use_triton = (
        TRITON_AVAILABLE
        and not force_pytorch
        and z_cur.is_cuda
        and z_pages.is_cuda
        and y_pages.is_cuda
    )

    if use_triton:
        z_c = z_cur.contiguous()
        t_c = t_cur.contiguous()
        cw = conv_w[:, 0, :].contiguous()
        pt_i32 = page_table if page_table.dtype == torch.int32 else page_table.to(torch.int32)
        np_i32 = (
            num_committed_pages
            if num_committed_pages.dtype == torch.int32
            else num_committed_pages.to(torch.int32)
        )
        cp_i32 = chunk_pos if chunk_pos.dtype == torch.int32 else chunk_pos.to(torch.int32)

        bk = 256 if d_ff >= 256 else 64
        cz = _streaming_stage_z_kernel[(B, (d_ff + bk - 1) // bk)](
            z_c,
            z_pages,
            pt_i32,
            np_i32,
            cp_i32,
            slot_ids,
            z_c.stride(0),
            z_c.stride(1),
            z_pages.stride(0),
            z_pages.stride(1),
            z_pages.stride(2),
            pt_i32.stride(0),
            pt_i32.stride(1),
            D_FF=d_ff,
            PAGE_SIZE=page_size,
            BLOCK_K=bk,
            ZERO_AT_BOUNDARY=False,
            CHUNK_SIZE=c_ttt,
            num_warps=4,
        )
        _record_triton_compiled(
            "streaming_stage_z", cz, extra={"D_FF": d_ff, "PAGE_SIZE": page_size, "BLOCK_K": bk}
        )

        if write_y:
            bv = 256 if d_model >= 256 else 64
            cy = _streaming_conv1d_stage_y_kernel[(B, (d_model + bv - 1) // bv)](
                t_c,
                cw,
                t_hist,
                y_pages,
                pt_i32,
                np_i32,
                cp_i32,
                slot_ids,
                t_c.stride(0),
                t_c.stride(1),
                cw.stride(0),
                cw.stride(1),
                t_hist.stride(0),
                t_hist.stride(1),
                t_hist.stride(2),
                y_pages.stride(0),
                y_pages.stride(1),
                y_pages.stride(2),
                pt_i32.stride(0),
                pt_i32.stride(1),
                D_MODEL=d_model,
                PAGE_SIZE=page_size,
                CHUNK_SIZE=c_ttt,
                BLOCK_V=bv,
                num_warps=4,
            )
            _record_triton_compiled(
                "streaming_conv1d_stage_y",
                cy,
                extra={"D_MODEL": d_model, "PAGE_SIZE": page_size, "BLOCK_V": bv},
            )
    else:
        slots_l = slot_ids.to(torch.long)
        n_pages = num_committed_pages.index_select(0, slots_l).to(torch.long)
        pos = chunk_pos.index_select(0, slots_l).to(torch.long)

        # Stage z_cur into exact physical subpage
        sub_idx = torch.div(pos, page_size, rounding_mode="floor")
        tok_idx = pos - sub_idx * page_size
        staging_pages = page_table[slots_l, n_pages + sub_idx].to(torch.long)
        z_pages[staging_pages, tok_idx] = z_cur.to(z_pages.dtype)

        if write_y:
            w = conv_w[:, 0, :].float()
            w0, w1, w2, w3, w4 = w[:, 0], w[:, 1], w[:, 2], w[:, 3], w[:, 4]

            hist_b = t_hist.index_select(0, slots_l).float()
            h0, h1, h2, h3 = hist_b[:, 0], hist_b[:, 1], hist_b[:, 2], hist_b[:, 3]
            tc = t_cur.float()

            # 1) Position pos - 2 (valid when pos >= 2)
            write_m2 = pos >= 2
            safe_m2 = torch.clamp(pos - 2, min=0)
            m2_sub = torch.div(safe_m2, page_size, rounding_mode="floor")
            m2_tok = safe_m2 - m2_sub * page_size
            m2_pages = page_table[slots_l, n_pages + m2_sub].to(torch.long)
            m4 = (pos >= 4).to(torch.float32)[:, None]
            m3 = (pos >= 3).to(torch.float32)[:, None]
            y_m2 = (h0 * m4 * w0 + h1 * m3 * w1 + h2 * w2 + h3 * w3 + tc * w4).to(y_pages.dtype)
            prev_m2 = y_pages[m2_pages, m2_tok]
            y_pages[m2_pages, m2_tok] = torch.where(write_m2[:, None], y_m2, prev_m2)

            # 2) Chunk boundary finalization (pos == c_ttt - 1)
            is_boundary = pos == (c_ttt - 1)
            if c_ttt >= 2:
                mc4 = 1.0 if c_ttt >= 4 else 0.0
                mc3 = 1.0 if c_ttt >= 3 else 0.0
                y_cm2 = (h1 * mc4 * w0 + h2 * mc3 * w1 + h3 * w2 + tc * w3).to(y_pages.dtype)
                cm2_pos = c_ttt - 2
                cm2_sub = cm2_pos // page_size
                cm2_tok = cm2_pos - cm2_sub * page_size
                cm2_pages = page_table[slots_l, n_pages + cm2_sub].to(torch.long)
                prev_cm2 = y_pages[cm2_pages, cm2_tok]
                y_pages[cm2_pages, cm2_tok] = torch.where(is_boundary[:, None], y_cm2, prev_cm2)

            mc3_end = 1.0 if c_ttt >= 3 else 0.0
            mc2_end = 1.0 if c_ttt >= 2 else 0.0
            y_cm1 = (h2 * mc3_end * w0 + h3 * mc2_end * w1 + tc * w2).to(y_pages.dtype)
            cm1_pos = c_ttt - 1
            cm1_sub = cm1_pos // page_size
            cm1_tok = cm1_pos - cm1_sub * page_size
            cm1_pages = page_table[slots_l, n_pages + cm1_sub].to(torch.long)
            prev_cm1 = y_pages[cm1_pages, cm1_tok]
            y_pages[cm1_pages, cm1_tok] = torch.where(is_boundary[:, None], y_cm1, prev_cm1)

            # 3) Shift 4-token history
            new_hist = torch.stack([h1, h2, h3, tc], dim=1).to(t_hist.dtype)
            t_hist[slots_l] = new_hist

    if advance_state:
        advance_chunk_pointers(
            num_committed_pages=num_committed_pages,
            chunk_pos=chunk_pos,
            slot_ids=slot_ids,
            chunk_size=c_ttt,
            subpages_per_chunk=subpages_per_chunk,
        )


def next_token_stage_update(
    z_cur: torch.Tensor,
    t_cur: torch.Tensor,
    z_pages: torch.Tensor,
    y_pages: torch.Tensor,
    page_table: torch.Tensor,
    num_committed_pages: torch.Tensor,
    chunk_pos: torch.Tensor,
    slot_ids: Optional[torch.Tensor] = None,
    *,
    chunk_size: Optional[int] = None,
    write_y: bool = True,
    advance_state: bool = False,
    force_pytorch: bool = False,
) -> None:
    """Exact streaming staging updater for TTT-NTP (no Conv1D, predict-next pairing).

    Places paired `(z[k], t[k+1])` at logical position `k` for `k in [0 .. C-2]`
    and zeros logical slot `C-1`, so `FlashDualTTT` runs unmodified with zero extra
    branching and exact mathematical equivalence to:
        sum_{k=0}^{C-2} (z_q . z[k]) * t[k+1]
    """
    B, d_ff = z_cur.shape
    _, page_size, d_model = y_pages.shape
    c_ttt = page_size if chunk_size is None else int(chunk_size)
    if c_ttt % page_size != 0:
        raise ValueError(f"chunk_size ({c_ttt}) must be divisible by page_size ({page_size})")
    subpages_per_chunk = c_ttt // page_size

    if slot_ids is None:
        slot_ids = torch.arange(B, device=z_cur.device, dtype=torch.int32)
    else:
        slot_ids = slot_ids.to(device=z_cur.device, dtype=torch.int32)

    use_triton = (
        TRITON_AVAILABLE
        and not force_pytorch
        and z_cur.is_cuda
        and z_pages.is_cuda
        and y_pages.is_cuda
    )

    if use_triton:
        z_c = z_cur.contiguous()
        t_c = t_cur.contiguous()
        pt_i32 = page_table if page_table.dtype == torch.int32 else page_table.to(torch.int32)
        np_i32 = (
            num_committed_pages
            if num_committed_pages.dtype == torch.int32
            else num_committed_pages.to(torch.int32)
        )
        cp_i32 = chunk_pos if chunk_pos.dtype == torch.int32 else chunk_pos.to(torch.int32)

        bk = 256 if d_ff >= 256 else 64
        cz = _streaming_stage_z_kernel[(B, (d_ff + bk - 1) // bk)](
            z_c,
            z_pages,
            pt_i32,
            np_i32,
            cp_i32,
            slot_ids,
            z_c.stride(0),
            z_c.stride(1),
            z_pages.stride(0),
            z_pages.stride(1),
            z_pages.stride(2),
            pt_i32.stride(0),
            pt_i32.stride(1),
            D_FF=d_ff,
            PAGE_SIZE=page_size,
            BLOCK_K=bk,
            ZERO_AT_BOUNDARY=True,
            CHUNK_SIZE=c_ttt,
            num_warps=4,
        )
        _record_triton_compiled(
            "streaming_next_stage_z", cz, extra={"D_FF": d_ff, "PAGE_SIZE": page_size, "BLOCK_K": bk}
        )

        if write_y:
            bv = 256 if d_model >= 256 else 64
            cy = _streaming_next_stage_y_kernel[(B, (d_model + bv - 1) // bv)](
                t_c,
                y_pages,
                pt_i32,
                np_i32,
                cp_i32,
                slot_ids,
                t_c.stride(0),
                t_c.stride(1),
                y_pages.stride(0),
                y_pages.stride(1),
                y_pages.stride(2),
                pt_i32.stride(0),
                pt_i32.stride(1),
                D_MODEL=d_model,
                PAGE_SIZE=page_size,
                CHUNK_SIZE=c_ttt,
                BLOCK_V=bv,
                num_warps=4,
            )
            _record_triton_compiled(
                "streaming_next_stage_y",
                cy,
                extra={"D_MODEL": d_model, "PAGE_SIZE": page_size, "BLOCK_V": bv},
            )
    else:
        slots_l = slot_ids.to(torch.long)
        n_pages = num_committed_pages.index_select(0, slots_l).to(torch.long)
        pos = chunk_pos.index_select(0, slots_l).to(torch.long)
        is_boundary = pos == (c_ttt - 1)

        # Stage z[pos] for pos < C - 1, and 0 at pos == C - 1
        sub_idx = torch.div(pos, page_size, rounding_mode="floor")
        tok_idx = pos - sub_idx * page_size
        staging_pages = page_table[slots_l, n_pages + sub_idx].to(torch.long)
        z_to_write = torch.where(
            is_boundary[:, None],
            torch.zeros_like(z_cur, dtype=z_pages.dtype),
            z_cur.to(z_pages.dtype),
        )
        z_pages[staging_pages, tok_idx] = z_to_write

        if write_y:
            # Write y[pos - 1] = t_cur for pos >= 1
            write_m1 = pos >= 1
            safe_m1 = torch.clamp(pos - 1, min=0)
            m1_sub = torch.div(safe_m1, page_size, rounding_mode="floor")
            m1_tok = safe_m1 - m1_sub * page_size
            m1_pages = page_table[slots_l, n_pages + m1_sub].to(torch.long)
            prev_m1 = y_pages[m1_pages, m1_tok]
            y_pages[m1_pages, m1_tok] = torch.where(
                write_m1[:, None], t_cur.to(y_pages.dtype), prev_m1
            )

            # Zero y[C - 1] at chunk boundary
            cm1_pos = c_ttt - 1
            cm1_sub = cm1_pos // page_size
            cm1_tok = cm1_pos - cm1_sub * page_size
            cm1_pages = page_table[slots_l, n_pages + cm1_sub].to(torch.long)
            prev_cm1 = y_pages[cm1_pages, cm1_tok]
            y_pages[cm1_pages, cm1_tok] = torch.where(
                is_boundary[:, None],
                torch.zeros_like(prev_cm1),
                prev_cm1,
            )

    if advance_state:
        advance_chunk_pointers(
            num_committed_pages=num_committed_pages,
            chunk_pos=chunk_pos,
            slot_ids=slot_ids,
            chunk_size=c_ttt,
            subpages_per_chunk=subpages_per_chunk,
        )


def advance_chunk_pointers(
    num_committed_pages: torch.Tensor,
    chunk_pos: torch.Tensor,
    slot_ids: torch.Tensor,
    chunk_size: int,
    subpages_per_chunk: int = 1,
) -> torch.Tensor:
    """Device-side O(1) 0-FLOP chunk boundary commit (zero host sync, CUDA-Graph-safe).

    Returns boolean device tensor `committed_mask` of shape `[B]`.
    """
    slots_l = slot_ids.to(torch.long)
    pos = chunk_pos.index_select(0, slots_l)
    is_boundary = pos == (chunk_size - 1)
    inc = is_boundary.to(num_committed_pages.dtype) * int(subpages_per_chunk)
    new_committed = num_committed_pages.index_select(0, slots_l) + inc
    new_pos = torch.where(is_boundary, torch.zeros_like(pos), pos + 1)
    num_committed_pages[slots_l] = new_committed
    chunk_pos[slots_l] = new_pos
    return is_boundary


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def flash_decode_prefix_suffix_gqa(
    q: torch.Tensor,
    k_prefix: torch.Tensor,
    v_prefix: torch.Tensor,
    k_suffix: Optional[torch.Tensor] = None,
    v_suffix: Optional[torch.Tensor] = None,
    *,
    suffix_valid_lens: Optional[torch.Tensor] = None,
    suffix_mask: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    num_splits: int = 0,
    force_pytorch: bool = False,
) -> torch.Tensor:
    """Exact 2-pass online-LSE Cascade Attention over shared prefix KV + private suffix KV.

    Reads the shared prefix KV (`[1, H_kv, L_p, D]` or `[H_kv, L_p, D]`) ONLY ONCE across
    all `B` requests in the batch (zero prefix KV duplication), then merges per-request
    private suffix KV (`[B, H_kv, L_s, D]`) via exact FP32 online softmax LSE.

    Args:
        q: `[B, H_q, 1, D]` or `[B, H_q, D]`.
        k_prefix, v_prefix: `[1, H_kv, L_p, D]` or `[H_kv, L_p, D]`.
        k_suffix, v_suffix: optional `[B, H_kv, L_s, D]`.
        suffix_valid_lens: optional `[B]` int32 number of valid prefix tokens in suffix (`[0..L_s]`).
        suffix_mask: optional `[B, L_s]` bool (`True` = valid token).
        scale: optional softmax scale (defaults to `1 / sqrt(D)`).
        num_splits: optional split-K over `L_p` (0 = auto).
        force_pytorch: bypass Triton kernel and run exact FP32 PyTorch fallback.

    Returns:
        Tensor matching `q` rank (`[B, H_q, 1, D]` if 4D else `[B, H_q, D]`).
    """
    keep_4d = q.ndim == 4
    q_3d = q.squeeze(2) if keep_4d else q
    B, H_q, D = q_3d.shape
    kp = k_prefix.squeeze(0) if k_prefix.ndim == 4 else k_prefix
    vp = v_prefix.squeeze(0) if v_prefix.ndim == 4 else v_prefix
    H_kv, L_p, _ = kp.shape
    if H_q % H_kv != 0:
        raise ValueError(f"H_q ({H_q}) must be divisible by H_kv ({H_kv})")
    gqa_group = H_q // H_kv
    attn_scale = (D ** -0.5) if scale is None else float(scale)

    has_suffix = k_suffix is not None and v_suffix is not None and k_suffix.shape[2] > 0
    L_s = int(k_suffix.shape[2]) if has_suffix and k_suffix is not None else 0

    use_triton = (
        TRITON_AVAILABLE
        and not force_pytorch
        and q_3d.is_cuda
        and kp.is_cuda
        and vp.is_cuda
        and (not has_suffix or (k_suffix is not None and k_suffix.is_cuda and v_suffix is not None and v_suffix.is_cuda))
    )

    if use_triton:
        block_n = 64
        block_d = max(16, _next_pow2(D))
        if num_splits <= 0:
            if L_p <= 128:
                splits = 1
            elif B * H_q >= 256:
                splits = min(8, max(1, (L_p + block_n - 1) // block_n))
            else:
                splits = min(16, max(1, (L_p + block_n - 1) // block_n))
        else:
            splits = int(num_splits)

        q_c = q_3d.contiguous()
        kp_c = kp.contiguous()
        vp_c = vp.contiguous()

        part_acc = torch.empty((B, H_q, splits, D), device=q_c.device, dtype=torch.float32)
        part_m = torch.empty((B, H_q, splits), device=q_c.device, dtype=torch.float32)
        part_l = torch.empty((B, H_q, splits), device=q_c.device, dtype=torch.float32)
        out = torch.empty((B, H_q, D), device=q_c.device, dtype=q_c.dtype)

        c_split = _flash_decode_prefix_split_kernel[(B, H_q, splits)](
            q_c,
            kp_c,
            vp_c,
            part_acc,
            part_m,
            part_l,
            q_c.stride(0),
            q_c.stride(1),
            q_c.stride(2),
            kp_c.stride(0),
            kp_c.stride(1),
            kp_c.stride(2),
            vp_c.stride(0),
            vp_c.stride(1),
            vp_c.stride(2),
            part_acc.stride(0),
            part_acc.stride(1),
            part_acc.stride(2),
            part_acc.stride(3),
            part_m.stride(0),
            part_m.stride(1),
            part_m.stride(2),
            L_p,
            attn_scale,
            GQA_GROUP=gqa_group,
            HEAD_DIM=D,
            BLOCK_D=block_d,
            BLOCK_N=block_n,
            NUM_SPLITS=splits,
            num_warps=4,
        )
        _record_triton_compiled(
            "flash_decode_prefix_split",
            c_split,
            extra={
                "GQA_GROUP": gqa_group,
                "HEAD_DIM": D,
                "BLOCK_D": block_d,
                "BLOCK_N": block_n,
                "NUM_SPLITS": splits,
            },
        )

        use_suffix_mask = has_suffix and suffix_mask is not None
        if has_suffix and k_suffix is not None and v_suffix is not None:
            ks_c = k_suffix.contiguous()
            vs_c = v_suffix.contiguous()
            if use_suffix_mask and suffix_mask is not None:
                sm_u8 = suffix_mask.to(device=q_c.device, dtype=torch.uint8).contiguous()
                sl_i32 = torch.empty((1,), device=q_c.device, dtype=torch.int32)
            else:
                if suffix_valid_lens is None:
                    sl_i32 = torch.full((B,), L_s, device=q_c.device, dtype=torch.int32)
                else:
                    sl_i32 = suffix_valid_lens.to(device=q_c.device, dtype=torch.int32).contiguous()
                sm_u8 = torch.empty((1, 1), device=q_c.device, dtype=torch.uint8)
        else:
            ks_c = kp_c.unsqueeze(0)
            vs_c = vp_c.unsqueeze(0)
            sl_i32 = torch.empty((1,), device=q_c.device, dtype=torch.int32)
            sm_u8 = torch.empty((1, 1), device=q_c.device, dtype=torch.uint8)

        c_red = _flash_decode_prefix_suffix_reduce_kernel[(B, H_q)](
            q_c,
            ks_c,
            vs_c,
            sl_i32,
            sm_u8,
            part_acc,
            part_m,
            part_l,
            out,
            q_c.stride(0),
            q_c.stride(1),
            q_c.stride(2),
            ks_c.stride(0),
            ks_c.stride(1),
            ks_c.stride(2),
            ks_c.stride(3),
            vs_c.stride(0),
            vs_c.stride(1),
            vs_c.stride(2),
            vs_c.stride(3),
            sm_u8.stride(0),
            sm_u8.stride(1),
            part_acc.stride(0),
            part_acc.stride(1),
            part_acc.stride(2),
            part_acc.stride(3),
            part_m.stride(0),
            part_m.stride(1),
            part_m.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            L_s,
            attn_scale,
            GQA_GROUP=gqa_group,
            HEAD_DIM=D,
            BLOCK_D=block_d,
            BLOCK_N=block_n,
            NUM_SPLITS=splits,
            HAS_SUFFIX=has_suffix,
            USE_SUFFIX_MASK=use_suffix_mask,
            num_warps=4,
        )
        _record_triton_compiled(
            "flash_decode_prefix_suffix_reduce",
            c_red,
            extra={
                "GQA_GROUP": gqa_group,
                "HEAD_DIM": D,
                "BLOCK_D": block_d,
                "BLOCK_N": block_n,
                "NUM_SPLITS": splits,
                "HAS_SUFFIX": has_suffix,
                "USE_SUFFIX_MASK": use_suffix_mask,
            },
        )
        _record_triton_compiled(
            "flash_decode_prefix_suffix_gqa",
            c_red,
            extra={
                "composite": [
                    "flash_decode_prefix_split",
                    "flash_decode_prefix_suffix_reduce",
                ],
                "GQA_GROUP": gqa_group,
                "HEAD_DIM": D,
                "BLOCK_D": block_d,
                "BLOCK_N": block_n,
                "NUM_SPLITS": splits,
                "HAS_SUFFIX": has_suffix,
                "USE_SUFFIX_MASK": use_suffix_mask,
            },
        )
        return out.unsqueeze(2) if keep_4d else out

    # Exact FP32 online-LSE PyTorch fallback (zero prefix KV duplication across B)
    q_g = q_3d.float().view(B, H_kv, gqa_group, D)
    m_i = torch.full((B, H_kv, gqa_group), -float("inf"), device=q_3d.device, dtype=torch.float32)
    l_i = torch.zeros((B, H_kv, gqa_group), device=q_3d.device, dtype=torch.float32)
    acc = torch.zeros((B, H_kv, gqa_group, D), device=q_3d.device, dtype=torch.float32)

    if L_p > 0:
        # [B, H_kv, G, D] @ [1, H_kv, D, L_p] -> [B, H_kv, G, L_p]
        scores_p = torch.einsum("bhgd,hnd->bhgn", q_g, kp.float()) * attn_scale
        m_p = scores_p.max(dim=-1).values
        m_new = torch.maximum(m_i, m_p)
        safe_m = torch.where(m_new == -float("inf"), torch.zeros_like(m_new), m_new)
        p_p = torch.exp(scores_p - safe_m.unsqueeze(-1))
        acc = torch.einsum("bhgn,hnd->bhgd", p_p, vp.float())
        l_i = p_p.sum(dim=-1)
        m_i = m_new

    if has_suffix and k_suffix is not None and v_suffix is not None:
        scores_s = torch.einsum("bhgd,bhnd->bhgn", q_g, k_suffix.float()) * attn_scale
        if suffix_mask is not None:
            valid = suffix_mask.to(device=q_3d.device, dtype=torch.bool)
        elif suffix_valid_lens is not None:
            pos_s = torch.arange(L_s, device=q_3d.device, dtype=suffix_valid_lens.dtype)
            valid = pos_s[None, :] < suffix_valid_lens.to(q_3d.device)[:, None]
        else:
            valid = torch.ones((B, L_s), device=q_3d.device, dtype=torch.bool)
        scores_s = scores_s.masked_fill(~valid[:, None, None, :], -float("inf"))
        m_s = scores_s.max(dim=-1).values
        m_new = torch.maximum(m_i, m_s)
        safe_m = torch.where(m_new == -float("inf"), torch.zeros_like(m_new), m_new)
        alpha = torch.where(
            m_i == -float("inf"),
            torch.zeros_like(m_i),
            torch.exp(m_i - safe_m),
        )
        p_s = torch.where(
            valid[:, None, None, :],
            torch.exp(scores_s - safe_m.unsqueeze(-1)),
            torch.zeros_like(scores_s),
        )
        acc = acc * alpha.unsqueeze(-1) + torch.einsum("bhgn,bhnd->bhgd", p_s, v_suffix.float())
        l_i = l_i * alpha + p_s.sum(dim=-1)
        m_i = m_new

    inv_l = torch.where(l_i > 0.0, 1.0 / l_i, torch.zeros_like(l_i))
    out = (acc * inv_l.unsqueeze(-1)).reshape(B, H_q, D).to(q_3d.dtype)
    return out.unsqueeze(2) if keep_4d else out


def _as_dev_i32_scalar(val: Union[torch.Tensor, int], device: torch.device) -> torch.Tensor:
    """Normalize an int or 0D/1D device scalar to a contiguous `int32[1]` tensor on `device`."""
    if isinstance(val, torch.Tensor):
        t = val if (val.device == device and val.dtype == torch.int32) else val.to(device=device, dtype=torch.int32)
        return t.reshape(-1).contiguous()
    return torch.tensor([int(val)], device=device, dtype=torch.int32)


def _scalar_to_int(val: Union[torch.Tensor, int]) -> int:
    if isinstance(val, torch.Tensor):
        return int(val.reshape(-1)[0].item())
    return int(val)


def _primal_ptr_readout_pytorch_fallback(
    z: torch.Tensor,
    ptrs_layer: Optional[torch.Tensor],
    slot_ids: torch.Tensor,
    d_model: int,
    target_dtype: torch.dtype,
    out: Optional[torch.Tensor],
    fallback_tensors: Optional[Sequence[Optional[torch.Tensor]]],
    kernel_label: str,
) -> torch.Tensor:
    """Exact FP32-accumulated NULL-safe PyTorch fallback for pointer-table primal readouts."""
    B = int(z.shape[0])
    res = torch.zeros((B, d_model), device=z.device, dtype=torch.float32)
    if B > 0:
        ptrs_populated = ptrs_layer is not None and bool((ptrs_layer != 0).any().item())
        if fallback_tensors is None:
            if ptrs_populated:
                raise ValueError(
                    f"{kernel_label} requires `fallback_tensors` when executing outside Triton CUDA "
                    "with non-zero pointers."
                )
        else:
            z_f = z.float()
            slots_list = slot_ids.to(torch.long).tolist()
            n_fb = len(fallback_tensors)
            for b, s in enumerate(slots_list):
                if s < 0 or s >= n_fb:
                    continue
                if ptrs_populated and ptrs_layer is not None and int(ptrs_layer[s].item()) == 0:
                    continue
                w = fallback_tensors[s]
                if w is None:
                    continue
                res[b] = torch.matmul(z_f[b], w.to(device=z.device, dtype=torch.float32).T)

    res_cast = res.to(target_dtype)
    if out is not None and out.shape[0] >= B and out.shape[1] >= d_model:
        out[:B, :d_model].copy_(res_cast.to(out.dtype))
        return out[:B, :d_model]
    return res_cast


def _resolve_ptr_gemv_tiles(d_model: int, d_ff: int, block_m: int, block_k: int) -> Tuple[int, int]:
    bm = max(8, _next_pow2(max(1, int(block_m))))
    bk = max(16, _next_pow2(max(1, int(block_k))))
    if d_ff < 32:
        bk = min(bk, 16)
    elif d_ff < 64:
        bk = min(bk, 32)
    elif d_ff < 128:
        bk = min(bk, 64)
    elif d_ff < 256:
        bk = min(bk, 128)
    if d_model < 32:
        bm = min(bm, 16)
    return bm, bk


def paged_primal_fp32_ptr_readout(
    z: torch.Tensor,
    ptrs_layer: torch.Tensor,
    slot_ids: Optional[torch.Tensor],
    d_model: int,
    out: Optional[torch.Tensor] = None,
    fallback_tensors: Optional[Sequence[Optional[torch.Tensor]]] = None,
    *,
    out_dtype: Optional[torch.dtype] = None,
    block_m: int = 8,
    block_k: int = 128,
    force_pytorch: bool = False,
) -> torch.Tensor:
    """Kernel 1 wrapper: NULL-safe int64 pointer-table FP32 GEMV readout.

    Args:
        z: `[B, d_ff]` activation batch (BF16/FP16/FP32).
        ptrs_layer: `int64[max_slots]` device pointer table; `0` means NULL (writes 0.0).
        slot_ids: `int32[B]` active slot indices (defaults to `0..B-1` if None).
        d_model: Output feature dimension (rows of each `[d_model, d_ff]` weight/delta matrix).
        out: Optional pre-allocated `[>=B, d_model]` output buffer (CUDA-Graph-safe).
        fallback_tensors: Optional `Sequence[Optional[Tensor]]` indexed by `slot_id` for CPU fallback.
        out_dtype: Output dtype (defaults to `out.dtype` if `out` provided, else `torch.float32`).
        block_m, block_k: Triton tile sizes (defaults tuned for `n_spills == 0`).
        force_pytorch: Force exact PyTorch fallback even on CUDA.
    """
    B, d_ff = int(z.shape[0]), int(z.shape[1])
    dm = int(d_model)
    target_dtype = (
        out_dtype
        if out_dtype is not None
        else (out.dtype if out is not None else torch.float32)
    )

    if slot_ids is None:
        slots_i32 = torch.arange(B, device=z.device, dtype=torch.int32)
    else:
        slots_i32 = (
            slot_ids
            if (slot_ids.device == z.device and slot_ids.dtype == torch.int32)
            else slot_ids.to(device=z.device, dtype=torch.int32)
        )

    if B == 0:
        if out is not None and out.shape[1] >= dm:
            return out[:0, :dm]
        return z.new_empty((0, dm), dtype=target_dtype)

    use_triton = (
        TRITON_AVAILABLE
        and not force_pytorch
        and z.is_cuda
        and ptrs_layer.is_cuda
    )
    if not use_triton:
        return _primal_ptr_readout_pytorch_fallback(
            z=z,
            ptrs_layer=ptrs_layer,
            slot_ids=slots_i32,
            d_model=dm,
            target_dtype=target_dtype,
            out=out,
            fallback_tensors=fallback_tensors,
            kernel_label="paged_primal_fp32_ptr_readout",
        )

    z_c = z.contiguous()
    ptrs_i64 = ptrs_layer if ptrs_layer.dtype == torch.int64 else ptrs_layer.to(torch.int64)
    if out is not None and out.shape[0] >= B and out.shape[1] >= dm and out.dtype == target_dtype:
        out_t = out[:B, :dm]
    else:
        out_t = torch.empty((B, dm), device=z.device, dtype=target_dtype)

    bm, bk = _resolve_ptr_gemv_tiles(dm, d_ff, block_m, block_k)
    grid_m = (dm + bm - 1) // bm
    c = _paged_primal_fp32_ptr_readout_kernel[(B, grid_m)](
        z_c,
        ptrs_i64,
        slots_i32,
        out_t,
        z_c.stride(0),
        z_c.stride(1),
        ptrs_i64.stride(0),
        out_t.stride(0),
        out_t.stride(1),
        D_MODEL=dm,
        D_FF=d_ff,
        BLOCK_M=bm,
        BLOCK_K=bk,
        num_warps=4,
        num_stages=2,
    )
    _record_triton_compiled(
        "paged_primal_fp32_ptr_readout",
        c,
        extra={"D_MODEL": dm, "D_FF": d_ff, "BLOCK_M": bm, "BLOCK_K": bk},
    )
    if out is not None and out_t.data_ptr() != out.data_ptr() and out.shape[0] >= B and out.shape[1] >= dm:
        out[:B, :dm].copy_(out_t.to(out.dtype))
        return out[:B, :dm]
    return out_t


def paged_primal_bf16_ptr_readout(
    z: torch.Tensor,
    ptrs_layer: torch.Tensor,
    slot_ids: Optional[torch.Tensor],
    d_model: int,
    out: Optional[torch.Tensor] = None,
    fallback_tensors: Optional[Sequence[Optional[torch.Tensor]]] = None,
    *,
    out_dtype: Optional[torch.dtype] = None,
    block_m: int = 16,
    block_k: int = 256,
    force_pytorch: bool = False,
) -> torch.Tensor:
    """Kernel 2 wrapper: NULL-safe int64 pointer-table BF16 GEMV + FP32 accumulation.

    Shared symmetrically by DualPage Track T1 primal anchor readout and CoW-RW-TTT-BF16.
    """
    B, d_ff = int(z.shape[0]), int(z.shape[1])
    dm = int(d_model)
    target_dtype = (
        out_dtype
        if out_dtype is not None
        else (out.dtype if out is not None else torch.float32)
    )

    if slot_ids is None:
        slots_i32 = torch.arange(B, device=z.device, dtype=torch.int32)
    else:
        slots_i32 = (
            slot_ids
            if (slot_ids.device == z.device and slot_ids.dtype == torch.int32)
            else slot_ids.to(device=z.device, dtype=torch.int32)
        )

    if B == 0:
        if out is not None and out.shape[1] >= dm:
            return out[:0, :dm]
        return z.new_empty((0, dm), dtype=target_dtype)

    use_triton = (
        TRITON_AVAILABLE
        and not force_pytorch
        and z.is_cuda
        and ptrs_layer.is_cuda
    )
    if not use_triton:
        return _primal_ptr_readout_pytorch_fallback(
            z=z,
            ptrs_layer=ptrs_layer,
            slot_ids=slots_i32,
            d_model=dm,
            target_dtype=target_dtype,
            out=out,
            fallback_tensors=fallback_tensors,
            kernel_label="paged_primal_bf16_ptr_readout",
        )

    z_c = z.contiguous()
    ptrs_i64 = ptrs_layer if ptrs_layer.dtype == torch.int64 else ptrs_layer.to(torch.int64)
    if out is not None and out.shape[0] >= B and out.shape[1] >= dm and out.dtype == target_dtype:
        out_t = out[:B, :dm]
    else:
        out_t = torch.empty((B, dm), device=z.device, dtype=target_dtype)

    bm, bk = _resolve_ptr_gemv_tiles(dm, d_ff, block_m, block_k)
    grid_m = (dm + bm - 1) // bm
    c = _paged_primal_bf16_ptr_readout_kernel[(B, grid_m)](
        z_c,
        ptrs_i64,
        slots_i32,
        out_t,
        z_c.stride(0),
        z_c.stride(1),
        ptrs_i64.stride(0),
        out_t.stride(0),
        out_t.stride(1),
        D_MODEL=dm,
        D_FF=d_ff,
        BLOCK_M=bm,
        BLOCK_K=bk,
        num_warps=4,
        num_stages=2,
    )
    _record_triton_compiled(
        "paged_primal_bf16_ptr_readout",
        c,
        extra={"D_MODEL": dm, "D_FF": d_ff, "BLOCK_M": bm, "BLOCK_K": bk},
    )
    if out is not None and out_t.data_ptr() != out.data_ptr() and out.shape[0] >= B and out.shape[1] >= dm:
        out[:B, :dm].copy_(out_t.to(out.dtype))
        return out[:B, :dm]
    return out_t


def paged_primal_block_gemm_ptr(
    z_chunk: torch.Tensor,
    ptrs_layer: torch.Tensor,
    slot_id_dev: Union[torch.Tensor, int],
    d_model: int,
    is_fp32: bool = False,
    out: Optional[torch.Tensor] = None,
    fallback_tensors: Optional[Sequence[Optional[torch.Tensor]]] = None,
    *,
    out_dtype: Optional[torch.dtype] = None,
    block_m: Optional[int] = None,
    block_n: Optional[int] = None,
    block_k: Optional[int] = None,
    force_pytorch: bool = False,
) -> torch.Tensor:
    """Tensor Core pointer-indirect block GEMM for single-slot chunked prefill (`[S, d_ff] @ W^T`).

    NULL-safe (`ptr == 0` writes exact `0.0`). Uses `tl.dot` on Tensor Cores for BF16
    (`is_fp32=False`) and exact IEEE-754 FP32 (`input_precision="ieee"`, `<1e-4` gate)
    for FP32 (`is_fp32=True`). Accepts `[S, d_ff]` or `[1, S, d_ff]`.
    """
    keep_3d = z_chunk.ndim == 3 and z_chunk.shape[0] == 1
    z_2d = z_chunk.squeeze(0) if keep_3d else z_chunk
    S, d_ff = int(z_2d.shape[0]), int(z_2d.shape[1])
    dm = int(d_model)
    out_2d_opt = out.squeeze(0) if (out is not None and out.ndim == 3 and out.shape[0] == 1) else out
    target_dtype = (
        out_dtype
        if out_dtype is not None
        else (out_2d_opt.dtype if out_2d_opt is not None else torch.float32)
    )

    if S == 0:
        empty = z_2d.new_empty((0, dm), dtype=target_dtype)
        return empty.unsqueeze(0) if keep_3d else empty

    use_triton = (
        TRITON_AVAILABLE
        and not force_pytorch
        and z_2d.is_cuda
        and ptrs_layer.is_cuda
    )
    if not use_triton:
        slot = _scalar_to_int(slot_id_dev)
        ptrs_populated = ptrs_layer is not None and bool((ptrs_layer != 0).any().item())
        w: Optional[torch.Tensor] = None
        if fallback_tensors is None:
            if ptrs_populated:
                raise ValueError(
                    "paged_primal_block_gemm_ptr requires `fallback_tensors` when executing "
                    "outside Triton CUDA with non-zero pointers."
                )
        elif 0 <= slot < len(fallback_tensors):
            if not (ptrs_populated and int(ptrs_layer[slot].item()) == 0):
                w = fallback_tensors[slot]

        if w is None:
            res = torch.zeros((S, dm), device=z_2d.device, dtype=target_dtype)
        elif is_fp32:
            res = torch.matmul(z_2d.float(), w.to(device=z_2d.device, dtype=torch.float32).T).to(target_dtype)
        else:
            w_dev = w.to(device=z_2d.device)
            res = torch.matmul(z_2d.float(), w_dev.float().T).to(target_dtype)

        if out_2d_opt is not None and out_2d_opt.shape[0] >= S and out_2d_opt.shape[1] >= dm:
            out_2d_opt[:S, :dm].copy_(res.to(out_2d_opt.dtype))
            res_ret = out_2d_opt[:S, :dm]
        else:
            res_ret = res
        return res_ret.unsqueeze(0) if keep_3d else res_ret

    z_c = z_2d.contiguous()
    ptrs_i64 = ptrs_layer if ptrs_layer.dtype == torch.int64 else ptrs_layer.to(torch.int64)
    slot_dev = _as_dev_i32_scalar(slot_id_dev, z_c.device)

    if (
        out_2d_opt is not None
        and out_2d_opt.shape[0] >= S
        and out_2d_opt.shape[1] >= dm
        and out_2d_opt.dtype == target_dtype
    ):
        out_t = out_2d_opt[:S, :dm]
    else:
        out_t = torch.empty((S, dm), device=z_c.device, dtype=target_dtype)

    # Tighten default FP32 tile sizes (32x32x32 vs 64x64x32 for BF16) to ensure n_spills == 0 on sm_80/sm_89/sm_120
    eff_bm = (32 if is_fp32 else 64) if block_m is None else int(block_m)
    eff_bn = (32 if is_fp32 else 64) if block_n is None else int(block_n)
    eff_bk = 32 if block_k is None else int(block_k)
    bm = max(16, _next_pow2(max(16, eff_bm)))
    bn = max(16, _next_pow2(max(16, eff_bn)))
    bk = max(16, _next_pow2(max(16, eff_bk)))
    grid_m = (S + bm - 1) // bm
    grid_n = (dm + bn - 1) // bn

    c = _paged_primal_block_gemm_ptr_kernel[(grid_m, grid_n)](
        z_c,
        ptrs_i64,
        slot_dev,
        out_t,
        S,
        z_c.stride(0),
        z_c.stride(1),
        ptrs_i64.stride(0),
        out_t.stride(0),
        out_t.stride(1),
        D_MODEL=dm,
        D_FF=d_ff,
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=bk,
        IS_FP32=bool(is_fp32),
        num_warps=4,
        num_stages=2 if is_fp32 else 3,
    )
    tag = "paged_primal_block_gemm_ptr_fp32" if is_fp32 else "paged_primal_block_gemm_ptr_bf16"
    extra = {
        "S": S,
        "D_MODEL": dm,
        "D_FF": d_ff,
        "BLOCK_M": bm,
        "BLOCK_N": bn,
        "BLOCK_K": bk,
        "IS_FP32": bool(is_fp32),
    }
    _record_triton_compiled(tag, c, extra=extra)
    _record_triton_compiled("paged_primal_block_gemm_ptr", c, extra=extra)

    if (
        out_2d_opt is not None
        and out_t.data_ptr() != out_2d_opt.data_ptr()
        and out_2d_opt.shape[0] >= S
        and out_2d_opt.shape[1] >= dm
    ):
        out_2d_opt[:S, :dm].copy_(out_t.to(out_2d_opt.dtype))
        out_t = out_2d_opt[:S, :dm]
    return out_t.unsqueeze(0) if keep_3d else out_t


def flash_decode_multiprefix_split(
    q: torch.Tensor,
    prefix_k_ptrs_layer: torch.Tensor,
    prefix_v_ptrs_layer: torch.Tensor,
    prefix_lens_dev: torch.Tensor,
    slot_prefix_idx: torch.Tensor,
    slot_ids: torch.Tensor,
    num_kv_heads: int,
    *,
    scale: Optional[float] = None,
    num_splits: int = 8,
    block_n: int = 64,
    part_acc: Optional[torch.Tensor] = None,
    part_m: Optional[torch.Tensor] = None,
    part_l: Optional[torch.Tensor] = None,
    fallback_prefix_k: Optional[Sequence[Optional[torch.Tensor]]] = None,
    fallback_prefix_v: Optional[Sequence[Optional[torch.Tensor]]] = None,
    force_pytorch: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Kernel 3 wrapper: branchless multi-prefix heterogeneous-length GQA FlashDecoding split.

    Args:
        q: `[B, H_q, 1, D]` or `[B, H_q, D]`.
        prefix_k_ptrs_layer, prefix_v_ptrs_layer: `int64[max_prefixes]` device pointer tables;
            each non-zero entry points to contiguous `[H_kv, L_p, D]` matching `q.dtype`.
        prefix_lens_dev: `int32[max_prefixes]` prefix lengths.
        slot_prefix_idx: `int32[max_slots]` per-slot prefix index (`-1` = no prefix / pad_slot).
        slot_ids: `int32[B]` active slot indices.
        num_kv_heads: `H_kv` (must divide `H_q`).
        scale: Softmax scale (defaults to `1 / sqrt(D)`).
        num_splits: Static split count across prefix length (defaults to 8; auto if `<= 0`).
        part_acc, part_m, part_l: Optional pre-allocated FP32 partial buffers for zero-alloc CG.
        fallback_prefix_k, fallback_prefix_v: Optional prefix KV tensor lists for CPU fallback.

    Returns:
        `(part_acc, part_m, part_l)` with shapes `[B, H_q, splits, D]`, `[B, H_q, splits]`, `[B, H_q, splits]`.
    """
    q_3d = q.squeeze(2) if q.ndim == 4 else q
    B, H_q, D = int(q_3d.shape[0]), int(q_3d.shape[1]), int(q_3d.shape[2])
    H_kv = int(num_kv_heads)
    if H_kv <= 0 or H_q % H_kv != 0:
        raise ValueError(f"H_q ({H_q}) must be divisible by num_kv_heads ({H_kv})")
    gqa_group = H_q // H_kv
    attn_scale = (D ** -0.5) if scale is None else float(scale)
    splits = int(num_splits) if int(num_splits) > 0 else (8 if B * H_q >= 256 else 16)
    bn = max(16, _next_pow2(int(block_n)))

    slots_i32 = (
        slot_ids
        if (slot_ids.device == q_3d.device and slot_ids.dtype == torch.int32)
        else slot_ids.to(device=q_3d.device, dtype=torch.int32)
    )

    if (
        part_acc is not None
        and part_acc.shape[0] >= B
        and part_acc.shape[1] >= H_q
        and part_acc.shape[2] >= splits
        and part_acc.shape[3] >= D
        and part_acc.dtype == torch.float32
    ):
        pa = part_acc[:B, :H_q, :splits, :D]
    else:
        pa = torch.empty((B, H_q, splits, D), device=q_3d.device, dtype=torch.float32)

    if (
        part_m is not None
        and part_m.shape[0] >= B
        and part_m.shape[1] >= H_q
        and part_m.shape[2] >= splits
        and part_m.dtype == torch.float32
    ):
        pm = part_m[:B, :H_q, :splits]
    else:
        pm = torch.empty((B, H_q, splits), device=q_3d.device, dtype=torch.float32)

    if (
        part_l is not None
        and part_l.shape[0] >= B
        and part_l.shape[1] >= H_q
        and part_l.shape[2] >= splits
        and part_l.dtype == torch.float32
    ):
        pl = part_l[:B, :H_q, :splits]
    else:
        pl = torch.empty((B, H_q, splits), device=q_3d.device, dtype=torch.float32)

    if B == 0:
        return pa, pm, pl

    use_triton = (
        TRITON_AVAILABLE
        and not force_pytorch
        and q_3d.is_cuda
        and prefix_k_ptrs_layer.is_cuda
        and prefix_v_ptrs_layer.is_cuda
        and prefix_lens_dev.is_cuda
        and slot_prefix_idx.is_cuda
    )
    if use_triton:
        q_c = q_3d.contiguous()
        kp_i64 = (
            prefix_k_ptrs_layer
            if prefix_k_ptrs_layer.dtype == torch.int64
            else prefix_k_ptrs_layer.to(torch.int64)
        )
        vp_i64 = (
            prefix_v_ptrs_layer
            if prefix_v_ptrs_layer.dtype == torch.int64
            else prefix_v_ptrs_layer.to(torch.int64)
        )
        pl_i32 = (
            prefix_lens_dev
            if prefix_lens_dev.dtype == torch.int32
            else prefix_lens_dev.to(torch.int32)
        )
        spi_i32 = (
            slot_prefix_idx
            if slot_prefix_idx.dtype == torch.int32
            else slot_prefix_idx.to(torch.int32)
        )
        block_d = max(16, _next_pow2(D))
        c_split = _flash_decode_multiprefix_split_kernel[(B, H_q, splits)](
            q_c,
            kp_i64,
            vp_i64,
            pl_i32,
            spi_i32,
            slots_i32,
            pa,
            pm,
            pl,
            q_c.stride(0),
            q_c.stride(1),
            q_c.stride(2),
            pa.stride(0),
            pa.stride(1),
            pa.stride(2),
            pa.stride(3),
            pm.stride(0),
            pm.stride(1),
            pm.stride(2),
            attn_scale,
            GQA_GROUP=gqa_group,
            HEAD_DIM=D,
            BLOCK_D=block_d,
            BLOCK_N=bn,
            NUM_SPLITS=splits,
            num_warps=4,
            num_stages=2,
        )
        _record_triton_compiled(
            "flash_decode_multiprefix_split",
            c_split,
            extra={
                "GQA_GROUP": gqa_group,
                "HEAD_DIM": D,
                "BLOCK_D": block_d,
                "BLOCK_N": bn,
                "NUM_SPLITS": splits,
            },
        )
        return pa, pm, pl

    # Exact FP32 PyTorch fallback (grouped by unique prefix id + batched matmul)
    pa.zero_()
    pm.fill_(-float("inf"))
    pl.zero_()
    q_g = q_3d.float().view(B, H_kv, gqa_group, D)
    ptrs_populated = bool(
        (prefix_k_ptrs_layer != 0).any().item() or (prefix_v_ptrs_layer != 0).any().item()
    )
    slots_list = slots_i32.to(torch.long).tolist()
    spi_list = slot_prefix_idx.tolist()
    plens_list = prefix_lens_dev.tolist()
    n_spi = len(spi_list)
    n_plens = len(plens_list)

    pref_groups: Dict[int, List[int]] = {}
    for b, slot in enumerate(slots_list):
        if slot < 0 or slot >= n_spi:
            continue
        pidx = int(spi_list[slot])
        if pidx < 0 or pidx >= n_plens:
            continue
        if int(plens_list[pidx]) <= 0:
            continue
        if ptrs_populated and (
            int(prefix_k_ptrs_layer[pidx].item()) == 0
            or int(prefix_v_ptrs_layer[pidx].item()) == 0
        ):
            continue
        pref_groups.setdefault(pidx, []).append(b)

    if pref_groups and (fallback_prefix_k is None or fallback_prefix_v is None):
        raise ValueError(
            "flash_decode_multiprefix_split requires `fallback_prefix_k` and "
            "`fallback_prefix_v` when executing outside Triton CUDA with active prefixes."
        )

    for pidx, b_indices in pref_groups.items():
        assert fallback_prefix_k is not None and fallback_prefix_v is not None
        kp_raw = fallback_prefix_k[pidx] if pidx < len(fallback_prefix_k) else None
        vp_raw = fallback_prefix_v[pidx] if pidx < len(fallback_prefix_v) else None
        if kp_raw is None or vp_raw is None:
            continue
        p_len = int(plens_list[pidx])
        kp_f = (kp_raw.squeeze(0) if kp_raw.ndim == 4 else kp_raw)[:, :p_len, :].to(
            device=q_3d.device, dtype=torch.float32
        )
        vp_f = (vp_raw.squeeze(0) if vp_raw.ndim == 4 else vp_raw)[:, :p_len, :].to(
            device=q_3d.device, dtype=torch.float32
        )
        b_idx_t = torch.tensor(b_indices, device=q_3d.device, dtype=torch.long)
        q_grp = q_g.index_select(0, b_idx_t)  # [B_g, H_kv, G, D]
        B_g = len(b_indices)
        blocks_total = (p_len + bn - 1) // bn
        blocks_per_split = (blocks_total + splits - 1) // splits
        for s_idx in range(splits):
            blk_start = s_idx * blocks_per_split
            blk_end = min(blk_start + blocks_per_split, blocks_total)
            if blk_start >= blk_end:
                continue
            tok_start = blk_start * bn
            tok_end = min(blk_end * bn, p_len)
            ks_seg = kp_f[:, tok_start:tok_end, :].unsqueeze(0)  # [1, H_kv, L_seg, D]
            vs_seg = vp_f[:, tok_start:tok_end, :].unsqueeze(0)
            scores = torch.matmul(q_grp, ks_seg.transpose(-1, -2)) * attn_scale
            m_seg = scores.max(dim=-1).values
            safe_m = torch.where(m_seg == -float("inf"), torch.zeros_like(m_seg), m_seg)
            p_seg = torch.exp(scores - safe_m.unsqueeze(-1))
            acc_seg = torch.matmul(p_seg, vs_seg)
            l_seg = p_seg.sum(dim=-1)
            pa[b_idx_t, :, s_idx, :] = acc_seg.reshape(B_g, H_q, D)
            pm[b_idx_t, :, s_idx] = m_seg.reshape(B_g, H_q)
            pl[b_idx_t, :, s_idx] = l_seg.reshape(B_g, H_q)
    return pa, pm, pl


def flash_decode_indexed_suffix_reduce(
    q: torch.Tensor,
    k_suffix: torch.Tensor,
    v_suffix: torch.Tensor,
    suffix_lens: torch.Tensor,
    slot_ids: torch.Tensor,
    *,
    part_acc: Optional[torch.Tensor] = None,
    part_m: Optional[torch.Tensor] = None,
    part_l: Optional[torch.Tensor] = None,
    has_prefix: Optional[bool] = None,
    suffix_len_add: int = 0,
    scale: Optional[float] = None,
    block_n: int = 64,
    out: Optional[torch.Tensor] = None,
    force_pytorch: bool = False,
) -> torch.Tensor:
    """Kernel 4 wrapper: slot-indexed 4D suffix KV reduce + exact online LSE merge.

    Eliminates `index_select` copies of `k_suffix/v_suffix` by indexing 4D
    `[max_slots, H_kv, max_suffix_len, D]` and `suffix_lens[max_slots]` directly via
    `slot = slot_ids[pid_b]`, with dynamic loop bound `(suf_len + BLOCK_N - 1) // BLOCK_N`.
    """
    keep_4d = q.ndim == 4
    q_3d = q.squeeze(2) if keep_4d else q
    B, H_q, D = int(q_3d.shape[0]), int(q_3d.shape[1]), int(q_3d.shape[2])
    _, H_kv, max_suf_len, _ = k_suffix.shape
    if H_q % H_kv != 0:
        raise ValueError(f"H_q ({H_q}) must be divisible by H_kv ({H_kv})")
    gqa_group = H_q // H_kv
    attn_scale = (D ** -0.5) if scale is None else float(scale)
    bn = max(16, _next_pow2(int(block_n)))
    use_prefix = (
        (part_acc is not None and part_m is not None and part_l is not None)
        if has_prefix is None
        else bool(has_prefix)
    )
    if use_prefix and (part_acc is None or part_m is None or part_l is None):
        raise ValueError("has_prefix=True requires part_acc, part_m, and part_l")

    slots_i32 = (
        slot_ids
        if (slot_ids.device == q_3d.device and slot_ids.dtype == torch.int32)
        else slot_ids.to(device=q_3d.device, dtype=torch.int32)
    )
    out_3d_opt = out.squeeze(2) if (out is not None and out.ndim == 4) else out

    if B == 0:
        empty = q_3d.new_empty((0, H_q, D))
        return empty.unsqueeze(2) if keep_4d else empty

    use_triton = (
        TRITON_AVAILABLE
        and not force_pytorch
        and q_3d.is_cuda
        and k_suffix.is_cuda
        and v_suffix.is_cuda
        and suffix_lens.is_cuda
        and (not use_prefix or (part_acc is not None and part_acc.is_cuda))
    )
    if use_triton:
        q_c = q_3d.contiguous()
        sl_i32 = suffix_lens if suffix_lens.dtype == torch.int32 else suffix_lens.to(torch.int32)
        if (
            out_3d_opt is not None
            and out_3d_opt.shape[0] >= B
            and out_3d_opt.shape[1] >= H_q
            and out_3d_opt.shape[2] >= D
            and out_3d_opt.dtype == q_c.dtype
        ):
            out_t = out_3d_opt[:B, :H_q, :D]
        else:
            out_t = torch.empty((B, H_q, D), device=q_c.device, dtype=q_c.dtype)

        if use_prefix and part_acc is not None and part_m is not None and part_l is not None:
            pa = part_acc
            pm = part_m
            pl = part_l
            splits = int(pa.shape[2])
        else:
            pa = q_c.new_empty((1, 1, 1, 1), dtype=torch.float32)
            pm = q_c.new_empty((1, 1, 1), dtype=torch.float32)
            pl = q_c.new_empty((1, 1, 1), dtype=torch.float32)
            splits = 1

        block_d = max(16, _next_pow2(D))
        c_red = _flash_decode_indexed_suffix_reduce_kernel[(B, H_q)](
            q_c,
            k_suffix,
            v_suffix,
            sl_i32,
            slots_i32,
            pa,
            pm,
            pl,
            out_t,
            q_c.stride(0),
            q_c.stride(1),
            q_c.stride(2),
            k_suffix.stride(0),
            k_suffix.stride(1),
            k_suffix.stride(2),
            k_suffix.stride(3),
            v_suffix.stride(0),
            v_suffix.stride(1),
            v_suffix.stride(2),
            v_suffix.stride(3),
            pa.stride(0),
            pa.stride(1),
            pa.stride(2),
            pa.stride(3),
            pm.stride(0),
            pm.stride(1),
            pm.stride(2),
            out_t.stride(0),
            out_t.stride(1),
            out_t.stride(2),
            int(max_suf_len),
            attn_scale,
            GQA_GROUP=gqa_group,
            HEAD_DIM=D,
            BLOCK_D=block_d,
            BLOCK_N=bn,
            NUM_SPLITS=splits,
            HAS_PREFIX=use_prefix,
            SUFFIX_LEN_ADD=int(suffix_len_add),
            num_warps=4,
            num_stages=2,
        )
        _record_triton_compiled(
            "flash_decode_indexed_suffix_reduce",
            c_red,
            extra={
                "GQA_GROUP": gqa_group,
                "HEAD_DIM": D,
                "BLOCK_D": block_d,
                "BLOCK_N": bn,
                "NUM_SPLITS": splits,
                "HAS_PREFIX": use_prefix,
                "SUFFIX_LEN_ADD": int(suffix_len_add),
            },
        )
        if (
            out_3d_opt is not None
            and out_t.data_ptr() != out_3d_opt.data_ptr()
            and out_3d_opt.shape[0] >= B
            and out_3d_opt.shape[1] >= H_q
            and out_3d_opt.shape[2] >= D
        ):
            out_3d_opt[:B, :H_q, :D].copy_(out_t.to(out_3d_opt.dtype))
            out_t = out_3d_opt[:B, :H_q, :D]
        return out_t.unsqueeze(2) if keep_4d else out_t

    # Exact FP32 vectorized online-LSE PyTorch fallback (slot-indexed)
    m_i = torch.full((B, H_q), -float("inf"), device=q_3d.device, dtype=torch.float32)
    l_i = torch.zeros((B, H_q), device=q_3d.device, dtype=torch.float32)
    acc = torch.zeros((B, H_q, D), device=q_3d.device, dtype=torch.float32)

    if use_prefix and part_acc is not None and part_m is not None and part_l is not None:
        splits = int(part_acc.shape[2])
        for s_idx in range(splits):
            m_s = part_m[:B, :H_q, s_idx].float()
            l_s = part_l[:B, :H_q, s_idx].float()
            acc_s = part_acc[:B, :H_q, s_idx, :D].float()
            valid_s = l_s > 0.0
            m_new = torch.where(valid_s, torch.maximum(m_i, m_s), m_i)
            safe_m = torch.where(m_new == -float("inf"), torch.zeros_like(m_new), m_new)
            alpha_i = torch.where(m_i == -float("inf"), torch.zeros_like(m_i), torch.exp(m_i - safe_m))
            alpha_s = torch.where(
                valid_s & (m_s != -float("inf")), torch.exp(m_s - safe_m), torch.zeros_like(m_s)
            )
            acc = torch.where(
                valid_s.unsqueeze(-1),
                acc * alpha_i.unsqueeze(-1) + acc_s * alpha_s.unsqueeze(-1),
                acc,
            )
            l_i = torch.where(valid_s, l_i * alpha_i + l_s * alpha_s, l_i)
            m_i = m_new

    slots_l = slots_i32.to(torch.long)
    in_slot_range = (slots_l >= 0) & (slots_l < int(suffix_lens.shape[0]))
    safe_slots = slots_l.clamp(0, max(0, int(suffix_lens.shape[0]) - 1))
    suf_lens_b = torch.where(
        in_slot_range,
        (suffix_lens.index_select(0, safe_slots).to(torch.long) + int(suffix_len_add)).clamp(0, int(max_suf_len)),
        torch.zeros_like(safe_slots),
    )
    max_s = int(suf_lens_b.max().item()) if B > 0 else 0
    if max_s > 0:
        q_g = q_3d.float().view(B, H_kv, gqa_group, D)
        ks_act = k_suffix.index_select(0, safe_slots)[:, :, :max_s, :].float()
        vs_act = v_suffix.index_select(0, safe_slots)[:, :, :max_s, :].float()
        scores_s = torch.matmul(q_g, ks_act.transpose(-1, -2)) * attn_scale
        pos_s = torch.arange(max_s, device=q_3d.device, dtype=torch.long)
        valid_tok = pos_s[None, :] < suf_lens_b[:, None]  # [B, max_s]
        scores_s = scores_s.masked_fill(~valid_tok[:, None, None, :], -float("inf"))
        m_s = scores_s.max(dim=-1).values.reshape(B, H_q)
        m_new = torch.maximum(m_i, m_s)
        safe_m = torch.where(m_new == -float("inf"), torch.zeros_like(m_new), m_new)
        alpha = torch.where(m_i == -float("inf"), torch.zeros_like(m_i), torch.exp(m_i - safe_m))
        p_s = torch.where(
            valid_tok[:, None, None, :],
            torch.exp(scores_s - safe_m.view(B, H_kv, gqa_group, 1)),
            torch.zeros_like(scores_s),
        )
        acc_s = torch.matmul(p_s, vs_act).reshape(B, H_q, D)
        l_s = p_s.sum(dim=-1).reshape(B, H_q)
        acc = acc * alpha.unsqueeze(-1) + acc_s
        l_i = l_i * alpha + l_s
        m_i = m_new

    inv_l = torch.where(l_i > 0.0, 1.0 / l_i, torch.zeros_like(l_i))
    res = (acc * inv_l.unsqueeze(-1)).to(q_3d.dtype)
    if out_3d_opt is not None and out_3d_opt.shape[0] >= B and out_3d_opt.shape[1] >= H_q and out_3d_opt.shape[2] >= D:
        out_3d_opt[:B, :H_q, :D].copy_(res.to(out_3d_opt.dtype))
        res = out_3d_opt[:B, :H_q, :D]
    return res.unsqueeze(2) if keep_4d else res


def flash_decode_multiprefix_indexed_gqa(
    q: torch.Tensor,
    k_suffix: torch.Tensor,
    v_suffix: torch.Tensor,
    suffix_lens: torch.Tensor,
    slot_ids: torch.Tensor,
    *,
    prefix_k_ptrs_layer: Optional[torch.Tensor] = None,
    prefix_v_ptrs_layer: Optional[torch.Tensor] = None,
    prefix_lens_dev: Optional[torch.Tensor] = None,
    slot_prefix_idx: Optional[torch.Tensor] = None,
    suffix_len_add: int = 0,
    scale: Optional[float] = None,
    num_splits: int = 8,
    block_n: int = 64,
    part_acc: Optional[torch.Tensor] = None,
    part_m: Optional[torch.Tensor] = None,
    part_l: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    fallback_prefix_k: Optional[Sequence[Optional[torch.Tensor]]] = None,
    fallback_prefix_v: Optional[Sequence[Optional[torch.Tensor]]] = None,
    force_pytorch: bool = False,
) -> torch.Tensor:
    """Composite 2-pass multi-prefix + slot-indexed suffix GQA FlashDecoding helper."""
    has_pref = (
        prefix_k_ptrs_layer is not None
        and prefix_v_ptrs_layer is not None
        and prefix_lens_dev is not None
        and slot_prefix_idx is not None
    )
    use_triton = (
        TRITON_AVAILABLE
        and not force_pytorch
        and q.is_cuda
        and k_suffix.is_cuda
        and v_suffix.is_cuda
        and suffix_lens.is_cuda
        and (
            not has_pref
            or (
                prefix_k_ptrs_layer is not None
                and prefix_k_ptrs_layer.is_cuda
                and prefix_v_ptrs_layer is not None
                and prefix_v_ptrs_layer.is_cuda
                and prefix_lens_dev is not None
                and prefix_lens_dev.is_cuda
                and slot_prefix_idx is not None
                and slot_prefix_idx.is_cuda
            )
        )
    )
    if use_triton:
        if has_pref:
            assert prefix_k_ptrs_layer is not None
            assert prefix_v_ptrs_layer is not None
            assert prefix_lens_dev is not None
            assert slot_prefix_idx is not None
            pa, pm, pl = flash_decode_multiprefix_split(
                q=q,
                prefix_k_ptrs_layer=prefix_k_ptrs_layer,
                prefix_v_ptrs_layer=prefix_v_ptrs_layer,
                prefix_lens_dev=prefix_lens_dev,
                slot_prefix_idx=slot_prefix_idx,
                slot_ids=slot_ids,
                num_kv_heads=int(k_suffix.shape[1]),
                scale=scale,
                num_splits=num_splits,
                block_n=block_n,
                part_acc=part_acc,
                part_m=part_m,
                part_l=part_l,
                fallback_prefix_k=fallback_prefix_k,
                fallback_prefix_v=fallback_prefix_v,
                force_pytorch=False,
            )
        else:
            pa = pm = pl = None

        return flash_decode_indexed_suffix_reduce(
            q=q,
            k_suffix=k_suffix,
            v_suffix=v_suffix,
            suffix_lens=suffix_lens,
            slot_ids=slot_ids,
            part_acc=pa,
            part_m=pm,
            part_l=pl,
            has_prefix=has_pref,
            suffix_len_add=suffix_len_add,
            scale=scale,
            block_n=block_n,
            out=out,
            force_pytorch=False,
        )

    # Fast vectorized CPU / PyTorch fallback (zero B*NUM_SPLITS split-loop overhead,
    # mathematically identical FP32 online-LSE across shared prefix + slot-indexed suffix)
    keep_4d = q.ndim == 4
    q_3d = q.squeeze(2) if keep_4d else q
    B, H_q, D = int(q_3d.shape[0]), int(q_3d.shape[1]), int(q_3d.shape[2])
    _, H_kv, max_suf_len, _ = k_suffix.shape
    if H_q % H_kv != 0:
        raise ValueError(f"H_q ({H_q}) must be divisible by H_kv ({H_kv})")
    gqa_group = H_q // H_kv
    attn_scale = (D ** -0.5) if scale is None else float(scale)
    out_3d_opt = out.squeeze(2) if (out is not None and out.ndim == 4) else out

    if B == 0:
        empty = q_3d.new_empty((0, H_q, D))
        return empty.unsqueeze(2) if keep_4d else empty

    slots_l = slot_ids.to(device=q_3d.device, dtype=torch.long)
    q_g = q_3d.float().view(B, H_kv, gqa_group, D)
    m_i = torch.full((B, H_kv, gqa_group), -float("inf"), device=q_3d.device, dtype=torch.float32)
    l_i = torch.zeros((B, H_kv, gqa_group), device=q_3d.device, dtype=torch.float32)
    acc = torch.zeros((B, H_kv, gqa_group, D), device=q_3d.device, dtype=torch.float32)

    # Pass 1: Vectorized single-shot prefix attention grouped by unique prefix index
    if (
        has_pref
        and prefix_k_ptrs_layer is not None
        and prefix_v_ptrs_layer is not None
        and prefix_lens_dev is not None
        and slot_prefix_idx is not None
    ):
        ptrs_populated = bool(
            (prefix_k_ptrs_layer != 0).any().item() or (prefix_v_ptrs_layer != 0).any().item()
        )
        slots_list = slots_l.tolist()
        spi_list = slot_prefix_idx.tolist()
        plens_list = prefix_lens_dev.tolist()
        n_spi = len(spi_list)
        n_plens = len(plens_list)
        pref_groups: Dict[int, List[int]] = {}
        for b, slot in enumerate(slots_list):
            if slot < 0 or slot >= n_spi:
                continue
            pidx = int(spi_list[slot])
            if pidx < 0 or pidx >= n_plens or int(plens_list[pidx]) <= 0:
                continue
            if ptrs_populated and (
                int(prefix_k_ptrs_layer[pidx].item()) == 0
                or int(prefix_v_ptrs_layer[pidx].item()) == 0
            ):
                continue
            pref_groups.setdefault(pidx, []).append(b)

        if pref_groups and (fallback_prefix_k is None or fallback_prefix_v is None):
            raise ValueError(
                "flash_decode_multiprefix_indexed_gqa requires `fallback_prefix_k` and "
                "`fallback_prefix_v` when executing outside Triton CUDA with active prefixes."
            )

        for pidx, b_indices in pref_groups.items():
            assert fallback_prefix_k is not None and fallback_prefix_v is not None
            kp_raw = fallback_prefix_k[pidx] if pidx < len(fallback_prefix_k) else None
            vp_raw = fallback_prefix_v[pidx] if pidx < len(fallback_prefix_v) else None
            if kp_raw is None or vp_raw is None:
                continue
            p_len = int(plens_list[pidx])
            kp_f = (kp_raw.squeeze(0) if kp_raw.ndim == 4 else kp_raw)[:, :p_len, :].to(
                device=q_3d.device, dtype=torch.float32
            ).unsqueeze(0)  # [1, H_kv, p_len, D]
            vp_f = (vp_raw.squeeze(0) if vp_raw.ndim == 4 else vp_raw)[:, :p_len, :].to(
                device=q_3d.device, dtype=torch.float32
            ).unsqueeze(0)
            if len(b_indices) == B:
                scores_p = torch.matmul(q_g, kp_f.transpose(-1, -2)) * attn_scale
                m_p = scores_p.max(dim=-1).values
                safe_m = torch.where(m_p == -float("inf"), torch.zeros_like(m_p), m_p)
                p_p = torch.exp(scores_p - safe_m.unsqueeze(-1))
                acc = torch.matmul(p_p, vp_f)
                l_i = p_p.sum(dim=-1)
                m_i = m_p
            else:
                b_idx_t = torch.tensor(b_indices, device=q_3d.device, dtype=torch.long)
                q_grp = q_g.index_select(0, b_idx_t)
                scores_p = torch.matmul(q_grp, kp_f.transpose(-1, -2)) * attn_scale
                m_p = scores_p.max(dim=-1).values
                safe_m = torch.where(m_p == -float("inf"), torch.zeros_like(m_p), m_p)
                p_p = torch.exp(scores_p - safe_m.unsqueeze(-1))
                acc[b_idx_t] = torch.matmul(p_p, vp_f)
                l_i[b_idx_t] = p_p.sum(dim=-1)
                m_i[b_idx_t] = m_p

    # Pass 2: Vectorized single-shot slot-indexed suffix online LSE merge
    in_slot_range = (slots_l >= 0) & (slots_l < int(suffix_lens.shape[0]))
    safe_slots = slots_l.clamp(0, max(0, int(suffix_lens.shape[0]) - 1))
    suf_lens_b = torch.where(
        in_slot_range,
        (suffix_lens.index_select(0, safe_slots).to(torch.long) + int(suffix_len_add)).clamp(0, int(max_suf_len)),
        torch.zeros_like(safe_slots),
    )
    max_s = int(suf_lens_b.max().item()) if B > 0 else 0
    if max_s > 0:
        ks_act = k_suffix.index_select(0, safe_slots)[:, :, :max_s, :].float()
        vs_act = v_suffix.index_select(0, safe_slots)[:, :, :max_s, :].float()
        scores_s = torch.matmul(q_g, ks_act.transpose(-1, -2)) * attn_scale
        pos_s = torch.arange(max_s, device=q_3d.device, dtype=torch.long)
        valid_tok = pos_s[None, :] < suf_lens_b[:, None]
        scores_s = scores_s.masked_fill(~valid_tok[:, None, None, :], -float("inf"))
        m_s = scores_s.max(dim=-1).values
        m_new = torch.maximum(m_i, m_s)
        safe_m = torch.where(m_new == -float("inf"), torch.zeros_like(m_new), m_new)
        alpha = torch.where(m_i == -float("inf"), torch.zeros_like(m_i), torch.exp(m_i - safe_m))
        p_s = torch.where(
            valid_tok[:, None, None, :],
            torch.exp(scores_s - safe_m.unsqueeze(-1)),
            torch.zeros_like(scores_s),
        )
        acc = acc * alpha.unsqueeze(-1) + torch.matmul(p_s, vs_act)
        l_i = l_i * alpha + p_s.sum(dim=-1)
        m_i = m_new

    inv_l = torch.where(l_i > 0.0, 1.0 / l_i, torch.zeros_like(l_i))
    res = (acc * inv_l.unsqueeze(-1)).reshape(B, H_q, D).to(q_3d.dtype)
    if out_3d_opt is not None and out_3d_opt.shape[0] >= B and out_3d_opt.shape[1] >= H_q and out_3d_opt.shape[2] >= D:
        out_3d_opt[:B, :H_q, :D].copy_(res.to(out_3d_opt.dtype))
        res = out_3d_opt[:B, :H_q, :D]
    return res.unsqueeze(2) if keep_4d else res


def scatter_prefill_suffix_kv(
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    k_suffix: torch.Tensor,
    v_suffix: torch.Tensor,
    slot_id_dev: Union[torch.Tensor, int],
    suffix_len_before_dev: Union[torch.Tensor, int],
    valid_s_dev: Union[torch.Tensor, int],
    *,
    force_pytorch: bool = False,
) -> None:
    """CUDA-Graph-safe bounded scatter of `[1, H_kv, S, D]` into 4D `k_suffix/v_suffix` for `pos < valid_s_dev`."""
    kn_3d = k_new.squeeze(0) if k_new.ndim == 4 else k_new
    vn_3d = v_new.squeeze(0) if v_new.ndim == 4 else v_new
    H_kv, S, D = int(kn_3d.shape[0]), int(kn_3d.shape[1]), int(kn_3d.shape[2])
    max_suf_len = int(k_suffix.shape[2])
    if S == 0:
        return

    use_triton = (
        TRITON_AVAILABLE
        and not force_pytorch
        and kn_3d.is_cuda
        and vn_3d.is_cuda
        and k_suffix.is_cuda
        and v_suffix.is_cuda
    )
    if use_triton:
        slot_dev = _as_dev_i32_scalar(slot_id_dev, kn_3d.device)
        suf_dev = _as_dev_i32_scalar(suffix_len_before_dev, kn_3d.device)
        val_dev = _as_dev_i32_scalar(valid_s_dev, kn_3d.device)
        block_d = max(16, _next_pow2(D))
        c_scat = _scatter_prefill_suffix_kv_kernel[(H_kv, S)](
            kn_3d,
            vn_3d,
            k_suffix,
            v_suffix,
            slot_dev,
            suf_dev,
            val_dev,
            kn_3d.stride(0),
            kn_3d.stride(1),
            kn_3d.stride(2),
            vn_3d.stride(0),
            vn_3d.stride(1),
            vn_3d.stride(2),
            k_suffix.stride(0),
            k_suffix.stride(1),
            k_suffix.stride(2),
            k_suffix.stride(3),
            v_suffix.stride(0),
            v_suffix.stride(1),
            v_suffix.stride(2),
            v_suffix.stride(3),
            S,
            max_suf_len,
            HEAD_DIM=D,
            BLOCK_D=block_d,
            num_warps=4,
        )
        _record_triton_compiled(
            "scatter_prefill_suffix_kv",
            c_scat,
            extra={"HEAD_DIM": D, "BLOCK_D": block_d, "S": S},
        )
        return

    slot = _scalar_to_int(slot_id_dev)
    suf_before = max(0, _scalar_to_int(suffix_len_before_dev))
    valid_s = max(0, min(_scalar_to_int(valid_s_dev), S))
    copy_len = max(0, min(valid_s, max_suf_len - suf_before))
    if copy_len > 0:
        k_suffix[slot, :, suf_before : suf_before + copy_len, :].copy_(
            kn_3d[:, :copy_len, :].to(k_suffix.dtype)
        )
        v_suffix[slot, :, suf_before : suf_before + copy_len, :].copy_(
            vn_3d[:, :copy_len, :].to(v_suffix.dtype)
        )


def flash_prefill_multiprefix_2pass(
    q: torch.Tensor,
    k_suffix: torch.Tensor,
    v_suffix: torch.Tensor,
    slot_id_dev: Union[torch.Tensor, int],
    suffix_len_before_dev: Union[torch.Tensor, int],
    valid_s_dev: Union[torch.Tensor, int],
    *,
    prefix_k_ptrs_layer: Optional[torch.Tensor] = None,
    prefix_v_ptrs_layer: Optional[torch.Tensor] = None,
    prefix_lens_dev: Optional[torch.Tensor] = None,
    slot_prefix_idx: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    out: Optional[torch.Tensor] = None,
    block_m: int = 32,
    block_n: Optional[int] = None,
    fallback_prefix_k: Optional[Sequence[Optional[torch.Tensor]]] = None,
    fallback_prefix_v: Optional[Sequence[Optional[torch.Tensor]]] = None,
    force_pytorch: bool = False,
) -> torch.Tensor:
    """Kernel 5 wrapper: 2-Pass register-resident online-LSE chunked prefill FlashAttention.

    Computes exact attention for `[1, H_q, S, D]` (or `[H_q, S, D]`) with:
    - Static `S` (e.g. `S=256` inside Prefill CUDA Graph) and device scalar `valid_s_dev: int32[1]`
      so tail chunks (`1 <= valid_s < S`) stay inside CG with zero Eager fallback.
    - Pass 1: Non-causal attention over shared `prefix_k/v` (skipped if `slot_prefix_idx < 0` or `ptr == 0`).
    - Pass 2: Causal attention over `k_suffix/v_suffix[slot, :suffix_len_before + valid_s]`
      merged directly in FP32 registers (zero boolean mask allocation).
    """
    keep_4d = q.ndim == 4
    q_3d = q.squeeze(0) if keep_4d else q
    H_q, S, D = int(q_3d.shape[0]), int(q_3d.shape[1]), int(q_3d.shape[2])
    _, H_kv, max_suf_len, _ = k_suffix.shape
    if H_q % H_kv != 0:
        raise ValueError(f"H_q ({H_q}) must be divisible by H_kv ({H_kv})")
    gqa_group = H_q // H_kv
    attn_scale = (D ** -0.5) if scale is None else float(scale)

    has_prefix = (
        prefix_k_ptrs_layer is not None
        and prefix_v_ptrs_layer is not None
        and prefix_lens_dev is not None
        and slot_prefix_idx is not None
    )
    out_3d_opt = out.squeeze(0) if (out is not None and out.ndim == 4) else out

    if S == 0:
        empty = q_3d.new_empty((H_q, 0, D))
        return empty.unsqueeze(0) if keep_4d else empty

    use_triton = (
        TRITON_AVAILABLE
        and not force_pytorch
        and q_3d.is_cuda
        and k_suffix.is_cuda
        and v_suffix.is_cuda
        and (
            not has_prefix
            or (
                prefix_k_ptrs_layer is not None
                and prefix_k_ptrs_layer.is_cuda
                and prefix_v_ptrs_layer is not None
                and prefix_v_ptrs_layer.is_cuda
                and prefix_lens_dev is not None
                and prefix_lens_dev.is_cuda
                and slot_prefix_idx is not None
                and slot_prefix_idx.is_cuda
            )
        )
    )
    if use_triton:
        q_c = q_3d.to(k_suffix.dtype).contiguous()
        slot_dev = _as_dev_i32_scalar(slot_id_dev, q_c.device)
        suf_dev = _as_dev_i32_scalar(suffix_len_before_dev, q_c.device)
        val_dev = _as_dev_i32_scalar(valid_s_dev, q_c.device)

        if (
            out_3d_opt is not None
            and out_3d_opt.shape[0] >= H_q
            and out_3d_opt.shape[1] >= S
            and out_3d_opt.shape[2] >= D
            and out_3d_opt.dtype == q_3d.dtype
        ):
            out_t = out_3d_opt[:H_q, :S, :D]
        else:
            out_t = torch.empty((H_q, S, D), device=q_c.device, dtype=q_3d.dtype)

        if has_prefix:
            assert prefix_k_ptrs_layer is not None
            assert prefix_v_ptrs_layer is not None
            assert prefix_lens_dev is not None
            assert slot_prefix_idx is not None
            kp_i64 = (
                prefix_k_ptrs_layer
                if prefix_k_ptrs_layer.dtype == torch.int64
                else prefix_k_ptrs_layer.to(torch.int64)
            )
            vp_i64 = (
                prefix_v_ptrs_layer
                if prefix_v_ptrs_layer.dtype == torch.int64
                else prefix_v_ptrs_layer.to(torch.int64)
            )
            pl_i32 = (
                prefix_lens_dev
                if prefix_lens_dev.dtype == torch.int32
                else prefix_lens_dev.to(torch.int32)
            )
            spi_i32 = (
                slot_prefix_idx
                if slot_prefix_idx.dtype == torch.int32
                else slot_prefix_idx.to(torch.int32)
            )
        else:
            kp_i64 = q_c.new_zeros((1,), dtype=torch.int64)
            vp_i64 = q_c.new_zeros((1,), dtype=torch.int64)
            pl_i32 = q_c.new_zeros((1,), dtype=torch.int32)
            spi_i32 = q_c.new_full((1,), -1, dtype=torch.int32)

        is_fp32 = k_suffix.dtype == torch.float32
        bm = max(16, _next_pow2(max(16, int(block_m))))
        if block_n is None:
            bn = 32 if (is_fp32 or D >= 128) else 64
        else:
            bn = max(16, _next_pow2(max(16, int(block_n))))
        block_d = max(16, _next_pow2(D))
        grid_m = (S + bm - 1) // bm
        stages = 1 if is_fp32 else 2

        c_pref = _flash_prefill_multiprefix_2pass_kernel[(grid_m, H_q)](
            q_c,
            kp_i64,
            vp_i64,
            pl_i32,
            spi_i32,
            k_suffix,
            v_suffix,
            slot_dev,
            suf_dev,
            val_dev,
            out_t,
            q_c.stride(0),
            q_c.stride(1),
            q_c.stride(2),
            k_suffix.stride(0),
            k_suffix.stride(1),
            k_suffix.stride(2),
            k_suffix.stride(3),
            v_suffix.stride(0),
            v_suffix.stride(1),
            v_suffix.stride(2),
            v_suffix.stride(3),
            out_t.stride(0),
            out_t.stride(1),
            out_t.stride(2),
            S,
            int(max_suf_len),
            attn_scale,
            GQA_GROUP=gqa_group,
            HEAD_DIM=D,
            BLOCK_D=block_d,
            BLOCK_M=bm,
            BLOCK_N=bn,
            HAS_PREFIX=has_prefix,
            IS_FP32=is_fp32,
            num_warps=4,
            num_stages=stages,
        )
        _record_triton_compiled(
            "flash_prefill_multiprefix_2pass",
            c_pref,
            extra={
                "GQA_GROUP": gqa_group,
                "HEAD_DIM": D,
                "BLOCK_D": block_d,
                "BLOCK_M": bm,
                "BLOCK_N": bn,
                "HAS_PREFIX": has_prefix,
                "IS_FP32": is_fp32,
                "S": S,
            },
        )
        if (
            out_3d_opt is not None
            and out_t.data_ptr() != out_3d_opt.data_ptr()
            and out_3d_opt.shape[0] >= H_q
            and out_3d_opt.shape[1] >= S
            and out_3d_opt.shape[2] >= D
        ):
            out_3d_opt[:H_q, :S, :D].copy_(out_t.to(out_3d_opt.dtype))
            out_t = out_3d_opt[:H_q, :S, :D]
        return out_t.unsqueeze(0) if keep_4d else out_t

    # Exact FP32 2-pass online-LSE PyTorch fallback
    slot = _scalar_to_int(slot_id_dev)
    suf_before = max(0, _scalar_to_int(suffix_len_before_dev))
    valid_s = max(0, min(_scalar_to_int(valid_s_dev), S))

    out_full = torch.zeros((H_q, S, D), device=q_3d.device, dtype=q_3d.dtype)
    if valid_s > 0:
        q_valid = q_3d[:, :valid_s, :].float().view(H_kv, gqa_group, valid_s, D)
        m_i = torch.full((H_kv, gqa_group, valid_s), -float("inf"), device=q_3d.device, dtype=torch.float32)
        l_i = torch.zeros((H_kv, gqa_group, valid_s), device=q_3d.device, dtype=torch.float32)
        acc = torch.zeros((H_kv, gqa_group, valid_s, D), device=q_3d.device, dtype=torch.float32)

        # Pass 1: Non-causal prefix
        if (
            has_prefix
            and prefix_k_ptrs_layer is not None
            and prefix_v_ptrs_layer is not None
            and prefix_lens_dev is not None
            and slot_prefix_idx is not None
            and 0 <= slot < int(slot_prefix_idx.shape[0])
        ):
            pidx = int(slot_prefix_idx[slot].item())
            if 0 <= pidx < int(prefix_lens_dev.shape[0]):
                p_len = int(prefix_lens_dev[pidx].item())
                ptrs_populated = bool(
                    (prefix_k_ptrs_layer != 0).any().item() or (prefix_v_ptrs_layer != 0).any().item()
                )
                ptr_ok = (not ptrs_populated) or (
                    int(prefix_k_ptrs_layer[pidx].item()) != 0
                    and int(prefix_v_ptrs_layer[pidx].item()) != 0
                )
                if p_len > 0 and ptr_ok:
                    if fallback_prefix_k is None or fallback_prefix_v is None:
                        raise ValueError(
                            "flash_prefill_multiprefix_2pass requires `fallback_prefix_k` and "
                            "`fallback_prefix_v` when executing outside Triton CUDA with active prefixes."
                        )
                    kp_raw = fallback_prefix_k[pidx] if pidx < len(fallback_prefix_k) else None
                    vp_raw = fallback_prefix_v[pidx] if pidx < len(fallback_prefix_v) else None
                    if kp_raw is not None and vp_raw is not None:
                        kp_3d = (kp_raw.squeeze(0) if kp_raw.ndim == 4 else kp_raw)[:, :p_len, :].to(
                            device=q_3d.device, dtype=torch.float32
                        )
                        vp_3d = (vp_raw.squeeze(0) if vp_raw.ndim == 4 else vp_raw)[:, :p_len, :].to(
                            device=q_3d.device, dtype=torch.float32
                        )
                        scores_p = torch.einsum("hgmd,hnd->hgmn", q_valid, kp_3d) * attn_scale
                        m_p = scores_p.max(dim=-1).values
                        m_new = torch.maximum(m_i, m_p)
                        safe_m = torch.where(m_new == -float("inf"), torch.zeros_like(m_new), m_new)
                        p_p = torch.exp(scores_p - safe_m.unsqueeze(-1))
                        acc = torch.einsum("hgmn,hnd->hgmd", p_p, vp_3d)
                        l_i = p_p.sum(dim=-1)
                        m_i = m_new

        # Pass 2: Causal suffix
        total_suf = min(suf_before + valid_s, int(max_suf_len))
        if total_suf > 0 and 0 <= slot < int(k_suffix.shape[0]):
            ks_3d = k_suffix[slot, :, :total_suf, :].to(device=q_3d.device, dtype=torch.float32)
            vs_3d = v_suffix[slot, :, :total_suf, :].to(device=q_3d.device, dtype=torch.float32)
            scores_s = torch.einsum("hgmd,hnd->hgmn", q_valid, ks_3d) * attn_scale
            q_pos = torch.arange(valid_s, device=q_3d.device, dtype=torch.long) + suf_before
            k_pos = torch.arange(total_suf, device=q_3d.device, dtype=torch.long)
            causal = k_pos[None, :] <= q_pos[:, None]  # [valid_s, total_suf]
            scores_s = scores_s.masked_fill(~causal[None, None, :, :], -float("inf"))
            m_s = scores_s.max(dim=-1).values
            m_new = torch.maximum(m_i, m_s)
            safe_m = torch.where(m_new == -float("inf"), torch.zeros_like(m_new), m_new)
            alpha = torch.where(m_i == -float("inf"), torch.zeros_like(m_i), torch.exp(m_i - safe_m))
            p_s = torch.where(
                causal[None, None, :, :],
                torch.exp(scores_s - safe_m.unsqueeze(-1)),
                torch.zeros_like(scores_s),
            )
            acc = acc * alpha.unsqueeze(-1) + torch.einsum("hgmn,hnd->hgmd", p_s, vs_3d)
            l_i = l_i * alpha + p_s.sum(dim=-1)
            m_i = m_new

        inv_l = torch.where(l_i > 0.0, 1.0 / l_i, torch.zeros_like(l_i))
        out_valid = (acc * inv_l.unsqueeze(-1)).reshape(H_q, valid_s, D).to(q_3d.dtype)
        out_full[:, :valid_s, :] = out_valid

    if (
        out_3d_opt is not None
        and out_3d_opt.shape[0] >= H_q
        and out_3d_opt.shape[1] >= S
        and out_3d_opt.shape[2] >= D
    ):
        out_3d_opt[:H_q, :S, :D].copy_(out_full.to(out_3d_opt.dtype))
        out_full = out_3d_opt[:H_q, :S, :D]
    return out_full.unsqueeze(0) if keep_4d else out_full

