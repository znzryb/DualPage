"""Triton and PyTorch fallback kernels for DualPage."""

from .flash_dual_ttt import (
    TRITON_AVAILABLE,
    advance_chunk_pointers,
    flash_decode_prefix_suffix_gqa,
    flash_dual_ttt,
    get_kernel_telemetry,
    next_token_stage_update,
    paged_anchor_bf16_readout,
    paged_primal_fp32_readout,
    recommended_split_t,
    reset_kernel_telemetry,
    streaming_conv1d_stage_update,
)

__all__ = [
    "TRITON_AVAILABLE",
    "advance_chunk_pointers",
    "flash_decode_prefix_suffix_gqa",
    "flash_dual_ttt",
    "recommended_split_t",
    "next_token_stage_update",
    "paged_anchor_bf16_readout",
    "paged_primal_fp32_readout",
    "streaming_conv1d_stage_update",
    "get_kernel_telemetry",
    "reset_kernel_telemetry",
]
