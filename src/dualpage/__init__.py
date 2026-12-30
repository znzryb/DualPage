"""DualPage: Exact Primal-Dual Fast-Weight Virtualization for High-Concurrency TTT LLM Serving."""

from .baselines import (
    CoWPLLMFP32Baseline,
    CoWRWTTTBaseline,
    PLLMFP32Baseline,
    RWTTTBaseline,
    StaticBaseBaseline,
)
from .config import DualPageConfig
from .kernels import (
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
from .llama_engine import LlamaTTTNTPDualPageEngine, load_llama_ttt_weights_from_checkpoint
from .manager import DualPagePool, DualPageStateManager, RadixAnchorPool
from .qwen3_engine import (
    Qwen3DualPageEngine,
    SharedPrefixKVCache,
    StaticKVCache,
    load_ttt_weights_from_checkpoint,
)
from .reference import (
    OfficialSequentialTTTReference,
    compute_chunk_eta_eff,
    compute_chunk_frobenius_norm_dual,
    intra_chunk_conv1d,
)
from .select_ttt import (
    attach_query_to_shared_dual_doc,
    compute_doc_lse_and_normed_h,
    compute_select_ttt_multipliers,
    score_chunks_for_query,
    score_chunks_for_query_reference,
)
from .serving_engine import ContinuousBatchingDriver, RequestSpec
from .ttt_ntp import (
    TTTNTPDualPageManager,
    TTTNTPSequentialReference,
    dense_specnorm_sigma,
    dual_specnorm_sigma,
    dual_update_row_norm_sq,
)

__all__ = [
    "DualPageConfig",
    "OfficialSequentialTTTReference",
    "intra_chunk_conv1d",
    "compute_chunk_frobenius_norm_dual",
    "compute_chunk_eta_eff",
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
    "RadixAnchorPool",
    "DualPagePool",
    "DualPageStateManager",
    "RWTTTBaseline",
    "CoWRWTTTBaseline",
    "PLLMFP32Baseline",
    "CoWPLLMFP32Baseline",
    "StaticBaseBaseline",
    "Qwen3DualPageEngine",
    "LlamaTTTNTPDualPageEngine",
    "SharedPrefixKVCache",
    "StaticKVCache",
    "load_ttt_weights_from_checkpoint",
    "load_llama_ttt_weights_from_checkpoint",
    "compute_doc_lse_and_normed_h",
    "score_chunks_for_query",
    "score_chunks_for_query_reference",
    "compute_select_ttt_multipliers",
    "attach_query_to_shared_dual_doc",
    "dual_specnorm_sigma",
    "dense_specnorm_sigma",
    "dual_update_row_norm_sq",
    "TTTNTPSequentialReference",
    "TTTNTPDualPageManager",
    "RequestSpec",
    "ContinuousBatchingDriver",
]
