"""Configuration and exact Primal-Dual hardware roofline formulas for DualPage."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, Optional, Tuple

import torch


# Exact ncu_informed 4-parameter hardware model constants (from calibrate_ncu_informed_model)
# and linear 6-layer promotion cost model t_promo(k) = a + b * k (ms).
# Note: "g4" is the Colab platform mapping key for NVIDIA RTX PRO 6000 Blackwell Server Edition.
NCU_CALIBRATED_HW_PARAMS: Dict[str, Dict[str, Any]] = {
    "l4": {
        "gpu_name": "NVIDIA L4",
        "bw_hbm_gbs": 261.7973,
        "bw_l2_gbs": 1047.1893,
        "rho_l2": 0.94213,
        "t_launch_ms": 0.054374,
        "t_promo_intercept_ms": 24.5000,
        "t_promo_slope_ms_per_chunk": 6.8200,
        "t_promo": (24.5000, 6.8200),
        "seed_promo_latency_ms": 24.5000 + 6.8200,
    },
    "a100": {
        "gpu_name": "NVIDIA A100-SXM4-40GB",
        "bw_hbm_gbs": 1295.9718,
        "bw_l2_gbs": 2669.3949,
        "rho_l2": 0.99064,
        "t_launch_ms": 0.256579,
        "t_promo_intercept_ms": 5.0500,
        "t_promo_slope_ms_per_chunk": 1.9100,
        "t_promo": (5.0500, 1.9100),
        "seed_promo_latency_ms": 5.0500 + 1.9100,
    },
    "g4": {
        "gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
        "bw_hbm_gbs": 1542.5719,
        "bw_l2_gbs": 4517.0780,
        "rho_l2": 0.99355,
        "t_launch_ms": 0.118728,
        "t_promo_intercept_ms": 3.8400,
        "t_promo_slope_ms_per_chunk": 1.0300,
        "t_promo": (3.8400, 1.0300),
        "seed_promo_latency_ms": 3.8400 + 1.0300,
    },
}


def get_ncu_calibrated_hw_params(gpu_key: str) -> Dict[str, Any]:
    """Return a copy of the exact ncu_informed hardware parameters for a GPU key or name."""
    norm = str(gpu_key).strip().lower().replace("-", "_").replace(" ", "_")
    alias_map = {
        "l4": "l4",
        "nvidia_l4": "l4",
        "a100": "a100",
        "a100_40gb": "a100",
        "a100_sxm4_40gb": "a100",
        "nvidia_a100_sxm4_40gb": "a100",
        "g4": "g4",
        "blackwell": "g4",
        "rtx_pro_6000": "g4",
        "rtx_pro_6000_blackwell": "g4",
        "nvidia_rtx_pro_6000_blackwell": "g4",
        "nvidia_rtx_pro_6000_blackwell_server_edition": "g4",
    }
    canon = alias_map.get(norm)
    if canon is None:
        if "l4" in norm:
            canon = "l4"
        elif "a100" in norm:
            canon = "a100"
        elif "6000" in norm or "blackwell" in norm or "g4" in norm:
            canon = "g4"
        else:
            raise KeyError(
                f"Unknown GPU key {gpu_key!r}; expected one of {tuple(NCU_CALIBRATED_HW_PARAMS.keys())}"
            )
    return dict(NCU_CALIBRATED_HW_PARAMS[canon])


@dataclass
class DualPageConfig:
    """Configuration for DualPage Primal-Dual Fast-Weight Virtualization.

    Defaults match the verified upstream checkpoint
    `zhongweixie/inplace-ttt-qwen3-4b-64k-ttt`.
    """

    # Model architecture dimensions (Qwen3-4B default)
    d_model: int = 2560
    d_ff: int = 9728
    num_hidden_layers: int = 36
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    max_position_embeddings: int = 65536
    rope_theta: float = 1_000_000.0
    rope_scaling: Optional[Dict[str, Any]] = field(
        default_factory=lambda: {
            "factor": 2.0,
            "original_max_position_embeddings": 32768,
            "rope_type": "yarn",
        }
    )

    # Verified In-Place TTT hyperparameters
    ttt_mode: bool = True
    ttt_layers: Tuple[int, ...] = (0, 6, 12, 18, 24, 30)
    chunk_size: int = 1024
    ttt_lr: float = 3.0
    ttt_proj: bool = True
    ttt_target: str = "hidden_states"  # "hidden_states" | "input_embed"
    conv_kernel_size: int = 5

    # Track T1 = official unclipped default; Track T2 = paper Alg. 1 Frobenius clip
    track: str = "T1"  # "T1" | "T2"
    clip_norm: float = 1e-5

    # DualPage pool, kernel & scheduling configuration
    page_pool_size: int = 256
    anchor_pool_size: int = 16
    max_batch_size: int = 128
    max_pages_per_request: int = 64
    split_t: int = 16
    block_t: int = 8
    block_k: int = 512
    block_v: int = 256

    # Promotion controller: "auto" | "always_dual" | "always_primal" | "fixed_k" | "cost_aware"
    promotion_policy: str = "auto"
    fixed_merge_k: int = 2
    cost_aware_alpha: float = 1.0
    alpha_sr: float = 1.0
    vram_pressure_threshold: float = 0.80
    # External cross-system comparison element width: 4 for FP32 pLLM, 2 for BF16 RW-TTT
    primal_bytes_per_elem: int = 4
    dtype: str = "bfloat16"

    # Round 2 Upgrade A/B/C options (backwards-compatible defaults)
    fp32_proj_readout: bool = True
    physical_page_size: Optional[int] = None
    select_ttt_top_k_chunks: Optional[int] = None
    ttt_conv: bool = True
    ttt_predict_mode: str = "conv5"  # "conv5" | "next"
    ttt_inner_opt: str = "sgd"  # "sgd" | "specnorm"
    ttt_norm_preserve: bool = False
    rms_norm_eps: float = 1e-6

    # Round 3: Chunked exponential inter-chunk decay (Decay-TTT / LaCT; 1.0 = no decay)
    ttt_decay_gamma: float = 1.0

    # Round 5/6: Controller guard toggles, Ski-Rental / Oracle modes & ncu_informed HW params
    promo_latency_ms: float = 8.0
    t_promo_intercept_ms: float = 5.0500
    t_promo_slope_ms_per_chunk: float = 1.9100
    enable_crossover_guard: bool = True
    enable_vram_guard: bool = True
    enable_pool_fasttrack_guard: bool = True
    enable_amortization_guard: bool = True
    pool_fasttrack_threshold: float = 0.75
    pool_fasttrack_min_chunks: int = 3
    cost_aware_mode: str = "skirental"  # "skirental" | "oracle"
    use_calibrated_amortization: bool = False
    hw_bw_hbm_gbs: Optional[float] = None
    hw_bw_l2_gbs: Optional[float] = None
    hw_rho_l2: Optional[float] = None
    hw_t_launch_ms: Optional[float] = None
    hw_num_ttt_layers: Optional[int] = None

    def __post_init__(self) -> None:
        self.ttt_layers = tuple(int(x) for x in self.ttt_layers)
        if self.ttt_target not in ("hidden_states", "input_embed"):
            raise ValueError(
                f"ttt_target must be 'hidden_states' or 'input_embed', got {self.ttt_target!r}"
            )
        if self.track not in ("T1", "T2"):
            raise ValueError(f"track must be 'T1' or 'T2', got {self.track!r}")
        valid_policies = ("auto", "always_dual", "always_primal", "fixed_k", "cost_aware")
        if self.promotion_policy not in valid_policies:
            raise ValueError(
                f"promotion_policy must be one of {valid_policies}, "
                f"got {self.promotion_policy!r}"
            )
        if self.cost_aware_mode not in ("skirental", "oracle"):
            raise ValueError(
                f"cost_aware_mode must be 'skirental' or 'oracle', got {self.cost_aware_mode!r}"
            )
        if self.ttt_predict_mode not in ("conv5", "next"):
            raise ValueError(
                f"ttt_predict_mode must be 'conv5' or 'next', got {self.ttt_predict_mode!r}"
            )
        if self.ttt_inner_opt not in ("sgd", "specnorm"):
            raise ValueError(
                f"ttt_inner_opt must be 'sgd' or 'specnorm', got {self.ttt_inner_opt!r}"
            )
        if self.chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {self.chunk_size}")
        if self.physical_page_size is not None:
            p_size = int(self.physical_page_size)
            if p_size <= 0:
                raise ValueError(f"physical_page_size must be positive, got {p_size}")
            if self.chunk_size % p_size != 0:
                raise ValueError(
                    f"chunk_size ({self.chunk_size}) must be divisible by "
                    f"physical_page_size ({p_size})"
                )
            self.physical_page_size = p_size
        if self.ttt_conv and self.ttt_predict_mode == "conv5" and self.conv_kernel_size != 5:
            raise ValueError(
                f"In-Place TTT uses strictly 5-tap intra-chunk conv1d, got {self.conv_kernel_size}"
            )
        if self.split_t <= 0:
            raise ValueError(f"split_t must be positive, got {self.split_t}")
        if self.fixed_merge_k < 1:
            raise ValueError(f"fixed_merge_k must be >= 1, got {self.fixed_merge_k}")

        self.cost_aware_alpha = float(self.cost_aware_alpha)
        self.alpha_sr = float(self.alpha_sr)
        if self.cost_aware_alpha < 0.0:
            raise ValueError(f"cost_aware_alpha must be >= 0.0, got {self.cost_aware_alpha}")
        if self.alpha_sr < 0.0:
            raise ValueError(f"alpha_sr must be >= 0.0, got {self.alpha_sr}")
        # Keep alpha_sr and cost_aware_alpha synchronized for backwards compatibility
        if self.alpha_sr != 1.0 and self.cost_aware_alpha == 1.0:
            self.cost_aware_alpha = self.alpha_sr
        elif self.cost_aware_alpha != 1.0 and self.alpha_sr == 1.0:
            self.alpha_sr = self.cost_aware_alpha
        elif self.alpha_sr != self.cost_aware_alpha:
            self.cost_aware_alpha = self.alpha_sr

        if not (0.0 <= self.vram_pressure_threshold <= 1.0):
            raise ValueError(
                f"vram_pressure_threshold must be in [0, 1], got {self.vram_pressure_threshold}"
            )
        self.pool_fasttrack_threshold = float(self.pool_fasttrack_threshold)
        if not (0.0 <= self.pool_fasttrack_threshold <= 1.0):
            raise ValueError(
                f"pool_fasttrack_threshold must be in [0, 1], got {self.pool_fasttrack_threshold}"
            )
        self.pool_fasttrack_min_chunks = int(self.pool_fasttrack_min_chunks)
        if self.pool_fasttrack_min_chunks < 1:
            raise ValueError(
                f"pool_fasttrack_min_chunks must be >= 1, got {self.pool_fasttrack_min_chunks}"
            )
        if self.select_ttt_top_k_chunks is not None and int(self.select_ttt_top_k_chunks) <= 0:
            raise ValueError(
                f"select_ttt_top_k_chunks must be positive when set, got {self.select_ttt_top_k_chunks}"
            )
        self.ttt_decay_gamma = float(self.ttt_decay_gamma)
        if not (0.0 < self.ttt_decay_gamma <= 1.0):
            raise ValueError(
                f"ttt_decay_gamma must be in (0, 1], got {self.ttt_decay_gamma}"
            )
        self.promo_latency_ms = float(self.promo_latency_ms)
        if self.promo_latency_ms < 0.0:
            raise ValueError(f"promo_latency_ms must be >= 0.0, got {self.promo_latency_ms}")
        self.t_promo_intercept_ms = float(self.t_promo_intercept_ms)
        if self.t_promo_intercept_ms < 0.0:
            raise ValueError(
                f"t_promo_intercept_ms must be >= 0.0, got {self.t_promo_intercept_ms}"
            )
        self.t_promo_slope_ms_per_chunk = float(self.t_promo_slope_ms_per_chunk)
        if self.t_promo_slope_ms_per_chunk < 0.0:
            raise ValueError(
                f"t_promo_slope_ms_per_chunk must be >= 0.0, got {self.t_promo_slope_ms_per_chunk}"
            )
        self.enable_crossover_guard = bool(self.enable_crossover_guard)
        self.enable_vram_guard = bool(self.enable_vram_guard)
        self.enable_pool_fasttrack_guard = bool(self.enable_pool_fasttrack_guard)
        self.enable_amortization_guard = bool(self.enable_amortization_guard)
        self.use_calibrated_amortization = bool(self.use_calibrated_amortization)
        if self.hw_bw_hbm_gbs is not None:
            self.hw_bw_hbm_gbs = float(self.hw_bw_hbm_gbs)
            if self.hw_bw_hbm_gbs <= 0.0:
                raise ValueError(f"hw_bw_hbm_gbs must be > 0, got {self.hw_bw_hbm_gbs}")
        if self.hw_bw_l2_gbs is not None:
            self.hw_bw_l2_gbs = float(self.hw_bw_l2_gbs)
            if self.hw_bw_l2_gbs <= 0.0:
                raise ValueError(f"hw_bw_l2_gbs must be > 0, got {self.hw_bw_l2_gbs}")
        if self.hw_rho_l2 is not None:
            self.hw_rho_l2 = float(self.hw_rho_l2)
            if not (0.0 <= self.hw_rho_l2 <= 1.0):
                raise ValueError(f"hw_rho_l2 must be in [0, 1], got {self.hw_rho_l2}")
        if self.hw_t_launch_ms is not None:
            self.hw_t_launch_ms = float(self.hw_t_launch_ms)
            if self.hw_t_launch_ms < 0.0:
                raise ValueError(f"hw_t_launch_ms must be >= 0, got {self.hw_t_launch_ms}")
        if self.hw_num_ttt_layers is not None:
            self.hw_num_ttt_layers = int(self.hw_num_ttt_layers)
            if self.hw_num_ttt_layers <= 0:
                raise ValueError(f"hw_num_ttt_layers must be > 0, got {self.hw_num_ttt_layers}")
        if self.use_calibrated_amortization and self.hw_bw_hbm_gbs is None:
            raise ValueError(
                "use_calibrated_amortization=True requires hw_bw_hbm_gbs to be set "
                "(got None; fail-fast to prevent silent calibration bypass)."
            )

    @property
    def effective_physical_page_size(self) -> int:
        return self.chunk_size if self.physical_page_size is None else int(self.physical_page_size)

    @property
    def subpages_per_chunk(self) -> int:
        return self.chunk_size // self.effective_physical_page_size

    @property
    def num_ttt_layers(self) -> int:
        return len(self.ttt_layers)

    @property
    def torch_dtype(self) -> torch.dtype:
        mapping = {
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float16": torch.float16,
            "fp16": torch.float16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        if self.dtype not in mapping:
            raise ValueError(f"Unsupported dtype string: {self.dtype!r}")
        return mapping[self.dtype]

    @property
    def internal_primal_bytes_per_elem(self) -> int:
        """Internal materialized Primal Anchor element width (2B BF16 for T1, 4B FP32 for T2)."""
        return 2 if self.track == "T1" else 4

    def primal_matrix_bytes(self, bytes_per_elem: Optional[int] = None) -> int:
        """Bytes of a single-layer dense Primal matrix W_down / delta."""
        b_w = self.primal_bytes_per_elem if bytes_per_elem is None else bytes_per_elem
        return int(b_w) * self.d_ff * self.d_model

    def internal_primal_matrix_bytes(self) -> int:
        """Per-layer bytes of an internal promoted Primal Anchor (T1: BF16 W_a, T2: FP32 delta)."""
        return self.primal_matrix_bytes(bytes_per_elem=self.internal_primal_bytes_per_elem)

    def dual_token_read_bytes(self) -> int:
        """Per-layer HBM bytes read per Dual token (BF16 Z + BF16 Y)."""
        return 2 * (self.d_ff + self.d_model)

    def dual_token_mem_bytes(self, shared_conv: bool = True) -> float:
        """Per-layer VRAM bytes stored per Dual token.

        Only amortizes Y across TTT layers when `ttt_target == "input_embed"` AND
        `shared_conv=True` (matching `DualPageStateManager`'s `shared_y_bank` condition).
        """
        if self.ttt_target == "input_embed" and bool(shared_conv):
            n_layers = max(1, self.num_ttt_layers)
            return 2.0 * (self.d_ff + self.d_model / float(n_layers))
        return float(2 * (self.d_ff + self.d_model))

    def t_star_bw(
        self,
        bytes_per_elem: Optional[int] = None,
        for_memory: bool = False,
        shared_conv: bool = True,
    ) -> float:
        """Closed-form single-layer Primal-Dual crossover length T*_bw (in tokens).

        T*_bw = (b_W / 2) * (d_ff * d_model) / (d_ff + d_model)
        When `for_memory=True` under `ttt_target="input_embed"` with `shared_conv=True`,
        accounts for cross-layer sharing of Y = Conv1D(input_embeds).
        """
        m_w = float(self.primal_matrix_bytes(bytes_per_elem))
        m_tok = (
            self.dual_token_mem_bytes(shared_conv=shared_conv)
            if for_memory
            else float(self.dual_token_read_bytes())
        )
        return m_w / m_tok

    def internal_t_star_bw(
        self,
        for_memory: bool = True,
        shared_conv: bool = True,
    ) -> float:
        """Track-consistent internal Primal-Dual crossover T*_bw (T1: 2026.67, T2: 4053.33)."""
        return self.t_star_bw(
            bytes_per_elem=self.internal_primal_bytes_per_elem,
            for_memory=for_memory,
            shared_conv=shared_conv,
        )

    def gamma_w(self, bytes_per_elem: Optional[int] = None) -> float:
        """Relative bandwidth cost of shared target projection W_target: 2*d^2 / M_W."""
        if not self.ttt_proj:
            return 0.0
        m_w = float(self.primal_matrix_bytes(bytes_per_elem))
        return float(2 * self.d_model * self.d_model) / m_w

    def t_star_eff(
        self,
        batch_sharing_anchor: int,
        bytes_per_elem: Optional[int] = None,
    ) -> float:
        """Theorem 1 exact effective crossover T*_eff(B_a) for B_a requests sharing an anchor.

        T*_eff(B_a) = max(0, (1 - (1 + gamma_w) / B_a) * T*_bw)
        """
        b_a = max(1, int(batch_sharing_anchor))
        factor = 1.0 - (1.0 + self.gamma_w(bytes_per_elem)) / float(b_a)
        return max(0.0, factor * self.t_star_bw(bytes_per_elem))

    def t_star_eff_cg(
        self,
        batch_sharing_anchor: int,
        bytes_per_elem: Optional[int] = None,
    ) -> float:
        """Unified-CG effective crossover T*_eff,CG(B_a) = (1 - 1/B_a) * T*_bw (gamma_{W,CG} = 0)."""
        b_a = max(1, int(batch_sharing_anchor))
        factor = 1.0 - 1.0 / float(b_a)
        return max(0.0, factor * self.t_star_bw(bytes_per_elem))

    def internal_t_star_eff_cg(self, batch_sharing_anchor: int) -> float:
        """Track-consistent Unified-CG crossover T*_eff,CG(B_a) for internal promotion width."""
        return self.t_star_eff_cg(
            batch_sharing_anchor=batch_sharing_anchor,
            bytes_per_elem=self.internal_primal_bytes_per_elem,
        )

    def estimate_promo_latency_ms(self, committed_chunks: int) -> float:
        """Linear promotion cost model t_promo(k) = a + b * k (ms) for k committed chunks."""
        k = max(0, int(committed_chunks))
        if k == 0:
            return 0.0
        return float(self.t_promo_intercept_ms) + float(self.t_promo_slope_ms_per_chunk) * float(k)

    def should_materialize_at_prefill(
        self,
        private_tokens: int,
        bytes_per_elem: Optional[int] = None,
    ) -> bool:
        """Rule 1: Prefill entry routing (Primal Anchor vs Dual pages)."""
        if self.promotion_policy == "always_primal":
            return True
        if self.promotion_policy == "always_dual":
            return False
        if self.promotion_policy == "fixed_k":
            return self.should_promote_fixed_k(int(private_tokens) // self.chunk_size)
        if self.promotion_policy == "cost_aware" and (
            self.hw_bw_hbm_gbs is not None or self.cost_aware_mode in ("skirental", "oracle")
        ):
            # Defer private suffix routing to the runtime cost-aware controller
            # (shared prefix anchors still materialize via force_materialize_anchor=True).
            return False
        return float(private_tokens) >= self.t_star_bw(bytes_per_elem)

    def should_promote_fixed_k(self, committed_chunks: int) -> bool:
        """DeltaLog-style fixed-K merge policy: promote every `fixed_merge_k` chunks."""
        return int(committed_chunks) >= max(1, int(self.fixed_merge_k))

    def estimate_dual_and_primal_step_ms(
        self,
        committed_tokens: int,
        active_batch: int,
        g_dual: int = 1,
        g_primal: Optional[int] = None,
        *,
        bytes_per_elem: Optional[int] = None,
        shared_anchor_groups: Optional[int] = None,
        use_cuda_graph: bool = True,
        internal_track: bool = True,
        use_calibrated_amortization: bool = False,
    ) -> Tuple[float, float]:
        """Predict all-TTT-layer per-step Dual vs Primal decode latency (ms) via 4-param HW model.

        Unified-CG (`use_cuda_graph=True`, default) vs Eager (`use_cuda_graph=False`):
          - When `internal_track=True` and `bytes_per_elem is None`, uses the true internal
            promoted anchor width (`2` B BF16 for Track T1 with no separate `W_0`; `4` B FP32
            delta + shared BF16 `W_0` for Track T2).
          - Under Unified-CG (`use_cuda_graph=True`), `proj_w` executes unconditionally on both
            Dual and Primal paths (`gamma_{W,CG} = 0`) and host launch delta is zero
            (`Delta t_launch = 0`), yielding exact `T*_eff,CG(B_a) = (1 - 1/B_a) * T*_bw`.
          - Under Eager (`use_cuda_graph=False`), Primal skips `proj_w` and preserves the
            Eager `0.5 * t_launch` launch-overhead offset.

        Raises:
            ValueError: if calibrated amortization is enabled (`use_calibrated_amortization=True`
                or `self.use_calibrated_amortization=True`) while `hw_bw_hbm_gbs is None`.
        """
        require_cal = bool(use_calibrated_amortization or self.use_calibrated_amortization)
        if self.hw_bw_hbm_gbs is None:
            if require_cal:
                raise ValueError(
                    "Calibrated amortization is enabled but hw_bw_hbm_gbs is None "
                    "(fail-fast to prevent silent zero-saving bypass)."
                )
            return 0.0, 0.0
        if int(committed_tokens) <= 0:
            return 0.0, 0.0

        bw_hbm = float(self.hw_bw_hbm_gbs)
        if self.hw_bw_l2_gbs is None or self.hw_rho_l2 is None:
            if require_cal:
                bw_l2 = bw_hbm if self.hw_bw_l2_gbs is None else float(self.hw_bw_l2_gbs)
                rho = 0.0 if self.hw_rho_l2 is None else max(0.0, min(1.0, float(self.hw_rho_l2)))
            else:
                return 0.0, 0.0
        else:
            bw_l2 = float(self.hw_bw_l2_gbs)
            rho = max(0.0, min(1.0, float(self.hw_rho_l2)))

        t_launch = 0.0 if self.hw_t_launch_ms is None else max(0.0, float(self.hw_t_launch_ms))
        n_layers = (
            int(self.hw_num_ttt_layers)
            if self.hw_num_ttt_layers is not None
            else max(1, int(self.num_ttt_layers))
        )

        b = max(1, int(active_batch))
        gd = min(b, max(1, int(g_dual)))
        gp = b if g_primal is None else min(b, max(1, int(g_primal)))
        ga = gd if shared_anchor_groups is None else min(b, max(0, int(shared_anchor_groups)))

        if bytes_per_elem is not None:
            eff_b_w = int(bytes_per_elem)
            include_shared_w0 = False
        elif internal_track:
            eff_b_w = self.internal_primal_bytes_per_elem
            include_shared_w0 = self.track == "T2"
        else:
            eff_b_w = int(self.primal_bytes_per_elem)
            include_shared_w0 = False

        m_w = float(self.primal_matrix_bytes(eff_b_w))
        m_w0 = float(self.primal_matrix_bytes(2)) if include_shared_w0 else 0.0
        m_proj = float(2 * self.d_model * self.d_model) if self.ttt_proj else 0.0
        m_proj_primal = m_proj if use_cuda_graph else 0.0
        m_tok = float(self.dual_token_read_bytes())
        io_overhead = float(b) * (2.0 * float(self.d_ff) + 4.0 * float(self.d_model))

        # Dual: shared anchor(s) + shared W_target + Dual pages (gd unique, b-gd reused)
        unique_pages = float(gd) * float(committed_tokens) * m_tok
        reused_pages = float(max(0, b - gd)) * float(committed_tokens) * m_tok
        dram_dual = (
            m_w0
            + float(ga) * m_w
            + m_proj
            + unique_pages
            + (1.0 - rho) * reused_pages
            + io_overhead
        )
        l2_dual = rho * reused_pages

        # Primal: diverged per-branch W_a (T1: no separate W_0) or W_0 + delta_fp32 (T2)
        unique_primal = float(gp) * m_w
        reused_primal = float(max(0, b - gp)) * m_w
        dram_primal = (
            m_w0
            + unique_primal
            + (1.0 - rho) * reused_primal
            + m_proj_primal
            + io_overhead
        )
        l2_primal = rho * reused_primal

        launch_dual = 0.0 if use_cuda_graph else t_launch
        launch_primal = 0.0 if use_cuda_graph else (0.5 * t_launch)

        t_dual_1l = (
            launch_dual
            + (dram_dual / 1e9) / bw_hbm * 1000.0
            + (l2_dual / 1e9) / bw_l2 * 1000.0
        )
        t_primal_1l = (
            launch_primal
            + (dram_primal / 1e9) / bw_hbm * 1000.0
            + (l2_primal / 1e9) / bw_l2 * 1000.0
        )

        return float(n_layers) * t_dual_1l, float(n_layers) * t_primal_1l

    def estimate_saved_ms_per_step(
        self,
        committed_tokens: int,
        active_batch: int,
        g_dual: int = 1,
        g_primal: Optional[int] = None,
        *,
        bytes_per_elem: Optional[int] = None,
        shared_anchor_groups: Optional[int] = None,
        per_request: bool = False,
        use_cuda_graph: bool = True,
        internal_track: bool = True,
        use_calibrated_amortization: bool = False,
    ) -> float:
        """Physically-grounded per-step decode saving (ms) of promoting from Dual to Primal.

        Scaled by `hw_num_ttt_layers` (or `self.num_ttt_layers`), clamped to `>= 0.0`.
        Set `per_request=True` when amortizing a single request's promotion cost inside a batch
        of `active_batch` requests sharing an anchor.
        """
        t_dual_ms, t_primal_ms = self.estimate_dual_and_primal_step_ms(
            committed_tokens=committed_tokens,
            active_batch=active_batch,
            g_dual=g_dual,
            g_primal=g_primal,
            bytes_per_elem=bytes_per_elem,
            shared_anchor_groups=shared_anchor_groups,
            use_cuda_graph=use_cuda_graph,
            internal_track=internal_track,
            use_calibrated_amortization=use_calibrated_amortization,
        )
        saved = max(0.0, t_dual_ms - t_primal_ms)
        if per_request:
            saved /= float(max(1, int(active_batch)))
        return float(saved)

    def evaluate_cost_aware_decision(
        self,
        committed_tokens: int,
        batch_sharing_anchor: int,
        remaining_expected_steps: int = 64,
        promo_latency_ms: float = 8.0,
        saved_ms_per_step: float = 0.0,
        vram_util_frac: float = 0.0,
        bytes_per_elem: Optional[int] = None,
    ) -> Tuple[bool, str]:
        """Evaluate legacy cost-aware Dual -> Primal promotion and return `(should_promote, reason)`.

        Fail-closed when `saved_ms_per_step <= 0.0` (returns `(False, "crossover_guard")`).
        Reasons: `"ok"`, `"min_chunk"`, `"crossover_guard"`, `"vram_guard"`, `"amortization_guard"`.
        """
        if int(committed_tokens) <= 0 or float(committed_tokens) < float(self.chunk_size):
            return False, "min_chunk"

        # Unified b_a == 1 definition (#3-L14): always use Theorem 1 t_star_eff(B_a)
        base_threshold = self.t_star_eff(batch_sharing_anchor, bytes_per_elem)
        effective_threshold = float(self.cost_aware_alpha) * base_threshold

        # Guard 1: Batch-aware Primal-Dual crossover threshold T*_eff(B_a)
        if self.enable_crossover_guard and float(committed_tokens) < effective_threshold:
            return False, "crossover_guard"

        # Fail-closed crossover guard: zero/negative per-step saving must never fail open
        if float(saved_ms_per_step) <= 0.0:
            return False, "crossover_guard"

        # Guard 2: Stay in Dual under high VRAM pressure unless Primal is strictly smaller in memory
        if (
            self.enable_vram_guard
            and float(vram_util_frac) >= self.vram_pressure_threshold
            and float(committed_tokens) < self.t_star_bw(bytes_per_elem, for_memory=True)
        ):
            return False, "vram_guard"

        # Guard 3: Amortization guard — expected remaining decode savings must exceed promotion latency
        if self.enable_amortization_guard and float(promo_latency_ms) > 0.0:
            if float(remaining_expected_steps) * float(saved_ms_per_step) <= float(promo_latency_ms):
                return False, "amortization_guard"

        return True, "ok"

    def evaluate_skirental_decision(
        self,
        committed_tokens: int,
        regret_ms: float,
        saved_ms_per_step: float,
        t_promo_ms: float,
        vram_util_frac: float = 0.0,
        pool_util_frac: float = 0.0,
        *,
        shared_conv: bool = True,
    ) -> Tuple[bool, str]:
        """Evaluate online zero-Oracle 2-competitive Ski-Rental + Dual-Pressure Guard B1/B2.

        Decision precedence:
          1. `committed_tokens < chunk_size` -> `(False, "min_chunk")`
          2. Guard B2 (pool fast-track): if `enable_pool_fasttrack_guard` and
             `pool_util_frac >= pool_fasttrack_threshold` and
             `committed_tokens >= pool_fasttrack_min_chunks * chunk_size`
             -> `(True, "guard_b_pool_fasttrack")`
          3. Guard A crossover (fail-closed): `saved_ms_per_step <= 0.0`
             -> `(False, "guard_a_crossover")`
          4. Guard A Ski-Rental: `regret_ms < alpha_sr * t_promo_ms`
             -> `(False, "guard_a_skirental")`
          5. Guard B1 (VRAM block): if `enable_vram_guard` and
             `vram_util_frac >= vram_pressure_threshold` and
             `committed_tokens < internal_t_star_bw(for_memory=True)`
             -> `(False, "guard_b_vram_block")`
          6. Otherwise -> `(True, "ok_skirental")`
        """
        if int(committed_tokens) <= 0 or int(committed_tokens) < int(self.chunk_size):
            return False, "min_chunk"

        # Guard B2: Dual page pool emergency evacuation (>= 3*C net-saves >= 147 MiB/req, never touches 2c)
        min_fasttrack_tokens = int(self.pool_fasttrack_min_chunks) * int(self.chunk_size)
        if (
            self.enable_pool_fasttrack_guard
            and float(pool_util_frac) >= float(self.pool_fasttrack_threshold)
            and int(committed_tokens) >= min_fasttrack_tokens
        ):
            return True, "guard_b_pool_fasttrack"

        # Guard A (crossover): naturally fail-closed when Dual is already faster or equal
        if float(saved_ms_per_step) <= 0.0:
            return False, "guard_a_crossover"

        # Guard A (online 2-competitive Ski-Rental break-even without Oracle L_rem)
        threshold_ms = float(self.alpha_sr) * max(0.0, float(t_promo_ms))
        if self.enable_amortization_guard and float(regret_ms) < threshold_ms:
            return False, "guard_a_skirental"

        # Guard B1: VRAM pressure block when promotion would net-increase HBM footprint
        if (
            self.enable_vram_guard
            and float(vram_util_frac) >= float(self.vram_pressure_threshold)
            and float(committed_tokens) < self.internal_t_star_bw(for_memory=True, shared_conv=shared_conv)
        ):
            return False, "guard_b_vram_block"

        return True, "ok_skirental"

    def evaluate_oracle_decision(
        self,
        committed_tokens: int,
        remaining_steps: int,
        saved_ms_per_step: float,
        t_promo_ms: float,
        vram_util_frac: float = 0.0,
        pool_util_frac: float = 0.0,
        *,
        shared_conv: bool = True,
    ) -> Tuple[bool, str]:
        """Theoretical Oracle upper-bound controller sharing identical Guard B1/B2 logic.

        Identical to `evaluate_skirental_decision`, replacing `regret_ms >= alpha_sr * t_promo_ms`
        with `remaining_steps * saved_ms_per_step >= alpha_sr * t_promo_ms`.

        Reasons: `"min_chunk"`, `"guard_b_pool_fasttrack"`, `"guard_a_crossover"`,
        `"guard_a_oracle"`, `"guard_b_vram_block"`, `"ok_oracle"`.
        """
        if int(committed_tokens) <= 0 or int(committed_tokens) < int(self.chunk_size):
            return False, "min_chunk"

        min_fasttrack_tokens = int(self.pool_fasttrack_min_chunks) * int(self.chunk_size)
        if (
            self.enable_pool_fasttrack_guard
            and float(pool_util_frac) >= float(self.pool_fasttrack_threshold)
            and int(committed_tokens) >= min_fasttrack_tokens
        ):
            return True, "guard_b_pool_fasttrack"

        if float(saved_ms_per_step) <= 0.0:
            return False, "guard_a_crossover"

        expected_saving_ms = max(0, int(remaining_steps)) * float(saved_ms_per_step)
        threshold_ms = float(self.alpha_sr) * max(0.0, float(t_promo_ms))
        if self.enable_amortization_guard and expected_saving_ms < threshold_ms:
            return False, "guard_a_oracle"

        if (
            self.enable_vram_guard
            and float(vram_util_frac) >= float(self.vram_pressure_threshold)
            and float(committed_tokens) < self.internal_t_star_bw(for_memory=True, shared_conv=shared_conv)
        ):
            return False, "guard_b_vram_block"

        return True, "ok_oracle"

    def should_promote_skirental(
        self,
        committed_tokens: int,
        regret_ms: float,
        saved_ms_per_step: float,
        t_promo_ms: float,
        vram_util_frac: float = 0.0,
        pool_util_frac: float = 0.0,
        *,
        shared_conv: bool = True,
        reason_out: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Boolean wrapper for `evaluate_skirental_decision` with optional `reason_out`."""
        decision, reason = self.evaluate_skirental_decision(
            committed_tokens=committed_tokens,
            regret_ms=regret_ms,
            saved_ms_per_step=saved_ms_per_step,
            t_promo_ms=t_promo_ms,
            vram_util_frac=vram_util_frac,
            pool_util_frac=pool_util_frac,
            shared_conv=shared_conv,
        )
        if reason_out is not None:
            reason_out["reason"] = reason
        return decision

    def should_promote_oracle(
        self,
        committed_tokens: int,
        remaining_steps: int,
        saved_ms_per_step: float,
        t_promo_ms: float,
        vram_util_frac: float = 0.0,
        pool_util_frac: float = 0.0,
        *,
        shared_conv: bool = True,
        reason_out: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Boolean wrapper for `evaluate_oracle_decision` with optional `reason_out`."""
        decision, reason = self.evaluate_oracle_decision(
            committed_tokens=committed_tokens,
            remaining_steps=remaining_steps,
            saved_ms_per_step=saved_ms_per_step,
            t_promo_ms=t_promo_ms,
            vram_util_frac=vram_util_frac,
            pool_util_frac=pool_util_frac,
            shared_conv=shared_conv,
        )
        if reason_out is not None:
            reason_out["reason"] = reason
        return decision

    def should_promote_cost_aware(
        self,
        committed_tokens: int,
        batch_sharing_anchor: int,
        remaining_expected_steps: int = 64,
        promo_latency_ms: float = 8.0,
        saved_ms_per_step: float = 0.0,
        vram_util_frac: float = 0.0,
        bytes_per_elem: Optional[int] = None,
        reason_out: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Cost-aware Dual -> Primal promotion with VRAM pressure & amortization guards."""
        decision, reason = self.evaluate_cost_aware_decision(
            committed_tokens=committed_tokens,
            batch_sharing_anchor=batch_sharing_anchor,
            remaining_expected_steps=remaining_expected_steps,
            promo_latency_ms=promo_latency_ms,
            saved_ms_per_step=saved_ms_per_step,
            vram_util_frac=vram_util_frac,
            bytes_per_elem=bytes_per_elem,
        )
        if reason_out is not None:
            reason_out["reason"] = reason
        return decision

    def should_promote_to_primal(
        self,
        committed_tokens: int,
        batch_sharing_anchor: int = 1,
        bytes_per_elem: Optional[int] = None,
        *,
        remaining_expected_steps: int = 64,
        promo_latency_ms: float = 8.0,
        saved_ms_per_step: float = 0.0,
        vram_util_frac: float = 0.0,
        pool_util_frac: float = 0.0,
        regret_ms: Optional[float] = None,
        use_skirental: Optional[bool] = None,
        reason_out: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Rule 2: Auto Dual -> Primal promotion trigger during decode."""
        if self.promotion_policy == "always_primal":
            ok = committed_tokens > 0
            if reason_out is not None:
                reason_out["reason"] = "ok" if ok else "min_chunk"
            return ok
        if self.promotion_policy == "always_dual":
            if reason_out is not None:
                reason_out["reason"] = "policy_always_dual"
            return False
        if committed_tokens <= 0:
            if reason_out is not None:
                reason_out["reason"] = "min_chunk"
            return False
        if self.promotion_policy == "fixed_k":
            ok = self.should_promote_fixed_k(int(committed_tokens) // self.chunk_size)
            if reason_out is not None:
                reason_out["reason"] = "ok" if ok else "fixed_k"
            return ok
        if self.promotion_policy == "cost_aware":
            dispatch_v2 = (regret_ms is not None) or (use_skirental is True)
            if dispatch_v2:
                if self.cost_aware_mode == "oracle":
                    return self.should_promote_oracle(
                        committed_tokens=committed_tokens,
                        remaining_steps=remaining_expected_steps,
                        saved_ms_per_step=saved_ms_per_step,
                        t_promo_ms=promo_latency_ms,
                        vram_util_frac=vram_util_frac,
                        pool_util_frac=pool_util_frac,
                        reason_out=reason_out,
                    )
                return self.should_promote_skirental(
                    committed_tokens=committed_tokens,
                    regret_ms=0.0 if regret_ms is None else float(regret_ms),
                    saved_ms_per_step=saved_ms_per_step,
                    t_promo_ms=promo_latency_ms,
                    vram_util_frac=vram_util_frac,
                    pool_util_frac=pool_util_frac,
                    reason_out=reason_out,
                )
            return self.should_promote_cost_aware(
                committed_tokens=committed_tokens,
                batch_sharing_anchor=batch_sharing_anchor,
                remaining_expected_steps=remaining_expected_steps,
                promo_latency_ms=promo_latency_ms,
                saved_ms_per_step=saved_ms_per_step,
                vram_util_frac=vram_util_frac,
                bytes_per_elem=bytes_per_elem,
                reason_out=reason_out,
            )
        # Policy "auto": unified b_a == 1 definition (#3-L14) using Theorem 1 t_star_eff(B_a)
        threshold = self.t_star_eff(batch_sharing_anchor, bytes_per_elem)
        ok = float(committed_tokens) >= max(float(self.chunk_size), threshold)
        if reason_out is not None:
            reason_out["reason"] = "ok" if ok else "crossover_guard"
        return ok

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["ttt_layers"] = list(self.ttt_layers)
        d["effective_physical_page_size"] = self.effective_physical_page_size
        d["subpages_per_chunk"] = self.subpages_per_chunk
        d["internal_primal_bytes_per_elem"] = self.internal_primal_bytes_per_elem
        d["internal_primal_matrix_bytes"] = self.internal_primal_matrix_bytes()
        d["internal_t_star_bw_mem"] = round(self.internal_t_star_bw(for_memory=True), 4)
        d["t_promo_linear_ab"] = [self.t_promo_intercept_ms, self.t_promo_slope_ms_per_chunk]
        d["t_star_bw_bf16"] = round(self.t_star_bw(bytes_per_elem=2), 2)
        d["t_star_bw_fp32"] = round(self.t_star_bw(bytes_per_elem=4), 2)
        d["gamma_w_bf16"] = round(self.gamma_w(bytes_per_elem=2), 4)
        d["gamma_w_fp32"] = round(self.gamma_w(bytes_per_elem=4), 4)
        return d

    @classmethod
    def qwen3_4b_6layer(cls, chunk_size: int = 1024, **kwargs: Any) -> "DualPageConfig":
        return cls(
            d_model=2560,
            d_ff=9728,
            num_hidden_layers=36,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=128,
            ttt_layers=(0, 6, 12, 18, 24, 30),
            chunk_size=chunk_size,
            **kwargs,
        )

    @classmethod
    def qwen3_4b_36layer(cls, chunk_size: int = 1024, **kwargs: Any) -> "DualPageConfig":
        return cls(
            d_model=2560,
            d_ff=9728,
            num_hidden_layers=36,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=128,
            ttt_layers=tuple(range(36)),
            chunk_size=chunk_size,
            **kwargs,
        )

    @classmethod
    def qwen3_14b_6layer(cls, chunk_size: int = 1024, **kwargs: Any) -> "DualPageConfig":
        kwargs.setdefault("block_t", 8)
        kwargs.setdefault("block_k", 256)
        kwargs.setdefault("block_v", 128)
        return cls(
            d_model=5120,
            d_ff=17408,
            num_hidden_layers=40,
            num_attention_heads=40,
            num_key_value_heads=8,
            head_dim=128,
            ttt_layers=(0, 6, 12, 18, 24, 30),
            chunk_size=chunk_size,
            **kwargs,
        )

    @classmethod
    def llama3_8b_6layer(cls, chunk_size: int = 1024, **kwargs: Any) -> "DualPageConfig":
        """Preset matching `YoungXuan/Llama-3.1-8B-NHS` (TTT-NTP + specnorm + norm preserve)."""
        kwargs.setdefault("block_t", 8)
        kwargs.setdefault("block_k", 256)
        kwargs.setdefault("block_v", 128)
        return cls(
            d_model=4096,
            d_ff=14336,
            num_hidden_layers=32,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=128,
            max_position_embeddings=131072,
            rope_theta=500000.0,
            rope_scaling={
                "factor": 8.0,
                "high_freq_factor": 4.0,
                "low_freq_factor": 1.0,
                "original_max_position_embeddings": 8192,
                "rope_type": "llama3",
            },
            rms_norm_eps=1e-5,
            ttt_layers=(0, 6, 12, 18, 24, 30),
            chunk_size=chunk_size,
            ttt_lr=0.3,
            ttt_conv=False,
            ttt_predict_mode="next",
            ttt_inner_opt="specnorm",
            ttt_norm_preserve=True,
            **kwargs,
        )

    @classmethod
    def tiny_test(
        cls,
        d_model: int = 64,
        d_ff: int = 128,
        num_hidden_layers: int = 4,
        ttt_layers: Iterable[int] = (0, 2),
        chunk_size: int = 8,
        **kwargs: Any,
    ) -> "DualPageConfig":
        return cls(
            d_model=d_model,
            d_ff=d_ff,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=d_model // 4,
            max_position_embeddings=2048,
            rope_scaling=None,
            ttt_layers=tuple(ttt_layers),
            chunk_size=chunk_size,
            page_pool_size=kwargs.pop("page_pool_size", 64),
            anchor_pool_size=kwargs.pop("anchor_pool_size", 8),
            max_batch_size=kwargs.pop("max_batch_size", 16),
            max_pages_per_request=kwargs.pop("max_pages_per_request", 16),
            split_t=kwargs.pop("split_t", 2),
            block_t=kwargs.pop("block_t", 4),
            block_k=kwargs.pop("block_k", 32),
            block_v=kwargs.pop("block_v", 32),
            **kwargs,
        )

    @classmethod
    def from_hf_config(cls, hf_cfg: Any, **overrides: Any) -> "DualPageConfig":
        """Build DualPageConfig from a HuggingFace Qwen3Config, LlamaConfig, or dict."""
        get = (
            (lambda k, default=None: hf_cfg.get(k, default))
            if isinstance(hf_cfg, dict)
            else (lambda k, default=None: getattr(hf_cfg, k, default))
        )
        hidden_size = int(get("hidden_size", 2560))
        num_attn_heads = int(get("num_attention_heads", 32))
        raw_head_dim = get("head_dim", None)
        head_dim = int(raw_head_dim) if raw_head_dim is not None else (hidden_size // num_attn_heads)
        raw_layers = get("ttt_layers", (0, 6, 12, 18, 24, 30))
        raw_rope_scaling = get("rope_scaling", None)
        raw_rope_theta = get("rope_theta", None)
        if raw_rope_theta is None:
            rope_params = get("rope_parameters", None)
            if isinstance(rope_params, dict):
                raw_rope_theta = rope_params.get("rope_theta", 1_000_000.0)
                if raw_rope_scaling is None and "rope_type" in rope_params:
                    raw_rope_scaling = dict(rope_params)
            else:
                raw_rope_theta = 1_000_000.0

        kwargs: Dict[str, Any] = dict(
            d_model=hidden_size,
            d_ff=int(get("intermediate_size", 9728)),
            num_hidden_layers=int(get("num_hidden_layers", 36)),
            num_attention_heads=num_attn_heads,
            num_key_value_heads=int(get("num_key_value_heads", 8)),
            head_dim=head_dim,
            max_position_embeddings=int(get("max_position_embeddings", 65536)),
            rope_theta=float(raw_rope_theta),
            rope_scaling=raw_rope_scaling,
            rms_norm_eps=float(get("rms_norm_eps", 1e-6)),
            ttt_mode=bool(get("ttt_mode", True)),
            ttt_layers=tuple(int(i) for i in raw_layers),
            chunk_size=int(get("ttt_chunk", get("chunk_size", 1024))),
            ttt_lr=float(get("ttt_lr", 3.0)),
            ttt_proj=bool(get("ttt_proj", True)),
            ttt_target=str(get("ttt_target", "hidden_states")),
            ttt_conv=bool(get("ttt_conv", True)),
            ttt_predict_mode=str(get("ttt_predict_mode", "conv5")),
            ttt_inner_opt=str(get("ttt_inner_opt", "sgd")),
            ttt_norm_preserve=bool(get("ttt_norm_preserve", False)),
            ttt_decay_gamma=float(get("ttt_decay_gamma", 1.0)),
        )
        kwargs.update(overrides)
        return cls(**kwargs)
