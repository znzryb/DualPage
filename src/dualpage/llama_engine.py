"""End-to-end Llama-3.1 TTT-NTP serving engine supporting DualPage and all baselines.

Supports `YoungXuan/Llama-3.1-8B-NHS` (`LlamaForCausalLM`, `rope_type="llama3"`,
no `q_norm`/`k_norm`, `mlp.ttt_proj.weight`, `ttt_conv=False`,
`ttt_predict_mode="next"`, `ttt_inner_opt="specnorm"`, `ttt_norm_preserve=True`)
or synthetic Llama models for fast CPU/GPU verification.

Dispatches TTT layers through:
- `dualpage` (`TTTNTPDualPageManager`)
- `pllm_fp32` (`PLLMFP32Baseline`)
- `cow_pllm_fp32` (`CoWPLLMFP32Baseline`)
- `rw_ttt_bf16` (`RWTTTBaseline`)
- `cow_rw_ttt_bf16` (`CoWRWTTTBaseline`)
- `official_seq` (`TTTNTPSequentialReference`, fp32_oracle)
- `official_seq_bf16` (`TTTNTPSequentialReference`, bf16_official)
- `static_llama` (`StaticBaseBaseline`)
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .baselines import (
    CoWPLLMFP32Baseline,
    CoWRWTTTBaseline,
    PLLMFP32Baseline,
    RWTTTBaseline,
    StaticBaseBaseline,
)
from .config import DualPageConfig
from .qwen3_engine import SharedPrefixKVCache, StaticKVCache, _apply_rope_single_step, _sdpa_gqa
from .ttt_ntp import (
    TTTNTPDualPageManager,
    TTTNTPSequentialReference,
    compute_closed_form_ridge_ref,
    dual_specnorm_sigma,
    dual_update_row_norm_sq,
)


class _OfficialRidgeRefBackend:
    """Dense reference backend wrapping `compute_closed_form_ridge_ref` for exact parity benchmarks."""

    def __init__(
        self,
        config: DualPageConfig,
        w_down_0_layers: Sequence[torch.Tensor],
        proj_w_layers: Sequence[Optional[torch.Tensor]],
        *,
        device: torch.device,
        dtype: torch.dtype,
        ridge_eta: float = 0.5,
        ridge_lam: float = 1.0,
        ridge_shift: int = 1,
        ridge_last_k: Optional[int] = 2048,
        ridge_per_layer_eta: bool = True,
        ridge_eta_target: float = 0.1,
        ridge_norm_preserve: bool = True,
    ) -> None:
        self.config = config
        self.device = device
        self.dtype = dtype
        self.w_down_0 = [w.detach().to(device=device, dtype=dtype) for w in w_down_0_layers]
        self.proj_w = [
            (p.detach().to(device=device, dtype=dtype) if p is not None and config.ttt_proj else None)
            for p in proj_w_layers
        ]
        self.ridge_eta = float(ridge_eta)
        self.ridge_lam = float(ridge_lam)
        self.ridge_shift = int(ridge_shift)
        self.ridge_last_k = None if ridge_last_k is None else int(ridge_last_k)
        self.ridge_per_layer_eta = bool(ridge_per_layer_eta)
        self.ridge_eta_target = float(ridge_eta_target)
        self.ridge_norm_preserve = bool(ridge_norm_preserve)

        self._free_slots: List[int] = list(range(config.max_batch_size - 1, -1, -1))
        self._req_slots: Dict[int, int] = {}
        self._req_weights: Dict[int, List[torch.Tensor]] = {}
        self.ridge_last_delta_alloc_bytes: int = 0
        self.ridge_layer_stats: List[Dict[str, Any]] = []

    def get_slot_id(self, req_id: int) -> int:
        return self._req_slots[req_id]

    def register_request(self, req_id: int) -> int:
        if req_id in self._req_slots:
            raise ValueError(f"Request {req_id} already registered")
        slot = self._free_slots.pop()
        self._req_slots[req_id] = slot
        # Lazy weight list: unfitted requests fall back to w_down_0 without burning 7+ GiB GPU VRAM up front.
        self._req_weights[req_id] = []
        return slot

    def fork_request(self, src_id: int, dst_id: int) -> int:
        if dst_id in self._req_slots:
            raise ValueError(f"Destination request {dst_id} already exists")
        slot = self._free_slots.pop()
        self._req_slots[dst_id] = slot
        self._req_weights[dst_id] = [w.clone() for w in self._req_weights[src_id]]
        return slot

    def free_request(self, req_id: int) -> None:
        slot = self._req_slots.pop(req_id, None)
        self._req_weights.pop(req_id, None)
        if slot is not None:
            self._free_slots.append(slot)

    def _should_offload_fp32_to_cpu(self) -> bool:
        if self.device.type != "cuda" or not torch.cuda.is_available():
            return False
        total_fp32_bytes = sum(int(w.numel()) * 4 for w in self.w_down_0)
        try:
            free_bytes, _ = torch.cuda.mem_get_info(self.device)
        except Exception:
            return False
        # Offload fitted FP32 weights to CPU when holding all layers on GPU would exceed 45% of free VRAM.
        return total_fp32_bytes > int(0.45 * free_bytes)

    def fit_prefill(
        self,
        req_id: int,
        z_by_layer: Sequence[torch.Tensor],
        t_by_layer: Sequence[torch.Tensor],
    ) -> None:
        # Release any prior fitted weights BEFORE solving new layers so we never hold 2x 32L FP32 copies.
        self._req_weights[req_id] = []
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        offload_cpu = self._should_offload_fp32_to_cpu()
        target_dev = torch.device("cpu") if offload_cpu else self.device
        total_alloc = 0
        stats: List[Dict[str, Any]] = []
        new_ws: List[torch.Tensor] = []
        for l in range(len(self.w_down_0)):
            z_l = z_by_layer[l].to(device=self.device)
            t_l = t_by_layer[l].to(device=self.device)
            w_new, st = compute_closed_form_ridge_ref(
                w0=self.w_down_0[l],
                z_seq=z_l,
                t_seq=t_l,
                proj_w=self.proj_w[l],
                eta=self.ridge_eta,
                lam=self.ridge_lam,
                shift=self.ridge_shift,
                last_k=self.ridge_last_k,
                per_layer_eta=self.ridge_per_layer_eta,
                eta_target=self.ridge_eta_target,
                norm_preserve=self.ridge_norm_preserve,
                cast_to_input_dtype=False,
            )
            new_ws.append(w_new.to(device=target_dev, dtype=torch.float32))
            del w_new, z_l, t_l
            total_alloc += int(st["delta_alloc_bytes"])
            stats.append({
                "layer_idx": int(self.config.ttt_layers[l]),
                "t_idx": l,
                **st,
            })
        self._req_weights[req_id] = new_ws
        self.ridge_last_delta_alloc_bytes = total_alloc
        self.ridge_layer_stats = stats

    def eval_sequence(self, req_id: int, layer_idx: int, z_seq: torch.Tensor) -> torch.Tensor:
        ws = self._req_weights.get(req_id)
        if not ws:
            w = self.w_down_0[layer_idx].float()
        else:
            w_stored = ws[layer_idx]
            w = w_stored.to(device=z_seq.device, dtype=torch.float32) if w_stored.device != z_seq.device else w_stored
        return torch.matmul(z_seq.float(), w.T).to(z_seq.dtype)

    def decode_layer(self, layer_idx: int, z_batch: torch.Tensor, req_ids: Sequence[int]) -> torch.Tensor:
        outs = [
            self.eval_sequence(rid, layer_idx, z_batch[b : b + 1])
            for b, rid in enumerate(req_ids)
        ]
        return torch.cat(outs, dim=0)

    def finish_decode_step(self, slot_ids: torch.Tensor, *, in_cuda_graph: bool = False) -> torch.Tensor:
        return torch.zeros((slot_ids.shape[0],), device=self.device, dtype=torch.bool)

    def memory_bytes(self) -> int:
        total = 0
        for ws in self._req_weights.values():
            for w in ws:
                total += w.numel() * w.element_size()
        return total

    def get_telemetry(self) -> Dict[str, Any]:
        return {
            "backend": "official_ridge_ref",
            "ttt_update_mode": "closed_form_ridge",
            "norm_preserve": self.ridge_norm_preserve,
            "ridge_last_delta_alloc_bytes": int(self.ridge_last_delta_alloc_bytes),
            "ridge_layer_stats": [dict(s) for s in self.ridge_layer_stats],
            "actual_execution_path": "dense_official_ridge_ref",
            "active_requests": len(self._req_slots),
        }


def load_llama_ttt_weights_from_checkpoint(
    model_name_or_path: str,
    ttt_layers: Sequence[int],
    *,
    load_conv: bool = False,
    device: torch.device,
    dtype: torch.dtype,
    revision: Optional[str] = None,
    token: Optional[str] = None,
) -> Tuple[List[Optional[torch.Tensor]], List[Optional[torch.Tensor]]]:
    """Extract `mlp.ttt_proj.weight` (and optional `mlp.ttt_conv.weight`) from Llama safetensors."""
    from safetensors import safe_open

    local_dir = Path(model_name_or_path)
    if not local_dir.is_dir():
        from huggingface_hub import snapshot_download

        local_dir = Path(
            snapshot_download(
                repo_id=model_name_or_path,
                allow_patterns=["*.safetensors", "model.safetensors.index.json", "config.json"],
                revision=revision,
                token=token,
            )
        )

    index_path = local_dir / "model.safetensors.index.json"
    weight_map: Dict[str, str] = {}
    if index_path.exists():
        with open(index_path, "r", encoding="utf-8") as f:
            weight_map = json.load(f).get("weight_map", {})
    else:
        single_path = local_dir / "model.safetensors"
        if not single_path.exists():
            raise FileNotFoundError(
                f"No model.safetensors or model.safetensors.index.json found in {local_dir}"
            )
        with safe_open(str(single_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                weight_map[k] = "model.safetensors"

    needed_files: Dict[str, List[str]] = {}
    conv_keys = [f"model.layers.{l}.mlp.ttt_conv.weight" for l in ttt_layers]
    proj_keys = [f"model.layers.{l}.mlp.ttt_proj.weight" for l in ttt_layers]
    all_keys = (conv_keys if load_conv else []) + proj_keys

    for key in all_keys:
        shard = weight_map.get(key)
        if shard is not None:
            needed_files.setdefault(shard, []).append(key)

    loaded: Dict[str, torch.Tensor] = {}
    for shard, keys in needed_files.items():
        with safe_open(str(local_dir / shard), framework="pt", device="cpu") as f:
            for k in keys:
                loaded[k] = f.get_tensor(k).to(device=device, dtype=dtype).contiguous()

    conv_list: List[Optional[torch.Tensor]] = [
        loaded.get(ck, None) if load_conv else None for ck in conv_keys
    ]
    proj_list: List[Optional[torch.Tensor]] = [loaded.get(pk, None) for pk in proj_keys]
    return conv_list, proj_list


class LlamaTTTNTPDualPageEngine:
    """Unified Llama-3.1 TTT-NTP serving engine across DualPage and all baselines."""

    VALID_BACKENDS = (
        "dualpage",
        "dualpage_ridge",
        "official_ridge_ref",
        "pllm_fp32",
        "cow_pllm_fp32",
        "rw_ttt_bf16",
        "cow_rw_ttt_bf16",
        "official_seq",
        "official_seq_bf16",
        "static_llama",
    )

    def __init__(
        self,
        model: nn.Module,
        config: DualPageConfig,
        proj_w_layers: Optional[Sequence[Optional[torch.Tensor]]],
        *,
        conv_w_layers: Optional[Sequence[Optional[torch.Tensor]]] = None,
        backend: str = "dualpage",
        max_kv_len: int = 2048,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        ttt_update_mode: str = "chunk_sgd",
        ridge_eta: float = 0.5,
        ridge_lam: float = 1.0,
        ridge_shift: int = 1,
        ridge_last_k: Optional[int] = 2048,
        ridge_per_layer_eta: bool = True,
        ridge_eta_target: float = 0.1,
        ridge_norm_preserve: bool = True,
    ) -> None:
        if backend not in self.VALID_BACKENDS:
            raise ValueError(f"Unknown backend {backend!r}; expected one of {self.VALID_BACKENDS}")
        if ttt_update_mode not in ("chunk_sgd", "closed_form_ridge"):
            raise ValueError(
                f"ttt_update_mode must be 'chunk_sgd' or 'closed_form_ridge', got {ttt_update_mode!r}"
            )

        self.config = config
        self.backend_name = backend
        self.ttt_update_mode = (
            "closed_form_ridge"
            if backend in ("dualpage_ridge", "official_ridge_ref")
            else str(ttt_update_mode)
        )
        self.ridge_eta = float(ridge_eta)
        self.ridge_lam = float(ridge_lam)
        self.ridge_shift = int(ridge_shift)
        self.ridge_last_k = None if ridge_last_k is None else int(ridge_last_k)
        self.ridge_per_layer_eta = bool(ridge_per_layer_eta)
        self.ridge_eta_target = float(ridge_eta_target)
        self.ridge_norm_preserve = bool(ridge_norm_preserve)

        self.device = next(model.parameters()).device if device is None else device
        self.dtype = config.torch_dtype if dtype is None else dtype
        self.model = model.to(device=self.device, dtype=self.dtype).eval()
        self.max_kv_len = int(max_kv_len)

        self.ttt_layer_to_idx: Dict[int, int] = {
            layer_id: i for i, layer_id in enumerate(config.ttt_layers)
        }
        if proj_w_layers is None or not config.ttt_proj:
            self.proj_w_layers: List[Optional[torch.Tensor]] = [None] * config.num_ttt_layers
        else:
            self.proj_w_layers = [
                (p.detach().to(device=self.device, dtype=self.dtype).contiguous() if p is not None else None)
                for p in proj_w_layers
            ]
        self.conv_w_layers: List[Optional[torch.Tensor]] = (
            [
                (c.detach().to(device=self.device, dtype=self.dtype).contiguous() if c is not None else None)
                for c in conv_w_layers
            ]
            if conv_w_layers is not None
            else [None] * config.num_ttt_layers
        )

        w_down_0_layers = [
            self.model.model.layers[l].mlp.down_proj.weight.detach()
            for l in config.ttt_layers
        ]

        if backend in ("dualpage", "dualpage_ridge"):
            self.ttt_backend: Any = TTTNTPDualPageManager(
                config=config,
                w_down_0_layers=w_down_0_layers,
                proj_w_layers=self.proj_w_layers,
                device=self.device,
                dtype=self.dtype,
                ttt_update_mode=self.ttt_update_mode,
                ridge_eta=self.ridge_eta,
                ridge_lam=self.ridge_lam,
                ridge_shift=self.ridge_shift,
                ridge_last_k=self.ridge_last_k,
                ridge_per_layer_eta=self.ridge_per_layer_eta,
                ridge_eta_target=self.ridge_eta_target,
                ridge_norm_preserve=self.ridge_norm_preserve,
            )
        elif backend == "official_ridge_ref":
            self.ttt_backend = _OfficialRidgeRefBackend(
                config=config,
                w_down_0_layers=w_down_0_layers,
                proj_w_layers=self.proj_w_layers,
                device=self.device,
                dtype=self.dtype,
                ridge_eta=self.ridge_eta,
                ridge_lam=self.ridge_lam,
                ridge_shift=self.ridge_shift,
                ridge_last_k=self.ridge_last_k,
                ridge_per_layer_eta=self.ridge_per_layer_eta,
                ridge_eta_target=self.ridge_eta_target,
                ridge_norm_preserve=self.ridge_norm_preserve,
            )
        elif backend == "pllm_fp32":
            self.ttt_backend = PLLMFP32Baseline(
                config=config,
                w_down_0_layers=w_down_0_layers,
                conv_w_layers=self.conv_w_layers,  # type: ignore[arg-type]
                proj_w_layers=self.proj_w_layers,
                device=self.device,
                dtype=self.dtype,
            )
        elif backend == "cow_pllm_fp32":
            self.ttt_backend = CoWPLLMFP32Baseline(
                config=config,
                w_down_0_layers=w_down_0_layers,
                conv_w_layers=self.conv_w_layers,
                proj_w_layers=self.proj_w_layers,
                device=self.device,
                dtype=self.dtype,
            )
        elif backend == "rw_ttt_bf16":
            self.ttt_backend = RWTTTBaseline(
                config=config,
                w_down_0_layers=w_down_0_layers,
                conv_w_layers=self.conv_w_layers,  # type: ignore[arg-type]
                proj_w_layers=self.proj_w_layers,
                device=self.device,
                dtype=self.dtype,
            )
        elif backend == "cow_rw_ttt_bf16":
            self.ttt_backend = CoWRWTTTBaseline(
                config=config,
                w_down_0_layers=w_down_0_layers,
                conv_w_layers=self.conv_w_layers,
                proj_w_layers=self.proj_w_layers,
                device=self.device,
                dtype=self.dtype,
            )
        elif backend in ("official_seq", "official_seq_bf16"):
            ref_mode = "fp32_oracle" if backend == "official_seq" else "bf16_official"
            self.ttt_backend = [
                TTTNTPSequentialReference(
                    w_down_0=w_down_0_layers[i],
                    proj_w=self.proj_w_layers[i],
                    config=config,
                    mode=ref_mode,
                )
                for i in range(config.num_ttt_layers)
            ]
            self._seq_req_slots: Dict[int, int] = {}
            self._seq_free_slots: List[int] = list(range(config.max_batch_size - 1, -1, -1))
        elif backend == "static_llama":
            self.ttt_backend = StaticBaseBaseline(
                config=config,
                w_down_0_layers=w_down_0_layers,
                device=self.device,
                dtype=self.dtype,
            )

        self.kv_cache = StaticKVCache(
            num_layers=config.num_hidden_layers,
            max_batch=config.max_batch_size,
            num_kv_heads=config.num_key_value_heads,
            max_seq_len=self.max_kv_len,
            head_dim=config.head_dim,
            device=self.device,
            dtype=self.dtype,
        )
        self.shared_kv_cache: Optional[SharedPrefixKVCache] = None

        with torch.no_grad():
            dummy_x = torch.zeros((1, self.max_kv_len, config.d_model), device=self.device, dtype=self.dtype)
            pos_all = torch.arange(self.max_kv_len, device=self.device, dtype=torch.long).unsqueeze(0)
            cos_all, sin_all = self.model.model.rotary_emb(dummy_x, pos_all)
            self.cos_table = cos_all.squeeze(0).to(device=self.device, dtype=self.dtype).contiguous()
            self.sin_table = sin_all.squeeze(0).to(device=self.device, dtype=self.dtype).contiguous()

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str = "YoungXuan/Llama-3.1-8B-NHS",
        *,
        backend: str = "dualpage",
        max_kv_len: int = 2048,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.bfloat16,
        config_overrides: Optional[Dict[str, Any]] = None,
        revision: Optional[str] = None,
        token: Optional[str] = None,
        ttt_update_mode: str = "chunk_sgd",
        ridge_eta: float = 0.5,
        ridge_lam: float = 1.0,
        ridge_shift: int = 1,
        ridge_last_k: Optional[int] = 2048,
        ridge_per_layer_eta: bool = True,
        ridge_eta_target: float = 0.1,
        ridge_norm_preserve: bool = True,
    ) -> "LlamaTTTNTPDualPageEngine":
        from transformers import AutoConfig, LlamaForCausalLM

        dev = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        hf_cfg = AutoConfig.from_pretrained(
            model_name_or_path, revision=revision, token=token, trust_remote_code=False
        )
        overrides = dict(
            ttt_conv=False,
            ttt_predict_mode="next",
            ttt_inner_opt="specnorm",
            ttt_norm_preserve=True,
            ttt_lr=0.3,
        )
        overrides.update(config_overrides or {})
        dp_cfg = DualPageConfig.from_hf_config(hf_cfg, **overrides)
        model = LlamaForCausalLM.from_pretrained(
            model_name_or_path,
            config=hf_cfg,
            torch_dtype=dtype,
            revision=revision,
            token=token,
        )
        conv_w, proj_w = load_llama_ttt_weights_from_checkpoint(
            model_name_or_path,
            dp_cfg.ttt_layers,
            load_conv=dp_cfg.ttt_conv,
            device=dev,
            dtype=dtype,
            revision=revision,
            token=token,
        )
        return cls(
            model=model,
            config=dp_cfg,
            proj_w_layers=proj_w,
            conv_w_layers=conv_w,
            backend=backend,
            max_kv_len=max_kv_len,
            device=dev,
            dtype=dtype,
            ttt_update_mode=ttt_update_mode,
            ridge_eta=ridge_eta,
            ridge_lam=ridge_lam,
            ridge_shift=ridge_shift,
            ridge_last_k=ridge_last_k,
            ridge_per_layer_eta=ridge_per_layer_eta,
            ridge_eta_target=ridge_eta_target,
            ridge_norm_preserve=ridge_norm_preserve,
        )

    @classmethod
    def from_synthetic(
        cls,
        config: DualPageConfig,
        *,
        vocab_size: int = 512,
        backend: str = "dualpage",
        max_kv_len: int = 256,
        device: Optional[Union[str, torch.device]] = None,
        dtype: Optional[torch.dtype] = None,
        seed: int = 42,
        ttt_update_mode: str = "chunk_sgd",
        ridge_eta: float = 0.5,
        ridge_lam: float = 1.0,
        ridge_shift: int = 1,
        ridge_last_k: Optional[int] = 2048,
        ridge_per_layer_eta: bool = True,
        ridge_eta_target: float = 0.1,
        ridge_norm_preserve: bool = True,
    ) -> "LlamaTTTNTPDualPageEngine":
        from transformers import LlamaConfig, LlamaForCausalLM

        dev = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        dt = config.torch_dtype if dtype is None else dtype
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        torch.manual_seed(seed)

        lcfg_kwargs: Dict[str, Any] = dict(
            vocab_size=vocab_size,
            hidden_size=config.d_model,
            intermediate_size=config.d_ff,
            num_hidden_layers=config.num_hidden_layers,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            rms_norm_eps=config.rms_norm_eps,
            rope_theta=config.rope_theta,
            tie_word_embeddings=True,
        )
        if config.rope_scaling is not None:
            lcfg_kwargs["rope_scaling"] = config.rope_scaling
        hf_cfg = LlamaConfig(**lcfg_kwargs)
        model = LlamaForCausalLM(hf_cfg)
        scale_proj = 1.0 / (config.d_model ** 0.5)
        proj_w = [
            torch.randn((config.d_model, config.d_model), generator=gen) * scale_proj
            for _ in range(config.num_ttt_layers)
        ]
        return cls(
            model=model,
            config=config,
            proj_w_layers=proj_w,
            backend=backend,
            max_kv_len=max_kv_len,
            device=dev,
            dtype=dt,
            ttt_update_mode=ttt_update_mode,
            ridge_eta=ridge_eta,
            ridge_lam=ridge_lam,
            ridge_shift=ridge_shift,
            ridge_last_k=ridge_last_k,
            ridge_per_layer_eta=ridge_per_layer_eta,
            ridge_eta_target=ridge_eta_target,
            ridge_norm_preserve=ridge_norm_preserve,
        )

    def _get_slot(self, req_id: int) -> int:
        if self.backend_name in ("official_seq", "official_seq_bf16"):
            return self._seq_req_slots[req_id]
        return self.ttt_backend.get_slot_id(req_id)

    def register_shared_prefix_cache(self, max_suffix_len: Optional[int] = None) -> SharedPrefixKVCache:
        s_len = self.max_kv_len if max_suffix_len is None else int(max_suffix_len)
        self.shared_kv_cache = SharedPrefixKVCache(
            num_layers=self.config.num_hidden_layers,
            max_batch=self.config.max_batch_size,
            num_kv_heads=self.config.num_key_value_heads,
            max_suffix_len=s_len,
            head_dim=self.config.head_dim,
            device=self.device,
            dtype=self.dtype,
        )
        return self.shared_kv_cache

    @torch.no_grad()
    def attach_shared_prefix(
        self,
        prefix_key: Tuple[Any, ...],
        prefix_ids: torch.Tensor,
        *,
        owner_req_id: int = 0,
        force_materialize_anchor: bool = True,
    ) -> Dict[str, Any]:
        if self.shared_kv_cache is None:
            self.register_shared_prefix_cache()
        assert self.shared_kv_cache is not None
        key = tuple(prefix_key)
        ids = prefix_ids.unsqueeze(0).to(self.device) if prefix_ids.ndim == 1 else prefix_ids.to(self.device)
        S = int(ids.shape[1])
        slot = self.register_request(owner_req_id)
        logits = self.prefill(
            ids, req_id=owner_req_id, prefix_key=key, force_materialize_anchor=force_materialize_anchor
        )
        kp = self.kv_cache.k_cache[:, slot : slot + 1, :, :S, :].clone()
        vp = self.kv_cache.v_cache[:, slot : slot + 1, :, :S, :].clone()
        self.shared_kv_cache.register_prefix(key, kp, vp)
        self.shared_kv_cache.bind_slot_prefix(slot, key)

        if self.backend_name == "cow_rw_ttt_bf16":
            cid = self.ttt_backend._req_cow_id[owner_req_id]
            shared_cid = self.ttt_backend.register_shared_anchor(
                key, [t.clone() for t in self.ttt_backend._cow_slots[cid].tensors]
            )
            if shared_cid != cid:
                self.ttt_backend._acquire_cow(shared_cid)
                self.ttt_backend._req_cow_id[owner_req_id] = shared_cid
                self.ttt_backend._release_cow(cid)
        elif self.backend_name == "cow_pllm_fp32":
            cid = self.ttt_backend._req_cow_id[owner_req_id]
            if cid != 0:
                shared_cid = self.ttt_backend.register_shared_anchor(
                    key, [t.clone() for t in self.ttt_backend._cow_slots[cid].tensors]
                )
                if shared_cid != cid:
                    self.ttt_backend._acquire_cow(shared_cid)
                    self.ttt_backend._req_cow_id[owner_req_id] = shared_cid
                    self.ttt_backend._release_cow(cid)
        return {"prefix_key": key, "prefix_len": S, "owner_req_id": owner_req_id, "logits": logits}

    def register_request(
        self,
        req_id: int,
        *,
        prefix_key: Optional[Tuple[Any, ...]] = None,
        anchor_id: Optional[int] = None,
        reserve_pages: int = 2,
    ) -> int:
        if self.backend_name in ("dualpage", "dualpage_ridge"):
            slot = self.ttt_backend.register_request(
                req_id, prefix_key=prefix_key, anchor_id=anchor_id, reserve_pages=reserve_pages
            )
        elif self.backend_name in ("cow_pllm_fp32", "cow_rw_ttt_bf16"):
            slot = self.ttt_backend.register_request(
                req_id, prefix_key=prefix_key, anchor_id=anchor_id
            )
        elif self.backend_name in ("official_seq", "official_seq_bf16"):
            slot = self._seq_free_slots.pop()
            self._seq_req_slots[req_id] = slot
            for ref in self.ttt_backend:
                ref.register_request(req_id)
        else:
            slot = self.ttt_backend.register_request(req_id)
        self.kv_cache.reset_slot(slot)
        if self.shared_kv_cache is not None:
            if prefix_key is not None and self.shared_kv_cache.has_prefix(prefix_key):
                self.shared_kv_cache.bind_slot_prefix(slot, prefix_key)
                self.kv_cache.seq_lens[slot] = self.shared_kv_cache.prefix_len_map[tuple(prefix_key)]
            else:
                self.shared_kv_cache.reset_slot(slot)
        return slot

    def fork_request(self, src_id: int, dst_id: int) -> int:
        src_slot = self._get_slot(src_id)
        if self.backend_name in ("official_seq", "official_seq_bf16"):
            dst_slot = self._seq_free_slots.pop()
            self._seq_req_slots[dst_id] = dst_slot
            for ref in self.ttt_backend:
                ref.fork_request(src_id, dst_id)
        else:
            dst_slot = self.ttt_backend.fork_request(src_id, dst_id)
        if self.shared_kv_cache is not None and self.shared_kv_cache.slot_prefix_key.get(src_slot) is not None:
            self.shared_kv_cache.copy_slot(src_slot, dst_slot)
            self.kv_cache.seq_lens[dst_slot] = (
                self.shared_kv_cache.prefix_lens[dst_slot] + self.shared_kv_cache.suffix_lens[dst_slot]
            )
        else:
            self.kv_cache.copy_slot(src_slot, dst_slot)
        return dst_slot

    def free_request(self, req_id: int) -> None:
        if self.backend_name in ("official_seq", "official_seq_bf16"):
            slot = self._seq_req_slots.pop(req_id, None)
            for ref in self.ttt_backend:
                ref.free_request(req_id)
            if slot is not None:
                self.kv_cache.reset_slot(slot)
                if self.shared_kv_cache is not None:
                    self.shared_kv_cache.reset_slot(slot)
                self._seq_free_slots.append(slot)
        else:
            slot = self.ttt_backend.get_slot_id(req_id)
            self.kv_cache.reset_slot(slot)
            if self.shared_kv_cache is not None:
                self.shared_kv_cache.reset_slot(slot)
            self.ttt_backend.free_request(req_id)

    def _attention_prefill(
        self,
        layer: nn.Module,
        layer_idx: int,
        hidden: torch.Tensor,
        slot_id: int,
        start_pos: int,
    ) -> torch.Tensor:
        """Exact LlamaAttention prefill (NO q_norm/k_norm, Llama-3 RoPE)."""
        attn = layer.self_attn
        B, S, _ = hidden.shape
        q = attn.q_proj(hidden).view(B, S, -1, self.config.head_dim).transpose(1, 2)
        k = attn.k_proj(hidden).view(B, S, -1, self.config.head_dim).transpose(1, 2)
        v = attn.v_proj(hidden).view(B, S, -1, self.config.head_dim).transpose(1, 2)
        cos = self.cos_table[start_pos : start_pos + S][None, None, :, :]
        sin = self.sin_table[start_pos : start_pos + S][None, None, :, :]
        q, k = _apply_rope_single_step(q, k, cos, sin)

        if self.shared_kv_cache is not None and self.shared_kv_cache.slot_prefix_key.get(slot_id) is not None:
            s_start = int(self.shared_kv_cache.suffix_lens[slot_id].item())
            kp, vp, ks, vs = self.shared_kv_cache.update_prefill_suffix(layer_idx, slot_id, k, v, s_start)
            k_all = torch.cat([kp, ks], dim=2) if kp is not None else ks
            v_all = torch.cat([vp, vs], dim=2) if vp is not None else vs
            p_len = int(kp.shape[2]) if kp is not None else 0
            total_k = p_len + s_start + S
            q_pos = torch.arange(p_len + s_start, total_k, device=self.device)[:, None]
            k_pos = torch.arange(total_k, device=self.device)[None, :]
            mask = (k_pos <= q_pos)[None, None, :, :]
            attn_out = _sdpa_gqa(q, k_all, v_all, attn_mask=mask, is_causal=False)
        else:
            k_all, v_all = self.kv_cache.update_prefill(layer_idx, slot_id, k, v, start_pos)
            if start_pos == 0:
                attn_out = _sdpa_gqa(q, k_all, v_all, attn_mask=None, is_causal=True)
            else:
                total_k = start_pos + S
                q_pos = torch.arange(start_pos, total_k, device=self.device)[:, None]
                k_pos = torch.arange(total_k, device=self.device)[None, :]
                mask = (k_pos <= q_pos)[None, None, :, :]
                attn_out = _sdpa_gqa(q, k_all, v_all, attn_mask=mask, is_causal=False)

        return attn.o_proj(attn_out.transpose(1, 2).reshape(B, S, -1).contiguous())

    def _attention_decode_static(
        self,
        layer: nn.Module,
        layer_idx: int,
        hidden: torch.Tensor,
        slot_ids: torch.Tensor,
        pos_ids: torch.Tensor,
        *,
        contiguous_slots: bool = False,
        fixed_kv_len: Optional[int] = None,
        shared_prefix_key: Optional[Tuple[Any, ...]] = None,
        suffix_pos_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Exact LlamaAttention decode (NO q_norm/k_norm)."""
        attn = layer.self_attn
        B = hidden.shape[0]
        q = attn.q_proj(hidden).view(B, 1, -1, self.config.head_dim).transpose(1, 2)
        k = attn.k_proj(hidden).view(B, 1, -1, self.config.head_dim).transpose(1, 2)
        v = attn.v_proj(hidden).view(B, 1, -1, self.config.head_dim).transpose(1, 2)
        pos_l = pos_ids.to(torch.long)
        cos = self.cos_table.index_select(0, pos_l)[:, None, None, :]
        sin = self.sin_table.index_select(0, pos_l)[:, None, None, :]
        q, k = _apply_rope_single_step(q, k, cos, sin)

        if self.shared_kv_cache is not None and shared_prefix_key is not None and suffix_pos_ids is not None:
            attn_out = self.shared_kv_cache.decode_attention(
                layer_idx, q, slot_ids, suffix_pos_ids, k, v, shared_prefix_key, contiguous_slots=contiguous_slots
            )
        else:
            k_all, v_all, attn_mask = self.kv_cache.update_decode_static(
                layer_idx, slot_ids, pos_ids, k, v, contiguous_slots=contiguous_slots, fixed_kv_len=fixed_kv_len
            )
            attn_out = _sdpa_gqa(q, k_all, v_all, attn_mask=attn_mask, is_causal=False)
        return attn.o_proj(attn_out.transpose(1, 2).reshape(B, -1).contiguous())

    def _prefill_dualpage_single_layer(
        self,
        t_idx: int,
        req_id: int,
        z_seq: torch.Tensor,
        t_seq: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        List[torch.Tensor],
        List[torch.Tensor],
        List[float],
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        List[torch.Tensor],
    ]:
        C = self.config.chunk_size
        S = int(z_seq.shape[0])
        num_full = S // C
        rem = S % C
        mgr: TTTNTPDualPageManager = self.ttt_backend
        slot_id = mgr.get_slot_id(req_id)
        w0 = mgr.w_down_0[t_idx]
        delta_cur_f32 = mgr.get_effective_weight_fp32(req_id, t_idx) - w0.float()
        cur_norm_sq = mgr.row_norm_sq[t_idx, slot_id].clone()
        init_n = mgr.init_norm[t_idx]
        proj_w = self.proj_w_layers[t_idx]

        outs: List[torch.Tensor] = []
        z_chunks: List[torch.Tensor] = []
        y_chunks: List[torch.Tensor] = []
        eta_chunks: List[float] = []
        norm_hist: List[torch.Tensor] = []

        for c_idx in range(num_full):
            s0, s1 = c_idx * C, (c_idx + 1) * C
            z_c = z_seq[s0:s1]
            t_c = t_seq[s0:s1]
            y_unscaled = torch.matmul(z_c, w0.T).float() + torch.matmul(z_c.float(), delta_cur_f32.T)
            if self.config.ttt_norm_preserve:
                cur_n = torch.sqrt(cur_norm_sq.clamp_min(0.0)).clamp_min(1e-5)
                outs.append((y_unscaled / cur_n[None, :] * init_n[None, :]).to(self.dtype))
            else:
                outs.append(y_unscaled.to(self.dtype))

            z_packed = torch.zeros_like(z_c)
            y_packed = torch.zeros((C, self.config.d_model), device=self.device, dtype=self.dtype)
            if C > 1:
                z_packed[:-1].copy_(z_c[:-1])
                y_packed[:-1].copy_(t_c[1:])
                v_valid = (t_c[1:].float() @ proj_w.float()) if proj_w is not None else t_c[1:].float()
                if self.config.ttt_inner_opt == "specnorm":
                    sigma = dual_specnorm_sigma(z_c[:-1], v_valid, num_iters=5)
                    eta_c = float(self.config.ttt_lr) / sigma
                else:
                    eta_c = float(self.config.ttt_lr)
                if self.config.ttt_norm_preserve:
                    cur_norm_sq = dual_update_row_norm_sq(
                        cur_norm_sq, z_c[:-1], v_valid, y_unscaled[:-1], eta_c
                    )
                delta_cur_f32.add_(v_valid.T @ z_c[:-1].float(), alpha=eta_c)
            else:
                eta_c = 0.0

            z_chunks.append(z_packed)
            y_chunks.append(y_packed)
            eta_chunks.append(eta_c)
            norm_hist.append(cur_norm_sq.clone())

        if rem > 0:
            z_tail = z_seq[num_full * C :]
            t_tail = t_seq[num_full * C :]
            y_unscaled_t = torch.matmul(z_tail, w0.T).float() + torch.matmul(z_tail.float(), delta_cur_f32.T)
            if self.config.ttt_norm_preserve:
                cur_n = torch.sqrt(cur_norm_sq.clamp_min(0.0)).clamp_min(1e-5)
                outs.append((y_unscaled_t / cur_n[None, :] * init_n[None, :]).to(self.dtype))
            else:
                outs.append(y_unscaled_t.to(self.dtype))
        else:
            z_tail = z_seq.new_empty((0, self.config.d_ff))
            t_tail = t_seq.new_empty((0, self.config.d_model))

        out_cat = torch.cat(outs, dim=0) if outs else z_seq.new_empty((0, self.config.d_model))
        return out_cat, z_chunks, y_chunks, eta_chunks, z_tail, t_tail, cur_norm_sq, norm_hist

    @torch.no_grad()
    def prefill(
        self,
        input_ids: torch.Tensor,
        req_id: int = 0,
        *,
        prefix_key: Optional[Tuple[Any, ...]] = None,
        force_materialize_anchor: bool = False,
        force_dual: bool = False,
    ) -> torch.Tensor:
        if force_dual and force_materialize_anchor:
            raise ValueError("force_dual and force_materialize_anchor cannot both be True")
        ids = input_ids.unsqueeze(0).to(self.device) if input_ids.ndim == 1 else input_ids.to(self.device)
        if ids.shape[0] != 1:
            raise ValueError(f"prefill expects batch size 1, got {tuple(ids.shape)}")
        slot_id = self._get_slot(req_id)
        use_shared_kv = (
            self.shared_kv_cache is not None
            and self.shared_kv_cache.slot_prefix_key.get(slot_id) is not None
        )
        if use_shared_kv and self.shared_kv_cache is not None:
            start_pos = int(self.shared_kv_cache.prefix_lens[slot_id].item()) + int(
                self.shared_kv_cache.suffix_lens[slot_id].item()
            )
        else:
            start_pos = int(self.kv_cache.seq_lens[slot_id].item())
        S = int(ids.shape[1])

        input_embeds = self.model.model.embed_tokens(ids)
        hidden = input_embeds

        use_ridge_dual = (
            self.backend_name in ("dualpage", "dualpage_ridge")
            and self.ttt_update_mode == "closed_form_ridge"
        )
        dp_z_chunks: List[List[torch.Tensor]] = [[] for _ in range(self.config.num_ttt_layers)]
        dp_y_chunks: List[List[torch.Tensor]] = [[] for _ in range(self.config.num_ttt_layers)]
        dp_eta_chunks: List[List[float]] = [[] for _ in range(self.config.num_ttt_layers)]
        dp_z_tails: List[torch.Tensor] = []
        dp_t_tails: List[torch.Tensor] = []
        dp_final_norms: List[torch.Tensor] = []
        dp_norm_hist_by_layer: List[List[torch.Tensor]] = []
        ridge_z_raw: List[torch.Tensor] = []
        ridge_t_raw: List[torch.Tensor] = []

        for layer_idx, layer in enumerate(self.model.model.layers):
            residual = hidden
            attn_out = self._attention_prefill(layer, layer_idx, layer.input_layernorm(hidden), slot_id, start_pos)
            hidden = residual + attn_out

            residual = hidden
            x = layer.post_attention_layernorm(hidden)
            if layer_idx in self.ttt_layer_to_idx:
                t_idx = self.ttt_layer_to_idx[layer_idx]
                mlp = layer.mlp
                z = (F.silu(mlp.gate_proj(x)) * mlp.up_proj(x)).squeeze(0)
                target = x.squeeze(0) if self.config.ttt_target == "hidden_states" else input_embeds.squeeze(0)
                if self.backend_name == "static_llama":
                    mlp_out = torch.matmul(z, self.ttt_backend.w_down_0[t_idx].T)
                elif self.backend_name == "official_ridge_ref" or use_ridge_dual:
                    mlp_out = torch.matmul(z, self.ttt_backend.w_down_0[t_idx].T)
                    ridge_z_raw.append(z.detach())
                    ridge_t_raw.append(target.detach())
                elif self.backend_name in ("official_seq", "official_seq_bf16"):
                    mlp_out = self.ttt_backend[t_idx].forward_sequence(z, target, req_id=req_id)
                elif self.backend_name in ("pllm_fp32", "cow_pllm_fp32", "rw_ttt_bf16", "cow_rw_ttt_bf16"):
                    mlp_out = self.ttt_backend.prefill_single_layer(
                        t_idx, req_id, z, target, update_chunk_pos=(t_idx == self.config.num_ttt_layers - 1)
                    )
                else:
                    mlp_out, zc_l, yc_l, ec_l, zt_l, tt_l, fn_l, nh_l = self._prefill_dualpage_single_layer(
                        t_idx, req_id, z, target
                    )
                    dp_z_chunks[t_idx] = zc_l
                    dp_y_chunks[t_idx] = yc_l
                    dp_eta_chunks[t_idx] = ec_l
                    dp_z_tails.append(zt_l)
                    dp_t_tails.append(tt_l)
                    dp_final_norms.append(fn_l)
                    dp_norm_hist_by_layer.append(nh_l)
                hidden = residual + mlp_out.unsqueeze(0)
            else:
                hidden = residual + layer.mlp(x)

        if use_ridge_dual:
            self.ttt_backend.commit_closed_form_ridge_prefill(
                req_id=req_id,
                z_by_layer=ridge_z_raw,
                t_by_layer=ridge_t_raw,
                prefix_key=prefix_key,
                force_materialize_anchor=force_materialize_anchor,
                force_dual=force_dual,
            )
        elif self.backend_name == "official_ridge_ref":
            self.ttt_backend.fit_prefill(
                req_id=req_id,
                z_by_layer=ridge_z_raw,
                t_by_layer=ridge_t_raw,
            )
        elif self.backend_name == "dualpage":
            n_full = len(dp_z_chunks[0]) if dp_z_chunks else 0
            hist_add = [
                [dp_norm_hist_by_layer[l][c] for l in range(self.config.num_ttt_layers)]
                for c in range(n_full)
            ]
            self.ttt_backend.commit_prefilled_chunks(
                req_id=req_id,
                z_chunks_all=dp_z_chunks,
                y_chunks_all=dp_y_chunks,
                eta_all=dp_eta_chunks,
                z_tail_by_layer=dp_z_tails,
                t_tail_by_layer=dp_t_tails,
                new_row_norms=dp_final_norms,
                total_tokens=S,
                norm_sq_history_add=hist_add,
                prefix_key=prefix_key,
                force_materialize_anchor=force_materialize_anchor,
                force_dual=force_dual,
            )

        if use_shared_kv and self.shared_kv_cache is not None:
            self.shared_kv_cache.suffix_lens[slot_id] = int(self.shared_kv_cache.suffix_lens[slot_id].item()) + S
        self.kv_cache.seq_lens[slot_id] = start_pos + S
        last_hidden = self.model.model.norm(hidden[:, -1:, :])
        return self.model.lm_head(last_hidden).squeeze(1)

    @torch.no_grad()
    def decode_step(
        self,
        token_ids: torch.Tensor,
        req_ids: Sequence[int],
        *,
        use_cuda_graph: bool = False,
        fixed_kv_len: Optional[int] = None,
    ) -> torch.Tensor:
        tok = token_ids.to(device=self.device, dtype=torch.long).view(-1)
        B = len(req_ids)
        slots = [self._get_slot(r) for r in req_ids]
        slot_ids = torch.tensor(slots, device=self.device, dtype=torch.int32)
        slots_l = slot_ids.to(torch.long)
        contiguous = slots == list(range(B))

        shared_prefix_key: Optional[Tuple[Any, ...]] = None
        if self.shared_kv_cache is not None:
            keys = {self.shared_kv_cache.slot_prefix_key.get(int(s)) for s in slots}
            if len(keys) == 1:
                shared_prefix_key = next(iter(keys))

        if shared_prefix_key is not None and self.shared_kv_cache is not None:
            suffix_pos_ids = self.shared_kv_cache.suffix_lens.index_select(0, slots_l)
            pos_ids = self.shared_kv_cache.prefix_lens.index_select(0, slots_l) + suffix_pos_ids
        else:
            suffix_pos_ids = None
            pos_ids = self.kv_cache.seq_lens.index_select(0, slots_l)

        single_anchor: Optional[int] = None
        if self.backend_name in ("dualpage", "dualpage_ridge"):
            if self.ttt_update_mode != "closed_form_ridge":
                self.ttt_backend.ensure_staging_capacity(req_ids, lookahead=2)
            anchors = {self.ttt_backend.get_anchor_id(r) for r in req_ids}
            if len(anchors) == 1:
                single_anchor = next(iter(anchors))

        input_embeds = self.model.model.embed_tokens(tok)
        hidden = input_embeds
        for layer_idx, layer in enumerate(self.model.model.layers):
            residual = hidden
            attn_out = self._attention_decode_static(
                layer,
                layer_idx,
                layer.input_layernorm(hidden),
                slot_ids,
                pos_ids,
                contiguous_slots=contiguous,
                fixed_kv_len=fixed_kv_len,
                shared_prefix_key=shared_prefix_key,
                suffix_pos_ids=suffix_pos_ids,
            )
            hidden = residual + attn_out

            residual = hidden
            x = layer.post_attention_layernorm(hidden)
            if layer_idx in self.ttt_layer_to_idx:
                t_idx = self.ttt_layer_to_idx[layer_idx]
                mlp = layer.mlp
                z = F.silu(mlp.gate_proj(x)) * mlp.up_proj(x)
                target = x if self.config.ttt_target == "hidden_states" else input_embeds
                if self.backend_name in ("dualpage", "dualpage_ridge"):
                    mlp_out = self.ttt_backend.decode_layer_step(
                        layer_idx=t_idx, z_batch=z, t_batch=target, slot_ids=slot_ids, single_anchor_id=single_anchor
                    )
                elif self.backend_name == "official_ridge_ref":
                    mlp_out = self.ttt_backend.decode_layer(t_idx, z, req_ids)
                elif self.backend_name in ("official_seq", "official_seq_bf16"):
                    mlp_out = self.ttt_backend[t_idx].decode_batch(z, target, list(req_ids))
                elif self.backend_name in ("rw_ttt_bf16", "cow_rw_ttt_bf16"):
                    mlp_out = self.ttt_backend.decode_layer_step(
                        layer_idx=t_idx, z_batch=z, t_batch=target, slot_ids=slot_ids, contiguous_slots=contiguous
                    )
                else:
                    mlp_out = self.ttt_backend.decode_layer_step(
                        layer_idx=t_idx, z_batch=z, t_batch=target, slot_ids=slot_ids
                    )
                hidden = residual + mlp_out
            else:
                hidden = residual + layer.mlp(x)

        if shared_prefix_key is not None and self.shared_kv_cache is not None and suffix_pos_ids is not None:
            self.shared_kv_cache.suffix_lens[slots_l] = suffix_pos_ids + 1
        self.kv_cache.seq_lens[slots_l] = pos_ids + 1
        if self.backend_name not in ("official_seq", "official_seq_bf16"):
            self.ttt_backend.finish_decode_step(slot_ids, in_cuda_graph=False)
        return self.model.lm_head(self.model.model.norm(hidden))

    @torch.no_grad()
    def generate_greedy(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        req_id: int = 0,
        *,
        eos_token_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        logits = self.prefill(prompt_ids, req_id=req_id)
        next_tok = int(torch.argmax(logits[0]).item())
        generated: List[int] = [next_tok]
        step_max_logits: List[float] = [float(logits[0, next_tok].item())]
        hit_eos = eos_token_id is not None and next_tok == eos_token_id
        for _ in range(max_new_tokens - 1):
            if hit_eos:
                break
            logits = self.decode_step(
                torch.tensor([next_tok], device=self.device, dtype=torch.long), [req_id]
            )
            next_tok = int(torch.argmax(logits[0]).item())
            generated.append(next_tok)
            step_max_logits.append(float(logits[0, next_tok].item()))
            if eos_token_id is not None and next_tok == eos_token_id:
                hit_eos = True
                break
        return {
            "generated_ids": generated,
            "step_max_logits": step_max_logits,
            "hit_eos": hit_eos,
            "num_generated": len(generated),
        }

    def get_telemetry(self) -> Dict[str, Any]:
        backend_tel = (
            {"backend": self.backend_name, "actual_execution_path": f"sequential_{self.backend_name}"}
            if self.backend_name in ("official_seq", "official_seq_bf16")
            else self.ttt_backend.get_telemetry()
        )
        return {
            "backend": self.backend_name,
            "kv_cache_bytes": self.kv_cache.memory_bytes(),
            "shared_kv_cache_bytes": self.shared_kv_cache.memory_bytes() if self.shared_kv_cache is not None else 0,
            "ttt": backend_tel,
        }

    def close(self) -> None:
        self.kv_cache = None  # type: ignore[assignment]
        self.shared_kv_cache = None
        self.ttt_backend = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
