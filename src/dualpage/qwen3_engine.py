"""End-to-end Qwen3 In-Place TTT serving engine supporting DualPage and all baselines.

Loads `zhongweixie/inplace-ttt-qwen3-4b-64k-ttt` (preserving YaRN 64K RoPE config
and extracting `ttt_conv.weight` / `ttt_proj.weight` directly from checkpoint
safetensors) or constructs a synthetic Qwen3 model for fast CPU/GPU verification.

Dispatches TTT layers cleanly through:
- `dualpage` (`DualPageStateManager`)
- `pllm_fp32` (`PLLMFP32Baseline`)
- `rw_ttt_bf16` (`RWTTTBaseline`)
- `official_seq` (`OfficialSequentialTTTReference`, fp32_oracle)
- `official_seq_bf16` (`OfficialSequentialTTTReference`, bf16_official)
- `static_qwen3` (`StaticBaseBaseline`)

Provides a 100% static-KV, zero-host-sync CUDA Graph decode capture path compatible
with `torch.cuda.set_sync_debug_mode("error")`.
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import json
import os
import time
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
    _apply_row_norm_preserve_w,
    _compute_chunk_delta_and_eta,
)
from .config import DualPageConfig
from .kernels.flash_dual_ttt import (
    TRITON_AVAILABLE,
    flash_decode_multiprefix_indexed_gqa,
    flash_decode_prefix_suffix_gqa,
    flash_dual_ttt,
    flash_prefill_multiprefix_2pass,
    get_max_kernel_spills,
    recommended_split_t,
    scatter_prefill_suffix_kv,
)
from .manager import DualPageStateManager
from .reference import OfficialSequentialTTTReference
from .select_ttt import (
    compute_doc_lse_and_normed_h,
    compute_select_ttt_multipliers,
    score_chunks_for_query,
)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope_single_step(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE to q `[B, H_q, S, D]` and k `[B, H_kv, S, D]` using cos/sin `[B, 1, S, D]`."""
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


def _sdpa_gqa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
    is_causal: bool = False,
) -> torch.Tensor:
    """Scaled dot-product attention with GQA support across PyTorch 2.x versions."""
    num_q_heads = q.shape[1]
    num_kv_heads = k.shape[1]
    if num_q_heads == num_kv_heads:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal)
    try:
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, is_causal=is_causal, enable_gqa=True
        )
    except TypeError:
        rep = num_q_heads // num_kv_heads
        k_rep = k.repeat_interleave(rep, dim=1)
        v_rep = v.repeat_interleave(rep, dim=1)
        return F.scaled_dot_product_attention(
            q, k_rep, v_rep, attn_mask=attn_mask, is_causal=is_causal
        )


def load_ttt_weights_from_checkpoint(
    model_name_or_path: str,
    ttt_layers: Sequence[int],
    *,
    device: torch.device,
    dtype: torch.dtype,
    revision: Optional[str] = None,
    token: Optional[str] = None,
) -> Tuple[List[torch.Tensor], List[Optional[torch.Tensor]]]:
    """Extract `mlp.ttt_conv.weight` and `mlp.ttt_proj.weight` directly from HF safetensors.

    Standard `Qwen3ForCausalLM.from_pretrained` ignores non-standard TTT weights;
    this function loads them directly from the checkpoint shards without extra RAM spikes.
    """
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

    for key in conv_keys + proj_keys:
        shard = weight_map.get(key)
        if shard is not None:
            needed_files.setdefault(shard, []).append(key)

    loaded: Dict[str, torch.Tensor] = {}
    for shard, keys in needed_files.items():
        shard_path = local_dir / shard
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for k in keys:
                loaded[k] = f.get_tensor(k).to(device=device, dtype=dtype).contiguous()

    conv_list: List[torch.Tensor] = []
    proj_list: List[Optional[torch.Tensor]] = []
    for ck, pk in zip(conv_keys, proj_keys):
        if ck not in loaded:
            raise KeyError(
                f"Required TTT weight {ck!r} not found in checkpoint {model_name_or_path!r}"
            )
        conv_list.append(loaded[ck])
        proj_list.append(loaded.get(pk, None))
    return conv_list, proj_list


class StaticKVCache:
    """Fixed-address static KV cache for zero-sync CUDA Graph batched decode."""

    def __init__(
        self,
        num_layers: int,
        max_batch: int,
        num_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
        *,
        single_slot_staging: bool = False,
        include_pad_slot: bool = False,
    ) -> None:
        self.num_layers = int(num_layers)
        self.max_batch = int(max_batch)
        self.pad_slot = self.max_batch
        self.max_slots = self.max_batch + 1
        self.num_kv_heads = int(num_kv_heads)
        self.max_seq_len = int(max_seq_len)
        self.head_dim = int(head_dim)
        self.device = device
        self.dtype = dtype
        self.single_slot_staging = bool(single_slot_staging)
        self.include_pad_slot = bool(include_pad_slot)
        cache_batch = (
            1
            if self.single_slot_staging
            else (self.max_slots if self.include_pad_slot else self.max_batch)
        )

        self.k_cache = torch.zeros(
            (self.num_layers, cache_batch, self.num_kv_heads, self.max_seq_len, self.head_dim),
            device=device,
            dtype=dtype,
        )
        self.v_cache = torch.zeros(
            (self.num_layers, cache_batch, self.num_kv_heads, self.max_seq_len, self.head_dim),
            device=device,
            dtype=dtype,
        )
        # Allocate max_batch + 1 lengths so dedicated pad_slot is always in bounds
        self.seq_lens = torch.zeros((self.max_slots,), device=device, dtype=torch.int32)
        self._kv_positions = torch.arange(self.max_seq_len, device=device, dtype=torch.int32)

    def ensure_pad_slot(self) -> None:
        """Lazily allocate a dedicated pad_slot in k_cache/v_cache when needed for bucketed CG."""
        if self.single_slot_staging or self.k_cache.shape[1] >= self.max_slots:
            return
        new_k = torch.zeros(
            (self.num_layers, self.max_slots, self.num_kv_heads, self.max_seq_len, self.head_dim),
            device=self.device,
            dtype=self.dtype,
        )
        new_v = torch.zeros(
            (self.num_layers, self.max_slots, self.num_kv_heads, self.max_seq_len, self.head_dim),
            device=self.device,
            dtype=self.dtype,
        )
        cur_b = int(self.k_cache.shape[1])
        new_k[:, :cur_b].copy_(self.k_cache)
        new_v[:, :cur_b].copy_(self.v_cache)
        self.k_cache = new_k
        self.v_cache = new_v
        self.include_pad_slot = True

    def reset_slot(self, slot_id: int) -> None:
        self.seq_lens[slot_id] = 0

    def reset_pad_slot(self) -> None:
        self.seq_lens[self.pad_slot] = 0

    def reset(self) -> None:
        """Reset all per-slot sequence lengths (including pad_slot)."""
        self.seq_lens.zero_()

    def copy_slot(self, src_slot: int, dst_slot: int) -> None:
        if self.single_slot_staging:
            raise RuntimeError(
                "StaticKVCache.copy_slot is unsupported in single_slot_staging mode "
                "(use SharedPrefixKVCache for multi-request slots)."
            )
        cur_len = int(self.seq_lens[src_slot].item())
        if cur_len > 0:
            self.k_cache[:, dst_slot, :, :cur_len, :].copy_(
                self.k_cache[:, src_slot, :, :cur_len, :]
            )
            self.v_cache[:, dst_slot, :, :cur_len, :].copy_(
                self.v_cache[:, src_slot, :, :cur_len, :]
            )
        self.seq_lens[dst_slot] = cur_len

    def update_prefill(
        self,
        layer_idx: int,
        slot_id: int,
        k: torch.Tensor,
        v: torch.Tensor,
        start_pos: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Write `[1, H_kv, S, D]` into slot and return `[1, H_kv, start_pos+S, D]`."""
        S = k.shape[2]
        end_pos = start_pos + S
        if end_pos > self.max_seq_len:
            raise ValueError(
                f"Sequence length {end_pos} exceeds StaticKVCache max_seq_len={self.max_seq_len}"
            )
        kv_slot = 0 if self.single_slot_staging else slot_id
        self.k_cache[layer_idx, kv_slot, :, start_pos:end_pos, :].copy_(k[0])
        self.v_cache[layer_idx, kv_slot, :, start_pos:end_pos, :].copy_(v[0])
        return (
            self.k_cache[layer_idx, kv_slot : kv_slot + 1, :, :end_pos, :],
            self.v_cache[layer_idx, kv_slot : kv_slot + 1, :, :end_pos, :],
        )

    def update_decode_static(
        self,
        layer_idx: int,
        slot_ids: torch.Tensor,
        pos_ids: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        contiguous_slots: bool = False,
        fixed_kv_len: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Zero-host-sync scatter of `[B, H_kv, 1, D]` and mask construction for CUDA Graph.

        When `contiguous_slots=True` and `fixed_kv_len is not None`, returns zero-copy
        `[:B, :, :fixed_kv_len, :]` slices with `attn_mask=None` so PyTorch dispatches
        native FlashAttention / FlashDecoding SDPA instead of Math SDPA.
        """
        if self.single_slot_staging:
            raise RuntimeError(
                "StaticKVCache.update_decode_static is unsupported in single_slot_staging mode "
                "(all active decode slots must be bound to SharedPrefixKVCache)."
            )
        B = k.shape[0]
        slots_l = slot_ids.to(torch.long)
        pos_l = pos_ids.to(torch.long).clamp(max=self.max_seq_len - 1)

        # Scatter single-token KV into [cache_batch, H_kv, max_seq_len, D] without host sync
        self.k_cache[layer_idx, slots_l, :, pos_l, :] = k.squeeze(2)
        self.v_cache[layer_idx, slots_l, :, pos_l, :] = v.squeeze(2)

        if contiguous_slots and fixed_kv_len is not None:
            if fixed_kv_len < 1 or fixed_kv_len > self.max_seq_len:
                raise ValueError(
                    f"fixed_kv_len={fixed_kv_len} out of valid range [1, {self.max_seq_len}]"
                )
            k_all = self.k_cache[layer_idx, :B, :, :fixed_kv_len, :]
            v_all = self.v_cache[layer_idx, :B, :, :fixed_kv_len, :]
            return k_all, v_all, None

        if contiguous_slots:
            k_all = self.k_cache[layer_idx, :B]
            v_all = self.v_cache[layer_idx, :B]
        else:
            k_all = self.k_cache[layer_idx].index_select(0, slots_l)
            v_all = self.v_cache[layer_idx].index_select(0, slots_l)

        # Boolean mask [B, 1, 1, max_seq_len]: True where kv_pos <= cur_pos
        valid_mask = self._kv_positions[None, :] <= pos_ids[:, None]
        attn_mask = valid_mask[:, None, None, :]
        return k_all, v_all, attn_mask

    def memory_bytes(self) -> int:
        return (
            self.k_cache.numel() * self.k_cache.element_size()
            + self.v_cache.numel() * self.v_cache.element_size()
        )


class SharedPrefixKVCache:
    """Shared-prefix + private-suffix KV cache with static multi-prefix pointer tables.

    Stores ONE physical copy of prefix KV (`[num_layers, 1, H_kv, L_p, D]`) per
    `prefix_key`, and allocates `k_suffix/v_suffix` ONLY for active user slots plus
    1 dedicated `pad_slot` (`suffix_slots = max_batch + 1`; dummy prefix owners NEVER
    occupy `k_suffix/v_suffix` slots).

    Maintains fixed-address device multi-prefix pointer tables (`prefix_k_ptrs`,
    `prefix_v_ptrs`, `prefix_lens_dev`, `slot_prefix_idx`) and dispatches batched
    heterogeneous multi-prefix decode directly via Kernel 3 + Kernel 4
    (`flash_decode_multiprefix_indexed_gqa`) with ZERO `k_suffix.index_select` copies.
    """

    def __init__(
        self,
        num_layers: int,
        max_batch: int,
        num_kv_heads: int,
        max_suffix_len: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
        *,
        max_prefixes: int = 64,
        max_cached_prefixes: Optional[int] = None,
        num_splits: int = 8,
    ) -> None:
        self.num_layers = int(num_layers)
        self.max_batch = int(max_batch)
        self.pad_slot = self.max_batch
        self.max_slots = self.max_batch + 1
        self.suffix_slots = self.max_slots
        self.num_kv_heads = int(num_kv_heads)
        self.max_suffix_len = int(max_suffix_len)
        self.head_dim = int(head_dim)
        self.device = device
        self.dtype = dtype
        self.max_cached_prefixes: Optional[int] = (
            None if max_cached_prefixes is None else max(1, int(max_cached_prefixes))
        )
        eff_max_prefixes = max(1, int(max_prefixes))
        if self.max_cached_prefixes is not None:
            eff_max_prefixes = max(eff_max_prefixes, self.max_cached_prefixes + self.max_slots + 4)
        self.max_prefixes = eff_max_prefixes
        self.num_splits = max(1, int(num_splits))

        self.prefix_k: Dict[Tuple[Any, ...], torch.Tensor] = {}
        self.prefix_v: Dict[Tuple[Any, ...], torch.Tensor] = {}
        self.prefix_len_map: Dict[Tuple[Any, ...], int] = {}
        self.prefix_key_to_idx: Dict[Tuple[Any, ...], int] = {}
        self._free_prefix_indices: List[int] = list(range(self.max_prefixes - 1, -1, -1))
        self._prefix_refcounts: Dict[Tuple[Any, ...], int] = {}
        self._prefix_last_used: Dict[Tuple[Any, ...], float] = {}
        self._deferred_prefix_frees: List[Tuple[Optional[Any], List[torch.Tensor]]] = []
        self.lru_evictions: int = 0

        # Static device multi-prefix pointer tables (< 40 KB) + CPU fallback refs
        self.prefix_k_ptrs = torch.zeros(
            (self.num_layers, self.max_prefixes), device=device, dtype=torch.int64
        )
        self.prefix_v_ptrs = torch.zeros(
            (self.num_layers, self.max_prefixes), device=device, dtype=torch.int64
        )
        self.prefix_lens_dev = torch.zeros(
            (self.max_prefixes,), device=device, dtype=torch.int32
        )
        self.slot_prefix_idx = torch.full(
            (self.max_slots,), -1, device=device, dtype=torch.int32
        )
        self.fallback_prefix_k: List[List[Optional[torch.Tensor]]] = [
            [None] * self.max_prefixes for _ in range(self.num_layers)
        ]
        self.fallback_prefix_v: List[List[Optional[torch.Tensor]]] = [
            [None] * self.max_prefixes for _ in range(self.num_layers)
        ]

        # Suffix KV allocated strictly for active user slots + 1 pad_slot (max_batch + 1)
        self.k_suffix = torch.zeros(
            (self.num_layers, self.max_slots, self.num_kv_heads, self.max_suffix_len, self.head_dim),
            device=device,
            dtype=dtype,
        )
        self.v_suffix = torch.zeros(
            (self.num_layers, self.max_slots, self.num_kv_heads, self.max_suffix_len, self.head_dim),
            device=device,
            dtype=dtype,
        )
        self.suffix_lens = torch.zeros((self.max_slots,), device=device, dtype=torch.int32)
        self.prefix_lens = torch.zeros((self.max_slots,), device=device, dtype=torch.int32)
        self._decode_valid_suffix_lens = torch.zeros(
            (self.max_slots,), device=device, dtype=torch.int32
        )
        self.slot_prefix_key: Dict[int, Optional[Tuple[Any, ...]]] = {}
        self.slot_active: Dict[int, bool] = {}

        # Optional pre-allocated FP32 split partials (reused across all layers & buckets in CG)
        self._part_acc: Optional[torch.Tensor] = None
        self._part_m: Optional[torch.Tensor] = None
        self._part_l: Optional[torch.Tensor] = None

    def ensure_decode_scratch(self, max_b: int, num_q_heads: int) -> None:
        """Pre-allocate reusable FP32 split-prefix partial buffers outside CUDA Graph capture."""
        need_b = max(int(max_b), self.max_slots)
        need_hq = int(num_q_heads)
        need_s = self.num_splits
        if (
            self._part_acc is not None
            and self._part_acc.shape[0] >= need_b
            and self._part_acc.shape[1] >= need_hq
            and self._part_acc.shape[2] >= need_s
            and self._part_acc.shape[3] >= self.head_dim
        ):
            return
        self._part_acc = torch.empty(
            (need_b, need_hq, need_s, self.head_dim), device=self.device, dtype=torch.float32
        )
        self._part_m = torch.empty(
            (need_b, need_hq, need_s), device=self.device, dtype=torch.float32
        )
        self._part_l = torch.empty(
            (need_b, need_hq, need_s), device=self.device, dtype=torch.float32
        )

    def poll_deferred_frees(self, *, force_sync: bool = False) -> int:
        """Reclaim evicted prefix KV tensors whose CUDA Events have completed."""
        if not self._deferred_prefix_frees:
            return 0
        remaining: List[Tuple[Optional[Any], List[torch.Tensor]]] = []
        freed = 0
        for ev, tensors in self._deferred_prefix_frees:
            if ev is None:
                if force_sync:
                    freed += 1
                else:
                    remaining.append((ev, tensors))
            elif force_sync:
                ev.synchronize()
                freed += 1
            elif ev.query():
                freed += 1
            else:
                remaining.append((ev, tensors))
        self._deferred_prefix_frees = remaining
        return freed

    def _enqueue_deferred_free(self, tensors: List[torch.Tensor]) -> None:
        self.poll_deferred_frees()
        if not tensors:
            return
        first_cuda = next((t for t in tensors if t.is_cuda), None)
        if first_cuda is not None and torch.cuda.is_available():
            try:
                is_capturing = bool(torch.cuda.is_current_stream_capturing())
            except Exception:
                is_capturing = False
            if not is_capturing:
                ev = torch.cuda.Event()
                ev.record(torch.cuda.current_stream(device=first_cuda.device))
                self._deferred_prefix_frees.append((ev, tensors))
                return
            self._deferred_prefix_frees.append((None, tensors))

    def touch_prefix(self, prefix_key: Tuple[Any, ...]) -> None:
        key = tuple(prefix_key)
        if key in self.prefix_key_to_idx:
            self._prefix_last_used[key] = time.monotonic()

    def is_prefix_unreferenced(self, prefix_key: Tuple[Any, ...]) -> bool:
        key = tuple(prefix_key)
        return self._prefix_refcounts.get(key, 0) <= 0

    def evict_prefix(self, prefix_key: Tuple[Any, ...]) -> Optional[int]:
        """Evict an unreferenced cached prefix KV entry, zeroing pointers & reclaiming `pidx`."""
        self.poll_deferred_frees()
        key = tuple(prefix_key)
        pidx = self.prefix_key_to_idx.get(key)
        if pidx is None:
            return None
        if self._prefix_refcounts.get(key, 0) > 0:
            return None
        self.prefix_key_to_idx.pop(key, None)
        kp = self.prefix_k.pop(key, None)
        vp = self.prefix_v.pop(key, None)
        self.prefix_len_map.pop(key, None)
        self._prefix_refcounts.pop(key, None)
        self._prefix_last_used.pop(key, None)

        self.prefix_k_ptrs[:, pidx] = 0
        self.prefix_v_ptrs[:, pidx] = 0
        self.prefix_lens_dev[pidx] = 0
        for l in range(self.num_layers):
            self.fallback_prefix_k[l][pidx] = None
            self.fallback_prefix_v[l][pidx] = None

        to_free = [t for t in (kp, vp) if t is not None]
        if to_free:
            self._enqueue_deferred_free(to_free)
        self._free_prefix_indices.append(pidx)
        self.lru_evictions += 1
        return pidx

    def evict_one_lru(
        self,
        *,
        can_evict_fn: Optional[Any] = None,
    ) -> Optional[Tuple[Any, ...]]:
        """Evict the least-recently-used unreferenced cached prefix KV entry."""
        self.poll_deferred_frees()
        candidates = [
            k
            for k in self.prefix_key_to_idx
            if self._prefix_refcounts.get(k, 0) <= 0
            and (can_evict_fn is None or bool(can_evict_fn(k)))
        ]
        if not candidates:
            return None
        victim = min(candidates, key=lambda k: self._prefix_last_used.get(k, 0.0))
        if self.evict_prefix(victim) is None:
            return None
        return victim

    def register_prefix(
        self,
        prefix_key: Tuple[Any, ...],
        k_prefix: torch.Tensor,
        v_prefix: torch.Tensor,
    ) -> int:
        """Register shared prefix KV `[num_layers, 1, H_kv, L_p, D]` (or `[num_layers, H_kv, L_p, D]`)."""
        self.poll_deferred_frees()
        key = tuple(prefix_key)
        kp = k_prefix.unsqueeze(1) if k_prefix.ndim == 4 else k_prefix
        vp = v_prefix.unsqueeze(1) if v_prefix.ndim == 4 else v_prefix
        kp_c = kp.detach().to(device=self.device, dtype=self.dtype).contiguous()
        vp_c = vp.detach().to(device=self.device, dtype=self.dtype).contiguous()

        if key in self.prefix_key_to_idx:
            pidx = self.prefix_key_to_idx[key]
        else:
            if not self._free_prefix_indices:
                self.evict_one_lru()
            if not self._free_prefix_indices:
                raise RuntimeError(
                    f"SharedPrefixKVCache exceeded max_prefixes={self.max_prefixes}; "
                    "increase max_prefixes in register_shared_prefix_cache()."
                )
            pidx = self._free_prefix_indices.pop()
            self.prefix_key_to_idx[key] = pidx
            self._prefix_refcounts.setdefault(key, 0)

        self.prefix_k[key] = kp_c
        self.prefix_v[key] = vp_c
        p_len = int(kp_c.shape[3])
        self.prefix_len_map[key] = p_len
        self.prefix_lens_dev[pidx] = p_len
        self._prefix_last_used[key] = time.monotonic()

        k_ptrs: List[int] = []
        v_ptrs: List[int] = []
        for l in range(self.num_layers):
            kl = kp_c[l, 0]
            vl = vp_c[l, 0]
            k_ptrs.append(int(kl.data_ptr()))
            v_ptrs.append(int(vl.data_ptr()))
            self.fallback_prefix_k[l][pidx] = kl
            self.fallback_prefix_v[l][pidx] = vl
        self.prefix_k_ptrs[:, pidx] = torch.tensor(k_ptrs, device=self.device, dtype=torch.int64)
        self.prefix_v_ptrs[:, pidx] = torch.tensor(v_ptrs, device=self.device, dtype=torch.int64)
        return pidx

    def has_prefix(self, prefix_key: Tuple[Any, ...]) -> bool:
        return tuple(prefix_key) in self.prefix_k

    def bind_slot_prefix(self, slot_id: int, prefix_key: Optional[Tuple[Any, ...]]) -> None:
        old_key = self.slot_prefix_key.get(slot_id)
        if old_key is not None and old_key in self._prefix_refcounts:
            self._prefix_refcounts[old_key] = max(0, self._prefix_refcounts[old_key] - 1)
            self._prefix_last_used[old_key] = time.monotonic()

        key = tuple(prefix_key) if prefix_key is not None else None
        self.slot_active[slot_id] = True
        if key is not None and key in self.prefix_key_to_idx:
            pidx = self.prefix_key_to_idx[key]
            self.slot_prefix_key[slot_id] = key
            self._prefix_refcounts[key] = self._prefix_refcounts.get(key, 0) + 1
            self._prefix_last_used[key] = time.monotonic()
            self.slot_prefix_idx[slot_id] = pidx
            self.prefix_lens[slot_id] = self.prefix_len_map.get(key, 0)
        else:
            self.slot_prefix_key[slot_id] = None
            self.slot_prefix_idx[slot_id] = -1
            self.prefix_lens[slot_id] = 0
        self.suffix_lens[slot_id] = 0

    def reset_slot(self, slot_id: int) -> None:
        old_key = self.slot_prefix_key.pop(slot_id, None)
        if old_key is not None and old_key in self._prefix_refcounts:
            self._prefix_refcounts[old_key] = max(0, self._prefix_refcounts[old_key] - 1)
            self._prefix_last_used[old_key] = time.monotonic()
        self.slot_active.pop(slot_id, None)
        self.slot_prefix_idx[slot_id] = -1
        self.prefix_lens[slot_id] = 0
        self.suffix_lens[slot_id] = 0

    def reset_pad_slot(self) -> None:
        """Vectorized reset of dedicated `pad_slot` metadata (`slot_prefix_idx = -1`, lens = 0)."""
        self.slot_prefix_idx[self.pad_slot] = -1
        self.prefix_lens[self.pad_slot] = 0
        self.suffix_lens[self.pad_slot] = 0

    def reset(self, *, keep_prefixes: bool = False) -> None:
        """Reset all per-slot bindings/lengths and (by default) all prefix pointer tables."""
        self.slot_prefix_key.clear()
        self.slot_active.clear()
        self.slot_prefix_idx.fill_(-1)
        self.prefix_lens.zero_()
        self.suffix_lens.zero_()
        self._decode_valid_suffix_lens.zero_()
        if keep_prefixes:
            for k in list(self._prefix_refcounts.keys()):
                self._prefix_refcounts[k] = 0
        else:
            self.prefix_k.clear()
            self.prefix_v.clear()
            self.prefix_len_map.clear()
            self.prefix_key_to_idx.clear()
            self._prefix_refcounts.clear()
            self._prefix_last_used.clear()
            self._free_prefix_indices = list(range(self.max_prefixes - 1, -1, -1))
            self.lru_evictions = 0
            self.prefix_k_ptrs.zero_()
            self.prefix_v_ptrs.zero_()
            self.prefix_lens_dev.zero_()
            self.fallback_prefix_k = [
                [None] * self.max_prefixes for _ in range(self.num_layers)
            ]
            self.fallback_prefix_v = [
                [None] * self.max_prefixes for _ in range(self.num_layers)
            ]
            self.poll_deferred_frees(force_sync=True)
            self._deferred_prefix_frees.clear()

    def copy_slot(self, src_slot: int, dst_slot: int) -> None:
        """O(1) shared prefix pointer copy + private suffix slice copy."""
        old_dst_key = self.slot_prefix_key.get(dst_slot)
        if old_dst_key is not None and old_dst_key in self._prefix_refcounts:
            self._prefix_refcounts[old_dst_key] = max(0, self._prefix_refcounts[old_dst_key] - 1)
        src_key = self.slot_prefix_key.get(src_slot)
        self.slot_prefix_key[dst_slot] = src_key
        if src_key is not None and src_key in self.prefix_key_to_idx:
            self._prefix_refcounts[src_key] = self._prefix_refcounts.get(src_key, 0) + 1
            self._prefix_last_used[src_key] = time.monotonic()
        self.slot_active[dst_slot] = self.slot_active.get(src_slot, True)
        self.slot_prefix_idx[dst_slot] = self.slot_prefix_idx[src_slot]
        self.prefix_lens[dst_slot] = self.prefix_lens[src_slot]
        s_len = int(self.suffix_lens[src_slot].item())
        if s_len > 0:
            self.k_suffix[:, dst_slot, :, :s_len, :].copy_(
                self.k_suffix[:, src_slot, :, :s_len, :]
            )
            self.v_suffix[:, dst_slot, :, :s_len, :].copy_(
                self.v_suffix[:, src_slot, :, :s_len, :]
            )
        self.suffix_lens[dst_slot] = s_len

    def update_prefill_suffix(
        self,
        layer_idx: int,
        slot_id: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        suffix_start_pos: int,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
        S = int(k_new.shape[2])
        end_pos = suffix_start_pos + S
        if end_pos > self.max_suffix_len:
            raise ValueError(
                f"Suffix length {end_pos} exceeds SharedPrefixKVCache max_suffix_len={self.max_suffix_len}"
            )
        self.k_suffix[layer_idx, slot_id, :, suffix_start_pos:end_pos, :].copy_(k_new[0])
        self.v_suffix[layer_idx, slot_id, :, suffix_start_pos:end_pos, :].copy_(v_new[0])
        key = self.slot_prefix_key.get(slot_id)
        kp = self.prefix_k[key][layer_idx] if (key is not None and key in self.prefix_k) else None
        vp = self.prefix_v[key][layer_idx] if (key is not None and key in self.prefix_v) else None
        ks = self.k_suffix[layer_idx, slot_id : slot_id + 1, :, :end_pos, :]
        vs = self.v_suffix[layer_idx, slot_id : slot_id + 1, :, :end_pos, :]
        return kp, vp, ks, vs

    def decode_attention(
        self,
        layer_idx: int,
        q: torch.Tensor,
        slot_ids: torch.Tensor,
        suffix_pos_ids: Optional[torch.Tensor],
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        prefix_key: Optional[Tuple[Any, ...]] = None,
        *,
        contiguous_slots: bool = False,
        use_stored_suffix_lens: bool = False,
        force_pytorch: bool = False,
    ) -> torch.Tensor:
        """Scatter new suffix KV and run Kernel 3 + Kernel 4 (`flash_decode_multiprefix_indexed_gqa`).

        Eliminates `k_suffix.index_select` completely; handles heterogeneous multi-prefix,
        no-prefix (`slot_prefix_idx == -1`), and `pad_slot` in a single branchless CUDA-Graph launch.
        """
        del contiguous_slots  # Kernel 4 indexes 4D k_suffix/v_suffix directly by slot_ids (zero copy)
        slots_l = slot_ids.to(torch.long)
        if suffix_pos_ids is None:
            spos_i32 = self.suffix_lens.index_select(0, slots_l)
            use_stored = True
        else:
            spos_i32 = suffix_pos_ids.to(torch.int32)
            use_stored = bool(use_stored_suffix_lens)

        spos_l = spos_i32.to(torch.long).clamp(max=self.max_suffix_len - 1)
        self.k_suffix[layer_idx, slots_l, :, spos_l, :] = k_new.squeeze(2)
        self.v_suffix[layer_idx, slots_l, :, spos_l, :] = v_new.squeeze(2)

        # Standalone backward-compat: if a caller passed prefix_key without bind_slot_prefix (outside CG)
        slot_prefix_idx_t = self.slot_prefix_idx
        if prefix_key is not None and not use_stored:
            key = tuple(prefix_key)
            pidx = self.prefix_key_to_idx.get(key, -1)
            if pidx >= 0:
                is_capturing = (
                    self.device.type == "cuda"
                    and torch.cuda.is_available()
                    and torch.cuda.is_current_stream_capturing()
                )
                if not is_capturing:
                    cur_idx = self.slot_prefix_idx.index_select(0, slots_l)
                    if bool((cur_idx < 0).any().item()):
                        slot_prefix_idx_t = self.slot_prefix_idx.clone()
                        slot_prefix_idx_t[slots_l] = torch.where(
                            cur_idx < 0, torch.full_like(cur_idx, pidx), cur_idx
                        )

        if use_stored:
            suf_lens_arg = self.suffix_lens
            suf_len_add = 1
        else:
            self._decode_valid_suffix_lens[slots_l] = spos_i32 + 1
            suf_lens_arg = self._decode_valid_suffix_lens
            suf_len_add = 0

        return flash_decode_multiprefix_indexed_gqa(
            q=q,
            k_suffix=self.k_suffix[layer_idx],
            v_suffix=self.v_suffix[layer_idx],
            suffix_lens=suf_lens_arg,
            slot_ids=slot_ids,
            prefix_k_ptrs_layer=self.prefix_k_ptrs[layer_idx],
            prefix_v_ptrs_layer=self.prefix_v_ptrs[layer_idx],
            prefix_lens_dev=self.prefix_lens_dev,
            slot_prefix_idx=slot_prefix_idx_t,
            suffix_len_add=suf_len_add,
            num_splits=self.num_splits,
            part_acc=self._part_acc,
            part_m=self._part_m,
            part_l=self._part_l,
            fallback_prefix_k=self.fallback_prefix_k[layer_idx],
            fallback_prefix_v=self.fallback_prefix_v[layer_idx],
            force_pytorch=force_pytorch,
        )

    def memory_bytes(self) -> int:
        prefix_bytes = sum(
            t.numel() * t.element_size()
            for d in (self.prefix_k, self.prefix_v)
            for t in d.values()
        )
        tensors: List[torch.Tensor] = [
            self.k_suffix,
            self.v_suffix,
            self.suffix_lens,
            self.prefix_lens,
            self._decode_valid_suffix_lens,
            self.prefix_k_ptrs,
            self.prefix_v_ptrs,
            self.prefix_lens_dev,
            self.slot_prefix_idx,
        ]
        for scratch in (self._part_acc, self._part_m, self._part_l):
            if scratch is not None:
                tensors.append(scratch)
        suffix_bytes = sum(t.numel() * t.element_size() for t in tensors)
        return prefix_bytes + suffix_bytes


@dataclass
class EngineRollbackCheckpoint:
    """Complete engine-level rollback checkpoint (KV lengths + shadow pos + 5-state TTT/CoW)."""

    req_id: int
    slot_id: int
    kv_seq_len: int
    shared_suffix_len: Optional[int]
    shared_prefix_key: Optional[Tuple[Any, ...]]
    shadow_pos: Optional[int]
    backend_ckpt: Any
    released: bool = False


class Qwen3DualPageEngine:
    """Unified Qwen3 In-Place TTT serving engine across DualPage and all baselines."""

    VALID_BACKENDS = (
        "dualpage",
        "pllm_fp32",
        "cow_pllm_fp32",
        "rw_ttt_bf16",
        "cow_rw_ttt_bf16",
        "official_seq",
        "official_seq_bf16",
        "static_qwen3",
    )

    def __init__(
        self,
        model: nn.Module,
        config: DualPageConfig,
        conv_w_layers: Sequence[torch.Tensor],
        proj_w_layers: Optional[Sequence[Optional[torch.Tensor]]],
        *,
        backend: str = "dualpage",
        max_kv_len: int = 2048,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        shared_prefix_only: bool = False,
        static_kv_max_seq_len: Optional[int] = None,
        profile_breakdown: bool = False,
        cg_buckets: Optional[Sequence[int]] = None,
        single_anchor_fastpath: bool = True,
    ) -> None:
        if backend not in self.VALID_BACKENDS:
            raise ValueError(f"Unknown backend {backend!r}; expected one of {self.VALID_BACKENDS}")

        self.config = config
        self.backend_name = backend
        self.device = next(model.parameters()).device if device is None else device
        self.dtype = config.torch_dtype if dtype is None else dtype
        self.model = model.to(device=self.device, dtype=self.dtype).eval()
        self.max_kv_len = int(max_kv_len)
        self.pad_slot: int = int(config.max_batch_size)
        self.max_slots: int = int(config.max_batch_size) + 1
        self._supports_detach_owner: bool = True
        self._supports_prefill_cg: bool = True
        self.single_anchor_fastpath: bool = bool(single_anchor_fastpath)
        self._configured_cg_buckets: Optional[Tuple[int, ...]] = (
            tuple(sorted({int(b) for b in cg_buckets if int(b) >= 1}))
            if cg_buckets is not None
            else None
        )

        self.ttt_layer_to_idx: Dict[int, int] = {
            layer_id: i for i, layer_id in enumerate(config.ttt_layers)
        }
        self.conv_w_layers = [
            c.detach().to(device=self.device, dtype=self.dtype).contiguous()
            for c in conv_w_layers
        ]
        if proj_w_layers is None or not config.ttt_proj:
            self.proj_w_layers: List[Optional[torch.Tensor]] = [None] * config.num_ttt_layers
        else:
            self.proj_w_layers = [
                (p.detach().to(device=self.device, dtype=self.dtype).contiguous() if p is not None else None)
                for p in proj_w_layers
            ]

        w_down_0_layers = [
            self.model.model.layers[l].mlp.down_proj.weight.detach()
            for l in config.ttt_layers
        ]

        # Build backend state manager
        if backend == "dualpage":
            self.ttt_backend: Any = DualPageStateManager(
                config=config,
                w_down_0_layers=w_down_0_layers,
                conv_w_layers=self.conv_w_layers,
                proj_w_layers=self.proj_w_layers,
                device=self.device,
                dtype=self.dtype,
            )
        elif backend == "pllm_fp32":
            self.ttt_backend = PLLMFP32Baseline(
                config=config,
                w_down_0_layers=w_down_0_layers,
                conv_w_layers=self.conv_w_layers,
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
                conv_w_layers=self.conv_w_layers,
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
                OfficialSequentialTTTReference(
                    w_down_0=w_down_0_layers[i],
                    conv_w=self.conv_w_layers[i],
                    proj_w=self.proj_w_layers[i],
                    config=config,
                    mode=ref_mode,
                )
                for i in range(config.num_ttt_layers)
            ]
            self._seq_req_slots: Dict[int, int] = {}
            self._seq_free_slots: List[int] = list(range(config.max_batch_size - 1, -1, -1))
        elif backend == "static_qwen3":
            self.ttt_backend = StaticBaseBaseline(
                config=config,
                w_down_0_layers=w_down_0_layers,
                device=self.device,
                dtype=self.dtype,
            )

        # Static KV Cache (single-slot prefix staging when shared_prefix_only=True saves O(B*L) VRAM)
        static_seq_len = (
            self.max_kv_len
            if static_kv_max_seq_len is None
            else max(1, min(self.max_kv_len, int(static_kv_max_seq_len)))
        )
        self.kv_cache = StaticKVCache(
            num_layers=config.num_hidden_layers,
            max_batch=config.max_batch_size,
            num_kv_heads=config.num_key_value_heads,
            max_seq_len=static_seq_len,
            head_dim=config.head_dim,
            device=self.device,
            dtype=self.dtype,
            single_slot_staging=bool(shared_prefix_only),
        )
        self.shared_kv_cache: Optional[SharedPrefixKVCache] = None
        self._select_ttt_docs: Dict[int, Dict[str, Any]] = {}

        # Precompute exact RoPE cos/sin table using model.model.rotary_emb (preserves YaRN 64K!)
        with torch.no_grad():
            dummy_x = torch.zeros((1, self.max_kv_len, config.d_model), device=self.device, dtype=self.dtype)
            pos_all = torch.arange(self.max_kv_len, device=self.device, dtype=torch.long).unsqueeze(0)
            cos_all, sin_all = self.model.model.rotary_emb(dummy_x, pos_all)
            self.cos_table = cos_all.squeeze(0).to(device=self.device, dtype=self.dtype).contiguous()
            self.sin_table = sin_all.squeeze(0).to(device=self.device, dtype=self.dtype).contiguous()

        # Legacy single-batch CUDA Graph decode state
        self._cuda_graph: Optional[torch.cuda.CUDAGraph] = None
        self._cuda_graph_boundary: Optional[torch.cuda.CUDAGraph] = None
        self._graph_batch_size: int = 0
        self._graph_single_anchor: Optional[int] = None
        self._graph_multi_anchor: bool = False
        self._graph_contiguous: bool = False
        self._graph_fixed_kv_len: Optional[int] = None
        self._graph_bound_slots: List[int] = []
        self._graph_input_ids: Optional[torch.Tensor] = None
        self._graph_slot_ids: Optional[torch.Tensor] = None
        self._graph_logits: Optional[torch.Tensor] = None
        self._graph_logits_boundary: Optional[torch.Tensor] = None
        self._graph_cow_groups: Optional[List[Tuple[int, Optional[torch.Tensor]]]] = None
        self._graph_cow_sig: Optional[Tuple[Tuple[int, ...], Tuple[int, ...]]] = None
        self._pllm_shadow_pos: Dict[int, int] = {}
        self._graph_captures: int = 0
        self._graph_replays: int = 0
        self._graph_non_boundary_replays: int = 0
        self._graph_boundary_replays: int = 0

        # Bucketed Decode CUDA Graphs + S=256 Prefill CUDA Graph (sharing ONE graph_pool_handle())
        self._cg_pool_handle: Optional[Any] = None
        self._bucket_graphs: Dict[int, Dict[str, Any]] = {}
        self._single_anchor_bucket_graphs: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self._cg_bucket_replays_by_size: Dict[int, int] = {}
        self._cg_eager_fallback_steps: int = 0
        self._cg_single_anchor_replays: int = 0
        self._cg_graph_pool_bytes: int = 0
        self._cg_pool_base_reserved: Optional[int] = None
        self._cg_pool_base_allocated: Optional[int] = None
        self._cg_bucket_capture_ms: float = 0.0
        self._non_cg_decode_steps: int = 0

        self._prefill_cg: Optional[torch.cuda.CUDAGraph] = None
        self._prefill_cg_s: int = 0
        self._prefill_cg_input_ids: Optional[torch.Tensor] = None
        self._prefill_cg_slot_id_dev: Optional[torch.Tensor] = None
        self._prefill_cg_suffix_len_before_dev: Optional[torch.Tensor] = None
        self._prefill_cg_valid_s_dev: Optional[torch.Tensor] = None
        self._prefill_cg_pos_offsets: Optional[torch.Tensor] = None
        self._prefill_cg_z_out: Optional[torch.Tensor] = None
        self._prefill_cg_t_out: Optional[torch.Tensor] = None
        self._prefill_cg_logits: Optional[torch.Tensor] = None
        self._prefill_cg_dual_partial: Optional[torch.Tensor] = None
        self._prefill_cg_dual_out: Optional[torch.Tensor] = None
        self._prefill_cg_dual_split_t: int = 4
        self._prefill_cg_replays: int = 0
        self._prefill_cg_eager_fallbacks: int = 0

        # Detached dummy prefix owner templates, rollback checkpoints & chunked prefill buffer
        self._rollback_checkpoints: Dict[int, EngineRollbackCheckpoint] = {}
        self._pinned_prefix_anchors: Dict[Tuple[Any, ...], int] = {}
        self._detached_owner_to_prefix: Dict[int, Tuple[Any, ...]] = {}
        self._detached_dual_prefixes: Dict[Tuple[Any, ...], Any] = {}
        self._detached_cow_prefix_tails: Dict[
            Tuple[Any, ...], Tuple[int, Optional[torch.Tensor], Optional[torch.Tensor]]
        ] = {}
        self._detached_dense_prefixes: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
        self._attached_prefix_meta: Dict[Tuple[Any, ...], Dict[str, Any]] = {}

        # Legacy async promotion telemetry fields (synchronous promotion only in Option B v2.1)
        self._promo_stream: Optional[torch.cuda.Stream] = None
        self._promo_event: Optional[torch.cuda.Event] = None
        self._async_promotions: int = 0
        self._async_promo_sync_ms: float = 0.0
        self._chunked_prefill_buf: Dict[int, Dict[str, List[torch.Tensor]]] = {}

        # Round 5: Strictly gated eager decode-step 5-bucket component breakdown
        self._profile_breakdown: bool = False
        self._breakdown_events: Optional[List[torch.cuda.Event]] = None
        self._breakdown_steps: int = 0
        self._breakdown_sums_ms: Dict[str, float] = {
            "attention_ms": 0.0,
            "base_mlp_ms": 0.0,
            "flash_dual_ttt_ms": 0.0,
            "embed_norm_lmhead_ms": 0.0,
            "gpu_total_ms": 0.0,
            "wall_total_ms": 0.0,
        }
        if profile_breakdown:
            self.set_profile_breakdown(True)

    def default_cg_buckets(self, max_batch_hint: Optional[int] = None) -> Tuple[int, ...]:
        """Return default decode CUDA Graph bucket sizes sized to GPU memory & concurrency."""
        if self._configured_cg_buckets is not None:
            buckets = list(self._configured_cg_buckets)
        else:
            is_small_vram = True
            if self.device.type == "cuda" and torch.cuda.is_available():
                try:
                    total_mem = int(torch.cuda.get_device_properties(self.device).total_memory)
                    is_small_vram = total_mem <= int(26 * (1024 ** 3))
                except Exception:
                    is_small_vram = True
            buckets = [1, 2, 4, 8, 16] if is_small_vram else [1, 2, 4, 8, 16, 32]
        if max_batch_hint is not None:
            target = max(1, int(max_batch_hint))
            filtered = [b for b in buckets if b < target]
            ceil_b = next((b for b in buckets if b >= target), target)
            filtered.append(ceil_b)
            buckets = sorted(set(filtered))
        return tuple(buckets)

    def _ensure_breakdown_events(self) -> List[torch.cuda.Event]:
        """Lazily pre-allocate reusable CUDA Event chain for zero-alloc breakdown profiling."""
        # Worst-case boundaries: start + embed + 5 per layer + finish_step + final_lmhead
        needed = 4 + 5 * len(self.model.model.layers) + 2
        if self._breakdown_events is None or len(self._breakdown_events) < needed:
            self._breakdown_events = [
                torch.cuda.Event(enable_timing=True) for _ in range(needed)
            ]
        return self._breakdown_events

    def set_profile_breakdown(self, enabled: bool) -> None:
        """Toggle strictly gated eager decode-step component breakdown (zero overhead when off)."""
        self._profile_breakdown = bool(enabled)
        if self._profile_breakdown and self.device.type == "cuda" and torch.cuda.is_available():
            self._ensure_breakdown_events()

    def reset_breakdown_stats(self) -> None:
        """Reset accumulated eager decode-step component breakdown statistics."""
        self._breakdown_steps = 0
        for k in self._breakdown_sums_ms:
            self._breakdown_sums_ms[k] = 0.0

    def get_breakdown_stats(self) -> Dict[str, Any]:
        """Return per-step averages and cumulative sums for the 5 disjoint decode-step buckets."""
        steps = int(self._breakdown_steps)
        denom = float(max(1, steps))
        attn_sum = float(self._breakdown_sums_ms["attention_ms"])
        mlp_sum = float(self._breakdown_sums_ms["base_mlp_ms"])
        ttt_sum = float(self._breakdown_sums_ms["flash_dual_ttt_ms"])
        emb_sum = float(self._breakdown_sums_ms["embed_norm_lmhead_ms"])
        gpu_sum = float(self._breakdown_sums_ms["gpu_total_ms"])
        wall_sum = float(self._breakdown_sums_ms["wall_total_ms"])
        host_sum = max(0.0, wall_sum - gpu_sum)
        if steps == 0:
            return {
                "enabled": bool(self._profile_breakdown),
                "steps": 0,
                "attention_ms": 0.0,
                "base_mlp_ms": 0.0,
                "flash_dual_ttt_ms": 0.0,
                "embed_norm_lmhead_ms": 0.0,
                "gpu_total_ms": 0.0,
                "wall_total_ms": 0.0,
                "host_python_dispatch_ms": 0.0,
                "sums_ms": {
                    "attention_ms": 0.0,
                    "base_mlp_ms": 0.0,
                    "flash_dual_ttt_ms": 0.0,
                    "embed_norm_lmhead_ms": 0.0,
                    "gpu_total_ms": 0.0,
                    "wall_total_ms": 0.0,
                    "host_python_dispatch_ms": 0.0,
                },
            }
        return {
            "enabled": bool(self._profile_breakdown),
            "steps": steps,
            "attention_ms": round(attn_sum / denom, 6),
            "base_mlp_ms": round(mlp_sum / denom, 6),
            "flash_dual_ttt_ms": round(ttt_sum / denom, 6),
            "embed_norm_lmhead_ms": round(emb_sum / denom, 6),
            "gpu_total_ms": round(gpu_sum / denom, 6),
            "wall_total_ms": round(wall_sum / denom, 6),
            "host_python_dispatch_ms": round(max(0.0, (wall_sum - gpu_sum) / denom), 6),
            "sums_ms": {
                "attention_ms": round(attn_sum, 6),
                "base_mlp_ms": round(mlp_sum, 6),
                "flash_dual_ttt_ms": round(ttt_sum, 6),
                "embed_norm_lmhead_ms": round(emb_sum, 6),
                "gpu_total_ms": round(gpu_sum, 6),
                "wall_total_ms": round(wall_sum, 6),
                "host_python_dispatch_ms": round(host_sum, 6),
            },
        }

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str = "zhongweixie/inplace-ttt-qwen3-4b-64k-ttt",
        *,
        backend: str = "dualpage",
        max_kv_len: int = 2048,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.bfloat16,
        config_overrides: Optional[Dict[str, Any]] = None,
        revision: Optional[str] = None,
        token: Optional[str] = None,
        shared_prefix_only: bool = False,
        static_kv_max_seq_len: Optional[int] = None,
        cg_buckets: Optional[Sequence[int]] = None,
        single_anchor_fastpath: bool = True,
    ) -> "Qwen3DualPageEngine":
        """Load the real Qwen3-4B In-Place TTT checkpoint preserving YaRN 64K config."""
        from transformers import AutoConfig, Qwen3ForCausalLM

        dev = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        hf_cfg = AutoConfig.from_pretrained(
            model_name_or_path, revision=revision, token=token, trust_remote_code=False
        )
        overrides = dict(config_overrides or {})
        dp_cfg = DualPageConfig.from_hf_config(hf_cfg, **overrides)

        model = Qwen3ForCausalLM.from_pretrained(
            model_name_or_path,
            config=hf_cfg,
            torch_dtype=dtype,
            revision=revision,
            token=token,
        )
        conv_w, proj_w = load_ttt_weights_from_checkpoint(
            model_name_or_path,
            dp_cfg.ttt_layers,
            device=dev,
            dtype=dtype,
            revision=revision,
            token=token,
        )
        return cls(
            model=model,
            config=dp_cfg,
            conv_w_layers=conv_w,
            proj_w_layers=proj_w,
            backend=backend,
            max_kv_len=max_kv_len,
            device=dev,
            dtype=dtype,
            shared_prefix_only=shared_prefix_only,
            static_kv_max_seq_len=static_kv_max_seq_len,
            cg_buckets=cg_buckets,
            single_anchor_fastpath=single_anchor_fastpath,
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
        shared_prefix_only: bool = False,
        static_kv_max_seq_len: Optional[int] = None,
        cg_buckets: Optional[Sequence[int]] = None,
        single_anchor_fastpath: bool = True,
    ) -> "Qwen3DualPageEngine":
        """Build a deterministic synthetic Qwen3 model for fast CPU/GPU testing & micro-sweeps."""
        from transformers import Qwen3Config, Qwen3ForCausalLM

        dev = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        dt = config.torch_dtype if dtype is None else dtype

        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        torch.manual_seed(seed)

        qcfg_kwargs: Dict[str, Any] = dict(
            vocab_size=vocab_size,
            hidden_size=config.d_model,
            intermediate_size=config.d_ff,
            num_hidden_layers=config.num_hidden_layers,
            num_attention_heads=config.num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            rope_theta=config.rope_theta,
            tie_word_embeddings=True,
        )
        if config.rope_scaling is not None:
            qcfg_kwargs["rope_scaling"] = config.rope_scaling

        hf_cfg = Qwen3Config(**qcfg_kwargs)
        model = Qwen3ForCausalLM(hf_cfg)
        scale_conv = 0.2
        scale_proj = 1.0 / (config.d_model ** 0.5)
        conv_w = [
            torch.randn((config.d_model, 1, 5), generator=gen) * scale_conv
            for _ in range(config.num_ttt_layers)
        ]
        proj_w = [
            torch.randn((config.d_model, config.d_model), generator=gen) * scale_proj
            for _ in range(config.num_ttt_layers)
        ]
        return cls(
            model=model,
            config=config,
            conv_w_layers=conv_w,
            proj_w_layers=proj_w,
            backend=backend,
            max_kv_len=max_kv_len,
            device=dev,
            dtype=dt,
            shared_prefix_only=shared_prefix_only,
            static_kv_max_seq_len=static_kv_max_seq_len,
            cg_buckets=cg_buckets,
            single_anchor_fastpath=single_anchor_fastpath,
        )

    def _get_slot(self, req_id: int) -> int:
        if self.backend_name in ("official_seq", "official_seq_bf16"):
            return self._seq_req_slots[req_id]
        return self.ttt_backend.get_slot_id(req_id)

    def _reset_pad_slot(self) -> None:
        """Vectorized out-of-graph reset of dedicated `pad_slot` across KV & TTT state."""
        self.kv_cache.reset_pad_slot()
        if self.shared_kv_cache is not None:
            self.shared_kv_cache.reset_pad_slot()
        if self.backend_name == "dualpage":
            self.ttt_backend.reset_pad_slot()
        elif self.backend_name in ("cow_pllm_fp32", "cow_rw_ttt_bf16"):
            self.ttt_backend.clear_pad_slot()

    def register_shared_prefix_cache(
        self,
        max_suffix_len: Optional[int] = None,
        *,
        max_active_slots: Optional[int] = None,
        max_prefixes: int = 64,
        max_cached_prefixes: Optional[int] = None,
        num_splits: int = 8,
    ) -> SharedPrefixKVCache:
        """Enable fair SharedPrefixKVCache (`suffix_slots = max_active_slots + 1` for pad_slot)."""
        s_len = self.max_kv_len if max_suffix_len is None else int(max_suffix_len)
        active_slots = (
            self.config.max_batch_size if max_active_slots is None else int(max_active_slots)
        )
        self.shared_kv_cache = SharedPrefixKVCache(
            num_layers=self.config.num_hidden_layers,
            max_batch=active_slots,
            num_kv_heads=self.config.num_key_value_heads,
            max_suffix_len=s_len,
            head_dim=self.config.head_dim,
            device=self.device,
            dtype=self.dtype,
            max_prefixes=max_prefixes,
            max_cached_prefixes=max_cached_prefixes,
            num_splits=num_splits,
        )
        if self.backend_name in ("cow_pllm_fp32", "cow_rw_ttt_bf16") and hasattr(
            self.ttt_backend, "set_max_cached_prefixes"
        ):
            self.ttt_backend.set_max_cached_prefixes(max_cached_prefixes)
        return self.shared_kv_cache

    def has_cached_prefix(self, prefix_key: Tuple[Any, ...]) -> bool:
        """Return True iff `prefix_key` is currently cached in `SharedPrefixKVCache`."""
        return (
            self.shared_kv_cache is not None
            and self.shared_kv_cache.has_prefix(tuple(prefix_key))
        )

    def _invalidate_single_anchor_graphs_for_id(self, anchor_id: Optional[int]) -> None:
        if anchor_id is None or anchor_id == 0:
            return
        aid_i = int(anchor_id)
        for k in list(self._single_anchor_bucket_graphs.keys()):
            if k[1] == aid_i:
                self._single_anchor_bucket_graphs.pop(k, None)

    def _is_prefix_ttt_unreferenced(self, prefix_key: Tuple[Any, ...]) -> bool:
        key = tuple(prefix_key)
        if self.backend_name == "dualpage":
            return self.ttt_backend.anchor_pool.is_prefix_unreferenced(key)
        if self.backend_name in ("cow_pllm_fp32", "cow_rw_ttt_bf16"):
            return self.ttt_backend.is_prefix_unreferenced(key)
        return True

    def _evict_one_lru_prefix(self) -> Optional[Tuple[Any, ...]]:
        """Symmetrically evict one unreferenced LRU prefix across SharedPrefixKVCache and TTT backend."""
        if self.shared_kv_cache is None:
            return None
        victim = self.shared_kv_cache.evict_one_lru(
            can_evict_fn=self._is_prefix_ttt_unreferenced
        )
        if victim is None:
            return None
        if self.backend_name == "dualpage":
            prev_ckpt = self._detached_dual_prefixes.pop(victim, None)
            if prev_ckpt is not None:
                self.ttt_backend.release_rollback_checkpoint(prev_ckpt)
            pinned_aid = self._pinned_prefix_anchors.pop(victim, None)
            if pinned_aid is not None:
                self.ttt_backend.anchor_pool.release(pinned_aid)
            evicted_aid = self.ttt_backend.anchor_pool.evict_prefix(victim)
            self._invalidate_single_anchor_graphs_for_id(evicted_aid)
            self.ttt_backend.poll_deferred_frees()
        elif self.backend_name in ("cow_pllm_fp32", "cow_rw_ttt_bf16"):
            evicted_cid = self.ttt_backend.evict_shared_anchor(victim)
            self._invalidate_single_anchor_graphs_for_id(evicted_cid)
            self._detached_cow_prefix_tails.pop(victim, None)
            self.ttt_backend.poll_deferred_frees()
        elif self.backend_name in ("pllm_fp32", "rw_ttt_bf16"):
            self._detached_dense_prefixes.pop(victim, None)
        self._attached_prefix_meta.pop(victim, None)
        for oid, okey in list(self._detached_owner_to_prefix.items()):
            if okey == victim:
                self._detached_owner_to_prefix.pop(oid, None)
        return victim

    def evict_excess_lru_prefixes(self, *, reserve_slots: int = 0) -> List[Tuple[Any, ...]]:
        """Enforce `max_cached_prefixes` symmetrically across KV and TTT anchors (never evicts active)."""
        if self.shared_kv_cache is None or self.shared_kv_cache.max_cached_prefixes is None:
            return []
        target_cap = max(0, int(self.shared_kv_cache.max_cached_prefixes) - int(reserve_slots))
        evicted: List[Tuple[Any, ...]] = []
        while len(self.shared_kv_cache.prefix_key_to_idx) > target_cap:
            victim = self._evict_one_lru_prefix()
            if victim is None:
                break
            evicted.append(victim)
        return evicted

    @torch.no_grad()
    def publish_prefix_from_request(
        self,
        req_id: int,
        prefix_key: Tuple[Any, ...],
        prefix_len: int,
        *,
        force_materialize_anchor: bool = True,
        logits: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Causally publish KV[0:prefix_len] + TTT state at an exact chunk boundary with zero double prefill.

        Reads KV directly from `SharedPrefixKVCache` (parent prefix + request suffix), avoiding
        `StaticKVCache` completely so `static_kv_max_seq_len` can stay minimal (e.g., 256).
        """
        if self.shared_kv_cache is None:
            raise RuntimeError("publish_prefix_from_request requires register_shared_prefix_cache() first.")
        key = tuple(prefix_key)
        p_len_req = int(prefix_len)
        skv = self.shared_kv_cache
        if skv.has_prefix(key):
            skv.touch_prefix(key)
            return {
                "prefix_key": key,
                "prefix_len": skv.prefix_len_map[key],
                "anchor_id": self._attached_prefix_meta.get(key, {}).get("anchor_id", 0),
                "materialized": False,
                "already_cached": True,
                "evicted_keys": [],
            }

        evicted_keys = self.evict_excess_lru_prefixes(reserve_slots=1)

        slot = self._get_slot(req_id)
        cur_p_key = skv.slot_prefix_key.get(slot)
        cur_p_len = int(skv.prefix_lens[slot].item())
        cur_s_len = int(skv.suffix_lens[slot].item())
        if cur_p_len + cur_s_len < p_len_req:
            raise ValueError(
                f"publish_prefix_from_request(req_id={req_id}, prefix_len={p_len_req}) "
                f"exceeds prefilled tokens {cur_p_len + cur_s_len}"
            )
        take_suf = p_len_req - cur_p_len
        if cur_p_len > 0:
            if cur_p_key is None or cur_p_key not in skv.prefix_k:
                raise RuntimeError(f"Parent prefix {cur_p_key!r} missing while publishing {key!r}")
            if take_suf > 0:
                kp = torch.cat(
                    [skv.prefix_k[cur_p_key], skv.k_suffix[:, slot : slot + 1, :, :take_suf, :]],
                    dim=3,
                ).contiguous()
                vp = torch.cat(
                    [skv.prefix_v[cur_p_key], skv.v_suffix[:, slot : slot + 1, :, :take_suf, :]],
                    dim=3,
                ).contiguous()
            else:
                kp = skv.prefix_k[cur_p_key][:, :, :, :p_len_req, :].clone().contiguous()
                vp = skv.prefix_v[cur_p_key][:, :, :, :p_len_req, :].clone().contiguous()
        else:
            kp = skv.k_suffix[:, slot : slot + 1, :, :p_len_req, :].clone().contiguous()
            vp = skv.v_suffix[:, slot : slot + 1, :, :p_len_req, :].clone().contiguous()

        skv.register_prefix(key, kp, vp)

        resolved_anchor_id: int = 0
        materialized = False
        if self.backend_name == "dualpage":
            if force_materialize_anchor:
                aid = self.ttt_backend.publish_prefix_anchor(req_id, key, switch_request=True)
                resolved_anchor_id = int(aid)
                materialized = aid != 0
            else:
                prev_ckpt = self._detached_dual_prefixes.pop(key, None)
                if prev_ckpt is not None:
                    self.ttt_backend.release_rollback_checkpoint(prev_ckpt)
                self._detached_dual_prefixes[key] = self.ttt_backend.capture_rollback_checkpoint(req_id)
                resolved_anchor_id = int(self.ttt_backend.get_anchor_id(req_id))
        elif self.backend_name in ("cow_pllm_fp32", "cow_rw_ttt_bf16"):
            cid = self.ttt_backend.publish_prefix_anchor(req_id, key)
            resolved_anchor_id = int(cid)
            self._detached_cow_prefix_tails.pop(key, None)
        elif self.backend_name in ("pllm_fp32", "rw_ttt_bf16"):
            pos = int(self.ttt_backend.chunk_pos[slot].item())
            pool_t = (
                self.ttt_backend.delta_pool
                if self.backend_name == "pllm_fp32"
                else self.ttt_backend.w_pool
            )
            entry_d: Dict[str, Any] = {
                "weight": pool_t[:, slot].clone(),
                "chunk_pos": pos,
                "z_tail": self.ttt_backend.z_tail[:, slot, :pos].clone() if pos > 0 else None,
                "t_tail": self.ttt_backend.t_tail[:, slot, :pos].clone() if pos > 0 else None,
            }
            if getattr(self.ttt_backend, "row_norm_sq", None) is not None:
                entry_d["row_norm_sq"] = self.ttt_backend.row_norm_sq[:, slot].clone()
            self._detached_dense_prefixes[key] = entry_d

        res = {
            "prefix_key": key,
            "prefix_len": p_len_req,
            "owner_req_id": req_id,
            "logits": logits.detach().clone() if logits is not None else None,
            "detached": True,
            "anchor_id": resolved_anchor_id,
            "materialized": materialized,
            "already_cached": False,
            "evicted_keys": evicted_keys,
        }
        self._attached_prefix_meta[key] = dict(res)
        return res

    def _register_temp_prefix_owner(self, owner_req_id: int) -> int:
        """Register a temporary prefix prefill owner WITHOUT touching `shared_kv_cache` slots."""
        if self.backend_name == "dualpage":
            slot = self.ttt_backend.register_request(owner_req_id, reserve_pages=1)
        elif self.backend_name in ("cow_pllm_fp32", "cow_rw_ttt_bf16"):
            slot = self.ttt_backend.register_request(owner_req_id)
        elif self.backend_name in ("official_seq", "official_seq_bf16"):
            slot = self._seq_free_slots.pop()
            self._seq_req_slots[owner_req_id] = slot
            for ref in self.ttt_backend:
                ref.register_request(owner_req_id)
        else:
            slot = self.ttt_backend.register_request(owner_req_id)
        self.kv_cache.reset_slot(slot)
        return slot

    def _bind_detached_dual_prefix_to_req(self, req_id: int, ckpt: Any) -> None:
        """O(1) zero-copy bind of a detached Dual prefix checkpoint onto an active request slot."""
        tb = self.ttt_backend
        meta = tb._get_meta(req_id)
        slot = meta.slot_id
        p_size = tb.page_pool.page_size

        # 1) Acquire anchor & swap
        old_anchor = meta.anchor_id
        tb.anchor_pool.acquire(ckpt.anchor_id)
        tb.anchor_pool.release(old_anchor)
        meta.anchor_id = ckpt.anchor_id
        meta.prefix_key = ckpt.prefix_key
        meta.mode = ckpt.mode
        tb.page_pool.anchor_ids[slot] = ckpt.anchor_id
        tb._sync_req_anchor_ptrs(meta)
        tb._sync_req_slab_id(meta)

        # 2) Zero-copy incref committed Dual pages, release initial empty staging pages
        for pid in ckpt.committed_pids:
            tb.page_pool.incref(pid)
        for pid in meta.assigned_pages:
            tb.page_pool.decref(pid)

        pos = int(ckpt.chunk_pos)
        full_subs = pos // p_size
        rem = pos % p_size
        new_staging = [tb.page_pool.alloc_page() for _ in range(full_subs + 1)]
        for s_i in range(full_subs):
            pid = new_staging[s_i]
            t0 = s_i * p_size
            t1 = t0 + p_size
            tb.page_pool.z_pages[:, pid, :p_size].copy_(ckpt.z_tail_slice[:, t0:t1])
            tb.page_pool.y_pages[:, pid, :p_size].copy_(ckpt.y_tail_slice[:, t0:t1])
        if rem > 0:
            pid = new_staging[full_subs]
            t0 = full_subs * p_size
            tb.page_pool.z_pages[:, pid, :rem].copy_(ckpt.z_tail_slice[:, t0:pos])
            tb.page_pool.y_pages[:, pid, :rem].copy_(ckpt.y_tail_slice[:, t0:pos])

        meta.assigned_pages = list(ckpt.committed_pids) + new_staging
        meta.last_known_committed = ckpt.num_committed_pages
        tb.page_pool.num_committed_pages[slot] = ckpt.num_committed_pages
        tb.page_pool.chunk_pos[slot] = pos
        tb.page_pool.shadow_committed_pages[slot] = ckpt.shadow_committed_pages
        tb.page_pool.shadow_chunk_pos[slot] = ckpt.shadow_chunk_pos

        # 3) Restore 5-tap Conv1D history & eta tables
        tb.page_pool.t_hist[:, slot].copy_(ckpt.t_hist)
        tb.page_pool.slot_eta_table[slot].copy_(ckpt.slot_eta_row)
        if ckpt.slot_eta_by_layer_rows is not None:
            tables = tb._ensure_slot_eta_by_layer()
            for l, row in enumerate(ckpt.slot_eta_by_layer_rows):
                tables[l][slot].copy_(row)
        elif tb._slot_eta_by_layer is not None:
            for l in range(tb.num_ttt_layers):
                tb._slot_eta_by_layer[l][slot].copy_(ckpt.slot_eta_row)
        if ckpt.custom_eta_flag:
            tb._custom_eta_slots[slot] = True
            tb._use_slot_eta = True
        else:
            tb._custom_eta_slots.pop(slot, None)
        if ckpt.base_etas_shared is not None:
            tb._slot_base_etas_shared[slot] = list(ckpt.base_etas_shared)
        else:
            tb._slot_base_etas_shared.pop(slot, None)
        if ckpt.base_etas_by_layer is not None:
            tb._slot_base_etas_by_layer[slot] = [list(r) for r in ckpt.base_etas_by_layer]
        else:
            tb._slot_base_etas_by_layer.pop(slot, None)

        tb._sync_slot_page_table(meta)
        tb.ensure_staging_capacity_from_shadow([req_id], lookahead=2)

    @torch.no_grad()
    def attach_shared_prefix(
        self,
        prefix_key: Tuple[Any, ...],
        prefix_ids: torch.Tensor,
        *,
        owner_req_id: int = 0,
        force_materialize_anchor: bool = True,
        detach_owner: bool = False,
    ) -> Dict[str, Any]:
        """Prefill a shared prefix ONCE into `prefix_k/v` + shared TTT state.

        When `detach_owner=True` (used by `ContinuousBatchingDriver` for lazy/eager
        shared prefixes), the dummy prefix owner NEVER occupies a `k_suffix/v_suffix`
        slot or an active user `max_batch_size` slot after prefill: its KV lives solely
        in `prefix_k/v`, its materialized anchor / Dual pages / CoW shared anchor are
        pinned independently, and its temporary slot is immediately returned to `_free_slots`.
        Defaults to `detach_owner=False` to preserve backward compatibility for direct
        callers that keep `owner_req_id` registered for subsequent `decode_step`/`fork_request`.
        """
        if self.shared_kv_cache is None:
            self.register_shared_prefix_cache()
        assert self.shared_kv_cache is not None
        key = tuple(prefix_key)
        ids = prefix_ids.unsqueeze(0).to(self.device) if prefix_ids.ndim == 1 else prefix_ids.to(self.device)
        S = int(ids.shape[1])

        eff_detach = bool(detach_owner) and (
            self.backend_name not in ("official_seq", "official_seq_bf16")
        )

        # Idempotent return if this prefix key is already attached
        if key in self._attached_prefix_meta and self.shared_kv_cache.has_prefix(key):
            self.shared_kv_cache.touch_prefix(key)
            cached = dict(self._attached_prefix_meta[key])
            if eff_detach:
                self._detached_owner_to_prefix[owner_req_id] = key
            cached["owner_req_id"] = owner_req_id
            return cached

        if self.shared_kv_cache.max_cached_prefixes is not None:
            self.evict_excess_lru_prefixes(reserve_slots=1)

        slot = self._register_temp_prefix_owner(owner_req_id)
        logits = self.prefill(
            ids,
            req_id=owner_req_id,
            prefix_key=key,
            force_materialize_anchor=force_materialize_anchor,
            _use_static_kv_staging=True,
        )
        kv_slot = 0 if self.kv_cache.single_slot_staging else slot
        kp = self.kv_cache.k_cache[:, kv_slot : kv_slot + 1, :, :S, :].clone()
        vp = self.kv_cache.v_cache[:, kv_slot : kv_slot + 1, :, :S, :].clone()
        self.shared_kv_cache.register_prefix(key, kp, vp)

        resolved_anchor_id: int = 0
        if self.backend_name == "dualpage":
            aid, _ = self.ttt_backend.anchor_pool.lookup_longest_prefix(key)
            resolved_anchor_id = int(aid)
            if eff_detach:
                if (
                    aid != 0
                    and key not in self._pinned_prefix_anchors
                    and self.shared_kv_cache.max_cached_prefixes is None
                ):
                    self.ttt_backend.anchor_pool.acquire(aid)
                    self._pinned_prefix_anchors[key] = aid
                pos = int(self.ttt_backend.page_pool.shadow_chunk_pos[slot])
                prev_ckpt = self._detached_dual_prefixes.pop(key, None)
                if prev_ckpt is not None:
                    self.ttt_backend.release_rollback_checkpoint(prev_ckpt)
                if aid == 0 or pos > 0:
                    self._detached_dual_prefixes[key] = self.ttt_backend.capture_rollback_checkpoint(
                        owner_req_id
                    )
                self.ttt_backend.free_request(owner_req_id)
                self.kv_cache.reset_slot(slot)
                self._detached_owner_to_prefix[owner_req_id] = key
            else:
                self.shared_kv_cache.bind_slot_prefix(slot, key)
                self.kv_cache.seq_lens[slot] = S
        elif self.backend_name in ("cow_rw_ttt_bf16", "cow_pllm_fp32"):
            cid = self.ttt_backend._req_cow_id[owner_req_id]
            if self.backend_name == "cow_rw_ttt_bf16" or cid != 0:
                shared_cid = self.ttt_backend.register_shared_anchor(
                    key, [t.clone() for t in self.ttt_backend._cow_slots[cid].tensors]
                )
                if shared_cid != cid:
                    self.ttt_backend.rebind_request_anchor(owner_req_id, shared_cid)
                resolved_anchor_id = int(shared_cid)
            else:
                resolved_anchor_id = 0
            if eff_detach:
                pos = int(self.ttt_backend.get_chunk_pos(owner_req_id))
                if pos > 0:
                    self._detached_cow_prefix_tails[key] = (
                        pos,
                        self.ttt_backend.z_tail[:, slot, :pos].clone(),
                        self.ttt_backend.t_tail[:, slot, :pos].clone(),
                    )
                else:
                    self._detached_cow_prefix_tails.pop(key, None)
                self.ttt_backend.free_request(owner_req_id)
                self.kv_cache.reset_slot(slot)
                self._detached_owner_to_prefix[owner_req_id] = key
            else:
                self.shared_kv_cache.bind_slot_prefix(slot, key)
                self.kv_cache.seq_lens[slot] = S
        elif self.backend_name in ("pllm_fp32", "rw_ttt_bf16"):
            if eff_detach:
                pos = int(self.ttt_backend.chunk_pos[slot].item())
                pool_t = (
                    self.ttt_backend.delta_pool
                    if self.backend_name == "pllm_fp32"
                    else self.ttt_backend.w_pool
                )
                entry_d: Dict[str, Any] = {
                    "weight": pool_t[:, slot].clone(),
                    "chunk_pos": pos,
                    "z_tail": self.ttt_backend.z_tail[:, slot, :pos].clone() if pos > 0 else None,
                    "t_tail": self.ttt_backend.t_tail[:, slot, :pos].clone() if pos > 0 else None,
                }
                if getattr(self.ttt_backend, "row_norm_sq", None) is not None:
                    entry_d["row_norm_sq"] = self.ttt_backend.row_norm_sq[:, slot].clone()
                self._detached_dense_prefixes[key] = entry_d
                self.ttt_backend.free_request(owner_req_id)
                self.kv_cache.reset_slot(slot)
                self._detached_owner_to_prefix[owner_req_id] = key
            else:
                self.shared_kv_cache.bind_slot_prefix(slot, key)
                self.kv_cache.seq_lens[slot] = S
        elif self.backend_name == "static_qwen3":
            if eff_detach:
                self.ttt_backend.free_request(owner_req_id)
                self.kv_cache.reset_slot(slot)
                self._detached_owner_to_prefix[owner_req_id] = key
            else:
                self.shared_kv_cache.bind_slot_prefix(slot, key)
                self.kv_cache.seq_lens[slot] = S
        else:
            self.shared_kv_cache.bind_slot_prefix(slot, key)
            self.kv_cache.seq_lens[slot] = S

        res = {
            "prefix_key": key,
            "prefix_len": S,
            "owner_req_id": owner_req_id,
            "logits": logits,
            "detached": eff_detach,
            "anchor_id": resolved_anchor_id,
        }
        self._attached_prefix_meta[key] = dict(res)
        return res

    def register_request(
        self,
        req_id: int,
        *,
        prefix_key: Optional[Tuple[Any, ...]] = None,
        anchor_id: Optional[int] = None,
        reserve_pages: int = 2,
    ) -> int:
        key = tuple(prefix_key) if prefix_key is not None else None
        if self.backend_name == "dualpage":
            if key is not None and key in self._detached_dual_prefixes and anchor_id is None:
                slot = self.ttt_backend.register_request(req_id, reserve_pages=1)
                self._bind_detached_dual_prefix_to_req(req_id, self._detached_dual_prefixes[key])
            else:
                slot = self.ttt_backend.register_request(
                    req_id, prefix_key=key, anchor_id=anchor_id, reserve_pages=reserve_pages
                )
            self._pllm_shadow_pos[slot] = int(self.ttt_backend.page_pool.shadow_chunk_pos[slot])
        elif self.backend_name in ("cow_pllm_fp32", "cow_rw_ttt_bf16"):
            slot = self.ttt_backend.register_request(
                req_id, prefix_key=key, anchor_id=anchor_id
            )
            if key is not None and key in self._detached_cow_prefix_tails and anchor_id is None:
                pos, z_sl, t_sl = self._detached_cow_prefix_tails[key]
                if pos > 0 and z_sl is not None and t_sl is not None:
                    self.ttt_backend.z_tail[:, slot, :pos].copy_(z_sl)
                    self.ttt_backend.t_tail[:, slot, :pos].copy_(t_sl)
                self.ttt_backend.chunk_pos[slot] = pos
                self.ttt_backend.shadow_chunk_pos[slot] = pos
            self._pllm_shadow_pos[slot] = int(self.ttt_backend.shadow_chunk_pos[slot])
        elif self.backend_name in ("pllm_fp32", "rw_ttt_bf16"):
            slot = self.ttt_backend.register_request(req_id)
            if key is not None and key in self._detached_dense_prefixes:
                d_ent = self._detached_dense_prefixes[key]
                pool_t = (
                    self.ttt_backend.delta_pool
                    if self.backend_name == "pllm_fp32"
                    else self.ttt_backend.w_pool
                )
                pool_t[:, slot].copy_(d_ent["weight"])
                pos = int(d_ent["chunk_pos"])
                self.ttt_backend.chunk_pos[slot] = pos
                if pos > 0 and d_ent["z_tail"] is not None and d_ent["t_tail"] is not None:
                    self.ttt_backend.z_tail[:, slot, :pos].copy_(d_ent["z_tail"])
                    self.ttt_backend.t_tail[:, slot, :pos].copy_(d_ent["t_tail"])
                if "row_norm_sq" in d_ent and getattr(self.ttt_backend, "row_norm_sq", None) is not None:
                    self.ttt_backend.row_norm_sq[:, slot].copy_(d_ent["row_norm_sq"])
                self._pllm_shadow_pos[slot] = pos
            else:
                self._pllm_shadow_pos[slot] = 0
        elif self.backend_name in ("official_seq", "official_seq_bf16"):
            slot = self._seq_free_slots.pop()
            self._seq_req_slots[req_id] = slot
            for ref in self.ttt_backend:
                ref.register_request(req_id)
        else:
            slot = self.ttt_backend.register_request(req_id)

        self.kv_cache.reset_slot(slot)
        if self.shared_kv_cache is not None:
            if key is not None and self.shared_kv_cache.has_prefix(key):
                self.shared_kv_cache.bind_slot_prefix(slot, key)
                self.kv_cache.seq_lens[slot] = self.shared_kv_cache.prefix_len_map[key]
            else:
                self.shared_kv_cache.bind_slot_prefix(slot, None)
                self.kv_cache.seq_lens[slot] = 0
        return slot

    def free_request(self, req_id: int) -> None:
        self._select_ttt_docs.pop(req_id, None)
        self._chunked_prefill_buf.pop(req_id, None)
        self.release_rollback_checkpoint(req_id)
        if req_id in self._detached_owner_to_prefix:
            key = self._detached_owner_to_prefix.pop(req_id, None)
            if key is not None and key not in self._detached_owner_to_prefix.values():
                if self.backend_name == "dualpage":
                    prev_ckpt = self._detached_dual_prefixes.pop(key, None)
                    if prev_ckpt is not None:
                        self.ttt_backend.release_rollback_checkpoint(prev_ckpt)
                    pinned_aid = self._pinned_prefix_anchors.pop(key, None)
                    if pinned_aid is not None:
                        self.ttt_backend.anchor_pool.release(pinned_aid)
                    self.ttt_backend.poll_deferred_frees()
                self._detached_cow_prefix_tails.pop(key, None)
                self._detached_dense_prefixes.pop(key, None)
                self._attached_prefix_meta.pop(key, None)
            return
        if self.backend_name in ("official_seq", "official_seq_bf16"):
            slot = self._seq_req_slots.pop(req_id, None)
            for ref in self.ttt_backend:
                ref.free_request(req_id)
            if slot is not None:
                self._pllm_shadow_pos.pop(slot, None)
                self.kv_cache.reset_slot(slot)
                if self.shared_kv_cache is not None:
                    self.shared_kv_cache.reset_slot(slot)
                self._seq_free_slots.append(slot)
        else:
            slot = self.ttt_backend.get_slot_id(req_id)
            self._pllm_shadow_pos.pop(slot, None)
            self.kv_cache.reset_slot(slot)
            if self.shared_kv_cache is not None:
                self.shared_kv_cache.reset_slot(slot)
            self.ttt_backend.free_request(req_id)
        if self.shared_kv_cache is not None:
            self.evict_excess_lru_prefixes(reserve_slots=0)
            self.shared_kv_cache.poll_deferred_frees()

    def fork_request(self, src_id: int, dst_id: int) -> int:
        if src_id in self._detached_owner_to_prefix:
            key = self._detached_owner_to_prefix[src_id]
            dst_slot = self.register_request(dst_id, prefix_key=key)
            if self.backend_name == "dualpage":
                self.ttt_backend._round1plus["forks"] += 1
            elif hasattr(self.ttt_backend, "_forks"):
                self.ttt_backend._forks += 1
            return dst_slot

        src_slot = self._get_slot(src_id)
        if self.backend_name in ("official_seq", "official_seq_bf16"):
            dst_slot = self._seq_free_slots.pop()
            self._seq_req_slots[dst_id] = dst_slot
            for ref in self.ttt_backend:
                ref.fork_request(src_id, dst_id)
        else:
            dst_slot = self.ttt_backend.fork_request(src_id, dst_id)
            if self.backend_name == "dualpage":
                self._pllm_shadow_pos[dst_slot] = int(
                    self.ttt_backend.page_pool.shadow_chunk_pos[dst_slot]
                )
            elif self.backend_name in ("cow_pllm_fp32", "cow_rw_ttt_bf16"):
                self._pllm_shadow_pos[dst_slot] = int(
                    self.ttt_backend.shadow_chunk_pos[dst_slot]
                )
            elif self.backend_name in ("pllm_fp32", "rw_ttt_bf16"):
                self._pllm_shadow_pos[dst_slot] = int(
                    self.ttt_backend.chunk_pos[dst_slot].item()
                )

        if self.shared_kv_cache is not None and (
            self.shared_kv_cache.slot_active.get(src_slot, False)
            or self.shared_kv_cache.slot_prefix_key.get(src_slot) is not None
        ):
            self.shared_kv_cache.copy_slot(src_slot, dst_slot)
            self.kv_cache.seq_lens[dst_slot] = (
                self.shared_kv_cache.prefix_lens[dst_slot] + self.shared_kv_cache.suffix_lens[dst_slot]
            )
        else:
            self.kv_cache.copy_slot(src_slot, dst_slot)
        return dst_slot

    def _attention_prefill(
        self,
        layer: nn.Module,
        layer_idx: int,
        hidden: torch.Tensor,
        slot_id: int,
        start_pos: int,
        *,
        use_static_kv_staging: bool = False,
    ) -> torch.Tensor:
        """Exact Qwen3Attention prefill with ZERO `[1, 1, S, L_p+S]` boolean mask allocation.

        Uses Kernel 5 (`flash_prefill_multiprefix_2pass`, tiled by `Q_tile=512` for long
        suffixes) on `SharedPrefixKVCache` (and non-zero-start `StaticKVCache`) so peak
        attention activation memory remains `< 0.25 GiB`.
        """
        attn = layer.self_attn
        B, S, _ = hidden.shape
        q = attn.q_norm(attn.q_proj(hidden).view(B, S, -1, self.config.head_dim)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(hidden).view(B, S, -1, self.config.head_dim)).transpose(1, 2)
        v = attn.v_proj(hidden).view(B, S, -1, self.config.head_dim).transpose(1, 2)

        cos = self.cos_table[start_pos : start_pos + S][None, None, :, :]
        sin = self.sin_table[start_pos : start_pos + S][None, None, :, :]
        q, k = _apply_rope_single_step(q, k, cos, sin)

        use_shared_kv = (
            not use_static_kv_staging
            and self.shared_kv_cache is not None
            and (
                self.shared_kv_cache.slot_active.get(slot_id, False)
                or self.shared_kv_cache.slot_prefix_key.get(slot_id) is not None
            )
        )
        q_tile = 512
        if use_shared_kv and self.shared_kv_cache is not None:
            skv = self.shared_kv_cache
            s_start = int(skv.suffix_lens[slot_id].item())
            if s_start + S > skv.max_suffix_len:
                raise ValueError(
                    f"Suffix length {s_start + S} exceeds SharedPrefixKVCache max_suffix_len={skv.max_suffix_len}"
                )
            skv.k_suffix[layer_idx, slot_id, :, s_start : s_start + S, :].copy_(k[0])
            skv.v_suffix[layer_idx, slot_id, :, s_start : s_start + S, :].copy_(v[0])
            ks_layer = skv.k_suffix[layer_idx]
            vs_layer = skv.v_suffix[layer_idx]
            if S <= q_tile:
                attn_out = flash_prefill_multiprefix_2pass(
                    q=q,
                    k_suffix=ks_layer,
                    v_suffix=vs_layer,
                    slot_id_dev=slot_id,
                    suffix_len_before_dev=s_start,
                    valid_s_dev=S,
                    prefix_k_ptrs_layer=skv.prefix_k_ptrs[layer_idx],
                    prefix_v_ptrs_layer=skv.prefix_v_ptrs[layer_idx],
                    prefix_lens_dev=skv.prefix_lens_dev,
                    slot_prefix_idx=skv.slot_prefix_idx,
                    fallback_prefix_k=skv.fallback_prefix_k[layer_idx],
                    fallback_prefix_v=skv.fallback_prefix_v[layer_idx],
                )
            else:
                attn_out = torch.empty_like(q)
                for q0 in range(0, S, q_tile):
                    q1 = min(S, q0 + q_tile)
                    tile_out = flash_prefill_multiprefix_2pass(
                        q=q[:, :, q0:q1, :],
                        k_suffix=ks_layer,
                        v_suffix=vs_layer,
                        slot_id_dev=slot_id,
                        suffix_len_before_dev=s_start + q0,
                        valid_s_dev=q1 - q0,
                        prefix_k_ptrs_layer=skv.prefix_k_ptrs[layer_idx],
                        prefix_v_ptrs_layer=skv.prefix_v_ptrs[layer_idx],
                        prefix_lens_dev=skv.prefix_lens_dev,
                        slot_prefix_idx=skv.slot_prefix_idx,
                        fallback_prefix_k=skv.fallback_prefix_k[layer_idx],
                        fallback_prefix_v=skv.fallback_prefix_v[layer_idx],
                    )
                    attn_out[:, :, q0:q1, :].copy_(tile_out)
        else:
            k_all, v_all = self.kv_cache.update_prefill(layer_idx, slot_id, k, v, start_pos)
            if start_pos == 0:
                attn_out = _sdpa_gqa(q, k_all, v_all, attn_mask=None, is_causal=True)
            else:
                kv_slot = 0 if self.kv_cache.single_slot_staging else slot_id
                kc_layer = self.kv_cache.k_cache[layer_idx]
                vc_layer = self.kv_cache.v_cache[layer_idx]
                if S <= q_tile:
                    attn_out = flash_prefill_multiprefix_2pass(
                        q=q,
                        k_suffix=kc_layer,
                        v_suffix=vc_layer,
                        slot_id_dev=kv_slot,
                        suffix_len_before_dev=start_pos,
                        valid_s_dev=S,
                    )
                else:
                    attn_out = torch.empty_like(q)
                    for q0 in range(0, S, q_tile):
                        q1 = min(S, q0 + q_tile)
                        tile_out = flash_prefill_multiprefix_2pass(
                            q=q[:, :, q0:q1, :],
                            k_suffix=kc_layer,
                            v_suffix=vc_layer,
                            slot_id_dev=kv_slot,
                            suffix_len_before_dev=start_pos + q0,
                            valid_s_dev=q1 - q0,
                        )
                        attn_out[:, :, q0:q1, :].copy_(tile_out)

        attn_out = attn_out.transpose(1, 2).reshape(B, S, -1).contiguous()
        return attn.o_proj(attn_out)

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
        use_shared_kv: bool = False,
        suffix_pos_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """100% zero-host-sync Qwen3Attention decode step (StaticKV or Multi-Prefix Kernel 3+4)."""
        attn = layer.self_attn
        B = hidden.shape[0]
        q = attn.q_norm(attn.q_proj(hidden).view(B, 1, -1, self.config.head_dim)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(hidden).view(B, 1, -1, self.config.head_dim)).transpose(1, 2)
        v = attn.v_proj(hidden).view(B, 1, -1, self.config.head_dim).transpose(1, 2)

        pos_l = pos_ids.to(torch.long).clamp(max=self.max_kv_len - 1)
        cos = self.cos_table.index_select(0, pos_l)[:, None, None, :]
        sin = self.sin_table.index_select(0, pos_l)[:, None, None, :]
        q, k = _apply_rope_single_step(q, k, cos, sin)

        if use_shared_kv and self.shared_kv_cache is not None and suffix_pos_ids is not None:
            attn_out = self.shared_kv_cache.decode_attention(
                layer_idx,
                q,
                slot_ids,
                suffix_pos_ids,
                k,
                v,
                prefix_key=None,
                contiguous_slots=False,
                use_stored_suffix_lens=True,
            )
        else:
            k_all, v_all, attn_mask = self.kv_cache.update_decode_static(
                layer_idx,
                slot_ids,
                pos_ids,
                k,
                v,
                contiguous_slots=contiguous_slots,
                fixed_kv_len=fixed_kv_len,
            )
            attn_out = _sdpa_gqa(q, k_all, v_all, attn_mask=attn_mask, is_causal=False)
        attn_out = attn_out.transpose(1, 2).reshape(B, -1).contiguous()
        return attn.o_proj(attn_out)

    @torch.no_grad()
    def prefill(
        self,
        input_ids: torch.Tensor,
        req_id: int = 0,
        *,
        prefix_key: Optional[Tuple[Any, ...]] = None,
        force_materialize_anchor: bool = False,
        force_dual: bool = False,
        return_hidden_pre_norm: bool = False,
        _use_static_kv_staging: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Single-pass exact prefill `[S]` or `[1, S]` for `req_id`. Returns logits `[1, vocab]`."""
        if force_dual and force_materialize_anchor:
            raise ValueError("force_dual and force_materialize_anchor cannot both be True")
        if input_ids.ndim == 1:
            ids = input_ids.unsqueeze(0).to(self.device)
        else:
            ids = input_ids.to(self.device)
        if ids.shape[0] != 1:
            raise ValueError(f"prefill expects batch size 1, got {tuple(ids.shape)}")

        slot_id = self._get_slot(req_id)
        use_shared_kv = (
            not _use_static_kv_staging
            and self.shared_kv_cache is not None
            and (
                self.shared_kv_cache.slot_active.get(slot_id, False)
                or self.shared_kv_cache.slot_prefix_key.get(slot_id) is not None
            )
        )
        if use_shared_kv and self.shared_kv_cache is not None:
            p_len = int(self.shared_kv_cache.prefix_lens[slot_id].item())
            s_len = int(self.shared_kv_cache.suffix_lens[slot_id].item())
            start_pos = p_len + s_len
        else:
            start_pos = int(self.kv_cache.seq_lens[slot_id].item())
        S = ids.shape[1]

        input_embeds = self.model.model.embed_tokens(ids)
        hidden = input_embeds

        dp_z_chunks: List[List[torch.Tensor]] = [[] for _ in range(self.config.num_ttt_layers)]
        dp_y_chunks: List[List[torch.Tensor]] = [[] for _ in range(self.config.num_ttt_layers)]
        dp_eta_chunks: List[List[float]] = [[] for _ in range(self.config.num_ttt_layers)]
        dp_z_tails: List[torch.Tensor] = []
        dp_t_tails: List[torch.Tensor] = []

        stage_dual_cpu = (
            self.backend_name == "dualpage"
            and self.device.type == "cuda"
            and S >= 32768
            and not force_materialize_anchor
            and (force_dual or not self.config.should_materialize_at_prefill((S // self.config.chunk_size) * self.config.chunk_size))
        )
        mlp_tile = 4096

        for layer_idx, layer in enumerate(self.model.model.layers):
            residual = hidden
            normed = layer.input_layernorm(hidden)
            attn_out = self._attention_prefill(
                layer,
                layer_idx,
                normed,
                slot_id,
                start_pos,
                use_static_kv_staging=_use_static_kv_staging,
            )
            hidden = residual + attn_out

            residual = hidden
            x = layer.post_attention_layernorm(hidden)
            if layer_idx in self.ttt_layer_to_idx:
                t_idx = self.ttt_layer_to_idx[layer_idx]
                mlp = layer.mlp
                if S > 8192:
                    z = torch.empty((S, self.config.d_ff), device=x.device, dtype=x.dtype)
                    for s0 in range(0, S, mlp_tile):
                        s1 = min(S, s0 + mlp_tile)
                        xb = x[:, s0:s1, :]
                        z[s0:s1].copy_((F.silu(mlp.gate_proj(xb)) * mlp.up_proj(xb)).squeeze(0))
                else:
                    z = (F.silu(mlp.gate_proj(x)) * mlp.up_proj(x)).squeeze(0)
                target = (
                    x.squeeze(0)
                    if self.config.ttt_target == "hidden_states"
                    else input_embeds.squeeze(0)
                )

                if self.backend_name == "static_qwen3":
                    mlp_out = torch.matmul(z, self.ttt_backend.w_down_0[t_idx].T)
                elif self.backend_name in ("official_seq", "official_seq_bf16"):
                    mlp_out = self.ttt_backend[t_idx].forward_sequence(z, target, req_id=req_id)
                elif self.backend_name in ("pllm_fp32", "cow_pllm_fp32", "rw_ttt_bf16", "cow_rw_ttt_bf16"):
                    mlp_out = self.ttt_backend.prefill_single_layer(
                        t_idx,
                        req_id,
                        z,
                        target,
                        update_chunk_pos=(t_idx == self.config.num_ttt_layers - 1),
                    )
                else:
                    mlp_out, zc_l, yc_l, ec_l, z_tail_l, t_tail_l = (
                        self._prefill_dualpage_single_layer(t_idx, req_id, z, target)
                    )
                    if stage_dual_cpu:
                        dp_z_chunks[t_idx] = [t.detach().cpu() for t in zc_l]
                        dp_y_chunks[t_idx] = [t.detach().cpu() for t in yc_l]
                    else:
                        dp_z_chunks[t_idx] = zc_l
                        dp_y_chunks[t_idx] = yc_l
                    dp_eta_chunks[t_idx] = ec_l
                    dp_z_tails.append(z_tail_l)
                    dp_t_tails.append(t_tail_l)

                hidden = residual + mlp_out.unsqueeze(0)
                del z, mlp_out
            else:
                if S > 8192:
                    mlp_out_full = torch.empty_like(x)
                    for s0 in range(0, S, mlp_tile):
                        s1 = min(S, s0 + mlp_tile)
                        mlp_out_full[:, s0:s1, :].copy_(layer.mlp(x[:, s0:s1, :]))
                    hidden = residual + mlp_out_full
                    del mlp_out_full
                else:
                    hidden = residual + layer.mlp(x)

        if self.backend_name == "dualpage":
            self.ttt_backend.commit_prefilled_chunks(
                req_id=req_id,
                z_chunks_all=dp_z_chunks,
                y_chunks_all=dp_y_chunks,
                eta_all=dp_eta_chunks,
                z_tail_by_layer=dp_z_tails,
                t_tail_by_layer=dp_t_tails,
                total_tokens=S,
                prefix_key=prefix_key,
                force_materialize_anchor=force_materialize_anchor,
                force_dual=force_dual,
            )
            self._pllm_shadow_pos[slot_id] = int(
                self.ttt_backend.page_pool.shadow_chunk_pos[slot_id]
            )
        elif self.backend_name in ("cow_pllm_fp32", "cow_rw_ttt_bf16"):
            self._pllm_shadow_pos[slot_id] = int(self.ttt_backend.shadow_chunk_pos[slot_id])
        elif self.backend_name in ("pllm_fp32", "rw_ttt_bf16"):
            self._pllm_shadow_pos[slot_id] = int(self.ttt_backend.chunk_pos[slot_id].item())

        if use_shared_kv and self.shared_kv_cache is not None:
            self.shared_kv_cache.suffix_lens[slot_id] = s_len + S
        self.kv_cache.seq_lens[slot_id] = start_pos + S
        last_hidden = self.model.model.norm(hidden[:, -1:, :])
        logits = self.model.lm_head(last_hidden).squeeze(1)
        if return_hidden_pre_norm:
            return logits, hidden[0].detach()
        return logits

    def _commit_non_cow_prefill_chunk(
        self,
        req_id: int,
        slot_id: int,
        z_chunks_by_layer: Sequence[torch.Tensor],
        t_chunks_by_layer: Sequence[torch.Tensor],
    ) -> None:
        """Commit one completed `chunk_size` chunk for legacy non-CoW `pllm_fp32` / `rw_ttt_bf16`."""
        tb = self.ttt_backend
        for l in range(self.config.num_ttt_layers):
            z_c = z_chunks_by_layer[l].to(self.device, self.dtype)
            t_c = t_chunks_by_layer[l].to(self.device, self.dtype)
            d_raw, eta_eff = _compute_chunk_delta_and_eta(
                z_c, t_c, tb.conv_w[l], tb.proj_w[l], self.config
            )
            if self.backend_name == "pllm_fp32":
                tb.delta_pool[l, slot_id].add_(eta_eff * d_raw)
                tb._update_row_norm_sq_slot(l, slot_id)
            else:
                tb.w_pool[l, slot_id].add_((eta_eff * d_raw).to(self.dtype))
                if getattr(tb, "init_norm", None) is not None:
                    tb.w_pool[l, slot_id].copy_(
                        _apply_row_norm_preserve_w(tb.w_pool[l, slot_id], tb.init_norm[l])
                    )
        tb.chunk_pos[slot_id] = 0
        self._pllm_shadow_pos[slot_id] = 0

    def _stage_non_cow_prefill_tail(
        self,
        slot_id: int,
        z_tails_by_layer: Sequence[torch.Tensor],
        t_tails_by_layer: Sequence[torch.Tensor],
    ) -> None:
        """Stage a partial `< chunk_size` tail for legacy non-CoW `pllm_fp32` / `rw_ttt_bf16`."""
        tb = self.ttt_backend
        rem = int(z_tails_by_layer[0].shape[0]) if z_tails_by_layer else 0
        if rem > 0:
            for l in range(self.config.num_ttt_layers):
                tb.z_tail[l, slot_id, :rem].copy_(z_tails_by_layer[l].to(self.device, self.dtype))
                if tb.num_y_banks > 1 or l == 0:
                    tb.t_tail[tb._y_bank(l), slot_id, :rem].copy_(
                        t_tails_by_layer[l].to(self.device, self.dtype)
                    )
        tb.chunk_pos[slot_id] = rem
        self._pllm_shadow_pos[slot_id] = rem

    @torch.no_grad()
    def prefill_suffix_chunk(
        self,
        input_ids: torch.Tensor,
        req_id: int = 0,
        *,
        is_final_chunk: bool = True,
        prefix_key: Optional[Tuple[Any, ...]] = None,
        force_materialize_anchor: bool = False,
        force_dual: bool = False,
        use_prefill_cuda_graph: Optional[bool] = None,
    ) -> torch.Tensor:
        """Prefill one suffix chunk with exact parity, ZERO `buf["z"]` recomputation, and S=256 Prefill CG.

        Fixes `#9-B1` & `#12` Guardrails #1/#2:
        - Never recomputes `buf["z"]`; computes TTT readout ONLY on current `z_cur`.
        - Avoids dense FP32 weight materialization (uses `dual_chunk_readout_no_materialize` in Eager,
          and `prefill_primal_block_readout_ptr` + `flash_dual_ttt` inside static `S=256` Prefill CG).
        - Keeps tail chunks (`1 <= S < 256`) inside `S=256` Prefill CG via `valid_s_dev` zero-padding
          with ZERO Eager fallback.
        - Track T1 Dual chunk commit calls `compute_prefill_chunk_factors` (skips `v_c.T @ z_c`).
        """
        if force_dual and force_materialize_anchor:
            raise ValueError("force_dual and force_materialize_anchor cannot both be True")
        ids = input_ids.unsqueeze(0).to(self.device) if input_ids.ndim == 1 else input_ids.to(self.device)
        if ids.shape[0] != 1:
            raise ValueError(f"prefill_suffix_chunk expects batch size 1, got {tuple(ids.shape)}")
        S = int(ids.shape[1])
        if S == 0:
            raise ValueError("prefill_suffix_chunk expects non-empty input_ids")

        if self.backend_name in ("official_seq", "official_seq_bf16"):
            return self.prefill(
                ids,
                req_id=req_id,
                prefix_key=prefix_key,
                force_materialize_anchor=force_materialize_anchor,
                force_dual=force_dual,
            )

        C = self.config.chunk_size
        n_ttt = self.config.num_ttt_layers
        slot_id = self._get_slot(req_id)
        use_shared_kv = (
            self.shared_kv_cache is not None
            and (
                self.shared_kv_cache.slot_active.get(slot_id, False)
                or self.shared_kv_cache.slot_prefix_key.get(slot_id) is not None
            )
        )
        want_prefill_cg = (
            (self._prefill_cg is not None)
            if use_prefill_cuda_graph is None
            else bool(use_prefill_cuda_graph)
        )
        can_prefill_cg = (
            want_prefill_cg
            and (self._prefill_cg is not None)
            and use_shared_kv
            and (self._prefill_cg_s > 0)
        )

        buf = self._chunked_prefill_buf.get(req_id)
        prev_len = int(buf["z"][0].shape[0]) if (buf is not None and buf["z"]) else 0

        # Split strictly at chunk boundaries (and Prefill CG size when enabled) so every sub-call
        # satisfies `prev_len + sub_S <= C` and reads one uniform pre-chunk TTT state.
        max_sub = max(1, C - prev_len)
        if can_prefill_cg:
            max_sub = min(max_sub, self._prefill_cg_s)
        if S > max_sub:
            pos = 0
            cur_prev = prev_len
            logits_out: Optional[torch.Tensor] = None
            while pos < S:
                step_cap = max(1, C - cur_prev)
                if can_prefill_cg:
                    step_cap = min(step_cap, self._prefill_cg_s)
                step_s = min(S - pos, step_cap)
                sub_final = bool(is_final_chunk and (pos + step_s == S))
                logits_out = self.prefill_suffix_chunk(
                    ids[:, pos : pos + step_s],
                    req_id=req_id,
                    is_final_chunk=sub_final,
                    prefix_key=prefix_key if sub_final else None,
                    force_materialize_anchor=force_materialize_anchor if sub_final else False,
                    force_dual=force_dual,
                    use_prefill_cuda_graph=use_prefill_cuda_graph,
                )
                pos += step_s
                cur_prev = (cur_prev + step_s) % C
            assert logits_out is not None
            return logits_out

        if can_prefill_cg:
            assert self.shared_kv_cache is not None
            assert self._prefill_cg is not None
            assert self._prefill_cg_input_ids is not None
            assert self._prefill_cg_slot_id_dev is not None
            assert self._prefill_cg_suffix_len_before_dev is not None
            assert self._prefill_cg_valid_s_dev is not None
            assert self._prefill_cg_z_out is not None
            assert self._prefill_cg_t_out is not None
            assert self._prefill_cg_logits is not None

            # Zero-pad 1 <= S < prefill_cg_s inside the static Prefill CUDA Graph (#12 #1)
            self._prefill_cg_input_ids[0, :S].copy_(ids[0], non_blocking=True)
            if S < self._prefill_cg_s:
                self._prefill_cg_input_ids[0, S:].zero_()
            self._prefill_cg_slot_id_dev.fill_(slot_id)
            self._prefill_cg_suffix_len_before_dev.copy_(
                self.shared_kv_cache.suffix_lens[slot_id : slot_id + 1], non_blocking=True
            )
            self._prefill_cg_valid_s_dev.fill_(S)

            self._prefill_cg.replay()
            self._prefill_cg_replays += 1

            z_cur_by_layer = [self._prefill_cg_z_out[t_idx, :S].clone() for t_idx in range(n_ttt)]
            t_cur_by_layer = [self._prefill_cg_t_out[t_idx, :S].clone() for t_idx in range(n_ttt)]
            logits = self._prefill_cg_logits.clone()
        else:
            if want_prefill_cg:
                self._prefill_cg_eager_fallbacks += 1
            if use_shared_kv and self.shared_kv_cache is not None:
                p_len = int(self.shared_kv_cache.prefix_lens[slot_id].item())
                s_len = int(self.shared_kv_cache.suffix_lens[slot_id].item())
                start_pos = p_len + s_len
            else:
                s_len = 0
                start_pos = int(self.kv_cache.seq_lens[slot_id].item())

            input_embeds = self.model.model.embed_tokens(ids)
            hidden = input_embeds
            z_cur_by_layer = [
                torch.empty((0, self.config.d_ff), device=self.device, dtype=self.dtype)
            ] * n_ttt
            t_cur_by_layer = [
                torch.empty((0, self.config.d_model), device=self.device, dtype=self.dtype)
            ] * n_ttt

            for layer_idx, layer in enumerate(self.model.model.layers):
                residual = hidden
                normed = layer.input_layernorm(hidden)
                attn_out = self._attention_prefill(layer, layer_idx, normed, slot_id, start_pos)
                hidden = residual + attn_out

                residual = hidden
                x = layer.post_attention_layernorm(hidden)
                if layer_idx in self.ttt_layer_to_idx:
                    t_idx = self.ttt_layer_to_idx[layer_idx]
                    mlp = layer.mlp
                    z_cur = (F.silu(mlp.gate_proj(x)) * mlp.up_proj(x)).squeeze(0)
                    t_cur = (
                        x.squeeze(0)
                        if self.config.ttt_target == "hidden_states"
                        else input_embeds.squeeze(0)
                    )
                    z_cur_by_layer[t_idx] = z_cur
                    t_cur_by_layer[t_idx] = t_cur

                    # Readout ONLY on current z_cur (NEVER recompute buf["z"]; zero dense FP32 weight materialization)
                    if self.backend_name == "static_qwen3":
                        mlp_out = torch.matmul(z_cur, self.ttt_backend.w_down_0[t_idx].T)
                    elif self.backend_name == "dualpage":
                        mlp_out = self.ttt_backend.dual_chunk_readout_no_materialize(
                            req_id, t_idx, z_cur
                        )
                    elif self.backend_name in ("cow_pllm_fp32", "cow_rw_ttt_bf16"):
                        mlp_out = self.ttt_backend.prefill_block_readout(t_idx, z_cur, slot_id)
                    elif self.backend_name == "pllm_fp32":
                        mlp_out = self.ttt_backend._readout_single_slot(t_idx, slot_id, z_cur)
                    else:
                        # rw_ttt_bf16
                        mlp_out = torch.matmul(z_cur, self.ttt_backend.w_pool[t_idx, slot_id].T)

                    hidden = residual + mlp_out.unsqueeze(0)
                else:
                    hidden = residual + layer.mlp(x)

            if use_shared_kv and self.shared_kv_cache is not None:
                self.shared_kv_cache.suffix_lens[slot_id] = s_len + S
            self.kv_cache.seq_lens[slot_id] = start_pos + S
            last_hidden = self.model.model.norm(hidden[:, -1:, :])
            logits = self.model.lm_head(last_hidden).squeeze(1)

        # Out-of-graph TTT chunk buffering & full chunk_size boundary commit
        if self.backend_name != "static_qwen3":
            if buf is not None and prev_len > 0:
                z_all = [torch.cat([buf["z"][t_idx], z_cur_by_layer[t_idx]], dim=0) for t_idx in range(n_ttt)]
                t_all = [torch.cat([buf["t"][t_idx], t_cur_by_layer[t_idx]], dim=0) for t_idx in range(n_ttt)]
            else:
                z_all = z_cur_by_layer
                t_all = t_cur_by_layer

            total_len = prev_len + S
            if total_len == C:
                if self.backend_name == "dualpage":
                    dp_z_chunks: List[List[torch.Tensor]] = []
                    dp_y_chunks: List[List[torch.Tensor]] = []
                    dp_eta_chunks: List[List[float]] = []
                    empty_z_tails: List[torch.Tensor] = []
                    empty_t_tails: List[torch.Tensor] = []
                    for t_idx in range(n_ttt):
                        y_c, eta_c = self.ttt_backend.compute_prefill_chunk_factors(
                            t_idx, z_all[t_idx], t_all[t_idx]
                        )
                        dp_z_chunks.append([z_all[t_idx]])
                        dp_y_chunks.append([y_c])
                        dp_eta_chunks.append([eta_c])
                        empty_z_tails.append(z_all[t_idx].new_empty((0, self.config.d_ff)))
                        empty_t_tails.append(t_all[t_idx].new_empty((0, self.config.d_model)))
                    self.ttt_backend.commit_prefilled_chunks(
                        req_id=req_id,
                        z_chunks_all=dp_z_chunks,
                        y_chunks_all=dp_y_chunks,
                        eta_all=dp_eta_chunks,
                        z_tail_by_layer=empty_z_tails,
                        t_tail_by_layer=empty_t_tails,
                        total_tokens=C,
                        prefix_key=prefix_key if is_final_chunk else None,
                        force_materialize_anchor=force_materialize_anchor if is_final_chunk else False,
                        force_dual=force_dual,
                    )
                    self._pllm_shadow_pos[slot_id] = int(
                        self.ttt_backend.page_pool.shadow_chunk_pos[slot_id]
                    )
                elif self.backend_name in ("cow_pllm_fp32", "cow_rw_ttt_bf16"):
                    self.ttt_backend.commit_prefill_chunk(req_id, z_all, t_all)
                    self.ttt_backend.chunk_pos[slot_id] = 0
                    self.ttt_backend.shadow_chunk_pos[slot_id] = 0
                    self._pllm_shadow_pos[slot_id] = 0
                else:
                    self._commit_non_cow_prefill_chunk(req_id, slot_id, z_all, t_all)
                self._chunked_prefill_buf.pop(req_id, None)
            elif is_final_chunk:
                if self.backend_name == "dualpage":
                    self.ttt_backend.commit_prefilled_chunks(
                        req_id=req_id,
                        z_chunks_all=[[] for _ in range(n_ttt)],
                        y_chunks_all=[[] for _ in range(n_ttt)],
                        eta_all=[[] for _ in range(n_ttt)],
                        z_tail_by_layer=z_all,
                        t_tail_by_layer=t_all,
                        total_tokens=total_len,
                        prefix_key=prefix_key,
                        force_materialize_anchor=force_materialize_anchor,
                        force_dual=force_dual,
                    )
                    self._pllm_shadow_pos[slot_id] = int(
                        self.ttt_backend.page_pool.shadow_chunk_pos[slot_id]
                    )
                elif self.backend_name in ("cow_pllm_fp32", "cow_rw_ttt_bf16"):
                    self.ttt_backend.stage_prefill_tail(req_id, z_all, t_all)
                    self._pllm_shadow_pos[slot_id] = total_len
                else:
                    self._stage_non_cow_prefill_tail(slot_id, z_all, t_all)
                self._chunked_prefill_buf.pop(req_id, None)
            else:
                self._chunked_prefill_buf[req_id] = {
                    "z": [t.detach() for t in z_all],
                    "t": [t.detach() for t in t_all],
                }
        else:
            self._chunked_prefill_buf.pop(req_id, None)

        return logits

    @torch.no_grad()
    def prefill_shared_doc_for_select_ttt(
        self,
        doc_ids: torch.Tensor,
        doc_req_id: int = 0,
        *,
        lse_chunk_size: int = 256,
    ) -> Dict[str, Any]:
        """Prefill a shared document ONCE and compute blockwise FP32 LSE for Select-TTT."""
        self.register_request(doc_req_id)
        logits, h_pre = self.prefill(
            doc_ids,
            req_id=doc_req_id,
            force_dual=True,
            return_hidden_pre_norm=True,
        )
        normed_h, doc_lse = compute_doc_lse_and_normed_h(
            self.model, h_pre, chunk_size=lse_chunk_size
        )
        info = {
            "doc_req_id": doc_req_id,
            "normed_h": normed_h,
            "doc_lse": doc_lse,
            "logits": logits,
            "doc_len": int(h_pre.shape[0]),
        }
        self._select_ttt_docs[doc_req_id] = info
        return info

    @torch.no_grad()
    def attach_select_ttt_query(
        self,
        doc_req_id: int,
        query_req_id: int,
        query_token_ids: Union[torch.Tensor, Sequence[int]],
        *,
        temperature: float = 1.0,
        rho: float = 0.1,
        pool_strategy: str = "top_k_mean",
        top_k_chunks: Optional[int] = None,
        max_cap: Optional[float] = None,
        renormalize: bool = True,
    ) -> Dict[str, Any]:
        """Attach a distinct query to a shared Dual-mode document via Select-TTT multipliers."""
        doc = self._select_ttt_docs.get(doc_req_id)
        if doc is None:
            raise KeyError(f"Unknown Select-TTT doc_req_id={doc_req_id}")
        scores = score_chunks_for_query(
            normed_h=doc["normed_h"],
            doc_lse=doc["doc_lse"],
            lm_head_weight=self.model.lm_head.weight,
            lm_head_bias=getattr(self.model.lm_head, "bias", None),
            query_token_ids=query_token_ids,
            chunk_size=self.config.chunk_size,
            rho=rho,
            pool_strategy=pool_strategy,
        )
        resolved_top_k = (
            self.config.select_ttt_top_k_chunks if top_k_chunks is None else top_k_chunks
        )
        mults, eff_etas = compute_select_ttt_multipliers(
            chunk_scores=scores,
            temperature=temperature,
            top_k_chunks=resolved_top_k,
            ttt_lr=self.config.ttt_lr,
            max_cap=max_cap,
            renormalize=renormalize,
        )
        if self.backend_name != "dualpage":
            raise RuntimeError(
                f"attach_select_ttt_query shares physical Dual pages and requires backend='dualpage', "
                f"got {self.backend_name!r}"
            )
        slots = self.ttt_backend.set_shared_dual_chain(
            src_req_id=doc_req_id,
            dst_req_ids=[query_req_id],
            chunk_etas_by_req={query_req_id: eff_etas},
        )
        q_slot = slots[query_req_id]
        doc_slot = self._get_slot(doc_req_id)
        if self.shared_kv_cache is not None and (
            self.shared_kv_cache.slot_active.get(doc_slot, False)
            or self.shared_kv_cache.slot_prefix_key.get(doc_slot) is not None
        ):
            self.shared_kv_cache.copy_slot(doc_slot, q_slot)
            self.kv_cache.seq_lens[q_slot] = self.kv_cache.seq_lens[doc_slot]
        else:
            self.kv_cache.copy_slot(doc_slot, q_slot)
        return {
            "slot_id": q_slot,
            "chunk_scores": scores,
            "multipliers": mults,
            "effective_etas": eff_etas,
        }

    def _prefill_dualpage_single_layer(
        self,
        t_idx: int,
        req_id: int,
        z_seq: torch.Tensor,
        t_seq: torch.Tensor,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor], List[float], torch.Tensor, torch.Tensor]:
        """Single-pass direct-Dual prefill with ZERO dense FP32 weight reconstruction and ZERO `.item()` syncs.

        Computes exact read-old-within-chunk outputs via `dual_chunk_readout_no_materialize` plus
        tiled direct Dual contractions `(z_blk @ Z_p^T * eta_p) @ Y_p @ proj_w`, and computes chunk
        factors via `compute_prefill_chunk_factors` (skipping `v_c.T @ z_c` on Track T1, `#9-B1`).
        """
        tb = self.ttt_backend
        C = self.config.chunk_size
        S = int(z_seq.shape[0])
        num_full = S // C
        rem = S % C
        pw = tb.proj_w[t_idx]
        pw_fp32 = tb.proj_w_fp32[t_idx]
        use_decay = bool(tb._use_decay)
        gamma = float(tb._decay_gamma)
        tile_t = 128

        outs: List[torch.Tensor] = []
        z_chunks: List[torch.Tensor] = []
        y_chunks: List[torch.Tensor] = []
        eta_chunks: List[float] = []

        def _eval_block(z_blk: torch.Tensor) -> torch.Tensor:
            out_f32 = tb.dual_chunk_readout_no_materialize(req_id, t_idx, z_blk).float()
            n_new = len(z_chunks)
            if use_decay and n_new > 0:
                out_f32 = out_f32 * (gamma ** n_new)
            if n_new > 0:
                u_f32 = torch.zeros(
                    (z_blk.shape[0], self.config.d_model),
                    device=self.device,
                    dtype=torch.float32,
                )
                zb_f = z_blk.to(device=self.device, dtype=torch.float32)
                for p_idx in range(n_new):
                    ep = float(eta_chunks[p_idx]) * (
                        (gamma ** (n_new - 1 - p_idx)) if use_decay else 1.0
                    )
                    if ep == 0.0:
                        continue
                    zp = z_chunks[p_idx]
                    yp = y_chunks[p_idx]
                    c_len = int(zp.shape[0])
                    for t0 in range(0, c_len, tile_t):
                        t1 = min(c_len, t0 + tile_t)
                        scores = torch.matmul(zb_f, zp[t0:t1].float().T) * ep
                        u_f32.add_(torch.matmul(scores, yp[t0:t1].float()))
                if pw is not None:
                    if pw_fp32 is not None:
                        dual_f32 = torch.matmul(u_f32, pw_fp32)
                    else:
                        dual_f32 = torch.matmul(u_f32.to(pw.dtype), pw).float()
                else:
                    dual_f32 = u_f32
                out_f32 = out_f32 + dual_f32
            return out_f32.to(self.dtype)

        for c_idx in range(num_full):
            s0, s1 = c_idx * C, (c_idx + 1) * C
            z_c = z_seq[s0:s1]
            t_c = t_seq[s0:s1]
            outs.append(_eval_block(z_c))
            y_c, eta_eff = tb.compute_prefill_chunk_factors(t_idx, z_c, t_c)
            z_chunks.append(z_c)
            y_chunks.append(y_c)
            eta_chunks.append(float(eta_eff))

        if rem > 0:
            z_tail = z_seq[num_full * C :]
            t_tail = t_seq[num_full * C :]
            outs.append(_eval_block(z_tail))
        else:
            z_tail = z_seq.new_empty((0, self.config.d_ff))
            t_tail = t_seq.new_empty((0, self.config.d_model))

        out_cat = torch.cat(outs, dim=0) if outs else z_seq.new_empty((0, self.config.d_model))
        return out_cat, z_chunks, y_chunks, eta_chunks, z_tail, t_tail

    def _decode_forward_core(
        self,
        token_ids: torch.Tensor,
        slot_ids: torch.Tensor,
        *,
        single_anchor_id: Optional[int] = None,
        multi_anchor_graph_safe: bool = False,
        single_cow_cid: Optional[int] = None,
        use_cow_ptr_table: Optional[bool] = None,
        contiguous_slots: bool = False,
        fixed_kv_len: Optional[int] = None,
        use_shared_kv: Optional[bool] = None,
        shared_prefix_key: Optional[Tuple[Any, ...]] = None,
        shared_prefix_groups: Optional[Sequence[Tuple[Tuple[Any, ...], torch.Tensor]]] = None,
        in_cuda_graph: bool = False,
        boundary_commit_in_graph: bool = False,
        req_ids_for_seq: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        """Core single-step decode forward across all layers (zero host sync when graph-safe)."""
        is_capturing = bool(in_cuda_graph) or (
            self.device.type == "cuda"
            and torch.cuda.is_available()
            and torch.cuda.is_current_stream_capturing()
        )
        do_profile = bool(self._profile_breakdown and not is_capturing)
        prof_is_cuda = bool(do_profile and self.device.type == "cuda" and torch.cuda.is_available())
        prof_evs: Optional[List[torch.cuda.Event]] = None
        prof_cpu_ts: Optional[List[float]] = None
        prof_buckets: Optional[List[str]] = None
        prof_idx = 0
        wall_t0 = 0.0

        if do_profile:
            prof_buckets = []
            if prof_is_cuda:
                prof_evs = self._ensure_breakdown_events()
                torch.cuda.synchronize(self.device)
                wall_t0 = time.perf_counter()
                prof_evs[0].record()
                prof_idx = 1
            else:
                wall_t0 = time.perf_counter()
                prof_cpu_ts = [wall_t0]

        def _mark_region(bucket_key: str) -> None:
            nonlocal prof_idx
            assert prof_buckets is not None
            prof_buckets.append(bucket_key)
            if prof_is_cuda:
                assert prof_evs is not None
                prof_evs[prof_idx].record()
                prof_idx += 1
            else:
                assert prof_cpu_ts is not None
                prof_cpu_ts.append(time.perf_counter())

        slots_l = slot_ids.to(torch.long)
        if use_shared_kv is not None:
            eff_use_shared_kv = bool(use_shared_kv) and (self.shared_kv_cache is not None)
        else:
            eff_use_shared_kv = (self.shared_kv_cache is not None) and (
                shared_prefix_key is not None
                or shared_prefix_groups is not None
                or self.kv_cache.single_slot_staging
            )

        if eff_use_shared_kv and self.shared_kv_cache is not None:
            suffix_pos_ids = self.shared_kv_cache.suffix_lens.index_select(0, slots_l)
            prefix_pos_ids = self.shared_kv_cache.prefix_lens.index_select(0, slots_l)
            pos_ids = prefix_pos_ids + suffix_pos_ids
        else:
            suffix_pos_ids = None
            pos_ids = self.kv_cache.seq_lens.index_select(0, slots_l)

        input_embeds = self.model.model.embed_tokens(token_ids)
        hidden = input_embeds
        if do_profile:
            _mark_region("embed_norm_lmhead_ms")

        for layer_idx, layer in enumerate(self.model.model.layers):
            residual = hidden
            normed = layer.input_layernorm(hidden)
            if do_profile:
                _mark_region("embed_norm_lmhead_ms")

            attn_out = self._attention_decode_static(
                layer,
                layer_idx,
                normed,
                slot_ids,
                pos_ids,
                contiguous_slots=contiguous_slots,
                fixed_kv_len=fixed_kv_len,
                use_shared_kv=eff_use_shared_kv,
                suffix_pos_ids=suffix_pos_ids,
            )
            hidden = residual + attn_out
            if do_profile:
                _mark_region("attention_ms")

            residual = hidden
            x = layer.post_attention_layernorm(hidden)
            if do_profile:
                _mark_region("embed_norm_lmhead_ms")

            if layer_idx in self.ttt_layer_to_idx:
                t_idx = self.ttt_layer_to_idx[layer_idx]
                mlp = layer.mlp
                z = F.silu(mlp.gate_proj(x)) * mlp.up_proj(x)
                target = x if self.config.ttt_target == "hidden_states" else input_embeds

                if self.backend_name == "dualpage":
                    split_hook = (lambda: _mark_region("base_mlp_ms")) if do_profile else None
                    mlp_out = self.ttt_backend.decode_layer_step(
                        layer_idx=t_idx,
                        z_batch=z,
                        t_batch=target,
                        slot_ids=slot_ids,
                        single_anchor_id=single_anchor_id,
                        multi_anchor_graph_safe=multi_anchor_graph_safe,
                        advance_state=False,
                        breakdown_split_hook=split_hook,
                    )
                    hidden = residual + mlp_out
                    if do_profile:
                        _mark_region("flash_dual_ttt_ms")
                elif self.backend_name in ("cow_pllm_fp32", "cow_rw_ttt_bf16"):
                    mlp_out = self.ttt_backend.decode_layer_step(
                        layer_idx=t_idx,
                        z_batch=z,
                        t_batch=target,
                        slot_ids=slot_ids,
                        cow_groups=(
                            self._graph_cow_groups
                            if (
                                in_cuda_graph
                                and use_cow_ptr_table is not True
                                and single_cow_cid is None
                            )
                            else None
                        ),
                        single_cid=single_cow_cid,
                        use_ptr_table=use_cow_ptr_table,
                    )
                    hidden = residual + mlp_out
                    if do_profile:
                        _mark_region("base_mlp_ms")
                elif self.backend_name == "pllm_fp32":
                    mlp_out = self.ttt_backend.decode_layer_step(
                        layer_idx=t_idx,
                        z_batch=z,
                        t_batch=target,
                        slot_ids=slot_ids,
                    )
                    hidden = residual + mlp_out
                    if do_profile:
                        _mark_region("base_mlp_ms")
                elif self.backend_name == "rw_ttt_bf16":
                    mlp_out = self.ttt_backend.decode_layer_step(
                        layer_idx=t_idx,
                        z_batch=z,
                        t_batch=target,
                        slot_ids=slot_ids,
                        contiguous_slots=contiguous_slots,
                    )
                    hidden = residual + mlp_out
                    if do_profile:
                        _mark_region("base_mlp_ms")
                elif self.backend_name in ("official_seq", "official_seq_bf16"):
                    assert req_ids_for_seq is not None
                    mlp_out = self.ttt_backend[t_idx].decode_batch(
                        z, target, list(req_ids_for_seq)
                    )
                    hidden = residual + mlp_out
                    if do_profile:
                        _mark_region("base_mlp_ms")
                else:
                    mlp_out = self.ttt_backend.decode_layer_step(
                        layer_idx=t_idx, z_batch=z, t_batch=target, slot_ids=slot_ids
                    )
                    hidden = residual + mlp_out
                    if do_profile:
                        _mark_region("base_mlp_ms")
            else:
                hidden = residual + layer.mlp(x)
                if do_profile:
                    _mark_region("base_mlp_ms")

        if eff_use_shared_kv and self.shared_kv_cache is not None and suffix_pos_ids is not None:
            self.shared_kv_cache.suffix_lens[slots_l] = suffix_pos_ids + 1
        self.kv_cache.seq_lens[slots_l] = pos_ids + 1
        if self.backend_name in ("pllm_fp32", "dualpage"):
            self.ttt_backend.finish_decode_step(
                slot_ids,
                in_cuda_graph=in_cuda_graph,
                boundary_commit_in_graph=boundary_commit_in_graph,
            )
        elif self.backend_name not in ("official_seq", "official_seq_bf16"):
            self.ttt_backend.finish_decode_step(slot_ids, in_cuda_graph=in_cuda_graph)
        if do_profile:
            _mark_region("flash_dual_ttt_ms")

        normed_final = self.model.model.norm(hidden)
        logits = self.model.lm_head(normed_final)
        if do_profile:
            _mark_region("embed_norm_lmhead_ms")
            assert prof_buckets is not None
            gpu_step_ms = 0.0
            if prof_is_cuda:
                assert prof_evs is not None
                torch.cuda.synchronize(self.device)
                wall_step_ms = max(0.0, (time.perf_counter() - wall_t0) * 1000.0)
                for k, b_key in enumerate(prof_buckets):
                    dt_ms = max(0.0, float(prof_evs[k].elapsed_time(prof_evs[k + 1])))
                    self._breakdown_sums_ms[b_key] += dt_ms
                    gpu_step_ms += dt_ms
            else:
                assert prof_cpu_ts is not None
                wall_step_ms = max(0.0, (prof_cpu_ts[-1] - wall_t0) * 1000.0)
                for k, b_key in enumerate(prof_buckets):
                    dt_ms = max(0.0, (prof_cpu_ts[k + 1] - prof_cpu_ts[k]) * 1000.0)
                    self._breakdown_sums_ms[b_key] += dt_ms
                    gpu_step_ms += dt_ms
            self._breakdown_sums_ms["gpu_total_ms"] += gpu_step_ms
            self._breakdown_sums_ms["wall_total_ms"] += wall_step_ms
            self._breakdown_steps += 1
        return logits

    def _prefill_chunk_graph_core(self) -> torch.Tensor:
        """Static S=256 chunked prefill forward inside CUDA Graph (100% zero host sync).

        Implements `#12` Guardrails #1 & #2:
        - `scatter_prefill_suffix_kv` + Kernel 5 `flash_prefill_multiprefix_2pass` with
          device scalar `valid_s_dev: int32[1]` (keeps tail chunks `1 <= S < 256` inside CG).
        - Tensor Core block GEMM via `prefill_primal_block_readout_ptr` / `prefill_block_readout`
          + `flash_dual_ttt` across all `S_cg` tokens (no 256-way SIMT GEMV).
        - Computes `lm_head` only on token `valid_s_dev - 1` and updates `suffix_lens` /
          `seq_lens` on device by `valid_s_dev`.
        """
        assert self.shared_kv_cache is not None
        assert self._prefill_cg_input_ids is not None
        assert self._prefill_cg_slot_id_dev is not None
        assert self._prefill_cg_suffix_len_before_dev is not None
        assert self._prefill_cg_valid_s_dev is not None
        assert self._prefill_cg_pos_offsets is not None
        assert self._prefill_cg_z_out is not None
        assert self._prefill_cg_t_out is not None

        skv = self.shared_kv_cache
        S_cg = self._prefill_cg_s
        slot_id_dev = self._prefill_cg_slot_id_dev
        suf_before_dev = self._prefill_cg_suffix_len_before_dev
        valid_s_dev = self._prefill_cg_valid_s_dev
        slot_l = slot_id_dev.to(torch.long)

        pref_len_l = skv.prefix_lens.index_select(0, slot_l).to(torch.long)
        start_pos_l = pref_len_l + suf_before_dev.to(torch.long)
        pos_ids = (start_pos_l + self._prefill_cg_pos_offsets).clamp(max=self.max_kv_len - 1)
        cos = self.cos_table.index_select(0, pos_ids)[None, None, :, :]
        sin = self.sin_table.index_select(0, pos_ids)[None, None, :, :]

        input_embeds = self.model.model.embed_tokens(self._prefill_cg_input_ids)
        hidden = input_embeds

        slot_ids_s = (
            slot_id_dev.expand(S_cg).contiguous()
            if self.backend_name == "dualpage"
            else None
        )

        for layer_idx, layer in enumerate(self.model.model.layers):
            residual = hidden
            normed = layer.input_layernorm(hidden)
            attn = layer.self_attn
            q = attn.q_norm(attn.q_proj(normed).view(1, S_cg, -1, self.config.head_dim)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(normed).view(1, S_cg, -1, self.config.head_dim)).transpose(1, 2)
            v = attn.v_proj(normed).view(1, S_cg, -1, self.config.head_dim).transpose(1, 2)
            q, k = _apply_rope_single_step(q, k, cos, sin)

            scatter_prefill_suffix_kv(
                k,
                v,
                skv.k_suffix[layer_idx],
                skv.v_suffix[layer_idx],
                slot_id_dev,
                suf_before_dev,
                valid_s_dev,
            )
            attn_out = flash_prefill_multiprefix_2pass(
                q=q,
                k_suffix=skv.k_suffix[layer_idx],
                v_suffix=skv.v_suffix[layer_idx],
                slot_id_dev=slot_id_dev,
                suffix_len_before_dev=suf_before_dev,
                valid_s_dev=valid_s_dev,
                prefix_k_ptrs_layer=skv.prefix_k_ptrs[layer_idx],
                prefix_v_ptrs_layer=skv.prefix_v_ptrs[layer_idx],
                prefix_lens_dev=skv.prefix_lens_dev,
                slot_prefix_idx=skv.slot_prefix_idx,
                fallback_prefix_k=skv.fallback_prefix_k[layer_idx],
                fallback_prefix_v=skv.fallback_prefix_v[layer_idx],
            )
            attn_out = attn_out.transpose(1, 2).reshape(1, S_cg, -1).contiguous()
            hidden = residual + attn.o_proj(attn_out)

            residual = hidden
            x = layer.post_attention_layernorm(hidden)
            if layer_idx in self.ttt_layer_to_idx:
                t_idx = self.ttt_layer_to_idx[layer_idx]
                mlp = layer.mlp
                z_cur = (F.silu(mlp.gate_proj(x)) * mlp.up_proj(x)).squeeze(0)
                t_cur = (
                    x.squeeze(0)
                    if self.config.ttt_target == "hidden_states"
                    else input_embeds.squeeze(0)
                )
                self._prefill_cg_z_out[t_idx].copy_(z_cur)
                self._prefill_cg_t_out[t_idx].copy_(t_cur)

                if self.backend_name == "static_qwen3":
                    mlp_out = torch.matmul(z_cur, self.ttt_backend.w_down_0[t_idx].T)
                elif self.backend_name == "dualpage":
                    tb = self.ttt_backend
                    primal_f32 = tb.prefill_primal_block_readout_ptr(
                        t_idx, z_cur, slot_id_dev
                    )
                    if tb._use_decay:
                        m_chunks_dev = torch.div(
                            tb.page_pool.num_committed_pages.index_select(0, slot_l),
                            tb.page_pool.subpages_per_chunk,
                            rounding_mode="floor",
                        ).to(torch.float32)
                        primal_f32 = primal_f32 * torch.pow(tb._decay_gamma, m_chunks_dev)

                    y_bank = tb.page_pool.y_bank_idx(t_idx)
                    assert slot_ids_s is not None
                    u_f32 = flash_dual_ttt(
                        z=z_cur,
                        z_pages=tb.page_pool.z_pages[t_idx],
                        y_pages=tb.page_pool.y_pages[y_bank],
                        eta_pages=tb.page_pool.eta_pages[t_idx],
                        page_table=tb.page_pool.page_table,
                        num_committed_pages=tb.page_pool.num_committed_pages,
                        slot_ids=slot_ids_s,
                        slot_eta_table=tb._slot_eta_table_for_layer(t_idx),
                        subpages_per_chunk=tb.page_pool.subpages_per_chunk,
                        split_t=self._prefill_cg_dual_split_t,
                        block_t=self.config.block_t,
                        block_k=self.config.block_k,
                        block_v=self.config.block_v,
                        partial_buf=self._prefill_cg_dual_partial,
                        out_buf=self._prefill_cg_dual_out,
                        out_dtype=torch.float32,
                    )
                    pw = tb.proj_w[t_idx]
                    if pw is not None:
                        pw_fp32 = tb.proj_w_fp32[t_idx]
                        if pw_fp32 is not None:
                            dual_f32 = torch.matmul(u_f32, pw_fp32)
                        else:
                            dual_f32 = torch.matmul(u_f32.to(pw.dtype), pw).float()
                    else:
                        dual_f32 = u_f32
                    mlp_out = (primal_f32 + dual_f32).to(self.dtype)
                elif self.backend_name in ("cow_pllm_fp32", "cow_rw_ttt_bf16"):
                    mlp_out = self.ttt_backend.prefill_block_readout(t_idx, z_cur, slot_id_dev)
                elif self.backend_name == "pllm_fp32":
                    base_out = torch.matmul(z_cur, self.ttt_backend.w_down_0[t_idx].T).float()
                    delta_l = self.ttt_backend.delta_pool[t_idx].index_select(0, slot_l).squeeze(0)
                    mlp_out = (base_out + torch.matmul(z_cur.float(), delta_l.T)).to(self.dtype)
                else:
                    w_l = self.ttt_backend.w_pool[t_idx].index_select(0, slot_l).squeeze(0)
                    mlp_out = torch.matmul(z_cur, w_l.T)

                hidden = residual + mlp_out.unsqueeze(0)
            else:
                hidden = residual + layer.mlp(x)

        new_suf = suf_before_dev + valid_s_dev
        skv.suffix_lens.index_copy_(0, slot_l, new_suf)
        new_seq = skv.prefix_lens.index_select(0, slot_l) + new_suf
        self.kv_cache.seq_lens.index_copy_(0, slot_l, new_seq)

        last_idx = (valid_s_dev.to(torch.long) - 1).clamp(min=0, max=S_cg - 1)
        last_hidden = self.model.model.norm(hidden.index_select(1, last_idx))
        return self.model.lm_head(last_hidden).squeeze(1)

    def _ensure_cg_pool_handle(self) -> Any:
        if self._cg_pool_handle is None:
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(self.device)
                torch.cuda.empty_cache()
            self._cg_pool_handle = torch.cuda.graph_pool_handle()
        return self._cg_pool_handle

    def _begin_cg_capture_mem_delta(self) -> Tuple[int, int]:
        """Snapshot CUDA reserved/allocated bytes immediately before a single graph capture."""
        if self.device.type != "cuda" or not torch.cuda.is_available():
            return (0, 0)
        torch.cuda.synchronize(self.device)
        return (
            int(torch.cuda.memory_reserved(self.device)),
            int(torch.cuda.memory_allocated(self.device)),
        )

    def _record_cg_capture_mem_delta(self, before: Tuple[int, int]) -> int:
        """Accumulate ONLY the net GPU memory delta added by this single capture.

        Avoids attributing intervening lazy prefix mounts to `cg_graph_pool_vram_gib`.
        """
        if self.device.type != "cuda" or not torch.cuda.is_available():
            return 0
        before_res, before_alloc = before
        after_res = int(torch.cuda.memory_reserved(self.device))
        after_alloc = int(torch.cuda.memory_allocated(self.device))
        delta = max(0, after_res - before_res, after_alloc - before_alloc)
        self._cg_graph_pool_bytes += delta
        return delta

    def _backend_supports_pad_slot(self) -> bool:
        return self.backend_name in (
            "dualpage",
            "cow_pllm_fp32",
            "cow_rw_ttt_bf16",
            "static_qwen3",
        )

    def _snapshot_mutable_state_for_capture(
        self,
        slots: Sequence[int],
        *,
        warmup_iters: int = 3,
        capture_boundary_graph: bool = True,
    ) -> Dict[str, Any]:
        """Save mutable runtime state before CUDA Graph warmup/capture with ZERO GPU temp alloc."""
        snap: Dict[str, Any] = {"seq_lens": self.kv_cache.seq_lens.clone()}
        if self.shared_kv_cache is not None:
            snap["suffix_lens"] = self.shared_kv_cache.suffix_lens.clone()
        if self.backend_name == "dualpage":
            pp = self.ttt_backend.page_pool
            snap["chunk_pos"] = pp.chunk_pos.clone()
            snap["num_committed_pages"] = pp.num_committed_pages.clone()
            snap["t_hist"] = pp.t_hist.clone()
            snap["eta_pages"] = pp.eta_pages.clone()
            return snap

        if self.backend_name in ("pllm_fp32", "rw_ttt_bf16", "cow_pllm_fp32", "cow_rw_ttt_bf16"):
            chunk_pos = self.ttt_backend.chunk_pos
            snap["chunk_pos"] = chunk_pos.clone()
            if self.backend_name in ("pllm_fp32", "rw_ttt_bf16"):
                max_pos = max((int(chunk_pos[int(sl)].item()) for sl in slots), default=0)
                can_hit_boundary = (max_pos + warmup_iters + 2) >= self.config.chunk_size
                needs_weight_snap = can_hit_boundary and (
                    capture_boundary_graph or self.backend_name == "rw_ttt_bf16"
                )
                if needs_weight_snap:
                    pool = (
                        self.ttt_backend.delta_pool
                        if self.backend_name == "pllm_fp32"
                        else self.ttt_backend.w_pool
                    )
                    n_l, _, d_m, d_f = pool.shape
                    cpu_buf = torch.empty((n_l, len(slots), d_m, d_f), dtype=pool.dtype, device="cpu")
                    for l in range(n_l):
                        for i, sl in enumerate(slots):
                            cpu_buf[l, i].copy_(pool[l, int(sl)])
                    snap["weight_pool_cpu"] = cpu_buf

            z_tail = self.ttt_backend.z_tail
            t_tail = self.ttt_backend.t_tail
            n_zl, _, c_len, d_f = z_tail.shape
            n_tl, _, _, d_m = t_tail.shape
            z_cpu = torch.empty((n_zl, len(slots), c_len, d_f), dtype=z_tail.dtype, device="cpu")
            t_cpu = torch.empty((n_tl, len(slots), c_len, d_m), dtype=t_tail.dtype, device="cpu")
            for l in range(n_zl):
                for i, sl in enumerate(slots):
                    z_cpu[l, i].copy_(z_tail[l, int(sl)])
            for l in range(n_tl):
                for i, sl in enumerate(slots):
                    t_cpu[l, i].copy_(t_tail[l, int(sl)])
            snap["z_tail_cpu"] = z_cpu
            snap["t_tail_cpu"] = t_cpu
        return snap

    def _restore_mutable_state_after_capture(
        self, snap: Dict[str, Any], slots: Sequence[int]
    ) -> None:
        """Restore exact pre-capture state with ZERO temporary GPU allocations."""
        self.kv_cache.seq_lens.copy_(snap["seq_lens"])
        if self.shared_kv_cache is not None and "suffix_lens" in snap:
            self.shared_kv_cache.suffix_lens.copy_(snap["suffix_lens"])
        if self.backend_name == "dualpage":
            pp = self.ttt_backend.page_pool
            pp.chunk_pos.copy_(snap["chunk_pos"])
            pp.num_committed_pages.copy_(snap["num_committed_pages"])
            pp.t_hist.copy_(snap["t_hist"])
            pp.eta_pages.copy_(snap["eta_pages"])
        elif self.backend_name in ("pllm_fp32", "rw_ttt_bf16", "cow_pllm_fp32", "cow_rw_ttt_bf16"):
            self.ttt_backend.chunk_pos.copy_(snap["chunk_pos"])
            if "weight_pool_cpu" in snap:
                pool = (
                    self.ttt_backend.delta_pool
                    if self.backend_name == "pllm_fp32"
                    else self.ttt_backend.w_pool
                )
                cpu_buf = snap["weight_pool_cpu"]
                for l in range(pool.shape[0]):
                    for i, sl in enumerate(slots):
                        pool[l, int(sl)].copy_(cpu_buf[l, i])
            z_cpu = snap["z_tail_cpu"]
            t_cpu = snap["t_tail_cpu"]
            for l in range(self.ttt_backend.z_tail.shape[0]):
                for i, sl in enumerate(slots):
                    self.ttt_backend.z_tail[l, int(sl)].copy_(z_cpu[l, i])
            for l in range(self.ttt_backend.t_tail.shape[0]):
                for i, sl in enumerate(slots):
                    self.ttt_backend.t_tail[l, int(sl)].copy_(t_cpu[l, i])

    def sync_cuda_graph_shadow_pos(self) -> None:
        """Refresh host shadow chunk positions from device for bound CUDA Graph slots."""
        if not self._graph_bound_slots:
            return
        if self.backend_name == "dualpage":
            cp = self.ttt_backend.page_pool.chunk_pos
        elif self.backend_name in ("pllm_fp32", "cow_pllm_fp32", "cow_rw_ttt_bf16"):
            cp = self.ttt_backend.chunk_pos
        else:
            return
        self._pllm_shadow_pos = {
            int(sl): int(cp[int(sl)].item()) for sl in self._graph_bound_slots
        }

    def _resolve_shared_prefix_key(self, slots: Sequence[int]) -> Optional[Tuple[Any, ...]]:
        if self.shared_kv_cache is None:
            return None
        keys = {self.shared_kv_cache.slot_prefix_key.get(int(s)) for s in slots}
        if len(keys) == 1:
            return next(iter(keys))
        return None

    def _is_pinned_shared_anchor(self, anchor_id: int) -> bool:
        """Return True iff `anchor_id` is base `0` or a pinned/shared prefix anchor (never evictable private)."""
        if anchor_id == 0:
            return True
        if self.shared_kv_cache is not None and self.shared_kv_cache.max_cached_prefixes is not None:
            return False
        if self.backend_name == "dualpage":
            try:
                entry = self.ttt_backend.anchor_pool.get(anchor_id)
                return bool(entry.prefix_key)
            except KeyError:
                return False
        if self.backend_name in ("cow_pllm_fp32", "cow_rw_ttt_bf16"):
            entry = self.ttt_backend._cow_slots.get(anchor_id)
            return bool(entry is not None and entry.is_shared_anchor)
        return False

    def _get_anchor_data_ptrs(self, anchor_id: int) -> Optional[Tuple[int, ...]]:
        if self.backend_name == "dualpage":
            try:
                entry = self.ttt_backend.anchor_pool.get(anchor_id)
                return tuple(int(t.data_ptr()) for t in entry.layer_tensors)
            except KeyError:
                return None
        if self.backend_name in ("cow_pllm_fp32", "cow_rw_ttt_bf16"):
            entry = self.ttt_backend._cow_slots.get(anchor_id)
            if entry is None:
                return None
            return tuple(int(t.data_ptr()) for t in entry.tensors)
        return None

    @torch.no_grad()
    def capture_single_anchor_bucket_graph(
        self,
        bucket_size: int,
        anchor_id: int,
        *,
        warmup_iters: int = 2,
        capture_boundary_graph: bool = True,
        use_shared_kv: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Capture a cuBLAS shared-anchor fastpath CUDA Graph for `(bucket_size, anchor_id)` sharing `_cg_pool_handle`."""
        if self.device.type != "cuda":
            raise RuntimeError("capture_single_anchor_bucket_graph requires a CUDA device")
        b_size = int(bucket_size)
        aid = int(anchor_id)
        if b_size < 1:
            raise ValueError(f"bucket_size must be >= 1, got {b_size}")
        if not self._backend_supports_pad_slot():
            raise RuntimeError(
                f"Single-anchor bucket graph unsupported for backend={self.backend_name!r}"
            )
        ptrs = self._get_anchor_data_ptrs(aid)
        if ptrs is None:
            raise KeyError(f"Anchor {aid} not found in {self.backend_name}")

        eff_use_shared = (
            (self.shared_kv_cache is not None) if use_shared_kv is None else bool(use_shared_kv)
        )
        if eff_use_shared:
            assert self.shared_kv_cache is not None
            self.shared_kv_cache.ensure_decode_scratch(b_size, self.config.num_attention_heads)
        else:
            self.kv_cache.ensure_pad_slot()

        pool_handle = self._ensure_cg_pool_handle()
        mem_before = self._begin_cg_capture_mem_delta()
        t0 = time.perf_counter()
        self._reset_pad_slot()

        in_ids = torch.zeros((b_size,), device=self.device, dtype=torch.long)
        sl_ids = torch.full((b_size,), self.pad_slot, device=self.device, dtype=torch.int32)
        is_dp = self.backend_name == "dualpage"
        is_cow = self.backend_name in ("cow_pllm_fp32", "cow_rw_ttt_bf16")
        uses_two_graph = is_dp and self.config.track == "T2"

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(device=self.device))
        with torch.cuda.stream(s):
            for _ in range(max(1, int(warmup_iters))):
                self._reset_pad_slot()
                _ = self._decode_forward_core(
                    in_ids,
                    sl_ids,
                    single_anchor_id=aid if is_dp else None,
                    multi_anchor_graph_safe=False,
                    single_cow_cid=aid if is_cow else None,
                    use_cow_ptr_table=False if is_cow else None,
                    contiguous_slots=False,
                    use_shared_kv=eff_use_shared,
                    in_cuda_graph=True,
                    boundary_commit_in_graph=False,
                )
            if uses_two_graph and capture_boundary_graph:
                self._reset_pad_slot()
                _ = self._decode_forward_core(
                    in_ids,
                    sl_ids,
                    single_anchor_id=aid if is_dp else None,
                    multi_anchor_graph_safe=False,
                    contiguous_slots=False,
                    use_shared_kv=eff_use_shared,
                    in_cuda_graph=True,
                    boundary_commit_in_graph=True,
                )
        torch.cuda.current_stream(device=self.device).wait_stream(s)
        self._reset_pad_slot()

        g_main = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_main, pool=pool_handle):
            logits_main = self._decode_forward_core(
                in_ids,
                sl_ids,
                single_anchor_id=aid if is_dp else None,
                multi_anchor_graph_safe=False,
                single_cow_cid=aid if is_cow else None,
                use_cow_ptr_table=False if is_cow else None,
                contiguous_slots=False,
                use_shared_kv=eff_use_shared,
                in_cuda_graph=True,
                boundary_commit_in_graph=False,
            )
        self._reset_pad_slot()

        g_boundary: Optional[torch.cuda.CUDAGraph] = None
        logits_boundary: Optional[torch.Tensor] = None
        if uses_two_graph and capture_boundary_graph:
            g_boundary = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_boundary, pool=pool_handle):
                logits_boundary = self._decode_forward_core(
                    in_ids,
                    sl_ids,
                    single_anchor_id=aid,
                    multi_anchor_graph_safe=False,
                    contiguous_slots=False,
                    use_shared_kv=eff_use_shared,
                    in_cuda_graph=True,
                    boundary_commit_in_graph=True,
                )
            self._reset_pad_slot()

        torch.cuda.synchronize(self.device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._cg_bucket_capture_ms += elapsed_ms
        self._graph_captures += 1
        self._record_cg_capture_mem_delta(mem_before)

        entry: Dict[str, Any] = {
            "graph": g_main,
            "graph_boundary": g_boundary,
            "input_ids": in_ids,
            "slot_ids": sl_ids,
            "logits": logits_main,
            "logits_boundary": logits_boundary,
            "use_shared_kv": eff_use_shared,
            "anchor_id": aid,
            "anchor_data_ptrs": ptrs,
            "last_slots": None,
        }
        self._single_anchor_bucket_graphs[(b_size, aid)] = entry
        return entry

    @torch.no_grad()
    def capture_prefill_chunk_graph(
        self,
        chunk_size: int = 256,
        *,
        warmup_iters: int = 3,
    ) -> Dict[str, Any]:
        """Capture static `S=256` chunked prefill CUDA Graph sharing `_cg_pool_handle` (`#11` §3.2, `#12` #1/#2).

        Uses device scalar `valid_s_dev: int32[1]` so tail chunks (`1 <= S < chunk_size`) stay
        inside the CUDA Graph via zero-padding with ZERO Eager fallback.
        """
        if self.device.type != "cuda":
            raise RuntimeError("capture_prefill_chunk_graph requires a CUDA device")
        if self.backend_name in ("official_seq", "official_seq_bf16"):
            raise RuntimeError(f"Prefill CUDA Graph is not supported for {self.backend_name}")
        if self.shared_kv_cache is None:
            raise RuntimeError(
                "capture_prefill_chunk_graph requires register_shared_prefix_cache() first."
            )
        S_cg = int(chunk_size)
        if S_cg < 1 or S_cg > self.shared_kv_cache.max_suffix_len:
            raise ValueError(
                f"Prefill CG chunk_size={S_cg} out of valid range [1, {self.shared_kv_cache.max_suffix_len}]"
            )

        pool_handle = self._ensure_cg_pool_handle()
        if self._prefill_cg is not None:
            del self._prefill_cg
            self._prefill_cg = None
        mem_before = self._begin_cg_capture_mem_delta()
        t0 = time.perf_counter()

        use_pad = self._backend_supports_pad_slot()
        cap_slot = self.pad_slot if use_pad else 0
        saved_suf = int(self.shared_kv_cache.suffix_lens[cap_slot].item())
        saved_seq = int(self.kv_cache.seq_lens[cap_slot].item())

        self._prefill_cg_s = S_cg
        self._prefill_cg_input_ids = torch.zeros((1, S_cg), device=self.device, dtype=torch.long)
        self._prefill_cg_slot_id_dev = torch.tensor([cap_slot], device=self.device, dtype=torch.int32)
        self._prefill_cg_suffix_len_before_dev = torch.zeros((1,), device=self.device, dtype=torch.int32)
        self._prefill_cg_valid_s_dev = torch.tensor([S_cg], device=self.device, dtype=torch.int32)
        self._prefill_cg_pos_offsets = torch.arange(S_cg, device=self.device, dtype=torch.long)
        self._prefill_cg_z_out = torch.empty(
            (self.config.num_ttt_layers, S_cg, self.config.d_ff),
            device=self.device,
            dtype=self.dtype,
        )
        self._prefill_cg_t_out = torch.empty(
            (self.config.num_ttt_layers, S_cg, self.config.d_model),
            device=self.device,
            dtype=self.dtype,
        )
        if self.backend_name == "dualpage":
            st = recommended_split_t(S_cg, d_ff=self.config.d_ff, d_model=self.config.d_model)
            self._prefill_cg_dual_split_t = int(st)
            self._prefill_cg_dual_partial = torch.empty(
                (S_cg, self._prefill_cg_dual_split_t, self.config.d_model),
                device=self.device,
                dtype=torch.float32,
            )
            self._prefill_cg_dual_out = torch.empty(
                (S_cg, self.config.d_model),
                device=self.device,
                dtype=torch.float32,
            )
        else:
            self._prefill_cg_dual_partial = None
            self._prefill_cg_dual_out = None

        def _reset_cap_slot() -> None:
            if use_pad:
                self._reset_pad_slot()
            else:
                self.shared_kv_cache.suffix_lens[cap_slot] = 0
                self.kv_cache.seq_lens[cap_slot] = 0
            assert self._prefill_cg_suffix_len_before_dev is not None
            self._prefill_cg_suffix_len_before_dev.zero_()

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(device=self.device))
        with torch.cuda.stream(s):
            for _ in range(max(1, int(warmup_iters))):
                _reset_cap_slot()
                _ = self._prefill_chunk_graph_core()
        torch.cuda.current_stream(device=self.device).wait_stream(s)
        _reset_cap_slot()

        g_pf = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_pf, pool=pool_handle):
            self._prefill_cg_logits = self._prefill_chunk_graph_core()

        if use_pad:
            self._reset_pad_slot()
        else:
            self.shared_kv_cache.suffix_lens[cap_slot] = saved_suf
            self.kv_cache.seq_lens[cap_slot] = saved_seq

        torch.cuda.synchronize(self.device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._prefill_cg = g_pf
        self._cg_bucket_capture_ms += elapsed_ms
        self._graph_captures += 1
        self._record_cg_capture_mem_delta(mem_before)
        return {
            "chunk_size": S_cg,
            "capture_ms": round(elapsed_ms, 4),
            "cg_graph_pool_vram_gib": round(float(self._cg_graph_pool_bytes) / (1024.0 ** 3), 6),
        }

    @torch.no_grad()
    def capture_bucketed_decode_graphs(
        self,
        buckets: Optional[Sequence[int]] = None,
        *,
        warmup_iters: int = 3,
        capture_boundary_graph: bool = True,
        use_shared_kv: Optional[bool] = None,
        capture_prefill_chunk_size: Optional[int] = None,
        max_batch_hint: Optional[int] = None,
        single_anchor_fastpath: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Capture bucketed Decode CUDA Graphs (+ optional S=256 Prefill CG) sharing ONE `graph_pool_handle()`.

        Forces `contiguous_slots=False`, `multi_prefix=True`, and `ptr_table=True` (`anchor_ptrs`
        / `cow_ptrs`) across all buckets with static `pad_slot = max_batch_size` padding so dynamic
        batch sizes, heterogeneous prefixes, and mid-serving promotions replay with ZERO recaptures.
        """
        if self.device.type != "cuda":
            raise RuntimeError("capture_bucketed_decode_graphs requires a CUDA device")
        if self.backend_name in ("official_seq", "official_seq_bf16"):
            raise RuntimeError(f"CUDA Graph capture is not supported for {self.backend_name}")

        if single_anchor_fastpath is not None:
            self.single_anchor_fastpath = bool(single_anchor_fastpath)

        raw_buckets = (
            self.default_cg_buckets(max_batch_hint=max_batch_hint)
            if buckets is None
            else tuple(sorted({int(b) for b in buckets if int(b) >= 1}))
        )
        if not raw_buckets:
            raise ValueError("capture_bucketed_decode_graphs requires at least one positive bucket size")

        eff_use_shared = (
            (self.shared_kv_cache is not None) if use_shared_kv is None else bool(use_shared_kv)
        )
        if eff_use_shared and self.shared_kv_cache is None:
            raise RuntimeError(
                "use_shared_kv=True requires calling register_shared_prefix_cache() first."
            )
        if eff_use_shared:
            assert self.shared_kv_cache is not None
            self.shared_kv_cache.ensure_decode_scratch(
                max(raw_buckets), self.config.num_attention_heads
            )
        else:
            self.kv_cache.ensure_pad_slot()

        pool_handle = self._ensure_cg_pool_handle()
        mem_before = self._begin_cg_capture_mem_delta()
        t0 = time.perf_counter()

        is_dp = self.backend_name == "dualpage"
        is_cow = self.backend_name in ("cow_pllm_fp32", "cow_rw_ttt_bf16")
        use_pad = self._backend_supports_pad_slot()
        uses_two_graph = (self.backend_name == "pllm_fp32") or (
            is_dp and self.config.track == "T2"
        )

        for b_size in raw_buckets:
            if not use_pad and b_size > self.config.max_batch_size:
                continue
            in_ids = torch.zeros((b_size,), device=self.device, dtype=torch.long)
            if use_pad:
                cap_slots = [self.pad_slot] * b_size
                sl_ids = torch.full((b_size,), self.pad_slot, device=self.device, dtype=torch.int32)
                snap: Optional[Dict[str, Any]] = None
            else:
                cap_slots = list(range(b_size))
                sl_ids = torch.arange(b_size, device=self.device, dtype=torch.int32)
                snap = self._snapshot_mutable_state_for_capture(
                    cap_slots,
                    warmup_iters=warmup_iters,
                    capture_boundary_graph=capture_boundary_graph,
                )

            def _restore_cap() -> None:
                if use_pad:
                    self._reset_pad_slot()
                elif snap is not None:
                    self._restore_mutable_state_after_capture(snap, cap_slots)

            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(device=self.device))
            with torch.cuda.stream(s):
                for _ in range(max(1, int(warmup_iters))):
                    _restore_cap()
                    _ = self._decode_forward_core(
                        in_ids,
                        sl_ids,
                        single_anchor_id=None,
                        multi_anchor_graph_safe=is_dp,
                        single_cow_cid=None,
                        use_cow_ptr_table=True if is_cow else None,
                        contiguous_slots=False,
                        use_shared_kv=eff_use_shared,
                        in_cuda_graph=True,
                        boundary_commit_in_graph=False,
                    )
                if uses_two_graph and capture_boundary_graph:
                    _restore_cap()
                    _ = self._decode_forward_core(
                        in_ids,
                        sl_ids,
                        single_anchor_id=None,
                        multi_anchor_graph_safe=is_dp,
                        single_cow_cid=None,
                        use_cow_ptr_table=True if is_cow else None,
                        contiguous_slots=False,
                        use_shared_kv=eff_use_shared,
                        in_cuda_graph=True,
                        boundary_commit_in_graph=True,
                    )
            torch.cuda.current_stream(device=self.device).wait_stream(s)
            _restore_cap()

            g_main = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_main, pool=pool_handle):
                logits_main = self._decode_forward_core(
                    in_ids,
                    sl_ids,
                    single_anchor_id=None,
                    multi_anchor_graph_safe=is_dp,
                    single_cow_cid=None,
                    use_cow_ptr_table=True if is_cow else None,
                    contiguous_slots=False,
                    use_shared_kv=eff_use_shared,
                    in_cuda_graph=True,
                    boundary_commit_in_graph=False,
                )
            _restore_cap()

            g_boundary: Optional[torch.cuda.CUDAGraph] = None
            logits_boundary: Optional[torch.Tensor] = None
            if uses_two_graph and capture_boundary_graph:
                g_boundary = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_boundary, pool=pool_handle):
                    logits_boundary = self._decode_forward_core(
                        in_ids,
                        sl_ids,
                        single_anchor_id=None,
                        multi_anchor_graph_safe=is_dp,
                        single_cow_cid=None,
                        use_cow_ptr_table=True if is_cow else None,
                        contiguous_slots=False,
                        use_shared_kv=eff_use_shared,
                        in_cuda_graph=True,
                        boundary_commit_in_graph=True,
                    )
                _restore_cap()

            self._bucket_graphs[b_size] = {
                "graph": g_main,
                "graph_boundary": g_boundary,
                "input_ids": in_ids,
                "slot_ids": sl_ids,
                "logits": logits_main,
                "logits_boundary": logits_boundary,
                "use_shared_kv": eff_use_shared,
                "last_slots": None,
            }
            self._cg_bucket_replays_by_size.setdefault(b_size, 0)
            self._graph_captures += 1

        torch.cuda.synchronize(self.device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._cg_bucket_capture_ms += elapsed_ms
        self._record_cg_capture_mem_delta(mem_before)

        if capture_prefill_chunk_size is not None and int(capture_prefill_chunk_size) > 0:
            self.capture_prefill_chunk_graph(
                chunk_size=int(capture_prefill_chunk_size),
                warmup_iters=warmup_iters,
            )

        return {
            "buckets": sorted(self._bucket_graphs.keys()),
            "capture_ms": round(self._cg_bucket_capture_ms, 4),
            "cg_graph_pool_vram_gib": round(float(self._cg_graph_pool_bytes) / (1024.0 ** 3), 6),
            "prefill_cg_chunk_size": int(self._prefill_cg_s),
            "use_shared_kv": eff_use_shared,
            "single_anchor_fastpath": self.single_anchor_fastpath,
        }

    @torch.no_grad()
    def capture_decode_graph(
        self,
        req_ids: Sequence[int],
        *,
        single_anchor_id: Optional[int] = None,
        multi_anchor: bool = False,
        warmup_iters: int = 3,
        capture_boundary_graph: bool = True,
        fixed_kv_len: Optional[int] = None,
    ) -> None:
        """Capture a 100% static single-batch CUDA Graph for decode_step (zero host sync).

        Uses static `<4 KB` device pointer tables (`anchor_ptrs` / `cow_ptrs`) instead of
        the deprecated legacy multi-anchor slab.
        """
        if self.device.type != "cuda":
            raise RuntimeError("capture_decode_graph requires a CUDA device")
        if self.backend_name in ("official_seq", "official_seq_bf16"):
            raise RuntimeError(f"CUDA Graph capture is not supported for {self.backend_name}")

        self.release_cuda_graph()
        B = len(req_ids)
        slots = [self._get_slot(r) for r in req_ids]
        use_contiguous = slots == list(range(B))
        use_shared_kv = (self.shared_kv_cache is not None) and all(
            self.shared_kv_cache.slot_active.get(int(s), False)
            or self.shared_kv_cache.slot_prefix_key.get(int(s)) is not None
            for s in slots
        )
        if use_shared_kv and self.shared_kv_cache is not None:
            self.shared_kv_cache.ensure_decode_scratch(B, self.config.num_attention_heads)

        uses_two_graph = (self.backend_name == "pllm_fp32") or (
            self.backend_name == "dualpage" and self.config.track == "T2"
        )
        is_cow = self.backend_name in ("cow_pllm_fp32", "cow_rw_ttt_bf16")
        use_cow_ptr = False
        single_cow_cid: Optional[int] = None

        if self.backend_name == "dualpage":
            sub = self.ttt_backend.page_pool.subpages_per_chunk
            lookahead = (
                (sub * 2 + 2)
                if (capture_boundary_graph and self.config.track == "T2")
                else (2 if sub > 1 else 4)
            )
            self.ttt_backend.ensure_staging_capacity(req_ids, lookahead=lookahead)
            if multi_anchor:
                single_anchor_id = None
            elif single_anchor_id is None:
                anchors = {self.ttt_backend.get_anchor_id(r) for r in req_ids}
                if len(anchors) == 1:
                    single_anchor_id = next(iter(anchors))
                else:
                    # Automatically switch to static <4 KB anchor_ptrs pointer table
                    multi_anchor = True
                    single_anchor_id = None
        elif is_cow:
            if multi_anchor:
                use_cow_ptr = True
            else:
                single_cow_cid = self.ttt_backend.get_single_shared_cid(slots)
                if single_cow_cid is None or not self.single_anchor_fastpath:
                    use_cow_ptr = True
                    single_cow_cid = None
            self._graph_cow_groups = None if use_cow_ptr else self.ttt_backend.build_static_cow_groups(slots)
            self._graph_cow_sig = (
                None
                if use_cow_ptr
                else (
                    tuple(slots),
                    tuple(self.ttt_backend.get_anchor_id(r) for r in req_ids),
                )
            )

        snap = self._snapshot_mutable_state_for_capture(
            slots,
            warmup_iters=warmup_iters,
            capture_boundary_graph=capture_boundary_graph,
        )

        pool_handle = self._ensure_cg_pool_handle()
        mem_before = self._begin_cg_capture_mem_delta()
        t0 = time.perf_counter()

        self._graph_batch_size = B
        self._graph_single_anchor = single_anchor_id
        self._graph_multi_anchor = bool(
            (multi_anchor and self.backend_name == "dualpage") or use_cow_ptr
        )
        self._graph_contiguous = use_contiguous
        self._graph_fixed_kv_len = fixed_kv_len
        self._graph_bound_slots = list(slots)
        self._graph_input_ids = torch.zeros((B,), device=self.device, dtype=torch.long)
        self._graph_slot_ids = torch.tensor(slots, device=self.device, dtype=torch.int32)

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(device=self.device))
        with torch.cuda.stream(s):
            for _ in range(max(1, int(warmup_iters))):
                _ = self._decode_forward_core(
                    self._graph_input_ids,
                    self._graph_slot_ids,
                    single_anchor_id=single_anchor_id,
                    multi_anchor_graph_safe=bool(multi_anchor and self.backend_name == "dualpage"),
                    single_cow_cid=single_cow_cid,
                    use_cow_ptr_table=True if use_cow_ptr else None,
                    contiguous_slots=use_contiguous,
                    fixed_kv_len=fixed_kv_len,
                    use_shared_kv=use_shared_kv,
                    in_cuda_graph=True,
                    boundary_commit_in_graph=False,
                )
            if uses_two_graph and capture_boundary_graph:
                _ = self._decode_forward_core(
                    self._graph_input_ids,
                    self._graph_slot_ids,
                    single_anchor_id=single_anchor_id,
                    multi_anchor_graph_safe=bool(multi_anchor and self.backend_name == "dualpage"),
                    single_cow_cid=single_cow_cid,
                    use_cow_ptr_table=True if use_cow_ptr else None,
                    contiguous_slots=use_contiguous,
                    fixed_kv_len=fixed_kv_len,
                    use_shared_kv=use_shared_kv,
                    in_cuda_graph=True,
                    boundary_commit_in_graph=True,
                )
        torch.cuda.current_stream(device=self.device).wait_stream(s)
        self._restore_mutable_state_after_capture(snap, slots)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=pool_handle):
            self._graph_logits = self._decode_forward_core(
                self._graph_input_ids,
                self._graph_slot_ids,
                single_anchor_id=single_anchor_id,
                multi_anchor_graph_safe=bool(multi_anchor and self.backend_name == "dualpage"),
                single_cow_cid=single_cow_cid,
                use_cow_ptr_table=True if use_cow_ptr else None,
                contiguous_slots=use_contiguous,
                fixed_kv_len=fixed_kv_len,
                use_shared_kv=use_shared_kv,
                in_cuda_graph=True,
                boundary_commit_in_graph=False,
            )
        self._restore_mutable_state_after_capture(snap, slots)

        if uses_two_graph or is_cow or self.backend_name == "dualpage":
            self.sync_cuda_graph_shadow_pos()
        if uses_two_graph and capture_boundary_graph:
            graph_b = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph_b, pool=pool_handle):
                self._graph_logits_boundary = self._decode_forward_core(
                    self._graph_input_ids,
                    self._graph_slot_ids,
                    single_anchor_id=single_anchor_id,
                    multi_anchor_graph_safe=bool(multi_anchor and self.backend_name == "dualpage"),
                    single_cow_cid=single_cow_cid,
                    use_cow_ptr_table=True if use_cow_ptr else None,
                    contiguous_slots=use_contiguous,
                    fixed_kv_len=fixed_kv_len,
                    use_shared_kv=use_shared_kv,
                    in_cuda_graph=True,
                    boundary_commit_in_graph=True,
                )
            self._restore_mutable_state_after_capture(snap, slots)
            self._cuda_graph_boundary = graph_b

        torch.cuda.synchronize(self.device)
        self._cg_bucket_capture_ms += (time.perf_counter() - t0) * 1000.0
        self._cuda_graph = graph
        self._graph_captures += 1
        self._cg_bucket_replays_by_size.setdefault(B, 0)
        self._record_cg_capture_mem_delta(mem_before)

    def release_cuda_graph(self) -> None:
        """Explicitly release all Decode/Prefill CUDA Graphs & shared pool (avoids INC-012 OOM)."""
        if self._cuda_graph is not None:
            del self._cuda_graph
            self._cuda_graph = None
        if self._cuda_graph_boundary is not None:
            del self._cuda_graph_boundary
            self._cuda_graph_boundary = None
        if self._prefill_cg is not None:
            del self._prefill_cg
            self._prefill_cg = None
        self._bucket_graphs.clear()
        self._single_anchor_bucket_graphs.clear()
        self._cg_pool_handle = None
        self._cg_pool_base_reserved = None
        self._cg_pool_base_allocated = None
        self._cg_graph_pool_bytes = 0
        self._cg_bucket_capture_ms = 0.0

        self._prefill_cg_s = 0
        self._prefill_cg_input_ids = None
        self._prefill_cg_slot_id_dev = None
        self._prefill_cg_suffix_len_before_dev = None
        self._prefill_cg_valid_s_dev = None
        self._prefill_cg_pos_offsets = None
        self._prefill_cg_z_out = None
        self._prefill_cg_t_out = None
        self._prefill_cg_logits = None
        self._prefill_cg_dual_partial = None
        self._prefill_cg_dual_out = None

        self._graph_input_ids = None
        self._graph_slot_ids = None
        self._graph_logits = None
        self._graph_logits_boundary = None
        self._graph_cow_groups = None
        self._graph_cow_sig = None
        self._graph_bound_slots = []
        self._graph_multi_anchor = False
        self._graph_contiguous = False
        self._graph_fixed_kv_len = None
        self._pllm_shadow_pos = {}
        self._graph_batch_size = 0
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    @torch.no_grad()
    def decode_step(
        self,
        token_ids: torch.Tensor,
        req_ids: Sequence[int],
        *,
        use_cuda_graph: bool = False,
        fixed_kv_len: Optional[int] = None,
    ) -> torch.Tensor:
        """Run one batched decode step for `req_ids`, returning logits `[B, vocab_size]`."""
        tok = token_ids.to(device=self.device, dtype=torch.long).view(-1)
        B = len(req_ids)
        if tok.shape[0] != B:
            raise ValueError(f"token_ids len {tok.shape[0]} != req_ids len {B}")

        slots = [self._get_slot(r) for r in req_ids]
        if hasattr(self.ttt_backend, "poll_deferred_frees"):
            self.ttt_backend.poll_deferred_frees()
        if self.shared_kv_cache is not None:
            self.shared_kv_cache.poll_deferred_frees()

        all_in_shared = (self.shared_kv_cache is not None) and all(
            self.shared_kv_cache.slot_active.get(int(s), False)
            or self.shared_kv_cache.slot_prefix_key.get(int(s)) is not None
            for s in slots
        )

        if use_cuda_graph:
            # Path A: Bucketed Decode CUDA Graphs (pointer-table + optional single-anchor cuBLAS fastpath)
            if self._bucket_graphs:
                use_pad = self._backend_supports_pad_slot()
                b_pad = next(
                    (b for b in sorted(self._bucket_graphs.keys()) if b >= B and (use_pad or b == B)),
                    None,
                )
                if b_pad is not None:
                    base_entry = self._bucket_graphs[b_pad]
                    entry_shared = bool(base_entry["use_shared_kv"])
                    kv_compat = (entry_shared and all_in_shared) or (
                        (not entry_shared) and (not self.kv_cache.single_slot_staging)
                    )
                    if kv_compat:
                        # 1) Out-of-graph pad_slot reset & CPU-shadow staging capacity check
                        if use_pad:
                            self._reset_pad_slot()
                        if self.backend_name == "dualpage":
                            self.ttt_backend.ensure_staging_capacity_from_shadow(req_ids, lookahead=2)

                        # 2) Optional single-anchor cuBLAS fastpath (for pinned shared anchors only)
                        entry = base_entry
                        used_single_anchor = False
                        if self.single_anchor_fastpath and use_pad and self.backend_name in (
                            "dualpage",
                            "cow_pllm_fp32",
                            "cow_rw_ttt_bf16",
                        ):
                            sa_id = (
                                self.ttt_backend.get_batch_single_anchor_id(req_ids)
                                if self.backend_name == "dualpage"
                                else self.ttt_backend.get_single_shared_cid(slots)
                            )
                            if sa_id is not None and self._is_pinned_shared_anchor(sa_id):
                                sa_key = (b_pad, int(sa_id))
                                cur_ptrs = self._get_anchor_data_ptrs(int(sa_id))
                                sa_entry = self._single_anchor_bucket_graphs.get(sa_key)
                                if sa_entry is not None and sa_entry.get("anchor_data_ptrs") != cur_ptrs:
                                    self._single_anchor_bucket_graphs.pop(sa_key, None)
                                    sa_entry = None
                                if sa_entry is None and len(self._single_anchor_bucket_graphs) < 16:
                                    try:
                                        sa_entry = self.capture_single_anchor_bucket_graph(
                                            b_pad,
                                            int(sa_id),
                                            use_shared_kv=entry_shared,
                                        )
                                    except Exception:
                                        sa_entry = None
                                if sa_entry is not None:
                                    entry = sa_entry
                                    used_single_anchor = True

                        # 3) Copy padded token_ids & slot_ids into static graph input buffers
                        entry["input_ids"][:B].copy_(tok, non_blocking=True)
                        if B < b_pad:
                            entry["input_ids"][B:].zero_()
                        padded_slots = slots + [self.pad_slot] * (b_pad - B)
                        if entry.get("last_slots") != padded_slots:
                            entry["slot_ids"].copy_(
                                torch.tensor(padded_slots, device=self.device, dtype=torch.int32),
                                non_blocking=True,
                            )
                            entry["last_slots"] = list(padded_slots)

                        # 4) Replay graph + pure-CPU shadow step advance (zero .item() sync!)
                        C = self.config.chunk_size
                        if self.backend_name == "dualpage":
                            hit_b = (
                                self.config.track == "T2"
                                and any(
                                    self.ttt_backend.page_pool.shadow_chunk_pos[sl] == (C - 1)
                                    for sl in slots
                                )
                            )
                            if hit_b and entry["graph_boundary"] is not None:
                                entry["graph_boundary"].replay()
                                out_logits = entry["logits_boundary"][:B]
                                self._graph_boundary_replays += 1
                            else:
                                entry["graph"].replay()
                                out_logits = entry["logits"][:B]
                                self._graph_non_boundary_replays += 1
                            self.ttt_backend.advance_shadow_decode_step(slots)
                            for sl in slots:
                                self._pllm_shadow_pos[sl] = int(
                                    self.ttt_backend.page_pool.shadow_chunk_pos[sl]
                                )
                            self._graph_replays += 1
                            self._cg_bucket_replays_by_size[b_pad] = (
                                self._cg_bucket_replays_by_size.get(b_pad, 0) + 1
                            )
                            if used_single_anchor:
                                self._cg_single_anchor_replays += 1
                            return out_logits

                        if self.backend_name in ("cow_pllm_fp32", "cow_rw_ttt_bf16"):
                            entry["graph"].replay()
                            self.ttt_backend.advance_shadow_and_commit_ready(req_ids)
                            for sl in slots:
                                self._pllm_shadow_pos[sl] = int(self.ttt_backend.shadow_chunk_pos[sl])
                            self._graph_replays += 1
                            self._graph_non_boundary_replays += 1
                            self._cg_bucket_replays_by_size[b_pad] = (
                                self._cg_bucket_replays_by_size.get(b_pad, 0) + 1
                            )
                            if used_single_anchor:
                                self._cg_single_anchor_replays += 1
                            return entry["logits"][:B]

                        if self.backend_name == "static_qwen3":
                            entry["graph"].replay()
                            self._graph_replays += 1
                            self._graph_non_boundary_replays += 1
                            self._cg_bucket_replays_by_size[b_pad] = (
                                self._cg_bucket_replays_by_size.get(b_pad, 0) + 1
                            )
                            return entry["logits"][:B]

                        # Legacy dense baselines (pllm_fp32 / rw_ttt_bf16) at exact bucket size
                        hit_b = any(self._pllm_shadow_pos.get(sl, 0) == (C - 1) for sl in slots)
                        for sl in slots:
                            self._pllm_shadow_pos[sl] = (self._pllm_shadow_pos.get(sl, 0) + 1) % C
                        if hit_b and self.backend_name == "pllm_fp32" and entry["graph_boundary"] is not None:
                            entry["graph_boundary"].replay()
                            self._graph_replays += 1
                            self._graph_boundary_replays += 1
                            self._cg_bucket_replays_by_size[b_pad] = (
                                self._cg_bucket_replays_by_size.get(b_pad, 0) + 1
                            )
                            return entry["logits_boundary"][:B]
                        if not hit_b:
                            entry["graph"].replay()
                            self._graph_replays += 1
                            self._graph_non_boundary_replays += 1
                            self._cg_bucket_replays_by_size[b_pad] = (
                                self._cg_bucket_replays_by_size.get(b_pad, 0) + 1
                            )
                            return entry["logits"][:B]

                # Bucket missing or incompatible -> fall through to Eager and count fallback
                self._cg_eager_fallback_steps += 1
            else:
                # Path B: Legacy single-batch CUDA Graph
                if self._cuda_graph is None or self._graph_batch_size != B:
                    raise RuntimeError(
                        "CUDA Graph not captured for this batch size; "
                        "call capture_bucketed_decode_graphs() or capture_decode_graph() first."
                    )
                assert (
                    self._graph_input_ids is not None
                    and self._graph_slot_ids is not None
                    and self._graph_logits is not None
                )
                uses_two_graph = (self.backend_name == "pllm_fp32") or (
                    self.backend_name == "dualpage" and self.config.track == "T2"
                )
                is_cow = self.backend_name in ("cow_pllm_fp32", "cow_rw_ttt_bf16")
                can_replay = True
                if is_cow and self._graph_cow_sig is not None:
                    cow_sig = (
                        tuple(slots),
                        tuple(self.ttt_backend.get_anchor_id(r) for r in req_ids),
                    )
                    if cow_sig != self._graph_cow_sig:
                        can_replay = False
                elif slots != self._graph_bound_slots:
                    if self._graph_contiguous:
                        can_replay = False
                    else:
                        if self.backend_name == "dualpage" and not self._graph_multi_anchor:
                            anchors = {self.ttt_backend.get_anchor_id(r) for r in req_ids}
                            if anchors != {self._graph_single_anchor}:
                                raise RuntimeError(
                                    f"CUDA Graph bound to anchor {self._graph_single_anchor}, "
                                    f"cannot replay with anchors {anchors}"
                                )
                        self._graph_slot_ids.copy_(
                            torch.tensor(slots, device=self.device, dtype=torch.int32),
                            non_blocking=True,
                        )
                        self._graph_bound_slots = list(slots)
                        if uses_two_graph:
                            cp = (
                                self.ttt_backend.page_pool.chunk_pos
                                if self.backend_name == "dualpage"
                                else self.ttt_backend.chunk_pos
                            )
                            for sl in slots:
                                if sl not in self._pllm_shadow_pos:
                                    self._pllm_shadow_pos[sl] = int(cp[sl].item())

                if can_replay:
                    if self.backend_name == "dualpage":
                        self.ttt_backend.ensure_staging_capacity_from_shadow(req_ids, lookahead=2)
                    self._graph_input_ids.copy_(tok, non_blocking=True)
                    C = self.config.chunk_size

                    if self.backend_name == "dualpage":
                        hit_b = (
                            self.config.track == "T2"
                            and any(
                                self.ttt_backend.page_pool.shadow_chunk_pos[sl] == (C - 1)
                                for sl in slots
                            )
                        )
                        if hit_b and self._cuda_graph_boundary is not None:
                            self._cuda_graph_boundary.replay()
                            assert self._graph_logits_boundary is not None
                            out_lg = self._graph_logits_boundary
                            self._graph_boundary_replays += 1
                        else:
                            self._cuda_graph.replay()
                            out_lg = self._graph_logits
                            self._graph_non_boundary_replays += 1
                        self.ttt_backend.advance_shadow_decode_step(slots)
                        for sl in slots:
                            self._pllm_shadow_pos[sl] = int(
                                self.ttt_backend.page_pool.shadow_chunk_pos[sl]
                            )
                        self._graph_replays += 1
                        self._cg_bucket_replays_by_size[B] = (
                            self._cg_bucket_replays_by_size.get(B, 0) + 1
                        )
                        return out_lg

                    if is_cow:
                        self._cuda_graph.replay()
                        self.ttt_backend.advance_shadow_and_commit_ready(req_ids)
                        for sl in slots:
                            self._pllm_shadow_pos[sl] = int(self.ttt_backend.shadow_chunk_pos[sl])
                        self._graph_replays += 1
                        self._graph_non_boundary_replays += 1
                        self._cg_bucket_replays_by_size[B] = (
                            self._cg_bucket_replays_by_size.get(B, 0) + 1
                        )
                        return self._graph_logits

                    if uses_two_graph:
                        hit_boundary = any(self._pllm_shadow_pos.get(sl, 0) == (C - 1) for sl in slots)
                        for sl in slots:
                            self._pllm_shadow_pos[sl] = (self._pllm_shadow_pos.get(sl, 0) + 1) % C
                        if hit_boundary and self._cuda_graph_boundary is not None:
                            self._cuda_graph_boundary.replay()
                            self._graph_replays += 1
                            self._graph_boundary_replays += 1
                            self._cg_bucket_replays_by_size[B] = (
                                self._cg_bucket_replays_by_size.get(B, 0) + 1
                            )
                            assert self._graph_logits_boundary is not None
                            return self._graph_logits_boundary
                        if not hit_boundary:
                            self._cuda_graph.replay()
                            self._graph_replays += 1
                            self._graph_non_boundary_replays += 1
                            self._cg_bucket_replays_by_size[B] = (
                                self._cg_bucket_replays_by_size.get(B, 0) + 1
                            )
                            return self._graph_logits
                    else:
                        self._cuda_graph.replay()
                        self._graph_replays += 1
                        self._graph_non_boundary_replays += 1
                        self._cg_bucket_replays_by_size[B] = (
                            self._cg_bucket_replays_by_size.get(B, 0) + 1
                        )
                        return self._graph_logits

                self._cg_eager_fallback_steps += 1

        # Eager decode path (supports heterogeneous multi-prefix in a single call via Kernel 3+4)
        self._non_cg_decode_steps += 1
        contiguous = slots == list(range(B))
        slot_ids = torch.tensor(slots, device=self.device, dtype=torch.int32)

        single_anchor: Optional[int] = None
        multi_anchor_gs = False
        single_cow_cid_e: Optional[int] = None
        use_cow_ptr_e: Optional[bool] = None

        if self.backend_name == "dualpage":
            self.ttt_backend.ensure_staging_capacity(req_ids, lookahead=2, use_shadow=True)
            if self.single_anchor_fastpath:
                single_anchor = self.ttt_backend.get_batch_single_anchor_id(req_ids)
            multi_anchor_gs = single_anchor is None
        elif self.backend_name in ("cow_pllm_fp32", "cow_rw_ttt_bf16"):
            if self.single_anchor_fastpath:
                single_cow_cid_e = self.ttt_backend.get_single_shared_cid(slots)
            use_cow_ptr_e = single_cow_cid_e is None

        logits_out = self._decode_forward_core(
            tok,
            slot_ids,
            single_anchor_id=single_anchor,
            multi_anchor_graph_safe=multi_anchor_gs,
            single_cow_cid=single_cow_cid_e,
            use_cow_ptr_table=use_cow_ptr_e,
            contiguous_slots=contiguous,
            fixed_kv_len=fixed_kv_len,
            use_shared_kv=all_in_shared,
            in_cuda_graph=False,
            req_ids_for_seq=req_ids if self.backend_name in ("official_seq", "official_seq_bf16") else None,
        )
        if self.backend_name == "dualpage":
            for sl in slots:
                self._pllm_shadow_pos[sl] = int(self.ttt_backend.page_pool.shadow_chunk_pos[sl])
        elif self.backend_name in ("cow_pllm_fp32", "cow_rw_ttt_bf16"):
            for sl in slots:
                self._pllm_shadow_pos[sl] = int(self.ttt_backend.shadow_chunk_pos[sl])
        return logits_out

    # ------------------------------------------------------------------
    # Complete 5-State Engine Rollback Checkpoint Lifecycle (#11 §3.3)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def capture_rollback_checkpoint(self, req_id: int) -> EngineRollbackCheckpoint:
        """Capture complete 5-state rollback checkpoint (KV lens + shadow pos + TTT/CoW state)."""
        self.release_rollback_checkpoint(req_id)
        slot = self._get_slot(req_id)
        kv_seq_len = int(self.kv_cache.seq_lens[slot].item())
        shared_suffix_len: Optional[int] = None
        shared_prefix_key: Optional[Tuple[Any, ...]] = None
        if self.shared_kv_cache is not None and (
            self.shared_kv_cache.slot_active.get(slot, False)
            or self.shared_kv_cache.slot_prefix_key.get(slot) is not None
        ):
            shared_suffix_len = int(self.shared_kv_cache.suffix_lens[slot].item())
            shared_prefix_key = self.shared_kv_cache.slot_prefix_key.get(slot)

        shadow_pos = self._pllm_shadow_pos.get(slot)
        backend_ckpt: Any = None
        if self.backend_name == "dualpage":
            backend_ckpt = self.ttt_backend.capture_rollback_checkpoint(req_id)
            shadow_pos = int(self.ttt_backend.page_pool.shadow_chunk_pos[slot])
        elif self.backend_name in ("cow_pllm_fp32", "cow_rw_ttt_bf16"):
            self.ttt_backend.snapshot_request(req_id)
            backend_ckpt = ("cow_snapshot", int(req_id))
            shadow_pos = int(self.ttt_backend.shadow_chunk_pos[slot])
        elif hasattr(self.ttt_backend, "snapshot_request"):
            self.ttt_backend.snapshot_request(req_id)
            backend_ckpt = ("legacy_snapshot", int(req_id))

        ckpt = EngineRollbackCheckpoint(
            req_id=int(req_id),
            slot_id=int(slot),
            kv_seq_len=kv_seq_len,
            shared_suffix_len=shared_suffix_len,
            shared_prefix_key=shared_prefix_key,
            shadow_pos=shadow_pos,
            backend_ckpt=backend_ckpt,
            released=False,
        )
        self._rollback_checkpoints[int(req_id)] = ckpt
        return ckpt

    @torch.no_grad()
    def restore_rollback_checkpoint(
        self,
        req_id: int,
        ckpt: Optional[EngineRollbackCheckpoint] = None,
    ) -> None:
        """Bit-exact restoration of KV lengths, shadow counters, and 5-state TTT/CoW backend."""
        target = self._rollback_checkpoints.get(int(req_id)) if ckpt is None else ckpt
        if target is None or target.released:
            raise RuntimeError(f"No active rollback checkpoint for req_id={req_id}")
        if target.req_id != int(req_id):
            raise ValueError(
                f"Rollback checkpoint req_id={target.req_id} does not match req_id={req_id}"
            )
        slot = self._get_slot(req_id)
        self.kv_cache.seq_lens[slot] = int(target.kv_seq_len)
        if self.shared_kv_cache is not None and target.shared_suffix_len is not None:
            self.shared_kv_cache.suffix_lens[slot] = int(target.shared_suffix_len)
            if (
                target.shared_prefix_key is not None
                and target.shared_prefix_key in self.shared_kv_cache.prefix_key_to_idx
            ):
                pidx = self.shared_kv_cache.prefix_key_to_idx[target.shared_prefix_key]
                self.shared_kv_cache.slot_prefix_idx[slot] = pidx
                self.shared_kv_cache.prefix_lens[slot] = self.shared_kv_cache.prefix_len_map.get(
                    target.shared_prefix_key, 0
                )

        if self.backend_name == "dualpage":
            assert target.backend_ckpt is not None
            self.ttt_backend.restore_rollback_checkpoint(req_id, target.backend_ckpt)
            self._pllm_shadow_pos[slot] = int(self.ttt_backend.page_pool.shadow_chunk_pos[slot])
        elif self.backend_name in ("cow_pllm_fp32", "cow_rw_ttt_bf16"):
            self.ttt_backend.rollback_request(req_id)
            self._pllm_shadow_pos[slot] = int(self.ttt_backend.shadow_chunk_pos[slot])
        elif hasattr(self.ttt_backend, "rollback_request"):
            self.ttt_backend.rollback_request(req_id)
            if target.shadow_pos is not None:
                self._pllm_shadow_pos[slot] = int(target.shadow_pos)
        elif target.shadow_pos is not None:
            self._pllm_shadow_pos[slot] = int(target.shadow_pos)

    def release_rollback_checkpoint(
        self, ckpt_or_req_id: Optional[Union[EngineRollbackCheckpoint, int]]
    ) -> None:
        """Idempotently release a rollback checkpoint and all pinned anchor/page/CoW refcounts."""
        if ckpt_or_req_id is None:
            return
        if isinstance(ckpt_or_req_id, int):
            ckpt = self._rollback_checkpoints.pop(int(ckpt_or_req_id), None)
        else:
            ckpt = ckpt_or_req_id
            if self._rollback_checkpoints.get(ckpt.req_id) is ckpt:
                self._rollback_checkpoints.pop(ckpt.req_id, None)
        if ckpt is None or ckpt.released:
            return
        ckpt.released = True
        if self.backend_name == "dualpage" and ckpt.backend_ckpt is not None:
            self.ttt_backend.release_rollback_checkpoint(ckpt.backend_ckpt)
        elif self.backend_name in ("cow_pllm_fp32", "cow_rw_ttt_bf16"):
            self.ttt_backend.release_snapshot(ckpt.req_id)
        elif hasattr(self.ttt_backend, "release_snapshot"):
            self.ttt_backend.release_snapshot(ckpt.req_id)

    @torch.no_grad()
    def generate_greedy(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        req_id: int = 0,
        *,
        eos_token_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Greedy prefill + decode loop for exactness & RULER evaluation."""
        logits = self.prefill(prompt_ids, req_id=req_id)
        next_tok = int(torch.argmax(logits[0]).item())
        generated: List[int] = [next_tok]
        step_max_logits: List[float] = [float(logits[0, next_tok].item())]
        hit_eos = eos_token_id is not None and next_tok == eos_token_id

        for _ in range(max_new_tokens - 1):
            if hit_eos:
                break
            logits = self.decode_step(
                torch.tensor([next_tok], device=self.device, dtype=torch.long),
                [req_id],
                use_cuda_graph=False,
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

    # ------------------------------------------------------------------
    # Synchronous Promotion Compatibility Shells (1-step async removed in v2.1)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def start_async_promotion(
        self,
        req_id: int,
        *,
        register_prefix_key: Optional[Tuple[Any, ...]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Synchronous promotion wrapper (1-step async overlap removed in Option B v2.1)."""
        res = self.promote_request_async(req_id, register_prefix_key=register_prefix_key)
        if not res.get("promoted"):
            return None
        return res

    @torch.no_grad()
    def finish_async_promotion(self, handle: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Synchronous promotion completion wrapper (returns `async: False`)."""
        if handle is None:
            return {
                "completed": True,
                "promoted": False,
                "anchor_id": None,
                "async": False,
                "sync_ms": 0.0,
            }
        out = dict(handle)
        out["completed"] = True
        out["async"] = False
        out["sync_ms"] = 0.0
        return out

    @torch.no_grad()
    def promote_request_async(
        self,
        req_id: int,
        *,
        register_prefix_key: Optional[Tuple[Any, ...]] = None,
    ) -> Dict[str, Any]:
        """Execute honest synchronous Dual -> Primal promotion (always returns `async: False`)."""
        if self.backend_name != "dualpage":
            return {
                "completed": True,
                "promoted": False,
                "anchor_id": None,
                "async": False,
                "sync_ms": 0.0,
            }
        tb = self.ttt_backend
        meta = tb._get_meta(req_id)
        slot = meta.slot_id
        m = int(tb.page_pool.num_committed_pages[slot].item())
        if m == 0:
            return {
                "completed": True,
                "promoted": False,
                "anchor_id": int(meta.anchor_id),
                "async": False,
                "sync_ms": 0.0,
            }
        new_anchor = tb.promote_to_primal(req_id, register_prefix_key=register_prefix_key)
        return {
            "completed": True,
            "promoted": True,
            "anchor_id": int(new_anchor),
            "async": False,
            "sync_ms": 0.0,
        }

    # ------------------------------------------------------------------
    # Complete 15-Item Serving State Reset (#11 §3.3)
    # ------------------------------------------------------------------
    def reset_serving_state(
        self,
        *,
        keep_cuda_graphs: bool = True,
        reset_cg_telemetry: bool = True,
        keep_prefixes: bool = False,
    ) -> None:
        """Reset all 15 mutable serving states while optionally preserving captured CUDA Graph pools.

        Clears: (1) rollback_checkpoints, (2) _chunked_prefill_buf, (3) _select_ttt_docs,
        (4) detached prefix checkpoints/owners/tails/meta, (5) Event deferred-free queues,
        (6) CPU shadow counters (_pllm_shadow_pos & backend shadow arrays), (7) active requests,
        (8) non-0 RadixAnchorPool anchors, (9) DualPagePool refcounts/_free_list/page_table,
        (10) SharedPrefixKVCache pointers/lengths/bindings, (11) StaticKVCache.seq_lens,
        (12) CoW slots/snapshots/cow_ptrs, (13) pad_slot & dummy_pid restoration,
        (14) stale non-0 single-anchor CG caches, and (15) per-run CG/breakdown telemetry.
        """
        # 1) Release all engine rollback checkpoints
        for rid in list(self._rollback_checkpoints.keys()):
            self.release_rollback_checkpoint(rid)
        self._rollback_checkpoints.clear()

        # 2-3) Clear chunked prefill & Select-TTT buffers
        self._chunked_prefill_buf.clear()
        self._select_ttt_docs.clear()

        eff_keep_prefixes = bool(keep_prefixes) and (self.backend_name != "dualpage")

        # 4) Release detached prefix owner templates & pins
        if not eff_keep_prefixes:
            if self.backend_name == "dualpage":
                for ckpt in list(self._detached_dual_prefixes.values()):
                    self.ttt_backend.release_rollback_checkpoint(ckpt)
                for aid in list(self._pinned_prefix_anchors.values()):
                    self.ttt_backend.anchor_pool.release(aid)
            self._detached_dual_prefixes.clear()
            self._pinned_prefix_anchors.clear()
            self._detached_owner_to_prefix.clear()
            self._detached_cow_prefix_tails.clear()
            self._detached_dense_prefixes.clear()
            self._attached_prefix_meta.clear()

        # 5-6) Clear CPU shadow counters & flush deferred frees
        self._pllm_shadow_pos.clear()
        if hasattr(self.ttt_backend, "poll_deferred_frees"):
            self.ttt_backend.poll_deferred_frees(force_sync=True)

        # 7-9, 12) Reset TTT backend state completely
        if self.backend_name == "dualpage":
            self.ttt_backend.reset_serving_state(reset_telemetry=True)
        elif self.backend_name in ("cow_pllm_fp32", "cow_rw_ttt_bf16"):
            self.ttt_backend.reset_serving_state(keep_shared_anchors=eff_keep_prefixes)
        elif self.backend_name in ("pllm_fp32", "rw_ttt_bf16", "static_qwen3"):
            if hasattr(self.ttt_backend, "reset_serving_state"):
                self.ttt_backend.reset_serving_state()
        elif self.backend_name in ("official_seq", "official_seq_bf16"):
            for rid in list(self._seq_req_slots.keys()):
                for ref in self.ttt_backend:
                    try:
                        ref.free_request(rid)
                    except Exception:
                        pass
            self._seq_req_slots.clear()
            self._seq_free_slots = list(range(self.config.max_batch_size - 1, -1, -1))

        # 10-11) Reset StaticKVCache & SharedPrefixKVCache
        if self.kv_cache is not None:
            self.kv_cache.reset()
        if self.shared_kv_cache is not None:
            self.shared_kv_cache.reset(keep_prefixes=eff_keep_prefixes)

        # 13) Restore dedicated pad_slot & dummy_pid mapping
        self._reset_pad_slot()

        # 14) Drop any single-anchor graphs pointing to freed non-base anchors
        if not keep_cuda_graphs:
            self.release_cuda_graph()
        else:
            if not eff_keep_prefixes:
                for key in list(self._single_anchor_bucket_graphs.keys()):
                    if key[1] != 0:
                        self._single_anchor_bucket_graphs.pop(key, None)
            for entry in self._bucket_graphs.values():
                entry["last_slots"] = None
            for entry in self._single_anchor_bucket_graphs.values():
                entry["last_slots"] = None

        # 15) Reset per-run CG & breakdown telemetry counters
        if reset_cg_telemetry:
            self._graph_replays = 0
            self._graph_non_boundary_replays = 0
            self._graph_boundary_replays = 0
            self._cg_eager_fallback_steps = 0
            self._cg_single_anchor_replays = 0
            self._non_cg_decode_steps = 0
            self._prefill_cg_replays = 0
            self._prefill_cg_eager_fallbacks = 0
            self._async_promotions = 0
            self._async_promo_sync_ms = 0.0
            for b_k in list(self._cg_bucket_replays_by_size.keys()):
                self._cg_bucket_replays_by_size[b_k] = 0
            self.reset_breakdown_stats()

    def get_telemetry(self) -> Dict[str, Any]:
        backend_tel = (
            {"backend": self.backend_name, "actual_execution_path": f"sequential_{self.backend_name}"}
            if self.backend_name in ("official_seq", "official_seq_bf16")
            else self.ttt_backend.get_telemetry()
        )
        total_cg_attempts = int(self._graph_replays + self._cg_eager_fallback_steps)
        cg_replay_frac = (
            float(self._graph_replays) / float(total_cg_attempts)
            if total_cg_attempts > 0
            else 0.0
        )
        cow_write_commits = int(backend_tel.get("cow_write_commits", 0)) if isinstance(backend_tel, dict) else 0
        cow_snapshot_bytes_peak = (
            int(backend_tel.get("cow_snapshot_bytes_peak", 0)) if isinstance(backend_tel, dict) else 0
        )
        return {
            "backend": self.backend_name,
            "kv_cache_bytes": self.kv_cache.memory_bytes(),
            "shared_kv_cache_bytes": self.shared_kv_cache.memory_bytes() if self.shared_kv_cache is not None else 0,
            "cuda_graph_captures": self._graph_captures,
            "cuda_graph_replays": self._graph_replays,
            "cuda_graph_non_boundary_replays": self._graph_non_boundary_replays,
            "cuda_graph_boundary_replays": self._graph_boundary_replays,
            "cuda_graph_multi_anchor": bool(self._graph_multi_anchor or self._bucket_graphs),
            "cuda_graph_contiguous": self._graph_contiguous,
            "cuda_graph_fixed_kv_len": self._graph_fixed_kv_len,
            "cg_replay_frac": round(cg_replay_frac, 6),
            "cg_bucket_replays_by_size": {
                str(k): int(v) for k, v in sorted(self._cg_bucket_replays_by_size.items())
            },
            "cg_eager_fallback_steps": int(self._cg_eager_fallback_steps),
            "cg_single_anchor_replays": int(self._cg_single_anchor_replays),
            "cg_graph_pool_vram_gib": round(float(self._cg_graph_pool_bytes) / (1024.0 ** 3), 6),
            "cg_bucket_capture_ms": round(float(self._cg_bucket_capture_ms), 4),
            "prefill_cg_chunk_size": int(self._prefill_cg_s),
            "prefill_cg_replays": int(self._prefill_cg_replays),
            "prefill_cg_eager_fallbacks": int(self._prefill_cg_eager_fallbacks),
            "single_anchor_fastpath": bool(self.single_anchor_fastpath),
            "active_rollback_checkpoints": len(self._rollback_checkpoints),
            "cow_write_commits": cow_write_commits,
            "cow_snapshot_bytes_peak": cow_snapshot_bytes_peak,
            "n_spills": int(get_max_kernel_spills()),
            "async_promotions": 0,
            "async_promo_sync_ms": 0.0,
            "lru_evictions": int(self.shared_kv_cache.lru_evictions) if self.shared_kv_cache is not None else 0,
            "prefix_lru_capacity": (
                self.shared_kv_cache.max_cached_prefixes if self.shared_kv_cache is not None else None
            ),
            "ttt": backend_tel,
        }

    def close(self) -> None:
        """Release CUDA graphs, KV cache, and TTT pools cleanly (avoids INC-012 OOM)."""
        if self.ttt_backend is not None:
            try:
                self.reset_serving_state(keep_cuda_graphs=False)
            except Exception:
                self.release_cuda_graph()
        else:
            self.release_cuda_graph()
        self._promo_stream = None
        self._promo_event = None
        self._chunked_prefill_buf.clear()
        self._rollback_checkpoints.clear()
        self._detached_dual_prefixes.clear()
        self._pinned_prefix_anchors.clear()
        self._detached_owner_to_prefix.clear()
        self._detached_cow_prefix_tails.clear()
        self._detached_dense_prefixes.clear()
        self._attached_prefix_meta.clear()
        self.kv_cache = None  # type: ignore[assignment]
        self.shared_kv_cache = None
        self.ttt_backend = None
        self._select_ttt_docs.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

