"""RadixAnchorPool, DualPagePool, RollbackCheckpoint, and DualPageStateManager for DualPage."""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from .config import DualPageConfig
from .kernels.flash_dual_ttt import (
    TRITON_AVAILABLE,
    advance_chunk_pointers,
    flash_dual_ttt,
    paged_anchor_bf16_readout,
    paged_primal_bf16_ptr_readout,
    paged_primal_block_gemm_ptr,
    paged_primal_fp32_ptr_readout,
    paged_primal_fp32_readout,
    recommended_split_t,
    streaming_conv1d_stage_update,
)
from .reference import compute_chunk_eta_eff, intra_chunk_conv1d


def reference_decay_ttt_sequential(
    w_down_0: torch.Tensor,
    z_seq: torch.Tensor,
    t_seq: torch.Tensor,
    conv_w: Optional[torch.Tensor],
    chunk_size: int,
    ttt_lr: float = 3.0,
    decay_gamma: float = 1.0,
    *,
    proj_w: Optional[torch.Tensor] = None,
    chunk_etas: Optional[Sequence[float]] = None,
    track: str = "T1",
    clip_norm: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact dense FP32 sequential reference for Decay-TTT / LaCT.

    Recurrence across logical chunks `p = 0, 1, ...` (read-old-within-chunk):
        O_p = Z_p @ W_p^T
        W_{p+1} = decay_gamma * W_p + eta_p * V_p^T @ Z_p
    where `Y_p = intra_chunk_conv1d(T_p, conv_w)` (if `conv_w` is provided else `T_p`)
    and `V_p = Y_p @ proj_w` (if `proj_w` is provided else `Y_p`).

    Returns:
        `(outputs [S, d_model], final_w [d_model, d_ff])` in FP32.
    """
    gamma = float(decay_gamma)
    if not (0.0 < gamma <= 1.0):
        raise ValueError(f"decay_gamma must be in (0, 1], got {decay_gamma}")
    c_size = int(chunk_size)
    if c_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    w = w_down_0.float().clone()
    S = int(z_seq.shape[0])
    d_model = int(w.shape[0])
    if S == 0:
        return z_seq.new_empty((0, d_model), dtype=torch.float32), w

    num_full_chunks = S // c_size
    rem = S % c_size
    pw_f = proj_w.float() if proj_w is not None else None
    outs: List[torch.Tensor] = []

    for c_idx in range(num_full_chunks):
        s0 = c_idx * c_size
        s1 = s0 + c_size
        z_c = z_seq[s0:s1]
        t_c = t_seq[s0:s1]

        outs.append(z_c.float() @ w.T)

        y_c = intra_chunk_conv1d(t_c, conv_w) if conv_w is not None else t_c
        v_c = (y_c.float() @ pw_f) if pw_f is not None else y_c.float()
        if chunk_etas is not None:
            eta_c = float(chunk_etas[c_idx])
        else:
            eta_c = compute_chunk_eta_eff(
                v_chunk=v_c,
                z_chunk=z_c,
                ttt_lr=ttt_lr,
                track=track,
                clip_norm=clip_norm,
            )
        w = gamma * w
        if eta_c != 0.0:
            w = w + eta_c * (v_c.T @ z_c.float())

    if rem > 0:
        z_tail = z_seq[num_full_chunks * c_size :]
        outs.append(z_tail.float() @ w.T)

    return torch.cat(outs, dim=0), w


@dataclass
class AnchorEntry:
    """Read-only Primal Anchor entry in RadixAnchorPool."""

    anchor_id: int
    prefix_key: Tuple[Any, ...]
    parent_id: int
    num_prefix_chunks: int
    # List of [d_model, d_ff] tensors per TTT layer.
    # For anchor 0: BF16 base W_0.
    # For anchor > 0 in T1: BF16 full W_a.
    # For anchor > 0 in T2 (is_delta_fp32=True): FP32 delta_a = W_a - W_0 (immune to BF16 swamping).
    layer_tensors: List[torch.Tensor]
    is_delta_fp32: bool = False
    refcount: int = 0
    last_used_ts: float = field(default_factory=time.monotonic)


class RadixAnchorPool:
    """Prefix-hash radix pool of shared read-only Primal Anchor matrices W_a.

    Anchor 0 is always the frozen pretrained base weight W_0 (pinned, never evicted).
    Named prefix anchors (`prefix_key != ()`) remain cached when refcount reaches 0
    for LRU reuse; unnamed private promoted anchors (`prefix_key == ()`) are reclaimed
    immediately on `release()` via CUDA-Event gated deferred free (zero zombie buildup,
    zero dangling GPU pointers; #3-H2, #4-L16).
    """

    def __init__(
        self,
        w_down_0_layers: Sequence[torch.Tensor],
        max_anchors: int = 16,
    ) -> None:
        if max_anchors < 1:
            raise ValueError(f"max_anchors must be >= 1, got {max_anchors}")
        self.max_anchors = int(max_anchors)
        self.num_ttt_layers = len(w_down_0_layers)
        self._anchors: Dict[int, AnchorEntry] = {}
        self._prefix_index: Dict[Tuple[Any, ...], int] = {}
        self._next_id: int = 1
        # CUDA-Event gated deferred free queue: list of (cuda_event_or_None, layer_tensors)
        self._deferred_frees: List[Tuple[Optional[Any], List[torch.Tensor]]] = []
        self._reclaimed_private_anchors: int = 0
        self._deferred_reclaimed_count: int = 0
        self._lru_evictions: int = 0

        # Anchor 0: frozen base weights W_0 (zero-copy reference, pinned)
        base_entry = AnchorEntry(
            anchor_id=0,
            prefix_key=(),
            parent_id=0,
            num_prefix_chunks=0,
            layer_tensors=[w.detach() for w in w_down_0_layers],
            is_delta_fp32=False,
            refcount=1,  # pinned
        )
        self._anchors[0] = base_entry
        self._prefix_index[()] = 0

    @property
    def base_weights(self) -> List[torch.Tensor]:
        return self._anchors[0].layer_tensors

    def _enqueue_deferred_free(self, layer_tensors: List[torch.Tensor]) -> None:
        """Retire evicted/released anchor tensors safely after in-flight GPU work finishes."""
        self.poll_deferred_frees()
        if not layer_tensors:
            return
        first_cuda = next((t for t in layer_tensors if t.is_cuda), None)
        if first_cuda is not None and torch.cuda.is_available():
            try:
                is_capturing = bool(torch.cuda.is_current_stream_capturing())
            except Exception:
                is_capturing = False
            if not is_capturing:
                ev = torch.cuda.Event()
                ev.record(torch.cuda.current_stream(device=first_cuda.device))
                self._deferred_frees.append((ev, layer_tensors))
                return
            self._deferred_frees.append((None, layer_tensors))
            return
        # CPU / meta tensors have no async GPU reader; drop immediately
        self._deferred_reclaimed_count += 1

    def poll_deferred_frees(self, *, force_sync: bool = False) -> int:
        """Reclaim retired anchor tensors whose CUDA Events have completed (#4-L16)."""
        if not self._deferred_frees:
            return 0
        remaining: List[Tuple[Optional[Any], List[torch.Tensor]]] = []
        reclaimed = 0
        for ev, tensors in self._deferred_frees:
            if ev is None:
                if force_sync:
                    reclaimed += 1
                else:
                    remaining.append((ev, tensors))
                continue
            if force_sync:
                ev.synchronize()
                reclaimed += 1
            elif ev.query():
                reclaimed += 1
            else:
                remaining.append((ev, tensors))
        self._deferred_frees = remaining
        self._deferred_reclaimed_count += reclaimed
        return reclaimed

    def deferred_free_bytes(self) -> int:
        total = 0
        for _, tensors in self._deferred_frees:
            for t in tensors:
                total += t.numel() * t.element_size()
        return total

    def get(self, anchor_id: int) -> AnchorEntry:
        if anchor_id not in self._anchors:
            raise KeyError(f"Unknown anchor_id {anchor_id}")
        entry = self._anchors[anchor_id]
        entry.last_used_ts = time.monotonic()
        return entry

    def lookup_longest_prefix(self, prefix_key: Optional[Tuple[Any, ...]]) -> Tuple[int, int]:
        """Find deepest matching anchor in the prefix radix index.

        Returns `(anchor_id, matched_prefix_len)`.
        """
        if not prefix_key:
            return 0, 0
        for length in range(len(prefix_key), 0, -1):
            sub = prefix_key[:length]
            aid = self._prefix_index.get(sub)
            if aid is not None and aid in self._anchors:
                self._anchors[aid].last_used_ts = time.monotonic()
                return aid, length
        return 0, 0

    def acquire(self, anchor_id: int) -> None:
        entry = self.get(anchor_id)
        if anchor_id != 0:
            entry.refcount += 1

    def release(self, anchor_id: int) -> None:
        """Decrement refcount and immediately reclaim unnamed private anchors at refcount 0."""
        self.poll_deferred_frees()
        if anchor_id == 0:
            return
        entry = self._anchors.get(anchor_id)
        if entry is None:
            return
        entry.refcount = max(0, entry.refcount - 1)
        entry.last_used_ts = time.monotonic()
        if entry.refcount == 0 and not entry.prefix_key:
            # Unnamed private promoted anchor can never hit prefix cache -> immediate pop (#3-H2)
            popped = self._anchors.pop(anchor_id, None)
            if popped is not None:
                self._reclaimed_private_anchors += 1
                self._enqueue_deferred_free(popped.layer_tensors)

    def is_prefix_unreferenced(self, prefix_key: Tuple[Any, ...]) -> bool:
        """Return True iff `prefix_key` is absent or has refcount == 0."""
        key = tuple(prefix_key)
        aid = self._prefix_index.get(key)
        if aid is None or aid == 0:
            return True
        entry = self._anchors.get(aid)
        return entry is None or entry.refcount == 0

    def evict_prefix(self, prefix_key: Tuple[Any, ...]) -> Optional[int]:
        """Evict a specific named prefix anchor iff its refcount == 0 (never evicts active)."""
        self.poll_deferred_frees()
        key = tuple(prefix_key)
        aid = self._prefix_index.get(key)
        if aid is None or aid == 0:
            return None
        entry = self._anchors.get(aid)
        if entry is None:
            self._prefix_index.pop(key, None)
            return None
        if entry.refcount > 0:
            return None
        self._anchors.pop(aid, None)
        if self._prefix_index.get(key) == aid:
            self._prefix_index.pop(key, None)
        self._lru_evictions += 1
        self._enqueue_deferred_free(entry.layer_tensors)
        return aid

    def evict_one_lru(self) -> Optional[int]:
        """Evict the least-recently-used unreferenced anchor (refcount == 0, id != 0)."""
        self.poll_deferred_frees()
        candidates = [
            e for aid, e in self._anchors.items() if aid != 0 and e.refcount == 0
        ]
        if not candidates:
            return None
        victim = min(candidates, key=lambda e: e.last_used_ts)
        self._anchors.pop(victim.anchor_id, None)
        if victim.prefix_key and self._prefix_index.get(victim.prefix_key) == victim.anchor_id:
            self._prefix_index.pop(victim.prefix_key, None)
        self._lru_evictions += 1
        self._enqueue_deferred_free(victim.layer_tensors)
        return victim.anchor_id

    def evict_unreferenced(self) -> int:
        """Evict all anchors with refcount == 0 (excluding pinned anchor 0)."""
        count = 0
        while self.evict_one_lru() is not None:
            count += 1
        return count

    def reset(self) -> None:
        """Clear all non-base anchors and flush deferred frees (used by reset_serving_state)."""
        base_entry = self._anchors[0]
        base_entry.refcount = 1
        base_entry.last_used_ts = time.monotonic()
        for aid in list(self._anchors.keys()):
            if aid != 0:
                popped = self._anchors.pop(aid, None)
                if popped is not None:
                    self._enqueue_deferred_free(popped.layer_tensors)
        self._prefix_index = {(): 0}
        self._next_id = 1
        self._lru_evictions = 0
        self.poll_deferred_frees(force_sync=True)
        self._deferred_frees.clear()

    def register_anchor(
        self,
        layer_tensors: List[torch.Tensor],
        *,
        prefix_key: Optional[Tuple[Any, ...]] = None,
        parent_id: int = 0,
        num_prefix_chunks: int = 0,
        is_delta_fp32: bool = False,
        acquire_ref: bool = True,
    ) -> int:
        """Register a new read-only Primal Anchor or reuse an existing prefix match."""
        self.poll_deferred_frees()
        key = tuple(prefix_key) if prefix_key else ()
        if key and key in self._prefix_index:
            existing_id = self._prefix_index[key]
            if existing_id in self._anchors:
                if acquire_ref:
                    self.acquire(existing_id)
                return existing_id

        while len(self._anchors) >= self.max_anchors:
            evicted = self.evict_one_lru()
            if evicted is None:
                raise RuntimeError(
                    f"RadixAnchorPool full (max_anchors={self.max_anchors}) "
                    "and all anchors are actively referenced."
                )

        aid = self._next_id
        self._next_id += 1
        entry = AnchorEntry(
            anchor_id=aid,
            prefix_key=key,
            parent_id=parent_id,
            num_prefix_chunks=num_prefix_chunks,
            layer_tensors=[t.detach() for t in layer_tensors],
            is_delta_fp32=is_delta_fp32,
            refcount=1 if acquire_ref else 0,
        )
        self._anchors[aid] = entry
        if key:
            self._prefix_index[key] = aid
        return aid

    def memory_bytes(self, include_base: bool = False) -> int:
        total = 0
        for aid, entry in self._anchors.items():
            if aid == 0 and not include_base:
                continue
            for t in entry.layer_tensors:
                total += t.numel() * t.element_size()
        return total

    def stats(self) -> Dict[str, Any]:
        return {
            "num_anchors": len(self._anchors),
            "max_anchors": self.max_anchors,
            "non_base_anchors": len(self._anchors) - 1,
            "refcounts": {aid: e.refcount for aid, e in self._anchors.items()},
            "non_base_bytes": self.memory_bytes(include_base=False),
            "total_bytes_with_base": self.memory_bytes(include_base=True),
            "deferred_free_count": len(self._deferred_frees),
            "deferred_free_bytes": self.deferred_free_bytes(),
            "reclaimed_private_anchors": self._reclaimed_private_anchors,
            "deferred_reclaimed_count": self._deferred_reclaimed_count,
            "lru_evictions": self._lru_evictions,
        }


class DualPagePool:
    """Pre-allocated GPU/CPU pool of immutable Dual pages + CUDA-Graph device tables.

    Allocates `pool_size + 1` physical pages, permanently reserving `dummy_pid = pool_size`
    outside `_free_list` and initializing `page_table[pad_slot, :] = dummy_pid` (as well as
    all unassigned page_table entries) so bucketed CUDA Graph padding slots (`pad_slot =
    max_batch_size`) can NEVER dirty-write physical page `0` (#4-H2).
    """

    def __init__(
        self,
        config: DualPageConfig,
        device: torch.device,
        dtype: Optional[torch.dtype] = None,
        shared_y_bank: Optional[bool] = None,
    ) -> None:
        self.config = config
        self.device = device
        self.dtype = config.torch_dtype if dtype is None else dtype
        self.num_ttt_layers = config.num_ttt_layers
        self.pool_size = int(config.page_pool_size)
        self.dummy_pid = self.pool_size
        self.allocated_pool_size = self.pool_size + 1
        self.chunk_size = config.chunk_size
        self.page_size = config.effective_physical_page_size
        self.subpages_per_chunk = config.subpages_per_chunk
        self.max_batch = int(config.max_batch_size)
        self.pad_slot = self.max_batch
        self.max_slots = self.max_batch + 1
        self.max_pages = config.max_pages_per_request
        self.max_chunks = max(1, (self.max_pages // self.subpages_per_chunk) + 2)

        # Page storage (physical page size P_phys divides logical chunk size C_ttt):
        # Last page index `dummy_pid = pool_size` is permanently reserved for pad_slot (#4-H2).
        # Z_pages: [num_ttt_layers, pool_size + 1, P_phys, d_ff]
        self.z_pages = torch.zeros(
            (self.num_ttt_layers, self.allocated_pool_size, self.page_size, config.d_ff),
            device=device,
            dtype=self.dtype,
        )
        # Y_pages: single shared bank only when input_embed shares conv_w across layers
        use_shared_y = (
            (config.ttt_target == "input_embed")
            if shared_y_bank is None
            else bool(shared_y_bank)
        )
        self.num_y_banks = 1 if use_shared_y else self.num_ttt_layers
        self.y_pages = torch.zeros(
            (self.num_y_banks, self.allocated_pool_size, self.page_size, config.d_model),
            device=device,
            dtype=self.dtype,
        )
        # Per-page effective learning rate scalar (FP32)
        self.eta_pages = torch.full(
            (self.num_ttt_layers, self.allocated_pool_size),
            float(config.ttt_lr),
            device=device,
            dtype=torch.float32,
        )
        # Per-request per-logical-chunk eta table (used by Select-TTT shared Dual chains)
        self.slot_eta_table = torch.full(
            (self.max_slots, self.max_chunks),
            float(config.ttt_lr),
            device=device,
            dtype=torch.float32,
        )

        # Fixed-address per-slot device metadata tables for 100% static CUDA Graph capture.
        # Initialized to `dummy_pid` so pad_slot and unassigned entries never touch page 0!
        self.page_table = torch.full(
            (self.max_slots, self.max_pages),
            self.dummy_pid,
            device=device,
            dtype=torch.int32,
        )
        self.num_committed_pages = torch.zeros(
            (self.max_slots,), device=device, dtype=torch.int32
        )
        self.anchor_ids = torch.zeros((self.max_slots,), device=device, dtype=torch.int32)
        self.anchor_slab_ids = torch.zeros((self.max_slots,), device=device, dtype=torch.int32)
        self.chunk_pos = torch.zeros((self.max_slots,), device=device, dtype=torch.int32)

        # 4-token sliding history for exact streaming 5-tap intra-chunk Conv1D
        self.t_hist = torch.zeros(
            (self.num_y_banks, self.max_slots, 4, config.d_model),
            device=device,
            dtype=self.dtype,
        )

        # Pre-allocated FlashDualTTT scratch buffers (zero dynamic allocation in hot path).
        flat_rows = max(512, self.max_slots * max(int(config.split_t), 4))
        self.partial_flat = torch.empty(
            (flat_rows, config.d_model),
            device=device,
            dtype=torch.float32,
        )
        self.partial_buf = self.partial_flat[: self.max_slots * config.split_t].view(
            self.max_slots, config.split_t, config.d_model
        )
        self.dual_out_buf = torch.empty(
            (self.max_slots, config.d_model),
            device=device,
            dtype=torch.float32,
        )

        # Host-side page refcount & free list (usable pages [0 .. pool_size - 1] only;
        # `dummy_pid = pool_size` is NEVER placed into `_free_list`).
        self._refcount: List[int] = [0] * self.pool_size
        self._free_list: List[int] = list(range(self.pool_size - 1, -1, -1))

        # Pure-CPU shadow counters per slot (eliminates hot-path `.item()` GPU syncs)
        self.shadow_committed_pages: List[int] = [0] * self.max_slots
        self.shadow_chunk_pos: List[int] = [0] * self.max_slots

    def y_bank_idx(self, layer_idx: int) -> int:
        return 0 if self.num_y_banks == 1 else layer_idx

    def alloc_page(self, eta_init: Optional[float] = None) -> int:
        if not self._free_list:
            raise RuntimeError(
                f"DualPagePool exhausted (page_pool_size={self.pool_size}). "
                "Promote long branches or increase page_pool_size."
            )
        pid = self._free_list.pop()
        self._refcount[pid] = 1
        eta_val = float(self.config.ttt_lr if eta_init is None else eta_init)
        if self.eta_pages.device.type != "meta":
            self.eta_pages[:, pid].fill_(eta_val)
        return pid

    def incref(self, pid: int) -> None:
        if pid == self.dummy_pid:
            return
        if pid < 0 or pid >= self.pool_size or self._refcount[pid] <= 0:
            raise RuntimeError(f"Attempting to incref unallocated page {pid}")
        self._refcount[pid] += 1

    def decref(self, pid: int) -> None:
        if pid == self.dummy_pid:
            return
        if pid < 0 or pid >= self.pool_size or self._refcount[pid] <= 0:
            return
        self._refcount[pid] -= 1
        if self._refcount[pid] == 0:
            self._free_list.append(pid)

    @property
    def num_free_pages(self) -> int:
        return len(self._free_list)

    @property
    def num_used_pages(self) -> int:
        return self.pool_size - len(self._free_list)

    @property
    def pool_util_frac(self) -> float:
        """Pure-CPU Dual page pool utilization (`used_subpages / total_subpages`), 0 GPU sync."""
        if self.pool_size <= 0:
            return 0.0
        return float(self.num_used_pages) / float(self.pool_size)

    def reset_pad_slot(self) -> None:
        """Vectorized reset of dedicated `pad_slot` metadata -> `dummy_pid` & zero counters."""
        ps = self.pad_slot
        if self.page_table.device.type != "meta":
            self.page_table[ps, :].fill_(self.dummy_pid)
            self.num_committed_pages[ps] = 0
            self.chunk_pos[ps] = 0
            self.anchor_ids[ps] = 0
            self.anchor_slab_ids[ps] = 0
            self.t_hist[:, ps].zero_()
            self.slot_eta_table[ps].fill_(float(self.config.ttt_lr))
        self.shadow_committed_pages[ps] = 0
        self.shadow_chunk_pos[ps] = 0

    def reset(self) -> None:
        """Reset all page refcounts, free list, device tables, shadow arrays, and pad_slot."""
        self._refcount = [0] * self.pool_size
        self._free_list = list(range(self.pool_size - 1, -1, -1))
        self.shadow_committed_pages = [0] * self.max_slots
        self.shadow_chunk_pos = [0] * self.max_slots
        if self.page_table.device.type != "meta":
            self.page_table.fill_(self.dummy_pid)
            self.num_committed_pages.zero_()
            self.anchor_ids.zero_()
            self.anchor_slab_ids.zero_()
            self.chunk_pos.zero_()
            self.t_hist.zero_()
            self.eta_pages.fill_(float(self.config.ttt_lr))
            self.slot_eta_table.fill_(float(self.config.ttt_lr))

    def memory_bytes(self) -> int:
        tensors = (
            self.z_pages,
            self.y_pages,
            self.eta_pages,
            self.slot_eta_table,
            self.page_table,
            self.num_committed_pages,
            self.anchor_ids,
            self.anchor_slab_ids,
            self.chunk_pos,
            self.t_hist,
            self.partial_flat,
            self.dual_out_buf,
        )
        return sum(t.numel() * t.element_size() for t in tensors)


@dataclass
class RollbackCheckpoint:
    """Bit-exact 5-state rollback checkpoint for DualPageStateManager (#4-H7).

    Holds pinned refcounts on `anchor_id` and every `pid` in `committed_pids` until
    `release_rollback_checkpoint(ckpt)` is invoked (idempotent).
    """

    req_id: int
    slot_id: int
    # State (1): Anchor, committed page IDs, chunk_pos, and partial tail staging slices
    anchor_id: int
    prefix_key: Tuple[Any, ...]
    mode: str
    committed_pids: List[int]
    num_committed_pages: int
    chunk_pos: int
    z_tail_slice: torch.Tensor
    y_tail_slice: torch.Tensor
    # State (2): 5-tap Conv1D sliding window history [num_y_banks, 4, d_model]
    t_hist: torch.Tensor
    # State (3): Full eta state (slot_eta_table, per-layer slot_eta, base eta caches, pinned eta_pages)
    slot_eta_row: torch.Tensor
    slot_eta_by_layer_rows: Optional[List[torch.Tensor]]
    custom_eta_flag: bool
    base_etas_shared: Optional[List[float]]
    base_etas_by_layer: Optional[List[List[float]]]
    pinned_eta_pages: torch.Tensor
    # State (4): CPU shadow counters
    shadow_committed_pages: int
    shadow_chunk_pos: int
    # Refcount release guard
    released: bool = False


@dataclass
class _RequestMeta:
    """Host-side bookkeeping for an active request slot."""

    req_id: int
    slot_id: int
    anchor_id: int
    # Logical page list currently assigned to page_table[slot_id, :len(assigned_pages)].
    # Indices [0 : committed_count) are committed immutable pages;
    # index committed_count is the active staging page; indices > committed_count are pre-reserved.
    assigned_pages: List[int] = field(default_factory=list)
    # Shadow copy of committed count synced only on management ops (not in CUDA Graph hot path)
    last_known_committed: int = 0
    prefix_key: Tuple[Any, ...] = ()
    mode: str = "dual"  # "dual" | "primal"


class DualPageStateManager:
    """Full lifecycle controller for DualPage Primal-Dual Fast-Weight Virtualization."""

    def __init__(
        self,
        config: DualPageConfig,
        w_down_0_layers: Sequence[torch.Tensor],
        conv_w_layers: Sequence[torch.Tensor],
        proj_w_layers: Optional[Sequence[Optional[torch.Tensor]]] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        if len(w_down_0_layers) != config.num_ttt_layers:
            raise ValueError(
                f"Expected {config.num_ttt_layers} w_down_0 layers, got {len(w_down_0_layers)}"
            )
        if len(conv_w_layers) != config.num_ttt_layers:
            raise ValueError(
                f"Expected {config.num_ttt_layers} conv_w layers, got {len(conv_w_layers)}"
            )

        self.config = config
        self.device = w_down_0_layers[0].device if device is None else device
        self.dtype = config.torch_dtype if dtype is None else dtype
        self.num_ttt_layers = config.num_ttt_layers

        self.w_down_0 = [
            w.detach().to(device=self.device, dtype=self.dtype).contiguous()
            for w in w_down_0_layers
        ]
        self.conv_w = [c.detach().to(device=self.device, dtype=self.dtype) for c in conv_w_layers]
        if proj_w_layers is None or not config.ttt_proj:
            self.proj_w: List[Optional[torch.Tensor]] = [None] * self.num_ttt_layers
            self.proj_w_fp32: List[Optional[torch.Tensor]] = [None] * self.num_ttt_layers
        else:
            self.proj_w = [
                (p.detach().to(device=self.device, dtype=self.dtype) if p is not None else None)
                for p in proj_w_layers
            ]
            if config.fp32_proj_readout or config.track == "T2":
                self.proj_w_fp32 = [
                    (p.float() if p is not None else None)
                    for p in self.proj_w
                ]
            else:
                self.proj_w_fp32 = [None] * self.num_ttt_layers

        self.anchor_pool = RadixAnchorPool(
            w_down_0_layers=self.w_down_0,
            max_anchors=config.anchor_pool_size,
        )
        shared_conv = all(torch.equal(self.conv_w[0], cw_l) for cw_l in self.conv_w[1:])
        shared_y_bank = (config.ttt_target == "input_embed") and shared_conv
        self.shared_conv = shared_conv
        self.page_pool = DualPagePool(
            config=config,
            device=self.device,
            dtype=self.dtype,
            shared_y_bank=shared_y_bank,
        )
        self.max_slots: int = self.page_pool.max_slots
        self.pad_slot: int = self.page_pool.pad_slot

        # Static <4 KB device pointer table for zero-sync multi-anchor CUDA Graphs
        # (replaces legacy multi-anchor slab; Track T1 stores W_a pointer [W_0 for anchor 0],
        # Track T2 stores delta_fp32 pointer [0 for anchor 0]; pad_slot/free slots always 0).
        self.anchor_ptrs = torch.zeros(
            (self.num_ttt_layers, self.max_slots),
            device=self.device,
            dtype=torch.int64,
        )
        self._anchor_tensor_refs: List[List[Optional[torch.Tensor]]] = [
            [None] * self.max_slots for _ in range(self.num_ttt_layers)
        ]
        # Lazy secondary pointer table only if a Track T2 delta anchor is mixed into a T1 manager
        self.delta_ptrs: Optional[torch.Tensor] = None
        self._delta_tensor_refs: Optional[List[List[Optional[torch.Tensor]]]] = None
        self._has_any_delta_fp32_anchor: bool = False

        # Deprecated legacy multi-anchor slab fields (kept None; never allocated on hot path)
        self.anchor_slab: Optional[torch.Tensor] = None
        self.delta_slab: Optional[torch.Tensor] = None
        self._anchor_to_slab: Dict[int, int] = {0: 0}
        self._free_slab_slots: List[int] = list(range(config.anchor_pool_size - 1, 0, -1))

        # Round 3: Decay-TTT / LaCT chunked exponential inter-chunk decay
        self._decay_gamma: float = float(config.ttt_decay_gamma)
        self._use_decay: bool = self._decay_gamma < 1.0

        # Per-request slot eta state (activated on set_request_chunk_etas, set_shared_dual_chain,
        # or automatically when ttt_decay_gamma < 1.0)
        self._use_slot_eta: bool = self._use_decay
        self._slot_eta_by_layer: Optional[List[torch.Tensor]] = None
        if self._use_decay and self.config.track == "T2":
            self._ensure_slot_eta_by_layer()
        self._custom_eta_slots: Dict[int, bool] = {}
        # Host-side undecayed base eta caches (touched ONLY on management ops, never in CUDA Graph)
        self._slot_base_etas_shared: Dict[int, List[float]] = {}
        self._slot_base_etas_by_layer: Dict[int, List[List[float]]] = {}
        self._last_installed_skip_stats: Optional[Dict[str, Any]] = None

        self._free_slots: List[int] = list(range(config.max_batch_size - 1, -1, -1))
        self._requests: Dict[int, _RequestMeta] = {}
        self._slot_to_req: Dict[int, int] = {}
        self._active_checkpoints: List[RollbackCheckpoint] = []

        # Strict round0 (prefill) vs round1plus (decode) runtime telemetry
        self._round0 = {
            "prefill_calls": 0,
            "prefill_tokens": 0,
            "prefill_chunks": 0,
            "prefill_primal_entries": 0,
            "prefill_dual_entries": 0,
        }
        self._round1plus = {
            "dual_decode_steps": 0,
            "primal_decode_steps": 0,
            "zero_flop_commits": 0,
            "promotions": 0,
            "rollbacks": 0,
            "forks": 0,
            "zero_skipped_chunks": 0,
            "total_candidate_chunks": 0,
        }
        self._used_triton_kernel = False
        self._used_pytorch_fallback = False

    def _get_meta(self, req_id: int) -> _RequestMeta:
        if req_id not in self._requests:
            raise KeyError(f"Request {req_id} is not registered")
        return self._requests[req_id]

    def get_slot_id(self, req_id: int) -> int:
        return self._get_meta(req_id).slot_id

    def get_anchor_id(self, req_id: int) -> int:
        return self._get_meta(req_id).anchor_id

    def get_batch_single_anchor_id(self, req_ids: Sequence[int]) -> Optional[int]:
        """Return shared `anchor_id` if all active `req_ids` share one anchor, else `None`."""
        anchors = {self._get_meta(rid).anchor_id for rid in req_ids}
        return next(iter(anchors)) if len(anchors) == 1 else None

    def get_shadow_committed_pages(self, req_id: int) -> int:
        """Pure-CPU shadow committed physical page count (0 GPU sync)."""
        meta = self._get_meta(req_id)
        return int(self.page_pool.shadow_committed_pages[meta.slot_id])

    def get_shadow_committed_chunks(self, req_id: int) -> int:
        """Pure-CPU shadow committed logical chunk count (0 GPU sync)."""
        return self.get_shadow_committed_pages(req_id) // self.page_pool.subpages_per_chunk

    def get_shadow_chunk_pos(self, req_id: int) -> int:
        """Pure-CPU shadow intra-chunk token position (0 GPU sync)."""
        meta = self._get_meta(req_id)
        return int(self.page_pool.shadow_chunk_pos[meta.slot_id])

    def advance_shadow_decode_step(self, slots: Sequence[int]) -> List[int]:
        """Advance CPU shadow counters for one decode step (0 GPU sync; skips `pad_slot`).

        Returns the list of active slots that crossed a chunk boundary commit on this step.
        """
        C = self.config.chunk_size
        sub = self.page_pool.subpages_per_chunk
        pad = self.pad_slot
        committed_slots: List[int] = []
        for s in slots:
            si = int(s)
            if si == pad or si < 0 or si >= self.max_slots:
                continue
            new_pos = self.page_pool.shadow_chunk_pos[si] + 1
            if new_pos >= C:
                self.page_pool.shadow_chunk_pos[si] = 0
                self.page_pool.shadow_committed_pages[si] += sub
                committed_slots.append(si)
                rid = self._slot_to_req.get(si)
                if rid is not None:
                    self._requests[rid].last_known_committed = self.page_pool.shadow_committed_pages[si]
                    self._round1plus["zero_flop_commits"] += 1
            else:
                self.page_pool.shadow_chunk_pos[si] = new_pos
        return committed_slots

    def sync_shadow_from_device(self, slots: Optional[Sequence[int]] = None) -> None:
        """Synchronize CPU shadow counters from device tensors (management op outside CG)."""
        target_slots = (
            [m.slot_id for m in self._requests.values()]
            if slots is None
            else [int(s) for s in slots]
        )
        for s in target_slots:
            if s == self.pad_slot:
                self.page_pool.shadow_committed_pages[s] = 0
                self.page_pool.shadow_chunk_pos[s] = 0
                continue
            m = int(self.page_pool.num_committed_pages[s].item())
            pos = int(self.page_pool.chunk_pos[s].item())
            self.page_pool.shadow_committed_pages[s] = m
            self.page_pool.shadow_chunk_pos[s] = pos
            rid = self._slot_to_req.get(s)
            if rid is not None:
                self._requests[rid].last_known_committed = m

    def get_num_committed_pages(self, req_id: int, *, use_shadow: bool = False) -> int:
        meta = self._get_meta(req_id)
        if use_shadow:
            return int(self.page_pool.shadow_committed_pages[meta.slot_id])
        val = int(self.page_pool.num_committed_pages[meta.slot_id].item())
        meta.last_known_committed = val
        self.page_pool.shadow_committed_pages[meta.slot_id] = val
        return val

    def get_num_committed_chunks(self, req_id: int, *, use_shadow: bool = False) -> int:
        return self.get_num_committed_pages(req_id, use_shadow=use_shadow) // self.page_pool.subpages_per_chunk

    def get_chunk_pos(self, req_id: int, *, use_shadow: bool = False) -> int:
        meta = self._get_meta(req_id)
        if use_shadow:
            return int(self.page_pool.shadow_chunk_pos[meta.slot_id])
        val = int(self.page_pool.chunk_pos[meta.slot_id].item())
        self.page_pool.shadow_chunk_pos[meta.slot_id] = val
        return val

    # ------------------------------------------------------------------
    # Static <4 KB device pointer table & CUDA-Event deferred reclamation
    # ------------------------------------------------------------------
    def _sync_req_anchor_ptrs(self, meta: _RequestMeta) -> None:
        """Update static device `anchor_ptrs[:, slot]` and CPU `_anchor_tensor_refs` outside CG."""
        slot = meta.slot_id
        aid = meta.anchor_id
        entry = self.anchor_pool.get(aid)
        if self.config.track == "T2":
            if aid == 0 or not entry.is_delta_fp32:
                self.anchor_ptrs[:, slot] = 0
                for l in range(self.num_ttt_layers):
                    self._anchor_tensor_refs[l][slot] = None
            else:
                for l in range(self.num_ttt_layers):
                    t = entry.layer_tensors[l]
                    if not t.is_contiguous():
                        t = t.contiguous()
                        entry.layer_tensors[l] = t
                    self.anchor_ptrs[l, slot] = int(t.data_ptr())
                    self._anchor_tensor_refs[l][slot] = t
        else:
            # Track T1: anchor_ptrs stores W_a pointer (W_0 for anchor 0); pad_slot/free slots stay 0
            if aid == 0 or not entry.is_delta_fp32:
                for l in range(self.num_ttt_layers):
                    t = self.w_down_0[l] if aid == 0 else entry.layer_tensors[l]
                    if not t.is_contiguous():
                        t = t.contiguous()
                        if aid != 0:
                            entry.layer_tensors[l] = t
                    self.anchor_ptrs[l, slot] = int(t.data_ptr())
                    self._anchor_tensor_refs[l][slot] = t
                if self.delta_ptrs is not None:
                    self.delta_ptrs[:, slot] = 0
                    assert self._delta_tensor_refs is not None
                    for l in range(self.num_ttt_layers):
                        self._delta_tensor_refs[l][slot] = None
            else:
                # Mixed T1+T2 anchor in a Track T1 manager: base W_0 in anchor_ptrs, FP32 delta in delta_ptrs
                if self.delta_ptrs is None:
                    self.delta_ptrs = torch.zeros(
                        (self.num_ttt_layers, self.max_slots),
                        device=self.device,
                        dtype=torch.int64,
                    )
                    self._delta_tensor_refs = [
                        [None] * self.max_slots for _ in range(self.num_ttt_layers)
                    ]
                self._has_any_delta_fp32_anchor = True
                assert self._delta_tensor_refs is not None
                for l in range(self.num_ttt_layers):
                    w0_l = self.w_down_0[l]
                    self.anchor_ptrs[l, slot] = int(w0_l.data_ptr())
                    self._anchor_tensor_refs[l][slot] = w0_l
                    dt = entry.layer_tensors[l]
                    if not dt.is_contiguous():
                        dt = dt.contiguous()
                        entry.layer_tensors[l] = dt
                    self.delta_ptrs[l, slot] = int(dt.data_ptr())
                    self._delta_tensor_refs[l][slot] = dt

    def _clear_slot_anchor_ptrs(self, slot: int) -> None:
        """Zero out pointer table entries and release CPU fallback refs for a slot."""
        self.anchor_ptrs[:, slot] = 0
        for l in range(self.num_ttt_layers):
            self._anchor_tensor_refs[l][slot] = None
        if self.delta_ptrs is not None:
            self.delta_ptrs[:, slot] = 0
            assert self._delta_tensor_refs is not None
            for l in range(self.num_ttt_layers):
                self._delta_tensor_refs[l][slot] = None

    def reset_pad_slot(self) -> None:
        """Vectorized reset of `pad_slot` counters, `dummy_pid` page mapping, and NULL pointers."""
        self.page_pool.reset_pad_slot()
        self._clear_slot_anchor_ptrs(self.pad_slot)

    def poll_deferred_frees(self, *, force_sync: bool = False) -> int:
        """Reclaim retired anchor tensors whose CUDA Events have completed (#4-L16)."""
        return self.anchor_pool.poll_deferred_frees(force_sync=force_sync)

    # ------------------------------------------------------------------
    # Deprecated legacy multi-anchor slab (replaced by <4 KB anchor_ptrs)
    # ------------------------------------------------------------------
    def _allocate_delta_slab(self) -> None:
        if self.delta_slab is not None:
            return
        max_a = self.config.anchor_pool_size
        self.delta_slab = torch.zeros(
            (self.num_ttt_layers, max_a, self.config.d_model, self.config.d_ff),
            device=self.device,
            dtype=torch.float32,
        )

    def _sync_slab_evictions(self) -> None:
        if self.anchor_slab is None:
            return
        live_aids = set(self.anchor_pool._anchors.keys())
        stale = [aid for aid in list(self._anchor_to_slab.keys()) if aid != 0 and aid not in live_aids]
        for aid in stale:
            slab_idx = self._anchor_to_slab.pop(aid)
            self._free_slab_slots.append(slab_idx)

    def _bind_anchor_slab_slot(self, anchor_id: int) -> int:
        if self.anchor_slab is None:
            return 0
        self._sync_slab_evictions()
        if anchor_id in self._anchor_to_slab:
            return self._anchor_to_slab[anchor_id]
        if not self._free_slab_slots:
            raise RuntimeError(
                f"Multi-anchor slab full (anchor_pool_size={self.config.anchor_pool_size})"
            )
        slab_idx = self._free_slab_slots.pop()
        self._anchor_to_slab[anchor_id] = slab_idx
        entry = self.anchor_pool.get(anchor_id)
        if entry.is_delta_fp32 and self.delta_slab is None:
            self._allocate_delta_slab()
        for l in range(self.num_ttt_layers):
            if entry.is_delta_fp32:
                self.anchor_slab[l, slab_idx].copy_(self.w_down_0[l])
                assert self.delta_slab is not None
                self.delta_slab[l, slab_idx].copy_(entry.layer_tensors[l].float())
            else:
                self.anchor_slab[l, slab_idx].copy_(entry.layer_tensors[l].to(self.dtype))
                if self.delta_slab is not None:
                    self.delta_slab[l, slab_idx].zero_()
        return slab_idx

    def _sync_req_slab_id(self, meta: _RequestMeta) -> None:
        if self.anchor_slab is None:
            return
        slab_idx = self._bind_anchor_slab_slot(meta.anchor_id)
        self.page_pool.anchor_slab_ids[meta.slot_id] = slab_idx

    def enable_multi_anchor_slab(self, allocate_delta_slab: Optional[bool] = None) -> None:
        """Deprecated: replaced by static <4 KB `anchor_ptrs` device pointer table.

        Blocked on production-sized models (> 64 MiB) to prevent +4.45..+13.36 GiB OOM bombs.
        """
        max_a = self.config.anchor_pool_size
        elem_size = torch.tensor([], dtype=self.dtype).element_size()
        est_bytes = self.num_ttt_layers * max_a * self.config.d_model * self.config.d_ff * elem_size
        if est_bytes > 64 * 1024 * 1024:
            raise RuntimeError(
                f"enable_multi_anchor_slab() is deprecated and disabled for large models "
                f"(would allocate {est_bytes / (1024.0 ** 3):.2f} GiB); use static <4 KB "
                f"`anchor_ptrs` pointer table instead."
            )
        warnings.warn(
            "enable_multi_anchor_slab() is deprecated; DualPageStateManager uses static <4 KB "
            "`anchor_ptrs` pointer table for multi_anchor_graph_safe readout.",
            DeprecationWarning,
            stacklevel=2,
        )
        if self.anchor_slab is None:
            self.anchor_slab = torch.empty(
                (self.num_ttt_layers, max_a, self.config.d_model, self.config.d_ff),
                device=self.device,
                dtype=self.dtype,
            )
            self._anchor_to_slab = {0: 0}
            self._free_slab_slots = list(range(max_a - 1, 0, -1))
            for l in range(self.num_ttt_layers):
                self.anchor_slab[l, 0].copy_(self.w_down_0[l])

        need_delta = (
            (self.config.track == "T2" or any(e.is_delta_fp32 for e in self.anchor_pool._anchors.values()))
            if allocate_delta_slab is None
            else bool(allocate_delta_slab)
        )
        if need_delta and self.delta_slab is None:
            self._allocate_delta_slab()
            assert self.delta_slab is not None
            self.delta_slab[:, 0].zero_()

        for aid in list(self.anchor_pool._anchors.keys()):
            if aid != 0:
                self._bind_anchor_slab_slot(aid)
        for meta in self._requests.values():
            self._sync_req_slab_id(meta)

    # ------------------------------------------------------------------
    # Select-TTT per-request chunk eta table helpers
    # ------------------------------------------------------------------
    def _get_base_eta_value(
        self,
        slot_id: int,
        layer_idx: int,
        chunk_idx: int,
        *,
        fallback_pid: Optional[int] = None,
    ) -> float:
        by_layer = self._slot_base_etas_by_layer.get(slot_id)
        if by_layer is not None and chunk_idx < len(by_layer[layer_idx]):
            return float(by_layer[layer_idx][chunk_idx])
        shared = self._slot_base_etas_shared.get(slot_id)
        if shared is not None and chunk_idx < len(shared):
            return float(shared[chunk_idx])
        if fallback_pid is not None:
            return float(self.page_pool.eta_pages[layer_idx, fallback_pid].item())
        return float(self.config.ttt_lr)

    def _get_effective_cpu_etas_for_slot(
        self,
        slot_id: int,
        num_chunks: int,
        layer_idx: int = 0,
    ) -> List[float]:
        """Compute host-side effective per-chunk etas without any GPU->CPU sync."""
        if num_chunks <= 0:
            return []
        by_layer = self._slot_base_etas_by_layer.get(slot_id)
        shared = self._slot_base_etas_shared.get(slot_id)
        default_lr = float(self.config.ttt_lr)
        gamma = self._decay_gamma
        use_decay = self._use_decay
        out: List[float] = []
        for c in range(num_chunks):
            if by_layer is not None and c < len(by_layer[layer_idx]):
                base = float(by_layer[layer_idx][c])
            elif shared is not None and c < len(shared):
                base = float(shared[c])
            else:
                base = default_lr
            if use_decay:
                out.append(base * (gamma ** (num_chunks - 1 - c)))
            else:
                out.append(base)
        return out

    def _record_base_eta_at(
        self,
        slot_id: int,
        layer_idx: int,
        chunk_idx: int,
        eta_val: float,
        *,
        per_layer: bool = True,
    ) -> None:
        default_lr = float(self.config.ttt_lr)
        if per_layer:
            rows = self._slot_base_etas_by_layer.get(slot_id)
            if rows is None:
                shared = self._slot_base_etas_shared.get(slot_id)
                rows = [
                    (list(shared) if shared is not None else [])
                    for _ in range(self.num_ttt_layers)
                ]
                self._slot_base_etas_by_layer[slot_id] = rows
            row = rows[layer_idx]
            while len(row) <= chunk_idx:
                row.append(default_lr)
            row[chunk_idx] = float(eta_val)
        else:
            row = self._slot_base_etas_shared.get(slot_id)
            if row is None:
                row = []
                self._slot_base_etas_shared[slot_id] = row
            while len(row) <= chunk_idx:
                row.append(default_lr)
            row[chunk_idx] = float(eta_val)

    def _refresh_slot_eta_for_decay(
        self,
        slot_id: int,
        m_chunks: int,
        *,
        committed_pids: Optional[Sequence[int]] = None,
    ) -> None:
        """Recompute exact `eta_p * gamma^(m-1-p)` into slot_eta_table from undecayed base etas."""
        if not self._use_decay:
            return
        max_c = int(self.page_pool.slot_eta_table.shape[1])
        m = max(0, min(int(m_chunks), max_c))
        gamma = self._decay_gamma
        default_lr = float(self.config.ttt_lr)
        sub = self.page_pool.subpages_per_chunk

        def _build_row(layer_idx: int) -> torch.Tensor:
            vals = [default_lr] * max_c
            by_layer = self._slot_base_etas_by_layer.get(slot_id)
            shared = self._slot_base_etas_shared.get(slot_id)
            pre_len = 0
            if by_layer is not None:
                pre_len = min(max_c, len(by_layer[layer_idx]))
            elif shared is not None:
                pre_len = min(max_c, len(shared))
            limit = max(m, pre_len)
            for c in range(limit):
                fb_pid: Optional[int] = None
                if committed_pids is not None and (c * sub) < len(committed_pids):
                    fb_pid = committed_pids[c * sub]
                base = self._get_base_eta_value(slot_id, layer_idx, c, fallback_pid=fb_pid)
                if c < m:
                    vals[c] = base * (gamma ** (m - 1 - c))
                else:
                    vals[c] = base
            return torch.tensor(vals, device=self.device, dtype=torch.float32)

        if self._slot_eta_by_layer is not None:
            for l in range(self.num_ttt_layers):
                self._slot_eta_by_layer[l][slot_id].copy_(_build_row(l))
        else:
            self.page_pool.slot_eta_table[slot_id].copy_(_build_row(0))

    def _apply_decay_to_slot_eta_device(
        self,
        slots_l: torch.Tensor,
        committed_mask: torch.Tensor,
        new_m_chunks: torch.Tensor,
    ) -> None:
        """Zero-host-sync device-side exponential decay step on chunk boundary commit."""
        max_c = int(self.page_pool.slot_eta_table.shape[1])
        cols = torch.arange(max_c, device=self.device, dtype=torch.long)[None, :]
        decay_mask = committed_mask[:, None] & (cols < (new_m_chunks[:, None] - 1))
        gamma = float(self._decay_gamma)
        if self._slot_eta_by_layer is not None:
            for l in range(self.num_ttt_layers):
                cur = self._slot_eta_by_layer[l].index_select(0, slots_l)
                self._slot_eta_by_layer[l][slots_l] = torch.where(decay_mask, cur * gamma, cur)
        else:
            cur = self.page_pool.slot_eta_table.index_select(0, slots_l)
            self.page_pool.slot_eta_table[slots_l] = torch.where(decay_mask, cur * gamma, cur)

    def _ensure_slot_eta_by_layer(self) -> List[torch.Tensor]:
        if self._slot_eta_by_layer is None:
            self._slot_eta_by_layer = [
                self.page_pool.slot_eta_table.clone() for _ in range(self.num_ttt_layers)
            ]
        return self._slot_eta_by_layer

    def _slot_eta_table_for_layer(self, layer_idx: int) -> Optional[torch.Tensor]:
        if not self._use_slot_eta:
            return None
        if self._slot_eta_by_layer is not None:
            return self._slot_eta_by_layer[layer_idx]
        return self.page_pool.slot_eta_table

    def set_request_chunk_etas(self, req_id: int, chunk_etas: Any) -> None:
        """Assign per-logical-chunk effective (or undecayed base, if gamma < 1) learning rates.

        Accepts either a 1D tensor/sequence `[num_chunks]` (shared across all TTT layers)
        or a 2D tensor/sequence-of-sequences `[num_ttt_layers, num_chunks]`.
        Must be called outside CUDA Graph capture (computes host-side skip telemetry).
        """
        meta = self._get_meta(req_id)
        slot = meta.slot_id
        self._use_slot_eta = True
        self._custom_eta_slots[slot] = True

        if isinstance(chunk_etas, torch.Tensor):
            eta_t = chunk_etas.detach().to(device=self.device, dtype=torch.float32)
        elif (
            isinstance(chunk_etas, (list, tuple))
            and len(chunk_etas) > 0
            and isinstance(chunk_etas[0], (list, tuple, torch.Tensor))
        ):
            rows = [
                (
                    r.detach().to(device=self.device, dtype=torch.float32)
                    if isinstance(r, torch.Tensor)
                    else torch.tensor(r, device=self.device, dtype=torch.float32)
                )
                for r in chunk_etas
            ]
            eta_t = torch.stack(rows, dim=0)
        else:
            eta_t = torch.tensor(list(chunk_etas), device=self.device, dtype=torch.float32)

        if not bool(torch.isfinite(eta_t).all().item()):
            raise ValueError("chunk_etas must contain only finite float32 values")

        eta_cpu = eta_t.detach().cpu().tolist()
        if eta_t.ndim == 1:
            n_c = int(eta_t.shape[0])
            if n_c > self.page_pool.slot_eta_table.shape[1]:
                raise ValueError(
                    f"chunk_etas len {n_c} exceeds slot_eta_table width "
                    f"{self.page_pool.slot_eta_table.shape[1]}"
                )
            base_row = [float(x) for x in eta_cpu]
            self._slot_base_etas_shared[slot] = base_row
            self._slot_base_etas_by_layer.pop(slot, None)
            n_zero = sum(1 for x in base_row if x == 0.0)
            self._last_installed_skip_stats = {
                "req_id": req_id,
                "slot_id": slot,
                "zero_skipped_chunks": n_zero,
                "total_candidate_chunks": n_c,
                "effective_skip_ratio": (float(n_zero) / float(n_c)) if n_c > 0 else 0.0,
            }
            if self._use_decay:
                m_chunks = (
                    int(self.page_pool.num_committed_pages[slot].item())
                    // self.page_pool.subpages_per_chunk
                )
                self._refresh_slot_eta_for_decay(slot, m_chunks)
            else:
                self.page_pool.slot_eta_table[slot].fill_(float(self.config.ttt_lr))
                self.page_pool.slot_eta_table[slot, :n_c].copy_(eta_t)
                if self._slot_eta_by_layer is not None:
                    for l in range(self.num_ttt_layers):
                        self._slot_eta_by_layer[l][slot].fill_(float(self.config.ttt_lr))
                        self._slot_eta_by_layer[l][slot, :n_c].copy_(eta_t)
        elif eta_t.ndim == 2:
            if eta_t.shape[0] != self.num_ttt_layers:
                raise ValueError(
                    f"Expected {self.num_ttt_layers} rows in 2D chunk_etas, got {eta_t.shape[0]}"
                )
            n_c = int(eta_t.shape[1])
            tables = self._ensure_slot_eta_by_layer()
            if n_c > tables[0].shape[1]:
                raise ValueError(
                    f"chunk_etas len {n_c} exceeds slot_eta_table width {tables[0].shape[1]}"
                )
            base_rows = [[float(x) for x in row] for row in eta_cpu]
            self._slot_base_etas_by_layer[slot] = base_rows
            self._slot_base_etas_shared.pop(slot, None)
            n_zero = sum(1 for x in base_rows[0] if x == 0.0) if base_rows else 0
            self._last_installed_skip_stats = {
                "req_id": req_id,
                "slot_id": slot,
                "zero_skipped_chunks": n_zero,
                "total_candidate_chunks": n_c,
                "effective_skip_ratio": (float(n_zero) / float(n_c)) if n_c > 0 else 0.0,
            }
            if self._use_decay:
                m_chunks = (
                    int(self.page_pool.num_committed_pages[slot].item())
                    // self.page_pool.subpages_per_chunk
                )
                self._refresh_slot_eta_for_decay(slot, m_chunks)
            else:
                for l in range(self.num_ttt_layers):
                    tables[l][slot].fill_(float(self.config.ttt_lr))
                    tables[l][slot, :n_c].copy_(eta_t[l])
        else:
            raise ValueError(f"chunk_etas must be 1D or 2D, got shape {tuple(eta_t.shape)}")

    def set_shared_dual_chain(
        self,
        src_req_id: int,
        dst_req_ids: Sequence[int],
        chunk_etas_by_req: Dict[int, Any],
    ) -> Dict[int, int]:
        """Share one physical copy of `(Z_pages, Y_pages)` across queries with distinct chunk etas."""
        self._use_slot_eta = True
        slots: Dict[int, int] = {}
        src_meta = self._get_meta(src_req_id)
        if src_req_id in chunk_etas_by_req:
            self.set_request_chunk_etas(src_req_id, chunk_etas_by_req[src_req_id])
        slots[src_req_id] = src_meta.slot_id

        for dst_id in dst_req_ids:
            if dst_id == src_req_id:
                continue
            dst_slot = self.fork_request(src_req_id, dst_id, reserve_pages=1)
            if dst_id in chunk_etas_by_req:
                self.set_request_chunk_etas(dst_id, chunk_etas_by_req[dst_id])
            slots[dst_id] = dst_slot
        return slots

    def _sync_slot_page_table(self, meta: _RequestMeta) -> None:
        n = len(meta.assigned_pages)
        if n > 0:
            vals = torch.tensor(meta.assigned_pages, device=self.device, dtype=torch.int32)
            self.page_pool.page_table[meta.slot_id, :n] = vals
        if n < self.page_pool.max_pages:
            self.page_pool.page_table[meta.slot_id, n:].fill_(self.page_pool.dummy_pid)

    def ensure_staging_capacity(
        self,
        req_ids: Sequence[int],
        lookahead: int = 2,
        *,
        use_shadow: bool = False,
    ) -> None:
        """Pre-allocate staging lookahead subpages so CUDA Graph decode never needs host alloc.

        Set `use_shadow=True` on hot-path CUDA Graph serving to read CPU shadow counters
        (`shadow_committed_pages` / `shadow_chunk_pos`) with ZERO `.item()` GPU sync.
        """
        sub = self.page_pool.subpages_per_chunk
        p_size = self.page_pool.page_size
        for rid in req_ids:
            meta = self._get_meta(rid)
            slot = meta.slot_id
            if use_shadow:
                committed = int(self.page_pool.shadow_committed_pages[slot])
            else:
                committed = int(self.page_pool.num_committed_pages[slot].item())
                self.page_pool.shadow_committed_pages[slot] = committed
            if committed > meta.last_known_committed:
                self._round1plus["zero_flop_commits"] += (committed - meta.last_known_committed) // sub
                meta.last_known_committed = committed
            if sub > 1:
                if use_shadow:
                    pos = int(self.page_pool.shadow_chunk_pos[slot])
                else:
                    pos = int(self.page_pool.chunk_pos[slot].item())
                    self.page_pool.shadow_chunk_pos[slot] = pos
                cur_chunk_subs = (pos // p_size) + 1
                if int(lookahead) <= 2:
                    extra = cur_chunk_subs + (1 if int(lookahead) >= 2 else 0)
                else:
                    extra = max(cur_chunk_subs + 1, int(lookahead))
            else:
                extra = max(1, int(lookahead))
            needed = committed + extra
            if needed > self.config.max_pages_per_request:
                raise RuntimeError(
                    f"Request {rid} needs {needed} pages > max_pages_per_request="
                    f"{self.config.max_pages_per_request}. Trigger promote_to_primal first."
                )
            added = False
            while len(meta.assigned_pages) < needed:
                pid = self.page_pool.alloc_page()
                meta.assigned_pages.append(pid)
                added = True
            if added:
                self._sync_slot_page_table(meta)

    def ensure_staging_capacity_from_shadow(
        self, req_ids: Sequence[int], lookahead: int = 2
    ) -> None:
        """Zero-GPU-sync staging capacity check driven solely by CPU shadow counters."""
        self.ensure_staging_capacity(req_ids, lookahead=lookahead, use_shadow=True)

    def register_request(
        self,
        req_id: int,
        *,
        prefix_key: Optional[Tuple[Any, ...]] = None,
        anchor_id: Optional[int] = None,
        reserve_pages: int = 2,
    ) -> int:
        """Register a new request slot, binding to the deepest Radix Anchor or W_0."""
        if req_id in self._requests:
            raise ValueError(f"Request {req_id} is already registered")
        if not self._free_slots:
            raise RuntimeError(
                f"No free request slots (max_batch_size={self.config.max_batch_size})"
            )

        slot_id = self._free_slots.pop()
        if anchor_id is not None:
            resolved_anchor = int(anchor_id)
            self.anchor_pool.acquire(resolved_anchor)
        elif prefix_key:
            resolved_anchor, _ = self.anchor_pool.lookup_longest_prefix(prefix_key)
            self.anchor_pool.acquire(resolved_anchor)
        else:
            resolved_anchor = 0

        meta = _RequestMeta(
            req_id=req_id,
            slot_id=slot_id,
            anchor_id=resolved_anchor,
            assigned_pages=[],
            last_known_committed=0,
            prefix_key=tuple(prefix_key) if prefix_key else (),
            mode="primal" if resolved_anchor != 0 else "dual",
        )
        self._requests[req_id] = meta
        self._slot_to_req[slot_id] = req_id

        self.page_pool.num_committed_pages[slot_id] = 0
        self.page_pool.shadow_committed_pages[slot_id] = 0
        self.page_pool.anchor_ids[slot_id] = resolved_anchor
        self._sync_req_anchor_ptrs(meta)
        self._sync_req_slab_id(meta)
        self.page_pool.chunk_pos[slot_id] = 0
        self.page_pool.shadow_chunk_pos[slot_id] = 0
        self.page_pool.t_hist[:, slot_id].zero_()
        self.page_pool.slot_eta_table[slot_id].fill_(float(self.config.ttt_lr))
        if self._slot_eta_by_layer is not None:
            for l in range(self.num_ttt_layers):
                self._slot_eta_by_layer[l][slot_id].fill_(float(self.config.ttt_lr))
        self._custom_eta_slots.pop(slot_id, None)
        self._slot_base_etas_shared.pop(slot_id, None)
        self._slot_base_etas_by_layer.pop(slot_id, None)

        self.ensure_staging_capacity([req_id], lookahead=max(1, reserve_pages), use_shadow=True)
        return slot_id

    def _primal_readout_single(
        self,
        layer_idx: int,
        anchor_id: int,
        z: torch.Tensor,
    ) -> torch.Tensor:
        """Compute z @ W_anchor^T in FP32 accumulation for exactness."""
        entry = self.anchor_pool.get(anchor_id)
        if anchor_id == 0 or not entry.is_delta_fp32:
            w = entry.layer_tensors[layer_idx]
            return z.float() @ w.float().T
        # Track T2 exact anchor: W_0 (BF16) + delta_a (FP32)
        w0 = self.w_down_0[layer_idx]
        delta_fp32 = entry.layer_tensors[layer_idx]
        return (z.float() @ w0.float().T) + (z.float() @ delta_fp32.float().T)

    def _project_target(self, layer_idx: int, y: torch.Tensor) -> torch.Tensor:
        pw = self.proj_w[layer_idx]
        if pw is None:
            return y
        return y.float() @ pw.float()

    def compute_prefill_chunk_factors(
        self,
        layer_idx: int,
        z_chunk: torch.Tensor,
        t_chunk: torch.Tensor,
    ) -> Tuple[torch.Tensor, float]:
        """Compute `(y_c, eta_c)` for one completed prefill chunk without redundant GEMM.

        Under Track T1, skips both `v_c = y_c @ proj_w` and `v_c.T @ z_c` (saving ~300 GFLOP/chunk)
        because `eta_eff == ttt_lr` identically (#9-B1).
        Under Track T2, computes exact Frobenius-clipped `eta_eff` via Gram trace identity
        with zero `[d_model, d_ff]` materialization.
        """
        y_c = intra_chunk_conv1d(t_chunk, self.conv_w[layer_idx])
        if self.config.track == "T1":
            return y_c, float(self.config.ttt_lr)
        v_c = self._project_target(layer_idx, y_c)
        eta_c = compute_chunk_eta_eff(
            v_chunk=v_c,
            z_chunk=z_chunk,
            ttt_lr=self.config.ttt_lr,
            track=self.config.track,
            clip_norm=self.config.clip_norm,
        )
        return y_c, eta_c

    def prefill_primal_block_readout_ptr(
        self,
        layer_idx: int,
        z_chunk: torch.Tensor,
        slot_id_dev: torch.Tensor,
        *,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """CUDA-Graph-safe single-slot Tensor Core block GEMM readout via `anchor_ptrs` (#12 #2).

        Intended for static `S=256` chunked prefill CUDA Graph (`B=1`). Zero `.item()` sync.
        Returns FP32 `[S, d_model]` Primal Anchor readout (before any committed Dual pages).
        """
        if self.config.track == "T2":
            base_f32 = torch.matmul(z_chunk, self.w_down_0[layer_idx].T).float()
            delta_f32 = paged_primal_block_gemm_ptr(
                z_chunk=z_chunk,
                ptrs_layer=self.anchor_ptrs[layer_idx],
                slot_id_dev=slot_id_dev,
                d_model=self.config.d_model,
                is_fp32=True,
                fallback_tensors=self._anchor_tensor_refs[layer_idx],
            )
            res = base_f32 + delta_f32
            if out is not None:
                out.copy_(res)
                return out
            return res

        is_fp32 = self.dtype == torch.float32
        res = paged_primal_block_gemm_ptr(
            z_chunk=z_chunk,
            ptrs_layer=self.anchor_ptrs[layer_idx],
            slot_id_dev=slot_id_dev,
            d_model=self.config.d_model,
            is_fp32=is_fp32,
            out=out,
            fallback_tensors=self._anchor_tensor_refs[layer_idx],
        )
        if self._has_any_delta_fp32_anchor and self.delta_ptrs is not None:
            assert self._delta_tensor_refs is not None
            delta_f32 = paged_primal_block_gemm_ptr(
                z_chunk=z_chunk,
                ptrs_layer=self.delta_ptrs[layer_idx],
                slot_id_dev=slot_id_dev,
                d_model=self.config.d_model,
                is_fp32=True,
                fallback_tensors=self._delta_tensor_refs[layer_idx],
            )
            res = res + delta_f32
            if out is not None:
                out.copy_(res)
                return out
        return res

    def dual_chunk_readout_no_materialize(
        self,
        req_id: int,
        layer_idx: int,
        z_cur: torch.Tensor,
    ) -> torch.Tensor:
        """Direct Dual contraction readout for prefill chunk `z_cur [S, d_ff]` (#9-B1).

        Computes exact Primal Anchor readout plus `(z_cur @ Z_comm^T * eta) @ Y_comm @ proj_w`
        across all committed Dual pages with:
          - ZERO `.item()` / `.tolist()` / `.cpu()` GPU-to-CPU syncs
          - ZERO dense `[d_model, d_ff]` FP32 weight matrix reconstruction
          - NEVER calls `get_effective_weight_fp32`!
        """
        meta = self._get_meta(req_id)
        slot = meta.slot_id
        sub = self.page_pool.subpages_per_chunk
        m = int(self.page_pool.shadow_committed_pages[slot])
        m_chunks = m // sub

        # 1) Primal Anchor contribution (zero dense FP32 matrix clone)
        entry = self.anchor_pool.get(meta.anchor_id)
        if meta.anchor_id == 0 or not entry.is_delta_fp32:
            w = entry.layer_tensors[layer_idx]
            out_f32 = torch.matmul(z_cur.to(device=self.device, dtype=w.dtype), w.T).float()
        else:
            w0 = self.w_down_0[layer_idx]
            delta_fp32 = entry.layer_tensors[layer_idx]
            out_f32 = (
                torch.matmul(z_cur.to(device=self.device, dtype=w0.dtype), w0.T).float()
                + torch.matmul(z_cur.to(device=self.device, dtype=torch.float32), delta_fp32.T)
            )
        if self._use_decay and m_chunks > 0:
            out_f32 = out_f32 * (self._decay_gamma ** m_chunks)

        # 2) Direct Dual contraction over committed pages: (z_cur @ Z_comm^T * eta) @ Y_comm @ proj_w
        if m > 0:
            committed_pids = meta.assigned_pages[:m]
            y_bank = self.page_pool.y_bank_idx(layer_idx)
            se_table = self._slot_eta_table_for_layer(layer_idx)
            use_slot_table = se_table is not None and (
                self._use_decay or self._custom_eta_slots.get(slot, False)
            )
            cpu_etas = (
                self._get_effective_cpu_etas_for_slot(slot, m_chunks, layer_idx=layer_idx)
                if use_slot_table
                else None
            )
            u_f32 = torch.zeros(
                (z_cur.shape[0], self.config.d_model),
                device=self.device,
                dtype=torch.float32,
            )
            z_f32 = z_cur.to(device=self.device, dtype=torch.float32)
            tile_t = 128
            for p_idx, pid in enumerate(committed_pids):
                c_idx = p_idx // sub
                if cpu_etas is not None and c_idx < len(cpu_etas) and cpu_etas[c_idx] == 0.0:
                    continue
                zp = self.page_pool.z_pages[layer_idx, pid]
                yp = self.page_pool.y_pages[y_bank, pid]
                if use_slot_table and se_table is not None:
                    eta_t = se_table[slot, c_idx]
                else:
                    eta_t = self.page_pool.eta_pages[layer_idx, pid]
                p_len = int(zp.shape[0])
                if p_len <= tile_t:
                    scores = torch.matmul(z_f32, zp.float().T) * eta_t
                    u_f32.add_(torch.matmul(scores, yp.float()))
                else:
                    for t0 in range(0, p_len, tile_t):
                        t1 = min(p_len, t0 + tile_t)
                        scores = torch.matmul(z_f32, zp[t0:t1].float().T) * eta_t
                        u_f32.add_(torch.matmul(scores, yp[t0:t1].float()))

            pw = self.proj_w[layer_idx]
            if pw is not None:
                pw_fp32 = self.proj_w_fp32[layer_idx]
                if pw_fp32 is not None:
                    dual_f32 = torch.matmul(u_f32, pw_fp32)
                else:
                    dual_f32 = torch.matmul(u_f32.to(pw.dtype), pw).float()
            else:
                dual_f32 = u_f32
            out_f32 = out_f32 + dual_f32

        return out_f32.to(z_cur.dtype)

    def _materialize_chunks_into_anchor(
        self,
        base_anchor_id: int,
        z_chunks_by_layer: List[List[torch.Tensor]],
        y_chunks_by_layer: List[List[torch.Tensor]],
        eta_by_layer: List[List[float]],
        *,
        prefix_key: Optional[Tuple[Any, ...]] = None,
    ) -> int:
        """Materialize chunks onto `base_anchor_id` using cuBLAS BF16 Tensor-Core GEMM.

        - Track T1 (uniform eta_p): single fused BF16 TC GEMM `torch.mm(v_cat.T, z_cat)`
          (FP32 hardware accumulation) scaled in FP32 by eta.
        - Track T2 (varying 1e-5 clipped eta_p): per-chunk unscaled BF16 TC GEMM cast to
          FP32 BEFORE multiplying by FP32 eta_p and accumulating into FP32 delta_fp32
          (zero BF16 mantissa swamping + full Tensor-Core throughput).
        """
        base_entry = self.anchor_pool.get(base_anchor_id)
        use_delta_fp32 = self.config.track == "T2" or base_entry.is_delta_fp32
        gamma = self._decay_gamma
        use_decay = self._use_decay
        added_chunks = len(z_chunks_by_layer[0]) if z_chunks_by_layer else 0
        new_tensors: List[torch.Tensor] = []

        for l in range(self.num_ttt_layers):
            pw = self.proj_w[l]
            if z_chunks_by_layer[l]:
                raw_etas = eta_by_layer[l]
                k_l = len(z_chunks_by_layer[l])
                if use_decay:
                    etas = [
                        float(raw_etas[p]) * (gamma ** (k_l - 1 - p)) for p in range(k_l)
                    ]
                else:
                    etas = [float(e) for e in raw_etas]
                eta0 = float(etas[0])
                uniform_eta = all(abs(float(e) - eta0) <= 1e-12 for e in etas[1:])
                if uniform_eta:
                    z_cat = torch.cat(z_chunks_by_layer[l], dim=0).to(self.dtype)  # [T, d_ff]
                    y_cat = torch.cat(y_chunks_by_layer[l], dim=0).to(self.dtype)  # [T, d_model]
                    v_cat = torch.mm(y_cat, pw) if pw is not None else y_cat  # [T, d_model]
                    # Single cuBLAS BF16 Tensor-Core GEMM (FP32 internal accumulation)
                    delta_raw = torch.mm(v_cat.T, z_cat)
                    delta_fp32 = delta_raw.float() * eta0
                else:
                    delta_fp32 = torch.zeros_like(self.w_down_0[l], dtype=torch.float32)
                    for z_p, y_p, eta_p in zip(
                        z_chunks_by_layer[l], y_chunks_by_layer[l], etas
                    ):
                        if eta_p == 0.0:
                            continue
                        z_b = z_p.to(self.dtype)
                        y_b = y_p.to(self.dtype)
                        v_b = torch.mm(y_b, pw) if pw is not None else y_b
                        # Unscaled TC GEMM -> FP32 BEFORE multiplying by ~1e-5 / decayed eta_p
                        chunk_dw = torch.mm(v_b.T, z_b).float()
                        delta_fp32.add_(chunk_dw, alpha=float(eta_p))
            else:
                delta_fp32 = torch.zeros_like(self.w_down_0[l], dtype=torch.float32)

            if use_decay and added_chunks > 0:
                anchor_scale = gamma ** len(z_chunks_by_layer[l])
                if base_anchor_id == 0:
                    base_w_full = self.w_down_0[l].float()
                elif base_entry.is_delta_fp32:
                    base_w_full = self.w_down_0[l].float() + base_entry.layer_tensors[l].float()
                else:
                    base_w_full = base_entry.layer_tensors[l].float()
                decayed_full = base_w_full * anchor_scale + delta_fp32
                if use_delta_fp32:
                    new_tensors.append((decayed_full - self.w_down_0[l].float()).contiguous())
                else:
                    new_tensors.append(decayed_full.to(self.dtype).contiguous())
            elif use_delta_fp32:
                if base_anchor_id == 0:
                    total_delta = delta_fp32
                elif base_entry.is_delta_fp32:
                    total_delta = base_entry.layer_tensors[l].float() + delta_fp32
                else:
                    total_delta = (
                        base_entry.layer_tensors[l].float() - self.w_down_0[l].float()
                    ) + delta_fp32
                new_tensors.append(total_delta.contiguous())
            else:
                base_w = base_entry.layer_tensors[l].float()
                new_tensors.append((base_w + delta_fp32).to(self.dtype).contiguous())

        return self.anchor_pool.register_anchor(
            layer_tensors=new_tensors,
            prefix_key=prefix_key,
            parent_id=base_anchor_id,
            num_prefix_chunks=base_entry.num_prefix_chunks + added_chunks,
            is_delta_fp32=use_delta_fp32,
            acquire_ref=True,
        )

    def prefill_chunks(
        self,
        req_id: int,
        z_by_layer: Sequence[torch.Tensor],
        t_by_layer: Sequence[torch.Tensor],
        *,
        prefix_key: Optional[Tuple[Any, ...]] = None,
        force_materialize_anchor: bool = False,
        force_dual: bool = False,
    ) -> List[torch.Tensor]:
        """Prefill private tokens for `req_id` across all TTT layers.

        Enforces exact chunk-updated, read-old-within-chunk semantics and Rule 1
        entry routing (Primal Anchor when L_priv >= T*_bw vs Dual pages otherwise).

        Args:
            req_id: registered request ID.
            z_by_layer: list of `[S, d_ff]` tensors (one per TTT layer).
            t_by_layer: list of `[S, d_model]` tensors (one per TTT layer).
            prefix_key: optional prefix hash tuple to register materialized anchor in Radix tree.
            force_materialize_anchor: force materializing completed chunks into a shared Radix Anchor.
            force_dual: force retaining Dual pages instead of materializing at prefill.

        Returns:
            List of `[S, d_model]` outputs (one per TTT layer).
        """
        if force_dual and force_materialize_anchor:
            raise ValueError("force_dual and force_materialize_anchor cannot both be True")
        if len(z_by_layer) != self.num_ttt_layers or len(t_by_layer) != self.num_ttt_layers:
            raise ValueError(
                f"Expected {self.num_ttt_layers} layer tensors for prefill_chunks"
            )
        meta = self._get_meta(req_id)
        slot_id = meta.slot_id
        C = self.config.chunk_size
        S = z_by_layer[0].shape[0]
        if S == 0:
            return [
                z_by_layer[l].new_empty((0, self.config.d_model))
                for l in range(self.num_ttt_layers)
            ]

        existing_pos = int(self.page_pool.shadow_chunk_pos[slot_id])
        if existing_pos != 0:
            raise ValueError(
                f"prefill_chunks expects chunk_pos==0 (got {existing_pos}); "
                "use decode_step for token-by-token continuations."
            )

        num_full_chunks = S // C
        rem = S % C
        committed_tokens = num_full_chunks * C

        materialize_primal = (
            False
            if force_dual
            else (
                force_materialize_anchor
                or self.config.should_materialize_at_prefill(committed_tokens)
            )
        ) and num_full_chunks > 0

        self._round0["prefill_calls"] += 1
        self._round0["prefill_tokens"] += S
        self._round0["prefill_chunks"] += num_full_chunks
        if materialize_primal:
            self._round0["prefill_primal_entries"] += 1
        else:
            self._round0["prefill_dual_entries"] += 1

        # Compute exact chunk-wise outputs (read-old-within-chunk) and collect chunk factors
        outputs: List[torch.Tensor] = []
        z_chunks_all: List[List[torch.Tensor]] = [[] for _ in range(self.num_ttt_layers)]
        y_chunks_all: List[List[torch.Tensor]] = [[] for _ in range(self.num_ttt_layers)]
        eta_all: List[List[float]] = [[] for _ in range(self.num_ttt_layers)]

        # Include any already-committed Dual pages on top of current anchor
        sub = self.page_pool.subpages_per_chunk
        existing_committed = int(self.page_pool.shadow_committed_pages[slot_id])
        existing_pids = list(meta.assigned_pages[:existing_committed])

        for l in range(self.num_ttt_layers):
            z_seq = z_by_layer[l].to(device=self.device, dtype=self.dtype)
            t_seq = t_by_layer[l].to(device=self.device, dtype=self.dtype)
            y_bank = self.page_pool.y_bank_idx(l)
            se_table = self._slot_eta_table_for_layer(l)
            use_custom_eta = se_table is not None and self._custom_eta_slots.get(slot_id, False)

            layer_outs: List[torch.Tensor] = []
            running_z_prev: List[torch.Tensor] = [
                self.page_pool.z_pages[l, pid] for pid in existing_pids
            ]
            running_y_prev: List[torch.Tensor] = [
                self.page_pool.y_pages[y_bank, pid] for pid in existing_pids
            ]
            running_eta_prev: List[float] = [
                (
                    self._get_base_eta_value(slot_id, l, p_idx // sub, fallback_pid=pid)
                    if (self._use_decay or use_custom_eta)
                    else float(self.page_pool.eta_pages[l, pid].item())
                )
                for p_idx, pid in enumerate(existing_pids)
            ]
            running_chunk_idx_prev: List[int] = [p_idx // sub for p_idx in range(len(existing_pids))]
            running_num_chunks: int = len(existing_pids) // sub

            def _eval_block(z_blk: torch.Tensor) -> torch.Tensor:
                out_f32 = self._primal_readout_single(l, meta.anchor_id, z_blk)
                if self._use_decay and running_num_chunks > 0:
                    out_f32 = out_f32 * (self._decay_gamma ** running_num_chunks)
                if running_z_prev:
                    u_f32 = torch.zeros(
                        (z_blk.shape[0], self.config.d_model),
                        device=self.device,
                        dtype=torch.float32,
                    )
                    zb_f = z_blk.float()
                    for zp, yp, ep_base, cp in zip(
                        running_z_prev, running_y_prev, running_eta_prev, running_chunk_idx_prev
                    ):
                        ep = (
                            ep_base * (self._decay_gamma ** (running_num_chunks - 1 - cp))
                            if self._use_decay
                            else ep_base
                        )
                        if ep == 0.0:
                            continue
                        scores = (zb_f @ zp.float().T) * ep
                        u_f32 = u_f32 + (scores @ yp.float())
                    out_f32 = out_f32 + self._project_target(l, u_f32)
                return out_f32.to(self.dtype)

            for c_idx in range(num_full_chunks):
                s0 = c_idx * C
                s1 = s0 + C
                z_c = z_seq[s0:s1]
                t_c = t_seq[s0:s1]

                layer_outs.append(_eval_block(z_c))

                # Track T1 skips v_c and v_c.T @ z_c completely (#9-B1)
                y_c, eta_c = self.compute_prefill_chunk_factors(l, z_c, t_c)
                z_chunks_all[l].append(z_c)
                y_chunks_all[l].append(y_c)
                eta_all[l].append(eta_c)

                running_z_prev.append(z_c)
                running_y_prev.append(y_c)
                running_eta_prev.append(eta_c)
                running_chunk_idx_prev.append(running_num_chunks)
                running_num_chunks += 1

            if rem > 0:
                z_tail = z_seq[num_full_chunks * C :]
                layer_outs.append(_eval_block(z_tail))

            outputs.append(torch.cat(layer_outs, dim=0))

        # Commit prefill state into either Primal Anchor (Rule 1) or Dual pages
        if materialize_primal:
            full_z: List[List[torch.Tensor]] = []
            full_y: List[List[torch.Tensor]] = []
            full_eta: List[List[float]] = []
            for l in range(self.num_ttt_layers):
                ez, ey, ee = self._assemble_existing_chunks(l, slot_id, existing_pids, undecayed=True)
                full_z.append(ez + z_chunks_all[l])
                full_y.append(ey + y_chunks_all[l])
                full_eta.append(ee + eta_all[l])

            old_anchor = meta.anchor_id
            new_anchor = self._materialize_chunks_into_anchor(
                base_anchor_id=old_anchor,
                z_chunks_by_layer=full_z,
                y_chunks_by_layer=full_y,
                eta_by_layer=full_eta,
                prefix_key=prefix_key,
            )
            self.anchor_pool.release(old_anchor)
            meta.anchor_id = new_anchor
            meta.mode = "primal"
            if prefix_key:
                meta.prefix_key = tuple(prefix_key)
            self.page_pool.anchor_ids[slot_id] = new_anchor
            self._sync_req_anchor_ptrs(meta)
            self._sync_req_slab_id(meta)
            self._reset_slot_eta(slot_id)

            for p in range(existing_committed):
                self.page_pool.decref(meta.assigned_pages[p])
            meta.assigned_pages = meta.assigned_pages[existing_committed:]
            meta.last_known_committed = 0
            self.page_pool.num_committed_pages[slot_id] = 0
            self.page_pool.shadow_committed_pages[slot_id] = 0
            self._sync_slot_page_table(meta)
            self.ensure_staging_capacity([req_id], lookahead=2, use_shadow=True)
        elif num_full_chunks > 0:
            self._write_full_chunks_to_pool(
                req_id=req_id,
                meta=meta,
                existing_committed=existing_committed,
                z_chunks_all=z_chunks_all,
                y_chunks_all=y_chunks_all,
                eta_all=eta_all,
                num_full_chunks=num_full_chunks,
            )

        if rem > 0:
            self._stage_partial_tail(
                req_id=req_id,
                slot_id=slot_id,
                z_tail_by_layer=[z_by_layer[l][num_full_chunks * C :] for l in range(self.num_ttt_layers)],
                t_tail_by_layer=[t_by_layer[l][num_full_chunks * C :] for l in range(self.num_ttt_layers)],
                rem=rem,
            )

        return outputs

    def _reset_slot_eta(self, slot_id: int) -> None:
        self.page_pool.slot_eta_table[slot_id].fill_(float(self.config.ttt_lr))
        if self._slot_eta_by_layer is not None:
            for l in range(self.num_ttt_layers):
                self._slot_eta_by_layer[l][slot_id].fill_(float(self.config.ttt_lr))
        self._custom_eta_slots.pop(slot_id, None)
        self._slot_base_etas_shared.pop(slot_id, None)
        self._slot_base_etas_by_layer.pop(slot_id, None)

    def _assemble_existing_chunks(
        self,
        layer_idx: int,
        slot_id: int,
        existing_pids: Sequence[int],
        *,
        undecayed: bool = False,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[float]]:
        """Group committed physical subpages into logical chunk tensors."""
        sub = self.page_pool.subpages_per_chunk
        y_bank = self.page_pool.y_bank_idx(layer_idx)
        se_table = self._slot_eta_table_for_layer(layer_idx)
        use_custom = se_table is not None and self._custom_eta_slots.get(slot_id, False)

        z_list: List[torch.Tensor] = []
        y_list: List[torch.Tensor] = []
        eta_list: List[float] = []
        for start in range(0, len(existing_pids), sub):
            group = existing_pids[start : start + sub]
            c_idx = start // sub
            if len(group) == 1:
                z_list.append(self.page_pool.z_pages[layer_idx, group[0]])
                y_list.append(self.page_pool.y_pages[y_bank, group[0]])
            else:
                z_list.append(torch.cat([self.page_pool.z_pages[layer_idx, pid] for pid in group], dim=0))
                y_list.append(torch.cat([self.page_pool.y_pages[y_bank, pid] for pid in group], dim=0))
            if undecayed:
                eta_list.append(
                    self._get_base_eta_value(slot_id, layer_idx, c_idx, fallback_pid=group[0])
                )
            elif (use_custom or self._use_decay) and se_table is not None:
                eta_list.append(float(se_table[slot_id, c_idx].item()))
            else:
                eta_list.append(float(self.page_pool.eta_pages[layer_idx, group[0]].item()))
        return z_list, y_list, eta_list

    def _write_full_chunks_to_pool(
        self,
        req_id: int,
        meta: _RequestMeta,
        existing_committed: int,
        z_chunks_all: List[List[torch.Tensor]],
        y_chunks_all: List[List[torch.Tensor]],
        eta_all: List[List[float]],
        num_full_chunks: int,
    ) -> None:
        sub = self.page_pool.subpages_per_chunk
        p_size = self.page_pool.page_size
        total_new_subs = num_full_chunks * sub
        self.ensure_staging_capacity([req_id], lookahead=total_new_subs + 2, use_shadow=True)
        prev_chunks = existing_committed // sub
        per_layer_base = self.config.track == "T2" or (meta.slot_id in self._slot_base_etas_by_layer)
        for c_idx in range(num_full_chunks):
            logical_c = prev_chunks + c_idx
            for s_idx in range(sub):
                p_off = existing_committed + c_idx * sub + s_idx
                pid = meta.assigned_pages[p_off]
                t0 = s_idx * p_size
                t1 = t0 + p_size
                for l in range(self.num_ttt_layers):
                    self.page_pool.z_pages[l, pid].copy_(z_chunks_all[l][c_idx][t0:t1])
                    if self.page_pool.num_y_banks > 1 or l == 0:
                        self.page_pool.y_pages[self.page_pool.y_bank_idx(l), pid].copy_(
                            y_chunks_all[l][c_idx][t0:t1]
                        )
                    self.page_pool.eta_pages[l, pid] = float(eta_all[l][c_idx])
            if self._use_decay or meta.slot_id in self._custom_eta_slots:
                if per_layer_base:
                    for l in range(self.num_ttt_layers):
                        self._record_base_eta_at(
                            meta.slot_id, l, logical_c, float(eta_all[l][c_idx]), per_layer=True
                        )
                else:
                    self._record_base_eta_at(
                        meta.slot_id, 0, logical_c, float(eta_all[0][c_idx]), per_layer=False
                    )
        new_committed = existing_committed + total_new_subs
        self.page_pool.num_committed_pages[meta.slot_id] = new_committed
        self.page_pool.shadow_committed_pages[meta.slot_id] = new_committed
        meta.last_known_committed = new_committed
        meta.mode = "dual"
        if self._use_decay:
            self._refresh_slot_eta_for_decay(
                meta.slot_id,
                new_committed // sub,
                committed_pids=meta.assigned_pages[:new_committed],
            )

    def _stage_partial_tail(
        self,
        req_id: int,
        slot_id: int,
        z_tail_by_layer: Sequence[torch.Tensor],
        t_tail_by_layer: Sequence[torch.Tensor],
        rem: int,
    ) -> None:
        """Vectorized partial-chunk tail staging (eliminates per-token launch storm; #91).

        Exact numerical equivalent to running `rem` sequential calls of
        `streaming_conv1d_stage_update` + `advance_chunk_pointers`, including non-zero
        starting `chunk_pos`, cross-subpage boundaries (`P_phys=128`), shared `Y` banks,
        and cross-chunk boundary finalization.
        """
        if rem <= 0:
            return
        C = self.config.chunk_size
        sub = self.page_pool.subpages_per_chunk
        p_size = self.page_pool.page_size
        meta = self._get_meta(req_id)
        cur_pos = int(self.page_pool.shadow_chunk_pos[slot_id])
        cur_m = int(self.page_pool.shadow_committed_pages[slot_id])
        needed_subs = ((cur_pos + rem) // p_size) + 2
        self.ensure_staging_capacity([req_id], lookahead=needed_subs, use_shadow=True)

        seg_m = cur_m
        seg_pos = cur_pos
        offset = 0
        while offset < rem:
            seg_len = min(rem - offset, C - seg_pos)
            pos0 = seg_pos
            pos1 = seg_pos + seg_len
            sub_start = pos0 // p_size
            sub_end = (pos1 - 1) // p_size

            for l in range(self.num_ttt_layers):
                z_seg = z_tail_by_layer[l][offset : offset + seg_len].to(
                    device=self.device, dtype=self.dtype
                )
                # 1) Bulk subpage-sliced copy of z_seg into z_pages[l]
                for s_idx in range(sub_start, sub_end + 1):
                    g0 = max(pos0, s_idx * p_size)
                    g1 = min(pos1, (s_idx + 1) * p_size)
                    pid = meta.assigned_pages[seg_m + s_idx]
                    self.page_pool.z_pages[
                        l, pid, g0 - s_idx * p_size : g1 - s_idx * p_size
                    ].copy_(z_seg[g0 - pos0 : g1 - pos0])

                write_y = self.page_pool.num_y_banks > 1 or l == 0
                if not write_y:
                    continue

                y_bank = self.page_pool.y_bank_idx(l)
                t_seg = t_tail_by_layer[l][offset : offset + seg_len].to(
                    device=self.device, dtype=self.dtype
                )
                hist_prev = self.page_pool.t_hist[y_bank, slot_id]  # [4, d_model]

                # 2) Single batched FP32 intra_chunk_conv1d over in-chunk history + t_seg
                # Mask out pre-chunk history entries via valid_hist_len = min(4, pos0)
                valid_hist_len = min(4, pos0)
                if valid_hist_len > 0:
                    t_window = torch.cat([hist_prev[4 - valid_hist_len : 4], t_seg], dim=0)
                else:
                    t_window = t_seg

                j_start = max(0, pos0 - 2)
                j_end = C if pos1 == C else max(j_start, pos1 - 2)
                if j_end > j_start:
                    # Exact FP32 left-to-right 5-tap depthwise Conv1D (matches
                    # _streaming_conv1d_stage_y_kernel bit-for-bit at 0.0 ULP, zero transpose)
                    t_pad = torch.nn.functional.pad(t_window.float(), (0, 0, 2, 2))
                    w_f32 = self.conv_w[l][:, 0, :].float()
                    y_win = (
                        t_pad[:-4] * w_f32[:, 0]
                        + t_pad[1:-3] * w_f32[:, 1]
                        + t_pad[2:-2] * w_f32[:, 2]
                        + t_pad[3:-1] * w_f32[:, 3]
                        + t_pad[4:] * w_f32[:, 4]
                    ).to(self.page_pool.y_pages.dtype)
                    win_base = pos0 - valid_hist_len
                    y_slice = y_win[j_start - win_base : j_end - win_base]

                    y_sub_start = j_start // p_size
                    y_sub_end = (j_end - 1) // p_size
                    for s_idx in range(y_sub_start, y_sub_end + 1):
                        g0 = max(j_start, s_idx * p_size)
                        g1 = min(j_end, (s_idx + 1) * p_size)
                        pid = meta.assigned_pages[seg_m + s_idx]
                        self.page_pool.y_pages[
                            y_bank, pid, g0 - s_idx * p_size : g1 - s_idx * p_size
                        ].copy_(y_slice[g0 - j_start : g1 - j_start])

                # 3) Update 4-token sliding Conv1D history t_hist[y_bank, slot_id]
                if seg_len >= 4:
                    self.page_pool.t_hist[y_bank, slot_id].copy_(t_seg[seg_len - 4 : seg_len])
                else:
                    new_hist = torch.cat([hist_prev[seg_len:4], t_seg], dim=0)
                    self.page_pool.t_hist[y_bank, slot_id].copy_(new_hist)

            offset += seg_len
            if pos1 == C:
                seg_m += sub
                seg_pos = 0
            else:
                seg_pos = pos1

        # 4) Advance device & CPU shadow chunk pointers in O(1) (zero .item() sync)
        self.page_pool.num_committed_pages[slot_id] = seg_m
        self.page_pool.chunk_pos[slot_id] = seg_pos
        self.page_pool.shadow_committed_pages[slot_id] = seg_m
        self.page_pool.shadow_chunk_pos[slot_id] = seg_pos
        meta.last_known_committed = seg_m

    def decode_layer_step(
        self,
        layer_idx: int,
        z_batch: torch.Tensor,
        t_batch: torch.Tensor,
        slot_ids: torch.Tensor,
        *,
        single_anchor_id: Optional[int] = None,
        multi_anchor_graph_safe: bool = False,
        advance_state: bool = False,
        force_pytorch: bool = False,
        breakdown_split_hook: Optional[Callable[[], None]] = None,
    ) -> torch.Tensor:
        """Execute one TTT layer decode step for a batch `[B, d_ff]`, `[B, d_model]`.

        100% CUDA-Graph-safe when `single_anchor_id` is supplied (cuBLAS shared-anchor fast
        path; `#11` §3.1) OR when `multi_anchor_graph_safe=True` (zero host sync via static
        `<4 KB` device pointer table `anchor_ptrs` + `paged_primal_{bf16,fp32}_ptr_readout`,
        never calling `enable_multi_anchor_slab()`).
        When `breakdown_split_hook` is supplied (strictly outside CUDA Graph capture),
        it is invoked once immediately after Stage 1 (Primal Anchor readout) and before
        Stage 2 (`FlashDualTTT` + `W_target` + `StageConv1D`).
        """
        B = z_batch.shape[0]
        y_bank = self.page_pool.y_bank_idx(layer_idx)

        # Stage 1: Primal Anchor readout
        if single_anchor_id is not None:
            # Shared-anchor cuBLAS Tensor-Core fast path (zero SIMT GEMV degradation & zero L2 replication)
            entry = self.anchor_pool.get(single_anchor_id)
            if single_anchor_id == 0 or not entry.is_delta_fp32:
                w = entry.layer_tensors[layer_idx]
                primal_out_bf16 = torch.matmul(z_batch, w.T)
                primal_out_f32 = primal_out_bf16.float()
            else:
                w0 = self.w_down_0[layer_idx]
                delta_fp32 = entry.layer_tensors[layer_idx]
                primal_out_f32 = (
                    torch.matmul(z_batch, w0.T).float()
                    + torch.matmul(z_batch.float(), delta_fp32.T)
                )
        elif multi_anchor_graph_safe:
            # Zero-host-sync static <4 KB pointer-table readout (replaces legacy multi-anchor slab)
            if self.config.track == "T2":
                w0 = self.w_down_0[layer_idx]
                base_out_f32 = torch.matmul(z_batch, w0.T).float()
                delta_out_f32 = paged_primal_fp32_ptr_readout(
                    z=z_batch,
                    ptrs_layer=self.anchor_ptrs[layer_idx],
                    slot_ids=slot_ids,
                    d_model=self.config.d_model,
                    fallback_tensors=self._anchor_tensor_refs[layer_idx],
                )
                primal_out_f32 = base_out_f32 + delta_out_f32
            else:
                if self.dtype == torch.float32:
                    primal_out_f32 = paged_primal_fp32_ptr_readout(
                        z=z_batch,
                        ptrs_layer=self.anchor_ptrs[layer_idx],
                        slot_ids=slot_ids,
                        d_model=self.config.d_model,
                        fallback_tensors=self._anchor_tensor_refs[layer_idx],
                    )
                else:
                    primal_out_f32 = paged_primal_bf16_ptr_readout(
                        z=z_batch,
                        ptrs_layer=self.anchor_ptrs[layer_idx],
                        slot_ids=slot_ids,
                        d_model=self.config.d_model,
                        fallback_tensors=self._anchor_tensor_refs[layer_idx],
                    )
                if self._has_any_delta_fp32_anchor and self.delta_ptrs is not None:
                    assert self._delta_tensor_refs is not None
                    primal_out_f32 = primal_out_f32 + paged_primal_fp32_ptr_readout(
                        z=z_batch,
                        ptrs_layer=self.delta_ptrs[layer_idx],
                        slot_ids=slot_ids,
                        d_model=self.config.d_model,
                        fallback_tensors=self._delta_tensor_refs[layer_idx],
                    )
        else:
            # Dynamic multi-anchor grouping (outside CUDA Graph capture)
            slots_list = slot_ids.tolist()
            pad = self.pad_slot
            anchor_groups: Dict[int, List[int]] = {}
            for b_idx, s in enumerate(slots_list):
                si = int(s)
                if si == pad or si not in self._slot_to_req:
                    continue
                rid = self._slot_to_req[si]
                aid = self._requests[rid].anchor_id
                anchor_groups.setdefault(aid, []).append(b_idx)

            primal_out_f32 = torch.zeros(
                (B, self.config.d_model), device=self.device, dtype=torch.float32
            )
            for aid, b_indices in anchor_groups.items():
                idx_t = torch.tensor(b_indices, device=self.device, dtype=torch.long)
                z_sub = z_batch.index_select(0, idx_t)
                sub_out = self._primal_readout_single(layer_idx, aid, z_sub)
                primal_out_f32.index_copy_(0, idx_t, sub_out)

        # Round 3: Exact zero-sync exponential anchor decay gamma^(m_chunks) for Decay-TTT / LaCT
        if self._use_decay:
            slots_l_dec = slot_ids.to(torch.long)
            m_chunks_dev = torch.div(
                self.page_pool.num_committed_pages.index_select(0, slots_l_dec),
                self.page_pool.subpages_per_chunk,
                rounding_mode="floor",
            ).to(torch.float32)
            anchor_decay = torch.pow(self._decay_gamma, m_chunks_dev)
            primal_out_f32 = primal_out_f32 * anchor_decay[:, None]

        if breakdown_split_hook is not None:
            breakdown_split_hook()

        # Stage 2: FlashDualTTT contraction across committed Dual pages (FP32 accumulation)
        use_triton = TRITON_AVAILABLE and not force_pytorch and z_batch.is_cuda
        if use_triton:
            self._used_triton_kernel = True
        else:
            self._used_pytorch_fallback = True

        u_f32 = flash_dual_ttt(
            z=z_batch,
            z_pages=self.page_pool.z_pages[layer_idx],
            y_pages=self.page_pool.y_pages[y_bank],
            eta_pages=self.page_pool.eta_pages[layer_idx],
            page_table=self.page_pool.page_table,
            num_committed_pages=self.page_pool.num_committed_pages,
            slot_ids=slot_ids,
            slot_eta_table=self._slot_eta_table_for_layer(layer_idx),
            subpages_per_chunk=self.page_pool.subpages_per_chunk,
            split_t=recommended_split_t(B, d_ff=self.config.d_ff, d_model=self.config.d_model),
            block_t=self.config.block_t,
            block_k=self.config.block_k,
            block_v=self.config.block_v,
            partial_buf=self.page_pool.partial_flat,
            out_buf=self.page_pool.dual_out_buf,
            out_dtype=torch.float32,
            force_pytorch=force_pytorch,
        )

        # Stage 3: Deferred shared W_target projection (NO transpose) + exact FP32 sum
        pw = self.proj_w[layer_idx]
        if pw is not None:
            pw_fp32 = self.proj_w_fp32[layer_idx]
            if pw_fp32 is not None:
                dual_contrib_f32 = torch.matmul(u_f32, pw_fp32)
            else:
                dual_contrib_f32 = torch.matmul(u_f32.to(pw.dtype), pw).float()
        else:
            dual_contrib_f32 = u_f32

        out = (primal_out_f32 + dual_contrib_f32).to(z_batch.dtype)

        # Stage 4: Branchless streaming 5-tap intra-chunk Conv1D into subpaged staging pool
        if self.page_pool.subpages_per_chunk > 1:
            streaming_conv1d_stage_update(
                z_cur=z_batch,
                t_cur=t_batch,
                conv_w=self.conv_w[layer_idx],
                t_hist=self.page_pool.t_hist[y_bank],
                z_pages=self.page_pool.z_pages[layer_idx],
                y_pages=self.page_pool.y_pages[y_bank],
                page_table=self.page_pool.page_table,
                num_committed_pages=self.page_pool.num_committed_pages,
                chunk_pos=self.page_pool.chunk_pos,
                slot_ids=slot_ids,
                chunk_size=self.config.chunk_size,
                write_y=(self.page_pool.num_y_banks > 1 or layer_idx == 0),
                advance_state=advance_state,
                force_pytorch=force_pytorch,
            )
        else:
            streaming_conv1d_stage_update(
                z_cur=z_batch,
                t_cur=t_batch,
                conv_w=self.conv_w[layer_idx],
                t_hist=self.page_pool.t_hist[y_bank],
                z_pages=self.page_pool.z_pages[layer_idx],
                y_pages=self.page_pool.y_pages[y_bank],
                page_table=self.page_pool.page_table,
                num_committed_pages=self.page_pool.num_committed_pages,
                chunk_pos=self.page_pool.chunk_pos,
                slot_ids=slot_ids,
                write_y=(self.page_pool.num_y_banks > 1 or layer_idx == 0),
                advance_state=advance_state,
                force_pytorch=force_pytorch,
            )
        return out

    def commit_prefilled_chunks(
        self,
        req_id: int,
        z_chunks_all: List[List[torch.Tensor]],
        y_chunks_all: List[List[torch.Tensor]],
        eta_all: List[List[float]],
        z_tail_by_layer: Sequence[torch.Tensor],
        t_tail_by_layer: Sequence[torch.Tensor],
        total_tokens: int,
        *,
        prefix_key: Optional[Tuple[Any, ...]] = None,
        force_materialize_anchor: bool = False,
        force_dual: bool = False,
    ) -> None:
        """Commit already-computed prefill chunk factors without redundant TTT recomputation."""
        if force_dual and force_materialize_anchor:
            raise ValueError("force_dual and force_materialize_anchor cannot both be True")
        meta = self._get_meta(req_id)
        slot_id = meta.slot_id
        C = self.config.chunk_size
        num_full_chunks = len(z_chunks_all[0]) if z_chunks_all else 0
        rem = z_tail_by_layer[0].shape[0] if z_tail_by_layer else 0
        committed_tokens = num_full_chunks * C

        materialize_primal = (
            False
            if force_dual
            else (
                force_materialize_anchor
                or self.config.should_materialize_at_prefill(committed_tokens)
            )
        ) and num_full_chunks > 0

        self._round0["prefill_calls"] += 1
        self._round0["prefill_tokens"] += int(total_tokens)
        self._round0["prefill_chunks"] += num_full_chunks
        if materialize_primal:
            self._round0["prefill_primal_entries"] += 1
        else:
            self._round0["prefill_dual_entries"] += 1

        existing_committed = int(self.page_pool.shadow_committed_pages[slot_id])
        existing_pids = list(meta.assigned_pages[:existing_committed])

        if materialize_primal:
            full_z: List[List[torch.Tensor]] = []
            full_y: List[List[torch.Tensor]] = []
            full_eta: List[List[float]] = []
            for l in range(self.num_ttt_layers):
                ez, ey, ee = self._assemble_existing_chunks(l, slot_id, existing_pids, undecayed=True)
                full_z.append(ez + z_chunks_all[l])
                full_y.append(ey + y_chunks_all[l])
                full_eta.append(ee + eta_all[l])
            old_anchor = meta.anchor_id
            new_anchor = self._materialize_chunks_into_anchor(
                base_anchor_id=old_anchor,
                z_chunks_by_layer=full_z,
                y_chunks_by_layer=full_y,
                eta_by_layer=full_eta,
                prefix_key=prefix_key,
            )
            self.anchor_pool.release(old_anchor)
            meta.anchor_id = new_anchor
            meta.mode = "primal"
            if prefix_key:
                meta.prefix_key = tuple(prefix_key)
            self.page_pool.anchor_ids[slot_id] = new_anchor
            self._sync_req_anchor_ptrs(meta)
            self._sync_req_slab_id(meta)
            self._reset_slot_eta(slot_id)
            for p in range(existing_committed):
                self.page_pool.decref(meta.assigned_pages[p])
            meta.assigned_pages = meta.assigned_pages[existing_committed:]
            meta.last_known_committed = 0
            self.page_pool.num_committed_pages[slot_id] = 0
            self.page_pool.shadow_committed_pages[slot_id] = 0
            self._sync_slot_page_table(meta)
            self.ensure_staging_capacity([req_id], lookahead=2, use_shadow=True)
        elif num_full_chunks > 0:
            self._write_full_chunks_to_pool(
                req_id=req_id,
                meta=meta,
                existing_committed=existing_committed,
                z_chunks_all=z_chunks_all,
                y_chunks_all=y_chunks_all,
                eta_all=eta_all,
                num_full_chunks=num_full_chunks,
            )

        if rem > 0:
            self._stage_partial_tail(
                req_id=req_id,
                slot_id=slot_id,
                z_tail_by_layer=z_tail_by_layer,
                t_tail_by_layer=t_tail_by_layer,
                rem=rem,
            )

    def finish_decode_step(
        self,
        slot_ids: torch.Tensor,
        *,
        in_cuda_graph: bool = False,
        boundary_commit_in_graph: bool = True,
    ) -> torch.Tensor:
        """Advance chunk_pos and execute O(1) 0-FLOP chunk boundary commits on device."""
        slots_l = slot_ids.to(torch.long)
        sub = self.page_pool.subpages_per_chunk
        prev_committed = (
            None
            if in_cuda_graph
            else self.page_pool.num_committed_pages.index_select(0, slots_l)
        )

        if sub > 1:
            committed_mask = advance_chunk_pointers(
                num_committed_pages=self.page_pool.num_committed_pages,
                chunk_pos=self.page_pool.chunk_pos,
                slot_ids=slot_ids,
                chunk_size=self.config.chunk_size,
                subpages_per_chunk=sub,
            )
        else:
            committed_mask = advance_chunk_pointers(
                num_committed_pages=self.page_pool.num_committed_pages,
                chunk_pos=self.page_pool.chunk_pos,
                slot_ids=slot_ids,
                chunk_size=self.config.chunk_size,
            )

        if in_cuda_graph:
            if self._use_decay:
                new_m_chunks = torch.div(
                    self.page_pool.num_committed_pages.index_select(0, slots_l),
                    sub,
                    rounding_mode="floor",
                ).to(torch.long)
                self._apply_decay_to_slot_eta_device(slots_l, committed_mask, new_m_chunks)
            if self.config.track == "T2" and boundary_commit_in_graph:
                self._apply_t2_eta_masked_device(slot_ids, committed_mask)
            return committed_mask

        assert prev_committed is not None
        slots_list = slots_l.tolist()
        prev_list = prev_committed.tolist()
        pad = self.pad_slot
        C = self.config.chunk_size

        n_dual = 0
        n_primal = 0
        for s_val, m_pages in zip(slots_list, prev_list):
            si = int(s_val)
            if si == pad or si not in self._slot_to_req:
                continue
            if int(m_pages) > 0:
                n_dual += 1
            else:
                n_primal += 1
            new_pos = self.page_pool.shadow_chunk_pos[si] + 1
            if new_pos >= C:
                self.page_pool.shadow_chunk_pos[si] = 0
                self.page_pool.shadow_committed_pages[si] += sub
            else:
                self.page_pool.shadow_chunk_pos[si] = new_pos
        self._round1plus["dual_decode_steps"] += n_dual
        self._round1plus["primal_decode_steps"] += n_primal

        # Hard-sparse Select-TTT telemetry (host-only path; never runs in CUDA Graph)
        if self._use_slot_eta:
            for s_val, m_pages in zip(slots_list, prev_list):
                si = int(s_val)
                if si == pad or si not in self._slot_to_req:
                    continue
                m_chunks = int(m_pages) // sub
                if m_chunks <= 0:
                    continue
                eff_row = self._get_effective_cpu_etas_for_slot(si, m_chunks, layer_idx=0)
                self._round1plus["total_candidate_chunks"] += m_chunks
                self._round1plus["zero_skipped_chunks"] += sum(1 for e in eff_row if e == 0.0)

        n_commits = int(committed_mask.sum().item())
        if n_commits > 0:
            committed_b_indices = torch.nonzero(committed_mask, as_tuple=False).flatten().tolist()
            real_commits = 0
            for b in committed_b_indices:
                si = int(slots_list[b])
                if si == pad or si not in self._slot_to_req:
                    continue
                real_commits += 1
                new_m = int(self.page_pool.num_committed_pages[si].item())
                self.page_pool.shadow_committed_pages[si] = new_m
                self.page_pool.shadow_chunk_pos[si] = 0
                rid = self._slot_to_req.get(si)
                if rid is not None:
                    self._requests[rid].last_known_committed = new_m
            self._round1plus["zero_flop_commits"] += real_commits
            if self.config.track == "T2":
                self._apply_t2_eta_for_committed(slot_ids, committed_mask)
            if self._use_decay:
                for b in committed_b_indices:
                    s_int = int(slots_list[b])
                    if s_int == pad or s_int not in self._slot_to_req:
                        continue
                    new_m = int(self.page_pool.shadow_committed_pages[s_int])
                    rid = self._slot_to_req.get(s_int)
                    c_pids = (
                        self._requests[rid].assigned_pages[:new_m]
                        if (rid is not None and len(self._requests[rid].assigned_pages) >= new_m)
                        else None
                    )
                    self._refresh_slot_eta_for_decay(
                        s_int, new_m // sub, committed_pids=c_pids
                    )
        return committed_mask

    def _apply_t2_eta_masked_device(
        self,
        slot_ids: torch.Tensor,
        committed_mask: torch.Tensor,
    ) -> None:
        """Zero-host-sync device-side masked T2 Frobenius norm clipping (subpage- & decay-aware)."""
        slots_l = slot_ids.to(torch.long)
        sub = self.page_pool.subpages_per_chunk
        p_size = self.page_pool.page_size
        new_m = self.page_pool.num_committed_pages.index_select(0, slots_l).to(torch.long)
        new_c_idx = torch.clamp(torch.div(new_m, sub, rounding_mode="floor") - 1, min=0)

        clip_val = float(self.config.clip_norm)
        min_denom = max(clip_val, 1e-30)
        lr_val = float(self.config.ttt_lr)

        if sub == 1:
            target_logical = torch.clamp(new_m - 1, min=0)
            pids_l = self.page_pool.page_table[slots_l, target_logical].to(torch.long)
            for l in range(self.num_ttt_layers):
                y_bank = self.page_pool.y_bank_idx(l)
                z_c = self.page_pool.z_pages[l].index_select(0, pids_l).float()
                y_c = self.page_pool.y_pages[y_bank].index_select(0, pids_l).float()
                pw_f32 = self.proj_w_fp32[l]
                if pw_f32 is not None:
                    v_c = torch.matmul(y_c, pw_f32)
                elif self.proj_w[l] is not None:
                    v_c = torch.matmul(y_c, self.proj_w[l].float())
                else:
                    v_c = y_c

                gram_v = torch.bmm(v_c, v_c.transpose(1, 2))
                gram_z = torch.bmm(z_c, z_c.transpose(1, 2))
                norm_sq = torch.clamp((gram_v * gram_z).sum(dim=(1, 2)), min=0.0)
                norms = torch.sqrt(norm_sq)
                denom = torch.clamp(norms, min=min_denom)
                eta_clipped = lr_val * torch.clamp(clip_val / denom, max=1.0)

                old_eta = self.page_pool.eta_pages[l].index_select(0, pids_l)
                self.page_pool.eta_pages[l, pids_l] = torch.where(
                    committed_mask, eta_clipped, old_eta
                )
                if self._use_decay and self._slot_eta_by_layer is not None:
                    old_se = self._slot_eta_by_layer[l][slots_l, new_c_idx]
                    self._slot_eta_by_layer[l][slots_l, new_c_idx] = torch.where(
                        committed_mask, eta_clipped, old_se
                    )
        else:
            B = slots_l.shape[0]
            offsets = torch.arange(-sub, 0, device=self.device, dtype=torch.long)
            logical_mat = torch.clamp(new_m[:, None] + offsets[None, :], min=0)
            pids_mat = self.page_pool.page_table[slots_l[:, None], logical_mat].to(torch.long)
            pids_flat = pids_mat.reshape(-1)
            for l in range(self.num_ttt_layers):
                y_bank = self.page_pool.y_bank_idx(l)
                z_c = (
                    self.page_pool.z_pages[l]
                    .index_select(0, pids_flat)
                    .view(B, sub * p_size, self.config.d_ff)
                    .float()
                )
                y_c = (
                    self.page_pool.y_pages[y_bank]
                    .index_select(0, pids_flat)
                    .view(B, sub * p_size, self.config.d_model)
                    .float()
                )
                pw_f32 = self.proj_w_fp32[l]
                if pw_f32 is not None:
                    v_c = torch.matmul(y_c, pw_f32)
                elif self.proj_w[l] is not None:
                    v_c = torch.matmul(y_c, self.proj_w[l].float())
                else:
                    v_c = y_c

                gram_v = torch.bmm(v_c, v_c.transpose(1, 2))
                gram_z = torch.bmm(z_c, z_c.transpose(1, 2))
                norm_sq = torch.clamp((gram_v * gram_z).sum(dim=(1, 2)), min=0.0)
                norms = torch.sqrt(norm_sq)
                denom = torch.clamp(norms, min=min_denom)
                eta_clipped = lr_val * torch.clamp(clip_val / denom, max=1.0)

                old_eta = self.page_pool.eta_pages[l].index_select(0, pids_flat).view(B, sub)
                new_eta = torch.where(
                    committed_mask[:, None], eta_clipped[:, None].expand(B, sub), old_eta
                )
                self.page_pool.eta_pages[l, pids_flat] = new_eta.reshape(-1)
                if self._use_decay and self._slot_eta_by_layer is not None:
                    old_se = self._slot_eta_by_layer[l][slots_l, new_c_idx]
                    self._slot_eta_by_layer[l][slots_l, new_c_idx] = torch.where(
                        committed_mask, eta_clipped, old_se
                    )

    def _apply_t2_eta_for_committed(
        self,
        slot_ids: torch.Tensor,
        committed_mask: torch.Tensor,
    ) -> None:
        """Compute exact Dual Frobenius-clipped eta_eff for newly committed chunks in Track T2."""
        sub = self.page_pool.subpages_per_chunk
        pad = self.pad_slot
        b_indices = torch.nonzero(committed_mask, as_tuple=False).flatten().tolist()
        for b in b_indices:
            slot = int(slot_ids[b].item())
            if slot == pad or slot not in self._slot_to_req:
                continue
            new_m = int(self.page_pool.num_committed_pages[slot].item())
            c_new = (new_m // sub) - 1
            pids = [
                int(self.page_pool.page_table[slot, new_m - sub + s].item()) for s in range(sub)
            ]
            for l in range(self.num_ttt_layers):
                y_bank = self.page_pool.y_bank_idx(l)
                if sub == 1:
                    z_c = self.page_pool.z_pages[l, pids[0]]
                    y_c = self.page_pool.y_pages[y_bank, pids[0]]
                else:
                    z_c = torch.cat([self.page_pool.z_pages[l, p] for p in pids], dim=0)
                    y_c = torch.cat([self.page_pool.y_pages[y_bank, p] for p in pids], dim=0)
                v_c = self._project_target(l, y_c)
                eta_eff = compute_chunk_eta_eff(
                    v_chunk=v_c,
                    z_chunk=z_c,
                    ttt_lr=self.config.ttt_lr,
                    track="T2",
                    clip_norm=self.config.clip_norm,
                )
                for p in pids:
                    self.page_pool.eta_pages[l, p] = float(eta_eff)
                if self._use_decay and c_new >= 0:
                    self._record_base_eta_at(slot, l, c_new, float(eta_eff), per_layer=True)

    def decode_step(
        self,
        req_ids: Sequence[int],
        z_by_layer: Sequence[torch.Tensor],
        t_by_layer: Sequence[torch.Tensor],
        *,
        auto_promote: bool = False,
        remaining_expected_steps: int = 64,
        promo_latency_ms: float = 8.0,
        saved_ms_per_step: float = 0.0,
        vram_util_frac: float = 0.0,
        force_pytorch: bool = False,
    ) -> List[torch.Tensor]:
        """High-level multi-layer decode step across `req_ids` (handles staging capacity)."""
        self.ensure_staging_capacity(req_ids, lookahead=2)
        slots = [self._get_meta(rid).slot_id for rid in req_ids]
        slot_ids = torch.tensor(slots, device=self.device, dtype=torch.int32)

        single_anchor = self.get_batch_single_anchor_id(req_ids)

        outs: List[torch.Tensor] = []
        for l in range(self.num_ttt_layers):
            out_l = self.decode_layer_step(
                layer_idx=l,
                z_batch=z_by_layer[l].to(device=self.device, dtype=self.dtype),
                t_batch=t_by_layer[l].to(device=self.device, dtype=self.dtype),
                slot_ids=slot_ids,
                single_anchor_id=single_anchor,
                advance_state=False,
                force_pytorch=force_pytorch,
            )
            outs.append(out_l)

        committed_mask = self.finish_decode_step(slot_ids, in_cuda_graph=False)
        if auto_promote and bool(committed_mask.any().item()):
            self.maybe_promote_requests(
                req_ids,
                remaining_expected_steps=remaining_expected_steps,
                promo_latency_ms=promo_latency_ms,
                saved_ms_per_step=saved_ms_per_step,
                vram_util_frac=vram_util_frac,
            )
        return outs

    def maybe_promote_requests(
        self,
        req_ids: Sequence[int],
        *,
        remaining_expected_steps: int = 64,
        promo_latency_ms: float = 8.0,
        saved_ms_per_step: float = 0.0,
        vram_util_frac: float = 0.0,
    ) -> List[int]:
        """Check Rule 2 promotion policy (`auto` / `fixed_k` / `cost_aware`) and promote.

        Counts only active `req_ids` for `anchor_counts` (never dummy prefix owners) and
        decrements `anchor_counts[old_aid]` immediately after each promotion (#3-H3).
        """
        anchor_counts: Dict[int, int] = {}
        for rid in req_ids:
            meta = self._get_meta(rid)
            anchor_counts[meta.anchor_id] = anchor_counts.get(meta.anchor_id, 0) + 1

        sub = self.page_pool.subpages_per_chunk
        promoted: List[int] = []
        for rid in req_ids:
            meta = self._get_meta(rid)
            m = int(self.page_pool.num_committed_pages[meta.slot_id].item())
            self.page_pool.shadow_committed_pages[meta.slot_id] = m
            committed_chunks = m // sub
            committed_tokens = committed_chunks * self.config.chunk_size
            old_aid = meta.anchor_id
            b_a = anchor_counts.get(old_aid, 1)
            if self.config.should_promote_to_primal(
                committed_tokens,
                batch_sharing_anchor=b_a,
                remaining_expected_steps=remaining_expected_steps,
                promo_latency_ms=promo_latency_ms,
                saved_ms_per_step=saved_ms_per_step,
                vram_util_frac=vram_util_frac,
                pool_util_frac=self.page_pool.pool_util_frac,
            ):
                new_aid = self.promote_to_primal(rid)
                anchor_counts[old_aid] = max(0, anchor_counts.get(old_aid, 1) - 1)
                anchor_counts[new_aid] = anchor_counts.get(new_aid, 0) + 1
                promoted.append(rid)
        return promoted

    def promote_to_primal(
        self,
        req_id: int,
        *,
        register_prefix_key: Optional[Tuple[Any, ...]] = None,
    ) -> int:
        """Promote `req_id` from Dual pages to a materialized Primal Anchor.

        Groups sub-chunk physical pages cleanly into logical chunks before calling
        `_materialize_chunks_into_anchor`, preserves any in-progress partial chunk,
        updates static `anchor_ptrs[:, slot]`, and reclaims unreferenced private anchors.
        """
        meta = self._get_meta(req_id)
        slot = meta.slot_id
        m = int(self.page_pool.num_committed_pages[slot].item())
        pos = int(self.page_pool.chunk_pos[slot].item())
        self.page_pool.shadow_chunk_pos[slot] = pos
        if m == 0:
            self.page_pool.shadow_committed_pages[slot] = 0
            return meta.anchor_id

        committed_pids = [int(self.page_pool.page_table[slot, p].item()) for p in range(m)]
        z_chunks: List[List[torch.Tensor]] = []
        y_chunks: List[List[torch.Tensor]] = []
        eta_chunks: List[List[float]] = []

        for l in range(self.num_ttt_layers):
            zc, yc, ec = self._assemble_existing_chunks(l, slot, committed_pids, undecayed=True)
            z_chunks.append(zc)
            y_chunks.append(yc)
            eta_chunks.append(ec)

        old_anchor = meta.anchor_id
        new_anchor = self._materialize_chunks_into_anchor(
            base_anchor_id=old_anchor,
            z_chunks_by_layer=z_chunks,
            y_chunks_by_layer=y_chunks,
            eta_by_layer=eta_chunks,
            prefix_key=register_prefix_key,
        )
        self.anchor_pool.release(old_anchor)
        meta.anchor_id = new_anchor
        meta.mode = "primal"
        self.page_pool.anchor_ids[slot] = new_anchor
        self._sync_req_anchor_ptrs(meta)
        self._sync_req_slab_id(meta)
        self._reset_slot_eta(slot)

        for p in range(m):
            self.page_pool.decref(meta.assigned_pages[p])
        meta.assigned_pages = meta.assigned_pages[m:]
        meta.last_known_committed = 0
        self.page_pool.num_committed_pages[slot] = 0
        self.page_pool.shadow_committed_pages[slot] = 0
        self._sync_slot_page_table(meta)
        self.ensure_staging_capacity([req_id], lookahead=2, use_shadow=True)

        self._round1plus["promotions"] += 1
        self.anchor_pool.poll_deferred_frees()
        return new_anchor

    def publish_prefix_anchor(
        self,
        req_id: int,
        prefix_key: Tuple[Any, ...],
        *,
        switch_request: bool = True,
    ) -> int:
        """Materialize `req_id`'s current state at an exact chunk boundary as a named Radix Anchor.

        Used for causal shared-prefix publication (`publish_prefixes`): does NOT increment
        `_round1plus["promotions"]` so online private controller promotion counts stay clean.
        """
        key = tuple(prefix_key)
        if not key:
            raise ValueError("publish_prefix_anchor requires a non-empty prefix_key")
        meta = self._get_meta(req_id)
        slot = meta.slot_id
        m = int(self.page_pool.num_committed_pages[slot].item())
        pos = int(self.page_pool.chunk_pos[slot].item())
        self.page_pool.shadow_committed_pages[slot] = m
        self.page_pool.shadow_chunk_pos[slot] = pos

        existing_aid = self.anchor_pool._prefix_index.get(key)
        if existing_aid is not None and existing_aid in self.anchor_pool._anchors:
            self.anchor_pool.get(existing_aid)
            if switch_request and meta.anchor_id != existing_aid and m > 0:
                old_anchor = meta.anchor_id
                self.anchor_pool.acquire(existing_aid)
                self.anchor_pool.release(old_anchor)
                meta.anchor_id = existing_aid
                meta.mode = "primal"
                meta.prefix_key = key
                self.page_pool.anchor_ids[slot] = existing_aid
                self._sync_req_anchor_ptrs(meta)
                self._sync_req_slab_id(meta)
                self._reset_slot_eta(slot)
                for p in range(m):
                    self.page_pool.decref(meta.assigned_pages[p])
                meta.assigned_pages = meta.assigned_pages[m:]
                meta.last_known_committed = 0
                self.page_pool.num_committed_pages[slot] = 0
                self.page_pool.shadow_committed_pages[slot] = 0
                self._sync_slot_page_table(meta)
                self.ensure_staging_capacity([req_id], lookahead=2, use_shadow=True)
            return existing_aid

        old_anchor = meta.anchor_id
        if m == 0:
            if old_anchor == 0:
                return 0
            old_entry = self.anchor_pool.get(old_anchor)
            new_anchor = self.anchor_pool.register_anchor(
                layer_tensors=[t.clone().contiguous() for t in old_entry.layer_tensors],
                prefix_key=key,
                parent_id=old_entry.parent_id,
                num_prefix_chunks=old_entry.num_prefix_chunks,
                is_delta_fp32=old_entry.is_delta_fp32,
                acquire_ref=bool(switch_request),
            )
            if switch_request:
                self.anchor_pool.release(old_anchor)
                meta.anchor_id = new_anchor
                meta.mode = "primal"
                meta.prefix_key = key
                self.page_pool.anchor_ids[slot] = new_anchor
                self._sync_req_anchor_ptrs(meta)
                self._sync_req_slab_id(meta)
            self.anchor_pool.poll_deferred_frees()
            return new_anchor

        committed_pids = [int(self.page_pool.page_table[slot, p].item()) for p in range(m)]
        z_chunks: List[List[torch.Tensor]] = []
        y_chunks: List[List[torch.Tensor]] = []
        eta_chunks: List[List[float]] = []
        for l in range(self.num_ttt_layers):
            zc, yc, ec = self._assemble_existing_chunks(l, slot, committed_pids, undecayed=True)
            z_chunks.append(zc)
            y_chunks.append(yc)
            eta_chunks.append(ec)

        new_anchor = self._materialize_chunks_into_anchor(
            base_anchor_id=old_anchor,
            z_chunks_by_layer=z_chunks,
            y_chunks_by_layer=y_chunks,
            eta_by_layer=eta_chunks,
            prefix_key=key,
        )
        if switch_request:
            self.anchor_pool.release(old_anchor)
            meta.anchor_id = new_anchor
            meta.mode = "primal"
            meta.prefix_key = key
            self.page_pool.anchor_ids[slot] = new_anchor
            self._sync_req_anchor_ptrs(meta)
            self._sync_req_slab_id(meta)
            self._reset_slot_eta(slot)
            for p in range(m):
                self.page_pool.decref(meta.assigned_pages[p])
            meta.assigned_pages = meta.assigned_pages[m:]
            meta.last_known_committed = 0
            self.page_pool.num_committed_pages[slot] = 0
            self.page_pool.shadow_committed_pages[slot] = 0
            self._sync_slot_page_table(meta)
            self.ensure_staging_capacity([req_id], lookahead=2, use_shadow=True)
        else:
            # Release caller ref so named anchor stays cached with refcount=0 (LRU-evictable)
            self.anchor_pool.release(new_anchor)

        self.anchor_pool.poll_deferred_frees()
        return new_anchor

    def fork_request(
        self,
        src_id: int,
        dst_id: int,
        *,
        reserve_pages: Optional[int] = None,
    ) -> int:
        """O(1) zero-copy fork: shares Primal Anchor + immutable Dual (sub)pages via refcount."""
        if dst_id in self._requests:
            raise ValueError(f"Destination request {dst_id} already exists")
        if not self._free_slots:
            raise RuntimeError(
                f"No free request slots for fork (max_batch_size={self.config.max_batch_size})"
            )

        src = self._get_meta(src_id)
        src_slot = src.slot_id
        dst_slot = self._free_slots.pop()

        m = int(self.page_pool.num_committed_pages[src_slot].item())
        pos = int(self.page_pool.chunk_pos[src_slot].item())
        p_size = self.page_pool.page_size
        sub = self.page_pool.subpages_per_chunk
        src.last_known_committed = m
        self.page_pool.shadow_committed_pages[src_slot] = m
        self.page_pool.shadow_chunk_pos[src_slot] = pos

        self.anchor_pool.acquire(src.anchor_id)

        if sub == 1:
            extra_reserve = 2 if reserve_pages is None else int(reserve_pages)
            shared_pages = list(src.assigned_pages[:m])
            for pid in shared_pages:
                self.page_pool.incref(pid)
            dst_staging_pid = self.page_pool.alloc_page()
            assigned = shared_pages + [dst_staging_pid]
            for _ in range(max(0, extra_reserve - 1)):
                assigned.append(self.page_pool.alloc_page())
            if pos > 0:
                src_staging_pid = src.assigned_pages[m]
                self.page_pool.z_pages[:, dst_staging_pid, :pos].copy_(
                    self.page_pool.z_pages[:, src_staging_pid, :pos]
                )
                if pos >= 2:
                    self.page_pool.y_pages[:, dst_staging_pid, : pos - 1].copy_(
                        self.page_pool.y_pages[:, src_staging_pid, : pos - 1]
                    )
                self.page_pool.t_hist[:, dst_slot].copy_(self.page_pool.t_hist[:, src_slot])
            else:
                self.page_pool.t_hist[:, dst_slot].zero_()
        else:
            extra_reserve = 1 if reserve_pages is None else int(reserve_pages)
            full_staging_subs = pos // p_size
            sub_rem = pos % p_size
            if self.config.track == "T2":
                # Track T2 writes data-dependent clipped eta onto every subpage at chunk commit;
                # isolate all uncommitted staging subpages while keeping committed [0:m) shared.
                share_staging_subs = 0
            else:
                # Guard y[pos-2] / y[pos-1] cross-subpage mutation (reaches 2 subpages back when p_size == 1)
                if pos >= 1 and sub_rem < 2 and full_staging_subs > 0:
                    isolate_prev_subs = min(
                        full_staging_subs, (2 - sub_rem + p_size - 1) // p_size
                    )
                else:
                    isolate_prev_subs = 0
                share_staging_subs = full_staging_subs - isolate_prev_subs
            shared_pages = list(src.assigned_pages[: m + share_staging_subs])
            for pid in shared_pages:
                self.page_pool.incref(pid)

            assigned = list(shared_pages)
            for s_i in range(share_staging_subs, full_staging_subs):
                src_prev_pid = src.assigned_pages[m + s_i]
                dst_prev_pid = self.page_pool.alloc_page()
                self.page_pool.z_pages[:, dst_prev_pid].copy_(
                    self.page_pool.z_pages[:, src_prev_pid]
                )
                self.page_pool.y_pages[:, dst_prev_pid].copy_(
                    self.page_pool.y_pages[:, src_prev_pid]
                )
                assigned.append(dst_prev_pid)

            dst_active_pid = self.page_pool.alloc_page()
            assigned.append(dst_active_pid)
            if sub_rem > 0:
                src_active_pid = src.assigned_pages[m + full_staging_subs]
                self.page_pool.z_pages[:, dst_active_pid, :sub_rem].copy_(
                    self.page_pool.z_pages[:, src_active_pid, :sub_rem]
                )
                self.page_pool.y_pages[:, dst_active_pid, :sub_rem].copy_(
                    self.page_pool.y_pages[:, src_active_pid, :sub_rem]
                )
            for _ in range(max(0, extra_reserve - 1)):
                assigned.append(self.page_pool.alloc_page())

            if pos > 0:
                self.page_pool.t_hist[:, dst_slot].copy_(self.page_pool.t_hist[:, src_slot])
            else:
                self.page_pool.t_hist[:, dst_slot].zero_()

        self.page_pool.slot_eta_table[dst_slot].copy_(self.page_pool.slot_eta_table[src_slot])
        if self._slot_eta_by_layer is not None:
            for l in range(self.num_ttt_layers):
                self._slot_eta_by_layer[l][dst_slot].copy_(self._slot_eta_by_layer[l][src_slot])
        if self._custom_eta_slots.get(src_slot, False):
            self._custom_eta_slots[dst_slot] = True
        else:
            self._custom_eta_slots.pop(dst_slot, None)
        if src_slot in self._slot_base_etas_shared:
            self._slot_base_etas_shared[dst_slot] = list(self._slot_base_etas_shared[src_slot])
        else:
            self._slot_base_etas_shared.pop(dst_slot, None)
        if src_slot in self._slot_base_etas_by_layer:
            self._slot_base_etas_by_layer[dst_slot] = [
                list(row) for row in self._slot_base_etas_by_layer[src_slot]
            ]
        else:
            self._slot_base_etas_by_layer.pop(dst_slot, None)

        dst_meta = _RequestMeta(
            req_id=dst_id,
            slot_id=dst_slot,
            anchor_id=src.anchor_id,
            assigned_pages=assigned,
            last_known_committed=m,
            prefix_key=src.prefix_key,
            mode=src.mode,
        )
        self._requests[dst_id] = dst_meta
        self._slot_to_req[dst_slot] = dst_id

        self.page_pool.num_committed_pages[dst_slot] = m
        self.page_pool.shadow_committed_pages[dst_slot] = m
        self.page_pool.anchor_ids[dst_slot] = src.anchor_id
        self.page_pool.anchor_slab_ids[dst_slot] = self.page_pool.anchor_slab_ids[src_slot]
        self._sync_req_anchor_ptrs(dst_meta)
        self.page_pool.chunk_pos[dst_slot] = pos
        self.page_pool.shadow_chunk_pos[dst_slot] = pos
        self._sync_slot_page_table(dst_meta)

        self._round1plus["forks"] += 1
        return dst_slot

    def rollback_request(self, req_id: int, to_page_count: int) -> None:
        """O(1) pointer rewind rollback (realigned to logical chunk boundary)."""
        meta = self._get_meta(req_id)
        slot = meta.slot_id
        sub = self.page_pool.subpages_per_chunk
        cur_m = int(self.page_pool.num_committed_pages[slot].item())
        if to_page_count < 0 or to_page_count > cur_m:
            raise ValueError(
                f"Invalid rollback target to_page_count={to_page_count} "
                f"(current committed={cur_m})"
            )
        if to_page_count % sub != 0:
            raise ValueError(
                f"Rollback target to_page_count={to_page_count} must be divisible by "
                f"subpages_per_chunk={sub}"
            )

        for p in range(to_page_count, cur_m):
            self.page_pool.decref(meta.assigned_pages[p])

        kept_committed = meta.assigned_pages[:to_page_count]
        kept_staging = meta.assigned_pages[cur_m:]
        meta.assigned_pages = kept_committed + kept_staging
        meta.last_known_committed = to_page_count

        to_chunks = to_page_count // sub
        if slot in self._slot_base_etas_shared:
            self._slot_base_etas_shared[slot] = self._slot_base_etas_shared[slot][:to_chunks]
        if slot in self._slot_base_etas_by_layer:
            self._slot_base_etas_by_layer[slot] = [
                row[:to_chunks] for row in self._slot_base_etas_by_layer[slot]
            ]
        if self._use_decay:
            self._refresh_slot_eta_for_decay(slot, to_chunks, committed_pids=kept_committed)
        elif slot in self._custom_eta_slots:
            self.page_pool.slot_eta_table[slot, to_chunks:].fill_(float(self.config.ttt_lr))
            if self._slot_eta_by_layer is not None:
                for l in range(self.num_ttt_layers):
                    self._slot_eta_by_layer[l][slot, to_chunks:].fill_(float(self.config.ttt_lr))

        self.page_pool.num_committed_pages[slot] = to_page_count
        self.page_pool.shadow_committed_pages[slot] = to_page_count
        self.page_pool.chunk_pos[slot] = 0
        self.page_pool.shadow_chunk_pos[slot] = 0
        self.page_pool.t_hist[:, slot].zero_()
        self._sync_req_anchor_ptrs(meta)
        self._sync_slot_page_table(meta)
        self.ensure_staging_capacity([req_id], lookahead=2, use_shadow=True)

        self._round1plus["rollbacks"] += 1

    # ------------------------------------------------------------------
    # Complete 5-state RollbackCheckpoint lifecycle (#4-H7)
    # ------------------------------------------------------------------
    def capture_rollback_checkpoint(self, req_id: int) -> RollbackCheckpoint:
        """Capture a bit-exact 5-state rollback checkpoint for `req_id` (#4-H7).

        Pins `anchor_pool.acquire(anchor_id)` and `page_pool.incref(pid)` for every
        committed Dual page so subsequent promotions, chunk commits, or evictions cannot
        reclaim checkpointed state until `release_rollback_checkpoint(ckpt)` is called.
        """
        meta = self._get_meta(req_id)
        slot = meta.slot_id
        p_size = self.page_pool.page_size

        # Sync authoritative device state into CPU shadow counters (outside CG)
        m = int(self.page_pool.num_committed_pages[slot].item())
        pos = int(self.page_pool.chunk_pos[slot].item())
        self.page_pool.shadow_committed_pages[slot] = m
        self.page_pool.shadow_chunk_pos[slot] = pos
        meta.last_known_committed = m

        # State (1): Pin anchor & committed pages, and copy partial tail staging slices
        anchor_id = meta.anchor_id
        self.anchor_pool.acquire(anchor_id)
        committed_pids = list(meta.assigned_pages[:m])
        for pid in committed_pids:
            self.page_pool.incref(pid)

        if pos > 0:
            full_subs = pos // p_size
            rem = pos % p_size
            z_parts: List[torch.Tensor] = [
                self.page_pool.z_pages[:, meta.assigned_pages[m + s_i], :p_size]
                for s_i in range(full_subs)
            ]
            y_parts: List[torch.Tensor] = [
                self.page_pool.y_pages[:, meta.assigned_pages[m + s_i], :p_size]
                for s_i in range(full_subs)
            ]
            if rem > 0:
                z_parts.append(self.page_pool.z_pages[:, meta.assigned_pages[m + full_subs], :rem])
                y_parts.append(self.page_pool.y_pages[:, meta.assigned_pages[m + full_subs], :rem])
            z_tail_slice = torch.cat(z_parts, dim=1).clone()
            y_tail_slice = torch.cat(y_parts, dim=1).clone()
        else:
            z_tail_slice = self.page_pool.z_pages.new_empty(
                (self.num_ttt_layers, 0, self.config.d_ff)
            )
            y_tail_slice = self.page_pool.y_pages.new_empty(
                (self.page_pool.num_y_banks, 0, self.config.d_model)
            )

        # State (2): 5-tap Conv1D sliding window history
        t_hist_clone = self.page_pool.t_hist[:, slot].clone()

        # State (3): Full eta state (slot_eta_table, per-layer slot_eta, base eta caches, pinned eta_pages)
        slot_eta_row = self.page_pool.slot_eta_table[slot].clone()
        slot_eta_by_layer_rows = (
            [tbl[slot].clone() for tbl in self._slot_eta_by_layer]
            if self._slot_eta_by_layer is not None
            else None
        )
        custom_eta_flag = bool(self._custom_eta_slots.get(slot, False))
        base_etas_shared = (
            list(self._slot_base_etas_shared[slot])
            if slot in self._slot_base_etas_shared
            else None
        )
        base_etas_by_layer = (
            [list(row) for row in self._slot_base_etas_by_layer[slot]]
            if slot in self._slot_base_etas_by_layer
            else None
        )
        if committed_pids:
            pid_idx = torch.tensor(committed_pids, device=self.device, dtype=torch.long)
            pinned_eta_pages = self.page_pool.eta_pages[:, pid_idx].clone()
        else:
            pinned_eta_pages = self.page_pool.eta_pages.new_empty((self.num_ttt_layers, 0))

        ckpt = RollbackCheckpoint(
            req_id=req_id,
            slot_id=slot,
            anchor_id=anchor_id,
            prefix_key=meta.prefix_key,
            mode=meta.mode,
            committed_pids=committed_pids,
            num_committed_pages=m,
            chunk_pos=pos,
            z_tail_slice=z_tail_slice,
            y_tail_slice=y_tail_slice,
            t_hist=t_hist_clone,
            slot_eta_row=slot_eta_row,
            slot_eta_by_layer_rows=slot_eta_by_layer_rows,
            custom_eta_flag=custom_eta_flag,
            base_etas_shared=base_etas_shared,
            base_etas_by_layer=base_etas_by_layer,
            pinned_eta_pages=pinned_eta_pages,
            shadow_committed_pages=m,
            shadow_chunk_pos=pos,
            released=False,
        )
        self._active_checkpoints.append(ckpt)
        return ckpt

    def restore_rollback_checkpoint(self, req_id: int, ckpt: RollbackCheckpoint) -> None:
        """Bit-exact restoration of all 5 states from `ckpt` + `anchor_ptrs` sync (#4-H7).

        Acquires fresh request-owned references on the restored anchor/pages and releases
        all discarded post-checkpoint pages and promoted anchors (keeping `ckpt`'s own pin
        intact until `release_rollback_checkpoint(ckpt)` is called).
        """
        if ckpt.released:
            raise RuntimeError("Cannot restore a RollbackCheckpoint that has already been released")
        if ckpt.req_id != req_id:
            raise ValueError(
                f"Checkpoint req_id={ckpt.req_id} does not match target req_id={req_id}"
            )
        meta = self._get_meta(req_id)
        slot = meta.slot_id
        if ckpt.slot_id != slot:
            raise ValueError(
                f"Checkpoint slot_id={ckpt.slot_id} does not match active slot_id={slot}"
            )

        # 1) Restore Primal Anchor refcount & static pointer table (acquire before release)
        old_anchor = meta.anchor_id
        self.anchor_pool.acquire(ckpt.anchor_id)
        self.anchor_pool.release(old_anchor)
        meta.anchor_id = ckpt.anchor_id
        meta.prefix_key = ckpt.prefix_key
        meta.mode = ckpt.mode
        self.page_pool.anchor_ids[slot] = ckpt.anchor_id
        self._sync_req_anchor_ptrs(meta)
        self._sync_req_slab_id(meta)

        # 2) Restore committed Dual pages (incref restored pages BEFORE decref discarded pages)
        for pid in ckpt.committed_pids:
            self.page_pool.incref(pid)
        for pid in meta.assigned_pages:
            self.page_pool.decref(pid)

        if ckpt.committed_pids:
            pid_idx = torch.tensor(ckpt.committed_pids, device=self.device, dtype=torch.long)
            self.page_pool.eta_pages[:, pid_idx] = ckpt.pinned_eta_pages

        # Allocate fresh private staging pages for partial tail (zero aliasing with any sibling)
        p_size = self.page_pool.page_size
        pos = int(ckpt.chunk_pos)
        full_subs = pos // p_size
        rem = pos % p_size
        init_staging_count = full_subs + 1
        new_staging = [self.page_pool.alloc_page() for _ in range(init_staging_count)]
        for s_i in range(full_subs):
            pid = new_staging[s_i]
            t0 = s_i * p_size
            t1 = t0 + p_size
            self.page_pool.z_pages[:, pid, :p_size].copy_(ckpt.z_tail_slice[:, t0:t1])
            self.page_pool.y_pages[:, pid, :p_size].copy_(ckpt.y_tail_slice[:, t0:t1])
        if rem > 0:
            pid = new_staging[full_subs]
            t0 = full_subs * p_size
            self.page_pool.z_pages[:, pid, :rem].copy_(ckpt.z_tail_slice[:, t0:pos])
            self.page_pool.y_pages[:, pid, :rem].copy_(ckpt.y_tail_slice[:, t0:pos])

        meta.assigned_pages = list(ckpt.committed_pids) + new_staging
        meta.last_known_committed = ckpt.num_committed_pages
        self.page_pool.num_committed_pages[slot] = ckpt.num_committed_pages
        self.page_pool.chunk_pos[slot] = pos

        # 3) Restore 5-tap Conv1D sliding window history
        self.page_pool.t_hist[:, slot].copy_(ckpt.t_hist)

        # 4) Restore full eta state
        self.page_pool.slot_eta_table[slot].copy_(ckpt.slot_eta_row)
        if ckpt.slot_eta_by_layer_rows is not None:
            tables = self._ensure_slot_eta_by_layer()
            for l, row in enumerate(ckpt.slot_eta_by_layer_rows):
                tables[l][slot].copy_(row)
        elif self._slot_eta_by_layer is not None:
            for l in range(self.num_ttt_layers):
                self._slot_eta_by_layer[l][slot].copy_(ckpt.slot_eta_row)
        if ckpt.custom_eta_flag:
            self._custom_eta_slots[slot] = True
            self._use_slot_eta = True
        else:
            self._custom_eta_slots.pop(slot, None)
        if ckpt.base_etas_shared is not None:
            self._slot_base_etas_shared[slot] = list(ckpt.base_etas_shared)
        else:
            self._slot_base_etas_shared.pop(slot, None)
        if ckpt.base_etas_by_layer is not None:
            self._slot_base_etas_by_layer[slot] = [list(r) for r in ckpt.base_etas_by_layer]
        else:
            self._slot_base_etas_by_layer.pop(slot, None)

        # 5) Restore CPU shadow counters, sync page table, and ensure lookahead staging
        self.page_pool.shadow_committed_pages[slot] = ckpt.shadow_committed_pages
        self.page_pool.shadow_chunk_pos[slot] = ckpt.shadow_chunk_pos
        self._sync_slot_page_table(meta)
        self.ensure_staging_capacity([req_id], lookahead=2, use_shadow=True)

        self._round1plus["rollbacks"] += 1
        self.anchor_pool.poll_deferred_frees()

    def release_rollback_checkpoint(self, ckpt: Optional[RollbackCheckpoint]) -> None:
        """Release all pinned anchor and page refcounts held by `ckpt` (idempotent, zero leak)."""
        if ckpt is None or ckpt.released:
            return
        ckpt.released = True
        self.anchor_pool.release(ckpt.anchor_id)
        for pid in ckpt.committed_pids:
            self.page_pool.decref(pid)
        try:
            self._active_checkpoints.remove(ckpt)
        except ValueError:
            pass
        self.anchor_pool.poll_deferred_frees()

    def free_request(self, req_id: int) -> None:
        """Release all pages, anchor reference, pointer table entries, and request slot."""
        meta = self._requests.pop(req_id, None)
        if meta is None:
            return
        slot = meta.slot_id
        self._slot_to_req.pop(slot, None)
        self._clear_slot_anchor_ptrs(slot)
        self.anchor_pool.release(meta.anchor_id)
        for pid in meta.assigned_pages:
            self.page_pool.decref(pid)
        self.page_pool.page_table[slot, :].fill_(self.page_pool.dummy_pid)
        self.page_pool.num_committed_pages[slot] = 0
        self.page_pool.shadow_committed_pages[slot] = 0
        self.page_pool.chunk_pos[slot] = 0
        self.page_pool.shadow_chunk_pos[slot] = 0
        self.page_pool.anchor_ids[slot] = 0
        self.page_pool.anchor_slab_ids[slot] = 0
        self._reset_slot_eta(slot)
        self._free_slots.append(slot)
        self.anchor_pool.poll_deferred_frees()

    def reset_serving_state(self, *, reset_telemetry: bool = True) -> None:
        """Clear all requests, checkpoints, anchors, page pool, deferred frees, shadow counters,
        and restore `pad_slot -> dummy_pid` for clean cross-(QPS, seed) graph-pool reuse (#11 §3.3).
        """
        for ckpt in list(self._active_checkpoints):
            ckpt.released = True
        self._active_checkpoints.clear()

        self._requests.clear()
        self._slot_to_req.clear()
        self._free_slots = list(range(self.config.max_batch_size - 1, -1, -1))

        self.anchor_pool.reset()
        self.page_pool.reset()

        self.anchor_ptrs.zero_()
        self._anchor_tensor_refs = [
            [None] * self.max_slots for _ in range(self.num_ttt_layers)
        ]
        if self.delta_ptrs is not None:
            self.delta_ptrs.zero_()
            self._delta_tensor_refs = [
                [None] * self.max_slots for _ in range(self.num_ttt_layers)
            ]
        self._has_any_delta_fp32_anchor = False

        self._anchor_to_slab = {0: 0}
        self._free_slab_slots = list(range(self.config.anchor_pool_size - 1, 0, -1))

        self._custom_eta_slots.clear()
        self._slot_base_etas_shared.clear()
        self._slot_base_etas_by_layer.clear()
        self._last_installed_skip_stats = None
        self._use_slot_eta = self._use_decay
        if self._slot_eta_by_layer is not None:
            for l in range(self.num_ttt_layers):
                self._slot_eta_by_layer[l].fill_(float(self.config.ttt_lr))

        self.reset_pad_slot()

        if reset_telemetry:
            for k in self._round0:
                self._round0[k] = 0
            for k in self._round1plus:
                self._round1plus[k] = 0

    def get_effective_weight_fp32(self, req_id: int, layer_idx: int) -> torch.Tensor:
        """Reconstruct exact FP32 effective W_down (with exponential decay when gamma < 1).

        W_eff = gamma^rem * W_anchor + sum_{q=0}^{rem-1} (eta_q * gamma^(rem-1-q)) V_q^T Z_q
        """
        meta = self._get_meta(req_id)
        entry = self.anchor_pool.get(meta.anchor_id)
        if meta.anchor_id == 0 or not entry.is_delta_fp32:
            w = entry.layer_tensors[layer_idx].float().clone()
        else:
            w = self.w_down_0[layer_idx].float() + entry.layer_tensors[layer_idx].float()

        m = int(self.page_pool.num_committed_pages[meta.slot_id].item())
        sub = self.page_pool.subpages_per_chunk
        m_chunks = m // sub
        if self._use_decay and m_chunks > 0:
            w = w * (self._decay_gamma ** m_chunks)

        y_bank = self.page_pool.y_bank_idx(layer_idx)
        se_table = self._slot_eta_table_for_layer(layer_idx)
        use_slot_table = se_table is not None and (
            self._use_decay or self._custom_eta_slots.get(meta.slot_id, False)
        )
        for p in range(m):
            pid = int(self.page_pool.page_table[meta.slot_id, p].item())
            zp = self.page_pool.z_pages[layer_idx, pid].float()
            yp = self.page_pool.y_pages[y_bank, pid].float()
            if use_slot_table and se_table is not None:
                eta = float(se_table[meta.slot_id, p // sub].item())
            else:
                eta = float(self.page_pool.eta_pages[layer_idx, pid].item())
            if eta == 0.0:
                continue
            vp = self._project_target(layer_idx, yp)
            w = w + eta * (vp.T @ zp)
        return w

    def get_telemetry(self) -> Dict[str, Any]:
        """Return strictly separated round0/round1plus counters and real backend info."""
        if self._used_triton_kernel and not self._used_pytorch_fallback:
            actual_path = "triton_flash_dual_ttt"
        elif self._used_triton_kernel and self._used_pytorch_fallback:
            actual_path = "mixed_triton_and_pytorch"
        elif self._used_pytorch_fallback:
            actual_path = "pytorch_dual_fallback"
        else:
            actual_path = "triton_ready" if (TRITON_AVAILABLE and self.device.type == "cuda") else "pytorch_ready"

        slab_bytes = 0
        if self.anchor_slab is not None:
            slab_bytes += self.anchor_slab.numel() * self.anchor_slab.element_size()
        if self.delta_slab is not None:
            slab_bytes += self.delta_slab.numel() * self.delta_slab.element_size()

        anchor_ptrs_bytes = int(self.anchor_ptrs.numel() * self.anchor_ptrs.element_size())
        if self.delta_ptrs is not None:
            anchor_ptrs_bytes += int(self.delta_ptrs.numel() * self.delta_ptrs.element_size())

        total_cand = int(self._round1plus["total_candidate_chunks"])
        zero_skip = int(self._round1plus["zero_skipped_chunks"])
        eff_skip_ratio = (float(zero_skip) / float(total_cand)) if total_cand > 0 else 0.0
        r1 = dict(self._round1plus)
        r1["effective_skip_ratio"] = eff_skip_ratio

        return {
            "round0": dict(self._round0),
            "round1plus": r1,
            "actual_execution_path": actual_path,
            "active_requests": len(self._requests),
            "active_rollback_checkpoints": len(self._active_checkpoints),
            "use_slot_eta": self._use_slot_eta,
            "ttt_decay_gamma": self._decay_gamma,
            "zero_skipped_chunks": zero_skip,
            "total_candidate_chunks": total_cand,
            "effective_skip_ratio": eff_skip_ratio,
            "last_installed_skip_stats": (
                dict(self._last_installed_skip_stats)
                if self._last_installed_skip_stats is not None
                else None
            ),
            "fp32_proj_readout": self.config.fp32_proj_readout,
            "page_pool": {
                "used_pages": self.page_pool.num_used_pages,
                "free_pages": self.page_pool.num_free_pages,
                "pool_size": self.page_pool.pool_size,
                "allocated_pool_size": self.page_pool.allocated_pool_size,
                "dummy_pid": self.page_pool.dummy_pid,
                "pad_slot": self.page_pool.pad_slot,
                "pool_util_frac": self.page_pool.pool_util_frac,
                "physical_page_size": self.page_pool.page_size,
                "subpages_per_chunk": self.page_pool.subpages_per_chunk,
                "pool_bytes": self.page_pool.memory_bytes(),
            },
            "anchor_pool": self.anchor_pool.stats(),
            "anchor_ptrs_bytes": anchor_ptrs_bytes,
            "anchor_slab_bytes": slab_bytes,
        }
