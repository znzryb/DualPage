"""Fair, high-performance SOTA baselines for DualPage evaluation.

Implements:
1. `RWTTTBaseline` (EMNLP 2026 RW-TTT): Per-request dense BF16 fast weights,
   batched `torch.bmm` readout, READ/WRITE phase split on chunk boundaries,
   dense weight cloning for fork/rollback snapshots.
2. `PLLMFP32Baseline` (ICML 2026 pLLM): Single frozen BF16 base W_0 + per-request
   paged FP32 dense delta matrices, fast Triton streaming FP32 readout kernel
   (zero temporary tensor copies), FP32 dense delta update at chunk boundaries.
3. `StaticBaseBaseline`: Frozen W_0 ceiling (no TTT state or updates).

All baselines share the exact same chunk visibility rule ("chunk-updated,
read-old-within-chunk"), `conv_w`, `proj_w`, and Track T1/T2 math as DualPage.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

from .config import DualPageConfig
from .kernels.flash_dual_ttt import (
    TRITON_AVAILABLE,
    paged_primal_bf16_ptr_readout,
    paged_primal_block_gemm_ptr,
    paged_primal_fp32_ptr_readout,
    paged_primal_fp32_readout,
)
from .reference import compute_chunk_eta_eff, intra_chunk_conv1d
from .ttt_ntp import dense_specnorm_sigma


def _compute_chunk_delta_and_eta(
    z_c: torch.Tensor,
    t_c: torch.Tensor,
    conv_w: Optional[torch.Tensor],
    proj_w: Optional[torch.Tensor],
    config: DualPageConfig,
    *,
    eta_override: Optional[float] = None,
) -> Tuple[torch.Tensor, float]:
    """Compute FP32 unscaled chunk delta `[d_model, d_ff]` and effective scalar eta.

    Handles both In-Place TTT (`conv5`) and TTT-NTP (`next`, optional `specnorm`),
    plus optional Select-TTT per-chunk `eta_override`.
    """
    if config.ttt_predict_mode == "next":
        if z_c.shape[0] <= 1:
            return z_c.new_zeros((config.d_model, config.d_ff), dtype=torch.float32), 0.0
        h_src = z_c[:-1].float()
        tgt_t = t_c[1:].float()
        v_c = (tgt_t @ proj_w.float()) if proj_w is not None else tgt_t
        delta_raw_f32 = v_c.T @ h_src
        if eta_override is not None:
            return delta_raw_f32, float(eta_override)
        if config.ttt_inner_opt == "specnorm":
            sigma = dense_specnorm_sigma(delta_raw_f32, num_iters=5)
            return delta_raw_f32, float(config.ttt_lr) / sigma
        return delta_raw_f32, float(config.ttt_lr)

    assert conv_w is not None
    t_conv = intra_chunk_conv1d(t_c, conv_w)
    v_c = (t_conv.float() @ proj_w.float()) if proj_w is not None else t_conv.float()
    delta_raw_f32 = v_c.T @ z_c.float()
    if eta_override is not None:
        return delta_raw_f32, float(eta_override)
    eta_eff = compute_chunk_eta_eff(
        v_chunk=v_c,
        z_chunk=z_c,
        ttt_lr=config.ttt_lr,
        track=config.track,
        clip_norm=config.clip_norm,
        delta_raw_fp32=delta_raw_f32,
    )
    return delta_raw_f32, float(eta_eff)


def _apply_row_norm_preserve(
    out_unscaled: torch.Tensor,
    w_cur_f32: torch.Tensor,
    init_norm: Optional[torch.Tensor],
) -> torch.Tensor:
    """Apply exact TTT-NTP row-wise renormalization to readout output."""
    if init_norm is None:
        return out_unscaled
    cur_norm = w_cur_f32.norm(dim=-1).clamp_min(1e-5)
    scale = init_norm / cur_norm
    return out_unscaled * scale


def _apply_row_norm_preserve_w(
    w_cur: torch.Tensor,
    init_norm: Optional[torch.Tensor],
) -> torch.Tensor:
    """Row-wise renormalize weight matrix `w_cur` `[..., d_model, d_ff]`."""
    if init_norm is None:
        return w_cur
    w_f = w_cur.float()
    cur_norm = w_f.norm(dim=-1, keepdim=True).clamp_min(1e-5)
    shape = (1,) * (w_f.ndim - 2) + (init_norm.shape[0], 1)
    return (w_f / cur_norm * init_norm.reshape(shape)).to(w_cur.dtype)


class StaticBaseBaseline:
    """Frozen pretrained W_0 baseline (no TTT fast weights, upper-bound throughput ceiling)."""

    def __init__(
        self,
        config: DualPageConfig,
        w_down_0_layers: Sequence[torch.Tensor],
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        self.config = config
        self.device = w_down_0_layers[0].device if device is None else device
        self.dtype = config.torch_dtype if dtype is None else dtype
        self.num_ttt_layers = config.num_ttt_layers
        self.w_down_0 = [w.detach().to(device=self.device, dtype=self.dtype) for w in w_down_0_layers]
        self._requests: Dict[int, int] = {}
        self._free_slots: List[int] = list(range(config.max_batch_size - 1, -1, -1))
        self._decode_steps = 0

    def register_request(self, req_id: int, **kwargs: Any) -> int:
        if req_id in self._requests:
            raise ValueError(f"Request {req_id} already registered")
        slot = self._free_slots.pop()
        self._requests[req_id] = slot
        return slot

    def get_slot_id(self, req_id: int) -> int:
        return self._requests[req_id]

    def free_request(self, req_id: int) -> None:
        slot = self._requests.pop(req_id, None)
        if slot is not None:
            self._free_slots.append(slot)

    def fork_request(self, src_id: int, dst_id: int) -> int:
        return self.register_request(dst_id)

    def prefill_chunks(
        self,
        req_id: int,
        z_by_layer: Sequence[torch.Tensor],
        t_by_layer: Sequence[torch.Tensor],
    ) -> List[torch.Tensor]:
        return [
            torch.matmul(z_by_layer[l].to(self.device, self.dtype), self.w_down_0[l].T)
            for l in range(self.num_ttt_layers)
        ]

    def decode_layer_step(
        self,
        layer_idx: int,
        z_batch: torch.Tensor,
        t_batch: torch.Tensor,
        slot_ids: torch.Tensor,
        **kwargs: Any,
    ) -> torch.Tensor:
        return torch.matmul(z_batch, self.w_down_0[layer_idx].T)

    def finish_decode_step(self, slot_ids: torch.Tensor, *, in_cuda_graph: bool = False) -> None:
        if not in_cuda_graph:
            self._decode_steps += int(slot_ids.shape[0])

    def decode_step(
        self,
        req_ids: Sequence[int],
        z_by_layer: Sequence[torch.Tensor],
        t_by_layer: Sequence[torch.Tensor],
    ) -> List[torch.Tensor]:
        slots = torch.tensor(
            [self._requests[r] for r in req_ids], device=self.device, dtype=torch.int32
        )
        outs = [
            self.decode_layer_step(
                l,
                z_by_layer[l].to(self.device, self.dtype),
                t_by_layer[l].to(self.device, self.dtype),
                slots,
            )
            for l in range(self.num_ttt_layers)
        ]
        self.finish_decode_step(slots)
        return outs

    def reset_serving_state(self, *, keep_shared_anchors: bool = False) -> None:
        self._requests.clear()
        self._free_slots = list(range(self.config.max_batch_size - 1, -1, -1))
        self._decode_steps = 0

    def memory_bytes(self) -> int:
        return 0

    def get_telemetry(self) -> Dict[str, Any]:
        return {
            "baseline": "static_base",
            "actual_execution_path": "cublas_static_w0",
            "decode_steps": self._decode_steps,
            "state_bytes": 0,
        }


class RWTTTBaseline:
    """Faithful EMNLP 2026 RW-TTT Primal BF16 serving baseline.

    Maintains per-request dense BF16 fast weights `[num_ttt_layers, max_batch, d_model, d_ff]`,
    reads via batched `torch.bmm`, and executes READ/WRITE chunk-boundary splits
    when requests hit `chunk_pos == C - 1`.
    """

    def __init__(
        self,
        config: DualPageConfig,
        w_down_0_layers: Sequence[torch.Tensor],
        conv_w_layers: Sequence[torch.Tensor],
        proj_w_layers: Optional[Sequence[Optional[torch.Tensor]]] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        self.config = config
        self.device = w_down_0_layers[0].device if device is None else device
        self.dtype = config.torch_dtype if dtype is None else dtype
        self.num_ttt_layers = config.num_ttt_layers
        self.max_batch = config.max_batch_size
        self.chunk_size = config.chunk_size

        self.w_down_0 = [w.detach().to(device=self.device, dtype=self.dtype) for w in w_down_0_layers]
        self.conv_w = [
            (c.detach().to(device=self.device, dtype=self.dtype) if c is not None else None)
            for c in conv_w_layers
        ] if conv_w_layers else [None] * self.num_ttt_layers
        self.init_norm: Optional[List[torch.Tensor]] = (
            [w.float().norm(dim=-1) for w in self.w_down_0]
            if config.ttt_norm_preserve
            else None
        )
        self.init_norm_sq: Optional[torch.Tensor] = (
            torch.stack([n * n for n in self.init_norm], dim=0).contiguous()
            if self.init_norm is not None
            else None
        )
        self.row_norm_sq: Optional[torch.Tensor] = (
            self.init_norm_sq[:, None, :]
            .expand(self.num_ttt_layers, self.max_batch, config.d_model)
            .contiguous()
            .clone()
            if self.init_norm_sq is not None
            else None
        )
        if proj_w_layers is None or not config.ttt_proj:
            self.proj_w: List[Optional[torch.Tensor]] = [None] * self.num_ttt_layers
        else:
            self.proj_w = [
                (p.detach().to(device=self.device, dtype=self.dtype) if p is not None else None)
                for p in proj_w_layers
            ]

        # Dense per-request BF16 fast-weight pool
        self.w_pool = torch.empty(
            (self.num_ttt_layers, self.max_batch, config.d_model, config.d_ff),
            device=self.device,
            dtype=self.dtype,
        )
        # Per-request chunk tail buffers
        self.num_y_banks = (
            1
            if (config.ttt_target == "input_embed" and config.ttt_predict_mode == "conv5")
            else self.num_ttt_layers
        )
        self.z_tail = torch.zeros(
            (self.num_ttt_layers, self.max_batch, self.chunk_size, config.d_ff),
            device=self.device,
            dtype=self.dtype,
        )
        self.t_tail = torch.zeros(
            (self.num_y_banks, self.max_batch, self.chunk_size, config.d_model),
            device=self.device,
            dtype=self.dtype,
        )
        self.chunk_pos = torch.zeros((self.max_batch,), device=self.device, dtype=torch.int32)

        self._free_slots: List[int] = list(range(self.max_batch - 1, -1, -1))
        self._requests: Dict[int, int] = {}
        self._snapshots: Dict[int, List[torch.Tensor]] = {}
        self._query_eta_scales: Dict[int, Optional[List[float]]] = {}

        self._decode_steps = 0
        self._write_commits = 0
        self._phase_split_events = 0
        self._forks = 0
        self._rollbacks = 0

    def _y_bank(self, layer_idx: int) -> int:
        return 0 if self.num_y_banks == 1 else layer_idx

    def _project_target(self, layer_idx: int, y: torch.Tensor) -> torch.Tensor:
        pw = self.proj_w[layer_idx]
        if pw is None:
            return y
        return (y.float() @ pw.float()).to(y.dtype)

    def set_query_eta_scale(self, req_id: int, eta_scales: Optional[Sequence[float]]) -> None:
        """Assign per-chunk effective eta scale for Select-TTT baselines."""
        self._query_eta_scales[req_id] = None if eta_scales is None else [float(x) for x in eta_scales]

    def register_request(self, req_id: int, **kwargs: Any) -> int:
        if req_id in self._requests:
            raise ValueError(f"Request {req_id} already registered")
        if not self._free_slots:
            raise RuntimeError(f"RWTTTBaseline out of slots (max_batch={self.max_batch})")
        slot = self._free_slots.pop()
        self._requests[req_id] = slot
        for l in range(self.num_ttt_layers):
            self.w_pool[l, slot].copy_(self.w_down_0[l])
            if self.row_norm_sq is not None and self.init_norm_sq is not None:
                self.row_norm_sq[l, slot].copy_(self.init_norm_sq[l])
        self.chunk_pos[slot] = 0
        return slot

    def get_slot_id(self, req_id: int) -> int:
        return self._requests[req_id]

    def set_chunk_pos(self, req_id: int, pos: int) -> None:
        """Set intra-chunk phase (used in phase-skew benchmarks)."""
        slot = self._requests[req_id]
        self.chunk_pos[slot] = int(pos) % self.chunk_size

    def _update_row_norm_sq_slot(self, layer_idx: int, slot: int) -> None:
        if self.row_norm_sq is not None:
            w_f = self.w_pool[layer_idx, slot].float()
            self.row_norm_sq[layer_idx, slot].copy_((w_f * w_f).sum(dim=-1))

    def _commit_slot_chunk(self, slot: int) -> None:
        """Execute dense V^T @ Z GEMM and BF16 in-place update on w_pool[:, slot]."""
        for l in range(self.num_ttt_layers):
            z_c = self.z_tail[l, slot]
            t_c = self.t_tail[self._y_bank(l), slot]
            delta_raw_f32, eta_eff = _compute_chunk_delta_and_eta(
                z_c, t_c, self.conv_w[l], self.proj_w[l], self.config
            )
            delta_bf16 = (eta_eff * delta_raw_f32).to(self.dtype)
            self.w_pool[l, slot].add_(delta_bf16)
            self._update_row_norm_sq_slot(l, slot)

    def prefill_single_layer(
        self,
        layer_idx: int,
        req_id: int,
        z_seq: torch.Tensor,
        t_seq: torch.Tensor,
        *,
        update_chunk_pos: bool = True,
        query_eta_scale: Optional[Sequence[float]] = None,
    ) -> torch.Tensor:
        """Single-pass exact prefill for one TTT layer (eliminates double prefill compute)."""
        slot = self._requests[req_id]
        C = self.chunk_size
        z_s = z_seq.to(self.device, self.dtype)
        t_s = t_seq.to(self.device, self.dtype)
        S = z_s.shape[0]
        num_full = S // C
        rem = S % C
        layer_outs: List[torch.Tensor] = []
        init_n = self.init_norm[layer_idx] if self.init_norm is not None else None
        etas = query_eta_scale if query_eta_scale is not None else self._query_eta_scales.get(req_id)

        for c_idx in range(num_full):
            s0, s1 = c_idx * C, (c_idx + 1) * C
            z_c = z_s[s0:s1]
            t_c = t_s[s0:s1]
            out_c = torch.matmul(z_c, self.w_pool[layer_idx, slot].T)
            if self.row_norm_sq is not None and init_n is not None:
                cur_n = torch.sqrt(self.row_norm_sq[layer_idx, slot].clamp_min(0.0)).clamp_min(1e-5)
                out_c = (out_c.float() / cur_n[None, :] * init_n[None, :]).to(out_c.dtype)
            layer_outs.append(out_c)
            eta_ov = float(etas[c_idx]) if (etas is not None and c_idx < len(etas)) else None
            delta_raw_f32, eta_eff = _compute_chunk_delta_and_eta(
                z_c, t_c, self.conv_w[layer_idx], self.proj_w[layer_idx], self.config, eta_override=eta_ov
            )
            self.w_pool[layer_idx, slot].add_((eta_eff * delta_raw_f32).to(self.dtype))
            self._update_row_norm_sq_slot(layer_idx, slot)

        if rem > 0:
            z_tail = z_s[num_full * C :]
            t_tail = t_s[num_full * C :]
            out_t = torch.matmul(z_tail, self.w_pool[layer_idx, slot].T)
            if self.row_norm_sq is not None and init_n is not None:
                cur_n = torch.sqrt(self.row_norm_sq[layer_idx, slot].clamp_min(0.0)).clamp_min(1e-5)
                out_t = (out_t.float() / cur_n[None, :] * init_n[None, :]).to(out_t.dtype)
            layer_outs.append(out_t)
            self.z_tail[layer_idx, slot, :rem].copy_(z_tail)
            if self.num_y_banks > 1 or layer_idx == 0:
                self.t_tail[self._y_bank(layer_idx), slot, :rem].copy_(t_tail)

        if update_chunk_pos:
            self.chunk_pos[slot] = rem
        return torch.cat(layer_outs, dim=0) if layer_outs else z_s.new_empty((0, self.config.d_model))

    def prefill_chunks(
        self,
        req_id: int,
        z_by_layer: Sequence[torch.Tensor],
        t_by_layer: Sequence[torch.Tensor],
        *,
        query_eta_scale: Optional[Sequence[float]] = None,
    ) -> List[torch.Tensor]:
        return [
            self.prefill_single_layer(
                l,
                req_id,
                z_by_layer[l],
                t_by_layer[l],
                update_chunk_pos=(l == self.num_ttt_layers - 1),
                query_eta_scale=query_eta_scale,
            )
            for l in range(self.num_ttt_layers)
        ]

    def decode_layer_step(
        self,
        layer_idx: int,
        z_batch: torch.Tensor,
        t_batch: torch.Tensor,
        slot_ids: torch.Tensor,
        *,
        contiguous_slots: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        """READ phase via batched torch.bmm + tail staging (zero-copy when contiguous)."""
        B = z_batch.shape[0]
        slots_l = slot_ids.to(torch.long)
        if contiguous_slots:
            w_active = self.w_pool[layer_idx, :B]
        else:
            w_active = self.w_pool[layer_idx].index_select(0, slots_l)
        out = torch.bmm(w_active, z_batch.unsqueeze(-1)).squeeze(-1)
        if self.row_norm_sq is not None and self.init_norm is not None:
            cur_norm = torch.sqrt(
                self.row_norm_sq[layer_idx].index_select(0, slots_l).clamp_min(0.0)
            ).clamp_min(1e-5)
            out = (out.float() / cur_norm * self.init_norm[layer_idx][None, :]).to(out.dtype)

        pos = self.chunk_pos.index_select(0, slots_l).to(torch.long)
        self.z_tail[layer_idx, slots_l, pos] = z_batch
        if self.num_y_banks > 1 or layer_idx == 0:
            self.t_tail[self._y_bank(layer_idx), slots_l, pos] = t_batch
        return out

    def finish_decode_step(
        self,
        slot_ids: torch.Tensor,
        *,
        in_cuda_graph: bool = False,
    ) -> int:
        """Execute RW-TTT WRITE phase for requests hitting chunk_pos == C - 1."""
        slots_l = slot_ids.to(torch.long)
        pos = self.chunk_pos.index_select(0, slots_l)
        is_boundary = pos == (self.chunk_size - 1)
        new_pos = torch.where(is_boundary, torch.zeros_like(pos), pos + 1)
        self.chunk_pos[slots_l] = new_pos

        if in_cuda_graph:
            return 0

        self._decode_steps += int(slot_ids.shape[0])
        ready_indices = torch.nonzero(is_boundary, as_tuple=False).flatten().tolist()
        if not ready_indices:
            return 0

        if len(ready_indices) < int(slot_ids.shape[0]):
            self._phase_split_events += 1

        ready_slots = [int(slot_ids[i].item()) for i in ready_indices]
        rs_t = torch.tensor(ready_slots, device=self.device, dtype=torch.long)
        if self.config.ttt_predict_mode == "next":
            for l in range(self.num_ttt_layers):
                for s in ready_slots:
                    d_raw, eta_eff = _compute_chunk_delta_and_eta(
                        self.z_tail[l, s],
                        self.t_tail[self._y_bank(l), s],
                        None,
                        self.proj_w[l],
                        self.config,
                    )
                    self.w_pool[l, s].add_((eta_eff * d_raw).to(self.dtype))
                    self._update_row_norm_sq_slot(l, s)
        else:
            for l in range(self.num_ttt_layers):
                z_c = self.z_tail[l].index_select(0, rs_t)
                t_c = self.t_tail[self._y_bank(l)].index_select(0, rs_t)
                t_conv = intra_chunk_conv1d(t_c, self.conv_w[l])
                pw = self.proj_w[l]
                v_c = (t_conv.float() @ pw.float()) if pw is not None else t_conv.float()
                delta_raw = torch.bmm(v_c.transpose(1, 2), z_c.float())
                if self.config.track == "T1":
                    delta_scaled = (float(self.config.ttt_lr) * delta_raw).to(self.dtype)
                else:
                    norms = torch.linalg.norm(delta_raw.flatten(1), dim=1)
                    denom = torch.clamp(norms, min=float(self.config.clip_norm))
                    scales = float(self.config.ttt_lr) * torch.clamp(
                        float(self.config.clip_norm) / denom, max=1.0
                    )
                    delta_scaled = (delta_raw * scales[:, None, None]).to(self.dtype)
                self.w_pool[l, rs_t] = self.w_pool[l, rs_t] + delta_scaled
                if self.row_norm_sq is not None:
                    w_f = self.w_pool[l, rs_t].float()
                    self.row_norm_sq[l, rs_t] = (w_f * w_f).sum(dim=-1)

        self._write_commits += len(ready_slots)
        return len(ready_slots)

    def decode_step(
        self,
        req_ids: Sequence[int],
        z_by_layer: Sequence[torch.Tensor],
        t_by_layer: Sequence[torch.Tensor],
    ) -> List[torch.Tensor]:
        slots = [self._requests[r] for r in req_ids]
        contiguous = slots == list(range(len(slots)))
        slot_ids = torch.tensor(slots, device=self.device, dtype=torch.int32)
        outs = [
            self.decode_layer_step(
                l,
                z_by_layer[l].to(self.device, self.dtype),
                t_by_layer[l].to(self.device, self.dtype),
                slot_ids,
                contiguous_slots=contiguous,
            )
            for l in range(self.num_ttt_layers)
        ]
        self.finish_decode_step(slot_ids, in_cuda_graph=False)
        return outs

    def fork_request(self, src_id: int, dst_id: int) -> int:
        """Clone dense BF16 fast weights and partial tail buffer (RW-TTT fork cost)."""
        src_slot = self._requests[src_id]
        dst_slot = self.register_request(dst_id)
        self.w_pool[:, dst_slot].copy_(self.w_pool[:, src_slot])
        if self.row_norm_sq is not None:
            self.row_norm_sq[:, dst_slot].copy_(self.row_norm_sq[:, src_slot])
        pos = int(self.chunk_pos[src_slot].item())
        self.chunk_pos[dst_slot] = pos
        if pos > 0:
            self.z_tail[:, dst_slot, :pos].copy_(self.z_tail[:, src_slot, :pos])
            self.t_tail[:, dst_slot, :pos].copy_(self.t_tail[:, src_slot, :pos])
        self._forks += 1
        return dst_slot

    def snapshot_request(self, req_id: int) -> None:
        """Save dense BF16 checkpoint for Settlement rollback (285 MiB/req for 6L 4B)."""
        slot = self._requests[req_id]
        self._snapshots[req_id] = [self.w_pool[l, slot].clone() for l in range(self.num_ttt_layers)]

    def rollback_request(self, req_id: int) -> None:
        """Restore saved dense BF16 fast-weight snapshot."""
        slot = self._requests[req_id]
        snap = self._snapshots.get(req_id)
        if snap is None:
            raise KeyError(f"No snapshot stored for req_id={req_id}")
        for l in range(self.num_ttt_layers):
            self.w_pool[l, slot].copy_(snap[l])
            self._update_row_norm_sq_slot(l, slot)
        self.chunk_pos[slot] = 0
        self._rollbacks += 1

    def free_request(self, req_id: int) -> None:
        slot = self._requests.pop(req_id, None)
        self._snapshots.pop(req_id, None)
        if slot is not None:
            self.chunk_pos[slot] = 0
            self._free_slots.append(slot)

    def reset_serving_state(self, *, keep_shared_anchors: bool = False) -> None:
        self._requests.clear()
        self._snapshots.clear()
        self._query_eta_scales.clear()
        self._free_slots = list(range(self.max_batch - 1, -1, -1))
        self.chunk_pos.zero_()
        self.z_tail.zero_()
        self.t_tail.zero_()
        if self.row_norm_sq is not None and self.init_norm_sq is not None:
            self.row_norm_sq.copy_(
                self.init_norm_sq[:, None, :].expand(self.num_ttt_layers, self.max_batch, self.config.d_model)
            )
        self._decode_steps = 0
        self._write_commits = 0
        self._phase_split_events = 0
        self._forks = 0
        self._rollbacks = 0

    def memory_bytes(self) -> int:
        base = sum(
            t.numel() * t.element_size()
            for t in (self.w_pool, self.z_tail, self.t_tail, self.chunk_pos)
        )
        snaps = sum(
            t.numel() * t.element_size() for lst in self._snapshots.values() for t in lst
        )
        return base + snaps

    def get_telemetry(self) -> Dict[str, Any]:
        return {
            "baseline": "rw_ttt_bf16",
            "actual_execution_path": "torch_bmm_bf16_primal",
            "decode_steps": self._decode_steps,
            "write_commits": self._write_commits,
            "phase_split_events": self._phase_split_events,
            "forks": self._forks,
            "rollbacks": self._rollbacks,
            "state_bytes": self.memory_bytes(),
        }


class PLLMFP32Baseline:
    """Faithful ICML 2026 pLLM FP32 Paged-Dense serving baseline.

    Stores a single frozen BF16 base W_0 plus per-request FP32 dense delta
    matrices `[num_ttt_layers, max_batch, d_model, d_ff]` (570 MiB/req for 6L Qwen3-4B)
    to eliminate BF16 mantissa swamping. Uses our fast Triton streaming FP32
    readout kernel on GPU so it is never handicapped by naive FP32->BF16 copies.
    """

    def __init__(
        self,
        config: DualPageConfig,
        w_down_0_layers: Sequence[torch.Tensor],
        conv_w_layers: Sequence[torch.Tensor],
        proj_w_layers: Optional[Sequence[Optional[torch.Tensor]]] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        self.config = config
        self.device = w_down_0_layers[0].device if device is None else device
        self.dtype = config.torch_dtype if dtype is None else dtype
        self.num_ttt_layers = config.num_ttt_layers
        self.max_batch = config.max_batch_size
        self.chunk_size = config.chunk_size

        self.w_down_0 = [w.detach().to(device=self.device, dtype=self.dtype) for w in w_down_0_layers]
        self.conv_w = (
            [
                (c.detach().to(device=self.device, dtype=self.dtype) if c is not None else None)
                for c in conv_w_layers
            ]
            if conv_w_layers
            else [None] * self.num_ttt_layers
        )
        self.init_norm: Optional[List[torch.Tensor]] = (
            [w.float().norm(dim=-1) for w in self.w_down_0]
            if config.ttt_norm_preserve
            else None
        )
        self.init_norm_sq: Optional[torch.Tensor] = (
            torch.stack([n * n for n in self.init_norm], dim=0).contiguous()
            if self.init_norm is not None
            else None
        )
        self.row_norm_sq: Optional[torch.Tensor] = (
            self.init_norm_sq[:, None, :]
            .expand(self.num_ttt_layers, self.max_batch, config.d_model)
            .contiguous()
            .clone()
            if self.init_norm_sq is not None
            else None
        )
        if proj_w_layers is None or not config.ttt_proj:
            self.proj_w: List[Optional[torch.Tensor]] = [None] * self.num_ttt_layers
        else:
            self.proj_w = [
                (p.detach().to(device=self.device, dtype=self.dtype) if p is not None else None)
                for p in proj_w_layers
            ]

        # Per-request FP32 dense delta pool (core pLLM design for T2 mantissa fidelity)
        self.delta_pool = torch.zeros(
            (self.num_ttt_layers, self.max_batch, config.d_model, config.d_ff),
            device=self.device,
            dtype=torch.float32,
        )
        self.num_y_banks = (
            1
            if (config.ttt_target == "input_embed" and config.ttt_predict_mode == "conv5")
            else self.num_ttt_layers
        )
        self.z_tail = torch.zeros(
            (self.num_ttt_layers, self.max_batch, self.chunk_size, config.d_ff),
            device=self.device,
            dtype=self.dtype,
        )
        self.t_tail = torch.zeros(
            (self.num_y_banks, self.max_batch, self.chunk_size, config.d_model),
            device=self.device,
            dtype=self.dtype,
        )
        self.chunk_pos = torch.zeros((self.max_batch,), device=self.device, dtype=torch.int32)
        self._delta_out_buf = torch.empty(
            (self.max_batch, config.d_model), device=self.device, dtype=torch.float32
        )

        self._free_slots: List[int] = list(range(self.max_batch - 1, -1, -1))
        self._requests: Dict[int, int] = {}
        self._snapshots: Dict[int, List[torch.Tensor]] = {}
        self._query_eta_scales: Dict[int, Optional[List[float]]] = {}

        self._decode_steps = 0
        self._write_commits = 0
        self._forks = 0
        self._rollbacks = 0
        self._used_triton = False

    def _y_bank(self, layer_idx: int) -> int:
        return 0 if self.num_y_banks == 1 else layer_idx

    def _update_row_norm_sq_slot(self, layer_idx: int, slot: int) -> None:
        if self.row_norm_sq is not None:
            w_cur = self.w_down_0[layer_idx].float() + self.delta_pool[layer_idx, slot]
            self.row_norm_sq[layer_idx, slot].copy_((w_cur * w_cur).sum(dim=-1))

    def set_query_eta_scale(self, req_id: int, eta_scales: Optional[Sequence[float]]) -> None:
        self._query_eta_scales[req_id] = None if eta_scales is None else [float(x) for x in eta_scales]

    def register_request(self, req_id: int, **kwargs: Any) -> int:
        if req_id in self._requests:
            raise ValueError(f"Request {req_id} already registered")
        if not self._free_slots:
            raise RuntimeError(f"PLLMFP32Baseline out of slots (max_batch={self.max_batch})")
        slot = self._free_slots.pop()
        self._requests[req_id] = slot
        self.delta_pool[:, slot].zero_()
        if self.row_norm_sq is not None and self.init_norm_sq is not None:
            self.row_norm_sq[:, slot].copy_(self.init_norm_sq)
        self.chunk_pos[slot] = 0
        return slot

    def get_slot_id(self, req_id: int) -> int:
        return self._requests[req_id]

    def set_chunk_pos(self, req_id: int, pos: int) -> None:
        slot = self._requests[req_id]
        self.chunk_pos[slot] = int(pos) % self.chunk_size

    def _readout_single_slot(self, layer_idx: int, slot: int, z: torch.Tensor) -> torch.Tensor:
        base_out = torch.matmul(z, self.w_down_0[layer_idx].T).float()
        delta_out = torch.matmul(z.float(), self.delta_pool[layer_idx, slot].T)
        out = base_out + delta_out
        if self.row_norm_sq is not None and self.init_norm is not None:
            cur_norm = torch.sqrt(
                self.row_norm_sq[layer_idx, slot].clamp_min(0.0)
            ).clamp_min(1e-5)
            out = out / cur_norm * self.init_norm[layer_idx]
        return out.to(self.dtype)

    def prefill_single_layer(
        self,
        layer_idx: int,
        req_id: int,
        z_seq: torch.Tensor,
        t_seq: torch.Tensor,
        *,
        update_chunk_pos: bool = True,
        query_eta_scale: Optional[Sequence[float]] = None,
    ) -> torch.Tensor:
        """Single-pass exact prefill for one TTT layer (eliminates double prefill compute)."""
        slot = self._requests[req_id]
        C = self.chunk_size
        z_s = z_seq.to(self.device, self.dtype)
        t_s = t_seq.to(self.device, self.dtype)
        S = z_s.shape[0]
        num_full = S // C
        rem = S % C
        layer_outs: List[torch.Tensor] = []
        etas = query_eta_scale if query_eta_scale is not None else self._query_eta_scales.get(req_id)

        for c_idx in range(num_full):
            s0, s1 = c_idx * C, (c_idx + 1) * C
            z_c = z_s[s0:s1]
            t_c = t_s[s0:s1]
            layer_outs.append(self._readout_single_slot(layer_idx, slot, z_c))
            eta_ov = float(etas[c_idx]) if (etas is not None and c_idx < len(etas)) else None
            delta_raw_f32, eta_eff = _compute_chunk_delta_and_eta(
                z_c, t_c, self.conv_w[layer_idx], self.proj_w[layer_idx], self.config, eta_override=eta_ov
            )
            self.delta_pool[layer_idx, slot].add_(eta_eff * delta_raw_f32)
            self._update_row_norm_sq_slot(layer_idx, slot)

        if rem > 0:
            z_tail = z_s[num_full * C :]
            t_tail = t_s[num_full * C :]
            layer_outs.append(self._readout_single_slot(layer_idx, slot, z_tail))
            self.z_tail[layer_idx, slot, :rem].copy_(z_tail)
            if self.num_y_banks > 1 or layer_idx == 0:
                self.t_tail[self._y_bank(layer_idx), slot, :rem].copy_(t_tail)

        if update_chunk_pos:
            self.chunk_pos[slot] = rem
        return torch.cat(layer_outs, dim=0) if layer_outs else z_s.new_empty((0, self.config.d_model))

    def prefill_chunks(
        self,
        req_id: int,
        z_by_layer: Sequence[torch.Tensor],
        t_by_layer: Sequence[torch.Tensor],
        *,
        query_eta_scale: Optional[Sequence[float]] = None,
    ) -> List[torch.Tensor]:
        return [
            self.prefill_single_layer(
                l,
                req_id,
                z_by_layer[l],
                t_by_layer[l],
                update_chunk_pos=(l == self.num_ttt_layers - 1),
                query_eta_scale=query_eta_scale,
            )
            for l in range(self.num_ttt_layers)
        ]

    def decode_layer_step(
        self,
        layer_idx: int,
        z_batch: torch.Tensor,
        t_batch: torch.Tensor,
        slot_ids: torch.Tensor,
        *,
        force_pytorch: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        """CUDA-Graph-safe shared W_0 GEMM + fast Triton FP32 delta readout + tail staging."""
        base_out = torch.matmul(z_batch, self.w_down_0[layer_idx].T).float()
        if TRITON_AVAILABLE and not force_pytorch and z_batch.is_cuda:
            self._used_triton = True
        delta_out = paged_primal_fp32_readout(
            z=z_batch,
            delta_pool=self.delta_pool[layer_idx],
            slot_ids=slot_ids,
            out_buf=self._delta_out_buf,
            out_dtype=torch.float32,
            force_pytorch=force_pytorch,
        )
        out_f32 = base_out + delta_out
        slots_l = slot_ids.to(torch.long)
        if self.row_norm_sq is not None and self.init_norm is not None:
            cur_norm = torch.sqrt(
                self.row_norm_sq[layer_idx].index_select(0, slots_l).clamp_min(0.0)
            ).clamp_min(1e-5)
            out_f32 = out_f32 / cur_norm * self.init_norm[layer_idx][None, :]
        out = out_f32.to(z_batch.dtype)

        pos = self.chunk_pos.index_select(0, slots_l).to(torch.long)
        self.z_tail[layer_idx, slots_l, pos] = z_batch
        if self.num_y_banks > 1 or layer_idx == 0:
            self.t_tail[self._y_bank(layer_idx), slots_l, pos] = t_batch
        return out

    def finish_decode_step(
        self,
        slot_ids: torch.Tensor,
        *,
        in_cuda_graph: bool = False,
        boundary_commit_in_graph: bool = False,
    ) -> int:
        """Advance chunk_pos on device and execute FP32 dense delta update at chunk boundary."""
        slots_l = slot_ids.to(torch.long)
        pos = self.chunk_pos.index_select(0, slots_l)
        is_boundary = pos == (self.chunk_size - 1)
        new_pos = torch.where(is_boundary, torch.zeros_like(pos), pos + 1)
        self.chunk_pos[slots_l] = new_pos

        if in_cuda_graph:
            if not boundary_commit_in_graph:
                return 0
            mask_f32 = is_boundary.to(torch.float32)
            for l in range(self.num_ttt_layers):
                if self.config.ttt_predict_mode == "next":
                    if self.chunk_size <= 1:
                        continue
                    z_c = self.z_tail[l].index_select(0, slots_l)
                    t_c = self.t_tail[self._y_bank(l)].index_select(0, slots_l)
                    h_src = z_c[:, :-1, :].float()
                    tgt_t = t_c[:, 1:, :].float()
                    pw = self.proj_w[l]
                    v_c = (tgt_t @ pw.float()) if pw is not None else tgt_t
                    delta_raw = torch.bmm(v_c.transpose(1, 2), h_src)
                    if self.config.ttt_inner_opt == "specnorm":
                        v = F.normalize(
                            delta_raw.mean(dim=-2, keepdim=True).transpose(-2, -1),
                            dim=-2,
                            eps=1e-8,
                        )
                        u = delta_raw.new_zeros((delta_raw.shape[0], delta_raw.shape[1], 1))
                        for _ in range(5):
                            u = F.normalize(torch.bmm(delta_raw, v), dim=-2, eps=1e-8)
                            v = F.normalize(torch.bmm(delta_raw.transpose(-2, -1), u), dim=-2, eps=1e-8)
                        sigma = (
                            torch.bmm(u.transpose(-2, -1), torch.bmm(delta_raw, v))
                            .squeeze(-1)
                            .squeeze(-1)
                            .clamp_min(1e-6)
                        )
                        scale = mask_f32 * (float(self.config.ttt_lr) / sigma)
                    else:
                        scale = mask_f32 * float(self.config.ttt_lr)
                    delta_raw.mul_(scale[:, None, None])
                    self.delta_pool[l].index_add_(0, slots_l, delta_raw)
                else:
                    z_c = self.z_tail[l].index_select(0, slots_l)
                    t_c = self.t_tail[self._y_bank(l)].index_select(0, slots_l)
                    t_conv = intra_chunk_conv1d(t_c, self.conv_w[l])
                    pw = self.proj_w[l]
                    v_c = (t_conv.float() @ pw.float()) if pw is not None else t_conv.float()
                    delta_raw = torch.bmm(v_c.transpose(1, 2), z_c.float())
                    if self.config.track == "T1":
                        scale = mask_f32 * float(self.config.ttt_lr)
                    else:
                        norms = torch.linalg.norm(delta_raw.flatten(1), dim=1)
                        denom = torch.clamp(norms, min=float(self.config.clip_norm))
                        scale = (
                            mask_f32
                            * float(self.config.ttt_lr)
                            * torch.clamp(float(self.config.clip_norm) / denom, max=1.0)
                        )
                    delta_raw.mul_(scale[:, None, None])
                    self.delta_pool[l].index_add_(0, slots_l, delta_raw)
                if self.row_norm_sq is not None:
                    w_cur = self.w_down_0[l].float()[None, :, :] + self.delta_pool[l].index_select(0, slots_l)
                    new_nsq = (w_cur * w_cur).sum(dim=-1)
                    old_nsq = self.row_norm_sq[l].index_select(0, slots_l)
                    self.row_norm_sq[l, slots_l] = torch.where(is_boundary[:, None], new_nsq, old_nsq)
            return 0

        self._decode_steps += int(slot_ids.shape[0])
        ready_indices = torch.nonzero(is_boundary, as_tuple=False).flatten().tolist()
        if not ready_indices:
            return 0

        ready_slots = [int(slot_ids[i].item()) for i in ready_indices]
        rs_t = torch.tensor(ready_slots, device=self.device, dtype=torch.long)
        if self.config.ttt_predict_mode == "next":
            for l in range(self.num_ttt_layers):
                for s in ready_slots:
                    d_raw, eta_eff = _compute_chunk_delta_and_eta(
                        self.z_tail[l, s],
                        self.t_tail[self._y_bank(l), s],
                        None,
                        self.proj_w[l],
                        self.config,
                    )
                    self.delta_pool[l, s].add_(eta_eff * d_raw)
                    self._update_row_norm_sq_slot(l, s)
        else:
            for l in range(self.num_ttt_layers):
                z_c = self.z_tail[l].index_select(0, rs_t)
                t_c = self.t_tail[self._y_bank(l)].index_select(0, rs_t)
                t_conv = intra_chunk_conv1d(t_c, self.conv_w[l])
                pw = self.proj_w[l]
                v_c = (t_conv.float() @ pw.float()) if pw is not None else t_conv.float()
                delta_raw = torch.bmm(v_c.transpose(1, 2), z_c.float())
                if self.config.track == "T1":
                    delta_scaled = float(self.config.ttt_lr) * delta_raw
                else:
                    norms = torch.linalg.norm(delta_raw.flatten(1), dim=1)
                    denom = torch.clamp(norms, min=float(self.config.clip_norm))
                    scales = float(self.config.ttt_lr) * torch.clamp(
                        float(self.config.clip_norm) / denom, max=1.0
                    )
                    delta_scaled = delta_raw * scales[:, None, None]
                self.delta_pool[l, rs_t] = self.delta_pool[l, rs_t] + delta_scaled
                if self.row_norm_sq is not None:
                    w_cur = self.w_down_0[l].float()[None, :, :] + self.delta_pool[l, rs_t]
                    self.row_norm_sq[l, rs_t] = (w_cur * w_cur).sum(dim=-1)

        self._write_commits += len(ready_slots)
        return len(ready_slots)

    def decode_step(
        self,
        req_ids: Sequence[int],
        z_by_layer: Sequence[torch.Tensor],
        t_by_layer: Sequence[torch.Tensor],
        *,
        force_pytorch: bool = False,
    ) -> List[torch.Tensor]:
        slot_ids = torch.tensor(
            [self._requests[r] for r in req_ids], device=self.device, dtype=torch.int32
        )
        outs = [
            self.decode_layer_step(
                l,
                z_by_layer[l].to(self.device, self.dtype),
                t_by_layer[l].to(self.device, self.dtype),
                slot_ids,
                force_pytorch=force_pytorch,
            )
            for l in range(self.num_ttt_layers)
        ]
        self.finish_decode_step(slot_ids, in_cuda_graph=False)
        return outs

    def fork_request(self, src_id: int, dst_id: int) -> int:
        """Clone FP32 dense delta pool + tail buffers (570 MiB/req for 6L Qwen3-4B)."""
        src_slot = self._requests[src_id]
        dst_slot = self.register_request(dst_id)
        self.delta_pool[:, dst_slot].copy_(self.delta_pool[:, src_slot])
        if self.row_norm_sq is not None:
            self.row_norm_sq[:, dst_slot].copy_(self.row_norm_sq[:, src_slot])
        pos = int(self.chunk_pos[src_slot].item())
        self.chunk_pos[dst_slot] = pos
        if pos > 0:
            self.z_tail[:, dst_slot, :pos].copy_(self.z_tail[:, src_slot, :pos])
            self.t_tail[:, dst_slot, :pos].copy_(self.t_tail[:, src_slot, :pos])
        self._forks += 1
        return dst_slot

    def snapshot_request(self, req_id: int) -> None:
        """Save FP32 dense delta checkpoint for Settlement rollback (570 MiB/req)."""
        slot = self._requests[req_id]
        self._snapshots[req_id] = [self.delta_pool[l, slot].clone() for l in range(self.num_ttt_layers)]

    def rollback_request(self, req_id: int) -> None:
        slot = self._requests[req_id]
        snap = self._snapshots.get(req_id)
        if snap is None:
            raise KeyError(f"No snapshot stored for req_id={req_id}")
        for l in range(self.num_ttt_layers):
            self.delta_pool[l, slot].copy_(snap[l])
            self._update_row_norm_sq_slot(l, slot)
        self.chunk_pos[slot] = 0
        self._rollbacks += 1

    def free_request(self, req_id: int) -> None:
        slot = self._requests.pop(req_id, None)
        self._snapshots.pop(req_id, None)
        self._query_eta_scales.pop(req_id, None)
        if slot is not None:
            self.delta_pool[:, slot].zero_()
            self.chunk_pos[slot] = 0
            self._free_slots.append(slot)

    def reset_serving_state(self, *, keep_shared_anchors: bool = False) -> None:
        self._requests.clear()
        self._snapshots.clear()
        self._query_eta_scales.clear()
        self._free_slots = list(range(self.max_batch - 1, -1, -1))
        self.delta_pool.zero_()
        self.chunk_pos.zero_()
        self.z_tail.zero_()
        self.t_tail.zero_()
        if self.row_norm_sq is not None and self.init_norm_sq is not None:
            self.row_norm_sq.copy_(
                self.init_norm_sq[:, None, :].expand(self.num_ttt_layers, self.max_batch, self.config.d_model)
            )
        self._decode_steps = 0
        self._write_commits = 0
        self._forks = 0
        self._rollbacks = 0

    def memory_bytes(self) -> int:
        base = sum(
            t.numel() * t.element_size()
            for t in (
                self.delta_pool,
                self.z_tail,
                self.t_tail,
                self.chunk_pos,
                self._delta_out_buf,
            )
        )
        snaps = sum(
            t.numel() * t.element_size() for lst in self._snapshots.values() for t in lst
        )
        return base + snaps

    def get_telemetry(self) -> Dict[str, Any]:
        return {
            "baseline": "pllm_fp32",
            "actual_execution_path": (
                "triton_paged_primal_fp32" if self._used_triton else "pytorch_paged_primal_fp32"
            ),
            "decode_steps": self._decode_steps,
            "write_commits": self._write_commits,
            "forks": self._forks,
            "rollbacks": self._rollbacks,
            "state_bytes": self.memory_bytes(),
        }


@dataclass
class _CoWWeightSlot:
    """Refcounted lazy dense weight/delta buffer for Copy-on-Write baselines."""

    tensors: List[torch.Tensor]  # [d_model, d_ff] per TTT layer
    refcount: int = 1
    is_shared_anchor: bool = False
    prefix_key: Tuple[Any, ...] = ()
    row_norm_scale: Optional[List[torch.Tensor]] = None  # [d_model] FP32 = init_norm / cur_norm
    last_used_ts: float = field(default_factory=time.monotonic)


@dataclass
class _CoWSnapshot:
    """Lightweight O(1) refcounted CoW snapshot (0 B fast-weight clone at snapshot time)."""

    cid: int
    chunk_pos: int
    z_tail_slice: Optional[torch.Tensor] = None
    t_tail_slice: Optional[torch.Tensor] = None


class CoWRWTTTBaseline:
    """Fair prefix-sharing Copy-on-Write RW-TTT (BF16) baseline.

    Upgrades (Round 6 Option B v2.1):
    - True refcounted O(1) snapshots (`snapshot_request` increments refcount only; 0 B
      fast-weight cloning at snapshot time; CoW clones ONLY on divergent chunk commit
      while `refcount > 1`).
    - O(1) complete rollback (`rollback_request` switches refcount back to `snap_cid`,
      restores `chunk_pos`, `z_tail/t_tail` slices, and `cow_ptrs[:, slot]`).
    - Static `<4 KB` device pointer table `cow_ptrs: int64[num_ttt_layers, max_slots]`
      with CUDA Event-gated deferred reclamation (`poll_deferred_frees()`) and
      batched `paged_primal_bf16_ptr_readout` (zero `.tolist()` host syncs), preserving
      single-weight cuBLAS `matmul` fast path when `unique_cids == 1`.
    - Tensor Core `paged_primal_block_gemm_ptr` readout for `S=256` chunked prefill CG.
    - Dedicated `pad_slot = max_batch_size` (`max_slots = max_batch_size + 1`),
      safely ignored in `finish_decode_step` with `cow_ptrs[:, pad_slot] = 0`.
    """

    def __init__(
        self,
        config: DualPageConfig,
        w_down_0_layers: Sequence[torch.Tensor],
        conv_w_layers: Sequence[Optional[torch.Tensor]],
        proj_w_layers: Optional[Sequence[Optional[torch.Tensor]]] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        max_cached_prefixes: Optional[int] = None,
    ) -> None:
        self.config = config
        self.max_cached_prefixes: Optional[int] = (
            None if max_cached_prefixes is None else max(1, int(max_cached_prefixes))
        )
        self.device = w_down_0_layers[0].device if device is None else device
        self.dtype = config.torch_dtype if dtype is None else dtype
        self.num_ttt_layers = config.num_ttt_layers
        self.max_batch = config.max_batch_size
        self.pad_slot = self.max_batch
        self.max_slots = self.max_batch + 1
        self.chunk_size = config.chunk_size

        self.w_down_0 = [
            w.detach().to(device=self.device, dtype=self.dtype).contiguous()
            for w in w_down_0_layers
        ]
        self.conv_w = (
            [
                (c.detach().to(device=self.device, dtype=self.dtype) if c is not None else None)
                for c in conv_w_layers
            ]
            if conv_w_layers
            else [None] * self.num_ttt_layers
        )
        self.init_norm: Optional[List[torch.Tensor]] = (
            [w.float().norm(dim=-1) for w in self.w_down_0]
            if config.ttt_norm_preserve
            else None
        )
        if proj_w_layers is None or not config.ttt_proj:
            self.proj_w: List[Optional[torch.Tensor]] = [None] * self.num_ttt_layers
        else:
            self.proj_w = [
                (p.detach().to(device=self.device, dtype=self.dtype) if p is not None else None)
                for p in proj_w_layers
            ]

        self.num_y_banks = (
            1
            if (config.ttt_target == "input_embed" and config.ttt_predict_mode == "conv5")
            else self.num_ttt_layers
        )
        self.z_tail = torch.zeros(
            (self.num_ttt_layers, self.max_slots, self.chunk_size, config.d_ff),
            device=self.device,
            dtype=self.dtype,
        )
        self.t_tail = torch.zeros(
            (self.num_y_banks, self.max_slots, self.chunk_size, config.d_model),
            device=self.device,
            dtype=self.dtype,
        )
        self.chunk_pos = torch.zeros((self.max_slots,), device=self.device, dtype=torch.int32)
        self.shadow_chunk_pos: List[int] = [0] * self.max_slots

        # Static <4 KB device pointer table + CPU fallback tensor refs
        self.cow_ptrs = torch.zeros(
            (self.num_ttt_layers, self.max_slots), device=self.device, dtype=torch.int64
        )
        self._cow_tensor_refs: List[List[Optional[torch.Tensor]]] = [
            [None] * self.max_slots for _ in range(self.num_ttt_layers)
        ]
        self._ptr_out_buf = torch.empty(
            (self.max_slots, config.d_model), device=self.device, dtype=torch.float32
        )
        self.row_norm_scales: Optional[torch.Tensor] = (
            torch.ones(
                (self.num_ttt_layers, self.max_slots, config.d_model),
                device=self.device,
                dtype=torch.float32,
            )
            if self.init_norm is not None
            else None
        )
        self._deferred_frees: List[Tuple[Optional[Any], List[torch.Tensor]]] = []

        # Shared anchor 0 = frozen W_0 (zero-copy view, pinned)
        anchor0_scales = (
            [torch.ones((config.d_model,), device=self.device, dtype=torch.float32) for _ in range(self.num_ttt_layers)]
            if self.init_norm is not None
            else None
        )
        self._cow_slots: Dict[int, _CoWWeightSlot] = {
            0: _CoWWeightSlot(
                tensors=list(self.w_down_0),
                refcount=1,
                is_shared_anchor=True,
                prefix_key=(),
                row_norm_scale=anchor0_scales,
            )
        }
        self._prefix_index: Dict[Tuple[Any, ...], int] = {(): 0}
        self._next_cow_id: int = 1

        self._free_slots: List[int] = list(range(self.max_batch - 1, -1, -1))
        self._requests: Dict[int, int] = {}
        self._slot_to_req: Dict[int, int] = {}
        self._req_cow_id: Dict[int, int] = {}
        self._snapshots: Dict[int, _CoWSnapshot] = {}
        self._query_eta_scales: Dict[int, Optional[List[float]]] = {}

        self._decode_steps = 0
        self._write_commits = 0
        self._cow_write_commits = 0
        self._cow_copies = 0
        self._shared_anchor_reads = 0
        self._ptr_table_reads = 0
        self._forks = 0
        self._rollbacks = 0
        self._cow_snapshot_bytes_peak = 0
        self._used_triton_ptr = False
        self._lru_evictions = 0

    def _y_bank(self, layer_idx: int) -> int:
        return 0 if self.num_y_banks == 1 else layer_idx

    def _sync_slot_ptrs(self, slot: int, cid: Optional[int]) -> None:
        """Update `cow_ptrs[:, slot]`, `_cow_tensor_refs`, and `row_norm_scales` (outside CG)."""
        if cid is None or slot == self.pad_slot:
            self.cow_ptrs[:, slot] = 0
            for l in range(self.num_ttt_layers):
                self._cow_tensor_refs[l][slot] = None
            if self.row_norm_scales is not None:
                self.row_norm_scales[:, slot].fill_(1.0)
            return
        entry = self._cow_slots[cid]
        ptrs: List[int] = []
        for l in range(self.num_ttt_layers):
            t = entry.tensors[l]
            if not t.is_contiguous():
                t = t.contiguous()
                entry.tensors[l] = t
            ptrs.append(int(t.data_ptr()))
            self._cow_tensor_refs[l][slot] = t
        self.cow_ptrs[:, slot] = torch.tensor(ptrs, device=self.device, dtype=torch.int64)
        if self.row_norm_scales is not None:
            if entry.row_norm_scale is not None:
                for l in range(self.num_ttt_layers):
                    self.row_norm_scales[l, slot].copy_(entry.row_norm_scale[l])
            else:
                self.row_norm_scales[:, slot].fill_(1.0)

    def clear_pad_slot(self) -> None:
        """Reset `pad_slot` counters and pointers to NULL (safe for bucketed CG padding)."""
        self.chunk_pos[self.pad_slot] = 0
        self.shadow_chunk_pos[self.pad_slot] = 0
        self._sync_slot_ptrs(self.pad_slot, None)

    def sync_all_slot_ptrs(self) -> None:
        """Re-sync `cow_ptrs` for all active request slots plus `pad_slot`."""
        for rid, slot in self._requests.items():
            self._sync_slot_ptrs(slot, self._req_cow_id.get(rid))
        self._sync_slot_ptrs(self.pad_slot, None)

    def rebind_request_anchor(self, req_id: int, new_cid: int) -> None:
        """Atomically rebind `req_id` to `new_cid` (updates refcounts and `cow_ptrs`)."""
        cur_cid = self._req_cow_id[req_id]
        if cur_cid == new_cid:
            self._sync_slot_ptrs(self._requests[req_id], new_cid)
            return
        self._acquire_cow(new_cid)
        self._req_cow_id[req_id] = new_cid
        self._sync_slot_ptrs(self._requests[req_id], new_cid)
        self._release_cow(cur_cid)
        self._update_snapshot_bytes_peak()

    def poll_deferred_frees(self, *, force_sync: bool = False) -> int:
        """Reclaim evicted CoW tensors whose CUDA stream events have completed."""
        if not self._deferred_frees:
            return 0
        remaining: List[Tuple[Optional[Any], List[torch.Tensor]]] = []
        freed = 0
        for ev, tensors in self._deferred_frees:
            if ev is None:
                freed += 1
            elif force_sync:
                ev.synchronize()
                freed += 1
            elif ev.query():
                freed += 1
            else:
                remaining.append((ev, tensors))
        self._deferred_frees = remaining
        return freed

    def _enqueue_deferred_free(self, tensors: List[torch.Tensor]) -> None:
        if not tensors:
            return
        if (
            self.device.type == "cuda"
            and torch.cuda.is_available()
            and not torch.cuda.is_current_stream_capturing()
        ):
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(self.device))
            self._deferred_frees.append((ev, tensors))
            self.poll_deferred_frees()

    def _refresh_cow_norm_scale(
        self,
        entry: _CoWWeightSlot,
        layer_idx: int,
        w_cur_f32: torch.Tensor,
        init_norm: Optional[List[torch.Tensor]] = None,
    ) -> None:
        in_list = self.init_norm if init_norm is None else init_norm
        if in_list is None:
            return
        if entry.row_norm_scale is None:
            entry.row_norm_scale = [
                torch.ones((self.config.d_model,), device=self.device, dtype=torch.float32)
                for _ in range(self.num_ttt_layers)
            ]
        cur_norm = w_cur_f32.norm(dim=-1).clamp_min(1e-5)
        entry.row_norm_scale[layer_idx].copy_(in_list[layer_idx] / cur_norm)

    def cow_snapshot_bytes_current(self) -> int:
        """Fast-weight bytes currently retained exclusively by refcounted snapshots."""
        if not self._snapshots:
            return 0
        active_cids = set(self._req_cow_id.values())
        snap_cids = {snap.cid for snap in self._snapshots.values()}
        total = 0
        for cid in snap_cids:
            if cid == 0 or cid in active_cids:
                continue
            entry = self._cow_slots.get(cid)
            if entry is None or entry.is_shared_anchor:
                continue
            total += sum(t.numel() * t.element_size() for t in entry.tensors)
        return total

    def _update_snapshot_bytes_peak(self) -> int:
        cur = self.cow_snapshot_bytes_current()
        if cur > self._cow_snapshot_bytes_peak:
            self._cow_snapshot_bytes_peak = cur
        return cur

    def get_single_shared_cid(self, slot_ids_list: Sequence[int]) -> Optional[int]:
        """Return the unique `cid` if all active (non-pad) slots share one weight, else None."""
        unique_cid: Optional[int] = None
        for s in slot_ids_list:
            si = int(s)
            if si == self.pad_slot:
                continue
            rid = self._slot_to_req.get(si)
            if rid is None:
                continue
            cid = self._req_cow_id[rid]
            if unique_cid is None:
                unique_cid = cid
            elif unique_cid != cid:
                return None
        return unique_cid

    def build_static_cow_groups(
        self, slot_ids_list: Sequence[int]
    ) -> List[Tuple[int, Optional[torch.Tensor]]]:
        """Precompute static (cid, idx_t) groups for zero-host-sync CUDA Graph replay."""
        groups: Dict[int, List[int]] = {}
        for b, s in enumerate(slot_ids_list):
            si = int(s)
            if si == self.pad_slot:
                continue
            rid = self._slot_to_req.get(si)
            if rid is None:
                continue
            cid = self._req_cow_id[rid]
            groups.setdefault(cid, []).append(b)
        if not groups:
            return [(0, None)]
        if len(groups) == 1:
            return [(next(iter(groups)), None)]
        return [
            (cid, torch.tensor(b_idx, device=self.device, dtype=torch.long))
            for cid, b_idx in groups.items()
        ]

    def _acquire_cow(self, cid: int) -> None:
        if cid != 0:
            entry = self._cow_slots[cid]
            entry.refcount += 1
            entry.last_used_ts = time.monotonic()

    def _release_cow(self, cid: int) -> None:
        if cid == 0:
            return
        entry = self._cow_slots.get(cid)
        if entry is None:
            return
        entry.refcount -= 1
        entry.last_used_ts = time.monotonic()
        if entry.refcount <= 0 and not entry.is_shared_anchor:
            popped = self._cow_slots.pop(cid, None)
            if popped is not None and popped.tensors:
                # Defensive guard: if legacy external code mutated _req_cow_id before _release_cow,
                # refresh cow_ptrs for any active slot still referencing the evicted tensor.
                evicted_t0 = popped.tensors[0]
                for rid, s in self._requests.items():
                    if self._cow_tensor_refs[0][s] is evicted_t0:
                        self._sync_slot_ptrs(s, self._req_cow_id.get(rid))
                self._enqueue_deferred_free(popped.tensors)

    def set_max_cached_prefixes(self, limit: Optional[int]) -> None:
        self.max_cached_prefixes = None if limit is None else max(1, int(limit))

    def is_prefix_unreferenced(self, prefix_key: Tuple[Any, ...]) -> bool:
        """Return True iff shared prefix anchor has zero active request/snapshot references."""
        key = tuple(prefix_key)
        cid = self._prefix_index.get(key)
        if cid is None or cid == 0:
            return True
        entry = self._cow_slots.get(cid)
        if entry is None or not entry.is_shared_anchor:
            return True
        if entry.refcount > 1:
            return False
        if cid in self._req_cow_id.values():
            return False
        if any(s.cid == cid for s in self._snapshots.values()):
            return False
        return True

    def evict_shared_anchor(self, prefix_key: Tuple[Any, ...]) -> Optional[int]:
        """Evict a specific unreferenced shared prefix anchor (never evicts actively referenced)."""
        self.poll_deferred_frees()
        key = tuple(prefix_key)
        cid = self._prefix_index.get(key)
        if cid is None or cid == 0:
            return None
        entry = self._cow_slots.get(cid)
        if entry is None:
            self._prefix_index.pop(key, None)
            return None
        if not entry.is_shared_anchor or not self.is_prefix_unreferenced(key):
            return None
        self._prefix_index.pop(key, None)
        popped = self._cow_slots.pop(cid, None)
        if popped is not None and popped.tensors:
            self._enqueue_deferred_free(popped.tensors)
        self._lru_evictions += 1
        return cid

    def evict_one_lru_shared_anchor(self) -> Optional[Tuple[int, Tuple[Any, ...]]]:
        """Evict the least-recently-used unreferenced shared prefix anchor."""
        self.poll_deferred_frees()
        candidates = [
            (cid, e)
            for cid, e in self._cow_slots.items()
            if cid != 0 and e.is_shared_anchor and e.prefix_key and self.is_prefix_unreferenced(e.prefix_key)
        ]
        if not candidates:
            return None
        victim_cid, victim_entry = min(candidates, key=lambda kv: kv[1].last_used_ts)
        evicted = self.evict_shared_anchor(victim_entry.prefix_key)
        if evicted is None:
            return None
        return (victim_cid, victim_entry.prefix_key)

    def _materialize_private_copy(self, req_id: int) -> int:
        cur_cid = self._req_cow_id[req_id]
        cur_entry = self._cow_slots[cur_cid]
        if not cur_entry.is_shared_anchor and cur_entry.refcount == 1:
            return cur_cid
        # Copy-on-Write dense BF16 allocation triggered on write while shared/refcount > 1
        new_tensors = [t.clone().contiguous() for t in cur_entry.tensors]
        if self.init_norm is not None:
            if cur_entry.row_norm_scale is not None:
                new_scales = [s.clone() for s in cur_entry.row_norm_scale]
            else:
                new_scales = [
                    torch.ones((self.config.d_model,), device=self.device, dtype=torch.float32)
                    for _ in range(self.num_ttt_layers)
                ]
        else:
            new_scales = None
        new_cid = self._next_cow_id
        self._next_cow_id += 1
        self._cow_slots[new_cid] = _CoWWeightSlot(
            tensors=new_tensors, refcount=1, is_shared_anchor=False, row_norm_scale=new_scales
        )
        self._req_cow_id[req_id] = new_cid
        slot = self._requests.get(req_id)
        if slot is not None:
            self._sync_slot_ptrs(slot, new_cid)
        self._release_cow(cur_cid)
        self._cow_copies += 1
        self._update_snapshot_bytes_peak()
        return new_cid

    def register_shared_anchor(
        self,
        prefix_key: Tuple[Any, ...],
        layer_tensors: Sequence[torch.Tensor],
    ) -> int:
        key = tuple(prefix_key)
        if key in self._prefix_index:
            existing = self._prefix_index[key]
            if existing in self._cow_slots:
                self._cow_slots[existing].last_used_ts = time.monotonic()
            return existing
        if self.max_cached_prefixes is not None:
            while (
                sum(1 for c_i, e_i in self._cow_slots.items() if c_i != 0 and e_i.is_shared_anchor)
                >= self.max_cached_prefixes
            ):
                if self.evict_one_lru_shared_anchor() is None:
                    break
        cid = self._next_cow_id
        self._next_cow_id += 1
        entry = _CoWWeightSlot(
            tensors=[t.detach().to(device=self.device, dtype=self.dtype).contiguous() for t in layer_tensors],
            refcount=1,
            is_shared_anchor=True,
            prefix_key=key,
        )
        if self.init_norm is not None:
            for l in range(self.num_ttt_layers):
                self._refresh_cow_norm_scale(entry, l, entry.tensors[l].float(), self.init_norm)
        self._cow_slots[cid] = entry
        self._prefix_index[key] = cid
        return cid

    def publish_prefix_anchor(self, req_id: int, prefix_key: Tuple[Any, ...]) -> int:
        """Publish `req_id`'s current CoW weight state as a named shared prefix anchor (zero-copy when private)."""
        key = tuple(prefix_key)
        if key in self._prefix_index:
            existing = self._prefix_index[key]
            if existing in self._cow_slots:
                self._cow_slots[existing].last_used_ts = time.monotonic()
            return existing
        if self.max_cached_prefixes is not None:
            while (
                sum(1 for c_i, e_i in self._cow_slots.items() if c_i != 0 and e_i.is_shared_anchor)
                >= self.max_cached_prefixes
            ):
                if self.evict_one_lru_shared_anchor() is None:
                    break
        cur_cid = self._req_cow_id[req_id]
        cur_entry = self._cow_slots[cur_cid]
        if cur_cid != 0 and not cur_entry.is_shared_anchor and cur_entry.refcount == 1:
            # Zero-copy promote exclusive private slot to shared anchor (1 cache pin + 1 active req ref)
            cur_entry.is_shared_anchor = True
            cur_entry.prefix_key = key
            cur_entry.refcount = 2
            cur_entry.last_used_ts = time.monotonic()
            self._prefix_index[key] = cur_cid
            return cur_cid
        shared_cid = self.register_shared_anchor(key, [t.clone() for t in cur_entry.tensors])
        if shared_cid != cur_cid:
            self.rebind_request_anchor(req_id, shared_cid)
        return shared_cid

    def set_query_eta_scale(self, req_id: int, eta_scales: Optional[Sequence[float]]) -> None:
        self._query_eta_scales[req_id] = None if eta_scales is None else [float(x) for x in eta_scales]

    def register_request(
        self,
        req_id: int,
        *,
        prefix_key: Optional[Tuple[Any, ...]] = None,
        anchor_id: Optional[int] = None,
        **kwargs: Any,
    ) -> int:
        self.poll_deferred_frees()
        if req_id in self._requests:
            raise ValueError(f"Request {req_id} already registered")
        if not self._free_slots:
            raise RuntimeError(f"CoWRWTTTBaseline out of slots (max_batch={self.max_batch})")
        slot = self._free_slots.pop()
        cid = 0
        if anchor_id is not None and anchor_id in self._cow_slots:
            cid = int(anchor_id)
        elif prefix_key and tuple(prefix_key) in self._prefix_index:
            cid = self._prefix_index[tuple(prefix_key)]
        self._acquire_cow(cid)
        self._requests[req_id] = slot
        self._slot_to_req[slot] = req_id
        self._req_cow_id[req_id] = cid
        self.chunk_pos[slot] = 0
        self.shadow_chunk_pos[slot] = 0
        self._sync_slot_ptrs(slot, cid)
        return slot

    def get_slot_id(self, req_id: int) -> int:
        return self._requests[req_id]

    def get_anchor_id(self, req_id: int) -> int:
        return self._req_cow_id[req_id]

    def get_chunk_pos(self, req_id: int) -> int:
        return int(self.shadow_chunk_pos[self._requests[req_id]])

    def set_chunk_pos(self, req_id: int, pos: int) -> None:
        slot = self._requests[req_id]
        p = int(pos) % self.chunk_size
        self.chunk_pos[slot] = p
        self.shadow_chunk_pos[slot] = p

    def prefill_block_readout(
        self,
        layer_idx: int,
        z_chunk: torch.Tensor,
        slot_id_dev: Union[torch.Tensor, int],
        *,
        out: Optional[torch.Tensor] = None,
        force_pytorch: bool = False,
    ) -> torch.Tensor:
        """CUDA-Graph-safe Tensor Core block GEMM readout for `S=256` chunked prefill (`B=1`)."""
        is_fp32 = self.dtype == torch.float32
        force_pt = force_pytorch or (not is_fp32 and self.dtype != torch.bfloat16)
        out_f32 = paged_primal_block_gemm_ptr(
            z_chunk=z_chunk,
            ptrs_layer=self.cow_ptrs[layer_idx],
            slot_id_dev=slot_id_dev,
            d_model=self.config.d_model,
            is_fp32=is_fp32,
            out=None if self.row_norm_scales is not None else out,
            fallback_tensors=self._cow_tensor_refs[layer_idx],
            out_dtype=torch.float32 if self.row_norm_scales is not None else (out.dtype if out is not None else z_chunk.dtype),
            force_pytorch=force_pt,
        )
        if self.row_norm_scales is not None:
            slot_l = (
                slot_id_dev.to(device=self.device, dtype=torch.long).reshape(1)
                if isinstance(slot_id_dev, torch.Tensor)
                else torch.tensor([int(slot_id_dev)], device=self.device, dtype=torch.long)
            )
            scale = self.row_norm_scales[layer_idx].index_select(0, slot_l)  # [1, d_model]
            if out_f32.ndim == 3:
                out_f32 = out_f32 * scale.unsqueeze(1)
            else:
                out_f32 = out_f32 * scale
            res = out_f32.to(out.dtype if out is not None else z_chunk.dtype)
            if out is not None:
                out.copy_(res)
                return out
            return res
        return out_f32.to(z_chunk.dtype) if out is None else out_f32

    def commit_prefill_chunk(
        self,
        req_id: int,
        z_chunks_by_layer: Sequence[torch.Tensor],
        t_chunks_by_layer: Sequence[torch.Tensor],
        *,
        eta_override: Optional[float] = None,
    ) -> int:
        """Commit one full `chunk_size` chunk across all TTT layers outside Prefill CG."""
        slot = self._requests[req_id]
        cid = self._materialize_private_copy(req_id)
        priv_entry = self._cow_slots[cid]
        for l in range(self.num_ttt_layers):
            z_c = z_chunks_by_layer[l].to(self.device, self.dtype)
            t_c = t_chunks_by_layer[l].to(self.device, self.dtype)
            d_raw, eta_eff = _compute_chunk_delta_and_eta(
                z_c, t_c, self.conv_w[l], self.proj_w[l], self.config, eta_override=eta_override
            )
            priv_entry.tensors[l].add_((eta_eff * d_raw).to(self.dtype))
            self._refresh_cow_norm_scale(priv_entry, l, priv_entry.tensors[l].float(), self.init_norm)
            if self.row_norm_scales is not None and priv_entry.row_norm_scale is not None:
                self.row_norm_scales[l, slot].copy_(priv_entry.row_norm_scale[l])
        if req_id >= 0:
            self._cow_write_commits += 1
        return cid

    def stage_prefill_tail(
        self,
        req_id: int,
        z_tails_by_layer: Sequence[torch.Tensor],
        t_tails_by_layer: Sequence[torch.Tensor],
    ) -> int:
        """Stage partial `< chunk_size` prefill tail into `z_tail/t_tail` and update `chunk_pos`."""
        slot = self._requests[req_id]
        rem = int(z_tails_by_layer[0].shape[0]) if z_tails_by_layer else 0
        if rem > 0:
            for l in range(self.num_ttt_layers):
                self.z_tail[l, slot, :rem].copy_(z_tails_by_layer[l].to(self.device, self.dtype))
                if self.num_y_banks > 1 or l == 0:
                    self.t_tail[self._y_bank(l), slot, :rem].copy_(
                        t_tails_by_layer[l].to(self.device, self.dtype)
                    )
        self.chunk_pos[slot] = rem
        self.shadow_chunk_pos[slot] = rem
        return rem

    def prefill_single_layer(
        self,
        layer_idx: int,
        req_id: int,
        z_seq: torch.Tensor,
        t_seq: torch.Tensor,
        *,
        update_chunk_pos: bool = True,
        query_eta_scale: Optional[Sequence[float]] = None,
    ) -> torch.Tensor:
        slot = self._requests[req_id]
        C = self.chunk_size
        z_s = z_seq.to(self.device, self.dtype)
        t_s = t_seq.to(self.device, self.dtype)
        S = z_s.shape[0]
        num_full = S // C
        rem = S % C
        etas = query_eta_scale if query_eta_scale is not None else self._query_eta_scales.get(req_id)

        layer_outs: List[torch.Tensor] = []
        for c_idx in range(num_full):
            s0, s1 = c_idx * C, (c_idx + 1) * C
            z_c = z_s[s0:s1]
            t_c = t_s[s0:s1]
            entry = self._cow_slots[self._req_cow_id[req_id]]
            if entry.is_shared_anchor:
                self._shared_anchor_reads += 1
            out_c = torch.matmul(z_c, entry.tensors[layer_idx].T)
            if entry.row_norm_scale is not None:
                out_c = (out_c.float() * entry.row_norm_scale[layer_idx]).to(out_c.dtype)
            layer_outs.append(out_c)

            cid = self._materialize_private_copy(req_id)
            eta_ov = float(etas[c_idx]) if (etas is not None and c_idx < len(etas)) else None
            d_raw, eta_eff = _compute_chunk_delta_and_eta(
                z_c, t_c, self.conv_w[layer_idx], self.proj_w[layer_idx], self.config, eta_override=eta_ov
            )
            priv_entry = self._cow_slots[cid]
            priv_entry.tensors[layer_idx].add_((eta_eff * d_raw).to(self.dtype))
            self._refresh_cow_norm_scale(priv_entry, layer_idx, priv_entry.tensors[layer_idx].float(), self.init_norm)
            if self.row_norm_scales is not None and priv_entry.row_norm_scale is not None:
                self.row_norm_scales[layer_idx, slot].copy_(priv_entry.row_norm_scale[layer_idx])

        if rem > 0:
            z_tail = z_s[num_full * C :]
            t_tail = t_s[num_full * C :]
            entry = self._cow_slots[self._req_cow_id[req_id]]
            if entry.is_shared_anchor:
                self._shared_anchor_reads += 1
            out_t = torch.matmul(z_tail, entry.tensors[layer_idx].T)
            if entry.row_norm_scale is not None:
                out_t = (out_t.float() * entry.row_norm_scale[layer_idx]).to(out_t.dtype)
            layer_outs.append(out_t)
            self.z_tail[layer_idx, slot, :rem].copy_(z_tail)
            if self.num_y_banks > 1 or layer_idx == 0:
                self.t_tail[self._y_bank(layer_idx), slot, :rem].copy_(t_tail)

        if update_chunk_pos:
            self.chunk_pos[slot] = rem
            self.shadow_chunk_pos[slot] = rem
            if num_full > 0 and req_id >= 0:
                self._cow_write_commits += num_full
        return torch.cat(layer_outs, dim=0) if layer_outs else z_s.new_empty((0, self.config.d_model))

    def prefill_chunks(
        self,
        req_id: int,
        z_by_layer: Sequence[torch.Tensor],
        t_by_layer: Sequence[torch.Tensor],
        *,
        query_eta_scale: Optional[Sequence[float]] = None,
    ) -> List[torch.Tensor]:
        return [
            self.prefill_single_layer(
                l, req_id, z_by_layer[l], t_by_layer[l],
                update_chunk_pos=(l == self.num_ttt_layers - 1),
                query_eta_scale=query_eta_scale,
            )
            for l in range(self.num_ttt_layers)
        ]

    def decode_layer_step(
        self,
        layer_idx: int,
        z_batch: torch.Tensor,
        t_batch: torch.Tensor,
        slot_ids: torch.Tensor,
        *,
        cow_groups: Optional[Sequence[Tuple[int, Optional[torch.Tensor]]]] = None,
        single_cid: Optional[int] = None,
        use_ptr_table: Optional[bool] = None,
        force_pytorch: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        """CUDA-Graph-safe readout via single-weight cuBLAS fast path or static `cow_ptrs` Triton kernel."""
        slots_l = slot_ids.to(torch.long)

        # Pure shared single-weight cuBLAS fast path (unique_cids == 1)
        resolved_single_cid: Optional[int] = single_cid
        if resolved_single_cid is None and cow_groups is not None and len(cow_groups) == 1 and cow_groups[0][1] is None:
            resolved_single_cid = cow_groups[0][0]

        if resolved_single_cid is not None and use_ptr_table is not True:
            entry = self._cow_slots[resolved_single_cid]
            if entry.is_shared_anchor:
                self._shared_anchor_reads += int(z_batch.shape[0])
            out = torch.matmul(z_batch, entry.tensors[layer_idx].T)
            if entry.row_norm_scale is not None:
                out = (out.float() * entry.row_norm_scale[layer_idx]).to(z_batch.dtype)
        elif cow_groups is not None and use_ptr_table is not True:
            out = torch.empty((z_batch.shape[0], self.config.d_model), device=self.device, dtype=z_batch.dtype)
            for cid, idx_t in cow_groups:
                entry = self._cow_slots[cid]
                if idx_t is None:
                    res = torch.matmul(z_batch, entry.tensors[layer_idx].T)
                    if entry.row_norm_scale is not None:
                        res = (res.float() * entry.row_norm_scale[layer_idx]).to(z_batch.dtype)
                    out.copy_(res)
                else:
                    res = torch.matmul(z_batch.index_select(0, idx_t), entry.tensors[layer_idx].T)
                    if entry.row_norm_scale is not None:
                        res = (res.float() * entry.row_norm_scale[layer_idx]).to(z_batch.dtype)
                    out.index_copy_(0, idx_t, res)
        else:
            # Batched pointer-table Triton GEMV readout (ZERO `.tolist()` host syncs!)
            self._ptr_table_reads += 1
            is_fp32 = self.dtype == torch.float32
            if TRITON_AVAILABLE and not force_pytorch and z_batch.is_cuda and (is_fp32 or self.dtype == torch.bfloat16):
                self._used_triton_ptr = True
            if is_fp32:
                out_f32 = paged_primal_fp32_ptr_readout(
                    z=z_batch,
                    ptrs_layer=self.cow_ptrs[layer_idx],
                    slot_ids=slot_ids,
                    d_model=self.config.d_model,
                    out=self._ptr_out_buf,
                    fallback_tensors=self._cow_tensor_refs[layer_idx],
                    out_dtype=torch.float32,
                    force_pytorch=force_pytorch,
                )
            else:
                out_f32 = paged_primal_bf16_ptr_readout(
                    z=z_batch,
                    ptrs_layer=self.cow_ptrs[layer_idx],
                    slot_ids=slot_ids,
                    d_model=self.config.d_model,
                    out=self._ptr_out_buf,
                    fallback_tensors=self._cow_tensor_refs[layer_idx],
                    out_dtype=torch.float32,
                    force_pytorch=force_pytorch or (self.dtype != torch.bfloat16),
                )
            if self.row_norm_scales is not None:
                out_f32 = out_f32 * self.row_norm_scales[layer_idx].index_select(0, slots_l)
            out = out_f32.to(z_batch.dtype)
            if out.data_ptr() == self._ptr_out_buf.data_ptr():
                out = out.clone()

        pos = self.chunk_pos.index_select(0, slots_l).to(torch.long)
        self.z_tail[layer_idx, slots_l, pos] = z_batch
        if self.num_y_banks > 1 or layer_idx == 0:
            self.t_tail[self._y_bank(layer_idx), slots_l, pos] = t_batch
        return out

    def commit_slot_from_tail(self, req_id: int) -> int:
        """Commit full chunk staged in `z_tail/t_tail` for `req_id` (CoW on refcount > 1)."""
        slot = self._requests[req_id]
        cid = self._materialize_private_copy(req_id)
        priv_entry = self._cow_slots[cid]
        for l in range(self.num_ttt_layers):
            d_raw, eta_eff = _compute_chunk_delta_and_eta(
                self.z_tail[l, slot],
                self.t_tail[self._y_bank(l), slot],
                self.conv_w[l],
                self.proj_w[l],
                self.config,
            )
            priv_entry.tensors[l].add_((eta_eff * d_raw).to(self.dtype))
            self._refresh_cow_norm_scale(priv_entry, l, priv_entry.tensors[l].float(), self.init_norm)
            if self.row_norm_scales is not None and priv_entry.row_norm_scale is not None:
                self.row_norm_scales[l, slot].copy_(priv_entry.row_norm_scale[l])
        self._write_commits += 1
        self._cow_write_commits += 1
        return cid

    def advance_shadow_and_commit_ready(self, active_req_ids: Sequence[int]) -> int:
        """Zero-GPU-sync post-CG step finisher: advance CPU shadow `chunk_pos` & commit boundaries."""
        committed = 0
        c_last = self.chunk_size - 1
        for rid in active_req_ids:
            slot = self._requests.get(rid)
            if slot is None or slot == self.pad_slot:
                continue
            self._decode_steps += 1
            if self.shadow_chunk_pos[slot] >= c_last:
                self.shadow_chunk_pos[slot] = 0
                self.commit_slot_from_tail(rid)
                committed += 1
            else:
                self.shadow_chunk_pos[slot] += 1
        self.poll_deferred_frees()
        return committed

    def finish_decode_step(self, slot_ids: torch.Tensor, *, in_cuda_graph: bool = False) -> int:
        slots_l = slot_ids.to(torch.long)
        pos = self.chunk_pos.index_select(0, slots_l)
        is_pad = slots_l == self.pad_slot
        is_boundary = (pos == (self.chunk_size - 1)) & (~is_pad)
        new_pos = torch.where(is_boundary | is_pad, torch.zeros_like(pos), pos + 1)
        self.chunk_pos[slots_l] = new_pos
        if in_cuda_graph:
            return 0
        slots_list = slots_l.tolist()
        for si in slots_list:
            if si == self.pad_slot or si not in self._slot_to_req:
                continue
            self._decode_steps += 1
            if self.shadow_chunk_pos[si] >= self.chunk_size - 1:
                self.shadow_chunk_pos[si] = 0
            else:
                self.shadow_chunk_pos[si] += 1
        ready_indices = torch.nonzero(is_boundary, as_tuple=False).flatten().tolist()
        committed = 0
        for i in ready_indices:
            slot = int(slots_list[i])
            if slot == self.pad_slot:
                continue
            rid = self._slot_to_req.get(slot)
            if rid is None:
                continue
            self.commit_slot_from_tail(rid)
            self.shadow_chunk_pos[slot] = 0
            committed += 1
        self.poll_deferred_frees()
        return committed

    def decode_step(
        self,
        req_ids: Sequence[int],
        z_by_layer: Sequence[torch.Tensor],
        t_by_layer: Sequence[torch.Tensor],
        *,
        force_pytorch: bool = False,
    ) -> List[torch.Tensor]:
        slots = [self._requests[r] for r in req_ids]
        slot_ids = torch.tensor(slots, device=self.device, dtype=torch.int32)
        single_cid = self.get_single_shared_cid(slots)
        if single_cid is None:
            for r in req_ids:
                cid = self._req_cow_id[r]
                if self._cow_slots[cid].is_shared_anchor:
                    self._shared_anchor_reads += self.num_ttt_layers
        outs = [
            self.decode_layer_step(
                l,
                z_by_layer[l].to(self.device, self.dtype),
                t_by_layer[l].to(self.device, self.dtype),
                slot_ids,
                single_cid=single_cid,
                force_pytorch=force_pytorch,
            )
            for l in range(self.num_ttt_layers)
        ]
        self.finish_decode_step(slot_ids, in_cuda_graph=False)
        return outs

    def fork_request(self, src_id: int, dst_id: int) -> int:
        """O(1) refcounted CoW fork (no copy until either branch commits a chunk)."""
        src_slot = self._requests[src_id]
        src_cid = self._req_cow_id[src_id]
        dst_slot = self.register_request(dst_id, anchor_id=src_cid)
        pos = int(self.chunk_pos[src_slot].item())
        self.chunk_pos[dst_slot] = pos
        self.shadow_chunk_pos[dst_slot] = pos
        if pos > 0:
            self.z_tail[:, dst_slot, :pos].copy_(self.z_tail[:, src_slot, :pos])
            self.t_tail[:, dst_slot, :pos].copy_(self.t_tail[:, src_slot, :pos])
        self._forks += 1
        return dst_slot

    def snapshot_request(self, req_id: int) -> None:
        """True O(1) refcounted snapshot (0 B fast-weight clone; saves tail slice only)."""
        if req_id in self._snapshots:
            self.release_snapshot(req_id)
        slot = self._requests[req_id]
        snap_cid = self._req_cow_id[req_id]
        self._acquire_cow(snap_cid)
        pos = int(self.chunk_pos[slot].item())
        if pos > 0:
            z_slice = self.z_tail[:, slot, :pos].clone()
            t_slice = self.t_tail[:, slot, :pos].clone()
        else:
            z_slice = None
            t_slice = None
        self._snapshots[req_id] = _CoWSnapshot(
            cid=snap_cid,
            chunk_pos=pos,
            z_tail_slice=z_slice,
            t_tail_slice=t_slice,
        )
        self._update_snapshot_bytes_peak()

    def release_snapshot(self, req_id: int) -> bool:
        """Release a stored snapshot and decrement its pinned slot refcount."""
        snap = self._snapshots.pop(req_id, None)
        if snap is None:
            return False
        self._release_cow(snap.cid)
        self._update_snapshot_bytes_peak()
        return True

    def rollback_request(self, req_id: int) -> None:
        """O(1) refcounted rollback: switches back to `snap.cid`, restores tail & `cow_ptrs`."""
        slot = self._requests[req_id]
        snap = self._snapshots.get(req_id)
        if snap is None:
            raise KeyError(f"No snapshot stored for req_id={req_id}")
        cur_cid = self._req_cow_id[req_id]
        if cur_cid != snap.cid:
            self._acquire_cow(snap.cid)
            self._req_cow_id[req_id] = snap.cid
            self._sync_slot_ptrs(slot, snap.cid)
            self._release_cow(cur_cid)
        else:
            self._sync_slot_ptrs(slot, snap.cid)
        self.chunk_pos[slot] = snap.chunk_pos
        self.shadow_chunk_pos[slot] = snap.chunk_pos
        if snap.chunk_pos > 0 and snap.z_tail_slice is not None and snap.t_tail_slice is not None:
            self.z_tail[:, slot, : snap.chunk_pos].copy_(snap.z_tail_slice)
            self.t_tail[:, slot, : snap.chunk_pos].copy_(snap.t_tail_slice)
        self._rollbacks += 1
        self._update_snapshot_bytes_peak()
        self.poll_deferred_frees()

    def free_request(self, req_id: int) -> None:
        self.release_snapshot(req_id)
        slot = self._requests.pop(req_id, None)
        cid = self._req_cow_id.pop(req_id, None)
        self._query_eta_scales.pop(req_id, None)
        if slot is not None:
            self._slot_to_req.pop(slot, None)
            self.chunk_pos[slot] = 0
            self.shadow_chunk_pos[slot] = 0
            self._sync_slot_ptrs(slot, None)
            self._free_slots.append(slot)
        if cid is not None:
            self._release_cow(cid)
        self._update_snapshot_bytes_peak()
        self.poll_deferred_frees()

    def reset_serving_state(self, *, keep_shared_anchors: bool = False) -> None:
        """Full serving reset: flush deferred frees, clear requests/snapshots/slots, zero pad_slot."""
        self.poll_deferred_frees(force_sync=True)
        self._snapshots.clear()
        self._requests.clear()
        self._slot_to_req.clear()
        self._req_cow_id.clear()
        self._query_eta_scales.clear()
        if keep_shared_anchors:
            to_drop = [cid for cid, e in self._cow_slots.items() if cid != 0 and not e.is_shared_anchor]
            for cid in to_drop:
                self._cow_slots.pop(cid, None)
            for e in self._cow_slots.values():
                e.refcount = 1
        else:
            anchor0 = self._cow_slots[0]
            anchor0.refcount = 1
            self._cow_slots = {0: anchor0}
            self._prefix_index = {(): 0}
            self._next_cow_id = 1
        self._free_slots = list(range(self.max_batch - 1, -1, -1))
        self.chunk_pos.zero_()
        self.shadow_chunk_pos = [0] * self.max_slots
        self.cow_ptrs.zero_()
        self._cow_tensor_refs = [[None] * self.max_slots for _ in range(self.num_ttt_layers)]
        self.z_tail.zero_()
        self.t_tail.zero_()
        if self.row_norm_scales is not None:
            self.row_norm_scales.fill_(1.0)
        self._decode_steps = 0
        self._write_commits = 0
        self._cow_write_commits = 0
        self._cow_copies = 0
        self._shared_anchor_reads = 0
        self._ptr_table_reads = 0
        self._forks = 0
        self._rollbacks = 0
        self._cow_snapshot_bytes_peak = 0
        self._lru_evictions = 0

    @property
    def cow_materialized_slots(self) -> int:
        return sum(1 for cid, e in self._cow_slots.items() if cid != 0 and not e.is_shared_anchor)

    @property
    def cow_write_commits(self) -> int:
        return self._cow_write_commits

    @property
    def cow_snapshot_bytes_peak(self) -> int:
        return self._cow_snapshot_bytes_peak

    def memory_bytes(self) -> int:
        # Exclude pinned anchor 0 (frozen W_0); all live shared + private + snapshot-pinned slots live in _cow_slots
        cow_bytes = sum(
            t.numel() * t.element_size()
            for cid, e in self._cow_slots.items()
            if cid != 0
            for t in e.tensors
        )
        bufs: List[torch.Tensor] = [
            self.z_tail,
            self.t_tail,
            self.chunk_pos,
            self.cow_ptrs,
            self._ptr_out_buf,
        ]
        if self.row_norm_scales is not None:
            bufs.append(self.row_norm_scales)
        tail_bytes = sum(t.numel() * t.element_size() for t in bufs)
        snap_tail_bytes = sum(
            (s.z_tail_slice.numel() * s.z_tail_slice.element_size() if s.z_tail_slice is not None else 0)
            + (s.t_tail_slice.numel() * s.t_tail_slice.element_size() if s.t_tail_slice is not None else 0)
            for s in self._snapshots.values()
        )
        return cow_bytes + tail_bytes + snap_tail_bytes

    def get_telemetry(self) -> Dict[str, Any]:
        return {
            "baseline": "cow_rw_ttt_bf16",
            "actual_execution_path": (
                "triton_cow_ptr_bf16_primal" if self._used_triton_ptr else "cow_ptr_bf16_primal"
            ),
            "decode_steps": self._decode_steps,
            "write_commits": self._write_commits,
            "cow_write_commits": self._cow_write_commits,
            "cow_copies": self._cow_copies,
            "cow_snapshot_bytes_peak": self._cow_snapshot_bytes_peak,
            "cow_snapshot_bytes_current": self.cow_snapshot_bytes_current(),
            "shared_anchor_reads": self._shared_anchor_reads,
            "ptr_table_reads": self._ptr_table_reads,
            "ptr_table_bytes": int(self.cow_ptrs.numel() * self.cow_ptrs.element_size()),
            "cow_materialized_slots": self.cow_materialized_slots,
            "shared_anchors": sum(1 for cid, e in self._cow_slots.items() if cid != 0 and e.is_shared_anchor),
            "active_snapshots": len(self._snapshots),
            "deferred_free_pending": len(self._deferred_frees),
            "forks": self._forks,
            "rollbacks": self._rollbacks,
            "lru_evictions": self._lru_evictions,
            "state_bytes": self.memory_bytes(),
        }


class CoWPLLMFP32Baseline:
    """Fair prefix-sharing Copy-on-Write pLLM (FP32 delta) baseline.

    Upgrades (Round 6 Option B v2.1):
    - True refcounted O(1) snapshots (`snapshot_request` increments refcount only; 0 B
      fast-weight cloning at snapshot time; CoW clones ONLY on divergent chunk commit
      while `refcount > 1`).
    - O(1) complete rollback (`rollback_request` switches refcount back to `snap_cid`,
      eliminating 570 MiB dense re-copies; restores `chunk_pos`, `z_tail/t_tail` slices,
      and `cow_ptrs[:, slot]`).
    - Static `<4 KB` device pointer table `cow_ptrs: int64[num_ttt_layers, max_slots]`
      (`0` for `cid == 0` zero-delta and `pad_slot`) with CUDA Event-gated deferred
      reclamation (`poll_deferred_frees()`), NULL-safe batched `paged_primal_fp32_ptr_readout`
      (zero `.tolist()` host syncs), and single-weight cuBLAS fast path when `unique_cids == 1`.
    - Tensor Core / IEEE FP32 `paged_primal_block_gemm_ptr` readout for `S=256` chunked prefill CG.
    - Dedicated `pad_slot = max_batch_size` (`max_slots = max_batch_size + 1`),
      safely ignored in `finish_decode_step`.
    """

    def __init__(
        self,
        config: DualPageConfig,
        w_down_0_layers: Sequence[torch.Tensor],
        conv_w_layers: Sequence[Optional[torch.Tensor]],
        proj_w_layers: Optional[Sequence[Optional[torch.Tensor]]] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        max_cached_prefixes: Optional[int] = None,
    ) -> None:
        self.config = config
        self.max_cached_prefixes: Optional[int] = (
            None if max_cached_prefixes is None else max(1, int(max_cached_prefixes))
        )
        self.device = w_down_0_layers[0].device if device is None else device
        self.dtype = config.torch_dtype if dtype is None else dtype
        self.num_ttt_layers = config.num_ttt_layers
        self.max_batch = config.max_batch_size
        self.pad_slot = self.max_batch
        self.max_slots = self.max_batch + 1
        self.chunk_size = config.chunk_size

        self.w_down_0 = [
            w.detach().to(device=self.device, dtype=self.dtype).contiguous()
            for w in w_down_0_layers
        ]
        self.conv_w = (
            [
                (c.detach().to(device=self.device, dtype=self.dtype) if c is not None else None)
                for c in conv_w_layers
            ]
            if conv_w_layers
            else [None] * self.num_ttt_layers
        )
        self.init_norm: Optional[List[torch.Tensor]] = (
            [w.float().norm(dim=-1) for w in self.w_down_0]
            if config.ttt_norm_preserve
            else None
        )
        if proj_w_layers is None or not config.ttt_proj:
            self.proj_w: List[Optional[torch.Tensor]] = [None] * self.num_ttt_layers
        else:
            self.proj_w = [
                (p.detach().to(device=self.device, dtype=self.dtype) if p is not None else None)
                for p in proj_w_layers
            ]

        self.num_y_banks = (
            1
            if (config.ttt_target == "input_embed" and config.ttt_predict_mode == "conv5")
            else self.num_ttt_layers
        )
        self.z_tail = torch.zeros(
            (self.num_ttt_layers, self.max_slots, self.chunk_size, config.d_ff),
            device=self.device,
            dtype=self.dtype,
        )
        self.t_tail = torch.zeros(
            (self.num_y_banks, self.max_slots, self.chunk_size, config.d_model),
            device=self.device,
            dtype=self.dtype,
        )
        self.chunk_pos = torch.zeros((self.max_slots,), device=self.device, dtype=torch.int32)
        self.shadow_chunk_pos: List[int] = [0] * self.max_slots

        # Static <4 KB device pointer table (`0` for cid==0 zero-delta and pad_slot)
        self.cow_ptrs = torch.zeros(
            (self.num_ttt_layers, self.max_slots), device=self.device, dtype=torch.int64
        )
        self._cow_tensor_refs: List[List[Optional[torch.Tensor]]] = [
            [None] * self.max_slots for _ in range(self.num_ttt_layers)
        ]
        self._ptr_out_buf = torch.empty(
            (self.max_slots, config.d_model), device=self.device, dtype=torch.float32
        )
        self.row_norm_scales: Optional[torch.Tensor] = (
            torch.ones(
                (self.num_ttt_layers, self.max_slots, config.d_model),
                device=self.device,
                dtype=torch.float32,
            )
            if self.init_norm is not None
            else None
        )
        self._deferred_frees: List[Tuple[Optional[Any], List[torch.Tensor]]] = []

        # Anchor 0 = zero delta (0 bytes!)
        anchor0_scales = (
            [torch.ones((config.d_model,), device=self.device, dtype=torch.float32) for _ in range(self.num_ttt_layers)]
            if self.init_norm is not None
            else None
        )
        self._cow_slots: Dict[int, _CoWWeightSlot] = {
            0: _CoWWeightSlot(
                tensors=[],
                refcount=1,
                is_shared_anchor=True,
                prefix_key=(),
                row_norm_scale=anchor0_scales,
            )
        }
        self._prefix_index: Dict[Tuple[Any, ...], int] = {(): 0}
        self._next_cow_id: int = 1

        self._free_slots: List[int] = list(range(self.max_batch - 1, -1, -1))
        self._requests: Dict[int, int] = {}
        self._slot_to_req: Dict[int, int] = {}
        self._req_cow_id: Dict[int, int] = {}
        self._snapshots: Dict[int, _CoWSnapshot] = {}
        self._query_eta_scales: Dict[int, Optional[List[float]]] = {}

        self._decode_steps = 0
        self._write_commits = 0
        self._cow_write_commits = 0
        self._cow_copies = 0
        self._shared_anchor_reads = 0
        self._ptr_table_reads = 0
        self._forks = 0
        self._rollbacks = 0
        self._cow_snapshot_bytes_peak = 0
        self._used_triton_ptr = False
        self._lru_evictions = 0

    def _y_bank(self, layer_idx: int) -> int:
        return 0 if self.num_y_banks == 1 else layer_idx

    def _sync_slot_ptrs(self, slot: int, cid: Optional[int]) -> None:
        """Update `cow_ptrs[:, slot]` (`0` when `cid == 0` or `pad_slot`), refs & norm scales."""
        if cid is None or cid == 0 or slot == self.pad_slot:
            self.cow_ptrs[:, slot] = 0
            for l in range(self.num_ttt_layers):
                self._cow_tensor_refs[l][slot] = None
            if self.row_norm_scales is not None:
                self.row_norm_scales[:, slot].fill_(1.0)
            return
        entry = self._cow_slots[cid]
        ptrs: List[int] = []
        for l in range(self.num_ttt_layers):
            t = entry.tensors[l]
            if not t.is_contiguous():
                t = t.contiguous()
                entry.tensors[l] = t
            ptrs.append(int(t.data_ptr()))
            self._cow_tensor_refs[l][slot] = t
        self.cow_ptrs[:, slot] = torch.tensor(ptrs, device=self.device, dtype=torch.int64)
        if self.row_norm_scales is not None:
            if entry.row_norm_scale is not None:
                for l in range(self.num_ttt_layers):
                    self.row_norm_scales[l, slot].copy_(entry.row_norm_scale[l])
            else:
                self.row_norm_scales[:, slot].fill_(1.0)

    def clear_pad_slot(self) -> None:
        """Reset `pad_slot` counters and pointers to NULL (safe for bucketed CG padding)."""
        self.chunk_pos[self.pad_slot] = 0
        self.shadow_chunk_pos[self.pad_slot] = 0
        self._sync_slot_ptrs(self.pad_slot, None)

    def sync_all_slot_ptrs(self) -> None:
        """Re-sync `cow_ptrs` for all active request slots plus `pad_slot`."""
        for rid, slot in self._requests.items():
            self._sync_slot_ptrs(slot, self._req_cow_id.get(rid))
        self._sync_slot_ptrs(self.pad_slot, None)

    def rebind_request_anchor(self, req_id: int, new_cid: int) -> None:
        """Atomically rebind `req_id` to `new_cid` (updates refcounts and `cow_ptrs`)."""
        cur_cid = self._req_cow_id[req_id]
        if cur_cid == new_cid:
            self._sync_slot_ptrs(self._requests[req_id], new_cid)
            return
        self._acquire_cow(new_cid)
        self._req_cow_id[req_id] = new_cid
        self._sync_slot_ptrs(self._requests[req_id], new_cid)
        self._release_cow(cur_cid)
        self._update_snapshot_bytes_peak()

    def poll_deferred_frees(self, *, force_sync: bool = False) -> int:
        """Reclaim evicted CoW tensors whose CUDA stream events have completed."""
        if not self._deferred_frees:
            return 0
        remaining: List[Tuple[Optional[Any], List[torch.Tensor]]] = []
        freed = 0
        for ev, tensors in self._deferred_frees:
            if ev is None:
                freed += 1
            elif force_sync:
                ev.synchronize()
                freed += 1
            elif ev.query():
                freed += 1
            else:
                remaining.append((ev, tensors))
        self._deferred_frees = remaining
        return freed

    def _enqueue_deferred_free(self, tensors: List[torch.Tensor]) -> None:
        if not tensors:
            return
        if (
            self.device.type == "cuda"
            and torch.cuda.is_available()
            and not torch.cuda.is_current_stream_capturing()
        ):
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(self.device))
            self._deferred_frees.append((ev, tensors))
            self.poll_deferred_frees()

    def _refresh_cow_norm_scale(
        self,
        entry: _CoWWeightSlot,
        layer_idx: int,
        w_cur_f32: torch.Tensor,
        init_norm: Optional[List[torch.Tensor]] = None,
    ) -> None:
        in_list = self.init_norm if init_norm is None else init_norm
        if in_list is None:
            return
        if entry.row_norm_scale is None:
            entry.row_norm_scale = [
                torch.ones((self.config.d_model,), device=self.device, dtype=torch.float32)
                for _ in range(self.num_ttt_layers)
            ]
        cur_norm = w_cur_f32.norm(dim=-1).clamp_min(1e-5)
        entry.row_norm_scale[layer_idx].copy_(in_list[layer_idx] / cur_norm)

    def cow_snapshot_bytes_current(self) -> int:
        """Fast-weight bytes currently retained exclusively by refcounted snapshots."""
        if not self._snapshots:
            return 0
        active_cids = set(self._req_cow_id.values())
        snap_cids = {snap.cid for snap in self._snapshots.values()}
        total = 0
        for cid in snap_cids:
            if cid == 0 or cid in active_cids:
                continue
            entry = self._cow_slots.get(cid)
            if entry is None or entry.is_shared_anchor:
                continue
            total += sum(t.numel() * t.element_size() for t in entry.tensors)
        return total

    def _update_snapshot_bytes_peak(self) -> int:
        cur = self.cow_snapshot_bytes_current()
        if cur > self._cow_snapshot_bytes_peak:
            self._cow_snapshot_bytes_peak = cur
        return cur

    def get_single_shared_cid(self, slot_ids_list: Sequence[int]) -> Optional[int]:
        """Return the unique `cid` if all active (non-pad) slots share one delta, else None."""
        unique_cid: Optional[int] = None
        for s in slot_ids_list:
            si = int(s)
            if si == self.pad_slot:
                continue
            rid = self._slot_to_req.get(si)
            if rid is None:
                continue
            cid = self._req_cow_id[rid]
            if unique_cid is None:
                unique_cid = cid
            elif unique_cid != cid:
                return None
        return unique_cid

    def build_static_cow_groups(
        self, slot_ids_list: Sequence[int]
    ) -> List[Tuple[int, Optional[torch.Tensor]]]:
        """Precompute static (cid, idx_t) groups for zero-host-sync CUDA Graph replay."""
        groups: Dict[int, List[int]] = {}
        for b, s in enumerate(slot_ids_list):
            si = int(s)
            if si == self.pad_slot:
                continue
            rid = self._slot_to_req.get(si)
            if rid is None:
                continue
            cid = self._req_cow_id[rid]
            groups.setdefault(cid, []).append(b)
        if not groups:
            return [(0, None)]
        if len(groups) == 1:
            return [(next(iter(groups)), None)]
        return [
            (cid, torch.tensor(b_idx, device=self.device, dtype=torch.long))
            for cid, b_idx in groups.items()
        ]

    def _acquire_cow(self, cid: int) -> None:
        if cid != 0:
            entry = self._cow_slots[cid]
            entry.refcount += 1
            entry.last_used_ts = time.monotonic()

    def _release_cow(self, cid: int) -> None:
        if cid == 0:
            return
        entry = self._cow_slots.get(cid)
        if entry is None:
            return
        entry.refcount -= 1
        entry.last_used_ts = time.monotonic()
        if entry.refcount <= 0 and not entry.is_shared_anchor:
            popped = self._cow_slots.pop(cid, None)
            if popped is not None and popped.tensors:
                evicted_t0 = popped.tensors[0]
                for rid, s in self._requests.items():
                    if self._cow_tensor_refs[0][s] is evicted_t0:
                        self._sync_slot_ptrs(s, self._req_cow_id.get(rid))
                self._enqueue_deferred_free(popped.tensors)

    def set_max_cached_prefixes(self, limit: Optional[int]) -> None:
        self.max_cached_prefixes = None if limit is None else max(1, int(limit))

    def is_prefix_unreferenced(self, prefix_key: Tuple[Any, ...]) -> bool:
        """Return True iff shared prefix anchor has zero active request/snapshot references."""
        key = tuple(prefix_key)
        cid = self._prefix_index.get(key)
        if cid is None or cid == 0:
            return True
        entry = self._cow_slots.get(cid)
        if entry is None or not entry.is_shared_anchor:
            return True
        if entry.refcount > 1:
            return False
        if cid in self._req_cow_id.values():
            return False
        if any(s.cid == cid for s in self._snapshots.values()):
            return False
        return True

    def evict_shared_anchor(self, prefix_key: Tuple[Any, ...]) -> Optional[int]:
        """Evict a specific unreferenced shared prefix anchor (never evicts actively referenced)."""
        self.poll_deferred_frees()
        key = tuple(prefix_key)
        cid = self._prefix_index.get(key)
        if cid is None or cid == 0:
            return None
        entry = self._cow_slots.get(cid)
        if entry is None:
            self._prefix_index.pop(key, None)
            return None
        if not entry.is_shared_anchor or not self.is_prefix_unreferenced(key):
            return None
        self._prefix_index.pop(key, None)
        popped = self._cow_slots.pop(cid, None)
        if popped is not None and popped.tensors:
            self._enqueue_deferred_free(popped.tensors)
        self._lru_evictions += 1
        return cid

    def evict_one_lru_shared_anchor(self) -> Optional[Tuple[int, Tuple[Any, ...]]]:
        """Evict the least-recently-used unreferenced shared prefix anchor."""
        self.poll_deferred_frees()
        candidates = [
            (cid, e)
            for cid, e in self._cow_slots.items()
            if cid != 0 and e.is_shared_anchor and e.prefix_key and self.is_prefix_unreferenced(e.prefix_key)
        ]
        if not candidates:
            return None
        victim_cid, victim_entry = min(candidates, key=lambda kv: kv[1].last_used_ts)
        evicted = self.evict_shared_anchor(victim_entry.prefix_key)
        if evicted is None:
            return None
        return (victim_cid, victim_entry.prefix_key)

    def _materialize_private_copy(self, req_id: int) -> int:
        cur_cid = self._req_cow_id[req_id]
        cur_entry = self._cow_slots[cur_cid]
        if not cur_entry.is_shared_anchor and cur_entry.refcount == 1:
            return cur_cid
        if cur_cid == 0:
            new_tensors = [
                torch.zeros((self.config.d_model, self.config.d_ff), device=self.device, dtype=torch.float32)
                for _ in range(self.num_ttt_layers)
            ]
        else:
            new_tensors = [t.clone().contiguous() for t in cur_entry.tensors]
        if self.init_norm is not None:
            if cur_entry.row_norm_scale is not None:
                new_scales = [s.clone() for s in cur_entry.row_norm_scale]
            else:
                new_scales = [
                    torch.ones((self.config.d_model,), device=self.device, dtype=torch.float32)
                    for _ in range(self.num_ttt_layers)
                ]
        else:
            new_scales = None
        new_cid = self._next_cow_id
        self._next_cow_id += 1
        self._cow_slots[new_cid] = _CoWWeightSlot(
            tensors=new_tensors, refcount=1, is_shared_anchor=False, row_norm_scale=new_scales
        )
        self._req_cow_id[req_id] = new_cid
        slot = self._requests.get(req_id)
        if slot is not None:
            self._sync_slot_ptrs(slot, new_cid)
        self._release_cow(cur_cid)
        self._cow_copies += 1
        self._update_snapshot_bytes_peak()
        return new_cid

    def register_shared_anchor(
        self,
        prefix_key: Tuple[Any, ...],
        delta_layers_fp32: Sequence[torch.Tensor],
    ) -> int:
        key = tuple(prefix_key)
        if key in self._prefix_index:
            existing = self._prefix_index[key]
            if existing in self._cow_slots:
                self._cow_slots[existing].last_used_ts = time.monotonic()
            return existing
        if self.max_cached_prefixes is not None:
            while (
                sum(1 for c_i, e_i in self._cow_slots.items() if c_i != 0 and e_i.is_shared_anchor)
                >= self.max_cached_prefixes
            ):
                if self.evict_one_lru_shared_anchor() is None:
                    break
        cid = self._next_cow_id
        self._next_cow_id += 1
        entry = _CoWWeightSlot(
            tensors=[t.detach().to(device=self.device, dtype=torch.float32).contiguous() for t in delta_layers_fp32],
            refcount=1,
            is_shared_anchor=True,
            prefix_key=key,
        )
        if self.init_norm is not None:
            for l in range(self.num_ttt_layers):
                self._refresh_cow_norm_scale(
                    entry, l, self.w_down_0[l].float() + entry.tensors[l], self.init_norm
                )
        self._cow_slots[cid] = entry
        self._prefix_index[key] = cid
        return cid

    def publish_prefix_anchor(self, req_id: int, prefix_key: Tuple[Any, ...]) -> int:
        """Publish `req_id`'s current CoW FP32 delta as a named shared prefix anchor (zero-copy when private)."""
        key = tuple(prefix_key)
        if key in self._prefix_index:
            existing = self._prefix_index[key]
            if existing in self._cow_slots:
                self._cow_slots[existing].last_used_ts = time.monotonic()
            return existing
        if self.max_cached_prefixes is not None:
            while (
                sum(1 for c_i, e_i in self._cow_slots.items() if c_i != 0 and e_i.is_shared_anchor)
                >= self.max_cached_prefixes
            ):
                if self.evict_one_lru_shared_anchor() is None:
                    break
        cur_cid = self._req_cow_id[req_id]
        if cur_cid == 0:
            return 0
        cur_entry = self._cow_slots[cur_cid]
        if not cur_entry.is_shared_anchor and cur_entry.refcount == 1:
            # Zero-copy promote exclusive private slot to shared anchor (1 cache pin + 1 active req ref)
            cur_entry.is_shared_anchor = True
            cur_entry.prefix_key = key
            cur_entry.refcount = 2
            cur_entry.last_used_ts = time.monotonic()
            self._prefix_index[key] = cur_cid
            return cur_cid
        shared_cid = self.register_shared_anchor(key, [t.clone() for t in cur_entry.tensors])
        if shared_cid != cur_cid:
            self.rebind_request_anchor(req_id, shared_cid)
        return shared_cid

    def set_query_eta_scale(self, req_id: int, eta_scales: Optional[Sequence[float]]) -> None:
        self._query_eta_scales[req_id] = None if eta_scales is None else [float(x) for x in eta_scales]

    def register_request(
        self,
        req_id: int,
        *,
        prefix_key: Optional[Tuple[Any, ...]] = None,
        anchor_id: Optional[int] = None,
        **kwargs: Any,
    ) -> int:
        self.poll_deferred_frees()
        if req_id in self._requests:
            raise ValueError(f"Request {req_id} already registered")
        if not self._free_slots:
            raise RuntimeError(f"CoWPLLMFP32Baseline out of slots (max_batch={self.max_batch})")
        slot = self._free_slots.pop()
        cid = 0
        if anchor_id is not None and anchor_id in self._cow_slots:
            cid = int(anchor_id)
        elif prefix_key and tuple(prefix_key) in self._prefix_index:
            cid = self._prefix_index[tuple(prefix_key)]
        self._acquire_cow(cid)
        self._requests[req_id] = slot
        self._slot_to_req[slot] = req_id
        self._req_cow_id[req_id] = cid
        self.chunk_pos[slot] = 0
        self.shadow_chunk_pos[slot] = 0
        self._sync_slot_ptrs(slot, cid)
        return slot

    def get_slot_id(self, req_id: int) -> int:
        return self._requests[req_id]

    def get_anchor_id(self, req_id: int) -> int:
        return self._req_cow_id[req_id]

    def get_chunk_pos(self, req_id: int) -> int:
        return int(self.shadow_chunk_pos[self._requests[req_id]])

    def set_chunk_pos(self, req_id: int, pos: int) -> None:
        slot = self._requests[req_id]
        p = int(pos) % self.chunk_size
        self.chunk_pos[slot] = p
        self.shadow_chunk_pos[slot] = p

    def _readout_cid(self, layer_idx: int, cid: int, z: torch.Tensor) -> torch.Tensor:
        base_out = torch.matmul(z, self.w_down_0[layer_idx].T).float()
        entry = self._cow_slots[cid]
        if entry.is_shared_anchor:
            self._shared_anchor_reads += 1
        if cid == 0:
            out = base_out
        else:
            delta_out = torch.matmul(z.float(), entry.tensors[layer_idx].T)
            out = base_out + delta_out
            if entry.row_norm_scale is not None:
                out = out * entry.row_norm_scale[layer_idx]
        return out.to(self.dtype)

    def prefill_block_readout(
        self,
        layer_idx: int,
        z_chunk: torch.Tensor,
        slot_id_dev: Union[torch.Tensor, int],
        *,
        out: Optional[torch.Tensor] = None,
        force_pytorch: bool = False,
    ) -> torch.Tensor:
        """CUDA-Graph-safe shared `W_0` + NULL-safe IEEE FP32 block GEMM readout (`S=256`, `B=1`)."""
        base_out = torch.matmul(z_chunk, self.w_down_0[layer_idx].T).float()
        delta_out = paged_primal_block_gemm_ptr(
            z_chunk=z_chunk,
            ptrs_layer=self.cow_ptrs[layer_idx],
            slot_id_dev=slot_id_dev,
            d_model=self.config.d_model,
            is_fp32=True,
            out=None,
            fallback_tensors=self._cow_tensor_refs[layer_idx],
            out_dtype=torch.float32,
            force_pytorch=force_pytorch,
        )
        out_f32 = base_out + delta_out
        if self.row_norm_scales is not None:
            slot_l = (
                slot_id_dev.to(device=self.device, dtype=torch.long).reshape(1)
                if isinstance(slot_id_dev, torch.Tensor)
                else torch.tensor([int(slot_id_dev)], device=self.device, dtype=torch.long)
            )
            scale = self.row_norm_scales[layer_idx].index_select(0, slot_l)
            if out_f32.ndim == 3:
                out_f32 = out_f32 * scale.unsqueeze(1)
            else:
                out_f32 = out_f32 * scale
        res = out_f32.to(out.dtype if out is not None else z_chunk.dtype)
        if out is not None:
            out.copy_(res)
            return out
        return res

    def commit_prefill_chunk(
        self,
        req_id: int,
        z_chunks_by_layer: Sequence[torch.Tensor],
        t_chunks_by_layer: Sequence[torch.Tensor],
        *,
        eta_override: Optional[float] = None,
    ) -> int:
        """Commit one full `chunk_size` chunk across all TTT layers outside Prefill CG."""
        slot = self._requests[req_id]
        cid = self._materialize_private_copy(req_id)
        priv_entry = self._cow_slots[cid]
        for l in range(self.num_ttt_layers):
            z_c = z_chunks_by_layer[l].to(self.device, self.dtype)
            t_c = t_chunks_by_layer[l].to(self.device, self.dtype)
            d_raw, eta_eff = _compute_chunk_delta_and_eta(
                z_c, t_c, self.conv_w[l], self.proj_w[l], self.config, eta_override=eta_override
            )
            priv_entry.tensors[l].add_(eta_eff * d_raw)
            if self.init_norm is not None:
                self._refresh_cow_norm_scale(
                    priv_entry,
                    l,
                    self.w_down_0[l].float() + priv_entry.tensors[l],
                    self.init_norm,
                )
                if self.row_norm_scales is not None and priv_entry.row_norm_scale is not None:
                    self.row_norm_scales[l, slot].copy_(priv_entry.row_norm_scale[l])
        if req_id >= 0:
            self._cow_write_commits += 1
        return cid

    def stage_prefill_tail(
        self,
        req_id: int,
        z_tails_by_layer: Sequence[torch.Tensor],
        t_tails_by_layer: Sequence[torch.Tensor],
    ) -> int:
        """Stage partial `< chunk_size` prefill tail into `z_tail/t_tail` and update `chunk_pos`."""
        slot = self._requests[req_id]
        rem = int(z_tails_by_layer[0].shape[0]) if z_tails_by_layer else 0
        if rem > 0:
            for l in range(self.num_ttt_layers):
                self.z_tail[l, slot, :rem].copy_(z_tails_by_layer[l].to(self.device, self.dtype))
                if self.num_y_banks > 1 or l == 0:
                    self.t_tail[self._y_bank(l), slot, :rem].copy_(
                        t_tails_by_layer[l].to(self.device, self.dtype)
                    )
        self.chunk_pos[slot] = rem
        self.shadow_chunk_pos[slot] = rem
        return rem

    def prefill_single_layer(
        self,
        layer_idx: int,
        req_id: int,
        z_seq: torch.Tensor,
        t_seq: torch.Tensor,
        *,
        update_chunk_pos: bool = True,
        query_eta_scale: Optional[Sequence[float]] = None,
    ) -> torch.Tensor:
        slot = self._requests[req_id]
        C = self.chunk_size
        z_s = z_seq.to(self.device, self.dtype)
        t_s = t_seq.to(self.device, self.dtype)
        S = z_s.shape[0]
        num_full = S // C
        rem = S % C
        etas = query_eta_scale if query_eta_scale is not None else self._query_eta_scales.get(req_id)

        layer_outs: List[torch.Tensor] = []
        for c_idx in range(num_full):
            s0, s1 = c_idx * C, (c_idx + 1) * C
            z_c = z_s[s0:s1]
            t_c = t_s[s0:s1]
            layer_outs.append(self._readout_cid(layer_idx, self._req_cow_id[req_id], z_c))
            cid = self._materialize_private_copy(req_id)
            eta_ov = float(etas[c_idx]) if (etas is not None and c_idx < len(etas)) else None
            d_raw, eta_eff = _compute_chunk_delta_and_eta(
                z_c, t_c, self.conv_w[layer_idx], self.proj_w[layer_idx], self.config, eta_override=eta_ov
            )
            priv_entry = self._cow_slots[cid]
            priv_entry.tensors[layer_idx].add_(eta_eff * d_raw)
            if self.init_norm is not None:
                self._refresh_cow_norm_scale(
                    priv_entry,
                    layer_idx,
                    self.w_down_0[layer_idx].float() + priv_entry.tensors[layer_idx],
                    self.init_norm,
                )
                if self.row_norm_scales is not None and priv_entry.row_norm_scale is not None:
                    self.row_norm_scales[layer_idx, slot].copy_(priv_entry.row_norm_scale[layer_idx])

        if rem > 0:
            z_tail = z_s[num_full * C :]
            t_tail = t_s[num_full * C :]
            layer_outs.append(self._readout_cid(layer_idx, self._req_cow_id[req_id], z_tail))
            self.z_tail[layer_idx, slot, :rem].copy_(z_tail)
            if self.num_y_banks > 1 or layer_idx == 0:
                self.t_tail[self._y_bank(layer_idx), slot, :rem].copy_(t_tail)

        if update_chunk_pos:
            self.chunk_pos[slot] = rem
            self.shadow_chunk_pos[slot] = rem
            if num_full > 0 and req_id >= 0:
                self._cow_write_commits += num_full
        return torch.cat(layer_outs, dim=0) if layer_outs else z_s.new_empty((0, self.config.d_model))

    def prefill_chunks(
        self,
        req_id: int,
        z_by_layer: Sequence[torch.Tensor],
        t_by_layer: Sequence[torch.Tensor],
        *,
        query_eta_scale: Optional[Sequence[float]] = None,
    ) -> List[torch.Tensor]:
        return [
            self.prefill_single_layer(
                l, req_id, z_by_layer[l], t_by_layer[l],
                update_chunk_pos=(l == self.num_ttt_layers - 1),
                query_eta_scale=query_eta_scale,
            )
            for l in range(self.num_ttt_layers)
        ]

    def decode_layer_step(
        self,
        layer_idx: int,
        z_batch: torch.Tensor,
        t_batch: torch.Tensor,
        slot_ids: torch.Tensor,
        *,
        cow_groups: Optional[Sequence[Tuple[int, Optional[torch.Tensor]]]] = None,
        single_cid: Optional[int] = None,
        use_ptr_table: Optional[bool] = None,
        force_pytorch: bool = False,
        **kwargs: Any,
    ) -> torch.Tensor:
        """CUDA-Graph-safe shared `W_0` + single-delta cuBLAS or NULL-safe `cow_ptrs` FP32 Triton readout."""
        slots_l = slot_ids.to(torch.long)
        base_out = torch.matmul(z_batch, self.w_down_0[layer_idx].T).float()

        resolved_single_cid: Optional[int] = single_cid
        if resolved_single_cid is None and cow_groups is not None and len(cow_groups) == 1 and cow_groups[0][1] is None:
            resolved_single_cid = cow_groups[0][0]

        if resolved_single_cid is not None and use_ptr_table is not True:
            cid = resolved_single_cid
            entry = self._cow_slots[cid]
            if entry.is_shared_anchor:
                self._shared_anchor_reads += int(z_batch.shape[0])
            if cid == 0:
                out_f32 = base_out
            else:
                out_f32 = base_out + torch.matmul(z_batch.float(), entry.tensors[layer_idx].T)
                if entry.row_norm_scale is not None:
                    out_f32 = out_f32 * entry.row_norm_scale[layer_idx]
        elif cow_groups is not None and use_ptr_table is not True:
            out_f32 = base_out.clone()
            for cid, idx_t in cow_groups:
                if cid == 0:
                    continue
                entry = self._cow_slots[cid]
                if idx_t is None:
                    sub_out = base_out + torch.matmul(z_batch.float(), entry.tensors[layer_idx].T)
                    if entry.row_norm_scale is not None:
                        sub_out = sub_out * entry.row_norm_scale[layer_idx]
                    out_f32.copy_(sub_out)
                else:
                    z_sub = z_batch.index_select(0, idx_t).float()
                    sub_out = base_out.index_select(0, idx_t) + torch.matmul(
                        z_sub, entry.tensors[layer_idx].T
                    )
                    if entry.row_norm_scale is not None:
                        sub_out = sub_out * entry.row_norm_scale[layer_idx]
                    out_f32.index_copy_(0, idx_t, sub_out)
        else:
            # Batched NULL-safe pointer-table FP32 GEMV readout (ZERO `.tolist()` host syncs!)
            self._ptr_table_reads += 1
            if TRITON_AVAILABLE and not force_pytorch and z_batch.is_cuda:
                self._used_triton_ptr = True
            delta_out = paged_primal_fp32_ptr_readout(
                z=z_batch,
                ptrs_layer=self.cow_ptrs[layer_idx],
                slot_ids=slot_ids,
                d_model=self.config.d_model,
                out=self._ptr_out_buf,
                fallback_tensors=self._cow_tensor_refs[layer_idx],
                out_dtype=torch.float32,
                force_pytorch=force_pytorch,
            )
            out_f32 = base_out + delta_out
            if self.row_norm_scales is not None:
                out_f32 = out_f32 * self.row_norm_scales[layer_idx].index_select(0, slots_l)

        pos = self.chunk_pos.index_select(0, slots_l).to(torch.long)
        self.z_tail[layer_idx, slots_l, pos] = z_batch
        if self.num_y_banks > 1 or layer_idx == 0:
            self.t_tail[self._y_bank(layer_idx), slots_l, pos] = t_batch
        return out_f32.to(z_batch.dtype)

    def commit_slot_from_tail(self, req_id: int) -> int:
        """Commit full chunk staged in `z_tail/t_tail` for `req_id` (CoW on refcount > 1)."""
        slot = self._requests[req_id]
        cid = self._materialize_private_copy(req_id)
        priv_entry = self._cow_slots[cid]
        for l in range(self.num_ttt_layers):
            d_raw, eta_eff = _compute_chunk_delta_and_eta(
                self.z_tail[l, slot],
                self.t_tail[self._y_bank(l), slot],
                self.conv_w[l],
                self.proj_w[l],
                self.config,
            )
            priv_entry.tensors[l].add_(eta_eff * d_raw)
            if self.init_norm is not None:
                self._refresh_cow_norm_scale(
                    priv_entry,
                    l,
                    self.w_down_0[l].float() + priv_entry.tensors[l],
                    self.init_norm,
                )
                if self.row_norm_scales is not None and priv_entry.row_norm_scale is not None:
                    self.row_norm_scales[l, slot].copy_(priv_entry.row_norm_scale[l])
        self._write_commits += 1
        self._cow_write_commits += 1
        return cid

    def advance_shadow_and_commit_ready(self, active_req_ids: Sequence[int]) -> int:
        """Zero-GPU-sync post-CG step finisher: advance CPU shadow `chunk_pos` & commit boundaries."""
        committed = 0
        c_last = self.chunk_size - 1
        for rid in active_req_ids:
            slot = self._requests.get(rid)
            if slot is None or slot == self.pad_slot:
                continue
            self._decode_steps += 1
            if self.shadow_chunk_pos[slot] >= c_last:
                self.shadow_chunk_pos[slot] = 0
                self.commit_slot_from_tail(rid)
                committed += 1
            else:
                self.shadow_chunk_pos[slot] += 1
        self.poll_deferred_frees()
        return committed

    def finish_decode_step(self, slot_ids: torch.Tensor, *, in_cuda_graph: bool = False) -> int:
        slots_l = slot_ids.to(torch.long)
        pos = self.chunk_pos.index_select(0, slots_l)
        is_pad = slots_l == self.pad_slot
        is_boundary = (pos == (self.chunk_size - 1)) & (~is_pad)
        new_pos = torch.where(is_boundary | is_pad, torch.zeros_like(pos), pos + 1)
        self.chunk_pos[slots_l] = new_pos
        if in_cuda_graph:
            return 0
        slots_list = slots_l.tolist()
        for si in slots_list:
            if si == self.pad_slot or si not in self._slot_to_req:
                continue
            self._decode_steps += 1
            if self.shadow_chunk_pos[si] >= self.chunk_size - 1:
                self.shadow_chunk_pos[si] = 0
            else:
                self.shadow_chunk_pos[si] += 1
        ready_indices = torch.nonzero(is_boundary, as_tuple=False).flatten().tolist()
        committed = 0
        for i in ready_indices:
            slot = int(slots_list[i])
            if slot == self.pad_slot:
                continue
            rid = self._slot_to_req.get(slot)
            if rid is None:
                continue
            self.commit_slot_from_tail(rid)
            self.shadow_chunk_pos[slot] = 0
            committed += 1
        self.poll_deferred_frees()
        return committed

    def decode_step(
        self,
        req_ids: Sequence[int],
        z_by_layer: Sequence[torch.Tensor],
        t_by_layer: Sequence[torch.Tensor],
        *,
        force_pytorch: bool = False,
    ) -> List[torch.Tensor]:
        slots = [self._requests[r] for r in req_ids]
        slot_ids = torch.tensor(slots, device=self.device, dtype=torch.int32)
        single_cid = self.get_single_shared_cid(slots)
        if single_cid is None:
            for r in req_ids:
                cid = self._req_cow_id[r]
                if self._cow_slots[cid].is_shared_anchor:
                    self._shared_anchor_reads += self.num_ttt_layers
        outs = [
            self.decode_layer_step(
                l,
                z_by_layer[l].to(self.device, self.dtype),
                t_by_layer[l].to(self.device, self.dtype),
                slot_ids,
                single_cid=single_cid,
                force_pytorch=force_pytorch,
            )
            for l in range(self.num_ttt_layers)
        ]
        self.finish_decode_step(slot_ids, in_cuda_graph=False)
        return outs

    def fork_request(self, src_id: int, dst_id: int) -> int:
        src_slot = self._requests[src_id]
        src_cid = self._req_cow_id[src_id]
        dst_slot = self.register_request(dst_id, anchor_id=src_cid)
        pos = int(self.chunk_pos[src_slot].item())
        self.chunk_pos[dst_slot] = pos
        self.shadow_chunk_pos[dst_slot] = pos
        if pos > 0:
            self.z_tail[:, dst_slot, :pos].copy_(self.z_tail[:, src_slot, :pos])
            self.t_tail[:, dst_slot, :pos].copy_(self.t_tail[:, src_slot, :pos])
        self._forks += 1
        return dst_slot

    def snapshot_request(self, req_id: int) -> None:
        """True O(1) refcounted snapshot (0 B fast-weight clone; saves tail slice only)."""
        if req_id in self._snapshots:
            self.release_snapshot(req_id)
        slot = self._requests[req_id]
        snap_cid = self._req_cow_id[req_id]
        self._acquire_cow(snap_cid)
        pos = int(self.chunk_pos[slot].item())
        if pos > 0:
            z_slice = self.z_tail[:, slot, :pos].clone()
            t_slice = self.t_tail[:, slot, :pos].clone()
        else:
            z_slice = None
            t_slice = None
        self._snapshots[req_id] = _CoWSnapshot(
            cid=snap_cid,
            chunk_pos=pos,
            z_tail_slice=z_slice,
            t_tail_slice=t_slice,
        )
        self._update_snapshot_bytes_peak()

    def release_snapshot(self, req_id: int) -> bool:
        """Release a stored snapshot and decrement its pinned slot refcount."""
        snap = self._snapshots.pop(req_id, None)
        if snap is None:
            return False
        self._release_cow(snap.cid)
        self._update_snapshot_bytes_peak()
        return True

    def rollback_request(self, req_id: int) -> None:
        """O(1) refcounted rollback: switches back to `snap.cid`, restores tail & `cow_ptrs`."""
        slot = self._requests[req_id]
        snap = self._snapshots.get(req_id)
        if snap is None:
            raise KeyError(f"No snapshot stored for req_id={req_id}")
        cur_cid = self._req_cow_id[req_id]
        if cur_cid != snap.cid:
            self._acquire_cow(snap.cid)
            self._req_cow_id[req_id] = snap.cid
            self._sync_slot_ptrs(slot, snap.cid)
            self._release_cow(cur_cid)
        else:
            self._sync_slot_ptrs(slot, snap.cid)
        self.chunk_pos[slot] = snap.chunk_pos
        self.shadow_chunk_pos[slot] = snap.chunk_pos
        if snap.chunk_pos > 0 and snap.z_tail_slice is not None and snap.t_tail_slice is not None:
            self.z_tail[:, slot, : snap.chunk_pos].copy_(snap.z_tail_slice)
            self.t_tail[:, slot, : snap.chunk_pos].copy_(snap.t_tail_slice)
        self._rollbacks += 1
        self._update_snapshot_bytes_peak()
        self.poll_deferred_frees()

    def free_request(self, req_id: int) -> None:
        self.release_snapshot(req_id)
        slot = self._requests.pop(req_id, None)
        cid = self._req_cow_id.pop(req_id, None)
        self._query_eta_scales.pop(req_id, None)
        if slot is not None:
            self._slot_to_req.pop(slot, None)
            self.chunk_pos[slot] = 0
            self.shadow_chunk_pos[slot] = 0
            self._sync_slot_ptrs(slot, None)
            self._free_slots.append(slot)
        if cid is not None:
            self._release_cow(cid)
        self._update_snapshot_bytes_peak()
        self.poll_deferred_frees()

    def reset_serving_state(self, *, keep_shared_anchors: bool = False) -> None:
        """Full serving reset: flush deferred frees, clear requests/snapshots/slots, zero pad_slot."""
        self.poll_deferred_frees(force_sync=True)
        self._snapshots.clear()
        self._requests.clear()
        self._slot_to_req.clear()
        self._req_cow_id.clear()
        self._query_eta_scales.clear()
        if keep_shared_anchors:
            to_drop = [cid for cid, e in self._cow_slots.items() if cid != 0 and not e.is_shared_anchor]
            for cid in to_drop:
                self._cow_slots.pop(cid, None)
            for e in self._cow_slots.values():
                e.refcount = 1
        else:
            anchor0 = self._cow_slots[0]
            anchor0.refcount = 1
            self._cow_slots = {0: anchor0}
            self._prefix_index = {(): 0}
            self._next_cow_id = 1
        self._free_slots = list(range(self.max_batch - 1, -1, -1))
        self.chunk_pos.zero_()
        self.shadow_chunk_pos = [0] * self.max_slots
        self.cow_ptrs.zero_()
        self._cow_tensor_refs = [[None] * self.max_slots for _ in range(self.num_ttt_layers)]
        self.z_tail.zero_()
        self.t_tail.zero_()
        if self.row_norm_scales is not None:
            self.row_norm_scales.fill_(1.0)
        self._decode_steps = 0
        self._write_commits = 0
        self._cow_write_commits = 0
        self._cow_copies = 0
        self._shared_anchor_reads = 0
        self._ptr_table_reads = 0
        self._forks = 0
        self._rollbacks = 0
        self._cow_snapshot_bytes_peak = 0
        self._lru_evictions = 0

    @property
    def cow_materialized_slots(self) -> int:
        return sum(1 for cid, e in self._cow_slots.items() if cid != 0 and not e.is_shared_anchor)

    @property
    def cow_write_commits(self) -> int:
        return self._cow_write_commits

    @property
    def cow_snapshot_bytes_peak(self) -> int:
        return self._cow_snapshot_bytes_peak

    def memory_bytes(self) -> int:
        cow_bytes = sum(
            t.numel() * t.element_size()
            for cid, e in self._cow_slots.items()
            if cid != 0
            for t in e.tensors
        )
        bufs: List[torch.Tensor] = [
            self.z_tail,
            self.t_tail,
            self.chunk_pos,
            self.cow_ptrs,
            self._ptr_out_buf,
        ]
        if self.row_norm_scales is not None:
            bufs.append(self.row_norm_scales)
        tail_bytes = sum(t.numel() * t.element_size() for t in bufs)
        snap_tail_bytes = sum(
            (s.z_tail_slice.numel() * s.z_tail_slice.element_size() if s.z_tail_slice is not None else 0)
            + (s.t_tail_slice.numel() * s.t_tail_slice.element_size() if s.t_tail_slice is not None else 0)
            for s in self._snapshots.values()
        )
        return cow_bytes + tail_bytes + snap_tail_bytes

    def get_telemetry(self) -> Dict[str, Any]:
        return {
            "baseline": "cow_pllm_fp32",
            "actual_execution_path": (
                "triton_cow_ptr_fp32_primal" if self._used_triton_ptr else "cow_ptr_fp32_primal"
            ),
            "decode_steps": self._decode_steps,
            "write_commits": self._write_commits,
            "cow_write_commits": self._cow_write_commits,
            "cow_copies": self._cow_copies,
            "cow_snapshot_bytes_peak": self._cow_snapshot_bytes_peak,
            "cow_snapshot_bytes_current": self.cow_snapshot_bytes_current(),
            "shared_anchor_reads": self._shared_anchor_reads,
            "ptr_table_reads": self._ptr_table_reads,
            "ptr_table_bytes": int(self.cow_ptrs.numel() * self.cow_ptrs.element_size()),
            "cow_materialized_slots": self.cow_materialized_slots,
            "shared_anchors": sum(1 for cid, e in self._cow_slots.items() if cid != 0 and e.is_shared_anchor),
            "active_snapshots": len(self._snapshots),
            "deferred_free_pending": len(self._deferred_frees),
            "forks": self._forks,
            "rollbacks": self._rollbacks,
            "lru_evictions": self._lru_evictions,
            "state_bytes": self.memory_bytes(),
        }
