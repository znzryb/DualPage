"""Exact sequential reference implementation of ByteDance-Seed In-Place TTT.

Matches verified upstream math from:
- ByteDance-Seed/In-Place-TTT (inference_model/hf_qwen3/modeling_qwen3.py)
- LinesHogan/pLLM (pllm/workloads/inplace_ttt.py)
- zhongweixie/inplace-ttt-qwen3-4b-64k-ttt/config.json

Provides both:
- `fp32_oracle`: exact FP32 fast-weight accumulation (ground-truth oracle, immune
  to BF16 mantissa swamping under Track T2 1e-5 norm clipping).
- `bf16_official`: faithful official BF16 in-place accumulation (reproduces the
  99% mantissa swamping documented in pLLM under Track T2).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

from .config import DualPageConfig


def intra_chunk_conv1d(t_chunk: torch.Tensor, conv_w: torch.Tensor) -> torch.Tensor:
    """Strictly intra-chunk 5-tap depthwise Conv1D (zero-padded at both ends).

    Args:
        t_chunk: `[C, d_model]` or `[B, C, d_model]`.
        conv_w: `[d_model, 1, 5]`.

    Returns:
        Tensor with the exact same shape and dtype as `t_chunk`.
    """
    squeeze = False
    if t_chunk.ndim == 2:
        t_in = t_chunk.unsqueeze(0)
        squeeze = True
    elif t_chunk.ndim == 3:
        t_in = t_chunk
    else:
        raise ValueError(f"Expected 2D or 3D t_chunk, got shape {tuple(t_chunk.shape)}")

    d_model = t_in.shape[-1]
    if conv_w.shape != (d_model, 1, 5):
        raise ValueError(
            f"Expected conv_w shape ({d_model}, 1, 5), got {tuple(conv_w.shape)}"
        )

    # [B, C, D] -> [B, D, C]
    x = t_in.transpose(1, 2).contiguous()
    w = conv_w.to(device=x.device, dtype=x.dtype)
    out = F.conv1d(x, w, bias=None, stride=1, padding=2, groups=d_model)
    out = out.transpose(1, 2).contiguous()
    return out.squeeze(0) if squeeze else out


def compute_chunk_frobenius_norm_dual(
    v_chunk: torch.Tensor,
    z_chunk: torch.Tensor,
) -> torch.Tensor:
    """Exact Frobenius norm ||v^T @ z||_F in FP32 without materializing [d_model, d_ff].

    Uses the exact trace identity:
        ||V^T Z||_F^2 = tr((V^T Z)^T (V^T Z)) = tr((V V^T) (Z Z^T))
                      = sum_{i,j} (V V^T)_{ij} (Z Z^T)_{ij}

    Args:
        v_chunk: `[C, d_model]` (already projected `t_conv @ proj_w`).
        z_chunk: `[C, d_ff]`.

    Returns:
        Scalar FP32 tensor containing exact ||V^T Z||_F.
    """
    v_f = v_chunk.float()
    z_f = z_chunk.float()
    gram_v = v_f @ v_f.T  # [C, C]
    gram_z = z_f @ z_f.T  # [C, C]
    norm_sq = torch.clamp((gram_v * gram_z).sum(), min=0.0)
    return torch.sqrt(norm_sq)


def compute_chunk_eta_eff(
    v_chunk: torch.Tensor,
    z_chunk: torch.Tensor,
    ttt_lr: float,
    track: str = "T1",
    clip_norm: float = 1e-5,
    delta_raw_fp32: Optional[torch.Tensor] = None,
) -> float:
    """Compute effective chunk learning rate eta_eff for Track T1 or Track T2.

    Track T1 (official checkpoint default): eta_eff = ttt_lr.
    Track T2 (paper Alg. 1): eta_eff = ttt_lr * min(1.0, clip_norm / max(norm, clip_norm)).
    """
    if track == "T1":
        return float(ttt_lr)
    if track != "T2":
        raise ValueError(f"Unknown track {track!r}; expected 'T1' or 'T2'")

    if delta_raw_fp32 is not None:
        norm = float(torch.linalg.norm(delta_raw_fp32.float()).item())
    else:
        norm = float(compute_chunk_frobenius_norm_dual(v_chunk, z_chunk).item())

    denom = max(norm, float(clip_norm))
    scale = min(1.0, float(clip_norm) / denom) if denom > 0.0 else 1.0
    return float(ttt_lr) * scale


@dataclass
class _SeqRequestState:
    """Mutable per-request state for OfficialSequentialTTTReference."""

    w_down: torch.Tensor  # [d_model, d_ff] in FP32 (oracle) or BF16 (official)
    z_buf: List[torch.Tensor]  # buffered tokens in current partial chunk, each [d_ff]
    t_buf: List[torch.Tensor]  # buffered targets in current partial chunk, each [d_model]
    committed_chunks: int = 0
    total_tokens: int = 0
    eta_history: List[float] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.eta_history is None:
            self.eta_history = []


class OfficialSequentialTTTReference:
    """Faithful sequential reference of a single In-Place TTT layer.

    Enforces the exact chunk-updated, read-old-within-chunk visibility rule:
    tokens at intra-chunk position `0..C-1` read weights updated by strictly
    earlier completed chunks `0..k-1`; completing token `C-1` commits chunk `k`
    so token `0` of chunk `k+1` reads the updated weights.
    """

    def __init__(
        self,
        w_down_0: torch.Tensor,
        conv_w: torch.Tensor,
        proj_w: Optional[torch.Tensor],
        config: DualPageConfig,
        mode: str = "fp32_oracle",
    ) -> None:
        if mode not in ("fp32_oracle", "bf16_official"):
            raise ValueError(f"mode must be 'fp32_oracle' or 'bf16_official', got {mode!r}")
        self.config = config
        self.mode = mode
        self.device = w_down_0.device
        self.dtype = w_down_0.dtype

        self.w_down_0 = w_down_0.detach().clone()
        self.conv_w = conv_w.detach().clone()
        self.proj_w = proj_w.detach().clone() if (proj_w is not None and config.ttt_proj) else None

        self._states: dict[int, _SeqRequestState] = {}

    def reset(self) -> None:
        self._states.clear()

    def register_request(self, req_id: int) -> None:
        w_init = (
            self.w_down_0.float().clone()
            if self.mode == "fp32_oracle"
            else self.w_down_0.to(torch.bfloat16).clone()
        )
        self._states[req_id] = _SeqRequestState(w_down=w_init, z_buf=[], t_buf=[])

    def has_request(self, req_id: int) -> bool:
        return req_id in self._states

    def free_request(self, req_id: int) -> None:
        self._states.pop(req_id, None)

    def get_state(self, req_id: int) -> _SeqRequestState:
        if req_id not in self._states:
            self.register_request(req_id)
        return self._states[req_id]

    def get_weight(self, req_id: int) -> torch.Tensor:
        return self.get_state(req_id).w_down

    def get_delta_fp32(self, req_id: int) -> torch.Tensor:
        st = self.get_state(req_id)
        return st.w_down.float() - self.w_down_0.float()

    def _project_target(self, t_conv: torch.Tensor) -> torch.Tensor:
        """Apply target projection without transpose: v = t_conv @ proj_w."""
        if self.proj_w is None:
            return t_conv
        # Exact upstream convention: contract("c h, c d, d e -> e h", h, t, proj.weight)
        # i.e. v = t_conv @ proj_w (NO transpose on proj_w).
        return (t_conv.float() @ self.proj_w.float()).to(t_conv.dtype)

    def _commit_chunk(
        self,
        st: _SeqRequestState,
        z_chunk: torch.Tensor,
        t_chunk: torch.Tensor,
    ) -> float:
        """Commit one completed chunk [C, d_ff], [C, d_model] into st.w_down."""
        t_conv = intra_chunk_conv1d(t_chunk, self.conv_w)
        v_chunk = self._project_target(t_conv)

        # Unscaled chunk delta: v^T @ z of shape [d_model, d_ff]
        delta_raw_fp32 = v_chunk.float().T @ z_chunk.float()
        eta_eff = compute_chunk_eta_eff(
            v_chunk=v_chunk,
            z_chunk=z_chunk,
            ttt_lr=self.config.ttt_lr,
            track=self.config.track,
            clip_norm=self.config.clip_norm,
            delta_raw_fp32=delta_raw_fp32,
        )
        scaled_delta_fp32 = eta_eff * delta_raw_fp32

        if self.mode == "fp32_oracle":
            st.w_down = st.w_down + scaled_delta_fp32
        else:
            # Official BF16 in-place update: W_down_bf16 += delta_bf16
            st.w_down = (st.w_down + scaled_delta_fp32.to(torch.bfloat16)).to(torch.bfloat16)

        st.committed_chunks += 1
        st.eta_history.append(eta_eff)
        return eta_eff

    def _readout(self, st: _SeqRequestState, z: torch.Tensor) -> torch.Tensor:
        """Compute o = z @ W_down^T with current weight."""
        if self.mode == "fp32_oracle":
            return (z.float() @ st.w_down.T).to(z.dtype)
        return (z.to(torch.bfloat16) @ st.w_down.to(torch.bfloat16).T).to(z.dtype)

    def forward_sequence(
        self,
        z_seq: torch.Tensor,
        t_seq: torch.Tensor,
        req_id: int = 0,
    ) -> torch.Tensor:
        """Process a contiguous sequence (prefill or multi-token continuation).

        Args:
            z_seq: `[S, d_ff]` SwiGLU intermediate activations.
            t_seq: `[S, d_model]` targets (`x` for hidden_states, `input_embeds` for input_embed).
            req_id: request identifier.

        Returns:
            `[S, d_model]` MLP down-projection outputs.
        """
        if z_seq.ndim != 2 or t_seq.ndim != 2:
            raise ValueError(
                f"Expected 2D tensors [S, D], got z={tuple(z_seq.shape)}, t={tuple(t_seq.shape)}"
            )
        if z_seq.shape[0] != t_seq.shape[0]:
            raise ValueError(
                f"Sequence length mismatch: z={z_seq.shape[0]}, t={t_seq.shape[0]}"
            )

        st = self.get_state(req_id)
        C = self.config.chunk_size
        S = z_seq.shape[0]
        outputs: List[torch.Tensor] = []

        idx = 0
        # First finish any existing partial chunk if present
        if len(st.z_buf) > 0 and S > 0:
            need = C - len(st.z_buf)
            take = min(need, S)
            z_part = z_seq[idx : idx + take]
            t_part = t_seq[idx : idx + take]
            outputs.append(self._readout(st, z_part))
            for k in range(take):
                st.z_buf.append(z_part[k].detach())
                st.t_buf.append(t_part[k].detach())
            st.total_tokens += take
            idx += take
            if len(st.z_buf) == C:
                z_chunk = torch.stack(st.z_buf, dim=0)
                t_chunk = torch.stack(st.t_buf, dim=0)
                self._commit_chunk(st, z_chunk, t_chunk)
                st.z_buf.clear()
                st.t_buf.clear()

        # Process full aligned chunks directly
        while idx + C <= S:
            z_chunk = z_seq[idx : idx + C]
            t_chunk = t_seq[idx : idx + C]
            outputs.append(self._readout(st, z_chunk))
            self._commit_chunk(st, z_chunk, t_chunk)
            st.total_tokens += C
            idx += C

        # Process remaining partial chunk tail (read-old, buffer without commit)
        if idx < S:
            z_tail = z_seq[idx:S]
            t_tail = t_seq[idx:S]
            outputs.append(self._readout(st, z_tail))
            for k in range(S - idx):
                st.z_buf.append(z_tail[k].detach())
                st.t_buf.append(t_tail[k].detach())
            st.total_tokens += S - idx

        return torch.cat(outputs, dim=0) if outputs else z_seq.new_empty((0, self.config.d_model))

    def decode_step(
        self,
        z_tok: torch.Tensor,
        t_tok: torch.Tensor,
        req_id: int = 0,
    ) -> torch.Tensor:
        """Single-token decode step for one request.

        Args:
            z_tok: `[d_ff]` or `[1, d_ff]`.
            t_tok: `[d_model]` or `[1, d_model]`.
            req_id: request identifier.

        Returns:
            Output tensor matching `t_tok` rank (`[d_model]` or `[1, d_model]`).
        """
        squeeze = z_tok.ndim == 1
        z_2d = z_tok.unsqueeze(0) if squeeze else z_tok
        t_2d = t_tok.unsqueeze(0) if t_tok.ndim == 1 else t_tok
        out = self.forward_sequence(z_2d, t_2d, req_id=req_id)
        return out.squeeze(0) if squeeze else out

    def decode_batch(
        self,
        z_batch: torch.Tensor,
        t_batch: torch.Tensor,
        req_ids: List[int],
    ) -> torch.Tensor:
        """Single-token decode step for a batch of requests `[B, d_ff]`, `[B, d_model]`."""
        outs = [
            self.decode_step(z_batch[i], t_batch[i], req_id=req_ids[i])
            for i in range(len(req_ids))
        ]
        return torch.stack(outs, dim=0)

    def fork_request(self, src_id: int, dst_id: int) -> None:
        """Deep-copy state for ground-truth tree fork comparison."""
        src = self.get_state(src_id)
        self._states[dst_id] = _SeqRequestState(
            w_down=src.w_down.clone(),
            z_buf=[x.clone() for x in src.z_buf],
            t_buf=[x.clone() for x in src.t_buf],
            committed_chunks=src.committed_chunks,
            total_tokens=src.total_tokens,
            eta_history=list(src.eta_history),
        )
