"""Exact Dual-form TTT-NTP (EMNLP 2026 Findings, yancyou/TTT-NTP) support for DualPage.

Implements exact Dual identities matching `yancyou/TTT-NTP/inference_model/hf_llama3/modeling_llama.py`:
1. `dual_specnorm_sigma`: 5-iteration power iteration for the spectral norm
   `||V^T @ Z||_2` WITHOUT materializing `[d_model, d_ff]`.
2. `dual_update_row_norm_sq`: exact FP32 row-wise squared-norm recurrence
   `||W_new, e||_2^2` WITHOUT materializing `[d_model, d_ff]`.
3. `TTTNTPSequentialReference`: faithful dense reference mirroring upstream `LlamaMLP`
   (`ttt_conv=False`, `ttt_predict_mode="next"`, `ttt_inner_opt="specnorm"`, `ttt_norm_preserve=True`).
4. `TTTNTPDualPageManager`: DualPage state manager with zero `[d_model, d_ff]`
   materialization during Dual decode/commit and exact row-wise norm preservation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .config import DualPageConfig
from .kernels.flash_dual_ttt import (
    TRITON_AVAILABLE,
    advance_chunk_pointers,
    flash_dual_ttt,
    next_token_stage_update,
    paged_anchor_bf16_readout,
    paged_primal_fp32_readout,
    recommended_split_t,
)
from .manager import DualPagePool, RadixAnchorPool


def dual_specnorm_sigma(
    z_chunk: torch.Tensor,
    v_chunk: torch.Tensor,
    num_iters: int = 5,
    *,
    eps: float = 1e-8,
    min_sigma: float = 1e-6,
) -> float:
    """Exact Dual-form spectral norm power iteration for `g32 = v_chunk.T @ z_chunk`.

    Mirrors `yancyou/TTT-NTP/inference_model/hf_llama3/modeling_llama.py:240-247`
    without ever materializing the `[d_model, d_ff]` matrix:
        v0 = normalize(g32.mean(dim=0)) = normalize(v_chunk.mean(dim=1) @ z_chunk)
        for _ in range(num_iters):
            u = normalize(V^T (Z v))
            v = normalize(Z^T (V u))
        sigma = max(1e-6, (V u) . (Z v))
    """
    z_f = z_chunk.float()
    v_f = v_chunk.float()
    if z_f.shape[0] == 0 or v_f.shape[0] == 0:
        return float(min_sigma)

    # g32.mean(dim=-2) == (V^T @ Z).mean(dim=0) == v_f.mean(dim=1) @ z_f of shape [d_ff]
    v_mean_z = v_f.mean(dim=1) @ z_f
    vec_v = F.normalize(v_mean_z, dim=0, eps=eps)
    vec_u = v_f.new_zeros((v_f.shape[1],))
    for _ in range(max(1, int(num_iters))):
        u_raw = v_f.T @ (z_f @ vec_v)
        vec_u = F.normalize(u_raw, dim=0, eps=eps)
        v_raw = z_f.T @ (v_f @ vec_u)
        vec_v = F.normalize(v_raw, dim=0, eps=eps)

    sigma = ((v_f @ vec_u) * (z_f @ vec_v)).sum().clamp_min(min_sigma)
    return float(sigma.item())


def dense_specnorm_sigma(
    g_fp32: torch.Tensor,
    num_iters: int = 5,
    *,
    eps: float = 1e-8,
    min_sigma: float = 1e-6,
) -> float:
    """Faithful dense reference matching upstream `modeling_llama.py:241-247`."""
    g32 = g_fp32.float()
    v = F.normalize(g32.mean(dim=-2, keepdim=True).transpose(-2, -1), dim=-2, eps=eps)
    u = g32.new_zeros((g32.shape[0], 1))
    for _ in range(max(1, int(num_iters))):
        u = F.normalize(g32 @ v, dim=-2, eps=eps)
        v = F.normalize(g32.transpose(-2, -1) @ u, dim=-2, eps=eps)
    sigma = (u.transpose(-2, -1) @ g32 @ v).clamp_min(min_sigma)
    return float(sigma.item())


def dual_update_row_norm_sq(
    old_norm_sq: torch.Tensor,
    z_chunk: torch.Tensor,
    v_chunk: torch.Tensor,
    y_unscaled: torch.Tensor,
    eta_eff: float,
    *,
    gram_z: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact FP32 Dual identity updating `||W_new, e||_2^2` without materializing `[d_model, d_ff]`.

    For `W_new = W_old + eta_eff * (V^T @ Z)` and `y_unscaled = Z @ W_old^T`:
        ||W_new, e||_2^2 = ||W_old, e||_2^2
                           + 2 * eta_eff * sum_t y_unscaled[t, e] * V[t, e]
                           + eta_eff^2 * sum_t V[t, e] * ((Z @ Z^T) @ V)[t, e]

    Args:
        old_norm_sq: `[d_model]` FP32 row squared norms of `W_old`.
        z_chunk: `[T, d_ff]` keys (`h[:-1]`).
        v_chunk: `[T, d_model]` projected next-position values (`t[1:] @ proj_w`).
        y_unscaled: `[T, d_model]` unscaled outputs `z_chunk @ W_old.T`.
        eta_eff: effective scalar learning rate (`ttt_lr / sigma` for `specnorm`).
        gram_z: optional precomputed FP32 Gram matrix `z_chunk @ z_chunk.T` (`[T, T]`).

    Returns:
        `[d_model]` FP32 tensor with exact updated squared row norms (clamped `>= 0`).
    """
    old_f = old_norm_sq.float()
    z_f = z_chunk.float()
    v_f = v_chunk.float()
    y_f = y_unscaled.float()
    if z_f.shape[0] == 0:
        return old_f.clone()

    eta_f = float(eta_eff)
    g_z = z_f @ z_f.T if gram_z is None else gram_z.float()  # [T, T]
    quad = (v_f * (g_z @ v_f)).sum(dim=0)  # [d_model]
    cross = 2.0 * eta_f * (y_f * v_f).sum(dim=0)  # [d_model]
    return torch.clamp(old_f + cross + (eta_f * eta_f) * quad, min=0.0)


def _prepare_ridge_xy(
    z_seq: torch.Tensor,
    t_seq: torch.Tensor,
    proj_w: Optional[torch.Tensor],
    *,
    shift: int = 1,
    last_k: Optional[int] = None,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], int]:
    """Slice shifted `(Z_fit, V_fit)` pairs matching `inference_closed_form_patch.py`.

    Returns `(Z_fit [Tt, d_inter], V_fit [Tt, d_hidden], Tt)` in FP32, or `(None, None, 0)`
    when `T <= shift + 1` (upstream skip condition).
    """
    shift_i = int(shift)
    if shift_i < 0:
        raise ValueError(f"ridge_shift must be >= 0, got {shift_i}")
    if last_k is not None and int(last_k) <= 0:
        raise ValueError(f"ridge_last_k must be positive or None, got {last_k}")
    T = int(z_seq.shape[0])
    if T <= shift_i + 1:
        return None, None, 0

    z_f = z_seq.float()
    t_f = t_seq.float()
    # Upstream computes V_all = W_proj.T @ x[0].T, whose transpose is x[0] @ W_proj.
    v_all = (t_f @ proj_w.float()) if proj_w is not None else t_f
    if shift_i == 0:
        z_full = z_f
        v_full = v_all
    else:
        z_full = z_f[:-shift_i]
        v_full = v_all[shift_i:]

    if last_k is not None and z_full.shape[0] > int(last_k):
        k = int(last_k)
        z_fit = z_full[-k:]
        v_fit = v_full[-k:]
    else:
        z_fit = z_full
        v_fit = v_full
    return z_fit.contiguous(), v_fit.contiguous(), int(z_fit.shape[0])


def compute_closed_form_ridge_ref(
    w0: torch.Tensor,
    z_seq: torch.Tensor,
    t_seq: torch.Tensor,
    proj_w: Optional[torch.Tensor] = None,
    *,
    eta: float = 0.5,
    lam: float = 1.0,
    shift: int = 1,
    last_k: Optional[int] = None,
    per_layer_eta: bool = False,
    eta_target: float = 0.1,
    norm_preserve: bool = False,
    cast_to_input_dtype: bool = False,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Faithful dense reference matching `yancyou/TTT-NTP/inference_closed_form_patch.py`.

    Computes `W_new = W0 + eta_l * delta_W` with optional Frobenius-ratio capping
    (`per_layer_eta`, `eta_target`) and row-wise norm preservation (`norm_preserve`).
    Returns `(W_new, stats)`.
    """
    t0 = time.perf_counter()
    lam_f = float(lam)
    if lam_f < 0.0:
        raise ValueError(f"ridge_lam must be >= 0, got {lam_f}")
    w_f32 = w0.detach().float()
    d_hidden, d_inter = int(w_f32.shape[0]), int(w_f32.shape[1])

    z_fit, v_fit, tt = _prepare_ridge_xy(z_seq, t_seq, proj_w, shift=shift, last_k=last_k)
    if z_fit is None or v_fit is None or tt == 0:
        out_w = w0.detach().clone() if cast_to_input_dtype else w_f32.clone()
        return out_w, {
            "Tt": 0,
            "eta_used": 0.0,
            "raw_ratio": 0.0,
            "applied_ratio": 0.0,
            "res_norm": 0.0,
            "y_over_wx": 0.0,
            "branch": "skipped_short",
            "delta_alloc_bytes": 0,
            "solve_ms": (time.perf_counter() - t0) * 1000.0,
        }

    # Column-major layout matching upstream script exactly
    X = z_fit.T  # [d_inter, Tt]
    Y = v_fit.T  # [d_hidden, Tt]
    wx = w_f32 @ X  # [d_hidden, Tt]
    residual = Y - wx  # [d_hidden, Tt]

    if tt < d_inter:
        branch = "dual"
        G = X.T @ X
        G.diagonal().add_(lam_f)
        alpha = torch.linalg.solve(G, X.T)  # [Tt, d_inter]
        delta_w = residual @ alpha  # [d_hidden, d_inter]
    else:
        branch = "primal"
        G = X @ X.T
        G.diagonal().add_(lam_f)
        rhs = (residual @ X.T).T  # [d_inter, d_hidden]
        delta_w = torch.linalg.solve(G, rhs).T  # [d_hidden, d_inter]

    delta_alloc_bytes = int(delta_w.numel() * delta_w.element_size())
    raw_ratio = float(delta_w.norm().item()) / max(1e-9, float(w_f32.norm().item()))
    if per_layer_eta and raw_ratio > 0.0:
        eta_l = min(float(eta), float(eta_target) / raw_ratio)
    else:
        eta_l = float(eta)
    applied_ratio = eta_l * raw_ratio
    res_norm = float(residual.norm().item())
    y_over_wx = float(Y.norm().item()) / max(1e-9, float(wx.norm().item()))

    if cast_to_input_dtype:
        w_new = w0.detach().clone()
        w_new.add_((eta_l * delta_w).to(w_new.dtype))
        del delta_w
        if norm_preserve:
            init_norm = w_f32.norm(dim=-1, keepdim=True)
            w_tmp = w_new.float()
            cur_norm = w_tmp.norm(dim=-1, keepdim=True).clamp_min_(1e-5)
            w_tmp.div_(cur_norm).mul_(init_norm)
            w_new.copy_(w_tmp.to(w_new.dtype))
            del w_tmp
    else:
        init_norm = w_f32.norm(dim=-1, keepdim=True) if norm_preserve else None
        w_new = w_f32.clone() if w0.dtype == torch.float32 else w_f32
        w_new.add_(delta_w, alpha=eta_l)
        del delta_w
        if norm_preserve and init_norm is not None:
            cur_norm = w_new.norm(dim=-1, keepdim=True).clamp_min_(1e-5)
            w_new.div_(cur_norm).mul_(init_norm)

    return w_new, {
        "Tt": tt,
        "eta_used": float(eta_l),
        "raw_ratio": float(raw_ratio),
        "applied_ratio": float(applied_ratio),
        "res_norm": float(res_norm),
        "y_over_wx": float(y_over_wx),
        "branch": branch,
        "delta_alloc_bytes": delta_alloc_bytes,
        "solve_ms": (time.perf_counter() - t0) * 1000.0,
    }


def dual_closed_form_ridge_factors(
    w0: torch.Tensor,
    z_seq: torch.Tensor,
    t_seq: torch.Tensor,
    proj_w: Optional[torch.Tensor] = None,
    *,
    init_norm_sq: Optional[torch.Tensor] = None,
    eta: float = 0.5,
    lam: float = 1.0,
    shift: int = 1,
    last_k: Optional[int] = None,
    per_layer_eta: bool = True,
    eta_target: float = 0.1,
    norm_preserve: bool = True,
) -> Dict[str, Any]:
    """Algebraic DualPage closed-form ridge solver.

    When `Tt < d_inter` (dual branch), factorizes
        delta_W = R @ (G^-1 X^T) = Y_tilde^T @ Z
    with `Z = X^T` (`[Tt, d_inter]`), `G = Z @ Z^T + lam * I` (`[Tt, Tt]`),
    and `Y_tilde = solve(G, V_fit - Z @ W0^T)` (`[Tt, d_hidden]`).
    NEVER allocates a dense `[d_hidden, d_inter]` `delta_W` tensor:
    - Exact Frobenius norm: `||delta_W||_F^2 = tr(Y_tilde^T @ (Z Z^T) @ Y_tilde)`.
    - Exact row-wise norm update: reuses `dual_update_row_norm_sq(..., gram_z=K)`.

    When `Tt >= d_inter`, cleanly falls back to the primal solve and returns
    `delta_w_scaled` (`[d_hidden, d_inter]`, FP32) for anchor storage.
    """
    t0 = time.perf_counter()
    lam_f = float(lam)
    if lam_f < 0.0:
        raise ValueError(f"ridge_lam must be >= 0, got {lam_f}")
    w_f32 = w0.detach().float()
    d_hidden, d_inter = int(w_f32.shape[0]), int(w_f32.shape[1])
    base_norm_sq = (
        (w_f32 * w_f32).sum(dim=-1) if init_norm_sq is None else init_norm_sq.detach().float()
    )

    z_fit, v_fit, tt = _prepare_ridge_xy(z_seq, t_seq, proj_w, shift=shift, last_k=last_k)
    if z_fit is None or v_fit is None or tt == 0:
        return {
            "branch": "skipped_short",
            "Tt": 0,
            "z_factor": None,
            "y_tilde": None,
            "delta_w_scaled": None,
            "eta_used": 0.0,
            "raw_ratio": 0.0,
            "applied_ratio": 0.0,
            "res_norm": 0.0,
            "y_over_wx": 0.0,
            "row_norm_sq": base_norm_sq.clone(),
            "delta_alloc_bytes": 0,
            "solve_ms": (time.perf_counter() - t0) * 1000.0,
        }

    y_w0 = z_fit @ w_f32.T  # [Tt, d_hidden]
    r_t = v_fit - y_w0  # [Tt, d_hidden]
    w_norm = max(1e-9, float(w_f32.norm().item()))
    res_norm = float(r_t.norm().item())
    y_over_wx = float(v_fit.norm().item()) / max(1e-9, float(y_w0.norm().item()))

    if tt < d_inter:
        # Zero dense [d_hidden, d_inter] materialization!
        gram_z = z_fit @ z_fit.T  # [Tt, Tt]
        g_mat = gram_z.clone()
        g_mat.diagonal().add_(lam_f)
        y_tilde = torch.linalg.solve(g_mat, r_t)  # [Tt, d_hidden]
        del g_mat

        delta_norm_sq = (y_tilde * (gram_z @ y_tilde)).sum().clamp_min(0.0)
        raw_ratio = float(torch.sqrt(delta_norm_sq).item()) / w_norm
        if per_layer_eta and raw_ratio > 0.0:
            eta_l = min(float(eta), float(eta_target) / raw_ratio)
        else:
            eta_l = float(eta)
        applied_ratio = eta_l * raw_ratio

        if norm_preserve:
            new_norm_sq = dual_update_row_norm_sq(
                base_norm_sq, z_fit, y_tilde, y_w0, eta_l, gram_z=gram_z
            )
        else:
            new_norm_sq = base_norm_sq.clone()
        del gram_z, y_w0, r_t

        return {
            "branch": "dual",
            "Tt": tt,
            "z_factor": z_fit,
            "y_tilde": y_tilde,
            "delta_w_scaled": None,
            "eta_used": float(eta_l),
            "raw_ratio": float(raw_ratio),
            "applied_ratio": float(applied_ratio),
            "res_norm": float(res_norm),
            "y_over_wx": float(y_over_wx),
            "row_norm_sq": new_norm_sq,
            "delta_alloc_bytes": 0,
            "solve_ms": (time.perf_counter() - t0) * 1000.0,
        }

    # Primal fallback when Tt >= d_inter (matches upstream primal branch)
    X = z_fit.T
    g_mat = X @ X.T
    g_mat.diagonal().add_(lam_f)
    rhs = (r_t.T @ X.T).T  # [d_inter, d_hidden]
    delta_w = torch.linalg.solve(g_mat, rhs).T  # [d_hidden, d_inter]
    del g_mat, rhs, y_w0, r_t

    delta_alloc_bytes = int(delta_w.numel() * delta_w.element_size())
    raw_ratio = float(delta_w.norm().item()) / w_norm
    if per_layer_eta and raw_ratio > 0.0:
        eta_l = min(float(eta), float(eta_target) / raw_ratio)
    else:
        eta_l = float(eta)
    applied_ratio = eta_l * raw_ratio
    delta_w_scaled = delta_w * eta_l
    if norm_preserve:
        w_new = w_f32 + delta_w_scaled
        new_norm_sq = (w_new * w_new).sum(dim=-1).clamp_min(0.0)
    else:
        new_norm_sq = base_norm_sq.clone()
    del delta_w

    return {
        "branch": "primal",
        "Tt": tt,
        "z_factor": None,
        "y_tilde": None,
        "delta_w_scaled": delta_w_scaled.contiguous(),
        "eta_used": float(eta_l),
        "raw_ratio": float(raw_ratio),
        "applied_ratio": float(applied_ratio),
        "res_norm": float(res_norm),
        "y_over_wx": float(y_over_wx),
        "row_norm_sq": new_norm_sq,
        "delta_alloc_bytes": delta_alloc_bytes,
        "solve_ms": (time.perf_counter() - t0) * 1000.0,
    }


@dataclass
class _TTTNTPSeqState:
    w_down: torch.Tensor
    z_buf: List[torch.Tensor] = field(default_factory=list)
    t_buf: List[torch.Tensor] = field(default_factory=list)
    committed_chunks: int = 0
    total_tokens: int = 0
    eta_history: List[float] = field(default_factory=list)


class TTTNTPSequentialReference:
    """Faithful dense reference mirroring upstream `LlamaMLP` in `yancyou/TTT-NTP`."""

    def __init__(
        self,
        w_down_0: torch.Tensor,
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
        self.init_norm = (
            self.w_down_0.float().norm(dim=-1, keepdim=True)
            if config.ttt_norm_preserve
            else None
        )
        self.proj_w = proj_w.detach().clone() if (proj_w is not None and config.ttt_proj) else None
        self._states: Dict[int, _TTTNTPSeqState] = {}

    def reset(self) -> None:
        self._states.clear()

    def register_request(self, req_id: int) -> None:
        w_init = (
            self.w_down_0.float().clone()
            if self.mode == "fp32_oracle"
            else self.w_down_0.to(torch.bfloat16).clone()
        )
        self._states[req_id] = _TTTNTPSeqState(w_down=w_init)

    def has_request(self, req_id: int) -> bool:
        return req_id in self._states

    def free_request(self, req_id: int) -> None:
        self._states.pop(req_id, None)

    def get_state(self, req_id: int) -> _TTTNTPSeqState:
        if req_id not in self._states:
            self.register_request(req_id)
        return self._states[req_id]

    def get_weight(self, req_id: int) -> torch.Tensor:
        return self.get_state(req_id).w_down

    def get_delta_fp32(self, req_id: int) -> torch.Tensor:
        return self.get_state(req_id).w_down.float() - self.w_down_0.float()

    def _effective_out_w(self, w_cur: torch.Tensor) -> torch.Tensor:
        if self.init_norm is None:
            return w_cur
        w_f = w_cur.float()
        cur_norm = w_f.norm(dim=-1, keepdim=True).clamp_min(1e-5)
        out_w = w_f / cur_norm * self.init_norm
        return out_w if self.mode == "fp32_oracle" else out_w.to(torch.bfloat16)

    def _readout(self, st: _TTTNTPSeqState, z: torch.Tensor) -> torch.Tensor:
        out_w = self._effective_out_w(st.w_down)
        if self.mode == "fp32_oracle":
            return (z.float() @ out_w.float().T).to(z.dtype)
        return (z.to(torch.bfloat16) @ out_w.to(torch.bfloat16).T).to(z.dtype)

    def _commit_chunk(
        self,
        st: _TTTNTPSeqState,
        z_chunk: torch.Tensor,
        t_chunk: torch.Tensor,
    ) -> float:
        if z_chunk.shape[0] <= 1:
            st.committed_chunks += 1
            st.eta_history.append(0.0)
            return 0.0
        h_src = z_chunk[:-1].float()
        tgt_t = t_chunk[1:].float()
        v_src = (tgt_t @ self.proj_w.float()) if self.proj_w is not None else tgt_t
        dw = v_src.T @ h_src  # [d_model, d_ff]

        if self.config.ttt_inner_opt == "specnorm":
            sigma = dense_specnorm_sigma(dw, num_iters=5)
            eta_eff = float(self.config.ttt_lr) / sigma
            dw_scaled = eta_eff * dw
        else:
            eta_eff = float(self.config.ttt_lr)
            dw_scaled = eta_eff * dw

        if self.mode == "fp32_oracle":
            st.w_down = st.w_down + dw_scaled
        else:
            st.w_down = (st.w_down + dw_scaled.to(torch.bfloat16)).to(torch.bfloat16)

        st.committed_chunks += 1
        st.eta_history.append(eta_eff)
        return eta_eff

    def forward_sequence(
        self,
        z_seq: torch.Tensor,
        t_seq: torch.Tensor,
        req_id: int = 0,
    ) -> torch.Tensor:
        st = self.get_state(req_id)
        C = self.config.chunk_size
        S = int(z_seq.shape[0])
        outputs: List[torch.Tensor] = []
        idx = 0

        if st.z_buf and S > 0:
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
                self._commit_chunk(st, torch.stack(st.z_buf, 0), torch.stack(st.t_buf, 0))
                st.z_buf.clear()
                st.t_buf.clear()

        while idx + C <= S:
            z_c = z_seq[idx : idx + C]
            t_c = t_seq[idx : idx + C]
            outputs.append(self._readout(st, z_c))
            self._commit_chunk(st, z_c, t_c)
            st.total_tokens += C
            idx += C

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
        squeeze = z_tok.ndim == 1
        out = self.forward_sequence(
            z_tok.unsqueeze(0) if squeeze else z_tok,
            t_tok.unsqueeze(0) if t_tok.ndim == 1 else t_tok,
            req_id=req_id,
        )
        return out.squeeze(0) if squeeze else out

    def decode_batch(
        self,
        z_batch: torch.Tensor,
        t_batch: torch.Tensor,
        req_ids: Sequence[int],
    ) -> torch.Tensor:
        return torch.stack(
            [self.decode_step(z_batch[i], t_batch[i], req_id=req_ids[i]) for i in range(len(req_ids))],
            dim=0,
        )

    def fork_request(self, src_id: int, dst_id: int) -> None:
        src = self.get_state(src_id)
        self._states[dst_id] = _TTTNTPSeqState(
            w_down=src.w_down.clone(),
            z_buf=[x.clone() for x in src.z_buf],
            t_buf=[x.clone() for x in src.t_buf],
            committed_chunks=src.committed_chunks,
            total_tokens=src.total_tokens,
            eta_history=list(src.eta_history),
        )


@dataclass
class _TTTNTPReqMeta:
    req_id: int
    slot_id: int
    anchor_id: int
    assigned_pages: List[int] = field(default_factory=list)
    last_known_committed: int = 0
    prefix_key: Tuple[Any, ...] = ()
    mode: str = "dual"
    # History of row_norm_sq per committed logical chunk for O(1) exact rollback
    norm_sq_history: List[List[torch.Tensor]] = field(default_factory=list)


class TTTNTPDualPageManager:
    """DualPage state manager specialized for TTT-NTP (no Conv1D, specnorm, norm preserve).

    Keeps zero `[d_model, d_ff]` materialization during Dual decode, chunk commit,
    spectral-norm computation, and row-wise norm preservation.
    """

    def __init__(
        self,
        config: DualPageConfig,
        w_down_0_layers: Sequence[torch.Tensor],
        proj_w_layers: Optional[Sequence[Optional[torch.Tensor]]] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        *,
        ttt_update_mode: str = "chunk_sgd",
        ridge_eta: float = 0.5,
        ridge_lam: float = 1.0,
        ridge_shift: int = 1,
        ridge_last_k: Optional[int] = 2048,
        ridge_per_layer_eta: bool = True,
        ridge_eta_target: float = 0.1,
        ridge_norm_preserve: bool = True,
    ) -> None:
        if len(w_down_0_layers) != config.num_ttt_layers:
            raise ValueError(
                f"Expected {config.num_ttt_layers} w_down_0 layers, got {len(w_down_0_layers)}"
            )
        if ttt_update_mode not in ("chunk_sgd", "closed_form_ridge"):
            raise ValueError(
                f"ttt_update_mode must be 'chunk_sgd' or 'closed_form_ridge', got {ttt_update_mode!r}"
            )
        if float(ridge_lam) < 0.0:
            raise ValueError(f"ridge_lam must be >= 0, got {ridge_lam}")
        if int(ridge_shift) < 0:
            raise ValueError(f"ridge_shift must be >= 0, got {ridge_shift}")
        if ridge_last_k is not None and int(ridge_last_k) <= 0:
            raise ValueError(f"ridge_last_k must be positive or None, got {ridge_last_k}")
        self.config = config
        self.device = w_down_0_layers[0].device if device is None else device
        self.dtype = config.torch_dtype if dtype is None else dtype
        self.num_ttt_layers = config.num_ttt_layers

        self.ttt_update_mode = str(ttt_update_mode)
        self.ridge_eta = float(ridge_eta)
        self.ridge_lam = float(ridge_lam)
        self.ridge_shift = int(ridge_shift)
        self.ridge_last_k = None if ridge_last_k is None else int(ridge_last_k)
        self.ridge_per_layer_eta = bool(ridge_per_layer_eta)
        self.ridge_eta_target = float(ridge_eta_target)
        self.ridge_norm_preserve = bool(ridge_norm_preserve)
        self.ridge_last_delta_alloc_bytes: int = 0
        self.ridge_layer_stats: List[Dict[str, Any]] = []

        self.w_down_0 = [w.detach().to(device=self.device, dtype=self.dtype) for w in w_down_0_layers]
        if proj_w_layers is None or not config.ttt_proj:
            self.proj_w: List[Optional[torch.Tensor]] = [None] * self.num_ttt_layers
            self.proj_w_fp32: List[Optional[torch.Tensor]] = [None] * self.num_ttt_layers
        else:
            self.proj_w = [
                (p.detach().to(device=self.device, dtype=self.dtype) if p is not None else None)
                for p in proj_w_layers
            ]
            self.proj_w_fp32 = [
                (p.float() if p is not None and (config.fp32_proj_readout or config.track == "T2") else None)
                for p in self.proj_w
            ]

        self.anchor_pool = RadixAnchorPool(
            w_down_0_layers=self.w_down_0,
            max_anchors=config.anchor_pool_size,
        )
        self.page_pool = DualPagePool(
            config=config,
            device=self.device,
            dtype=self.dtype,
            shared_y_bank=False,
        )

        # Row-wise norms for exact TTT-NTP norm preservation (FP32)
        self.init_norm = torch.stack(
            [w.float().norm(dim=-1) for w in self.w_down_0], dim=0
        ).contiguous()  # [num_ttt_layers, d_model]
        self.init_norm_sq = (self.init_norm * self.init_norm).contiguous()
        self.row_norm_sq = (
            self.init_norm_sq[:, None, :]
            .expand(self.num_ttt_layers, config.max_batch_size, config.d_model)
            .contiguous()
            .clone()
        )
        self._anchor_row_norm_sq: Dict[int, List[torch.Tensor]] = {
            0: [self.init_norm_sq[l].clone() for l in range(self.num_ttt_layers)]
        }

        self.anchor_slab: Optional[torch.Tensor] = None
        self.delta_slab: Optional[torch.Tensor] = None
        self._anchor_to_slab: Dict[int, int] = {0: 0}
        self._free_slab_slots: List[int] = list(range(config.anchor_pool_size - 1, 0, -1))

        self._free_slots: List[int] = list(range(config.max_batch_size - 1, -1, -1))
        self._requests: Dict[int, _TTTNTPReqMeta] = {}
        self._slot_to_req: Dict[int, int] = {}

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
            "specnorm_commits": 0,
            "ridge_prefills": 0,
        }
        self._used_triton_kernel = False
        self._used_pytorch_fallback = False

    def _get_meta(self, req_id: int) -> _TTTNTPReqMeta:
        if req_id not in self._requests:
            raise KeyError(f"Request {req_id} is not registered")
        return self._requests[req_id]

    def get_slot_id(self, req_id: int) -> int:
        return self._get_meta(req_id).slot_id

    def get_anchor_id(self, req_id: int) -> int:
        return self._get_meta(req_id).anchor_id

    def get_num_committed_pages(self, req_id: int) -> int:
        meta = self._get_meta(req_id)
        val = int(self.page_pool.num_committed_pages[meta.slot_id].item())
        meta.last_known_committed = val
        return val

    def get_num_committed_chunks(self, req_id: int) -> int:
        return self.get_num_committed_pages(req_id) // self.page_pool.subpages_per_chunk

    def get_chunk_pos(self, req_id: int) -> int:
        meta = self._get_meta(req_id)
        return int(self.page_pool.chunk_pos[meta.slot_id].item())

    def _project_target(self, layer_idx: int, y: torch.Tensor) -> torch.Tensor:
        pw_f32 = self.proj_w_fp32[layer_idx]
        if pw_f32 is not None:
            return y.float() @ pw_f32
        pw = self.proj_w[layer_idx]
        if pw is None:
            return y.float()
        return y.float() @ pw.float()

    def _apply_norm_preserve(self, layer_idx: int, slot_ids: torch.Tensor, unscaled: torch.Tensor) -> torch.Tensor:
        use_np = (
            self.ridge_norm_preserve
            if self.ttt_update_mode == "closed_form_ridge"
            else self.config.ttt_norm_preserve
        )
        if not use_np:
            return unscaled
        slots_l = slot_ids.to(torch.long)
        cur_norm = torch.sqrt(
            self.row_norm_sq[layer_idx].index_select(0, slots_l).clamp_min(0.0)
        ).clamp_min(1e-5)
        return unscaled / cur_norm * self.init_norm[layer_idx][None, :]

    def _sync_slot_page_table(self, meta: _TTTNTPReqMeta) -> None:
        if not meta.assigned_pages:
            return
        vals = torch.tensor(meta.assigned_pages, device=self.device, dtype=torch.int32)
        self.page_pool.page_table[meta.slot_id, : len(meta.assigned_pages)] = vals

    def ensure_staging_capacity(self, req_ids: Sequence[int], lookahead: int = 2) -> None:
        sub = self.page_pool.subpages_per_chunk
        p_size = self.page_pool.page_size
        for rid in req_ids:
            meta = self._get_meta(rid)
            committed = int(self.page_pool.num_committed_pages[meta.slot_id].item())
            if sub > 1:
                pos = int(self.page_pool.chunk_pos[meta.slot_id].item())
                cur_chunk_subs = (pos // p_size) + 1
                extra = cur_chunk_subs + (1 if int(lookahead) >= 2 else 0) if int(lookahead) <= 2 else max(cur_chunk_subs + 1, int(lookahead))
            else:
                extra = max(1, int(lookahead))
            needed = committed + extra
            if needed > self.config.max_pages_per_request:
                raise RuntimeError(
                    f"Request {rid} needs {needed} pages > max_pages_per_request="
                    f"{self.config.max_pages_per_request}"
                )
            added = False
            while len(meta.assigned_pages) < needed:
                meta.assigned_pages.append(self.page_pool.alloc_page())
                added = True
            if added:
                self._sync_slot_page_table(meta)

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
        live_aids = set(self.anchor_pool._anchors.keys())
        stale_norms = [aid for aid in list(self._anchor_row_norm_sq.keys()) if aid != 0 and aid not in live_aids]
        for aid in stale_norms:
            self._anchor_row_norm_sq.pop(aid, None)
        if self.anchor_slab is None:
            return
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

    def _sync_req_slab_id(self, meta: _TTTNTPReqMeta) -> None:
        if self.anchor_slab is None:
            return
        slab_idx = self._bind_anchor_slab_slot(meta.anchor_id)
        self.page_pool.anchor_slab_ids[meta.slot_id] = slab_idx

    def _enable_anchor_slab_if_needed(self) -> None:
        if self.anchor_slab is None:
            max_a = self.config.anchor_pool_size
            self.anchor_slab = torch.empty(
                (self.num_ttt_layers, max_a, self.config.d_model, self.config.d_ff),
                device=self.device,
                dtype=self.dtype,
            )
            self._anchor_to_slab = {0: 0}
            self._free_slab_slots = list(range(max_a - 1, 0, -1))
            for l in range(self.num_ttt_layers):
                self.anchor_slab[l, 0].copy_(self.w_down_0[l])
        if (
            self.config.track == "T2"
            or any(e.is_delta_fp32 for e in self.anchor_pool._anchors.values())
        ) and self.delta_slab is None:
            self._allocate_delta_slab()
            assert self.delta_slab is not None
            self.delta_slab[:, 0].zero_()
        for aid in list(self.anchor_pool._anchors.keys()):
            if aid != 0:
                self._bind_anchor_slab_slot(aid)
        for meta in self._requests.values():
            self._sync_req_slab_id(meta)

    def register_request(
        self,
        req_id: int,
        *,
        prefix_key: Optional[Tuple[Any, ...]] = None,
        anchor_id: Optional[int] = None,
        reserve_pages: int = 2,
    ) -> int:
        if req_id in self._requests:
            raise ValueError(f"Request {req_id} already registered")
        slot_id = self._free_slots.pop()
        if anchor_id is not None:
            resolved_anchor = int(anchor_id)
            self.anchor_pool.acquire(resolved_anchor)
        elif prefix_key:
            resolved_anchor, _ = self.anchor_pool.lookup_longest_prefix(prefix_key)
            self.anchor_pool.acquire(resolved_anchor)
        else:
            resolved_anchor = 0

        a_norms = self._anchor_row_norm_sq.get(resolved_anchor)
        if a_norms is None:
            a_norms = [self.init_norm_sq[l].clone() for l in range(self.num_ttt_layers)]
        for l in range(self.num_ttt_layers):
            self.row_norm_sq[l, slot_id].copy_(a_norms[l])

        meta = _TTTNTPReqMeta(
            req_id=req_id,
            slot_id=slot_id,
            anchor_id=resolved_anchor,
            assigned_pages=[],
            last_known_committed=0,
            prefix_key=tuple(prefix_key) if prefix_key else (),
            mode="primal" if resolved_anchor != 0 else "dual",
            norm_sq_history=[],
        )
        self._requests[req_id] = meta
        self._slot_to_req[slot_id] = req_id

        self.page_pool.num_committed_pages[slot_id] = 0
        self.page_pool.anchor_ids[slot_id] = resolved_anchor
        self.page_pool.chunk_pos[slot_id] = 0
        self._sync_req_slab_id(meta)
        self.ensure_staging_capacity([req_id], lookahead=max(1, reserve_pages))
        return slot_id

    def _compute_eta_for_ntp_chunk(
        self,
        layer_idx: int,
        z_valid: torch.Tensor,
        y_valid: torch.Tensor,
    ) -> Tuple[float, torch.Tensor]:
        v_valid = self._project_target(layer_idx, y_valid)
        if z_valid.shape[0] == 0:
            return 0.0, v_valid
        if self.config.ttt_inner_opt == "specnorm":
            sigma = dual_specnorm_sigma(z_valid, v_valid, num_iters=5)
            return float(self.config.ttt_lr) / sigma, v_valid
        return float(self.config.ttt_lr), v_valid

    def _primal_readout_single(self, layer_idx: int, anchor_id: int, z: torch.Tensor) -> torch.Tensor:
        entry = self.anchor_pool.get(anchor_id)
        if anchor_id == 0 or not entry.is_delta_fp32:
            return z.float() @ entry.layer_tensors[layer_idx].float().T
        return (z.float() @ self.w_down_0[layer_idx].float().T) + (
            z.float() @ entry.layer_tensors[layer_idx].float().T
        )

    def _assemble_existing_chunks(
        self,
        layer_idx: int,
        existing_pids: Sequence[int],
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[float]]:
        sub = self.page_pool.subpages_per_chunk
        zs: List[torch.Tensor] = []
        ys: List[torch.Tensor] = []
        etas: List[float] = []
        for start in range(0, len(existing_pids), sub):
            group = existing_pids[start : start + sub]
            if len(group) == 1:
                zs.append(self.page_pool.z_pages[layer_idx, group[0]])
                ys.append(self.page_pool.y_pages[layer_idx, group[0]])
            else:
                zs.append(torch.cat([self.page_pool.z_pages[layer_idx, p] for p in group], dim=0))
                ys.append(torch.cat([self.page_pool.y_pages[layer_idx, p] for p in group], dim=0))
            etas.append(float(self.page_pool.eta_pages[layer_idx, group[0]].item()))
        return zs, ys, etas

    def _eval_dual_unscaled(
        self,
        layer_idx: int,
        anchor_id: int,
        z_blk: torch.Tensor,
        prev_z: Sequence[torch.Tensor],
        prev_y: Sequence[torch.Tensor],
        prev_eta: Sequence[float],
    ) -> torch.Tensor:
        out_f32 = self._primal_readout_single(layer_idx, anchor_id, z_blk)
        if prev_z:
            u_f32 = torch.zeros(
                (z_blk.shape[0], self.config.d_model), device=self.device, dtype=torch.float32
            )
            zb_f = z_blk.float()
            for zp, yp, ep in zip(prev_z, prev_y, prev_eta):
                if ep == 0.0:
                    continue
                scores = (zb_f @ zp.float().T) * ep
                u_f32 = u_f32 + (scores @ yp.float())
            if self.ttt_update_mode == "closed_form_ridge":
                out_f32 = out_f32 + u_f32
            else:
                out_f32 = out_f32 + self._project_target(layer_idx, u_f32)
        return out_f32

    def _materialize_chunks_into_anchor(
        self,
        base_anchor_id: int,
        z_chunks_by_layer: List[List[torch.Tensor]],
        y_chunks_by_layer: List[List[torch.Tensor]],
        eta_by_layer: List[List[float]],
        new_row_norms: List[torch.Tensor],
        *,
        prefix_key: Optional[Tuple[Any, ...]] = None,
    ) -> int:
        base_entry = self.anchor_pool.get(base_anchor_id)
        use_delta_fp32 = True  # Preserve full FP32 accuracy for specnorm/ridge updates
        preprojected = self.ttt_update_mode == "closed_form_ridge"
        new_tensors: List[torch.Tensor] = []
        for l in range(self.num_ttt_layers):
            delta_fp32 = torch.zeros_like(self.w_down_0[l], dtype=torch.float32)
            for z_c, y_c, eta_c in zip(z_chunks_by_layer[l], y_chunks_by_layer[l], eta_by_layer[l]):
                if eta_c == 0.0:
                    continue
                v_c = y_c.float() if preprojected else self._project_target(l, y_c)
                delta_fp32.add_(v_c.T @ z_c.float(), alpha=float(eta_c))
            if base_anchor_id == 0:
                total = delta_fp32
            elif base_entry.is_delta_fp32:
                total = base_entry.layer_tensors[l].float() + delta_fp32
            else:
                total = (base_entry.layer_tensors[l].float() - self.w_down_0[l].float()) + delta_fp32
            new_tensors.append(total.contiguous())

        aid = self.anchor_pool.register_anchor(
            layer_tensors=new_tensors,
            prefix_key=prefix_key,
            parent_id=base_anchor_id,
            num_prefix_chunks=base_entry.num_prefix_chunks + len(z_chunks_by_layer[0]),
            is_delta_fp32=use_delta_fp32,
            acquire_ref=True,
        )
        self._anchor_row_norm_sq[aid] = [t.detach().clone() for t in new_row_norms]
        self._sync_slab_evictions()
        return aid

    def _stage_partial_tail(
        self,
        req_id: int,
        slot_id: int,
        z_tail_by_layer: Sequence[torch.Tensor],
        t_tail_by_layer: Sequence[torch.Tensor],
        rem: int,
    ) -> None:
        C = self.config.chunk_size
        sub = self.page_pool.subpages_per_chunk
        p_size = self.page_pool.page_size
        self.ensure_staging_capacity([req_id], lookahead=(rem // p_size) + 2)
        slot_tensor = torch.tensor([slot_id], device=self.device, dtype=torch.int32)
        for k in range(rem):
            for l in range(self.num_ttt_layers):
                next_token_stage_update(
                    z_cur=z_tail_by_layer[l][k : k + 1].to(device=self.device, dtype=self.dtype),
                    t_cur=t_tail_by_layer[l][k : k + 1].to(device=self.device, dtype=self.dtype),
                    z_pages=self.page_pool.z_pages[l],
                    y_pages=self.page_pool.y_pages[l],
                    page_table=self.page_pool.page_table,
                    num_committed_pages=self.page_pool.num_committed_pages,
                    chunk_pos=self.page_pool.chunk_pos,
                    slot_ids=slot_tensor,
                    chunk_size=C,
                    write_y=True,
                    advance_state=False,
                )
            advance_chunk_pointers(
                num_committed_pages=self.page_pool.num_committed_pages,
                chunk_pos=self.page_pool.chunk_pos,
                slot_ids=slot_tensor,
                chunk_size=C,
                subpages_per_chunk=sub,
            )

    def _write_full_chunks_to_pool(
        self,
        req_id: int,
        meta: _TTTNTPReqMeta,
        existing_committed: int,
        z_chunks_all: List[List[torch.Tensor]],
        y_chunks_all: List[List[torch.Tensor]],
        eta_all: List[List[float]],
        num_full_chunks: int,
    ) -> None:
        sub = self.page_pool.subpages_per_chunk
        p_size = self.page_pool.page_size
        total_new_subs = num_full_chunks * sub
        self.ensure_staging_capacity([req_id], lookahead=total_new_subs + 2)
        for c_idx in range(num_full_chunks):
            for s_idx in range(sub):
                pid = meta.assigned_pages[existing_committed + c_idx * sub + s_idx]
                t0 = s_idx * p_size
                t1 = t0 + p_size
                for l in range(self.num_ttt_layers):
                    self.page_pool.z_pages[l, pid].copy_(z_chunks_all[l][c_idx][t0:t1])
                    self.page_pool.y_pages[l, pid].copy_(y_chunks_all[l][c_idx][t0:t1])
                    self.page_pool.eta_pages[l, pid] = float(eta_all[l][c_idx])
        new_committed = existing_committed + total_new_subs
        self.page_pool.num_committed_pages[meta.slot_id] = new_committed
        meta.last_known_committed = new_committed
        meta.mode = "dual"

    def commit_closed_form_ridge_prefill(
        self,
        req_id: int,
        z_by_layer: Sequence[torch.Tensor],
        t_by_layer: Sequence[torch.Tensor],
        *,
        prefix_key: Optional[Tuple[Any, ...]] = None,
        force_materialize_anchor: bool = False,
        force_dual: bool = False,
    ) -> Dict[str, Any]:
        """Fit & install closed-form ridge Dual factors (or primal fallback when Tt >= d_inter).

        When `Tt < d_inter` and `force_materialize_anchor=False`, stores padded `(Z, Y_tilde, eta_l)`
        in `DualPagePool` with ZERO `[d_hidden, d_inter]` `delta_W` allocation.
        """
        if force_dual and force_materialize_anchor:
            raise ValueError("force_dual and force_materialize_anchor cannot both be True")
        meta = self._get_meta(req_id)
        slot_id = meta.slot_id
        C = self.config.chunk_size
        S = int(z_by_layer[0].shape[0])

        # Fresh ridge fit replaces any prior committed state on this request.
        prev_committed = int(self.page_pool.num_committed_pages[slot_id].item())
        if prev_committed > 0:
            for p in range(prev_committed):
                self.page_pool.decref(meta.assigned_pages[p])
            meta.assigned_pages = meta.assigned_pages[prev_committed:]
            meta.last_known_committed = 0
            self.page_pool.num_committed_pages[slot_id] = 0
            self._sync_slot_page_table(meta)
        if meta.anchor_id != 0:
            self.anchor_pool.release(meta.anchor_id)
            meta.anchor_id = 0
            self.page_pool.anchor_ids[slot_id] = 0
            self._sync_req_slab_id(meta)
        meta.norm_sq_history.clear()
        self.page_pool.chunk_pos[slot_id] = 0

        self._round0["prefill_calls"] += 1
        self._round0["prefill_tokens"] += S
        self._round1plus["ridge_prefills"] += 1

        if S == 0:
            self.ridge_last_delta_alloc_bytes = 0
            self.ridge_layer_stats = []
            for l in range(self.num_ttt_layers):
                self.row_norm_sq[l, slot_id].copy_(self.init_norm_sq[l])
            return {"branch": "skipped_short", "delta_alloc_bytes": 0, "layers": []}

        layer_stats: List[Dict[str, Any]] = []
        z_chunks_all: List[List[torch.Tensor]] = [[] for _ in range(self.num_ttt_layers)]
        y_chunks_all: List[List[torch.Tensor]] = [[] for _ in range(self.num_ttt_layers)]
        eta_all: List[List[float]] = [[] for _ in range(self.num_ttt_layers)]
        primal_deltas: List[torch.Tensor] = []
        branches_seen: List[str] = []
        total_delta_alloc = 0
        final_norms: List[torch.Tensor] = []

        for l in range(self.num_ttt_layers):
            z_seq = z_by_layer[l].to(device=self.device)
            t_seq = t_by_layer[l].to(device=self.device)
            proj_w = self.proj_w_fp32[l] if self.proj_w_fp32[l] is not None else self.proj_w[l]
            res = dual_closed_form_ridge_factors(
                w0=self.w_down_0[l],
                z_seq=z_seq,
                t_seq=t_seq,
                proj_w=proj_w,
                init_norm_sq=self.init_norm_sq[l],
                eta=self.ridge_eta,
                lam=self.ridge_lam,
                shift=self.ridge_shift,
                last_k=self.ridge_last_k,
                per_layer_eta=self.ridge_per_layer_eta,
                eta_target=self.ridge_eta_target,
                norm_preserve=self.ridge_norm_preserve,
            )
            br = str(res["branch"])
            branches_seen.append(br)
            total_delta_alloc += int(res["delta_alloc_bytes"])
            self.row_norm_sq[l, slot_id].copy_(res["row_norm_sq"].to(self.device, torch.float32))
            final_norms.append(self.row_norm_sq[l, slot_id].clone())

            layer_stats.append({
                "layer_idx": int(self.config.ttt_layers[l]),
                "t_idx": l,
                "branch": br,
                "Tt": int(res["Tt"]),
                "eta_used": float(res["eta_used"]),
                "raw_ratio": float(res["raw_ratio"]),
                "applied_ratio": float(res["applied_ratio"]),
                "res_norm": float(res["res_norm"]),
                "y_over_wx": float(res["y_over_wx"]),
                "delta_alloc_bytes": int(res["delta_alloc_bytes"]),
                "solve_ms": float(res["solve_ms"]),
            })

            if br == "dual":
                stage_dev = (
                    torch.device("cpu")
                    if (self.device.type == "cuda" and (not force_materialize_anchor or force_dual))
                    else self.device
                )
                z_f = res["z_factor"].to(device=stage_dev, dtype=self.dtype)
                y_f = res["y_tilde"].to(device=stage_dev, dtype=self.dtype)
                tt = int(z_f.shape[0])
                n_chunks = max(1, (tt + C - 1) // C)
                eta_l = float(res["eta_used"])
                for c_idx in range(n_chunks):
                    c0 = c_idx * C
                    c1 = min(tt, c0 + C)
                    take = c1 - c0
                    if take == C:
                        z_chunks_all[l].append(z_f[c0:c1].contiguous())
                        y_chunks_all[l].append(y_f[c0:c1].contiguous())
                    else:
                        zp = torch.zeros((C, self.config.d_ff), device=stage_dev, dtype=self.dtype)
                        yp = torch.zeros((C, self.config.d_model), device=stage_dev, dtype=self.dtype)
                        zp[:take].copy_(z_f[c0:c1])
                        yp[:take].copy_(y_f[c0:c1])
                        z_chunks_all[l].append(zp)
                        y_chunks_all[l].append(yp)
                    eta_all[l].append(eta_l)
                del z_f, y_f
            elif br == "primal":
                primal_deltas.append(res["delta_w_scaled"].to(device=self.device, dtype=torch.float32))
            del z_seq, t_seq, res

        self.ridge_last_delta_alloc_bytes = total_delta_alloc
        self.ridge_layer_stats = layer_stats

        unique_br = set(branches_seen)
        if unique_br == {"skipped_short"}:
            self._round0["prefill_dual_entries"] += 1
            return {"branch": "skipped_short", "delta_alloc_bytes": 0, "layers": layer_stats}

        if "primal" in unique_br:
            if len(primal_deltas) != self.num_ttt_layers:
                raise RuntimeError("Mixed dual/primal ridge branches across layers are unsupported")
            aid = self.anchor_pool.register_anchor(
                layer_tensors=primal_deltas,
                prefix_key=prefix_key,
                parent_id=0,
                num_prefix_chunks=0,
                is_delta_fp32=True,
                acquire_ref=True,
            )
            self._anchor_row_norm_sq[aid] = [t.detach().clone() for t in final_norms]
            self._sync_slab_evictions()
            meta.anchor_id = aid
            meta.mode = "primal"
            self.page_pool.anchor_ids[slot_id] = aid
            self._sync_req_slab_id(meta)
            self._round0["prefill_primal_entries"] += 1
            return {"branch": "primal", "delta_alloc_bytes": total_delta_alloc, "layers": layer_stats}

        num_full_chunks = len(z_chunks_all[0])
        self._round0["prefill_chunks"] += num_full_chunks
        if force_materialize_anchor and not force_dual:
            aid = self._materialize_chunks_into_anchor(
                base_anchor_id=0,
                z_chunks_by_layer=z_chunks_all,
                y_chunks_by_layer=y_chunks_all,
                eta_by_layer=eta_all,
                new_row_norms=final_norms,
                prefix_key=prefix_key,
            )
            meta.anchor_id = aid
            meta.mode = "primal"
            self.page_pool.anchor_ids[slot_id] = aid
            self._sync_req_slab_id(meta)
            self._round0["prefill_primal_entries"] += 1
            return {"branch": "dual_materialized_anchor", "delta_alloc_bytes": total_delta_alloc, "layers": layer_stats}

        self._write_full_chunks_to_pool(
            req_id, meta, 0, z_chunks_all, y_chunks_all, eta_all, num_full_chunks
        )
        meta.norm_sq_history.append([t.clone() for t in final_norms])
        self.page_pool.chunk_pos[slot_id] = 0
        self._round0["prefill_dual_entries"] += 1
        return {"branch": "dual", "delta_alloc_bytes": total_delta_alloc, "layers": layer_stats}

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
        if force_dual and force_materialize_anchor:
            raise ValueError("force_dual and force_materialize_anchor cannot both be True")
        if self.ttt_update_mode == "closed_form_ridge":
            outputs = [
                torch.matmul(
                    z_by_layer[l].to(device=self.device, dtype=self.dtype),
                    self.w_down_0[l].T,
                )
                for l in range(self.num_ttt_layers)
            ]
            self.commit_closed_form_ridge_prefill(
                req_id=req_id,
                z_by_layer=z_by_layer,
                t_by_layer=t_by_layer,
                prefix_key=prefix_key,
                force_materialize_anchor=force_materialize_anchor,
                force_dual=force_dual,
            )
            return outputs
        meta = self._get_meta(req_id)
        slot_id = meta.slot_id
        C = self.config.chunk_size
        S = int(z_by_layer[0].shape[0])
        if S == 0:
            return [z_by_layer[l].new_empty((0, self.config.d_model)) for l in range(self.num_ttt_layers)]

        num_full_chunks = S // C
        rem = S % C
        existing_committed = int(self.page_pool.num_committed_pages[slot_id].item())
        existing_pids = [
            int(self.page_pool.page_table[slot_id, p].item()) for p in range(existing_committed)
        ]

        materialize_primal = (
            False
            if force_dual
            else (
                force_materialize_anchor
                or self.config.should_materialize_at_prefill(num_full_chunks * C)
            )
        ) and num_full_chunks > 0

        self._round0["prefill_calls"] += 1
        self._round0["prefill_tokens"] += S
        self._round0["prefill_chunks"] += num_full_chunks
        if materialize_primal:
            self._round0["prefill_primal_entries"] += 1
        else:
            self._round0["prefill_dual_entries"] += 1

        outputs: List[torch.Tensor] = []
        z_chunks_all: List[List[torch.Tensor]] = [[] for _ in range(self.num_ttt_layers)]
        y_chunks_all: List[List[torch.Tensor]] = [[] for _ in range(self.num_ttt_layers)]
        eta_all: List[List[float]] = [[] for _ in range(self.num_ttt_layers)]
        new_norm_history: List[List[torch.Tensor]] = [
            [] for _ in range(num_full_chunks)
        ]

        for l in range(self.num_ttt_layers):
            z_seq = z_by_layer[l].to(device=self.device, dtype=self.dtype)
            t_seq = t_by_layer[l].to(device=self.device, dtype=self.dtype)
            ez, ey, ee = self._assemble_existing_chunks(l, existing_pids)
            running_z = list(ez)
            running_y = list(ey)
            running_eta = list(ee)
            cur_norm_sq = self.row_norm_sq[l, slot_id].clone()
            layer_outs: List[torch.Tensor] = []

            for c_idx in range(num_full_chunks):
                s0, s1 = c_idx * C, (c_idx + 1) * C
                z_c = z_seq[s0:s1]
                t_c = t_seq[s0:s1]
                y_unscaled = self._eval_dual_unscaled(
                    l, meta.anchor_id, z_c, running_z, running_y, running_eta
                )
                if self.config.ttt_norm_preserve:
                    cur_norm = torch.sqrt(cur_norm_sq.clamp_min(0.0)).clamp_min(1e-5)
                    out_c = (y_unscaled / cur_norm[None, :] * self.init_norm[l][None, :]).to(self.dtype)
                else:
                    out_c = y_unscaled.to(self.dtype)
                layer_outs.append(out_c)

                # Pack [z[:-1], 0] and [t[1:], 0] so FlashDualTTT runs unmodified
                z_packed = torch.zeros_like(z_c)
                y_packed = torch.zeros((C, self.config.d_model), device=self.device, dtype=self.dtype)
                if C > 1:
                    z_packed[:-1].copy_(z_c[:-1])
                    y_packed[:-1].copy_(t_c[1:])
                    eta_c, v_valid = self._compute_eta_for_ntp_chunk(l, z_c[:-1], t_c[1:])
                    if self.config.ttt_norm_preserve:
                        cur_norm_sq = dual_update_row_norm_sq(
                            cur_norm_sq, z_c[:-1], v_valid, y_unscaled[:-1], eta_c
                        )
                else:
                    eta_c = 0.0

                z_chunks_all[l].append(z_packed)
                y_chunks_all[l].append(y_packed)
                eta_all[l].append(eta_c)
                running_z.append(z_packed)
                running_y.append(y_packed)
                running_eta.append(eta_c)
                new_norm_history[c_idx].append(cur_norm_sq.clone())

            if rem > 0:
                z_tail = z_seq[num_full_chunks * C :]
                y_unscaled_t = self._eval_dual_unscaled(
                    l, meta.anchor_id, z_tail, running_z, running_y, running_eta
                )
                if self.config.ttt_norm_preserve:
                    cur_norm = torch.sqrt(cur_norm_sq.clamp_min(0.0)).clamp_min(1e-5)
                    out_t = (y_unscaled_t / cur_norm[None, :] * self.init_norm[l][None, :]).to(self.dtype)
                else:
                    out_t = y_unscaled_t.to(self.dtype)
                layer_outs.append(out_t)

            self.row_norm_sq[l, slot_id].copy_(cur_norm_sq)
            outputs.append(torch.cat(layer_outs, dim=0))

        final_norms = [self.row_norm_sq[l, slot_id].clone() for l in range(self.num_ttt_layers)]
        if materialize_primal:
            full_z: List[List[torch.Tensor]] = []
            full_y: List[List[torch.Tensor]] = []
            full_eta: List[List[float]] = []
            for l in range(self.num_ttt_layers):
                ez, ey, ee = self._assemble_existing_chunks(l, existing_pids)
                full_z.append(ez + z_chunks_all[l])
                full_y.append(ey + y_chunks_all[l])
                full_eta.append(ee + eta_all[l])
            old_anchor = meta.anchor_id
            new_anchor = self._materialize_chunks_into_anchor(
                base_anchor_id=old_anchor,
                z_chunks_by_layer=full_z,
                y_chunks_by_layer=full_y,
                eta_by_layer=full_eta,
                new_row_norms=final_norms,
                prefix_key=prefix_key,
            )
            self.anchor_pool.release(old_anchor)
            meta.anchor_id = new_anchor
            meta.mode = "primal"
            meta.norm_sq_history.clear()
            self.page_pool.anchor_ids[slot_id] = new_anchor
            self._sync_req_slab_id(meta)
            for p in range(existing_committed):
                self.page_pool.decref(meta.assigned_pages[p])
            meta.assigned_pages = meta.assigned_pages[existing_committed:]
            meta.last_known_committed = 0
            self.page_pool.num_committed_pages[slot_id] = 0
            self._sync_slot_page_table(meta)
            self.ensure_staging_capacity([req_id], lookahead=2)
        elif num_full_chunks > 0:
            self._write_full_chunks_to_pool(
                req_id, meta, existing_committed, z_chunks_all, y_chunks_all, eta_all, num_full_chunks
            )
            meta.norm_sq_history.extend(new_norm_history)

        if rem > 0:
            self._stage_partial_tail(
                req_id,
                slot_id,
                [z_by_layer[l][num_full_chunks * C :] for l in range(self.num_ttt_layers)],
                [t_by_layer[l][num_full_chunks * C :] for l in range(self.num_ttt_layers)],
                rem,
            )
        return outputs

    def commit_prefilled_chunks(
        self,
        req_id: int,
        z_chunks_all: List[List[torch.Tensor]],
        y_chunks_all: List[List[torch.Tensor]],
        eta_all: List[List[float]],
        z_tail_by_layer: Sequence[torch.Tensor],
        t_tail_by_layer: Sequence[torch.Tensor],
        new_row_norms: List[torch.Tensor],
        total_tokens: int,
        *,
        norm_sq_history_add: Optional[List[List[torch.Tensor]]] = None,
        prefix_key: Optional[Tuple[Any, ...]] = None,
        force_materialize_anchor: bool = False,
        force_dual: bool = False,
    ) -> None:
        if force_dual and force_materialize_anchor:
            raise ValueError("force_dual and force_materialize_anchor cannot both be True")
        meta = self._get_meta(req_id)
        slot_id = meta.slot_id
        C = self.config.chunk_size
        num_full_chunks = len(z_chunks_all[0]) if z_chunks_all else 0
        rem = int(z_tail_by_layer[0].shape[0]) if z_tail_by_layer else 0

        for l in range(self.num_ttt_layers):
            self.row_norm_sq[l, slot_id].copy_(new_row_norms[l].to(self.device, torch.float32))

        existing_committed = int(self.page_pool.num_committed_pages[slot_id].item())
        existing_pids = [
            int(self.page_pool.page_table[slot_id, p].item()) for p in range(existing_committed)
        ]

        materialize_primal = (
            False
            if force_dual
            else (
                force_materialize_anchor
                or self.config.should_materialize_at_prefill(num_full_chunks * C)
            )
        ) and num_full_chunks > 0

        self._round0["prefill_calls"] += 1
        self._round0["prefill_tokens"] += int(total_tokens)
        self._round0["prefill_chunks"] += num_full_chunks
        if materialize_primal:
            self._round0["prefill_primal_entries"] += 1
        else:
            self._round0["prefill_dual_entries"] += 1

        if materialize_primal:
            full_z: List[List[torch.Tensor]] = []
            full_y: List[List[torch.Tensor]] = []
            full_eta: List[List[float]] = []
            for l in range(self.num_ttt_layers):
                ez, ey, ee = self._assemble_existing_chunks(l, existing_pids)
                full_z.append(ez + z_chunks_all[l])
                full_y.append(ey + y_chunks_all[l])
                full_eta.append(ee + eta_all[l])
            old_anchor = meta.anchor_id
            new_anchor = self._materialize_chunks_into_anchor(
                base_anchor_id=old_anchor,
                z_chunks_by_layer=full_z,
                y_chunks_by_layer=full_y,
                eta_by_layer=full_eta,
                new_row_norms=new_row_norms,
                prefix_key=prefix_key,
            )
            self.anchor_pool.release(old_anchor)
            meta.anchor_id = new_anchor
            meta.mode = "primal"
            meta.norm_sq_history.clear()
            self.page_pool.anchor_ids[slot_id] = new_anchor
            self._sync_req_slab_id(meta)
            for p in range(existing_committed):
                self.page_pool.decref(meta.assigned_pages[p])
            meta.assigned_pages = meta.assigned_pages[existing_committed:]
            meta.last_known_committed = 0
            self.page_pool.num_committed_pages[slot_id] = 0
            self._sync_slot_page_table(meta)
            self.ensure_staging_capacity([req_id], lookahead=2)
        elif num_full_chunks > 0:
            self._write_full_chunks_to_pool(
                req_id, meta, existing_committed, z_chunks_all, y_chunks_all, eta_all, num_full_chunks
            )
            if norm_sq_history_add:
                meta.norm_sq_history.extend(norm_sq_history_add)
            else:
                meta.norm_sq_history.append([t.clone() for t in new_row_norms])

        if rem > 0:
            self._stage_partial_tail(req_id, slot_id, z_tail_by_layer, t_tail_by_layer, rem)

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
    ) -> torch.Tensor:
        B = z_batch.shape[0]
        if single_anchor_id is not None:
            entry = self.anchor_pool.get(single_anchor_id)
            if single_anchor_id == 0 or not entry.is_delta_fp32:
                primal_out_f32 = torch.matmul(z_batch, entry.layer_tensors[layer_idx].T).float()
            else:
                primal_out_f32 = (
                    torch.matmul(z_batch, self.w_down_0[layer_idx].T).float()
                    + torch.matmul(z_batch.float(), entry.layer_tensors[layer_idx].T)
                )
        elif multi_anchor_graph_safe:
            self._enable_anchor_slab_if_needed()
            assert self.anchor_slab is not None
            primal_out_f32 = paged_anchor_bf16_readout(
                z_batch, self.anchor_slab[layer_idx], self.page_pool.anchor_slab_ids, slot_ids,
                out_dtype=torch.float32, force_pytorch=force_pytorch,
            )
            if self.delta_slab is not None:
                primal_out_f32 = primal_out_f32 + paged_primal_fp32_readout(
                    z_batch, self.delta_slab[layer_idx], slot_ids,
                    index_map=self.page_pool.anchor_slab_ids,
                    out_dtype=torch.float32, force_pytorch=force_pytorch,
                )
        else:
            slots_list = slot_ids.tolist()
            anchor_groups: Dict[int, List[int]] = {}
            for b_idx, s in enumerate(slots_list):
                aid = self._requests[self._slot_to_req[int(s)]].anchor_id
                anchor_groups.setdefault(aid, []).append(b_idx)
            primal_out_f32 = torch.empty((B, self.config.d_model), device=self.device, dtype=torch.float32)
            for aid, b_indices in anchor_groups.items():
                idx_t = torch.tensor(b_indices, device=self.device, dtype=torch.long)
                primal_out_f32.index_copy_(0, idx_t, self._primal_readout_single(layer_idx, aid, z_batch.index_select(0, idx_t)))

        use_triton = TRITON_AVAILABLE and not force_pytorch and z_batch.is_cuda
        if use_triton:
            self._used_triton_kernel = True
        else:
            self._used_pytorch_fallback = True

        u_f32 = flash_dual_ttt(
            z=z_batch,
            z_pages=self.page_pool.z_pages[layer_idx],
            y_pages=self.page_pool.y_pages[layer_idx],
            eta_pages=self.page_pool.eta_pages[layer_idx],
            page_table=self.page_pool.page_table,
            num_committed_pages=self.page_pool.num_committed_pages,
            slot_ids=slot_ids,
            subpages_per_chunk=self.page_pool.subpages_per_chunk,
            split_t=recommended_split_t(B),
            block_t=self.config.block_t,
            block_k=self.config.block_k,
            block_v=self.config.block_v,
            partial_buf=self.page_pool.partial_flat,
            out_buf=self.page_pool.dual_out_buf,
            out_dtype=torch.float32,
            force_pytorch=force_pytorch,
        )

        if self.ttt_update_mode == "closed_form_ridge":
            dual_contrib_f32 = u_f32
        else:
            pw_f32 = self.proj_w_fp32[layer_idx]
            if pw_f32 is not None:
                dual_contrib_f32 = torch.matmul(u_f32, pw_f32)
            elif self.proj_w[layer_idx] is not None:
                dual_contrib_f32 = torch.matmul(u_f32.to(self.dtype), self.proj_w[layer_idx]).float()
            else:
                dual_contrib_f32 = u_f32

        unscaled = primal_out_f32 + dual_contrib_f32
        out = self._apply_norm_preserve(layer_idx, slot_ids, unscaled).to(z_batch.dtype)

        if self.ttt_update_mode != "closed_form_ridge":
            next_token_stage_update(
                z_cur=z_batch,
                t_cur=t_batch,
                z_pages=self.page_pool.z_pages[layer_idx],
                y_pages=self.page_pool.y_pages[layer_idx],
                page_table=self.page_pool.page_table,
                num_committed_pages=self.page_pool.num_committed_pages,
                chunk_pos=self.page_pool.chunk_pos,
                slot_ids=slot_ids,
                chunk_size=self.config.chunk_size,
                write_y=True,
                advance_state=advance_state,
                force_pytorch=force_pytorch,
            )
        return out

    def finish_decode_step(
        self,
        slot_ids: torch.Tensor,
        *,
        in_cuda_graph: bool = False,
    ) -> torch.Tensor:
        if self.ttt_update_mode == "closed_form_ridge":
            committed_mask = torch.zeros((slot_ids.shape[0],), device=self.device, dtype=torch.bool)
            if not in_cuda_graph:
                slots_l = slot_ids.to(torch.long)
                prev_committed = self.page_pool.num_committed_pages.index_select(0, slots_l)
                n_dual = int((prev_committed > 0).sum().item())
                self._round1plus["dual_decode_steps"] += n_dual
                self._round1plus["primal_decode_steps"] += int(slot_ids.shape[0]) - n_dual
            return committed_mask
        slots_l = slot_ids.to(torch.long)
        prev_committed = None if in_cuda_graph else self.page_pool.num_committed_pages.index_select(0, slots_l)
        committed_mask = advance_chunk_pointers(
            num_committed_pages=self.page_pool.num_committed_pages,
            chunk_pos=self.page_pool.chunk_pos,
            slot_ids=slot_ids,
            chunk_size=self.config.chunk_size,
            subpages_per_chunk=self.page_pool.subpages_per_chunk,
        )
        if in_cuda_graph:
            return committed_mask

        assert prev_committed is not None
        n_dual = int((prev_committed > 0).sum().item())
        self._round1plus["dual_decode_steps"] += n_dual
        self._round1plus["primal_decode_steps"] += int(slot_ids.shape[0]) - n_dual

        b_indices = torch.nonzero(committed_mask, as_tuple=False).flatten().tolist()
        if b_indices:
            self._round1plus["zero_flop_commits"] += len(b_indices)
            sub = self.page_pool.subpages_per_chunk
            C = self.config.chunk_size
            for b in b_indices:
                slot = int(slot_ids[b].item())
                rid = self._slot_to_req.get(slot)
                if rid is None:
                    continue
                meta = self._requests[rid]
                new_m = int(self.page_pool.num_committed_pages[slot].item())
                meta.last_known_committed = new_m
                prior_pids = [
                    int(self.page_pool.page_table[slot, p].item()) for p in range(new_m - sub)
                ]
                cur_pids = [
                    int(self.page_pool.page_table[slot, new_m - sub + s].item()) for s in range(sub)
                ]
                snap_norms: List[torch.Tensor] = []
                for l in range(self.num_ttt_layers):
                    if sub == 1:
                        z_c = self.page_pool.z_pages[l, cur_pids[0]]
                        y_c = self.page_pool.y_pages[l, cur_pids[0]]
                    else:
                        z_c = torch.cat([self.page_pool.z_pages[l, p] for p in cur_pids], dim=0)
                        y_c = torch.cat([self.page_pool.y_pages[l, p] for p in cur_pids], dim=0)

                    if C > 1:
                        eta_c, v_valid = self._compute_eta_for_ntp_chunk(l, z_c[:-1], y_c[:-1])
                        if self.config.ttt_inner_opt == "specnorm":
                            self._round1plus["specnorm_commits"] += 1
                    else:
                        eta_c = 0.0
                        v_valid = y_c[:0].float()

                    for p in cur_pids:
                        self.page_pool.eta_pages[l, p] = float(eta_c)

                    if self.config.ttt_norm_preserve and C > 1:
                        ez, ey, ee = self._assemble_existing_chunks(l, prior_pids)
                        y_unscaled = self._eval_dual_unscaled(
                            l, meta.anchor_id, z_c[:-1], ez, ey, ee
                        )
                        new_nsq = dual_update_row_norm_sq(
                            self.row_norm_sq[l, slot], z_c[:-1], v_valid, y_unscaled, eta_c
                        )
                        self.row_norm_sq[l, slot].copy_(new_nsq)
                    snap_norms.append(self.row_norm_sq[l, slot].clone())
                meta.norm_sq_history.append(snap_norms)
        return committed_mask

    def decode_step(
        self,
        req_ids: Sequence[int],
        z_by_layer: Sequence[torch.Tensor],
        t_by_layer: Sequence[torch.Tensor],
        *,
        force_pytorch: bool = False,
    ) -> List[torch.Tensor]:
        self.ensure_staging_capacity(req_ids, lookahead=2)
        slots = [self._get_meta(rid).slot_id for rid in req_ids]
        slot_ids = torch.tensor(slots, device=self.device, dtype=torch.int32)
        unique_anchors = {self._requests[rid].anchor_id for rid in req_ids}
        single_anchor = next(iter(unique_anchors)) if len(unique_anchors) == 1 else None
        outs = [
            self.decode_layer_step(
                layer_idx=l,
                z_batch=z_by_layer[l].to(device=self.device, dtype=self.dtype),
                t_batch=t_by_layer[l].to(device=self.device, dtype=self.dtype),
                slot_ids=slot_ids,
                single_anchor_id=single_anchor,
                advance_state=False,
                force_pytorch=force_pytorch,
            )
            for l in range(self.num_ttt_layers)
        ]
        self.finish_decode_step(slot_ids, in_cuda_graph=False)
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
        anchor_counts: Dict[int, int] = {}
        for m in self._requests.values():
            anchor_counts[m.anchor_id] = anchor_counts.get(m.anchor_id, 0) + 1
        sub = self.page_pool.subpages_per_chunk
        promoted: List[int] = []
        for rid in req_ids:
            meta = self._get_meta(rid)
            m = int(self.page_pool.num_committed_pages[meta.slot_id].item())
            committed_tokens = (m // sub) * self.config.chunk_size
            if self.config.should_promote_to_primal(
                committed_tokens,
                batch_sharing_anchor=anchor_counts.get(meta.anchor_id, 1),
                remaining_expected_steps=remaining_expected_steps,
                promo_latency_ms=promo_latency_ms,
                saved_ms_per_step=saved_ms_per_step,
                vram_util_frac=vram_util_frac,
            ):
                self.promote_to_primal(rid)
                promoted.append(rid)
        return promoted

    def promote_to_primal(
        self,
        req_id: int,
        *,
        register_prefix_key: Optional[Tuple[Any, ...]] = None,
    ) -> int:
        meta = self._get_meta(req_id)
        slot = meta.slot_id
        m = int(self.page_pool.num_committed_pages[slot].item())
        if m == 0:
            return meta.anchor_id
        committed_pids = [int(self.page_pool.page_table[slot, p].item()) for p in range(m)]
        z_chunks: List[List[torch.Tensor]] = []
        y_chunks: List[List[torch.Tensor]] = []
        eta_chunks: List[List[float]] = []
        for l in range(self.num_ttt_layers):
            zc, yc, ec = self._assemble_existing_chunks(l, committed_pids)
            z_chunks.append(zc)
            y_chunks.append(yc)
            eta_chunks.append(ec)
        cur_norms = [self.row_norm_sq[l, slot].clone() for l in range(self.num_ttt_layers)]
        old_anchor = meta.anchor_id
        new_anchor = self._materialize_chunks_into_anchor(
            base_anchor_id=old_anchor,
            z_chunks_by_layer=z_chunks,
            y_chunks_by_layer=y_chunks,
            eta_by_layer=eta_chunks,
            new_row_norms=cur_norms,
            prefix_key=register_prefix_key,
        )
        self.anchor_pool.release(old_anchor)
        meta.anchor_id = new_anchor
        meta.mode = "primal"
        meta.norm_sq_history.clear()
        self.page_pool.anchor_ids[slot] = new_anchor
        self._sync_req_slab_id(meta)
        for p in range(m):
            self.page_pool.decref(meta.assigned_pages[p])
        meta.assigned_pages = meta.assigned_pages[m:]
        meta.last_known_committed = 0
        self.page_pool.num_committed_pages[slot] = 0
        self._sync_slot_page_table(meta)
        self.ensure_staging_capacity([req_id], lookahead=2)
        self._round1plus["promotions"] += 1
        return new_anchor

    def fork_request(self, src_id: int, dst_id: int, *, reserve_pages: Optional[int] = None) -> int:
        if dst_id in self._requests:
            raise ValueError(f"Destination request {dst_id} already exists")
        src = self._get_meta(src_id)
        src_slot = src.slot_id
        dst_slot = self._free_slots.pop()
        m = int(self.page_pool.num_committed_pages[src_slot].item())
        pos = int(self.page_pool.chunk_pos[src_slot].item())
        p_size = self.page_pool.page_size
        sub = self.page_pool.subpages_per_chunk
        self.anchor_pool.acquire(src.anchor_id)

        if sub == 1:
            extra_reserve = 2 if reserve_pages is None else int(reserve_pages)
            shared = list(src.assigned_pages[:m])
            for pid in shared:
                self.page_pool.incref(pid)
            dst_staging = self.page_pool.alloc_page()
            assigned = shared + [dst_staging]
            for _ in range(max(0, extra_reserve - 1)):
                assigned.append(self.page_pool.alloc_page())
            if pos > 0:
                src_staging = src.assigned_pages[m]
                self.page_pool.z_pages[:, dst_staging, :pos].copy_(self.page_pool.z_pages[:, src_staging, :pos])
                if pos >= 2:
                    self.page_pool.y_pages[:, dst_staging, : pos - 1].copy_(
                        self.page_pool.y_pages[:, src_staging, : pos - 1]
                    )
        else:
            extra_reserve = 1 if reserve_pages is None else int(reserve_pages)
            full_staging_subs = pos // p_size
            sub_rem = pos % p_size
            if self.config.ttt_inner_opt == "specnorm":
                # specnorm writes data-dependent eta = lr / sigma onto every subpage at chunk commit;
                # isolate all uncommitted staging subpages while keeping committed [0:m) shared.
                share_subs = 0
            else:
                isolate_prev = pos >= 1 and sub_rem < 2 and full_staging_subs > 0
                share_subs = full_staging_subs - 1 if isolate_prev else full_staging_subs
            shared = list(src.assigned_pages[: m + share_subs])
            for pid in shared:
                self.page_pool.incref(pid)
            assigned = list(shared)
            for s_i in range(share_subs, full_staging_subs):
                sp = src.assigned_pages[m + s_i]
                dp = self.page_pool.alloc_page()
                self.page_pool.z_pages[:, dp].copy_(self.page_pool.z_pages[:, sp])
                self.page_pool.y_pages[:, dp].copy_(self.page_pool.y_pages[:, sp])
                assigned.append(dp)
            dp_act = self.page_pool.alloc_page()
            assigned.append(dp_act)
            if sub_rem > 0:
                sp_act = src.assigned_pages[m + full_staging_subs]
                self.page_pool.z_pages[:, dp_act, :sub_rem].copy_(self.page_pool.z_pages[:, sp_act, :sub_rem])
                self.page_pool.y_pages[:, dp_act, :sub_rem].copy_(self.page_pool.y_pages[:, sp_act, :sub_rem])
            for _ in range(max(0, extra_reserve - 1)):
                assigned.append(self.page_pool.alloc_page())

        self.row_norm_sq[:, dst_slot].copy_(self.row_norm_sq[:, src_slot])
        dst_meta = _TTTNTPReqMeta(
            req_id=dst_id,
            slot_id=dst_slot,
            anchor_id=src.anchor_id,
            assigned_pages=assigned,
            last_known_committed=m,
            prefix_key=src.prefix_key,
            mode=src.mode,
            norm_sq_history=[[t.clone() for t in row] for row in src.norm_sq_history],
        )
        self._requests[dst_id] = dst_meta
        self._slot_to_req[dst_slot] = dst_id
        self.page_pool.num_committed_pages[dst_slot] = m
        self.page_pool.anchor_ids[dst_slot] = src.anchor_id
        self._sync_req_slab_id(dst_meta)
        self.page_pool.chunk_pos[dst_slot] = pos
        self._sync_slot_page_table(dst_meta)
        self._round1plus["forks"] += 1
        return dst_slot

    def rollback_request(self, req_id: int, to_page_count: int) -> None:
        meta = self._get_meta(req_id)
        slot = meta.slot_id
        sub = self.page_pool.subpages_per_chunk
        cur_m = int(self.page_pool.num_committed_pages[slot].item())
        if to_page_count < 0 or to_page_count > cur_m or to_page_count % sub != 0:
            raise ValueError(f"Invalid rollback to_page_count={to_page_count} (cur={cur_m}, sub={sub})")
        for p in range(to_page_count, cur_m):
            self.page_pool.decref(meta.assigned_pages[p])
        meta.assigned_pages = meta.assigned_pages[:to_page_count] + meta.assigned_pages[cur_m:]
        meta.last_known_committed = to_page_count
        self.page_pool.num_committed_pages[slot] = to_page_count
        self.page_pool.chunk_pos[slot] = 0

        target_chunks = to_page_count // sub
        meta.norm_sq_history = meta.norm_sq_history[:target_chunks]
        if target_chunks > 0 and len(meta.norm_sq_history) >= target_chunks:
            restore_norms = meta.norm_sq_history[target_chunks - 1]
        else:
            restore_norms = self._anchor_row_norm_sq.get(
                meta.anchor_id, [self.init_norm_sq[l] for l in range(self.num_ttt_layers)]
            )
        for l in range(self.num_ttt_layers):
            self.row_norm_sq[l, slot].copy_(restore_norms[l])

        self._sync_slot_page_table(meta)
        self.ensure_staging_capacity([req_id], lookahead=2)
        self._round1plus["rollbacks"] += 1

    def free_request(self, req_id: int) -> None:
        meta = self._requests.pop(req_id, None)
        if meta is None:
            return
        self._slot_to_req.pop(meta.slot_id, None)
        self.anchor_pool.release(meta.anchor_id)
        for pid in meta.assigned_pages:
            self.page_pool.decref(pid)
        self.page_pool.num_committed_pages[meta.slot_id] = 0
        self.page_pool.chunk_pos[meta.slot_id] = 0
        self.page_pool.anchor_ids[meta.slot_id] = 0
        self.page_pool.anchor_slab_ids[meta.slot_id] = 0
        self._sync_slab_evictions()
        self._free_slots.append(meta.slot_id)

    def get_effective_weight_fp32(self, req_id: int, layer_idx: int) -> torch.Tensor:
        """Reconstruct unscaled FP32 effective W_down (for audit)."""
        meta = self._get_meta(req_id)
        entry = self.anchor_pool.get(meta.anchor_id)
        if meta.anchor_id == 0 or not entry.is_delta_fp32:
            w = entry.layer_tensors[layer_idx].float().clone()
        else:
            w = self.w_down_0[layer_idx].float() + entry.layer_tensors[layer_idx].float()
        m = int(self.page_pool.num_committed_pages[meta.slot_id].item())
        preprojected = self.ttt_update_mode == "closed_form_ridge"
        for p in range(m):
            pid = int(self.page_pool.page_table[meta.slot_id, p].item())
            zp = self.page_pool.z_pages[layer_idx, pid].float()
            yp = self.page_pool.y_pages[layer_idx, pid].float()
            eta = float(self.page_pool.eta_pages[layer_idx, pid].item())
            if eta == 0.0:
                continue
            vp = yp if preprojected else self._project_target(layer_idx, yp)
            w = w + eta * (vp.T @ zp)
        return w

    def get_telemetry(self) -> Dict[str, Any]:
        if self._used_triton_kernel and not self._used_pytorch_fallback:
            actual_path = "triton_flash_dual_ttt"
        elif self._used_triton_kernel and self._used_pytorch_fallback:
            actual_path = "mixed_triton_and_pytorch"
        elif self._used_pytorch_fallback:
            actual_path = "pytorch_dual_fallback"
        else:
            actual_path = "triton_ready" if (TRITON_AVAILABLE and self.device.type == "cuda") else "pytorch_ready"
        return {
            "mode": "ttt_ntp",
            "ttt_update_mode": self.ttt_update_mode,
            "inner_opt": self.config.ttt_inner_opt,
            "norm_preserve": (
                self.ridge_norm_preserve
                if self.ttt_update_mode == "closed_form_ridge"
                else self.config.ttt_norm_preserve
            ),
            "ridge_last_delta_alloc_bytes": int(self.ridge_last_delta_alloc_bytes),
            "ridge_layer_stats": [dict(s) for s in self.ridge_layer_stats],
            "round0": dict(self._round0),
            "round1plus": dict(self._round1plus),
            "actual_execution_path": actual_path,
            "active_requests": len(self._requests),
            "page_pool": {
                "used_pages": self.page_pool.num_used_pages,
                "free_pages": self.page_pool.num_free_pages,
                "pool_size": self.page_pool.pool_size,
                "physical_page_size": self.page_pool.page_size,
                "subpages_per_chunk": self.page_pool.subpages_per_chunk,
                "pool_bytes": self.page_pool.memory_bytes(),
            },
            "anchor_pool": self.anchor_pool.stats(),
            "row_norm_sq_bytes": self.row_norm_sq.numel() * self.row_norm_sq.element_size(),
        }
