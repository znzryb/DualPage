"""Zero-retraining Select-TTT (arXiv:2610.36794v1 §4.1–4.3) for DualPage.

Provides blockwise FP32 log-sum-exp normalization over the frozen LM head
(never materializing `[S, V]`), direct query-token logit scoring (Eq. 7–9, 12–13),
temperature-scaled softmax multipliers with optional sparse top-k chunk masking
(Eq. 10), an exact full-vocab audit reference, and zero-copy integration with
DualPage's shared Dual chain (`set_shared_dual_chain`).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_doc_lse_and_normed_h(
    model: nn.Module,
    hidden_pre_norm: torch.Tensor,
    chunk_size: int = 256,
    *,
    vocab_block_size: int = 8192,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute final-normed document hidden states and exact FP32 blockwise LSE.

    Uses both sequence chunking (`chunk_size`) and vocabulary tiling
    (`vocab_block_size`) so peak activation memory is `O(chunk_size * vocab_block_size)`
    instead of `O(S * V)` (arXiv:2610.36794v1 Eq. 11).

    Args:
        model: HF causal LM exposing `model.model.norm` and `model.lm_head`.
        hidden_pre_norm: `[S, d_model]` or `[1, S, d_model]` pre-final-RMSNorm states.
        chunk_size: token block size along sequence length `S`.
        vocab_block_size: vocabulary slice width along `V`.

    Returns:
        `(normed_h, doc_lse)`:
            - `normed_h`: `[S, d_model]` tensor on the same device/dtype as `hidden_pre_norm`.
            - `doc_lse`: `[S]` FP32 exact `logsumexp(lm_head(normed_h), dim=-1)`.
    """
    if hidden_pre_norm.ndim == 3:
        if hidden_pre_norm.shape[0] != 1:
            raise ValueError(
                f"Expected batch size 1 for 3D hidden_pre_norm, got {tuple(hidden_pre_norm.shape)}"
            )
        h_2d = hidden_pre_norm[0]
    elif hidden_pre_norm.ndim == 2:
        h_2d = hidden_pre_norm
    else:
        raise ValueError(
            f"Expected 2D or 3D hidden_pre_norm, got shape {tuple(hidden_pre_norm.shape)}"
        )

    S = int(h_2d.shape[0])
    if S == 0:
        return h_2d.clone(), h_2d.new_empty((0,), dtype=torch.float32)

    norm_module = model.model.norm
    lm_head = model.lm_head
    w_lm = lm_head.weight
    b_lm = getattr(lm_head, "bias", None)
    V = int(w_lm.shape[0])

    with torch.no_grad():
        normed_h = norm_module(h_2d)
        doc_lse = torch.empty((S,), device=normed_h.device, dtype=torch.float32)
        seq_step = max(1, int(chunk_size))
        v_step = max(1, int(vocab_block_size))

        for s0 in range(0, S, seq_step):
            s1 = min(S, s0 + seq_step)
            h_blk = normed_h[s0:s1].to(device=w_lm.device, dtype=w_lm.dtype)
            blk_lse: Optional[torch.Tensor] = None
            for v0 in range(0, V, v_step):
                v1 = min(V, v0 + v_step)
                logits_v = torch.matmul(h_blk, w_lm[v0:v1].T).float()
                if b_lm is not None:
                    logits_v = logits_v + b_lm[v0:v1].float()
                part_lse = torch.logsumexp(logits_v, dim=-1)
                blk_lse = part_lse if blk_lse is None else torch.logaddexp(blk_lse, part_lse)
            assert blk_lse is not None
            doc_lse[s0:s1].copy_(blk_lse.to(doc_lse.device))

    return normed_h, doc_lse


def _pool_chunk_ce(
    ce_chunk: torch.Tensor,
    rho: float,
    pool_strategy: str,
) -> torch.Tensor:
    """Pool per-token query CE `[C]` into a single scalar relevance score (lower = better)."""
    c_len = int(ce_chunk.shape[0])
    if c_len == 0:
        raise ValueError("Cannot pool an empty chunk")
    if pool_strategy == "mean":
        return ce_chunk.mean()
    if pool_strategy in ("max", "min_ce"):
        return ce_chunk.min()
    if pool_strategy == "top_k_mean":
        if not (0.0 < float(rho) <= 1.0):
            raise ValueError(f"rho must be in (0, 1], got {rho}")
        k = max(1, min(c_len, int(math.ceil(float(rho) * c_len))))
        return torch.topk(ce_chunk, k=k, largest=False).values.mean()
    raise ValueError(
        f"Unknown pool_strategy {pool_strategy!r}; expected 'top_k_mean', 'mean', or 'max'"
    )


def score_chunks_for_query(
    normed_h: torch.Tensor,
    doc_lse: torch.Tensor,
    lm_head_weight: torch.Tensor,
    query_token_ids: Union[torch.Tensor, Sequence[int]],
    chunk_size: int,
    rho: float = 0.1,
    pool_strategy: str = "top_k_mean",
    *,
    lm_head_bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Score document chunks by query-token cross-entropy using Eq. (7)–(9), (12)–(13).

    Only the `Q` rows of `lm_head_weight` corresponding to `query_token_ids` are read,
    giving `O(S * d_model * Q)` compute and avoiding any `[S, V]` logits allocation.

    Returns:
        `[num_chunks]` FP32 tensor `s_i` (lower CE = more relevant to the query).
    """
    if normed_h.ndim == 3 and normed_h.shape[0] == 1:
        h_2d = normed_h[0]
    elif normed_h.ndim == 2:
        h_2d = normed_h
    else:
        raise ValueError(f"Expected 2D normed_h, got shape {tuple(normed_h.shape)}")

    if isinstance(query_token_ids, torch.Tensor):
        q_ids = query_token_ids.to(device=lm_head_weight.device, dtype=torch.long).view(-1)
    else:
        q_ids = torch.tensor(list(query_token_ids), device=lm_head_weight.device, dtype=torch.long)
    if q_ids.numel() == 0:
        raise ValueError("query_token_ids must be non-empty")

    c_size = int(chunk_size)
    if c_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    S = int(h_2d.shape[0])
    num_chunks = S // c_size
    if num_chunks == 0:
        return torch.empty((0,), device=h_2d.device, dtype=torch.float32)

    total_len = num_chunks * c_size
    h_f = h_2d[:total_len].to(device=lm_head_weight.device, dtype=torch.float32)
    lse_f = doc_lse[:total_len].to(device=lm_head_weight.device, dtype=torch.float32)

    w_q = lm_head_weight.index_select(0, q_ids).float()  # [Q, d_model]
    q_logits = torch.matmul(h_f, w_q.T)  # [total_len, Q]
    if lm_head_bias is not None:
        q_logits = q_logits + lm_head_bias.index_select(0, q_ids).float()[None, :]

    # Eq. (13): CE_hat_{i,c} = (1/Q) sum_{j=1}^Q [lse_{i,c} - (z_{i,c})_{q_j}]
    ce_per_tok = (lse_f[:, None] - q_logits).mean(dim=-1)  # [total_len]
    ce_chunks = ce_per_tok.view(num_chunks, c_size)

    scores = torch.stack(
        [_pool_chunk_ce(ce_chunks[i], rho=rho, pool_strategy=pool_strategy) for i in range(num_chunks)],
        dim=0,
    )
    return scores.to(device=h_2d.device, dtype=torch.float32)


def score_chunks_for_query_reference(
    normed_h: torch.Tensor,
    lm_head_weight: torch.Tensor,
    query_token_ids: Union[torch.Tensor, Sequence[int]],
    chunk_size: int,
    rho: float = 0.1,
    pool_strategy: str = "top_k_mean",
    *,
    lm_head_bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact full-vocabulary softmax reference for Select-TTT chunk scoring audit."""
    if normed_h.ndim == 3 and normed_h.shape[0] == 1:
        h_2d = normed_h[0]
    elif normed_h.ndim == 2:
        h_2d = normed_h
    else:
        raise ValueError(f"Expected 2D normed_h, got shape {tuple(normed_h.shape)}")

    if isinstance(query_token_ids, torch.Tensor):
        q_ids = query_token_ids.to(device=lm_head_weight.device, dtype=torch.long).view(-1)
    else:
        q_ids = torch.tensor(list(query_token_ids), device=lm_head_weight.device, dtype=torch.long)
    if q_ids.numel() == 0:
        raise ValueError("query_token_ids must be non-empty")

    c_size = int(chunk_size)
    num_chunks = int(h_2d.shape[0]) // c_size
    if num_chunks == 0:
        return torch.empty((0,), device=h_2d.device, dtype=torch.float32)

    total_len = num_chunks * c_size
    logits = torch.matmul(h_2d[:total_len].float(), lm_head_weight.float().T)
    if lm_head_bias is not None:
        logits = logits + lm_head_bias.float()[None, :]
    log_probs = F.log_softmax(logits, dim=-1)  # [total_len, V]
    q_log_probs = log_probs.index_select(1, q_ids)  # [total_len, Q]
    ce_per_tok = -q_log_probs.mean(dim=-1)
    ce_chunks = ce_per_tok.view(num_chunks, c_size)

    scores = torch.stack(
        [_pool_chunk_ce(ce_chunks[i], rho=rho, pool_strategy=pool_strategy) for i in range(num_chunks)],
        dim=0,
    )
    return scores.to(device=h_2d.device, dtype=torch.float32)


def count_skipped_chunks(multipliers_or_etas: torch.Tensor) -> Dict[str, Any]:
    """Count exact zero-skipped chunks from a 1D/2D multiplier or effective-eta tensor."""
    t = multipliers_or_etas.detach()
    total = int(t.numel())
    if total == 0:
        return {
            "zero_skipped_chunks": 0,
            "total_candidate_chunks": 0,
            "effective_skip_ratio": 0.0,
        }
    skipped = int((t == 0.0).sum().item())
    return {
        "zero_skipped_chunks": skipped,
        "total_candidate_chunks": total,
        "effective_skip_ratio": float(skipped) / float(total),
    }


def compute_select_ttt_multipliers(
    chunk_scores: torch.Tensor,
    temperature: float = 1.0,
    top_k_chunks: Optional[int] = None,
    ttt_lr: float = 1.0,
    *,
    max_cap: Optional[float] = None,
    renormalize: bool = True,
    hard_threshold: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert chunk CE scores `s` into Select-TTT multipliers and effective learning rates.

    Matches arXiv:2610.36794v1 Eq. (10):
        `lambda_i = N * softmax(-s / temperature)_i`
    When `top_k_chunks` is set and `< N`, keeps only the `top_k_chunks` lowest-CE
    chunks (setting all others to `0.0`), optionally renormalizing the kept weights
    to sum to `N` (`renormalize=True`).
    When `hard_threshold` is set, zeros multipliers strictly below `hard_threshold`
    while always retaining at least 1 chunk (lowest CE / highest multiplier) among
    eligible candidates if all would otherwise be zeroed. Re-normalizes kept weights
    to sum to `N` when `renormalize=True`.

    Returns:
        `(multipliers, effective_etas)` both FP32 tensors of shape `[N]`.
        Use `count_skipped_chunks(multipliers)` to inspect exact zero-skip stats.
    """
    s = chunk_scores.float().view(-1)
    N = int(s.shape[0])
    if N == 0:
        empty = s.new_empty((0,), dtype=torch.float32)
        return empty, empty
    if float(temperature) <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    if hard_threshold is not None:
        thr = float(hard_threshold)
        if not math.isfinite(thr) or thr < 0.0:
            raise ValueError(
                f"hard_threshold must be a finite non-negative float, got {hard_threshold}"
            )
    else:
        thr = None

    logits = -s / float(temperature)
    if top_k_chunks is not None and int(top_k_chunks) < N:
        k = int(top_k_chunks)
        if k <= 0:
            zeros = torch.zeros((N,), device=s.device, dtype=torch.float32)
            return zeros, zeros
        _, keep_idx = torch.topk(s, k=k, largest=False)
        keep_mask = torch.zeros((N,), device=s.device, dtype=torch.bool)
        keep_mask[keep_idx] = True
        if renormalize:
            masked_logits = logits.masked_fill(~keep_mask, -float("inf"))
            weights = torch.softmax(masked_logits, dim=0) * float(N)
        else:
            weights = torch.softmax(logits, dim=0) * float(N)
            weights = torch.where(keep_mask, weights, torch.zeros_like(weights))
    else:
        keep_mask = torch.ones((N,), device=s.device, dtype=torch.bool)
        weights = torch.softmax(logits, dim=0) * float(N)

    if thr is not None:
        cand_mask = keep_mask & (weights >= thr)
        if not bool(cand_mask.any().item()):
            # Always keep at least 1 chunk: lowest CE (highest multiplier) among keep_mask
            masked_s = s.masked_fill(~keep_mask, float("inf"))
            best_idx = torch.argmin(masked_s)
            cand_mask = torch.zeros((N,), device=s.device, dtype=torch.bool)
            cand_mask[best_idx] = True
        if renormalize:
            masked_logits = logits.masked_fill(~cand_mask, -float("inf"))
            weights = torch.softmax(masked_logits, dim=0) * float(N)
        else:
            weights = torch.where(cand_mask, weights, torch.zeros_like(weights))

    if max_cap is not None:
        weights = torch.clamp(weights, min=0.0, max=float(max_cap))

    effective_etas = weights * float(ttt_lr)
    return weights, effective_etas


def attach_query_to_shared_dual_doc(
    engine: Any,
    doc_req_id: int,
    query_req_id: int,
    query_token_ids: Union[torch.Tensor, Sequence[int]],
    normed_h: torch.Tensor,
    doc_lse: torch.Tensor,
    *,
    temperature: float = 1.0,
    rho: float = 0.1,
    pool_strategy: str = "top_k_mean",
    top_k_chunks: Optional[int] = None,
    max_cap: Optional[float] = None,
    renormalize: bool = True,
    hard_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """Attach a new query to a shared Dual-mode document with zero doc re-prefill.

    Computes query-conditioned multipliers via Eq. (7)–(13), shares the document's
    physical Dual pages via O(1) refcounts (and shared KV prefix if enabled), and
    installs `effective_etas = ttt_lr * lambda` into `slot_eta_table`.
    """
    if engine.backend_name != "dualpage":
        raise RuntimeError(
            f"attach_query_to_shared_dual_doc requires backend='dualpage', got {engine.backend_name!r}"
        )
    scores = score_chunks_for_query(
        normed_h=normed_h,
        doc_lse=doc_lse,
        lm_head_weight=engine.model.lm_head.weight,
        lm_head_bias=getattr(engine.model.lm_head, "bias", None),
        query_token_ids=query_token_ids,
        chunk_size=engine.config.chunk_size,
        rho=rho,
        pool_strategy=pool_strategy,
    )
    resolved_top_k = (
        engine.config.select_ttt_top_k_chunks if top_k_chunks is None else top_k_chunks
    )
    multipliers, eff_etas = compute_select_ttt_multipliers(
        chunk_scores=scores,
        temperature=temperature,
        top_k_chunks=resolved_top_k,
        ttt_lr=engine.config.ttt_lr,
        max_cap=max_cap,
        renormalize=renormalize,
        hard_threshold=hard_threshold,
    )
    skip_stats = count_skipped_chunks(multipliers)
    slots = engine.ttt_backend.set_shared_dual_chain(
        src_req_id=doc_req_id,
        dst_req_ids=[query_req_id],
        chunk_etas_by_req={query_req_id: eff_etas},
    )
    q_slot = slots[query_req_id]
    doc_slot = engine._get_slot(doc_req_id)
    if (
        getattr(engine, "shared_kv_cache", None) is not None
        and engine.shared_kv_cache.slot_prefix_key.get(doc_slot) is not None
    ):
        engine.shared_kv_cache.copy_slot(doc_slot, q_slot)
        engine.kv_cache.seq_lens[q_slot] = engine.kv_cache.seq_lens[doc_slot]
    else:
        engine.kv_cache.copy_slot(doc_slot, q_slot)
    return {
        "slot_id": q_slot,
        "chunk_scores": scores,
        "multipliers": multipliers,
        "effective_etas": eff_etas,
        "zero_skipped_chunks": skip_stats["zero_skipped_chunks"],
        "total_candidate_chunks": skip_stats["total_candidate_chunks"],
        "effective_skip_ratio": skip_stats["effective_skip_ratio"],
    }
