"""Round 2 M3: Continuous-Batching Serving Suite, 5 Workloads & Multi-Anchor Graph Audit.

Runs `ContinuousBatchingDriver` across ALL DualPage & fair `SharedPrefixKVCache` baselines:
1. `dualpage_cost_aware`
2. `dualpage_always_dual`
3. `dualpage_fixed_k1`
4. `dualpage_fixed_k2`
5. `dualpage_fixed_k4`
6. `cow_pllm_fp32`
7. `pllm_fp32`
8. `cow_rw_ttt_bf16`
9. `rw_ttt_bf16`
10. `static_qwen3`

Workloads (`--workload`):
- `w1_fork_chunks`: Shared prefix fork -> divergent suffixes crossing 0 -> 1 -> 2 -> 4
  committed chunks, WITH explicit phase-by-phase step latency breakdown.
- `w2_poisson_qps`: Poisson arrival QPS sweep (`--qps-list`) with ShareGPT/Agentic
  length distributions -> Goodput under `(ttft_slo_ms, tpot_slo_ms)`.
- `w3_tree_bo16`: Best-of-16 / Tree-of-Thoughts dynamic fork + mid-generation pruning.
- `w4_settlement_rollback`: Speculative rejection rollback (`reject_rate in [0.1, 0.2, 0.4]`)
  with real continued generation + exact post-rollback state-match audit vs reference.
- `w5_hetero_mixed`: Mixed short (<1 chunk) + long (4-8 chunks) heterogeneous batch
  under simulated VRAM pressure (`vram_util_frac=0.88`).
- `graph_audit`: Strict `torch.cuda.set_sync_debug_mode("error")` multi-anchor +
  live Dual->Primal promotion CUDA Graph audit (captures == 1, 0 recaptures).
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    append_jsonl,
    append_jsonl_gz,
    clear_cuda_memory,
    collect_run_metadata,
    get_peak_vram_mb,
    load_completed_keys,
    measure_latency_ms,
    write_json,
)
from r2_utils import (  # noqa: E402
    WallBudget,
    clone_config,
    dtype_from_str,
    extract_actual_path,
    extract_vram_breakdown,
    is_oom_error,
    load_shared_qwen3,
    parse_float_list,
    parse_str_list,
    rel_err_stats,
    release_model_obj,
)

from dualpage import (  # noqa: E402
    ContinuousBatchingDriver,
    DualPageConfig,
    Qwen3DualPageEngine,
    RequestSpec,
    get_kernel_telemetry,
    recommended_split_t,
)


BASELINE_SPECS: Dict[str, Dict[str, Any]] = {
    "dualpage_cost_aware": {"backend": "dualpage", "promotion_policy": "cost_aware", "fixed_merge_k": 2},
    "dualpage_always_dual": {"backend": "dualpage", "promotion_policy": "always_dual", "fixed_merge_k": 2},
    "dualpage_fixed_k1": {"backend": "dualpage", "promotion_policy": "fixed_k", "fixed_merge_k": 1},
    "dualpage_fixed_k2": {"backend": "dualpage", "promotion_policy": "fixed_k", "fixed_merge_k": 2},
    "dualpage_fixed_k4": {"backend": "dualpage", "promotion_policy": "fixed_k", "fixed_merge_k": 4},
    "cow_pllm_fp32": {"backend": "cow_pllm_fp32", "promotion_policy": "always_primal", "fixed_merge_k": 1},
    "pllm_fp32": {"backend": "pllm_fp32", "promotion_policy": "always_primal", "fixed_merge_k": 1},
    "cow_rw_ttt_bf16": {"backend": "cow_rw_ttt_bf16", "promotion_policy": "always_primal", "fixed_merge_k": 1},
    "rw_ttt_bf16": {"backend": "rw_ttt_bf16", "promotion_policy": "always_primal", "fixed_merge_k": 1},
    "static_qwen3": {"backend": "static_qwen3", "promotion_policy": "always_dual", "fixed_merge_k": 1},
}

DEFAULT_BASELINES: Tuple[str, ...] = tuple(BASELINE_SPECS.keys())


def _sample_poisson_arrivals(n_reqs: int, qps: float, step_dt_s: float, seed: int) -> List[int]:
    rng = random.Random(seed)
    t_s = 0.0
    steps: List[int] = []
    lam = max(0.01, float(qps))
    for i in range(n_reqs):
        if i > 0:
            t_s += rng.expovariate(lam)
        steps.append(int(math.floor(t_s / max(1e-4, step_dt_s))))
    return steps


def _resolve_phys_page_size(
    chunk_size: int,
    override: Optional[int],
    device: torch.device,
    synthetic: bool,
) -> int:
    """Default to P_phys=128 decoupled sub-chunk paging at C>=1024 on CUDA."""
    if override is not None:
        p = int(override)
        if p <= 0 or (chunk_size % p != 0):
            raise ValueError(f"chunk_size ({chunk_size}) must be divisible by physical_page_size ({p})")
        return p
    if device.type == "cuda" and not synthetic and chunk_size >= 1024:
        return 128
    return chunk_size


def _estimate_dualpage_pool_bytes(cfg: DualPageConfig, pool_pages: int, phys_size: int) -> int:
    """Exact BF16 z_pages + y_pages + FP32 eta_pages allocation size in bytes."""
    n_l = cfg.num_ttt_layers
    y_banks = 1 if cfg.ttt_target == "input_embed" else n_l
    z_bytes = n_l * pool_pages * phys_size * cfg.d_ff * 2
    y_bytes = y_banks * pool_pages * phys_size * cfg.d_model * 2
    eta_bytes = n_l * pool_pages * 4
    return int(z_bytes + y_bytes + eta_bytes)


def _compute_workload_pool_pages(
    specs: Sequence[RequestSpec],
    *,
    prefix_len: int,
    chunk_size: int,
    phys_size: int,
    max_conc: int,
    preset: str,
    base_cfg: DualPageConfig,
    prefix_promoted: bool = False,
) -> Tuple[int, int]:
    """Compute exact DualPage `(pool_pages, max_pages_per_req)` counting shared prefix ONCE.

    Returns worst-case physical pages needed across `max_conc` concurrent requests plus
    a tight `+2` staging/lookahead margin per active slot (never `+12 * B` padding!).
    Also enforces a preset-aware soft budget check on estimated DualPage pool bytes.
    """
    sub = max(1, chunk_size // phys_size)
    # Shared prefix counted ONCE when kept in Dual; 0 Dual pages needed when materialized as Primal anchor
    shared_prefix_pages = (
        0 if prefix_promoted else (((prefix_len + phys_size - 1) // phys_size) if prefix_len > 0 else 0)
    )
    priv_pages_list: List[int] = []
    for sp in specs:
        suf_toks = max(0, len(sp.prompt_ids) - prefix_len) if sp.prompt_ids is not None else 0
        priv_toks = suf_toks + max(0, sp.max_new_tokens)
        priv_pages_list.append((priv_toks + phys_size - 1) // phys_size)
    priv_pages_list.sort(reverse=True)
    top_conc_priv = sum(priv_pages_list[: max(1, max_conc)])
    max_priv_single = priv_pages_list[0] if priv_pages_list else sub
    # Per-slot staging lookahead (2 subpages covers active subpage + 1 lookahead commit)
    staging_margin = max_conc * 2 + 2
    pool_pages = max(8, shared_prefix_pages + top_conc_priv + staging_margin)
    max_pages_req = max(8, shared_prefix_pages + max_priv_single + max(2, sub) + 2)

    # Preset-aware pool cap so L4/A100/G4/H100 configs stay bounded cleanly
    cap_gib = {
        "cpu_smoke": 1.0,
        "l4_pilot": 6.0,
        "l4_gate": 6.0,
        "a100_control": 16.0,
        "g4_marathon": 32.0,
        "h100_marathon": 32.0,
    }.get(preset, 16.0)
    per_page_bytes = _estimate_dualpage_pool_bytes(base_cfg, 1, phys_size)
    if per_page_bytes > 0:
        max_cap_pages = max(8, int((cap_gib * (1024 ** 3)) // per_page_bytes))
        pool_pages = min(pool_pages, max_cap_pages)
    return int(pool_pages), int(max_pages_req)


def _preset_anchor_pool_size(preset: str, policy: str, max_batch_slots: int) -> int:
    """Right-size RadixAnchorPool lazily without wasting unused capacity on 22 GB L4."""
    if policy == "always_dual":
        return 4
    if preset in ("l4_pilot", "l4_gate"):
        return min(16, max(8, max_batch_slots + 2))
    return max(16, max_batch_slots + 8)


def _make_engine(
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: Sequence[torch.Tensor],
    proj_w: Sequence[Optional[torch.Tensor]],
    b_name: str,
    *,
    chunk_size: int,
    physical_page_size: int,
    max_batch_slots: int,
    max_kv_len: int,
    max_suffix_len: int,
    pool_pages: int,
    max_pages_per_req: int,
    preset: str,
    device: torch.device,
    dtype: torch.dtype,
    cost_aware_alpha: float = 1.0,
    shared_prefix_only: bool = True,
    static_kv_max_seq_len: Optional[int] = None,
) -> Qwen3DualPageEngine:
    spec = BASELINE_SPECS[b_name]
    cfg = clone_config(
        base_cfg,
        chunk_size=chunk_size,
        physical_page_size=physical_page_size,
        max_batch_size=max_batch_slots,
        anchor_pool_size=_preset_anchor_pool_size(preset, spec["promotion_policy"], max_batch_slots),
        page_pool_size=max(8, pool_pages),
        max_pages_per_request=max(8, max_pages_per_req),
        promotion_policy=spec["promotion_policy"],
        fixed_merge_k=spec["fixed_merge_k"],
        cost_aware_alpha=cost_aware_alpha,
        split_t=recommended_split_t(max(1, max_batch_slots - 2)),
    )
    eng = Qwen3DualPageEngine(
        model=model,
        config=cfg,
        conv_w_layers=conv_w,
        proj_w_layers=proj_w,
        backend=spec["backend"],
        max_kv_len=max_kv_len,
        device=device,
        dtype=dtype,
        shared_prefix_only=shared_prefix_only,
        static_kv_max_seq_len=static_kv_max_seq_len,
    )
    if shared_prefix_only:
        eng.register_shared_prefix_cache(max_suffix_len=max_suffix_len)
    return eng


def _warmup_engine_for_serving(
    eng: Qwen3DualPageEngine,
    *,
    prefix_len: int,
    chunk_size: int,
    max_conc: int,
    max_suffix_len: int,
    device: torch.device,
) -> bool:
    """Run 2 unmeasured prefill+decode warmup rounds using the same engine/shapes.

    Eliminates cold Triton JIT compile spikes (e.g., R2 `dualpage_cost_aware` on `w5_hetero_mixed`)
    and resets scratch state, peak VRAM stats, and round0/round1plus counters cleanly.
    """
    warm_key = ("__warmup__",)
    warm_owner_id = -900001
    warm_ids: List[int] = []
    p_len = max(1, min(int(prefix_len), int(chunk_size)))
    suf_len = max(1, min(16, max(1, int(max_suffix_len) - 8), max(1, int(chunk_size) // 4)))
    if eng.backend_name == "dualpage":
        pp = eng.ttt_backend.page_pool
        # Guarantee room for prefix pages + at least 1 staging page per scratch slot
        max_prefix_pages = max(1, pp.num_free_pages - max(2, int(max_conc)))
        p_len = min(p_len, max_prefix_pages * pp.page_size)
    warm_prefix = torch.randint(10, 200, (p_len,), device=device, dtype=torch.long)
    warm_suffix = torch.randint(10, 200, (suf_len,), device=device, dtype=torch.long)
    warm_tok = torch.randint(10, 200, (1,), device=device, dtype=torch.long)

    try:
        # Force Dual on dualpage so FlashDualTTT compiles even for cost_aware / fixed_k policies
        eng.attach_shared_prefix(
            warm_key,
            warm_prefix,
            owner_req_id=warm_owner_id,
            force_materialize_anchor=(eng.backend_name != "dualpage"),
        )
        warm_ids.append(warm_owner_id)

        # Match recommended_split_t(max_conc) on CUDA while staying lightweight on CPU
        target_b = 1 if max_conc <= 1 else (min(max_conc, 2) if device.type != "cuda" else max_conc)
        for i in range(1, target_b):
            if eng.backend_name == "dualpage":
                if not eng.ttt_backend._free_slots or eng.ttt_backend.page_pool.num_free_pages < 3:
                    break
            elif hasattr(eng.ttt_backend, "_free_slots") and not eng.ttt_backend._free_slots:
                break
            elif hasattr(eng, "_seq_free_slots") and not eng._seq_free_slots:
                break
            child_id = -900001 - i
            eng.fork_request(warm_owner_id, child_id)
            warm_ids.append(child_id)

        # 2 unmeasured prefill + decode warmup rounds (resetting scratch slot pointers between rounds)
        slot0 = eng._get_slot(warm_ids[0])
        for r_idx in range(2):
            if r_idx > 0:
                if eng.shared_kv_cache is not None:
                    eng.shared_kv_cache.suffix_lens[slot0] = 0
                eng.kv_cache.seq_lens[slot0] = p_len
                if eng.backend_name == "dualpage":
                    eng.ttt_backend.page_pool.chunk_pos[slot0] = 0
                    eng.ttt_backend.page_pool.t_hist[:, slot0].zero_()
                elif hasattr(eng.ttt_backend, "chunk_pos"):
                    eng.ttt_backend.chunk_pos[slot0] = 0
            if eng.shared_kv_cache is not None and suf_len < eng.shared_kv_cache.max_suffix_len:
                if eng.backend_name == "dualpage":
                    eng.prefill(warm_suffix, req_id=warm_ids[0], force_dual=True)
                else:
                    eng.prefill(warm_suffix, req_id=warm_ids[0])
            tok_b = warm_tok.expand(len(warm_ids)).contiguous()
            eng.decode_step(tok_b, warm_ids, use_cuda_graph=False)
        # Also compile single-request split_t(1) if target_b > 1
        if len(warm_ids) > 1:
            eng.decode_step(warm_tok, [warm_ids[0]], use_cuda_graph=False)
    finally:
        for wid in reversed(warm_ids):
            try:
                eng.free_request(wid)
            except Exception:
                pass
        if eng.shared_kv_cache is not None:
            eng.shared_kv_cache.prefix_k.pop(warm_key, None)
            eng.shared_kv_cache.prefix_v.pop(warm_key, None)
            eng.shared_kv_cache.prefix_len_map.pop(warm_key, None)
        tb = eng.ttt_backend
        if eng.backend_name == "dualpage" and tb is not None:
            tb.anchor_pool.evict_unreferenced()
            tb._sync_slab_evictions()
            for k in list(tb._round0.keys()):
                tb._round0[k] = 0
            for k in list(tb._round1plus.keys()):
                tb._round1plus[k] = 0
        elif tb is not None and isinstance(getattr(tb, "_prefix_index", None), dict):
            w_cid = tb._prefix_index.pop(warm_key, None)
            if w_cid is not None and w_cid != 0:
                cow_slots = getattr(tb, "_cow_slots", None)
                if isinstance(cow_slots, dict):
                    cow_slots.pop(w_cid, None)
            if hasattr(tb, "_cow_copies"):
                tb._cow_copies = 0
            if hasattr(tb, "_shared_anchor_reads"):
                tb._shared_anchor_reads = 0
            if hasattr(tb, "_rollback_snapshots"):
                tb._rollback_snapshots = 0

        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
    return True


def _run_w1_phase_breakdown(
    eng: Qwen3DualPageEngine,
    prefix_ids: torch.Tensor,
    chunk_size: int,
    batch_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Measure isolated decode step latency at committed_chunks in {0, 1, 2, 3, 4}."""
    p_key = ("w1_phase", int(prefix_ids.shape[0]))
    eng.attach_shared_prefix(
        p_key,
        prefix_ids,
        owner_req_id=0,
        force_materialize_anchor=(eng.config.promotion_policy != "always_dual"),
    )
    req_ids = list(range(1, batch_size + 1))
    for rid in req_ids:
        eng.fork_request(0, rid)

    phase_ms: Dict[str, float] = {}
    tok_b = torch.randint(10, 200, (batch_size,), device=device, dtype=torch.long)
    # Chunk tokens used to advance exactly 1 chunk between phases
    chunk_toks = torch.randint(10, 200, (chunk_size,), device=device, dtype=torch.long)
    for k in (0, 1, 2, 3, 4):
        if k > 0:
            for rid in req_ids:
                eng.prefill(chunk_toks, req_id=rid)
            if eng.backend_name == "dualpage" and eng.config.promotion_policy != "always_dual":
                eng.ttt_backend.maybe_promote_requests(req_ids, remaining_expected_steps=64)
        # Measure 3 decode steps without resetting chunk_pos drastically
        init_seq = eng.kv_cache.seq_lens.clone()
        init_suf = eng.shared_kv_cache.suffix_lens.clone() if eng.shared_kv_cache is not None else None
        init_cp = (
            eng.ttt_backend.page_pool.chunk_pos.clone()
            if eng.backend_name == "dualpage"
            else (eng.ttt_backend.chunk_pos.clone() if hasattr(eng.ttt_backend, "chunk_pos") else None)
        )

        def _s() -> None:
            eng.kv_cache.seq_lens.copy_(init_seq)
            if eng.shared_kv_cache is not None and init_suf is not None:
                eng.shared_kv_cache.suffix_lens.copy_(init_suf)
            if eng.backend_name == "dualpage":
                eng.ttt_backend.page_pool.chunk_pos.copy_(init_cp)
            elif hasattr(eng.ttt_backend, "chunk_pos") and init_cp is not None:
                eng.ttt_backend.chunk_pos.copy_(init_cp)
            eng.decode_step(tok_b, req_ids, use_cuda_graph=False)

        lat = measure_latency_ms(_s, warmup=1, iters=3 if device.type == "cuda" else 2)
        phase_ms[f"committed_{k}"] = lat["median_ms"]
    return phase_ms


def _run_rollback_state_audit(
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: Sequence[torch.Tensor],
    proj_w: Sequence[Optional[torch.Tensor]],
    *,
    chunk_size: int,
    physical_page_size: int,
    preset: str,
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, Any]:
    """Exact post-rollback state-match audit running reference & rollback engines SEQUENTIALLY."""
    clear_cuda_memory()
    sub = max(1, chunk_size // physical_page_size)
    p_len = 2 * chunk_size
    spec_len = chunk_size + 4
    cont_len = 8
    max_kv = p_len + spec_len + cont_len + 32
    needed_pages = ((p_len + spec_len + cont_len + physical_page_size - 1) // physical_page_size) + sub + 2
    max_pages_req = max(8, needed_pages + 2)

    prompt = torch.randint(10, 200, (p_len,), device=device, dtype=torch.long)
    spec_tokens = torch.randint(10, 200, (spec_len,), device=device, dtype=torch.long)
    cont_tokens = torch.randint(10, 200, (cont_len,), device=device, dtype=torch.long)

    # 1) Clean un-speculated reference run (closed before allocating eng_rb!)
    eng_ref = _make_engine(
        model, base_cfg, conv_w, proj_w, "dualpage_always_dual",
        chunk_size=chunk_size, physical_page_size=physical_page_size,
        max_batch_slots=2, max_kv_len=max_kv, max_suffix_len=max_kv,
        pool_pages=needed_pages, max_pages_per_req=max_pages_req,
        preset=preset, device=device, dtype=dtype,
        shared_prefix_only=False,
    )
    try:
        eng_ref.register_request(0, reserve_pages=max(2, sub))
        eng_ref.prefill(prompt, req_id=0)
        ref_weights_cpu = [
            eng_ref.ttt_backend.get_effective_weight_fp32(0, l).detach().cpu()
            for l in range(eng_ref.config.num_ttt_layers)
        ]
        ref_logits_cpu = [
            eng_ref.decode_step(t.view(1), [0])[0].detach().float().cpu()
            for t in cont_tokens
        ]
    finally:
        eng_ref.close()
        del eng_ref
        clear_cuda_memory()

    # 2) Speculative advance + O(1) rollback + continued decode
    eng_rb = _make_engine(
        model, base_cfg, conv_w, proj_w, "dualpage_always_dual",
        chunk_size=chunk_size, physical_page_size=physical_page_size,
        max_batch_slots=2, max_kv_len=max_kv, max_suffix_len=max_kv,
        pool_pages=needed_pages, max_pages_per_req=max_pages_req,
        preset=preset, device=device, dtype=dtype,
        shared_prefix_only=False,
    )
    try:
        eng_rb.register_request(0, reserve_pages=max(2, sub))
        eng_rb.prefill(prompt, req_id=0)
        saved_pages = eng_rb.ttt_backend.get_num_committed_pages(0)
        saved_kv_len = int(eng_rb.kv_cache.seq_lens[0].item())

        for t in spec_tokens:
            eng_rb.decode_step(t.view(1), [0])
        eng_rb.ttt_backend.rollback_request(0, saved_pages)
        eng_rb.kv_cache.seq_lens[0] = saved_kv_len

        max_w_diff = 0.0
        for l, wr in enumerate(ref_weights_cpu):
            wb = eng_rb.ttt_backend.get_effective_weight_fp32(0, l).detach().cpu()
            max_w_diff = max(max_w_diff, float((wr - wb).abs().max().item()))

        max_logit_diff = 0.0
        for t, lr in zip(cont_tokens, ref_logits_cpu):
            lb = eng_rb.decode_step(t.view(1), [0])[0].detach().float().cpu()
            max_logit_diff = max(max_logit_diff, float((lr - lb).abs().max().item()))

        pool_mb = round(_estimate_dualpage_pool_bytes(eng_rb.config, needed_pages, physical_page_size) / (1024.0 ** 2), 2)
        return {
            "chunk_size": chunk_size,
            "physical_page_size": physical_page_size,
            "pool_pages": needed_pages,
            "dualpage_pool_mb": pool_mb,
            "saved_pages": saved_pages,
            "max_weight_abs_diff": max_w_diff,
            "max_continued_logit_abs_diff": max_logit_diff,
            "exact_match": (max_w_diff == 0.0 and max_logit_diff < 1e-3),
        }
    finally:
        eng_rb.close()
        del eng_rb
        clear_cuda_memory()


def _build_workload_specs(
    workload: str,
    *,
    preset: str,
    chunk_size: int,
    prefix_len: int,
    qps: float,
    reject_rate: float,
    seed: int,
) -> Tuple[List[RequestSpec], Dict[Tuple[Any, ...], List[int]], int, int]:
    """Return `(request_specs, default_prefix_ids, max_concurrency, max_suffix_len)`."""
    rng = random.Random(seed)
    p_key = (workload, prefix_len)
    prefix_ids = [rng.randint(10, 200) for _ in range(prefix_len)]
    default_prefixes = {p_key: prefix_ids}

    if workload == "w1_fork_chunks":
        n_reqs = (
            4
            if preset == "cpu_smoke"
            else (8 if preset in ("l4_pilot", "l4_gate") else (12 if preset == "a100_control" else 16))
        )
        # Cross 0 -> 1 -> 2 -> 4 chunks cleanly via decode steps
        max_new = 4 * chunk_size + (4 if preset == "cpu_smoke" else 16)
        # Keep suffix capped to safe small length on GPU when C=1024? No, full chunk crossing!
        if preset != "cpu_smoke" and chunk_size >= 1024:
            # Prefill 3*C + decode C + 16 so wall time stays well under 500s while hitting 4 chunks
            suff_len = 3 * chunk_size
            specs = [
                RequestSpec(
                    req_id=i,
                    prefix_key=p_key,
                    prompt_ids=prefix_ids + [rng.randint(10, 200) for _ in range(suff_len)],
                    max_new_tokens=chunk_size + 16,
                    arrival_step=0,
                    expected_remaining_steps=chunk_size + 32,
                )
                for i in range(n_reqs)
            ]
            return specs, default_prefixes, n_reqs, suff_len + chunk_size + 64
        specs = [
            RequestSpec(
                req_id=i,
                prefix_key=p_key,
                prompt_ids=prefix_ids,
                max_new_tokens=max_new,
                arrival_step=0,
                expected_remaining_steps=max_new,
            )
            for i in range(n_reqs)
        ]
        return specs, default_prefixes, n_reqs, max_new + 64

    if workload == "w2_poisson_qps":
        n_reqs = 6 if preset == "cpu_smoke" else 24
        arrivals = _sample_poisson_arrivals(n_reqs, qps=qps, step_dt_s=0.05, seed=seed)
        specs = []
        max_suf = 0
        for i in range(n_reqs):
            # ShareGPT / Agentic mix: 60% short (<1C), 40% medium/long crossing a real chunk boundary
            if rng.random() < 0.6:
                gen = rng.randint(4, max(6, chunk_size // 2)) if preset == "cpu_smoke" else rng.randint(16, 64)
                suf = rng.randint(0, max(1, chunk_size // 4))
            else:
                if chunk_size >= 512:
                    gen = rng.randint(64, 160)
                    suf = chunk_size + (chunk_size - 32)
                else:
                    gen = rng.randint(chunk_size, 2 * chunk_size) if preset == "cpu_smoke" else rng.randint(64, 160)
                    suf = rng.randint(chunk_size, 2 * chunk_size)
            max_suf = max(max_suf, suf + gen + 32)
            specs.append(
                RequestSpec(
                    req_id=i,
                    prefix_key=p_key,
                    prompt_ids=prefix_ids + [rng.randint(10, 200) for _ in range(suf)],
                    max_new_tokens=gen,
                    arrival_step=arrivals[i],
                    expected_remaining_steps=gen,
                )
            )
        max_conc = 4 if preset == "cpu_smoke" else 16
        return specs, default_prefixes, max_conc, max_suf + 64

    if workload == "w3_tree_bo16":
        # Tree-of-Thoughts / Best-of-16: root(0) -> 4 branches -> 16 leaves, prune half mid-way
        if chunk_size <= 256:
            step_fork1 = 8
            step_fork2 = 16
            prune_len = max(16, chunk_size // 2)
            full_len = 2 * chunk_size + 16
            root_prompt = prefix_ids
            max_suf = full_len + 64
        else:
            step_fork1 = 8
            step_fork2 = 16
            prune_len = 24
            full_len = 64 if preset in ("l4_pilot", "l4_gate") else (chunk_size + 64)
            warmup_tail = chunk_size - 32
            root_prompt = prefix_ids + [rng.randint(10, 200) for _ in range(warmup_tail)]
            max_suf = warmup_tail + full_len + 64
        specs = [
            RequestSpec(req_id=0, prefix_key=p_key, prompt_ids=root_prompt, max_new_tokens=full_len, arrival_step=0)
        ]
        # 3 additional level-1 branches forked from root (total 4 branches: 0, 1, 2, 3)
        for b in range(1, 4):
            specs.append(
                RequestSpec(req_id=b, fork_parent_id=0, max_new_tokens=full_len if b < 2 else prune_len, arrival_step=step_fork1)
            )
        # 12 leaves forked across parents 0..3 (total 16 concurrent trajectories)
        leaf_id = 4
        for p in range(4):
            for k in range(3):
                is_pruned = (p >= 2) or (k == 2)
                specs.append(
                    RequestSpec(
                        req_id=leaf_id,
                        fork_parent_id=p,
                        max_new_tokens=prune_len if is_pruned else full_len,
                        arrival_step=step_fork2,
                    )
                )
                leaf_id += 1
        return specs, default_prefixes, 16, max_suf

    if workload == "w4_settlement_rollback":
        n_reqs = 6 if preset == "cpu_smoke" else 16
        n_rb = max(1, int(round(n_reqs * reject_rate)))
        if chunk_size <= 256:
            gen_len = 2 * chunk_size + 16
            rb_at = chunk_size + 8
            rb_steps = 16
            tail_toks = 0
            max_suf = gen_len + 64
        else:
            tail_toks = chunk_size - 24
            gen_len = 64 if preset in ("l4_pilot", "l4_gate") else (chunk_size + 64)
            rb_at = 32
            rb_steps = 16
            max_suf = tail_toks + gen_len + 64
        specs = []
        for i in range(n_reqs):
            do_rb = i < n_rb
            p_ids = (
                prefix_ids + [rng.randint(10, 200) for _ in range(tail_toks)]
                if tail_toks > 0
                else prefix_ids
            )
            specs.append(
                RequestSpec(
                    req_id=i,
                    prefix_key=p_key,
                    prompt_ids=p_ids,
                    max_new_tokens=gen_len,
                    arrival_step=0,
                    rollback_at_step=rb_at if do_rb else None,
                    rollback_steps=rb_steps if do_rb else 0,
                    expected_remaining_steps=gen_len,
                )
            )
        return specs, default_prefixes, n_reqs, max_suf

    if workload == "w5_hetero_mixed":
        if preset == "cpu_smoke":
            n_short, n_long = 4, 2
        elif preset in ("l4_pilot", "l4_gate"):
            # L4 22 GB fit: 6 short + 2 long (4K suffix each) keeps 4-chunk promotion + >4 GiB VRAM headroom
            n_short, n_long = 6, 2
        else:
            n_short, n_long = 12, 6
        specs = []
        max_suf = 0
        for i in range(n_short):
            suf = max(2, chunk_size // 4)
            gen = 6 if preset == "cpu_smoke" else 16
            max_suf = max(max_suf, suf + gen + 32)
            specs.append(
                RequestSpec(
                    req_id=i,
                    prefix_key=p_key,
                    prompt_ids=prefix_ids + [rng.randint(10, 200) for _ in range(suf)],
                    max_new_tokens=gen,
                    arrival_step=0,
                    expected_remaining_steps=gen,
                )
            )
        for j in range(n_long):
            k_long = 4
            suf = k_long * chunk_size
            gen = 8 if preset == "cpu_smoke" else 32
            max_suf = max(max_suf, suf + gen + 32)
            specs.append(
                RequestSpec(
                    req_id=n_short + j,
                    prefix_key=p_key,
                    prompt_ids=prefix_ids + [rng.randint(10, 200) for _ in range(suf)],
                    max_new_tokens=gen,
                    arrival_step=0,
                    expected_remaining_steps=gen + 32,
                )
            )
        return specs, default_prefixes, n_short + n_long, max_suf + 64

    raise ValueError(f"Unknown workload {workload!r}")


def run_graph_audit(
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: Sequence[torch.Tensor],
    proj_w: Sequence[Optional[torch.Tensor]],
    *,
    device: torch.device,
    dtype: torch.dtype,
    chunk_size: int,
) -> Dict[str, Any]:
    """Zero-host-sync multi-anchor + live Dual->Primal promotion CUDA Graph audit."""
    if device.type != "cuda":
        return {
            "workload": "graph_audit",
            "status": "skipped_cpu",
            "passed": True,
            "note": "CUDA Graph multi-anchor audit requires CUDA GPU.",
        }

    clear_cuda_memory()
    C = min(chunk_size, 128) if device.type == "cuda" else 16
    B = 4
    steps = 2 * C + 5
    cfg = clone_config(
        base_cfg,
        chunk_size=C,
        max_batch_size=B + 2,
        page_pool_size=max(24, B * 6 + 6),
        max_pages_per_request=12,
        anchor_pool_size=8,
        promotion_policy="cost_aware",
        split_t=recommended_split_t(B),
    )

    req_ids = list(range(B))
    prompt = torch.randint(10, 200, (C + 3,), device=device, dtype=torch.long)
    step_tokens = torch.randint(10, 200, (steps, B), device=device, dtype=torch.long)
    half = steps // 2
    sync_error: Optional[str] = None
    logits_g_cpu: Optional[torch.Tensor] = None
    tel_g: Dict[str, Any] = {}
    caps_before = 0
    caps_after = 0

    # 1) Captured multi-anchor static CUDA Graph run
    eng_g = Qwen3DualPageEngine(
        model=model, config=cfg, conv_w_layers=conv_w, proj_w_layers=proj_w,
        backend="dualpage", max_kv_len=C * 8, device=device, dtype=dtype,
    )
    try:
        for r in req_ids:
            eng_g.register_request(r, reserve_pages=6)
            eng_g.prefill(prompt, req_id=r, force_materialize_anchor=False)
        eng_g.ttt_backend.enable_multi_anchor_slab()
        eng_g.ttt_backend.promote_to_primal(req_ids[0])
        eng_g.capture_decode_graph(req_ids, multi_anchor=True, warmup_iters=3)
        torch.cuda.synchronize()
        caps_before = eng_g.get_telemetry()["cuda_graph_captures"]

        logits_g = None
        try:
            torch.cuda.set_sync_debug_mode("error")
            for t in range(half):
                logits_g = eng_g.decode_step(step_tokens[t], req_ids, use_cuda_graph=True)
        except Exception as exc:
            sync_error = repr(exc)
        finally:
            torch.cuda.set_sync_debug_mode("default")

        if sync_error is None:
            torch.cuda.synchronize()
            eng_g.ttt_backend.promote_to_primal(req_ids[1])
            try:
                torch.cuda.set_sync_debug_mode("error")
                for t in range(half, steps):
                    logits_g = eng_g.decode_step(step_tokens[t], req_ids, use_cuda_graph=True)
            except Exception as exc:
                sync_error = repr(exc)
            finally:
                torch.cuda.set_sync_debug_mode("default")

        torch.cuda.synchronize()
        if sync_error is None and logits_g is not None:
            logits_g_cpu = logits_g.detach().float().cpu()
        logits_g = None
        tel_g = eng_g.get_telemetry()
        caps_after = tel_g["cuda_graph_captures"]
    finally:
        logits_g = None
        eng_g.close()
        clear_cuda_memory()

    # 2) Dynamic cuBLAS eager reference
    eng_e = Qwen3DualPageEngine(
        model=model, config=cfg, conv_w_layers=conv_w, proj_w_layers=proj_w,
        backend="dualpage", max_kv_len=C * 8, device=device, dtype=dtype,
    )
    logits_e = None
    try:
        for r in req_ids:
            eng_e.register_request(r, reserve_pages=6)
            eng_e.prefill(prompt, req_id=r, force_materialize_anchor=False)
        eng_e.ttt_backend.promote_to_primal(req_ids[0])
        for t in range(half):
            logits_e = eng_e.decode_step(step_tokens[t], req_ids, use_cuda_graph=False)
        eng_e.ttt_backend.promote_to_primal(req_ids[1])
        for t in range(half, steps):
            logits_e = eng_e.decode_step(step_tokens[t], req_ids, use_cuda_graph=False)
        torch.cuda.synchronize()
        logits_e_cpu = logits_e.detach().float().cpu()
    finally:
        logits_e = None
        eng_e.close()
        clear_cuda_memory()

    # 3) Same-kernel eager reference (multi_anchor_graph_safe=True via anchor_slab + Triton readout)
    eng_e_slab = Qwen3DualPageEngine(
        model=model, config=cfg, conv_w_layers=conv_w, proj_w_layers=proj_w,
        backend="dualpage", max_kv_len=C * 8, device=device, dtype=dtype,
    )
    logits_es = None
    try:
        for r in req_ids:
            eng_e_slab.register_request(r, reserve_pages=6)
            eng_e_slab.prefill(prompt, req_id=r, force_materialize_anchor=False)
        eng_e_slab.ttt_backend.enable_multi_anchor_slab()
        eng_e_slab.ttt_backend.promote_to_primal(req_ids[0])
        eng_e_slab.ttt_backend.ensure_staging_capacity(req_ids, lookahead=2)
        slots_list = [eng_e_slab._get_slot(r) for r in req_ids]
        slot_ids_t = torch.tensor(slots_list, device=device, dtype=torch.int32)
        contiguous_s = slots_list == list(range(B))
        for t in range(half):
            logits_es = eng_e_slab._decode_forward_core(
                step_tokens[t],
                slot_ids_t,
                single_anchor_id=None,
                multi_anchor_graph_safe=True,
                contiguous_slots=contiguous_s,
                in_cuda_graph=False,
            )
        eng_e_slab.ttt_backend.promote_to_primal(req_ids[1])
        eng_e_slab.ttt_backend.ensure_staging_capacity(req_ids, lookahead=2)
        for t in range(half, steps):
            logits_es = eng_e_slab._decode_forward_core(
                step_tokens[t],
                slot_ids_t,
                single_anchor_id=None,
                multi_anchor_graph_safe=True,
                contiguous_slots=contiguous_s,
                in_cuda_graph=False,
            )
        torch.cuda.synchronize()
        logits_es_cpu = logits_es.detach().float().cpu()
    finally:
        logits_es = None
        eng_e_slab.close()
        clear_cuda_memory()

    if sync_error is None and logits_g_cpu is not None:
        err_stats = rel_err_stats(logits_g_cpu, logits_e_cpu)
        max_diff = err_stats["max_abs_err"]
        max_rel_err = err_stats["max_rel_err"]
        top1_match = float((logits_g_cpu.argmax(dim=-1) == logits_e_cpu.argmax(dim=-1)).float().mean().item())
        same_kernel_max_abs_diff = float((logits_g_cpu - logits_es_cpu).abs().max().item())
    else:
        max_diff = -1.0
        max_rel_err = -1.0
        top1_match = 0.0
        same_kernel_max_abs_diff = -1.0

    passed = (
        sync_error is None
        and caps_before == 1
        and caps_after == 1
        and tel_g.get("cuda_graph_replays") == steps
        and top1_match == 1.0
        and same_kernel_max_abs_diff >= 0.0
        and same_kernel_max_abs_diff < 1e-3
        and max_rel_err < 0.02
    )
    print(
        f"[M3:graph_audit] C={C} captures={caps_after} replays={tel_g.get('cuda_graph_replays')}/{steps} "
        f"same_kernel_abs={same_kernel_max_abs_diff:.6f} dyn_abs={max_diff:.6f} "
        f"max_rel={max_rel_err:.6f} top1_match={top1_match:.4f} sync_error={sync_error} passed={passed}",
        flush=True,
    )
    return {
        "workload": "graph_audit",
        "status": "ok" if sync_error is None else "sync_error",
        "sync_error": sync_error,
        "batch_size": B,
        "chunk_size": C,
        "physical_page_size": C,
        "steps_replayed": steps,
        "cuda_graph_captures": caps_after,
        "cuda_graph_replays": tel_g.get("cuda_graph_replays", 0),
        "multi_anchor": bool(tel_g.get("cuda_graph_multi_anchor", False)),
        "same_kernel_max_abs_diff": round(same_kernel_max_abs_diff, 6),
        "max_logit_abs_diff_vs_eager": round(max_diff, 6),
        "max_logit_rel_err_vs_eager": round(max_rel_err, 6),
        "top1_match_vs_eager": round(top1_match, 4),
        "comparison_note": (
            "eng_g executes multi_anchor_graph_safe (Triton paged_anchor_bf16_readout); "
            "eng_e_slab matches the exact same Triton kernel eagerly (same_kernel_max_abs_diff < 1e-3); "
            "eng_e executes dynamic cuBLAS grouping (slight BF16 rounding expected, max_rel_err < 0.02)."
        ),
        "passed": passed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="DualPage Round 2/3 M3: Continuous Batching & Graph Audit")
    valid_workloads = (
        "w1_fork_chunks",
        "w2_poisson_qps",
        "w3_tree_bo16",
        "w4_settlement_rollback",
        "w5_hetero_mixed",
        "graph_audit",
    )
    parser.add_argument(
        "--workload",
        type=str,
        default="all",
        choices=(*valid_workloads, "all"),
    )
    parser.add_argument(
        "--workloads",
        type=str,
        default=None,
        help="Optional comma-separated list of workloads (alias overriding --workload)",
    )
    parser.add_argument("--model", type=str, default="zhongweixie/inplace-ttt-qwen3-4b-64k-ttt")
    parser.add_argument(
        "--preset",
        type=str,
        default="cpu_smoke" if not torch.cuda.is_available() else "l4_pilot",
        choices=("cpu_smoke", "l4_pilot", "l4_gate", "g4_marathon", "a100_control", "h100_marathon"),
    )
    parser.add_argument("--wave", type=str, default="default")
    parser.add_argument("--part", type=str, default="default")
    parser.add_argument("--out-dir", type=str, default="results/m3_continuous_serving")
    parser.add_argument("--baselines", type=str, default=None)
    parser.add_argument("--qps-list", type=str, default=None)
    parser.add_argument("--reject-rates", type=str, default="0.1,0.2,0.4")
    parser.add_argument("--prefix-len", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--physical-page-size", type=int, default=None, help="Defaults to 128 at C>=1024 on CUDA")
    parser.add_argument("--ttft-slo-ms", type=float, default=500.0)
    parser.add_argument("--tpot-slo-ms", type=float, default=None, help="Auto-resolved by preset if omitted")
    parser.add_argument("--auto-promote-shared-prefix", action="store_true", default=False)
    parser.add_argument("--auto-promote-min-prefix-len", type=int, default=512)
    parser.add_argument("--auto-promote-min-fanout", type=int, default=2)
    parser.add_argument("--chunked-suffix-tokens", type=int, default=0)
    parser.add_argument("--async-promotion", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-batch-seconds", "--wall-budget-s", dest="max_batch_seconds", type=float, default=0.0)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    args = parser.parse_args()

    tpot_slo_defaults = {
        "cpu_smoke": 5000.0,
        "l4_pilot": 100.0,
        "l4_gate": 100.0,
        "a100_control": 75.0,
        "g4_marathon": 65.0,
        "h100_marathon": 50.0,
    }
    if args.tpot_slo_ms is None:
        args.tpot_slo_ms = tpot_slo_defaults.get(args.preset, 50.0)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    dtype = dtype_from_str(args.dtype)
    budget = WallBudget(args.max_batch_seconds if args.max_batch_seconds > 0 else (480.0 if device.type == "cuda" else 0.0))

    model, base_cfg, conv_w, proj_w, _tok = load_shared_qwen3(
        args.model, device=device, dtype=dtype, synthetic=args.synthetic
    )

    chunk_size = args.chunk_size if args.chunk_size is not None else (16 if args.synthetic else 1024)
    phys_size = _resolve_phys_page_size(chunk_size, args.physical_page_size, device, args.synthetic)
    prefix_len = (
        args.prefix_len
        if args.prefix_len is not None
        else (32 if args.synthetic else (4096 if args.preset in ("l4_pilot", "l4_gate") else 8192))
    )
    baselines = parse_str_list(args.baselines, list(DEFAULT_BASELINES))
    qps_list = parse_float_list(args.qps_list, [0.5, 1.0] if args.preset == "cpu_smoke" else [0.5, 1.0, 2.0, 4.0])
    reject_rates = parse_float_list(args.reject_rates, [0.2] if args.preset == "cpu_smoke" else [0.1, 0.2, 0.4])

    rec_path = out_dir / "m3_serving_records.jsonl"
    trace_path = out_dir / "m3_request_traces.jsonl.gz"
    key_fields = ("preset", "workload", "baseline", "param_tag", "prefix_len", "chunk_size")
    done = load_completed_keys(rec_path, key_fields) if args.resume else set()

    if args.workloads is not None:
        raw_wls = parse_str_list(args.workloads, list(valid_workloads))
        workloads: List[str] = []
        for w in raw_wls:
            if w == "all":
                workloads.extend(valid_workloads)
            elif w in valid_workloads:
                workloads.append(w)
            else:
                raise ValueError(f"Unknown workload {w!r}; expected one of {(*valid_workloads, 'all')}")
        wl_tag = args.workloads.replace(",", "_")
    else:
        workloads = list(valid_workloads) if args.workload == "all" else [args.workload]
        wl_tag = args.workload

    summary: Dict[str, Any] = {
        "meta": collect_run_metadata({"args": vars(args), "resolved_physical_page_size": phys_size}),
        "newly_written": 0,
    }

    try:
        for wl in workloads:
            if budget.check_exhausted(reserve_s=10.0):
                break
            if wl == "graph_audit":
                g_rec = run_graph_audit(
                    model, base_cfg, conv_w, proj_w,
                    device=device, dtype=dtype, chunk_size=chunk_size,
                )
                # Preserve actual g_rec["chunk_size"] (C) instead of overwriting with outer chunk_size
                g_rec.update({"preset": args.preset, "baseline": "dualpage_multi_anchor", "param_tag": "default", "prefix_len": 0})
                append_jsonl(rec_path, g_rec)
                summary["graph_audit"] = g_rec
                summary["newly_written"] += 1
                continue

            if wl == "w4_settlement_rollback":
                rb_audit = _run_rollback_state_audit(
                    model, base_cfg, conv_w, proj_w,
                    chunk_size=chunk_size, physical_page_size=phys_size,
                    preset=args.preset, device=device, dtype=dtype,
                )
                summary["rollback_state_audit"] = rb_audit

            # Sweep tags per workload
            if wl == "w2_poisson_qps":
                param_cases = [(f"qps_{q}", q, 0.2) for q in qps_list]
            elif wl == "w4_settlement_rollback":
                param_cases = [(f"rej_{rr}", 1.0, rr) for rr in reject_rates]
            else:
                param_cases = [("default", 1.0, 0.2)]

            for param_tag, qps_val, rr_val in param_cases:
                specs, default_prefixes, max_conc, max_suf = _build_workload_specs(
                    wl,
                    preset=args.preset,
                    chunk_size=chunk_size,
                    prefix_len=prefix_len,
                    qps=qps_val,
                    reject_rate=rr_val,
                    seed=args.seed,
                )
                max_kv = prefix_len + max_suf + 64
                pool_pages, max_pages_req = _compute_workload_pool_pages(
                    specs,
                    prefix_len=prefix_len,
                    chunk_size=chunk_size,
                    phys_size=phys_size,
                    max_conc=max_conc,
                    preset=args.preset,
                    base_cfg=base_cfg,
                )
                pool_mb = round(_estimate_dualpage_pool_bytes(base_cfg, pool_pages, phys_size) / (1024.0 ** 2), 2)
                print(
                    f"[M3:{wl}:{param_tag}] preset={args.preset} C={chunk_size} P_phys={phys_size} "
                    f"max_conc={max_conc} pool_pages={pool_pages} ({pool_mb/1024.0:.2f} GiB) "
                    f"max_pages_req={max_pages_req}",
                    flush=True,
                )

                for b_name in baselines:
                    rkey = (args.preset, wl, b_name, param_tag, prefix_len, chunk_size)
                    if rkey in done:
                        continue
                    if budget.check_exhausted(reserve_s=15.0):
                        break

                    clear_cuda_memory()
                    eng: Optional[Qwen3DualPageEngine] = None
                    warmup_done = False
                    slot_margin = 2 if args.preset in ("l4_pilot", "l4_gate", "a100_control") else 4
                    b_prefix_promoted = bool(
                        args.auto_promote_shared_prefix
                        or BASELINE_SPECS[b_name]["promotion_policy"] != "always_dual"
                    )
                    b_pool_pages, b_max_pages_req = _compute_workload_pool_pages(
                        specs,
                        prefix_len=prefix_len,
                        chunk_size=chunk_size,
                        phys_size=phys_size,
                        max_conc=max_conc,
                        preset=args.preset,
                        base_cfg=base_cfg,
                        prefix_promoted=b_prefix_promoted,
                    )
                    b_pool_mb = round(
                        _estimate_dualpage_pool_bytes(base_cfg, b_pool_pages, phys_size) / (1024.0 ** 2), 2
                    )
                    try:
                        eng = _make_engine(
                            model, base_cfg, conv_w, proj_w, b_name,
                            chunk_size=chunk_size,
                            physical_page_size=phys_size,
                            max_batch_slots=max_conc + len(default_prefixes) + slot_margin,
                            max_kv_len=max_kv,
                            max_suffix_len=max_suf + 32,
                            pool_pages=b_pool_pages,
                            max_pages_per_req=b_max_pages_req,
                            preset=args.preset,
                            device=device,
                            dtype=dtype,
                            shared_prefix_only=True,
                            static_kv_max_seq_len=prefix_len + 64,
                        )
                        warmup_done = _warmup_engine_for_serving(
                            eng,
                            prefix_len=prefix_len,
                            chunk_size=chunk_size,
                            max_conc=max_conc,
                            max_suffix_len=max_suf + 32,
                            device=device,
                        )
                        vram_util = 0.88 if wl == "w5_hetero_mixed" else 0.0
                        driver = ContinuousBatchingDriver(
                            eng,
                            max_concurrency=max_conc,
                            ttft_slo_ms=args.ttft_slo_ms,
                            tpot_slo_ms=args.tpot_slo_ms,
                            vram_util_frac=vram_util,
                            default_prefix_ids=default_prefixes,
                            auto_promote_shared_prefix=args.auto_promote_shared_prefix,
                            auto_promote_min_prefix_len=args.auto_promote_min_prefix_len,
                            auto_promote_min_fanout=args.auto_promote_min_fanout,
                            chunked_suffix_prefill_tokens=args.chunked_suffix_tokens,
                            async_promotion=args.async_promotion,
                        )
                        res = driver.run(specs)
                        vram_bd = extract_vram_breakdown(eng)

                        phase_ms: Optional[Dict[str, float]] = None
                        if wl == "w1_fork_chunks":
                            eng.close()
                            clear_cuda_memory()
                            b_phase = 4 if args.preset in ("cpu_smoke", "l4_pilot", "l4_gate") else 8
                            shared_p = (prefix_len + phys_size - 1) // phys_size
                            priv_4c = (4 * chunk_size + phys_size - 1) // phys_size + 2
                            phase_pool = max(8, shared_p + (b_phase + 1) * priv_4c + 2)
                            phase_max_req = max(8, shared_p + priv_4c + 4)
                            eng_p = _make_engine(
                                model, base_cfg, conv_w, proj_w, b_name,
                                chunk_size=chunk_size,
                                physical_page_size=phys_size,
                                max_batch_slots=b_phase + 4,
                                max_kv_len=prefix_len + 6 * chunk_size + 64,
                                max_suffix_len=6 * chunk_size + 64,
                                pool_pages=phase_pool,
                                max_pages_per_req=phase_max_req,
                                preset=args.preset,
                                device=device,
                                dtype=dtype,
                                shared_prefix_only=True,
                                static_kv_max_seq_len=prefix_len + 64,
                            )
                            try:
                                p_t = torch.tensor(list(default_prefixes.values())[0], device=device, dtype=torch.long)
                                phase_ms = _run_w1_phase_breakdown(
                                    eng_p, p_t, chunk_size, b_phase, device
                                )
                            finally:
                                eng_p.close()
                                eng = None

                        rec = {
                            "preset": args.preset,
                            "workload": wl,
                            "baseline": b_name,
                            "param_tag": param_tag,
                            "prefix_len": prefix_len,
                            "chunk_size": chunk_size,
                            "physical_page_size": phys_size,
                            "pool_pages": b_pool_pages,
                            "dualpage_pool_mb": b_pool_mb,
                            "num_requests": res["num_requests"],
                            "completed_requests": res["completed_requests"],
                            "total_generated_tokens": res["total_generated_tokens"],
                            "total_wall_ms": round(res["total_wall_ms"], 3),
                            "throughput_tok_per_s": round(res["throughput_tok_per_s"], 2),
                            "ttft_p50_ms": round(res["ttft_p50_ms"], 3),
                            "ttft_p95_ms": round(res["ttft_p95_ms"], 3),
                            "ttft_p99_ms": round(res["ttft_p99_ms"], 3),
                            "tpot_p50_ms": round(res["tpot_p50_ms"], 3),
                            "tpot_p95_ms": round(res["tpot_p95_ms"], 3),
                            "tpot_p99_ms": round(res["tpot_p99_ms"], 3),
                            "goodput_frac": round(res["goodput_frac"], 4),
                            "goodput_req_per_s": round(res["goodput_req_per_s"], 4),
                            "goodput_grid": res["goodput_grid"],
                            "zero_flop_commits": res["zero_flop_commits"],
                            "promotions": res["promotions"],
                            "auto_promoted_prefixes": res["auto_promoted_prefixes"],
                            "async_promotions": res["async_promotions"],
                            "async_promo_sync_ms": res["async_promo_sync_ms"],
                            "chunked_prefill_chunks": res["chunked_prefill_chunks"],
                            "rollbacks": res["rollbacks"],
                            "warmup_done": warmup_done,
                            "timings": {k: round(v, 3) for k, v in res["timings"].items()},
                            "phase_breakdown_ms": phase_ms,
                            "peak_vram_mb": round(res["peak_vram_bytes"] / (1024.0 ** 2), 2),
                            **vram_bd,
                            "status": "ok",
                        }
                        append_jsonl(rec_path, rec)
                        append_jsonl_gz(
                            trace_path,
                            {
                                "preset": args.preset,
                                "workload": wl,
                                "baseline": b_name,
                                "param_tag": param_tag,
                                "warmup_done": warmup_done,
                                "engine_telemetry": res["engine_telemetry"],
                                "phase_breakdown_ms": phase_ms,
                            },
                        )
                        summary["newly_written"] += 1
                    except Exception as exc:
                        if is_oom_error(exc):
                            append_jsonl(
                                rec_path,
                                {
                                    "preset": args.preset,
                                    "workload": wl,
                                    "baseline": b_name,
                                    "param_tag": param_tag,
                                    "prefix_len": prefix_len,
                                    "chunk_size": chunk_size,
                                    "physical_page_size": phys_size,
                                    "pool_pages": b_pool_pages,
                                    "dualpage_pool_mb": b_pool_mb,
                                    "warmup_done": warmup_done,
                                    "status": "oom",
                                    "error": str(exc)[:300],
                                },
                            )
                            summary["newly_written"] += 1
                        else:
                            raise
                    finally:
                        if eng is not None:
                            eng.close()
                        clear_cuda_memory()
    finally:
        release_model_obj(model)

    summary["budget"] = budget.to_dict()
    summary["budget_exhausted"] = budget.exhausted_flag
    summary["kernel_telemetry"] = get_kernel_telemetry()
    write_json(out_dir / f"m3_meta_{wl_tag}_{args.preset}.json", summary)
    print(
        f"[M3:{wl_tag}:{args.preset}] Done newly={summary['newly_written']} "
        f"exhausted={budget.exhausted_flag} elapsed={budget.elapsed_s():.2f}s -> {out_dir}"
    )


if __name__ == "__main__":
    main()
