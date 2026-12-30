"""Round 2 M2: Sub-Chunk Paging + SharedPrefixKVCache Matrix & Select-TTT Pareto Frontier.

Modes (`--mode`):
- `subpage_kv`: Compares `physical_page_size=128` vs `1024` at `chunk_size in {128, 1024}`
  AND `SharedPrefixKVCache` vs duplicated `StaticKVCache` fairly across ALL backends
  (`dualpage`, `pllm_fp32`, `cow_pllm_fp32`, `rw_ttt_bf16`, `cow_rw_ttt_bf16`, `static_qwen3`).
  Records effective vs allocated pool bytes, TPOT, throughput, peak VRAM, actual_path,
  `used_cuda_graph`, and mid-chunk fork copy bytes & latency.
- `select_ttt_pareto`: Shared long document served to `B` distinct queries, each with its
  own query-conditioned `eta_{r,p}(q_r)` computed via `select_ttt.py`. Sweeps
  `top_k_chunks in [2, 4, 8, 16, None]` comparing `dualpage` (1 physical copy + zero-skip)
  vs `cow_pllm_fp32`, `pllm_fp32`, `rw_ttt_bf16` (B materialized dense weights), and
  `static_qwen3`, logging both serving metrics and multi-query QA fidelity (L1–L4).
"""

from __future__ import annotations

import argparse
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
    EMBEDDED_CORPUS_PARAGRAPHS,
    WallBudget,
    clone_config,
    dtype_from_str,
    extract_actual_path,
    extract_vram_breakdown,
    is_oom_error,
    load_shared_qwen3,
    parse_int_list,
    parse_optional_int_list,
    parse_str_list,
    release_model_obj,
)

from dualpage import (  # noqa: E402
    DualPageConfig,
    Qwen3DualPageEngine,
    get_kernel_telemetry,
    recommended_split_t,
)

ALL_SUBPAGE_BACKENDS: Tuple[str, ...] = (
    "dualpage",
    "pllm_fp32",
    "cow_pllm_fp32",
    "rw_ttt_bf16",
    "cow_rw_ttt_bf16",
    "static_qwen3",
)

SELECT_BACKENDS: Tuple[str, ...] = (
    "dualpage",
    "cow_pllm_fp32",
    "pllm_fp32",
    "rw_ttt_bf16",
    "static_qwen3",
)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _estimate_mid_chunk_fork_copy_bytes(
    cfg: DualPageConfig,
    backend: str,
    mid_pos: int,
    *,
    num_y_banks: Optional[int] = None,
) -> int:
    """Analytical exact bytes copied by one mid-chunk fork (TTT state only, excluding KV)."""
    n_l = cfg.num_ttt_layers
    y_banks = (1 if cfg.ttt_target == "input_embed" else n_l) if num_y_banks is None else num_y_banks
    if backend == "static_qwen3":
        return 0
    if backend == "dualpage":
        p_size = cfg.effective_physical_page_size
        sub = cfg.subpages_per_chunk
        elem_b = 2
        if sub == 1:
            z_b = n_l * mid_pos * cfg.d_ff * elem_b
            y_b = y_banks * max(0, mid_pos - 1) * cfg.d_model * elem_b
            h_b = y_banks * 4 * cfg.d_model * elem_b
            return z_b + y_b + h_b
        full_subs = mid_pos // p_size
        sub_rem = mid_pos % p_size
        isolate_prev = (mid_pos >= 2) and (sub_rem < 2) and (full_subs > 0)
        copied_toks = sub_rem + (p_size if isolate_prev else 0)
        return (n_l * cfg.d_ff + y_banks * cfg.d_model) * copied_toks * elem_b + y_banks * 4 * cfg.d_model * elem_b
    # Primal baselines: full dense weight copy (or CoW shares anchor until mutation, copies tail)
    tail_b = (n_l * cfg.d_ff + y_banks * cfg.d_model) * mid_pos * 2
    if backend in ("cow_pllm_fp32", "cow_rw_ttt_bf16"):
        return tail_b
    elem_b = 4 if backend == "pllm_fp32" else 2
    return n_l * cfg.d_model * cfg.d_ff * elem_b + tail_b


def _make_subpage_grid(args: argparse.Namespace) -> Tuple[List[int], List[int], List[Tuple[int, int]]]:
    if args.preset == "cpu_smoke":
        lengths = parse_int_list(args.lengths, [64])
        batches = parse_int_list(args.batches, [1, 4])
        cp_pairs = [(16, 4), (16, 16), (4, 4)]
    elif args.preset == "l4_pilot":
        lengths = parse_int_list(args.lengths, [4096, 8192])
        batches = parse_int_list(args.batches, [1, 4, 8, 16, 32])
        cp_pairs = [(128, 128), (1024, 128), (1024, 1024)]
    elif args.preset == "a100_control":
        lengths = parse_int_list(args.lengths, [4096, 16384])
        batches = parse_int_list(args.batches, [1, 8, 16, 32, 48, 64, 96, 128])
        cp_pairs = [(128, 128), (1024, 128), (1024, 1024)]
    else:  # g4_marathon
        lengths = parse_int_list(args.lengths, [4096, 16384, 32768, 65536])
        batches = parse_int_list(args.batches, [1, 8, 16, 32, 64, 96, 128, 192, 256])
        cp_pairs = [(128, 128), (1024, 128), (1024, 1024)]
    if args.chunk_size is not None and args.physical_page_size is not None:
        cp_pairs = [(int(args.chunk_size), int(args.physical_page_size))]
    return lengths, batches, cp_pairs


def run_subpage_kv(
    args: argparse.Namespace,
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: Sequence[torch.Tensor],
    proj_w: Sequence[Optional[torch.Tensor]],
    *,
    out_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    budget: WallBudget,
) -> Dict[str, Any]:
    """Compare physical_page_size & SharedPrefixKVCache vs StaticKVCache across all backends."""
    rec_path = out_dir / "m2_subpage_kv_records.jsonl"
    key_fields = ("preset", "backend", "prompt_len", "batch_size", "chunk_size", "physical_page_size", "shared_kv")
    done = load_completed_keys(rec_path, key_fields) if args.resume else set()

    lengths, batches, cp_pairs = _make_subpage_grid(args)
    backends = parse_str_list(args.backends, list(ALL_SUBPAGE_BACKENDS))
    kv_modes = [True, False] if args.kv_mode == "both" else ([True] if args.kv_mode == "shared" else [False])
    decode_headroom = 16 if args.synthetic else 64
    warmup = 1 if args.synthetic else args.warmup
    iters = 3 if args.synthetic else args.iters
    newly_written = 0

    for plen in lengths:
        for chunk_size, phys_size in cp_pairs:
            if chunk_size % phys_size != 0:
                continue
            sub = chunk_size // phys_size
            for bsz in batches:
                for shared_kv in kv_modes:
                    for backend in backends:
                        key = (args.preset, backend, plen, bsz, chunk_size, phys_size, shared_kv)
                        if key in done:
                            continue
                        if budget.check_exhausted(reserve_s=15.0):
                            return {"newly_written": newly_written, "budget_exhausted": True}

                        clear_cuda_memory()
                        max_kv = plen + decode_headroom + 16
                        # Size DualPage pool honestly & minimally:
                        # - shared prefix committed subpages counted ONCE (ceil covers partial tail)
                        # - owner staging margin (2 covers partial tail + 1 lookahead during attach)
                        # - per-request staging covers fork_request AND capture_decode_graph(capture_boundary_graph=True)
                        #   for Track T1 (lookahead=2 when sub>1 else 4; matches qwen3_engine.py:1466 T1 contract)
                        # - explicit mid_fork_margin prevents mid_fork_id from hitting DualPagePool exhausted
                        #   after ensure_staging_capacity([req_ids[0]], lookahead=max(2, sub+2))
                        committed_prefix = (plen + phys_size - 1) // phys_size
                        owner_staging = 2
                        base_fork_staging = 2 if sub == 1 else 1
                        capture_lookahead = (2 if sub > 1 else 4) if device.type == "cuda" else base_fork_staging
                        per_req_staging = max(base_fork_staging, capture_lookahead)
                        mid_fork_margin = 4 if sub == 1 else (sub + 4)
                        pool_pages = max(
                            8,
                            committed_prefix + owner_staging + bsz * per_req_staging + mid_fork_margin,
                        )
                        max_pages_req = max(8, committed_prefix + max(per_req_staging, sub + 2) + 2)
                        private_reserve = base_fork_staging

                        cfg = clone_config(
                            base_cfg,
                            chunk_size=chunk_size,
                            physical_page_size=phys_size,
                            max_batch_size=max(2, bsz + 2),  # room for owner + fork probe
                            page_pool_size=pool_pages,
                            max_pages_per_request=max_pages_req,
                            promotion_policy="always_dual",
                            split_t=recommended_split_t(bsz),
                        )

                        eng: Optional[Qwen3DualPageEngine] = None
                        try:
                            eng = Qwen3DualPageEngine(
                                model=model,
                                config=cfg,
                                conv_w_layers=conv_w,
                                proj_w_layers=proj_w,
                                backend=backend,
                                max_kv_len=max_kv,
                                device=device,
                                dtype=dtype,
                            )
                            prefix_ids = torch.randint(10, 250, (plen,), device=device, dtype=torch.long)
                            p_key = ("m2_sub", plen, chunk_size, phys_size)

                            if shared_kv:
                                eng.register_shared_prefix_cache(max_suffix_len=decode_headroom + 16)
                                eng.attach_shared_prefix(
                                    p_key, prefix_ids, owner_req_id=0, force_materialize_anchor=False
                                )
                                req_ids = list(range(1, bsz + 1))
                                for rid in req_ids:
                                    eng.fork_request(0, rid)
                            else:
                                # Duplicated StaticKVCache baseline: copy owner KV/state to each slot
                                eng.register_request(0, reserve_pages=private_reserve)
                                eng.prefill(prefix_ids, req_id=0)
                                req_ids = list(range(1, bsz + 1))
                                for rid in req_ids:
                                    eng.fork_request(0, rid)

                            # Mid-chunk fork latency & analytical copy bytes measurement
                            mid_pos = min(phys_size - 1, max(2, phys_size // 2))
                            mid_fork_id = bsz + 1
                            if backend == "dualpage":
                                eng.ttt_backend.ensure_staging_capacity([req_ids[0]], lookahead=max(2, sub + 2))
                                eng.ttt_backend.page_pool.chunk_pos[eng._get_slot(req_ids[0])] = mid_pos
                            elif hasattr(eng.ttt_backend, "chunk_pos"):
                                eng.ttt_backend.chunk_pos[eng._get_slot(req_ids[0])] = mid_pos
                            _sync(device)
                            tf0 = time.perf_counter()
                            eng.fork_request(req_ids[0], mid_fork_id)
                            _sync(device)
                            fork_latency_ms = (time.perf_counter() - tf0) * 1000.0
                            eng.free_request(mid_fork_id)
                            if backend == "dualpage":
                                eng.ttt_backend.page_pool.chunk_pos[eng._get_slot(req_ids[0])] = plen % chunk_size
                            elif hasattr(eng.ttt_backend, "chunk_pos"):
                                eng.ttt_backend.chunk_pos[eng._get_slot(req_ids[0])] = plen % chunk_size

                            fork_copy_bytes = _estimate_mid_chunk_fork_copy_bytes(cfg, backend, mid_pos)

                            # Attempt CUDA Graph capture for fair decode measurement when supported
                            used_graph = False
                            graph_error: Optional[str] = None
                            if device.type == "cuda" and backend in (
                                "dualpage",
                                "pllm_fp32",
                                "cow_pllm_fp32",
                                "rw_ttt_bf16",
                                "cow_rw_ttt_bf16",
                                "static_qwen3",
                            ):
                                try:
                                    eng.capture_decode_graph(
                                        req_ids,
                                        single_anchor_id=0 if backend == "dualpage" else None,
                                        warmup_iters=2,
                                        capture_boundary_graph=True,
                                    )
                                    used_graph = True
                                except Exception as exc:
                                    graph_error = repr(exc)
                                    used_graph = False

                            tok_step = torch.randint(10, 250, (bsz,), device=device, dtype=torch.long)
                            # Keep KV positions bounded across repeated latency iterations
                            init_seq_lens = eng.kv_cache.seq_lens.clone()
                            init_suf_lens = (
                                eng.shared_kv_cache.suffix_lens.clone()
                                if eng.shared_kv_cache is not None
                                else None
                            )
                            init_chunk_pos = (
                                eng.ttt_backend.page_pool.chunk_pos.clone()
                                if backend == "dualpage"
                                else (
                                    eng.ttt_backend.chunk_pos.clone()
                                    if hasattr(eng.ttt_backend, "chunk_pos")
                                    else None
                                )
                            )
                            init_num_pages = (
                                eng.ttt_backend.page_pool.num_committed_pages.clone()
                                if backend == "dualpage"
                                else None
                            )

                            def _one_step() -> None:
                                eng.kv_cache.seq_lens.copy_(init_seq_lens)
                                if eng.shared_kv_cache is not None and init_suf_lens is not None:
                                    eng.shared_kv_cache.suffix_lens.copy_(init_suf_lens)
                                if backend == "dualpage":
                                    eng.ttt_backend.page_pool.chunk_pos.copy_(init_chunk_pos)
                                    eng.ttt_backend.page_pool.num_committed_pages.copy_(init_num_pages)
                                elif hasattr(eng.ttt_backend, "chunk_pos") and init_chunk_pos is not None:
                                    eng.ttt_backend.chunk_pos.copy_(init_chunk_pos)
                                if used_graph and hasattr(eng, "sync_cuda_graph_shadow_pos"):
                                    eng.sync_cuda_graph_shadow_pos()
                                eng.decode_step(tok_step, req_ids, use_cuda_graph=used_graph)

                            lat = measure_latency_ms(_one_step, warmup=warmup, iters=iters)
                            tpot_med = lat["median_ms"]
                            tpot_p95 = lat["p95_ms"]
                            throughput = (bsz * 1000.0) / tpot_med if tpot_med > 0 else 0.0
                            vram_bd = extract_vram_breakdown(eng)
                            actual_path = extract_actual_path(eng)

                            rec = {
                                "preset": args.preset,
                                "backend": backend,
                                "prompt_len": plen,
                                "batch_size": bsz,
                                "chunk_size": chunk_size,
                                "physical_page_size": phys_size,
                                "subpages_per_chunk": sub,
                                "pool_pages": pool_pages,
                                "max_pages_per_request": max_pages_req,
                                "shared_kv": shared_kv,
                                "tpot_median_ms": tpot_med,
                                "tpot_p95_ms": tpot_p95,
                                "throughput_tok_s": round(throughput, 2),
                                "peak_vram_mb": round(get_peak_vram_mb(), 2),
                                **vram_bd,
                                "fork_mid_pos": mid_pos,
                                "fork_copy_bytes_est": fork_copy_bytes,
                                "fork_latency_ms": round(fork_latency_ms, 4),
                                "used_cuda_graph": used_graph,
                                "graph_error": graph_error,
                                "actual_path": actual_path,
                                "status": "ok",
                            }
                            append_jsonl(rec_path, rec)
                            newly_written += 1
                        except Exception as exc:
                            if is_oom_error(exc):
                                rec = {
                                    "preset": args.preset,
                                    "backend": backend,
                                    "prompt_len": plen,
                                    "batch_size": bsz,
                                    "chunk_size": chunk_size,
                                    "physical_page_size": phys_size,
                                    "shared_kv": shared_kv,
                                    "status": "oom",
                                    "error": str(exc)[:300],
                                }
                                append_jsonl(rec_path, rec)
                                newly_written += 1
                            else:
                                raise
                        finally:
                            if eng is not None:
                                eng.close()
                            clear_cuda_memory()

    return {"newly_written": newly_written}


def _build_multi_query_shared_doc(
    tokenizer: Any,
    doc_len: int,
    chunk_size: int,
    n_queries: int,
    seed: int,
) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
    """Build a shared document of exact length `doc_len` with one unique fact per query chunk."""
    rng = random.Random(seed)
    n_chunks = max(1, doc_len // chunk_size)
    unit_ids = tokenizer.encode(" ".join(EMBEDDED_CORPUS_PARAGRAPHS[:2]) + " ", add_special_tokens=False)
    facts: List[Dict[str, Any]] = []
    chunk_tensors: List[List[int]] = []

    # Plant unique facts in distinct chunks across the document
    target_chunks = [i % n_chunks for i in range(max(n_queries, n_chunks))]
    chunk_to_fact: Dict[int, Tuple[str, str]] = {}
    for c_idx in range(n_chunks):
        key = f"item{c_idx:02d}"
        val = str(rng.randint(100000, 999999))
        chunk_to_fact[c_idx] = (key, val)
        fact_txt = f" FACT: {key} = {val}. "
        f_ids = list(tokenizer.encode(fact_txt, add_special_tokens=False))
        if len(f_ids) > chunk_size:
            f_ids = f_ids[:chunk_size]
        fill_n = chunk_size - len(f_ids)
        pool = (unit_ids * ((fill_n // max(1, len(unit_ids))) + 2))[:fill_n]
        half = fill_n // 2
        chunk_tensors.append(pool[:half] + f_ids + pool[half:])

    doc_ids = torch.tensor([t for ch in chunk_tensors for t in ch], dtype=torch.long)
    for q_idx in range(n_queries):
        tc = target_chunks[q_idx]
        key, val = chunk_to_fact[tc]
        q_txt = f"\nQuestion: What is {key}? Answer:"
        q_ids = list(tokenizer.encode(q_txt, add_special_tokens=False))
        facts.append(
            {
                "query_idx": q_idx,
                "target_chunk": tc,
                "key": key,
                "val": val,
                "query_text": q_txt,
                "query_ids": q_ids,
            }
        )
    return doc_ids, facts


def run_select_ttt_pareto(
    args: argparse.Namespace,
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: Sequence[torch.Tensor],
    proj_w: Sequence[Optional[torch.Tensor]],
    tokenizer: Any,
    *,
    out_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    budget: WallBudget,
) -> Dict[str, Any]:
    """Select-TTT Pareto frontier: shared long doc served to B distinct query-conditioned etas."""
    rec_path = out_dir / "m2_select_ttt_records.jsonl"
    gen_path = out_dir / "m2_select_ttt_generations.jsonl.gz"
    trace_path = out_dir / "m2_select_ttt_step_traces.jsonl.gz"
    key_fields = ("preset", "backend", "doc_len", "batch_size", "top_k_chunks", "temperature")
    done = load_completed_keys(rec_path, key_fields) if args.resume else set()

    if args.preset == "cpu_smoke":
        doc_lens = parse_int_list(args.lengths, [64])
        batches = parse_int_list(args.batches, [1, 4])
        top_ks = parse_optional_int_list(args.top_k_list, [1, 2, None])
        chunk_size = args.chunk_size if args.chunk_size is not None else 16
        gen_tokens = min(args.gen_tokens, 8)
    elif args.preset == "l4_pilot":
        doc_lens = parse_int_list(args.lengths, [8192, 16384])
        batches = parse_int_list(args.batches, [1, 8, 16, 32])
        top_ks = parse_optional_int_list(args.top_k_list, [2, 4, 8, 16, None])
        chunk_size = args.chunk_size if args.chunk_size is not None else 1024
        gen_tokens = args.gen_tokens
    elif args.preset == "a100_control":
        doc_lens = parse_int_list(args.lengths, [16384, 32768])
        batches = parse_int_list(args.batches, [1, 8, 16, 32, 64, 128])
        top_ks = parse_optional_int_list(args.top_k_list, [2, 4, 8, 16, None])
        chunk_size = args.chunk_size if args.chunk_size is not None else 1024
        gen_tokens = args.gen_tokens
    else:  # g4_marathon
        doc_lens = parse_int_list(args.lengths, [16384, 32768, 65536])
        batches = parse_int_list(args.batches, [1, 8, 16, 32, 64, 128])
        top_ks = parse_optional_int_list(args.top_k_list, [2, 4, 8, 16, None])
        chunk_size = args.chunk_size if args.chunk_size is not None else 1024
        gen_tokens = args.gen_tokens

    backends = parse_str_list(args.backends, list(SELECT_BACKENDS))
    temp = float(args.select_tau)
    rho = float(args.select_rho)
    warmup = 1 if args.synthetic else args.warmup
    iters = 3 if args.synthetic else args.iters
    newly_written = 0

    for doc_len in doc_lens:
        doc_len_aligned = (doc_len // chunk_size) * chunk_size
        n_chunks = max(1, doc_len_aligned // chunk_size)
        max_b = max(batches)
        doc_ids, all_queries = _build_multi_query_shared_doc(
            tokenizer, doc_len_aligned, chunk_size, max_b, seed=args.seed
        )
        max_q_len = max(len(q["query_ids"]) for q in all_queries)
        max_kv = doc_len_aligned + max_q_len + gen_tokens + 32

        # Compute query-conditioned etas ONCE per (doc_len, top_k) using DualPage + Select-TTT!
        for top_k in top_ks:
            tk_key = -1 if top_k is None else int(top_k)
            if top_k is not None and top_k > n_chunks:
                continue

            # Precompute effective etas for each query using Select-TTT scoring on shared doc
            etas_per_query: List[List[float]] = []
            skipped_fracs: List[float] = []
            ref_cfg = clone_config(
                base_cfg,
                chunk_size=chunk_size,
                max_batch_size=2,
                page_pool_size=max(8, n_chunks + 6),
                max_pages_per_request=max(8, n_chunks + 6),
                promotion_policy="always_dual",
            )
            clear_cuda_memory()
            ref_eng = Qwen3DualPageEngine(
                model=model, config=ref_cfg, conv_w_layers=conv_w, proj_w_layers=proj_w,
                backend="dualpage", max_kv_len=max_kv, device=device, dtype=dtype,
            )
            try:
                ref_eng.prefill_shared_doc_for_select_ttt(
                    doc_ids.to(device), doc_req_id=0, lse_chunk_size=min(256, chunk_size)
                )
                for q_info in all_queries:
                    sel = ref_eng.attach_select_ttt_query(
                        doc_req_id=0,
                        query_req_id=1,
                        query_token_ids=q_info["query_ids"],
                        temperature=temp,
                        rho=rho,
                        top_k_chunks=top_k,
                    )
                    eff = sel["effective_etas"].detach().cpu().tolist()
                    etas_per_query.append([float(x) for x in eff])
                    skipped_fracs.append(sum(1 for x in eff if abs(x) < 1e-12) / float(max(1, len(eff))))
                    ref_eng.free_request(1)
            finally:
                ref_eng.close()
                clear_cuda_memory()

            mean_skipped_frac = sum(skipped_fracs) / float(max(1, len(skipped_fracs)))

            for bsz in batches:
                for backend in backends:
                    key = (args.preset, backend, doc_len_aligned, bsz, tk_key, temp)
                    if key in done:
                        continue
                    if budget.check_exhausted(reserve_s=15.0):
                        return {"newly_written": newly_written, "budget_exhausted": True}

                    clear_cuda_memory()
                    pool_pages = max(8, n_chunks + 2 * bsz + 6)
                    cfg = clone_config(
                        base_cfg,
                        chunk_size=chunk_size,
                        max_batch_size=max(2, bsz + 2),
                        page_pool_size=pool_pages,
                        max_pages_per_request=max(8, n_chunks + 6),
                        promotion_policy="always_dual",
                        split_t=recommended_split_t(bsz),
                        select_ttt_top_k_chunks=top_k,
                    )
                    eng: Optional[Qwen3DualPageEngine] = None
                    try:
                        eng = Qwen3DualPageEngine(
                            model=model, config=cfg, conv_w_layers=conv_w, proj_w_layers=proj_w,
                            backend=backend, max_kv_len=max_kv, device=device, dtype=dtype,
                        )
                        eng.register_shared_prefix_cache(max_suffix_len=max_q_len + gen_tokens + 16)
                        req_ids = list(range(1, bsz + 1))

                        if backend == "dualpage":
                            eng.prefill_shared_doc_for_select_ttt(
                                doc_ids.to(device), doc_req_id=0, lse_chunk_size=min(256, chunk_size)
                            )
                            # Register shared KV prefix from doc slot 0
                            doc_slot = eng._get_slot(0)
                            kp = eng.kv_cache.k_cache[:, doc_slot : doc_slot + 1, :, :doc_len_aligned, :].clone()
                            vp = eng.kv_cache.v_cache[:, doc_slot : doc_slot + 1, :, :doc_len_aligned, :].clone()
                            p_key = ("sel_doc", doc_len_aligned, tk_key)
                            eng.shared_kv_cache.register_prefix(p_key, kp, vp)
                            eng.shared_kv_cache.bind_slot_prefix(doc_slot, p_key)
                            for i, rid in enumerate(req_ids):
                                eng.attach_select_ttt_query(
                                    doc_req_id=0,
                                    query_req_id=rid,
                                    query_token_ids=all_queries[i]["query_ids"],
                                    temperature=temp,
                                    rho=rho,
                                    top_k_chunks=top_k,
                                )
                                q_slot = eng._get_slot(rid)
                                eng.shared_kv_cache.bind_slot_prefix(q_slot, p_key)
                        elif backend == "static_qwen3":
                            p_key = ("sel_doc_static", doc_len_aligned, tk_key)
                            eng.attach_shared_prefix(p_key, doc_ids.to(device), owner_req_id=0)
                            for rid in req_ids:
                                eng.fork_request(0, rid)
                        else:
                            # Distinct query-conditioned weights force B materialized dense weight matrices!
                            p_key = ("sel_doc_primal", doc_len_aligned, tk_key)
                            eng.attach_shared_prefix(p_key, doc_ids.to(device), owner_req_id=0)
                            for i, rid in enumerate(req_ids):
                                eng.register_request(rid, prefix_key=p_key)
                                eng.ttt_backend.set_query_eta_scale(rid, etas_per_query[i])
                                # Run TTT prefill over doc using query's distinct multipliers
                                # Note: KV prefix is shared cleanly; only weight materialization is private
                                orig_kv_slot = eng.shared_kv_cache.slot_prefix_key.get(eng._get_slot(rid))
                                eng.shared_kv_cache.slot_prefix_key[eng._get_slot(rid)] = None
                                eng.kv_cache.seq_lens[eng._get_slot(rid)] = 0
                                eng.prefill(doc_ids.to(device), req_id=rid)
                                eng.shared_kv_cache.slot_prefix_key[eng._get_slot(rid)] = orig_kv_slot

                        # Measure batched decode throughput / TPOT
                        tok_b = torch.tensor([all_queries[i]["query_ids"][-1] for i in range(bsz)], device=device, dtype=torch.long)
                        init_seq = eng.kv_cache.seq_lens.clone()
                        init_suf = eng.shared_kv_cache.suffix_lens.clone() if eng.shared_kv_cache is not None else None
                        init_cp = (
                            eng.ttt_backend.page_pool.chunk_pos.clone()
                            if backend == "dualpage"
                            else (eng.ttt_backend.chunk_pos.clone() if hasattr(eng.ttt_backend, "chunk_pos") else None)
                        )

                        def _step_fn() -> None:
                            eng.kv_cache.seq_lens.copy_(init_seq)
                            if eng.shared_kv_cache is not None and init_suf is not None:
                                eng.shared_kv_cache.suffix_lens.copy_(init_suf)
                            if backend == "dualpage":
                                eng.ttt_backend.page_pool.chunk_pos.copy_(init_cp)
                            elif hasattr(eng.ttt_backend, "chunk_pos") and init_cp is not None:
                                eng.ttt_backend.chunk_pos.copy_(init_cp)
                            eng.decode_step(tok_b, req_ids, use_cuda_graph=False)

                        lat = measure_latency_ms(_step_fn, warmup=warmup, iters=iters)
                        vram_bd = extract_vram_breakdown(eng)

                        # Accuracy / fidelity probe on up to min(bsz, 4) queries (strictly greedy!)
                        n_qa = min(bsz, 4 if not args.synthetic else 2)
                        qa_hits = 0
                        for i in range(n_qa):
                            rid_q = req_ids[i]
                            q_ids_t = torch.tensor(all_queries[i]["query_ids"], device=device, dtype=torch.long)
                            # Save & restore single slot KV lens after probe? Just probe last on clone-free req
                            l0 = eng.prefill(q_ids_t, req_id=rid_q)
                            nt = int(torch.argmax(l0[0]).item())
                            gen_ids = [nt]
                            s_logits = [round(float(l0[0, nt].item()), 5)]
                            for _ in range(gen_tokens - 1):
                                lt = eng.decode_step(torch.tensor([nt], device=device, dtype=torch.long), [rid_q])
                                nt = int(torch.argmax(lt[0]).item())
                                gen_ids.append(nt)
                                s_logits.append(round(float(lt[0, nt].item()), 5))
                            dec = tokenizer.decode(gen_ids, skip_special_tokens=True)
                            hit = all_queries[i]["val"].lower() in dec.lower()
                            qa_hits += int(hit)
                            append_jsonl_gz(
                                gen_path,
                                {
                                    "preset": args.preset,
                                    "backend": backend,
                                    "doc_len": doc_len_aligned,
                                    "batch_size": bsz,
                                    "top_k_chunks": tk_key,
                                    "query_idx": i,
                                    "expected": all_queries[i]["val"],
                                    "generated_ids": gen_ids,
                                    "decoded_text": dec,
                                    "exact_match": hit,
                                },
                            )
                            append_jsonl_gz(
                                trace_path,
                                {
                                    "preset": args.preset,
                                    "backend": backend,
                                    "doc_len": doc_len_aligned,
                                    "batch_size": bsz,
                                    "top_k_chunks": tk_key,
                                    "query_idx": i,
                                    "token_ids": gen_ids,
                                    "step_max_logits": s_logits,
                                },
                            )

                        rec = {
                            "preset": args.preset,
                            "backend": backend,
                            "doc_len": doc_len_aligned,
                            "num_chunks": n_chunks,
                            "batch_size": bsz,
                            "top_k_chunks": tk_key,
                            "temperature": temp,
                            "skipped_chunk_frac": round(mean_skipped_frac, 4),
                            "tpot_median_ms": lat["median_ms"],
                            "tpot_p95_ms": lat["p95_ms"],
                            "throughput_tok_s": round((bsz * 1000.0) / lat["median_ms"], 2) if lat["median_ms"] > 0 else 0.0,
                            "peak_vram_mb": round(get_peak_vram_mb(), 2),
                            **vram_bd,
                            "qa_samples": n_qa,
                            "qa_acc": round(qa_hits / float(max(1, n_qa)), 4),
                            "actual_path": extract_actual_path(eng),
                            "status": "ok",
                        }
                        append_jsonl(rec_path, rec)
                        newly_written += 1
                    except Exception as exc:
                        if is_oom_error(exc):
                            rec = {
                                "preset": args.preset,
                                "backend": backend,
                                "doc_len": doc_len_aligned,
                                "batch_size": bsz,
                                "top_k_chunks": tk_key,
                                "temperature": temp,
                                "status": "oom",
                                "error": str(exc)[:300],
                            }
                            append_jsonl(rec_path, rec)
                            newly_written += 1
                        else:
                            raise
                    finally:
                        if eng is not None:
                            eng.close()
                        clear_cuda_memory()

    return {"newly_written": newly_written}


def main() -> None:
    parser = argparse.ArgumentParser(description="DualPage Round 2 M2: Sub-Chunk Paging & Select-TTT Pareto")
    parser.add_argument("--mode", type=str, default="both", choices=("subpage_kv", "select_ttt_pareto", "both"))
    parser.add_argument("--model", type=str, default="zhongweixie/inplace-ttt-qwen3-4b-64k-ttt")
    parser.add_argument(
        "--preset",
        type=str,
        default="cpu_smoke" if not torch.cuda.is_available() else "l4_pilot",
        choices=("cpu_smoke", "l4_pilot", "g4_marathon", "a100_control"),
    )
    parser.add_argument("--wave", type=str, default="default")
    parser.add_argument("--part", type=str, default="default")
    parser.add_argument("--out-dir", type=str, default="results/m2_subpage_select")
    parser.add_argument("--lengths", type=str, default=None)
    parser.add_argument("--batches", type=str, default=None)
    parser.add_argument("--backends", type=str, default=None)
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--physical-page-size", type=int, default=None)
    parser.add_argument("--kv-mode", type=str, default="both", choices=("shared", "static", "both"))
    parser.add_argument("--top-k-list", type=str, default=None)
    parser.add_argument("--select-tau", type=float, default=1.0)
    parser.add_argument("--select-rho", type=float, default=0.1)
    parser.add_argument("--gen-tokens", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=15)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-batch-seconds", "--wall-budget-s", dest="max_batch_seconds", type=float, default=0.0)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    dtype = dtype_from_str(args.dtype)
    budget = WallBudget(args.max_batch_seconds if args.max_batch_seconds > 0 else (480.0 if device.type == "cuda" else 0.0))

    model, base_cfg, conv_w, proj_w, tokenizer = load_shared_qwen3(
        args.model, device=device, dtype=dtype, synthetic=args.synthetic
    )
    summary: Dict[str, Any] = {
        "meta": collect_run_metadata({"args": vars(args)}),
        "modes": {},
    }
    try:
        if args.mode in ("subpage_kv", "both") and not budget.check_exhausted(reserve_s=5.0):
            summary["modes"]["subpage_kv"] = run_subpage_kv(
                args, model, base_cfg, conv_w, proj_w,
                out_dir=out_dir, device=device, dtype=dtype, budget=budget,
            )
        if args.mode in ("select_ttt_pareto", "both") and not budget.check_exhausted(reserve_s=5.0):
            summary["modes"]["select_ttt_pareto"] = run_select_ttt_pareto(
                args, model, base_cfg, conv_w, proj_w, tokenizer,
                out_dir=out_dir, device=device, dtype=dtype, budget=budget,
            )
    finally:
        release_model_obj(model)

    summary["budget"] = budget.to_dict()
    summary["budget_exhausted"] = budget.exhausted_flag
    summary["kernel_telemetry"] = get_kernel_telemetry()
    write_json(out_dir / f"m2_meta_{args.mode}_{args.preset}.json", summary)
    print(
        f"[M2:{args.mode}:{args.preset}] Done "
        f"exhausted={budget.exhausted_flag} elapsed={budget.elapsed_s():.2f}s -> {out_dir}"
    )


if __name__ == "__main__":
    main()
