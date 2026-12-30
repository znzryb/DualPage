"""Round 2 M4: Multi-Model Generalization (Llama-3.1-8B-NHS & Qwen3-14B) + Upstream pLLM.

Modes (`--mode`):
- `llama8b_e2e`: Full 32-layer `YoungXuan/Llama-3.1-8B-NHS` (`LlamaTTTNTPDualPageEngine`,
  `SharedPrefixKVCache`) concurrent serving sweep (`B=1..4` on L4, `B=1..64` on G4)
  plus forced-trajectory exact parity audit vs `official_seq`.
- `qwen14b_e2e`: Full 40-layer `Qwen/Qwen3-14B` real weights (28 GB BF16, clearly
  documented random-init `ttt_conv`/`ttt_proj` architectural scaling benchmark) across
  `ttt_layers_count in [6, 12, 40]` and `B in [1, 4, 8, 16, 32, 48, 64]`, comparing
  `dualpage` (`P_phys=128`), `cow_pllm_fp32`, `pllm_fp32`, `cow_rw_ttt_bf16`,
  `rw_ttt_bf16`, and `static_qwen3`.
- `upstream_pllm`: Isolated subprocess wrapper (`/content/pllm_venv`) to inspect/install
  and run upstream `LinesHogan/pLLM` (`InPlaceTTTWorkload`, vLLM) head-to-head on
  `zhongweixie/inplace-ttt-qwen3-4b-64k-ttt`, calibrated against local
  `PLLMFP32Baseline`, recording structured `status: "ok" | "install_failed" |
  "incompatible" | "skipped_cpu"` without crashing the suite.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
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
    load_shared_llama,
    load_shared_qwen3,
    load_shared_qwen3_14b,
    parse_int_list,
    parse_str_list,
    rel_err_stats,
    release_model_obj,
)

from dualpage import (  # noqa: E402
    DualPageConfig,
    LlamaTTTNTPDualPageEngine,
    Qwen3DualPageEngine,
    get_kernel_telemetry,
    recommended_split_t,
)

LLAMA_BACKENDS: Tuple[str, ...] = (
    "dualpage",
    "cow_pllm_fp32",
    "pllm_fp32",
    "cow_rw_ttt_bf16",
    "rw_ttt_bf16",
    "static_llama",
)

QWEN14B_BACKENDS: Tuple[str, ...] = (
    "dualpage",
    "cow_pllm_fp32",
    "pllm_fp32",
    "cow_rw_ttt_bf16",
    "rw_ttt_bf16",
    "static_qwen3",
)


def _select_even_layers(num_hidden: int, count: int) -> Tuple[int, ...]:
    if count >= num_hidden:
        return tuple(range(num_hidden))
    if count == 6 and num_hidden >= 32:
        return (0, 6, 12, 18, 24, 30)
    if count == 12 and num_hidden == 40:
        return tuple(int(round(i * (num_hidden - 1) / float(count - 1))) for i in range(count))
    step = max(1, num_hidden // max(1, count))
    picked = list(range(0, num_hidden, step))[:count]
    return tuple(picked)


def run_llama8b_e2e(
    args: argparse.Namespace,
    *,
    out_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    budget: WallBudget,
) -> Dict[str, Any]:
    rec_path = out_dir / "m4_llama8b_records.jsonl"
    trace_path = out_dir / "m4_llama8b_parity_traces.jsonl.gz"
    key_fields = ("preset", "backend", "prompt_len", "batch_size", "chunk_size")
    done = load_completed_keys(rec_path, key_fields) if args.resume else set()

    model_name = args.llama_model
    try:
        model, base_cfg, conv_w, proj_w, _tok = load_shared_llama(
            model_name, device=device, dtype=dtype, synthetic=args.synthetic
        )
    except Exception as exc:
        if is_oom_error(exc):
            rec = {"mode": "llama8b_e2e", "preset": args.preset, "status": "oom_model_load", "error": str(exc)[:300]}
            append_jsonl(rec_path, rec)
            return {"status": "oom_model_load", "newly_written": 1}
        raise

    if args.preset == "cpu_smoke":
        batches = parse_int_list(args.batches, [1, 4])
        plen = args.prompt_len if args.prompt_len is not None else 64
        chunk_size = args.chunk_size if args.chunk_size is not None else 16
        gen_steps = 6
    elif args.preset in ("l4_pilot", "l4_gate"):
        batches = parse_int_list(args.batches, [1, 2, 4])
        plen = args.prompt_len if args.prompt_len is not None else 4096
        chunk_size = args.chunk_size if args.chunk_size is not None else 1024
        gen_steps = 12
    elif args.preset == "a100_control":
        batches = parse_int_list(args.batches, [1, 4, 8, 16, 32])
        plen = args.prompt_len if args.prompt_len is not None else 4096
        chunk_size = args.chunk_size if args.chunk_size is not None else 1024
        gen_steps = 12
    else:  # g4_marathon / h100_marathon
        batches = parse_int_list(args.batches, [1, 4, 8, 16, 32, 48, 64])
        plen = args.prompt_len if args.prompt_len is not None else 4096
        chunk_size = args.chunk_size if args.chunk_size is not None else 1024
        gen_steps = 12

    backends = parse_str_list(args.backends, list(LLAMA_BACKENDS))
    warmup = 1 if args.synthetic else args.warmup
    iters = 3 if args.synthetic else args.iters
    newly_written = 0
    parity_rec: Optional[Dict[str, Any]] = None

    try:
        # 1) Exact parity audit vs official_seq (forced trajectory)
        p_key = (args.preset, "official_seq", plen, 1, chunk_size)
        if p_key not in done and not budget.check_exhausted(reserve_s=15.0):
            audit_len = min(plen, 3 * chunk_size + 4) if not args.synthetic else plen
            prompt_a = torch.randint(10, 200, (audit_len,), device=device, dtype=torch.long)
            forced = [int(torch.randint(10, 200, (1,)).item()) for _ in range(gen_steps)]
            max_kv = audit_len + gen_steps + 32

            traces: Dict[str, List[torch.Tensor]] = {}
            for vb in ("dualpage", "pllm_fp32", "official_seq"):
                clear_cuda_memory()
                cfg_p = clone_config(
                    base_cfg,
                    chunk_size=chunk_size,
                    max_batch_size=2,
                    page_pool_size=max(8, ((max_kv + chunk_size - 1) // chunk_size) + 4),
                    max_pages_per_request=max(8, ((max_kv + chunk_size - 1) // chunk_size) + 3),
                    promotion_policy="always_dual",
                    ttt_conv=False,
                    ttt_predict_mode="next",
                    ttt_inner_opt="specnorm",
                    ttt_norm_preserve=True,
                )
                eng_p = LlamaTTTNTPDualPageEngine(
                    model=model, config=cfg_p, proj_w_layers=proj_w, conv_w_layers=conv_w,
                    backend=vb, max_kv_len=max_kv, device=device, dtype=dtype,
                )
                try:
                    eng_p.register_request(0)
                    outs = [eng_p.prefill(prompt_a, req_id=0)[0].detach().float().cpu()]
                    for ft in forced:
                        outs.append(eng_p.decode_step(torch.tensor([ft], device=device, dtype=torch.long), [0])[0].detach().float().cpu())
                    traces[vb] = outs
                finally:
                    eng_p.close()
                    clear_cuda_memory()

            dp_t = torch.stack(traces["dualpage"], dim=0)
            pllm_t = torch.stack(traces["pllm_fp32"], dim=0)
            ref_t = torch.stack(traces["official_seq"], dim=0)
            err_ref = rel_err_stats(dp_t, ref_t)
            err_pllm = rel_err_stats(dp_t, pllm_t)
            top1_ref = float((dp_t.argmax(dim=-1) == ref_t.argmax(dim=-1)).float().mean().item())
            parity_rec = {
                "preset": args.preset,
                "mode": "llama8b_parity",
                "backend": "official_seq",
                "prompt_len": plen,
                "audit_len": audit_len,
                "batch_size": 1,
                "chunk_size": chunk_size,
                "dp_vs_official_seq": err_ref,
                "dp_vs_pllm_fp32": err_pllm,
                "top1_match_vs_official_seq": round(top1_ref, 4),
                "status": "ok",
            }
            append_jsonl(rec_path, parity_rec)
            append_jsonl_gz(
                trace_path,
                {
                    "preset": args.preset,
                    "audit_len": audit_len,
                    "forced_tokens": forced,
                    "dp_top1": dp_t.argmax(dim=-1).tolist(),
                    "ref_top1": ref_t.argmax(dim=-1).tolist(),
                },
            )
            newly_written += 1

        # 2) Concurrent serving sweep with SharedPrefixKVCache
        llama_phys = 128 if (device.type == "cuda" and not args.synthetic and chunk_size >= 1024) else chunk_size
        llama_sub = chunk_size // llama_phys
        for bsz in batches:
            for backend in backends:
                key = (args.preset, backend, plen, bsz, chunk_size)
                if key in done:
                    continue
                if budget.check_exhausted(reserve_s=15.0):
                    return {"newly_written": newly_written, "parity": parity_rec, "budget_exhausted": True}

                clear_cuda_memory()
                decode_headroom = 16 if args.synthetic else 64
                max_kv = plen + decode_headroom + 16
                prefix_pages = (plen + llama_phys - 1) // llama_phys + 1
                per_req_staging = (
                    ((plen % chunk_size) // llama_phys) + 2 if llama_sub > 1 else 2
                )
                pool_pages = max(8, prefix_pages + 2 + bsz * per_req_staging + 4)
                max_pages_req = max(8, prefix_pages + max(per_req_staging, llama_sub + 2) + 2)
                cfg = clone_config(
                    base_cfg,
                    chunk_size=chunk_size,
                    physical_page_size=llama_phys,
                    max_batch_size=bsz + 2,
                    page_pool_size=pool_pages,
                    max_pages_per_request=max_pages_req,
                    promotion_policy="always_dual",
                    split_t=recommended_split_t(bsz),
                    ttt_conv=False,
                    ttt_predict_mode="next",
                    ttt_inner_opt="specnorm",
                    ttt_norm_preserve=True,
                )
                eng: Optional[LlamaTTTNTPDualPageEngine] = None
                try:
                    eng = LlamaTTTNTPDualPageEngine(
                        model=model, config=cfg, proj_w_layers=proj_w, conv_w_layers=conv_w,
                        backend=backend, max_kv_len=max_kv, device=device, dtype=dtype,
                    )
                    eng.register_shared_prefix_cache(max_suffix_len=decode_headroom + 16)
                    prefix_ids = torch.randint(10, 200, (plen,), device=device, dtype=torch.long)
                    eng.attach_shared_prefix(("llama_p", plen), prefix_ids, owner_req_id=0, force_materialize_anchor=False)
                    req_ids = list(range(1, bsz + 1))
                    for rid in req_ids:
                        eng.fork_request(0, rid)

                    tok_b = torch.randint(10, 200, (bsz,), device=device, dtype=torch.long)
                    init_seq = eng.kv_cache.seq_lens.clone()
                    init_suf = eng.shared_kv_cache.suffix_lens.clone() if eng.shared_kv_cache is not None else None
                    init_cp = (
                        eng.ttt_backend.page_pool.chunk_pos.clone()
                        if backend == "dualpage"
                        else (eng.ttt_backend.chunk_pos.clone() if hasattr(eng.ttt_backend, "chunk_pos") else None)
                    )

                    def _step() -> None:
                        eng.kv_cache.seq_lens.copy_(init_seq)
                        if eng.shared_kv_cache is not None and init_suf is not None:
                            eng.shared_kv_cache.suffix_lens.copy_(init_suf)
                        if backend == "dualpage":
                            eng.ttt_backend.page_pool.chunk_pos.copy_(init_cp)
                        elif hasattr(eng.ttt_backend, "chunk_pos") and init_cp is not None:
                            eng.ttt_backend.chunk_pos.copy_(init_cp)
                        eng.decode_step(tok_b, req_ids, use_cuda_graph=False)

                    lat = measure_latency_ms(_step, warmup=warmup, iters=iters)
                    vram_bd = extract_vram_breakdown(eng)
                    rec = {
                        "preset": args.preset,
                        "mode": "llama8b_e2e",
                        "model": model_name,
                        "backend": backend,
                        "prompt_len": plen,
                        "batch_size": bsz,
                        "chunk_size": chunk_size,
                        "tpot_median_ms": lat["median_ms"],
                        "tpot_p95_ms": lat["p95_ms"],
                        "throughput_tok_s": round((bsz * 1000.0) / lat["median_ms"], 2) if lat["median_ms"] > 0 else 0.0,
                        "peak_vram_mb": round(get_peak_vram_mb(), 2),
                        **vram_bd,
                        "actual_path": extract_actual_path(eng),
                        "status": "ok",
                    }
                    append_jsonl(rec_path, rec)
                    newly_written += 1
                except Exception as exc:
                    if is_oom_error(exc):
                        append_jsonl(
                            rec_path,
                            {
                                "preset": args.preset,
                                "mode": "llama8b_e2e",
                                "backend": backend,
                                "prompt_len": plen,
                                "batch_size": bsz,
                                "chunk_size": chunk_size,
                                "status": "oom",
                                "error": str(exc)[:300],
                            },
                        )
                        newly_written += 1
                    else:
                        raise
                finally:
                    if eng is not None:
                        eng.close()
                    clear_cuda_memory()
    finally:
        release_model_obj(model)

    return {"newly_written": newly_written, "parity": parity_rec}


def run_qwen14b_e2e(
    args: argparse.Namespace,
    *,
    out_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    budget: WallBudget,
) -> Dict[str, Any]:
    rec_path = out_dir / "m4_qwen14b_records.jsonl"
    key_fields = ("preset", "backend", "ttt_layers_count", "prompt_len", "batch_size", "physical_page_size")
    done = load_completed_keys(rec_path, key_fields) if args.resume else set()

    model_name = args.qwen14b_model
    try:
        model, base_cfg, conv_all, proj_all, _tok, is_rand_ttt = load_shared_qwen3_14b(
            model_name, device=device, dtype=dtype, synthetic=args.synthetic
        )
    except Exception as exc:
        if is_oom_error(exc):
            rec = {"mode": "qwen14b_e2e", "preset": args.preset, "status": "oom_model_load", "error": str(exc)[:300]}
            append_jsonl(rec_path, rec)
            return {"status": "oom_model_load", "newly_written": 1}
        raise

    if args.preset == "cpu_smoke":
        layer_counts = [2, 3, 6]
        batches = parse_int_list(args.batches, [1, 4])
        plen = args.prompt_len if args.prompt_len is not None else 64
        chunk_size = args.chunk_size if args.chunk_size is not None else 16
        phys_size = 4
    elif args.preset in ("l4_pilot", "l4_gate"):
        layer_counts = [6]
        batches = parse_int_list(args.batches, [1, 2])
        plen = args.prompt_len if args.prompt_len is not None else 4096
        chunk_size = args.chunk_size if args.chunk_size is not None else 1024
        phys_size = 128
    else:  # g4_marathon / h100_marathon / a100_control
        layer_counts = parse_int_list(args.ttt_layer_counts, [6, 12, 40])
        batches = parse_int_list(args.batches, [1, 4, 8, 16, 32, 48, 64])
        plen = args.prompt_len if args.prompt_len is not None else 4096
        chunk_size = args.chunk_size if args.chunk_size is not None else 1024
        phys_size = 128

    backends = parse_str_list(args.backends, list(QWEN14B_BACKENDS))
    warmup = 1 if args.synthetic else args.warmup
    iters = 3 if args.synthetic else args.iters
    newly_written = 0

    try:
        for l_cnt in layer_counts:
            t_layers = _select_even_layers(base_cfg.num_hidden_layers, l_cnt)
            conv_sel = [conv_all[i] for i in t_layers]
            proj_sel = [proj_all[i] for i in t_layers]
            for bsz in batches:
                for backend in backends:
                    key = (args.preset, backend, len(t_layers), plen, bsz, phys_size)
                    if key in done:
                        continue
                    if budget.check_exhausted(reserve_s=15.0):
                        return {"newly_written": newly_written, "budget_exhausted": True}

                    clear_cuda_memory()
                    decode_headroom = 16 if args.synthetic else 64
                    max_kv = plen + decode_headroom + 16
                    sub = chunk_size // phys_size
                    prefix_phys = (plen // phys_size) + 2
                    pool_pages = max(32, prefix_phys + (bsz + 2) * max(2, sub + 2))
                    cfg = clone_config(
                        base_cfg,
                        ttt_layers=t_layers,
                        chunk_size=chunk_size,
                        physical_page_size=phys_size,
                        max_batch_size=bsz + 2,
                        page_pool_size=pool_pages,
                        max_pages_per_request=max(16, prefix_phys + sub + 6),
                        promotion_policy="always_dual",
                        split_t=recommended_split_t(bsz),
                    )
                    eng: Optional[Qwen3DualPageEngine] = None
                    try:
                        eng = Qwen3DualPageEngine(
                            model=model, config=cfg, conv_w_layers=conv_sel, proj_w_layers=proj_sel,
                            backend=backend, max_kv_len=max_kv, device=device, dtype=dtype,
                        )
                        eng.register_shared_prefix_cache(max_suffix_len=decode_headroom + 16)
                        prefix_ids = torch.randint(10, 200, (plen,), device=device, dtype=torch.long)
                        eng.attach_shared_prefix(("q14_p", plen, len(t_layers)), prefix_ids, owner_req_id=0, force_materialize_anchor=False)
                        req_ids = list(range(1, bsz + 1))
                        for rid in req_ids:
                            eng.fork_request(0, rid)

                        tok_b = torch.randint(10, 200, (bsz,), device=device, dtype=torch.long)
                        init_seq = eng.kv_cache.seq_lens.clone()
                        init_suf = eng.shared_kv_cache.suffix_lens.clone() if eng.shared_kv_cache is not None else None
                        init_cp = (
                            eng.ttt_backend.page_pool.chunk_pos.clone()
                            if backend == "dualpage"
                            else (eng.ttt_backend.chunk_pos.clone() if hasattr(eng.ttt_backend, "chunk_pos") else None)
                        )

                        def _step() -> None:
                            eng.kv_cache.seq_lens.copy_(init_seq)
                            if eng.shared_kv_cache is not None and init_suf is not None:
                                eng.shared_kv_cache.suffix_lens.copy_(init_suf)
                            if backend == "dualpage":
                                eng.ttt_backend.page_pool.chunk_pos.copy_(init_cp)
                            elif hasattr(eng.ttt_backend, "chunk_pos") and init_cp is not None:
                                eng.ttt_backend.chunk_pos.copy_(init_cp)
                            eng.decode_step(tok_b, req_ids, use_cuda_graph=False)

                        lat = measure_latency_ms(_step, warmup=warmup, iters=iters)
                        vram_bd = extract_vram_breakdown(eng)
                        rec = {
                            "preset": args.preset,
                            "mode": "qwen14b_e2e",
                            "model": model_name,
                            "ttt_weights_source": "random_init_arch_scaling" if is_rand_ttt else "checkpoint",
                            "backend": backend,
                            "ttt_layers_count": len(t_layers),
                            "prompt_len": plen,
                            "batch_size": bsz,
                            "chunk_size": chunk_size,
                            "physical_page_size": phys_size,
                            "tpot_median_ms": lat["median_ms"],
                            "tpot_p95_ms": lat["p95_ms"],
                            "throughput_tok_s": round((bsz * 1000.0) / lat["median_ms"], 2) if lat["median_ms"] > 0 else 0.0,
                            "peak_vram_mb": round(get_peak_vram_mb(), 2),
                            **vram_bd,
                            "actual_path": extract_actual_path(eng),
                            "status": "ok",
                        }
                        append_jsonl(rec_path, rec)
                        newly_written += 1
                    except Exception as exc:
                        if is_oom_error(exc):
                            append_jsonl(
                                rec_path,
                                {
                                    "preset": args.preset,
                                    "mode": "qwen14b_e2e",
                                    "backend": backend,
                                    "ttt_layers_count": len(t_layers),
                                    "prompt_len": plen,
                                    "batch_size": bsz,
                                    "physical_page_size": phys_size,
                                    "ttt_weights_source": "random_init_arch_scaling" if is_rand_ttt else "checkpoint",
                                    "status": "oom",
                                    "error": str(exc)[:300],
                                },
                            )
                            newly_written += 1
                        else:
                            raise
                    finally:
                        if eng is not None:
                            eng.close()
                        clear_cuda_memory()
    finally:
        release_model_obj(model)

    return {"newly_written": newly_written}


def run_upstream_pllm(
    args: argparse.Namespace,
    *,
    out_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    budget: WallBudget,
) -> Dict[str, Any]:
    """Isolated subprocess wrapper (`/content/pllm_venv`) for upstream `LinesHogan/pLLM`."""
    rec_path = out_dir / "m4_upstream_pllm_records.jsonl"
    venv_dir = Path(args.pllm_venv)
    batches = parse_int_list(args.batches, [1, 4] if args.synthetic else [1, 4, 8, 16, 32])
    plen = args.prompt_len if args.prompt_len is not None else (64 if args.synthetic else 4096)
    chunk_size = args.chunk_size if args.chunk_size is not None else (16 if args.synthetic else 1024)

    # Local PLLMFP32Baseline calibration anchor
    model, base_cfg, conv_w, proj_w, _tok = load_shared_qwen3(
        args.qwen4b_model, device=device, dtype=dtype, synthetic=args.synthetic
    )
    local_calib: Dict[int, Dict[str, Any]] = {}
    try:
        for bsz in batches:
            if budget.check_exhausted(reserve_s=20.0):
                break
            clear_cuda_memory()
            cfg = clone_config(
                base_cfg,
                chunk_size=chunk_size,
                max_batch_size=bsz + 2,
                page_pool_size=max(32, (plen // chunk_size) + 12),
                max_pages_per_request=max(16, (plen // chunk_size) + 8),
            )
            eng = Qwen3DualPageEngine(
                model=model, config=cfg, conv_w_layers=conv_w, proj_w_layers=proj_w,
                backend="pllm_fp32", max_kv_len=plen + 64, device=device, dtype=dtype,
            )
            try:
                eng.register_shared_prefix_cache(max_suffix_len=64)
                p_ids = torch.randint(10, 200, (plen,), device=device, dtype=torch.long)
                eng.attach_shared_prefix(("calib", plen), p_ids, owner_req_id=0)
                rids = list(range(1, bsz + 1))
                for rid in rids:
                    eng.fork_request(0, rid)
                tok_b = torch.randint(10, 200, (bsz,), device=device, dtype=torch.long)
                init_seq = eng.kv_cache.seq_lens.clone()
                init_suf = eng.shared_kv_cache.suffix_lens.clone() if eng.shared_kv_cache is not None else None
                init_cp = eng.ttt_backend.chunk_pos.clone()

                def _step() -> None:
                    eng.kv_cache.seq_lens.copy_(init_seq)
                    if eng.shared_kv_cache is not None and init_suf is not None:
                        eng.shared_kv_cache.suffix_lens.copy_(init_suf)
                    eng.ttt_backend.chunk_pos.copy_(init_cp)
                    eng.decode_step(tok_b, rids, use_cuda_graph=False)

                lat = measure_latency_ms(_step, warmup=1 if args.synthetic else 3, iters=3 if args.synthetic else 10)
                local_calib[bsz] = {
                    "tpot_median_ms": lat["median_ms"],
                    "throughput_tok_s": round((bsz * 1000.0) / lat["median_ms"], 2) if lat["median_ms"] > 0 else 0.0,
                    "peak_vram_mb": round(get_peak_vram_mb(), 2),
                }
            finally:
                eng.close()
                clear_cuda_memory()
    finally:
        release_model_obj(model)

    if args.synthetic or device.type != "cuda":
        rec = {
            "mode": "upstream_pllm",
            "preset": args.preset,
            "venv_dir": str(venv_dir),
            "model": args.qwen4b_model,
            "prompt_len": plen,
            "batches": batches,
            "status": "skipped_cpu",
            "reason": "Synthetic/CPU mode skips installing vLLM & LinesHogan/pLLM into isolated venv.",
            "local_pllm_fp32_calibration": local_calib,
        }
        append_jsonl(rec_path, rec)
        return rec

    # Real CUDA mode: inspect or create isolated /content/pllm_venv so main PyTorch/Triton stays intact
    import shutil
    import urllib.request

    venv_py = venv_dir / "bin" / "python"
    pllm_repo_dir = Path(args.pllm_repo_dir)
    if args.install_upstream:
        install_notes: list[str] = []
        try:
            if not pllm_repo_dir.exists():
                subprocess.run(
                    ["git", "clone", "--depth", "1", "https://github.com/LinesHogan/pLLM.git", str(pllm_repo_dir)],
                    check=True, capture_output=True, text=True, timeout=120,
                )
            uv_bin = shutil.which("uv")
            created_venv = False
            if not venv_py.exists():
                if uv_bin is not None:
                    uv_venv = subprocess.run(
                        [uv_bin, "venv", "--python", "3.12", str(venv_dir)],
                        check=False, capture_output=True, text=True, timeout=180,
                    )
                    if uv_venv.returncode != 0:
                        subprocess.run(
                            [uv_bin, "venv", str(venv_dir)],
                            check=True, capture_output=True, text=True, timeout=180,
                        )
                else:
                    subprocess.run(
                        [sys.executable, "-m", "venv", "--without-pip", str(venv_dir)],
                        check=True, capture_output=True, text=True, timeout=120,
                    )
                    get_pip_path = Path("/tmp/get-pip.py")
                    if not get_pip_path.exists():
                        with urllib.request.urlopen("https://bootstrap.pypa.io/get-pip.py", timeout=60) as resp:
                            get_pip_path.write_bytes(resp.read())
                    subprocess.run(
                        [str(venv_py), str(get_pip_path)],
                        check=True, capture_output=True, text=True, timeout=180,
                    )
                created_venv = True

            imports_ok = (
                not created_venv
                and subprocess.run(
                    [str(venv_py), "-c", "import numpy, vllm, pllm"],
                    check=False, capture_output=True, text=True, timeout=60,
                ).returncode == 0
            )
            if created_venv or not imports_ok:
                pip_prefix = (
                    [uv_bin, "pip", "install", "--python", str(venv_py)]
                    if uv_bin is not None
                    else [str(venv_py), "-m", "pip", "install", "--quiet"]
                )
                # Ensure ninja build tool is available for vLLM/Triton JIT builds on SM 12.0 / Hopper
                if shutil.which("ninja") is None:
                    ninja_apt = subprocess.run(
                        ["apt-get", "install", "-y", "ninja-build"],
                        check=False, capture_output=True, text=True, timeout=180,
                    )
                    if ninja_apt.returncode != 0:
                        install_notes.append(f"ninja-build apt: {(ninja_apt.stderr or ninja_apt.stdout or '').strip()[-300:]}")
                        ninja_pip = subprocess.run(
                            [*pip_prefix, "ninja"],
                            check=False, capture_output=True, text=True, timeout=120,
                        )
                        if ninja_pip.returncode != 0:
                            install_notes.append(f"ninja pip: {(ninja_pip.stderr or ninja_pip.stdout or '').strip()[-300:]}")

                extra_choice = getattr(args, "pllm_extra", "auto")
                if extra_choice == "vllm032":
                    extras_order = ("[vllm032]",)
                elif extra_choice == "vllm034":
                    extras_order = ("[vllm034]",)
                else:
                    # Prefer [vllm032] before [vllm034] due to G4 SM 12.0 cu130 emptyCache SIGSEGV under vllm 0.34.0
                    extras_order = ("[vllm032]", "[vllm034]", "[vllm]")
                extra_installed = False
                for extra in extras_order:
                    target = f"{pllm_repo_dir}{extra}"
                    res = subprocess.run(
                        [*pip_prefix, "-e", target],
                        check=False, capture_output=True, text=True, timeout=420,
                    )
                    if res.returncode == 0:
                        extra_installed = True
                        install_notes.append(f"installed_extra={extra}")
                        break
                    install_notes.append(f"{extra}: {(res.stderr or res.stdout or '').strip()[-500:]}")
                if not extra_installed:
                    subprocess.run(
                        [*pip_prefix, "numpy"],
                        check=True, capture_output=True, text=True, timeout=180,
                    )
                    req_file = pllm_repo_dir / "requirements.txt"
                    if req_file.exists():
                        req_res = subprocess.run(
                            [*pip_prefix, "-r", str(req_file)],
                            check=False, capture_output=True, text=True, timeout=300,
                        )
                        if req_res.returncode != 0:
                            note = (req_res.stderr or req_res.stdout or "").strip()[-600:]
                            install_notes.append(f"requirements.txt: {note}")
                            print(f"[M4:upstream_pllm] requirements.txt partial failure (continuing): {note}", file=sys.stderr, flush=True)
                    subprocess.run(
                        [*pip_prefix, "-e", str(pllm_repo_dir)],
                        check=True, capture_output=True, text=True, timeout=300,
                    )
        except Exception as exc:
            stderr_txt = getattr(exc, "stderr", "") or str(exc)
            if install_notes:
                stderr_txt = "\n".join(install_notes[-3:]) + "\n\n" + stderr_txt
            rec = {
                "mode": "upstream_pllm",
                "preset": args.preset,
                "venv_dir": str(venv_dir),
                "status": "install_failed",
                "error_stderr": str(stderr_txt)[-1500:],
                "local_pllm_fp32_calibration": local_calib,
            }
            append_jsonl(rec_path, rec)
            return rec

    if not venv_py.exists():
        rec = {
            "mode": "upstream_pllm",
            "preset": args.preset,
            "venv_dir": str(venv_dir),
            "status": "incompatible",
            "error_stderr": f"Isolated venv not found at {venv_py}. Pass --install-upstream to provision it.",
            "local_pllm_fp32_calibration": local_calib,
        }
        append_jsonl(rec_path, rec)
        return rec

    pllm_git_commit = "unknown"
    if pllm_repo_dir.exists():
        try:
            pllm_git_commit = subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=str(pllm_repo_dir),
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip() or "unknown"
        except Exception:
            pllm_git_commit = "unknown"

    # Run each batch in a fresh isolated subprocess using verified pLLM v0.6.0 API
    # (doc_en/examples/08_inplace_ttt.ipynb) so vLLM releases GPU memory cleanly between batches.
    batch_results: List[Dict[str, Any]] = []
    meta_info: Dict[str, Any] = {"pllm_git_commit": pllm_git_commit}
    enforce_eager = bool(getattr(args, "pllm_enforce_eager", False))
    mem_util_override = getattr(args, "pllm_gpu_mem_util", None)
    sub_env = os.environ.copy()
    for bsz in batches:
        rem = budget.remaining_s()
        if rem is not None and rem < 25.0:
            batch_results.append({"batch_size": bsz, "status": "skipped_budget"})
            continue
        if mem_util_override is not None:
            gpu_mem_util = float(mem_util_override)
        elif bsz <= 4:
            gpu_mem_util = 0.48
        elif bsz <= 8:
            gpu_mem_util = 0.40
        else:
            gpu_mem_util = 0.35

        batch_runner = f"""
import inspect, json, sys
info = {{
    "venv_python_version": sys.version.split()[0],
    "vllm_version": None,
    "torch_version": None,
    "pllm_git_commit": {pllm_git_commit!r},
    "batch_size": {bsz},
    "gpu_memory_utilization": {gpu_mem_util!r},
    "enforce_eager": {enforce_eager!r},
    "pllm_cuda_graphs": {"eager_fallback" if enforce_eager else "auto"!r},
}}
def _is_oom(exc):
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda oom" in msg or "no free memory" in msg
try:
    import torch
    info["torch_version"] = torch.__version__
except Exception as exc:
    print(json.dumps({{**info, "status": "incompatible", "error_stderr": f"torch import failed: {{exc!r}}"}}))
    sys.exit(0)
try:
    import vllm
    from vllm import SamplingParams
    info["vllm_version"] = getattr(vllm, "__version__", "unknown")
except Exception as exc:
    print(json.dumps({{**info, "status": "incompatible", "error_stderr": f"vllm import failed: {{exc!r}}"}}))
    sys.exit(0)
try:
    import pllm
    from pllm.benchmark import throughput
    from pllm.workloads.inplace_ttt import InPlaceTTTConfig, InPlaceTTTWorkload
    info["pllm_version"] = getattr(pllm, "__version__", "unknown")
    info["pllm_exports"] = [n for n in dir(pllm) if not n.startswith("_")][:40]
except Exception as exc:
    print(json.dumps({{**info, "status": "incompatible", "error_stderr": f"pllm v0.6.0 API import failed: {{exc!r}}"}}))
    sys.exit(0)

try:
    model_name = {args.qwen4b_model!r}
    plen = {plen}
    bsz = {bsz}
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    ttt_cfg = InPlaceTTTConfig.from_checkpoint(model_name)
    mc_kwargs = dict(
        max_model_len=plen + 128,
        max_num_seqs=bsz,
        max_num_batched_tokens=max(plen + 128, 2048),
        enable_chunked_prefill=True,
        gpu_memory_utilization={gpu_mem_util!r},
    )
    if "cuda_graphs" in inspect.signature(pllm.ModelConfig).parameters:
        mc_kwargs["cuda_graphs"] = False if {enforce_eager!r} else "auto"
    model_cfg = pllm.ModelConfig(model_name, **mc_kwargs)
    workload = InPlaceTTTWorkload(ttt_cfg, dtype=torch.float32)

    # Log CPU-side state byte footprints before initializing vLLM engine
    try:
        plan = pllm.explain(workload, model_cfg)
        info["pllm_explain"] = {{
            "eager_reason": getattr(plan, "eager_reason", None),
            "peak_memory_bytes": getattr(plan, "peak_memory_bytes", None),
            "budget_errors": list(getattr(plan, "budget_errors", ()) or ()),
            "workload_host_syncs": getattr(plan, "workload_host_syncs", None),
            "states": [
                {{
                    "name": s.name,
                    "scope": s.scope,
                    "bytes_per_root": s.bytes_per_root,
                    "reserved_bytes": getattr(s, "reserved_bytes", None),
                    "max_admitted_lineages": getattr(s, "max_admitted_lineages", getattr(s, "roots", None)),
                    "placement": getattr(s, "placement", None),
                }}
                for s in (getattr(plan, "states", ()) or ())
            ],
        }}
    except Exception as exp_exc:
        info["pllm_explain"] = {{"error": repr(exp_exc)[:500]}}

    prompts = [{{"prompt_token_ids": [100 + (i * 13 + j) % 500 for j in range(plen)]}} for i in range(bsz)]
    sp = SamplingParams(temperature=0.0, max_tokens=64, ignore_eos=True)
    if hasattr(pllm, "make_llm"):
        with pllm.make_llm(model_cfg, workload=workload) as llm:
            res = throughput(llm, prompts, sp)
    elif hasattr(pllm, "LLM"):
        sig = inspect.signature(pllm.LLM)
        if "workload" in sig.parameters:
            llm = pllm.LLM(model_cfg, workload=workload)
        elif "dtype" in sig.parameters:
            llm = pllm.LLM(model_cfg, workload, dtype=torch.float32)
        else:
            llm = pllm.LLM(model_cfg, workload)
        res = throughput(llm, prompts, sp)
    else:
        raise RuntimeError(f"Cannot find pllm.make_llm or pllm.LLM (pllm_exports={{info['pllm_exports'][:20]}})")
    tok_s = None
    if isinstance(res, (int, float)):
        tok_s = float(res)
    elif isinstance(res, dict):
        for k in ("tok_s", "tokens_per_second", "throughput", "output_tok_s", "total_tok_s"):
            if k in res and isinstance(res[k], (int, float)):
                tok_s = float(res[k])
                break
        info["raw_throughput_result"] = {{k: (round(v, 4) if isinstance(v, float) else v) for k, v in list(res.items())[:12]}}
    else:
        info["raw_throughput_result"] = repr(res)[:400]
    peak_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0
    tpot_ms = round((bsz * 1000.0) / tok_s, 4) if (tok_s is not None and tok_s > 0.0) else None
    print(json.dumps({{
        **info,
        "status": "ok",
        "tok_s": round(tok_s, 2) if tok_s is not None else None,
        "tpot_ms": tpot_ms,
        "peak_vram_mb": round(peak_mb, 2),
        "error_stderr": None,
    }}))
except Exception as exc:
    st = "oom" if _is_oom(exc) else "incompatible"
    print(json.dumps({{**info, "status": st, "error_stderr": repr(exc)[-1200:]}}))
"""
        try:
            timeout_s = int(min(240, rem)) if rem is not None else 240
            proc = subprocess.run(
                [str(venv_py), "-c", batch_runner],
                capture_output=True, text=True, timeout=max(30, timeout_s), check=False, env=sub_env,
            )
            stdout_tail = (proc.stdout or "").strip().splitlines()
            entry: Dict[str, Any]
            if stdout_tail:
                try:
                    entry = json.loads(stdout_tail[-1])
                except json.JSONDecodeError:
                    entry = {
                        "batch_size": bsz,
                        "gpu_memory_utilization": gpu_mem_util,
                        "enforce_eager": enforce_eager,
                        "status": "crash_sigsegv" if proc.returncode == -11 else "incompatible",
                        "returncode": proc.returncode,
                        "error_stderr": (proc.stderr or proc.stdout)[-1200:],
                    }
            else:
                entry = {
                    "batch_size": bsz,
                    "gpu_memory_utilization": gpu_mem_util,
                    "enforce_eager": enforce_eager,
                    "status": "crash_sigsegv" if proc.returncode == -11 else "incompatible",
                    "returncode": proc.returncode,
                    "error_stderr": (proc.stderr or "empty stdout")[-1200:],
                }
            for mk in ("venv_python_version", "vllm_version", "torch_version", "pllm_version", "pllm_exports"):
                if mk in entry and entry[mk] is not None and mk not in meta_info:
                    meta_info[mk] = entry[mk]
            batch_results.append(entry)
        except Exception as exc:
            batch_results.append({
                "batch_size": bsz,
                "gpu_memory_utilization": gpu_mem_util,
                "enforce_eager": enforce_eager,
                "status": "incompatible",
                "error_stderr": repr(exc)[-1200:],
            })

    if any(r.get("status") == "ok" for r in batch_results):
        overall_status = "ok"
    elif any(r.get("status") == "oom" for r in batch_results):
        overall_status = "oom"
    else:
        overall_status = "incompatible"
    first_err = next((r.get("error_stderr") for r in batch_results if r.get("error_stderr")), None)
    rec = {
        "mode": "upstream_pllm",
        "preset": args.preset,
        "venv_dir": str(venv_dir),
        "model": args.qwen4b_model,
        "prompt_len": plen,
        "batches": batches,
        "pllm_extra": getattr(args, "pllm_extra", "auto"),
        "pllm_gpu_mem_util_override": mem_util_override,
        "enforce_eager": enforce_eager,
        **meta_info,
        "status": overall_status,
        "error_stderr": first_err,
        "results": batch_results,
        "local_pllm_fp32_calibration": local_calib,
    }
    append_jsonl(rec_path, rec)
    return rec


def main() -> None:
    parser = argparse.ArgumentParser(description="DualPage Round 2/3 M4: Multi-Model & Upstream pLLM")
    parser.add_argument("--mode", type=str, default="all", choices=("llama8b_e2e", "qwen14b_e2e", "upstream_pllm", "all"))
    parser.add_argument("--llama-model", type=str, default="YoungXuan/Llama-3.1-8B-NHS")
    parser.add_argument("--qwen14b-model", type=str, default="Qwen/Qwen3-14B")
    parser.add_argument("--qwen4b-model", type=str, default="zhongweixie/inplace-ttt-qwen3-4b-64k-ttt")
    parser.add_argument("--pllm-venv", type=str, default="/content/pllm_venv")
    parser.add_argument("--pllm-repo-dir", type=str, default="/content/pLLM_upstream")
    parser.add_argument("--pllm-extra", type=str, default="auto", choices=("auto", "vllm032", "vllm034"))
    parser.add_argument("--pllm-gpu-mem-util", type=float, default=None, help="Override adaptive gpu_memory_utilization (default: 0.48/0.40/0.35)")
    parser.add_argument("--pllm-enforce-eager", action="store_true", help="Disable pLLM CUDA graphs (cuda_graphs=False) as diagnostic fallback")
    parser.add_argument("--install-upstream", action="store_true")
    parser.add_argument(
        "--preset",
        type=str,
        default="cpu_smoke" if not torch.cuda.is_available() else "l4_pilot",
        choices=("cpu_smoke", "l4_pilot", "l4_gate", "g4_marathon", "h100_marathon", "a100_control"),
    )
    parser.add_argument("--wave", type=str, default="default")
    parser.add_argument("--part", type=str, default="default")
    parser.add_argument("--out-dir", type=str, default="results/m4_multimodel")
    parser.add_argument("--batches", type=str, default=None)
    parser.add_argument("--backends", type=str, default=None)
    parser.add_argument("--ttt-layer-counts", type=str, default=None)
    parser.add_argument("--prompt-len", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=12)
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

    summary: Dict[str, Any] = {
        "meta": collect_run_metadata({"args": vars(args)}),
        "modes": {},
    }
    modes = ["llama8b_e2e", "qwen14b_e2e", "upstream_pllm"] if args.mode == "all" else [args.mode]
    for m in modes:
        if budget.check_exhausted(reserve_s=5.0):
            break
        if m == "llama8b_e2e":
            summary["modes"]["llama8b_e2e"] = run_llama8b_e2e(args, out_dir=out_dir, device=device, dtype=dtype, budget=budget)
        elif m == "qwen14b_e2e":
            summary["modes"]["qwen14b_e2e"] = run_qwen14b_e2e(args, out_dir=out_dir, device=device, dtype=dtype, budget=budget)
        elif m == "upstream_pllm":
            summary["modes"]["upstream_pllm"] = run_upstream_pllm(args, out_dir=out_dir, device=device, dtype=dtype, budget=budget)

    summary["budget"] = budget.to_dict()
    summary["budget_exhausted"] = budget.exhausted_flag
    summary["kernel_telemetry"] = get_kernel_telemetry()
    write_json(out_dir / f"m4_meta_{args.mode}_{args.preset}.json", summary)
    print(
        f"[M4:{args.mode}:{args.preset}] Done "
        f"exhausted={budget.exhausted_flag} elapsed={budget.elapsed_s():.2f}s -> {out_dir}"
    )


if __name__ == "__main__":
    main()
