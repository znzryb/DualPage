"""Round 2/3 M5: Architecture-Agnostic FlashDualTTT Roofline, T1 vs T2, Sensitivity, and Modes.

Modes (`--mode`):
- `roofline`: Runs identically on L4 (58-SM), A100 (108-SM), H100 (132-SM), and G4 (188-SM):
  - `Split-T in [1, 2, 4, 8, 16, 32, 64, 128]` x `B in [1, 8, 16, 32, 64, 128]` x `Tr in [256, 1024, 2048]`
  - Shared-page L2 broadcast test (all B reading same `m` pages vs distinct `m` pages)
  - `BLOCK_T/K/V` micro-tile sweep recording real `n_regs`, `n_spills`, `shared_bytes`,
    `effective_bw_gbps`, and `pct_peak_bw`
  - Optimal `B * S_SPLIT` wave scaling against SM count
- `t1_vs_t2`: Isolated Track T1 (0-FLOP commit) vs Track T2 (`clip_norm=1e-5` Gram norm
  clipping) inside static CUDA Graph (eager fallback on CPU).
- `sensitivity`: `physical_page_size`, `chunk_size`, TTT layer count ratio, `cost_aware_alpha`.
- `hard_sparse_speedup` (Round 3): Real Triton (or CPU fallback) decode latency across
  `skip_ratio in [0.0, 0.5, 0.75, 0.875]`, speedup vs dense 0.0, and `n_spills`.
- `decay_ttt_lact` (Round 3): Chunked exponential inter-chunk decay (`gamma in [1.0, 0.95, 0.9, 0.8]`)
  and large LaCT chunk sizes (`C in [1024, 2048, 4096]`), parity vs dense decayed reference,
  memory, promotion parity, and decode latency.
- `crossover_model` (Round 3): Analytical `DualPageConfig.t_star_eff` / bandwidth crossover vs
  measured Dual vs Primal/CoW steady-state decode latency on Qwen3-4B and Llama-3.1-8B.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    append_jsonl,
    clear_cuda_memory,
    collect_run_metadata,
    get_gpu_peak_bw_gbs,
    get_peak_vram_mb,
    load_completed_keys,
    measure_latency_ms,
    write_json,
)
from r2_utils import (  # noqa: E402
    WallBudget,
    dtype_from_str,
    is_oom_error,
    parse_float_list,
    parse_int_list,
)

from dualpage import (  # noqa: E402
    DualPageConfig,
    DualPageStateManager,
    Qwen3DualPageEngine,
    flash_dual_ttt,
    get_kernel_telemetry,
    paged_anchor_bf16_readout,
    paged_primal_fp32_readout,
    recommended_split_t,
    reset_kernel_telemetry,
)
from dualpage.kernels.flash_dual_ttt import select_flash_dual_ttt_config  # noqa: E402
from dualpage.manager import reference_decay_ttt_sequential  # noqa: E402
from dualpage.select_ttt import count_skipped_chunks  # noqa: E402


def _resolve_peak_bw_gbs(gpu_name: str) -> Optional[float]:
    """Resolve peak HBM bandwidth (GB/s), handling Hopper H100 SXM/HBM3 vs PCIe variants."""
    upper = gpu_name.upper()
    if "H100" in upper:
        if "PCIE" in upper:
            return 2000.0
        return 3350.0
    return get_gpu_peak_bw_gbs(gpu_name)


def _gpu_hw_info(device: torch.device) -> Dict[str, Any]:
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        name = torch.cuda.get_device_name(0)
        return {
            "gpu_name": name,
            "sm_count": int(props.multi_processor_count),
            "compute_cap": f"{props.major}.{props.minor}",
            "peak_bw_gbs": _resolve_peak_bw_gbs(name),
        }
    return {"gpu_name": "cpu", "sm_count": 1, "compute_cap": "cpu", "peak_bw_gbs": None}


def _bench_flash_dual_case(
    *,
    d_model: int,
    d_ff: int,
    batch_size: int,
    private_tokens: int,
    phys_page_size: int,
    split_t: int,
    block_t: int,
    block_k: int,
    block_v: int,
    shared_pages: bool,
    device: torch.device,
    dtype: torch.dtype,
    peak_bw_gbs: Optional[float],
    sm_count: int,
    warmup: int,
    iters: int,
) -> Dict[str, Any]:
    clear_cuda_memory()
    reset_kernel_telemetry()
    n_pages = max(1, private_tokens // phys_page_size)
    pool_pages = n_pages if shared_pages else (batch_size * n_pages)

    z = torch.randn((batch_size, d_ff), device=device, dtype=dtype)
    z_pages = torch.randn((pool_pages, phys_page_size, d_ff), device=device, dtype=dtype)
    y_pages = torch.randn((pool_pages, phys_page_size, d_model), device=device, dtype=dtype)
    eta_pages = torch.full((pool_pages,), 3.0, device=device, dtype=torch.float32)
    page_table = torch.zeros((batch_size, n_pages), device=device, dtype=torch.int32)
    for b in range(batch_size):
        for p in range(n_pages):
            page_table[b, p] = p if shared_pages else (b * n_pages + p)
    num_committed = torch.full((batch_size,), n_pages, device=device, dtype=torch.int32)
    slot_ids = torch.arange(batch_size, device=device, dtype=torch.int32)
    partial_buf = torch.empty((batch_size, split_t, d_model), device=device, dtype=torch.float32)
    out_buf = torch.empty((batch_size, d_model), device=device, dtype=torch.float32)

    lat = measure_latency_ms(
        lambda: flash_dual_ttt(
            z,
            z_pages,
            y_pages,
            eta_pages,
            page_table,
            num_committed,
            slot_ids,
            split_t=split_t,
            block_t=block_t,
            block_k=block_k,
            block_v=block_v,
            partial_buf=partial_buf,
            out_buf=out_buf,
            out_dtype=torch.float32,
        ),
        warmup=warmup,
        iters=iters,
    )
    med_s = lat["median_ms"] / 1000.0
    # Logical bytes moved (per-request stream) vs unique DRAM footprint (ideal L2 broadcast)
    logical_bytes = batch_size * private_tokens * 2 * (d_ff + d_model) + batch_size * (d_ff * 2 + d_model * 4)
    unique_bytes = pool_pages * phys_page_size * 2 * (d_ff + d_model) + batch_size * (d_ff * 2 + d_model * 4)
    eff_bw = (logical_bytes / 1e9) / med_s if med_s > 0 else 0.0
    unique_bw = (unique_bytes / 1e9) / med_s if med_s > 0 else 0.0
    pct_peak = (eff_bw / peak_bw_gbs * 100.0) if (peak_bw_gbs and peak_bw_gbs > 0) else None
    ktel = get_kernel_telemetry()["kernels"].get("flash_dual_ttt_split", {})
    total_ctas = batch_size * split_t

    return {
        "batch_size": batch_size,
        "private_tokens": private_tokens,
        "phys_page_size": phys_page_size,
        "split_t": split_t,
        "block_t": block_t,
        "block_k": block_k,
        "block_v": block_v,
        "shared_pages": shared_pages,
        "total_ctas": total_ctas,
        "waves_per_sm": round(total_ctas / float(max(1, sm_count)), 3),
        "median_ms": lat["median_ms"],
        "p95_ms": lat["p95_ms"],
        "effective_bw_gbps": round(eff_bw, 2),
        "unique_dram_bw_gbps": round(unique_bw, 2),
        "pct_peak_bw": round(pct_peak, 2) if pct_peak is not None else None,
        "n_regs": ktel.get("n_regs"),
        "n_spills": ktel.get("n_spills"),
        "shared_bytes": ktel.get("shared_bytes"),
        "num_warps": ktel.get("num_warps"),
        "num_stages": ktel.get("num_stages"),
        "peak_vram_mb": round(get_peak_vram_mb(), 2),
        "status": "ok",
    }


def run_roofline(
    args: argparse.Namespace,
    *,
    out_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    budget: WallBudget,
) -> Dict[str, Any]:
    rec_path = out_dir / "m5_roofline_records.jsonl"
    key_fields = ("preset", "subtest", "batch_size", "private_tokens", "split_t", "shared_pages", "block_t", "block_k", "block_v")
    done = load_completed_keys(rec_path, key_fields) if args.resume else set()

    hw = _gpu_hw_info(device)
    if args.preset == "cpu_smoke":
        d_model, d_ff = 64, 128
        phys_size = 16
        split_list = [1, 2, 4]
        b_list = [1, 4]
        tr_list = [32, 64]
        tiles = [(4, 32, 32), (8, 64, 32)]
        warmup, iters = 1, 3
    elif args.preset == "l4_pilot":
        d_model, d_ff = 2560, 9728
        phys_size = 128
        split_list = parse_int_list(args.split_t_list, [1, 2, 4, 8, 16, 32, 64, 128])
        b_list = parse_int_list(args.batches, [1, 8, 16, 32])
        tr_list = parse_int_list(args.tr_list, [256, 1024])
        tiles = [(8, 256, 256), (8, 512, 256), (16, 256, 256), (16, 512, 128)]
        warmup, iters = args.warmup, args.iters
    else:  # a100_control / g4_marathon
        d_model, d_ff = 2560, 9728
        phys_size = 128
        split_list = parse_int_list(args.split_t_list, [1, 2, 4, 8, 16, 32, 64, 128])
        b_list = parse_int_list(args.batches, [1, 8, 16, 32, 64, 128])
        tr_list = parse_int_list(args.tr_list, [256, 1024, 2048])
        tiles = [(8, 256, 256), (8, 512, 256), (16, 256, 256), (16, 512, 128), (16, 512, 256)]
        warmup, iters = args.warmup, args.iters

    newly_written = 0

    # 1) Split-T x B x Tr wave scaling sweep (distinct pages)
    for tr in tr_list:
        for bsz in b_list:
            for st in split_list:
                bt, bk, bv = (4, 32, 32) if args.preset == "cpu_smoke" else (8, 512, 256)
                key = (args.preset, "split_sweep", bsz, tr, st, False, bt, bk, bv)
                if key in done:
                    continue
                if budget.check_exhausted(reserve_s=10.0):
                    return {"newly_written": newly_written, "hw": hw, "budget_exhausted": True}
                try:
                    r = _bench_flash_dual_case(
                        d_model=d_model, d_ff=d_ff, batch_size=bsz, private_tokens=tr,
                        phys_page_size=phys_size, split_t=st, block_t=bt, block_k=bk, block_v=bv,
                        shared_pages=False, device=device, dtype=dtype,
                        peak_bw_gbs=hw["peak_bw_gbs"], sm_count=hw["sm_count"],
                        warmup=warmup, iters=iters,
                    )
                    r.update({"preset": args.preset, "subtest": "split_sweep", "d_model": d_model, "d_ff": d_ff, **hw})
                    append_jsonl(rec_path, r)
                    newly_written += 1
                except Exception as exc:
                    if is_oom_error(exc):
                        append_jsonl(rec_path, {"preset": args.preset, "subtest": "split_sweep", "batch_size": bsz, "private_tokens": tr, "split_t": st, "shared_pages": False, "block_t": bt, "block_k": bk, "block_v": bv, "status": "oom", "error": str(exc)[:250]})
                        newly_written += 1
                    else:
                        raise

    # 2) Shared-page L2 broadcast test (same m pages vs distinct m pages)
    tr_l2 = tr_list[-1]
    for bsz in b_list:
        for shared_flag in (True, False):
            st = recommended_split_t(bsz)
            bt, bk, bv = (4, 32, 32) if args.preset == "cpu_smoke" else (8, 512, 256)
            key = (args.preset, "l2_broadcast", bsz, tr_l2, st, shared_flag, bt, bk, bv)
            if key in done:
                continue
            if budget.check_exhausted(reserve_s=10.0):
                return {"newly_written": newly_written, "hw": hw, "budget_exhausted": True}
            try:
                r = _bench_flash_dual_case(
                    d_model=d_model, d_ff=d_ff, batch_size=bsz, private_tokens=tr_l2,
                    phys_page_size=phys_size, split_t=st, block_t=bt, block_k=bk, block_v=bv,
                    shared_pages=shared_flag, device=device, dtype=dtype,
                    peak_bw_gbs=hw["peak_bw_gbs"], sm_count=hw["sm_count"],
                    warmup=warmup, iters=iters,
                )
                r.update({"preset": args.preset, "subtest": "l2_broadcast", "d_model": d_model, "d_ff": d_ff, **hw})
                append_jsonl(rec_path, r)
                newly_written += 1
            except Exception as exc:
                if is_oom_error(exc):
                    append_jsonl(rec_path, {"preset": args.preset, "subtest": "l2_broadcast", "batch_size": bsz, "private_tokens": tr_l2, "split_t": st, "shared_pages": shared_flag, "block_t": bt, "block_k": bk, "block_v": bv, "status": "oom", "error": str(exc)[:250]})
                    newly_written += 1
                else:
                    raise

    # 3) BLOCK_T / BLOCK_K / BLOCK_V micro-tile sweep
    b_tile = b_list[-1]
    tr_tile = tr_list[-1]
    st_tile = recommended_split_t(b_tile)
    for bt, bk, bv in tiles:
        key = (args.preset, "tile_sweep", b_tile, tr_tile, st_tile, False, bt, bk, bv)
        if key in done:
            continue
        if budget.check_exhausted(reserve_s=10.0):
            return {"newly_written": newly_written, "hw": hw, "budget_exhausted": True}
        try:
            r = _bench_flash_dual_case(
                d_model=d_model, d_ff=d_ff, batch_size=b_tile, private_tokens=tr_tile,
                phys_page_size=phys_size, split_t=st_tile, block_t=bt, block_k=bk, block_v=bv,
                shared_pages=False, device=device, dtype=dtype,
                peak_bw_gbs=hw["peak_bw_gbs"], sm_count=hw["sm_count"],
                warmup=warmup, iters=iters,
            )
            r.update({"preset": args.preset, "subtest": "tile_sweep", "d_model": d_model, "d_ff": d_ff, **hw})
            append_jsonl(rec_path, r)
            newly_written += 1
        except Exception as exc:
            if is_oom_error(exc):
                append_jsonl(rec_path, {"preset": args.preset, "subtest": "tile_sweep", "batch_size": b_tile, "private_tokens": tr_tile, "split_t": st_tile, "shared_pages": False, "block_t": bt, "block_k": bk, "block_v": bv, "status": "oom", "error": str(exc)[:250]})
                newly_written += 1
            else:
                raise

    return {"newly_written": newly_written, "hw": hw}


def run_t1_vs_t2(
    args: argparse.Namespace,
    *,
    out_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    budget: WallBudget,
) -> Dict[str, Any]:
    """Isolated Track T1 (0-FLOP commit) vs Track T2 (device-side Gram norm clipping) comparison."""
    rec_path = out_dir / "m5_t1_vs_t2_records.jsonl"
    key_fields = ("preset", "track", "chunk_size", "batch_size")
    done = load_completed_keys(rec_path, key_fields) if args.resume else set()

    if args.preset == "cpu_smoke":
        chunks = [16]
        batches = [4]
        d_model, d_ff, n_hidden, t_layers = 64, 128, 4, (0, 2)
        warmup, iters = 1, 3
    else:
        chunks = parse_int_list(args.chunk_sizes, [128, 1024])
        batches = parse_int_list(args.batches, [16] if args.preset == "l4_pilot" else [16, 32])
        d_model, d_ff, n_hidden, t_layers = 2560, 9728, 36, (0, 6, 12, 18, 24, 30)
        warmup, iters = args.warmup, args.iters

    newly_written = 0
    for C in chunks:
        for bsz in batches:
            for track in ("T1", "T2"):
                key = (args.preset, track, C, bsz)
                if key in done:
                    continue
                if budget.check_exhausted(reserve_s=15.0):
                    return {"newly_written": newly_written, "budget_exhausted": True}

                clear_cuda_memory()
                pool_pages = max(32, bsz * 6)
                cfg = DualPageConfig(
                    d_model=d_model,
                    d_ff=d_ff,
                    num_hidden_layers=n_hidden,
                    num_attention_heads=4 if args.preset == "cpu_smoke" else 32,
                    num_key_value_heads=2 if args.preset == "cpu_smoke" else 8,
                    head_dim=(d_model // 4) if args.preset == "cpu_smoke" else 128,
                    ttt_layers=t_layers,
                    chunk_size=C,
                    track=track,
                    clip_norm=1e-5,
                    max_batch_size=bsz + 2,
                    page_pool_size=pool_pages,
                    max_pages_per_request=8,
                    promotion_policy="always_dual",
                    split_t=recommended_split_t(bsz),
                )
                w0 = [torch.randn((cfg.d_model, cfg.d_ff), device=device, dtype=dtype) * 0.02 for _ in cfg.ttt_layers]
                cw = [torch.randn((cfg.d_model, 1, 5), device=device, dtype=dtype) * 0.2 for _ in cfg.ttt_layers]
                pw = [torch.randn((cfg.d_model, cfg.d_model), device=device, dtype=dtype) * (1.0 / cfg.d_model ** 0.5) for _ in cfg.ttt_layers]
                mgr = DualPageStateManager(cfg, w0, cw, pw, device=device, dtype=dtype)
                req_ids = list(range(bsz))
                for r in req_ids:
                    mgr.register_request(r, reserve_pages=5)
                    sl = mgr.get_slot_id(r)
                    mgr.page_pool.num_committed_pages[sl] = 2
                    mgr.page_pool.chunk_pos[sl] = C // 2
                z_step = [torch.randn((bsz, cfg.d_ff), device=device, dtype=dtype) * 0.1 for _ in cfg.ttt_layers]
                t_step = [torch.randn((bsz, cfg.d_model), device=device, dtype=dtype) * 0.1 for _ in cfg.ttt_layers]
                slot_t = torch.tensor([mgr.get_slot_id(r) for r in req_ids], device=device, dtype=torch.int32)
                slot_l = slot_t.to(torch.long)
                pos_nb = torch.full((bsz,), C // 2, device=device, dtype=torch.int32)
                pos_b = torch.full((bsz,), C - 1, device=device, dtype=torch.int32)
                m_two = torch.full((bsz,), 2, device=device, dtype=torch.int32)

                import inspect as _inspect
                _supports_bc_kw = "boundary_commit_in_graph" in _inspect.signature(mgr.finish_decode_step).parameters

                def _non_boundary_step() -> None:
                    mgr.page_pool.chunk_pos.index_copy_(0, slot_l, pos_nb)
                    mgr.page_pool.num_committed_pages.index_copy_(0, slot_l, m_two)
                    for l in range(cfg.num_ttt_layers):
                        mgr.decode_layer_step(l, z_step[l], t_step[l], slot_t, single_anchor_id=0, advance_state=False)
                    if _supports_bc_kw:
                        mgr.finish_decode_step(slot_t, in_cuda_graph=True, boundary_commit_in_graph=False)
                    else:
                        mgr.finish_decode_step(slot_t, in_cuda_graph=True)

                def _boundary_step() -> None:
                    mgr.page_pool.chunk_pos.index_copy_(0, slot_l, pos_b)
                    mgr.page_pool.num_committed_pages.index_copy_(0, slot_l, m_two)
                    for l in range(cfg.num_ttt_layers):
                        mgr.decode_layer_step(l, z_step[l], t_step[l], slot_t, single_anchor_id=0, advance_state=False)
                    if _supports_bc_kw:
                        mgr.finish_decode_step(slot_t, in_cuda_graph=True, boundary_commit_in_graph=True)
                    else:
                        mgr.finish_decode_step(slot_t, in_cuda_graph=True)

                # Optional static CUDA Graph zero-sync verification on CUDA
                used_graph = False
                sync_error: Optional[str] = None
                graph_error: Optional[str] = None
                if device.type == "cuda":
                    try:
                        s = torch.cuda.Stream(device=device)
                        s.wait_stream(torch.cuda.current_stream(device=device))
                        with torch.cuda.stream(s):
                            for _ in range(2):
                                _non_boundary_step()
                            for _ in range(2):
                                _boundary_step()
                        torch.cuda.current_stream(device=device).wait_stream(s)
                        g_nb = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g_nb):
                            _non_boundary_step()
                        g_b = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g_b):
                            _boundary_step()
                        torch.cuda.synchronize()
                        torch.cuda.set_sync_debug_mode("error")
                        try:
                            g_nb.replay()
                            g_b.replay()
                        except Exception as exc:
                            sync_error = repr(exc)
                        finally:
                            torch.cuda.set_sync_debug_mode("default")
                        torch.cuda.synchronize()
                        lat_nb = measure_latency_ms(lambda: g_nb.replay(), warmup=warmup, iters=iters)
                        lat_b = measure_latency_ms(lambda: g_b.replay(), warmup=warmup, iters=iters)
                        used_graph = (sync_error is None)
                        del g_nb, g_b
                    except Exception as exc:
                        graph_error = repr(exc)
                        lat_nb = measure_latency_ms(_non_boundary_step, warmup=warmup, iters=iters)
                        lat_b = measure_latency_ms(_boundary_step, warmup=warmup, iters=iters)
                else:
                    lat_nb = measure_latency_ms(_non_boundary_step, warmup=warmup, iters=iters)
                    lat_b = measure_latency_ms(_boundary_step, warmup=warmup, iters=iters)

                amort_ms = ((C - 1) * lat_nb["median_ms"] + lat_b["median_ms"]) / float(C)
                rec = {
                    "preset": args.preset,
                    "track": track,
                    "chunk_size": C,
                    "batch_size": bsz,
                    "non_boundary_median_ms": lat_nb["median_ms"],
                    "boundary_commit_median_ms": lat_b["median_ms"],
                    "amortized_tpot_ms": round(amort_ms, 5),
                    "pool_bytes_mb": round(mgr.page_pool.memory_bytes() / (1024.0 ** 2), 3),
                    "peak_vram_mb": round(get_peak_vram_mb(), 2),
                    "used_cuda_graph": used_graph,
                    "sync_error": sync_error,
                    "graph_error": graph_error,
                    "actual_path": mgr.get_telemetry()["actual_execution_path"],
                    "status": "ok",
                }
                append_jsonl(rec_path, rec)
                newly_written += 1
                del mgr, w0, cw, pw, z_step, t_step
                clear_cuda_memory()

    return {"newly_written": newly_written}


def run_sensitivity(
    args: argparse.Namespace,
    *,
    out_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    budget: WallBudget,
) -> Dict[str, Any]:
    """Sweeps: physical_page_size, chunk_size, TTT layer ratio, and cost_aware_alpha."""
    rec_path = out_dir / "m5_sensitivity_records.jsonl"
    key_fields = ("preset", "axis", "value")
    done = load_completed_keys(rec_path, key_fields) if args.resume else set()
    hw = _gpu_hw_info(device)
    newly_written = 0

    if args.preset == "cpu_smoke":
        d_model, d_ff, n_hidden = 64, 128, 6
        c_fixed = 16
        phys_list = [4, 8, 16]
        chunk_list = [8, 16, 32]
        layer_ratios = [2, 3, 6]
        bsz = 4
        tr = 64
        warmup, iters = 1, 3
    else:
        d_model, d_ff, n_hidden = 2560, 9728, 36
        c_fixed = 1024
        phys_list = [32, 64, 128, 256, 1024]
        chunk_list = [128, 256, 512, 1024, 2048]
        layer_ratios = [6, 12, 18, 36]
        bsz = 16 if args.preset == "l4_pilot" else 32
        tr = 1024
        warmup, iters = args.warmup, args.iters

    alpha_list = parse_float_list(args.alphas, [0.5, 0.75, 1.0, 1.25, 1.5])

    # Axis 1: physical_page_size at fixed C_ttt
    for p_size in phys_list:
        key = (args.preset, "physical_page_size", str(p_size))
        if key in done or budget.check_exhausted(reserve_s=10.0):
            continue
        # Fragmentation: expected wasted tokens for mid-chunk tail (uniform over [0, C_ttt))
        avg_waste_toks = (p_size - 1) / 2.0
        waste_mb = bsz * avg_waste_toks * 2 * (d_ff + d_model) * (2 if args.preset == "cpu_smoke" else 6) / (1024.0 ** 2)
        r = _bench_flash_dual_case(
            d_model=d_model, d_ff=d_ff, batch_size=bsz, private_tokens=max(tr, p_size),
            phys_page_size=p_size, split_t=recommended_split_t(bsz),
            block_t=min(8, p_size) if args.preset != "cpu_smoke" else min(4, p_size),
            block_k=32 if args.preset == "cpu_smoke" else 512,
            block_v=32 if args.preset == "cpu_smoke" else 256,
            shared_pages=False, device=device, dtype=dtype,
            peak_bw_gbs=hw["peak_bw_gbs"], sm_count=hw["sm_count"],
            warmup=warmup, iters=iters,
        )
        # Mid-chunk fork copy latency & bytes via DualPageStateManager
        mid_pos = min(p_size - 1, max(2, p_size // 2))
        cfg_f = DualPageConfig(
            d_model=d_model, d_ff=d_ff, num_hidden_layers=n_hidden,
            num_attention_heads=4 if args.preset == "cpu_smoke" else 32,
            num_key_value_heads=2 if args.preset == "cpu_smoke" else 8,
            head_dim=(d_model // 4) if args.preset == "cpu_smoke" else 128,
            ttt_layers=(0, 2) if args.preset == "cpu_smoke" else (0, 6, 12, 18, 24, 30),
            chunk_size=c_fixed, physical_page_size=p_size, max_batch_size=8,
            page_pool_size=max(32, (c_fixed // p_size) * 8 + 8),
            max_pages_per_request=max(16, (c_fixed // p_size) * 4 + 4),
        )
        w0 = [torch.zeros((d_model, d_ff), device=device, dtype=dtype) for _ in cfg_f.ttt_layers]
        cw = [torch.zeros((d_model, 1, 5), device=device, dtype=dtype) for _ in cfg_f.ttt_layers]
        pw = [torch.zeros((d_model, d_model), device=device, dtype=dtype) for _ in cfg_f.ttt_layers]
        mgr = DualPageStateManager(cfg_f, w0, cw, pw, device=device, dtype=dtype)
        mgr.register_request(0, reserve_pages=(c_fixed // p_size) + 2)
        mgr.page_pool.chunk_pos[mgr.get_slot_id(0)] = mid_pos
        if device.type == "cuda":
            torch.cuda.synchronize()
        tf0 = time.perf_counter()
        mgr.fork_request(0, 1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        fork_ms = (time.perf_counter() - tf0) * 1000.0
        del mgr, w0, cw, pw
        clear_cuda_memory()

        append_jsonl(
            rec_path,
            {
                "preset": args.preset,
                "axis": "physical_page_size",
                "value": str(p_size),
                "c_ttt": c_fixed,
                "subpages_per_chunk": c_fixed // p_size,
                "expected_frag_mb": round(waste_mb, 3),
                "mid_chunk_fork_ms": round(fork_ms, 4),
                "kernel_median_ms": r["median_ms"],
                "effective_bw_gbps": r["effective_bw_gbps"],
                "pct_peak_bw": r["pct_peak_bw"],
                "status": "ok",
            },
        )
        newly_written += 1

    # Axis 2: logical chunk_size sweep
    for c_sz in chunk_list:
        key = (args.preset, "chunk_size", str(c_sz))
        if key in done or budget.check_exhausted(reserve_s=10.0):
            continue
        p_eff = min(c_sz, 16 if args.preset == "cpu_smoke" else 128)
        r = _bench_flash_dual_case(
            d_model=d_model, d_ff=d_ff, batch_size=bsz, private_tokens=max(tr, c_sz),
            phys_page_size=p_eff, split_t=recommended_split_t(bsz),
            block_t=min(4, p_eff) if args.preset == "cpu_smoke" else 8,
            block_k=32 if args.preset == "cpu_smoke" else 512,
            block_v=32 if args.preset == "cpu_smoke" else 256,
            shared_pages=False, device=device, dtype=dtype,
            peak_bw_gbs=hw["peak_bw_gbs"], sm_count=hw["sm_count"],
            warmup=warmup, iters=iters,
        )
        append_jsonl(
            rec_path,
            {
                "preset": args.preset,
                "axis": "chunk_size",
                "value": str(c_sz),
                "phys_page_size": p_eff,
                "kernel_median_ms": r["median_ms"],
                "effective_bw_gbps": r["effective_bw_gbps"],
                "pct_peak_bw": r["pct_peak_bw"],
                "status": "ok",
            },
        )
        newly_written += 1

    # Axis 3: TTT layer ratio scaling (6, 12, 18, 36)
    r_1l = _bench_flash_dual_case(
        d_model=d_model, d_ff=d_ff, batch_size=bsz, private_tokens=tr,
        phys_page_size=16 if args.preset == "cpu_smoke" else 128,
        split_t=recommended_split_t(bsz),
        block_t=4 if args.preset == "cpu_smoke" else 8,
        block_k=32 if args.preset == "cpu_smoke" else 512,
        block_v=32 if args.preset == "cpu_smoke" else 256,
        shared_pages=False, device=device, dtype=dtype,
        peak_bw_gbs=hw["peak_bw_gbs"], sm_count=hw["sm_count"],
        warmup=warmup, iters=iters,
    )
    for n_ttt in layer_ratios:
        key = (args.preset, "ttt_layer_count", str(n_ttt))
        if key in done:
            continue
        dual_mb = n_ttt * bsz * tr * 2 * (d_ff + d_model) / (1024.0 ** 2)
        pllm_mb = n_ttt * bsz * 4 * d_ff * d_model / (1024.0 ** 2)
        rw_mb = n_ttt * bsz * 2 * d_ff * d_model / (1024.0 ** 2)
        append_jsonl(
            rec_path,
            {
                "preset": args.preset,
                "axis": "ttt_layer_count",
                "value": str(n_ttt),
                "ttt_layer_ratio": round(n_ttt / float(n_hidden), 4),
                "est_total_ttt_ms": round(r_1l["median_ms"] * n_ttt, 4),
                "dual_state_mb": round(dual_mb, 2),
                "pllm_fp32_state_mb": round(pllm_mb, 2),
                "rw_ttt_bf16_state_mb": round(rw_mb, 2),
                "status": "ok",
            },
        )
        newly_written += 1

    # Axis 4: promotion threshold multiplier cost_aware_alpha
    for alpha in alpha_list:
        key = (args.preset, "cost_aware_alpha", str(alpha))
        if key in done:
            continue
        cfg_a = DualPageConfig(
            d_model=2560, d_ff=9728, chunk_size=1024,
            promotion_policy="cost_aware", cost_aware_alpha=alpha,
        )
        thresholds: Dict[str, Any] = {}
        for ba in (1, 4, 8, 16, 32):
            # Find smallest chunk count (1..16) triggering promotion
            trig = None
            for k_c in range(1, 17):
                if cfg_a.should_promote_cost_aware(
                    committed_tokens=k_c * 1024,
                    batch_sharing_anchor=ba,
                    remaining_expected_steps=128,
                    promo_latency_ms=8.0,
                    saved_ms_per_step=0.0,
                    vram_util_frac=0.0,
                ):
                    trig = k_c
                    break
            thresholds[f"Ba_{ba}"] = trig
        append_jsonl(
            rec_path,
            {
                "preset": args.preset,
                "axis": "cost_aware_alpha",
                "value": str(alpha),
                "t_star_bw_fp32": round(cfg_a.t_star_bw(4), 2),
                "t_star_bw_bf16": round(cfg_a.t_star_bw(2), 2),
                "promo_trigger_chunks": thresholds,
                "status": "ok",
            },
        )
        newly_written += 1

    return {"newly_written": newly_written}


def run_hard_sparse_speedup(
    args: argparse.Namespace,
    *,
    out_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    budget: WallBudget,
) -> Dict[str, Any]:
    """Measure real FlashDualTTT decode latency & speedup across hard-sparse Select-TTT skip ratios."""
    rec_path = out_dir / "m5_hard_sparse_speedup_records.jsonl"
    key_fields = ("preset", "batch_size", "skip_ratio", "n_chunks")
    done = load_completed_keys(rec_path, key_fields) if args.resume else set()
    hw = _gpu_hw_info(device)
    skip_ratios = parse_float_list(args.skip_ratios, [0.0, 0.5, 0.75, 0.875])

    if args.preset == "cpu_smoke":
        d_model, d_ff = 64, 128
        phys_size, n_chunks = 16, 8
        b_list = [4]
        warmup, iters = 1, 3
    elif args.preset == "l4_pilot":
        d_model, d_ff = 2560, 9728
        phys_size, n_chunks = 512, 8
        b_list = parse_int_list(args.batches, [16])
        warmup, iters = args.warmup, args.iters
    else:
        d_model, d_ff = 2560, 9728
        phys_size, n_chunks = 512, 8
        b_list = parse_int_list(args.batches, [16, 32])
        warmup, iters = args.warmup, args.iters

    newly_written = 0
    for bsz in b_list:
        tcfg = select_flash_dual_ttt_config(
            batch_size=bsz,
            d_ff=d_ff,
            d_model=d_model,
            page_size=phys_size,
            block_t=None,
            block_k=None,
            block_v=None,
        )
        clear_cuda_memory()
        pool_pages = bsz * n_chunks
        z = torch.randn((bsz, d_ff), device=device, dtype=dtype)
        z_pages = torch.randn((pool_pages, phys_size, d_ff), device=device, dtype=dtype)
        y_pages = torch.randn((pool_pages, phys_size, d_model), device=device, dtype=dtype)
        eta_pages = torch.full((pool_pages,), 3.0, device=device, dtype=torch.float32)
        page_table = torch.arange(pool_pages, device=device, dtype=torch.int32).view(bsz, n_chunks)
        num_committed = torch.full((bsz,), n_chunks, device=device, dtype=torch.int32)
        slot_ids = torch.arange(bsz, device=device, dtype=torch.int32)
        partial_buf = torch.empty(
            (bsz, tcfg["split_t"], d_model), device=device, dtype=torch.float32
        )
        out_buf = torch.empty((bsz, d_model), device=device, dtype=torch.float32)

        baseline_ms: Optional[float] = None
        for sr in skip_ratios:
            if budget.check_exhausted(reserve_s=10.0):
                return {"newly_written": newly_written, "hw": hw, "budget_exhausted": True}
            n_zero = min(n_chunks - 1, max(0, int(round(float(sr) * n_chunks))))
            n_keep = n_chunks - n_zero
            # Deterministic spaced-out mask keeping at least 1 chunk active (renormalized to sum to n_chunks)
            row = torch.zeros((n_chunks,), device=device, dtype=torch.float32)
            keep_val = 3.0 * float(n_chunks) / float(n_keep)
            for c_i in range(n_keep):
                row[c_i] = keep_val
            slot_eta = row.unsqueeze(0).expand(bsz, n_chunks).contiguous()
            skip_stats = count_skipped_chunks(slot_eta)

            # Numerical parity check vs explicit active-subset reference
            with torch.no_grad():
                out_sparse = flash_dual_ttt(
                    z,
                    z_pages,
                    y_pages,
                    eta_pages,
                    page_table,
                    num_committed,
                    slot_ids,
                    slot_eta_table=slot_eta,
                    subpages_per_chunk=1,
                    split_t=tcfg["split_t"],
                    block_t=tcfg["block_t"],
                    block_k=tcfg["block_k"],
                    block_v=tcfg["block_v"],
                    num_warps=tcfg["num_warps"],
                    num_stages=tcfg["num_stages"],
                    out_dtype=torch.float32,
                )
                ref_out = torch.zeros((bsz, d_model), device=device, dtype=torch.float32)
                for b in range(bsz):
                    zb_f = z[b].float()
                    for c_i in range(n_keep):
                        pid = int(page_table[b, c_i].item())
                        scores = (z_pages[pid].float() @ zb_f) * float(row[c_i].item())
                        ref_out[b] = ref_out[b] + (scores @ y_pages[pid].float())
                max_abs_err = float((out_sparse - ref_out).abs().max().item())

            reset_kernel_telemetry()
            lat = measure_latency_ms(
                lambda _se=slot_eta: flash_dual_ttt(
                    z,
                    z_pages,
                    y_pages,
                    eta_pages,
                    page_table,
                    num_committed,
                    slot_ids,
                    slot_eta_table=_se,
                    subpages_per_chunk=1,
                    split_t=tcfg["split_t"],
                    block_t=tcfg["block_t"],
                    block_k=tcfg["block_k"],
                    block_v=tcfg["block_v"],
                    num_warps=tcfg["num_warps"],
                    num_stages=tcfg["num_stages"],
                    partial_buf=partial_buf,
                    out_buf=out_buf,
                    out_dtype=torch.float32,
                ),
                warmup=warmup,
                iters=iters,
            )
            if sr == 0.0 or baseline_ms is None:
                baseline_ms = lat["median_ms"]
            speedup = (baseline_ms / lat["median_ms"]) if lat["median_ms"] > 0 else 0.0
            active_bytes = (
                bsz * n_keep * phys_size * 2 * (d_ff + d_model)
                + bsz * (d_ff * 2 + d_model * 4)
            )
            med_s = lat["median_ms"] / 1000.0
            eff_bw = (active_bytes / 1e9) / med_s if med_s > 0 else 0.0
            pct_peak = (
                (eff_bw / hw["peak_bw_gbs"] * 100.0)
                if (hw["peak_bw_gbs"] and hw["peak_bw_gbs"] > 0)
                else None
            )
            ktel = get_kernel_telemetry()["kernels"].get("flash_dual_ttt_split", {})
            backend = "triton_cuda" if ktel else "pytorch_fallback"

            key = (args.preset, bsz, float(sr), n_chunks)
            if key not in done:
                rec = {
                    "preset": args.preset,
                    "batch_size": bsz,
                    "n_chunks": n_chunks,
                    "phys_page_size": phys_size,
                    "d_model": d_model,
                    "d_ff": d_ff,
                    "skip_ratio": float(sr),
                    "effective_skip_ratio": round(skip_stats["effective_skip_ratio"], 6),
                    "zero_skipped_chunks": skip_stats["zero_skipped_chunks"],
                    "total_candidate_chunks": skip_stats["total_candidate_chunks"],
                    "median_ms": lat["median_ms"],
                    "p95_ms": lat["p95_ms"],
                    "speedup_vs_0": round(speedup, 4),
                    "effective_bw_gbps": round(eff_bw, 2),
                    "pct_peak_bw": round(pct_peak, 2) if pct_peak is not None else None,
                    "max_abs_err_vs_subset_ref": max_abs_err,
                    "n_regs": ktel.get("n_regs"),
                    "n_spills": ktel.get("n_spills"),
                    "shared_bytes": ktel.get("shared_bytes"),
                    "num_warps": ktel.get("num_warps", tcfg["num_warps"]),
                    "num_stages": ktel.get("num_stages", tcfg["num_stages"]),
                    "backend": backend,
                    **hw,
                    "status": "ok",
                }
                append_jsonl(rec_path, rec)
                newly_written += 1

        del z, z_pages, y_pages, eta_pages, page_table, num_committed, slot_ids, partial_buf, out_buf
        clear_cuda_memory()

    return {"newly_written": newly_written, "hw": hw}


def run_decay_ttt_lact(
    args: argparse.Namespace,
    *,
    out_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    budget: WallBudget,
) -> Dict[str, Any]:
    """Benchmark Decay-TTT / LaCT chunked exponential decay across gammas and large chunk sizes."""
    rec_path = out_dir / "m5_decay_ttt_lact_records.jsonl"
    key_fields = ("preset", "chunk_size", "gamma", "n_chunks")
    done = load_completed_keys(rec_path, key_fields) if args.resume else set()
    hw = _gpu_hw_info(device)
    gammas = parse_float_list(args.gammas, [1.0, 0.95, 0.9, 0.8])

    if args.preset == "cpu_smoke":
        chunk_sizes = parse_int_list(args.lact_chunk_sizes, [8, 16, 32])
        n_chunks = 4
        d_model, d_ff, n_hidden, t_layers = 64, 128, 4, (0,)
        warmup, iters = 1, 3
    else:
        chunk_sizes = parse_int_list(args.lact_chunk_sizes, [1024, 2048, 4096])
        n_chunks = 4
        d_model, d_ff, n_hidden, t_layers = 2560, 9728, 36, (0,)
        warmup, iters = args.warmup, args.iters

    newly_written = 0
    for C in chunk_sizes:
        if args.preset == "cpu_smoke":
            p_size = 8 if C == 16 else (16 if C == 32 else C)
        else:
            p_size = min(C, 256)
        sub = C // p_size
        tcfg = select_flash_dual_ttt_config(
            batch_size=1, d_ff=d_ff, d_model=d_model, page_size=p_size, block_t=None, block_k=None, block_v=None
        )
        for gamma in gammas:
            key = (args.preset, C, float(gamma), n_chunks)
            if key in done:
                continue
            if budget.check_exhausted(reserve_s=15.0):
                return {"newly_written": newly_written, "hw": hw, "budget_exhausted": True}

            clear_cuda_memory()
            reset_kernel_telemetry()
            try:
                cfg = DualPageConfig(
                    d_model=d_model,
                    d_ff=d_ff,
                    num_hidden_layers=n_hidden,
                    num_attention_heads=4 if args.preset == "cpu_smoke" else 32,
                    num_key_value_heads=2 if args.preset == "cpu_smoke" else 8,
                    head_dim=(d_model // 4) if args.preset == "cpu_smoke" else 128,
                    ttt_layers=t_layers,
                    chunk_size=C,
                    physical_page_size=p_size,
                    ttt_decay_gamma=float(gamma),
                    ttt_lr=0.1 if args.preset != "cpu_smoke" else 0.5,
                    promotion_policy="always_dual",
                    page_pool_size=max(16, (n_chunks + 2) * sub),
                    anchor_pool_size=4,
                    max_batch_size=4,
                    max_pages_per_request=(n_chunks + 3) * sub,
                    split_t=tcfg["split_t"],
                    block_t=tcfg["block_t"],
                    block_k=tcfg["block_k"],
                    block_v=tcfg["block_v"],
                )
                torch.manual_seed(42)
                w0 = [torch.randn((d_model, d_ff), device=device, dtype=dtype) * 0.02]
                cw = [torch.randn((d_model, 1, 5), device=device, dtype=dtype) * 0.2]
                pw = [
                    torch.randn((d_model, d_model), device=device, dtype=dtype)
                    * (1.0 / (d_model ** 0.5))
                ]
                z_seq = torch.randn((n_chunks * C, d_ff), device=device, dtype=dtype) * 0.1
                t_seq = torch.randn((n_chunks * C, d_model), device=device, dtype=dtype) * 0.1
                z_q = torch.randn((1, d_ff), device=device, dtype=dtype) * 0.1
                t_q = torch.randn((1, d_model), device=device, dtype=dtype) * 0.1

                mgr = DualPageStateManager(cfg, w0, cw, pw, device=device, dtype=dtype)
                mgr.register_request(0, reserve_pages=(n_chunks + 2) * sub)
                prefill_out = mgr.prefill_chunks(0, [z_seq], [t_seq], force_dual=True)[0]

                ref_out, ref_w = reference_decay_ttt_sequential(
                    w_down_0=w0[0],
                    z_seq=z_seq,
                    t_seq=t_seq,
                    conv_w=cw[0],
                    chunk_size=C,
                    ttt_lr=cfg.ttt_lr,
                    decay_gamma=float(gamma),
                    proj_w=pw[0],
                    track=cfg.track,
                    clip_norm=cfg.clip_norm,
                )
                prefill_diff = (prefill_out.float() - ref_out).abs()
                prefill_max_abs = float(prefill_diff.max().item())
                prefill_rel_l2 = float(
                    prefill_diff.norm().item() / max(ref_out.norm().item(), 1e-12)
                )

                w_dual = mgr.get_effective_weight_fp32(0, 0)
                w_diff = (w_dual - ref_w).abs()
                w_rel_l2 = float(w_diff.norm().item() / max(ref_w.norm().item(), 1e-12))
                w_max_abs = float(w_diff.max().item())

                slot_t = torch.tensor([mgr.get_slot_id(0)], device=device, dtype=torch.int32)
                decode_out = mgr.decode_layer_step(
                    0, z_q, t_q, slot_t, single_anchor_id=0, advance_state=False
                )
                decode_ref = z_q.float() @ ref_w.T
                dec_diff = (decode_out.float() - decode_ref).abs()
                decode_rel_l2 = float(
                    dec_diff.norm().item() / max(decode_ref.norm().item(), 1e-12)
                )

                lat = measure_latency_ms(
                    lambda: mgr.decode_layer_step(
                        0, z_q, t_q, slot_t, single_anchor_id=0, advance_state=False
                    ),
                    warmup=warmup,
                    iters=iters,
                )

                mgr.promote_to_primal(0)
                w_prom = mgr.get_effective_weight_fp32(0, 0)
                prom_diff = (w_prom - ref_w).abs()
                prom_rel_l2 = float(prom_diff.norm().item() / max(ref_w.norm().item(), 1e-12))

                ktel = get_kernel_telemetry()["kernels"].get("flash_dual_ttt_split", {})
                pool_mb = mgr.page_pool.memory_bytes() / (1024.0 ** 2)
                primal_fp32_mb = (4.0 * d_ff * d_model) / (1024.0 ** 2)
                primal_bf16_mb = (2.0 * d_ff * d_model) / (1024.0 ** 2)

                append_jsonl(
                    rec_path,
                    {
                        "preset": args.preset,
                        "chunk_size": C,
                        "phys_page_size": p_size,
                        "subpages_per_chunk": sub,
                        "gamma": float(gamma),
                        "n_chunks": n_chunks,
                        "total_tokens": n_chunks * C,
                        "d_model": d_model,
                        "d_ff": d_ff,
                        "use_slot_eta": mgr.get_telemetry()["use_slot_eta"],
                        "prefill_max_abs_err": prefill_max_abs,
                        "prefill_rel_l2_err": prefill_rel_l2,
                        "weight_max_abs_err": w_max_abs,
                        "weight_rel_l2_err": w_rel_l2,
                        "decode_rel_l2_err": decode_rel_l2,
                        "promote_weight_rel_l2_err": prom_rel_l2,
                        "decode_median_ms": lat["median_ms"],
                        "decode_p95_ms": lat["p95_ms"],
                        "pool_bytes_mb": round(pool_mb, 3),
                        "projected_6layer_dual_mb": round(
                            6 * n_chunks * C * 2 * (d_ff + d_model) / (1024.0 ** 2), 3
                        ),
                        "primal_fp32_1layer_mb": round(primal_fp32_mb, 3),
                        "primal_bf16_1layer_mb": round(primal_bf16_mb, 3),
                        "peak_vram_mb": round(get_peak_vram_mb(), 2),
                        "n_regs": ktel.get("n_regs"),
                        "n_spills": ktel.get("n_spills"),
                        "shared_bytes": ktel.get("shared_bytes"),
                        **hw,
                        "status": "ok",
                    },
                )
                newly_written += 1
                del mgr, w0, cw, pw, z_seq, t_seq, z_q, t_q
                clear_cuda_memory()
            except Exception as exc:
                if is_oom_error(exc):
                    append_jsonl(
                        rec_path,
                        {
                            "preset": args.preset,
                            "chunk_size": C,
                            "gamma": float(gamma),
                            "n_chunks": n_chunks,
                            "status": "oom",
                            "error": str(exc)[:250],
                        },
                    )
                    newly_written += 1
                else:
                    raise

    return {"newly_written": newly_written, "hw": hw}


def run_crossover_model(
    args: argparse.Namespace,
    *,
    out_dir: Path,
    device: torch.device,
    dtype: torch.dtype,
    budget: WallBudget,
) -> Dict[str, Any]:
    """Compare analytical DualPageConfig.t_star_eff crossover vs measured Dual vs Primal/CoW decode latency."""
    rec_path = out_dir / "m5_crossover_model_records.jsonl"
    key_fields = ("preset", "model_name", "batch_sharing_anchor", "private_tokens")
    done = load_completed_keys(rec_path, key_fields) if args.resume else set()
    hw = _gpu_hw_info(device)

    if args.preset == "cpu_smoke":
        models = [
            ("qwen3_4b_smoke", 64, 240, 2560, 9728),
            ("llama3_8b_smoke", 64, 224, 4096, 14336),
        ]
        ba_list = [1, 4]
        t_priv_list = [32, 64, 128]
        phys_size = 16
        warmup, iters = 1, 3
    elif args.preset == "l4_pilot":
        models = [
            ("qwen3_4b", 2560, 9728, 2560, 9728),
            ("llama3_8b", 4096, 14336, 4096, 14336),
        ]
        ba_list = [1, 4, 8, 16]
        t_priv_list = [512, 1024, 2048, 4096]
        phys_size = 256
        warmup, iters = args.warmup, args.iters
    else:
        models = [
            ("qwen3_4b", 2560, 9728, 2560, 9728),
            ("llama3_8b", 4096, 14336, 4096, 14336),
        ]
        ba_list = [1, 4, 8, 16, 32]
        t_priv_list = [512, 1024, 2048, 4096, 8192]
        phys_size = 256
        warmup, iters = args.warmup, args.iters

    newly_written = 0
    for model_name, d_model, d_ff, ref_d_model, ref_d_ff in models:
        ref_cfg = DualPageConfig(d_model=ref_d_model, d_ff=ref_d_ff, chunk_size=1024, ttt_proj=True)
        meas_cfg = DualPageConfig(
            d_model=d_model,
            d_ff=d_ff,
            chunk_size=max(phys_size, 32 if args.preset == "cpu_smoke" else 1024),
            ttt_proj=True,
        )
        for b_a in ba_list:
            tcfg = select_flash_dual_ttt_config(
                batch_size=b_a,
                d_ff=d_ff,
                d_model=d_model,
                page_size=phys_size,
                block_t=None,
                block_k=None,
                block_v=None,
            )
            for t_priv in t_priv_list:
                key = (args.preset, model_name, b_a, t_priv)
                if key in done:
                    continue
                if budget.check_exhausted(reserve_s=15.0):
                    return {"newly_written": newly_written, "hw": hw, "budget_exhausted": True}

                clear_cuda_memory()
                reset_kernel_telemetry()

                m_w_bf16 = float(meas_cfg.primal_matrix_bytes(2))
                m_w_fp32 = float(meas_cfg.primal_matrix_bytes(4))
                t_star_bw_bf16 = meas_cfg.t_star_bw(2)
                t_star_bw_fp32 = meas_cfg.t_star_bw(4)
                t_star_eff_bf16 = meas_cfg.t_star_eff(b_a, 2)
                t_star_eff_fp32 = meas_cfg.t_star_eff(b_a, 4)

                # Per-request analytical bytes (matching Theorem 1):
                # shared W_0 + shared W_target (amortized over B_a) + private Dual pages vs CoW private W / delta
                dual_bytes_per_req = (
                    ((m_w_bf16 + float(2 * d_model * d_model)) / float(b_a))
                    + float(t_priv) * float(meas_cfg.dual_token_read_bytes())
                )
                cow_bf16_bytes_per_req = m_w_bf16
                cow_fp32_bytes_per_req = (m_w_bf16 / float(b_a)) + m_w_fp32
                pred_dual_faster_bf16 = dual_bytes_per_req < cow_bf16_bytes_per_req
                pred_dual_faster_fp32 = dual_bytes_per_req < cow_fp32_bytes_per_req

                n_pages = max(1, t_priv // phys_size)
                pool_pages = b_a * n_pages
                status = "ok"
                dual_ms: Optional[float] = None
                cow_bf16_ms: Optional[float] = None
                cow_fp32_ms: Optional[float] = None
                ktel: Dict[str, Any] = {}
                try:
                    z = torch.randn((b_a, d_ff), device=device, dtype=dtype)
                    w0 = torch.randn((d_model, d_ff), device=device, dtype=dtype) * 0.02
                    proj_w = torch.randn((d_model, d_model), device=device, dtype=dtype) * (
                        1.0 / (d_model ** 0.5)
                    )
                    z_pages = torch.randn((pool_pages, phys_size, d_ff), device=device, dtype=dtype)
                    y_pages = torch.randn((pool_pages, phys_size, d_model), device=device, dtype=dtype)
                    eta_pages = torch.full((pool_pages,), 3.0, device=device, dtype=torch.float32)
                    page_table = torch.arange(pool_pages, device=device, dtype=torch.int32).view(
                        b_a, n_pages
                    )
                    num_committed = torch.full((b_a,), n_pages, device=device, dtype=torch.int32)
                    slot_ids = torch.arange(b_a, device=device, dtype=torch.int32)
                    partial_buf = torch.empty(
                        (b_a, tcfg["split_t"], d_model), device=device, dtype=torch.float32
                    )
                    out_buf = torch.empty((b_a, d_model), device=device, dtype=torch.float32)

                    def _dual_fn() -> torch.Tensor:
                        base_o = torch.matmul(z, w0.T).float()
                        u = flash_dual_ttt(
                            z,
                            z_pages,
                            y_pages,
                            eta_pages,
                            page_table,
                            num_committed,
                            slot_ids,
                            split_t=tcfg["split_t"],
                            block_t=tcfg["block_t"],
                            block_k=tcfg["block_k"],
                            block_v=tcfg["block_v"],
                            num_warps=tcfg["num_warps"],
                            num_stages=tcfg["num_stages"],
                            partial_buf=partial_buf,
                            out_buf=out_buf,
                            out_dtype=torch.float32,
                        )
                        return base_o + torch.matmul(u, proj_w.float())

                    lat_dual = measure_latency_ms(_dual_fn, warmup=warmup, iters=iters)
                    dual_ms = lat_dual["median_ms"]
                    ktel = get_kernel_telemetry()["kernels"].get("flash_dual_ttt_split", {})
                    del z_pages, y_pages, eta_pages, page_table, num_committed, partial_buf, out_buf
                    clear_cuda_memory()

                    cow_bf16_pool = torch.randn((b_a, d_model, d_ff), device=device, dtype=dtype) * 0.02
                    lat_cow_bf16 = measure_latency_ms(
                        lambda: paged_anchor_bf16_readout(z, cow_bf16_pool, slot_ids, slot_ids),
                        warmup=warmup,
                        iters=iters,
                    )
                    cow_bf16_ms = lat_cow_bf16["median_ms"]
                    del cow_bf16_pool
                    clear_cuda_memory()

                    try:
                        cow_delta_fp32 = (
                            torch.randn((b_a, d_model, d_ff), device=device, dtype=torch.float32) * 0.01
                        )
                        lat_cow_fp32 = measure_latency_ms(
                            lambda: torch.matmul(z, w0.T).float()
                            + paged_primal_fp32_readout(
                                z, cow_delta_fp32, slot_ids, out_dtype=torch.float32
                            ),
                            warmup=warmup,
                            iters=iters,
                        )
                        cow_fp32_ms = lat_cow_fp32["median_ms"]
                        del cow_delta_fp32
                    except Exception as exc:
                        if is_oom_error(exc):
                            status = "cow_fp32_oom"
                        else:
                            raise
                    del z, w0, proj_w, slot_ids
                except Exception as exc:
                    if is_oom_error(exc):
                        status = "oom"
                    else:
                        raise
                clear_cuda_memory()

                meas_dual_faster_bf16 = (
                    (dual_ms < cow_bf16_ms) if (dual_ms is not None and cow_bf16_ms is not None) else None
                )
                meas_dual_faster_fp32 = (
                    (dual_ms < cow_fp32_ms) if (dual_ms is not None and cow_fp32_ms is not None) else None
                )

                append_jsonl(
                    rec_path,
                    {
                        "preset": args.preset,
                        "model_name": model_name,
                        "d_model": d_model,
                        "d_ff": d_ff,
                        "batch_sharing_anchor": b_a,
                        "private_tokens": t_priv,
                        "phys_page_size": phys_size,
                        "t_star_bw_bf16": round(t_star_bw_bf16, 2),
                        "t_star_bw_fp32": round(t_star_bw_fp32, 2),
                        "t_star_eff_bf16": round(t_star_eff_bf16, 2),
                        "t_star_eff_fp32": round(t_star_eff_fp32, 2),
                        "gamma_w_bf16": round(meas_cfg.gamma_w(2), 4),
                        "gamma_w_fp32": round(meas_cfg.gamma_w(4), 4),
                        "ref_full_model_t_star_eff_bf16": round(ref_cfg.t_star_eff(b_a, 2), 2),
                        "ref_full_model_t_star_eff_fp32": round(ref_cfg.t_star_eff(b_a, 4), 2),
                        "pred_dual_bytes_per_req_mb": round(dual_bytes_per_req / (1024.0 ** 2), 4),
                        "pred_cow_bf16_bytes_per_req_mb": round(
                            cow_bf16_bytes_per_req / (1024.0 ** 2), 4
                        ),
                        "pred_cow_fp32_bytes_per_req_mb": round(
                            cow_fp32_bytes_per_req / (1024.0 ** 2), 4
                        ),
                        "pred_dual_faster_bf16": pred_dual_faster_bf16,
                        "pred_dual_faster_fp32": pred_dual_faster_fp32,
                        "dual_median_ms": dual_ms,
                        "cow_bf16_median_ms": cow_bf16_ms,
                        "cow_fp32_median_ms": cow_fp32_ms,
                        "measured_dual_faster_bf16": meas_dual_faster_bf16,
                        "measured_dual_faster_fp32": meas_dual_faster_fp32,
                        "prediction_match_bf16": (
                            (pred_dual_faster_bf16 == meas_dual_faster_bf16)
                            if meas_dual_faster_bf16 is not None
                            else None
                        ),
                        "prediction_match_fp32": (
                            (pred_dual_faster_fp32 == meas_dual_faster_fp32)
                            if meas_dual_faster_fp32 is not None
                            else None
                        ),
                        "dual_tile_cfg": tcfg,
                        "dual_kernel_n_spills": ktel.get("n_spills"),
                        "dual_kernel_shared_bytes": ktel.get("shared_bytes"),
                        "dual_kernel_n_regs": ktel.get("n_regs"),
                        **hw,
                        "status": status,
                    },
                )
                newly_written += 1

    return {"newly_written": newly_written, "hw": hw}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="DualPage Round 2/3 M5: Roofline, T1 vs T2, Sensitivity, Hard-Sparse, Decay-TTT & Crossover"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="all",
        choices=(
            "roofline",
            "t1_vs_t2",
            "sensitivity",
            "hard_sparse_speedup",
            "decay_ttt_lact",
            "crossover_model",
            "all",
        ),
    )
    parser.add_argument(
        "--preset",
        type=str,
        default="cpu_smoke" if not torch.cuda.is_available() else "l4_pilot",
        choices=("cpu_smoke", "l4_pilot", "g4_marathon", "a100_control"),
    )
    parser.add_argument("--wave", type=str, default="default")
    parser.add_argument("--part", type=str, default="default")
    parser.add_argument("--out-dir", type=str, default="results/m5_roofline_ablations")
    parser.add_argument("--split-t-list", type=str, default=None)
    parser.add_argument("--batches", type=str, default=None)
    parser.add_argument("--tr-list", type=str, default=None)
    parser.add_argument("--chunk-sizes", type=str, default=None)
    parser.add_argument("--skip-ratios", type=str, default="0.0,0.5,0.75,0.875")
    parser.add_argument("--gammas", type=str, default="1.0,0.95,0.9,0.8")
    parser.add_argument("--lact-chunk-sizes", type=str, default=None)
    parser.add_argument("--alphas", type=str, default="0.5,0.75,1.0,1.25,1.5")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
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
        "hw": _gpu_hw_info(device),
        "modes": {},
    }
    all_modes = [
        "roofline",
        "t1_vs_t2",
        "sensitivity",
        "hard_sparse_speedup",
        "decay_ttt_lact",
        "crossover_model",
    ]
    modes = all_modes if args.mode == "all" else [args.mode]
    for m in modes:
        if budget.check_exhausted(reserve_s=5.0):
            break
        if m == "roofline":
            summary["modes"]["roofline"] = run_roofline(args, out_dir=out_dir, device=device, dtype=dtype, budget=budget)
        elif m == "t1_vs_t2":
            summary["modes"]["t1_vs_t2"] = run_t1_vs_t2(args, out_dir=out_dir, device=device, dtype=dtype, budget=budget)
        elif m == "sensitivity":
            summary["modes"]["sensitivity"] = run_sensitivity(args, out_dir=out_dir, device=device, dtype=dtype, budget=budget)
        elif m == "hard_sparse_speedup":
            summary["modes"]["hard_sparse_speedup"] = run_hard_sparse_speedup(args, out_dir=out_dir, device=device, dtype=dtype, budget=budget)
        elif m == "decay_ttt_lact":
            summary["modes"]["decay_ttt_lact"] = run_decay_ttt_lact(args, out_dir=out_dir, device=device, dtype=dtype, budget=budget)
        elif m == "crossover_model":
            summary["modes"]["crossover_model"] = run_crossover_model(args, out_dir=out_dir, device=device, dtype=dtype, budget=budget)

    summary["budget"] = budget.to_dict()
    summary["budget_exhausted"] = budget.exhausted_flag
    summary["kernel_telemetry"] = get_kernel_telemetry()
    write_json(out_dir / f"m5_meta_{args.mode}_{args.preset}.json", summary)
    print(
        f"[M5:{args.mode}:{args.preset}] Done "
        f"exhausted={budget.exhausted_flag} elapsed={budget.elapsed_s():.2f}s -> {out_dir}"
    )


if __name__ == "__main__":
    main()
