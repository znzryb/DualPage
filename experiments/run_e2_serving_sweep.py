"""Gate E2: High-Concurrency Serving Throughput, TPOT, Peak VRAM & OOM Cliff Sweep.

Sweeps across:
- Chunk sizes C in {128, 1024}
- Workloads: shared_prefix, zero_prefix, best_of_n_tree
- Batch sizes B and private committed lengths T_r (empirically locating T* crossover)
- Methods: dualpage, pllm_fp32, rw_ttt_bf16, static_base

Features:
- Presets: `cpu_smoke`, `l4_gate`, `big_gpu`, `big_gpu_scaling`
- Clean OOM catching (logs status='oom' + peak VRAM without crashing)
- Per-config flush+fsync JSONL checkpointing with automatic resume
- Strict VRAM hygiene (`clear_cuda_memory()`) between every configuration
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    append_jsonl,
    clear_cuda_memory,
    collect_run_metadata,
    get_peak_vram_mb,
    load_completed_keys,
    measure_latency_ms,
    write_json,
)

from dualpage import (  # noqa: E402
    DualPageConfig,
    DualPageStateManager,
    PLLMFP32Baseline,
    RWTTTBaseline,
    StaticBaseBaseline,
    get_kernel_telemetry,
    recommended_split_t,
)


def _make_config(
    model_shape: str,
    chunk_size: int,
    batch_size: int,
    n_pages_per_req: int,
    workload: str,
) -> DualPageConfig:
    # Reserve exact pages needed (+ staging headroom) so VRAM measurement reflects true demand
    if workload == "best_of_n_tree" and n_pages_per_req > 0:
        # Shared tree prefix pages + 2 staging pages per branch
        pool_pages = max(16, n_pages_per_req + batch_size * 2 + 4)
    else:
        pool_pages = max(16, batch_size * (n_pages_per_req + 2) + 4)

    common_kw = dict(
        chunk_size=chunk_size,
        max_batch_size=max(batch_size, 4),
        page_pool_size=pool_pages,
        max_pages_per_request=max(16, n_pages_per_req + 4),
        anchor_pool_size=8,
        promotion_policy="always_dual",
        split_t=recommended_split_t(batch_size),
    )
    if model_shape == "qwen3_4b_6layer":
        return DualPageConfig.qwen3_4b_6layer(**common_kw)
    if model_shape == "qwen3_4b_36layer":
        return DualPageConfig.qwen3_4b_36layer(**common_kw)
    if model_shape == "qwen3_14b_6layer":
        return DualPageConfig.qwen3_14b_6layer(**common_kw)
    if model_shape == "tiny_cpu":
        return DualPageConfig.tiny_test(
            d_model=128, d_ff=256, num_hidden_layers=4, ttt_layers=(0, 2), **common_kw
        )
    raise ValueError(f"Unknown model_shape {model_shape!r}")


def _benchmark_one_config(
    *,
    model_shape: str,
    method: str,
    workload: str,
    chunk_size: int,
    batch_size: int,
    private_tokens: int,
    device: torch.device,
    warmup: int,
    iters: int,
) -> Dict[str, Any]:
    clear_cuda_memory()
    n_pages = private_tokens // chunk_size
    cfg = _make_config(model_shape, chunk_size, batch_size, n_pages, workload)
    dtype = torch.bfloat16

    base_rec: Dict[str, Any] = {
        "model_shape": model_shape,
        "method": method,
        "workload": workload,
        "chunk_size": chunk_size,
        "batch_size": batch_size,
        "private_tokens": private_tokens,
        "committed_pages_per_req": n_pages,
        "t_star_bw_bf16": round(cfg.t_star_bw(2), 1),
        "t_star_bw_fp32": round(cfg.t_star_bw(4), 1),
        "t_star_eff_fp32": round(cfg.t_star_eff(batch_size, 4), 1),
    }

    try:
        # Shared base layer parameters (frozen W_0, conv_w, proj_w)
        w0 = [
            torch.randn((cfg.d_model, cfg.d_ff), device=device, dtype=dtype) * 0.02
            for _ in range(cfg.num_ttt_layers)
        ]
        cw = [
            torch.randn((cfg.d_model, 1, 5), device=device, dtype=dtype) * 0.2
            for _ in range(cfg.num_ttt_layers)
        ]
        pw = [
            torch.randn((cfg.d_model, cfg.d_model), device=device, dtype=dtype) * (1.0 / cfg.d_model ** 0.5)
            for _ in range(cfg.num_ttt_layers)
        ]

        if method == "dualpage":
            mgr: Any = DualPageStateManager(cfg, w0, cw, pw, device=device, dtype=dtype)
        elif method == "pllm_fp32":
            mgr = PLLMFP32Baseline(cfg, w0, cw, pw, device=device, dtype=dtype)
        elif method == "rw_ttt_bf16":
            mgr = RWTTTBaseline(cfg, w0, cw, pw, device=device, dtype=dtype)
        elif method == "static_base":
            mgr = StaticBaseBaseline(cfg, w0, device=device, dtype=dtype)
        else:
            raise ValueError(f"Unknown method {method!r}")

        req_ids = list(range(batch_size))

        # Populate realistic non-zero state according to workload (prevents GPU zero-page compression)
        if method == "dualpage":
            mgr.page_pool.z_pages.normal_(0.0, 0.05)
            mgr.page_pool.y_pages.normal_(0.0, 0.05)
            mgr.page_pool.t_hist.normal_(0.0, 0.05)
            shared_anchor = 0
            if workload == "shared_prefix":
                # Register 1 shared read-only Radix Anchor (zero-copy shared across all B requests!)
                anchor_tensors = [w.clone() for w in w0]
                shared_anchor = mgr.anchor_pool.register_anchor(
                    anchor_tensors,
                    prefix_key=("shared_prefix_16k",),
                    num_prefix_chunks=16,
                    acquire_ref=False,
                )

            if workload == "best_of_n_tree":
                # Root request has `n_pages` committed Dual pages; fork into B-1 branches O(1)!
                mgr.register_request(0, anchor_id=shared_anchor, reserve_pages=n_pages + 2)
                if n_pages > 0:
                    slot0 = mgr.get_slot_id(0)
                    mgr.page_pool.num_committed_pages[slot0] = n_pages
                    mgr._requests[0].last_known_committed = n_pages
                for rid in range(1, batch_size):
                    mgr.fork_request(0, rid, reserve_pages=2)
            else:
                for rid in req_ids:
                    mgr.register_request(rid, anchor_id=shared_anchor, reserve_pages=n_pages + 2)
                    if n_pages > 0:
                        slot = mgr.get_slot_id(rid)
                        mgr.page_pool.num_committed_pages[slot] = n_pages
                        mgr._requests[rid].last_known_committed = n_pages
            single_anchor_id = shared_anchor
        else:
            for rid in req_ids:
                mgr.register_request(rid)
            if method == "pllm_fp32":
                mgr.delta_pool.normal_(0.0, 0.02)
                mgr.z_tail.normal_(0.0, 0.05)
                mgr.t_tail.normal_(0.0, 0.05)
            elif method == "rw_ttt_bf16":
                mgr.w_pool.normal_(0.0, 0.02)
                mgr.z_tail.normal_(0.0, 0.05)
                mgr.t_tail.normal_(0.0, 0.05)
            single_anchor_id = None

        slots = torch.tensor(
            [mgr.get_slot_id(r) for r in req_ids], device=device, dtype=torch.int32
        )
        contiguous = slots.tolist() == list(range(batch_size))
        z_batch = [
            torch.randn((batch_size, cfg.d_ff), device=device, dtype=dtype) * 0.2
            for _ in range(cfg.num_ttt_layers)
        ]
        t_batch = [
            torch.randn((batch_size, cfg.d_model), device=device, dtype=dtype) * 0.2
            for _ in range(cfg.num_ttt_layers)
        ]

        # Hold chunk_pos at steady_pos=2 (when C >= 4) so DualPage honestly pays the
        # pos >= 2 streaming 5-tap Conv1D Y_pages write cost on 100% of timed steps.
        steady_pos = min(2, max(0, chunk_size - 2))
        if method == "dualpage":
            mgr.page_pool.chunk_pos.fill_(steady_pos)
        elif hasattr(mgr, "chunk_pos"):
            mgr.chunk_pos.fill_(steady_pos)

        def _step_fn() -> None:
            for l in range(cfg.num_ttt_layers):
                if method == "dualpage":
                    mgr.decode_layer_step(
                        l, z_batch[l], t_batch[l], slots, single_anchor_id=single_anchor_id
                    )
                elif method == "rw_ttt_bf16":
                    mgr.decode_layer_step(
                        l, z_batch[l], t_batch[l], slots, contiguous_slots=contiguous
                    )
                else:
                    mgr.decode_layer_step(l, z_batch[l], t_batch[l], slots)
            if method == "dualpage":
                mgr.page_pool.chunk_pos.fill_(steady_pos)
            elif hasattr(mgr, "chunk_pos"):
                mgr.chunk_pos.fill_(steady_pos)

        lat = measure_latency_ms(_step_fn, warmup=warmup, iters=iters)
        tpot_ms = lat["median_ms"]
        tok_per_s = (float(batch_size) / (tpot_ms / 1000.0)) if tpot_ms > 0 else 0.0
        peak_vram_mb = get_peak_vram_mb()
        tel = mgr.get_telemetry()
        state_bytes = (
            tel["page_pool"]["pool_bytes"] + tel["anchor_pool"]["non_base_bytes"]
            if method == "dualpage"
            else tel.get("state_bytes", 0)
        )

        rec = {
            **base_rec,
            "status": "ok",
            "tpot_median_ms": round(tpot_ms, 4),
            "tpot_mean_ms": round(lat["mean_ms"], 4),
            "tpot_p95_ms": round(lat["p95_ms"], 4),
            "throughput_tok_s": round(tok_per_s, 2),
            "peak_vram_mb": round(peak_vram_mb, 2),
            "ttt_state_mb": round(state_bytes / (1024.0 ** 2), 2),
            "actual_path": tel.get("actual_execution_path", method),
        }
        del mgr, w0, cw, pw, z_batch, t_batch
        clear_cuda_memory()
        return rec

    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        is_oom = isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()
        peak_vram_mb = get_peak_vram_mb()
        clear_cuda_memory()
        return {
            **base_rec,
            "status": "oom" if is_oom else "error",
            "error": str(exc)[:300],
            "peak_vram_mb": round(peak_vram_mb, 2),
        }


def _build_sweep_grid(preset: str) -> List[Tuple[str, str, str, int, int, int]]:
    """Return list of `(model_shape, method, workload, chunk_size, batch_size, private_tokens)`."""
    grid: List[Tuple[str, str, str, int, int, int]] = []
    methods = ("dualpage", "pllm_fp32", "rw_ttt_bf16", "static_base")

    if preset == "cpu_smoke":
        for m in methods:
            grid.append(("tiny_cpu", m, "shared_prefix", 16, 4, 32))
            grid.append(("tiny_cpu", m, "zero_prefix", 16, 4, 32))
            grid.append(("tiny_cpu", m, "best_of_n_tree", 16, 4, 32))
        return grid

    if preset == "l4_gate":
        # Fits cleanly in 22 GB L4 while demonstrating speedup, OOM cliff, and T* crossover
        # 1) Primary working point A: C=128, T_r=256 across B={8, 16, 32}
        for workload in ("shared_prefix", "zero_prefix", "best_of_n_tree"):
            for b in (8, 16, 32):
                for m in methods:
                    grid.append(("qwen3_4b_6layer", m, workload, 128, b, 256))
        # 2) Working point B: C=1024 across T_r in {0, 1024, 2048} at B=16
        for tr in (0, 1024, 2048):
            for m in methods:
                grid.append(("qwen3_4b_6layer", m, "shared_prefix", 1024, 16, tr))
        # 3) Empirical T* crossover sweep at B=16, C=128
        for tr in (128, 512, 1024, 2048, 4096):
            for m in ("dualpage", "pllm_fp32", "rw_ttt_bf16"):
                grid.append(("qwen3_4b_6layer", m, "zero_prefix", 128, 16, tr))
        return grid

    if preset == "big_gpu":
        # Full A100 40GB / G4 95GB sweep up to B=128
        for workload in ("shared_prefix", "zero_prefix", "best_of_n_tree"):
            for b in (8, 16, 32, 64, 128):
                for m in methods:
                    grid.append(("qwen3_4b_6layer", m, workload, 128, b, 256))
        for tr in (0, 1024, 2048, 4096):
            for b in (16, 32, 64):
                for m in methods:
                    grid.append(("qwen3_4b_6layer", m, "shared_prefix", 1024, b, tr))
        # Fine-grained empirical T* crossover curve at B=32, C=128
        for tr in (0, 128, 256, 512, 1024, 2048, 3072, 4096, 5120):
            for m in ("dualpage", "pllm_fp32", "rw_ttt_bf16"):
                grid.append(("qwen3_4b_6layer", m, "zero_prefix", 128, 32, tr))
        return grid

    if preset == "big_gpu_scaling":
        # State-size scaling: full 36-layer Qwen3-4B & 6-layer Qwen3-14B
        for shape in ("qwen3_4b_36layer", "qwen3_14b_6layer"):
            for b in (4, 8, 16, 32):
                for m in methods:
                    grid.append((shape, m, "shared_prefix", 128, b, 256))
                    grid.append((shape, m, "shared_prefix", 1024, b, 1024))
        return grid

    raise ValueError(f"Unknown preset {preset!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate E2: DualPage Serving Throughput & VRAM Sweep")
    parser.add_argument("--out-dir", type=str, default="results/e2_serving_sweep")
    parser.add_argument(
        "--preset",
        type=str,
        default="cpu_smoke" if not torch.cuda.is_available() else "l4_gate",
        choices=("cpu_smoke", "l4_gate", "big_gpu", "big_gpu_scaling"),
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    records_path = out_dir / f"e2_records_{args.preset}.jsonl"
    key_fields = ("model_shape", "method", "workload", "chunk_size", "batch_size", "private_tokens")
    completed = load_completed_keys(records_path, key_fields)

    grid = _build_sweep_grid(args.preset)
    device = torch.device(args.device)
    new_count = 0
    oom_count = 0

    for item in grid:
        if item in completed:
            continue
        model_shape, method, workload, chunk_size, batch_size, private_tokens = item
        rec = _benchmark_one_config(
            model_shape=model_shape,
            method=method,
            workload=workload,
            chunk_size=chunk_size,
            batch_size=batch_size,
            private_tokens=private_tokens,
            device=device,
            warmup=args.warmup,
            iters=args.iters,
        )
        append_jsonl(records_path, rec)
        new_count += 1
        if rec["status"] == "oom":
            oom_count += 1

    write_json(
        out_dir / f"e2_meta_{args.preset}.json",
        {
            "meta": collect_run_metadata({"args": vars(args)}),
            "kernel_telemetry": get_kernel_telemetry(),
            "total_grid_configs": len(grid),
            "newly_executed": new_count,
            "resumed_skipped": len(completed),
            "oom_configs": oom_count,
            "records_path": str(records_path),
        },
    )
    print(
        f"[E2:{args.preset}] Grid={len(grid)} | Executed={new_count} | "
        f"Skipped(resume)={len(completed)} | OOMs={oom_count}"
    )


if __name__ == "__main__":
    main()
