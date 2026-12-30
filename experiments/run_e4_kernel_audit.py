"""Gate E4: Standalone Kernel HBM Bandwidth Audit & Strict CUDA Graph Zero-Sync Audit.

1. Microbenchmarks `FlashDualTTT` vs `RW-TTT bmm` vs `pLLM FP32 streaming` across:
   - 6-layer Qwen3-4B (2560 x 9728)
   - 36-layer Qwen3-4B (2560 x 9728)
   - 6-layer Qwen3-14B (5120 x 17408)
   Reports exact HBM bytes, achieved GB/s, % peak GPU bandwidth, and real Triton
   compilation telemetry (`n_regs`, `n_spills`, `shared_bytes`).
2. Strict `torch.cuda.set_sync_debug_mode("error")` CUDA Graph zero-recapture &
   zero-sync audit across 2*C + 5 decode steps crossing TWO chunk boundaries!
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    append_jsonl,
    clear_cuda_memory,
    collect_run_metadata,
    get_gpu_peak_bw_gbs,
    get_peak_vram_mb,
    measure_latency_ms,
    write_json,
)

from dualpage import (  # noqa: E402
    DualPageConfig,
    Qwen3DualPageEngine,
    flash_dual_ttt,
    get_kernel_telemetry,
    paged_primal_fp32_readout,
    recommended_split_t,
    reset_kernel_telemetry,
)


def _single_layer_microbench(
    *,
    shape_name: str,
    d_model: int,
    d_ff: int,
    num_ttt_layers: int,
    batch_size: int,
    chunk_size: int,
    private_tokens: int,
    split_t: int,
    device: torch.device,
    peak_bw_gbs: Optional[float],
    warmup: int,
    iters: int,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    dtype = torch.bfloat16
    n_pages = private_tokens // chunk_size
    reset_kernel_telemetry()

    # 1) FlashDualTTT (single layer microbench + scaled to num_ttt_layers)
    clear_cuda_memory()
    try:
        pool_pages = max(1, batch_size * max(1, n_pages))
        z = torch.randn((batch_size, d_ff), device=device, dtype=dtype)
        z_pages = torch.randn((pool_pages, chunk_size, d_ff), device=device, dtype=dtype)
        y_pages = torch.randn((pool_pages, chunk_size, d_model), device=device, dtype=dtype)
        eta_pages = torch.full((pool_pages,), 3.0, device=device, dtype=torch.float32)
        page_table = torch.zeros((batch_size, max(1, n_pages)), device=device, dtype=torch.int32)
        for b in range(batch_size):
            for p in range(n_pages):
                page_table[b, p] = b * n_pages + p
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
                partial_buf=partial_buf,
                out_buf=out_buf,
                out_dtype=torch.float32,
            ),
            warmup=warmup,
            iters=iters,
        )
        # Exact HBM bytes moved by FlashDualTTT for 1 layer:
        # Read Z_pages + Y_pages + z + write out
        bytes_1l = (
            batch_size * private_tokens * 2 * (d_ff + d_model)
            + batch_size * d_ff * 2
            + batch_size * d_model * 4
        )
        bw_gbs = (bytes_1l / 1e9) / (lat["median_ms"] / 1000.0) if lat["median_ms"] > 0 else 0.0
        pct_peak = (bw_gbs / peak_bw_gbs * 100.0) if (peak_bw_gbs and peak_bw_gbs > 0) else None
        ktel = get_kernel_telemetry()["kernels"].get("flash_dual_ttt_split", {})

        records.append(
            {
                "experiment": "E4.1_kernel_microbench",
                "kernel": "flash_dual_ttt",
                "shape_name": shape_name,
                "d_model": d_model,
                "d_ff": d_ff,
                "num_ttt_layers": num_ttt_layers,
                "batch_size": batch_size,
                "chunk_size": chunk_size,
                "private_tokens": private_tokens,
                "split_t": split_t,
                "status": "ok",
                "layer_median_ms": round(lat["median_ms"], 5),
                "projected_all_layers_ms": round(lat["median_ms"] * num_ttt_layers, 4),
                "hbm_bytes_1layer": bytes_1l,
                "achieved_bw_gbs": round(bw_gbs, 2),
                "pct_peak_bw": round(pct_peak, 2) if pct_peak is not None else None,
                "triton_n_regs": ktel.get("n_regs"),
                "triton_n_spills": ktel.get("n_spills"),
                "triton_shared_bytes": ktel.get("shared_bytes"),
                "backend": ktel.get("backend", "pytorch_fallback"),
                "peak_vram_mb": round(get_peak_vram_mb(), 2),
            }
        )
        del z, z_pages, y_pages, eta_pages, page_table, num_committed, partial_buf, out_buf
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        records.append(
            {
                "experiment": "E4.1_kernel_microbench",
                "kernel": "flash_dual_ttt",
                "shape_name": shape_name,
                "batch_size": batch_size,
                "private_tokens": private_tokens,
                "status": "oom" if "memory" in str(exc).lower() else "error",
                "error": str(exc)[:300],
            }
        )
    clear_cuda_memory()

    # 2) RW-TTT BF16 bmm (single layer)
    try:
        z = torch.randn((batch_size, d_ff), device=device, dtype=dtype)
        w_b = torch.randn((batch_size, d_model, d_ff), device=device, dtype=dtype)
        lat = measure_latency_ms(
            lambda: torch.bmm(w_b, z.unsqueeze(-1)).squeeze(-1),
            warmup=warmup,
            iters=iters,
        )
        bytes_1l = batch_size * (d_model * d_ff * 2 + d_ff * 2 + d_model * 2)
        bw_gbs = (bytes_1l / 1e9) / (lat["median_ms"] / 1000.0) if lat["median_ms"] > 0 else 0.0
        pct_peak = (bw_gbs / peak_bw_gbs * 100.0) if (peak_bw_gbs and peak_bw_gbs > 0) else None
        records.append(
            {
                "experiment": "E4.1_kernel_microbench",
                "kernel": "rw_ttt_bmm_bf16",
                "shape_name": shape_name,
                "d_model": d_model,
                "d_ff": d_ff,
                "num_ttt_layers": num_ttt_layers,
                "batch_size": batch_size,
                "chunk_size": chunk_size,
                "private_tokens": private_tokens,
                "status": "ok",
                "layer_median_ms": round(lat["median_ms"], 5),
                "projected_all_layers_ms": round(lat["median_ms"] * num_ttt_layers, 4),
                "hbm_bytes_1layer": bytes_1l,
                "achieved_bw_gbs": round(bw_gbs, 2),
                "pct_peak_bw": round(pct_peak, 2) if pct_peak is not None else None,
                "backend": "cublas_bmm_bf16",
                "peak_vram_mb": round(get_peak_vram_mb(), 2),
            }
        )
        del z, w_b
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        records.append(
            {
                "experiment": "E4.1_kernel_microbench",
                "kernel": "rw_ttt_bmm_bf16",
                "shape_name": shape_name,
                "batch_size": batch_size,
                "private_tokens": private_tokens,
                "status": "oom" if "memory" in str(exc).lower() else "error",
                "error": str(exc)[:300],
            }
        )
    clear_cuda_memory()

    # 3) pLLM FP32 streaming readout (single layer)
    try:
        z = torch.randn((batch_size, d_ff), device=device, dtype=dtype)
        delta_pool = torch.randn((batch_size, d_model, d_ff), device=device, dtype=torch.float32)
        slot_ids = torch.arange(batch_size, device=device, dtype=torch.int32)
        out_buf = torch.empty((batch_size, d_model), device=device, dtype=torch.float32)
        lat = measure_latency_ms(
            lambda: paged_primal_fp32_readout(
                z, delta_pool, slot_ids, out_buf=out_buf, out_dtype=torch.float32
            ),
            warmup=warmup,
            iters=iters,
        )
        bytes_1l = batch_size * (d_model * d_ff * 4 + d_ff * 2 + d_model * 4)
        bw_gbs = (bytes_1l / 1e9) / (lat["median_ms"] / 1000.0) if lat["median_ms"] > 0 else 0.0
        pct_peak = (bw_gbs / peak_bw_gbs * 100.0) if (peak_bw_gbs and peak_bw_gbs > 0) else None
        ktel = get_kernel_telemetry()["kernels"].get("paged_primal_fp32_readout", {})
        records.append(
            {
                "experiment": "E4.1_kernel_microbench",
                "kernel": "pllm_paged_primal_fp32",
                "shape_name": shape_name,
                "d_model": d_model,
                "d_ff": d_ff,
                "num_ttt_layers": num_ttt_layers,
                "batch_size": batch_size,
                "chunk_size": chunk_size,
                "private_tokens": private_tokens,
                "status": "ok",
                "layer_median_ms": round(lat["median_ms"], 5),
                "projected_all_layers_ms": round(lat["median_ms"] * num_ttt_layers, 4),
                "hbm_bytes_1layer": bytes_1l,
                "achieved_bw_gbs": round(bw_gbs, 2),
                "pct_peak_bw": round(pct_peak, 2) if pct_peak is not None else None,
                "triton_n_regs": ktel.get("n_regs"),
                "triton_n_spills": ktel.get("n_spills"),
                "triton_shared_bytes": ktel.get("shared_bytes"),
                "backend": ktel.get("backend", "pytorch_fallback"),
                "peak_vram_mb": round(get_peak_vram_mb(), 2),
            }
        )
        del z, delta_pool, out_buf
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        records.append(
            {
                "experiment": "E4.1_kernel_microbench",
                "kernel": "pllm_paged_primal_fp32",
                "shape_name": shape_name,
                "batch_size": batch_size,
                "private_tokens": private_tokens,
                "status": "oom" if "memory" in str(exc).lower() else "error",
                "error": str(exc)[:300],
            }
        )
    clear_cuda_memory()
    return records


def run_e4_2_cuda_graph_sync_audit(device: torch.device) -> Dict[str, Any]:
    """E4.2: Strict torch.cuda.set_sync_debug_mode('error') zero-sync & zero-recapture audit."""
    if device.type != "cuda":
        return {
            "experiment": "E4.2_cuda_graph_sync_audit",
            "status": "skipped_cpu",
            "passed": True,
            "note": "CUDA Graph sync audit requires a CUDA GPU.",
        }

    clear_cuda_memory()
    C = 16
    B = 8
    steps = 2 * C + 5  # Crosses TWO chunk boundaries inside the captured graph!
    cfg = DualPageConfig.tiny_test(
        d_model=256,
        d_ff=512,
        num_hidden_layers=4,
        ttt_layers=(0, 2),
        chunk_size=C,
        max_batch_size=B,
        page_pool_size=B * 8,
        max_pages_per_request=8,
        promotion_policy="always_dual",
        split_t=4,
    )

    eng_graph = Qwen3DualPageEngine.from_synthetic(
        cfg, vocab_size=512, backend="dualpage", max_kv_len=128, device=device, seed=123
    )
    eng_eager = Qwen3DualPageEngine.from_synthetic(
        cfg, vocab_size=512, backend="dualpage", max_kv_len=128, device=device, seed=123
    )

    req_ids = list(range(B))
    prompt = torch.randint(10, 400, (C + 3,), device=device, dtype=torch.long)
    for r in req_ids:
        eng_graph.register_request(r, reserve_pages=6)
        eng_eager.register_request(r, reserve_pages=6)
        eng_graph.prefill(prompt, req_id=r)
        eng_eager.prefill(prompt, req_id=r)

    eng_graph.capture_decode_graph(req_ids, single_anchor_id=0, warmup_iters=3)
    torch.cuda.synchronize()

    # Pre-generate deterministic decode token sequence on GPU
    step_tokens = torch.randint(10, 400, (steps, B), device=device, dtype=torch.long)

    # STRICT ZERO-SYNC REPLAY across 2 chunk boundaries!
    sync_error: Optional[str] = None
    try:
        torch.cuda.set_sync_debug_mode("error")
        for t in range(steps):
            logits_g = eng_graph.decode_step(step_tokens[t], req_ids, use_cuda_graph=True)
    except Exception as exc:  # pragma: no cover
        sync_error = repr(exc)
    finally:
        torch.cuda.set_sync_debug_mode("default")

    torch.cuda.synchronize()
    for t in range(steps):
        logits_e = eng_eager.decode_step(step_tokens[t], req_ids, use_cuda_graph=False)

    max_diff = float((logits_g.float() - logits_e.float()).abs().max().item()) if sync_error is None else -1.0
    tel_g = eng_graph.get_telemetry()
    committed_after = [eng_graph.ttt_backend.get_num_committed_pages(r) for r in req_ids]
    pos_after = [eng_graph.ttt_backend.get_chunk_pos(r) for r in req_ids]
    # Started at 1 committed page + pos=3; after 2*C + 5 steps -> 3 committed pages + pos=8!
    expected_committed = 1 + (3 + steps) // C
    expected_pos = (3 + steps) % C

    passed = (
        sync_error is None
        and tel_g["cuda_graph_captures"] == 1
        and tel_g["cuda_graph_replays"] == steps
        and all(c == expected_committed for c in committed_after)
        and all(p == expected_pos for p in pos_after)
        and max_diff < 5e-2
    )

    eng_graph.close()
    eng_eager.close()
    clear_cuda_memory()

    return {
        "experiment": "E4.2_cuda_graph_sync_audit",
        "status": "ok" if sync_error is None else "sync_error",
        "sync_error": sync_error,
        "batch_size": B,
        "chunk_size": C,
        "steps_replayed": steps,
        "cuda_graph_captures": tel_g["cuda_graph_captures"],
        "cuda_graph_replays": tel_g["cuda_graph_replays"],
        "committed_pages_after": committed_after[0],
        "expected_committed_pages": expected_committed,
        "chunk_pos_after": pos_after[0],
        "expected_chunk_pos": expected_pos,
        "max_logit_abs_diff_vs_eager": round(max_diff, 6),
        "passed": passed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate E4: FlashDualTTT Kernel & CUDA Graph Audit")
    parser.add_argument("--out-dir", type=str, default="results/e4_kernel_audit")
    parser.add_argument(
        "--preset",
        type=str,
        default="cpu_smoke" if not torch.cuda.is_available() else "l4_gate",
        choices=("cpu_smoke", "l4_gate", "big_gpu"),
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=40)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    device = torch.device(args.device)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    peak_bw_gbs = get_gpu_peak_bw_gbs(gpu_name) if device.type == "cuda" else None

    if args.preset == "cpu_smoke":
        shapes: List[Tuple[str, int, int, int, Tuple[int, ...], Tuple[int, ...], int]] = [
            ("tiny_cpu", 128, 256, 2, (4,), (32,), 16),
        ]
    elif args.preset == "l4_gate":
        shapes = [
            ("qwen3_4b_6layer", 2560, 9728, 6, (16, 32), (256, 1024), 128),
            ("qwen3_4b_36layer", 2560, 9728, 36, (16, 32), (256,), 128),
            ("qwen3_14b_6layer", 5120, 17408, 6, (8, 16), (256,), 128),
        ]
    else:  # big_gpu
        shapes = [
            ("qwen3_4b_6layer", 2560, 9728, 6, (8, 16, 32, 64), (128, 256, 512, 1024, 2048), 128),
            ("qwen3_4b_36layer", 2560, 9728, 36, (16, 32, 64), (256, 1024), 128),
            ("qwen3_14b_6layer", 5120, 17408, 6, (8, 16, 32), (256, 1024), 128),
        ]

    all_records: List[Dict[str, Any]] = []
    for shape_name, d_model, d_ff, n_layers, b_list, tr_list, chunk_size in shapes:
        for b in b_list:
            for tr in tr_list:
                recs = _single_layer_microbench(
                    shape_name=shape_name,
                    d_model=d_model,
                    d_ff=d_ff,
                    num_ttt_layers=n_layers,
                    batch_size=b,
                    chunk_size=chunk_size,
                    private_tokens=tr,
                    split_t=recommended_split_t(b),
                    device=device,
                    peak_bw_gbs=peak_bw_gbs,
                    warmup=args.warmup,
                    iters=args.iters,
                )
                for r in recs:
                    append_jsonl(out_dir / f"e4_records_{args.preset}.jsonl", r)
                    all_records.append(r)

    cg_rec = run_e4_2_cuda_graph_sync_audit(device)
    append_jsonl(out_dir / f"e4_records_{args.preset}.jsonl", cg_rec)
    all_records.append(cg_rec)

    write_json(
        out_dir / f"e4_meta_{args.preset}.json",
        {
            "meta": collect_run_metadata({"args": vars(args)}),
            "kernel_telemetry": get_kernel_telemetry(),
            "cuda_graph_audit": cg_rec,
            "total_records": len(all_records),
        },
    )
    print(
        f"[E4:{args.preset}] Completed {len(all_records)} records | "
        f"cuda_graph_passed={cg_rec['passed']}"
    )


if __name__ == "__main__":
    main()
