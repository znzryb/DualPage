"""Gate E3: Phase-Skew Stress Test, Best-of-16 Fork & 20% Settlement Rollback, and Promotion Latency.

Evaluates:
- E3.1: Aligned vs staggered chunk phases across B requests for C in {128, 1024}
        (measuring DualPage zero-skew 0-FLOP commit vs RW-TTT write-split slowdown vs pLLM FP32).
- E3.2: Best-of-16 tree fork & 20% Settlement rejection rollback latency (us/ms) & peak VRAM.
- E3.3: Dual -> Primal single Tensor-Core GEMM promotion latency across T_r in {256, 1024, 2048, 4096}.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    append_jsonl,
    clear_cuda_memory,
    collect_run_metadata,
    get_peak_vram_mb,
    measure_latency_ms,
    write_json,
)

from dualpage import (  # noqa: E402
    DualPageConfig,
    DualPageStateManager,
    PLLMFP32Baseline,
    RWTTTBaseline,
    get_kernel_telemetry,
    recommended_split_t,
)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_e3_1_phase_skew(
    device: torch.device,
    out_dir: Path,
    *,
    preset: str,
) -> List[Dict[str, Any]]:
    """E3.1: Aligned vs staggered chunk phases across B requests."""
    records: List[Dict[str, Any]] = []
    dtype = torch.bfloat16

    if preset == "cpu_smoke":
        configs = [("tiny_cpu", 16, 4, 32)]
    elif preset == "l4_gate":
        configs = [("qwen3_4b_6layer", 128, 16, 256)]
    else:
        # Exact multiples of chunk_size so aligned & staggered execute identical total commits!
        configs = [("qwen3_4b_6layer", 128, 32, 256), ("qwen3_4b_6layer", 1024, 16, 1024)]

    for shape, chunk_size, batch_size, num_steps in configs:
        assert num_steps % chunk_size == 0, "num_steps must be an exact multiple of chunk_size"
        expected_commits_in_window = batch_size * (num_steps // chunk_size)
        for method in ("dualpage", "rw_ttt_bf16", "pllm_fp32"):
            for phase_mode in ("aligned", "staggered"):
                clear_cuda_memory()
                pages_needed_per_req = 2 + (num_steps // chunk_size) + 4
                common_kw = dict(
                    chunk_size=chunk_size,
                    max_batch_size=batch_size,
                    page_pool_size=max(32, batch_size * pages_needed_per_req),
                    max_pages_per_request=max(16, pages_needed_per_req + 2),
                    promotion_policy="always_dual",
                    split_t=recommended_split_t(batch_size),
                )
                cfg = (
                    DualPageConfig.tiny_test(d_model=128, d_ff=256, num_hidden_layers=4, ttt_layers=(0, 2), **common_kw)
                    if shape == "tiny_cpu"
                    else DualPageConfig.qwen3_4b_6layer(**common_kw)
                )

                mgr: Any = None
                w0 = cw = pw = z_step = t_step = None
                aligned_init_pos = chunk_size // 2
                try:
                    w0 = [torch.randn((cfg.d_model, cfg.d_ff), device=device, dtype=dtype) * 0.02 for _ in range(cfg.num_ttt_layers)]
                    cw = [torch.randn((cfg.d_model, 1, 5), device=device, dtype=dtype) * 0.2 for _ in range(cfg.num_ttt_layers)]
                    pw = [torch.randn((cfg.d_model, cfg.d_model), device=device, dtype=dtype) * (1.0 / cfg.d_model ** 0.5) for _ in range(cfg.num_ttt_layers)]

                    if method == "dualpage":
                        mgr = DualPageStateManager(cfg, w0, cw, pw, device=device, dtype=dtype)
                        mgr.page_pool.z_pages.normal_(0.0, 0.05)
                        mgr.page_pool.y_pages.normal_(0.0, 0.05)
                    elif method == "rw_ttt_bf16":
                        mgr = RWTTTBaseline(cfg, w0, cw, pw, device=device, dtype=dtype)
                        mgr.w_pool.normal_(0.0, 0.02)
                    else:
                        mgr = PLLMFP32Baseline(cfg, w0, cw, pw, device=device, dtype=dtype)
                        mgr.delta_pool.normal_(0.0, 0.02)

                    req_ids = list(range(batch_size))
                    for r in req_ids:
                        init_pos = (
                            aligned_init_pos
                            if phase_mode == "aligned"
                            else (r * chunk_size) // batch_size
                        )
                        if method == "dualpage":
                            mgr.register_request(r, reserve_pages=pages_needed_per_req - 1)
                            slot = mgr.get_slot_id(r)
                            # Give 2 committed pages baseline
                            mgr.page_pool.num_committed_pages[slot] = 2
                            mgr._requests[r].last_known_committed = 2
                            mgr.page_pool.chunk_pos[slot] = init_pos
                        else:
                            mgr.register_request(r)
                            mgr.set_chunk_pos(r, init_pos)

                    if method == "dualpage":
                        mgr.ensure_staging_capacity(req_ids, lookahead=(num_steps // chunk_size) + 3)

                    z_step = [torch.randn((batch_size, cfg.d_ff), device=device, dtype=dtype) * 0.2 for _ in range(cfg.num_ttt_layers)]
                    t_step = [torch.randn((batch_size, cfg.d_model), device=device, dtype=dtype) * 0.2 for _ in range(cfg.num_ttt_layers)]

                    # Warmup 2 steps
                    for _ in range(2):
                        mgr.decode_step(req_ids, z_step, t_step)
                    _sync(device)

                    # Re-initialize phase cleanly before timing `num_steps`
                    # aligned starts at C//2 to match staggered mean phase ((B-1)/B * C/2),
                    # guaranteeing equal mean Dual page count AND exact equal commits_in_window.
                    for r in req_ids:
                        init_pos = (
                            aligned_init_pos
                            if phase_mode == "aligned"
                            else (r * chunk_size) // batch_size
                        )
                        if method == "dualpage":
                            slot = mgr.get_slot_id(r)
                            mgr.page_pool.num_committed_pages[slot] = 2
                            mgr._requests[r].last_known_committed = 2
                            mgr.page_pool.chunk_pos[slot] = init_pos
                        else:
                            mgr.set_chunk_pos(r, init_pos)

                    tel_before = mgr.get_telemetry()
                    commits_before = tel_before.get(
                        "write_commits",
                        tel_before.get("round1plus", {}).get("zero_flop_commits", 0),
                    )
                    splits_before = tel_before.get("phase_split_events", 0)

                    _sync(device)
                    t0 = time.perf_counter()
                    for _ in range(num_steps):
                        mgr.decode_step(req_ids, z_step, t_step)
                    _sync(device)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0

                    tpot_ms = elapsed_ms / float(num_steps)
                    tok_s = (batch_size * num_steps) / (elapsed_ms / 1000.0)
                    tel = mgr.get_telemetry()
                    commits_after = tel.get(
                        "write_commits",
                        tel.get("round1plus", {}).get("zero_flop_commits", 0),
                    )
                    commits_in_window = commits_after - commits_before
                    assert commits_in_window == expected_commits_in_window, (
                        f"Expected {expected_commits_in_window} commits in window for "
                        f"{method}/{phase_mode}, got {commits_in_window}"
                    )
                    rec = {
                        "experiment": "E3.1_phase_skew",
                        "model_shape": shape,
                        "method": method,
                        "phase_mode": phase_mode,
                        "chunk_size": chunk_size,
                        "batch_size": batch_size,
                        "num_steps": num_steps,
                        "status": "ok",
                        "total_ms": round(elapsed_ms, 3),
                        "tpot_ms": round(tpot_ms, 4),
                        "throughput_tok_s": round(tok_s, 2),
                        "peak_vram_mb": round(get_peak_vram_mb(), 2),
                        "phase_split_events": tel.get("phase_split_events", 0) - splits_before,
                        "write_commits": commits_in_window,
                        "expected_commits": expected_commits_in_window,
                        "actual_path": tel.get("actual_execution_path", method),
                    }
                except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                    rec = {
                        "experiment": "E3.1_phase_skew",
                        "model_shape": shape,
                        "method": method,
                        "phase_mode": phase_mode,
                        "chunk_size": chunk_size,
                        "batch_size": batch_size,
                        "status": "oom" if "memory" in str(exc).lower() else "error",
                        "error": str(exc)[:300],
                        "peak_vram_mb": round(get_peak_vram_mb(), 2),
                    }
                finally:
                    del mgr, w0, cw, pw, z_step, t_step
                    clear_cuda_memory()
                append_jsonl(out_dir / "e3_records.jsonl", rec)
                records.append(rec)
    return records


def run_e3_2_fork_and_rollback(
    device: torch.device,
    out_dir: Path,
    *,
    preset: str,
) -> List[Dict[str, Any]]:
    """E3.2: Best-of-16 Tree Fork + 20% Settlement Rejection Rollback latency & VRAM."""
    records: List[Dict[str, Any]] = []
    dtype = torch.bfloat16

    n_branches = 8 if preset == "cpu_smoke" else 16
    shape = "tiny_cpu" if preset == "cpu_smoke" else "qwen3_4b_6layer"
    chunk_size = 16 if preset == "cpu_smoke" else 128
    committed_pages = 2  # 2 committed chunks before rollback/fork

    for method in ("dualpage", "rw_ttt_bf16", "pllm_fp32"):
        clear_cuda_memory()
        common_kw = dict(
            chunk_size=chunk_size,
            max_batch_size=n_branches + 2,
            page_pool_size=n_branches * 4 + 16,
            max_pages_per_request=16,
            promotion_policy="always_dual",
        )
        cfg = (
            DualPageConfig.tiny_test(d_model=128, d_ff=256, num_hidden_layers=4, ttt_layers=(0, 2), **common_kw)
            if shape == "tiny_cpu"
            else DualPageConfig.qwen3_4b_6layer(**common_kw)
        )

        mgr: Any = None
        w0 = cw = pw = None
        try:
            w0 = [torch.randn((cfg.d_model, cfg.d_ff), device=device, dtype=dtype) * 0.02 for _ in range(cfg.num_ttt_layers)]
            cw = [torch.randn((cfg.d_model, 1, 5), device=device, dtype=dtype) * 0.2 for _ in range(cfg.num_ttt_layers)]
            pw = [torch.randn((cfg.d_model, cfg.d_model), device=device, dtype=dtype) * (1.0 / cfg.d_model ** 0.5) for _ in range(cfg.num_ttt_layers)]

            if method == "dualpage":
                mgr = DualPageStateManager(cfg, w0, cw, pw, device=device, dtype=dtype)
                mgr.register_request(0, reserve_pages=committed_pages + 2)
                slot0 = mgr.get_slot_id(0)
                mgr.page_pool.num_committed_pages[slot0] = committed_pages
                mgr._requests[0].last_known_committed = committed_pages
            elif method == "rw_ttt_bf16":
                mgr = RWTTTBaseline(cfg, w0, cw, pw, device=device, dtype=dtype)
                mgr.register_request(0)
                mgr.snapshot_request(0)
            else:
                mgr = PLLMFP32Baseline(cfg, w0, cw, pw, device=device, dtype=dtype)
                mgr.register_request(0)
                mgr.snapshot_request(0)

            # 1) Measure Best-of-N tree fork (1 -> N branches)
            _sync(device)
            t0 = time.perf_counter()
            for b in range(1, n_branches):
                mgr.fork_request(0, b)
            _sync(device)
            fork_total_ms = (time.perf_counter() - t0) * 1000.0
            fork_per_branch_us = (fork_total_ms * 1000.0) / float(n_branches - 1)
            peak_after_fork_mb = get_peak_vram_mb()

            # 2) Measure 20% Settlement rejection rollback across 20% of branches (min 1)
            n_reject = max(1, int(round(0.20 * n_branches)))
            reject_ids = list(range(1, 1 + n_reject))
            if method != "dualpage":
                for rid in reject_ids:
                    mgr.snapshot_request(rid)

            _sync(device)
            t1 = time.perf_counter()
            for rid in reject_ids:
                if method == "dualpage":
                    mgr.rollback_request(rid, to_page_count=1)
                else:
                    mgr.rollback_request(rid)
            _sync(device)
            rb_total_ms = (time.perf_counter() - t1) * 1000.0
            rb_per_req_us = (rb_total_ms * 1000.0) / float(n_reject)
            peak_after_rb_mb = get_peak_vram_mb()

            tel = mgr.get_telemetry()
            rec = {
                "experiment": "E3.2_fork_and_settlement_rollback",
                "model_shape": shape,
                "method": method,
                "n_branches": n_branches,
                "n_rejected_20pct": n_reject,
                "status": "ok",
                "fork_total_ms": round(fork_total_ms, 4),
                "fork_per_branch_us": round(fork_per_branch_us, 2),
                "rollback_total_ms": round(rb_total_ms, 4),
                "rollback_per_req_us": round(rb_per_req_us, 2),
                "peak_vram_after_fork_mb": round(peak_after_fork_mb, 2),
                "peak_vram_after_rollback_mb": round(peak_after_rb_mb, 2),
                "actual_path": tel.get("actual_execution_path", method),
            }
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            rec = {
                "experiment": "E3.2_fork_and_settlement_rollback",
                "model_shape": shape,
                "method": method,
                "n_branches": n_branches,
                "status": "oom" if "memory" in str(exc).lower() else "error",
                "error": str(exc)[:300],
                "peak_vram_mb": round(get_peak_vram_mb(), 2),
            }
        finally:
            del mgr, w0, cw, pw
            clear_cuda_memory()

        append_jsonl(out_dir / "e3_records.jsonl", rec)
        records.append(rec)
    return records


def run_e3_3_promotion_latency(
    device: torch.device,
    out_dir: Path,
    *,
    preset: str,
) -> List[Dict[str, Any]]:
    """E3.3: Measure exact Dual -> Primal single Tensor-Core GEMM promotion latency."""
    records: List[Dict[str, Any]] = []
    dtype = torch.bfloat16
    shape = "tiny_cpu" if preset == "cpu_smoke" else "qwen3_4b_6layer"
    chunk_size = 16 if preset == "cpu_smoke" else 128
    tr_list = (32, 64) if preset == "cpu_smoke" else (256, 1024, 2048, 4096)

    for tr in tr_list:
        clear_cuda_memory()
        n_pages = tr // chunk_size
        common_kw = dict(
            chunk_size=chunk_size,
            max_batch_size=4,
            page_pool_size=max(16, n_pages + 4),
            max_pages_per_request=max(16, n_pages + 4),
            anchor_pool_size=8,
            promotion_policy="always_dual",
        )
        cfg = (
            DualPageConfig.tiny_test(d_model=128, d_ff=256, num_hidden_layers=4, ttt_layers=(0, 2), **common_kw)
            if shape == "tiny_cpu"
            else DualPageConfig.qwen3_4b_6layer(**common_kw)
        )
        w0 = [torch.randn((cfg.d_model, cfg.d_ff), device=device, dtype=dtype) * 0.02 for _ in range(cfg.num_ttt_layers)]
        cw = [torch.randn((cfg.d_model, 1, 5), device=device, dtype=dtype) * 0.2 for _ in range(cfg.num_ttt_layers)]
        pw = [torch.randn((cfg.d_model, cfg.d_model), device=device, dtype=dtype) * (1.0 / cfg.d_model ** 0.5) for _ in range(cfg.num_ttt_layers)]
        mgr = DualPageStateManager(cfg, w0, cw, pw, device=device, dtype=dtype)
        mgr.page_pool.z_pages.normal_(0.0, 0.05)
        mgr.page_pool.y_pages.normal_(0.0, 0.05)

        warmup_runs = 2
        timed_runs = 8
        samples_ms: List[float] = []
        is_cuda = device.type == "cuda"

        for run_idx in range(warmup_runs + timed_runs):
            # Setup strictly OUTSIDE timer
            mgr.register_request(0, reserve_pages=n_pages + 2)
            slot = mgr.get_slot_id(0)
            mgr.page_pool.num_committed_pages[slot] = n_pages
            mgr._requests[0].last_known_committed = n_pages
            _sync(device)

            if is_cuda:
                ev_start = torch.cuda.Event(enable_timing=True)
                ev_end = torch.cuda.Event(enable_timing=True)
                ev_start.record()
                mgr.promote_to_primal(0)
                ev_end.record()
                torch.cuda.synchronize(device)
                dur_ms = float(ev_start.elapsed_time(ev_end))
            else:
                t0 = time.perf_counter()
                mgr.promote_to_primal(0)
                dur_ms = (time.perf_counter() - t0) * 1000.0

            # Teardown strictly OUTSIDE timer
            mgr.free_request(0)
            mgr.anchor_pool.evict_unreferenced()

            if run_idx >= warmup_runs:
                samples_ms.append(dur_ms)

        samples_sorted = sorted(samples_ms)
        median_ms = samples_sorted[len(samples_sorted) // 2]
        mean_ms = sum(samples_sorted) / float(len(samples_sorted))
        rec = {
            "experiment": "E3.3_promotion_latency",
            "model_shape": shape,
            "chunk_size": chunk_size,
            "promoted_tokens": tr,
            "promoted_pages": n_pages,
            "num_ttt_layers": cfg.num_ttt_layers,
            "promote_median_ms": round(median_ms, 4),
            "promote_mean_ms": round(mean_ms, 4),
            "peak_vram_mb": round(get_peak_vram_mb(), 2),
        }
        del mgr, w0, cw, pw
        clear_cuda_memory()
        append_jsonl(out_dir / "e3_records.jsonl", rec)
        records.append(rec)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate E3: Phase-Skew, Fork/Rollback & Promotion")
    parser.add_argument("--out-dir", type=str, default="results/e3_skew_rollback")
    parser.add_argument(
        "--preset",
        type=str,
        default="cpu_smoke" if not torch.cuda.is_available() else "l4_gate",
        choices=("cpu_smoke", "l4_gate", "big_gpu"),
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    device = torch.device(args.device)

    r1 = run_e3_1_phase_skew(device, out_dir, preset=args.preset)
    r2 = run_e3_2_fork_and_rollback(device, out_dir, preset=args.preset)
    r3 = run_e3_3_promotion_latency(device, out_dir, preset=args.preset)

    write_json(
        out_dir / f"e3_meta_{args.preset}.json",
        {
            "meta": collect_run_metadata({"args": vars(args)}),
            "kernel_telemetry": get_kernel_telemetry(),
            "counts": {"phase_skew": len(r1), "fork_rollback": len(r2), "promotion": len(r3)},
        },
    )
    print(f"[E3:{args.preset}] Completed {len(r1) + len(r2) + len(r3)} records")


if __name__ == "__main__":
    main()
