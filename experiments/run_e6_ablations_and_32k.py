"""Gate E6: Deep Ablations (Split-T Occupancy, input_embed vs hidden_states T*, Adaptive Controller)
+ Real Qwen3-4B-64K 32K RULER NIAH & High-Concurrency Full-36L E2E Serving (B up to 64 on A100-40GB).

Parts (`--part`):
- `e6_ablations`:
  * E6.1: FlashDualTTT Split-T occupancy & L2-pinning ablation (split_t in {1..64} x B in {8..64} x Tr in {256, 1024})
  * E6.2: input_embed (1-bank shared Y_pages) vs hidden_states empirical T* crossover & VRAM sweep
  * E6.3: Adaptive Dual<->Primal controller trajectory (Tr = 0 -> 5120) with promotion latency & numerical continuity
- `e6_32k_and_highb`:
  * E6.4a: Real Qwen3-4B-64K-TTT 32K long-context RULER NIAH (prompt_len=32768, 4 needle depths, C=1024, full L1-L4 logs)
  * E6.4b: Real full-36-layer Qwen3-4B high-concurrency E2E serving (L=1024, C=128, Tr=256, B in {1,4,8,16,32,48,64})
- `all`: runs both parts sequentially.

Features incremental flush+fsync JSONL checkpointing with automatic resume, strict VRAM hygiene,
and `--synthetic` mode for fast CPU verification.
"""

from __future__ import annotations

import argparse
import sys
import time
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
    load_completed_keys,
    measure_latency_ms,
    write_json,
)
from run_e5_e2e_serving import (  # noqa: E402
    _load_shared_model,
    run_e5_1_ruler,
    run_e5_2_e2e_serving,
)

from dualpage import (  # noqa: E402
    DualPageConfig,
    DualPageStateManager,
    PLLMFP32Baseline,
    RWTTTBaseline,
    flash_dual_ttt,
    get_kernel_telemetry,
    recommended_split_t,
    reset_kernel_telemetry,
)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def run_e6_1_split_t_ablation(
    device: torch.device,
    out_dir: Path,
    *,
    synthetic: bool,
    warmup: int,
    iters: int,
) -> List[Dict[str, Any]]:
    """E6.1: FlashDualTTT Split-T occupancy & L2-pinning scaling law on A100/GPU."""
    records_path = out_dir / "e6_1_split_t_ablation.jsonl"
    completed = load_completed_keys(records_path, ("batch_size", "private_tokens", "split_t"))
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    peak_bw_gbs = get_gpu_peak_bw_gbs(gpu_name) if device.type == "cuda" else None
    dtype = torch.bfloat16

    if synthetic:
        d_model, d_ff, n_layers, chunk_size = 128, 256, 2, 16
        b_list = (4,)
        tr_list = (32,)
        split_list = (1, 4, 16)
    else:
        d_model, d_ff, n_layers, chunk_size = 2560, 9728, 6, 128
        b_list = (8, 16, 32, 64)
        tr_list = (256, 1024)
        split_list = (1, 2, 4, 8, 16, 32, 64)

    new_records: List[Dict[str, Any]] = []
    for B in b_list:
        for tr in tr_list:
            n_pages = tr // chunk_size
            for split_t in split_list:
                if (B, tr, split_t) in completed:
                    continue

                clear_cuda_memory()
                reset_kernel_telemetry()
                z = z_pages = y_pages = eta_pages = page_table = num_committed = slot_ids = None
                partial_buf = out_buf = None
                try:
                    pool_pages = max(1, B * n_pages)
                    z = torch.randn((B, d_ff), device=device, dtype=dtype) * 0.2
                    z_pages = torch.randn((pool_pages, chunk_size, d_ff), device=device, dtype=dtype) * 0.05
                    y_pages = torch.randn((pool_pages, chunk_size, d_model), device=device, dtype=dtype) * 0.05
                    eta_pages = torch.full((pool_pages,), 3.0, device=device, dtype=torch.float32)
                    page_table = torch.arange(pool_pages, device=device, dtype=torch.int32).view(B, n_pages)
                    num_committed = torch.full((B,), n_pages, device=device, dtype=torch.int32)
                    slot_ids = torch.arange(B, device=device, dtype=torch.int32)
                    partial_buf = torch.empty((B, split_t, d_model), device=device, dtype=torch.float32)
                    out_buf = torch.empty((B, d_model), device=device, dtype=torch.float32)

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
                            block_t=8,
                            block_k=512,
                            block_v=256,
                            partial_buf=partial_buf,
                            out_buf=out_buf,
                            out_dtype=torch.float32,
                        ),
                        warmup=warmup,
                        iters=iters,
                    )
                    ms = lat["median_ms"]
                    bytes_1l = B * tr * 2 * (d_ff + d_model) + B * d_ff * 2 + B * d_model * 4
                    bw_gbps = (bytes_1l / 1e9) / (ms / 1000.0) if ms > 0 else 0.0
                    pct_peak = (bw_gbps / peak_bw_gbs * 100.0) if (peak_bw_gbs and peak_bw_gbs > 0) else None
                    ktel = get_kernel_telemetry()["kernels"].get("flash_dual_ttt_split", {})

                    rec = {
                        "experiment": "E6.1_split_t_ablation",
                        "batch_size": B,
                        "private_tokens": tr,
                        "chunk_size": chunk_size,
                        "split_t": split_t,
                        "recommended_split_t": recommended_split_t(B),
                        "total_ctas": B * split_t,
                        "status": "ok",
                        "ms_per_layer": round(ms, 5),
                        "projected_all_layers_ms": round(ms * n_layers, 4),
                        "effective_bw_gbps": round(bw_gbps, 2),
                        "pct_peak_bw": round(pct_peak, 2) if pct_peak is not None else None,
                        "n_regs": ktel.get("n_regs"),
                        "n_spills": ktel.get("n_spills"),
                        "shared_bytes": ktel.get("shared_bytes"),
                        "peak_vram_mb": round(get_peak_vram_mb(), 2),
                    }
                except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                    rec = {
                        "experiment": "E6.1_split_t_ablation",
                        "batch_size": B,
                        "private_tokens": tr,
                        "split_t": split_t,
                        "total_ctas": B * split_t,
                        "status": "oom" if "memory" in str(exc).lower() else "error",
                        "error": str(exc)[:300],
                        "peak_vram_mb": round(get_peak_vram_mb(), 2),
                    }
                finally:
                    del z, z_pages, y_pages, eta_pages, page_table, num_committed, slot_ids, partial_buf, out_buf
                    clear_cuda_memory()

                append_jsonl(records_path, rec)
                new_records.append(rec)
                print(
                    f"[E6.1] B={B:2d} Tr={tr:4d} S={split_t:2d} CTAs={B*split_t:4d} | "
                    f"ms={rec.get('ms_per_layer')} bw={rec.get('effective_bw_gbps')}GB/s "
                    f"({rec.get('pct_peak_bw')}%) regs={rec.get('n_regs')} spills={rec.get('n_spills')}",
                    flush=True,
                )
    return new_records


def run_e6_2_target_crossover(
    device: torch.device,
    out_dir: Path,
    *,
    synthetic: bool,
    warmup: int,
    iters: int,
) -> List[Dict[str, Any]]:
    """E6.2: input_embed (shared 1-bank Y_pages) vs hidden_states empirical T* crossover & VRAM."""
    records_path = out_dir / "e6_2_target_crossover.jsonl"
    completed = load_completed_keys(records_path, ("method", "private_tokens"))
    dtype = torch.bfloat16

    if synthetic:
        B, chunk_size = 4, 16
        tr_list = (16, 32, 64)
    else:
        B, chunk_size = 32, 128
        tr_list = (128, 256, 512, 1024, 2048, 3072, 4096, 5120)

    methods = ("dualpage_hidden_states", "dualpage_input_embed", "rw_ttt_bf16", "pllm_fp32")
    new_records: List[Dict[str, Any]] = []

    for tr in tr_list:
        n_pages = tr // chunk_size
        for method in methods:
            if (method, tr) in completed:
                continue

            clear_cuda_memory()
            ttt_target = "input_embed" if method == "dualpage_input_embed" else "hidden_states"
            pool_pages = max(16, B * (n_pages + 2) + 4)
            common_kw = dict(
                chunk_size=chunk_size,
                ttt_target=ttt_target,
                max_batch_size=B,
                page_pool_size=pool_pages,
                max_pages_per_request=max(16, n_pages + 4),
                anchor_pool_size=4,
                promotion_policy="always_dual",
                split_t=recommended_split_t(B),
            )
            cfg = (
                DualPageConfig.tiny_test(d_model=128, d_ff=256, num_hidden_layers=4, ttt_layers=(0, 2), **common_kw)
                if synthetic
                else DualPageConfig.qwen3_4b_6layer(**common_kw)
            )

            mgr: Any = None
            w0 = cw = pw = z_batch = t_batch = None
            try:
                w0 = [torch.randn((cfg.d_model, cfg.d_ff), device=device, dtype=dtype) * 0.02 for _ in range(cfg.num_ttt_layers)]
                if method == "dualpage_input_embed":
                    # Shared conv_w across layers triggers exact 1-bank Y_pages sharing in DualPagePool!
                    shared_cw = torch.randn((cfg.d_model, 1, 5), device=device, dtype=dtype) * 0.2
                    cw = [shared_cw for _ in range(cfg.num_ttt_layers)]
                else:
                    cw = [torch.randn((cfg.d_model, 1, 5), device=device, dtype=dtype) * 0.2 for _ in range(cfg.num_ttt_layers)]
                pw = [torch.randn((cfg.d_model, cfg.d_model), device=device, dtype=dtype) * (1.0 / cfg.d_model ** 0.5) for _ in range(cfg.num_ttt_layers)]

                is_dp = method.startswith("dualpage_")
                if is_dp:
                    mgr = DualPageStateManager(cfg, w0, cw, pw, device=device, dtype=dtype)
                    mgr.page_pool.z_pages.normal_(0.0, 0.05)
                    mgr.page_pool.y_pages.normal_(0.0, 0.05)
                    mgr.page_pool.t_hist.normal_(0.0, 0.05)
                    for r in range(B):
                        mgr.register_request(r, reserve_pages=n_pages + 2)
                        slot = mgr.get_slot_id(r)
                        mgr.page_pool.num_committed_pages[slot] = n_pages
                        mgr._requests[r].last_known_committed = n_pages
                    num_y_banks = mgr.page_pool.num_y_banks
                elif method == "rw_ttt_bf16":
                    mgr = RWTTTBaseline(cfg, w0, cw, pw, device=device, dtype=dtype)
                    for r in range(B):
                        mgr.register_request(r)
                    mgr.w_pool.normal_(0.0, 0.02)
                    mgr.z_tail.normal_(0.0, 0.05)
                    mgr.t_tail.normal_(0.0, 0.05)
                    num_y_banks = mgr.num_y_banks
                else:
                    mgr = PLLMFP32Baseline(cfg, w0, cw, pw, device=device, dtype=dtype)
                    for r in range(B):
                        mgr.register_request(r)
                    mgr.delta_pool.normal_(0.0, 0.02)
                    mgr.z_tail.normal_(0.0, 0.05)
                    mgr.t_tail.normal_(0.0, 0.05)
                    num_y_banks = mgr.num_y_banks

                slots = torch.arange(B, device=device, dtype=torch.int32)
                z_batch = [torch.randn((B, cfg.d_ff), device=device, dtype=dtype) * 0.2 for _ in range(cfg.num_ttt_layers)]
                t_shared = torch.randn((B, cfg.d_model), device=device, dtype=dtype) * 0.2
                t_batch = [
                    t_shared if ttt_target == "input_embed" else torch.randn((B, cfg.d_model), device=device, dtype=dtype) * 0.2
                    for _ in range(cfg.num_ttt_layers)
                ]
                steady_pos = min(2, max(0, chunk_size - 2))
                if is_dp:
                    mgr.page_pool.chunk_pos.fill_(steady_pos)
                else:
                    mgr.chunk_pos.fill_(steady_pos)

                def _step() -> None:
                    for l in range(cfg.num_ttt_layers):
                        if is_dp:
                            mgr.decode_layer_step(l, z_batch[l], t_batch[l], slots, single_anchor_id=0)
                        elif method == "rw_ttt_bf16":
                            mgr.decode_layer_step(l, z_batch[l], t_batch[l], slots, contiguous_slots=True)
                        else:
                            mgr.decode_layer_step(l, z_batch[l], t_batch[l], slots)
                    if is_dp:
                        mgr.page_pool.chunk_pos.fill_(steady_pos)
                    else:
                        mgr.chunk_pos.fill_(steady_pos)

                lat = measure_latency_ms(_step, warmup=warmup, iters=iters)
                tpot_ms = lat["median_ms"]
                tok_s = (float(B) / (tpot_ms / 1000.0)) if tpot_ms > 0 else 0.0
                tel = mgr.get_telemetry()
                state_bytes = (
                    tel["page_pool"]["pool_bytes"] + tel["anchor_pool"]["non_base_bytes"]
                    if is_dp
                    else tel.get("state_bytes", 0)
                )
                rec = {
                    "experiment": "E6.2_target_crossover",
                    "method": method,
                    "ttt_target": ttt_target,
                    "batch_size": B,
                    "chunk_size": chunk_size,
                    "private_tokens": tr,
                    "num_y_banks": num_y_banks,
                    "t_star_bw_read_fp32": round(cfg.t_star_bw(4, for_memory=False), 1),
                    "t_star_bw_mem_fp32": round(cfg.t_star_bw(4, for_memory=True), 1),
                    "status": "ok",
                    "tpot_median_ms": round(tpot_ms, 4),
                    "throughput_tok_s": round(tok_s, 2),
                    "ttt_state_mb": round(state_bytes / (1024.0 ** 2), 2),
                    "peak_vram_mb": round(get_peak_vram_mb(), 2),
                    "actual_path": tel.get("actual_execution_path", method),
                }
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                rec = {
                    "experiment": "E6.2_target_crossover",
                    "method": method,
                    "ttt_target": ttt_target,
                    "batch_size": B,
                    "chunk_size": chunk_size,
                    "private_tokens": tr,
                    "status": "oom" if "memory" in str(exc).lower() else "error",
                    "error": str(exc)[:300],
                    "peak_vram_mb": round(get_peak_vram_mb(), 2),
                }
            finally:
                del mgr, w0, cw, pw, z_batch, t_batch
                clear_cuda_memory()

            append_jsonl(records_path, rec)
            new_records.append(rec)
            print(
                f"[E6.2] {method:22s} Tr={tr:4d} | status={rec['status']} "
                f"tpot={rec.get('tpot_median_ms')}ms state={rec.get('ttt_state_mb')}MB "
                f"y_banks={rec.get('num_y_banks')}",
                flush=True,
            )
    return new_records


def run_e6_3_adaptive_trajectory(
    device: torch.device,
    out_dir: Path,
    *,
    synthetic: bool,
    warmup: int,
    iters: int,
) -> List[Dict[str, Any]]:
    """E6.3: Adaptive Dual<->Primal controller trajectory (Tr = 0 -> 5120) proving Pareto envelope.

    Evaluates a B-way shared-branch trajectory (e.g. Best-of-32 tree / multi-turn shared session)
    growing from Tr=0 -> 5120:
    - `dualpage_adaptive`: uses Dual pages below T*_eff(B) and automatically promotes to a shared
      read-only Primal Radix Anchor once Tr crosses T*_eff(B), releasing all Dual pages!
    - `dualpage_always_dual`: keeps Dual pages across all Tr (linear growth past T*).
    - `rw_ttt_bf16` & `pllm_fp32`: flat Primal baseline envelopes.
    Also verifies exact numerical continuity right across the promotion boundary!
    """
    records_path = out_dir / "e6_3_adaptive_trajectory.jsonl"
    completed = load_completed_keys(records_path, ("controller", "tr"))
    dtype = torch.bfloat16

    if synthetic:
        B, chunk_size = 4, 16
        milestones = (0, 16, 32, 64, 96)
        promo_threshold_tokens = 48  # synthetic threshold between 32 and 64
    else:
        B, chunk_size = 32, 128
        milestones = (0, 128, 256, 512, 1024, 1536, 2048, 2560, 3072, 3584, 4096, 4608, 5120)
        # Closed-form Theorem 1 T*_eff(B=32, BF16) = 1947 tok -> promotes cleanly at Tr=2048!
        promo_threshold_tokens = None

    max_pages_total = max(milestones) // chunk_size
    new_records: List[Dict[str, Any]] = []

    for controller in ("dualpage_adaptive", "dualpage_always_dual", "rw_ttt_bf16", "pllm_fp32"):
        if all((controller, tr) in completed for tr in milestones):
            continue

        clear_cuda_memory()
        pool_pages = max(16, max_pages_total + B * 2 + 8)
        common_kw = dict(
            chunk_size=chunk_size,
            max_batch_size=B,
            page_pool_size=pool_pages,
            max_pages_per_request=max(16, max_pages_total + 4),
            anchor_pool_size=8,
            promotion_policy="auto" if controller == "dualpage_adaptive" else "always_dual",
            primal_bytes_per_elem=2,
            split_t=recommended_split_t(B),
        )
        cfg = (
            DualPageConfig.tiny_test(d_model=128, d_ff=256, num_hidden_layers=4, ttt_layers=(0, 2), **common_kw)
            if synthetic
            else DualPageConfig.qwen3_4b_6layer(**common_kw)
        )
        t_star_eff = (
            float(promo_threshold_tokens)
            if promo_threshold_tokens is not None
            else cfg.t_star_eff(B, bytes_per_elem=2)
        )

        mgr: Any = None
        w0 = cw = pw = z_batch = t_batch = None
        try:
            torch.manual_seed(603)
            w0 = [torch.randn((cfg.d_model, cfg.d_ff), device=device, dtype=dtype) * 0.02 for _ in range(cfg.num_ttt_layers)]
            cw = [torch.randn((cfg.d_model, 1, 5), device=device, dtype=dtype) * 0.2 for _ in range(cfg.num_ttt_layers)]
            pw = [torch.randn((cfg.d_model, cfg.d_model), device=device, dtype=dtype) * (1.0 / cfg.d_model ** 0.5) for _ in range(cfg.num_ttt_layers)]

            is_dp = controller.startswith("dualpage_")
            if is_dp:
                mgr = DualPageStateManager(cfg, w0, cw, pw, device=device, dtype=dtype)
                mgr.page_pool.z_pages.normal_(0.0, 0.05)
                mgr.page_pool.y_pages.normal_(0.0, 0.05)
                mgr.page_pool.t_hist.normal_(0.0, 0.05)
                # Register shared root request 0 and O(1)-fork B-1 branches sharing committed pages
                mgr.register_request(0, reserve_pages=max_pages_total + 2)
                for r in range(1, B):
                    mgr.fork_request(0, r, reserve_pages=2)
            elif controller == "rw_ttt_bf16":
                mgr = RWTTTBaseline(cfg, w0, cw, pw, device=device, dtype=dtype)
                for r in range(B):
                    mgr.register_request(r)
                mgr.w_pool.normal_(0.0, 0.02)
            else:
                mgr = PLLMFP32Baseline(cfg, w0, cw, pw, device=device, dtype=dtype)
                for r in range(B):
                    mgr.register_request(r)
                mgr.delta_pool.normal_(0.0, 0.02)

            slots = torch.tensor([mgr.get_slot_id(r) for r in range(B)], device=device, dtype=torch.int32)
            z_batch = [torch.randn((B, cfg.d_ff), device=device, dtype=dtype) * 0.2 for _ in range(cfg.num_ttt_layers)]
            t_batch = [torch.randn((B, cfg.d_model), device=device, dtype=dtype) * 0.2 for _ in range(cfg.num_ttt_layers)]
            steady_pos = min(2, max(0, chunk_size - 2))

            promoted_anchor_id: Optional[int] = None
            promoted_at_tr: Optional[int] = None

            for tr in milestones:
                n_pages_total = tr // chunk_size
                one_time_promo_ms = 0.0
                promo_max_rel_err: Optional[float] = None
                promo_cos: Optional[float] = None

                if is_dp:
                    # Determine how many Dual pages sit on top of current anchor
                    base_pages = 0 if promoted_at_tr is None else (promoted_at_tr // chunk_size)
                    dual_pages_cur = n_pages_total - base_pages
                    cur_anchor = 0 if promoted_anchor_id is None else promoted_anchor_id

                    # Assign the shared pages to all B branches (O(1) shared page-table pointers)
                    root_meta = mgr._requests[0]
                    shared_pids = root_meta.assigned_pages[:dual_pages_cur]
                    for r in range(B):
                        slot = mgr.get_slot_id(r)
                        if dual_pages_cur > 0:
                            mgr.page_pool.page_table[slot, :dual_pages_cur] = torch.tensor(
                                shared_pids, device=device, dtype=torch.int32
                            )
                        mgr.page_pool.num_committed_pages[slot] = dual_pages_cur
                        mgr.page_pool.chunk_pos[slot] = steady_pos

                    # Adaptive controller trigger: when Tr >= T*_eff(B) and not yet promoted
                    if (
                        controller == "dualpage_adaptive"
                        and promoted_anchor_id is None
                        and dual_pages_cur > 0
                        and float(tr) >= t_star_eff
                    ):
                        # Capture exact output BEFORE promotion for continuity verification
                        out_before = mgr.decode_layer_step(
                            0, z_batch[0], t_batch[0], slots, single_anchor_id=cur_anchor
                        ).clone()
                        mgr.page_pool.chunk_pos.fill_(steady_pos)

                        # Time pure BF16 Tensor-Core promotion of root -> shared Radix Anchor
                        _sync(device)
                        if device.type == "cuda":
                            ev0 = torch.cuda.Event(enable_timing=True)
                            ev1 = torch.cuda.Event(enable_timing=True)
                            ev0.record()
                            new_aid = mgr.promote_to_primal(0, register_prefix_key=(f"branch_{tr}",))
                            ev1.record()
                            torch.cuda.synchronize(device)
                            one_time_promo_ms = float(ev0.elapsed_time(ev1))
                        else:
                            t0 = time.perf_counter()
                            new_aid = mgr.promote_to_primal(0, register_prefix_key=(f"branch_{tr}",))
                            one_time_promo_ms = (time.perf_counter() - t0) * 1000.0

                        # Re-bind all B-1 sibling branches to the newly promoted shared Radix Anchor O(1)!
                        for r in range(1, B):
                            rmeta = mgr._requests[r]
                            mgr.anchor_pool.release(rmeta.anchor_id)
                            mgr.anchor_pool.acquire(new_aid)
                            rmeta.anchor_id = new_aid
                            rmeta.mode = "primal"
                            sl = rmeta.slot_id
                            mgr.page_pool.anchor_ids[sl] = new_aid
                            mgr.page_pool.num_committed_pages[sl] = 0
                            mgr.page_pool.chunk_pos[sl] = steady_pos

                        promoted_anchor_id = new_aid
                        promoted_at_tr = tr
                        cur_anchor = new_aid
                        dual_pages_cur = 0
                        mgr.page_pool.chunk_pos.fill_(steady_pos)

                        # Verify numerical continuity right AFTER promotion
                        out_after = mgr.decode_layer_step(
                            0, z_batch[0], t_batch[0], slots, single_anchor_id=cur_anchor
                        ).clone()
                        mgr.page_pool.chunk_pos.fill_(steady_pos)
                        diff = (out_after.float() - out_before.float()).abs().max()
                        denom = torch.clamp(out_before.float().abs().max(), min=1e-6)
                        promo_max_rel_err = float((diff / denom).item())
                        promo_cos = float(
                            torch.nn.functional.cosine_similarity(
                                out_after.float().flatten(), out_before.float().flatten(), dim=0
                            ).item()
                        )

                    mode_active = (
                        "promoted_primal_anchor"
                        if (promoted_anchor_id is not None and dual_pages_cur == 0)
                        else ("primal_anchor_plus_dual" if promoted_anchor_id is not None else "dual")
                    )

                    def _step_dp() -> None:
                        for l in range(cfg.num_ttt_layers):
                            mgr.decode_layer_step(l, z_batch[l], t_batch[l], slots, single_anchor_id=cur_anchor)
                        mgr.page_pool.chunk_pos.fill_(steady_pos)

                    lat = measure_latency_ms(_step_dp, warmup=warmup, iters=iters)
                else:
                    mgr.chunk_pos.fill_(steady_pos)
                    mode_active = "primal_dense"

                    def _step_base() -> None:
                        for l in range(cfg.num_ttt_layers):
                            if controller == "rw_ttt_bf16":
                                mgr.decode_layer_step(l, z_batch[l], t_batch[l], slots, contiguous_slots=True)
                            else:
                                mgr.decode_layer_step(l, z_batch[l], t_batch[l], slots)
                        mgr.chunk_pos.fill_(steady_pos)

                    lat = measure_latency_ms(_step_base, warmup=warmup, iters=iters)

                if (controller, tr) in completed:
                    continue

                tpot_ms = lat["median_ms"]
                tok_s = (float(B) / (tpot_ms / 1000.0)) if tpot_ms > 0 else 0.0
                tel = mgr.get_telemetry()
                state_bytes = (
                    tel["page_pool"]["pool_bytes"] + tel["anchor_pool"]["non_base_bytes"]
                    if is_dp
                    else tel.get("state_bytes", 0)
                )
                rec = {
                    "experiment": "E6.3_adaptive_trajectory",
                    "controller": controller,
                    "tr": tr,
                    "batch_size": B,
                    "chunk_size": chunk_size,
                    "t_star_eff_bf16": round(t_star_eff, 1),
                    "mode_active": mode_active,
                    "dual_pages_active": int(mgr.page_pool.num_committed_pages[0].item()) if is_dp else 0,
                    "tpot_median_ms": round(tpot_ms, 4),
                    "throughput_tok_s": round(tok_s, 2),
                    "one_time_promotion_ms": round(one_time_promo_ms, 4),
                    "promotion_continuity_max_rel_err": round(promo_max_rel_err, 6) if promo_max_rel_err is not None else None,
                    "promotion_continuity_cos": round(promo_cos, 6) if promo_cos is not None else None,
                    "ttt_state_mb": round(state_bytes / (1024.0 ** 2), 2),
                    "peak_vram_mb": round(get_peak_vram_mb(), 2),
                    "status": "ok",
                }
                append_jsonl(records_path, rec)
                new_records.append(rec)
                print(
                    f"[E6.3] {controller:20s} Tr={tr:4d} mode={mode_active:22s} | "
                    f"tpot={rec['tpot_median_ms']}ms promo={rec['one_time_promotion_ms']}ms "
                    f"cont_err={rec['promotion_continuity_max_rel_err']}",
                    flush=True,
                )
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            rec = {
                "experiment": "E6.3_adaptive_trajectory",
                "controller": controller,
                "tr": -1,
                "status": "oom" if "memory" in str(exc).lower() else "error",
                "error": str(exc)[:300],
                "peak_vram_mb": round(get_peak_vram_mb(), 2),
            }
            append_jsonl(records_path, rec)
            new_records.append(rec)
        finally:
            del mgr, w0, cw, pw, z_batch, t_batch
            clear_cuda_memory()
    return new_records


def run_e6_4_32k_and_highb(
    model_name: str,
    device: torch.device,
    out_dir: Path,
    *,
    synthetic: bool,
    warmup: int,
    iters: int,
) -> Dict[str, Any]:
    """E6.4a (32K RULER NIAH) + E6.4b (L=1024 High-Concurrency Real 36L E2E Serving B up to 64)."""
    dtype = torch.bfloat16
    model, base_cfg, conv_w, proj_w, tokenizer = _load_shared_model(
        model_name, device=device, dtype=dtype, synthetic=synthetic
    )

    # E6.4a: 32K Long-Context RULER NIAH (4 depths, C=1024)
    ruler_dir = out_dir / "e6_4a_ruler_32k"
    ruler_recs = run_e5_1_ruler(
        model,
        base_cfg,
        conv_w,
        proj_w,
        tokenizer,
        lengths=[128] if synthetic else [32768],
        chunk_sizes=[16] if synthetic else [1024],
        depths=[0.25, 0.75] if synthetic else [0.15, 0.40, 0.65, 0.85],
        gen_tokens=8 if synthetic else 32,
        device=device,
        dtype=dtype,
        out_dir=ruler_dir,
        synthetic=synthetic,
    )

    # E6.4b: L=1024 High-Concurrency Real 36L E2E Serving (B up to 64 on A100-40GB!)
    e2e_dir = out_dir / "e6_4b_e2e_highb"
    e2e_recs = run_e5_2_e2e_serving(
        model,
        base_cfg,
        conv_w,
        proj_w,
        batches=[1, 4] if synthetic else [1, 4, 8, 16, 32, 48, 64],
        chunk_sizes=[16] if synthetic else [128],
        shared_prefix_len=32 if synthetic else 1024,
        decode_headroom=32 if synthetic else 256,
        device=device,
        dtype=dtype,
        out_dir=e2e_dir,
        warmup=1 if synthetic else warmup,
        iters=3 if synthetic else iters,
    )

    del model, conv_w, proj_w
    clear_cuda_memory()
    return {
        "e6_4a_ruler_32k_new": len(ruler_recs),
        "e6_4b_e2e_highb_new": len(e2e_recs),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Gate E6: Deep Ablations + 32K RULER NIAH + High-B Real 36L E2E Serving"
    )
    parser.add_argument(
        "--part",
        type=str,
        default="all",
        choices=("e6_ablations", "e6_32k_and_highb", "all"),
    )
    parser.add_argument("--model", type=str, default="zhongweixie/inplace-ttt-qwen3-4b-64k-ttt")
    parser.add_argument("--out-dir", type=str, default="results/e6_ablations_and_32k")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--synthetic", action="store_true", help="Fast CPU smoke test mode")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    device = torch.device(args.device)
    w = 1 if args.synthetic else args.warmup
    it = 3 if args.synthetic else args.iters

    summary: Dict[str, Any] = {
        "meta": collect_run_metadata({"args": vars(args)}),
    }

    if args.part in ("e6_ablations", "all"):
        r1 = run_e6_1_split_t_ablation(device, out_dir, synthetic=args.synthetic, warmup=w, iters=it)
        r2 = run_e6_2_target_crossover(device, out_dir, synthetic=args.synthetic, warmup=w, iters=it)
        r3 = run_e6_3_adaptive_trajectory(device, out_dir, synthetic=args.synthetic, warmup=w, iters=it)
        summary["e6_1_new"] = len(r1)
        summary["e6_2_new"] = len(r2)
        summary["e6_3_new"] = len(r3)

    if args.part in ("e6_32k_and_highb", "all"):
        r4 = run_e6_4_32k_and_highb(
            args.model,
            device,
            out_dir,
            synthetic=args.synthetic,
            warmup=3 if not args.synthetic else 1,
            iters=15 if not args.synthetic else 3,
        )
        summary.update(r4)

    summary["kernel_telemetry"] = get_kernel_telemetry()
    write_json(out_dir / f"e6_meta_{args.part}.json", summary)
    print(f"[E6:{args.part}] Completed cleanly -> {out_dir}")


if __name__ == "__main__":
    main()
