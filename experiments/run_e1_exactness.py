"""Gate E1: Numerical Exactness, 1e-5 Anti-Swamping Probe, Promotion/Fork/Rollback Continuity,
and Real/Synthetic Qwen3-4B Logit & RULER Needle-in-a-Haystack Verification.

Collects full L1-L4 assets:
- L1: `e1_records.jsonl` (per-probe/per-task metrics, flush+fsync)
- L2: `e1_generations.jsonl.gz` (full decoded outputs & token IDs for 0-CU re-judging)
- L3: `e1_step_traces.jsonl.gz` (per-step top-1 token IDs & max logit deltas)
- L4: `e1_meta.json` (git commit, hardware, versions, args)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    append_jsonl,
    append_jsonl_gz,
    clear_cuda_memory,
    collect_run_metadata,
    detect_degeneration,
    get_peak_vram_mb,
    write_json,
)

from dualpage import (  # noqa: E402
    DualPageConfig,
    DualPageStateManager,
    OfficialSequentialTTTReference,
    PLLMFP32Baseline,
    Qwen3DualPageEngine,
    flash_dual_ttt,
    get_kernel_telemetry,
    paged_primal_fp32_readout,
)


def _rel_err(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-6) -> Dict[str, float]:
    af = a.float()
    bf = b.float()
    diff = (af - bf).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    denom = torch.clamp(bf.abs().max(), min=eps)
    max_rel = float((diff.max() / denom).item())
    cos = float(torch.nn.functional.cosine_similarity(af.flatten(), bf.flatten(), dim=0).item())
    return {
        "max_abs_err": max_abs,
        "mean_abs_err": mean_abs,
        "max_rel_err": max_rel,
        "cosine_sim": cos,
    }


def run_e1_1_equivalence(device: torch.device, out_dir: Path) -> List[Dict[str, Any]]:
    """E1.1: Multi-chunk prefill + cross-boundary decode equivalence across targets & tracks."""
    records: List[Dict[str, Any]] = []
    torch.manual_seed(101)
    dtype = torch.bfloat16

    for ttt_target in ("hidden_states", "input_embed"):
        for track in ("T1", "T2"):
            clear_cuda_memory()
            cfg = DualPageConfig.tiny_test(
                d_model=128,
                d_ff=256,
                num_hidden_layers=4,
                ttt_layers=(0, 2),
                chunk_size=16,
                ttt_target=ttt_target,
                track=track,
                clip_norm=1e-5,
                promotion_policy="always_dual",
            )
            w0 = [torch.randn(cfg.d_model, cfg.d_ff, device=device, dtype=dtype) * 0.02 for _ in range(cfg.num_ttt_layers)]
            cw = [torch.randn(cfg.d_model, 1, 5, device=device, dtype=dtype) * 0.2 for _ in range(cfg.num_ttt_layers)]
            pw = [torch.randn(cfg.d_model, cfg.d_model, device=device, dtype=dtype) * (1.0 / cfg.d_model ** 0.5) for _ in range(cfg.num_ttt_layers)]

            refs_fp32 = [
                OfficialSequentialTTTReference(w0[l], cw[l], pw[l], cfg, mode="fp32_oracle")
                for l in range(cfg.num_ttt_layers)
            ]
            refs_bf16 = [
                OfficialSequentialTTTReference(w0[l], cw[l], pw[l], cfg, mode="bf16_official")
                for l in range(cfg.num_ttt_layers)
            ]
            dp = DualPageStateManager(cfg, w0, cw, pw, device=device, dtype=dtype)
            pllm = PLLMFP32Baseline(cfg, w0, cw, pw, device=device, dtype=dtype)

            dp.register_request(0)
            pllm.register_request(0)

            s_prefill = 2 * cfg.chunk_size + 5  # 2 full chunks + 5 tail tokens
            s_decode = 2 * cfg.chunk_size + 7  # crosses 2 more chunk boundaries!

            z_pre = [torch.randn(s_prefill, cfg.d_ff, device=device, dtype=dtype) * 0.3 for _ in range(cfg.num_ttt_layers)]
            t_shared_pre = torch.randn(s_prefill, cfg.d_model, device=device, dtype=dtype) * 0.3
            t_pre = [
                t_shared_pre if ttt_target == "input_embed" else torch.randn(s_prefill, cfg.d_model, device=device, dtype=dtype) * 0.3
                for _ in range(cfg.num_ttt_layers)
            ]

            ref_pre_outs = [refs_fp32[l].forward_sequence(z_pre[l], t_pre[l], req_id=0) for l in range(cfg.num_ttt_layers)]
            _ = [refs_bf16[l].forward_sequence(z_pre[l], t_pre[l], req_id=0) for l in range(cfg.num_ttt_layers)]
            dp_pre_outs = dp.prefill_chunks(0, z_pre, t_pre)
            pllm_pre_outs = pllm.prefill_chunks(0, z_pre, t_pre)

            dp_dec_outs = [[] for _ in range(cfg.num_ttt_layers)]
            ref_dec_outs = [[] for _ in range(cfg.num_ttt_layers)]
            pllm_dec_outs = [[] for _ in range(cfg.num_ttt_layers)]
            bf16_dec_outs = [[] for _ in range(cfg.num_ttt_layers)]

            for _step in range(s_decode):
                z_step = [torch.randn(1, cfg.d_ff, device=device, dtype=dtype) * 0.3 for _ in range(cfg.num_ttt_layers)]
                t_shared_step = torch.randn(1, cfg.d_model, device=device, dtype=dtype) * 0.3
                t_step = [
                    t_shared_step if ttt_target == "input_embed" else torch.randn(1, cfg.d_model, device=device, dtype=dtype) * 0.3
                    for _ in range(cfg.num_ttt_layers)
                ]
                dp_o = dp.decode_step([0], z_step, t_step)
                pllm_o = pllm.decode_step([0], z_step, t_step)
                for l in range(cfg.num_ttt_layers):
                    dp_dec_outs[l].append(dp_o[l])
                    pllm_dec_outs[l].append(pllm_o[l])
                    ref_dec_outs[l].append(refs_fp32[l].decode_step(z_step[l], t_step[l], req_id=0))
                    bf16_dec_outs[l].append(refs_bf16[l].decode_step(z_step[l], t_step[l], req_id=0))

            dp_all = torch.cat([torch.cat([dp_pre_outs[l], torch.cat(dp_dec_outs[l], dim=0)], dim=0) for l in range(cfg.num_ttt_layers)], dim=0)
            ref_all = torch.cat([torch.cat([ref_pre_outs[l], torch.cat(ref_dec_outs[l], dim=0)], dim=0) for l in range(cfg.num_ttt_layers)], dim=0)
            pllm_all = torch.cat([torch.cat([pllm_pre_outs[l], torch.cat(pllm_dec_outs[l], dim=0)], dim=0) for l in range(cfg.num_ttt_layers)], dim=0)

            err_dp_vs_oracle = _rel_err(dp_all, ref_all)
            err_dp_vs_pllm = _rel_err(dp_all, pllm_all)
            tel = dp.get_telemetry()
            rec = {
                "experiment": "E1.1_equivalence",
                "ttt_target": ttt_target,
                "track": track,
                "s_prefill": s_prefill,
                "s_decode": s_decode,
                "dp_vs_oracle": err_dp_vs_oracle,
                "dp_vs_pllm": err_dp_vs_pllm,
                "actual_path": tel["actual_execution_path"],
                "zero_flop_commits": tel["round1plus"]["zero_flop_commits"],
                "peak_vram_mb": round(get_peak_vram_mb(), 2),
                "passed": err_dp_vs_oracle["max_rel_err"] < 2e-2,
            }
            append_jsonl(out_dir / "e1_records.jsonl", rec)
            records.append(rec)
    return records


def run_e1_2_anti_swamping(device: torch.device, out_dir: Path) -> Dict[str, Any]:
    """E1.2: 1e-5 Track T2 anti-swamping probe exercising LIVE FlashDualTTT & decode commits."""
    clear_cuda_memory()
    torch.manual_seed(202)
    dtype = torch.bfloat16
    cfg = DualPageConfig.tiny_test(
        d_model=256,
        d_ff=512,
        num_hidden_layers=2,
        ttt_layers=(0,),
        chunk_size=16,
        ttt_lr=1.0,
        track="T2",
        clip_norm=1e-5,
        promotion_policy="always_dual",
        page_pool_size=64,
        max_pages_per_request=32,
    )
    # Realistic pretrained weight magnitude (~0.02 -> exponent 2^-6; 1e-5 update is 2^-17 -> swamped in BF16!)
    w0 = [torch.randn(cfg.d_model, cfg.d_ff, device=device, dtype=dtype) * 0.02]
    cw = [torch.randn(cfg.d_model, 1, 5, device=device, dtype=dtype) * 0.2]
    pw = [torch.randn(cfg.d_model, cfg.d_model, device=device, dtype=dtype) * (1.0 / cfg.d_model ** 0.5)]

    ref_oracle = OfficialSequentialTTTReference(w0[0], cw[0], pw[0], cfg, mode="fp32_oracle")
    ref_bf16 = OfficialSequentialTTTReference(w0[0], cw[0], pw[0], cfg, mode="bf16_official")
    dp = DualPageStateManager(cfg, w0, cw, pw, device=device, dtype=dtype)
    pllm = PLLMFP32Baseline(cfg, w0, cw, pw, device=device, dtype=dtype)
    dp.register_request(0, reserve_pages=20)
    pllm.register_request(0)

    # 12 prefill chunks + 4 live decode chunks crossing 4 chunk boundaries (total 16 chunks)
    n_prefill_chunks = 12
    n_decode_chunks = 4
    n_chunks = n_prefill_chunks + n_decode_chunks
    C = cfg.chunk_size

    z_pre = torch.randn(n_prefill_chunks * C, cfg.d_ff, device=device, dtype=dtype)
    t_pre = torch.randn(n_prefill_chunks * C, cfg.d_model, device=device, dtype=dtype)
    ref_oracle.forward_sequence(z_pre, t_pre, req_id=0)
    ref_bf16.forward_sequence(z_pre, t_pre, req_id=0)
    dp.prefill_chunks(0, [z_pre], [t_pre])
    pllm.prefill_chunks(0, [z_pre], [t_pre])

    # Run live token-by-token decode across 4 chunk boundaries (exercises live decode_layer_step + T2 commit!)
    z_dec = torch.randn(n_decode_chunks * C, cfg.d_ff, device=device, dtype=dtype)
    t_dec = torch.randn(n_decode_chunks * C, cfg.d_model, device=device, dtype=dtype)
    for step in range(n_decode_chunks * C):
        z_s = z_dec[step : step + 1]
        t_s = t_dec[step : step + 1]
        ref_oracle.decode_step(z_s, t_s, req_id=0)
        ref_bf16.decode_step(z_s, t_s, req_id=0)
        dp.decode_step([0], [z_s], [t_s])
        pllm.decode_step([0], [z_s], [t_s])

    assert dp.get_num_committed_pages(0) == n_chunks

    # Probe exact delta output on 32 fresh query vectors through LIVE kernels!
    z_probe = torch.randn(32, cfg.d_ff, device=device, dtype=dtype)
    slot_dp = dp.get_slot_id(0)
    slot_pllm = pllm.get_slot_id(0)
    slots_dp_32 = torch.full((32,), slot_dp, device=device, dtype=torch.int32)
    slots_pllm_32 = torch.full((32,), slot_pllm, device=device, dtype=torch.int32)

    # LIVE FlashDualTTT contraction + deferred W_target projection (exact runtime DualPage path)
    u_dp_live = flash_dual_ttt(
        z=z_probe,
        z_pages=dp.page_pool.z_pages[0],
        y_pages=dp.page_pool.y_pages[0],
        eta_pages=dp.page_pool.eta_pages[0],
        page_table=dp.page_pool.page_table,
        num_committed_pages=dp.page_pool.num_committed_pages,
        slot_ids=slots_dp_32,
        split_t=cfg.split_t,
        block_t=cfg.block_t,
        block_k=cfg.block_k,
        block_v=cfg.block_v,
        out_dtype=torch.float32,
    )
    y_dp = torch.matmul(u_dp_live, dp.proj_w_fp32[0])

    # LIVE pLLM FP32 streaming readout kernel
    y_pllm = paged_primal_fp32_readout(
        z=z_probe,
        delta_pool=pllm.delta_pool[0],
        slot_ids=slots_pllm_32,
        out_dtype=torch.float32,
    )

    delta_oracle = ref_oracle.get_delta_fp32(0)  # [d_model, d_ff]
    delta_bf16 = ref_bf16.get_delta_fp32(0)
    y_oracle = z_probe.float() @ delta_oracle.T
    y_bf16 = z_probe.float() @ delta_bf16.T

    oracle_norm = float(torch.linalg.norm(y_oracle).item())
    bf16_retention = float(torch.linalg.norm(y_bf16).item()) / max(oracle_norm, 1e-12)
    dp_retention = float(torch.linalg.norm(y_dp).item()) / max(oracle_norm, 1e-12)
    pllm_retention = float(torch.linalg.norm(y_pllm).item()) / max(oracle_norm, 1e-12)

    bf16_err = _rel_err(y_bf16, y_oracle, eps=1e-12)
    dp_err = _rel_err(y_dp, y_oracle, eps=1e-12)
    pllm_err = _rel_err(y_pllm, y_oracle, eps=1e-12)
    tel = dp.get_telemetry()

    rec = {
        "experiment": "E1.2_anti_swamping_1e-5",
        "n_prefill_chunks": n_prefill_chunks,
        "n_decode_chunks": n_decode_chunks,
        "n_chunks": n_chunks,
        "clip_norm": cfg.clip_norm,
        "live_kernel_evaluated": True,
        "oracle_delta_out_l2": oracle_norm,
        "official_bf16_amplitude_retention": round(bf16_retention, 6),
        "official_bf16_swamping_loss_pct": round((1.0 - bf16_retention) * 100.0, 2),
        "pllm_fp32_amplitude_retention": round(pllm_retention, 6),
        "dualpage_amplitude_retention": round(dp_retention, 6),
        "dualpage_vs_oracle_cos": round(dp_err["cosine_sim"], 6),
        "dualpage_vs_oracle_max_rel_err": dp_err["max_rel_err"],
        "pllm_vs_oracle_max_rel_err": pllm_err["max_rel_err"],
        "official_bf16_vs_oracle_cos": round(bf16_err["cosine_sim"], 6),
        "zero_flop_commits": tel["round1plus"]["zero_flop_commits"],
        "actual_path": tel["actual_execution_path"],
        "passed": (dp_retention >= 0.99 and dp_err["cosine_sim"] >= 0.999),
    }
    append_jsonl(out_dir / "e1_records.jsonl", rec)
    return rec


def run_e1_3_lifecycle_continuity(device: torch.device, out_dir: Path) -> Dict[str, Any]:
    """E1.3: Verify mid-chunk Dual->Primal promotion, O(1) fork, and O(1) rollback continuity."""
    clear_cuda_memory()
    torch.manual_seed(303)
    dtype = torch.bfloat16
    cfg = DualPageConfig.tiny_test(
        d_model=128,
        d_ff=256,
        num_hidden_layers=4,
        ttt_layers=(0, 2),
        chunk_size=8,
        track="T2",
        clip_norm=1e-5,
        promotion_policy="always_dual",
        page_pool_size=64,
    )
    w0 = [torch.randn(cfg.d_model, cfg.d_ff, device=device, dtype=dtype) * 0.02 for _ in range(cfg.num_ttt_layers)]
    cw = [torch.randn(cfg.d_model, 1, 5, device=device, dtype=dtype) * 0.2 for _ in range(cfg.num_ttt_layers)]
    pw = [torch.randn(cfg.d_model, cfg.d_model, device=device, dtype=dtype) * (1.0 / cfg.d_model ** 0.5) for _ in range(cfg.num_ttt_layers)]

    dp = DualPageStateManager(cfg, w0, cw, pw, device=device, dtype=dtype)
    refs = [OfficialSequentialTTTReference(w0[l], cw[l], pw[l], cfg, mode="fp32_oracle") for l in range(cfg.num_ttt_layers)]

    dp.register_request(0)
    # Prefill 2 full chunks + 3 partial tokens (mid-chunk!)
    s_pre = 2 * cfg.chunk_size + 3
    z_pre = [torch.randn(s_pre, cfg.d_ff, device=device, dtype=dtype) * 0.3 for _ in range(cfg.num_ttt_layers)]
    t_pre = [torch.randn(s_pre, cfg.d_model, device=device, dtype=dtype) * 0.3 for _ in range(cfg.num_ttt_layers)]
    dp.prefill_chunks(0, z_pre, t_pre)
    for l in range(cfg.num_ttt_layers):
        refs[l].forward_sequence(z_pre[l], t_pre[l], req_id=0)

    # Fork request 0 -> request 1 mid-chunk!
    dp.fork_request(0, 1)
    for l in range(cfg.num_ttt_layers):
        refs[l].fork_request(0, 1)

    # Promote request 0 to Primal Anchor mid-chunk while request 1 stays Dual!
    pages_before = dp.page_pool.num_used_pages
    dp.promote_to_primal(0)
    # Run 12 decode steps on BOTH request 0 (promoted Primal) and request 1 (Dual) with identical inputs
    promo_errs = []
    for _ in range(12):
        z_s = [torch.randn(1, cfg.d_ff, device=device, dtype=dtype) * 0.3 for _ in range(cfg.num_ttt_layers)]
        t_s = [torch.randn(1, cfg.d_model, device=device, dtype=dtype) * 0.3 for _ in range(cfg.num_ttt_layers)]
        o0 = dp.decode_step([0], z_s, t_s)
        o1 = dp.decode_step([1], z_s, t_s)
        for l in range(cfg.num_ttt_layers):
            or0 = refs[l].decode_step(z_s[l], t_s[l], req_id=0)
            promo_errs.append(_rel_err(o0[l], or0)["max_rel_err"])
            promo_errs.append(_rel_err(o1[l], or0)["max_rel_err"])

    # Rollback request 1 from committed=3 back to committed=1 and verify exact weight match!
    w_at_p1_expected = refs[0].w_down_0.float().clone()
    dp.rollback_request(1, to_page_count=1)
    committed_after_rb = dp.get_num_committed_pages(1)
    pos_after_rb = dp.get_chunk_pos(1)

    # Reconstruct reference after exactly 1 chunk of prefill
    ref_1chunk = OfficialSequentialTTTReference(w0[0], cw[0], pw[0], cfg, mode="fp32_oracle")
    ref_1chunk.forward_sequence(z_pre[0][: cfg.chunk_size], t_pre[0][: cfg.chunk_size], req_id=0)
    rb_err = _rel_err(dp.get_effective_weight_fp32(1, 0), ref_1chunk.get_weight(0))

    tel = dp.get_telemetry()
    rec = {
        "experiment": "E1.3_lifecycle_continuity",
        "max_promotion_fork_rel_err": max(promo_errs),
        "rollback_weight_max_rel_err": rb_err["max_rel_err"],
        "committed_after_rollback": committed_after_rb,
        "chunk_pos_after_rollback": pos_after_rb,
        "pages_before_promotion": pages_before,
        "promotions": tel["round1plus"]["promotions"],
        "forks": tel["round1plus"]["forks"],
        "rollbacks": tel["round1plus"]["rollbacks"],
        "actual_path": tel["actual_execution_path"],
        "passed": (
            max(promo_errs) < 2e-2
            and rb_err["max_rel_err"] < 1e-3
            and committed_after_rb == 1
            and pos_after_rb == 0
        ),
    }
    append_jsonl(out_dir / "e1_records.jsonl", rec)
    return rec


def build_ruler_niah_prompt(
    tokenizer: Any,
    prompt_len: int,
    needle_key: str,
    needle_val: str,
) -> torch.Tensor:
    """Build an exact-token-length RULER NIAH prompt without EVER truncating needle or question.

    Tokenizes needle and question suffixes first (`add_special_tokens=False`),
    budgets filler tokens around the needle, and asserts exact length, intact needle,
    and intact `Answer:` suffix after decoding.
    """
    needle_text = f"\nIMPORTANT RECORD: The secret passkey for {needle_key} is {needle_val}.\n"
    question_text = f"\nQuestion: What is the exact 6-digit secret passkey for {needle_key}? Answer:"
    filler_unit = "The quick brown fox studies distributed systems and memory virtualization. "

    bos_id = getattr(tokenizer, "bos_token_id", None)
    prefix_ids: List[int] = [int(bos_id)] if bos_id is not None else []
    needle_ids: List[int] = list(tokenizer.encode(needle_text, add_special_tokens=False))
    question_ids: List[int] = list(tokenizer.encode(question_text, add_special_tokens=False))

    filler_budget = int(prompt_len) - len(prefix_ids) - len(needle_ids) - len(question_ids)
    if filler_budget < 0:
        raise ValueError(
            f"prompt_len={prompt_len} is too small for prefix({len(prefix_ids)}) + "
            f"needle({len(needle_ids)}) + question({len(question_ids)})"
        )

    unit_ids: List[int] = list(tokenizer.encode(filler_unit, add_special_tokens=False))
    if not unit_ids:
        raise ValueError("Tokenizer produced empty token list for filler unit.")
    reps = (filler_budget // len(unit_ids)) + 2
    filler_pool = (unit_ids * reps)[:filler_budget]

    before_len = filler_budget // 2
    filler_before = filler_pool[:before_len]
    filler_after = filler_pool[before_len:]

    full_ids = prefix_ids + filler_before + needle_ids + filler_after + question_ids
    assert len(full_ids) == prompt_len, f"Expected prompt_len={prompt_len}, got {len(full_ids)}"

    decoded = tokenizer.decode(full_ids, skip_special_tokens=True)
    assert decoded.rstrip().endswith("Answer:"), (
        f"RULER prompt question suffix truncated! Tail: {decoded[-80:]!r}"
    )
    assert needle_key in decoded and needle_val in decoded, (
        f"RULER prompt missing needle {needle_key}={needle_val}!"
    )
    return torch.tensor(full_ids, dtype=torch.long)


def run_e1_4_qwen3_end_to_end(
    device: torch.device,
    out_dir: Path,
    *,
    model_name: Optional[str],
    synthetic: bool,
    prompt_len: int,
    gen_tokens: int,
    chunk_size: int,
) -> List[Dict[str, Any]]:
    """E1.4: End-to-end Qwen3-4B (real checkpoint or synthetic) DualPage vs Oracle & pLLM."""
    records: List[Dict[str, Any]] = []
    clear_cuda_memory()

    if synthetic or not model_name:
        cfg = DualPageConfig.tiny_test(
            d_model=64,
            d_ff=128,
            num_hidden_layers=4,
            ttt_layers=(0, 2),
            chunk_size=chunk_size,
            promotion_policy="always_dual",
            max_batch_size=8,
            page_pool_size=64,
        )
        max_kv = prompt_len + gen_tokens + 16
        eng_dp = Qwen3DualPageEngine.from_synthetic(cfg, backend="dualpage", max_kv_len=max_kv, device=device, seed=77)
        eng_oracle = Qwen3DualPageEngine.from_synthetic(cfg, backend="official_seq", max_kv_len=max_kv, device=device, seed=77)
        eng_pllm = Qwen3DualPageEngine.from_synthetic(cfg, backend="pllm_fp32", max_kv_len=max_kv, device=device, seed=77)
        tokenizer = None
        prompts = [
            ("synthetic_niah_0", torch.randint(5, 500, (prompt_len,), dtype=torch.long), None),
            ("synthetic_niah_1", torch.randint(5, 500, (prompt_len + chunk_size // 2,), dtype=torch.long), None),
        ]
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        max_kv = prompt_len + gen_tokens + 64
        overrides = {
            "chunk_size": chunk_size,
            "promotion_policy": "always_dual",
            "max_batch_size": 4,
            "page_pool_size": max(32, (max_kv // chunk_size + 4) * 4),
        }
        # Load base HF model ONCE and share weights across engines to fit cleanly on 22-40 GB GPUs
        eng_dp = Qwen3DualPageEngine.from_pretrained(
            model_name, backend="dualpage", max_kv_len=max_kv, device=device, config_overrides=overrides
        )
        eng_oracle = Qwen3DualPageEngine(
            model=eng_dp.model,
            config=eng_dp.config,
            conv_w_layers=eng_dp.conv_w_layers,
            proj_w_layers=eng_dp.proj_w_layers,
            backend="official_seq",
            max_kv_len=max_kv,
            device=device,
            dtype=eng_dp.dtype,
        )
        eng_pllm = Qwen3DualPageEngine(
            model=eng_dp.model,
            config=eng_dp.config,
            conv_w_layers=eng_dp.conv_w_layers,
            proj_w_layers=eng_dp.proj_w_layers,
            backend="pllm_fp32",
            max_kv_len=max_kv,
            device=device,
            dtype=eng_dp.dtype,
        )

        # Build token-exact RULER needle-in-a-haystack prompts (never truncates needle/question)
        prompts = []
        for idx, (needle_key, needle_val) in enumerate(
            [("ALPHA-739", "849201"), ("OMEGA-512", "317649")]
        ):
            ids = build_ruler_niah_prompt(tokenizer, prompt_len, needle_key, needle_val)
            prompts.append((f"ruler_niah_{idx}", ids, needle_val))

    eos_id = getattr(tokenizer, "eos_token_id", None) if tokenizer is not None else None

    for task_id, prompt_ids, expected_answer in prompts:
        for eng in (eng_dp, eng_oracle, eng_pllm):
            eng.register_request(0)

        # Teacher-forced step-by-step logit comparison + greedy generation
        logits_dp = eng_dp.prefill(prompt_ids, req_id=0)
        logits_or = eng_oracle.prefill(prompt_ids, req_id=0)
        logits_pl = eng_pllm.prefill(prompt_ids, req_id=0)

        step_errs_or: List[float] = [_rel_err(logits_dp, logits_or)["max_rel_err"]]
        step_errs_pl: List[float] = [_rel_err(logits_dp, logits_pl)["max_rel_err"]]
        dp_tokens: List[int] = [int(torch.argmax(logits_dp[0]).item())]
        or_tokens: List[int] = [int(torch.argmax(logits_or[0]).item())]
        pl_tokens: List[int] = [int(torch.argmax(logits_pl[0]).item())]

        cur_tok = dp_tokens[0]
        for _step in range(gen_tokens - 1):
            t_in = torch.tensor([cur_tok], device=device, dtype=torch.long)
            ld = eng_dp.decode_step(t_in, [0])
            lo = eng_oracle.decode_step(t_in, [0])
            lp = eng_pllm.decode_step(t_in, [0])
            step_errs_or.append(_rel_err(ld, lo)["max_rel_err"])
            step_errs_pl.append(_rel_err(ld, lp)["max_rel_err"])
            td = int(torch.argmax(ld[0]).item())
            to = int(torch.argmax(lo[0]).item())
            tp = int(torch.argmax(lp[0]).item())
            dp_tokens.append(td)
            or_tokens.append(to)
            pl_tokens.append(tp)
            cur_tok = td
            if eos_id is not None and td == eos_id:
                break

        tok_match_or = sum(int(a == b) for a, b in zip(dp_tokens, or_tokens)) / float(len(dp_tokens))
        tok_match_pl = sum(int(a == b) for a, b in zip(dp_tokens, pl_tokens)) / float(len(dp_tokens))
        health = detect_degeneration(dp_tokens, eos_token_id=eos_id)
        decoded_dp = tokenizer.decode(dp_tokens, skip_special_tokens=True) if tokenizer else ""
        decoded_or = tokenizer.decode(or_tokens, skip_special_tokens=True) if tokenizer else ""
        niah_hit_dp = (expected_answer in decoded_dp) if expected_answer else None
        niah_hit_or = (expected_answer in decoded_or) if expected_answer else None

        tel = eng_dp.get_telemetry()
        rec = {
            "experiment": "E1.4_qwen3_e2e",
            "task_id": task_id,
            "model": "synthetic_qwen3" if (synthetic or not model_name) else model_name,
            "prompt_len": int(prompt_ids.shape[0]),
            "gen_tokens": len(dp_tokens),
            "chunk_size": chunk_size,
            "token_match_vs_oracle": round(tok_match_or, 4),
            "token_match_vs_pllm": round(tok_match_pl, 4),
            "max_logit_rel_err_vs_oracle": max(step_errs_or),
            "max_logit_rel_err_vs_pllm": max(step_errs_pl),
            "expected_answer": expected_answer,
            "niah_hit_dualpage": niah_hit_dp,
            "niah_hit_oracle": niah_hit_or,
            "eos_rate": health["eos_rate"],
            "is_degenerate": health["is_degenerate"],
            "actual_path": tel["ttt"]["actual_execution_path"],
            "peak_vram_mb": round(get_peak_vram_mb(), 2),
            "passed": (max(step_errs_or) < 5e-2 and tok_match_or >= 0.90),
        }
        append_jsonl(out_dir / "e1_records.jsonl", rec)
        # L2 full generation log
        append_jsonl_gz(
            out_dir / "e1_generations.jsonl.gz",
            {
                "task_id": task_id,
                "prompt_len": int(prompt_ids.shape[0]),
                "dp_tokens": dp_tokens,
                "oracle_tokens": or_tokens,
                "pllm_tokens": pl_tokens,
                "decoded_dualpage": decoded_dp,
                "decoded_oracle": decoded_or,
            },
        )
        # L3 per-step trace log
        append_jsonl_gz(
            out_dir / "e1_step_traces.jsonl.gz",
            {
                "task_id": task_id,
                "step_logit_rel_err_vs_oracle": step_errs_or,
                "step_logit_rel_err_vs_pllm": step_errs_pl,
            },
        )
        records.append(rec)

        for eng in (eng_dp, eng_oracle, eng_pllm):
            eng.free_request(0)

    eng_dp.close()
    eng_oracle.close()
    eng_pllm.close()
    clear_cuda_memory()
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate E1: DualPage Exactness & Anti-Swamping")
    parser.add_argument("--out-dir", type=str, default="results/e1_exactness")
    parser.add_argument("--model", type=str, default=None, help="HF model path/ID (e.g. zhongweixie/inplace-ttt-qwen3-4b-64k-ttt)")
    parser.add_argument("--synthetic", action="store_true", help="Use fast synthetic Qwen3 model for E1.4")
    parser.add_argument("--prompt-len", type=int, default=64)
    parser.add_argument("--gen-tokens", type=int, default=32)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    device = torch.device(args.device)

    r1 = run_e1_1_equivalence(device, out_dir)
    r2 = run_e1_2_anti_swamping(device, out_dir)
    r3 = run_e1_3_lifecycle_continuity(device, out_dir)
    r4 = run_e1_4_qwen3_end_to_end(
        device,
        out_dir,
        model_name=args.model,
        synthetic=args.synthetic or (args.model is None),
        prompt_len=args.prompt_len,
        gen_tokens=args.gen_tokens,
        chunk_size=args.chunk_size,
    )

    all_recs = r1 + [r2, r3] + r4
    summary = {
        "meta": collect_run_metadata({"args": vars(args)}),
        "kernel_telemetry": get_kernel_telemetry(),
        "total_checks": len(all_recs),
        "all_passed": all(r["passed"] for r in all_recs),
        "results": all_recs,
    }
    write_json(out_dir / "e1_meta.json", summary)
    print(f"[E1] Completed {len(all_recs)} checks | all_passed={summary['all_passed']}")


if __name__ == "__main__":
    main()
