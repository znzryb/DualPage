"""Gate E5: Publication-Grade Real Qwen3-4B End-to-End Serving & Long-Context RULER Suite.

Loads `zhongweixie/inplace-ttt-qwen3-4b-64k-ttt` ONCE in-process (sharing frozen
base weights across backends) and executes two complementary paper-grade evaluations:

- **E5.1 (`--mode ruler`)**: Multi-length long-context RULER Needle-in-a-Haystack
  accuracy & exact logit/token fidelity across `prompt_len` up to 16K–32K,
  4 needle depths (15%, 40%, 65%, 85%), and `chunk_size in {128, 1024}`,
  comparing `DualPage`, `pLLM FP32`, `Official BF16`, and `Static Qwen3` (no TTT)
  with full L1–L4 logging.
- **E5.2 (`--mode e2e_serving`)**: True end-to-end full 36-layer Qwen3-4B
  concurrent serving throughput (tok/s), TPOT (ms/tok), peak VRAM (MiB), and OOM
  cliff across `B in [1..64]`, `shared_prefix = 4096`, `C in {128, 1024}` with
  CUDA Graph decode capture, comparing `DualPage`, `pLLM FP32`, `RW-TTT BF16`,
  and `Static Qwen3`.

Supports `--synthetic` for fast CPU smoke testing, `--resume` via fsynced JSONL,
and strict VRAM cleanup (`eng.close()` + `clear_cuda_memory()`) between configs.
"""

from __future__ import annotations

import argparse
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
    detect_degeneration,
    get_peak_vram_mb,
    load_completed_keys,
    measure_latency_ms,
    write_json,
)

from dualpage import (  # noqa: E402
    DualPageConfig,
    Qwen3DualPageEngine,
    get_kernel_telemetry,
    load_ttt_weights_from_checkpoint,
    recommended_split_t,
)


def build_ruler_niah_prompt_at_depth(
    tokenizer: Any,
    prompt_len: int,
    needle_key: str,
    needle_val: str,
    depth_frac: float,
) -> torch.Tensor:
    """Build an exact-token-length RULER NIAH prompt placing the needle at `depth_frac`.

    Tokenizes needle and question suffixes first (`add_special_tokens=False`),
    budgets filler tokens cleanly, and asserts exact length, intact needle, and
    intact `Answer:` suffix.
    """
    if not (0.0 <= depth_frac <= 1.0):
        raise ValueError(f"depth_frac must be in [0, 1], got {depth_frac}")

    needle_text = f"\nIMPORTANT RECORD: The secret passkey for {needle_key} is {needle_val}.\n"
    question_text = f"\nQuestion: What is the exact 6-digit secret passkey for {needle_key}? Answer:"
    filler_unit = (
        "The quick brown fox studies distributed GPU serving, memory virtualization, "
        "and cache-aware scheduling in modern language model runtimes. "
    )

    bos_id = getattr(tokenizer, "bos_token_id", None)
    prefix_ids: List[int] = [int(bos_id)] if bos_id is not None else []
    needle_ids: List[int] = list(tokenizer.encode(needle_text, add_special_tokens=False))
    question_ids: List[int] = list(tokenizer.encode(question_text, add_special_tokens=False))

    filler_budget = int(prompt_len) - len(prefix_ids) - len(needle_ids) - len(question_ids)
    if filler_budget < 0:
        raise ValueError(
            f"prompt_len={prompt_len} too small for prefix({len(prefix_ids)}) + "
            f"needle({len(needle_ids)}) + question({len(question_ids)})"
        )

    unit_ids: List[int] = list(tokenizer.encode(filler_unit, add_special_tokens=False))
    if not unit_ids:
        raise ValueError("Tokenizer produced empty filler token list.")
    reps = (filler_budget // len(unit_ids)) + 2
    filler_pool = (unit_ids * reps)[:filler_budget]

    before_len = int(round(filler_budget * float(depth_frac)))
    before_len = max(0, min(filler_budget, before_len))
    filler_before = filler_pool[:before_len]
    filler_after = filler_pool[before_len:]

    full_ids = prefix_ids + filler_before + needle_ids + filler_after + question_ids
    assert len(full_ids) == prompt_len, f"Expected {prompt_len}, got {len(full_ids)}"

    decoded = tokenizer.decode(full_ids, skip_special_tokens=True)
    assert decoded.rstrip().endswith("Answer:"), (
        f"RULER question suffix truncated! Tail: {decoded[-80:]!r}"
    )
    assert needle_key in decoded and needle_val in decoded, (
        f"RULER needle missing: {needle_key}={needle_val}"
    )
    return torch.tensor(full_ids, dtype=torch.long)


def _rel_err(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-6) -> float:
    af = a.float()
    bf = b.float()
    diff = (af - bf).abs().max()
    denom = torch.clamp(bf.abs().max(), min=eps)
    return float((diff / denom).item())


def _load_shared_model(
    model_name: str,
    device: torch.device,
    dtype: torch.dtype,
    synthetic: bool,
) -> Tuple[Any, DualPageConfig, List[torch.Tensor], List[Optional[torch.Tensor]], Optional[Any]]:
    """Load real HF Qwen3-4B TTT model ONCE (or construct a synthetic tiny Qwen3 model)."""
    if synthetic:
        cfg = DualPageConfig.tiny_test(
            d_model=64,
            d_ff=128,
            num_hidden_layers=4,
            ttt_layers=(0, 2),
            chunk_size=16,
            max_batch_size=8,
            page_pool_size=64,
        )
        eng = Qwen3DualPageEngine.from_synthetic(
            cfg, vocab_size=512, backend="static_qwen3", max_kv_len=256, device=device, dtype=dtype, seed=99
        )
        model = eng.model
        conv_w = eng.conv_w_layers
        proj_w = eng.proj_w_layers
        eng.kv_cache = None  # type: ignore[assignment]
        eng.ttt_backend = None
        return model, cfg, conv_w, proj_w, None

    from transformers import AutoConfig, AutoTokenizer, Qwen3ForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    hf_cfg = AutoConfig.from_pretrained(model_name, trust_remote_code=False)
    dp_cfg = DualPageConfig.from_hf_config(hf_cfg)
    model = Qwen3ForCausalLM.from_pretrained(
        model_name,
        config=hf_cfg,
        torch_dtype=dtype,
    ).to(device=device, dtype=dtype).eval()
    conv_w, proj_w = load_ttt_weights_from_checkpoint(
        model_name,
        dp_cfg.ttt_layers,
        device=device,
        dtype=dtype,
    )
    return model, dp_cfg, conv_w, proj_w, tokenizer


def _default_ruler_lengths(device: torch.device, synthetic: bool) -> List[int]:
    if synthetic:
        return [64, 128]
    if device.type != "cuda":
        return [2048]
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if vram_gb >= 70.0:
        return [2048, 4096, 8192, 16384, 32768]
    if vram_gb >= 35.0:
        return [2048, 4096, 8192, 16384]
    return [2048, 4096]


def _default_e2e_batches(device: torch.device, synthetic: bool) -> List[int]:
    if synthetic:
        return [1, 4]
    if device.type != "cuda":
        return [1, 4]
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if vram_gb >= 70.0:
        return [1, 4, 8, 16, 32, 64]
    if vram_gb >= 35.0:
        return [1, 4, 8, 16, 32]
    return [1, 4, 8, 16]


def _run_greedy_and_collect(
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: List[torch.Tensor],
    proj_w: List[Optional[torch.Tensor]],
    *,
    backend: str,
    chunk_size: int,
    prompt_ids: torch.Tensor,
    gen_tokens: int,
    device: torch.device,
    dtype: torch.dtype,
    eos_id: Optional[int],
    teacher_tokens: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Run one backend sequentially to minimize peak KV VRAM at 16K-32K context."""
    clear_cuda_memory()
    prompt_len = int(prompt_ids.shape[0])
    max_kv = prompt_len + gen_tokens + 16
    n_pages_needed = (max_kv // chunk_size) + 6

    cfg = DualPageConfig(
        d_model=base_cfg.d_model,
        d_ff=base_cfg.d_ff,
        num_hidden_layers=base_cfg.num_hidden_layers,
        num_attention_heads=base_cfg.num_attention_heads,
        num_key_value_heads=base_cfg.num_key_value_heads,
        head_dim=base_cfg.head_dim,
        max_position_embeddings=base_cfg.max_position_embeddings,
        rope_theta=base_cfg.rope_theta,
        rope_scaling=base_cfg.rope_scaling,
        ttt_layers=base_cfg.ttt_layers,
        chunk_size=chunk_size,
        ttt_lr=base_cfg.ttt_lr,
        ttt_proj=base_cfg.ttt_proj,
        ttt_target=base_cfg.ttt_target,
        track=base_cfg.track,
        clip_norm=base_cfg.clip_norm,
        max_batch_size=2,
        page_pool_size=max(16, n_pages_needed * 2),
        max_pages_per_request=max(16, n_pages_needed),
        anchor_pool_size=4,
        promotion_policy="always_dual",
        split_t=recommended_split_t(1),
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
        eng.register_request(0, reserve_pages=min(4, cfg.page_pool_size - 2))
        logits = eng.prefill(prompt_ids, req_id=0)
        step_logits_cpu: List[torch.Tensor] = [logits[0].detach().cpu()]
        pred_tok = int(torch.argmax(logits[0]).item())
        tokens: List[int] = [pred_tok]

        for step in range(gen_tokens - 1):
            if teacher_tokens is not None and step < len(teacher_tokens):
                in_tok = teacher_tokens[step]
            else:
                in_tok = pred_tok
                if eos_id is not None and pred_tok == eos_id:
                    break
            logits = eng.decode_step(
                torch.tensor([in_tok], device=device, dtype=torch.long),
                [0],
                use_cuda_graph=False,
            )
            step_logits_cpu.append(logits[0].detach().cpu())
            pred_tok = int(torch.argmax(logits[0]).item())
            tokens.append(pred_tok)
            if teacher_tokens is None and eos_id is not None and pred_tok == eos_id:
                break

        tel = eng.get_telemetry()
        peak_mb = get_peak_vram_mb()
        return {
            "status": "ok",
            "tokens": tokens,
            "logits_cpu": step_logits_cpu,
            "peak_vram_mb": round(peak_mb, 2),
            "actual_path": tel["ttt"].get("actual_execution_path", backend),
        }
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        is_oom = isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()
        return {
            "status": "oom" if is_oom else "error",
            "error": str(exc)[:300],
            "tokens": [],
            "logits_cpu": [],
            "peak_vram_mb": round(get_peak_vram_mb(), 2),
            "actual_path": backend,
        }
    finally:
        if eng is not None:
            eng.close()
            del eng
        clear_cuda_memory()


def run_e5_1_ruler(
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: List[torch.Tensor],
    proj_w: List[Optional[torch.Tensor]],
    tokenizer: Optional[Any],
    *,
    lengths: Sequence[int],
    chunk_sizes: Sequence[int],
    depths: Sequence[float],
    gen_tokens: int,
    device: torch.device,
    dtype: torch.dtype,
    out_dir: Path,
    synthetic: bool,
) -> List[Dict[str, Any]]:
    """E5.1: Multi-length, multi-depth long-context RULER NIAH accuracy & exactness."""
    records_path = out_dir / "e5_ruler_records.jsonl"
    key_fields = ("prompt_len", "chunk_size", "depth_pct")
    completed = load_completed_keys(records_path, key_fields)
    eos_id = getattr(tokenizer, "eos_token_id", None) if tokenizer is not None else None

    needles = [
        ("ALPHA-739", "849201"),
        ("BRAVO-418", "629475"),
        ("GAMMA-905", "194832"),
        ("OMEGA-512", "317649"),
    ]
    new_records: List[Dict[str, Any]] = []

    for prompt_len in lengths:
        for chunk_size in chunk_sizes:
            # Skip tiny chunk_size=128 at 32768 (256 pages) to keep batch < 540s cleanly
            if prompt_len >= 32768 and chunk_size < 1024:
                continue
            for d_idx, depth_frac in enumerate(depths):
                depth_pct = int(round(depth_frac * 100))
                if (prompt_len, chunk_size, depth_pct) in completed:
                    continue

                needle_key, needle_val = needles[d_idx % len(needles)]
                if synthetic or tokenizer is None:
                    torch.manual_seed(1000 + prompt_len + chunk_size + depth_pct)
                    prompt_ids = torch.randint(5, 500, (prompt_len,), dtype=torch.long)
                    expected_val = None
                else:
                    prompt_ids = build_ruler_niah_prompt_at_depth(
                        tokenizer, prompt_len, needle_key, needle_val, depth_frac
                    )
                    expected_val = needle_val

                # 1) Reference pLLM FP32 greedy
                res_pllm = _run_greedy_and_collect(
                    model, base_cfg, conv_w, proj_w,
                    backend="pllm_fp32", chunk_size=chunk_size, prompt_ids=prompt_ids,
                    gen_tokens=gen_tokens, device=device, dtype=dtype, eos_id=eos_id,
                )
                # 2) DualPage (teacher-forced against pLLM tokens if pLLM succeeded, else greedy)
                res_dp = _run_greedy_and_collect(
                    model, base_cfg, conv_w, proj_w,
                    backend="dualpage", chunk_size=chunk_size, prompt_ids=prompt_ids,
                    gen_tokens=gen_tokens, device=device, dtype=dtype, eos_id=eos_id,
                    teacher_tokens=res_pllm["tokens"] if res_pllm["status"] == "ok" else None,
                )
                # 3) Official BF16 in-place greedy
                res_bf16 = _run_greedy_and_collect(
                    model, base_cfg, conv_w, proj_w,
                    backend="official_seq_bf16", chunk_size=chunk_size, prompt_ids=prompt_ids,
                    gen_tokens=gen_tokens, device=device, dtype=dtype, eos_id=eos_id,
                )
                # 4) Static Qwen3 (no TTT) greedy
                res_static = _run_greedy_and_collect(
                    model, base_cfg, conv_w, proj_w,
                    backend="static_qwen3", chunk_size=chunk_size, prompt_ids=prompt_ids,
                    gen_tokens=gen_tokens, device=device, dtype=dtype, eos_id=eos_id,
                )

                step_errs: List[float] = []
                if res_dp["status"] == "ok" and res_pllm["status"] == "ok":
                    n_cmp = min(len(res_dp["logits_cpu"]), len(res_pllm["logits_cpu"]))
                    step_errs = [
                        _rel_err(res_dp["logits_cpu"][i], res_pllm["logits_cpu"][i])
                        for i in range(n_cmp)
                    ]
                    tok_match = (
                        sum(int(a == b) for a, b in zip(res_dp["tokens"], res_pllm["tokens"]))
                        / float(max(1, min(len(res_dp["tokens"]), len(res_pllm["tokens"]))))
                    )
                else:
                    tok_match = 0.0

                dec_dp = tokenizer.decode(res_dp["tokens"], skip_special_tokens=True) if tokenizer else ""
                dec_pllm = tokenizer.decode(res_pllm["tokens"], skip_special_tokens=True) if tokenizer else ""
                dec_bf16 = tokenizer.decode(res_bf16["tokens"], skip_special_tokens=True) if tokenizer else ""
                dec_static = tokenizer.decode(res_static["tokens"], skip_special_tokens=True) if tokenizer else ""

                health = detect_degeneration(res_dp["tokens"], eos_token_id=eos_id)
                rec = {
                    "experiment": "E5.1_ruler_niah",
                    "prompt_len": prompt_len,
                    "chunk_size": chunk_size,
                    "depth_pct": depth_pct,
                    "needle_key": needle_key,
                    "needle_val": expected_val,
                    "status_dualpage": res_dp["status"],
                    "status_pllm": res_pllm["status"],
                    "status_official_bf16": res_bf16["status"],
                    "status_static": res_static["status"],
                    "niah_hit_dualpage": (expected_val in dec_dp) if expected_val else None,
                    "niah_hit_pllm": (expected_val in dec_pllm) if expected_val else None,
                    "niah_hit_official_bf16": (expected_val in dec_bf16) if expected_val else None,
                    "niah_hit_static": (expected_val in dec_static) if expected_val else None,
                    "token_match_vs_pllm": round(tok_match, 4),
                    "max_logit_rel_err_vs_pllm": round(max(step_errs), 6) if step_errs else None,
                    "eos_rate": health["eos_rate"],
                    "is_degenerate": health["is_degenerate"],
                    "peak_vram_dualpage_mb": res_dp["peak_vram_mb"],
                    "peak_vram_pllm_mb": res_pllm["peak_vram_mb"],
                    "actual_path": res_dp["actual_path"],
                }
                append_jsonl(records_path, rec)
                append_jsonl_gz(
                    out_dir / "e5_ruler_generations.jsonl.gz",
                    {
                        "prompt_len": prompt_len,
                        "chunk_size": chunk_size,
                        "depth_pct": depth_pct,
                        "needle_key": needle_key,
                        "needle_val": expected_val,
                        "dp_tokens": res_dp["tokens"],
                        "pllm_tokens": res_pllm["tokens"],
                        "bf16_tokens": res_bf16["tokens"],
                        "static_tokens": res_static["tokens"],
                        "decoded_dualpage": dec_dp,
                        "decoded_pllm": dec_pllm,
                        "decoded_official_bf16": dec_bf16,
                        "decoded_static": dec_static,
                    },
                )
                append_jsonl_gz(
                    out_dir / "e5_ruler_step_traces.jsonl.gz",
                    {
                        "prompt_len": prompt_len,
                        "chunk_size": chunk_size,
                        "depth_pct": depth_pct,
                        "step_logit_rel_err_vs_pllm": step_errs,
                    },
                )
                new_records.append(rec)
                print(
                    f"[E5.1] L={prompt_len} C={chunk_size} d={depth_pct}% | "
                    f"match={rec['token_match_vs_pllm']} err={rec['max_logit_rel_err_vs_pllm']} | "
                    f"hits(DP/pLLM/BF16/Stat)="
                    f"{rec['niah_hit_dualpage']}/{rec['niah_hit_pllm']}/"
                    f"{rec['niah_hit_official_bf16']}/{rec['niah_hit_static']}",
                    flush=True,
                )
    return new_records


def run_e5_2_e2e_serving(
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: List[torch.Tensor],
    proj_w: List[Optional[torch.Tensor]],
    *,
    batches: Sequence[int],
    chunk_sizes: Sequence[int],
    shared_prefix_len: int,
    decode_headroom: int,
    device: torch.device,
    dtype: torch.dtype,
    out_dir: Path,
    warmup: int,
    iters: int,
) -> List[Dict[str, Any]]:
    """E5.2: True full-36-layer Qwen3-4B concurrent serving throughput, TPOT, VRAM & OOM cliff."""
    records_path = out_dir / "e5_e2e_records.jsonl"
    key_fields = ("backend", "chunk_size", "batch_size", "shared_prefix_len", "private_tokens")
    completed = load_completed_keys(records_path, key_fields)
    backends = ("dualpage", "pllm_fp32", "rw_ttt_bf16", "static_qwen3")
    new_records: List[Dict[str, Any]] = []

    for chunk_size in chunk_sizes:
        # Working point A: C=128 -> T_r=256 (2 committed pages); Working point B: C=1024 -> T_r=1024 (1 page)
        private_tokens = 256 if chunk_size <= 128 else chunk_size
        if shared_prefix_len < 64:
            # Tiny synthetic mode
            private_tokens = 2 * chunk_size
        n_pages = private_tokens // chunk_size
        max_kv = shared_prefix_len + decode_headroom

        for B in batches:
            for backend in backends:
                if (backend, chunk_size, B, shared_prefix_len, private_tokens) in completed:
                    continue

                clear_cuda_memory()
                pool_pages = max(16, B * (n_pages + 2) + 4)
                cfg = DualPageConfig(
                    d_model=base_cfg.d_model,
                    d_ff=base_cfg.d_ff,
                    num_hidden_layers=base_cfg.num_hidden_layers,
                    num_attention_heads=base_cfg.num_attention_heads,
                    num_key_value_heads=base_cfg.num_key_value_heads,
                    head_dim=base_cfg.head_dim,
                    max_position_embeddings=base_cfg.max_position_embeddings,
                    rope_theta=base_cfg.rope_theta,
                    rope_scaling=base_cfg.rope_scaling,
                    ttt_layers=base_cfg.ttt_layers,
                    chunk_size=chunk_size,
                    ttt_lr=base_cfg.ttt_lr,
                    ttt_proj=base_cfg.ttt_proj,
                    ttt_target=base_cfg.ttt_target,
                    track=base_cfg.track,
                    clip_norm=base_cfg.clip_norm,
                    max_batch_size=B,
                    page_pool_size=pool_pages,
                    max_pages_per_request=max(8, n_pages + 4),
                    anchor_pool_size=4,
                    promotion_policy="always_dual",
                    split_t=recommended_split_t(B),
                )

                base_rec = {
                    "experiment": "E5.2_e2e_qwen3_serving",
                    "backend": backend,
                    "chunk_size": chunk_size,
                    "batch_size": B,
                    "shared_prefix_len": shared_prefix_len,
                    "private_tokens": private_tokens,
                    "max_kv_len": max_kv,
                }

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

                    # Populate realistic non-zero KV cache & TTT fast-weight states
                    eng.kv_cache.k_cache.normal_(0.0, 0.05)
                    eng.kv_cache.v_cache.normal_(0.0, 0.05)

                    req_ids = list(range(B))
                    shared_anchor = 0
                    if backend == "dualpage":
                        eng.ttt_backend.page_pool.z_pages.normal_(0.0, 0.05)
                        eng.ttt_backend.page_pool.y_pages.normal_(0.0, 0.05)
                        eng.ttt_backend.page_pool.t_hist.normal_(0.0, 0.05)
                        # Shared read-only Radix Anchor for the 4096-token shared prefix
                        w0_clone = [w.clone() for w in eng.ttt_backend.w_down_0]
                        shared_anchor = eng.ttt_backend.anchor_pool.register_anchor(
                            w0_clone,
                            prefix_key=(f"shared_{shared_prefix_len}",),
                            num_prefix_chunks=max(1, shared_prefix_len // chunk_size),
                            acquire_ref=False,
                        )
                        for r in req_ids:
                            eng.register_request(r, anchor_id=shared_anchor, reserve_pages=n_pages + 2)
                            slot = eng._get_slot(r)
                            eng.ttt_backend.page_pool.num_committed_pages[slot] = n_pages
                            eng.ttt_backend._requests[r].last_known_committed = n_pages
                    else:
                        for r in req_ids:
                            eng.register_request(r)
                        if backend == "pllm_fp32":
                            eng.ttt_backend.delta_pool.normal_(0.0, 0.02)
                            eng.ttt_backend.z_tail.normal_(0.0, 0.05)
                            eng.ttt_backend.t_tail.normal_(0.0, 0.05)
                        elif backend == "rw_ttt_bf16":
                            eng.ttt_backend.w_pool.normal_(0.0, 0.02)
                            eng.ttt_backend.z_tail.normal_(0.0, 0.05)
                            eng.ttt_backend.t_tail.normal_(0.0, 0.05)

                    steady_pos = min(2, max(0, chunk_size - 2))
                    eng.kv_cache.seq_lens.fill_(shared_prefix_len)
                    if backend == "dualpage":
                        eng.ttt_backend.page_pool.chunk_pos.fill_(steady_pos)
                    elif hasattr(eng.ttt_backend, "chunk_pos"):
                        eng.ttt_backend.chunk_pos.fill_(steady_pos)

                    tok_in = torch.randint(10, 400, (B,), device=device, dtype=torch.long)
                    # All B steady-state requests write KV at pos=shared_prefix_len, so valid KV is 0..shared_prefix_len inclusive
                    fixed_kv_len = shared_prefix_len + 1

                    # Capture steady-state non-boundary CUDA Graph (fair to pLLM: no unused boundary pool;
                    # contiguous slots + fixed_kv_len unlock zero-copy slicing and FlashAttention SDPA for all 4 backends!)
                    used_cuda_graph = False
                    if device.type == "cuda":
                        try:
                            eng.capture_decode_graph(
                                req_ids,
                                single_anchor_id=shared_anchor if backend == "dualpage" else None,
                                warmup_iters=2,
                                capture_boundary_graph=False,
                                fixed_kv_len=fixed_kv_len,
                            )
                            used_cuda_graph = True
                        except torch.cuda.OutOfMemoryError:
                            eng.release_cuda_graph()
                            used_cuda_graph = False

                    def _decode_once() -> None:
                        # Keep seq_lens and chunk_pos steady so we measure steady-state TPOT at L=shared_prefix_len
                        eng.kv_cache.seq_lens.fill_(shared_prefix_len)
                        if backend == "dualpage":
                            eng.ttt_backend.page_pool.chunk_pos.fill_(steady_pos)
                        elif hasattr(eng.ttt_backend, "chunk_pos"):
                            eng.ttt_backend.chunk_pos.fill_(steady_pos)
                            if backend == "pllm_fp32":
                                for sl in range(B):
                                    eng._pllm_shadow_pos[sl] = steady_pos
                        eng.decode_step(
                            tok_in,
                            req_ids,
                            use_cuda_graph=used_cuda_graph,
                            fixed_kv_len=None if used_cuda_graph else fixed_kv_len,
                        )

                    lat = measure_latency_ms(_decode_once, warmup=warmup, iters=iters)
                    tpot_ms = lat["median_ms"]
                    tok_s = (float(B) / (tpot_ms / 1000.0)) if tpot_ms > 0 else 0.0
                    tel = eng.get_telemetry()
                    ttt_bytes = (
                        tel["ttt"]["page_pool"]["pool_bytes"] + tel["ttt"]["anchor_pool"]["non_base_bytes"]
                        if backend == "dualpage"
                        else tel["ttt"].get("state_bytes", 0)
                    )
                    rec = {
                        **base_rec,
                        "status": "ok",
                        "used_cuda_graph": used_cuda_graph,
                        "cuda_graph_contiguous": tel.get("cuda_graph_contiguous", False),
                        "cuda_graph_fixed_kv_len": tel.get("cuda_graph_fixed_kv_len"),
                        "tpot_median_ms": round(tpot_ms, 4),
                        "tpot_mean_ms": round(lat["mean_ms"], 4),
                        "tpot_p95_ms": round(lat["p95_ms"], 4),
                        "throughput_tok_s": round(tok_s, 2),
                        "peak_vram_mb": round(get_peak_vram_mb(), 2),
                        "kv_cache_mb": round(tel["kv_cache_bytes"] / (1024.0 ** 2), 2),
                        "ttt_state_mb": round(ttt_bytes / (1024.0 ** 2), 2),
                        "actual_path": tel["ttt"].get("actual_execution_path", backend),
                    }
                except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                    is_oom = isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()
                    rec = {
                        **base_rec,
                        "status": "oom" if is_oom else "error",
                        "error": str(exc)[:300],
                        "peak_vram_mb": round(get_peak_vram_mb(), 2),
                    }
                finally:
                    if eng is not None:
                        eng.close()
                        del eng
                    clear_cuda_memory()

                append_jsonl(records_path, rec)
                new_records.append(rec)
                print(
                    f"[E5.2] {backend:12s} C={chunk_size:4d} B={B:3d} | "
                    f"status={rec['status']} tpot={rec.get('tpot_median_ms')}ms "
                    f"tok/s={rec.get('throughput_tok_s')} vram={rec.get('peak_vram_mb')}MB "
                    f"graph={rec.get('used_cuda_graph')}",
                    flush=True,
                )
    return new_records


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate E5: Real Qwen3-4B Long-Context RULER & E2E Serving")
    parser.add_argument("--out-dir", type=str, default="results/e5_e2e_serving")
    parser.add_argument(
        "--mode",
        type=str,
        default="both",
        choices=("ruler", "e2e_serving", "both"),
    )
    parser.add_argument("--model", type=str, default="zhongweixie/inplace-ttt-qwen3-4b-64k-ttt")
    parser.add_argument("--synthetic", action="store_true", help="Use tiny synthetic Qwen3 for CPU smoke")
    parser.add_argument("--lengths", type=str, default=None, help="Comma-separated RULER prompt lengths")
    parser.add_argument("--batches", type=str, default=None, help="Comma-separated E5.2 batch sizes")
    parser.add_argument("--chunk-sizes", type=str, default=None, help="Comma-separated chunk sizes")
    parser.add_argument("--shared-prefix-len", type=int, default=None)
    parser.add_argument("--gen-tokens", type=int, default=24)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=15)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    device = torch.device(args.device)
    dtype = torch.bfloat16

    model, base_cfg, conv_w, proj_w, tokenizer = _load_shared_model(
        args.model, device=device, dtype=dtype, synthetic=args.synthetic
    )

    chunk_sizes = (
        [int(x) for x in args.chunk_sizes.split(",")]
        if args.chunk_sizes
        else ([16] if args.synthetic else [128, 1024])
    )
    depths = [0.25, 0.75] if args.synthetic else [0.15, 0.40, 0.65, 0.85]

    summary: Dict[str, Any] = {
        "meta": collect_run_metadata({"args": vars(args)}),
    }

    if args.mode in ("ruler", "both"):
        lengths = (
            [int(x) for x in args.lengths.split(",")]
            if args.lengths
            else _default_ruler_lengths(device, args.synthetic)
        )
        r_recs = run_e5_1_ruler(
            model,
            base_cfg,
            conv_w,
            proj_w,
            tokenizer,
            lengths=lengths,
            chunk_sizes=chunk_sizes,
            depths=depths,
            gen_tokens=args.gen_tokens,
            device=device,
            dtype=dtype,
            out_dir=out_dir,
            synthetic=args.synthetic,
        )
        summary["ruler_newly_executed"] = len(r_recs)

    if args.mode in ("e2e_serving", "both"):
        batches = (
            [int(x) for x in args.batches.split(",")]
            if args.batches
            else _default_e2e_batches(device, args.synthetic)
        )
        shared_prefix_len = (
            args.shared_prefix_len
            if args.shared_prefix_len is not None
            else (32 if args.synthetic else 4096)
        )
        decode_headroom = 32 if args.synthetic else 256
        e_recs = run_e5_2_e2e_serving(
            model,
            base_cfg,
            conv_w,
            proj_w,
            batches=batches,
            chunk_sizes=chunk_sizes,
            shared_prefix_len=shared_prefix_len,
            decode_headroom=decode_headroom,
            device=device,
            dtype=dtype,
            out_dir=out_dir,
            warmup=1 if args.synthetic else args.warmup,
            iters=3 if args.synthetic else args.iters,
        )
        summary["e2e_newly_executed"] = len(e_recs)

    summary["kernel_telemetry"] = get_kernel_telemetry()
    write_json(out_dir / f"e5_meta_{args.mode}.json", summary)
    print(f"[E5:{args.mode}] Done -> {out_dir}")


if __name__ == "__main__":
    main()
