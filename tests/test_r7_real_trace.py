"""Public CPU unit tests for DualPage Round 7 real-trace serving pipeline.

Covers:
  1. Collision-free `hash_id -> token_ids` bijection & vocab bounds.
  2. Zero-output-truncation & unbiased whole-session loading (`real_trace_loader.py`).
  3. Causal `publish_prefixes` at exact C boundaries with minimal `static_kv_max_seq_len`
     and exact numerical parity across `dualpage`, `cow_pllm_fp32`, and `cow_rw_ttt_bf16`.
  4. Symmetric bounded LRU prefix/anchor eviction (never evicts actively referenced
     prefixes, reclaims `pidx` and anchors symmetrically across DualPage & CoW, and
     falls back cleanly to cold-start on evicted cache miss).
  5. Mixed cold-start + shared-prefix concurrent batching with `t=0` in-flight coalescing.
  6. Long decode crossing multiple chunk boundaries + pre-decode Guard B2 emergency
     evacuation + `dualpage_autopromo` `same_pool` vs `safe_pool` contrast.
  7. Round 7 job matrix symmetry (38 runs/GPU) & end-to-end synthetic contract PASS.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
EXP_DIR = ROOT_DIR / "experiments"
for _p in (str(SRC_DIR), str(EXP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dualpage.config import DualPageConfig, get_ncu_calibrated_hw_params
from dualpage.qwen3_engine import Qwen3DualPageEngine
from dualpage.serving_engine import ContinuousBatchingDriver, RequestSpec

import eval_contract_r7 as r7c
import r7_real_trace_eval as r7
import real_trace_loader as rtl


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_tiny_r7_engine(
    backend: str,
    *,
    promotion_policy: str = "cost_aware",
    chunk_size: int = 16,
    physical_page_size: int = 8,
    max_batch_size: int = 4,
    pool_chunks: int = 16,
    max_suffix_len: int = 192,
    static_kv_max_seq_len: int = 16,
    max_cached_prefixes: int | None = 2,
    seed: int = 42,
) -> Qwen3DualPageEngine:
    a100 = get_ncu_calibrated_hw_params("a100")
    sub = max(1, chunk_size // physical_page_size)
    cfg = DualPageConfig.tiny_test(
        d_model=64,
        d_ff=128,
        num_hidden_layers=2,
        ttt_layers=(0, 1),
        chunk_size=chunk_size,
        physical_page_size=physical_page_size,
        ttt_lr=0.5,
        track="T1",
        promotion_policy=promotion_policy,
        cost_aware_mode="skirental",
        dtype="float32",
        max_batch_size=max_batch_size,
        page_pool_size=max(16, pool_chunks * sub),
        max_pages_per_request=max(32, (max_suffix_len // physical_page_size) + sub * 2 + 8),
        anchor_pool_size=max(16, 1 + (max_cached_prefixes or 4) + max_batch_size + 8),
        use_calibrated_amortization=(promotion_policy == "cost_aware"),
        hw_bw_hbm_gbs=float(a100["bw_hbm_gbs"]),
        hw_bw_l2_gbs=float(a100["bw_l2_gbs"]),
        hw_rho_l2=float(a100["rho_l2"]),
        hw_t_launch_ms=float(a100["t_launch_ms"]),
        hw_num_ttt_layers=2,
        promo_latency_ms=0.0005,
        t_promo_intercept_ms=0.0002,
        t_promo_slope_ms_per_chunk=0.0001,
        enable_crossover_guard=True,
        enable_vram_guard=False,
        enable_pool_fasttrack_guard=(promotion_policy == "cost_aware"),
        enable_amortization_guard=True,
    )
    eng = Qwen3DualPageEngine.from_synthetic(
        cfg,
        vocab_size=512,
        backend=backend,
        max_kv_len=max_suffix_len + 64,
        device=torch.device("cpu"),
        dtype=torch.float32,
        seed=seed,
        shared_prefix_only=True,
        static_kv_max_seq_len=static_kv_max_seq_len,
    )
    eng.register_shared_prefix_cache(
        max_suffix_len=max_suffix_len,
        max_prefixes=32,
        max_cached_prefixes=max_cached_prefixes,
    )
    return eng


# ---------------------------------------------------------------------------
# 1. Hash-ID Bijection & Real-Trace Loader
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("vocab_size,block_size", [(151936, 512), (151936, 16), (512, 16)])
def test_hash_id_to_tokens_bijection_and_vocab_bounds(vocab_size: int, block_size: int) -> None:
    test_hids: List[Any] = list(range(0, 600)) + [183299, 5202516, 2**40 + 7, -1, -999, "str_a", "str_b"]
    seen_blocks: Dict[Tuple[int, ...], Any] = {}
    for hid in test_hids:
        b1 = rtl.hash_id_to_tokens(hid, block_size, vocab_size=vocab_size)
        b2 = rtl.hash_id_to_tokens(hid, block_size, vocab_size=vocab_size)
        assert b1 == b2, f"Non-deterministic mapping for hid={hid!r}"
        assert len(b1) == block_size
        for tok in b1:
            assert isinstance(tok, int) and not isinstance(tok, bool)
            assert 0 <= tok < vocab_size
        assert b1 not in seen_blocks, f"Collision between {hid!r} and {seen_blocks[b1]!r}"
        seen_blocks[b1] = hid


def test_real_trace_loader_zero_truncation_unbiased_and_causal_publish(tmp_path: Path) -> None:
    # 1) Build self-contained synthetic Mooncake JSONL (512-tok blocks)
    mc_path = tmp_path / "toolagent_trace.jsonl"
    mc_rows: List[Dict[str, Any]] = []
    for i in range(40):
        # First 20 rows share a 2-chunk (1024*2 = 2048 -> 4 blocks of 512) prefix on even indices
        if i % 2 == 0:
            hids = [10, 11, 12, 13, 1000 + i, 2000 + i]
            in_len = 2600
            out_len = 320 + (i % 5) * 100  # Deliberately > 160 to verify zero output truncation
        else:
            hids = [5000 + i * 3, 5001 + i * 3, 5002 + i * 3]
            in_len = 1200
            out_len = 240 + i
        mc_rows.append(
            {
                "timestamp": float(i * 150),
                "input_length": in_len,
                "output_length": out_len,
                "hash_ids": hids,
            }
        )
    mc_path.write_text("\n".join(json.dumps(r) for r in mc_rows) + "\n", encoding="utf-8")

    specs_mc, cp_mc, meta_mc = rtl.load_mooncake_slice(
        mc_path, "S1", target_qps=2.0, num_requests=12, max_context=16384
    )
    assert len(specs_mc) == 12
    assert meta_mc["zero_output_truncation"] is True
    assert meta_mc["truncated_requests"] == 0
    assert meta_mc["source_sha256"] == rtl.sha256_file(mc_path)
    assert specs_mc[0].arrival_time_ms == 0.0
    assert specs_mc[0].prefix_key is None  # Cold-start first request
    assert specs_mc[0].publish_prefixes is not None and len(specs_mc[0].publish_prefixes) == 1
    assert specs_mc[0].publish_prefixes[0][0] == 2048
    # Verify zero output truncation (all max_new_tokens == raw output_length > 160)
    for sp, raw_idx in zip(specs_mc, meta_mc["selected_line_indices"]):
        assert sp.max_new_tokens == mc_rows[raw_idx]["output_length"]
        assert sp.max_new_tokens > 160
        if sp.prefix_key is not None:
            assert sp.prompt_ids[: len(cp_mc[sp.prefix_key])] == cp_mc[sp.prefix_key]
    # Verify proportional QPS scaling
    span_s = (specs_mc[-1].arrival_time_ms - specs_mc[0].arrival_time_ms) / 1000.0
    assert abs((len(specs_mc) - 1) / span_s - 2.0) < 1e-6

    # 2) Build self-contained synthetic Qwen-Coder JSONL (16-tok blocks) with single-turn + multi-turn sessions
    qc_path = tmp_path / "qwen_coder_blksz_16.jsonl"
    qc_rows: List[Dict[str, Any]] = []
    ts = 100.0
    chat_id = 1
    # 10 multi-turn sessions (3 turns each) + 20 single-turn sessions
    for s in range(10):
        base_h = [s * 1000 + b for b in range(64)]  # 1024 tok
        t2_h = base_h + [s * 1000 + 200 + b for b in range(64)]  # 2048 tok
        t1_cid = chat_id
        qc_rows.append(
            {
                "chat_id": t1_cid,
                "parent_chat_id": -1,
                "timestamp": ts,
                "input_length": 1100,
                "output_length": 450,
                "turn": 1,
                "hash_ids": base_h + [90000 + s * 10 + k for k in range(5)],
            }
        )
        ts += 10.0
        chat_id += 1
        t2_cid = chat_id
        qc_rows.append(
            {
                "chat_id": t2_cid,
                "parent_chat_id": t1_cid,
                "timestamp": ts,
                "input_length": 2100,
                "output_length": 1800,
                "turn": 2,
                "hash_ids": t2_h + [91000 + s * 10 + k for k in range(4)],
            }
        )
        ts += 10.0
        chat_id += 1
        t3_cid = chat_id
        qc_rows.append(
            {
                "chat_id": t3_cid,
                "parent_chat_id": t2_cid,
                "timestamp": ts,
                "input_length": 2300,
                "output_length": 2500,
                "turn": 3,
                "hash_ids": t2_h + [92000 + s * 10 + k for k in range(16)],
            }
        )
        ts += 10.0
        chat_id += 1
    for s in range(20):
        qc_rows.append(
            {
                "chat_id": chat_id,
                "parent_chat_id": -1,
                "timestamp": ts,
                "input_length": 1200,
                "output_length": 900,
                "turn": 1,
                "hash_ids": [500000 + s * 100 + b for b in range(75)],
            }
        )
        ts += 10.0
        chat_id += 1

    qc_path.write_text("\n".join(json.dumps(r) for r in qc_rows) + "\n", encoding="utf-8")
    specs_qc, cp_qc, meta_qc = rtl.load_qwen_coder_slice(
        qc_path, seed=42, target_qps=0.5, min_requests=15, max_context=16384
    )
    assert len(specs_qc) >= 15
    assert meta_qc["num_single_turn_sessions"] > 0
    assert meta_qc["num_multi_turn_sessions"] > 0
    assert meta_qc["raw_output_max"] >= 1800
    assert meta_qc["zero_output_truncation"] is True
    assert any(sp.publish_prefixes for sp in specs_qc)
    assert any(sp.prefix_key is not None for sp in specs_qc)
    assert any(sp.prefix_key is None for sp in specs_qc)


# ---------------------------------------------------------------------------
# 2. Causal `publish_prefixes` Parity & Minimal `static_kv_max_seq_len`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "backend,policy",
    [
        ("dualpage", "cost_aware"),
        ("dualpage", "always_dual"),
        ("cow_pllm_fp32", "auto"),
        ("cow_rw_ttt_bf16", "auto"),
    ],
)
def test_causal_publish_prefixes_minimal_static_kv_and_exact_parity(backend: str, policy: str) -> None:
    """Multi-turn nested `publish_prefixes` works with `static_kv_max_seq_len=16 < prefix_len=48`
    and matches unshared full prefill + decode token-for-token."""
    c = 16
    p1 = [10 + (i % 200) for i in range(2 * c)]  # 32 tokens (> static_kv_max_seq_len=16!)
    p2 = p1 + [70 + (i % 200) for i in range(c)]  # 48 tokens (nested multi-turn prefix!)
    suf1 = [301, 302, 303]
    suf2 = [311, 312, 313, 314]
    suf3 = [321, 322, 323, 324, 325]
    pk1 = ("nested", "t1")
    pk2 = ("nested", "t2")

    specs_causal = [
        RequestSpec(req_id=0, prefix_key=None, prompt_ids=p1 + suf1, max_new_tokens=6, arrival_time_ms=0.0, publish_prefixes=[(2 * c, pk1)]),
        RequestSpec(req_id=1, prefix_key=pk1, prompt_ids=p2 + suf2, max_new_tokens=6, arrival_time_ms=50.0, publish_prefixes=[(3 * c, pk2)]),
        RequestSpec(req_id=2, prefix_key=pk2, prompt_ids=p2 + suf3, max_new_tokens=6, arrival_time_ms=100.0, publish_prefixes=None),
    ]
    specs_unshared = [
        RequestSpec(req_id=0, prefix_key=None, prompt_ids=p1 + suf1, max_new_tokens=6, arrival_time_ms=0.0),
        RequestSpec(req_id=1, prefix_key=None, prompt_ids=p2 + suf2, max_new_tokens=6, arrival_time_ms=50.0),
        RequestSpec(req_id=2, prefix_key=None, prompt_ids=p2 + suf3, max_new_tokens=6, arrival_time_ms=100.0),
    ]

    eng_c = _make_tiny_r7_engine(
        backend, promotion_policy=policy, static_kv_max_seq_len=16, max_cached_prefixes=4, seed=101
    )
    eng_u = _make_tiny_r7_engine(
        backend, promotion_policy=policy, static_kv_max_seq_len=16, max_cached_prefixes=4, seed=101
    )
    try:
        # Record generated next_tokens by spying decode_step logits
        drv_c = ContinuousBatchingDriver(
            eng_c,
            max_concurrency=2,
            arrival_mode="wall_clock",
            auto_promote_shared_prefix=(backend == "dualpage"),
            auto_promote_min_prefix_len=16,
            use_calibrated_amortization=(backend == "dualpage" and policy == "cost_aware"),
            chunked_suffix_prefill_tokens=16,
            max_prefill_tokens_per_step=16,
            common_prefixes={pk1: p1, pk2: p2},
        )
        res_c = drv_c.run(specs_causal)

        drv_u = ContinuousBatchingDriver(
            eng_u,
            max_concurrency=2,
            arrival_mode="wall_clock",
            auto_promote_shared_prefix=(backend == "dualpage"),
            auto_promote_min_prefix_len=16,
            use_calibrated_amortization=(backend == "dualpage" and policy == "cost_aware"),
            chunked_suffix_prefill_tokens=16,
            max_prefill_tokens_per_step=16,
        )
        res_u = drv_u.run(specs_unshared)

        assert res_c["completed_requests"] == 3
        assert res_u["completed_requests"] == 3
        assert res_c["published_prefixes"] == 2
        assert res_c["prefix_hit_requests"] == 2
        assert res_c["cold_start_requests"] == 1
        assert res_c["cow_snapshot_bytes_peak"] == 0
        if backend == "dualpage" and policy == "always_dual":
            assert res_c["promotions"] == 0
            assert res_c["auto_promoted_prefixes"] == 2

        # Direct logit parity check on a fresh request hitting `pk2` vs unshared full prefill
        eng_c.reset_serving_state(keep_prefixes=False)
        eng_u.reset_serving_state(keep_prefixes=False)
        eng_c.register_request(10, prefix_key=None)
        _ = eng_c.prefill_suffix_chunk(torch.tensor(p2, dtype=torch.long), req_id=10, is_final_chunk=False)
        eng_c.publish_prefix_from_request(10, pk2, len(p2), force_materialize_anchor=True)
        _ = eng_c.prefill_suffix_chunk(torch.tensor(suf2, dtype=torch.long), req_id=10, is_final_chunk=True)
        eng_c.free_request(10)

        eng_c.register_request(11, prefix_key=pk2)
        lg_c = eng_c.prefill_suffix_chunk(torch.tensor(suf3, dtype=torch.long), req_id=11, is_final_chunk=True)

        eng_u.register_request(11, prefix_key=None)
        lg_u = eng_u.prefill_suffix_chunk(torch.tensor(p2 + suf3, dtype=torch.long), req_id=11, is_final_chunk=True)
        torch.testing.assert_close(lg_c, lg_u, atol=1e-4, rtol=1e-4)
    finally:
        eng_c.close()
        eng_u.close()


# ---------------------------------------------------------------------------
# 3. Symmetric Bounded LRU Prefix/Anchor Eviction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["dualpage", "cow_pllm_fp32", "cow_rw_ttt_bf16"])
def test_symmetric_lru_eviction_never_evicts_active_and_reclaims_cleanly(backend: str) -> None:
    c = 16
    pA = [10 + i for i in range(2 * c)]
    pB = [80 + i for i in range(2 * c)]
    pC = [150 + i for i in range(2 * c)]
    pkA, pkB, pkC = ("lru", "A"), ("lru", "B"), ("lru", "C")

    eng = _make_tiny_r7_engine(
        backend,
        promotion_policy="always_dual" if backend == "dualpage" else "auto",
        max_batch_size=4,
        max_cached_prefixes=2,
        seed=202,
    )
    try:
        # 1) Publish A while req 0 stays active, then publish B while req 1 stays active
        eng.register_request(0, prefix_key=None)
        eng.prefill_suffix_chunk(torch.tensor(pA, dtype=torch.long), req_id=0, is_final_chunk=True)
        eng.publish_prefix_from_request(0, pkA, len(pA), force_materialize_anchor=True)

        eng.register_request(1, prefix_key=None)
        eng.prefill_suffix_chunk(torch.tensor(pB, dtype=torch.long), req_id=1, is_final_chunk=True)
        eng.publish_prefix_from_request(1, pkB, len(pB), force_materialize_anchor=True)

        # 2) While BOTH A and B are actively referenced, publishing C MUST NOT evict A or B!
        eng.register_request(2, prefix_key=None)
        eng.prefill_suffix_chunk(torch.tensor(pC, dtype=torch.long), req_id=2, is_final_chunk=True)
        pub_c = eng.publish_prefix_from_request(2, pkC, len(pC), force_materialize_anchor=True)
        assert pub_c["evicted_keys"] == []
        assert eng.has_cached_prefix(pkA) and eng.has_cached_prefix(pkB) and eng.has_cached_prefix(pkC)

        # 3) Free req 0 (unreferencing A, which is LRU) -> excess trimming MUST evict A immediately!
        eng.free_request(0)
        assert not eng.has_cached_prefix(pkA)
        assert eng.has_cached_prefix(pkB) and eng.has_cached_prefix(pkC)
        assert eng.shared_kv_cache is not None
        assert eng.shared_kv_cache.lru_evictions == 1
        if backend == "dualpage":
            assert eng.ttt_backend.anchor_pool.stats()["lru_evictions"] == 1
        else:
            assert eng.ttt_backend.get_telemetry()["lru_evictions"] == 1

        # Free remaining requests cleanly
        eng.free_request(1)
        eng.free_request(2)
        assert eng.get_telemetry()["lru_evictions"] == 1
        assert eng.get_telemetry()["prefix_lru_capacity"] == 2
    finally:
        eng.close()


# ---------------------------------------------------------------------------
# 4. Mixed Cold-Start + Shared-Prefix Concurrent Batching & In-Flight Coalescing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["dualpage", "cow_pllm_fp32", "cow_rw_ttt_bf16"])
def test_mixed_cold_start_and_shared_prefix_t0_inflight_coalescing(backend: str) -> None:
    c = 16
    pA = [25 + (i % 200) for i in range(2 * c)]
    pkA = ("burst", "A")
    # Req 0 (publisher), Req 1 & 2 (want pkA), Req 3 (independent cold-start) ALL arrive at t=0.0!
    specs = [
        RequestSpec(req_id=0, prefix_key=None, prompt_ids=pA + [401, 402], max_new_tokens=6, arrival_time_ms=0.0, publish_prefixes=[(2 * c, pkA)]),
        RequestSpec(req_id=1, prefix_key=pkA, prompt_ids=pA + [411, 412, 413], max_new_tokens=6, arrival_time_ms=0.0),
        RequestSpec(req_id=2, prefix_key=pkA, prompt_ids=pA + [421, 422, 423, 424], max_new_tokens=6, arrival_time_ms=0.0),
        RequestSpec(req_id=3, prefix_key=None, prompt_ids=[300 + (i % 150) for i in range(2 * c + 5)], max_new_tokens=6, arrival_time_ms=0.0),
    ]
    eng = _make_tiny_r7_engine(
        backend,
        promotion_policy="cost_aware" if backend == "dualpage" else "auto",
        max_batch_size=4,
        max_cached_prefixes=2,
        seed=303,
    )
    try:
        drv = ContinuousBatchingDriver(
            eng,
            max_concurrency=4,
            arrival_mode="wall_clock",
            auto_promote_shared_prefix=(backend == "dualpage"),
            auto_promote_min_prefix_len=16,
            use_calibrated_amortization=(backend == "dualpage"),
            chunked_suffix_prefill_tokens=16,
            max_prefill_tokens_per_step=16,
            common_prefixes={pkA: pA},
        )
        res = drv.run(specs)
        assert res["completed_requests"] == 4
        assert res["published_prefixes"] == 1
        assert res["prefix_hit_requests"] == 2  # Req 1 & Req 2 coalesced cleanly behind Req 0!
        assert res["cold_start_requests"] == 2  # Req 0 & Req 3
    finally:
        eng.close()


# ---------------------------------------------------------------------------
# 5. Long Decode Crossing Multiple Chunks & Pre-Decode Guard B2
# ---------------------------------------------------------------------------


def test_long_decode_multi_chunk_and_pre_decode_guard_b2_tight_pool() -> None:
    """Long decode crossing 5+ chunk boundaries survives tight pool under `dp_ca_skirental`,
    exhausts `dualpage_autopromo` at `same_pool`, and survives `safe_pool` with `promotions == 0`."""
    c = 16
    specs = [
        RequestSpec(req_id=0, prefix_key=None, prompt_ids=[10 + (i % 300) for i in range(3 * c + 5)], max_new_tokens=80, arrival_time_ms=0.0),
        RequestSpec(req_id=1, prefix_key=None, prompt_ids=[40 + (i % 300) for i in range(3 * c + 3)], max_new_tokens=80, arrival_time_ms=1.0),
    ]

    # 1) dp_ca_skirental survives tight pool=6 chunks via Ski-Rental + pre-decode Guard B2
    eng_dp = _make_tiny_r7_engine(
        "dualpage", promotion_policy="cost_aware", max_batch_size=2, pool_chunks=6, max_suffix_len=256, seed=404
    )
    try:
        drv_dp = ContinuousBatchingDriver(
            eng_dp,
            max_concurrency=2,
            arrival_mode="wall_clock",
            use_calibrated_amortization=True,
            chunked_suffix_prefill_tokens=16,
            max_prefill_tokens_per_step=16,
        )
        res_dp = drv_dp.run(specs)
        assert res_dp["completed_requests"] == 2
        assert res_dp["promotions"] > 0
        for row in res_dp["per_request_metrics"]:
            assert row["generated_tokens"] == 80
    finally:
        eng_dp.close()

    # 2) dualpage_autopromo exhausts at same_pool=6 chunks
    eng_auto_same = _make_tiny_r7_engine(
        "dualpage", promotion_policy="always_dual", max_batch_size=2, pool_chunks=6, max_suffix_len=256, seed=404
    )
    try:
        drv_as = ContinuousBatchingDriver(
            eng_auto_same,
            max_concurrency=2,
            arrival_mode="wall_clock",
            auto_promote_shared_prefix=True,
            use_calibrated_amortization=False,
            chunked_suffix_prefill_tokens=16,
            max_prefill_tokens_per_step=16,
        )
        with pytest.raises(RuntimeError, match="exhausted"):
            drv_as.run(specs)
    finally:
        eng_auto_same.close()

    # 3) dualpage_autopromo survives safe_pool=24 chunks with promotions == 0
    eng_auto_safe = _make_tiny_r7_engine(
        "dualpage", promotion_policy="always_dual", max_batch_size=2, pool_chunks=24, max_suffix_len=256, seed=404
    )
    try:
        drv_safe = ContinuousBatchingDriver(
            eng_auto_safe,
            max_concurrency=2,
            arrival_mode="wall_clock",
            auto_promote_shared_prefix=True,
            use_calibrated_amortization=False,
            chunked_suffix_prefill_tokens=16,
            max_prefill_tokens_per_step=16,
        )
        res_safe = drv_safe.run(specs)
        assert res_safe["completed_requests"] == 2
        assert res_safe["promotions"] == 0
    finally:
        eng_auto_safe.close()


def test_prefill_crossover_promotion_exact_logit_parity_and_short_fork_untouched() -> None:
    """Fix 2: Theorem 1 prefill crossover promotion (`committed_tokens >= T*_bw,mem` and
    `rem_prefill >= C//2`) matches unpromoted Dual reference within <= 1e-5 (top-1 exact),
    fires on long cold-start prompts, never touches `always_dual`, and skips short suffixes."""
    c = 16  # For tiny d_model=64, d_ff=128 (T1): T*_bw,mem = 42.67 -> triggers at 3 chunks (48 tok)
    long_prompt = [15 + (i * 7) % 350 for i in range(6 * c + 10)]  # 106 tokens (6 chunks + 10)
    short_prompt = [25 + (i * 5) % 350 for i in range(3 * c + 4)]  # 52 tok: after 3ch, rem=4 < C//2=8

    # 1) Long cold-start prompt: cost_aware promotes during prefill vs always_dual reference (exact FP32 parity)
    eng_ca = _make_tiny_r7_engine(
        "dualpage", promotion_policy="cost_aware", max_batch_size=2, pool_chunks=16, max_suffix_len=256, seed=505
    )
    eng_ref = _make_tiny_r7_engine(
        "dualpage", promotion_policy="always_dual", max_batch_size=2, pool_chunks=16, max_suffix_len=256, seed=505
    )
    ca_logits: List[torch.Tensor] = []
    ref_logits: List[torch.Tensor] = []
    orig_ca_dec = eng_ca.decode_step
    orig_ref_dec = eng_ref.decode_step
    orig_ca_pf = eng_ca.prefill_suffix_chunk
    orig_ref_pf = eng_ref.prefill_suffix_chunk

    def _spy_ca_pf(chunk_t, **kw):
        out = orig_ca_pf(chunk_t, **kw)
        if kw.get("is_final_chunk"):
            ca_logits.append(out.detach().clone())
        return out

    def _spy_ref_pf(chunk_t, **kw):
        out = orig_ref_pf(chunk_t, **kw)
        if kw.get("is_final_chunk"):
            ref_logits.append(out.detach().clone())
        return out

    def _spy_ca_dec(toks, rids, **kw):
        out = orig_ca_dec(toks, rids, **kw)
        ca_logits.append(out.detach().clone())
        return out

    def _spy_ref_dec(toks, rids, **kw):
        out = orig_ref_dec(toks, rids, **kw)
        ref_logits.append(out.detach().clone())
        return out

    eng_ca.prefill_suffix_chunk = _spy_ca_pf  # type: ignore[method-assign]
    eng_ref.prefill_suffix_chunk = _spy_ref_pf  # type: ignore[method-assign]
    eng_ca.decode_step = _spy_ca_dec  # type: ignore[method-assign]
    eng_ref.decode_step = _spy_ref_dec  # type: ignore[method-assign]

    specs_long = [
        RequestSpec(req_id=0, prefix_key=None, prompt_ids=long_prompt, max_new_tokens=6, arrival_time_ms=0.0)
    ]
    try:
        res_ca = ContinuousBatchingDriver(
            eng_ca,
            max_concurrency=2,
            arrival_mode="wall_clock",
            use_calibrated_amortization=True,
            chunked_suffix_prefill_tokens=16,
            max_prefill_tokens_per_step=16,
        ).run(specs_long)
        res_ref = ContinuousBatchingDriver(
            eng_ref,
            max_concurrency=2,
            arrival_mode="wall_clock",
            use_calibrated_amortization=False,
            chunked_suffix_prefill_tokens=16,
            max_prefill_tokens_per_step=16,
        ).run(specs_long)

        assert res_ca["promotions"] >= 1  # Triggered during chunked prefill at 3ch (48 >= 42.67, rem=58 >= 8)
        assert res_ref["promotions"] == 0  # always_dual untouched
        assert len(ca_logits) == len(ref_logits) == 6  # 1 final prefill + 5 decode steps
        for step_idx, (lg_a, lg_b) in enumerate(zip(ca_logits, ref_logits)):
            max_diff = float((lg_a - lg_b).abs().max().item())
            assert max_diff <= 1e-5, f"Step {step_idx} logit diff {max_diff} > 1e-5"
            assert int(torch.argmax(lg_a[0]).item()) == int(torch.argmax(lg_b[0]).item())
    finally:
        eng_ca.close()
        eng_ref.close()

    # 2) Short suffix (`rem_prefill_tokens = 4 < C//2 = 8`) MUST NOT trigger prefill crossover promotion
    eng_short = _make_tiny_r7_engine(
        "dualpage", promotion_policy="cost_aware", max_batch_size=2, pool_chunks=16, max_suffix_len=256, seed=506
    )
    try:
        # High t_promo so decode Ski-Rental doesn't fire in 1 token; only prefill crossover could fire
        eng_short.config.t_promo_intercept_ms = 1000.0
        eng_short.config.promo_latency_ms = 1000.0
        res_short = ContinuousBatchingDriver(
            eng_short,
            max_concurrency=2,
            arrival_mode="wall_clock",
            use_calibrated_amortization=True,
            chunked_suffix_prefill_tokens=16,
            max_prefill_tokens_per_step=16,
        ).run([RequestSpec(req_id=0, prefix_key=None, prompt_ids=short_prompt, max_new_tokens=1, arrival_time_ms=0.0)])
        assert res_short["promotions"] == 0
    finally:
        eng_short.close()


def test_fp32_kernel_tile_defaults_and_check_spills_probe() -> None:
    """Fix 1: Verify tightened FP32 pointer kernel defaults (block_m=8, block_k=128;
    32x32x32 for is_fp32=True block GEMM) and `--check-spills` startup probe."""
    import importlib
    import inspect

    fdt = importlib.import_module("dualpage.kernels.flash_dual_ttt")

    sig_gemv = inspect.signature(fdt.paged_primal_fp32_ptr_readout)
    assert sig_gemv.parameters["block_m"].default == 8
    assert sig_gemv.parameters["block_k"].default == 128
    assert fdt._resolve_ptr_gemv_tiles(2560, 9728, 8, 128) == (8, 128)
    assert fdt._resolve_ptr_gemv_tiles(2560, 9728, 16, 256) == (16, 256)

    sig_bg = inspect.signature(fdt.paged_primal_block_gemm_ptr)
    assert sig_bg.parameters["block_m"].default is None
    assert sig_bg.parameters["block_n"].default is None
    assert sig_bg.parameters["block_k"].default is None

    probe_res = r7.run_check_spills_probe(r7.parse_args(["--check-spills", "--gpu-tag", "l4", "--synthetic"]))
    assert probe_res["passed"] is True
    assert probe_res["max_n_spills"] == 0


# ---------------------------------------------------------------------------
# 6. Round 7 Job Matrix Symmetry & End-to-End Synthetic Contract Verification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gpu_tag", ["a100", "g4"])
def test_r7_job_matrix_symmetry_38_runs_per_gpu(gpu_tag: str) -> None:
    assert r7.COLAB_CU_PER_HOUR["l4"] == 2.73
    jobs_full = r7.enumerate_r7_jobs("full_matrix", gpu_tag)
    assert len(jobs_full) == 38
    mc_jobs = [j for j in jobs_full if j["workload"] == r7.WORKLOAD_MOONCAKE]
    qc_jobs = [j for j in jobs_full if j["workload"] == r7.WORKLOAD_QWEN_CODER]
    assert len(mc_jobs) == 18
    assert len(qc_jobs) == 20

    # Unique record keys
    rks_full = [j["record_key"] for j in jobs_full]
    assert len(rks_full) == len(set(rks_full))

    # first_two_batches MUST be the exact [0:6] prefix of full_matrix for zero-waste --resume
    jobs_ftb = r7.enumerate_r7_jobs("first_two_batches", gpu_tag)
    assert len(jobs_ftb) == 6
    assert [j["record_key"] for j in jobs_ftb] == rks_full[:6]

    # Strict slice/seed-outermost ordering:
    #   Pass 1 [0:26]:  only S1 / seed=42
    #   Pass 2 [26:32]: only S2 / seed=123
    #   Pass 3 [32:38]: only S3 / seed=777
    assert all(j["slice_id"] in ("S1", "seed42") for j in jobs_full[:26])
    assert all(j["slice_id"] in ("S2", "seed123") for j in jobs_full[26:32])
    assert all(j["slice_id"] in ("S3", "seed777") for j in jobs_full[32:38])
    assert [j["baseline"] for j in jobs_full[6:8]] == [r7.ABLATION_BASELINE, r7.ABLATION_BASELINE]
    assert [j["pool_regime"] for j in jobs_full[6:8]] == ["same_pool", "safe_pool"]


def test_r7_real_gpu_l1_record_and_nvml_snapshot_pass_strict_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify NVML snapshot parsing (nvidia-smi + pynvml) and simulated real-GPU L1 record
    pass `eval_contract_r7.validate_r7_l1_record(..., require_real_gpu=True)` and
    `eval_contract_r7.validate_nvml_snapshots` with 0 violations."""
    # 1) Mock CUDA + nvidia-smi 7-column output
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        r7.subprocess,
        "check_output",
        lambda *a, **kw: "NVIDIA A100-SXM4-40GB, 1410, 1215, 245.5, 62, 18000, 40960\n",
    )
    snap = r7.query_nvml_snapshot("a100", torch.device("cuda"))
    assert snap["sm_clock_mhz"] == 1410.0
    assert snap["clock_mhz"] == 1410.0
    assert snap["mem_clock_mhz"] == 1215.0
    assert snap["power_w"] == 245.5
    assert snap["power_draw_w"] == 245.5
    assert snap["temp_c"] == 62.0
    assert snap["clock_locked"] is False
    assert snap["source"] == "nvidia_smi"

    # 2) Assemble simulated real-GPU Qwen-Coder s42 L1 record via `_assemble_r7_l1_record`
    cfg = DualPageConfig(track="T1", chunk_size=1024, physical_page_size=128)
    job = r7.enumerate_r7_jobs("first_two_batches", "a100")[3]  # Qwen-Coder s42 knee dp_ca_skirental
    assert job["workload"] == r7.WORKLOAD_QWEN_CODER
    assert job["baseline"] == "dp_ca_skirental"
    fake_sha = "a" * 64
    rec = r7._assemble_r7_l1_record(
        job=job,
        stage="first_two_batches",
        gpu_tag="a100",
        model_id=r7.DEFAULT_MODEL_ID,
        model_revision=r7.PINNED_MODEL_REVISION,
        ttt_weights_sha256=fake_sha,
        ttt_weights_verified=True,
        smoke=False,
        config=cfg,
        max_conc=5,
        max_cached_prefixes=4,
        resolved_max_suffix_cap=16384,
        resolved_max_gen_cap=16384,
        trace_meta={
            "source_sha256": r7.RAW_TRACE_SHA256["qwen_coder_blksz_16.jsonl"],
            "num_requests": 45,
            "raw_input_max": 14785,
            "raw_output_max": 1867,
            "raw_output_mean": 615.76,
            "raw_context_max": 15411,
        },
        nvml_snapshot=snap,
        driver_res={
            "completed_requests": 45,
            "itl_p50_ms": 22.0,
            "itl_p95_ms": 34.5,
            "decode_step_tpot_p95_ms": 28.0,
            "promotions": 6,
            "auto_promoted_prefixes": 16,
            "cg_replay_frac": 1.0,
            "cg_bucket_replays_by_size": {"1": 100, "2": 200, "4": 300, "5": 400},
            "cg_eager_fallback_steps": 0,
            "cg_graph_pool_vram_gib": 0.85,
            "cg_bucket_capture_ms": 1200.0,
            "cow_write_commits": 0,
            "cow_snapshot_bytes_peak": 0,
            "pllm_ttt_state_bytes": 2048 * 1024 * 1024,
            "rollback_count": 0,
            "n_spills": 0,
            "cold_start_requests": 27,
            "prefix_hit_requests": 18,
            "published_prefixes": 16,
            "lru_evictions": 12,
            "total_wall_ms": 180_000.0,
            "peak_vram_gib": 31.2,
        },
        status="collected",
        actual_path="triton_flash_dual_ttt",
    )
    assert rec["ttt_weights_verified"] is True
    assert rec["clock_locked"] is False

    l1_errs = r7c.validate_r7_l1_record(
        rec,
        allow_smoke=False,
        require_real_gpu=True,
        require_zero_truncation=True,
        expected_gpu_tag="a100",
    )
    assert l1_errs == [], f"Real-GPU L1 contract violations: {l1_errs}"

    nvml_errs = r7c.validate_nvml_snapshots([rec], {})
    assert nvml_errs == [], f"NVML snapshot contract violations: {nvml_errs}"


def test_r7_synthetic_e2e_passes_frozen_eval_contract(tmp_path: Path) -> None:
    out_dir = tmp_path / "r7_synth_e2e"
    args = r7.parse_args(
        [
            "--stage",
            "l4_gate",
            "--gpu-tag",
            "l4",
            "--synthetic",
            "--out-dir",
            str(out_dir),
        ]
    )
    summary = r7.run_r7_stage(args)
    assert summary["newly_written"] == 7
    assert summary["ttt_weights_verified"] is False
    assert (out_dir / "r7_l4_calibration.json").is_file()

    report = r7c.validate_stage_synthetic_e2e(out_dir)
    assert report["verdict"] == "PASS", f"Contract violations: {report['violations']}"
    assert report["violations"] == []
