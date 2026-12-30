"""Round 3 independent adversarial tests for serving (`w5` warmup isolation,
shared-prefix auto-promotion, chunked suffix prefill, async promotion,
zombie-parent guard, `r3_online_traces.py`), benchmarks (`paired_bootstrap_ci`,
`exact_mcnemar_pvalue`, resume key isolation, `evaluate_select_stoploss`),
and `run_r3_all.py` dry-run plans + CLI flag compatibility across all 9 waves × 4 profiles.
"""

from __future__ import annotations

import importlib.util
import json
import math
import pathlib
import subprocess
import sys
from typing import Any, List, Set

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from dualpage import (
    ContinuousBatchingDriver,
    DualPageConfig,
    Qwen3DualPageEngine,
    RequestSpec,
)

ROOT_DP = pathlib.Path(__file__).resolve().parents[1]
EXP_DIR = ROOT_DP / "experiments"


def _load_exp(name: str, filename: str) -> Any:
    if str(EXP_DIR) not in sys.path:
        sys.path.insert(0, str(EXP_DIR))
    spec = importlib.util.spec_from_file_location(name, EXP_DIR / filename)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_tiny_qwen3_engine(
    *,
    backend: str = "dualpage",
    promotion_policy: str = "always_dual",
    chunk_size: int = 8,
    phys_page_size: int = 4,
    max_batch_size: int = 12,
    max_kv_len: int = 160,
    max_prefix_len: int = 64,
    max_suffix_len: int = 96,
    ttt_decay_gamma: float = 1.0,
    seed: int = 7,
) -> Qwen3DualPageEngine:
    torch.manual_seed(seed)
    qcfg = Qwen3Config(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
    )
    model = Qwen3ForCausalLM(qcfg).float().eval()
    cfg = DualPageConfig.tiny_test(
        d_model=32,
        d_ff=64,
        num_hidden_layers=2,
        ttt_layers=(0, 1),
        chunk_size=chunk_size,
        physical_page_size=phys_page_size,
        ttt_lr=0.2,
        track="T1",
        ttt_conv=True,
        ttt_proj=True,
        max_batch_size=max_batch_size,
        page_pool_size=128,
        max_pages_per_request=32,
        anchor_pool_size=16,
        promotion_policy=promotion_policy,
        dtype="float32",
        ttt_decay_gamma=ttt_decay_gamma,
    )
    cfg.num_attention_heads = 4
    cfg.num_key_value_heads = 2
    cfg.head_dim = 8
    conv_w = [torch.randn((32, 1, 5)) * 0.15 for _ in range(2)]
    proj_w = [torch.randn((32, 32)) * 0.15 for _ in range(2)]
    eng = Qwen3DualPageEngine(
        model, cfg, conv_w_layers=conv_w, proj_w_layers=proj_w,
        backend=backend, max_kv_len=max_kv_len, device=torch.device("cpu"), dtype=torch.float32,
    )
    eng.register_shared_prefix_cache(max_suffix_len=max_suffix_len)
    return eng


# ---------------------------------------------------------------------------
# 1. w5 Per-Baseline Warmup Isolation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend,policy", [("dualpage", "cost_aware"), ("dualpage", "fixed_k"), ("cow_pllm_fp32", "always_primal")])
def test_w5_warmup_isolation_zero_counter_and_slot_leak(backend: str, policy: str) -> None:
    m3 = _load_exp("r3_m3_mod", "run_m3_continuous_serving.py")
    eng = _make_tiny_qwen3_engine(backend=backend, promotion_policy=policy)
    free_before = (
        len(eng.ttt_backend._free_slots)
        if hasattr(eng.ttt_backend, "_free_slots")
        else None
    )
    pages_before = (
        eng.ttt_backend.page_pool.num_free_pages
        if backend == "dualpage"
        else None
    )

    ok = m3._warmup_engine_for_serving(
        eng, prefix_len=16, chunk_size=8, max_conc=4, max_suffix_len=96, device=torch.device("cpu")
    )
    assert ok is True
    assert eng.shared_kv_cache is not None
    assert len(eng.shared_kv_cache.prefix_k) == 0
    assert len(eng.shared_kv_cache.prefix_v) == 0
    assert len(eng.shared_kv_cache.prefix_len_map) == 0

    if backend == "dualpage":
        tb = eng.ttt_backend
        assert all(v == 0 for v in tb._round0.values())
        assert all(v == 0 for v in tb._round1plus.values())
        assert len(tb._free_slots) == free_before
        assert tb.page_pool.num_free_pages == pages_before
    else:
        tb = eng.ttt_backend
        assert len(tb._free_slots) == free_before
        assert getattr(tb, "_cow_copies", 0) == 0
        assert getattr(tb, "_shared_anchor_reads", 0) == 0
        assert getattr(tb, "_rollback_snapshots", 0) == 0
        pidx = getattr(tb, "_prefix_index", {})
        assert not any(k != () for k in pidx), f"Warmup prefix leaked in _prefix_index: {pidx}"


# ---------------------------------------------------------------------------
# 2. Shared-Prefix Auto-Promotion, Chunked Suffix Prefill, Async Promo, Zombie Guard
# ---------------------------------------------------------------------------


def test_shared_prefix_auto_promotion_respects_flags_and_thresholds() -> None:
    p_key = ("doc", 1)
    p_ids = list(range(10, 34))  # len=24
    specs = [
        RequestSpec(req_id=0, arrival_step=0, prompt_ids=p_ids + [100, 101, 102], max_new_tokens=4, prefix_key=p_key),
        RequestSpec(req_id=1, arrival_step=0, prompt_ids=p_ids + [103, 104, 105], max_new_tokens=4, prefix_key=p_key),
    ]

    # Pure always_dual with auto_promote_shared_prefix=False -> 0 auto promotions
    eng_raw = _make_tiny_qwen3_engine(promotion_policy="always_dual")
    drv_raw = ContinuousBatchingDriver(
        eng_raw, default_prefix_ids={p_key: p_ids}, auto_promote_shared_prefix=False
    )
    res_raw = drv_raw.run(specs)
    assert res_raw["auto_promoted_prefixes"] == 0

    # With auto_promote_shared_prefix=True meeting length & fanout -> 1 auto promotion
    eng_auto = _make_tiny_qwen3_engine(promotion_policy="always_dual")
    drv_auto = ContinuousBatchingDriver(
        eng_auto,
        default_prefix_ids={p_key: p_ids},
        auto_promote_shared_prefix=True,
        auto_promote_min_prefix_len=16,
        auto_promote_min_fanout=2,
    )
    res_auto = drv_auto.run(specs)
    assert res_auto["auto_promoted_prefixes"] == 1

    # Below min_fanout -> 0 auto promotions
    eng_nf = _make_tiny_qwen3_engine(promotion_policy="always_dual")
    drv_nf = ContinuousBatchingDriver(
        eng_nf,
        default_prefix_ids={p_key: p_ids},
        auto_promote_shared_prefix=True,
        auto_promote_min_prefix_len=16,
        auto_promote_min_fanout=3,
    )
    assert drv_nf.run(specs)["auto_promoted_prefixes"] == 0

    # Below min_prefix_len -> 0 auto promotions
    eng_nl = _make_tiny_qwen3_engine(promotion_policy="always_dual")
    drv_nl = ContinuousBatchingDriver(
        eng_nl,
        default_prefix_ids={p_key: p_ids},
        auto_promote_shared_prefix=True,
        auto_promote_min_prefix_len=64,
        auto_promote_min_fanout=2,
    )
    assert drv_nl.run(specs)["auto_promoted_prefixes"] == 0


@pytest.mark.parametrize("backend", ["dualpage", "cow_pllm_fp32", "static_qwen3"])
@pytest.mark.parametrize("splits", [(5, 3, 11), (1, 2, 7, 9), (8, 8, 3)])
def test_chunked_suffix_prefill_exact_equivalence(backend: str, splits: tuple[int, ...]) -> None:
    p_key = ("p", 0)
    p_ids = torch.randint(10, 200, (16,), dtype=torch.long)
    suf_len = sum(splits)
    suf_ids = torch.randint(10, 200, (suf_len,), dtype=torch.long)

    eng_full = _make_tiny_qwen3_engine(backend=backend, seed=19)
    eng_chk = _make_tiny_qwen3_engine(backend=backend, seed=19)
    for e in (eng_full, eng_chk):
        e.attach_shared_prefix(p_key, p_ids, owner_req_id=99, force_materialize_anchor=(backend != "dualpage"))
        e.fork_request(99, 0)

    out_full = eng_full.prefill(suf_ids, req_id=0)
    off = 0
    out_chk = None
    for i, sz in enumerate(splits):
        chunk = suf_ids[off : off + sz]
        off += sz
        out_chk = eng_chk.prefill_suffix_chunk(chunk, req_id=0, is_final_chunk=(i == len(splits) - 1))
    assert out_chk is not None
    torch.testing.assert_close(out_chk, out_full, atol=1e-5, rtol=1e-5)

    # Next 4 decode steps must also agree identically
    for step in range(4):
        tok = torch.tensor([30 + step], dtype=torch.long)
        torch.testing.assert_close(
            eng_chk.decode_step(tok, [0]), eng_full.decode_step(tok, [0]), atol=1e-5, rtol=1e-5
        )


def test_chunked_driver_interleaving_async_promo_parity_and_zombie_parent() -> None:
    # 1) Chunked interleaving in ContinuousBatchingDriver
    p_key = ("k", 1)
    p_ids = list(range(10, 26))
    specs = [
        RequestSpec(req_id=0, arrival_step=0, prompt_ids=p_ids + list(range(30, 50)), max_new_tokens=6, prefix_key=p_key),
        RequestSpec(req_id=1, arrival_step=0, prompt_ids=p_ids + [60, 61, 62], max_new_tokens=4, prefix_key=p_key),
    ]
    eng_c = _make_tiny_qwen3_engine(promotion_policy="cost_aware", seed=23)
    res_c = ContinuousBatchingDriver(
        eng_c,
        default_prefix_ids={p_key: p_ids},
        chunked_suffix_prefill_tokens=6,
        async_promotion=True,
    ).run(specs)
    assert res_c["completed_requests"] == 2
    assert res_c["chunked_prefill_chunks"] > 2

    # 2) Async promotion parity (CPU fallback) + invariant guard + decay fallback
    eng_s = _make_tiny_qwen3_engine(promotion_policy="always_dual", seed=31)
    eng_a = _make_tiny_qwen3_engine(promotion_policy="always_dual", seed=31)
    ids = torch.randint(10, 200, (24,), dtype=torch.long)
    for e in (eng_s, eng_a):
        e.register_request(0)
        e.prefill(ids, req_id=0, force_dual=True)
    eng_s.ttt_backend.promote_to_primal(0)
    pr = eng_a.promote_request_async(0)
    assert pr["promoted"] is True and pr["completed"] is True
    tok = torch.tensor([55], dtype=torch.long)
    torch.testing.assert_close(eng_a.decode_step(tok, [0]), eng_s.decode_step(tok, [0]), atol=1e-5, rtol=1e-5)

    # Decay-TTT falls back cleanly to sync inside promote_request_async
    eng_dec = _make_tiny_qwen3_engine(promotion_policy="always_dual", ttt_decay_gamma=0.85, seed=31)
    eng_dec.register_request(0)
    eng_dec.prefill(ids, req_id=0, force_dual=True)
    pd = eng_dec.promote_request_async(0)
    assert pd["promoted"] is True and pd["async"] is False

    # 3) Zombie-parent guard: parent finishes at step ~2, child arrives at step 6
    eng_z = _make_tiny_qwen3_engine(promotion_policy="always_dual", seed=41)
    free_init = len(eng_z.ttt_backend._free_slots)
    z_specs = [
        RequestSpec(req_id=0, arrival_step=0, prompt_ids=p_ids + [70, 71], max_new_tokens=2, prefix_key=p_key),
        RequestSpec(req_id=1, arrival_step=6, prompt_ids=p_ids + [70, 71, 72], max_new_tokens=3, fork_parent_id=0),
    ]
    res_z = ContinuousBatchingDriver(eng_z, default_prefix_ids={p_key: p_ids}).run(z_specs)
    assert res_z["completed_requests"] == 2
    assert len(eng_z.ttt_backend._free_slots) == free_init


# ---------------------------------------------------------------------------
# 3. r3_online_traces.py Determinism, Burst Waves & Rollback Exactness
# ---------------------------------------------------------------------------


def test_r3_online_traces_determinism_distributions_and_rollback() -> None:
    tr = _load_exp("r3_traces_mod", "r3_online_traces.py")
    for wl in ("trace_sharegpt", "trace_burstgpt", "trace_code_agent"):
        s1, p1, _, _ = tr.build_trace_specs(wl, preset="cpu_smoke", num_reqs=40, chunk_size=16, prefix_len=32, seed=1234)
        s2, p2, _, _ = tr.build_trace_specs(wl, preset="cpu_smoke", num_reqs=40, chunk_size=16, prefix_len=32, seed=1234)
        s3, _, _, _ = tr.build_trace_specs(wl, preset="cpu_smoke", num_reqs=40, chunk_size=16, prefix_len=32, seed=9999)
        assert p1 == p2
        assert [(r.req_id, r.arrival_step, r.prompt_ids, r.max_new_tokens, r.fork_parent_id, r.rollback_at_step, r.rollback_steps) for r in s1] == [
            (r.req_id, r.arrival_step, r.prompt_ids, r.max_new_tokens, r.fork_parent_id, r.rollback_at_step, r.rollback_steps) for r in s2
        ]
        assert [r.prompt_ids for r in s1] != [r.prompt_ids for r in s3]
        assert len(s1) == 40
        if wl == "trace_code_agent":
            by_id = {r.req_id: r for r in s1}
            forks = [r for r in s1 if r.fork_parent_id is not None]
            rollbacks = [r for r in s1 if r.rollback_at_step is not None]
            assert len(forks) > 0 and len(rollbacks) > 0
            for f in forks:
                assert f.fork_parent_id in by_id
                assert by_id[f.fork_parent_id].arrival_step <= f.arrival_step

    # Verify rollback_state_audit exactness on a synthetic trace_code_agent rollback sequence
    eng = _make_tiny_qwen3_engine(promotion_policy="always_dual", seed=51)
    p_ids = torch.randint(10, 200, (16,), dtype=torch.long)
    suf = torch.randint(10, 200, (6,), dtype=torch.long)
    eng.attach_shared_prefix(("repo", 0), p_ids, owner_req_id=99, force_materialize_anchor=False)
    eng.fork_request(99, 0)
    eng.prefill(suf, req_id=0)
    saved_pages = eng.ttt_backend.get_num_committed_pages(0)
    if hasattr(eng.ttt_backend, "snapshot_request"):
        eng.ttt_backend.snapshot_request(0)
    # Run past a chunk boundary, rollback, and compare weights/logits to untouched clone
    eng.fork_request(0, 1)
    if hasattr(eng.ttt_backend, "snapshot_request"):
        eng.ttt_backend.snapshot_request(1)
    for step in range(12):
        eng.decode_step(torch.tensor([40 + step]), [1])
    eng.ttt_backend.rollback_request(1, to_page_count=saved_pages)
    w0 = eng.ttt_backend.get_effective_weight_fp32(0, 0)
    w1 = eng.ttt_backend.get_effective_weight_fp32(1, 0)
    torch.testing.assert_close(w1, w0, atol=1e-6, rtol=1e-6)


# ---------------------------------------------------------------------------
# 4. M1 Stats, Resume Key Isolation, Stop-Loss Decision & run_r3_all.py Flags
# ---------------------------------------------------------------------------


def test_paired_bootstrap_ci_and_exact_mcnemar_analytical() -> None:
    m1 = _load_exp("r3_m1_mod", "run_m1_benchmarks.py")

    # Bootstrap CI analytical cases
    assert m1.paired_bootstrap_ci([], [])["n_pairs"] == 0
    c_res = m1.paired_bootstrap_ci([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], n_boot=500, seed=7)
    assert c_res["ci_low"] == 0.0 and c_res["ci_high"] == 0.0 and c_res["ci_excludes_zero"] is False
    d_res = m1.paired_bootstrap_ci([0.8] * 10, [0.5] * 10, n_boot=500, seed=7)
    assert d_res["mean_diff"] == pytest.approx(0.3)
    assert d_res["ci_low"] == pytest.approx(0.3) and d_res["ci_high"] == pytest.approx(0.3)
    assert d_res["ci_excludes_zero"] is True
    # Determinism
    a = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0]
    b = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0]
    r1 = m1.paired_bootstrap_ci(a, b, n_boot=2000, seed=123)
    r2 = m1.paired_bootstrap_ci(a, b, n_boot=2000, seed=123)
    assert r1 == r2
    with pytest.raises(ValueError):
        m1.paired_bootstrap_ci([1.0], [1.0, 2.0])

    # Exact McNemar two-sided analytical cases
    # b=9, c=1 -> n=10, P(X<=1 or X>=9) = 2*(C(10,0)+C(10,1))/2^10 = 22/1024
    mc1 = m1.exact_mcnemar_pvalue([True] * 9 + [False], [False] * 9 + [True])
    assert mc1["b_a_only"] == 9 and mc1["c_b_only"] == 1 and mc1["n_discordant"] == 10
    assert mc1["p_value"] == pytest.approx(22.0 / 1024.0, abs=1e-9)

    mc0 = m1.exact_mcnemar_pvalue([True, False], [True, False])
    assert mc0["p_value"] == 1.0 and mc0["n_discordant"] == 0

    mc_sym = m1.exact_mcnemar_pvalue([True] * 5 + [False] * 5, [False] * 5 + [True] * 5)
    assert mc_sym["p_value"] == 1.0

    # Overflow/underflow safety for large discordant counts
    mc_big = m1.exact_mcnemar_pvalue([True] * 800 + [False] * 700, [False] * 800 + [True] * 700)
    assert math.isfinite(mc_big["p_value"]) and 0.0 <= mc_big["p_value"] <= 1.0
    mc_ext = m1.exact_mcnemar_pvalue([True] * 1200, [False] * 1200)
    assert math.isfinite(mc_ext["p_value"]) and mc_ext["p_value"] == 0.0


def test_m1_resume_key_isolation_and_stoploss_decision(tmp_path: pathlib.Path) -> None:
    m1 = _load_exp("r3_m1_mod", "run_m1_benchmarks.py")
    r3 = _load_exp("r3_all_mod", "run_r3_all.py")

    rec_file = tmp_path / "keys.jsonl"
    rows = [
        {"status": "ok", "model_kind": "llama3_ttt_ntp", "variant": "dualpage", "doc_len": 8192, "ttt_update_mode": None},
        {"status": "ok", "model_kind": "llama3_ttt_ntp", "variant": "dualpage_ridge", "doc_len": 8192, "ttt_update_mode": "closed_form_ridge"},
    ]
    rec_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    kf = ("model_kind", "variant", "doc_len", "ttt_update_mode")
    done = m1._load_m1_done_keys(rec_file, kf)
    assert ("llama3_ttt_ntp", "dualpage", 8192, "chunk_sgd") in done
    assert ("llama3_ttt_ntp", "dualpage_ridge", 8192, "closed_form_ridge") in done
    assert ("llama3_ttt_ntp", "dualpage", 8192, "closed_form_ridge") not in done
    assert ("llama3_ttt_ntp", "dualpage_ridge", 16384, "closed_form_ridge") not in done

    # Stop-loss TRUE: static=0.80, soft=0.75 (ref=max=0.80!), all hard arms <=0.76 -> drop >=4pp > 3pp
    sl_true_path = tmp_path / "sl_true.jsonl"
    sl_rows = []
    for i in range(20):
        sl_rows.append({"status": "ok", "model_kind": "qwen3_select_ttt", "mode": "ruler13", "prompt_len": 32768, "task": "niah_single_1", "sample_idx": i, "variant": "static", "accuracy": 1.0 if i < 16 else 0.0, "select_top_k": None, "select_hard_threshold": None})
        sl_rows.append({"status": "ok", "model_kind": "qwen3_select_ttt", "mode": "ruler13", "prompt_len": 32768, "task": "niah_single_1", "sample_idx": i, "variant": "dualpage_tau2.0", "accuracy": 1.0 if i < 15 else 0.0, "select_top_k": None, "select_hard_threshold": None})
        sl_rows.append({"status": "ok", "model_kind": "qwen3_select_ttt", "mode": "ruler13", "prompt_len": 32768, "task": "niah_single_1", "sample_idx": i, "variant": "dualpage_tau2.0_k4", "accuracy": 1.0 if i < 15 else 0.0, "select_top_k": 4, "select_hard_threshold": None, "skip_ratio": 0.75})
    sl_true_path.write_text("\n".join(json.dumps(r) for r in sl_rows) + "\n", encoding="utf-8")
    dec_true = r3.evaluate_select_stoploss(sl_true_path, tmp_path / "dec_true.json", n_boot=200)
    assert dec_true["reference_arm"] == "static"
    assert dec_true["SELECT_TTT_STOPLOSS"] is True

    # Stop-loss FALSE: hard k8 matches 0.80 -> 0.0 pp drop <= 3.0 pp
    sl_rows.extend([
        {"status": "ok", "model_kind": "qwen3_select_ttt", "mode": "ruler13", "prompt_len": 32768, "task": "niah_single_1", "sample_idx": i, "variant": "dualpage_tau2.0_k8", "accuracy": 1.0 if i < 16 else 0.0, "select_top_k": 8, "select_hard_threshold": None, "skip_ratio": 0.5}
        for i in range(20)
    ])
    sl_false_path = tmp_path / "sl_false.jsonl"
    sl_false_path.write_text("\n".join(json.dumps(r) for r in sl_rows) + "\n", encoding="utf-8")
    dec_false = r3.evaluate_select_stoploss(sl_false_path, tmp_path / "dec_false.json", n_boot=200)
    assert dec_false["SELECT_TTT_STOPLOSS"] is False
    assert dec_false["recommended_top_k"] == 8


def test_run_r3_all_36_dry_run_plans_and_cli_flag_compatibility(tmp_path: pathlib.Path) -> None:
    r3 = _load_exp("r3_all_mod", "run_r3_all.py")

    # Gather valid CLI flags for every peer script via `--help`
    peer_scripts = [
        "run_m1_benchmarks.py",
        "run_m3_continuous_serving.py",
        "run_m4_multimodel_and_upstream_pllm.py",
        "run_m5_arch_roofline_and_ablations.py",
        "r3_online_traces.py",
        "r3_pllm_head2head.py",
    ]
    valid_flags: dict[str, Set[str]] = {}
    for sc in peer_scripts:
        help_txt = subprocess.check_output(
            [sys.executable, str(EXP_DIR / sc), "--help"], text=True
        )
        flags: Set[str] = set()
        for tok in help_txt.replace(",", " ").replace("[", " ").replace("]", " ").split():
            if tok.startswith("--"):
                flags.add(tok.split("=")[0])
        valid_flags[sc] = flags

    import argparse
    for wave in r3.ALL_WAVES:
        for prof in r3.ALL_PROFILES:
            ns = argparse.Namespace(
                wave=wave,
                gpu_profile=prof,
                max_batch_seconds=440.0,
                out_root=str(tmp_path / f"{wave}_{prof}"),
                select_stoploss=False,
                selected_top_k=None,
                selected_tau=None,
                synthetic=(prof == "cpu_smoke"),
                max_steps_per_batch=None,
                only_step=None,
                skip_step=None,
                select_samples=None,
                tail_samples_per_task=None,
                trace_reqs=None,
                pllm_extra="auto",
                qwen4b_model=r3.DEFAULT_QWEN4B_MODEL,
                llama_model=r3.DEFAULT_LLAMA_MODEL,
                qwen14b_model=r3.DEFAULT_QWEN14B_MODEL,
                pllm_venv="/content/pllm_venv",
                pllm_repo_dir="/content/pLLM_upstream",
                decision_file=None,
                eval_stoploss_only=False,
                seed=2026,
                resume=True,
                device="cpu" if prof == "cpu_smoke" else "cuda",
            )
            steps = r3.build_wave_plan(ns)
            assert len(steps) >= 1, f"Empty plan for {wave}/{prof}"
            for st in steps:
                cmd = st["cmd"]
                for sc, allowed in valid_flags.items():
                    if any(str(tok).endswith(sc) for tok in cmd):
                        for tok in cmd:
                            s = str(tok)
                            if s.startswith("--"):
                                flag = s.split("=")[0]
                                assert flag in allowed, (
                                    f"Flag {flag!r} emitted by run_r3_all ({wave}/{prof}/{st['name']}) "
                                    f"missing from {sc}!"
                                )
            if wave == "w3":
                ns.select_stoploss = True
                sl_steps = r3.build_wave_plan(ns)
                assert any("falsification" in s["name"] for s in sl_steps)
