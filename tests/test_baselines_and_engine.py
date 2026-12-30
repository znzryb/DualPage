"""Baseline fairness/equivalence, Qwen3DualPageEngine E2E, YaRN RoPE, telemetry, and static audits."""

from __future__ import annotations

import ast
import importlib
import inspect
import math
from pathlib import Path

import pytest
import torch

from dualpage import (
    DualPageConfig,
    DualPageStateManager,
    OfficialSequentialTTTReference,
    PLLMFP32Baseline,
    Qwen3DualPageEngine,
    RWTTTBaseline,
    StaticBaseBaseline,
)

fdt_mod = importlib.import_module("dualpage.kernels.flash_dual_ttt")


# ---------------------------------------------------------------------------
# 1. Analytical roofline formulas (DualPageConfig)
# ---------------------------------------------------------------------------


def test_config_roofline_formulas_match_design_ledger() -> None:
    """Verify closed-form T*_bw, gamma_w, and T*_eff match the paper's hardware ledger."""
    cfg_4b = DualPageConfig.qwen3_4b_6layer(chunk_size=128)
    # 2560 * 9728 / (2560 + 9728) = 2026.6667 (BF16), 4053.3333 (FP32)
    assert math.isclose(cfg_4b.t_star_bw(2), 2026.6667, rel_tol=1e-4)
    assert math.isclose(cfg_4b.t_star_bw(4), 4053.3333, rel_tol=1e-4)
    assert math.isclose(cfg_4b.gamma_w(2), 2560.0 / 9728.0, rel_tol=1e-5)
    assert math.isclose(cfg_4b.gamma_w(4), 2560.0 / (2.0 * 9728.0), rel_tol=1e-5)

    # input_embed memory crossover: 6 layers -> 4904.87
    cfg_4b_ie = DualPageConfig.qwen3_4b_6layer(chunk_size=128, ttt_target="input_embed")
    assert math.isclose(cfg_4b_ie.t_star_bw(4, for_memory=True), 4904.87, rel_tol=1e-3)

    # Qwen3-14B 6L: 5120 * 17408 / (5120 + 17408) = 3956.36 (BF16), 7912.73 (FP32)
    cfg_14b = DualPageConfig.qwen3_14b_6layer()
    assert math.isclose(cfg_14b.t_star_bw(2), 3956.36, rel_tol=1e-3)
    assert math.isclose(cfg_14b.t_star_bw(4), 7912.73, rel_tol=1e-3)

    # Theorem 1 monotonicity in B_a
    t_eff_4 = cfg_4b.t_star_eff(4, 4)
    t_eff_32 = cfg_4b.t_star_eff(32, 4)
    assert 0.0 < t_eff_4 < t_eff_32 < cfg_4b.t_star_bw(4)


# ---------------------------------------------------------------------------
# 2. Baseline mathematical equivalence (RW-TTT, pLLM FP32, StaticBase)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("track", ["T1", "T2"])
def test_baselines_exact_equivalence_and_phase_skew(track: str) -> None:
    """PLLMFP32Baseline matches fp32_oracle; RWTTTBaseline matches bf16_official; StaticBase matches W_0."""
    C = 8
    d_model, d_ff = 32, 64
    gen = torch.Generator().manual_seed(700 + (0 if track == "T1" else 1))
    dtype = torch.bfloat16

    cfg = DualPageConfig.tiny_test(
        d_model=d_model,
        d_ff=d_ff,
        num_hidden_layers=4,
        ttt_layers=(0, 2),
        chunk_size=C,
        ttt_lr=1.0,
        track=track,
        clip_norm=1e-5,
        promotion_policy="always_dual",
        dtype="bfloat16",
    )
    w0 = [torch.randn((d_model, d_ff), generator=gen, dtype=dtype) * 0.03 for _ in range(2)]
    cw = [torch.randn((d_model, 1, 5), generator=gen, dtype=dtype) * 0.2 for _ in range(2)]
    pw = [torch.randn((d_model, d_model), generator=gen, dtype=dtype) * (1.0 / d_model ** 0.5) for _ in range(2)]

    dp = DualPageStateManager(cfg, w0, cw, pw, dtype=dtype)
    pllm = PLLMFP32Baseline(cfg, w0, cw, pw, dtype=dtype)
    rw = RWTTTBaseline(cfg, w0, cw, pw, dtype=dtype)
    static = StaticBaseBaseline(cfg, w0, dtype=dtype)
    refs_fp32 = [OfficialSequentialTTTReference(w0[l], cw[l], pw[l], cfg, mode="fp32_oracle") for l in range(2)]
    refs_bf16 = [OfficialSequentialTTTReference(w0[l], cw[l], pw[l], cfg, mode="bf16_official") for l in range(2)]

    # Two requests with DIFFERENT prefill lengths (staggered chunk phases!)
    lengths = {0: C + 2, 1: C + 6}
    for rid, slen in lengths.items():
        for m in (dp, pllm, rw, static):
            m.register_request(rid)
        z_p = [torch.randn((slen, d_ff), generator=gen, dtype=dtype) * 0.3 for _ in range(2)]
        t_p = [torch.randn((slen, d_model), generator=gen, dtype=dtype) * 0.3 for _ in range(2)]
        dp.prefill_chunks(rid, z_p, t_p)
        pllm.prefill_chunks(rid, z_p, t_p)
        rw.prefill_chunks(rid, z_p, t_p)
        st_o = static.prefill_chunks(rid, z_p, t_p)
        for l in range(2):
            refs_fp32[l].forward_sequence(z_p[l], t_p[l], req_id=rid)
            refs_bf16[l].forward_sequence(z_p[l], t_p[l], req_id=rid)
            torch.testing.assert_close(st_o[l], z_p[l] @ w0[l].T, atol=1e-3, rtol=1e-3)

    # Run 2*C + 2 staggered decode steps
    for _ in range(2 * C + 2):
        z_b = [torch.randn((2, d_ff), generator=gen, dtype=dtype) * 0.3 for _ in range(2)]
        t_b = [torch.randn((2, d_model), generator=gen, dtype=dtype) * 0.3 for _ in range(2)]
        o_dp = dp.decode_step([0, 1], z_b, t_b)
        o_pl = pllm.decode_step([0, 1], z_b, t_b)
        o_rw = rw.decode_step([0, 1], z_b, t_b)
        o_st = static.decode_step([0, 1], z_b, t_b)
        for l in range(2):
            o_f32 = refs_fp32[l].decode_batch(z_b[l], t_b[l], [0, 1])
            o_b16 = refs_bf16[l].decode_batch(z_b[l], t_b[l], [0, 1])
            torch.testing.assert_close(o_dp[l].float(), o_f32.float(), atol=3e-2, rtol=3e-2)
            torch.testing.assert_close(o_pl[l].float(), o_f32.float(), atol=3e-2, rtol=3e-2)
            torch.testing.assert_close(o_rw[l].float(), o_b16.float(), atol=3e-2, rtol=3e-2)
            torch.testing.assert_close(o_st[l].float(), (z_b[l] @ w0[l].T).float(), atol=1e-3, rtol=1e-3)

    # Phase split events must be > 0 for RW-TTT because req 0 and req 1 are staggered!
    assert rw.get_telemetry()["phase_split_events"] >= 2
    assert pllm.get_telemetry()["write_commits"] >= 4
    assert dp.get_telemetry()["round1plus"]["zero_flop_commits"] >= 4


def test_pllm_cuda_graph_finish_step_matches_eager_and_skips_non_boundary() -> None:
    """PLLMFP32Baseline.finish_decode_step(in_cuda_graph=True) must:
    - Skip V^T @ Z GEMM and delta writes on non-boundary steps (boundary_commit_in_graph=False)
    - Match eager identically on boundary steps (boundary_commit_in_graph=True) with zero leak to non-boundary slots.
    """
    C = 4
    d_model, d_ff = 32, 64
    gen = torch.Generator().manual_seed(711)
    cfg = DualPageConfig.tiny_test(
        d_model=d_model, d_ff=d_ff, num_hidden_layers=2, ttt_layers=(0,), chunk_size=C, track="T2", dtype="float32"
    )
    w0 = [torch.randn((d_model, d_ff), generator=gen) * 0.05]
    cw = [torch.randn((d_model, 1, 5), generator=gen) * 0.2]
    pw = [torch.randn((d_model, d_model), generator=gen) * 0.1]

    p_eager = PLLMFP32Baseline(cfg, w0, cw, pw, dtype=torch.float32)
    p_graph = PLLMFP32Baseline(cfg, w0, cw, pw, dtype=torch.float32)
    for r in (0, 1):
        p_eager.register_request(r)
        p_graph.register_request(r)
    # Stagger req 1 so req 1 commits at step 1 while req 0 commits at step 3
    p_eager.set_chunk_pos(1, C - 2)
    p_graph.set_chunk_pos(1, C - 2)

    slots_e = torch.tensor([p_eager.get_slot_id(0), p_eager.get_slot_id(1)], dtype=torch.int32)
    slots_g = torch.tensor([p_graph.get_slot_id(0), p_graph.get_slot_id(1)], dtype=torch.int32)

    non_boundary_steps = 0
    boundary_steps = 0
    for _ in range(C + 2):
        zb = torch.randn((2, d_ff), generator=gen)
        tb = torch.randn((2, d_model), generator=gen)
        oe = p_eager.decode_layer_step(0, zb, tb, slots_e)
        og = p_graph.decode_layer_step(0, zb, tb, slots_g)
        torch.testing.assert_close(og, oe, atol=1e-5, rtol=1e-5)

        any_boundary = bool((p_graph.chunk_pos.index_select(0, slots_g.long()) == (C - 1)).any().item())
        if any_boundary:
            boundary_steps += 1
        else:
            non_boundary_steps += 1
        p_eager.finish_decode_step(slots_e, in_cuda_graph=False)
        p_graph.finish_decode_step(
            slots_g, in_cuda_graph=True, boundary_commit_in_graph=any_boundary
        )

    assert non_boundary_steps >= 3 and boundary_steps >= 2
    torch.testing.assert_close(p_graph.delta_pool, p_eager.delta_pool, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 3. End-to-end Qwen3DualPageEngine across ALL backends
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ttt_target", ["hidden_states", "input_embed"])
def test_qwen3_engine_e2e_all_backends_equivalence(ttt_target: str) -> None:
    """Qwen3DualPageEngine: dualpage == pllm_fp32 == official_seq, rw_ttt_bf16 == official_seq_bf16."""
    C = 8
    cfg = DualPageConfig.tiny_test(
        d_model=64,
        d_ff=128,
        num_hidden_layers=4,
        ttt_layers=(0, 2),
        chunk_size=C,
        ttt_target=ttt_target,
        track="T1",
        promotion_policy="always_dual",
        dtype="float32",
    )
    engines = {
        b: Qwen3DualPageEngine.from_synthetic(
            cfg, vocab_size=256, backend=b, max_kv_len=64, device="cpu", dtype=torch.float32, seed=99
        )
        for b in Qwen3DualPageEngine.VALID_BACKENDS
    }
    for eng in engines.values():
        eng.register_request(0)

    # Mid-chunk prefill (C + 3) + cross-boundary decode (C + 4)
    gen = torch.Generator().manual_seed(1234)
    prompt = torch.randint(5, 250, (C + 3,), generator=gen, dtype=torch.long)
    dec_toks = torch.randint(5, 250, (C + 4,), generator=gen, dtype=torch.long)

    pre_logits = {b: eng.prefill(prompt, req_id=0) for b, eng in engines.items()}
    torch.testing.assert_close(pre_logits["dualpage"], pre_logits["official_seq"], atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(pre_logits["pllm_fp32"], pre_logits["official_seq"], atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(pre_logits["rw_ttt_bf16"], pre_logits["official_seq"], atol=1e-3, rtol=1e-3)
    # Static Qwen3 (no TTT updates) MUST differ from TTT backends after chunk 0!
    static_diff = float((pre_logits["static_qwen3"] - pre_logits["official_seq"]).abs().max().item())
    assert static_diff > 1e-3, f"Expected static_qwen3 to diverge from TTT, got diff={static_diff}"

    for t in range(len(dec_toks)):
        tok = dec_toks[t : t + 1]
        step_logits = {b: eng.decode_step(tok, [0]) for b, eng in engines.items()}
        torch.testing.assert_close(step_logits["dualpage"], step_logits["official_seq"], atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(step_logits["pllm_fp32"], step_logits["official_seq"], atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(step_logits["rw_ttt_bf16"], step_logits["official_seq"], atol=1e-3, rtol=1e-3)

    for eng in engines.values():
        eng.close()


# ---------------------------------------------------------------------------
# 4. YaRN 64K RoPE config preservation (INC-003 guard)
# ---------------------------------------------------------------------------


def test_yarn_64k_rope_scaling_preserved_in_engine() -> None:
    """YaRN rope_scaling must produce measurably different cos/sin tables from unscaled RoPE."""
    common = dict(
        d_model=64,
        d_ff=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        ttt_layers=(0,),
        chunk_size=8,
        max_position_embeddings=65536,
        page_pool_size=32,
        anchor_pool_size=4,
        max_batch_size=8,
        max_pages_per_request=8,
        dtype="float32",
    )
    cfg_plain = DualPageConfig(rope_scaling=None, **common)
    cfg_yarn = DualPageConfig(
        rope_scaling={
            "factor": 2.0,
            "original_max_position_embeddings": 32768,
            "rope_type": "yarn",
        },
        **common,
    )

    eng_plain = Qwen3DualPageEngine.from_synthetic(cfg_plain, vocab_size=128, max_kv_len=128, device="cpu", dtype=torch.float32, seed=7)
    eng_yarn = Qwen3DualPageEngine.from_synthetic(cfg_yarn, vocab_size=128, max_kv_len=128, device="cpu", dtype=torch.float32, seed=7)

    cos_diff = float((eng_plain.cos_table - eng_yarn.cos_table).abs().max().item())
    sin_diff = float((eng_plain.sin_table - eng_yarn.sin_table).abs().max().item())
    assert cos_diff > 1e-2 or sin_diff > 1e-2, (
        f"INC-003: YaRN rope_scaling was silently dropped! cos_diff={cos_diff}, sin_diff={sin_diff}"
    )

    # Also verify DualPageConfig.from_hf_config preserves rope_scaling verbatim
    hf_dict = {
        "hidden_size": 2560,
        "intermediate_size": 9728,
        "num_hidden_layers": 36,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "max_position_embeddings": 65536,
        "rope_theta": 1000000.0,
        "rope_scaling": {"factor": 2.0, "original_max_position_embeddings": 32768, "rope_type": "yarn"},
        "ttt_layers": [0, 6, 12, 18, 24, 30],
        "ttt_chunk": 1024,
        "ttt_lr": 3.0,
        "ttt_proj": True,
        "ttt_target": "hidden_states",
    }
    parsed = DualPageConfig.from_hf_config(hf_dict)
    assert parsed.rope_scaling == hf_dict["rope_scaling"]
    assert parsed.ttt_layers == (0, 6, 12, 18, 24, 30)
    assert parsed.chunk_size == 1024

    eng_plain.close()
    eng_yarn.close()


# ---------------------------------------------------------------------------
# 5. Telemetry separation (round0 vs round1plus) & Primal decode counter check
# ---------------------------------------------------------------------------


def test_round0_vs_round1plus_telemetry_strict_separation() -> None:
    """Prefill only touches round0; decode only touches round1plus (INC-002 guard)."""
    C = 8
    cfg = DualPageConfig.tiny_test(d_model=32, d_ff=64, num_hidden_layers=2, ttt_layers=(0,), chunk_size=C, dtype="float32")
    w0 = [torch.randn((32, 64)) * 0.05]
    cw = [torch.randn((32, 1, 5)) * 0.2]
    pw = [torch.randn((32, 32)) * 0.1]
    dp = DualPageStateManager(cfg, w0, cw, pw, dtype=torch.float32)
    dp.register_request(0)

    dp.prefill_chunks(0, [torch.randn((C + 2, 64))], [torch.randn((C + 2, 32))])
    tel0 = dp.get_telemetry()
    assert tel0["round0"]["prefill_calls"] == 1
    assert tel0["round0"]["prefill_tokens"] == C + 2
    assert tel0["round0"]["prefill_chunks"] == 1
    assert tel0["round1plus"]["dual_decode_steps"] == 0
    assert tel0["round1plus"]["zero_flop_commits"] == 0

    for _ in range(C):
        dp.decode_step([0], [torch.randn((1, 64))], [torch.randn((1, 32))])
    tel1 = dp.get_telemetry()
    assert tel1["round0"] == tel0["round0"], "Decode must not mutate round0 counters!"
    assert tel1["round1plus"]["dual_decode_steps"] == C
    assert tel1["round1plus"]["zero_flop_commits"] == 1


# ---------------------------------------------------------------------------
# 6. Zero-sync static AST audit + Triton int32 pointer overflow static audit
# ---------------------------------------------------------------------------


def test_hotpath_zero_host_sync_static_ast_audit() -> None:
    """Statically verify CUDA-Graph hot paths contain ZERO .item(), .cpu(), .tolist() calls."""
    targets = [
        advance_chunk_pointers_fn := fdt_mod.advance_chunk_pointers,
        Qwen3DualPageEngine._decode_forward_core,
        Qwen3DualPageEngine._attention_decode_static,
    ]
    forbidden_attrs = {"item", "tolist", "cpu", "numpy"}
    for fn in targets:
        src = inspect.getsource(fn)
        tree = ast.parse(inspect.cleandoc(src))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert node.func.attr not in forbidden_attrs, (
                    f"Forbidden host-sync call `.{node.func.attr}()` found in hot-path `{fn.__name__}`!"
                )


def test_triton_kernels_int64_pointer_arithmetic_static_audit() -> None:
    """ADVERSARIAL STATIC AUDIT: Verify Triton kernels cast int32 page/slot indices to tl.int64
    before multiplying by large tensor strides!

    Without tl.int64 cast:
    - Qwen3-4B C=1024: phys_page * (1024 * 9728) overflows int32 at phys_page = 216 (default pool_size=256!)
    - Qwen3-4B B=128 pLLM: slot * (2560 * 9728) overflows int32 at slot = 87!
    - Qwen3-14B B=32 pLLM: slot * (5120 * 17408) overflows int32 at slot = 25!
    """
    src_path = Path(fdt_mod.__file__)
    text = src_path.read_text(encoding="utf-8")

    # Verify dangerous int32 multiplications are protected by int64 casts
    tree = ast.parse(text)
    triton_kernels = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_") and node.name.endswith("_kernel"):
            triton_kernels[node.name] = ast.get_source_segment(text, node) or ""

    expected_kernels = {
        "_flash_dual_ttt_split_kernel",
        "_paged_primal_fp32_readout_kernel",
        "_streaming_stage_z_kernel",
        "_streaming_conv1d_stage_y_kernel",
    }
    assert expected_kernels.issubset(set(triton_kernels.keys()))

    overflow_risks = []
    for kname in sorted(expected_kernels):
        ksrc = triton_kernels[kname]
        if "int64" not in ksrc:
            overflow_risks.append(kname)

    assert not overflow_risks, (
        f"P0 TRITON INT32 POINTER OVERFLOW RISK in kernels {overflow_risks}: "
        "int32 `phys_page`/`staging_page`/`slot` multiplied by large strides (up to 89M elements) "
        "will wrap negative in int32 for Qwen3-4B C=1024 (page>=216), Qwen3-4B B=128 (slot>=87), "
        "and Qwen3-14B B=32 (slot>=25). Cast indices to `tl.int64` before stride multiplication!"
    )


# ---------------------------------------------------------------------------
# 7. Experiment script integrity & fairness checks
# ---------------------------------------------------------------------------


def test_e3_phase_skew_big_gpu_aligned_vs_staggered_commit_fairness() -> None:
    """ADVERSARIAL EXPERIMENT AUDIT: In run_e3_skew_rollback.py, num_steps MUST be >= chunk_size
    so aligned mode actually crosses >= 1 chunk boundary (same commit count as staggered mode).
    """
    exp_path = Path(__file__).resolve().parents[1] / "experiments" / "run_e3_skew_rollback.py"
    src = exp_path.read_text(encoding="utf-8")
    # Check big_gpu configs list in run_e3_1_phase_skew
    assert '("qwen3_4b_6layer", 1024, 16, 128)' not in src, (
        "P1 FAIRNESS BUG in run_e3_skew_rollback.py: `('qwen3_4b_6layer', 1024, 16, 128)` runs "
        "num_steps=128 < chunk_size=1024, giving 0 chunk commits in aligned mode vs 2 commits in staggered mode!"
    )


def test_e1_ruler_prompt_does_not_truncate_question_suffix() -> None:
    """ADVERSARIAL EXPERIMENT AUDIT (INC-001): E1.4 RULER prompt construction must NOT slice
    `ids[:prompt_len]` off the end after appending the Question suffix!
    """
    exp_path = Path(__file__).resolve().parents[1] / "experiments" / "run_e1_exactness.py"
    src = exp_path.read_text(encoding="utf-8")
    assert "tokenizer.encode(text, return_tensors=\"pt\")[0][:prompt_len]" not in src, (
        "P0 INC-001 BUG in run_e1_exactness.py: right-truncating `ids[:prompt_len]` after appending "
        "the Question suffix can chop off the Question at the end of the RULER prompt!"
    )


def test_build_ruler_niah_prompt_exact_length_and_intact_question() -> None:
    """Directly exercise build_ruler_niah_prompt (P0-3 fix) with a word-level mock tokenizer."""
    import run_e1_exactness as e1_mod

    class _MockTokenizer:
        bos_token_id = 1

        def __init__(self) -> None:
            self._s2i: dict[str, int] = {"<bos>": 1}
            self._i2s: dict[int, str] = {1: "<bos>"}

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            toks = text.split(" ")
            ids: list[int] = [1] if add_special_tokens else []
            for t in toks:
                if t not in self._s2i:
                    idx = len(self._s2i) + 1
                    self._s2i[t] = idx
                    self._i2s[idx] = t
                ids.append(self._s2i[t])
            return ids

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            parts = [self._i2s[i] for i in ids if not (skip_special_tokens and i == 1)]
            return " ".join(parts)

    tok = _MockTokenizer()
    for target_len in (128, 512, 1024):
        ids = e1_mod.build_ruler_niah_prompt(tok, target_len, "ALPHA-739", "849201")
        assert ids.shape == (target_len,)
        assert int(ids[0].item()) == 1  # single BOS
        assert int((ids == 1).sum().item()) == 1  # no duplicate BOS
        decoded = tok.decode(ids.tolist(), skip_special_tokens=True)
        assert decoded.rstrip().endswith("Answer:")
        assert "ALPHA-739" in decoded and "849201" in decoded

    with pytest.raises(ValueError):
        e1_mod.build_ruler_niah_prompt(tok, 8, "ALPHA-739", "849201")


def test_track_t2_masked_device_clip_staggered_and_zero_sync() -> None:
    """Verify _apply_t2_eta_masked_device has zero host sync and matches eager on staggered batches."""
    src = inspect.getsource(DualPageStateManager._apply_t2_eta_masked_device)
    tree = ast.parse(inspect.cleandoc(src))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            assert node.func.attr not in {"item", "tolist", "cpu", "numpy"}

    C = 4
    d_model, d_ff = 32, 64
    gen = torch.Generator().manual_seed(808)
    cfg = DualPageConfig.tiny_test(
        d_model=d_model, d_ff=d_ff, num_hidden_layers=2, ttt_layers=(0,), chunk_size=C, track="T2", dtype="float32"
    )
    w0 = [torch.randn((d_model, d_ff), generator=gen) * 0.02]
    cw = [torch.randn((d_model, 1, 5), generator=gen) * 0.2]
    pw = [torch.randn((d_model, d_model), generator=gen) * 0.1]

    dp_eager = DualPageStateManager(cfg, w0, cw, pw, dtype=torch.float32)
    dp_graph = DualPageStateManager(cfg, w0, cw, pw, dtype=torch.float32)
    for m in (dp_eager, dp_graph):
        m.register_request(0, reserve_pages=6)
        m.prefill_chunks(0, [torch.randn((C + 2, d_ff), generator=torch.Generator().manual_seed(1))], [torch.randn((C + 2, d_model), generator=torch.Generator().manual_seed(2))])
        # Fork req 0 -> req 1 (shares committed page 0!) and advance req 0 by 1 step so they stagger
        m.fork_request(0, 1, reserve_pages=6)

    # Advance req 0 alone by 1 token so req 0 is at pos=3 (boundary!) while req 1 is at pos=2
    z_one = torch.randn((1, d_ff), generator=gen)
    t_one = torch.randn((1, d_model), generator=gen)
    dp_eager.decode_step([0], [z_one], [t_one])
    dp_graph.decode_step([0], [z_one], [t_one])

    slots_e = torch.tensor([dp_eager.get_slot_id(0), dp_eager.get_slot_id(1)], dtype=torch.int32)
    slots_g = torch.tensor([dp_graph.get_slot_id(0), dp_graph.get_slot_id(1)], dtype=torch.int32)

    for _ in range(C + 1):
        zb = torch.randn((2, d_ff), generator=gen)
        tb = torch.randn((2, d_model), generator=gen)
        oe = dp_eager.decode_layer_step(0, zb, tb, slots_e, single_anchor_id=0)
        og = dp_graph.decode_layer_step(0, zb, tb, slots_g, single_anchor_id=0)
        torch.testing.assert_close(og, oe, atol=1e-5, rtol=1e-5)
        dp_eager.finish_decode_step(slots_e, in_cuda_graph=False)
        dp_graph.finish_decode_step(slots_g, in_cuda_graph=True)

    for r in (0, 1):
        torch.testing.assert_close(
            dp_graph.get_effective_weight_fp32(r, 0),
            dp_eager.get_effective_weight_fp32(r, 0),
            atol=1e-5,
            rtol=1e-5,
        )


def test_primal_vs_dual_decode_steps_and_zero_lag_commits() -> None:
    """Verify P2 telemetry fixes: primal_decode_steps tracks 0-page steps & zero_flop_commits has zero lag."""
    C = 4
    cfg = DualPageConfig.tiny_test(
        d_model=32, d_ff=64, num_hidden_layers=2, ttt_layers=(0,), chunk_size=C, dtype="float32"
    )
    eng = Qwen3DualPageEngine.from_synthetic(cfg, vocab_size=128, backend="dualpage", max_kv_len=32, device="cpu", dtype=torch.float32, seed=5)
    eng.register_request(0)

    # Single-pass prefill of 2 tokens (0 committed pages -> primal mode until first chunk commits!)
    eng.prefill(torch.tensor([10, 11], dtype=torch.long), req_id=0)
    tel_pre = eng.get_telemetry()["ttt"]
    assert tel_pre["round0"]["prefill_calls"] == 1
    assert tel_pre["round0"]["prefill_tokens"] == 2

    # 2 decode steps complete chunk 0 (steps 0 and 1 run with 0 committed pages -> primal_decode_steps == 2)
    eng.decode_step(torch.tensor([12], dtype=torch.long), [0])
    eng.decode_step(torch.tensor([13], dtype=torch.long), [0])
    tel_mid = eng.get_telemetry()["ttt"]
    assert tel_mid["round1plus"]["primal_decode_steps"] == 2
    assert tel_mid["round1plus"]["dual_decode_steps"] == 0
    # Zero 1-step lag: commit on step 1 is counted IMMEDIATELY!
    assert tel_mid["round1plus"]["zero_flop_commits"] == 1

    # Next decode step has 1 committed Dual page -> increments dual_decode_steps!
    eng.decode_step(torch.tensor([14], dtype=torch.long), [0])
    tel_after = eng.get_telemetry()["ttt"]
    assert tel_after["round1plus"]["dual_decode_steps"] == 1
    assert tel_after["round1plus"]["primal_decode_steps"] == 2
    eng.close()


def test_e1_2_anti_swamping_exercises_live_hotpath(tmp_path: Path) -> None:
    """Verify P1-2 fix: run_e1_2_anti_swamping exercises LIVE flash_dual_ttt & decode commits."""
    import run_e1_exactness as e1_mod

    rec = e1_mod.run_e1_2_anti_swamping(torch.device("cpu"), tmp_path)
    assert rec["passed"] is True
    assert rec["live_kernel_evaluated"] is True
    assert rec["n_decode_chunks"] == 4
    assert rec["zero_flop_commits"] == 4
    assert rec["actual_path"] == "pytorch_dual_fallback"
    assert rec["dualpage_amplitude_retention"] >= 0.99
    assert rec["dualpage_vs_oracle_cos"] >= 0.999
    assert rec["official_bf16_swamping_loss_pct"] >= 75.0


@pytest.mark.parametrize("track", ["T1", "T2"])
@pytest.mark.parametrize("n_chunks", [1, 3])
def test_bf16_tensor_core_promotion_exactness_t1_and_t2(track: str, n_chunks: int) -> None:
    """Verify BF16 TC _materialize_chunks_into_anchor matches FP32 oracle in BF16 for T1 & T2."""
    C = 16
    d_model, d_ff = 64, 128
    dtype = torch.bfloat16
    gen = torch.Generator().manual_seed(900 + n_chunks + (0 if track == "T1" else 10))
    cfg = DualPageConfig.tiny_test(
        d_model=d_model,
        d_ff=d_ff,
        num_hidden_layers=2,
        ttt_layers=(0,),
        chunk_size=C,
        ttt_lr=1.0 if track == "T2" else 2.0,
        track=track,
        clip_norm=1e-5,
        promotion_policy="always_dual",
        dtype="bfloat16",
    )
    w0 = [torch.randn((d_model, d_ff), generator=gen, dtype=dtype) * 0.02]
    cw = [torch.randn((d_model, 1, 5), generator=gen, dtype=dtype) * 0.2]
    pw = [torch.randn((d_model, d_model), generator=gen, dtype=dtype) * (1.0 / d_model ** 0.5)]

    ref = OfficialSequentialTTTReference(w0[0], cw[0], pw[0], cfg, mode="fp32_oracle")
    dp = DualPageStateManager(cfg, w0, cw, pw, dtype=dtype)
    dp.register_request(0)

    S = n_chunks * C + 3
    z_seq = torch.randn((S, d_ff), generator=gen, dtype=dtype) * 0.3
    t_seq = torch.randn((S, d_model), generator=gen, dtype=dtype) * 0.3
    ref.forward_sequence(z_seq, t_seq, req_id=0)
    dp.prefill_chunks(0, [z_seq], [t_seq])

    # Promote via upgraded BF16 TC GEMM path!
    aid = dp.promote_to_primal(0)
    assert aid > 0
    if track == "T2":
        assert dp.anchor_pool.get(aid).is_delta_fp32 is True
        delta_dp = dp.get_effective_weight_fp32(0, 0) - w0[0].float()
        delta_or = ref.get_delta_fp32(0)
        z_probe = torch.randn((16, d_ff), generator=gen, dtype=dtype)
        y_dp = z_probe.float() @ delta_dp.T
        y_or = z_probe.float() @ delta_or.T
        ret = float(torch.linalg.norm(y_dp).item()) / max(float(torch.linalg.norm(y_or).item()), 1e-12)
        cos = float(torch.nn.functional.cosine_similarity(y_dp.flatten(), y_or.flatten(), dim=0).item())
        assert ret >= 0.99, f"Track T2 BF16 TC promotion lost amplitude: retention={ret}"
        assert cos >= 0.999, f"Track T2 BF16 TC promotion cosine degraded: cos={cos}"
    else:
        w_dp = dp.get_effective_weight_fp32(0, 0)
        w_or = ref.get_weight(0)
        cos = float(torch.nn.functional.cosine_similarity(w_dp.flatten(), w_or.flatten(), dim=0).item())
        assert cos >= 0.999


def test_e5_ruler_prompt_at_all_depths_and_synthetic_smoke(tmp_path: Path) -> None:
    """Verify build_ruler_niah_prompt_at_depth across 15%/40%/65%/85% and E5 synthetic CPU smoke."""
    import run_e5_e2e_serving as e5_mod

    class _MockTok:
        bos_token_id = 1

        def __init__(self) -> None:
            self._s2i: dict[str, int] = {"<bos>": 1}
            self._i2s: dict[int, str] = {1: "<bos>"}

        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            ids: list[int] = [1] if add_special_tokens else []
            for tok in text.split(" "):
                if tok not in self._s2i:
                    idx = len(self._s2i) + 1
                    self._s2i[tok] = idx
                    self._i2s[idx] = tok
                ids.append(self._s2i[tok])
            return ids

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return " ".join(self._i2s[i] for i in ids if not (skip_special_tokens and i == 1))

    tok = _MockTok()
    needle_positions = []
    for depth in (0.15, 0.40, 0.65, 0.85):
        ids = e5_mod.build_ruler_niah_prompt_at_depth(tok, 512, "ALPHA-739", "849201", depth)
        assert ids.shape == (512,)
        assert int(ids[0].item()) == 1 and int((ids == 1).sum().item()) == 1
        dec = tok.decode(ids.tolist(), skip_special_tokens=True)
        assert dec.rstrip().endswith("Answer:")
        assert "ALPHA-739" in dec and "849201" in dec
        needle_positions.append(dec.index("849201"))
    # Needle position must increase strictly monotonically with depth_frac!
    assert needle_positions == sorted(needle_positions) and needle_positions[0] < needle_positions[-1]

    # Run E5.1 + E5.2 synthetic CPU smoke to verify zero crashes & weight-sharing isolation
    model, base_cfg, cw, pw, _ = e5_mod._load_shared_model("unused", torch.device("cpu"), torch.float32, synthetic=True)
    w0_before = [model.model.layers[l].mlp.down_proj.weight.detach().clone() for l in base_cfg.ttt_layers]

    r_recs = e5_mod.run_e5_1_ruler(
        model, base_cfg, cw, pw, None,
        lengths=[32], chunk_sizes=[16], depths=[0.25], gen_tokens=4,
        device=torch.device("cpu"), dtype=torch.float32, out_dir=tmp_path, synthetic=True,
    )
    assert len(r_recs) == 1
    assert r_recs[0]["status_dualpage"] == "ok" and r_recs[0]["status_pllm"] == "ok"
    assert r_recs[0]["token_match_vs_pllm"] == 1.0

    e_recs = e5_mod.run_e5_2_e2e_serving(
        model, base_cfg, cw, pw,
        batches=[2], chunk_sizes=[16], shared_prefix_len=24, decode_headroom=16,
        device=torch.device("cpu"), dtype=torch.float32, out_dir=tmp_path, warmup=1, iters=2,
    )
    assert len(e_recs) == 4 and all(r["status"] == "ok" for r in e_recs)

    # Verify frozen shared model weights were NEVER mutated by any backend!
    for i, l in enumerate(base_cfg.ttt_layers):
        torch.testing.assert_close(model.model.layers[l].mlp.down_proj.weight, w0_before[i], atol=0.0, rtol=0.0)


def test_capture_snapshot_does_not_fancy_index_full_delta_pool_on_gpu() -> None:
    """ADVERSARIAL P0 AUDIT (INC-004 / INC-012): _snapshot_mutable_state_for_capture must NOT
    fancy-index `delta_pool[:, slots_l]` or `w_pool[:, slots_l]` on GPU, which allocates a full
    duplicate 9.4-37.6 GB GPU copy before moving to CPU and causes false OOMs / eager fallback
    for pLLM & RW-TTT in E5.2 on A100-40GB and G4-95GB!
    """
    src = inspect.getsource(Qwen3DualPageEngine._snapshot_mutable_state_for_capture)
    assert "delta_pool[:, slots_l]" not in src and "w_pool[:, slots_l]" not in src, (
        "P0 VRAM SPIKE BUG in Qwen3DualPageEngine._snapshot_mutable_state_for_capture: "
        "`delta_pool[:, slots_l]` / `w_pool[:, slots_l]` allocates a full 9.4-37.6 GB temporary "
        "GPU copy before .cpu()! Copy per-layer/per-slot directly into CPU buffer (0 GPU temp) "
        "or skip snapshotting dense pools when no slot crosses a chunk boundary during capture."
    )


