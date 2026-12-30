"""Independent unit & adversarial anti-regression tests for Round 4 Track 2:
- `src/dualpage/serving_engine.py` (tail SLO, fragmentation, MFU)
- `experiments/r4_slo_goodput_and_telemetry.py` (Block 2C)
- `experiments/r4_multifamily_ttt_quality.py` (Block 3B)

Enforces QC rules: no mean-TPOT masking of tail SLO violations,
strict `clean_timing` vs `hw_counter` separation with fail-closed `not_collected`,
real trapezoidal NVML energy integration, accurate 90% SLO Goodput interpolation,
dynamic `Mistral-7B-v0.3-NHS` config inspection, and exact DualPage vs Official TTT parity.
"""

from __future__ import annotations

import gzip
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest
import torch

from dualpage import ContinuousBatchingDriver, DualPageConfig, Qwen3DualPageEngine, RequestSpec
from dualpage.serving_engine import (
    DEFAULT_SLO_TIERS,
    compute_external_frag_ratio,
    compute_joint_slo_metrics,
    compute_mfu,
    compute_per_request_metrics,
    compute_slo_tiers_summary,
    lookup_gpu_peak_bf16_tflops,
    sample_pool_fragmentation,
)
import r4_multifamily_ttt_quality as qual_mod
import r4_slo_goodput_and_telemetry as slo_mod


# ---------------------------------------------------------------------------
# 1. `serving_engine.py`: Tail TPOT, Joint SLO Goodput, Fragmentation & MFU
# ---------------------------------------------------------------------------


class TestServingEngineUpgrade:
    def test_tail_tpot_not_masked_by_mean_tpot_in_joint_slo(self) -> None:
        """Adversarial test: a request with passing mean_tpot (30ms <= 50ms) but a
        severe tail spike (p95_tpot > 50ms) MUST FAIL `joint_slo_attainment_p95/p99`!
        """
        # 18 fast steps (20ms) + 2 spike steps (120ms) -> mean = 30ms, p95 = 120ms, p99 = 120ms
        spiky_steps = [20.0] * 18 + [120.0, 120.0]
        smooth_steps = [25.0] * 20

        req_spiky = compute_per_request_metrics(
            req_id=0,
            ttft_ms=100.0,
            queue_wait_ms=10.0,
            prefill_wait_ms=90.0,
            step_latencies_ms=spiky_steps,
            generated_tokens=20,
            ttft_slo_ms=500.0,
            tpot_slo_ms=50.0,
        )
        req_smooth = compute_per_request_metrics(
            req_id=1,
            ttft_ms=100.0,
            queue_wait_ms=10.0,
            prefill_wait_ms=90.0,
            step_latencies_ms=smooth_steps,
            generated_tokens=20,
            ttft_slo_ms=500.0,
            tpot_slo_ms=50.0,
        )

        assert req_spiky["mean_tpot_ms"] == 30.0
        assert req_spiky["p95_tpot_ms"] > 50.0
        assert req_spiky["slo_pass_mean"] is True
        assert req_spiky["slo_pass_p95"] is False
        assert req_spiky["slo_pass_p99"] is False

        joint = compute_joint_slo_metrics(
            [req_spiky, req_smooth], ttft_slo_ms=500.0, tpot_slo_ms=50.0, total_requests=2, denom_s=1.0
        )
        assert joint["mean_attainment"] == 1.0
        assert joint["joint_slo_attainment_p95"] == 0.5
        assert joint["joint_slo_attainment_p99"] == 0.5
        assert joint["meets_90pct_p95"] is False

        # Under relaxed SLO2 (1000ms, 150ms), both pass
        tiers = compute_slo_tiers_summary(
            [req_spiky, req_smooth],
            slo_tiers={"SLO1": (500.0, 50.0), "SLO2": (1000.0, 150.0)},
            total_requests=2,
            denom_s=1.0,
        )
        assert tiers["SLO1"]["joint_slo_attainment_p95"] == 0.5
        assert tiers["SLO2"]["joint_slo_attainment_p95"] == 1.0
        assert tiers["SLO2"]["meets_90pct_p95"] is True

    def test_mfu_and_gpu_peak_lookup(self) -> None:
        assert lookup_gpu_peak_bf16_tflops("NVIDIA L4") == 121.0
        assert lookup_gpu_peak_bf16_tflops("NVIDIA A100-SXM4-40GB") == 312.0
        assert lookup_gpu_peak_bf16_tflops("NVIDIA H100 80GB HBM3") == 989.5

        mfu = compute_mfu(
            achieved_tok_s=1000.0,
            model_params=4e9,
            seq_len=4096,
            peak_bf16_tflops=121.0,
            num_layers=36,
            d_model=2560,
        )
        # FLOPs/tok = 2*4e9 + 4*36*2560*4096 = 8e9 + 1.50994944e9 = 9.50994944e9
        expected = (1000.0 * (2.0 * 4e9 + 4.0 * 36 * 2560 * 4096) / 1e12) / 121.0
        assert math.isclose(mfu, expected, rel_tol=1e-6)
        assert compute_mfu(0.0, 4e9, 4096, 121.0) == 0.0
        with pytest.raises(ValueError):
            compute_mfu(100.0, 4e9, 4096, 0.0)

    def test_external_frag_ratio_and_driver_end_to_end_backward_compat(self) -> None:
        assert compute_external_frag_ratio([]) == 0.0
        assert compute_external_frag_ratio([0, 1, 2, 3]) == 0.0
        assert math.isclose(compute_external_frag_ratio([0, 2, 4, 6]), 0.75, rel_tol=1e-6)
        assert math.isclose(compute_external_frag_ratio([0, 1, 5, 6]), 0.5, rel_tol=1e-6)

        cfg = DualPageConfig.tiny_test(
            d_model=64,
            d_ff=128,
            num_hidden_layers=2,
            ttt_layers=(0,),
            chunk_size=16,
            max_batch_size=8,
            page_pool_size=64,
            max_pages_per_request=16,
        )
        eng = Qwen3DualPageEngine.from_synthetic(
            cfg, vocab_size=256, backend="dualpage", max_kv_len=256, device=torch.device("cpu"), dtype=torch.float32, seed=7
        )
        events_seen: List[str] = []
        driver = ContinuousBatchingDriver(
            eng,
            max_concurrency=4,
            slo_tiers=DEFAULT_SLO_TIERS,
            frag_sample_interval_steps=2,
            step_event_callback=lambda tag, _info: events_seen.append(tag),
        )
        specs = [
            RequestSpec(req_id=0, prompt_ids=[10 + i for i in range(20)], max_new_tokens=6, arrival_step=0),
            RequestSpec(req_id=1, prompt_ids=[20 + i for i in range(20)], max_new_tokens=6, arrival_step=0, rollback_at_step=3, rollback_steps=2),
        ]
        res = driver.run(specs)
        eng.close()

        # Backward-compatible keys preserved
        for k in ("ttft_p50_ms", "ttft_p95_ms", "ttft_p99_ms", "tpot_p50_ms", "tpot_p95_ms", "tpot_p99_ms", "goodput_frac", "goodput_grid", "peak_vram_bytes"):
            assert k in res
        # New keys present & well-formed
        assert len(res["per_request_metrics"]) == 2
        for pm in res["per_request_metrics"]:
            assert {"p50_tpot_ms", "p95_tpot_ms", "p99_tpot_ms", "mean_tpot_ms", "ttft_ms"}.issubset(pm.keys())
        assert "SLO1" in res["slo_tiers"] and "SLO2" in res["slo_tiers"]
        assert 0.0 <= res["joint_slo_attainment_p95"] <= 1.0
        assert res["fragmentation_telemetry"]["sample_count"] >= 1
        assert "prefill_spike" in events_seen
        assert "speculative_rollback" in events_seen


# ---------------------------------------------------------------------------
# 2. `r4_slo_goodput_and_telemetry.py` (Block 2C)
# ---------------------------------------------------------------------------


class TestR4SloGoodputAndTelemetry:
    def test_nvml_energy_integration_and_fail_closed(self) -> None:
        samples = [
            {"elapsed_s": 0.0, "power_w": 50.0, "sm_util_pct": 80.0, "vram_pct": 40.0},
            {"elapsed_s": 1.0, "power_w": 100.0, "sm_util_pct": 95.0, "vram_pct": 50.0},
            {"elapsed_s": 2.0, "power_w": 150.0, "sm_util_pct": 100.0, "vram_pct": 55.0},
        ]
        e = slo_mod.integrate_nvml_energy_j(samples)
        assert e["valid"] is True
        # Trapezoidal: 0.5*(50+100)*1 + 0.5*(100+150)*1 = 75 + 125 = 200 J
        assert math.isclose(e["total_energy_j"], 200.0, rel_tol=1e-6)
        assert math.isclose(slo_mod.compute_joules_per_token(200.0, 400), 0.5, rel_tol=1e-6)
        assert slo_mod.compute_nvml_overhead_ratio(100.0, 102.5) == 1.025
        assert slo_mod.compute_tokens_per_gb_s(200.0, 10.0) == 20.0

        # Fail-closed with < 2 finite power samples
        bad = slo_mod.integrate_nvml_energy_j([{"elapsed_s": 0.0, "power_w": 50.0}])
        assert bad["valid"] is False
        assert bad["total_energy_j"] is None
        assert slo_mod.compute_joules_per_token(None, 400) is None

    def test_trace_families_determinism_cdfs_and_real_file_loader(self, tmp_path: Path) -> None:
        for tr in slo_mod.VALID_TRACES:
            s1, dp1, ms1, src1 = slo_mod.build_r4_trace_specs(
                tr,
                num_reqs=16,
                target_qps=1.0,
                prefix_len=32,
                chunk_size=16,
                max_conc=4,
                max_suffix_cap=64,
                max_gen_cap=32,
                synthetic_tiny=True,
                allow_network=False,
            )
            s2, _, _, _ = slo_mod.build_r4_trace_specs(
                tr,
                num_reqs=16,
                target_qps=1.0,
                prefix_len=32,
                chunk_size=16,
                max_conc=4,
                max_suffix_cap=64,
                max_gen_cap=32,
                synthetic_tiny=True,
                allow_network=False,
            )
            assert [r.arrival_time_ms for r in s1] == [r.arrival_time_ms for r in s2]
            summ = slo_mod.summarize_r4_trace(tr, s1, dp1, 32, target_qps=1.0, trace_source=src1)
            assert summ["num_reqs"] == 16
            assert summ["gen_len_cdf"]["count"] == 16
            if tr == "code_agent":
                assert summ["fork_count"] >= 1
                assert summ["rollback_count"] >= 1
            else:
                assert "calibrated_synthetic_fallback:" in src1

        # Verify real file loader tags `real_file:` cleanly
        sg_file = tmp_path / "sharegpt_sample.jsonl"
        sg_file.write_text(
            "\n".join(json.dumps({"prompt_tokens": 120 + i, "gen_tokens": 40 + i}) for i in range(10)),
            encoding="utf-8",
        )
        specs_r, _, _, src_r = slo_mod.build_r4_trace_specs(
            "sharegpt",
            num_reqs=8,
            target_qps=1.0,
            prefix_len=32,
            chunk_size=16,
            max_conc=4,
            max_suffix_cap=512,
            max_gen_cap=128,
            synthetic_tiny=False,
            trace_file=str(sg_file),
            allow_network=False,
        )
        assert src_r == "real_file:sharegpt_sample.jsonl"
        assert len(specs_r) == 8

    def test_max_qps_at_slo_ignores_hw_pass_and_handles_nonmonotonic_interpolation(self) -> None:
        """Adversarial test:
        1. `compute_max_qps_at_slo` MUST ignore `hw_counter` records.
        2. If attainment has a small variance dip before `max_q` (e.g. 0.95 -> 0.88 -> 0.92 -> 0.70),
           `interpolated_qps_at_threshold` MUST cross AFTER `max_q` (never `< max_qps_discrete`)!
        """
        recs = [
            {"measurement_mode": "clean_timing", "status": "collected", "target_qps": 0.25, "slo_tiers": {"SLO1": {"joint_slo_attainment_p95": 0.95}}},
            {"measurement_mode": "clean_timing", "status": "collected", "target_qps": 0.50, "slo_tiers": {"SLO1": {"joint_slo_attainment_p95": 0.88}}},
            {"measurement_mode": "clean_timing", "status": "collected", "target_qps": 1.00, "slo_tiers": {"SLO1": {"joint_slo_attainment_p95": 0.92}}},
            {"measurement_mode": "clean_timing", "status": "collected", "target_qps": 1.50, "slo_tiers": {"SLO1": {"joint_slo_attainment_p95": 0.70}}},
            # Must be ignored even though it passes at higher QPS!
            {"measurement_mode": "hw_counter", "status": "collected", "target_qps": 5.00, "slo_tiers": {"SLO1": {"joint_slo_attainment_p95": 0.99}}},
        ]
        res = slo_mod.compute_max_qps_at_slo(recs, slo_tier="SLO1", percentile_key="joint_slo_attainment_p95", threshold=0.90)
        assert res["max_qps_discrete"] == 1.0
        # Crossing between (1.00, 0.92) and (1.50, 0.70): 1.0 + (0.02/0.22)*0.5 = 1.0455
        assert res["interpolated_qps_at_threshold"] >= res["max_qps_discrete"], (
            f"interpolated_qps_at_threshold ({res['interpolated_qps_at_threshold']}) < max_qps_discrete ({res['max_qps_discrete']})!"
        )
        assert math.isclose(res["interpolated_qps_at_threshold"], 1.0455, abs_tol=1e-3)

    def test_validate_r4_slo_record_enforces_strict_hw_separation(self) -> None:
        # Clean timing with leaked hardware field -> rejected
        bad_clean = {
            "measurement_mode": "clean_timing",
            "status": "collected",
            "nvml_attached": False,
            "profiler_attached": False,
            "j_per_tok": 0.12,
        }
        assert slo_mod.validate_r4_slo_record(bad_clean)

        # not_collected hw_counter with backfilled power_w_mean -> rejected
        bad_nc = {
            "measurement_mode": "hw_counter",
            "status": "not_collected",
            "error_code": "PYNVML_UNAVAILABLE",
            "power_w_mean": 60.0,
        }
        assert slo_mod.validate_r4_slo_record(bad_nc)

        # collected hw_counter with NO hardware energy/power values -> rejected!
        fake_hw_collected = {
            "measurement_mode": "hw_counter",
            "status": "collected",
            "nvml_attached": False,
            "profiler_attached": False,
            "total_energy_j": None,
            "power_w_mean": None,
        }
        assert slo_mod.validate_r4_slo_record(fake_hw_collected), (
            "validate_r4_slo_record allowed hw_counter status='collected' with null power/energy!"
        )

    def test_cli_synthetic_smoke_and_hw_fail_closed(self, tmp_path: Path) -> None:
        script = Path(slo_mod.__file__).resolve()
        proc = subprocess.run(
            [
                sys.executable,
                str(script),
                "--smoke",
                "--synthetic",
                "--offline-traces",
                "--traces",
                "sharegpt,code_agent",
                "--baselines",
                "dualpage_cost_aware,static_qwen3",
                "--num-reqs",
                "6",
                "--qps-list",
                "1.0",
                "--device",
                "cpu",
                "--dtype",
                "float32",
                "--no-resume",
                "--out-dir",
                str(tmp_path),
            ],
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
        rec_lines = [json.loads(l) for l in (tmp_path / "r4_slo_records.jsonl").read_text().splitlines() if l.strip()]
        assert len(rec_lines) == 8  # 2 traces * 2 baselines * (clean_timing + hw_counter)
        for rec in rec_lines:
            assert slo_mod.validate_r4_slo_record(rec) == []
            if rec["measurement_mode"] == "hw_counter":
                # On CPU without CUDA, NVML MUST fail closed to not_collected
                assert rec["status"] == "not_collected"
                assert rec["j_per_tok"] is None
        assert (tmp_path / "r4_slo_summary.json").is_file()
        assert (tmp_path / "r4_trace_cdf_summaries.json").is_file()
        with gzip.open(tmp_path / "r4_per_request_metrics.jsonl.gz", "rt", encoding="utf-8") as f:
            l2_rows = [json.loads(l) for l in f if l.strip()]
        assert len(l2_rows) >= 4


# ---------------------------------------------------------------------------
# 3. `r4_multifamily_ttt_quality.py` (Block 3B)
# ---------------------------------------------------------------------------


class TestR4MultifamilyTttQuality:
    def test_dynamic_hf_config_inspection_mistral_llama_qwen(self) -> None:
        mistral_hf = {
            "model_type": "mistral",
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "rms_norm_eps": 1e-5,
            "rope_theta": 1_000_000.0,
            "sliding_window": None,
        }
        keys = [
            "model.layers.4.mlp.ttt_proj.weight",
            "model.layers.12.mlp.ttt_proj.weight",
            "model.layers.20.mlp.ttt_proj.weight",
            "model.layers.28.mlp.ttt_proj.weight",
        ]
        disc, has_p, has_c = qual_mod.discover_ttt_layers_from_keys(keys)
        assert disc == (4, 12, 20, 28)
        assert has_p is True and has_c is False

        cfg, insp = qual_mod.infer_nhs_config_from_hf(mistral_hf, checkpoint_keys=keys)
        assert insp["model_family"] == "mistral7b_nhs"
        assert cfg.ttt_layers == (4, 12, 20, 28)
        assert cfg.ttt_inner_opt == "sgd"
        assert math.isclose(cfg.ttt_lr, 0.15, rel_tol=1e-6)
        assert cfg.ttt_conv is False
        assert cfg.ttt_predict_mode == "next"
        assert cfg.ttt_norm_preserve is True

        llama_hf = dict(mistral_hf, model_type="llama", ttt_optimizer="specnorm", ttt_lr=0.3)
        cfg_l, insp_l = qual_mod.infer_nhs_config_from_hf(llama_hf, checkpoint_keys=keys)
        assert insp_l["model_family"] == "llama8b_nhs"
        assert cfg_l.ttt_inner_opt == "specnorm"
        assert math.isclose(cfg_l.ttt_lr, 0.3, rel_tol=1e-6)

    def test_parity_metrics_longbench_scorer_and_scout_stop_loss(self) -> None:
        base = torch.tensor([[1.0, 2.0, 0.5, -1.0]])
        ref = torch.tensor([[1.0, 2.8, 0.2, -1.0]])
        dp = torch.tensor([[1.0, 2.79, 0.21, -1.0]])
        pm = qual_mod.compute_parity_metrics(
            dp, ref, base,
            chunk_nlls_dp=[2.1, 1.9],
            chunk_nlls_ref=[2.101, 1.899],
            chunk_nlls_static=[2.2, 2.1],
        )
        assert pm["max_abs_delta_nll"] < 0.005
        assert pm["delta_cosine"] > 0.999
        assert pm["token_match_rate"] == 1.0
        assert pm["static_minus_dp_nll"] > 0.1

        # LongBench MCQ & extractive scoring
        assert qual_mod.score_longbench_response("Answer: C", "C", task_type="mcq") == (1.0, True, "C")
        assert qual_mod.score_longbench_response("(B) because ...", "A", task_type="mcq") == (0.0, False, "B")
        sc_ex, ok_ex, _ = qual_mod.score_longbench_response("The fault code is ERR-404.", "ERR-404", task_type="extractive")
        assert sc_ex == 1.0 and ok_ex is True

        # Scout stop-loss gate branches
        go = qual_mod.evaluate_scout_stop_loss(
            {"max_abs_delta_nll": 0.002, "delta_cosine": 0.998},
            {"domain_shift_ppl": {"late_chunks_nll_gain_vs_static": 0.05}, "hard_fork_qa": {"dualpage_crosstalk_rate": 0.0}},
        )
        assert go["decision"] == "GO_FULL_RUN" and go["proceed_to_full"] is True

        fail_par = qual_mod.evaluate_scout_stop_loss(
            {"max_abs_delta_nll": 0.25, "delta_cosine": 0.80},
            {"domain_shift_ppl": {"late_chunks_nll_gain_vs_static": 0.10}},
        )
        assert fail_par["decision"] == "STOP_LOSS_PARITY_FAIL" and fail_par["proceed_to_full"] is False

        fail_ct = qual_mod.evaluate_scout_stop_loss(
            {"max_abs_delta_nll": 0.001, "delta_cosine": 0.999},
            {"domain_shift_ppl": {"late_chunks_nll_gain_vs_static": 0.10}, "hard_fork_qa": {"dualpage_crosstalk_rate": 0.25}},
        )
        assert fail_ct["decision"] == "STOP_LOSS_FORK_CROSSTALK" and fail_ct["proceed_to_full"] is False

        fail_sep = qual_mod.evaluate_scout_stop_loss(
            {"max_abs_delta_nll": 0.001, "delta_cosine": 0.999},
            {"domain_shift_ppl": {"late_chunks_nll_gain_vs_static": -0.01}, "longbench_v2": {"ttt_minus_static_acc": 0.0}},
        )
        assert fail_sep["decision"] == "STOP_LOSS_NO_SEPARATION" and fail_sep["proceed_to_full"] is False

    def test_cli_synthetic_mistral_scout_end_to_end_parity_and_zero_crosstalk(self, tmp_path: Path) -> None:
        script = Path(qual_mod.__file__).resolve()
        proc = subprocess.run(
            [
                sys.executable,
                str(script),
                "--scout",
                "--synthetic",
                "--offline-datasets",
                "--model-family",
                "mistral7b_nhs",
                "--device",
                "cpu",
                "--dtype",
                "float32",
                "--no-resume",
                "--out-dir",
                str(tmp_path),
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
        summary = json.loads((tmp_path / "r4_quality_summary.json").read_text())
        gate = json.loads((tmp_path / "r4_scout_gate.json").read_text())
        assert summary["parity_summary"]["max_abs_delta_nll"] < 0.02
        assert summary["parity_summary"]["delta_cosine"] > 0.99
        assert summary["parity_summary"]["token_match_rate"] == 1.0
        assert gate["parity_pass"] is True
        assert summary["benchmark_summaries"]["hard_fork_qa"]["dualpage_crosstalk_rate"] == 0.0
        assert (tmp_path / "r4_quality_records.jsonl").is_file()
        assert (tmp_path / "r4_quality_generations.jsonl.gz").is_file()

    def test_domain_shift_documents_strictly_non_repeating_across_segments(self) -> None:
        docs, src = qual_mod.build_domain_shift_documents(3, min_chars=24000, offline_only=True, seed=2027)
        assert len(docs) == 3
        for d in docs:
            assert d["domain_segments"] == ["prose", "code_repo_part1", "wiki_or_rfc", "code_repo_part2"]
            parts = d["text"].split("### DOMAIN SHIFT ")
            assert len(parts) == 4
            # Strip segment headers and verify no two 400-char windows match verbatim between code_1 & code_2
            c1 = parts[1].split("###\n", 1)[-1].strip()
            c2 = parts[3].split("###\n", 1)[-1].strip()
            assert len(c1) >= 2000 and len(c2) >= 2000
            assert c1[:400] != c2[:400]
            assert c1[:400] not in c2
        # Distinct across documents
        assert docs[0]["text"][-500:] != docs[1]["text"][-500:]

    def test_low_shift_bf16_delta_cosine_guard_and_true_divergence_rejection(self) -> None:
        # Simulate near-zero TTT shift (< 2% rel norm) where BF16 noise gives low delta_cosine
        # even though logits, NLL, and tokens match tightly.
        torch.manual_seed(0)
        base = torch.randn((4, 256)) * 10.0
        ref = base + torch.randn((4, 256)) * 0.05   # ~0.5% relative shift (< 2% BF16 floor)
        dp = base + torch.randn((4, 256)) * 0.05
        pm = qual_mod.compute_parity_metrics(
            dp, ref, base,
            chunk_nlls_dp=[1.500, 1.400],
            chunk_nlls_ref=[1.501, 1.401],
            chunk_nlls_static=[1.502, 1.402],
            tokens_dp=[1, 2, 3, 4],
            tokens_ref=[1, 2, 3, 4],
        )
        assert pm["ttt_shift_rel_norm"] < 0.02
        assert pm["delta_cosine_reliable"] is False
        assert pm["logit_cosine"] >= 0.995

        gate_ok = qual_mod.evaluate_scout_stop_loss(
            pm,
            {"domain_shift_ppl": {"late_chunks_nll_gain_vs_static": 0.02}},
        )
        assert gate_ok["parity_pass"] is True
        assert gate_ok["parity_gate_mode"] == "nll_and_logit_cosine_low_shift_guard"
        assert gate_ok["decision"] == "GO_FULL_RUN"

        # True divergence under low-shift guard (bad NLL or bad token match) MUST still fail!
        bad_pm = dict(pm, max_abs_delta_nll=0.12)
        gate_bad = qual_mod.evaluate_scout_stop_loss(
            bad_pm,
            {"domain_shift_ppl": {"late_chunks_nll_gain_vs_static": 0.02}},
        )
        assert gate_bad["parity_pass"] is False
        assert gate_bad["decision"] == "STOP_LOSS_PARITY_FAIL"

