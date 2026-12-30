"""Independent unit & adversarial anti-regression tests for Round 4 Track 1:
- `experiments/r4_hw_profiling_and_model.py` (Blocks 2B & 3A)
- `experiments/r4_vllm_static_calibration.py` (Block 2A / G0-1)

Enforces "Hardware-Measured Only" QC rules, real-data parser accuracy
(including real L4 Triton 3.8.0 PC-sampling `.hatchet` schema), zero silent analytic
fallbacks, clean-before-profiled execution ordering, guaranteed `-rgc` clock reset,
and zero silent eager fallback during multi-trial CUDA Graph calibration.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

import pytest

import probe_r4_hw_counters as probe
import r4_hw_profiling_and_model as hw_mod
import r4_vllm_static_calibration as vllm_mod


# ---------------------------------------------------------------------------
# 1. Statistics, Grid Builder & Anchor-Dual Analytical Performance Model
# ---------------------------------------------------------------------------


class TestR4StatisticsAndAnalyticalModel:
    def test_summarize_trials_ci_and_cv(self) -> None:
        s = hw_mod.summarize_trials([10.0, 10.2, 9.8, 10.1, 9.9])
        assert s["n_trials"] == 5
        assert math.isclose(s["median_ms"], 10.0, rel_tol=1e-6)
        assert math.isclose(s["mean_ms"], 10.0, rel_tol=1e-6)
        assert s["ci95_low_ms"] < s["mean_ms"] < s["ci95_high_ms"]
        assert 0.0 < s["cv"] < 0.02

        with pytest.raises(ValueError):
            hw_mod.summarize_trials([])

    def test_build_grid_configs_deduplicates_and_caps_groups(self) -> None:
        cfgs = hw_mod.build_grid_configs(
            batch_sizes=(1, 4, 8),
            context_lens=(4096,),
            group_specs=(1, 4, "B"),
        )
        # B=1: only G=1 (deduped)
        # B=4: G=1, G=4 (deduped)
        # B=8: G=1, G=4, G=8
        assert len(cfgs) == 6
        keys = [(c["batch_size"], c["context_len"], c["num_groups"]) for c in cfgs]
        assert keys == [
            (1, 4096, 1),
            (4, 4096, 1),
            (4, 4096, 4),
            (8, 4096, 1),
            (8, 4096, 4),
            (8, 4096, 8),
        ]
        assert cfgs[-3]["shared_branch_factor"] == 8.0

    def test_fit_anchor_dual_model_achieves_heldout_mape_and_r2_targets(self) -> None:
        true_params = hw_mod.AnchorDualModelParams(
            bw_hbm_gbs=280.0,
            bw_l2_gbs=1100.0,
            rho_l2=0.86,
            t_launch_ms=0.045,
        )
        grid = hw_mod.build_grid_configs(
            batch_sizes=(1, 4, 8, 16, 32),
            context_lens=(4096, 8192, 16384),
            group_specs=(1, 4, "B"),
        )
        points: List[Dict[str, Any]] = []
        for idx, cfg in enumerate(grid):
            pred = hw_mod.predict_dual_point(
                true_params,
                batch_size=cfg["batch_size"],
                context_len=cfg["context_len"],
                num_groups=cfg["num_groups"],
                d_ff=9728,
                d_model=2560,
            )
            # Inject deterministic +-1.5% measurement jitter
            jitter = 1.0 + (0.015 if idx % 2 == 0 else -0.015)
            points.append(
                {
                    **cfg,
                    "d_ff": 9728,
                    "d_model": 2560,
                    "kernel_kind": "dual",
                    "actual_ms": pred["pred_ms"] * jitter,
                }
            )

        calib, heldout = hw_mod.select_calibration_split(points, max_calib=4)
        assert len(calib) == 4
        assert len(heldout) == len(points) - 4

        fitted = hw_mod.fit_anchor_dual_model(calib)
        ev = hw_mod.evaluate_model_accuracy(fitted, heldout)
        assert ev["n_points"] == len(heldout)
        assert ev["meets_mape_target"] is True
        assert ev["meets_r2_target"] is True
        assert ev["mape_pct"] < 5.0
        assert ev["r2"] > 0.99

    def test_hard_sparse_skip_ratio_reduces_predicted_dram_bytes(self) -> None:
        p = hw_mod.AnchorDualModelParams(280.0, 1200.0, 0.85, 0.05)
        d0 = hw_mod.predict_dual_point(p, batch_size=8, context_len=8192, num_groups=8, d_ff=9728, d_model=2560, skip_ratio=0.0)
        d50 = hw_mod.predict_dual_point(p, batch_size=8, context_len=8192, num_groups=8, d_ff=9728, d_model=2560, skip_ratio=0.50)
        d75 = hw_mod.predict_dual_point(p, batch_size=8, context_len=8192, num_groups=8, d_ff=9728, d_model=2560, skip_ratio=0.75)
        assert d50["pred_dram_bytes"] < d0["pred_dram_bytes"] * 0.52
        assert d75["pred_dram_bytes"] < d0["pred_dram_bytes"] * 0.27

    def test_profiling_error_robustness_and_2d_phase_diagram(self) -> None:
        p = hw_mod.AnchorDualModelParams(300.0, 1200.0, 0.85, 0.05)
        paired: List[Dict[str, Any]] = []
        for b, seq_l, g in [(4, 2048, 4), (4, 4096, 4), (4, 16384, 4), (16, 4096, 1), (16, 1024, 16)]:
            d_ms = hw_mod.predict_dual_point(p, batch_size=b, context_len=seq_l, num_groups=g, d_ff=9728, d_model=2560)["pred_ms"]
            p_ms = hw_mod.predict_primal_point(p, batch_size=b, num_groups=g, d_ff=9728, d_model=2560)["pred_ms"]
            paired.append(
                {
                    "batch_size": b,
                    "context_len": seq_l,
                    "num_groups": g,
                    "d_ff": 9728,
                    "d_model": 2560,
                    "dual_actual_ms": d_ms,
                    "primal_actual_ms": p_ms,
                }
            )

        rob = hw_mod.evaluate_profiling_error_robustness(p, paired, perturbations=(-0.20, 0.0, 0.20), n_monte_carlo=10)
        assert rob["n_paired_points"] == 5
        zero_row = next(r for r in rob["perturbation_sweep"] if r["perturbation_pct"] == 0.0)
        assert zero_row["decision_accuracy_pct"] == 100.0
        assert zero_row["mean_tpot_degradation_pct"] == 0.0

        diag = hw_mod.build_2d_phase_diagram(paired, p, vram_budget_gib=24.0, num_ttt_layers=36, d_ff=9728, d_model=2560)
        # Exact analytical crossover for Qwen3-4B: 2 * 2560 * 9728 / (2560 + 9728) = 4053.33
        assert math.isclose(diag["analytic_crossover_context_len"], 4053.33, abs_tol=0.05)
        # L=2048 -> All-Dual; L=16384 unshared (B=4,G=4) -> honest All-Primal negative speedup;
        # B=16,G=16,L=1024 -> Dual=13.5 GiB <= 24 GiB while Primal=53.5 GiB > 24 GiB -> Dual-Only-VRAM-Feasible!
        regimes = {(c["batch_size"], c["context_len"], c["num_groups"]): c for c in diag["cells"]}
        assert regimes[(4, 2048, 4)]["empirical_regime"] == "All-Dual"
        assert regimes[(4, 16384, 4)]["empirical_regime"] == "All-Primal"
        assert regimes[(4, 16384, 4)]["negative_speedup_for_dual"] is True
        assert regimes[(16, 1024, 16)]["empirical_regime"] == "Dual-Only-VRAM-Feasible"


# ---------------------------------------------------------------------------
# 2. Stencil Table 2 Anti-Fallback, Ladder, Proton Stalls & Clock Lock Reset
# ---------------------------------------------------------------------------


class TestR4HwProfilingQcAndParsers:
    def test_stencil_table2_never_backfills_not_collected_ncu_records(self) -> None:
        params = hw_mod.AnchorDualModelParams(280.0, 1200.0, 0.85, 0.05)
        pred = hw_mod.predict_dual_point(params, batch_size=4, context_len=4096, num_groups=4, d_ff=9728, d_model=2560)

        collected_rec = probe.build_probe_record(
            probe_name="ncu_unshared_B4_L4096_G4",
            measurement_mode=probe.MEASUREMENT_MODE_HW_COUNTER,
            status=probe.STATUS_COLLECTED,
            metrics={
                "dram__bytes.sum": pred["pred_dram_bytes"] * 1.05,
                "lts__t_sector_hit_rate.pct": 14.92,
                "sm__warps_active.avg.pct_of_peak_sustained_active": 36.60,
            },
            details={"kernel_kind": "dual", "batch_size": 4, "context_len": 4096, "num_groups": 4, "d_ff": 9728, "d_model": 2560},
        )
        blocked_rec = probe.build_probe_record(
            probe_name="ncu_shared_B4_L4096_G1",
            measurement_mode=probe.MEASUREMENT_MODE_HW_COUNTER,
            status=probe.STATUS_NOT_COLLECTED,
            metrics={"dram__bytes.sum": None, "lts__t_sector_hit_rate.pct": None},
            error_code="ERR_NVGPUCTRPERM",
            raw_stderr_snippet="ERR_NVGPUCTRPERM",
            details={"kernel_kind": "dual", "batch_size": 4, "context_len": 4096, "num_groups": 1, "d_ff": 9728, "d_model": 2560},
        )

        tbl = hw_mod.build_stencil_table2_error_comparison([collected_rec, blocked_rec], params)
        assert tbl["n_total_points"] == 2
        assert tbl["n_collected_points"] == 1
        assert tbl["mean_dram_mape_pct"] is not None and tbl["mean_dram_mape_pct"] < 5.0
        blocked_row = next(r for r in tbl["rows"] if r["probe_name"] == "ncu_shared_B4_L4096_G1")
        assert blocked_row["status"] == probe.STATUS_NOT_COLLECTED
        assert blocked_row["measured_dram_bytes"] is None
        assert blocked_row["dram_rel_err_pct"] is None
        assert blocked_row["measured_l2_hit_pct"] is None

    def test_optimization_ladder_summary_order_and_speedups(self) -> None:
        recs = [
            probe.build_probe_record(
                probe_name="ladder_stage2",
                measurement_mode=probe.MEASUREMENT_MODE_CLEAN_TIMING,
                status=probe.STATUS_COLLECTED,
                metrics={"median_ms": 2.0, "cv": 0.01},
                details={"profiler_attached": False, "stage_idx": 2},
            ),
            probe.build_probe_record(
                probe_name="ladder_stage0",
                measurement_mode=probe.MEASUREMENT_MODE_CLEAN_TIMING,
                status=probe.STATUS_COLLECTED,
                metrics={"median_ms": 20.0, "cv": 0.02},
                details={"profiler_attached": False, "stage_idx": 0},
            ),
            probe.build_probe_record(
                probe_name="ladder_stage1",
                measurement_mode=probe.MEASUREMENT_MODE_CLEAN_TIMING,
                status=probe.STATUS_COLLECTED,
                metrics={"median_ms": 5.0, "cv": 0.01},
                details={"profiler_attached": False, "stage_idx": 1},
            ),
        ]
        lad = hw_mod.summarize_optimization_ladder(recs)
        assert [s["stage_idx"] for s in lad["stages"]] == [0, 1, 2]
        assert lad["stages"][1]["speedup_vs_stage0"] == 4.0
        assert lad["stages"][2]["speedup_vs_prev"] == 2.5
        assert lad["total_speedup_vs_stage0"] == 10.0

    def test_extract_proton_stall_breakdown_real_triton_38_hatchet_no_double_count(self) -> None:
        """Adversarial real-L4 regression test: Triton 3.8.0 Proton PC sampling emits
        BOTH aggregate `num_stalled_samples` AND per-reason `stalled_*` metrics.
        `extract_proton_stall_breakdown` MUST exclude `num_stalled_samples` so it
        does NOT double-count stalls or report `dominant_stall == 'num_stalled_samples'`.
        """
        real_l4_hatchet = [
            {
                "frame": {"name": "ROOT"},
                "metrics": {},
                "children": [
                    {
                        "frame": {"name": "_flash_dual_ttt_split_kernel"},
                        "metrics": {
                            "count": 10.0,
                            "device_id": 0.0,
                            "num_samples": 3274207.0,
                            "num_stalled_samples": 1694032.0,
                            "stalled_barrier": 249152.0,
                            "stalled_long_scoreboard": 1363115.0,
                            "stalled_short_scoreboard": 26930.0,
                            "stalled_selected": 25844.0,
                            "stalled_wait": 24732.0,
                            "stalled_math_pipe_throttle": 1227.0,
                            "stalled_dispatch_stall": 1031.0,
                            "stalled_no_instruction": 747.0,
                            "stalled_mio_throttle": 463.0,
                            "stalled_branch_resolving": 399.0,
                            "stalled_imc_miss": 377.0,
                            "stalled_misc": 10.0,
                            "stalled_drain": 5.0,
                            "time (ns)": 14846809.0,
                        },
                        "children": [],
                    }
                ],
            }
        ]
        bd = hw_mod.extract_proton_stall_breakdown(real_l4_hatchet)
        assert bd["valid"] is True
        assert "num_stalled_samples" not in bd["stall_counts"], (
            "Aggregate `num_stalled_samples` was falsely included in per-cause stall breakdown!"
        )
        assert math.isclose(bd["total_stalled_samples"], 1_694_032.0, rel_tol=1e-6)
        assert bd["dominant_stall"] == "stalled_long_scoreboard"
        assert math.isclose(bd["dominant_stall_pct"], 80.466, abs_tol=0.1)

    def test_gpu_clock_lock_guarantees_rgc_reset_on_exception(self) -> None:
        calls: List[List[str]] = []

        def fake_run(cmd: List[str], **kwargs: Any) -> Dict[str, Any]:
            calls.append(list(cmd))
            return {"cmd": cmd, "returncode": 0, "stdout": "All done.\n", "stderr": "", "elapsed_sec": 0.02, "timed_out": False}

        with mock.patch.object(hw_mod, "_run_subprocess", side_effect=fake_run):
            with pytest.raises(RuntimeError, match="boom"):
                with hw_mod.gpu_clock_lock(enabled=True, target_mhz=1890) as info:
                    assert info["locked"] is True
                    raise RuntimeError("boom")

        assert any("-lgc" in c for c in calls)
        assert any("-rgc" in c for c in calls), "gpu_clock_lock failed to run -rgc reset on exception!"

    def test_main_runs_part1_clean_timing_strictly_before_part2_hw_profiling(self, tmp_path: Path) -> None:
        order: List[str] = []

        clean_rec = probe.build_probe_record(
            probe_name="clean_grid_dual_B4_L4096_G4",
            measurement_mode=probe.MEASUREMENT_MODE_CLEAN_TIMING,
            status=probe.STATUS_COLLECTED,
            metrics={"median_ms": 1.6, "mean_ms": 1.62},
            details={"profiler_attached": False, "stage_idx": 0},
        )
        dual_pts = [
            {"batch_size": 1, "context_len": 4096, "num_groups": 1, "d_ff": 9728, "d_model": 2560, "kernel_kind": "dual", "actual_ms": 0.5},
            {"batch_size": 4, "context_len": 4096, "num_groups": 4, "d_ff": 9728, "d_model": 2560, "kernel_kind": "dual", "actual_ms": 1.6},
            {"batch_size": 4, "context_len": 8192, "num_groups": 1, "d_ff": 9728, "d_model": 2560, "kernel_kind": "dual", "actual_ms": 1.1},
        ]
        paired_pts = [
            {"batch_size": 4, "context_len": 4096, "num_groups": 4, "d_ff": 9728, "d_model": 2560, "dual_actual_ms": 1.6, "primal_actual_ms": 1.7},
        ]

        def fake_p1(*a: Any, **kw: Any) -> Any:
            order.append("part1_clean_timing")
            return [clean_rec], dual_pts, paired_pts, {"ladder_records": [clean_rec], "clean_refs_for_proton": {}}

        def fake_p2(*a: Any, **kw: Any) -> Any:
            order.append("part2_hw_profiling")
            return [], [], {}

        with mock.patch.object(hw_mod, "enforce_gpu_preflight"), mock.patch.object(
            hw_mod, "collect_gpu_preflight_metadata", return_value={"gpu_name": "NVIDIA L4", "peak_bw_gbs_ref": 300.0}
        ), mock.patch.object(
            hw_mod, "run_part1_clean_timing", side_effect=fake_p1
        ), mock.patch.object(
            hw_mod, "run_part2_hw_profiling", side_effect=fake_p2
        ):
            rc = hw_mod.main(["--smoke", "--out-dir", str(tmp_path)])

        assert rc == 0
        assert order == ["part1_clean_timing", "part2_hw_profiling"]
        summary = json.loads((tmp_path / "r4_hw_summary.json").read_text())
        assert summary["qc_compliance"]["passed"] is True


# ---------------------------------------------------------------------------
# 3. Upstream vLLM / SGLang Static Calibration (`r4_vllm_static_calibration.py`)
# ---------------------------------------------------------------------------


class TestR4VllmStaticCalibration:
    def test_detect_serving_engines_handles_missing_sglang_without_crashing(self) -> None:
        fake_vllm = mock.MagicMock()
        fake_vllm.__version__ = "0.8.5"
        fake_tf = mock.MagicMock()
        fake_tf.__version__ = "4.51.0"

        def fake_import(name: str) -> Any:
            if name == "vllm":
                return fake_vllm
            if name == "transformers":
                return fake_tf
            raise ImportError(f"No module named '{name}'")

        det = vllm_mod.detect_serving_engines(import_fn=fake_import)
        assert det["vllm"] == {"installed": True, "version": "0.8.5"}
        assert det["sglang"]["installed"] is False
        assert det["sglang"]["version"] == "not_installed"

    def test_deterministic_prompts_hashing_and_token_parity(self) -> None:
        p1 = vllm_mod.build_deterministic_prompt_ids(64, 4, seed=42, shared_prefix=False)
        p2 = vllm_mod.build_deterministic_prompt_ids(64, 4, seed=42, shared_prefix=False)
        assert p1 == p2
        assert len(p1) == 4 and len(p1[0]) == 64
        assert p1[0] != p1[1]

        ps = vllm_mod.build_deterministic_prompt_ids(64, 4, seed=42, shared_prefix=True)
        assert ps[0] == ps[1] == ps[2] == ps[3]

        assert vllm_mod.hash_token_ids([1, 2, 3]) == vllm_mod.hash_token_ids([1, 2, 3])
        assert vllm_mod.hash_token_ids([1, 2, 3]) != vllm_mod.hash_token_ids([1, 2, 4])

        par = vllm_mod.compute_token_parity([[10, 20, 30], [10, 20, 99]], [[10, 20, 30], [10, 20, 30]])
        assert par["comparable"] is True
        assert par["exact_sequence_match_rate"] == 0.5
        assert par["first_token_match_rate"] == 1.0
        assert math.isclose(par["token_agreement_rate"], 5.0 / 6.0, abs_tol=1e-4)

    def test_derive_decode_metrics_and_calibration_ratios(self) -> None:
        dm = vllm_mod.derive_decode_metrics(ttft_ms=50.0, e2e_ms=680.0, batch_size=8, gen_len=64)
        assert math.isclose(dm["tpot_ms"], 10.0, rel_tol=1e-6)
        assert math.isclose(dm["decode_tok_s"], 800.0, rel_tol=1e-6)

        up_rec = probe.build_probe_record(
            probe_name="calib_vllm_eager_L4096_B8",
            measurement_mode=probe.MEASUREMENT_MODE_CLEAN_TIMING,
            status=probe.STATUS_COLLECTED,
            metrics={"median_ms": 10.0, "decode_tok_s": 800.0, "e2e_tok_s": 750.0, "peak_vram_mb": 12000.0},
            details={"profiler_attached": False, "engine": "vllm", "model": "Qwen/Qwen3-4B", "exec_mode": "eager", "prompt_len": 4096, "batch_size": 8, "gen_len": 64, "token_hashes": ["abc", "def"]},
        )
        dp_rec = probe.build_probe_record(
            probe_name="calib_static_qwen3_eager_L4096_B8",
            measurement_mode=probe.MEASUREMENT_MODE_CLEAN_TIMING,
            status=probe.STATUS_COLLECTED,
            metrics={"median_ms": 12.5, "decode_tok_s": 640.0, "e2e_tok_s": 600.0, "peak_vram_mb": 10000.0},
            details={"profiler_attached": False, "engine": "static_qwen3", "model": "Qwen/Qwen3-4B", "exec_mode": "eager", "prompt_len": 4096, "batch_size": 8, "gen_len": 64, "token_hashes": ["abc", "xyz"]},
        )
        blocked_up = probe.build_probe_record(
            probe_name="calib_vllm_eager_L8192_B8",
            measurement_mode=probe.MEASUREMENT_MODE_CLEAN_TIMING,
            status=probe.STATUS_NOT_COLLECTED,
            metrics={"median_ms": None, "decode_tok_s": None},
            error_code="VLLM_OOM",
            raw_stderr_snippet="CUDA out of memory",
            details={"profiler_attached": False, "engine": "vllm", "model": "Qwen/Qwen3-4B", "exec_mode": "eager", "prompt_len": 8192, "batch_size": 8, "gen_len": 64},
        )
        dp_rec2 = probe.build_probe_record(
            probe_name="calib_static_qwen3_eager_L8192_B8",
            measurement_mode=probe.MEASUREMENT_MODE_CLEAN_TIMING,
            status=probe.STATUS_COLLECTED,
            metrics={"median_ms": 15.0, "decode_tok_s": 533.3},
            details={"profiler_attached": False, "engine": "static_qwen3", "model": "Qwen/Qwen3-4B", "exec_mode": "eager", "prompt_len": 8192, "batch_size": 8, "gen_len": 64},
        )

        tbl = vllm_mod.summarize_calibration_table([up_rec, dp_rec, blocked_up, dp_rec2])
        assert tbl["n_pairs"] == 2
        assert tbl["n_both_collected"] == 1
        assert tbl["vllm_tok_s_ratio_summary"]["geomean"] == 1.25
        assert tbl["vllm_tpot_ratio_summary"]["geomean"] == 0.8
        p0 = next(p for p in tbl["pairs"] if p["prompt_len"] == 4096)
        assert p0["token_hash_match_rate"] == 0.5
        p1 = next(p for p in tbl["pairs"] if p["prompt_len"] == 8192)
        assert p1["both_collected"] is False
        assert p1["vllm_to_dp_tok_s_ratio"] is None

    def test_dualpage_static_cuda_graph_preserves_lifo_slots_across_trials(self, tmp_path: Path) -> None:
        """Adversarial regression test: `Qwen3DualPageEngine` uses a LIFO `_seq_free_slots`
        stack and falls back to eager (`can_replay=False`) if `slots != _graph_bound_slots`
        on contiguous graphs. Multi-trial `exec_mode='cuda_graph'` MUST preserve slot binding
        and actually replay the CUDA Graph on EVERY trial (tr >= 1), NEVER silently running eager!
        """
        import torch

        class FakeLifoGraphQwen3Engine:
            """Faithfully replicates Qwen3DualPageEngine's LIFO slot stack & graph replay guard."""

            def __init__(self, **kwargs: Any) -> None:
                max_b = int(kwargs["config"].max_batch_size)
                self._seq_free_slots: List[int] = list(range(max_b - 1, -1, -1))
                self._req_to_slot: Dict[int, int] = {}
                self._graph_bound_slots: List[int] = []
                self._graph_contiguous: bool = False
                self._graph_replays: int = 0
                self.silent_eager_fallbacks: int = 0

            def register_shared_prefix_cache(self, **kwargs: Any) -> None:
                pass

            def register_request(self, req_id: int) -> None:
                self._req_to_slot[req_id] = self._seq_free_slots.pop()

            def free_request(self, req_id: int) -> None:
                slot = self._req_to_slot.pop(req_id)
                self._seq_free_slots.append(slot)

            def prefill(self, tokens: Any, req_id: int) -> Any:
                return torch.zeros((1, 16), dtype=torch.float32)

            def capture_decode_graph(self, req_ids: Any) -> None:
                slots = [self._req_to_slot[r] for r in req_ids]
                self._graph_bound_slots = list(slots)
                self._graph_contiguous = slots == list(range(len(slots)))

            def decode_step(self, cur_toks: Any, req_ids: Any, *, use_cuda_graph: bool = False) -> Any:
                slots = [self._req_to_slot[r] for r in req_ids]
                if use_cuda_graph:
                    if slots != self._graph_bound_slots and self._graph_contiguous:
                        self.silent_eager_fallbacks += 1
                    else:
                        self._graph_replays += 1
                return torch.zeros((len(req_ids), 16), dtype=torch.float32)

        instances: List[FakeLifoGraphQwen3Engine] = []

        def make_fake_eng(**kwargs: Any) -> FakeLifoGraphQwen3Engine:
            e = FakeLifoGraphQwen3Engine(**kwargs)
            instances.append(e)
            return e

        fake_cfg = mock.MagicMock()
        fake_cfg.max_batch_size = 6

        def fake_clone(cfg: Any, **overrides: Any) -> Any:
            c = mock.MagicMock()
            c.max_batch_size = overrides.get("max_batch_size", 6)
            return c

        args = vllm_mod.build_arg_parser().parse_args(["--gen-len", "4", "--trials", "3"])
        raw_diag: Dict[str, Any] = {}
        per_run_gz = tmp_path / "per_run.jsonl.gz"

        # Patch torch.tensor/cuda calls so this runs purely offline on CPU without a GPU!
        real_tensor = torch.tensor
        with mock.patch("dualpage.Qwen3DualPageEngine", side_effect=make_fake_eng), mock.patch(
            "r2_utils.load_shared_qwen3", return_value=(mock.MagicMock(), fake_cfg, [], [], None)
        ), mock.patch("r2_utils.clone_config", side_effect=fake_clone), mock.patch(
            "r2_utils.release_model_obj"
        ), mock.patch.object(
            torch, "device", side_effect=lambda *a, **kw: torch.device.__new__(torch.device) if False else "cpu"
        ), mock.patch.object(
            torch, "tensor", side_effect=lambda data, **kw: real_tensor(data, dtype=kw.get("dtype"))
        ), mock.patch.object(
            torch.cuda, "empty_cache"
        ), mock.patch.object(
            torch.cuda, "reset_peak_memory_stats"
        ), mock.patch.object(
            torch.cuda, "synchronize"
        ), mock.patch.object(
            torch.cuda, "max_memory_allocated", return_value=1024 * 1024 * 100
        ):
            recs = vllm_mod.run_dualpage_static_model(
                model_name="Qwen/Qwen3-4B",
                exec_mode="cuda_graph",
                grid=[{"prompt_len": 32, "batch_size": 4}],
                args=args,
                per_run_gz_path=per_run_gz,
                raw_diag=raw_diag,
            )

        assert len(recs) == 1
        assert recs[0]["status"] == probe.STATUS_COLLECTED
        assert len(instances) == 1
        eng = instances[0]
        assert eng.silent_eager_fallbacks == 0, (
            f"LIFO slot reversal caused {eng.silent_eager_fallbacks} silent eager fallbacks "
            f"during multi-trial exec_mode='cuda_graph'! (graph_replays={eng._graph_replays})"
        )
        # 3 trials * (gen_len - 1 = 3) decode steps = 9 CUDA Graph replays
        assert eng._graph_replays == 9
