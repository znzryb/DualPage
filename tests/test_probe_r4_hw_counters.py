"""Independent unit & adversarial anti-regression tests for Round 4 L4 HW counter probe.

Audits `experiments/probe_r4_hw_counters.py` against the
"Hardware-Measured Only" QC rules:
1. No silent fallback to CPU, PyTorch reference, or analytic estimates when counters fail.
2. Strict `measurement_mode` (`clean_timing` / `hw_counter` / `analytic_bound`) separation
   and explicit `not_collected` + `error_code` + `raw_stderr_snippet` marking.
3. Clean Timing Pass strictly decoupled from Dedicated Profiling Pass with accurate
   profiling overhead inflation ratio (`profiled_ms / clean_ms`).
4. Explicit `ERR_NVGPUCTRPERM` / permission detection, real `FlashDualTTT` kernel &
   CUDA Graph replay targeting, and no false-positive collection verdicts.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

import pytest

import probe_r4_hw_counters as probe


# ---------------------------------------------------------------------------
# 1. Hard GPU Pre-Flight & Anti-Fallback Gates
# ---------------------------------------------------------------------------


class TestHardGpuPreflight:
    def test_cuda_unavailable_hard_fails_without_analytic_fallback(self) -> None:
        with pytest.raises(RuntimeError, match="HARD PRE-FLIGHT FAILURE"):
            probe.enforce_gpu_preflight(cuda_available=False, triton_available=True)

    def test_triton_unavailable_hard_fails_without_pytorch_fallback(self) -> None:
        with pytest.raises(RuntimeError, match="Triton is not available"):
            probe.enforce_gpu_preflight(cuda_available=True, triton_available=False)

    def test_cuda_and_triton_available_passes(self) -> None:
        probe.enforce_gpu_preflight(cuda_available=True, triton_available=True)

    def test_cli_without_cuda_aborts_and_writes_no_fake_artifacts(self, tmp_path: Path) -> None:
        out_dir = tmp_path / "should_not_populate"
        script_path = Path(probe.__file__).resolve()
        # Run in an isolated Python subprocess with CUDA_VISIBLE_DEVICES="" so GPU is hidden.
        proc = subprocess.run(
            [sys.executable, str(script_path), "--out-dir", str(out_dir)],
            capture_output=True,
            text=True,
            env={"PATH": "/usr/bin:/bin", "CUDA_VISIBLE_DEVICES": ""},
            timeout=30,
        )
        assert proc.returncode != 0
        combined = f"{proc.stdout}\n{proc.stderr}"
        assert "HARD PRE-FLIGHT FAILURE" in combined
        assert not (out_dir / "probe_summary.json").exists()
        assert not (out_dir / "probe_records.jsonl").exists()


# ---------------------------------------------------------------------------
# 2. Permission Detection & `ERR_NVGPUCTRPERM` -> `not_collected`
# ---------------------------------------------------------------------------


class TestPermissionAndNcuParsing:
    def test_err_nvgpuctrperm_maps_to_not_collected_with_zero_backfill(self) -> None:
        stderr = (
            "==PROF== Connected to process 12345 (/usr/bin/python3)\n"
            "==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access "
            "NVIDIA GPU Performance Counters on the target device 0.\n"
            "For instructions on enabling permissions and to get more information see "
            "https://developer.nvidia.com/ERR_NVGPUCTRPERM\n"
        )
        parsed = probe.parse_ncu_csv(stdout="", stderr=stderr, returncode=1)
        assert parsed["status"] == probe.STATUS_NOT_COLLECTED
        assert parsed["error_code"] == "ERR_NVGPUCTRPERM"
        assert "ERR_NVGPUCTRPERM" in parsed["raw_stderr_snippet"]
        assert parsed["numeric_metric_count"] == 0
        # Anti-fallback: every hardware metric value MUST be strictly None.
        assert all(v is None for v in parsed["metrics"].values())

        # Verify record built from this passes strict QC schema validation.
        rec = probe.build_probe_record(
            probe_name="ncu_targeted_metrics",
            measurement_mode=probe.MEASUREMENT_MODE_HW_COUNTER,
            status=parsed["status"],
            metrics=parsed["metrics"],
            error_code=parsed["error_code"],
            raw_stderr_snippet=parsed["raw_stderr_snippet"],
        )
        assert probe.validate_probe_record(rec) == []

    def test_permission_classifier_variants(self) -> None:
        assert (
            probe.classify_permission_error("CUPTI_ERROR_INSUFFICIENT_PRIVILEGES on device 0")
            == "CUPTI_ERROR_INSUFFICIENT_PRIVILEGES"
        )
        assert (
            probe.classify_permission_error("Operation requires CAP_SYS_ADMIN capability")
            == "CAP_SYS_ADMIN_REQUIRED"
        )
        assert (
            probe.classify_permission_error("Insufficient Permissions for nvidia-smi -lgc")
            == "INSUFFICIENT_PERMISSIONS"
        )
        # Regression check: PC sampling unsupported must map to CUPTI_ERROR_NOT_SUPPORTED,
        # not get shadowed by generic NOT_SUPPORTED.
        assert (
            probe.classify_permission_error("PC sampling is not supported on this GPU/container")
            == "CUPTI_ERROR_NOT_SUPPORTED"
        )
        assert (
            probe.classify_permission_error("CUPTI_ERROR_NOT_SUPPORTED: pc sampling disabled")
            == "CUPTI_ERROR_NOT_SUPPORTED"
        )

    def test_ncu_csv_parses_real_numeric_counters_and_units(self) -> None:
        stdout = "\n".join(
            [
                "==PROF== Connected to process 9999 (/usr/bin/python3)",
                "==PROF== Profiling \"_flash_dual_ttt_split_kernel\" - 0: 0%....100%",
                "==PROF== Profiling \"_flash_dual_ttt_reduce_kernel\" - 1: 0%....100%",
                '"ID","Process ID","Process Name","Host Name","Kernel Name","Context","Stream","Block Size","Grid Size","Device","CC","Section Name","Metric Name","Metric Unit","Metric Value"',
                '"0","9999","python3","colab","_flash_dual_ttt_split_kernel","1","7","(128,1,1)","(4,64,1)","0","8.9","Command line profiler metrics","dram__bytes.sum","Mbyte","412.50"',
                '"0","9999","python3","colab","_flash_dual_ttt_split_kernel","1","7","(128,1,1)","(4,64,1)","0","8.9","Command line profiler metrics","lts__t_sector_hit_rate.pct","%","68.42"',
                '"0","9999","python3","colab","_flash_dual_ttt_split_kernel","1","7","(128,1,1)","(4,64,1)","0","8.9","Command line profiler metrics","sm__warps_active.avg.pct_of_peak_sustained_active","%","54.10"',
                '"1","9999","python3","colab","_flash_dual_ttt_reduce_kernel","1","7","(128,1,1)","(4,10,1)","0","8.9","Command line profiler metrics","dram__bytes.sum","Kbyte","1,250.0"',
                '"1","9999","python3","colab","_flash_dual_ttt_reduce_kernel","1","7","(128,1,1)","(4,10,1)","0","8.9","Command line profiler metrics","lts__t_sector_hit_rate.pct","%","81.58"',
                '"1","9999","python3","colab","_flash_dual_ttt_reduce_kernel","1","7","(128,1,1)","(4,10,1)","0","8.9","Command line profiler metrics","sm__warps_active.avg.pct_of_peak_sustained_active","%","35.90"',
            ]
        )
        parsed = probe.parse_ncu_csv(stdout=stdout, stderr="", returncode=0)
        assert parsed["status"] == probe.STATUS_COLLECTED
        assert parsed["error_code"] is None
        assert parsed["kernels_profiled"] == [
            "_flash_dual_ttt_split_kernel",
            "_flash_dual_ttt_reduce_kernel",
        ]
        # 412.50 MB + 1250.0 KB = 413,750,000 bytes
        assert math.isclose(parsed["metrics"]["dram__bytes.sum"], 413_750_000.0, rel_tol=1e-9)
        assert math.isclose(parsed["metrics"]["lts__t_sector_hit_rate.pct"], 75.0, rel_tol=1e-6)
        assert math.isclose(
            parsed["metrics"]["sm__warps_active.avg.pct_of_peak_sustained_active"],
            45.0,
            rel_tol=1e-6,
        )
        assert parsed["metrics"]["ncu_numeric_metric_count"] == 6

    def test_ncu_csv_na_only_values_never_reported_as_collected(self) -> None:
        stdout = "\n".join(
            [
                '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"',
                '"0","_flash_dual_ttt_split_kernel","dram__bytes.sum","byte","N/A"',
                '"0","_flash_dual_ttt_split_kernel","lts__t_sector_hit_rate.pct","%","[N/A]"',
            ]
        )
        parsed = probe.parse_ncu_csv(stdout=stdout, stderr="", returncode=0)
        assert parsed["status"] == probe.STATUS_NOT_COLLECTED
        assert parsed["error_code"] == "NCU_EMPTY_OUTPUT"
        assert all(v is None for v in parsed["metrics"].values())

    def test_ncu_no_kernels_profiled_maps_to_not_collected(self) -> None:
        parsed = probe.parse_ncu_csv(
            stdout="==WARNING== No kernels were profiled.\n",
            stderr="",
            returncode=0,
        )
        assert parsed["status"] == probe.STATUS_NOT_COLLECTED
        assert parsed["error_code"] == "NO_KERNELS_PROFILED"
        assert all(v is None for v in parsed["metrics"].values())

    def test_ncu_unrelated_metrics_fail_when_requested_metrics_missing(self) -> None:
        stdout = "\n".join(
            [
                '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"',
                '"0","_flash_dual_ttt_split_kernel","gpu__time_duration.sum","us","123.4"',
            ]
        )
        parsed = probe.parse_ncu_csv(
            stdout=stdout,
            stderr="",
            returncode=0,
            requested_metrics=probe.NCU_TARGET_METRICS,
        )
        assert parsed["status"] == probe.STATUS_NOT_COLLECTED
        assert parsed["error_code"] == "NCU_REQUESTED_METRICS_MISSING"
        assert all(v is None for v in parsed["metrics"].values())

    def test_ncu_cuda_graph_targets_replay_not_eager_warmup(self) -> None:
        """Adversarial test: `ncu_cuda_graph` MUST skip eager warmup launches or gate via
        `--profile-from-start off` so it actually profiles CUDA Graph replay nodes rather
        than the first 4 eager warmup launches in `create_flash_dual_ttt_workload`.
        """
        csv_ok = "\n".join(
            [
                '"ID","Kernel Name","Metric Name","Metric Unit","Metric Value"',
                '"0","_flash_dual_ttt_split_kernel","dram__bytes.sum","Mbyte","100.0"',
            ]
        )
        captured_cmds: List[List[str]] = []

        def fake_run(cmd: List[str], **kwargs: Any) -> Dict[str, Any]:
            captured_cmds.append(list(cmd))
            if "--version" in cmd:
                return {
                    "cmd": list(cmd),
                    "returncode": 0,
                    "stdout": "NVIDIA (R) Nsight Compute Command Line Profiler\nVersion 2024.2.1",
                    "stderr": "",
                    "elapsed_sec": 0.1,
                    "timed_out": False,
                }
            return {
                "cmd": list(cmd),
                "returncode": 0,
                "stdout": csv_ok,
                "stderr": "",
                "elapsed_sec": 0.5,
                "timed_out": False,
            }

        args = probe.build_arg_parser().parse_args([])
        raw_diag: Dict[str, Any] = {}
        with mock.patch.object(probe, "locate_binary", return_value="/usr/local/cuda/bin/ncu"), mock.patch.object(
            probe, "_run_subprocess", side_effect=fake_run
        ):
            records = probe.probe_ncu(args, raw_diag)

        assert any(r["probe_name"] == "ncu_cuda_graph" for r in records)
        graph_cmds = [c for c in captured_cmds if "cuda_graph" in c]
        assert len(graph_cmds) >= 1
        gcmd = graph_cmds[0]
        # Either profile-from-start gating is used, OR launch-skip skips all 14 eager warmups.
        uses_profile_gate = "--profile-from-start" in gcmd and "off" in gcmd
        uses_launch_skip = False
        if "--launch-skip" in gcmd:
            skip_idx = gcmd.index("--launch-skip")
            if skip_idx + 1 < len(gcmd) and int(gcmd[skip_idx + 1]) >= 14:
                uses_launch_skip = True
        assert uses_profile_gate or uses_launch_skip, (
            "ncu_cuda_graph would profile eager warmup launches #1-#4 instead of CUDA Graph "
            f"replay nodes! Observed cmd={gcmd}"
        )

    def test_proc_caps_and_driver_params_parsing(self) -> None:
        no_admin = "Name:\tpython3\nCapPrm:\t0000000000000000\nCapEff:\t00000000a80425fb\nNoNewPrivs:\t1\n"
        res0 = probe.parse_proc_status_caps(no_admin)
        assert res0["has_cap_sys_admin"] is False
        assert res0["no_new_privs"] == 1

        with_admin = "CapEff:\t0000000000200000\nNoNewPrivs:\t0\n"
        res1 = probe.parse_proc_status_caps(with_admin)
        assert res1["has_cap_sys_admin"] is True

        drv = "ResmanDebugLevel: 4294967295\nRmProfilingAdminOnly: 1\n"
        assert probe.parse_nvidia_driver_params(drv)["rm_profiling_admin_only"] == 1


# ---------------------------------------------------------------------------
# 3. `measurement_mode` Schema Validation & Strict Anti-Fallback Assertions
# ---------------------------------------------------------------------------


class TestMeasurementModeSchemaAndAntiFallback:
    def test_invalid_measurement_mode_rejected(self) -> None:
        with pytest.raises(ValueError, match="Invalid measurement_mode"):
            probe.build_probe_record(
                probe_name="bad_mode",
                measurement_mode="estimated_fallback",
                status=probe.STATUS_COLLECTED,
                metrics={"median_ms": 1.0},
            )

    def test_not_collected_requires_error_code(self) -> None:
        with pytest.raises(ValueError, match="error_code"):
            probe.build_probe_record(
                probe_name="missing_err",
                measurement_mode=probe.MEASUREMENT_MODE_HW_COUNTER,
                status=probe.STATUS_NOT_COLLECTED,
                metrics={"dram__bytes.sum": None},
                error_code=None,
            )

    def test_not_collected_rejects_backfilled_hw_metric(self) -> None:
        with pytest.raises(ValueError, match="QC violation"):
            probe.build_probe_record(
                probe_name="backfilled_dram",
                measurement_mode=probe.MEASUREMENT_MODE_HW_COUNTER,
                status=probe.STATUS_NOT_COLLECTED,
                metrics={"dram__bytes.sum": 412_000_000.0},
                error_code="ERR_NVGPUCTRPERM",
                raw_stderr_snippet="ERR_NVGPUCTRPERM",
            )

    def test_not_collected_rejects_sneaky_analytic_fallback_metric(self) -> None:
        """Adversarial anti-fallback: even under a non-canonical key name like
        `analytic_bw_gbs` or `estimated_dram_bw_gbs`, a `not_collected` record MUST NOT
        smuggle in a non-null fallback estimate in `metrics`.
        """
        sneaky_record = {
            "schema_version": probe.SCHEMA_VERSION,
            "timestamp_utc": "2026-12-26T00:00:00+00:00",
            "probe_name": "ncu_targeted_metrics",
            "measurement_mode": probe.MEASUREMENT_MODE_HW_COUNTER,
            "status": probe.STATUS_NOT_COLLECTED,
            "error_code": "ERR_NVGPUCTRPERM",
            "raw_stderr_snippet": "ERR_NVGPUCTRPERM",
            "metrics": {
                "dram__bytes.sum": None,
                "estimated_dram_bw_gbs": 185.4,
            },
            "details": {},
        }
        violations = probe.validate_probe_record(sneaky_record)
        assert violations, "validate_probe_record failed to reject non-null fallback metric on not_collected record"

    def test_hw_counter_collected_rejects_analytic_estimate_masquerading_as_hw(self) -> None:
        """Adversarial anti-fallback: `hw_counter` records MUST reject analytic/estimated keys."""
        fake_hw_record = {
            "schema_version": probe.SCHEMA_VERSION,
            "timestamp_utc": "2026-12-26T00:00:00+00:00",
            "probe_name": "ncu_targeted_metrics",
            "measurement_mode": probe.MEASUREMENT_MODE_HW_COUNTER,
            "status": probe.STATUS_COLLECTED,
            "error_code": None,
            "raw_stderr_snippet": "",
            "metrics": {
                "analytic_bw_gbs": 210.5,
            },
            "details": {},
        }
        violations = probe.validate_probe_record(fake_hw_record)
        assert violations, "validate_probe_record allowed analytic key inside hw_counter collected record"

    def test_clean_timing_requires_profiler_attached_false_and_no_hw_keys(self) -> None:
        bad_prof = {
            "schema_version": probe.SCHEMA_VERSION,
            "timestamp_utc": "2026-12-26T00:00:00+00:00",
            "probe_name": "clean_timing_eager",
            "measurement_mode": probe.MEASUREMENT_MODE_CLEAN_TIMING,
            "status": probe.STATUS_COLLECTED,
            "error_code": None,
            "raw_stderr_snippet": "",
            "metrics": {"median_ms": 1.25},
            "details": {"profiler_attached": True},
        }
        assert "clean_timing_must_declare_profiler_attached_false" in probe.validate_probe_record(
            bad_prof
        )

        mixed_hw = {
            "schema_version": probe.SCHEMA_VERSION,
            "timestamp_utc": "2026-12-26T00:00:00+00:00",
            "probe_name": "clean_timing_eager",
            "measurement_mode": probe.MEASUREMENT_MODE_CLEAN_TIMING,
            "status": probe.STATUS_COLLECTED,
            "error_code": None,
            "raw_stderr_snippet": "",
            "metrics": {"median_ms": 1.25, "dram__bytes.sum": 999999.0},
            "details": {"profiler_attached": False},
        }
        assert probe.validate_probe_record(mixed_hw), (
            "clean_timing record must reject hardware counter keys mixed into metrics"
        )

    def test_analytic_bound_strictly_separated_from_hw_keys(self) -> None:
        rec = probe.compute_analytic_workload_reference(
            batch_size=4,
            num_pages=4,
            chunk_size=1024,
            d_ff=9728,
            d_model=2560,
            peak_bw_gbs=300.0,
        )
        assert rec["measurement_mode"] == probe.MEASUREMENT_MODE_ANALYTIC_BOUND
        assert rec["status"] == probe.STATUS_REFERENCE_ONLY
        assert set(rec["metrics"].keys()).isdisjoint(probe.HARDWARE_METRIC_KEYS)
        assert probe.validate_probe_record(rec) == []

        # Contaminating analytic_bound with a hardware metric key MUST fail validation.
        contaminated = dict(rec)
        contaminated["metrics"] = dict(rec["metrics"], **{"dram__bytes.sum": 12345.0})
        assert any("analytic_bound_contaminates_hw_key" in v for v in probe.validate_probe_record(contaminated))


# ---------------------------------------------------------------------------
# 4. Clean vs Profiled Decoupling, Overhead Inflation Ratio & Triton Proton
# ---------------------------------------------------------------------------


class TestCleanVsProfiledAndProton:
    def test_overhead_inflation_ratio_math_and_edge_cases(self) -> None:
        assert probe.compute_overhead_inflation_ratio(2.0, 2.5) == 1.25
        assert probe.compute_overhead_inflation_ratio(1.0, 1.0) == 1.0
        assert probe.compute_overhead_inflation_ratio(0.0, 1.5) is None
        assert probe.compute_overhead_inflation_ratio(-1.0, 1.5) is None
        assert probe.compute_overhead_inflation_ratio(1.0, -0.5) is None
        assert probe.compute_overhead_inflation_ratio(None, 1.5) is None
        assert probe.compute_overhead_inflation_ratio(float("nan"), 1.5) is None
        assert probe.compute_overhead_inflation_ratio(1.0, float("inf")) is None

    def test_main_runs_clean_timing_strictly_before_all_profilers(self) -> None:
        """Verify Pass A (`run_clean_timing_pass`) executes before any profiler probe."""
        call_order: List[str] = []

        fake_wl = mock.MagicMock()
        fake_wl.batch_size = 4
        fake_wl.num_pages = 4
        fake_wl.chunk_size = 1024
        fake_wl.d_ff = 9728
        fake_wl.d_model = 2560
        fake_wl.split_t = 64
        fake_wl.cuda_graph_captured = True
        fake_wl.cuda_graph_sync_error = None
        fake_wl.kernel_telemetry = {}

        clean_rec = probe.build_probe_record(
            probe_name="clean_timing_eager",
            measurement_mode=probe.MEASUREMENT_MODE_CLEAN_TIMING,
            status=probe.STATUS_COLLECTED,
            metrics={"median_ms": 1.5, "mean_ms": 1.55},
            details={"profiler_attached": False},
        )

        def fake_clean(*a: Any, **kw: Any) -> Any:
            call_order.append("clean_timing")
            return [clean_rec], {"eager": {"median_ms": 1.5, "mean_ms": 1.55}, "cuda_graph": None}

        def make_stub(tag: str) -> Any:
            def _fn(*a: Any, **kw: Any) -> List[Dict[str, Any]]:
                call_order.append(tag)
                return []

            return _fn

        with mock.patch.object(probe, "enforce_gpu_preflight"), mock.patch.object(
            probe, "collect_gpu_preflight_metadata", return_value={"gpu_name": "NVIDIA L4", "peak_bw_gbs_ref": 300.0}
        ), mock.patch.object(
            probe, "create_flash_dual_ttt_workload", return_value=fake_wl
        ), mock.patch.object(
            probe, "run_clean_timing_pass", side_effect=fake_clean
        ), mock.patch.object(
            probe, "probe_ncu", side_effect=make_stub("ncu")
        ), mock.patch.object(
            probe, "probe_triton_proton", side_effect=make_stub("proton")
        ), mock.patch.object(
            probe, "probe_nsys_and_torch_profiler", side_effect=make_stub("nsys_torch")
        ), mock.patch.object(
            probe, "probe_nvml_and_clock_lock", side_effect=make_stub("nvml")
        ), mock.patch.object(
            probe, "_write_jsonl"
        ), mock.patch.object(
            probe, "_write_json_atomic"
        ):
            rc = probe.main(["--out-dir", "/tmp/unused_mock_probe_out"])

        assert rc == 0
        assert call_order[0] == "clean_timing"
        assert call_order == ["clean_timing", "ncu", "proton", "nsys_torch", "nvml"]

    def test_parse_proton_hatchet_valid_dualpage_tree(self) -> None:
        hatchet = [
            {
                "frame": {"name": "ROOT"},
                "metrics": {},
                "children": [
                    {
                        "frame": {"name": "flash_dual_ttt_eager"},
                        "metrics": {"time (ns)": 1_500_000.0},
                        "children": [
                            {
                                "frame": {"name": "_flash_dual_ttt_split_kernel"},
                                "metrics": {"time (ns)": 1_200_000.0},
                                "children": [],
                            },
                            {
                                "frame": {"name": "_flash_dual_ttt_reduce_kernel"},
                                "metrics": {"time (ns)": 250_000.0},
                                "children": [],
                            },
                        ],
                    }
                ],
            }
        ]
        parsed = probe.parse_proton_hatchet(json.dumps(hatchet))
        assert parsed["valid"] is True
        assert parsed["error_code"] is None
        assert len(parsed["dualpage_kernel_entries"]) == 3  # scope + 2 kernels match flash_dual_ttt
        assert parsed["total_kernel_ns"] == 2_950_000.0
        assert parsed["pcsampling_sample_count"] is None

    def test_parse_proton_hatchet_rejects_empty_and_invalid_json(self) -> None:
        assert probe.parse_proton_hatchet("")["valid"] is False
        assert probe.parse_proton_hatchet("")["error_code"] == "PROTON_EMPTY_FILE"
        assert probe.parse_proton_hatchet("{bad json")["valid"] is False
        assert probe.parse_proton_hatchet("{bad json")["error_code"] == "PROTON_INVALID_JSON"

    def test_parse_proton_hatchet_no_false_positive_pcsampling_from_pct_or_ipc(self) -> None:
        """Adversarial test: metric keys like `utilization_pct` or `ipc` contain substring
        `pc` and MUST NOT be falsely counted as PC sampling stall samples!
        """
        hatchet = [
            {
                "frame": {"name": "_flash_dual_ttt_split_kernel"},
                "metrics": {
                    "time (ns)": 950_000.0,
                    "utilization_pct": 72.5,
                    "ipc": 1.84,
                },
                "children": [],
            }
        ]
        parsed = probe.parse_proton_hatchet(hatchet)
        assert parsed["valid"] is True
        assert parsed["pcsampling_sample_count"] is None, (
            "Substring 'pc' in 'utilization_pct'/'ipc' falsely triggered pcsampling_sample_count!"
        )

        # Conversely, genuine PC sampling stall/sample metrics MUST be detected.
        hatchet_pc = [
            {
                "frame": {"name": "_flash_dual_ttt_split_kernel"},
                "metrics": {
                    "stall_long_scoreboard": 420.0,
                    "stall_not_selected": 80.0,
                },
                "children": [],
            }
        ]
        parsed_pc = probe.parse_proton_hatchet(hatchet_pc)
        assert parsed_pc["valid"] is True
        assert parsed_pc["pcsampling_sample_count"] == 500.0


# ---------------------------------------------------------------------------
# 5. `nsys`, `NVML`, Clock Lock, and Go/No-Go Summary
# ---------------------------------------------------------------------------


class TestNsysNvmlAndGoNoGoSummary:
    def test_nsys_kernel_trace_and_gpu_metrics_permission_parsing(self) -> None:
        stdout = "\n".join(
            [
                "Executing 'cuda_gpu_kern_sum' stats report",
                " Time (%)  Total Time (ns)  Instances   Avg (ns)  Name",
                " --------  ---------------  ---------  ---------  ----",
                "     86.4        2,400,000          4    600,000  _flash_dual_ttt_split_kernel",
                "     13.6          380,000          4     95,000  _flash_dual_ttt_reduce_kernel",
            ]
        )
        tr = probe.parse_nsys_stats_output(stdout, "", 0, expect_gpu_metrics=False)
        assert tr["status"] == probe.STATUS_COLLECTED
        assert tr["kernel_row_count"] == 2
        assert len(tr["dualpage_kernel_rows"]) == 2

        gm_err = "ERROR: Failed to initialize GPU metrics sampling: ERR_NVGPUCTRPERM\n"
        gm = probe.parse_nsys_stats_output("", gm_err, 1, expect_gpu_metrics=True)
        assert gm["status"] == probe.STATUS_NOT_COLLECTED
        assert gm["error_code"] == "ERR_NVGPUCTRPERM"

    def test_nsys_gpu_metrics_requires_verified_stats_report(self) -> None:
        """Adversarial test: if `nsys profile --gpu-metrics-device=all` exits 0 silently
        but produces no verified GPU metric rows (missing report or stats error),
        `nsys_gpu_metrics` MUST be marked `not_collected`, NEVER falsely `collected`.
        """
        def fake_run(cmd: List[str], **kwargs: Any) -> Dict[str, Any]:
            if "--version" in cmd:
                return {"cmd": cmd, "returncode": 0, "stdout": "NVIDIA Nsight Systems 2024.5", "stderr": "", "elapsed_sec": 0.1, "timed_out": False}
            if "stats" in cmd:
                return {"cmd": cmd, "returncode": 1, "stdout": "", "stderr": "ERROR: Invalid report or corrupt sqlite", "elapsed_sec": 0.1, "timed_out": False}
            # Profile exits 0 silently without creating `.nsys-rep` or printing metrics
            return {"cmd": cmd, "returncode": 0, "stdout": "", "stderr": "", "elapsed_sec": 0.2, "timed_out": False}

        args = probe.build_arg_parser().parse_args([])
        raw_diag: Dict[str, Any] = {}
        fake_wl = mock.MagicMock()
        fake_wl.cuda_graph_captured = False

        with mock.patch.object(probe, "locate_binary", return_value="/usr/local/cuda/bin/nsys"), mock.patch.object(
            probe, "_run_subprocess", side_effect=fake_run
        ):
            records = probe.probe_nsys_and_torch_profiler(fake_wl, {}, args, raw_diag)

        gm_rec = next(r for r in records if r["probe_name"] == "nsys_gpu_metrics")
        assert gm_rec["status"] == probe.STATUS_NOT_COLLECTED, (
            "nsys_gpu_metrics was falsely marked collected despite missing/unverified report!"
        )
        assert gm_rec["metrics"]["nsys_gpu_metrics_collected"] is None
        assert gm_rec["error_code"] is not None

    def test_nvml_csv_parsing_and_burst_summary(self) -> None:
        line1 = "NVIDIA L4, 550.54.15, 62.45, 94, 78, 2040, 6251, 58, 1240, 23034"
        line2 = "NVIDIA L4, 550.54.15, 68.15, 98, 82, 2040, 6251, 61, 1244, 23034"
        s1 = probe.parse_nvidia_smi_csv(line1)
        s2 = probe.parse_nvidia_smi_csv(line2)
        assert s1 is not None and s2 is not None
        assert s1["gpu_name"] == "NVIDIA L4"
        assert math.isclose(s1["power_w"], 62.45)
        summ = probe.summarize_nvml_samples([s1, s2])
        assert summ["n_samples"] == 2
        assert summ["non_empty_metric_fields"] == 7
        assert math.isclose(summ["power_w_max"], 68.15)
        assert math.isclose(summ["sm_util_pct_median"], 96.0)
        assert math.isclose(summ["graphics_clock_mhz_median"], 2040.0)

    def test_clock_lock_parser_permissions_and_unsupported(self) -> None:
        denied = probe.parse_clock_lock_result("", "Insufficient Permissions\n", 4)
        assert denied["status"] == probe.STATUS_NOT_COLLECTED
        assert denied["permitted"] is None
        assert denied["error_code"] == "INSUFFICIENT_PERMISSIONS"

        # Even if returncode == 0, "not supported" text must NOT report permitted=True
        unsup = probe.parse_clock_lock_result(
            "Setting locked GPU clocks is not supported for GPU 00000000:00:04.0.\n", "", 0
        )
        assert unsup["status"] == probe.STATUS_NOT_COLLECTED
        assert unsup["permitted"] is None

        ok = probe.parse_clock_lock_result("GPU clocks set to (1500, 1500) for GPU 0.\nAll done.\n", "", 0)
        assert ok["status"] == probe.STATUS_COLLECTED
        assert ok["permitted"] is True
        assert ok["error_code"] is None

    def test_go_no_go_summary_decisions(self) -> None:
        clean_rec = probe.build_probe_record(
            probe_name="clean_timing_eager",
            measurement_mode=probe.MEASUREMENT_MODE_CLEAN_TIMING,
            status=probe.STATUS_COLLECTED,
            metrics={"median_ms": 1.2, "mean_ms": 1.25},
            details={"profiler_attached": False},
        )
        ncu_blocked = probe.build_probe_record(
            probe_name="ncu_targeted_metrics",
            measurement_mode=probe.MEASUREMENT_MODE_HW_COUNTER,
            status=probe.STATUS_NOT_COLLECTED,
            metrics={"dram__bytes.sum": None},
            error_code="ERR_NVGPUCTRPERM",
            raw_stderr_snippet="ERR_NVGPUCTRPERM",
        )
        proton_ok = probe.build_probe_record(
            probe_name="proton_cupti_eager",
            measurement_mode=probe.MEASUREMENT_MODE_HW_COUNTER,
            status=probe.STATUS_COLLECTED,
            metrics={"proton_kernel_count": 2, "proton_total_kernel_ns": 1_200_000.0},
            details={"overhead_inflation_ratio_median": 1.08},
        )
        nvml_ok = probe.build_probe_record(
            probe_name="nvml_active_burst",
            measurement_mode=probe.MEASUREMENT_MODE_HW_COUNTER,
            status=probe.STATUS_COLLECTED,
            metrics={"power_w_median": 65.0, "sm_util_pct_median": 92.0},
        )

        summary = probe.build_go_no_go_summary(
            [clean_rec, ncu_blocked, proton_ok, nvml_ok],
            run_metadata={"gpu_name": "NVIDIA L4"},
            workload_config={"kernel": "flash_dual_ttt"},
        )
        assert summary["qc_compliance"]["passed"] is True
        assert "NCU_BLOCKED_DECISION_REQUIRED" in summary["recommended_r4_action"]
        assert "triton_proton_cupti" in summary["available_hw_paths"]
        assert "nvml_telemetry" in summary["available_hw_paths"]
        assert summary["overhead_ratios"]["proton_cupti_eager_inflation_ratio"] == 1.08
