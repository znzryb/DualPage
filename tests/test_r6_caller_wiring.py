"""Round 6 Option B v2.1 — Real Caller-Wiring Integration Suite (G0, Anti-INC-028 / Anti-INC-029).

Owned exclusively by independent verifier `audit-ctrl` (strict 4-role isolation).
Directly invokes production entry points in:
  - `experiments/r3_pllm_head2head.py`
  - `experiments/r4_slo_goodput_and_telemetry.py`
  - `experiments/r5_ablations.py`
  - `experiments/r6_remediation_eval.py`
all the way down into `src/dualpage/` (CPU, 0 CU) to verify zero broken call sites,
exact 40-field L1 schema compliance, exact Option B v2.1 §2.2/§2.4/§4.2/#13 guardrails,
and fail-closed anti-INC-028 / anti-INC-029 gates.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest
import torch

DUALPAGE_ROOT = Path(__file__).resolve().parents[1]
if str(DUALPAGE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(DUALPAGE_ROOT / "src"))
if str(DUALPAGE_ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(DUALPAGE_ROOT / "experiments"))

from dualpage.config import NCU_CALIBRATED_HW_PARAMS, DualPageConfig, get_ncu_calibrated_hw_params
from dualpage.qwen3_engine import Qwen3DualPageEngine
from dualpage.serving_engine import (
    ITL_DEFINITION,
    R6_L1_REQUIRED_FIELDS as SE_L1_FIELDS,
    R6_L1_SCHEMA_VERSION,
)
from r2_utils import WallBudget, load_shared_qwen3
import r3_pllm_head2head
import r4_slo_goodput_and_telemetry
import r5_ablations
import r6_remediation_eval


def _make_valid_r6_l1_sample(**overrides: Any) -> Dict[str, Any]:
    rec: Dict[str, Any] = {
        "schema_version": R6_L1_SCHEMA_VERSION,
        "git_commit": "abcdef0",
        "smoke": False,
        "track": "T1",
        "internal_primal_bytes_per_elem": 2,
        "primal_bytes_per_elem": 4,
        "concurrency_scale": 10,
        "measurement_mode": "clean_timing",
        "profiler_backend": "none_clean_timing",
        "bucket_taxonomy": "r6_option_b_v2_1_e2e_serving",
        "bar_height_basis": "clean_wall_ms",
        "resolved_max_suffix_cap": 6464,
        "resolved_max_gen_cap": 250,
        "itl_definition": ITL_DEFINITION,
        "itl_p50_ms": 22.5,
        "itl_p95_ms": 38.0,
        "decode_step_tpot_p95_ms": 24.1,
        "promotions": 34,
        "auto_promoted_prefixes": 9,
        "guard_a_crossover_blocks": 8,
        "guard_a_skirental_blocks": 8,
        "guard_b_vram_blocks": 4,
        "guard_b_pool_fasttracks": 19,
        "max_live_vram_util_frac": 0.8391,
        "t_promo_linear_ab": [5.05, 1.91],
        "controller_total_us_per_step": 6.4,
        "controller_decision_only_us_per_step": 2.1,
        "cg_replay_frac": 0.96,
        "cg_bucket_replays_by_size": {"1": 10, "4": 40, "16": 120},
        "cg_eager_fallback_steps": 5,
        "cg_graph_pool_vram_gib": 0.72,
        "cg_bucket_capture_ms": 1820.0,
        "cow_write_commits": 0,
        "cow_snapshot_bytes_peak": 0,
        "pllm_ttt_state_bytes": 4200000000,
        "nvml_overhead_ratio": None,
        "rollback_count": 0,
        "rollback_top1_match_rate": None,
        "rollback_max_logit_diff": None,
        "n_spills": 0,
    }
    rec.update(overrides)
    return rec


# ---------------------------------------------------------------------------
# 1. Exact 40-field L1 schema validator & anti-INC-029 plot homogeneity gate
# ---------------------------------------------------------------------------


def test_wiring_1_r6_40_field_schema_and_anti_inc029_plot_gate() -> None:
    assert len(r6_remediation_eval.R6_L1_REQUIRED_FIELDS) == 40
    assert r6_remediation_eval.R6_L1_REQUIRED_FIELDS == tuple(SE_L1_FIELDS)

    good = _make_valid_r6_l1_sample()
    assert r6_remediation_eval.validate_r6_l1_record(good, allow_smoke=False) == []

    # Missing required key rejected
    bad_missing = dict(good)
    bad_missing.pop("guard_b_pool_fasttracks")
    with pytest.raises(ValueError, match="missing_required_field:guard_b_pool_fasttracks"):
        r6_remediation_eval.validate_r6_l1_record(bad_missing, raise_on_error=True)

    # Fake quota key rejected
    bad_quota = _make_valid_r6_l1_sample(vram_budget_gib=36.0)
    with pytest.raises(ValueError, match="forbidden_fake_quota_field"):
        r6_remediation_eval.validate_r6_l1_record(bad_quota, raise_on_error=True)

    # smoke=True rejected in main experiments
    bad_smoke = _make_valid_r6_l1_sample(smoke=True)
    with pytest.raises(ValueError, match="main_experiment_smoke_must_be_false"):
        r6_remediation_eval.validate_r6_l1_record(bad_smoke, allow_smoke=False, raise_on_error=True)

    # Track T1 internal width mismatch rejected
    bad_width = _make_valid_r6_l1_sample(track="T1", internal_primal_bytes_per_elem=4)
    with pytest.raises(ValueError, match="internal_primal_bytes_per_elem_mismatch"):
        r6_remediation_eval.validate_r6_l1_record(bad_width, raise_on_error=True)

    # Legacy cuda_events_5bucket profiler rejected
    bad_legacy = _make_valid_r6_l1_sample(profiler_backend="cuda_events_5bucket")
    with pytest.raises(ValueError, match="forbidden_profiler_backend"):
        r6_remediation_eval.validate_r6_l1_record(bad_legacy, raise_on_error=True)

    # Rollback count > 0 requires top1 & max_logit_diff
    bad_rb = _make_valid_r6_l1_sample(rollback_count=2, rollback_top1_match_rate=None, rollback_max_logit_diff=None)
    with pytest.raises(ValueError, match="rollback_metrics_required"):
        r6_remediation_eval.validate_r6_l1_record(bad_rb, raise_on_error=True)

    # Anti-INC-029 plot homogeneity gate
    r2 = _make_valid_r6_l1_sample(promotions=10)
    hom = r6_remediation_eval.assert_homogeneous_plot_records([good, r2])
    assert hom["n_records"] == 2 and hom["measurement_mode"] == "clean_timing"

    # Reject mixed measurement_mode / profiler_backend / bucket_taxonomy / bar_height_basis / itl_definition / smoke
    for field_name, bad_val in (
        ("measurement_mode", "hw_counter"),
        ("profiler_backend", "nvml_polling_isolated"),
        ("bucket_taxonomy", "legacy_v1"),
        ("bar_height_basis", "gpu_total_ms"),
        ("itl_definition", "decode_step_only_v0"),
    ):
        mixed = _make_valid_r6_l1_sample(**{field_name: bad_val})
        with pytest.raises(ValueError, match="INC-029 plot gate failed"):
            r6_remediation_eval.assert_homogeneous_plot_records([good, mixed])

    with pytest.raises(ValueError, match="smoke=True"):
        r6_remediation_eval.assert_homogeneous_plot_records([good, _make_valid_r6_l1_sample(smoke=True)])

    with pytest.raises(ValueError, match="empty"):
        r6_remediation_eval.assert_homogeneous_plot_records([])


# ---------------------------------------------------------------------------
# 2. 0-CU R5 A3a offline recomputation matches #11 §2.4 to 4 decimals
# ---------------------------------------------------------------------------


def test_wiring_2_r5_a3a_0cu_offline_recompute_matches_spec_2_4(tmp_path: Path) -> None:
    # Verify R4_CALIBRATED_HW_PARAMS synced verbatim to NCU_CALIBRATED_HW_PARAMS
    for tag in ("l4", "a100", "g4"):
        for k in ("bw_hbm_gbs", "bw_l2_gbs", "rho_l2", "t_launch_ms"):
            assert abs(r5_ablations.R4_CALIBRATED_HW_PARAMS[tag][k] - NCU_CALIBRATED_HW_PARAMS[tag][k]) < 1e-9

    out_json = tmp_path / "a3a_recompute.json"
    rep = r5_ablations.recompute_r5_a3a_offline(out_path=out_json)
    assert out_json.is_file()
    assert rep["l_rem_values"] == [64, 256]
    assert rep["hw_param_source"] == "ncu_informed"

    # A100: 0.2500 -> 0.4000; ±20% 89.76% / 1.2930% / P95 11.5007%; ±40% 87.80% / 1.8037%
    a100 = rep["gpus"]["a100"]
    assert abs(a100["old_unscaled_oracle_dual_frac"] - 0.2500) < 1e-4
    assert abs(a100["oracle_dual_frac"] - 0.4000) < 1e-4
    a100_sw = {int(row["noise_pct"]): row for row in a100["eval_focused_20_40"]["noise_sweep"]}
    assert abs(a100_sw[20]["decision_accuracy_pct"] - 89.76) < 0.05
    assert abs(a100_sw[20]["mean_tpot_regret_pct"] - 1.2930) < 0.005
    assert abs(a100_sw[20]["p95_tpot_regret_pct"] - 11.5007) < 0.01
    assert abs(a100_sw[40]["decision_accuracy_pct"] - 87.80) < 0.05
    assert abs(a100_sw[40]["mean_tpot_regret_pct"] - 1.8037) < 0.005

    # RTX PRO 6000 Blackwell (g4): 0.5625 -> 0.6562; ±20% 89.73% / 1.0365% / P95 8.7701%
    g4 = rep["gpus"]["g4"]
    assert abs(g4["old_unscaled_oracle_dual_frac"] - 0.5625) < 1e-4
    assert abs(g4["oracle_dual_frac"] - 0.6562) < 1e-4
    g4_sw = {int(row["noise_pct"]): row for row in g4["eval_focused_20_40"]["noise_sweep"]}
    assert abs(g4_sw[20]["decision_accuracy_pct"] - 89.73) < 0.05
    assert abs(g4_sw[20]["mean_tpot_regret_pct"] - 1.0365) < 0.005
    assert abs(g4_sw[20]["p95_tpot_regret_pct"] - 8.7701) < 0.01
    assert abs(g4_sw[40]["decision_accuracy_pct"] - 87.66) < 0.05
    assert abs(g4_sw[40]["mean_tpot_regret_pct"] - 1.7742) < 0.005

    # L4 archived separately
    l4 = rep["gpus"]["l4"]
    assert abs(l4["old_unscaled_oracle_dual_frac"] - 0.7976) < 1e-4
    assert abs(l4["oracle_dual_frac"] - 0.9167) < 1e-4


# ---------------------------------------------------------------------------
# 3. w5_mixed_2guard_t1 three-GPU specs, wave separation & #13 guardrails
# ---------------------------------------------------------------------------


def test_wiring_3_w5_mixed_2guard_t1_specs_and_guardrails_13() -> None:
    expected = {
        "l4":   {"n": 31, "mc": 5,  "lp": 1024, "suf": 5536, "pool": 12, "np": 5,  "v_prefs": 1},
        "a100": {"n": 54, "mc": 10, "lp": 4096, "suf": 6464, "pool": 30, "np": 9,  "v_prefs": 2},
        "g4":   {"n": 136, "mc": 28, "lp": 8192, "suf": 6464, "pool": 72, "np": 20, "v_prefs": 4},
    }
    for tag, exp in expected.items():
        specs, prefs, meta = r6_remediation_eval.build_w5_mixed_2guard_t1_specs(
            tag, seed=42, synthetic=False, include_oracle_hint=False
        )
        assert len(specs) == exp["n"]
        assert meta["chunk_size"] == 1024, f"[{tag}] must enforce unified chunk_size=1024 (no 512 hack!)"
        assert meta["physical_page_size"] == 128
        assert meta["max_conc"] == exp["mc"]
        assert meta["prefix_len"] == exp["lp"]
        assert meta["max_suffix_len"] == exp["suf"]
        assert meta["fixed_pool_chunks"] == exp["pool"]
        assert len(prefs) == exp["np"]

        # Verify strict anti-Oracle isolation (None when include_oracle_hint=False)
        assert all(s.expected_remaining_steps is None for s in specs)
        specs_or, _, _ = r6_remediation_eval.build_w5_mixed_2guard_t1_specs(
            tag, seed=42, synthetic=False, include_oracle_hint=True
        )
        assert all(s.expected_remaining_steps == s.max_new_tokens for s in specs_or)

        # Verify every Class V prefix has fanout == 2 and zero temporal overlap (v_max_ba == 1)
        v_by_pk: Dict[Any, List[Any]] = {}
        for s in specs:
            if s.prefix_key is not None and str(s.prefix_key[-1]).startswith("p_V"):
                v_by_pk.setdefault(s.prefix_key, []).append(s)
        assert len(v_by_pk) == exp["v_prefs"]
        for pk, v_reqs in v_by_pk.items():
            assert len(v_reqs) == 2, f"[{tag}] {pk} must have fanout=2 for AutoPromo"
            v_reqs.sort(key=lambda r: r.arrival_step)
            assert v_reqs[1].arrival_step > v_reqs[0].arrival_step + v_reqs[0].max_new_tokens, (
                f"[{tag}] {pk} V waves overlap! {v_reqs[0].arrival_step}+{v_reqs[0].max_new_tokens} >= {v_reqs[1].arrival_step}"
            )

    # Verify #13 Guardrails #1 and #2 + #98 pre-Blackwell staging margins
    assert r6_remediation_eval.W5_MINFEAS_POOLS_CHUNKS["l4"] == {"dualpage_autopromo": 27}
    assert "dp_ca_wo_b2" not in r6_remediation_eval.W5_MINFEAS_POOLS_CHUNKS["l4"]
    assert r6_remediation_eval.W5_MINFEAS_POOLS_CHUNKS["a100"]["dualpage_autopromo"] == 64
    assert r6_remediation_eval.W5_MINFEAS_POOLS_CHUNKS["a100"]["dp_ca_wo_b2"] == 55
    assert r6_remediation_eval.W5_MINFEAS_POOLS_CHUNKS["g4"]["dualpage_autopromo"] == 179
    assert r6_remediation_eval.W5_MINFEAS_POOLS_CHUNKS["g4"]["dp_ca_wo_b2"] == 136
    # Verify #98 ShareGPT-Boundary expanded pools & Blackwell QPS + default --pllm-dtypes fp32
    sg_a100 = r6_remediation_eval.B2_WORKLOAD_CONFIGS["ShareGPT-Boundary"]["a100"]
    sg_g4 = r6_remediation_eval.B2_WORKLOAD_CONFIGS["ShareGPT-Boundary"]["g4"]
    assert sg_a100["dp_pool_chunks"] == 26 and sg_a100["auto_pool_chunks"] == 26
    assert sg_g4["dp_pool_chunks"] == 34 and sg_g4["auto_pool_chunks"] == 34
    assert tuple(sg_g4["qps_list"]) == (2.0, 4.0, 6.0, 10.0, 14.0)
    assert r6_remediation_eval.parse_args(["--stage", "b1_h2h"]).pllm_dtypes == "fp32"


# ---------------------------------------------------------------------------
# 4. B-2 148 symmetric core runs/GPU & Code-Agent-LongFork anti-truncation
# ---------------------------------------------------------------------------


def test_wiring_4_b2_148_symmetric_jobs_and_no_3072_truncation() -> None:
    for tag in ("a100", "g4"):
        core_jobs = r6_remediation_eval.enumerate_b2_jobs(tag, include_autopromo_same_pool_ref=False)
        assert len(core_jobs) == 148, f"[{tag}] expected 148 symmetric B-2 runs, got {len(core_jobs)}"
        by_wl: Dict[str, int] = {}
        for j in core_jobs:
            by_wl[j["workload"]] = by_wl.get(j["workload"], 0) + 1
        assert by_wl == {
            "Tree-Agent-Divergent": 60,
            "Code-Agent-LongFork": 48,
            "ShareGPT-Boundary": 40,
        }
        # Verify Code-Agent-LongFork is NOT truncated at 3072 and has extended 4c/6c gen lengths
        specs_ca, _, meta_ca = r6_remediation_eval.build_b2_workload_specs(
            "Code-Agent-LongFork", tag, qps=1.0, seed=42, num_reqs=100, synthetic=False
        )
        assert len(specs_ca) == 100
        assert meta_ca["max_suffix_prompt_observed"] == 6160 > 3072
        assert meta_ca["resolved_max_suffix_cap"] == 6464
        gens_4c = [s.max_new_tokens for s in specs_ca if (len(s.prompt_ids) - meta_ca["prefix_len"]) == 4112]
        gens_6c = [s.max_new_tokens for s in specs_ca if (len(s.prompt_ids) - meta_ca["prefix_len"]) == 6160]
        assert gens_4c and min(gens_4c) >= 96 and max(gens_4c) <= 128
        assert gens_6c and min(gens_6c) >= 128 and max(gens_6c) <= 160

    # Verify A100 Code-Agent cow_pllm_fp32 expected OOM exemption
    a100_jobs = r6_remediation_eval.enumerate_b2_jobs("a100", include_autopromo_same_pool_ref=False)
    for j in a100_jobs:
        if j["workload"] == "Code-Agent-LongFork" and j["baseline"] == "cow_pllm_fp32":
            assert j["expected_oom_allowed"] is True
        elif j["baseline"] == "dp_ca_skirental":
            assert j["expected_oom_allowed"] is False

    # Cross-process determinism: same seed MUST produce identical B-2 specs across different PYTHONHASHSEEDs!
    import os
    import subprocess

    probe_code = (
        "import sys; sys.path.insert(0, 'experiments'); sys.path.insert(0, 'src'); "
        "import r6_remediation_eval as r6; "
        "specs, _, _ = r6.build_b2_workload_specs('Code-Agent-LongFork', 'a100', qps=1.0, seed=42, num_reqs=8, synthetic=False); "
        "print([(s.arrival_time_ms, len(s.prompt_ids), s.max_new_tokens) for s in specs])"
    )
    env1 = dict(os.environ, PYTHONHASHSEED="1")
    env2 = dict(os.environ, PYTHONHASHSEED="2")
    out1 = subprocess.check_output([sys.executable, "-c", probe_code], cwd=str(DUALPAGE_ROOT), env=env1, text=True).strip()
    out2 = subprocess.check_output([sys.executable, "-c", probe_code], cwd=str(DUALPAGE_ROOT), env=env2, text=True).strip()
    assert out1 == out2, (
        "build_b2_workload_specs is NOT deterministic across Python processes (salted hash(workload_name)!): "
        f"seed1={out1} != seed2={out2}"
    )


# ---------------------------------------------------------------------------
# 5. R4 VALID_MEASUREMENT_MODES & INC-028 --smoke guard
# ---------------------------------------------------------------------------


def test_wiring_5_r4_valid_measurement_modes_and_inc028_smoke_guard() -> None:
    assert r4_slo_goodput_and_telemetry.VALID_MEASUREMENT_MODES == frozenset(
        {"clean_timing", "hw_counter", "overhead_audit"}
    )
    pdef_smoke = {"max_suffix_cap": 1536, "max_gen_cap": 128}
    pdef_full = {"max_suffix_cap": 3072, "max_gen_cap": 256}

    # INC-028: --smoke with main-experiment scale (num_reqs >= 50) & implicit caps MUST raise
    with pytest.raises(ValueError, match="INC-028"):
        r4_slo_goodput_and_telemetry.resolve_caps_and_guard_smoke(
            is_full=False,
            is_smoke=True,
            synthetic=False,
            num_reqs=100,
            max_suffix_cap=None,
            max_gen_cap=None,
            pdef=pdef_smoke,
        )

    # Cannot pass both --full and --smoke
    with pytest.raises(ValueError, match="Cannot specify both"):
        r4_slo_goodput_and_telemetry.resolve_caps_and_guard_smoke(
            is_full=True,
            is_smoke=True,
            synthetic=False,
            num_reqs=100,
            max_suffix_cap=None,
            max_gen_cap=None,
            pdef=pdef_full,
        )

    # Valid --full main run resolves smoke_flag=False and explicit caps
    prof, smk, suf_cap, gen_cap = r4_slo_goodput_and_telemetry.resolve_caps_and_guard_smoke(
        is_full=True,
        is_smoke=False,
        synthetic=False,
        num_reqs=100,
        max_suffix_cap=6464,
        max_gen_cap=160,
        pdef=pdef_full,
    )
    assert prof == "full" and smk is False and suf_cap == 6464 and gen_cap == 160


# ---------------------------------------------------------------------------
# 6. Real w5 caller wiring across policies (incl. fixed_k2 with expected_remaining_steps=None!)
# ---------------------------------------------------------------------------


def test_wiring_6_real_w5_policies_end_to_end_including_fixed_k2() -> None:
    """Calls real `r6_remediation_eval._build_r6_engine` -> `_run_driver_pass` -> `build_r6_l1_record`
    across `dp_ca_skirental`, `dp_ca_oracle`, `fixed_k2`, `dualpage_autopromo`, and `cow_pllm_fp32`,
    plus verifies `fixed_k` decode-time commit does NOT crash when `expected_remaining_steps=None`.
    """
    device = torch.device("cpu")
    dtype = torch.float32
    torch.manual_seed(77)
    model, base_cfg, conv_w, proj_w, _ = load_shared_qwen3(
        "synthetic", device, dtype, synthetic=True, load_ttt_weights=False
    )
    hw_params = get_ncu_calibrated_hw_params("a100")

    for pol_name in ("dp_ca_skirental", "dp_ca_oracle", "fixed_k2", "dualpage_autopromo", "cow_pllm_fp32"):
        pspec = r6_remediation_eval.W5_POLICY_SPECS[pol_name]
        specs, common_prefs, meta = r6_remediation_eval.build_w5_mixed_2guard_t1_specs(
            "l4",
            seed=42,
            synthetic=True,
            include_oracle_hint=bool(pspec["include_oracle_hint"]),
        )
        # Keep only first 6 requests to run quickly while exercising prefix mount + multi-chunk commits
        specs_sub = list(specs[:6])
        if pol_name == "fixed_k2":
            # Also include a 1-chunk suffix request that crosses chunk 2 during decode with expected_remaining_steps=None!
            from dualpage.serving_engine import RequestSpec as _ReqSpec

            c_s = int(meta["chunk_size"])
            p0_key = next(iter(common_prefs.keys()))
            p0_ids = common_prefs[p0_key]
            specs_sub.append(
                _ReqSpec(
                    req_id=999,
                    prefix_key=p0_key,
                    prompt_ids=p0_ids + [201 + j for j in range(2 * c_s - 2)],  # 1c + (c-2) -> commits chunk 2 at step 2!
                    max_new_tokens=5,
                    arrival_step=0,
                    expected_remaining_steps=None,
                )
            )
        eng = r6_remediation_eval._build_r6_engine(
            model=model,
            base_cfg=base_cfg,
            conv_w=conv_w,
            proj_w=proj_w,
            backend=str(pspec["backend"]),
            promotion_policy=str(pspec["promotion_policy"]),
            cost_aware_mode=str(pspec["cost_aware_mode"]),
            hw_params=hw_params,
            chunk_size=int(meta["chunk_size"]),
            physical_page_size=int(meta["physical_page_size"]),
            max_conc=int(meta["max_conc"]),
            num_prefixes=int(meta["n_prefixes"]),
            prefix_len=int(meta["prefix_len"]),
            max_suffix_len=int(meta["max_suffix_len"]),
            pool_chunks=24,
            device=device,
            dtype=dtype,
            alpha_sr=1.0,
            fixed_merge_k=int(pspec["fixed_merge_k"]),
            auto_promote_shared_prefix=bool(pspec["auto_promote_shared_prefix"]),
            enable_crossover_guard=bool(pspec["enable_crossover_guard"]),
            enable_vram_guard=bool(pspec["enable_vram_guard"]),
            enable_pool_fasttrack_guard=bool(pspec["enable_pool_fasttrack_guard"]),
            enable_amortization_guard=bool(pspec["enable_amortization_guard"]),
            use_calibrated_amortization=bool(pspec["use_calibrated_amortization"]),
        )
        dres = r6_remediation_eval._run_driver_pass(
            eng,
            specs_sub,
            common_prefs,
            max_conc=int(meta["max_conc"]),
            arrival_mode="logical_step",
            auto_promote_shared_prefix=bool(pspec["auto_promote_shared_prefix"]),
            use_live_vram_util=False,
            use_calibrated_amortization=bool(pspec["use_calibrated_amortization"]),
            use_cuda_graph=False,
            use_prefill_cuda_graph=False,
            chunked_suffix_prefill_tokens=0,
            max_prefill_tokens_per_step=0,
            measurement_mode="clean_timing",
            device=device,
            lazy_prefix_mount=True,
            smoke=False,
            resolved_max_suffix_cap=int(meta["resolved_max_suffix_cap"]),
            resolved_max_gen_cap=int(meta["resolved_max_gen_cap"]),
        )
        assert dres["completed_requests"] == len(specs_sub), f"[{pol_name}] incomplete!"
        if pol_name == "fixed_k2":
            assert dres["promotions"] >= 1, "fixed_k2 did not promote decode-time 2-chunk request!"
        if pol_name == "cow_pllm_fp32":
            assert dres["cow_snapshot_bytes_peak"] == 0

        emet = r6_remediation_eval._extract_engine_cg_cow_pllm_metrics(eng)
        rec = r6_remediation_eval.build_r6_l1_record(
            record_key=f"wiring_{pol_name}",
            stage="g3_controller",
            gpu_tag="l4",
            smoke=False,
            config=eng.config,
            concurrency_scale=int(meta["max_conc"]),
            measurement_mode="clean_timing",
            resolved_max_suffix_cap=int(meta["resolved_max_suffix_cap"]),
            resolved_max_gen_cap=int(meta["resolved_max_gen_cap"]),
            driver_res=dres,
            eng_metrics=emet,
            allow_smoke_validation=False,
        )
        assert r6_remediation_eval.validate_r6_l1_record(rec, allow_smoke=False) == []


# ---------------------------------------------------------------------------
# 7. Real r3_pllm_head2head local continuous trial across all 4 regimes & backends
# ---------------------------------------------------------------------------


def test_wiring_7_real_r3_pllm_head2head_all_4_regimes_and_backends() -> None:
    """Calls real `r3_pllm_head2head._run_one_local_continuous_trial` across `disjoint`,
    `pc=0`, `pc=1`, `pc=2` and across `dualpage` (`auto_promo` & `always_dual`),
    `cow_pllm_fp32`, and `cow_rw_ttt_bf16` (catches `detach_owner=True` + `fork_request(0, rid)`!).
    """
    device = torch.device("cpu")
    dtype = torch.float32
    torch.manual_seed(99)
    model, base_cfg, conv_w, proj_w, _ = load_shared_qwen3(
        "synthetic", device, dtype, synthetic=True, load_ttt_weights=False
    )
    c = base_cfg.chunk_size  # 16
    bsz = 2
    max_new = 5

    for backend, pol, auto_promo in (
        ("dualpage", "always_dual", True),
        ("dualpage", "always_dual", False),
        ("cow_pllm_fp32", "always_primal", False),
        ("cow_rw_ttt_bf16", "always_primal", False),
    ):
        for prompt_mode, pref_len, suf_len in (
            ("disjoint", 0, 2 * c),
            ("pc0", 2 * c, 0),
            ("pc1", 2 * c, c),
            ("pc2", 2 * c, 2 * c),
        ):
            use_shared = prompt_mode != "disjoint"
            cfg = DualPageConfig.tiny_test(
                d_model=base_cfg.d_model,
                d_ff=base_cfg.d_ff,
                num_hidden_layers=base_cfg.num_hidden_layers,
                ttt_layers=base_cfg.ttt_layers,
                chunk_size=c,
                physical_page_size=c,
                page_pool_size=64,
                anchor_pool_size=12,
                max_batch_size=4,
                max_pages_per_request=16,
                promotion_policy=pol,
            )
            eng = Qwen3DualPageEngine(
                model=model,
                config=cfg,
                backend=backend,
                conv_w_layers=conv_w,
                proj_w_layers=proj_w,
                max_kv_len=6 * c + 16,
                shared_prefix_only=use_shared,
                device=device,
                dtype=dtype,
            )
            if use_shared:
                eng.register_shared_prefix_cache(max_suffix_len=3 * c + 16)

            base_pref = list(range(10, 10 + pref_len))
            p_tensors = [
                torch.tensor(
                    base_pref + [100 + i * 37 + j for j in range(suf_len)],
                    device=device,
                    dtype=torch.long,
                )
                for i in range(bsz)
            ]
            out = r3_pllm_head2head._run_one_local_continuous_trial(
                eng,
                prompt_mode=prompt_mode,
                prefix_len=pref_len,
                suffix_len=suf_len,
                p_tensors=p_tensors,
                bsz=bsz,
                max_new_tokens=max_new,
                auto_promote_shared_prefix=auto_promo,
                use_cuda_graph=False,
                device=device,
            )
            assert out["ttft_ms"] >= 0.0
            assert out["decode_tpot_ms"] >= 0.0
            assert out["e2e_wall_ms"] > 0.0
            # Verify unified max_new - 1 denominator (zero off-by-1!)
            assert out["decode_steps"] == max_new - 1


# ---------------------------------------------------------------------------
# 8. Real r6_remediation_eval.py stage runners (g1_correctness & b2_slo_sweep)
# ---------------------------------------------------------------------------


def test_wiring_8_real_r6_stage_g1_correctness_and_b2_slice(tmp_path: Path) -> None:
    """Runs real `r6_remediation_eval.run_stage_g1_correctness` and a 1-job slice of
    `run_stage_b2_slo_sweep` in synthetic CPU mode and validates emitted JSONL files.
    """
    device = torch.device("cpu")
    dtype = torch.float32
    budget = WallBudget(max_seconds=300.0)

    args_g1 = r6_remediation_eval.parse_args(
        ["--stage", "g1_correctness", "--gpu-tag", "l4", "--synthetic", "--out-dir", str(tmp_path)]
    )
    res_g1 = r6_remediation_eval.run_stage_g1_correctness(
        args_g1, gpu_tag="l4", device=device, dtype=dtype, out_dir=tmp_path
    )
    assert res_g1["all_passed"] is True
    assert res_g1["aux_kernels_and_gemv"]["max_n_spills"] == 0
    # Anti-INC-028 (#48): dualpage_post_promo MUST actually promote via promote_to_primal & restore anchor!
    post_rb = res_g1["rollback_5state"]["dualpage_post_promo"]
    assert post_rb["promoted_during_spec"] is True
    assert post_rb["post_promo_anchor_id"] != post_rb["pre_anchor_id"]
    assert post_rb["restored_anchor_id"] == post_rb["pre_anchor_id"]
    assert post_rb["rollback_top1_match_rate"] == 1.0
    assert post_rb["rollback_max_logit_diff"] == 0.0
    # Static check: no vacuous `promote_request` typo anywhere in r6_remediation_eval.py
    r6_src = (DUALPAGE_ROOT / "experiments" / "r6_remediation_eval.py").read_text(encoding="utf-8")
    assert "promote_request" not in r6_src

    args_b2 = r6_remediation_eval.parse_args(
        [
            "--stage",
            "b2_slo_sweep",
            "--gpu-tag",
            "a100",
            "--synthetic",
            "--batch-slice",
            "0:1",
            "--out-dir",
            str(tmp_path),
        ]
    )
    res_b2 = r6_remediation_eval.run_stage_b2_slo_sweep(
        args_b2, gpu_tag="a100", device=device, dtype=dtype, out_dir=tmp_path, budget=budget
    )
    assert res_b2["newly_written"] == 1
    assert res_b2["batch_qc"]["l1_invalid"] == 0
    l1_file = tmp_path / "b2_slo_sweep" / "b2_slo_l1_records_a100.jsonl"
    l2_file = tmp_path / "b2_slo_sweep" / "b2_slo_l2_requests_a100.jsonl.gz"
    assert l1_file.is_file()
    assert l2_file.is_file()
    rows = [json.loads(line) for line in l1_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 1
    assert r6_remediation_eval.validate_r6_l1_record(rows[0], allow_smoke=True) == []


# ---------------------------------------------------------------------------
# 9. G2 phase-boundary & post-stage zero-lingering-reference regression test (#45/#46)
# ---------------------------------------------------------------------------


def test_wiring_9_g2_zero_lingering_engine_or_page_pool_refs_across_phases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Anti-regression gate for L4 G2 zombie-VRAM OOM (#45/#46):
    Tracks every `Qwen3DualPageEngine` and `DualPagePool` constructed inside
    `run_stage_g2_bucketed_cg` via `weakref.ref` and asserts that BEFORE every
    subsequent engine is built (Phase 1 -> Phase 2 baselines -> Phase 3) AND
    immediately after `run_stage_g2_bucketed_cg` returns, ZERO prior engines or
    `DualPagePool` instances remain strongly referenced in memory.
    """
    import gc
    import weakref
    from dualpage.manager import DualPagePool

    gc.collect()
    baseline_live_pools = sum(1 for obj in gc.get_objects() if isinstance(obj, DualPagePool))
    baseline_live_engines = sum(1 for obj in gc.get_objects() if isinstance(obj, Qwen3DualPageEngine))

    tracked: List[tuple[str, Any, Any]] = []  # (label, eng_weakref, pool_weakref_or_None)
    orig_build = r6_remediation_eval._build_r6_engine

    def _tracking_build(*args: Any, **kwargs: Any) -> Qwen3DualPageEngine:
        # Before creating engine #k, EVERY previous engine & page_pool from prior phases/baselines MUST be dead!
        gc.collect()
        alive_prev = [
            (lbl, eref() is not None, (pref is not None and pref() is not None))
            for lbl, eref, pref in tracked
            if eref() is not None or (pref is not None and pref() is not None)
        ]
        assert not alive_prev, (
            f"Zombie strong references survived across G2 phase/baseline boundary before building "
            f"engine #{len(tracked) + 1} ({kwargs.get('backend')}): {alive_prev}"
        )
        eng = orig_build(*args, **kwargs)
        tb = getattr(eng, "ttt_backend", None)
        pp = getattr(tb, "page_pool", None) if tb is not None else None
        tracked.append(
            (
                f"eng#{len(tracked) + 1}:{kwargs.get('backend', 'unknown')}",
                weakref.ref(eng),
                weakref.ref(pp) if pp is not None else None,
            )
        )
        return eng

    monkeypatch.setattr(r6_remediation_eval, "_build_r6_engine", _tracking_build)

    device = torch.device("cpu")
    dtype = torch.float32
    args_g2 = r6_remediation_eval.parse_args(
        ["--stage", "g2_bucketed_cg", "--gpu-tag", "l4", "--synthetic", "--out-dir", str(tmp_path)]
    )
    res_g2 = r6_remediation_eval.run_stage_g2_bucketed_cg(
        args_g2, gpu_tag="l4", device=device, dtype=dtype, out_dir=tmp_path
    )
    assert res_g2["gate_passed"] is True
    # G2 creates Phase 1 (1) + Phase 2/3 baselines (dp_ca_skirental, cow_pllm_fp32, cow_rw_ttt_bf16) = 4 sequential engines
    assert len(tracked) >= 4, f"Expected >=4 sequential engines across G2 phases 1-3, got {len(tracked)}"

    # Immediately after run_stage_g2_bucketed_cg returns, ZERO tracked engines or pools may stay alive
    gc.collect()
    still_alive = [
        (lbl, eref() is not None, (pref is not None and pref() is not None))
        for lbl, eref, pref in tracked
        if eref() is not None or (pref is not None and pref() is not None)
    ]
    assert not still_alive, f"Lingering engine/DualPagePool references after G2 returned: {still_alive}"

    after_live_pools = sum(1 for obj in gc.get_objects() if isinstance(obj, DualPagePool))
    after_live_engines = sum(1 for obj in gc.get_objects() if isinstance(obj, Qwen3DualPageEngine))
    assert after_live_pools == baseline_live_pools
    assert after_live_engines == baseline_live_engines

