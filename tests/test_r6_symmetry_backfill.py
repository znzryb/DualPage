"""CPU unit, dry-run, schema, Track-T2 Guard-B1, and seed-outermost contract tests
for `experiments/r6_symmetry_backfill.py`.

Zero GPU, zero network downloads, and zero modifications to `src/dualpage/` or `results/`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest
import torch

import b1_checkpoint as b1
import r6_remediation_eval as r6
import r6_symmetry_backfill as bf
from dualpage import DualPageConfig
from dualpage.config import get_ncu_calibrated_hw_params
from dualpage.serving_engine import ContinuousBatchingDriver

ROOT = Path(__file__).resolve().parents[1]
ARCHIVED_A100_B2 = ROOT / "results" / "round6_remediation" / "a100" / "b2_slo_sweep" / "b2_slo_l1_records_a100.jsonl"
ARCHIVED_G4_B2 = ROOT / "results" / "round6_remediation" / "g4" / "b2_slo_sweep" / "b2_slo_l1_records_g4.jsonl"
EXPECTED_B1_SOURCE_SHA256 = "a7da569b5d73c37dfa089b876908335025ed4a8823ae9a99e7d3190e9eccdf9a"


# ---------------------------------------------------------------------------
# 1. Seed-Outermost Contract & Negative Controls
# ---------------------------------------------------------------------------


def test_seed_outermost_ordering_contract_all_b2_stages() -> None:
    # a100_tree_multiseed: 2 seeds x 2 QPS x 4 baselines = 16
    a100_tree = bf.build_stage_jobs("a100_tree_multiseed")
    assert len(a100_tree) == 16
    bf.verify_seed_outermost_order(a100_tree)
    assert [j["seed"] for j in a100_tree[:8]] == [123] * 8
    assert [j["seed"] for j in a100_tree[8:]] == [777] * 8
    assert [j["qps"] for j in a100_tree[:4]] == [0.5] * 4
    assert [j["qps"] for j in a100_tree[4:8]] == [0.75] * 4
    assert [j["baseline"] for j in a100_tree[:4]] == list(r6.B2_BASELINES)
    assert [j["baseline"] for j in a100_tree[8:12]] == list(r6.B2_BASELINES)

    # g4_b2_multiseed: 2 seeds x 4 operating points x 4 baselines = 32
    g4_ms = bf.build_stage_jobs("g4_b2_multiseed")
    assert len(g4_ms) == 32
    bf.verify_seed_outermost_order(g4_ms)
    assert [j["seed"] for j in g4_ms[:16]] == [123] * 16
    assert [j["seed"] for j in g4_ms[16:]] == [777] * 16
    for seed_offset in (0, 16):
        for op_idx, (exp_wl, exp_qps) in enumerate(bf.G4_B2_MULTISEED_OPERATING_POINTS):
            sl = g4_ms[seed_offset + op_idx * 4 : seed_offset + (op_idx + 1) * 4]
            assert [(j["workload"], j["qps"]) for j in sl] == [(exp_wl, exp_qps)] * 4
            assert [j["baseline"] for j in sl] == list(r6.B2_BASELINES)

    # a100_sharegpt_b2: 1 seed (42) x 5 QPS x 4 baselines = 20, pool=26ch
    a100_sgpt = bf.build_stage_jobs("a100_sharegpt_b2")
    assert len(a100_sgpt) == 20
    bf.verify_seed_outermost_order(a100_sgpt)
    assert all(j["pool_chunks"] == 26 and j["seed"] == 42 for j in a100_sgpt)
    for q_idx, qps in enumerate((2.0, 4.0, 6.0, 8.0, 10.0)):
        sl = a100_sgpt[q_idx * 4 : (q_idx + 1) * 4]
        assert [j["qps"] for j in sl] == [qps] * 4
        assert [j["baseline"] for j in sl] == list(r6.B2_BASELINES)


def test_verify_seed_outermost_rejects_interleaved_seeds_and_split_groups() -> None:
    # Interleaved seeds (baseline-outermost anti-pattern) MUST fail!
    bad_interleaved = [
        {"kind": "b2", "seed": 123, "workload": "Tree-Agent-Divergent", "qps": 0.5, "baseline": "dp_ca_skirental"},
        {"kind": "b2", "seed": 777, "workload": "Tree-Agent-Divergent", "qps": 0.5, "baseline": "dp_ca_skirental"},
        {"kind": "b2", "seed": 123, "workload": "Tree-Agent-Divergent", "qps": 0.5, "baseline": "dualpage_autopromo"},
    ]
    with pytest.raises(ValueError, match="Seed-outermost violation"):
        bf.verify_seed_outermost_order(bad_interleaved)

    # Split (seed, workload, qps) group MUST fail!
    bad_split = [
        {"kind": "b2", "seed": 123, "workload": "Tree-Agent-Divergent", "qps": 0.5, "baseline": "dp_ca_skirental"},
        {"kind": "b2", "seed": 123, "workload": "Tree-Agent-Divergent", "qps": 0.75, "baseline": "dp_ca_skirental"},
        {"kind": "b2", "seed": 123, "workload": "Tree-Agent-Divergent", "qps": 0.5, "baseline": "cow_pllm_fp32"},
    ]
    with pytest.raises(ValueError, match="Paired-group contiguity violation"):
        bf.verify_seed_outermost_order(bad_split)


# ---------------------------------------------------------------------------
# 2. Dry-Run Plan, Real Archived Deduplication & CU Estimates
# ---------------------------------------------------------------------------


def test_archived_dedup_exact_cell_counts_a100_and_g4(tmp_path: Path) -> None:
    assert ARCHIVED_A100_B2.is_file()
    assert ARCHIVED_G4_B2.is_file()

    a100_plan = bf.build_dry_run_plan(
        gpu_tag="a100",
        stages=bf.A100_STAGES,
        out_dir=tmp_path / "a100",
        existing_b2_path=ARCHIVED_A100_B2,
        resume=True,
        include_a3b=True,
        include_wo_b1=True,
    )
    by_stage_a100 = {s["stage"]: s for s in a100_plan["stages"]}
    assert by_stage_a100["a100_sharegpt_b2"]["total_grid_cells"] == 20
    assert by_stage_a100["a100_sharegpt_b2"]["skipped_existing_cells"] == 0
    assert by_stage_a100["a100_sharegpt_b2"]["remaining_cells"] == 20

    assert by_stage_a100["a100_b3_postfix"]["total_grid_cells"] == 7
    assert by_stage_a100["a100_b3_postfix"]["remaining_cells"] == 7
    assert by_stage_a100["a100_b3_postfix"]["pending_keys"][:2] == [
        "b3_controller_a100_w5_dp_ca_skirental_fixed30ch",
        "b3_controller_a100_w5_dp_ca_oracle_fixed30ch",
    ]

    # Exact 3 archived dp_ca_skirental multi-seed cells skipped -> 13 remaining in seed-outermost order!
    tree_plan = by_stage_a100["a100_tree_multiseed"]
    assert tree_plan["total_grid_cells"] == 16
    assert tree_plan["skipped_existing_cells"] == 3
    assert tree_plan["remaining_cells"] == 13
    s123_keys = [k for k in tree_plan["pending_keys"] if "_s123_" in k]
    s777_keys = [k for k in tree_plan["pending_keys"] if "_s777_" in k]
    assert len(s123_keys) == 6 and len(s777_keys) == 7
    assert tree_plan["pending_keys"] == s123_keys + s777_keys

    assert by_stage_a100["a100_fixed_k2_t2_stress"]["total_grid_cells"] == 3
    assert by_stage_a100["a100_fixed_k2_t2_stress"]["remaining_cells"] == 3
    assert a100_plan["totals"]["remaining_cells"] == 43
    assert a100_plan["gpu_name"] == "NVIDIA A100-SXM4-40GB"

    # Also verify --no-include-a3b / --no-include-wo-b1 trims cleanly
    a100_core = bf.build_dry_run_plan(
        gpu_tag="a100",
        stages=bf.A100_STAGES,
        out_dir=tmp_path / "a100_core",
        existing_b2_path=ARCHIVED_A100_B2,
        include_a3b=False,
        include_wo_b1=False,
    )
    assert a100_core["totals"]["remaining_cells"] == 37

    g4_plan = bf.build_dry_run_plan(
        gpu_tag="g4",
        stages=bf.G4_STAGES,
        out_dir=tmp_path / "g4",
        existing_b2_path=ARCHIVED_G4_B2,
        resume=True,
    )
    by_stage_g4 = {s["stage"]: s for s in g4_plan["stages"]}
    assert by_stage_g4["g4_b1_disjoint_8k"]["total_grid_cells"] == 5
    assert by_stage_g4["g4_b1_disjoint_8k"]["remaining_cells"] == 5
    assert by_stage_g4["g4_b2_multiseed"]["total_grid_cells"] == 32
    assert by_stage_g4["g4_b2_multiseed"]["skipped_existing_cells"] == 0
    assert by_stage_g4["g4_b2_multiseed"]["remaining_cells"] == 32
    assert g4_plan["totals"]["remaining_cells"] == 37
    assert g4_plan["gpu_name"] == "NVIDIA RTX PRO 6000 Blackwell Server Edition"

    # Combined 2-session CU estimate strictly within <= 50 CU budget
    combined_cu_meas = a100_plan["totals"]["est_cu_measured_rate"] + g4_plan["totals"]["est_cu_measured_rate"]
    combined_cu_nom = a100_plan["totals"]["est_cu_nominal_rate"] + g4_plan["totals"]["est_cu_nominal_rate"]
    assert 0.0 < combined_cu_meas < 50.0
    assert 0.0 < combined_cu_nom < 50.0


def test_cli_dry_run_no_side_effects_and_mismatch_guards(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    for tag in ("a100", "g4"):
        out_dir = tmp_path / f"dry_{tag}"
        plan = bf.main(["--gpu-tag", tag, "--dry-run", "--json", "--out-dir", str(out_dir)])
        captured = capsys.readouterr().out
        parsed = json.loads(captured)
        assert parsed["gpu_tag"] == tag
        assert parsed["totals"]["remaining_cells"] == plan["totals"]["remaining_cells"]
        # Dry-run MUST NOT create output directory or files
        assert not out_dir.exists()

    # Fail-closed GPU/stage mismatch checks
    with pytest.raises(ValueError, match="conflicts with stage"):
        bf.main(["--gpu-tag", "a100", "--stage", "g4_b1_disjoint_8k", "--dry-run"])
    with pytest.raises(ValueError, match="span multiple GPUs"):
        bf.main(["--stage", "a100_sharegpt_b2,g4_b2_multiseed", "--dry-run"])
    with pytest.raises(ValueError, match="max-cells-per-call"):
        bf.main(["--gpu-tag", "a100", "--max-cells-per-call", "-1", "--dry-run"])


# ---------------------------------------------------------------------------
# 3. B-1 Strict Checkpoint Pinning & Source-Digest Integrity
# ---------------------------------------------------------------------------


def test_b1_disjoint_8k_strict_command_and_source_digest_unchanged(tmp_path: Path) -> None:
    # Pin the archived Round 6 measurements separately from the current engine.
    root = ROOT / "results/round6_remediation"
    for folder in ("g4/b1_replay/shared", "g4/b1_replay/disjoint", "l4/b1_replay",
                   "symmetry_backfill/g4/g4_b1_disjoint_8k"):
        manifest = json.loads((root / folder / "b1_manifest.json").read_text())
        assert manifest["source_sha256"] == EXPECTED_B1_SOURCE_SHA256

    # Frozen digest of the 17 engine and harness files in this release.
    assert b1.source_digest() == "00a94f2f1357cbeb8316873548b4e4a27c91bdfbea2d83ba3a06bb988d36b196"

    cmd = bf.build_b1_disjoint_8k_command(
        backends=bf.B1_DISJOINT_8K_BACKENDS,
        b1_out_dir=tmp_path / "g4_b1_disjoint_8k",
        max_batch_seconds=360.0,
        resume=True,
        synthetic=False,
    )
    assert "--strict-b1" in cmd
    assert "--revision" in cmd and cmd[cmd.index("--revision") + 1] == b1.REVISION
    assert "--model" in cmd and cmd[cmd.index("--model") + 1] == b1.MODEL_ID
    assert "--preset" in cmd and cmd[cmd.index("--preset") + 1] == "blackwell_b1"
    assert "--gpu-tag" in cmd and cmd[cmd.index("--gpu-tag") + 1] == "g4"
    assert "--skip-upstream" in cmd
    assert "--local-enforce-eager" in cmd
    assert "--prompt-modes" in cmd and cmd[cmd.index("--prompt-modes") + 1] == "disjoint"
    assert "--prompt-lens" in cmd and cmd[cmd.index("--prompt-lens") + 1] == "8192"
    assert "--batches" in cmd and cmd[cmd.index("--batches") + 1] == "32"
    assert "--dtype" in cmd and cmd[cmd.index("--dtype") + 1] == "bfloat16"
    assert "--local-backends" in cmd
    assert cmd[cmd.index("--local-backends") + 1].split(",") == list(b1.BACKENDS)

    with pytest.raises(ValueError, match="Unsupported B-1 backend"):
        bf.build_b1_disjoint_8k_command(
            backends=["rw_ttt_bf16"],
            b1_out_dir=tmp_path / "bad",
        )


def test_pinned_model_loader_verifies_12_tensors_with_stubbed_io(monkeypatch: pytest.MonkeyPatch) -> None:
    layers = list(b1.LAYERS)
    fake_conv = [torch.full((2560, 1, 5), i + 1, dtype=torch.bfloat16) for i in range(len(layers))]
    fake_proj = [torch.full((2560, 2560), i + 2, dtype=torch.bfloat16) for i in range(len(layers))]
    fake_cfg = DualPageConfig.qwen3_4b_6layer()
    calls: Dict[str, Any] = {}

    def fake_resolve(rev: str | None = None):
        calls["resolve_rev"] = rev
        return "/fake/snapshots/" + b1.REVISION, b1.REVISION

    def fake_load(path: str, device: torch.device, dtype: torch.dtype, *, synthetic: bool = False, strict_ttt: bool = False):
        calls["load_path"] = path
        calls["strict_ttt"] = strict_ttt
        return torch.nn.Identity(), fake_cfg, fake_conv, fake_proj, object()

    monkeypatch.setattr(b1, "resolve_snapshot", fake_resolve)
    monkeypatch.setattr(bf, "load_shared_qwen3", fake_load)

    loaded, prov = bf.load_pinned_backfill_model(
        model_id=b1.MODEL_ID,
        revision=b1.REVISION,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        synthetic=False,
    )
    assert calls["resolve_rev"] == b1.REVISION
    assert calls["strict_ttt"] is True
    assert prov["model"] == b1.MODEL_ID
    assert prov["model_revision"] == b1.REVISION
    assert prov["ttt_weights_verified"] is True
    expected_w = b1.verify_weights(fake_conv, fake_proj, layers)["ttt_weights_sha256"]
    assert prov["weight_sha256"] == expected_w
    assert loaded[1] is fake_cfg


# ---------------------------------------------------------------------------
# 4. Track T2 Stress Physics & Real CPU Guard-B1 vs Fixed-K2 Contract
# ---------------------------------------------------------------------------


def test_t2_fixed_k2_stress_physics_and_guard_b1_cpu_behavior(monkeypatch: pytest.MonkeyPatch) -> None:
    # A) Exact full-scale A100-40GB Track T2 physical invariants
    specs, prefixes, meta = bf.build_t2_fixed_k2_stress_specs(seed=42, synthetic=False)
    assert len(specs) == 40
    assert len(prefixes) == 12
    assert meta["track"] == "T2"
    assert meta["max_conc"] == 20
    assert meta["pool_chunks"] == 54
    assert all(cnt >= 3 for cnt in meta["prefix_fanout"].values())

    cfg_t2 = DualPageConfig.qwen3_4b_6layer(track="T2", chunk_size=1024, physical_page_size=128)
    t_star_t2 = cfg_t2.internal_t_star_bw(for_memory=True)
    assert abs(t_star_t2 - 4053.3333) < 0.05
    anc_mib = 6 * cfg_t2.internal_primal_matrix_bytes() / (1024**2)
    two_ch_mib = 6 * 2048 * cfg_t2.dual_token_mem_bytes() / (1024**2)
    assert abs((anc_mib - two_ch_mib) - 282.0) < 0.1
    # Every suffix in the stress workload is 2C (2064 tok) < T*_bw,mem(T2) = 4053.33
    assert meta["max_suffix_prompt_observed"] == 2064 < t_star_t2

    # B) Real CPU execution of Track T2 synthetic stress under simulated 85% live VRAM
    model, base_cfg, conv_w, proj_w, _tok = r6.load_shared_qwen3(
        b1.MODEL_ID, device=torch.device("cpu"), dtype=torch.float32, synthetic=True
    )
    syn_specs, syn_prefixes, syn_meta = bf.build_t2_fixed_k2_stress_specs(seed=42, synthetic=True)
    hw_params = get_ncu_calibrated_hw_params("a100")

    # Simulate 85% live VRAM pressure (matching A100-40GB steady-state 83.4% >= 80% Guard B1 threshold)
    monkeypatch.setattr(ContinuousBatchingDriver, "_poll_live_vram_util_frac", lambda self, use_live: 0.85)
    # Give tiny synthetic Track T2 a fast synthetic promotion cost so regret crosses within gen=12 steps
    syn_hw = dict(hw_params, t_promo_intercept_ms=0.0001, t_promo_slope_ms_per_chunk=0.00001, seed_promo_latency_ms=0.0001)

    outcomes: Dict[str, Dict[str, Any]] = {}
    for pol_name in ("dp_ca_skirental", "fixed_k2", "dp_ca_wo_b1"):
        pspec = r6.W5_POLICY_SPECS[pol_name]
        eng = r6._build_r6_engine(
            model=model,
            base_cfg=base_cfg,
            conv_w=conv_w,
            proj_w=proj_w,
            backend=str(pspec["backend"]),
            promotion_policy=str(pspec["promotion_policy"]),
            cost_aware_mode=str(pspec["cost_aware_mode"]),
            hw_params=syn_hw,
            chunk_size=int(syn_meta["chunk_size"]),
            physical_page_size=int(syn_meta["physical_page_size"]),
            max_conc=int(syn_meta["max_conc"]),
            num_prefixes=int(syn_meta["n_prefixes"]),
            prefix_len=int(syn_meta["prefix_len"]),
            max_suffix_len=int(syn_meta["max_suffix_len"]),
            pool_chunks=int(syn_meta["pool_chunks"]),
            device=torch.device("cpu"),
            dtype=torch.float32,
            fixed_merge_k=int(pspec["fixed_merge_k"]),
            auto_promote_shared_prefix=bool(pspec["auto_promote_shared_prefix"]),
            enable_crossover_guard=bool(pspec["enable_crossover_guard"]),
            enable_vram_guard=bool(pspec["enable_vram_guard"]),
            enable_pool_fasttrack_guard=bool(pspec["enable_pool_fasttrack_guard"]),
            enable_amortization_guard=bool(pspec["enable_amortization_guard"]),
            use_calibrated_amortization=bool(pspec["use_calibrated_amortization"]),
            track="T2",
        )
        try:
            dres = r6._run_driver_pass(
                eng,
                syn_specs,
                syn_prefixes,
                max_conc=int(syn_meta["max_conc"]),
                arrival_mode="logical_step",
                auto_promote_shared_prefix=bool(pspec["auto_promote_shared_prefix"]),
                use_live_vram_util=True,
                use_calibrated_amortization=bool(pspec["use_calibrated_amortization"]),
                use_cuda_graph=False,
                use_prefill_cuda_graph=False,
                chunked_suffix_prefill_tokens=0,
                max_prefill_tokens_per_step=0,
                measurement_mode=r6.MEASUREMENT_MODE_CLEAN_TIMING,
                device=torch.device("cpu"),
                lazy_prefix_mount=True,
                smoke=True,
                resolved_max_suffix_cap=int(syn_meta["resolved_max_suffix_cap"]),
                resolved_max_gen_cap=int(syn_meta["resolved_max_gen_cap"]),
                calibrate_t_promo_on_start=False,
            )
            r0 = dict(eng.ttt_backend._round0)
            outcomes[pol_name] = {
                "dres": dres,
                "prefill_primal_entries": int(r0["prefill_primal_entries"]),
                "internal_b": eng.config.internal_primal_bytes_per_elem,
            }
        finally:
            eng.close()

    # Track T2 uses 4-byte FP32 delta anchors internally
    for pol_name in outcomes:
        assert outcomes[pol_name]["internal_b"] == 4
        assert outcomes[pol_name]["dres"]["completed_requests"] == len(syn_specs)

    # DualPage Guard B1 MUST block 2C promotions under 85% VRAM pressure!
    assert outcomes["dp_ca_skirental"]["dres"]["guard_b_vram_blocks"] > 0
    assert outcomes["dp_ca_skirental"]["dres"]["promotions"] == 0
    # Removing Guard B1 (`dp_ca_wo_b1`) allows those promotions to go through!
    assert outcomes["dp_ca_wo_b1"]["dres"]["guard_b_vram_blocks"] == 0
    assert outcomes["dp_ca_wo_b1"]["dres"]["promotions"] > 0
    # Fixed-K2 blindly materializes private FP32 delta anchors at prefill for EVERY 2C request!
    assert outcomes["fixed_k2"]["prefill_primal_entries"] >= len(syn_specs) + len(syn_prefixes)
    assert outcomes["dp_ca_skirental"]["prefill_primal_entries"] == len(syn_prefixes)


# ---------------------------------------------------------------------------
# 5. End-to-End Synthetic CPU Execution: Schema, Batching, Resume & Provenance
# ---------------------------------------------------------------------------


def _assert_required_provenance(row: Dict[str, Any], *, expected_gpu_name: str) -> None:
    for field in ("code_git_sha", "model_revision", "weight_sha256", "gpu_name", "seed", "cell_wall_s", "total_wall_ms"):
        assert field in row, f"Missing required provenance field {field!r}"
    assert isinstance(row["code_git_sha"], str) and row["code_git_sha"].strip()
    assert isinstance(row["model_revision"], str) and row["model_revision"].strip()
    assert row["gpu_name"] == expected_gpu_name
    assert isinstance(row["seed"], int)
    assert isinstance(row["cell_wall_s"], (int, float)) and row["cell_wall_s"] >= 0.0
    assert isinstance(row["total_wall_ms"], (int, float)) and row["total_wall_ms"] >= 0.0


def test_synthetic_b2_multiseed_max_cells_resume_and_40_field_schema(tmp_path: Path) -> None:
    out_dir = tmp_path / "a100_out"
    fake_existing = tmp_path / "existing_a100_b2.jsonl"
    # Pre-seed 1 collected archived cell: (Tree-Agent-Divergent, dp_ca_skirental, q=0.5, s=123)
    fake_existing.write_text(
        json.dumps(
            {
                "record_key": "b2_a100_Tree-Agent-Divergent_dp_ca_skirental_q0.5_s123_p34ch",
                "workload": "Tree-Agent-Divergent",
                "baseline": "dp_ca_skirental",
                "qps": 0.5,
                "seed": 123,
                "status": "collected",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # Batch 1: execute 2 pending cells (must skip dp_ca_skirental q=0.5 s=123 and run autopromo + cow_pllm_fp32)
    res1 = bf.main(
        [
            "--gpu-tag",
            "a100",
            "--stage",
            "a100_tree_multiseed",
            "--out-dir",
            str(out_dir),
            "--existing-b2-jsonl",
            str(fake_existing),
            "--max-cells-per-call",
            "2",
            "--num-reqs",
            "4",
            "--synthetic",
            "--allow-smoke",
            "--resume",
        ]
    )
    assert res1["cells_executed_this_call"] == 2

    # Batch 2: resume and execute next 2 pending cells (cow_rw_ttt_bf16 q=0.5 s=123, then dp_ca_skirental q=0.75 s=123)
    res2 = bf.main(
        [
            "--gpu-tag",
            "a100",
            "--stage",
            "a100_tree_multiseed",
            "--out-dir",
            str(out_dir),
            "--existing-b2-jsonl",
            str(fake_existing),
            "--max-cells-per-call",
            "2",
            "--num-reqs",
            "4",
            "--synthetic",
            "--allow-smoke",
            "--resume",
        ]
    )
    assert res2["cells_executed_this_call"] == 2

    rec_path = bf.stage_output_paths(out_dir, "a100_tree_multiseed")["l1"]
    rows = [json.loads(line) for line in rec_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 4
    assert len({r["record_key"] for r in rows}) == 4  # zero duplicates across resume!

    # Verify exact seed-outermost order & skipped archived row
    assert [(r["seed"], r["qps"], r["baseline"]) for r in rows] == [
        (123, 0.5, "dualpage_autopromo"),
        (123, 0.5, "cow_pllm_fp32"),
        (123, 0.5, "cow_rw_ttt_bf16"),
        (123, 0.75, "dp_ca_skirental"),
    ]
    for row in rows:
        errors = r6.validate_r6_l1_record(row, allow_smoke=True, raise_on_error=False)
        assert errors == [], f"Schema errors: {errors}"
        assert row["stage"] == "b2_slo_sweep"
        assert row["backfill_stage"] == "a100_tree_multiseed"
        _assert_required_provenance(row, expected_gpu_name="NVIDIA A100-SXM4-40GB")


def test_synthetic_b3_postfix_and_t2_stress_end_to_end_schema_and_resume(tmp_path: Path) -> None:
    out_dir = tmp_path / "a100_b3_out"
    res = bf.main(
        [
            "--gpu-tag",
            "a100",
            "--stage",
            "a100_b3_postfix,a100_fixed_k2_t2_stress",
            "--no-include-a3b",
            "--max-cells-per-call",
            "4",
            "--out-dir",
            str(out_dir),
            "--synthetic",
            "--allow-smoke",
            "--resume",
        ]
    )
    assert res["cells_executed_this_call"] == 4

    # Resume for the 5th cell (dp_ca_wo_b1 of a100_fixed_k2_t2_stress)
    res2 = bf.main(
        [
            "--gpu-tag",
            "a100",
            "--stage",
            "a100_b3_postfix,a100_fixed_k2_t2_stress",
            "--no-include-a3b",
            "--max-cells-per-call",
            "4",
            "--out-dir",
            str(out_dir),
            "--synthetic",
            "--allow-smoke",
            "--resume",
        ]
    )
    assert res2["cells_executed_this_call"] == 1

    b3_path = bf.stage_output_paths(out_dir, "a100_b3_postfix")["l1"]
    b3_rows = [json.loads(l) for l in b3_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert [r["policy_name"] for r in b3_rows] == ["dp_ca_skirental", "dp_ca_oracle"]
    for row in b3_rows:
        assert r6.validate_r6_l1_record(row, allow_smoke=True) == []
        assert row["track"] == "T1"
        assert row["internal_primal_bytes_per_elem"] == 2
        _assert_required_provenance(row, expected_gpu_name="NVIDIA A100-SXM4-40GB")

    t2_path = bf.stage_output_paths(out_dir, "a100_fixed_k2_t2_stress")["l1"]
    t2_rows = [json.loads(l) for l in t2_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert [r["policy_name"] for r in t2_rows] == ["dp_ca_skirental", "fixed_k2", "dp_ca_wo_b1"]
    for row in t2_rows:
        assert r6.validate_r6_l1_record(row, allow_smoke=True) == []
        assert row["track"] == "T2"
        assert row["internal_primal_bytes_per_elem"] == 4
        _assert_required_provenance(row, expected_gpu_name="NVIDIA A100-SXM4-40GB")


def test_synthetic_g4_b1_disjoint_8k_batch_resume_and_sidecar_ledger(tmp_path: Path) -> None:
    out_dir = tmp_path / "g4_out"
    res1 = bf.main(
        [
            "--gpu-tag",
            "g4",
            "--stage",
            "g4_b1_disjoint_8k",
            "--out-dir",
            str(out_dir),
            "--max-cells-per-call",
            "2",
            "--synthetic",
            "--resume",
        ]
    )
    assert res1["cells_executed_this_call"] == 2

    res2 = bf.main(
        [
            "--gpu-tag",
            "g4",
            "--stage",
            "g4_b1_disjoint_8k",
            "--out-dir",
            str(out_dir),
            "--max-cells-per-call",
            "2",
            "--synthetic",
            "--resume",
        ]
    )
    assert res2["cells_executed_this_call"] == 2

    paths = bf.stage_output_paths(out_dir, "g4_b1_disjoint_8k")
    b1_rows = [json.loads(l) for l in paths["l1"].read_text(encoding="utf-8").splitlines() if l.strip()]
    assert [r["backend"] for r in b1_rows] == [
        "dp_ca_skirental",
        "dualpage_autopromo",
        "dualpage_always_dual",
        "cow_pllm_fp32",
    ]
    assert all(r["prompt_mode"] == "disjoint" and r["status"] == "ok" for r in b1_rows)

    # Confirm B-1 directory stays clean of wrapper sidecar files
    assert not (paths["dir"] / "g4_b1_disjoint_8k_ledger.jsonl").exists()
    assert paths["ledger"].is_file()
    ledger_rows = [json.loads(l) for l in paths["ledger"].read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(ledger_rows) == 4
    for row in ledger_rows:
        for field in ("code_git_sha", "model_revision", "weight_sha256", "gpu_name", "seed", "cell_wall_s", "e2e_wall_ms"):
            assert field in row
        assert row["status"] == "ok"
