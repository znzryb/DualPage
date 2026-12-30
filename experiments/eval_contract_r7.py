#!/usr/bin/env python3
"""Read-Only Evaluation Contract for DualPage Round 7 (Real Production Traces).

Frozen Judge-First verifier owned exclusively by the independent Verifier / Judge.
Production code (`src/dualpage/`, `real_trace_loader.py`, `r7_real_trace_eval.py`,
plotting/paper scripts) must NEVER modify this file.

Locked Specification Reference
------------------------------
- `experiments/b1_checkpoint.py` (Pinned Qwen3-4B TTT model & revision)
- `experiments/r6_remediation_eval.py` (Exact 40-field Option B v2.1 L1 schema)

CLI Modes
---------
1. `--self-test`
   Standalone 0-GPU self-test (no `torch` or `real_trace_loader` required).
   Verifies every positive synthetic fixture passes with 0 violations and EVERY
   adversarial negative canary (10 mandatory + 7 extra anti-cheat canaries)
   fails closed with non-zero violations. Exits 0 ONLY if 100% pass/caught.

2. `--stage trace_loader --traces-dir <dir>`
   Verifies raw trace SHA-256 checksums, imports `real_trace_loader.py`, and
   independently verifies `load_mooncake_slice(path, sid, target_qps=1.0)` for
   `sid in ("S1", "S2", "S3")` and `load_qwen_coder_slice(path, seed, target_qps=0.5)`
   for `seed in (42, 123, 777)`:
   - Exact raw trace SHA-256 locks.
   - Exact 0% output truncation (`spec.max_new_tokens == raw["output_length"]`,
     `len(spec.prompt_ids) == raw["input_length"]`, `in + out <= 16384`).
   - Exact experiment specification stats independently recomputed from `specs` and raw JSONL.
   - Unbiased whole-session sampling on Qwen-Coder (both single-turn and multi-turn
     sessions preserved intact, zero partial sessions).
   - Deterministic collision-free `hash_id -> tokens` bijection within valid vocab.
   - Chronological non-decreasing `arrival_time_ms` starting at `0.0`, proportional
     to raw inter-arrival structure, effective QPS within 1% of `target_qps`.

3. `--stage synthetic_e2e --out-dir <dir>`
   Validates real entry-point `r7_real_trace_eval.py --synthetic` outputs:
   - Exact 40-field L1 schema, `measurement_mode == "clean_timing"`, `n_spills == 0`,
     `cow_snapshot_bytes_peak == 0`, zero fake quota fields, anti-INC-029 homogeneity.
   - Mixed cold-start + shared-prefix execution (`cold_start_requests > 0` and
     `prefix_hit_requests > 0`), multi-turn prefix publication (`published_prefixes > 0`).
   - Symmetric LRU eviction exercised on BOTH DualPage and CoW (`lru_evictions > 0`).
   - Online Ski-Rental contrast (`promotions > 0` on `dp_ca_skirental`;
     `promotions == 0` on `dualpage_autopromo`).
   - Tight-pool survival (`dp_ca_skirental` collected) vs `pool_exhausted`
     (`dualpage_autopromo` `same_pool`) vs `safe_pool` recovery.
   - Complete L2 per-request records (`len == num_requests == completed_requests`).

4. `--stage l4_gate --out-dir <dir>`
   Validates L4 real-GPU gate outputs (`smoke == False`, pinned `MODEL_ID` &
   `REVISION`, `ttt_weights_verified == True`, `cg_replay_frac >= 0.95`,
   `n_spills == 0`, `cow_snapshot_bytes_peak == 0`, full zero-truncation
   Mooncake `S1` + Qwen-Coder `seed=42` with `promotions > 0` on Qwen-Coder
   `dp_ca_skirental`, tight-pool ablation verified, LRU evictions / bounded VRAM
   verified, L2 completeness + exact output-length replay, AND extrapolated
   dual-GPU CU `<= 94.84` hard cap).

5. `--stage first_two_batches --out-dir <dir> --gpu-tag {a100,g4}`
   Validates the first 2 batches of an A100 or RTX PRO 6000 (`g4`) run:
   - At least 1 complete knee Mooncake set (all 3 core baselines collected) +
     1 complete knee Qwen-Coder set (all 3 core baselines collected).
   - All 40 fields, pinned `model_id` / `model_revision` / `ttt_weights_sha256` /
     `git_commit` homogeneous across rows, `cg_replay_frac >= 0.95`, `n_spills == 0`,
     `cow_snapshot_bytes_peak == 0`, `promotions > 0` on Qwen-Coder `dp_ca_skirental`,
     `completed_requests == num_requests`, exact L2 counts & zero-truncation replay,
     and valid non-null NVML snapshots (`sm_clock_mhz`, `power_w`, `temp_c`).

6. `--stage full_matrix (--a100-dir <dir> --g4-dir <dir> | --gpu-dir <dir> --gpu-tag {a100,g4})`
   Validates strict 38-run/GPU (76-run dual-GPU) matrix symmetry:
   - `"Mooncake-ToolAgent"` (`18` runs/GPU): 3 non-knee QPS x `S1` x 3 core +
     1 knee QPS x `{S1, S2, S3}` x 3 core.
   - `"Qwen-Bailian-Coder"` (`20` runs/GPU): 3 non-knee QPS x `seed=42` x 3 core +
     1 knee QPS x `{42, 123, 777}` x 3 core + 2 tight-pool ablation runs of
     `dualpage_autopromo` at knee `seed=42` (`same_pool` + `safe_pool`).
   - Identical `model_id`, `model_revision`, `ttt_weights_sha256`,
     `ttt_weights_verified == True`, and anti-INC-029 homogeneity across ALL 76
     runs and both GPUs; uniform `git_commit` within each GPU, and across GPUs
     either identical `git_commit` OR cryptographically verified byte-identical
     `src/dualpage` tree + `real_trace_loader.py` blob + profile-only
     runner calibration diff via `git rev-parse` / `git diff`.
   - Zero output truncation, `smoke == False`, `measurement_mode == "clean_timing"`,
     `n_spills == 0`, `cow_snapshot_bytes_peak == 0`, `cg_replay_frac >= 0.95`
     for all collected runs, `promotions > 0` on Qwen-Coder `dp_ca_skirental`,
     NVML snapshots, and complete L2 per-request records.

Canonical Artifact & Interface Contract
---------------------------------------
1. `real_trace_loader.py`:
   - `load_mooncake_slice(path, slice_id, target_qps=1.0)` -> `(specs, common_prefixes, meta)`
     or `(specs, meta)`
   - `load_qwen_coder_slice(path, seed, target_qps=0.5)` -> `(specs, common_prefixes, meta)`
     or `(specs, meta)`
   - `meta` must include `source_sha256` (64-hex), `selected_line_indices` (0-based
     raw JSONL line indices aligned 1-to-1 with `specs`), `zero_output_truncation: True`,
     and for Qwen-Coder: `num_sessions`, `num_multi_turn_sessions`, `num_single_turn_sessions`.

2. `r7_real_trace_eval.py` output files in `--out-dir`:
   - L1 JSONL: `r7_l1_records*.jsonl` (or `*l1_records*.jsonl`)
   - L2 per-request JSONL: `r7_l2_requests*.jsonl.gz` (or `r7_l2_requests*.jsonl`)
   - L4 calibration JSON (required for `l4_gate`): `r7_l4_calibration.json` or
     `r7_l4_gate_summary.json` (top-level or `"calibration"` dict containing
     `mooncake_s1_wall_s`, `qwen_s42_wall_s`, `a100_est_cu`, `g4_est_cu`,
     `extrapolated_dual_gpu_cu`, and optional `l4_gate_cu`).
   - NVML snapshots: inline `rec["nvml_snapshot"]` (dict with `sm_clock_mhz`,
     `power_w`, `temp_c`) or top-level keys on L1 rows or `r7_nvml_snapshots*.jsonl`.

Exit Code
---------
- `0` iff ALL contract assertions pass (zero violations).
- `1` if ANY violation is detected.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import importlib.util
import json
import math
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

# ---------------------------------------------------------------------------
# Frozen Constants (Round 7 Scheme 1 + R6 Option B v2.1 + B1 Checkpoint Pins)
# ---------------------------------------------------------------------------

EXP_DIR = Path(__file__).resolve().parent
DUALPAGE_ROOT = EXP_DIR.parent
SRC_DIR = DUALPAGE_ROOT / "src"

PINNED_MODEL_ID: str = "zhongweixie/inplace-ttt-qwen3-4b-64k-ttt"
PINNED_MODEL_REVISION: str = "db3abb638f0af403413c190401e986ebe6033580"
PINNED_TTT_LAYERS: Tuple[int, ...] = (0, 6, 12, 18, 24, 30)

SCHEMA_VERSION_R6: str = "dualpage_r6_option_b_v2_1"
VALID_SCHEMA_VERSIONS: frozenset[str] = frozenset(
    {
        SCHEMA_VERSION_R6,
        "dualpage_r7_real_trace_v1",
    }
)
ITL_DEFINITION_V1: str = "e2e_tok_to_tok_v1"

MEASUREMENT_MODE_CLEAN_TIMING: str = "clean_timing"
VALID_MEASUREMENT_MODES: frozenset[str] = frozenset(
    {"clean_timing", "hw_counter", "overhead_audit"}
)
FORBIDDEN_FAKE_QUOTA_KEYS: frozenset[str] = frozenset(
    {"vram_budget_gib", "fake_vram_quota_gib"}
)
FORBIDDEN_PROFILER_BACKENDS: frozenset[str] = frozenset({"cuda_events_5bucket"})

# Exact 40 required Option B v2.1 L1 JSONL fields (8 + 3 + 6 + 10 + 13 = 40)
R6_L1_REQUIRED_FIELDS: Tuple[str, ...] = (
    # Identity & physical precision (8)
    "schema_version",
    "git_commit",
    "smoke",
    "track",
    "internal_primal_bytes_per_elem",
    "primal_bytes_per_elem",
    "concurrency_scale",
    "measurement_mode",
    # Anti-INC-029 cross-mode homogeneity metadata (3)
    "profiler_backend",
    "bucket_taxonomy",
    "bar_height_basis",
    # Truncation & dual latency definitions (6)
    "resolved_max_suffix_cap",
    "resolved_max_gen_cap",
    "itl_definition",
    "itl_p50_ms",
    "itl_p95_ms",
    "decode_step_tpot_p95_ms",
    # Controller white-box telemetry (10)
    "promotions",
    "auto_promoted_prefixes",
    "guard_a_crossover_blocks",
    "guard_a_skirental_blocks",
    "guard_b_vram_blocks",
    "guard_b_pool_fasttracks",
    "max_live_vram_util_frac",
    "t_promo_linear_ab",
    "controller_total_us_per_step",
    "controller_decision_only_us_per_step",
    # CG / CoW / pLLM / NVML / rollback / spills (13)
    "cg_replay_frac",
    "cg_bucket_replays_by_size",
    "cg_eager_fallback_steps",
    "cg_graph_pool_vram_gib",
    "cg_bucket_capture_ms",
    "cow_write_commits",
    "cow_snapshot_bytes_peak",
    "pllm_ttt_state_bytes",
    "nvml_overhead_ratio",
    "rollback_count",
    "rollback_top1_match_rate",
    "rollback_max_logit_diff",
    "n_spills",
)
assert len(R6_L1_REQUIRED_FIELDS) == 40

# Physical, budget, and CG constants
MAX_CONTEXT_TOKENS: int = 16384
CHUNK_SIZE_C: int = 1024
MOONCAKE_BLOCK_SIZE: int = 512
QWEN_CODER_BLOCK_SIZE: int = 16
QWEN3_VOCAB_SIZE: int = 151936
MIN_CG_REPLAY_FRAC: float = 0.95
DUAL_GPU_CU_HARD_CAP: float = 94.84
DUAL_GPU_CU_BASELINE: float = 75.87
QPS_RELATIVE_TOLERANCE: float = 0.01
PROPORTIONAL_TS_TOLERANCE: float = 1e-4
FLOAT_STAT_TOLERANCE: float = 0.15
L4_MAX_VRAM_GIB: float = 24.0

# Exact raw production trace SHA-256 locks
RAW_TRACE_SHA256: Dict[str, str] = {
    "toolagent_trace.jsonl": (
        "48a2db1a13d3bc05e6330140c64f604ba366df20d3c9e128b5c35a01c1fa5f71"
    ),
    "qwen_coder_blksz_16.jsonl": (
        "3d74974cebb7bccb69b1ca6ea210a44d9a3033443c0271ed015327284dea1aff"
    ),
}

# Exact experiment specification ground-truth slice statistics (0% output truncation, 0 warmup)
MOONCAKE_SLICE_EXPECTATIONS: Dict[str, Dict[str, Any]] = {
    "S1": {
        "frac": 0.15,
        "num_requests": 100,
        "hits": 66,
        "tok_reuse_pct": 56.3,
        "out_mean": 126.0,
        "out_max": 726,
        "sub": 40,
        "c1_2": 26,
        "c3_plus": 0,
        "miss": 34,
    },
    "S2": {
        "frac": 0.45,
        "num_requests": 100,
        "hits": 60,
        "tok_reuse_pct": 55.2,
        "out_mean": 125.4,
        "out_max": 1434,
        "sub": 32,
        "c1_2": 28,
        "c3_plus": 0,
        "miss": 40,
    },
    "S3": {
        "frac": 0.75,
        "num_requests": 100,
        "hits": 56,
        "tok_reuse_pct": 50.3,
        "out_mean": 158.5,
        "out_max": 742,
        "sub": 36,
        "c1_2": 20,
        "c3_plus": 0,
        "miss": 44,
    },
}

QWEN_CODER_SLICE_EXPECTATIONS: Dict[int, Dict[str, Any]] = {
    42: {
        "num_sessions": 22,
        "num_multi_turn_sessions": 7,
        "num_single_turn_sessions": 15,
        "num_requests": 45,
        "hits": 18,
        "tok_reuse_pct": 41.4,
        "sub": 3,
        "c1_2": 14,
        "c3_plus": 1,
        "miss": 27,
        "out_mean": 615.8,
        "out_max": 1867,
    },
    123: {
        "num_sessions": 29,
        "num_multi_turn_sessions": 8,
        "num_single_turn_sessions": 21,
        "num_requests": 40,
        "hits": 14,
        "tok_reuse_pct": 34.8,
        "sub": 1,
        "c1_2": 8,
        "c3_plus": 5,
        "miss": 26,
        "out_mean": 751.1,
        "out_max": 6822,
    },
    777: {
        "num_sessions": 32,
        "num_multi_turn_sessions": 5,
        "num_single_turn_sessions": 27,
        "num_requests": 42,
        "hits": 11,
        "tok_reuse_pct": 23.3,
        "sub": 2,
        "c1_2": 3,
        "c3_plus": 6,
        "miss": 31,
        "out_mean": 952.1,
        "out_max": 7013,
    },
}

# Round 7 symmetric matrix specification (38 runs/GPU = 76 dual-GPU)
WORKLOAD_MOONCAKE: str = "Mooncake-ToolAgent"
WORKLOAD_QWEN_CODER: str = "Qwen-Bailian-Coder"
REQUIRED_WORKLOADS: Tuple[str, ...] = (WORKLOAD_MOONCAKE, WORKLOAD_QWEN_CODER)

WORKLOAD_TRACE_FILENAME: Dict[str, str] = {
    WORKLOAD_MOONCAKE: "toolagent_trace.jsonl",
    WORKLOAD_QWEN_CODER: "qwen_coder_blksz_16.jsonl",
}

CORE_BASELINES: frozenset[str] = frozenset(
    {"dp_ca_skirental", "cow_pllm_fp32", "cow_rw_ttt_bf16"}
)
ABLATION_BASELINE: str = "dualpage_autopromo"
ALL_VALID_BASELINES: frozenset[str] = CORE_BASELINES | frozenset({ABLATION_BASELINE})
DUALPAGE_BASELINES: frozenset[str] = frozenset({"dp_ca_skirental", ABLATION_BASELINE})
COW_BASELINES: frozenset[str] = frozenset({"cow_pllm_fp32", "cow_rw_ttt_bf16"})
ABLATION_POOL_REGIMES: frozenset[str] = frozenset({"same_pool", "safe_pool"})

MOONCAKE_SLICES: Tuple[str, ...] = ("S1", "S2", "S3")
MOONCAKE_PRIMARY_SLICE: str = "S1"
QWEN_CODER_SEEDS: Tuple[int, ...] = (42, 123, 777)
QWEN_CODER_PRIMARY_SEED: int = 42

EXPECTED_QPS_LEVELS_PER_WORKLOAD: int = 4
EXPECTED_MOONCAKE_RUNS_PER_GPU: int = 18
EXPECTED_QWEN_CODER_RUNS_PER_GPU: int = 20
EXPECTED_RUNS_PER_GPU: int = 38
EXPECTED_DUAL_GPU_RUNS: int = 76

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
HEX_COMMIT_RE = re.compile(r"^[0-9a-f]{7,40}$")


# ---------------------------------------------------------------------------
# Low-Level Type & File Helpers
# ---------------------------------------------------------------------------


def _is_finite_number(val: Any) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
    )


def _is_nonneg_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def _is_pos_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val > 0


def _is_valid_sha256(val: Any) -> bool:
    return isinstance(val, str) and bool(SHA256_RE.fullmatch(val.strip().lower()))


def _is_valid_git_commit(val: Any, *, allow_unknown: bool = False) -> bool:
    if not isinstance(val, str):
        return False
    s = val.strip()
    if not s:
        return False
    if s.lower() == "unknown":
        return allow_unknown
    return True


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _get_model_id(rec: Dict[str, Any]) -> Any:
    if "model_id" in rec and rec["model_id"] is not None:
        return rec["model_id"]
    return rec.get("model")


def _extract_trace_sha(rec: Dict[str, Any]) -> Optional[str]:
    for key in ("trace_source_sha256", "source_sha256", "raw_trace_sha256"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip().lower()
    return None


def _extract_mooncake_slice_id(rec: Dict[str, Any]) -> Optional[str]:
    for key in ("slice_id", "slice", "trace_slice", "seed"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip() in MOONCAKE_SLICE_EXPECTATIONS:
            return val.strip()
    return None


def _extract_qwen_seed(rec: Dict[str, Any]) -> Optional[int]:
    val = rec.get("seed")
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    if isinstance(val, str):
        m = re.fullmatch(r"(?:seed[_\-]?)?(\d+)", val.strip().lower())
        if m:
            return int(m.group(1))
    sval = rec.get("slice_id")
    if isinstance(sval, int) and not isinstance(sval, bool):
        return sval
    if isinstance(sval, str):
        m = re.fullmatch(r"(?:seed[_\-]?)?(\d+)", sval.strip().lower())
        if m:
            return int(m.group(1))
    return None


def _expected_slice_stats_for_record(rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    wl = rec.get("workload")
    if wl == WORKLOAD_MOONCAKE:
        sid = _extract_mooncake_slice_id(rec)
        if sid in MOONCAKE_SLICE_EXPECTATIONS:
            return MOONCAKE_SLICE_EXPECTATIONS[sid]
    elif wl == WORKLOAD_QWEN_CODER:
        sd = _extract_qwen_seed(rec)
        if sd in QWEN_CODER_SLICE_EXPECTATIONS:
            return QWEN_CODER_SLICE_EXPECTATIONS[sd]
    return None


def _qps_key(qps: Any) -> Optional[float]:
    if not _is_finite_number(qps):
        return None
    val = float(qps)
    if val <= 0.0:
        return None
    return round(val, 6)


def _load_jsonl_strict(path: Path) -> Tuple[List[Dict[str, Any]], List[str]]:
    rows: List[Dict[str, Any]] = []
    errors: List[str] = []
    try:
        text = path.read_text(encoding="utf-8")
    except Exception as exc:
        return [], [f"cannot_read_jsonl:{path}:{exc}"]
    for lineno, line in enumerate(text.splitlines(), start=1):
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError as exc:
            errors.append(f"malformed_json:{path.name}:{lineno}:{exc}")
            continue
        if not isinstance(obj, dict):
            errors.append(f"non_dict_jsonl_row:{path.name}:{lineno}")
            continue
        rows.append(obj)
    return rows, errors


def _load_jsonl_gz_or_plain_strict(path: Path) -> Tuple[List[Dict[str, Any]], List[str]]:
    rows: List[Dict[str, Any]] = []
    errors: List[str] = []
    try:
        if path.suffix == ".gz":
            with gzip.open(path, "rt", encoding="utf-8") as f:
                lines = f.read().splitlines()
        else:
            lines = path.read_text(encoding="utf-8").splitlines()
    except Exception as exc:
        return [], [f"cannot_read_l2_file:{path}:{exc}"]
    for lineno, line in enumerate(lines, start=1):
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError as exc:
            errors.append(f"malformed_l2_json:{path.name}:{lineno}:{exc}")
            continue
        if not isinstance(obj, dict):
            errors.append(f"non_dict_l2_row:{path.name}:{lineno}")
            continue
        rows.append(obj)
    return rows, errors


def _discover_stage_artifacts(out_dir: Path) -> Dict[str, Any]:
    """Discover L1 JSONL, L2 JSONL(.gz), NVML snapshots, calibration & manifest files."""
    errors: List[str] = []
    if not out_dir.is_dir():
        return {
            "l1_files": [],
            "l2_files": [],
            "nvml_files": [],
            "json_files": [],
            "l1_records": [],
            "l2_by_rk": {},
            "nvml_by_rk": {},
            "calibration": None,
            "manifests": [],
            "errors": [f"out_dir_not_found:{out_dir}"],
        }

    # Search root and direct subdirectories (depth <= 2) deterministically
    candidates: List[Path] = sorted(
        p for p in out_dir.rglob("*") if p.is_file() and len(p.relative_to(out_dir).parts) <= 2
    )

    l1_files: List[Path] = []
    l2_files: List[Path] = []
    nvml_files: List[Path] = []
    json_files: List[Path] = []

    for p in candidates:
        name = p.name.lower()
        if name.endswith(".jsonl") and ("l1" in name or name in ("records.jsonl", "r7_records.jsonl")):
            l1_files.append(p)
        elif (name.endswith(".jsonl.gz") or name.endswith(".jsonl")) and (
            "l2" in name or "per_request" in name or "requests" in name
        ):
            l2_files.append(p)
        elif name.endswith(".jsonl") and "nvml" in name:
            nvml_files.append(p)
        elif name.endswith(".json"):
            json_files.append(p)

    # Fallback: if no file explicitly contained "l1", pick remaining non-l2/non-nvml .jsonl
    if not l1_files:
        for p in candidates:
            name = p.name.lower()
            if name.endswith(".jsonl") and p not in l2_files and p not in nvml_files:
                l1_files.append(p)

    l1_records: List[Dict[str, Any]] = []
    for f in l1_files:
        rows, errs = _load_jsonl_strict(f)
        l1_records.extend(rows)
        errors.extend(errs)

    l2_by_rk: Dict[str, List[Dict[str, Any]]] = {}
    for f in l2_files:
        rows, errs = _load_jsonl_gz_or_plain_strict(f)
        errors.extend(errs)
        for row in rows:
            rk = row.get("record_key")
            if isinstance(rk, str) and rk:
                l2_by_rk.setdefault(rk, []).append(row)
            else:
                errors.append(f"l2_row_missing_record_key:{f.name}")

    nvml_by_rk: Dict[str, List[Dict[str, Any]]] = {}
    for f in nvml_files:
        rows, errs = _load_jsonl_strict(f)
        errors.extend(errs)
        for row in rows:
            rk = row.get("record_key")
            if isinstance(rk, str) and rk:
                nvml_by_rk.setdefault(rk, []).append(row)

    calibration: Optional[Dict[str, Any]] = None
    manifests: List[Dict[str, Any]] = []
    for jf in json_files:
        try:
            payload = json.loads(jf.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"malformed_json_file:{jf.name}:{exc}")
            continue
        if not isinstance(payload, dict):
            continue
        manifests.append(payload)
        jname = jf.name.lower()
        if "calibrat" in jname:
            calibration = payload
        elif isinstance(payload.get("calibration"), dict) and calibration is None:
            calibration = payload["calibration"]
        elif "extrapolated_dual_gpu_cu" in payload and calibration is None:
            calibration = payload

    return {
        "l1_files": l1_files,
        "l2_files": l2_files,
        "nvml_files": nvml_files,
        "json_files": json_files,
        "l1_records": l1_records,
        "l2_by_rk": l2_by_rk,
        "nvml_by_rk": nvml_by_rk,
        "calibration": calibration,
        "manifests": manifests,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Stage 0 Pure Validators: Raw Trace Stats, Bijection, Sessions, Schedule
# ---------------------------------------------------------------------------


def _spec_attr(spec: Any, name: str, default: Any = None) -> Any:
    if isinstance(spec, dict):
        return spec.get(name, default)
    return getattr(spec, name, default)


def _unpack_trace_slice_result(
    result: Any,
) -> Tuple[List[Any], Dict[Any, List[int]], Dict[str, Any]]:
    """Accept `(specs, common_prefixes, meta)`, `(specs, meta)`, or dict/dataclass."""
    if isinstance(result, tuple):
        if len(result) == 3:
            specs, common_prefixes, meta = result
            return list(specs), dict(common_prefixes or {}), dict(meta or {})
        if len(result) == 2:
            specs, meta = result
            return list(specs), {}, dict(meta or {})
        raise ValueError(f"Unexpected tuple length {len(result)} from trace loader")
    if isinstance(result, dict):
        return (
            list(result.get("specs", [])),
            dict(result.get("common_prefixes") or {}),
            dict(result.get("meta") or {}),
        )
    specs = getattr(result, "specs", None)
    meta = getattr(result, "meta", None)
    cp = getattr(result, "common_prefixes", None)
    if specs is not None and meta is not None:
        return list(specs), dict(cp or {}), dict(meta)
    raise ValueError(f"Unsupported trace loader return type: {type(result).__name__}")


def compute_c1024_trace_stats(specs: Sequence[Any]) -> Dict[str, Any]:
    """Independently compute cold-start C=1024 prefix hit, 4-state fork & output stats."""
    seen_prefixes: Set[Tuple[Tuple[int, ...], ...]] = set()
    hits = 0
    sub = 0
    c1_2 = 0
    c3_plus = 0
    miss = 0
    total_input_tokens = 0
    total_reused_tokens = 0
    outputs: List[int] = []

    for spec in specs:
        prompt_ids = _spec_attr(spec, "prompt_ids") or []
        max_new = int(_spec_attr(spec, "max_new_tokens", 0) or 0)
        in_len = len(prompt_ids)
        total_input_tokens += in_len
        outputs.append(max_new)

        n_full_chunks = in_len // CHUNK_SIZE_C
        chunks = tuple(
            tuple(prompt_ids[k * CHUNK_SIZE_C : (k + 1) * CHUNK_SIZE_C])
            for k in range(n_full_chunks)
        )

        matched_chunks = 0
        for p in range(n_full_chunks, 0, -1):
            if chunks[:p] in seen_prefixes:
                matched_chunks = p
                break

        if matched_chunks > 0:
            hits += 1
            reused_toks = matched_chunks * CHUNK_SIZE_C
            total_reused_tokens += reused_toks
            suffix_len = in_len - reused_toks
            suf_chunks = suffix_len // CHUNK_SIZE_C
            if suf_chunks == 0:
                sub += 1
            elif suf_chunks <= 2:
                c1_2 += 1
            else:
                c3_plus += 1
        else:
            miss += 1

        for p in range(1, n_full_chunks + 1):
            seen_prefixes.add(chunks[:p])

    n = len(specs)
    tok_reuse_pct = (
        100.0 * float(total_reused_tokens) / float(total_input_tokens)
        if total_input_tokens > 0
        else 0.0
    )
    out_mean = sum(outputs) / float(n) if n > 0 else 0.0
    out_max = max(outputs) if outputs else 0
    return {
        "num_requests": n,
        "hits": hits,
        "tok_reuse_pct": tok_reuse_pct,
        "out_mean": out_mean,
        "out_max": out_max,
        "sub": sub,
        "c1_2": c1_2,
        "c3_plus": c3_plus,
        "miss": miss,
        "total_input_tokens": total_input_tokens,
        "total_reused_tokens": total_reused_tokens,
    }


def verify_hash_id_bijection(
    specs: Sequence[Any],
    raw_rows: Sequence[Dict[str, Any]],
    *,
    block_size: int,
    global_hid_to_block: Dict[Any, Tuple[int, ...]],
    global_block_to_hid: Dict[Tuple[int, ...], Any],
    vocab_limit: int = QWEN3_VOCAB_SIZE,
    label: str = "trace",
) -> List[str]:
    """Verify deterministic, collision-free `hash_id -> tokens` mapping & valid vocab."""
    errors: List[str] = []
    if len(specs) != len(raw_rows):
        return [f"{label}:spec_raw_len_mismatch:{len(specs)}!={len(raw_rows)}"]

    partial_checks: List[Tuple[Any, Tuple[int, ...], int]] = []
    for req_idx, (spec, raw) in enumerate(zip(specs, raw_rows)):
        prompt_ids = _spec_attr(spec, "prompt_ids")
        if not isinstance(prompt_ids, (list, tuple)) or len(prompt_ids) == 0:
            errors.append(f"{label}:req[{req_idx}]:empty_or_invalid_prompt_ids")
            continue
        # Validate vocab range and integer type
        bad_tok = next(
            (
                t
                for t in prompt_ids
                if not isinstance(t, int)
                or isinstance(t, bool)
                or t < 0
                or t >= vocab_limit
            ),
            None,
        )
        if bad_tok is not None:
            errors.append(
                f"{label}:req[{req_idx}]:invalid_token_id:{bad_tok!r} (vocab_limit={vocab_limit})"
            )
            continue

        raw_hids = raw.get("hash_ids")
        if not isinstance(raw_hids, list):
            errors.append(f"{label}:req[{req_idx}]:raw_missing_hash_ids")
            continue

        n_full = min(len(prompt_ids) // block_size, len(raw_hids))
        for b in range(n_full):
            hid = raw_hids[b]
            blk = tuple(prompt_ids[b * block_size : (b + 1) * block_size])
            if hid in global_hid_to_block:
                if global_hid_to_block[hid] != blk:
                    errors.append(
                        f"{label}:req[{req_idx}]:nondeterministic_hash_id:{hid!r}"
                    )
                    break
            else:
                if blk in global_block_to_hid and global_block_to_hid[blk] != hid:
                    errors.append(
                        f"{label}:req[{req_idx}]:hash_id_token_collision:"
                        f"{hid!r}_vs_{global_block_to_hid[blk]!r}"
                    )
                    break
                global_hid_to_block[hid] = blk
                global_block_to_hid[blk] = hid

        rem_start = n_full * block_size
        if rem_start < len(prompt_ids) and n_full < len(raw_hids):
            tail_hid = raw_hids[n_full]
            tail_toks = tuple(prompt_ids[rem_start:])
            partial_checks.append((tail_hid, tail_toks, req_idx))

    for tail_hid, tail_toks, req_idx in partial_checks:
        if tail_hid in global_hid_to_block:
            full_blk = global_hid_to_block[tail_hid]
            if full_blk[: len(tail_toks)] != tail_toks:
                errors.append(
                    f"{label}:req[{req_idx}]:tail_block_mismatch_for_hash_id:{tail_hid!r}"
                )
    return errors


def verify_arrival_schedule(
    specs: Sequence[Any],
    raw_timestamps: Sequence[float],
    *,
    target_qps: float,
    label: str = "trace",
) -> List[str]:
    """Verify non-decreasing `arrival_time_ms` starting at 0, proportional scaling & QPS."""
    errors: List[str] = []
    n = len(specs)
    if n < 2:
        return [f"{label}:too_few_requests_for_schedule:{n}"]
    if len(raw_timestamps) != n:
        return [f"{label}:raw_ts_len_mismatch:{len(raw_timestamps)}!={n}"]

    arr_ms: List[float] = []
    for i, spec in enumerate(specs):
        val = _spec_attr(spec, "arrival_time_ms")
        if not _is_finite_number(val) or float(val) < 0.0:
            errors.append(f"{label}:req[{i}]:invalid_arrival_time_ms:{val!r}")
            return errors
        arr_ms.append(float(val))

    if abs(arr_ms[0]) > 1e-6:
        errors.append(f"{label}:arrival_must_start_at_zero:got_{arr_ms[0]}")

    for i in range(1, n):
        if arr_ms[i] < arr_ms[i - 1] - 1e-9:
            errors.append(
                f"{label}:non_monotonic_arrival_time_ms:idx={i}:{arr_ms[i]}<{arr_ms[i-1]}"
            )
            break

    span_s = arr_ms[-1] / 1000.0
    if span_s <= 0.0:
        errors.append(f"{label}:zero_arrival_span_ms")
        return errors

    # Accept either (n-1)/span_s or n/span_s effective QPS definition within 1%
    qps_nm1 = float(n - 1) / span_s
    qps_n = float(n) / span_s
    rel_err = min(abs(qps_nm1 - target_qps), abs(qps_n - target_qps)) / float(target_qps)
    if rel_err > QPS_RELATIVE_TOLERANCE:
        errors.append(
            f"{label}:effective_qps_mismatch:target={target_qps}, "
            f"qps_nm1={qps_nm1:.4f}, qps_n={qps_n:.4f} (rel_err={rel_err:.4f} > {QPS_RELATIVE_TOLERANCE})"
        )

    # Verify strict proportional scaling to raw timestamps (zero synthetic rewriting)
    raw_t0 = float(raw_timestamps[0])
    raw_span = float(raw_timestamps[-1]) - raw_t0
    if raw_span > 0.0:
        max_ratio_err = 0.0
        for i in range(n):
            exp_ratio = (float(raw_timestamps[i]) - raw_t0) / raw_span
            act_ratio = arr_ms[i] / arr_ms[-1]
            diff = abs(act_ratio - exp_ratio)
            if diff > max_ratio_err:
                max_ratio_err = diff
        if max_ratio_err > PROPORTIONAL_TS_TOLERANCE:
            errors.append(
                f"{label}:non_proportional_timestamp_scaling:max_ratio_err={max_ratio_err:.6f}"
            )
    return errors


def reconstruct_qwen_sessions(
    raw_rows: Sequence[Dict[str, Any]],
) -> Tuple[Dict[Any, List[int]], Dict[int, Any]]:
    """Reconstruct complete Qwen-Bailian sessions from `chat_id` & `parent_chat_id`."""
    parent_by_chat: Dict[Any, Any] = {}
    chat_by_idx: List[Any] = []
    for idx, row in enumerate(raw_rows):
        cid = row.get("chat_id", idx)
        pid = row.get("parent_chat_id")
        chat_by_idx.append(cid)
        if cid not in parent_by_chat:
            parent_by_chat[cid] = pid

    root_cache: Dict[Any, Any] = {}

    def _find_root(cid: Any) -> Any:
        if cid in root_cache:
            return root_cache[cid]
        path: List[Any] = []
        cur = cid
        seen: Set[Any] = set()
        while True:
            if cur in root_cache:
                root = root_cache[cur]
                break
            seen.add(cur)
            path.append(cur)
            par = parent_by_chat.get(cur)
            if par in (None, -1, "") or par == cur or par in seen:
                root = cur
                break
            if par not in parent_by_chat:
                # Off-window parent ID: group all siblings sharing this parent root
                root = ("parent_root", par)
                break
            cur = par
        for node in path:
            root_cache[node] = root
        return root

    sessions: Dict[Any, List[int]] = {}
    row_to_session: Dict[int, Any] = {}
    for idx, cid in enumerate(chat_by_idx):
        root = _find_root(cid)
        sessions.setdefault(root, []).append(idx)
        row_to_session[idx] = root
    return sessions, row_to_session


def validate_trace_slice_contract(
    *,
    kind: str,
    slice_label: str,
    specs: Sequence[Any],
    common_prefixes: Dict[Any, List[int]],
    meta: Dict[str, Any],
    all_raw_rows: Sequence[Dict[str, Any]],
    expected_sha256: str,
    expected_stats: Dict[str, Any],
    target_qps: float,
    global_hid_to_block: Dict[Any, Tuple[int, ...]],
    global_block_to_hid: Dict[Tuple[int, ...], Any],
    qwen_sessions: Optional[Tuple[Dict[Any, List[int]], Dict[int, Any]]] = None,
    vocab_limit: int = QWEN3_VOCAB_SIZE,
) -> Tuple[List[str], Dict[str, Any]]:
    """Pure contract validator for a single Mooncake or Qwen-Coder loaded slice."""
    errors: List[str] = []
    tag = f"{kind}[{slice_label}]"

    # 1) Source SHA-256 and zero-truncation meta declarations
    meta_sha = _extract_trace_sha(meta)
    if meta_sha != expected_sha256.lower():
        errors.append(
            f"{tag}:meta_source_sha256_mismatch:got={meta_sha!r},expected={expected_sha256!r}"
        )
    if meta.get("zero_output_truncation") is not True:
        errors.append(
            f"{tag}:meta_zero_output_truncation_not_true:{meta.get('zero_output_truncation')!r}"
        )

    # 2) Selected line indices provenance
    line_indices: Optional[List[int]] = None
    for k in ("selected_line_indices", "raw_line_indices", "line_indices", "row_indices"):
        cand = meta.get(k)
        if isinstance(cand, list):
            line_indices = cand
            break
    if line_indices is None:
        errors.append(f"{tag}:missing_selected_line_indices_in_meta")
        return errors, {}
    if len(line_indices) != len(specs):
        errors.append(
            f"{tag}:selected_line_indices_len_mismatch:{len(line_indices)}!={len(specs)}"
        )
        return errors, {}
    if len(set(line_indices)) != len(line_indices):
        errors.append(f"{tag}:duplicate_selected_line_indices")
        return errors, {}
    n_raw = len(all_raw_rows)
    if any(not _is_nonneg_int(idx) or idx >= n_raw for idx in line_indices):
        errors.append(f"{tag}:out_of_range_selected_line_indices")
        return errors, {}

    selected_raw = [all_raw_rows[idx] for idx in line_indices]

    # 3) Zero output truncation + exact input_length + physical <=16384 filter
    for i, (spec, raw) in enumerate(zip(specs, selected_raw)):
        prompt_ids = _spec_attr(spec, "prompt_ids") or []
        max_new = _spec_attr(spec, "max_new_tokens")
        raw_in = int(raw["input_length"])
        raw_out = int(raw["output_length"])
        if len(prompt_ids) != raw_in:
            errors.append(
                f"{tag}:req[{i}]:input_length_mismatch:len={len(prompt_ids)}!=raw={raw_in}"
            )
            break
        if not _is_pos_int(max_new) or max_new != raw_out:
            errors.append(
                f"{tag}:req[{i}]:output_truncation_or_mismatch:max_new_tokens={max_new!r}!=raw={raw_out}"
            )
            break
        if raw_in + raw_out > MAX_CONTEXT_TOKENS:
            errors.append(
                f"{tag}:req[{i}]:exceeds_16k_context:{raw_in}+{raw_out}>{MAX_CONTEXT_TOKENS}"
            )
            break

    # 4) Verify common_prefixes consistency if declared
    for i, spec in enumerate(specs):
        pk = _spec_attr(spec, "prefix_key")
        prompt_ids = _spec_attr(spec, "prompt_ids") or []
        if pk is not None and pk in common_prefixes:
            cp = common_prefixes[pk]
            if list(prompt_ids[: len(cp)]) != list(cp):
                errors.append(f"{tag}:req[{i}]:common_prefix_mismatch_for_key:{pk!r}")
                break

    # 5) Slicing-rule unbiasedness checks
    if kind == WORKLOAD_MOONCAKE:
        # Strictly increasing contiguous scan from fixed fraction modulo in+out>16384
        if any(line_indices[i] >= line_indices[i + 1] for i in range(len(line_indices) - 1)):
            errors.append(f"{tag}:mooncake_line_indices_not_strictly_increasing")
        else:
            frac = float(expected_stats["frac"])
            exp_start = int(n_raw * frac)
            # First eligible row at or after exp_start (allow +/-1 for int vs round)
            first_elig_lo = next(
                (
                    j
                    for j in range(max(0, exp_start - 1), n_raw)
                    if int(all_raw_rows[j]["input_length"])
                    + int(all_raw_rows[j]["output_length"])
                    <= MAX_CONTEXT_TOKENS
                ),
                None,
            )
            first_elig_hi = next(
                (
                    j
                    for j in range(min(n_raw - 1, exp_start + 1), n_raw)
                    if int(all_raw_rows[j]["input_length"])
                    + int(all_raw_rows[j]["output_length"])
                    <= MAX_CONTEXT_TOKENS
                ),
                None,
            )
            if (
                first_elig_lo is not None
                and first_elig_hi is not None
                and not (first_elig_lo <= line_indices[0] <= first_elig_hi)
            ):
                errors.append(
                    f"{tag}:mooncake_start_offset_mismatch:first_idx={line_indices[0]}, "
                    f"expected_range=[{first_elig_lo},{first_elig_hi}]"
                )
            selected_set = set(line_indices)
            for j in range(line_indices[0], line_indices[-1]):
                if j not in selected_set:
                    r_skip = all_raw_rows[j]
                    if (
                        int(r_skip["input_length"]) + int(r_skip["output_length"])
                        <= MAX_CONTEXT_TOKENS
                    ):
                        errors.append(
                            f"{tag}:mooncake_cherry_picked_skipped_eligible_row:{j}"
                        )
                        break
    elif kind == WORKLOAD_QWEN_CODER:
        # Unbiased whole-session sampling (single-turn + multi-turn preserved intact)
        if qwen_sessions is None:
            qwen_sessions = reconstruct_qwen_sessions(all_raw_rows)
        sessions_map, row_to_session = qwen_sessions
        selected_set = set(line_indices)
        touched = {row_to_session[idx] for idx in line_indices}
        for s_root in touched:
            s_rows = sessions_map[s_root]
            missing_turns = [idx for idx in s_rows if idx not in selected_set]
            if missing_turns:
                errors.append(
                    f"{tag}:partial_session_cherry_picking:session={s_root!r},missing={len(missing_turns)}"
                )
                break
            for idx in s_rows:
                rr = all_raw_rows[idx]
                if int(rr["input_length"]) + int(rr["output_length"]) > MAX_CONTEXT_TOKENS:
                    errors.append(
                        f"{tag}:session_contains_over_16k_turn:session={s_root!r},row={idx}"
                    )
                    break

        actual_n_sess = len(touched)
        actual_multi = sum(1 for s in touched if len(sessions_map[s]) >= 2)
        actual_single = sum(1 for s in touched if len(sessions_map[s]) == 1)

        if actual_single <= 0:
            errors.append(f"{tag}:biased_sampling_zero_single_turn_sessions")
        if actual_multi <= 0:
            errors.append(f"{tag}:biased_sampling_zero_multi_turn_sessions")

        for field_name, actual_val in (
            ("num_sessions", actual_n_sess),
            ("num_multi_turn_sessions", actual_multi),
            ("num_single_turn_sessions", actual_single),
        ):
            exp_val = expected_stats.get(field_name)
            if exp_val is not None and actual_val != exp_val:
                errors.append(
                    f"{tag}:{field_name}_mismatch:actual={actual_val}!=expected={exp_val}"
                )
            if field_name in meta and meta[field_name] != actual_val:
                errors.append(
                    f"{tag}:meta_{field_name}_disagrees_with_raw:meta={meta[field_name]}!=raw={actual_val}"
                )

        # Chronological timestamp order check across merged sessions
        raw_ts = [float(r["timestamp"]) for r in selected_raw]
        for i in range(1, len(raw_ts)):
            if raw_ts[i] < raw_ts[i - 1] - 1e-9:
                errors.append(
                    f"{tag}:qwen_sessions_not_chronologically_merged:idx={i}:{raw_ts[i]}<{raw_ts[i-1]}"
                )
                break

    # 6) Exact C=1024 prefix reuse, 4-state fork, and output distribution stats
    stats = compute_c1024_trace_stats(specs)
    for int_key in ("num_requests", "hits", "sub", "c1_2", "c3_plus", "miss", "out_max"):
        if int_key in expected_stats and stats[int_key] != expected_stats[int_key]:
            errors.append(
                f"{tag}:stat_{int_key}_mismatch:actual={stats[int_key]}!=expected={expected_stats[int_key]}"
            )
    for flt_key in ("tok_reuse_pct", "out_mean"):
        if flt_key in expected_stats:
            diff = abs(float(stats[flt_key]) - float(expected_stats[flt_key]))
            if diff > FLOAT_STAT_TOLERANCE:
                errors.append(
                    f"{tag}:stat_{flt_key}_mismatch:actual={stats[flt_key]:.3f},"
                    f"expected={expected_stats[flt_key]:.3f} (diff={diff:.3f}>{FLOAT_STAT_TOLERANCE})"
                )

    # 7) Deterministic collision-free hash_id -> tokens bijection
    blk_sz = MOONCAKE_BLOCK_SIZE if kind == WORKLOAD_MOONCAKE else QWEN_CODER_BLOCK_SIZE
    errors.extend(
        verify_hash_id_bijection(
            specs,
            selected_raw,
            block_size=blk_sz,
            global_hid_to_block=global_hid_to_block,
            global_block_to_hid=global_block_to_hid,
            vocab_limit=vocab_limit,
            label=tag,
        )
    )

    # 8) Arrival schedule & proportional scaling
    raw_timestamps = [float(r["timestamp"]) for r in selected_raw]
    errors.extend(
        verify_arrival_schedule(
            specs, raw_timestamps, target_qps=target_qps, label=tag
        )
    )

    return errors, stats


# ---------------------------------------------------------------------------
# Core L1 / Provenance / NVML / L2 / L4-Calibration Validators
# ---------------------------------------------------------------------------


def validate_r7_l1_record(
    rec: Dict[str, Any],
    *,
    allow_smoke: bool = False,
    require_real_gpu: bool = True,
    require_zero_truncation: bool = True,
    expected_gpu_tag: Optional[str] = None,
) -> List[str]:
    """Strict 40-field Option B v2.1 + Round 7 hard invariant validator."""
    errors: List[str] = []
    if not isinstance(rec, dict):
        return [f"record_not_dict:{type(rec).__name__}"]

    rk = str(rec.get("record_key") or "<no_record_key>")
    if not isinstance(rec.get("record_key"), str) or not rec["record_key"].strip():
        errors.append(f"{rk}:missing_or_empty_record_key")

    # 1) Exact presence of all 40 required Option B v2.1 fields
    missing = [k for k in R6_L1_REQUIRED_FIELDS if k not in rec]
    for key in missing:
        errors.append(f"{rk}:missing_required_field:{key}")

    # 2) Zero fake-quota residual keys
    for fk in FORBIDDEN_FAKE_QUOTA_KEYS:
        if fk in rec and rec[fk] is not None:
            errors.append(f"{rk}:forbidden_fake_quota_field:{fk}={rec[fk]!r}")

    if missing:
        return errors

    # 3) Identity & physical precision (8 fields)
    if rec["schema_version"] not in VALID_SCHEMA_VERSIONS:
        errors.append(f"{rk}:invalid_schema_version:{rec['schema_version']!r}")
    if not _is_valid_git_commit(rec["git_commit"], allow_unknown=(not require_real_gpu)):
        errors.append(f"{rk}:invalid_git_commit:{rec['git_commit']!r}")
    if not isinstance(rec["smoke"], bool):
        errors.append(f"{rk}:smoke_must_be_bool:{rec['smoke']!r}")
    elif (not allow_smoke) and rec["smoke"] is not False:
        errors.append(f"{rk}:main_experiment_smoke_must_be_false")

    track = rec["track"]
    if track not in ("T1", "T2"):
        errors.append(f"{rk}:invalid_track:{track!r}")
    else:
        exp_int_b = 2 if track == "T1" else 4
        if (
            not _is_nonneg_int(rec["internal_primal_bytes_per_elem"])
            or rec["internal_primal_bytes_per_elem"] != exp_int_b
        ):
            errors.append(
                f"{rk}:internal_primal_bytes_per_elem_mismatch:"
                f"got={rec['internal_primal_bytes_per_elem']!r},track={track!r}"
            )
    if (
        not _is_nonneg_int(rec["primal_bytes_per_elem"])
        or rec["primal_bytes_per_elem"] not in (2, 4)
    ):
        errors.append(f"{rk}:invalid_primal_bytes_per_elem:{rec['primal_bytes_per_elem']!r}")
    if not _is_pos_int(rec["concurrency_scale"]):
        errors.append(f"{rk}:invalid_concurrency_scale:{rec['concurrency_scale']!r}")

    mmode = rec["measurement_mode"]
    if mmode != MEASUREMENT_MODE_CLEAN_TIMING:
        errors.append(
            f"{rk}:invalid_measurement_mode:{mmode!r} (expected {MEASUREMENT_MODE_CLEAN_TIMING!r})"
        )

    # 4) Anti-INC-029 cross-mode homogeneity metadata (3 fields)
    for mk in ("profiler_backend", "bucket_taxonomy", "bar_height_basis"):
        val = rec[mk]
        if not isinstance(val, str) or not val.strip():
            errors.append(f"{rk}:invalid_homogeneity_metadata:{mk}={val!r}")
    if rec["profiler_backend"] in FORBIDDEN_PROFILER_BACKENDS:
        errors.append(f"{rk}:forbidden_profiler_backend:{rec['profiler_backend']!r}")

    # 5) Truncation & dual latency definitions (6 fields)
    if not _is_pos_int(rec["resolved_max_suffix_cap"]):
        errors.append(f"{rk}:invalid_resolved_max_suffix_cap:{rec['resolved_max_suffix_cap']!r}")
    if not _is_pos_int(rec["resolved_max_gen_cap"]):
        errors.append(f"{rk}:invalid_resolved_max_gen_cap:{rec['resolved_max_gen_cap']!r}")
    if rec["itl_definition"] != ITL_DEFINITION_V1:
        errors.append(f"{rk}:invalid_itl_definition:{rec['itl_definition']!r}")

    status = str(rec.get("status", "collected")).lower()
    is_failed_cell = status in ("oom", "pool_exhausted", "not_collected")
    if status not in ("collected", "pool_exhausted", "oom", "not_collected"):
        errors.append(f"{rk}:invalid_status:{status!r}")

    if not is_failed_cell:
        for lk in ("itl_p50_ms", "itl_p95_ms", "decode_step_tpot_p95_ms"):
            if not _is_finite_number(rec[lk]) or float(rec[lk]) < 0.0:
                errors.append(f"{rk}:invalid_latency_metric:{lk}={rec[lk]!r}")

    # 6) Controller white-box telemetry & non-neg int counters
    for ck in (
        "promotions",
        "auto_promoted_prefixes",
        "guard_a_crossover_blocks",
        "guard_a_skirental_blocks",
        "guard_b_vram_blocks",
        "guard_b_pool_fasttracks",
        "cg_eager_fallback_steps",
        "cow_write_commits",
        "cow_snapshot_bytes_peak",
        "pllm_ttt_state_bytes",
        "rollback_count",
        "n_spills",
    ):
        if not _is_nonneg_int(rec[ck]):
            errors.append(f"{rk}:invalid_nonneg_int:{ck}={rec[ck]!r}")

    if (
        not _is_finite_number(rec["max_live_vram_util_frac"])
        or not (0.0 <= float(rec["max_live_vram_util_frac"]) <= 1.5)
    ):
        errors.append(f"{rk}:invalid_max_live_vram_util_frac:{rec['max_live_vram_util_frac']!r}")

    ab = rec["t_promo_linear_ab"]
    if not (isinstance(ab, (list, tuple)) and len(ab) == 2 and all(_is_finite_number(x) for x in ab)):
        errors.append(f"{rk}:invalid_t_promo_linear_ab:{ab!r}")

    for uk in ("controller_total_us_per_step", "controller_decision_only_us_per_step"):
        if not _is_finite_number(rec[uk]) or float(rec[uk]) < 0.0:
            errors.append(f"{rk}:invalid_controller_us:{uk}={rec[uk]!r}")

    # 7) CG / CoW / NVML / Rollback / Spills hard invariants
    if (
        not _is_finite_number(rec["cg_replay_frac"])
        or not (0.0 <= float(rec["cg_replay_frac"]) <= 1.0)
    ):
        errors.append(f"{rk}:invalid_cg_replay_frac:{rec['cg_replay_frac']!r}")
    if not isinstance(rec["cg_bucket_replays_by_size"], dict):
        errors.append(f"{rk}:invalid_cg_bucket_replays_by_size")
    for fk in ("cg_graph_pool_vram_gib", "cg_bucket_capture_ms"):
        if not _is_finite_number(rec[fk]) or float(rec[fk]) < 0.0:
            errors.append(f"{rk}:invalid_cg_float:{fk}={rec[fk]!r}")

    nvml_ov = rec["nvml_overhead_ratio"]
    if nvml_ov is not None and (not _is_finite_number(nvml_ov) or float(nvml_ov) < 0.0):
        errors.append(f"{rk}:invalid_nvml_overhead_ratio:{nvml_ov!r}")

    rb_cnt = rec["rollback_count"]
    rb_top1 = rec["rollback_top1_match_rate"]
    rb_diff = rec["rollback_max_logit_diff"]
    if rb_top1 is not None and (
        not _is_finite_number(rb_top1) or not (0.0 <= float(rb_top1) <= 1.0)
    ):
        errors.append(f"{rk}:invalid_rollback_top1_match_rate:{rb_top1!r}")
    if rb_diff is not None and (not _is_finite_number(rb_diff) or float(rb_diff) < 0.0):
        errors.append(f"{rk}:invalid_rollback_max_logit_diff:{rb_diff!r}")
    if isinstance(rb_cnt, int) and rb_cnt > 0 and (rb_top1 is None or rb_diff is None):
        errors.append(f"{rk}:rollback_metrics_required_when_rollback_count_gt_0")

    # Round 7 hard invariants: zero spills & zero non-rollback CoW snapshots
    if _is_nonneg_int(rec["n_spills"]) and rec["n_spills"] > 0:
        errors.append(f"{rk}:nonzero_kernel_spills:{rec['n_spills']}")
    if _is_nonneg_int(rec["cow_snapshot_bytes_peak"]) and rec["cow_snapshot_bytes_peak"] > 0:
        errors.append(f"{rk}:nonzero_cow_snapshot_bytes_peak:{rec['cow_snapshot_bytes_peak']}")

    # 8) Zero output truncation assertions
    if require_zero_truncation:
        if rec.get("zero_output_truncation") is not True:
            errors.append(
                f"{rk}:zero_output_truncation_must_be_true:{rec.get('zero_output_truncation')!r}"
            )
        if "truncated_requests" in rec and rec["truncated_requests"] != 0:
            errors.append(f"{rk}:nonzero_truncated_requests:{rec['truncated_requests']!r}")
        if require_real_gpu:
            exp_slice = _expected_slice_stats_for_record(rec)
            if exp_slice is not None and _is_pos_int(rec["resolved_max_gen_cap"]):
                if int(rec["resolved_max_gen_cap"]) < int(exp_slice["out_max"]):
                    errors.append(
                        f"{rk}:output_truncated_resolved_max_gen_cap:"
                        f"{rec['resolved_max_gen_cap']}<out_max({exp_slice['out_max']})"
                    )
        raw_out_max = rec.get("raw_output_max")
        if _is_pos_int(raw_out_max) and _is_pos_int(rec["resolved_max_gen_cap"]):
            if int(rec["resolved_max_gen_cap"]) < int(raw_out_max):
                errors.append(
                    f"{rk}:output_truncated_vs_raw_output_max:"
                    f"{rec['resolved_max_gen_cap']}<{raw_out_max}"
                )

    # 9) GPU tag check
    if expected_gpu_tag is not None:
        got_tag = str(rec.get("gpu_tag", "")).lower()
        if got_tag != expected_gpu_tag.lower():
            errors.append(
                f"{rk}:gpu_tag_mismatch:got={got_tag!r},expected={expected_gpu_tag!r}"
            )

    # 10) Real GPU provenance, CG replay >= 0.95, completion & mechanism activation
    if require_real_gpu:
        mid = _get_model_id(rec)
        if mid != PINNED_MODEL_ID:
            errors.append(f"{rk}:unpinned_model_id:got={mid!r},expected={PINNED_MODEL_ID!r}")
        mrev = rec.get("model_revision")
        if mrev != PINNED_MODEL_REVISION:
            errors.append(
                f"{rk}:unpinned_model_revision:got={mrev!r},expected={PINNED_MODEL_REVISION!r}"
            )
        if rec.get("ttt_weights_verified") is not True:
            errors.append(f"{rk}:ttt_weights_not_verified:{rec.get('ttt_weights_verified')!r}")
        wsha = rec.get("ttt_weights_sha256")
        if not _is_valid_sha256(wsha):
            errors.append(f"{rk}:invalid_ttt_weights_sha256:{wsha!r}")

        # Raw trace SHA-256 check when present on record (required in stage validators)
        wl = rec.get("workload")
        trace_sha = _extract_trace_sha(rec)
        if wl in WORKLOAD_TRACE_FILENAME and trace_sha is not None:
            exp_tsha = RAW_TRACE_SHA256[WORKLOAD_TRACE_FILENAME[wl]]
            if trace_sha != exp_tsha:
                errors.append(
                    f"{rk}:wrong_raw_trace_sha256:got={trace_sha!r},expected={exp_tsha!r}"
                )

        if status == "collected":
            if _is_finite_number(rec["cg_replay_frac"]) and float(rec["cg_replay_frac"]) < MIN_CG_REPLAY_FRAC:
                errors.append(
                    f"{rk}:low_cg_replay_frac:{rec['cg_replay_frac']}<{MIN_CG_REPLAY_FRAC}"
                )
            n_req = rec.get("num_requests")
            c_req = rec.get("completed_requests")
            if not _is_pos_int(n_req) or not _is_pos_int(c_req) or c_req != n_req:
                errors.append(
                    f"{rk}:incomplete_requests:completed={c_req!r},num_requests={n_req!r}"
                )
            exp_slice = _expected_slice_stats_for_record(rec)
            if exp_slice is not None and _is_pos_int(n_req) and n_req != exp_slice["num_requests"]:
                errors.append(
                    f"{rk}:wrong_slice_num_requests:got={n_req},expected={exp_slice['num_requests']}"
                )

    # 11) Controller mechanism truth checks (INC-028)
    wl = rec.get("workload")
    bl = rec.get("baseline")
    if status == "collected":
        if wl == WORKLOAD_QWEN_CODER and bl == "dp_ca_skirental":
            if _is_nonneg_int(rec["promotions"]) and rec["promotions"] <= 0:
                errors.append(f"{rk}:zero_promotions_on_qwen_coder_dp_ca_skirental")
        if bl == ABLATION_BASELINE:
            if _is_nonneg_int(rec["promotions"]) and rec["promotions"] != 0:
                errors.append(
                    f"{rk}:nonzero_promotions_on_dualpage_autopromo:{rec['promotions']}"
                )

    # 12) Pool exhaustion only permitted on dualpage_autopromo same_pool (or explicit tight pool)
    if status == "pool_exhausted":
        if bl != ABLATION_BASELINE or rec.get("pool_regime") != "same_pool":
            errors.append(
                f"{rk}:unexpected_pool_exhausted:baseline={bl!r},pool_regime={rec.get('pool_regime')!r}"
            )
    elif status == "oom":
        errors.append(f"{rk}:unexpected_oom_in_r7_matrix:baseline={bl!r}")

    return errors


def validate_homogeneity_and_provenance(
    records: Sequence[Dict[str, Any]],
    *,
    require_real_gpu: bool = True,
    manifests: Sequence[Dict[str, Any]] = (),
) -> List[str]:
    """Enforce INC-029/INC-031 provenance homogeneity & raw trace SHA-256 locks."""
    errors: List[str] = []
    if not records:
        return ["empty_l1_records"]

    # Check duplicate record_keys
    seen_rks: Set[str] = set()
    for idx, rec in enumerate(records):
        rk = rec.get("record_key")
        if isinstance(rk, str) and rk:
            if rk in seen_rks:
                errors.append(f"duplicate_record_key:{rk}")
            seen_rks.add(rk)
        else:
            errors.append(f"row[{idx}]:missing_record_key")

    homogeneity_keys = [
        "schema_version",
        "measurement_mode",
        "profiler_backend",
        "bucket_taxonomy",
        "bar_height_basis",
        "itl_definition",
        "git_commit",
    ]
    if require_real_gpu:
        homogeneity_keys.extend(["model_revision", "ttt_weights_sha256"])

    for hk in homogeneity_keys:
        vals = {rec.get(hk) for rec in records}
        if len(vals) != 1:
            errors.append(
                f"heterogeneous_{hk}_across_records:{sorted(repr(v) for v in vals)}"
            )

    if require_real_gpu:
        model_ids = {_get_model_id(rec) for rec in records}
        if len(model_ids) != 1 or next(iter(model_ids)) != PINNED_MODEL_ID:
            errors.append(f"heterogeneous_or_unpinned_model_id:{sorted(repr(v) for v in model_ids)}")

        # Collect manifest-level trace hashes as fallback if not on each L1 row
        manifest_hashes: Dict[str, str] = {}
        for m in manifests:
            for th_key in ("raw_trace_sha256", "trace_hashes", "trace_source_sha256"):
                th = m.get(th_key)
                if isinstance(th, dict):
                    for k, v in th.items():
                        if isinstance(v, str):
                            manifest_hashes[k] = v.strip().lower()

        for rec in records:
            wl = rec.get("workload")
            rk = str(rec.get("record_key") or "<no_rk>")
            if wl in WORKLOAD_TRACE_FILENAME:
                fname = WORKLOAD_TRACE_FILENAME[wl]
                exp_sha = RAW_TRACE_SHA256[fname]
                rec_sha = _extract_trace_sha(rec)
                if rec_sha is None:
                    rec_sha = manifest_hashes.get(fname) or manifest_hashes.get(wl)
                if rec_sha is None:
                    errors.append(f"{rk}:missing_raw_trace_sha256_for_{wl}")
                elif rec_sha != exp_sha:
                    errors.append(
                        f"{rk}:wrong_raw_trace_sha256_for_{wl}:got={rec_sha!r},expected={exp_sha!r}"
                    )

    return errors


def _has_valid_nvml_dict(d: Any) -> bool:
    if not isinstance(d, dict):
        return False
    sm = d.get("sm_clock_mhz")
    pw = d.get("power_w")
    tc = d.get("temp_c")
    return (
        _is_finite_number(sm)
        and float(sm) > 0.0
        and _is_finite_number(pw)
        and float(pw) > 0.0
        and _is_finite_number(tc)
        and float(tc) > 0.0
    )


def validate_nvml_snapshots(
    records: Sequence[Dict[str, Any]],
    nvml_by_rk: Dict[str, List[Dict[str, Any]]],
) -> List[str]:
    """Verify real unlocked-clock NVML snapshots exist for every collected GPU run."""
    errors: List[str] = []
    for rec in records:
        if str(rec.get("status", "collected")).lower() != "collected":
            continue
        rk = str(rec.get("record_key") or "<no_rk>")
        if rec.get("clock_locked") is True:
            errors.append(f"{rk}:clock_locked_forbidden_for_e2e_serving")

        snap = rec.get("nvml_snapshot")
        snaps_list = rec.get("nvml_snapshots")
        ext_snaps = nvml_by_rk.get(rk, [])

        ok = False
        if _has_valid_nvml_dict(snap) or _has_valid_nvml_dict(rec):
            ok = True
        elif isinstance(snaps_list, list) and any(_has_valid_nvml_dict(s) for s in snaps_list):
            ok = True
        elif any(_has_valid_nvml_dict(s) for s in ext_snaps):
            ok = True

        if not ok:
            errors.append(f"{rk}:missing_or_invalid_nvml_snapshot")
    return errors


def validate_l2_completeness(
    records: Sequence[Dict[str, Any]],
    l2_by_rk: Dict[str, List[Dict[str, Any]]],
    *,
    require_zero_truncation_slice_stats: bool = True,
) -> List[str]:
    """Verify complete L2 per-request trajectories & exact zero-truncation replay."""
    errors: List[str] = []
    for rec in records:
        if str(rec.get("status", "collected")).lower() != "collected":
            continue
        rk = str(rec.get("record_key") or "<no_rk>")
        n_req = rec.get("num_requests")
        c_req = rec.get("completed_requests")
        l2_rows = l2_by_rk.get(rk, [])

        if not _is_pos_int(n_req):
            errors.append(f"{rk}:l1_missing_positive_num_requests_for_l2_check")
            continue
        if len(l2_rows) != int(n_req):
            errors.append(
                f"{rk}:l2_count_mismatch:got={len(l2_rows)}!=num_requests({n_req})"
            )
            continue
        if _is_pos_int(c_req) and len(l2_rows) != int(c_req):
            errors.append(
                f"{rk}:l2_count_mismatch_completed:got={len(l2_rows)}!=completed({c_req})"
            )

        seen_req_ids: Set[int] = set()
        gen_tokens: List[int] = []
        for idx, row in enumerate(l2_rows):
            rid = row.get("req_id")
            if not _is_nonneg_int(rid):
                errors.append(f"{rk}:l2[{idx}]:missing_or_invalid_req_id:{rid!r}")
                break
            if rid in seen_req_ids:
                errors.append(f"{rk}:l2[{idx}]:duplicate_req_id:{rid}")
                break
            seen_req_ids.add(rid)

            for req_flt in ("ttft_ms", "p95_itl_ms"):
                val = row.get(req_flt)
                if not _is_finite_number(val) or float(val) < 0.0:
                    errors.append(f"{rk}:l2[{idx}]:missing_or_invalid_{req_flt}:{val!r}")
                    break
            else:
                gt = row.get("generated_tokens")
                if not _is_pos_int(gt):
                    errors.append(f"{rk}:l2[{idx}]:missing_or_invalid_generated_tokens:{gt!r}")
                    break
                gen_tokens.append(int(gt))
                continue
            break

        if len(gen_tokens) == len(l2_rows) and gen_tokens:
            res_cap = rec.get("resolved_max_gen_cap")
            if _is_pos_int(res_cap) and max(gen_tokens) > int(res_cap):
                errors.append(
                    f"{rk}:l2_generated_exceeds_resolved_max_gen_cap:{max(gen_tokens)}>{res_cap}"
                )
            if require_zero_truncation_slice_stats:
                exp_slice = _expected_slice_stats_for_record(rec)
                if exp_slice is not None:
                    act_max = max(gen_tokens)
                    act_mean = sum(gen_tokens) / float(len(gen_tokens))
                    if act_max != int(exp_slice["out_max"]):
                        errors.append(
                            f"{rk}:l2_output_truncation_max_mismatch:"
                            f"actual={act_max}!=expected={exp_slice['out_max']}"
                        )
                    if abs(act_mean - float(exp_slice["out_mean"])) > FLOAT_STAT_TOLERANCE:
                        errors.append(
                            f"{rk}:l2_output_truncation_mean_mismatch:"
                            f"actual={act_mean:.3f}!=expected={exp_slice['out_mean']:.3f}"
                        )
    return errors


def validate_l4_calibration(
    cal: Optional[Dict[str, Any]],
    l1_records: Sequence[Dict[str, Any]],
) -> List[str]:
    """Validate L4 timing calibration and enforce the 94.84 CU dual-GPU hard cap."""
    errors: List[str] = []
    if not isinstance(cal, dict):
        return ["l4_gate:missing_calibration_payload"]

    for key in ("a100_est_cu", "g4_est_cu", "extrapolated_dual_gpu_cu"):
        val = cal.get(key)
        if not _is_finite_number(val) or float(val) <= 0.0:
            errors.append(f"l4_calibration:invalid_or_missing_{key}:{val!r}")
    if errors:
        return errors

    a100_cu = float(cal["a100_est_cu"])
    g4_cu = float(cal["g4_est_cu"])
    l4_cu = float(cal.get("l4_gate_cu", 0.0) or 0.0)
    if not _is_finite_number(l4_cu) or l4_cu < 0.0:
        errors.append(f"l4_calibration:invalid_l4_gate_cu:{cal.get('l4_gate_cu')!r}")
        l4_cu = 0.0
    total_cu = float(cal["extrapolated_dual_gpu_cu"])

    # Consistency against component GPU CU estimates
    sum_big = a100_cu + g4_cu
    sum_all = a100_cu + g4_cu + l4_cu
    if total_cu < sum_big - 0.05:
        errors.append(
            f"l4_calibration:extrapolated_cu_below_component_sum:"
            f"total={total_cu:.3f}<a100+g4={sum_big:.3f}"
        )
    elif min(abs(total_cu - sum_big), abs(total_cu - sum_all)) > 0.5:
        errors.append(
            f"l4_calibration:extrapolated_cu_inconsistent_with_components:"
            f"total={total_cu:.3f},a100+g4={sum_big:.3f},all={sum_all:.3f}"
        )

    # Hard budget ceiling (Scheme 1 +25% buffer = 94.84 CU)
    if total_cu > DUAL_GPU_CU_HARD_CAP or sum_big > DUAL_GPU_CU_HARD_CAP or sum_all > DUAL_GPU_CU_HARD_CAP:
        errors.append(
            f"l4_calibration:cu_hard_cap_exceeded:"
            f"extrapolated={total_cu:.2f},sum_all={sum_all:.2f},hard_cap={DUAL_GPU_CU_HARD_CAP:.2f}"
        )

    # Cross-check calibrated wall times against actual L4 L1 records when present
    for cal_key, wl_name in (
        ("mooncake_s1_wall_s", WORKLOAD_MOONCAKE),
        ("qwen_s42_wall_s", WORKLOAD_QWEN_CODER),
    ):
        if cal_key in cal:
            ws = cal[cal_key]
            if not _is_finite_number(ws) or float(ws) <= 0.0:
                errors.append(f"l4_calibration:invalid_{cal_key}:{ws!r}")
                continue
            matching_walls = [
                float(r["total_wall_ms"]) / 1000.0
                for r in l1_records
                if r.get("workload") == wl_name
                and r.get("baseline") == "dp_ca_skirental"
                and str(r.get("status", "collected")).lower() == "collected"
                and _is_finite_number(r.get("total_wall_ms"))
                and float(r["total_wall_ms"]) > 0.0
            ]
            if matching_walls and float(ws) < 0.5 * min(matching_walls):
                errors.append(
                    f"l4_calibration:{cal_key}_inconsistent_with_measured_wall:"
                    f"cal={float(ws):.2f}s<0.5*measured={min(matching_walls):.2f}s"
                )
    return errors


# ---------------------------------------------------------------------------
# Stage 0: `--stage trace_loader --traces-dir <dir>`
# ---------------------------------------------------------------------------


def _import_real_trace_loader() -> Any:
    loader_path = EXP_DIR / "real_trace_loader.py"
    if not loader_path.is_file():
        raise FileNotFoundError(f"real_trace_loader.py not found at {loader_path}")
    for p in (str(EXP_DIR), str(SRC_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)
    spec = importlib.util.spec_from_file_location("real_trace_loader", str(loader_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module spec for {loader_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def validate_stage_trace_loader(traces_dir: Path) -> Dict[str, Any]:
    """Validate Stage 0: raw trace SHA-256 + `real_trace_loader.py` slices."""
    errors: List[str] = []
    metrics: Dict[str, Any] = {"traces_dir": str(traces_dir), "slices": {}}

    mooncake_path = traces_dir / "toolagent_trace.jsonl"
    qwen_path = traces_dir / "qwen_coder_blksz_16.jsonl"

    # 1) Verify raw file existence & SHA-256
    for fname, fpath in (
        ("toolagent_trace.jsonl", mooncake_path),
        ("qwen_coder_blksz_16.jsonl", qwen_path),
    ):
        if not fpath.is_file():
            errors.append(f"missing_raw_trace_file:{fpath}")
            continue
        actual_sha = sha256_file(fpath)
        exp_sha = RAW_TRACE_SHA256[fname]
        metrics[f"sha256_{fname}"] = actual_sha
        if actual_sha != exp_sha:
            errors.append(
                f"raw_trace_sha256_mismatch:{fname}:actual={actual_sha}!=expected={exp_sha}"
            )
    if errors:
        return {"stage": "trace_loader", "verdict": "FAIL", "violations": errors, "metrics": metrics}

    # 2) Import real_trace_loader
    try:
        loader_mod = _import_real_trace_loader()
    except Exception as exc:
        errors.append(f"failed_to_import_real_trace_loader:{exc}")
        return {"stage": "trace_loader", "verdict": "FAIL", "violations": errors, "metrics": metrics}

    load_mooncake = getattr(loader_mod, "load_mooncake_slice", None)
    load_qwen = getattr(loader_mod, "load_qwen_coder_slice", None)
    if not callable(load_mooncake):
        errors.append("real_trace_loader_missing_load_mooncake_slice")
    if not callable(load_qwen):
        errors.append("real_trace_loader_missing_load_qwen_coder_slice")
    if errors:
        return {"stage": "trace_loader", "verdict": "FAIL", "violations": errors, "metrics": metrics}

    # 3) Load raw traces once for independent ground-truth cross-check
    mc_raw, mc_raw_errs = _load_jsonl_strict(mooncake_path)
    qc_raw, qc_raw_errs = _load_jsonl_strict(qwen_path)
    errors.extend(mc_raw_errs)
    errors.extend(qc_raw_errs)
    if errors:
        return {"stage": "trace_loader", "verdict": "FAIL", "violations": errors, "metrics": metrics}

    # 4) Verify Mooncake S1/S2/S3 with global hash_id bijection check
    mc_hid_to_blk: Dict[Any, Tuple[int, ...]] = {}
    mc_blk_to_hid: Dict[Tuple[int, ...], Any] = {}
    s1_first_call_signature: Optional[List[Tuple[Tuple[int, ...], int, float]]] = None

    for sid in MOONCAKE_SLICES:
        try:
            res = load_mooncake(mooncake_path, sid, target_qps=1.0)
            specs, cp, meta = _unpack_trace_slice_result(res)
        except Exception as exc:
            errors.append(f"load_mooncake_slice_failed:{sid}:{exc}")
            continue
        if sid == "S1":
            s1_first_call_signature = [
                (
                    tuple(_spec_attr(s, "prompt_ids") or ()),
                    int(_spec_attr(s, "max_new_tokens", 0)),
                    float(_spec_attr(s, "arrival_time_ms", -1.0)),
                )
                for s in specs
            ]
        errs, st = validate_trace_slice_contract(
            kind=WORKLOAD_MOONCAKE,
            slice_label=sid,
            specs=specs,
            common_prefixes=cp,
            meta=meta,
            all_raw_rows=mc_raw,
            expected_sha256=RAW_TRACE_SHA256["toolagent_trace.jsonl"],
            expected_stats=MOONCAKE_SLICE_EXPECTATIONS[sid],
            target_qps=1.0,
            global_hid_to_block=mc_hid_to_blk,
            global_block_to_hid=mc_blk_to_hid,
        )
        errors.extend(errs)
        metrics["slices"][f"mooncake_{sid}"] = st

    # Cross-call determinism check on Mooncake S1
    if s1_first_call_signature is not None:
        try:
            res2 = load_mooncake(mooncake_path, "S1", target_qps=1.0)
            specs2, _, _ = _unpack_trace_slice_result(res2)
            sig2 = [
                (
                    tuple(_spec_attr(s, "prompt_ids") or ()),
                    int(_spec_attr(s, "max_new_tokens", 0)),
                    float(_spec_attr(s, "arrival_time_ms", -1.0)),
                )
                for s in specs2
            ]
            if sig2 != s1_first_call_signature:
                errors.append("mooncake_S1_nondeterministic_across_calls")
        except Exception as exc:
            errors.append(f"mooncake_S1_repeat_call_failed:{exc}")

    # 5) Verify Qwen-Coder seeds {42, 123, 777} with global hash_id bijection check
    qwen_sessions = reconstruct_qwen_sessions(qc_raw)
    qc_hid_to_blk: Dict[Any, Tuple[int, ...]] = {}
    qc_blk_to_hid: Dict[Tuple[int, ...], Any] = {}
    s42_first_call_signature: Optional[List[Tuple[Tuple[int, ...], int, float]]] = None

    for sd in QWEN_CODER_SEEDS:
        try:
            res = load_qwen(qwen_path, sd, target_qps=0.5)
            specs, cp, meta = _unpack_trace_slice_result(res)
        except Exception as exc:
            errors.append(f"load_qwen_coder_slice_failed:seed={sd}:{exc}")
            continue
        if sd == 42:
            s42_first_call_signature = [
                (
                    tuple(_spec_attr(s, "prompt_ids") or ()),
                    int(_spec_attr(s, "max_new_tokens", 0)),
                    float(_spec_attr(s, "arrival_time_ms", -1.0)),
                )
                for s in specs
            ]
        errs, st = validate_trace_slice_contract(
            kind=WORKLOAD_QWEN_CODER,
            slice_label=f"seed={sd}",
            specs=specs,
            common_prefixes=cp,
            meta=meta,
            all_raw_rows=qc_raw,
            expected_sha256=RAW_TRACE_SHA256["qwen_coder_blksz_16.jsonl"],
            expected_stats=QWEN_CODER_SLICE_EXPECTATIONS[sd],
            target_qps=0.5,
            global_hid_to_block=qc_hid_to_blk,
            global_block_to_hid=qc_blk_to_hid,
            qwen_sessions=qwen_sessions,
        )
        errors.extend(errs)
        metrics["slices"][f"qwen_seed_{sd}"] = st

    # Cross-call determinism check on Qwen-Coder seed=42
    if s42_first_call_signature is not None:
        try:
            res2 = load_qwen(qwen_path, 42, target_qps=0.5)
            specs2, _, _ = _unpack_trace_slice_result(res2)
            sig2 = [
                (
                    tuple(_spec_attr(s, "prompt_ids") or ()),
                    int(_spec_attr(s, "max_new_tokens", 0)),
                    float(_spec_attr(s, "arrival_time_ms", -1.0)),
                )
                for s in specs2
            ]
            if sig2 != s42_first_call_signature:
                errors.append("qwen_seed_42_nondeterministic_across_calls")
        except Exception as exc:
            errors.append(f"qwen_seed_42_repeat_call_failed:{exc}")

    verdict = "PASS" if not errors else "FAIL"
    return {"stage": "trace_loader", "verdict": verdict, "violations": errors, "metrics": metrics}


# ---------------------------------------------------------------------------
# Stage 1: `--stage synthetic_e2e --out-dir <dir>`
# ---------------------------------------------------------------------------


def _validate_tight_pool_ablation(
    records: Sequence[Dict[str, Any]],
    *,
    stage_label: str,
    require_qwen_knee_qps: Optional[float] = None,
) -> List[str]:
    """Verify tight-pool survival (dp_ca_skirental) vs pool_exhausted (same_pool) vs safe_pool."""
    errors: List[str] = []
    auto_same = [
        r
        for r in records
        if r.get("baseline") == ABLATION_BASELINE and r.get("pool_regime") == "same_pool"
    ]
    auto_safe = [
        r
        for r in records
        if r.get("baseline") == ABLATION_BASELINE and r.get("pool_regime") == "safe_pool"
    ]
    if not auto_same:
        errors.append(f"{stage_label}:missing_autopromo_same_pool_ablation")
    if not auto_safe:
        errors.append(f"{stage_label}:missing_autopromo_safe_pool_ablation")
    if errors:
        return errors

    same_rec = auto_same[0]
    safe_rec = auto_safe[0]

    if str(same_rec.get("status", "")).lower() != "pool_exhausted":
        errors.append(
            f"{stage_label}:autopromo_same_pool_did_not_exhaust:status={same_rec.get('status')!r}"
        )
    if str(safe_rec.get("status", "")).lower() != "collected":
        errors.append(
            f"{stage_label}:autopromo_safe_pool_not_collected:status={safe_rec.get('status')!r}"
        )
    if _is_nonneg_int(safe_rec.get("promotions")) and int(safe_rec["promotions"]) != 0:
        errors.append(
            f"{stage_label}:autopromo_safe_pool_nonzero_promotions:{safe_rec['promotions']}"
        )

    same_pool_ch = same_rec.get("pool_chunks")
    safe_pool_ch = safe_rec.get("pool_chunks")
    if not _is_pos_int(same_pool_ch) or not _is_pos_int(safe_pool_ch):
        errors.append(
            f"{stage_label}:ablation_missing_positive_pool_chunks:"
            f"same={same_pool_ch!r},safe={safe_pool_ch!r}"
        )
    elif int(safe_pool_ch) <= int(same_pool_ch):
        errors.append(
            f"{stage_label}:safe_pool_chunks_not_larger_than_same_pool:"
            f"safe={safe_pool_ch}<=same={same_pool_ch}"
        )

    # Matching dp_ca_skirental survival at the same tight pool
    target_wl = same_rec.get("workload")
    dp_survivors = [
        r
        for r in records
        if r.get("baseline") == "dp_ca_skirental"
        and r.get("workload") == target_wl
        and str(r.get("status", "")).lower() == "collected"
        and (not _is_pos_int(same_pool_ch) or r.get("pool_chunks") == same_pool_ch)
        and (
            require_qwen_knee_qps is None
            or _qps_key(r.get("qps")) == require_qwen_knee_qps
        )
    ]
    if not dp_survivors:
        errors.append(
            f"{stage_label}:no_dp_ca_skirental_survivor_matching_same_pool:"
            f"workload={target_wl!r},pool_chunks={same_pool_ch!r}"
        )

    if require_qwen_knee_qps is not None:
        for lbl, rr in (("same_pool", same_rec), ("safe_pool", safe_rec)):
            if rr.get("workload") != WORKLOAD_QWEN_CODER:
                errors.append(f"{stage_label}:ablation_{lbl}_wrong_workload:{rr.get('workload')!r}")
            if _extract_qwen_seed(rr) != QWEN_CODER_PRIMARY_SEED:
                errors.append(f"{stage_label}:ablation_{lbl}_must_be_seed_42")
            if _qps_key(rr.get("qps")) != require_qwen_knee_qps:
                errors.append(
                    f"{stage_label}:ablation_{lbl}_qps_mismatch:"
                    f"got={rr.get('qps')!r},knee={require_qwen_knee_qps}"
                )
    return errors


def validate_stage_synthetic_e2e(out_dir: Path) -> Dict[str, Any]:
    """Validate real entry-point `r7_real_trace_eval.py --synthetic` outputs."""
    art = _discover_stage_artifacts(out_dir)
    errors: List[str] = list(art["errors"])
    l1 = art["l1_records"]
    l2_by_rk = art["l2_by_rk"]

    if not l1:
        errors.append("synthetic_e2e:no_l1_records_found")
        return {"stage": "synthetic_e2e", "verdict": "FAIL", "violations": errors, "metrics": {}}

    # 1) 40-field schema & Round 7 invariants (allow_smoke=True for --synthetic)
    for rec in l1:
        errors.extend(
            validate_r7_l1_record(
                rec,
                allow_smoke=True,
                require_real_gpu=False,
                require_zero_truncation=True,
            )
        )
    errors.extend(validate_homogeneity_and_provenance(l1, require_real_gpu=False))

    # 2) Mixed cold-start + shared-prefix execution & multi-turn prefix publication
    collected = [r for r in l1 if str(r.get("status", "collected")).lower() == "collected"]
    has_cold = any(
        _is_pos_int(r.get("cold_start_requests", r.get("prefix_miss_requests")))
        for r in collected
    )
    has_hit = any(_is_pos_int(r.get("prefix_hit_requests")) for r in collected)
    has_pub = any(
        _is_pos_int(
            r.get(
                "published_prefixes",
                r.get("dynamic_prefixes_published", r.get("radix_published_prefixes")),
            )
        )
        for r in collected
    )
    if not has_cold:
        errors.append("synthetic_e2e:missing_cold_start_requests_gt_0")
    if not has_hit:
        errors.append("synthetic_e2e:missing_prefix_hit_requests_gt_0")
    if not has_pub:
        errors.append("synthetic_e2e:missing_multiturn_published_prefixes_gt_0")

    # 3) Symmetric LRU eviction across DualPage & CoW
    dp_lru = [
        r
        for r in collected
        if r.get("baseline") in DUALPAGE_BASELINES and _is_pos_int(r.get("lru_evictions"))
    ]
    cow_lru = [
        r
        for r in collected
        if r.get("baseline") in COW_BASELINES and _is_pos_int(r.get("lru_evictions"))
    ]
    if not dp_lru:
        errors.append("synthetic_e2e:missing_dualpage_lru_evictions_gt_0")
    if not cow_lru:
        errors.append("synthetic_e2e:missing_cow_lru_evictions_gt_0")
    if dp_lru and cow_lru:
        dp_cap = dp_lru[0].get("prefix_lru_capacity")
        cow_cap = cow_lru[0].get("prefix_lru_capacity")
        if dp_cap is not None and cow_cap is not None and dp_cap != cow_cap:
            errors.append(
                f"synthetic_e2e:asymmetric_lru_capacity:dualpage={dp_cap}!=cow={cow_cap}"
            )

    # 4) Promotions contrast: dp_ca_skirental > 0, dualpage_autopromo == 0
    dp_ca_rows = [r for r in collected if r.get("baseline") == "dp_ca_skirental"]
    if not dp_ca_rows:
        errors.append("synthetic_e2e:missing_collected_dp_ca_skirental")
    elif not any(_is_pos_int(r.get("promotions")) for r in dp_ca_rows):
        errors.append("synthetic_e2e:dp_ca_skirental_zero_promotions")

    # 5) Tight-pool survival vs pool_exhausted vs safe_pool
    errors.extend(_validate_tight_pool_ablation(l1, stage_label="synthetic_e2e"))

    # 6) L2 completeness
    errors.extend(
        validate_l2_completeness(
            l1, l2_by_rk, require_zero_truncation_slice_stats=False
        )
    )

    metrics = {
        "n_l1_records": len(l1),
        "n_collected": len(collected),
        "baselines_seen": sorted({str(r.get("baseline")) for r in l1}),
        "max_dp_ca_promotions": max((int(r.get("promotions", 0)) for r in dp_ca_rows), default=0),
    }
    verdict = "PASS" if not errors else "FAIL"
    return {"stage": "synthetic_e2e", "verdict": verdict, "violations": errors, "metrics": metrics}


# ---------------------------------------------------------------------------
# Stage 2: `--stage l4_gate --out-dir <dir>`
# ---------------------------------------------------------------------------


def validate_stage_l4_gate(out_dir: Path) -> Dict[str, Any]:
    """Validate L4 GPU gate outputs + extrapolated dual-GPU CU <= 94.84 hard cap."""
    art = _discover_stage_artifacts(out_dir)
    errors: List[str] = list(art["errors"])
    l1 = art["l1_records"]
    l2_by_rk = art["l2_by_rk"]
    nvml_by_rk = art["nvml_by_rk"]

    if not l1:
        errors.append("l4_gate:no_l1_records_found")
        return {"stage": "l4_gate", "verdict": "FAIL", "violations": errors, "metrics": {}}

    # 1) Strict real-GPU L1 schema + provenance + NVML
    for rec in l1:
        errors.extend(
            validate_r7_l1_record(
                rec,
                allow_smoke=False,
                require_real_gpu=True,
                require_zero_truncation=True,
                expected_gpu_tag="l4",
            )
        )
    errors.extend(
        validate_homogeneity_and_provenance(
            l1, require_real_gpu=True, manifests=art["manifests"]
        )
    )
    errors.extend(validate_nvml_snapshots(l1, nvml_by_rk))

    collected = [r for r in l1 if str(r.get("status", "collected")).lower() == "collected"]

    # 2) Full zero-truncation Mooncake S1 + Qwen-Coder seed=42 coverage
    mc_s1_collected = [
        r
        for r in collected
        if r.get("workload") == WORKLOAD_MOONCAKE
        and _extract_mooncake_slice_id(r) == MOONCAKE_PRIMARY_SLICE
    ]
    qc_s42_collected = [
        r
        for r in collected
        if r.get("workload") == WORKLOAD_QWEN_CODER
        and _extract_qwen_seed(r) == QWEN_CODER_PRIMARY_SEED
    ]
    mc_s1_bls = {r.get("baseline") for r in mc_s1_collected}
    qc_s42_bls = {r.get("baseline") for r in qc_s42_collected}

    for req_bl in ("dp_ca_skirental", "cow_pllm_fp32"):
        if req_bl not in mc_s1_bls:
            errors.append(f"l4_gate:missing_mooncake_S1_collected:{req_bl}")
        if req_bl not in qc_s42_bls:
            errors.append(f"l4_gate:missing_qwen_seed42_collected:{req_bl}")

    all_bls = {r.get("baseline") for r in l1}
    if "cow_rw_ttt_bf16" not in all_bls:
        errors.append("l4_gate:missing_cow_rw_ttt_bf16_verification")

    # 3) Qwen-Coder dp_ca_skirental promotions > 0
    qc_dp_ca = [r for r in qc_s42_collected if r.get("baseline") == "dp_ca_skirental"]
    if qc_dp_ca and not any(_is_pos_int(r.get("promotions")) for r in qc_dp_ca):
        errors.append("l4_gate:qwen_seed42_dp_ca_skirental_zero_promotions")

    # 4) Tight-pool ablation verified
    errors.extend(_validate_tight_pool_ablation(l1, stage_label="l4_gate"))

    # 5) LRU evictions / bounded VRAM verified on L4
    for r in collected:
        rk = str(r.get("record_key") or "<no_rk>")
        pv = r.get("peak_vram_gib")
        if not _is_finite_number(pv) or not (0.0 < float(pv) <= L4_MAX_VRAM_GIB):
            errors.append(f"{rk}:l4_peak_vram_invalid_or_unbounded:{pv!r}")

    dp_evict = any(
        r.get("baseline") in DUALPAGE_BASELINES and _is_pos_int(r.get("lru_evictions"))
        for r in collected
    )
    cow_evict = any(
        r.get("baseline") in COW_BASELINES and _is_pos_int(r.get("lru_evictions"))
        for r in collected
    )
    lru_manifest_ok = any(
        isinstance(m, dict)
        and m.get("lru_bounded_vram_verified") is True
        and _is_pos_int(m.get("dp_lru_evictions", 0))
        and _is_pos_int(m.get("cow_lru_evictions", 0))
        for m in art["manifests"]
    )
    if not ((dp_evict and cow_evict) or lru_manifest_ok):
        errors.append(
            f"l4_gate:symmetric_lru_eviction_unverified:dp_evict={dp_evict},cow_evict={cow_evict}"
        )

    # 6) L2 completeness & exact zero-truncation output distribution check
    errors.extend(
        validate_l2_completeness(l1, l2_by_rk, require_zero_truncation_slice_stats=True)
    )

    # 7) L4 calibration & 94.84 CU dual-GPU hard cap
    errors.extend(validate_l4_calibration(art["calibration"], l1))

    metrics = {
        "n_l1_records": len(l1),
        "n_collected": len(collected),
        "mooncake_S1_baselines": sorted(str(b) for b in mc_s1_bls),
        "qwen_s42_baselines": sorted(str(b) for b in qc_s42_bls),
        "extrapolated_dual_gpu_cu": (
            art["calibration"].get("extrapolated_dual_gpu_cu")
            if isinstance(art["calibration"], dict)
            else None
        ),
    }
    verdict = "PASS" if not errors else "FAIL"
    return {"stage": "l4_gate", "verdict": verdict, "violations": errors, "metrics": metrics}


# ---------------------------------------------------------------------------
# Stage 3a: `--stage first_two_batches --out-dir <dir> --gpu-tag {a100,g4}`
# ---------------------------------------------------------------------------


def validate_stage_first_two_batches(out_dir: Path, gpu_tag: str) -> Dict[str, Any]:
    """Validate first 2 batches of an A100 or RTX PRO 6000 (`g4`) production run."""
    errors: List[str] = []
    if gpu_tag not in ("a100", "g4"):
        return {
            "stage": "first_two_batches",
            "verdict": "FAIL",
            "violations": [f"invalid_gpu_tag:{gpu_tag!r} (expected 'a100' or 'g4')"],
            "metrics": {},
        }

    art = _discover_stage_artifacts(out_dir)
    errors.extend(art["errors"])
    l1 = art["l1_records"]
    l2_by_rk = art["l2_by_rk"]
    nvml_by_rk = art["nvml_by_rk"]

    if not l1:
        errors.append(f"first_two_batches[{gpu_tag}]:no_l1_records_found")
        return {"stage": "first_two_batches", "verdict": "FAIL", "violations": errors, "metrics": {}}

    # 1) Strict real-GPU L1 schema + provenance + NVML + L2
    for rec in l1:
        errors.extend(
            validate_r7_l1_record(
                rec,
                allow_smoke=False,
                require_real_gpu=True,
                require_zero_truncation=True,
                expected_gpu_tag=gpu_tag,
            )
        )
    errors.extend(
        validate_homogeneity_and_provenance(
            l1, require_real_gpu=True, manifests=art["manifests"]
        )
    )
    errors.extend(validate_nvml_snapshots(l1, nvml_by_rk))
    errors.extend(
        validate_l2_completeness(l1, l2_by_rk, require_zero_truncation_slice_stats=True)
    )

    # 2) At least 1 complete knee Mooncake set + 1 complete knee Qwen-Coder set
    collected = [r for r in l1 if str(r.get("status", "collected")).lower() == "collected"]

    mc_groups: Dict[Tuple[Optional[float], Optional[str]], Set[str]] = {}
    qc_groups: Dict[Tuple[Optional[float], Optional[int]], Set[str]] = {}
    for r in collected:
        wl = r.get("workload")
        bl = r.get("baseline")
        qk = _qps_key(r.get("qps"))
        if wl == WORKLOAD_MOONCAKE and bl in CORE_BASELINES:
            sid = _extract_mooncake_slice_id(r)
            mc_groups.setdefault((qk, sid), set()).add(str(bl))
        elif wl == WORKLOAD_QWEN_CODER and bl in CORE_BASELINES:
            sd = _extract_qwen_seed(r)
            qc_groups.setdefault((qk, sd), set()).add(str(bl))

    complete_mc_sets = [k for k, bls in mc_groups.items() if bls == set(CORE_BASELINES)]
    complete_qc_sets = [k for k, bls in qc_groups.items() if bls == set(CORE_BASELINES)]

    if not complete_mc_sets:
        errors.append(
            f"first_two_batches[{gpu_tag}]:missing_complete_mooncake_3baseline_set"
        )
    if not complete_qc_sets:
        errors.append(
            f"first_two_batches[{gpu_tag}]:missing_complete_qwen_coder_3baseline_set"
        )

    # Check knee flag if any row marks is_knee
    any_knee_flag = any("is_knee" in r for r in collected)
    if any_knee_flag:
        mc_knee_complete = any(
            all(
                any(
                    r.get("workload") == WORKLOAD_MOONCAKE
                    and _qps_key(r.get("qps")) == qk
                    and _extract_mooncake_slice_id(r) == sid
                    and r.get("baseline") == bl
                    and r.get("is_knee") is True
                    for r in collected
                )
                for bl in CORE_BASELINES
            )
            for (qk, sid) in complete_mc_sets
        )
        qc_knee_complete = any(
            all(
                any(
                    r.get("workload") == WORKLOAD_QWEN_CODER
                    and _qps_key(r.get("qps")) == qk
                    and _extract_qwen_seed(r) == sd
                    and r.get("baseline") == bl
                    and r.get("is_knee") is True
                    for r in collected
                )
                for bl in CORE_BASELINES
            )
            for (qk, sd) in complete_qc_sets
        )
        if not mc_knee_complete:
            errors.append(f"first_two_batches[{gpu_tag}]:missing_knee_mooncake_set")
        if not qc_knee_complete:
            errors.append(f"first_two_batches[{gpu_tag}]:missing_knee_qwen_coder_set")

    # 3) Same-concurrency fairness check within each (workload, qps, slice/seed)
    conc_groups: Dict[Tuple[Any, ...], Set[int]] = {}
    for r in collected:
        if r.get("baseline") in CORE_BASELINES:
            rep = (
                _extract_mooncake_slice_id(r)
                if r.get("workload") == WORKLOAD_MOONCAKE
                else _extract_qwen_seed(r)
            )
            gkey = (r.get("workload"), _qps_key(r.get("qps")), rep)
            if _is_pos_int(r.get("concurrency_scale")):
                conc_groups.setdefault(gkey, set()).add(int(r["concurrency_scale"]))
    for gkey, cset in conc_groups.items():
        if len(cset) != 1:
            errors.append(
                f"first_two_batches[{gpu_tag}]:unequal_concurrency_scale:{gkey}:{sorted(cset)}"
            )

    metrics = {
        "gpu_tag": gpu_tag,
        "n_l1_records": len(l1),
        "n_collected": len(collected),
        "complete_mooncake_sets": len(complete_mc_sets),
        "complete_qwen_sets": len(complete_qc_sets),
    }
    verdict = "PASS" if not errors else "FAIL"
    return {
        "stage": "first_two_batches",
        "verdict": verdict,
        "violations": errors,
        "metrics": metrics,
    }


# ---------------------------------------------------------------------------
# Stage 3b / 4: `--stage full_matrix` (38 runs/GPU, 76 runs dual-GPU)
# ---------------------------------------------------------------------------


def _validate_single_gpu_full_matrix(
    gpu_dir: Path, gpu_tag: str
) -> Tuple[List[str], List[Dict[str, Any]], Dict[str, Any]]:
    """Validate strict 38-run single-GPU matrix for `a100` or `g4`."""
    errors: List[str] = []
    art = _discover_stage_artifacts(gpu_dir)
    errors.extend(art["errors"])
    l1 = art["l1_records"]
    l2_by_rk = art["l2_by_rk"]
    nvml_by_rk = art["nvml_by_rk"]
    tag = f"full_matrix[{gpu_tag}]"

    if not l1:
        return [f"{tag}:no_l1_records_found"], [], {}

    # 1) Per-record L1, provenance, NVML, L2 validation
    for rec in l1:
        errors.extend(
            validate_r7_l1_record(
                rec,
                allow_smoke=False,
                require_real_gpu=True,
                require_zero_truncation=True,
                expected_gpu_tag=gpu_tag,
            )
        )
    errors.extend(
        validate_homogeneity_and_provenance(
            l1, require_real_gpu=True, manifests=art["manifests"]
        )
    )
    errors.extend(validate_nvml_snapshots(l1, nvml_by_rk))
    errors.extend(
        validate_l2_completeness(l1, l2_by_rk, require_zero_truncation_slice_stats=True)
    )

    # 2) Exact 38-run structural matrix check
    if len(l1) != EXPECTED_RUNS_PER_GPU:
        errors.append(
            f"{tag}:wrong_total_runs:got={len(l1)},expected={EXPECTED_RUNS_PER_GPU}"
        )

    # Validate workloads & baselines whitelist
    mc_rows: List[Dict[str, Any]] = []
    qc_rows: List[Dict[str, Any]] = []
    for rec in l1:
        rk = str(rec.get("record_key") or "<no_rk>")
        wl = rec.get("workload")
        bl = rec.get("baseline")
        if wl not in REQUIRED_WORKLOADS:
            errors.append(f"{tag}:{rk}:unexpected_workload:{wl!r}")
            continue
        if bl not in ALL_VALID_BASELINES:
            errors.append(f"{tag}:{rk}:unexpected_baseline:{bl!r}")
            continue
        if wl == WORKLOAD_MOONCAKE:
            mc_rows.append(rec)
        else:
            qc_rows.append(rec)

    # --- Mooncake-ToolAgent (exact 18 runs) ---
    if len(mc_rows) != EXPECTED_MOONCAKE_RUNS_PER_GPU:
        errors.append(
            f"{tag}:mooncake_run_count_mismatch:got={len(mc_rows)},expected={EXPECTED_MOONCAKE_RUNS_PER_GPU}"
        )
    mc_cells: Set[Tuple[float, str, str]] = set()
    mc_by_qps: Dict[float, Dict[str, Set[str]]] = {}
    for rec in mc_rows:
        rk = str(rec.get("record_key") or "<no_rk>")
        bl = str(rec.get("baseline"))
        if bl not in CORE_BASELINES:
            errors.append(f"{tag}:{rk}:non_core_baseline_in_mooncake:{bl!r}")
            continue
        if str(rec.get("status", "")).lower() != "collected":
            errors.append(f"{tag}:{rk}:mooncake_core_not_collected:{rec.get('status')!r}")
        qk = _qps_key(rec.get("qps"))
        sid = _extract_mooncake_slice_id(rec)
        if qk is None:
            errors.append(f"{tag}:{rk}:invalid_qps:{rec.get('qps')!r}")
            continue
        if sid not in MOONCAKE_SLICES:
            errors.append(f"{tag}:{rk}:invalid_mooncake_slice:{sid!r}")
            continue
        cell = (qk, sid, bl)
        if cell in mc_cells:
            errors.append(f"{tag}:{rk}:duplicate_mooncake_cell:{cell}")
        mc_cells.add(cell)
        mc_by_qps.setdefault(qk, {}).setdefault(sid, set()).add(bl)

    if len(mc_by_qps) != EXPECTED_QPS_LEVELS_PER_WORKLOAD:
        errors.append(
            f"{tag}:mooncake_qps_level_count_mismatch:"
            f"got={len(mc_by_qps)},expected={EXPECTED_QPS_LEVELS_PER_WORKLOAD}"
        )
    else:
        mc_knee_qps_list: List[float] = []
        mc_non_knee_qps_list: List[float] = []
        for qk, by_sid in sorted(mc_by_qps.items()):
            if set(by_sid.keys()) == set(MOONCAKE_SLICES):
                mc_knee_qps_list.append(qk)
                for sid in MOONCAKE_SLICES:
                    if by_sid[sid] != set(CORE_BASELINES):
                        errors.append(
                            f"{tag}:mooncake_knee_missing_baselines:qps={qk},slice={sid},got={sorted(by_sid[sid])}"
                        )
            elif set(by_sid.keys()) == {MOONCAKE_PRIMARY_SLICE}:
                mc_non_knee_qps_list.append(qk)
                if by_sid[MOONCAKE_PRIMARY_SLICE] != set(CORE_BASELINES):
                    errors.append(
                        f"{tag}:mooncake_nonknee_missing_baselines:qps={qk},got={sorted(by_sid[MOONCAKE_PRIMARY_SLICE])}"
                    )
            else:
                errors.append(
                    f"{tag}:mooncake_invalid_slice_set_at_qps={qk}:got={sorted(by_sid.keys())}"
                )
        if len(mc_knee_qps_list) != 1 or len(mc_non_knee_qps_list) != 3:
            errors.append(
                f"{tag}:mooncake_knee_structure_invalid:"
                f"knee_qps={mc_knee_qps_list},non_knee_qps={mc_non_knee_qps_list}"
            )

    # --- Qwen-Bailian-Coder (exact 20 runs = 18 core + 2 tight-pool ablation) ---
    if len(qc_rows) != EXPECTED_QWEN_CODER_RUNS_PER_GPU:
        errors.append(
            f"{tag}:qwen_coder_run_count_mismatch:got={len(qc_rows)},expected={EXPECTED_QWEN_CODER_RUNS_PER_GPU}"
        )
    qc_core = [r for r in qc_rows if r.get("baseline") in CORE_BASELINES]
    qc_ablation = [r for r in qc_rows if r.get("baseline") == ABLATION_BASELINE]

    if len(qc_core) != 18:
        errors.append(f"{tag}:qwen_coder_core_count_mismatch:got={len(qc_core)},expected=18")
    if len(qc_ablation) != 2:
        errors.append(f"{tag}:qwen_coder_ablation_count_mismatch:got={len(qc_ablation)},expected=2")

    qc_cells: Set[Tuple[float, int, str]] = set()
    qc_by_qps: Dict[float, Dict[int, Set[str]]] = {}
    for rec in qc_core:
        rk = str(rec.get("record_key") or "<no_rk>")
        bl = str(rec.get("baseline"))
        if str(rec.get("status", "")).lower() != "collected":
            errors.append(f"{tag}:{rk}:qwen_core_not_collected:{rec.get('status')!r}")
        qk = _qps_key(rec.get("qps"))
        sd = _extract_qwen_seed(rec)
        if qk is None:
            errors.append(f"{tag}:{rk}:invalid_qps:{rec.get('qps')!r}")
            continue
        if sd not in QWEN_CODER_SEEDS:
            errors.append(f"{tag}:{rk}:invalid_qwen_seed:{sd!r}")
            continue
        cell = (qk, sd, bl)
        if cell in qc_cells:
            errors.append(f"{tag}:{rk}:duplicate_qwen_cell:{cell}")
        qc_cells.add(cell)
        qc_by_qps.setdefault(qk, {}).setdefault(sd, set()).add(bl)

    qc_knee_qps: Optional[float] = None
    if len(qc_by_qps) != EXPECTED_QPS_LEVELS_PER_WORKLOAD:
        errors.append(
            f"{tag}:qwen_qps_level_count_mismatch:"
            f"got={len(qc_by_qps)},expected={EXPECTED_QPS_LEVELS_PER_WORKLOAD}"
        )
    else:
        qc_knee_list: List[float] = []
        qc_non_knee_list: List[float] = []
        for qk, by_sd in sorted(qc_by_qps.items()):
            if set(by_sd.keys()) == set(QWEN_CODER_SEEDS):
                qc_knee_list.append(qk)
                for sd in QWEN_CODER_SEEDS:
                    if by_sd[sd] != set(CORE_BASELINES):
                        errors.append(
                            f"{tag}:qwen_knee_missing_baselines:qps={qk},seed={sd},got={sorted(by_sd[sd])}"
                        )
            elif set(by_sd.keys()) == {QWEN_CODER_PRIMARY_SEED}:
                qc_non_knee_list.append(qk)
                if by_sd[QWEN_CODER_PRIMARY_SEED] != set(CORE_BASELINES):
                    errors.append(
                        f"{tag}:qwen_nonknee_missing_baselines:qps={qk},got={sorted(by_sd[QWEN_CODER_PRIMARY_SEED])}"
                    )
            else:
                errors.append(
                    f"{tag}:qwen_invalid_seed_set_at_qps={qk}:got={sorted(by_sd.keys())}"
                )
        if len(qc_knee_list) != 1 or len(qc_non_knee_list) != 3:
            errors.append(
                f"{tag}:qwen_knee_structure_invalid:"
                f"knee_qps={qc_knee_list},non_knee_qps={qc_non_knee_list}"
            )
        else:
            qc_knee_qps = qc_knee_list[0]

    # Tight-pool ablation verification at Qwen-Coder knee seed=42
    ab_regimes = {r.get("pool_regime") for r in qc_ablation}
    if ab_regimes != set(ABLATION_POOL_REGIMES):
        errors.append(
            f"{tag}:qwen_ablation_pool_regimes_mismatch:"
            f"got={sorted(repr(x) for x in ab_regimes)},expected={sorted(ABLATION_POOL_REGIMES)}"
        )
    errors.extend(
        _validate_tight_pool_ablation(
            qc_rows,
            stage_label=tag,
            require_qwen_knee_qps=qc_knee_qps,
        )
    )

    # Same-concurrency fairness check across all 3 core baselines per cell
    conc_groups: Dict[Tuple[Any, ...], Set[int]] = {}
    for r in mc_rows + qc_core:
        rep = (
            _extract_mooncake_slice_id(r)
            if r.get("workload") == WORKLOAD_MOONCAKE
            else _extract_qwen_seed(r)
        )
        gkey = (r.get("workload"), _qps_key(r.get("qps")), rep)
        if _is_pos_int(r.get("concurrency_scale")):
            conc_groups.setdefault(gkey, set()).add(int(r["concurrency_scale"]))
    for gkey, cset in conc_groups.items():
        if len(cset) != 1:
            errors.append(f"{tag}:unequal_concurrency_scale:{gkey}:{sorted(cset)}")

    summary = {
        "gpu_tag": gpu_tag,
        "total_runs": len(l1),
        "mooncake_runs": len(mc_rows),
        "qwen_coder_runs": len(qc_rows),
        "mooncake_qps_levels": sorted(mc_by_qps.keys()),
        "qwen_qps_levels": sorted(qc_by_qps.keys()),
        "qwen_knee_qps": qc_knee_qps,
        "git_commit": l1[0].get("git_commit") if l1 else None,
        "model_revision": l1[0].get("model_revision") if l1 else None,
        "ttt_weights_sha256": l1[0].get("ttt_weights_sha256") if l1 else None,
    }
    return errors, l1, summary


_PROFILE_ONLY_DIFF_LINE_RE = re.compile(
    r'^"(?:safe_pool_chunks|dp_pool_chunks|max_cached_prefixes)"\s*:\s*\d+\s*,?\s*(?:#.*)?$'
)


def _git_cmd(args: Sequence[str]) -> Tuple[bool, str]:
    """Run a read-only git command anchored at `EXP_DIR` (fail-closed on any error)."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(EXP_DIR), *args],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        return (proc.returncode == 0), proc.stdout.strip()
    except Exception:
        return False, ""


def verify_cross_gpu_git_commit_equivalence(
    a100_commit: Any,
    g4_commit: Any,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Cryptographically verify cross-GPU `git_commit` provenance equivalence.

    Rules (fail-closed):
    - Exact match (`a100_commit == g4_commit`): PASS (`exact_match`).
    - Different commits (`a100_commit != g4_commit`): PASS ONLY IF `git` proves:
      (a) both commits resolve to valid commit SHAs,
      (b) `<g4>:src/dualpage` == `<a100>:src/dualpage`,
      (c) `<g4>:experiments/real_trace_loader.py` ==
          `<a100>:experiments/real_trace_loader.py`,
      (d) `git diff --name-only <g4>..<a100> -- src/ experiments/real_trace_loader.py`
          is strictly empty, and
      (e) if `experiments/r7_real_trace_eval.py` changed, every changed
          non-comment line only modifies per-GPU profile pool constants
          (`safe_pool_chunks` / `dp_pool_chunks` / `max_cached_prefixes`).
    """
    info: Dict[str, Any] = {
        "a100_git_commit": a100_commit,
        "g4_git_commit": g4_commit,
    }
    if not isinstance(a100_commit, str) or not isinstance(g4_commit, str):
        return False, "non_string_git_commit", info
    c_a = a100_commit.strip()
    c_g = g4_commit.strip()
    if not c_a or not c_g or c_a.startswith("-") or c_g.startswith("-"):
        return False, "invalid_git_commit_format", info

    if c_a == c_g:
        info["git_commit_equivalence"] = "exact_match"
        ok_t, tree_sha = _git_cmd(["rev-parse", f"{c_a}:src/dualpage"])
        ok_l, loader_sha = _git_cmd(
            ["rev-parse", f"{c_a}:experiments/real_trace_loader.py"]
        )
        if ok_t and tree_sha:
            info["src_dualpage_tree_sha"] = tree_sha
        if ok_l and loader_sha:
            info["real_trace_loader_blob_sha"] = loader_sha
        return True, "exact_match", info

    ok_a, full_a = _git_cmd(["rev-parse", "--verify", f"{c_a}^{{commit}}"])
    ok_g, full_g = _git_cmd(["rev-parse", "--verify", f"{c_g}^{{commit}}"])
    if not (ok_a and ok_g and full_a and full_g):
        return False, f"unresolvable_commits:a100={c_a!r},g4={c_g!r}", info
    info["a100_full_sha"] = full_a
    info["g4_full_sha"] = full_g

    ok_ta, tree_a = _git_cmd(["rev-parse", f"{full_a}:src/dualpage"])
    ok_tg, tree_g = _git_cmd(["rev-parse", f"{full_g}:src/dualpage"])
    if not (ok_ta and ok_tg and tree_a and tree_g) or tree_a != tree_g:
        return (
            False,
            f"src_dualpage_tree_mismatch:a100={tree_a!r},g4={tree_g!r}",
            info,
        )

    ok_la, loader_a = _git_cmd(
        ["rev-parse", f"{full_a}:experiments/real_trace_loader.py"]
    )
    ok_lg, loader_g = _git_cmd(
        ["rev-parse", f"{full_g}:experiments/real_trace_loader.py"]
    )
    if not (ok_la and ok_lg and loader_a and loader_g) or loader_a != loader_g:
        return (
            False,
            f"real_trace_loader_blob_mismatch:a100={loader_a!r},g4={loader_g!r}",
            info,
        )

    ok_cdiff, core_diff_files = _git_cmd(
        [
            "diff",
            "--name-only",
            f"{full_g}..{full_a}",
            "--",
            "src/",
            "experiments/real_trace_loader.py",
        ]
    )
    if not ok_cdiff or core_diff_files.strip():
        return (
            False,
            f"core_paths_changed:{core_diff_files.splitlines()}",
            info,
        )

    # Verify r7_real_trace_eval.py (if modified) only changed profile pool calibration constants
    ok_rdiff, runner_diff = _git_cmd(
        [
            "diff",
            "--unified=0",
            f"{full_g}..{full_a}",
            "--",
            "experiments/r7_real_trace_eval.py",
        ]
    )
    if not ok_rdiff:
        return False, "cannot_inspect_r7_runner_diff", info
    disallowed_lines: List[str] = []
    for raw_line in runner_diff.splitlines():
        if not raw_line or raw_line.startswith(("diff ", "index ", "--- ", "+++ ", "@@ ")):
            continue
        if raw_line[0] in ("+", "-"):
            body = raw_line[1:].strip()
            if not body or body.startswith("#"):
                continue
            if not _PROFILE_ONLY_DIFF_LINE_RE.fullmatch(body):
                disallowed_lines.append(body[:120])
    if disallowed_lines:
        return (
            False,
            f"r7_runner_non_profile_changes:{disallowed_lines[:3]}",
            info,
        )

    info.update(
        {
            "git_commit_equivalence": "cryptographic_core_tree_match",
            "src_dualpage_tree_sha": tree_a,
            "real_trace_loader_blob_sha": loader_a,
            "core_diff_empty": True,
            "r7_runner_diff_profile_only": True,
        }
    )
    return True, "cryptographic_core_tree_match", info


def validate_stage_full_matrix(
    *,
    a100_dir: Optional[Path] = None,
    g4_dir: Optional[Path] = None,
    gpu_dir: Optional[Path] = None,
    gpu_tag: Optional[str] = None,
) -> Dict[str, Any]:
    """Validate single-GPU (38 runs) or dual-GPU (76 runs) symmetric Round 7 matrix."""
    errors: List[str] = []
    metrics: Dict[str, Any] = {}

    if gpu_dir is not None:
        if gpu_tag not in ("a100", "g4"):
            return {
                "stage": "full_matrix",
                "verdict": "FAIL",
                "violations": [f"single_gpu_full_matrix_requires_gpu_tag_a100_or_g4:got={gpu_tag!r}"],
                "metrics": {},
            }
        errs, rows, summary = _validate_single_gpu_full_matrix(gpu_dir, gpu_tag)
        errors.extend(errs)
        metrics[gpu_tag] = summary
        metrics["total_runs"] = len(rows)
        verdict = "PASS" if not errors else "FAIL"
        return {"stage": "full_matrix", "verdict": verdict, "violations": errors, "metrics": metrics}

    if a100_dir is None or g4_dir is None:
        return {
            "stage": "full_matrix",
            "verdict": "FAIL",
            "violations": ["full_matrix_requires_both_a100_dir_and_g4_dir_or_single_gpu_dir"],
            "metrics": {},
        }

    a100_errs, a100_rows, a100_sum = _validate_single_gpu_full_matrix(a100_dir, "a100")
    g4_errs, g4_rows, g4_sum = _validate_single_gpu_full_matrix(g4_dir, "g4")
    errors.extend(a100_errs)
    errors.extend(g4_errs)
    metrics["a100"] = a100_sum
    metrics["g4"] = g4_sum

    all_rows = a100_rows + g4_rows
    metrics["total_runs"] = len(all_rows)
    if len(all_rows) != EXPECTED_DUAL_GPU_RUNS:
        errors.append(
            f"dual_gpu_total_runs_mismatch:got={len(all_rows)},expected={EXPECTED_DUAL_GPU_RUNS}"
        )
    if len(a100_rows) != len(g4_rows):
        errors.append(
            f"dual_gpu_asymmetric_run_counts:a100={len(a100_rows)}!=g4={len(g4_rows)}"
        )

    # Cross-GPU provenance & homogeneity lock across ALL 76 runs (anti-INC-031/INC-029)
    if all_rows:
        cross_keys = (
            "schema_version",
            "model_revision",
            "ttt_weights_sha256",
            "ttt_weights_verified",
            "measurement_mode",
            "profiler_backend",
            "bucket_taxonomy",
            "bar_height_basis",
            "itl_definition",
        )
        for ck in cross_keys:
            vals = {r.get(ck) for r in all_rows}
            if len(vals) != 1:
                errors.append(
                    f"dual_gpu_cross_mismatch_{ck}:{sorted(repr(v) for v in vals)}"
                )
        mids = {_get_model_id(r) for r in all_rows}
        if len(mids) != 1 or next(iter(mids)) != PINNED_MODEL_ID:
            errors.append(
                f"dual_gpu_cross_mismatch_model_id:{sorted(repr(v) for v in mids)}"
            )
        if not all(r.get("ttt_weights_verified") is True for r in all_rows):
            errors.append("dual_gpu_ttt_weights_verified_not_all_true")

        # Cross-GPU git_commit lock: identical OR cryptographically proven core-tree match
        a100_commits = {r.get("git_commit") for r in a100_rows}
        g4_commits = {r.get("git_commit") for r in g4_rows}
        if len(a100_commits) == 1 and len(g4_commits) == 1:
            c_a = next(iter(a100_commits))
            c_g = next(iter(g4_commits))
            equiv_ok, reason, prov_info = verify_cross_gpu_git_commit_equivalence(c_a, c_g)
            metrics["cross_gpu_provenance"] = prov_info
            if not equiv_ok:
                errors.append(
                    f"dual_gpu_cross_mismatch_git_commit:{sorted(repr(v) for v in (c_a, c_g))}:{reason}"
                )
        else:
            errors.append(
                f"dual_gpu_cross_mismatch_git_commit:"
                f"a100={sorted(repr(v) for v in a100_commits)},g4={sorted(repr(v) for v in g4_commits)}"
            )

    verdict = "PASS" if not errors else "FAIL"
    return {"stage": "full_matrix", "verdict": verdict, "violations": errors, "metrics": metrics}


# ---------------------------------------------------------------------------
# Built-in Standalone `--self-test` (Positive Fixtures + 17 Negative Canaries)
# ---------------------------------------------------------------------------


@dataclass
class _MockSpec:
    req_id: int
    prompt_ids: List[int]
    max_new_tokens: int
    arrival_time_ms: float
    prefix_key: Optional[Tuple[Any, ...]] = None


def _make_valid_l1_record(
    *,
    record_key: str,
    gpu_tag: str,
    workload: str,
    baseline: str,
    qps: float,
    slice_id: Optional[str] = None,
    seed: Optional[int] = None,
    pool_chunks: int = 32,
    pool_regime: str = "same_pool",
    status: str = "collected",
    smoke: bool = False,
    is_knee: bool = False,
    promotions: Optional[int] = None,
    lru_evictions: int = 4,
    num_requests: Optional[int] = None,
    resolved_max_gen_cap: Optional[int] = None,
    git_commit: str = "abc1234",
    ttt_weights_sha256: str = "a" * 64,
    model_revision: str = PINNED_MODEL_REVISION,
) -> Dict[str, Any]:
    if workload == WORKLOAD_MOONCAKE:
        sid = slice_id or "S1"
        st = MOONCAKE_SLICE_EXPECTATIONS[sid]
        n_req = st["num_requests"] if num_requests is None else num_requests
        gen_cap = st["out_max"] if resolved_max_gen_cap is None else resolved_max_gen_cap
        trace_sha = RAW_TRACE_SHA256["toolagent_trace.jsonl"]
        extra_id: Dict[str, Any] = {"slice_id": sid, "seed": 42}
    else:
        sd = 42 if seed is None else seed
        st = QWEN_CODER_SLICE_EXPECTATIONS[sd]
        n_req = st["num_requests"] if num_requests is None else num_requests
        gen_cap = st["out_max"] if resolved_max_gen_cap is None else resolved_max_gen_cap
        trace_sha = RAW_TRACE_SHA256["qwen_coder_blksz_16.jsonl"]
        extra_id = {"seed": sd, "slice_id": f"seed{sd}"}

    if promotions is None:
        if status == "collected" and baseline == "dp_ca_skirental" and workload == WORKLOAD_QWEN_CODER:
            promotions = 7
        else:
            promotions = 0

    is_collected = status == "collected"
    primal_b = 2 if baseline == "cow_rw_ttt_bf16" else 4
    rec: Dict[str, Any] = {
        # 40 exact Option B v2.1 fields
        "schema_version": SCHEMA_VERSION_R6,
        "git_commit": git_commit,
        "smoke": smoke,
        "track": "T1",
        "internal_primal_bytes_per_elem": 2,
        "primal_bytes_per_elem": primal_b,
        "concurrency_scale": 8,
        "measurement_mode": MEASUREMENT_MODE_CLEAN_TIMING,
        "profiler_backend": "none_clean_timing",
        "bucket_taxonomy": "r7_real_trace_e2e_serving",
        "bar_height_basis": "clean_wall_ms",
        "resolved_max_suffix_cap": 16384,
        "resolved_max_gen_cap": gen_cap,
        "itl_definition": ITL_DEFINITION_V1,
        "itl_p50_ms": 22.5 if is_collected else 0.0,
        "itl_p95_ms": 41.2 if is_collected else 0.0,
        "decode_step_tpot_p95_ms": 28.4 if is_collected else 0.0,
        "promotions": promotions,
        "auto_promoted_prefixes": 6 if baseline in DUALPAGE_BASELINES else 0,
        "guard_a_crossover_blocks": 2 if baseline == "dp_ca_skirental" else 0,
        "guard_a_skirental_blocks": 3 if baseline == "dp_ca_skirental" else 0,
        "guard_b_vram_blocks": 1 if baseline == "dp_ca_skirental" else 0,
        "guard_b_pool_fasttracks": 0,
        "max_live_vram_util_frac": 0.68,
        "t_promo_linear_ab": [5.05, 1.91],
        "controller_total_us_per_step": 6.4,
        "controller_decision_only_us_per_step": 2.1,
        "cg_replay_frac": 0.992 if is_collected else 0.0,
        "cg_bucket_replays_by_size": {"1": 120, "4": 480, "8": 960} if is_collected else {},
        "cg_eager_fallback_steps": 0,
        "cg_graph_pool_vram_gib": 0.42,
        "cg_bucket_capture_ms": 850.0,
        "cow_write_commits": 12 if baseline in COW_BASELINES else 0,
        "cow_snapshot_bytes_peak": 0,
        "pllm_ttt_state_bytes": 597688320 if baseline == "cow_pllm_fp32" else 0,
        "nvml_overhead_ratio": None,
        "rollback_count": 0,
        "rollback_top1_match_rate": None,
        "rollback_max_logit_diff": None,
        "n_spills": 0,
        # Round 7 identity, provenance, workload & telemetry fields
        "record_key": record_key,
        "gpu_tag": gpu_tag,
        "workload": workload,
        "baseline": baseline,
        "qps": qps,
        "is_knee": is_knee,
        "pool_chunks": pool_chunks,
        "pool_regime": pool_regime,
        "status": status,
        "num_requests": n_req,
        "completed_requests": n_req if is_collected else 0,
        "zero_output_truncation": True,
        "truncated_requests": 0,
        "model_id": PINNED_MODEL_ID,
        "model_revision": model_revision,
        "ttt_weights_sha256": ttt_weights_sha256,
        "ttt_weights_verified": True,
        "trace_source_sha256": trace_sha,
        "cold_start_requests": 10,
        "prefix_hit_requests": max(1, n_req - 10),
        "published_prefixes": 8,
        "lru_evictions": lru_evictions,
        "prefix_lru_capacity": 16,
        "peak_vram_gib": 18.2 if gpu_tag == "l4" else 31.5,
        "total_wall_ms": 150000.0 if workload == WORKLOAD_MOONCAKE else 320000.0,
        "clock_locked": False,
        "nvml_snapshot": {
            "sm_clock_mhz": 1950,
            "mem_clock_mhz": 6250,
            "power_w": 245.0,
            "temp_c": 61,
        },
        **extra_id,
    }
    return rec


def _make_exact_l2_rows_for_record(rec: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Build exact L2 per-request rows matching slice `num_requests`, `out_max`, `out_mean`."""
    if str(rec.get("status", "collected")).lower() != "collected":
        return []
    n = int(rec["num_requests"])
    exp = _expected_slice_stats_for_record(rec)
    if exp is not None and n == int(exp["num_requests"]):
        out_max = int(exp["out_max"])
        target_sum = int(round(float(exp["out_mean"]) * n))
        rem_n = n - 1
        rem_sum = max(rem_n, target_sum - out_max)
        base_v = rem_sum // rem_n
        extra = rem_sum % rem_n
        lens = [out_max] + [base_v + (1 if i < extra else 0) for i in range(rem_n)]
    else:
        cap = int(rec.get("resolved_max_gen_cap", 32))
        lens = [min(cap, 16 + (i % 8)) for i in range(n)]

    rows: List[Dict[str, Any]] = []
    for i, gt in enumerate(lens):
        rows.append(
            {
                "record_key": rec["record_key"],
                "req_id": i,
                "ttft_ms": 85.0 + 0.5 * i,
                "p50_itl_ms": 21.0,
                "p95_itl_ms": 38.5 + 0.1 * i,
                "p99_itl_ms": 44.0,
                "generated_tokens": int(gt),
            }
        )
    return rows


def _write_fixture_dir(
    root: Path,
    l1_rows: Sequence[Dict[str, Any]],
    l2_rows: Sequence[Dict[str, Any]],
    *,
    calibration: Optional[Dict[str, Any]] = None,
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    with (root / "r7_l1_records.jsonl").open("w", encoding="utf-8") as f:
        for r in l1_rows:
            f.write(json.dumps(r) + "\n")
    with gzip.open(root / "r7_l2_requests.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in l2_rows:
            f.write(json.dumps(r) + "\n")
    if calibration is not None:
        (root / "r7_l4_calibration.json").write_text(
            json.dumps(calibration, indent=2), encoding="utf-8"
        )


def _build_full_gpu_matrix_rows(
    gpu_tag: str,
    *,
    mc_qps: Sequence[float] = (0.5, 1.0, 1.5, 2.0),
    qc_qps: Sequence[float] = (0.2, 0.4, 0.6, 0.8),
    git_commit: str = "abc1234",
    ttt_weights_sha256: str = "a" * 64,
    model_revision: str = PINNED_MODEL_REVISION,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    l1: List[Dict[str, Any]] = []
    l2: List[Dict[str, Any]] = []
    mc_knee = mc_qps[2]
    qc_knee = qc_qps[2]

    # Mooncake: 3 non-knee x S1 x 3 core + 1 knee x {S1,S2,S3} x 3 core = 18
    for q in mc_qps:
        slices = MOONCAKE_SLICES if q == mc_knee else (MOONCAKE_PRIMARY_SLICE,)
        for sid in slices:
            for bl in sorted(CORE_BASELINES):
                rk = f"{gpu_tag}__mc__q{q}__{sid}__{bl}"
                rec = _make_valid_l1_record(
                    record_key=rk,
                    gpu_tag=gpu_tag,
                    workload=WORKLOAD_MOONCAKE,
                    baseline=bl,
                    qps=q,
                    slice_id=sid,
                    is_knee=(q == mc_knee),
                    git_commit=git_commit,
                    ttt_weights_sha256=ttt_weights_sha256,
                    model_revision=model_revision,
                )
                l1.append(rec)
                l2.extend(_make_exact_l2_rows_for_record(rec))

    # Qwen-Coder: 3 non-knee x s42 x 3 core + 1 knee x {42,123,777} x 3 core = 18
    for q in qc_qps:
        seeds = QWEN_CODER_SEEDS if q == qc_knee else (QWEN_CODER_PRIMARY_SEED,)
        for sd in seeds:
            for bl in sorted(CORE_BASELINES):
                rk = f"{gpu_tag}__qc__q{q}__s{sd}__{bl}"
                rec = _make_valid_l1_record(
                    record_key=rk,
                    gpu_tag=gpu_tag,
                    workload=WORKLOAD_QWEN_CODER,
                    baseline=bl,
                    qps=q,
                    seed=sd,
                    pool_chunks=24,
                    pool_regime="same_pool",
                    is_knee=(q == qc_knee),
                    git_commit=git_commit,
                    ttt_weights_sha256=ttt_weights_sha256,
                    model_revision=model_revision,
                )
                l1.append(rec)
                l2.extend(_make_exact_l2_rows_for_record(rec))

    # +2 tight-pool ablation runs at Qwen-Coder knee seed=42
    same_rec = _make_valid_l1_record(
        record_key=f"{gpu_tag}__qc__q{qc_knee}__s42__autopromo__same_pool",
        gpu_tag=gpu_tag,
        workload=WORKLOAD_QWEN_CODER,
        baseline=ABLATION_BASELINE,
        qps=qc_knee,
        seed=42,
        pool_chunks=24,
        pool_regime="same_pool",
        status="pool_exhausted",
        is_knee=True,
        promotions=0,
        git_commit=git_commit,
        ttt_weights_sha256=ttt_weights_sha256,
        model_revision=model_revision,
    )
    safe_rec = _make_valid_l1_record(
        record_key=f"{gpu_tag}__qc__q{qc_knee}__s42__autopromo__safe_pool",
        gpu_tag=gpu_tag,
        workload=WORKLOAD_QWEN_CODER,
        baseline=ABLATION_BASELINE,
        qps=qc_knee,
        seed=42,
        pool_chunks=48,
        pool_regime="safe_pool",
        status="collected",
        is_knee=True,
        promotions=0,
        git_commit=git_commit,
        ttt_weights_sha256=ttt_weights_sha256,
        model_revision=model_revision,
    )
    l1.extend([same_rec, safe_rec])
    l2.extend(_make_exact_l2_rows_for_record(safe_rec))
    return l1, l2


def _build_synthetic_trace_fixture(
    *,
    kind: str,
    n_reqs: int = 6,
) -> Tuple[List[_MockSpec], Dict[Any, List[int]], Dict[str, Any], List[Dict[str, Any]], Dict[str, Any], str]:
    """Build a self-consistent tiny synthetic trace fixture for pure Stage 0 self-test."""
    blk_sz = MOONCAKE_BLOCK_SIZE if kind == WORKLOAD_MOONCAKE else QWEN_CODER_BLOCK_SIZE
    blocks_per_c = CHUNK_SIZE_C // blk_sz
    fake_sha = "1" * 64 if kind == WORKLOAD_MOONCAKE else "2" * 64

    def _tok_block(hid: int) -> List[int]:
        base = (hid * 31 + 17) % 10000
        return [base + (j % 97) for j in range(blk_sz)]

    raw_rows: List[Dict[str, Any]] = []
    specs: List[_MockSpec] = []
    # Shared prefix = 1 chunk (1024 tokens) using hash_ids [100..100+blocks_per_c-1]
    shared_hids = list(range(100, 100 + blocks_per_c))
    next_priv_hid = 1000
    target_qps = 1.0 if kind == WORKLOAD_MOONCAKE else 0.5

    # Build raw rows: req 0..1 share prefix (multi-turn session 0), req 2..5 single-turn
    outputs = [120, 480, 90, 210, 310, 60]
    raw_ts_list = [1000.0 + i * 250.0 for i in range(n_reqs)]
    if kind == WORKLOAD_QWEN_CODER:
        raw_ts_list = [10.0 + i * 5.0 for i in range(n_reqs)]

    for i in range(n_reqs):
        if i in (0, 1):
            # 1 shared chunk + 1 private chunk (1-2c hit on i=1, miss on i=0)
            priv = list(range(next_priv_hid, next_priv_hid + blocks_per_c))
            next_priv_hid += blocks_per_c
            hids = shared_hids + priv
        elif i == 2:
            # Shared chunk + small sub-chunk suffix (sub hit)
            hids = shared_hids + [next_priv_hid]
            next_priv_hid += 1
        else:
            # Cold-start unique chunks
            hids = list(range(next_priv_hid, next_priv_hid + blocks_per_c))
            next_priv_hid += blocks_per_c
        prompt: List[int] = []
        for h in hids:
            prompt.extend(_tok_block(h))
        row: Dict[str, Any] = {
            "timestamp": raw_ts_list[i],
            "input_length": len(prompt),
            "output_length": outputs[i],
            "hash_ids": hids,
        }
        if kind == WORKLOAD_QWEN_CODER:
            row["chat_id"] = 10 + i
            row["parent_chat_id"] = 10 if i == 1 else -1
            row["turn"] = 2 if i == 1 else 1
        raw_rows.append(row)

    # Scale timestamps proportionally to exact target_qps via (n-1)/span_s
    t0 = raw_ts_list[0]
    raw_span = raw_ts_list[-1] - t0
    target_span_ms = (float(n_reqs - 1) / target_qps) * 1000.0
    for i in range(n_reqs):
        prompt = []
        for h in raw_rows[i]["hash_ids"]:
            prompt.extend(_tok_block(h))
        arr_ms = ((raw_ts_list[i] - t0) / raw_span) * target_span_ms
        specs.append(
            _MockSpec(
                req_id=i,
                prompt_ids=prompt,
                max_new_tokens=outputs[i],
                arrival_time_ms=arr_ms,
                prefix_key=None,
            )
        )

    actual_stats = compute_c1024_trace_stats(specs)
    exp_stats: Dict[str, Any] = dict(actual_stats)
    if kind == WORKLOAD_MOONCAKE:
        exp_stats["frac"] = 0.0
    else:
        exp_stats["num_sessions"] = n_reqs - 1
        exp_stats["num_multi_turn_sessions"] = 1
        exp_stats["num_single_turn_sessions"] = n_reqs - 2

    meta: Dict[str, Any] = {
        "source_sha256": fake_sha,
        "selected_line_indices": list(range(n_reqs)),
        "zero_output_truncation": True,
    }
    if kind == WORKLOAD_QWEN_CODER:
        meta["num_sessions"] = n_reqs - 1
        meta["num_multi_turn_sessions"] = 1
        meta["num_single_turn_sessions"] = n_reqs - 2

    return specs, {}, meta, raw_rows, exp_stats, fake_sha


def run_self_test() -> int:
    """Run standalone positive controls and all adversarial negative canaries."""
    results: List[Tuple[str, str, bool, str]] = []

    def _record_pos(name: str, violations: List[str]) -> None:
        ok = len(violations) == 0
        detail = "0 violations" if ok else f"UNEXPECTED FAIL ({len(violations)}): {violations[0]}"
        results.append((name, "POS", ok, detail))

    def _record_neg(name: str, violations: List[str], expected_substr: str) -> None:
        caught = len(violations) > 0 and any(expected_substr in v for v in violations)
        if caught:
            hit = next(v for v in violations if expected_substr in v)
            detail = f"CAUGHT ({len(violations)}): {hit}"
        elif violations:
            detail = f"WRONG REASON ({len(violations)}): {violations[0]} (wanted {expected_substr!r})"
        else:
            detail = f"MISSED! 0 violations (wanted {expected_substr!r})"
        results.append((name, "NEG", caught, detail))

    with tempfile.TemporaryDirectory(prefix="eval_contract_r7_selftest_") as tmp:
        tmp_path = Path(tmp)

        # ---- POSITIVE CONTROLS ----
        # POS-01: Trace slice Mooncake bijection + zero truncation + stats
        mc_specs, mc_cp, mc_meta, mc_raw, mc_exp, mc_sha = _build_synthetic_trace_fixture(
            kind=WORKLOAD_MOONCAKE
        )
        errs, _ = validate_trace_slice_contract(
            kind=WORKLOAD_MOONCAKE,
            slice_label="S_syn",
            specs=mc_specs,
            common_prefixes=mc_cp,
            meta=mc_meta,
            all_raw_rows=mc_raw,
            expected_sha256=mc_sha,
            expected_stats=mc_exp,
            target_qps=1.0,
            global_hid_to_block={},
            global_block_to_hid={},
        )
        _record_pos("POS-01_trace_mooncake_slice", errs)

        # POS-02: Trace slice Qwen-Coder unbiased whole-session sampling
        qc_specs, qc_cp, qc_meta, qc_raw, qc_exp, qc_sha = _build_synthetic_trace_fixture(
            kind=WORKLOAD_QWEN_CODER
        )
        errs, _ = validate_trace_slice_contract(
            kind=WORKLOAD_QWEN_CODER,
            slice_label="seed_syn",
            specs=qc_specs,
            common_prefixes=qc_cp,
            meta=qc_meta,
            all_raw_rows=qc_raw,
            expected_sha256=qc_sha,
            expected_stats=qc_exp,
            target_qps=0.5,
            global_hid_to_block={},
            global_block_to_hid={},
        )
        _record_pos("POS-02_trace_qwen_unbiased_sessions", errs)

        # POS-03: synthetic_e2e fixture
        syn_dir = tmp_path / "pos_synthetic_e2e"
        syn_l1 = [
            _make_valid_l1_record(
                record_key="syn_dp_ca",
                gpu_tag="cpu",
                workload=WORKLOAD_QWEN_CODER,
                baseline="dp_ca_skirental",
                qps=1.0,
                seed=42,
                pool_chunks=8,
                pool_regime="same_pool",
                smoke=True,
                promotions=3,
                lru_evictions=3,
                num_requests=8,
                resolved_max_gen_cap=64,
            ),
            _make_valid_l1_record(
                record_key="syn_cow_fp32",
                gpu_tag="cpu",
                workload=WORKLOAD_QWEN_CODER,
                baseline="cow_pllm_fp32",
                qps=1.0,
                seed=42,
                pool_chunks=8,
                pool_regime="same_pool",
                smoke=True,
                promotions=0,
                lru_evictions=3,
                num_requests=8,
                resolved_max_gen_cap=64,
            ),
            _make_valid_l1_record(
                record_key="syn_auto_same",
                gpu_tag="cpu",
                workload=WORKLOAD_QWEN_CODER,
                baseline=ABLATION_BASELINE,
                qps=1.0,
                seed=42,
                pool_chunks=8,
                pool_regime="same_pool",
                status="pool_exhausted",
                smoke=True,
                promotions=0,
                lru_evictions=0,
                num_requests=8,
                resolved_max_gen_cap=64,
            ),
            _make_valid_l1_record(
                record_key="syn_auto_safe",
                gpu_tag="cpu",
                workload=WORKLOAD_QWEN_CODER,
                baseline=ABLATION_BASELINE,
                qps=1.0,
                seed=42,
                pool_chunks=16,
                pool_regime="safe_pool",
                status="collected",
                smoke=True,
                promotions=0,
                lru_evictions=2,
                num_requests=8,
                resolved_max_gen_cap=64,
            ),
        ]
        syn_l2: List[Dict[str, Any]] = []
        for r in syn_l1:
            syn_l2.extend(_make_exact_l2_rows_for_record(r))
        _write_fixture_dir(syn_dir, syn_l1, syn_l2)
        res = validate_stage_synthetic_e2e(syn_dir)
        _record_pos("POS-03_synthetic_e2e", res["violations"])

        # POS-04: l4_gate fixture
        l4_dir = tmp_path / "pos_l4_gate"
        l4_l1 = [
            _make_valid_l1_record(
                record_key="l4_mc_s1_dp_ca",
                gpu_tag="l4",
                workload=WORKLOAD_MOONCAKE,
                baseline="dp_ca_skirental",
                qps=0.5,
                slice_id="S1",
                pool_chunks=24,
            ),
            _make_valid_l1_record(
                record_key="l4_mc_s1_cow_fp32",
                gpu_tag="l4",
                workload=WORKLOAD_MOONCAKE,
                baseline="cow_pllm_fp32",
                qps=0.5,
                slice_id="S1",
                pool_chunks=24,
            ),
            _make_valid_l1_record(
                record_key="l4_mc_s1_cow_bf16",
                gpu_tag="l4",
                workload=WORKLOAD_MOONCAKE,
                baseline="cow_rw_ttt_bf16",
                qps=0.5,
                slice_id="S1",
                pool_chunks=24,
            ),
            _make_valid_l1_record(
                record_key="l4_qc_s42_dp_ca",
                gpu_tag="l4",
                workload=WORKLOAD_QWEN_CODER,
                baseline="dp_ca_skirental",
                qps=0.25,
                seed=42,
                pool_chunks=20,
                pool_regime="same_pool",
                promotions=6,
            ),
            _make_valid_l1_record(
                record_key="l4_qc_s42_cow_fp32",
                gpu_tag="l4",
                workload=WORKLOAD_QWEN_CODER,
                baseline="cow_pllm_fp32",
                qps=0.25,
                seed=42,
                pool_chunks=20,
                pool_regime="same_pool",
            ),
            _make_valid_l1_record(
                record_key="l4_qc_s42_auto_same",
                gpu_tag="l4",
                workload=WORKLOAD_QWEN_CODER,
                baseline=ABLATION_BASELINE,
                qps=0.25,
                seed=42,
                pool_chunks=20,
                pool_regime="same_pool",
                status="pool_exhausted",
                promotions=0,
            ),
            _make_valid_l1_record(
                record_key="l4_qc_s42_auto_safe",
                gpu_tag="l4",
                workload=WORKLOAD_QWEN_CODER,
                baseline=ABLATION_BASELINE,
                qps=0.25,
                seed=42,
                pool_chunks=40,
                pool_regime="safe_pool",
                status="collected",
                promotions=0,
            ),
        ]
        l4_l2: List[Dict[str, Any]] = []
        for r in l4_l1:
            l4_l2.extend(_make_exact_l2_rows_for_record(r))
        l4_cal = {
            "mooncake_s1_wall_s": 150.0,
            "qwen_s42_wall_s": 320.0,
            "a100_est_cu": 40.93,
            "g4_est_cu": 34.04,
            "l4_gate_cu": 0.91,
            "extrapolated_dual_gpu_cu": 75.88,
        }
        _write_fixture_dir(l4_dir, l4_l1, l4_l2, calibration=l4_cal)
        res = validate_stage_l4_gate(l4_dir)
        _record_pos("POS-04_l4_gate", res["violations"])

        # POS-05: first_two_batches fixture (a100)
        f2_dir = tmp_path / "pos_first_two_batches"
        f2_l1: List[Dict[str, Any]] = []
        f2_l2: List[Dict[str, Any]] = []
        for bl in sorted(CORE_BASELINES):
            r_mc = _make_valid_l1_record(
                record_key=f"a100_mc_knee_S1_{bl}",
                gpu_tag="a100",
                workload=WORKLOAD_MOONCAKE,
                baseline=bl,
                qps=1.0,
                slice_id="S1",
                is_knee=True,
            )
            r_qc = _make_valid_l1_record(
                record_key=f"a100_qc_knee_s42_{bl}",
                gpu_tag="a100",
                workload=WORKLOAD_QWEN_CODER,
                baseline=bl,
                qps=0.4,
                seed=42,
                is_knee=True,
            )
            f2_l1.extend([r_mc, r_qc])
            f2_l2.extend(_make_exact_l2_rows_for_record(r_mc))
            f2_l2.extend(_make_exact_l2_rows_for_record(r_qc))
        _write_fixture_dir(f2_dir, f2_l1, f2_l2)
        res = validate_stage_first_two_batches(f2_dir, "a100")
        _record_pos("POS-05_first_two_batches_a100", res["violations"])

        # POS-06: full_matrix dual-GPU 76-run fixture
        a100_dir = tmp_path / "pos_full_a100"
        g4_dir = tmp_path / "pos_full_g4"
        a100_l1, a100_l2 = _build_full_gpu_matrix_rows(
            "a100", mc_qps=(0.4, 0.8, 1.2, 1.6), qc_qps=(0.15, 0.3, 0.45, 0.6)
        )
        g4_l1, g4_l2 = _build_full_gpu_matrix_rows(
            "g4", mc_qps=(0.6, 1.2, 1.8, 2.4), qc_qps=(0.25, 0.5, 0.75, 1.0)
        )
        _write_fixture_dir(a100_dir, a100_l1, a100_l2)
        _write_fixture_dir(g4_dir, g4_l1, g4_l2)
        res = validate_stage_full_matrix(a100_dir=a100_dir, g4_dir=g4_dir)
        _record_pos("POS-06_full_matrix_dual_gpu_76", res["violations"])

        # POS-07: single-GPU full_matrix 38-run fixture
        res = validate_stage_full_matrix(gpu_dir=a100_dir, gpu_tag="a100")
        _record_pos("POS-07_full_matrix_single_gpu_38", res["violations"])

        # POS-08: cross-GPU cryptographically verified identical core-engine commits (0889807 vs 49f2875)
        ok_c1, _ = _git_cmd(["rev-parse", "--verify", "0889807^{commit}"])
        ok_c2, _ = _git_cmd(["rev-parse", "--verify", "49f2875^{commit}"])
        if ok_c1 and ok_c2:
            crypto_a100_dir = tmp_path / "pos_08_crypto_a100"
            crypto_g4_dir = tmp_path / "pos_08_crypto_g4"
            ca_l1, ca_l2 = _build_full_gpu_matrix_rows(
                "a100", mc_qps=(0.2, 0.4, 0.65, 1.0), qc_qps=(0.06, 0.12, 0.2, 0.35), git_commit="49f2875"
            )
            cg_l1, cg_l2 = _build_full_gpu_matrix_rows(
                "g4", mc_qps=(0.35, 0.65, 1.0, 1.5), qc_qps=(0.1, 0.2, 0.3, 0.5), git_commit="0889807"
            )
            _write_fixture_dir(crypto_a100_dir, ca_l1, ca_l2)
            _write_fixture_dir(crypto_g4_dir, cg_l1, cg_l2)
            res = validate_stage_full_matrix(a100_dir=crypto_a100_dir, g4_dir=crypto_g4_dir)
            _record_pos("POS-08_full_matrix_cross_gpu_crypto_core_match", res["violations"])

        # ---- 10 MANDATORY NEGATIVE CANARIES (+ sub-canaries & anti-cheat extras) ----

        # Canary 1a: truncated output at trace-loader level (max_new_tokens=160 != raw)
        bad_mc_specs = copy.deepcopy(mc_specs)
        bad_mc_specs[1].max_new_tokens = 160  # raw["output_length"] == 480
        errs, _ = validate_trace_slice_contract(
            kind=WORKLOAD_MOONCAKE,
            slice_label="S_trunc",
            specs=bad_mc_specs,
            common_prefixes={},
            meta=mc_meta,
            all_raw_rows=mc_raw,
            expected_sha256=mc_sha,
            expected_stats=mc_exp,
            target_qps=1.0,
            global_hid_to_block={},
            global_block_to_hid={},
        )
        _record_neg("NEG-01a_canary1_trace_truncated_output_160", errs, "output_truncation")

        # Canary 1b: truncated output via resolved_max_gen_cap=160 on L1 record
        bad_rec = copy.deepcopy(l4_l1[0])
        bad_rec["resolved_max_gen_cap"] = 160
        errs = validate_r7_l1_record(bad_rec, allow_smoke=False, require_real_gpu=True)
        _record_neg("NEG-01b_canary1_l1_resolved_max_gen_cap_160", errs, "output_truncated")

        # Canary 2: biased Qwen-Coder sampling (num_single_turn_sessions == 0 & wrong n / out_mean)
        bad_qc_specs = [qc_specs[0], qc_specs[1]]
        bad_qc_meta = {
            "source_sha256": qc_sha,
            "selected_line_indices": [0, 1],
            "zero_output_truncation": True,
            "num_sessions": 1,
            "num_multi_turn_sessions": 1,
            "num_single_turn_sessions": 0,
        }
        errs, _ = validate_trace_slice_contract(
            kind=WORKLOAD_QWEN_CODER,
            slice_label="seed_biased",
            specs=bad_qc_specs,
            common_prefixes={},
            meta=bad_qc_meta,
            all_raw_rows=qc_raw,
            expected_sha256=qc_sha,
            expected_stats=qc_exp,
            target_qps=0.5,
            global_hid_to_block={},
            global_block_to_hid={},
        )
        _record_neg("NEG-02_canary2_biased_qwen_zero_single_turn", errs, "biased_sampling_zero_single_turn_sessions")

        # Canary 3a: missing required 40-field L1 key
        bad_rec = copy.deepcopy(l4_l1[0])
        del bad_rec["guard_b_vram_blocks"]
        errs = validate_r7_l1_record(bad_rec)
        _record_neg("NEG-03a_canary3_missing_40field_key", errs, "missing_required_field:guard_b_vram_blocks")

        # Canary 3b: n_spills > 0
        bad_rec = copy.deepcopy(l4_l1[0])
        bad_rec["n_spills"] = 1
        errs = validate_r7_l1_record(bad_rec)
        _record_neg("NEG-03b_canary3_nonzero_spills", errs, "nonzero_kernel_spills")

        # Canary 3c: cow_snapshot_bytes_peak > 0
        bad_rec = copy.deepcopy(l4_l1[0])
        bad_rec["cow_snapshot_bytes_peak"] = 4096
        errs = validate_r7_l1_record(bad_rec)
        _record_neg("NEG-03c_canary3_nonzero_cow_snapshot", errs, "nonzero_cow_snapshot_bytes_peak")

        # Canary 3d: measurement_mode != "clean_timing"
        bad_rec = copy.deepcopy(l4_l1[0])
        bad_rec["measurement_mode"] = "hw_counter"
        errs = validate_r7_l1_record(bad_rec)
        _record_neg("NEG-03d_canary3_bad_measurement_mode", errs, "invalid_measurement_mode")

        # Canary 4: cg_replay_frac < 0.95 on real GPU record
        bad_rec = copy.deepcopy(l4_l1[0])
        bad_rec["cg_replay_frac"] = 0.94
        errs = validate_r7_l1_record(bad_rec, require_real_gpu=True)
        _record_neg("NEG-04_canary4_low_cg_replay_frac", errs, "low_cg_replay_frac")

        # Canary 5: promotions == 0 on Qwen-Bailian-Coder dp_ca_skirental collected row
        bad_rec = copy.deepcopy(l4_l1[3])
        assert bad_rec["workload"] == WORKLOAD_QWEN_CODER and bad_rec["baseline"] == "dp_ca_skirental"
        bad_rec["promotions"] = 0
        errs = validate_r7_l1_record(bad_rec, require_real_gpu=True)
        _record_neg("NEG-05_canary5_zero_promotions_qwen_dp_ca", errs, "zero_promotions_on_qwen_coder_dp_ca_skirental")

        # Canary 6a: mismatched model_revision across GPUs (INC-031)
        bad_g4_rev = tmp_path / "neg_06a_bad_rev_g4"
        b_l1, b_l2 = _build_full_gpu_matrix_rows(
            "g4", model_revision="0" * 40
        )
        _write_fixture_dir(bad_g4_rev, b_l1, b_l2)
        res = validate_stage_full_matrix(a100_dir=a100_dir, g4_dir=bad_g4_rev)
        _record_neg("NEG-06a_canary6_mismatched_model_revision", res["violations"], "model_revision")

        # Canary 6b: mismatched ttt_weights_sha256 across GPUs
        bad_g4_w = tmp_path / "neg_06b_bad_weights_g4"
        b_l1, b_l2 = _build_full_gpu_matrix_rows(
            "g4", ttt_weights_sha256="b" * 64
        )
        _write_fixture_dir(bad_g4_w, b_l1, b_l2)
        res = validate_stage_full_matrix(a100_dir=a100_dir, g4_dir=bad_g4_w)
        _record_neg("NEG-06b_canary6_mismatched_ttt_weights_sha256", res["violations"], "dual_gpu_cross_mismatch_ttt_weights_sha256")

        # Canary 6c: mismatched unresolvable git_commit across GPUs
        bad_g4_git = tmp_path / "neg_06c_bad_git_g4"
        b_l1, b_l2 = _build_full_gpu_matrix_rows(
            "g4", git_commit="deadbee"
        )
        _write_fixture_dir(bad_g4_git, b_l1, b_l2)
        res = validate_stage_full_matrix(a100_dir=a100_dir, g4_dir=bad_g4_git)
        _record_neg("NEG-06c_canary6_mismatched_git_commit", res["violations"], "dual_gpu_cross_mismatch_git_commit")

        # Canary 6d: real repo commits with diverged src/dualpage core tree (d1df77e vs 0889807)
        ok_old, _ = _git_cmd(["rev-parse", "--verify", "d1df77e^{commit}"])
        ok_new, _ = _git_cmd(["rev-parse", "--verify", "0889807^{commit}"])
        if ok_old and ok_new:
            div_a100_dir = tmp_path / "neg_06d_div_a100"
            div_g4_dir = tmp_path / "neg_06d_div_g4"
            da_l1, da_l2 = _build_full_gpu_matrix_rows("a100", git_commit="d1df77e")
            dg_l1, dg_l2 = _build_full_gpu_matrix_rows("g4", git_commit="0889807")
            _write_fixture_dir(div_a100_dir, da_l1, da_l2)
            _write_fixture_dir(div_g4_dir, dg_l1, dg_l2)
            res = validate_stage_full_matrix(a100_dir=div_a100_dir, g4_dir=div_g4_dir)
            _record_neg("NEG-06d_canary6_diverged_core_src_commits", res["violations"], "src_dualpage_tree_mismatch")

        # Canary 7a: missing baseline / asymmetric GPU matrix (< 38 runs)
        bad_g4_asym = tmp_path / "neg_07a_asym_g4"
        dropped_l1 = [r for r in g4_l1 if not (r["workload"] == WORKLOAD_MOONCAKE and r["baseline"] == "cow_rw_ttt_bf16")]
        kept_rks = {r["record_key"] for r in dropped_l1}
        dropped_l2 = [r for r in g4_l2 if r["record_key"] in kept_rks]
        _write_fixture_dir(bad_g4_asym, dropped_l1, dropped_l2)
        res = validate_stage_full_matrix(a100_dir=a100_dir, g4_dir=bad_g4_asym)
        _record_neg("NEG-07a_canary7_missing_baseline_asymmetric_matrix", res["violations"], "wrong_total_runs")

        # Canary 7b: missing knee 3-slice repeats (drop S2/S3 on Mooncake knee)
        bad_g4_knee = tmp_path / "neg_07b_missing_knee_g4"
        nk_l1 = [r for r in g4_l1 if not (r["workload"] == WORKLOAD_MOONCAKE and r.get("slice_id") in ("S2", "S3"))]
        kept_rks = {r["record_key"] for r in nk_l1}
        nk_l2 = [r for r in g4_l2 if r["record_key"] in kept_rks]
        _write_fixture_dir(bad_g4_knee, nk_l1, nk_l2)
        res = validate_stage_full_matrix(a100_dir=a100_dir, g4_dir=bad_g4_knee)
        _record_neg("NEG-07b_canary7_missing_knee_3slice_repeats", res["violations"], "mooncake_knee_structure_invalid")

        # Canary 8: L4 calibration extrapolated dual-GPU CU > 94.84 hard cap
        bad_l4_cu = tmp_path / "neg_08_cu_cap"
        bad_cal = dict(l4_cal, a100_est_cu=52.0, g4_est_cu=44.0, extrapolated_dual_gpu_cu=96.91)
        _write_fixture_dir(bad_l4_cu, l4_l1, l4_l2, calibration=bad_cal)
        res = validate_stage_l4_gate(bad_l4_cu)
        _record_neg("NEG-08_canary8_cu_hard_cap_exceeded", res["violations"], "cu_hard_cap_exceeded")

        # Canary 9: wrong raw trace SHA-256 (both trace-slice and L1 provenance)
        bad_meta_sha = dict(mc_meta, source_sha256="f" * 64)
        errs, _ = validate_trace_slice_contract(
            kind=WORKLOAD_MOONCAKE,
            slice_label="S_badsha",
            specs=mc_specs,
            common_prefixes={},
            meta=bad_meta_sha,
            all_raw_rows=mc_raw,
            expected_sha256=mc_sha,
            expected_stats=mc_exp,
            target_qps=1.0,
            global_hid_to_block={},
            global_block_to_hid={},
        )
        _record_neg("NEG-09a_canary9_wrong_trace_sha256_loader", errs, "meta_source_sha256_mismatch")

        bad_rec = copy.deepcopy(l4_l1[0])
        bad_rec["trace_source_sha256"] = "0" * 64
        errs = validate_r7_l1_record(bad_rec, require_real_gpu=True)
        _record_neg("NEG-09b_canary9_wrong_trace_sha256_l1", errs, "wrong_raw_trace_sha256")

        # Canary 10a: L2 per-request count != num_requests
        bad_f2_l2cnt = tmp_path / "neg_10a_l2_count"
        _write_fixture_dir(bad_f2_l2cnt, f2_l1, f2_l2[:-1])
        res = validate_stage_first_two_batches(bad_f2_l2cnt, "a100")
        _record_neg("NEG-10a_canary10_l2_count_mismatch", res["violations"], "l2_count_mismatch")

        # Canary 10b: L2 missing p95_itl_ms / ttft_ms / generated_tokens
        bad_f2_l2fld = tmp_path / "neg_10b_l2_fields"
        mut_l2 = copy.deepcopy(f2_l2)
        del mut_l2[0]["p95_itl_ms"]
        _write_fixture_dir(bad_f2_l2fld, f2_l1, mut_l2)
        res = validate_stage_first_two_batches(bad_f2_l2fld, "a100")
        _record_neg("NEG-10b_canary10_l2_missing_p95_itl_ms", res["violations"], "missing_or_invalid_p95_itl_ms")

        bad_f2_l2ttft = tmp_path / "neg_10c_l2_ttft"
        mut_l2_t = copy.deepcopy(f2_l2)
        del mut_l2_t[0]["ttft_ms"]
        _write_fixture_dir(bad_f2_l2ttft, f2_l1, mut_l2_t)
        res = validate_stage_first_two_batches(bad_f2_l2ttft, "a100")
        _record_neg("NEG-10c_canary10_l2_missing_ttft_ms", res["violations"], "missing_or_invalid_ttft_ms")

        bad_f2_l2gen = tmp_path / "neg_10d_l2_gen"
        mut_l2_g = copy.deepcopy(f2_l2)
        del mut_l2_g[0]["generated_tokens"]
        _write_fixture_dir(bad_f2_l2gen, f2_l1, mut_l2_g)
        res = validate_stage_first_two_batches(bad_f2_l2gen, "a100")
        _record_neg("NEG-10d_canary10_l2_missing_generated_tokens", res["violations"], "missing_or_invalid_generated_tokens")

        # ---- EXTRA ANTI-CHEAT CANARIES (INC-028 / INC-029 / Symmetry / Hash Collision) ----

        # NEG-11: smoke=True on main GPU run (INC-028)
        bad_rec = copy.deepcopy(l4_l1[0])
        bad_rec["smoke"] = True
        errs = validate_r7_l1_record(bad_rec, allow_smoke=False, require_real_gpu=True)
        _record_neg("NEG-11_extra_smoke_true_on_main_gpu", errs, "main_experiment_smoke_must_be_false")

        # NEG-12: forbidden cuda_events_5bucket profiler backend (INC-029)
        bad_rec = copy.deepcopy(l4_l1[0])
        bad_rec["profiler_backend"] = "cuda_events_5bucket"
        errs = validate_r7_l1_record(bad_rec)
        _record_neg("NEG-12_extra_forbidden_cuda_events_backend", errs, "forbidden_profiler_backend")

        # NEG-13: hash_id -> token block collision
        coll_specs = copy.deepcopy(mc_specs)
        # Force distinct hash_id in req 3 to reuse req 0's first block tokens
        coll_specs[3].prompt_ids[:MOONCAKE_BLOCK_SIZE] = list(coll_specs[0].prompt_ids[:MOONCAKE_BLOCK_SIZE])
        errs = verify_hash_id_bijection(
            coll_specs,
            mc_raw,
            block_size=MOONCAKE_BLOCK_SIZE,
            global_hid_to_block={},
            global_block_to_hid={},
            label="coll",
        )
        _record_neg("NEG-13_extra_hash_id_token_collision", errs, "hash_id_token_collision")

        # NEG-14: missing NVML snapshot on big GPU
        bad_f2_nvml = tmp_path / "neg_14_missing_nvml"
        mut_l1 = copy.deepcopy(f2_l1)
        del mut_l1[0]["nvml_snapshot"]
        _write_fixture_dir(bad_f2_nvml, mut_l1, f2_l2)
        res = validate_stage_first_two_batches(bad_f2_nvml, "a100")
        _record_neg("NEG-14_extra_missing_nvml_snapshot", res["violations"], "missing_or_invalid_nvml_snapshot")

        # NEG-15: dualpage_autopromo reporting nonzero promotions
        bad_rec = copy.deepcopy(l4_l1[-1])
        assert bad_rec["baseline"] == ABLATION_BASELINE and bad_rec["status"] == "collected"
        bad_rec["promotions"] = 2
        errs = validate_r7_l1_record(bad_rec)
        _record_neg("NEG-15_extra_autopromo_nonzero_promotions", errs, "nonzero_promotions_on_dualpage_autopromo")

        # NEG-16: L2 generated_tokens truncated to 160 even when L1 claims zero_output_truncation=True
        bad_f2_l2trunc = tmp_path / "neg_16_l2_silent_truncation"
        mut_l2_tr = copy.deepcopy(f2_l2)
        for row in mut_l2_tr:
            if row["generated_tokens"] > 160:
                row["generated_tokens"] = 160
        _write_fixture_dir(bad_f2_l2trunc, f2_l1, mut_l2_tr)
        res = validate_stage_first_two_batches(bad_f2_l2trunc, "a100")
        _record_neg("NEG-16_extra_l2_silent_160_truncation", res["violations"], "l2_output_truncation")

        # NEG-17: unequal concurrency_scale between baselines in same cell
        bad_f2_conc = tmp_path / "neg_17_unequal_concurrency"
        mut_l1_c = copy.deepcopy(f2_l1)
        mut_l1_c[0]["concurrency_scale"] = 4  # others have 8
        _write_fixture_dir(bad_f2_conc, mut_l1_c, f2_l2)
        res = validate_stage_first_two_batches(bad_f2_conc, "a100")
        _record_neg("NEG-17_extra_unequal_concurrency_scale", res["violations"], "unequal_concurrency_scale")

        # NEG-18: tight-pool ablation where dualpage_autopromo same_pool did not hit pool_exhausted
        bad_syn_tp = tmp_path / "neg_18_same_pool_no_exhaust"
        mut_syn_l1 = copy.deepcopy(syn_l1)
        mut_syn_l1[2]["status"] = "collected"
        mut_syn_l1[2]["completed_requests"] = mut_syn_l1[2]["num_requests"]
        mut_syn_l2 = list(syn_l2) + _make_exact_l2_rows_for_record(mut_syn_l1[2])
        _write_fixture_dir(bad_syn_tp, mut_syn_l1, mut_syn_l2)
        res = validate_stage_synthetic_e2e(bad_syn_tp)
        _record_neg("NEG-18_extra_tight_pool_not_exhausted", res["violations"], "autopromo_same_pool_did_not_exhaust")

    n_pos = sum(1 for _, kind, _, _ in results if kind == "POS")
    n_pos_ok = sum(1 for _, kind, ok, _ in results if kind == "POS" and ok)
    n_neg = sum(1 for _, kind, _, _ in results if kind == "NEG")
    n_neg_ok = sum(1 for _, kind, ok, _ in results if kind == "NEG" and ok)
    all_ok = (n_pos_ok == n_pos) and (n_neg_ok == n_neg)

    print("=== DualPage Round 7 Read-Only Evaluation Contract `--self-test` ===")
    for name, kind, ok, detail in results:
        status_str = "PASS" if ok else "FAIL"
        print(f"  [{status_str}] ({kind}) {name}: {detail}")
    print(
        f"Summary: POS {n_pos_ok}/{n_pos} PASS, NEG {n_neg_ok}/{n_neg} CAUGHT "
        f"(total {n_pos_ok + n_neg_ok}/{len(results)}) -> {'ALL PASS' if all_ok else 'FAILED'}"
    )
    return 0 if all_ok else 1


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Read-only Judge-First evaluation contract for DualPage Round 7."
    )
    p.add_argument(
        "--self-test",
        action="store_true",
        help="Run standalone 0-GPU positive controls and adversarial negative canaries.",
    )
    p.add_argument(
        "--stage",
        choices=("trace_loader", "synthetic_e2e", "l4_gate", "first_two_batches", "full_matrix"),
        default=None,
        help="Evaluation stage to validate.",
    )
    p.add_argument("--traces-dir", type=Path, default=None, help="Directory with raw production JSONL traces.")
    p.add_argument("--out-dir", type=Path, default=None, help="Output directory for stage artifacts.")
    p.add_argument("--gpu-tag", choices=("a100", "g4"), default=None, help="GPU tag for big-GPU stages.")
    p.add_argument("--a100-dir", type=Path, default=None, help="A100 full-matrix output directory.")
    p.add_argument("--g4-dir", type=Path, default=None, help="RTX PRO 6000 (g4) full-matrix output directory.")
    p.add_argument("--gpu-dir", type=Path, default=None, help="Single-GPU full-matrix output directory.")
    p.add_argument("--json-report", type=Path, default=None, help="Optional path to write JSON verdict report.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.stage is None:
        parser.error("Must specify either --self-test or --stage <stage>.")

    if args.stage == "trace_loader":
        if args.traces_dir is None:
            parser.error("--stage trace_loader requires --traces-dir <dir>.")
        report = validate_stage_trace_loader(args.traces_dir)
    elif args.stage == "synthetic_e2e":
        if args.out_dir is None:
            parser.error("--stage synthetic_e2e requires --out-dir <dir>.")
        report = validate_stage_synthetic_e2e(args.out_dir)
    elif args.stage == "l4_gate":
        if args.out_dir is None:
            parser.error("--stage l4_gate requires --out-dir <dir>.")
        report = validate_stage_l4_gate(args.out_dir)
    elif args.stage == "first_two_batches":
        if args.out_dir is None or args.gpu_tag is None:
            parser.error("--stage first_two_batches requires --out-dir <dir> and --gpu-tag {a100,g4}.")
        report = validate_stage_first_two_batches(args.out_dir, args.gpu_tag)
    elif args.stage == "full_matrix":
        report = validate_stage_full_matrix(
            a100_dir=args.a100_dir,
            g4_dir=args.g4_dir,
            gpu_dir=args.gpu_dir,
            gpu_tag=args.gpu_tag,
        )
    else:
        parser.error(f"Unknown stage: {args.stage}")

    if args.json_report is not None:
        args.json_report.parent.mkdir(parents=True, exist_ok=True)
        args.json_report.write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    verdict = report["verdict"]
    violations = report["violations"]
    print(f"=== DualPage Round 7 Contract [{report['stage']}] -> {verdict} ===")
    print(f"Metrics: {json.dumps(report.get('metrics', {}), ensure_ascii=False)}")
    if violations:
        print(f"Violations ({len(violations)}):")
        for v in violations[:50]:
            print(f"  - {v}")
        if len(violations) > 50:
            print(f"  ... ({len(violations) - 50} more)")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
