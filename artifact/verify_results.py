#!/usr/bin/env python3
"""DualPage Artifact Evaluation — Standalone Result Verification & Audit Script.

Validates:
  1. Schema integrity & non-empty hardware-measured fields across Round 1–4
     archived JSON/JSONL artifacts (or a newly reproduced `--results-dir`).
  2. Strict Hardware-Measured-Only QC compliance (`qc_compliance.passed`,
     zero Triton register spills `n_spills == 0`, fail-closed `not_collected`
     honesty on unsupported upstream engines, non-empty NVML/ncu/Proton counters).
  3. Key paper claims and quantitative invariants against explicit tolerances.
  4. Optional SHA-256 verification of the two >= 1 MB Round 3 A100 files archived
     separately.

Zero third-party dependencies (Python 3.10+ standard library only).

Usage:
    # Audit archived Round 1–4 artifacts in the repository:
    python3 artifact/verify_results.py

    # Write structured Markdown + JSON reports:
    python3 artifact/verify_results.py \
        --out-json /tmp/dualpage_verify.json \
        --out-md /tmp/dualpage_verify.md

    # Audit a newly reproduced Tier 1 or Tier 2 output directory:
    python3 artifact/verify_results.py --mode reproduced --results-dir /outputs/tier1_l4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


DUALPAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = DUALPAGE_ROOT / "results"
sys.path.insert(0, str(DUALPAGE_ROOT / "artifact"))
import judge_b1  # noqa: E402
from b1_comparison import load_b1  # noqa: E402

# Optional >= 1 MB Round 3 A100 files omitted here
DRIVE_LARGE_FILES: Tuple[Dict[str, Any], ...] = (
    {
        "rel_path": "round3/a100/w3/m1_select/m1_ruler13_records.jsonl",
        "size_bytes": 1210049,
        "sha256": "1dba096e0a5f4da9a288d44a2ac850f6c1d9c7320566e52eff2e7258631525b3",
    },
    {
        "rel_path": "round3/a100/w4/llama_ridge/m1_ruler13_records.jsonl",
        "size_bytes": 1006666,
        "sha256": "368ec6aaf9539cd3342e6faee8297e459fb5993a4968660776178ff5efe58ec9",
    },
)


@dataclass
class CheckResult:
    check_id: str
    category: str
    status: str  # "PASS", "WARN", "FAIL"
    expected: str
    observed: str
    source: str
    detail: str = ""


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for idx, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{idx}: invalid JSONL ({exc})") from exc
    return rows


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_finite_pos(val: Any) -> bool:
    return isinstance(val, (int, float)) and math.isfinite(float(val)) and float(val) > 0.0


def _rel(path: Path, base: Path) -> str:
    try:
        return str(path.relative_to(base))
    except ValueError:
        return str(path)


class Auditor:
    def __init__(self, results_dir: Path, strict_drive: bool = False) -> None:
        self.results_dir = results_dir
        self.strict_drive = strict_drive
        self.checks: List[CheckResult] = []

    def add(
        self,
        check_id: str,
        category: str,
        passed: bool,
        expected: str,
        observed: str,
        source: str,
        detail: str = "",
        warn_only: bool = False,
    ) -> None:
        status = "PASS" if passed else ("WARN" if warn_only else "FAIL")
        self.checks.append(
            CheckResult(
                check_id=check_id,
                category=category,
                status=status,
                expected=expected,
                observed=observed,
                source=source,
                detail=detail,
            )
        )

    # ------------------------------------------------------------------
    # Mode 1: Archived Round 1–6 full audit + paper claim checks
    # ------------------------------------------------------------------
    def run_archived_audit(self) -> None:
        self._check_schema_and_inventory()
        self._check_drive_large_files()
        self._check_claim_c1_exactness_and_multifamily()
        self._check_claim_c2_upstream_pllm_head2head()
        self._check_claim_c3_m3_continuous_serving()
        self._check_claim_c4_r4_hw_counters_and_ladder()
        self._check_claim_c5_vllm_static_calibration()
        self._check_claim_c6_slo_goodput_and_nvml()
        self._check_claim_c7_qwen14b_scaling()
        self._check_round6_remediation()

    def _check_schema_and_inventory(self) -> None:
        r = self.results_dir
        required_files = [
            "l4_gate/env_info.json",
            "l4_gate/e1/e1_records.jsonl",
            "l4_gate/e4/e4_records_l4_gate.jsonl",
            "a100_round1/env_info.json",
            "a100_round1/e1/e1_records.jsonl",
            "round2/a100_control/env_info.json",
            "round2/g4_marathon/env_info.json",
            "round2/g4_marathon/m3/m3_serving_records.jsonl",
            "round3/t4_gate/env_info.json",
            "round3/a100/w1/r3_pllm/r3_pllm_head2head_records.jsonl",
            "round3/a100/w1/r3_pllm_b32/r3_pllm_head2head_records.jsonl",
            "round3/g4/w1/r3_pllm_16k/r3_pllm_head2head_records.jsonl",
            "round3/a100/w2/m3/m3_serving_records.jsonl",
            "round3/a100/w2/r3_traces/r3_online_trace_records.jsonl",
            "round3/a100/w4/llama_ridge/m1_ppl_records.jsonl",
            "round3/a100/w4/m5_decay_lact/m5_decay_ttt_lact_records.jsonl",
            "round3/g4/w5/m1_tails/m1_t2_antiswamp_records.jsonl",
            "round3/g4/w5/m4_qwen14b/m4_qwen14b_records.jsonl",
            "round3/a100/w1/m5/m5_roofline_records.jsonl",
            "round3/g4/w0/kernel_smoke/m5_roofline_records.jsonl",
            "round4/l4_probe/probe_summary.json",
            "round4/l4_gate/hw_model/r4_hw_summary.json",
            "round4/a100/hw_model/r4_hw_summary.json",
            "round4/g4/hw_model/r4_hw_summary.json",
            "round4/a100/vllm_cal/smoke_qwen3_4b/r4_vllm_calibration_summary.json",
            "round4/g4/vllm_cal/r4_vllm_calibration_summary.json",
            "round4/a100/slo_nvml/sharegpt/r4_slo_summary.json",
            "round4/a100/slo_nvml/azure_conv/r4_slo_summary.json",
            "round4/a100/slo_nvml/azure_code/r4_slo_summary.json",
            "round4/a100/slo_nvml/code_agent/r4_slo_summary.json",
            "round4/g4/slo_nvml/sharegpt/r4_slo_summary.json",
            "round4/g4/slo_nvml/code_agent/r4_slo_summary.json",
            "round4/g4/quality_scout/mistral7b_nhs/r4_quality_summary.json",
            "round4/g4/quality_scout/llama8b_nhs/r4_quality_summary.json",
            "round4/g4/quality_scout/qwen3_4b_ttt/r4_quality_summary.json",
        ]
        missing: List[str] = []
        corrupt: List[str] = []
        non_empty_ok = 0
        for rel in required_files:
            fp = r / rel
            if not fp.exists():
                missing.append(rel)
                continue
            try:
                if fp.suffix == ".json":
                    obj = _load_json(fp)
                    if not obj:
                        corrupt.append(f"{rel} (empty JSON)")
                    else:
                        non_empty_ok += 1
                else:
                    rows = _load_jsonl(fp)
                    if not rows:
                        corrupt.append(f"{rel} (0 JSONL rows)")
                    else:
                        non_empty_ok += 1
            except Exception as exc:
                corrupt.append(f"{rel} ({exc})")

        self.add(
            "INV-01",
            "Schema & Inventory",
            passed=(len(missing) == 0 and len(corrupt) == 0),
            expected=f"{len(required_files)}/{len(required_files)} core Round 1–4 JSON/JSONL files valid & non-empty",
            observed=f"{non_empty_ok}/{len(required_files)} valid, {len(missing)} missing, {len(corrupt)} corrupt",
            source="results/{l4_gate,a100_round1,round2,round3,round4}",
            detail="; ".join(missing + corrupt),
        )

        # Verify all env_info.json report real NVIDIA GPUs and matching CUDA 13.0 stack
        env_files = sorted(r.glob("**/env_info.json"))
        gpu_names = []
        bad_envs = []
        for ef in env_files:
            try:
                d = _load_json(ef)
                gname = d.get("gpu_name")
                if not gname:
                    bad_envs.append(_rel(ef, r))
                else:
                    gpu_names.append(str(gname))
            except Exception as exc:
                bad_envs.append(f"{_rel(ef, r)}:{exc}")
        unique_gpus = sorted(set(gpu_names))
        self.add(
            "INV-02",
            "Schema & Inventory",
            passed=(len(env_files) >= 5 and len(bad_envs) == 0 and len(unique_gpus) >= 4),
            expected=">=5 env_info.json spanning 4 GPU generations (T4/L4/A100/G4)",
            observed=f"{len(env_files)} files covering {unique_gpus}",
            source="results/**/env_info.json",
            detail="; ".join(bad_envs),
        )

        # Round 4 QC compliance gate across all hw_model & vllm_cal summaries
        qc_paths = [
            "round4/l4_gate/hw_model/r4_hw_summary.json",
            "round4/a100/hw_model/r4_hw_summary.json",
            "round4/g4/hw_model/r4_hw_summary.json",
            "round4/a100/vllm_cal/smoke_qwen3_4b/r4_vllm_calibration_summary.json",
            "round4/g4/vllm_cal/r4_vllm_calibration_summary.json",
        ]
        qc_failures = []
        for rel in qc_paths:
            fp = r / rel
            if not fp.exists():
                qc_failures.append(f"{rel}:missing")
                continue
            qc = _load_json(fp).get("qc_compliance", {})
            if not qc.get("passed"):
                qc_failures.append(f"{rel}:violations={qc.get('violations')}")
        self.add(
            "QC-01",
            "Hardware-Measured QC",
            passed=(len(qc_failures) == 0),
            expected=f"{len(qc_paths)}/{len(qc_paths)} Round 4 summaries pass qc_compliance",
            observed=f"{len(qc_paths) - len(qc_failures)}/{len(qc_paths)} passed",
            source="results/round4/{l4_gate,a100,g4}/{hw_model,vllm_cal}",
            detail="; ".join(qc_failures),
        )

        # Round 4 L4 permission probe verification
        probe_fp = r / "round4/l4_probe/probe_summary.json"
        if probe_fp.exists():
            probe = _load_json(probe_fp)
            has_cap = bool(probe.get("run_metadata", {}).get("container_capabilities", {}).get("has_cap_sys_admin"))
            self.add(
                "QC-02",
                "Hardware-Measured QC",
                passed=has_cap,
                expected="has_cap_sys_admin == True (enables real ncu & -lgc)",
                observed=f"has_cap_sys_admin={has_cap}",
                source="round4/l4_probe/probe_summary.json",
            )

    def _check_drive_large_files(self) -> None:
        r = self.results_dir
        for entry in DRIVE_LARGE_FILES:
            fp = r / entry["rel_path"]
            if not fp.exists():
                self.add(
                    f"DRV-{entry['rel_path'].split('/')[2]}",
                    "Optional large records",
                    passed=False,
                    warn_only=(not self.strict_drive),
                    expected=f"Optional >=1 MB file present (SHA-256 {entry['sha256'][:12]}...)",
                    observed="Optional record omitted from this snapshot",
                    source=entry["rel_path"],
                    detail=(
                        f"Optional input: results/{entry['rel_path']}"
                    ),
                )
            else:
                digest = _sha256_file(fp)
                size_ok = fp.stat().st_size == entry["size_bytes"]
                hash_ok = digest == entry["sha256"]
                self.add(
                    f"DRV-{entry['rel_path'].split('/')[2]}",
                    "Optional large records",
                    passed=(size_ok and hash_ok),
                    expected=f"size={entry['size_bytes']} sha256={entry['sha256'][:16]}...",
                    observed=f"size={fp.stat().st_size} sha256={digest[:16]}...",
                    source=entry["rel_path"],
                )

    def _check_claim_c1_exactness_and_multifamily(self) -> None:
        r = self.results_dir

        # C1.1 Round 1 A100 E1 exactness
        e1_rows = _load_jsonl(r / "a100_round1/e1/e1_records.jsonl")
        all_passed = all(bool(x.get("passed")) for x in e1_rows)
        total_zfc = sum(int(x.get("zero_flop_commits", 0)) for x in e1_rows)
        self.add(
            "C1-01",
            "Claim C1: Exactness & Multi-Family",
            passed=(len(e1_rows) >= 8 and all_passed and total_zfc > 0),
            expected="All E1 records passed==True with zero_flop_commits > 0",
            observed=f"{sum(1 for x in e1_rows if x.get('passed'))}/{len(e1_rows)} passed, zero_flop_commits={total_zfc}",
            source="a100_round1/e1/e1_records.jsonl",
        )

        # C1.2 Round 3 36L Track T2 64K anti-swamping exactness
        t2_rows = _load_jsonl(r / "round3/g4/w5/m1_tails/m1_t2_antiswamp_records.jsonl")
        t2_err = float(t2_rows[0]["dp_vs_pllm_logit"]["max_abs_err"])
        self.add(
            "C1-02",
            "Claim C1: Exactness & Multi-Family",
            passed=(t2_err == 0.0 and int(t2_rows[0].get("prompt_len", 0)) == 65536),
            expected="64K Track T2 dp_vs_pllm_logit.max_abs_err == 0.0",
            observed=f"prompt_len={t2_rows[0].get('prompt_len')}, max_abs_err={t2_err}",
            source="round3/g4/w5/m1_tails/m1_t2_antiswamp_records.jsonl",
        )

        # C1.3 Round 3 32L Llama-3.1-8B-NHS closed-form ridge PPL parity & 0 delta alloc
        ppl_rows = _load_jsonl(r / "round3/a100/w4/llama_ridge/m1_ppl_records.jsonl")
        by_key: Dict[Tuple[Any, Any], Dict[str, Dict[str, Any]]] = {}
        zero_alloc_ok = True
        dp_count = 0
        for row in ppl_rows:
            if row.get("status") != "ok":
                continue
            by_key.setdefault((row.get("doc_id"), row.get("doc_len")), {})[str(row.get("variant"))] = row
            if row.get("variant") == "dualpage_ridge":
                dp_count += 1
                alloc = row.get("ridge_telemetry", {}).get("ridge_last_delta_alloc_bytes")
                if alloc != 0:
                    zero_alloc_ok = False
        diffs = []
        for pair in by_key.values():
            if "dualpage_ridge" in pair and "official_ridge_ref" in pair:
                diffs.append(abs(float(pair["dualpage_ridge"]["mean_nll"]) - float(pair["official_ridge_ref"]["mean_nll"])))
        max_dnll = max(diffs) if diffs else float("inf")
        self.add(
            "C1-03",
            "Claim C1: Exactness & Multi-Family",
            passed=(dp_count >= 12 and zero_alloc_ok and max_dnll <= 0.001),
            expected="Llama-8B ridge max|ΔNLL| <= 0.001 and ridge_last_delta_alloc_bytes == 0",
            observed=f"pairs={len(diffs)}, max|ΔNLL|={max_dnll:.6f}, zero_delta_alloc={zero_alloc_ok}",
            source="round3/a100/w4/llama_ridge/m1_ppl_records.jsonl",
        )

        # C1.4 Round 3 Decay-TTT / LaCT generalization & 0 spills
        dec_rows = _load_jsonl(r / "round3/a100/w4/m5_decay_lact/m5_decay_ttt_lact_records.jsonl")
        max_w_l2 = max(float(x["weight_rel_l2_err"]) for x in dec_rows if x.get("status") == "ok")
        max_spills = max(int(x.get("n_spills", 0)) for x in dec_rows if x.get("status") == "ok")
        self.add(
            "C1-04",
            "Claim C1: Exactness & Multi-Family",
            passed=(len(dec_rows) == 12 and max_w_l2 <= 1e-5 and max_spills == 0),
            expected="12/12 Decay-TTT records ok, weight_rel_l2_err <= 1e-5, n_spills == 0",
            observed=f"n={len(dec_rows)}, max_w_l2={max_w_l2:.3e}, max_spills={max_spills}",
            source="round3/a100/w4/m5_decay_lact/m5_decay_ttt_lact_records.jsonl",
        )

        # C1.5 Round 4 G4 3-family real pretrained weight parity & 0.0% fork crosstalk
        fam_specs = [
            ("mistral7b_nhs", 0.005, 0.999, 1.0),
            ("llama8b_nhs", 0.005, 0.990, 1.0),
            ("qwen3_4b_ttt", 0.005, 0.900, 0.0),  # honest BF16 boundary flips documented in R4 report
        ]
        crosstalk_all_zero = True
        for fam, max_nll_tol, min_dcos, min_tok_match in fam_specs:
            d = _load_json(r / f"round4/g4/quality_scout/{fam}/r4_quality_summary.json")
            ps = d["parity_summary"]
            sg = d["scout_gate"]
            dnll = float(ps["max_abs_delta_nll"])
            dcos = float(ps["delta_cosine"])
            tm = float(ps["token_match_rate"])
            xtalk = float(sg["metrics"]["dualpage_crosstalk_rate"])
            if xtalk != 0.0:
                crosstalk_all_zero = False
            ok = (dnll <= max_nll_tol) and (dcos >= min_dcos) and (tm >= min_tok_match) and (xtalk == 0.0)
            self.add(
                f"C1-05-{fam}",
                "Claim C1: Exactness & Multi-Family",
                passed=ok,
                expected=f"max|ΔNLL|<={max_nll_tol}, delta_cos>={min_dcos}, tok_match>={min_tok_match}, xtalk==0.0",
                observed=f"max|ΔNLL|={dnll:.6f}, delta_cos={dcos:.6f}, tok_match={tm:.4f}, xtalk={xtalk:.4f}, gate={sg['decision']}",
                source=f"round4/g4/quality_scout/{fam}/r4_quality_summary.json",
            )
        self.add(
            "C1-06",
            "Claim C1: Exactness & Multi-Family",
            passed=crosstalk_all_zero,
            expected="0.0% cross-branch hard_fork_qa crosstalk across all 3 families",
            observed=f"all_zero={crosstalk_all_zero}",
            source="round4/g4/quality_scout/*/r4_quality_summary.json",
        )

    def _check_claim_c2_upstream_pllm_head2head(self) -> None:
        r = self.results_dir
        a100_rows = _load_jsonl(r / "round3/a100/w1/r3_pllm/r3_pllm_head2head_records.jsonl") + _load_jsonl(
            r / "round3/a100/w1/r3_pllm_b32/r3_pllm_head2head_records.jsonl"
        )
        g4_rows = _load_jsonl(r / "round3/g4/w1/r3_pllm_16k/r3_pllm_head2head_records.jsonl")

        def find_row(rows: List[Dict[str, Any]], backend: str, L: int, B: int) -> Dict[str, Any]:
            for x in rows:
                if x.get("backend") == backend and int(x.get("prompt_len", 0)) == L and int(x.get("batch_size", 0)) == B:
                    return x
            raise KeyError(f"Missing row backend={backend} L={L} B={B}")

        # A100 L=8192 B=16
        dp_a16 = find_row(a100_rows, "dualpage", 8192, 16)
        up_a16 = find_row(a100_rows, "upstream_pllm_fp32", 8192, 16)
        ttft_ratio_a = float(up_a16["ttft_ms"]) / float(dp_a16["ttft_ms"])
        e2e_ratio_a = float(dp_a16["e2e_tok_s"]) / float(up_a16["e2e_tok_s"])
        vram_saved_a_gib = (float(up_a16["peak_vram_mb"]) - float(dp_a16["peak_vram_mb"])) / 1024.0
        self.add(
            "C2-01",
            "Claim C2: Upstream pLLM Head-to-Head",
            passed=(ttft_ratio_a >= 14.0 and e2e_ratio_a >= 3.4 and vram_saved_a_gib >= 20.0),
            expected="A100 L=8K B=16: TTFT >=14.0x, E2E >=3.4x, VRAM saved >=20 GiB",
            observed=f"TTFT={ttft_ratio_a:.2f}x, E2E={e2e_ratio_a:.2f}x, VRAM_saved={vram_saved_a_gib:.2f} GiB",
            source="round3/a100/w1/r3_pllm/r3_pllm_head2head_records.jsonl",
        )

        # A100 L=8192 B=32 memory wall
        dp_a32 = find_row(a100_rows, "dualpage", 8192, 32)
        up_a32 = find_row(a100_rows, "upstream_pllm_fp32", 8192, 32)
        self.add(
            "C2-02",
            "Claim C2: Upstream pLLM Head-to-Head",
            passed=(dp_a32.get("status") == "ok" and up_a32.get("status") == "oom" and float(dp_a32["e2e_tok_s"]) >= 350.0),
            expected="A100 L=8K B=32: DualPage ok (>=350 tok/s) vs Upstream pLLM FP32 OOM",
            observed=f"DualPage={dp_a32.get('status')} ({dp_a32.get('e2e_tok_s')} tok/s, {float(dp_a32['peak_vram_mb'])/1024:.2f} GiB), Upstream={up_a32.get('status')}",
            source="round3/a100/w1/r3_pllm_b32/r3_pllm_head2head_records.jsonl",
        )

        # G4 L=16384 B=32
        dp_g32 = find_row(g4_rows, "dualpage", 16384, 32)
        up_g32 = find_row(g4_rows, "upstream_pllm_fp32", 16384, 32)
        ttft_ratio_g = float(up_g32["ttft_ms"]) / float(dp_g32["ttft_ms"])
        e2e_ratio_g = float(dp_g32["e2e_tok_s"]) / float(up_g32["e2e_tok_s"])
        vram_saved_g_gib = (float(up_g32["peak_vram_mb"]) - float(dp_g32["peak_vram_mb"])) / 1024.0
        self.add(
            "C2-03",
            "Claim C2: Upstream pLLM Head-to-Head",
            passed=(ttft_ratio_g >= 33.0 and e2e_ratio_g >= 9.0 and vram_saved_g_gib >= 55.0),
            expected="G4 L=16K B=32: TTFT >=33.0x, E2E >=9.0x, VRAM saved >=55 GiB",
            observed=f"TTFT={ttft_ratio_g:.2f}x, E2E={e2e_ratio_g:.2f}x, VRAM_saved={vram_saved_g_gib:.2f} GiB",
            source="round3/g4/w1/r3_pllm_16k/r3_pllm_head2head_records.jsonl",
        )

        # G4 L=16384 B=64 memory wall
        dp_g64 = find_row(g4_rows, "dualpage", 16384, 64)
        up_g64 = find_row(g4_rows, "upstream_pllm_fp32", 16384, 64)
        self.add(
            "C2-04",
            "Claim C2: Upstream pLLM Head-to-Head",
            passed=(dp_g64.get("status") == "ok" and up_g64.get("status") == "oom" and float(dp_g64["e2e_tok_s"]) >= 450.0),
            expected="G4 L=16K B=64: DualPage ok (>=450 tok/s) vs Upstream pLLM FP32 OOM",
            observed=f"DualPage={dp_g64.get('status')} ({dp_g64.get('e2e_tok_s')} tok/s, {float(dp_g64['peak_vram_mb'])/1024:.2f} GiB), Upstream={up_g64.get('status')}",
            source="round3/g4/w1/r3_pllm_16k/r3_pllm_head2head_records.jsonl",
        )

    def _check_claim_c3_m3_continuous_serving(self) -> None:
        r = self.results_dir
        m3 = _load_jsonl(r / "round3/a100/w2/m3/m3_serving_records.jsonl")

        # Graph audit
        ga = [x for x in m3 if x.get("workload") == "graph_audit"]
        ga_ok = bool(ga) and all(
            bool(x.get("passed")) and float(x.get("same_kernel_max_abs_diff", 1.0)) == 0.0 and int(x.get("steps_replayed", 0)) >= 250
            for x in ga
        )
        self.add(
            "C3-01",
            "Claim C3: Continuous Serving & CUDA Graphs",
            passed=ga_ok,
            expected="A100 graph_audit passed==True, steps_replayed>=250, same_kernel_max_abs_diff==0.0",
            observed=f"rows={len(ga)}, steps={ga[0].get('steps_replayed') if ga else None}, diff={ga[0].get('same_kernel_max_abs_diff') if ga else None}",
            source="round3/a100/w2/m3/m3_serving_records.jsonl",
        )

        # W3 Tree Bo16 & W5 Hetero Mixed
        def get_m3(wl: str, bl: str) -> Optional[Dict[str, Any]]:
            for x in m3:
                if x.get("workload") == wl and x.get("baseline") == bl and x.get("param_tag") == "default":
                    return x
            return None

        w3_dp = get_m3("w3_tree_bo16", "dualpage_cost_aware")
        w3_cow = get_m3("w3_tree_bo16", "cow_pllm_fp32")
        w3_pllm = get_m3("w3_tree_bo16", "pllm_fp32")
        w3_ok = (
            w3_dp is not None and w3_cow is not None and w3_pllm is not None
            and float(w3_dp["goodput_frac"]) >= 0.90
            and float(w3_cow["goodput_frac"]) <= 0.55
            and w3_pllm.get("status") == "oom"
        )
        self.add(
            "C3-02",
            "Claim C3: Continuous Serving & CUDA Graphs",
            passed=w3_ok,
            expected="A100 w3_tree_bo16: DualPage goodput >=90% vs CoW-pLLM <=55% and pLLM OOM",
            observed=(
                f"DP={w3_dp.get('goodput_frac') if w3_dp else None}, "
                f"CoW={w3_cow.get('goodput_frac') if w3_cow else None}, "
                f"pLLM={w3_pllm.get('status') if w3_pllm else None}"
            ),
            source="round3/a100/w2/m3/m3_serving_records.jsonl",
        )

        w5_dp = get_m3("w5_hetero_mixed", "dualpage_always_dual")
        w5_cow = get_m3("w5_hetero_mixed", "cow_pllm_fp32")
        w5_pllm = get_m3("w5_hetero_mixed", "pllm_fp32")
        w5_ok = (
            w5_dp is not None and w5_cow is not None and w5_pllm is not None
            and w5_dp.get("status") == "ok" and float(w5_dp["goodput_frac"]) >= 0.65
            and w5_cow.get("status") == "oom" and w5_pllm.get("status") == "oom"
        )
        self.add(
            "C3-03",
            "Claim C3: Continuous Serving & CUDA Graphs",
            passed=w5_ok,
            expected="A100 w5_hetero_mixed: DualPage ok (>=65% goodput) while CoW-pLLM & pLLM OOM",
            observed=(
                f"DP={w5_dp.get('status') if w5_dp else None} ({w5_dp.get('goodput_frac') if w5_dp else None}), "
                f"CoW={w5_cow.get('status') if w5_cow else None}, "
                f"pLLM={w5_pllm.get('status') if w5_pllm else None}"
            ),
            source="round3/a100/w2/m3/m3_serving_records.jsonl",
        )

    def _check_claim_c4_r4_hw_counters_and_ladder(self) -> None:
        r = self.results_dir

        # C4.1 Optimization ladder speedups + heldout R^2 + Proton overhead across L4, A100, G4
        gpu_specs = [
            ("l4_gate", "L4", 30.0, 0.90, 1.06, 0.35),
            ("a100", "A100", 20.0, 0.95, 1.06, 0.35),
            ("g4", "G4", 18.0, 0.95, 1.06, 0.35),
        ]
        for sub, label, min_spd, min_r2, max_proton_ovh, min_long_sb in gpu_specs:
            d = _load_json(r / f"round4/{sub}/hw_model/r4_hw_summary.json")
            stages = d["optimization_ladder"]["stages"]
            spd = float(stages[-1]["speedup_vs_stage0"])
            r2 = float(d["anchor_dual_model"]["heldout_eval"]["r2"])
            pr = d["proton_summary"]
            ovh_e = float(pr["cupti_eager_overhead_ratio"])
            ovh_g = float(pr["cupti_cuda_graph_overhead_ratio"])
            pc = pr["pcsampling_stall_breakdown"]
            tot_stalls = float(pc.get("total_stalled_samples", 0.0))
            long_sb_frac = (
                float(pc.get("stall_counts", {}).get("stalled_long_scoreboard", 0.0)) / tot_stalls
                if tot_stalls > 0
                else 0.0
            )
            self.add(
                f"C4-01-{label}",
                "Claim C4: HW Counters & Optimization Ladder",
                passed=(spd >= min_spd and r2 >= min_r2 and ovh_e <= max_proton_ovh and ovh_g <= max_proton_ovh and long_sb_frac >= min_long_sb),
                expected=f"{label}: ladder>={min_spd}x, R2>={min_r2}, Proton<={max_proton_ovh}x, long_scoreboard>={min_long_sb*100:.0f}%",
                observed=f"ladder={spd:.2f}x, R2={r2:.4f}, Proton={ovh_e:.3f}x/{ovh_g:.3f}x, long_sb={long_sb_frac*100:.1f}%",
                source=f"round4/{sub}/hw_model/r4_hw_summary.json",
            )

        # C4.2 Real ncu shared-prefix DRAM reduction, hard-sparse linearity & n_spills == 0 (A100 & G4)
        for sub, label in [("a100", "A100"), ("g4", "G4")]:
            d = _load_json(r / f"round4/{sub}/hw_model/r4_hw_summary.json")
            st = d["stencil_table2_ncu_vs_model"]
            rows_by_name = {x["probe_name"]: x for x in st["rows"]}
            n_col = int(st["n_collected_points"])
            max_spills = max(int(x.get("n_spills", 0)) for x in st["rows"])

            unshared = float(rows_by_name["ncu_unshared_B8_L8192_G8"]["measured_dram_bytes"])
            shared = float(rows_by_name["ncu_shared_B8_L8192_G1"]["measured_dram_bytes"])
            dram_red = unshared / shared
            shared_l2 = float(rows_by_name["ncu_shared_B8_L8192_G1"]["measured_l2_hit_pct"])

            hs0 = float(rows_by_name["ncu_hardsparse_skip0_B8_L8192_G8"]["measured_dram_bytes"])
            hs50 = float(rows_by_name["ncu_hardsparse_skip50_B8_L8192_G8"]["measured_dram_bytes"])
            hs75 = float(rows_by_name["ncu_hardsparse_skip75_B8_L8192_G8"]["measured_dram_bytes"])
            hs50_ratio = hs0 / hs50
            hs75_ratio = hs0 / hs75

            ok = (
                n_col == 10
                and max_spills == 0
                and dram_red >= 7.0
                and shared_l2 >= 40.0
                and 1.90 <= hs50_ratio <= 2.10
                and 3.75 <= hs75_ratio <= 4.15
            )
            self.add(
                f"C4-02-{label}",
                "Claim C4: HW Counters & Optimization Ladder",
                passed=ok,
                expected=f"{label} ncu: 10/10, spills==0, shared DRAM>=7.0x, L2>=40%, hard-sparse ~2x/4x",
                observed=f"{n_col}/10, spills={max_spills}, shared={dram_red:.2f}x (L2={shared_l2:.1f}%), hs={hs50_ratio:.2f}x/{hs75_ratio:.2f}x",
                source=f"round4/{sub}/hw_model/r4_hw_summary.json",
            )

        # C4.3 Roofline zero spills & L2 broadcast > HBM peak (Round 3 A100 & G4)
        for label, rel, hbm_peak in [
            ("A100", "round3/a100/w1/m5/m5_roofline_records.jsonl", 1555.0),
            ("G4", "round3/g4/w0/kernel_smoke/m5_roofline_records.jsonl", 1792.0),
        ]:
            rows = [x for x in _load_jsonl(r / rel) if x.get("status") == "ok"]
            max_spills = max(int(x.get("n_spills", 0)) for x in rows)
            max_bw = max(float(x.get("effective_bw_gbps", 0.0)) for x in rows)
            self.add(
                f"C4-03-{label}",
                "Claim C4: HW Counters & Optimization Ladder",
                passed=(len(rows) > 0 and max_spills == 0 and max_bw > hbm_peak),
                expected=f"{label} Roofline: n_spills==0 and L2 broadcast effective BW > {hbm_peak:.0f} GB/s",
                observed=f"ok_rows={len(rows)}, max_spills={max_spills}, max_eff_bw={max_bw:.1f} GB/s",
                source=rel,
            )

    def _check_claim_c5_vllm_static_calibration(self) -> None:
        r = self.results_dir
        a100_v = _load_json(r / "round4/a100/vllm_cal/smoke_qwen3_4b/r4_vllm_calibration_summary.json")
        cs = a100_v["calibration_summary"]
        n_both = int(cs["n_both_collected"])
        gm = float(cs["vllm_tok_s_ratio_summary"]["geomean"])
        self.add(
            "C5-01",
            "Claim C5: Upstream vLLM Static Calibration",
            passed=(n_both == 4 and 1.85 <= gm <= 2.00),
            expected="A100 vLLM 0.36.0 calibration: 4/4 aligned pairs, geomean ratio in [1.85x, 2.00x]",
            observed=f"{n_both}/4 pairs, geomean={gm:.4f}x",
            source="round4/a100/vllm_cal/smoke_qwen3_4b/r4_vllm_calibration_summary.json",
        )

        # Fail-closed honesty on G4 Blackwell (SM 12.0 unsupported by vLLM 0.36.0 wheel)
        g4_v = _load_json(r / "round4/g4/vllm_cal/r4_vllm_calibration_summary.json")
        g4_cs = g4_v["calibration_summary"]
        fail_closed_ok = (
            int(g4_cs["n_both_collected"]) == 0
            and g4_cs["vllm_tok_s_ratio_summary"]["geomean"] is None
            and bool(g4_v["qc_compliance"]["passed"])
        )
        self.add(
            "C5-02",
            "Claim C5: Upstream vLLM Static Calibration",
            passed=fail_closed_ok,
            expected="G4 SM 12.0 vLLM fail-closed honesty (0 fabricated ratios, qc_compliance==True)",
            observed=f"n_both={g4_cs['n_both_collected']}, geomean={g4_cs['vllm_tok_s_ratio_summary']['geomean']}, qc={g4_v['qc_compliance']['passed']}",
            source="round4/g4/vllm_cal/r4_vllm_calibration_summary.json",
        )

    def _check_claim_c6_slo_goodput_and_nvml(self) -> None:
        r = self.results_dir

        # A100 4 traces + G4 2 traces: zero OOM, memory efficiency lead, real NVML telemetry
        traces = [
            ("a100", "sharegpt", 20),
            ("a100", "azure_conv", 20),
            ("a100", "azure_code", 20),
            ("a100", "code_agent", 20),
            ("g4", "sharegpt", 25),
            ("g4", "code_agent", 25),
        ]
        all_zero_oom = True
        all_tpgbs_lead = True
        all_nvml_real = True
        details = []
        for gpu, tr, min_recs in traces:
            s_fp = r / f"round4/{gpu}/slo_nvml/{tr}/r4_slo_summary.json"
            rec_fp = r / f"round4/{gpu}/slo_nvml/{tr}/r4_slo_records.jsonl"
            summ = _load_json(s_fp)
            rows = _load_jsonl(rec_fp)
            if int(summ["oom_count"]) != 0 or int(summ["total_records"]) < min_recs:
                all_zero_oom = False
            dp_clean = [x for x in rows if x.get("baseline") == "dualpage_cost_aware" and x.get("measurement_mode") == "clean_timing"]
            cw_clean = [x for x in rows if x.get("baseline") == "cow_pllm_fp32" and x.get("measurement_mode") == "clean_timing"]
            dp_max = max(float(x["tokens_per_gb_s"]) for x in dp_clean)
            cw_max = max(float(x["tokens_per_gb_s"]) for x in cw_clean)
            if dp_max <= cw_max:
                all_tpgbs_lead = False
            hw_rows = [x for x in rows if x.get("measurement_mode") == "hw_counter"]
            if not hw_rows or any(int(x.get("nvml_sample_count", 0)) <= 0 or not _is_finite_pos(x.get("j_per_tok")) for x in hw_rows):
                all_nvml_real = False
            details.append(f"{gpu}/{tr}: DP={dp_max:.2f} vs CoW={cw_max:.2f} Tok/(GB*s)")

        self.add(
            "C6-01",
            "Claim C6: SLO Goodput & NVML Energy",
            passed=(all_zero_oom and all_tpgbs_lead and all_nvml_real),
            expected="6/6 trace suites: 0 OOM, DualPage Tok/(GB*s) > CoW-pLLM, non-empty real NVML J/tok",
            observed=f"zero_oom={all_zero_oom}, tpgbs_lead={all_tpgbs_lead}, nvml_real={all_nvml_real}",
            source="round4/{a100,g4}/slo_nvml/*",
            detail="; ".join(details),
        )

        # G4 90% joint SLO1_p95 threshold crossover on sharegpt & code_agent
        for tr, exp_qps in [("sharegpt", 2.0), ("code_agent", 0.5)]:
            summ = _load_json(r / f"round4/g4/slo_nvml/{tr}/r4_slo_summary.json")
            slo1 = summ["goodput_90pct_summary"][tr]["dualpage_cost_aware"]["SLO1_p95"]
            crossed = (not slo1["all_points_below_threshold"]) and (not slo1["all_points_above_threshold"])
            max_q = float(slo1["max_qps_discrete"])
            self.add(
                f"C6-02-{tr}",
                "Claim C6: SLO Goodput & NVML Energy",
                passed=(crossed and abs(max_q - exp_qps) < 1e-6),
                expected=f"G4 {tr} 90% SLO1_p95 clean crossover at max_qps_discrete=={exp_qps}",
                observed=f"crossed={crossed}, max_qps_discrete={max_q}, interp={slo1.get('interpolated_qps_at_threshold')}",
                source=f"round4/g4/slo_nvml/{tr}/r4_slo_summary.json",
            )

    def _check_claim_c7_qwen14b_scaling(self) -> None:
        r = self.results_dir
        rows = _load_jsonl(r / "round3/g4/w5/m4_qwen14b/m4_qwen14b_records.jsonl")
        all_tagged = all(x.get("ttt_weights_source") == "random_init_arch_scaling" for x in rows)

        def find_q14(layers: int, backend: str, B: int) -> Dict[str, Any]:
            for x in rows:
                if int(x.get("ttt_layers_count", 0)) == layers and x.get("backend") == backend and int(x.get("batch_size", 0)) == B:
                    return x
            raise KeyError(f"Missing Qwen3-14B row L={layers} {backend} B={B}")

        dp16 = find_q14(6, "dualpage", 16)
        pl16 = find_q14(6, "pllm_fp32", 16)
        dp32 = find_q14(6, "dualpage", 32)
        pl32 = find_q14(6, "pllm_fp32", 32)
        dp48 = find_q14(6, "dualpage", 48)
        pl48 = find_q14(6, "pllm_fp32", 48)

        gain_pct = (float(dp16["throughput_tok_s"]) / float(pl16["throughput_tok_s"]) - 1.0) * 100.0
        vram_saved_gib = (float(pl16["peak_vram_mb"]) - float(dp16["peak_vram_mb"])) / 1024.0
        ok = (
            all_tagged
            and gain_pct >= 30.0
            and vram_saved_gib >= 25.0
            and dp32.get("status") == "ok" and pl32.get("status") == "oom"
            and dp48.get("status") == "ok" and pl48.get("status") == "oom"
        )
        self.add(
            "C7-01",
            "Claim C7: Qwen3-14B Depth Scaling",
            passed=ok,
            expected="Qwen3-14B (tagged random_init_arch_scaling): 6L B=16 >=+30% & >=25 GiB saved; B=32,48 DualPage ok vs pLLM OOM",
            observed=f"tagged={all_tagged}, B16=+{gain_pct:.1f}% (-{vram_saved_gib:.2f} GiB), B32={dp32['status']}/{pl32['status']}, B48={dp48['status']}/{pl48['status']}",
            source="round3/g4/w5/m4_qwen14b/m4_qwen14b_records.jsonl",
        )

    # ------------------------------------------------------------------
    # Round 6 Option B v2.1 Remediation Audit (L4 + A100 + RTX PRO 6000 Blackwell)
    # ------------------------------------------------------------------
    def _check_round6_remediation(self) -> None:
        r6 = self.results_dir / "round6_remediation"
        if not r6.exists():
            self.add(
                "R6-INV",
                "Round 6 Option B v2.1 Remediation",
                passed=False,
                expected="results/round6_remediation/{l4,l4_pre_g4,a100,g4,offline_a3a} present",
                observed="results/round6_remediation missing",
                source="round6_remediation/",
            )
            return

        # 1) Core Round 6 inventory (all < 1 MB Git-tracked JSON/JSONL artifacts)
        r6_required = [
            "offline_a3a/a3a_offline/a3a_offline_fp32_recompute.json",
            "l4/g1_parity_04375/g1_parity_04375_report.json",
            "l4/g1_correctness/g1_correctness_report.json",
            "l4/g2_bucketed_cg/g2_bucketed_cg_report.json",
            "l4/g3_controller/g3_controller_l1_records.jsonl",
            "l4/g3_controller/a3a_track_t1_bf16_l4.json",
            "l4_pre_g4/g3_controller/g3_controller_l1_records.jsonl",
            "l4_pre_g4/tail_latency_check.json",
            "a100/b1_h2h/r3_pllm_head2head_records.jsonl",
            "a100/b2_slo_sweep/b2_slo_l1_records_a100.jsonl",
            "a100/b3_controller/b3_controller_l1_records.jsonl",
            "a100/b3_controller/a3a_track_t1_bf16_a100.json",
            "a100/b4_nvml_and_rollback/b4_l1_records_a100.jsonl",
            "g4/b0_parity_rerun/b0_parity_rerun_report.json",
            "g4/b1_h2h/r3_pllm_head2head_records.jsonl",
            "l4/b1_replay/r3_pllm_head2head_records.jsonl",
            "g4/b1_replay/shared/r3_pllm_head2head_records.jsonl",
            "g4/b1_replay/disjoint/r3_pllm_head2head_records.jsonl",
            "g4/b2_slo_sweep/b2_slo_l1_records_g4.jsonl",
            "g4/b3_controller/b3_controller_l1_records.jsonl",
            "g4/b3_controller/a3a_track_t1_bf16_g4.json",
            "g4/b4_nvml_and_rollback/b4_l1_records_g4.jsonl",
        ]
        missing_r6: List[str] = []
        corrupt_r6: List[str] = []
        valid_r6 = 0
        for rel in r6_required:
            fp = r6 / rel
            if not fp.exists():
                missing_r6.append(rel)
                continue
            try:
                if fp.suffix == ".json":
                    if not _load_json(fp):
                        corrupt_r6.append(f"{rel} (empty JSON)")
                    else:
                        valid_r6 += 1
                else:
                    if not _load_jsonl(fp):
                        corrupt_r6.append(f"{rel} (0 rows)")
                    else:
                        valid_r6 += 1
            except Exception as exc:
                corrupt_r6.append(f"{rel} ({exc})")

        self.add(
            "R6-INV",
            "Round 6 Option B v2.1 Remediation",
            passed=(len(missing_r6) == 0 and len(corrupt_r6) == 0),
            expected=f"{len(r6_required)}/{len(r6_required)} core Round 6 JSON/JSONL artifacts valid & non-empty",
            observed=f"{valid_r6}/{len(r6_required)} valid, {len(missing_r6)} missing, {len(corrupt_r6)} corrupt",
            source="round6_remediation/{l4,l4_pre_g4,a100,g4,offline_a3a}",
            detail="; ".join(missing_r6 + corrupt_r6),
        )
        if missing_r6 or corrupt_r6:
            return

        # 2) Strict 40-field Option B v2.1 L1 schema & anti-INC-029 homogeneity across ALL L1 JSONL files
        req_40_fields = (
            "schema_version", "git_commit", "smoke", "track",
            "internal_primal_bytes_per_elem", "primal_bytes_per_elem", "concurrency_scale",
            "measurement_mode", "profiler_backend", "bucket_taxonomy", "bar_height_basis",
            "resolved_max_suffix_cap", "resolved_max_gen_cap",
            "itl_definition", "itl_p50_ms", "itl_p95_ms", "decode_step_tpot_p95_ms",
            "promotions", "auto_promoted_prefixes",
            "guard_a_crossover_blocks", "guard_a_skirental_blocks",
            "guard_b_vram_blocks", "guard_b_pool_fasttracks", "max_live_vram_util_frac",
            "t_promo_linear_ab", "controller_total_us_per_step", "controller_decision_only_us_per_step",
            "cg_replay_frac", "cg_bucket_replays_by_size", "cg_eager_fallback_steps",
            "cg_graph_pool_vram_gib", "cg_bucket_capture_ms",
            "cow_write_commits", "cow_snapshot_bytes_peak", "pllm_ttt_state_bytes",
            "nvml_overhead_ratio",
            "rollback_count", "rollback_top1_match_rate", "rollback_max_logit_diff",
            "n_spills",
        )
        l1_files = [
            "l4/g3_controller/g3_controller_l1_records.jsonl",
            "l4_pre_g4/g3_controller/g3_controller_l1_records.jsonl",
            "a100/b2_slo_sweep/b2_slo_l1_records_a100.jsonl",
            "a100/b3_controller/b3_controller_l1_records.jsonl",
            "a100/b4_nvml_and_rollback/b4_l1_records_a100.jsonl",
            "g4/b2_slo_sweep/b2_slo_l1_records_g4.jsonl",
            "g4/b3_controller/b3_controller_l1_records.jsonl",
            "g4/b4_nvml_and_rollback/b4_l1_records_g4.jsonl",
        ]
        schema_errs: List[str] = []
        total_l1 = 0
        for rel in l1_files:
            rows = _load_jsonl(r6 / rel)
            seen_keys = set()
            for idx, rec in enumerate(rows):
                total_l1 += 1
                rk = rec.get("record_key")
                if rk in seen_keys:
                    schema_errs.append(f"{rel}:{idx} duplicate record_key={rk}")
                seen_keys.add(rk)
                miss = [k for k in req_40_fields if k not in rec]
                if miss:
                    schema_errs.append(f"{rel}:{idx} missing {miss[:3]}")
                if "vram_budget_gib" in rec:
                    schema_errs.append(f"{rel}:{idx} forbidden vram_budget_gib")
                if rec.get("smoke") is not False:
                    schema_errs.append(f"{rel}:{idx} smoke!=False")
                if rec.get("profiler_backend") == "cuda_events_5bucket":
                    schema_errs.append(f"{rel}:{idx} legacy cuda_events_5bucket")
        self.add(
            "R6-SCHEMA",
            "Round 6 Option B v2.1 Remediation",
            passed=(total_l1 >= 160 and len(schema_errs) == 0),
            expected="All >=160 Round 6 L1 records pass 40-field schema, smoke==False, 0 duplicate keys, 0 vram_budget_gib",
            observed=f"{total_l1} L1 records across {len(l1_files)} files, {len(schema_errs)} violations",
            source="round6_remediation/*/*/*_l1_records*.jsonl",
            detail="; ".join(schema_errs[:6]),
        )

        # 3) L4 G1 Correctness & G2 Bucketed CG Gate
        g1 = _load_json(r6 / "l4/g1_correctness/g1_correctness_report.json")
        g2 = _load_json(r6 / "l4/g2_bucketed_cg/g2_bucketed_cg_report.json")
        pp_rb = (g1.get("rollback_5state") or {}).get("dualpage_post_promo") or {}
        g1_ok = (
            bool(g1.get("all_passed"))
            and int(g1.get("aux_kernels_and_gemv", {}).get("max_n_spills", 99)) == 0
            and bool(pp_rb.get("promoted_during_spec"))
            and pp_rb.get("pre_anchor_id") == 1
            and pp_rb.get("post_promo_anchor_id") == 2
            and pp_rb.get("restored_anchor_id") == 1
            and float(pp_rb.get("rollback_top1_match_rate", 0.0)) == 1.0
            and float(pp_rb.get("rollback_max_logit_diff", 1.0)) == 0.0
        )
        g2_pool = float(g2.get("cg_capture_info", {}).get("graph_pool_vram_gib", 99.0))
        g2_pad = g2.get("pad_slot_audit") or {}
        g2_rep = g2.get("serving_replay_checks") or {}
        g2_ok = (
            g2_pool < 0.80
            and float(g2_pad.get("page0_z_max_diff", 1.0)) == 0.0
            and float(g2_pad.get("page0_y_max_diff", 1.0)) == 0.0
            and bool(g2_pad.get("pad_slot_points_to_dummy_pid"))
            and all(float(v.get("cg_replay_frac", 0.0)) == 1.0 for v in g2_rep.values())
            and float(g2.get("cu_calibrator", {}).get("projected_baseline_cu", 999.0)) <= 103.0
        )
        self.add(
            "R6-G1G2-L4",
            "Round 6 Option B v2.1 Remediation",
            passed=(g1_ok and g2_ok),
            expected="L4 G1 all_passed (promote_to_primal 1->2->1 exact, 0 spills) & G2 pool<0.80 GiB, page0 diff=0, replay=1.0",
            observed=f"G1={g1_ok} (promo 1->{pp_rb.get('post_promo_anchor_id')}->{pp_rb.get('restored_anchor_id')}, diff={pp_rb.get('rollback_max_logit_diff')}), G2 pool={g2_pool:.4f} GiB, proj={g2.get('cu_calibrator', {}).get('projected_baseline_cu')} CU",
            source="round6_remediation/l4/{g1_correctness,g2_bucketed_cg}/",
        )

        # 4) B-0 Parity Rerun (RTX PRO 6000 Blackwell)
        b0 = _load_json(r6 / "g4/b0_parity_rerun/b0_parity_rerun_report.json")
        c_pllm = b0["comparisons"]["dualpage_vs_pllm_fp32"]
        c_seq = b0["comparisons"]["dualpage_vs_official_seq"]
        b0_ok = (
            float(c_pllm["teacher_forced_top1_match_rate"]) == 1.0
            and float(c_pllm["teacher_forced_mean_logit_cosine"]) >= 0.999
            and float(c_pllm["max_layer_rel_l2"]) == 0.0
            and float(c_seq["teacher_forced_top1_match_rate"]) == 1.0
            and float(c_seq["free_gen_token_match_rate"]) == 1.0
        )
        self.add(
            "R6-B0-PARITY",
            "Round 6 Option B v2.1 Remediation",
            passed=b0_ok,
            expected="B-0 Blackwell 4K: TF 16/16 (1.0) vs pLLM-FP32 (cos>=0.999, L2=0.0) & TF/Free 16/16 vs official_seq",
            observed=f"vs_pLLM TF={c_pllm['teacher_forced_top1_match_rate']} cos={c_pllm['teacher_forced_mean_logit_cosine']} free={c_pllm['free_gen_token_match_rate']}, vs_seq TF/free={c_seq['teacher_forced_top1_match_rate']}/{c_seq['free_gen_token_match_rate']}",
            source="round6_remediation/g4/b0_parity_rerun/b0_parity_rerun_report.json",
        )

        # 5) B-1 Fair 64-tok H2H (A100 + RTX PRO 6000 Blackwell, incl. 5-backend symmetric disjoint 8K backfill)
        def _dedup_b1(gpu: str) -> Dict[Tuple[str, str, int, int], Dict[str, Any]]:
            d: Dict[Tuple[str, str, int, int], Dict[str, Any]] = {}
            for row in load_b1(r6, gpu):
                d[(row["backend"], row["prompt_mode"], int(row["prompt_len"]), int(row["batch_size"]))] = row
            return d

        try:
            b1_a, b1_g = _dedup_b1("a100"), _dedup_b1("g4")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.add("R6-B1-H2H", "Round 6 Option B v2.1 Remediation", passed=False,
                     expected="Verified In-Place TTT comparison with all 155 SHA-256 RTX replay/backfill cells",
                     observed=str(exc), source="round6_remediation/{a100,g4,l4,symmetry_backfill}/b1_*")
            return
        dsteps_ok = all(
            int(v.get("decode_steps", 0)) == 63
            for dmap in (b1_a, b1_g)
            for v in dmap.values()
            if v.get("status") == "ok"
        )
        dp_spills_b1 = max(
            (int(v.get("n_spills", 0) or 0) for dmap in (b1_a, b1_g) for k, v in dmap.items() if "dp_" in k[0] or "dualpage" in k[0]),
            default=0,
        )
        verified_g_cells = sum(1 for v in b1_g.values() if v.get("ttt_weights_verified") is True)
        disjoint_5_ok = all(
            k in b1_g and b1_g[k].get("ttt_weights_verified") is True and int(b1_g[k].get("n_spills", 0) or 0) == 0
            for k in judge_b1.DISJOINT_8K
        )
        e2e_pc0 = float(b1_g[("dp_ca_skirental", "pc=0", 16384, 32)]["e2e_tok_s"]) / float(b1_g[("upstream_pllm_fp32", "pc=0", 16384, 32)]["e2e_tok_s"])
        e2e_pc1 = float(b1_g[("dp_ca_skirental", "pc=1", 16384, 32)]["e2e_tok_s"]) / float(b1_g[("upstream_pllm_fp32", "pc=1", 16384, 32)]["e2e_tok_s"])
        e2e_pc2 = float(b1_g[("dp_ca_skirental", "pc=2", 16384, 32)]["e2e_tok_s"]) / float(b1_g[("upstream_pllm_fp32", "pc=2", 16384, 32)]["e2e_tok_s"])
        tpot_pc1 = float(b1_g[("upstream_pllm_fp32", "pc=1", 16384, 32)]["decode_tpot_ms"]) / float(b1_g[("dp_ca_skirental", "pc=1", 16384, 32)]["decode_tpot_ms"])
        b1_ok = (
            len(b1_a) == 240 and len(b1_g) == 215
            and verified_g_cells == 155 and disjoint_5_ok
            and dsteps_ok and dp_spills_b1 == 0
            and e2e_pc0 >= 4.5 and e2e_pc1 >= 3.0 and e2e_pc2 >= 2.5 and tpot_pc1 >= 1.8
        )
        self.add(
            "R6-B1-H2H",
            "Round 6 Option B v2.1 Remediation",
            passed=b1_ok,
            expected="B-1 A100(240)+RTX6000(215, 155 SHA-256 verified incl. 5/5 disjoint 8K B=32) decode_steps==63, DP 0 spills; RTX 16K B32 E2E pc=0/1/2 >=4.5x/3.0x/2.5x, TPOT >=1.8x",
            observed=f"cells={len(b1_a)}/{len(b1_g)} (verified_rtx={verified_g_cells}/155, disjoint5={disjoint_5_ok}), dsteps63={dsteps_ok}, DP_spills={dp_spills_b1}, RTX 16K B32 pc0/1/2={e2e_pc0:.2f}x/{e2e_pc1:.2f}x/{e2e_pc2:.2f}x, TPOT={tpot_pc1:.2f}x",
            source="round6_remediation/{a100,g4,l4}/{b1_h2h,b1_replay} + symmetry_backfill/g4/g4_b1_disjoint_8k",
        )

        # 6) B-2 SLO Goodput Sweep (A100 47 + RTX PRO 6000 Blackwell 57)
        b2_a = _load_jsonl(r6 / "a100/b2_slo_sweep/b2_slo_l1_records_a100.jsonl")
        b2_g = _load_jsonl(r6 / "g4/b2_slo_sweep/b2_slo_l1_records_g4.jsonl")
        a_ca_same = next((x for x in b2_a if x.get("workload") == "Code-Agent-LongFork" and "same_pool" in str(x.get("pool_regime", ""))), None)
        g_sg_dp6 = next((x for x in b2_g if x.get("workload") == "ShareGPT-Boundary" and x.get("baseline") == "dp_ca_skirental" and abs(float(x["qps"]) - 6.0) < 1e-6), None)
        g_sg_cw6 = next((x for x in b2_g if x.get("workload") == "ShareGPT-Boundary" and x.get("baseline") == "cow_pllm_fp32" and abs(float(x["qps"]) - 6.0) < 1e-6), None)
        g_ta_dp2 = next((x for x in b2_g if x.get("workload") == "Tree-Agent-Divergent" and x.get("baseline") == "dp_ca_skirental" and abs(float(x["qps"]) - 2.0) < 1e-6), None)
        g_ta_cw2 = next((x for x in b2_g if x.get("workload") == "Tree-Agent-Divergent" and x.get("baseline") == "cow_pllm_fp32" and abs(float(x["qps"]) - 2.0) < 1e-6), None)
        g_dp_max_us = max(float(x["controller_total_us_per_step"]) for x in b2_g if x.get("baseline") == "dp_ca_skirental")
        g_dp_spills_b2 = max(int(x.get("n_spills", 0)) for x in b2_g if x.get("baseline") in ("dp_ca_skirental", "dualpage_autopromo"))
        sg_gp_gain = (float(g_sg_dp6["goodput_slo1"]) / float(g_sg_cw6["goodput_slo1"]) - 1.0) * 100.0 if (g_sg_dp6 and g_sg_cw6) else 0.0
        ta_gp_x = float(g_ta_dp2["goodput_slo2"]) / float(g_ta_cw2["goodput_slo2"]) if (g_ta_dp2 and g_ta_cw2) else 0.0
        b2_ok = (
            len(b2_a) >= 47 and len(b2_g) >= 57
            and all(float(x["cg_replay_frac"]) == 1.0 for x in b2_g if x.get("status") == "collected")
            and g_dp_spills_b2 == 0 and g_dp_max_us < 15.0
            and a_ca_same is not None and a_ca_same.get("status") == "pool_exhausted"
            and sg_gp_gain >= 50.0 and ta_gp_x >= 1.9
        )
        self.add(
            "R6-B2-SLO",
            "Round 6 Option B v2.1 Remediation",
            passed=b2_ok,
            expected="B-2 A100(47)+RTX6000(57), CG=1.0, DP 0 spills & ctrl<15us; ShareGPT q=6 +>=50% GP, Tree-Agent q=2 >=1.9x GP, A100 same_pool exhausted",
            observed=f"rows={len(b2_a)}/{len(b2_g)}, RTX ctrl_max={g_dp_max_us:.2f}us, DP_spills={g_dp_spills_b2}, ShareGPT q6=+{sg_gp_gain:.1f}% GP, Tree q2={ta_gp_x:.2f}x GP",
            source="round6_remediation/{a100,g4}/b2_slo_sweep/b2_slo_l1_records_*.jsonl",
        )

        # 7) B-3 / G3 Controller Ablations (3-GPU Scheme 2) + 0-CU FP32 & 3-GPU Track T1 BF16 A3a
        b3_l = _load_jsonl(r6 / "l4/g3_controller/g3_controller_l1_records.jsonl")
        b3_a = _load_jsonl(r6 / "a100/b3_controller/b3_controller_l1_records.jsonl")
        b3_g = _load_jsonl(r6 / "g4/b3_controller/b3_controller_l1_records.jsonl")
        off_a3a = _load_json(r6 / "offline_a3a/a3a_offline/a3a_offline_fp32_recompute.json")
        t1_l = _load_json(r6 / "l4/g3_controller/a3a_track_t1_bf16_l4.json")
        t1_a = _load_json(r6 / "a100/b3_controller/a3a_track_t1_bf16_a100.json")
        t1_g = _load_json(r6 / "g4/b3_controller/a3a_track_t1_bf16_g4.json")

        def _hbm_sav_pct(rows: List[Dict[str, Any]]) -> Tuple[bool, float, List[int]]:
            lu = {(x.get("sub_exp"), x.get("policy_name")): x for x in rows}
            dp = lu[("a2_v2_fixed_pool", "dp_ca_skirental")]
            ap_f = lu[("a2_v2_fixed_pool", "dualpage_autopromo")]
            wb2 = lu[("a2_v2_fixed_pool", "dp_ca_wo_b2")]
            ap_m = lu[("a2_v2_minfeas", "dualpage_autopromo")]
            a3b = sorted([x for x in rows if x.get("sub_exp") == "a3b_alpha_sweep" and x.get("status") == "collected"], key=lambda x: float(x["alpha_sr"]))
            proms = [int(x["promotions"]) for x in a3b]
            mono = all(proms[i] >= proms[i + 1] for i in range(len(proms) - 1)) and len(set(proms)) >= 3
            sav = (float(ap_m["peak_vram_gib"]) - float(dp["peak_vram_gib"])) / float(ap_m["peak_vram_gib"]) * 100.0
            ok_g = dp["status"] == "collected" and ap_f["status"] == "pool_exhausted" and wb2["status"] == "pool_exhausted" and sav >= 5.0 and mono
            return ok_g, sav, proms

        ok_l, sav_l, pr_l = _hbm_sav_pct(b3_l)
        ok_a, sav_a, pr_a = _hbm_sav_pct(b3_a)
        ok_g, sav_g, pr_g = _hbm_sav_pct(b3_g)
        g_ctrl_us = float(next(x for x in b3_g if x["sub_exp"] == "a2_v2_fixed_pool" and x["policy_name"] == "dp_ca_skirental")["controller_total_us_per_step"])
        a3a_ok = (
            abs(float(off_a3a["gpus"]["a100"]["oracle_dual_frac"]) - 0.40) < 0.01
            and abs(float(off_a3a["gpus"]["g4"]["oracle_dual_frac"]) - 0.6562) < 0.01
            and 0.40 <= float(t1_l["noise_eval"]["oracle_dual_frac"]) <= 0.65
            and 0.15 <= float(t1_a["noise_eval"]["oracle_dual_frac"]) <= 0.40
            and 0.30 <= float(t1_g["noise_eval"]["oracle_dual_frac"]) <= 0.60
        )
        self.add(
            "R6-B3-CTRL",
            "Round 6 Option B v2.1 Remediation",
            passed=(ok_l and ok_a and ok_g and g_ctrl_us < 10.0 and a3a_ok),
            expected="3-GPU tight-pool survival vs AutoPromo/w/o B2 exhaustion, HBM >=5% saved, monotonic A3b >=3 steps, RTX ctrl<10us, Dual-Track A3a straddling",
            observed=f"HBM sav L4/A100/RTX=-{sav_l:.1f}%/-{sav_a:.1f}%/-{sav_g:.1f}%, RTX A3b={pr_g}, ctrl={g_ctrl_us:.2f}us, T1 D={t1_l['noise_eval']['oracle_dual_frac']}/{t1_a['noise_eval']['oracle_dual_frac']}/{t1_g['noise_eval']['oracle_dual_frac']}",
            source="round6_remediation/{l4/g3,a100/b3,g4/b3,offline_a3a}/",
        )

        # 8) B-4 Isolated NVML Energy + Online 5-State Full Rollback (A100 + RTX PRO 6000 Blackwell)
        b4_a = _load_jsonl(r6 / "a100/b4_nvml_and_rollback/b4_l1_records_a100.jsonl")
        b4_g = _load_jsonl(r6 / "g4/b4_nvml_and_rollback/b4_l1_records_g4.jsonl")
        b4_all = b4_a + b4_g
        hw_rows = [x for x in b4_all if x.get("sub_exp") == "b4_nvml_hw_counter"]
        rb_rows = [x for x in b4_all if x.get("sub_exp") == "b4_online_rollback"]
        hw_ok = (
            len(hw_rows) == 8
            and all(_is_finite_pos(x.get("joules_per_generated_token")) for x in hw_rows)
            and all(0.95 <= float(x["nvml_overhead_ratio"]) <= 1.05 for x in hw_rows)
        )
        rb_ok = (
            len(rb_rows) == 6
            and all(
                int(x["rollback_count"]) == 16
                and float(x["rollback_top1_match_rate"]) == 1.0
                and float(x["rollback_max_logit_diff"]) == 0.0
                for x in rb_rows
            )
        )
        self.add(
            "R6-B4-NVML-RB",
            "Round 6 Option B v2.1 Remediation",
            passed=(hw_ok and rb_ok),
            expected="A100+RTX6000 B-4: 8/8 isolated hw_counter NVML (ov in [0.95,1.05]) & 6/6 online 5-state rollback (cnt=16, top1=1.0, diff=0.0)",
            observed=f"hw_ok={hw_ok} ({len(hw_rows)}/8), rb_ok={rb_ok} ({len(rb_rows)}/6)",
            source="round6_remediation/{a100,g4}/b4_nvml_and_rollback/b4_l1_records_*.jsonl",
        )

        # 9) Route-1 Symmetry Backfill (6 stages: 43 A100 + 37 RTX PRO 6000 = 80 items)
        self._check_round6_symmetry_backfill(r6, req_40_fields, b2_a, b2_g)

    def _check_round6_symmetry_backfill(
        self,
        r6: Path,
        req_40_fields: Tuple[str, ...],
        b2_a_arch: List[Dict[str, Any]],
        b2_g_arch: List[Dict[str, Any]],
    ) -> None:
        sym = r6 / "symmetry_backfill"
        expected_stages: Tuple[Tuple[str, str, int, str], ...] = (
            ("a100_fixed_k2_t2_stress", "a100/a100_fixed_k2_t2_stress/t2_fixed_k2_stress_l1_records.jsonl", 3, "a100"),
            ("a100_sharegpt_b2", "a100/a100_sharegpt_b2/b2_slo_l1_records_a100.jsonl", 20, "a100"),
            ("a100_b3_postfix", "a100/a100_b3_postfix/b3_controller_l1_records.jsonl", 7, "a100"),
            ("a100_tree_multiseed", "a100/a100_tree_multiseed/b2_slo_l1_records_a100.jsonl", 13, "a100"),
            ("g4_b1_disjoint_8k", "g4/g4_b1_disjoint_8k/r3_pllm_head2head_records.jsonl", 5, "g4"),
            ("g4_b2_multiseed", "g4/g4_b2_multiseed/b2_slo_l1_records_g4.jsonl", 32, "g4"),
        )
        if not sym.exists():
            self.add(
                "R6-SYM-INV",
                "Round 6 Route-1 Symmetry Backfill",
                passed=False,
                expected="6 symmetry_backfill stages present (43 A100 + 37 RTX PRO 6000 = 80 items, all <1 MB)",
                observed="results/round6_remediation/symmetry_backfill missing",
                source="round6_remediation/symmetry_backfill/",
            )
            return

        stage_rows: Dict[str, List[Dict[str, Any]]] = {}
        inv_errs: List[str] = []
        a100_cnt = g4_cnt = 0
        for st_name, rel, exp_n, gpu_tag in expected_stages:
            fp = sym / rel
            if not fp.exists():
                inv_errs.append(f"missing:{rel}")
                continue
            try:
                rows = _load_jsonl(fp)
            except Exception as exc:
                inv_errs.append(f"corrupt:{rel}({exc})")
                continue
            stage_rows[st_name] = rows
            if len(rows) != exp_n:
                inv_errs.append(f"{st_name}:rows={len(rows)}!=expected({exp_n})")
            if gpu_tag == "a100":
                a100_cnt += len(rows)
            else:
                g4_cnt += len(rows)

        oversized = [
            f"{_rel(p, sym)}({p.stat().st_size}B)"
            for p in sorted(sym.rglob("*"))
            if p.is_file() and p.stat().st_size >= 1_000_000
        ]
        if oversized:
            inv_errs.append(f"oversized>1MB:{oversized}")

        self.add(
            "R6-SYM-INV",
            "Round 6 Route-1 Symmetry Backfill",
            passed=(len(inv_errs) == 0 and a100_cnt == 43 and g4_cnt == 37),
            expected="6/6 stages present (43 A100 + 37 RTX PRO 6000 = 80 items) & 0 files >= 1 MB in Git",
            observed=f"stages={len(stage_rows)}/6, A100={a100_cnt}/43, RTX={g4_cnt}/37, oversized={len(oversized)}",
            source="round6_remediation/symmetry_backfill/",
            detail="; ".join(inv_errs),
        )
        if inv_errs:
            return

        # Schema, weight-hash & B-1 cryptographic provenance across all 6 stages
        expected_weight_sha = "d397b47ae30264277d15ebb4ceb3d878faa9a7c26307ba7eea272295be030d61"
        schema_errs: List[str] = []
        l1_checked = 0
        for st_name, rel, _, _ in expected_stages:
            if st_name == "g4_b1_disjoint_8k":
                continue
            seen_keys = set()
            for idx, rec in enumerate(stage_rows[st_name]):
                l1_checked += 1
                rk = rec.get("record_key")
                if rk in seen_keys:
                    schema_errs.append(f"{st_name}:{idx} dup record_key={rk}")
                seen_keys.add(rk)
                miss = [k for k in req_40_fields if k not in rec]
                if miss:
                    schema_errs.append(f"{st_name}:{idx} missing {miss[:3]}")
                if "vram_budget_gib" in rec:
                    schema_errs.append(f"{st_name}:{idx} forbidden vram_budget_gib")
                if rec.get("smoke") is not False:
                    schema_errs.append(f"{st_name}:{idx} smoke!=False")
                if rec.get("profiler_backend") == "cuda_events_5bucket":
                    schema_errs.append(f"{st_name}:{idx} legacy cuda_events_5bucket")
                if rec.get("model_revision") != judge_b1.REVISION:
                    schema_errs.append(f"{st_name}:{idx} bad model_revision={rec.get('model_revision')}")
                if rec.get("weight_sha256") != expected_weight_sha:
                    schema_errs.append(f"{st_name}:{idx} bad weight_sha256={rec.get('weight_sha256')}")

        b1_sym_ok = False
        try:
            rep_b1 = judge_b1.judge(
                [sym / "g4/g4_b1_disjoint_8k"],
                "disjoint_8k",
                l4_dir=r6 / "l4/b1_replay",
            )
            b1_sym_ok = (
                rep_b1["cells"] == 5
                and rep_b1["trials"] == 15
                and rep_b1["ttt_weights_sha256"] == expected_weight_sha
            )
        except Exception as exc:
            schema_errs.append(f"g4_b1_disjoint_8k judge_b1 failed: {exc}")

        self.add(
            "R6-SYM-SCHEMA",
            "Round 6 Route-1 Symmetry Backfill",
            passed=(l1_checked == 75 and b1_sym_ok and len(schema_errs) == 0),
            expected="75/75 L1 records pass 40-field schema + weight/revision lock & 5/5 disjoint 8K B=32 pass judge_b1",
            observed=f"l1_checked={l1_checked}/75, b1_disjoint_8k_judge={b1_sym_ok}, violations={len(schema_errs)}",
            source="round6_remediation/symmetry_backfill/{a100,g4}/*",
            detail="; ".join(schema_errs[:6]),
        )

        # A100 4-stage quantitative symmetry checks (43/43)
        t2_lu = {r["policy_name"]: r for r in stage_rows["a100_fixed_k2_t2_stress"]}
        t2_ok = (
            t2_lu["dp_ca_skirental"]["status"] == "collected"
            and int(t2_lu["dp_ca_skirental"]["guard_b_vram_blocks"]) > 0
            and t2_lu["fixed_k2"]["status"] == "oom"
            and t2_lu["dp_ca_wo_b1"]["status"] == "oom"
        )
        sg_a = stage_rows["a100_sharegpt_b2"]
        sg_dp2 = next(r for r in sg_a if r["baseline"] == "dp_ca_skirental" and abs(float(r["qps"]) - 2.0) < 1e-6)
        sg_dp4 = next(r for r in sg_a if r["baseline"] == "dp_ca_skirental" and abs(float(r["qps"]) - 4.0) < 1e-6)
        sg_cw4 = next(r for r in sg_a if r["baseline"] == "cow_pllm_fp32" and abs(float(r["qps"]) - 4.0) < 1e-6)
        sg_a_gp4 = (float(sg_dp4["goodput_slo2"]) / float(sg_cw4["goodput_slo2"]) - 1.0) * 100.0
        sg_a_ok = float(sg_dp2["itl_p95_ms"]) < 70.0 and float(sg_dp4["slo2_attainment"]) >= 0.90 and sg_a_gp4 >= 25.0

        b3_post = stage_rows["a100_b3_postfix"]
        b3_dp = next(r for r in b3_post if r["sub_exp"] == "a2_v2_fixed_pool" and r["policy_name"] == "dp_ca_skirental")
        b3_a3b = sorted([r for r in b3_post if r["sub_exp"] == "a3b_alpha_sweep"], key=lambda r: float(r["alpha_sr"]))
        b3_proms = [int(r["promotions"]) for r in b3_a3b]
        b3_post_ok = float(b3_dp["controller_total_us_per_step"]) < 15.0 and b3_proms == [42, 34, 34, 30, 30]

        a_ta_merged = [
            r for r in (b2_a_arch + stage_rows["a100_tree_multiseed"])
            if r.get("workload") == "Tree-Agent-Divergent" and r.get("status") == "collected" and float(r["qps"]) in (0.5, 0.75)
        ]
        a_ta_keys = [(r["baseline"], float(r["qps"]), int(r["seed"])) for r in a_ta_merged]
        a_ta_seeds_ok = (
            len(a_ta_merged) == 24
            and len(set(a_ta_keys)) == 24
            and all(
                {int(r["seed"]) for r in a_ta_merged if r["baseline"] == b and abs(float(r["qps"]) - q) < 1e-6} == {42, 123, 777}
                for b in ("dp_ca_skirental", "dualpage_autopromo", "cow_pllm_fp32", "cow_rw_ttt_bf16")
                for q in (0.5, 0.75)
            )
        )
        a_dp075_gp = statistics.mean(float(r["goodput_slo2"]) for r in a_ta_merged if r["baseline"] == "dp_ca_skirental" and abs(float(r["qps"]) - 0.75) < 1e-6)
        a_cw075_gp = statistics.mean(float(r["goodput_slo2"]) for r in a_ta_merged if r["baseline"] == "cow_pllm_fp32" and abs(float(r["qps"]) - 0.75) < 1e-6)
        a_ta_gain = (a_dp075_gp / a_cw075_gp - 1.0) * 100.0

        self.add(
            "R6-SYM-A100",
            "Round 6 Route-1 Symmetry Backfill",
            passed=(t2_ok and sg_a_ok and b3_post_ok and a_ta_seeds_ok and a_ta_gain >= 15.0),
            expected="A100 backfill: T2 Guard-B1 survival vs fixed_k2/wo_b1 OOM; ShareGPT q2<70ms & q4>=+25% GP; B3 post-fix ctrl<15us & [42,34,34,30,30]; 24/24 3-seed Tree-Agent >=+15% GP",
            observed=f"t2={t2_ok}, sg_q2_itl={float(sg_dp2['itl_p95_ms']):.2f}ms/q4=+{sg_a_gp4:.1f}% GP, b3_ctrl={float(b3_dp['controller_total_us_per_step']):.2f}us/{b3_proms}, tree3s={len(a_ta_merged)}/24 (+{a_ta_gain:.1f}% GP)",
            source="round6_remediation/symmetry_backfill/a100/*",
        )

        # RTX PRO 6000 2-stage quantitative symmetry checks (37/37)
        g_b1_lu = {r["backend"]: r for r in stage_rows["g4_b1_disjoint_8k"]}
        g_b1_ok = (
            len(g_b1_lu) == 5
            and all(int(r.get("n_spills", 0)) == 0 and r.get("status") == "ok" for r in g_b1_lu.values())
            and float(g_b1_lu["dp_ca_skirental"]["e2e_tok_s"]) >= 80.0
        )
        g_ms_rows = stage_rows["g4_b2_multiseed"]
        g_merged_targets = {
            ("Tree-Agent-Divergent", 0.75),
            ("Tree-Agent-Divergent", 1.25),
            ("Tree-Agent-Divergent", 2.0),
            ("ShareGPT-Boundary", 6.0),
        }
        g_paired = [
            r for r in (b2_g_arch + g_ms_rows)
            if (r.get("workload"), float(r["qps"])) in g_merged_targets and r.get("status") == "collected"
        ]
        g_keys = [(r["workload"], r["baseline"], float(r["qps"]), int(r["seed"])) for r in g_paired]
        g_seeds_ok = (
            len(g_paired) == 48
            and len(set(g_keys)) == 48
            and all(float(r["cg_replay_frac"]) == 1.0 for r in g_ms_rows)
            and all(
                {int(r["seed"]) for r in g_paired if r["workload"] == wl and r["baseline"] == b and abs(float(r["qps"]) - q) < 1e-6} == {42, 123, 777}
                for (wl, q) in g_merged_targets
                for b in ("dp_ca_skirental", "dualpage_autopromo", "cow_pllm_fp32", "cow_rw_ttt_bf16")
            )
        )
        g_sg6_dp = statistics.mean(float(r["goodput_slo1"]) for r in g_paired if r["workload"] == "ShareGPT-Boundary" and r["baseline"] == "dp_ca_skirental")
        g_sg6_cw = statistics.mean(float(r["goodput_slo1"]) for r in g_paired if r["workload"] == "ShareGPT-Boundary" and r["baseline"] == "cow_pllm_fp32")
        g_sg6_x = g_sg6_dp / g_sg6_cw
        g_sg6_dp_slo = statistics.mean(float(r["slo1_attainment"]) * 100.0 for r in g_paired if r["workload"] == "ShareGPT-Boundary" and r["baseline"] == "dp_ca_skirental")
        g_sg6_cw_slo = statistics.mean(float(r["slo1_attainment"]) * 100.0 for r in g_paired if r["workload"] == "ShareGPT-Boundary" and r["baseline"] == "cow_pllm_fp32")

        self.add(
            "R6-SYM-G4",
            "Round 6 Route-1 Symmetry Backfill",
            passed=(g_b1_ok and g_seeds_ok and g_sg6_x >= 2.0),
            expected="RTX backfill: 5/5 disjoint 8K B=32 (0 spills); 48/48 3-seed paired matrix (CG=1.0); ShareGPT q=6 >=2.0x 3-seed Goodput",
            observed=f"b1_5={g_b1_ok} (dp={float(g_b1_lu['dp_ca_skirental']['e2e_tok_s']):.2f} tok/s), paired3s={len(g_paired)}/48, ShareGPT q6={g_sg6_dp_slo:.1f}% vs {g_sg6_cw_slo:.1f}% ({g_sg6_x:.2f}x GP)",
            source="round6_remediation/symmetry_backfill/g4/*",
        )

    # ------------------------------------------------------------------
    # Mode 2: Reproduced run directory audit (Tier 1 L4 / Tier 2 Full)
    # ------------------------------------------------------------------
    def run_reproduced_audit(self) -> None:
        r = self.results_dir
        json_files = sorted(r.rglob("*.json"))
        jsonl_files = sorted(r.rglob("*.jsonl"))

        corrupt: List[str] = []
        valid_count = 0
        for fp in json_files:
            try:
                _load_json(fp)
                valid_count += 1
            except Exception as exc:
                corrupt.append(f"{_rel(fp, r)}:{exc}")
        for fp in jsonl_files:
            try:
                rows = _load_jsonl(fp)
                if rows:
                    valid_count += 1
            except Exception as exc:
                corrupt.append(f"{_rel(fp, r)}:{exc}")

        self.add(
            "REP-01",
            "Reproduced Schema Integrity",
            passed=(valid_count > 0 and len(corrupt) == 0),
            expected=">=1 valid JSON/JSONL artifact and 0 parse errors",
            observed=f"{valid_count} valid files ({len(json_files)} JSON, {len(jsonl_files)} JSONL), {len(corrupt)} corrupt",
            source=str(r),
            detail="; ".join(corrupt),
        )

        # Check all discovered r4_hw_summary.json files
        for hw_fp in sorted(r.rglob("r4_hw_summary.json")):
            d = _load_json(hw_fp)
            qc_ok = bool(d.get("qc_compliance", {}).get("passed"))
            stages = d.get("optimization_ladder", {}).get("stages", [])
            spd = float(stages[-1]["speedup_vs_stage0"]) if stages else 0.0
            r2 = float(d.get("anchor_dual_model", {}).get("heldout_eval", {}).get("r2", 0.0))
            st_rows = d.get("stencil_table2_ncu_vs_model", {}).get("rows", [])
            spills_ok = all(int(x.get("n_spills", 0)) == 0 for x in st_rows if x.get("status") == "collected")
            self.add(
                f"REP-HW-{hw_fp.parent.name}",
                "Reproduced Hardware Profiling",
                passed=(qc_ok and spd >= 5.0 and r2 >= 0.80 and spills_ok),
                expected="qc_compliance==True, ladder speedup>=5.0x, heldout R2>=0.80, n_spills==0",
                observed=f"qc={qc_ok}, ladder={spd:.2f}x, R2={r2:.4f}, spills_ok={spills_ok}",
                source=_rel(hw_fp, r),
            )

        # Check all discovered r4_slo_summary.json files
        for slo_fp in sorted(r.rglob("r4_slo_summary.json")):
            d = _load_json(slo_fp)
            total = int(d.get("total_records", 0))
            oom = int(d.get("oom_count", -1))
            self.add(
                f"REP-SLO-{slo_fp.parent.name}",
                "Reproduced SLO & NVML",
                passed=(total > 0 and oom == 0),
                expected="total_records > 0 and oom_count == 0",
                observed=f"total_records={total}, oom_count={oom}",
                source=_rel(slo_fp, r),
            )

        # Check all discovered r4_quality_summary.json files
        for q_fp in sorted(r.rglob("r4_quality_summary.json")):
            d = _load_json(q_fp)
            dnll = float(d.get("parity_summary", {}).get("max_abs_delta_nll", 999.0))
            xtalk = float(d.get("scout_gate", {}).get("metrics", {}).get("dualpage_crosstalk_rate", 1.0))
            self.add(
                f"REP-QUAL-{q_fp.parent.name}",
                "Reproduced Multi-Family Quality",
                passed=(dnll <= 0.05 and xtalk == 0.0),
                expected="max|ΔNLL| <= 0.05 and cross-branch crosstalk == 0.0",
                observed=f"max|ΔNLL|={dnll:.6f}, crosstalk={xtalk:.4f}, gate={d.get('scout_gate', {}).get('decision')}",
                source=_rel(q_fp, r),
            )

        # Check all discovered r4_vllm_calibration_summary.json files
        for v_fp in sorted(r.rglob("r4_vllm_calibration_summary.json")):
            d = _load_json(v_fp)
            qc_ok = bool(d.get("qc_compliance", {}).get("passed"))
            self.add(
                f"REP-VLLM-{v_fp.parent.name}",
                "Reproduced vLLM Calibration",
                passed=qc_ok,
                expected="qc_compliance.passed == True (fail-closed if vLLM unavailable/SM120)",
                observed=f"qc={qc_ok}, n_both={d.get('calibration_summary', {}).get('n_both_collected')}",
                source=_rel(v_fp, r),
            )

        # Check any E1 exactness records
        for e1_fp in sorted(r.rglob("e1_records.jsonl")):
            rows = _load_jsonl(e1_fp)
            ok = len(rows) > 0 and all(bool(x.get("passed")) for x in rows)
            self.add(
                f"REP-E1-{e1_fp.parent.name}",
                "Reproduced Exactness",
                passed=ok,
                expected="All E1 exactness records passed==True",
                observed=f"{sum(1 for x in rows if x.get('passed'))}/{len(rows)} passed",
                source=_rel(e1_fp, r),
            )

        # Check any M5 roofline records for n_spills == 0
        for m5_fp in sorted(r.rglob("m5_roofline_records.jsonl")):
            rows = [x for x in _load_jsonl(m5_fp) if x.get("status") == "ok"]
            max_spills = max((int(x.get("n_spills", 0)) for x in rows), default=0)
            self.add(
                f"REP-M5-{m5_fp.parent.name}",
                "Reproduced Triton Roofline",
                passed=(len(rows) > 0 and max_spills == 0),
                expected=">=1 ok Triton roofline record and n_spills == 0",
                observed=f"ok_rows={len(rows)}, max_spills={max_spills}",
                source=_rel(m5_fp, r),
            )


def _format_markdown(report: Dict[str, Any]) -> str:
    s = report["summary"]
    lines = [
        "# DualPage Artifact Verification Report",
        "",
        f"- **Timestamp (UTC)**: `{report['timestamp_utc']}`",
        f"- **Mode**: `{report['mode']}`",
        f"- **Results Directory**: `{report['results_dir']}`",
        f"- **Overall Verdict**: **`{s['verdict']}`** "
        f"(`{s['passed']} PASS`, `{s['warned']} WARN`, `{s['failed']} FAIL` / `{s['total']}` total checks)",
        "",
        "| Check ID | Category | Status | Expected | Observed | Source |",
        "| :--- | :--- | :---: | :--- | :--- | :--- |",
    ]
    for c in report["checks"]:
        badge = {"PASS": "PASS", "WARN": "WARN", "FAIL": "FAIL"}[c["status"]]
        lines.append(
            f"| `{c['check_id']}` | {c['category']} | **{badge}** | "
            f"{c['expected']} | {c['observed']} | `{c['source']}` |"
        )
    notes = [c for c in report["checks"] if c.get("detail")]
    if notes:
        lines += ["", "## Details & Optional Notes", ""]
        for c in notes:
            lines.append(f"- **`{c['check_id']}` ({c['status']})**: {c['detail']}")
    lines.append("")
    return "\n".join(lines)


def _print_console(report: Dict[str, Any]) -> None:
    s = report["summary"]
    print("=" * 88)
    print(f"DualPage Verification Audit | mode={report['mode']} | dir={report['results_dir']}")
    print("=" * 88)
    for c in report["checks"]:
        print(f"[{c['status']:4s}] {c['check_id']:<20s} | {c['observed']}")
        if c["status"] != "PASS" and c.get("detail"):
            print(f"       -> {c['detail']}")
    print("-" * 88)
    print(
        f"VERDICT: {s['verdict']} "
        f"(PASS={s['passed']}, WARN={s['warned']}, FAIL={s['failed']}, TOTAL={s['total']})"
    )
    print("=" * 88)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify DualPage archived or reproduced experiment results."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Path to archived `results` or a newly reproduced output directory.",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "archived", "reproduced"),
        default="auto",
        help="Verification mode: `archived` checks full Round 1–4 claims; `reproduced` audits any Tier 1/2 output dir.",
    )
    parser.add_argument(
        "--strict-drive",
        action="store_true",
        help="Fail instead of warning if the 2 optional >=1 MB Round 3 A100 files are absent.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Optional path to write structured JSON verification report.",
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=None,
        help="Optional path to write Markdown verification report.",
    )
    args = parser.parse_args(argv)

    results_dir = args.results_dir.resolve()
    if not results_dir.exists():
        print(f"ERROR: results directory does not exist: {results_dir}", file=sys.stderr)
        return 2

    mode = args.mode
    if mode == "auto":
        is_archived = (results_dir / "round4" / "a100").exists() and (results_dir / "round3" / "a100").exists()
        mode = "archived" if is_archived else "reproduced"

    auditor = Auditor(results_dir=results_dir, strict_drive=args.strict_drive)
    if mode == "archived":
        auditor.run_archived_audit()
    else:
        auditor.run_reproduced_audit()

    passed = sum(1 for c in auditor.checks if c.status == "PASS")
    warned = sum(1 for c in auditor.checks if c.status == "WARN")
    failed = sum(1 for c in auditor.checks if c.status == "FAIL")
    verdict = "PASS" if failed == 0 else "FAIL"

    report: Dict[str, Any] = {
        "schema_version": "dualpage_verify_v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "results_dir": str(results_dir),
        "summary": {
            "verdict": verdict,
            "total": len(auditor.checks),
            "passed": passed,
            "warned": warned,
            "failed": failed,
        },
        "checks": [asdict(c) for c in auditor.checks],
    }

    _print_console(report)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote JSON report: {args.out_json}")

    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(_format_markdown(report), encoding="utf-8")
        print(f"Wrote Markdown report: {args.out_md}")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
