"""Orchestrated runner for DualPage experiment suites.

Suites are time-budgeted (< 540s per Colab batch) and save complete JSONL records
and summary tables after every batch:
- `cpu_smoke`: fast end-to-end verification on CPU
- `l4_gate`: full L4 22 GB verification gate (E1 + E2 l4_gate + E3 + E4 + CUDA Graph audit)
- `big_gpu_b1`: A100/G4 Batch 1 (E1 full real Qwen3-4B-64K + E4 full 4B/36L/14B kernel & graph audit)
- `big_gpu_b2`: A100/G4 Batch 2 (E2 full serving sweep up to B=128, C in {128, 1024} & T* crossover)
- `big_gpu_extended`: A100/G4 Batch 3 (E3 phase-skew/fork/rollback/promotion + E2 36L/14B scaling)
- `big_gpu_e5_ruler`: A100/G4 Batch 4 (E5.1 real Qwen3-4B multi-length 2K-32K 4-depth RULER NIAH)
- `big_gpu_e5_e2e`: A100/G4 Batch 5 (E5.2 true full-36-layer Qwen3-4B concurrent serving throughput & VRAM)
- `m1_cpu_smoke`..`m5_cpu_smoke`, `r2_cpu_smoke`: Round 2 CPU synthetic smoke tests
- `r2_l4_w1`..`r2_l4_w5`: Round 2 L4 22GB waves (time-budgeted with `--resume`)
- `r2_g4_w1`..`r2_g4_w5`: Round 2 G4 95GB marathon waves
- `r2_a100_w1`..`r2_a100_w3`: Round 2 A100 control waves
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))
from common import collect_run_metadata, ensure_dir, write_json  # noqa: E402


ALL_SUITES = (
    "cpu_smoke",
    "l4_gate",
    "big_gpu_b1",
    "big_gpu_b2",
    "big_gpu_extended",
    "big_gpu_e5_ruler",
    "big_gpu_e5_e2e",
    "m1_cpu_smoke",
    "m2_cpu_smoke",
    "m3_cpu_smoke",
    "m4_cpu_smoke",
    "m5_cpu_smoke",
    "r2_cpu_smoke",
    "r2_l4_w1",
    "r2_l4_w2",
    "r2_l4_w3",
    "r2_l4_w4",
    "r2_l4_w5",
    "r2_g4_w1",
    "r2_g4_w2",
    "r2_g4_w3",
    "r2_g4_w4",
    "r2_g4_w5",
    "r2_a100_w1",
    "r2_a100_w2",
    "r2_a100_w3",
)


def _run_step(name: str, cmd: List[str], cwd: Path) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print(f"\n=== [DualPage:{name}] Running: {' '.join(cmd)} ===", flush=True)
    proc = subprocess.run(cmd, cwd=str(cwd), check=False)
    elapsed_s = round(time.perf_counter() - t0, 2)
    status = "ok" if proc.returncode == 0 else "failed"
    print(f"=== [DualPage:{name}] status={status} rc={proc.returncode} elapsed={elapsed_s}s ===", flush=True)
    return {
        "step": name,
        "cmd": cmd,
        "returncode": proc.returncode,
        "status": status,
        "elapsed_s": elapsed_s,
    }


def _suite_commands(
    suite: str,
    out_root: Path,
    model_name: str,
    use_real_model: bool,
    device: str,
    max_batch_seconds: float,
    resume: bool,
) -> List[tuple[str, List[str]]]:
    py = sys.executable
    e1 = str(EXP_DIR / "run_e1_exactness.py")
    e2 = str(EXP_DIR / "run_e2_serving_sweep.py")
    e3 = str(EXP_DIR / "run_e3_skew_rollback.py")
    e4 = str(EXP_DIR / "run_e4_kernel_audit.py")
    e5 = str(EXP_DIR / "run_e5_e2e_serving.py")
    m1 = str(EXP_DIR / "run_m1_benchmarks.py")
    m2 = str(EXP_DIR / "run_m2_subpage_and_select_ttt.py")
    m3 = str(EXP_DIR / "run_m3_continuous_serving.py")
    m4 = str(EXP_DIR / "run_m4_multimodel_and_upstream_pllm.py")
    m5 = str(EXP_DIR / "run_m5_arch_roofline_and_ablations.py")

    r2_common: List[str] = ["--device", device]
    if max_batch_seconds > 0:
        r2_common += ["--max-batch-seconds", str(max_batch_seconds)]
    r2_common.append("--resume" if resume else "--no-resume")
    if not use_real_model:
        r2_common.append("--synthetic")

    if suite == "cpu_smoke":
        return [
            ("E1_smoke", [py, e1, "--out-dir", str(out_root / "e1"), "--synthetic", "--prompt-len", "32", "--gen-tokens", "16", "--chunk-size", "8", "--device", "cpu"]),
            ("E2_smoke", [py, e2, "--out-dir", str(out_root / "e2"), "--preset", "cpu_smoke", "--warmup", "1", "--iters", "3", "--device", "cpu"]),
            ("E3_smoke", [py, e3, "--out-dir", str(out_root / "e3"), "--preset", "cpu_smoke", "--device", "cpu"]),
            ("E4_smoke", [py, e4, "--out-dir", str(out_root / "e4"), "--preset", "cpu_smoke", "--warmup", "1", "--iters", "3", "--device", "cpu"]),
            ("E5_smoke", [py, e5, "--out-dir", str(out_root / "e5"), "--mode", "both", "--synthetic", "--gen-tokens", "8", "--device", "cpu"]),
        ]

    if suite == "l4_gate":
        e1_cmd = [py, e1, "--out-dir", str(out_root / "e1"), "--device", device]
        if use_real_model:
            e1_cmd += ["--model", model_name, "--prompt-len", "512", "--gen-tokens", "32", "--chunk-size", "128"]
        else:
            e1_cmd += ["--synthetic", "--prompt-len", "128", "--gen-tokens", "32", "--chunk-size", "16"]
        return [
            ("E1_l4_gate", e1_cmd),
            ("E4_l4_gate", [py, e4, "--out-dir", str(out_root / "e4"), "--preset", "l4_gate", "--warmup", "5", "--iters", "25", "--device", device]),
            ("E3_l4_gate", [py, e3, "--out-dir", str(out_root / "e3"), "--preset", "l4_gate", "--device", device]),
            ("E2_l4_gate", [py, e2, "--out-dir", str(out_root / "e2"), "--preset", "l4_gate", "--warmup", "5", "--iters", "15", "--device", device]),
        ]

    if suite == "big_gpu_b1":
        e1_cmd = [py, e1, "--out-dir", str(out_root / "e1"), "--device", device]
        if use_real_model:
            e1_cmd += ["--model", model_name, "--prompt-len", "2048", "--gen-tokens", "48", "--chunk-size", "1024"]
        else:
            e1_cmd += ["--synthetic", "--prompt-len", "128", "--gen-tokens", "32", "--chunk-size", "16"]
        return [
            ("E1_big_gpu", e1_cmd),
            ("E4_big_gpu", [py, e4, "--out-dir", str(out_root / "e4"), "--preset", "big_gpu", "--warmup", "10", "--iters", "40", "--device", device]),
        ]

    if suite == "big_gpu_b2":
        return [
            ("E2_big_gpu", [py, e2, "--out-dir", str(out_root / "e2"), "--preset", "big_gpu", "--warmup", "5", "--iters", "20", "--device", device]),
        ]

    if suite == "big_gpu_extended":
        return [
            ("E3_big_gpu", [py, e3, "--out-dir", str(out_root / "e3"), "--preset", "big_gpu", "--device", device]),
            ("E2_big_gpu_scaling", [py, e2, "--out-dir", str(out_root / "e2_scaling"), "--preset", "big_gpu_scaling", "--warmup", "5", "--iters", "20", "--device", device]),
        ]

    if suite == "big_gpu_e5_ruler":
        cmd = [py, e5, "--out-dir", str(out_root / "e5_ruler"), "--mode", "ruler", "--device", device]
        if use_real_model:
            cmd += ["--model", model_name, "--gen-tokens", "24"]
        else:
            cmd += ["--synthetic", "--gen-tokens", "8"]
        return [("E5_1_ruler", cmd)]

    if suite == "big_gpu_e5_e2e":
        cmd = [py, e5, "--out-dir", str(out_root / "e5_e2e"), "--mode", "e2e_serving", "--device", device]
        if use_real_model:
            cmd += ["--model", model_name, "--shared-prefix-len", "4096", "--warmup", "3", "--iters", "15"]
        else:
            cmd += ["--synthetic", "--warmup", "1", "--iters", "3"]
        return [("E5_2_e2e_serving", cmd)]

    # ---------------- Round 2 CPU smoke suites ----------------
    if suite == "m1_cpu_smoke":
        return [("M1_smoke", [py, m1, "--mode", "all", "--preset", "cpu_smoke", "--synthetic", "--gen-tokens", "6", "--out-dir", str(out_root / "m1"), "--device", "cpu"])]
    if suite == "m2_cpu_smoke":
        return [("M2_smoke", [py, m2, "--mode", "both", "--preset", "cpu_smoke", "--synthetic", "--gen-tokens", "6", "--out-dir", str(out_root / "m2"), "--device", "cpu"])]
    if suite == "m3_cpu_smoke":
        return [("M3_smoke", [py, m3, "--workload", "all", "--preset", "cpu_smoke", "--synthetic", "--out-dir", str(out_root / "m3"), "--device", "cpu"])]
    if suite == "m4_cpu_smoke":
        return [("M4_smoke", [py, m4, "--mode", "all", "--preset", "cpu_smoke", "--synthetic", "--out-dir", str(out_root / "m4"), "--device", "cpu"])]
    if suite == "m5_cpu_smoke":
        return [("M5_smoke", [py, m5, "--mode", "all", "--preset", "cpu_smoke", "--synthetic", "--out-dir", str(out_root / "m5"), "--device", "cpu"])]
    if suite == "r2_cpu_smoke":
        return [
            ("M1_smoke", [py, m1, "--mode", "all", "--preset", "cpu_smoke", "--synthetic", "--gen-tokens", "6", "--out-dir", str(out_root / "m1"), "--device", "cpu"]),
            ("M2_smoke", [py, m2, "--mode", "both", "--preset", "cpu_smoke", "--synthetic", "--gen-tokens", "6", "--out-dir", str(out_root / "m2"), "--device", "cpu"]),
            ("M3_smoke", [py, m3, "--workload", "all", "--preset", "cpu_smoke", "--synthetic", "--out-dir", str(out_root / "m3"), "--device", "cpu"]),
            ("M4_smoke", [py, m4, "--mode", "all", "--preset", "cpu_smoke", "--synthetic", "--out-dir", str(out_root / "m4"), "--device", "cpu"]),
            ("M5_smoke", [py, m5, "--mode", "all", "--preset", "cpu_smoke", "--synthetic", "--out-dir", str(out_root / "m5"), "--device", "cpu"]),
        ]

    # ---------------- Round 2 L4 waves ----------------
    if suite == "r2_l4_w1":
        return [
            ("M1_l4_logit", [py, m1, "--mode", "logit_audit", "--model-kind", "qwen3_ttt", "--preset", "l4_pilot", "--wave", "w1", "--out-dir", str(out_root / "m1"), *r2_common]),
            ("M1_l4_t2", [py, m1, "--mode", "t2_antiswamp", "--model-kind", "qwen3_ttt", "--preset", "l4_pilot", "--wave", "w1", "--out-dir", str(out_root / "m1"), *r2_common]),
            ("M1_l4_ruler_hard", [py, m1, "--mode", "ruler13", "--model-kind", "qwen3_ttt", "--preset", "l4_pilot", "--wave", "w1", "--out-dir", str(out_root / "m1"), *r2_common]),
        ]
    if suite == "r2_l4_w2":
        return [
            ("M1_l4_post_fork", [py, m1, "--mode", "post_fork_qa", "--model-kind", "qwen3_ttt", "--preset", "l4_pilot", "--wave", "w2", "--out-dir", str(out_root / "m1"), *r2_common]),
            ("M1_l4_ppl", [py, m1, "--mode", "longbench_or_ppl", "--model-kind", "qwen3_ttt", "--preset", "l4_pilot", "--wave", "w2", "--out-dir", str(out_root / "m1"), *r2_common]),
            ("M1_l4_select_ruler", [py, m1, "--mode", "ruler13", "--model-kind", "qwen3_select_ttt", "--preset", "l4_pilot", "--wave", "w2", "--out-dir", str(out_root / "m1_select"), *r2_common]),
        ]
    if suite == "r2_l4_w3":
        return [
            ("M2_l4_subpage", [py, m2, "--mode", "subpage_kv", "--preset", "l4_pilot", "--wave", "w3", "--out-dir", str(out_root / "m2"), *r2_common]),
            ("M2_l4_select", [py, m2, "--mode", "select_ttt_pareto", "--preset", "l4_pilot", "--wave", "w3", "--out-dir", str(out_root / "m2"), *r2_common]),
        ]
    if suite == "r2_l4_w4":
        return [
            ("M3_l4_graph", [py, m3, "--workload", "graph_audit", "--preset", "l4_pilot", "--wave", "w4", "--out-dir", str(out_root / "m3"), *r2_common]),
            ("M3_l4_w1", [py, m3, "--workload", "w1_fork_chunks", "--preset", "l4_pilot", "--wave", "w4", "--out-dir", str(out_root / "m3"), *r2_common]),
            ("M3_l4_w3", [py, m3, "--workload", "w3_tree_bo16", "--preset", "l4_pilot", "--wave", "w4", "--out-dir", str(out_root / "m3"), *r2_common]),
            ("M3_l4_w4", [py, m3, "--workload", "w4_settlement_rollback", "--preset", "l4_pilot", "--wave", "w4", "--out-dir", str(out_root / "m3"), *r2_common]),
        ]
    if suite == "r2_l4_w5":
        return [
            ("M4_l4_llama", [py, m4, "--mode", "llama8b_e2e", "--preset", "l4_pilot", "--wave", "w5", "--out-dir", str(out_root / "m4"), *r2_common]),
            ("M4_l4_pllm", [py, m4, "--mode", "upstream_pllm", "--preset", "l4_pilot", "--wave", "w5", "--out-dir", str(out_root / "m4"), *r2_common]),
            ("M5_l4_all", [py, m5, "--mode", "all", "--preset", "l4_pilot", "--wave", "w5", "--out-dir", str(out_root / "m5"), *r2_common]),
        ]

    # ---------------- Round 2 G4 marathon waves ----------------
    if suite == "r2_g4_w1":
        return [
            ("M1_g4_qwen3_all", [py, m1, "--mode", "all", "--model-kind", "qwen3_ttt", "--preset", "g4_marathon", "--wave", "w1", "--out-dir", str(out_root / "m1"), *r2_common]),
        ]
    if suite == "r2_g4_w2":
        return [
            ("M1_g4_baseline", [py, m1, "--mode", "ruler13", "--model-kind", "qwen3_baseline", "--preset", "g4_marathon", "--wave", "w2", "--out-dir", str(out_root / "m1_baseline"), *r2_common]),
            ("M1_g4_select", [py, m1, "--mode", "ruler13", "--model-kind", "qwen3_select_ttt", "--preset", "g4_marathon", "--wave", "w2", "--out-dir", str(out_root / "m1_select"), *r2_common]),
            ("M1_g4_llama", [py, m1, "--mode", "ruler13", "--model-kind", "llama3_ttt_ntp", "--preset", "g4_marathon", "--wave", "w2", "--out-dir", str(out_root / "m1_llama"), *r2_common]),
        ]
    if suite == "r2_g4_w3":
        return [
            ("M2_g4_both", [py, m2, "--mode", "both", "--preset", "g4_marathon", "--wave", "w3", "--out-dir", str(out_root / "m2"), *r2_common]),
        ]
    if suite == "r2_g4_w4":
        return [
            ("M3_g4_all", [py, m3, "--workload", "all", "--preset", "g4_marathon", "--wave", "w4", "--out-dir", str(out_root / "m3"), *r2_common]),
        ]
    if suite == "r2_g4_w5":
        return [
            ("M4_g4_llama", [py, m4, "--mode", "llama8b_e2e", "--preset", "g4_marathon", "--wave", "w5", "--out-dir", str(out_root / "m4"), *r2_common]),
            ("M4_g4_qwen14b", [py, m4, "--mode", "qwen14b_e2e", "--preset", "g4_marathon", "--wave", "w5", "--out-dir", str(out_root / "m4"), *r2_common]),
            ("M4_g4_pllm", [py, m4, "--mode", "upstream_pllm", "--preset", "g4_marathon", "--wave", "w5", "--out-dir", str(out_root / "m4"), *r2_common]),
            ("M5_g4_all", [py, m5, "--mode", "all", "--preset", "g4_marathon", "--wave", "w5", "--out-dir", str(out_root / "m5"), *r2_common]),
        ]

    # ---------------- Round 2 A100 control waves ----------------
    if suite == "r2_a100_w1":
        return [
            ("M1_a100_logit", [py, m1, "--mode", "logit_audit", "--model-kind", "qwen3_ttt", "--preset", "a100_control", "--wave", "w1", "--out-dir", str(out_root / "m1"), *r2_common]),
            ("M1_a100_ruler", [py, m1, "--mode", "ruler13", "--model-kind", "qwen3_ttt", "--preset", "a100_control", "--wave", "w1", "--out-dir", str(out_root / "m1"), *r2_common]),
            ("M2_a100_subpage", [py, m2, "--mode", "subpage_kv", "--preset", "a100_control", "--wave", "w1", "--out-dir", str(out_root / "m2"), *r2_common]),
        ]
    if suite == "r2_a100_w2":
        return [
            ("M2_a100_select", [py, m2, "--mode", "select_ttt_pareto", "--preset", "a100_control", "--wave", "w2", "--out-dir", str(out_root / "m2"), *r2_common]),
            ("M3_a100_all", [py, m3, "--workload", "all", "--preset", "a100_control", "--wave", "w2", "--out-dir", str(out_root / "m3"), *r2_common]),
        ]
    if suite == "r2_a100_w3":
        return [
            ("M4_a100_llama", [py, m4, "--mode", "llama8b_e2e", "--preset", "a100_control", "--wave", "w3", "--out-dir", str(out_root / "m4"), *r2_common]),
            ("M5_a100_all", [py, m5, "--mode", "all", "--preset", "a100_control", "--wave", "w3", "--out-dir", str(out_root / "m5"), *r2_common]),
        ]

    raise ValueError(f"Unknown suite {suite!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description="DualPage Orchestrated Experiment Runner")
    parser.add_argument("--suite", type=str, default="cpu_smoke", choices=ALL_SUITES)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--model", type=str, default="zhongweixie/inplace-ttt-qwen3-4b-64k-ttt")
    parser.add_argument("--no-real-model", action="store_true", help="Skip downloading real HF checkpoint")
    parser.add_argument("--max-batch-seconds", "--wall-budget-s", dest="max_batch_seconds", type=float, default=480.0)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out_root = Path(args.out_dir) if args.out_dir else (EXP_DIR.parent / "results" / args.suite)
    ensure_dir(out_root)

    is_smoke = args.suite.endswith("cpu_smoke")
    steps = _suite_commands(
        suite=args.suite,
        out_root=out_root,
        model_name=args.model,
        use_real_model=(not args.no_real_model and not is_smoke),
        device="cpu" if is_smoke else args.device,
        max_batch_seconds=0.0 if is_smoke else args.max_batch_seconds,
        resume=args.resume,
    )

    t_suite = time.perf_counter()
    results: List[Dict[str, Any]] = []
    for name, cmd in steps:
        res = _run_step(name, cmd, cwd=EXP_DIR.parent)
        results.append(res)
        # Persist incremental suite status after EVERY step
        write_json(
            out_root / "suite_summary.json",
            {
                "suite": args.suite,
                "meta": collect_run_metadata({"args": vars(args)}),
                "elapsed_total_s": round(time.perf_counter() - t_suite, 2),
                "all_ok": all(r["status"] == "ok" for r in results),
                "steps": results,
            },
        )
        if res["status"] != "ok":
            sys.exit(res["returncode"])

    print(f"\n[DualPage:{args.suite}] ALL STEPS PASSED in {round(time.perf_counter() - t_suite, 2)}s -> {out_root}")


if __name__ == "__main__":
    main()

