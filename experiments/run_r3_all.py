"""DualPage Round 3 wave orchestrator.

Supports resumable, time-budgeted execution and deterministic JSON `--dry-run`
plans across all Round 3 waves:
  - `l4_gate`: M5 Triton smoke, M3 w5 fix check, M1 Llama-8B ridge 8K, pLLM smoke
  - `l4_select_stop`: Hard-Sparse Select-TTT scout on L4 + stop-loss decision JSON
  - `w0`: Environment check, HF cache warmup, kernel smoke (0 spills), pLLM venv
  - `w1`: Full M5 sweeps + live pLLM v0.6.0 head-to-head
  - `w2`: M3 w1-w5 all baselines (+ graph/rollback audits) + online traces
  - `w3`: Hard-Sparse Select-TTT main run (or shrunk falsification under --select-stoploss)
  - `w4`: Llama-8B-NHS closed-form ridge quality + llama8b_e2e + decay_ttt_lact
  - `w5`: P2 four tails (36L T2, PG-19 8K-64K, Qwen3-4B RULER-13 48K/64K, qwen14b_e2e)
  - `w6`: Optional deepening (2000-req traces, Select-TTT n=300, AD smoke)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from common import collect_run_metadata, ensure_dir, write_json  # noqa: E402
from r2_utils import WallBudget, parse_str_list  # noqa: E402
from run_m1_benchmarks import ALL_RULER13_TASKS, _compute_ruler_paired_stats  # noqa: E402


ALL_WAVES: Tuple[str, ...] = (
    "l4_gate",
    "l4_select_stop",
    "w0",
    "w1",
    "w2",
    "w3",
    "w4",
    "w5",
    "w6",
)

ALL_PROFILES: Tuple[str, ...] = ("l4", "h100", "a100", "cpu_smoke")

DEFAULT_QWEN4B_MODEL = "zhongweixie/inplace-ttt-qwen3-4b-64k-ttt"
DEFAULT_LLAMA_MODEL = "YoungXuan/Llama-3.1-8B-NHS"
DEFAULT_QWEN14B_MODEL = "Qwen/Qwen3-14B"


def _m1_preset(profile: str) -> str:
    return {
        "cpu_smoke": "cpu_smoke",
        "l4": "l4_pilot",
        "a100": "a100_control",
        "h100": "h100_marathon",
    }[profile]


def _m3_preset(profile: str) -> str:
    return {
        "cpu_smoke": "cpu_smoke",
        "l4": "l4_gate",
        "a100": "a100_control",
        "h100": "h100_marathon",
    }[profile]


def _m4_preset(profile: str) -> str:
    return {
        "cpu_smoke": "cpu_smoke",
        "l4": "l4_pilot",
        "a100": "a100_control",
        "h100": "h100_marathon",
    }[profile]


def _m5_preset(profile: str) -> str:
    return {
        "cpu_smoke": "cpu_smoke",
        "l4": "l4_pilot",
        "a100": "a100_control",
        "h100": "g4_marathon",
    }[profile]


def _trace_preset(profile: str) -> str:
    return _m3_preset(profile)


def _pllm_preset(profile: str) -> str:
    return _m3_preset(profile)


def _common_args(
    *,
    device: str,
    max_batch_seconds: float,
    resume: bool,
    synthetic: bool,
    seed: int,
) -> List[str]:
    out: List[str] = ["--device", device, "--seed", str(seed)]
    if max_batch_seconds > 0:
        out += ["--max-batch-seconds", str(max_batch_seconds)]
    out.append("--resume" if resume else "--no-resume")
    if synthetic:
        out.append("--synthetic")
    return out


def evaluate_select_stoploss(
    rec_path: Path,
    decision_path: Path,
    *,
    primary_len: Optional[int] = None,
    drop_threshold_pp: float = 3.0,
    n_boot: int = 10000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Evaluate L4 Select-TTT hard-sparse scout records and write stop-loss decision JSON.

    Rule: if ALL hard-sparse `top_k` arms drop `> 3.0 pp` below `max(soft_select, static)`
    at the primary length (32768 when present, else max available length), set
    `SELECT_TTT_STOPLOSS = True`.
    """
    rows: List[Dict[str, Any]] = []
    if rec_path.exists():
        with open(rec_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if (
                    row.get("status") == "ok"
                    and row.get("model_kind") == "qwen3_select_ttt"
                    and row.get("mode", "ruler13") == "ruler13"
                ):
                    rows.append(row)

    avail_lens = sorted({int(r["prompt_len"]) for r in rows})
    hard_avail_lens = sorted(
        {
            int(r["prompt_len"])
            for r in rows
            if str(r.get("variant", "")) != "static"
            and (r.get("select_top_k") is not None or r.get("select_hard_threshold") is not None)
        }
    )
    requested_primary = None if primary_len is None else int(primary_len)
    fallback_reason: Optional[str] = None
    if requested_primary is None:
        if 32768 in hard_avail_lens:
            resolved_primary = 32768
        elif hard_avail_lens:
            resolved_primary = hard_avail_lens[-1]
        elif 32768 in avail_lens:
            resolved_primary = 32768
        else:
            resolved_primary = avail_lens[-1] if avail_lens else 32768
    elif requested_primary in hard_avail_lens or not hard_avail_lens:
        resolved_primary = requested_primary
    else:
        resolved_primary = hard_avail_lens[-1]
        fallback_reason = (
            f"requested primary_len={requested_primary} has 0 ok hard-sparse rows "
            f"(e.g. VRAM OOM); fell back to largest complete hard-sparse length={resolved_primary}"
        )

    prim_rows = [r for r in rows if int(r["prompt_len"]) == resolved_primary]
    by_var: Dict[str, List[Dict[str, Any]]] = {}
    for r in prim_rows:
        by_var.setdefault(str(r["variant"]), []).append(r)

    arms: Dict[str, Dict[str, Any]] = {}
    soft_candidates: List[Tuple[int, str]] = []
    hard_arm_names: List[str] = []
    for var, v_rows in sorted(by_var.items()):
        n = len(v_rows)
        mean_acc = sum(float(r["accuracy"]) for r in v_rows) / max(1, n)
        mean_skip = sum(float(r.get("skip_ratio", 0.0)) for r in v_rows) / max(1, n)
        sample_tk = v_rows[0].get("select_top_k")
        sample_tau = v_rows[0].get("select_tau")
        sample_thr = v_rows[0].get("select_hard_threshold")
        arms[var] = {
            "n": n,
            "mean_acc": round(mean_acc, 6),
            "mean_acc_pct": round(mean_acc * 100.0, 3),
            "mean_skip_ratio": round(mean_skip, 6),
            "select_top_k": sample_tk,
            "select_tau": sample_tau,
            "select_hard_threshold": sample_thr,
        }
        if var == "static":
            continue
        if sample_tk is not None or sample_thr is not None:
            hard_arm_names.append(var)
        else:
            prio = 0 if "tau2.0" in var else 1
            soft_candidates.append((prio, var))

    soft_arm = sorted(soft_candidates)[0][1] if soft_candidates else None
    static_arm = "static" if "static" in arms else None

    ref_pool: List[Tuple[str, float]] = []
    if soft_arm is not None:
        ref_pool.append((soft_arm, float(arms[soft_arm]["mean_acc"])))
    if static_arm is not None:
        ref_pool.append((static_arm, float(arms[static_arm]["mean_acc"])))

    if ref_pool:
        ref_name, ref_acc = max(ref_pool, key=lambda kv: kv[1])
    else:
        ref_name, ref_acc = None, 0.0

    hard_eval: Dict[str, Dict[str, Any]] = {}
    for var in sorted(hard_arm_names):
        acc = float(arms[var]["mean_acc"])
        drop_pp = (ref_acc - acc) * 100.0
        hard_eval[var] = {
            **arms[var],
            "drop_vs_ref_pp": round(drop_pp, 3),
            "exceeds_stoploss_drop": bool(drop_pp > float(drop_threshold_pp)),
        }

    stoploss = bool(hard_eval) and all(v["exceeds_stoploss_drop"] for v in hard_eval.values())

    recommended_top_k: Optional[int] = None
    recommended_arm: Optional[str] = None
    if hard_eval:
        survivors = [
            (var, info) for var, info in hard_eval.items() if not info["exceeds_stoploss_drop"]
        ]
        pool = survivors if survivors else list(hard_eval.items())
        best_var, best_info = max(
            pool,
            key=lambda kv: (
                float(kv[1]["mean_acc"]),
                float(kv[1]["mean_skip_ratio"]),
                -(int(kv[1]["select_top_k"]) if kv[1]["select_top_k"] is not None else 10**9),
            ),
        )
        recommended_arm = best_var
        if best_info["select_top_k"] is not None:
            recommended_top_k = int(best_info["select_top_k"])

    paired_stats = _compute_ruler_paired_stats(
        rec_path, "qwen3_select_ttt", n_boot=n_boot, seed=seed
    )
    decision: Dict[str, Any] = {
        "records_path": str(rec_path),
        "primary_len": resolved_primary,
        "requested_primary_len": requested_primary,
        "primary_len_fallback_reason": fallback_reason,
        "available_lengths": avail_lens,
        "hard_sparse_available_lengths": hard_avail_lens,
        "drop_threshold_pp": float(drop_threshold_pp),
        "static_arm": static_arm,
        "soft_select_arm": soft_arm,
        "reference_arm": ref_name,
        "reference_acc_pct": round(ref_acc * 100.0, 3),
        "arms": arms,
        "hard_sparse_eval": hard_eval,
        "SELECT_TTT_STOPLOSS": stoploss,
        "recommended_arm": recommended_arm,
        "recommended_top_k": recommended_top_k,
        "recommended_tau": 2.0,
        "paired_stats_primary": paired_stats.get("by_prompt_len", {}).get(str(resolved_primary), {}),
    }
    write_json(decision_path, decision)
    return decision


def _step(
    name: str,
    cmd: List[str],
    description: str,
    output_dir: Optional[Path] = None,
    *,
    kind: str = "subprocess",
    internal_action: Optional[str] = None,
    internal_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "name": name,
        "kind": kind,
        "cmd": cmd,
        "cwd": str(EXP_DIR.parent),
        "description": description,
        "output_dir": str(output_dir) if output_dir is not None else None,
        "internal_action": internal_action,
        "internal_kwargs": internal_kwargs or {},
    }


def build_wave_plan(args: argparse.Namespace) -> List[Dict[str, Any]]:
    """Construct the exact ordered step plan for a Round 3 wave and GPU profile."""
    py = sys.executable
    wave = args.wave
    profile = args.gpu_profile
    synthetic = bool(args.synthetic or profile == "cpu_smoke")
    device = "cpu" if profile == "cpu_smoke" else args.device
    max_s = 0.0 if synthetic else float(args.max_batch_seconds)
    out_root = Path(args.out_root) if args.out_root else (EXP_DIR.parent / "results" / "round3" / profile)
    resume = bool(args.resume)
    seed = int(args.seed)

    m1 = str(EXP_DIR / "run_m1_benchmarks.py")
    m3 = str(EXP_DIR / "run_m3_continuous_serving.py")
    m4 = str(EXP_DIR / "run_m4_multimodel_and_upstream_pllm.py")
    m5 = str(EXP_DIR / "run_m5_arch_roofline_and_ablations.py")
    traces = str(EXP_DIR / "r3_online_traces.py")
    pllm_h2h = str(EXP_DIR / "r3_pllm_head2head.py")

    common_m = _common_args(device=device, max_batch_seconds=max_s, resume=resume, synthetic=synthetic, seed=seed)
    # M4/M5 don't necessarily accept --seed; keep their shared args safe.
    common_m45: List[str] = ["--device", device]
    if max_s > 0:
        common_m45 += ["--max-batch-seconds", str(max_s)]
    common_m45.append("--resume" if resume else "--no-resume")
    if synthetic:
        common_m45.append("--synthetic")

    m1_p = _m1_preset(profile)
    m3_p = _m3_preset(profile)
    m4_p = _m4_preset(profile)
    m5_p = _m5_preset(profile)
    tr_p = _trace_preset(profile)
    pl_p = _pllm_preset(profile)

    steps: List[Dict[str, Any]] = []

    if wave == "l4_gate":
        m5_out = out_root / "l4_gate" / "m5_smoke"
        for mode_name in ("hard_sparse_speedup", "decay_ttt_lact", "crossover_model"):
            steps.append(
                _step(
                    f"m5_{mode_name}_smoke",
                    [
                        py, m5,
                        "--mode", mode_name,
                        "--preset", "cpu_smoke" if synthetic else "l4_pilot",
                        "--warmup", "1" if synthetic else "3",
                        "--iters", "3" if synthetic else "10",
                        "--out-dir", str(m5_out),
                        *common_m45,
                    ],
                    f"M5 Round 3 smoke: {mode_name}",
                    m5_out,
                )
            )
        m3_out = out_root / "l4_gate" / "m3_w5"
        steps.append(
            _step(
                "m3_w5_fix_check",
                [
                    py, m3,
                    "--workload", "w5_hetero_mixed",
                    "--preset", m3_p,
                    "--model", args.qwen4b_model,
                    "--auto-promote-shared-prefix",
                    "--chunked-suffix-tokens", "16" if synthetic else "512",
                    "--async-promotion",
                    "--out-dir", str(m3_out),
                    *common_m,
                ],
                "M3 w5_hetero_mixed warmup + async-promotion + chunked-prefill check",
                m3_out,
            )
        )
        m1_out = out_root / "l4_gate" / "m1_llama_ridge"
        ppl_len = "64" if synthetic else "8192"
        steps.append(
            _step(
                "m1_llama_ridge_8k",
                [
                    py, m1,
                    "--mode", "longbench_or_ppl",
                    "--model-kind", "llama3_ttt_ntp",
                    "--model", args.llama_model,
                    "--llama-ridge-patch",
                    "--preset", m1_p,
                    "--ppl-lengths", ppl_len,
                    "--max-docs", "1" if synthetic else "2",
                    "--out-dir", str(m1_out),
                    *common_m,
                ],
                "M1 Llama-3.1-8B-NHS closed-form ridge PG-19 8K gate",
                m1_out,
            )
        )
        pl_out = out_root / "l4_gate" / "r3_pllm"
        if not synthetic:
            steps.append(
                _step(
                    "m4_pllm_install",
                    [
                        py, m4,
                        "--mode", "upstream_pllm",
                        "--install-upstream",
                        "--qwen4b-model", args.qwen4b_model,
                        "--pllm-venv", args.pllm_venv,
                        "--pllm-repo-dir", args.pllm_repo_dir,
                        "--pllm-extra", args.pllm_extra,
                        "--preset", m4_p,
                        "--prompt-len", "4096",
                        "--batches", "1",
                        "--out-dir", str(out_root / "l4_gate" / "m4_pllm_install"),
                        *common_m45,
                    ],
                    "Install/verify isolated pLLM v0.6.0 venv",
                    out_root / "l4_gate" / "m4_pllm_install",
                )
            )
        pl_cmd = [
            py, pllm_h2h,
            "--preset", pl_p,
            "--prompt-lens", "64" if synthetic else "4096",
            "--batches", "1,2" if synthetic else "1,2,4",
            "--prompt-mode", "shared_prefix",
            "--pllm-extra", args.pllm_extra,
            "--out-dir", str(pl_out),
        ]
        if synthetic:
            pl_cmd.append("--synthetic")
        steps.append(
            _step(
                "r3_pllm_smoke",
                pl_cmd,
                "R3 live pLLM v0.6.0 B=1,2,4 symmetric shared-prefix smoke head-to-head",
                pl_out,
            )
        )

    elif wave == "l4_select_stop":
        scout_out = out_root / "l4_select_stop" / "m1_select_scout"
        decision_path = Path(args.decision_file) if args.decision_file else (out_root / "l4_select_stop" / "select_ttt_stoploss_decision.json")
        scout_tasks = ",".join(ALL_RULER13_TASKS)
        steps.append(
            _step(
                "m1_select_scout",
                [
                    py, m1,
                    "--mode", "ruler13",
                    "--model-kind", "qwen3_select_ttt",
                    "--model", args.qwen4b_model,
                    "--preset", m1_p,
                    "--variants", "static,dualpage",
                    "--select-tau", "2.0",
                    "--select-top-k", "none,4,8,12",
                    "--select-tasks", scout_tasks,
                    "--lengths", "512,640" if synthetic else "16384,32768",
                    "--samples-per-task", "1" if synthetic else "4",
                    "--gen-tokens", "6" if synthetic else "48",
                    "--bootstrap-n", "200" if synthetic else "10000",
                    "--out-dir", str(scout_out),
                    *common_m,
                ],
                "Hard-Sparse Select-TTT L4 scout (n=4/task, 16K/32K, static/soft/top_k=4,8,12)",
                scout_out,
            )
        )
        steps.append(
            _step(
                "select_stoploss_eval",
                [py, str(Path(__file__).resolve()), "--eval-stoploss-only", "--out-root", str(out_root)],
                "Write select_ttt_stoploss_decision.json (trip if ALL hard top_k drop >3.0pp below max(soft, static) on 32K)",
                decision_path.parent,
                kind="internal",
                internal_action="evaluate_select_stoploss",
                internal_kwargs={
                    "rec_path": str(scout_out / "m1_ruler13_records.jsonl"),
                    "decision_path": str(decision_path),
                    "primary_len": None if synthetic else 32768,
                    "drop_threshold_pp": 3.0,
                    "n_boot": 200 if synthetic else 10000,
                    "seed": seed,
                },
            )
        )

    elif wave == "w0":
        w0_out = out_root / "w0"
        env_code = (
            "import json, shutil, torch; "
            "info={'cuda': torch.cuda.is_available(), 'torch': torch.__version__, "
            "'disk_free_gb': round(shutil.disk_usage('.').free / (1024**3), 2)}; "
            "info['gpu'] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'; "
            "info['sm_count'] = torch.cuda.get_device_properties(0).multi_processor_count if torch.cuda.is_available() else 0; "
            "print(json.dumps(info, indent=2))"
        )
        steps.append(_step("w0_env_check", [py, "-c", env_code], "Environment, GPU, and disk check", w0_out))
        if not synthetic:
            hf_code = (
                "from transformers import AutoConfig, AutoTokenizer; "
                f"models = [{args.qwen4b_model!r}, {args.llama_model!r}]; "
                "[ (AutoConfig.from_pretrained(m), AutoTokenizer.from_pretrained(m), print('cached:', m)) for m in models ]"
            )
            steps.append(_step("w0_hf_cache_warmup", [py, "-c", hf_code], "HF config/tokenizer cache warmup", w0_out))
        steps.append(
            _step(
                "w0_kernel_smoke",
                [
                    py, m5,
                    "--mode", "roofline",
                    "--preset", "cpu_smoke" if synthetic else "l4_pilot",
                    "--warmup", "1" if synthetic else "3",
                    "--iters", "3" if synthetic else "10",
                    "--out-dir", str(w0_out / "kernel_smoke"),
                    *common_m45,
                ],
                "Kernel roofline smoke verifying 0 register spills",
                w0_out / "kernel_smoke",
            )
        )
        if not synthetic:
            steps.append(
                _step(
                    "w0_pllm_venv_setup",
                    [
                        py, m4,
                        "--mode", "upstream_pllm",
                        "--install-upstream",
                        "--qwen4b-model", args.qwen4b_model,
                        "--pllm-venv", args.pllm_venv,
                        "--pllm-repo-dir", args.pllm_repo_dir,
                        "--pllm-extra", args.pllm_extra,
                        "--preset", m4_p,
                        "--prompt-len", "4096",
                        "--batches", "1",
                        "--out-dir", str(w0_out / "pllm_setup"),
                        *common_m45,
                    ],
                    "Isolated pLLM v0.6.0 venv setup & verification",
                    w0_out / "pllm_setup",
                )
            )

    elif wave == "w1":
        m5_out = out_root / "w1" / "m5"
        for mode_name in ("roofline", "t1_vs_t2", "sensitivity", "hard_sparse_speedup", "crossover_model"):
            steps.append(
                _step(
                    f"w1_m5_{mode_name}",
                    [
                        py, m5,
                        "--mode", mode_name,
                        "--preset", m5_p,
                        "--out-dir", str(m5_out),
                        *common_m45,
                    ],
                    f"Full M5 sweep: {mode_name}",
                    m5_out,
                )
            )
        pl_out = out_root / "w1" / "r3_pllm"
        if profile == "h100":
            p_lens, batches = "4096,8192,16384", "1,4,8,16,32,64"
        elif profile == "a100":
            p_lens, batches = "4096,8192", "1,4,8,16"
        elif profile == "l4":
            p_lens, batches = "4096,8192", "1,4,8"
        else:
            p_lens, batches = "64", "1,2"
        pl_cmd = [
            py, pllm_h2h,
            "--preset", pl_p,
            "--prompt-lens", p_lens,
            "--batches", batches,
            "--prompt-mode", "shared_prefix",
            "--pllm-extra", args.pllm_extra,
            "--out-dir", str(pl_out),
        ]
        if synthetic:
            pl_cmd.append("--synthetic")
        steps.append(
            _step(
                "w1_r3_pllm_h2h",
                pl_cmd,
                f"Live pLLM v0.6.0 vs DualPage head-to-head ({profile}: L={p_lens}, B={batches})",
                pl_out,
            )
        )

    elif wave == "w2":
        m3_out = out_root / "w2" / "m3"
        steps.append(
            _step(
                "w2_m3_graph_audit",
                [
                    py, m3,
                    "--workload", "graph_audit",
                    "--preset", m3_p,
                    "--model", args.qwen4b_model,
                    "--out-dir", str(m3_out),
                    *common_m,
                ],
                "M3 CUDA Graph & rollback state exactness audit",
                m3_out,
            )
        )
        steps.append(
            _step(
                "w2_m3_w1_w5",
                [
                    py, m3,
                    "--workload", "all",
                    "--preset", m3_p,
                    "--model", args.qwen4b_model,
                    "--auto-promote-shared-prefix",
                    "--chunked-suffix-tokens", "16" if synthetic else "512",
                    "--async-promotion",
                    "--out-dir", str(m3_out),
                    *common_m,
                ],
                "M3 w1-w5 across all baselines (+ rollback_state_audit & graph_audit)",
                m3_out,
            )
        )
        tr_out = out_root / "w2" / "r3_traces"
        default_reqs = 24 if synthetic else (1000 if profile == "h100" else 500)
        num_reqs = int(args.trace_reqs) if args.trace_reqs is not None else default_reqs
        tr_cmd = [
            py, traces,
            "--preset", tr_p,
            "--model", args.qwen4b_model,
            "--workloads", "trace_sharegpt,trace_burstgpt,trace_code_agent",
            "--num-reqs", str(num_reqs),
            "--arrival-mode", "wall_clock",
            "--max-batch-seconds", str(max_s if max_s > 0 else 440.0),
            "--out-dir", str(tr_out),
        ]
        if synthetic:
            tr_cmd.append("--synthetic")
        steps.append(
            _step(
                "w2_r3_online_traces",
                tr_cmd,
                f"Open-loop wall-clock online traces (ShareGPT/BurstGPT/CodeAgent, num_reqs={num_reqs}, profile={profile})",
                tr_out,
            )
        )

    elif wave == "w3":
        w3_out = out_root / "w3" / "m1_select"
        sel_tau = str(args.selected_tau if args.selected_tau is not None else 2.0)
        if args.selected_top_k is not None:
            k_spec = f"none,{int(args.selected_top_k)}"
        else:
            k_spec = "none,4,8"
        if args.select_stoploss:
            steps.append(
                _step(
                    "w3_select_falsification",
                    [
                        py, m1,
                        "--mode", "ruler13",
                        "--model-kind", "qwen3_select_ttt",
                        "--model", args.qwen4b_model,
                        "--preset", m1_p,
                        "--variants", "static,dualpage",
                        "--select-tau", sel_tau,
                        "--select-top-k", k_spec,
                        "--select-tasks", ",".join(ALL_RULER13_TASKS),
                        "--lengths", "640" if synthetic else "32768",
                        "--samples-per-task", "1" if synthetic else "4",
                        "--gen-tokens", "6" if synthetic else "48",
                        "--bootstrap-n", "200" if synthetic else "10000",
                        "--out-dir", str(w3_out),
                        *common_m,
                    ],
                    "Shrunk ~20-min Select-TTT falsification table (--select-stoploss active)",
                    w3_out,
                )
            )
        else:
            prim_n = int(args.select_samples) if args.select_samples is not None else (1 if synthetic else 16)
            ctrl_n = 1 if synthetic else max(4, prim_n // 2)
            steps.append(
                _step(
                    "w3_select_primary_32k",
                    [
                        py, m1,
                        "--mode", "ruler13",
                        "--model-kind", "qwen3_select_ttt",
                        "--model", args.qwen4b_model,
                        "--preset", m1_p,
                        "--variants", "static,dualpage",
                        "--select-tau", sel_tau,
                        "--select-top-k", k_spec,
                        "--select-tasks", ",".join(ALL_RULER13_TASKS),
                        "--lengths", "640" if synthetic else "32768",
                        "--samples-per-task", str(prim_n),
                        "--gen-tokens", "6" if synthetic else "48",
                        "--bootstrap-n", "200" if synthetic else "10000",
                        "--out-dir", str(w3_out),
                        *common_m,
                    ],
                    f"Hard-Sparse Select-TTT primary 32K (n={prim_n}/task = {prim_n * len(ALL_RULER13_TASKS)}/arm)",
                    w3_out,
                )
            )
            steps.append(
                _step(
                    "w3_select_control_16k",
                    [
                        py, m1,
                        "--mode", "ruler13",
                        "--model-kind", "qwen3_select_ttt",
                        "--model", args.qwen4b_model,
                        "--preset", m1_p,
                        "--variants", "static,dualpage",
                        "--select-tau", sel_tau,
                        "--select-top-k", k_spec,
                        "--select-tasks", ",".join(ALL_RULER13_TASKS),
                        "--lengths", "640" if synthetic else "16384",
                        "--samples-per-task", str(ctrl_n),
                        "--gen-tokens", "6" if synthetic else "48",
                        "--bootstrap-n", "200" if synthetic else "10000",
                        "--out-dir", str(w3_out),
                        *common_m,
                    ],
                    f"Hard-Sparse Select-TTT control 16K (n={ctrl_n}/task = {ctrl_n * len(ALL_RULER13_TASKS)}/arm)",
                    w3_out,
                )
            )

    elif wave == "w4":
        llama_out = out_root / "w4" / "llama_ridge"
        steps.append(
            _step(
                "w4_llama_ridge_ppl",
                [
                    py, m1,
                    "--mode", "longbench_or_ppl",
                    "--model-kind", "llama3_ttt_ntp",
                    "--model", args.llama_model,
                    "--llama-ridge-patch",
                    "--preset", m1_p,
                    "--ppl-lengths", "64" if synthetic else "8192,16384,32768",
                    "--max-docs", "1" if synthetic else "4",
                    "--out-dir", str(llama_out),
                    *common_m,
                ],
                "Llama-3.1-8B-NHS closed-form ridge PG-19 (8K-32K)",
                llama_out,
            )
        )
        steps.append(
            _step(
                "w4_llama_ridge_ruler13",
                [
                    py, m1,
                    "--mode", "ruler13",
                    "--model-kind", "llama3_ttt_ntp",
                    "--model", args.llama_model,
                    "--llama-ridge-patch",
                    "--preset", m1_p,
                    "--lengths", "640" if synthetic else "8192,16384,32768",
                    "--samples-per-task", "1" if synthetic else "4",
                    "--gen-tokens", "6" if synthetic else "48",
                    "--bootstrap-n", "200" if synthetic else "10000",
                    "--out-dir", str(llama_out),
                    *common_m,
                ],
                "Llama-3.1-8B-NHS closed-form ridge RULER-13 (8K-32K)",
                llama_out,
            )
        )
        m4_out = out_root / "w4" / "m4_llama8b"
        steps.append(
            _step(
                "w4_m4_llama8b_e2e",
                [
                    py, m4,
                    "--mode", "llama8b_e2e",
                    "--llama-model", args.llama_model,
                    "--preset", m4_p,
                    "--out-dir", str(m4_out),
                    *common_m45,
                ],
                "Llama-8B tuned Crossover e2e sweep (m4 llama8b_e2e)",
                m4_out,
            )
        )
        m5_out = out_root / "w4" / "m5_decay_lact"
        steps.append(
            _step(
                "w4_m5_decay_ttt_lact",
                [
                    py, m5,
                    "--mode", "decay_ttt_lact",
                    "--preset", m5_p,
                    "--out-dir", str(m5_out),
                    *common_m45,
                ],
                "Second TTT paradigm: Decay-TTT / LaCT chunked exponential decay sweep",
                m5_out,
            )
        )

    elif wave == "w5":
        tails_out = out_root / "w5" / "m1_tails"
        steps.append(
            _step(
                "w5_t2_antiswamp",
                [
                    py, m1,
                    "--mode", "t2_antiswamp",
                    "--model-kind", "qwen3_ttt",
                    "--model", args.qwen4b_model,
                    "--preset", m1_p,
                    "--t2-lengths", "48,96" if synthetic else "4096,8192,16384,32768,65536",
                    "--out-dir", str(tails_out),
                    *common_m,
                ],
                "Full 36L Qwen3-4B Track T2 anti-swamping sweep (4K-64K)",
                tails_out,
            )
        )
        steps.append(
            _step(
                "w5_pg19_ppl",
                [
                    py, m1,
                    "--mode", "longbench_or_ppl",
                    "--model-kind", "qwen3_ttt",
                    "--model", args.qwen4b_model,
                    "--preset", m1_p,
                    "--ppl-lengths", "64,128" if synthetic else "8192,16384,32768,65536",
                    "--max-docs", "1" if synthetic else "4",
                    "--out-dir", str(tails_out),
                    *common_m,
                ],
                "Qwen3-4B PG-19 perplexity sweep (8K-64K)",
                tails_out,
            )
        )
        r_out = out_root / "w5" / "m1_ruler_48k_64k"
        tail_n = int(args.tail_samples_per_task) if args.tail_samples_per_task is not None else (1 if synthetic else 4)
        steps.append(
            _step(
                "w5_ruler13_48k_64k",
                [
                    py, m1,
                    "--mode", "ruler13",
                    "--model-kind", "qwen3_ttt",
                    "--model", args.qwen4b_model,
                    "--preset", "cpu_smoke" if synthetic else "qwen4b_48k_64k",
                    "--lengths", "640" if synthetic else "49152,65536",
                    "--samples-per-task", str(tail_n),
                    "--gen-tokens", "6" if synthetic else "48",
                    "--bootstrap-n", "200" if synthetic else "10000",
                    "--out-dir", str(r_out),
                    *common_m,
                ],
                f"Qwen3-4B RULER-13 48K & 64K all 13 tasks (n={tail_n}/task = {tail_n * 13}/arm)",
                r_out,
            )
        )
        q14_out = out_root / "w5" / "m4_qwen14b"
        steps.append(
            _step(
                "w5_qwen14b_e2e",
                [
                    py, m4,
                    "--mode", "qwen14b_e2e",
                    "--qwen14b-model", args.qwen14b_model,
                    "--preset", m4_p,
                    "--out-dir", str(q14_out),
                    *common_m45,
                ],
                f"Qwen3-14B / larger checkpoint scaling sweep ({args.qwen14b_model})",
                q14_out,
            )
        )

    elif wave == "w6":
        tr_out = out_root / "w6" / "r3_traces_2000"
        tr_reqs = 24 if synthetic else (int(args.trace_reqs) if args.trace_reqs is not None else 2000)
        tr_cmd = [
            py, traces,
            "--preset", tr_p,
            "--model", args.qwen4b_model,
            "--workloads", "trace_sharegpt,trace_burstgpt,trace_code_agent",
            "--num-reqs", str(tr_reqs),
            "--arrival-mode", "wall_clock",
            "--max-batch-seconds", str(max_s if max_s > 0 else 440.0),
            "--out-dir", str(tr_out),
        ]
        if synthetic:
            tr_cmd.append("--synthetic")
        steps.append(
            _step(
                "w6_traces_2000",
                tr_cmd,
                f"Deepening online traces (num_reqs={tr_reqs})",
                tr_out,
            )
        )
        if not args.select_stoploss:
            sel_out = out_root / "w6" / "m1_select_300"
            sel_tau = str(args.selected_tau if args.selected_tau is not None else 2.0)
            k_spec = f"none,{int(args.selected_top_k)}" if args.selected_top_k is not None else "none,4,8"
            n_deep = 1 if synthetic else 24
            steps.append(
                _step(
                    "w6_select_deepen_300",
                    [
                        py, m1,
                        "--mode", "ruler13",
                        "--model-kind", "qwen3_select_ttt",
                        "--model", args.qwen4b_model,
                        "--preset", m1_p,
                        "--variants", "static,dualpage",
                        "--select-tau", sel_tau,
                        "--select-top-k", k_spec,
                        "--select-tasks", ",".join(ALL_RULER13_TASKS),
                        "--lengths", "640" if synthetic else "32768",
                        "--samples-per-task", str(n_deep),
                        "--gen-tokens", "6" if synthetic else "48",
                        "--bootstrap-n", "200" if synthetic else "10000",
                        "--out-dir", str(sel_out),
                        *common_m,
                    ],
                    f"Deepen Hard-Sparse Select-TTT to n={n_deep}/task (~{n_deep * 13}/arm) on 32K",
                    sel_out,
                )
            )
        ad_out = out_root / "w6" / "ad_smoke"
        steps.append(
            _step(
                "w6_ad_smoke",
                [
                    py, m3,
                    "--workload", "w1_fork_chunks",
                    "--preset", m3_p,
                    "--model", args.qwen4b_model,
                    "--out-dir", str(ad_out),
                    *common_m,
                ],
                "AD / fork-chunks smoke check",
                ad_out,
            )
        )
    else:
        raise ValueError(f"Unknown wave {wave!r}")

    return steps


def _filter_steps(
    steps: Sequence[Dict[str, Any]],
    *,
    only_step: Optional[str],
    skip_step: Optional[str],
    max_steps_per_batch: int,
) -> List[Dict[str, Any]]:
    selected = list(steps)
    if only_step:
        wanted = set(parse_str_list(only_step, ()))
        selected = [s for s in selected if s["name"] in wanted]
    if skip_step:
        skipped = set(parse_str_list(skip_step, ()))
        selected = [s for s in selected if s["name"] not in skipped]
    if max_steps_per_batch > 0:
        selected = selected[: int(max_steps_per_batch)]
    return selected


def _run_subprocess_step(step: Dict[str, Any], log_path: Path) -> Dict[str, Any]:
    import subprocess

    ensure_dir(log_path.parent)
    cmd = step["cmd"]
    t0 = time.perf_counter()
    print(f"\n=== [R3:{step['name']}] {' '.join(cmd)} ===", flush=True)
    with open(log_path, "w", encoding="utf-8") as log_f:
        proc = subprocess.run(
            cmd,
            cwd=step["cwd"],
            stdout=log_f,
            stderr=subprocess.STDOUT,
            check=False,
        )
    elapsed_s = round(time.perf_counter() - t0, 2)
    status = "ok" if proc.returncode == 0 else "failed"
    print(
        f"=== [R3:{step['name']}] status={status} rc={proc.returncode} elapsed={elapsed_s}s log={log_path} ===",
        flush=True,
    )
    if status != "ok" and log_path.exists():
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
        print("--- log tail ---\n" + "\n".join(tail) + "\n----------------", file=sys.stderr, flush=True)
    return {
        "name": step["name"],
        "kind": step["kind"],
        "cmd": cmd,
        "log_path": str(log_path),
        "returncode": int(proc.returncode),
        "status": status,
        "elapsed_s": elapsed_s,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="DualPage Round 3 Wave Orchestrator")
    parser.add_argument("--wave", type=str, default="l4_gate", choices=ALL_WAVES)
    parser.add_argument(
        "--gpu-profile",
        type=str,
        default="cpu_smoke" if not torch.cuda.is_available() else "l4",
        choices=ALL_PROFILES,
    )
    parser.add_argument("--max-batch-seconds", "--wall-budget-s", dest="max_batch_seconds", type=float, default=440.0)
    parser.add_argument("--out-root", type=str, default=None)
    parser.add_argument("--select-stoploss", action="store_true", help="Shrink w3 to ~20-min falsification table")
    parser.add_argument("--selected-top-k", type=int, default=None, help="Hard-sparse top_k chosen by L4 scout")
    parser.add_argument("--selected-tau", type=float, default=None, help="Temperature tau chosen by L4 scout")
    parser.add_argument("--dry-run", action="store_true", help="Print JSON execution plan without running")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic tiny models for CPU smoke")
    parser.add_argument("--max-steps-per-batch", type=int, default=0)
    parser.add_argument("--only-step", type=str, default=None)
    parser.add_argument("--skip-step", type=str, default=None)
    parser.add_argument("--qwen4b-model", type=str, default=DEFAULT_QWEN4B_MODEL)
    parser.add_argument("--llama-model", type=str, default=DEFAULT_LLAMA_MODEL)
    parser.add_argument("--qwen14b-model", type=str, default=DEFAULT_QWEN14B_MODEL)
    parser.add_argument("--pllm-venv", type=str, default="/content/pllm_venv")
    parser.add_argument("--pllm-repo-dir", type=str, default="/content/pLLM_upstream")
    parser.add_argument("--pllm-extra", type=str, default="auto", choices=("auto", "vllm032", "vllm034"))
    parser.add_argument("--select-samples", type=int, default=None, help="Per-task samples for w3 primary 32K")
    parser.add_argument("--tail-samples-per-task", type=int, default=None, help="Per-task samples for w5 48K/64K")
    parser.add_argument("--trace-reqs", type=int, default=None, help="Override --num-reqs for online traces")
    parser.add_argument("--decision-file", type=str, default=None, help="Override path for select_ttt_stoploss_decision.json")
    parser.add_argument("--eval-stoploss-only", action="store_true", help="Only evaluate existing scout records")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    out_root = Path(args.out_root) if args.out_root else (EXP_DIR.parent / "results" / "round3" / args.gpu_profile)

    if args.eval_stoploss_only:
        rec_p = out_root / "l4_select_stop" / "m1_select_scout" / "m1_ruler13_records.jsonl"
        dec_p = Path(args.decision_file) if args.decision_file else (out_root / "l4_select_stop" / "select_ttt_stoploss_decision.json")
        res = evaluate_select_stoploss(
            rec_p, dec_p,
            primary_len=None if (args.synthetic or args.gpu_profile == "cpu_smoke") else 32768,
            seed=int(args.seed),
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    all_steps = build_wave_plan(args)
    steps = _filter_steps(
        all_steps,
        only_step=args.only_step,
        skip_step=args.skip_step,
        max_steps_per_batch=int(args.max_steps_per_batch),
    )

    plan: Dict[str, Any] = {
        "wave": args.wave,
        "gpu_profile": args.gpu_profile,
        "synthetic": bool(args.synthetic or args.gpu_profile == "cpu_smoke"),
        "max_batch_seconds": float(args.max_batch_seconds),
        "out_root": str(out_root),
        "select_stoploss": bool(args.select_stoploss),
        "selected_top_k": args.selected_top_k,
        "selected_tau": args.selected_tau,
        "only_step": args.only_step,
        "skip_step": args.skip_step,
        "max_steps_per_batch": int(args.max_steps_per_batch),
        "steps": steps,
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return

    # Advisory warning if running w3 without --select-stoploss after scout tripped stop-loss
    if args.wave == "w3" and not args.select_stoploss:
        dec_p = Path(args.decision_file) if args.decision_file else (out_root / "l4_select_stop" / "select_ttt_stoploss_decision.json")
        if dec_p.exists():
            try:
                dec = json.loads(dec_p.read_text(encoding="utf-8"))
                if dec.get("SELECT_TTT_STOPLOSS"):
                    print(
                        f"[R3:WARN] {dec_p} has SELECT_TTT_STOPLOSS=True; "
                        "pass --select-stoploss to shrink w3 to the falsification table.",
                        file=sys.stderr,
                        flush=True,
                    )
            except Exception:
                pass

    wave_dir = ensure_dir(out_root / args.wave)
    log_dir = ensure_dir(out_root / "logs")
    budget = WallBudget(0.0 if (args.synthetic or args.gpu_profile == "cpu_smoke") else float(args.max_batch_seconds))
    results: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for step in steps:
        if budget.check_exhausted(reserve_s=5.0):
            print(f"[R3:{args.wave}] Wall budget exhausted before step {step['name']}; exiting cleanly for resume.", flush=True)
            break
        if step["kind"] == "internal" and step["internal_action"] == "evaluate_select_stoploss":
            kw = step["internal_kwargs"]
            ts = time.perf_counter()
            decision = evaluate_select_stoploss(
                Path(kw["rec_path"]),
                Path(kw["decision_path"]),
                primary_len=kw.get("primary_len"),
                drop_threshold_pp=float(kw.get("drop_threshold_pp", 3.0)),
                n_boot=int(kw.get("n_boot", 10000)),
                seed=int(kw.get("seed", 2026)),
            )
            elapsed_s = round(time.perf_counter() - ts, 2)
            res = {
                "name": step["name"],
                "kind": "internal",
                "decision_path": kw["decision_path"],
                "SELECT_TTT_STOPLOSS": decision["SELECT_TTT_STOPLOSS"],
                "recommended_top_k": decision["recommended_top_k"],
                "status": "ok",
                "returncode": 0,
                "elapsed_s": elapsed_s,
            }
            print(
                f"=== [R3:{step['name']}] SELECT_TTT_STOPLOSS={decision['SELECT_TTT_STOPLOSS']} "
                f"recommended_top_k={decision['recommended_top_k']} -> {kw['decision_path']} ===",
                flush=True,
            )
        else:
            log_path = log_dir / f"{args.wave}_{step['name']}.log"
            res = _run_subprocess_step(step, log_path)
        results.append(res)

        write_json(
            wave_dir / "r3_wave_summary.json",
            {
                "wave": args.wave,
                "gpu_profile": args.gpu_profile,
                "meta": collect_run_metadata({"args": vars(args)}),
                "elapsed_total_s": round(time.perf_counter() - t0, 2),
                "budget": budget.to_dict(),
                "budget_exhausted": budget.exhausted_flag,
                "all_ok": all(r["status"] == "ok" for r in results),
                "steps": results,
            },
        )
        if res["status"] != "ok":
            sys.exit(res["returncode"])

    print(
        f"\n[R3:{args.wave}:{args.gpu_profile}] Done steps={len(results)}/{len(steps)} "
        f"exhausted={budget.exhausted_flag} elapsed={round(time.perf_counter() - t0, 2)}s -> {wave_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
