"""Round 3: Head-to-head serving benchmark of live upstream LinesHogan/pLLM v0.6.0 vs DualPage.

Runs identical prompts on `zhongweixie/inplace-ttt-qwen3-4b-64k-ttt` across prompt lengths
and batch sizes for:
- Upstream `LinesHogan/pLLM v0.6.0` (`fp32` and `bf16`), each `(dtype, prompt_len, batch_size)`
  launched in a fresh isolated `/content/pllm_venv` subprocess so driver crashes (e.g. SM 12.0
  cu130 `emptyCache` SIGSEGV under `vllm 0.34.0`) never carry over between runs.
- Local `DualPage` (`dualpage`) plus optional local baselines (`cow_pllm_fp32`, `pllm_fp32`,
  `static_qwen3`) via `Qwen3DualPageEngine`.

Records throughput (`tok/s`), `ttft_ms`, `tpot_ms`, `peak_vram_mb`, OOM boundary,
`pllm.explain` state byte footprints, and exact environment metadata (`vllm_version`,
`torch_version`, `pllm_git_commit`, `gpu_memory_utilization`, `cuda_graphs_mode`).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import b1_checkpoint as b1  # noqa: E402
from common import (  # noqa: E402
    append_jsonl,
    clear_cuda_memory,
    collect_run_metadata,
    get_peak_vram_mb,
    load_completed_keys,
    measure_latency_ms,
    write_json,
)
from r2_utils import (  # noqa: E402
    WallBudget,
    clone_config,
    dtype_from_str,
    extract_actual_path,
    extract_vram_breakdown,
    is_oom_error,
    load_shared_qwen3,
    parse_int_list,
    parse_str_list,
    release_model_obj,
)

from dualpage import (  # noqa: E402
    Qwen3DualPageEngine,
    get_kernel_telemetry,
    recommended_split_t,
)
from dualpage.config import get_ncu_calibrated_hw_params  # noqa: E402
from r5_ablations import detect_gpu_tag, extract_kernel_spills  # noqa: E402


VALID_PROMPT_MODES: Tuple[str, ...] = ("disjoint", "pc=0", "pc=1", "pc=2", "shared_prefix")

LOCAL_BACKEND_SPECS: Dict[str, Dict[str, Any]] = {
    "dp_ca_skirental": {
        "engine_backend": "dualpage",
        "promotion_policy": "cost_aware",
        "cost_aware_mode": "skirental",
        "auto_promote_shared_prefix": True,
        "enable_vram_guard": True,
        "enable_pool_fasttrack_guard": True,
    },
    "dualpage_autopromo": {
        "engine_backend": "dualpage",
        "promotion_policy": "always_dual",
        "cost_aware_mode": "skirental",
        "auto_promote_shared_prefix": True,
        "enable_vram_guard": False,
        "enable_pool_fasttrack_guard": False,
    },
    "dualpage_always_dual": {
        "engine_backend": "dualpage",
        "promotion_policy": "always_dual",
        "cost_aware_mode": "skirental",
        "auto_promote_shared_prefix": False,
        "enable_vram_guard": False,
        "enable_pool_fasttrack_guard": False,
    },
    "cow_pllm_fp32": {
        "engine_backend": "cow_pllm_fp32",
        "promotion_policy": "always_primal",
        "cost_aware_mode": "skirental",
        "auto_promote_shared_prefix": False,
        "enable_vram_guard": False,
        "enable_pool_fasttrack_guard": False,
    },
    "cow_rw_ttt_bf16": {
        "engine_backend": "cow_rw_ttt_bf16",
        "promotion_policy": "always_primal",
        "cost_aware_mode": "skirental",
        "auto_promote_shared_prefix": False,
        "enable_vram_guard": False,
        "enable_pool_fasttrack_guard": False,
    },
    # Backwards-compatible aliases
    "dualpage": {
        "engine_backend": "dualpage",
        "promotion_policy": "cost_aware",
        "cost_aware_mode": "skirental",
        "auto_promote_shared_prefix": True,
        "enable_vram_guard": True,
        "enable_pool_fasttrack_guard": True,
    },
    "pllm_fp32": {
        "engine_backend": "pllm_fp32",
        "promotion_policy": "always_primal",
        "cost_aware_mode": "skirental",
        "auto_promote_shared_prefix": False,
        "enable_vram_guard": False,
        "enable_pool_fasttrack_guard": False,
    },
    "static_qwen3": {
        "engine_backend": "static_qwen3",
        "promotion_policy": "always_dual",
        "cost_aware_mode": "skirental",
        "auto_promote_shared_prefix": False,
        "enable_vram_guard": False,
        "enable_pool_fasttrack_guard": False,
    },
}


def normalize_prompt_mode(prompt_mode: str) -> str:
    pm = str(prompt_mode).strip().lower()
    if pm in ("shared_prefix", "pc=0", "pc0"):
        return "pc=0"
    if pm in ("pc=1", "pc1"):
        return "pc=1"
    if pm in ("pc=2", "pc2"):
        return "pc=2"
    if pm == "disjoint":
        return "disjoint"
    raise ValueError(
        f"Unsupported prompt_mode {prompt_mode!r}; expected one of ('disjoint', 'pc=0', 'pc=1', 'pc=2', 'shared_prefix')"
    )


def _preset_defaults(preset: str) -> Dict[str, Any]:
    if preset == "cpu_smoke":
        return {
            "prompt_lens": [32, 64],
            "batches": [1, 2],
            "chunk_size": 16,
            "max_new_tokens": 8,
            "warmup": 1,
            "iters": 2,
        }
    if preset == "l4_gate":
        return {
            "prompt_lens": [4096],
            "batches": [1, 4],
            "chunk_size": 1024,
            "max_new_tokens": 64,
            "warmup": 1,
            "iters": 2,
        }
    if preset in ("a100_control", "a100_b1"):
        return {
            "prompt_lens": [4096, 8192],
            "batches": [1, 4, 8, 16, 32],
            "chunk_size": 1024,
            "max_new_tokens": 64,
            "warmup": 1,
            "iters": 3,
        }
    if preset in ("blackwell_b1", "g4_b1"):
        return {
            "prompt_lens": [8192, 16384],
            "batches": [1, 4, 8, 16, 32],
            "chunk_size": 1024,
            "max_new_tokens": 64,
            "warmup": 1,
            "iters": 3,
        }
    # h100_marathon
    return {
        "prompt_lens": [4096, 8192, 16384],
        "batches": [1, 4, 8, 16, 32, 64],
        "chunk_size": 1024,
        "max_new_tokens": 64,
        "warmup": 1,
        "iters": 3,
    }


def _adaptive_pllm_gpu_mem_util(bsz: int, override: Optional[float] = None) -> float:
    """Adaptive `gpu_memory_utilization` preventing RequestState page starvation."""
    if override is not None:
        return float(override)
    if bsz <= 4:
        return 0.48
    if bsz <= 8:
        return 0.40
    return 0.35


def build_regime_prompts(
    prompt_len: int,
    batch_size: int,
    *,
    prompt_mode: str = "pc=0",
    chunk_size: int = 1024,
) -> Tuple[List[List[int]], int, int, Optional[int]]:
    """Build deterministic equal-total-length (`L_total == prompt_len`) prompts for 4 regimes.

    Returns `(prompts, prefix_len, suffix_len, private_chunks)`:
      - `disjoint`: `prefix_len=0, suffix_len=L_total, private_chunks=None`
      - `pc=0` (alias `shared_prefix`): `prefix_len=L_total, suffix_len=0, private_chunks=0`
      - `pc=1`: `prefix_len=L_total - chunk_size, suffix_len=chunk_size, private_chunks=1`
      - `pc=2`: `prefix_len=L_total - 2*chunk_size, suffix_len=2*chunk_size, private_chunks=2`
    """
    norm = normalize_prompt_mode(prompt_mode)
    plen = int(prompt_len)
    bsz = int(batch_size)
    c = max(1, int(chunk_size))
    if norm == "disjoint":
        prompts = [[100 + (i * 13 + j) % 400 for j in range(plen)] for i in range(bsz)]
        return prompts, 0, plen, None
    if norm == "pc=0":
        base = [100 + (j % 400) for j in range(plen)]
        return [list(base) for _ in range(bsz)], plen, 0, 0

    pc = 1 if norm == "pc=1" else 2
    suf_len = pc * c
    pref_len = plen - suf_len
    if pref_len < 0:
        raise ValueError(
            f"prompt_len={plen} is too short for regime {norm!r} with chunk_size={c} (need >= {suf_len})"
        )
    shared_prefix = [100 + (j % 400) for j in range(pref_len)]
    prompts = []
    for i in range(bsz):
        # Distinct first token per request guarantees clean radix split at pref_len
        priv_suffix = [100 + ((i + 1) * 37 + j * 7) % 400 for j in range(suf_len)]
        prompts.append(shared_prefix + priv_suffix)
    return prompts, pref_len, suf_len, pc


def _build_identical_prompts(
    prompt_len: int,
    batch_size: int,
    *,
    prompt_mode: str = "shared_prefix",
    chunk_size: int = 1024,
) -> List[List[int]]:
    """Backwards-compatible wrapper returning equal-total-length prompt token ID lists."""
    prompts, _, _, _ = build_regime_prompts(
        prompt_len, batch_size, prompt_mode=prompt_mode, chunk_size=chunk_size
    )
    return prompts


def _compute_oom_boundaries(records: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    grouped: Dict[Tuple[str, str, int], List[Dict[str, Any]]] = {}
    for rec in records:
        be = str(rec.get("backend", "unknown"))
        pm = str(rec.get("prompt_mode", "pc=0"))
        plen = int(rec.get("prompt_len", 0))
        grouped.setdefault((be, pm, plen), []).append(rec)

    summary: Dict[str, Dict[str, Any]] = {}
    for (be, pm, plen), rows in sorted(grouped.items()):
        ok_batches = sorted(int(r["batch_size"]) for r in rows if r.get("status") == "ok" and "batch_size" in r)
        oom_batches = sorted(int(r["batch_size"]) for r in rows if r.get("status") == "oom" and "batch_size" in r)
        err_batches = sorted(
            int(r["batch_size"])
            for r in rows
            if r.get("status") in ("incompatible", "crash_sigsegv", "install_failed") and "batch_size" in r
        )
        summary[f"{be}@{pm}@L{plen}"] = {
            "backend": be,
            "prompt_mode": pm,
            "prompt_len": plen,
            "max_ok_batch_size": max(ok_batches) if ok_batches else None,
            "first_oom_batch_size": min(oom_batches) if oom_batches else None,
            "ok_batches": ok_batches,
            "oom_batches": oom_batches,
            "error_batches": err_batches,
        }
    return summary


def _query_process_vram_mb() -> Optional[float]:
    """Query current process total GPU VRAM (MiB) via pynvml, falling back to torch reserved."""
    if not torch.cuda.is_available():
        return 0.0
    try:
        import pynvml as _pynvml

        _pynvml.nvmlInit()
        try:
            handle = _pynvml.nvmlDeviceGetHandleByIndex(0)
            pid = os.getpid()
            for p in _pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
                if int(p.pid) == pid and getattr(p, "usedGpuMemory", None) is not None:
                    return round(float(p.usedGpuMemory) / (1024.0 ** 2), 2)
        finally:
            _pynvml.nvmlShutdown()
    except Exception:
        pass
    try:
        return round(float(torch.cuda.max_memory_reserved()) / (1024.0 ** 2), 2)
    except Exception:
        return None


def _ensure_upstream_pllm_venv(
    venv_dir: Path,
    pllm_repo_dir: Path,
    *,
    pllm_extra: str = "auto",
) -> Tuple[bool, str, List[str]]:
    """Provision isolated `/content/pllm_venv` with `ninja` and `LinesHogan/pLLM`."""
    notes: List[str] = []
    venv_py = venv_dir / "bin" / "python"
    try:
        if not pllm_repo_dir.exists():
            subprocess.run(
                ["git", "clone", "--depth", "1", "https://github.com/LinesHogan/pLLM.git", str(pllm_repo_dir)],
                check=True, capture_output=True, text=True, timeout=120,
            )
            notes.append("cloned LinesHogan/pLLM")

        uv_bin = shutil.which("uv")
        created_venv = False
        if not venv_py.exists():
            if uv_bin is not None:
                uv_venv = subprocess.run(
                    [uv_bin, "venv", "--python", "3.12", str(venv_dir)],
                    check=False, capture_output=True, text=True, timeout=180,
                )
                if uv_venv.returncode != 0:
                    subprocess.run([uv_bin, "venv", str(venv_dir)], check=True, capture_output=True, text=True, timeout=180)
            else:
                subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv_dir)], check=True, capture_output=True, text=True, timeout=120)
                get_pip = Path("/tmp/get-pip.py")
                if not get_pip.exists():
                    with urllib.request.urlopen("https://bootstrap.pypa.io/get-pip.py", timeout=60) as resp:
                        get_pip.write_bytes(resp.read())
                subprocess.run([str(venv_py), str(get_pip)], check=True, capture_output=True, text=True, timeout=180)
            created_venv = True

        imports_ok = (
            not created_venv
            and subprocess.run(
                [str(venv_py), "-c", "import numpy, vllm, pllm"],
                check=False, capture_output=True, text=True, timeout=60,
            ).returncode == 0
        )
        if created_venv or not imports_ok:
            pip_prefix = (
                [uv_bin, "pip", "install", "--python", str(venv_py)]
                if uv_bin is not None
                else [str(venv_py), "-m", "pip", "install", "--quiet"]
            )
            if shutil.which("ninja") is None:
                apt_res = subprocess.run(
                    ["apt-get", "install", "-y", "ninja-build"],
                    check=False, capture_output=True, text=True, timeout=180,
                )
                if apt_res.returncode == 0:
                    notes.append("installed ninja-build via apt-get")
                else:
                    notes.append(f"ninja-build apt skipped: {(apt_res.stderr or apt_res.stdout or '').strip()[-200:]}")
                    pip_ninja = subprocess.run([*pip_prefix, "ninja"], check=False, capture_output=True, text=True, timeout=120)
                    notes.append("installed ninja via pip" if pip_ninja.returncode == 0 else f"ninja pip failed: {(pip_ninja.stderr or '')[-200:]}")

            if pllm_extra == "vllm032":
                extras_order = ("[vllm032]",)
            elif pllm_extra == "vllm034":
                extras_order = ("[vllm034]",)
            else:
                # Prefer [vllm032] before [vllm034] due to SM 12.0 cu130 emptyCache SIGSEGV under vllm 0.34.0
                extras_order = ("[vllm032]", "[vllm034]", "[vllm]")

            extra_ok = False
            for extra in extras_order:
                res = subprocess.run(
                    [*pip_prefix, "-e", f"{pllm_repo_dir}{extra}"],
                    check=False, capture_output=True, text=True, timeout=480,
                )
                if res.returncode == 0:
                    extra_ok = True
                    notes.append(f"installed_extra={extra}")
                    break
                notes.append(f"{extra} failed: {(res.stderr or res.stdout or '').strip()[-350:]}")

            if not extra_ok:
                subprocess.run([*pip_prefix, "numpy"], check=True, capture_output=True, text=True, timeout=180)
                req_file = pllm_repo_dir / "requirements.txt"
                if req_file.exists():
                    req_res = subprocess.run([*pip_prefix, "-r", str(req_file)], check=False, capture_output=True, text=True, timeout=300)
                    if req_res.returncode != 0:
                        notes.append(f"requirements.txt partial: {(req_res.stderr or '')[-300:]}")
                subprocess.run([*pip_prefix, "-e", str(pllm_repo_dir)], check=True, capture_output=True, text=True, timeout=300)
                notes.append("installed editable pllm without extra")
        return True, "", notes
    except Exception as exc:
        err = getattr(exc, "stderr", "") or str(exc)
        return False, ("\n".join(notes[-4:]) + "\n\n" + str(err))[-1500:], notes


def _run_upstream_subprocess(
    *,
    venv_py: Path,
    pllm_git_commit: str,
    model_name: str,
    pllm_dtype: str,
    prompt_len: int,
    batch_size: int,
    max_new_tokens: int,
    prompt_mode: str,
    chunk_size: int,
    gpu_mem_util: float,
    enforce_eager: bool,
    cuda_visible_devices: Optional[str],
    timeout_s: int,
) -> Dict[str, Any]:
    """Run one `(pllm_dtype, prompt_mode, prompt_len, batch_size)` cell in a fresh isolated subprocess."""
    norm_mode = normalize_prompt_mode(prompt_mode)
    env = os.environ.copy()
    if cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_devices)
    visible_dev = env.get("CUDA_VISIBLE_DEVICES", "default")
    torch_dtype_expr = "torch.float32" if pllm_dtype == "fp32" else "torch.bfloat16"

    runner = f"""
import inspect, json, os, sys, time
info = {{
    "venv_python_version": sys.version.split()[0],
    "vllm_version": None,
    "torch_version": None,
    "pllm_version": None,
    "pllm_git_commit": {pllm_git_commit!r},
    "pllm_dtype": {pllm_dtype!r},
    "prompt_mode": {norm_mode!r},
    "prompt_len": {prompt_len},
    "chunk_size": {chunk_size},
    "batch_size": {batch_size},
    "max_new_tokens": {max_new_tokens},
    "decode_steps": max(1, {max_new_tokens} - 1),
    "gpu_memory_utilization": {gpu_mem_util!r},
    "enforce_eager": {enforce_eager!r},
    "cuda_graphs_mode": {"eager_fallback" if enforce_eager else "auto"!r},
    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "default"),
}}
def _is_oom(exc):
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda oom" in msg or "no free memory" in msg or "state-page budget" in msg
def _proc_vram_mb(torch_mod):
    try:
        import pynvml
        pynvml.nvmlInit()
        try:
            h = pynvml.nvmlDeviceGetHandleByIndex(0)
            pid = os.getpid()
            for p in pynvml.nvmlDeviceGetComputeRunningProcesses(h):
                if int(p.pid) == pid and getattr(p, "usedGpuMemory", None) is not None:
                    return round(float(p.usedGpuMemory) / (1024.0 ** 2), 2)
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        pass
    if torch_mod.cuda.is_available():
        return round(float(torch_mod.cuda.max_memory_reserved()) / (1024.0 ** 2), 2)
    return 0.0
try:
    import torch
    info["torch_version"] = torch.__version__
except Exception as exc:
    print(json.dumps({{**info, "status": "incompatible", "error_stderr": f"torch import failed: {{exc!r}}"}}))
    sys.exit(0)
try:
    import vllm
    from vllm import SamplingParams
    info["vllm_version"] = getattr(vllm, "__version__", "unknown")
except Exception as exc:
    print(json.dumps({{**info, "status": "incompatible", "error_stderr": f"vllm import failed: {{exc!r}}"}}))
    sys.exit(0)
try:
    import pllm
    from pllm.benchmark import throughput
    from pllm.workloads.inplace_ttt import InPlaceTTTConfig, InPlaceTTTWorkload
    info["pllm_version"] = getattr(pllm, "__version__", "unknown")
except Exception as exc:
    print(json.dumps({{**info, "status": "incompatible", "error_stderr": f"pllm import failed: {{exc!r}}"}}))
    sys.exit(0)

try:
    model_name = {model_name!r}
    plen = {prompt_len}
    csize = {chunk_size}
    bsz = {batch_size}
    max_new = {max_new_tokens}
    pmode = {norm_mode!r}
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    ttt_cfg = InPlaceTTTConfig.from_checkpoint(model_name)
    mc_kwargs = dict(
        max_model_len=plen + max_new + 64,
        max_num_seqs=bsz,
        max_num_batched_tokens=max(plen + max_new + 64, 2048),
        enable_chunked_prefill=True,
        gpu_memory_utilization={gpu_mem_util!r},
    )
    if "cuda_graphs" in inspect.signature(pllm.ModelConfig).parameters:
        mc_kwargs["cuda_graphs"] = False if {enforce_eager!r} else "auto"
    model_cfg = pllm.ModelConfig(model_name, **mc_kwargs)
    workload = InPlaceTTTWorkload(ttt_cfg, dtype={torch_dtype_expr})
    info["upstream_workload_doc"] = " ".join(((InPlaceTTTWorkload.__doc__ or "").strip()).split())[:260]
    info["upstream_state_storage_dtype"] = "float32"

    pllm_ttt_state_bytes = 0
    try:
        plan = pllm.explain(workload, model_cfg)
        states_out = []
        for s in (getattr(plan, "states", ()) or ()):
            res_b = getattr(s, "reserved_bytes", None)
            bpr = getattr(s, "bytes_per_root", None)
            roots = getattr(s, "max_admitted_lineages", getattr(s, "roots", None))
            if isinstance(res_b, (int, float)) and res_b > 0:
                pllm_ttt_state_bytes += int(res_b)
            elif isinstance(bpr, (int, float)) and isinstance(roots, (int, float)):
                pllm_ttt_state_bytes += int(bpr) * int(roots)
            states_out.append(
                {{
                    "name": s.name,
                    "scope": s.scope,
                    "bytes_per_root": bpr,
                    "reserved_bytes": res_b,
                    "max_admitted_lineages": roots,
                    "placement": getattr(s, "placement", None),
                    "dtype": str(getattr(s, "dtype", None)) if getattr(s, "dtype", None) is not None else None,
                }}
            )
        info["pllm_explain"] = {{
            "eager_reason": getattr(plan, "eager_reason", None),
            "peak_memory_bytes": getattr(plan, "peak_memory_bytes", None),
            "budget_errors": list(getattr(plan, "budget_errors", ()) or ()),
            "workload_host_syncs": getattr(plan, "workload_host_syncs", None),
            "states": states_out,
        }}
        if pllm_ttt_state_bytes == 0 and isinstance(getattr(plan, "peak_memory_bytes", None), (int, float)):
            pllm_ttt_state_bytes = int(plan.peak_memory_bytes)
    except Exception as exp_exc:
        info["pllm_explain"] = {{"error": repr(exp_exc)[:500]}}
    info["pllm_ttt_state_bytes"] = int(pllm_ttt_state_bytes)

    if pmode == "disjoint":
        prompts = [{{"prompt_token_ids": [100 + (i * 13 + j) % 400 for j in range(plen)]}} for i in range(bsz)]
        info["prefix_len"] = 0
        info["suffix_len"] = plen
        info["private_chunks"] = None
    elif pmode == "pc=0":
        base_prompt = [100 + (j % 400) for j in range(plen)]
        prompts = [{{"prompt_token_ids": list(base_prompt)}} for _ in range(bsz)]
        info["prefix_len"] = plen
        info["suffix_len"] = 0
        info["private_chunks"] = 0
    else:
        pc = 1 if pmode == "pc=1" else 2
        suf_len = pc * csize
        pref_len = plen - suf_len
        if pref_len < 0:
            raise ValueError(f"prompt_len={{plen}} < suf_len={{suf_len}} for {{pmode}}")
        shared_pref = [100 + (j % 400) for j in range(pref_len)]
        prompts = [
            {{"prompt_token_ids": shared_pref + [100 + ((i + 1) * 37 + j * 7) % 400 for j in range(suf_len)]}}
            for i in range(bsz)
        ]
        info["prefix_len"] = pref_len
        info["suffix_len"] = suf_len
        info["private_chunks"] = pc

    sp_decode = SamplingParams(temperature=0.0, max_tokens=max_new, ignore_eos=True)
    sp_ttft = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)

    ttft_ms = None
    e2e_wall_ms = None
    with pllm.make_llm(model_cfg, workload=workload) as llm:
        # Warm up 1-token prefill once before measuring TTFT & full 64-tok generation
        try:
            llm.generate(prompts[:1], sp_ttft, use_tqdm=False)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0_p = time.perf_counter()
            llm.generate(prompts, sp_ttft, use_tqdm=False)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            ttft_ms = round((time.perf_counter() - t0_p) * 1000.0, 4)
        except Exception:
            ttft_ms = None

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = throughput(llm, prompts, sp_decode)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        e2e_wall_ms = round((time.perf_counter() - t0) * 1000.0, 4)

    tok_s = None
    if isinstance(res, (int, float)):
        tok_s = float(res)
    elif isinstance(res, dict):
        for k in ("tok_s", "tokens_per_second", "throughput", "output_tok_s", "total_tok_s"):
            if k in res and isinstance(res[k], (int, float)):
                tok_s = float(res[k])
                break
        info["raw_throughput_result"] = {{k: (round(v, 4) if isinstance(v, float) else v) for k, v in list(res.items())[:12]}}
    else:
        info["raw_throughput_result"] = repr(res)[:400]

    # Avoid calling torch.cuda.empty_cache() inside subprocess (SM 12.0 teardown risk); OS reclaims VRAM on exit.
    peak_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0
    proc_vram_mb = _proc_vram_mb(torch)
    decode_steps = max(1, max_new - 1)
    if tok_s is not None and tok_s > 0.0:
        tpot_derived = round((bsz * 1000.0) / tok_s, 4)
        tpot_source = "e2e_tok_s_derived"
    else:
        tpot_derived = None
        tpot_source = None
    # Unified denominator: max_new - 1 (63 decode steps for 64 generated tokens; fixes off-by-1!)
    if ttft_ms is not None and e2e_wall_ms is not None and max_new > 1:
        total_e2e_ms = (bsz * max_new * 1000.0 / tok_s) if (tok_s and tok_s > 0.0) else e2e_wall_ms
        est_decode_ms = max(0.0, total_e2e_ms - ttft_ms)
        decode_tpot_ms = round(est_decode_ms / float(decode_steps), 4) if est_decode_ms > 0.0 else tpot_derived
        tpot_source = "subtracted_ttft_div_max_new_minus_1" if est_decode_ms > 0.0 else tpot_source
    else:
        decode_tpot_ms = tpot_derived
    decode_tok_s = round((bsz * 1000.0) / decode_tpot_ms, 2) if (decode_tpot_ms is not None and decode_tpot_ms > 0.0) else None
    e2e_tok_s = round(tok_s, 2) if tok_s is not None else (
        round((bsz * max_new * 1000.0) / e2e_wall_ms, 2) if (e2e_wall_ms and e2e_wall_ms > 0.0) else None
    )

    print(json.dumps({{
        **info,
        "status": "ok",
        "throughput_tok_s": decode_tok_s,
        "decode_tok_s": decode_tok_s,
        "e2e_tok_s": e2e_tok_s,
        "e2e_wall_ms": e2e_wall_ms,
        "ttft_ms": ttft_ms,
        "decode_tpot_ms": decode_tpot_ms,
        "tpot_ms": decode_tpot_ms,
        "tpot_source": tpot_source,
        "peak_vram_mb": round(peak_mb, 2),
        "process_total_vram_mb": proc_vram_mb,
        "error_stderr": None,
    }}))
except Exception as exc:
    st = "oom" if _is_oom(exc) else "incompatible"
    print(json.dumps({{**info, "status": st, "error_stderr": repr(exc)[-1400:]}}))
"""
    try:
        proc = subprocess.run(
            [str(venv_py), "-c", runner],
            capture_output=True, text=True, timeout=max(30, timeout_s), check=False, env=env,
        )
        lines = (proc.stdout or "").strip().splitlines()
        if lines:
            try:
                parsed = json.loads(lines[-1])
                parsed["returncode"] = proc.returncode
                return parsed
            except json.JSONDecodeError:
                pass
        return {
            "pllm_git_commit": pllm_git_commit,
            "pllm_dtype": pllm_dtype,
            "prompt_mode": norm_mode,
            "prompt_len": prompt_len,
            "chunk_size": chunk_size,
            "batch_size": batch_size,
            "max_new_tokens": max_new_tokens,
            "gpu_memory_utilization": gpu_mem_util,
            "enforce_eager": enforce_eager,
            "cuda_graphs_mode": "eager_fallback" if enforce_eager else "auto",
            "cuda_visible_devices": visible_dev,
            "returncode": proc.returncode,
            "status": "crash_sigsegv" if proc.returncode == -11 else "incompatible",
            "error_stderr": (proc.stderr or proc.stdout or "empty stdout")[-1400:],
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "pllm_git_commit": pllm_git_commit,
            "pllm_dtype": pllm_dtype,
            "prompt_mode": norm_mode,
            "prompt_len": prompt_len,
            "chunk_size": chunk_size,
            "batch_size": batch_size,
            "max_new_tokens": max_new_tokens,
            "gpu_memory_utilization": gpu_mem_util,
            "enforce_eager": enforce_eager,
            "cuda_graphs_mode": "eager_fallback" if enforce_eager else "auto",
            "cuda_visible_devices": visible_dev,
            "status": "skipped_budget",
            "error_stderr": repr(exc)[-1400:],
        }
    except Exception as exc:
        return {
            "pllm_git_commit": pllm_git_commit,
            "pllm_dtype": pllm_dtype,
            "prompt_mode": norm_mode,
            "prompt_len": prompt_len,
            "chunk_size": chunk_size,
            "batch_size": batch_size,
            "max_new_tokens": max_new_tokens,
            "gpu_memory_utilization": gpu_mem_util,
            "enforce_eager": enforce_eager,
            "cuda_graphs_mode": "eager_fallback" if enforce_eager else "auto",
            "cuda_visible_devices": visible_dev,
            "status": "incompatible",
            "error_stderr": repr(exc)[-1400:],
        }


def _estimate_local_ttt_state_bytes(eng: Qwen3DualPageEngine) -> int:
    """Compute live TTT fast-weight + page-pool + anchor byte footprint for local engine."""
    bd = extract_vram_breakdown(eng)
    total_mb = 0.0
    for k in (
        "vram_page_pool_mb",
        "vram_anchors_mb",
        "vram_ttt_state_mb",
        "vram_cow_pool_mb",
        "vram_primal_deltas_mb",
    ):
        v = bd.get(k)
        if isinstance(v, (int, float)) and v > 0.0:
            total_mb += float(v)
    if total_mb > 0.0:
        return int(round(total_mb * (1024.0 ** 2)))
    # Direct fallback inspecting ttt_backend tensors
    tb = getattr(eng, "ttt_backend", None)
    if tb is None:
        return 0
    nbytes = 0
    if hasattr(tb, "get_telemetry"):
        try:
            tel = tb.get_telemetry()
            for tk in ("pool_bytes", "anchor_bytes", "cow_pool_bytes", "state_bytes"):
                if isinstance(tel.get(tk), (int, float)):
                    nbytes += int(tel[tk])
        except Exception:
            pass
    return int(nbytes)


def _run_one_local_continuous_trial(
    eng: Qwen3DualPageEngine,
    *,
    prompt_mode: str,
    prefix_len: int,
    suffix_len: int,
    p_tensors: Sequence[torch.Tensor],
    bsz: int,
    max_new_tokens: int,
    auto_promote_shared_prefix: bool,
    use_cuda_graph: bool,
    device: torch.device,
    collect_trace: bool = False,
) -> Dict[str, Any]:
    """Execute one real continuous `max_new_tokens` generation (NO state reset, NO extrapolation)."""
    import statistics as _stats

    req_ids = list(range(1, bsz + 1))
    use_shared = prompt_mode != "disjoint" and prefix_len > 0

    if hasattr(eng, "reset_serving_state"):
        eng.reset_serving_state()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0_prefill = time.perf_counter()

    first_logits_list: List[torch.Tensor] = []
    if use_shared:
        pref_ids = p_tensors[0][:prefix_len]
        force_mat = bool(auto_promote_shared_prefix and bsz >= 2 and prefix_len >= eng.config.chunk_size)
        pref_res = eng.attach_shared_prefix(
            ("r3_h2h", prompt_mode, prefix_len),
            pref_ids,
            owner_req_id=0,
            force_materialize_anchor=force_mat,
            detach_owner=True,
        )
        pref_logits = pref_res["logits"] if isinstance(pref_res, dict) else pref_res
        for idx, rid in enumerate(req_ids):
            eng.fork_request(0, rid)
            if suffix_len > 0:
                suf_ids = p_tensors[idx][prefix_len:]
                lg = eng.prefill(suf_ids, req_id=rid)
                first_logits_list.append(lg)
            else:
                first_logits_list.append(pref_logits)
    else:
        for idx, rid in enumerate(req_ids):
            eng.register_request(rid)
            lg = eng.prefill(p_tensors[idx], req_id=rid)
            first_logits_list.append(lg)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    ttft_ms = (time.perf_counter() - t0_prefill) * 1000.0

    # Derive first generated token from real prefill logits (token 1 of max_new_tokens)
    next_toks = torch.tensor(
        [int(torch.argmax(lg[-1]).item()) for lg in first_logits_list],
        device=device,
        dtype=torch.long,
    )

    decode_steps = max(0, int(max_new_tokens) - 1)
    step_lat_ms: List[float] = []
    # The engine resets telemetry on every trial. Sample after prefill, outside
    # both timers, so neither graph capture nor any warmup enters the delta.
    before = eng.get_telemetry() if collect_trace else None
    token_columns = [next_toks] if collect_trace else None
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0_dec = time.perf_counter()
    for _ in range(decode_steps):
        ts0 = time.perf_counter()
        logits = eng.decode_step(next_toks, req_ids, use_cuda_graph=use_cuda_graph)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        step_lat_ms.append((time.perf_counter() - ts0) * 1000.0)
        next_toks = torch.argmax(logits, dim=-1).to(torch.long)
        if token_columns is not None:
            token_columns.append(next_toks)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    total_decode_ms = (time.perf_counter() - t0_dec) * 1000.0

    denom_steps = max(1, decode_steps)
    decode_tpot_ms = total_decode_ms / float(denom_steps)
    e2e_wall_ms = ttft_ms + total_decode_ms

    trace = {}
    if collect_trace:
        after = eng.get_telemetry()
        replays = after["cuda_graph_replays"] - before["cuda_graph_replays"]
        fallbacks = after["cg_eager_fallback_steps"] - before["cg_eager_fallback_steps"]
        if replays != (decode_steps if use_cuda_graph else 0) or fallbacks:
            raise RuntimeError(f"B1 graph replay mismatch: replays={replays}, fallback={fallbacks}")
        # Retain existing argmax outputs. Transfer only once, outside decode timing.
        outputs = torch.stack(token_columns, dim=1).cpu().tolist()
        trace = dict(output_token_ids=outputs, output_sha256=b1.digest(outputs),
                     step_lat_ms=step_lat_ms, cg_replays=replays, cg_eager_fallback_steps=fallbacks)

    # Release active requests cleanly if engine lacks reset_serving_state
    if not hasattr(eng, "reset_serving_state"):
        for rid in req_ids:
            try:
                eng.free_request(rid)
            except Exception:
                pass
        if use_shared:
            try:
                eng.free_request(0)
            except Exception:
                pass

    return {
        "ttft_ms": float(ttft_ms),
        "total_decode_ms": float(total_decode_ms),
        "decode_tpot_ms": float(decode_tpot_ms),
        "decode_tpot_p50_ms": float(_stats.median(step_lat_ms)) if step_lat_ms else float(decode_tpot_ms),
        "decode_tpot_p95_ms": float(sorted(step_lat_ms)[min(len(step_lat_ms) - 1, int(0.95 * len(step_lat_ms)))])
        if step_lat_ms
        else float(decode_tpot_ms),
        "e2e_wall_ms": float(e2e_wall_ms),
        "decode_steps": int(denom_steps),
        **trace,
    }


def run_local_benchmarks(
    args: argparse.Namespace,
    *,
    prompt_modes: Sequence[str],
    prompt_lens: Sequence[int],
    batches: Sequence[int],
    chunk_size: int,
    max_new_tokens: int,
    local_backends: Sequence[str],
    out_path: Path,
    done_keys: set,
    device: torch.device,
    dtype: torch.dtype,
    budget: WallBudget,
    warmup: int,
    iters: int,
    replay: Optional[b1.Replay] = None,
    loaded: Optional[tuple] = None,
) -> List[Dict[str, Any]]:
    import statistics as _stats

    records: List[Dict[str, Any]] = []
    if not local_backends:
        return records

    gpu_tag = getattr(args, "gpu_tag", None) or detect_gpu_tag()
    hw_params = get_ncu_calibrated_hw_params(gpu_tag)
    use_cg_requested = (device.type == "cuda") and (not bool(getattr(args, "local_enforce_eager", False)))

    if not args.synthetic and args.preset in b1.PRESETS and replay is None:
        raise ValueError("B1 must run through the checkpoint-verified entry point")
    model, base_cfg, conv_w, proj_w, _tok = loaded or load_shared_qwen3(
        args.model, device=device, dtype=dtype, synthetic=args.synthetic
    )
    try:
        for raw_pm in prompt_modes:
            pm = normalize_prompt_mode(raw_pm)
            for plen in prompt_lens:
                phys_size = 128 if (device.type == "cuda" and not args.synthetic and chunk_size >= 1024) else chunk_size
                sub = max(1, chunk_size // phys_size)
                for bsz in batches:
                    try:
                        prompts, pref_len, suf_len, priv_chunks = build_regime_prompts(
                            plen, bsz, prompt_mode=pm, chunk_size=chunk_size
                        )
                    except ValueError:
                        continue
                    p_tensors = [torch.tensor(p, device=device, dtype=torch.long) for p in prompts]
                    use_shared = pm != "disjoint" and pref_len > 0

                    for backend in local_backends:
                        if backend not in LOCAL_BACKEND_SPECS:
                            raise ValueError(
                                f"Unknown local backend {backend!r}; valid={sorted(LOCAL_BACKEND_SPECS)}"
                            )
                        bspec = LOCAL_BACKEND_SPECS[backend]
                        key = (args.preset, backend, plen, bsz, max_new_tokens, not use_cg_requested, pm)
                        if key in done_keys:
                            continue
                        if budget.check_exhausted(reserve_s=15.0):
                            return records

                        clear_cuda_memory()
                        decode_headroom = max(32, max_new_tokens + 32)
                        max_kv = plen + decode_headroom + 32
                        max_suf_total = suf_len + decode_headroom + 32
                        prefix_pages = (pref_len + phys_size - 1) // phys_size + 1 if pref_len > 0 else 0
                        suf_pages = (max_suf_total + phys_size - 1) // phys_size + 2
                        if use_shared:
                            pool_pages = max(16, prefix_pages + 2 + bsz * max(suf_pages, sub + 2) + 4)
                        else:
                            pool_pages = max(16, bsz * max(suf_pages, sub + 2) + 4)
                        max_pages_req = max(16, prefix_pages + suf_pages + 4)
                        anchor_pool_sz = (
                            max(4, 3)
                            if (bspec["promotion_policy"] == "always_dual" and not bspec["auto_promote_shared_prefix"])
                            else max(16, 1 + 2 + bsz + 4)
                        )
                        cfg = clone_config(
                            base_cfg,
                            chunk_size=chunk_size,
                            physical_page_size=phys_size,
                            max_batch_size=bsz,
                            anchor_pool_size=anchor_pool_sz,
                            page_pool_size=pool_pages,
                            max_pages_per_request=max_pages_req,
                            promotion_policy=str(bspec["promotion_policy"]),
                            cost_aware_mode=str(bspec["cost_aware_mode"]),
                            enable_vram_guard=bool(bspec["enable_vram_guard"]),
                            enable_pool_fasttrack_guard=bool(bspec["enable_pool_fasttrack_guard"]),
                            hw_bw_hbm_gbs=float(hw_params["bw_hbm_gbs"]),
                            hw_bw_l2_gbs=float(hw_params["bw_l2_gbs"]),
                            hw_rho_l2=float(hw_params["rho_l2"]),
                            hw_t_launch_ms=float(hw_params["t_launch_ms"]),
                            t_promo_intercept_ms=float(hw_params["t_promo_intercept_ms"]),
                            t_promo_slope_ms_per_chunk=float(hw_params["t_promo_slope_ms_per_chunk"]),
                            promo_latency_ms=float(hw_params["seed_promo_latency_ms"]),
                            hw_num_ttt_layers=int(base_cfg.num_ttt_layers),
                            split_t=recommended_split_t(bsz),
                        )
                        eng: Optional[Qwen3DualPageEngine] = None
                        try:
                            eng = Qwen3DualPageEngine(
                                model=model,
                                config=cfg,
                                conv_w_layers=conv_w,
                                proj_w_layers=proj_w,
                                backend=str(bspec["engine_backend"]),
                                max_kv_len=max_kv,
                                device=device,
                                dtype=dtype,
                                shared_prefix_only=use_shared,
                                static_kv_max_seq_len=(pref_len + 64) if use_shared else None,
                            )
                            if use_shared:
                                eng.register_shared_prefix_cache(max_suffix_len=max_suf_total)

                            # Capture fair CUDA Graph for this batch size on CUDA when supported
                            actual_cg = False
                            if use_cg_requested:
                                try:
                                    # Pre-run 1 warmup continuous trial to JIT compile kernels & verify bucket capture
                                    _run_one_local_continuous_trial(
                                        eng,
                                        prompt_mode=pm,
                                        prefix_len=pref_len,
                                        suffix_len=suf_len,
                                        p_tensors=p_tensors,
                                        bsz=bsz,
                                        max_new_tokens=min(4, max_new_tokens),
                                        auto_promote_shared_prefix=bool(bspec["auto_promote_shared_prefix"]),
                                        use_cuda_graph=False,
                                        device=device,
                                    )
                                    if hasattr(eng, "capture_bucketed_decode_graphs"):
                                        eng.capture_bucketed_decode_graphs(
                                            buckets=(bsz,),
                                            use_shared_kv=use_shared,
                                        )
                                        actual_cg = True
                                except Exception:
                                    if replay is not None:
                                        raise
                                    actual_cg = False
                                if replay is not None and not actual_cg:
                                    raise RuntimeError("B1 CUDA Graph capture unavailable")
                            else:
                                # Unmeasured warmup trial (CPU/Eager)
                                for _ in range(max(1, warmup)):
                                    _run_one_local_continuous_trial(
                                        eng,
                                        prompt_mode=pm,
                                        prefix_len=pref_len,
                                        suffix_len=suf_len,
                                        p_tensors=p_tensors,
                                        bsz=bsz,
                                        max_new_tokens=min(4, max_new_tokens),
                                        auto_promote_shared_prefix=bool(bspec["auto_promote_shared_prefix"]),
                                        use_cuda_graph=False,
                                        device=device,
                                    )

                            if device.type == "cuda":
                                torch.cuda.synchronize(device)
                                torch.cuda.reset_peak_memory_stats(device)

                            trial_rows: List[Dict[str, Any]] = []
                            n_runs = max(1, int(iters))
                            for _ in range(n_runs):
                                tr_res = _run_one_local_continuous_trial(
                                    eng,
                                    prompt_mode=pm,
                                    prefix_len=pref_len,
                                    suffix_len=suf_len,
                                    p_tensors=p_tensors,
                                    bsz=bsz,
                                    max_new_tokens=max_new_tokens,
                                    auto_promote_shared_prefix=bool(bspec["auto_promote_shared_prefix"]),
                                    use_cuda_graph=actual_cg,
                                    device=device,
                                    collect_trace=replay is not None,
                                )
                                trial_rows.append(tr_res)

                            ttft_med = float(_stats.median([r["ttft_ms"] for r in trial_rows]))
                            dec_tpot_med = float(_stats.median([r["decode_tpot_ms"] for r in trial_rows]))
                            dec_tpot_p95 = float(_stats.median([r["decode_tpot_p95_ms"] for r in trial_rows]))
                            e2e_wall_med = float(_stats.median([r["e2e_wall_ms"] for r in trial_rows]))
                            decode_tok_s = round((bsz * 1000.0) / dec_tpot_med, 2) if dec_tpot_med > 0.0 else 0.0
                            e2e_tok_s = (
                                round((bsz * max_new_tokens * 1000.0) / e2e_wall_med, 2)
                                if e2e_wall_med > 0.0
                                else 0.0
                            )
                            vram_bd = extract_vram_breakdown(eng)
                            spills_info = extract_kernel_spills()
                            cg_stats = eng.get_telemetry() if hasattr(eng, "get_telemetry") else {}
                            rec: Dict[str, Any] = {
                                "preset": args.preset,
                                "backend": backend,
                                "engine_backend": str(bspec["engine_backend"]),
                                "promotion_policy": str(bspec["promotion_policy"]),
                                "model": args.model,
                                "synthetic": bool(args.synthetic),
                                "prompt_mode": pm,
                                "prefix_len": int(pref_len),
                                "suffix_len": int(suf_len),
                                "private_chunks": priv_chunks,
                                "prompt_len": int(plen),
                                "batch_size": int(bsz),
                                "chunk_size": int(chunk_size),
                                "physical_page_size": int(phys_size),
                                "max_new_tokens": int(max_new_tokens),
                                "decode_steps": int(max(1, max_new_tokens - 1)),
                                "throughput_tok_s": decode_tok_s,
                                "decode_tok_s": decode_tok_s,
                                "e2e_tok_s": e2e_tok_s,
                                "e2e_wall_ms": round(e2e_wall_med, 4),
                                "ttft_ms": round(ttft_med, 4),
                                "decode_tpot_ms": round(dec_tpot_med, 4),
                                "tpot_ms": round(dec_tpot_med, 4),
                                "tpot_p95_ms": round(dec_tpot_p95, 4),
                                "tpot_source": f"real_continuous_decode_{max(1, max_new_tokens - 1)}steps",
                                "peak_vram_mb": round(get_peak_vram_mb(), 2),
                                "process_total_vram_mb": _query_process_vram_mb(),
                                "pllm_ttt_state_bytes": _estimate_local_ttt_state_bytes(eng),
                                "torch_version": torch.__version__,
                                "vllm_version": None,
                                "pllm_git_commit": None,
                                "gpu_memory_utilization": None,
                                "enforce_eager": not actual_cg,
                                "cuda_graphs_mode": "bucketed_cuda_graph" if actual_cg else "eager_pytorch_local",
                                "cg_replay_frac": float(cg_stats.get("cg_replay_frac", 1.0 if actual_cg else 0.0)),
                                "n_spills": int(spills_info["max_n_spills"]),
                                "actual_path": extract_actual_path(eng),
                                **vram_bd,
                                "status": "ok",
                            }
                            if replay is not None:
                                replay.append(rec, prompts, trial_rows)
                            else:
                                append_jsonl(out_path, rec)
                            records.append(rec)
                            done_keys.add(key)
                        except Exception as exc:
                            if replay is not None:
                                # Preserve the failed attempt in the invocation ledger.
                                # An OOM or fallback must never become a completed cell.
                                raise
                            if is_oom_error(exc):
                                rec = {
                                    "preset": args.preset,
                                    "backend": backend,
                                    "model": args.model,
                                    "prompt_mode": pm,
                                    "prefix_len": int(pref_len),
                                    "suffix_len": int(suf_len),
                                    "private_chunks": priv_chunks,
                                    "prompt_len": int(plen),
                                    "batch_size": int(bsz),
                                    "chunk_size": int(chunk_size),
                                    "max_new_tokens": int(max_new_tokens),
                                    "enforce_eager": False,
                                    "status": "oom",
                                    "error": str(exc)[:300],
                                }
                                append_jsonl(out_path, rec)
                                records.append(rec)
                                done_keys.add(key)
                            else:
                                raise
                        finally:
                            if eng is not None:
                                eng.close()
                                eng = None
                            import gc as _gc
                            _gc.collect()
                            clear_cuda_memory()
    finally:
        release_model_obj(model)
        del model, conv_w, proj_w
        clear_cuda_memory()
    return records


def run_upstream_benchmarks(
    args: argparse.Namespace,
    *,
    prompt_modes: Sequence[str],
    prompt_lens: Sequence[int],
    batches: Sequence[int],
    chunk_size: int,
    max_new_tokens: int,
    pllm_dtypes: Sequence[str],
    out_path: Path,
    done_keys: set,
    device: torch.device,
    budget: WallBudget,
    snapshot: Optional[str] = None,
    provenance: Optional[dict] = None,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    if not pllm_dtypes:
        return records

    # INC-027 iron rule: parent MUST NOT have initialized CUDA (0 B VRAM) before launching upstream pLLM!
    if device.type == "cuda" and (not args.synthetic) and torch.cuda.is_available() and torch.cuda.is_initialized():
        raise RuntimeError(
            "INC-027 violation: parent process already initialized CUDA before spawning upstream pLLM v0.6.0 "
            "subprocesses. Upstream pLLM MUST execute first in clean subprocesses with 0 B parent VRAM."
        )

    venv_dir = Path(args.pllm_venv)
    venv_py = venv_dir / "bin" / "python"
    pllm_repo_dir = Path(args.pllm_repo_dir)
    enforce_eager = bool(args.pllm_enforce_eager)

    if args.synthetic or device.type != "cuda":
        for raw_pm in prompt_modes:
            pm = normalize_prompt_mode(raw_pm)
            for pdt in pllm_dtypes:
                backend_name = f"upstream_pllm_{pdt}"
                for plen in prompt_lens:
                    for bsz in batches:
                        key = (args.preset, backend_name, plen, bsz, max_new_tokens, enforce_eager, pm)
                        if key in done_keys:
                            continue
                        mem_util = _adaptive_pllm_gpu_mem_util(bsz, args.pllm_gpu_mem_util)
                        rec = {
                            "preset": args.preset,
                            "backend": backend_name,
                            "model": args.model,
                            "synthetic": bool(args.synthetic),
                            "prompt_mode": pm,
                            "prompt_len": plen,
                            "chunk_size": chunk_size,
                            "batch_size": bsz,
                            "max_new_tokens": max_new_tokens,
                            "decode_steps": max(1, max_new_tokens - 1),
                            "gpu_memory_utilization": mem_util,
                            "enforce_eager": enforce_eager,
                            "cuda_graphs_mode": "eager_fallback" if enforce_eager else "auto",
                            "pllm_extra": args.pllm_extra,
                            "pllm_explain": None,
                            "pllm_ttt_state_bytes": 0,
                            "vllm_version": None,
                            "torch_version": torch.__version__,
                            "pllm_git_commit": None,
                            "throughput_tok_s": None,
                            "decode_tok_s": None,
                            "e2e_tok_s": None,
                            "ttft_ms": None,
                            "decode_tpot_ms": None,
                            "tpot_ms": None,
                            "peak_vram_mb": 0.0,
                            "process_total_vram_mb": 0.0,
                            "status": "skipped_cpu",
                            "reason": "Synthetic/CPU mode skips installing vLLM & LinesHogan/pLLM.",
                        }
                        append_jsonl(out_path, rec)
                        records.append(rec)
                        done_keys.add(key)
        return records

    install_notes: List[str] = []
    if args.install_upstream:
        ok, err_txt, install_notes = _ensure_upstream_pllm_venv(
            venv_dir, pllm_repo_dir, pllm_extra=args.pllm_extra
        )
        if not ok:
            if snapshot:
                raise RuntimeError("B1 upstream installation failed")
            for raw_pm in prompt_modes:
                pm = normalize_prompt_mode(raw_pm)
                for pdt in pllm_dtypes:
                    backend_name = f"upstream_pllm_{pdt}"
                    for plen in prompt_lens:
                        for bsz in batches:
                            rec = {
                                "preset": args.preset,
                                "backend": backend_name,
                                "model": args.model,
                                "prompt_mode": pm,
                                "prompt_len": plen,
                                "chunk_size": chunk_size,
                                "batch_size": bsz,
                                "max_new_tokens": max_new_tokens,
                                "enforce_eager": enforce_eager,
                                "status": "install_failed",
                                "error_stderr": err_txt,
                            }
                            append_jsonl(out_path, rec)
                            records.append(rec)
            return records

    if not venv_py.exists():
        if snapshot:
            raise RuntimeError("B1 missing upstream virtual environment")
        for raw_pm in prompt_modes:
            pm = normalize_prompt_mode(raw_pm)
            for pdt in pllm_dtypes:
                backend_name = f"upstream_pllm_{pdt}"
                for plen in prompt_lens:
                    for bsz in batches:
                        rec = {
                            "preset": args.preset,
                            "backend": backend_name,
                            "model": args.model,
                            "prompt_mode": pm,
                            "prompt_len": plen,
                            "chunk_size": chunk_size,
                            "batch_size": bsz,
                            "max_new_tokens": max_new_tokens,
                            "enforce_eager": enforce_eager,
                            "status": "incompatible",
                            "error_stderr": f"Isolated venv not found at {venv_py}. Pass --install-upstream to provision it.",
                        }
                        append_jsonl(out_path, rec)
                        records.append(rec)
        return records

    pllm_git_commit = "unknown"
    if pllm_repo_dir.exists():
        try:
            pllm_git_commit = subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=str(pllm_repo_dir),
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip() or "unknown"
        except Exception:
            pllm_git_commit = "unknown"

    for raw_pm in prompt_modes:
        pm = normalize_prompt_mode(raw_pm)
        for pdt in pllm_dtypes:
            backend_name = f"upstream_pllm_{pdt}"
            for plen in prompt_lens:
                for bsz in batches:
                    key = (args.preset, backend_name, plen, bsz, max_new_tokens, enforce_eager, pm)
                    if key in done_keys:
                        continue
                    rem = budget.remaining_s()
                    if rem is not None and rem < 45.0:
                        budget.exhausted_flag = True
                        return records
                    mem_util = _adaptive_pllm_gpu_mem_util(bsz, args.pllm_gpu_mem_util)
                    timeout_s = int(min(300, rem)) if rem is not None else 300
                    res = _run_upstream_subprocess(
                        venv_py=venv_py,
                        pllm_git_commit=pllm_git_commit,
                        model_name=snapshot or args.model,
                        pllm_dtype=pdt,
                        prompt_len=plen,
                        batch_size=bsz,
                        max_new_tokens=max_new_tokens,
                        prompt_mode=pm,
                        chunk_size=chunk_size,
                        gpu_mem_util=mem_util,
                        enforce_eager=enforce_eager,
                        cuda_visible_devices=args.cuda_visible_devices,
                        timeout_s=timeout_s,
                    )
                    if res.get("status") == "skipped_budget":
                        budget.exhausted_flag = True
                        return records
                    if snapshot and res.get("status") not in ("ok", "oom"):
                        raise RuntimeError("B1 upstream returned an invalid measurement")
                    rec = {
                        "preset": args.preset,
                        "backend": backend_name,
                        "model": args.model,
                        "pllm_extra": args.pllm_extra,
                        "install_notes": install_notes[-3:] if install_notes else [],
                        **res,
                        **(provenance or {}),
                    }
                    append_jsonl(out_path, rec)
                    records.append(rec)
                    done_keys.add(key)
    return records


def _load_completed_keys_excluding_budget_skips(path: Path, key_fields: Sequence[str]) -> set:
    if not path.exists():
        return set()
    done = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("status") == "skipped_budget":
            continue
        done.add(tuple(rec.get(k) for k in key_fields))
    return done


def _strict_b1(args, *, prompt_modes, prompt_lens, batches, local_backends, pllm_dtypes,
               chunk_size, max_new_tokens, warmup, iters):
    """Keep the local replay and subprocess-only upstream in distinct locked directories."""
    b1.validate_model(args.model)
    if args.revision not in (None, b1.REVISION):
        raise ValueError(f"B1 requires --revision {b1.REVISION}")
    if args.skip_upstream == args.skip_local:
        raise ValueError("Run B1 in two separate --out-dir directories: --skip-local for "
                         "upstream only and --skip-upstream for the checkpoint-verified replay")
    if args.synthetic or args.device != "cuda" or args.dtype != "bfloat16":
        raise ValueError("B1 requires real CUDA BF16 inference")
    presets = {"blackwell_b1": "g4", "g4_b1": "g4", "a100_b1": "a100", "l4_gate": "l4"}
    tag = presets.get(args.preset)
    if tag is None or args.gpu_tag not in (None, tag):
        raise ValueError("B1 GPU tag and preset must agree")
    args.gpu_tag = tag
    if (chunk_size, max_new_tokens, warmup, iters) != (1024, 64, 1, 2 if tag == "l4" else 3):
        raise ValueError("B1 timing configuration differs from the fixed preset")
    if set(local_backends) - set(b1.BACKENDS):
        raise ValueError("Unexpected B1 local backend")
    if args.local_enforce_eager and prompt_modes != ["disjoint"]:
        raise ValueError("Shared B1 cells must use CUDA Graphs")
    for vals in (prompt_modes, prompt_lens, batches, local_backends or pllm_dtypes):
        if not vals or len(set(vals)) != len(vals):
            raise ValueError("Empty or duplicate B1 selection")
    if min(batches) <= 0 or min(prompt_lens) <= 0 or any(
        m != "disjoint" and min(prompt_lens) <= int(m[-1]) * chunk_size for m in prompt_modes
    ):
        raise ValueError("Invalid B1 prompt or batch shape")
    directory = Path(args.out_dir)
    role = "upstream" if args.skip_local else "local"
    eager = args.pllm_enforce_eager if args.skip_local else args.local_enforce_eager
    config = dict(model=args.model, model_revision=b1.REVISION, preset=args.preset,
                  role=role, dtype=args.dtype, gpu_tag=tag, chunk_size=chunk_size,
                  max_new_tokens=max_new_tokens, warmup=warmup, iters=iters,
                  synthetic=False, enforce_eager=eager, source_sha256=b1.source_digest())
    if args.skip_local:
        config.update(pllm_extra=args.pllm_extra, pllm_gpu_mem_util=args.pllm_gpu_mem_util)
    else:
        config.update(physical_page_size=128)
    selection = dict(prompt_modes=prompt_modes, prompt_lens=prompt_lens, batches=batches,
                     local_backends=local_backends, pllm_dtypes=pllm_dtypes, resume=args.resume,
                     max_batch_seconds=args.max_batch_seconds, skip_upstream=args.skip_upstream,
                     skip_local=args.skip_local, **config)
    device = torch.device("cuda")
    with b1.locked_output(directory, args.resume) as old:
        if old is not None and any(old.get(k) != v for k, v in config.items()):
            raise ValueError("B1 manifest differs from requested configuration")
        if not torch.cuda.is_available():
            raise RuntimeError("B1 requires a CUDA device")
        if not args.skip_local and detect_gpu_tag() != tag:
            raise RuntimeError("Detected GPU does not match B1 preset")
        budget = WallBudget(args.max_batch_seconds or 480.0)
        snapshot, revision = b1.resolve_snapshot(args.revision)
        if revision != b1.REVISION:
            raise ValueError("Unexpected B1 model snapshot")
        if args.skip_local:
            # CPU-only adapter validation before the isolated child starts.
            from dualpage import load_ttt_weights_from_checkpoint
            conv, proj = load_ttt_weights_from_checkpoint(
                snapshot, b1.LAYERS, device=torch.device("cpu"), dtype=torch.bfloat16)
            weights = b1.verify_weights(conv, proj, b1.LAYERS)
        else:
            loaded = load_shared_qwen3(snapshot, device=device, dtype=torch.bfloat16, strict_ttt=True)
            _, cfg, conv, proj, _tok = loaded
            weights = b1.verify_weights(conv, proj, cfg.ttt_layers)
        config.update(weights)
        with b1.invocation(directory, old, config, selection) as replay:
            done = replay.completed()
            common = dict(prompt_modes=prompt_modes, prompt_lens=prompt_lens, batches=batches,
                          chunk_size=chunk_size, max_new_tokens=max_new_tokens,
                          out_path=directory / b1.RECORDS, done_keys=done, device=device, budget=budget)
            if args.skip_local:
                rows = run_upstream_benchmarks(
                    args, **common, pllm_dtypes=pllm_dtypes, snapshot=snapshot,
                    provenance=dict(replay.identity, run_id=replay.run_id))
                replay.count = len(rows)
            else:
                run_local_benchmarks(args, **common, dtype=torch.bfloat16, local_backends=local_backends,
                                     warmup=warmup, iters=iters, replay=replay, loaded=loaded)
            summary = dict(meta=collect_run_metadata({"args": selection, "run_id": replay.run_id}),
                           newly_written=replay.count, total_records=len(done),
                           budget=budget.to_dict(), budget_exhausted=budget.exhausted_flag,
                           config_sha256=replay.identity["config_sha256"])
            write_json(directory / f"r3_pllm_head2head_meta_{args.preset}.json", summary)
            print(f"[B1:{role}] newly_written={replay.count} total={len(done)} "
                  f"exhausted={budget.exhausted_flag} run_id={replay.run_id}", flush=True)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="DualPage Round 3/6: Upstream LinesHogan/pLLM v0.6.0 Head-to-Head")
    parser.add_argument("--model", type=str, default=b1.MODEL_ID)
    parser.add_argument("--strict-b1", action="store_true",
                        help="Pin and verify the checkpoint and record per-trial evidence (automatic for B1 presets)")
    parser.add_argument("--revision", help="Pinned HF commit for the B1 replay")
    parser.add_argument(
        "--preset",
        type=str,
        default="cpu_smoke" if not torch.cuda.is_available() else "l4_gate",
        choices=("cpu_smoke", "l4_gate", "a100_control", "a100_b1", "blackwell_b1", "g4_b1", "h100_marathon"),
    )
    parser.add_argument("--gpu-tag", type=str, default=None, choices=("l4", "a100", "g4"))
    parser.add_argument("--prompt-lens", type=str, default=None, help="Comma-separated equal total prompt lengths")
    parser.add_argument("--batches", type=str, default=None, help="Comma-separated batch sizes")
    parser.add_argument(
        "--prompt-mode",
        type=str,
        default="pc=0",
        choices=VALID_PROMPT_MODES,
        help="Single equal-total-length regime (default: pc=0; overridden if --prompt-modes is passed).",
    )
    parser.add_argument(
        "--prompt-modes",
        type=str,
        default=None,
        help="Optional comma-separated regimes from {disjoint,pc=0,pc=1,pc=2} (e.g. 'disjoint,pc=0,pc=1,pc=2').",
    )
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument(
        "--local-backends",
        type=str,
        default="dp_ca_skirental,dualpage_autopromo,dualpage_always_dual,cow_pllm_fp32,cow_rw_ttt_bf16",
    )
    parser.add_argument("--local-enforce-eager", action="store_true", help="Force local engines onto Eager instead of fair CG")
    parser.add_argument("--pllm-dtypes", type=str, default="fp32,bf16")
    parser.add_argument("--skip-upstream", action="store_true")
    parser.add_argument("--skip-local", action="store_true")
    parser.add_argument("--pllm-venv", type=str, default="/content/pllm_venv")
    parser.add_argument("--pllm-repo-dir", type=str, default="/content/pLLM_upstream")
    parser.add_argument("--pllm-extra", type=str, default="auto", choices=("auto", "vllm032", "vllm034"))
    parser.add_argument("--pllm-gpu-mem-util", type=float, default=None, help="Override adaptive gpu_memory_utilization (default: 0.48/0.40/0.35)")
    parser.add_argument("--pllm-enforce-eager", action="store_true", help="Disable pLLM CUDA graphs (cuda_graphs=False) diagnostic fallback")
    parser.add_argument("--install-upstream", action="store_true")
    parser.add_argument("--cuda-visible-devices", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default="results/round3/pllm_head2head")
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--iters", type=int, default=None)
    parser.add_argument("--max-batch-seconds", "--wall-budget-s", dest="max_batch_seconds", type=float, default=0.0)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    args = parser.parse_args(argv)

    defaults = _preset_defaults(args.preset)
    prompt_lens = parse_int_list(args.prompt_lens, defaults["prompt_lens"])
    batches = parse_int_list(args.batches, defaults["batches"])
    prompt_modes = (
        [normalize_prompt_mode(m) for m in parse_str_list(args.prompt_modes, [])]
        if args.prompt_modes
        else [normalize_prompt_mode(args.prompt_mode)]
    )
    chunk_size = int(args.chunk_size if args.chunk_size is not None else defaults["chunk_size"])
    max_new_tokens = int(args.max_new_tokens if args.max_new_tokens is not None else defaults["max_new_tokens"])
    warmup = int(args.warmup if args.warmup is not None else defaults["warmup"])
    iters = int(args.iters if args.iters is not None else defaults["iters"])
    local_backends = [] if args.skip_local else parse_str_list(args.local_backends, [])
    pllm_dtypes = [] if args.skip_upstream else [d.lower() for d in parse_str_list(args.pllm_dtypes, [])]
    for pdt in pllm_dtypes:
        if pdt not in ("fp32", "bf16"):
            raise ValueError(f"Unsupported --pllm-dtypes entry {pdt!r}; expected 'fp32' or 'bf16'")

    if args.strict_b1 or args.preset in b1.PRESETS or args.revision is not None:
        return _strict_b1(args, prompt_modes=prompt_modes, prompt_lens=prompt_lens,
                          batches=batches, local_backends=local_backends, pllm_dtypes=pllm_dtypes,
                          chunk_size=chunk_size, max_new_tokens=max_new_tokens, warmup=warmup, iters=iters)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / b1.MANIFEST).exists():
        raise ValueError("A B1 replay directory cannot accept legacy or synthetic runs")
    rec_path = out_dir / "r3_pllm_head2head_records.jsonl"
    key_fields = ("preset", "backend", "prompt_len", "batch_size", "max_new_tokens", "enforce_eager", "prompt_mode")
    done_keys = _load_completed_keys_excluding_budget_skips(rec_path, key_fields) if args.resume else set()

    device = torch.device(args.device)
    dtype = dtype_from_str(args.dtype)
    budget = WallBudget(args.max_batch_seconds if args.max_batch_seconds > 0 else (480.0 if device.type == "cuda" else 0.0))

    new_records: List[Dict[str, Any]] = []
    # INC-027: Run upstream pLLM subprocesses FIRST (before parent initializes CUDA) so parent holds 0 B VRAM.
    if pllm_dtypes and not budget.check_exhausted(reserve_s=5.0):
        new_records.extend(
            run_upstream_benchmarks(
                args,
                prompt_modes=prompt_modes,
                prompt_lens=prompt_lens,
                batches=batches,
                chunk_size=chunk_size,
                max_new_tokens=max_new_tokens,
                pllm_dtypes=pllm_dtypes,
                out_path=rec_path,
                done_keys=done_keys,
                device=device,
                budget=budget,
            )
        )
    if local_backends and not budget.check_exhausted(reserve_s=5.0):
        new_records.extend(
            run_local_benchmarks(
                args,
                prompt_modes=prompt_modes,
                prompt_lens=prompt_lens,
                batches=batches,
                chunk_size=chunk_size,
                max_new_tokens=max_new_tokens,
                local_backends=local_backends,
                out_path=rec_path,
                done_keys=done_keys,
                device=device,
                dtype=dtype,
                budget=budget,
                warmup=warmup,
                iters=iters,
            )
        )
        clear_cuda_memory()

    all_records: List[Dict[str, Any]] = []
    if rec_path.exists():
        for line in rec_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                all_records.append(json.loads(line))

    summary = {
        "meta": collect_run_metadata({"args": vars(args)}),
        "prompt_modes": prompt_modes,
        "prompt_lens": prompt_lens,
        "batches": batches,
        "chunk_size": chunk_size,
        "max_new_tokens": max_new_tokens,
        "decode_steps": max(1, max_new_tokens - 1),
        "newly_written": len(new_records),
        "total_records": len(all_records),
        "oom_boundaries": _compute_oom_boundaries(all_records),
        "budget": budget.to_dict(),
        "budget_exhausted": budget.exhausted_flag,
        "kernel_telemetry": get_kernel_telemetry(),
        "n_spills": extract_kernel_spills()["max_n_spills"],
    }
    write_json(out_dir / f"r3_pllm_head2head_meta_{args.preset}.json", summary)
    print(
        f"[R3:pLLM-H2H:{args.preset}] Done modes={prompt_modes} newly_written={len(new_records)} "
        f"total={len(all_records)} exhausted={budget.exhausted_flag} "
        f"elapsed={budget.elapsed_s():.2f}s -> {out_dir}"
    )


if __name__ == "__main__":
    main()
