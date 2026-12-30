"""Shared utilities for DualPage experiments: L1-L4 logging, timing, resume, and VRAM hygiene."""

from __future__ import annotations

import gc
import gzip
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

import torch

# Ensure `src/` is importable when running scripts directly
REPO_DUALPAGE_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_DUALPAGE_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


# Reference theoretical peak HBM bandwidth (GB/s) by GPU substring
GPU_PEAK_BW_GBS: List[Tuple[str, float]] = [
    ("H100 SXM", 3350.0),
    ("H100 PCIe", 2000.0),
    ("H100", 3350.0),
    ("H200", 4800.0),
    ("B200", 8000.0),
    ("RTX PRO 6000", 1792.0),
    ("A100-SXM4-80GB", 2039.0),
    ("A100-SXM4-40GB", 1555.0),
    ("A100-PCIE-40GB", 1555.0),
    ("A100", 1555.0),
    ("L40S", 864.0),
    ("L4", 300.0),
    ("T4", 320.0),
    ("V100", 900.0),
]


def get_gpu_peak_bw_gbs(gpu_name: str) -> Optional[float]:
    upper = gpu_name.upper()
    for pat, bw in GPU_PEAK_BW_GBS:
        if pat.upper() in upper:
            return bw
    return None


def get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_DUALPAGE_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if out:
            return out
    except Exception:
        pass
    env_commit = os.environ.get("DUALPAGE_GIT_COMMIT", "").strip()
    if env_commit:
        return env_commit
    commit_file = REPO_DUALPAGE_ROOT / ".git_commit"
    if commit_file.is_file():
        try:
            file_commit = commit_file.read_text(encoding="utf-8").strip()
            if file_commit:
                return file_commit
        except Exception:
            pass
    return "unknown"


def collect_run_metadata(extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """L4 reproducibility metadata."""
    meta: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    try:
        import triton

        meta["triton_version"] = triton.__version__
    except Exception:
        meta["triton_version"] = None
    try:
        import transformers

        meta["transformers_version"] = transformers.__version__
    except Exception:
        meta["transformers_version"] = None

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        name = torch.cuda.get_device_name(0)
        meta["gpu_name"] = name
        meta["gpu_sm_count"] = int(props.multi_processor_count)
        meta["gpu_vram_gb"] = round(props.total_memory / (1024 ** 3), 2)
        meta["gpu_compute_cap"] = f"{props.major}.{props.minor}"
        meta["gpu_peak_bw_gbs"] = get_gpu_peak_bw_gbs(name)
    else:
        meta["gpu_name"] = "cpu"
        meta["gpu_peak_bw_gbs"] = None

    if extra:
        meta.update(extra)
    return meta


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())


def append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    """Append one JSONL record with flush + fsync for preemption resilience."""
    ensure_dir(path.parent)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def append_jsonl_gz(path: Path, record: Dict[str, Any]) -> None:
    """Append one JSONL record to a gzip-compressed file (L2/L3 full logs)."""
    ensure_dir(path.parent)
    with gzip.open(path, "at", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_completed_keys(path: Path, key_fields: Iterable[str]) -> Set[Tuple[Any, ...]]:
    """Read existing JSONL file and return set of completed config key tuples for resume."""
    keys: Set[Tuple[Any, ...]] = set()
    fields = list(key_fields)
    if not path.exists():
        return keys
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                keys.add(tuple(rec.get(k) for k in fields))
            except json.JSONDecodeError:
                continue
    return keys


def clear_cuda_memory() -> None:
    """Cleanly free memory and reset peak alloc counters between distinct configs (INC-012)."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def get_peak_vram_mb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.max_memory_allocated()) / (1024.0 ** 2)


def get_current_vram_mb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.memory_allocated()) / (1024.0 ** 2)


def measure_latency_ms(
    fn: Callable[[], Any],
    *,
    warmup: int = 5,
    iters: int = 25,
    use_cuda_events: Optional[bool] = None,
) -> Dict[str, float]:
    """Measure per-iteration latency (mean, median, p95, min) with real CUDA events or perf_counter."""
    is_cuda = torch.cuda.is_available() if use_cuda_events is None else use_cuda_events
    for _ in range(warmup):
        fn()
    if is_cuda:
        torch.cuda.synchronize()

    samples_ms: List[float] = []
    if is_cuda:
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        for _ in range(iters):
            start_ev.record()
            fn()
            end_ev.record()
            torch.cuda.synchronize()
            samples_ms.append(float(start_ev.elapsed_time(end_ev)))
    else:
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            samples_ms.append((time.perf_counter() - t0) * 1000.0)

    samples_sorted = sorted(samples_ms)
    n = len(samples_sorted)
    mean_ms = sum(samples_sorted) / max(1, n)
    median_ms = samples_sorted[n // 2]
    p95_ms = samples_sorted[min(n - 1, int(0.95 * n))]
    return {
        "mean_ms": round(mean_ms, 5),
        "median_ms": round(median_ms, 5),
        "p95_ms": round(p95_ms, 5),
        "min_ms": round(samples_sorted[0], 5),
        "iters": iters,
    }


def detect_degeneration(
    token_ids: List[int],
    eos_token_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute generation health diagnostics (eos_rate, repetition, degeneration)."""
    if not token_ids:
        return {
            "num_tokens": 0,
            "eos_rate": 0.0,
            "unique_ratio": 0.0,
            "max_repeat_run": 0,
            "is_degenerate": True,
        }
    eos_count = sum(1 for t in token_ids if eos_token_id is not None and t == eos_token_id)
    unique_ratio = len(set(token_ids)) / float(len(token_ids))

    max_run = 1
    cur_run = 1
    for i in range(1, len(token_ids)):
        if token_ids[i] == token_ids[i - 1]:
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
        else:
            cur_run = 1

    # Flag degenerate if severe token collapse occurs on non-trivial generations
    is_degenerate = (len(token_ids) >= 16 and (unique_ratio < 0.15 or max_run >= 12))
    return {
        "num_tokens": len(token_ids),
        "eos_rate": round(eos_count / float(len(token_ids)), 4),
        "unique_ratio": round(unique_ratio, 4),
        "max_repeat_run": max_run,
        "is_degenerate": is_degenerate,
    }
