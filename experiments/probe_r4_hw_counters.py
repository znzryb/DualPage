"""Round 4 L4 Hardware Counter & Profiling Permission Probe for DualPage.

Implements "Hardware-Measured Only" pre-flight verification on a real
CUDA GPU (starting with Colab L4) before committing large-GPU CU budgets.

Key QC invariants enforced by this script:
1. Hard GPU pre-flight check: requires `torch.cuda.is_available()` and real Triton
   `FlashDualTTT` kernel execution (`backend == "triton_cuda"`). Never silently
   falls back to CPU, PyTorch reference, or analytic bandwidth estimates.
2. Strict measurement mode tagging on every JSONL record:
   - `clean_timing`: zero profiler attached, CUDA event timing only.
   - `hw_counter`: dedicated profiling / hardware telemetry pass.
   - `analytic_bound`: theoretical workload byte reference only (never overwrites
     or backfills hardware-measured fields).
3. Explicit `not_collected` reporting: if a tool or hardware counter path fails
   (e.g., `ERR_NVGPUCTRPERM`, missing `CAP_SYS_ADMIN`, missing binary), records
   `status="not_collected"`, `error_code`, and truncated `raw_stderr_snippet`, with
   hardware metric values set strictly to `None`.
4. Four independent hardware telemetry/profiling paths probed on the REAL
   `FlashDualTTT` Triton kernel (both eager and 2-Graph CUDA Graph replay):
   (1) Nsight Compute (`ncu`): targeted counters + roofline/basic set + CUDA Graph.
   (2) Triton Proton (`triton.profiler`): decoupled Pass A (`clean_timing`) vs
       Pass B (`hw_counter`), `.hatchet` verification, overhead inflation ratio,
       and isolated PC sampling probe.
   (3) CUPTI / `nsys` / `torch.profiler`: `nsys` kernel trace, `nsys` GPU metrics
       permission check, and `torch.profiler` CUDA activity check.
   (4) NVML (`pynvml` / `nvidia-smi`): active-burst power/SM/mem/clock/temp/VRAM
       sampling + `nvidia-smi -lgc` clock-lock permission check (with guaranteed
       `-rgc` reset if locking succeeds).

Outputs (< 1 MB compact audit artifacts into `--out-dir`):
- `probe_summary.json`
- `probe_records.jsonl`
- `raw_diagnostics.json`
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import glob
import inspect
import io
import json
import math
import os
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

# Ensure DualPage `src/` and `experiments/` are importable when run directly.
SCRIPT_DIR = Path(__file__).resolve().parent
DUALPAGE_ROOT = SCRIPT_DIR.parent
SRC_DIR = DUALPAGE_ROOT / "src"
for _p in (str(SRC_DIR), str(SCRIPT_DIR / "src"), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import torch
except Exception:  # pragma: no cover - allows pure-Python offline unit tests
    torch = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Constants & QC Schema Contract
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "dualpage_r4_hw_probe_v1"

MEASUREMENT_MODE_CLEAN_TIMING = "clean_timing"
MEASUREMENT_MODE_HW_COUNTER = "hw_counter"
MEASUREMENT_MODE_ANALYTIC_BOUND = "analytic_bound"
VALID_MEASUREMENT_MODES = frozenset(
    {
        MEASUREMENT_MODE_CLEAN_TIMING,
        MEASUREMENT_MODE_HW_COUNTER,
        MEASUREMENT_MODE_ANALYTIC_BOUND,
    }
)

STATUS_COLLECTED = "collected"
STATUS_NOT_COLLECTED = "not_collected"
STATUS_REFERENCE_ONLY = "reference_only"
VALID_STATUSES = frozenset(
    {STATUS_COLLECTED, STATUS_NOT_COLLECTED, STATUS_REFERENCE_ONLY}
)

# Canonical hardware-measured metric keys that MUST NEVER be backfilled from
# analytic formulas or populated when `status == "not_collected"`.
HARDWARE_METRIC_KEYS = frozenset(
    {
        "dram__bytes.sum",
        "dram_bytes_sum",
        "lts__t_sector_hit_rate.pct",
        "l2_hit_rate_pct",
        "sm__warps_active.avg.pct_of_peak_sustained_active",
        "sm_warps_active_pct",
        "dram_throughput_pct_peak",
        "sm_throughput_pct_peak",
        "gpu__time_duration.sum",
        "ncu_numeric_metric_count",
        "achieved_dram_bw_gbs",
        "proton_kernel_count",
        "proton_dualpage_kernel_count",
        "proton_total_kernel_ns",
        "proton_pcsampling_samples",
        "nsys_kernel_count",
        "nsys_gpu_metrics_collected",
        "torch_profiler_cuda_kernel_count",
        "torch_profiler_dualpage_kernel_count",
        "torch_profiler_total_cuda_us",
        "power_w_median",
        "power_w_max",
        "sm_util_pct_median",
        "sm_util_pct_max",
        "mem_util_pct_median",
        "graphics_clock_mhz_median",
        "memory_clock_mhz_median",
        "temperature_c_max",
        "vram_used_mib_max",
        "clock_lock_permitted",
    }
)

NCU_TARGET_METRICS: Tuple[str, ...] = (
    "dram__bytes.sum",
    "lts__t_sector_hit_rate.pct",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
)

NCU_SEARCH_GLOBS: Tuple[str, ...] = (
    "/usr/local/cuda/bin/ncu",
    "/usr/local/cuda-*/bin/ncu",
    "/opt/nvidia/nsight-compute/*/ncu",
    "/opt/nvidia/nsight-compute/*/*/ncu",
    "/usr/local/NVIDIA-Nsight-Compute*/ncu",
)

NSYS_SEARCH_GLOBS: Tuple[str, ...] = (
    "/usr/local/cuda/bin/nsys",
    "/usr/local/cuda-*/bin/nsys",
    "/opt/nvidia/nsight-systems/*/bin/nsys",
    "/opt/nvidia/nsight-systems/*/*/bin/nsys",
    "/usr/local/bin/nsys",
)

# Reference peak HBM bandwidth (GB/s) ONLY used for analytic_bound records
# and hardware metadata annotation — never for hardware metric substitution.
GPU_PEAK_BW_GBS: Tuple[Tuple[str, float], ...] = (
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
)

CAP_SYS_ADMIN_BIT = 21


# ---------------------------------------------------------------------------
# Pure-Python Offline-Testable Helpers
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def truncate_text(text: Optional[str], max_chars: int = 8000) -> str:
    """Truncate diagnostic stdout/stderr deterministically to keep logs < 1 MB."""
    if not text:
        return ""
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    marker = f"\n... [truncated {len(text) - max_chars} chars] ...\n"
    head_len = max(0, (max_chars - len(marker)) // 2)
    tail_len = max(0, max_chars - len(marker) - head_len)
    if head_len == 0 and tail_len == 0:
        return text[:max_chars]
    return text[:head_len] + marker + (text[-tail_len:] if tail_len > 0 else "")


def lookup_gpu_peak_bw_gbs(gpu_name: str) -> Optional[float]:
    """Lookup theoretical peak HBM bandwidth (GB/s) for metadata/analytic reference."""
    upper = (gpu_name or "").upper()
    for pat, bw in GPU_PEAK_BW_GBS:
        if pat.upper() in upper:
            return bw
    return None


def parse_proc_status_caps(status_text: str) -> Dict[str, Any]:
    """Parse `/proc/self/status` capability fields including `CAP_SYS_ADMIN` (bit 21)."""
    cap_eff_hex: Optional[str] = None
    cap_prm_hex: Optional[str] = None
    cap_bnd_hex: Optional[str] = None
    no_new_privs: Optional[int] = None

    for line in (status_text or "").splitlines():
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        key = key.strip()
        val = val.strip()
        if key == "CapEff":
            cap_eff_hex = val
        elif key == "CapPrm":
            cap_prm_hex = val
        elif key == "CapBnd":
            cap_bnd_hex = val
        elif key == "NoNewPrivs":
            try:
                no_new_privs = int(val)
            except ValueError:
                no_new_privs = None

    has_cap_sys_admin: Optional[bool] = None
    if cap_eff_hex is not None:
        try:
            cap_int = int(cap_eff_hex, 16)
            has_cap_sys_admin = bool(cap_int & (1 << CAP_SYS_ADMIN_BIT))
        except ValueError:
            has_cap_sys_admin = None

    return {
        "cap_eff_hex": cap_eff_hex,
        "cap_prm_hex": cap_prm_hex,
        "cap_bnd_hex": cap_bnd_hex,
        "no_new_privs": no_new_privs,
        "has_cap_sys_admin": has_cap_sys_admin,
    }


def parse_nvidia_driver_params(params_text: str) -> Dict[str, Any]:
    """Parse `/proc/driver/nvidia/params` for `RmProfilingAdminOnly`."""
    rm_profiling_admin_only: Optional[int] = None
    for line in (params_text or "").splitlines():
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        if key.strip() == "RmProfilingAdminOnly":
            try:
                rm_profiling_admin_only = int(val.strip())
            except ValueError:
                rm_profiling_admin_only = None
            break
    return {"rm_profiling_admin_only": rm_profiling_admin_only}


def classify_permission_error(text: str) -> Optional[str]:
    """Classify common NVIDIA profiling / NVML permission & environment error codes."""
    if not text:
        return None
    low = text.lower()

    if "err_nvgpuctrperm" in low:
        return "ERR_NVGPUCTRPERM"
    if "cupti_error_insufficient_privileges" in low or "insufficient privileges" in low:
        return "CUPTI_ERROR_INSUFFICIENT_PRIVILEGES"
    if (
        "does not have permission to access nvidia gpu performance counters" in low
        or "nvreg_restrictprofilingtoadminusers" in low
        or "gpu performance counters" in low and "permission" in low
    ):
        return "ERR_NVGPUCTRPERM"
    if "cap_sys_admin" in low:
        return "CAP_SYS_ADMIN_REQUIRED"
    if "insufficient permissions" in low or "permission denied" in low:
        return "INSUFFICIENT_PERMISSIONS"
    if "pc sampling is not supported" in low or "cupti_error_not_supported" in low:
        return "CUPTI_ERROR_NOT_SUPPORTED"
    if "not supported" in low and ("clock" in low or "gpu metrics" in low or "pc sampling" in low):
        return "NOT_SUPPORTED"
    if "failed to initialize gpu metrics" in low or "gpu metrics sampling" in low and "error" in low:
        return "NSYS_GPU_METRICS_FAILED"
    if "command not found" in low or "no such file or directory" in low:
        return "TOOL_NOT_FOUND"
    return None


def locate_binary(
    binary_name: str,
    extra_globs: Sequence[str] = (),
    which_fn: Callable[[str], Optional[str]] = shutil.which,
) -> Optional[str]:
    """Locate a profiling binary via PATH first, then known NVIDIA install globs."""
    found = which_fn(binary_name)
    if found:
        return found
    for pattern in extra_globs:
        matches = sorted(glob.glob(pattern), reverse=True)
        for cand in matches:
            if os.path.isfile(cand) and os.access(cand, os.X_OK):
                return cand
    return None


def parse_numeric_value(raw: Any) -> Optional[float]:
    """Parse a finite float from Nsight/NVML strings (handles thousands commas and `%`)."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if math.isfinite(val) else None
    text = str(raw).strip()
    if not text or text.upper() in {"N/A", "NA", "[N/A]", "NONE", "NAN", "INF", "-INF"}:
        return None
    cleaned = text.replace(",", "").rstrip("%").strip()
    try:
        val = float(cleaned)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def normalize_bytes_with_unit(value: float, unit: str) -> float:
    """Convert Nsight Compute byte metric values to raw bytes based on `Metric Unit`."""
    u = (unit or "").strip().lower()
    if u in {"", "byte", "bytes", "b"}:
        return float(value)
    if u in {"kbyte", "kbytes", "kb"}:
        return float(value) * 1e3
    if u in {"mbyte", "mbytes", "mb"}:
        return float(value) * 1e6
    if u in {"gbyte", "gbytes", "gb"}:
        return float(value) * 1e9
    if u in {"tbyte", "tbytes", "tb"}:
        return float(value) * 1e12
    if u in {"kib", "kibyte", "kibytes"}:
        return float(value) * 1024.0
    if u in {"mib", "mibyte", "mibytes"}:
        return float(value) * (1024.0 ** 2)
    if u in {"gib", "gibyte", "gibytes"}:
        return float(value) * (1024.0 ** 3)
    return float(value)


def parse_ncu_csv(
    stdout: str,
    stderr: str,
    returncode: int,
    *,
    requested_metrics: Sequence[str] = NCU_TARGET_METRICS,
) -> Dict[str, Any]:
    """Parse `ncu --csv` stdout/stderr and detect permission errors vs real counters.

    NEVER backfills missing counters with analytic estimates.
    """
    combined = f"{stdout or ''}\n{stderr or ''}"
    perm_code = classify_permission_error(combined)

    # Extract CSV table starting from header line containing Metric Name & Metric Value.
    lines = (stdout or "").splitlines()
    header_idx: Optional[int] = None
    for idx, line in enumerate(lines):
        if "Metric Name" in line and "Metric Value" in line:
            header_idx = idx
            break

    parsed_rows: List[Dict[str, Any]] = []
    metric_agg: Dict[str, List[Dict[str, Any]]] = {}
    kernels_seen: List[str] = []

    if header_idx is not None:
        csv_lines: List[str] = []
        for line in lines[header_idx:]:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("=="):
                continue
            csv_lines.append(line)
        reader = csv.DictReader(io.StringIO("\n".join(csv_lines)))
        for row in reader:
            m_name = (row.get("Metric Name") or "").strip()
            m_unit = (row.get("Metric Unit") or "").strip()
            m_raw = (row.get("Metric Value") or "").strip()
            k_name = (row.get("Kernel Name") or "").strip()
            if not m_name:
                continue
            num_val = parse_numeric_value(m_raw)
            if k_name and k_name not in kernels_seen:
                kernels_seen.append(k_name)
            entry = {
                "kernel_name": k_name,
                "metric_name": m_name,
                "metric_unit": m_unit,
                "raw_value": m_raw,
                "numeric_value": num_val,
            }
            if num_val is not None and "bytes" in m_name.lower():
                entry["normalized_bytes"] = normalize_bytes_with_unit(num_val, m_unit)
            parsed_rows.append(entry)
            if num_val is not None:
                metric_agg.setdefault(m_name, []).append(entry)

    # Build clean summary metrics (None if not collected).
    dram_entries = metric_agg.get("dram__bytes.sum", [])
    dram_bytes_sum: Optional[float] = (
        round(sum(e["normalized_bytes"] for e in dram_entries), 3) if dram_entries else None
    )

    l2_entries = metric_agg.get("lts__t_sector_hit_rate.pct", [])
    l2_hit_rate_pct: Optional[float] = (
        round(statistics.mean(e["numeric_value"] for e in l2_entries), 4) if l2_entries else None
    )

    warps_entries = metric_agg.get("sm__warps_active.avg.pct_of_peak_sustained_active", [])
    sm_warps_active_pct: Optional[float] = (
        round(statistics.mean(e["numeric_value"] for e in warps_entries), 4)
        if warps_entries
        else None
    )

    dram_tp_entries = metric_agg.get("dram__throughput.avg.pct_of_peak_sustained_elapsed", [])
    dram_tp_pct: Optional[float] = (
        round(statistics.mean(e["numeric_value"] for e in dram_tp_entries), 4)
        if dram_tp_entries
        else None
    )

    sm_tp_entries = metric_agg.get("sm__throughput.avg.pct_of_peak_sustained_elapsed", [])
    sm_tp_pct: Optional[float] = (
        round(statistics.mean(e["numeric_value"] for e in sm_tp_entries), 4)
        if sm_tp_entries
        else None
    )

    dur_entries = metric_agg.get("gpu__time_duration.sum", [])
    gpu_time_dur: Optional[float] = (
        round(sum(e["numeric_value"] for e in dur_entries), 4)
        if dur_entries
        else None
    )

    numeric_metric_count = sum(len(v) for v in metric_agg.values())
    has_requested = any(m in metric_agg for m in requested_metrics) if requested_metrics else (
        numeric_metric_count > 0
    )

    if perm_code is not None and numeric_metric_count == 0:
        status = STATUS_NOT_COLLECTED
        error_code: Optional[str] = perm_code
    elif "no kernels were profiled" in combined.lower() and numeric_metric_count == 0:
        status = STATUS_NOT_COLLECTED
        error_code = "NO_KERNELS_PROFILED"
    elif returncode != 0 and numeric_metric_count == 0:
        status = STATUS_NOT_COLLECTED
        error_code = perm_code or f"NCU_EXIT_{returncode}"
    elif numeric_metric_count == 0:
        status = STATUS_NOT_COLLECTED
        error_code = "NCU_EMPTY_OUTPUT"
    elif requested_metrics and not has_requested:
        status = STATUS_NOT_COLLECTED
        error_code = perm_code or "NCU_REQUESTED_METRICS_MISSING"
    else:
        status = STATUS_COLLECTED
        error_code = None

    metrics_out: Dict[str, Any] = {
        "dram__bytes.sum": dram_bytes_sum,
        "lts__t_sector_hit_rate.pct": l2_hit_rate_pct,
        "sm__warps_active.avg.pct_of_peak_sustained_active": sm_warps_active_pct,
        "dram_throughput_pct_peak": dram_tp_pct,
        "sm_throughput_pct_peak": sm_tp_pct,
        "gpu__time_duration.sum": gpu_time_dur,
        "ncu_numeric_metric_count": numeric_metric_count if status == STATUS_COLLECTED else None,
    }
    if status == STATUS_NOT_COLLECTED:
        for k in list(metrics_out.keys()):
            metrics_out[k] = None

    return {
        "status": status,
        "error_code": error_code,
        "metrics": metrics_out,
        "kernels_profiled": kernels_seen[:32],
        "numeric_metric_count": numeric_metric_count,
        "unique_metric_names": sorted(metric_agg.keys())[:64],
        "parsed_row_count": len(parsed_rows),
        "raw_stderr_snippet": truncate_text(stderr or stdout, max_chars=1500)
        if status != STATUS_COLLECTED
        else "",
    }


def _walk_hatchet_nodes(
    node: Any,
    out_nodes: List[Dict[str, Any]],
    depth: int = 0,
) -> None:
    """Recursively traverse Hatchet JSON tree nodes (handles list or dict roots)."""
    if isinstance(node, list):
        for item in node:
            _walk_hatchet_nodes(item, out_nodes, depth=depth)
        return
    if not isinstance(node, dict):
        return

    frame = node.get("frame")
    if isinstance(frame, dict):
        name = str(frame.get("name") or frame.get("type") or "")
    elif frame is not None:
        name = str(frame)
    else:
        name = str(node.get("name") or "")

    metrics = node.get("metrics")
    numeric_metrics: Dict[str, float] = {}
    if isinstance(metrics, dict):
        for mk, mv in metrics.items():
            num = parse_numeric_value(mv)
            if num is not None:
                numeric_metrics[str(mk)] = num

    if name or numeric_metrics:
        out_nodes.append(
            {
                "name": name,
                "depth": depth,
                "metrics": numeric_metrics,
            }
        )

    children = node.get("children")
    if isinstance(children, list):
        for child in children:
            _walk_hatchet_nodes(child, out_nodes, depth=depth + 1)


def parse_proton_hatchet(content: Union[str, Dict[str, Any], List[Any]]) -> Dict[str, Any]:
    """Parse a Triton Proton `.hatchet` / `.json` profile file and verify non-empty data."""
    if isinstance(content, str):
        text = content.strip()
        if not text:
            return {
                "valid": False,
                "error_code": "PROTON_EMPTY_FILE",
                "node_count": 0,
                "metric_keys": [],
                "kernel_entries": [],
                "dualpage_kernel_entries": [],
                "total_kernel_ns": None,
                "pcsampling_sample_count": None,
            }
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return {
                "valid": False,
                "error_code": "PROTON_INVALID_JSON",
                "node_count": 0,
                "metric_keys": [],
                "kernel_entries": [],
                "dualpage_kernel_entries": [],
                "total_kernel_ns": None,
                "pcsampling_sample_count": None,
            }
    else:
        payload = content

    nodes: List[Dict[str, Any]] = []
    if isinstance(payload, dict):
        # Some Triton versions wrap the Hatchet tree in `graph` or `traceEvents`
        if "graph" in payload:
            _walk_hatchet_nodes(payload["graph"], nodes)
        elif "traceEvents" in payload and isinstance(payload["traceEvents"], list):
            for ev in payload["traceEvents"]:
                if isinstance(ev, dict):
                    nm = str(ev.get("name") or "")
                    dur = parse_numeric_value(ev.get("dur"))
                    m = {"dur_us": dur} if dur is not None else {}
                    if nm or m:
                        nodes.append({"name": nm, "depth": 0, "metrics": m})
        else:
            _walk_hatchet_nodes(payload, nodes)
    elif isinstance(payload, list):
        _walk_hatchet_nodes(payload, nodes)

    metric_keys_set = set()
    kernel_entries: List[Dict[str, Any]] = []
    dualpage_entries: List[Dict[str, Any]] = []
    total_ns = 0.0
    has_time = False
    pcsampling_total = 0.0
    has_pcsampling = False

    for n in nodes:
        nm = n["name"]
        m = n["metrics"]
        for mk, mv in m.items():
            metric_keys_set.add(mk)
            mk_low = mk.lower()
            if (
                "stall" in mk_low
                or "sample" in mk_low
                or "pcsampling" in mk_low
                or "pc_sampling" in mk_low
                or re.search(r"\bpc\b", mk_low) is not None
            ):
                pcsampling_total += mv
                has_pcsampling = True

        if not m:
            continue

        # Identify kernel leaf/activity entries (exclude root/scope-only aggregates where possible)
        nm_low = nm.lower()
        is_dualpage = "flash_dual_ttt" in nm_low
        if is_dualpage:
            dualpage_entries.append(n)
        if nm and nm_low not in {"root", "total"}:
            kernel_entries.append(n)

        # Prefer DualPage kernels for total_ns if present; fallback handled below.
        if is_dualpage:
            for mk, mv in m.items():
                mk_low = mk.lower()
                if "time (ns)" in mk_low or mk_low == "time_ns":
                    total_ns += mv
                    has_time = True
                elif "time (us)" in mk_low or mk_low == "dur_us":
                    total_ns += mv * 1e3
                    has_time = True
                elif "time (ms)" in mk_low:
                    total_ns += mv * 1e6
                    has_time = True

    if not has_time:
        for n in kernel_entries:
            for mk, mv in n["metrics"].items():
                mk_low = mk.lower()
                if "time (ns)" in mk_low or mk_low == "time_ns":
                    total_ns += mv
                    has_time = True
                elif "time (us)" in mk_low or mk_low == "dur_us":
                    total_ns += mv * 1e3
                    has_time = True
                elif "time (ms)" in mk_low:
                    total_ns += mv * 1e6
                    has_time = True

    has_numeric_data = len(metric_keys_set) > 0 and len(nodes) > 0
    return {
        "valid": has_numeric_data,
        "error_code": None if has_numeric_data else "PROTON_NO_METRICS",
        "node_count": len(nodes),
        "metric_keys": sorted(metric_keys_set),
        "kernel_entries": kernel_entries[:30],
        "dualpage_kernel_entries": dualpage_entries[:20],
        "total_kernel_ns": round(total_ns, 3) if has_time else None,
        "pcsampling_sample_count": round(pcsampling_total, 3) if has_pcsampling else None,
    }


def compute_overhead_inflation_ratio(
    clean_ms: Optional[float],
    profiled_ms: Optional[float],
) -> Optional[float]:
    """Compute profiling overhead inflation ratio (`profiled_ms / clean_ms`)."""
    if clean_ms is None or profiled_ms is None:
        return None
    if not (math.isfinite(clean_ms) and math.isfinite(profiled_ms)):
        return None
    if clean_ms <= 0.0 or profiled_ms < 0.0:
        return None
    return round(profiled_ms / clean_ms, 4)


def parse_nsys_stats_output(
    stdout: str,
    stderr: str,
    returncode: int,
    *,
    expect_gpu_metrics: bool = False,
) -> Dict[str, Any]:
    """Parse `nsys profile --stats=true` output (and GPU metrics permission status)."""
    combined = f"{stdout or ''}\n{stderr or ''}"
    perm_code = classify_permission_error(combined)

    kernel_lines: List[str] = []
    dualpage_kernels: List[str] = []
    in_kern_table = False

    for line in (stdout or "").splitlines():
        low = line.lower()
        if "cuda_gpu_kern_sum" in low or "cuda kernel statistics" in low or "gpu kernel summary" in low:
            in_kern_table = True
            continue
        if in_kern_table:
            if not line.strip():
                if kernel_lines:
                    in_kern_table = False
                continue
            if set(line.strip()).issubset({"-", " ", "="}):
                continue
            if "time (%)" in low or "instances" in low:
                continue
            # Match tabular kernel rows starting with a numeric percentage
            if re.match(r"^\s*\d+(\.\d+)?\s+", line):
                kernel_lines.append(line.strip())
                if "flash_dual_ttt" in low:
                    dualpage_kernels.append(line.strip())

    # Fallback scan if table header format differs across nsys versions
    if not dualpage_kernels:
        for line in (stdout or "").splitlines():
            if "_flash_dual_ttt" in line:
                dualpage_kernels.append(line.strip())

    gpu_metrics_error = (
        perm_code
        if expect_gpu_metrics and perm_code is not None
        else (
            "NSYS_GPU_METRICS_FAILED"
            if expect_gpu_metrics
            and (
                "gpu metrics" in combined.lower()
                and any(
                    tok in combined.lower()
                    for tok in (
                        "error",
                        "failed",
                        "denied",
                        "not supported",
                        "unavailable",
                        "cannot",
                        "permission",
                        "disabled",
                        "unable",
                        "warning",
                    )
                )
            )
            else None
        )
    )

    if expect_gpu_metrics:
        if gpu_metrics_error is not None:
            status = STATUS_NOT_COLLECTED
            error_code: Optional[str] = gpu_metrics_error
        elif returncode != 0:
            status = STATUS_NOT_COLLECTED
            error_code = perm_code or f"NSYS_GPU_METRICS_EXIT_{returncode}"
        else:
            status = STATUS_COLLECTED
            error_code = None
    else:
        if returncode != 0 and not kernel_lines and not dualpage_kernels:
            status = STATUS_NOT_COLLECTED
            error_code = perm_code or f"NSYS_EXIT_{returncode}"
        elif not kernel_lines and not dualpage_kernels:
            status = STATUS_NOT_COLLECTED
            error_code = perm_code or "NSYS_NO_KERNELS_CAPTURED"
        else:
            status = STATUS_COLLECTED
            error_code = None

    return {
        "status": status,
        "error_code": error_code,
        "kernel_row_count": len(kernel_lines) if kernel_lines else len(dualpage_kernels),
        "dualpage_kernel_rows": dualpage_kernels[:10],
        "sample_kernel_rows": kernel_lines[:10],
        "raw_stderr_snippet": truncate_text(stderr or stdout, max_chars=1500)
        if status != STATUS_COLLECTED
        else "",
    }


def parse_nvidia_smi_csv(stdout: str) -> Optional[Dict[str, Any]]:
    """Parse one `nvidia-smi --query-gpu=... --format=csv,noheader,nounits` line."""
    for line in (stdout or "").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = [p.strip() for p in stripped.split(",")]
        if len(parts) < 10:
            continue
        return {
            "source": "nvidia_smi",
            "gpu_name": parts[0],
            "driver_version": parts[1],
            "power_w": parse_numeric_value(parts[2]),
            "sm_util_pct": parse_numeric_value(parts[3]),
            "mem_util_pct": parse_numeric_value(parts[4]),
            "graphics_clock_mhz": parse_numeric_value(parts[5]),
            "memory_clock_mhz": parse_numeric_value(parts[6]),
            "temperature_c": parse_numeric_value(parts[7]),
            "vram_used_mib": parse_numeric_value(parts[8]),
            "vram_total_mib": parse_numeric_value(parts[9]),
        }
    return None


def parse_clock_lock_result(stdout: str, stderr: str, returncode: int) -> Dict[str, Any]:
    """Parse `nvidia-smi -lgc` outcome to determine if clock locking is permitted."""
    combined = f"{stdout or ''}\n{stderr or ''}"
    low = combined.lower()
    if returncode == 0 and "insufficient permissions" not in low and "not supported" not in low and "failed" not in low:
        return {
            "status": STATUS_COLLECTED,
            "permitted": True,
            "error_code": None,
            "raw_stderr_snippet": "",
        }
    err_code = classify_permission_error(combined)
    if err_code is None:
        if "not supported" in low:
            err_code = "NVML_CLOCK_LOCK_NOT_SUPPORTED"
        else:
            err_code = f"NVML_CLOCK_LOCK_EXIT_{returncode}"
    return {
        "status": STATUS_NOT_COLLECTED,
        "permitted": None,
        "error_code": err_code,
        "raw_stderr_snippet": truncate_text(combined, max_chars=1200),
    }


def summarize_nvml_samples(samples: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate raw NVML / nvidia-smi burst samples into min/median/max statistics."""
    fields = (
        "power_w",
        "sm_util_pct",
        "mem_util_pct",
        "graphics_clock_mhz",
        "memory_clock_mhz",
        "temperature_c",
        "vram_used_mib",
    )
    summary: Dict[str, Any] = {"n_samples": len(samples)}
    non_empty_metric_fields = 0

    for field in fields:
        vals: List[float] = []
        for s in samples:
            v = parse_numeric_value(s.get(field))
            if v is not None:
                vals.append(v)
        if vals:
            non_empty_metric_fields += 1
            summary[f"{field}_min"] = round(min(vals), 3)
            summary[f"{field}_median"] = round(statistics.median(vals), 3)
            summary[f"{field}_max"] = round(max(vals), 3)
        else:
            summary[f"{field}_min"] = None
            summary[f"{field}_median"] = None
            summary[f"{field}_max"] = None

    summary["non_empty_metric_fields"] = non_empty_metric_fields
    return summary


def compute_analytic_workload_reference(
    *,
    batch_size: int,
    num_pages: int,
    chunk_size: int,
    d_ff: int,
    d_model: int,
    peak_bw_gbs: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute strictly separated `analytic_bound` reference record for FlashDualTTT.

    This helper ONLY produces `measurement_mode="analytic_bound"` with distinct
    analytic field names and NEVER touches hardware counter keys.
    """
    private_tokens = int(num_pages) * int(chunk_size)
    logical_bytes_1l = (
        int(batch_size) * private_tokens * 2 * (int(d_ff) + int(d_model))
        + int(batch_size) * int(d_ff) * 2
        + int(batch_size) * int(d_model) * 4
    )
    min_hbm_ms = (
        round((logical_bytes_1l / 1e9) / float(peak_bw_gbs) * 1000.0, 5)
        if (peak_bw_gbs is not None and peak_bw_gbs > 0.0)
        else None
    )
    return build_probe_record(
        probe_name="analytic_flash_dual_ttt_bound",
        measurement_mode=MEASUREMENT_MODE_ANALYTIC_BOUND,
        status=STATUS_REFERENCE_ONLY,
        metrics={
            "analytic_logical_bytes_1l": int(logical_bytes_1l),
            "analytic_logical_mib_1l": round(logical_bytes_1l / (1024.0 ** 2), 4),
            "analytic_peak_bw_gbs_ref": peak_bw_gbs,
            "analytic_min_hbm_ms_at_peak": min_hbm_ms,
        },
        details={
            "note": (
                "Theoretical logical byte lower bound for comparison only. "
                "NEVER use to overwrite or substitute hw_counter measurements."
            ),
            "batch_size": int(batch_size),
            "num_pages": int(num_pages),
            "chunk_size": int(chunk_size),
            "d_ff": int(d_ff),
            "d_model": int(d_model),
        },
    )


def build_probe_record(
    *,
    probe_name: str,
    measurement_mode: str,
    status: str,
    metrics: Optional[Dict[str, Any]] = None,
    error_code: Optional[str] = None,
    raw_stderr_snippet: str = "",
    details: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a schema-validated JSONL probe record."""
    if measurement_mode not in VALID_MEASUREMENT_MODES:
        raise ValueError(
            f"Invalid measurement_mode={measurement_mode!r}; must be one of {sorted(VALID_MEASUREMENT_MODES)}"
        )
    if status not in VALID_STATUSES:
        raise ValueError(
            f"Invalid status={status!r}; must be one of {sorted(VALID_STATUSES)}"
        )

    metrics_copy: Dict[str, Any] = dict(metrics or {})
    if status == STATUS_NOT_COLLECTED:
        if not error_code:
            raise ValueError("status='not_collected' requires a non-empty error_code")
        # Defensive guard: NEVER allow ANY non-null metric (hardware or fallback estimate)
        # when status='not_collected'.
        for k, v in metrics_copy.items():
            if v is not None:
                raise ValueError(
                    f"QC violation: metric {k!r} must be None when status='not_collected' (got {v!r})"
                )

    record: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "timestamp_utc": utc_now_iso(),
        "probe_name": str(probe_name),
        "measurement_mode": measurement_mode,
        "status": status,
        "error_code": error_code if status == STATUS_NOT_COLLECTED else None,
        "raw_stderr_snippet": truncate_text(raw_stderr_snippet, max_chars=1500),
        "metrics": metrics_copy,
        "details": dict(details or {}),
    }
    violations = validate_probe_record(record)
    if violations:
        raise ValueError(f"Record failed QC validation: {violations}")
    return record


ANALYTIC_ESTIMATE_KEY_TOKENS: Tuple[str, ...] = (
    "analytic",
    "estimated",
    "theoretical",
    "logical_bytes",
)


def validate_probe_record(record: Dict[str, Any]) -> List[str]:
    """Validate one JSONL record against Hardware-Measured Only QC rules."""
    violations: List[str] = []
    if not isinstance(record, dict):
        return ["record_not_dict"]

    mode = record.get("measurement_mode")
    status = record.get("status")
    metrics = record.get("metrics")
    details = record.get("details")

    if not record.get("probe_name"):
        violations.append("missing_probe_name")
    if mode not in VALID_MEASUREMENT_MODES:
        violations.append(f"invalid_measurement_mode:{mode!r}")
    if status not in VALID_STATUSES:
        violations.append(f"invalid_status:{status!r}")
    if not isinstance(metrics, dict):
        violations.append("metrics_not_dict")
        metrics = {}
    if not isinstance(details, dict):
        violations.append("details_not_dict")
        details = {}

    if status == STATUS_NOT_COLLECTED:
        if not record.get("error_code"):
            violations.append("not_collected_missing_error_code")
        if "raw_stderr_snippet" not in record or not isinstance(
            record.get("raw_stderr_snippet"), str
        ):
            violations.append("not_collected_missing_raw_stderr_snippet")
        for k, v in metrics.items():
            if v is not None:
                violations.append(f"not_collected_backfilled_metric:{k}")

    if mode == MEASUREMENT_MODE_ANALYTIC_BOUND:
        for k in metrics.keys():
            if k in HARDWARE_METRIC_KEYS:
                violations.append(f"analytic_bound_contaminates_hw_key:{k}")

    if mode == MEASUREMENT_MODE_CLEAN_TIMING:
        for k in metrics.keys():
            if k in HARDWARE_METRIC_KEYS:
                violations.append(f"clean_timing_contaminates_hw_key:{k}")
        if status == STATUS_COLLECTED:
            if details.get("profiler_attached") is not False:
                violations.append("clean_timing_must_declare_profiler_attached_false")
            med = parse_numeric_value(metrics.get("median_ms"))
            if med is None or med <= 0.0:
                violations.append("clean_timing_missing_positive_median_ms")

    if mode == MEASUREMENT_MODE_HW_COUNTER:
        for k in metrics.keys():
            k_low = str(k).lower()
            if any(tok in k_low for tok in ANALYTIC_ESTIMATE_KEY_TOKENS):
                violations.append(f"hw_counter_contaminates_analytic_key:{k}")
        if status == STATUS_COLLECTED:
            if record.get("error_code") is not None:
                violations.append("collected_record_has_non_null_error_code")
            has_real_value = False
            for v in metrics.values():
                if isinstance(v, bool) and v is True:
                    has_real_value = True
                    break
                if parse_numeric_value(v) is not None:
                    has_real_value = True
                    break
            if not has_real_value:
                violations.append("hw_counter_collected_without_numeric_or_bool_value")

    return violations


def check_qc_compliance(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Audit a full list of JSONL records for QC compliance."""
    per_record_violations: Dict[str, List[str]] = {}
    modes_present = set()
    for idx, rec in enumerate(records):
        v = validate_probe_record(rec)
        if isinstance(rec, dict) and rec.get("measurement_mode"):
            modes_present.add(rec["measurement_mode"])
        if v:
            key = str(rec.get("probe_name") if isinstance(rec, dict) else f"record_{idx}")
            per_record_violations[key] = v

    return {
        "passed": len(per_record_violations) == 0 and len(records) > 0,
        "record_count": len(records),
        "modes_present": sorted(modes_present),
        "violations": per_record_violations,
    }


def enforce_gpu_preflight(
    *,
    cuda_available: Optional[bool] = None,
    triton_available: Optional[bool] = None,
) -> None:
    """Hard GPU pre-flight gate: abort loudly if CUDA or Triton is unavailable."""
    if cuda_available is None:
        cuda_available = bool(torch is not None and torch.cuda.is_available())
    if not cuda_available:
        raise RuntimeError(
            "HARD PRE-FLIGHT FAILURE: torch.cuda.is_available() is False. "
            "Refusing to fall back to CPU or analytic bandwidth estimates."
        )
    if triton_available is None:
        try:
            from dualpage.kernels import TRITON_AVAILABLE as _triton_ok

            triton_available = bool(_triton_ok)
        except Exception:
            triton_available = False
    if not triton_available:
        raise RuntimeError(
            "HARD PRE-FLIGHT FAILURE: Triton is not available for FlashDualTTT. "
            "Refusing to fall back to PyTorch reference implementation."
        )


def build_go_no_go_summary(
    records: Sequence[Dict[str, Any]],
    run_metadata: Dict[str, Any],
    workload_config: Dict[str, Any],
) -> Dict[str, Any]:
    """Assemble compact `probe_summary.json` with per-path verdicts & R4 decision matrix."""
    by_name: Dict[str, Dict[str, Any]] = {}
    for rec in records:
        if isinstance(rec, dict) and rec.get("probe_name"):
            by_name[str(rec["probe_name"])] = rec

    def _entry(name: str) -> Dict[str, Any]:
        rec = by_name.get(name)
        if rec is None:
            return {
                "present": False,
                "status": STATUS_NOT_COLLECTED,
                "error_code": "PROBE_NOT_RUN",
                "measurement_mode": None,
                "metrics": {},
            }
        return {
            "present": True,
            "status": rec.get("status"),
            "error_code": rec.get("error_code"),
            "measurement_mode": rec.get("measurement_mode"),
            "metrics": rec.get("metrics", {}),
        }

    matrix = {
        "clean_timing_eager": _entry("clean_timing_eager"),
        "clean_timing_cuda_graph": _entry("clean_timing_cuda_graph"),
        "ncu_targeted_metrics": _entry("ncu_targeted_metrics"),
        "ncu_section_set": _entry("ncu_section_set"),
        "ncu_cuda_graph": _entry("ncu_cuda_graph"),
        "proton_cupti_eager": _entry("proton_cupti_eager"),
        "proton_cupti_cuda_graph": _entry("proton_cupti_cuda_graph"),
        "proton_instrumentation": _entry("proton_instrumentation"),
        "proton_pcsampling": _entry("proton_pcsampling"),
        "nsys_kernel_trace": _entry("nsys_kernel_trace"),
        "nsys_gpu_metrics": _entry("nsys_gpu_metrics"),
        "torch_profiler_cupti": _entry("torch_profiler_cupti"),
        "nvml_active_burst": _entry("nvml_active_burst"),
        "nvml_clock_lock": _entry("nvml_clock_lock"),
    }

    overhead_ratios = {
        "proton_cupti_eager_inflation_ratio": by_name.get("proton_cupti_eager", {})
        .get("details", {})
        .get("overhead_inflation_ratio_median"),
        "proton_cupti_cuda_graph_inflation_ratio": by_name.get("proton_cupti_cuda_graph", {})
        .get("details", {})
        .get("overhead_inflation_ratio_median"),
        "torch_profiler_eager_inflation_ratio": by_name.get("torch_profiler_cupti", {})
        .get("details", {})
        .get("eager_overhead_inflation_ratio_median"),
        "torch_profiler_cuda_graph_inflation_ratio": by_name.get("torch_profiler_cupti", {})
        .get("details", {})
        .get("cuda_graph_overhead_inflation_ratio_median"),
    }

    ncu_ok = matrix["ncu_targeted_metrics"]["status"] == STATUS_COLLECTED
    proton_ok = matrix["proton_cupti_eager"]["status"] == STATUS_COLLECTED
    nsys_metrics_ok = matrix["nsys_gpu_metrics"]["status"] == STATUS_COLLECTED
    nvml_ok = matrix["nvml_active_burst"]["status"] == STATUS_COLLECTED

    available_hw_paths: List[str] = []
    if ncu_ok:
        available_hw_paths.append("ncu")
    if proton_ok:
        available_hw_paths.append("triton_proton_cupti")
    if matrix["proton_pcsampling"]["status"] == STATUS_COLLECTED:
        available_hw_paths.append("triton_proton_pcsampling")
    if matrix["nsys_kernel_trace"]["status"] == STATUS_COLLECTED:
        available_hw_paths.append("nsys_cupti_trace")
    if nsys_metrics_ok:
        available_hw_paths.append("nsys_gpu_metrics")
    if matrix["torch_profiler_cupti"]["status"] == STATUS_COLLECTED:
        available_hw_paths.append("torch_profiler_cupti")
    if nvml_ok:
        available_hw_paths.append("nvml_telemetry")

    if ncu_ok:
        recommended_action = (
            "FULL_HW_COUNTERS_AVAILABLE: ncu hardware counters collected on this GPU/container. "
            "Proceed with ncu for kernel DRAM/L2/occupancy + clean_timing decoupled passes."
        )
    elif proton_ok or nsys_metrics_ok or nvml_ok:
        recommended_action = (
            "NCU_BLOCKED_DECISION_REQUIRED: ncu hardware counters unavailable "
            f"(error_code={matrix['ncu_targeted_metrics']['error_code']}). "
            f"Verified real-GPU alternatives on this host: {available_hw_paths}. "
            "Do NOT silently substitute analytic estimates; escalate or switch to an "
            "unrestricted profiling host (e.g. JarvisLabs/bare-metal) for DRAM/L2 counters."
        )
    else:
        recommended_action = (
            "NO_HW_PROFILER_AVAILABLE: all hardware profiling paths failed on this host. "
            "HALT before spending large-GPU CU and escalate to user."
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "timestamp_utc": utc_now_iso(),
        "run_metadata": run_metadata,
        "workload_config": workload_config,
        "go_no_go_matrix": matrix,
        "overhead_ratios": overhead_ratios,
        "available_hw_paths": available_hw_paths,
        "recommended_r4_action": recommended_action,
        "qc_compliance": check_qc_compliance(records),
    }


# ---------------------------------------------------------------------------
# Subprocess & Metadata Helpers
# ---------------------------------------------------------------------------


def _run_subprocess(
    cmd: Sequence[str],
    *,
    timeout_sec: int = 180,
    env: Optional[Dict[str, str]] = None,
    cwd: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute a subprocess safely with bounded timeout and captured diagnostics."""
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            list(cmd),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_sec,
            env=env,
            cwd=cwd,
        )
        elapsed = round(time.perf_counter() - t0, 4)
        return {
            "cmd": list(cmd),
            "returncode": int(proc.returncode),
            "stdout": proc.stdout or "",
            "stderr": proc.stderr or "",
            "elapsed_sec": elapsed,
            "timed_out": False,
        }
    except subprocess.TimeoutExpired as exc:
        elapsed = round(time.perf_counter() - t0, 4)
        out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return {
            "cmd": list(cmd),
            "returncode": -124,
            "stdout": out,
            "stderr": err + f"\nTIMEOUT after {timeout_sec}s",
            "elapsed_sec": elapsed,
            "timed_out": True,
        }
    except FileNotFoundError as exc:
        elapsed = round(time.perf_counter() - t0, 4)
        return {
            "cmd": list(cmd),
            "returncode": 127,
            "stdout": "",
            "stderr": str(exc),
            "elapsed_sec": elapsed,
            "timed_out": False,
        }


def _diag_entry(res: Dict[str, Any], max_chars: int = 8000) -> Dict[str, Any]:
    """Produce a compact (< 1 MB safe) raw_diagnostics.json entry from subprocess output."""
    return {
        "cmd": res.get("cmd"),
        "returncode": res.get("returncode"),
        "elapsed_sec": res.get("elapsed_sec"),
        "timed_out": res.get("timed_out", False),
        "stdout": truncate_text(res.get("stdout", ""), max_chars=max_chars),
        "stderr": truncate_text(res.get("stderr", ""), max_chars=max_chars),
    }


def _get_git_commit() -> str:
    res = _run_subprocess(["git", "rev-parse", "--short", "HEAD"], timeout_sec=10, cwd=str(DUALPAGE_ROOT))
    if res["returncode"] == 0 and res["stdout"].strip():
        return res["stdout"].strip()
    return os.environ.get("DUALPAGE_GIT_COMMIT", "unknown")


def collect_gpu_preflight_metadata() -> Dict[str, Any]:
    """Collect exact GPU, driver, CUDA, PyTorch, Triton, and Linux capability metadata."""
    enforce_gpu_preflight()
    assert torch is not None

    props = torch.cuda.get_device_properties(0)
    gpu_name = torch.cuda.get_device_name(0)
    vram_gib = round(props.total_memory / (1024.0 ** 3), 3)

    triton_version: Optional[str] = None
    try:
        import triton

        triton_version = getattr(triton, "__version__", None)
    except Exception:
        triton_version = None

    driver_version: Optional[str] = None
    smi_res = _run_subprocess(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        timeout_sec=15,
    )
    if smi_res["returncode"] == 0 and smi_res["stdout"].strip():
        driver_version = smi_res["stdout"].strip().splitlines()[0].strip()

    nvcc_version: Optional[str] = None
    nvcc_bin = locate_binary("nvcc", extra_globs=("/usr/local/cuda/bin/nvcc", "/usr/local/cuda-*/bin/nvcc"))
    if nvcc_bin:
        nvcc_res = _run_subprocess([nvcc_bin, "--version"], timeout_sec=15)
        if nvcc_res["returncode"] == 0:
            for line in nvcc_res["stdout"].splitlines():
                if "release" in line.lower():
                    nvcc_version = line.strip()
                    break

    caps_info: Dict[str, Any] = {}
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        try:
            caps_info = parse_proc_status_caps(status_path.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            caps_info = {}

    driver_params: Dict[str, Any] = {}
    params_path = Path("/proc/driver/nvidia/params")
    if params_path.is_file():
        try:
            driver_params = parse_nvidia_driver_params(
                params_path.read_text(encoding="utf-8", errors="replace")
            )
        except Exception:
            driver_params = {}

    return {
        "timestamp_utc": utc_now_iso(),
        "hostname": socket.gethostname(),
        "git_commit": _get_git_commit(),
        "python_version": sys.version.split()[0],
        "pytorch_version": torch.__version__,
        "cuda_runtime_version": torch.version.cuda,
        "nvcc_version": nvcc_version,
        "triton_version": triton_version,
        "driver_version": driver_version,
        "gpu_name": gpu_name,
        "compute_capability": f"{props.major}.{props.minor}",
        "vram_gib": vram_gib,
        "sm_count": int(props.multi_processor_count),
        "peak_bw_gbs_ref": lookup_gpu_peak_bw_gbs(gpu_name),
        "container_capabilities": caps_info,
        "nvidia_driver_params": driver_params,
    }


# ---------------------------------------------------------------------------
# Real FlashDualTTT Workload (Eager + DualPage 2-Graph CUDA Graph Replay)
# ---------------------------------------------------------------------------


@dataclass
class FlashDualTTTWorkload:
    """Real `FlashDualTTT` Triton workload with both eager and 2-Graph replay."""

    batch_size: int
    num_pages: int
    chunk_size: int
    d_ff: int
    d_model: int
    split_t: int
    device: Any
    z_a: Any
    z_b: Any
    z_pages: Any
    y_pages: Any
    eta_pages: Any
    page_table: Any
    num_committed: Any
    slot_ids: Any
    partial_buf: Any
    out_buf_a: Any
    out_buf_b: Any
    graph_a: Any = None
    graph_b: Any = None
    cuda_graph_captured: bool = False
    cuda_graph_sync_error: Optional[str] = None
    cuda_graph_capture_error: Optional[str] = None
    kernel_telemetry: Optional[Dict[str, Any]] = None

    def run_eager(self) -> Any:
        from dualpage.kernels import flash_dual_ttt

        return flash_dual_ttt(
            self.z_a,
            self.z_pages,
            self.y_pages,
            self.eta_pages,
            self.page_table,
            self.num_committed,
            self.slot_ids,
            split_t=self.split_t,
            partial_buf=self.partial_buf,
            out_buf=self.out_buf_a,
            out_dtype=torch.float32,
        )

    def run_eager_pair(self) -> Tuple[Any, Any]:
        """Two back-to-back `FlashDualTTT` launches mirroring DualPage 2-Graph replay."""
        from dualpage.kernels import flash_dual_ttt

        o1 = flash_dual_ttt(
            self.z_a,
            self.z_pages,
            self.y_pages,
            self.eta_pages,
            self.page_table,
            self.num_committed,
            self.slot_ids,
            split_t=self.split_t,
            partial_buf=self.partial_buf,
            out_buf=self.out_buf_a,
            out_dtype=torch.float32,
        )
        o2 = flash_dual_ttt(
            self.z_b,
            self.z_pages,
            self.y_pages,
            self.eta_pages,
            self.page_table,
            self.num_committed,
            self.slot_ids,
            split_t=self.split_t,
            partial_buf=self.partial_buf,
            out_buf=self.out_buf_b,
            out_dtype=torch.float32,
        )
        return o1, o2

    def replay_two_graphs(self) -> None:
        if not self.cuda_graph_captured or self.graph_a is None or self.graph_b is None:
            raise RuntimeError("CUDA Graphs not captured")
        self.graph_a.replay()
        self.graph_b.replay()


def create_flash_dual_ttt_workload(
    *,
    batch_size: int = 4,
    num_pages: int = 4,
    chunk_size: int = 1024,
    d_ff: int = 9728,
    d_model: int = 2560,
    split_t: Optional[int] = None,
    capture_graphs: bool = True,
) -> FlashDualTTTWorkload:
    """Allocate real `FlashDualTTT` CUDA tensors, verify Triton backend, and capture 2 CUDA Graphs."""
    enforce_gpu_preflight()
    assert torch is not None
    from dualpage.kernels import (
        flash_dual_ttt,
        get_kernel_telemetry,
        recommended_split_t,
        reset_kernel_telemetry,
    )

    device = torch.device("cuda:0")
    s_split = (
        recommended_split_t(batch_size, d_ff=d_ff, d_model=d_model)
        if split_t is None
        else int(split_t)
    )
    pool_pages = max(1, batch_size * max(1, num_pages))

    torch.manual_seed(42)
    z_a = torch.randn((batch_size, d_ff), device=device, dtype=torch.bfloat16) * 0.1
    z_b = torch.randn((batch_size, d_ff), device=device, dtype=torch.bfloat16) * 0.1
    z_pages = torch.randn((pool_pages, chunk_size, d_ff), device=device, dtype=torch.bfloat16) * 0.1
    y_pages = torch.randn((pool_pages, chunk_size, d_model), device=device, dtype=torch.bfloat16) * 0.1
    eta_pages = torch.full((pool_pages,), 0.25, device=device, dtype=torch.float32)

    page_table = torch.arange(pool_pages, device=device, dtype=torch.int32).view(
        batch_size, max(1, num_pages)
    )
    num_committed = torch.full((batch_size,), num_pages, device=device, dtype=torch.int32)
    slot_ids = torch.arange(batch_size, device=device, dtype=torch.int32)
    partial_buf = torch.empty((batch_size, s_split, d_model), device=device, dtype=torch.float32)
    out_buf_a = torch.empty((batch_size, d_model), device=device, dtype=torch.float32)
    out_buf_b = torch.empty((batch_size, d_model), device=device, dtype=torch.float32)

    wl = FlashDualTTTWorkload(
        batch_size=batch_size,
        num_pages=num_pages,
        chunk_size=chunk_size,
        d_ff=d_ff,
        d_model=d_model,
        split_t=s_split,
        device=device,
        z_a=z_a,
        z_b=z_b,
        z_pages=z_pages,
        y_pages=y_pages,
        eta_pages=eta_pages,
        page_table=page_table,
        num_committed=num_committed,
        slot_ids=slot_ids,
        partial_buf=partial_buf,
        out_buf_a=out_buf_a,
        out_buf_b=out_buf_b,
    )

    # Warmup & hard check that the real Triton CUDA kernel actually compiled and ran.
    reset_kernel_telemetry()
    out_check = wl.run_eager()
    torch.cuda.synchronize()
    if not torch.isfinite(out_check).all():
        raise RuntimeError("FlashDualTTT output contains non-finite values!")

    ktel = get_kernel_telemetry()
    split_tel = ktel.get("kernels", {}).get("flash_dual_ttt_split", {})
    reduce_tel = ktel.get("kernels", {}).get("flash_dual_ttt_reduce", {})
    if split_tel.get("backend") != "triton_cuda" or reduce_tel.get("backend") != "triton_cuda":
        raise RuntimeError(
            "HARD PRE-FLIGHT FAILURE: FlashDualTTT did not execute real Triton CUDA kernels! "
            f"Telemetry={ktel}"
        )
    wl.kernel_telemetry = ktel

    if capture_graphs:
        try:
            capture_stream = torch.cuda.Stream(device=device)
            capture_stream.wait_stream(torch.cuda.current_stream(device=device))
            with torch.cuda.stream(capture_stream):
                for _ in range(3):
                    wl.run_eager_pair()
            torch.cuda.current_stream(device=device).wait_stream(capture_stream)

            g_a = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_a):
                flash_dual_ttt(
                    wl.z_a,
                    wl.z_pages,
                    wl.y_pages,
                    wl.eta_pages,
                    wl.page_table,
                    wl.num_committed,
                    wl.slot_ids,
                    split_t=wl.split_t,
                    partial_buf=wl.partial_buf,
                    out_buf=wl.out_buf_a,
                    out_dtype=torch.float32,
                )

            g_b = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_b):
                flash_dual_ttt(
                    wl.z_b,
                    wl.z_pages,
                    wl.y_pages,
                    wl.eta_pages,
                    wl.page_table,
                    wl.num_committed,
                    wl.slot_ids,
                    split_t=wl.split_t,
                    partial_buf=wl.partial_buf,
                    out_buf=wl.out_buf_b,
                    out_dtype=torch.float32,
                )

            torch.cuda.synchronize()
            torch.cuda.set_sync_debug_mode("error")
            try:
                g_a.replay()
                g_b.replay()
            except Exception as exc:
                wl.cuda_graph_sync_error = repr(exc)
            finally:
                torch.cuda.set_sync_debug_mode("default")
            torch.cuda.synchronize()

            wl.graph_a = g_a
            wl.graph_b = g_b
            wl.cuda_graph_captured = wl.cuda_graph_sync_error is None
        except Exception as exc:
            wl.cuda_graph_capture_error = repr(exc)
            wl.cuda_graph_captured = False

    return wl


def _time_cuda_events(
    fn: Callable[[], Any],
    *,
    warmup: int = 10,
    iters: int = 50,
) -> Dict[str, Any]:
    """Measure per-iteration latency via real CUDA events (never CPU perf_counter)."""
    assert torch is not None
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    samples_ms: List[float] = []
    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start_ev.record()
        fn()
        end_ev.record()
        torch.cuda.synchronize()
        samples_ms.append(float(start_ev.elapsed_time(end_ev)))

    samples_sorted = sorted(samples_ms)
    n = len(samples_sorted)
    return {
        "mean_ms": round(sum(samples_sorted) / max(1, n), 5),
        "median_ms": round(statistics.median(samples_sorted), 5),
        "p95_ms": round(samples_sorted[min(n - 1, int(0.95 * n))], 5),
        "min_ms": round(samples_sorted[0], 5),
        "max_ms": round(samples_sorted[-1], 5),
        "iters": int(iters),
        "warmup": int(warmup),
    }


# ---------------------------------------------------------------------------
# Subprocess Helper Modes (for `ncu`, `nsys`, and isolated Proton PC Sampling)
# ---------------------------------------------------------------------------


def _cuda_profiler_start() -> None:
    """Signal CUDA profiler range start for `ncu --profile-from-start off`."""
    assert torch is not None
    cudart = torch.cuda.cudart()
    if cudart is not None and hasattr(cudart, "cudaProfilerStart"):
        cudart.cudaProfilerStart()


def _cuda_profiler_stop() -> None:
    """Signal CUDA profiler range stop for `ncu --profile-from-start off`."""
    assert torch is not None
    cudart = torch.cuda.cudart()
    if cudart is not None and hasattr(cudart, "cudaProfilerStop"):
        cudart.cudaProfilerStop()


def run_single_kernel_mode(args: argparse.Namespace) -> int:
    """Minimal real-GPU runner invoked as subprocess by `ncu` and `nsys`.

    All warmup and CUDA Graph capture work happens BEFORE `cudaProfilerStart()`,
    so `ncu --profile-from-start off` profiles ONLY the intended target eager
    or CUDA Graph replay kernels (never eager warmup launches).
    """
    wl = create_flash_dual_ttt_workload(
        batch_size=args.batch_size,
        num_pages=args.num_pages,
        chunk_size=args.chunk_size,
        d_ff=args.d_ff,
        d_model=args.d_model,
        capture_graphs=(args.exec_mode in {"cuda_graph", "both"}),
    )
    if args.exec_mode == "cuda_graph" and not wl.cuda_graph_captured:
        raise RuntimeError(
            "CUDA Graph capture failed in --single-kernel-mode --exec-mode cuda_graph: "
            f"sync_error={wl.cuda_graph_sync_error!r}, capture_error={wl.cuda_graph_capture_error!r}"
        )
    torch.cuda.synchronize()
    _cuda_profiler_start()
    try:
        if args.exec_mode in {"eager", "both"}:
            for _ in range(args.single_kernel_launches):
                wl.run_eager()
        if args.exec_mode in {"cuda_graph", "both"} and wl.cuda_graph_captured:
            for _ in range(args.single_kernel_launches):
                wl.replay_two_graphs()
        torch.cuda.synchronize()
    finally:
        _cuda_profiler_stop()
    print(
        json.dumps(
            {
                "single_kernel_ok": True,
                "exec_mode": args.exec_mode,
                "cuda_graph_captured": wl.cuda_graph_captured,
                "split_regs": wl.kernel_telemetry["kernels"]["flash_dual_ttt_split"].get("n_regs"),
            }
        )
    )
    return 0


def _call_proton_start(
    proton_mod: Any,
    *,
    name: str,
    backend: str,
    data: str = "tree",
    mode: Any = None,
) -> Dict[str, Any]:
    """Call `proton.start(...)` using runtime signature inspection for Triton 3.x compatibility."""
    sig = inspect.signature(proton_mod.start)
    params = sig.parameters
    kwargs: Dict[str, Any] = {}
    if "name" in params:
        kwargs["name"] = name
    if "backend" in params and backend:
        kwargs["backend"] = backend
    if "data" in params and data:
        kwargs["data"] = data
    if "mode" in params and mode is not None:
        kwargs["mode"] = mode

    if "name" in kwargs:
        proton_mod.start(**kwargs)
    else:
        proton_mod.start(name, **{k: v for k, v in kwargs.items() if k != "name"})
    return {"kwargs_used": {k: repr(v) for k, v in kwargs.items()}}


def run_proton_pcsampling_subprocess_mode(args: argparse.Namespace) -> int:
    """Isolated subprocess for Triton Proton PC sampling (protects parent CUPTI state)."""
    wl = create_flash_dual_ttt_workload(
        batch_size=args.batch_size,
        num_pages=args.num_pages,
        chunk_size=args.chunk_size,
        d_ff=args.d_ff,
        d_model=args.d_model,
        capture_graphs=False,
    )
    result: Dict[str, Any] = {
        "status": STATUS_NOT_COLLECTED,
        "error_code": None,
        "attempts": [],
        "hatchet_parsed": None,
        "profile_bytes": 0,
    }
    try:
        import triton.profiler as proton
    except Exception as exc:
        result["error_code"] = "PROTON_IMPORT_ERROR"
        result["error_detail"] = repr(exc)
        print(json.dumps(result))
        return 0

    scope_ctx = getattr(proton, "scope", None)
    proton_mode_mod = getattr(proton, "mode", None)
    pc_mode_obj = None
    if proton_mode_mod is not None:
        for attr in ("PCSampling", "Default"):
            cls = getattr(proton_mode_mod, attr, None)
            if attr == "PCSampling" and cls is not None:
                try:
                    pc_mode_obj = cls()
                except Exception:
                    pc_mode_obj = None

    attempts_cfg: List[Tuple[str, Any]] = [("cupti_pcsampling", None)]
    if pc_mode_obj is not None:
        attempts_cfg.append(("cupti", pc_mode_obj))

    with tempfile.TemporaryDirectory(prefix="dualpage_proton_pc_") as tmpdir:
        for idx, (backend, mode_obj) in enumerate(attempts_cfg):
            prof_base = str(Path(tmpdir) / f"pc_attempt_{idx}")
            attempt_log: Dict[str, Any] = {
                "backend": backend,
                "mode": repr(mode_obj),
            }
            try:
                start_meta = _call_proton_start(
                    proton, name=prof_base, backend=backend, data="tree", mode=mode_obj
                )
                attempt_log["start_meta"] = start_meta
                ctx = scope_ctx("flash_dual_ttt_pcsampling") if callable(scope_ctx) else contextlib.nullcontext()
                with ctx:
                    for _ in range(10):
                        wl.run_eager()
                torch.cuda.synchronize()
                proton.finalize()

                hatchet_files = sorted(glob.glob(f"{prof_base}*"))
                attempt_log["files"] = [os.path.basename(f) for f in hatchet_files]
                chosen = None
                for hf in hatchet_files:
                    if os.path.isfile(hf) and os.path.getsize(hf) > 0:
                        chosen = hf
                        break
                if chosen is not None:
                    raw_text = Path(chosen).read_text(encoding="utf-8", errors="replace")
                    parsed = parse_proton_hatchet(raw_text)
                    attempt_log["profile_bytes"] = len(raw_text)
                    attempt_log["parsed"] = parsed
                    if parsed["valid"] and parsed["pcsampling_sample_count"] is not None:
                        result["status"] = STATUS_COLLECTED
                        result["error_code"] = None
                        result["hatchet_parsed"] = parsed
                        result["profile_bytes"] = len(raw_text)
                        result["backend_used"] = backend
                        result["attempts"].append(attempt_log)
                        break
                    elif parsed["valid"]:
                        attempt_log["error_code"] = "PROTON_PCSAMPLING_NO_STALL_METRICS"
                    else:
                        attempt_log["error_code"] = parsed["error_code"]
                else:
                    attempt_log["error_code"] = "PROTON_PCSAMPLING_NO_OUTPUT_FILE"
            except Exception as exc:
                err_str = repr(exc)
                attempt_log["exception"] = err_str
                attempt_log["error_code"] = classify_permission_error(err_str) or "PROTON_PCSAMPLING_FAILED"
                with contextlib.suppress(Exception):
                    proton.finalize()
            result["attempts"].append(attempt_log)

    if result["status"] != STATUS_COLLECTED:
        last_err = None
        for a in reversed(result["attempts"]):
            if a.get("error_code"):
                last_err = a["error_code"]
                break
        result["error_code"] = last_err or "PROTON_PCSAMPLING_UNAVAILABLE"

    print(json.dumps(result))
    return 0


# ---------------------------------------------------------------------------
# Pass A: Clean Timing Pass (Zero Profiler Attached)
# ---------------------------------------------------------------------------


def run_clean_timing_pass(
    workload: FlashDualTTTWorkload,
    *,
    warmup: int = 10,
    iters: int = 50,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Pass A (`clean_timing`): zero profiler attached, CUDA event timing only."""
    records: List[Dict[str, Any]] = []
    timings: Dict[str, Any] = {}

    eager_lat = _time_cuda_events(workload.run_eager, warmup=warmup, iters=iters)
    timings["eager"] = eager_lat
    records.append(
        build_probe_record(
            probe_name="clean_timing_eager",
            measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
            status=STATUS_COLLECTED,
            metrics=eager_lat,
            details={
                "profiler_attached": False,
                "exec_mode": "eager",
                "kernel_telemetry": workload.kernel_telemetry,
            },
        )
    )

    if workload.cuda_graph_captured:
        graph_lat = _time_cuda_events(workload.replay_two_graphs, warmup=warmup, iters=iters)
        timings["cuda_graph"] = graph_lat
        records.append(
            build_probe_record(
                probe_name="clean_timing_cuda_graph",
                measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                status=STATUS_COLLECTED,
                metrics=graph_lat,
                details={
                    "profiler_attached": False,
                    "exec_mode": "two_graph_replay",
                    "used_cuda_graph": True,
                    "sync_error": workload.cuda_graph_sync_error,
                },
            )
        )
    else:
        timings["cuda_graph"] = None
        records.append(
            build_probe_record(
                probe_name="clean_timing_cuda_graph",
                measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                status=STATUS_NOT_COLLECTED,
                metrics={"median_ms": None, "mean_ms": None, "p95_ms": None},
                error_code="CUDA_GRAPH_CAPTURE_OR_SYNC_FAILED",
                raw_stderr_snippet=(
                    workload.cuda_graph_sync_error
                    or workload.cuda_graph_capture_error
                    or "CUDA graph capture failed"
                ),
                details={
                    "profiler_attached": False,
                    "used_cuda_graph": False,
                    "sync_error": workload.cuda_graph_sync_error,
                    "capture_error": workload.cuda_graph_capture_error,
                },
            )
        )

    return records, timings


# ---------------------------------------------------------------------------
# Probe Path (1): Nsight Compute (`ncu`)
# ---------------------------------------------------------------------------


def probe_ncu(
    args: argparse.Namespace,
    raw_diag: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Probe `ncu` discovery, version, targeted hardware counters, roofline/basic set, and CUDA Graph."""
    records: List[Dict[str, Any]] = []
    ncu_path = locate_binary("ncu", extra_globs=NCU_SEARCH_GLOBS)
    raw_diag["ncu"] = {"binary_path": ncu_path}

    if not ncu_path:
        for pname in ("ncu_targeted_metrics", "ncu_section_set", "ncu_cuda_graph"):
            records.append(
                build_probe_record(
                    probe_name=pname,
                    measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                    status=STATUS_NOT_COLLECTED,
                    metrics={
                        "dram__bytes.sum": None,
                        "lts__t_sector_hit_rate.pct": None,
                        "sm__warps_active.avg.pct_of_peak_sustained_active": None,
                    },
                    error_code="NCU_NOT_FOUND",
                    raw_stderr_snippet="ncu binary not found in PATH or standard NVIDIA install directories.",
                    details={"searched_globs": list(NCU_SEARCH_GLOBS)},
                )
            )
        return records

    ver_res = _run_subprocess([ncu_path, "--version"], timeout_sec=20)
    raw_diag["ncu"]["version"] = _diag_entry(ver_res, max_chars=2000)
    ncu_version = (ver_res["stdout"] or ver_res["stderr"]).strip().splitlines()[:3]

    base_script_cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--single-kernel-mode",
        "--batch-size",
        str(args.batch_size),
        "--num-pages",
        str(args.num_pages),
        "--chunk-size",
        str(args.chunk_size),
        "--d-ff",
        str(args.d_ff),
        "--d-model",
        str(args.d_model),
        "--single-kernel-launches",
        "1",
    ]

    # (1a) Targeted real hardware counters on eager FlashDualTTT
    targeted_cmd = [
        ncu_path,
        "--csv",
        "--profile-from-start",
        "off",
        "--target-processes",
        "all",
        "--kernel-name",
        "regex:_flash_dual_ttt",
        "--launch-count",
        "4",
        "--metrics",
        ",".join(NCU_TARGET_METRICS),
        *base_script_cmd,
        "--exec-mode",
        "eager",
    ]
    t_res = _run_subprocess(targeted_cmd, timeout_sec=args.subprocess_timeout)
    raw_diag["ncu"]["targeted_metrics"] = _diag_entry(t_res)
    t_parsed = parse_ncu_csv(
        t_res["stdout"],
        t_res["stderr"],
        t_res["returncode"],
        requested_metrics=NCU_TARGET_METRICS,
    )
    records.append(
        build_probe_record(
            probe_name="ncu_targeted_metrics",
            measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
            status=t_parsed["status"],
            metrics=t_parsed["metrics"],
            error_code=t_parsed["error_code"],
            raw_stderr_snippet=t_parsed["raw_stderr_snippet"],
            details={
                "ncu_path": ncu_path,
                "ncu_version": ncu_version,
                "requested_metrics": list(NCU_TARGET_METRICS),
                "kernels_profiled": t_parsed["kernels_profiled"],
                "numeric_metric_count": t_parsed["numeric_metric_count"],
                "returncode": t_res["returncode"],
                "elapsed_sec": t_res["elapsed_sec"],
            },
        )
    )

    # (1b) Quick `--set roofline` (fallback `--set basic`) check
    set_chosen = "roofline"
    set_cmd = [
        ncu_path,
        "--csv",
        "--profile-from-start",
        "off",
        "--target-processes",
        "all",
        "--kernel-name",
        "regex:_flash_dual_ttt",
        "--launch-count",
        "2",
        "--set",
        "roofline",
        *base_script_cmd,
        "--exec-mode",
        "eager",
    ]
    s_res = _run_subprocess(set_cmd, timeout_sec=args.subprocess_timeout)
    raw_diag["ncu"]["set_roofline"] = _diag_entry(s_res)
    s_parsed = parse_ncu_csv(
        s_res["stdout"], s_res["stderr"], s_res["returncode"], requested_metrics=()
    )

    # If `--set roofline` failed because set name isn't recognized (NOT permission error), try `--set basic`
    if (
        s_parsed["status"] != STATUS_COLLECTED
        and s_parsed["error_code"] not in {"ERR_NVGPUCTRPERM", "CAP_SYS_ADMIN_REQUIRED"}
        and "roofline" in f"{s_res['stdout']}\n{s_res['stderr']}".lower()
    ):
        set_chosen = "basic"
        basic_cmd = [
            ncu_path,
            "--csv",
            "--profile-from-start",
            "off",
            "--target-processes",
            "all",
            "--kernel-name",
            "regex:_flash_dual_ttt",
            "--launch-count",
            "2",
            "--set",
            "basic",
            *base_script_cmd,
            "--exec-mode",
            "eager",
        ]
        s_res = _run_subprocess(basic_cmd, timeout_sec=args.subprocess_timeout)
        raw_diag["ncu"]["set_basic"] = _diag_entry(s_res)
        s_parsed = parse_ncu_csv(
            s_res["stdout"], s_res["stderr"], s_res["returncode"], requested_metrics=()
        )

    records.append(
        build_probe_record(
            probe_name="ncu_section_set",
            measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
            status=s_parsed["status"],
            metrics=s_parsed["metrics"],
            error_code=s_parsed["error_code"],
            raw_stderr_snippet=s_parsed["raw_stderr_snippet"],
            details={
                "ncu_path": ncu_path,
                "section_set": set_chosen,
                "kernels_profiled": s_parsed["kernels_profiled"],
                "numeric_metric_count": s_parsed["numeric_metric_count"],
                "unique_metric_names": s_parsed["unique_metric_names"][:32],
                "returncode": s_res["returncode"],
                "elapsed_sec": s_res["elapsed_sec"],
            },
        )
    )

    # (1c) CUDA Graph replay profiling check with `ncu --profile-from-start off --graph-profiling node`
    if t_parsed["error_code"] in {"ERR_NVGPUCTRPERM", "CAP_SYS_ADMIN_REQUIRED"}:
        records.append(
            build_probe_record(
                probe_name="ncu_cuda_graph",
                measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                status=STATUS_NOT_COLLECTED,
                metrics={
                    "dram__bytes.sum": None,
                    "lts__t_sector_hit_rate.pct": None,
                    "sm__warps_active.avg.pct_of_peak_sustained_active": None,
                },
                error_code=t_parsed["error_code"],
                raw_stderr_snippet=t_parsed["raw_stderr_snippet"],
                details={"skipped_reason": "ncu_targeted_metrics already hit permission denial"},
            )
        )
    else:
        graph_prof_mode = "node"
        g_cmd = [
            ncu_path,
            "--csv",
            "--profile-from-start",
            "off",
            "--target-processes",
            "all",
            "--graph-profiling",
            "node",
            "--kernel-name",
            "regex:_flash_dual_ttt",
            "--launch-count",
            "4",
            "--metrics",
            ",".join(NCU_TARGET_METRICS),
            *base_script_cmd,
            "--exec-mode",
            "cuda_graph",
        ]
        g_res = _run_subprocess(g_cmd, timeout_sec=args.subprocess_timeout)
        raw_diag["ncu"]["cuda_graph"] = _diag_entry(g_res)
        g_combined_low = f"{g_res['stdout']}\n{g_res['stderr']}".lower()
        if g_res["returncode"] != 0 and "graph-profiling" in g_combined_low and (
            "unknown" in g_combined_low or "unrecognized" in g_combined_low
        ):
            graph_prof_mode = "default"
            g_cmd_fallback = [
                ncu_path,
                "--csv",
                "--profile-from-start",
                "off",
                "--target-processes",
                "all",
                "--kernel-name",
                "regex:_flash_dual_ttt",
                "--launch-count",
                "4",
                "--metrics",
                ",".join(NCU_TARGET_METRICS),
                *base_script_cmd,
                "--exec-mode",
                "cuda_graph",
            ]
            g_res = _run_subprocess(g_cmd_fallback, timeout_sec=args.subprocess_timeout)
            raw_diag["ncu"]["cuda_graph_fallback"] = _diag_entry(g_res)
        g_parsed = parse_ncu_csv(
            g_res["stdout"],
            g_res["stderr"],
            g_res["returncode"],
            requested_metrics=NCU_TARGET_METRICS,
        )
        records.append(
            build_probe_record(
                probe_name="ncu_cuda_graph",
                measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                status=g_parsed["status"],
                metrics=g_parsed["metrics"],
                error_code=g_parsed["error_code"],
                raw_stderr_snippet=g_parsed["raw_stderr_snippet"],
                details={
                    "ncu_path": ncu_path,
                    "graph_profiling_mode": graph_prof_mode,
                    "kernels_profiled": g_parsed["kernels_profiled"],
                    "numeric_metric_count": g_parsed["numeric_metric_count"],
                    "returncode": g_res["returncode"],
                    "elapsed_sec": g_res["elapsed_sec"],
                },
            )
        )

    return records


# ---------------------------------------------------------------------------
# Probe Path (2): Triton Proton (SC26 LLMProf Path)
# ---------------------------------------------------------------------------


def probe_triton_proton(
    workload: FlashDualTTTWorkload,
    clean_timings: Dict[str, Any],
    args: argparse.Namespace,
    raw_diag: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Pass B (`hw_counter`): Dedicated Triton Proton profiling + overhead ratio + PC sampling."""
    records: List[Dict[str, Any]] = []
    proton_diag: Dict[str, Any] = {
        "proton_viewer_path": locate_binary("proton-viewer"),
    }
    raw_diag["triton_proton"] = proton_diag

    try:
        import triton.profiler as proton

        proton_diag["importable"] = True
        proton_diag["attributes"] = sorted(
            a for a in dir(proton) if not a.startswith("_")
        )[:64]
        try:
            proton_diag["start_signature"] = str(inspect.signature(proton.start))
        except Exception:
            proton_diag["start_signature"] = None
    except Exception as exc:
        proton_diag["importable"] = False
        proton_diag["import_error"] = repr(exc)
        for pname in (
            "proton_cupti_eager",
            "proton_cupti_cuda_graph",
            "proton_instrumentation",
            "proton_pcsampling",
        ):
            records.append(
                build_probe_record(
                    probe_name=pname,
                    measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                    status=STATUS_NOT_COLLECTED,
                    metrics={
                        "proton_kernel_count": None,
                        "proton_total_kernel_ns": None,
                    },
                    error_code="PROTON_NOT_INSTALLED",
                    raw_stderr_snippet=repr(exc),
                )
            )
        return records

    scope_ctx = getattr(proton, "scope", None)

    def _run_proton_pass(
        *,
        probe_name: str,
        backend: str,
        run_fn: Callable[[], Any],
        clean_lat: Optional[Dict[str, Any]],
        exec_label: str,
    ) -> Dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix=f"dualpage_{probe_name}_") as tmpdir:
            prof_base = str(Path(tmpdir) / probe_name)
            pass_diag: Dict[str, Any] = {"backend": backend, "exec_label": exec_label}
            try:
                start_meta = _call_proton_start(proton, name=prof_base, backend=backend, data="tree")
                pass_diag["start_meta"] = start_meta
                ctx = scope_ctx(exec_label) if callable(scope_ctx) else contextlib.nullcontext()
                with ctx:
                    prof_lat = _time_cuda_events(run_fn, warmup=args.warmup, iters=args.iters)
                torch.cuda.synchronize()
                proton.finalize()

                out_files = sorted(glob.glob(f"{prof_base}*"))
                pass_diag["output_files"] = [
                    {"name": os.path.basename(f), "bytes": os.path.getsize(f)}
                    for f in out_files
                    if os.path.isfile(f)
                ]
                chosen = next((f for f in out_files if os.path.isfile(f) and os.path.getsize(f) > 0), None)
                if chosen is None:
                    proton_diag[probe_name] = pass_diag
                    return build_probe_record(
                        probe_name=probe_name,
                        measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                        status=STATUS_NOT_COLLECTED,
                        metrics={
                            "proton_kernel_count": None,
                            "proton_total_kernel_ns": None,
                        },
                        error_code="PROTON_EMPTY_OR_MISSING_OUTPUT",
                        raw_stderr_snippet=f"No non-empty profile file generated under {prof_base}*",
                        details=pass_diag,
                    )

                raw_text = Path(chosen).read_text(encoding="utf-8", errors="replace")
                parsed = parse_proton_hatchet(raw_text)
                pass_diag["profile_bytes"] = len(raw_text)
                pass_diag["hatchet_excerpt"] = truncate_text(raw_text, max_chars=2500)
                pass_diag["parsed_summary"] = {
                    "valid": parsed["valid"],
                    "node_count": parsed["node_count"],
                    "metric_keys": parsed["metric_keys"],
                    "dualpage_kernel_count": len(parsed["dualpage_kernel_entries"]),
                    "total_kernel_ns": parsed["total_kernel_ns"],
                }
                proton_diag[probe_name] = pass_diag

                clean_med = clean_lat.get("median_ms") if isinstance(clean_lat, dict) else None
                clean_mean = clean_lat.get("mean_ms") if isinstance(clean_lat, dict) else None
                ratio_med = compute_overhead_inflation_ratio(clean_med, prof_lat["median_ms"])
                ratio_mean = compute_overhead_inflation_ratio(clean_mean, prof_lat["mean_ms"])

                if not parsed["valid"]:
                    return build_probe_record(
                        probe_name=probe_name,
                        measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                        status=STATUS_NOT_COLLECTED,
                        metrics={
                            "proton_kernel_count": None,
                            "proton_total_kernel_ns": None,
                        },
                        error_code=parsed["error_code"] or "PROTON_PARSE_FAILED",
                        raw_stderr_snippet=truncate_text(raw_text, max_chars=1200),
                        details={
                            "backend": backend,
                            "profile_bytes": len(raw_text),
                            "profiled_timing_ms": prof_lat,
                            "overhead_inflation_ratio_median": ratio_med,
                        },
                    )

                return build_probe_record(
                    probe_name=probe_name,
                    measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                    status=STATUS_COLLECTED,
                    metrics={
                        "proton_kernel_count": len(parsed["kernel_entries"]),
                        "proton_dualpage_kernel_count": len(parsed["dualpage_kernel_entries"]),
                        "proton_total_kernel_ns": parsed["total_kernel_ns"],
                    },
                    details={
                        "backend": backend,
                        "exec_label": exec_label,
                        "profile_bytes": len(raw_text),
                        "metric_keys": parsed["metric_keys"],
                        "dualpage_kernels": [e["name"] for e in parsed["dualpage_kernel_entries"][:8]],
                        "clean_median_ms": clean_med,
                        "clean_mean_ms": clean_mean,
                        "profiled_median_ms": prof_lat["median_ms"],
                        "profiled_mean_ms": prof_lat["mean_ms"],
                        "overhead_inflation_ratio_median": ratio_med,
                        "overhead_inflation_ratio_mean": ratio_mean,
                    },
                )
            except Exception as exc:
                with contextlib.suppress(Exception):
                    proton.finalize()
                err_str = repr(exc)
                pass_diag["exception"] = err_str
                proton_diag[probe_name] = pass_diag
                return build_probe_record(
                    probe_name=probe_name,
                    measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                    status=STATUS_NOT_COLLECTED,
                    metrics={
                        "proton_kernel_count": None,
                        "proton_total_kernel_ns": None,
                    },
                    error_code=classify_permission_error(err_str) or "PROTON_EXECUTION_FAILED",
                    raw_stderr_snippet=err_str,
                    details={"backend": backend, "exec_label": exec_label},
                )

    # (2a) Proton CUPTI backend on eager FlashDualTTT
    records.append(
        _run_proton_pass(
            probe_name="proton_cupti_eager",
            backend="cupti",
            run_fn=workload.run_eager,
            clean_lat=clean_timings.get("eager"),
            exec_label="flash_dual_ttt_eager",
        )
    )

    # (2b) Proton CUPTI backend on CUDA Graph 2-Graph replay
    if workload.cuda_graph_captured:
        records.append(
            _run_proton_pass(
                probe_name="proton_cupti_cuda_graph",
                backend="cupti",
                run_fn=workload.replay_two_graphs,
                clean_lat=clean_timings.get("cuda_graph"),
                exec_label="flash_dual_ttt_cuda_graph",
            )
        )
    else:
        records.append(
            build_probe_record(
                probe_name="proton_cupti_cuda_graph",
                measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                status=STATUS_NOT_COLLECTED,
                metrics={"proton_kernel_count": None, "proton_total_kernel_ns": None},
                error_code="CUDA_GRAPH_UNAVAILABLE",
                raw_stderr_snippet=workload.cuda_graph_capture_error or "CUDA Graph not captured",
            )
        )

    # (2c) Proton instrumentation backend check (eager)
    records.append(
        _run_proton_pass(
            probe_name="proton_instrumentation",
            backend="instrumentation",
            run_fn=workload.run_eager,
            clean_lat=clean_timings.get("eager"),
            exec_label="flash_dual_ttt_instrumentation",
        )
    )

    # (2d) Proton PC sampling in isolated subprocess (prevents CUPTI context corruption)
    pc_cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--proton-pcsampling-mode",
        "--batch-size",
        str(args.batch_size),
        "--num-pages",
        str(args.num_pages),
        "--chunk-size",
        str(args.chunk_size),
        "--d-ff",
        str(args.d_ff),
        "--d-model",
        str(args.d_model),
    ]
    pc_res = _run_subprocess(pc_cmd, timeout_sec=args.subprocess_timeout)
    proton_diag["pcsampling_subprocess"] = _diag_entry(pc_res)

    pc_payload: Optional[Dict[str, Any]] = None
    for line in reversed((pc_res["stdout"] or "").splitlines()):
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                pc_payload = json.loads(stripped)
                break
            except json.JSONDecodeError:
                continue

    if pc_payload and pc_payload.get("status") == STATUS_COLLECTED:
        parsed_pc = pc_payload.get("hatchet_parsed") or {}
        records.append(
            build_probe_record(
                probe_name="proton_pcsampling",
                measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                status=STATUS_COLLECTED,
                metrics={
                    "proton_kernel_count": len(parsed_pc.get("kernel_entries", [])),
                    "proton_total_kernel_ns": parsed_pc.get("total_kernel_ns"),
                    "proton_pcsampling_samples": parsed_pc.get("pcsampling_sample_count"),
                },
                details={
                    "backend_used": pc_payload.get("backend_used"),
                    "profile_bytes": pc_payload.get("profile_bytes"),
                    "metric_keys": parsed_pc.get("metric_keys", []),
                    "attempts": pc_payload.get("attempts", []),
                },
            )
        )
    else:
        combined_pc = f"{pc_res['stdout']}\n{pc_res['stderr']}"
        err_code = (
            (pc_payload or {}).get("error_code")
            or classify_permission_error(combined_pc)
            or f"PROTON_PCSAMPLING_EXIT_{pc_res['returncode']}"
        )
        records.append(
            build_probe_record(
                probe_name="proton_pcsampling",
                measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                status=STATUS_NOT_COLLECTED,
                metrics={
                    "proton_kernel_count": None,
                    "proton_total_kernel_ns": None,
                    "proton_pcsampling_samples": None,
                },
                error_code=err_code,
                raw_stderr_snippet=truncate_text(
                    pc_res["stderr"] or pc_res["stdout"], max_chars=1500
                ),
                details={
                    "returncode": pc_res["returncode"],
                    "attempts": (pc_payload or {}).get("attempts", []),
                },
            )
        )

    return records


# ---------------------------------------------------------------------------
# Probe Path (3): CUPTI / `nsys` / `torch.profiler`
# ---------------------------------------------------------------------------


def probe_nsys_and_torch_profiler(
    workload: FlashDualTTTWorkload,
    clean_timings: Dict[str, Any],
    args: argparse.Namespace,
    raw_diag: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Probe `nsys` kernel trace, `nsys` GPU metrics permissions, and `torch.profiler` CUPTI."""
    records: List[Dict[str, Any]] = []
    nsys_path = locate_binary("nsys", extra_globs=NSYS_SEARCH_GLOBS)
    nsys_diag: Dict[str, Any] = {"binary_path": nsys_path}
    raw_diag["nsys"] = nsys_diag

    base_script_cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--single-kernel-mode",
        "--batch-size",
        str(args.batch_size),
        "--num-pages",
        str(args.num_pages),
        "--chunk-size",
        str(args.chunk_size),
        "--d-ff",
        str(args.d_ff),
        "--d-model",
        str(args.d_model),
        "--single-kernel-launches",
        "2",
    ]

    if not nsys_path:
        for pname in ("nsys_kernel_trace", "nsys_gpu_metrics"):
            records.append(
                build_probe_record(
                    probe_name=pname,
                    measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                    status=STATUS_NOT_COLLECTED,
                    metrics={
                        "nsys_kernel_count": None,
                        "nsys_gpu_metrics_collected": None,
                    },
                    error_code="NSYS_NOT_FOUND",
                    raw_stderr_snippet="nsys binary not found in PATH or standard NVIDIA install directories.",
                )
            )
    else:
        ver_res = _run_subprocess([nsys_path, "--version"], timeout_sec=20)
        nsys_diag["version"] = _diag_entry(ver_res, max_chars=2000)
        nsys_version = (ver_res["stdout"] or ver_res["stderr"]).strip().splitlines()[:3]

        with tempfile.TemporaryDirectory(prefix="dualpage_nsys_") as tmpdir:
            # (3a) `nsys profile --stats=true` CUPTI trace check
            rep_trace = str(Path(tmpdir) / "trace_rep")
            trace_cmd = [
                nsys_path,
                "profile",
                "--trace=cuda,nvtx",
                "--stats=true",
                "--force-overwrite=true",
                "-o",
                rep_trace,
                *base_script_cmd,
                "--exec-mode",
                "both",
            ]
            tr_res = _run_subprocess(trace_cmd, timeout_sec=args.subprocess_timeout)
            nsys_diag["kernel_trace"] = _diag_entry(tr_res)
            tr_parsed = parse_nsys_stats_output(
                tr_res["stdout"], tr_res["stderr"], tr_res["returncode"], expect_gpu_metrics=False
            )
            records.append(
                build_probe_record(
                    probe_name="nsys_kernel_trace",
                    measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                    status=tr_parsed["status"],
                    metrics={
                        "nsys_kernel_count": tr_parsed["kernel_row_count"]
                        if tr_parsed["status"] == STATUS_COLLECTED
                        else None,
                    },
                    error_code=tr_parsed["error_code"],
                    raw_stderr_snippet=tr_parsed["raw_stderr_snippet"],
                    details={
                        "nsys_path": nsys_path,
                        "nsys_version": nsys_version,
                        "dualpage_kernel_rows": tr_parsed["dualpage_kernel_rows"],
                        "sample_kernel_rows": tr_parsed["sample_kernel_rows"][:5],
                        "returncode": tr_res["returncode"],
                        "elapsed_sec": tr_res["elapsed_sec"],
                    },
                )
            )

            # (3b) `nsys profile --gpu-metrics-device=all` (or `--gpu-metrics-devices=all`) check
            rep_metrics = str(Path(tmpdir) / "metrics_rep")
            gpu_flag = "--gpu-metrics-device=all"
            gm_cmd = [
                nsys_path,
                "profile",
                "--trace=cuda",
                gpu_flag,
                "--stats=true",
                "--force-overwrite=true",
                "-o",
                rep_metrics,
                *base_script_cmd,
                "--exec-mode",
                "eager",
            ]
            gm_res = _run_subprocess(gm_cmd, timeout_sec=args.subprocess_timeout)
            nsys_diag["gpu_metrics"] = _diag_entry(gm_res)

            # Handle nsys 2024.5+ flag rename (`--gpu-metrics-devices=all`)
            if (
                gm_res["returncode"] != 0
                and "unrecognized option" in f"{gm_res['stdout']}\n{gm_res['stderr']}".lower()
            ):
                gpu_flag = "--gpu-metrics-devices=all"
                gm_cmd[3] = gpu_flag
                gm_res = _run_subprocess(gm_cmd, timeout_sec=args.subprocess_timeout)
                nsys_diag["gpu_metrics_retry_plural"] = _diag_entry(gm_res)

            gm_parsed = parse_nsys_stats_output(
                gm_res["stdout"], gm_res["stderr"], gm_res["returncode"], expect_gpu_metrics=True
            )

            # Secondary verification: ALWAYS require both a real `.nsys-rep` file AND
            # verified non-empty `gpu_metric_summary` stats before claiming `collected`.
            gm_rep_file = f"{rep_metrics}.nsys-rep"
            gm_stats_verified: Optional[bool] = None
            if gm_parsed["status"] == STATUS_COLLECTED:
                if not os.path.isfile(gm_rep_file):
                    gm_stats_verified = False
                    gm_parsed["status"] = STATUS_NOT_COLLECTED
                    gm_parsed["error_code"] = "NSYS_GPU_METRICS_MISSING_REPORT"
                    gm_parsed["raw_stderr_snippet"] = truncate_text(
                        gm_res["stderr"] or gm_res["stdout"] or f"Missing report file: {gm_rep_file}",
                        max_chars=1500,
                    )
                else:
                    st_res = _run_subprocess(
                        [nsys_path, "stats", "--report", "gpu_metric_summary", gm_rep_file],
                        timeout_sec=30,
                    )
                    nsys_diag["gpu_metrics_stats_check"] = _diag_entry(st_res, max_chars=4000)
                    st_comb = f"{st_res['stdout']}\n{st_res['stderr']}".lower()
                    if (
                        st_res["returncode"] == 0
                        and any(
                            tok in st_comb
                            for tok in ("sm active", "dram", "tensor", "gpu metric", "avg")
                        )
                        and not any(
                            bad in st_comb for bad in ("no data", "does not contain", "not found")
                        )
                    ):
                        gm_stats_verified = True
                    else:
                        gm_stats_verified = False
                        gm_parsed["status"] = STATUS_NOT_COLLECTED
                        gm_parsed["error_code"] = (
                            classify_permission_error(st_comb)
                            or (
                                "NSYS_GPU_METRICS_EMPTY_REPORT"
                                if any(
                                    bad in st_comb
                                    for bad in ("does not contain", "no data", "not found")
                                )
                                else f"NSYS_GPU_METRICS_STATS_EXIT_{st_res['returncode']}"
                            )
                        )
                        gm_parsed["raw_stderr_snippet"] = truncate_text(
                            st_res["stderr"]
                            or st_res["stdout"]
                            or "nsys stats gpu_metric_summary failed verification",
                            max_chars=1500,
                        )

            records.append(
                build_probe_record(
                    probe_name="nsys_gpu_metrics",
                    measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                    status=gm_parsed["status"],
                    metrics={
                        "nsys_gpu_metrics_collected": True
                        if gm_parsed["status"] == STATUS_COLLECTED
                        else None,
                    },
                    error_code=gm_parsed["error_code"],
                    raw_stderr_snippet=gm_parsed["raw_stderr_snippet"],
                    details={
                        "nsys_path": nsys_path,
                        "gpu_metrics_flag": gpu_flag,
                        "gpu_metrics_stats_verified": gm_stats_verified,
                        "returncode": gm_res["returncode"],
                        "elapsed_sec": gm_res["elapsed_sec"],
                    },
                )
            )

    # (3c) `torch.profiler` CUPTI activity tracing (strictly decoupled from Pass A!)
    tp_diag: Dict[str, Any] = {}
    raw_diag["torch_profiler"] = tp_diag
    try:
        from torch.profiler import ProfilerActivity, profile

        eager_prof_lat: Optional[Dict[str, Any]] = None
        graph_prof_lat: Optional[Dict[str, Any]] = None
        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=True,
        ) as prof:
            eager_prof_lat = _time_cuda_events(
                workload.run_eager, warmup=min(3, args.warmup), iters=min(20, args.iters)
            )
            if workload.cuda_graph_captured:
                graph_prof_lat = _time_cuda_events(
                    workload.replay_two_graphs,
                    warmup=min(3, args.warmup),
                    iters=min(20, args.iters),
                )

        cuda_events: List[Dict[str, Any]] = []
        dualpage_events: List[Dict[str, Any]] = []
        total_cuda_us = 0.0
        for evt in prof.key_averages():
            # PyTorch 2.4+ uses `self_device_time_total`; older uses `self_cuda_time_total`
            self_dev_us = getattr(evt, "self_device_time_total", None)
            if self_dev_us is None:
                self_dev_us = getattr(evt, "self_cuda_time_total", 0.0)
            self_dev_us = float(self_dev_us or 0.0)
            if self_dev_us > 0.0:
                entry = {
                    "key": str(evt.key),
                    "count": int(evt.count),
                    "self_cuda_us": round(self_dev_us, 3),
                }
                cuda_events.append(entry)
                total_cuda_us += self_dev_us
                if "flash_dual_ttt" in str(evt.key).lower():
                    dualpage_events.append(entry)

        cuda_events.sort(key=lambda x: x["self_cuda_us"], reverse=True)
        tp_diag["top_cuda_events"] = cuda_events[:15]
        tp_diag["dualpage_events"] = dualpage_events[:10]

        clean_eager_med = (clean_timings.get("eager") or {}).get("median_ms")
        clean_graph_med = (clean_timings.get("cuda_graph") or {}).get("median_ms")
        eager_ratio = compute_overhead_inflation_ratio(
            clean_eager_med, eager_prof_lat["median_ms"] if eager_prof_lat else None
        )
        graph_ratio = compute_overhead_inflation_ratio(
            clean_graph_med, graph_prof_lat["median_ms"] if graph_prof_lat else None
        )

        if cuda_events:
            records.append(
                build_probe_record(
                    probe_name="torch_profiler_cupti",
                    measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                    status=STATUS_COLLECTED,
                    metrics={
                        "torch_profiler_cuda_kernel_count": len(cuda_events),
                        "torch_profiler_dualpage_kernel_count": len(dualpage_events),
                        "torch_profiler_total_cuda_us": round(total_cuda_us, 3),
                    },
                    details={
                        "dualpage_events": dualpage_events[:8],
                        "top_cuda_kernels": [e["key"] for e in cuda_events[:8]],
                        "eager_clean_median_ms": clean_eager_med,
                        "eager_profiled_median_ms": eager_prof_lat["median_ms"]
                        if eager_prof_lat
                        else None,
                        "cuda_graph_clean_median_ms": clean_graph_med,
                        "cuda_graph_profiled_median_ms": graph_prof_lat["median_ms"]
                        if graph_prof_lat
                        else None,
                        "eager_overhead_inflation_ratio_median": eager_ratio,
                        "cuda_graph_overhead_inflation_ratio_median": graph_ratio,
                    },
                )
            )
        else:
            records.append(
                build_probe_record(
                    probe_name="torch_profiler_cupti",
                    measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                    status=STATUS_NOT_COLLECTED,
                    metrics={
                        "torch_profiler_cuda_kernel_count": None,
                        "torch_profiler_total_cuda_us": None,
                    },
                    error_code="TORCH_PROFILER_NO_CUDA_EVENTS",
                    raw_stderr_snippet="torch.profiler captured 0 CUDA device-time events.",
                )
            )
    except Exception as exc:
        tp_diag["exception"] = repr(exc)
        records.append(
            build_probe_record(
                probe_name="torch_profiler_cupti",
                measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                status=STATUS_NOT_COLLECTED,
                metrics={
                    "torch_profiler_cuda_kernel_count": None,
                    "torch_profiler_total_cuda_us": None,
                },
                error_code=classify_permission_error(repr(exc)) or "TORCH_PROFILER_FAILED",
                raw_stderr_snippet=repr(exc),
            )
        )

    return records


# ---------------------------------------------------------------------------
# Probe Path (4): NVML (`pynvml` / `nvidia-smi`) + Clock Locking Check
# ---------------------------------------------------------------------------


def probe_nvml_and_clock_lock(
    workload: FlashDualTTTWorkload,
    args: argparse.Namespace,
    raw_diag: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Sample real NVML telemetry during an active GPU burst + test `nvidia-smi -lgc`."""
    records: List[Dict[str, Any]] = []
    nvml_diag: Dict[str, Any] = {}
    raw_diag["nvml"] = nvml_diag

    pynvml_mod = None
    pynvml_handle = None
    try:
        import pynvml as _pynvml

        _pynvml.nvmlInit()
        pynvml_handle = _pynvml.nvmlDeviceGetHandleByIndex(0)
        pynvml_mod = _pynvml
        nvml_diag["pynvml_available"] = True
    except Exception as exc:
        nvml_diag["pynvml_available"] = False
        nvml_diag["pynvml_init_error"] = repr(exc)

    def _sample_once_pynvml() -> Optional[Dict[str, Any]]:
        if pynvml_mod is None or pynvml_handle is None:
            return None
        sample: Dict[str, Any] = {"source": "pynvml", "t_monotonic": round(time.monotonic(), 4)}
        try:
            sample["power_w"] = pynvml_mod.nvmlDeviceGetPowerUsage(pynvml_handle) / 1000.0
        except Exception:
            sample["power_w"] = None
        try:
            util = pynvml_mod.nvmlDeviceGetUtilizationRates(pynvml_handle)
            sample["sm_util_pct"] = float(util.gpu)
            sample["mem_util_pct"] = float(util.memory)
        except Exception:
            sample["sm_util_pct"] = None
            sample["mem_util_pct"] = None
        try:
            sample["graphics_clock_mhz"] = float(
                pynvml_mod.nvmlDeviceGetClockInfo(pynvml_handle, pynvml_mod.NVML_CLOCK_GRAPHICS)
            )
        except Exception:
            sample["graphics_clock_mhz"] = None
        try:
            sample["memory_clock_mhz"] = float(
                pynvml_mod.nvmlDeviceGetClockInfo(pynvml_handle, pynvml_mod.NVML_CLOCK_MEM)
            )
        except Exception:
            sample["memory_clock_mhz"] = None
        try:
            sample["temperature_c"] = float(
                pynvml_mod.nvmlDeviceGetTemperature(pynvml_handle, pynvml_mod.NVML_TEMPERATURE_GPU)
            )
        except Exception:
            sample["temperature_c"] = None
        try:
            mem = pynvml_mod.nvmlDeviceGetMemoryInfo(pynvml_handle)
            sample["vram_used_mib"] = round(mem.used / (1024.0 ** 2), 2)
            sample["vram_total_mib"] = round(mem.total / (1024.0 ** 2), 2)
        except Exception:
            sample["vram_used_mib"] = None
            sample["vram_total_mib"] = None
        return sample

    def _sample_once_smi() -> Optional[Dict[str, Any]]:
        res = _run_subprocess(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=name,driver_version,power.draw,utilization.gpu,utilization.memory,"
                "clocks.current.graphics,clocks.current.memory,temperature.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            timeout_sec=10,
        )
        if res["returncode"] != 0:
            return None
        parsed = parse_nvidia_smi_csv(res["stdout"])
        if parsed is not None:
            parsed["t_monotonic"] = round(time.monotonic(), 4)
        return parsed

    samples: List[Dict[str, Any]] = []
    stop_evt = threading.Event()
    sample_interval_s = 0.05 if pynvml_mod is not None else 0.2

    def _sampler_worker() -> None:
        while not stop_evt.is_set():
            s = _sample_once_pynvml() if pynvml_mod is not None else _sample_once_smi()
            if s is not None:
                samples.append(s)
            stop_evt.wait(sample_interval_s)

    # Active GPU burst using real FlashDualTTT (CUDA Graph replay preferred for max SM load)
    burst_fn = workload.replay_two_graphs if workload.cuda_graph_captured else workload.run_eager_pair
    burst_sec = max(0.5, float(args.nvml_burst_sec))
    sampler_thread = threading.Thread(target=_sampler_worker, daemon=True)
    sampler_thread.start()

    burst_iters = 0
    t_start = time.perf_counter()
    try:
        while (time.perf_counter() - t_start) < burst_sec:
            burst_fn()
            burst_iters += 1
            if burst_iters % 8 == 0:
                torch.cuda.synchronize()
        torch.cuda.synchronize()
    finally:
        stop_evt.set()
        sampler_thread.join(timeout=5.0)
    burst_elapsed = round(time.perf_counter() - t_start, 4)

    # Independent nvidia-smi snapshot cross-check
    smi_snapshot = _sample_once_smi()
    nvml_diag["smi_snapshot"] = smi_snapshot
    nvml_diag["burst_iters"] = burst_iters
    nvml_diag["burst_elapsed_sec"] = burst_elapsed
    nvml_diag["sample_count"] = len(samples)
    nvml_diag["samples_head"] = samples[:5]
    nvml_diag["samples_tail"] = samples[-5:]

    if not samples and smi_snapshot is not None:
        samples.append(smi_snapshot)

    nvml_summary = summarize_nvml_samples(samples)
    if pynvml_mod is not None:
        with contextlib.suppress(Exception):
            pynvml_mod.nvmlShutdown()

    if nvml_summary["n_samples"] > 0 and nvml_summary["non_empty_metric_fields"] >= 4:
        records.append(
            build_probe_record(
                probe_name="nvml_active_burst",
                measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                status=STATUS_COLLECTED,
                metrics={
                    "power_w_median": nvml_summary["power_w_median"],
                    "power_w_max": nvml_summary["power_w_max"],
                    "sm_util_pct_median": nvml_summary["sm_util_pct_median"],
                    "sm_util_pct_max": nvml_summary["sm_util_pct_max"],
                    "mem_util_pct_median": nvml_summary["mem_util_pct_median"],
                    "graphics_clock_mhz_median": nvml_summary["graphics_clock_mhz_median"],
                    "memory_clock_mhz_median": nvml_summary["memory_clock_mhz_median"],
                    "temperature_c_max": nvml_summary["temperature_c_max"],
                    "vram_used_mib_max": nvml_summary["vram_used_mib_max"],
                },
                details={
                    "telemetry_source": "pynvml" if nvml_diag["pynvml_available"] else "nvidia_smi",
                    "n_samples": nvml_summary["n_samples"],
                    "burst_iters": burst_iters,
                    "burst_elapsed_sec": burst_elapsed,
                    "full_summary": nvml_summary,
                    "smi_crosscheck": smi_snapshot,
                },
            )
        )
    else:
        records.append(
            build_probe_record(
                probe_name="nvml_active_burst",
                measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                status=STATUS_NOT_COLLECTED,
                metrics={
                    "power_w_median": None,
                    "sm_util_pct_median": None,
                    "mem_util_pct_median": None,
                    "graphics_clock_mhz_median": None,
                    "memory_clock_mhz_median": None,
                    "temperature_c_max": None,
                    "vram_used_mib_max": None,
                },
                error_code="NVML_NO_VALID_SAMPLES",
                raw_stderr_snippet=nvml_diag.get("pynvml_init_error", "No valid NVML/nvidia-smi samples."),
                details={"burst_iters": burst_iters, "n_samples": nvml_summary["n_samples"]},
            )
        )

    # Test `nvidia-smi -lgc` clock locking permission (ALWAYS reset `-rgc` if permitted!)
    target_clk = int(round(nvml_summary.get("graphics_clock_mhz_median") or 1005))
    lgc_res = _run_subprocess(
        ["nvidia-smi", "-i", "0", "-lgc", f"{target_clk},{target_clk}"],
        timeout_sec=15,
    )
    nvml_diag["clock_lock"] = _diag_entry(lgc_res, max_chars=2000)
    lgc_parsed = parse_clock_lock_result(lgc_res["stdout"], lgc_res["stderr"], lgc_res["returncode"])

    if lgc_parsed["status"] == STATUS_COLLECTED:
        rgc_res = _run_subprocess(["nvidia-smi", "-i", "0", "-rgc"], timeout_sec=15)
        nvml_diag["clock_reset"] = _diag_entry(rgc_res, max_chars=2000)
        records.append(
            build_probe_record(
                probe_name="nvml_clock_lock",
                measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                status=STATUS_COLLECTED,
                metrics={"clock_lock_permitted": True},
                details={
                    "tested_clock_mhz": target_clk,
                    "reset_returncode": rgc_res["returncode"],
                },
            )
        )
    else:
        records.append(
            build_probe_record(
                probe_name="nvml_clock_lock",
                measurement_mode=MEASUREMENT_MODE_HW_COUNTER,
                status=STATUS_NOT_COLLECTED,
                metrics={"clock_lock_permitted": None},
                error_code=lgc_parsed["error_code"],
                raw_stderr_snippet=lgc_parsed["raw_stderr_snippet"],
                details={
                    "tested_clock_mhz": target_clk,
                    "returncode": lgc_res["returncode"],
                },
            )
        )

    return records


# ---------------------------------------------------------------------------
# Output Persistence & CLI Entrypoint
# ---------------------------------------------------------------------------


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())


def _write_jsonl(path: Path, records: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "DualPage Round 4 Hardware Counter & Profiling Permission Probe "
            "(Hardware-Measured Only QC)."
        )
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(DUALPAGE_ROOT / "results" / "round4_l4_probe"),
        help="Directory to write probe_summary.json, probe_records.jsonl, raw_diagnostics.json.",
    )
    parser.add_argument("--batch-size", type=int, default=4, help="FlashDualTTT batch size B.")
    parser.add_argument("--num-pages", type=int, default=4, help="Committed pages per request.")
    parser.add_argument("--chunk-size", type=int, default=1024, help="Tokens per TTT page C.")
    parser.add_argument("--d-ff", type=int, default=9728, help="MLP intermediate dim (Qwen3-4B=9728).")
    parser.add_argument("--d-model", type=int, default=2560, help="Hidden dim (Qwen3-4B=2560).")
    parser.add_argument("--warmup", type=int, default=10, help="CUDA warmup iterations.")
    parser.add_argument("--iters", type=int, default=50, help="Timed CUDA event iterations.")
    parser.add_argument(
        "--nvml-burst-sec",
        type=float,
        default=1.5,
        help="Active GPU burst duration (seconds) during NVML telemetry sampling.",
    )
    parser.add_argument(
        "--subprocess-timeout",
        type=int,
        default=180,
        help="Timeout (seconds) for ncu / nsys / Proton PC sampling subprocesses.",
    )
    # Internal subprocess worker flags (used by ncu / nsys / Proton PC sampling)
    parser.add_argument(
        "--single-kernel-mode",
        action="store_true",
        help="Internal mode: launch minimal real FlashDualTTT workload for ncu/nsys subprocess.",
    )
    parser.add_argument(
        "--exec-mode",
        choices=("eager", "cuda_graph", "both"),
        default="eager",
        help="Execution mode for --single-kernel-mode.",
    )
    parser.add_argument(
        "--single-kernel-launches",
        type=int,
        default=1,
        help="Number of launches in --single-kernel-mode.",
    )
    parser.add_argument(
        "--proton-pcsampling-mode",
        action="store_true",
        help="Internal mode: isolated subprocess to test Triton Proton PC sampling.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    # Hard GPU pre-flight check applies to ALL execution modes.
    enforce_gpu_preflight()

    if args.single_kernel_mode:
        return run_single_kernel_mode(args)
    if args.proton_pcsampling_mode:
        return run_proton_pcsampling_subprocess_mode(args)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    run_metadata = collect_gpu_preflight_metadata()
    workload = create_flash_dual_ttt_workload(
        batch_size=args.batch_size,
        num_pages=args.num_pages,
        chunk_size=args.chunk_size,
        d_ff=args.d_ff,
        d_model=args.d_model,
        capture_graphs=True,
    )
    workload_config = {
        "kernel": "flash_dual_ttt",
        "batch_size": workload.batch_size,
        "num_pages": workload.num_pages,
        "chunk_size": workload.chunk_size,
        "private_tokens": workload.num_pages * workload.chunk_size,
        "d_ff": workload.d_ff,
        "d_model": workload.d_model,
        "split_t": workload.split_t,
        "dtype": "bfloat16",
        "out_dtype": "float32",
        "cuda_graph_captured": workload.cuda_graph_captured,
        "cuda_graph_sync_error": workload.cuda_graph_sync_error,
        "kernel_telemetry": workload.kernel_telemetry,
    }

    all_records: List[Dict[str, Any]] = []
    raw_diagnostics: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "timestamp_utc": utc_now_iso(),
        "run_metadata": run_metadata,
    }

    # Strictly separated analytic reference (NEVER backfills hardware metrics)
    all_records.append(
        compute_analytic_workload_reference(
            batch_size=workload.batch_size,
            num_pages=workload.num_pages,
            chunk_size=workload.chunk_size,
            d_ff=workload.d_ff,
            d_model=workload.d_model,
            peak_bw_gbs=run_metadata.get("peak_bw_gbs_ref"),
        )
    )

    # Pass A: Clean Timing Pass (zero profiler attached)
    clean_records, clean_timings = run_clean_timing_pass(
        workload, warmup=args.warmup, iters=args.iters
    )
    all_records.extend(clean_records)

    # Probe (1): Nsight Compute (`ncu`)
    all_records.extend(probe_ncu(args, raw_diagnostics))

    # Probe (2): Triton Proton (`cupti`, `instrumentation`, `cupti_pcsampling`)
    all_records.extend(probe_triton_proton(workload, clean_timings, args, raw_diagnostics))

    # Probe (3): CUPTI / `nsys` / `torch.profiler`
    all_records.extend(
        probe_nsys_and_torch_profiler(workload, clean_timings, args, raw_diagnostics)
    )

    # Probe (4): NVML (`pynvml` / `nvidia-smi`) + Clock Locking
    all_records.extend(probe_nvml_and_clock_lock(workload, args, raw_diagnostics))

    summary = build_go_no_go_summary(all_records, run_metadata, workload_config)

    _write_jsonl(out_dir / "probe_records.jsonl", all_records)
    _write_json_atomic(out_dir / "probe_summary.json", summary)
    _write_json_atomic(out_dir / "raw_diagnostics.json", raw_diagnostics)

    print(
        json.dumps(
            {
                "status": "probe_complete",
                "out_dir": str(out_dir),
                "gpu_name": run_metadata["gpu_name"],
                "available_hw_paths": summary["available_hw_paths"],
                "qc_passed": summary["qc_compliance"]["passed"],
                "recommended_r4_action": summary["recommended_r4_action"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
