#!/usr/bin/env python3
"""DualPage Round 7 Production Real-Trace Serving Evaluation Runner.

Drives symmetric, zero-output-truncation continuous-batching serving evaluations on:
  - Mooncake FAST'25 Tool-Agent (`toolagent_trace.jsonl`, S1@15% / S2@45% / S3@75%, n=100)
  - Qwen-Bailian Coder (`qwen_coder_blksz_16.jsonl`, unbiased whole-session seeds {42, 123, 777}, n>=40)

Across all 3 core baselines (`dp_ca_skirental`, `cow_pllm_fp32`, `cow_rw_ttt_bf16`) plus
the controlled `dualpage_autopromo` (`DualPage w/o Ctrl`) `same_pool` vs `safe_pool` ablation:
  - `--stage l4_gate`           : L4 7-run end-to-end gate + wall-time CU calibration (`r7_l4_calibration.json`)
  - `--stage first_two_batches` : Dual-insurance 6-run knee gate (Mooncake S1 + Qwen s42 x 3 core baselines)
  - `--stage full_matrix`       : Full 38-run/GPU symmetric matrix (18 Mooncake + 20 Qwen-Coder; 76 dual-GPU)

All runs enforce:
  - Exact 40-field Option B v2.1 L1 schema (`schema_version="dualpage_r6_option_b_v2_1"`, `clean_timing`)
  - 100% raw output preservation (`zero_output_truncation=True`, `truncated_requests=0`, `resolved_max_gen_cap=16384`)
  - Minimal `static_kv_max_seq_len=256` with causal `publish_prefixes` in `SharedPrefixKVCache`
  - Symmetric bounded LRU unreferenced prefix/anchor eviction across DualPage & CoW baselines
  - Pinned HF model revision (`db3abb638f0af403413c190401e986ebe6033580`) + `ttt_weights_sha256` provenance
  - Complete per-request L2 trajectories (`.jsonl.gz`) and NVML clock/VRAM snapshots
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

EXP_DIR = Path(__file__).resolve().parent
SRC_DIR = EXP_DIR.parent / "src"
for _p in (str(SRC_DIR), str(EXP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dualpage.config import DualPageConfig, get_ncu_calibrated_hw_params
from dualpage.kernels.flash_dual_ttt import (
    get_max_kernel_spills,
    get_triton_kernel_stats,
    recommended_split_t,
    reset_triton_kernel_stats,
)
from dualpage.qwen3_engine import Qwen3DualPageEngine, load_ttt_weights_from_checkpoint
from dualpage.serving_engine import (
    DEFAULT_SLO_TIERS,
    ITL_DEFINITION,
    R6_L1_SCHEMA_VERSION,
    ContinuousBatchingDriver,
    RequestSpec,
)

from common import (
    append_jsonl,
    append_jsonl_gz,
    ensure_dir,
    get_peak_vram_mb,
    load_completed_keys,
    write_json,
)
from r2_utils import (
    SyntheticTokenizer,
    clone_config,
    extract_actual_path,
    extract_vram_breakdown,
    is_oom_error,
    release_model_obj,
)
from real_trace_loader import (
    CHUNK_SIZE_C,
    MAX_CONTEXT_TOKENS,
    RAW_TRACE_SHA256,
    WORKLOAD_MOONCAKE,
    WORKLOAD_QWEN_CODER,
    load_mooncake_slice,
    load_qwen_coder_slice,
    sha256_file,
)


# ---------------------------------------------------------------------------
# Frozen Round 7 Constants & Symmetric GPU Profiles
# ---------------------------------------------------------------------------

DEFAULT_MODEL_ID: str = "zhongweixie/inplace-ttt-qwen3-4b-64k-ttt"
PINNED_MODEL_REVISION: str = "db3abb638f0af403413c190401e986ebe6033580"

MEASUREMENT_MODE_CLEAN_TIMING: str = "clean_timing"
DEFAULT_PROFILER_BACKEND: str = "none_clean_timing"
DEFAULT_BUCKET_TAXONOMY: str = "decode_prefill_unified_v2_1"
DEFAULT_BAR_HEIGHT_BASIS: str = "e2e_wall_ms"

GPU_DISPLAY_NAMES: Dict[str, str] = {
    "l4": "NVIDIA L4",
    "a100": "NVIDIA A100-SXM4-40GB",
    "g4": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
}

COLAB_CU_PER_HOUR: Dict[str, float] = {
    "l4": 2.73,
    "a100": 9.59,
    "g4": 12.35,
}
DUAL_GPU_CU_HARD_CAP: float = 94.84

CORE_BASELINES: Tuple[str, ...] = ("dp_ca_skirental", "cow_pllm_fp32", "cow_rw_ttt_bf16")
ABLATION_BASELINE: str = "dualpage_autopromo"
ALL_BASELINES: Tuple[str, ...] = CORE_BASELINES + (ABLATION_BASELINE,)

MOONCAKE_SLICES: Tuple[str, ...] = ("S1", "S2", "S3")
QWEN_CODER_SEEDS: Tuple[int, ...] = (42, 123, 777)

# Symmetric per-GPU serving profiles calibrated from real Blackwell service rates & LRU-aware VRAM budgets:
#   - L4 (22.03 GiB):   B=1,  lru=1, dp_pool=6ch,  safe_pool=17ch -> peak <= 18.96 GiB (+3.07 GiB margin)
#   - A100 (39.49 GiB): B=5,  lru=4, dp_pool=14ch, safe_pool=46ch -> peak <= 37.6 GiB (+1.8 GiB margin)
#   - G4 (94.97 GiB):   B=12, lru=8, dp_pool=24ch, safe_pool=76ch -> peak <= 63.42 GiB (+31.55 GiB margin)
R7_GPU_PROFILES: Dict[str, Dict[str, Any]] = {
    "l4": {
        "max_conc": 1,
        "cg_buckets": (1,),
        "max_cached_prefixes": 1,
        "dp_pool_chunks": 6,
        "safe_pool_chunks": 17,
        "mooncake_qps": (0.25, 0.50, 0.75, 1.20),
        "mooncake_knee_idx": 1,  # 0.50 QPS for L4 gate
        "qwen_qps": (0.15, 0.25, 0.35, 0.50),
        "qwen_knee_idx": 1,  # 0.25 QPS for L4 gate
    },
    "a100": {
        "max_conc": 5,
        "cg_buckets": (1, 2, 4, 5),
        "max_cached_prefixes": 4,
        "dp_pool_chunks": 14,
        "safe_pool_chunks": 46,
        "mooncake_qps": (0.20, 0.40, 0.65, 1.00),
        "mooncake_knee_idx": 2,  # 0.65 QPS knee
        "qwen_qps": (0.06, 0.12, 0.20, 0.35),
        "qwen_knee_idx": 2,  # 0.20 QPS knee
    },
    "g4": {
        "max_conc": 12,
        "cg_buckets": (1, 2, 4, 8, 12),
        "max_cached_prefixes": 8,
        "dp_pool_chunks": 24,
        "safe_pool_chunks": 76,
        "mooncake_qps": (0.35, 0.65, 1.00, 1.50),
        "mooncake_knee_idx": 2,  # 1.00 QPS knee
        "qwen_qps": (0.10, 0.20, 0.30, 0.50),
        "qwen_knee_idx": 2,  # 0.30 QPS knee
    },
}

R7_BASELINE_SPECS: Dict[str, Dict[str, Any]] = {
    "dp_ca_skirental": {
        "backend": "dualpage",
        "promotion_policy": "cost_aware",
        "cost_aware_mode": "skirental",
        "auto_promote_shared_prefix": True,
        "use_live_vram_util": True,
        "use_calibrated_amortization": True,
        "enable_vram_guard": True,
        "enable_pool_fasttrack_guard": True,
    },
    "cow_pllm_fp32": {
        "backend": "cow_pllm_fp32",
        "promotion_policy": "auto",
        "cost_aware_mode": "skirental",
        "auto_promote_shared_prefix": False,
        "use_live_vram_util": False,
        "use_calibrated_amortization": False,
        "enable_vram_guard": False,
        "enable_pool_fasttrack_guard": False,
    },
    "cow_rw_ttt_bf16": {
        "backend": "cow_rw_ttt_bf16",
        "promotion_policy": "auto",
        "cost_aware_mode": "skirental",
        "auto_promote_shared_prefix": False,
        "use_live_vram_util": False,
        "use_calibrated_amortization": False,
        "enable_vram_guard": False,
        "enable_pool_fasttrack_guard": False,
    },
    "dualpage_autopromo": {
        "backend": "dualpage",
        "promotion_policy": "always_dual",
        "cost_aware_mode": "skirental",
        "auto_promote_shared_prefix": True,
        "use_live_vram_util": False,
        "use_calibrated_amortization": False,
        "enable_vram_guard": False,
        "enable_pool_fasttrack_guard": False,
    },
}

_CACHED_GIT_COMMIT: Optional[str] = None


# ---------------------------------------------------------------------------
# Helpers: Provenance, NVML Snapshot, Circuit Breaker & Budget
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def get_git_commit() -> str:
    global _CACHED_GIT_COMMIT
    if _CACHED_GIT_COMMIT is not None:
        return _CACHED_GIT_COMMIT
    env_commit = os.environ.get("DUALPAGE_GIT_COMMIT", "").strip()
    if env_commit:
        _CACHED_GIT_COMMIT = env_commit
        return _CACHED_GIT_COMMIT
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(EXP_DIR),
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        _CACHED_GIT_COMMIT = out or "unknown"
    except Exception:
        _CACHED_GIT_COMMIT = "unknown"
    return _CACHED_GIT_COMMIT


def compute_ttt_weights_sha256(
    conv_w: Sequence[torch.Tensor],
    proj_w: Sequence[Optional[torch.Tensor]],
) -> str:
    """Compute deterministic lowercase 64-hex SHA-256 of loaded TTT adapter tensors."""
    h = hashlib.sha256()
    for idx, t in enumerate(conv_w):
        h.update(f"conv:{idx}:".encode("ascii"))
        t_cpu = t.detach().to(device="cpu", dtype=torch.float32).contiguous()
        h.update(t_cpu.numpy().tobytes())
    for idx, t in enumerate(proj_w):
        h.update(f"proj:{idx}:".encode("ascii"))
        if t is None:
            h.update(b"None")
        else:
            t_cpu = t.detach().to(device="cpu", dtype=torch.float32).contiguous()
            h.update(t_cpu.numpy().tobytes())
    return h.hexdigest()


def _parse_optional_float(raw: str) -> Optional[float]:
    s = str(raw).strip()
    if not s or s.upper() in ("N/A", "[N/A]", "NOT SUPPORTED", "NONE"):
        return None
    try:
        v = float(s)
        return v if v == v else None
    except ValueError:
        return None


def query_nvml_snapshot(gpu_tag: str, device: torch.device) -> Dict[str, Any]:
    """Query one-shot NVML / nvidia-smi clock, power, temp & VRAM snapshot (unlocked clocks)."""
    snap: Dict[str, Any] = {
        "timestamp_utc": utc_now_iso(),
        "gpu_tag": str(gpu_tag),
        "gpu_name": GPU_DISPLAY_NAMES.get(str(gpu_tag).lower(), str(gpu_tag)),
        "sm_clock_mhz": None,
        "clock_mhz": None,
        "mem_clock_mhz": None,
        "power_w": None,
        "power_draw_w": None,
        "temp_c": None,
        "vram_used_mib": None,
        "vram_total_mib": None,
        "clock_locked": False,
        "source": "none",
    }
    if device.type != "cuda" or not torch.cuda.is_available():
        snap["sm_clock_mhz"] = 0.0
        snap["clock_mhz"] = 0.0
        snap["mem_clock_mhz"] = 0.0
        snap["power_w"] = 0.0
        snap["power_draw_w"] = 0.0
        snap["temp_c"] = 0.0
        snap["vram_used_mib"] = 0.0
        snap["vram_total_mib"] = 0.0
        snap["clock_locked"] = False
        snap["source"] = "cpu_synthetic"
        return snap

    try:
        props = torch.cuda.get_device_properties(device)
        snap["gpu_name"] = str(props.name)
        snap["vram_total_mib"] = round(float(props.total_memory) / (1024.0 ** 2), 2)
        snap["vram_used_mib"] = round(float(torch.cuda.memory_allocated(device)) / (1024.0 ** 2), 2)
    except Exception:
        pass

    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,clocks.sm,clocks.mem,power.draw,temperature.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5.0,
        ).strip()
        first = out.splitlines()[0] if out else ""
        parts = [p.strip() for p in first.split(",")]
        if len(parts) >= 7:
            if parts[0]:
                snap["gpu_name"] = parts[0]
            sm_val = _parse_optional_float(parts[1])
            mem_val = _parse_optional_float(parts[2])
            pw_val = _parse_optional_float(parts[3])
            tc_val = _parse_optional_float(parts[4])
            vu_val = _parse_optional_float(parts[5])
            vt_val = _parse_optional_float(parts[6])
            if sm_val is not None:
                snap["sm_clock_mhz"] = sm_val
                snap["clock_mhz"] = sm_val
            if mem_val is not None:
                snap["mem_clock_mhz"] = mem_val
            if pw_val is not None:
                snap["power_w"] = pw_val
                snap["power_draw_w"] = pw_val
            if tc_val is not None:
                snap["temp_c"] = tc_val
            if vu_val is not None:
                snap["vram_used_mib"] = vu_val
            if vt_val is not None:
                snap["vram_total_mib"] = vt_val
            snap["source"] = "nvidia_smi"
            if (
                snap["sm_clock_mhz"] is not None
                and snap["power_w"] is not None
                and snap["temp_c"] is not None
            ):
                return snap
    except Exception:
        pass

    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(device.index or 0)
            gname = pynvml.nvmlDeviceGetName(handle)
            if isinstance(gname, bytes):
                gname = gname.decode("utf-8", errors="replace")
            if gname:
                snap["gpu_name"] = gname
            if snap["sm_clock_mhz"] is None:
                sm_v = float(pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM))
                snap["sm_clock_mhz"] = sm_v
                snap["clock_mhz"] = sm_v
            if snap["mem_clock_mhz"] is None:
                snap["mem_clock_mhz"] = float(pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM))
            if snap["power_w"] is None:
                pw_v = round(float(pynvml.nvmlDeviceGetPowerUsage(handle)) / 1000.0, 2)
                snap["power_w"] = pw_v
                snap["power_draw_w"] = pw_v
            if snap["temp_c"] is None:
                snap["temp_c"] = float(
                    pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
                )
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            if snap["vram_used_mib"] is None:
                snap["vram_used_mib"] = round(float(mem.used) / (1024.0 ** 2), 2)
            if snap["vram_total_mib"] is None:
                snap["vram_total_mib"] = round(float(mem.total) / (1024.0 ** 2), 2)
            snap["source"] = "pynvml" if snap["source"] == "none" else f"{snap['source']}+pynvml"
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        pass

    return snap


def _is_pool_exhausted_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return (
        "dualpagepool exhausted" in msg
        or "page_pool_size" in msg
        or "max_pages_per_request" in msg
        or "pool exhausted" in msg
    )


def _release_cuda_and_gc() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


class WallBudget:
    def __init__(self, limit_s: float = 0.0) -> None:
        self.limit_s = max(0.0, float(limit_s))
        self.start_t = time.monotonic()

    def elapsed_s(self) -> float:
        return time.monotonic() - self.start_t

    def check_exhausted(self, reserve_s: float = 0.0) -> bool:
        if self.limit_s <= 0.0:
            return False
        return (self.elapsed_s() + float(reserve_s)) >= self.limit_s


class CircuitBreaker:
    def __init__(self, max_consecutive: int = 3) -> None:
        self.max_consecutive = max(1, int(max_consecutive))
        self.consecutive = 0
        self.tripped = False
        self.last_error = ""

    def record_success(self) -> None:
        self.consecutive = 0

    def record_failure(self, err: str, *, expected_exempt: bool = False) -> None:
        self.last_error = str(err)
        if expected_exempt:
            return
        self.consecutive += 1
        if self.consecutive >= self.max_consecutive:
            self.tripped = True

    def check(self) -> None:
        if self.tripped:
            raise RuntimeError(
                f"CircuitBreaker tripped after {self.consecutive} consecutive failures: {self.last_error}"
            )


def parse_batch_slice(raw: Optional[str], total: int) -> Tuple[int, int]:
    if not raw or not str(raw).strip():
        return (0, total)
    s = str(raw).strip()
    if ":" not in s:
        idx = int(s)
        return (max(0, idx), min(total, idx + 1))
    lo_s, hi_s = s.split(":", 1)
    lo = int(lo_s) if lo_s.strip() else 0
    hi = int(hi_s) if hi_s.strip() else total
    return (max(0, min(total, lo)), max(0, min(total, hi)))


def detect_gpu_tag() -> str:
    if not torch.cuda.is_available():
        return "l4"
    try:
        name = str(torch.cuda.get_device_name(0)).upper()
        if "6000" in name or "BLACKWELL" in name:
            return "g4"
        if "A100" in name:
            return "a100"
        if "L4" in name:
            return "l4"
    except Exception:
        pass
    return "l4"


# ---------------------------------------------------------------------------
# Pinned Model Loader & Synthetic End-to-End Workload Builder
# ---------------------------------------------------------------------------


def load_r7_qwen3(
    model_id: str,
    *,
    revision: str,
    device: torch.device,
    dtype: torch.dtype,
    synthetic: bool = False,
    seed: int = 99,
) -> Tuple[Any, DualPageConfig, List[torch.Tensor], List[Optional[torch.Tensor]], Any, str, bool]:
    """Load real pinned Qwen3-4B TTT model ONCE (verifying 6 BF16 TTT adapter pairs),
    or build deterministic tiny synthetic Qwen3.

    Returns `(model, dp_cfg, conv_w, proj_w, tokenizer, ttt_weights_sha256, ttt_weights_verified)`.
    """
    if synthetic:
        cfg = DualPageConfig.tiny_test(
            d_model=64,
            d_ff=128,
            num_hidden_layers=4,
            ttt_layers=(0, 2),
            chunk_size=16,
            physical_page_size=8,
            max_batch_size=16,
            page_pool_size=256,
            max_pages_per_request=64,
        )
        eng = Qwen3DualPageEngine.from_synthetic(
            cfg, vocab_size=512, backend="static_qwen3", max_kv_len=1024, device=device, dtype=dtype, seed=seed
        )
        model = eng.model
        conv_w = eng.conv_w_layers
        proj_w = eng.proj_w_layers
        eng.kv_cache = None  # type: ignore[assignment]
        eng.ttt_backend = None
        ttt_sha = compute_ttt_weights_sha256(conv_w, proj_w)
        return model, cfg, conv_w, proj_w, SyntheticTokenizer(vocab_size=512), ttt_sha, False

    from transformers import AutoConfig, AutoTokenizer, Qwen3ForCausalLM
    import b1_checkpoint as b1

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    hf_cfg = AutoConfig.from_pretrained(model_id, revision=revision, trust_remote_code=False)
    dp_cfg = DualPageConfig.from_hf_config(hf_cfg)
    model = (
        Qwen3ForCausalLM.from_pretrained(
            model_id,
            config=hf_cfg,
            torch_dtype=dtype,
            revision=revision,
        )
        .to(device=device, dtype=dtype)
        .eval()
    )
    conv_w, proj_w = load_ttt_weights_from_checkpoint(
        model_id,
        dp_cfg.ttt_layers,
        device=device,
        dtype=dtype,
        revision=revision,
    )
    v_info = b1.verify_weights(conv_w, proj_w, dp_cfg.ttt_layers, d_model=dp_cfg.d_model)
    ttt_sha = str(v_info["ttt_weights_sha256"])
    ttt_verified = bool(v_info["ttt_weights_verified"])
    return model, dp_cfg, conv_w, proj_w, tokenizer, ttt_sha, ttt_verified


def _build_synthetic_trace_workload(
    workload: str,
    slice_label: str,
    qps: float,
    traces_dir: Optional[Path] = None,
) -> Tuple[List[RequestSpec], Dict[Tuple[Any, ...], List[int]], Dict[str, Any]]:
    """Build realistic tiny-scale CPU synthetic workloads preserving all Round 7 invariants.

    Exercises cold-start requests, shared-prefix hits, causal multi-turn `publish_prefixes`,
    symmetric LRU eviction (`max_cached_prefixes=1`), online Ski-Rental + Guard B2 promotions
    (`dp_ca_skirental` `promotions > 0`), and `dualpage_autopromo` `same_pool` exhaustion vs
    `safe_pool` survival (`promotions == 0`) through the REAL engine & driver.
    """
    c = 16
    fname = "toolagent_trace.jsonl" if workload == WORKLOAD_MOONCAKE else "qwen_coder_blksz_16.jsonl"
    src_sha = RAW_TRACE_SHA256[fname]
    if traces_dir is not None and (traces_dir / fname).is_file():
        src_sha = sha256_file(traces_dir / fname)

    if workload == WORKLOAD_MOONCAKE:
        # 3 distinct 2-chunk prefixes (32 tok each) -> guaranteed LRU eviction at capacity=1
        pA = [10 + (i % 400) for i in range(2 * c)]
        pB = [110 + (i % 350) for i in range(2 * c)]
        pC = [210 + (i % 250) for i in range(2 * c)]
        pkA = ("syn_mc", "pA")
        pkB = ("syn_mc", "pB")
        pkC = ("syn_mc", "pC")
        common_prefixes: Dict[Tuple[Any, ...], List[int]] = {pkA: pA, pkB: pB, pkC: pC}
        raw_specs = [
            # (req_id, prefix_key, prompt, out, arr_ms, publish_prefixes)
            (0, None, pA + [301, 302, 303, 304], 6, 0.0, [(2 * c, pkA)]),
            (1, pkA, pA + [311, 312, 313, 314, 315], 8, 5.0, None),
            (2, None, [401 + (i % 90) for i in range(3 * c + 5)], 10, 15.0, None),
            (3, None, pB + [321, 322, 323], 6, 30.0, [(2 * c, pkB)]),
            (4, pkB, pB + [331, 332, 333, 334], 8, 35.0, None),
            (5, None, pC + [341, 342, 343, 344], 6, 55.0, [(2 * c, pkC)]),
            (6, pkC, pC + [351, 352, 353], 7, 60.0, None),
            (7, pkA, pA + [361, 362, 363, 364], 8, 80.0, None),
        ]
    else:
        # Qwen-Coder synthetic: multi-turn nested sessions + long single-turn cold-start requests
        # Long cold-start requests have 6-7 chunks (96-112 tok) + 20-28 out tok -> 8+ chunks in Dual:
        #   - same_pool=5 chunks: autopromo exhausts, dp_ca_skirental survives via Guard B2 + Ski-Rental!
        #   - safe_pool=24 chunks: autopromo survives with promotions==0!
        s1_t1 = [20 + (i % 380) for i in range(2 * c)]
        s1_t2 = s1_t1 + [50 + (i % 300) for i in range(1 * c)]
        s2_t1 = [130 + (i % 340) for i in range(2 * c)]
        s3_t1 = [230 + (i % 240) for i in range(2 * c)]
        pk1_1 = ("syn_qc", "s1_t1")
        pk1_2 = ("syn_qc", "s1_t2")
        pk2_1 = ("syn_qc", "s2_t1")
        pk3_1 = ("syn_qc", "s3_t1")
        common_prefixes = {pk1_1: s1_t1, pk1_2: s1_t2, pk2_1: s2_t1, pk3_1: s3_t1}
        raw_specs = [
            # Multi-turn Session 1 (nested causal publication)
            (0, None, s1_t1 + [410, 411, 412], 8, 0.0, [(2 * c, pk1_1)]),
            (1, pk1_1, s1_t2 + [420, 421, 422, 423], 8, 10.0, [(3 * c, pk1_2)]),
            (2, pk1_2, s1_t2 + [430, 431, 432, 433, 434], 10, 20.0, None),
            # Multi-turn Session 2 (triggers LRU eviction of pk1_1/pk1_2 at cap=1)
            (3, None, s2_t1 + [440, 441, 442], 8, 30.0, [(2 * c, pk2_1)]),
            (4, pk2_1, s2_t1 + [445, 446, 447, 448], 8, 35.0, None),
            # Long single-turn cold-start requests (trigger Guard B2 + online Ski-Rental & exhaust same_pool=5!)
            (5, None, [70 + (i % 390) for i in range(6 * c + 6)], 28, 45.0, None),
            (6, None, [85 + (i % 370) for i in range(6 * c + 4)], 24, 50.0, None),
            # Multi-turn Session 3 (triggers further LRU eviction)
            (7, None, s3_t1 + [460, 461, 462], 8, 70.0, [(2 * c, pk3_1)]),
            (8, pk3_1, s3_t1 + [465, 466, 467], 8, 75.0, None),
        ]

    specs: List[RequestSpec] = []
    outs: List[int] = []
    ins: List[int] = []
    for rid, pk, pr, out_l, arr_ms, pubs in raw_specs:
        specs.append(
            RequestSpec(
                req_id=rid,
                prefix_key=pk,
                prompt_ids=list(pr),
                max_new_tokens=int(out_l),
                arrival_step=rid,
                arrival_time_ms=float(arr_ms),
                expected_remaining_steps=int(out_l),
                publish_prefixes=pubs,
            )
        )
        outs.append(int(out_l))
        ins.append(len(pr))

    meta: Dict[str, Any] = {
        "workload": workload,
        "slice_id": slice_label,
        "source_sha256": src_sha,
        "zero_output_truncation": True,
        "truncated_requests": 0,
        "max_context_tokens": 256,
        "target_qps": float(qps),
        "chunk_size": c,
        "physical_page_size": 8,
        "num_requests": len(specs),
        "raw_input_max": max(ins),
        "raw_output_max": max(outs),
        "raw_output_mean": round(sum(outs) / float(len(outs)), 3),
        "raw_context_max": max(i + o for i, o in zip(ins, outs)),
    }
    return specs, common_prefixes, meta


# ---------------------------------------------------------------------------
# Job Matrix Enumeration (L4 Gate / First Two Batches / Full 38-Run Matrix)
# ---------------------------------------------------------------------------


def _make_record_key(
    gpu_tag: str,
    workload: str,
    slice_or_seed: Any,
    qps: float,
    baseline: str,
    pool_regime: str,
    pool_chunks: int,
) -> str:
    wshort = "mc" if workload == WORKLOAD_MOONCAKE else "qc"
    sl = str(slice_or_seed) if workload == WORKLOAD_MOONCAKE else f"s{int(slice_or_seed)}"
    q_str = f"{float(qps):.3f}".rstrip("0").rstrip(".")
    reg_suffix = f"_{pool_regime}" if baseline == ABLATION_BASELINE else ""
    return f"r7_{gpu_tag}_{wshort}_{sl}_q{q_str}_{baseline}{reg_suffix}_p{int(pool_chunks)}ch"


def enumerate_r7_jobs(
    stage: str,
    gpu_tag: str,
    *,
    workloads_filter: Optional[Sequence[str]] = None,
    baselines_filter: Optional[Sequence[str]] = None,
    mooncake_qps_override: Optional[Sequence[float]] = None,
    qwen_qps_override: Optional[Sequence[float]] = None,
    synthetic: bool = False,
) -> List[Dict[str, Any]]:
    """Enumerate exact Round 7 jobs for `l4_gate`, `first_two_batches`, or `full_matrix`."""
    tag = str(gpu_tag).lower()
    if tag not in R7_GPU_PROFILES:
        raise ValueError(f"Unknown gpu_tag={gpu_tag!r}; expected one of {tuple(R7_GPU_PROFILES.keys())}")
    prof = R7_GPU_PROFILES[tag]

    mc_qps = tuple(float(x) for x in mooncake_qps_override) if mooncake_qps_override else tuple(prof["mooncake_qps"])
    qc_qps = tuple(float(x) for x in qwen_qps_override) if qwen_qps_override else tuple(prof["qwen_qps"])
    mc_knee_idx = int(prof["mooncake_knee_idx"])
    qc_knee_idx = int(prof["qwen_knee_idx"])
    mc_knee_qps = mc_qps[mc_knee_idx]
    qc_knee_qps = qc_qps[qc_knee_idx]

    dp_pool = 5 if synthetic else int(prof["dp_pool_chunks"])
    safe_pool = 24 if synthetic else int(prof["safe_pool_chunks"])

    jobs: List[Dict[str, Any]] = []

    def _add(
        workload: str,
        baseline: str,
        qps: float,
        *,
        slice_id: Optional[str] = None,
        seed: Optional[int] = None,
        is_knee: bool = False,
        pool_chunks: int = dp_pool,
        pool_regime: str = "standard_pool",
        expect_pool_exhaust: bool = False,
    ) -> None:
        sl_or_sd = slice_id if workload == WORKLOAD_MOONCAKE else seed
        rk = _make_record_key(tag, workload, sl_or_sd, qps, baseline, pool_regime, pool_chunks)
        jobs.append(
            {
                "record_key": rk,
                "workload": workload,
                "baseline": baseline,
                "qps": float(qps),
                "slice_id": slice_id if workload == WORKLOAD_MOONCAKE else f"seed{seed}",
                "seed": None if workload == WORKLOAD_MOONCAKE else int(seed),  # type: ignore[arg-type]
                "is_knee": bool(is_knee),
                "pool_chunks": int(pool_chunks),
                "pool_regime": str(pool_regime),
                "expect_pool_exhaust": bool(expect_pool_exhaust),
            }
        )

    if stage == "l4_gate":
        # 7-run L4 end-to-end gate covering Mooncake S1, Qwen s42, all 4 baselines, tight-pool ablation & LRU
        for bl in CORE_BASELINES:
            _add(WORKLOAD_MOONCAKE, bl, mc_knee_qps, slice_id="S1", is_knee=True, pool_chunks=dp_pool)
        _add(WORKLOAD_QWEN_CODER, "dp_ca_skirental", qc_knee_qps, seed=42, is_knee=True, pool_chunks=dp_pool)
        _add(WORKLOAD_QWEN_CODER, "cow_pllm_fp32", qc_knee_qps, seed=42, is_knee=True, pool_chunks=dp_pool)
        _add(
            WORKLOAD_QWEN_CODER,
            ABLATION_BASELINE,
            qc_knee_qps,
            seed=42,
            is_knee=True,
            pool_chunks=dp_pool,
            pool_regime="same_pool",
            expect_pool_exhaust=True,
        )
        _add(
            WORKLOAD_QWEN_CODER,
            ABLATION_BASELINE,
            qc_knee_qps,
            seed=42,
            is_knee=True,
            pool_chunks=safe_pool,
            pool_regime="safe_pool",
            expect_pool_exhaust=False,
        )
    elif stage == "first_two_batches":
        # 6-run dual-insurance gate: Mooncake S1 knee x 3 core + Qwen s42 knee x 3 core
        for bl in CORE_BASELINES:
            _add(WORKLOAD_MOONCAKE, bl, mc_knee_qps, slice_id="S1", is_knee=True, pool_chunks=dp_pool)
        for bl in CORE_BASELINES:
            _add(WORKLOAD_QWEN_CODER, bl, qc_knee_qps, seed=42, is_knee=True, pool_chunks=dp_pool)
    elif stage == "full_matrix":
        # Exact 38-run/GPU symmetric matrix ordered strictly slice/seed-outermost:
        #   Pass 1 (S1 / seed=42, 26 runs):
        #     [0..5]   exact `first_two_batches` 6-run knee prefix (Mooncake S1 knee x 3, Qwen s42 knee x 3)
        #     [6..7]   Qwen s42 knee tight-pool ablation (dualpage_autopromo same_pool & safe_pool)
        #     [8..16]  Mooncake S1 remaining 3 non-knee QPS x 3 core baselines (grouped by baseline)
        #     [17..25] Qwen s42 remaining 3 non-knee QPS x 3 core baselines (grouped by baseline)
        #   Pass 2 (S2 / seed=123, 6 runs): Mooncake S2 knee x 3, Qwen s123 knee x 3
        #   Pass 3 (S3 / seed=777, 6 runs): Mooncake S3 knee x 3, Qwen s777 knee x 3
        # --- Pass 1: Primary slice S1 / seed=42 ---
        for bl in CORE_BASELINES:
            _add(WORKLOAD_MOONCAKE, bl, mc_knee_qps, slice_id="S1", is_knee=True, pool_chunks=dp_pool)
        for bl in CORE_BASELINES:
            _add(WORKLOAD_QWEN_CODER, bl, qc_knee_qps, seed=42, is_knee=True, pool_chunks=dp_pool)
        _add(
            WORKLOAD_QWEN_CODER,
            ABLATION_BASELINE,
            qc_knee_qps,
            seed=42,
            is_knee=True,
            pool_chunks=dp_pool,
            pool_regime="same_pool",
            expect_pool_exhaust=True,
        )
        _add(
            WORKLOAD_QWEN_CODER,
            ABLATION_BASELINE,
            qc_knee_qps,
            seed=42,
            is_knee=True,
            pool_chunks=safe_pool,
            pool_regime="safe_pool",
            expect_pool_exhaust=False,
        )
        for bl in CORE_BASELINES:
            for idx_q, q in enumerate(mc_qps):
                if idx_q == mc_knee_idx:
                    continue
                _add(WORKLOAD_MOONCAKE, bl, q, slice_id="S1", is_knee=False, pool_chunks=dp_pool)
        for bl in CORE_BASELINES:
            for idx_q, q in enumerate(qc_qps):
                if idx_q == qc_knee_idx:
                    continue
                _add(WORKLOAD_QWEN_CODER, bl, q, seed=42, is_knee=False, pool_chunks=dp_pool)
        # --- Pass 2: Repeat slice S2 / seed=123 ---
        for bl in CORE_BASELINES:
            _add(WORKLOAD_MOONCAKE, bl, mc_knee_qps, slice_id="S2", is_knee=True, pool_chunks=dp_pool)
        for bl in CORE_BASELINES:
            _add(WORKLOAD_QWEN_CODER, bl, qc_knee_qps, seed=123, is_knee=True, pool_chunks=dp_pool)
        # --- Pass 3: Repeat slice S3 / seed=777 ---
        for bl in CORE_BASELINES:
            _add(WORKLOAD_MOONCAKE, bl, mc_knee_qps, slice_id="S3", is_knee=True, pool_chunks=dp_pool)
        for bl in CORE_BASELINES:
            _add(WORKLOAD_QWEN_CODER, bl, qc_knee_qps, seed=777, is_knee=True, pool_chunks=dp_pool)
    else:
        raise ValueError(f"Unknown stage={stage!r}; expected l4_gate | first_two_batches | full_matrix")

    if workloads_filter:
        wl_set = set(workloads_filter)
        jobs = [j for j in jobs if j["workload"] in wl_set]
    if baselines_filter:
        bl_set = set(baselines_filter)
        jobs = [j for j in jobs if j["baseline"] in bl_set]

    return jobs


# ---------------------------------------------------------------------------
# Engine Builder, CG Capture, Driver Runner & L1/L2 Assembly
# ---------------------------------------------------------------------------


def _build_r7_engine(
    *,
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: Sequence[torch.Tensor],
    proj_w: Sequence[Optional[torch.Tensor]],
    baseline: str,
    hw_params: Dict[str, Any],
    max_conc: int,
    max_cached_prefixes: int,
    max_suffix_len: int,
    pool_chunks: int,
    device: torch.device,
    dtype: torch.dtype,
    single_anchor_fastpath: bool = True,
    synthetic: bool = False,
) -> Qwen3DualPageEngine:
    bspec = R7_BASELINE_SPECS[baseline]
    chunk_size = 16 if synthetic else CHUNK_SIZE_C
    physical_page_size = 8 if synthetic else 128
    subpages_per_chunk = max(1, chunk_size // physical_page_size)
    pool_subpages = max(16, int(pool_chunks) * subpages_per_chunk)
    max_pages_per_req = max(
        32,
        ((int(max_suffix_len) + physical_page_size - 1) // physical_page_size) + subpages_per_chunk * 2 + 8,
    )
    anchor_pool_sz = max(16, 1 + int(max_cached_prefixes) + int(max_conc) + 12)

    if synthetic:
        t_promo_a = 0.0002
        t_promo_b = 0.0001
        seed_promo_ms = 0.0005
    else:
        t_promo_a = float(hw_params["t_promo_intercept_ms"])
        t_promo_b = float(hw_params["t_promo_slope_ms_per_chunk"])
        seed_promo_ms = float(hw_params["seed_promo_latency_ms"])

    cfg = clone_config(
        base_cfg,
        track="T1",
        chunk_size=int(chunk_size),
        physical_page_size=int(physical_page_size),
        max_batch_size=int(max_conc),
        anchor_pool_size=int(anchor_pool_sz),
        page_pool_size=int(pool_subpages),
        max_pages_per_request=int(max_pages_per_req),
        promotion_policy=str(bspec["promotion_policy"]),
        cost_aware_mode=str(bspec["cost_aware_mode"]),
        cost_aware_alpha=1.0,
        alpha_sr=1.0,
        promo_latency_ms=seed_promo_ms,
        t_promo_intercept_ms=t_promo_a,
        t_promo_slope_ms_per_chunk=t_promo_b,
        enable_crossover_guard=True,
        enable_vram_guard=bool(bspec["enable_vram_guard"]),
        enable_pool_fasttrack_guard=bool(bspec["enable_pool_fasttrack_guard"]),
        enable_amortization_guard=True,
        use_calibrated_amortization=bool(bspec["use_calibrated_amortization"]),
        hw_bw_hbm_gbs=float(hw_params["bw_hbm_gbs"]),
        hw_bw_l2_gbs=float(hw_params["bw_l2_gbs"]),
        hw_rho_l2=float(hw_params["rho_l2"]),
        hw_t_launch_ms=float(hw_params["t_launch_ms"]),
        hw_num_ttt_layers=int(base_cfg.num_ttt_layers),
        split_t=recommended_split_t(max(1, int(max_conc))),
    )

    static_kv_cap = 64 if synthetic else 256
    max_kv_len = int(max_suffix_len) + 64
    eng = Qwen3DualPageEngine(
        model=model,
        config=cfg,
        conv_w_layers=conv_w,
        proj_w_layers=proj_w,
        backend=str(bspec["backend"]),
        max_kv_len=max_kv_len,
        device=device,
        dtype=dtype,
        shared_prefix_only=True,
        static_kv_max_seq_len=static_kv_cap,
        single_anchor_fastpath=bool(single_anchor_fastpath),
    )
    eng.register_shared_prefix_cache(
        max_suffix_len=int(max_suffix_len),
        max_prefixes=max(64, int(max_cached_prefixes) + int(max_conc) + 16),
        max_cached_prefixes=int(max_cached_prefixes),
    )
    return eng


def _capture_r7_graphs(
    eng: Qwen3DualPageEngine,
    *,
    buckets: Sequence[int],
    prefill_chunk_size: int,
    device: torch.device,
    single_anchor_fastpath: bool = True,
) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "decode_cg_captured": False,
        "prefill_cg_captured": False,
        "capture_ms": 0.0,
        "graph_pool_vram_gib": 0.0,
        "buckets_requested": [int(b) for b in buckets if 1 <= int(b) <= int(eng.config.max_batch_size)],
        "error": None,
    }
    if device.type != "cuda":
        return info

    valid_buckets = sorted({min(int(b), int(eng.config.max_batch_size)) for b in buckets if int(b) >= 1})
    if not valid_buckets:
        valid_buckets = [1]
    info["buckets_requested"] = valid_buckets

    torch.cuda.synchronize(device)
    mem_before = int(torch.cuda.memory_allocated(device))
    t0 = time.perf_counter()
    try:
        cap_res = eng.capture_bucketed_decode_graphs(
            buckets=tuple(valid_buckets),
            use_shared_kv=True,
            capture_prefill_chunk_size=(int(prefill_chunk_size) if prefill_chunk_size > 0 else None),
            single_anchor_fastpath=bool(single_anchor_fastpath),
        )
        info["decode_cg_captured"] = True
        if prefill_chunk_size > 0:
            if isinstance(cap_res, dict) and int(cap_res.get("prefill_cg_chunk_size", 0)) > 0:
                info["prefill_cg_captured"] = True
            elif hasattr(eng, "capture_prefill_chunk_graph"):
                eng.capture_prefill_chunk_graph(chunk_size=int(prefill_chunk_size))
                info["prefill_cg_captured"] = True
        if single_anchor_fastpath and hasattr(eng, "capture_single_anchor_bucket_graph"):
            for b_sz in valid_buckets:
                eng.capture_single_anchor_bucket_graph(b_sz, 0, use_shared_kv=True)
    except Exception as exc:
        info["error"] = repr(exc)[:400]
        raise

    torch.cuda.synchronize(device)
    info["capture_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    mem_after = int(torch.cuda.memory_allocated(device))
    tel = eng.get_telemetry()
    tel_pool = float(tel.get("cg_graph_pool_vram_gib", 0.0) or 0.0)
    delta_pool = round(max(0, mem_after - mem_before) / (1024.0 ** 3), 4)
    info["graph_pool_vram_gib"] = round(max(tel_pool, delta_pool), 4)
    spill_summary = get_triton_kernel_stats()
    info["kernel_spills_summary"] = spill_summary
    if spill_summary["by_kernel"]:
        print(
            f"[R7:spills] backend={eng.backend_name} max_n_spills={spill_summary['max_n_spills']} "
            f"kernels={json.dumps(spill_summary['by_kernel'], sort_keys=True)}",
            flush=True,
        )
    return info


def run_check_spills_probe(args: argparse.Namespace) -> Dict[str, Any]:
    """Fast GPU startup probe compiling & verifying `n_spills == 0` across all DualPage & CoW Triton kernels."""
    gpu_tag = str(args.gpu_tag).lower() if args.gpu_tag else detect_gpu_tag()
    synthetic = bool(args.synthetic)
    device = torch.device("cpu") if synthetic else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32 if (synthetic or device.type != "cuda") else torch.bfloat16
    hw_params = get_ncu_calibrated_hw_params(gpu_tag)
    reset_triton_kernel_stats()

    t0 = time.perf_counter()
    model, base_cfg, conv_w, proj_w, _tok, ttt_sha, ttt_verified = load_r7_qwen3(
        args.model,
        revision=args.model_revision,
        device=device,
        dtype=dtype,
        synthetic=synthetic,
    )
    per_baseline: Dict[str, Any] = {}
    try:
        for bl_name in ("dp_ca_skirental", "cow_pllm_fp32", "cow_rw_ttt_bf16"):
            reset_triton_kernel_stats()
            eng = _build_r7_engine(
                model=model,
                base_cfg=base_cfg,
                conv_w=conv_w,
                proj_w=proj_w,
                baseline=bl_name,
                hw_params=hw_params,
                max_conc=2,
                max_cached_prefixes=2,
                max_suffix_len=256 if synthetic else 2048,
                pool_chunks=6,
                device=device,
                dtype=dtype,
                single_anchor_fastpath=bool(args.single_anchor_fastpath),
                synthetic=synthetic,
            )
            try:
                _capture_r7_graphs(
                    eng,
                    buckets=(1, 2),
                    prefill_chunk_size=16 if synthetic else 256,
                    device=device,
                    single_anchor_fastpath=bool(args.single_anchor_fastpath),
                )
                # Exercise non-zero pointer prefill + decode so pointer-table FP32/BF16 kernels definitely compile
                c_sz = int(eng.config.chunk_size)
                pref_toks = torch.arange(10, 10 + c_sz, device=device, dtype=torch.long)
                eng.register_request(0, prefix_key=None)
                step_s = 16 if synthetic else 256
                for off in range(0, c_sz, step_s):
                    eng.prefill_suffix_chunk(
                        pref_toks[off : off + step_s],
                        req_id=0,
                        is_final_chunk=False,
                        use_prefill_cuda_graph=(device.type == "cuda"),
                    )
                eng.publish_prefix_from_request(0, ("probe", bl_name), c_sz, force_materialize_anchor=True)
                eng.prefill_suffix_chunk(
                    torch.tensor([101, 102, 103, 104], device=device, dtype=torch.long),
                    req_id=0,
                    is_final_chunk=True,
                    use_prefill_cuda_graph=(device.type == "cuda"),
                )
                eng.register_request(1, prefix_key=("probe", bl_name))
                eng.prefill_suffix_chunk(
                    torch.tensor([201, 202, 203, 204], device=device, dtype=torch.long),
                    req_id=1,
                    is_final_chunk=True,
                    use_prefill_cuda_graph=(device.type == "cuda"),
                )
                eng.decode_step(
                    torch.tensor([301, 302], device=device, dtype=torch.long),
                    [0, 1],
                    use_cuda_graph=(device.type == "cuda"),
                )
                eng.free_request(0)
                eng.free_request(1)
                per_baseline[bl_name] = get_triton_kernel_stats()
            finally:
                eng.close()
                _release_cuda_and_gc()
    finally:
        release_model_obj(model)
        _release_cuda_and_gc()

    max_sp = max((int(v.get("max_n_spills", 0)) for v in per_baseline.values()), default=0)
    out = {
        "check_spills": True,
        "gpu_tag": gpu_tag,
        "gpu_name": GPU_DISPLAY_NAMES.get(gpu_tag, gpu_tag),
        "device": str(device),
        "synthetic": synthetic,
        "ttt_weights_sha256": ttt_sha,
        "ttt_weights_verified": bool(ttt_verified),
        "max_n_spills": max_sp,
        "passed": bool(max_sp == 0),
        "wall_s": round(time.perf_counter() - t0, 3),
        "per_baseline": per_baseline,
    }
    print(json.dumps(out, indent=2, ensure_ascii=False), flush=True)
    if max_sp > 0:
        raise RuntimeError(f"--check-spills FAILED: max_n_spills={max_sp} > 0")
    return out


def _extract_engine_metrics(eng: Qwen3DualPageEngine) -> Dict[str, Any]:
    tel = eng.get_telemetry()
    btel = eng.ttt_backend.get_telemetry() if hasattr(getattr(eng, "ttt_backend", None), "get_telemetry") else {}
    vram_bd = extract_vram_breakdown(eng)
    ttt_bytes = 0
    for vk in ("vram_page_pool_mb", "vram_anchors_mb", "vram_ttt_state_mb", "vram_cow_pool_mb", "vram_primal_deltas_mb"):
        val = vram_bd.get(vk)
        if isinstance(val, (int, float)) and val > 0:
            ttt_bytes += int(round(float(val) * (1024.0 ** 2)))
    return {
        "cg_replay_frac": float(tel.get("cg_replay_frac", 0.0) or 0.0),
        "cg_bucket_replays_by_size": dict(tel.get("cg_bucket_replays_by_size", {}) or {}),
        "cg_eager_fallback_steps": int(tel.get("cg_eager_fallback_steps", 0) or 0),
        "cg_graph_pool_vram_gib": float(tel.get("cg_graph_pool_vram_gib", 0.0) or 0.0),
        "cg_bucket_capture_ms": float(tel.get("cg_bucket_capture_ms", 0.0) or 0.0),
        "prefill_cg_replays": int(tel.get("prefill_cg_replays", 0) or 0),
        "prefill_cg_eager_fallbacks": int(tel.get("prefill_cg_eager_fallbacks", 0) or 0),
        "cow_write_commits": int(btel.get("cow_write_commits", tel.get("cow_write_commits", 0)) or 0),
        "cow_snapshot_bytes_peak": int(btel.get("cow_snapshot_bytes_peak", tel.get("cow_snapshot_bytes_peak", 0)) or 0),
        "pllm_ttt_state_bytes": int(tel.get("pllm_ttt_state_bytes", ttt_bytes) or ttt_bytes),
        "lru_evictions": int(tel.get("lru_evictions", 0) or 0),
        "prefix_lru_capacity": tel.get("prefix_lru_capacity", None),
        "vram_breakdown": vram_bd,
    }


def _assemble_r7_l1_record(
    *,
    job: Dict[str, Any],
    stage: str,
    gpu_tag: str,
    model_id: str,
    model_revision: str,
    ttt_weights_sha256: str,
    ttt_weights_verified: bool,
    smoke: bool,
    config: DualPageConfig,
    max_conc: int,
    max_cached_prefixes: int,
    resolved_max_suffix_cap: int,
    resolved_max_gen_cap: int,
    trace_meta: Dict[str, Any],
    nvml_snapshot: Dict[str, Any],
    driver_res: Optional[Dict[str, Any]] = None,
    eng_metrics: Optional[Dict[str, Any]] = None,
    cg_capture_info: Optional[Dict[str, Any]] = None,
    status: str = "collected",
    error_detail: Optional[str] = None,
    actual_path: str = "",
) -> Dict[str, Any]:
    dres = dict(driver_res or {})
    emet = dict(eng_metrics or {})
    cinfo = dict(cg_capture_info or {})

    n_spills = max(int(dres.get("n_spills", 0) or 0), int(get_max_kernel_spills()))
    ab_raw = dres.get("t_promo_linear_ab")
    if isinstance(ab_raw, (list, tuple)) and len(ab_raw) == 2:
        t_promo_ab = [round(float(ab_raw[0]), 6), round(float(ab_raw[1]), 6)]
    else:
        t_promo_ab = [
            round(float(config.t_promo_intercept_ms), 6),
            round(float(config.t_promo_slope_ms_per_chunk), 6),
        ]

    cg_buckets_map = dres.get("cg_bucket_replays_by_size", emet.get("cg_bucket_replays_by_size", {}))
    if not isinstance(cg_buckets_map, dict):
        cg_buckets_map = {}
    cg_buckets_map = {str(k): int(v) for k, v in cg_buckets_map.items()}

    slo_tiers_res = dres.get("slo_tiers") or {}
    slo1_info = slo_tiers_res.get("SLO1") or {}
    slo2_info = slo_tiers_res.get("SLO2") or {}
    slo1_att = float(slo1_info.get("joint_slo_attainment_p95", dres.get("joint_slo_attainment_p95", 0.0)) or 0.0)
    slo2_att = float(slo2_info.get("joint_slo_attainment_p95", slo1_att) or 0.0)
    slo1_gp = float(slo1_info.get("goodput_req_per_s_p95", 0.0) or 0.0)
    slo2_gp = float(slo2_info.get("goodput_req_per_s_p95", 0.0) or 0.0)

    peak_vram_gib = (
        round(float(dres.get("peak_vram_gib", 0.0) or 0.0), 4)
        if not torch.cuda.is_available()
        else round(max(float(dres.get("peak_vram_gib", 0.0) or 0.0), get_peak_vram_mb() / 1024.0), 4)
    )

    rec: Dict[str, Any] = {
        # --- Round 7 Provenance & Indexing ---
        "record_key": str(job["record_key"]),
        "stage": str(stage),
        "gpu_tag": str(gpu_tag),
        "gpu_name": str(nvml_snapshot.get("gpu_name") or GPU_DISPLAY_NAMES.get(gpu_tag, gpu_tag)),
        "timestamp_utc": utc_now_iso(),
        "status": str(status),
        "model_id": str(model_id),
        "model_revision": str(model_revision),
        "ttt_weights_sha256": str(ttt_weights_sha256),
        "ttt_weights_verified": bool(ttt_weights_verified),
        "clock_locked": bool(nvml_snapshot.get("clock_locked", False)),
        "workload": str(job["workload"]),
        "baseline": str(job["baseline"]),
        "slice_id": str(job["slice_id"]),
        "seed": job["seed"],
        "qps": float(job["qps"]),
        "is_knee": bool(job["is_knee"]),
        "pool_chunks": int(job["pool_chunks"]),
        "pool_regime": str(job["pool_regime"]),
        "trace_source_sha256": str(trace_meta.get("source_sha256", "")),
        "zero_output_truncation": True,
        "truncated_requests": 0,
        "raw_input_max": int(trace_meta.get("raw_input_max", 0)),
        "raw_output_max": int(trace_meta.get("raw_output_max", 0)),
        "raw_output_mean": float(trace_meta.get("raw_output_mean", 0.0)),
        "raw_context_max": int(trace_meta.get("raw_context_max", 0)),
        # --- 40-Field Option B v2.1 L1 Schema ---
        # 1..8
        "schema_version": R6_L1_SCHEMA_VERSION,
        "git_commit": get_git_commit(),
        "smoke": bool(smoke),
        "track": str(config.track),
        "internal_primal_bytes_per_elem": int(config.internal_primal_bytes_per_elem),
        "primal_bytes_per_elem": int(config.primal_bytes_per_elem),
        "concurrency_scale": int(max_conc),
        "measurement_mode": MEASUREMENT_MODE_CLEAN_TIMING,
        # 9..11
        "profiler_backend": DEFAULT_PROFILER_BACKEND,
        "bucket_taxonomy": DEFAULT_BUCKET_TAXONOMY,
        "bar_height_basis": DEFAULT_BAR_HEIGHT_BASIS,
        # 12..17
        "resolved_max_suffix_cap": int(resolved_max_suffix_cap),
        "resolved_max_gen_cap": int(resolved_max_gen_cap),
        "itl_definition": str(dres.get("itl_definition", ITL_DEFINITION)),
        "itl_p50_ms": round(float(dres.get("itl_p50_ms", 0.0) or 0.0), 4),
        "itl_p95_ms": round(float(dres.get("itl_p95_ms", 0.0) or 0.0), 4),
        "decode_step_tpot_p95_ms": round(float(dres.get("decode_step_tpot_p95_ms", 0.0) or 0.0), 4),
        # 18..27
        "promotions": int(dres.get("promotions", 0) or 0),
        "auto_promoted_prefixes": int(dres.get("auto_promoted_prefixes", 0) or 0),
        "guard_a_crossover_blocks": int(dres.get("guard_a_crossover_blocks", 0) or 0),
        "guard_a_skirental_blocks": int(dres.get("guard_a_skirental_blocks", 0) or 0),
        "guard_b_vram_blocks": int(dres.get("guard_b_vram_blocks", 0) or 0),
        "guard_b_pool_fasttracks": int(dres.get("guard_b_pool_fasttracks", 0) or 0),
        "max_live_vram_util_frac": round(float(dres.get("max_live_vram_util_frac", 0.0) or 0.0), 6),
        "t_promo_linear_ab": t_promo_ab,
        "controller_total_us_per_step": round(float(dres.get("controller_total_us_per_step", 0.0) or 0.0), 4),
        "controller_decision_only_us_per_step": round(
            float(dres.get("controller_decision_only_us_per_step", 0.0) or 0.0), 4
        ),
        # 28..40
        "cg_replay_frac": round(float(dres.get("cg_replay_frac", emet.get("cg_replay_frac", 0.0)) or 0.0), 6),
        "cg_bucket_replays_by_size": cg_buckets_map,
        "cg_eager_fallback_steps": int(
            dres.get("cg_eager_fallback_steps", emet.get("cg_eager_fallback_steps", 0)) or 0
        ),
        "cg_graph_pool_vram_gib": round(
            float(
                dres.get("cg_graph_pool_vram_gib")
                or emet.get("cg_graph_pool_vram_gib")
                or cinfo.get("graph_pool_vram_gib", 0.0)
                or 0.0
            ),
            4,
        ),
        "cg_bucket_capture_ms": round(
            float(
                dres.get("cg_bucket_capture_ms")
                or emet.get("cg_bucket_capture_ms")
                or cinfo.get("capture_ms", 0.0)
                or 0.0
            ),
            3,
        ),
        "cow_write_commits": int(dres.get("cow_write_commits", emet.get("cow_write_commits", 0)) or 0),
        "cow_snapshot_bytes_peak": int(
            dres.get("cow_snapshot_bytes_peak", emet.get("cow_snapshot_bytes_peak", 0)) or 0
        ),
        "pllm_ttt_state_bytes": int(dres.get("pllm_ttt_state_bytes", emet.get("pllm_ttt_state_bytes", 0)) or 0),
        "nvml_overhead_ratio": None,
        "rollback_count": int(dres.get("rollback_count", 0) or 0),
        "rollback_top1_match_rate": None,
        "rollback_max_logit_diff": None,
        "n_spills": int(n_spills),
        # --- Serving Goodput, Latency & Prefix Cache Telemetry ---
        "num_requests": int(trace_meta.get("num_requests", 0)),
        "completed_requests": int(dres.get("completed_requests", 0) or 0),
        "cold_start_requests": int(dres.get("cold_start_requests", 0) or 0),
        "prefix_hit_requests": int(dres.get("prefix_hit_requests", 0) or 0),
        "published_prefixes": int(dres.get("published_prefixes", 0) or 0),
        "lru_evictions": int(dres.get("lru_evictions", emet.get("lru_evictions", 0)) or 0),
        "prefix_lru_capacity": int(max_cached_prefixes),
        "slo1_attainment": round(slo1_att, 6),
        "slo2_attainment": round(slo2_att, 6),
        "goodput_slo1": round(slo1_gp, 6),
        "goodput_slo2": round(slo2_gp, 6),
        "slo_tiers": slo_tiers_res,
        "ttft_p50_ms": round(float(dres.get("ttft_p50_ms", 0.0) or 0.0), 4),
        "ttft_p95_ms": round(float(dres.get("ttft_p95_ms", 0.0) or 0.0), 4),
        "ttft_p99_ms": round(float(dres.get("ttft_p99_ms", 0.0) or 0.0), 4),
        "itl_p99_ms": round(float(dres.get("itl_p99_ms", 0.0) or 0.0), 4),
        "achieved_tok_s": round(float(dres.get("throughput_tok_per_s", 0.0) or 0.0), 2),
        "total_wall_ms": round(float(dres.get("total_wall_ms", 0.0) or 0.0), 3),
        "sim_total_ms": round(float(dres.get("sim_total_ms", 0.0) or 0.0), 3),
        "peak_vram_gib": peak_vram_gib,
        "actual_path": str(actual_path),
        "nvml_snapshot": nvml_snapshot,
    }
    if error_detail:
        rec["error_detail"] = str(error_detail)[:300]
    return rec


def _extract_l2_rows(
    driver_res: Dict[str, Any],
    *,
    job: Dict[str, Any],
    stage: str,
) -> List[Dict[str, Any]]:
    raw_reqs = driver_res.get("per_request_metrics") or []
    out: List[Dict[str, Any]] = []
    for r in raw_reqs:
        if not isinstance(r, dict):
            continue
        row = dict(r)
        row.setdefault("p95_itl_ms", r.get("p95_itl_ms", r.get("p95_tpot_ms", 0.0)))
        row.setdefault("per_req_itl_p95_ms", row["p95_itl_ms"])
        row.setdefault(
            "per_req_decode_tpot_p95_ms",
            r.get("decode_step_p95_tpot_ms", r.get("p95_tpot_ms", 0.0)),
        )
        row["record_key"] = str(job["record_key"])
        row["stage"] = str(stage)
        row["workload"] = str(job["workload"])
        row["baseline"] = str(job["baseline"])
        row["measurement_mode"] = MEASUREMENT_MODE_CLEAN_TIMING
        out.append(row)
    return out


def _write_l4_calibration(
    out_dir: Path,
    records: Sequence[Dict[str, Any]],
    *,
    total_l4_wall_s: float,
    synthetic: bool = False,
) -> Dict[str, Any]:
    """Compute honest dual-GPU CU extrapolation from measured L4 wall times."""
    mc_walls = [
        float(r["total_wall_ms"]) / 1000.0
        for r in records
        if r.get("status") == "collected"
        and r.get("workload") == WORKLOAD_MOONCAKE
        and r.get("baseline") == "dp_ca_skirental"
        and float(r.get("total_wall_ms", 0.0) or 0.0) > 0.0
    ]
    qc_walls = [
        float(r["total_wall_ms"]) / 1000.0
        for r in records
        if r.get("status") == "collected"
        and r.get("workload") == WORKLOAD_QWEN_CODER
        and r.get("baseline") == "dp_ca_skirental"
        and float(r.get("total_wall_ms", 0.0) or 0.0) > 0.0
    ]
    mc_s1_wall_s = min(mc_walls) if mc_walls else 1.0
    qc_s42_wall_s = min(qc_walls) if qc_walls else 1.0

    # Conservative speedup scaling from L4 (262 GB/s, B=1) -> A100 (1296 GB/s, B=5) & G4 (1543 GB/s, B=12)
    # Plus 12 min/GPU model load + CG capture overhead
    overhead_s = 0.0 if synthetic else 720.0
    mc_speedup_a100, qc_speedup_a100 = 3.2, 4.2
    mc_speedup_g4, qc_speedup_g4 = 5.0, 6.5

    # Qwen-Coder mean output across {42:616, 123:751, 777:952} is ~1.12x seed=42
    qc_multi_seed_scale = 1.12

    a100_work_s = (
        18.0 * (mc_s1_wall_s / mc_speedup_a100)
        + 20.0 * (qc_s42_wall_s * qc_multi_seed_scale / qc_speedup_a100)
        + overhead_s
    )
    g4_work_s = (
        18.0 * (mc_s1_wall_s / mc_speedup_g4)
        + 20.0 * (qc_s42_wall_s * qc_multi_seed_scale / qc_speedup_g4)
        + overhead_s
    )

    l4_gate_cu = round((max(1.0, total_l4_wall_s) / 3600.0) * COLAB_CU_PER_HOUR["l4"], 4)
    a100_est_cu = round((a100_work_s / 3600.0) * COLAB_CU_PER_HOUR["a100"], 4)
    g4_est_cu = round((g4_work_s / 3600.0) * COLAB_CU_PER_HOUR["g4"], 4)
    extrap_total_cu = round(l4_gate_cu + a100_est_cu + g4_est_cu, 4)

    cal = {
        "schema_version": R6_L1_SCHEMA_VERSION,
        "timestamp_utc": utc_now_iso(),
        "synthetic": bool(synthetic),
        "mooncake_s1_wall_s": round(mc_s1_wall_s, 4),
        "qwen_s42_wall_s": round(qc_s42_wall_s, 4),
        "l4_gate_wall_s": round(total_l4_wall_s, 4),
        "l4_gate_cu": l4_gate_cu,
        "a100_est_wall_s": round(a100_work_s, 2),
        "g4_est_wall_s": round(g4_work_s, 2),
        "a100_est_cu": a100_est_cu,
        "g4_est_cu": g4_est_cu,
        "extrapolated_dual_gpu_cu": extrap_total_cu,
        "dual_gpu_cu_hard_cap": DUAL_GPU_CU_HARD_CAP,
        "within_hard_cap": bool(extrap_total_cu <= DUAL_GPU_CU_HARD_CAP),
        "scaling_assumptions": {
            "mc_speedup_a100": mc_speedup_a100,
            "qc_speedup_a100": qc_speedup_a100,
            "mc_speedup_g4": mc_speedup_g4,
            "qc_speedup_g4": qc_speedup_g4,
            "qc_multi_seed_scale": qc_multi_seed_scale,
            "overhead_s_per_gpu": overhead_s,
        },
    }
    write_json(out_dir / "r7_l4_calibration.json", cal)
    return cal


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------


def run_r7_stage(args: argparse.Namespace) -> Dict[str, Any]:
    stage = str(args.stage)
    gpu_tag = str(args.gpu_tag).lower() if args.gpu_tag else detect_gpu_tag()
    synthetic = bool(args.synthetic)
    device = torch.device("cpu") if synthetic else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32 if (synthetic or device.type != "cuda") else torch.bfloat16
    out_dir = ensure_dir(Path(args.out_dir))
    traces_dir = Path(args.traces_dir) if args.traces_dir else None

    if not synthetic:
        if traces_dir is None or not traces_dir.is_dir():
            raise FileNotFoundError(
                f"Real GPU run requires valid --traces-dir containing toolagent_trace.jsonl and "
                f"qwen_coder_blksz_16.jsonl, got {traces_dir!r}"
            )

    prof = R7_GPU_PROFILES[gpu_tag]
    max_conc = 2 if synthetic else int(prof["max_conc"])
    max_cached_prefixes = (
        int(args.max_cached_prefixes)
        if args.max_cached_prefixes is not None
        else (1 if synthetic else int(prof["max_cached_prefixes"]))
    )
    max_suffix_len = 256 if synthetic else MAX_CONTEXT_TOKENS
    resolved_max_gen_cap = 256 if synthetic else MAX_CONTEXT_TOKENS
    prefill_chunk_tokens = 16 if synthetic else 256
    cg_buckets = (1, 2) if synthetic else tuple(prof["cg_buckets"])

    hw_params = get_ncu_calibrated_hw_params(gpu_tag)
    wl_filter = [x.strip() for x in args.workloads.split(",") if x.strip()] if args.workloads else None
    bl_filter = [x.strip() for x in args.baselines.split(",") if x.strip()] if args.baselines else None
    mc_qps_ov = [float(x) for x in args.mooncake_qps.split(",") if x.strip()] if args.mooncake_qps else None
    qc_qps_ov = [float(x) for x in args.qwen_qps.split(",") if x.strip()] if args.qwen_qps else None

    all_jobs = enumerate_r7_jobs(
        stage,
        gpu_tag,
        workloads_filter=wl_filter,
        baselines_filter=bl_filter,
        mooncake_qps_override=mc_qps_ov,
        qwen_qps_override=qc_qps_ov,
        synthetic=synthetic,
    )
    lo, hi = parse_batch_slice(args.batch_slice, len(all_jobs))
    sliced_jobs = all_jobs[lo:hi]

    rec_path = out_dir / f"r7_l1_records_{gpu_tag}.jsonl"
    l2_path = out_dir / f"r7_l2_requests_{gpu_tag}.jsonl.gz"
    done_keys = load_completed_keys(rec_path, ("record_key",)) if args.resume else set()

    # Group contiguous pending jobs by (workload, baseline, pool_chunks) to capture CG ONCE per group
    groups: List[Tuple[Tuple[str, str, int], List[Dict[str, Any]]]] = []
    for job in sliced_jobs:
        if (job["record_key"],) in done_keys:
            continue
        gkey = (str(job["workload"]), str(job["baseline"]), int(job["pool_chunks"]))
        if not groups or groups[-1][0] != gkey:
            groups.append((gkey, [job]))
        else:
            groups[-1][1].append(job)

    budget = WallBudget(limit_s=float(args.wall_budget_s))
    breaker = CircuitBreaker(max_consecutive=3)
    written_records: List[Dict[str, Any]] = []
    stage_t0 = time.perf_counter()

    model, base_cfg, conv_w, proj_w, _tok, ttt_sha, ttt_verified = load_r7_qwen3(
        args.model,
        revision=args.model_revision,
        device=device,
        dtype=dtype,
        synthetic=synthetic,
    )

    def _load_job_workload(job: Dict[str, Any]) -> Tuple[List[RequestSpec], Dict[Tuple[Any, ...], List[int]], Dict[str, Any]]:
        wl = str(job["workload"])
        qps = float(job["qps"])
        if synthetic:
            return _build_synthetic_trace_workload(wl, str(job["slice_id"]), qps, traces_dir=traces_dir)
        assert traces_dir is not None
        if wl == WORKLOAD_MOONCAKE:
            return load_mooncake_slice(
                traces_dir / "toolagent_trace.jsonl",
                str(job["slice_id"]),
                target_qps=qps,
            )
        return load_qwen_coder_slice(
            traces_dir / "qwen_coder_blksz_16.jsonl",
            int(job["seed"]),
            target_qps=qps,
        )

    try:
        for (wl_name, bl_name, pool_ch), g_jobs in groups:
            if budget.check_exhausted(reserve_s=25.0):
                break
            breaker.check()
            _release_cuda_and_gc()

            bspec = R7_BASELINE_SPECS[bl_name]
            reset_triton_kernel_stats()
            eng: Optional[Qwen3DualPageEngine] = None
            cap_info: Dict[str, Any] = {}
            try:
                eng = _build_r7_engine(
                    model=model,
                    base_cfg=base_cfg,
                    conv_w=conv_w,
                    proj_w=proj_w,
                    baseline=bl_name,
                    hw_params=hw_params,
                    max_conc=max_conc,
                    max_cached_prefixes=max_cached_prefixes,
                    max_suffix_len=max_suffix_len,
                    pool_chunks=pool_ch,
                    device=device,
                    dtype=dtype,
                    single_anchor_fastpath=bool(args.single_anchor_fastpath),
                    synthetic=synthetic,
                )
                cap_info = _capture_r7_graphs(
                    eng,
                    buckets=cg_buckets,
                    prefill_chunk_size=prefill_chunk_tokens,
                    device=device,
                    single_anchor_fastpath=bool(args.single_anchor_fastpath),
                )
                for j_idx, job in enumerate(g_jobs):
                    if budget.check_exhausted(reserve_s=20.0):
                        break
                    breaker.check()
                    rk = str(job["record_key"])
                    specs, common_prefixes, trace_meta = _load_job_workload(job)

                    if j_idx > 0:
                        eng.reset_serving_state(keep_cuda_graphs=True, reset_cg_telemetry=True, keep_prefixes=False)
                        _release_cuda_and_gc()

                    nvml_snap = query_nvml_snapshot(gpu_tag, device)
                    driver = ContinuousBatchingDriver(
                        eng,
                        max_concurrency=max_conc,
                        ttft_slo_ms=float(DEFAULT_SLO_TIERS["SLO1"][0]),
                        tpot_slo_ms=float(DEFAULT_SLO_TIERS["SLO1"][1]),
                        use_live_vram_util=bool(bspec["use_live_vram_util"]),
                        use_calibrated_amortization=bool(bspec["use_calibrated_amortization"]),
                        auto_promote_shared_prefix=bool(bspec["auto_promote_shared_prefix"]),
                        auto_promote_min_prefix_len=16,
                        auto_promote_min_fanout=1,
                        async_promotion=False,
                        arrival_mode="wall_clock",
                        slo_tiers=DEFAULT_SLO_TIERS,
                        default_prefix_ids=None,
                        common_prefixes=common_prefixes,
                        use_cuda_graph=(device.type == "cuda"),
                        use_prefill_cuda_graph=(device.type == "cuda"),
                        chunked_suffix_prefill_tokens=prefill_chunk_tokens,
                        max_prefill_tokens_per_step=prefill_chunk_tokens,
                        calibrate_t_promo_on_start=(bl_name == "dp_ca_skirental" and j_idx == 0 and device.type == "cuda"),
                        controller_use_cuda_graph_model=(device.type == "cuda"),
                        schema_version=R6_L1_SCHEMA_VERSION,
                        git_commit=get_git_commit(),
                        smoke=synthetic,
                        measurement_mode=MEASUREMENT_MODE_CLEAN_TIMING,
                        profiler_backend=DEFAULT_PROFILER_BACKEND,
                        bucket_taxonomy=DEFAULT_BUCKET_TAXONOMY,
                        bar_height_basis=DEFAULT_BAR_HEIGHT_BASIS,
                        resolved_max_suffix_cap=max_suffix_len,
                        resolved_max_gen_cap=resolved_max_gen_cap,
                        concurrency_scale=max_conc,
                    )

                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                        torch.cuda.reset_peak_memory_stats(device)

                    try:
                        dres = driver.run(list(specs))
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        emet = _extract_engine_metrics(eng)
                        rec = _assemble_r7_l1_record(
                            job=job,
                            stage=stage,
                            gpu_tag=gpu_tag,
                            model_id=args.model,
                            model_revision=args.model_revision,
                            ttt_weights_sha256=ttt_sha,
                            ttt_weights_verified=ttt_verified,
                            smoke=synthetic,
                            config=eng.config,
                            max_conc=max_conc,
                            max_cached_prefixes=max_cached_prefixes,
                            resolved_max_suffix_cap=max_suffix_len,
                            resolved_max_gen_cap=resolved_max_gen_cap,
                            trace_meta=trace_meta,
                            nvml_snapshot=nvml_snap,
                            driver_res=dres,
                            eng_metrics=emet,
                            cg_capture_info=cap_info,
                            status="collected",
                            actual_path=extract_actual_path(eng),
                        )
                        append_jsonl(rec_path, rec)
                        written_records.append(rec)
                        done_keys.add((rk,))
                        for l2_row in _extract_l2_rows(dres, job=job, stage=stage):
                            append_jsonl_gz(l2_path, l2_row)
                        breaker.record_success()
                        print(
                            f"[R7:{stage}:{gpu_tag}] {rk} -> status=collected "
                            f"reqs={rec['completed_requests']}/{rec['num_requests']} "
                            f"hits={rec['prefix_hit_requests']} cold={rec['cold_start_requests']} "
                            f"pub={rec['published_prefixes']} lru={rec['lru_evictions']} "
                            f"promos={rec['promotions']} cg={rec['cg_replay_frac']:.4f} "
                            f"itl_p95={rec['itl_p95_ms']:.2f}ms slo1={rec['slo1_attainment']:.3f} "
                            f"wall={rec['total_wall_ms']/1000.0:.2f}s vram={rec['peak_vram_gib']:.2f}GiB",
                            flush=True,
                        )
                    except Exception as exc:
                        is_pe = _is_pool_exhausted_error(exc)
                        is_oom = is_oom_error(exc)
                        if is_pe or is_oom:
                            st_str = "pool_exhausted" if is_pe else "oom"
                            exempt = bool(is_pe and job["expect_pool_exhaust"])
                            breaker.record_failure(repr(exc), expected_exempt=exempt)
                            emet = _extract_engine_metrics(eng)
                            rec = _assemble_r7_l1_record(
                                job=job,
                                stage=stage,
                                gpu_tag=gpu_tag,
                                model_id=args.model,
                                model_revision=args.model_revision,
                                ttt_weights_sha256=ttt_sha,
                                ttt_weights_verified=ttt_verified,
                                smoke=synthetic,
                                config=eng.config,
                                max_conc=max_conc,
                                max_cached_prefixes=max_cached_prefixes,
                                resolved_max_suffix_cap=max_suffix_len,
                                resolved_max_gen_cap=resolved_max_gen_cap,
                                trace_meta=trace_meta,
                                nvml_snapshot=nvml_snap,
                                eng_metrics=emet,
                                cg_capture_info=cap_info,
                                status=st_str,
                                error_detail=str(exc),
                                actual_path=extract_actual_path(eng),
                            )
                            append_jsonl(rec_path, rec)
                            written_records.append(rec)
                            done_keys.add((rk,))
                            eng.reset_serving_state(keep_cuda_graphs=True, reset_cg_telemetry=True, keep_prefixes=False)
                            _release_cuda_and_gc()
                            print(
                                f"[R7:{stage}:{gpu_tag}] {rk} -> status={st_str} "
                                f"(expected_exempt={exempt}) detail={str(exc)[:120]}",
                                flush=True,
                            )
                            if not exempt:
                                raise
                        else:
                            breaker.record_failure(repr(exc), expected_exempt=False)
                            raise
            finally:
                if eng is not None:
                    eng.close()
                    eng = None
                _release_cuda_and_gc()
    finally:
        release_model_obj(model)
        _release_cuda_and_gc()

    total_stage_wall_s = time.perf_counter() - stage_t0

    # Reload all L1 rows for calibration if resuming on l4_gate
    all_l1_for_cal: List[Dict[str, Any]] = []
    if rec_path.is_file():
        with rec_path.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    all_l1_for_cal.append(json.loads(s))

    cal_info: Optional[Dict[str, Any]] = None
    if stage == "l4_gate":
        cal_info = _write_l4_calibration(
            out_dir,
            all_l1_for_cal or written_records,
            total_l4_wall_s=total_stage_wall_s,
            synthetic=synthetic,
        )

    summary = {
        "schema_version": R6_L1_SCHEMA_VERSION,
        "timestamp_utc": utc_now_iso(),
        "stage": stage,
        "gpu_tag": gpu_tag,
        "gpu_name": GPU_DISPLAY_NAMES.get(gpu_tag, gpu_tag),
        "synthetic": synthetic,
        "model_id": args.model,
        "model_revision": args.model_revision,
        "ttt_weights_sha256": ttt_sha,
        "ttt_weights_verified": bool(ttt_verified),
        "git_commit": get_git_commit(),
        "total_jobs_in_stage": len(all_jobs),
        "slice_bounds": [lo, hi],
        "newly_written": len(written_records),
        "total_l1_records": len(all_l1_for_cal),
        "wall_s": round(total_stage_wall_s, 3),
        "calibration": cal_info,
    }
    write_json(out_dir / f"r7_summary_{stage}_{gpu_tag}.json", summary)
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DualPage Round 7 Real Production Trace Evaluation Runner")
    p.add_argument(
        "--stage",
        choices=("l4_gate", "first_two_batches", "full_matrix"),
        default="l4_gate",
    )
    p.add_argument("--gpu-tag", choices=("l4", "a100", "g4"), default=None)
    p.add_argument("--traces-dir", type=str, default="")
    p.add_argument("--out-dir", type=str, default="")
    p.add_argument("--model", type=str, default=DEFAULT_MODEL_ID)
    p.add_argument("--model-revision", type=str, default=PINNED_MODEL_REVISION)
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--check-spills", action="store_true")
    p.add_argument("--batch-slice", type=str, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--wall-budget-s", type=float, default=0.0)
    p.add_argument("--workloads", type=str, default=None)
    p.add_argument("--baselines", type=str, default=None)
    p.add_argument("--max-cached-prefixes", type=int, default=None)
    p.add_argument("--mooncake-qps", type=str, default=None)
    p.add_argument("--qwen-qps", type=str, default=None)
    p.add_argument("--single-anchor-fastpath", dest="single_anchor_fastpath", action="store_true", default=True)
    p.add_argument("--no-single-anchor-fastpath", dest="single_anchor_fastpath", action="store_false")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if args.check_spills:
        run_check_spills_probe(args)
        return
    if not args.out_dir:
        raise ValueError("--out-dir is required unless --check-spills is specified")
    summary = run_r7_stage(args)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
