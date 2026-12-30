"""Continuous-batching serving simulator/driver for DualPage and fair baselines.

Wraps either `Qwen3DualPageEngine` or `LlamaTTTNTPDualPageEngine` and drives a
real step-by-step serving lifecycle:
- Request arrival & concurrency-bounded admission
- Shared-prefix prefill computed once (eager via `default_prefix_ids` or lazy via `common_prefixes`)
- Zero-copy fork from `fork_parent_id`
- Sarathi-Serve chunked suffix prefill (`chunked_suffix_prefill_tokens`, `max_prefill_tokens_per_step`)
- Batched decode steps with bucketed CUDA Graphs & `S=256` Prefill CUDA Graph
- Complete 5-state mid-decode Settlement rollback (captured strictly when `rollback_at_step is not None`)
- Live Dual -> Primal promotion (`auto`, `always_dual`, `fixed_k`, `cost_aware` Ski-Rental / Oracle + Guard B1/B2)
- Request completion & resource release

Records exact 40-field Option B v2.1 L1 schema, dual-latency telemetry (decode-step TPOT &
true end-to-end token-to-token `itl_ms`), Goodput under `(ttft_slo_ms, tpot_slo_ms)`,
peak VRAM, zero-FLOP commits, white-box controller counters, and L2 per-request traces.
"""

from __future__ import annotations

import math
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch


R6_L1_SCHEMA_VERSION: str = "dualpage_r6_option_b_v2_1"
ITL_DEFINITION: str = "e2e_tok_to_tok_v1"
VALID_MEASUREMENT_MODES: Tuple[str, ...] = ("clean_timing", "hw_counter", "overhead_audit")

# Exact 40-field Option B v2.1 L1 JSONL schema (#11 §5: 8 + 3 + 6 + 10 + 13 = 40 fields)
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
    # Anti-INC-029 cross-mode provenance metadata (3)
    "profiler_backend",
    "bucket_taxonomy",
    "bar_height_basis",
    # Truncation & dual-latency definitions (6)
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
    # CG / CoW / pLLM / NVML / Rollback / Spills (13)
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

_CACHED_GIT_COMMIT: Optional[str] = None


def _resolve_git_commit() -> str:
    global _CACHED_GIT_COMMIT
    if _CACHED_GIT_COMMIT is not None:
        return _CACHED_GIT_COMMIT
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        _CACHED_GIT_COMMIT = out or "unknown"
    except Exception:
        _CACHED_GIT_COMMIT = "unknown"
    return _CACHED_GIT_COMMIT


def _normalize_prefix_key(key: Any) -> Tuple[Any, ...]:
    """Normalize a prefix key into a hashable tuple without splitting bare strings into chars."""
    if isinstance(key, tuple):
        return key
    if isinstance(key, list):
        return tuple(key)
    return (key,)


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    pos = (float(q) / 100.0) * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    frac = pos - lo
    return float(s[lo] * (1.0 - frac) + s[hi] * frac)


class _OnlineLinearPromoEstimator:
    """Chunk-linear promotion latency estimator `t_promo(k) = a + b * k` with online 2-param RLS / EMA."""

    def __init__(
        self,
        a_init: float = 5.0500,
        b_init: float = 1.9100,
        *,
        forgetting_factor: float = 0.95,
        ema_alpha: float = 0.30,
    ) -> None:
        self.a_init = max(0.0, float(a_init))
        self.b_init = max(0.0, float(b_init))
        self.a = self.a_init
        self.b = self.b_init
        self._a_rls = self.a_init
        self._b_rls = self.b_init
        # 2x2 prior inverse-precision matrix P for [a, b]
        self._p00 = 1.0
        self._p01 = 0.0
        self._p10 = 0.0
        self._p11 = 0.25
        self._lam = max(0.5, min(1.0, float(forgetting_factor)))
        self._ema_alpha = max(0.01, min(1.0, float(ema_alpha)))
        self.ema_by_k: Dict[int, float] = {}
        self._seen_ks: set[int] = set()
        self.version: int = 0

    def predict(self, k: int) -> float:
        ki = int(k)
        if ki <= 0:
            return 0.0
        return max(0.0, self.a + self.b * float(ki))

    def update(self, k: int, observed_ms: float) -> None:
        ki = int(k)
        obs = float(observed_ms)
        if ki <= 0 or obs <= 0.0 or not math.isfinite(obs):
            return
        self._seen_ks.add(ki)

        # Per-k EMA update
        prev_ema = self.ema_by_k.get(ki, self.predict(ki))
        self.ema_by_k[ki] = (1.0 - self._ema_alpha) * prev_ema + self._ema_alpha * obs

        # 2-parameter RLS update for theta = [a, b]^T, x = [1, k]^T
        x0 = 1.0
        x1 = float(ki)
        px0 = self._p00 * x0 + self._p01 * x1
        px1 = self._p10 * x0 + self._p11 * x1
        denom = self._lam + (x0 * px0 + x1 * px1)
        if denom > 1e-12:
            g0 = px0 / denom
            g1 = px1 / denom
            err = obs - (self._a_rls * x0 + self._b_rls * x1)
            self._a_rls += g0 * err
            self._b_rls += g1 * err
            inv_lam = 1.0 / self._lam
            self._p00 = (self._p00 - g0 * px0) * inv_lam
            self._p01 = (self._p01 - g0 * px1) * inv_lam
            self._p10 = (self._p10 - g1 * px0) * inv_lam
            self._p11 = (self._p11 - g1 * px1) * inv_lam

        if len(self._seen_ks) >= 2:
            a_lo = 0.1 * self.a_init if self.a_init > 0.0 else 0.0
            a_hi = 3.0 * self.a_init if self.a_init > 0.0 else max(obs, 100.0)
            b_lo = 0.1 * self.b_init if self.b_init > 0.0 else 0.0
            b_hi = 3.0 * self.b_init if self.b_init > 0.0 else max(obs, 100.0)
            self.a = max(a_lo, min(a_hi, self._a_rls))
            self.b = max(b_lo, min(b_hi, self._b_rls))
        else:
            # Single k observed so far: adjust intercept smoothly while preserving positive slope
            target_a = self.ema_by_k[ki] - self.b * float(ki)
            a_lo = 0.1 * self.a_init if self.a_init > 0.0 else 0.0
            a_hi = 3.0 * self.a_init if self.a_init > 0.0 else max(obs, 100.0)
            self.a = max(a_lo, min(a_hi, target_a))
        self.version += 1

    @property
    def ab(self) -> List[float]:
        return [round(float(self.a), 4), round(float(self.b), 4)]


@dataclass
class RequestSpec:
    """Workload request specification for `ContinuousBatchingDriver`."""

    req_id: int
    prefix_key: Optional[Tuple[Any, ...]] = None
    prompt_ids: Optional[List[int]] = None
    max_new_tokens: int = 32
    arrival_step: int = 0
    arrival_time_ms: Optional[float] = None
    fork_parent_id: Optional[int] = None
    rollback_steps: int = 0
    rollback_at_step: Optional[int] = None
    expected_remaining_steps: Optional[int] = 64
    publish_prefixes: Optional[List[Tuple[int, Tuple[Any, ...]]]] = None


@dataclass
class _ActiveReqState:
    spec: RequestSpec
    next_token: int
    generated_tokens: int = 0
    arrival_sim_ms: float = 0.0
    admit_time_ms: float = 0.0
    first_token_time_ms: float = 0.0
    last_token_time_ms: float = 0.0
    step_latencies_ms: List[float] = field(default_factory=list)
    itl_latencies_ms: List[float] = field(default_factory=list)
    prefill_chunks_executed: int = 0
    speculative_wasted_steps: int = 0
    saved_rollback_pages: Optional[int] = None
    rollback_ckpt: Any = None
    rollback_ckpt_step: Optional[int] = None
    rollback_ckpt_next_token: Optional[int] = None
    rollback_ckpt_regret_ms: float = 0.0
    rollback_ckpt_ever_promoted: bool = False
    rollback_ckpt_ever_vram_blocked: bool = False
    did_rollback: bool = False
    # Online Ski-Rental / Oracle controller per-request cached state (CPU-only, O(1) <5 us/step)
    slot_id: int = -1
    anchor_id: int = 0
    regret_ms: float = 0.0
    last_regret_step: int = 0
    next_trigger_step: int = 0
    cached_saved_ms: float = 0.0
    cached_t_promo_ms: float = 0.0
    cached_sr_threshold_ms: float = 0.0
    cached_saved_anchor_id: int = -1
    cached_saved_b_a: int = -1
    cached_saved_committed_pages: int = -1
    cached_promo_ver: int = -1
    cached_vram_block_epoch: int = -1
    last_block_reason: str = ""
    ever_promoted: bool = False
    ever_vram_blocked: bool = False


DEFAULT_SLO_GRID: Tuple[Tuple[float, float], ...] = (
    (250.0, 40.0),
    (500.0, 50.0),
    (500.0, 65.0),
    (1000.0, 100.0),
)

# Standard two-tier joint tail-latency SLO profiles: (ttft_slo_ms, itl_slo_ms)
DEFAULT_SLO_TIERS: Dict[str, Tuple[float, float]] = {
    "SLO1": (500.0, 50.0),    # Strict interactive tier
    "SLO2": (1000.0, 100.0),  # Relaxed batch / agentic tier
}

# Reference dense (non-sparse) BF16 Tensor Core peak TFLOPS by GPU substring
GPU_PEAK_BF16_TFLOPS: Tuple[Tuple[str, float], ...] = (
    ("B200", 2250.0),
    ("H200", 989.5),
    ("H100 SXM", 989.5),
    ("H100 PCIe", 756.0),
    ("H100", 989.5),
    ("RTX PRO 6000", 503.8),
    ("L40S", 362.05),
    ("A100", 312.0),
    ("L4", 121.0),
    ("T4", 65.0),
    ("V100", 125.0),
)


def lookup_gpu_peak_bf16_tflops(gpu_name: str) -> Optional[float]:
    """Lookup dense BF16 peak TFLOPS for a GPU model string."""
    upper = (gpu_name or "").upper()
    for pat, tflops in GPU_PEAK_BF16_TFLOPS:
        if pat.upper() in upper:
            return float(tflops)
    return None


def compute_mfu(
    achieved_tok_s: float,
    model_params: float,
    seq_len: int,
    peak_bf16_tflops: float,
    *,
    num_layers: Optional[int] = None,
    d_model: Optional[int] = None,
) -> float:
    """Compute decode-phase Model FLOPs Utilization (MFU) in `[0, +inf)`.

    Uses the standard inference FLOPs/token formula:
        FLOPs/tok = 2 * N_params + 4 * L * d_model * seq_len
    When `num_layers` and `d_model` are omitted, estimates `L * d_model ≈ 1.46 * sqrt(N_params)`,
    which matches Qwen3-4B, Mistral-7B, and Llama-3.1-8B within ~1%.
    """
    if float(peak_bf16_tflops) <= 0.0:
        raise ValueError(f"peak_bf16_tflops must be > 0, got {peak_bf16_tflops}")
    if float(model_params) < 0.0:
        raise ValueError(f"model_params must be >= 0, got {model_params}")
    if int(seq_len) < 0:
        raise ValueError(f"seq_len must be >= 0, got {seq_len}")
    tok_s = float(achieved_tok_s)
    params = float(model_params)
    if tok_s <= 0.0 or params <= 0.0:
        return 0.0

    linear_flops = 2.0 * params
    s_len = int(seq_len)
    if s_len > 0:
        if num_layers is not None and d_model is not None:
            attn_flops = 4.0 * float(int(num_layers)) * float(int(d_model)) * float(s_len)
        else:
            attn_flops = 4.0 * 1.46 * math.sqrt(params) * float(s_len)
    else:
        attn_flops = 0.0

    achieved_tflops = (tok_s * (linear_flops + attn_flops)) / 1e12
    return float(achieved_tflops / float(peak_bf16_tflops))


def compute_per_request_metrics(
    req_id: int,
    ttft_ms: float,
    queue_wait_ms: float,
    prefill_wait_ms: float,
    step_latencies_ms: Sequence[float],
    generated_tokens: int,
    *,
    did_rollback: bool = False,
    ttft_slo_ms: float = 500.0,
    tpot_slo_ms: float = 50.0,
    itl_latencies_ms: Optional[Sequence[float]] = None,
    first_token_time_ms: float = 0.0,
    speculative_wasted_steps: int = 0,
    prefill_chunks_executed: int = 0,
) -> Dict[str, Any]:
    """Compute per-request TTFT, decode-step TPOT, true E2E ITL, and joint SLO flags.

    Primary SLO attainment (`slo_pass_mean`, `slo_pass_p95`, `slo_pass_p99`) is evaluated
    strictly against true end-to-end token-to-token `itl_latencies_ms` when provided
    (falling back to `step_latencies_ms` for legacy callers that omit `itl_latencies_ms`).
    """
    lats = [float(x) for x in step_latencies_ms]
    if lats:
        mean_tpot = sum(lats) / float(len(lats))
        p50_tpot = _percentile(lats, 50)
        p95_tpot = _percentile(lats, 95)
        p99_tpot = _percentile(lats, 99)
    else:
        mean_tpot = 0.0
        p50_tpot = 0.0
        p95_tpot = 0.0
        p99_tpot = 0.0

    itls = lats if itl_latencies_ms is None else [float(x) for x in itl_latencies_ms]
    if itls:
        mean_itl = sum(itls) / float(len(itls))
        p50_itl = _percentile(itls, 50)
        p95_itl = _percentile(itls, 95)
        p99_itl = _percentile(itls, 99)
    else:
        mean_itl = 0.0
        p50_itl = 0.0
        p95_itl = 0.0
        p99_itl = 0.0

    ttft = max(0.0, float(ttft_ms))
    return {
        "req_id": int(req_id),
        "ttft_ms": round(ttft, 4),
        "first_token_time_ms": round(max(0.0, float(first_token_time_ms)), 4),
        "queue_wait_ms": round(max(0.0, float(queue_wait_ms)), 4),
        "prefill_wait_ms": round(max(0.0, float(prefill_wait_ms)), 4),
        "mean_tpot_ms": round(mean_tpot, 4),
        "p50_tpot_ms": round(p50_tpot, 4),
        "p95_tpot_ms": round(p95_tpot, 4),
        "p99_tpot_ms": round(p99_tpot, 4),
        "decode_step_mean_tpot_ms": round(mean_tpot, 4),
        "decode_step_p50_tpot_ms": round(p50_tpot, 4),
        "decode_step_p95_tpot_ms": round(p95_tpot, 4),
        "decode_step_p99_tpot_ms": round(p99_tpot, 4),
        "mean_itl_ms": round(mean_itl, 4),
        "p50_itl_ms": round(p50_itl, 4),
        "p95_itl_ms": round(p95_itl, 4),
        "p99_itl_ms": round(p99_itl, 4),
        "generated_tokens": int(generated_tokens),
        "decode_steps": len(lats),
        "prefill_chunks_executed": int(prefill_chunks_executed),
        "speculative_wasted_steps": int(speculative_wasted_steps),
        "did_rollback": bool(did_rollback),
        "slo_pass_mean": bool(ttft <= float(ttft_slo_ms) and mean_itl <= float(tpot_slo_ms)),
        "slo_pass_p95": bool(ttft <= float(ttft_slo_ms) and p95_itl <= float(tpot_slo_ms)),
        "slo_pass_p99": bool(ttft <= float(ttft_slo_ms) and p99_itl <= float(tpot_slo_ms)),
    }


def compute_joint_slo_metrics(
    per_request_metrics: Sequence[Dict[str, Any]],
    ttft_slo_ms: float,
    tpot_slo_ms: float,
    *,
    total_requests: Optional[int] = None,
    denom_s: float = 1.0,
) -> Dict[str, Any]:
    """Evaluate strict joint tail-latency SLO attainment (`mean`, `p95`, `p99`) & Goodput.

    Evaluates against true end-to-end `*_itl_ms` when present in `per_request_metrics`
    (the primary Option B v2.1 SLO definition), falling back to `*_tpot_ms` for legacy inputs.
    """
    tt_slo = float(ttft_slo_ms)
    tp_slo = float(tpot_slo_ms)
    denom_reqs = float(max(1, int(total_requests if total_requests is not None else len(per_request_metrics))))
    dur_s = max(1e-9, float(denom_s))

    cnt_mean = 0
    cnt_p95 = 0
    cnt_p99 = 0
    for r in per_request_metrics:
        tt = float(r["ttft_ms"])
        if tt <= tt_slo:
            m_lat = float(r.get("mean_itl_ms", r.get("mean_tpot_ms", 0.0)))
            p95_lat = float(r.get("p95_itl_ms", r.get("p95_tpot_ms", m_lat)))
            p99_lat = float(r.get("p99_itl_ms", r.get("p99_tpot_ms", p95_lat)))
            if m_lat <= tp_slo:
                cnt_mean += 1
            if p95_lat <= tp_slo:
                cnt_p95 += 1
            if p99_lat <= tp_slo:
                cnt_p99 += 1

    att_mean = cnt_mean / denom_reqs
    att_p95 = cnt_p95 / denom_reqs
    att_p99 = cnt_p99 / denom_reqs
    return {
        "ttft_slo_ms": tt_slo,
        "tpot_slo_ms": tp_slo,
        "itl_slo_ms": tp_slo,
        "goodput_count_mean": cnt_mean,
        "goodput_count_p95": cnt_p95,
        "goodput_count_p99": cnt_p99,
        "mean_attainment": round(att_mean, 6),
        "joint_slo_attainment_p95": round(att_p95, 6),
        "joint_slo_attainment_p99": round(att_p99, 6),
        "goodput_req_per_s_mean": round(cnt_mean / dur_s, 6),
        "goodput_req_per_s_p95": round(cnt_p95 / dur_s, 6),
        "goodput_req_per_s_p99": round(cnt_p99 / dur_s, 6),
        "meets_90pct_p95": bool(att_p95 >= 0.90),
        "meets_90pct_p99": bool(att_p99 >= 0.90),
    }


def compute_slo_tiers_summary(
    per_request_metrics: Sequence[Dict[str, Any]],
    slo_tiers: Optional[Dict[str, Tuple[float, float]]] = None,
    *,
    total_requests: Optional[int] = None,
    denom_s: float = 1.0,
) -> Dict[str, Dict[str, Any]]:
    """Evaluate joint tail-latency SLO metrics across configured tiers (e.g. SLO1, SLO2)."""
    tiers = DEFAULT_SLO_TIERS if slo_tiers is None else slo_tiers
    out: Dict[str, Dict[str, Any]] = {}
    for tier_name, (tt_slo, tp_slo) in tiers.items():
        out[str(tier_name)] = compute_joint_slo_metrics(
            per_request_metrics,
            ttft_slo_ms=float(tt_slo),
            tpot_slo_ms=float(tp_slo),
            total_requests=total_requests,
            denom_s=denom_s,
        )
    return out


def compute_external_frag_ratio(free_page_ids: Sequence[int]) -> float:
    """Compute OS-style external fragmentation `1 - max_contiguous_free / total_free` in `[0, 1)`."""
    n = len(free_page_ids)
    if n <= 1:
        return 0.0
    s = sorted(int(pid) for pid in free_page_ids)
    max_run = 1
    cur_run = 1
    for i in range(1, n):
        if s[i] == s[i - 1] + 1:
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
        elif s[i] != s[i - 1]:
            cur_run = 1
    return max(0.0, min(1.0, 1.0 - (float(max_run) / float(n))))


def sample_pool_fragmentation(
    engine: Any,
    *,
    step: int = 0,
    elapsed_ms: float = 0.0,
    peak_vram_bytes: Optional[int] = None,
) -> Dict[str, Any]:
    """Sample physical Dual page pool fragmentation & VRAM telemetry at a serving point (0 GPU sync)."""
    tb = getattr(engine, "ttt_backend", None)
    pool = getattr(tb, "page_pool", None) if tb is not None else None

    if pool is not None:
        pool_size = int(getattr(pool, "pool_size", 0))
        active_pages = int(getattr(pool, "num_used_pages", 0))
        free_pages = int(getattr(pool, "num_free_pages", 0))
        page_size = max(1, int(getattr(pool, "page_size", 1)))
        free_list = getattr(pool, "_free_list", ())
        external_frag = compute_external_frag_ratio(free_list)

        if active_pages <= 0:
            internal_frag = 0.0
        else:
            pid_valid_tokens: Dict[int, int] = {}
            reqs = getattr(tb, "_requests", {})
            shadow_comm = getattr(pool, "shadow_committed_pages", None)
            shadow_pos = getattr(pool, "shadow_chunk_pos", None)
            if isinstance(reqs, dict):
                for meta in reqs.values():
                    slot_id = int(meta.slot_id)
                    if shadow_comm is not None and shadow_pos is not None:
                        n_comm = int(shadow_comm[slot_id])
                        c_pos = int(shadow_pos[slot_id])
                    else:
                        n_comm = int(pool.num_committed_pages[slot_id].item())
                        c_pos = int(pool.chunk_pos[slot_id].item())
                    in_page_pos = c_pos % page_size
                    for idx, pid in enumerate(meta.assigned_pages):
                        pid_i = int(pid)
                        if idx < n_comm:
                            pid_valid_tokens[pid_i] = page_size
                        elif idx == n_comm:
                            pid_valid_tokens[pid_i] = max(pid_valid_tokens.get(pid_i, 0), in_page_pos)
                        else:
                            pid_valid_tokens.setdefault(pid_i, 0)
            refcounts = getattr(pool, "_refcount", None)
            if isinstance(refcounts, list):
                for pid_i, rc in enumerate(refcounts):
                    if rc > 0 and pid_i not in pid_valid_tokens:
                        pid_valid_tokens[pid_i] = page_size
            total_cap = active_pages * page_size
            used_toks = min(total_cap, sum(pid_valid_tokens.values()))
            internal_frag = max(0.0, min(1.0, 1.0 - (float(used_toks) / float(total_cap))))
    else:
        pool_size = 0
        active_pages = 0
        free_pages = 0
        internal_frag = 0.0
        external_frag = 0.0

    if peak_vram_bytes is None:
        dev = getattr(engine, "device", None)
        if dev is not None and getattr(dev, "type", "cpu") == "cuda" and torch.cuda.is_available():
            vram_b = int(torch.cuda.max_memory_allocated(dev))
        else:
            vram_b = 0
    else:
        vram_b = int(peak_vram_bytes)

    return {
        "step": int(step),
        "elapsed_ms": round(float(elapsed_ms), 3),
        "internal_frag_ratio": round(float(internal_frag), 6),
        "external_frag_ratio": round(float(external_frag), 6),
        "active_pages": active_pages,
        "free_pages": free_pages,
        "pool_size": pool_size,
        "peak_vram_gib": round(float(vram_b) / (1024.0 ** 3), 6),
    }


@dataclass
class _PrefillingReqState:
    spec: RequestSpec
    suffix_ids: List[int]
    offset: int = 0
    arrival_sim_ms: float = 0.0
    admit_time_ms: float = 0.0
    chunks_executed: int = 0
    bound_prefix_len: int = 0
    pending_publishes: List[Tuple[int, Tuple[Any, ...]]] = field(default_factory=list)


class ContinuousBatchingDriver:
    """Real continuous-batching serving driver across DualPage and baseline engines."""

    def __init__(
        self,
        engine: Any,
        *,
        max_concurrency: Optional[int] = None,
        ttft_slo_ms: float = 500.0,
        tpot_slo_ms: float = 50.0,
        promo_latency_ms: Optional[float] = None,
        saved_ms_per_step: float = 0.0,
        vram_util_frac: float = 0.0,
        use_live_vram_util: bool = False,
        use_calibrated_amortization: bool = False,
        use_cuda_sync: bool = True,
        default_prefix_ids: Optional[Dict[Any, List[int]]] = None,
        common_prefixes: Optional[Dict[Any, List[int]]] = None,
        auto_promote_shared_prefix: bool = False,
        auto_promote_min_prefix_len: int = 512,
        auto_promote_min_fanout: int = 2,
        chunked_suffix_prefill_tokens: int = 0,
        max_prefill_tokens_per_step: Optional[int] = None,
        use_cuda_graph: Optional[bool] = None,
        use_prefill_cuda_graph: Optional[bool] = None,
        async_promotion: bool = False,
        slo_grid: Optional[Sequence[Tuple[float, float]]] = None,
        arrival_mode: str = "logical_step",
        clock_ms_fn: Optional[Callable[[], float]] = None,
        slo_tiers: Optional[Dict[str, Tuple[float, float]]] = None,
        frag_sample_interval_steps: int = 16,
        step_event_callback: Optional[Callable[[str, Dict[str, Any]], None]] = None,
        t_promo_intercept_ms: Optional[float] = None,
        t_promo_slope_ms_per_chunk: Optional[float] = None,
        calibrate_t_promo_on_start: bool = False,
        controller_use_cuda_graph_model: Optional[bool] = None,
        schema_version: str = R6_L1_SCHEMA_VERSION,
        git_commit: Optional[str] = None,
        smoke: bool = False,
        measurement_mode: str = "clean_timing",
        profiler_backend: str = "none",
        bucket_taxonomy: str = "decode_prefill_unified_v2_1",
        bar_height_basis: str = "e2e_wall_ms",
        resolved_max_suffix_cap: Optional[int] = None,
        resolved_max_gen_cap: Optional[int] = None,
        concurrency_scale: Optional[int] = None,
        nvml_overhead_ratio: Optional[float] = None,
    ) -> None:
        if auto_promote_min_prefix_len < 0:
            raise ValueError(f"auto_promote_min_prefix_len must be >= 0, got {auto_promote_min_prefix_len}")
        if auto_promote_min_fanout < 1:
            raise ValueError(f"auto_promote_min_fanout must be >= 1, got {auto_promote_min_fanout}")
        if chunked_suffix_prefill_tokens < 0:
            raise ValueError(f"chunked_suffix_prefill_tokens must be >= 0, got {chunked_suffix_prefill_tokens}")
        if max_prefill_tokens_per_step is not None and int(max_prefill_tokens_per_step) < 0:
            raise ValueError(
                f"max_prefill_tokens_per_step must be >= 0, got {max_prefill_tokens_per_step}"
            )
        if arrival_mode not in ("logical_step", "wall_clock"):
            raise ValueError(f"arrival_mode must be 'logical_step' or 'wall_clock', got {arrival_mode!r}")
        if frag_sample_interval_steps < 1:
            raise ValueError(f"frag_sample_interval_steps must be >= 1, got {frag_sample_interval_steps}")
        if str(measurement_mode) not in VALID_MEASUREMENT_MODES:
            raise ValueError(
                f"measurement_mode must be one of {VALID_MEASUREMENT_MODES}, got {measurement_mode!r}"
            )

        self.engine = engine
        self.max_concurrency = (
            int(engine.config.max_batch_size) if max_concurrency is None else int(max_concurrency)
        )
        self.ttft_slo_ms = float(ttft_slo_ms)
        self.tpot_slo_ms = float(tpot_slo_ms)
        cfg_promo = float(getattr(engine.config, "promo_latency_ms", 8.0))
        self.promo_latency_ms = float(cfg_promo if promo_latency_ms is None else promo_latency_ms)
        self.t_promo_intercept_ms = float(
            getattr(engine.config, "t_promo_intercept_ms", 5.0500)
            if t_promo_intercept_ms is None
            else t_promo_intercept_ms
        )
        self.t_promo_slope_ms_per_chunk = float(
            getattr(engine.config, "t_promo_slope_ms_per_chunk", 1.9100)
            if t_promo_slope_ms_per_chunk is None
            else t_promo_slope_ms_per_chunk
        )
        self.calibrate_t_promo_on_start = bool(calibrate_t_promo_on_start)
        self.saved_ms_per_step = float(saved_ms_per_step)
        self.vram_util_frac = float(vram_util_frac)
        self.use_live_vram_util = bool(use_live_vram_util)
        self.use_calibrated_amortization = bool(use_calibrated_amortization)

        self._device_total_mem_bytes: int = 0
        if self.engine.device.type == "cuda" and torch.cuda.is_available():
            try:
                self._device_total_mem_bytes = int(
                    torch.cuda.get_device_properties(self.engine.device).total_memory
                )
            except Exception:
                self._device_total_mem_bytes = 0

        self.use_cuda_sync = bool(use_cuda_sync and engine.device.type == "cuda")
        self.default_prefix_ids: Dict[Tuple[Any, ...], List[int]] = {
            _normalize_prefix_key(k): list(v) for k, v in (default_prefix_ids or {}).items()
        }
        self.common_prefixes: Dict[Tuple[Any, ...], List[int]] = {
            _normalize_prefix_key(k): list(v) for k, v in (common_prefixes or {}).items()
        }
        self.auto_promote_shared_prefix = bool(auto_promote_shared_prefix)
        self.auto_promote_min_prefix_len = int(auto_promote_min_prefix_len)
        self.auto_promote_min_fanout = int(auto_promote_min_fanout)
        self.chunked_suffix_prefill_tokens = int(chunked_suffix_prefill_tokens)
        # Sarathi-Serve single-chunk-per-step budget (defaults to chunked_suffix_prefill_tokens)
        self.max_prefill_tokens_per_step = (
            self.chunked_suffix_prefill_tokens
            if max_prefill_tokens_per_step is None
            else int(max_prefill_tokens_per_step)
        )
        self.use_cuda_graph: bool = (
            bool(getattr(engine, "_bucket_graphs", None))
            if use_cuda_graph is None
            else bool(use_cuda_graph)
        )
        self.use_prefill_cuda_graph: bool = (
            (getattr(engine, "_prefill_cg", None) is not None)
            if use_prefill_cuda_graph is None
            else bool(use_prefill_cuda_graph)
        )
        self.controller_use_cuda_graph_model: Optional[bool] = (
            None if controller_use_cuda_graph_model is None else bool(controller_use_cuda_graph_model)
        )
        # Option B v2.1 removes 1-step async promotion; keep honest synchronous promotion only
        self.async_promotion = False
        del async_promotion

        self.slo_grid: Tuple[Tuple[float, float], ...] = tuple(
            (float(a), float(b)) for a, b in (DEFAULT_SLO_GRID if slo_grid is None else slo_grid)
        )
        self.slo_tiers: Dict[str, Tuple[float, float]] = {
            str(k): (float(v[0]), float(v[1]))
            for k, v in (DEFAULT_SLO_TIERS if slo_tiers is None else slo_tiers).items()
        }
        self.frag_sample_interval_steps = int(frag_sample_interval_steps)
        self.step_event_callback = step_event_callback
        self.arrival_mode = str(arrival_mode)
        self._clock_ms_fn = clock_ms_fn

        # L1 schema provenance metadata
        self.schema_version = str(schema_version)
        self.git_commit = _resolve_git_commit() if git_commit is None else str(git_commit)
        self.smoke = bool(smoke)
        self.measurement_mode = str(measurement_mode)
        self.profiler_backend = str(profiler_backend)
        self.bucket_taxonomy = str(bucket_taxonomy)
        self.bar_height_basis = str(bar_height_basis)
        self.resolved_max_suffix_cap = (
            None if resolved_max_suffix_cap is None else int(resolved_max_suffix_cap)
        )
        self.resolved_max_gen_cap = (
            None if resolved_max_gen_cap is None else int(resolved_max_gen_cap)
        )
        self.concurrency_scale = (
            self.max_concurrency if concurrency_scale is None else int(concurrency_scale)
        )
        self.nvml_overhead_ratio = (
            None if nvml_overhead_ratio is None else float(nvml_overhead_ratio)
        )

    def _sync(self) -> None:
        if self.use_cuda_sync:
            torch.cuda.synchronize(self.engine.device)

    def _now_ms(self) -> float:
        self._sync()
        if self._clock_ms_fn is not None:
            return float(self._clock_ms_fn())
        return time.perf_counter() * 1000.0

    def _poll_live_vram_util_frac(self, use_live: bool) -> float:
        """Event-driven live GPU VRAM utilization (`torch.cuda.memory_allocated / total`).

        Avoids driver-level global free/total CUDA memory queries in hot paths.
        """
        if use_live and self.engine.device.type == "cuda" and torch.cuda.is_available():
            total_mem = self._device_total_mem_bytes
            if total_mem <= 0:
                try:
                    total_mem = int(torch.cuda.get_device_properties(self.engine.device).total_memory)
                    self._device_total_mem_bytes = total_mem
                except Exception:
                    total_mem = 0
            if total_mem > 0:
                return float(torch.cuda.memory_allocated(self.engine.device)) / float(total_mem)
        return float(self.vram_util_frac)

    @torch.no_grad()
    def calibrate_t_promo_linear(
        self,
        k_values: Sequence[int] = (1, 4),
        reps: int = 3,
    ) -> Tuple[float, float]:
        """Warmup-calibrate linear `t_promo(k) = a + b * k` (ms) on GPU via real anchor materialization."""
        if (
            self.engine.backend_name != "dualpage"
            or self.engine.device.type != "cuda"
            or not torch.cuda.is_available()
        ):
            return (self.t_promo_intercept_ms, self.t_promo_slope_ms_per_chunk)

        tb = self.engine.ttt_backend
        cfg = self.engine.config
        C = int(cfg.chunk_size)
        n_l = int(cfg.num_ttt_layers)
        ks = [int(k) for k in k_values if int(k) >= 1]
        if len(ks) < 2:
            return (self.t_promo_intercept_ms, self.t_promo_slope_ms_per_chunk)

        medians: List[Tuple[float, float]] = []
        max_k = max(ks)
        z_bank = [
            torch.randn((C, cfg.d_ff), device=self.engine.device, dtype=self.engine.dtype) * 0.01
            for _ in range(max_k)
        ]
        y_bank = [
            torch.randn((C, cfg.d_model), device=self.engine.device, dtype=self.engine.dtype) * 0.01
            for _ in range(max_k)
        ]
        try:
            for k in ks:
                z_by_l = [z_bank[:k] for _ in range(n_l)]
                y_by_l = [y_bank[:k] for _ in range(n_l)]
                eta_by_l = [[float(cfg.ttt_lr)] * k for _ in range(n_l)]
                # 1 unmeasured warmup
                aid_w = tb._materialize_chunks_into_anchor(0, z_by_l, y_by_l, eta_by_l)
                tb.anchor_pool.release(aid_w)
                tb.anchor_pool.poll_deferred_frees(force_sync=True)
                samples: List[float] = []
                for _ in range(max(1, int(reps))):
                    torch.cuda.synchronize(self.engine.device)
                    t0 = time.perf_counter()
                    aid = tb._materialize_chunks_into_anchor(0, z_by_l, y_by_l, eta_by_l)
                    torch.cuda.synchronize(self.engine.device)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    samples.append(dt_ms)
                    tb.anchor_pool.release(aid)
                    tb.anchor_pool.poll_deferred_frees(force_sync=True)
                medians.append((float(k), _percentile(samples, 50)))
        finally:
            del z_bank, y_bank
            tb.anchor_pool.poll_deferred_frees(force_sync=True)

        # Ordinary least squares fit for t_promo(k) = a + b * k
        n_pts = float(len(medians))
        mean_k = sum(x for x, _ in medians) / n_pts
        mean_t = sum(y for _, y in medians) / n_pts
        denom = sum((x - mean_k) ** 2 for x, _ in medians)
        if denom > 1e-12:
            b_fit = sum((x - mean_k) * (y - mean_t) for x, y in medians) / denom
            a_fit = mean_t - b_fit * mean_k
            a_fit = max(0.0, float(a_fit))
            b_fit = max(0.0, float(b_fit))
            self.t_promo_intercept_ms = a_fit
            self.t_promo_slope_ms_per_chunk = b_fit
            cfg.t_promo_intercept_ms = a_fit
            cfg.t_promo_slope_ms_per_chunk = b_fit
        return (self.t_promo_intercept_ms, self.t_promo_slope_ms_per_chunk)

    def _estimate_controller_metadata_bytes(self) -> int:
        """Exact byte footprint of controller metadata (anchor counts, per-slot counters, HW params)."""
        cfg = self.engine.config
        max_b = max(1, int(getattr(cfg, "max_batch_size", self.max_concurrency)))
        anchor_cap = max(1, int(getattr(cfg, "anchor_pool_size", 16)))
        # Per-slot: committed_pages (4B), regret_ms (4B), cached_saved_ms (4B), anchor_id (4B)
        # Per-anchor: active_refcount (8B) + key/hash overhead (8B)
        # Global controller state: RLS (a, b, 2x2 P), live VRAM frac, 4 HW params, guard flags (96B)
        return int(max_b * 16 + anchor_cap * 16 + 96)

    def _current_vram_bytes(self) -> int:
        if self.engine.device.type == "cuda":
            return int(torch.cuda.max_memory_allocated(self.engine.device))
        total = int(self.engine.kv_cache.memory_bytes())
        if getattr(self.engine, "shared_kv_cache", None) is not None:
            total += int(self.engine.shared_kv_cache.memory_bytes())
        tb = self.engine.ttt_backend
        if hasattr(tb, "memory_bytes"):
            total += int(tb.memory_bytes())
        elif hasattr(tb, "page_pool"):
            total += int(tb.page_pool.memory_bytes())
            if hasattr(tb, "anchor_pool"):
                total += int(tb.anchor_pool.memory_bytes(include_base=False))
            for attr in ("anchor_ptrs", "delta_ptrs", "anchor_slab", "delta_slab"):
                t_buf = getattr(tb, attr, None)
                if t_buf is not None:
                    total += int(t_buf.numel() * t_buf.element_size())
        return total

    @staticmethod
    def _compute_prefix_fanout(request_specs: Sequence[RequestSpec]) -> Dict[Tuple[Any, ...], int]:
        by_id: Dict[int, RequestSpec] = {r.req_id: r for r in request_specs}
        root_key_cache: Dict[int, Optional[Tuple[Any, ...]]] = {}

        def _resolve_root_key(rid: int) -> Optional[Tuple[Any, ...]]:
            if rid in root_key_cache:
                return root_key_cache[rid]
            seen = set()
            cur: Optional[RequestSpec] = by_id.get(rid)
            res: Optional[Tuple[Any, ...]] = None
            while cur is not None and cur.req_id not in seen:
                seen.add(cur.req_id)
                if cur.prefix_key is not None:
                    res = _normalize_prefix_key(cur.prefix_key)
                    break
                if cur.fork_parent_id is None:
                    break
                cur = by_id.get(cur.fork_parent_id)
            root_key_cache[rid] = res
            return res

        fanout: Dict[Tuple[Any, ...], int] = {}
        for r in request_specs:
            pk = _normalize_prefix_key(r.prefix_key) if r.prefix_key is not None else _resolve_root_key(r.req_id)
            if pk is not None:
                fanout[pk] = fanout.get(pk, 0) + 1
        return fanout

    @staticmethod
    def _compute_common_prefixes(request_specs: Sequence[RequestSpec]) -> Dict[Tuple[Any, ...], List[int]]:
        grouped: Dict[Tuple[Any, ...], List[List[int]]] = {}
        for r in request_specs:
            if r.prefix_key is not None and r.prompt_ids is not None:
                grouped.setdefault(_normalize_prefix_key(r.prefix_key), []).append(list(r.prompt_ids))
        out: Dict[Tuple[Any, ...], List[int]] = {}
        for pk, prompts in grouped.items():
            if len(prompts) == 1:
                out[pk] = prompts[0]
                continue
            lcp_len = len(prompts[0])
            ref = prompts[0]
            for p in prompts[1:]:
                lim = min(lcp_len, len(p))
                i = 0
                while i < lim and ref[i] == p[i]:
                    i += 1
                lcp_len = i
                if lcp_len == 0:
                    break
            if lcp_len > 0:
                out[pk] = ref[:lcp_len]
        return out

    def run(
        self,
        request_specs: Sequence[RequestSpec],
        *,
        use_live_vram_util: Optional[bool] = None,
        use_calibrated_amortization: Optional[bool] = None,
        use_cuda_graph: Optional[bool] = None,
        use_prefill_cuda_graph: Optional[bool] = None,
        nvml_overhead_ratio: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Execute the continuous-batching workload and return full 40-field L1 + L2 metrics."""
        is_wall_clock = self.arrival_mode == "wall_clock"
        eff_live_vram = self.use_live_vram_util if use_live_vram_util is None else bool(use_live_vram_util)
        eff_cal_amort = (
            self.use_calibrated_amortization
            if use_calibrated_amortization is None
            else bool(use_calibrated_amortization)
        )
        eff_use_cg = self.use_cuda_graph if use_cuda_graph is None else bool(use_cuda_graph)
        eff_use_prefill_cg = (
            self.use_prefill_cuda_graph
            if use_prefill_cuda_graph is None
            else bool(use_prefill_cuda_graph)
        )
        eff_ctrl_cg_model = (
            eff_use_cg
            if self.controller_use_cuda_graph_model is None
            else bool(self.controller_use_cuda_graph_model)
        )
        eff_nvml_ratio = (
            self.nvml_overhead_ratio if nvml_overhead_ratio is None else float(nvml_overhead_ratio)
        )

        # Fail-fast if calibrated amortization is enabled without calibrated HW parameters
        cfg = self.engine.config
        if eff_cal_amort and self.engine.backend_name == "dualpage" and cfg.promotion_policy == "cost_aware":
            if getattr(cfg, "hw_bw_hbm_gbs", None) is None:
                raise ValueError(
                    "use_calibrated_amortization=True with promotion_policy='cost_aware' "
                    "requires engine.config.hw_bw_hbm_gbs to be set (fail-fast)."
                )

        if self.calibrate_t_promo_on_start:
            self.calibrate_t_promo_linear()

        promo_est = _OnlineLinearPromoEstimator(
            a_init=self.t_promo_intercept_ms,
            b_init=self.t_promo_slope_ms_per_chunk,
        )

        def _spec_arr_ms(r: RequestSpec) -> float:
            return float(r.arrival_time_ms) if r.arrival_time_ms is not None else 0.0

        if is_wall_clock:
            pending: List[RequestSpec] = sorted(request_specs, key=lambda r: (_spec_arr_ms(r), r.req_id))
        else:
            pending = sorted(request_specs, key=lambda r: (r.arrival_step, r.req_id))

        active: Dict[int, _ActiveReqState] = {}
        prefilling: Dict[int, _PrefillingReqState] = {}
        completed: Dict[int, _ActiveReqState] = {}
        zombie_parents: Dict[int, int] = {}
        prefixed_owners: Dict[Tuple[Any, ...], int] = {}
        prefixed_dual_owners: Dict[Tuple[Any, ...], int] = {}
        prefixed_logits: Dict[Tuple[Any, ...], torch.Tensor] = {}
        prefixed_lens: Dict[Tuple[Any, ...], int] = {}
        last_tok_by_req: Dict[int, int] = {}

        # Active-only anchor refcounts (`rid in active`, NEVER counting dummy prefix owners or zombies)
        active_anchor_counts: Dict[int, int] = {}

        pending_fork_children: Dict[int, int] = {}
        for r in request_specs:
            if r.fork_parent_id is not None:
                pending_fork_children[r.fork_parent_id] = pending_fork_children.get(r.fork_parent_id, 0) + 1

        prefix_fanout = self._compute_prefix_fanout(request_specs)
        # Merge auto-detected LCP with explicit lazy `common_prefixes` (explicit takes precedence)
        common_prefixes = self._compute_common_prefixes(request_specs)
        common_prefixes.update(self.common_prefixes)

        if self.engine.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.engine.device)

        timings = {
            "prefill_ms": 0.0,
            "decode_ms": 0.0,
            "fork_ms": 0.0,
            "commit_ms": 0.0,
            "promote_ms": 0.0,
            "rollback_ms": 0.0,
            "async_promo_sync_ms": 0.0,
        }
        promotions_count = 0
        auto_promoted_prefixes = 0
        chunked_prefill_chunks = 0
        rollbacks_count = 0
        peak_vram_bytes = 0
        pending_promo_check = False
        cold_start_requests = 0
        prefix_hit_requests = 0
        published_prefixes = 0

        causal_publish_mode = any(bool(r.publish_prefixes) for r in request_specs)
        in_flight_publishes: Dict[Tuple[Any, ...], int] = {}

        # White-box controller counters (#11 §1.3 & §5)
        guard_a_crossover_blocks = 0
        guard_a_skirental_blocks = 0
        guard_b_vram_blocks = 0
        guard_b_pool_fasttracks = 0
        controller_decision_calls = 0
        controller_decision_ns_total = 0
        controller_total_ns_total = 0
        decode_steps_executed = 0

        cur_vram_util_frac = self._poll_live_vram_util_frac(eff_live_vram)
        max_live_vram_util_frac = float(cur_vram_util_frac)
        ema_promo_latency_ms = float(self.promo_latency_ms)
        frag_samples: List[Dict[str, Any]] = []
        frag_max_samples = 2000
        wall_perf_t0 = time.perf_counter()

        is_dualpage = self.engine.backend_name == "dualpage"
        tb_dp = self.engine.ttt_backend if is_dualpage else None
        C_chunk = int(cfg.chunk_size)
        sub_per_chunk = int(tb_dp.page_pool.subpages_per_chunk) if tb_dp is not None else 1
        ca_mode = str(getattr(cfg, "cost_aware_mode", "skirental"))
        dp_shadow_pages = tb_dp.page_pool.shadow_committed_pages if (tb_dp is not None and hasattr(tb_dp.page_pool, "shadow_committed_pages")) else None
        dp_pool_free_list = tb_dp.page_pool._free_list if tb_dp is not None else None
        dp_pool_cap = int(tb_dp.page_pool.pool_size) if tb_dp is not None else 0
        b2_used_cutoff = float(cfg.pool_fasttrack_threshold) * float(dp_pool_cap)
        vram_epoch: int = 0
        ctrl_epoch: int = 0
        last_ctrl_epoch: int = -1
        next_controller_wake_step: int = 0

        def _bank_regret_for_anchor(target_aid: int) -> None:
            """Bank elapsed Ski-Rental regret at old `cached_saved_ms` before `b_a` changes."""
            if not is_dualpage or ca_mode != "skirental" or cfg.promotion_policy != "cost_aware":
                return
            for st_r in active.values():
                if st_r.anchor_id == target_aid:
                    if st_r.cached_saved_committed_pages >= sub_per_chunk:
                        delta_steps = decode_steps_executed - st_r.last_regret_step
                        if delta_steps > 0 and st_r.cached_saved_ms > 0.0:
                            st_r.regret_ms += float(delta_steps) * st_r.cached_saved_ms
                    st_r.last_regret_step = decode_steps_executed

        def _sample_vram_event(*, force_epoch: bool = True) -> float:
            nonlocal cur_vram_util_frac, max_live_vram_util_frac, vram_epoch, ctrl_epoch
            old_u = cur_vram_util_frac
            new_u = self._poll_live_vram_util_frac(eff_live_vram)
            cur_vram_util_frac = new_u
            if new_u > max_live_vram_util_frac:
                max_live_vram_util_frac = new_u
            if force_epoch or abs(new_u - old_u) > 1e-4:
                vram_epoch += 1
                ctrl_epoch += 1
            return cur_vram_util_frac

        def _emit_event(event_tag: str, info: Optional[Dict[str, Any]] = None) -> None:
            if self.step_event_callback is not None:
                payload = {"step": step, "elapsed_ms": round((time.perf_counter() - wall_perf_t0) * 1000.0, 3)}
                if info:
                    payload.update(info)
                self.step_event_callback(event_tag, payload)

        def _record_frag_sample(cur_vram_b: int, *, force: bool = False) -> None:
            if not force and (step % self.frag_sample_interval_steps != 0):
                return
            if len(frag_samples) >= frag_max_samples:
                return
            frag_samples.append(
                sample_pool_fragmentation(
                    self.engine,
                    step=step,
                    elapsed_ms=(time.perf_counter() - wall_perf_t0) * 1000.0,
                    peak_vram_bytes=cur_vram_b,
                )
            )

        def _get_dp_committed_pages(rid: int) -> int:
            assert tb_dp is not None
            if hasattr(tb_dp, "get_shadow_committed_pages"):
                return int(tb_dp.get_shadow_committed_pages(rid))
            return int(tb_dp.get_num_committed_pages(rid))

        def _rebuild_active_anchor_counts() -> None:
            nonlocal ctrl_epoch
            if not is_dualpage or tb_dp is None:
                return
            for st_r in active.values():
                if ca_mode == "skirental":
                    if st_r.cached_saved_committed_pages >= sub_per_chunk:
                        delta_steps = decode_steps_executed - st_r.last_regret_step
                        if delta_steps > 0 and st_r.cached_saved_ms > 0.0:
                            st_r.regret_ms += float(delta_steps) * st_r.cached_saved_ms
                    st_r.last_regret_step = decode_steps_executed
            active_anchor_counts.clear()
            for r_id, st_r in active.items():
                aid = int(tb_dp.get_anchor_id(r_id))
                st_r.anchor_id = aid
                active_anchor_counts[aid] = active_anchor_counts.get(aid, 0) + 1
            ctrl_epoch += 1

        def _active_add_anchor(rid: int) -> None:
            nonlocal ctrl_epoch
            if not is_dualpage or tb_dp is None:
                return
            aid = int(tb_dp.get_anchor_id(rid))
            _bank_regret_for_anchor(aid)
            st_r = active.get(rid)
            if st_r is not None:
                st_r.anchor_id = aid
                st_r.last_regret_step = decode_steps_executed
            active_anchor_counts[aid] = active_anchor_counts.get(aid, 0) + 1
            ctrl_epoch += 1

        def _active_remove_anchor(rid: int) -> None:
            nonlocal ctrl_epoch
            if not is_dualpage or tb_dp is None:
                return
            st_r = active.get(rid)
            if st_r is not None and st_r.slot_id >= 0:
                aid = st_r.anchor_id
            else:
                try:
                    aid = int(tb_dp.get_anchor_id(rid))
                except Exception:
                    return
            _bank_regret_for_anchor(aid)
            cnt = active_anchor_counts.get(aid, 0) - 1
            if cnt <= 0:
                active_anchor_counts.pop(aid, None)
            else:
                active_anchor_counts[aid] = cnt
            ctrl_epoch += 1

        def _record_terminal_block_outcome(st: _ActiveReqState) -> None:
            nonlocal guard_a_crossover_blocks, guard_a_skirental_blocks, guard_b_vram_blocks
            if not is_dualpage or st.ever_promoted:
                return
            # Preserve Guard B1 attribution even under Oracle where rem_steps shrinks near completion
            if st.ever_vram_blocked:
                guard_b_vram_blocks += 1
                return
            if not st.last_block_reason:
                return
            reason = st.last_block_reason
            if reason in ("guard_a_crossover", "crossover_guard"):
                guard_a_crossover_blocks += 1
            elif reason in ("guard_a_skirental", "guard_a_oracle", "amortization_guard"):
                guard_a_skirental_blocks += 1
            elif reason in ("guard_b_vram_block", "vram_guard"):
                guard_b_vram_blocks += 1

        def _release_req_ckpt(st: _ActiveReqState) -> None:
            if st.rollback_ckpt is not None:
                if hasattr(self.engine, "release_rollback_checkpoint"):
                    self.engine.release_rollback_checkpoint(st.rollback_ckpt)
                elif hasattr(self.engine.ttt_backend, "release_snapshot"):
                    self.engine.ttt_backend.release_snapshot(st.spec.req_id)
                st.rollback_ckpt = None

        def _capture_req_ckpt(st: _ActiveReqState) -> None:
            _release_req_ckpt(st)
            rid = st.spec.req_id
            if is_dualpage and ca_mode == "skirental" and st.cached_saved_committed_pages >= sub_per_chunk:
                delta_steps = decode_steps_executed - st.last_regret_step
                if delta_steps > 0 and st.cached_saved_ms > 0.0:
                    st.regret_ms += float(delta_steps) * st.cached_saved_ms
                st.last_regret_step = decode_steps_executed
            if hasattr(self.engine, "capture_rollback_checkpoint"):
                st.rollback_ckpt = self.engine.capture_rollback_checkpoint(rid)
            elif hasattr(self.engine.ttt_backend, "snapshot_request"):
                self.engine.ttt_backend.snapshot_request(rid)
                st.rollback_ckpt = ("legacy_snapshot", rid)
            st.rollback_ckpt_step = int(st.generated_tokens)
            st.rollback_ckpt_next_token = int(st.next_token)
            st.rollback_ckpt_regret_ms = float(st.regret_ms)
            st.rollback_ckpt_ever_promoted = bool(st.ever_promoted)
            st.rollback_ckpt_ever_vram_blocked = bool(st.ever_vram_blocked)
            if is_dualpage and tb_dp is not None:
                st.saved_rollback_pages = _get_dp_committed_pages(rid)

        def _resolve_t_ckpt(spec: RequestSpec) -> int:
            assert spec.rollback_at_step is not None
            rb_at = int(spec.rollback_at_step)
            rb_steps = int(spec.rollback_steps)
            if rb_steps <= 0:
                return 1
            return max(1, rb_at - rb_steps)

        def _execute_sync_promotion(rid: int, m_chunks: int) -> Tuple[bool, float]:
            """Execute synchronous Dual -> Primal promotion and update anchor counts & RLS/EMA."""
            nonlocal promotions_count, ema_promo_latency_ms, ctrl_epoch
            assert tb_dp is not None
            old_aid = int(tb_dp.get_anchor_id(rid))
            _bank_regret_for_anchor(old_aid)
            pt0 = self._now_ms()
            new_aid = int(tb_dp.promote_to_primal(rid))
            pt1 = self._now_ms()
            dt_p = max(0.0, pt1 - pt0)
            timings["promote_ms"] += dt_p
            promotions_count += 1

            # Immediately decrement old_aid & increment new_aid for active requests (#3-H3)
            if rid in active:
                old_cnt = active_anchor_counts.get(old_aid, 1) - 1
                if old_cnt <= 0:
                    active_anchor_counts.pop(old_aid, None)
                else:
                    active_anchor_counts[old_aid] = old_cnt
                active_anchor_counts[new_aid] = active_anchor_counts.get(new_aid, 0) + 1

            st_p = active.get(rid)
            if st_p is not None:
                st_p.anchor_id = new_aid
                st_p.regret_ms = 0.0
                st_p.last_regret_step = decode_steps_executed
                st_p.ever_promoted = True
                st_p.last_block_reason = ""
                st_p.cached_saved_committed_pages = -1
                st_p.cached_vram_block_epoch = -1

            if eff_cal_amort and dt_p > 0.0:
                ema_promo_latency_ms = 0.7 * ema_promo_latency_ms + 0.3 * dt_p
                promo_est.update(m_chunks, dt_p)
            ctrl_epoch += 1
            if eff_live_vram:
                _sample_vram_event()
            return True, dt_p

        def _run_guard_b2_fasttrack(incoming_need_subpages: int = 0) -> int:
            """Guard B2: Dual page pool emergency fast-track (>= 3*C only, longest chain first)."""
            nonlocal guard_b_pool_fasttracks, controller_total_ns_total, controller_decision_ns_total
            nonlocal controller_decision_calls
            if (
                not is_dualpage
                or tb_dp is None
                or cfg.promotion_policy != "cost_aware"
                or not cfg.enable_pool_fasttrack_guard
                or (not active and not prefilling)
            ):
                return 0

            pool = tb_dp.page_pool
            cap = int(pool.pool_size)
            if cap <= 0:
                return 0
            thresh = float(cfg.pool_fasttrack_threshold)
            min_chunks = int(cfg.pool_fasttrack_min_chunks)
            min_toks = min_chunks * C_chunk
            need_in = max(0, int(incoming_need_subpages))

            t_b2_0 = time.perf_counter_ns()
            # Pre-admission emergency triggers ONLY when `used + incoming_need > cap`;
            # post-commit / post-step triggers when `u_pool >= thresh`.
            if need_in > 0:
                if (int(pool.num_used_pages) + need_in) <= cap:
                    controller_total_ns_total += time.perf_counter_ns() - t_b2_0
                    return 0
            else:
                if pool.pool_util_frac < thresh:
                    controller_total_ns_total += time.perf_counter_ns() - t_b2_0
                    return 0

            promoted_here = 0
            while True:
                u_pool = pool.pool_util_frac
                still_pressure = (
                    ((int(pool.num_used_pages) + need_in) > cap or u_pool >= thresh)
                    if need_in > 0
                    else (u_pool >= thresh)
                )
                if not still_pressure:
                    break

                # Rank eligible Dual candidates (`committed_tokens >= 3*C`) across active & prefilling
                cands: List[Tuple[int, int, int]] = []
                for r_id in active:
                    m_p = _get_dp_committed_pages(r_id)
                    m_c = m_p // sub_per_chunk
                    c_toks = m_c * C_chunk
                    if c_toks >= min_toks:
                        cands.append((c_toks, -r_id, m_c))
                for r_id in prefilling:
                    m_p = _get_dp_committed_pages(r_id)
                    m_c = m_p // sub_per_chunk
                    c_toks = m_c * C_chunk
                    if c_toks >= min_toks:
                        cands.append((c_toks, -r_id, m_c))
                if not cands:
                    break
                cands.sort(reverse=True)
                best_toks, neg_rid, best_chunks = cands[0]
                best_rid = -neg_rid

                dec_t0 = time.perf_counter_ns()
                # Confirm via config Guard B2 decision API
                ok_b2, _ = cfg.evaluate_skirental_decision(
                    committed_tokens=best_toks,
                    regret_ms=0.0,
                    saved_ms_per_step=0.0,
                    t_promo_ms=0.0,
                    vram_util_frac=0.0,
                    pool_util_frac=max(u_pool, thresh),
                    shared_conv=getattr(tb_dp, "shared_conv", True),
                )
                controller_decision_ns_total += time.perf_counter_ns() - dec_t0
                controller_decision_calls += 1
                if not ok_b2:
                    break

                # Exclude GPU materialization from CPU controller overhead timing
                controller_total_ns_total += time.perf_counter_ns() - t_b2_0
                _execute_sync_promotion(best_rid, best_chunks)
                guard_b_pool_fasttracks += 1
                promoted_here += 1
                t_b2_0 = time.perf_counter_ns()

            controller_total_ns_total += time.perf_counter_ns() - t_b2_0
            if promoted_here > 0:
                _emit_event(
                    "guard_b2_pool_fasttrack",
                    {
                        "fasttracked": promoted_here,
                        "total_fasttracks": guard_b_pool_fasttracks,
                        "pool_util_frac": round(pool.pool_util_frac, 4),
                    },
                )
            return promoted_here

        def _maybe_free_or_defer_parent(rid: int) -> None:
            rem_children = pending_fork_children.get(rid, 0)
            if rem_children > 0:
                zombie_parents[rid] = rem_children
            else:
                self.engine.free_request(rid)
                if eff_live_vram:
                    _sample_vram_event()

        def _consume_fork_child(parent_id: int) -> None:
            rem = pending_fork_children.get(parent_id, 0) - 1
            if rem <= 0:
                pending_fork_children.pop(parent_id, None)
                if parent_id in zombie_parents:
                    zombie_parents.pop(parent_id, None)
                    self.engine.free_request(parent_id)
                    if eff_live_vram:
                        _sample_vram_event()
            else:
                pending_fork_children[parent_id] = rem
                if parent_id in zombie_parents:
                    zombie_parents[parent_id] = rem

        def _register_prefix_owner(
            key_t: Tuple[Any, ...],
            owner_id: int,
            p_res: Dict[str, Any],
            *,
            meets_auto: bool = False,
        ) -> None:
            nonlocal auto_promoted_prefixes
            prefixed_owners[key_t] = owner_id
            prefixed_logits[key_t] = p_res["logits"]
            prefixed_lens[key_t] = int(p_res["prefix_len"])
            if is_dualpage and tb_dp is not None and hasattr(tb_dp, "anchor_pool"):
                aid, _ = tb_dp.anchor_pool.lookup_longest_prefix(key_t)
                if aid == 0:
                    prefixed_dual_owners[key_t] = owner_id
                elif meets_auto:
                    auto_promoted_prefixes += 1

        def _sync_evicted_prefix_maps(evicted_keys: Sequence[Tuple[Any, ...]]) -> None:
            for ek in evicted_keys:
                prefixed_owners.pop(ek, None)
                prefixed_dual_owners.pop(ek, None)
                prefixed_logits.pop(ek, None)
                prefixed_lens.pop(ek, None)

        def _publish_prefix_from_req(
            rid: int,
            pub_key: Tuple[Any, ...],
            pub_len: int,
            logits: torch.Tensor,
        ) -> None:
            nonlocal published_prefixes, auto_promoted_prefixes
            in_flight_publishes.pop(pub_key, None)
            if not hasattr(self.engine, "publish_prefix_from_request"):
                return
            meets_auto = (
                self.auto_promote_shared_prefix
                and pub_len >= self.auto_promote_min_prefix_len
            )
            force_mat = (cfg.promotion_policy != "always_dual") or meets_auto
            pub_res = self.engine.publish_prefix_from_request(
                rid,
                pub_key,
                pub_len,
                force_materialize_anchor=force_mat,
                logits=logits,
            )
            _sync_evicted_prefix_maps(pub_res.get("evicted_keys", ()))
            prefixed_logits[pub_key] = logits.detach().clone()
            prefixed_lens[pub_key] = int(pub_res.get("prefix_len", pub_len))
            if not pub_res.get("already_cached", False):
                published_prefixes += 1
                if is_dualpage and pub_res.get("materialized", False):
                    auto_promoted_prefixes += 1
            if eff_live_vram:
                _sample_vram_event()

        def _attach_prefix_with_policy(
            key_t: Tuple[Any, ...],
            p_ids: List[int],
            owner_id: int,
        ) -> None:
            meets_auto = (
                self.auto_promote_shared_prefix
                and len(p_ids) >= self.auto_promote_min_prefix_len
                and prefix_fanout.get(key_t, 0) >= self.auto_promote_min_fanout
            )
            force_mat = (cfg.promotion_policy != "always_dual") or meets_auto
            t0 = self._now_ms()
            attach_kwargs: Dict[str, Any] = {
                "owner_req_id": owner_id,
                "force_materialize_anchor": force_mat,
            }
            if getattr(self.engine, "_supports_detach_owner", False):
                attach_kwargs["detach_owner"] = True
            p_res = self.engine.attach_shared_prefix(
                key_t,
                torch.tensor(p_ids, device=self.engine.device, dtype=torch.long),
                **attach_kwargs,
            )
            t1 = self._now_ms()
            timings["prefill_ms"] += t1 - t0
            _register_prefix_owner(key_t, owner_id, p_res, meets_auto=meets_auto)
            if eff_live_vram:
                _sample_vram_event()

        def _finalize_admitted(
            spec: RequestSpec,
            arrival_sim_t: float,
            admit_t: float,
            first_t: float,
            next_tok: int,
            *,
            chunks_executed: int = 0,
        ) -> None:
            nonlocal pending_promo_check
            saved_pages = _get_dp_committed_pages(spec.req_id) if is_dualpage else None
            if saved_pages is not None and saved_pages > 0:
                pending_promo_check = True

            dp_slot = int(tb_dp.get_slot_id(spec.req_id)) if (is_dualpage and tb_dp is not None) else -1
            dp_aid = int(tb_dp.get_anchor_id(spec.req_id)) if (is_dualpage and tb_dp is not None) else 0
            st = _ActiveReqState(
                spec=spec,
                next_token=next_tok,
                generated_tokens=1,
                arrival_sim_ms=arrival_sim_t,
                admit_time_ms=admit_t,
                first_token_time_ms=first_t,
                last_token_time_ms=first_t,
                prefill_chunks_executed=int(chunks_executed),
                saved_rollback_pages=saved_pages,
                slot_id=dp_slot,
                anchor_id=dp_aid,
            )
            active[spec.req_id] = st
            _active_add_anchor(spec.req_id)
            last_tok_by_req[spec.req_id] = next_tok

            # Capture rollback checkpoint ONLY when rollback_at_step is explicitly scheduled
            # and t_ckpt == 1 (rb == 0 -> NEVER calls snapshot_request; cow_snapshot_bytes_peak == 0!)
            if spec.rollback_at_step is not None and _resolve_t_ckpt(spec) == 1:
                _capture_req_ckpt(st)

            if eff_live_vram:
                _sample_vram_event()

            # Post-admit Guard B2 check if newly committed Dual pages pushed u_pool >= 0.75
            if saved_pages is not None and saved_pages > 0:
                _run_guard_b2_fasttrack(incoming_need_subpages=0)

            if st.generated_tokens >= spec.max_new_tokens and spec.rollback_at_step is None:
                _record_terminal_block_outcome(st)
                _release_req_ckpt(st)
                _active_remove_anchor(spec.req_id)
                completed[spec.req_id] = active.pop(spec.req_id)
                _maybe_free_or_defer_parent(spec.req_id)

        # Eagerly prefill prefixes in `default_prefix_ids` ONLY when non-empty
        # (`default_prefix_ids=None` enables pure lazy prefix mounting on first arrival!)
        for p_key, p_ids in self.default_prefix_ids.items():
            owner_id = -1 - len(prefixed_owners)
            _attach_prefix_with_policy(p_key, list(p_ids), owner_id)

        step = 0
        extra_chunk_steps = 0
        if self.chunked_suffix_prefill_tokens > 0:
            extra_chunk_steps = sum(
                (len(r.prompt_ids) + self.chunked_suffix_prefill_tokens - 1)
                // self.chunked_suffix_prefill_tokens
                for r in request_specs
                if r.prompt_ids
            )
        base_work_steps = sum(max(1, r.max_new_tokens + r.rollback_steps + 2) for r in request_specs)
        if is_wall_clock:
            max_guard_steps = 2 * base_work_steps + extra_chunk_steps + 4 * len(request_specs) + 256
        else:
            max_guard_steps = (
                base_work_steps
                + max((r.arrival_step for r in request_specs), default=0)
                + extra_chunk_steps
                + 64
            )

        run_start_ms = self._now_ms()
        clock_offset_ms = 0.0
        idle_fast_forward_ms = 0.0

        def _sim_now_ms() -> float:
            return (self._now_ms() - run_start_ms) + clock_offset_ms

        try:
            while (pending or prefilling or active) and step < max_guard_steps:
                # Fast-forward empty arrival gaps (DES idle fast-forward: zero paid GPU sleep)
                if not active and not prefilling and pending:
                    if is_wall_clock:
                        cur_sim = _sim_now_ms()
                        next_arr_ms = min(_spec_arr_ms(r) for r in pending)
                        if next_arr_ms > cur_sim:
                            delta_ff = next_arr_ms - cur_sim
                            clock_offset_ms += delta_ff
                            idle_fast_forward_ms += delta_ff
                    else:
                        next_arr = min(r.arrival_step for r in pending)
                        if next_arr > step:
                            step = next_arr

                # 1) Admit arriving requests up to max_concurrency
                sim_now = _sim_now_ms() if is_wall_clock else 0.0
                ready_forks: List[RequestSpec] = []
                ready_normal: List[RequestSpec] = []
                deferred: List[RequestSpec] = []
                for spec in pending:
                    if is_wall_clock:
                        if _spec_arr_ms(spec) > sim_now:
                            deferred.append(spec)
                            continue
                    else:
                        if spec.arrival_step > step:
                            deferred.append(spec)
                            continue
                    if spec.fork_parent_id is not None:
                        parent_ready = (spec.fork_parent_id in active) or (spec.fork_parent_id in zombie_parents)
                        if parent_ready:
                            ready_forks.append(spec)
                        else:
                            deferred.append(spec)
                    else:
                        ready_normal.append(spec)

                still_pending: List[RequestSpec] = []
                deferred_pub_keys: set[Tuple[Any, ...]] = set()
                for spec in (ready_forks + ready_normal):
                    in_flight = len(active) + len(prefilling)
                    if in_flight >= self.max_concurrency:
                        still_pending.append(spec)
                        if spec.publish_prefixes:
                            for _, pk_p in spec.publish_prefixes:
                                deferred_pub_keys.add(_normalize_prefix_key(pk_p))
                        continue

                    if is_wall_clock:
                        admit_t = _sim_now_ms()
                        arr_sim_t = _spec_arr_ms(spec)
                    else:
                        admit_t = self._now_ms()
                        arr_sim_t = admit_t

                    if spec.fork_parent_id is not None:
                        if is_dualpage and tb_dp is not None:
                            _run_guard_b2_fasttrack(incoming_need_subpages=2)
                        parent_tok = last_tok_by_req[spec.fork_parent_id]
                        t0 = self._now_ms()
                        self.engine.fork_request(spec.fork_parent_id, spec.req_id)
                        t1 = self._now_ms()
                        timings["fork_ms"] += t1 - t0
                        _consume_fork_child(spec.fork_parent_id)
                        first_t = (t1 - run_start_ms) + clock_offset_ms if is_wall_clock else t1
                        _finalize_admitted(spec, arr_sim_t, admit_t, first_t, parent_tok, chunks_executed=0)
                    elif causal_publish_mode and getattr(self.engine, "shared_kv_cache", None) is not None:
                        p_key = _normalize_prefix_key(spec.prefix_key) if spec.prefix_key is not None else None
                        prompt_list = list(spec.prompt_ids) if spec.prompt_ids is not None else [1, 2, 3, 4]
                        skv = self.engine.shared_kv_cache
                        assert skv is not None

                        # Causal in-flight prefix coalescing: wait if publisher is currently prefilling `p_key`
                        if (
                            p_key is not None
                            and not skv.has_prefix(p_key)
                            and (p_key in in_flight_publishes or p_key in deferred_pub_keys)
                        ):
                            still_pending.append(spec)
                            if spec.publish_prefixes:
                                for _, pk_p in spec.publish_prefixes:
                                    deferred_pub_keys.add(_normalize_prefix_key(pk_p))
                            continue

                        is_cache_hit = p_key is not None and skv.has_prefix(p_key)
                        if is_cache_hit:
                            assert p_key is not None
                            prefix_hit_requests += 1
                            bound_p_key: Optional[Tuple[Any, ...]] = p_key
                            bound_p_len = int(skv.prefix_len_map[p_key])
                            suf_ids = prompt_list[bound_p_len:]
                        else:
                            cold_start_requests += 1
                            bound_p_key = None
                            bound_p_len = 0
                            suf_ids = prompt_list

                        # Collect causal publish targets strictly after `bound_p_len`
                        pub_map: Dict[int, Tuple[Any, ...]] = {}
                        if spec.publish_prefixes:
                            for p_len_raw, pk_raw in spec.publish_prefixes:
                                plen_i = int(p_len_raw)
                                pk_n = _normalize_prefix_key(pk_raw)
                                if (
                                    plen_i > bound_p_len
                                    and plen_i <= len(prompt_list)
                                    and not skv.has_prefix(pk_n)
                                ):
                                    pub_map[plen_i] = pk_n
                        # Re-cache evicted prefix on LRU miss if its length is C-aligned
                        if (
                            not is_cache_hit
                            and p_key is not None
                            and p_key in common_prefixes
                        ):
                            cp_len = len(common_prefixes[p_key])
                            if (
                                cp_len > 0
                                and cp_len <= len(prompt_list)
                                and (cp_len % C_chunk == 0)
                                and cp_len not in pub_map
                                and not skv.has_prefix(p_key)
                            ):
                                pub_map[cp_len] = p_key
                        req_pubs = sorted(pub_map.items(), key=lambda kv: kv[0])

                        # Pre-admission Guard B2 emergency check for DualPage
                        if is_dualpage and tb_dp is not None:
                            suf_len_est = len(suf_ids)
                            if self.chunked_suffix_prefill_tokens > 0 and suf_len_est > 0:
                                est_need = min(sub_per_chunk + 2, (suf_len_est // C_chunk) * sub_per_chunk + 2)
                            else:
                                est_need = (suf_len_est // C_chunk) * sub_per_chunk + 2
                            _run_guard_b2_fasttrack(incoming_need_subpages=est_need)

                        self.engine.register_request(spec.req_id, prefix_key=bound_p_key)

                        if len(suf_ids) > 0:
                            if self.chunked_suffix_prefill_tokens > 0:
                                for _, pk_p in req_pubs:
                                    in_flight_publishes[pk_p] = spec.req_id
                                prefilling[spec.req_id] = _PrefillingReqState(
                                    spec=spec,
                                    suffix_ids=suf_ids,
                                    offset=0,
                                    arrival_sim_ms=arr_sim_t,
                                    admit_time_ms=admit_t,
                                    bound_prefix_len=bound_p_len,
                                    pending_publishes=list(req_pubs),
                                )
                                continue
                            # Non-chunked causal path: segment at exact publish boundaries
                            if req_pubs and hasattr(self.engine, "prefill_suffix_chunk"):
                                cur_off = 0
                                logits = None
                                t0 = self._now_ms()
                                for pub_len_i, pub_key_i in req_pubs:
                                    seg_end = pub_len_i - bound_p_len
                                    if seg_end > cur_off:
                                        seg_t = torch.tensor(
                                            suf_ids[cur_off:seg_end],
                                            device=self.engine.device,
                                            dtype=torch.long,
                                        )
                                        is_fin_seg = seg_end >= len(suf_ids)
                                        logits = self.engine.prefill_suffix_chunk(
                                            seg_t,
                                            req_id=spec.req_id,
                                            is_final_chunk=is_fin_seg,
                                            use_prefill_cuda_graph=eff_use_prefill_cg,
                                        )
                                        cur_off = seg_end
                                        _publish_prefix_from_req(spec.req_id, pub_key_i, pub_len_i, logits)
                                if cur_off < len(suf_ids):
                                    seg_t = torch.tensor(
                                        suf_ids[cur_off:],
                                        device=self.engine.device,
                                        dtype=torch.long,
                                    )
                                    logits = self.engine.prefill_suffix_chunk(
                                        seg_t,
                                        req_id=spec.req_id,
                                        is_final_chunk=True,
                                        use_prefill_cuda_graph=eff_use_prefill_cg,
                                    )
                                t1 = self._now_ms()
                                timings["prefill_ms"] += t1 - t0
                                assert logits is not None
                            else:
                                t0 = self._now_ms()
                                logits = self.engine.prefill(
                                    torch.tensor(suf_ids, device=self.engine.device, dtype=torch.long),
                                    req_id=spec.req_id,
                                )
                                t1 = self._now_ms()
                                timings["prefill_ms"] += t1 - t0
                            _emit_event("prefill_spike", {"req_id": spec.req_id, "tokens": len(suf_ids)})
                        else:
                            assert bound_p_key is not None
                            logits = prefixed_logits[bound_p_key]
                            t1 = self._now_ms()

                        next_tok = int(torch.argmax(logits[0]).item())
                        first_t = (t1 - run_start_ms) + clock_offset_ms if is_wall_clock else t1
                        _finalize_admitted(spec, arr_sim_t, admit_t, first_t, next_tok, chunks_executed=0)
                    else:
                        p_key = _normalize_prefix_key(spec.prefix_key) if spec.prefix_key is not None else None
                        prompt_list = list(spec.prompt_ids) if spec.prompt_ids is not None else [1, 2, 3, 4]
                        # Lazy shared-prefix mount on first request using `p_key`
                        if (
                            p_key is not None
                            and p_key not in prefixed_owners
                            and getattr(self.engine, "shared_kv_cache", None) is not None
                        ):
                            attach_ids = common_prefixes.get(p_key, prompt_list)
                            if attach_ids:
                                owner_id = -1000 - len(prefixed_owners)
                                _attach_prefix_with_policy(p_key, attach_ids, owner_id)

                        # Estimate incoming Dual subpage demand for pre-admission Guard B2 emergency
                        if is_dualpage and tb_dp is not None:
                            p_len_est = prefixed_lens.get(p_key, 0) if p_key is not None else 0
                            suf_len_est = (
                                max(0, len(prompt_list) - p_len_est)
                                if (p_key is not None and p_key in prefixed_owners)
                                else len(prompt_list)
                            )
                            if self.chunked_suffix_prefill_tokens > 0 and suf_len_est > 0:
                                est_need = min(sub_per_chunk + 2, (suf_len_est // C_chunk) * sub_per_chunk + 2)
                            else:
                                est_need = (suf_len_est // C_chunk) * sub_per_chunk + 2
                            _run_guard_b2_fasttrack(incoming_need_subpages=est_need)

                        if (
                            p_key is not None
                            and p_key in prefixed_dual_owners
                            and getattr(self.engine, "shared_kv_cache", None) is not None
                        ):
                            prefix_hit_requests += 1
                            t0 = self._now_ms()
                            self.engine.fork_request(prefixed_dual_owners[p_key], spec.req_id)
                            t1 = self._now_ms()
                            timings["fork_ms"] += t1 - t0
                        else:
                            if (
                                p_key is not None
                                and p_key in prefixed_owners
                                and getattr(self.engine, "shared_kv_cache", None) is not None
                            ):
                                prefix_hit_requests += 1
                            else:
                                cold_start_requests += 1
                            self.engine.register_request(spec.req_id, prefix_key=p_key)

                        if (
                            p_key is not None
                            and p_key in prefixed_owners
                            and getattr(self.engine, "shared_kv_cache", None) is not None
                        ):
                            p_len = prefixed_lens[p_key]
                            if len(prompt_list) > p_len:
                                suffix_ids = prompt_list[p_len:]
                                # Route ALL positive-length suffixes through Sarathi-Serve chunked prefill
                                # when `chunked_suffix_prefill_tokens > 0` (keeps tail <= 256 inside Prefill CG!)
                                if self.chunked_suffix_prefill_tokens > 0:
                                    prefilling[spec.req_id] = _PrefillingReqState(
                                        spec=spec,
                                        suffix_ids=suffix_ids,
                                        offset=0,
                                        arrival_sim_ms=arr_sim_t,
                                        admit_time_ms=admit_t,
                                        bound_prefix_len=p_len,
                                    )
                                    continue
                                t0 = self._now_ms()
                                logits = self.engine.prefill(
                                    torch.tensor(suffix_ids, device=self.engine.device, dtype=torch.long),
                                    req_id=spec.req_id,
                                )
                                t1 = self._now_ms()
                                timings["prefill_ms"] += t1 - t0
                                _emit_event("prefill_spike", {"req_id": spec.req_id, "tokens": len(suffix_ids)})
                            else:
                                logits = prefixed_logits[p_key]
                                t1 = self._now_ms()
                        else:
                            if self.chunked_suffix_prefill_tokens > 0 and len(prompt_list) > 0:
                                prefilling[spec.req_id] = _PrefillingReqState(
                                    spec=spec,
                                    suffix_ids=prompt_list,
                                    offset=0,
                                    arrival_sim_ms=arr_sim_t,
                                    admit_time_ms=admit_t,
                                    bound_prefix_len=0,
                                )
                                continue
                            t0 = self._now_ms()
                            logits = self.engine.prefill(
                                torch.tensor(prompt_list, device=self.engine.device, dtype=torch.long),
                                req_id=spec.req_id,
                            )
                            t1 = self._now_ms()
                            timings["prefill_ms"] += t1 - t0
                            _emit_event("prefill_spike", {"req_id": spec.req_id, "tokens": len(prompt_list)})

                        next_tok = int(torch.argmax(logits[0]).item())
                        first_t = (t1 - run_start_ms) + clock_offset_ms if is_wall_clock else t1
                        _finalize_admitted(spec, arr_sim_t, admit_t, first_t, next_tok, chunks_executed=0)

                pending = still_pending + deferred

                # 1b) Sarathi-Serve FIFO chunked suffix prefill bounded by `max_prefill_tokens_per_step`
                if prefilling:
                    c_tok = self.chunked_suffix_prefill_tokens
                    step_tok_budget = self.max_prefill_tokens_per_step
                    max_chunks_this_step = (
                        max(1, step_tok_budget // max(1, c_tok)) if step_tok_budget > 0 else 0
                    )
                    tokens_used_this_step = 0
                    chunks_this_step = 0
                    for rid in list(prefilling.keys()):
                        if step_tok_budget > 0 and (
                            tokens_used_this_step >= step_tok_budget
                            or chunks_this_step >= max_chunks_this_step
                        ):
                            break
                        pf = prefilling[rid]
                        rem_tok = len(pf.suffix_ids) - pf.offset
                        take = min(c_tok, rem_tok)
                        if step_tok_budget > 0:
                            take = min(take, step_tok_budget - tokens_used_this_step)
                        if pf.pending_publishes:
                            dist_to_pub = pf.pending_publishes[0][0] - (pf.bound_prefix_len + pf.offset)
                            if dist_to_pub > 0:
                                take = min(take, dist_to_pub)
                        if take <= 0:
                            break
                        end = pf.offset + take
                        is_final = end >= len(pf.suffix_ids)
                        chunk_t = torch.tensor(
                            pf.suffix_ids[pf.offset : end],
                            device=self.engine.device,
                            dtype=torch.long,
                        )
                        prev_m_pf = _get_dp_committed_pages(rid) if is_dualpage else 0
                        # Emergency B2 check before a chunked prefill commit boundary
                        if is_dualpage and tb_dp is not None:
                            _run_guard_b2_fasttrack(incoming_need_subpages=sub_per_chunk + 2)

                        t0 = self._now_ms()
                        if hasattr(self.engine, "prefill_suffix_chunk"):
                            if getattr(self.engine, "_supports_prefill_cg", False):
                                logits = self.engine.prefill_suffix_chunk(
                                    chunk_t,
                                    req_id=rid,
                                    is_final_chunk=is_final,
                                    use_prefill_cuda_graph=eff_use_prefill_cg,
                                )
                            else:
                                logits = self.engine.prefill_suffix_chunk(
                                    chunk_t,
                                    req_id=rid,
                                    is_final_chunk=is_final,
                                )
                        else:
                            logits = self.engine.prefill(chunk_t, req_id=rid)
                        t1 = self._now_ms()
                        timings["prefill_ms"] += t1 - t0
                        _emit_event("prefill_spike", {"req_id": rid, "tokens": take, "chunked": True})
                        chunked_prefill_chunks += 1
                        pf.chunks_executed += 1
                        pf.offset = end
                        tokens_used_this_step += take
                        chunks_this_step += 1

                        # Causal prefix publication at exact C-aligned boundaries (zero double prefill)
                        cur_total_len = pf.bound_prefix_len + pf.offset
                        while pf.pending_publishes and pf.pending_publishes[0][0] <= cur_total_len:
                            pub_len_i, pub_key_i = pf.pending_publishes.pop(0)
                            if pub_len_i == cur_total_len:
                                _publish_prefix_from_req(rid, pub_key_i, pub_len_i, logits)
                            else:
                                in_flight_publishes.pop(pub_key_i, None)

                        if is_dualpage and tb_dp is not None:
                            cur_m_pf = _get_dp_committed_pages(rid)
                            if cur_m_pf > prev_m_pf:
                                pending_promo_check = True
                                if cfg.promotion_policy == "cost_aware":
                                    m_chunks_pf = cur_m_pf // sub_per_chunk
                                    committed_tokens_pf = m_chunks_pf * C_chunk
                                    rem_prefill_tokens = len(pf.suffix_ids) - pf.offset
                                    t_mem = cfg.internal_t_star_bw(
                                        for_memory=True,
                                        shared_conv=getattr(tb_dp, "shared_conv", True),
                                    )
                                    if (
                                        committed_tokens_pf >= t_mem
                                        and rem_prefill_tokens >= (C_chunk // 2)
                                    ):
                                        _execute_sync_promotion(rid, m_chunks_pf)
                                _run_guard_b2_fasttrack(incoming_need_subpages=0)

                        if is_final:
                            prefilling.pop(rid)
                            for _, pk_rem in pf.pending_publishes:
                                in_flight_publishes.pop(pk_rem, None)
                            next_tok = int(torch.argmax(logits[0]).item())
                            first_t = (t1 - run_start_ms) + clock_offset_ms if is_wall_clock else t1
                            _finalize_admitted(
                                pf.spec,
                                pf.arrival_sim_ms,
                                pf.admit_time_ms,
                                first_t,
                                next_tok,
                                chunks_executed=pf.chunks_executed,
                            )

                # 2) Execute one batched decode step across all active requests (CG unlocked!)
                did_promo_or_rb = False
                if active:
                    batch_ids = list(active.keys())
                    # Pre-decode Guard B2 emergency check before ensure_staging_capacity allocates subpages
                    if (
                        is_dualpage
                        and tb_dp is not None
                        and cfg.promotion_policy == "cost_aware"
                        and cfg.enable_pool_fasttrack_guard
                    ):
                        need_decode_subs = 0
                        p_size_dp = tb_dp.page_pool.page_size
                        for rid_d in batch_ids:
                            meta_d = tb_dp._get_meta(rid_d)
                            sl_d = meta_d.slot_id
                            comm_d = int(tb_dp.page_pool.shadow_committed_pages[sl_d])
                            pos_d = int(tb_dp.page_pool.shadow_chunk_pos[sl_d])
                            extra_d = ((pos_d // p_size_dp) + 2) if sub_per_chunk > 1 else 2
                            needed_d = comm_d + extra_d
                            if needed_d > len(meta_d.assigned_pages):
                                need_decode_subs += needed_d - len(meta_d.assigned_pages)
                        if need_decode_subs > 0:
                            _run_guard_b2_fasttrack(incoming_need_subpages=need_decode_subs)

                    tok_batch = torch.tensor(
                        [active[rid].next_token for rid in batch_ids],
                        device=self.engine.device,
                        dtype=torch.long,
                    )
                    prev_committed_map: Dict[int, int] = {}
                    if is_dualpage:
                        for rid in batch_ids:
                            prev_committed_map[rid] = _get_dp_committed_pages(rid)

                    t0 = self._now_ms()
                    logits_batch = self.engine.decode_step(
                        tok_batch, batch_ids, use_cuda_graph=eff_use_cg
                    )
                    t1 = self._now_ms()
                    step_dt = max(0.0, t1 - t0)
                    timings["decode_ms"] += step_dt
                    decode_steps_executed += 1
                    t1_coord = (t1 - run_start_ms) + clock_offset_ms if is_wall_clock else t1

                    next_toks = torch.argmax(logits_batch, dim=-1).tolist()
                    any_commit = False
                    for i, rid in enumerate(batch_ids):
                        st = active[rid]
                        itl_dt = max(0.0, t1_coord - st.last_token_time_ms)
                        st.next_token = int(next_toks[i])
                        st.generated_tokens += 1
                        st.step_latencies_ms.append(step_dt)
                        st.itl_latencies_ms.append(itl_dt)
                        st.last_token_time_ms = t1_coord
                        last_tok_by_req[rid] = st.next_token
                        if is_dualpage:
                            cur_c = _get_dp_committed_pages(rid)
                            if cur_c > prev_committed_map[rid]:
                                any_commit = True
                        # Capture pre-speculation rollback checkpoint at exact `t_ckpt` (> 1)
                        if (
                            not st.did_rollback
                            and st.spec.rollback_at_step is not None
                            and st.rollback_ckpt is None
                            and st.generated_tokens == _resolve_t_ckpt(st.spec)
                        ):
                            _capture_req_ckpt(st)

                    # 3) Live Dual -> Primal promotion controller (Ski-Rental / Oracle + Guard B1/B2)
                    if is_dualpage and tb_dp is not None and cfg.promotion_policy != "always_dual":
                        prev_promos = promotions_count
                        if cfg.promotion_policy == "cost_aware":
                            t_ctrl_0 = time.perf_counter_ns()
                            b2_triggered = (
                                cfg.enable_pool_fasttrack_guard
                                and dp_pool_free_list is not None
                                and (dp_pool_cap - len(dp_pool_free_list)) >= b2_used_cutoff
                            )
                            if b2_triggered:
                                controller_total_ns_total += time.perf_counter_ns() - t_ctrl_0
                                _run_guard_b2_fasttrack(incoming_need_subpages=0)
                                t_ctrl_0 = time.perf_counter_ns()

                            # O(1) event-driven wake-step fast-skip: when no commit/arrival/departure/
                            # promotion/VRAM-change occurred AND no active Dual request has reached its
                            # exact Ski-Rental crossing step, skip the O(B) Python loop completely!
                            if (
                                not any_commit
                                and not pending_promo_check
                                and ctrl_epoch == last_ctrl_epoch
                                and decode_steps_executed < next_controller_wake_step
                            ):
                                controller_total_ns_total += time.perf_counter_ns() - t_ctrl_0
                            else:
                                epoch_at_start = ctrl_epoch
                                shared_conv_flag = bool(getattr(tb_dp, "shared_conv", True))
                                alpha_sr_val = float(cfg.alpha_sr)
                                enable_amort = bool(cfg.enable_amortization_guard)
                                enable_vram = bool(cfg.enable_vram_guard)
                                cur_promo_ver = promo_est.version
                                is_skirental = ca_mode == "skirental"
                                min_wake = 1 << 60
                                vram_sampled_this_step = False
                                promoted_in_loop = False

                                for rid in batch_ids:
                                    st = active.get(rid)
                                    if st is None:
                                        continue
                                    m_pages = (
                                        dp_shadow_pages[st.slot_id]
                                        if (dp_shadow_pages is not None and st.slot_id >= 0)
                                        else _get_dp_committed_pages(rid)
                                    )
                                    if m_pages < sub_per_chunk:
                                        st.last_regret_step = decode_steps_executed
                                        continue
                                    aid = st.anchor_id
                                    b_a = active_anchor_counts.get(aid, 1)

                                    # Event-driven cache refresh ONLY when (aid, b_a, m_pages, promo_ver) changed
                                    if (
                                        st.cached_saved_committed_pages != m_pages
                                        or st.cached_saved_anchor_id != aid
                                        or st.cached_saved_b_a != b_a
                                        or st.cached_promo_ver != cur_promo_ver
                                    ):
                                        # Bank prior steps at old saved_ms if m_pages increased mid-decode,
                                        # and never retroactively bill prior 0-chunk steps on 0->1 transition.
                                        if is_skirental and st.cached_saved_committed_pages != m_pages:
                                            if st.cached_saved_committed_pages >= sub_per_chunk:
                                                delta_old = (decode_steps_executed - 1) - st.last_regret_step
                                                if delta_old > 0 and st.cached_saved_ms > 0.0:
                                                    st.regret_ms += float(delta_old) * st.cached_saved_ms
                                                if st.last_regret_step < decode_steps_executed - 1:
                                                    st.last_regret_step = decode_steps_executed - 1
                                            else:
                                                if st.last_regret_step < decode_steps_executed - 1:
                                                    st.last_regret_step = decode_steps_executed - 1

                                        m_chunks = m_pages // sub_per_chunk
                                        committed_tokens = m_chunks * C_chunk
                                        if (
                                            st.cached_saved_committed_pages != m_pages
                                            or st.cached_saved_anchor_id != aid
                                            or st.cached_saved_b_a != b_a
                                        ):
                                            if eff_cal_amort:
                                                saved_val = cfg.estimate_saved_ms_per_step(
                                                    committed_tokens=committed_tokens,
                                                    active_batch=b_a,
                                                    g_dual=b_a,
                                                    g_primal=b_a,
                                                    shared_anchor_groups=1,
                                                    per_request=True,
                                                    use_cuda_graph=eff_ctrl_cg_model,
                                                    internal_track=True,
                                                    use_calibrated_amortization=True,
                                                )
                                            else:
                                                saved_val = self.saved_ms_per_step
                                            st.cached_saved_ms = float(saved_val)
                                            st.cached_saved_anchor_id = aid
                                            st.cached_saved_b_a = b_a
                                            st.cached_saved_committed_pages = m_pages
                                            st.cached_vram_block_epoch = -1
                                        t_p = (
                                            promo_est.predict(m_chunks)
                                            if eff_cal_amort
                                            else self.promo_latency_ms
                                        )
                                        st.cached_t_promo_ms = t_p
                                        st.cached_sr_threshold_ms = alpha_sr_val * max(0.0, t_p)
                                        st.cached_promo_ver = cur_promo_ver

                                    saved_ms = st.cached_saved_ms
                                    if saved_ms <= 0.0:
                                        st.last_block_reason = "guard_a_crossover"
                                        st.last_regret_step = decode_steps_executed
                                        controller_decision_calls += 1
                                        continue

                                    if is_skirental:
                                        delta_steps = decode_steps_executed - st.last_regret_step
                                        if delta_steps > 0:
                                            st.regret_ms += float(delta_steps) * saved_ms
                                            st.last_regret_step = decode_steps_executed

                                        if enable_amort and st.regret_ms < st.cached_sr_threshold_ms:
                                            st.last_block_reason = "guard_a_skirental"
                                            rem_regret = st.cached_sr_threshold_ms - st.regret_ms
                                            steps_to_cross = max(1, int(math.ceil(rem_regret / saved_ms)))
                                            wake_s = decode_steps_executed + steps_to_cross
                                            st.next_trigger_step = wake_s
                                            if wake_s < min_wake:
                                                min_wake = wake_s
                                            controller_decision_calls += 1
                                            continue

                                        if enable_vram and st.cached_vram_block_epoch == vram_epoch:
                                            st.last_block_reason = "guard_b_vram_block"
                                            st.ever_vram_blocked = True
                                            controller_decision_calls += 1
                                            continue

                                        if eff_live_vram and enable_vram and not vram_sampled_this_step:
                                            _sample_vram_event(force_epoch=False)
                                            vram_sampled_this_step = True

                                        m_chunks = m_pages // sub_per_chunk
                                        committed_tokens = m_chunks * C_chunk
                                        dec_t0 = time.perf_counter_ns()
                                        should_prom, reason_str = cfg.evaluate_skirental_decision(
                                            committed_tokens=committed_tokens,
                                            regret_ms=st.regret_ms,
                                            saved_ms_per_step=saved_ms,
                                            t_promo_ms=st.cached_t_promo_ms,
                                            vram_util_frac=cur_vram_util_frac,
                                            pool_util_frac=0.0,
                                            shared_conv=shared_conv_flag,
                                        )
                                        controller_decision_ns_total += time.perf_counter_ns() - dec_t0
                                        controller_decision_calls += 1
                                    else:
                                        rem_steps = max(0, int(st.spec.max_new_tokens) - int(st.generated_tokens))
                                        if enable_amort and (float(rem_steps) * saved_ms) < st.cached_sr_threshold_ms:
                                            st.last_block_reason = "guard_a_oracle"
                                            controller_decision_calls += 1
                                            continue
                                        if enable_vram and st.cached_vram_block_epoch == vram_epoch:
                                            st.last_block_reason = "guard_b_vram_block"
                                            st.ever_vram_blocked = True
                                            controller_decision_calls += 1
                                            continue

                                        if eff_live_vram and enable_vram and not vram_sampled_this_step:
                                            _sample_vram_event(force_epoch=False)
                                            vram_sampled_this_step = True

                                        m_chunks = m_pages // sub_per_chunk
                                        committed_tokens = m_chunks * C_chunk
                                        dec_t0 = time.perf_counter_ns()
                                        should_prom, reason_str = cfg.evaluate_oracle_decision(
                                            committed_tokens=committed_tokens,
                                            remaining_steps=rem_steps,
                                            saved_ms_per_step=saved_ms,
                                            t_promo_ms=st.cached_t_promo_ms,
                                            vram_util_frac=cur_vram_util_frac,
                                            pool_util_frac=0.0,
                                            shared_conv=shared_conv_flag,
                                        )
                                        controller_decision_ns_total += time.perf_counter_ns() - dec_t0
                                        controller_decision_calls += 1

                                    if not should_prom:
                                        st.last_block_reason = reason_str
                                        if reason_str == "guard_b_vram_block":
                                            st.cached_vram_block_epoch = vram_epoch
                                            st.ever_vram_blocked = True
                                        continue

                                    # Pause CPU controller overhead timer around actual GPU promotion
                                    controller_total_ns_total += time.perf_counter_ns() - t_ctrl_0
                                    _execute_sync_promotion(rid, m_chunks)
                                    promoted_in_loop = True
                                    vram_sampled_this_step = False
                                    t_ctrl_0 = time.perf_counter_ns()

                                last_ctrl_epoch = epoch_at_start if promoted_in_loop else ctrl_epoch
                                next_controller_wake_step = min_wake
                                pending_promo_check = False
                                controller_total_ns_total += time.perf_counter_ns() - t_ctrl_0
                        elif any_commit or pending_promo_check:
                            pending_promo_check = False
                            t_ctrl_0 = time.perf_counter_ns()
                            for rid in batch_ids:
                                st = active.get(rid)
                                if st is None:
                                    continue
                                m_pages = (
                                    dp_shadow_pages[st.slot_id]
                                    if (dp_shadow_pages is not None and st.slot_id >= 0)
                                    else _get_dp_committed_pages(rid)
                                )
                                m_chunks = m_pages // sub_per_chunk
                                committed_tokens = m_chunks * C_chunk
                                if committed_tokens <= 0:
                                    continue
                                aid = st.anchor_id
                                b_a = active_anchor_counts.get(aid, 1)
                                exp_rem = (
                                    0
                                    if st.spec.expected_remaining_steps is None
                                    else int(st.spec.expected_remaining_steps)
                                )
                                rem_steps = max(0, exp_rem - st.generated_tokens)
                                reason_box: Dict[str, Any] = {}
                                dec_t0 = time.perf_counter_ns()
                                should_prom = cfg.should_promote_to_primal(
                                    committed_tokens,
                                    batch_sharing_anchor=b_a,
                                    remaining_expected_steps=rem_steps,
                                    promo_latency_ms=self.promo_latency_ms,
                                    saved_ms_per_step=self.saved_ms_per_step,
                                    vram_util_frac=cur_vram_util_frac,
                                    reason_out=reason_box,
                                )
                                controller_decision_ns_total += time.perf_counter_ns() - dec_t0
                                controller_decision_calls += 1
                                if not should_prom:
                                    st.last_block_reason = str(reason_box.get("reason", ""))
                                    continue
                                controller_total_ns_total += time.perf_counter_ns() - t_ctrl_0
                                _execute_sync_promotion(rid, m_chunks)
                                t_ctrl_0 = time.perf_counter_ns()
                            controller_total_ns_total += time.perf_counter_ns() - t_ctrl_0

                        if promotions_count > prev_promos:
                            did_promo_or_rb = True
                            _emit_event(
                                "dual_to_primal_promo",
                                {
                                    "newly_promoted": promotions_count - prev_promos,
                                    "total_promotions": promotions_count,
                                },
                            )

                    # 4) Execute scheduled online 5-state rollbacks (Settlement rejection)
                    for rid in list(active.keys()):
                        st = active[rid]
                        if (
                            not st.did_rollback
                            and st.spec.rollback_at_step is not None
                            and st.generated_tokens >= st.spec.rollback_at_step
                        ):
                            rt0 = self._now_ms()
                            ckpt_step = (
                                st.rollback_ckpt_step
                                if st.rollback_ckpt_step is not None
                                else _resolve_t_ckpt(st.spec)
                            )
                            wasted = max(0, int(st.generated_tokens) - int(ckpt_step))
                            st.speculative_wasted_steps += wasted

                            if st.rollback_ckpt is not None and hasattr(
                                self.engine, "restore_rollback_checkpoint"
                            ):
                                self.engine.restore_rollback_checkpoint(rid, st.rollback_ckpt)
                                _release_req_ckpt(st)
                            elif is_dualpage and tb_dp is not None and st.saved_rollback_pages is not None:
                                cur_m = _get_dp_committed_pages(rid)
                                target_m = min(st.saved_rollback_pages, cur_m)
                                tb_dp.rollback_request(rid, target_m)
                                _release_req_ckpt(st)
                            elif hasattr(self.engine.ttt_backend, "rollback_request"):
                                try:
                                    self.engine.ttt_backend.rollback_request(rid)
                                except KeyError:
                                    pass
                                _release_req_ckpt(st)
                            rt1 = self._now_ms()
                            timings["rollback_ms"] += max(0.0, rt1 - rt0)

                            st.generated_tokens = int(ckpt_step)
                            if st.rollback_ckpt_next_token is not None:
                                st.next_token = int(st.rollback_ckpt_next_token)
                                last_tok_by_req[rid] = st.next_token
                            st.regret_ms = float(st.rollback_ckpt_regret_ms)
                            st.last_regret_step = decode_steps_executed
                            st.ever_promoted = bool(st.rollback_ckpt_ever_promoted)
                            st.ever_vram_blocked = bool(st.rollback_ckpt_ever_vram_blocked)
                            st.cached_saved_committed_pages = -1
                            st.cached_vram_block_epoch = -1
                            st.did_rollback = True
                            rollbacks_count += 1
                            did_promo_or_rb = True
                            _rebuild_active_anchor_counts()
                            if eff_live_vram:
                                _sample_vram_event()
                            _emit_event(
                                "speculative_rollback",
                                {
                                    "req_id": rid,
                                    "rollback_steps": st.spec.rollback_steps,
                                    "wasted_steps": wasted,
                                },
                            )

                    # Sample active page pool fragmentation BEFORE freeing finished requests on this step
                    cur_vram_b = self._current_vram_bytes()
                    peak_vram_bytes = max(peak_vram_bytes, cur_vram_b)
                    _record_frag_sample(peak_vram_bytes, force=(step == 0 or did_promo_or_rb))
                    if self.step_event_callback is not None:
                        tb_cur = getattr(self.engine, "ttt_backend", None)
                        pool_cur = getattr(tb_cur, "page_pool", None) if tb_cur is not None else None
                        if (
                            pool_cur is not None
                            and pool_cur.pool_size > 0
                            and (pool_cur.num_free_pages / float(pool_cur.pool_size)) < 0.10
                        ):
                            _emit_event(
                                "hbm_ceiling",
                                {"free_pages": pool_cur.num_free_pages, "pool_size": pool_cur.pool_size},
                            )

                    # 5) Complete finished requests & tally per-request Guard A/B1 block outcomes
                    for rid in list(active.keys()):
                        st = active[rid]
                        if st.generated_tokens >= st.spec.max_new_tokens and (
                            st.spec.rollback_at_step is None or st.did_rollback
                        ):
                            _record_terminal_block_outcome(st)
                            _release_req_ckpt(st)
                            _active_remove_anchor(rid)
                            completed[rid] = active.pop(rid)
                            _maybe_free_or_defer_parent(rid)
                else:
                    peak_vram_bytes = max(peak_vram_bytes, self._current_vram_bytes())
                    _record_frag_sample(peak_vram_bytes, force=(step == 0))

                step += 1
        finally:
            # Always release any lingering rollback checkpoints so zero refcounts leak even on OOM/PoolExhausted
            in_flight_publishes.clear()
            for st_rem in active.values():
                _release_req_ckpt(st_rem)

        total_wall_ms = max(1e-6, self._now_ms() - run_start_ms)
        sim_total_ms = max(1e-6, total_wall_ms + idle_fast_forward_ms)

        if not frag_samples:
            _record_frag_sample(peak_vram_bytes, force=True)

        # Clean up any leftover zombie parents or shared-prefix helper slots
        for zid in list(zombie_parents.keys()):
            try:
                self.engine.free_request(zid)
            except Exception:
                pass
        for owner_id in list(prefixed_owners.values()):
            try:
                self.engine.free_request(owner_id)
            except Exception:
                pass

        # Compute per-request TTFT, decode-step TPOT, true E2E ITL, and joint SLO Goodput
        ttfts: List[float] = []
        queue_waits: List[float] = []
        prefill_waits: List[float] = []
        tpots: List[float] = []
        all_itls: List[float] = []
        per_req_itl: List[float] = []
        per_req_metrics: List[Dict[str, Any]] = []
        goodput_count = 0
        total_generated = 0
        total_wasted_steps = 0

        for rid in sorted(completed.keys()):
            st = completed[rid]
            q_wait = max(0.0, st.admit_time_ms - st.arrival_sim_ms)
            p_wait = max(0.0, st.first_token_time_ms - st.admit_time_ms)
            ttft = max(0.0, st.first_token_time_ms - st.arrival_sim_ms)
            queue_waits.append(q_wait)
            prefill_waits.append(p_wait)
            ttfts.append(ttft)
            total_generated += st.generated_tokens
            total_wasted_steps += st.speculative_wasted_steps
            req_m = compute_per_request_metrics(
                req_id=st.spec.req_id,
                ttft_ms=ttft,
                queue_wait_ms=q_wait,
                prefill_wait_ms=p_wait,
                step_latencies_ms=st.step_latencies_ms,
                generated_tokens=st.generated_tokens,
                did_rollback=st.did_rollback,
                ttft_slo_ms=self.ttft_slo_ms,
                tpot_slo_ms=self.tpot_slo_ms,
                itl_latencies_ms=st.itl_latencies_ms,
                first_token_time_ms=st.first_token_time_ms,
                speculative_wasted_steps=st.speculative_wasted_steps,
                prefill_chunks_executed=st.prefill_chunks_executed,
            )
            per_req_metrics.append(req_m)
            if st.step_latencies_ms:
                tpots.extend(st.step_latencies_ms)
            if st.itl_latencies_ms:
                mean_itl = sum(st.itl_latencies_ms) / float(len(st.itl_latencies_ms))
                per_req_itl.append(mean_itl)
                all_itls.extend(st.itl_latencies_ms)
            else:
                mean_itl = 0.0
                per_req_itl.append(0.0)
            if ttft <= self.ttft_slo_ms and mean_itl <= self.tpot_slo_ms:
                goodput_count += 1

        denom_reqs = float(max(1, len(request_specs)))
        wall_s = total_wall_ms / 1000.0
        goodput_denom_s = (sim_total_ms / 1000.0) if is_wall_clock else wall_s

        primary_joint = compute_joint_slo_metrics(
            per_req_metrics,
            ttft_slo_ms=self.ttft_slo_ms,
            tpot_slo_ms=self.tpot_slo_ms,
            total_requests=len(request_specs),
            denom_s=goodput_denom_s,
        )
        slo_tiers_res = compute_slo_tiers_summary(
            per_req_metrics,
            slo_tiers=self.slo_tiers,
            total_requests=len(request_specs),
            denom_s=goodput_denom_s,
        )

        goodput_grid: Dict[str, Dict[str, Any]] = {}
        for tt_slo, tp_slo in self.slo_grid:
            gp_c = sum(1 for tt, itl in zip(ttfts, per_req_itl) if tt <= tt_slo and itl <= tp_slo)
            grid_joint = compute_joint_slo_metrics(
                per_req_metrics,
                ttft_slo_ms=tt_slo,
                tpot_slo_ms=tp_slo,
                total_requests=len(request_specs),
                denom_s=goodput_denom_s,
            )
            key = f"{int(round(tt_slo))}_{int(round(tp_slo))}"
            goodput_grid[key] = {
                "ttft_slo_ms": tt_slo,
                "tpot_slo_ms": tp_slo,
                "goodput_count": gp_c,
                "goodput_frac": round(gp_c / denom_reqs, 4),
                "goodput_req_per_s": round(gp_c / goodput_denom_s, 4),
                "joint_slo_attainment_p95": grid_joint["joint_slo_attainment_p95"],
                "joint_slo_attainment_p99": grid_joint["joint_slo_attainment_p99"],
                "goodput_req_per_s_p95": grid_joint["goodput_req_per_s_p95"],
                "goodput_req_per_s_p99": grid_joint["goodput_req_per_s_p99"],
            }

        eng_tel = self.engine.get_telemetry()
        ttt_tel = eng_tel.get("ttt", {}) if isinstance(eng_tel, dict) else {}
        r1 = ttt_tel.get("round1plus", {}) if isinstance(ttt_tel, dict) else {}
        zero_flop_commits = int(r1.get("zero_flop_commits", 0))

        # Compute backend TTT state bytes (`pllm_ttt_state_bytes` L1 field)
        if isinstance(ttt_tel, dict) and "state_bytes" in ttt_tel:
            ttt_state_bytes = int(ttt_tel["state_bytes"])
        elif isinstance(ttt_tel, dict) and "page_pool" in ttt_tel:
            pp_b = int(ttt_tel["page_pool"].get("pool_bytes", 0))
            ap_b = int(ttt_tel.get("anchor_pool", {}).get("non_base_bytes", 0))
            pt_b = int(ttt_tel.get("anchor_ptrs_bytes", 0))
            ttt_state_bytes = pp_b + ap_b + pt_b
        else:
            ttt_state_bytes = 0

        peak_vram_gib = round(float(peak_vram_bytes) / (1024.0 ** 3), 6)
        int_frags = [s["internal_frag_ratio"] for s in frag_samples]
        ext_frags = [s["external_frag_ratio"] for s in frag_samples]
        act_pages = [s["active_pages"] for s in frag_samples]
        free_pages_list = [s["free_pages"] for s in frag_samples]
        pool_sz = frag_samples[-1]["pool_size"] if frag_samples else 0
        frag_telemetry = {
            "sample_count": len(frag_samples),
            "pool_size": pool_sz,
            "mean_internal_frag_ratio": round(sum(int_frags) / max(1, len(int_frags)), 6),
            "max_internal_frag_ratio": round(max(int_frags), 6) if int_frags else 0.0,
            "mean_external_frag_ratio": round(sum(ext_frags) / max(1, len(ext_frags)), 6),
            "max_external_frag_ratio": round(max(ext_frags), 6) if ext_frags else 0.0,
            "peak_active_pages": max(act_pages) if act_pages else 0,
            "min_free_pages": min(free_pages_list) if free_pages_list else 0,
            "peak_vram_gib": peak_vram_gib,
            "samples": frag_samples,
        }

        skv_obj = getattr(self.engine, "shared_kv_cache", None)
        res_max_suf_cap = (
            self.resolved_max_suffix_cap
            if self.resolved_max_suffix_cap is not None
            else (
                int(skv_obj.max_suffix_len)
                if skv_obj is not None
                else int(getattr(self.engine, "max_kv_len", 0))
            )
        )
        res_max_gen_cap = (
            self.resolved_max_gen_cap
            if self.resolved_max_gen_cap is not None
            else max((int(r.max_new_tokens) for r in request_specs), default=0)
        )

        denom_dec_steps = float(max(1, decode_steps_executed))
        ctrl_dec_us_per_step = round((float(controller_decision_ns_total) / 1000.0) / denom_dec_steps, 4)
        ctrl_tot_us_per_step = round((float(controller_total_ns_total) / 1000.0) / denom_dec_steps, 4)

        decode_tpot_p50 = _percentile(tpots, 50)
        decode_tpot_p95 = _percentile(tpots, 95)
        decode_tpot_p99 = _percentile(tpots, 99)
        itl_p50 = _percentile(all_itls, 50)
        itl_p95 = _percentile(all_itls, 95)
        itl_p99 = _percentile(all_itls, 99)

        return {
            # --- 40-field Option B v2.1 L1 Schema (exact keys, #11 §5) ---
            # 1-8: Identity & physical precision
            "schema_version": self.schema_version,
            "git_commit": self.git_commit,
            "smoke": self.smoke,
            "track": str(cfg.track),
            "internal_primal_bytes_per_elem": int(cfg.internal_primal_bytes_per_elem),
            "primal_bytes_per_elem": int(cfg.primal_bytes_per_elem),
            "concurrency_scale": int(self.concurrency_scale),
            "measurement_mode": self.measurement_mode,
            # 9-11: Anti-INC-029 cross-mode provenance metadata
            "profiler_backend": self.profiler_backend,
            "bucket_taxonomy": self.bucket_taxonomy,
            "bar_height_basis": self.bar_height_basis,
            # 12-17: Truncation & dual-latency definitions
            "resolved_max_suffix_cap": int(res_max_suf_cap),
            "resolved_max_gen_cap": int(res_max_gen_cap),
            "itl_definition": ITL_DEFINITION,
            "itl_p50_ms": round(itl_p50, 4),
            "itl_p95_ms": round(itl_p95, 4),
            "decode_step_tpot_p95_ms": round(decode_tpot_p95, 4),
            # 18-27: Controller white-box telemetry
            "promotions": int(promotions_count),
            "auto_promoted_prefixes": int(auto_promoted_prefixes),
            "guard_a_crossover_blocks": int(guard_a_crossover_blocks),
            "guard_a_skirental_blocks": int(guard_a_skirental_blocks),
            "guard_b_vram_blocks": int(guard_b_vram_blocks),
            "guard_b_pool_fasttracks": int(guard_b_pool_fasttracks),
            "max_live_vram_util_frac": round(float(max_live_vram_util_frac), 6),
            "t_promo_linear_ab": promo_est.ab,
            "controller_total_us_per_step": ctrl_tot_us_per_step,
            "controller_decision_only_us_per_step": ctrl_dec_us_per_step,
            # 28-40: CG / CoW / pLLM / NVML / Rollback / Spills
            "cg_replay_frac": round(float(eng_tel.get("cg_replay_frac", 0.0)), 6),
            "cg_bucket_replays_by_size": dict(eng_tel.get("cg_bucket_replays_by_size", {})),
            "cg_eager_fallback_steps": int(eng_tel.get("cg_eager_fallback_steps", 0)),
            "cg_graph_pool_vram_gib": round(float(eng_tel.get("cg_graph_pool_vram_gib", 0.0)), 6),
            "cg_bucket_capture_ms": round(float(eng_tel.get("cg_bucket_capture_ms", 0.0)), 4),
            "cow_write_commits": int(eng_tel.get("cow_write_commits", 0)),
            "cow_snapshot_bytes_peak": int(eng_tel.get("cow_snapshot_bytes_peak", 0)),
            "pllm_ttt_state_bytes": int(ttt_state_bytes),
            "nvml_overhead_ratio": eff_nvml_ratio,
            "rollback_count": int(rollbacks_count),
            "rollback_top1_match_rate": None,
            "rollback_max_logit_diff": None,
            "n_spills": int(eng_tel.get("n_spills", 0)),
            # --- Extended serving metrics & backwards-compatible keys ---
            "backend": self.engine.backend_name,
            "promotion_policy": cfg.promotion_policy,
            "cost_aware_mode": ca_mode,
            "arrival_mode": self.arrival_mode,
            "use_cuda_graph": bool(eff_use_cg),
            "use_prefill_cuda_graph": bool(eff_use_prefill_cg),
            "num_requests": len(request_specs),
            "completed_requests": len(completed),
            "total_steps": step,
            "decode_steps_executed": decode_steps_executed,
            "total_generated_tokens": total_generated,
            "speculative_wasted_steps_total": int(total_wasted_steps),
            "total_wall_ms": total_wall_ms,
            "sim_total_ms": sim_total_ms,
            "idle_fast_forward_ms": round(idle_fast_forward_ms, 4),
            "throughput_tok_per_s": total_generated / wall_s,
            "timings": timings,
            "ttft_p50_ms": _percentile(ttfts, 50),
            "ttft_p95_ms": _percentile(ttfts, 95),
            "ttft_p99_ms": _percentile(ttfts, 99),
            "queue_wait_p50_ms": _percentile(queue_waits, 50),
            "queue_wait_p95_ms": _percentile(queue_waits, 95),
            "queue_wait_p99_ms": _percentile(queue_waits, 99),
            "prefill_wait_p50_ms": _percentile(prefill_waits, 50),
            "prefill_wait_p95_ms": _percentile(prefill_waits, 95),
            "prefill_wait_p99_ms": _percentile(prefill_waits, 99),
            "itl_p99_ms": round(itl_p99, 4),
            "decode_step_tpot_p50_ms": round(decode_tpot_p50, 4),
            "decode_step_tpot_p99_ms": round(decode_tpot_p99, 4),
            "tpot_p50_ms": decode_tpot_p50,
            "tpot_p95_ms": decode_tpot_p95,
            "tpot_p99_ms": decode_tpot_p99,
            "req_tpot_p50_ms": _percentile([r["p50_tpot_ms"] for r in per_req_metrics], 50),
            "req_tpot_p95_ms": _percentile([r["p95_tpot_ms"] for r in per_req_metrics], 95),
            "req_tpot_p99_ms": _percentile([r["p99_tpot_ms"] for r in per_req_metrics], 99),
            "req_itl_p50_ms": _percentile([r["p50_itl_ms"] for r in per_req_metrics], 50),
            "req_itl_p95_ms": _percentile([r["p95_itl_ms"] for r in per_req_metrics], 95),
            "req_itl_p99_ms": _percentile([r["p99_itl_ms"] for r in per_req_metrics], 99),
            "goodput_count": goodput_count,
            "goodput_frac": goodput_count / denom_reqs,
            "goodput_req_per_s": goodput_count / goodput_denom_s,
            "joint_slo_attainment_p95": primary_joint["joint_slo_attainment_p95"],
            "joint_slo_attainment_p99": primary_joint["joint_slo_attainment_p99"],
            "joint_slo_goodput_p95_req_per_s": primary_joint["goodput_req_per_s_p95"],
            "joint_slo_goodput_p99_req_per_s": primary_joint["goodput_req_per_s_p99"],
            "slo_tiers": slo_tiers_res,
            "goodput_grid": goodput_grid,
            "per_request_metrics": per_req_metrics,
            "peak_vram_bytes": peak_vram_bytes,
            "peak_vram_gib": peak_vram_gib,
            "fragmentation_telemetry": frag_telemetry,
            "zero_flop_commits": zero_flop_commits,
            "async_promotions": 0,
            "async_promo_sync_ms": 0.0,
            "chunked_prefill_chunks": chunked_prefill_chunks,
            "prefill_cg_replays": int(eng_tel.get("prefill_cg_replays", 0)),
            "prefill_cg_eager_fallbacks": int(eng_tel.get("prefill_cg_eager_fallbacks", 0)),
            "rollbacks": int(rollbacks_count),
            "crossover_guard_blocks": int(guard_a_crossover_blocks),
            "vram_guard_blocks": int(guard_b_vram_blocks),
            "amort_guard_blocks": int(guard_a_skirental_blocks),
            "controller_decision_calls": controller_decision_calls,
            "controller_decision_us_total": round(float(controller_decision_ns_total) / 1000.0, 4),
            "controller_decision_us_per_step": ctrl_dec_us_per_step,
            "controller_metadata_bytes": self._estimate_controller_metadata_bytes(),
            "final_ema_promo_latency_ms": round(float(ema_promo_latency_ms), 4),
            "cold_start_requests": int(cold_start_requests),
            "prefix_hit_requests": int(prefix_hit_requests),
            "published_prefixes": int(published_prefixes),
            "lru_evictions": int(eng_tel.get("lru_evictions", 0)),
            "prefix_lru_capacity": eng_tel.get("prefix_lru_capacity", None),
            "engine_telemetry": eng_tel,
        }
