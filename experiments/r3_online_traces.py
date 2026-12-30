"""Round 3: Long-Horizon Online Serving Traces for DualPage.

Deterministic, resumable serving benchmark driving `ContinuousBatchingDriver` across
three realistic long-horizon online workloads:
- `trace_sharegpt`: heavy-tailed (lognormal-capped) suffix & output lengths +
  Zipfian shared prefixes + Poisson arrivals.
- `trace_burstgpt`: clustered bursty arrivals (alternating calm periods and 3x-5x
  burst waves) stressing OOM immunity and P95/P99 tail latency.
- `trace_code_agent`: multi-turn repository shared prefix + Best-of-N tool branching
  (`fork_parent_id`) + ~20% test-failure settlement rollbacks.

Supports `--trace-stats-only` to validate determinism and inspect distributions
instantly on CPU without loading any model.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    append_jsonl,
    append_jsonl_gz,
    clear_cuda_memory,
    collect_run_metadata,
    load_completed_keys,
    write_json,
)
from r2_utils import (  # noqa: E402
    WallBudget,
    clone_config,
    dtype_from_str,
    extract_vram_breakdown,
    is_oom_error,
    load_shared_qwen3,
    parse_str_list,
    percentile,
    release_model_obj,
)
from run_m3_continuous_serving import (  # noqa: E402
    _estimate_dualpage_pool_bytes,
    _resolve_phys_page_size,
    _warmup_engine_for_serving,
)

from dualpage import (  # noqa: E402
    ContinuousBatchingDriver,
    DualPageConfig,
    Qwen3DualPageEngine,
    RequestSpec,
    get_kernel_telemetry,
    recommended_split_t,
)


VALID_WORKLOADS: Tuple[str, ...] = (
    "trace_sharegpt",
    "trace_burstgpt",
    "trace_code_agent",
)

VALID_PRESETS: Tuple[str, ...] = (
    "cpu_smoke",
    "l4_gate",
    "a100_control",
    "h100_marathon",
    "g4_marathon",
)

DEFAULT_SLO_GRID: Tuple[Tuple[float, float], ...] = (
    (250.0, 40.0),
    (500.0, 50.0),
    (500.0, 65.0),
    (1000.0, 100.0),
)

BASELINE_SPECS: Dict[str, Dict[str, Any]] = {
    "dualpage_cost_aware": {
        "backend": "dualpage",
        "promotion_policy": "cost_aware",
        "fixed_merge_k": 2,
        "auto_promote_shared_prefix": True,
        "async_promotion": True,
    },
    "dualpage_cost_aware_legacy": {
        "backend": "dualpage",
        "promotion_policy": "cost_aware",
        "fixed_merge_k": 2,
        "auto_promote_shared_prefix": False,
        "async_promotion": False,
    },
    "dualpage_always_dual": {
        "backend": "dualpage",
        "promotion_policy": "always_dual",
        "fixed_merge_k": 2,
        "auto_promote_shared_prefix": False,
        "async_promotion": False,
    },
    "dualpage_always_dual_autopromo": {
        "backend": "dualpage",
        "promotion_policy": "always_dual",
        "fixed_merge_k": 2,
        "auto_promote_shared_prefix": True,
        "async_promotion": False,
    },
    "dualpage_fixed_k1": {
        "backend": "dualpage",
        "promotion_policy": "fixed_k",
        "fixed_merge_k": 1,
        "auto_promote_shared_prefix": False,
        "async_promotion": False,
    },
    "dualpage_fixed_k2": {
        "backend": "dualpage",
        "promotion_policy": "fixed_k",
        "fixed_merge_k": 2,
        "auto_promote_shared_prefix": False,
        "async_promotion": False,
    },
    "dualpage_fixed_k4": {
        "backend": "dualpage",
        "promotion_policy": "fixed_k",
        "fixed_merge_k": 4,
        "auto_promote_shared_prefix": False,
        "async_promotion": False,
    },
    "cow_pllm_fp32": {
        "backend": "cow_pllm_fp32",
        "promotion_policy": "always_primal",
        "fixed_merge_k": 1,
        "auto_promote_shared_prefix": False,
        "async_promotion": False,
    },
    "pllm_fp32": {
        "backend": "pllm_fp32",
        "promotion_policy": "always_primal",
        "fixed_merge_k": 1,
        "auto_promote_shared_prefix": False,
        "async_promotion": False,
    },
    "cow_rw_ttt_bf16": {
        "backend": "cow_rw_ttt_bf16",
        "promotion_policy": "always_primal",
        "fixed_merge_k": 1,
        "auto_promote_shared_prefix": False,
        "async_promotion": False,
    },
    "rw_ttt_bf16": {
        "backend": "rw_ttt_bf16",
        "promotion_policy": "always_primal",
        "fixed_merge_k": 1,
        "auto_promote_shared_prefix": False,
        "async_promotion": False,
    },
    "static_qwen3": {
        "backend": "static_qwen3",
        "promotion_policy": "always_dual",
        "fixed_merge_k": 1,
        "auto_promote_shared_prefix": False,
        "async_promotion": False,
    },
}

DEFAULT_BASELINES: Tuple[str, ...] = (
    "dualpage_cost_aware",
    "dualpage_always_dual",
    "dualpage_always_dual_autopromo",
    "dualpage_fixed_k2",
    "cow_pllm_fp32",
    "cow_rw_ttt_bf16",
    "static_qwen3",
)

PRESET_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "cpu_smoke": {
        "prefix_len": 32,
        "chunk_size": 16,
        "max_conc": 4,
        "n_prefixes": 4,
        "n_repos": 2,
        "cap_gib": 1.0,
        "tpot_slo_ms": 5000.0,
        "max_suffix_cap": 64,
        "max_gen_cap": 40,
        "default_num_reqs": 24,
        "target_qps": 8.0,
    },
    "l4_gate": {
        "prefix_len": 2048,
        "chunk_size": 1024,
        "max_conc": 8,
        "n_prefixes": 2,
        "n_repos": 2,
        "cap_gib": 6.0,
        "tpot_slo_ms": 100.0,
        "max_suffix_cap": 2048,
        "max_gen_cap": 160,
        "default_num_reqs": 500,
        "target_qps": 0.30,
    },
    "a100_control": {
        "prefix_len": 4096,
        "chunk_size": 1024,
        "max_conc": 16,
        "n_prefixes": 4,
        "n_repos": 2,
        "cap_gib": 16.0,
        "tpot_slo_ms": 75.0,
        "max_suffix_cap": 3072,
        "max_gen_cap": 256,
        "default_num_reqs": 500,
        "target_qps": 0.65,
    },
    "g4_marathon": {
        "prefix_len": 4096,
        "chunk_size": 1024,
        "max_conc": 16,
        "n_prefixes": 6,
        "n_repos": 3,
        "cap_gib": 32.0,
        "tpot_slo_ms": 65.0,
        "max_suffix_cap": 4096,
        "max_gen_cap": 256,
        "default_num_reqs": 1000,
        "target_qps": 1.10,
    },
    "h100_marathon": {
        "prefix_len": 4096,
        "chunk_size": 1024,
        "max_conc": 16,
        "n_prefixes": 6,
        "n_repos": 3,
        "cap_gib": 32.0,
        "tpot_slo_ms": 50.0,
        "max_suffix_cap": 4096,
        "max_gen_cap": 256,
        "default_num_reqs": 1000,
        "target_qps": 1.25,
    },
}


def _zipf_cdf(num_items: int, exponent: float) -> List[float]:
    weights = [1.0 / ((i + 1) ** float(exponent)) for i in range(max(1, num_items))]
    total = sum(weights)
    cdf: List[float] = []
    acc = 0.0
    for w in weights:
        acc += w / total
        cdf.append(acc)
    cdf[-1] = 1.0
    return cdf


def _sample_zipf(rng: random.Random, cdf: Sequence[float]) -> int:
    u = rng.random()
    for i, c in enumerate(cdf):
        if u <= c:
            return i
    return len(cdf) - 1


def _sample_lognormal_int(
    rng: random.Random,
    *,
    mu: float,
    sigma: float,
    low: int,
    high: int,
) -> int:
    val = int(round(math.exp(rng.gauss(mu, sigma))))
    return max(int(low), min(int(high), val))


def _make_shared_prefixes(
    rng: random.Random,
    prefix_tag: str,
    num_prefixes: int,
    prefix_len: int,
) -> Tuple[List[Tuple[Any, ...]], Dict[Tuple[Any, ...], List[int]]]:
    keys: List[Tuple[Any, ...]] = []
    mapping: Dict[Tuple[Any, ...], List[int]] = {}
    for i in range(max(1, num_prefixes)):
        pk = (prefix_tag, i, prefix_len)
        keys.append(pk)
        mapping[pk] = [rng.randint(10, 200) for _ in range(prefix_len)]
    return keys, mapping


def build_trace_specs(
    workload: str,
    *,
    preset: str,
    num_reqs: int,
    chunk_size: int,
    prefix_len: int,
    seed: int,
    max_concurrency_override: Optional[int] = None,
    qps_override: Optional[float] = None,
) -> Tuple[List[RequestSpec], Dict[Tuple[Any, ...], List[int]], int, int]:
    """Deterministically build `(request_specs, default_prefix_ids, max_conc, max_suffix_len)`.

    Populates both exact open-loop millisecond timestamps (`arrival_time_ms`) and
    legacy logical steps (`arrival_step`) so the same deterministic trace supports
    `arrival_mode='wall_clock'` (default) and `arrival_mode='logical_step'`.
    """
    if workload not in VALID_WORKLOADS:
        raise ValueError(f"Unknown trace workload {workload!r}; expected one of {VALID_WORKLOADS}")
    pdef = PRESET_DEFAULTS[preset]
    max_conc = int(pdef["max_conc"] if max_concurrency_override is None else max_concurrency_override)
    max_suf_cap = int(pdef["max_suffix_cap"])
    max_gen_cap = int(pdef["max_gen_cap"])
    target_qps = float(pdef["target_qps"] if qps_override is None else qps_override)
    if target_qps <= 0.0:
        raise ValueError(f"target_qps must be > 0, got {target_qps}")
    n_reqs = max(1, int(num_reqs))

    # Derive workload-specific seed deterministically so workloads are independent and reproducible
    wl_salt = {"trace_sharegpt": 101, "trace_burstgpt": 202, "trace_code_agent": 303}[workload]
    rng = random.Random(int(seed) * 1009 + wl_salt)

    if workload == "trace_sharegpt":
        n_prefixes = int(pdef["n_prefixes"])
        p_keys, default_prefixes = _make_shared_prefixes(rng, "sharegpt", n_prefixes, prefix_len)
        cdf = _zipf_cdf(n_prefixes, exponent=1.2)
        step_dt_s = 0.05
        qps = target_qps
        t_s = 0.0
        suf_mu = math.log(max(8.0, min(max_suf_cap, max(chunk_size // 2, 16))))
        gen_mu = math.log(max(6.0, min(max_gen_cap, max(chunk_size // 3, 12))))

        specs: List[RequestSpec] = []
        max_suf_seen = 0
        for i in range(n_reqs):
            if i > 0:
                t_s += rng.expovariate(qps)
            arr_step = int(math.floor(t_s / step_dt_s))
            arr_ms = round(t_s * 1000.0, 3)
            pk = p_keys[_sample_zipf(rng, cdf)]
            suf_len = _sample_lognormal_int(rng, mu=suf_mu, sigma=0.85, low=4, high=max_suf_cap)
            gen_len = _sample_lognormal_int(rng, mu=gen_mu, sigma=0.75, low=4, high=max_gen_cap)
            prompt_ids = default_prefixes[pk] + [rng.randint(10, 200) for _ in range(suf_len)]
            max_suf_seen = max(max_suf_seen, suf_len + gen_len + 32)
            specs.append(
                RequestSpec(
                    req_id=i,
                    prefix_key=pk,
                    prompt_ids=prompt_ids,
                    max_new_tokens=gen_len,
                    arrival_step=arr_step,
                    arrival_time_ms=arr_ms,
                    expected_remaining_steps=gen_len,
                )
            )
        return specs, default_prefixes, max_conc, max_suf_seen + 32

    if workload == "trace_burstgpt":
        n_prefixes = max(1, int(pdef["n_prefixes"]) - (1 if int(pdef["n_prefixes"]) > 2 else 0))
        p_keys, default_prefixes = _make_shared_prefixes(rng, "burstgpt", n_prefixes, prefix_len)
        cdf = _zipf_cdf(n_prefixes, exponent=1.1)
        step_dt_s = 0.05
        # Calm rate ~0.55x target_qps, burst waves 3x-4.5x calm (~1.65x-2.5x target_qps)
        base_qps = max(0.05, target_qps * 0.55)
        suf_mu = math.log(max(8.0, min(max_suf_cap, max(chunk_size // 2, 16))))
        gen_mu = math.log(max(6.0, min(max_gen_cap, max(chunk_size // 3, 12))))

        specs = []
        max_suf_seen = 0
        t_s = 0.0
        in_burst = False
        remaining_in_phase = rng.randint(4, 8)
        cur_mult = 1.0
        for i in range(n_reqs):
            if remaining_in_phase <= 0:
                in_burst = not in_burst
                if in_burst:
                    cur_mult = rng.uniform(3.0, 4.5)
                    remaining_in_phase = rng.randint(5, 10)
                else:
                    cur_mult = 1.0
                    remaining_in_phase = rng.randint(4, 9)
            if i > 0:
                t_s += rng.expovariate(max(0.05, base_qps * cur_mult))
            remaining_in_phase -= 1
            arr_step = int(math.floor(t_s / step_dt_s))
            arr_ms = round(t_s * 1000.0, 3)
            pk = p_keys[_sample_zipf(rng, cdf)]
            # Burst waves mix short interactive requests with heavy tail suffixes
            tail_boost = 1.25 if in_burst else 1.0
            suf_len = _sample_lognormal_int(
                rng, mu=suf_mu + math.log(tail_boost), sigma=0.90, low=4, high=max_suf_cap
            )
            gen_len = _sample_lognormal_int(rng, mu=gen_mu, sigma=0.75, low=4, high=max_gen_cap)
            prompt_ids = default_prefixes[pk] + [rng.randint(10, 200) for _ in range(suf_len)]
            max_suf_seen = max(max_suf_seen, suf_len + gen_len + 32)
            specs.append(
                RequestSpec(
                    req_id=i,
                    prefix_key=pk,
                    prompt_ids=prompt_ids,
                    max_new_tokens=gen_len,
                    arrival_step=arr_step,
                    arrival_time_ms=arr_ms,
                    expected_remaining_steps=gen_len,
                )
            )
        return specs, default_prefixes, max_conc, max_suf_seen + 32

    # trace_code_agent: multi-turn repo shared prefix + Best-of-N tool branching + ~20% test-failure rollbacks
    n_repos = int(pdef["n_repos"])
    p_keys, default_prefixes = _make_shared_prefixes(rng, "repo", n_repos, prefix_len)
    cdf = _zipf_cdf(n_repos, exponent=1.0)
    max_branch = max(2, min(4, max_conc - 1))
    mean_group_sz = 1.0 + 0.5 * (1.0 + float(max_branch))
    group_qps = max(0.05, target_qps / mean_group_sz)
    child_fork_delay_ms = 25.0 if preset == "cpu_smoke" else 150.0

    specs = []
    max_suf_seen = 0
    cur_id = 0
    cur_step = 0
    t_group_s = 0.0
    rb_assigned = 0
    while cur_id < n_reqs:
        if cur_id > 0:
            t_group_s += rng.expovariate(group_qps)
        root_arr_ms = round(t_group_s * 1000.0, 3)
        pk = p_keys[_sample_zipf(rng, cdf)]
        rem = n_reqs - cur_id
        # Group size: 1 root + Best-of-(N-1) tool branches (total N in [2..max_branch+1])
        branch_n = min(rem - 1, rng.randint(1, max_branch)) if rem > 1 else 0
        root_suf = _sample_lognormal_int(
            rng,
            mu=math.log(max(8.0, min(max_suf_cap // 2, max(chunk_size // 2, 16)))),
            sigma=0.65,
            low=4,
            high=max(8, max_suf_cap - max_gen_cap),
        )
        root_gen = _sample_lognormal_int(
            rng,
            mu=math.log(max(12.0, min(max_gen_cap, max(chunk_size // 2, 16)))),
            sigma=0.50,
            low=12,
            high=max(16, max_gen_cap),
        )
        root_id = cur_id
        root_rb = (rng.random() < 0.20)
        if root_rb:
            rb_steps = max(2, min(16, root_gen // 4))
            rb_at = max(rb_steps, min(root_gen - 2, max(4, chunk_size // 2 if chunk_size <= 64 else 24)))
            rb_assigned += 1
        else:
            rb_steps = 0
            rb_at = None

        specs.append(
            RequestSpec(
                req_id=root_id,
                prefix_key=pk,
                prompt_ids=default_prefixes[pk] + [rng.randint(10, 200) for _ in range(root_suf)],
                max_new_tokens=root_gen,
                arrival_step=cur_step,
                arrival_time_ms=root_arr_ms,
                rollback_at_step=rb_at,
                rollback_steps=rb_steps,
                expected_remaining_steps=root_gen,
            )
        )
        max_suf_seen = max(max_suf_seen, root_suf + root_gen + 32)
        cur_id += 1

        for b in range(branch_n):
            child_gen = _sample_lognormal_int(
                rng,
                mu=math.log(max(10.0, min(max_gen_cap, max(chunk_size // 2, 14)))),
                sigma=0.55,
                low=8,
                high=max(12, max_gen_cap),
            )
            child_rb = (rng.random() < 0.20)
            if child_rb:
                c_rb_steps = max(2, min(16, child_gen // 4))
                c_rb_at = max(2, min(child_gen - 2, max(4, chunk_size // 2 if chunk_size <= 64 else 20)))
                rb_assigned += 1
            else:
                c_rb_steps = 0
                c_rb_at = None
            fork_offset = 1 if b < 2 else 2
            child_arr_ms = round(root_arr_ms + child_fork_delay_ms * fork_offset, 3)
            specs.append(
                RequestSpec(
                    req_id=cur_id,
                    fork_parent_id=root_id,
                    max_new_tokens=child_gen,
                    arrival_step=cur_step + min(fork_offset, max(1, root_gen - 3)),
                    arrival_time_ms=child_arr_ms,
                    rollback_at_step=c_rb_at,
                    rollback_steps=c_rb_steps,
                    expected_remaining_steps=child_gen,
                )
            )
            max_suf_seen = max(max_suf_seen, root_suf + child_gen + 32)
            cur_id += 1

        cur_step += rng.randint(4, 12)

    # Guarantee at least 1 rollback in multi-request code-agent traces (>=5 reqs)
    if n_reqs >= 5 and rb_assigned == 0:
        sp0 = specs[0]
        rb_steps = max(2, min(16, sp0.max_new_tokens // 4))
        sp0.rollback_steps = rb_steps
        sp0.rollback_at_step = max(2, min(sp0.max_new_tokens - 2, rb_steps))

    return specs, default_prefixes, max_conc, max_suf_seen + 32


def _summarize_trace(
    workload: str,
    specs: Sequence[RequestSpec],
    default_prefixes: Dict[Tuple[Any, ...], List[int]],
    prefix_len: int,
    *,
    target_qps: Optional[float] = None,
) -> Dict[str, Any]:
    suf_lens: List[float] = []
    gen_lens: List[float] = []
    prompt_lens: List[float] = []
    arrivals = sorted(r.arrival_step for r in specs)
    inter_arrivals = [float(arrivals[i] - arrivals[i - 1]) for i in range(1, len(arrivals))]
    arrivals_ms = sorted(float(r.arrival_time_ms or 0.0) for r in specs)
    inter_arrivals_ms = [arrivals_ms[i] - arrivals_ms[i - 1] for i in range(1, len(arrivals_ms))]
    trace_dur_s = round((arrivals_ms[-1] - arrivals_ms[0]) / 1000.0, 3) if len(arrivals_ms) >= 2 else 0.0
    effective_qps = round((len(specs) - 1) / trace_dur_s, 4) if trace_dur_s > 0.0 else 0.0
    fanout: Dict[str, int] = {}
    forks = 0
    rollbacks = 0
    for r in specs:
        if r.fork_parent_id is not None:
            forks += 1
        else:
            pl = len(r.prompt_ids) if r.prompt_ids is not None else 0
            prompt_lens.append(float(pl))
            suf_lens.append(float(max(0, pl - prefix_len)))
        gen_lens.append(float(r.max_new_tokens))
        if r.rollback_at_step is not None:
            rollbacks += 1
        if r.prefix_key is not None:
            k = str(r.prefix_key)
            fanout[k] = fanout.get(k, 0) + 1

    fan_vals = sorted(fanout.values(), reverse=True)
    return {
        "workload": workload,
        "num_reqs": len(specs),
        "num_shared_prefixes": len(default_prefixes),
        "prefix_len": prefix_len,
        "target_qps": round(float(target_qps), 4) if target_qps is not None else None,
        "effective_qps": effective_qps,
        "trace_duration_s": trace_dur_s,
        "fork_count": forks,
        "rollback_count": rollbacks,
        "rollback_frac": round(rollbacks / float(max(1, len(specs))), 4),
        "prefix_fanout_top": fan_vals[:5],
        "prefix_fanout_min": fan_vals[-1] if fan_vals else 0,
        "prompt_len_stats": {
            "min": round(min(prompt_lens), 1) if prompt_lens else 0.0,
            "p50": round(percentile(prompt_lens, 50), 1),
            "p95": round(percentile(prompt_lens, 95), 1),
            "p99": round(percentile(prompt_lens, 99), 1),
            "max": round(max(prompt_lens), 1) if prompt_lens else 0.0,
        },
        "suffix_len_stats": {
            "min": round(min(suf_lens), 1) if suf_lens else 0.0,
            "p50": round(percentile(suf_lens, 50), 1),
            "p95": round(percentile(suf_lens, 95), 1),
            "p99": round(percentile(suf_lens, 99), 1),
            "max": round(max(suf_lens), 1) if suf_lens else 0.0,
        },
        "gen_len_stats": {
            "min": round(min(gen_lens), 1) if gen_lens else 0.0,
            "p50": round(percentile(gen_lens, 50), 1),
            "p95": round(percentile(gen_lens, 95), 1),
            "p99": round(percentile(gen_lens, 99), 1),
            "max": round(max(gen_lens), 1) if gen_lens else 0.0,
        },
        "inter_arrival_step_stats": {
            "min": round(min(inter_arrivals), 2) if inter_arrivals else 0.0,
            "p50": round(percentile(inter_arrivals, 50), 2),
            "p95": round(percentile(inter_arrivals, 95), 2),
            "max": round(max(inter_arrivals), 2) if inter_arrivals else 0.0,
            "zero_gap_frac": round(
                sum(1 for g in inter_arrivals if g == 0.0) / float(max(1, len(inter_arrivals))), 4
            ),
        },
        "inter_arrival_ms_stats": {
            "min": round(min(inter_arrivals_ms), 2) if inter_arrivals_ms else 0.0,
            "p50": round(percentile(inter_arrivals_ms, 50), 2),
            "p95": round(percentile(inter_arrivals_ms, 95), 2),
            "max": round(max(inter_arrivals_ms), 2) if inter_arrivals_ms else 0.0,
        },
    }


def _specs_signature(specs: Sequence[RequestSpec]) -> Tuple[Any, ...]:
    return tuple(
        (
            r.req_id,
            r.prefix_key,
            tuple(r.prompt_ids[:8]) + (len(r.prompt_ids),) if r.prompt_ids is not None else None,
            r.max_new_tokens,
            r.arrival_step,
            r.arrival_time_ms,
            r.fork_parent_id,
            r.rollback_at_step,
            r.rollback_steps,
        )
        for r in specs
    )


def _compute_trace_pool_pages(
    specs: Sequence[RequestSpec],
    *,
    num_shared_prefixes: int,
    prefix_len: int,
    chunk_size: int,
    phys_size: int,
    max_conc: int,
    preset: str,
    base_cfg: DualPageConfig,
    prefix_promoted: bool = False,
) -> Tuple[int, int]:
    sub = max(1, chunk_size // phys_size)
    shared_p = (
        0
        if prefix_promoted
        else (max(1, num_shared_prefixes) * ((prefix_len + phys_size - 1) // phys_size) if prefix_len > 0 else 0)
    )
    priv_pages_list: List[int] = []
    for sp in specs:
        suf_toks = max(0, len(sp.prompt_ids) - prefix_len) if sp.prompt_ids is not None else 0
        priv_toks = suf_toks + max(0, sp.max_new_tokens)
        priv_pages_list.append((priv_toks + phys_size - 1) // phys_size)
    priv_pages_list.sort(reverse=True)
    top_conc_priv = sum(priv_pages_list[: max(1, max_conc)])
    max_priv_single = priv_pages_list[0] if priv_pages_list else sub
    staging_margin = max_conc * 2 + max(2, num_shared_prefixes) + 2
    pool_pages = max(16, shared_p + top_conc_priv + staging_margin)
    max_pages_req = max(8, ((prefix_len + phys_size - 1) // phys_size) + max_priv_single + max(2, sub) + 2)

    cap_gib = float(PRESET_DEFAULTS[preset]["cap_gib"])
    per_page_bytes = _estimate_dualpage_pool_bytes(base_cfg, 1, phys_size)
    if per_page_bytes > 0:
        max_cap_pages = max(16, int((cap_gib * (1024 ** 3)) // per_page_bytes))
        pool_pages = min(pool_pages, max_cap_pages)
    return int(pool_pages), int(max_pages_req)


def _make_engine(
    model: Any,
    base_cfg: DualPageConfig,
    conv_w: Sequence[torch.Tensor],
    proj_w: Sequence[Optional[torch.Tensor]],
    b_name: str,
    *,
    num_prefixes: int,
    chunk_size: int,
    physical_page_size: int,
    max_batch_slots: int,
    max_kv_len: int,
    max_suffix_len: int,
    pool_pages: int,
    max_pages_per_req: int,
    preset: str,
    device: torch.device,
    dtype: torch.dtype,
    auto_promote_enabled: bool,
    static_kv_max_seq_len: Optional[int] = None,
) -> Qwen3DualPageEngine:
    spec = BASELINE_SPECS[b_name]
    policy = spec["promotion_policy"]
    if policy == "always_dual" and not auto_promote_enabled:
        anchor_pool_sz = 4
    elif preset == "l4_gate":
        anchor_pool_sz = max(8, min(16, num_prefixes + max_batch_slots + 2))
    else:
        anchor_pool_sz = max(16, num_prefixes + max_batch_slots + 8)

    cfg = clone_config(
        base_cfg,
        chunk_size=chunk_size,
        physical_page_size=physical_page_size,
        max_batch_size=max_batch_slots,
        anchor_pool_size=anchor_pool_sz,
        page_pool_size=max(16, pool_pages),
        max_pages_per_request=max(8, max_pages_per_req),
        promotion_policy=policy,
        fixed_merge_k=spec["fixed_merge_k"],
        split_t=recommended_split_t(max(1, max_batch_slots - num_prefixes - 2)),
    )
    eng = Qwen3DualPageEngine(
        model=model,
        config=cfg,
        conv_w_layers=conv_w,
        proj_w_layers=proj_w,
        backend=spec["backend"],
        max_kv_len=max_kv_len,
        device=device,
        dtype=dtype,
        shared_prefix_only=True,
        static_kv_max_seq_len=static_kv_max_seq_len,
    )
    eng.register_shared_prefix_cache(max_suffix_len=max_suffix_len)
    return eng


def main() -> None:
    parser = argparse.ArgumentParser(description="DualPage Round 3: Long-Horizon Online Serving Traces")
    parser.add_argument("--preset", type=str, default="cpu_smoke" if not torch.cuda.is_available() else "l4_gate", choices=VALID_PRESETS)
    parser.add_argument("--workloads", type=str, default=",".join(VALID_WORKLOADS))
    parser.add_argument("--baselines", type=str, default=",".join(DEFAULT_BASELINES))
    parser.add_argument("--num-reqs", type=int, default=None, help="Defaults per preset (500|1000|2000 on GPU, 24 on cpu_smoke)")
    parser.add_argument("--max-batch-seconds", "--wall-budget-s", dest="max_batch_seconds", type=float, default=None)
    parser.add_argument("--out-dir", type=str, default="results/round3/r3_online_traces")
    parser.add_argument("--model", type=str, default="zhongweixie/inplace-ttt-qwen3-4b-64k-ttt")
    parser.add_argument("--prefix-len", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--physical-page-size", type=int, default=None)
    parser.add_argument("--max-concurrency", type=int, default=None)
    parser.add_argument(
        "--arrival-mode",
        type=str,
        default="wall_clock",
        choices=("wall_clock", "logical_step"),
        help="Arrival clock model: true open-loop 'wall_clock' (default) or legacy 'logical_step'.",
    )
    parser.add_argument("--qps", type=float, default=None, help="Optional target arrival QPS override (req/s)")
    parser.add_argument("--ttft-slo-ms", type=float, default=500.0)
    parser.add_argument("--tpot-slo-ms", type=float, default=None)
    parser.add_argument("--auto-promote-min-prefix-len", type=int, default=None)
    parser.add_argument("--auto-promote-min-fanout", type=int, default=2)
    parser.add_argument("--chunked-suffix-tokens", type=int, default=0)
    parser.add_argument("--async-promotion", action="store_true", default=True)
    parser.add_argument("--no-async-promotion", dest="async_promotion", action="store_false")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--trace-stats-only", action="store_true", default=False)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    args = parser.parse_args()

    pdef = PRESET_DEFAULTS[args.preset]
    num_reqs = int(pdef["default_num_reqs"] if args.num_reqs is None else args.num_reqs)
    chunk_size = int(args.chunk_size if args.chunk_size is not None else (16 if args.synthetic else pdef["chunk_size"]))
    prefix_len = int(args.prefix_len if args.prefix_len is not None else (32 if args.synthetic else pdef["prefix_len"]))
    tpot_slo_ms = float(pdef["tpot_slo_ms"] if args.tpot_slo_ms is None else args.tpot_slo_ms)
    target_qps = float(pdef["target_qps"] if args.qps is None else args.qps)
    auto_min_pref = (
        int(args.auto_promote_min_prefix_len)
        if args.auto_promote_min_prefix_len is not None
        else (min(512, max(16, prefix_len)) if (args.synthetic or args.preset == "cpu_smoke") else 512)
    )

    workloads = parse_str_list(args.workloads, list(VALID_WORKLOADS))
    for wl in workloads:
        if wl not in VALID_WORKLOADS:
            raise ValueError(f"Unknown workload {wl!r}; expected one of {VALID_WORKLOADS}")
    baselines = parse_str_list(args.baselines, list(DEFAULT_BASELINES))
    for b in baselines:
        if b not in BASELINE_SPECS:
            raise ValueError(f"Unknown baseline {b!r}; expected one of {tuple(BASELINE_SPECS.keys())}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Lightweight trace-stats + determinism check mode (zero model load)
    if args.trace_stats_only:
        stats_report: Dict[str, Any] = {
            "preset": args.preset,
            "arrival_mode": args.arrival_mode,
            "target_qps": target_qps,
            "num_reqs": num_reqs,
            "chunk_size": chunk_size,
            "prefix_len": prefix_len,
            "seed": args.seed,
            "all_deterministic": True,
            "workloads": {},
        }
        for wl in workloads:
            s1, dp1, max_conc, max_suf = build_trace_specs(
                wl,
                preset=args.preset,
                num_reqs=num_reqs,
                chunk_size=chunk_size,
                prefix_len=prefix_len,
                seed=args.seed,
                max_concurrency_override=args.max_concurrency,
                qps_override=args.qps,
            )
            s2, _, _, _ = build_trace_specs(
                wl,
                preset=args.preset,
                num_reqs=num_reqs,
                chunk_size=chunk_size,
                prefix_len=prefix_len,
                seed=args.seed,
                max_concurrency_override=args.max_concurrency,
                qps_override=args.qps,
            )
            is_det = _specs_signature(s1) == _specs_signature(s2)
            stats_report["all_deterministic"] = bool(stats_report["all_deterministic"] and is_det)
            st = _summarize_trace(wl, s1, dp1, prefix_len, target_qps=target_qps)
            st["deterministic"] = is_det
            st["max_concurrency"] = max_conc
            st["max_suffix_len"] = max_suf
            stats_report["workloads"][wl] = st
            print(
                f"[R3TraceStats:{wl}] mode={args.arrival_mode} n={st['num_reqs']} qps={st['target_qps']} "
                f"dur={st['trace_duration_s']}s prefixes={st['num_shared_prefixes']} "
                f"fanout_top={st['prefix_fanout_top']} forks={st['fork_count']} "
                f"rollbacks={st['rollback_count']} ({st['rollback_frac']*100:.1f}%) "
                f"suf_p50/p95={st['suffix_len_stats']['p50']}/{st['suffix_len_stats']['p95']} "
                f"gen_p50/p95={st['gen_len_stats']['p50']}/{st['gen_len_stats']['p95']} "
                f"det={is_det}",
                flush=True,
            )
        write_json(out_dir / f"r3_trace_stats_{args.preset}_n{num_reqs}.json", stats_report)
        return

    device = torch.device(args.device)
    dtype = dtype_from_str(args.dtype)
    max_batch_s = (
        float(args.max_batch_seconds)
        if args.max_batch_seconds is not None
        else (440.0 if device.type == "cuda" else 0.0)
    )
    budget = WallBudget(max_batch_s)
    phys_size = _resolve_phys_page_size(chunk_size, args.physical_page_size, device, args.synthetic)

    model, base_cfg, conv_w, proj_w, _tok = load_shared_qwen3(
        args.model, device=device, dtype=dtype, synthetic=args.synthetic
    )

    rec_path = out_dir / "r3_online_trace_records.jsonl"
    trace_path = out_dir / "r3_online_trace_telemetry.jsonl.gz"
    key_fields = ("preset", "workload", "baseline", "num_reqs", "prefix_len", "arrival_mode")
    done = load_completed_keys(rec_path, key_fields) if args.resume else set()

    summary: Dict[str, Any] = {
        "meta": collect_run_metadata(
            {
                "args": vars(args),
                "resolved_arrival_mode": args.arrival_mode,
                "resolved_target_qps": target_qps,
                "resolved_num_reqs": num_reqs,
                "resolved_chunk_size": chunk_size,
                "resolved_physical_page_size": phys_size,
                "resolved_prefix_len": prefix_len,
                "resolved_auto_promote_min_prefix_len": auto_min_pref,
                "slo_grid": [list(pair) for pair in DEFAULT_SLO_GRID],
            }
        ),
        "newly_written": 0,
        "oom_count": 0,
        "trace_stats": {},
    }

    try:
        for wl in workloads:
            if budget.check_exhausted(reserve_s=10.0):
                break
            specs, default_prefixes, max_conc, max_suf = build_trace_specs(
                wl,
                preset=args.preset,
                num_reqs=num_reqs,
                chunk_size=chunk_size,
                prefix_len=prefix_len,
                seed=args.seed,
                max_concurrency_override=args.max_concurrency,
                qps_override=args.qps,
            )
            wl_stats = _summarize_trace(wl, specs, default_prefixes, prefix_len, target_qps=target_qps)
            summary["trace_stats"][wl] = wl_stats
            max_kv = prefix_len + max_suf + 64
            pool_pages, max_pages_req = _compute_trace_pool_pages(
                specs,
                num_shared_prefixes=len(default_prefixes),
                prefix_len=prefix_len,
                chunk_size=chunk_size,
                phys_size=phys_size,
                max_conc=max_conc,
                preset=args.preset,
                base_cfg=base_cfg,
            )
            pool_mb = round(_estimate_dualpage_pool_bytes(base_cfg, pool_pages, phys_size) / (1024.0 ** 2), 2)
            print(
                f"[R3Trace:{wl}] preset={args.preset} mode={args.arrival_mode} qps={target_qps} "
                f"dur={wl_stats['trace_duration_s']}s n={num_reqs} P={prefix_len} C={chunk_size} "
                f"P_phys={phys_size} prefixes={len(default_prefixes)} max_conc={max_conc} "
                f"pool_pages={pool_pages} ({pool_mb/1024.0:.2f} GiB)",
                flush=True,
            )

            for b_name in baselines:
                rkey = (args.preset, wl, b_name, num_reqs, prefix_len, args.arrival_mode)
                if rkey in done:
                    continue
                if budget.check_exhausted(reserve_s=15.0):
                    break

                b_spec = BASELINE_SPECS[b_name]
                auto_promo = bool(b_spec["auto_promote_shared_prefix"])
                async_promo = bool(b_spec["async_promotion"] and args.async_promotion)
                b_prefix_promoted = bool(auto_promo or b_spec["promotion_policy"] != "always_dual")
                b_pool_pages, b_max_pages_req = _compute_trace_pool_pages(
                    specs,
                    num_shared_prefixes=len(default_prefixes),
                    prefix_len=prefix_len,
                    chunk_size=chunk_size,
                    phys_size=phys_size,
                    max_conc=max_conc,
                    preset=args.preset,
                    base_cfg=base_cfg,
                    prefix_promoted=b_prefix_promoted,
                )
                b_pool_mb = round(
                    _estimate_dualpage_pool_bytes(base_cfg, b_pool_pages, phys_size) / (1024.0 ** 2), 2
                )
                slot_margin = 2 if args.preset in ("l4_gate", "a100_control") else 4
                clear_cuda_memory()
                eng: Optional[Qwen3DualPageEngine] = None
                warmup_done = False
                try:
                    eng = _make_engine(
                        model,
                        base_cfg,
                        conv_w,
                        proj_w,
                        b_name,
                        num_prefixes=len(default_prefixes),
                        chunk_size=chunk_size,
                        physical_page_size=phys_size,
                        max_batch_slots=max_conc + len(default_prefixes) + slot_margin,
                        max_kv_len=max_kv,
                        max_suffix_len=max_suf + 32,
                        pool_pages=b_pool_pages,
                        max_pages_per_req=b_max_pages_req,
                        preset=args.preset,
                        device=device,
                        dtype=dtype,
                        auto_promote_enabled=auto_promo,
                        static_kv_max_seq_len=prefix_len + 64,
                    )
                    warmup_done = _warmup_engine_for_serving(
                        eng,
                        prefix_len=prefix_len,
                        chunk_size=chunk_size,
                        max_conc=max_conc,
                        max_suffix_len=max_suf + 32,
                        device=device,
                    )
                    driver = ContinuousBatchingDriver(
                        eng,
                        max_concurrency=max_conc,
                        ttft_slo_ms=args.ttft_slo_ms,
                        tpot_slo_ms=tpot_slo_ms,
                        default_prefix_ids=default_prefixes,
                        auto_promote_shared_prefix=auto_promo,
                        auto_promote_min_prefix_len=auto_min_pref,
                        auto_promote_min_fanout=args.auto_promote_min_fanout,
                        chunked_suffix_prefill_tokens=args.chunked_suffix_tokens,
                        async_promotion=async_promo,
                        slo_grid=DEFAULT_SLO_GRID,
                        arrival_mode=args.arrival_mode,
                    )
                    res = driver.run(specs)
                    vram_bd = extract_vram_breakdown(eng)
                    rec = {
                        "preset": args.preset,
                        "workload": wl,
                        "baseline": b_name,
                        "arrival_mode": args.arrival_mode,
                        "target_qps": target_qps,
                        "trace_duration_s": wl_stats["trace_duration_s"],
                        "num_reqs": num_reqs,
                        "prefix_len": prefix_len,
                        "chunk_size": chunk_size,
                        "physical_page_size": phys_size,
                        "pool_pages": b_pool_pages,
                        "dualpage_pool_mb": b_pool_mb,
                        "num_requests": res["num_requests"],
                        "completed_requests": res["completed_requests"],
                        "total_generated_tokens": res["total_generated_tokens"],
                        "total_wall_ms": round(res["total_wall_ms"], 3),
                        "sim_total_ms": round(res["sim_total_ms"], 3),
                        "idle_fast_forward_ms": round(res["idle_fast_forward_ms"], 3),
                        "throughput_tok_per_s": round(res["throughput_tok_per_s"], 2),
                        "ttft_p50_ms": round(res["ttft_p50_ms"], 3),
                        "ttft_p95_ms": round(res["ttft_p95_ms"], 3),
                        "ttft_p99_ms": round(res["ttft_p99_ms"], 3),
                        "queue_wait_p50_ms": round(res["queue_wait_p50_ms"], 3),
                        "queue_wait_p95_ms": round(res["queue_wait_p95_ms"], 3),
                        "queue_wait_p99_ms": round(res["queue_wait_p99_ms"], 3),
                        "prefill_wait_p50_ms": round(res["prefill_wait_p50_ms"], 3),
                        "prefill_wait_p95_ms": round(res["prefill_wait_p95_ms"], 3),
                        "prefill_wait_p99_ms": round(res["prefill_wait_p99_ms"], 3),
                        "tpot_p50_ms": round(res["tpot_p50_ms"], 3),
                        "tpot_p95_ms": round(res["tpot_p95_ms"], 3),
                        "tpot_p99_ms": round(res["tpot_p99_ms"], 3),
                        "goodput_frac": round(res["goodput_frac"], 4),
                        "goodput_req_per_s": round(res["goodput_req_per_s"], 4),
                        "goodput_grid": res["goodput_grid"],
                        "peak_vram_mb": round(res["peak_vram_bytes"] / (1024.0 ** 2), 2),
                        "oom_count": 0,
                        "promotions": res["promotions"],
                        "auto_promoted_prefixes": res["auto_promoted_prefixes"],
                        "async_promotions": res["async_promotions"],
                        "async_promo_sync_ms": res["async_promo_sync_ms"],
                        "chunked_prefill_chunks": res["chunked_prefill_chunks"],
                        "rollbacks": res["rollbacks"],
                        "zero_flop_commits": res["zero_flop_commits"],
                        "timings": {k: round(v, 3) for k, v in res["timings"].items()},
                        "warmup_done": warmup_done,
                        **vram_bd,
                        "status": "ok",
                    }
                    append_jsonl(rec_path, rec)
                    append_jsonl_gz(
                        trace_path,
                        {
                            "preset": args.preset,
                            "workload": wl,
                            "baseline": b_name,
                            "arrival_mode": args.arrival_mode,
                            "num_reqs": num_reqs,
                            "prefix_len": prefix_len,
                            "warmup_done": warmup_done,
                            "engine_telemetry": res["engine_telemetry"],
                        },
                    )
                    summary["newly_written"] += 1
                    print(
                        f"  [{wl}:{b_name}] mode={args.arrival_mode} done={rec['completed_requests']}/{rec['num_requests']} "
                        f"tok/s={rec['throughput_tok_per_s']:.1f} "
                        f"ttft50/95/99={rec['ttft_p50_ms']:.1f}/{rec['ttft_p95_ms']:.1f}/{rec['ttft_p99_ms']:.1f} "
                        f"qwait50/95={rec['queue_wait_p50_ms']:.1f}/{rec['queue_wait_p95_ms']:.1f} "
                        f"tpot50/99={rec['tpot_p50_ms']:.1f}/{rec['tpot_p99_ms']:.1f} "
                        f"idle_ff={rec['idle_fast_forward_ms']:.0f}ms "
                        f"autopromo={rec['auto_promoted_prefixes']} promo={rec['promotions']} "
                        f"rb={rec['rollbacks']} warmup={warmup_done}",
                        flush=True,
                    )
                except Exception as exc:
                    if is_oom_error(exc):
                        summary["oom_count"] += 1
                        append_jsonl(
                            rec_path,
                            {
                                "preset": args.preset,
                                "workload": wl,
                                "baseline": b_name,
                                "arrival_mode": args.arrival_mode,
                                "target_qps": target_qps,
                                "trace_duration_s": wl_stats["trace_duration_s"],
                                "num_reqs": num_reqs,
                                "prefix_len": prefix_len,
                                "chunk_size": chunk_size,
                                "physical_page_size": phys_size,
                                "pool_pages": b_pool_pages,
                                "dualpage_pool_mb": b_pool_mb,
                                "oom_count": 1,
                                "warmup_done": warmup_done,
                                "status": "oom",
                                "error": str(exc)[:300],
                            },
                        )
                        summary["newly_written"] += 1
                    else:
                        raise
                finally:
                    if eng is not None:
                        eng.close()
                    clear_cuda_memory()
    finally:
        release_model_obj(model)

    summary["budget"] = budget.to_dict()
    summary["budget_exhausted"] = budget.exhausted_flag
    summary["kernel_telemetry"] = get_kernel_telemetry()
    write_json(out_dir / f"r3_online_traces_meta_{args.preset}_n{num_reqs}.json", summary)
    print(
        f"[R3Trace:{args.preset}:n={num_reqs}] Done newly={summary['newly_written']} "
        f"ooms={summary['oom_count']} exhausted={budget.exhausted_flag} "
        f"elapsed={budget.elapsed_s():.2f}s -> {out_dir}"
    )


if __name__ == "__main__":
    main()
