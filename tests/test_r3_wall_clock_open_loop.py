"""Independent adversarial anti-regression & mutation tests for true open-loop
`wall_clock` arrival, queuing delay accounting, DES idle fast-forward, and
`r3_online_traces.py` / `run_r3_all.py` wall-clock integration.

Written independently by the QC verifier (zero production code edits).
"""

from __future__ import annotations

import importlib.util
import json
import math
import pathlib
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pytest
import torch

from dualpage import ContinuousBatchingDriver, DualPageConfig, RequestSpec

ROOT_DP = pathlib.Path(__file__).resolve().parents[1]
EXP_DIR = ROOT_DP / "experiments"


def _load_exp(name: str, filename: str) -> Any:
    if str(EXP_DIR) not in sys.path:
        sys.path.insert(0, str(EXP_DIR))
    spec = importlib.util.spec_from_file_location(name, EXP_DIR / filename)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class _VirtualClock:
    """Deterministic virtual millisecond clock injected via `clock_ms_fn`."""

    def __init__(self, start_ms: float = 1000.0) -> None:
        self.now_ms = float(start_ms)

    def __call__(self) -> float:
        return self.now_ms

    def advance(self, delta_ms: float) -> None:
        self.now_ms += float(delta_ms)


class _DummyTTTBackend:
    def get_num_committed_pages(self, req_id: int) -> int:
        return 0

    def snapshot_request(self, req_id: int) -> None:
        return None

    def rollback_request(self, req_id: int, *args: Any, **kwargs: Any) -> None:
        return None


class _TimedStubEngine:
    """Minimal serving engine with exact virtual-clock prefill/decode/fork costs.

    Allows independent exact analytical verification of `wall_clock` queuing,
    `TTFT == queue_wait + prefill_wait`, chunked prefill, fork children, and
    DES idle fast-forward with zero `time.sleep` calls.
    """

    def __init__(
        self,
        clock: _VirtualClock,
        *,
        prefill_cost_ms: float,
        decode_cost_ms: float,
        chunk_prefill_cost_ms: Optional[float] = None,
        fork_cost_ms: float = 2.0,
        backend_name: str = "static_qwen3",
    ) -> None:
        self.clock = clock
        self.prefill_cost_ms = float(prefill_cost_ms)
        self.decode_cost_ms = float(decode_cost_ms)
        self.chunk_prefill_cost_ms = float(
            prefill_cost_ms if chunk_prefill_cost_ms is None else chunk_prefill_cost_ms
        )
        self.fork_cost_ms = float(fork_cost_ms)
        self.backend_name = backend_name
        self.device = torch.device("cpu")
        self.config = DualPageConfig.tiny_test(
            d_model=16,
            d_ff=32,
            num_hidden_layers=1,
            ttt_layers=(0,),
            chunk_size=8,
            physical_page_size=4,
            promotion_policy="always_dual",
        )
        self.ttt_backend = _DummyTTTBackend()
        self.kv_cache = type("_DummyKV", (), {"memory_bytes": staticmethod(lambda: 0)})()
        self.shared_kv_cache = None
        self.live_reqs: set[int] = set()
        self.freed_reqs: List[int] = []
        self.events: List[Tuple[str, Any, float]] = []

    def register_request(self, req_id: int, prefix_key: Any = None) -> None:
        self.live_reqs.add(req_id)

    def _logits(self, batch_size: int = 1) -> torch.Tensor:
        t = torch.zeros((batch_size, 16), dtype=torch.float32)
        t[:, 3] = 1.0
        return t

    def attach_shared_prefix(
        self,
        prefix_key: Tuple[Any, ...],
        prefix_ids: torch.Tensor,
        *,
        owner_req_id: int,
        force_materialize_anchor: bool = False,
    ) -> Dict[str, Any]:
        self.clock.advance(self.prefill_cost_ms)
        self.live_reqs.add(owner_req_id)
        return {"logits": self._logits(1), "prefix_len": int(prefix_ids.numel())}

    def fork_request(self, src_req_id: int, dst_req_id: int) -> None:
        self.clock.advance(self.fork_cost_ms)
        self.live_reqs.add(dst_req_id)
        self.events.append(("fork", (src_req_id, dst_req_id), self.clock.now_ms))

    def prefill(self, prompt_ids: torch.Tensor, *, req_id: int) -> torch.Tensor:
        self.clock.advance(self.prefill_cost_ms)
        self.live_reqs.add(req_id)
        self.events.append(("prefill", req_id, self.clock.now_ms))
        return self._logits(1)

    def prefill_suffix(self, suffix_ids: torch.Tensor, *, req_id: int) -> torch.Tensor:
        self.clock.advance(self.prefill_cost_ms)
        self.events.append(("prefill_suffix", req_id, self.clock.now_ms))
        return self._logits(1)

    def prefill_suffix_chunk(
        self,
        chunk_ids: torch.Tensor,
        *,
        req_id: int,
        is_final_chunk: bool = False,
    ) -> torch.Tensor:
        self.clock.advance(self.chunk_prefill_cost_ms)
        self.live_reqs.add(req_id)
        self.events.append(("prefill_chunk", (req_id, is_final_chunk), self.clock.now_ms))
        return self._logits(1)

    def decode_step(
        self,
        tok_batch: torch.Tensor,
        batch_ids: Sequence[int],
        *,
        use_cuda_graph: bool = False,
    ) -> torch.Tensor:
        self.clock.advance(self.decode_cost_ms)
        self.events.append(("decode", tuple(batch_ids), self.clock.now_ms))
        return self._logits(len(batch_ids))

    def free_request(self, req_id: int) -> None:
        self.live_reqs.discard(req_id)
        self.freed_reqs.append(req_id)

    def get_telemetry(self) -> Dict[str, Any]:
        return {"backend": self.backend_name, "ttt": {"round1plus": {"zero_flop_commits": 0}}}


def _make_burst_specs(n: int = 6, *, step_gap_ms: float = 10.0, gen_tokens: int = 5) -> List[RequestSpec]:
    return [
        RequestSpec(
            req_id=i,
            prompt_ids=[10, 11, 12, 13, 14, 15, 16, 17],
            max_new_tokens=gen_tokens,
            arrival_step=0,
            arrival_time_ms=float(i) * step_gap_ms,
            expected_remaining_steps=gen_tokens,
        )
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# 1. Open-loop queuing delay: slow engine MUST accumulate more queue wait
# ---------------------------------------------------------------------------


def test_open_loop_queuing_delay_slow_vs_fast_engine() -> None:
    """Under identical arrival_time_ms & max_concurrency, a slower engine builds
    strictly larger open-loop queue_wait and end-to-end TTFT than a faster engine.
    """
    specs = _make_burst_specs(n=6, step_gap_ms=10.0, gen_tokens=5)

    clk_fast = _VirtualClock(0.0)
    eng_fast = _TimedStubEngine(clk_fast, prefill_cost_ms=5.0, decode_cost_ms=5.0)
    drv_fast = ContinuousBatchingDriver(
        eng_fast,
        max_concurrency=2,
        ttft_slo_ms=120.0,
        tpot_slo_ms=50.0,
        arrival_mode="wall_clock",
        clock_ms_fn=clk_fast,
    )
    res_fast = drv_fast.run(specs)

    clk_slow = _VirtualClock(0.0)
    eng_slow = _TimedStubEngine(clk_slow, prefill_cost_ms=40.0, decode_cost_ms=30.0)
    drv_slow = ContinuousBatchingDriver(
        eng_slow,
        max_concurrency=2,
        ttft_slo_ms=120.0,
        tpot_slo_ms=50.0,
        arrival_mode="wall_clock",
        clock_ms_fn=clk_slow,
    )
    res_slow = drv_slow.run(specs)

    assert res_fast["arrival_mode"] == "wall_clock"
    assert res_slow["arrival_mode"] == "wall_clock"
    assert res_fast["completed_requests"] == 6
    assert res_slow["completed_requests"] == 6

    # Slow engine must build substantially larger queuing delay behind max_concurrency=2
    assert res_slow["queue_wait_p50_ms"] > res_fast["queue_wait_p50_ms"] + 80.0
    assert res_slow["queue_wait_p95_ms"] > res_fast["queue_wait_p95_ms"] + 150.0
    assert res_slow["ttft_p95_ms"] > res_fast["ttft_p95_ms"] + 180.0
    assert res_fast["goodput_frac"] > res_slow["goodput_frac"]

    # Sanity check: legacy logical_step mode ignores arrival_time_ms and logs 0 queue_wait
    clk_leg = _VirtualClock(0.0)
    eng_leg = _TimedStubEngine(clk_leg, prefill_cost_ms=40.0, decode_cost_ms=30.0)
    drv_leg = ContinuousBatchingDriver(
        eng_leg,
        max_concurrency=2,
        ttft_slo_ms=120.0,
        tpot_slo_ms=50.0,
        arrival_mode="logical_step",
        clock_ms_fn=clk_leg,
    )
    res_leg = drv_leg.run(specs)
    assert res_leg["arrival_mode"] == "logical_step"
    assert res_leg["queue_wait_p95_ms"] == 0.0
    assert res_leg["ttft_p95_ms"] == pytest.approx(40.0, abs=1e-6)


# ---------------------------------------------------------------------------
# 2. Exact identity: TTFT == queue_wait + prefill_wait (non-chunked & chunked)
# ---------------------------------------------------------------------------


def test_ttft_exact_identity_queue_wait_plus_prefill_wait_non_chunked() -> None:
    """Analytical trace verification with max_concurrency=1:
    req 0 arrives at 0ms -> admit=0, prefill=20ms (first_tok=20), 2 decodes=2*15=30ms -> done@50ms
    req 1 arrives at 10ms -> blocked until 50ms -> admit=50 (qwait=40), prefill=20ms (first_tok=70, ttft=60) -> done@100ms
    req 2 arrives at 25ms -> blocked until 100ms -> admit=100 (qwait=75), prefill=20ms (first_tok=120, ttft=95) -> done@150ms
    """
    specs = [
        RequestSpec(req_id=0, prompt_ids=[1, 2, 3, 4], max_new_tokens=3, arrival_time_ms=0.0),
        RequestSpec(req_id=1, prompt_ids=[1, 2, 3, 4], max_new_tokens=3, arrival_time_ms=10.0),
        RequestSpec(req_id=2, prompt_ids=[1, 2, 3, 4], max_new_tokens=3, arrival_time_ms=25.0),
    ]
    clk = _VirtualClock(500.0)
    eng = _TimedStubEngine(clk, prefill_cost_ms=20.0, decode_cost_ms=15.0)
    drv = ContinuousBatchingDriver(
        eng,
        max_concurrency=1,
        ttft_slo_ms=65.0,
        tpot_slo_ms=20.0,
        arrival_mode="wall_clock",
        clock_ms_fn=clk,
    )
    res = drv.run(specs)

    assert res["completed_requests"] == 3
    assert res["idle_fast_forward_ms"] == pytest.approx(0.0, abs=1e-9)
    assert res["total_wall_ms"] == pytest.approx(150.0, abs=1e-9)
    assert res["sim_total_ms"] == pytest.approx(150.0, abs=1e-9)

    # Exact medians (index 1 of 3 sorted values): qwait=[0, 40, 75], pwait=[20, 20, 20], ttft=[20, 60, 95]
    assert res["queue_wait_p50_ms"] == pytest.approx(40.0, abs=1e-6)
    assert res["prefill_wait_p50_ms"] == pytest.approx(20.0, abs=1e-6)
    assert res["ttft_p50_ms"] == pytest.approx(60.0, abs=1e-6)
    assert res["ttft_p50_ms"] == pytest.approx(res["queue_wait_p50_ms"] + res["prefill_wait_p50_ms"], abs=1e-6)

    # Exact p99 (interpolated near max): qwait<=75, pwait=20, ttft=qwait+pwait
    assert res["ttft_p95_ms"] == pytest.approx(res["queue_wait_p95_ms"] + res["prefill_wait_p95_ms"], abs=1e-6)
    assert res["ttft_p99_ms"] == pytest.approx(res["queue_wait_p99_ms"] + res["prefill_wait_p99_ms"], abs=1e-6)

    # Requests 0 (ttft=20) and 1 (ttft=60) pass ttft_slo=65; req 2 (ttft=95) fails!
    assert res["goodput_count"] == 2
    assert res["goodput_frac"] == pytest.approx(2.0 / 3.0, abs=1e-6)
    assert res["goodput_req_per_s"] == pytest.approx(2.0 / 0.150, abs=1e-6)


def test_ttft_exact_identity_with_chunked_prefill() -> None:
    """Chunked prefill (2 chunks × 12ms each) + queuing delay must preserve
    `ttft == queue_wait + prefill_wait` exactly."""
    specs = [
        RequestSpec(req_id=0, prompt_ids=list(range(8)), max_new_tokens=2, arrival_time_ms=0.0),
        RequestSpec(req_id=1, prompt_ids=list(range(8)), max_new_tokens=2, arrival_time_ms=5.0),
    ]
    clk = _VirtualClock(0.0)
    eng = _TimedStubEngine(clk, prefill_cost_ms=50.0, chunk_prefill_cost_ms=12.0, decode_cost_ms=10.0)
    drv = ContinuousBatchingDriver(
        eng,
        max_concurrency=1,
        chunked_suffix_prefill_tokens=4,
        ttft_slo_ms=100.0,
        tpot_slo_ms=50.0,
        arrival_mode="wall_clock",
        clock_ms_fn=clk,
    )
    res = drv.run(specs)
    # req 0: admit@0, chunk1@0..12, chunk2@12..24 (first_tok=24, pwait=24, qwait=0, ttft=24), decode@24..34 (done@34)
    # req 1: arrived@5, admit@34 (qwait=29), chunk1@34..46, chunk2@46..58 (first_tok=58, pwait=24, ttft=53), decode@58..68
    assert res["completed_requests"] == 2
    assert res["chunked_prefill_chunks"] == 4
    assert res["prefill_wait_p50_ms"] == pytest.approx(24.0, abs=1e-6)
    assert res["queue_wait_p50_ms"] == pytest.approx(14.5, abs=1e-6)
    assert res["ttft_p50_ms"] == pytest.approx(38.5, abs=1e-6)
    assert res["ttft_p50_ms"] == pytest.approx(res["queue_wait_p50_ms"] + res["prefill_wait_p50_ms"], abs=1e-6)
    assert res["ttft_p99_ms"] == pytest.approx(res["queue_wait_p99_ms"] + res["prefill_wait_p99_ms"], abs=1e-6)


# ---------------------------------------------------------------------------
# 3. DES idle fast-forward: advances sim_now_ms without real wall sleep
# ---------------------------------------------------------------------------


def test_des_idle_fast_forward_no_sleep_and_exact_accounting() -> None:
    """Large inter-arrival idle gaps (5s, 15s) must jump instantaneously via DES
    fast-forward (zero time.sleep) while keeping exact `sim_total_ms`,
    `idle_fast_forward_ms`, `queue_wait == 0`, and bounded `goodput_req_per_s`.
    """
    specs = [
        RequestSpec(req_id=0, prompt_ids=[1, 2, 3, 4], max_new_tokens=2, arrival_time_ms=0.0),
        RequestSpec(req_id=1, prompt_ids=[1, 2, 3, 4], max_new_tokens=2, arrival_time_ms=5000.0),
        RequestSpec(req_id=2, prompt_ids=[1, 2, 3, 4], max_new_tokens=2, arrival_time_ms=15000.0),
    ]
    clk = _VirtualClock(100.0)
    eng = _TimedStubEngine(clk, prefill_cost_ms=10.0, decode_cost_ms=5.0)
    drv = ContinuousBatchingDriver(
        eng,
        max_concurrency=4,
        ttft_slo_ms=50.0,
        tpot_slo_ms=20.0,
        arrival_mode="wall_clock",
        clock_ms_fn=clk,
    )
    t_real0 = time.perf_counter()
    res = drv.run(specs)
    real_elapsed_s = time.perf_counter() - t_real0

    # Zero real sleep: 15 simulated seconds must execute in well under 0.5s wall time
    assert real_elapsed_s < 0.5
    assert res["completed_requests"] == 3
    # Each req runs 10ms prefill + 5ms decode = 15ms active GPU time -> total_wall_ms = 45ms
    # Idle gaps: (5000 - 15) + (15000 - 5015) = 4985 + 9985 = 14970ms
    assert res["total_wall_ms"] == pytest.approx(45.0, abs=1e-6)
    assert res["idle_fast_forward_ms"] == pytest.approx(14970.0, abs=1e-6)
    assert res["sim_total_ms"] == pytest.approx(15015.0, abs=1e-6)
    assert res["queue_wait_p99_ms"] == pytest.approx(0.0, abs=1e-6)
    assert res["ttft_p99_ms"] == pytest.approx(10.0, abs=1e-6)
    # goodput_req_per_s must use sim_total_ms (15.015s), NOT active wall_ms (0.045s)!
    assert res["goodput_req_per_s"] == pytest.approx(3.0 / 15.015, abs=1e-4)
    assert res["goodput_req_per_s"] < 1.0


def test_des_idle_fast_forward_with_delayed_fork_child_on_zombie_parent() -> None:
    """When a parent finishes before its fork child arrives in `wall_clock` mode,
    DES fast-forward must jump to the child's arrival_time_ms, fork from the
    deferred zombie parent, and release the parent only after the child forks.
    """
    specs = [
        RequestSpec(req_id=10, prompt_ids=[1, 2, 3, 4], max_new_tokens=2, arrival_time_ms=0.0),
        RequestSpec(req_id=11, fork_parent_id=10, max_new_tokens=2, arrival_time_ms=2000.0),
    ]
    clk = _VirtualClock(0.0)
    eng = _TimedStubEngine(clk, prefill_cost_ms=20.0, decode_cost_ms=10.0, fork_cost_ms=3.0)
    drv = ContinuousBatchingDriver(
        eng,
        max_concurrency=4,
        ttft_slo_ms=50.0,
        tpot_slo_ms=20.0,
        arrival_mode="wall_clock",
        clock_ms_fn=clk,
    )
    res = drv.run(specs)

    # Parent finishes at 30ms -> idle jump 1970ms to t=2000ms -> child forks (3ms) + 1 decode (10ms)
    assert res["completed_requests"] == 2
    assert res["idle_fast_forward_ms"] == pytest.approx(1970.0, abs=1e-6)
    assert res["sim_total_ms"] == pytest.approx(2013.0, abs=1e-6)
    assert res["queue_wait_p99_ms"] == pytest.approx(0.0, abs=1e-6)
    assert 10 in eng.freed_reqs and 11 in eng.freed_reqs
    assert len(eng.live_reqs) == 0


# ---------------------------------------------------------------------------
# 4. Adversarial Mutation Test: dropping open-loop queue wait MUST be caught
# ---------------------------------------------------------------------------


def test_mutation_bypassing_wall_clock_hides_overload_queuing_and_inflates_goodput() -> None:
    """Mutation proof (`INC-004` / methodology guard): bypassing `wall_clock`
    (reverting to `logical_step`) under an overloaded burst masks >200ms queue wait
    and falsely inflates goodput from <0.5 to 1.0.
    """
    specs = _make_burst_specs(n=6, step_gap_ms=5.0, gen_tokens=5)
    slo_ttft = 80.0
    slo_tpot = 50.0

    clk_true = _VirtualClock(0.0)
    eng_true = _TimedStubEngine(clk_true, prefill_cost_ms=35.0, decode_cost_ms=30.0)
    res_true = ContinuousBatchingDriver(
        eng_true,
        max_concurrency=2,
        ttft_slo_ms=slo_ttft,
        tpot_slo_ms=slo_tpot,
        arrival_mode="wall_clock",
        clock_ms_fn=clk_true,
    ).run(specs)

    clk_mut = _VirtualClock(0.0)
    eng_mut = _TimedStubEngine(clk_mut, prefill_cost_ms=35.0, decode_cost_ms=30.0)
    res_mut = ContinuousBatchingDriver(
        eng_mut,
        max_concurrency=2,
        ttft_slo_ms=slo_ttft,
        tpot_slo_ms=slo_tpot,
        arrival_mode="logical_step",
        clock_ms_fn=clk_mut,
    ).run(specs)

    # Under true open-loop wall_clock, queue builds and goodput collapses
    assert res_true["queue_wait_p95_ms"] > 200.0
    assert res_true["goodput_frac"] < 0.5
    # Under compromised logical_step, queue wait is falsely reported as 0 and goodput=1.0
    assert res_mut["queue_wait_p95_ms"] == 0.0
    assert res_mut["goodput_frac"] == 1.0


def test_invalid_arrival_mode_raises() -> None:
    clk = _VirtualClock(0.0)
    eng = _TimedStubEngine(clk, prefill_cost_ms=5.0, decode_cost_ms=5.0)
    with pytest.raises(ValueError, match="arrival_mode"):
        ContinuousBatchingDriver(eng, arrival_mode="bogus_mode")


# ---------------------------------------------------------------------------
# 5. Integration & Schema Checks for r3_online_traces.py & run_r3_all.py
# ---------------------------------------------------------------------------


def test_r3_online_traces_wall_clock_trace_invariants() -> None:
    """All 3 Round-3 traces must emit deterministic, finite, non-negative ms
    `arrival_time_ms` with fork children arriving >= their parent."""
    mod = _load_exp("r3_online_traces_wc_test", "r3_online_traces.py")
    for wl in ("trace_sharegpt", "trace_burstgpt", "trace_code_agent"):
        specs_a, pref_a, mc_a, _ = mod.build_trace_specs(
            wl, preset="a100_control", num_reqs=150, chunk_size=1024, prefix_len=4096, seed=2026
        )
        specs_b, _, _, _ = mod.build_trace_specs(
            wl, preset="a100_control", num_reqs=150, chunk_size=1024, prefix_len=4096, seed=2026
        )
        assert len(specs_a) == 150
        assert mc_a == 16
        assert len(pref_a) >= 2
        by_id = {s.req_id: s for s in specs_a}
        for sa, sb in zip(specs_a, specs_b):
            assert sa.arrival_time_ms is not None
            assert math.isfinite(sa.arrival_time_ms) and sa.arrival_time_ms >= 0.0
            assert sa.arrival_time_ms == sb.arrival_time_ms
            if sa.fork_parent_id is not None:
                parent = by_id[sa.fork_parent_id]
                assert parent.arrival_time_ms is not None
                assert sa.arrival_time_ms >= parent.arrival_time_ms
        # Trace duration must span a realistic multi-minute open-loop window (~150 / 0.65 ~= 230s)
        max_arr_s = max(float(s.arrival_time_ms) for s in specs_a) / 1000.0
        assert 100.0 <= max_arr_s <= 600.0, f"{wl} unexpected duration {max_arr_s}s"


def test_r3_all_and_online_traces_default_to_wall_clock(tmp_path: pathlib.Path) -> None:
    """Both `run_r3_all.py` (w2/w6) and `r3_online_traces.py` CLI must default to
    true open-loop `wall_clock` and emit full wall-clock schema on CPU smoke.
    """
    dry = subprocess.run(
        [
            sys.executable,
            str(EXP_DIR / "run_r3_all.py"),
            "--wave", "w2",
            "--gpu-profile", "a100",
            "--out-root", str(tmp_path),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    plan = json.loads(dry.stdout)
    tr_steps = [s for s in plan["steps"] if s["name"] == "w2_r3_online_traces"]
    assert len(tr_steps) == 1
    cmd = tr_steps[0]["cmd"]
    idx = cmd.index("--arrival-mode")
    assert cmd[idx + 1] == "wall_clock"

    # End-to-end CLI smoke on CPU (default --arrival-mode must be wall_clock without passing the flag!)
    out_dir = tmp_path / "r3_traces_smoke"
    proc = subprocess.run(
        [
            sys.executable,
            str(EXP_DIR / "r3_online_traces.py"),
            "--preset", "cpu_smoke",
            "--synthetic",
            "--device", "cpu",
            "--workloads", "trace_sharegpt,trace_code_agent",
            "--baselines", "dualpage_cost_aware,static_qwen3",
            "--num-reqs", "8",
            "--no-resume",
            "--out-dir", str(out_dir),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"r3_online_traces failed:\n{proc.stderr}\n{proc.stdout}"
    rec_path = out_dir / "r3_online_trace_records.jsonl"
    rows = [json.loads(line) for line in rec_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 4
    for r in rows:
        assert r["status"] == "ok"
        assert r["arrival_mode"] == "wall_clock"
        assert r["completed_requests"] == 8
        assert r["sim_total_ms"] >= r["total_wall_ms"]
        for k in (
            "target_qps",
            "trace_duration_s",
            "idle_fast_forward_ms",
            "queue_wait_p50_ms",
            "queue_wait_p95_ms",
            "queue_wait_p99_ms",
            "prefill_wait_p50_ms",
            "prefill_wait_p95_ms",
            "prefill_wait_p99_ms",
        ):
            assert k in r and r[k] is not None and math.isfinite(float(r[k]))
