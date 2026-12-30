"""B1 independent negative controls. No network, model downloads or CUDA required."""

import gzip
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import b1_checkpoint as checkpoint
import r2_utils
import r3_pllm_head2head as runner
import r6_remediation_eval as outer

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("judge_b1", ROOT / "artifact" / "judge_b1.py")
judge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(judge)
MODEL = "zhongweixie/inplace-ttt-qwen3-4b-64k-ttt"
COMMIT = "db3abb638f0af403413c190401e986ebe6033580"
LAYERS = [0, 6, 12, 18, 24, 30]


def tensors(width=8):
    return ([torch.full((width, 1, 5), layer + 1, dtype=torch.bfloat16) for layer in LAYERS],
            [torch.full((width, width), layer + 2, dtype=torch.bfloat16) for layer in LAYERS])


def test_independent_manifest_and_layer_order():
    conv, proj = tensors()
    expected = {}
    for layer, c, p in zip(LAYERS, conv, proj):
        for role, value in (("conv", c), ("proj", p)):
            data = bytes(value.view(torch.uint8).flatten().tolist())
            expected[f"model.layers.{layer}.mlp.ttt_{role}.weight"] = hashlib.sha256(data).hexdigest()
    audit = checkpoint.verify_weights(conv, proj, LAYERS, d_model=8)
    assert audit["ttt_tensor_sha256"] == expected
    assert audit["ttt_weights_sha256"] == hashlib.sha256(judge.canonical(expected)).hexdigest()
    with pytest.raises(ValueError):
        checkpoint.verify_weights(conv, proj, LAYERS[::-1], d_model=8)
    with pytest.raises(ValueError):
        checkpoint.verify_weights(conv[:-1], proj, LAYERS, d_model=8)


@pytest.mark.parametrize("role", [0, 1])
@pytest.mark.parametrize("fault", ["none", "zero", "nan", "inf", "shape", "dtype"])
def test_reject_invalid_tensor(role, fault):
    weights = tensors()
    value = weights[role][-1]
    weights[role][-1] = {
        "none": None, "zero": torch.zeros_like(value), "nan": value * float("nan"),
        "inf": value * float("inf"), "shape": value[:-1], "dtype": value.float(),
    }[fault]
    with pytest.raises(ValueError):
        checkpoint.verify_weights(*weights, LAYERS, d_model=8)


def test_real_loader_has_no_silent_fallback(monkeypatch):
    """Exercise the actual HF branch with stubbed I/O and the original strict=False control."""
    tokenizer = SimpleNamespace(from_pretrained=lambda *_a, **_k: object())
    config = SimpleNamespace(from_pretrained=lambda *_a, **_k: {"ttt_layers": LAYERS})
    model = SimpleNamespace(from_pretrained=lambda *_a, **_k: torch.nn.Identity())
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=tokenizer, AutoConfig=config, Qwen3ForCausalLM=model))

    def missing(*args, **kwargs):
        raise FileNotFoundError("missing adapter shard")

    monkeypatch.setattr(r2_utils, "load_ttt_weights_from_checkpoint", missing)
    args = (MODEL, torch.device("cpu"), torch.bfloat16)
    _, _, conv, proj, _ = r2_utils.load_shared_qwen3(*args)
    assert not any(c.count_nonzero() for c in conv) and proj == [None] * 6
    with pytest.raises(FileNotFoundError):
        r2_utils.load_shared_qwen3(*args, strict_ttt=True)
    monkeypatch.setattr(r2_utils, "load_ttt_weights_from_checkpoint",
                        lambda *_a, **_k: ([torch.ones_like(c) for c in conv], proj))
    with pytest.raises(ValueError, match="ttt_proj"):
        r2_utils.load_shared_qwen3(*args, strict_ttt=True)
    for option in ({"load_ttt_weights": False}, {"synthetic": True}):
        with pytest.raises(ValueError):
            r2_utils.load_shared_qwen3(*args, strict_ttt=True, **option)


def test_pin_every_loader_to_the_same_snapshot(monkeypatch, tmp_path):
    path = tmp_path / "snapshots" / COMMIT
    path.mkdir(parents=True)
    (path / "config.json").write_text("{}")
    requests = []
    def download(**kwargs):
        requests.append((kwargs["repo_id"], kwargs["revision"]))
        return path

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download))
    assert checkpoint.resolve_snapshot() == (str(path), COMMIT)
    for rev in ("main", "0" * 40, COMMIT[:7]):
        with pytest.raises(ValueError):
            checkpoint.resolve_snapshot(rev)
    assert requests == [(MODEL, COMMIT)]


def test_blackwell_cli_fails_before_network(monkeypatch, tmp_path):
    monkeypatch.setattr(checkpoint, "resolve_snapshot", lambda *_: pytest.fail("download attempted"))
    cmd = ["--preset", "blackwell_b1", "--device", "cuda", "--skip-upstream",
           "--out-dir", str(tmp_path)]
    for flags in (["--model", "Qwen/Qwen3-4B"], ["--revision", "a" * 40],
                  ["--synthetic"], ["--max-new-tokens", "63"], ["--dtype", "float32"],
                  ["--local-enforce-eager"], ["--gpu-tag", "l4"], ["--iters", "1"]):
        with pytest.raises(ValueError):
            runner.main(cmd + flags)
    (tmp_path / judge.RECORDS).write_text('{"model":"Qwen/Qwen3-4B"}\n')
    with pytest.raises(ValueError, match="directory"):
        runner.main(cmd)


@pytest.mark.parametrize("gpu,preset,flags", [
    ("l4", "l4_gate", ["--strict-b1", "--batches", "2", "--prompt-mode", "pc=1"]),
    ("g4", "blackwell_b1", ["--batches", "1", "--prompt-lens", "8192"]),
])
def test_cli_passes_verified_objects_to_runner(monkeypatch, tmp_path, gpu, preset, flags):
    """Stop at the GPU runner boundary and inspect the exact model and adapter objects."""
    path = str(tmp_path / "snapshots" / COMMIT)
    cfg = r2_utils.DualPageConfig.from_hf_config({"ttt_layers": LAYERS})
    # Real adapter dimensions, in-memory fixture only.
    loaded = (object(), cfg, *tensors(2560), object())
    calls = []
    def load(snapshot, **kwargs):
        assert snapshot == path and kwargs["strict_ttt"] is True
        assert kwargs["dtype"] == torch.bfloat16 and not kwargs.get("synthetic")
        return loaded

    def inspect_runner(args, **kw):
        assert kw["loaded"] is loaded and args.model == MODEL
        assert kw["max_new_tokens"] == 64 and kw["chunk_size"] == 1024
        assert set(kw["local_backends"]) == set(judge.BACKENDS)
        judge.check_weights(kw["replay"].identity)
        calls.append(kw["replay"].identity["config_sha256"])

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(runner, "detect_gpu_tag", lambda: gpu)
    monkeypatch.setattr(checkpoint, "resolve_snapshot", lambda *_: (path, COMMIT))
    monkeypatch.setattr(runner, "load_shared_qwen3", load)
    monkeypatch.setattr(runner, "run_local_benchmarks", inspect_runner)
    monkeypatch.setattr(runner, "collect_run_metadata", lambda meta: meta)
    monkeypatch.setattr(checkpoint, "collect_run_metadata", lambda: {
        "gpu_name": gpu, "triton_version": "test", "transformers_version": "test"})
    cmd = ["--preset", preset, "--skip-upstream", "--out-dir", str(tmp_path)] + flags
    runner.main(cmd)
    runner.main(cmd + ["--max-batch-seconds", "360"])
    assert len(calls) == 2 and calls[0] == calls[1]
    loaded[3][-1][0, 0] += 1
    with pytest.raises(ValueError, match="weights"):
        runner.main(cmd)
    assert len(calls) == 2


@pytest.mark.parametrize("gpu,skip,count", [
    ("g4", [], 3), ("g4", ["--skip-upstream"], 2), ("g4", ["--skip-local"], 1),
    ("l4", ["--skip-upstream"], 1),
])
def test_r6_to_r3_strict_cli_wiring(monkeypatch, tmp_path, gpu, skip, count):
    """Run both real parsers. Replace the OS process boundary and stop before device work."""
    calls = {}
    def entered(args, **kwargs):
        assert args.strict_b1 and args.revision == COMMIT and args.model == MODEL
        assert args.gpu_tag == gpu and args.skip_upstream != args.skip_local
        assert not args.synthetic and 0 < args.max_batch_seconds <= 120
        assert kwargs["chunk_size"] == 1024 and kwargs["max_new_tokens"] == 64
        directory = Path(args.out_dir).relative_to(tmp_path).as_posix()
        assert directory not in calls
        calls[directory] = (args, kwargs)

    def child(cmd, **kwargs):
        assert Path(cmd[1]).name == "r3_pllm_head2head.py"
        runner.main(cmd[2:])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner, "_strict_b1", entered)
    monkeypatch.setattr(outer, "subprocess", SimpleNamespace(run=child))
    cmd = ["--stage", "b1_h2h", "--gpu-tag", gpu, "--out-dir", str(tmp_path),
           "--max-batch-seconds", "120", *skip]
    with pytest.raises(ValueError):
        outer.main(cmd + ["--model", "Qwen/Qwen3-4B"])
    assert not calls
    outer.main(cmd)
    assert len(calls) == count
    if "--skip-upstream" not in skip:
        assert next(iter(calls)) == "b1_upstream"
        args, options = calls["b1_upstream"]
        assert args.skip_local and options["pllm_dtypes"] == ["fp32"]
    if "--skip-local" not in skip:
        import itertools
        cells = set()
        for directory, (args, opts) in calls.items():
            if args.skip_local:
                continue
            assert args.local_enforce_eager == (directory == "b1_replay/disjoint")
            assert opts["iters"] == (3 if gpu == "g4" else 2) and opts["warmup"] == 1
            cells.update(itertools.product(opts["local_backends"], opts["prompt_modes"],
                                           opts["prompt_lens"], opts["batches"]))
        assert cells == judge.MATRICES["full" if gpu == "g4" else "l4"]


def test_combined_reader_requires_new_evidence(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "artifact"))
    import b1_comparison

    r6 = ROOT / "results" / "round6_remediation"
    a100 = b1_comparison.load_b1(r6, "a100")
    assert len(a100) == 246 and all(r["model"] == MODEL for r in a100)
    old, *_ = b1_comparison.b1_sources(tmp_path, "g4")
    old.parent.mkdir(parents=True)
    old.write_bytes((r6 / "g4" / "b1_h2h" / judge.RECORDS).read_bytes())
    with pytest.raises((FileNotFoundError, ValueError)):
        b1_comparison.load_b1(tmp_path, "g4")


class CountingEngine:
    """Expose the exact token chain and distinguish counter deltas from requested steps."""
    def __init__(self, skip_one=False):
        self.skip_one = skip_one
        self.calls = 0
        self.resets = 0

    def reset_serving_state(self):
        self.resets += 1

    def get_telemetry(self):
        missing = int(self.skip_one and self.calls > 0)
        return {"cuda_graph_replays": 17 + self.calls - missing, "cg_eager_fallback_steps": 4 + missing}

    def register_request(self, req_id):
        pass

    def prefill(self, prompt, req_id):
        return torch.eye(67)[req_id:req_id + 1]

    def decode_step(self, tokens, req_ids, *, use_cuda_graph):
        assert use_cuda_graph and req_ids == [1, 2]
        assert tokens.tolist() == [self.calls + 1, self.calls + 2]
        self.calls += 1
        return torch.eye(67)[tokens + 1]


def run_trial(engine):
    return runner._run_one_local_continuous_trial(
        engine, prompt_mode="disjoint", prefix_len=0, suffix_len=5,
        p_tensors=[torch.arange(5), torch.arange(5, 10)], bsz=2,
        max_new_tokens=64, auto_promote_shared_prefix=False, use_cuda_graph=True,
        device=torch.device("cpu"), collect_trace=True)


def test_continuous_generation_and_real_counter_delta():
    engine = CountingEngine()
    trial = run_trial(engine)
    assert engine.resets == 1
    assert engine.calls == trial["cg_replays"] == len(trial["step_lat_ms"]) == 63
    assert trial["output_token_ids"] == [list(range(1, 65)), list(range(2, 66))]
    with pytest.raises(RuntimeError, match="replay"):
        run_trial(CountingEngine(skip_one=True))


def test_historical_record_selection():
    legacy = ROOT / "results/round6_remediation/g4/b1_h2h" / judge.RECORDS
    retained = judge.check_legacy(legacy)
    assert len(retained) == 74
    assert len({tuple(r[k] for k in judge.KEY) for r in retained}) == 64
    assert all(r["model"] == MODEL for r in retained)
    assert len(judge.MATRICES["full"]) == 151


@pytest.fixture
def cell(tmp_path, monkeypatch):
    """A deliberately artificial one-cell fixture, isolated in the pytest temp directory."""
    monkeypatch.setattr(checkpoint, "collect_run_metadata", lambda: {
        "gpu_name": "RTX PRO 6000 (test fixture)", "cuda_available": True,
        "triton_version": "test", "transformers_version": "test"})
    cfg = dict(role="local", model=MODEL, model_revision=COMMIT, preset="blackwell_b1",
               gpu_tag="g4", dtype="bfloat16", warmup=1, iters=3, max_new_tokens=64,
               chunk_size=1024, physical_page_size=128, synthetic=False, enforce_eager=False,
               source_sha256=checkpoint.source_digest(),
               **checkpoint.verify_weights(*tensors(), LAYERS, d_model=8))
    prompts = [[100 + j % 400 for j in range(8192)]]
    tokens = [list(range(64))]
    trial = dict(cg_replays=63, cg_eager_fallback_steps=0, decode_steps=63,
                 step_lat_ms=[1.0] * 63, ttft_ms=2.0, total_decode_ms=126.0,
                 decode_tpot_ms=2.0, decode_tpot_p95_ms=1.0, e2e_wall_ms=128.0,
                 output_token_ids=tokens, output_sha256=hashlib.sha256(judge.canonical(tokens)).hexdigest())
    row = dict(backend="dp_ca_skirental", prompt_mode="pc=0", prompt_len=8192, batch_size=1,
               prefix_len=8192, suffix_len=0, private_chunks=0, status="ok", physical_page_size=128,
               engine_backend="dualpage", promotion_policy="cost_aware", actual_path="triton_flash_dual_ttt",
               n_spills=0, cg_replay_frac=1.0, cuda_graphs_mode="bucketed_cuda_graph", decode_steps=63,
               tpot_source="real_continuous_decode_63steps", ttft_ms=2.0, tpot_ms=2.0,
               decode_tpot_ms=2.0, tpot_p95_ms=1.0, e2e_wall_ms=128.0, peak_vram_mb=12345.0,
               decode_tok_s=500.0, throughput_tok_s=500.0, e2e_tok_s=500.0)
    selection = dict(cfg, skip_upstream=True, skip_local=False, local_backends=["dp_ca_skirental"],
                     prompt_modes=["pc=0"], prompt_lens=[8192], batches=[1])
    with checkpoint.invocation(tmp_path, None, cfg, selection) as replay:
        replay.append(row, prompts, [trial] * 3)
    return replay, row, cfg


def test_resume_rejects_changed_config_legacy_and_torn_writes(cell, tmp_path):
    replay, row, cfg = cell
    assert len(replay.completed()) == 1
    assert judge.judge([tmp_path], "partial")["steps"] == 189
    with pytest.raises(ValueError, match="incomplete matrix"):
        judge.judge([tmp_path], "full")
    with checkpoint.locked_output(tmp_path, True) as old:
        with pytest.raises(ValueError), checkpoint.invocation(tmp_path, old, dict(cfg, iters=1), {}):
            pytest.fail("changed configuration was resumed")
        with pytest.raises(BlockingIOError), checkpoint.locked_output(tmp_path, True):
            pytest.fail("parallel writer acquired lock")
    with pytest.raises(ValueError), checkpoint.locked_output(tmp_path, False):
        pytest.fail("no-resume appended to old evidence")
    records = tmp_path / judge.RECORDS
    baseline = records.read_bytes()
    for stale in (baseline, b"{", b'{"model":"Qwen/Qwen3-4B"}\n'):
        records.write_bytes(baseline + stale)
        with pytest.raises(ValueError):
            replay.completed()
    records.write_bytes(baseline)
    (tmp_path / row["trace_file"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        replay.completed()
    with pytest.raises(ValueError):
        judge.judge([tmp_path], "partial")


@pytest.mark.parametrize("field,value", [
    ("model", "Qwen/Qwen3-4B"), ("model_revision", "f" * 40), ("ttt_weights_verified", False),
    ("ttt_weights_sha256", "0" * 64), ("ttt_layers", LAYERS[:-1]), ("config_sha256", "0" * 64),
    ("decode_steps", 62), ("cg_replays", 188), ("cg_eager_fallback_steps", 1),
    ("cg_replay_frac", 0.9), ("status", "oom"), ("synthetic", True), ("n_spills", 1),
])
def test_resume_rejects_mixed_records(cell, tmp_path, field, value):
    replay, row, _ = cell
    row[field] = value
    (tmp_path / judge.RECORDS).write_bytes(judge.canonical(row))
    with pytest.raises(ValueError):
        replay.completed()
    with pytest.raises(ValueError):
        judge.judge([tmp_path], "partial")


@pytest.mark.parametrize("damage", ["prompt", "truncated", "token", "latency", "counter", "rate"])
def test_independent_judge_does_not_trust_summary_or_hash_alone(cell, tmp_path, damage):
    _, row, _ = cell
    path = tmp_path / row["trace_file"]
    trace = json.loads(gzip.decompress(path.read_bytes()))
    trial = trace["trials"][1]
    if damage == "prompt":
        trace["input_token_ids"][0][-1] += 1
    elif damage == "truncated":
        trial["step_lat_ms"].pop()
    elif damage == "token":
        trial["output_token_ids"][0][0] = -1
        trial["output_sha256"] = judge.digest(judge.canonical(trial["output_token_ids"]))
    elif damage == "latency":
        trial["step_lat_ms"][-1] = 200.0
    elif damage == "counter":
        trial["cg_replays"] -= 1
    else:
        row["e2e_tok_s"] *= 1.1
    path.write_bytes(gzip.compress(judge.canonical(trace)))
    row["trace_sha256"] = judge.digest(path.read_bytes())
    (tmp_path / judge.RECORDS).write_bytes(judge.canonical(row))
    with pytest.raises(ValueError):
        judge.judge([tmp_path], "partial")
