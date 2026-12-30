"""Provenance and resumable, per-cell evidence for the B1 checkpoint replay."""
from __future__ import annotations

import fcntl
import gzip
import hashlib
import json
import math
import os
import re
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import torch

from common import append_jsonl, collect_run_metadata, write_json


MODEL_ID = "zhongweixie/inplace-ttt-qwen3-4b-64k-ttt"
REVISION = "db3abb638f0af403413c190401e986ebe6033580"
PRESETS = ("blackwell_b1", "g4_b1", "a100_b1")
LAYERS = (0, 6, 12, 18, 24, 30)
RECORDS = "r3_pllm_head2head_records.jsonl"
MANIFEST = "b1_manifest.json"
INVOCATIONS = "b1_invocations.jsonl"
BACKENDS = ("dp_ca_skirental", "dualpage_autopromo", "dualpage_always_dual",
            "cow_pllm_fp32", "cow_rw_ttt_bf16")
CELL = ("backend", "prompt_mode", "prompt_len", "batch_size")
SCHEMA = "dualpage_b1_checkpoint_v1"


def source_digest() -> str:
    """Pin measurement code across segmented runs, including uncommitted uploads."""
    root = Path(__file__).resolve().parents[1]
    files = [root / "experiments" / name for name in
             ("b1_checkpoint.py", "common.py", "r2_utils.py", "r3_pllm_head2head.py", "r5_ablations.py")]
    files.extend((root / "src" / "dualpage").rglob("*.py"))
    return digest({str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files})


def digest(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def validate_model(model: str) -> None:
    if model != MODEL_ID:
        raise ValueError(f"B1 requires --model {MODEL_ID}")


def resolve_snapshot(revision: str | None = None) -> tuple[str, str]:
    """Resolve the Hub branch once. All loaders then read this same local directory."""
    revision = REVISION if revision is None else revision
    if revision != REVISION:
        raise ValueError(f"B1 requires Hub revision {REVISION}")
    from huggingface_hub import snapshot_download

    path = Path(snapshot_download(
        repo_id=MODEL_ID, revision=revision,
        allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja", "*.model"],
    ))
    if (path.parent.name != "snapshots" or not re.fullmatch("[0-9a-f]{40}", path.name)
            or (revision and revision != path.name) or not (path / "config.json").is_file()):
        raise ValueError("B1 could not verify the resolved Hub snapshot")
    return str(path), path.name


def verify_weights(conv: Sequence, proj: Sequence, layers: Sequence, *, d_model: int = 2560) -> dict:
    """Hash BF16 tensors actually sent to the engine, including layer and role."""
    if (tuple(layers) != LAYERS or conv is None or proj is None or
            len(conv) != len(LAYERS) or len(proj) != len(LAYERS)):
        raise ValueError("B1 requires six ordered TTT convolution/projection pairs")
    hashes = {}
    for layer, c, p in zip(LAYERS, conv, proj):
        for role, t, shape in (("conv", c, (d_model, 1, 5)), ("proj", p, (d_model, d_model))):
            name = f"model.layers.{layer}.mlp.ttt_{role}.weight"
            if not isinstance(t, torch.Tensor) or tuple(t.shape) != shape or t.dtype != torch.bfloat16:
                raise ValueError(f"B1 missing or malformed BF16 {name}")
            if not torch.isfinite(t).all().item() or not torch.count_nonzero(t).item():
                raise ValueError(f"B1 non-finite or all-zero {name}")
            raw = t.detach().contiguous().view(torch.uint8).cpu().numpy()
            hashes[name] = hashlib.sha256(raw).hexdigest()
    return {"ttt_layers": list(LAYERS), "ttt_tensor_sha256": hashes,
            "ttt_weights_sha256": digest(hashes), "ttt_weights_verified": True}


def validate_records(rows: Sequence[dict], identity: dict) -> None:
    """Check the whole collection before selecting a subset for resume."""
    validate_model(identity.get("model"))
    if (identity.get("ttt_layers") != list(LAYERS)
            or identity.get("ttt_weights_verified") is not True
            or identity.get("model_revision") != REVISION
            or digest(identity.get("ttt_tensor_sha256")) != identity.get("ttt_weights_sha256")):
        raise ValueError("B1 invalid checkpoint identity")
    hashes = identity["ttt_tensor_sha256"]
    expected = {f"model.layers.{i}.mlp.ttt_{r}.weight" for i in LAYERS for r in ("conv", "proj")}
    if (not isinstance(hashes, dict) or set(hashes) != expected
            or any(not re.fullmatch("[0-9a-f]{64}", v) for v in hashes.values())):
        raise ValueError("B1 incomplete tensor digests")
    seen = set()
    for row in rows:
        if any(k not in row or row[k] != v for k, v in identity.items()):
            raise ValueError("B1 cannot resume mixed or legacy records")
        key = tuple(row.get(k) for k in CELL)
        if key in seen or None in key:
            raise ValueError(f"B1 duplicate or incomplete cell {key}")
        seen.add(key)
        eager = row.get("enforce_eager")
        if (row.get("status") != "ok" or row.get("synthetic") is not False
                or row["backend"] not in BACKENDS or row["prompt_mode"] not in ("disjoint", "pc=0", "pc=1", "pc=2")
                or (eager and row["prompt_mode"] != "disjoint")
                or row.get("decode_steps") != 63 or row.get("max_new_tokens") != 64
                or row.get("cg_replays") != (0 if eager else 63 * row["iters"])
                or row.get("cg_eager_fallback_steps") != 0
                or row.get("cg_replay_frac") != (0.0 if eager else 1.0)
                or row.get("n_spills") != 0
                or not row.get("run_id") or not row.get("trace_file") or not row.get("trace_sha256")):
            raise ValueError(f"B1 invalid or incomplete measurement {key}")


def validate_trace(row: dict, trace: dict) -> None:
    for k in (*CELL, "run_id", "config_sha256"):
        if row[k] != trace.get(k):
            raise ValueError(f"B1 trace mismatches {k}")
    inputs = trace["input_token_ids"]
    if len(inputs) != row["batch_size"] or any(len(r) != row["prompt_len"] for r in inputs):
        raise ValueError("B1 incomplete input trace")
    if len(trace["trials"]) != row["iters"]:
        raise ValueError("B1 incomplete trials")
    for t in trace["trials"]:
        outputs = t["output_token_ids"]
        if (t["decode_steps"] != 63 or len(t["step_lat_ms"]) != 63
                or any(not math.isfinite(x) or x <= 0 for x in t["step_lat_ms"])
                or t["cg_replays"] != (0 if row["enforce_eager"] else 63)
                or t["cg_eager_fallback_steps"] != 0 or len(outputs) != row["batch_size"]
                or any(len(seq) != 64 or any(type(x) is not int or x < 0 for x in seq) for seq in outputs)
                or t["output_sha256"] != digest(outputs)):
            raise ValueError("B1 incomplete outputs, steps or CUDA Graph counters")


class Replay:
    """One invocation owns a directory lock and appends immutable, linked evidence."""

    def __init__(self, directory: Path, identity: dict, run_id: str):
        self.directory, self.identity, self.run_id = directory, identity, run_id
        self.count = 0

    def append(self, rec: dict, prompts: list, trials: list) -> None:
        if any(k in rec and rec[k] != v for k, v in self.identity.items()):
            raise ValueError("B1 runtime and manifest disagree")
        rec.update(self.identity, run_id=self.run_id,
                   cg_replays=sum(t["cg_replays"] for t in trials),
                   cg_eager_fallback_steps=sum(t["cg_eager_fallback_steps"] for t in trials))
        trace = {k: rec[k] for k in (*CELL, "run_id", "config_sha256")}
        trace.update(input_token_ids=prompts, trials=trials)
        validate_trace(rec, trace)
        rel = f"traces/{self.run_id}_{self.count}.json.gz"
        path = self.directory / rel
        path.parent.mkdir(exist_ok=True)
        with gzip.open(path, "xt", encoding="utf-8", compresslevel=3) as f:
            json.dump(trace, f, separators=(",", ":"), allow_nan=False)
        rec.update(trace_file=rel, trace_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        validate_records([rec], self.identity)
        append_jsonl(self.directory / RECORDS, rec)
        self.count += 1

    def completed(self) -> set:
        records = self.directory / RECORDS
        if not records.exists():
            return set()
        rows = [json.loads(line) for line in records.read_text().splitlines()]
        if self.identity["role"] == "upstream":
            keys = set()
            for r in rows:
                key = tuple(r[k] for k in CELL)
                if (any(r.get(k) != v for k, v in self.identity.items()) or key in keys
                        or not r["backend"].startswith("upstream_pllm_")
                        or r.get("status") not in ("ok", "oom")):
                    raise ValueError("B1 incompatible upstream records")
                keys.add(key)
            return {(r["preset"], r["backend"], r["prompt_len"], r["batch_size"],
                     r["max_new_tokens"], r["enforce_eager"], r["prompt_mode"]) for r in rows}
        validate_records(rows, self.identity)
        for row in rows:
            rel = row["trace_file"]
            if not re.fullmatch(r"traces/[a-f0-9]{32}_[0-9]+\.json\.gz", rel):
                raise ValueError("B1 unexpected trace path")
            data = (self.directory / rel).read_bytes()
            if hashlib.sha256(data).hexdigest() != row["trace_sha256"]:
                raise ValueError("B1 damaged trace")
            validate_trace(row, json.loads(gzip.decompress(data)))
        return {(r["preset"], r["backend"], r["prompt_len"], r["batch_size"], r["max_new_tokens"],
                 r["enforce_eager"], r["prompt_mode"]) for r in rows}


@contextmanager
def locked_output(directory: Path, resume: bool):
    """Reject an unmarked legacy directory before any network or GPU work."""
    directory.mkdir(parents=True, exist_ok=True)
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = directory / MANIFEST
        if any(directory.iterdir()) and (not resume or not path.is_file()):
            raise ValueError("B1 requires a new empty directory or a marked B1 resume")
        old = json.loads(path.read_text()) if path.exists() else None
        if old is not None:
            validate_records([], old)
            if old.get("schema_version") != SCHEMA:
                raise ValueError("B1 incompatible manifest")
        yield old
    finally:
        os.close(fd)


@contextmanager
def invocation(directory: Path, old: dict | None, config: dict, selection: dict):
    """Only selection and time budget can change between calls."""
    if config["role"] == "upstream":
        # INC-027: torch CUDA device-property queries would allocate a parent context.
        from common import get_git_commit
        meta = {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "git_commit": get_git_commit(), "cuda_available": torch.cuda.is_available()}
    else:
        meta = collect_run_metadata()
    config = dict(config, schema_version=SCHEMA, measurement_mode="clean_timing",
                  profiler_backend="none_clean_timing", bucket_taxonomy="b1_continuous_decode",
                  bar_height_basis="clean_wall_ms")
    if config["role"] == "local":
        config.update(gpu_name=meta["gpu_name"], torch_version=str(torch.__version__),
                      triton_version=meta["triton_version"], transformers_version=meta["transformers_version"])
    identity = dict(config, config_sha256=digest(config))
    validate_records([], identity)
    if old is not None and old != identity:
        raise ValueError("B1 changed configuration or weights; use a fresh directory")
    if old is None:
        write_json(directory / MANIFEST, identity)
    run_id = uuid.uuid4().hex
    replay = Replay(directory, identity, run_id)
    log = directory / INVOCATIONS
    append_jsonl(log, dict(meta, run_id=run_id, event="start", args=selection,
                           config_sha256=identity["config_sha256"], model=identity["model"],
                           model_revision=identity["model_revision"]))
    try:
        yield replay
    except BaseException as exc:
        append_jsonl(log, {"run_id": run_id, "event": "error", "type": type(exc).__name__,
                           "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                           "newly_written": replay.count})
        raise
    else:
        append_jsonl(log, {"run_id": run_id, "event": "finish",
                           "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                           "newly_written": replay.count})
