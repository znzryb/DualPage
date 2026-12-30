#!/usr/bin/env python3
"""Offline, read-only check of the B1 checkpoint replay. Python standard library only.

Pass the directories containing the new records and their relative traces. Historical
data have no per-trial evidence and must stay separate from the replay. No speedup
or output agreement between different precisions is required for acceptance.
"""

import argparse
import gzip
import hashlib
import itertools
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import median

MODEL = "zhongweixie/inplace-ttt-qwen3-4b-64k-ttt"
REVISION = "db3abb638f0af403413c190401e986ebe6033580"
LAYERS = [0, 6, 12, 18, 24, 30]
BACKENDS = {
    "dp_ca_skirental": ("dualpage", "cost_aware", "triton_flash_dual_ttt"),
    "dualpage_autopromo": ("dualpage", "always_dual", "triton_flash_dual_ttt"),
    "dualpage_always_dual": ("dualpage", "always_dual", "triton_flash_dual_ttt"),
    "cow_pllm_fp32": ("cow_pllm_fp32", "always_primal", "triton_cow_ptr_fp32_primal"),
    "cow_rw_ttt_bf16": ("cow_rw_ttt_bf16", "always_primal", "triton_cow_ptr_bf16_primal"),
}
KEY = ("backend", "prompt_mode", "prompt_len", "batch_size")
SHARED = set(itertools.product(BACKENDS, ("pc=0", "pc=1", "pc=2"),
                               (8192, 16384), (1, 4, 8, 16, 32)))
DISJOINT = {("cow_rw_ttt_bf16", "disjoint", 8192, 32)}
DISJOINT_8K = {(b, "disjoint", 8192, 32) for b in BACKENDS}
FIRST = {(b, "pc=0", 8192, 1) for b in BACKENDS}
SECOND = FIRST | {(b, "pc=1", 8192, 1) for b in BACKENDS}
MATRICES = {
    "l4": {(b, "pc=1", 4096, 2) for b in BACKENDS},
    "first": FIRST, "second": SECOND, "shared": SHARED, "disjoint": DISJOINT,
    "disjoint_8k": DISJOINT_8K,
    "full": SHARED | DISJOINT, "full_symmetric": SHARED | DISJOINT_8K,
    "partial": SHARED | DISJOINT_8K,
}
RECORDS = "r3_pllm_head2head_records.jsonl"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_fields(record, **expected):
    for name, value in expected.items():
        actual = record[name]
        require(actual == value and type(actual) is type(value),
                f"{name} expected {value!r}, got {actual!r}")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def check_weights(manifest):
    check_fields(manifest, model=MODEL, ttt_layers=LAYERS, ttt_weights_verified=True)
    check_fields(manifest, model_revision=REVISION)
    weights = manifest["ttt_tensor_sha256"]
    expected = {f"model.layers.{layer}.mlp.ttt_{kind}.weight"
                for layer in LAYERS for kind in ("conv", "proj")}
    require(set(weights) == expected, "need six conv and six projection tensors")
    require(all(re.fullmatch(r"[a-f0-9]{64}", v) for v in weights.values()), "tensor digest")
    # Reject even a consistently hashed zero fallback. Tensor contents are validated
    # by the loader before measurement. This cross-check binds each run to that set.
    zero = {digest(bytes(2560 * width * 2)) for width in (5, 2560)}
    require(not zero.intersection(weights.values()), "zero BF16 adapter")
    check_fields(manifest, ttt_weights_sha256=digest(canonical(weights)))


def positive(value, name):
    require(type(value) in (int, float) and math.isfinite(value) and value > 0, name)
    return value


def close(actual, expected, name, tolerance=0.00006):
    require(abs(positive(actual, name) - expected) <= tolerance,
            f"{name} mismatch: {actual} vs {expected}")


def check_prompts(row, ids):
    """Rebuild the independent equal-length B1 prompt prescription for every request."""
    length, batch, mode = row["prompt_len"], row["batch_size"], row["prompt_mode"]
    private = None if mode == "disjoint" else int(mode[-1])
    suffix = length if private is None else private * 1024
    prefix = length - suffix
    check_fields(row, prefix_len=prefix, suffix_len=suffix, private_chunks=private)
    require(len(ids) == batch, "input batch size")
    shared = [100 + i % 400 for i in range(prefix)]
    for request, actual in enumerate(ids):
        if private is None:
            expected = [100 + (13 * request + j) % 400 for j in range(length)]
        else:
            expected = shared + [100 + (37 * (request + 1) + 7 * j) % 400 for j in range(suffix)]
        require(actual == expected, f"input IDs for request {request}")


def check_trials(row, trials):
    batch = row["batch_size"]
    cg = not row["enforce_eager"]
    require(len(trials) == row["iters"] > 0, "trial count")
    ttft, decode, p95, wall = [], [], [], []
    for trial in trials:
        check_fields(trial, cg_replays=63 if cg else 0, cg_eager_fallback_steps=0, decode_steps=63)
        outputs = trial["output_token_ids"]
        check_fields(trial, output_sha256=digest(canonical(outputs)))
        require(len(outputs) == batch, "output batch size")
        for tokens in outputs:
            require(len(tokens) == 64 and all(type(t) is int and 0 <= t < 151936 for t in tokens),
                    "expected 64 in-vocabulary IDs for each request")
        lat = trial["step_lat_ms"]
        require(len(lat) == 63, "decode trace length")
        for ms in lat:
            positive(ms, "invalid step latency")
        first = positive(trial["ttft_ms"], "trial TTFT")
        elapsed = positive(trial["total_decode_ms"], "trial decode")
        require(sum(lat) <= elapsed + 0.01, "decode steps exceed elapsed time")
        close(trial["decode_tpot_ms"], elapsed / 63, "trial TPOT")
        close(trial["decode_tpot_p95_ms"], sorted(lat)[59], "trial P95")
        close(trial["e2e_wall_ms"], first + elapsed, "trial E2E")
        ttft.append(first)
        decode.append(elapsed / 63)
        p95.append(sorted(lat)[59])
        wall.append(first + elapsed)
    # Medians are taken separately. The median of a sum need not equal the sum
    # of the medians, so always derive wall time independently per trial.
    for name, samples in (("ttft_ms", ttft), ("decode_tpot_ms", decode), ("tpot_ms", decode),
                          ("tpot_p95_ms", p95), ("e2e_wall_ms", wall)):
        close(row[name], median(samples), name)
    for name in ("decode_tok_s", "throughput_tok_s"):
        close(row[name], batch * 1000 / median(decode), name, 0.0051)
    close(row["e2e_tok_s"], batch * 64000 / median(wall), "E2E tok/s", 0.0051)


def check_trace(directory, row):
    name = Path(row["trace_file"])
    require(not name.is_absolute() and name.parent == Path("traces"), "trace must be local")
    path = (directory / name).resolve()
    require(path.is_relative_to(directory.resolve()), "trace outside run directory")
    data = path.read_bytes()
    check_fields(row, trace_sha256=digest(data))
    trace = json.loads(gzip.decompress(data))
    check_fields(trace, **{k: row[k] for k in KEY + ("run_id", "config_sha256")})
    check_prompts(row, trace["input_token_ids"])
    check_trials(row, trace["trials"])


def read_rows(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    require(rows, f"empty file {path}")
    return rows


def check_history(directory, manifest, rows):
    starts, ends = {}, {}
    for event in read_rows(directory / "b1_invocations.jsonl"):
        run = event["run_id"]
        require(re.fullmatch(r"[a-f0-9]{32}", run), "invalid invocation ID")
        if event["event"] == "start":
            require(run not in starts, "duplicate start")
            check_fields(event, model=MODEL, model_revision=REVISION, cuda_available=True,
                         gpu_name=manifest["gpu_name"], config_sha256=manifest["config_sha256"])
            starts[run] = event["args"]
            check_fields(starts[run], skip_upstream=True, skip_local=False,
                         **{k: manifest[k] for k in ("source_sha256", "model", "model_revision",
                            "role", "gpu_tag", "dtype", "warmup", "iters", "synthetic",
                            "chunk_size", "physical_page_size", "max_new_tokens", "enforce_eager")})
        else:
            require(run in starts and run not in ends, "unpaired invocation")
            check_fields(event, event="finish")
            ends[run] = event["newly_written"]
    require(starts.keys() == ends.keys(), "unfinished invocations")
    require(Counter(r["run_id"] for r in rows) == Counter(ends), "invocation row count")
    for row in rows:
        selected = starts[row["run_id"]]
        for field, option in zip(KEY, ("local_backends", "prompt_modes", "prompt_lens", "batches")):
            require(row[field] in selected[option], f"unrequested {field}")


def check_row(directory, row, manifest):
    check_fields(row, **manifest)
    engine, policy, path = BACKENDS[row["backend"]]
    eager = row["prompt_mode"] == "disjoint"
    check_fields(row, status="ok", synthetic=False, max_new_tokens=64, decode_steps=63,
                 chunk_size=1024, physical_page_size=128, engine_backend=engine,
                 promotion_policy=policy, actual_path=path, n_spills=0, enforce_eager=eager,
                 cg_replays=0 if eager else 63 * row["iters"], cg_eager_fallback_steps=0,
                 cg_replay_frac=0.0 if eager else 1.0,
                 cuda_graphs_mode="eager_pytorch_local" if eager else "bucketed_cuda_graph",
                 tpot_source="real_continuous_decode_63steps")
    positive(row["peak_vram_mb"], "peak memory")
    check_trace(directory, row)


def check_legacy(path):
    """Verify the immutable original, including repeated eager diagnostics."""
    require(digest(path.read_bytes()) == "2e052adb43144140278f83bf8a4a7dc604d12bec0cd254a819f325e2ad07682c",
            "historical B1 RTX records changed")
    original = read_rows(path)
    keep = [r for r in original if r["model"] == MODEL]
    bad = [tuple(r[k] for k in KEY) for r in original if r["model"] != MODEL]
    require(len(bad) == 151 and set(bad) == MATRICES["full"], "replacement keys")
    require(len(keep) == 74 and sum(r["backend"] == "upstream_pllm_fp32" for r in keep) == 40,
            "unexpected historical reference set")
    return keep


def judge(directories, stage, *, l4_dir=None, legacy=None):
    cells, hashes, sources = set(), set(), set()
    trials = tokens = 0
    small = stage == "l4"
    if l4_dir:
        gate = judge([l4_dir], "l4")
        hashes.add(gate["ttt_weights_sha256"])
        sources.add(gate["source_sha256"])
    for directory in directories:
        manifest = json.loads((directory / "b1_manifest.json").read_bytes())
        check_weights(manifest)
        check_fields(manifest, schema_version="dualpage_b1_checkpoint_v1",
                     role="local", synthetic=False, chunk_size=1024, physical_page_size=128,
                     max_new_tokens=64, preset="l4_gate" if small else "blackwell_b1",
                     gpu_tag="l4" if small else "g4", warmup=1, iters=2 if small else 3,
                     dtype="bfloat16", measurement_mode="clean_timing",
                     profiler_backend="none_clean_timing", bucket_taxonomy="b1_continuous_decode",
                     bar_height_basis="clean_wall_ms")
        expected_gpu = "L4" if small else "RTX PRO 6000"
        require(expected_gpu in manifest["gpu_name"], "GPU identification")
        config = {k: v for k, v in manifest.items() if k != "config_sha256"}
        check_fields(manifest, config_sha256=digest(canonical(config)))
        hashes.add(manifest["ttt_weights_sha256"])
        require(re.fullmatch(r"[a-f0-9]{64}", manifest["source_sha256"]), "source digest")
        sources.add(manifest["source_sha256"])
        rows = read_rows(directory / RECORDS)
        check_history(directory, manifest, rows)
        for row in rows:
            key = tuple(row[k] for k in KEY)
            require(key in MATRICES[stage] and key not in cells, f"unexpected or duplicate {key}")
            try:
                check_row(directory, row, manifest)
            except (ValueError, KeyError, OSError, TypeError) as exc:
                raise ValueError(f"{key}: {exc}") from exc
            cells.add(key)
            trials += row["iters"]
            tokens += row["batch_size"] * 64 * row["iters"]
    require(len(hashes) == 1, "missing or inconsistent adapter hashes")
    require(len(sources) == 1, "missing or inconsistent source hashes")
    require(cells and (stage == "partial" or cells == MATRICES[stage]),
            f"incomplete matrix. Missing {sorted(MATRICES[stage] - cells)[:5]}")
    result = {"stage": stage, "cells": len(cells), "trials": trials, "steps": 63 * trials,
              "output_tokens": tokens, "ttt_weights_sha256": hashes.pop(), "source_sha256": sources.pop()}
    if legacy:
        result["historical_rows_retained"] = len(check_legacy(legacy))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument("--stage", choices=MATRICES, required=True)
    parser.add_argument("--l4-dir", type=Path, help="Validate L4 first and compare weight digests")
    parser.add_argument("--legacy", type=Path, help="Original RTX B1 records JSONL")
    args = parser.parse_args()
    try:
        report = judge(args.directories, args.stage, l4_dir=args.l4_dir, legacy=args.legacy)
    except (ValueError, TypeError, KeyError, OSError, EOFError) as exc:
        parser.exit(1, f"B1 FAIL: {exc}\n")
    print(json.dumps({"status": "PASS", **report}, sort_keys=True))


if __name__ == "__main__":
    main()
