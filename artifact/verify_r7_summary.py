#!/usr/bin/env python3
"""Check the published Round 7 run-level results without access to request logs."""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import eval_contract_r7 as contract

DP, COW = "dp_ca_skirental", "cow_pllm_fp32"
METRICS = ("itl_p95_ms", "peak_vram_gib", "total_wall_ms")


def audit(gpu):
    path = ROOT / f"results/round7_real_trace/{gpu}/r7_l1_records_{gpu}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != contract.EXPECTED_RUNS_PER_GPU:
        raise ValueError(f"{gpu}: expected {contract.EXPECTED_RUNS_PER_GPU} rows")
    errors = contract.validate_homogeneity_and_provenance(rows)
    errors.extend(contract.validate_nvml_snapshots(rows, {}))
    for row in rows:
        errors.extend(contract.validate_r7_l1_record(row, expected_gpu_tag=gpu))
    if errors:
        raise ValueError("\n".join(errors))

    pairs = defaultdict(dict)
    for row in rows:
        baseline = row["baseline"]
        if baseline not in {DP, COW}:
            continue
        key = (row["workload"], row["qps"], row["slice_id"], row["seed"],
               row["concurrency_scale"], row["pool_chunks"], row["num_requests"])
        if baseline in pairs[key] or row["status"] != "collected":
            raise ValueError(f"{gpu}: duplicate or incomplete {key} for {baseline}")
        pairs[key][baseline] = row

    if len(pairs) != 12:
        raise ValueError(f"{gpu}: expected 12 matched configurations")
    for key, pair in pairs.items():
        if set(pair) != {DP, COW}:
            raise ValueError(f"{gpu}: missing baseline for {key}")
        for metric in METRICS:
            dp, cow = pair[DP][metric], pair[COW][metric]
            if not 0 < dp < cow or not math.isfinite(cow):
                raise ValueError(f"{gpu}: {key} {metric}: {dp} vs {cow}")

    for workload in sorted(contract.REQUIRED_WORKLOADS):
        knee = [p for key, p in pairs.items() if key[0] == workload and
                p[DP]["is_knee"] and p[COW]["is_knee"]]
        if len(knee) != 3 or len({p[DP]["slice_id"] for p in knee}) != 3:
            raise ValueError(f"{gpu}: expected three knee-point pairs for {workload}")
        dp, cow = (mean(p[b]["itl_p95_ms"] for p in knee) for b in (DP, COW))
        print(f"{gpu} {workload}: mean knee-point P95 ITL {dp:.2f} vs {cow:.2f} ms "
              f"({dp / cow - 1:+.1%})")
    print(f"{gpu}: {len(rows)} L1 records checked, {len(pairs)} paired comparisons passed")
    return rows[0]["model_revision"], rows[0]["ttt_weights_sha256"]


if __name__ == "__main__":
    if audit("a100") != audit("g4"):
        raise ValueError("Model or fast-weight fingerprint differs across GPUs")
    print("L1 checks passed. Request-level and historical Git checks require additional inputs.")
