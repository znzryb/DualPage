# DualPage

**Paper (English preprint):** [DualPage: Dual-Representation Fast-Weight Paging and L2-Aware Kernels for High-Concurrency Test-Time Training LLM Serving (PDF)](paper/DualPage_arXiv.pdf)

DualPage shares read-only fast weights across requests with a common prefix and
stores divergent updates in separate pages. This snapshot contains the English
preprint ([`paper/DualPage_arXiv.pdf`](paper/DualPage_arXiv.pdf)), serving
engine, Triton kernels, tests, experiment drivers and selected measurements.

## Check the published results offline

Run these commands from the repository root with Python 3.10 or newer. They use
the standard library and require no GPU, network connection or model download.

```bash
sha256sum --check --quiet SHA256SUMS
python3 artifact/verify_results.py --mode archived
python3 experiments/eval_contract_r7.py --self-test
python3 artifact/verify_r7_summary.py
```

| Check | Expected result | What it covers |
| --- | --- | --- |
| Archive | 44 pass, 2 warnings, 0 failures | Selected claims from rounds 1–6, including the synthetic B1 replay. The two optional A100 RULER-13 records from round 3 are absent. |
| Contract self-test | 7 positive fixtures accepted, 29 negative fixtures rejected | Synthetic cases. Two additional cases depend on historical commits outside this snapshot. |
| Round 7 | 76 run summaries and 24 paired comparisons | Record schema, GPU telemetry, within-device consistency, model fingerprints and paired results across both devices. |

For each matched configuration, DualPage has lower end-to-end P95 inter-token
latency, peak GPU memory use and wall time than CoW-pLLM-FP32. These are the
mean P95 latencies across the three slices or seeds at each workload's knee,
computed from the supplied records.

| GPU | Workload | DualPage (ms) | CoW-pLLM-FP32 (ms) |
| --- | --- | ---: | ---: |
| A100 40 GB | Mooncake Tool-Agent | 91.04 | 108.05 |
| A100 40 GB | Qwen-Bailian Coder | 58.24 | 67.74 |
| RTX PRO 6000 Blackwell | Mooncake Tool-Agent | 62.81 | 68.94 |
| RTX PRO 6000 Blackwell | Qwen-Bailian Coder | 52.44 | 58.66 |

The archive preserves benchmark measurements and source fingerprints. Machine
names and local paths have been removed. The B1 replay files contain trials
with synthetic input IDs, generated output token IDs and timing samples.
The archive omits original production traces, request logs, model weights and
full generation archives. The run
summaries alone cannot establish per-request SLO attainment, reconstruct the
historical Git trees or replace a fresh GPU run.

The four B1 manifests record the Round 6 measurement source digest
`a7da569b…`. Subsequent engine changes for Round 7 and removal of internal
comments changed the source files. This release has its own digest
`00a94f2f…`. The CPU suite checks the four manifests against the historical
value and the current engine and harness against the release value. A new
run must use a fresh output directory. These checks do not establish that
the released code is byte-identical to the historical measurement code.

## Run the CPU tests and regenerate plots

For a fresh Linux environment, install the CPU dependencies once. The example
uses Python 3.12 and the CPU build of PyTorch.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1
python3 -m pip install -r artifact/requirements-cpu.txt
bash artifact/reproduce_all.sh --tier0-cpu --skip-figures
```

The driver runs pytest first and stops on failure. Five regression probes have
strict expected-failure markers. Reports go to `artifact/outputs/tier0-cpu/`.

**Known CPU test failures.** On Linux x86-64 with AVX-512, Python 3.12 and
PyTorch 2.14.1+cpu, two FP32 comparisons in
`tests/test_subpage_and_precision.py::test_adversarial_mid_chunk_fork_subpage_isolation`
exceeded the original tolerances (`atol=rtol=1e-4`). At fork positions 5 and 6,
one of 32 values differed from the sequential reference by 0.001201 and
0.001397, respectively. Both failures remain visible in pytest. Run the
[offline checks](#check-the-published-results-offline) independently to
verify archived results even if the CPU suite stops early.

Omit `--skip-figures` to render the supported paper plots and round 4
diagnostics after the tests pass. To draw plots separately, run the following.

```bash
python3 paper/scripts/gen_paper_figures.py --paper-only --paper-dir outputs/plots \
  --figs 1,2,4,5b,6,7,10_sens,11,app1,app2,app3,app4
python3 experiments/plot_r5_figures.py --out-dir outputs/ablations
```

These are script identifiers. IDs `8` and `app5` require request-level data
from round 7. ID `9` requires RULER-13 generation archives. Architecture diagrams
are outside the plotting workflow.

## GPU experiments

The Dockerfile offers `cpu-verify` and `gpu-runtime` build targets. Compose
profiles are `cpu-verify`, `gpu-gate` and `gpu-full`. Inspect the commands and
host requirements before using GPU profiles. Some jobs download model weights
or install upstream software, and hardware counters may need elevated host
permissions. The `gpu-full` profile requests `SYS_ADMIN` for profiling.

```bash
docker build --target cpu-verify -f artifact/Dockerfile -t dualpage:cpu .
docker compose -f artifact/docker-compose.yml --profile cpu-verify run --rm cpu-verify
bash artifact/reproduce_all.sh --tier1-l4 --dry-run
bash artifact/reproduce_all.sh --tier2-full --dry-run
```

The two GPU tiers cover earlier benchmarking workflows. Use the separate
round 7 runner to replay production workloads. A replay requires CUDA PyTorch,
Triton, the dependencies in `artifact/requirements-artifact.txt`, the pinned
[Qwen3-4B TTT checkpoint](https://huggingface.co/zhongweixie/inplace-ttt-qwen3-4b-64k-ttt)
and two files obtained under their upstream terms.

- [Mooncake](https://github.com/kvcache-ai/Mooncake) provides `toolagent_trace.jsonl` in the FAST25 release.
- [Qwen-Bailian](https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon) provides `qwen_coder_blksz_16.jsonl`.

Place the two original JSONL files under `traces/`. Check their fingerprints
before running either GPU experiment. Use the same Git checkout for both runs.
The tag `g4` denotes the NVIDIA RTX PRO 6000 Blackwell Server Edition.
Run the matching command on each GPU host and collect both output directories
before the final check.

```bash
export PYTHONPATH="$PWD/src:$PWD/experiments"
python3 experiments/eval_contract_r7.py --stage trace_loader --traces-dir traces
python3 experiments/r7_real_trace_eval.py --stage full_matrix --gpu-tag a100 \
  --traces-dir traces --out-dir outputs/a100
python3 experiments/r7_real_trace_eval.py --stage full_matrix --gpu-tag g4 \
  --traces-dir traces --out-dir outputs/g4
python3 experiments/eval_contract_r7.py --stage full_matrix \
  --a100-dir outputs/a100 --g4-dir outputs/g4
```

The full validator needs both the run summaries and the request-level files
written by the runner. Use `--resume` with the runner to continue a partial run.

## License

The original DualPage code, including the serving engine, Triton kernels, tests
and experiment scripts, is licensed under the [Apache License 2.0](LICENSE).
This license does not cover the [paper](paper/DualPage_arXiv.pdf) or benchmark
data. Third-party software, model weights and workload traces remain subject to
their respective terms.
