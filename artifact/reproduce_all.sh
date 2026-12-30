#!/usr/bin/env bash
# =============================================================================
# DualPage Tiered Artifact Reproduction Driver
# =============================================================================
# Supports three reproduction tiers:
#   --tier0-cpu   (No GPU, ~4–6 min):
#       1) Runs the full CPU-compatible pytest exactness/lifecycle/manager/
#          verifier suite (`tests/`, including strict xfail guards on historical
#          pre-fix probes).
#       2) Runs `verify_results.py` against archived raw JSON/JSONL logs.
#       3) Regenerates paper figures (if `paper/scripts/gen_paper_figures.py`
#          exists) plus Round 3 & Round 4 empirical figures from raw JSONs.
#       4) Optionally runs `--with-cpu-smoke` (`experiments/run_all.py --suite cpu_smoke`).
#
#   --tier1-l4    (1x NVIDIA L4 22 GB or T4 15 GB, ~15–35 min):
#       Fast GPU verification gate reproducing Round 1 L4 gate, Round 3 L4 gate,
#       Round 4 hardware-counter permission probe, Round 4 L4 smoke suites
#       (hw_model, slo_nvml, quality_scout, vllm_cal), and automated verification.
#
#   --tier2-full  (1x NVIDIA A100 40/80 GB, RTX PRO 6000 Blackwell G4 95 GB, or H100):
#       Earlier GPU benchmark matrix with GPU auto-detection, checkpoint resume,
#       clock locking (when CAP_SYS_ADMIN permits), and hardware-measured-only QC.
#
# Usage:
#   bash artifact/reproduce_all.sh --tier0-cpu [--out-dir DIR] [--dry-run]
#   bash artifact/reproduce_all.sh --tier1-l4  [--out-dir DIR] [--dry-run]
#   bash artifact/reproduce_all.sh --tier2-full [--out-dir DIR] [--gpu-profile auto|a100|h100] [--dry-run]
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DUALPAGE_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Deterministic execution defaults
export PYTHONHASHSEED="${PYTHONHASHSEED:-2027}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export TOKENIZERS_PARALLELISM="false"
export MPLBACKEND="Agg"
export PYTHONPATH="${DUALPAGE_ROOT}/src:${DUALPAGE_ROOT}/experiments${PYTHONPATH:+:${PYTHONPATH}}"

TIER=""
OUT_DIR=""
DRY_RUN=0
SKIP_FIGURES=0
WITH_CPU_SMOKE=0
SKIP_VLLM=0
SKIP_PLLM=0
GPU_PROFILE="auto"
CLOCK_MHZ=""
MAX_BATCH_SECONDS=440
SEED=2027

usage() {
    cat <<'EOF'
DualPage Artifact Reproduction Driver

Required tier (pick exactly one):
  --tier0-cpu             CPU-only verification: pytest suite + verify_results.py + figure regeneration
  --tier1-l4              Fast GPU gate (~15–35 min on L4 22 GB / T4 15 GB)
  --tier2-full            Earlier GPU benchmark matrix (A100 40/80 GB / Blackwell G4 95 GB / H100)

Options:
  --out-dir DIR           Output directory (default: <DUALPAGE_ROOT>/artifact/outputs/<tier>)
  --dry-run               Print commands without executing them
  --with-cpu-smoke        (Tier 0) Also run `experiments/run_all.py --suite cpu_smoke`
  --skip-figures          (Tier 0) Skip matplotlib figure regeneration
  --gpu-profile PROFILE   (Tier 2) Override auto-detected Round 3 profile: auto | a100 | h100
  --clock-mhz MHZ         (Tier 1/2) Explicit GPU clock MHz for `r4_hw_profiling_and_model.py --lock-clock`
  --max-batch-seconds N   Time budget per resumable wave batch (default: 440)
  --skip-vllm             (Tier 1/2) Skip upstream vLLM static calibration step
  --skip-pllm             (Tier 2) Skip Round 3 upstream pLLM venv provisioning/head-to-head
  --seed N                Random seed (default: 2027)
  -h, --help              Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --tier0-cpu)       TIER="tier0-cpu"; shift ;;
        --tier1-l4)        TIER="tier1-l4"; shift ;;
        --tier2-full)      TIER="tier2-full"; shift ;;
        --out-dir)         OUT_DIR="$2"; shift 2 ;;
        --dry-run)         DRY_RUN=1; shift ;;
        --with-cpu-smoke)  WITH_CPU_SMOKE=1; shift ;;
        --skip-figures)    SKIP_FIGURES=1; shift ;;
        --gpu-profile)     GPU_PROFILE="$2"; shift 2 ;;
        --clock-mhz)       CLOCK_MHZ="$2"; shift 2 ;;
        --max-batch-seconds) MAX_BATCH_SECONDS="$2"; shift 2 ;;
        --skip-vllm)       SKIP_VLLM=1; shift ;;
        --skip-pllm)       SKIP_PLLM=1; shift ;;
        --seed)            SEED="$2"; shift 2 ;;
        -h|--help)         usage; exit 0 ;;
        *)
            echo "ERROR: Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ -z "${TIER}" ]]; then
    echo "ERROR: Must specify one of --tier0-cpu, --tier1-l4, or --tier2-full." >&2
    usage >&2
    exit 2
fi

if [[ -z "${OUT_DIR}" ]]; then
    OUT_DIR="${DUALPAGE_ROOT}/artifact/outputs/${TIER}"
fi

LOG_FILE="${OUT_DIR}/reproduce.log"
if [[ "${DRY_RUN}" -eq 0 ]]; then
    mkdir -p "${OUT_DIR}"
fi

log() {
    local ts
    ts="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        echo "[${ts}] $*"
    else
        echo "[${ts}] $*" | tee -a "${LOG_FILE}"
    fi
}

run_cmd() {
    log "CMD: $*"
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        return 0
    fi
    "$@" 2>&1 | tee -a "${LOG_FILE}"
}

detect_gpu() {
    python3 - <<'EOF'
import json, shutil, subprocess, sys
info = {"cuda_available": False, "gpu_name": "none", "vram_gib": 0.0, "cc": "0.0", "can_lock_clock": False}
try:
    import torch
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["cuda_available"] = True
        info["gpu_name"] = props.name
        info["vram_gib"] = round(props.total_memory / (1024 ** 3), 2)
        info["cc"] = f"{props.major}.{props.minor}"
except Exception as exc:
    info["torch_error"] = str(exc)

# Detect CAP_SYS_ADMIN (bit 21 of CapEff in /proc/self/status) for ncu / -lgc
try:
    for line in open("/proc/self/status", "r", encoding="utf-8"):
        if line.startswith("CapEff:"):
            cap_eff = int(line.split()[1], 16)
            info["can_lock_clock"] = bool((cap_eff >> 21) & 1) and (shutil.which("nvidia-smi") is not None)
            break
except Exception:
    pass

print(json.dumps(info))
EOF
}

require_gpu() {
    local gpu_json
    gpu_json="$(detect_gpu)"
    log "GPU Probe: ${gpu_json}"
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        return 0
    fi
    local has_cuda
    has_cuda="$(python3 -c 'import json,sys; print("1" if json.loads(sys.argv[1]).get("cuda_available") else "0")' "${gpu_json}")"
    if [[ "${has_cuda}" != "1" ]]; then
        log "ERROR: CUDA GPU is required for --${TIER}, but torch.cuda.is_available() returned False."
        log "Hint: Pass --gpus all (or use docker compose --profile gpu-gate / gpu-full)."
        exit 1
    fi
}

# =============================================================================
# Tier 0: CPU-only verification, pytest suite, archived JSON audit & figures
# =============================================================================
run_tier0_cpu() {
    log "=== Starting Tier 0 (CPU-only Verification & Figure Regeneration) ==="
    log "DUALPAGE_ROOT=${DUALPAGE_ROOT} | OUT_DIR=${OUT_DIR} | PYTHONHASHSEED=${PYTHONHASHSEED}"

    # Step 1: Full CPU-compatible pytest suite (exactness, lifecycle, manager, R2/R3/R4 verifiers)
    log "[Step 1/4] Running DualPage pytest suite on CPU..."
    run_cmd python3 -m pytest "${DUALPAGE_ROOT}/tests" -q --tb=short

    # Step 2: Optional synthetic CPU end-to-end smoke
    if [[ "${WITH_CPU_SMOKE}" -eq 1 ]]; then
        log "[Step 2/4] Running synthetic CPU end-to-end smoke suite..."
        run_cmd python3 "${DUALPAGE_ROOT}/experiments/run_all.py" \
            --suite cpu_smoke \
            --out-dir "${OUT_DIR}/cpu_smoke" \
            --device cpu
    else
        log "[Step 2/4] Skipping optional cpu_smoke (pass --with-cpu-smoke to enable)."
    fi

    # Step 3: Audit all archived raw JSON/JSONL logs & paper claims
    log "[Step 3/4] Running standalone verify_results.py on archived JSON/JSONL logs..."
    run_cmd python3 "${SCRIPT_DIR}/verify_results.py" \
        --mode archived \
        --results-dir "${DUALPAGE_ROOT}/results" \
        --out-json "${OUT_DIR}/verification_report.json" \
        --out-md "${OUT_DIR}/verification_report.md"

    # Step 4: Regenerate paper & empirical figures from raw JSONs (zero hardcoded numbers)
    if [[ "${SKIP_FIGURES}" -eq 1 ]]; then
        log "[Step 4/4] Skipping figure regeneration (--skip-figures)."
    else
        log "[Step 4/4] Regenerating figures from raw archived JSONs..."
        if [[ -f "${DUALPAGE_ROOT}/paper/scripts/gen_paper_figures.py" ]]; then
            run_cmd python3 "${DUALPAGE_ROOT}/paper/scripts/gen_paper_figures.py" \
                --paper-dir "${OUT_DIR}/figures/paper" \
                --paper-only --figs 1,2,4,5b,6,7,10_sens,11,app1,app2,app3,app4
        else
            log "INFO: paper/scripts/gen_paper_figures.py not present; skipping paper figure script."
        fi
        if [[ -f "${DUALPAGE_ROOT}/experiments/plot_r3_figures.py" ]]; then
            local r3_drv_w3="${DUALPAGE_ROOT}/results/round3/a100/w3/m1_select/m1_ruler13_records.jsonl"
            local r3_drv_w4="${DUALPAGE_ROOT}/results/round3/a100/w4/llama_ridge/m1_ruler13_records.jsonl"
            if [[ -f "${r3_drv_w3}" && -f "${r3_drv_w4}" ]]; then
                run_cmd python3 "${DUALPAGE_ROOT}/experiments/plot_r3_figures.py" \
                    --r3-root "${DUALPAGE_ROOT}/results/round3" \
                    --out-dir "${OUT_DIR}/figures/round3"
            else
                log "INFO: Skipping plot_r3_figures.py because the 2 optional >=1 MB Round 3 A100 files are not present."
            fi
        fi
        if [[ -f "${DUALPAGE_ROOT}/experiments/plot_r4_figures.py" ]]; then
            run_cmd python3 "${DUALPAGE_ROOT}/experiments/plot_r4_figures.py" \
                --results-root "${DUALPAGE_ROOT}/results/round4" \
                --out-dir "${OUT_DIR}/figures/round4"
        fi
    fi

    log "=== Tier 0 (CPU-only) COMPLETED SUCCESSFULLY ==="
}

# =============================================================================
# Tier 1: Fast GPU Gate (~15–35 min on NVIDIA L4 22 GB or T4 15 GB)
# =============================================================================
run_tier1_l4() {
    log "=== Starting Tier 1 (Fast L4/T4 GPU Gate, ~15–35 min) ==="
    require_gpu

    local gpu_json can_lock cc
    gpu_json="$(detect_gpu)"
    can_lock="$(python3 -c 'import json,sys; print("1" if json.loads(sys.argv[1]).get("can_lock_clock") else "0")' "${gpu_json}")"
    cc="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1]).get("cc", "0.0"))' "${gpu_json}")"

    local lock_args=()
    if [[ "${can_lock}" == "1" ]]; then
        lock_args+=(--lock-clock)
        if [[ -n "${CLOCK_MHZ}" ]]; then
            lock_args+=(--clock-mhz "${CLOCK_MHZ}")
        fi
    else
        log "INFO: CAP_SYS_ADMIN unavailable; running clean timing without --lock-clock (ncu counters may report fail-closed not_collected)."
    fi

    # Step 1: Round 4 hardware counter & profiling permission probe (~2 min)
    log "[Step 1/6] Running Round 4 hardware counter permission probe..."
    run_cmd python3 "${DUALPAGE_ROOT}/experiments/probe_r4_hw_counters.py" \
        --out-dir "${OUT_DIR}/r4_probe"

    # Step 2: Round 1 L4 Gate (E1 exactness, E4 CUDA Graph zero-sync audit, E3 skew/rollback, E2 sweep)
    log "[Step 2/6] Running Round 1 L4 verification gate (E1–E4)..."
    run_cmd python3 "${DUALPAGE_ROOT}/experiments/run_all.py" \
        --suite l4_gate \
        --out-dir "${OUT_DIR}/r1_l4_gate" \
        --max-batch-seconds "${MAX_BATCH_SECONDS}" \
        --resume \
        --device cuda

    # Step 3: Round 3 L4 Gate (M5 Triton 0-spill smoke, M3 w5 hetero mixed, Llama-8B ridge 8K)
    log "[Step 3/6] Running Round 3 L4 verification gate..."
    local t1_r3_extra=(
        --pllm-venv "${OUT_DIR}/pllm_venv"
        --pllm-repo-dir "${OUT_DIR}/pLLM_upstream"
    )
    if [[ "${SKIP_PLLM}" -eq 1 ]]; then
        t1_r3_extra+=(--skip-step m4_pllm_install,r3_pllm_smoke)
    fi
    run_cmd python3 "${DUALPAGE_ROOT}/experiments/run_r3_all.py" \
        --wave l4_gate \
        --gpu-profile l4 \
        --out-root "${OUT_DIR}/r3_l4_gate" \
        --max-batch-seconds "${MAX_BATCH_SECONDS}" \
        --seed "${SEED}" \
        --resume \
        --device cuda \
        "${t1_r3_extra[@]}"

    # Step 4: Round 4 Hardware Profiling & Anchor-Dual Analytical Model (--smoke, <3 min)
    log "[Step 4/6] Running Round 4 hardware profiling & analytical model (--smoke)..."
    run_cmd python3 "${DUALPAGE_ROOT}/experiments/r4_hw_profiling_and_model.py" \
        --smoke \
        "${lock_args[@]}" \
        --out-dir "${OUT_DIR}/r4_l4_gate/hw_model"

    # Step 5: Round 4 SLO Goodput & NVML Telemetry (--smoke) + Multi-Family Quality Scout (Qwen3-4B)
    log "[Step 5/6] Running Round 4 SLO+NVML smoke & Qwen3-4B quality scout..."
    run_cmd python3 "${DUALPAGE_ROOT}/experiments/r4_slo_goodput_and_telemetry.py" \
        --smoke \
        --out-dir "${OUT_DIR}/r4_l4_gate/slo_nvml" \
        --max-batch-seconds "${MAX_BATCH_SECONDS}" \
        --seed "${SEED}" \
        --resume \
        --device cuda

    if [[ "${cc}" != "7.5" ]]; then
        run_cmd python3 "${DUALPAGE_ROOT}/experiments/r4_multifamily_ttt_quality.py" \
            --scout \
            --model-family qwen3_4b_ttt \
            --out-dir "${OUT_DIR}/r4_l4_gate/quality_scout/qwen3_4b_ttt" \
            --max-batch-seconds "${MAX_BATCH_SECONDS}" \
            --seed "${SEED}" \
            --resume \
            --device cuda
    else
        log "INFO: Detected Turing SM 7.5 (T4, no native BF16); skipping BF16 Qwen3-4B quality scout."
    fi

    if [[ "${SKIP_VLLM}" -eq 0 ]]; then
        log "[Step 5b] Running Round 4 upstream vLLM static calibration (--smoke; fail-closed if vLLM absent)..."
        run_cmd python3 "${DUALPAGE_ROOT}/experiments/r4_vllm_static_calibration.py" \
            --smoke \
            --models Qwen/Qwen3-4B \
            --out-dir "${OUT_DIR}/r4_l4_gate/vllm_cal" \
            --seed "${SEED}"
    fi

    # Step 6: Automated verification of reproduced hardware-measured artifacts
    log "[Step 6/6] Auditing reproduced Tier 1 artifacts via verify_results.py..."
    run_cmd python3 "${SCRIPT_DIR}/verify_results.py" \
        --mode reproduced \
        --results-dir "${OUT_DIR}" \
        --out-json "${OUT_DIR}/verification_report.json" \
        --out-md "${OUT_DIR}/verification_report.md"

    log "=== Tier 1 (L4/T4 GPU Gate) COMPLETED SUCCESSFULLY ==="
}

# =============================================================================
# Tier 2: Full Evaluation Matrix (A100 40/80 GB, Blackwell G4 95 GB, H100)
# =============================================================================
run_tier2_full() {
    log "=== Starting Tier 2 (Full Evaluation Matrix) ==="
    require_gpu

    local gpu_json gpu_name vram_gib cc can_lock resolved_profile resolved_clock
    gpu_json="$(detect_gpu)"
    gpu_name="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1]).get("gpu_name", "unknown"))' "${gpu_json}")"
    vram_gib="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1]).get("vram_gib", 0.0))' "${gpu_json}")"
    cc="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1]).get("cc", "0.0"))' "${gpu_json}")"
    can_lock="$(python3 -c 'import json,sys; print("1" if json.loads(sys.argv[1]).get("can_lock_clock") else "0")' "${gpu_json}")"

    if [[ "${GPU_PROFILE}" == "auto" ]]; then
        resolved_profile="$(python3 -c 'import sys; print("h100" if float(sys.argv[1]) >= 70.0 else "a100")' "${vram_gib}")"
    else
        resolved_profile="${GPU_PROFILE}"
    fi

    resolved_clock="${CLOCK_MHZ}"
    if [[ -z "${resolved_clock}" ]]; then
        case "${cc}" in
            8.0)  resolved_clock="1410" ;;  # A100-SXM4 reference lock frequency
            12.0) resolved_clock="2430" ;;  # RTX PRO 6000 Blackwell G4 reference lock frequency
            8.9)  resolved_clock="2040" ;;  # NVIDIA L4 reference lock frequency
            *)    resolved_clock="" ;;
        esac
    fi

    log "Auto-detected GPU='${gpu_name}' | VRAM=${vram_gib} GiB | CC=${cc} | R3_PROFILE=${resolved_profile} | LOCK_CLOCK=${can_lock} (${resolved_clock:-default} MHz)"

    local lock_args=()
    if [[ "${can_lock}" == "1" ]]; then
        lock_args+=(--lock-clock)
        if [[ -n "${resolved_clock}" ]]; then
            lock_args+=(--clock-mhz "${resolved_clock}")
        fi
    else
        log "WARN: CAP_SYS_ADMIN not granted; running without --lock-clock. For ncu hardware counters, re-run with --cap-add=SYS_ADMIN."
    fi

    # Part A: Round 4 Hardware Profiling, ncu Counters, Triton Proton & Analytical Model
    log "[Part A/5] Round 4 Hardware Probe + Full HW Profiling & Analytical Model..."
    run_cmd python3 "${DUALPAGE_ROOT}/experiments/probe_r4_hw_counters.py" \
        --out-dir "${OUT_DIR}/round4/hw_probe"

    run_cmd python3 "${DUALPAGE_ROOT}/experiments/r4_hw_profiling_and_model.py" \
        --full \
        "${lock_args[@]}" \
        --out-dir "${OUT_DIR}/round4/hw_model"

    # Part B: Round 4 Upstream vLLM Static Calibration (fail-closed on SM 12.0 or missing vLLM)
    if [[ "${SKIP_VLLM}" -eq 0 ]]; then
        log "[Part B/5] Round 4 Upstream vLLM Static Calibration (Qwen/Qwen3-4B)..."
        run_cmd python3 "${DUALPAGE_ROOT}/experiments/r4_vllm_static_calibration.py" \
            --smoke \
            --models Qwen/Qwen3-4B \
            --out-dir "${OUT_DIR}/round4/vllm_cal/smoke_qwen3_4b" \
            --seed "${SEED}"
    else
        log "[Part B/5] Skipping vLLM static calibration (--skip-vllm)."
    fi

    # Part C: Round 4 Multi-QPS Joint SLO Goodput & Real NVML Telemetry (4 trace families)
    log "[Part C/5] Round 4 Multi-QPS SLO Goodput & Real NVML Energy Telemetry..."
    local qps_sweep="0.50,1.00,2.00"
    if [[ "${resolved_profile}" == "h100" ]]; then
        qps_sweep="0.50,1.00,2.00,4.00"
    fi
    for tr in sharegpt azure_conv azure_code code_agent; do
        run_cmd python3 "${DUALPAGE_ROOT}/experiments/r4_slo_goodput_and_telemetry.py" \
            --smoke \
            --traces "${tr}" \
            --qps-list "${qps_sweep}" \
            --hw-telemetry-qps 1.00 \
            --num-reqs 32 \
            --out-dir "${OUT_DIR}/round4/slo_nvml/${tr}" \
            --max-batch-seconds "${MAX_BATCH_SECONDS}" \
            --seed "${SEED}" \
            --resume \
            --device cuda
    done

    # Part D: Round 4 Multi-Family Pretrained TTT Quality & Exact Parity (3 model families)
    log "[Part D/5] Round 4 Three-Family Pretrained TTT Exactness & Stop-Loss Scout..."
    run_cmd python3 "${DUALPAGE_ROOT}/experiments/r4_multifamily_ttt_quality.py" \
        --scout \
        --model-family mistral7b_nhs \
        --ttt-update-mode chunk_sgd \
        --out-dir "${OUT_DIR}/round4/quality_scout/mistral7b_nhs" \
        --max-batch-seconds "${MAX_BATCH_SECONDS}" \
        --seed "${SEED}" \
        --resume \
        --device cuda

    run_cmd python3 "${DUALPAGE_ROOT}/experiments/r4_multifamily_ttt_quality.py" \
        --scout \
        --model-family llama8b_nhs \
        --ttt-update-mode closed_form_ridge \
        --out-dir "${OUT_DIR}/round4/quality_scout/llama8b_nhs" \
        --max-batch-seconds "${MAX_BATCH_SECONDS}" \
        --seed "${SEED}" \
        --resume \
        --device cuda

    run_cmd python3 "${DUALPAGE_ROOT}/experiments/r4_multifamily_ttt_quality.py" \
        --scout \
        --model-family qwen3_4b_ttt \
        --ttt-update-mode chunk_sgd \
        --out-dir "${OUT_DIR}/round4/quality_scout/qwen3_4b_ttt" \
        --max-batch-seconds "${MAX_BATCH_SECONDS}" \
        --seed "${SEED}" \
        --resume \
        --device cuda

    # Part E: Round 3 Full Waves w0–w5 (resumable, checkpointed; covers pLLM v0.6.0, M3 W1–W5,
    # wall-clock traces, Select-TTT, Llama-8B Ridge, 48K/64K T2, and Qwen3-14B scaling)
    log "[Part E/5] Round 3 Waves w0–w5 (profile=${resolved_profile}, resumable)..."
    local r3_extra=(
        --pllm-venv "${OUT_DIR}/pllm_venv"
        --pllm-repo-dir "${OUT_DIR}/pLLM_upstream"
    )
    if [[ "${SKIP_PLLM}" -eq 1 ]]; then
        r3_extra+=(--skip-step w0_pllm_venv_setup,w1_r3_pllm_h2h)
    fi
    for wave in w0 w1 w2 w3 w4 w5; do
        log "  -> Round 3 Wave ${wave}..."
        run_cmd python3 "${DUALPAGE_ROOT}/experiments/run_r3_all.py" \
            --wave "${wave}" \
            --gpu-profile "${resolved_profile}" \
            --out-root "${OUT_DIR}/round3" \
            --max-batch-seconds "${MAX_BATCH_SECONDS}" \
            --seed "${SEED}" \
            --resume \
            --device cuda \
            "${r3_extra[@]}"
    done

    # Final Hardware-Measured-Only Verification Audit
    log "[Final Audit] Running verify_results.py on reproduced Tier 2 outputs..."
    run_cmd python3 "${SCRIPT_DIR}/verify_results.py" \
        --mode reproduced \
        --results-dir "${OUT_DIR}" \
        --out-json "${OUT_DIR}/verification_report.json" \
        --out-md "${OUT_DIR}/verification_report.md"

    log "=== Tier 2 (Full Evaluation Matrix) COMPLETED SUCCESSFULLY ==="
}

case "${TIER}" in
    tier0-cpu)  run_tier0_cpu ;;
    tier1-l4)   run_tier1_l4 ;;
    tier2-full) run_tier2_full ;;
esac
