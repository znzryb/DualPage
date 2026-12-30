# syntax=docker/dockerfile:1.7
# =============================================================================
# DualPage Reproducible Artifact Evaluation Container
# =============================================================================
# Build context: project root (parent directory of `artifact/`).
#
# Targets:
#   1. `cpu-verify`   (lightweight, no GPU required):
#        docker build --target cpu-verify -f artifact/Dockerfile -t dualpage:cpu .
#        Runs CPU exactness/lifecycle/manager/verifier pytest suite,
#        verifies archived Round 1–4 JSONs via `verify_results.py`, and
#        regenerates paper & round figures.
#
#   2. `gpu-runtime`  (default; NVIDIA CUDA 13.0 + PyTorch + Triton):
#        docker build --target gpu-runtime -f artifact/Dockerfile -t dualpage:gpu .
#        Supports Tier 1 (L4/T4 fast gate) and Tier 2 (A100 / Blackwell G4 / H100).
#
# GPU Architecture Compatibility Notes (verified in Round 1–4 raw JSONs):
#   - sm_75 (Tesla T4, 14.56 GiB):
#       FP16/FP32 Triton kernels verified (`n_spills=0`). Native BF16 is
#       unsupported on Turing; upstream pLLM BF16 fails as expected on sm_75.
#   - sm_80 (NVIDIA A100-SXM4-40GB / 80GB):
#       Full BF16, CUDA Graphs, `ncu 2025.3.1.0`, Triton Proton PC sampling,
#       NVML telemetry, and upstream `vLLM 0.36.0` / `pLLM v0.6.0` verified.
#   - sm_89 (NVIDIA L4, 22.03 GiB):
#       Full BF16, CUDA Graphs, `ncu`, Triton Proton, and Tier 1 gate verified.
#   - sm_120 (NVIDIA RTX PRO 6000 Blackwell G4, 94.97 GiB):
#       Requires host driver >= 580.82, CUDA 13.0, PyTorch 2.14.x+cu130, and
#       Triton 3.8.0. All DualPage Triton kernels (`n_spills=0`), `ncu`,
#       Proton PC sampling, and 64K / Qwen3-14B runs are verified.
#       Caveat: prebuilt upstream `vllm==0.36.0` wheels hit
#       `cudaErrorUnsupportedPtxVersion` on sm_120 (handled fail-closed).
# =============================================================================

ARG CUDA_BASE_IMAGE=nvidia/cuda:13.0.1-devel-ubuntu24.04
ARG PYTHON_CPU_IMAGE=python:3.12-slim-bookworm
ARG TORCH_CPU_VERSION=2.14.1
ARG TORCH_CUDA_VERSION=2.14.1
ARG TORCH_CUDA_INDEX=https://download.pytorch.org/whl/cu130
ARG TRITON_VERSION=3.8.0
ARG AE_UID=1000
ARG AE_GID=1000

# =============================================================================
# Stage 1: Lightweight CPU-only verification & figure-regeneration target
# =============================================================================
FROM ${PYTHON_CPU_IMAGE} AS cpu-verify

ARG TORCH_CPU_VERSION
ARG AE_UID
ARG AE_GID

LABEL org.opencontainers.image.title="DualPage Artifact (CPU Verification)" \
      org.opencontainers.image.description="CPU exactness tests, Round 1-4 JSON verification, and figure regeneration for DualPage"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONHASHSEED=2027 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=4 \
    TOKENIZERS_PARALLELISM=false \
    MPLBACKEND=Agg \
    HF_HOME=/cache/huggingface \
    DUALPAGE_ROOT=/workspace/dualpage \
    PYTHONPATH=/workspace/dualpage/src:/workspace/dualpage/experiments

RUN apt-get update && apt-get install -y --no-install-recommends \
        bash \
        ca-certificates \
        curl \
        git \
        libgomp1 \
        procps \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/dualpage

# Layer-cached dependency install (requirements copied before source code)
COPY artifact/requirements-cpu.txt /tmp/requirements-artifact.txt
RUN python3 -m pip install --upgrade pip setuptools wheel \
    && python3 -m pip install \
        --index-url https://download.pytorch.org/whl/cpu \
        "torch==${TORCH_CPU_VERSION}" \
    && python3 -m pip install -r /tmp/requirements-artifact.txt \
    && rm -f /tmp/requirements-artifact.txt

# Copy DualPage repository payload (honoring artifact/Dockerfile.dockerignore)
COPY README.md LICENSE /workspace/dualpage/
COPY src/ /workspace/dualpage/src/
COPY tests/ /workspace/dualpage/tests/
COPY experiments/ /workspace/dualpage/experiments/
COPY results/ /workspace/dualpage/results/
COPY artifact/ /workspace/dualpage/artifact/
# Copy paper/scripts if present (never fails if absent)
RUN --mount=type=bind,source=.,target=/tmp/build_ctx \
    if [ -d /tmp/build_ctx/paper/scripts ]; then \
        mkdir -p /workspace/dualpage/paper/scripts && \
        cp -a /tmp/build_ctx/paper/scripts/. /workspace/dualpage/paper/scripts/; \
    fi

RUN chmod +x /workspace/dualpage/artifact/reproduce_all.sh \
    && groupadd --gid "${AE_GID}" aeuser \
    && useradd --uid "${AE_UID}" --gid "${AE_GID}" --create-home --shell /bin/bash aeuser \
    && mkdir -p /cache/huggingface /outputs \
    && chown -R aeuser:aeuser /workspace/dualpage /cache/huggingface /outputs

USER aeuser

CMD ["bash", "artifact/reproduce_all.sh", "--tier0-cpu", "--out-dir", "/outputs/tier0_cpu"]

# =============================================================================
# Stage 2: Full NVIDIA CUDA GPU runtime (sm_75 / sm_80 / sm_89 / sm_120)
# =============================================================================
FROM ${CUDA_BASE_IMAGE} AS gpu-runtime

ARG TORCH_CUDA_VERSION
ARG TORCH_CUDA_INDEX
ARG TRITON_VERSION
ARG AE_UID
ARG AE_GID

LABEL org.opencontainers.image.title="DualPage Artifact (CUDA GPU Runtime)" \
      org.opencontainers.image.description="Reproducible CUDA 13.0 + PyTorch + Triton artifact for DualPage (T4/L4/A100/Blackwell G4)"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONHASHSEED=2027 \
    CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    CUDA_DEVICE_ORDER=PCI_BUS_ID \
    TORCH_CUDA_ARCH_LIST="7.5;8.0;8.9;12.0+PTX" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TOKENIZERS_PARALLELISM=false \
    MPLBACKEND=Agg \
    HF_HOME=/cache/huggingface \
    TRITON_CACHE_DIR=/cache/triton \
    DUALPAGE_ROOT=/workspace/dualpage \
    PYTHONPATH=/workspace/dualpage/src:/workspace/dualpage/experiments \
    PATH="/opt/dualpage-venv/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
        bash \
        build-essential \
        ca-certificates \
        curl \
        git \
        libgomp1 \
        ninja-build \
        pciutils \
        procps \
        python3 \
        python3-dev \
        python3-pip \
        python3-venv \
    && rm -rf /var/lib/apt/lists/*

# Create an isolated venv so Ubuntu 24.04 PEP 668 externally-managed checks stay clean
RUN python3 -m venv /opt/dualpage-venv \
    && /opt/dualpage-venv/bin/python -m pip install --upgrade pip setuptools wheel uv

WORKDIR /workspace/dualpage

# Layer-cached dependency install (CUDA PyTorch + Triton + artifact deps)
COPY artifact/requirements-artifact.txt /tmp/requirements-artifact.txt
RUN /opt/dualpage-venv/bin/python -m pip install \
        --index-url "${TORCH_CUDA_INDEX}" \
        "torch==${TORCH_CUDA_VERSION}" \
    && /opt/dualpage-venv/bin/python -m pip install \
        "triton==${TRITON_VERSION}" \
        -r /tmp/requirements-artifact.txt \
    && rm -f /tmp/requirements-artifact.txt

# Copy DualPage repository payload
COPY README.md LICENSE /workspace/dualpage/
COPY src/ /workspace/dualpage/src/
COPY tests/ /workspace/dualpage/tests/
COPY experiments/ /workspace/dualpage/experiments/
COPY results/ /workspace/dualpage/results/
COPY artifact/ /workspace/dualpage/artifact/
# Copy paper/scripts if present (never fails if absent)
RUN --mount=type=bind,source=.,target=/tmp/build_ctx \
    if [ -d /tmp/build_ctx/paper/scripts ]; then \
        mkdir -p /workspace/dualpage/paper/scripts && \
        cp -a /tmp/build_ctx/paper/scripts/. /workspace/dualpage/paper/scripts/; \
    fi

# Create non-root user (handle Ubuntu 24.04 default uid 1000 `ubuntu` gracefully)
RUN chmod +x /workspace/dualpage/artifact/reproduce_all.sh \
    && if getent passwd "${AE_UID}" >/dev/null 2>&1; then \
         EXISTING_USER="$(getent passwd "${AE_UID}" | cut -d: -f1)"; \
         usermod -l aeuser -d /home/aeuser -m "${EXISTING_USER}" 2>/dev/null || true; \
         groupmod -n aeuser "${EXISTING_USER}" 2>/dev/null || true; \
       else \
         groupadd --gid "${AE_GID}" aeuser \
         && useradd --uid "${AE_UID}" --gid "${AE_GID}" --create-home --shell /bin/bash aeuser; \
       fi \
    && mkdir -p /cache/huggingface /cache/triton /outputs \
    && chown -R aeuser:aeuser /workspace/dualpage /cache /outputs /opt/dualpage-venv

# Default to non-root user for safety.
# Note: For `ncu` hardware counter profiling and `nvidia-smi -lgc` clock locking
# on hosts with `NVreg_RestrictProfilingToAdminUsers=1`, run container with
# `--cap-add=SYS_ADMIN` (configured automatically in docker-compose `gpu-full`).
USER aeuser

CMD ["bash", "artifact/reproduce_all.sh", "--tier1-l4", "--out-dir", "/outputs/tier1_l4"]
