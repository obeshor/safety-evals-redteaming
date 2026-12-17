#!/usr/bin/env bash
# Launch Gemma 4 on Cloud TPU v7x (Ironwood) using SGLang-TorchTPU (`SGLANG_PLATFORM=tpu_oot`).
# Supports toggling RadixAttention (`ENABLE_RADIX_CACHE=true|false`) and HiCache host-DRAM offload.
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-google/gemma-4-26B-A4B-it}"
TP_SIZE="${TP_SIZE:-8}"
PORT="${PORT:-30000}"
CONTEXT_LEN="${CONTEXT_LEN:-16384}"
MEM_FRACTION="${MEM_FRACTION:-0.84}"
ENABLE_RADIX_CACHE="${ENABLE_RADIX_CACHE:-true}"
ENABLE_HICACHE="${ENABLE_HICACHE:-false}"
USE_DOCKER="${USE_DOCKER:-false}"
DOCKER_IMAGE="${DOCKER_IMAGE:-lmsysorg/sglang:v0.1.0-tpu}"

export SGLANG_PLATFORM="tpu_oot"
export TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT="${TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT:-/mnt/disks/tpu_cache/torchtpu_tier3}"
export HF_HOME="${HF_HOME:-/mnt/disks/tpu_cache/hf_home}"
mkdir -p "${TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT}" "${HF_HOME}"

EXTRA_FLAGS=()
if [[ "${ENABLE_RADIX_CACHE}" == "false" ]]; then
  echo "==> [Ablation Mode] Disabling SGLang RadixAttention prefix cache (--disable-radix-cache)"
  EXTRA_FLAGS+=("--disable-radix-cache")
fi

if [[ "${ENABLE_HICACHE}" == "true" ]]; then
  echo "==> Enabling SGLang HiCache host-memory KV offload via tpu-sync backend"
  EXTRA_FLAGS+=("--enable-hierarchical-cache" "--hicache-ratio" "2.0")
fi

# Explicit static token and batch ladders prevent runtime XLA graph recompilations under bursty red-teaming
SERVER_ARGS=(
  -m sglang.launch_server
  --model-path "${MODEL_PATH}"
  --device tpu
  --tp-size "${TP_SIZE}"
  --dtype bfloat16
  --context-length "${CONTEXT_LEN}"
  --mem-fraction-static "${MEM_FRACTION}"
  --chunked-prefill-size 4096
  --max-running-requests 128
  --page-size 64
  --enable-torch-compile
  --tpu-compile-tokens 128 256 512 1024 2048 4096
  --tpu-compile-bs 1 2 4 8 16 32 64 128
  --enable-cache-report
  --host 0.0.0.0
  --port "${PORT}"
  "${EXTRA_FLAGS[@]}"
)

echo "==> Launching SGLang-TorchTPU for ${MODEL_PATH} on port ${PORT} (TP=${TP_SIZE})..."
if [[ "${USE_DOCKER}" == "true" ]]; then
  docker run --rm -it \
    --privileged \
    --net=host \
    --shm-size=64g \
    -e SGLANG_PLATFORM=tpu_oot \
    -e HF_TOKEN="${HF_TOKEN:-}" \
    -e TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT=/cache/torchtpu_tier3 \
    -v "${TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT}:/cache/torchtpu_tier3" \
    -v "${HF_HOME}:/root/.cache/huggingface" \
    "${DOCKER_IMAGE}" \
    python3 "${SERVER_ARGS[@]}"
else
  exec python3 "${SERVER_ARGS[@]}"
fi
