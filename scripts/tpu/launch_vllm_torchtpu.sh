#!/usr/bin/env bash
# Launch Gemma 4 on Cloud TPU v7x (Ironwood) or TPU v6e (Trillium) using vLLM-TorchTPU.
# `vllm_torchtpu` registers automatically via `vllm.platform_plugins` (no --device flag needed).
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-google/gemma-4-26B-A4B-it}"
TP_SIZE="${TP_SIZE:-8}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-128}"
MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS:-8192}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8}"
ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-true}"
CHECK_RECOMPILATION="${CHECK_RECOMPILATION:-0}"
USE_DOCKER="${USE_DOCKER:-false}"
DOCKER_IMAGE="${DOCKER_IMAGE:-vllm/vllm-torchtpu:latest}"

export TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT="${TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT:-/mnt/disks/tpu_cache/torchtpu_tier3}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-/mnt/disks/tpu_cache/vllm_cache}"
export VLLM_XLA_CACHE_PATH="${VLLM_XLA_CACHE_PATH:-${VLLM_CACHE_ROOT}/xla}"
export VLLM_XLA_CHECK_RECOMPILATION="${CHECK_RECOMPILATION}"
export HF_HOME="${HF_HOME:-/mnt/disks/tpu_cache/hf_home}"
mkdir -p "${TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT}" "${VLLM_CACHE_ROOT}" "${VLLM_XLA_CACHE_PATH}" "${HF_HOME}"

CACHE_FLAG="--enable-prefix-caching"
if [[ "${ENABLE_PREFIX_CACHING}" == "false" ]]; then
  echo "==> [Ablation Mode] Disabling vLLM Automatic Prefix Caching (--no-enable-prefix-caching)"
  CACHE_FLAG="--no-enable-prefix-caching"
fi

# Note on Gemma 4 + TorchTPU:
# - `--disable-chunked-mm-input` prevents heterogeneous head-dim XLA graph surprises across Gemma 4's
#   alternating local sliding-window and global full-attention layers.
# - `--reasoning-parser gemma4` separates `<|channel>thought\n...<channel|>` into `reasoning_content`.
# - `--enable-prompt-tokens-details` exposes `usage.prompt_tokens_details.cached_tokens` in responses.
VLLM_ARGS=(
  "${MODEL_PATH}"
  --tensor-parallel-size "${TP_SIZE}"
  --max-model-len "${MAX_MODEL_LEN}"
  --max-num-seqs "${MAX_NUM_SEQS}"
  --max-num-batched-tokens "${MAX_BATCHED_TOKENS}"
  --kv-cache-dtype "${KV_CACHE_DTYPE}"
  --disable-chunked-mm-input
  --reasoning-parser gemma4
  --async-scheduling
  "${CACHE_FLAG}"
  --enable-prompt-tokens-details
  --host 0.0.0.0
  --port "${PORT}"
)

echo "==> Launching vLLM-TorchTPU for ${MODEL_PATH} on port ${PORT} (TP=${TP_SIZE}, KV=${KV_CACHE_DTYPE})..."
if [[ "${USE_DOCKER}" == "true" ]]; then
  docker run --rm -it \
    --privileged \
    --network host \
    --shm-size 64g \
    -e HF_TOKEN="${HF_TOKEN:-}" \
    -e TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT=/cache/torchtpu_tier3 \
    -e VLLM_CACHE_ROOT=/cache/vllm_cache \
    -e VLLM_XLA_CACHE_PATH=/cache/vllm_cache/xla \
    -e VLLM_XLA_CHECK_RECOMPILATION="${CHECK_RECOMPILATION}" \
    -v "${TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT}:/cache/torchtpu_tier3" \
    -v "${VLLM_CACHE_ROOT}:/cache/vllm_cache" \
    -v "${HF_HOME}:/root/.cache/huggingface" \
    "${DOCKER_IMAGE}" \
    vllm serve "${VLLM_ARGS[@]}"
else
  exec vllm serve "${VLLM_ARGS[@]}"
fi
