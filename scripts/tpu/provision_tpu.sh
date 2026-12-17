#!/usr/bin/env bash
# Provision a Cloud TPU v7x (Ironwood) or TPU v6e (Trillium) VM and configure
# persistent Tier-3 TorchTPU + vLLM XLA compilation caches.
set -euo pipefail

PROJECT_ID="${PROJECT_ID:?Set PROJECT_ID to your Google Cloud project ID}"
ZONE="${ZONE:-us-central1-b}"
TPU_NAME="${TPU_NAME:-gemma4-safety-tpu}"
# Recommended: tpu7x-8 (single-host 4 chips / 8 TensorCores) or v6e-8 (Trillium 8 chips)
ACCELERATOR_TYPE="${ACCELERATOR_TYPE:-tpu7x-8}"
RUNTIME_VERSION="${RUNTIME_VERSION:-v2-alpha-tpuv7}"
SPOT="${SPOT:-true}"

SPOT_FLAG=""
if [[ "${SPOT}" == "true" ]]; then
  SPOT_FLAG="--spot"
fi

echo "==> Creating Cloud TPU VM '${TPU_NAME}' (${ACCELERATOR_TYPE}) in ${ZONE}..."
gcloud compute tpus tpu-vm create "${TPU_NAME}" \
  --project="${PROJECT_ID}" \
  --zone="${ZONE}" \
  --accelerator-type="${ACCELERATOR_TYPE}" \
  --version="${RUNTIME_VERSION}" \
  ${SPOT_FLAG}

echo "==> Initializing persistent TorchTPU Tier-3 & vLLM compilation cache directories..."
gcloud compute tpus tpu-vm ssh "${TPU_NAME}" \
  --project="${PROJECT_ID}" \
  --zone="${ZONE}" \
  --command="
    set -euo pipefail
    sudo mkdir -p /mnt/disks/tpu_cache/torchtpu_tier3 /mnt/disks/tpu_cache/vllm_cache /mnt/disks/tpu_cache/hf_home
    sudo chown -R \$(whoami):\$(whoami) /mnt/disks/tpu_cache
    grep -q 'TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT' ~/.bashrc || cat << 'EOF' >> ~/.bashrc
export TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT=/mnt/disks/tpu_cache/torchtpu_tier3
export VLLM_CACHE_ROOT=/mnt/disks/tpu_cache/vllm_cache
export VLLM_XLA_CACHE_PATH=/mnt/disks/tpu_cache/vllm_cache/xla
export HF_HOME=/mnt/disks/tpu_cache/hf_home
EOF
    echo 'Cloud TPU cache directories configured successfully.'
  "
