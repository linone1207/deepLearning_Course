#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python}"
BASE_CONFIG="${BASE_CONFIG:-config.autodl.v4_max.json}"
DEVICE="${DEVICE:-cuda}"
EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-runs/moe_full_ablation_training}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"

MOE_DIR="${EXPERIMENT_ROOT}/with_moe"
NO_MOE_DIR="${EXPERIMENT_ROOT}/without_moe"
RESULT_DIR="${EXPERIMENT_ROOT}/full_modality_results"
LOG_DIR="${EXPERIMENT_ROOT}/logs"
MOE_CHECKPOINT="${MOE_DIR}/best_model.pt"
NO_MOE_CHECKPOINT="${NO_MOE_DIR}/best_model.pt"

mkdir -p "${MOE_DIR}" "${NO_MOE_DIR}" "${RESULT_DIR}" "${LOG_DIR}"

echo "Base config: ${BASE_CONFIG}"
echo "Device: ${DEVICE}"
echo "Experiment root: ${EXPERIMENT_ROOT}"
echo "The same base config and random seed are used for both training runs."

if [[ "${SKIP_TRAIN}" != "1" ]]; then
  echo
  echo "==================== [1/3] Train V4 with MoE ===================="
  "${PYTHON_BIN}" -u train.py     --config "${BASE_CONFIG}"     --device "${DEVICE}"     --use-moe true     --use-moe-balance-loss true     --output-dir "${MOE_DIR}"     2>&1 | tee "${LOG_DIR}/train_with_moe.log"

  if [[ ! -f "${MOE_CHECKPOINT}" ]]; then
    echo "ERROR: MoE checkpoint was not created: ${MOE_CHECKPOINT}" >&2
    exit 1
  fi

  echo
  echo "=================== [2/3] Train V4 without MoE =================="
  "${PYTHON_BIN}" -u train.py     --config "${BASE_CONFIG}"     --device "${DEVICE}"     --use-moe false     --use-moe-balance-loss false     --moe-balance-weight 0     --moe-route-weight 0     --output-dir "${NO_MOE_DIR}"     2>&1 | tee "${LOG_DIR}/train_without_moe.log"

  if [[ ! -f "${NO_MOE_CHECKPOINT}" ]]; then
    echo "ERROR: no-MoE checkpoint was not created: ${NO_MOE_CHECKPOINT}" >&2
    exit 1
  fi
else
  echo "SKIP_TRAIN=1: reuse existing checkpoints."
  for checkpoint in "${MOE_CHECKPOINT}" "${NO_MOE_CHECKPOINT}"; do
    if [[ ! -f "${checkpoint}" ]]; then
      echo "ERROR: required checkpoint not found: ${checkpoint}" >&2
      exit 1
    fi
  done
fi

echo
echo "=========== [3/3] Full whole-modality missing evaluation =========="
"${PYTHON_BIN}" -u evaluate_full_modality_moe_ablation.py   --config "${BASE_CONFIG}"   --moe-checkpoint "${MOE_CHECKPOINT}"   --no-moe-checkpoint "${NO_MOE_CHECKPOINT}"   --device "${DEVICE}"   --output-dir "${RESULT_DIR}"   2>&1 | tee "${LOG_DIR}/evaluate_full_modality_ablation.log"

echo
echo "DONE"
echo "MoE checkpoint: ${MOE_CHECKPOINT}"
echo "No-MoE checkpoint: ${NO_MOE_CHECKPOINT}"
echo "Comparison results: ${RESULT_DIR}"
echo "Logs: ${LOG_DIR}"
