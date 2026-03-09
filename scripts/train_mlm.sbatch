#!/bin/bash
#SBATCH --job-name=peakbert-mlm
#SBATCH --chdir=/scratch/moham079/peakbert
#SBATCH --output=/scratch/moham079/peakbert/logs/%x-%j.out
#SBATCH --error=/scratch/moham079/peakbert/logs/%x-%j.err
#SBATCH --partition=gpua6000
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00

set -euo pipefail

# Default partition for this cluster.
# Override at submit time if needed:
#   sbatch --partition=<other_partition> scripts/train_mlm.sbatch

# Run from the directory where sbatch was launched.
PROJECT_ROOT="${PROJECT_ROOT:-/scratch/moham079/peakbert}"
cd "${PROJECT_ROOT}"

VENV_PYTHON="${VENV_PYTHON:-/scratch/moham079/venvs/peakbert/bin/python}"
CONFIG_PATH="${CONFIG_PATH:-${PROJECT_ROOT}/configs/default.yaml}"
DATASET_DIR="${DATASET_DIR:-/scratch/moham079/casanovo_data}"
INDEX_DIR="${INDEX_DIR:-${PROJECT_ROOT}/artifacts/index}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/artifacts/runs}"

TEST_SPECIES="${TEST_SPECIES:-yeast}"
RUN_NAME="${RUN_NAME:-train_mlm_${SLURM_JOB_ID}}"
MAX_EPOCHS="${MAX_EPOCHS:-30}"

# Optional overrides (leave empty to use config defaults).
MAX_TRAIN_SPECTRA="${MAX_TRAIN_SPECTRA:-}"
VAL_FRACTION="${VAL_FRACTION:-}"
MAX_VAL_SPECTRA="${MAX_VAL_SPECTRA:-}"
MAX_TEST_SPECTRA="${MAX_TEST_SPECTRA:-}"
RESUME_FROM="${RESUME_FROM:-}"

mkdir -p logs "${INDEX_DIR}" "${OUTPUT_DIR}"

if [[ ! -x "${VENV_PYTHON}" ]]; then
  echo "Python not found or not executable at: ${VENV_PYTHON}" >&2
  echo "Set VENV_PYTHON=/path/to/python when submitting." >&2
  exit 1
fi

if compgen -G "${INDEX_DIR}/*.index.json" > /dev/null; then
  echo "Index files found in ${INDEX_DIR}; skipping index build."
else
  echo "No index files found in ${INDEX_DIR}; building indexes..."
  srun "${VENV_PYTHON}" scripts/build_index.py \
    --dataset-dir "${DATASET_DIR}" \
    --out-dir "${INDEX_DIR}"
fi

cmd=(
  "${VENV_PYTHON}" /scratch/moham079/peakbert/scripts/train_mlm.py
  --config "${CONFIG_PATH}"
  --dataset-dir "${DATASET_DIR}"
  --index-dir "${INDEX_DIR}"
  --output-dir "${OUTPUT_DIR}"
  --run-name "${RUN_NAME}"
  --test-species "${TEST_SPECIES}"
  --max-epochs "${MAX_EPOCHS}"
)

if [[ -n "${MAX_TRAIN_SPECTRA}" ]]; then
  cmd+=(--max-train-spectra "${MAX_TRAIN_SPECTRA}")
fi
if [[ -n "${VAL_FRACTION}" ]]; then
  cmd+=(--val-fraction "${VAL_FRACTION}")
fi
if [[ -n "${MAX_VAL_SPECTRA}" ]]; then
  cmd+=(--max-val-spectra "${MAX_VAL_SPECTRA}")
fi
if [[ -n "${MAX_TEST_SPECTRA}" ]]; then
  cmd+=(--max-test-spectra "${MAX_TEST_SPECTRA}")
fi
if [[ -n "${RESUME_FROM}" ]]; then
  cmd+=(--resume-from "${RESUME_FROM}")
fi

echo "Launching training with command:"
printf ' %q' "${cmd[@]}"
echo

srun "${cmd[@]}"
