#!/usr/bin/env bash
set -euo pipefail

# End-to-end deterministic dataset preparation pipeline (A2 / A3).
# Zero hardcoded machine paths: override via --data-root or DATA_ROOT env var.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data}"
SEED=42
SCALE=4
WORKERS=8
CROP_SIZE=480
STEP=240
CONFIG=""
SKIP_REALSR=false
SKIP_UNSPLASH=false
SKIP_EXTRACT=false

usage() {
  cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Options:
  --data-root PATH   Dataset root directory (default: \$DATA_ROOT or ./data)
  --seed INT         Deterministic global seed (default: 42)
  --scale INT        Upscaling factor: 2 or 4 (default: 4)
  --config PATH      Degradation YAML config (default: research/degradation/configs/v3_fixed_x<scale>.yaml)
  --workers INT      Parallel worker count (default: 8)
  --crop-size INT    HR sub-image crop size (default: 480)
  --step INT         HR sub-image stride (default: 240)
  --skip-realsr      Skip RealSR preprocessing step
  --skip-unsplash    Skip Unsplash HR filtering step
  --skip-extract     Skip sub-image cropping and meta_info generation
  -h, --help         Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-root) DATA_ROOT="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --scale) SCALE="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --crop-size) CROP_SIZE="$2"; shift 2 ;;
    --step) STEP="$2"; shift 2 ;;
    --skip-realsr) SKIP_REALSR=true; shift ;;
    --skip-unsplash) SKIP_UNSPLASH=true; shift ;;
    --skip-extract) SKIP_EXTRACT=true; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage; exit 1 ;;
  esac
done

if [[ -z "${CONFIG}" ]]; then
  CONFIG="${REPO_ROOT}/research/degradation/configs/v3_fixed_x${SCALE}.yaml"
fi

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  PYTHON_BIN="python"
fi

export DATA_ROOT

SYNTH_HR_DIR="${DATA_ROOT}/synthetic_hr"
SYNTH_OUT_DIR="${DATA_ROOT}/synthetic_x${SCALE}"
REALSR_OUT_DIR="${DATA_ROOT}/RealSR_x${SCALE}"
UNSPLASH_RAW_DIR="${DATA_ROOT}/Unsplash"
UNSPLASH_OUT_DIR="${DATA_ROOT}/Unsplash_prepared"
MERGED_DIR="${DATA_ROOT}/dataset_x${SCALE}"

echo "=== [1/6] Configuration ==="
echo "REPO_ROOT  = ${REPO_ROOT}"
echo "DATA_ROOT  = ${DATA_ROOT}"
echo "SEED       = ${SEED}"
echo "SCALE      = x${SCALE}"
echo "CONFIG     = ${CONFIG}"
echo "WORKERS    = ${WORKERS}"

if [[ "${SKIP_REALSR}" == false ]] && ([[ -d "${DATA_ROOT}/RealSR(V3)" ]] || [[ -d "${DATA_ROOT}/RealSR_V3" ]] || [[ -d "${DATA_ROOT}/RealSR(V2)" ]] || [[ -d "${DATA_ROOT}/RealSR_ICCV2019" ]]); then
  echo "=== [2/6] Preparing RealSR (strictly x${SCALE}) ==="
  "${PYTHON_BIN}" "${REPO_ROOT}/research/tools/combinedata_tool/compine_realsr.py" \
    --data-root "${DATA_ROOT}" \
    --output-dir "${REALSR_OUT_DIR}" \
    --scales "${SCALE}" \
    --seed "${SEED}"
else
  echo "=== [2/6] Skipping RealSR preparation ==="
fi

if [[ "${SKIP_UNSPLASH}" == false ]] && [[ -d "${UNSPLASH_RAW_DIR}" ]]; then
  echo "=== [3/6] Filtering Unsplash HR (min_size=${CROP_SIZE}, --hr-only) ==="
  "${PYTHON_BIN}" "${REPO_ROOT}/research/tools/combinedata_tool/combine_unsplase.py" \
    --input-dir "${UNSPLASH_RAW_DIR}" \
    --output-dir "${UNSPLASH_OUT_DIR}" \
    --hr-only \
    --min-size "${CROP_SIZE}" \
    --seed "${SEED}"
else
  echo "=== [3/6] Skipping Unsplash HR preparation ==="
fi

if [[ -d "${SYNTH_HR_DIR}" ]]; then
  echo "=== [4/6] Running SSOT Degradation Generator (seed=${SEED}) ==="
  "${PYTHON_BIN}" "${REPO_ROOT}/research/degradation/generator.py" \
    --config "${CONFIG}" \
    --input "${SYNTH_HR_DIR}" \
    --output "${SYNTH_OUT_DIR}" \
    --seed "${SEED}" \
    --workers "${WORKERS}"
else
  echo "=== [4/6] ${SYNTH_HR_DIR} not found; skipping synthetic degradation ==="
fi

if [[ -d "${MERGED_DIR}" ]]; then
  echo "=== [5/6] Synchronizing HR/LR pairs ==="
  "${PYTHON_BIN}" "${REPO_ROOT}/research/tools/sync_preprocessing_data.py" \
    --dataset-dir "${MERGED_DIR}" \
    --lr-subdir "LR_x${SCALE}"
else
  if [[ -d "${SYNTH_OUT_DIR}" ]]; then
    MERGED_DIR="${SYNTH_OUT_DIR}"
    echo "=== [5/6] Synchronizing ${MERGED_DIR} ==="
    "${PYTHON_BIN}" "${REPO_ROOT}/research/tools/sync_preprocessing_data.py" \
      --dataset-dir "${MERGED_DIR}" \
      --lr-subdir "LR_x${SCALE}"
  else
    echo "=== [5/6] Skipping sync (no merged/synthetic output found) ==="
  fi
fi

if [[ "${SKIP_EXTRACT}" == false ]] && [[ -d "${MERGED_DIR}/train/HR" ]] && [[ -d "${MERGED_DIR}/train/LR_x${SCALE}" ]]; then
  echo "=== [6/6] Extracting sub-images & generating meta_info ==="
  "${PYTHON_BIN}" "${REPO_ROOT}/research/Real-ESRGAN/scripts/extract_subimages_pairdata.py" \
    --hr-dir "${MERGED_DIR}/train/HR" \
    --lr-dir "${MERGED_DIR}/train/LR_x${SCALE}" \
    --out-dir "${MERGED_DIR}/train" \
    --scale "${SCALE}" \
    --crop-size "${CROP_SIZE}" \
    --step "${STEP}" \
    --n-thread "${WORKERS}" \
    --overwrite

  "${PYTHON_BIN}" "${REPO_ROOT}/research/Real-ESRGAN/scripts/generate_meta_info_pairdata.py" \
    --input "${MERGED_DIR}/train/HR_sub" "${MERGED_DIR}/train/LR_x${SCALE}_sub" \
    --root "${MERGED_DIR}/train" "${MERGED_DIR}/train" \
    --meta_info "${DATA_ROOT}/meta_info/meta_info_train_x${SCALE}_pair.txt"
else
  echo "=== [6/6] Skipping sub-image extraction and meta_info ==="
fi

echo "Dataset pipeline completed cleanly."
