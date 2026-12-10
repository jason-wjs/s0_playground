#!/usr/bin/env bash
set -euo pipefail

# Build a roto-compatible asset directory at s0_assets/unitree_h2/roto/
# using third_party/roto/tools/.
#
# Usage:
#   bash s0_assets/unitree_h2/build_roto_asset.sh [--soma-rig PATH] [--seed N] [--parc-humanoid PATH]
#
# Defaults:
#   --soma-rig : third_party/roto/tests/data/soma_rig.npz (SOMA-X mean identity;
#                replace with ~/.cache/roto/soma_rig.npz from `roto prepare` for
#                production BONES-SEED retargeting)
#   --seed     : 0

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ROTO_DIR="${S0_ROTO_DIR:-${REPO_ROOT}/third_party/roto}"
ASSET_DIR="${SCRIPT_DIR}/roto"

SOMA_RIG="${ROTO_DIR}/tests/data/soma_rig.npz"
SEED="0"
PARC_HUMANOID=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --soma-rig)
      SOMA_RIG="$2"
      shift 2
      ;;
    --seed)
      SEED="$2"
      shift 2
      ;;
    --parc-humanoid)
      PARC_HUMANOID="$2"
      shift 2
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

if [[ ! -f "${ROTO_DIR}/pyproject.toml" ]]; then
  echo "ERROR: roto submodule not found at ${ROTO_DIR}." >&2
  echo "Run: git submodule update --init third_party/roto" >&2
  exit 1
fi

UV_BIN="$(command -v uv || echo "${HOME}/.local/bin/uv")"
if [[ ! -x "${UV_BIN}" ]]; then
  echo "ERROR: uv not found." >&2
  exit 1
fi

echo "[H2 -> roto] 1/4 Preparing clean MJCF with velocity limits..."
python3 "${SCRIPT_DIR}/prepare_roto_mjcf.py"

# Clear parent VIRTUAL_ENV so uv uses third_party/roto's Python 3.14 environment cleanly
# Pin BLAS/OpenMP to 1 thread per worker to avoid severe thread oversubscription in build_colliders.py
unset VIRTUAL_ENV PYTHONHOME PYTHONPATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
COLLIDER_JOBS="${ROTO_COLLIDER_JOBS:-8}"

echo "[H2 -> roto] 2/4 Building retarget slots & floor samples (reversed ankle: ankle_pitch_link)..."
"${UV_BIN}" --directory "${ROTO_DIR}" run python tools/build_retarget_slots.py \
  "${ASSET_DIR}" \
  --model h2_retarget.xml \
  --foot-bodies left_ankle_pitch_link right_ankle_pitch_link \
  --center-body waist_yaw_link \
  --bind-root 0 0 1.2 \
  --bind-qpos \
    left_shoulder_roll_joint=1.57079632679 \
    right_shoulder_roll_joint=-1.57079632679 \
    left_elbow_joint=1.57079632679 \
    right_elbow_joint=1.57079632679

echo "[H2 -> roto] 3/4 Building convex-hull collision geometry (--jobs ${COLLIDER_JOBS})..."
"${UV_BIN}" --directory "${ROTO_DIR}" run python tools/build_colliders.py \
  "${ASSET_DIR}/h2_retarget.xml" --jobs "${COLLIDER_JOBS}"

echo "[H2 -> roto] 4/4 Binding surface slots to SOMA rig (${SOMA_RIG}, seed=${SEED})..."
"${UV_BIN}" --directory "${ROTO_DIR}" run --no-project --python 3.12 \
  --with-requirements "${ROTO_DIR}/tools/bind_requirements.txt" \
  python "${ROTO_DIR}/tools/bind_robot.py" "${ASSET_DIR}" "${SOMA_RIG}" --seed "${SEED}"

if [[ -n "${PARC_HUMANOID}" ]]; then
  echo "[H2 -> roto] Extra: Binding surface slots to PARC character (${PARC_HUMANOID})..."
  "${UV_BIN}" --directory "${ROTO_DIR}" run --no-project --python 3.12 \
    --with-requirements "${ROTO_DIR}/tools/bind_requirements.txt" \
    python "${ROTO_DIR}/tools/bind_robot.py" "${ASSET_DIR}" "${PARC_HUMANOID}" --seed "${SEED}"
fi

echo "[H2 -> roto] Done -> ${ASSET_DIR}"
ls -lh "${ASSET_DIR}"
