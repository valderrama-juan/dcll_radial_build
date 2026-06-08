#!/usr/bin/env bash
set -euo pipefail
# set -x   # ← uncomment while debugging to trace every command

# ---- Preconditions ---------------------------------------------------------

# Fail fast if cross sections aren’t wired in
: "${OPENMC_CROSS_SECTIONS:?OPENMC_CROSS_SECTIONS not set}"

# Pin threads: we’re running 3 MPI ranks × 1 OpenMP thread per rank
export OMP_NUM_THREADS=1

# Stream Python output immediately (no buffering)
export PYTHONUNBUFFERED=1

# Use the known-good Python inside the OpenMC/DAGMC/PyNE Docker image by default.
# Override with PYTHON_CMD=python only if you know the active environment is correct.
PYTHON_CMD="${PYTHON_CMD:-/root/.pyenv/versions/3.11.9/bin/python}"
if [[ ! -x "${PYTHON_CMD}" ]]; then
  echo "[error] PYTHON_CMD is not executable: ${PYTHON_CMD}"
  echo "[hint] Run this script inside the openmc-dagmc:jvalderrama container, or set PYTHON_CMD explicitly."
  exit 1
fi

# Optional: show run config up front
echo "== OpenMC run config =="
echo "OPENMC_CROSS_SECTIONS: $OPENMC_CROSS_SECTIONS"
echo "OMP_NUM_THREADS:       ${OMP_NUM_THREADS}"
echo "Working directory:     $(pwd)"
echo

# ---- Input generation (guarded) -------------------------------------------

# Only (re)generate materials if the mixed-materials XML is missing
if [[ ! -f mixedMaterialsDCLL_libv1.xml ]]; then
  echo "[build] Generating mixedMaterialsDCLL_libv1.xml ..."
  "${PYTHON_CMD}" dcll_materials.py
else
  echo "[build] Skipping materials (mixedMaterialsDCLL_libv1.xml exists)"
fi

# Only (re)generate model if model.xml is missing
if [[ ! -f model.xml ]]; then
  echo "[build] Generating model.xml ..."
  "${PYTHON_CMD}" dcll_radial_build.py
else
  echo "[build] Skipping geometry (model.xml exists)"
fi
echo

# ---- Transport run ---------------------------------------------------------

ts="$(date +%Y%m%d_%H%M%S)"
log="run_${ts}.log"

echo "[run] Starting transport; logging to ${log}"
# Your dcll_model.py launches MPI internally: mpiexec -n 3
# We time the run and tee output to a timestamped log.
time "${PYTHON_CMD}" -u dcll_model.py | tee "${log}"

echo
# ---- Post-run sanity check -------------------------------------------------

latest_sp="$(ls -t statepointPb157LiNat.*.h5 statepoint.*.h5 2>/dev/null | head -n1 || true)"
if [[ -n "${latest_sp}" ]]; then
  echo "[done] Latest statepoint/result file: ${latest_sp}"
else
  echo "[warn] No statepoint output found. Check ${log} for errors."
  exit 1
fi
