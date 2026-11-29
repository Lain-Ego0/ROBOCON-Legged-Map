#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_PREFIX="${ROBOCON_ENV_PREFIX:-$ROOT/build/robocon-env}"
GTSAM_POINTS_PREFIX="${GTSAM_POINTS_INSTALL_PREFIX:-$ROOT/build/glim-conda-deps}"
if [[ "$ENV_PREFIX" != /* ]]; then
  ENV_PREFIX="$ROOT/$ENV_PREFIX"
fi
if [[ "$GTSAM_POINTS_PREFIX" != /* ]]; then
  GTSAM_POINTS_PREFIX="$ROOT/$GTSAM_POINTS_PREFIX"
fi
ENVIRONMENT_FILE="$ROOT/slam3d/native-environment.yml"

# Drop an inherited venv activation before conda.  A shell can have
# VIRTUAL_ENV=.venv *and* CONDA_PREFIX=<project>, with .venv/bin ahead of the
# project prefix on PATH; conda activate is then a no-op and "python" is the
# wrong interpreter.  This is the multi-environment mix we explicitly forbid.
if [[ -n "${VIRTUAL_ENV:-}" ]]; then
  VENV_BIN="${VIRTUAL_ENV%/}/bin"
  PATH="$(printf '%s' "$PATH" | tr ':' '\n' | grep -vxF -- "$VENV_BIN" | paste -sd: -)"
  unset VIRTUAL_ENV VIRTUAL_ENV_PROMPT
fi

env_ready() {
  # Only skip activation when the actual interpreter belongs to the project
  # prefix.  CONDA_PREFIX alone is not enough: a stale venv can shadow it.
  local py
  py="$(command -v python 2>/dev/null || true)"
  [[ -n "$py" ]] || return 1
  [[ "$(dirname "$(dirname "$py")")" == "$ENV_PREFIX" ]] || return 1
  python - <<'PY' >/dev/null 2>&1
import importlib

for module in ("mujoco", "torch", "onnxruntime"):
    importlib.import_module(module)
PY
}

if (($# == 0)); then
  printf 'Usage: ./scripts/with_project_env.sh command [args...]\n' >&2
  exit 2
fi

# Only skip activation when the *exact* project prefix is already active and
# the interpreter on PATH is the project one.  A stale
# ROBOCON_GLIM_NATIVE_ACTIVE or a shadowing .venv must not mix sites.
if [[ "${CONDA_PREFIX:-}" == "$ENV_PREFIX" ]] && env_ready; then
  exec "$@"
fi

if [[ "$(uname -s)" != "Linux" || "$(uname -m)" != "x86_64" ]]; then
  printf 'The project Conda environment currently supports Linux x86-64.\n' >&2
  exit 2
fi

if ! command -v conda >/dev/null 2>&1; then
  printf 'Conda is required for the project Conda environment. Install Miniforge or Miniconda, then rerun this command.\n' >&2
  exit 127
fi

if [[ ! -f "$ENV_PREFIX/conda-meta/history" ]]; then
  conda env create --yes --prefix "$ENV_PREFIX" --file "$ENVIRONMENT_FILE"
fi

CONDA_BASE="$(conda info --base)"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$ENV_PREFIX"
# conda activate can leave the old venv bin ahead of the project prefix when
# both were active; force the project prefix to the front and clear the cache.
export PATH="$ENV_PREFIX/bin:$PATH"
hash -r

export ROBOCON_ENV_PREFIX="$ENV_PREFIX"
export ROBOCON_GLIM_NATIVE_PREFIX="$ENV_PREFIX"
export GTSAM_POINTS_INSTALL_PREFIX="$GTSAM_POINTS_PREFIX"
export CMAKE_PREFIX_PATH="$ENV_PREFIX:$GTSAM_POINTS_PREFIX${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
export ROBOCON_GLIM_LIBRARY_DIRS="$ENV_PREFIX/lib:$GTSAM_POINTS_PREFIX/lib${ROBOCON_GLIM_LIBRARY_DIRS:+:$ROBOCON_GLIM_LIBRARY_DIRS}"
export LD_LIBRARY_PATH="$ENV_PREFIX/lib:$GTSAM_POINTS_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ROBOCON_GLIM_NATIVE_ACTIVE=1
unset PYTHONHOME

# Refuse to run if activation did not land in the single project environment.
ACTIVE_PREFIX="$(python -c 'import sys; print(sys.prefix)')"
if [[ "$(realpath "$ACTIVE_PREFIX")" != "$(realpath "$ENV_PREFIX")" ]]; then
  printf 'Refusing to run in %s; expected the project environment %s.\n' \
    "$ACTIVE_PREFIX" "$ENV_PREFIX" >&2
  exit 1
fi

exec "$@"
