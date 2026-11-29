#!/usr/bin/env bash
# Remove legacy/duplicate GLIM and Python environments.
#
# The project uses exactly one Python environment (build/robocon-env) and one
# CPU-only GLIM chain (glim-upstream + glim-conda-source + glim-conda-deps +
# glim-conda-runtime + the gtsam_points source/build trees).  Older CUDA,
# "stable", "-no-cuda" and root-level .venv trees are leftovers from earlier
# iterations and are safe to remove.
#
# Usage:
#   ./scripts/cleanup_envs.sh            # dry run, list what would be removed
#   ./scripts/cleanup_envs.sh --apply    # actually remove legacy trees
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
APPLY=0
for arg in "$@"; do
  case "$arg" in
    --apply) APPLY=1 ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) printf 'Unknown option: %s\n' "$arg" >&2; exit 2 ;;
  esac
done

PROJECT_ENV="$ROOT/build/robocon-env"
KEEP=(
  "build/robocon-env"
  "build/glim-upstream"
  "build/glim-conda-source"
  "build/glim-conda-deps"
  "build/glim-conda-runtime"
  "build/gtsam-points-cpu-source"
  "build/gtsam-points-conda-build"
  "build/recordings"
)
REMOVE=(
  ".venv"
  "build/glim-native-env"
  "build/glim-cuda"
  "build/glim-cuda-compat"
  "build/glim-runtime"
  "build/glim-cpu-runtime"
  "build/glim-cpu-runtime-no-cuda"
  "build/glim-cpu-runtime-stable"
  "build/glim-cpu-source"
  "build/glim-cpu-source-no-cuda"
  "build/glim-cpu-source-stable"
  "build/glim-source"
  "build/glim-cpu-deps"
  "build/glim-cpu-deps-stable"
  "build/gtsam-points-cpu-build"
  "build/gtsam-points-cpu-build-stable"
)

# Never remove the environment this shell is currently inside (Conda or venv).
for active_var in CONDA_PREFIX VIRTUAL_ENV; do
  active_path="${!active_var:-}"
  [[ -n "$active_path" ]] || continue
  active="$(realpath "$active_path")"
  for rel in "${REMOVE[@]}"; do
    if [[ -e "$ROOT/$rel" && "$active" == "$(realpath "$ROOT/$rel")" ]]; then
      printf 'Refusing to remove the active environment (%s): %s\n' "$active_var" "$ROOT/$rel" >&2
      exit 1
    fi
  done
done

printf 'Project environment (kept): %s\n' "$PROJECT_ENV"
printf 'Kept build trees:\n'
for rel in "${KEEP[@]}"; do
  [[ -e "$ROOT/$rel" ]] && printf '  keep   %s\n' "$rel"
done
printf 'Legacy trees to remove:\n'
found=0
for rel in "${REMOVE[@]}"; do
  [[ -e "$ROOT/$rel" ]] || continue
  found=1
  size="$(du -sh "$ROOT/$rel" 2>/dev/null | awk '{print $1}')"
  printf '  remove %-45s %s\n' "$rel" "$size"
done
if ((found == 0)); then
  printf '  (none)\n'
fi

# Fail loudly if another CUDA-linked GLIM runtime is left behind.
for lib in "$ROOT"/build/glim-*/libglim.so; do
  [[ -f "$lib" ]] || continue
  if ldd "$lib" 2>/dev/null | grep -qiE 'cuda|cudart|gtsam_points_cuda'; then
    printf 'WARNING: CUDA-dependent GLIM runtime still present: %s\n' "$lib" >&2
  fi
done

if ((APPLY == 0)); then
  printf '\nDry run only. Re-run with --apply to remove the legacy trees.\n'
  exit 0
fi

for rel in "${REMOVE[@]}"; do
  path="$ROOT/$rel"
  [[ -e "$path" ]] || continue
  # Use conda's own remover when the directory is a registered environment.
  if [[ -f "$path/conda-meta/history" ]] && command -v conda >/dev/null 2>&1; then
    printf 'Removing Conda env %s\n' "$rel"
    conda env remove --yes --prefix "$path" >/dev/null 2>&1 || rm -rf -- "$path"
  else
    printf 'Removing %s\n' "$rel"
    rm -rf -- "$path"
  fi
done

printf '\nCleanup complete. Only the project environment and CPU GLIM chain remain.\n'
