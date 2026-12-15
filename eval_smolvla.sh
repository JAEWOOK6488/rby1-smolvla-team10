#!/usr/bin/env bash
set -eo pipefail
release="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
invocation_dir="$PWD"
if [[ -n "${RBY1_ENV_FILE:-}" ]]; then
    source "$RBY1_ENV_FILE"
fi
cd -- "$invocation_dir"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec python "$release/launch_evaluation.py" "$@"
