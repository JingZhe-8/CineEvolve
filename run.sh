#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
if [[ ${1:-} == --local ]]; then
    root="${CINEEVOLVE_ENV_ROOT:-$HOME/.venvs/cineevolve}"
    if [[ ! -x "$root/policy/bin/python" ]]; then
        echo "Missing $root/policy/bin/python. Install the two environments or set CINEEVOLVE_ENV_ROOT." >&2
        exit 1
    fi
    exec "$root/policy/bin/python" -B scripts/run_inference.py "$@"
fi
exec "${PYTHON:-python}" -B scripts/run_inference.py "$@"
