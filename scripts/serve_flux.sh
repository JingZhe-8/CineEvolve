#!/usr/bin/env bash
set -euo pipefail
# Activate the image environment first. Use one worker per visible GPU.
root="$(cd -- "$(dirname -- "$0")/.." && pwd -P)"
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python}" -B -m cineevolve.serving.flux_server "$@"
