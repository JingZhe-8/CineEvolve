#!/usr/bin/env bash
set -euo pipefail
# Activate the policy environment first. CUDA_VISIBLE_DEVICES chooses the GPU(s).
root="$(cd -- "$(dirname -- "$0")/.." && pwd -P)"
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python}" -B -m cineevolve.serving.policy_server "$@"
