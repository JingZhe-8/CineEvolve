#!/usr/bin/env bash
# The two services depend on different PyTorch versions.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
env_root="${CINEEVOLVE_ENV_ROOT:-$HOME/.venvs/cineevolve}"
if [[ $env_root != /* ]]; then
    echo "CINEEVOLVE_ENV_ROOT must be an absolute path." >&2
    exit 1
fi

for role in policy image; do
    target="$env_root/$role"
    if [[ -e $target && ! -f $target/pyvenv.cfg ]]; then
        echo "Refusing to install into an existing non-venv directory: $target" >&2
        exit 1
    fi
    python3.11 -m venv "$target"
    "$target/bin/python" -m pip install -c "requirements/$role-constraints.txt" -r "requirements/$role.txt" .
    "$target/bin/python" -m pip check
done

printf 'Activate the policy environment with: source %q\n' "$env_root/policy/bin/activate"
