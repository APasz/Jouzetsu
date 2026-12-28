#!/usr/bin/env bash
cd -- "$(dirname -- "$0")" || exit 1
python=python3
if [[ -x .venv/bin/python ]]; then python=.venv/bin/python; fi
exec "$python" -m scripts.deploy_pi "$@"
