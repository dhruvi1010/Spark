#!/usr/bin/env bash
# MacBook M4 setup template. Put your own steps in envs/local/.
set -euo pipefail
uv venv && uv pip install -e ".[sim]"
