#!/usr/bin/env bash
# Cloud GPU (Ubuntu 24.04, RTX 4090) setup template. Put your own steps in envs/local/.
set -euo pipefail
uv venv && uv pip install -e ".[sim]"
