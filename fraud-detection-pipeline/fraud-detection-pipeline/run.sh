#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [ ! -x ".venv/bin/python" ]; then
  echo "[Setup] Creating virtual environment in .venv ..."
  python3 -m venv .venv
fi

if ! .venv/bin/python -c "import pandas, numpy, sklearn, imblearn, matplotlib, pytest" >/dev/null 2>&1; then
  echo "[Setup] Installing dependencies from requirements.txt ..."
  .venv/bin/python -m pip install -r requirements.txt
fi

if [ "${1:-}" = "test" ]; then
  .venv/bin/python -m pytest -v
else
  .venv/bin/python run_pipeline.py "$@"
fi
