#!/usr/bin/env bash
# Rebuild every result, table and figure from data/mvp_v1 (the Unity run is not repeated).
# Usage: scripts/reproduce.sh [python]   (default: .venv/Scripts/python.exe or .venv/bin/python)
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${1:-$( [ -x .venv/Scripts/python.exe ] && echo .venv/Scripts/python.exe || echo .venv/bin/python )}"
"$PY" -c "from bowling_uq import data; print(data.summary(data.load_dataset('data/mvp_v1')))"
"$PY" -m bowling_uq.train configs/train_mvp.yaml --force
"$PY" -m bowling_uq.evaluate
"$PY" -m bowling_uq.figures
"$PY" scripts/make_tables.py
