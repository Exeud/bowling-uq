# Rebuild every result, table and figure from data/mvp_v1 (the Unity run is not repeated).
# Usage: scripts/reproduce.ps1 [-Python <path>]
param([string]$Python = ".venv/Scripts/python.exe")
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
function Run { & $Python @args; if ($LASTEXITCODE -ne 0) { throw "failed: $args" } }
Run -c "from bowling_uq import data; print(data.summary(data.load_dataset('data/mvp_v1')))"
Run -m bowling_uq.train configs/train_mvp.yaml --force
Run -m bowling_uq.evaluate
Run -m bowling_uq.figures
Run scripts/make_tables.py
