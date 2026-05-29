#!/usr/bin/env bash
# One-shot setup — creates venv, installs pinned deps.
set -euo pipefail

if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

echo "[setup] done. activate with: source .venv/bin/activate"
