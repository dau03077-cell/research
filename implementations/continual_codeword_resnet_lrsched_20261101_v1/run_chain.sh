#!/usr/bin/env bash
set -euo pipefail
# Explicit execution only. init must already have succeeded in a fresh directory.
test "$#" -eq 1 || { echo 'usage: bash run_chain.sh /absolute/new/run'; exit 2; }
python run_continual.py all --run "$1" --device cuda
