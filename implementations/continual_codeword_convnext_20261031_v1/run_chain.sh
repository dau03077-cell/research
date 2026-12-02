#!/usr/bin/env bash
set -euo pipefail
# Explicit execution only. init must already have succeeded in a fresh directory.
# The architecture is passed explicitly so the M0 is verified, never guessed.
test "$#" -ge 1 || { echo 'usage: bash run_chain.sh /absolute/new/run [convnext_t_cifar|preact_resnet18]'; exit 2; }
RUN=$1
ARCH=${2:-convnext_t_cifar}
python run_continual.py all --run "$RUN" --device cuda --architecture "$ARCH"
