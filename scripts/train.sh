#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

accelerate launch \
  --multi_gpu \
  --mixed_precision fp16 \
  -m defuse.train \
  --config configs/train.yaml \
  "$@"
