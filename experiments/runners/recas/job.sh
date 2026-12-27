#!/bin/bash
# One ReCaS (HTCondor) job: `main.py grid` for every config given, one after the other.
#   job.sh <function> <config> [<config> ...]        (submit files in this folder call it)
set -euo pipefail
source "${CALWEED_ROOT:-$(dirname "$0")/../../..}/experiments/runners/recas/env.sh"   # $0 may be a scratch copy
function=$1; shift
for config in "$@"; do
  echo "== $function $config  $(date -Is)"
  .venv/bin/python main.py grid --function "$function" --config "$config"
done
echo "end $(date -Is)"
