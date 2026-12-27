#!/bin/bash
# ReCaS smoke test: the test suite, whether the worker has internet, then smoke.py.
set -uo pipefail
source "${CALWEED_ROOT:-$(dirname "$0")/../../..}/experiments/runners/recas/env.sh"   # $0 may be a scratch copy
.venv/bin/python -m pytest -q 2>&1 | tail -3
curl -sI -m 10 https://pypi.org -o /dev/null -w "internet: HTTP %{http_code}\n" || echo "internet: none"
.venv/bin/python experiments/runners/recas/smoke.py
echo "end $(date -Is)"
