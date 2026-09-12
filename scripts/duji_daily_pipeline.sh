#!/bin/sh
# DUJI Daily Pipeline V1.
# Normal: ./scripts/duji_daily_pipeline.sh
# Never deploys Production.
set -eu
REPO="$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)"
if [ -n "${DUJI_PIPELINE_PYTHON:-}" ]; then
  PY="$DUJI_PIPELINE_PYTHON"
elif [ -x "$REPO/backend/.venv/bin/python" ]; then
  PY="$REPO/backend/.venv/bin/python"
else
  PY="python3"
fi
export PYTHONPATH="$REPO/backend${PYTHONPATH:+:$PYTHONPATH}"
exec "$PY" -m app.research.duji_daily_pipeline "$@"
