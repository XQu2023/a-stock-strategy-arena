#!/usr/bin/env bash
# Install user LaunchAgent for DUJI auto daily. Does not run duji-daily.
set -euo pipefail
SOURCE="$0"
while [ -L "$SOURCE" ]; do
  DIR="$(CDPATH= cd -- "$(dirname "$SOURCE")" && pwd)"
  SOURCE="$(readlink "$SOURCE")"
  case "$SOURCE" in
    /*) ;;
    *) SOURCE="$DIR/$SOURCE" ;;
  esac
done
REPO="$(CDPATH= cd -- "$(dirname "$SOURCE")/.." && pwd)"
if [ -n "${DUJI_PIPELINE_PYTHON:-}" ]; then
  PY="$DUJI_PIPELINE_PYTHON"
elif [ -x "$REPO/backend/.venv/bin/python" ]; then
  PY="$REPO/backend/.venv/bin/python"
else
  PY="python3"
fi
export PYTHONPATH="$REPO/backend${PYTHONPATH:+:$PYTHONPATH}"
exec "$PY" -m app.research.duji_auto_daily_v1.install "$@"
