#!/usr/bin/env bash
# Official DUJI daily entry. Resolves repo from this script, including via symlink.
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
export DUJI_RESEARCH_RUNTIME="${DUJI_RESEARCH_RUNTIME:-$REPO}"
export DUJI_WEBSITE_REPO="${DUJI_WEBSITE_REPO:-$HOME/duji-website}"
export CENSUS_ROOT="${CENSUS_ROOT:-$HOME/duji-census}"
export DUJI_TUSHARE_CACHE_RAW="${DUJI_TUSHARE_CACHE_RAW:-$REPO/data/research/tushare/raw}"
if [ -n "${DUJI_PIPELINE_PYTHON:-}" ]; then
  PY="$DUJI_PIPELINE_PYTHON"
elif [ -x "$REPO/backend/.venv/bin/python" ]; then
  PY="$REPO/backend/.venv/bin/python"
else
  PY="python3"
fi
export PYTHONPATH="$REPO/backend${PYTHONPATH:+:$PYTHONPATH}"
exec "$PY" -m app.research.duji_local_daily_entry_v1 "$@"
