#!/bin/bash
# Run standalone with tests/run.sh [pytest args], or set HERMES_SRC to a Hermes
# checkout to use its storage implementation and default .venv/bin/python.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd -P)"
if [[ -v HERMES_SRC ]]; then
  SRC="$(cd -- "${HERMES_SRC:?HERMES_SRC must name a Hermes checkout}" && pwd -P)"
  [[ -f "$SRC/plugins/plugin_storage.py" ]] || { echo "Missing Hermes plugin storage in $SRC" >&2; exit 1; }
  PY="${HERMES_PYTHON:-$SRC/.venv/bin/python}"
else
  PY="${HERMES_PYTHON:-python3}"
fi
# Resolve the directory only. Following the final symlink would bypass a venv.
PY="$(command -v -- "$PY")"
PY="$(cd -- "$(dirname "$PY")" && pwd -P)/$(basename "$PY")"

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/plugin" "$WORK/tests" "$WORK/home/.hermes"
tar -C "$HERE" --exclude=__pycache__ -cf - __init__.py lbcore.py plugin.yaml dashboard desktop |
  tar -C "$WORK/plugin" -xf -
cp "$HERE"/tests/test_*.py "$WORK/tests/"
if [[ ! -v HERMES_SRC ]]; then
  SRC="$WORK/shim"
  mkdir -p "$SRC/plugins"
  touch "$SRC/plugins/__init__.py"
  cat > "$SRC/plugins/plugin_storage.py" <<'PY'
import os
import sqlite3
from pathlib import Path


def plugin_db(name, filename):
    directory = Path(os.environ["HERMES_HOME"]) / "plugin-data" / name
    directory.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(directory / filename, check_same_thread=False)
    connection.execute("PRAGMA journal_mode=WAL")
    return connection
PY
fi

cd "$WORK"
env -i PATH="$PATH" HOME="$WORK/home" PYTHONPATH="$SRC" PYTHONDONTWRITEBYTECODE=1 \
  HERMES_HOME="$WORK/home/.hermes" CODEX_LB_PLUGIN_DIR="$WORK/plugin" PLUGIN_TEST_REPO="$HERE" TZ=UTC LANG=C.UTF-8 \
  "$PY" -m pytest -q -p no:cacheprovider --rootdir "$WORK" -o testpaths=tests "$@"
