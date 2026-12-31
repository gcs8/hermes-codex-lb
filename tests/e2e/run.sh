#!/bin/bash
# Run the e2e test inside a Hermes checkout (copied in, then removed).
#   HERMES_SRC=/path/to/hermes-agent tests/e2e/run.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd -P)"
SRC="$(cd -- "${HERMES_SRC:?set HERMES_SRC to a Hermes checkout}" && pwd -P)"
if [[ ! -f "$SRC/scripts/run_tests.sh" || ! -x "$SRC/scripts/run_tests.sh" ]]; then
  echo "Missing executable scripts/run_tests.sh in $SRC" >&2
  exit 1
fi

# Lock the checkout directory itself, so there is no lock file to clean up.
exec 9<"$SRC"
flock -n 9 || { echo "Another e2e run is active in $SRC" >&2; exit 1; }
DEST="$SRC/tests/e2e/core/providers"
PLUGIN="$DEST/codex_lb_plugin_src"
TEST="$DEST/test_zz_codexlb_plugin_e2e.py"
for path in "$PLUGIN" "$TEST"; do
  if [[ -e "$path" || -L "$path" ]]; then
    echo "Staging path already exists: $path" >&2
    exit 1
  fi
done

existing_parent="$DEST"
while [[ ! -d "$existing_parent" ]]; do
  existing_parent="$(dirname "$existing_parent")"
done
cleanup() {
  rm -rf -- "$PLUGIN" "$TEST"
  local dir="$DEST"
  while [[ "$dir" != "$existing_parent" ]]; do
    rmdir -- "$dir" 2>/dev/null || break
    dir="$(dirname "$dir")"
  done
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
mkdir -p "$PLUGIN"
cp -r "$HERE"/__init__.py "$HERE"/lbcore.py "$HERE"/plugin.yaml "$HERE"/codex-lb-native "$HERE"/dashboard "$HERE"/desktop "$PLUGIN/"
cp "$HERE/tests/e2e/test_zz_codexlb_plugin_e2e.py" "$TEST"
cd "$SRC"
unset CODEX_LB_PLUGIN_API_KEY HERMES_SESSION_ID
PYTHONDONTWRITEBYTECODE=1 scripts/run_tests.sh --include-integration "${TEST#"$SRC/"}" "$@" 9<&-
