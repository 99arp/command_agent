#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
NEMO_ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
OUTPUT_DIR="$SCRIPT_DIR/analysis"
GENERATED_FACTS_PATH="$SCRIPT_DIR/generated_facts.nemo"
RULES_PATH="$SCRIPT_DIR/rules.nemo"
PROGRAM_PATH="$SCRIPT_DIR/program.nemo"

mkdir -p "$OUTPUT_DIR"

{
  printf "%s\n" "% Auto-generated combined Nemo program."
  printf "%s\n" "% generated_facts.nemo is machine-owned; rules.nemo is user-authored."
  printf "\n"
  cat "$GENERATED_FACTS_PATH"
  printf "\n%s\n" "% --- rules.nemo ---"
  cat "$RULES_PATH"
  printf "\n"
} > "$PROGRAM_PATH"

if [[ -x "$NEMO_ROOT/nmo" ]]; then
  NMO_BIN="$NEMO_ROOT/nmo"
elif command -v nmo >/dev/null 2>&1; then
  NMO_BIN="$(command -v nmo)"
else
  echo "nmo not found. Install it or place the binary at $NEMO_ROOT/nmo." >&2
  exit 127
fi

exec "$NMO_BIN" "$PROGRAM_PATH" -D "$OUTPUT_DIR" -o "$@"
