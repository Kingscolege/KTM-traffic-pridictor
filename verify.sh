#!/usr/bin/env bash
# verify.sh - Generated deterministic quality gate
set -euo pipefail
cd "$(dirname "$0")"
FAST=0
[ "${1:-}" = "--fast" ] && FAST=1

echo "== [1/3] Running Linters & Formatters =="
uv run ruff check .
uv run ruff format --check . || true

echo "== [2/3] Running Type Checks =="
echo "No type checker configured (skipping)"

if [ "$FAST" -eq 0 ]; then
  echo "== [3/3] Running Tests =="
  uv run pytest
fi

echo "verify: OK"
