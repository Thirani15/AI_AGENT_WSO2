#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
ERROR_LOG_FILE="$ROOT_DIR/examples/sample_error.log"
PACKAGE_MAP_FILE="$ROOT_DIR/config/package_repo_map.json"
TARGET_REF="${TARGET_REF:-v9.28.0}"
FALLBACK_REF_1="${FALLBACK_REF_1:-master}"
FALLBACK_REF_2="${FALLBACK_REF_2:-main}"

if [[ -f "$ROOT_DIR/.env" ]]; then
  set -a
  source "$ROOT_DIR/.env"
  set +a
elif [[ -f "$ROOT_DIR/.env.example" ]]; then
  set -a
  source "$ROOT_DIR/.env.example"
  set +a
fi

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python environment not found at $PYTHON_BIN"
  echo "Create/install the workspace environment first."
  exit 1
fi

if [[ -z "${GOOGLE_API_KEY:-}" ]]; then
  echo "GOOGLE_API_KEY is not set."
  echo "Set it in .env (recommended) or .env.example before running the sample."
  exit 1
fi

exec "$PYTHON_BIN" -m src.wso2_ai_agent.main \
  --error-log-file "$ERROR_LOG_FILE" \
  --target-ref "$TARGET_REF" \
  --fallback-ref "$FALLBACK_REF_1" \
  --fallback-ref "$FALLBACK_REF_2" \
  --package-map-file "$PACKAGE_MAP_FILE"
