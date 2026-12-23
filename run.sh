#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

if [[ -n "${PYTHON:-}" ]]; then
    PYTHON_BIN="$PYTHON"
elif [[ -x "$ROOT/.venv/bin/python" ]]; then
    PYTHON_BIN="$ROOT/.venv/bin/python"
else
    PYTHON_BIN="python3"
fi

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "Python not found: $PYTHON_BIN" >&2
    echo "Create .venv and install requirements.txt, activate an environment, or set PYTHON." >&2
    exit 1
fi

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT"

case "${1:-}" in
    --test)
        shift
        exec "$PYTHON_BIN" -m pytest -q test_stars.py "$@"
        ;;
    --filter)
        shift
        exec "$PYTHON_BIN" event_io.py "$@"
        ;;
    *)
        exec "$PYTHON_BIN" demo.py "$@"
        ;;
esac
