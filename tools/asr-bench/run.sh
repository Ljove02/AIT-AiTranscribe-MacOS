#!/bin/bash
# AiTranscribe ASR bench. All arguments go to bench.py (see ./run.sh --help).
PY="$HOME/Library/Application Support/AiTranscribe/cohere-venv/bin/python"
if [ ! -x "$PY" ]; then
  echo "cohere-venv not found at: $PY" >&2
  exit 1
fi
exec "$PY" "$(dirname "$0")/bench.py" "$@"
