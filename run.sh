#!/usr/bin/env bash
# ==============================================================================
# Attention Studio AI — Launch Script
# Port: 8155
# Module 12: Advanced Attention
# ==============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN="/home/hemanth/jupyterenv/bin/python"
if [ ! -f "$PYTHON_BIN" ]; then
    PYTHON_BIN="python3"
fi

PORT=8155

echo "=================================================================="
echo "  🚀 Starting Attention Studio AI (Module 12: Advanced Attention)"
echo "  Port: http://localhost:${PORT}"
echo "  Python Environment: ${PYTHON_BIN}"
echo "=================================================================="

# Check if port 8155 is already occupied and terminate stale instance if needed
PID=$(lsof -ti :${PORT} || true)
if [ -n "$PID" ]; then
    echo "⚠️ Port ${PORT} occupied by PID ${PID}. Freeing port..."
    kill -9 "$PID" || true
    sleep 1
fi

exec "$PYTHON_BIN" -m uvicorn app:app --host 0.0.0.0 --port ${PORT} --reload
