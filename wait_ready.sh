#!/usr/bin/env bash
# Wait for the server to pass /health and print key startup lines.
set -u
LOG="${1:-/opt/deepseek/logs/server.log}"
START=$(date +%s)
for i in $(seq 1 360); do
  if curl -sS --max-time 2 http://127.0.0.1:8000/health >/dev/null 2>&1; then
    echo "READY after $(( $(date +%s) - START ))s"
    grep -E "GPU KV cache size|maximum concurrency|Graph capturing finished|Application startup complete|ERROR|Traceback|ValueError|RuntimeError|OutOfMemory|CUDA error" "$LOG" | grep -v -E "TileLang|T.vectorized|expandable_segments" | tail -20 | cut -c1-260
    exit 0
  fi
  if ! kill -0 "$(cat /opt/deepseek/server.pid)" 2>/dev/null; then
    echo "SERVER EXITED"
    grep -E "Traceback|ERROR|Error|ValueError|RuntimeError|OutOfMemory|CUDA error|Exception" "$LOG" | grep -v -E "TileLang|T.vectorized" | tail -30 | cut -c1-260
    exit 1
  fi
  sleep 5
done
echo "TIMEOUT waiting for health"
exit 2
