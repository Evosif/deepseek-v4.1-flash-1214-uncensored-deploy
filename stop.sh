#!/usr/bin/env bash
# Stop the running vLLM server and wait for GPU memory to drain.
set -u
PID_FILE=/opt/deepseek/server.pid
if [[ -f "$PID_FILE" ]]; then
  PID="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [[ -n "${PID:-}" ]] && kill -0 "$PID" 2>/dev/null; then
    kill "$PID" 2>/dev/null || true
  fi
fi
for i in $(seq 1 60); do
  if ! pgrep -f 'vllm serve /opt/models/deepseek-v4.1-flash-1214-uncensored' >/dev/null 2>&1; then
    break
  fi
  sleep 1
done
pkill -9 -f 'vllm serve /opt/models/deepseek-v4.1-flash-1214-uncensored' 2>/dev/null || true
pkill -9 -f 'VLLM::Worker' 2>/dev/null || true
pkill -9 -f 'VLLM::EngineCore' 2>/dev/null || true
# Wait for the GPUs to drop back to idle.
for i in $(seq 1 60); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -nr | head -1)
  if [[ "${used:-0}" -lt 2000 ]]; then
    break
  fi
  sleep 2
done
rm -f "$PID_FILE"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | head -8
