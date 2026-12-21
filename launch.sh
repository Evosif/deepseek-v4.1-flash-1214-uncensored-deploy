#!/usr/bin/env bash
# Launch the server in the background with a named log and record its PID.
set -euo pipefail
TAG="${1:-run}"
LOG="/opt/deepseek/logs/${TAG}.log"
cd /opt/deepseek
rm -f "$LOG"
nohup bash /opt/deepseek/start.sh > "$LOG" 2>&1 &
echo $! > /opt/deepseek/server.pid
echo "launched pid $(cat /opt/deepseek/server.pid) log $LOG"
