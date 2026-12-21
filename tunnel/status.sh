#!/usr/bin/env bash
# Show tunnel process/connection status and the public endpoint health.
set -u
DIR="/opt/deepseek/tunnel"
LOG="/opt/deepseek/logs/cloudflared.log"
PIDFILE="$DIR/cloudflared.pid"
if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "cloudflared pid $(cat "$PIDFILE") alive"
else
  echo "cloudflared not running"
fi
pgrep -af 'cloudflared tunnel' || true
if [[ -f "$LOG" ]]; then
  echo "--- recent log ---"
  grep -E 'Registered tunnel connection|ERR|error|failed' "$LOG" | tail -5 | cut -c1-220 || true
fi
echo "--- local vLLM ---"
curl -sS --max-time 5 http://127.0.0.1:8000/health -w ' local_health=%{http_code}\n' || true
echo "--- public endpoint ---"
curl -sS --max-time 15 -o /dev/null -w 'https://llm.ulfatun.com/health -> HTTP %{http_code}\n' https://llm.ulfatun.com/health || true
