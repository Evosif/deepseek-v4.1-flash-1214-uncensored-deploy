#!/usr/bin/env bash
# Stop the Cloudflare Tunnel started by /opt/deepseek/tunnel/start.sh.
set -u
DIR="/opt/deepseek/tunnel"
PIDFILE="$DIR/cloudflared.pid"
if [[ -f "$PIDFILE" ]]; then
  PID="$(cat "$PIDFILE" 2>/dev/null || true)"
  if [[ -n "${PID:-}" ]] && kill -0 "$PID" 2>/dev/null; then
    kill "$PID" 2>/dev/null || true
    for _ in $(seq 1 15); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
    kill -9 "$PID" 2>/dev/null || true
  fi
  rm -f "$PIDFILE"
fi
pkill -f 'cloudflared tunnel' 2>/dev/null || true
sleep 1
if pgrep -af 'cloudflared tunnel' >/dev/null 2>&1; then
  echo "still running:"; pgrep -af 'cloudflared tunnel'
else
  echo "cloudflared stopped"
fi
