#!/usr/bin/env bash
# Start the Cloudflare Tunnel that publishes vLLM to https://llm.ulfatun.com.
#
# Credential modes (checked in this order):
#   1. Tunnel token (Zero Trust dashboard-managed tunnel)
#        - env CLOUDFLARE_TUNNEL_TOKEN, or
#        - file /opt/deepseek/tunnel/token (chmod 600)
#      The public hostname route (llm.ulfatun.com -> http://localhost:8000) is
#      configured in the Zero Trust dashboard for that tunnel.
#   2. Locally-managed tunnel config
#        - /opt/deepseek/tunnel/config.yml (+ cert.pem / <uuid>.json in the
#          same directory or ~/.cloudflared)
set -euo pipefail

DIR="/opt/deepseek/tunnel"
LOG="/opt/deepseek/logs/cloudflared.log"
PIDFILE="$DIR/cloudflared.pid"
mkdir -p "$DIR" /opt/deepseek/logs

if [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "cloudflared already running pid $(cat "$PIDFILE")"
  exit 0
fi
if pgrep -f 'cloudflared tunnel' >/dev/null 2>&1; then
  echo "cloudflared already running (unmanaged):"
  pgrep -af 'cloudflared tunnel'
  exit 0
fi

TOKEN="${CLOUDFLARE_TUNNEL_TOKEN:-}"
if [[ -z "$TOKEN" && -s "$DIR/token" ]]; then
  TOKEN="$(tr -d '\r\n' < "$DIR/token")"
fi

: > "$LOG"
if [[ -n "$TOKEN" ]]; then
  echo "starting cloudflared in token mode (dashboard-managed tunnel)"
  nohup cloudflared tunnel run --no-autoupdate --token "$TOKEN" >> "$LOG" 2>&1 &
  echo $! > "$PIDFILE"
else
  CFG="$DIR/config.yml"
  if [[ ! -s "$CFG" ]]; then
    echo "ERROR: no credentials found." >&2
    echo "  Provide /opt/deepseek/tunnel/token (tunnel token) or $CFG (local config)." >&2
    exit 1
  fi
  echo "starting cloudflared with $CFG"
  nohup cloudflared tunnel --no-autoupdate --config "$CFG" run >> "$LOG" 2>&1 &
  echo $! > "$PIDFILE"
fi
echo "launched cloudflared pid $(cat "$PIDFILE") log $LOG"
for i in $(seq 1 30); do
  if grep -q 'Registered tunnel connection' "$LOG" 2>/dev/null; then
    echo "tunnel connected (${i}s)"
    grep -E 'Registered tunnel connection|Started tunnel|INF.*connection' "$LOG" | tail -4 | cut -c1-220
    exit 0
  fi
  if ! kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    echo "cloudflared exited during startup; see $LOG" >&2
    tail -20 "$LOG" >&2
    exit 1
  fi
  sleep 1
done
echo "cloudflared still starting; see $LOG" >&2
tail -10 "$LOG" >&2
exit 2
