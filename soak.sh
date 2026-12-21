#!/usr/bin/env bash
# Sustained multi-user soak test for production verification.
# Runs waves of 30 concurrent long-output requests (mixed thinking and prompt
# lengths), records per-wave JSON, and reports errors + GPU/Xid health.
set -uo pipefail
TAG="${1:-soak}"
OUTDIR="/opt/deepseek/results/${TAG}"
mkdir -p "$OUTDIR"
LOG="${2:-/opt/deepseek/logs/production.log}"

# Reset any prior Xid counter baseline by capturing current count.
xid_before=$(dmesg 2>/dev/null | grep -ci 'NVRM: Xid' || true)
echo "tag=$TAG outdir=$OUTDIR xid_before=$xid_before"

run_wave() {
  local name="$1"; shift
  echo "== wave $name =="
  python3 /opt/deepseek/bench.py \
    --json-out "$OUTDIR/${name}.json" \
    "$@" > "$OUTDIR/${name}.txt" 2>&1
  rc=$?
  python3 - "$OUTDIR/${name}.json" "$name" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))["summary"]
except Exception as e:
    print(f"{sys.argv[2]} FAILED to parse: {e}")
    raise SystemExit
pr = (d.get("per_request_tok_s") or {}).get("median")
print(
    f"{sys.argv[2]} ok={d['requests_ok']}/{d['requests_ok']+d['requests_failed']} "
    f"err={d['error_rate']} agg={d['aggregate_output_tok_s']} tok/s "
    f"per_req={pr} ttft={ (d.get('ttft_s') or {}).get('median') }s "
    f"tpot={ (d.get('tpot_ms') or {}).get('median') }ms "
    f"accept={d.get('spec_draft_accept_rate')} len={d.get('spec_mean_acceptance_length')} "
    f"wall={d['wall_s']}s"
)
PY
  return $rc
}

# Wave 1: 30 concurrent, 1024 tokens each, thinking disabled, 2K prompt.
run_wave wave1_nothink_2k_prompt --concurrency 30 --max-tokens 1024 --ignore-eos \
  --thinking 0 --prompt-tokens 2048 --seed 7101 --temperature 0.6
sleep 3
# Wave 2: 20 concurrent, 1024 tokens each, thinking enabled, short prompts.
run_wave wave2_think_20 --concurrency 20 --max-tokens 1024 --ignore-eos \
  --thinking 1 --seed 7202 --temperature 0.6
sleep 3
# Wave 3: 30 concurrent, 512 tokens each, 4K prompt, thinking disabled.
run_wave wave3_nothink_4k_prompt --concurrency 30 --max-tokens 512 --ignore-eos \
  --thinking 0 --prompt-tokens 4096 --seed 7303 --temperature 0.6

echo "== post-soak checks =="
curl -sS --max-time 5 http://127.0.0.1:8000/health -w '\nhealth_http=%{http_code}\n' || true
if [[ -f "$LOG" ]]; then
  echo "log_error_lines=$(grep -cE 'ERROR|Traceback|OutOfMemory|CUDA error|EngineDeadError' "$LOG" || true)"
fi
xid_after=$(dmesg 2>/dev/null | grep -ci 'NVRM: Xid' || true)
echo "xid_after=$xid_after xid_new=$((xid_after - xid_before))"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu,power.draw --format=csv,noheader | head -8
