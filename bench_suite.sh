#!/usr/bin/env bash
# Run the standard concurrency sweep and print a compact table.
set -euo pipefail
TAG="${1:-run}"
MAX_TOKENS="${2:-256}"
CONCS="${3:-1 8 16 24 30}"
OUTDIR="/opt/deepseek/results/${TAG}"
mkdir -p "$OUTDIR"

# Background GPU sampler
SAMPLER="$OUTDIR/gpu_samples.csv"
echo "ts,avg_util,max_power_w,avg_power_w,max_clk,avg_mem_used_mib" > "$SAMPLER"
(
  while true; do
    out=$(nvidia-smi --query-gpu=utilization.gpu,power.draw,clocks.sm,memory.used --format=csv,noheader,nounits 2>/dev/null || true)
    if [[ -n "$out" ]]; then
      ts=$(date +%s.%N)
      echo "$out" | awk -v ts="$ts" '
        BEGIN{n=0; su=0; sp=0; mp=0; mc=0; sm=0}
        {n++; su+=$1; sp+=$2; if($2>mp)mp=$2; if($3>mc)mc=$3; sm+=$4}
        END{if(n>0) printf "%.2f,%.1f,%.1f,%.1f,%.0f,%.0f\n", ts, su/n, mp, sp/n, mc, sm/n}
      ' >> "$SAMPLER"
    fi
    sleep 0.5
  done
) &
SPID=$!
trap 'kill $SPID 2>/dev/null || true' EXIT

echo "tag=$TAG max_tokens=$MAX_TOKENS concs=$CONCS"
for c in $CONCS; do
  python3 /opt/deepseek/bench.py \
    --concurrency "$c" --max-tokens "$MAX_TOKENS" \
    --json-out "$OUTDIR/c${c}_${MAX_TOKENS}.json" > "$OUTDIR/c${c}_${MAX_TOKENS}.txt" 2>&1 || true
  python3 - "$OUTDIR/c${c}_${MAX_TOKENS}.json" "$c" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))["summary"]
except Exception as e:
    print(f"c={sys.argv[2]} FAILED: {e}")
    raise SystemExit
ttft = (d.get("ttft_s") or {}).get("median")
pr = (d.get("per_request_tok_s") or {}).get("median")
print(
    f"c={sys.argv[2]:>2} ok={d['requests_ok']}/{d['requests_ok']+d['requests_failed']} "
    f"agg={d['aggregate_output_tok_s']:>7.1f} tok/s "
    f"per_req={pr if pr is None else round(pr,1)} "
    f"ttft={ttft}s tpot={((d.get('tpot_ms') or {}).get('median'))}ms "
    f"accept={d.get('spec_draft_accept_rate')} len={d.get('spec_mean_acceptance_length')} "
    f"prompt={d.get('prompt_tokens_mean')} wall={d['wall_s']}s"
)
PY
done
echo "--- GPU samples (peak rows) ---"
python3 - "$SAMPLER" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
if rows:
    mp = max(float(r["max_power_w"]) for r in rows)
    mu = max(float(r["avg_util"]) for r in rows)
    mm = max(float(r["avg_mem_used_mib"]) for r in rows)
    mc = max(float(r["max_clk"]) for r in rows)
    print(f"samples={len(rows)} peak_power={mp:.0f}W max_avg_util={mu:.0f}% max_clk={mc:.0f}MHz peak_mem={mm:.0f}MiB")
PY
