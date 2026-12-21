#!/usr/bin/env python3
"""Summarize bench.py JSON outputs from multiple arms into one table."""
import glob
import json
import os
import sys


def summarize(files):
    rows = []
    for f in files:
        try:
            d = json.load(open(f))["summary"]
        except Exception as e:
            rows.append((f, None, str(e)))
            continue
        rows.append((f, d, None))
    return rows


def main():
    paths = sys.argv[1:]
    files = []
    for p in paths:
        files.extend(sorted(glob.glob(p)))
    if not files:
        print("no files")
        return 1
    print(f"{'file':<44} {'c':>3} {'ok':>6} {'agg':>8} {'per_req':>8} "
          f"{'ttft_ms':>8} {'tpot_ms':>8} {'accept':>7} {'len':>6} {'wall':>6}")
    for f, d, err in summarize(files):
        if d is None:
            print(f"{os.path.basename(f):<44} ERROR {err}")
            continue
        ttft = (d.get("ttft_s") or {}).get("median")
        tpot = (d.get("tpot_ms") or {}).get("median")
        pr = (d.get("per_request_tok_s") or {}).get("median")
        print(
            f"{os.path.basename(f):<44} {d['config']['concurrency']:>3} "
            f"{d['requests_ok']:>3}/{d['requests_ok']+d['requests_failed']:<2} "
            f"{d['aggregate_output_tok_s']:>8.1f} "
            f"{(pr if pr is not None else float('nan')):>8.1f} "
            f"{(ttft*1000 if ttft is not None else float('nan')):>8.1f} "
            f"{(tpot if tpot is not None else float('nan')):>8.1f} "
            f"{(d.get('spec_draft_accept_rate') or 0)*100:>6.1f}% "
            f"{(d.get('spec_mean_acceptance_length') or 0):>6.2f} "
            f"{d['wall_s']:>6.2f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
