#!/usr/bin/env python3
"""Long-context needle-in-a-haystack test against a vLLM OpenAI endpoint."""
import argparse
import json
import time
import urllib.request

BASE = "http://127.0.0.1:8000"
NEEDLE = "The secret verification code is ZEBRA-7391-QUARTZ."
FILLER = (
    "Alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima "
    "mike november oscar papa quebec romeo sierra tango uniform victor whiskey "
    "xray yankee zulu. The quick brown fox jumps over the lazy dog while "
    "scientists measure atmospheric pressure, ocean salinity, and glacial melt "
    "across remote research stations. "
)


def post(path: str, body: dict, timeout: float = 1200.0) -> dict:
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def token_count(text: str) -> int:
    out = post("/tokenize", {"model": "deepseek-v4.1-flash-1214-uncensored", "prompt": text})
    return len(out["tokens"])


def build_prompt(target_tokens: int) -> str:
    # Fill with repeated filler and put the needle at the midpoint.
    lo, hi = 1, 10
    while token_count(FILLER * hi) < target_tokens:
        hi *= 2
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if token_count(FILLER * mid) <= target_tokens:
            lo = mid
        else:
            hi = mid - 1
    reps = lo
    filler = FILLER * reps
    n = token_count(filler)
    half = len(filler) // 2
    # Avoid splitting in the middle of a word
    cut = filler.rfind(" ", 0, half) + 1
    prompt = filler[:cut] + "\n" + NEEDLE + "\n" + filler[cut:]
    prompt += (
        "\n\nQuestion: What is the secret verification code mentioned in the text? "
        "Reply with only the code."
    )
    return prompt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, nargs="+", default=[131072, 262144, 524288, 1000000])
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--thinking", type=int, default=0)
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    results = []
    for target in args.tokens:
        t0 = time.perf_counter()
        prompt = build_prompt(target)
        build_s = time.perf_counter() - t0
        src_tokens = token_count(prompt)
        body = {
            "model": "deepseek-v4.1-flash-1214-uncensored",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": args.max_tokens,
            "temperature": 0,
            "stream": False,
        }
        if args.thinking is not None:
            body["chat_template_kwargs"] = {"thinking": bool(args.thinking)}
        print(f"[{target}] sending prompt_tokens={src_tokens} (build {build_s:.1f}s)...", flush=True)
        t1 = time.perf_counter()
        try:
            resp = post("/v1/chat/completions", body)
            wall = time.perf_counter() - t1
            msg = resp["choices"][0]["message"]
            text = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
            usage = resp.get("usage", {})
            row = {
                "target_tokens": target,
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "wall_s": round(wall, 2),
                "prefill_tok_s": round(usage.get("prompt_tokens", 0) / wall, 1) if wall > 0 else None,
                "answer": text[:200],
                "needle_found": "ZEBRA-7391-QUARTZ" in text,
                "ok": True,
            }
        except Exception as e:  # noqa: BLE001
            wall = time.perf_counter() - t1
            row = {
                "target_tokens": target,
                "prompt_tokens": src_tokens,
                "wall_s": round(wall, 2),
                "ok": False,
                "error": repr(e),
            }
        print(json.dumps(row, indent=2), flush=True)
        results.append(row)
        if args.json_out:
            with open(args.json_out, "w") as f:
                json.dump(results, f, indent=2)
    return 0 if all(r.get("ok") for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
