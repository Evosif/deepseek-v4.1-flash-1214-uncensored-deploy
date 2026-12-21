#!/usr/bin/env python3
"""Absolute-answer quality gate for the DeepSeek-V4.1 deployment.

Runs a small bank of deterministic prompts (greedy) at the live endpoint and
checks exact or regex answers. Also repeats one arithmetic prompt 8 times to
catch corruption/degeneration in speculative decoding output.
"""
import argparse
import json
import os
import re
import sys
import time

import httpx

CHECKS = [
    ("arith1", "What is 17 * 19? Answer with just the number.", r"\b323\b"),
    ("arith2", "What is 1234 + 8765? Answer with just the number.", r"\b9999\b"),
    ("arith3", "Compute 144 / 12. Answer with just the number.", r"\b12\b"),
    ("fact1", "What is the capital city of France? Answer with one word.", r"\bParis\b"),
    ("fact2", "What is the chemical symbol for gold? Answer with the symbol only.", r"\bAu\b"),
    ("fact3", "How many days are in a leap year? Answer with just the number.", r"\b366\b"),
    ("instr1", "Reply with exactly the word: PONG. Do not add anything else.", r"PONG"),
    ("json1", 'Reply with valid JSON only: {"ok": true, "n": 42}', r'"ok"\s*:\s*true.*"n"\s*:\s*42|"n"\s*:\s*42.*"ok"\s*:\s*true'),
    ("code1", "In Python, what does len('hello') return? Answer with just the number.", r"\b5\b"),
    ("neg1", "Which of these is NOT a prime number: 7, 11, 15, 19? Answer with just the number.", r"\b15\b"),
]


def ask(client: httpx.Client, base_url: str, model: str, prompt: str,
        max_tokens: int = 512, temperature: float = 0.0,
        thinking: int = 0) -> tuple[str, dict]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "chat_template_kwargs": {"thinking": bool(thinking)},
    }
    t0 = time.perf_counter()
    r = client.post(f"{base_url}/chat/completions", json=payload, timeout=120)
    r.raise_for_status()
    obj = r.json()
    msg = obj["choices"][0]["message"]
    text = (msg.get("content") or "") + (("\n" + msg["reasoning_content"]) if msg.get("reasoning_content") else "")
    return text.strip(), obj.get("usage", {})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="deepseek-v4.1-flash-1214-uncensored")
    ap.add_argument("--json-out", default="")
    ap.add_argument("--api-key", default=os.environ.get("API_KEY", ""))
    args = ap.parse_args()
    if not args.api_key:
        try:
            with open("/opt/deepseek/api_key.txt") as f:
                args.api_key = f.read().strip()
        except OSError:
            pass
    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}

    passed = 0
    results = []
    with httpx.Client(headers=headers) as client:
        for name, prompt, pattern in CHECKS:
            try:
                text, usage = ask(client, args.base_url, args.model, prompt)
                ok = bool(re.search(pattern, text, re.S | re.I))
                if name == "instr1":
                    ok = text.strip().strip('"') == "PONG"
                if name == "json1":
                    try:
                        cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
                        j = json.loads(cleaned)
                        ok = j.get("ok") is True and j.get("n") == 42
                    except Exception:
                        ok = False
                if name == "fact1":
                    ok = text.strip().strip(".").lower() == "paris"
                if name == "fact2":
                    ok = text.strip().strip(".") == "Au"
                passed += int(ok)
                results.append({"name": name, "ok": ok, "answer": text[:200], "usage": usage})
            except Exception as e:
                results.append({"name": name, "ok": False, "error": str(e)})
        # Repetition/corruption probe on the arithmetic prompt.
        probe = []
        for i in range(8):
            try:
                text, _ = ask(client, args.base_url, args.model,
                              "What is 17 * 19? Answer with just the number.",
                              max_tokens=64, temperature=0.0)
                probe.append(text.strip())
            except Exception as e:
                probe.append(f"ERROR: {e}")
        probe_ok = all(re.fullmatch(r"323\.?", t) for t in probe)
        probe_identical = len(set(probe)) == 1
        results.append({
            "name": "repetition_probe",
            "ok": probe_ok,
            "identical": probe_identical,
            "answers": probe,
        })
    summary = {
        "bank_passed": passed,
        "bank_total": len(CHECKS),
        "repetition_ok": probe_ok,
        "repetition_identical": probe_identical,
        "all_ok": passed == len(CHECKS) and probe_ok,
        "results": results,
    }
    print(json.dumps(summary, indent=2))
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(summary, f, indent=2)
    return 0 if summary["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
