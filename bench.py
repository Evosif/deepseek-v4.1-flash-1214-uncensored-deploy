#!/usr/bin/env python3
"""Concurrent streaming benchmark for an OpenAI-compatible endpoint.

Measures aggregate output tok/s, per-request tok/s, TTFT, TPOT/ITL and error
rate under a fixed number of concurrent requests. Each request gets a unique
prompt so prefix caching does not hide prefill cost.
"""
import argparse
import asyncio
import json
import random
import statistics
import sys
import time
from dataclasses import dataclass, field

import httpx


PROMPT_TEMPLATES = [
    "Write a detailed technical explanation of how a modern GPU executes a matrix multiplication kernel, including memory hierarchy, tiling, and warp scheduling. Use concrete numbers.",
    "Explain the history of the Roman Republic from 509 BC to 27 BC, covering the major political institutions, conflicts, and key figures in detail.",
    "Design a fault-tolerant distributed key-value store in Rust. Discuss replication, consensus, partitioning, consistency guarantees, and failure recovery.",
    "Solve and explain the following problem step by step: how many ways can 12 distinct people be seated around two round tables of 6 if rotations are considered equivalent but swapping the tables is distinct?",
    "Write a comprehensive guide to growing tomatoes in a greenhouse, covering soil preparation, irrigation, climate control, pruning, pests, and harvesting.",
    "Compare the architectural differences between ARM, RISC-V, and x86-64 instruction sets. Discuss pipeline design, memory models, and ecosystem trade-offs.",
    "Describe the physics of black hole formation, including stellar collapse, the Schwarzschild radius, event horizons, and Hawking radiation.",
    "Outline a 12-week training plan for a marathon runner aiming to break 3 hours, with weekly mileage, workout types, recovery, and nutrition strategies.",
    "Explain the causes and consequences of the 1929 Great Depression, including monetary policy, banking failures, international trade, and recovery efforts.",
    "Write a detailed analysis of database indexing strategies: B-trees, LSM-trees, hash indexes, bitmap indexes, and their trade-offs for different workloads.",
]


@dataclass
class Result:
    idx: int
    ok: bool = False
    error: str = ""
    start: float = 0.0
    first_token: float = 0.0
    end: float = 0.0
    output_tokens: int = 0
    output_chars: int = 0
    usage_completion_tokens: int | None = None
    usage_prompt_tokens: int | None = None
    inter_token_times: list[float] = field(default_factory=list)

    @property
    def ttft(self) -> float:
        return self.first_token - self.start if self.first_token else float("nan")

    @property
    def latency(self) -> float:
        return self.end - self.start if self.end else float("nan")

    @property
    def decode_time(self) -> float:
        if not self.first_token or not self.end:
            return float("nan")
        return self.end - self.first_token

    @property
    def tok_per_s(self) -> float:
        # Output tokens after the first one divided by time after first token.
        if self.output_tokens <= 1 or not (self.decode_time > 0):
            return float("nan")
        return (self.output_tokens - 1) / self.decode_time


async def one_request(client: httpx.AsyncClient, idx: int, args) -> Result:
    res = Result(idx=idx)
    rng = random.Random(args.seed + idx)
    base = PROMPT_TEMPLATES[idx % len(PROMPT_TEMPLATES)]
    # Unique suffix keeps prefix cache cold while keeping prompt structure.
    prompt = (
        f"[request {idx} id {rng.randrange(10**12)}] "
        f"{args.prompt_extra} {base}\n\n"
        f"Please answer thoroughly in at least {args.max_tokens} tokens."
        if args.prompt_extra
        else f"[request {idx} id {rng.randrange(10**12)}] {base}\n\n"
        f"Please answer thoroughly in at least {args.max_tokens} tokens."
    )
    if args.prompt_tokens > 0:
        # Approximate the requested prompt length with deterministic filler that
        # is unique per request so prefix caching cannot hide prefill work.
        words = base.split() + args.prompt_extra.split()
        filler = []
        n = 0
        while n < args.prompt_tokens:
            block = " ".join(words)
            filler.append(block)
            n += max(1, int(len(block.split()) * 1.3))
        prompt = (
            f"[request {idx} id {rng.randrange(10**12)}] "
            + " ".join(filler)
            + f"\n\n{base}\n\nPlease answer thoroughly in at least {args.max_tokens} tokens."
        )
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if args.top_p is not None:
        payload["top_p"] = args.top_p
    if args.thinking is not None:
        payload["chat_template_kwargs"] = {
            "thinking": args.thinking,
            **({"reasoning_effort": args.reasoning_effort} if args.reasoning_effort else {}),
        }
    if args.ignore_eos:
        payload["ignore_eos"] = True
    headers = {"Authorization": f"Bearer {args.api_key}"}
    res.start = time.perf_counter()
    try:
        async with client.stream(
            "POST", f"{args.base_url}/chat/completions", json=payload, headers=headers
        ) as resp:
            if resp.status_code != 200:
                body = (await resp.aread()).decode("utf-8", "replace")[:500]
                res.error = f"HTTP {resp.status_code}: {body}"
                return res
            last_t = res.start
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                now = time.perf_counter()
                usage = obj.get("usage")
                if usage and usage.get("completion_tokens") is not None:
                    res.usage_completion_tokens = int(usage["completion_tokens"])
                if usage and usage.get("prompt_tokens") is not None:
                    res.usage_prompt_tokens = int(usage["prompt_tokens"])
                choices = obj.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    content = delta.get("content")
                    reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                    piece = (content or "") + (reasoning or "")
                    if piece:
                        if not res.first_token:
                            res.first_token = now
                        else:
                            res.inter_token_times.append(now - last_t)
                        last_t = now
                        res.output_tokens += 1
                        res.output_chars += len(piece)
        res.end = time.perf_counter()
        if res.usage_completion_tokens is not None and res.usage_completion_tokens > 0:
            # Chunk count is normally 1 per token; prefer server usage when present.
            res.output_tokens = res.usage_completion_tokens
        res.ok = res.output_tokens > 0 and res.first_token > 0
        if not res.ok and not res.error:
            res.error = "no tokens received"
    except Exception as e:  # noqa: BLE001
        res.end = time.perf_counter()
        res.error = repr(e)
    return res


async def scrape_metrics(client: httpx.AsyncClient, base_url: str) -> dict[str, float]:
    root = base_url[:-3] if base_url.endswith("/v1") else base_url
    try:
        resp = await client.get(f"{root}/metrics", timeout=10.0)
        resp.raise_for_status()
    except Exception:  # noqa: BLE001
        return {}
    out: dict[str, float] = {}
    for line in resp.text.splitlines():
        if not line or line.startswith("#"):
            continue
        try:
            name_labels, val = line.rsplit(" ", 1)
            name = name_labels.split("{", 1)[0]
            if name.endswith("_created"):
                continue
            out[name] = out.get(name, 0.0) + float(val)
        except (ValueError, KeyError):
            continue
    return out


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--model", default="deepseek-v4.1-flash-1214-uncensored")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--prompt-extra", default="")
    ap.add_argument("--prompt-tokens", type=int, default=0,
                    help="Approximate prompt length to pad to with unique filler.")
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--json-out", default="")
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--thinking", type=int, choices=[0, 1], default=None)
    ap.add_argument("--reasoning-effort", default=None)
    ap.add_argument("--ignore-eos", action="store_true")
    ap.add_argument("--no-server-metrics", action="store_true")
    args = ap.parse_args()

    limits = httpx.Limits(
        max_connections=max(100, args.concurrency * 2),
        max_keepalive_connections=max(20, args.concurrency),
    )
    async with httpx.AsyncClient(timeout=httpx.Timeout(args.timeout), limits=limits) as client:
        m_before = {} if args.no_server_metrics else await scrape_metrics(client, args.base_url)
        t0 = time.perf_counter()
        tasks = [one_request(client, i, args) for i in range(args.concurrency)]
        results = await asyncio.gather(*tasks)
        wall = time.perf_counter() - t0
        m_after = {} if args.no_server_metrics else await scrape_metrics(client, args.base_url)

    ok = [r for r in results if r.ok]
    failed = [r for r in results if not r.ok]
    out_tokens = sum(r.output_tokens for r in ok)
    server = {}
    if m_before and m_after:
        gen_delta = m_after.get("vllm:generation_tokens_total", 0) - m_before.get(
            "vllm:generation_tokens_total", 0
        )
        prompt_delta = m_after.get("vllm:prompt_tokens_total", 0) - m_before.get(
            "vllm:prompt_tokens_total", 0
        )
        drafts = m_after.get("vllm:spec_decode_num_drafts_total", 0) - m_before.get(
            "vllm:spec_decode_num_drafts_total", 0
        )
        draft_tokens = m_after.get(
            "vllm:spec_decode_num_draft_tokens_total", 0
        ) - m_before.get("vllm:spec_decode_num_draft_tokens_total", 0)
        accepted = m_after.get("vllm:spec_decode_num_accepted_tokens_total", 0) - m_before.get(
            "vllm:spec_decode_num_accepted_tokens_total", 0
        )
        server = {
            "server_generation_tokens": gen_delta,
            "server_prompt_tokens": prompt_delta,
            "server_generation_tok_s": round(gen_delta / wall, 2) if wall > 0 else 0,
            "server_prompt_tok_s": round(prompt_delta / wall, 2) if wall > 0 else 0,
            "spec_drafts": drafts,
            "spec_draft_tokens": draft_tokens,
            "spec_accepted_tokens": accepted,
            "spec_draft_accept_rate": round(accepted / draft_tokens, 4)
            if draft_tokens
            else None,
            "spec_mean_acceptance_length": round(1 + accepted / drafts, 3)
            if drafts
            else None,
        }
    summary = {
        "config": {
            "concurrency": args.concurrency,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "thinking": args.thinking,
            "ignore_eos": args.ignore_eos,
            "prompt_tokens_target": args.prompt_tokens,
            "model": args.model,
        },
        "wall_s": round(wall, 3),
        "requests_ok": len(ok),
        "requests_failed": len(failed),
        "error_rate": round(len(failed) / len(results), 4) if results else 0,
        "output_tokens": out_tokens,
        "aggregate_output_tok_s": round(out_tokens / wall, 2) if wall > 0 else 0,
        "prompt_tokens_mean": _stats([r.usage_prompt_tokens for r in ok if r.usage_prompt_tokens])["mean"]
        if any(r.usage_prompt_tokens for r in ok)
        else None,
        **server,
        "ttft_s": _stats([r.ttft for r in ok]),
        "latency_s": _stats([r.latency for r in ok]),
        "per_request_tok_s": _stats([r.tok_per_s for r in ok]),
        "tpot_ms": _stats(
            [
                1000.0 * (r.decode_time / (r.output_tokens - 1))
                for r in ok
                if r.output_tokens > 1 and r.decode_time > 0
            ]
        ),
        "itl_ms_median_all": round(
            1000.0 * statistics.median([t for r in ok for t in r.inter_token_times]), 2
        )
        if any(r.inter_token_times for r in ok)
        else None,
        "failures": [{"idx": r.idx, "error": r.error} for r in failed[:10]],
    }
    print(json.dumps(summary, indent=2))
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(
                {"summary": summary, "per_request": [r.__dict__ | {
                    "ttft": r.ttft, "latency": r.latency,
                    "tok_per_s": r.tok_per_s,
                } for r in results]},
                f,
                indent=2,
                default=str,
            )
    return 0 if not failed else 1


def _stats(xs):
    xs = [x for x in xs if x == x and x is not None]
    if not xs:
        return None
    xs = sorted(xs)
    return {
        "mean": round(statistics.mean(xs), 3),
        "median": round(statistics.median(xs), 3),
        "min": round(xs[0], 3),
        "p90": round(xs[min(len(xs) - 1, int(len(xs) * 0.9))], 3),
        "max": round(xs[-1], 3),
    }


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
