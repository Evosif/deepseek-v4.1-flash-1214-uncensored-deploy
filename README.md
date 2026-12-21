# DeepSeek-V4.1-Flash-1214-Uncensored — Production Deployment

Production inference stack for
[`OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored`](https://huggingface.co/OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored)
on **8× NVIDIA RTX PRO 6000 Blackwell (SM120)**, served by vLLM with full
**1,048,576-token context** and exposed publicly through a Cloudflare Tunnel at
`https://llm.ulfatun.com`.

See [`DEPLOYMENT_REPORT.md`](DEPLOYMENT_REPORT.md) for full benchmark history,
A/B experiments, rejected optimizations, and verification evidence.

---

## Architecture

```
Client ──HTTPS──> https://llm.ulfatun.com
                     │  Cloudflare edge (TLS, proxied CNAME)
                     ▼
              cloudflared tunnel "deepseek-v41" (4× QUIC)
                     │  http://127.0.0.1:8000
                     ▼
              vLLM OpenAI API (--api-key <API_KEY>)
                     │  TP8 + EP8, FlashInfer CUTLASS MoE (MXFP4/MXFP8)
                     ▼
              8× RTX PRO 6000 Blackwell (SM120), 87.4 GiB/GPU resident
```

## Production configuration (locked defaults in `start.sh`)

| Setting | Value |
|---|---|
| Parallelism | `--tensor-parallel-size 8 --enable-expert-parallel` |
| MoE backend | `flashinfer_cutlass` (MXFP4 weights / MXFP8 activations) |
| KV cache | FP8 (`fp8_ds_mla`), block size 64, 11,060,715 tokens |
| Sparse indexer | `attention-config {"indexer_kv_dtype":"fp8"}` |
| Context | `--max-model-len 1048576` |
| Batching | `--max-num-seqs 256 --max-num-batched-tokens 16384` |
| Prefix caching | enabled |
| Speculative decoding | DSpark, FP8 draft LM head, per-batch tiers `[[1,4,5],[5,16,2],[17,1024,3]]` |
| Sampling | `--enable-batch-sharded-sampling` |
| Engram | CPU offload, NUMA bind `0 0 0 0 1 1 1 1` |
| Auth | `--api-key <API_KEY>` (env `API_KEY` or `/opt/deepseek/api_key.txt`) |
| GPU memory | `--gpu-memory-utilization 0.93` |
| CUDA graphs | prefill 8192 / decode 256 |

Rejected after A/B testing (see report): EPLB, nvfp4 draft head, k=5
high-batch tier, b12x linear/MoE, Engram on GPU, block size 12, NCCL
symmetric-memory all-reduce, FlashInfer PCIe IPC all-reduce (unsupported on
PCIe), DBO/microbatching, SM100-only indexer paths.

## Requirements

- 8× RTX PRO 6000 Blackwell (SM120) or equivalent with ≥96 GB VRAM each,
  CUDA 13 / PyTorch 2.x, vLLM `v0.1.dev26393+gf247de72b` (the build used here)
- ≥ 512 GB host RAM (Engram tables live in pinned host memory)
- `cloudflared` ≥ 2026.12.2
- Model files at `/opt/models/deepseek-v4.1-flash-1214-uncensored`
  (`HF_HUB_OFFLINE=1` is set in `start.sh`; download the model before first
  start, e.g. `huggingface-cli download OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored --local-dir /opt/models/deepseek-v4.1-flash-1214-uncensored`)

## Quick start

```bash
# 1. Model
#    place/download weights at /opt/models/deepseek-v4.1-flash-1214-uncensored

# 2. Start vLLM (takes ~3 minutes: weight load + 68s CUDA graph capture)
/opt/deepseek/launch.sh production     # background, log -> logs/production.log
/opt/deepseek/wait_ready.sh /opt/deepseek/logs/production.log

# 3. Verify
/opt/deepseek/verify.sh                # health, models, chat, streaming, tools, vision
python3 /opt/deepseek/quality_check.py # 10-question gate + repetition probe

# 4. Start Cloudflare Tunnel (one-time setup below)
/opt/deepseek/tunnel/start.sh
/opt/deepseek/tunnel/status.sh
```

Stop with `/opt/deepseek/stop.sh` (waits for GPU memory to drain) and
`/opt/deepseek/tunnel/stop.sh`.

### Environment overrides

`start.sh` reads its settings from environment variables, e.g.:

```bash
API_KEY=my-secret-key GPU_MEM_UTIL=0.93 MAX_NUM_SEQS=256 \
  /opt/deepseek/launch.sh production
```

Notable toggles: `API_KEY`, `MAX_MODEL_LEN`, `MAX_NUM_SEQS`,
`MAX_NUM_BATCHED_TOKENS`, `GPU_MEM_UTIL`, `SPEC_CONFIG`, `EPLB` related
`ENABLE_EPLB`/`EPLB_CONFIG` (default off), `LONG_PREFILL_TOKEN_THRESHOLD`
(default 0; tested and reverted — see report), `ENABLE_DBO` (default 0),
`ATTENTION_CONFIG`, `COMPILATION_CONFIG`, `ADDITIONAL_CONFIG`.

## API

```
Base URL:  https://llm.ulfatun.com/v1
API key:   <API_KEY>          (Authorization: Bearer <API_KEY>)
Models:    deepseek-v4.1-flash-1214-uncensored   (default)
           deepseek-v4.1-flash
           deepseek
```

```bash
curl https://llm.ulfatun.com/v1/chat/completions \
  -H "Authorization: Bearer $API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "deepseek-v4.1-flash-1214-uncensored",
    "messages": [{"role":"user","content":"Reply with exactly: OK"}],
    "max_tokens": 16,
    "temperature": 0,
    "chat_template_kwargs": {"thinking": false}
  }'
```

`/health` stays unauthenticated (for uptime checks); every `/v1/*` request
requires the bearer token (401 without it, verified on both local and public
endpoints). `thinking: true` (default) enables reasoning; `stream: true`
returns SSE. Vision (up to 2 images per prompt) and tool calling are enabled.

## Cloudflare Tunnel setup

The tunnel is **locally managed** with `cloudflared` (not a Zero Trust token
connector):

```bash
# 1. Authorize the zone (interactive browser link; writes /root/.cloudflared/cert.pem)
cloudflared tunnel login

# 2. Create a tunnel (or reuse an existing one)
cloudflared tunnel create deepseek-v41
#    -> writes /root/.cloudflared/<TUNNEL-UUID>.json

# 3. Point DNS at the tunnel
cloudflared tunnel route dns deepseek-v41 llm.ulfatun.com

# 4. Write config from the example (replace TUNNEL-UUID / hostname)
cp /opt/deepseek/tunnel/config.yml.example /opt/deepseek/tunnel/config.yml
chmod 600 /opt/deepseek/tunnel/config.yml

# 5. Start and check
/opt/deepseek/tunnel/start.sh
/opt/deepseek/tunnel/status.sh
```

`tunnel/config.yml.example` maps `llm.ulfatun.com -> http://127.0.0.1:8000`
with long-lived keepalive connections for streaming. Credentials
(`/root/.cloudflared/cert.pem` and `<TUNNEL-UUID>.json`) and the rendered
`config.yml` are intentionally **not** committed.

If you prefer a Zero Trust dashboard-managed tunnel instead, put its token in
`/opt/deepseek/tunnel/token` (chmod 600) and configure the public hostname
`llm -> ulfatun.com` to `http://localhost:8000` in the dashboard;
`tunnel/start.sh` detects token mode automatically.

## Operations

| Task | Command / file |
|---|---|
| Start server | `/opt/deepseek/launch.sh production` |
| Wait for ready | `/opt/deepseek/wait_ready.sh /opt/deepseek/logs/production.log` |
| Stop server | `/opt/deepseek/stop.sh` |
| Verify stack | `/opt/deepseek/verify.sh` |
| Quality gate | `python3 /opt/deepseek/quality_check.py --json-out out.json` |
| Throughput bench | `python3 /opt/deepseek/bench.py --help` / `bench_suite.sh` |
| Long-context needle | `python3 /opt/deepseek/longctx_test.py` |
| Soak test | `soak.sh` |
| Tunnel start/stop/status | `tunnel/start.sh`, `tunnel/stop.sh`, `tunnel/status.sh` |
| Logs | `logs/production.log`, `logs/cloudflared.log` |

Useful Prometheus metrics on `http://127.0.0.1:8000/metrics`:
`vllm:num_requests_running`, `vllm:num_requests_waiting`,
`vllm:kv_cache_usage_perc`, `vllm:prefix_cache_hits_total`,
`vllm:time_to_first_token_seconds_*`,
`vllm:request_prefill_time_seconds_*`.

## Measured performance (production config)

Benchmark: `temperature=0.6`, `max_tokens=256`, 2K prompts, final production
run (`results/production/`):

| Concurrency | Throughput | Notes |
|---|---|---|
| 1 | 208 tok/s | single-stream latency-bound (PCIe TP all-reduce) |
| 8 | 770 tok/s | |
| 16 | 1,103 tok/s | |
| 24 | 1,302 tok/s | |
| 30 | 1,361 tok/s | ≥300 tok/s from ~4 concurrent users |
| 64 | 2,430 tok/s | |

- Soak test: 30 users × 1024 tokens → 1,195 tok/s, 30/30 OK;
  20 users thinking → 1,150 tok/s, 20/20 OK; 30 users 4K prompt → 879 tok/s, 30/30 OK.
- Long context: needle found at 128K (6.7 s), 256K (10.7 s), 512K (23.8 s),
  and 999,991 tokens (52.6 s, ~19k tok/s prefill).
- KV pool: 11,060,715 tokens = 10.55× concurrent full 1M-token requests.
- Quality gate: 10/10 deterministic answers, 8/8 identical repetition probe.

### Workload notes

- Prefix caching is exact-prefix; editing old turns, changing the system prompt,
  or inserting content at the front invalidates the cached prefix. Prefer
  append-only conversations for high cache-hit rates.
- Prefill of cold very-long prompts is expensive (hundreds of k tokens take
  tens of seconds); several simultaneous cold 500k–1M prompts queue behind
  each other. Trim context or avoid concurrent cold huge prompts.
- Client timeouts during very long prefills appear as
  `stream canceled by remote` in `cloudflared.log`; that is the client
  disconnecting, not a tunnel fault.

## Security

- API key auth is enforced by vLLM (`--api-key`). Set the key via the
  `API_KEY` environment variable or `/opt/deepseek/api_key.txt` (chmod 600);
  no key is hardcoded in `start.sh`. If neither is set, the launcher starts
  without auth and prints a warning.
- The key file `api_key.txt` and Cloudflare credentials are excluded from git.
- For stronger protection, put Cloudflare Access (Zero Trust → Access →
  Applications) in front of `llm.ulfatun.com` so only allowed emails can reach
  the endpoint; `/health` can remain bypassed for monitoring.

## Repository layout

```
start.sh / stop.sh / launch.sh / wait_ready.sh   vLLM lifecycle
verify.sh / quality_check.py                     smoke + quality gates
bench.py / bench_suite.sh / bench_compare.py     throughput benchmarks
longctx_test.py / soak.sh                        long-context + soak tests
tunnel/                                          cloudflared lifecycle + config example
experiments/                                     historical launcher variants (v1/v2)
results/production/                              final verification JSON + summaries
DEPLOYMENT_REPORT.md                             full production report & A/B history
```
