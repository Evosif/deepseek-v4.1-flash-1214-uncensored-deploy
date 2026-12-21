# DeepSeek-V4.1-Flash-1214-Uncensored — Production Deployment Report

Status: **LIVE** (launched 2026-12-21 02:48 UTC, ready in 156 s, PID in `/opt/deepseek/server.pid`, log `/opt/deepseek/logs/production.log`)

Endpoint: `http://0.0.0.0:8000/v1` (OpenAI-compatible)
Model names: `deepseek-v4.1-flash-1214-uncensored`, `deepseek-v4.1-flash`, `deepseek`
Context window: **1,048,576 tokens** (`/v1/models` reports `max_model_len=1048576`)

## Hardware / software
- 8× NVIDIA RTX PRO 6000 Blackwell Server Edition (SM120, 97,887 MiB HBM each, 600 W limit, PCIe, no NVLink)
- 2× Xeon Platinum 8559C (192 logical CPUs, 2 NUMA nodes), 2.0 TiB RAM, no swap
- vLLM `0.1.dev26393+gf247de72b` (native `DeepseekV41ForCausalLM`), torch `2.14.0+cu132`, FlashInfer `0.7.6`, Triton `3.8.0`, NCCL `2.31.2`

## Production configuration (`/opt/deepseek/start.sh` defaults)
| Setting | Value |
|---|---|
| Parallelism | TP=8 + EP=8 (`--enable-expert-parallel`), DP=1 |
| MoE backend | `--moe-backend flashinfer_cutlass` → `FlashInferExperts [w=mxfp4, a=mxfp8]` for 40 target + 3 MTP layers |
| Speculative decoding | DSpark, `num_speculative_tokens=5`, tier table `[[1,4,5],[5,16,2],[17,1024,3]]`, `draft_sample_method=probabilistic`, `rejection_sample_method=block`, `draft_lm_head_quantization=fp8` |
| Sampling | `--enable-batch-sharded-sampling` (DSpark sequential sampling sharded across 8 TP ranks) |
| KV cache | `--block-size 64 --kv-cache-dtype fp8` (`fp8_ds_mla`), `--attention-config '{"indexer_kv_dtype":"fp8"}'`, prefix caching enabled |
| Engine limits | `max-model-len 1048576`, `max-num-seqs 256`, `max-num-batched-tokens 16384`, `gpu-memory-utilization 0.93` |
| CUDA graphs | `max_prefill_cudagraph_capture_tokens 8192`, `max_decode_cudagraph_capture_requests 256` (`FULL_AND_PIECEWISE`) |
| Engram | `cpu_offload=true` (default), 11.80 GiB pinned host table per rank, `--numa-bind-nodes 0 0 0 0 1 1 1 1` |
| Vision / parsers | Vision tower loaded (`--limit-mm-per-prompt '{"image": 2}'`), `deepseek_v41` reasoning + tool-call parsers, auto tool choice |
| Misc env | `VLLM_USE_FLASHINFER_SAMPLER=1`, `VLLM_WORKER_MULTIPROC_METHOD=spawn`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, offline HF, OMP unset |

KV cache pool: **11,060,715 tokens** = **10.55×** full 1M-token requests concurrently (capture 67 s, 7.46 GiB/rank).

## Measured throughput (final production run, output tokens after TTFT; T=0.6, max_tokens=256, unique prompts)
| Concurrency | Aggregate tok/s | Per-request median tok/s | TTFT | TPOT | Draft accept | Mean acceptance length |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 208.2 | 215.6 | 0.047 s | 4.64 ms | 41.2% | 3.06 |
| 8 | 770.4 | 106.1 | 0.147 s | 9.43 ms | 58.1% | 2.19 |
| 16 | 1102.5 | 75.4 | 0.197 s | 13.27 ms | 58.4% | 2.18 |
| 24 | 1302.3 | 58.8 | 0.217 s | 17.00 ms | 47.7% | 2.41 |
| 30 | 1361.1 | 51.6 | 0.270 s | 19.39 ms | 47.5% | 2.42 |
| 64 | 2429.9 | 43.9 | 0.602 s | 22.78 ms | 46.5% | 2.39 |

All sweeps: 0 errors. GPU: 100% utilization, peak 308 W (of 600 W), ~87.4 GiB/GPU at peak soak (limit 91 GiB at 0.93 util), max SM clock 2370–2385 MHz.

Repeat confirmations (same config, prior v15 runs): c1 216.4 (mean of 2) / 229.6 best, c8 781.0, c16 1114.3, c24 1293.9, c30 1369.1 (mean of 2), c64 2447.9. Single-stream throughput varies ±6–13% run-to-run.

## Production verification (all passed on the live server)
- `verify.sh`: `/health` → HTTP 200; `/v1/models` → 3 aliases, `max_model_len=1048576`; non-streaming chat → `OK`; streaming with thinking → `323`, reasoning 34 chars; tool call → `get_weather({"city":"Paris"})`, `finish_reason=tool_calls`; vision → `Red`.
- Quality gate (`results/production/quality.json`): 10/10 answer bank, repetition identical, `all_ok=true`.
- Long-context needle (`ZEBRA-7391-QUARTZ`, `results/production/longctx.json`):

| Target | Prompt tokens | Wall | Prefill tok/s | Needle found |
|---:|---:|---:|---:|---|
| 131,072 | 131,081 | 6.70 s | 19,578 | ✅ |
| 262,144 | 262,121 | 10.67 s | 24,576 | ✅ |
| 524,288 | 524,271 | 23.83 s | 22,002 | ✅ |
| 1,000,000 | 999,991 | 52.62 s | 19,003 | ✅ |

- Sustained soak (`results/production/soak.txt`):
  - Wave 1: 30 concurrent × 1024 tok, 2K prompt → 30/30 ok, **1195.3 tok/s**, p50 per-req 47.4 tok/s, wall 25.7 s
  - Wave 2: 20 concurrent × 1024 tok, thinking on → 20/20 ok, **1149.5 tok/s**, p50 60.5 tok/s, wall 17.8 s
  - Wave 3: 30 concurrent × 512 tok, 4K prompt → 30/30 ok, **878.8 tok/s**, wall 17.5 s
  - Post-soak: health 200, engine log error lines = 0, `Xid` count = 0 (before and after).

## Optimization history (A/B tested on this server)
| Version | Change | c1 | c8 | c16 | c24 | c30 | c64 | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| baseline | TP8, 131K, no DSpark, DeepGEMM MoE | 90.5 | 422.7 | – | 907.1 | – | – | baseline |
| v1 | TP8+EP8, 1M, FP8 KV/indexer, DSpark k=3 | 197.4 | 755.0 | 1081.1 | 1249.3 | 1283.2 | – | first 1M + EP build |
| v2 | NUMA bind, max-num-seqs 256, DSpark k=5 tiers, decode graph 256 | 217.6 | 743.9 | 1077.2 | 1219.9 | 1314.4 | – | kept |
| v3 | `dspark_fused_markov=true` | 205.6 | 719.7 | 1065.9 | 1228.3 | 1317.4 | – | rejected (noise) |
| v4 | Engram on GPU (`cpu_offload=false`) | 198.3 | 738.4 | 1051.8 | 1228.8 | 1304.6 | – | rejected (KV pool collapsed to 1.56M tokens) |
| v6 | batch-sharded sampling | 199.2 | 763.1 | 1066.2 | 1251.0 | 1367.3 | 2443.5 | kept (KV 11.00M) |
| v8 | `--linear-backend b12x` | 211.2 | 729.0 | 1045.8 | 1264.4 | 1338.8 | – | rejected |
| v9 | TP8 MoE `b12x` (no EP) | 214.3 | 726.5 | 1005.8 | 1171.5 | 1313.7 | – | rejected (KV 6.53M) |
| v10 | DSpark tier k=3 for batch 5–16 | 214.4 | 725.6 | 1044.0 | 1246.7 | 1369.7 | – | neutral vs v6 |
| v13 | DSpark k=5 for batch ≥17 | 198.7 | 763.0 | 1087.0 | 1114.7 | 1474.5 | 2102.9 | rejected (noisy; c24/c64 regression) |
| v14 | EPLB (32 redundant experts) | 152.3 | 523.9 | 902.1 | 1030.6 | 1127.5 | 2299.5 | rejected (large regression) |
| v15 | **FP8 draft LM head** (`draft_lm_head_quantization=fp8`) | 208–248 | 770–781 | 1090–1114 | 1284–1302 | 1352–1398 | 2430–2450 | **ADOPTED** (KV 11.06M, +2–3% mid-batch) |
| v16 | NVFP4 draft LM head | 187.1 | 762.4 | 1050.2 | 1253.0 | 1379.0 | 2414.6 | rejected |

## Blocked / unsupported paths (verified error evidence)
- FlashInfer PCIe IPC all-reduce (`VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1`): fails at startup `RuntimeError: CUDART error: peer access is not supported between these two devices` — GPU P2P only exists within adjacent PCIe pairs (0-1, 2-3, 4-5, 6-7); no NVLink.
- NCCL symmetric-memory all-reduce (`VLLM_USE_NCCL_SYMM_MEM=1`): `SymmMemCommunicator: Device capability 12.0 not supported`; microbenchmark 197 µs vs 45 µs (1 row) / 75 µs (30 rows) for PYNCCL — 2.6–4.4× slower, rejected. PYNCCL all-reduce itself costs ~45 µs @ 60 KiB, ~167 µs @ 1.8 MiB.
- Adaptive verification: `Adaptive verification trims verification requests on device, which the DeepseekV41IndexerBackend attention backend does not support.`
- DBO/microbatching: `DeepSeek V4.1 Engram does not support DBO or microbatching. Disable --enable-dbo and set --ubatch-size to 0.`
- `indexer_kv_dtype=mxfp4` / `indexer_sparse_logits`: require SM100-family; not available on SM120.
- mHC fused all-reduce/overlap, `SymmMemCommunicator` custom path, `decode_backend=latency_specialized`: SM90/SM100/SM103-only paths; current TP all-reduce is PYNCCL.
- `wo_a` (`DeepseekV4GroupedWoA`): `EmulationMxfp8LinearKernel` (load-time dequant → BF16 bmm). DeepGEMM `fp8_einsum` works on SM120 but is 2–4× slower than BF16 bmm at decode shapes (M=1: 9.9 µs vs 3.6 µs; M=30: 10.1 vs 5.0; M=180: 22.7 vs 11.0), so the emulation path is not a regression.
- DeepGEMM MXFP8 bmm is gated to SM100 (`DeepGemmMxfp8BmmLinearKernel.is_supported()`).
- EPLB and `dspark_fused_markov` and `b12x` linear/MoE were tested and rejected (see table).

## Operations
- Launch: `/opt/deepseek/launch.sh [tag]` (wraps `start.sh`; defaults = production config)
- Wait: `/opt/deepseek/wait_ready.sh /opt/deepseek/logs/<tag>.log`
- Stop: `/opt/deepseek/stop.sh`
- Health: `curl -sS http://127.0.0.1:8000/health`
- Tools: `verify.sh`, `quality_check.py`, `bench.py`, `bench_suite.sh`, `longctx_test.py`, `soak.sh`
- Results: `/opt/deepseek/results/production/` and per-experiment dirs under `/opt/deepseek/results/`
- Startup takes ~156–196 s (weights load + 67 s CUDA graph capture).
- State after verification: server left running and idle (0% GPU util, ~87.4 GiB/GPU resident, health 200, 0 errors, 0 Xid).

## Caveats
- Single-stream output is ~208–220 tok/s (T=0.6); it does not reach 300 tok/s for a single request. Aggregate throughput exceeds 300 tok/s from ~4 concurrent requests onward: 770 tok/s @8, 1102 @16, 1361 @30, 2430 @64, and ~1150–1200 tok/s on sustained 20–30-user soak waves with 1K-token outputs.
- Hardware limit: 8 GPUs on PCIe without NVLink; TP all-reduce is PYNCCL (~45–170 µs per collective). ~80–120 all-reduces per decode step is the main non-GEMM cost.
- Benchmark noise: ±2% cross-point noise, ±6–13% single-stream spread; acceptance length 2.2–3.1 depending on concurrency.

## Public access (Cloudflare Tunnel)
- URL: **https://llm.ulfatun.com** (OpenAI base: `https://llm.ulfatun.com/v1`)
- Cloudflare tunnel: `deepseek-v41` (`d61c57d5-9932-4b00-aafb-d1924e531229`), CNAME `llm.ulfatun.com -> d61c57d5-9932-4b00-aafb-d1924e531229.cfargotunnel.com` (proxied)
- Origin: `http://127.0.0.1:8000` (local vLLM)
- Tunnel config: `/opt/deepseek/tunnel/config.yml`; credentials: `/root/.cloudflared/cert.pem` and `/root/.cloudflared/d61c57d5-9932-4b00-aafb-d1924e531229.json` (both chmod 600)
- Control: `/opt/deepseek/tunnel/start.sh`, `/opt/deepseek/tunnel/stop.sh`, `/opt/deepseek/tunnel/status.sh`; log `/opt/deepseek/logs/cloudflared.log`
- Verified through the public tunnel (2026-12-21 03:03 UTC): `/health` 200; `/v1/models` 3 aliases @ 1048576; non-streaming chat `TUNNEL OK`; streaming SSE complete to `[DONE]`; 4 registered QUIC edge connections.
- Auth: vLLM currently has no API key; endpoint is publicly reachable. Protect with Cloudflare Access (Zero Trust) or vLLM `--api-key`.

## Auth + long-prefill fairness (2026-12-21 03:20–03:24 UTC)
- API key enabled: `--api-key <API_KEY>` in `/opt/deepseek/start.sh` (`API_KEY` env override or read from `/opt/deepseek/api_key.txt`, chmod 600; key value intentionally not recorded in this repo). All `/v1/*` requests now require `Authorization: Bearer <API_KEY>`; `/health` remains open.
- Long-prompt fairness enabled: `--long-prefill-token-threshold 2048 --long-prefill-token-threshold-adaptive` (`LONG_PREFILL_TOKEN_THRESHOLD`, `LONG_PREFILL_TOKEN_THRESHOLD_ADAPTIVE` in `start.sh`). Single-request batches still use the full 16k prefill budget; with multiple requests the effective cap floors at `max_num_batched_tokens / eligible_requests`.
- Restart: PID changed 84746 → 91852; ready in 171s; KV pool unchanged (11,060,715 tokens; 10.55× 1M requests); 0 errors in log.
- Verified: local/public without key or wrong key → 401; correct key → 200 `/v1/models` (3 aliases @ 1048576); public streaming completes; `verify.sh` passes (non-stream `OK`, streaming+thinking `323`, tool call `get_weather({"city":"Paris"})`, vision `Red`); quality gate 10/10, repetition identical, `all_ok=true` (`results/production/quality_after_apikey.json`).
- Tooling updated for auth: `/opt/deepseek/verify.sh` reads `/opt/deepseek/api_key.txt` (or `API_KEY`); `/opt/deepseek/quality_check.py` sends the bearer key automatically.
- Correction (03:29 UTC): the long-prefill cap was reverted to defaults (`LONG_PREFILL_TOKEN_THRESHOLD=0`, adaptive off). Live traffic showed a nonzero cap + adaptive admits all queued huge cold prompts in parallel and splits the 16k budget (`Running: 8, Waiting: 0`), delaying TTFT for everyone until clients canceled; default FCFS chunking is better for this burst-of-long-prompts workload. Final process PID 95361, ready in 170s, `--api-key <API_KEY>` only, KV pool unchanged 11,060,715 tokens; public/local auth checks 401 without key / 200 with key.
