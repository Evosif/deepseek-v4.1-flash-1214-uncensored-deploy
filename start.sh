#!/usr/bin/env bash
# DeepSeek-V4.1-Flash-1214-Uncensored production launcher
# 8x RTX PRO 6000 Blackwell (SM120): TP8 + EP8, FlashInfer CUTLASS MoE
# (MXFP4 weights / MXFP8 activations), DSpark speculative decoding with an
# FP8-quantized draft LM head, batch-sharded sampling, 1,048,576-token context
# (FP8 KV + FP8 sparse indexer cache), CPU-pinned NUMA placement for Engram
# host tables. Tested toggles: ENABLE_EPLB (default 0; EPLB regressed
# throughput and KV pool in v14), ENABLE_BATCH_SHARDED_SAMPLING (default 1).
set -euo pipefail

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-INFO}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-1}"
export VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC="${VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC:-0}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
# Do not set OMP_NUM_THREADS: vLLM sizes its own load-time threads and drops
# Torch to 1 intra-op thread for serving.

MODEL="${MODEL:-/opt/models/deepseek-v4.1-flash-1214-uncensored}"
PORT="${PORT:-8000}"
TP="${TP:-8}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-256}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-16384}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.93}"
MOE_BACKEND="${MOE_BACKEND:-flashinfer_cutlass}"
BLOCK_SIZE="${BLOCK_SIZE:-64}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8}"
ATTENTION_CONFIG="${ATTENTION_CONFIG:-}"
if [[ -z "$ATTENTION_CONFIG" ]]; then ATTENTION_CONFIG='{"indexer_kv_dtype":"fp8"}'; fi
SPEC_CONFIG="${SPEC_CONFIG:-}"
if [[ -z "$SPEC_CONFIG" ]]; then SPEC_CONFIG='{"method":"dspark","num_speculative_tokens":5,"num_speculative_tokens_per_batch_size":[[1,4,5],[5,16,2],[17,1024,3]],"draft_sample_method":"probabilistic","rejection_sample_method":"block","draft_lm_head_quantization":"fp8"}'; fi
COMPILATION_CONFIG="${COMPILATION_CONFIG:-}"
if [[ -z "$COMPILATION_CONFIG" ]]; then COMPILATION_CONFIG='{"max_prefill_cudagraph_capture_tokens":8192,"max_decode_cudagraph_capture_requests":256}'; fi
ADDITIONAL_CONFIG="${ADDITIONAL_CONFIG:-}"
if [[ -z "$ADDITIONAL_CONFIG" ]]; then ADDITIONAL_CONFIG='{"decode_backend":"auto"}'; fi
ENABLE_EP="${ENABLE_EP:-1}"
# Explicit NUMA nodes per visible GPU (GPU0-3 -> node 0, GPU4-7 -> node 1).
# In this container set_mempolicy is blocked, so vLLM's probe falls back to
# CPU-only numactl --cpunodebind; first-touch then allocates each worker's
# Engram pinned host tables on its GPU's local NUMA node.
NUMA_BIND_NODES="${NUMA_BIND_NODES:-0 0 0 0 1 1 1 1}"
ENABLE_BATCH_SHARDED_SAMPLING="${ENABLE_BATCH_SHARDED_SAMPLING:-1}"
EXPERT_PLACEMENT_STRATEGY="${EXPERT_PLACEMENT_STRATEGY:-}"
ALL2ALL_BACKEND="${ALL2ALL_BACKEND:-}"
ENGRAM_CONFIG="${ENGRAM_CONFIG:-}"
LINEAR_BACKEND="${LINEAR_BACKEND:-}"
ENABLE_DBO="${ENABLE_DBO:-0}"
DBO_DECODE_THRESHOLD="${DBO_DECODE_THRESHOLD:-}"
DBO_PREFILL_THRESHOLD="${DBO_PREFILL_THRESHOLD:-}"
DBO_SCHEDULE="${DBO_SCHEDULE:-}"
ASYNC_SCHEDULING_DEPTH="${ASYNC_SCHEDULING_DEPTH:-}"
ENABLE_EPLB="${ENABLE_EPLB:-0}"
EPLB_CONFIG="${EPLB_CONFIG:-}"
# OpenAI-compatible bearer token required on every /v1 request.
# Never hardcode a real key in the repo: use env API_KEY or
# /opt/deepseek/api_key.txt (chmod 600).
API_KEY="${API_KEY:-}"
if [[ -z "$API_KEY" && -s /opt/deepseek/api_key.txt ]]; then
  API_KEY="$(tr -d '\r\n' < /opt/deepseek/api_key.txt)"
fi
if [[ -z "$API_KEY" ]]; then
  echo "WARNING: API_KEY not set (env or /opt/deepseek/api_key.txt); starting without auth" >&2
fi
# Long-prefill chunk cap. Default 0 (disabled): with a nonzero cap vLLM admits
# every queued long prompt in parallel and splits the 16k token budget across
# them, which made bursts of cold 500k-1M prompts finish together minutes later
# (clients timed out, runs: 8/waiting: 0). Default FCFS chunking (one prefill
# gets the full 16k/step) returns the first request fastest while decode rows
# in the running batch are still scheduled first. Left as an optional toggle.
LONG_PREFILL_TOKEN_THRESHOLD="${LONG_PREFILL_TOKEN_THRESHOLD:-0}"
LONG_PREFILL_TOKEN_THRESHOLD_ADAPTIVE="${LONG_PREFILL_TOKEN_THRESHOLD_ADAPTIVE:-0}"

EXTRA_ARGS=()
if [[ "$ENABLE_EP" == "1" ]]; then
  EXTRA_ARGS+=(--enable-expert-parallel)
fi
if [[ -n "$SPEC_CONFIG" && "$SPEC_CONFIG" != "none" ]]; then
  EXTRA_ARGS+=(--speculative-config "$SPEC_CONFIG")
fi
if [[ -n "$NUMA_BIND_NODES" && "$NUMA_BIND_NODES" != "none" ]]; then
  read -r -a _numa_nodes <<< "$NUMA_BIND_NODES"
  EXTRA_ARGS+=(--numa-bind-nodes "${_numa_nodes[@]}")
fi
if [[ "$ENABLE_BATCH_SHARDED_SAMPLING" == "1" ]]; then
  EXTRA_ARGS+=(--enable-batch-sharded-sampling)
fi
if [[ -n "$EXPERT_PLACEMENT_STRATEGY" ]]; then
  EXTRA_ARGS+=(--expert-placement-strategy "$EXPERT_PLACEMENT_STRATEGY")
fi
if [[ -n "$ALL2ALL_BACKEND" ]]; then
  EXTRA_ARGS+=(--all2all-backend "$ALL2ALL_BACKEND")
fi
if [[ -n "$ENGRAM_CONFIG" ]]; then
  EXTRA_ARGS+=(--engram-config "$ENGRAM_CONFIG")
fi
if [[ -n "$LINEAR_BACKEND" ]]; then
  EXTRA_ARGS+=(--linear-backend "$LINEAR_BACKEND")
fi
if [[ "$ENABLE_DBO" == "1" ]]; then
  EXTRA_ARGS+=(--enable-dbo)
fi
if [[ -n "$DBO_DECODE_THRESHOLD" ]]; then
  EXTRA_ARGS+=(--dbo-decode-token-threshold "$DBO_DECODE_THRESHOLD")
fi
if [[ -n "$DBO_PREFILL_THRESHOLD" ]]; then
  EXTRA_ARGS+=(--dbo-prefill-token-threshold "$DBO_PREFILL_THRESHOLD")
fi
if [[ -n "$DBO_SCHEDULE" ]]; then
  EXTRA_ARGS+=(--dbo-schedule "$DBO_SCHEDULE")
fi
if [[ -n "$ASYNC_SCHEDULING_DEPTH" ]]; then
  EXTRA_ARGS+=(--async-scheduling-depth "$ASYNC_SCHEDULING_DEPTH")
fi
if [[ "$ENABLE_EPLB" == "1" ]]; then
  EXTRA_ARGS+=(--enable-eplb)
fi
if [[ -n "$EPLB_CONFIG" ]]; then
  EXTRA_ARGS+=(--eplb-config "$EPLB_CONFIG")
fi
if [[ -n "$API_KEY" ]]; then
  EXTRA_ARGS+=(--api-key "$API_KEY")
fi
if [[ -n "$LONG_PREFILL_TOKEN_THRESHOLD" && "$LONG_PREFILL_TOKEN_THRESHOLD" != "0" ]]; then
  EXTRA_ARGS+=(--long-prefill-token-threshold "$LONG_PREFILL_TOKEN_THRESHOLD")
fi
if [[ "$LONG_PREFILL_TOKEN_THRESHOLD_ADAPTIVE" == "1" ]]; then
  EXTRA_ARGS+=(--long-prefill-token-threshold-adaptive)
fi

exec vllm serve "$MODEL" \
  --served-model-name deepseek-v4.1-flash-1214-uncensored deepseek-v4.1-flash deepseek \
  --host 0.0.0.0 --port "$PORT" \
  --tensor-parallel-size "$TP" \
  --block-size "$BLOCK_SIZE" \
  --kv-cache-dtype "$KV_CACHE_DTYPE" \
  --attention-config "$ATTENTION_CONFIG" \
  --gpu-memory-utilization "$GPU_MEM_UTIL" \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
  --enable-prefix-caching \
  --moe-backend "$MOE_BACKEND" \
  "${EXTRA_ARGS[@]}" \
  --compilation-config "$COMPILATION_CONFIG" \
  --additional-config "$ADDITIONAL_CONFIG" \
  --enable-auto-tool-choice \
  --reasoning-parser deepseek_v41 \
  --tool-call-parser deepseek_v41 \
  --limit-mm-per-prompt '{"image": 2}' \
  --disable-log-requests
