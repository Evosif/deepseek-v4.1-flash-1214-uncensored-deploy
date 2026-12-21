#!/usr/bin/env bash
# DeepSeek-V4.1-Flash-1214-Uncensored production launcher
# Tuned for 8x RTX PRO 6000 Blackwell (SM120), TP8 + EP8, DSpark, 1M context.
set -euo pipefail

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-INFO}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC="${VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC:-0}"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-1}"

MODEL="${MODEL:-/opt/models/deepseek-v4.1-flash-1214-uncensored}"
PORT="${PORT:-8000}"
TP="${TP:-8}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-16384}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.93}"
MOE_BACKEND="${MOE_BACKEND:-flashinfer_cutlass}"
BLOCK_SIZE="${BLOCK_SIZE:-64}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8}"
ATTENTION_CONFIG="${ATTENTION_CONFIG:-{\"indexer_kv_dtype\":\"fp8\"\}}"
SPEC_CONFIG="${SPEC_CONFIG:-{\"method\":\"dspark\",\"num_speculative_tokens\":3,\"num_speculative_tokens_per_batch_size\":[[1,4,3],[5,16,2],[17,1024,3]],\"draft_sample_method\":\"probabilistic\",\"rejection_sample_method\":\"block\"\}}"
COMPILATION_CONFIG="${COMPILATION_CONFIG:-{\"max_prefill_cudagraph_capture_tokens\":8192,\"max_decode_cudagraph_capture_requests\":64\}}"
ADDITIONAL_CONFIG="${ADDITIONAL_CONFIG:-{\"decode_backend\":\"auto\"\}}"
EP_FLAG="${EP_FLAG:---enable-expert-parallel}"

EXTRA_ARGS=()
if [[ -n "$SPEC_CONFIG" && "$SPEC_CONFIG" != "none" ]]; then
  EXTRA_ARGS+=(--speculative-config "$SPEC_CONFIG")
fi

exec vllm serve "$MODEL" \
  --served-model-name deepseek-v4.1-flash-1214-uncensored deepseek-v4.1-flash deepseek \
  --host 0.0.0.0 --port "$PORT" \
  --tensor-parallel-size "$TP" \
  $EP_FLAG \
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
