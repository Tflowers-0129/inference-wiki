#!/bin/bash
set -euo pipefail
out="$1"
mkdir "$out"
out="$(realpath "$out")"
export VLLM_SERVER_DEV_MODE=1 VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 VLLM_HOST_IP=127.0.0.1
vllm serve /models/Qwen3-8B --served-model-name wiki --host 127.0.0.1 --port 18271 \
  --tensor-parallel-size 2 --distributed-executor-backend mp --dtype bfloat16 \
  --seed 42 --enforce-eager --max-model-len 1024 --max-num-batched-tokens 1024 \
  --max-num-seqs 4 --block-size 128 --kv-cache-memory-bytes 536870912 \
  --enable-prefix-caching --enable-prompt-tokens-details --enable-per-request-metrics --no-enable-log-requests \
  --profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$out/profiles\",\"torch_profiler_with_stack\":false}" &
server=$!
trap 'kill -TERM "$server" 2>/dev/null || true; wait "$server" || true' EXIT
for i in $(seq 1 710); do
  if ! kill -0 "$server" 2>/dev/null; then wait "$server"; exit 1; fi
  if curl -fsS --max-time 2 http://127.0.0.1:18271/health >/dev/null 2>&1; then
    python3 client.py "$out"
    exit 0
  fi
  sleep 1
done
exit 2
