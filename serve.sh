#!/usr/bin/env bash
# Serve an open-weight model locally so no note text leaves your network.
#
#   ./serve.sh                       # Qwen3-8B, one GPU
#   MODEL=m42-health/Llama3-Med42-8B ./serve.sh
#
# Then in another terminal:
#   python 01_extract_prompted.py --notes data/example_notes.csv --limit 5
#
# Stop it with Ctrl-C, or: pkill -f vllm.entrypoints.openai.api_server
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3-8B}"
PORT="${PORT:-8000}"
GPUS="${GPUS:-1}"
MAXLEN="${MAXLEN:-16384}"

echo "serving $MODEL on port $PORT across $GPUS GPU(s)"
exec python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --served-model-name "$MODEL" \
  --tensor-parallel-size "$GPUS" \
  --max-model-len "$MAXLEN" \
  --gpu-memory-utilization 0.90 \
  --port "$PORT"
