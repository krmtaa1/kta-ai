#!/bin/sh
set -e

export LD_LIBRARY_PATH="/app:/usr/local/lib:${LD_LIBRARY_PATH:-}"
MODEL_PATH="${MODEL_DIR:-/models}/${HF_MODEL_FILE:-kta-qwen3-4b-Q4_K_M.gguf}"
THREADS="${LLM_THREADS:-2}"
BATCH_THREADS="${LLM_BATCH_THREADS:-2}"
CTX_SIZE="${LLM_CTX:-4096}"

echo "[KTA-AI] llama-server baslatiliyor (model=${MODEL_PATH}, ctx=${CTX_SIZE}, threads=${THREADS}/${BATCH_THREADS})..."
exec /app/llama-server \
  -m "${MODEL_PATH}" \
  --host 0.0.0.0 \
  --port 8080 \
  -c "${CTX_SIZE}" \
  -np 1 \
  -t "${THREADS}" \
  -tb "${BATCH_THREADS}" \
  -b 512 \
  --cache-prompt \
  --no-warmup
