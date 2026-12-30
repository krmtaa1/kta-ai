FROM ghcr.io/ggml-org/llama.cpp:server

ENTRYPOINT []
WORKDIR /opt/kta-llm

ARG HF_MODEL_REPO=krmtaa1/kta-qwen3-4b-gguf
ARG HF_MODEL_FILE=kta-qwen3-4b-Q4_K_M.gguf
ENV HF_MODEL_REPO=${HF_MODEL_REPO}
ENV HF_MODEL_FILE=${HF_MODEL_FILE}
ENV MODEL_DIR=/models
ENV LLM_CTX=4096
ENV LLM_THREADS=2
ENV LLM_BATCH_THREADS=2
ENV PYTHONUNBUFFERED=1

RUN echo "precedence ::ffff:0:0/96  100" >> /etc/gai.conf \
    && apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip \
    && rm -rf /var/lib/apt/lists/* \
    && pip3 install --no-cache-dir --break-system-packages huggingface_hub

COPY fetch_model.py ./
RUN python3 fetch_model.py && rm -rf /root/.cache/huggingface

COPY start.sh ./
RUN sed -i 's/\r$//' start.sh && chmod +x start.sh

EXPOSE 8080

CMD ["/opt/kta-llm/start.sh"]
