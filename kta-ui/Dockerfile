FROM python:3.11-slim

WORKDIR /srv/kta-ui

ENV PYTHONUNBUFFERED=1
ENV LLM_BASE_URL=http://kta-llm:8080/v1
ENV LLM_HEALTH_URL=http://kta-llm:8080/health
ENV WHISPER_DIR=/srv/kta-ui/whisper_models
ENV KTA_HISTORY_DIR=/srv/kta-ui/history

RUN echo "precedence ::ffff:0:0/96  100" >> /etc/gai.conf \
    && apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /srv/kta-ui/history

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Bonus STT icin hafif Whisper tiny modelini imaj icine onceden indir (canli demoda bekleme yok)
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('tiny', device='cpu', compute_type='int8', download_root='/srv/kta-ui/whisper_models'); print('KTA STT hazir!')"

COPY .streamlit ./.streamlit
COPY assets ./assets
COPY kta_rag.py kta_history.py app.py ./

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
