# KTA AI — Yapay Zekâ Sohbet Uygulaması (AWS EC2 + Docker + Streamlit + QLoRA + RAG)

**Türk Hava Kurumu Üniversitesi — YZO 205 Operasyonel Yapay Zekâ** dönem sonu uygulama projesi kapsamında geliştirilen, **QLoRA ile Türkçe ince ayar yapılmış `Qwen3-4B-Instruct` (GGUF Q4_K_M)** modeli, **canlı çoklu RAG** motoru ve **Streamlit** arayüzü tabanlı, **sesli soru (STT)** ve **sesli yanıt (TTS)** özellikli yapay zekâ sohbet uygulaması.

- **Hugging Face Modeli:** https://huggingface.co/krmtaa1/kta-qwen3-4b-gguf
- **Docker Hub (LLM Servisi):** https://hub.docker.com/r/krmtaa1/kta-ai-llm (`krmtaa1/kta-ai-llm:v2`)
- **Docker Hub (Streamlit Arayüzü):** https://hub.docker.com/r/krmtaa1/kta-ai-ui (`krmtaa1/kta-ai-ui:v2`)

## Mimari

```text
Tarayıcı (http://<EC2_PUBLIC_IP>)
        │  Port 80 (HTTP + WebSocket)
        ▼
Apache Reverse Proxy (ProxyPass + /_stcore/stream WebSocket)
        │
        ▼
[Konteyner 1: kta-ui]  (krmtaa1/kta-ai-ui:v2, 127.0.0.1:8501)
  • Altın temalı Streamlit arayüzü (Koyu / Aydınlık Mod + KTA Altın Logo Avatar)
  • Kalıcı Çoklu Sohbet Geçmişi (kta_history.py + Docker Volume: kta-chat-history)
  • Hibrit BM25 + Re-Ranker Canlı Çoklu RAG (kta_rag.py): Geniş kaynak tarama,
    BM25 yeniden sıralama, satır içi [Kaynak N] atıfı, Temperature=0.05 doğruluk modu,
    Wikipedia, Google News RSS, DuckDuckGo, Open-Meteo Hava, Canlı TSİ Saat, Döviz & PDF
  • Bonus STT: SpeechRecognition + offline faster-whisper (tiny int8)
  • Bonus TTS: gTTS (Türkçe & İngilizce)
        │  Docker Ağı (kta-net) -> http://kta-llm:8080/v1
        ▼
[Konteyner 2: kta-llm] (krmtaa1/kta-ai-llm:v2)
  • Resmi llama.cpp server (OpenAI uyumlu /v1/chat/completions API + KV Cache)
  • Model: krmtaa1/kta-qwen3-4b-gguf (Qwen3-4B-Instruct QLoRA Fine-Tune, Q4_K_M)
```

## Proje Dizin Yapısı

```text
kta-ai/
├── kta-llm/      # llama-server tabanlı LLM API konteyneri ve Hugging Face model indirici
├── kta-ui/       # Streamlit web arayüzü, kta_rag.py çoklu RAG motoru ve STT/TTS
└── fine-tune/    # Qwen3-4B-Instruct-2507 QLoRA eğitim, merge ve Hugging Face yükleme betikleri
```

## AWS EC2 (`m7i-flex.large`) Kurulum Komutları

```bash
docker network create kta-net

docker run -d --name kta-llm \
  --network kta-net \
  --restart unless-stopped \
  -e LLM_CTX=4096 \
  -e LLM_THREADS=2 \
  -e LLM_BATCH_THREADS=2 \
  krmtaa1/kta-ai-llm:v2

docker run -d --name kta-ui \
  --network kta-net \
  --restart unless-stopped \
  -v kta-chat-history:/srv/kta-ui/history \
  -p 127.0.0.1:8501:8501 \
  -e LLM_BASE_URL=http://kta-llm:8080/v1 \
  -e LLM_HEALTH_URL=http://kta-llm:8080/health \
  krmtaa1/kta-ai-ui:v2
```
