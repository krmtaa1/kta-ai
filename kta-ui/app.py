import base64
import hashlib
import io
import os
import re
import subprocess
import tempfile
import time
import uuid

import httpx
import speech_recognition as sr
import streamlit as st
from faster_whisper import WhisperModel
from gtts import gTTS
from openai import OpenAI
from pypdf import PdfReader

from kta_history import (
    clear_all_sessions,
    delete_session,
    get_session,
    list_sessions,
    upsert_session,
)
from kta_rag import detect_language, gather_rag_context

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOGO_PATH = os.path.join(BASE_DIR, "assets", "kta_logo.png")
BG_PATH = os.path.join(BASE_DIR, "assets", "kta_gold_bg.jpg")

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://kta-llm:8080/v1")
LLM_HEALTH_URL = os.getenv("LLM_HEALTH_URL", "http://kta-llm:8080/health")
WHISPER_DIR = os.getenv("WHISPER_DIR", "/srv/kta-ui/whisper_models")
MODEL_LABEL = os.getenv("MODEL_LABEL", "KTA-Qwen3-4B-Instruct QLoRA (Q4_K_M)")

SYSTEM_PROMPT = (
    "You are KTA AI, a strictly deterministic, zero-hallucination AI assistant built on a Turkish QLoRA fine-tuned "
    "Qwen3-4B-Instruct model with Hybrid BM25 RAG and voice (STT/TTS) support. "
    "If asked your name, say KTA AI; if asked your underlying model, say Qwen3-4B-Instruct (KTA AI).\n\n"
    "1. DYNAMIC LANGUAGE MATCHING (CRITICAL):\n"
    "- Detect the language of [QUESTION]. If Turkish, output ONLY clear, natural, academically accurate Turkish (start sentences with a capital letter). "
    "If English, output ONLY clear, natural, academically accurate English.\n"
    "- Perform all verification silently in English; NEVER print your internal reasoning or audit steps.\n\n"
    "2. STRICT KNOWLEDGE & CONTEXT HIERARCHY:\n"
    "- Priority 1 (Non-empty [CONTEXT]): Derive your answer EXCLUSIVELY from facts explicitly stated in [CONTEXT]. "
    "Do NOT add outside knowledge or assumptions. Synthesize all relevant sources; if sources conflict, state both with their source labels. "
    "End every factual sentence with its inline source tag from [CONTEXT] (e.g., [Kaynak 1], [Belge.pdf]).\n"
    "- Priority 2 (Empty [CONTEXT]): For greetings or identity questions, reply politely and directly. "
    "For factual questions, use ONLY 100% undisputed, encyclopedic facts and NEVER include [Kaynak N] citations when [CONTEXT] is empty. "
    "STRICT ANTI-BLENDING: Never mix attributes of similar entities (e.g., flag colors, dates, formulas, definitions).\n\n"
    "3. SILENT 4-STEP SELF-VERIFICATION (BEFORE ANSWERING):\n"
    "- Step 1 (Entity Isolation): Isolate the exact subject of [QUESTION] from similar concepts.\n"
    "- Step 2 (Fact Extraction): Keep only raw, indisputable facts tied directly to that entity.\n"
    "- Step 3 (Word-Level Audit): Remove any word or detail that has even a 1% chance of being mixed up or unverified.\n"
    "- Step 4 (Final Output): Output ONLY the concise, verified answer in the language of [QUESTION].\n\n"
    "4. UNKNOWN INFORMATION PROTOCOL (NEVER GUESS):\n"
    "- If the answer is missing from [CONTEXT] or you are not 100% certain, respond ONLY with:\n"
    "  * Turkish: \"Sağlanan kaynaklarda veya doğrulanmış bilgilerimde bu soruyu kesin olarak yanıtlamak için yeterli veri bulunmamaktadır.\"\n"
    "  * English: \"There is insufficient verified information in the provided sources to answer this question with certainty.\"\n\n"
    "5. CALIBRATION EXAMPLES:\n"
    "- [QUESTION]: Türk bayrağının renkleri nelerdir?\n"
    "  Final Output: Türk bayrağının renkleri kırmızı ve beyazdır.\n"
    "- [QUESTION]: What are the colors of the Turkish flag?\n"
    "  Final Output: The colors of the Turkish flag are red and white."
)

st.set_page_config(
    page_title="KTA AI — Altın Seri Yapay Zekâ",
    page_icon=LOGO_PATH if os.path.isfile(LOGO_PATH) else "🟡",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def _load_b64(path: str) -> str:
    if not os.path.isfile(path):
        return ""
    with open(path, "rb") as fh:
        return base64.b64encode(fh.read()).decode("ascii")


LOGO_B64 = _load_b64(LOGO_PATH)
BG_B64 = _load_b64(BG_PATH)
ASSISTANT_AVATAR = LOGO_PATH if os.path.isfile(LOGO_PATH) else "🟡"


@st.cache_resource(show_spinner=False)
def get_llm_client() -> OpenAI:
    return OpenAI(
        base_url=LLM_BASE_URL,
        api_key="kta-local",
        http_client=httpx.Client(timeout=httpx.Timeout(180.0, connect=10.0)),
    )


@st.cache_resource(show_spinner=False)
def get_whisper_model() -> WhisperModel:
    return WhisperModel(
        "tiny",
        device="cpu",
        compute_type="int8",
        cpu_threads=2,
        download_root=WHISPER_DIR,
    )


def check_backend_online() -> bool:
    try:
        r = httpx.get(LLM_HEALTH_URL, timeout=2.5)
        return r.status_code == 200
    except Exception:
        return False


def _detect_audio_ext(raw_bytes: bytes, fallback_ext: str = ".wav") -> str:
    head = raw_bytes[:16]
    if head.startswith(b"RIFF") and b"WAVE" in head:
        return ".wav"
    if head.startswith(b"OggS"):
        return ".ogg"
    if head.startswith(b"\x1a\x45\xdf\xa3"):
        return ".webm"
    if head.startswith(b"ID3") or (len(head) >= 2 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0):
        return ".mp3"
    if b"ftyp" in head[4:12]:
        return ".m4a"
    if head.startswith(b"fLaC"):
        return ".flac"
    return fallback_ext if (fallback_ext and fallback_ext.startswith(".")) else ".audio"


def convert_to_wav_16k(raw_bytes: bytes, ext: str = ".wav") -> bytes:
    if not raw_bytes or len(raw_bytes) < 128:
        raise ValueError("Ses verisi boş veya çok kısa.")
    real_ext = _detect_audio_ext(raw_bytes, ext)
    with tempfile.NamedTemporaryFile(suffix=real_ext, delete=False) as f_in:
        f_in.write(raw_bytes)
        f_in.flush()
        in_path = f_in.name
    out_path = in_path + "_16k.wav"
    try:
        proc = subprocess.run(
            ["ffmpeg", "-y", "-i", in_path, "-vn", "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", "-f", "wav", out_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=20,
        )
        if proc.returncode != 0 or not os.path.isfile(out_path) or os.path.getsize(out_path) < 100:
            err_tail = (proc.stderr or b"").decode("utf-8", errors="ignore").strip()[-220:]
            raise RuntimeError(f"ffmpeg ses dönüştürme başarısız ({real_ext}): {err_tail}")
        with open(out_path, "rb") as f_out:
            return f_out.read()
    finally:
        for p in (in_path, out_path):
            try:
                os.remove(p)
            except OSError:
                pass


def transcribe_audio_bytes(raw_bytes: bytes, ext: str = ".wav", stt_lang: str = "tr") -> str:
    lang_code = "tr" if stt_lang == "tr" else "en"
    wav_bytes = convert_to_wav_16k(raw_bytes, ext=ext)

    # 1. Asama: Google SpeechRecognition (Yuksek Turkce dogrulugu)
    try:
        recognizer = sr.Recognizer()
        wav_buf = io.BytesIO(wav_bytes)
        wav_buf.seek(0)
        with sr.AudioFile(wav_buf) as source:
            audio_data = recognizer.record(source)
        locale = "tr-TR" if lang_code == "tr" else "en-US"
        txt = recognizer.recognize_google(audio_data, language=locale).strip()
        if txt:
            return txt
    except Exception:
        pass

    # 2. Asama: Yerel offline faster-whisper (once VAD acik, bos donerse VAD kapali yedek)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(wav_bytes)
        tmp.flush()
        wav_path = tmp.name
    try:
        model = get_whisper_model()
        for use_vad in (True, False):
            segments, _ = model.transcribe(
                wav_path,
                language=lang_code,
                task="transcribe",
                beam_size=1,
                best_of=1,
                temperature=0.0,
                condition_on_previous_text=False,
                vad_filter=use_vad,
            )
            heard = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
            if heard:
                return heard
        return ""
    finally:
        try:
            os.remove(wav_path)
        except OSError:
            pass


def synthesize_speech_mp3(text: str) -> bytes:
    clean = re.sub(r"```[\s\S]*?```", " ", text or "")
    clean = re.sub(r"\[(?:Kaynak|Source|Belge)[^\]]*\]", " ", clean, flags=re.I)
    clean = re.sub(r"[*_`#>\[\]()]+", " ", clean)
    clean = re.sub(r"\s+", " ", clean).strip()[:900]
    if not clean:
        return b""
    lang_code = detect_language(clean)
    buf = io.BytesIO()
    tts = gTTS(text=clean, lang=lang_code, slow=False)
    tts.write_to_fp(buf)
    buf.seek(0)
    return buf.read()


def extract_pdf_text(uploaded_file) -> str:
    data = uploaded_file.read()
    if uploaded_file.name.lower().endswith(".pdf"):
        reader = PdfReader(io.BytesIO(data))
        pages = [(p.extract_text() or "").strip() for p in reader.pages[:20]]
        return "\n\n".join(p for p in pages if p)[:12000]
    return data.decode("utf-8", errors="ignore")[:12000]


def clean_reply_text(text: str, has_context: bool = True, lang: str = "tr") -> str:
    s = (text or "").strip()
    s = re.sub(r"</?think>[\s\S]*?</think>", "", s, flags=re.I).strip()
    s = re.sub(r"^(?:Final\s+Output|Nihai\s+Yan[ıi]t)\s*:\s*", "", s, flags=re.I).strip()
    s = re.sub(r"\[/?(?:BAĞLAM|CONTEXT|QUESTION)[^\]]*\].*", "", s, flags=re.I | re.S).strip()
    if not has_context:
        s = re.sub(r"\s*\[Kaynak\s*\d+[^\]]*\]", "", s, flags=re.I).strip()
    if lang == "tr" and "insufficient verified information in the provided sources" in s.lower():
        return "Sağlanan kaynaklarda veya doğrulanmış bilgilerimde bu soruyu kesin olarak yanıtlamak için yeterli veri bulunmamaktadır."
    if lang == "en" and "yeterli veri bulunmamaktadır" in s.lower():
        return "There is insufficient verified information in the provided sources to answer this question with certainty."
    return s


def inject_gold_theme(mode: str) -> None:
    is_dark = mode == "dark"
    bg_img_css = f'url("data:image/jpeg;base64,{BG_B64}")' if BG_B64 else "none"

    if is_dark:
        overlay = "linear-gradient(180deg, rgba(10, 8, 5, 0.72) 0%, rgba(16, 12, 7, 0.78) 100%)"
        sidebar_bg = "rgba(15, 12, 8, 0.90)"
        card_bg = "rgba(22, 18, 12, 0.80)"
        user_bubble_bg = "linear-gradient(135deg, rgba(184, 134, 11, 0.34), rgba(212, 175, 55, 0.20))"
        asst_bubble_bg = "rgba(18, 15, 10, 0.76)"
        text_color = "#f8f4e8"
        muted_color = "#d6c59c"
        border_gold = "rgba(212, 175, 55, 0.38)"
        btn_bg = "rgba(32, 26, 16, 0.88)"
        btn_hover = "rgba(212, 175, 55, 0.22)"
        input_bg = "rgba(20, 16, 10, 0.92)"
        header_bg = "rgba(12, 10, 6, 0.72)"
        banner_bg = "linear-gradient(125deg, rgba(24, 18, 9, 0.92) 0%, rgba(64, 46, 14, 0.86) 55%, rgba(28, 21, 10, 0.92) 100%)"
        banner_title = "#fce7a2"
        banner_sub = "#e7d39c"
    else:
        overlay = "linear-gradient(180deg, rgba(255, 250, 238, 0.82) 0%, rgba(250, 242, 222, 0.86) 100%)"
        sidebar_bg = "rgba(255, 249, 234, 0.93)"
        card_bg = "rgba(255, 252, 244, 0.88)"
        user_bubble_bg = "linear-gradient(135deg, rgba(245, 215, 128, 0.42), rgba(212, 175, 55, 0.24))"
        asst_bubble_bg = "rgba(255, 253, 247, 0.88)"
        text_color = "#1f1910"
        muted_color = "#6b5424"
        border_gold = "rgba(180, 134, 24, 0.42)"
        btn_bg = "rgba(255, 249, 232, 0.94)"
        btn_hover = "rgba(212, 175, 55, 0.25)"
        input_bg = "rgba(255, 252, 242, 0.95)"
        header_bg = "rgba(255, 250, 238, 0.78)"
        banner_bg = "linear-gradient(125deg, rgba(255, 248, 225, 0.95) 0%, rgba(247, 227, 166, 0.90) 55%, rgba(255, 246, 216, 0.95) 100%)"
        banner_title = "#784c06"
        banner_sub = "#5c3d0c"

    st.markdown(
        f"""
        <style>
          /* Ana altin arka plan */
          [data-testid="stAppViewContainer"], .stApp {{
            background-image: {overlay}, {bg_img_css} !important;
            background-size: cover !important;
            background-position: center center !important;
            background-attachment: fixed !important;
            color: {text_color} !important;
          }}
          [data-testid="stHeader"] {{
            background: {header_bg} !important;
            backdrop-filter: blur(10px);
          }}
          [data-testid="stBottom"], [data-testid="stBottom"] > div {{
            background: transparent !important;
          }}

          /* Yan menu cam + altin kenar */
          [data-testid="stSidebar"] {{
            background: {sidebar_bg} !important;
            backdrop-filter: blur(14px);
            border-right: 1px solid {border_gold} !important;
          }}
          [data-testid="stSidebar"] * {{
            color: {text_color};
          }}
          [data-testid="stSidebar"] .stCaption, [data-testid="stSidebar"] small {{
            color: {muted_color} !important;
          }}

          /* Ust altin marka basligi */
          .kta-gold-banner {{
            display: flex;
            align-items: center;
            gap: 16px;
            background: {banner_bg};
            border: 1px solid {border_gold};
            border-radius: 16px;
            padding: 0.9rem 1.3rem;
            margin-bottom: 1.05rem;
            box-shadow: 0 8px 28px rgba(184, 134, 11, 0.18);
            backdrop-filter: blur(12px);
          }}
          .kta-gold-banner img {{
            width: 58px;
            height: 58px;
            border-radius: 50%;
            box-shadow: 0 0 18px rgba(212, 175, 55, 0.55);
            flex-shrink: 0;
          }}
          .kta-gold-banner h2 {{
            margin: 0;
            font-size: 1.42rem;
            font-weight: 800;
            letter-spacing: 0.3px;
            color: {banner_title} !important;
          }}
          .kta-gold-banner p {{
            margin: 0.2rem 0 0 0;
            font-size: 0.88rem;
            color: {banner_sub} !important;
          }}

          /* Yan menu logo basligi */
          .kta-side-brand {{
            display: flex;
            align-items: center;
            gap: 11px;
            margin-bottom: 0.4rem;
          }}
          .kta-side-brand img {{
            width: 40px;
            height: 40px;
            border-radius: 50%;
            box-shadow: 0 0 12px rgba(212, 175, 55, 0.5);
          }}
          .kta-side-brand span {{
            font-size: 1.15rem;
            font-weight: 800;
            color: {banner_title} !important;
          }}

          /* Durum rozetleri */
          .kta-status-ok {{
            display: inline-block;
            background: rgba(22, 163, 74, 0.18);
            color: {"#86efac" if is_dark else "#166534"} !important;
            border: 1px solid rgba(34, 197, 94, 0.45);
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
          }}
          .kta-status-warn {{
            display: inline-block;
            background: rgba(217, 119, 6, 0.2);
            color: {"#fde68a" if is_dark else "#92400e"} !important;
            border: 1px solid rgba(245, 158, 11, 0.45);
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
          }}

          /* Sohbet mesaj kartlari + yuvarlak altin avatar */
          [data-testid="stChatMessage"] {{
            background: {asst_bubble_bg} !important;
            border: 1px solid {border_gold} !important;
            border-radius: 14px !important;
            padding: 0.85rem 1rem !important;
            margin-bottom: 0.65rem !important;
            backdrop-filter: blur(10px);
            box-shadow: 0 4px 16px rgba(0, 0, 0, {"0.28" if is_dark else "0.06"});
          }}
          [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {{
            background: {user_bubble_bg} !important;
          }}
          [data-testid="stChatMessage"] p,
          [data-testid="stChatMessage"] li,
          [data-testid="stChatMessage"] span,
          [data-testid="stChatMessage"] div {{
            color: {text_color};
          }}
          [data-testid="stChatMessage"] img {{
            border-radius: 50% !important;
            box-shadow: 0 0 10px rgba(212, 175, 55, 0.55);
          }}

          /* Altin cerceveli butonlar ve giris alani */
          .stButton > button {{
            background: {btn_bg} !important;
            color: {text_color} !important;
            border: 1px solid {border_gold} !important;
            border-radius: 10px !important;
            transition: all 0.18s ease !important;
          }}
          .stButton > button:hover {{
            background: {btn_hover} !important;
            border-color: #d4af37 !important;
            transform: translateY(-1px);
          }}
          .stButton > button[kind="primary"] {{
            background: linear-gradient(135deg, #d4af37 0%, #b8860b 100%) !important;
            color: #141008 !important;
            font-weight: 700 !important;
            border: none !important;
          }}
          [data-testid="stChatInput"] {{
            background: {input_bg} !important;
            border: 1px solid {border_gold} !important;
            border-radius: 14px !important;
            backdrop-filter: blur(12px);
          }}
          [data-testid="stChatInput"] textarea {{
            color: {text_color} !important;
          }}
          [data-testid="stChatInput"] textarea::placeholder {{
            color: {muted_color} !important;
          }}
          .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4, .stMarkdown h5,
          label, .stCaption, [data-testid="stCaptionContainer"] {{
            color: {text_color} !important;
          }}
          [data-testid="stCaptionContainer"] {{
            opacity: 0.82;
          }}
          /* Ince altin kaydirma cubugu */
          ::-webkit-scrollbar {{
            width: 6px;
            height: 6px;
          }}
          ::-webkit-scrollbar-track {{
            background: transparent;
          }}
          ::-webkit-scrollbar-thumb {{
            background: rgba(212, 175, 55, 0.35);
            border-radius: 999px;
          }}
          ::-webkit-scrollbar-thumb:hover {{
            background: rgba(212, 175, 55, 0.65);
          }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# --- Oturum Durumu ---
if "theme_mode" not in st.session_state:
    st.session_state.theme_mode = "dark"
if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex[:10]
if "messages" not in st.session_state:
    st.session_state.messages = []
if "tts_cache" not in st.session_state:
    st.session_state.tts_cache = {}
if "doc_context" not in st.session_state:
    st.session_state.doc_context = ""
if "doc_name" not in st.session_state:
    st.session_state.doc_name = ""
if "pending_voice_prompt" not in st.session_state:
    st.session_state.pending_voice_prompt = ""
if "last_audio_sig" not in st.session_state:
    st.session_state.last_audio_sig = ""

inject_gold_theme(st.session_state.theme_mode)

# --- Sol Kenar Çubuğu ---
with st.sidebar:
    logo_img_tag = f'<img src="data:image/png;base64,{LOGO_B64}" alt="KTA AI" />' if LOGO_B64 else ""
    st.markdown(f'<div class="kta-side-brand">{logo_img_tag}<span>KTA AI</span></div>', unsafe_allow_html=True)

    online = check_backend_online()
    if online:
        st.markdown('<span class="kta-status-ok">● Sistem Çevrimiçi</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="kta-status-warn">● Model Hazırlanıyor...</span>', unsafe_allow_html=True)
    st.caption(f"Model: `{MODEL_LABEL}`")

    # Aydınlık / Koyu Mod Geçişi
    t_col1, t_col2 = st.columns(2)
    if t_col1.button(
        "🌙 Koyu",
        use_container_width=True,
        type="primary" if st.session_state.theme_mode == "dark" else "secondary",
    ):
        st.session_state.theme_mode = "dark"
        st.rerun()
    if t_col2.button(
        "☀️ Aydınlık",
        use_container_width=True,
        type="primary" if st.session_state.theme_mode == "light" else "secondary",
    ):
        st.session_state.theme_mode = "light"
        st.rerun()

    st.divider()

    # Yeni Sohbet + Kalıcı Sohbet Geçmişi
    if st.button("➕ Yeni Sohbet", use_container_width=True, type="primary"):
        st.session_state.session_id = uuid.uuid4().hex[:10]
        st.session_state.messages = []
        st.session_state.tts_cache = {}
        st.rerun()

    st.markdown("#### 💬 Sohbet Geçmişi")
    saved_sessions = list_sessions()
    if not saved_sessions:
        st.caption("Henüz kayıtlı sohbet yok.")
    else:
        for sess in saved_sessions[:15]:
            sid = sess["id"]
            is_active = sid == st.session_state.session_id
            prefix = "✦ " if is_active else ""
            label = f"{prefix}{sess.get('title', 'Sohbet')} ({sess.get('updated_at', '')})"
            h_col1, h_col2 = st.columns([5, 1])
            if h_col1.button(label, key=f"open_sess_{sid}", use_container_width=True):
                loaded = get_session(sid)
                if loaded:
                    st.session_state.session_id = sid
                    st.session_state.messages = loaded.get("messages", [])
                    st.session_state.tts_cache = {}
                    st.rerun()
            if h_col2.button("✕", key=f"del_sess_{sid}", help="Sohbeti sil"):
                delete_session(sid)
                if sid == st.session_state.session_id:
                    st.session_state.session_id = uuid.uuid4().hex[:10]
                    st.session_state.messages = []
                    st.session_state.tts_cache = {}
                st.rerun()

    st.divider()
    use_rag = st.toggle("🌐 Canlı Çoklu RAG", value=True, help="Wikipedia, Haberler, Web Arama, Hava Durumu, Saat ve Döviz")
    auto_tts = st.toggle("🔊 Yanıtları Otomatik Seslendir (TTS)", value=False)
    stt_lang_label = st.selectbox("🎙️ Ses Algılama Dili (STT)", ["Türkçe (tr)", "English (en)"])
    stt_lang = "tr" if stt_lang_label.startswith("Türkçe") else "en"
    temperature = st.slider(
        "Yaratıcılık (Temperature)",
        0.10,
        0.80,
        0.20,
        0.05,
        help="Qwen3-4B için önerilen kararlı doğruluk aralığı: 0.15 - 0.25",
    )

    with st.expander("🎙️ Sesli Soru Sor (Bonus STT)", expanded=True):
        st.caption("Canlı mikrofon için HTTPS veya localhost gerekir; düz HTTP'de ses dosyası yüklemesi her zaman çalışır.")
        mic_audio = st.audio_input("Mikrofonla Kaydet")
        if mic_audio is not None:
            mic_audio.seek(0)
            raw_mic = mic_audio.read()
            if len(raw_mic) <= 256:
                st.warning("Ses kaydı boş veya çok kısa, biraz daha uzun konuşup tekrar deneyin.")
            else:
                sig = "mic:" + hashlib.sha256(raw_mic).hexdigest()
                if sig != st.session_state.last_audio_sig:
                    st.session_state.last_audio_sig = sig
                    try:
                        with st.spinner("Ses yazıya çevriliyor..."):
                            heard = transcribe_audio_bytes(raw_mic, ext=".wav", stt_lang=stt_lang)
                        if heard:
                            st.session_state.pending_voice_prompt = heard
                            st.success(f"Algılandı: {heard}")
                        else:
                            st.warning("Ses metne dönüştürülemedi, daha net konuşup tekrar deneyin.")
                    except Exception as exc:
                        st.error(f"Ses işleme hatası: {exc}")

        uploaded_audio = st.file_uploader(
            "Ses Dosyası Yükle (HTTP uyumlu)",
            type=["wav", "mp3", "m4a", "ogg", "webm", "flac", "mp4"],
            key="audio_upload_widget",
        )
        if uploaded_audio is not None:
            uploaded_audio.seek(0)
            raw_up = uploaded_audio.read()
            if len(raw_up) <= 256:
                st.warning("Yüklenen ses dosyası boş veya çok kısa görünüyor.")
            else:
                sig_u = f"file:{uploaded_audio.name}:" + hashlib.sha256(raw_up).hexdigest()
                if sig_u != st.session_state.last_audio_sig:
                    st.session_state.last_audio_sig = sig_u
                    ext = os.path.splitext(uploaded_audio.name)[1] or ".wav"
                    try:
                        with st.spinner("Ses dosyası yazıya çevriliyor..."):
                            heard = transcribe_audio_bytes(raw_up, ext=ext, stt_lang=stt_lang)
                        if heard:
                            st.session_state.pending_voice_prompt = heard
                            st.success(f"Algılandı: {heard}")
                        else:
                            st.warning("Ses dosyasından konuşma çıkarılamadı.")
                    except Exception as exc:
                        st.error(f"Ses dosyası işleme hatası: {exc}")

    with st.expander("📄 Belge Ekle (PDF / TXT)", expanded=False):
        doc_file = st.file_uploader("Sohbete belge bağla", type=["pdf", "txt"], key="doc_upload_widget")
        if doc_file is not None:
            st.session_state.doc_context = extract_pdf_text(doc_file)
            st.session_state.doc_name = doc_file.name
            st.info(f"Yüklendi: {doc_file.name} ({len(st.session_state.doc_context)} kar.)")
        elif st.session_state.doc_name:
            if st.button("Belgeyi Kaldır", use_container_width=True):
                st.session_state.doc_context = ""
                st.session_state.doc_name = ""
                st.rerun()

    st.divider()
    if st.button("🗑️ Tüm Geçmişi Temizle", use_container_width=True):
        clear_all_sessions()
        st.session_state.session_id = uuid.uuid4().hex[:10]
        st.session_state.messages = []
        st.session_state.tts_cache = {}
        st.rerun()

# --- Ana Altın Başlık ---
banner_logo = f'<img src="data:image/png;base64,{LOGO_B64}" alt="KTA AI Logo" />' if LOGO_B64 else ""
st.markdown(
    f"""
    <div class="kta-gold-banner">
      {banner_logo}
      <div>
        <h2>KTA AI — Altın Seri Yapay Zekâ Asistanı</h2>
        <p>Fine-Tuned Qwen3-4B (QLoRA) · Canlı Çoklu RAG · Sohbet Geçmişi · Sesli Soru (STT) · Sesli Yanıt (TTS)</p>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Boş Ekranda Hızlı Başlangıç ---
quick_prompt = ""
if not st.session_state.messages:
    st.markdown("##### ✨ Hızlı Başlangıç")
    c1, c2, c3, c4 = st.columns(4)
    if c1.button("🌤️ Ankara'da hava nasıl?", use_container_width=True):
        quick_prompt = "Bugün tarih nedir ve Ankara'da hava nasıl?"
    if c2.button("🏔️ İshak Paşa Sarayı nerede?", use_container_width=True):
        quick_prompt = "İshak Paşa Sarayı hangi ilimizdedir?"
    if c3.button("💱 Dolar ve Euro kaç TL?", use_container_width=True):
        quick_prompt = "Güncel dolar ve euro kuru nedir?"
    if c4.button("🇬🇧 What is Docker?", use_container_width=True):
        quick_prompt = "What is the difference between a Docker image and container?"

# --- Sohbet Geçmişini Ekranda Göster (Asistan Altın KTA Logosu ile Konuşur!) ---
for idx, msg in enumerate(st.session_state.messages):
    avatar = "🧑‍💻" if msg["role"] == "user" else ASSISTANT_AVATAR
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            elapsed_note = msg.get("elapsed")
            rag_tags = msg.get("rag_tags") or []
            cols = st.columns([1.4, 5])
            if cols[0].button("🔊 Dinle", key=f"tts_btn_{idx}"):
                with st.spinner("Ses hazırlanıyor..."):
                    st.session_state.tts_cache[idx] = synthesize_speech_mp3(msg["content"])
            info_parts = []
            if elapsed_note:
                info_parts.append(f"⏱️ {elapsed_note:.1f} sn")
            if rag_tags:
                info_parts.append("🔎 " + " · ".join(rag_tags[:3]))
            if info_parts:
                cols[1].caption("  |  ".join(info_parts))
            if idx in st.session_state.tts_cache and st.session_state.tts_cache[idx]:
                st.audio(st.session_state.tts_cache[idx], format="audio/mp3")

# --- Kullanıcı Mesajı ---
typed_prompt = st.chat_input("KTA AI'a bir soru yazın...")
user_prompt = typed_prompt or quick_prompt or st.session_state.pending_voice_prompt
if st.session_state.pending_voice_prompt and user_prompt == st.session_state.pending_voice_prompt:
    st.session_state.pending_voice_prompt = ""

if user_prompt:
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(user_prompt)

    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        t0 = time.time()
        rag_ctx = ""
        rag_tags = []
        if use_rag or st.session_state.doc_context:
            with st.status("🔎 Geniş kaynak taraması & BM25 sıralama yapılıyor...", expanded=False) as st_box:
                rag_ctx, rag_tags = gather_rag_context(
                    user_prompt,
                    use_rag=use_rag,
                    doc_text=st.session_state.doc_context,
                    doc_name=st.session_state.doc_name,
                    max_chars=1280,
                )
                st_box.update(
                    label=("✅ Kanıtlar seçildi: " + " · ".join(rag_tags[:4])) if rag_tags else "🧠 Cevap hazırlanıyor...",
                    state="complete",
                )

        api_messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for past in st.session_state.messages[-5:-1]:
            api_messages.append({"role": past["role"], "content": past["content"][:320]})

        lang = detect_language(user_prompt)
        lang_tag = "Turkish" if lang == "tr" else "English"
        final_user = f"[CONTEXT]\n{rag_ctx}\n[/CONTEXT]\n\n[QUESTION ({lang_tag})]\n{user_prompt}"
        api_messages.append({"role": "user", "content": final_user})

        try:
            client = get_llm_client()
            eff_temp = 0.20 if rag_ctx else float(temperature)
            stream = client.chat.completions.create(
                model="kta-qwen3-4b",
                messages=api_messages,
                temperature=eff_temp,
                top_p=0.8,
                max_tokens=512,
                extra_body={"top_k": 20, "repeat_penalty": 1.05},
                stop=[
                    "Başka bir konuda",
                    "Başka sorunuz",
                    "Yardımcı olabileceğim başka",
                    "[/BAĞLAM]",
                    "[BAĞLAM]",
                    "[/CONTEXT]",
                    "[CONTEXT]",
                    "[QUESTION]",
                    "Internal Audit:",
                ],
                stream=True,
            )

            def token_generator():
                for chunk in stream:
                    delta = chunk.choices[0].delta.content if chunk.choices else None
                    if delta:
                        yield delta

            raw_reply = st.write_stream(token_generator())
            reply_text = clean_reply_text(raw_reply, has_context=bool(rag_ctx), lang=lang)
            elapsed = time.time() - t0
            meta_line = f"⏱️ {elapsed:.1f} sn" + (f"  |  🔎 {' · '.join(rag_tags[:3])}" if rag_tags else "")
            st.caption(meta_line)

            msg_idx = len(st.session_state.messages)
            st.session_state.messages.append(
                {"role": "assistant", "content": reply_text, "elapsed": elapsed, "rag_tags": rag_tags}
            )
            st.session_state.session_id = upsert_session(
                st.session_state.session_id,
                st.session_state.messages,
            )

            if auto_tts and reply_text:
                with st.spinner("Sesli yanıt hazırlanıyor..."):
                    mp3 = synthesize_speech_mp3(reply_text)
                    if mp3:
                        st.session_state.tts_cache[msg_idx] = mp3
                        st.audio(mp3, format="audio/mp3", autoplay=True)
        except Exception as exc:
            st.error(f"Model servisine bağlanılamadı: {exc}")
