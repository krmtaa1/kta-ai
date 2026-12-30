"""KTA AI — Kalici Coklu Sohbet Gecmisi Yoneticisi (JSON tabanli, Docker Volume uyumlu)."""

import json
import os
import threading
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

TRT_TZ = timezone(timedelta(hours=3))
HISTORY_DIR = os.getenv("KTA_HISTORY_DIR", "/srv/kta-ui/history")
HISTORY_FILE = os.path.join(HISTORY_DIR, "kta_sessions.json")
_LOCK = threading.Lock()


def _now_label() -> str:
    return datetime.now(TRT_TZ).strftime("%d.%m %H:%M")


def _load_all() -> List[Dict[str, Any]]:
    os.makedirs(HISTORY_DIR, exist_ok=True)
    if not os.path.isfile(HISTORY_FILE):
        return []
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as fh:
            data = json.load(fh)
            if isinstance(data, list):
                return data
    except Exception:
        pass
    return []


def _save_all(sessions: List[Dict[str, Any]]) -> None:
    os.makedirs(HISTORY_DIR, exist_ok=True)
    tmp = HISTORY_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(sessions[:60], fh, ensure_ascii=False, indent=2)
    os.replace(tmp, HISTORY_FILE)


def list_sessions() -> List[Dict[str, Any]]:
    with _LOCK:
        return _load_all()


def get_session(session_id: str) -> Optional[Dict[str, Any]]:
    with _LOCK:
        for s in _load_all():
            if s.get("id") == session_id:
                return s
    return None


def upsert_session(session_id: str, messages: List[Dict[str, Any]], title: str = "") -> str:
    if not messages:
        return session_id
    sid = session_id or uuid.uuid4().hex[:10]
    if not title:
        first_user = next((m.get("content", "") for m in messages if m.get("role") == "user"), "Yeni Sohbet")
        clean = " ".join(first_user.split())
        title = (clean[:36] + "…") if len(clean) > 36 else (clean or "Yeni Sohbet")

    entry = {
        "id": sid,
        "title": title,
        "updated_at": _now_label(),
        "messages": [
            {
                "role": m.get("role", "user"),
                "content": m.get("content", ""),
                "elapsed": m.get("elapsed"),
                "rag_tags": m.get("rag_tags") or [],
            }
            for m in messages
        ],
    }
    with _LOCK:
        sessions = [s for s in _load_all() if s.get("id") != sid]
        sessions.insert(0, entry)
        _save_all(sessions)
    return sid


def delete_session(session_id: str) -> None:
    with _LOCK:
        sessions = [s for s in _load_all() if s.get("id") != session_id]
        _save_all(sessions)


def clear_all_sessions() -> None:
    with _LOCK:
        _save_all([])
