"""KTA AI — Hibrit BM25 + Re-Ranker Coklu Kaynak Canli RAG ve Arac Motoru."""

import ast
import concurrent.futures
import html
import json
import math
import operator
import os
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple

TRT_TZ = timezone(timedelta(hours=3))
TR_MONTHS = [
    "", "Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran",
    "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık",
]
TR_DAYS = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]
EN_DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

WMO_DESC_TR = {
    0: "Açık", 1: "Az bulutlu", 2: "Parçalı bulutlu", 3: "Kapalı",
    45: "Sisli", 48: "Kırağılı sis", 51: "Hafif çiseleme", 53: "Çiseleme",
    61: "Hafif yağmurlu", 63: "Yağmurlu", 65: "Şiddetli yağmurlu",
    71: "Hafif kar yağışlı", 73: "Kar yağışlı", 75: "Yoğun kar yağışlı",
    80: "Hafif sağanak", 81: "Sağanak yağışlı", 95: "Gök gürültülü fırtına",
}
WMO_DESC_EN = {
    0: "Clear", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Foggy", 51: "Light drizzle", 61: "Light rain", 63: "Rain",
    65: "Heavy rain", 71: "Light snow", 73: "Snow", 80: "Showers", 95: "Thunderstorm",
}

UA = {"User-Agent": "KTA-AI-HybridRAG/3.0 (university-research-project)"}

GREET_ONLY_RE = re.compile(
    r"^\s*(?:merhaba|selam|selamlar|selam[üu]n?\s*aleyk[üu]m|esselam\w*|aleyk[üu]m\s*selam|"
    r"g[üu]nayd[ıi]n|iyi\s+(?:ak[şs]amlar|geceler|g[üu]nler)|nas[ıi]ls[ıi]n(?:[ıi]z)?|naber|"
    r"iyiyim|te[şs]ekk[üu]r(?:ler)?|sa[ğg]\s*ol(?:as[ıi]n)?|eyvallah|tamam|g[öo]r[üu][şs][üu]r[üu]z|"
    r"ad[ıi]n\s+ne(?:dir)?|sen\s+kimsin|hangi\s+model\w*|sende\s+rag\s+var\s+m[ıi]|"
    r"hi|hello|hey|good\s+(?:morning|evening|night)|how\s+are\s+you|thanks|thank\s+you|bye)"
    r"(?:\s+(?:kta\s*ai|dostum|kanka|hocam|arkada[şs][ıi]m|nas[ıi]ls[ıi]n))?[!?.\s]*$",
    re.IGNORECASE,
)

FACT_TRIGGER_RE = re.compile(
    r"\b(nedir|nelerdir|nerede|nerededir|nerde|nerdedir|kimdir|kim|ne\s+zaman|hangi|"
    r"ka[çc]\s*(?:t[ıi]r|metre|km|derece|lira|tl|dolar|euro|y[ıi]l|ya[şs]|n[üu]fus|ki[şs]i|tane)?|"
    r"hakk[ıi]nda|tarihi|ba[şs]kenti|y[üu]ksekli[ğg]i|[öo]zelli[ğg]i|kurucusu|ba[şs]kan[ıi]|"
    r"renk\w*|bayra[ğg]\w*|n[üu]fus\w*|plaka\w*|form[üu]l\w*|y[üu]z[öo]l[çc][üu]m\w*|"
    r"g[üu]ncel|haber\w*|son\s+dakika|fiyat\w*|dolar|euro|alt[ıi]n|bitcoin|deprem|ma[çc]|puan\s+durumu|"
    r"hava\s+(?:durumu|nas[ıi]l)|ya[ğg]mur|kar\s+ya[ğg]|da[ğg][ıi]|ge[çc]idi|t[üu]rbesi|kalesi|saray[ıi]|g[öo]l[üu]|"
    r"what\s+is|what\s+are|where\s+is|who\s+is|when\s+was|how\s+(?:tall|many|much|old)|capital\s+of|colors?\s+of|flag\s+of|latest|news|weather|price)\b",
    re.IGNORECASE,
)

WEATHER_RE = re.compile(
    r"\b(hava\s+durumu|hava\s+nas[ıi]l|ka[çc]\s+derece|ya[ğg]mur\s+ya[ğg]|kar\s+ya[ğg]|weather|temperature|forecast)\b",
    re.IGNORECASE,
)
FX_RE = re.compile(
    r"\b(dolar|usd|euro|eur|sterlin|gbp|d[öo]viz|kur(?:u)?|exchange\s+rate)\b",
    re.IGNORECASE,
)
TIME_DATE_RE = re.compile(
    r"\b(bug[üu]n\s+(?:tarih|ay[ıi]n\s+ka[çc][ıi]|g[üu]nlerden|hangi\s+g[üu]n)|"
    r"tarih\s+(?:ve\s+saat\s+)?(?:ne|nedir|ka[çc])|saat\s+ka[çc]|"
    r"what(?:'s|\s+is)\s+(?:today'?s\s+date|the\s+date|the\s+time)|current\s+(?:date|time))\b",
    re.IGNORECASE,
)

CITY_SUFFIX_EXCEPTIONS = frozenset({"isparta", "niğde", "nigde", "kanada", "florida", "nevada", "malta", "osaka"})
STOPWORDS = frozenset({
    "bir", "ve", "ile", "için", "icin", "olan", "olarak", "daha", "çok", "cok", "gibi", "kadar",
    "nedir", "nelerdir", "nerede", "nerededir", "nerde", "nerdedir", "kimdir", "hangi", "nasil", "nasıl",
    "hakkinda", "hakkında", "söyler", "misin", "mısın", "lütfen", "the", "and", "for", "with", "from",
    "what", "where", "who", "when", "how", "is", "are", "was", "were", "about", "explain",
})
AUTHORITY_HINTS = ("wikipedia", ".gov.tr", ".edu.tr", ".gov", ".edu", "britannica", "aa.com.tr", "trthaber", "bbc.com", "reuters", "mgm.gov.tr", "kulturportali")

SAFE_BIN_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}


def detect_language(text: str) -> str:
    low = (text or "").lower()
    if re.search(r"[çğıöşü]", low):
        return "tr"
    tr_n = len(re.findall(r"\b(nedir|nerede|nerde|nasil|kimdir|merhaba|selam|nasilsin|tesekkur|bugun|saat|tarih|hava|bir|ve|icin|hangi|kac)\b", low))
    en_n = len(re.findall(r"\b(what|where|who|how|why|when|hello|hi|please|thanks|the|is|are|was|were|explain|write|weather|price|today)\b", low))
    return "en" if en_n > tr_n else "tr"


def _norm_tr(s: str) -> str:
    return (
        (s or "")
        .replace("İ", "i").replace("I", "ı").lower()
        .translate(str.maketrans("çğıöşü", "cgiosu"))
    )


def _tokenize_bm25(text: str) -> List[str]:
    raw_toks = re.findall(r"[a-z0-9]{2,}", _norm_tr(text))
    return [t for t in raw_toks if t not in STOPWORDS]


def clean_query_text(raw: str) -> str:
    q = re.sub(
        r"\b(kanka|karde[şs]im|hocam|dostum|abi|acaba|peki|l[üu]tfen|merhaba|selam|selamlar|"
        r"bana\s+s[öo]yler\s+misin|s[öo]yler\s+misin|anlat[ıi]r\s+m[ıi]s[ıi]n|biliyor\s+musun|"
        r"hakk[ıi]nda\s+bilgi\s+ver|sana\s+(?:bir\s+)?soru|please|tell\s+me|can\s+you\s+tell\s+me)\b",
        " ",
        raw or "",
        flags=re.IGNORECASE,
    )
    q = re.sub(r"[?!.,;:\"'()]+", " ", q)
    q = re.sub(r"\s+", " ", q).strip()
    return q if len(q) >= 3 else (raw or "").strip()


def _strip_tr_locative(word: str) -> str:
    w = (word or "").strip()
    if "'" in w or "’" in w:
        return re.split(r"['’]", w, maxsplit=1)[0].strip()
    if w.lower() in CITY_SUFFIX_EXCEPTIONS:
        return w
    m = re.match(r"^([A-Za-zÇĞİÖŞÜçğıöşü]{3,20}?)(?:daki|deki|taki|teki|da|de|ta|te|dan|den)$", w, re.I)
    return m.group(1) if (m and len(m.group(1)) >= 3) else w


def _fetch_live_time(lang: str) -> str:
    now = datetime.now(TRT_TZ)
    if lang == "en":
        return f"Current Turkey Time (TRT): {now.strftime('%H:%M')} — {EN_DAYS[now.weekday()]}, {now.strftime('%B %d, %Y')}."
    return f"Canlı Türkiye Tarih ve Saati (TSİ): {now.day} {TR_MONTHS[now.month]} {now.year} {TR_DAYS[now.weekday()]}, saat {now.strftime('%H:%M')}."


def _fetch_weather(query: str, lang: str) -> Optional[str]:
    city = "Ankara"
    m_tr = re.search(
        r"\b([A-Za-zÇĞİÖŞÜçğıöşü]{3,22}(?:['’][a-zçğıöşü]{1,5})?)\s+(?:bug[üu]n\s+|yar[ıi]n\s+)?(?:hava|ka[çc]\s+derece|ya[ğg]mur|kar\s+ya[ğg])",
        query,
        re.I,
    )
    if m_tr:
        cand = _strip_tr_locative(m_tr.group(1))
        if cand.lower() not in ("bugün", "bugun", "yarın", "yarin", "şu", "an", "şimdi", "peki"):
            city = cand
    else:
        m_en = re.search(r"\b(?:in|for|at)\s+([A-Za-zÇĞİÖŞÜçğıöşü\s]{3,20}?)(?:\?|$|\s+today|\s+now)", query, re.I)
        if m_en:
            city = m_en.group(1).strip()

    try:
        geo_url = "https://geocoding-api.open-meteo.com/v1/search?" + urllib.parse.urlencode(
            {"name": city, "count": 1, "language": lang, "format": "json"}
        )
        geo = json.loads(urllib.request.urlopen(urllib.request.Request(geo_url, headers=UA), timeout=3.0).read().decode("utf-8"))
        if not geo.get("results"):
            return None
        loc = geo["results"][0]
        w_url = "https://api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode({
            "latitude": loc["latitude"],
            "longitude": loc["longitude"],
            "current": "temperature_2m,apparent_temperature,relative_humidity_2m,wind_speed_10m,weather_code",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
            "timezone": "auto",
            "forecast_days": 1,
        })
        w = json.loads(urllib.request.urlopen(urllib.request.Request(w_url, headers=UA), timeout=3.0).read().decode("utf-8"))
        cur = w["current"]
        daily = w["daily"]
        code = int(cur.get("weather_code", 0))
        desc = (WMO_DESC_TR if lang == "tr" else WMO_DESC_EN).get(code, "")
        label = f"{loc['name']}, {loc.get('country', '')}".strip(", ")
        if lang == "en":
            return (
                f"Live Weather ({label}): {desc}, {cur['temperature_2m']}°C "
                f"(feels like {cur['apparent_temperature']}°C), humidity {cur['relative_humidity_2m']}%, "
                f"wind {cur['wind_speed_10m']} km/h. Today: {daily['temperature_2m_min'][0]}°C to {daily['temperature_2m_max'][0]}°C."
            )
        return (
            f"Canlı Hava Durumu ({label}): {desc}, sıcaklık {cur['temperature_2m']}°C "
            f"(hissedilen {cur['apparent_temperature']}°C), nem %{cur['relative_humidity_2m']}, "
            f"rüzgar {cur['wind_speed_10m']} km/s. Bugün en düşük {daily['temperature_2m_min'][0]}°C, en yüksek {daily['temperature_2m_max'][0]}°C."
        )
    except Exception:
        return None


def _fetch_fx(query: str, lang: str) -> Optional[str]:
    try:
        req = urllib.request.Request("https://open.er-api.com/v6/latest/USD", headers=UA)
        data = json.loads(urllib.request.urlopen(req, timeout=3.0).read().decode("utf-8"))
        rates = data.get("rates", {})
        usd = float(rates["TRY"])
        eur = usd / float(rates["EUR"])
        gbp = usd / float(rates["GBP"])
        extra = ""
        m = re.search(r"(\d+(?:[.,]\d+)?)\s*(dolar|usd|euro|eur|sterlin|gbp)", query, re.I)
        if m:
            amt = float(m.group(1).replace(",", "."))
            u = m.group(2).lower()
            rate = usd if u in ("dolar", "usd") else (eur if u in ("euro", "eur") else gbp)
            extra = f" | Hesap: {amt:g} {u.upper()} = {amt * rate:,.2f} TL"
        if lang == "en":
            return f"Live FX Rates: 1 USD = {usd:.2f} TRY | 1 EUR = {eur:.2f} TRY | 1 GBP = {gbp:.2f} TRY{extra}"
        return f"Güncel Döviz Kuru: 1 USD = {usd:.2f} TL | 1 EUR = {eur:.2f} TL | 1 GBP = {gbp:.2f} TL{extra}"
    except Exception:
        return None


def _try_safe_math(query: str) -> Optional[str]:
    q = (query or "").strip()
    if len(q) > 80 or not re.search(r"\d", q):
        return None
    m = re.search(r"([\d\s\+\-\*\/\(\)\.\^x×÷]{3,50})", q)
    if not m:
        return None
    expr = m.group(1).strip().replace("×", "*").replace("÷", "/").replace("^", "**")
    expr = re.sub(r"(?<=\d)\s*x\s*(?=\d)", "*", expr, flags=re.I)
    if not re.search(r"[\+\-\*\/]", expr) or not re.fullmatch(r"[\d\s\+\-\*\/\(\)\.]+", expr):
        return None
    try:
        node = ast.parse(expr, mode="eval").body

        def _eval(n):
            if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
                return n.value
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
                return -_eval(n.operand)
            if isinstance(n, ast.BinOp) and type(n.op) in SAFE_BIN_OPS:
                left, right = _eval(n.left), _eval(n.right)
                if isinstance(n.op, ast.Pow) and abs(right) > 50:
                    raise ValueError("exp too big")
                return SAFE_BIN_OPS[type(n.op)](left, right)
            raise ValueError("unsupported")

        val = _eval(node)
        if isinstance(val, float) and val.is_integer():
            val = int(val)
        elif isinstance(val, float):
            val = round(val, 6)
        return f"Kesin Hesap Sonucu: {expr.strip()} = {val}"
    except Exception:
        return None


def _wiki_search(clean_q: str, lang: str) -> List[Dict[str, str]]:
    """Genis tarama: Wikipedia'dan ilk 4 aday maddeyi ceker."""
    entity = re.sub(
        r"\b(nedir|nelerdir|nerededir|nerede|nerde|kimdir|ne\s+zaman|hangi\s+\w+|ka[çc]\s*\w*|"
        r"hakk[ıi]nda|[öo]zelli[ğg]i|y[üu]ksekli[ğg]i|ba[şs]kenti|what\s+is|where\s+is|who\s+is)\b",
        " ",
        clean_q,
        flags=re.IGNORECASE,
    )
    entity = re.sub(r"\s+", " ", entity).strip()
    if len(entity) < 2:
        return []
    host = "tr.wikipedia.org" if lang == "tr" else "en.wikipedia.org"
    out: List[Dict[str, str]] = []
    try:
        s_url = f"https://{host}/w/api.php?" + urllib.parse.urlencode(
            {"action": "query", "list": "search", "srsearch": entity, "srlimit": 4, "format": "json"}
        )
        data = json.loads(urllib.request.urlopen(urllib.request.Request(s_url, headers=UA), timeout=3.5).read().decode("utf-8"))
        for hit in (data.get("query", {}).get("search") or [])[:4]:
            title = hit.get("title", "")
            if not title:
                continue
            sum_url = f"https://{host}/api/rest_v1/page/summary/" + urllib.parse.quote(title.replace(" ", "_"))
            try:
                sd = json.loads(urllib.request.urlopen(urllib.request.Request(sum_url, headers=UA), timeout=2.5).read().decode("utf-8"))
                ext = (sd.get("extract") or "").strip()
                if len(ext) > 40:
                    out.append({"source": f"Wikipedia ({title})", "domain": host, "text": ext[:300], "prior": 2.2})
            except Exception:
                pass
    except Exception:
        pass
    return out


def _google_news_rss(clean_q: str, lang: str) -> List[Dict[str, str]]:
    """Genis tarama: Google News RSS uzerinden 6 guncel haber ceker (AWS IP engeline takilmaz)."""
    out: List[Dict[str, str]] = []
    try:
        params = {"q": clean_q, "hl": "tr", "gl": "TR", "ceid": "TR:tr"} if lang == "tr" else {"q": clean_q, "hl": "en-US", "gl": "US", "ceid": "US:en"}
        url = "https://news.google.com/rss/search?" + urllib.parse.urlencode(params)
        xml_bytes = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=3.5).read()
        root = ET.fromstring(xml_bytes)
        for item in root.findall(".//item")[:6]:
            title = html.unescape((item.findtext("title") or "").strip())
            pub = (item.findtext("pubDate") or "")[:16]
            src_el = item.find("source")
            src_name = (src_el.text or "Haber").strip() if src_el is not None else "Haber"
            if title:
                out.append({"source": f"Haber - {src_name}", "domain": src_name.lower(), "text": f"{title} ({pub})", "prior": 0.9})
    except Exception:
        pass
    return out


def _web_api_or_ddg(clean_q: str, lang: str) -> List[Dict[str, str]]:
    """Genis tarama: Serper / Tavily / DuckDuckGo uzerinden 6-8 web sonucu ceker."""
    out: List[Dict[str, str]] = []
    serper_key = os.getenv("SERPER_API_KEY", "").strip()
    if serper_key:
        try:
            body = json.dumps({"q": clean_q, "gl": "tr" if lang == "tr" else "us", "hl": lang, "num": 8}).encode("utf-8")
            req = urllib.request.Request(
                "https://google.serper.dev/search",
                data=body,
                headers={"X-API-KEY": serper_key, "Content-Type": "application/json"},
            )
            data = json.loads(urllib.request.urlopen(req, timeout=3.5).read().decode("utf-8"))
            ab = data.get("answerBox") or {}
            if ab.get("answer") or ab.get("snippet"):
                out.append({"source": "Google Özet", "domain": "google.com", "text": str(ab.get("answer") or ab.get("snippet"))[:380], "prior": 2.8})
            for item in (data.get("organic") or [])[:7]:
                snip = (item.get("snippet") or "").strip()
                link = (item.get("link") or "").lower()
                if snip:
                    out.append({"source": item.get("title", "Web")[:55], "domain": link, "text": snip[:230], "prior": 1.6})
            if out:
                return out
        except Exception:
            pass

    tavily_key = os.getenv("TAVILY_API_KEY", "").strip()
    if tavily_key:
        try:
            body = json.dumps({"api_key": tavily_key, "query": clean_q, "search_depth": "basic", "max_results": 7, "include_answer": False}).encode("utf-8")
            req = urllib.request.Request("https://api.tavily.com/search", data=body, headers={"Content-Type": "application/json"})
            data = json.loads(urllib.request.urlopen(req, timeout=3.5).read().decode("utf-8"))
            for item in (data.get("results") or [])[:7]:
                txt = (item.get("content") or "").strip()
                url = (item.get("url") or "").lower()
                if txt:
                    out.append({"source": item.get("title", "Web")[:55], "domain": url, "text": txt[:230], "prior": 1.5})
            if out:
                return out
        except Exception:
            pass

    try:
        from ddgs import DDGS
        region = "tr-tr" if lang == "tr" else "wt-wt"
        with DDGS(timeout=3.5) as ddgs:
            for item in ddgs.text(clean_q, region=region, max_results=8):
                snip = (item.get("body") or "").strip()
                href = (item.get("href") or "").lower()
                if snip:
                    out.append({"source": (item.get("title") or "Web")[:55], "domain": href, "text": snip[:220], "prior": 1.3})
    except Exception:
        pass
    return out


def _hybrid_bm25_rerank(query: str, candidates: List[Dict[str, str]], top_n: int = 6) -> List[Dict[str, str]]:
    """Hibrit BM25 + Tam Ifade + Coklu Anahtar Kelime + Otorite Re-ranker (15+ aday -> en iyi 5-6 kaynak)."""
    if not candidates:
        return []
    q_toks = _tokenize_bm25(query)
    if not q_toks:
        return candidates[:top_n]
    q_phrase = " ".join(q_toks)
    q_set = set(q_toks)
    q_bigrams = [f"{q_toks[i]} {q_toks[i + 1]}" for i in range(len(q_toks) - 1)]

    docs_toks = [_tokenize_bm25(f"{c.get('source', '')} {c.get('text', '')}") for c in candidates]
    N = len(docs_toks)
    avgdl = sum(len(d) for d in docs_toks) / max(1, N)

    # Belge frekanslari (BM25 IDF)
    df: Dict[str, int] = {}
    for toks in docs_toks:
        for t in set(toks):
            df[t] = df.get(t, 0) + 1

    k1, b = 1.4, 0.75
    scored: List[Tuple[float, float, Dict[str, str]]] = []
    for c, d_toks in zip(candidates, docs_toks):
        dl = max(1, len(d_toks))
        tf_map: Dict[str, int] = {}
        for t in d_toks:
            tf_map[t] = tf_map.get(t, 0) + 1

        bm25 = 0.0
        matched_q = 0
        for qt in q_set:
            tf = tf_map.get(qt, 0)
            if tf == 0:
                # Kok/onek eslesmesi (Turkce ekler icin hibrit destek)
                tf = sum(cnt for tok, cnt in tf_map.items() if len(qt) >= 4 and (tok.startswith(qt[:5]) or qt.startswith(tok[:5])))
            if tf > 0:
                matched_q += 1
                n_qi = df.get(qt, 0)
                idf = math.log((N - n_qi + 0.5) / (n_qi + 0.5) + 1.0)
                bm25 += idf * ((tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / max(1.0, avgdl))))

        cov = matched_q / max(1, len(q_set))
        comb_norm = _norm_tr(f"{c.get('source', '')} {c.get('text', '')}")
        phrase_bonus = 3.5 if (len(q_toks) >= 2 and q_phrase in comb_norm) else 0.0
        bigram_bonus = 1.2 * sum(1 for bg in q_bigrams if bg in comb_norm)
        dom_low = (c.get("domain") or "").lower()
        auth_bonus = 1.8 if any(h in dom_low for h in AUTHORITY_HINTS) else 0.0
        prior = float(c.get("prior", 1.0))

        total_score = bm25 + (cov * 5.0) + phrase_bonus + bigram_bonus + auth_bonus + prior
        scored.append((total_score, cov, c))

    scored.sort(key=lambda x: x[0], reverse=True)

    # Sifir eslesmeli tamamen ilgisiz parcalari ele
    if any(cov > 0 for _, cov, _ in scored):
        scored = [item for item in scored if item[1] > 0]

    # Guclu tam eslesme varsa tek kelimelik / zayif ilgisiz adas sonuclari ele
    best_score = scored[0][0] if scored else 0.0
    if len(q_set) >= 2 and any(cov >= 0.99 for _, cov, _ in scored[:4]):
        filtered = [
            item for item in scored
            if item[1] >= 0.99 or (item[1] >= 0.5 and item[0] >= best_score * 0.62)
        ]
        if filtered:
            scored = filtered

    # Tekrar eden metinleri temizleyip en iyi top_n kaynagi sec
    picked: List[Dict[str, str]] = []
    seen_fp = set()
    for _, _, cand in scored:
        fp = _norm_tr(cand.get("text", ""))[:75]
        if fp in seen_fp:
            continue
        seen_fp.add(fp)
        picked.append(cand)
        if len(picked) >= top_n:
            break
    return picked


def _retrieve_doc_chunks_hybrid(doc_text: str, doc_name: str, query: str, max_chars: int = 2100) -> Tuple[str, List[str]]:
    """Belgeyi ortusen parcalara bolup BM25 + anahtar kelime ile en iyi 5-6 parcayi secer."""
    raw_paras = [p.strip() for p in re.split(r"\n{2,}", doc_text or "") if len(p.strip()) > 20]
    chunks_list: List[Dict[str, str]] = []
    if len(raw_paras) >= 3:
        for i, p in enumerate(raw_paras[:40], start=1):
            chunks_list.append({"source": f"{doc_name} (Parça {i})", "domain": "doc", "text": p[:450], "prior": 1.0})
    else:
        txt = (doc_text or "").strip()
        step, size = 360, 440
        for idx, start in enumerate(range(0, min(len(txt), 12000), step), start=1):
            seg = txt[start : start + size].strip()
            if seg:
                chunks_list.append({"source": f"{doc_name} (Parça {idx})", "domain": "doc", "text": seg, "prior": 1.0})

    best = _hybrid_bm25_rerank(query, chunks_list, top_n=5)
    lines: List[str] = []
    used = 0
    for item in best:
        line = f"[{item['source']}]: {item['text']}"
        if used + len(line) > max_chars:
            line = line[: max(120, max_chars - used)].rsplit(" ", 1)[0] + "..."
        lines.append(line)
        used += len(line)
        if used >= max_chars:
            break
    return "\n\n".join(lines), [f"Belge: {doc_name} ({len(lines)} parça)"]


def gather_rag_context(
    query: str,
    use_rag: bool = True,
    doc_text: str = "",
    doc_name: str = "",
    max_chars: int = 1280,
) -> Tuple[str, List[str]]:
    """Genis 12-18 kaynak taramasi + Hibrit BM25 Re-ranker ile numarali [Kaynak N] baglami dondurur."""
    lang = detect_language(query)
    tags: List[str] = []
    blocks: List[str] = []

    if doc_text and doc_text.strip():
        return _retrieve_doc_chunks_hybrid(doc_text, doc_name or "Belge.pdf", query, max_chars=1650)

    if GREET_ONLY_RE.match(query or ""):
        return "", []

    src_idx = 1
    math_res = _try_safe_math(query)
    if math_res:
        blocks.append(f"[Kaynak {src_idx} - Matematik Motoru]: {math_res}")
        src_idx += 1
        tags.append("Matematik Motoru")

    if TIME_DATE_RE.search(query):
        blocks.append(f"[Kaynak {src_idx} - Canlı Saat/Tarih]: {_fetch_live_time(lang)}")
        src_idx += 1
        tags.append("Canlı Saat/Tarih")

    if not use_rag:
        return "\n\n".join(blocks), tags

    live_futures = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        if WEATHER_RE.search(query):
            live_futures["weather"] = pool.submit(_fetch_weather, query, lang)
        if FX_RE.search(query):
            live_futures["fx"] = pool.submit(_fetch_fx, query, lang)

        need_web = (
            bool(FACT_TRIGGER_RE.search(query))
            and not live_futures
            and not math_res
            and not TIME_DATE_RE.search(query)
        )
        if need_web:
            cq = clean_query_text(query)
            live_futures["wiki"] = pool.submit(_wiki_search, cq, lang)
            live_futures["web"] = pool.submit(_web_api_or_ddg, cq, lang)
            live_futures["news"] = pool.submit(_google_news_rss, cq, lang)

        done, _ = concurrent.futures.wait(live_futures.values(), timeout=4.8)

        if "weather" in live_futures and live_futures["weather"] in done:
            try:
                w = live_futures["weather"].result()
                if w:
                    blocks.append(f"[Kaynak {src_idx} - Open-Meteo Canlı Hava]: {w}")
                    src_idx += 1
                    tags.append("Open-Meteo Hava")
            except Exception:
                pass

        if "fx" in live_futures and live_futures["fx"] in done:
            try:
                fx = live_futures["fx"].result()
                if fx:
                    blocks.append(f"[Kaynak {src_idx} - Canlı Döviz API]: {fx}")
                    src_idx += 1
                    tags.append("Canlı Döviz")
            except Exception:
                pass

        if need_web:
            candidates: List[Dict[str, str]] = []
            for key in ("wiki", "web", "news"):
                fut = live_futures.get(key)
                if fut and fut in done:
                    try:
                        candidates.extend(fut.result() or [])
                    except Exception:
                        pass

            # 12-18 adaydan Hibrit BM25 + Re-ranker ile en guclu ilk 5 kaynagi sec
            top_sources = _hybrid_bm25_rerank(clean_query_text(query), candidates, top_n=5)
            used_len = sum(len(b) for b in blocks)
            for item in top_sources:
                if used_len >= max_chars:
                    break
                piece = f"[Kaynak {src_idx} - {item['source']}]: {item['text']}"
                if used_len + len(piece) > max_chars:
                    piece = piece[: max(110, max_chars - used_len)].rsplit(" ", 1)[0] + "..."
                blocks.append(piece)
                used_len += len(piece)
                src_idx += 1
                short_tag = item["source"].split(" - ")[0].split(" (")[0][:22]
                if short_tag not in tags:
                    tags.append(short_tag)

            if top_sources and len(candidates) > len(top_sources):
                tags.append(f"{len(candidates)} tarandı → {len(top_sources)} seçildi")

    return "\n\n".join(blocks), tags
