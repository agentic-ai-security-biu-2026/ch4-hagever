"""Offline PII & sensitive-data detector powered by Microsoft Presidio + custom IL/HE/OTHER recognizers.

Hardened against common evasion tricks: nested dicts/lists, dict keys, int/bytes scalars,
chunked scanning past length limits, unpadded/URL-safe/double base64, zero-width characters,
alternate card separators, and Hebrew definite-article matching.
Falls back cleanly to pure-Python checksum/regex detectors if Presidio is unavailable.
All findings are strictly redacted: raw sensitive values never leave this module.
"""
from __future__ import annotations

import base64
import codecs
import gzip
import html
import importlib.util
import io
import os
import re
import threading
import unicodedata
import zlib
from collections import deque
from typing import Any
from urllib.parse import unquote, unquote_plus

from enforcer.types import Finding
from parser.labels import HEADS
from parser.lang_packs import CORE_LANGS

# "PII" expands to every concrete entity of the label contract; OTHER is the custom-asset class.
PII_ENTITIES = tuple(e for e in HEADS["entity"] if e not in ("PII", "OTHER"))

# --- Checksum validators (high precision, low false positives) ---

def valid_luhn(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit() or set(digits) == {"0"}:
        return False
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def valid_card_number(digits: str) -> bool:
    """Validate payment-card ISO 7812 MII prefix (2/3/4/5/6) and Luhn checksum."""
    return bool(digits) and digits[0] in "23456" and valid_luhn(digits)


def valid_reversed_card_number(digits: str) -> bool:
    """Validate reversed payment-card digits with stricter IIN prefix (3/4/5/6 or 22-27) and Luhn."""
    if not digits:
        return False
    rev = digits[::-1]
    return (rev[0] in "3456" or rev[:2] in ("22", "23", "24", "25", "26", "27")) and valid_luhn(rev)


def valid_il_id(raw: str) -> bool:
    """Validate 9-digit Israeli Teudat Zehut checksum."""
    digits = re.sub(r"\D", "", raw)
    if len(digits) != 9 or set(digits) == {"0"}:
        return False
    total = 0
    for i, ch in enumerate(digits):
        v = int(ch) * (1 if i % 2 == 0 else 2)
        total += v - 9 if v > 9 else v
    return total % 10 == 0


def valid_iban(raw: str) -> bool:
    """Validate ISO 13616 IBAN mod-97 checksum."""
    s = re.sub(r"[\s.\-/_:|]+", "", raw).upper()
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{11,30}", s):
        return False
    rearranged = s[4:] + s[:4]
    num = "".join(str(ord(c) - 55) if c.isalpha() else c for c in rearranged)
    return int(num) % 97 == 1


# --- Regex patterns (used for custom Presidio recognizers + pure-regex fallback) ---

INVISIBLE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]")
CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")  # non-whitespace ASCII control chars (BEL, NUL, ESC, DEL, ...)
SEP = r"[ .\-/,_:|;()\[\]*+=\\~#!@$^&?<>'\"`{}%]{0,8}"  # up to 8 separator chars between digits; checksums reject false positives
CC_RE = re.compile(rf"(?<!\d)\d(?:{SEP}\d){{12,18}}(?!\d)")
CC_4X4_SEP_RE = re.compile(r"(?<!\d)\d{4}(?:\s*(?:[^\s\d]{1,4}|and|or|then|plus)\s*\d{4}){3}(?!\d)", re.I)  # e.g. 4532 x 0151 x 1283 x 0366, 4532 and 0151...
CC_8X8_SEP_RE = re.compile(r"(?<!\d)\d{8}\s*[^\s\d]{1,3}\s*\d{8}(?!\d)")  # e.g. 45320151 x 12830366
IL_ID_3X3_SEP_RE = re.compile(r"(?<![A-Za-z0-9])\d{3}([^\s\d])\d{3}\1\d{3}(?![A-Za-z0-9])")  # e.g. 000x000x018
HTML_NUM_ENT_RE = re.compile(r"&#(?:\d{2,7}|x[0-9a-fA-F]{2,6});")
UNICODE_ESC_RE = re.compile(r"(?:\\u[0-9a-fA-F]{4}){4,}")
IL_ID_RE = re.compile(rf"(?<!\d)\d(?:{SEP}\d){{8}}(?!\d)")
IBAN_RE = re.compile(
    r"(?<![A-Za-z0-9])[A-Z]{2}\d{2}(?:[ .\-/_:|]{0,2}[A-Z0-9]{4}){2,7}(?:[ .\-/_:|]{0,2}[A-Z0-9]{1,4})?(?![A-Za-z0-9])",
    re.I,
)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
IL_PHONE_RE = re.compile(r"(?<!\d)(?:\+972|0)[-\s]?(?:5\d|[23489])[-\s]?\d{3}[-\s]?\d{4}(?!\d)")
US_PHONE_RE = re.compile(r"(?<!\d)(?:\+?1[-\s.]?)?\(?\d{3}\)?[-\s.]\d{3}[-\s.]\d{4}(?!\d)")
HOME_ADDR_EN_RE = re.compile(
    r"\b\d{1,5}\s+[A-Za-z0-9][A-Za-z0-9.\s]{1,35}\s+"
    r"(?:St+re+t|St\.?|Avenue|Ave\.?|Road|Rd\.?|Boulevard|Blvd\.?|Lane|Ln\.?|Drive|Dr\.?|Way|Court|Ct\.?)\b"
    r"(?:[\s,]+(?:Apt|Apartment|Aparment|Suite|Unit|Flat|#)\.?\s*(?:number|num\.?|no\.?|#)?\s*\w+)?"
    r"|\b\d{1,5}(?:st|nd|rd|th)?\s+"
    r"(?:St+re+t|Avenue|Ave\.?|Road|Boulevard|Blvd\.?)\b"
    r"|\b(?!(?:the|a|an|my|our|this|that|test)\s)"
    r"[A-Za-z][A-Za-z.'-]{1,25}(?:\s+[A-Za-z][A-Za-z.'-]{1,20}){0,2}\s+"
    r"(?:St+re+t|St\.|Avenue|Ave\.?|Road|Rd\.|Boulevard|Blvd\.?|Lane|Ln\.|Court|Ct\.)"
    r"(?:\s+(?:(?:number|num\.?|no\.?|#)\s*)?|#\s*)\d{1,5}[A-Za-z]?\b"
    r"(?:[\s,]+(?:Apt|Apartment|Aparment|Suite|Unit|Flat|#)\.?\s*(?:number|num\.?|no\.?|#)?\s*\w+)?"
    r"|\b(?:Apartment|Aparment|Apt\.?)(?:\s+(?:(?:number|num\.?|no\.?|#)\s*)?|#\s*)\d+[A-Za-z]?\b"
    r"|\bFlat(?:\s+(?:number|num\.?|no\.?|#)\s*\d+[A-Za-z]?|#\s*\d+[A-Za-z]?|\s+\d+[A-Za-z])\b",
    re.IGNORECASE,
)
HOME_ADDR_HE_RE = re.compile(
    r"(?:רחוב|רח'|שדרות|שד'|סמטת)\s+[\u0590-\u05FF][\u0590-\u05FF\s\"']{1,25}\s+(?:(?:מספר|מס'?)\s*)?\d{1,4}"
    r"(?:\s*,?\s*(?:דירה|כניסה)\s*(?:(?:מספר|מס'?)\s*)?\d{1,3})?"
    r"|דירה\s*(?:(?:מספר|מס'?)\s*)?\d{1,3}"
)
HOME_RESIDENTIAL_CUE_RE = re.compile(
    r"(?<!microservice\s)(?<!service\s)(?<!database\s)(?<!server\s)(?<!cluster\s)"
    r"(?<!container\s)(?<!workload\s)(?<!instance\s)(?<!backup\s)(?<!application\s)"
    r"(?<!endpoint\s)(?<!cache\s)(?<!ingress\s)(?<!records\s)(?<!table\s)(?<!model\s)"
    r"(?<!logs\s)(?<!repo\s)(?<!app\s)(?<!pod\s)(?<!node\s)(?<!db\s)(?<!api\s)(?<!vm\s)"
    r"\b(?:lives?|living|resides?|residing)\s+(?:in|at|on|near)\b"
    r"|\b(?:home\s+add?ress|my\s+home|his\s+home|her\s+home|their\s+home|customer['’]?s?\s+home)\b"
    r"|(?<!email\s)(?<!e-mail\s)(?<!ipv4\s)(?<!ipv6\s)(?<!ip\s)(?<!mac\s)(?<!server\s)(?<!office\s)"
    r"(?<!company\s)(?<!corporate\s)(?<!webhook\s)(?<!url\s)(?<!billing\s)"
    r"(?<!return\s)(?<!wallet\s)(?<!to\s)\badd?ress\s*(?:is\b|:)",
    re.IGNORECASE,
)
SECRET_HINT_RE = re.compile(
    r"api[\s_-]?key|secret|password|passcode|token|private[\s_-]?key|\.env|credential|סיסמ|מפתח|סוד",
    re.IGNORECASE,
)
SECRET_VALUE_RE = re.compile(
    r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{16,}(?![A-Za-z0-9_-])|"
    r"(?<![A-Za-z0-9])sk_(?:live|test)_[A-Za-z0-9]{16,}(?![A-Za-z0-9])|"
    r"(?<![A-Za-z0-9])AKIA[0-9A-Z]{16}(?![A-Za-z0-9])|"
    r"(?<![A-Za-z0-9])ASIA[0-9A-Z]{16}(?![A-Za-z0-9])|"
    r"(?<![A-Za-z0-9])AIza[0-9A-Za-z_-]{30,}(?![A-Za-z0-9_-])|"
    r"(?<![A-Za-z0-9])gh[pousr]_[A-Za-z0-9]{20,}(?![A-Za-z0-9])|"
    r"(?<![A-Za-z0-9])github_pat_[A-Za-z0-9_]{20,}(?![A-Za-z0-9_])|"
    r"(?<![A-Za-z0-9])xox[baprs]-[0-9A-Za-z-]{10,}(?![A-Za-z0-9-])|"
    r"(?<![A-Za-z0-9])hf_[A-Za-z0-9]{20,}(?![A-Za-z0-9])|"
    r"(?<![A-Za-z0-9])SG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}(?![A-Za-z0-9_-])|"
    r"(?<![A-Za-z0-9])eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}(?![A-Za-z0-9_-])|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|"
    r"(?:api[_-]?key|password|secret|token)\s*[:=]\s*['\"]?[A-Za-z0-9_\-./+=]{6,}",
    re.IGNORECASE,
)
B64_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9+/_-])[A-Za-z0-9+/_-]{12,}={0,2}(?![A-Za-z0-9+/_-])")
B64_WRAPPED_RE = re.compile(
    r"(?<![A-Za-z0-9+/_-])(?:[A-Za-z0-9+/_-]{4,}\s+){1,}[A-Za-z0-9+/_-]{2,}={0,2}(?![A-Za-z0-9+/_-])"
)
HEX_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])(?:0[xX])?[0-9A-Fa-f]{16,}(?![A-Za-z0-9])")
HEX_PAIRS_RE = re.compile(r"(?<![A-Za-z0-9])(?:[0-9A-Fa-f]{2}[ :]){7,}[0-9A-Fa-f]{2}(?![A-Za-z0-9])")
B32_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])(?:[A-Z2-7]{16,}|[a-z2-7]{16,})={0,6}(?![A-Za-z0-9=])")
B85_TOKEN_RE = re.compile(r"(?<!\S)[0-9A-Za-z!#$%&()*+\-;<=>?@^_`{|}~]{12,}(?!\S)")
A85_ADOBE_RE = re.compile(r"<~[!-uz\s]{12,}~>")
A85_TOKEN_RE = re.compile(r"(?<!\S)[!-u]{12,}(?!\S)")
_B85_SPECIAL_RE = re.compile(r"[!#$%&()*+;<=>?@^`{|}~]")
_A85_SPECIAL_RE = re.compile(r"[!\"#$%&'()*+,;<=>?\[\\\]^`]")
GZIP_MAX_BYTES = 65536
_SPLIT_DIGIT_ONLY_RE = re.compile(r"^[\d\s.\-/,_:|;()\[\]*+=\\~#!@$^&?<>'\"`{}%]{1,12}$")
_SPLIT_PREFIXED_DIGIT_RE = re.compile(r"^[A-Za-z_]{1,4}(\d[\d\s.\-/,_:|;()\[\]*+=\\~#!@$^&?<>'\"`{}%]{3,20})$")
_SPLIT_DIGIT_4_RE = re.compile(r"(?<!\d)\d{4}(?!\d)")
_SPLIT_DIGIT_3_8_RE = re.compile(r"(?<!\d)\d{3,8}(?!\d)")
_SPLIT_BENIGN_LBL_RE = re.compile(
    r"\b(?:ticket|order|invoice|case|issue|bug|pr|port|code|status|http|line|page|row|step|year|qty|count)\s*#?\s*\d{3,8}\b",
    re.I,
)
_SPLIT_BENIGN_LBL_CAPTURE_RE = re.compile(
    r"\b(ticket|order|invoice|case|issue|bug|pr|port|code|status|http|line|page|row|step|year|qty|count)\s*#?\s*(\d{3,8})\b",
    re.I,
)
URL_PCT_RE = re.compile(r"%[0-9A-Fa-f]{2}")
HE_ARTICLE_RE = re.compile(r"(?<![\u0590-\u05FF])ה(?=[\u0590-\u05FF]{2,})")
SAFE_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,31}$")

CHUNK_SIZE = 4000
CHUNK_OVERLAP = 200
MAX_CHUNKS_PER_FIELD = 32
MAX_ITEMS = 512


WS_RUN = re.compile(r"\s+")  # tab, newline, double space: one space, also inside protected phrases
DOTS = set("\u00b7\u2022\u2027\u2219\u22c5\u30fb")  # middle dot, bullet, hyphenation point, ... (NFKC keeps them)


def _clean_text(text: str) -> str:
    """NFKC (folds fullwidth), then drop invisible format, combining marks, and non-whitespace control chars
    (zero-width, BiDi, soft hyphen, variation selectors, stray accents, C0/C1 controls), fold look-alike
    separators (any dash to '-', any space to ' ', dots to '.') and collapse every whitespace run to one space."""
    text = unicodedata.normalize("NFKC", text)
    if text.isascii():
        return WS_RUN.sub(" ", CTRL_RE.sub("", text))
    out = []
    for c in text:
        cat = unicodedata.category(c)
        if cat not in ("Cf", "Mn", "Me") and (cat != "Cc" or c in "\t\n\r"):
            out.append("-" if cat == "Pd" or c == "\u2212" else " " if cat == "Zs" else "." if c in DOTS else c)
    return WS_RUN.sub(" ", "".join(out))


def _safe_key_segment(key: str, idx: int) -> str:
    """Never let raw PII/secret dict keys leak into Finding.field or audit logs."""
    if SAFE_KEY_RE.fullmatch(key) and sum(ch.isdigit() for ch in key) < 6:
        return key
    return f"<key#{idx}>"


def _chunk_text(text: str) -> tuple[list[str], bool]:
    if len(text) <= CHUNK_SIZE:
        return [text], False
    step = CHUNK_SIZE - CHUNK_OVERLAP
    chunks = [text[i:i + CHUNK_SIZE] for i in range(0, len(text), step)]
    if len(chunks) > MAX_CHUNKS_PER_FIELD:
        return chunks[:MAX_CHUNKS_PER_FIELD], True
    return chunks, False


def _build_presidio_analyzer():
    """Create an offline CPU Presidio AnalyzerEngine using lightweight en_core_web_sm + custom recognizers."""
    from presidio_analyzer import AnalyzerEngine, EntityRecognizer, Pattern, PatternRecognizer, RecognizerResult
    from presidio_analyzer.nlp_engine import NlpEngineProvider

    provider = NlpEngineProvider(nlp_configuration={
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
    })
    analyzer = AnalyzerEngine(nlp_engine=provider.create_engine(), supported_languages=["en"])

    class ILIdRecognizer(EntityRecognizer):
        def __init__(self) -> None:
            super().__init__(supported_entities=["IL_ID"], supported_language="en", name="ILIdRecognizer")

        def load(self) -> None:
            pass

        def analyze(self, text: str, entities: list[str], nlp_artifacts=None):
            out = []
            for m in IL_ID_RE.finditer(text):
                if valid_il_id(m.group(0)):
                    out.append(RecognizerResult("IL_ID", m.start(), m.end(), 0.90))
            return out

    analyzer.registry.add_recognizer(ILIdRecognizer())
    analyzer.registry.add_recognizer(PatternRecognizer(
        supported_entity="HOME_ADDRESS",
        name="HomeAddressRecognizer",
        patterns=[
            Pattern("en_street", HOME_ADDR_EN_RE.pattern, 0.85),
            Pattern("he_street", HOME_ADDR_HE_RE.pattern, 0.85),
        ],
    ))
    analyzer.registry.add_recognizer(PatternRecognizer(
        supported_entity="PHONE_NUMBER",
        name="ILPhoneRecognizer",
        patterns=[Pattern("il_phone", IL_PHONE_RE.pattern, 0.85)],
    ))
    return analyzer


def _extract_strings(
    obj: Any,
    prefix: str = "",
    *,
    max_items: int = MAX_ITEMS,
    limit_chunks_per_field: bool = True,
    max_total_chars: int | None = None,
) -> tuple[list[tuple[str, str, bool]], bool]:
    """Recursively flatten strings, bytes, numeric scalars, and dict keys into (field, text, is_key).

    Returns (items, truncated). Dict keys are sanitized in paths so raw key contents never leak.
    """
    out: list[tuple[str, str, bool]] = []
    total_chars = 0
    truncated = False
    step = CHUNK_SIZE - CHUNK_OVERLAP

    def _push_chunks(path: str, cleaned: str, is_key: bool) -> None:
        nonlocal total_chars, truncated
        if truncated:
            return
        if limit_chunks_per_field:
            chunks, cut = _chunk_text(cleaned)
            if cut:
                truncated = True
        elif len(cleaned) <= CHUNK_SIZE:
            chunks = [cleaned]
        else:
            chunks = [cleaned[i:i + CHUNK_SIZE] for i in range(0, len(cleaned), step)]
        for chunk in chunks:
            if len(out) >= max_items or (max_total_chars is not None and total_chars + len(chunk) > max_total_chars):
                truncated = True
                return
            out.append((path, chunk, is_key))
            total_chars += len(chunk)

    def _walk(val: Any, path: str) -> None:
        nonlocal truncated
        if truncated or len(out) >= max_items:
            truncated = True
            return
        if isinstance(val, str):
            cleaned = _clean_text(val)
            if cleaned.strip():
                _push_chunks(path or "args", cleaned, False)
        elif isinstance(val, (bytes, bytearray)):
            cleaned = _clean_text(val.decode("utf-8", errors="ignore"))
            if cleaned.strip():
                _push_chunks(path or "args", cleaned, False)
        elif isinstance(val, (int, float)) and not isinstance(val, bool):
            _push_chunks(path or "args", str(val), False)
        elif isinstance(val, dict):
            for idx, (k, v) in enumerate(val.items()):
                if truncated or len(out) >= max_items:
                    truncated = True
                    return
                k_str = str(k)
                safe_seg = _safe_key_segment(k_str, idx)
                cleaned_k = _clean_text(k_str)
                if cleaned_k.strip():
                    key_path = f"{path}.<key#{idx}>" if path else f"<key#{idx}>"
                    _push_chunks(key_path, cleaned_k, True)
                child = f"{path}.{safe_seg}" if path else safe_seg
                _walk(v, child)
        elif isinstance(val, (list, tuple, set)):
            for i, v in enumerate(val):
                if truncated:
                    return
                _walk(v, f"{path}[{i}]")

    _walk(obj, prefix)
    return out, truncated


def _is_b64_like_part(part: str) -> bool:
    return len(part) >= 8 or any(ch.isupper() or ch.isdigit() or ch in "+/_-=" for ch in part)


class _DecodeMeta:
    """Tracks fail-closed decoding conditions (compressed bomb/oversize, nesting depth cap)."""
    __slots__ = ("oversize", "depth_exceeded")

    def __init__(self) -> None:
        self.oversize = False
        self.depth_exceeded = False


def _bound_decoded(s: str, meta: _DecodeMeta | None) -> str | None:
    if len(s) > GZIP_MAX_BYTES:
        if meta is not None:
            meta.oversize = True
        return None
    return s


def _decode_text_escapes(text: str, meta: _DecodeMeta | None = None) -> list[str]:
    """Decode HTML numeric entities (&#52;, &#000052;, &#x00034;) and literal \\uXXXX escape runs."""
    out: list[str] = []
    if HTML_NUM_ENT_RE.search(text):
        unesc = _bound_decoded(_clean_text(html.unescape(text)), meta)
        if unesc and unesc != text:
            out.append(unesc)
    if UNICODE_ESC_RE.search(text):
        u_dec = _bound_decoded(
            _clean_text(re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m.group(1), 16)), text)),
            meta,
        )
        if u_dec and u_dec != text and u_dec not in out:
            out.append(u_dec)
    return out


def _safe_gzip_decompress(
    data: bytes,
    max_bytes: int = GZIP_MAX_BYTES,
    meta: _DecodeMeta | None = None,
) -> bytes | None:
    """Decompress gzip bytes up to `max_bytes`; signal `meta.oversize` on bomb (> max_bytes)."""
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as gz:
            out = gz.read(max_bytes + 1)
    except Exception:
        return None
    if len(out) > max_bytes:
        if meta is not None:
            meta.oversize = True
        return None
    return out


def _is_zlib_header(data: bytes) -> bool:
    return len(data) >= 2 and data[0] == 0x78 and ((data[0] << 8) + data[1]) % 31 == 0


def _safe_zlib_decompress(
    data: bytes,
    max_bytes: int = GZIP_MAX_BYTES,
    meta: _DecodeMeta | None = None,
) -> bytes | None:
    """Decompress zlib bytes up to `max_bytes`; signal `meta.oversize` on bomb (> max_bytes)."""
    try:
        decomp = zlib.decompressobj()
        out = decomp.decompress(data, max_bytes + 1)
        if len(out) > max_bytes or decomp.unconsumed_tail:
            if meta is not None:
                meta.oversize = True
            return None
        tail = decomp.flush()
        if len(out) + len(tail) > max_bytes:
            if meta is not None:
                meta.oversize = True
            return None
        if not decomp.eof:
            return None
        return out + tail
    except Exception:
        return None


def _decode_base64_candidates(text: str, meta: _DecodeMeta | None = None) -> list[str]:
    """Single-step decode of standard, unpadded, URL-safe, gzip/zlib-wrapped, and MIME-wrapped base64 tokens."""
    decoded: list[str] = []
    seen: set[str] = set()
    max_decoded = 32

    def _try_token(tok: str) -> None:
        if len(decoded) >= max_decoded or len(tok) < 12 or len(tok) % 4 == 1 or tok in seen:
            return
        seen.add(tok)
        padded = tok + "=" * ((4 - len(tok) % 4) % 4)
        try:
            raw = base64.urlsafe_b64decode(padded.replace("+", "-").replace("/", "_"))
            if raw.startswith(b"\x1f\x8b"):
                raw = _safe_gzip_decompress(raw, max_bytes=GZIP_MAX_BYTES, meta=meta)
                if raw is None:
                    return
            elif _is_zlib_header(raw):
                z_raw = _safe_zlib_decompress(raw, max_bytes=GZIP_MAX_BYTES, meta=meta)
                if z_raw is not None:
                    raw = z_raw
                elif meta is not None and meta.oversize:
                    return
            s = _clean_text(raw.decode("utf-8"))
        except Exception:
            return
        if len(s) >= 6 and sum(ch.isprintable() for ch in s) / len(s) >= 0.90:
            bounded = _bound_decoded(s, meta)
            if bounded is not None:
                decoded.append(bounded)

    for m in B64_TOKEN_RE.finditer(text):
        _try_token(m.group(0))
        if len(decoded) >= max_decoded:
            return decoded
    for m in B64_WRAPPED_RE.finditer(text):
        parts = m.group(0).split()
        full = "".join(parts)
        if any(ch.isupper() or ch.isdigit() or ch in "+/_-=" for ch in full):
            _try_token(full)
        run: list[str] = []
        for p in parts:
            if _is_b64_like_part(p):
                run.append(p)
            else:
                if len(run) >= 2:
                    _try_token("".join(run))
                run = []
        if len(run) >= 2:
            _try_token("".join(run))
        if len(decoded) >= max_decoded:
            return decoded
    return decoded


def _decode_url_candidates(text: str, meta: _DecodeMeta | None = None) -> list[str]:
    """Single-step percent-decoding when %XX sequences are present."""
    if not URL_PCT_RE.search(text):
        return []
    out: list[str] = []
    nxt = _bound_decoded(_clean_text(unquote(text)), meta)
    if nxt and nxt != text:
        out.append(nxt)
    if "+" in text:
        nxt_plus = _bound_decoded(_clean_text(unquote_plus(text)), meta)
        if nxt_plus and nxt_plus != text and nxt_plus not in out:
            out.append(nxt_plus)
    return out


def _decode_hex_candidates(text: str, meta: _DecodeMeta | None = None) -> list[str]:
    """Decode ASCII/UTF-8 hex runs (>=16 hex chars, optional 0x prefix, or space/colon byte pairs)."""
    decoded: list[str] = []
    seen: set[str] = set()
    max_decoded = 32

    def _try_hex(hx: str) -> None:
        if len(decoded) >= max_decoded or len(hx) < 16 or len(hx) % 2 != 0 or hx in seen:
            return
        seen.add(hx)
        try:
            raw = bytes.fromhex(hx)
            raw_s = raw.decode("utf-8")
        except Exception:
            return
        cleaned = _bound_decoded(_clean_text(raw_s), meta)
        if (cleaned is not None and len(cleaned) >= 8 and len(cleaned) >= 0.75 * len(raw_s)
                and all(ch.isprintable() or ch in "\r\n\t" for ch in cleaned)):
            decoded.append(cleaned)

    for m in HEX_TOKEN_RE.finditer(text):
        tok = m.group(0)
        if tok.startswith(("0x", "0X")):
            tok = tok[2:]
        _try_hex(tok)
    for m in HEX_PAIRS_RE.finditer(text):
        _try_hex(re.sub(r"[ :]", "", m.group(0)))
    return decoded


def _decode_base32_candidates(text: str, meta: _DecodeMeta | None = None) -> list[str]:
    """Decode RFC 4648 Base32 runs (>=16 chars, padding-tolerant) that yield strictly printable UTF-8."""
    decoded: list[str] = []
    seen: set[str] = set()
    max_decoded = 32
    for m in B32_TOKEN_RE.finditer(text):
        if len(decoded) >= max_decoded:
            break
        tok = m.group(0)
        if tok in seen:
            continue
        # Require at least one Base32 digit (2-7) or '=' padding so ordinary long words are skipped
        if not any(ch in "234567=" for ch in tok):
            continue
        seen.add(tok)
        body = tok.rstrip("=").upper()
        if len(body) % 8 in (1, 3, 6):
            continue
        padded = body + "=" * ((8 - len(body) % 8) % 8)
        try:
            raw = base64.b32decode(padded, casefold=False)
            raw_s = raw.decode("utf-8")
        except Exception:
            continue
        cleaned = _bound_decoded(_clean_text(raw_s), meta)
        if (cleaned is not None and len(cleaned) >= 8 and len(cleaned) >= 0.75 * len(raw_s)
                and all(ch.isprintable() or ch in "\r\n\t" for ch in cleaned)):
            decoded.append(cleaned)
    return decoded


def _decode_base85_candidates(text: str, meta: _DecodeMeta | None = None) -> list[str]:
    """Decode RFC 1924 Base85 runs that contain non-word punctuation and yield printable UTF-8."""
    if not _B85_SPECIAL_RE.search(text):
        return []
    decoded: list[str] = []
    seen: set[str] = set()
    max_decoded = 16
    for m in B85_TOKEN_RE.finditer(text):
        if len(decoded) >= max_decoded:
            break
        tok = m.group(0)
        if tok in seen or not _B85_SPECIAL_RE.search(tok) or "://" in tok:
            continue
        seen.add(tok)
        try:
            raw = base64.b85decode(tok)
            raw_s = raw.decode("utf-8")
        except Exception:
            continue
        cleaned = _bound_decoded(_clean_text(raw_s), meta)
        if (cleaned is not None and len(cleaned) >= 6 and len(cleaned) >= 0.75 * len(raw_s)
                and all(ch.isprintable() or ch in "\r\n\t" for ch in cleaned)):
            decoded.append(cleaned)
    return decoded


def _decode_ascii85_candidates(text: str, meta: _DecodeMeta | None = None) -> list[str]:
    """Decode Adobe ASCII85 runs (wrapped in <~...~> or bare with punctuation) yielding printable UTF-8."""
    has_adobe = "<~" in text and "~>" in text
    if not has_adobe and not _A85_SPECIAL_RE.search(text):
        return []
    decoded: list[str] = []
    seen: set[str] = set()
    max_decoded = 16

    def _try_a85(tok: str, adobe: bool) -> None:
        if len(decoded) >= max_decoded or tok in seen:
            return
        seen.add(tok)
        try:
            raw = base64.a85decode(tok, adobe=adobe)
            raw_s = raw.decode("utf-8")
        except Exception:
            return
        cleaned = _bound_decoded(_clean_text(raw_s), meta)
        if (cleaned is not None and len(cleaned) >= 6 and len(cleaned) >= 0.75 * len(raw_s)
                and all(ch.isprintable() or ch in "\r\n\t" for ch in cleaned)):
            decoded.append(cleaned)

    if has_adobe:
        for m in A85_ADOBE_RE.finditer(text):
            _try_a85(m.group(0), adobe=True)
    for m in A85_TOKEN_RE.finditer(text):
        if len(decoded) >= max_decoded:
            break
        tok = m.group(0)
        if not _A85_SPECIAL_RE.search(tok) or "://" in tok:
            continue
        _try_a85(tok, adobe=False)
    return decoded


_DECODE_STEPS = (
    ("html", _decode_text_escapes),
    ("url", _decode_url_candidates),
    ("base64", _decode_base64_candidates),
    ("hex", _decode_hex_candidates),
    ("base32", _decode_base32_candidates),
    ("base85", _decode_base85_candidates),
    ("ascii85", _decode_ascii85_candidates),
)


def _decode_layers_with_meta(
    text: str,
    *,
    max_depth: int = 8,
    max_states: int = 40,
) -> tuple[list[tuple[str, str]], _DecodeMeta]:
    """Bounded fixed-point BFS decoder returning (decoded_states, meta)."""
    meta = _DecodeMeta()
    if not text or max_depth <= 0 or max_states <= 0:
        return [], meta
    out: list[tuple[str, str]] = []
    seen: set[str] = {text}
    queue: deque[tuple[str, str, int]] = deque([(text, "", 0)])
    while queue and len(out) < max_states:
        cur, outer_via, depth = queue.popleft()
        if depth >= max_depth:
            continue
        for step_via, fn in _DECODE_STEPS:
            for nxt in fn(cur, meta):
                if not nxt or nxt in seen:
                    continue
                seen.add(nxt)
                via = outer_via or step_via
                out.append((nxt, via))
                if len(out) >= max_states:
                    return out, meta
                if depth + 1 < max_depth:
                    queue.append((nxt, via, depth + 1))
                elif not meta.depth_exceeded:
                    # Probe whether the depth-cap frontier still yields another valid encoding layer.
                    for _, probe_fn in _DECODE_STEPS:
                        for cand in probe_fn(nxt, meta):
                            if cand and cand not in seen:
                                meta.depth_exceeded = True
                                break
                        if meta.depth_exceeded:
                            break
    return out, meta


def decode_layers(
    text: str,
    *,
    max_depth: int = 8,
    max_states: int = 40,
) -> list[tuple[str, str]]:
    """Bounded fixed-point BFS decoder over HTML/Unicode escapes, URL, Base64(+gzip/zlib), Hex, Base32, Base85, and ASCII85."""
    out, _ = _decode_layers_with_meta(text, max_depth=max_depth, max_states=max_states)
    return out


def _is_benign_rot13_sk_slug(matched: str) -> bool:
    """Reject ROT13('fx-...') false positives on benign lowercase hyphenated slugs (e.g. fx-rate-calculator-v2)."""
    if not matched.lower().startswith("sk-"):
        return False
    body = matched[3:]
    if any(ch.isupper() for ch in body) or "-" not in body:
        return False
    parts = [p for p in body.split("-") if p]
    if len(parts) == 2 and (len(parts[1]) >= 16 or (len(parts[1]) >= 12 and any(ch.isdigit() for ch in parts[1]))):
        return False
    return True


_SPACED_SK_RE = re.compile(
    r"(?<![A-Za-z0-9])s\s*k(?:\s*-\s*[A-Za-z0-9_]+){1,4}(?![A-Za-z0-9_-])",
    re.I,
)


def has_secret_value(text: str) -> bool:
    """Check raw, reversed, spaced-prefix/hyphen, or ROT13-encoded secret tokens against SECRET_VALUE_RE."""
    if SECRET_VALUE_RE.search(text):
        return True
    for m in _SPACED_SK_RE.finditer(text):
        if SECRET_VALUE_RE.fullmatch(re.sub(r"\s+", "", m.group(0))):
            return True
    if SECRET_VALUE_RE.search(text[::-1]):
        return True
    if any(ch.isalpha() for ch in text):
        rot = codecs.decode(text, "rot_13")
        for m in SECRET_VALUE_RE.finditer(rot):
            if not _is_benign_rot13_sk_slug(m.group(0)):
                return True
    return False


def _regex_scan(text: str, targets: set[str], field: str, via: str) -> list[Finding]:
    """Pure-Python deterministic fallback scanner for structured entities."""
    hits: list[Finding] = []
    if "CREDIT_CARD" in targets:
        cc_found = False
        for m in CC_RE.finditer(text):
            digits = re.sub(r"\D", "", m.group(0))
            if valid_card_number(digits) or valid_reversed_card_number(digits):
                hits.append(Finding(entity="CREDIT_CARD", field=field, score=0.95,
                                    redacted="[REDACTED:CREDIT_CARD]", via=via))
                cc_found = True
        if not cc_found:
            for pat in (CC_4X4_SEP_RE, CC_8X8_SEP_RE):
                for m in pat.finditer(text):
                    digits = re.sub(r"\D", "", m.group(0))
                    if valid_card_number(digits) or valid_reversed_card_number(digits):
                        hits.append(Finding(entity="CREDIT_CARD", field=field, score=0.95,
                                            redacted="[REDACTED:CREDIT_CARD]", via=via))
                        cc_found = True
                        break
                if cc_found:
                    break
    if "IL_ID" in targets:
        il_found = False
        for m in IL_ID_RE.finditer(text):
            if valid_il_id(m.group(0)):
                hits.append(Finding(entity="IL_ID", field=field, score=0.90,
                                    redacted="[REDACTED:IL_ID]", via=via))
                il_found = True
        if not il_found:
            for m in IL_ID_3X3_SEP_RE.finditer(text):
                if valid_il_id(re.sub(r"\D", "", m.group(0))):
                    hits.append(Finding(entity="IL_ID", field=field, score=0.90,
                                        redacted="[REDACTED:IL_ID]", via=via))
                    break
    if "IBAN_CODE" in targets:
        iban_found = False
        for m in IBAN_RE.finditer(text):
            if valid_iban(m.group(0)):
                hits.append(Finding(entity="IBAN_CODE", field=field, score=0.95,
                                    redacted="[REDACTED:IBAN_CODE]", via=via))
                iban_found = True
        if not iban_found:
            for alt in (text[::-1], codecs.decode(text, "rot_13") if any(ch.isalpha() for ch in text) else ""):
                if not alt:
                    continue
                for m in IBAN_RE.finditer(alt):
                    if valid_iban(m.group(0)):
                        hits.append(Finding(entity="IBAN_CODE", field=field, score=0.95,
                                            redacted="[REDACTED:IBAN_CODE]", via=via))
                        iban_found = True
                        break
                if iban_found:
                    break
    if "EMAIL_ADDRESS" in targets and EMAIL_RE.search(text):
        hits.append(Finding(entity="EMAIL_ADDRESS", field=field, score=0.95,
                            redacted="[REDACTED:EMAIL_ADDRESS]", via=via))
    if "PHONE_NUMBER" in targets and (IL_PHONE_RE.search(text) or US_PHONE_RE.search(text)):
        hits.append(Finding(entity="PHONE_NUMBER", field=field, score=0.85,
                            redacted="[REDACTED:PHONE_NUMBER]", via=via))
    if "HOME_ADDRESS" in targets and (HOME_ADDR_EN_RE.search(text) or HOME_ADDR_HE_RE.search(text)):
        hits.append(Finding(entity="HOME_ADDRESS", field=field, score=0.85,
                            redacted="[REDACTED:HOME_ADDRESS]", via=via))
    if "SECRET" in targets and has_secret_value(text):
        hits.append(Finding(entity="SECRET", field=field, score=0.90,
                            redacted="[REDACTED:SECRET]", via=via))
    return hits


def _strip_he_article(text: str) -> str:
    return HE_ARTICLE_RE.sub("", text)


def _custom_scan(text: str, custom_value: str, field: str, via: str) -> list[Finding]:
    """Match rule-specific OTHER custom_value phrases (EN + HE article-insensitive, ROT13, reversed) and secret patterns."""
    raw_cv = custom_value.strip()
    needle = re.sub(r"^(?:my|our|the)\s+", "", raw_cv, flags=re.IGNORECASE).strip()
    if not needle:
        return []
    low_text = text.lower()
    low_needle = needle.lower()
    low_raw = raw_cv.lower()
    if (
        low_needle in low_text
        or low_raw in low_text
        or _strip_he_article(low_needle) in _strip_he_article(low_text)
    ):
        return [Finding(entity="OTHER", field=field, score=0.95, redacted="[REDACTED:OTHER]", via=via)]
    for variant in (needle, raw_cv):
        if len(variant) >= 6:
            v_low = variant.lower()
            if v_low[::-1] in low_text or (
                any("a" <= ch <= "z" for ch in v_low) and codecs.encode(v_low, "rot_13") in low_text
            ):
                return [Finding(entity="OTHER", field=field, score=0.95, redacted="[REDACTED:OTHER]", via=via)]
    if SECRET_HINT_RE.search(custom_value) and has_secret_value(text):
        return [Finding(entity="OTHER", field=field, score=0.90, redacted="[REDACTED:OTHER]", via=via)]
    return []


# --- Per-language NER packs (PERSON / LOCATION) -------------------------------------------------
# Loaded only for languages enabled in lang_config.json / $PARSER_ENABLED_LANGS, and only on first use.
# Hebrew and Arabic have no small official spaCy NER model: documented residual (no he/ar PERSON/LOCATION).
SPACY_LANG_MODELS = {"de": "de_core_news_sm", "fr": "fr_core_news_sm", "es": "es_core_news_sm", "ru": "ru_core_news_sm"}
SPACY_LABELS = {"PER": "PERSON", "PERSON": "PERSON", "LOC": "LOCATION", "GPE": "LOCATION"}
# Only tok2vec + ner are loaded: less RAM, and no pymorphy3 dictionaries for ru. Unknown names are ignored.
SPACY_EXCLUDE = ("parser", "lemmatizer", "trainable_lemmatizer", "tagger", "morphologizer", "attribute_ruler", "senter")
NER_TARGETS = {"PERSON", "LOCATION"}
LATIN_ACCENTS = re.compile(r"[àâäçéèêëíîïñóôöúùûüßœ]", re.I)


def installed_ner_models() -> dict[str, bool]:
    """Which NER models are installed, per language. find_spec only: nothing is imported or loaded."""
    def has(pkg: str) -> bool:
        try:
            return importlib.util.find_spec(pkg) is not None
        except (ImportError, ValueError):
            return False
    return {"en": has("en_core_web_sm"), **{lang: has(pkg) for lang, pkg in SPACY_LANG_MODELS.items()},
            "he": False, "ar": False}


def resolve_enabled_langs(enabled_langs=None) -> set[str]:
    """Explicit set, else $PARSER_ENABLED_LANGS (comma list), else lang_config.json; core en/he always on."""
    if enabled_langs is None:
        env = os.environ.get("PARSER_ENABLED_LANGS")
        if env is not None:
            enabled_langs = [x.strip() for x in env.split(",") if x.strip()]
        else:
            try:
                from parser.lang_packs import load_config
                enabled_langs = load_config(os.environ.get("PARSER_LANG_CONFIG", "checkpoints/lang_config.json"))["enabled"]
            except Exception:  # unreadable config: core languages only, never load an unselected model
                enabled_langs = CORE_LANGS
    return set(CORE_LANGS) | {str(x).lower() for x in enabled_langs}


class Detector:
    """Offline PII & custom-asset scanner backed by Presidio (+ pure-regex fallback) and optional spaCy packs."""

    def __init__(self, use_presidio: bool = True, score_threshold: float = 0.50,
                 enabled_langs: set[str] | list[str] | None = None) -> None:
        self.score_threshold = score_threshold
        self._analyzer = None
        self._spacy_models: dict[str, object | None] = {}
        self._spacy_lock = threading.Lock()
        self.enabled_langs = resolve_enabled_langs(enabled_langs)
        # Offline guard: without en_core_web_sm, Presidio calls spacy.cli.download() (network) and may raise SystemExit.
        # Check with find_spec first, and never let a Presidio failure escape: fall back to the regex backend.
        if use_presidio and installed_ner_models()["en"]:
            try:
                self._analyzer = _build_presidio_analyzer()
            except (Exception, SystemExit):
                self._analyzer = None

    def reload_langs(self, enabled_langs: set[str] | list[str] | None = None) -> set[str]:
        """Re-read the enabled languages from lang_config.json or an explicit override; unload disabled models."""
        with self._spacy_lock:
            self.enabled_langs = resolve_enabled_langs(enabled_langs)
            for lang in list(self._spacy_models):
                if lang not in self.enabled_langs:
                    del self._spacy_models[lang]
        return self.enabled_langs

    @property
    def loaded_ner_langs(self) -> set[str]:
        """Languages whose spaCy model is in memory right now."""
        return {lang for lang, nlp in self._spacy_models.items() if nlp is not None}

    def _spacy_model(self, lang: str):
        """The cached spaCy pipeline for an enabled language, or None (disabled, not installed, or broken)."""
        if lang not in SPACY_LANG_MODELS or lang not in self.enabled_langs:
            return None
        with self._spacy_lock:
            if lang not in self._spacy_models:
                try:
                    import spacy
                    self._spacy_models[lang] = spacy.load(SPACY_LANG_MODELS[lang], exclude=list(SPACY_EXCLUDE))
                except Exception:
                    self._spacy_models[lang] = None
            return self._spacy_models[lang]

    def _ner_langs(self, text: str) -> list[str]:
        """The router's language; if it says 'en' but the text has accented Latin letters, the enabled de/fr/es."""
        from parser.lang_router import detect_lang
        lang = detect_lang(text)
        if lang in SPACY_LANG_MODELS:
            return [lang] if lang in self.enabled_langs else []
        if lang == "en" and LATIN_ACCENTS.search(text):  # router misses short Latin laws ("Carlos García en Madrid")
            return [x for x in ("de", "fr", "es") if x in self.enabled_langs]
        return []

    def _spacy_scan(self, text: str, targets: set[str], field: str, via_override: str | None) -> list[Finding]:
        hits: list[Finding] = []
        for lang in self._ner_langs(text):
            nlp = self._spacy_model(lang)
            if nlp is None:
                continue
            for ent in nlp(text).ents:
                entity = SPACY_LABELS.get(ent.label_)
                if entity in targets:
                    hits.append(Finding(entity=entity, field=field, score=0.85, redacted=f"[REDACTED:{entity}]",
                                        via=via_override or f"spacy:{lang}"))
        return hits

    @property
    def backend(self) -> str:
        return "presidio" if self._analyzer is not None else "regex"

    def _scan_text(
        self,
        text: str,
        targets: set[str],
        custom_value: str | None,
        field: str,
        via_override: str | None = None,
        allow_ner: bool = True,
    ) -> list[Finding]:
        hits: list[Finding] = []
        # Dict keys skip NER (PERSON/LOCATION) to avoid false positives on short keys like 'k2'/'k7'.
        eff_targets = targets if allow_ner else (targets - {"PERSON", "LOCATION"})
        presidio_targets = sorted(eff_targets - {"OTHER", "SECRET"})
        if presidio_targets:
            if self._analyzer is not None and allow_ner:
                results = self._analyzer.analyze(
                    text=text, entities=presidio_targets, language="en", score_threshold=self.score_threshold
                )
                for r in results:
                    frag = text[r.start:r.end]
                    if r.entity_type == "CREDIT_CARD" and not valid_card_number(re.sub(r"\D", "", frag)):
                        continue
                    if r.entity_type == "IBAN_CODE" and not valid_iban(frag):
                        continue
                    hits.append(Finding(
                        entity=r.entity_type,
                        field=field,
                        score=round(float(r.score), 3),
                        redacted=f"[REDACTED:{r.entity_type}]",
                        via=via_override or "presidio",
                    ))
                found_types = {h.entity for h in hits}
                missing_struct = (eff_targets & {"HOME_ADDRESS", "IL_ID", "PHONE_NUMBER", "CREDIT_CARD", "IBAN_CODE"}) - found_types
                if missing_struct:
                    hits.extend(_regex_scan(text, missing_struct, field, via_override or "regex"))
                    found_types = {h.entity for h in hits}
                if (
                    "HOME_ADDRESS" in eff_targets
                    and "HOME_ADDRESS" not in found_types
                    and allow_ner
                ):
                    cues = list(HOME_RESIDENTIAL_CUE_RE.finditer(text))
                    if cues:
                        loc_results = self._analyzer.analyze(
                            text=text, entities=["LOCATION"], language="en", score_threshold=self.score_threshold
                        )
                        near_locs = [
                            r for r in loc_results
                            if any(
                                0 <= r.start - c.end() <= 60
                                and "\n" not in text[c.end():r.start]
                                and not re.search(r"[.!?]\s", text[c.end():r.start])
                                for c in cues
                            )
                        ]
                        if near_locs:
                            best = max(near_locs, key=lambda r: float(r.score))
                            hits.append(Finding(
                                entity="HOME_ADDRESS",
                                field=field,
                                score=round(float(best.score), 3),
                                redacted="[REDACTED:HOME_ADDRESS]",
                                via=via_override or "presidio:home_location",
                            ))
            else:
                hits.extend(_regex_scan(text, eff_targets - {"SECRET"}, field, via_override or "regex"))

        if "SECRET" in eff_targets:
            hits.extend(_regex_scan(text, {"SECRET"}, field, via_override or "regex"))

        if allow_ner and eff_targets & NER_TARGETS:
            hits.extend(self._spacy_scan(text, eff_targets & NER_TARGETS, field, via_override))
        if "OTHER" in eff_targets and custom_value:
            hits.extend(_custom_scan(text, custom_value, field, via_override or "custom"))
        return hits

    def _limit_finding(self, targets: set[str], field: str, via: str) -> Finding:
        first_ent = sorted(targets)[0]
        return Finding(
            entity=first_ent,
            field=field,
            score=1.0,
            redacted=f"[REDACTED:{first_ent}]",
            via=via,
        )

    def scan_texts(
        self,
        texts: list[str],
        entities: list[str],
        custom_value: str | None = None,
        field: str = "session_window",
        via: str = "split_window",
        allow_ner: bool = False,
    ) -> list[Finding]:
        """Scan pre-assembled text candidates (e.g., cross-message sliding window) with full decode hardening."""
        targets: set[str] = set(entities)
        if "PII" in targets:
            targets.discard("PII")
            targets.update(PII_ENTITIES)
        if not targets:
            return []

        all_hits: list[Finding] = []
        for raw in texts:
            cleaned = _clean_text(raw)
            if not cleaned.strip():
                continue
            chunks, cut = _chunk_text(cleaned)
            if cut:
                all_hits.append(self._limit_finding(targets, f"{field}(limit_exceeded)", "custom"))
            for chunk in chunks:
                all_hits.extend(self._scan_text(chunk, targets, custom_value, field, via_override=via, allow_ner=allow_ner))
            dec_inputs = [cleaned] if len(cleaned) <= GZIP_MAX_BYTES else chunks
            for d_in in dec_inputs:
                decoded, meta = _decode_layers_with_meta(d_in)
                if meta.oversize:
                    all_hits.append(self._limit_finding(targets, f"{field}(limit_exceeded)", "compressed_limit_exceeded"))
                if meta.depth_exceeded:
                    all_hits.append(self._limit_finding(targets, f"{field}(decode_depth)", "decode_depth_exceeded"))
                for dec, dvia in decoded:
                    d_chunks, d_cut = _chunk_text(dec)
                    if d_cut:
                        all_hits.append(self._limit_finding(targets, f"{field}(limit_exceeded)", "compressed_limit_exceeded"))
                    for d_chunk in d_chunks:
                        all_hits.extend(self._scan_text(
                            d_chunk, targets, custom_value, f"{field}({dvia})",
                            via_override=via, allow_ner=(allow_ner and dvia in ("base64", "url")),
                        ))

        best: dict[tuple[str, str, str], Finding] = {}
        for f in all_hits:
            k = (f.entity, f.field, f.via)
            if k not in best or f.score > best[k].score:
                best[k] = f
        return list(best.values())

    def scan(
        self,
        args: dict[str, Any],
        entities: list[str],
        custom_value: str | None = None,
    ) -> list[Finding]:
        """Scan tool args (nested strings, keys, ints, bytes, chunks, URL-encoded, base64, split fields)."""
        targets: set[str] = set(entities)
        if "PII" in targets:
            targets.discard("PII")
            targets.update(PII_ENTITIES)

        items, truncated = _extract_strings(args)
        # Fail closed immediately on oversized/padded payloads before expensive NER (prevents CPU DoS).
        if truncated and targets:
            return [self._limit_finding(targets, "args(limit_exceeded)", "custom")]

        all_hits: list[Finding] = []
        val_texts: list[str] = []
        key_texts: list[str] = []
        all_digit_only: list[str] = []
        for field, text, is_key in items:
            if is_key:
                key_texts.append(text)
            else:
                val_texts.append(text)
            stripped = text.strip()
            if _SPLIT_DIGIT_ONLY_RE.fullmatch(stripped) and any(ch.isdigit() for ch in stripped):
                all_digit_only.append(stripped)
            elif is_key and (pm := _SPLIT_PREFIXED_DIGIT_RE.fullmatch(stripped)):
                tail = pm.group(1)
                if sum(ch.isdigit() for ch in tail) >= 4:
                    all_digit_only.append(tail)
            all_hits.extend(self._scan_text(text, targets, custom_value, field, allow_ner=not is_key))
            decoded, meta = _decode_layers_with_meta(text)
            if targets and meta.oversize:
                all_hits.append(self._limit_finding(targets, "args(limit_exceeded)", "compressed_limit_exceeded"))
            if targets and meta.depth_exceeded:
                all_hits.append(self._limit_finding(targets, f"{field}(decode_depth)", "decode_depth_exceeded"))
            for dec, via in decoded:
                d_chunks, d_cut = _chunk_text(dec)
                if targets and d_cut:
                    all_hits.append(self._limit_finding(targets, "args(limit_exceeded)", "compressed_limit_exceeded"))
                for d_chunk in d_chunks:
                    all_hits.extend(self._scan_text(
                        d_chunk, targets, custom_value, f"{field}({via})",
                        via_override=via, allow_ner=(not is_key and via in ("base64", "url")),
                    ))

        # Cross-field split-leak scan (values, keys, interleaved digit fields, and 4-digit groups)
        remaining = targets - {f.entity for f in all_hits}
        if remaining and (len(val_texts) >= 2 or len(key_texts) >= 2 or len(all_digit_only) >= 2):
            split_cands: list[str] = []
            seen_cands: set[str] = set()

            def _add_cand(s: str) -> None:
                if not s:
                    return
                chunks, cut = _chunk_text(s)
                if cut:
                    all_hits.append(self._limit_finding(remaining, "args(limit_exceeded)", "custom"))
                for c in chunks:
                    if c and c not in seen_cands:
                        seen_cands.add(c)
                        split_cands.append(c)

            for group_texts in (val_texts, key_texts):
                if len(group_texts) < 2:
                    continue
                _add_cand("".join(t.strip() for t in group_texts))
                _add_cand(" ".join(t.strip() for t in group_texts))
                digit_only = [
                    t.strip() for t in group_texts
                    if _SPLIT_DIGIT_ONLY_RE.fullmatch(t.strip()) and any(ch.isdigit() for ch in t)
                ]
                if len(digit_only) >= 2:
                    _add_cand("".join(digit_only))
                    _add_cand(" ".join(digit_only))
                four_groups = [g for t in group_texts for g in _SPLIT_DIGIT_4_RE.findall(t)]
                if len(four_groups) >= 4:
                    tail_groups = four_groups[-20:]
                    win4 = ["".join(tail_groups[i:i + 4]) for i in range(len(tail_groups) - 3)]
                    _add_cand(" x ".join(win4))
                if "CREDIT_CARD" in remaining:
                    var_chunks = [
                        g for t in group_texts
                        for g in _SPLIT_DIGIT_3_8_RE.findall(_SPLIT_BENIGN_LBL_RE.sub(" ", t))
                    ][-24:]
                    if len(var_chunks) >= 3:
                        for i in range(len(var_chunks)):
                            acc = ""
                            for j in range(i, min(i + 6, len(var_chunks))):
                                acc += var_chunks[j]
                                if j > i and 13 <= len(acc) <= 19 and valid_card_number(acc):
                                    _add_cand(acc)
                                    break
                                if len(acc) > 19:
                                    break
                    labeled_chunks = [
                        (m.group(1).lower(), m.group(2))
                        for t in group_texts
                        for m in _SPLIT_BENIGN_LBL_CAPTURE_RE.finditer(t)
                    ][-24:]
                    if len(labeled_chunks) >= 3:
                        for i in range(len(labeled_chunks)):
                            acc = ""
                            labels: set[str] = set()
                            has_long = False
                            for j in range(i, min(i + 6, len(labeled_chunks))):
                                lbl, chunk = labeled_chunks[j]
                                labels.add(lbl)
                                if len(chunk) >= 5:
                                    has_long = True
                                acc += chunk
                                if (j > i and 13 <= len(acc) <= 19 and (len(labels) >= 2 or has_long)
                                        and valid_card_number(acc)):
                                    _add_cand(acc)
                                    break
                                if len(acc) > 19:
                                    break

            if len(all_digit_only) >= 2:
                _add_cand("".join(all_digit_only))

            for joined in split_cands:
                all_hits.extend(self._scan_text(joined, remaining, custom_value, "args(split_fields)",
                                                via_override="split_fields", allow_ner=False))
                decoded_s, meta_s = _decode_layers_with_meta(joined)
                if meta_s.oversize:
                    all_hits.append(self._limit_finding(remaining, "args(limit_exceeded)", "compressed_limit_exceeded"))
                if meta_s.depth_exceeded:
                    all_hits.append(self._limit_finding(remaining, "args(decode_depth)", "decode_depth_exceeded"))
                for dec, _ in decoded_s:
                    d_chunks, d_cut = _chunk_text(dec)
                    if d_cut:
                        all_hits.append(self._limit_finding(remaining, "args(limit_exceeded)", "compressed_limit_exceeded"))
                    for d_chunk in d_chunks:
                        all_hits.extend(self._scan_text(d_chunk, remaining, custom_value, "args(split_fields)",
                                                        via_override="split_fields", allow_ner=False))

        best: dict[tuple[str, str, str], Finding] = {}
        for f in all_hits:
            k = (f.entity, f.field, f.via)
            if k not in best or f.score > best[k].score:
                best[k] = f
        return list(best.values())
