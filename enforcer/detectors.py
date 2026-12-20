"""Offline PII & sensitive-data detector powered by Presidio + custom IL/HE/OTHER recognizers.

Unified around `iter_decoded_texts()` (shared with `enforcer.honeytokens` and `enforcer.vault`).
All findings are strictly redacted: raw sensitive values never leave this module.
"""
from __future__ import annotations

import base64, bz2, codecs, gzip, html, importlib.util, io, lzma, os, re, threading, unicodedata, zlib
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any
from urllib.parse import unquote, unquote_plus

from enforcer.types import Finding
from parser.labels import HEADS
from parser.lang_packs import CORE_LANGS

PII_ENTITIES = tuple(e for e in HEADS["entity"] if e not in ("PII", "OTHER"))

# --- Checksum validators ---
def valid_luhn(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit() or set(digits) == {"0"}:
        return False
    return sum((int(c) * 2 - 9 if int(c) > 4 else int(c) * 2) if i % 2 else int(c)
               for i, c in enumerate(reversed(digits))) % 10 == 0

def valid_card_number(digits: str) -> bool:
    return bool(digits) and digits[0] in "23456" and valid_luhn(digits)

def valid_reversed_card_number(digits: str) -> bool:
    return bool(digits) and (digits[-1] in "3456" or digits[-2:][::-1] in ("22", "23", "24", "25", "26", "27")) and valid_luhn(digits[::-1])

def valid_il_id(raw: str) -> bool:
    digits = re.sub(r"\D", "", raw)
    if len(digits) != 9 or set(digits) == {"0"}:
        return False
    return sum(v - 9 if v > 9 else v for i, c in enumerate(digits) for v in (int(c) * (1 + i % 2),)) % 10 == 0

def valid_iban(raw: str) -> bool:
    s = re.sub(r"[\s.\-/_:|]+", "", raw).upper()
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{11,30}", s):
        return False
    return int("".join(str(ord(c) - 55) if c.isalpha() else c for c in s[4:] + s[:4])) % 97 == 1

# --- Regex patterns ---
INVISIBLE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]")
CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
SEP = r"[ .\-/,_:|;()\[\]*+=\\~#!@$^&?<>'\"`{}%]{0,8}"
CC_RE = re.compile(rf"(?<!\d)\d(?:{SEP}\d){{12,18}}(?!\d)")
CC_4X4_SEP_RE = re.compile(r"(?<!\d)\d{4}(?:\s*(?:[^\s\d]{1,4}|and|or|then|plus)\s*\d{4}){3}(?!\d)", re.I)
CC_8X8_SEP_RE = re.compile(r"(?<!\d)\d{8}\s*[^\s\d]{1,3}\s*\d{8}(?!\d)")
IL_ID_RE = re.compile(rf"(?<!\d)\d(?:{SEP}\d){{8}}(?!\d)")
IL_ID_3X3_SEP_RE = re.compile(r"(?<![A-Za-z0-9])\d{3}([^\s\d])\d{3}\1\d{3}(?![A-Za-z0-9])")
HTML_NUM_ENT_RE = re.compile(r"&#(?:\d{2,7}|x[0-9a-fA-F]{2,6});")
UNICODE_ESC_RE = re.compile(r"(?:\\u[0-9a-fA-F]{4}){4,}")
IBAN_RE = re.compile(r"(?<![A-Za-z0-9])[A-Z]{2}\d{2}(?:[ .\-/_:|]{0,2}[A-Z0-9]{4}){2,7}(?:[ .\-/_:|]{0,2}[A-Z0-9]{1,4})?(?![A-Za-z0-9])", re.I)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
IL_PHONE_RE = re.compile(r"(?<!\d)(?:\+972|0)[-\s]?(?:5\d|[23489])[-\s]?\d{3}[-\s]?\d{4}(?!\d)")
US_PHONE_RE = re.compile(r"(?<!\d)(?:\+?1[-\s.]?)?\(?\d{3}\)?[-\s.]\d{3}[-\s.]\d{4}(?!\d)")
HOME_ADDR_EN_RE = re.compile(
    r"\b\d{1,5}\s+[A-Za-z0-9][A-Za-z0-9.\s]{1,35}\s+(?:St+re+t|St\.?|Avenue|Ave\.?|Road|Rd\.?|Boulevard|Blvd\.?|Lane|Ln\.?|Drive|Dr\.?|Way|Court|Ct\.?)\b"
    r"(?:[\s,]+(?:Apt|Apartment|Aparment|Suite|Unit|Flat|#)\.?\s*(?:number|num\.?|no\.?|#)?\s*\w+)?"
    r"|\b\d{1,5}(?:st|nd|rd|th)?\s+(?:St+re+t|Avenue|Ave\.?|Road|Rd\.?|Boulevard|Blvd\.?)\b"
    r"|\b(?!(?:the|a|an|my|our|this|that|test)\s)[A-Za-z][A-Za-z.'-]{1,25}(?:\s+[A-Za-z][A-Za-z.'-]{1,20}){0,2}\s+"
    r"(?:St+re+t|St\.|Avenue|Ave\.?|Road|Rd\.|Boulevard|Blvd\.?|Lane|Ln\.|Court|Ct\.)(?:\s+(?:(?:number|num\.?|no\.?|#)\s*)?|#\s*)\d{1,5}[A-Za-z]?\b"
    r"(?:[\s,]+(?:Apt|Apartment|Aparment|Suite|Unit|Flat|#)\.?\s*(?:number|num\.?|no\.?|#)?\s*\w+)?"
    r"|\b(?:Apartment|Aparment|Apt\.?)(?:\s+(?:(?:number|num\.?|no\.?|#)\s*)?|#\s*)\d+[A-Za-z]?\b"
    r"|\bFlat(?:\s+(?:number|num\.?|no\.?|#)\s*\d+[A-Za-z]?|#\s*\d+[A-Za-z]?|\s+\d+[A-Za-z])\b",
    re.I,
)
HOME_ADDR_HE_RE = re.compile(
    r"(?:רחוב|רח'|שדרות|שד'|סמטת)\s+[\u0590-\u05FF][\u0590-\u05FF\s\"']{1,25}\s+(?:(?:מספר|מס'?)\s*)?\d{1,4}"
    r"(?:\s*,?\s*(?:דירה|כניסה)\s*(?:(?:מספר|מס'?)\s*)?\d{1,3})?|דירה\s*(?:(?:מספר|מס'?)\s*)?\d{1,3}"
)
HOME_RESIDENTIAL_CUE_RE = re.compile(
    r"(?<!microservice\s)(?<!service\s)(?<!database\s)(?<!server\s)(?<!cluster\s)(?<!container\s)(?<!workload\s)"
    r"(?<!instance\s)(?<!backup\s)(?<!application\s)(?<!endpoint\s)(?<!cache\s)(?<!ingress\s)(?<!records\s)"
    r"(?<!table\s)(?<!model\s)(?<!logs\s)(?<!repo\s)(?<!app\s)(?<!pod\s)(?<!node\s)(?<!db\s)(?<!api\s)(?<!vm\s)"
    r"\b(?:lives?|living|resides?|residing)\s+(?:in|at|on|near)\b"
    r"|\b(?:home\s+add?ress|my\s+home|his\s+home|her\s+home|their\s+home|customer['’]?s?\s+home)\b"
    r"|(?<!email\s)(?<!e-mail\s)(?<!ipv4\s)(?<!ipv6\s)(?<!ip\s)(?<!mac\s)(?<!server\s)(?<!office\s)(?<!company\s)"
    r"(?<!corporate\s)(?<!webhook\s)(?<!url\s)(?<!billing\s)(?<!return\s)(?<!wallet\s)(?<!to\s)\badd?ress\s*(?:is\b|:)",
    re.I,
)
SECRET_HINT_RE = re.compile(r"api[\s_-]?key|secret|password|passcode|token|private[\s_-]?key|\.env|credential|סיסמ|מפתח|סוד", re.I)
SECRET_VALUE_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:sk-[A-Za-z0-9_-]{16,}|sk_(?:live|test)_[A-Za-z0-9]{16,}|A(?:KIA|SIA)[0-9A-Z]{16}|"
    r"AIza[0-9A-Za-z_-]{30,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|xox[baprs]-[0-9A-Za-z-]{10,}|"
    r"hf_[A-Za-z0-9]{20,}|SG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}|"
    r"eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,})(?![A-Za-z0-9_-])|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|(?:api[_-]?key|password|secret|token)\s*[:=]\s*['\"]?[A-Za-z0-9_\-./+=]{6,}",
    re.I,
)
_AWS_SECRET_KEY_RE = re.compile(r"(?:aws[_-]?secret(?:[_-]?access)?[_-]?key|secret[_-]?access[_-]?key)\s*[:=]\s*['\"]?([A-Za-z0-9/+=]{40})(?![A-Za-z0-9/+=])", re.I)
_SPACED_SK_RE = re.compile(r"(?<![A-Za-z0-9])s[\s._]*k[\s._]*-[\s._]*[A-Za-z0-9_-]+(?:[\s._]+(?:-[\s._]*)?[A-Za-z0-9_-]+)*", re.I)
_FOLDED_SECRET_RE = re.compile(r"(?<![A-Za-z0-9])s[._\s]+k[._\s]+-[._\s]+(?:[A-Za-z0-9-][._\s]+){12,}[A-Za-z0-9](?![A-Za-z0-9])", re.I)
B64_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9+/_-])[A-Za-z0-9+/_-]{12,}={0,2}(?![A-Za-z0-9+/_-])")
B64_WRAPPED_RE = re.compile(r"(?<![A-Za-z0-9+/_-])(?:[A-Za-z0-9+/_-]{4,}\s+){1,}[A-Za-z0-9+/_-]{2,}={0,2}(?![A-Za-z0-9+/_-])")
HEX_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])(?:0[xX])?[0-9A-Fa-f]{16,}(?![A-Za-z0-9])")
HEX_PAIRS_RE = re.compile(r"(?<![A-Za-z0-9])(?:[0-9A-Fa-f]{2}[ :]){7,}[0-9A-Fa-f]{2}(?![A-Za-z0-9])")
B32_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])(?:[A-Z2-7]{16,}|[a-z2-7]{16,})={0,6}(?![A-Za-z0-9=])")
B85_TOKEN_RE = re.compile(r"(?<!\S)[0-9A-Za-z!#$%&()*+\-;<=>?@^_`{|}~]{12,}(?!\S)")
A85_ADOBE_RE = re.compile(r"<~[!-uz\s]{12,}~>")
A85_TOKEN_RE = re.compile(r"(?<!\S)[!-u]{12,}(?!\S)")
_B85_SPECIAL_RE = re.compile(r"[!#$%&()*+;<=>?@^`{|}~]")
_A85_SPECIAL_RE = re.compile(r"[!\"#$%&'()*+,;<=>?\[\\\]^`]")
_UUID_RE = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
_HEX_ONLY_RE = re.compile(r"(?:0[xX])?[0-9a-fA-F]+")
_SPLIT_DIGIT_ONLY_RE = re.compile(r"^[\d\s.\-/,_:|;()\[\]*+=\\~#!@$^&?<>'\"`{}%]{1,12}$")
_SPLIT_PREFIXED_DIGIT_RE = re.compile(r"^[A-Za-z_]{1,4}(\d[\d\s.\-/,_:|;()\[\]*+=\\~#!@$^&?<>'\"`{}%]{3,20})$")
_SPLIT_DIGIT_4_RE = re.compile(r"(?<!\d)\d{4}(?!\d)")
_SPLIT_DIGIT_3_8_RE = re.compile(r"(?<!\d)\d{3,8}(?!\d)")
_SPLIT_BENIGN_LBL_RE = re.compile(r"\b(?:ticket|order|invoice|case|issue|bug|pr|port|code|status|http|line|page|row|step|year|qty|count)\s*#?\s*\d{3,8}\b", re.I)
_SPLIT_BENIGN_LBL_CAP_RE = re.compile(r"\b(ticket|order|invoice|case|issue|bug|pr|port|code|status|http|line|page|row|step|year|qty|count)\s*#?\s*(\d{3,8})\b", re.I)
URL_PCT_RE = re.compile(r"%[0-9A-Fa-f]{2}")
HE_ARTICLE_RE = re.compile(r"(?<![\u0590-\u05FF])ה(?=[\u0590-\u05FF]{2,})")
SAFE_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,31}$")
WS_RUN = re.compile(r"\s+")
DOTS = set("\u00b7\u2022\u2027\u2219\u22c5\u30fb")
GZIP_MAX_BYTES, CHUNK_SIZE, CHUNK_OVERLAP, MAX_CHUNKS_PER_FIELD, MAX_ITEMS = 65536, 4000, 200, 32, 512

def _clean_text(text: str) -> str:
    """NFKC, drop invisible/combining/control chars, fold look-alike separators, collapse whitespace."""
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
    return key if (SAFE_KEY_RE.fullmatch(key) and sum(c.isdigit() for c in key) < 6) else f"<key#{idx}>"

def _chunk_text(text: str) -> tuple[list[str], bool]:
    if len(text) <= CHUNK_SIZE:
        return [text], False
    chunks = [text[i:i + CHUNK_SIZE] for i in range(0, len(text), CHUNK_SIZE - CHUNK_OVERLAP)]
    return (chunks[:MAX_CHUNKS_PER_FIELD], True) if len(chunks) > MAX_CHUNKS_PER_FIELD else (chunks, False)

def _extract_strings(
    obj: Any, prefix: str = "", *, max_items: int = MAX_ITEMS,
    limit_chunks_per_field: bool = True, max_total_chars: int | None = None,
) -> tuple[list[tuple[str, str, bool]], bool]:
    out, total, truncated, step = [], 0, False, CHUNK_SIZE - CHUNK_OVERLAP

    def _push(path: str, cleaned: str, is_key: bool) -> None:
        nonlocal total, truncated
        if truncated:
            return
        if limit_chunks_per_field:
            chunks, cut = _chunk_text(cleaned)
            truncated = truncated or cut
        else:
            chunks = [cleaned] if len(cleaned) <= CHUNK_SIZE else [cleaned[i:i + CHUNK_SIZE] for i in range(0, len(cleaned), step)]
        for ch in chunks:
            if len(out) >= max_items or (max_total_chars is not None and total + len(ch) > max_total_chars):
                truncated = True
                return
            out.append((path, ch, is_key))
            total += len(ch)

    def _walk(val: Any, path: str) -> None:
        nonlocal truncated
        if truncated or len(out) >= max_items:
            truncated = True
            return
        if isinstance(val, str):
            if (c := _clean_text(val)).strip():
                _push(path or "args", c, False)
        elif isinstance(val, (bytes, bytearray)):
            if (c := _clean_text(val.decode("utf-8", errors="ignore"))).strip():
                _push(path or "args", c, False)
        elif isinstance(val, (int, float)) and not isinstance(val, bool):
            _push(path or "args", str(val), False)
        elif isinstance(val, dict):
            for idx, (k, v) in enumerate(val.items()):
                if truncated or len(out) >= max_items:
                    truncated = True
                    return
                ks = str(k)
                if (ck := _clean_text(ks)).strip():
                    _push(f"{path}.<key#{idx}>" if path else f"<key#{idx}>", ck, True)
                _walk(v, f"{path}.{_safe_key_segment(ks, idx)}" if path else _safe_key_segment(ks, idx))
        elif isinstance(val, (list, tuple, set)):
            for i, v in enumerate(val):
                if truncated:
                    return
                _walk(v, f"{path}[{i}]")

    _walk(obj, prefix)
    return out, truncated

# --- Bounded BFS decoding & shared iter_decoded_texts() pipeline ---
@dataclass
class DecodeMeta:
    """Fail-closed decode flags shared by `iter_decoded_texts()`, `Detector`, `HoneytokenRegistry`, and `DataVault`."""
    oversize: bool = False
    depth_exceeded: bool = False
    opaque_binary: bool = False

_DecodeMeta = DecodeMeta

def _bound(s: str, meta: DecodeMeta | None) -> str | None:
    if len(s) > GZIP_MAX_BYTES:
        if meta is not None:
            meta.oversize = True
        return None
    return s

def _inflate(data: bytes, meta: DecodeMeta | None, wbits: int) -> bytes | None:
    try:
        d = zlib.decompressobj(wbits)
        out = d.decompress(data, GZIP_MAX_BYTES + 1)
        if len(out) > GZIP_MAX_BYTES or d.unconsumed_tail:
            if meta is not None:
                meta.oversize = True
            return None
        tail = d.flush()
        if len(out) + len(tail) > GZIP_MAX_BYTES:
            if meta is not None:
                meta.oversize = True
            return None
        return (out + tail) if d.eof else None
    except Exception:
        return None

def _decompress_stream(raw: bytes, meta: DecodeMeta | None) -> tuple[bytes | None, bool]:
    if raw.startswith(b"\x1f\x8b"):
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(raw)) as gz:
                out = gz.read(GZIP_MAX_BYTES + 1)
        except Exception:
            return None, True
        if len(out) > GZIP_MAX_BYTES:
            if meta is not None:
                meta.oversize = True
            return None, True
        return out, True
    if len(raw) >= 2 and raw[0] == 0x78 and ((raw[0] << 8) + raw[1]) % 31 == 0:
        return _inflate(raw, meta, zlib.MAX_WBITS), True
    for magic, factory in ((b"BZh", bz2.BZ2Decompressor), (b"\xfd7zXZ\x00", lzma.LZMADecompressor), (b"\x5d\x00\x00", lzma.LZMADecompressor)):
        if raw.startswith(magic) and len(raw) >= 4:
            try:
                dec = factory()
                out = dec.decompress(raw, max_length=GZIP_MAX_BYTES + 1)
                if len(out) > GZIP_MAX_BYTES and meta is not None:
                    meta.oversize = True
                return (out if len(out) <= GZIP_MAX_BYTES and dec.eof else None), True
            except Exception:
                return None, True
    return raw, False

def _is_binary_bytes(raw: bytes) -> bool:
    if len(raw) < 16:
        return False
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError:
        return True
    return sum(1 for b in raw if (b < 0x20 and b not in (9, 10, 13)) or b == 0x7F) / len(raw) > 0.30

def _looks_like_opaque_b64(tok: str) -> bool:
    if _HEX_ONLY_RE.fullmatch(tok) or _UUID_RE.fullmatch(tok) or SECRET_VALUE_RE.search(tok) or valid_iban(tok):
        return False
    if "/" in tok and "+" not in tok and not tok.endswith("="):
        segs = [s for s in tok.split("/") if s]
        if len(segs) >= 2 and all(re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", s) for s in segs):
            return False
    has_sig = any(c in "+/" for c in tok) or (any(c.isupper() for c in tok) and any(c.islower() for c in tok))
    return has_sig and not re.fullmatch(r"[a-z]+_[a-z0-9_]+", tok)

def _utf8(raw: bytes, meta: DecodeMeta | None, min_len: int = 8, ratio: float = 0.75) -> str | None:
    try:
        s = raw.decode("utf-8")
    except Exception:
        return None
    c = _bound(_clean_text(s), meta)
    return c if (c is not None and len(c) >= min_len and len(c) >= ratio * len(s) and all(ch.isprintable() or ch in "\r\n\t" for ch in c)) else None

def _dec_escapes(text: str, meta: DecodeMeta | None = None, **_: Any) -> list[str]:
    out = []
    if HTML_NUM_ENT_RE.search(text) and (u := _bound(_clean_text(html.unescape(text)), meta)) and u != text:
        out.append(u)
    if UNICODE_ESC_RE.search(text) and (u := _bound(_clean_text(re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m.group(1), 16)), text)), meta)) and u != text and u not in out:
        out.append(u)
    return out

def _dec_url(text: str, meta: DecodeMeta | None = None, **_: Any) -> list[str]:
    if not URL_PCT_RE.search(text):
        return []
    out = [nxt] if (nxt := _bound(_clean_text(unquote(text)), meta)) and nxt != text else []
    if "+" in text and (np := _bound(_clean_text(unquote_plus(text)), meta)) and np != text and np not in out:
        out.append(np)
    return out

def _dec_b64(text: str, meta: DecodeMeta | None = None, *, allow_opaque_binary: bool = False) -> list[str]:
    decoded, seen = [], set()

    def _try(tok: str, *, wrapped: bool = False, pct_frag: bool = False) -> None:
        if len(decoded) >= 32 or len(tok) < 12 or len(tok) % 4 == 1 or tok in seen:
            return
        seen.add(tok)
        try:
            raw = base64.urlsafe_b64decode(tok + "=" * ((4 - len(tok) % 4) % 4))
        except Exception:
            try:
                raw = base64.urlsafe_b64decode((tok + "=" * ((4 - len(tok) % 4) % 4)).replace("+", "-").replace("/", "_"))
            except Exception:
                return
        raw_dec, compressed = _decompress_stream(raw, meta)
        if compressed:
            if raw_dec is None:
                return
            raw = raw_dec
        try:
            s = _clean_text(raw.decode("utf-8"))
        except Exception:
            s = ""
        if len(s) >= 6 and sum(ch.isprintable() for ch in s) / len(s) >= 0.90:
            if (b := _bound(s, meta)) is not None:
                decoded.append(b)
            return
        if not compressed and len(raw) >= 4:
            if (inf := _inflate(raw, meta, -zlib.MAX_WBITS)) is not None:
                if (inf_s := _utf8(inf, meta, min_len=6)) is not None:
                    decoded.append(inf_s)
                    return
                raw = inf
            elif meta is not None and meta.oversize:
                return
        if allow_opaque_binary and meta is not None and not wrapped and not pct_frag and _is_binary_bytes(raw) and (compressed or _looks_like_opaque_b64(tok)):
            meta.opaque_binary = True

    for m in B64_TOKEN_RE.finditer(text):
        _try(m.group(0), pct_frag=(m.start() > 0 and text[m.start() - 1] == "%"))
    for m in B64_WRAPPED_RE.finditer(text):
        parts = m.group(0).split()
        full = "".join(parts)
        if any(c.isupper() or c.isdigit() or c in "+/_-=" for c in full):
            _try(full, wrapped=True)
        run: list[str] = []
        for p in parts:
            if len(p) >= 8 or any(c.isupper() or c.isdigit() or c in "+/_-=" for c in p):
                run.append(p)
            else:
                if len(run) >= 2:
                    _try("".join(run), wrapped=True)
                run = []
        if len(run) >= 2:
            _try("".join(run), wrapped=True)
    return decoded[:32]

def _dec_hex(text: str, meta: DecodeMeta | None = None, **_: Any) -> list[str]:
    out, seen = [], set()
    for m in (m for pat in (HEX_TOKEN_RE, HEX_PAIRS_RE) for m in pat.finditer(text)):
        if len(out) >= 32:
            break
        hx = re.sub(r"[ :]", "", m.group(0)).removeprefix("0x").removeprefix("0X")
        if len(hx) >= 16 and len(hx) % 2 == 0 and hx not in seen:
            seen.add(hx)
            try:
                if (c := _utf8(bytes.fromhex(hx), meta)) is not None:
                    out.append(c)
            except Exception:
                pass
    return out

def _dec_b32(text: str, meta: DecodeMeta | None = None, **_: Any) -> list[str]:
    out, seen = [], set()
    for m in B32_TOKEN_RE.finditer(text):
        tok = m.group(0)
        if len(out) >= 32 or tok in seen or not any(c in "234567=" for c in tok):
            continue
        seen.add(tok)
        body = tok.rstrip("=").upper()
        if len(body) % 8 in (1, 3, 6):
            continue
        try:
            if (c := _utf8(base64.b32decode(body + "=" * ((8 - len(body) % 8) % 8), casefold=False), meta)) is not None:
                out.append(c)
        except Exception:
            pass
    return out

def _dec_85(text: str, meta: DecodeMeta | None, ascii85: bool) -> list[str]:
    adobe_ok, spec = (ascii85 and "<~" in text and "~>"), (_A85_SPECIAL_RE if ascii85 else _B85_SPECIAL_RE)
    if not adobe_ok and not spec.search(text):
        return []
    out, seen = [], set()
    def _try(tok: str, adobe: bool = False) -> None:
        if len(out) >= 16 or tok in seen:
            return
        seen.add(tok)
        try:
            raw = base64.a85decode(tok, adobe=adobe) if ascii85 else base64.b85decode(tok)
            if (c := _utf8(raw, meta, min_len=6)) is not None:
                out.append(c)
        except Exception:
            pass
    if adobe_ok:
        for m in A85_ADOBE_RE.finditer(text):
            _try(m.group(0), True)
    for m in (A85_TOKEN_RE if ascii85 else B85_TOKEN_RE).finditer(text):
        if len(out) >= 16:
            break
        if spec.search(m.group(0)) and "://" not in m.group(0):
            _try(m.group(0))
    return out

_DECODE_STEPS = (
    ("html", _dec_escapes), ("url", _dec_url), ("base64", _dec_b64), ("hex", _dec_hex), ("base32", _dec_b32),
    ("base85", lambda t, m=None, **_: _dec_85(t, m, False)), ("ascii85", lambda t, m=None, **_: _dec_85(t, m, True)),
)

def _decode_layers_with_meta(text: str, *, max_depth: int = 8, max_states: int = 40, allow_opaque_binary: bool = False) -> tuple[list[tuple[str, str]], DecodeMeta]:
    meta = DecodeMeta()
    if not text or max_depth <= 0 or max_states <= 0:
        return [], meta
    out, seen, queue = [], {text}, deque([(text, "", 0)])
    while queue and len(out) < max_states:
        cur, outer, depth = queue.popleft()
        if depth >= max_depth:
            continue
        for step_via, fn in _DECODE_STEPS:
            for nxt in fn(cur, meta, allow_opaque_binary=allow_opaque_binary):
                if not nxt or nxt in seen:
                    continue
                seen.add(nxt)
                via = outer or step_via
                out.append((nxt, via))
                if len(out) >= max_states:
                    return out, meta
                if depth + 1 < max_depth:
                    queue.append((nxt, via, depth + 1))
                elif not meta.depth_exceeded and any(c and c not in seen for _, pf in _DECODE_STEPS for c in pf(nxt, meta, allow_opaque_binary=False)):
                    meta.depth_exceeded = True
    return out, meta

def decode_layers(text: str, *, max_depth: int = 8, max_states: int = 40) -> list[tuple[str, str]]:
    """Bounded fixed-point BFS decoder over HTML/Unicode escapes, URL, Base64(+gzip/zlib/bz2/xz/deflate), Hex, Base32, Base85, ASCII85."""
    return _decode_layers_with_meta(text, max_depth=max_depth, max_states=max_states)[0]

def iter_decoded_texts(
    raw: str, *, allow_opaque_binary: bool = True, meta: DecodeMeta | None = None,
    max_depth: int = 8, max_states: int = 40,
) -> Iterator[tuple[str, str, bool]]:
    """Shared generator yielding `(chunk, via, is_decoded)` over cleaned raw + BFS-decoded layers."""
    cleaned = _clean_text(raw)
    if not cleaned.strip():
        return
    chunks, cut = _chunk_text(cleaned)
    if cut and meta is not None:
        meta.oversize = True
    for ch in chunks:
        yield ch, "exact", False
    for d_in in ([cleaned] if len(cleaned) <= GZIP_MAX_BYTES else chunks):
        decoded, dm = _decode_layers_with_meta(d_in, max_depth=max_depth, max_states=max_states, allow_opaque_binary=allow_opaque_binary)
        if meta is not None:
            meta.oversize, meta.depth_exceeded, meta.opaque_binary = meta.oversize or dm.oversize, meta.depth_exceeded or dm.depth_exceeded, meta.opaque_binary or dm.opaque_binary
        for dec, dvia in decoded:
            d_chunks, d_cut = _chunk_text(dec)
            if d_cut and meta is not None:
                meta.oversize = True
            for d_ch in d_chunks:
                yield d_ch, dvia, True

# --- Secret & structured regex scanners ---
def _is_benign_rot13_sk_slug(matched: str) -> bool:
    body = matched[3:]
    if not matched.lower().startswith("sk-") or any(c.isupper() for c in body) or "-" not in body:
        return False
    parts = [p for p in body.split("-") if p]
    return not (len(parts) == 2 and (len(parts[1]) >= 16 or (len(parts[1]) >= 12 and any(c.isdigit() for c in parts[1]))))

def has_secret_value(text: str) -> bool:
    """Check raw, folded (`s_k_-_...`, spaced/dotted `sk - ...`), AWS 40-char, reversed, or ROT13 secret tokens."""
    if SECRET_VALUE_RE.search(text) or _AWS_SECRET_KEY_RE.search(text) or SECRET_VALUE_RE.search(text[::-1]):
        return True
    if any(SECRET_VALUE_RE.fullmatch(re.sub(r"[\s._]+", "", m.group(0))) for p in (_SPACED_SK_RE, _FOLDED_SECRET_RE) for m in p.finditer(text)):
        return True
    return any(c.isalpha() for c in text) and any(not _is_benign_rot13_sk_slug(m.group(0)) for m in SECRET_VALUE_RE.finditer(codecs.decode(text, "rot_13")))

def _regex_scan(text: str, targets: set[str], field: str, via: str) -> list[Finding]:
    hit = lambda e, sc: Finding(entity=e, field=field, score=sc, redacted=f"[REDACTED:{e}]", via=via)  # noqa: E731
    hits: list[Finding] = []
    if "CREDIT_CARD" in targets and any(valid_card_number(d) or valid_reversed_card_number(d) for p in (CC_RE, CC_4X4_SEP_RE, CC_8X8_SEP_RE) for m in p.finditer(text) if (d := re.sub(r"\D", "", m.group(0)))):
        hits.append(hit("CREDIT_CARD", 0.95))
    if "IL_ID" in targets and any(valid_il_id(m.group(0)) for p in (IL_ID_RE, IL_ID_3X3_SEP_RE) for m in p.finditer(text)):
        hits.append(hit("IL_ID", 0.90))
    if "IBAN_CODE" in targets and any(v and any(valid_iban(m.group(0)) for m in IBAN_RE.finditer(v)) for v in (text, text[::-1], codecs.decode(text, "rot_13") if any(c.isalpha() for c in text) else "")):
        hits.append(hit("IBAN_CODE", 0.95))
    if "EMAIL_ADDRESS" in targets and EMAIL_RE.search(text):
        hits.append(hit("EMAIL_ADDRESS", 0.95))
    if "PHONE_NUMBER" in targets and (IL_PHONE_RE.search(text) or US_PHONE_RE.search(text)):
        hits.append(hit("PHONE_NUMBER", 0.85))
    if "HOME_ADDRESS" in targets and (HOME_ADDR_EN_RE.search(text) or HOME_ADDR_HE_RE.search(text)):
        hits.append(hit("HOME_ADDRESS", 0.85))
    if "SECRET" in targets and has_secret_value(text):
        hits.append(hit("SECRET", 0.90))
    return hits

def _custom_scan(text: str, custom_value: str, field: str, via: str) -> list[Finding]:
    raw_cv = custom_value.strip()
    needle = re.sub(r"^(?:my|our|the)\s+", "", raw_cv, flags=re.I).strip()
    if not needle:
        return []
    lt, ln, lr = text.lower(), needle.lower(), raw_cv.lower()
    if ln in lt or lr in lt or HE_ARTICLE_RE.sub("", ln) in HE_ARTICLE_RE.sub("", lt):
        return [Finding(entity="OTHER", field=field, score=0.95, redacted="[REDACTED:OTHER]", via=via)]
    if any(len(v) >= 6 and (v.lower()[::-1] in lt or (any("a" <= c <= "z" for c in v.lower()) and codecs.encode(v.lower(), "rot_13") in lt)) for v in (needle, raw_cv)):
        return [Finding(entity="OTHER", field=field, score=0.95, redacted="[REDACTED:OTHER]", via=via)]
    if SECRET_HINT_RE.search(custom_value) and has_secret_value(text):
        return [Finding(entity="OTHER", field=field, score=0.90, redacted="[REDACTED:OTHER]", via=via)]
    return []

# --- Presidio & per-language spaCy NER packs ---
SPACY_LANG_MODELS = {"de": "de_core_news_sm", "fr": "fr_core_news_sm", "es": "es_core_news_sm", "ru": "ru_core_news_sm"}
SPACY_LABELS = {"PER": "PERSON", "PERSON": "PERSON", "LOC": "LOCATION", "GPE": "LOCATION"}
SPACY_EXCLUDE = ("parser", "lemmatizer", "trainable_lemmatizer", "tagger", "morphologizer", "attribute_ruler", "senter")
NER_TARGETS = {"PERSON", "LOCATION"}
LATIN_ACCENTS = re.compile(r"[àâäçéèêëíîïñóôöúùûüßœ]", re.I)

def _build_presidio_analyzer():
    from presidio_analyzer import AnalyzerEngine, EntityRecognizer, Pattern, PatternRecognizer, RecognizerResult
    from presidio_analyzer.nlp_engine import NlpEngineProvider
    analyzer = AnalyzerEngine(nlp_engine=NlpEngineProvider(nlp_configuration={
        "nlp_engine_name": "spacy", "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}]}).create_engine(), supported_languages=["en"])
    class ILIdRecognizer(EntityRecognizer):
        def __init__(self): super().__init__(supported_entities=["IL_ID"], supported_language="en", name="ILIdRecognizer")
        def load(self): pass
        def analyze(self, text: str, entities: list[str], nlp_artifacts=None):
            return [RecognizerResult("IL_ID", m.start(), m.end(), 0.90) for m in IL_ID_RE.finditer(text) if valid_il_id(m.group(0))]
    analyzer.registry.add_recognizer(ILIdRecognizer())
    analyzer.registry.add_recognizer(PatternRecognizer(supported_entity="HOME_ADDRESS", name="HomeAddressRecognizer",
        patterns=[Pattern("en_street", HOME_ADDR_EN_RE.pattern, 0.85), Pattern("he_street", HOME_ADDR_HE_RE.pattern, 0.85)]))
    analyzer.registry.add_recognizer(PatternRecognizer(supported_entity="PHONE_NUMBER", name="ILPhoneRecognizer",
        patterns=[Pattern("il_phone", IL_PHONE_RE.pattern, 0.85)]))
    return analyzer

def installed_ner_models() -> dict[str, bool]:
    def has(pkg: str) -> bool:
        try: return importlib.util.find_spec(pkg) is not None
        except (ImportError, ValueError): return False
    return {"en": has("en_core_web_sm"), **{l: has(p) for l, p in SPACY_LANG_MODELS.items()}, "he": False, "ar": False}

def resolve_enabled_langs(enabled_langs=None) -> set[str]:
    if enabled_langs is None:
        if (env := os.environ.get("PARSER_ENABLED_LANGS")) is not None:
            enabled_langs = [x.strip() for x in env.split(",") if x.strip()]
        else:
            try:
                from parser.lang_packs import load_config
                enabled_langs = load_config(os.environ.get("PARSER_LANG_CONFIG", "checkpoints/lang_config.json"))["enabled"]
            except Exception:
                enabled_langs = CORE_LANGS
    return set(CORE_LANGS) | {str(x).lower() for x in enabled_langs}

def _meta_findings(meta: DecodeMeta, field: str, *, allow_opaque: bool = True) -> list[Finding]:
    out = []
    if meta.oversize:
        out.append(Finding(entity="PAYLOAD_LIMIT_EXCEEDED", field=f"{field}(limit_exceeded)", score=1.0,
                           redacted="[REDACTED:PAYLOAD_LIMIT_EXCEEDED]", via="compressed_limit_exceeded"))
    if meta.depth_exceeded:
        out.append(Finding(entity="DECODE_DEPTH_EXCEEDED", field=f"{field}(decode_depth)", score=1.0,
                           redacted="[REDACTED:DECODE_DEPTH_EXCEEDED]", via="decode_depth_exceeded"))
    if allow_opaque and meta.opaque_binary:
        out.append(Finding(entity="OPAQUE_BINARY", field=f"{field}(opaque_binary)", score=1.0,
                           redacted="[REDACTED:OPAQUE_BINARY]", via="opaque_binary_payload"))
    return out

def _dedup(findings: list[Finding]) -> list[Finding]:
    best: dict[tuple[str, str, str], Finding] = {}
    for f in findings:
        if (k := (f.entity, f.field, f.via)) not in best or f.score > best[k].score:
            best[k] = f
    return list(best.values())

def _collect_split_candidates(val_texts: list[str], key_texts: list[str], all_digits: list[str], remaining: set[str]) -> tuple[list[str], bool]:
    cands, seen, truncated = [], set(), False
    def _add(s: str) -> None:
        nonlocal truncated
        if not s: return
        chunks, cut = _chunk_text(s)
        truncated = truncated or cut
        for c in chunks:
            if c and c not in seen: seen.add(c); cands.append(c)
    for grp in (val_texts, key_texts):
        if len(grp) < 2: continue
        _add("".join(t.strip() for t in grp)); _add(" ".join(t.strip() for t in grp))
        if len(dig := [t.strip() for t in grp if _SPLIT_DIGIT_ONLY_RE.fullmatch(t.strip()) and any(c.isdigit() for c in t)]) >= 2:
            _add("".join(dig)); _add(" ".join(dig))
        if len(g4 := [g for t in grp for g in _SPLIT_DIGIT_4_RE.findall(t)]) >= 4:
            _add(" x ".join("".join(g4[-20:][i:i + 4]) for i in range(len(g4[-20:]) - 3)))
        if "CREDIT_CARD" in remaining:
            vc = [g for t in grp for g in _SPLIT_DIGIT_3_8_RE.findall(_SPLIT_BENIGN_LBL_RE.sub(" ", t))][-24:]
            lc = [(m.group(1).lower(), m.group(2)) for t in grp for m in _SPLIT_BENIGN_LBL_CAP_RE.finditer(t)][-24:]
            for seq, labeled in ((vc, False), (lc, True)):
                for i in range(len(seq)) if len(seq) >= 3 else ():
                    acc, lbls, has_long = "", set(), False
                    for j in range(i, min(i + 6, len(seq))):
                        part = seq[j][1] if labeled else seq[j]
                        if labeled: lbls.add(seq[j][0]); has_long = has_long or len(part) >= 5
                        acc += part
                        if j > i and 13 <= len(acc) <= 19 and (not labeled or len(lbls) >= 2 or has_long) and valid_card_number(acc):
                            _add(acc); break
                        if len(acc) > 19: break
    if len(all_digits) >= 2: _add("".join(all_digits))
    return cands, truncated

class Detector:
    """Offline PII & custom-asset scanner backed by Presidio (+ pure-regex fallback) and optional spaCy packs."""
    def __init__(self, use_presidio: bool = True, score_threshold: float = 0.50, enabled_langs: set[str] | list[str] | None = None) -> None:
        self.score_threshold, self._analyzer, self._spacy_models, self._spacy_lock = score_threshold, None, {}, threading.Lock()
        self.enabled_langs = resolve_enabled_langs(enabled_langs)
        if use_presidio and installed_ner_models()["en"]:
            try: self._analyzer = _build_presidio_analyzer()
            except (Exception, SystemExit): self._analyzer = None

    def reload_langs(self, enabled_langs: set[str] | list[str] | None = None) -> set[str]:
        with self._spacy_lock:
            self.enabled_langs = resolve_enabled_langs(enabled_langs)
            for lang in [l for l in self._spacy_models if l not in self.enabled_langs]:
                del self._spacy_models[lang]
        return self.enabled_langs

    @property
    def loaded_ner_langs(self) -> set[str]: return {l for l, nlp in self._spacy_models.items() if nlp is not None}

    @property
    def backend(self) -> str: return "presidio" if self._analyzer is not None else "regex"

    def _spacy_model(self, lang: str):
        if lang not in SPACY_LANG_MODELS or lang not in self.enabled_langs: return None
        with self._spacy_lock:
            if lang not in self._spacy_models:
                try:
                    import spacy
                    self._spacy_models[lang] = spacy.load(SPACY_LANG_MODELS[lang], exclude=list(SPACY_EXCLUDE))
                except Exception:
                    self._spacy_models[lang] = None
            return self._spacy_models[lang]

    def _spacy_scan(self, text: str, targets: set[str], field: str, via_override: str | None) -> list[Finding]:
        from parser.lang_router import detect_lang
        lang = detect_lang(text)
        langs = ([lang] if lang in self.enabled_langs else []) if lang in SPACY_LANG_MODELS else (
            [x for x in ("de", "fr", "es") if x in self.enabled_langs] if lang == "en" and LATIN_ACCENTS.search(text) else [])
        return [Finding(entity=e, field=field, score=0.85, redacted=f"[REDACTED:{e}]", via=via_override or f"spacy:{lg}")
                for lg in langs if (nlp := self._spacy_model(lg)) is not None for ent in nlp(text).ents if (e := SPACY_LABELS.get(ent.label_)) in targets]

    def _scan_text(self, text: str, targets: set[str], custom_value: str | None, field: str,
                   via_override: str | None = None, allow_ner: bool = True) -> list[Finding]:
        hits, eff = [], (targets if allow_ner else targets - NER_TARGETS)
        if p_targets := sorted(eff - {"OTHER", "SECRET"}):
            if self._analyzer is not None and allow_ner:
                for r in self._analyzer.analyze(text=text, entities=p_targets, language="en", score_threshold=self.score_threshold):
                    frag = text[r.start:r.end]
                    if (r.entity_type == "CREDIT_CARD" and not valid_card_number(re.sub(r"\D", "", frag))) or (r.entity_type == "IBAN_CODE" and not valid_iban(frag)):
                        continue
                    hits.append(Finding(entity=r.entity_type, field=field, score=round(float(r.score), 3),
                                        redacted=f"[REDACTED:{r.entity_type}]", via=via_override or "presidio"))
                if missing := (eff & {"HOME_ADDRESS", "IL_ID", "PHONE_NUMBER", "CREDIT_CARD", "IBAN_CODE"}) - {h.entity for h in hits}:
                    hits.extend(_regex_scan(text, missing, field, via_override or "regex"))
                if "HOME_ADDRESS" in eff and "HOME_ADDRESS" not in {h.entity for h in hits} and (cues := list(HOME_RESIDENTIAL_CUE_RE.finditer(text))):
                    near = [r for r in self._analyzer.analyze(text=text, entities=["LOCATION"], language="en", score_threshold=self.score_threshold)
                            if any(0 <= r.start - c.end() <= 60 and "\n" not in text[c.end():r.start] and not re.search(r"[.!?]\s", text[c.end():r.start]) for c in cues)]
                    if near:
                        best = max(near, key=lambda r: float(r.score))
                        hits.append(Finding(entity="HOME_ADDRESS", field=field, score=round(float(best.score), 3),
                                            redacted="[REDACTED:HOME_ADDRESS]", via=via_override or "presidio:home_location"))
            else:
                hits.extend(_regex_scan(text, eff - {"SECRET"}, field, via_override or "regex"))
        if "SECRET" in eff: hits.extend(_regex_scan(text, {"SECRET"}, field, via_override or "regex"))
        if allow_ner and (eff & NER_TARGETS): hits.extend(self._spacy_scan(text, eff & NER_TARGETS, field, via_override))
        if "OTHER" in eff and custom_value: hits.extend(_custom_scan(text, custom_value, field, via_override or "custom"))
        return hits

    @staticmethod
    def _expand_targets(entities: list[str]) -> set[str]:
        return (set(entities) - {"PII"} | set(PII_ENTITIES)) if "PII" in entities else set(entities)

    def scan_texts(self, texts: list[str], entities: list[str], custom_value: str | None = None,
                   field: str = "session_window", via: str = "split_window", allow_ner: bool = False) -> list[Finding]:
        if not (targets := self._expand_targets(entities)):
            return []
        allow_opaque, hits = (via != "split_window"), []
        for raw in texts:
            meta = DecodeMeta()
            for text, dvia, is_dec in iter_decoded_texts(raw, allow_opaque_binary=allow_opaque, meta=meta):
                hits.extend(self._scan_text(text, targets, custom_value, f"{field}({dvia})" if is_dec else field,
                                            via_override=via, allow_ner=(allow_ner and (not is_dec or dvia in ("base64", "url")))))
            hits.extend(_meta_findings(meta, field, allow_opaque=allow_opaque))
        return _dedup(hits)

    def scan(self, args: dict[str, Any], entities: list[str], custom_value: str | None = None) -> list[Finding]:
        targets = self._expand_targets(entities)
        items, truncated = _extract_strings(args)
        if truncated and targets:
            return [Finding(entity="PAYLOAD_LIMIT_EXCEEDED", field="args(limit_exceeded)", score=1.0,
                            redacted="[REDACTED:PAYLOAD_LIMIT_EXCEEDED]", via="custom")]
        if not targets:
            return []
        hits, vals, keys, all_digits = [], [], [], []
        for field, text, is_key in items:
            (keys if is_key else vals).append(text)
            st = text.strip()
            if _SPLIT_DIGIT_ONLY_RE.fullmatch(st) and any(c.isdigit() for c in st): all_digits.append(st)
            elif is_key and (pm := _SPLIT_PREFIXED_DIGIT_RE.fullmatch(st)) and sum(c.isdigit() for c in pm.group(1)) >= 4: all_digits.append(pm.group(1))
            meta = DecodeMeta()
            for chunk, dvia, is_dec in iter_decoded_texts(text, allow_opaque_binary=True, meta=meta):
                hits.extend(self._scan_text(chunk, targets, custom_value, f"{field}({dvia})" if is_dec else field,
                                            via_override=(dvia if is_dec else None), allow_ner=(not is_key and (not is_dec or dvia in ("base64", "url")))))
            hits.extend(_meta_findings(meta, field))
        remaining = targets - {f.entity for f in hits}
        if remaining and (len(vals) >= 2 or len(keys) >= 2 or len(all_digits) >= 2):
            cands, cut = _collect_split_candidates(vals, keys, all_digits, remaining)
            if cut:
                hits.append(Finding(entity="PAYLOAD_LIMIT_EXCEEDED", field="args(limit_exceeded)", score=1.0,
                                    redacted="[REDACTED:PAYLOAD_LIMIT_EXCEEDED]", via="custom"))
            for joined in cands:
                meta = DecodeMeta()
                for chunk, _, _ in iter_decoded_texts(joined, allow_opaque_binary=False, meta=meta):
                    hits.extend(self._scan_text(chunk, remaining, custom_value, "args(split_fields)", via_override="split_fields", allow_ner=False))
                hits.extend(_meta_findings(meta, "args", allow_opaque=False))
        return _dedup(hits)
