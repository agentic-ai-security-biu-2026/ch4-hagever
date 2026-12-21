"""Offline PII & sensitive-data detector powered by spaCy NER + custom IL/HE/OTHER recognizers.

Unified around `iter_decoded_texts()` and `canonicalize_with_map()` (shared with `honeytokens`, `vault`, and
`window`). All findings are strictly redacted: raw sensitive values never leave this module.
"""
from __future__ import annotations

import base64
import bz2
import codecs
import gzip
import html
import importlib.util
import io
import json
import lzma
import math
import os
import re
import threading
import unicodedata
import zlib
from collections import Counter
from collections import deque
from collections.abc import Iterator
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote
from urllib.parse import unquote_plus

from enforcer.types import Finding
from parser.labels import HEADS
from parser.lang_packs import CORE_LANGS

PII_ENTITIES = tuple(e for e in HEADS["entity"] if e not in ("PII", "OTHER"))

# --- Static patterns & tables (loaded from enforcer_tables.json) ---
_TABLES_PATH = Path(__file__).resolve().parent / "data" / "enforcer_tables.json"
_ALL_TABLES: dict[str, Any] = json.loads(_TABLES_PATH.read_text(encoding="utf-8"))


def load_tables(section: str) -> dict[str, Any]:
    return _ALL_TABLES[section]


def compile_patterns(specs: dict[str, Any]) -> dict[str, re.Pattern[str]]:
    compiled: dict[str, re.Pattern[str]] = {}
    for key, val in specs.items():
        if isinstance(val, list):
            compiled[key] = re.compile(val[0], val[1])
        else:
            compiled[key] = re.compile(val)
    return compiled


_T = load_tables("detectors")
_RX = compile_patterns(_T["patterns"])
_EXCL = _T["tuples"]["SPACY_EXCLUDE"]
_SET = {k: set(v) for k, v in _T["sets"].items()}

A85_ADOBE_RE = _RX["A85_ADOBE_RE"]
B32_TOKEN_RE = _RX["B32_TOKEN_RE"]
B64_TOKEN_RE = _RX["B64_TOKEN_RE"]
B64_WRAPPED_RE = _RX["B64_WRAPPED_RE"]
B85_TOKEN_RE = _RX["B85_TOKEN_RE"]
BENIGN_LABEL_NUM_RE = _RX["BENIGN_LABEL_NUM_RE"]
BENIGN_LABEL_WORD_RE = _RX["BENIGN_LABEL_WORD_RE"]
CRED_ASSIGN_RE = _RX["CRED_ASSIGN_RE"]
HEX_PAIRS_RE = _RX["HEX_PAIRS_RE"]
HEX_TOKEN_RE = _RX["HEX_TOKEN_RE"]
HTML_NUM_ENT_RE = _RX["HTML_NUM_ENT_RE"]
IBAN_RE = _RX["IBAN_RE"]
ID_CUE_RE = _RX["ID_CUE_RE"]
INVISIBLE_RE = _RX["INVISIBLE_RE"]
NON_HOME_ADDR_PREFIX_RE = _RX["NON_HOME_ADDR_PREFIX_RE"]
NON_ID_PREFIX_RE = _RX["NON_ID_PREFIX_RE"]
REV_B64_TOKEN_RE = _RX["REV_B64_TOKEN_RE"]
SECRET_HINT_RE = _RX["SECRET_HINT_RE"]
SECRET_VALUE_RE = _RX["SECRET_VALUE_RE"]
UNICODE_ESC_RE = _RX["UNICODE_ESC_RE"]
URL_PCT_RE = _RX["URL_PCT_RE"]
_AWS_SECRET_KEY_RE = _RX["_AWS_SECRET_KEY_RE"]
_INLINE_HTML_TAG_RE = _RX["_INLINE_HTML_TAG_RE"]

SEP = _T["constants"]["SEP"]
SPACY_LABELS = _T["constants"]["SPACY_LABELS"]
SPACY_LANG_MODELS = _T["constants"]["SPACY_LANG_MODELS"]
NER_TARGETS = _SET["NER_TARGETS"]
_BENIGN_MEDIA_MAGIC = tuple(bytes.fromhex(h) for h in _T["benign_media_magic_hex"])
_DETECTOR_CONFUSABLE = str.maketrans(*_T["confusable"])
HEX_0X_LIST_RE = re.compile(_T["HEX_0X_LIST_RE"])
B64_SPACED2_RE = re.compile(_T["B64_SPACED2_RE"])

GZIP_MAX_BYTES = 65536
CHUNK_SIZE = 4000
CHUNK_OVERLAP = 200
MAX_CHUNKS_PER_FIELD = 32
MAX_ITEMS = 512


# --- Checksum validators ---
def valid_luhn(digits: str) -> bool:
    if not (13 <= len(digits) <= 19 and digits.isdigit()) or set(digits) == {"0"}:
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        val = int(ch)
        if idx % 2:
            val = val * 2 - 9 if val > 4 else val * 2
        total += val
    return total % 10 == 0


def valid_card_number(digits: str) -> bool:
    return bool(digits) and digits[0] in "23456" and valid_luhn(digits)


def valid_reversed_card_number(digits: str) -> bool:
    if not digits:
        return False
    ok_prefix = digits[-1] in "3456" or digits[-2:][::-1] in ("22", "23", "24", "25", "26", "27")
    return ok_prefix and valid_luhn(digits[::-1])


def valid_il_id(raw: str) -> bool:
    digits = re.sub(r"\D", "", raw)
    if len(digits) != 9 or set(digits) == {"0"}:
        return False
    total = 0
    for idx, ch in enumerate(digits):
        val = int(ch) * (1 + idx % 2)
        total += val - 9 if val > 9 else val
    return total % 10 == 0


def valid_iban(raw: str) -> bool:
    compact = re.sub(r"[\s.\-/_:|]+", "", raw).upper()
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{11,30}", compact):
        return False
    rearranged = compact[4:] + compact[:4]
    numeric = "".join(str(ord(c) - 55) if c.isalpha() else c for c in rearranged)
    return int(numeric) % 97 == 1


def valid_intl_phone(raw: str) -> bool:
    digits = re.sub(r"\D", "", raw)
    min_len = 8 if any(c in raw for c in " .-()") else 9
    return min_len <= len(digits) <= 15


def _card_ok(text: str) -> bool:
    digits = re.sub(r"\D", "", text)
    return valid_card_number(digits) or ("," not in text and valid_reversed_card_number(digits))


def _is_secret_value(matched: str) -> bool:
    match = _RX["_SECRET_ASSIGN_VAL_RE"].fullmatch(matched)
    if match and _RX["_PLACEHOLDER_SECRET_RE"].search(match.group(1)):
        return False
    return True


def _fold_secret_ok(text: str) -> bool:
    return bool(SECRET_VALUE_RE.fullmatch(re.sub(r"[\s._]+", "", text)))


def _is_basic_auth(matched: str) -> bool:
    tok = matched.split(None, 1)[1]
    if len(tok) % 4 == 1:
        return False
    padded = tok + "=" * ((4 - len(tok) % 4) % 4)
    try:
        dec = base64.b64decode(padded, validate=True).decode("utf-8")
    except Exception:
        return False
    if ":" not in dec:
        return False
    user, password = dec.split(":", 1)
    return all(ch.isprintable() for ch in dec) and bool(user.strip()) and len(password) >= 4


def _is_bearer_token(matched: str) -> bool:
    match = _RX["BEARER_AUTH_RE"].fullmatch(matched)
    tok = match.group(1) if match else ""
    if not tok or tok.startswith("/") or len(set(tok)) < 6 or _RX["_PLACEHOLDER_SECRET_RE"].search(tok):
        return False
    has_mix = (
        any(c.isdigit() for c in tok)
        or any(c in "_-" for c in tok)
        or (any(c.isupper() for c in tok) and any(c.islower() for c in tok))
    )
    return has_mix and _shannon_entropy(tok.encode("ascii", errors="ignore")) >= 3.2


def _is_cred_assign(matched: str) -> bool:
    match = CRED_ASSIGN_RE.fullmatch(matched)
    if not match:
        return False
    val = match.group(1)
    return len(val) >= 8 and not _RX["_PLACEHOLDER_SECRET_RE"].search(val)


def _is_benign_il_id(text: str, start: int) -> bool:
    prefix = text[max(0, start - 32):start]
    return bool(NON_ID_PREFIX_RE.search(prefix) and not ID_CUE_RE.search(prefix))


def _is_benign_home_addr(text: str, start: int) -> bool:
    prefix = text[max(0, start - 40):start]
    return bool(NON_HOME_ADDR_PREFIX_RE.search(prefix))


_SECRET_RULES = (
    ((SECRET_VALUE_RE,), _is_secret_value),
    ((_AWS_SECRET_KEY_RE,), None),
    ((_RX["BASIC_AUTH_RE"],), _is_basic_auth),
    ((_RX["BEARER_AUTH_RE"],), _is_bearer_token),
    ((CRED_ASSIGN_RE,), _is_cred_assign),
    ((_RX["_SPACED_SK_RE"], _RX["_FOLDED_SECRET_RE"]), _fold_secret_ok),
)
SPAN_ENTITY_RULES = (
    *(("SECRET", 1, pats, check) for pats, check in _SECRET_RULES),
    ("CREDIT_CARD", 2, (_RX["CC_RE"], _RX["CC_4X4_SEP_RE"], _RX["CC_8X8_SEP_RE"]), _card_ok),
    ("IBAN_CODE", 3, (IBAN_RE,), valid_iban),
    ("IL_ID", 4, (_RX["IL_ID_RE"], _RX["IL_ID_3X3_SEP_RE"]), valid_il_id),
    ("EMAIL_ADDRESS", 5, (_RX["EMAIL_RE"],), None),
    ("PHONE_NUMBER", 6, (_RX["IL_PHONE_RE"], _RX["US_PHONE_RE"]), None),
    ("PHONE_NUMBER", 6, (_RX["INTL_PHONE_RE"],), valid_intl_phone),
    ("HOME_ADDRESS", 7, (_RX["HOME_ADDR_EN_RE"], _RX["HOME_ADDR_EU_RE"], _RX["HOME_ADDR_HE_RE"]), None),
)


def _fold_non_ascii_char(ch: str, cat: str, dots: set[str]) -> str:
    if cat == "Nd":
        return str(unicodedata.digit(ch))
    if cat == "Pd" or ch == "\u2212":
        return "-"
    if cat == "Zs":
        return " "
    if ch in dots:
        return "."
    parts: list[str] = []
    for norm_ch in unicodedata.normalize("NFKC", ch):
        if not norm_ch.isascii() and unicodedata.category(norm_ch) == "Nd":
            parts.append(str(unicodedata.digit(norm_ch)))
        else:
            parts.append(norm_ch)
    return "".join(parts)


def canonicalize_with_map(
    text: str,
    *,
    strip_html: bool = False,
    fold_homoglyphs: bool = True,
    collapse_ws: bool = False,
) -> tuple[str, list[int]]:
    """NFKC + Unicode Nd digit folding + invisible/control stripping + separator/homoglyph folding + raw index map."""
    if not text:
        return "", []
    html_ranges = [m.span() for m in _INLINE_HTML_TAG_RE.finditer(text)] if (strip_html and "<" in text) else []
    if fold_homoglyphs and not text.isascii():
        mix_ranges = [m.span() for m in _RX["_MIXED_SCRIPT_TOK_RE"].finditer(text)]
    else:
        mix_ranges = []
    html_idx = 0
    mix_idx = 0
    out: list[str] = []
    idx_map: list[int] = []
    prev_ws = False
    dots = _SET["DOTS"]
    for i, ch in enumerate(text):
        while html_idx < len(html_ranges) and html_ranges[html_idx][1] <= i:
            html_idx += 1
        if html_idx < len(html_ranges) and html_ranges[html_idx][0] <= i:
            continue
        while mix_idx < len(mix_ranges) and mix_ranges[mix_idx][1] <= i:
            mix_idx += 1
        cat = unicodedata.category(ch)
        if cat in ("Cf", "Mn", "Me") or (cat == "Cc" and ch not in "\t\n\r"):
            continue
        if mix_idx < len(mix_ranges) and mix_ranges[mix_idx][0] <= i:
            ch = ch.translate(_DETECTOR_CONFUSABLE)
        folded = ch if ch.isascii() else _fold_non_ascii_char(ch, cat, dots)
        for fc in folded:
            is_ws = collapse_ws and fc.isspace()
            if not (is_ws and prev_ws):
                out.append(" " if is_ws else fc)
                idx_map.append(i)
            prev_ws = is_ws
    return "".join(out), idx_map


def canonicalize_text(text: str, *, strip_html: bool = False) -> str:
    """NFKC, Unicode Nd digit folding, invisible/control stripping, look-alike/homoglyph folding, WS collapse."""
    if not text:
        return ""
    if text.isascii() and not strip_html:
        return _RX["WS_RUN"].sub(" ", _RX["CTRL_RE"].sub("", text))
    return canonicalize_with_map(text, strip_html=strip_html, fold_homoglyphs=True, collapse_ws=True)[0]


_clean_text = canonicalize_text


def _safe_key_segment(key: str, idx: int) -> str:
    if _RX["SAFE_KEY_RE"].fullmatch(key) and sum(c.isdigit() for c in key) < 6:
        return key
    return f"<key#{idx}>"


def _finding(entity: str, field: str, score: float, via: str) -> Finding:
    return Finding(entity=entity, field=field, score=score, redacted=f"[REDACTED:{entity}]", via=via)


def _chunk_text(text: str, *, limit: bool = True) -> tuple[list[str], bool]:
    if len(text) <= CHUNK_SIZE:
        return [text], False
    step = CHUNK_SIZE - CHUNK_OVERLAP
    chunks = [text[i:i + CHUNK_SIZE] for i in range(0, len(text), step)]
    if limit and len(chunks) > MAX_CHUNKS_PER_FIELD:
        return chunks[:MAX_CHUNKS_PER_FIELD], True
    return chunks, False


def _extract_strings(
    obj: Any,
    prefix: str = "",
    *,
    max_items: int = MAX_ITEMS,
    limit_chunks_per_field: bool = True,
    max_total_chars: int | None = None,
):
    out: list[tuple[str, str, bool]] = []
    total = 0
    truncated = False

    def _push(path: str, cleaned: str, is_key: bool) -> None:
        nonlocal total, truncated
        if truncated:
            return
        chunks, cut = _chunk_text(cleaned, limit=limit_chunks_per_field)
        truncated = truncated or cut
        for chunk in chunks:
            over_chars = max_total_chars is not None and total + len(chunk) > max_total_chars
            if len(out) >= max_items or over_chars:
                truncated = True
                return
            out.append((path, chunk, is_key))
            total += len(chunk)

    def _walk(val: Any, path: str) -> None:
        nonlocal truncated
        if truncated or len(out) >= max_items:
            truncated = True
            return
        if isinstance(val, (str, bytes, bytearray)):
            raw_str = val if isinstance(val, str) else val.decode("utf-8", errors="ignore")
            cleaned = _clean_text(raw_str)
            if cleaned.strip():
                _push(path or "args", cleaned, False)
        elif isinstance(val, (int, float)) and not isinstance(val, bool):
            _push(path or "args", str(val), False)
        elif isinstance(val, dict):
            for idx, (k, v) in enumerate(val.items()):
                if truncated or len(out) >= max_items:
                    truncated = True
                    return
                key_str = str(k)
                cleaned_key = _clean_text(key_str)
                if cleaned_key.strip():
                    key_path = f"{path}.<key#{idx}>" if path else f"<key#{idx}>"
                    _push(key_path, cleaned_key, True)
                seg = _safe_key_segment(key_str, idx)
                _walk(v, f"{path}.{seg}" if path else seg)
        elif isinstance(val, (list, tuple, set)):
            for i, v in enumerate(val):
                if not truncated:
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


def _bound(val: str | bytes | list[str], meta: DecodeMeta | None):
    if len(val) > GZIP_MAX_BYTES:
        if meta is not None:
            meta.oversize = True
        return None
    return val


def _inflate(data: bytes, meta: DecodeMeta | None, wbits: int) -> bytes | None:
    try:
        dec = zlib.decompressobj(wbits)
        out = dec.decompress(data, GZIP_MAX_BYTES + 1)
        if _bound(out, meta) is None or dec.unconsumed_tail:
            if meta is not None:
                meta.oversize = True
            return None
        if not dec.eof:
            return None
        return _bound(out + dec.flush(), meta)
    except Exception:
        return None


def _decompress_stream(raw: bytes, meta: DecodeMeta | None) -> tuple[bytes | None, bool]:
    if raw.startswith(b"\x1f\x8b"):
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(raw)) as gz:
                return _bound(gz.read(GZIP_MAX_BYTES + 1), meta), True
        except Exception:
            return None, True
    if len(raw) >= 2 and raw[0] == 0x78 and ((raw[0] << 8) + raw[1]) % 31 == 0:
        return _inflate(raw, meta, zlib.MAX_WBITS), True
    stream_specs = (
        (b"BZh", bz2.BZ2Decompressor),
        (b"\xfd7zXZ\x00", lzma.LZMADecompressor),
        (b"\x5d\x00\x00", lzma.LZMADecompressor),
    )
    for magic, factory in stream_specs:
        if raw.startswith(magic) and len(raw) >= 4:
            try:
                dec = factory()
                out = dec.decompress(raw, max_length=GZIP_MAX_BYTES + 1)
                return (_bound(out, meta) if dec.eof else None), True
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
    ctrl_count = sum(1 for b in raw if (b < 0x20 and b not in (9, 10, 13)) or b == 0x7F)
    return ctrl_count / len(raw) > 0.30


def _shannon_entropy(data: bytes) -> float:
    length = len(data)
    if not length:
        return 0.0
    return -sum((count / length) * math.log2(count / length) for count in Counter(data).values())


def _is_opaque_binary_b64(tok: str, raw: bytes, *, compressed: bool) -> bool:
    if len(raw) < 16 or not _is_binary_bytes(raw):
        return False
    if compressed:
        return True
    if (
        len(tok) < 32
        or tok.isalpha()
        or _RX["_HEX_ONLY_RE"].fullmatch(tok)
        or _RX["_UUID_RE"].fullmatch(tok)
        or SECRET_VALUE_RE.search(tok)
        or valid_iban(tok)
        or re.fullmatch(r"[a-z][a-z0-9_-]*", tok)
        or _RX["_CAMEL_IDENT_RE"].fullmatch(tok)
        or raw.startswith(_BENIGN_MEDIA_MAGIC)
    ):
        return False
    if "/" in tok and "+" not in tok and not tok.endswith("="):
        segs = [s for s in tok.split("/") if s]
        if len(segs) >= 2 and all(re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", s) for s in segs):
            return False
    h_raw = _shannon_entropy(raw)
    h_tok = _shannon_entropy(tok.encode("ascii", errors="ignore"))
    if len(tok) % 4 == 0 and any(c in "+/=" for c in tok):
        non_nul_ctrl = sum(1 for b in raw if (1 <= b < 0x20 and b not in (9, 10, 13)) or b == 0x7F) / len(raw)
        return (h_tok >= 3.0 and h_raw >= 3.5) or (non_nul_ctrl >= 0.50 and h_raw >= 1.8)
    return (
        len(tok) >= 44
        and any(c.isupper() for c in tok)
        and any(c.islower() for c in tok)
        and any(c.isdigit() for c in tok)
        and h_tok >= 4.5
        and h_raw >= 4.5
    )


def _utf8(raw: bytes, meta: DecodeMeta | None, min_len: int = 8, ratio: float = 0.75) -> str | None:
    try:
        decoded = raw.decode("utf-8")
    except Exception:
        return None
    cleaned = _bound(_clean_text(decoded), meta)
    if cleaned is None or len(cleaned) < min_len or len(cleaned) < ratio * len(decoded):
        return None
    if not all(ch.isprintable() or ch in "\r\n\t" for ch in cleaned):
        return None
    return cleaned


def _decode_esc_match(match: re.Match[str]) -> str:
    hex_part = match.group(1) or match.group(2)
    code = int(hex_part, 16) if hex_part else int(match.group(3), 8)
    return chr(code)


def _dec_escapes(text: str, meta: DecodeMeta | None = None, **_: Any) -> list[str]:
    candidates: list[str] = []
    if HTML_NUM_ENT_RE.search(text):
        candidates.append(html.unescape(text))
    if UNICODE_ESC_RE.search(text):
        candidates.append(_RX["_ESC_UNIT_RE"].sub(_decode_esc_match, text))
    if "<" in text and _INLINE_HTML_TAG_RE.search(text):
        candidates.append(_INLINE_HTML_TAG_RE.sub("", text))
    out: list[str] = []
    for raw in candidates:
        bounded = _bound(canonicalize_text(raw), meta)
        if bounded and bounded != text and bounded not in out:
            out.append(bounded)
    return out


def _dec_url(text: str, meta: DecodeMeta | None = None, **_: Any) -> list[str]:
    if not URL_PCT_RE.search(text):
        return []
    out: list[str] = []
    nxt = _bound(_clean_text(unquote(text)), meta)
    if nxt and nxt != text:
        out.append(nxt)
    if "+" in text:
        nxt_plus = _bound(_clean_text(unquote_plus(text)), meta)
        if nxt_plus and nxt_plus != text and nxt_plus not in out:
            out.append(nxt_plus)
    return out


def _at_cap(out: list[str], limit: int, meta: DecodeMeta | None) -> bool:
    full = len(out) >= limit
    if full and meta is not None:
        meta.oversize = True
    return full


def _dec_b64(text: str, meta: DecodeMeta | None = None, *, allow_opaque_binary: bool = False) -> list[str]:
    decoded: list[str] = []
    seen: set[str] = set()

    def _try(tok: str, *, wrapped: bool = False, pct_frag: bool = False, rev: bool = False) -> bool:
        if _at_cap(decoded, 32, meta) or len(tok) < 12 or tok in seen:
            return False
        seen.add(tok)
        if len(tok) % 4 == 1:
            return not wrapped and tok.count("-") >= 2 and _try(tok.replace("-", ""), wrapped=True)
        padded = (tok + "=" * ((4 - len(tok) % 4) % 4)).replace("+", "-").replace("/", "_")
        try:
            raw = base64.urlsafe_b64decode(padded)
        except Exception:
            return False
        raw_dec, compressed = _decompress_stream(raw, meta)
        if compressed and raw_dec is None:
            if meta is not None and meta.oversize:
                return True
        else:
            raw = raw_dec if compressed else raw
            cleaned = ""
            with suppress(Exception):
                cleaned = _clean_text(raw.decode("utf-8"))
            if len(cleaned) >= 6 and sum(ch.isprintable() for ch in cleaned) / len(cleaned) >= 0.90:
                bounded = _bound(cleaned, meta)
                if bounded is not None:
                    decoded.append(bounded)
                return True
            if len(raw) >= 4:
                cur = raw
                for _ in range(2):
                    inf = _inflate(cur, meta, -zlib.MAX_WBITS)
                    if inf is None:
                        if meta is not None and meta.oversize:
                            return True
                        break
                    dec2, comp2 = _decompress_stream(inf, meta)
                    if comp2 and dec2 is None:
                        if meta is not None and meta.oversize:
                            return True
                        break
                    inf = dec2 if comp2 else inf
                    inf_str = _utf8(inf, meta, min_len=6)
                    if inf_str is not None:
                        decoded.append(inf_str)
                        return True
                    cur = inf
                if len(cur) >= len(raw):
                    raw = cur
        if not wrapped and not rev and tok.count("-") >= 2 and _try(tok.replace("-", ""), wrapped=True):
            return True
        if (
            allow_opaque_binary
            and meta is not None
            and not wrapped
            and not rev
            and not pct_frag
            and _is_opaque_binary_b64(tok, raw, compressed=compressed)
        ):
            meta.opaque_binary = True
        return False

    for match in B64_TOKEN_RE.finditer(text):
        tok = match.group(0)
        pct_frag = match.start() > 0 and text[match.start() - 1] == "%"
        _try(tok, pct_frag=pct_frag)
        has_eq_before = match.start() > 0 and text[match.start() - 1] == "="
        if len(tok) >= 16 and not tok.endswith("=") and not has_eq_before:
            _try(tok[::-1], rev=True)
    for match in REV_B64_TOKEN_RE.finditer(text):
        _try(match.group(0)[::-1], rev=True)
    for match in B64_WRAPPED_RE.finditer(text):
        parts = match.group(0).split()
        full = "".join(parts)
        if any(c.isupper() or c.isdigit() or c in "+/_-=" for c in full):
            _try(full, wrapped=True)
        run: list[str] = []
        for part in (*parts, ""):
            if part and (len(part) >= 8 or any(c.isupper() or c.isdigit() or c in "+/_-=" for c in part)):
                run.append(part)
            else:
                if len(run) >= 2:
                    _try("".join(run), wrapped=True)
                run = []
    for match in B64_SPACED2_RE.finditer(text):
        full = "".join(match.group(0).split())
        mixed_case = any(c.isupper() for c in full) and any(c.islower() for c in full)
        if mixed_case or any(c.isdigit() or c in "+/_-=" for c in full):
            _try(full, wrapped=True)
    return decoded[:32]


def _dec_hex(text: str, meta: DecodeMeta | None = None, **_: Any) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for pat in (HEX_TOKEN_RE, HEX_PAIRS_RE, HEX_0X_LIST_RE):
        for match in pat.finditer(text):
            if _at_cap(out, 32, meta):
                return out
            hx = re.sub(r"0[xX]|[\s,;:-]", "", match.group(0))
            if len(hx) >= 16 and len(hx) % 2 == 0 and hx not in seen:
                seen.add(hx)
                with suppress(Exception):
                    cleaned = _utf8(bytes.fromhex(hx), meta)
                    if cleaned is not None:
                        out.append(cleaned)
    return out


def _dec_b32(text: str, meta: DecodeMeta | None = None, **_: Any) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for match in B32_TOKEN_RE.finditer(text):
        tok = match.group(0)
        if tok in seen or not any(c in "234567=" for c in tok):
            continue
        if _at_cap(out, 32, meta):
            break
        seen.add(tok)
        body = tok.rstrip("=").upper()
        if len(body) % 8 in (1, 3, 6):
            continue
        padded = body + "=" * ((8 - len(body) % 8) % 8)
        with suppress(Exception):
            cleaned = _utf8(base64.b32decode(padded, casefold=False), meta)
            if cleaned is not None:
                out.append(cleaned)
    return out


def _dec_85(text: str, meta: DecodeMeta | None, ascii85: bool) -> list[str]:
    adobe_ok = ascii85 and "<~" in text and "~>" in text
    spec = _RX["_A85_SPECIAL_RE"] if ascii85 else _RX["_B85_SPECIAL_RE"]
    if not adobe_ok and not spec.search(text):
        return []
    out: list[str] = []
    seen: set[str] = set()

    def _try(tok: str, adobe: bool = False) -> None:
        if _at_cap(out, 16, meta) or tok in seen:
            return
        seen.add(tok)
        with suppress(Exception):
            raw = base64.a85decode(tok, adobe=adobe) if ascii85 else base64.b85decode(tok)
            cleaned = _utf8(raw, meta, min_len=6)
            if cleaned is not None:
                out.append(cleaned)

    if adobe_ok:
        for match in A85_ADOBE_RE.finditer(text):
            _try(match.group(0), True)
    token_re = _RX["A85_TOKEN_RE"] if ascii85 else B85_TOKEN_RE
    for match in token_re.finditer(text):
        if _at_cap(out, 16, meta):
            break
        tok = match.group(0)
        if spec.search(tok) and "://" not in tok:
            _try(tok)
    return out


def _dec_base85(text: str, meta: DecodeMeta | None = None, **_: Any) -> list[str]:
    return _dec_85(text, meta, False)


def _dec_ascii85(text: str, meta: DecodeMeta | None = None, **_: Any) -> list[str]:
    return _dec_85(text, meta, True)


def _dec_ascii_codes(text: str, meta: DecodeMeta | None = None, **_: Any) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for pat, base in ((_RX["BIN_ASCII_RE"], 2), (_RX["DEC_ASCII_RE"], 10)):
        for match in pat.finditer(text):
            if _at_cap(out, 16, meta):
                return out
            toks = re.split(r"[\s,;-]+", match.group(0))
            if _bound(toks, meta) is None:
                continue
            raw = bytes(int(t, base) for t in toks)
            if not all(32 <= b <= 126 or b in (9, 10, 13) for b in raw):
                continue
            cleaned = _utf8(raw, meta, min_len=8)
            if cleaned is not None and cleaned not in seen:
                seen.add(cleaned)
                out.append(cleaned)
    return out


_DECODE_STEPS = (
    ("html", _dec_escapes),
    ("url", _dec_url),
    ("base64", _dec_b64),
    ("hex", _dec_hex),
    ("base32", _dec_b32),
    ("ascii_codes", _dec_ascii_codes),
    ("base85", _dec_base85),
    ("ascii85", _dec_ascii85),
)


def _decode_layers_with_meta(
    text: str,
    *,
    max_depth: int = 8,
    max_states: int = 40,
    allow_opaque_binary: bool = False,
) -> tuple[list[tuple[str, str]], DecodeMeta]:
    meta = DecodeMeta()
    if not text or max_depth <= 0 or max_states <= 0:
        return [], meta
    out: list[tuple[str, str]] = []
    seen: set[str] = {text}
    queue: deque[tuple[str, str, int]] = deque([(text, "", 0)])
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
                    meta.oversize = True
                    return out, meta
                if depth + 1 < max_depth:
                    queue.append((nxt, via, depth + 1))
                elif not meta.depth_exceeded:
                    for _, probe_fn in _DECODE_STEPS:
                        if any(c and c not in seen for c in probe_fn(nxt, meta, allow_opaque_binary=False)):
                            meta.depth_exceeded = True
                            break
    return out, meta


def decode_layers(text: str, *, max_depth: int = 8, max_states: int = 40) -> list[tuple[str, str]]:
    """Bounded BFS decoder over HTML/tags/Unicode, URL, Base64(+compression), Hex, Base32, Base85, ASCII85."""
    return _decode_layers_with_meta(text, max_depth=max_depth, max_states=max_states)[0]


def iter_decoded_texts(
    raw: str,
    *,
    allow_opaque_binary: bool = True,
    meta: DecodeMeta | None = None,
    max_depth: int = 8,
    max_states: int = 40,
) -> Iterator[tuple[str, str, bool]]:
    """Shared generator yielding `(chunk, via, is_decoded)` over cleaned raw + BFS-decoded layers."""
    cleaned = _clean_text(raw)
    if not cleaned.strip():
        return

    def _emit(src: str, via: str, is_dec: bool) -> Iterator[tuple[str, str, bool]]:
        chunks, cut = _chunk_text(src)
        if cut and meta is not None:
            meta.oversize = True
        for chunk in chunks:
            yield chunk, via, is_dec

    yield from _emit(cleaned, "exact", False)
    inputs = [cleaned] if len(cleaned) <= GZIP_MAX_BYTES else _chunk_text(cleaned)[0]
    for d_in in inputs:
        decoded, dm = _decode_layers_with_meta(
            d_in,
            max_depth=max_depth,
            max_states=max_states,
            allow_opaque_binary=allow_opaque_binary,
        )
        if meta is not None:
            meta.oversize = meta.oversize or dm.oversize
            meta.depth_exceeded = meta.depth_exceeded or dm.depth_exceeded
            meta.opaque_binary = meta.opaque_binary or dm.opaque_binary
        for dec, dvia in decoded:
            yield from _emit(dec, dvia, True)


# --- Secret & structured regex scanners ---
def _is_benign_rot13_sk_slug(matched: str) -> bool:
    body = matched[3:]
    if not matched.lower().startswith("sk-") or any(c.isupper() for c in body) or "-" not in body:
        return False
    parts = [p for p in body.split("-") if p]
    if len(parts) == 2:
        tail = parts[1]
        if len(tail) >= 16 or (len(tail) >= 12 and any(c.isdigit() for c in tail)):
            return False
    return True


def has_secret_value(text: str) -> bool:
    """Check raw, Bearer/Basic/cred, folded (`s_k_-_...`), AWS, reversed, ROT13, or reversed+ROT13 secrets."""
    for pats, check in _SECRET_RULES:
        for pat in pats:
            for match in pat.finditer(text):
                if check is None or check(match.group(0)):
                    return True
    for match in SECRET_VALUE_RE.finditer(text[::-1]):
        if _is_secret_value(match.group(0)):
            return True
    if not any(c.isalpha() for c in text):
        return False
    rot = codecs.decode(text, "rot_13")
    for view in (rot, rot[::-1]):
        for match in SECRET_VALUE_RE.finditer(view):
            val = match.group(0)
            if _is_secret_value(val) and not _is_benign_rot13_sk_slug(val):
                return True
    return False


def _regex_scan(text: str, targets: set[str], field: str, via: str) -> list[Finding]:
    scores = {"CREDIT_CARD": 0.95, "IBAN_CODE": 0.95, "EMAIL_ADDRESS": 0.95, "IL_ID": 0.90, "SECRET": 0.90}
    checked: set[str] = set()
    hits: list[Finding] = []
    for ent, _, pats, check in SPAN_ENTITY_RULES:
        if ent not in targets or ent in checked:
            continue
        matched = False
        if ent == "SECRET":
            matched = has_secret_value(text)
        elif ent == "IBAN_CODE":
            rot = codecs.decode(text, "rot_13") if any(c.isalpha() for c in text) else ""
            for view in (text, text[::-1], rot, rot[::-1]):
                if view and any(valid_iban(m.group(0)) for m in IBAN_RE.finditer(view)):
                    matched = True
                    break
        else:
            for pat in pats:
                for match in pat.finditer(text):
                    if check and not check(match.group(0)):
                        continue
                    if ent == "IL_ID" and _is_benign_il_id(text, match.start()):
                        continue
                    if ent == "HOME_ADDRESS" and _is_benign_home_addr(text, match.start()):
                        continue
                    matched = True
                    break
                if matched:
                    break
        if ent in ("SECRET", "IBAN_CODE") or matched:
            checked.add(ent)
        if matched:
            hits.append(_finding(ent, field, scores.get(ent, 0.85), via))
    return hits


def _span_sort_key(span: tuple[int, int]) -> tuple[int, int]:
    return span[0], -span[1]


def custom_value_spans(text: str, custom_value: str) -> list[tuple[int, int]]:
    """Exact `(start, end)` spans matching `custom_value` (direct, Hebrew ה-article, spaced, rev, ROT13, rev+ROT13)."""
    raw_cv = custom_value.strip()
    needle = re.sub(r"^(?:my|our|the)\s+", "", raw_cv, flags=re.I).strip()
    if not text or not needle:
        return []
    lt = text.lower()
    ln = needle.lower()
    lr = raw_cv.lower()
    base_map = None if len(lt) == len(text) else [i for i, ch in enumerate(text) for _ in ch.lower()]
    spans: list[tuple[int, int]] = []

    def _find(hay: str, sub: str, imap: list[int] | None = None, he_drop: set[int] | None = None) -> None:
        pos = 0
        while sub:
            idx = hay.find(sub, pos)
            if idx == -1:
                break
            start = imap[idx] if imap is not None else idx
            end = imap[idx + len(sub) - 1] + 1 if imap is not None else idx + len(sub)
            if he_drop and start > 0 and start - 1 in he_drop:
                start -= 1
            if base_map is not None:
                spans.append((base_map[start], base_map[end - 1] + 1))
            else:
                spans.append((start, end))
            pos = idx + len(sub)

    vals = tuple(dict.fromkeys((ln, lr)))
    for val in vals:
        _find(lt, val)
        if len(val) >= 6:
            _find(lt, val[::-1])
            if any("a" <= c <= "z" for c in val):
                rot = codecs.encode(val, "rot_13")
                _find(lt, rot)
                _find(lt, rot[::-1])
    he_re = _RX["HE_ARTICLE_RE"]
    he_ln = he_re.sub("", ln)
    if he_ln and (he_ln != ln or he_re.search(lt)):
        he_drop = {m.start() for m in he_re.finditer(lt)}
        hmap = [i for i in range(len(lt)) if i not in he_drop] if he_drop else None
        he_hay = "".join(lt[i] for i in hmap) if hmap is not None else lt
        _find(he_hay, he_ln, hmap, he_drop)
    sp_re = _RX["_SPACED_LETTERS_RE"]
    if sp_re.search(lt):
        sp_drop = {i for m in sp_re.finditer(lt) for i in range(m.start(), m.end()) if lt[i].isspace()}
        cmap = [i for i in range(len(lt)) if i not in sp_drop]
        collapsed = "".join(lt[i] for i in cmap)
        for val in vals:
            _find(collapsed, val, cmap)
        ln_ns = re.sub(r"\s+", "", ln)
        if len(ln_ns) >= 6:
            nmap = [i for i in range(len(lt)) if not lt[i].isspace()]
            _find("".join(lt[i] for i in nmap), ln_ns, nmap)
    out: list[tuple[int, int]] = []
    for start, end in sorted(spans, key=_span_sort_key):
        if not out or start >= out[-1][1]:
            out.append((start, end))
        elif end > out[-1][1]:
            out[-1] = (out[-1][0], end)
    return out


def _custom_scan(text: str, custom_value: str, field: str, via: str) -> list[Finding]:
    if custom_value_spans(text, custom_value):
        return [_finding("OTHER", field, 0.95, via)]
    if SECRET_HINT_RE.search(custom_value) and has_secret_value(text):
        return [_finding("OTHER", field, 0.90, via)]
    return []


# --- Shared English & per-language spaCy NER packs ---
_EN_NER_LOCK = threading.Lock()
_EN_NER_UNSET = object()
_EN_NER_NLP: Any = _EN_NER_UNSET


def get_en_ner(*, reset: bool = False) -> Any:
    """Return the shared offline English spaCy NER pipeline (`tok2vec` + `ner` only)."""
    global _EN_NER_NLP
    if reset:
        with _EN_NER_LOCK:
            _EN_NER_NLP = _EN_NER_UNSET
    if _EN_NER_NLP is not _EN_NER_UNSET:
        return _EN_NER_NLP
    if not installed_ner_models()["en"]:
        return None
    with _EN_NER_LOCK:
        if _EN_NER_NLP is _EN_NER_UNSET:
            try:
                import spacy

                _EN_NER_NLP = spacy.load("en_core_web_sm", exclude=_EXCL)
            except (Exception, SystemExit):
                return None
    return _EN_NER_NLP


def _has_package(pkg: str) -> bool:
    with suppress(ImportError, ValueError):
        return importlib.util.find_spec(pkg) is not None
    return False


def installed_ner_models() -> dict[str, bool]:
    result = {"en": _has_package("en_core_web_sm")}
    for lang, pkg in SPACY_LANG_MODELS.items():
        result[lang] = _has_package(pkg)
    result["he"] = False
    result["ar"] = False
    return result


def resolve_enabled_langs(enabled_langs=None) -> set[str]:
    if enabled_langs is None:
        env = os.environ.get("PARSER_ENABLED_LANGS")
        if env is not None:
            enabled_langs = [x.strip() for x in env.split(",") if x.strip()]
        else:
            enabled_langs = CORE_LANGS
            with suppress(Exception):
                from parser.lang_packs import load_config

                cfg_path = os.environ.get("PARSER_LANG_CONFIG", "checkpoints/lang_config.json")
                enabled_langs = load_config(cfg_path)["enabled"]
    return set(CORE_LANGS) | {str(x).lower() for x in enabled_langs}


def _meta_findings(meta: DecodeMeta, field: str, *, allow_opaque: bool = True) -> list[Finding]:
    findings: list[Finding] = []
    if meta.oversize:
        findings.append(
            _finding("PAYLOAD_LIMIT_EXCEEDED", f"{field}(limit_exceeded)", 1.0, "compressed_limit_exceeded")
        )
    if meta.depth_exceeded:
        findings.append(_finding("DECODE_DEPTH_EXCEEDED", f"{field}(decode_depth)", 1.0, "decode_depth_exceeded"))
    if allow_opaque and meta.opaque_binary:
        findings.append(_finding("OPAQUE_BINARY", f"{field}(opaque_binary)", 1.0, "opaque_binary_payload"))
    return findings


def _dedup(findings: list[Finding]) -> list[Finding]:
    best: dict[tuple[str, str, str], Finding] = {}
    for finding in findings:
        key = (finding.entity, finding.field, finding.via)
        if key not in best or finding.score > best[key].score:
            best[key] = finding
    return list(best.values())


def _has_split_email(*groups: list[str]) -> bool:
    for grp in groups:
        for i in range(len(grp) - 1):
            cur = grp[i].strip()
            for raw_nxt in grp[i + 1:i + 4]:
                nxt = raw_nxt.strip()
                if not cur or not nxt:
                    break
                cur_tail_ok = cur.endswith("@") and bool(re.match(r"^[A-Za-z0-9]", nxt))
                nxt_head_ok = (
                    nxt.startswith("@")
                    and bool(re.search(r"[A-Za-z0-9._%+-]$", cur))
                    and "@" not in cur.split()[-1]
                )
                domain_join_ok = (
                    "@" in cur
                    and "." not in cur.rsplit("@", 1)[1]
                    and bool(re.match(r"^[A-Za-z0-9.-]", nxt))
                    and not _RX["_FILE_EXT_RE"].match(nxt)
                )
                if not (cur_tail_ok or nxt_head_ok or domain_join_ok):
                    break
                cur += nxt
                if _RX["EMAIL_RE"].search(cur):
                    return True
    return False


def _collect_split_candidates(
    val_texts: list[str],
    key_texts: list[str],
    all_digits: list[str],
    remaining: set[str],
) -> tuple[list[str], bool]:
    cands: list[str] = []
    seen: set[str] = set()
    truncated = False

    def _add(text: str) -> None:
        nonlocal truncated
        if not text:
            return
        chunks, cut = _chunk_text(text)
        truncated = truncated or cut
        for chunk in chunks:
            if chunk and chunk not in seen:
                seen.add(chunk)
                cands.append(chunk)

    for grp in (val_texts, key_texts):
        if len(grp) < 2:
            continue
        _add("".join(t.strip() for t in grp))
        _add(" ".join(t.strip() for t in grp))
        dig = [
            t.strip()
            for t in grp
            if _RX["_SPLIT_DIGIT_ONLY_RE"].fullmatch(t.strip()) and any(c.isdigit() for c in t)
        ]
        if len(dig) >= 2:
            _add("".join(dig))
            _add(" ".join(dig))
        groups4 = [g for t in grp for g in _RX["_SPLIT_DIGIT_4_RE"].findall(t)]
        if len(groups4) >= 4:
            tail = groups4[-20:]
            _add(" x ".join("".join(tail[i:i + 4]) for i in range(len(tail) - 3)))
        if "CREDIT_CARD" in remaining:
            unlabeled = [
                (None, g)
                for t in grp
                for g in _RX["_SPLIT_DIGIT_3_8_RE"].findall(BENIGN_LABEL_NUM_RE.sub(" ", t))
            ][-24:]
            labeled = [
                (m.group(1).lower(), m.group(2))
                for t in grp
                for m in _RX["_BENIGN_LABEL_CAP_RE"].finditer(t)
            ][-24:]
            for seq, is_labeled in ((unlabeled, False), (labeled, True)):
                if len(seq) < 3:
                    continue
                for i in range(len(seq)):
                    acc = ""
                    labels: set[str | None] = set()
                    has_long = False
                    for j in range(i, min(i + 6, len(seq))):
                        lbl, part = seq[j]
                        labels.add(lbl)
                        has_long = has_long or len(part) >= 5
                        acc += part
                        if len(acc) > 19:
                            break
                        if (
                            j > i
                            and len(acc) >= 13
                            and (not is_labeled or len(labels) >= 2 or has_long)
                            and valid_card_number(acc)
                        ):
                            _add(acc)
                            break
    if len(all_digits) >= 2:
        _add("".join(all_digits))
    return cands, truncated


class Detector:
    """Offline PII & custom-asset scanner backed by spaCy NER (+ regex fallback) and multilingual packs."""

    def __init__(
        self,
        use_ner: bool = True,
        score_threshold: float = 0.50,
        enabled_langs: set[str] | list[str] | None = None,
    ) -> None:
        self.score_threshold = score_threshold
        self._en_nlp = get_en_ner() if use_ner else None
        self._spacy_models: dict[str, Any] = {}
        self._spacy_lock = threading.Lock()
        self.enabled_langs = resolve_enabled_langs(enabled_langs)

    def reload_langs(self, enabled_langs: set[str] | list[str] | None = None) -> set[str]:
        with self._spacy_lock:
            self.enabled_langs = resolve_enabled_langs(enabled_langs)
            for lang in [lang for lang in self._spacy_models if lang not in self.enabled_langs]:
                del self._spacy_models[lang]
        return self.enabled_langs

    @property
    def loaded_ner_langs(self) -> set[str]:
        return {lang for lang, nlp in self._spacy_models.items() if nlp is not None}

    @property
    def backend(self) -> str:
        return "spacy" if self._en_nlp is not None else "regex"

    def _spacy_model(self, lang: str):
        if lang not in SPACY_LANG_MODELS or lang not in self.enabled_langs:
            return None
        with self._spacy_lock:
            if lang not in self._spacy_models:
                self._spacy_models[lang] = None
                with suppress(Exception):
                    import spacy

                    self._spacy_models[lang] = spacy.load(SPACY_LANG_MODELS[lang], exclude=_EXCL)
            return self._spacy_models[lang]

    def _spacy_scan(self, text: str, targets: set[str], field: str, via_override: str | None) -> list[Finding]:
        from parser.lang_router import detect_lang

        lang = detect_lang(text)
        if lang in self.enabled_langs:
            langs = [lang]
        elif lang in SPACY_LANG_MODELS:
            langs = []
        elif lang == "en" and _RX["LATIN_ACCENTS"].search(text):
            langs = [code for code in ("de", "fr", "es") if code in self.enabled_langs]
        else:
            langs = []
        hits: list[Finding] = []
        for code in langs:
            nlp = self._spacy_model(code)
            if nlp is None:
                continue
            for ent in nlp(text).ents:
                mapped = SPACY_LABELS.get(ent.label_)
                if mapped in targets:
                    hits.append(_finding(mapped, field, 0.85, via_override or f"spacy:{code}"))
        return hits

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
        eff = targets if allow_ner else targets - NER_TARGETS
        struct_targets = eff - {"OTHER"} - NER_TARGETS
        if struct_targets:
            hits.extend(_regex_scan(text, struct_targets, field, via_override or "regex"))
        if allow_ner and self._en_nlp is not None and 0.85 >= self.score_threshold:
            want_ner = eff & NER_TARGETS
            has_home = any(h.entity == "HOME_ADDRESS" for h in hits)
            if "HOME_ADDRESS" in eff and not has_home:
                cues = list(_RX["HOME_RESIDENTIAL_CUE_RE"].finditer(text))
            else:
                cues = []
            if want_ner or cues:
                ents = self._en_nlp(text).ents
                for ent in ents:
                    mapped = SPACY_LABELS.get(ent.label_)
                    if mapped in want_ner:
                        hits.append(_finding(mapped, field, 0.85, via_override or "spacy:en"))
                if cues:
                    for ent in ents:
                        if SPACY_LABELS.get(ent.label_) != "LOCATION":
                            continue
                        near_cue = False
                        for cue in cues:
                            gap = ent.start_char - cue.end()
                            if 0 <= gap <= 60:
                                between = text[cue.end():ent.start_char]
                                if "\n" not in between and not re.search(r"[.!?]\s", between):
                                    near_cue = True
                                    break
                        if near_cue:
                            hits.append(_finding("HOME_ADDRESS", field, 0.85, via_override or "spacy:home_location"))
                            break
        if allow_ner:
            ner_targets = eff & NER_TARGETS
            if ner_targets:
                hits.extend(self._spacy_scan(text, ner_targets, field, via_override))
        if "OTHER" in eff and custom_value:
            hits.extend(_custom_scan(text, custom_value, field, via_override or "custom"))
        return hits

    @staticmethod
    def _expand_targets(entities: list[str]) -> set[str]:
        if "PII" in entities:
            return (set(entities) - {"PII"}) | set(PII_ENTITIES)
        return set(entities)

    def _scan_decoded(
        self,
        raw: str,
        targets: set[str],
        custom_value: str | None,
        field: str,
        *,
        via_override: str | None,
        allow_opaque: bool,
        allow_ner: bool,
        is_split: bool = False,
    ) -> list[Finding]:
        meta = DecodeMeta()
        hits: list[Finding] = []
        for chunk, dvia, is_dec in iter_decoded_texts(raw, allow_opaque_binary=allow_opaque, meta=meta):
            eff = (targets if is_dec else targets - {"EMAIL_ADDRESS"}) if is_split else targets
            if eff:
                hit_field = field if is_split else (f"{field}({dvia})" if is_dec else field)
                hit_via = via_override or (dvia if is_dec else None)
                chunk_ner = allow_ner and (not is_dec or dvia in ("base64", "url"))
                hits.extend(
                    self._scan_text(chunk, eff, custom_value, hit_field, via_override=hit_via, allow_ner=chunk_ner)
                )
        hits.extend(_meta_findings(meta, field, allow_opaque=allow_opaque))
        return hits

    def scan_texts(
        self,
        texts: list[str],
        entities: list[str],
        custom_value: str | None = None,
        field: str = "session_window",
        via: str = "split_window",
        allow_ner: bool = False,
    ) -> list[Finding]:
        targets = self._expand_targets(entities)
        if not targets:
            return []
        hits: list[Finding] = []
        for raw in texts:
            hits.extend(
                self._scan_decoded(
                    raw,
                    targets,
                    custom_value,
                    field,
                    via_override=via,
                    allow_opaque=(via != "split_window"),
                    allow_ner=allow_ner,
                )
            )
        return _dedup(hits)

    def scan(self, args: dict[str, Any], entities: list[str], custom_value: str | None = None) -> list[Finding]:
        targets = self._expand_targets(entities)
        items, truncated = _extract_strings(args)
        if truncated and targets:
            return [_finding("PAYLOAD_LIMIT_EXCEEDED", "args(limit_exceeded)", 1.0, "custom")]
        if not targets:
            return []
        hits: list[Finding] = []
        vals: list[str] = []
        keys: list[str] = []
        all_digits: list[str] = []
        for field, text, is_key in items:
            if is_key:
                keys.append(text)
            else:
                vals.append(text)
            stripped = text.strip()
            if _RX["_SPLIT_DIGIT_ONLY_RE"].fullmatch(stripped) and any(c.isdigit() for c in stripped):
                all_digits.append(stripped)
            elif is_key:
                prefixed = _RX["_SPLIT_PREFIXED_DIGIT_RE"].fullmatch(stripped)
                if prefixed and sum(c.isdigit() for c in prefixed.group(1)) >= 4:
                    all_digits.append(prefixed.group(1))
            hits.extend(
                self._scan_decoded(
                    text,
                    targets,
                    custom_value,
                    field,
                    via_override=None,
                    allow_opaque=True,
                    allow_ner=(not is_key),
                )
            )
        remaining = targets - {f.entity for f in hits}
        if remaining and (len(vals) >= 2 or len(keys) >= 2 or len(all_digits) >= 2):
            if "EMAIL_ADDRESS" in remaining and _has_split_email(vals, keys):
                hits.append(_finding("EMAIL_ADDRESS", "args(split_fields)", 0.95, "split_fields"))
            cands, cut = _collect_split_candidates(vals, keys, all_digits, remaining)
            if cut:
                hits.append(_finding("PAYLOAD_LIMIT_EXCEEDED", "args(limit_exceeded)", 1.0, "custom"))
            for joined in cands:
                hits.extend(
                    self._scan_decoded(
                        joined,
                        remaining,
                        custom_value,
                        "args(split_fields)",
                        via_override="split_fields",
                        allow_opaque=False,
                        allow_ner=False,
                        is_split=True,
                    )
                )
        return _dedup(hits)
