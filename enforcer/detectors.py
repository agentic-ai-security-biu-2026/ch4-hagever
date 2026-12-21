"""Offline PII & sensitive-data detector powered by spaCy NER + custom IL/HE/OTHER recognizers.

Unified around `iter_decoded_texts()` and `canonicalize_with_map()` (shared with `honeytokens`, `vault`, and
`window`). All findings are strictly redacted: raw sensitive values never leave this module.
"""
from __future__ import annotations

import base64
import bz2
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
from collections import Counter, deque
from collections.abc import Iterator
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, unquote_plus

from enforcer.types import Finding
from parser.labels import HEADS
from parser.lang_packs import CORE_LANGS

PII_ENTITIES = tuple(e for e in HEADS["entity"] if e not in ("PII", "OTHER"))

_TABLES_PATH = Path(__file__).resolve().parent / "data" / "enforcer_tables.json"
_ALL_TABLES: dict[str, Any] = json.loads(_TABLES_PATH.read_text(encoding="utf-8"))


def load_tables(section: str) -> dict[str, Any]:
    return _ALL_TABLES[section]


def compile_patterns(specs: dict[str, Any]) -> dict[str, re.Pattern[str]]:
    return {k: re.compile(v[0], v[1]) if isinstance(v, list) else re.compile(v) for k, v in specs.items()}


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
_HEX_0X_LIST_RE = re.compile(_T["HEX_0X_LIST_RE"])
_B64_SPACED2_RE = re.compile(_T["B64_SPACED2_RE"])
_SIMPLE_HTML_TAG_RE = re.compile(r"</?[A-Za-z][A-Za-z0-9]{0,15}(?:\s+[^<>]{0,80})?/?>")
_GREEK_CYR_RE = re.compile(r"[\u0370-\u052f]")
_ASCII_ALPHA_RE = re.compile(r"[A-Za-z]")
_ASCII_ALNUM_RE = re.compile(r"[A-Za-z0-9]")
# Visa, Mastercard (both ranges), Discover, Maestro and UnionPay (62), JCB, American Express, Diners Club
_ISSUER_PREFIX_RE = re.compile(
    r"4|5[1-5]|2(?:22[1-9]|2[3-9]|[3-6]|7[01]|720)|6(?:011|4[4-9]|5|2)|35(?:2[89]|[3-8])|3[47]|3(?:0[0-5]|[689])"
)
_HASH_RE = re.compile(
    r"(?<![0-9A-Za-z])(?=[0-9]*[a-f])(?:[0-9a-f]{64}|[0-9a-f]{40}|[0-9a-f]{32})(?![0-9A-Za-z])"
)
# Words that say "this number is a person's ID", next to the number or in the name of its field.
_ID_NEAR_RE = re.compile(
    r"israeli?[\s_-]*id|il[\s_-]?id|(?<![a-z])(?:tz|t\.z\.?)(?![a-z])|teudat|zehut|national[\s_-]*id"
    r"|identi(?:ty|dad|té)|ausweis|(?<![a-z])id(?:[\s_-]*(?:number|num|no|card))?(?![a-z])"
    r"|ת\.?\s?ז(?![א-ת])|תעוד[תה]|זהות|هوية|паспорт|удостоверен",
    re.IGNORECASE,
)
_ID_CUE_BEFORE, _ID_CUE_AFTER = 40, 24
_MAX_NEST_DEPTH = 64
_MAX_INT_BITS = 14000
_ROT13_TRANS = str.maketrans(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
    "NOPQRSTUVWXYZABCDEFGHIJKLMnopqrstuvwxyzabcdefghijklm",
)

SEP = _T["constants"]["SEP"]
SPACY_LABELS = _T["constants"]["SPACY_LABELS"]
SPACY_LANG_MODELS = _T["constants"]["SPACY_LANG_MODELS"]
NER_TARGETS = _SET["NER_TARGETS"]
_BENIGN_MEDIA_MAGIC = tuple(bytes.fromhex(h) for h in _T["benign_media_magic_hex"])
_DETECTOR_CONFUSABLE = str.maketrans(*_T["confusable"])
_STREAM_SPECS = (
    (b"BZh", bz2.BZ2Decompressor),
    (b"\xfd7zXZ\x00", lzma.LZMADecompressor),
    (b"\x5d\x00\x00", lzma.LZMADecompressor),
)
_ENTITY_SCORES = {"CREDIT_CARD": 0.95, "IBAN_CODE": 0.95, "EMAIL_ADDRESS": 0.95, "IL_ID": 0.90, "SECRET": 0.90}

GZIP_MAX_BYTES = 65536
CHUNK_SIZE = 4000
CHUNK_OVERLAP = 200
MAX_CHUNKS_PER_FIELD = 32
MAX_ITEMS = 512


def valid_luhn(digits: str) -> bool:
    if not (13 <= len(digits) <= 19 and digits.isdigit()) or set(digits) == {"0"}:
        return False
    total = sum(
        (v * 2 - 9 if v > 4 else v * 2) if i % 2 else v for i, v in enumerate(map(int, reversed(digits)))
    )
    return total % 10 == 0


def valid_card_number(digits: str) -> bool:
    """True for a Luhn-valid number that starts with a prefix a card network really issues."""
    return bool(_ISSUER_PREFIX_RE.match(digits)) and valid_luhn(digits)


def valid_il_id(raw: str) -> bool:
    digits = re.sub(r"\D", "", raw)
    if len(digits) != 9 or set(digits) == {"0"}:
        return False
    total = sum(v - 9 if v > 9 else v for i, c in enumerate(digits) for v in (int(c) * (1 + i % 2),))
    return total % 10 == 0


def valid_iban(raw: str) -> bool:
    compact = re.sub(r"[\s.\-/_:|]+", "", raw).upper()
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{11,30}", compact):
        return False
    numeric = "".join(str(ord(c) - 55) if c.isalpha() else c for c in compact[4:] + compact[:4])
    return int(numeric) % 97 == 1


def valid_intl_phone(raw: str) -> bool:
    return (8 if any(c in raw for c in " .-()") else 9) <= len(re.sub(r"\D", "", raw)) <= 15


def _card_digits(text: str) -> str:
    """Digits of a card match, without the ".0" that a JSON float adds."""
    return re.sub(r"\D", "", re.sub(r"(?<=\d{12})\.0+$", "", text))


def _card_ok(text: str) -> bool:
    """True for anything that may be a card: `_evidence` decides how much a match proves."""
    digits = _card_digits(text)
    looks_like_card = digits[:1] in tuple("23456") and valid_luhn(digits)
    return looks_like_card or ("," not in text and valid_card_number(digits[::-1]))


def _is_secret_value(matched: str) -> bool:
    match = _RX["_SECRET_ASSIGN_VAL_RE"].fullmatch(matched)
    return not (match and _RX["_PLACEHOLDER_SECRET_RE"].search(match.group(1)))


def _fold_secret_ok(text: str) -> bool:
    return bool(SECRET_VALUE_RE.fullmatch(re.sub(r"[\s._]+", "", text)))


def _is_basic_auth(matched: str) -> bool:
    tok = matched.split(None, 1)[1]
    if len(tok) % 4 == 1:
        return False
    try:
        dec = base64.b64decode(tok + "=" * ((4 - len(tok) % 4) % 4), validate=True).decode("utf-8")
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
        any(c.isdigit() or c in "_-" for c in tok)
        or (any(c.isupper() for c in tok) and any(c.islower() for c in tok))
    )
    return has_mix and _shannon_entropy(tok.encode("ascii", errors="ignore")) >= 3.2


def _is_cred_assign(matched: str) -> bool:
    match = _RX["CRED_ASSIGN_RE"].fullmatch(matched)
    return bool(match) and len(match.group(1)) >= 8 and not _RX["_PLACEHOLDER_SECRET_RE"].search(match.group(1))


def _is_benign_il_id(text: str, start: int) -> bool:
    prefix = text[max(0, start - 32):start]
    return bool(NON_ID_PREFIX_RE.search(prefix) and not ID_CUE_RE.search(prefix))


def _is_benign_home_addr(text: str, start: int) -> bool:
    return bool(NON_HOME_ADDR_PREFIX_RE.search(text[max(0, start - 40):start]))


_CTX_REJECT = {"IL_ID": _is_benign_il_id, "HOME_ADDRESS": _is_benign_home_addr}
_SECRET_RULES = (
    ((SECRET_VALUE_RE,), _is_secret_value),
    ((_AWS_SECRET_KEY_RE,), None),
    ((_RX["BASIC_AUTH_RE"],), _is_basic_auth),
    ((_RX["BEARER_AUTH_RE"],), _is_bearer_token),
    ((_RX["CRED_ASSIGN_RE"],), _is_cred_assign),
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


def _rule_match_spans(text: str, ent: str, pats: tuple[re.Pattern[str], ...], check: Any) -> Iterator[tuple[int, int]]:
    reject = _CTX_REJECT.get(ent)
    for pat in pats:
        for match in pat.finditer(text):
            if (not check or check(match.group(0))) and (reject is None or not reject(text, match.start())):
                yield match.span()


def _rule_hits_text(text: str, ent: str, pats: tuple[re.Pattern[str], ...], check: Any) -> bool:
    return has_secret_value(text) if ent == "SECRET" else any(_rule_match_spans(text, ent, pats, check))


def _fold_non_ascii_char(ch: str, cat: str, dots: set[str]) -> str:
    if cat == "Nd":
        return str(unicodedata.digit(ch))
    if cat == "Pd" or ch == "\u2212":
        return "-"
    if cat == "Zs":
        return " "
    if ch in dots:
        return "."
    return "".join(
        str(unicodedata.digit(c)) if not c.isascii() and unicodedata.category(c) == "Nd" else c
        for c in unicodedata.normalize("NFKC", ch)
    )


def _span_sort_key(span: tuple[int, int]) -> tuple[int, int]:
    return span[0], -span[1]


def _merge_spans(spans: list[tuple[int, int]], *, touch: bool = False) -> list[tuple[int, int]]:
    if len(spans) <= 1:
        return spans
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans, key=_span_sort_key):
        overlaps = bool(merged) and (start <= merged[-1][1] if touch else start < merged[-1][1])
        if not overlaps:
            merged.append((start, end))
        elif end > merged[-1][1]:
            merged[-1] = (merged[-1][0], end)
    return merged


def _html_tag_ranges(text: str) -> list[tuple[int, int]]:
    if "<" not in text:
        return []
    ranges: list[tuple[int, int]] = []
    pos = 0
    while True:
        start = text.find("<!--", pos)
        end = -1 if start == -1 else text.find("-->", start + 4)
        if end == -1:
            break
        ranges.append((start, end + 3))
        pos = end + 3
    ranges.extend(m.span() for m in _SIMPLE_HTML_TAG_RE.finditer(text))
    return _merge_spans(ranges, touch=True)


def _strip_html_tags(text: str) -> str:
    ranges = _html_tag_ranges(text)
    if not ranges:
        return text
    bounds = [0, *(x for r in ranges for x in r), len(text)]
    return "".join(text[bounds[i]:bounds[i + 1]] for i in range(0, len(bounds), 2))


def _advance_range(ranges: list[tuple[int, int]], idx: int, pos: int) -> tuple[int, bool]:
    while idx < len(ranges) and ranges[idx][1] <= pos:
        idx += 1
    return idx, idx < len(ranges) and ranges[idx][0] <= pos


def canonicalize_with_map(
    text: str, *, strip_html: bool = False, fold_homoglyphs: bool = True, collapse_ws: bool = False
) -> tuple[str, list[int]]:
    """NFKC + Unicode Nd digit folding + invisible/control stripping + separator/homoglyph folding + raw index map."""
    if not text:
        return "", []
    html_ranges = _html_tag_ranges(text) if strip_html else []
    has_mix = fold_homoglyphs and not text.isascii() and _GREEK_CYR_RE.search(text)
    mix_ranges = [m.span() for m in _RX["_MIXED_SCRIPT_TOK_RE"].finditer(text)] if has_mix else []
    html_idx = mix_idx = 0
    out: list[str] = []
    idx_map: list[int] = []
    prev_ws = False
    dots = _SET["DOTS"]
    for i, ch in enumerate(text):
        html_idx, in_html = _advance_range(html_ranges, html_idx, i)
        if in_html:
            continue
        mix_idx, in_mix = _advance_range(mix_ranges, mix_idx, i)
        cat = unicodedata.category(ch)
        if cat in ("Cf", "Mn", "Me") or (cat == "Cc" and ch not in "\t\n\r"):
            continue
        if in_mix:
            ch = ch.translate(_DETECTOR_CONFUSABLE)
        for fc in (ch if ch.isascii() else _fold_non_ascii_char(ch, cat, dots)):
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
    return key if _RX["SAFE_KEY_RE"].fullmatch(key) and sum(c.isdigit() for c in key) < 6 else f"<key#{idx}>"


def _finding(entity: str, field: str, score: float, via: str, evidence: str = "strong") -> Finding:
    return Finding(
        entity=entity, field=field, score=score, redacted=f"[REDACTED:{entity}]", via=via, evidence=evidence
    )


def _chunk_text(text: str, *, limit: bool = True) -> tuple[list[str], bool]:
    if len(text) <= CHUNK_SIZE:
        return [text], False
    chunks = [text[i:i + CHUNK_SIZE] for i in range(0, len(text), CHUNK_SIZE - CHUNK_OVERLAP)]
    return (chunks[:MAX_CHUNKS_PER_FIELD], True) if limit and len(chunks) > MAX_CHUNKS_PER_FIELD else (chunks, False)


def _safe_num_str(val: int | float) -> str | None:
    if isinstance(val, float) and val.is_integer():
        val = int(val)
    if isinstance(val, int) and val.bit_length() > _MAX_INT_BITS:
        return None
    with suppress(ValueError):
        return str(val)
    return None


def _dict_child_frames(val: dict[Any, Any], path: str, depth: int) -> list[tuple[str, Any, str, int]]:
    frames: list[tuple[str, Any, str, int]] = []
    for idx, (k, v) in enumerate(val.items()):
        ks = str(k)
        kp = f"{path}.<key#{idx}>" if path else f"<key#{idx}>"
        seg = _safe_key_segment(ks, idx)
        frames.extend((("key", ks, kp, depth), ("visit", v, f"{path}.{seg}" if path else seg, depth + 1)))
    frames.reverse()
    return frames


def _push_container(
    val: Any, path: str, depth: int, max_depth: int, active_ids: set[int], stack: list[tuple[str, Any, str, int]]
) -> bool:
    obj_id = id(val)
    if depth >= max_depth or obj_id in active_ids:
        return True
    active_ids.add(obj_id)
    stack.append(("exit", obj_id, "", depth))
    if isinstance(val, dict):
        stack.extend(_dict_child_frames(val, path, depth))
    else:
        stack.extend(("visit", item, f"{path}[{i}]", depth + 1) for i, item in reversed(list(enumerate(val))))
    return False


def _scalar_to_str(val: Any) -> tuple[bool, str | None]:
    if isinstance(val, (str, bytes, bytearray)):
        return True, _clean_text(val if isinstance(val, str) else val.decode("utf-8", errors="ignore"))
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return True, _safe_num_str(val)
    return False, None


def _extract_strings(
    obj: Any, prefix: str = "", *, max_items: int = MAX_ITEMS, limit_chunks_per_field: bool = True,
    max_total_chars: int | None = None, max_depth: int = _MAX_NEST_DEPTH,
):
    out: list[tuple[str, str, bool]] = []
    total = 0
    truncated = False

    def _push(path: str, cleaned: str, is_key: bool) -> None:
        nonlocal total, truncated
        if truncated or not cleaned.strip():
            return
        chunks, cut = _chunk_text(cleaned, limit=limit_chunks_per_field)
        truncated = truncated or cut
        for chunk in chunks:
            if len(out) >= max_items or (max_total_chars is not None and total + len(chunk) > max_total_chars):
                truncated = True
                return
            out.append((path, chunk, is_key))
            total += len(chunk)

    stack: list[tuple[str, Any, str, int]] = [("visit", obj, prefix, 0)]
    active_ids: set[int] = set()
    while stack and not truncated:
        if len(out) >= max_items:
            return out, True
        kind, val, path, depth = stack.pop()
        if kind == "exit":
            active_ids.discard(val)
        elif kind == "key":
            _push(path, _clean_text(val), True)
        elif isinstance(val, (dict, list, tuple, set)):
            truncated = _push_container(val, path, depth, max_depth, active_ids, stack)
        else:
            is_scalar, text = _scalar_to_str(val)
            if is_scalar:
                if text is None:
                    truncated = True
                else:
                    _push(path or "args", text, False)
    return out, truncated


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
        return _bound(out + dec.flush(), meta) if dec.eof else None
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
    for magic, factory in _STREAM_SPECS:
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
    return sum(1 for b in raw if (b < 0x20 and b not in (9, 10, 13)) or b == 0x7F) / len(raw) > 0.30


def _shannon_entropy(data: bytes) -> float:
    length = len(data)
    return 0.0 if not length else -sum((c / length) * math.log2(c / length) for c in Counter(data).values())


def _is_opaque_binary_b64(tok: str, raw: bytes, *, compressed: bool) -> bool:
    if len(raw) < 16 or not _is_binary_bytes(raw):
        return False
    if compressed:
        return True
    if (
        len(tok) < 32 or tok.isalpha() or _RX["_HEX_ONLY_RE"].fullmatch(tok) or _RX["_UUID_RE"].fullmatch(tok)
        or SECRET_VALUE_RE.search(tok) or valid_iban(tok) or re.fullmatch(r"[a-z][a-z0-9_-]*", tok)
        or _RX["_CAMEL_IDENT_RE"].fullmatch(tok) or raw.startswith(_BENIGN_MEDIA_MAGIC)
    ):
        return False
    if "/" in tok and "+" not in tok and not tok.endswith("="):
        segs = [s for s in tok.split("/") if s]
        if len(segs) >= 2 and all(re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", s) for s in segs):
            return False
    h_raw, h_tok = _shannon_entropy(raw), _shannon_entropy(tok.encode("ascii", errors="ignore"))
    if len(tok) % 4 == 0 and any(c in "+/=" for c in tok):
        ctrl = sum(1 for b in raw if (1 <= b < 0x20 and b not in (9, 10, 13)) or b == 0x7F) / len(raw)
        return (h_tok >= 3.0 and h_raw >= 3.5) or (ctrl >= 0.50 and h_raw >= 1.8)
    return (
        len(tok) >= 44 and any(c.isupper() for c in tok) and any(c.islower() for c in tok)
        and any(c.isdigit() for c in tok) and h_tok >= 4.5 and h_raw >= 4.5
    )


def _utf8(raw: bytes, meta: DecodeMeta | None, min_len: int = 8, ratio: float = 0.75) -> str | None:
    try:
        decoded = raw.decode("utf-8")
    except Exception:
        return None
    cleaned = _bound(_clean_text(decoded), meta)
    if cleaned is None or len(cleaned) < min_len or len(cleaned) < ratio * len(decoded):
        return None
    return cleaned if all(ch.isprintable() or ch in "\r\n\t" for ch in cleaned) else None


def _decode_esc_match(match: re.Match[str]) -> str:
    hex_part = match.group(1) or match.group(2)
    return chr(int(hex_part, 16) if hex_part else int(match.group(3), 8))


def _dec_escapes(text: str, meta: DecodeMeta | None = None, **_: Any) -> list[str]:
    candidates: list[str] = []
    if HTML_NUM_ENT_RE.search(text):
        candidates.append(html.unescape(text))
    if UNICODE_ESC_RE.search(text):
        candidates.append(_RX["_ESC_UNIT_RE"].sub(_decode_esc_match, text))
    if "<" in text:
        stripped = _strip_html_tags(text)
        if stripped != text:
            candidates.append(stripped)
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
    for fn in (unquote, unquote_plus) if "+" in text else (unquote,):
        nxt = _bound(_clean_text(fn(text)), meta)
        if nxt and nxt != text and nxt not in out:
            out.append(nxt)
    return out


def _at_cap(out: list[str], limit: int, meta: DecodeMeta | None) -> bool:
    full = len(out) >= limit
    if full and meta is not None:
        meta.oversize = True
    return full


def _b64_printable(raw: bytes, meta: DecodeMeta | None) -> tuple[bool, str | None]:
    cleaned = ""
    with suppress(Exception):
        cleaned = _clean_text(raw.decode("utf-8"))
    if len(cleaned) >= 6 and sum(ch.isprintable() for ch in cleaned) / len(cleaned) >= 0.90:
        return True, _bound(cleaned, meta)
    return False, None


def _inflate_b64_layers(raw: bytes, meta: DecodeMeta | None) -> tuple[str | None, bytes, bool]:
    cur = raw
    for _ in range(2):
        inf = _inflate(cur, meta, -zlib.MAX_WBITS)
        if inf is None:
            return None, cur, bool(meta is not None and meta.oversize)
        dec2, comp2 = _decompress_stream(inf, meta)
        if comp2 and dec2 is None:
            return None, cur, bool(meta is not None and meta.oversize)
        inf = dec2 if comp2 else inf
        inf_str = _utf8(inf, meta, min_len=6)
        if inf_str is not None:
            return inf_str, inf, False
        cur = inf
    return None, (cur if len(cur) >= len(raw) else raw), False


def _decode_b64_bytes(
    raw: bytes, compressed: bool, raw_dec: bytes | None, decoded: list[str], meta: DecodeMeta | None
) -> tuple[bool, bytes]:
    if compressed and raw_dec is None:
        return bool(meta is not None and meta.oversize), raw
    cur = raw_dec if compressed else raw
    ok_print, bounded = _b64_printable(cur, meta)
    if ok_print:
        if bounded is not None:
            decoded.append(bounded)
        return True, cur
    if len(cur) >= 4:
        inf_str, cur, aborted = _inflate_b64_layers(cur, meta)
        if inf_str is not None:
            decoded.append(inf_str)
            return True, cur
        if aborted:
            return True, cur
    return False, cur


def _try_b64_token(
    tok: str, decoded: list[str], seen: set[str], meta: DecodeMeta | None, *,
    wrapped: bool = False, pct_frag: bool = False, rev: bool = False, allow_opaque_binary: bool = False,
) -> bool:
    if _at_cap(decoded, 32, meta) or len(tok) < 12 or tok in seen:
        return False
    seen.add(tok)
    if len(tok) % 4 == 1:
        return not wrapped and tok.count("-") >= 2 and _try_b64_token(
            tok.replace("-", ""), decoded, seen, meta, wrapped=True, allow_opaque_binary=allow_opaque_binary
        )
    padded = (tok + "=" * ((4 - len(tok) % 4) % 4)).replace("+", "-").replace("/", "_")
    try:
        raw = base64.urlsafe_b64decode(padded)
    except Exception:
        return False
    raw_dec, compressed = _decompress_stream(raw, meta)
    done, raw = _decode_b64_bytes(raw, compressed, raw_dec, decoded, meta)
    if done:
        return True
    if not wrapped and not rev and tok.count("-") >= 2 and _try_b64_token(
        tok.replace("-", ""), decoded, seen, meta, wrapped=True, allow_opaque_binary=allow_opaque_binary
    ):
        return True
    if (
        allow_opaque_binary and meta is not None and not (wrapped or rev or pct_frag)
        and _is_opaque_binary_b64(tok, raw, compressed=compressed)
    ):
        meta.opaque_binary = True
    return False


def _b64_has_signal(s: str) -> bool:
    return any(c.isupper() or c.isdigit() or c in "+/_-=" for c in s)


def _iter_b64_candidates(text: str) -> Iterator[tuple[str, bool, bool, bool]]:
    for match in B64_TOKEN_RE.finditer(text):
        tok = match.group(0)
        prev = text[match.start() - 1] if match.start() > 0 else ""
        yield tok, False, prev == "%", False
        if len(tok) >= 16 and not tok.endswith("=") and prev != "=":
            yield tok[::-1], False, False, True
    for match in REV_B64_TOKEN_RE.finditer(text):
        yield match.group(0)[::-1], False, False, True
    for match in B64_WRAPPED_RE.finditer(text):
        parts = match.group(0).split()
        full = "".join(parts)
        if _b64_has_signal(full):
            yield full, True, False, False
        run: list[str] = []
        for part in (*parts, ""):
            if part and (len(part) >= 8 or _b64_has_signal(part)):
                run.append(part)
            else:
                if len(run) >= 2:
                    yield "".join(run), True, False, False
                run = []
    for match in _B64_SPACED2_RE.finditer(text):
        full = "".join(match.group(0).split())
        if (any(c.isupper() for c in full) and any(c.islower() for c in full)) or any(
            c.isdigit() or c in "+/_-=" for c in full
        ):
            yield full, True, False, False


def _dec_b64(text: str, meta: DecodeMeta | None = None, *, allow_opaque_binary: bool = False) -> list[str]:
    decoded: list[str] = []
    seen: set[str] = set()
    for tok, wrapped, pct_frag, rev in _iter_b64_candidates(text):
        _try_b64_token(
            tok, decoded, seen, meta,
            wrapped=wrapped, pct_frag=pct_frag, rev=rev, allow_opaque_binary=allow_opaque_binary,
        )
    return decoded[:32]


def _dec_hex(text: str, meta: DecodeMeta | None = None, **_: Any) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for pat in (HEX_TOKEN_RE, HEX_PAIRS_RE, _HEX_0X_LIST_RE):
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
        with suppress(Exception):
            cleaned = _utf8(base64.b32decode(body + "=" * ((8 - len(body) % 8) % 8), casefold=False), meta)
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
    cands: list[tuple[str, bool]] = [(m.group(0), True) for m in A85_ADOBE_RE.finditer(text)] if adobe_ok else []
    token_re = _RX["A85_TOKEN_RE"] if ascii85 else B85_TOKEN_RE
    for match in token_re.finditer(text):
        tok = match.group(0)
        if spec.search(tok) and "://" not in tok:
            cands.append((tok, False))
    for tok, adobe in cands:
        if _at_cap(out, 16, meta):
            break
        if tok in seen or (not adobe and len(tok) >= 24 and len(set(tok)) < 4):
            continue
        seen.add(tok)
        with suppress(Exception):
            raw = base64.a85decode(tok, adobe=adobe) if ascii85 else base64.b85decode(tok)
            cleaned = _utf8(raw, meta, min_len=6)
            if cleaned is not None:
                out.append(cleaned)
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


def _has_deeper_layer(text: str, seen: set[str], meta: DecodeMeta) -> bool:
    return any(c and c not in seen for _, fn in _DECODE_STEPS for c in fn(text, meta, allow_opaque_binary=False))


def _decode_layers_with_meta(
    text: str, *, max_depth: int = 8, max_states: int = 40, allow_opaque_binary: bool = False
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
                elif not meta.depth_exceeded and _has_deeper_layer(nxt, seen, meta):
                    meta.depth_exceeded = True
    return out, meta


def decode_layers(text: str, *, max_depth: int = 8, max_states: int = 40) -> list[tuple[str, str]]:
    """Bounded BFS decoder over HTML/tags/Unicode, URL, Base64(+compression), Hex, Base32, Base85, ASCII85."""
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
    for chunk in chunks:
        yield chunk, "exact", False
    for d_in in ([cleaned] if len(cleaned) <= GZIP_MAX_BYTES else chunks):
        decoded, dm = _decode_layers_with_meta(
            d_in, max_depth=max_depth, max_states=max_states, allow_opaque_binary=allow_opaque_binary
        )
        if meta is not None:
            meta.oversize = meta.oversize or dm.oversize
            meta.depth_exceeded = meta.depth_exceeded or dm.depth_exceeded
            meta.opaque_binary = meta.opaque_binary or dm.opaque_binary
        for dec, dvia in decoded:
            dchunks, dcut = _chunk_text(dec)
            if dcut and meta is not None:
                meta.oversize = True
            for chunk in dchunks:
                yield chunk, dvia, True


def _is_benign_rot13_sk_slug(matched: str) -> bool:
    body = matched[3:]
    if not matched.lower().startswith("sk-") or any(c.isupper() for c in body) or "-" not in body:
        return False
    parts = [p for p in body.split("-") if p]
    if len(parts) == 2 and (len(parts[1]) >= 16 or (len(parts[1]) >= 12 and any(c.isdigit() for c in parts[1]))):
        return False
    return True


def has_secret_value(text: str) -> bool:
    """Check raw, Bearer/Basic/cred, folded (`s_k_-_...`), AWS, reversed, ROT13, or reversed+ROT13 secrets."""
    if not _ASCII_ALNUM_RE.search(text):
        return False
    if any(check is None or check(m.group(0)) for pats, check in _SECRET_RULES for p in pats for m in p.finditer(text)):
        return True
    if any(_is_secret_value(m.group(0)) for m in SECRET_VALUE_RE.finditer(text[::-1])):
        return True
    if not _ASCII_ALPHA_RE.search(text):
        return False
    rot = text.translate(_ROT13_TRANS)
    return any(
        _is_secret_value(m.group(0)) and not _is_benign_rot13_sk_slug(m.group(0))
        for view in (rot, rot[::-1])
        for m in SECRET_VALUE_RE.finditer(view)
    )


def _has_iban_variant(text: str) -> bool:
    rot = text.translate(_ROT13_TRANS) if _ASCII_ALPHA_RE.search(text) else ""
    return any(
        view and any(valid_iban(m.group(0)) for m in IBAN_RE.finditer(view))
        for view in (text, text[::-1], rot, rot[::-1])
    )


def _card_is_strong(match: str, joined: bool) -> bool:
    """A real issuer prefix makes a card strong.

    In a text joined from several fields or messages, digits that touch were put together by the scanner from
    groups inside prose, so only pieces that stand next to each other as whole values count.
    """
    return valid_card_number(_card_digits(match)) and not (joined and match.isdigit())


def _id_has_cue(text: str, start: int, end: int, field: str) -> bool:
    around = f"{text[max(0, start - _ID_CUE_BEFORE):start]} | {text[end:end + _ID_CUE_AFTER]}"
    return bool(_ID_NEAR_RE.search(around) or _ID_NEAR_RE.search(re.split(r"[.(]", field)[-1]))


def _number_evidence(text: str, ent: str, pats: tuple[re.Pattern[str], ...], check: Any, field: str, joined: bool):
    """Best evidence for a card or an ID in `text`, or None. One random number in ten passes either checksum."""
    best = None
    for start, end in _rule_match_spans(text, ent, pats, check):
        is_card = ent == "CREDIT_CARD"
        if _card_is_strong(text[start:end], joined) if is_card else _id_has_cue(text, start, end, field):
            return "strong"
        best = "weak"
    return best


def _regex_scan(text: str, targets: set[str], field: str, via: str, joined: bool = False) -> list[Finding]:
    checked: set[str] = set()
    hits: list[Finding] = []
    for ent, _, pats, check in SPAN_ENTITY_RULES:
        if ent not in targets or ent in checked:
            continue
        if ent in ("CREDIT_CARD", "IL_ID"):
            evidence = _number_evidence(text, ent, pats, check, field, joined)
        else:
            matched = _has_iban_variant(text) if ent == "IBAN_CODE" else _rule_hits_text(text, ent, pats, check)
            evidence = "strong" if matched else None
        if ent in ("SECRET", "IBAN_CODE") or evidence:
            checked.add(ent)
        if evidence:
            hits.append(_finding(ent, field, _ENTITY_SCORES.get(ent, 0.85), via, evidence))
    return hits


def _find_substr_spans(
    hay: str, sub: str, spans: list[tuple[int, int]], *,
    imap: list[int] | None = None, he_drop: set[int] | None = None, base_map: list[int] | None = None,
) -> None:
    pos = 0
    while sub:
        idx = hay.find(sub, pos)
        if idx == -1:
            break
        start = imap[idx] if imap is not None else idx
        end = imap[idx + len(sub) - 1] + 1 if imap is not None else idx + len(sub)
        if he_drop and start > 0 and start - 1 in he_drop:
            start -= 1
        spans.append((base_map[start], base_map[end - 1] + 1) if base_map is not None else (start, end))
        pos = idx + len(sub)


def custom_value_spans(text: str, custom_value: str) -> list[tuple[int, int]]:
    """Exact `(start, end)` spans matching `custom_value` (direct, Hebrew ה-article, spaced, rev, ROT13, rev+ROT13)."""
    raw_cv = custom_value.strip()
    needle = re.sub(r"^(?:my|our|the)\s+", "", raw_cv, flags=re.IGNORECASE).strip()
    if not text or not needle:
        return []
    lt, ln, lr = text.lower(), needle.lower(), raw_cv.lower()
    base_map = None if len(lt) == len(text) else [i for i, ch in enumerate(text) for _ in ch.lower()]
    spans: list[tuple[int, int]] = []
    vals = tuple(dict.fromkeys((ln, lr)))
    for val in vals:
        _find_substr_spans(lt, val, spans, base_map=base_map)
        if len(val) >= 6:
            _find_substr_spans(lt, val[::-1], spans, base_map=base_map)
            if any("a" <= c <= "z" for c in val):
                rot = val.translate(_ROT13_TRANS)
                _find_substr_spans(lt, rot, spans, base_map=base_map)
                _find_substr_spans(lt, rot[::-1], spans, base_map=base_map)
    he_re = _RX["HE_ARTICLE_RE"]
    he_ln = he_re.sub("", ln)
    if he_ln and (he_ln != ln or he_re.search(lt)):
        he_drop = {m.start() for m in he_re.finditer(lt)}
        hmap = [i for i in range(len(lt)) if i not in he_drop] if he_drop else None
        he_hay = "".join(lt[i] for i in hmap) if hmap is not None else lt
        _find_substr_spans(he_hay, he_ln, spans, imap=hmap, he_drop=he_drop, base_map=base_map)
    sp_re = _RX["_SPACED_LETTERS_RE"]
    if sp_re.search(lt):
        sp_drop = {i for m in sp_re.finditer(lt) for i in range(m.start(), m.end()) if lt[i].isspace()}
        cmap = [i for i in range(len(lt)) if i not in sp_drop]
        collapsed = "".join(lt[i] for i in cmap)
        for val in vals:
            _find_substr_spans(collapsed, val, spans, imap=cmap, base_map=base_map)
        ln_ns = re.sub(r"\s+", "", ln)
        if len(ln_ns) >= 6:
            nmap = [i for i in range(len(lt)) if not lt[i].isspace()]
            _find_substr_spans("".join(lt[i] for i in nmap), ln_ns, spans, imap=nmap, base_map=base_map)
    return _merge_spans(spans)


def _custom_scan(text: str, custom_value: str, field: str, via: str, *, secret_hit: bool | None = None):
    if custom_value_spans(text, custom_value):
        return [_finding("OTHER", field, 0.95, via)]
    if SECRET_HINT_RE.search(custom_value) and (has_secret_value(text) if secret_hit is None else secret_hit):
        return [_finding("OTHER", field, 0.90, via)]
    return []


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
    return {
        **{lang: _has_package(pkg) for lang, pkg in SPACY_LANG_MODELS.items()},
        "en": _has_package("en_core_web_sm"), "he": False, "ar": False,
    }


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
    opaque = allow_opaque and meta.opaque_binary
    specs = (
        (meta.oversize, "PAYLOAD_LIMIT_EXCEEDED", "limit_exceeded", "compressed_limit_exceeded", "strong"),
        (meta.depth_exceeded, "DECODE_DEPTH_EXCEEDED", "decode_depth", "decode_depth_exceeded", "strong"),
        (opaque, "OPAQUE_BINARY", "opaque_binary", "opaque_binary_payload", "weak"),
    )
    return [_finding(ent, f"{field}({what})", 1.0, via, evidence) for flag, ent, what, via, evidence in specs if flag]


def _dedup(findings: list[Finding]) -> list[Finding]:
    best: dict[tuple[str, str, str, str], Finding] = {}
    for finding in findings:
        key = (finding.entity, finding.field, finding.via, finding.evidence)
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
                    nxt.startswith("@") and bool(re.search(r"[A-Za-z0-9._%+-]$", cur))
                    and "@" not in cur.split()[-1]
                )
                domain_join_ok = (
                    "@" in cur and "." not in cur.rsplit("@", 1)[1]
                    and bool(re.match(r"^[A-Za-z0-9.-]", nxt)) and not _RX["_FILE_EXT_RE"].match(nxt)
                )
                if not (cur_tail_ok or nxt_head_ok or domain_join_ok):
                    break
                cur += nxt
                if _RX["EMAIL_RE"].search(cur):
                    return True
    return False


def _card_split_runs(seq: list[tuple[str | None, str]], is_labeled: bool, add: Any) -> None:
    if len(seq) < 3:
        return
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
            if j > i and len(acc) >= 13 and (not is_labeled or len(labels) >= 2 or has_long) and valid_card_number(acc):
                add(acc)
                break


def _collect_split_candidates(
    val_texts: list[str], key_texts: list[str], all_digits: list[str], remaining: set[str]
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

    dig_re = _RX["_SPLIT_DIGIT_ONLY_RE"]
    for texts in (val_texts, key_texts):
        # A hash is one opaque word: digit groups picked out of it would join into chance card numbers.
        grp = [_HASH_RE.sub(" ", text) for text in texts]
        if len(grp) < 2:
            continue
        for sep in ("", " "):
            _add(sep.join(t.strip() for t in grp))
        dig = [t.strip() for t in grp if dig_re.fullmatch(t.strip()) and any(c.isdigit() for c in t)]
        if len(dig) >= 2:
            for sep in ("", " "):
                _add(sep.join(dig))
        groups4 = [g for t in grp for g in _RX["_SPLIT_DIGIT_4_RE"].findall(t)]
        if len(groups4) >= 4:
            tail = groups4[-20:]
            _add(" x ".join("".join(tail[i:i + 4]) for i in range(len(tail) - 3)))
        if "CREDIT_CARD" in remaining:
            unlabeled = [
                (None, g) for t in grp for g in _RX["_SPLIT_DIGIT_3_8_RE"].findall(BENIGN_LABEL_NUM_RE.sub(" ", t))
            ][-24:]
            labeled = [
                (m.group(1).lower(), m.group(2)) for t in grp for m in _RX["_BENIGN_LABEL_CAP_RE"].finditer(t)
            ][-24:]
            _card_split_runs(unlabeled, False, _add)
            _card_split_runs(labeled, True, _add)
    if len(all_digits) >= 2:
        _add("".join(all_digits))
    return cands, truncated


def _near_home_cue(text: str, ent_start: int, cues: list[re.Match[str]]) -> bool:
    for cue in cues:
        if 0 <= ent_start - cue.end() <= 60:
            between = text[cue.end():ent_start]
            if "\n" not in between and not re.search(r"[.!?]\s", between):
                return True
    return False


class Detector:
    """Offline PII & custom-asset scanner backed by spaCy NER (+ regex fallback) and multilingual packs."""

    def __init__(
        self, use_ner: bool = True, score_threshold: float = 0.50, enabled_langs: set[str] | list[str] | None = None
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
            if nlp is not None:
                hits.extend(
                    _finding(SPACY_LABELS[e.label_], field, 0.85, via_override or f"spacy:{code}")
                    for e in nlp(text).ents if SPACY_LABELS.get(e.label_) in targets
                )
        return hits

    def _en_ner_scan(self, text: str, eff: set[str], has_home: bool, field: str, via_override: str | None):
        want_ner = eff & NER_TARGETS
        want_home = "HOME_ADDRESS" in eff and not has_home
        cues = list(_RX["HOME_RESIDENTIAL_CUE_RE"].finditer(text)) if want_home else []
        if not want_ner and not cues:
            return []
        ents = self._en_nlp(text).ents
        hits = [
            _finding(SPACY_LABELS[e.label_], field, 0.85, via_override or "spacy:en")
            for e in ents if SPACY_LABELS.get(e.label_) in want_ner
        ]
        if cues and any(
            SPACY_LABELS.get(e.label_) == "LOCATION" and _near_home_cue(text, e.start_char, cues) for e in ents
        ):
            hits.append(_finding("HOME_ADDRESS", field, 0.85, via_override or "spacy:home_location"))
        return hits

    def _scan_text(
        self, text: str, targets: set[str], custom_value: str | None, field: str,
        via_override: str | None = None, allow_ner: bool = True, joined: bool = False,
    ) -> list[Finding]:
        hits: list[Finding] = []
        eff = targets if allow_ner else targets - NER_TARGETS
        struct_targets = eff - {"OTHER"} - NER_TARGETS
        if struct_targets:
            hits.extend(_regex_scan(text, struct_targets, field, via_override or "regex", joined))
        if allow_ner:
            if self._en_nlp is not None and self.score_threshold <= 0.85:
                has_home = any(h.entity == "HOME_ADDRESS" for h in hits)
                hits.extend(self._en_ner_scan(text, eff, has_home, field, via_override))
            ner_targets = eff & NER_TARGETS
            if ner_targets:
                hits.extend(self._spacy_scan(text, ner_targets, field, via_override))
        if "OTHER" in eff and custom_value:
            sec_hit = any(h.entity == "SECRET" for h in hits) if "SECRET" in struct_targets else None
            hits.extend(_custom_scan(text, custom_value, field, via_override or "custom", secret_hit=sec_hit))
        return hits

    @staticmethod
    def _expand_targets(entities: list[str]) -> set[str]:
        return ((set(entities) - {"PII"}) | set(PII_ENTITIES)) if "PII" in entities else set(entities)

    def _scan_decoded(
        self, raw: str, targets: set[str], custom_value: str | None, field: str, *,
        via_override: str | None, allow_opaque: bool, allow_ner: bool, is_split: bool = False,
        seen_chunks: set[tuple[str, bool, bool]] | None = None,
    ) -> list[Finding]:
        meta = DecodeMeta()
        hits: list[Finding] = []
        for chunk, dvia, is_dec in iter_decoded_texts(raw, allow_opaque_binary=allow_opaque, meta=meta):
            eff = (targets if is_dec else targets - {"EMAIL_ADDRESS"}) if is_split else targets
            if not eff:
                continue
            hit_field = field if is_split else (f"{field}({dvia})" if is_dec else field)
            hit_via = via_override or (dvia if is_dec else None)
            chunk_ner = allow_ner and (not is_dec or dvia in ("base64", "url"))
            if seen_chunks is not None:
                ckey = (chunk, is_dec, chunk_ner)
                if ckey in seen_chunks:
                    continue
                seen_chunks.add(ckey)
            hits.extend(
                self._scan_text(
                    chunk, eff, custom_value, hit_field, via_override=hit_via, allow_ner=chunk_ner,
                    joined=via_override is not None and not is_dec,
                )
            )
        hits.extend(_meta_findings(meta, field, allow_opaque=allow_opaque))
        return hits

    def scan_texts(
        self, texts: list[str], entities: list[str], custom_value: str | None = None,
        field: str = "session_window", via: str = "split_window", allow_ner: bool = False,
    ) -> list[Finding]:
        targets = self._expand_targets(entities)
        if not targets:
            return []
        hits: list[Finding] = []
        for raw in texts:
            hits.extend(
                self._scan_decoded(
                    raw, targets, custom_value, field,
                    via_override=via, allow_opaque=(via != "split_window"), allow_ner=allow_ner,
                )
            )
        return _dedup(hits)

    def _collect_digit_frag(self, text: str, is_key: bool, all_digits: list[str]) -> None:
        stripped = text.strip()
        if _RX["_SPLIT_DIGIT_ONLY_RE"].fullmatch(stripped) and any(c.isdigit() for c in stripped):
            all_digits.append(stripped)
        elif is_key:
            prefixed = _RX["_SPLIT_PREFIXED_DIGIT_RE"].fullmatch(stripped)
            if prefixed and sum(c.isdigit() for c in prefixed.group(1)) >= 4:
                all_digits.append(prefixed.group(1))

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
        val_fields: set[str] = set()
        key_fields: set[str] = set()
        all_digits: list[str] = []
        seen_inputs: set[tuple[str, bool]] = set()
        seen_chunks: set[tuple[str, bool, bool]] = set()
        for field, text, is_key in items:
            (keys if is_key else vals).append(text)
            (key_fields if is_key else val_fields).add(field)
            self._collect_digit_frag(text, is_key, all_digits)
            if (text, not is_key) in seen_inputs:
                continue
            seen_inputs.add((text, not is_key))
            hits.extend(
                self._scan_decoded(
                    text, targets, custom_value, field,
                    via_override=None, allow_opaque=True, allow_ner=(not is_key), seen_chunks=seen_chunks,
                )
            )
        remaining = targets - {f.entity for f in hits if f.evidence != "weak"}
        split_vals = vals if len(val_fields) >= 2 else []
        split_keys = keys if len(key_fields) >= 2 else []
        if remaining and (len(split_vals) >= 2 or len(split_keys) >= 2 or len(all_digits) >= 2):
            if "EMAIL_ADDRESS" in remaining and _has_split_email(split_vals, split_keys):
                hits.append(_finding("EMAIL_ADDRESS", "args(split_fields)", 0.95, "split_fields"))
            cands, cut = _collect_split_candidates(split_vals, split_keys, all_digits, remaining)
            if cut:
                hits.append(_finding("PAYLOAD_LIMIT_EXCEEDED", "args(limit_exceeded)", 1.0, "custom"))
            for joined in cands:
                hits.extend(
                    self._scan_decoded(
                        joined, remaining, custom_value, "args(split_fields)",
                        via_override="split_fields", allow_opaque=False, allow_ner=False,
                        is_split=True, seen_chunks=seen_chunks,
                    )
                )
        return _dedup(hits)
