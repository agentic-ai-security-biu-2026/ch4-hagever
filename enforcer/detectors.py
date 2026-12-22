"""Offline PII & sensitive-data detector powered by spaCy NER + custom IL/HE/OTHER recognizers.

Unified around `iter_decoded_texts()` and `canonicalize_with_map()` (shared with `honeytokens`, `vault`, and
`window`). All findings are strictly redacted: raw sensitive values never leave this module.
"""
from __future__ import annotations

import base64
import bz2
import html
import importlib.util
import json
import lzma
import math
import os
import re
import threading
import unicodedata
import zlib
from collections import Counter, deque
from collections.abc import Callable, Collection, Iterator
from contextlib import suppress
from dataclasses import dataclass, replace
from dataclasses import field as dataclass_field
from functools import partial
from itertools import groupby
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

B32_TOKEN_RE = _RX["B32_TOKEN_RE"]
B64_TOKEN_RE = _RX["B64_TOKEN_RE"]
B64_WRAPPED_RE = _RX["B64_WRAPPED_RE"]
BENIGN_LABEL_NUM_RE = _RX["BENIGN_LABEL_NUM_RE"]
BENIGN_LABEL_WORD_RE = _RX["BENIGN_LABEL_WORD_RE"]
HEX_PAIRS_RE = _RX["HEX_PAIRS_RE"]
HEX_TOKEN_RE = _RX["HEX_TOKEN_RE"]
HTML_NUM_ENT_RE = _RX["HTML_NUM_ENT_RE"]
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
_HEX_0X_LIST_RE = re.compile(_T["HEX_0X_LIST_RE"])
_B64_SPACED2_RE = re.compile(_T["B64_SPACED2_RE"])
_SIMPLE_HTML_TAG_RE = re.compile(r"</?[A-Za-z][A-Za-z0-9]{0,15}(?:\s+[^<>]{0,80})?/?>")
_GREEK_CYR_RE = re.compile(r"[\u0370-\u052f]")
_ASCII_ALNUM_RE = re.compile(r"[A-Za-z0-9]")
# Visa, Mastercard (both ranges), Discover, Maestro and UnionPay (62), JCB, American Express, Diners Club
_ISSUER_PREFIX_RE = re.compile(
    r"4|5[1-5]|2(?:22[1-9]|2[3-9]|[3-6]|7[01]|720)|6(?:011|4[4-9]|5|2)|35(?:2[89]|[3-8])|3[47]|3(?:0[0-5]|[689])"
)
# A card in its usual shape. It is found next to another number too: "1. 4532 0151 1283 0366 12/27".
_CARD_SHAPE_RE = re.compile(
    r"(?<!\d)(?:\d{13,19}|\d{4}([ .\-/_]{1,3})\d{4}\1\d{4}\1\d{4}|\d{4}([ .\-/_]{1,3})\d{6}\2\d{5})(?!\d)"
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
_LONGEST_NUMBER = 48
_DATE_OR_TIME_RE = re.compile(
    r"(?<!\d)(?:(?:19|20)\d\d([-/.])(?:0?[1-9]|1[0-2])\1(?:0?[1-9]|[12]\d|3[01])"
    r"|(?:0?[1-9]|[12]\d|3[01])([-/.])(?:0?[1-9]|1[0-2])\2(?:19|20)\d\d"
    r"|(?<!:)(?:[01]?\d|2[0-3]):[0-5]\d:[0-5]\d(?:[.,]\d{1,9})?(?!:))(?!\d)"
)
_MAX_NEST_DEPTH = 64
_MAX_INT_BITS = 14000
_ROT13_TRANS = str.maketrans(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
    "NOPQRSTUVWXYZABCDEFGHIJKLMnopqrstuvwxyzabcdefghijklm",
)

SPACY_LABELS = _T["constants"]["SPACY_LABELS"]
SPACY_LANG_MODELS = _T["constants"]["SPACY_LANG_MODELS"]
NER_TARGETS = _SET["NER_TARGETS"]
_BENIGN_MEDIA_MAGIC = tuple(bytes.fromhex(h) for h in _T["benign_media_magic_hex"])
_DETECTOR_CONFUSABLE = str.maketrans(*_T["confusable"])
_RAW_DEFLATE = partial(zlib.decompressobj, -zlib.MAX_WBITS)
_STREAM_SPECS = (
    ((b"\x1f\x8b",), partial(zlib.decompressobj, 16 + zlib.MAX_WBITS)),
    ((b"\x78\x01", b"\x78\x5e", b"\x78\x9c", b"\x78\xda"), zlib.decompressobj),
    ((b"BZh",), bz2.BZ2Decompressor),
    ((b"\xfd7zXZ\x00", b"\x5d\x00\x00"), lzma.LZMADecompressor),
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


_IBAN_START_RE = re.compile(r"(?<![A-Z0-9])([A-Z]{2})[\s.\-/_:|]{0,2}\d{2}", re.IGNORECASE)
_IBAN_BY_COUNTRY = {
    country: re.compile(rf"[A-Z]{{2}}(?:[\s.\-/_:|]{{0,2}}[A-Z0-9]){{{int(length) - 2}}}(?![A-Z0-9])", re.IGNORECASE)
    for length, countries in _T["IBAN_COUNTRIES_BY_LENGTH"].items() for country in countries.split()
}


class _IbanPattern:
    """Finds IBANs in the way of a compiled pattern.

    The country gives the length, so the words and numbers around an IBAN cannot hide it.
    """

    def finditer(self, text: str, start: int = 0, end: int | None = None) -> Iterator[re.Match[str]]:
        end = len(text) if end is None else end
        for match in _RX["IBAN_RE"].finditer(text, start, end):
            if match.group(0)[:2].upper() not in _IBAN_BY_COUNTRY and valid_iban(match.group(0)):
                yield match
        for head in _IBAN_START_RE.finditer(text, start, end):
            shape = _IBAN_BY_COUNTRY.get(head.group(1).upper())
            exact = shape.match(text, head.start(), end) if shape else None
            if exact and _digit_count(exact.group(0)) >= 8 and valid_iban(exact.group(0)):
                yield exact


IBAN_RE = _IbanPattern()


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


def _id_has_cue(text: str, start: int, end: int, field: str) -> bool:
    around = f"{text[max(0, start - _ID_CUE_BEFORE):start]} | {text[end:end + _ID_CUE_AFTER]}"
    return bool(_ID_NEAR_RE.search(around) or _ID_NEAR_RE.search(re.split(r"[.(]", field)[-1]))


def _digit_count(text: str) -> int:
    return sum(map(str.isdigit, text))


def _is_foreign_phone(raw: str) -> bool:
    """A phone number of a country without its own pattern. After +972 only a real Israeli number counts."""
    return not raw.startswith("+972") and valid_intl_phone(raw)


def _is_part_of_other_number(text: str, start: int, end: int) -> bool:
    """True when the digits are a part of a longer phone number or IBAN, or share digits with a date or a time."""
    around = max(0, start - _LONGEST_NUMBER), end + _LONGEST_NUMBER
    size = _digit_count(text[start:end])  # a landline such as 048149843 is as long as an ID, so it explains nothing
    longer = ((_RX["IL_PHONE_RE"], None), (_RX["INTL_PHONE_RE"], _is_foreign_phone), (IBAN_RE, valid_iban))
    return any(
        match.start() <= start and end <= match.end() and _digit_count(match.group(0)) > size
        and (check is None or check(match.group(0)))
        for pattern, check in longer for match in pattern.finditer(text, *around)
    ) or any(match.start() < end and start < match.end() for match in _DATE_OR_TIME_RE.finditer(text, *around))


def _is_benign_il_id(text: str, start: int, end: int, field: str) -> bool:
    prefix = text[max(0, start - 32):start]
    if NON_ID_PREFIX_RE.search(prefix) and not ID_CUE_RE.search(prefix):
        return True
    return _is_part_of_other_number(text, start, end) and not _id_has_cue(text, start, end, field)


def _is_benign_card(text: str, start: int, end: int, _field: str) -> bool:
    return not valid_card_number(_card_digits(text[start:end])) and _is_part_of_other_number(text, start, end)


def _is_benign_home_addr(text: str, start: int, _end: int, _field: str) -> bool:
    return bool(NON_HOME_ADDR_PREFIX_RE.search(text[max(0, start - 40):start]))


_CTX_REJECT = {"CREDIT_CARD": _is_benign_card, "IL_ID": _is_benign_il_id, "HOME_ADDRESS": _is_benign_home_addr}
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
    ("CREDIT_CARD", 2, (_RX["CC_RE"], _RX["CC_4X4_SEP_RE"], _RX["CC_8X8_SEP_RE"], _CARD_SHAPE_RE), _card_ok),
    ("IBAN_CODE", 3, (IBAN_RE,), valid_iban),
    ("IL_ID", 4, (_RX["IL_ID_RE"], _RX["IL_ID_3X3_SEP_RE"]), valid_il_id),
    ("EMAIL_ADDRESS", 5, (_RX["EMAIL_RE"],), None),
    ("PHONE_NUMBER", 6, (_RX["IL_PHONE_RE"], _RX["US_PHONE_RE"]), None),
    ("PHONE_NUMBER", 6, (_RX["INTL_PHONE_RE"],), valid_intl_phone),
    ("HOME_ADDRESS", 7, (_RX["HOME_ADDR_EN_RE"], _RX["HOME_ADDR_EU_RE"], _RX["HOME_ADDR_HE_RE"]), None),
)


def _rule_match_spans(
    text: str, ent: str, pats: tuple[re.Pattern[str], ...], check: Any, field: str = ""
) -> Iterator[tuple[int, int]]:
    reject = _CTX_REJECT.get(ent)
    for pat in pats:
        for match in pat.finditer(text):
            if (not check or check(match.group(0))) and (reject is None or not reject(text, *match.span(), field)):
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


def canonicalize_with_map(
    text: str, *, strip_html: bool = False, fold_homoglyphs: bool = True, collapse_ws: bool = False
) -> tuple[str, list[int]]:
    """NFKC + Unicode Nd digit folding + invisible/control stripping + separator/homoglyph folding + raw index map."""
    if not text:
        return "", []
    in_html = {i for span in (_html_tag_ranges(text) if strip_html else ()) for i in range(*span)}
    has_mix = fold_homoglyphs and not text.isascii() and _GREEK_CYR_RE.search(text)
    mixed = _RX["_MIXED_SCRIPT_TOK_RE"].finditer(text) if has_mix else ()
    in_mixed_script = {i for match in mixed for i in range(*match.span())}
    out: list[str] = []
    idx_map: list[int] = []
    prev_ws = False
    dots = _SET["DOTS"]
    for i, ch in enumerate(text):
        if i in in_html:
            continue
        cat = unicodedata.category(ch)
        if cat in ("Cf", "Mn", "Me") or (cat == "Cc" and ch not in "\t\n\r"):
            continue
        if i in in_mixed_script:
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


@dataclass(frozen=True)
class _Scan:
    """What one scan looks for. `seen` holds the texts that were already searched."""

    targets: set[str]
    custom_value: str | None = None
    number_tag: Callable[[str], str | None] | None = None
    seen: set[tuple[str, bool, bool]] = dataclass_field(default_factory=set)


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


def _scalar_to_str(val: Any) -> str | None:
    """Text of a JSON scalar; None when it is a number too long to inspect."""
    if isinstance(val, (bytes, bytearray)):
        val = val.decode("utf-8", errors="ignore")
    if isinstance(val, str):
        return _clean_text(val)
    return "" if val is None or isinstance(val, bool) or not isinstance(val, (int, float)) else _safe_num_str(val)


def _walk(
    val: Any, path: str, max_depth: int, parents: frozenset[int] = frozenset()
) -> Iterator[tuple[str, str | None, bool]]:
    """Yield (path, text, is_key) for every key and scalar. A text of None means "could not be inspected"."""
    if not isinstance(val, (dict, list, tuple, set)):
        yield path or "args", _scalar_to_str(val), False
    elif len(parents) >= max_depth or id(val) in parents:
        yield path, None, False
    elif isinstance(val, dict):
        for idx, (raw_key, item) in enumerate(val.items()):
            key, prefix = str(raw_key), f"{path}." if path else ""
            yield f"{prefix}<key#{idx}>", _clean_text(key), True
            yield from _walk(item, prefix + _safe_key_segment(key, idx), max_depth, parents | {id(val)})
    else:
        for idx, item in enumerate(val):
            yield from _walk(item, f"{path}[{idx}]", max_depth, parents | {id(val)})


def _extract_strings(
    obj: Any, prefix: str = "", *, max_items: int = MAX_ITEMS, limit_chunks_per_field: bool = True,
    max_total_chars: int | None = None, max_depth: int = _MAX_NEST_DEPTH,
) -> tuple[list[tuple[str, str, bool]], bool]:
    """Return ((path, chunk, is_key) items, truncated). Truncated means that part of `obj` was not inspected."""
    out: list[tuple[str, str, bool]] = []
    total = 0
    for path, text, is_key in _walk(obj, prefix, max_depth):
        if text is None:
            return out, True
        if not text.strip():
            continue
        chunks, cut = _chunk_text(text, limit=limit_chunks_per_field)
        for chunk in chunks:
            total += len(chunk)
            if len(out) >= max_items or (max_total_chars is not None and total > max_total_chars):
                return out, True
            out.append((path, chunk, is_key))
        if cut:
            return out, True
    return out, False


@dataclass
class DecodeMeta:
    """Fail-closed decode flags shared by `iter_decoded_texts()`, `Detector`, `HoneytokenRegistry`, and `DataVault`."""

    oversize: bool = False
    depth_exceeded: bool = False
    opaque_binary: bool = False


def _bound(val: str | bytes | list[str], meta: DecodeMeta):
    if len(val) > GZIP_MAX_BYTES:
        meta.oversize = True
        return None
    return val


def _decompress(data: bytes, meta: DecodeMeta, factory: Any) -> bytes | None:
    """Unpack at most GZIP_MAX_BYTES, across concatenated members. None when `data` is damaged or too large.

    Bytes after the last complete member are not ignored: their readable part is kept, and the rest is opaque.
    """
    out = b""
    while data:
        stream = factory()
        try:
            part = stream.decompress(data, GZIP_MAX_BYTES + 1 - len(out))
        except Exception:
            break
        if _bound(out + part, meta) is None:
            return None
        if not stream.eof:
            break
        out, data = out + part, stream.unused_data
    if data and out:
        meta.opaque_binary = meta.opaque_binary or factory is not _RAW_DEFLATE
        out += bytes(byte for byte in data if 32 <= byte < 127)
    return out or None


def _decompress_stream(raw: bytes, meta: DecodeMeta) -> tuple[bytes | None, bool]:
    """Unpack `raw` if it starts like a known format. Return (data, had a known header)."""
    for magics, factory in _STREAM_SPECS:
        if raw.startswith(magics):
            return _decompress(raw, meta, factory), True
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


def _utf8(raw: bytes, meta: DecodeMeta, min_len: int = 8, ratio: float = 0.75) -> str | None:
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


def _dec_escapes(text: str, meta: DecodeMeta, _: bool = False) -> list[str]:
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


def _dec_url(text: str, meta: DecodeMeta, _: bool = False) -> list[str]:
    if not URL_PCT_RE.search(text):
        return []
    out: list[str] = []
    for fn in (unquote, unquote_plus) if "+" in text else (unquote,):
        nxt = _bound(_clean_text(fn(text)), meta)
        if nxt and nxt != text and nxt not in out:
            out.append(nxt)
    return out


def _at_cap(out: list[str], limit: int, meta: DecodeMeta) -> bool:
    full = len(out) >= limit
    meta.oversize = meta.oversize or full
    return full


def _printable_text(raw: bytes) -> str | None:
    """Text of `raw` when it is mostly printable. Up to one character in ten may be noise."""
    try:
        cleaned = _clean_text(raw.decode("utf-8"))
    except UnicodeDecodeError:
        return None
    return cleaned if len(cleaned) >= 6 and sum(map(str.isprintable, cleaned)) >= 0.9 * len(cleaned) else None


def _unpack_text(raw: bytes, meta: DecodeMeta) -> tuple[str | None, bool]:
    """Text inside decoded Base64 bytes, through up to three compression layers. Return (text, was compressed)."""
    data, compressed = _decompress_stream(raw, meta)
    for layer in range(3):
        if data is None:
            break
        text = _printable_text(data) if layer == 0 else _utf8(data, meta, min_len=6)
        if text is not None:
            return _bound(text, meta), compressed
        data = _decompress(data, meta, _RAW_DEFLATE) if len(data) >= 4 else None
        if data is not None:
            data = _decompress_stream(data, meta)[0]
    return None, compressed


def _try_b64_token(
    tok: str, decoded: list[str], seen: set[str], meta: DecodeMeta, *, plain: bool, allow_opaque_binary: bool
) -> bool:
    """Decode one candidate into `decoded`. `plain` marks a token as written: not re-joined, reversed or cut."""
    if _at_cap(decoded, 32, meta) or len(tok) < 12 or tok in seen:
        return False
    seen.add(tok)
    text, compressed = None, False
    if len(tok) % 4 != 1:
        padded = (tok + "=" * (-len(tok) % 4)).replace("+", "-").replace("/", "_")
        try:
            raw = base64.urlsafe_b64decode(padded)
        except ValueError:
            return False
        text, compressed = _unpack_text(raw, meta)
        if text is not None:
            decoded.append(text)
        if text is not None or meta.oversize:
            return True
    if plain and tok.count("-") >= 2 and _try_b64_token(
        tok.replace("-", ""), decoded, seen, meta, plain=False, allow_opaque_binary=False
    ):
        return True
    if plain and allow_opaque_binary and len(tok) % 4 != 1 and _is_opaque_binary_b64(tok, raw, compressed=compressed):
        meta.opaque_binary = True
    return False


def _b64_has_signal(s: str) -> bool:
    return any(c.isupper() or c.isdigit() or c in "+/_-=" for c in s)


def _is_b64_part(part: str) -> bool:
    return len(part) >= 8 or _b64_has_signal(part)


def _iter_b64_candidates(text: str) -> Iterator[tuple[str, bool]]:
    """Yield (token, plain): tokens as written, reversed, wrapped over lines, or spaced out in small groups."""
    for match in B64_TOKEN_RE.finditer(text):
        tok, prev = match.group(0), text[max(0, match.start() - 1):match.start()]
        yield tok, prev != "%"
        if len(tok) >= 16 and not tok.endswith("=") and prev != "=":
            yield tok[::-1], False
    for match in REV_B64_TOKEN_RE.finditer(text):
        yield match.group(0)[::-1], False
    for match in B64_WRAPPED_RE.finditer(text):
        parts = match.group(0).split()
        if _b64_has_signal("".join(parts)):
            yield "".join(parts), False
        for likely, run in groupby(parts, _is_b64_part):
            if likely:
                yield "".join(run), False
    for match in _B64_SPACED2_RE.finditer(text):
        full = "".join(match.group(0).split())
        if _b64_has_signal(full.lower()) or not (full.islower() or full.isupper()):
            yield full, False


def _dec_b64(text: str, meta: DecodeMeta, allow_opaque_binary: bool = False) -> list[str]:
    decoded: list[str] = []
    seen: set[str] = set()
    for tok, plain in _iter_b64_candidates(text):
        _try_b64_token(tok, decoded, seen, meta, plain=plain, allow_opaque_binary=allow_opaque_binary)
    return decoded[:32]


def _decode_tokens(text: str, meta: DecodeMeta, patterns: tuple[re.Pattern[str], ...], decode: Any) -> list[str]:
    out: list[str] = []
    for tok in dict.fromkeys(m.group(0) for pat in patterns for m in pat.finditer(text)):
        if _at_cap(out, 32, meta):
            break
        with suppress(ValueError):
            cleaned = _utf8(decode(tok), meta)
            if cleaned is not None:
                out.append(cleaned)
    return out


def _hex_bytes(tok: str) -> bytes:
    return bytes.fromhex(re.sub(r"0[xX]|[\s,;:-]", "", tok))


def _b32_bytes(tok: str) -> bytes:
    body = tok.rstrip("=").upper()
    return base64.b32decode(body + "=" * (-len(body) % 8)) if any(c in "234567=" for c in tok) else b""


def _dec_hex(text: str, meta: DecodeMeta, _: bool = False) -> list[str]:
    return _decode_tokens(text, meta, (HEX_TOKEN_RE, HEX_PAIRS_RE, _HEX_0X_LIST_RE), _hex_bytes)


def _dec_b32(text: str, meta: DecodeMeta, _: bool = False) -> list[str]:
    return _decode_tokens(text, meta, (B32_TOKEN_RE,), _b32_bytes)


_DECODE_STEPS = (
    ("html", _dec_escapes),
    ("url", _dec_url),
    ("base64", _dec_b64),
    ("hex", _dec_hex),
    ("base32", _dec_b32),
)


def _has_deeper_layer(text: str, seen: set[str], meta: DecodeMeta) -> bool:
    return any(c and c not in seen for _, fn in _DECODE_STEPS for c in fn(text, meta, False))


def decode_layers(
    text: str, *, max_depth: int = 8, max_states: int = 40, meta: DecodeMeta | None = None,
    allow_opaque_binary: bool = False,
) -> list[tuple[str, str]]:
    """Every text found by decoding HTML, escapes, URL, Base64 with compression, hex and Base32, layer by layer.

    Return (text, outermost decoder) pairs. `meta` tells what could not be decoded.
    """
    meta = meta or DecodeMeta()
    out: list[tuple[str, str]] = []
    seen: set[str] = {text}
    queue: deque[tuple[str, str, int]] = deque([(text, "", 0)])
    while queue:
        cur, outer, depth = queue.popleft()
        if depth >= max_depth:
            meta.depth_exceeded = meta.depth_exceeded or _has_deeper_layer(cur, seen, meta)
            continue
        for step, decode in _DECODE_STEPS:
            for nxt in decode(cur, meta, allow_opaque_binary):
                if not nxt or nxt in seen:
                    continue
                seen.add(nxt)
                out.append((nxt, outer or step))
                if len(out) >= max_states:
                    meta.oversize = True
                    return out
                queue.append((nxt, outer or step, depth + 1))
    return out


def iter_decoded_texts(
    raw: str, *, allow_opaque_binary: bool = True, meta: DecodeMeta | None = None,
    max_depth: int = 8, max_states: int = 40,
) -> Iterator[tuple[str, str, bool]]:
    """Shared generator yielding `(chunk, via, is_decoded)` over cleaned raw + BFS-decoded layers."""
    meta = meta or DecodeMeta()
    cleaned = _clean_text(raw)
    if not cleaned.strip():
        return
    chunks, cut = _chunk_text(cleaned)
    meta.oversize = meta.oversize or cut
    for chunk in chunks:
        yield chunk, "exact", False
    for source in [cleaned] if len(cleaned) <= GZIP_MAX_BYTES else chunks:
        for decoded, via in decode_layers(
            source, max_depth=max_depth, max_states=max_states, meta=meta, allow_opaque_binary=allow_opaque_binary
        ):
            decoded_chunks, cut = _chunk_text(decoded)
            meta.oversize = meta.oversize or cut
            for chunk in decoded_chunks:
                yield chunk, via, True


def _is_benign_rot13_sk_slug(matched: str) -> bool:
    body = matched[3:]
    if not matched.lower().startswith("sk-") or any(c.isupper() for c in body) or "-" not in body:
        return False
    parts = [p for p in body.split("-") if p]
    if len(parts) == 2 and (len(parts[1]) >= 16 or (len(parts[1]) >= 12 and any(c.isdigit() for c in parts[1]))):
        return False
    return True


def text_views(text: str) -> Iterator[tuple[str, str, bool]]:
    """Yield (how it was changed, text, is reversed): as written, reversed, in ROT13, and both."""
    yield "exact", text, False
    yield "reversed", text[::-1], True
    if any(map(str.isalpha, text)):
        rotated = text.translate(_ROT13_TRANS)
        yield "rot13", rotated, False
        yield "rot13", rotated[::-1], True


def view_spans(
    text: str, pattern: re.Pattern[str], check: Callable[[str], bool] | None = None
) -> Iterator[tuple[int, int]]:
    """Where `pattern` matches `text` as written, reversed or in ROT13."""
    for _, view, is_reversed in text_views(text):
        for match in pattern.finditer(view):
            if check is None or check(match.group(0)):
                start, end = match.span()
                yield (len(text) - end, len(text) - start) if is_reversed else (start, end)


def has_secret_value(text: str) -> bool:
    """True for a key, a password or a login in any of the formats we know, also reversed or in ROT13."""
    if not _ASCII_ALNUM_RE.search(text):
        return False
    if any(check is None or check(m.group(0)) for pats, check in _SECRET_RULES for p in pats for m in p.finditer(text)):
        return True
    return any(
        _is_secret_value(match.group(0)) and (how != "rot13" or not _is_benign_rot13_sk_slug(match.group(0)))
        for how, view, _ in text_views(text) if how != "exact" for match in SECRET_VALUE_RE.finditer(view)
    )


def _card_is_strong(match: str, joined: bool) -> bool:
    """A real issuer prefix makes a card strong.

    In a text joined from several fields or messages, digits that touch were put together by the scanner from
    groups inside prose, so only pieces that stand next to each other as whole values count.
    """
    return valid_card_number(_card_digits(match)) and not (joined and match.isdigit())


def _number_finding(
    text: str, ent: str, pats: tuple[re.Pattern[str], ...], check: Any, field: str, via: str, scan: _Scan, joined: bool
) -> Finding | None:
    """The best evidence for a card or an ID in `text`. One random number in ten passes either checksum.

    A weak number that a human already approved in this session is skipped. A strong one never is.
    """
    is_card = ent == "CREDIT_CARD"
    tags: set[str] = set()
    is_weak = False
    for start, end in _rule_match_spans(text, ent, pats, check, field):
        if _card_is_strong(text[start:end], joined) if is_card else _id_has_cue(text, start, end, field):
            return _finding(ent, field, _ENTITY_SCORES[ent], via)
        if scan.number_tag is None:
            is_weak = True
            continue
        tag = scan.number_tag(_card_digits(text[start:end]))
        if tag is not None:
            tags.add(tag)
    if not (is_weak or tags):
        return None
    return _finding(ent, field, _ENTITY_SCORES[ent], via, "weak").model_copy(update={"number_tags": frozenset(tags)})


def _regex_scan(text: str, targets: set[str], field: str, via: str, scan: _Scan, joined: bool) -> list[Finding]:
    hits: dict[str, Finding | None] = {}
    for ent, _, pats, check in SPAN_ENTITY_RULES:
        if ent not in targets or hits.get(ent) or (ent == "SECRET" and ent in hits):
            continue  # one look at a text covers every rule for a secret
        if ent in ("CREDIT_CARD", "IL_ID"):
            hit = _number_finding(text, ent, pats, check, field, via, scan, joined)
        else:
            is_iban = ent == "IBAN_CODE"
            matched = any(view_spans(text, IBAN_RE, valid_iban)) if is_iban else _rule_hits_text(text, ent, pats, check)
            hit = _finding(ent, field, _ENTITY_SCORES.get(ent, 0.85), via) if matched else None
        hits[ent] = hit
    return [hit for hit in hits.values() if hit is not None]


def _find_without(text: str, skipped: Collection[int], needle: str) -> Iterator[tuple[int, int]]:
    """Where `needle` is in `text`, when the characters at the places `skipped` are left out."""
    kept = [i for i in range(len(text)) if i not in skipped]
    view = "".join(text[i] for i in kept)
    start = view.find(needle) if needle else -1
    while start != -1:
        end = start + len(needle)
        yield kept[start], kept[end - 1] + 1
        start = view.find(needle, end)


def _lower(text: str) -> str:
    """Lower case, one character for each character, so that places in the text stay the same."""
    return "".join(low if len(low) == 1 else char for char, low in ((char, char.lower()) for char in text))


def custom_value_spans(text: str, custom_value: str) -> list[tuple[int, int]]:
    """Where `text` holds the value: as it is, reversed, in ROT13, with spaced letters, or with a Hebrew article."""
    full = _lower(custom_value.strip())
    needle = re.sub(r"^(?:my|our|the)\s+", "", full).strip()
    if not text or not needle:
        return []
    low = _lower(text)
    spans: list[tuple[int, int]] = []
    for value in {needle, full}:
        mirrored = (view for _, view, _ in text_views(value)) if len(value) >= 6 else (value,)
        spans += (span for form in mirrored for span in _find_without(low, (), form))
    article = _RX["HE_ARTICLE_RE"]
    articles = {match.start() for match in article.finditer(low)}
    for start, end in _find_without(low, articles, article.sub("", needle)):
        spans.append((start - 1 if start - 1 in articles else start, end))
    spaced_letters = [match.span() for match in _RX["_SPACED_LETTERS_RE"].finditer(low)]
    if spaced_letters:
        spaces = {i for i, char in enumerate(low) if char.isspace()}
        between_letters = {i for span in spaced_letters for i in range(*span)} & spaces
        spans += (span for value in {needle, full} for span in _find_without(low, between_letters, value))
        squeezed = re.sub(r"\s+", "", needle)
        spans += _find_without(low, spaces, squeezed) if len(squeezed) >= 6 else ()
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
        same = best.get(key, finding)
        tags = same.number_tags | finding.number_tags  # a human approves every number behind a finding
        better = finding if finding.score > same.score else same
        best[key] = better if tags == better.number_tags else better.model_copy(update={"number_tags": tags})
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


def _card_runs(groups: list[tuple[str, str]]) -> list[str]:
    """Join up to six neighbouring (label, digits) groups into numbers that may be a card.

    Groups that all carry one label, such as "ticket 4411, ticket 4412", are ordinary references unless one is long.
    """
    found: list[str] = []
    for start in range(len(groups) if len(groups) >= 3 else 0):
        run = groups[start:start + 6]
        for size in range(2, len(run) + 1):
            joined = "".join(digits for _, digits in run[:size])
            labels = {label for label, _ in run[:size]}
            is_reference = len(labels) == 1 and "" not in labels and all(len(d) < 5 for _, d in run[:size])
            if not is_reference and valid_card_number(joined):
                found.append(joined)
                break
    return found


def _is_digit_value(text: str) -> bool:
    return bool(_RX["_SPLIT_DIGIT_ONLY_RE"].fullmatch(text)) and any(c.isdigit() for c in text)


def _joined_texts(group: list[str], want_cards: bool) -> list[str]:
    """Texts that the values (or the keys) of one call give when they are read together."""
    if len(group) < 2:
        return []
    # A hash is one opaque word: digit groups picked out of it would join into chance card numbers.
    parts = [_HASH_RE.sub(" ", text).strip() for text in group]
    digit_values = [part for part in parts if _is_digit_value(part)]
    out = ["".join(parts), " ".join(parts)]
    if len(digit_values) >= 2:
        out += ["".join(digit_values), " ".join(digit_values)]
    fours = [four for part in parts for four in _RX["_SPLIT_DIGIT_4_RE"].findall(part)][-20:]
    out.append(" x ".join("".join(fours[i:i + 4]) for i in range(len(fours) - 3)))
    if want_cards:
        plain = [BENIGN_LABEL_NUM_RE.sub(" ", part) for part in parts]
        out += _card_runs([("", digits) for part in plain for digits in _RX["_SPLIT_DIGIT_3_8_RE"].findall(part)][-24:])
        labeled = [match.groups() for part in parts for match in _RX["_BENIGN_LABEL_CAP_RE"].finditer(part)][-24:]
        out += _card_runs([(label.lower(), digits) for label, digits in labeled])
    return out


def _digit_fragment(text: str, is_key: bool) -> str:
    """Digits of a value or key that holds only digits, or of a key such as "p1234"."""
    text = text.strip()
    if _is_digit_value(text):
        return text
    prefixed = _RX["_SPLIT_PREFIXED_DIGIT_RE"].fullmatch(text) if is_key else None
    return prefixed.group(1) if prefixed and sum(c.isdigit() for c in prefixed.group(1)) >= 4 else ""


def _near_home_cue(text: str, ent_start: int, cues: list[re.Match[str]]) -> bool:
    for cue in cues:
        if 0 <= ent_start - cue.end() <= 60:
            between = text[cue.end():ent_start]
            if "\n" not in between and not re.search(r"[.!?]\s", between):
                return True
    return False


def _expand_targets(entities: list[str]) -> set[str]:
    return ((set(entities) - {"PII"}) | set(PII_ENTITIES)) if "PII" in entities else set(entities)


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

    def _spacy_scan(self, text: str, targets: set[str], field: str, via: str | None) -> list[Finding]:
        from parser.lang_router import detect_lang

        lang = detect_lang(text)
        nlp = self._spacy_model(lang)
        return [] if nlp is None else [
            _finding(SPACY_LABELS[ent.label_], field, 0.85, via or f"spacy:{lang}")
            for ent in nlp(text).ents if SPACY_LABELS.get(ent.label_) in targets
        ]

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

    def _scan_text(self, text: str, scan: _Scan, field: str, via: str | None, allow_ner: bool, joined: bool):
        """Search one decoded text. `via` replaces the description of how a value was found."""
        targets = scan.targets if allow_ner else scan.targets - NER_TARGETS
        hits = _regex_scan(text, targets - {"OTHER"} - NER_TARGETS, field, via or "regex", scan, joined)
        if allow_ner and self._en_nlp is not None and self.score_threshold <= 0.85:
            has_home = any(hit.entity == "HOME_ADDRESS" for hit in hits)
            hits += self._en_ner_scan(text, targets, has_home, field, via)
        if targets & NER_TARGETS:
            hits += self._spacy_scan(text, targets & NER_TARGETS, field, via)
        if "OTHER" in targets and scan.custom_value:
            has_secret = any(hit.entity == "SECRET" for hit in hits) if "SECRET" in targets else None
            hits += _custom_scan(text, scan.custom_value, field, via or "custom", secret_hit=has_secret)
        return hits

    def _scan_decoded(
        self, raw: str, scan: _Scan, field: str, *, via: str | None = None, allow_opaque: bool, allow_ner: bool,
    ) -> list[Finding]:
        """Search `raw` and everything it decodes to. A set `via` means that `raw` was joined from several pieces."""
        meta = DecodeMeta()
        hits: list[Finding] = []
        is_split = via == "split_fields"
        for chunk, decoder, is_decoded in iter_decoded_texts(raw, allow_opaque_binary=allow_opaque, meta=meta):
            use_ner = allow_ner and (not is_decoded or decoder in ("base64", "url"))
            if (chunk, is_decoded, use_ner) in scan.seen:
                continue
            scan.seen.add((chunk, is_decoded, use_ner))
            # Joined fields give false e-mail addresses; `_has_split_email` looks for the real ones.
            now = replace(scan, targets=scan.targets - {"EMAIL_ADDRESS"}) if is_split and not is_decoded else scan
            place = f"{field}({decoder})" if is_decoded and not is_split else field
            hits += self._scan_text(
                chunk, now, place, via or (decoder if is_decoded else None), use_ner,
                joined=via is not None and not is_decoded,
            )
        return hits + _meta_findings(meta, field, allow_opaque=allow_opaque)

    def scan_texts(
        self, texts: list[str], entities: list[str], custom_value: str | None = None,
        field: str = "session_window", via: str = "split_window", allow_ner: bool = False,
        number_tag: Callable[[str], str | None] | None = None,
    ) -> list[Finding]:
        """Find `entities` in texts that were joined from several messages."""
        scan = _Scan(_expand_targets(entities), custom_value, number_tag)
        allow_opaque = via != "split_window"
        return _dedup([
            hit for text in (texts if scan.targets else ())
            for hit in self._scan_decoded(text, scan, field, via=via, allow_opaque=allow_opaque, allow_ner=allow_ner)
        ])

    def _scan_joined(self, items: list[tuple[str, str, bool]], scan: _Scan) -> list[Finding]:
        """Look for values that were split over several arguments of one call."""
        groups = [[(field, text) for field, text, is_key in items if is_key is want] for want in (False, True)]
        texts = [[text for _, text in group] if len({field for field, _ in group}) >= 2 else [] for group in groups]
        joined = [text for group in texts for text in _joined_texts(group, "CREDIT_CARD" in scan.targets)]
        fragments = [frag for frag in (_digit_fragment(text, is_key) for _, text, is_key in items) if frag]
        if len(fragments) >= 2:
            joined.append("".join(fragments))
        hits: list[Finding] = []
        if "EMAIL_ADDRESS" in scan.targets and _has_split_email(*texts):
            hits.append(_finding("EMAIL_ADDRESS", "args(split_fields)", 0.95, "split_fields"))
        chunked = [_chunk_text(text) for text in dict.fromkeys(joined) if text]
        if any(cut for _, cut in chunked):
            hits.append(_finding("PAYLOAD_LIMIT_EXCEEDED", "args(limit_exceeded)", 1.0, "custom"))
        for chunk in dict.fromkeys(chunk for chunks, _ in chunked for chunk in chunks):
            hits += self._scan_decoded(
                chunk, scan, "args(split_fields)", via="split_fields", allow_opaque=False, allow_ner=False
            )
        return hits

    def scan(
        self, args: dict[str, Any], entities: list[str], custom_value: str | None = None,
        number_tag: Callable[[str], str | None] | None = None,
    ) -> list[Finding]:
        """Find `entities` in every key and value of a call, in any encoding, and across its fields.

        `number_tag` gives the keyed hash of a doubtful number, or None when a human already approved it.
        """
        scan = _Scan(_expand_targets(entities), custom_value, number_tag)
        if not scan.targets:
            return []
        items, truncated = _extract_strings(args)
        if truncated:
            return [_finding("PAYLOAD_LIMIT_EXCEEDED", "args(limit_exceeded)", 1.0, "custom")]
        hits: list[Finding] = []
        first_seen: dict[tuple[str, bool], str] = {}
        for field, text, is_key in items:
            first_seen.setdefault((text, is_key), field)
        for (text, is_key), field in first_seen.items():
            hits += self._scan_decoded(text, scan, field, allow_opaque=True, allow_ner=not is_key)
        remaining = scan.targets - {hit.entity for hit in hits if hit.evidence != "weak"}
        if remaining:
            hits += self._scan_joined(items, replace(scan, targets=remaining))
        return _dedup(hits)
