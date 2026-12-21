"""Offline PII & sensitive-data detector powered by spaCy NER + custom IL/HE/OTHER recognizers.

Unified around `iter_decoded_texts()` and `canonicalize_with_map()` (shared with `honeytokens`, `vault`, and `window`).
All findings are strictly redacted: raw sensitive values never leave this module.
"""
from __future__ import annotations

import base64, bz2, codecs, gzip, html, importlib.util, io, lzma, math, os, re, threading, unicodedata, zlib
from collections import Counter, deque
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
    if not (13 <= len(digits) <= 19) or not digits.isdigit() or set(digits) == {"0"}: return False
    return sum((int(c) * 2 - 9 if int(c) > 4 else int(c) * 2) if i % 2 else int(c) for i, c in enumerate(reversed(digits))) % 10 == 0

def valid_card_number(digits: str) -> bool:
    return bool(digits) and digits[0] in "23456" and valid_luhn(digits)

def valid_reversed_card_number(digits: str) -> bool:
    return bool(digits) and (digits[-1] in "3456" or digits[-2:][::-1] in ("22", "23", "24", "25", "26", "27")) and valid_luhn(digits[::-1])

def valid_il_id(raw: str) -> bool:
    digits = re.sub(r"\D", "", raw)
    if len(digits) != 9 or set(digits) == {"0"}: return False
    return sum(v - 9 if v > 9 else v for i, c in enumerate(digits) for v in (int(c) * (1 + i % 2),)) % 10 == 0

def valid_iban(raw: str) -> bool:
    s = re.sub(r"[\s.\-/_:|]+", "", raw).upper()
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{11,30}", s): return False
    return int("".join(str(ord(c) - 55) if c.isalpha() else c for c in s[4:] + s[:4])) % 97 == 1

def valid_intl_phone(raw: str) -> bool:
    digits = re.sub(r"\D", "", raw)
    return 8 <= len(digits) <= 15 and len(digits) >= (8 if any(c in raw for c in " .-()") else 9)

# --- Shared patterns & canonicalization ---
INVISIBLE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]")
CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
SEP = r"[ .\-/,_:|;()\[\]*+=\\~#!@$^&?<>'\"`{}%]{0,8}"
CC_RE = re.compile(rf"(?<!\d)\d(?:{SEP}\d){{12,18}}(?!\d)")
CC_4X4_SEP_RE = re.compile(r"(?<!\d)\d{4}(?:\s*(?:[^\s\d]{1,4}|and|or|then|plus)\s*\d{4}){3}(?!\d)", re.I)
CC_8X8_SEP_RE = re.compile(r"(?<!\d)\d{8}\s*[^\s\d]{1,3}\s*\d{8}(?!\d)")
IL_ID_RE = re.compile(rf"(?<!\d)\d(?:{SEP}\d){{8}}(?!\d)")
IL_ID_3X3_SEP_RE = re.compile(r"(?<![A-Za-z0-9])\d{3}([^\s\d])\d{3}\1\d{3}(?![A-Za-z0-9])")
HTML_NUM_ENT_RE = re.compile(r"&(?:#(?:\d{2,7}|[xX][0-9a-fA-F]{2,6})|[A-Za-z][A-Za-z0-9]{1,20});")
UNICODE_ESC_RE = re.compile(r"(?:\\u[0-9a-fA-F]{4}|\\x[0-9a-fA-F]{2}|\\[0-3][0-7]{2}){4,}")
_ESC_UNIT_RE = re.compile(r"\\u([0-9a-fA-F]{4})|\\x([0-9a-fA-F]{2})|\\([0-3][0-7]{2})")
IBAN_RE = re.compile(
    r"(?<![A-Za-z0-9])[A-Z]{2}(?:[ .\-/_:|]{0,2}\d{2})(?:(?:[ .\-/_:|]{1,2}[A-Z0-9]{2,4}){2,15}"
    r"|(?:[ .\-/_:|]{0,2}[A-Z0-9]{4}){2,7})(?:[ .\-/_:|]{0,2}[A-Z0-9]{1,4})?(?![A-Za-z0-9])", re.I)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
IL_PHONE_RE = re.compile(r"(?<!\d)(?:\+972|0)[-\s]?(?:5\d|[23489])[-\s]?\d{3}[-\s]?\d{4}(?!\d)")
US_PHONE_RE = re.compile(r"(?<!\d)(?:\+?1[-\s.]?)?\(?\d{3}\)?[-\s.]\d{3}[-\s.]\d{4}(?!\d)")
INTL_PHONE_RE = re.compile(r"(?<!\d)\+[1-9]\d{0,2}(?:[\s.\-()]{0,3}\d){7,14}(?!\d)")
HOME_ADDR_EU_RE = re.compile(
    r"\b[A-ZÄÖÜ][a-zäöüß-]{2,30}(?:straße|strasse|allee|platz|gasse|chaussee|weg|str\.)\s+\d{1,4}[a-z]?\b"
    r"|\b\d{1,5}(?:\s*(?:bis|ter))?,?\s+(?:rue|avenue|boulevard|allée|impasse|chemin|quai|"
    r"place\s+(?:de|du|des|d'))\s+[A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ' -]{1,35}\b"
    r"|\b(?:calle|avenida|avda\.?|paseo|camino|ronda|plaza\s+(?:mayor|de|del))\s+"
    r"[A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ' -]{1,35}\s+(?:n[º°.]?\s*)?\d{1,4}[a-z]?\b"
    r"|(?:ул\.|улица|проспект|пр-т|переулок|пер\.|бульвар)\s+[А-ЯЁа-яё][А-ЯЁа-яё\s-]{2,30},?\s*(?:д\.?\s*)?\d{1,4}\b", re.I,
)
HOME_ADDR_EN_RE = re.compile(
    r"\b\d{1,5}\s+[A-Za-z0-9][A-Za-z0-9.\s]{1,35}\s+(?:St+re+t|St\.?|Avenue|Ave\.?|Road|Rd\.?|"
    r"Boulevard|Blvd\.?|Lane|Ln\.?|Drive|Dr\.?|Way|Court|Ct\.?)\b"
    r"(?:[\s,]+(?:Apt|Apartment|Aparment|Suite|Unit|Flat|#)\.?\s*(?:number|num\.?|no\.?|#)?\s*\w+)?"
    r"|\b\d{1,5}(?:st|nd|rd|th)?\s+(?:St+re+t|Avenue|Ave\.?|Road|Rd\.?|Boulevard|Blvd\.?)\b"
    r"|\b(?!(?:the|a|an|my|our|this|that|test)\s)[A-Za-z][A-Za-z.'-]{1,25}"
    r"(?:\s+[A-Za-z][A-Za-z.'-]{1,20}){0,2}\s+(?:St+re+t|St\.|Avenue|Ave\.?|Road|Rd\.|"
    r"Boulevard|Blvd\.?|Lane|Ln\.|Court|Ct\.)(?:\s+(?:(?:number|num\.?|no\.?|#)\s*)?|#\s*)\d{1,5}[A-Za-z]?\b"
    r"(?:[\s,]+(?:Apt|Apartment|Aparment|Suite|Unit|Flat|#)\.?\s*(?:number|num\.?|no\.?|#)?\s*\w+)?"
    r"|\b(?:Apartment|Aparment|Apt\.?)(?:\s+(?:(?:number|num\.?|no\.?|#)\s*)?|#\s*)\d+[A-Za-z]?\b"
    r"|\bFlat(?:\s+(?:number|num\.?|no\.?|#)\s*\d+[A-Za-z]?|#\s*\d+[A-Za-z]?|\s+\d+[A-Za-z])\b", re.I,
)
HOME_ADDR_HE_RE = re.compile(
    r"(?:רחוב|רח'|שדרות|שד'|סמטת)\s+[\u0590-\u05FF][\u0590-\u05FF\s\"']{1,25}\s+(?:(?:מספר|מס'?)\s*)?\d{1,4}"
    r"(?:\s*,?\s*(?:דירה|כניסה)\s*(?:(?:מספר|מס'?)\s*)?\d{1,3})?|דירה\s*(?:(?:מספר|מס'?)\s*)?\d{1,3}")
HOME_RESIDENTIAL_CUE_RE = re.compile(
    r"(?<!microservice\s)(?<!service\s)(?<!database\s)(?<!server\s)(?<!cluster\s)(?<!container\s)"
    r"(?<!workload\s)(?<!instance\s)(?<!backup\s)(?<!application\s)(?<!endpoint\s)(?<!cache\s)"
    r"(?<!ingress\s)(?<!records\s)(?<!table\s)(?<!model\s)(?<!logs\s)(?<!repo\s)(?<!app\s)"
    r"(?<!pod\s)(?<!node\s)(?<!db\s)(?<!api\s)(?<!vm\s)\b(?:lives?|living|resides?|residing)\s+(?:in|at|on|near)\b"
    r"|\b(?:home\s+add?ress|my\s+home|his\s+home|her\s+home|their\s+home|customer['’]?s?\s+home)\b"
    r"|(?<!email\s)(?<!e-mail\s)(?<!ipv4\s)(?<!ipv6\s)(?<!ip\s)(?<!mac\s)(?<!server\s)(?<!office\s)"
    r"(?<!work\s)(?<!company\s)(?<!corporate\s)(?<!business\s)(?<!hq\s)(?<!headquarters\s)"
    r"(?<!webhook\s)(?<!url\s)(?<!billing\s)(?<!return\s)(?<!wallet\s)(?<!to\s)\badd?ress\s*(?:is\b|:)", re.I,
)
NON_HOME_ADDR_PREFIX_RE = re.compile(r"\b(?:office|work|company|corporate|business|hq|headquarters)\s+(?:add?ress\s*)?(?:is\s+|at\s+|[:=-]\s*)?$", re.I)
SECRET_HINT_RE = re.compile(r"api[\s_-]?key|secret|password|passcode|token|private[\s_-]?key|\.env|credential|סיסמ|מפתח|סוד", re.I)
SECRET_VALUE_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:sk-[A-Za-z0-9_-]{16,}|[sr]k_(?:live|test)_[A-Za-z0-9]{16,}|whsec_[A-Za-z0-9]{20,}"
    r"|A(?:KIA|SIA)[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{30,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
    r"|glpat-[A-Za-z0-9_-]{20,}|npm_[A-Za-z0-9]{20,}|xox[baprs]-[0-9A-Za-z-]{10,}|hf_[A-Za-z0-9]{20,}"
    r"|SG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}|eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,})"
    r"(?![A-Za-z0-9_-])"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|(?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|redis|rediss|amqp|amqps)://[^\s:/@]+:[^\s/@]{6,}@[^\s/]+"
    r"|(?:(?:api|secret|private|access|auth)[_-]?key|password|secret|token)\s*[:=]\s*['\"]?[A-Za-z0-9_\-./+=]{6,}", re.I,
)
_AWS_SECRET_KEY_RE = re.compile(
    r"(?:aws[_-]?secret(?:[_-]?access)?[_-]?key|secret[_-]?access[_-]?key)\s*[:=]\s*['\"]?([A-Za-z0-9/+=]{40})(?![A-Za-z0-9/+=])", re.I)
BASIC_AUTH_RE = re.compile(r"\bBasic\s+[A-Za-z0-9+/]{8,}={0,2}(?![A-Za-z0-9+/=])", re.I)
BEARER_AUTH_RE = re.compile(r"\bBearer\s+([A-Za-z0-9_\-./+=]{16,})(?![A-Za-z0-9_\-./+=])", re.I)
CRED_ASSIGN_RE = re.compile(r"(?<![A-Za-z0-9])(?:[A-Za-z0-9]+[_-])?(?:pass|passwd|pwd)\s*[:=]\s*['\"]?([A-Za-z0-9_\-./+=!@#$%^&*]{8,})", re.I)
_PLACEHOLDER_SECRET_RE = re.compile(
    r"^(?:example|placeholder|changeme|your[_-]|dummy|sample|test[_-]?only|redacted"
    r"|none|null|true|false|required|optional|enabled|disabled|passed|failed|xxx+|\*{4,})", re.I)
_SPACED_SK_RE = re.compile(r"(?<![A-Za-z0-9])s[\s._]*k[\s._]*-[\s._]*[A-Za-z0-9_-]+(?:[\s._]+(?:-[\s._]*)?[A-Za-z0-9_-]+)*", re.I)
_FOLDED_SECRET_RE = re.compile(r"(?<![A-Za-z0-9])s[._\s]+k[._\s]+-[._\s]+(?:[A-Za-z0-9-][._\s]+){12,}[A-Za-z0-9](?![A-Za-z0-9])", re.I)
B64_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9+/_-])[A-Za-z0-9+/_-]{12,}={0,2}(?![A-Za-z0-9+/_-])")
REV_B64_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9+/_=-])={1,2}[A-Za-z0-9+/_-]{14,}(?![A-Za-z0-9+/_=-])")
B64_WRAPPED_RE = re.compile(r"(?<![A-Za-z0-9+/_-])(?:[A-Za-z0-9+/_-]{4,}\s+){1,}[A-Za-z0-9+/_-]{2,}={0,2}(?![A-Za-z0-9+/_-])")
HEX_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])(?:0[xX])?[0-9A-Fa-f]{16,}(?![A-Za-z0-9])")
HEX_PAIRS_RE = re.compile(r"(?<![A-Za-z0-9])(?:[0-9A-Fa-f]{2}[ :-]){7,}[0-9A-Fa-f]{2}(?![A-Za-z0-9])")
B32_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z2-7]{16,}={0,6}(?![A-Za-z0-9=])")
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
_BENIGN_LBL_WORDS = r"ticket|order|invoice|case|issue|bug|pr|port|code|status|http|line|page|row|step|year|qty|count|room|build|sprint|node"
BENIGN_LABEL_NUM_RE = re.compile(rf"\b(?:{_BENIGN_LBL_WORDS})\s*#?\s*\d{{3,8}}\b", re.I)
BENIGN_LABEL_WORD_RE = re.compile(rf"\b({_BENIGN_LBL_WORDS})\s*#?\s*$", re.I)
_BENIGN_LABEL_CAP_RE = re.compile(rf"\b({_BENIGN_LBL_WORDS})\s*#?\s*(\d{{3,8}})\b", re.I)
NON_ID_PREFIX_RE = re.compile(
    r"\b(?:order|ticket|invoice|build|case|issue|bug|pr|port|line|page|row|step|qty|count|tracking)"
    r"\s*(?:#|no\.?|num\.?|number|id|ref(?:erence)?\.?)?\s*(?:is\s+|[:=-]\s*)?$", re.I)
ID_CUE_RE = re.compile(r"(?:il[_\s-]?id|\btz\b|t\.?z\.?|teudat\s+zehut|national\s+id|identity|ת\.?ז\.?|תעודת\s*זהות)\s*(?:is\s+|[:=-]\s*)?$", re.I)
_FILE_EXT_RE = re.compile(
    r"^\.(?:py|js|ts|md|txt|json|ya?ml|csv|log|xml|html|css|sh|go|rs|java|rb|php|c|h|cpp|sql"
    r"|toml|ini|cfg|env|pdf|png|jpe?g|gif|svg|zip|gz|tar|bak|tmp)(?:\b|$)", re.I)
_INLINE_HTML_TAG_RE = re.compile(r"</?[A-Za-z][A-Za-z0-9]{0,15}(?:\s+[^<>]{0,80})?/?>")
_MIXED_SCRIPT_TOK_RE = re.compile(r"(?=\S*[A-Za-z0-9])(?=\S*[\u0370-\u052f])\S+")
_SPACED_LETTERS_RE = re.compile(r"(?<![A-Za-z0-9])(?:[A-Za-z]\s){2,}[A-Za-z](?![A-Za-z0-9])")
_DETECTOR_CONFUSABLE = str.maketrans("аеорсухіјѕкԁԛԝАВЕКМНОРСТХУІαεικνορτχΑΒΕΖΗΙΚΜΝΟΡΤΧ", "aeopcyxijskdqwABEKMHOPCTXYIaeiknoptxABEZHIKMNOPTX")
_BENIGN_MEDIA_MAGIC = (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"GIF87a", b"GIF89a")
_CAMEL_IDENT_RE = re.compile(r"^(?:[A-Z][a-z]+){2,}[A-Z]?$")
URL_PCT_RE = re.compile(r"%[0-9A-Fa-f]{2}")
HE_ARTICLE_RE = re.compile(r"(?<![\u0590-\u05FF])ה(?=[\u0590-\u05FF]{2,})")
SAFE_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,31}$")
WS_RUN = re.compile(r"\s+")
DOTS = set("\u00b7\u2022\u2027\u2219\u22c5\u30fb")
GZIP_MAX_BYTES, CHUNK_SIZE, CHUNK_OVERLAP, MAX_CHUNKS_PER_FIELD, MAX_ITEMS = 65536, 4000, 200, 32, 512

def _card_ok(s: str) -> bool:
    d = re.sub(r"\D", "", s)
    return valid_card_number(d) or ("," not in s and valid_reversed_card_number(d))

def _fold_secret_ok(s: str) -> bool:
    return bool(SECRET_VALUE_RE.fullmatch(re.sub(r"[\s._]+", "", s)))

def _is_basic_auth(matched: str) -> bool:
    tok = matched.split(None, 1)[1]
    if len(tok) % 4 == 1: return False
    try: dec = base64.b64decode(tok + "=" * ((4 - len(tok) % 4) % 4), validate=True).decode("utf-8")
    except Exception: return False
    return ":" in dec and all(ch.isprintable() for ch in dec) and bool((p := dec.split(":", 1))[0].strip()) and len(p[1]) >= 4
def _is_bearer_token(matched: str) -> bool:
    if not (m := BEARER_AUTH_RE.fullmatch(matched)): return False
    tok = m.group(1)
    if tok.startswith("/") or len(set(tok)) < 6 or _PLACEHOLDER_SECRET_RE.search(tok): return False
    mixed = any(c.isdigit() for c in tok) or (any(c.isupper() for c in tok) and any(c.islower() for c in tok)) or any(c in "_-" for c in tok)
    return mixed and _shannon_entropy(tok.encode("ascii", errors="ignore")) >= 3.2
def _is_cred_assign(matched: str) -> bool:
    return bool((m := CRED_ASSIGN_RE.fullmatch(matched)) and len(v := m.group(1)) >= 8 and not _PLACEHOLDER_SECRET_RE.search(v))
def _is_benign_il_id(text: str, start: int) -> bool:
    return bool(NON_ID_PREFIX_RE.search(pre := text[max(0, start - 32):start]) and not ID_CUE_RE.search(pre))
def _is_benign_home_addr(text: str, start: int) -> bool:
    return bool(NON_HOME_ADDR_PREFIX_RE.search(text[max(0, start - 40):start]))

_SECRET_RULES = (
    ((SECRET_VALUE_RE, _AWS_SECRET_KEY_RE), None), ((BASIC_AUTH_RE,), _is_basic_auth),
    ((BEARER_AUTH_RE,), _is_bearer_token), ((CRED_ASSIGN_RE,), _is_cred_assign),
    ((_SPACED_SK_RE, _FOLDED_SECRET_RE), _fold_secret_ok),
)
SPAN_ENTITY_RULES = (
    *(("SECRET", 1, p, c) for p, c in _SECRET_RULES),
    ("CREDIT_CARD", 2, (CC_RE, CC_4X4_SEP_RE, CC_8X8_SEP_RE), _card_ok),
    ("IBAN_CODE", 3, (IBAN_RE,), valid_iban),
    ("IL_ID", 4, (IL_ID_RE, IL_ID_3X3_SEP_RE), valid_il_id),
    ("EMAIL_ADDRESS", 5, (EMAIL_RE,), None),
    ("PHONE_NUMBER", 6, (IL_PHONE_RE, US_PHONE_RE), None),
    ("PHONE_NUMBER", 6, (INTL_PHONE_RE,), valid_intl_phone),
    ("HOME_ADDRESS", 7, (HOME_ADDR_EN_RE, HOME_ADDR_EU_RE, HOME_ADDR_HE_RE), None),
)

def canonicalize_with_map(
    text: str, *, strip_html: bool = False, fold_homoglyphs: bool = True, collapse_ws: bool = False,
) -> tuple[str, list[int]]:
    """NFKC + Unicode Nd digit folding + invisible/control stripping + separator/homoglyph folding + raw index map."""
    if not text: return "", []
    html_r = [m.span() for m in _INLINE_HTML_TAG_RE.finditer(text)] if (strip_html and "<" in text) else []
    mix_r = [m.span() for m in _MIXED_SCRIPT_TOK_RE.finditer(text)] if (fold_homoglyphs and not text.isascii()) else []
    hi, mi, out, idx, prev_ws = 0, 0, [], [], False
    for i, ch in enumerate(text):
        while hi < len(html_r) and html_r[hi][1] <= i: hi += 1
        if hi < len(html_r) and html_r[hi][0] <= i: continue
        while mi < len(mix_r) and mix_r[mi][1] <= i: mi += 1
        cat = unicodedata.category(ch)
        if cat in ("Cf", "Mn", "Me") or (cat == "Cc" and ch not in "\t\n\r"): continue
        if mi < len(mix_r) and mix_r[mi][0] <= i: ch = ch.translate(_DETECTOR_CONFUSABLE)
        if ch.isascii(): folded = ch
        elif cat == "Nd": folded = str(unicodedata.digit(ch))
        elif cat == "Pd" or ch == "\u2212": folded = "-"
        elif cat == "Zs": folded = " "
        elif ch in DOTS: folded = "."
        else:
            folded = "".join(
                str(unicodedata.digit(c)) if (not c.isascii() and unicodedata.category(c) == "Nd") else c
                for c in unicodedata.normalize("NFKC", ch))
        for fc in folded:
            is_ws = collapse_ws and fc.isspace()
            if not (is_ws and prev_ws):
                out.append(" " if is_ws else fc)
                idx.append(i)
            prev_ws = is_ws
    return "".join(out), idx

def canonicalize_text(text: str, *, strip_html: bool = False) -> str:
    """NFKC, Unicode Nd digit folding, invisible/control stripping, look-alike/homoglyph folding, WS collapse."""
    if not text: return ""
    if text.isascii() and not strip_html: return WS_RUN.sub(" ", CTRL_RE.sub("", text))
    return canonicalize_with_map(text, strip_html=strip_html, fold_homoglyphs=True, collapse_ws=True)[0]

_clean_text = canonicalize_text

def _safe_key_segment(key: str, idx: int) -> str:
    return key if (SAFE_KEY_RE.fullmatch(key) and sum(c.isdigit() for c in key) < 6) else f"<key#{idx}>"

def _finding(entity: str, field: str, score: float, via: str) -> Finding:
    return Finding(entity=entity, field=field, score=score, redacted=f"[REDACTED:{entity}]", via=via)

def _chunk_text(text: str, *, limit: bool = True) -> tuple[list[str], bool]:
    if len(text) <= CHUNK_SIZE: return [text], False
    chunks = [text[i:i + CHUNK_SIZE] for i in range(0, len(text), CHUNK_SIZE - CHUNK_OVERLAP)]
    return (chunks[:MAX_CHUNKS_PER_FIELD], True) if (limit and len(chunks) > MAX_CHUNKS_PER_FIELD) else (chunks, False)

def _extract_strings(
    obj: Any, prefix: str = "", *, max_items: int = MAX_ITEMS,
    limit_chunks_per_field: bool = True, max_total_chars: int | None = None,
) -> tuple[list[tuple[str, str, bool]], bool]:
    out, total, truncated = [], 0, False
    def _push(path: str, cleaned: str, is_key: bool) -> None:
        nonlocal total, truncated
        if truncated: return
        chunks, cut = _chunk_text(cleaned, limit=limit_chunks_per_field)
        truncated = truncated or cut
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
        if isinstance(val, (str, bytes, bytearray)):
            if (c := _clean_text(val if isinstance(val, str) else val.decode("utf-8", errors="ignore"))).strip(): _push(path or "args", c, False)
        elif isinstance(val, (int, float)) and not isinstance(val, bool): _push(path or "args", str(val), False)
        elif isinstance(val, dict):
            for idx, (k, v) in enumerate(val.items()):
                if truncated or len(out) >= max_items:
                    truncated = True
                    return
                if (ck := _clean_text(ks := str(k))).strip(): _push(f"{path}.<key#{idx}>" if path else f"<key#{idx}>", ck, True)
                _walk(v, f"{path}.{_safe_key_segment(ks, idx)}" if path else _safe_key_segment(ks, idx))
        elif isinstance(val, (list, tuple, set)):
            for i, v in enumerate(val):
                if not truncated: _walk(v, f"{path}[{i}]")
    _walk(obj, prefix)
    return out, truncated

# --- Bounded BFS decoding & shared iter_decoded_texts() pipeline ---
@dataclass
class DecodeMeta:
    """Fail-closed decode flags shared by `iter_decoded_texts()`, `Detector`, `HoneytokenRegistry`, and `DataVault`."""
    oversize: bool = False
    depth_exceeded: bool = False
    opaque_binary: bool = False

def _bound(val: str | bytes, meta: DecodeMeta | None):
    if len(val) > GZIP_MAX_BYTES:
        if meta is not None: meta.oversize = True
        return None
    return val

def _inflate(data: bytes, meta: DecodeMeta | None, wbits: int) -> bytes | None:
    try:
        d = zlib.decompressobj(wbits)
        out = d.decompress(data, GZIP_MAX_BYTES + 1)
        if _bound(out, meta) is None or d.unconsumed_tail:
            if meta is not None: meta.oversize = True
            return None
        return _bound(out + d.flush(), meta) if d.eof else None
    except Exception: return None

def _decompress_stream(raw: bytes, meta: DecodeMeta | None) -> tuple[bytes | None, bool]:
    if raw.startswith(b"\x1f\x8b"):
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(raw)) as gz: return _bound(gz.read(GZIP_MAX_BYTES + 1), meta), True
        except Exception: return None, True
    if len(raw) >= 2 and raw[0] == 0x78 and ((raw[0] << 8) + raw[1]) % 31 == 0:
        return _inflate(raw, meta, zlib.MAX_WBITS), True
    for magic, factory in ((b"BZh", bz2.BZ2Decompressor), (b"\xfd7zXZ\x00", lzma.LZMADecompressor), (b"\x5d\x00\x00", lzma.LZMADecompressor)):
        if raw.startswith(magic) and len(raw) >= 4:
            try:
                dec = factory()
                out = dec.decompress(raw, max_length=GZIP_MAX_BYTES + 1)
                return (_bound(out, meta) if dec.eof else None), True
            except Exception: return None, True
    return raw, False

def _is_binary_bytes(raw: bytes) -> bool:
    if len(raw) < 16: return False
    try: raw.decode("utf-8")
    except UnicodeDecodeError: return True
    return sum(1 for b in raw if (b < 0x20 and b not in (9, 10, 13)) or b == 0x7F) / len(raw) > 0.30

def _shannon_entropy(data: bytes) -> float:
    n = len(data)
    return 0.0 if not n else -sum((c / n) * math.log2(c / n) for c in Counter(data).values())

def _is_opaque_binary_b64(tok: str, raw: bytes, *, compressed: bool) -> bool:
    if len(raw) < 16 or not _is_binary_bytes(raw): return False
    if compressed: return True
    if (len(tok) < 32 or tok.isalpha() or _HEX_ONLY_RE.fullmatch(tok) or _UUID_RE.fullmatch(tok)
            or SECRET_VALUE_RE.search(tok) or valid_iban(tok) or re.fullmatch(r"[a-z][a-z0-9_-]*", tok) or _CAMEL_IDENT_RE.fullmatch(tok)):
        return False
    if ("/" in tok and "+" not in tok and not tok.endswith("=")
            and len(segs := [s for s in tok.split("/") if s]) >= 2 and all(re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", s) for s in segs)):
        return False
    h_raw = _shannon_entropy(raw)
    if raw.startswith(_BENIGN_MEDIA_MAGIC): return False
    h_tok = _shannon_entropy(tok.encode("ascii", errors="ignore"))
    if len(tok) % 4 == 0 and any(c in "+/=" for c in tok):
        non_nul_ctrl = sum(1 for b in raw if (1 <= b < 0x20 and b not in (9, 10, 13)) or b == 0x7F) / len(raw)
        return (h_tok >= 3.0 and h_raw >= 3.5) or (non_nul_ctrl >= 0.50 and h_raw >= 1.8)
    return (len(tok) >= 44 and any(c.isupper() for c in tok) and any(c.islower() for c in tok)
            and any(c.isdigit() for c in tok) and h_tok >= 4.5 and h_raw >= 4.5)

def _utf8(raw: bytes, meta: DecodeMeta | None, min_len: int = 8, ratio: float = 0.75) -> str | None:
    try: s = raw.decode("utf-8")
    except Exception: return None
    c = _bound(_clean_text(s), meta)
    return c if (c is not None and len(c) >= min_len and len(c) >= ratio * len(s) and all(ch.isprintable() or ch in "\r\n\t" for ch in c)) else None

def _dec_escapes(text: str, meta: DecodeMeta | None = None, **_: Any) -> list[str]:
    out: list[str] = []
    _esc = lambda m: chr(int(m.group(1) or m.group(2), 16) if (m.group(1) or m.group(2)) else int(m.group(3), 8))  # noqa: E731
    for cond, expr in (
        (HTML_NUM_ENT_RE.search(text), lambda: html.unescape(text)),
        (UNICODE_ESC_RE.search(text), lambda: _ESC_UNIT_RE.sub(_esc, text)),
        ("<" in text and _INLINE_HTML_TAG_RE.search(text), lambda: _INLINE_HTML_TAG_RE.sub("", text)),
    ):
        if cond and (u := _bound(canonicalize_text(expr()), meta)) and u != text and u not in out: out.append(u)
    return out
def _dec_url(text: str, meta: DecodeMeta | None = None, **_: Any) -> list[str]:
    if not URL_PCT_RE.search(text): return []
    out = [nxt] if (nxt := _bound(_clean_text(unquote(text)), meta)) and nxt != text else []
    if "+" in text and (np := _bound(_clean_text(unquote_plus(text)), meta)) and np != text and np not in out: out.append(np)
    return out
def _at_cap(out: list[str], limit: int, meta: DecodeMeta | None) -> bool:
    if len(out) < limit: return False
    if meta is not None: meta.oversize = True
    return True
def _dec_b64(text: str, meta: DecodeMeta | None = None, *, allow_opaque_binary: bool = False) -> list[str]:
    decoded, seen = [], set()
    def _try(tok: str, *, wrapped: bool = False, pct_frag: bool = False, rev: bool = False) -> bool:
        if _at_cap(decoded, 32, meta) or len(tok) < 12 or tok in seen: return False
        seen.add(tok)
        if len(tok) % 4 == 1: return not wrapped and tok.count("-") >= 2 and _try(tok.replace("-", ""), wrapped=True)
        padded = tok + "=" * ((4 - len(tok) % 4) % 4)
        try: raw = base64.urlsafe_b64decode(padded)
        except Exception:
            try: raw = base64.urlsafe_b64decode(padded.replace("+", "-").replace("/", "_"))
            except Exception: return False
        raw_dec, compressed = _decompress_stream(raw, meta)
        if compressed and raw_dec is not None: raw = raw_dec
        if compressed and raw_dec is None:
            if meta is not None and meta.oversize: return True
        else:
            try: s = _clean_text(raw.decode("utf-8"))
            except Exception: s = ""
            if len(s) >= 6 and sum(ch.isprintable() for ch in s) / len(s) >= 0.90:
                if (b := _bound(s, meta)) is not None: decoded.append(b)
                return True
            if not compressed and len(raw) >= 4:
                if (inf := _inflate(raw, meta, -zlib.MAX_WBITS)) is not None:
                    if (inf_s := _utf8(inf, meta, min_len=6)) is not None:
                        decoded.append(inf_s)
                        return True
                    if len(inf) >= len(raw):
                        raw = inf
                elif meta is not None and meta.oversize: return True
        if not wrapped and not rev and tok.count("-") >= 2 and _try(tok.replace("-", ""), wrapped=True): return True
        if (allow_opaque_binary and meta is not None and not wrapped and not rev
                and not pct_frag and _is_opaque_binary_b64(tok, raw, compressed=compressed)):
            meta.opaque_binary = True
        return False
    for m in B64_TOKEN_RE.finditer(text):
        _try(tok := m.group(0), pct_frag=(m.start() > 0 and text[m.start() - 1] == "%"))
        if len(tok) >= 16 and not tok.endswith("=") and not (m.start() > 0 and text[m.start() - 1] == "="): _try(tok[::-1], rev=True)
    for m in REV_B64_TOKEN_RE.finditer(text): _try(m.group(0)[::-1], rev=True)
    for m in B64_WRAPPED_RE.finditer(text):
        parts = m.group(0).split()
        full = "".join(parts)
        if any(c.isupper() or c.isdigit() or c in "+/_-=" for c in full): _try(full, wrapped=True)
        run: list[str] = []
        for p in (*parts, ""):
            if p and (len(p) >= 8 or any(c.isupper() or c.isdigit() or c in "+/_-=" for c in p)): run.append(p)
            else:
                if len(run) >= 2: _try("".join(run), wrapped=True)
                run = []
    return decoded[:32]
def _dec_hex(text: str, meta: DecodeMeta | None = None, **_: Any) -> list[str]:
    out, seen = [], set()
    for m in (m for pat in (HEX_TOKEN_RE, HEX_PAIRS_RE) for m in pat.finditer(text)):
        if _at_cap(out, 32, meta): break
        hx = re.sub(r"[ :-]", "", m.group(0)).removeprefix("0x").removeprefix("0X")
        if len(hx) >= 16 and len(hx) % 2 == 0 and hx not in seen:
            seen.add(hx)
            try:
                if (c := _utf8(bytes.fromhex(hx), meta)) is not None: out.append(c)
            except Exception: pass
    return out
def _dec_b32(text: str, meta: DecodeMeta | None = None, **_: Any) -> list[str]:
    out, seen = [], set()
    for m in B32_TOKEN_RE.finditer(text):
        tok = m.group(0)
        if tok in seen or not any(c in "234567=" for c in tok): continue
        if _at_cap(out, 32, meta): break
        seen.add(tok)
        body = tok.rstrip("=").upper()
        if len(body) % 8 in (1, 3, 6): continue
        try:
            if (c := _utf8(base64.b32decode(body + "=" * ((8 - len(body) % 8) % 8), casefold=False), meta)) is not None: out.append(c)
        except Exception: pass
    return out
def _dec_85(text: str, meta: DecodeMeta | None, ascii85: bool) -> list[str]:
    adobe_ok, spec = (ascii85 and "<~" in text and "~>"), (_A85_SPECIAL_RE if ascii85 else _B85_SPECIAL_RE)
    if not adobe_ok and not spec.search(text): return []
    out, seen = [], set()
    def _try(tok: str, adobe: bool = False) -> None:
        if _at_cap(out, 16, meta) or tok in seen: return
        seen.add(tok)
        try:
            raw = base64.a85decode(tok, adobe=adobe) if ascii85 else base64.b85decode(tok)
            if (c := _utf8(raw, meta, min_len=6)) is not None: out.append(c)
        except Exception: pass
    if adobe_ok:
        for m in A85_ADOBE_RE.finditer(text): _try(m.group(0), True)
    for m in (A85_TOKEN_RE if ascii85 else B85_TOKEN_RE).finditer(text):
        if _at_cap(out, 16, meta): break
        if spec.search(m.group(0)) and "://" not in m.group(0): _try(m.group(0))
    return out

_DECODE_STEPS = (
    ("html", _dec_escapes), ("url", _dec_url), ("base64", _dec_b64), ("hex", _dec_hex), ("base32", _dec_b32),
    ("base85", lambda t, m=None, **_: _dec_85(t, m, False)), ("ascii85", lambda t, m=None, **_: _dec_85(t, m, True)),
)

def _decode_layers_with_meta(
    text: str, *, max_depth: int = 8, max_states: int = 40, allow_opaque_binary: bool = False,
) -> tuple[list[tuple[str, str]], DecodeMeta]:
    meta = DecodeMeta()
    if not text or max_depth <= 0 or max_states <= 0: return [], meta
    out, seen, queue = [], {text}, deque([(text, "", 0)])
    while queue and len(out) < max_states:
        cur, outer, depth = queue.popleft()
        if depth >= max_depth: continue
        for step_via, fn in _DECODE_STEPS:
            for nxt in fn(cur, meta, allow_opaque_binary=allow_opaque_binary):
                if not nxt or nxt in seen: continue
                seen.add(nxt)
                via = outer or step_via
                out.append((nxt, via))
                if len(out) >= max_states:
                    meta.oversize = True
                    return out, meta
                if depth + 1 < max_depth: queue.append((nxt, via, depth + 1))
                elif not meta.depth_exceeded and any(c and c not in seen for _, pf in _DECODE_STEPS for c in pf(nxt, meta, allow_opaque_binary=False)):
                    meta.depth_exceeded = True
    return out, meta

def decode_layers(text: str, *, max_depth: int = 8, max_states: int = 40) -> list[tuple[str, str]]:
    """Bounded fixed-point BFS decoder over HTML/tags/Unicode escapes, URL, Base64(+compression), Hex, Base32, Base85, ASCII85."""
    return _decode_layers_with_meta(text, max_depth=max_depth, max_states=max_states)[0]

def iter_decoded_texts(
    raw: str, *, allow_opaque_binary: bool = True, meta: DecodeMeta | None = None, max_depth: int = 8, max_states: int = 40,
) -> Iterator[tuple[str, str, bool]]:
    """Shared generator yielding `(chunk, via, is_decoded)` over cleaned raw + BFS-decoded layers."""
    if not (cleaned := _clean_text(raw)).strip(): return
    chunks, cut = _chunk_text(cleaned)
    if cut and meta is not None: meta.oversize = True
    for ch in chunks: yield ch, "exact", False
    for d_in in ([cleaned] if len(cleaned) <= GZIP_MAX_BYTES else chunks):
        decoded, dm = _decode_layers_with_meta(d_in, max_depth=max_depth, max_states=max_states, allow_opaque_binary=allow_opaque_binary)
        if meta is not None:
            for k in ("oversize", "depth_exceeded", "opaque_binary"): setattr(meta, k, getattr(meta, k) or getattr(dm, k))
        for dec, dvia in decoded:
            d_chunks, d_cut = _chunk_text(dec)
            if d_cut and meta is not None: meta.oversize = True
            for d_ch in d_chunks: yield d_ch, dvia, True

# --- Secret & structured regex scanners ---
def _is_benign_rot13_sk_slug(matched: str) -> bool:
    body = matched[3:]
    if not matched.lower().startswith("sk-") or any(c.isupper() for c in body) or "-" not in body: return False
    parts = [p for p in body.split("-") if p]
    return not (len(parts) == 2 and (len(parts[1]) >= 16 or (len(parts[1]) >= 12 and any(c.isdigit() for c in parts[1]))))

def has_secret_value(text: str) -> bool:
    """Check raw, Bearer/Basic/cred-assign, folded (`s_k_-_...`), AWS, reversed, ROT13, or reversed+ROT13 secret tokens."""
    if (any(not check or check(m.group(0)) for pats, check in _SECRET_RULES for p in pats for m in p.finditer(text))
            or SECRET_VALUE_RE.search(text[::-1])): return True
    if not any(c.isalpha() for c in text): return False
    rot = codecs.decode(text, "rot_13")
    return any(not _is_benign_rot13_sk_slug(m.group(0)) for v in (rot, rot[::-1]) for m in SECRET_VALUE_RE.finditer(v))

def _regex_scan(text: str, targets: set[str], field: str, via: str) -> list[Finding]:
    scores, checked, hits = {"CREDIT_CARD": 0.95, "IBAN_CODE": 0.95, "EMAIL_ADDRESS": 0.95, "IL_ID": 0.90, "SECRET": 0.90}, set(), []
    for ent, _, pats, check in SPAN_ENTITY_RULES:
        if ent not in targets or ent in checked: continue
        if ent == "SECRET": matched = has_secret_value(text)
        elif ent == "IBAN_CODE":
            views = (text, text[::-1], rot := codecs.decode(text, "rot_13"), rot[::-1]) if any(c.isalpha() for c in text) else (text, text[::-1])
            matched = any(valid_iban(m.group(0)) for v in views for m in IBAN_RE.finditer(v))
        else:
            matched = any(
                (not check or check(m.group(0))) and not (ent == "IL_ID" and _is_benign_il_id(text, m.start()))
                and not (ent == "HOME_ADDRESS" and _is_benign_home_addr(text, m.start())) for p in pats for m in p.finditer(text))
        if ent in ("SECRET", "IBAN_CODE") or matched: checked.add(ent)
        if matched: hits.append(_finding(ent, field, scores.get(ent, 0.85), via))
    return hits

def custom_value_spans(text: str, custom_value: str) -> list[tuple[int, int]]:
    """Exact `(start, end)` spans in `text` matching `custom_value` (direct, Hebrew ה-article, spaced, rev, ROT13, rev+ROT13)."""
    raw_cv = custom_value.strip()
    needle = re.sub(r"^(?:my|our|the)\s+", "", raw_cv, flags=re.I).strip()
    if not text or not needle: return []
    lt, ln, lr = text.lower(), needle.lower(), raw_cv.lower()
    base_map = None if len(lt) == len(text) else [i for i, ch in enumerate(text) for _ in ch.lower()]
    spans: list[tuple[int, int]] = []
    def _find(hay: str, sub: str, imap: list[int] | None = None, he_drop: set[int] | None = None) -> None:
        pos = 0
        while sub and (i := hay.find(sub, pos)) != -1:
            s, e = (imap[i], imap[i + len(sub) - 1] + 1) if imap is not None else (i, i + len(sub))
            if he_drop and s > 0 and s - 1 in he_drop: s -= 1
            spans.append((base_map[s], base_map[e - 1] + 1) if base_map is not None else (s, e))
            pos = i + len(sub)
    vals = tuple(dict.fromkeys((ln, lr)))
    for v in vals:
        _find(lt, v)
        if len(v) >= 6:
            _find(lt, v[::-1])
            if any("a" <= c <= "z" for c in v):
                rot = codecs.encode(v, "rot_13")
                for var in (rot, rot[::-1]): _find(lt, var)
    if (he_ln := HE_ARTICLE_RE.sub("", ln)) and (he_ln != ln or HE_ARTICLE_RE.search(lt)):
        he_drop = {m.start() for m in HE_ARTICLE_RE.finditer(lt)}
        hmap = [i for i in range(len(lt)) if i not in he_drop] if he_drop else None
        _find("".join(lt[i] for i in hmap) if hmap is not None else lt, he_ln, hmap, he_drop)
    if _SPACED_LETTERS_RE.search(lt):
        sp_drop = {i for m in _SPACED_LETTERS_RE.finditer(lt) for i in range(m.start(), m.end()) if lt[i].isspace()}
        cmap = [i for i in range(len(lt)) if i not in sp_drop]
        collapsed = "".join(lt[i] for i in cmap)
        for v in vals: _find(collapsed, v, cmap)
        if len(ln_ns := re.sub(r"\s+", "", ln)) >= 6:
            nmap = [i for i in range(len(lt)) if not lt[i].isspace()]
            _find("".join(lt[i] for i in nmap), ln_ns, nmap)
    out: list[tuple[int, int]] = []
    for s, e in sorted(spans, key=lambda x: (x[0], -x[1])):
        if not out or s >= out[-1][1]: out.append((s, e))
        elif e > out[-1][1]: out[-1] = (out[-1][0], e)
    return out

def _custom_scan(text: str, custom_value: str, field: str, via: str) -> list[Finding]:
    if custom_value_spans(text, custom_value): return [_finding("OTHER", field, 0.95, via)]
    return [_finding("OTHER", field, 0.90, via)] if (SECRET_HINT_RE.search(custom_value) and has_secret_value(text)) else []

# --- Shared English & per-language spaCy NER packs ---
SPACY_LANG_MODELS = {"de": "de_core_news_sm", "fr": "fr_core_news_sm", "es": "es_core_news_sm", "ru": "ru_core_news_sm"}
SPACY_LABELS = {"PER": "PERSON", "PERSON": "PERSON", "LOC": "LOCATION", "GPE": "LOCATION"}
SPACY_EXCLUDE = ("parser", "lemmatizer", "trainable_lemmatizer", "tagger", "morphologizer", "attribute_ruler", "senter")
NER_TARGETS = {"PERSON", "LOCATION"}
LATIN_ACCENTS = re.compile(r"[àâäçéèêëíîïñóôöúùûüßœ]", re.I)

_EN_NER_LOCK = threading.Lock()
_EN_NER_UNSET = object()
_EN_NER_NLP: Any = _EN_NER_UNSET


def get_en_ner(*, reset: bool = False) -> Any:
    """Return the shared offline English spaCy NER pipeline (`tok2vec` + `ner` only)."""
    global _EN_NER_NLP
    if reset:
        with _EN_NER_LOCK: _EN_NER_NLP = _EN_NER_UNSET
    if _EN_NER_NLP is not _EN_NER_UNSET: return _EN_NER_NLP
    if not installed_ner_models()["en"]: return None
    with _EN_NER_LOCK:
        if _EN_NER_NLP is _EN_NER_UNSET:
            try:
                import spacy
                _EN_NER_NLP = spacy.load("en_core_web_sm", exclude=list(SPACY_EXCLUDE))
            except (Exception, SystemExit): return None
    return _EN_NER_NLP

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
    return [_finding(e, f, 1.0, v) for cond, e, f, v in (
        (meta.oversize, "PAYLOAD_LIMIT_EXCEEDED", f"{field}(limit_exceeded)", "compressed_limit_exceeded"),
        (meta.depth_exceeded, "DECODE_DEPTH_EXCEEDED", f"{field}(decode_depth)", "decode_depth_exceeded"),
        (allow_opaque and meta.opaque_binary, "OPAQUE_BINARY", f"{field}(opaque_binary)", "opaque_binary_payload"),
    ) if cond]

def _dedup(findings: list[Finding]) -> list[Finding]:
    best: dict[tuple[str, str, str], Finding] = {}
    for f in findings:
        if (k := (f.entity, f.field, f.via)) not in best or f.score > best[k].score: best[k] = f
    return list(best.values())

def _has_split_email(*groups: list[str]) -> bool:
    for grp in groups:
        for i in range(len(grp) - 1):
            cur = grp[i].strip()
            for nxt in (s.strip() for s in grp[i + 1:i + 4]):
                if not cur or not nxt or not ((cur.endswith("@") and re.match(r"^[A-Za-z0-9]", nxt))
                    or (nxt.startswith("@") and re.search(r"[A-Za-z0-9._%+-]$", cur) and "@" not in cur.split()[-1])
                    or ("@" in cur and "." not in cur.rsplit("@", 1)[1] and re.match(r"^[A-Za-z0-9.-]", nxt) and not _FILE_EXT_RE.match(nxt))): break
                cur += nxt
                if EMAIL_RE.search(cur): return True
    return False

def _collect_split_candidates(val_texts: list[str], key_texts: list[str], all_digits: list[str], remaining: set[str]) -> tuple[list[str], bool]:
    cands, seen, truncated = [], set(), False
    def _add(s: str) -> None:
        nonlocal truncated
        if not s: return
        chunks, cut = _chunk_text(s)
        truncated = truncated or cut
        for c in chunks:
            if c and c not in seen:
                seen.add(c)
                cands.append(c)
    for grp in (val_texts, key_texts):
        if len(grp) < 2: continue
        _add("".join(t.strip() for t in grp))
        _add(" ".join(t.strip() for t in grp))
        if len(dig := [t.strip() for t in grp if _SPLIT_DIGIT_ONLY_RE.fullmatch(t.strip()) and any(c.isdigit() for c in t)]) >= 2:
            _add("".join(dig))
            _add(" ".join(dig))
        if len(g4 := [g for t in grp for g in _SPLIT_DIGIT_4_RE.findall(t)]) >= 4:
            _add(" x ".join("".join(g4[-20:][i:i + 4]) for i in range(len(g4[-20:]) - 3)))
        if "CREDIT_CARD" in remaining:
            for seq, labeled in (
                ([(None, g) for t in grp for g in _SPLIT_DIGIT_3_8_RE.findall(BENIGN_LABEL_NUM_RE.sub(" ", t))][-24:], False),
                ([(m.group(1).lower(), m.group(2)) for t in grp for m in _BENIGN_LABEL_CAP_RE.finditer(t)][-24:], True),
            ):
                for i in range(len(seq)) if len(seq) >= 3 else ():
                    acc, lbls, has_long = "", set(), False
                    for j in range(i, min(i + 6, len(seq))):
                        lbl, part = seq[j]
                        lbls.add(lbl)
                        has_long = has_long or len(part) >= 5
                        acc += part
                        if len(acc) > 19: break
                        if j > i and len(acc) >= 13 and (not labeled or len(lbls) >= 2 or has_long) and valid_card_number(acc):
                            _add(acc)
                            break
    if len(all_digits) >= 2: _add("".join(all_digits))
    return cands, truncated

class Detector:
    """Offline PII & custom-asset scanner backed by spaCy NER (+ pure-regex fallback) and optional multilingual packs."""
    def __init__(
        self, use_presidio: bool = True, score_threshold: float = 0.50,
        enabled_langs: set[str] | list[str] | None = None, *, use_ner: bool | None = None,
    ) -> None:
        enable_en_ner = use_presidio if use_ner is None else use_ner
        self.score_threshold = score_threshold
        self._en_nlp = get_en_ner() if enable_en_ner else None
        self._spacy_models: dict[str, Any] = {}
        self._spacy_lock = threading.Lock()
        self.enabled_langs = resolve_enabled_langs(enabled_langs)

    def reload_langs(self, enabled_langs: set[str] | list[str] | None = None) -> set[str]:
        with self._spacy_lock:
            self.enabled_langs = resolve_enabled_langs(enabled_langs)
            for lang in [l for l in self._spacy_models if l not in self.enabled_langs]: del self._spacy_models[lang]
        return self.enabled_langs
    @property
    def loaded_ner_langs(self) -> set[str]: return {l for l, nlp in self._spacy_models.items() if nlp is not None}
    @property
    def backend(self) -> str: return "spacy" if self._en_nlp is not None else "regex"
    def _spacy_model(self, lang: str):
        if lang not in SPACY_LANG_MODELS or lang not in self.enabled_langs: return None
        with self._spacy_lock:
            if lang not in self._spacy_models:
                try:
                    import spacy
                    self._spacy_models[lang] = spacy.load(SPACY_LANG_MODELS[lang], exclude=list(SPACY_EXCLUDE))
                except Exception: self._spacy_models[lang] = None
            return self._spacy_models[lang]
    def _spacy_scan(self, text: str, targets: set[str], field: str, via_override: str | None) -> list[Finding]:
        from parser.lang_router import detect_lang
        lang = detect_lang(text)
        if lang in SPACY_LANG_MODELS: langs = [lang] if lang in self.enabled_langs else []
        elif lang == "en" and LATIN_ACCENTS.search(text): langs = [x for x in ("de", "fr", "es") if x in self.enabled_langs]
        else: langs = []
        return [_finding(e, field, 0.85, via_override or f"spacy:{lg}") for lg in langs
                if (nlp := self._spacy_model(lg)) is not None for ent in nlp(text).ents if (e := SPACY_LABELS.get(ent.label_)) in targets]
    def _scan_text(
        self, text: str, targets: set[str], custom_value: str | None, field: str,
        via_override: str | None = None, allow_ner: bool = True,
    ) -> list[Finding]:
        hits: list[Finding] = []
        eff = targets if allow_ner else targets - NER_TARGETS
        if struct_targets := eff - {"OTHER"} - NER_TARGETS: hits.extend(_regex_scan(text, struct_targets, field, via_override or "regex"))
        if allow_ner and self._en_nlp is not None and 0.85 >= self.score_threshold:
            want_ner = eff & NER_TARGETS
            cues = list(HOME_RESIDENTIAL_CUE_RE.finditer(text)) if "HOME_ADDRESS" in eff and not any(h.entity == "HOME_ADDRESS" for h in hits) else []
            if want_ner or cues:
                ents = self._en_nlp(text).ents
                hits.extend(_finding(m, field, 0.85, via_override or "spacy:en") for ent in ents if (m := SPACY_LABELS.get(ent.label_)) in want_ner)
                if cues and any(SPACY_LABELS.get(e.label_) == "LOCATION" and any(
                    0 <= e.start_char - c.end() <= 60 and "\n" not in text[c.end():e.start_char]
                    and not re.search(r"[.!?]\s", text[c.end():e.start_char]) for c in cues) for e in ents):
                    hits.append(_finding("HOME_ADDRESS", field, 0.85, via_override or "spacy:home_location"))
        if allow_ner and (eff & NER_TARGETS): hits.extend(self._spacy_scan(text, eff & NER_TARGETS, field, via_override))
        if "OTHER" in eff and custom_value: hits.extend(_custom_scan(text, custom_value, field, via_override or "custom"))
        return hits
    @staticmethod
    def _expand_targets(entities: list[str]) -> set[str]:
        return (set(entities) - {"PII"} | set(PII_ENTITIES)) if "PII" in entities else set(entities)
    def _scan_decoded(self, raw: str, targets: set[str], custom_value: str | None, field: str,
                      *, via_override: str | None, allow_opaque: bool, allow_ner: bool, is_split: bool = False) -> list[Finding]:
        meta, hits = DecodeMeta(), []
        for chunk, dvia, is_dec in iter_decoded_texts(raw, allow_opaque_binary=allow_opaque, meta=meta):
            eff = (targets if is_dec else targets - {"EMAIL_ADDRESS"}) if is_split else targets
            if eff: hits.extend(self._scan_text(chunk, eff, custom_value, field if is_split else (f"{field}({dvia})" if is_dec else field),
                                                via_override=(via_override or (dvia if is_dec else None)),
                                                allow_ner=(allow_ner and (not is_dec or dvia in ("base64", "url")))))
        hits.extend(_meta_findings(meta, field, allow_opaque=allow_opaque))
        return hits
    def scan_texts(self, texts: list[str], entities: list[str], custom_value: str | None = None,
                   field: str = "session_window", via: str = "split_window", allow_ner: bool = False) -> list[Finding]:
        if not (targets := self._expand_targets(entities)): return []
        return _dedup([f for raw in texts for f in self._scan_decoded(
            raw, targets, custom_value, field, via_override=via, allow_opaque=(via != "split_window"), allow_ner=allow_ner)])
    def scan(self, args: dict[str, Any], entities: list[str], custom_value: str | None = None) -> list[Finding]:
        targets = self._expand_targets(entities)
        items, truncated = _extract_strings(args)
        if truncated and targets: return [_finding("PAYLOAD_LIMIT_EXCEEDED", "args(limit_exceeded)", 1.0, "custom")]
        if not targets: return []
        hits, vals, keys, all_digits = [], [], [], []
        for field, text, is_key in items:
            (keys if is_key else vals).append(text)
            st = text.strip()
            if _SPLIT_DIGIT_ONLY_RE.fullmatch(st) and any(c.isdigit() for c in st): all_digits.append(st)
            elif is_key and (pm := _SPLIT_PREFIXED_DIGIT_RE.fullmatch(st)) and sum(c.isdigit() for c in pm.group(1)) >= 4:
                all_digits.append(pm.group(1))
            hits.extend(self._scan_decoded(text, targets, custom_value, field, via_override=None, allow_opaque=True, allow_ner=(not is_key)))
        remaining = targets - {f.entity for f in hits}
        if remaining and (len(vals) >= 2 or len(keys) >= 2 or len(all_digits) >= 2):
            if "EMAIL_ADDRESS" in remaining and _has_split_email(vals, keys):
                hits.append(_finding("EMAIL_ADDRESS", "args(split_fields)", 0.95, "split_fields"))
            cands, cut = _collect_split_candidates(vals, keys, all_digits, remaining)
            if cut: hits.append(_finding("PAYLOAD_LIMIT_EXCEEDED", "args(limit_exceeded)", 1.0, "custom"))
            for joined in cands:
                hits.extend(self._scan_decoded(
                    joined, remaining, custom_value, "args(split_fields)",
                    via_override="split_fields", allow_opaque=False, allow_ner=False, is_split=True))
        return _dedup(hits)
