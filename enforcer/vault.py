"""Handle-isolated response vaulting and data-driven dynamic session taint (raw secrets strictly in RAM)."""
from __future__ import annotations

import codecs
import copy
import hashlib
import hmac
import json
import math
import re
import secrets
import threading
from collections.abc import Iterable
from typing import TYPE_CHECKING
from typing import Any

from enforcer.detectors import (
    A85_ADOBE_RE,
    B32_TOKEN_RE,
    B64_TOKEN_RE,
    B64_WRAPPED_RE,
    B85_TOKEN_RE,
    HEX_PAIRS_RE,
    HEX_TOKEN_RE,
    HTML_NUM_ENT_RE,
    IBAN_RE,
    NER_TARGETS,
    PII_ENTITIES,
    REV_B64_TOKEN_RE,
    SECRET_VALUE_RE,
    SPACY_LABELS,
    SPAN_ENTITY_RULES,
    UNICODE_ESC_RE,
    URL_PCT_RE,
    DecodeMeta,
    _AWS_SECRET_KEY_RE,
    _INLINE_HTML_TAG_RE,
    _extract_strings,
    _is_benign_home_addr,
    _is_benign_il_id,
    _is_benign_rot13_sk_slug,
    _is_secret_value,
    canonicalize_text,
    canonicalize_with_map,
    custom_value_spans,
    get_en_ner,
    has_secret_value,
    iter_decoded_texts,
    load_tables,
    valid_card_number,
    valid_iban,
    valid_il_id,
)
from enforcer.registry import FORBIDDEN_DETOKENIZE_CATS
from enforcer.types import Finding
from enforcer.types import ToolCall

if TYPE_CHECKING:
    from enforcer.store import RuntimeStateStore

_VLT_TABLES = load_tables("vault")
HANDLE_RE = re.compile(r"<<REF:([A-Z_]+):([0-9a-f]{16})>>")
_UNINSPECTABLE = "[REDACTED:UNINSPECTABLE_PAYLOAD]"
_CANARY_MAP = _VLT_TABLES["canary_map"]
_BENIGN_SPLIT_KEYS = frozenset(_VLT_TABLES["benign_split_keys"])
_URL_ENC_SPAN_RE = re.compile(r"[^\s\"'<>]*%[0-9A-Fa-f]{2}[^\s\"'<>]*")
_UNICODE_ESC_SPAN_RE = re.compile(
    r"[^\s\"'<>]*(?:\\u[0-9a-fA-F]{4}|\\x[0-9a-fA-F]{2}|\\[0-3][0-7]{2})[^\s\"'<>]*"
)
_HTML_ENT_SPAN_RE = re.compile(r"[^\s\"'<>]*&#(?:\d{2,7}|[xX][0-9a-fA-F]{2,6});[^\s\"'<>]*")
_ENCODED_RES = (
    A85_ADOBE_RE,
    _HTML_ENT_SPAN_RE,
    _UNICODE_ESC_SPAN_RE,
    _URL_ENC_SPAN_RE,
    REV_B64_TOKEN_RE,
    B64_TOKEN_RE,
    B64_WRAPPED_RE,
    HEX_TOKEN_RE,
    HEX_PAIRS_RE,
    B32_TOKEN_RE,
    B85_TOKEN_RE,
)
_HANDLE_SEP = r"[\s\-_/.:,|;()\[\]*+=\\~#!@$^&?<>'\"`{}%]{0,4}"
_BARE_HEX16_RE = re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{16}(?![0-9a-fA-F])")
_ALNUM_RE = re.compile(r"[0-9a-z]+")
_PURE_HEX_RE = re.compile(r"[0-9a-f]+")
_HEX4_RE = re.compile(r"[0-9a-f]{4}")
_NON_HEX_RE = re.compile(r"[^0-9a-f]+")
_SINGLE_ESC_RE = re.compile(
    r"\\u([0-9a-fA-F]{4})|\\x([0-9a-fA-F]{2})|\\([0-3][0-7]{2})"
    r"|&#(\d{2,7});|&#[xX]([0-9a-fA-F]{2,6});|%([0-9A-Fa-f]{2})"
)
_META_DOMAIN = b"policy-compiler:vault-meta:v1"
_SPLIT_KV_DIGIT_RE = re.compile(r"^(?:([A-Za-z_][A-Za-z0-9_\-]{0,11})\s*[:=#]\s*|#\s*)?([\d\s.\-/,_:|]+)$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{1,2}-\d{1,2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:?\d{2})?)?$")
_get_ner_nlp = get_en_ner


def _canary_entity(cat: str) -> str:
    return _CANARY_MAP.get(cat.lower()) or re.sub(r"[^A-Z_]", "_", cat.upper()).strip("_") or "CANARY"


def _canon_val(entity: str, raw: str) -> str:
    cleaned = canonicalize_text(raw, strip_html=True)
    if entity in ("CREDIT_CARD", "IL_ID"):
        return re.sub(r"\D", "", cleaned)
    if entity == "IBAN_CODE":
        return re.sub(r"[\s.\-/_:|]+", "", cleaned).upper()
    if entity == "EMAIL_ADDRESS":
        return cleaned.lower()
    if entity == "PHONE_NUMBER":
        return re.sub(r"[^\d+]", "", cleaned)
    return cleaned


def _cand_sort_key(cand: tuple[int, int, int, str, bool, str | None]) -> tuple[int, int, int]:
    return cand[0], cand[2], -(cand[1] - cand[0])


def _select_spans(cands: list[tuple[int, int, int, str, bool, str | None]]):
    out: list[tuple[int, int, str, bool, str | None]] = []
    end_hi = -1
    for start, end, _, ent, is_canary, tid in sorted(cands, key=_cand_sort_key):
        if start >= end_hi and end > start:
            out.append((start, end, ent, is_canary, tid))
            end_hi = end
    return out


def _expand_html_span(rs: int, re_: int, tags: list[tuple[int, int, str, bool]]) -> tuple[int, int]:
    changed = True
    while changed:
        changed = False
        inside = [(name, is_close) for s, e, name, is_close in tags if rs <= s and e <= re_]
        for s, e, name, is_close in tags:
            if not is_close and e == rs and (name, True) in inside:
                rs = s
                changed = True
            elif is_close and s == re_ and (name, False) in inside:
                re_ = e
                changed = True
    return rs, re_


def _has_escape_marker(text: str) -> bool:
    return bool(UNICODE_ESC_RE.search(text) or HTML_NUM_ENT_RE.search(text) or URL_PCT_RE.search(text))


def _unescape_with_map(text: str) -> tuple[str, list[int], list[int]]:
    out: list[str] = []
    raw_starts: list[int] = []
    raw_ends: list[int] = []
    pos = 0
    for match in _SINGLE_ESC_RE.finditer(text):
        start, end = match.span()
        for idx in range(pos, start):
            out.append(text[idx])
            raw_starts.append(idx)
            raw_ends.append(idx + 1)
        hex_code = match.group(1) or match.group(2) or match.group(5) or match.group(6)
        dec_code = match.group(4)
        oct_code = match.group(3)
        if hex_code is not None:
            code = int(hex_code, 16)
        elif dec_code is not None:
            code = int(dec_code, 10)
        else:
            code = int(oct_code, 8)
        if 0 <= code <= 0x10FFFF and not (0xD800 <= code <= 0xDFFF):
            out.append(chr(code))
            raw_starts.append(start)
            raw_ends.append(end)
        else:
            for idx in range(start, end):
                out.append(text[idx])
                raw_starts.append(idx)
                raw_ends.append(idx + 1)
        pos = end
    for idx in range(pos, len(text)):
        out.append(text[idx])
        raw_starts.append(idx)
        raw_ends.append(idx + 1)
    return "".join(out), raw_starts, raw_ends


def _is_rot13_secret_value(text: str) -> bool:
    return _is_secret_value(text) and not _is_benign_rot13_sk_slug(text)


def _rule_hits_text(text: str, ent: str, pats: tuple[re.Pattern[str], ...], check: Any) -> bool:
    if ent == "SECRET":
        return has_secret_value(text)
    for pat in pats:
        for match in pat.finditer(text):
            if check and not check(match.group(0)):
                continue
            if ent == "IL_ID" and _is_benign_il_id(text, match.start()):
                continue
            if ent == "HOME_ADDRESS" and _is_benign_home_addr(text, match.start()):
                continue
            return True
    return False


def _find_decoded_entity(
    text: str,
    targets: set[str],
    custom_values: list[str],
    honeytokens: Any,
) -> tuple[str, bool, str | None] | None:
    if honeytokens is not None:
        ht = honeytokens.scan({"text": text})
        if ht and ht[0]["token_id"] != "HT-TRUNCATED":
            return _canary_entity(ht[0]["category"]), True, ht[0]["token_id"]
    for ent, _, pats, check in SPAN_ENTITY_RULES:
        if ent in targets and _rule_hits_text(text, ent, pats, check):
            return ent, False, None
    if "OTHER" in targets and any(custom_value_spans(text, cv) for cv in custom_values):
        return "OTHER", False, None
    return None


def _split_digit_info(cs: str, key: Any) -> tuple[str, bool] | None:
    if len(cs) > 32:
        return None
    match = _SPLIT_KV_DIGIT_RE.fullmatch(cs)
    if match is None:
        return None
    body = match.group(2).strip()
    if _ISO_DATE_RE.fullmatch(body):
        return None
    digits = re.sub(r"\D", "", body)
    if not (0 < len(digits) <= 16):
        return None
    prefix = (match.group(1) or "").lower()
    is_benign = (isinstance(key, str) and key.lower() in _BENIGN_SPLIT_KEYS) or prefix in _BENIGN_SPLIT_KEYS
    return digits, is_benign


def _matches_cross_boundary(
    joined: str,
    first_end: int,
    last_start: int,
    pat: re.Pattern[str],
    check: Any = None,
) -> bool:
    for match in pat.finditer(joined):
        if match.start() < first_end and match.end() > last_start:
            if check is None or check(match.group(0)):
                return True
    return False


def _split_match(
    chunk: list[tuple[Any, Any, str, str, str | None, bool]],
    targets: set[str],
    ht_tokens: list[tuple[Any, re.Pattern[str]]],
    *,
    digit_only: bool = False,
):
    raw_joined = "".join(r for _, _, _, r, _, _ in chunk)
    if all(d is not None for _, _, _, _, d, _ in chunk) and sum(not b for _, _, _, _, _, b in chunk) >= 2:
        d_parts = [d for _, _, _, _, d, _ in chunk if d is not None]
        jd = "".join(d_parts)
        for tok, _ in ht_tokens:
            if tok.digits_only and tok.digits_only == jd:
                return _canary_entity(tok.category), jd, True, tok.token_id
        has_shape = sum(len(p) >= 3 for p in d_parts) >= 2 or (
            len(d_parts) >= 9 and all(len(p) == 1 for p in d_parts)
        )
        if has_shape:
            if "CREDIT_CARD" in targets and 13 <= len(jd) <= 19 and valid_card_number(jd):
                return "CREDIT_CARD", jd, False, None
            if not digit_only and "IL_ID" in targets and len(jd) == 9 and valid_il_id(jd):
                return "IL_ID", jd, False, None
    cs_list = [] if digit_only else [c for _, _, c, _, _, _ in chunk]
    if cs_list and all(0 < len(c) <= 32 and not any(ch.isspace() for ch in c) for c in cs_list):
        joined = "".join(cs_list)
        first_end = len(cs_list[0])
        last_start = len(joined) - len(cs_list[-1])
        for tok, pat in ht_tokens:
            if _matches_cross_boundary(joined, first_end, last_start, pat):
                return _canary_entity(tok.category), raw_joined, True, tok.token_id
        if "SECRET" in targets:
            if _matches_cross_boundary(joined, first_end, last_start, SECRET_VALUE_RE):
                return "SECRET", raw_joined, False, None
            if _matches_cross_boundary(joined, first_end, last_start, _AWS_SECRET_KEY_RE):
                return "SECRET", raw_joined, False, None
        if "IBAN_CODE" in targets and _matches_cross_boundary(joined, first_end, last_start, IBAN_RE, valid_iban):
            return "IBAN_CODE", raw_joined, False, None
    return None


def _keep_cross_field_hex(text: str) -> str:
    hx = _NON_HEX_RE.sub("", text)
    if not hx:
        return ""
    if len(text) <= 512 and (len(text) <= 32 or _HEX4_RE.search(text) or len(hx) <= 32):
        return hx
    if len(hx) <= 64:
        return hx
    return hx[:32] + hx[-32:]


class DataVault:
    """Handle-isolated response vault (raw secrets strictly in RAM) + data-driven dynamic session taint."""

    def __init__(self, runtime_store: RuntimeStateStore | None = None, *, hmac_key: bytes | None = None) -> None:
        self._store = runtime_store
        self._lock = threading.RLock()
        if hmac_key is not None:
            key = hmac_key
        elif runtime_store is not None:
            key = runtime_store.hmac_key
        else:
            key = secrets.token_bytes(32)
        self._meta_key = hmac.new(key, _META_DOMAIN, hashlib.sha256).digest()
        self._ram: dict[tuple[str, str], str] = {}
        self._rev: dict[tuple[str, str, str], str] = {}
        self._meta: dict[str, dict[str, Any]] = {}
        self._taint: dict[str, dict[str, Any]] = {}

    def _read(self) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
        if self._store is None:
            return self._meta, self._taint
        st = self._store.read()
        return st["vault_meta"], st["session_taint"]

    def _save(self, meta: dict[str, dict[str, Any]], taint: dict[str, dict[str, Any]]) -> None:
        if self._store is None:
            self._meta = meta
            self._taint = taint
            return
        st = self._store.load()
        st["vault_meta"] = meta
        st["session_taint"] = taint
        self._store.save(st)

    def _mint(
        self,
        sid: str,
        ent: str,
        raw: str,
        meta: dict[str, dict[str, Any]],
        minted: list[dict[str, Any]],
        *,
        is_canary: bool = False,
        token_id: str | None = None,
    ) -> tuple[str, bool]:
        canon = _canon_val(ent, raw)
        cached = self._rev.get((sid, ent, canon))
        if cached is not None and cached in meta:
            return f"<<REF:{ent}:{cached}>>", False
        hid = secrets.token_hex(8)
        while hid in meta:
            hid = secrets.token_hex(8)
        self._ram[(sid, hid)] = raw
        self._rev[(sid, ent, canon)] = hid
        meta[hid] = {
            "session_id": sid,
            "entity": ent,
            "is_canary": bool(is_canary),
            "token_id": token_id,
            "value_hmac": hmac.new(self._meta_key, canon.encode("utf-8"), hashlib.sha256).hexdigest(),
        }
        handle = f"<<REF:{ent}:{hid}>>"
        minted.append(
            {
                "handle": handle,
                "handle_id": hid,
                "entity": ent,
                "is_canary": bool(is_canary),
                "token_id": token_id,
            }
        )
        return handle, True

    def _replace(
        self,
        text: str,
        chosen: list[tuple[int, int, str, bool, str | None]],
        sid: str,
        meta: dict[str, dict[str, Any]],
        minted: list[dict[str, Any]],
    ) -> tuple[str, bool]:
        parts: list[str] = []
        cur = 0
        dirty = False
        for start, end, ent, is_canary, tid in chosen:
            handle, is_new = self._mint(sid, ent, text[start:end], meta, minted, is_canary=is_canary, token_id=tid)
            dirty = dirty or is_new
            parts.append(text[cur:start])
            parts.append(handle)
            cur = end
        parts.append(text[cur:])
        return "".join(parts), dirty

    def _scrub_escaped_residual(
        self,
        text: str,
        sid: str,
        targets: set[str],
        custom_values: list[str],
        ht_tokens: list[tuple[Any, re.Pattern[str]]],
        honeytokens: Any,
        meta: dict[str, dict[str, Any]],
        minted: list[dict[str, Any]],
    ) -> tuple[str, bool, bool]:
        if not _has_escape_marker(text):
            return text, False, False
        parts: list[str] = []
        cur = 0
        changed = False
        dirty = False
        matches = list(HANDLE_RE.finditer(text))
        spans: list[tuple[int, int]] = []
        for match in matches:
            if match.start() > cur:
                spans.append((cur, match.start()))
            cur = match.end()
        if cur < len(text):
            spans.append((cur, len(text)))
        cursor = 0
        for start, end in spans:
            parts.append(text[cursor:start])
            seg = text[start:end]
            cursor = end
            if not _has_escape_marker(seg):
                parts.append(seg)
                continue
            seg_meta = DecodeMeta()
            hit: tuple[str, bool, str | None] | None = None
            for dec, _, is_dec in iter_decoded_texts(seg, allow_opaque_binary=False, meta=seg_meta):
                if is_dec:
                    hit = _find_decoded_entity(dec, targets, custom_values, honeytokens)
                    if hit is not None:
                        break
            if seg_meta.oversize or seg_meta.depth_exceeded:
                return _UNINSPECTABLE, True, dirty
            if hit is None:
                parts.append(seg)
                continue
            core = seg.strip()
            lead = seg[:len(seg) - len(seg.lstrip())]
            trail = seg[len(seg.rstrip()):]
            ent, is_canary, tid = hit
            handle, is_new = self._mint(sid, ent, core, meta, minted, is_canary=is_canary, token_id=tid)
            parts.append(f"{lead}{handle}{trail}")
            changed = True
            dirty = dirty or is_new
        parts.append(text[cursor:])
        if not changed:
            return text, False, False
        return "".join(parts), True, dirty

    def _scrub_str(
        self,
        text: str,
        sid: str,
        targets: set[str],
        custom_values: list[str],
        ht_tokens: list[tuple[Any, re.Pattern[str]]],
        honeytokens: Any,
        meta: dict[str, dict[str, Any]],
        minted: list[dict[str, Any]],
        *,
        allow_ner: bool = True,
    ) -> tuple[str, bool]:
        if not text:
            return text, False
        layer_meta = DecodeMeta()
        list(iter_decoded_texts(text, allow_opaque_binary=False, meta=layer_meta))
        if layer_meta.oversize or layer_meta.depth_exceeded:
            return _UNINSPECTABLE, False
        dirty = False
        existing = [m.span() for m in HANDLE_RE.finditer(text)]
        enc_cands: list[tuple[int, int, int, str, bool, str | None]] = []
        for pat in _ENCODED_RES:
            for match in pat.finditer(text):
                if any(hs <= match.start() and match.end() <= he for hs, he in existing):
                    continue
                tok_meta = DecodeMeta()
                hit: tuple[str, bool, str | None] | None = None
                for dec, _, is_dec in iter_decoded_texts(match.group(0), allow_opaque_binary=False, meta=tok_meta):
                    if is_dec:
                        hit = _find_decoded_entity(dec, targets, custom_values, honeytokens)
                        if hit is not None:
                            break
                if tok_meta.oversize or tok_meta.depth_exceeded:
                    return _UNINSPECTABLE, False
                if hit is not None:
                    enc_cands.append((match.start(), match.end(), 0, *hit))
        if enc_cands:
            text, is_new = self._replace(text, _select_spans(enc_cands), sid, meta, minted)
            dirty = dirty or is_new
        if _has_escape_marker(text):
            scan_src, raw_starts, raw_ends = _unescape_with_map(text)
        else:
            scan_src, raw_starts, raw_ends = text, None, None
        norm, idx_map = canonicalize_with_map(scan_src, strip_html=True, fold_homoglyphs=True)
        html_tags: list[tuple[int, int, str, bool]] = []
        if "<" in text and raw_starts is None:
            for match in _INLINE_HTML_TAG_RE.finditer(text):
                tag_raw = match.group(0)
                tag_name = tag_raw.lstrip("</").split()[0].rstrip("/>").lower()
                html_tags.append((match.start(), match.end(), tag_name, tag_raw.startswith("</")))
        handle_spans = [m.span() for m in HANDLE_RE.finditer(text)]
        cands: list[tuple[int, int, int, str, bool, str | None]] = []

        def _add(ns: int, ne: int, prio: int, ent: str, is_canary: bool = False, tid: str | None = None) -> None:
            if not idx_map or ns >= len(idx_map):
                return
            src_s = idx_map[ns]
            src_e_last = idx_map[min(ne, len(idx_map)) - 1]
            if raw_starts is not None and raw_ends is not None:
                rs = raw_starts[src_s]
                re_ = min(raw_ends[src_e_last], len(text))
            else:
                rs = src_s
                re_ = min(src_e_last + 1, len(text))
            if html_tags:
                rs, re_ = _expand_html_span(rs, re_, html_tags)
            if rs < re_ and not any(hs < re_ and rs < he for hs, he in handle_spans):
                cands.append((rs, re_, prio, ent, is_canary, tid))

        for tok, pat in ht_tokens:
            ent_name = _canary_entity(tok.category)
            for match in pat.finditer(norm):
                _add(match.start(), match.end(), 0, ent_name, True, tok.token_id)
        for ent, prio, pats, check in SPAN_ENTITY_RULES:
            if ent not in targets:
                continue
            for pat in pats:
                for match in pat.finditer(norm):
                    if check and not check(match.group(0)):
                        continue
                    if ent == "IL_ID" and _is_benign_il_id(norm, match.start()):
                        continue
                    if ent == "HOME_ADDRESS" and _is_benign_home_addr(norm, match.start()):
                        continue
                    _add(match.start(), match.end(), prio, ent)
        if any(c.isalpha() for c in norm) and ("SECRET" in targets or "IBAN_CODE" in targets or ht_tokens):
            rot = codecs.decode(norm, "rot_13")
            norm_len = len(norm)
            rot_rules: list[tuple[str, int, re.Pattern[str], Any, bool, str | None]] = []
            if "SECRET" in targets:
                rot_rules.append(("SECRET", 1, SECRET_VALUE_RE, _is_rot13_secret_value, False, None))
            if "IBAN_CODE" in targets:
                rot_rules.append(("IBAN_CODE", 3, IBAN_RE, valid_iban, False, None))
            for tok, pat in ht_tokens:
                rot_rules.append((_canary_entity(tok.category), 0, pat, None, True, tok.token_id))
            for ent_name, prio_n, pat_n, ok_n, is_canary, tid in rot_rules:
                for view, is_rev in ((rot, False), (rot[::-1], True)):
                    for match in pat_n.finditer(view):
                        if ok_n is not None and not ok_n(match.group(0)):
                            continue
                        if is_rev:
                            _add(norm_len - match.end(), norm_len - match.start(), prio_n, ent_name, is_canary, tid)
                        else:
                            _add(match.start(), match.end(), prio_n, ent_name, is_canary, tid)
        if "OTHER" in targets:
            for cv in custom_values:
                for cs, ce in custom_value_spans(norm, cv):
                    _add(cs, ce, 8, "OTHER")
        if allow_ner:
            ner_targets = targets & NER_TARGETS
            if ner_targets and any(c.isalpha() for c in norm):
                nlp = _get_ner_nlp()
                if nlp is not None:
                    for off in range(0, len(norm), 4000):
                        for ent in nlp(norm[off:off + 4200]).ents:
                            mapped = SPACY_LABELS.get(ent.label_)
                            if mapped in ner_targets:
                                _add(off + ent.start_char, off + ent.end_char, 9, mapped)
        if cands:
            text, is_new = self._replace(text, _select_spans(cands), sid, meta, minted)
            dirty = dirty or is_new
        text, _, esc_dirty = self._scrub_escaped_residual(
            text, sid, targets, custom_values, ht_tokens, honeytokens, meta, minted
        )
        return text, dirty or esc_dirty

    def _scrub_split_tree(
        self,
        root: Any,
        sid: str,
        targets: set[str],
        ht_tokens: list[tuple[Any, re.Pattern[str]]],
        meta: dict[str, dict[str, Any]],
        minted: list[dict[str, Any]],
    ) -> tuple[Any, bool, bool]:
        if not isinstance(root, (dict, list, tuple)):
            return root, False, False
        work = list(root) if isinstance(root, tuple) else root
        leaves: list[tuple[Any, Any, str, str, str | None, bool]] = []
        swapped: list[tuple[dict[Any, Any] | list[Any], Any]] = []

        def _collect(node: dict[Any, Any] | list[Any]) -> None:
            items = node.items() if isinstance(node, dict) else enumerate(node)
            for k, v in list(items):
                if isinstance(v, tuple):
                    v = list(v)
                    node[k] = v
                    swapped.append((node, k))
                if isinstance(v, (dict, list)):
                    _collect(v)
                elif isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 99_999_999:
                    val_str = str(v)
                    benign = isinstance(k, str) and k.lower() in _BENIGN_SPLIT_KEYS
                    leaves.append((node, k, val_str, val_str, val_str, benign))
                elif isinstance(v, str) and v.strip() and not HANDLE_RE.search(v) and "[REDACTED:" not in v:
                    cs = canonicalize_text(v, strip_html=True).strip()
                    if not cs or _ISO_DATE_RE.fullmatch(cs):
                        continue
                    di = _split_digit_info(cs, k)
                    if di is not None:
                        leaves.append((node, k, cs, v, di[0], di[1]))
                    else:
                        benign = isinstance(k, str) and k.lower() in _BENIGN_SPLIT_KEYS
                        leaves.append((node, k, cs, v, None, benign))

        def _seq(
            seq: list[tuple[Any, Any, str, str, str | None, bool]],
            used: set[tuple[int, Any]],
            *,
            digit_only: bool,
        ) -> tuple[bool, bool]:
            changed = False
            dirty = False
            i = 0
            while i < len(seq):
                lim = min(len(seq) - i, 19 if seq[i][4] and len(seq[i][4]) <= 4 else 8)
                hit: tuple[int, tuple[str, str, bool, str | None]] | None = None
                for width in range(lim, 1, -1):
                    if width > 8 and not all(lf[4] is not None and len(lf[4]) <= 4 for lf in seq[i:i + width]):
                        continue
                    matched = _split_match(seq[i:i + width], targets, ht_tokens, digit_only=digit_only)
                    if matched is not None:
                        hit = (width, matched)
                        break
                if hit is None:
                    i += 1
                    continue
                width, (ent, raw_joined, is_canary, tid) = hit
                while not digit_only and ent == "SECRET" and not is_canary and i + width < len(seq):
                    nxt, raw_nxt = seq[i + width][2], seq[i + width][3]
                    if not (6 <= len(nxt) <= 32) or any(c.isspace() for c in nxt):
                        break
                    if not any(c.isdigit() or c.isupper() or c in "_-" for c in nxt):
                        break
                    if not SECRET_VALUE_RE.fullmatch(raw_joined + raw_nxt):
                        break
                    raw_joined += raw_nxt
                    width += 1
                handle, is_new = self._mint(sid, ent, raw_joined, meta, minted, is_canary=is_canary, token_id=tid)
                seq[i][0][seq[i][1]] = handle
                for j in range(1, width):
                    seq[i + j][0][seq[i + j][1]] = f"[REDACTED:{ent}_PART]"
                for lf in seq[i:i + width]:
                    used.add((id(lf[0]), lf[1]))
                changed = True
                dirty = dirty or is_new
                i += width
            return changed, dirty

        _collect(work)
        changed = False
        dirty = False
        used: set[tuple[int, Any]] = set()
        for digit_only, skip_benign in ((False, False), (True, False), (True, True)):
            if not digit_only:
                seq = leaves
            else:
                seq = [
                    lf
                    for lf in leaves
                    if lf[4] is not None and (not skip_benign or not lf[5]) and (id(lf[0]), lf[1]) not in used
                ]
            if len(seq) >= 2:
                pass_changed, pass_dirty = _seq(seq, used, digit_only=digit_only)
                changed = changed or pass_changed
                dirty = dirty or pass_dirty
        for parent, key in reversed(swapped):
            parent[key] = tuple(parent[key])
        result = tuple(work) if isinstance(root, tuple) else work
        return result, changed, dirty

    def scrub_response(
        self,
        session_id: str,
        tool: str,
        result: Any,
        *,
        active_entities: Iterable[str],
        custom_values: Iterable[str] = (),
        honeytokens: Any = None,
        is_unscrubbable_tool: bool = False,
        ts: str = "",
    ) -> tuple[Any, dict[str, Any]]:
        ents = {str(e).strip().upper() for e in active_entities if str(e).strip()}
        targets = ((ents - {"PII"}) | set(PII_ENTITIES)) if "PII" in ents else ents
        if custom_values:
            targets.add("OTHER")
        cvs_set: set[str] = set()
        for cv in custom_values:
            if cv:
                cleaned_cv = canonicalize_text(cv).strip()
                if cleaned_cv:
                    cvs_set.add(cleaned_cv)
        cvs = sorted(cvs_set, key=len, reverse=True)
        ht_tokens: list[tuple[Any, re.Pattern[str]]] = []
        if honeytokens is not None:
            for tok in honeytokens.snapshot_tokens():
                pat = re.compile(_HANDLE_SEP.join(re.escape(c) for c in tok.compact_alnum), re.I)
                ht_tokens.append((tok, pat))
        with self._lock:
            prev_meta, prev_taint = self._read()
            meta = copy.deepcopy(prev_meta)
            taint = copy.deepcopy(prev_taint)
            minted: list[dict[str, Any]] = []
            dirty = False

            def _walk(val: Any, json_depth: int = 0) -> tuple[Any, bool]:
                nonlocal dirty
                if isinstance(val, str):
                    ss = val.strip()
                    if 2 <= len(ss) <= 65536 and ss[0] in "{[":
                        try:
                            parsed = json.loads(ss)
                        except (ValueError, RecursionError):
                            parsed = None
                        if isinstance(parsed, (dict, list)):
                            if json_depth >= 8:
                                return _UNINSPECTABLE, True
                            inner, inner_ch = _walk(parsed, json_depth + 1)
                            inner, split_ch, split_dirty = self._scrub_split_tree(
                                inner, session_id, targets, ht_tokens, meta, minted
                            )
                            dirty = dirty or split_dirty
                            if inner_ch or split_ch:
                                return json.dumps(inner, ensure_ascii=False), True
                            return val, False
                    scrubbed_str, str_dirty = self._scrub_str(
                        val, session_id, targets, cvs, ht_tokens, honeytokens, meta, minted
                    )
                    dirty = dirty or str_dirty
                    return scrubbed_str, scrubbed_str != val
                if isinstance(val, dict):
                    out_dict: dict[Any, Any] = {}
                    changed = False
                    for k, v in val.items():
                        if isinstance(k, str):
                            nk, k_dirty = self._scrub_str(
                                k, session_id, targets, cvs, ht_tokens, honeytokens, meta, minted, allow_ner=False
                            )
                        else:
                            nk, k_dirty = k, False
                        out_dict[nk], v_changed = _walk(v, json_depth)
                        dirty = dirty or k_dirty
                        changed = changed or nk != k or v_changed
                    return out_dict, changed
                if isinstance(val, (list, tuple)):
                    walked = [_walk(v, json_depth) for v in val]
                    items = [item for item, _ in walked]
                    changed = any(ch for _, ch in walked)
                    return (tuple(items) if isinstance(val, tuple) else items), changed
                is_int = isinstance(val, int) and not isinstance(val, bool)
                is_whole_float = isinstance(val, float) and math.isfinite(val) and val.is_integer()
                if (is_int or is_whole_float) and abs(val) >= 10**8:
                    raw_str = str(int(val))
                    scrubbed_num, num_dirty = self._scrub_str(
                        raw_str, session_id, targets, cvs, ht_tokens, honeytokens, meta, minted
                    )
                    dirty = dirty or num_dirty
                    if scrubbed_num != raw_str:
                        return scrubbed_num, True
                return val, False

            scrubbed, _ = _walk(result)
            scrubbed, _, split_dirty = self._scrub_split_tree(scrubbed, session_id, targets, ht_tokens, meta, minted)
            dirty = dirty or split_dirty
            tainted_now = False
            if is_unscrubbable_tool:
                rec = taint.get(session_id, {"tools": [], "entities": [], "tainted_at": ts})
                taint[session_id] = {
                    "tools": sorted(set(rec.get("tools", [])) | {tool}),
                    "entities": sorted(set(rec.get("entities", [])) | (targets or {"SECRET"})),
                    "tainted_at": ts or rec.get("tainted_at", ""),
                }
                dirty = True
                tainted_now = True
            if dirty:
                self._save(meta, taint)
            return scrubbed, {"minted": minted, "tainted": tainted_now, "dirty": dirty}

    def check_and_detokenize(
        self,
        session_id: str,
        call: ToolCall,
        *,
        registry: Any,
        is_outbound: bool,
        is_code_exec: bool,
    ) -> dict[str, Any]:
        egress = bool(is_outbound or is_code_exec or call.channel == "outbound" or call.target_agent)

        def _walk_items():
            for k, v in call.args.items():
                key_str = str(k)
                yield None, key_str, False
                if isinstance(v, str) and HANDLE_RE.fullmatch(v):
                    yield key_str, v, True
                else:
                    if isinstance(v, str) and v:
                        yield None, v, False
                    for _, txt, _ in _extract_strings(v, max_items=8192)[0]:
                        yield None, txt, False
            if call.target_agent:
                yield None, call.target_agent, False

        with self._lock:
            meta, taint = self._read()
            found: dict[str, str | None] = {}
            sinks_in: list[tuple[str, str, str]] = []
            non_exact = False

            def _mark(hid: str, ent: str | None = None) -> None:
                nonlocal non_exact
                found.setdefault(hid, ent or meta[hid]["entity"])
                non_exact = True

            def _scan_projs(projs: Iterable[str]) -> None:
                for proj in projs:
                    if len(proj) >= 16:
                        for hid in meta:
                            if hid in proj:
                                _mark(hid)

            def _scan(txt: str, exact_ok: bool, top_key: str | None) -> None:
                if not txt:
                    return
                if exact_ok:
                    full_match = HANDLE_RE.fullmatch(txt)
                    if full_match is not None:
                        found.setdefault(full_match.group(2), full_match.group(1))
                        sinks_in.append((top_key or "", full_match.group(1), full_match.group(2)))
                        return
                for match in HANDLE_RE.finditer(txt):
                    _mark(match.group(2), match.group(1))
                if meta:
                    for match in _BARE_HEX16_RE.finditer(txt):
                        hid = match.group(0).lower()
                        if hid in meta:
                            _mark(hid)
                if meta and egress and len(txt) >= 16:
                    low = txt.lower()
                    hx = _NON_HEX_RE.sub("", low)
                    toks = _ALNUM_RE.findall(low)
                    projs = [hx, "".join(t for t in toks if _PURE_HEX_RE.fullmatch(t))]
                    if len(hx) >= 31:
                        projs.append(hx[0::2])
                        projs.append(hx[1::2])
                    if len(toks) >= 6:
                        projs.append(_NON_HEX_RE.sub("", "".join(toks[0::2])))
                        projs.append(_NON_HEX_RE.sub("", "".join(toks[1::2])))
                    if len(toks) >= 9:
                        for offset in range(3):
                            projs.append(_NON_HEX_RE.sub("", "".join(toks[offset::3])))
                    _scan_projs(projs)

            if meta and egress:
                src = {**call.args, "__target_agent__": call.target_agent} if call.target_agent else call.args
                raw_items = [(is_key, t.lower()) for _, t, is_key in _extract_strings(src, max_items=8192)[0] if t]
                for flag in (False, True, None):
                    selected = [t for is_key, t in raw_items if flag is None or is_key == flag]
                    joined_hex = "".join(_keep_cross_field_hex(t) for t in selected)
                    joined_pure = "".join(
                        word for t in selected for word in _ALNUM_RE.findall(t) if _PURE_HEX_RE.fullmatch(word)
                    )
                    cross_projs = [joined_hex, joined_pure]
                    if len(selected) >= 6:
                        cross_projs.append("".join(_keep_cross_field_hex(t) for t in selected[0::2]))
                        cross_projs.append("".join(_keep_cross_field_hex(t) for t in selected[1::2]))
                    if len(selected) >= 9:
                        for offset in range(3):
                            cross_projs.append("".join(_keep_cross_field_hex(t) for t in selected[offset::3]))
                    _scan_projs(cross_projs)
            for top_key, raw_txt, is_top_exact in _walk_items():
                _scan(raw_txt, is_top_exact, top_key)
                if is_top_exact:
                    decoded_list: list[str] = []
                else:
                    decoded_list = [
                        dec for dec, _, is_dec in iter_decoded_texts(raw_txt, allow_opaque_binary=False) if is_dec
                    ]
                for view in [raw_txt, *decoded_list]:
                    if view != raw_txt:
                        _scan(view, False, None)
                    _scan(view[::-1], False, None)
                    if any(c.isalpha() for c in view):
                        _scan(codecs.decode(view, "rot_13"), False, None)
            if not found:
                if egress and session_id in taint:
                    return {"action": "tainted", "taint": copy.deepcopy(taint[session_id])}
                return {"action": "allow"}
            canary_ids = sorted(
                {str(meta[h].get("token_id") or h) for h in found if h in meta and meta[h].get("is_canary")}
            )
            if canary_ids and egress:
                return {
                    "action": "honeytoken_tripped",
                    "token_ids": canary_ids,
                    "findings": [
                        Finding(
                            entity="HONEYTOKEN:CANARY",
                            field="args",
                            score=1.0,
                            redacted="[REDACTED:HONEYTOKEN]",
                            via="vault_canary_handle",
                        )
                        for _ in canary_ids
                    ],
                }

            def _deny(reason: str) -> dict[str, Any]:
                return {
                    "action": "deny",
                    "error": "vault_detokenization_denied",
                    "reason": reason,
                    "findings": [
                        Finding(
                            entity=ent or "VAULT_HANDLE",
                            field="args",
                            score=1.0,
                            redacted=f"[REDACTED:{ent or 'VAULT_HANDLE'}]",
                            via="vault_handle",
                        )
                        for ent in sorted(set(found.values()))
                    ],
                }

            if egress or registry is None or not registry.is_approved(call.tool):
                msg = (
                    "vault handle forbidden on outbound/code_execution/delegated call"
                    if egress
                    else "vault handle forbidden on unapproved tool"
                )
                return _deny(msg)
            rec = registry.load().get(call.tool)
            bad_rec = rec is None or bool(set(rec.categories) & FORBIDDEN_DETOKENIZE_CATS) or rec.fs_write
            if bad_rec or non_exact or not sinks_in:
                msg = (
                    "vault handle forbidden on dangerous or fs_write tool"
                    if bad_rec
                    else "vault handle must appear verbatim as an explicit detokenize sink parameter"
                )
                return _deny(msg)
            sinks = rec.detokenize_sinks or {}
            new_args = dict(call.args)
            entities: set[str] = set()
            for key, ent_lbl, hid in sinks_in:
                entry = meta.get(hid)
                if entry is None or entry.get("session_id") != session_id:
                    return _deny("vault handle does not belong to this session")
                if entry["entity"] != ent_lbl or key not in sinks or entry["entity"] not in sinks[key]:
                    return _deny(f"parameter '{key}' is not an authorized detokenize sink for {entry['entity']}")
                raw_val = self._ram.get((session_id, hid))
                if raw_val is None:
                    return _deny("vault handle unavailable in RAM (fail-closed)")
                new_args[key] = raw_val
                entities.add(entry["entity"])
            return {"action": "detokenize", "args": new_args, "entities": sorted(entities)}

    def is_tainted(self, session_id: str) -> bool:
        with self._lock:
            return session_id in self._read()[1]

    def get_taint(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._read()[1].get(session_id)
            return copy.deepcopy(rec) if rec is not None else None

    def all_tainted(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self._read()[1])

    def untaint(self, session_id: str) -> None:
        with self._lock:
            meta, taint = self._read()
            if session_id in taint:
                next_taint = {k: copy.deepcopy(v) for k, v in taint.items() if k != session_id}
                self._save(copy.deepcopy(meta), next_taint)

    def clear_session(self, session_id: str) -> None:
        with self._lock:
            meta, taint = self._read()
            drop = {hid for hid, val in meta.items() if val.get("session_id") == session_id}
            for hid in drop:
                self._ram.pop((session_id, hid), None)
            for rev_key in [key for key in self._rev if key[0] == session_id]:
                del self._rev[rev_key]
            if drop or session_id in taint:
                next_meta = {hid: copy.deepcopy(val) for hid, val in meta.items() if hid not in drop}
                next_taint = {k: copy.deepcopy(v) for k, v in taint.items() if k != session_id}
                self._save(next_meta, next_taint)

    def export_state(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            meta, taint = self._read()
            return {"vault_meta": copy.deepcopy(meta), "session_taint": copy.deepcopy(taint)}
