"""Handle-isolated response vaulting and data-driven dynamic session taint (raw secrets strictly in RAM)."""
from __future__ import annotations

import copy
import hashlib
import hmac
import json
import math
import re
import secrets
import threading
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from enforcer.detectors import (
    A85_ADOBE_RE, B32_TOKEN_RE, B64_TOKEN_RE, B64_WRAPPED_RE, B85_TOKEN_RE,
    HEX_PAIRS_RE, HEX_TOKEN_RE, HTML_NUM_ENT_RE, IBAN_RE, NER_TARGETS, PII_ENTITIES,
    REV_B64_TOKEN_RE, SECRET_VALUE_RE, SPACY_LABELS, SPAN_ENTITY_RULES, UNICODE_ESC_RE, URL_PCT_RE,
    DecodeMeta, _AWS_SECRET_KEY_RE, _INLINE_HTML_TAG_RE, _ROT13_TRANS, _extract_strings,
    _is_benign_rot13_sk_slug, _is_secret_value, _rule_hits_text, _rule_match_spans,
    canonicalize_text, canonicalize_with_map, custom_value_spans, get_en_ner,
    iter_decoded_texts, load_tables, valid_card_number, valid_iban, valid_il_id,
)
from enforcer.registry import FORBIDDEN_DETOKENIZE_CATS
from enforcer.types import Finding, ToolCall

if TYPE_CHECKING:
    from enforcer.store import RuntimeStateStore

_VLT_TABLES = load_tables("vault")
HANDLE_RE = re.compile(r"<<REF:([A-Z_]+):([0-9a-f]{16})>>")
_UNINSPECTABLE = "[REDACTED:UNINSPECTABLE_PAYLOAD]"
_HT_TRUNCATED = "HT-TRUNCATED"
_CANARY_MAP = _VLT_TABLES["canary_map"]
_BENIGN_SPLIT_KEYS = frozenset(_VLT_TABLES["benign_split_keys"])
_URL_ENC_SPAN_RE = re.compile(r"[^\s\"'<>]*%[0-9A-Fa-f]{2}[^\s\"'<>]*")
_UNICODE_ESC_SPAN_RE = re.compile(r"[^\s\"'<>]*(?:\\u[0-9a-fA-F]{4}|\\x[0-9a-fA-F]{2}|\\[0-3][0-7]{2})[^\s\"'<>]*")
_HTML_ENT_SPAN_RE = re.compile(r"[^\s\"'<>]*&#(?:\d{2,7}|[xX][0-9a-fA-F]{2,6});[^\s\"'<>]*")
_ENCODED_RES = (
    A85_ADOBE_RE, _HTML_ENT_SPAN_RE, _UNICODE_ESC_SPAN_RE, _URL_ENC_SPAN_RE,
    REV_B64_TOKEN_RE, B64_TOKEN_RE, B64_WRAPPED_RE, HEX_TOKEN_RE, HEX_PAIRS_RE, B32_TOKEN_RE, B85_TOKEN_RE,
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


@dataclass(slots=True)
class _ScrubCtx:
    sid: str
    targets: set[str]
    cvs: list[str]
    ht_tokens: list[tuple[Any, re.Pattern[str]]]
    honeytokens: Any
    meta: dict[str, dict[str, Any]]
    minted: list[dict[str, Any]]


@dataclass(slots=True)
class _HandleCtx:
    egress: bool
    meta: dict[str, dict[str, Any]]
    found: dict[str, str | None] = field(default_factory=dict)
    sinks_in: list[tuple[str, str, str]] = field(default_factory=list)
    non_exact: bool = False

    def mark(self, hid: str, ent: str | None = None) -> None:
        self.found.setdefault(hid, ent or self.meta[hid]["entity"])
        self.non_exact = True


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
    return re.sub(r"[^\d+]", "", cleaned) if entity == "PHONE_NUMBER" else cleaned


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
                rs, changed = s, True
            elif is_close and s == re_ and (name, False) in inside:
                re_, changed = e, True
    return rs, re_


def _extract_html_tags(text: str) -> list[tuple[int, int, str, bool]]:
    if "<" not in text:
        return []
    return [
        (m.start(), m.end(), m.group(0).lstrip("</").split()[0].rstrip("/>").lower(), m.group(0).startswith("</"))
        for m in _INLINE_HTML_TAG_RE.finditer(text)
    ]


def _has_escape_marker(text: str) -> bool:
    return bool(UNICODE_ESC_RE.search(text) or HTML_NUM_ENT_RE.search(text) or URL_PCT_RE.search(text))


def _emit_raw_slice(text: str, start: int, end: int, out: list[str], rs: list[int], re_: list[int]) -> None:
    for idx in range(start, end):
        out.append(text[idx])
        rs.append(idx)
        re_.append(idx + 1)


def _unescape_with_map(text: str) -> tuple[str, list[int], list[int]]:
    out: list[str] = []
    raw_starts: list[int] = []
    raw_ends: list[int] = []
    pos = 0
    for match in _SINGLE_ESC_RE.finditer(text):
        start, end = match.span()
        _emit_raw_slice(text, pos, start, out, raw_starts, raw_ends)
        hex_code = match.group(1) or match.group(2) or match.group(5) or match.group(6)
        if hex_code is not None:
            code = int(hex_code, 16)
        else:
            code = int(match.group(4), 10) if match.group(4) is not None else int(match.group(3), 8)
        if 0 <= code <= 0x10FFFF and not (0xD800 <= code <= 0xDFFF):
            out.append(chr(code))
            raw_starts.append(start)
            raw_ends.append(end)
        else:
            _emit_raw_slice(text, start, end, out, raw_starts, raw_ends)
        pos = end
    _emit_raw_slice(text, pos, len(text), out, raw_starts, raw_ends)
    return "".join(out), raw_starts, raw_ends


def _is_rot13_secret_value(text: str) -> bool:
    return _is_secret_value(text) and not _is_benign_rot13_sk_slug(text)


def _find_decoded_entity(text: str, ctx: _ScrubCtx) -> tuple[str, bool, str | None] | None:
    if ctx.honeytokens is not None:
        ht = ctx.honeytokens.scan({"text": text})
        if ht and ht[0]["token_id"] != _HT_TRUNCATED:
            return _canary_entity(ht[0]["category"]), True, ht[0]["token_id"]
    for ent, _, pats, check in SPAN_ENTITY_RULES:
        if ent in ctx.targets and _rule_hits_text(text, ent, pats, check):
            return ent, False, None
    if "OTHER" in ctx.targets and any(custom_value_spans(text, cv) for cv in ctx.cvs):
        return "OTHER", False, None
    return None


def _first_decoded_hit(text: str, ctx: _ScrubCtx) -> tuple[tuple[str, bool, str | None] | None, bool]:
    meta = DecodeMeta()
    hit: tuple[str, bool, str | None] | None = None
    for dec, _, is_dec in iter_decoded_texts(text, allow_opaque_binary=False, meta=meta):
        if is_dec:
            hit = _find_decoded_entity(dec, ctx)
            if hit is not None:
                break
    return hit, (meta.oversize or meta.depth_exceeded)


def _split_digit_info(cs: str, key: Any) -> tuple[str, bool] | None:
    if len(cs) > 32:
        return None
    match = _SPLIT_KV_DIGIT_RE.fullmatch(cs)
    body = match.group(2).strip() if match is not None else ""
    if not body or _ISO_DATE_RE.fullmatch(body):
        return None
    digits = re.sub(r"\D", "", body)
    if not (0 < len(digits) <= 16):
        return None
    prefix = (match.group(1) or "").lower()
    return digits, (isinstance(key, str) and key.lower() in _BENIGN_SPLIT_KEYS) or prefix in _BENIGN_SPLIT_KEYS


def _matches_cross_boundary(joined: str, first_end: int, last_start: int, pat: re.Pattern[str], check: Any = None):
    return any(
        m.start() < first_end and m.end() > last_start and (check is None or check(m.group(0)))
        for m in pat.finditer(joined)
    )


def _match_digit_split(chunk: list[tuple[Any, Any, str, str, str | None, bool]], ctx: _ScrubCtx, digit_only: bool):
    if not all(lf[4] is not None for lf in chunk) or sum(not lf[5] for lf in chunk) < 2:
        return None
    d_parts = [lf[4] for lf in chunk if lf[4] is not None]
    jd = "".join(d_parts)
    for tok, _ in ctx.ht_tokens:
        if tok.digits_only and tok.digits_only == jd:
            return _canary_entity(tok.category), jd, True, tok.token_id
    if sum(len(p) >= 3 for p in d_parts) < 2 and not (len(d_parts) >= 9 and all(len(p) == 1 for p in d_parts)):
        return None
    if "CREDIT_CARD" in ctx.targets and 13 <= len(jd) <= 19 and valid_card_number(jd):
        return "CREDIT_CARD", jd, False, None
    if not digit_only and "IL_ID" in ctx.targets and len(jd) == 9 and valid_il_id(jd):
        return "IL_ID", jd, False, None
    return None


def _match_text_split(chunk: list[tuple[Any, Any, str, str, str | None, bool]], ctx: _ScrubCtx, raw_joined: str):
    cs_list = [lf[2] for lf in chunk]
    if not cs_list or not all(0 < len(c) <= 32 and not any(ch.isspace() for ch in c) for c in cs_list):
        return None
    joined = "".join(cs_list)
    first_end, last_start = len(cs_list[0]), len(joined) - len(cs_list[-1])
    rules: list[tuple[str, re.Pattern[str], Any, bool, str | None]] = [
        (_canary_entity(tok.category), pat, None, True, tok.token_id) for tok, pat in ctx.ht_tokens
    ]
    if "SECRET" in ctx.targets:
        rules.append(("SECRET", SECRET_VALUE_RE, None, False, None))
        rules.append(("SECRET", _AWS_SECRET_KEY_RE, None, False, None))
    if "IBAN_CODE" in ctx.targets:
        rules.append(("IBAN_CODE", IBAN_RE, valid_iban, False, None))
    for ent, pat, check, is_canary, tid in rules:
        if _matches_cross_boundary(joined, first_end, last_start, pat, check):
            return ent, raw_joined, is_canary, tid
    return None


def _split_match(chunk: list[tuple[Any, Any, str, str, str | None, bool]], ctx: _ScrubCtx, *, digit_only: bool = False):
    hit = _match_digit_split(chunk, ctx, digit_only)
    return hit if (hit is not None or digit_only) else _match_text_split(chunk, ctx, "".join(lf[3] for lf in chunk))


def _keep_cross_field_hex(text: str) -> str:
    hx = _NON_HEX_RE.sub("", text)
    if not hx or len(hx) <= 64 or (len(text) <= 512 and _HEX4_RE.search(text)):
        return hx
    return hx[:32] + hx[-32:]


def _collect_stride_projs(items: list[str], fn: Any) -> list[str]:
    out: list[str] = []
    if len(items) >= 6:
        out.extend(fn(items[o::2]) for o in range(2))
    if len(items) >= 9:
        out.extend(fn(items[o::3]) for o in range(3))
    return out


def _join_hex(seq: list[str]) -> str:
    return _NON_HEX_RE.sub("", "".join(seq))


def _join_kept_hex(seq: list[str]) -> str:
    return "".join(_keep_cross_field_hex(t) for t in seq)


def _join_pure_hex(texts: list[str]) -> str:
    return "".join(w for t in texts for w in _ALNUM_RE.findall(t) if _PURE_HEX_RE.fullmatch(w))


def _iter_call_scan_items(call: ToolCall) -> Iterator[tuple[str | None, str, bool]]:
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


def _collect_split_leaves(node: dict[Any, Any] | list[Any], leaves: list[Any], swapped: list[Any]) -> None:
    for k, v in list(node.items() if isinstance(node, dict) else enumerate(node)):
        if isinstance(v, tuple):
            v = list(v)
            node[k] = v
            swapped.append((node, k))
        if isinstance(v, (dict, list)):
            _collect_split_leaves(v, leaves, swapped)
        elif isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 99_999_999:
            val_str = str(v)
            leaves.append((node, k, val_str, val_str, val_str, isinstance(k, str) and k.lower() in _BENIGN_SPLIT_KEYS))
        elif isinstance(v, str) and v.strip() and not HANDLE_RE.search(v) and "[REDACTED:" not in v:
            cs = canonicalize_text(v, strip_html=True).strip()
            if not cs or _ISO_DATE_RE.fullmatch(cs):
                continue
            di = _split_digit_info(cs, k)
            benign = di[1] if di is not None else (isinstance(k, str) and k.lower() in _BENIGN_SPLIT_KEYS)
            leaves.append((node, k, cs, v, di[0] if di is not None else None, benign))


def _extend_split_secret(seq: list[Any], i: int, width: int, raw_joined: str) -> tuple[int, str]:
    while i + width < len(seq):
        nxt, raw_nxt = seq[i + width][2], seq[i + width][3]
        if not (6 <= len(nxt) <= 32) or any(c.isspace() for c in nxt):
            break
        if not any(c.isdigit() or c.isupper() or c in "_-" for c in nxt):
            break
        if not SECRET_VALUE_RE.fullmatch(raw_joined + raw_nxt):
            break
        raw_joined += raw_nxt
        width += 1
    return width, raw_joined


def _find_encoded_cands(text: str, existing: list[tuple[int, int]], ctx: _ScrubCtx):
    enc_cands: list[tuple[int, int, int, str, bool, str | None]] = []
    for pat in _ENCODED_RES:
        for match in pat.finditer(text):
            if any(hs <= match.start() and match.end() <= he for hs, he in existing):
                continue
            hit, uninspectable = _first_decoded_hit(match.group(0), ctx)
            if uninspectable:
                return [], True
            if hit is not None:
                enc_cands.append((match.start(), match.end(), 0, *hit))
    return enc_cands, False


def _map_norm_span(
    ns: int, ne: int, idx_map: list[int], raw_starts: list[int] | None, raw_ends: list[int] | None,
    html_tags: list[tuple[int, int, str, bool]], handle_spans: list[tuple[int, int]], text_len: int,
) -> tuple[int, int] | None:
    if not idx_map or ns >= len(idx_map):
        return None
    src_s, src_e = idx_map[ns], idx_map[min(ne, len(idx_map)) - 1]
    if raw_starts is not None and raw_ends is not None:
        rs, re_ = raw_starts[src_s], min(raw_ends[src_e], text_len)
    else:
        rs, re_ = src_s, min(src_e + 1, text_len)
    if html_tags:
        rs, re_ = _expand_html_span(rs, re_, html_tags)
    if rs < re_ and not any(hs < re_ and rs < he for hs, he in handle_spans):
        return rs, re_
    return None


def _collect_rot_cands(norm: str, ctx: _ScrubCtx, add: Any) -> None:
    if not any(c.isalpha() for c in norm):
        return
    if not ("SECRET" in ctx.targets or "IBAN_CODE" in ctx.targets or ctx.ht_tokens):
        return
    rules: list[tuple[str, int, re.Pattern[str], Any, bool, str | None]] = []
    if "SECRET" in ctx.targets:
        rules.append(("SECRET", 1, SECRET_VALUE_RE, _is_rot13_secret_value, False, None))
    if "IBAN_CODE" in ctx.targets:
        rules.append(("IBAN_CODE", 3, IBAN_RE, valid_iban, False, None))
    rules.extend((_canary_entity(tok.category), 0, pat, None, True, tok.token_id) for tok, pat in ctx.ht_tokens)
    rot, norm_len = norm.translate(_ROT13_TRANS), len(norm)
    for ent_name, prio_n, pat_n, ok_n, is_canary, tid in rules:
        for view, is_rev in ((rot, False), (rot[::-1], True)):
            for match in pat_n.finditer(view):
                if ok_n is None or ok_n(match.group(0)):
                    s, e = (norm_len - match.end(), norm_len - match.start()) if is_rev else match.span()
                    add(s, e, prio_n, ent_name, is_canary, tid)


def _collect_ner_cands(norm: str, targets: set[str], add: Any) -> None:
    ner_targets = targets & NER_TARGETS
    if not ner_targets or not any(c.isalpha() for c in norm):
        return
    nlp = _get_ner_nlp()
    if nlp is None:
        return
    for off in range(0, len(norm), 4000):
        for ent in nlp(norm[off:off + 4200]).ents:
            mapped = SPACY_LABELS.get(ent.label_)
            if mapped in ner_targets:
                add(off + ent.start_char, off + ent.end_char, 9, mapped)


def _collect_norm_cands(norm: str, ctx: _ScrubCtx, allow_ner: bool, add: Any) -> None:
    for tok, pat in ctx.ht_tokens:
        ent_name = _canary_entity(tok.category)
        for match in pat.finditer(norm):
            add(match.start(), match.end(), 0, ent_name, True, tok.token_id)
    for ent, prio, pats, check in SPAN_ENTITY_RULES:
        if ent in ctx.targets:
            for start, end in _rule_match_spans(norm, ent, pats, check):
                add(start, end, prio, ent)
    _collect_rot_cands(norm, ctx, add)
    if "OTHER" in ctx.targets:
        for cv in ctx.cvs:
            for cs, ce in custom_value_spans(norm, cv):
                add(cs, ce, 8, "OTHER")
    if allow_ner:
        _collect_ner_cands(norm, ctx.targets, add)


def _prepare_scrub_inputs(active_entities: Iterable[str], custom_values: Iterable[str], honeytokens: Any):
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
    ht_tokens = (
        [
            (tok, re.compile(_HANDLE_SEP.join(re.escape(c) for c in tok.compact_alnum), re.IGNORECASE))
            for tok in honeytokens.snapshot_tokens()
        ]
        if honeytokens is not None else []
    )
    return targets, sorted(cvs_set, key=len, reverse=True), ht_tokens


def _canary_trip(canary_ids: list[str]) -> dict[str, Any]:
    return {
        "action": "honeytoken_tripped",
        "token_ids": canary_ids,
        "findings": [
            Finding(
                entity="HONEYTOKEN:CANARY", field="args", score=1.0,
                redacted="[REDACTED:HONEYTOKEN]", via="vault_canary_handle",
            )
            for _ in canary_ids
        ],
    }


def _deny_detokenize(found: dict[str, str | None], reason: str) -> dict[str, Any]:
    return {
        "action": "deny",
        "error": "vault_detokenization_denied",
        "reason": reason,
        "findings": [
            Finding(
                entity=ent or "VAULT_HANDLE", field="args", score=1.0,
                redacted=f"[REDACTED:{ent or 'VAULT_HANDLE'}]", via="vault_handle",
            )
            for ent in sorted(set(found.values()))
        ],
    }


class DataVault:
    """Handle-isolated response vault (raw secrets strictly in RAM) + data-driven dynamic session taint."""

    def __init__(self, runtime_store: RuntimeStateStore | None = None, *, hmac_key: bytes | None = None) -> None:
        self._store = runtime_store
        self._lock = threading.RLock()
        fallback_key = runtime_store.hmac_key if runtime_store is not None else secrets.token_bytes(32)
        key = hmac_key if hmac_key is not None else fallback_key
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
            self._meta, self._taint = meta, taint
            return
        st = self._store.load()
        st["vault_meta"], st["session_taint"] = meta, taint
        self._store.save(st)

    def _mint(self, ctx: _ScrubCtx, ent: str, raw: str, *, is_canary: bool = False, token_id: str | None = None):
        canon = _canon_val(ent, raw)
        cached = self._rev.get((ctx.sid, ent, canon))
        if cached is not None and cached in ctx.meta:
            return f"<<REF:{ent}:{cached}>>", False
        hid = secrets.token_hex(8)
        while hid in ctx.meta:
            hid = secrets.token_hex(8)
        self._ram[(ctx.sid, hid)] = raw
        self._rev[(ctx.sid, ent, canon)] = hid
        ctx.meta[hid] = {
            "session_id": ctx.sid, "entity": ent, "is_canary": bool(is_canary), "token_id": token_id,
            "value_hmac": hmac.new(self._meta_key, canon.encode("utf-8"), hashlib.sha256).hexdigest(),
        }
        handle = f"<<REF:{ent}:{hid}>>"
        ctx.minted.append(
            {"handle": handle, "handle_id": hid, "entity": ent, "is_canary": bool(is_canary), "token_id": token_id}
        )
        return handle, True

    def _replace(self, text: str, chosen: list[Any], ctx: _ScrubCtx) -> tuple[str, bool]:
        parts: list[str] = []
        cur = 0
        dirty = False
        for start, end, ent, is_canary, tid in chosen:
            handle, is_new = self._mint(ctx, ent, text[start:end], is_canary=is_canary, token_id=tid)
            dirty = dirty or is_new
            parts.extend((text[cur:start], handle))
            cur = end
        parts.append(text[cur:])
        return "".join(parts), dirty

    def _scrub_esc_seg(self, seg: str, ctx: _ScrubCtx) -> tuple[str, bool, bool, bool]:
        if not _has_escape_marker(seg):
            return seg, False, False, False
        hit, uninspectable = _first_decoded_hit(seg, ctx)
        if uninspectable:
            return _UNINSPECTABLE, True, False, True
        if hit is None:
            return seg, False, False, False
        lead = seg[:len(seg) - len(seg.lstrip())]
        trail = seg[len(seg.rstrip()):]
        handle, is_new = self._mint(ctx, hit[0], seg.strip(), is_canary=hit[1], token_id=hit[2])
        return f"{lead}{handle}{trail}", True, is_new, False

    def _scrub_escaped_residual(self, text: str, ctx: _ScrubCtx) -> tuple[str, bool, bool]:
        if not _has_escape_marker(text):
            return text, False, False
        parts: list[str] = []
        cur = 0
        changed = dirty = False
        for match in HANDLE_RE.finditer(text):
            if match.start() > cur:
                rep, ch, is_new, abort = self._scrub_esc_seg(text[cur:match.start()], ctx)
                if abort:
                    return _UNINSPECTABLE, True, dirty
                parts.append(rep)
                changed = changed or ch
                dirty = dirty or is_new
            parts.append(match.group(0))
            cur = match.end()
        if cur < len(text):
            rep, ch, is_new, abort = self._scrub_esc_seg(text[cur:], ctx)
            if abort:
                return _UNINSPECTABLE, True, dirty
            parts.append(rep)
            changed = changed or ch
            dirty = dirty or is_new
        return ("".join(parts), True, dirty) if changed else (text, False, False)

    def _scrub_str(self, text: str, ctx: _ScrubCtx, *, allow_ner: bool = True) -> tuple[str, bool]:
        if not text:
            return text, False
        layer_meta = DecodeMeta()
        list(iter_decoded_texts(text, allow_opaque_binary=False, meta=layer_meta))
        if layer_meta.oversize or layer_meta.depth_exceeded:
            return _UNINSPECTABLE, False
        dirty = False
        enc_cands, uninspectable = _find_encoded_cands(text, [m.span() for m in HANDLE_RE.finditer(text)], ctx)
        if uninspectable:
            return _UNINSPECTABLE, False
        if enc_cands:
            text, is_new = self._replace(text, _select_spans(enc_cands), ctx)
            dirty = dirty or is_new
        scan_src, raw_starts, raw_ends = _unescape_with_map(text) if _has_escape_marker(text) else (text, None, None)
        norm, idx_map = canonicalize_with_map(scan_src, strip_html=True, fold_homoglyphs=True)
        html_tags = _extract_html_tags(text) if raw_starts is None else []
        handle_spans = [m.span() for m in HANDLE_RE.finditer(text)]
        cands: list[tuple[int, int, int, str, bool, str | None]] = []

        def _add(ns: int, ne: int, prio: int, ent: str, is_canary: bool = False, tid: str | None = None) -> None:
            mapped = _map_norm_span(ns, ne, idx_map, raw_starts, raw_ends, html_tags, handle_spans, len(text))
            if mapped is not None:
                cands.append((mapped[0], mapped[1], prio, ent, is_canary, tid))

        _collect_norm_cands(norm, ctx, allow_ner, _add)
        if cands:
            text, is_new = self._replace(text, _select_spans(cands), ctx)
            dirty = dirty or is_new
        text, _, esc_dirty = self._scrub_escaped_residual(text, ctx)
        return text, dirty or esc_dirty

    def _scrub_split_seq(self, seq: list[Any], used: set[tuple[int, Any]], ctx: _ScrubCtx, *, digit_only: bool):
        changed = dirty = False
        i = 0
        while i < len(seq):
            lim = min(len(seq) - i, 19 if seq[i][4] and len(seq[i][4]) <= 4 else 8)
            hit: tuple[int, tuple[str, str, bool, str | None]] | None = None
            for width in range(lim, 1, -1):
                if width > 8 and not all(lf[4] is not None and len(lf[4]) <= 4 for lf in seq[i:i + width]):
                    continue
                matched = _split_match(seq[i:i + width], ctx, digit_only=digit_only)
                if matched is not None:
                    hit = (width, matched)
                    break
            if hit is None:
                i += 1
                continue
            width, (ent, raw_joined, is_canary, tid) = hit
            if not digit_only and ent == "SECRET" and not is_canary:
                width, raw_joined = _extend_split_secret(seq, i, width, raw_joined)
            handle, is_new = self._mint(ctx, ent, raw_joined, is_canary=is_canary, token_id=tid)
            seq[i][0][seq[i][1]] = handle
            for j in range(1, width):
                seq[i + j][0][seq[i + j][1]] = f"[REDACTED:{ent}_PART]"
            used.update((id(lf[0]), lf[1]) for lf in seq[i:i + width])
            changed, dirty = True, dirty or is_new
            i += width
        return changed, dirty

    def _scrub_split_tree(self, root: Any, ctx: _ScrubCtx) -> tuple[Any, bool, bool]:
        if not isinstance(root, (dict, list, tuple)):
            return root, False, False
        work = list(root) if isinstance(root, tuple) else root
        leaves: list[Any] = []
        swapped: list[Any] = []
        _collect_split_leaves(work, leaves, swapped)
        changed = dirty = False
        used: set[tuple[int, Any]] = set()
        for digit_only, skip_benign in ((False, False), (True, False), (True, True)):
            seq = (
                [lf for lf in leaves if lf[4] and (not skip_benign or not lf[5]) and (id(lf[0]), lf[1]) not in used]
                if digit_only else leaves
            )
            if len(seq) >= 2:
                pass_ch, pass_dirty = self._scrub_split_seq(seq, used, ctx, digit_only=digit_only)
                changed, dirty = changed or pass_ch, dirty or pass_dirty
        for parent, key in reversed(swapped):
            parent[key] = tuple(parent[key])
        return (tuple(work) if isinstance(root, tuple) else work), changed, dirty

    def _scrub_json_str(self, val: str, ctx: _ScrubCtx, json_depth: int) -> tuple[str, bool, bool] | None:
        ss = val.strip()
        if not (2 <= len(ss) <= 65536 and ss[0] in "{["):
            return None
        try:
            parsed = json.loads(ss)
        except (ValueError, RecursionError):
            return None
        if not isinstance(parsed, (dict, list)):
            return None
        if json_depth >= 8:
            return _UNINSPECTABLE, True, False
        inner, inner_ch, inner_dirty = self._scrub_walk(parsed, ctx, json_depth + 1)
        inner, split_ch, split_dirty = self._scrub_split_tree(inner, ctx)
        dirty = inner_dirty or split_dirty
        return (json.dumps(inner, ensure_ascii=False), True, dirty) if (inner_ch or split_ch) else (val, False, dirty)

    def _scrub_walk(self, val: Any, ctx: _ScrubCtx, json_depth: int = 0) -> tuple[Any, bool, bool]:
        if isinstance(val, str):
            json_res = self._scrub_json_str(val, ctx, json_depth)
            if json_res is not None:
                return json_res
            out_s, str_dirty = self._scrub_str(val, ctx)
            return out_s, out_s != val, str_dirty
        if isinstance(val, dict):
            out_dict: dict[Any, Any] = {}
            changed = dirty = False
            for k, v in val.items():
                nk, k_dirty = self._scrub_str(k, ctx, allow_ner=False) if isinstance(k, str) else (k, False)
                out_dict[nk], v_ch, v_dirty = self._scrub_walk(v, ctx, json_depth)
                dirty = dirty or k_dirty or v_dirty
                changed = changed or nk != k or v_ch
            return out_dict, changed, dirty
        if isinstance(val, (list, tuple)):
            walked = [self._scrub_walk(v, ctx, json_depth) for v in val]
            items = [item for item, _, _ in walked]
            out_seq = tuple(items) if isinstance(val, tuple) else items
            return out_seq, any(c for _, c, _ in walked), any(d for _, _, d in walked)
        is_big_int = isinstance(val, int) and not isinstance(val, bool)
        is_big_float = isinstance(val, float) and math.isfinite(val) and val.is_integer()
        if (is_big_int or is_big_float) and abs(val) >= 10**8:
            raw_str = str(int(val))
            out_num, num_dirty = self._scrub_str(raw_str, ctx)
            return (out_num, True, num_dirty) if out_num != raw_str else (val, False, num_dirty)
        return val, False, False

    def scrub_response(
        self, session_id: str, tool: str, result: Any, *, active_entities: Iterable[str],
        custom_values: Iterable[str] = (), honeytokens: Any = None, is_unscrubbable_tool: bool = False, ts: str = "",
    ) -> tuple[Any, dict[str, Any]]:
        targets, cvs, ht_tokens = _prepare_scrub_inputs(active_entities, custom_values, honeytokens)
        with self._lock:
            prev_meta, prev_taint = self._read()
            meta, taint = copy.deepcopy(prev_meta), copy.deepcopy(prev_taint)
            ctx = _ScrubCtx(session_id, targets, cvs, ht_tokens, honeytokens, meta, [])
            scrubbed, _, walk_dirty = self._scrub_walk(result, ctx)
            scrubbed, _, split_dirty = self._scrub_split_tree(scrubbed, ctx)
            dirty = walk_dirty or split_dirty
            if is_unscrubbable_tool:
                rec = taint.get(session_id, {"tools": [], "entities": [], "tainted_at": ts})
                taint[session_id] = {
                    "tools": sorted(set(rec.get("tools", [])) | {tool}),
                    "entities": sorted(set(rec.get("entities", [])) | (targets or {"SECRET"})),
                    "tainted_at": ts or rec.get("tainted_at", ""),
                }
                dirty = True
            if dirty:
                self._save(meta, taint)
            return scrubbed, {"minted": ctx.minted, "tainted": is_unscrubbable_tool, "dirty": dirty}

    def _scan_projs(self, projs: Iterable[str], hctx: _HandleCtx) -> None:
        for proj in projs:
            if len(proj) >= 16:
                for hid in hctx.meta:
                    if hid in proj:
                        hctx.mark(hid)

    def _scan_handle_text(self, txt: str, exact_ok: bool, top_key: str | None, hctx: _HandleCtx) -> None:
        if not txt:
            return
        if exact_ok:
            full_match = HANDLE_RE.fullmatch(txt)
            if full_match is not None:
                hctx.found.setdefault(full_match.group(2), full_match.group(1))
                hctx.sinks_in.append((top_key or "", full_match.group(1), full_match.group(2)))
                return
        for match in HANDLE_RE.finditer(txt):
            hctx.mark(match.group(2), match.group(1))
        if hctx.meta:
            for match in _BARE_HEX16_RE.finditer(txt):
                hid = match.group(0).lower()
                if hid in hctx.meta:
                    hctx.mark(hid)
        if hctx.meta and hctx.egress and len(txt) >= 16:
            low = txt.lower()
            hx = _NON_HEX_RE.sub("", low)
            projs = [hx, _join_pure_hex([low])]
            if len(hx) >= 31:
                projs.extend((hx[0::2], hx[1::2]))
            projs.extend(_collect_stride_projs(_ALNUM_RE.findall(low), _join_hex))
            self._scan_projs(projs, hctx)

    def _scan_cross_field_handles(self, call: ToolCall, hctx: _HandleCtx) -> None:
        src = {**call.args, "__target_agent__": call.target_agent} if call.target_agent else call.args
        raw_items = [(is_key, t.lower()) for _, t, is_key in _extract_strings(src, max_items=8192)[0] if t]
        for flag in (False, True, None):
            selected = [t for is_key, t in raw_items if flag is None or is_key == flag]
            cross_projs = [_join_kept_hex(selected), _join_pure_hex(selected)]
            cross_projs.extend(_collect_stride_projs(selected, _join_kept_hex))
            self._scan_projs(cross_projs, hctx)

    def _resolve_detokenize(self, session_id: str, call: ToolCall, registry: Any, hctx: _HandleCtx) -> dict[str, Any]:
        if hctx.egress or registry is None or not registry.is_approved(call.tool):
            msg = (
                "vault handle forbidden on outbound/code_execution/delegated call"
                if hctx.egress else "vault handle forbidden on unapproved tool"
            )
            return _deny_detokenize(hctx.found, msg)
        rec = registry.load().get(call.tool)
        bad_rec = rec is None or bool(set(rec.categories) & FORBIDDEN_DETOKENIZE_CATS) or rec.fs_write
        if bad_rec or hctx.non_exact or not hctx.sinks_in:
            msg = (
                "vault handle forbidden on dangerous or fs_write tool"
                if bad_rec else "vault handle must appear verbatim as an explicit detokenize sink parameter"
            )
            return _deny_detokenize(hctx.found, msg)
        sinks = rec.detokenize_sinks or {}
        new_args = dict(call.args)
        entities: set[str] = set()
        for key, ent_lbl, hid in hctx.sinks_in:
            entry = hctx.meta.get(hid)
            if entry is None or entry.get("session_id") != session_id:
                return _deny_detokenize(hctx.found, "vault handle does not belong to this session")
            if entry["entity"] != ent_lbl or key not in sinks or entry["entity"] not in sinks[key]:
                msg = f"parameter '{key}' is not an authorized detokenize sink for {entry['entity']}"
                return _deny_detokenize(hctx.found, msg)
            raw_val = self._ram.get((session_id, hid))
            if raw_val is None:
                return _deny_detokenize(hctx.found, "vault handle unavailable in RAM (fail-closed)")
            new_args[key] = raw_val
            entities.add(entry["entity"])
        return {"action": "detokenize", "args": new_args, "entities": sorted(entities)}

    def check_and_detokenize(
        self, session_id: str, call: ToolCall, *, registry: Any, is_outbound: bool, is_code_exec: bool
    ) -> dict[str, Any]:
        egress = bool(is_outbound or is_code_exec or call.channel == "outbound" or call.target_agent)
        with self._lock:
            meta, taint = self._read()
            hctx = _HandleCtx(egress, meta)
            if meta and egress:
                self._scan_cross_field_handles(call, hctx)
            for top_key, raw_txt, is_top_exact in _iter_call_scan_items(call):
                self._scan_handle_text(raw_txt, is_top_exact, top_key, hctx)
                if is_top_exact:
                    continue
                decoded_list = [
                    dec for dec, _, is_dec in iter_decoded_texts(raw_txt, allow_opaque_binary=False) if is_dec
                ]
                for view in [raw_txt, *decoded_list]:
                    if view != raw_txt:
                        self._scan_handle_text(view, False, None, hctx)
                    self._scan_handle_text(view[::-1], False, None, hctx)
                    if any(c.isalpha() for c in view):
                        self._scan_handle_text(view.translate(_ROT13_TRANS), False, None, hctx)
            if not hctx.found:
                if egress and session_id in taint:
                    return {"action": "tainted", "taint": copy.deepcopy(taint[session_id])}
                return {"action": "allow"}
            canary_ids = sorted(
                {str(meta[h].get("token_id") or h) for h in hctx.found if h in meta and meta[h].get("is_canary")}
            )
            return _canary_trip(canary_ids) if (canary_ids and egress) else self._resolve_detokenize(
                session_id, call, registry, hctx
            )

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
                self._save(copy.deepcopy(meta), {k: copy.deepcopy(v) for k, v in taint.items() if k != session_id})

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
