"""Handle-isolated response vaulting and data-driven dynamic session taint.

Raw secret/PII values live strictly in RAM (`self._ram`); only handle metadata (`vault_meta`)
and `session_taint` persist in `RuntimeStateStore`.
"""
from __future__ import annotations

import codecs, copy, hashlib, json
import math, re, secrets, threading
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

from enforcer.detectors import (
    A85_ADOBE_RE, B32_TOKEN_RE, B64_TOKEN_RE, B64_WRAPPED_RE, B85_TOKEN_RE, HEX_PAIRS_RE, HEX_TOKEN_RE, IBAN_RE,
    NER_TARGETS, PII_ENTITIES, REV_B64_TOKEN_RE, SECRET_VALUE_RE, SPACY_LABELS, SPAN_ENTITY_RULES, UNICODE_ESC_RE,
    DecodeMeta, _AWS_SECRET_KEY_RE, _INLINE_HTML_TAG_RE, _extract_strings, _is_benign_home_addr, _is_benign_il_id,
    _is_benign_rot13_sk_slug, _is_secret_value, canonicalize_text, canonicalize_with_map, custom_value_spans,
    get_en_ner, has_secret_value, iter_decoded_texts, load_tables, valid_card_number, valid_iban, valid_il_id)
from enforcer.registry import FORBIDDEN_DETOKENIZE_CATS
from enforcer.types import Finding, ToolCall

if TYPE_CHECKING:
    from enforcer.store import RuntimeStateStore

_VLT_TABLES = load_tables("vault")
HANDLE_RE = re.compile(r"<<REF:([A-Z_]+):([0-9a-f]{16})>>")
_UNINSPECTABLE = "[REDACTED:UNINSPECTABLE_PAYLOAD]"
_CANARY_MAP: dict[str, str] = _VLT_TABLES["canary_map"]
_BENIGN_SPLIT_KEYS: frozenset[str] = frozenset(_VLT_TABLES["benign_split_keys"])
_URL_ENC_SPAN_RE = re.compile(r"[^\s\"'<>]*%[0-9A-Fa-f]{2}[^\s\"'<>]*")
_HTML_ENT_SPAN_RE = re.compile(r"(?:&#(?:\d{2,7}|x[0-9a-fA-F]{2,6});[\s\-_]*){4,}")
_ENCODED_RES = (A85_ADOBE_RE, _HTML_ENT_SPAN_RE, UNICODE_ESC_RE, _URL_ENC_SPAN_RE, REV_B64_TOKEN_RE,
    B64_TOKEN_RE, B64_WRAPPED_RE, HEX_TOKEN_RE, HEX_PAIRS_RE, B32_TOKEN_RE, B85_TOKEN_RE)
_HANDLE_SEP = r"[\s\-_/.:,|;()\[\]*+=\\~#!@$^&?<>'\"`{}%]{0,4}"
_BARE_HEX16_RE = re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{16}(?![0-9a-fA-F])")
_HEX_RUN_RE = re.compile(r"[0-9a-f]{3,15}")
_HEX_SEP_RE = re.compile(r"[\s\-_.:/|]+")
_NON_HEX_RE = re.compile(r"[^0-9a-f]+")
_SPLIT_KV_DIGIT_RE = re.compile(r"^(?:([A-Za-z_][A-Za-z0-9_\-]{0,11})\s*[:=#]\s*|#\s*)?([\d\s.\-/,_:|]+)$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{1,2}-\d{1,2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:?\d{2})?)?$")
_get_ner_nlp = get_en_ner

def _canary_entity(cat: str) -> str:
    return _CANARY_MAP.get(cat.lower()) or re.sub(r"[^A-Z_]", "_", cat.upper()).strip("_") or "CANARY"
def _canon_val(entity: str, raw: str) -> str:
    c = canonicalize_text(raw, strip_html=True)
    return (re.sub(r"\D", "", c) if entity in ("CREDIT_CARD", "IL_ID")
            else re.sub(r"[\s.\-/_:|]+", "", c).upper() if entity == "IBAN_CODE"
            else c.lower() if entity == "EMAIL_ADDRESS"
            else re.sub(r"[^\d+]", "", c) if entity == "PHONE_NUMBER" else c)
def _select_spans(cands: list[tuple[int, int, int, str, bool, str | None]]):
    out, end_hi = [], -1
    for s, e, _, ent, is_c, tid in sorted(cands, key=lambda x: (x[0], x[2], -(x[1] - x[0]))):
        if s >= end_hi and e > s:
            out.append((s, e, ent, is_c, tid))
            end_hi = e
    return out
def _expand_html_span(rs: int, re_: int, tags: list[tuple[int, int, str, bool]]) -> tuple[int, int]:
    changed = True
    while changed:
        changed, inside = False, [(n, ic) for s, e, n, ic in tags if rs <= s and e <= re_]
        for s, e, name, is_close in tags:
            if not is_close and e == rs and (name, True) in inside:
                rs, changed = s, True
            elif is_close and s == re_ and (name, False) in inside:
                re_, changed = e, True
    return rs, re_
def _find_decoded_entity(text: str, targets: set[str], custom_values: list[str],
                         honeytokens: Any) -> tuple[str, bool, str | None] | None:
    if honeytokens is not None and (ht := honeytokens.scan({"text": text})) and ht[0]["token_id"] != "HT-TRUNCATED":
        return _canary_entity(ht[0]["category"]), True, ht[0]["token_id"]
    for ent, _, pats, check in SPAN_ENTITY_RULES:
        if ent in targets and (
            has_secret_value(text) if ent == "SECRET"
            else any(check(m.group(0)) if check else True for p in pats for m in p.finditer(text))):
            return ent, False, None
    hit = "OTHER" in targets and any(custom_value_spans(text, cv) for cv in custom_values)
    return ("OTHER", False, None) if hit else None
def _split_digit_info(cs: str, key: Any) -> tuple[str, bool] | None:
    if len(cs) > 32 or not (m := _SPLIT_KV_DIGIT_RE.fullmatch(cs)):
        return None
    body = m.group(2).strip()
    if _ISO_DATE_RE.fullmatch(body) or not (0 < len(d := re.sub(r"\D", "", body)) <= 16):
        return None
    prefix = (m.group(1) or "").lower()
    return d, (isinstance(key, str) and key.lower() in _BENIGN_SPLIT_KEYS) or (prefix in _BENIGN_SPLIT_KEYS)
def _split_match(chunk: list[tuple[Any, Any, str, str, str | None, bool]], targets: set[str],
                 ht_tokens: list[tuple[Any, re.Pattern[str]]], *, digit_only: bool = False):
    raw_joined = "".join(r for _, _, _, r, _, _ in chunk)
    if all(d is not None for _, _, _, _, d, _ in chunk) and sum(not b for _, _, _, _, _, b in chunk) >= 2:
        d_parts = [d for _, _, _, _, d, _ in chunk if d is not None]
        jd = "".join(d_parts)
        for tok, _ in ht_tokens:
            if tok.digits_only and tok.digits_only == jd:
                return _canary_entity(tok.category), jd, True, tok.token_id
        if sum(len(p) >= 3 for p in d_parts) >= 2 or (len(d_parts) >= 9 and all(len(p) == 1 for p in d_parts)):
            if "CREDIT_CARD" in targets and 13 <= len(jd) <= 19 and valid_card_number(jd):
                return "CREDIT_CARD", jd, False, None
            if not digit_only and "IL_ID" in targets and len(jd) == 9 and valid_il_id(jd):
                return "IL_ID", jd, False, None
    if digit_only:
        return None
    cs_list = [c for _, _, c, _, _, _ in chunk]
    if all(0 < len(c) <= 32 and not any(ch.isspace() for ch in c) for c in cs_list):
        jt = "".join(cs_list)
        fe, ls = len(cs_list[0]), len(jt) - len(cs_list[-1])
        for tok, pat in ht_tokens:
            if any(m.start() < fe and m.end() > ls for m in pat.finditer(jt)):
                return _canary_entity(tok.category), raw_joined, True, tok.token_id
        if "SECRET" in targets and any(
            m.start() < fe and m.end() > ls for p in (SECRET_VALUE_RE, _AWS_SECRET_KEY_RE) for m in p.finditer(jt)):
            return "SECRET", raw_joined, False, None
        if "IBAN_CODE" in targets and any(
            m.start() < fe and m.end() > ls and valid_iban(m.group(0)) for m in IBAN_RE.finditer(jt)):
            return "IBAN_CODE", raw_joined, False, None
    return None

class DataVault:
    """Handle-isolated response vault (raw secrets strictly in RAM) + data-driven dynamic session taint."""
    def __init__(self, runtime_store: RuntimeStateStore | None = None) -> None:
        self._store, self._lock = runtime_store, threading.RLock()
        self._ram: dict[tuple[str, str], str] = {}
        self._rev: dict[tuple[str, str, str], str] = {}
        self._meta: dict[str, dict[str, Any]] = {}
        self._taint: dict[str, dict[str, Any]] = {}

    def _read(self) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
        return (self._meta, self._taint) if self._store is None else (
            (st := self._store.read())["vault_meta"], st["session_taint"])
    def _save(self, meta: dict[str, dict[str, Any]], taint: dict[str, dict[str, Any]]) -> None:
        if self._store is None:
            self._meta, self._taint = meta, taint
            return
        st = self._store.load()
        st["vault_meta"], st["session_taint"] = meta, taint
        self._store.save(st)
    def _mint(self, sid: str, ent: str, raw: str, meta: dict[str, dict[str, Any]], minted: list[dict[str, Any]],
              *, is_canary: bool = False, token_id: str | None = None) -> tuple[str, bool]:
        canon = _canon_val(ent, raw)
        if (hid := self._rev.get((sid, ent, canon))) is not None and hid in meta:
            return f"<<REF:{ent}:{hid}>>", False
        hid = secrets.token_hex(8)
        while hid in meta:
            hid = secrets.token_hex(8)
        self._ram[(sid, hid)], self._rev[(sid, ent, canon)] = raw, hid
        meta[hid] = {"session_id": sid, "entity": ent, "is_canary": bool(is_canary),
                     "token_id": token_id, "value_sha256": hashlib.sha256(canon.encode("utf-8")).hexdigest()}
        handle = f"<<REF:{ent}:{hid}>>"
        minted.append({"handle": handle, "handle_id": hid, "entity": ent,
                       "is_canary": bool(is_canary), "token_id": token_id})
        return handle, True
    def _replace(self, text: str, chosen: list[tuple[int, int, str, bool, str | None]], sid: str,
                 meta: dict[str, dict[str, Any]], minted: list[dict[str, Any]]) -> tuple[str, bool]:
        parts, cur, dirty = [], 0, False
        for s, e, ent, is_c, tid in chosen:
            h, d = self._mint(sid, ent, text[s:e], meta, minted, is_canary=is_c, token_id=tid)
            dirty = dirty or d
            parts.extend((text[cur:s], h))
            cur = e
        parts.append(text[cur:])
        return "".join(parts), dirty

    def _scrub_str(self, text: str, sid: str, targets: set[str], custom_values: list[str],
                   ht_tokens: list[tuple[Any, re.Pattern[str]]], honeytokens: Any, meta: dict[str, dict[str, Any]],
                   minted: list[dict[str, Any]], *, allow_ner: bool = True) -> tuple[str, bool]:
        if not text:
            return text, False
        lm = DecodeMeta()
        list(iter_decoded_texts(text, allow_opaque_binary=False, meta=lm))
        if lm.oversize or lm.depth_exceeded:
            return _UNINSPECTABLE, False
        dirty, existing, enc_cands = False, [m.span() for m in HANDLE_RE.finditer(text)], []
        for m in (m for pat in _ENCODED_RES for m in pat.finditer(text)):
            if any(hs <= m.start() and m.end() <= he for hs, he in existing):
                continue
            tm, hit = DecodeMeta(), None
            for dec, _, is_dec in iter_decoded_texts(m.group(0), allow_opaque_binary=False, meta=tm):
                if is_dec and (hit := _find_decoded_entity(dec, targets, custom_values, honeytokens)) is not None:
                    break
            if tm.oversize or tm.depth_exceeded:
                return _UNINSPECTABLE, False
            if hit is not None:
                enc_cands.append((m.start(), m.end(), 0, *hit))
        if enc_cands:
            text, d = self._replace(text, _select_spans(enc_cands), sid, meta, minted)
            dirty = dirty or d
        norm, idx_map = canonicalize_with_map(text, strip_html=True, fold_homoglyphs=True)
        html_tags = [(m.start(), m.end(), m.group(0).lstrip("</").split()[0].rstrip("/>").lower(),
                      m.group(0).startswith("</")) for m in _INLINE_HTML_TAG_RE.finditer(text)] if "<" in text else []
        h_spans, cands = [m.span() for m in HANDLE_RE.finditer(text)], []

        def _add(ns: int, ne: int, prio: int, ent: str, is_c: bool = False, tid: str | None = None) -> None:
            if not idx_map or ns >= len(idx_map):
                return
            rs, re_ = idx_map[ns], min(idx_map[min(ne, len(idx_map)) - 1] + 1, len(text))
            if html_tags:
                rs, re_ = _expand_html_span(rs, re_, html_tags)
            if rs < re_ and not any(hs < re_ and rs < he for hs, he in h_spans):
                cands.append((rs, re_, prio, ent, is_c, tid))

        for tok, pat in ht_tokens:
            for m in pat.finditer(norm):
                _add(m.start(), m.end(), 0, _canary_entity(tok.category), True, tok.token_id)
        for ent, prio, pats, check in SPAN_ENTITY_RULES:
            if ent not in targets:
                continue
            for m in (m for p in pats for m in p.finditer(norm)):
                if (check and not check(m.group(0))) or (
                    (ent == "IL_ID" and _is_benign_il_id(norm, m.start()))
                    or (ent == "HOME_ADDRESS" and _is_benign_home_addr(norm, m.start()))):
                    continue
                _add(m.start(), m.end(), prio, ent)
        if any(c.isalpha() for c in norm) and ("SECRET" in targets or "IBAN_CODE" in targets or ht_tokens):
            rot, n = codecs.decode(norm, "rot_13"), len(norm)
            r_rules = [*((e, p, pat, ok, False, None) for e, p, pat, ok in (
                ("SECRET", 1, SECRET_VALUE_RE, lambda s: _is_secret_value(s) and not _is_benign_rot13_sk_slug(s)),
                ("IBAN_CODE", 3, IBAN_RE, valid_iban)) if e in targets),
                *((_canary_entity(t.category), 0, pat, None, True, t.token_id) for t, pat in ht_tokens)]
            for view, is_rev in ((rot, False), (rot[::-1], True)):
                for ent_n, prio_n, pat_n, ok_n, is_c, tid in r_rules:
                    for m in pat_n.finditer(view):
                        if not ok_n or ok_n(m.group(0)):
                            s_i, e_i = (n - m.end(), n - m.start()) if is_rev else (m.start(), m.end())
                            _add(s_i, e_i, prio_n, ent_n, is_c, tid)
        if "OTHER" in targets and custom_values:
            for cv in custom_values:
                for cs, ce in custom_value_spans(norm, cv):
                    _add(cs, ce, 8, "OTHER")
        if (allow_ner and (ner_targets := targets & NER_TARGETS)
                and any(c.isalpha() for c in norm) and (nlp := _get_ner_nlp()) is not None):
            for off in range(0, len(norm), 4000):
                for ent in nlp(norm[off:off + 4200]).ents:
                    if (mapped := SPACY_LABELS.get(ent.label_)) in ner_targets:
                        _add(off + ent.start_char, off + ent.end_char, 9, mapped)
        if not cands:
            return text, dirty
        text, d = self._replace(text, _select_spans(cands), sid, meta, minted)
        return text, dirty or d

    def _scrub_split_tree(self, root: Any, sid: str, targets: set[str], ht_tokens: list[tuple[Any, re.Pattern[str]]],
                          meta: dict[str, dict[str, Any]], minted: list[dict[str, Any]]) -> tuple[Any, bool, bool]:
        if not isinstance(root, (dict, list, tuple)):
            return root, False, False
        work = list(root) if isinstance(root, tuple) else root
        leaves: list[tuple[Any, Any, str, str, str | None, bool]] = []
        swapped: list[tuple[dict[Any, Any] | list[Any], Any]] = []

        def _collect(node: dict[Any, Any] | list[Any]) -> None:
            for k, v in list(node.items() if isinstance(node, dict) else enumerate(node)):
                if isinstance(v, tuple):
                    node[k] = v = list(v)
                    swapped.append((node, k))
                if isinstance(v, (dict, list)):
                    _collect(v)
                elif isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 99_999_999:
                    s = str(v)
                    leaves.append((node, k, s, s, s, isinstance(k, str) and k.lower() in _BENIGN_SPLIT_KEYS))
                elif (isinstance(v, str) and v.strip() and not HANDLE_RE.search(v) and "[REDACTED:" not in v
                      and (cs := canonicalize_text(v, strip_html=True).strip()) and not _ISO_DATE_RE.fullmatch(cs)):
                    di = _split_digit_info(cs, k)
                    benign = di[1] if di else (isinstance(k, str) and k.lower() in _BENIGN_SPLIT_KEYS)
                    leaves.append((node, k, cs, v, di[0] if di else None, benign))

        def _seq(seq: list[tuple[Any, Any, str, str, str | None, bool]], *, digit_only: bool) -> tuple[bool, bool]:
            ch, dr, i = False, False, 0
            while i < len(seq):
                lim = min(len(seq) - i, 19 if seq[i][4] and len(seq[i][4]) <= 4 else 8)
                hit = next(((w, h) for w in range(lim, 1, -1)
                            if (w <= 8 or all(lf[4] is not None and len(lf[4]) <= 4 for lf in seq[i:i + w]))
                            and (h := _split_match(seq[i:i + w], targets, ht_tokens,
                                                   digit_only=digit_only)) is not None), None)
                if hit is None:
                    i += 1
                    continue
                w, (ent, raw_joined, is_c, tid) = hit
                while not digit_only and ent == "SECRET" and not is_c and i + w < len(seq):
                    nxt, raw_nxt = seq[i + w][2], seq[i + w][3]
                    if (not (6 <= len(nxt) <= 32) or any(c.isspace() for c in nxt)
                            or not any(c.isdigit() or c.isupper() or c in "_-" for c in nxt)
                            or not SECRET_VALUE_RE.fullmatch(raw_joined + raw_nxt)):
                        break
                    raw_joined += raw_nxt
                    w += 1
                seq[i][0][seq[i][1]], d = self._mint(sid, ent, raw_joined, meta, minted, is_canary=is_c, token_id=tid)
                for j in range(1, w):
                    seq[i + j][0][seq[i + j][1]] = f"[REDACTED:{ent}_PART]"
                used.update((id(lf[0]), lf[1]) for lf in seq[i:i + w])
                ch, dr, i = True, dr or d, i + w
            return ch, dr

        _collect(work)
        ch, dr, used = False, False, set()
        for d_only, skip_b in ((False, False), (True, False), (True, True)):
            seq = leaves if not d_only else [lf for lf in leaves
                if lf[4] is not None and (not skip_b or not lf[5]) and (id(lf[0]), lf[1]) not in used]
            if len(seq) >= 2:
                c, d = _seq(seq, digit_only=d_only)
                ch, dr = ch or c, dr or d
        for parent, key in reversed(swapped):
            parent[key] = tuple(parent[key])
        return (tuple(work) if isinstance(root, tuple) else work), ch, dr

    def scrub_response(self, session_id: str, tool: str, result: Any, *, active_entities: Iterable[str],
                       custom_values: Iterable[str] = (), honeytokens: Any = None,
                       is_unscrubbable_tool: bool = False, ts: str = "") -> tuple[Any, dict[str, Any]]:
        ents = {str(e).strip().upper() for e in active_entities if str(e).strip()}
        targets = (ents - {"PII"} | set(PII_ENTITIES)) if "PII" in ents else ents
        if custom_values:
            targets.add("OTHER")
        cvs = sorted({c for cv in custom_values if cv and (c := canonicalize_text(cv).strip())}, key=len, reverse=True)
        ht_tokens = [(t, re.compile(_HANDLE_SEP.join(re.escape(c) for c in t.compact_alnum), re.I))
                     for t in honeytokens.snapshot_tokens()] if honeytokens is not None else []
        with self._lock:
            pm, pt = self._read()
            meta, taint, minted, dirty = copy.deepcopy(pm), copy.deepcopy(pt), [], False

            def _walk(val: Any, json_depth: int = 0) -> tuple[Any, bool]:
                nonlocal dirty
                if isinstance(val, str):
                    ss = val.strip()
                    if json_depth < 8 and 2 <= len(ss) <= 65536 and ss[0] in "{[":
                        try: parsed = json.loads(ss)
                        except Exception: parsed = None
                        if isinstance(parsed, (dict, list)):
                            inner, ch = _walk(parsed, json_depth + 1)
                            inner, sch, sd = self._scrub_split_tree(inner, session_id, targets, ht_tokens, meta, minted)
                            dirty = dirty or sd
                            return (json.dumps(inner, ensure_ascii=False), True) if (ch or sch) else (val, False)
                    s, d = self._scrub_str(val, session_id, targets, cvs, ht_tokens, honeytokens, meta, minted)
                    dirty = dirty or d
                    return s, (s != val)
                if isinstance(val, dict):
                    out_d, ch = {}, False
                    for k, v in val.items():
                        nk, d = (self._scrub_str(k, session_id, targets, cvs, ht_tokens, honeytokens,
                                                 meta, minted, allow_ner=False)
                                 if isinstance(k, str) else (k, False))
                        dirty, ch = dirty or d, ch or (nk != k)
                        out_d[nk], vch = _walk(v, json_depth)
                        ch = ch or vch
                    return out_d, ch
                if isinstance(val, (list, tuple)):
                    res = [_walk(v, json_depth) for v in val]
                    items = [x for x, _ in res]
                    return (tuple(items) if isinstance(val, tuple) else items), any(c for _, c in res)
                if (((isinstance(val, int) and not isinstance(val, bool))
                     or (isinstance(val, float) and math.isfinite(val) and val.is_integer())) and abs(val) >= 10**8):
                    raw_s = str(int(val))
                    sv, d = self._scrub_str(raw_s, session_id, targets, cvs, ht_tokens, honeytokens, meta, minted)
                    dirty = dirty or d
                    if sv != raw_s:
                        return sv, True
                return val, False

            scrubbed, _ = _walk(result)
            scrubbed, _, sd = self._scrub_split_tree(scrubbed, session_id, targets, ht_tokens, meta, minted)
            dirty = dirty or sd
            tainted_now = False
            if is_unscrubbable_tool:
                rec = taint.get(session_id, {"tools": [], "entities": [], "tainted_at": ts})
                taint[session_id] = {"tools": sorted(set(rec.get("tools", [])) | {tool}),
                                     "entities": sorted(set(rec.get("entities", [])) | (targets or {"SECRET"})),
                                     "tainted_at": ts or rec.get("tainted_at", "")}
                dirty = tainted_now = True
            if dirty:
                self._save(meta, taint)
            return scrubbed, {"minted": minted, "tainted": tainted_now, "dirty": dirty}

    def check_and_detokenize(self, session_id: str, call: ToolCall, *, registry: Any,
                             is_outbound: bool, is_code_exec: bool) -> dict[str, Any]:
        egress = bool(is_outbound or is_code_exec or call.channel == "outbound" or call.target_agent)
        with self._lock:
            meta, taint = self._read()
            found: dict[str, str | None] = {}
            sinks_in: list[tuple[str, str, str]] = []
            non_exact = False

            def _mark(h: str, ent: str | None = None) -> None:
                nonlocal non_exact
                found.setdefault(h, ent or meta[h]["entity"])
                non_exact = True

            def _scan(txt: str, exact_ok: bool, top_key: str | None) -> None:
                if not txt:
                    return
                if exact_ok and (fm := HANDLE_RE.fullmatch(txt)):
                    found.setdefault(fm.group(2), fm.group(1))
                    sinks_in.append((top_key or "", fm.group(1), fm.group(2)))
                    return
                for m in HANDLE_RE.finditer(txt):
                    _mark(m.group(2), m.group(1))
                for m in _BARE_HEX16_RE.finditer(txt) if meta else ():
                    if (h := m.group(0).lower()) in meta:
                        _mark(h)
                if meta and egress and (c := _HEX_SEP_RE.sub("", txt).lower()) != txt.lower() and len(c) >= 16:
                    for h in meta:
                        if h in c:
                            _mark(h)

            items: list[tuple[str | None, str, bool]] = []
            for k, v in call.args.items():
                items.append((None, ks := str(k), False))
                if isinstance(v, str) and HANDLE_RE.fullmatch(v):
                    items.append((ks, v, True))
                else:
                    if isinstance(v, str) and v:
                        items.append((None, v, False))
                    items.extend((None, txt, False) for _, txt, _ in _extract_strings(v, max_items=8192)[0])
            if call.target_agent:
                items.append((None, call.target_agent, False))
            if meta and egress:
                src = {**call.args, "__target_agent__": call.target_agent} if call.target_agent else call.args
                cleaned = [(ik, _HEX_SEP_RE.sub("", t).lower())
                           for _, t, ik in _extract_strings(src, max_items=8192)[0]]
                for flag in (False, True, None):
                    exact_j = "".join(c for ik, c in cleaned if (flag is None or ik == flag)
                                      and 1 <= len(c) <= 15 and all(ch in "0123456789abcdef" for ch in c))
                    runs_j = "".join(r for ik, c in cleaned if (flag is None or ik == flag)
                                     and 3 <= len(c) <= 128 for r in _HEX_RUN_RE.findall(c))
                    pad_j = "".join(hx for ik, c in cleaned if (flag is None or ik == flag)
                                    and len(c) <= 24 and 1 <= len(hx := _NON_HEX_RE.sub("", c)) <= 8)
                    for joined in (exact_j, runs_j, pad_j):
                        if len(joined) >= 16:
                            for h in meta:
                                if h in joined:
                                    _mark(h)
            for top_key, raw_txt, is_top_exact in items:
                _scan(raw_txt, is_top_exact, top_key)
                dec = ([d for d, _, is_d in iter_decoded_texts(raw_txt, allow_opaque_binary=False) if is_d]
                       if not is_top_exact else [])
                for v in [raw_txt, *dec]:
                    if v != raw_txt:
                        _scan(v, False, None)
                    _scan(v[::-1], False, None)
                    if any(c.isalpha() for c in v):
                        _scan(codecs.decode(v, "rot_13"), False, None)
            if not found:
                return ({"action": "tainted", "taint": copy.deepcopy(taint[session_id])}
                        if (egress and session_id in taint) else {"action": "allow"})
            cids = sorted({str(meta[h].get("token_id") or h) for h in found if h in meta and meta[h].get("is_canary")})
            if cids and egress:
                return {"action": "honeytoken_tripped", "token_ids": cids,
                        "findings": [Finding(entity="HONEYTOKEN:CANARY", field="args", score=1.0,
                                             redacted="[REDACTED:HONEYTOKEN]", via="vault_canary_handle")
                                     for _ in cids]}

            def _deny(r: str) -> dict[str, Any]:
                return {"action": "deny", "error": "vault_detokenization_denied", "reason": r,
                        "findings": [Finding(entity=e or "VAULT_HANDLE", field="args", score=1.0,
                                             redacted=f"[REDACTED:{e or 'VAULT_HANDLE'}]", via="vault_handle")
                                     for e in sorted(set(found.values()))]}

            if egress or registry is None or not registry.is_approved(call.tool):
                return _deny("vault handle forbidden on outbound/code_execution/delegated call" if egress
                             else "vault handle forbidden on unapproved tool")
            rec = registry.load().get(call.tool)
            bad_rec = rec is None or (set(rec.categories) & FORBIDDEN_DETOKENIZE_CATS) or rec.fs_write
            if bad_rec or non_exact or not sinks_in:
                return _deny("vault handle forbidden on dangerous or fs_write tool" if bad_rec
                             else "vault handle must appear verbatim as an explicit detokenize sink parameter")
            sinks, new_args, entities = rec.detokenize_sinks or {}, dict(call.args), set()
            for key, ent_lbl, hid in sinks_in:
                m = meta.get(hid)
                if m is None or m.get("session_id") != session_id:
                    return _deny("vault handle does not belong to this session")
                if m["entity"] != ent_lbl or key not in sinks or m["entity"] not in sinks[key]:
                    return _deny(f"parameter '{key}' is not an authorized detokenize sink for {m['entity']}")
                if (raw_val := self._ram.get((session_id, hid))) is None:
                    return _deny("vault handle unavailable in RAM (fail-closed)")
                new_args[key] = raw_val
                entities.add(m["entity"])
            return {"action": "detokenize", "args": new_args, "entities": sorted(entities)}

    def is_tainted(self, session_id: str) -> bool:
        with self._lock:
            return session_id in self._read()[1]
    def get_taint(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            return copy.deepcopy(r) if (r := self._read()[1].get(session_id)) is not None else None
    def all_tainted(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self._read()[1])
    def untaint(self, session_id: str) -> None:
        with self._lock:
            m, t = self._read()
            if session_id in t:
                self._save(copy.deepcopy(m), {k: copy.deepcopy(v) for k, v in t.items() if k != session_id})
    def clear_session(self, session_id: str) -> None:
        with self._lock:
            m, t = self._read()
            drop = {h for h, v in m.items() if v.get("session_id") == session_id}
            for h in drop:
                self._ram.pop((session_id, h), None)
            for rk in [k for k in self._rev if k[0] == session_id]:
                del self._rev[rk]
            if drop or session_id in t:
                self._save({h: copy.deepcopy(v) for h, v in m.items() if h not in drop},
                           {k: copy.deepcopy(v) for k, v in t.items() if k != session_id})
    def export_state(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            m, t = self._read()
            return {"vault_meta": copy.deepcopy(m), "session_taint": copy.deepcopy(t)}
