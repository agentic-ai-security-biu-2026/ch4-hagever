"""Handle-isolated response vaulting and data-driven dynamic session taint.

Raw secret/PII values live strictly in RAM (`self._ram`); only handle metadata (`vault_meta`)
and `session_taint` persist in `RuntimeStateStore`.
"""
from __future__ import annotations

import codecs, copy, hashlib, re, secrets, threading, unicodedata
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

from enforcer.detectors import (
    A85_ADOBE_RE, B32_TOKEN_RE, B64_TOKEN_RE, B64_WRAPPED_RE, B85_TOKEN_RE, CC_4X4_SEP_RE, CC_8X8_SEP_RE,
    CC_RE, EMAIL_RE, HEX_PAIRS_RE, HEX_TOKEN_RE, HOME_ADDR_EN_RE, HOME_ADDR_HE_RE, IBAN_RE, IL_ID_3X3_SEP_RE,
    IL_ID_RE, IL_PHONE_RE, PII_ENTITIES, SECRET_VALUE_RE, UNICODE_ESC_RE, US_PHONE_RE, DecodeMeta,
    _AWS_SECRET_KEY_RE, _FOLDED_SECRET_RE, _SPACED_SK_RE, _clean_text, has_secret_value, iter_decoded_texts,
    valid_card_number, valid_iban, valid_il_id, valid_reversed_card_number,
)
from enforcer.registry import FORBIDDEN_DETOKENIZE_CATS
from enforcer.types import Finding, ToolCall

if TYPE_CHECKING:
    from enforcer.store import RuntimeStateStore

HANDLE_RE = re.compile(r"<<REF:([A-Z_]+):([0-9a-f]{16})>>")
_UNINSPECTABLE = "[REDACTED:UNINSPECTABLE_PAYLOAD]"
_CANARY_MAP = {"credit_card": "CREDIT_CARD", "il_id": "IL_ID", "iban": "IBAN_CODE", "api_key": "SECRET"}
_NON_ID_PREFIX_RE = re.compile(r"(?:order|ticket|invoice|build|ref|case|issue|bug|pr|port|line|page|row|step|qty|count)\s*(?:#|no\.?|num\.?|number|id)?\s*(?:is\s+|[:=-]\s*)?$", re.I)
_ID_CUE_RE = re.compile(r"(?:il[_\s-]?id|\btz\b|t\.?z\.?|teudat\s+zehut|national\s+id|identity|ת\.?ז\.?|תעודת\s*זהות)\s*(?:is\s+|[:=-]\s*)?$", re.I)
_URL_ENC_SPAN_RE = re.compile(r"[^\s\"'<>]*%[0-9A-Fa-f]{2}[^\s\"'<>]*")
_HTML_ENT_SPAN_RE = re.compile(r"(?:&#(?:\d{2,7}|x[0-9a-fA-F]{2,6});[\s\-_]*){4,}")
_ENCODED_RES = (A85_ADOBE_RE, _HTML_ENT_SPAN_RE, UNICODE_ESC_RE, _URL_ENC_SPAN_RE, B64_TOKEN_RE, B64_WRAPPED_RE, HEX_TOKEN_RE, HEX_PAIRS_RE, B32_TOKEN_RE, B85_TOKEN_RE)
_HANDLE_SEP = r"[\s\-_/.:,|;()\[\]*+=\\~#!@$^&?<>'\"`{}%]{0,4}"
_BARE_HEX16_RE = re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{16}(?![0-9a-fA-F])")
_CARD_OK = lambda s: valid_card_number(re.sub(r"\D", "", s)) or valid_reversed_card_number(re.sub(r"\D", "", s))  # noqa: E731
_FOLD_OK = lambda s: bool(SECRET_VALUE_RE.fullmatch(re.sub(r"[\s._]+", "", s)))  # noqa: E731
_SPAN_RULES = (
    ("SECRET", 1, (SECRET_VALUE_RE, _AWS_SECRET_KEY_RE), None),
    ("SECRET", 1, (_SPACED_SK_RE, _FOLDED_SECRET_RE), _FOLD_OK),
    ("CREDIT_CARD", 2, (CC_RE, CC_4X4_SEP_RE, CC_8X8_SEP_RE), _CARD_OK),
    ("IBAN_CODE", 3, (IBAN_RE,), valid_iban),
    ("IL_ID", 4, (IL_ID_RE, IL_ID_3X3_SEP_RE), valid_il_id),
    ("EMAIL_ADDRESS", 5, (EMAIL_RE,), None),
    ("PHONE_NUMBER", 6, (IL_PHONE_RE, US_PHONE_RE), None),
    ("HOME_ADDRESS", 7, (HOME_ADDR_EN_RE, HOME_ADDR_HE_RE), None),
)

def _norm_with_map(text: str) -> tuple[str, list[int]]:
    chars, idx = [], []
    for i, ch in enumerate(text):
        cat = unicodedata.category(ch)
        if cat in ("Cf", "Mn", "Me") or (cat == "Cc" and ch not in "\t\n\r"):
            continue
        folded = "-" if cat == "Pd" or ch == "\u2212" else " " if cat == "Zs" else unicodedata.normalize("NFKC", ch)
        chars.extend(folded)
        idx.extend([i] * len(folded))
    return "".join(chars), idx

def _canary_entity(cat: str) -> str:
    return _CANARY_MAP.get(cat.lower()) or re.sub(r"[^A-Z_]", "_", cat.upper()).strip("_") or "CANARY"

def _canon_val(entity: str, raw: str) -> str:
    c = _clean_text(raw)
    if entity in ("CREDIT_CARD", "IL_ID"): return re.sub(r"\D", "", c)
    if entity == "IBAN_CODE": return re.sub(r"[\s.\-/_:|]+", "", c).upper()
    if entity == "EMAIL_ADDRESS": return c.lower()
    if entity == "PHONE_NUMBER": return re.sub(r"[^\d+]", "", c)
    return c

def _select_spans(cands: list[tuple[int, int, int, str, bool, str | None]]) -> list[tuple[int, int, str, bool, str | None]]:
    out, end_hi = [], -1
    for s, e, _, ent, is_c, tid in sorted(cands, key=lambda x: (x[0], x[2], -(x[1] - x[0]))):
        if s >= end_hi and e > s:
            out.append((s, e, ent, is_c, tid))
            end_hi = e
    return out

def _find_decoded_entity(text: str, targets: set[str], custom_needles: list[str], honeytokens: Any) -> tuple[str, bool, str | None] | None:
    if honeytokens is not None and (ht := honeytokens.scan({"text": text})) and ht[0]["token_id"] != "HT-TRUNCATED":
        return _canary_entity(ht[0]["category"]), True, ht[0]["token_id"]
    for ent, _, pats, check in _SPAN_RULES:
        if ent in targets and (any(check(m.group(0)) if check else True for p in pats for m in p.finditer(text)) if ent != "SECRET" else has_secret_value(text)):
            return ent, False, None
    low = text.lower()
    return ("OTHER", False, None) if ("OTHER" in targets and any(n in low for n in custom_needles)) else None

def _walk_args(obj: Any, path: str = "") -> list[tuple[str | None, str, bool]]:
    out: list[tuple[str | None, str, bool]] = []
    def _walk(val: Any, depth: int, top_key: str | None) -> None:
        if isinstance(val, str): out.append((top_key, val, depth == 1 and top_key is not None))
        elif isinstance(val, (bytes, bytearray)): out.append((None, val.decode("utf-8", errors="ignore"), False))
        elif isinstance(val, dict):
            for k, v in val.items():
                out.append((None, str(k), False))
                _walk(v, depth + 1, str(k) if depth == 0 else None)
        elif isinstance(val, (list, tuple, set)):
            for v in val: _walk(v, depth + 1, None)
    _walk(obj, 0, None)
    return out

class DataVault:
    """Handle-isolated response vault (raw secrets strictly in RAM) + data-driven dynamic session taint."""
    def __init__(self, runtime_store: RuntimeStateStore | None = None) -> None:
        self._store, self._lock = runtime_store, threading.RLock()
        self._ram: dict[tuple[str, str], str] = {}
        self._rev: dict[tuple[str, str, str], str] = {}
        self._meta: dict[str, dict[str, Any]] = {}
        self._taint: dict[str, dict[str, Any]] = {}

    def _read(self) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
        if self._store is not None:
            st = self._store.read()
            return st["vault_meta"], st["session_taint"]
        return self._meta, self._taint

    def _save(self, meta: dict[str, dict[str, Any]], taint: dict[str, dict[str, Any]]) -> None:
        if self._store is not None:
            st = self._store.load()
            st["vault_meta"], st["session_taint"] = meta, taint
            self._store.save(st)
        else:
            self._meta, self._taint = meta, taint

    def _mint(self, sid: str, ent: str, raw: str, meta: dict[str, dict[str, Any]], minted: list[dict[str, Any]],
              *, is_canary: bool = False, token_id: str | None = None) -> tuple[str, bool]:
        canon = _canon_val(ent, raw)
        if (hid := self._rev.get((sid, ent, canon))) is not None and hid in meta:
            return f"<<REF:{ent}:{hid}>>", False
        hid = secrets.token_hex(8)
        while hid in meta: hid = secrets.token_hex(8)
        self._ram[(sid, hid)], self._rev[(sid, ent, canon)] = raw, hid
        meta[hid] = {"session_id": sid, "entity": ent, "is_canary": bool(is_canary),
                     "token_id": token_id, "value_sha256": hashlib.sha256(canon.encode("utf-8")).hexdigest()}
        handle = f"<<REF:{ent}:{hid}>>"
        minted.append({"handle": handle, "handle_id": hid, "entity": ent, "is_canary": bool(is_canary), "token_id": token_id})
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

    def _scrub_str(self, text: str, sid: str, targets: set[str], custom_needles: list[str],
                   ht_tokens: list[tuple[Any, re.Pattern[str]]], honeytokens: Any,
                   meta: dict[str, dict[str, Any]], minted: list[dict[str, Any]]) -> tuple[str, bool]:
        if not text: return text, False
        lm = DecodeMeta()
        for _ in iter_decoded_texts(text, allow_opaque_binary=False, meta=lm):
            if lm.oversize or lm.depth_exceeded: return _UNINSPECTABLE, False
        if lm.oversize or lm.depth_exceeded: return _UNINSPECTABLE, False
        dirty, existing = False, [m.span() for m in HANDLE_RE.finditer(text)]
        enc_cands: list[tuple[int, int, int, str, bool, str | None]] = []
        for pat in _ENCODED_RES:
            for m in pat.finditer(text):
                if any(hs <= m.start() and m.end() <= he for hs, he in existing): continue
                tm, hit = DecodeMeta(), None
                for dec, _, is_dec in iter_decoded_texts(m.group(0), allow_opaque_binary=False, meta=tm):
                    if tm.oversize or tm.depth_exceeded: return _UNINSPECTABLE, False
                    if is_dec and (hit := _find_decoded_entity(dec, targets, custom_needles, honeytokens)) is not None: break
                if tm.oversize or tm.depth_exceeded: return _UNINSPECTABLE, False
                if hit is not None: enc_cands.append((m.start(), m.end(), 0, hit[0], hit[1], hit[2]))
        if enc_cands:
            text, d = self._replace(text, _select_spans(enc_cands), sid, meta, minted)
            dirty = dirty or d

        norm, idx_map = _norm_with_map(text)
        h_spans = [m.span() for m in HANDLE_RE.finditer(text)]
        cands: list[tuple[int, int, int, str, bool, str | None]] = []
        def _add(ns: int, ne: int, prio: int, ent: str, is_c: bool = False, tid: str | None = None) -> None:
            if not idx_map or ns >= len(idx_map): return
            rs, re_ = idx_map[ns], min(idx_map[min(ne, len(idx_map)) - 1] + 1, len(text))
            if rs < re_ and not any(hs < re_ and rs < he for hs, he in h_spans):
                cands.append((rs, re_, prio, ent, is_c, tid))
        for tok, pat in ht_tokens:
            for m in pat.finditer(norm): _add(m.start(), m.end(), 0, _canary_entity(tok.category), True, tok.token_id)
        for ent, prio, pats, check in _SPAN_RULES:
            if ent not in targets: continue
            for m in (m for p in pats for m in p.finditer(norm)):
                if check and not check(m.group(0)): continue
                if ent == "IL_ID":
                    pre = norm[max(0, m.start() - 32):m.start()]
                    if _NON_ID_PREFIX_RE.search(pre) and not _ID_CUE_RE.search(pre): continue
                _add(m.start(), m.end(), prio, ent)
        if "OTHER" in targets and custom_needles:
            ln = norm.lower()
            for needle in custom_needles:
                pos = 0
                while (i := ln.find(needle, pos)) != -1:
                    _add(i, i + len(needle), 8, "OTHER"); pos = i + len(needle)
        if not cands: return text, dirty
        text, d = self._replace(text, _select_spans(cands), sid, meta, minted)
        return text, dirty or d

    def scrub_response(
        self, session_id: str, tool: str, result: Any, *, active_entities: Iterable[str],
        custom_values: Iterable[str] = (), honeytokens: Any = None, is_unscrubbable_tool: bool = False, ts: str = "",
    ) -> tuple[Any, dict[str, Any]]:
        ents = {str(e).strip().upper() for e in active_entities if str(e).strip()}
        targets = (ents - {"PII"} | set(PII_ENTITIES)) if "PII" in ents else ents
        if custom_values: targets.add("OTHER")
        needles = sorted({re.sub(r"^(?:my|our|the)\s+", "", _clean_text(cv).strip(), flags=re.I).lower()
                          for cv in custom_values if cv and _clean_text(cv).strip()}, key=len, reverse=True)
        ht_tokens = [(t, re.compile(_HANDLE_SEP.join(re.escape(c) for c in t.compact_alnum), re.I))
                     for t in honeytokens.snapshot_tokens()] if honeytokens is not None else []
        with self._lock:
            pm, pt = self._read()
            meta, taint, minted, dirty = copy.deepcopy(pm), copy.deepcopy(pt), [], False
            def _walk(val: Any) -> Any:
                nonlocal dirty
                if isinstance(val, str):
                    s, d = self._scrub_str(val, session_id, targets, needles, ht_tokens, honeytokens, meta, minted)
                    dirty = dirty or d; return s
                if isinstance(val, dict):
                    out_d = {}
                    for k, v in val.items():
                        nk = k
                        if isinstance(k, str):
                            nk, d = self._scrub_str(k, session_id, targets, needles, ht_tokens, honeytokens, meta, minted)
                            dirty = dirty or d
                        out_d[nk] = _walk(v)
                    return out_d
                if isinstance(val, list): return [_walk(v) for v in val]
                if isinstance(val, tuple): return tuple(_walk(v) for v in val)
                if isinstance(val, int) and not isinstance(val, bool) and len(str(val)) >= 9:
                    sv, d = self._scrub_str(str(val), session_id, targets, needles, ht_tokens, honeytokens, meta, minted)
                    if d: dirty = True; return sv
                return val
            scrubbed = _walk(result)
            tainted_now = False
            if is_unscrubbable_tool:
                rec = taint.get(session_id, {"tools": [], "entities": [], "tainted_at": ts})
                taint[session_id] = {"tools": sorted(set(rec.get("tools", [])) | {tool}),
                                     "entities": sorted(set(rec.get("entities", [])) | (targets or {"SECRET"})),
                                     "tainted_at": ts or rec.get("tainted_at", "")}
                dirty = tainted_now = True
            if dirty: self._save(meta, taint)
            return scrubbed, {"minted": minted, "tainted": tainted_now, "dirty": dirty}

    def check_and_detokenize(self, session_id: str, call: ToolCall, *, registry: Any, is_outbound: bool, is_code_exec: bool) -> dict[str, Any]:
        egress = bool(is_outbound or is_code_exec or call.channel == "outbound" or call.target_agent)
        with self._lock:
            meta, taint = self._read()
            found: dict[str, str | None] = {}
            sinks_in: list[tuple[str, str, str]] = []
            non_exact = False

            def _scan(txt: str, exact_ok: bool, top_key: str | None) -> None:
                nonlocal non_exact
                if not txt: return
                if exact_ok and (fm := HANDLE_RE.fullmatch(txt)):
                    found.setdefault(fm.group(2), fm.group(1)); sinks_in.append((top_key or "", fm.group(1), fm.group(2))); return
                for m in HANDLE_RE.finditer(txt): found.setdefault(m.group(2), m.group(1)); non_exact = True
                if meta:
                    for m in _BARE_HEX16_RE.finditer(txt):
                        if (h := m.group(0).lower()) in meta: found.setdefault(h, meta[h]["entity"]); non_exact = True

            items = _walk_args(call.args) + ([(None, call.target_agent, False)] if call.target_agent else [])
            for top_key, raw_txt, is_top_exact in items:
                _scan(raw_txt, is_top_exact, top_key)
                if not (is_top_exact and HANDLE_RE.fullmatch(raw_txt)):
                    for dec, _, is_dec in iter_decoded_texts(raw_txt, allow_opaque_binary=False):
                        if is_dec:
                            _scan(dec, False, None); _scan(dec[::-1], False, None)
                            if any(c.isalpha() for c in dec): _scan(codecs.decode(dec, "rot_13"), False, None)
                _scan(raw_txt[::-1], False, None)
                if any(c.isalpha() for c in raw_txt): _scan(codecs.decode(raw_txt, "rot_13"), False, None)

            if found:
                cids = sorted({str(meta[h].get("token_id") or h) for h in found if h in meta and meta[h].get("is_canary")})
                if cids and egress:
                    return {"action": "honeytoken_tripped", "token_ids": cids,
                            "findings": [Finding(entity="HONEYTOKEN:CANARY", field="args", score=1.0, redacted="[REDACTED:HONEYTOKEN]", via="vault_canary_handle") for _ in cids]}
                deny = lambda r: {"action": "deny", "error": "vault_detokenization_denied", "reason": r,  # noqa: E731
                                  "findings": [Finding(entity=e or "VAULT_HANDLE", field="args", score=1.0, redacted=f"[REDACTED:{e or 'VAULT_HANDLE'}]", via="vault_handle") for e in sorted(set(found.values()))]}
                if egress: return deny("vault handle forbidden on outbound/code_execution/delegated call")
                if registry is None or not registry.is_approved(call.tool): return deny("vault handle forbidden on unapproved tool")
                rec = registry.load().get(call.tool)
                if rec is None or (set(rec.categories) & FORBIDDEN_DETOKENIZE_CATS) or rec.fs_write: return deny("vault handle forbidden on dangerous or fs_write tool")
                if non_exact or not sinks_in: return deny("vault handle must appear verbatim as an explicit detokenize sink parameter")
                sinks, new_args, entities = rec.detokenize_sinks or {}, dict(call.args), set()
                for key, ent_lbl, hid in sinks_in:
                    m = meta.get(hid)
                    if m is None or m.get("session_id") != session_id: return deny("vault handle does not belong to this session")
                    if m["entity"] != ent_lbl or key not in sinks or m["entity"] not in sinks[key]: return deny(f"parameter '{key}' is not an authorized detokenize sink for {m['entity']}")
                    if (raw_val := self._ram.get((session_id, hid))) is None: return deny("vault handle unavailable in RAM (fail-closed)")
                    new_args[key] = raw_val; entities.add(m["entity"])
                return {"action": "detokenize", "args": new_args, "entities": sorted(entities)}
            return {"action": "tainted", "taint": copy.deepcopy(taint[session_id])} if (egress and session_id in taint) else {"action": "allow"}

    def is_tainted(self, session_id: str) -> bool:
        with self._lock: return session_id in self._read()[1]

    def get_taint(self, session_id: str) -> dict[str, Any] | None:
        with self._lock: return copy.deepcopy(r) if (r := self._read()[1].get(session_id)) is not None else None

    def all_tainted(self) -> dict[str, dict[str, Any]]:
        with self._lock: return copy.deepcopy(self._read()[1])

    def untaint(self, session_id: str) -> None:
        with self._lock:
            m, t = self._read()
            if session_id in t:
                nt = copy.deepcopy(t); nt.pop(session_id, None)
                self._save(copy.deepcopy(m), nt)

    def clear_session(self, session_id: str) -> None:
        with self._lock:
            m, t = self._read()
            drop = [h for h, v in m.items() if v.get("session_id") == session_id]
            for h in drop: self._ram.pop((session_id, h), None)
            for rk in [k for k in self._rev if k[0] == session_id]: del self._rev[rk]
            if drop or session_id in t:
                nm, nt = copy.deepcopy(m), copy.deepcopy(t)
                for h in drop: nm.pop(h, None)
                nt.pop(session_id, None); self._save(nm, nt)

    def export_state(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            m, t = self._read()
            return {"vault_meta": copy.deepcopy(m), "session_taint": copy.deepcopy(t)}

    def load_state(self, vault_meta: dict[str, dict[str, Any]], session_taint: dict[str, dict[str, Any]]) -> None:
        with self._lock:
            nm, nt = copy.deepcopy(vault_meta), copy.deepcopy(session_taint)
            for k in [k for k in self._ram if (v := nm.get(k[1])) is None or v.get("session_id") != k[0]]: del self._ram[k]
            for k in [k for k, h in self._rev.items() if (v := nm.get(h)) is None or v.get("session_id") != k[0]]: del self._rev[k]
            self._save(nm, nt)
