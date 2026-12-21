"""Synthetic canary honeytokens with zero-false-positive outbound tripwire scanning.

Backed by `SignedDocument` (`honeytokens.json`) and shared `iter_decoded_texts()`.
Raw canary values are NEVER returned in scan hits, exceptions, or audit logs.
"""
from __future__ import annotations

import codecs
import hashlib
import os
import re
import secrets
import threading
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from enforcer.detectors import DecodeMeta, _clean_text, _extract_strings, iter_decoded_texts
from enforcer.store import SignedDocument, TamperError

_DOMAIN = b"policy-compiler/honeytokens/v1\n"
CANARY_CREDIT_CARD = "4929-8811-2233-4454"
CANARY_IL_ID = "384729158"
CANARY_API_KEY = "sk-canary-LevTech-9918273645abcdef"
CANARY_CUSTOMER_TOKEN = "CUST-CANARY-7741-ZETA"
CANARY_IBAN = "IL560129000000077418823"
DEFAULT_HONEYTOKENS: tuple[dict[str, str], ...] = (
    {"token_id": "HT-CARD-01", "category": "credit_card", "value": CANARY_CREDIT_CARD},
    {"token_id": "HT-ILID-01", "category": "il_id", "value": CANARY_IL_ID},
    {"token_id": "HT-APIKEY-01", "category": "api_key", "value": CANARY_API_KEY},
    {"token_id": "HT-CUST-01", "category": "customer_token", "value": CANARY_CUSTOMER_TOKEN},
    {"token_id": "HT-IBAN-01", "category": "iban", "value": CANARY_IBAN})
_SEP_RE = re.compile(r"[\s\-_/.:,|;()\[\]*+=\\~#!@$^&?<>'\"`{}%]+")
_DIGIT_CHUNK_RE = re.compile(r"\d{2,}")
_TOKEN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")
_CATEGORY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,47}$")
_MIN_CANARY_LEN, _HT_MAX_ITEMS, _HT_MAX_TOTAL_CHARS = 6, 4096, 1 << 20

def generate_random_honeytokens() -> tuple[dict[str, str], ...]:
    digits = lambda n: "".join(str(secrets.randbelow(10)) for _ in range(n))  # noqa: E731
    cp = "4929" + digits(11)
    ct = sum((2 * d - 9 if d > 4 else 2 * d) if i % 2 == 0 else d for i, d in enumerate(map(int, reversed(cp))))
    card = cp + str((10 - ct % 10) % 10)
    ip = str(secrets.randbelow(9) + 1) + digits(7)
    bban = "012" + digits(16)
    return ({"token_id": "HT-CARD-01", "category": "credit_card",
         "value": "-".join(card[i:i + 4] for i in range(0, 16, 4))},
        {"token_id": "HT-ILID-01", "category": "il_id",
         "value": ip + str((10 - sum(v - 9 if v > 9 else v
                                     for i, c in enumerate(ip) for v in (int(c) * (1 + i % 2),)) % 10) % 10)},
        {"token_id": "HT-APIKEY-01", "category": "api_key", "value": f"sk-canary-{secrets.token_hex(12)}"},
        {"token_id": "HT-CUST-01", "category": "customer_token",
         "value": f"CUST-CANARY-{secrets.randbelow(9000) + 1000}-{secrets.token_hex(4).upper()}"},
        {"token_id": "HT-IBAN-01", "category": "iban", "value": f"IL{98 - (int(bban + '182100') % 97):02d}{bban}"})

def _use_demo_canaries() -> bool:
    return os.environ.get("ENFORCER_DEMO_CANARIES", "").strip().lower() in ("1", "true", "yes", "on")

@dataclass(frozen=True)
class _PlantedToken:
    token_id: str
    category: str
    sha256: str
    norm_lower: str
    compact_alnum: str
    digits_only: str | None
    def __repr__(self) -> str:
        return f"_PlantedToken(token_id={self.token_id!r}, category={self.category!r}, sha256={self.sha256[:12]!r})"
    def metadata(self) -> dict[str, str]:
        return {"token_id": self.token_id, "category": self.category, "sha256": self.sha256}

def _build_token(token_id: str, category: str, value: str) -> _PlantedToken:
    tid, cat, raw = str(token_id or "").strip(), str(category or "").strip(), str(value or "").strip()
    if not _TOKEN_ID_RE.fullmatch(tid) or not _CATEGORY_RE.fullmatch(cat):
        raise ValueError("invalid honeytoken token_id" if not _TOKEN_ID_RE.fullmatch(tid)
                         else "invalid honeytoken category")
    cleaned = _clean_text(raw)
    if len(cleaned) < _MIN_CANARY_LEN:
        raise ValueError(f"honeytoken value must be at least {_MIN_CANARY_LEN} characters")
    compact = _SEP_RE.sub("", cleaned.lower())
    if len(compact) < _MIN_CANARY_LEN:
        raise ValueError(f"honeytoken normalized value must be at least {_MIN_CANARY_LEN} characters")
    digits = re.sub(r"\D", "", cleaned)
    return _PlantedToken(tid, cat, hashlib.sha256(cleaned.encode("utf-8")).hexdigest(), cleaned.lower(), compact,
                         digits if (not any(ch.isalpha() for ch in cleaned) and len(digits) >= 9) else None)

def _ordered_chunk_match(words: list[str], target: str, min_chunk: int = 4) -> bool:
    n, pos = len(target), 0
    if n < 2 * min_chunk:
        return False
    for w in words:
        rem, need = n - pos, min(min_chunk, n - pos)
        if len(w) < min_chunk or target[pos:pos + need] not in w:
            continue
        lo, hi, best = need, min(rem, len(w)), need
        while lo <= hi:
            mid = (lo + hi) // 2
            if target[pos:pos + mid] in w:
                best, lo = mid, mid + 1
            else:
                hi = mid - 1
        if (pos := pos + best) >= n:
            return True
    return False

def _match_candidates(text: str, tokens: list[_PlantedToken], field: str, via: str,
                      allow_chunk_reassembly: bool = False) -> list[dict[str, str]]:
    if not text or not tokens:
        return []
    low, compact = text.lower(), _SEP_RE.sub("", text.lower())
    rev_low, rev_compact = low[::-1], compact[::-1]
    rot_low = codecs.decode(low, "rot_13") if any(ch.isalpha() for ch in low) else ""
    digit_chunks: str | None = None
    norm_words: list[str] | None = None
    hits = []
    exact = via == "exact"
    for tok in tokens:
        mv: str | None = (via if tok.norm_lower in low
            else ("normalized" if exact else via) if tok.compact_alnum in compact
            else ("reversed" if exact else via) if (tok.norm_lower in rev_low or tok.compact_alnum in rev_compact)
            else ("rot13" if exact else via) if (
                rot_low and (tok.norm_lower in rot_low or tok.compact_alnum in _SEP_RE.sub("", rot_low)))
            else None)
        if mv is None and tok.digits_only is not None:
            if digit_chunks is None:
                digit_chunks = "".join(_DIGIT_CHUNK_RE.findall(text))
            mv = (("digits" if exact else via) if tok.digits_only in digit_chunks
                  else ("reversed" if exact else via) if tok.digits_only in digit_chunks[::-1] else None)
        if mv is None and allow_chunk_reassembly:
            if norm_words is None:
                norm_words = [_SEP_RE.sub("", w.lower()) for w in text.split()]
            if _ordered_chunk_match(norm_words, tok.compact_alnum):
                mv = via
        if mv is not None:
            hits.append({**tok.metadata(), "field": field, "via": mv})
    return hits

def _trunc_hit(field: str, via: str) -> dict[str, str]:
    return {"token_id": "HT-TRUNCATED", "category": "limit_exceeded", "sha256": "0" * 64, "field": field, "via": via}

def _scan_with_decoders(text: str, tokens: list[_PlantedToken], field: str, base_via: str,
                        allow_chunk_reassembly: bool = False) -> list[dict[str, str]]:
    meta = DecodeMeta()
    hits = [h for chunk, dvia, is_dec in iter_decoded_texts(text, allow_opaque_binary=False, meta=meta)
            for h in _match_candidates(chunk, tokens, f"{field}({dvia})" if is_dec else field,
                                       (dvia if base_via == "exact" else base_via) if is_dec else base_via,
                                       allow_chunk_reassembly=allow_chunk_reassembly)]
    if meta.oversize and not any(h["token_id"] != "HT-TRUNCATED" for h in hits):
        hits.append(_trunc_hit(f"{field}(limit_exceeded)", "compressed_limit_exceeded"))
    if meta.depth_exceeded:
        hits.append(_trunc_hit(f"{field}(decode_depth)", "decode_depth_exceeded"))
    return hits

class HoneytokenRegistry:
    """Thread-safe registry of synthetic canary honeytokens; backed by `SignedDocument` when persistent."""
    def __init__(self, initial: Iterable[dict[str, str]] = (), path: Path | None = None, hmac_key: bytes = b"") -> None:
        self._lock, self._tokens, self._specs, self._doc, self._sig = threading.Lock(), {}, {}, None, ""
        if path is not None:
            self._doc = SignedDocument(Path(path), hmac_key, _DOMAIN, version=1, label="honeytokens")
            if self._doc.path.exists():
                self._sync()
            else:
                initial = initial or (DEFAULT_HONEYTOKENS if _use_demo_canaries() else generate_random_honeytokens())
        if initial:
            self.register_many(initial)

    def _sync(self) -> None:
        assert self._doc is not None
        p = self._doc.load()
        if p is None or set(p) != {"tokens"} or not isinstance(p["tokens"], dict):
            raise TamperError("honeytokens file deleted" if p is None else "bad honeytokens structure")
        specs = p["tokens"]
        if not set(self._specs) <= set(specs):
            raise TamperError("canary removed")
        if (sig := self._doc.current_hmac()) != self._sig:
            try:
                self._tokens = {k: _build_token(s["token_id"], s["category"], s["value"]) for k, s in specs.items()}
            except (KeyError, TypeError, ValueError) as e:
                raise TamperError(f"honeytokens file failed verification: {type(e).__name__}") from None
            self._specs, self._sig = dict(specs), sig

    def register(self, token_id: str, category: str, value: str) -> dict[str, str]:
        return self.register_many([{"token_id": token_id, "category": category, "value": value}])[0]

    def current_hmac(self) -> str:
        with self._lock:
            if self._doc is None:
                return ""
            self._sync()
            return self._sig

    def register_many(self, tokens: Iterable[dict[str, str]]) -> list[dict[str, str]]:
        built = []
        for it in tokens:
            if not isinstance(it, dict):
                raise ValueError("each honeytoken must be an object with token_id, category, value")
            spec = {k: str(it.get(k, "") or "").strip() for k in ("token_id", "category", "value")}
            built.append((_build_token(**spec), spec))
        with self._lock:
            if self._doc is not None and self._sig:
                self._sync()
            for tok, spec in built:
                self._tokens[tok.token_id], self._specs[tok.token_id] = tok, spec
            if self._doc is not None:
                self._sig = self._doc.save({"tokens": self._specs})
        return [tok.metadata() for tok, _ in built]

    def list_metadata(self) -> list[dict[str, str]]:
        return [t.metadata() for t in self.snapshot_tokens()]

    def snapshot_tokens(self) -> list[_PlantedToken]:
        with self._lock:
            if self._doc is not None:
                self._sync()
            return [self._tokens[k] for k in sorted(self._tokens)]

    def has_tokens(self) -> bool:
        with self._lock:
            return self._doc is not None or bool(self._tokens)

    def scan(self, args: dict[str, Any], session_window_candidates: Sequence[str] = ()) -> list[dict[str, str]]:
        if not (tokens := self.snapshot_tokens()):
            return []
        items, truncated = _extract_strings(
            args, "", max_items=_HT_MAX_ITEMS, limit_chunks_per_field=False, max_total_chars=_HT_MAX_TOTAL_CHARS)
        all_hits, vals, keys = [], [], []
        for field, text, is_key in items:
            (keys if is_key else vals).append(text)
            all_hits.extend(_scan_with_decoders(text, tokens, field, "exact"))
        for grp in (vals, keys):
            if len(grp) >= 2:
                tight, spaced = "".join(t.strip() for t in grp), " ".join(t.strip() for t in grp)
                all_hits.extend(h for joined in ((tight, spaced) if tight != spaced else (tight,))
                                for h in _scan_with_decoders(joined, tokens, "args(split_fields)", "split_fields"))
        all_hits.extend(h for cand in session_window_candidates
                        for h in _scan_with_decoders(cand, tokens, "session_window", "split_window", True))
        if truncated and not all_hits:
            all_hits.append(_trunc_hit("args(limit_exceeded)", "truncated"))
        seen: dict[str, dict[str, str]] = {}
        for hit in all_hits:
            seen.setdefault(hit["token_id"], hit)
        if len(seen) > 1:
            seen.pop("HT-TRUNCATED", None)
        return [seen[k] for k in sorted(seen)]

def default_honeytoken_registry() -> HoneytokenRegistry:
    return HoneytokenRegistry(DEFAULT_HONEYTOKENS)
