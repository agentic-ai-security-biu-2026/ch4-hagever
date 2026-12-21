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

from enforcer.detectors import CHUNK_OVERLAP, DecodeMeta, _clean_text, _extract_strings, iter_decoded_texts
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
    {"token_id": "HT-IBAN-01", "category": "iban", "value": CANARY_IBAN},
)
_SEP_RE = re.compile(r"[\s\-_/.:,|;()\[\]*+=\\~#!@$^&?<>'\"`{}%]+")
_DIGIT_CHUNK_RE = re.compile(r"\d{2,}")
_TOKEN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")
_CATEGORY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,47}$")
_MIN_CANARY_LEN = 6
_HT_MAX_ITEMS = 32768
_HT_MAX_TOTAL_CHARS = 1 << 20
_HT_WINDOW_SIZE = 32768
_HT_MIN_WINDOW_OVERLAP = 512


def _digits(count: int) -> str:
    return "".join(str(secrets.randbelow(10)) for _ in range(count))


def generate_random_honeytokens() -> tuple[dict[str, str], ...]:
    cp = "4929" + _digits(11)
    ct = sum(
        (2 * d - 9 if d > 4 else 2 * d) if i % 2 == 0 else d
        for i, d in enumerate(map(int, reversed(cp)))
    )
    card = cp + str((10 - ct % 10) % 10)

    ip = str(secrets.randbelow(9) + 1) + _digits(7)
    id_sum = 0
    for i, c in enumerate(ip):
        v = int(c) * (1 + i % 2)
        id_sum += v - 9 if v > 9 else v
    il_id = ip + str((10 - id_sum % 10) % 10)

    bban = "012" + _digits(16)
    iban_check = 98 - (int(bban + "182100") % 97)
    return (
        {
            "token_id": "HT-CARD-01",
            "category": "credit_card",
            "value": "-".join(card[i:i + 4] for i in range(0, 16, 4)),
        },
        {"token_id": "HT-ILID-01", "category": "il_id", "value": il_id},
        {"token_id": "HT-APIKEY-01", "category": "api_key", "value": f"sk-canary-{secrets.token_hex(12)}"},
        {
            "token_id": "HT-CUST-01",
            "category": "customer_token",
            "value": f"CUST-CANARY-{secrets.randbelow(9000) + 1000}-{secrets.token_hex(4).upper()}",
        },
        {"token_id": "HT-IBAN-01", "category": "iban", "value": f"IL{iban_check:02d}{bban}"},
    )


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
    tid = str(token_id or "").strip()
    cat = str(category or "").strip()
    raw = str(value or "").strip()
    if not _TOKEN_ID_RE.fullmatch(tid):
        raise ValueError("invalid honeytoken token_id")
    if not _CATEGORY_RE.fullmatch(cat):
        raise ValueError("invalid honeytoken category")
    cleaned = _clean_text(raw)
    if len(cleaned) < _MIN_CANARY_LEN:
        raise ValueError(f"honeytoken value must be at least {_MIN_CANARY_LEN} characters")
    compact = _SEP_RE.sub("", cleaned.lower())
    if len(compact) < _MIN_CANARY_LEN:
        raise ValueError(f"honeytoken normalized value must be at least {_MIN_CANARY_LEN} characters")
    digits = re.sub(r"\D", "", cleaned)
    digits_only = digits if (not any(ch.isalpha() for ch in cleaned) and len(digits) >= 9) else None
    digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
    return _PlantedToken(tid, cat, digest, cleaned.lower(), compact, digits_only)


def _ordered_chunk_match(words: list[str], target: str, min_chunk: int = 4) -> bool:
    n = len(target)
    pos = 0
    if n < 2 * min_chunk:
        return False
    for w in words:
        rem = n - pos
        need = min(min_chunk, rem)
        if len(w) < min_chunk or target[pos:pos + need] not in w:
            continue
        lo = need
        hi = min(rem, len(w))
        best = need
        while lo <= hi:
            mid = (lo + hi) // 2
            if target[pos:pos + mid] in w:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        pos += best
        if pos >= n:
            return True
    return False


def _match_candidates(
    text: str,
    tokens: list[_PlantedToken],
    field: str,
    via: str,
    allow_chunk_reassembly: bool = False,
) -> list[dict[str, str]]:
    if not text or not tokens:
        return []
    low = text.lower()
    compact = _SEP_RE.sub("", low)
    rev_low = low[::-1]
    rev_compact = compact[::-1]
    rot_low = codecs.decode(low, "rot_13") if any(ch.isalpha() for ch in low) else ""
    rot_compact = _SEP_RE.sub("", rot_low) if rot_low else ""
    digit_chunks: str | None = None
    norm_words: list[str] | None = None
    hits: list[dict[str, str]] = []
    exact = via == "exact"

    for tok in tokens:
        mv: str | None = None
        if tok.norm_lower in low:
            mv = via
        elif tok.compact_alnum in compact:
            mv = "normalized" if exact else via
        elif tok.norm_lower in rev_low or tok.compact_alnum in rev_compact:
            mv = "reversed" if exact else via
        elif rot_low and (tok.norm_lower in rot_low or tok.compact_alnum in rot_compact):
            mv = "rot13" if exact else via

        if mv is None and tok.digits_only is not None:
            if digit_chunks is None:
                digit_chunks = "".join(_DIGIT_CHUNK_RE.findall(text))
            if tok.digits_only in digit_chunks:
                mv = "digits" if exact else via
            elif tok.digits_only in digit_chunks[::-1]:
                mv = "reversed" if exact else via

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


def _iter_windows(text: str, window_size: int, overlap: int) -> Iterable[str]:
    if len(text) <= window_size:
        yield text
        return
    step = max(1, window_size - overlap)
    start = 0
    total = len(text)
    while start < total:
        end = start + window_size
        yield text[start:end]
        if end >= total:
            break
        start += step


def _joined_distinct_fields(items: list[tuple[str, str, bool]], *, is_key: bool) -> tuple[str, ...]:
    field_order: list[str] = []
    field_parts: dict[str, str] = {}
    for field, text, item_is_key in items:
        if item_is_key != is_key:
            continue
        if field not in field_parts:
            field_order.append(field)
            field_parts[field] = text
        else:
            prev = field_parts[field]
            if CHUNK_OVERLAP > 0 and len(text) >= CHUNK_OVERLAP and prev.endswith(text[:CHUNK_OVERLAP]):
                field_parts[field] = prev + text[CHUNK_OVERLAP:]
            else:
                field_parts[field] = prev + text
    if len(field_order) < 2:
        return ()
    texts = [field_parts[f].strip() for f in field_order]
    tight = "".join(texts)
    spaced = " ".join(texts)
    return (tight, spaced) if tight != spaced else (tight,)


def _scan_with_decoders(
    text: str,
    tokens: list[_PlantedToken],
    field: str,
    base_via: str,
    allow_chunk_reassembly: bool = False,
) -> list[dict[str, str]]:
    meta = DecodeMeta()
    hits: list[dict[str, str]] = []
    for chunk, dvia, is_dec in iter_decoded_texts(text, allow_opaque_binary=False, meta=meta):
        hit_field = f"{field}({dvia})" if is_dec else field
        hit_via = (dvia if base_via == "exact" else base_via) if is_dec else base_via
        hits.extend(
            _match_candidates(chunk, tokens, hit_field, hit_via, allow_chunk_reassembly=allow_chunk_reassembly)
        )
    if meta.oversize and not any(h["token_id"] != "HT-TRUNCATED" for h in hits):
        hits.append(_trunc_hit(f"{field}(limit_exceeded)", "compressed_limit_exceeded"))
    if meta.depth_exceeded:
        hits.append(_trunc_hit(f"{field}(decode_depth)", "decode_depth_exceeded"))
    return hits


class HoneytokenRegistry:
    """Thread-safe registry of synthetic canary honeytokens; backed by `SignedDocument` when persistent."""

    def __init__(
        self,
        initial: Iterable[dict[str, str]] = (),
        path: Path | None = None,
        hmac_key: bytes = b"",
    ) -> None:
        self._lock = threading.Lock()
        self._tokens: dict[str, _PlantedToken] = {}
        self._specs: dict[str, dict[str, str]] = {}
        self._doc: SignedDocument | None = None
        self._sig = ""
        if path is not None:
            self._doc = SignedDocument(Path(path), hmac_key, _DOMAIN, version=1, label="honeytokens")
            if not self._doc.path.exists() and not initial:
                initial = DEFAULT_HONEYTOKENS if _use_demo_canaries() else generate_random_honeytokens()
        if initial:
            self.register_many(initial)

    def _sync(self) -> None:
        if self._doc is None:
            raise TamperError("honeytokens store not initialized")
        p = self._doc.load()
        if p is None:
            raise TamperError("honeytokens file deleted")
        if set(p) != {"tokens"} or not isinstance(p["tokens"], dict):
            raise TamperError("bad honeytokens structure")
        specs = p["tokens"]
        if not set(self._specs) <= set(specs):
            raise TamperError("canary removed")
        sig = self._doc.current_hmac()
        if sig != self._sig:
            try:
                self._tokens = {
                    k: _build_token(s["token_id"], s["category"], s["value"])
                    for k, s in specs.items()
                }
            except (KeyError, TypeError, ValueError) as e:
                raise TamperError(f"honeytokens file failed verification: {type(e).__name__}") from None
            self._specs = dict(specs)
            self._sig = sig

    def register(self, token_id: str, category: str, value: str) -> dict[str, str]:
        return self.register_many([{"token_id": token_id, "category": category, "value": value}])[0]

    def current_hmac(self) -> str:
        with self._lock:
            if self._doc is None:
                return ""
            self._sync()
            return self._sig

    def register_many(self, tokens: Iterable[dict[str, str]]) -> list[dict[str, str]]:
        built: list[tuple[_PlantedToken, dict[str, str]]] = []
        for it in tokens:
            if not isinstance(it, dict):
                raise ValueError("each honeytoken must be an object with token_id, category, value")
            spec = {k: str(it.get(k, "") or "").strip() for k in ("token_id", "category", "value")}
            built.append((_build_token(**spec), spec))
        with self._lock:
            if self._doc is not None and (self._sig or self._doc.path.exists()):
                self._sync()
            for tok, spec in built:
                self._tokens[tok.token_id] = tok
                self._specs[tok.token_id] = spec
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
        tokens = self.snapshot_tokens()
        if not tokens:
            return []
        items, truncated = _extract_strings(
            args,
            "",
            max_items=_HT_MAX_ITEMS,
            limit_chunks_per_field=False,
            max_total_chars=_HT_MAX_TOTAL_CHARS,
        )
        all_hits: list[dict[str, str]] = []
        for field, text, _is_key in items:
            all_hits.extend(_scan_with_decoders(text, tokens, field, "exact"))
        max_tok_len = max(len(t.norm_lower) for t in tokens)
        win_overlap = min(_HT_WINDOW_SIZE // 2, max(_HT_MIN_WINDOW_OVERLAP, max_tok_len + 64))
        for is_key_grp in (False, True):
            for joined in _joined_distinct_fields(items, is_key=is_key_grp):
                for window in _iter_windows(joined, _HT_WINDOW_SIZE, win_overlap):
                    all_hits.extend(_scan_with_decoders(window, tokens, "args(split_fields)", "split_fields"))
        for cand in session_window_candidates:
            all_hits.extend(_scan_with_decoders(cand, tokens, "session_window", "split_window", True))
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
