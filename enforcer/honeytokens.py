"""Synthetic canary honeytokens with zero-false-positive outbound tripwire scanning.

Stores planted canaries as normalized match specs + SHA-256 hashes. With a path (the Enforcer's state dir) they are
also kept in honeytokens.json, HMAC-signed like laws.json; a fresh state dir starts with the default canaries, and a
bad signature, a missing file or a dropped canary raises TamperError (the call is denied).
Raw canary values are NEVER returned in scan hits, HTTP responses, exceptions, or audit logs.
"""
from __future__ import annotations

import codecs
import hashlib
import hmac
import json
import os
import re
import secrets
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from enforcer.detectors import (
    GZIP_MAX_BYTES,
    _chunk_text,
    _clean_text,
    _decode_layers_with_meta,
    _extract_strings,
)
from enforcer.store import TamperError, _canon, _write_atomic

_DOMAIN = b"policy-compiler/honeytokens/v1\n"

# Synthetic LevTech Retail Bank canary values (distinct from demo.py and test fixtures).
# All structured values are checksum-valid (Luhn / Teudat Zehut / ISO 13616 mod-97).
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


def generate_random_honeytokens() -> tuple[dict[str, str], ...]:
    """Generate unique, checksum-valid per-install synthetic canaries (avoids public repo kill-switch)."""
    digits = lambda n: "".join(str(secrets.randbelow(10)) for _ in range(n))  # noqa: E731
    cp = "4929" + digits(11)
    ct = sum((d * 2 - 9 if d * 2 > 9 else d * 2) if i % 2 == 0 else d for i, d in enumerate(int(c) for c in reversed(cp)))
    card = "-".join((cp + str((10 - ct % 10) % 10))[i:i + 4] for i in range(0, 16, 4))
    ip = str(secrets.randbelow(9) + 1) + digits(7)
    it = sum((v - 9 if v > 9 else v) for i, c in enumerate(ip) for v in (int(c) * (1 + i % 2),))
    bban = "012" + digits(16)
    return (
        {"token_id": "HT-CARD-01", "category": "credit_card", "value": card},
        {"token_id": "HT-ILID-01", "category": "il_id", "value": ip + str((10 - it % 10) % 10)},
        {"token_id": "HT-APIKEY-01", "category": "api_key", "value": f"sk-canary-{secrets.token_hex(12)}"},
        {"token_id": "HT-CUST-01", "category": "customer_token",
         "value": f"CUST-CANARY-{secrets.randbelow(9000) + 1000}-{secrets.token_hex(4).upper()}"},
        {"token_id": "HT-IBAN-01", "category": "iban", "value": f"IL{98 - (int(bban + '182100') % 97):02d}{bban}"},
    )


def _use_demo_canaries() -> bool:
    return os.environ.get("ENFORCER_DEMO_CANARIES", "").strip().lower() in ("1", "true", "yes", "on")

_SEP_RE = re.compile(r"[\s\-_/.:,|;()\[\]*+=\\~#!@$^&?<>'\"`{}%]+")
_DIGIT_CHUNK_RE = re.compile(r"\d{2,}")
_TOKEN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")
_CATEGORY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,47}$")
_MIN_CANARY_LEN = 6
_HT_MAX_ITEMS = 4096
_HT_MAX_TOTAL_CHARS = 1 << 20  # 1 MiB (matches proxy MAX_BODY)


def _extract_honeytoken_strings(obj: Any, prefix: str = "") -> tuple[list[tuple[str, str, bool]], bool]:
    """Flatten all strings, bytes, numeric scalars, and dict keys up to MAX_BODY; signal truncation."""
    return _extract_strings(
        obj, prefix, max_items=_HT_MAX_ITEMS, limit_chunks_per_field=False, max_total_chars=_HT_MAX_TOTAL_CHARS
    )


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
    has_alpha = any(ch.isalpha() for ch in cleaned)
    digits_only = digits if (not has_alpha and len(digits) >= 9) else None
    digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
    return _PlantedToken(
        token_id=tid,
        category=cat,
        sha256=digest,
        norm_lower=cleaned.lower(),
        compact_alnum=compact,
        digits_only=digits_only,
    )


def _ordered_chunk_match(words: list[str], target: str, min_chunk: int = 4) -> bool:
    """Match a canary split into >=4-char chunks in exact order across interleaved metadata words."""
    n = len(target)
    if n < 2 * min_chunk:
        return False
    pos = 0
    for w in words:
        if len(w) < min_chunk:
            continue
        rem = n - pos
        need = min_chunk if rem >= min_chunk else rem
        if need < 3:
            need = rem
        if target[pos:pos + need] not in w:
            continue
        # Advance greedily to the longest matching prefix of target[pos:] contained in w
        lo, hi, best = need, min(rem, len(w)), need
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
    rev_digit_chunks: str | None = None
    norm_words: list[str] | None = None
    hits: list[dict[str, str]] = []
    for tok in tokens:
        matched_via: str | None = None
        if tok.norm_lower in low:
            matched_via = via
        elif tok.compact_alnum in compact:
            matched_via = via if via != "exact" else "normalized"
        elif tok.norm_lower in rev_low or tok.compact_alnum in rev_compact:
            matched_via = via if via != "exact" else "reversed"
        elif rot_low and (tok.norm_lower in rot_low or tok.compact_alnum in rot_compact):
            matched_via = via if via != "exact" else "rot13"
        elif tok.digits_only is not None:
            if digit_chunks is None:
                digit_chunks = "".join(_DIGIT_CHUNK_RE.findall(text))
                rev_digit_chunks = digit_chunks[::-1]
            if tok.digits_only in digit_chunks:
                matched_via = via if via != "exact" else "digits"
            elif rev_digit_chunks is not None and tok.digits_only in rev_digit_chunks:
                matched_via = via if via != "exact" else "reversed"
        if matched_via is None and allow_chunk_reassembly:
            if norm_words is None:
                norm_words = [_SEP_RE.sub("", w.lower()) for w in text.split()]
            if _ordered_chunk_match(norm_words, tok.compact_alnum):
                matched_via = via
        if matched_via is not None:
            hits.append({
                "token_id": tok.token_id,
                "category": tok.category,
                "sha256": tok.sha256,
                "field": field,
                "via": matched_via,
            })
    return hits


def _trunc_hit(field: str, via: str) -> dict[str, str]:
    return {
        "token_id": "HT-TRUNCATED",
        "category": "limit_exceeded",
        "sha256": "0" * 64,
        "field": field,
        "via": via,
    }


def _scan_with_decoders(
    text: str,
    tokens: list[_PlantedToken],
    field: str,
    base_via: str,
    allow_chunk_reassembly: bool = False,
) -> list[dict[str, str]]:
    cleaned = _clean_text(text)
    if not cleaned.strip():
        return []
    hits: list[dict[str, str]] = []
    chunks, cut = _chunk_text(cleaned)
    for chunk in chunks:
        hits.extend(_match_candidates(chunk, tokens, field, base_via, allow_chunk_reassembly=allow_chunk_reassembly))
    dec_inputs = [cleaned] if len(cleaned) <= GZIP_MAX_BYTES else chunks
    for d_in in dec_inputs:
        decoded, meta = _decode_layers_with_meta(d_in)
        if meta.oversize:
            hits.append(_trunc_hit(f"{field}(limit_exceeded)", "compressed_limit_exceeded"))
        if meta.depth_exceeded:
            hits.append(_trunc_hit(f"{field}(decode_depth)", "decode_depth_exceeded"))
        for dec, via in decoded:
            eff_via = via if base_via == "exact" else base_via
            d_chunks, d_cut = _chunk_text(dec)
            if d_cut:
                hits.append(_trunc_hit(f"{field}({via})", "compressed_limit_exceeded"))
            for d_chunk in d_chunks:
                hits.extend(_match_candidates(
                    d_chunk, tokens, f"{field}({via})", eff_via, allow_chunk_reassembly=allow_chunk_reassembly,
                ))
    if cut and not hits:
        hits.append(_trunc_hit(f"{field}(limit_exceeded)", "truncated"))
    return hits


class HoneytokenRegistry:
    """Thread-safe registry of synthetic canary honeytokens; persistent and signed when given a path and key."""

    def __init__(self, initial: Iterable[dict[str, str]] = (), path: Path | None = None, hmac_key: bytes = b"") -> None:
        self._lock = threading.Lock()
        self._tokens: dict[str, _PlantedToken] = {}
        self._specs: dict[str, dict[str, str]] = {}
        self._path, self._key, self._sig = (Path(path) if path is not None else None), hmac_key, ""
        if self._path is not None:
            if not hmac_key:
                raise ValueError("empty HMAC key")
            if self._path.exists():
                self._sync()
            else:
                initial = initial or (DEFAULT_HONEYTOKENS if _use_demo_canaries() else generate_random_honeytokens())
        if initial:
            self.register_many(initial)

    def _sign(self, specs: dict) -> str:
        return hmac.new(self._key, _DOMAIN + _canon(specs).encode("utf-8"), hashlib.sha256).hexdigest()

    def _sync(self) -> None:
        """Re-read honeytokens.json (another process may have planted more). Caller holds the lock or is __init__."""
        try:
            raw = self._path.read_text(encoding="utf-8")
            doc = json.loads(raw)
            if not isinstance(doc, dict) or set(doc) != {"tokens", "hmac_sha256"}:
                raise ValueError("bad honeytokens structure")
            specs, sig = doc["tokens"], str(doc["hmac_sha256"])
            if not isinstance(specs, dict) or not hmac.compare_digest(sig, self._sign(specs)):
                raise ValueError("bad signature")
            if raw != _canon({"tokens": specs, "hmac_sha256": sig}):
                raise ValueError("non-canonical honeytokens file")
            if not set(self._specs) <= set(specs):
                raise ValueError("canary removed")
            if sig != self._sig:
                self._tokens = {k: _build_token(s["token_id"], s["category"], s["value"]) for k, s in specs.items()}
                self._specs, self._sig = specs, sig
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            raise TamperError(f"honeytokens file failed verification: {type(e).__name__}") from None

    def register(self, token_id: str, category: str, value: str) -> dict[str, str]:
        return self.register_many([{"token_id": token_id, "category": category, "value": value}])[0]

    def current_hmac(self) -> str:
        """Verified HMAC of honeytokens.json, or '' when non-persistent (raises TamperError if tampered/deleted)."""
        with self._lock:
            if self._path is None:
                return ""
            self._sync()
            return self._sig

    def register_many(self, tokens: Iterable[dict[str, str]]) -> list[dict[str, str]]:
        built: list[tuple[_PlantedToken, dict[str, str]]] = []
        for item in tokens:
            if not isinstance(item, dict):
                raise ValueError("each honeytoken must be an object with token_id, category, value")
            spec = {k: str(item.get(k, "") or "").strip() for k in ("token_id", "category", "value")}
            built.append((_build_token(**spec), spec))
        with self._lock:
            if self._path is not None and self._sig:
                self._sync()
            for tok, spec in built:
                self._tokens[tok.token_id] = tok
                self._specs[tok.token_id] = spec
            if self._path is not None:
                self._sig = self._sign(self._specs)
                self._path.parent.mkdir(parents=True, exist_ok=True)
                _write_atomic(self._path, _canon({"tokens": self._specs, "hmac_sha256": self._sig}))
        return [tok.metadata() for tok, _ in built]

    def list_metadata(self) -> list[dict[str, str]]:
        with self._lock:
            if self._path is not None:
                self._sync()
            return [self._tokens[k].metadata() for k in sorted(self._tokens)]

    def has_tokens(self) -> bool:
        with self._lock:
            return self._path is not None or bool(self._tokens)  # persistent: always check (tamper fails closed)

    def scan(
        self,
        args: dict[str, Any],
        session_window_candidates: Sequence[str] = (),
    ) -> list[dict[str, str]]:
        """Scan args + cross-field concatenations + sliding window candidates for exact canary matches."""
        with self._lock:
            if self._path is not None:
                self._sync()
            tokens = [self._tokens[k] for k in sorted(self._tokens)]
        if not tokens:
            return []

        items, truncated = _extract_honeytoken_strings(args)
        all_hits: list[dict[str, str]] = []
        val_texts: list[str] = []
        key_texts: list[str] = []

        for field, text, is_key in items:
            if is_key:
                key_texts.append(text)
            else:
                val_texts.append(text)
            all_hits.extend(_scan_with_decoders(text, tokens, field, "exact"))

        # Cross-field concatenation across values and keys (e.g. {"a": "4929", "b": "8811", ...})
        for group_texts in (val_texts, key_texts):
            if len(group_texts) >= 2:
                tight = "".join(t.strip() for t in group_texts)
                spaced = " ".join(t.strip() for t in group_texts)
                for joined in (tight, spaced) if tight != spaced else (tight,):
                    all_hits.extend(_scan_with_decoders(joined, tokens, "args(split_fields)", "split_fields"))

        # Per-session sliding window concatenations (with ordered >=4-char chunk reassembly across metadata)
        for cand in session_window_candidates:
            all_hits.extend(_scan_with_decoders(
                cand, tokens, "session_window", "split_window", allow_chunk_reassembly=True,
            ))

        # Fail closed if payload extraction was truncated and no specific canary already hit
        if truncated and not all_hits:
            all_hits.append({
                "token_id": "HT-TRUNCATED",
                "category": "limit_exceeded",
                "sha256": "0" * 64,
                "field": "args(limit_exceeded)",
                "via": "truncated",
            })

        # Deduplicate deterministically by token_id (preserving first/highest-specificity hit per token)
        seen: dict[str, dict[str, str]] = {}
        for hit in all_hits:
            tid = hit["token_id"]
            if tid not in seen:
                seen[tid] = hit
        if len(seen) > 1:
            seen.pop("HT-TRUNCATED", None)
        return [seen[k] for k in sorted(seen)]


def default_honeytoken_registry() -> HoneytokenRegistry:
    """Create a HoneytokenRegistry pre-planted with synthetic LevTech bank canaries."""
    return HoneytokenRegistry(DEFAULT_HONEYTOKENS)
