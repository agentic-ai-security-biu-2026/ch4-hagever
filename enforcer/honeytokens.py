"""Synthetic canary honeytokens with zero-false-positive outbound tripwire scanning.

Raw canary values are NEVER returned in scan hits, exceptions, or audit logs.
"""
from __future__ import annotations

import hashlib
import os
import re
import secrets
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from enforcer.detectors import canonicalize_text, valid_il_id, valid_luhn
from enforcer.known_values import LIMIT, KnownValue, KnownValues, compact
from enforcer.store import Parsed, State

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
_TOKEN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")
_CATEGORY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,47}$")
_MIN_CANARY_LEN = 6
_NOT_SEARCHED = {"token_id": LIMIT, "category": "limit_exceeded", "sha256": "0" * 64}


def _digits(count: int) -> str:
    return "".join(str(secrets.randbelow(10)) for _ in range(count))


def _with_check_digit(prefix: str, is_valid: Callable[[str], bool]) -> str:
    return next(prefix + str(digit) for digit in range(10) if is_valid(prefix + str(digit)))


def generate_random_honeytokens() -> tuple[dict[str, str], ...]:
    card = _with_check_digit("4929" + _digits(11), valid_luhn)
    il_id = _with_check_digit(str(secrets.randbelow(9) + 1) + _digits(7), valid_il_id)
    bban = "012" + _digits(16)
    iban_check = 98 - int(bban + "182100") % 97
    values = {
        "credit_card": "-".join(card[i:i + 4] for i in range(0, 16, 4)),
        "il_id": il_id,
        "api_key": f"sk-canary-{secrets.token_hex(12)}",
        "customer_token": f"CUST-CANARY-{secrets.randbelow(9000) + 1000}-{secrets.token_hex(4).upper()}",
        "iban": f"IL{iban_check:02d}{bban}",
    }
    return tuple({**default, "value": values[default["category"]]} for default in DEFAULT_HONEYTOKENS)


def starting_honeytokens() -> tuple[dict[str, str], ...]:
    """Tokens for a new state folder: random ones, or the published demo set when the operator asks for it."""
    demo = os.environ.get("ENFORCER_DEMO_CANARIES", "").strip().lower() in ("1", "true", "yes", "on")
    return DEFAULT_HONEYTOKENS if demo else generate_random_honeytokens()


@dataclass(frozen=True)
class PlantedToken:
    token_id: str
    category: str
    sha256: str
    value: KnownValue

    def metadata(self) -> dict[str, str]:
        return {"token_id": self.token_id, "category": self.category, "sha256": self.sha256}


def _build_token(token_id: str, category: str, value: str) -> PlantedToken:
    token_id, category = str(token_id or "").strip(), str(category or "").strip()
    if not _TOKEN_ID_RE.fullmatch(token_id):
        raise ValueError("invalid honeytoken token_id")
    if not _CATEGORY_RE.fullmatch(category):
        raise ValueError("invalid honeytoken category")
    text = canonicalize_text(str(value or "").strip())
    if len(text) < _MIN_CANARY_LEN:
        raise ValueError(f"honeytoken value must be at least {_MIN_CANARY_LEN} characters")
    if len(compact(text)) < _MIN_CANARY_LEN:
        raise ValueError(f"honeytoken normalized value must be at least {_MIN_CANARY_LEN} characters")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return PlantedToken(token_id, category, digest, KnownValue(token_id, text))


def _parse_tokens(raw: dict[str, dict[str, str]]) -> tuple[dict[str, PlantedToken], KnownValues]:
    tokens = {token_id: _build_token(**raw[token_id]) for token_id in sorted(raw)}
    return tokens, KnownValues(token.value for token in tokens.values())


class HoneytokenRegistry:
    """Planted canary values. They are secrets, so the event log stores them sealed."""

    def __init__(self, initial: Iterable[dict[str, str]] = (), state: State | None = None) -> None:
        self._state = state or State()
        self._view = Parsed(self._state, "honeytokens", _parse_tokens)
        if initial:
            self.register_many(initial)

    def register(self, token_id: str, category: str, value: str) -> dict[str, str]:
        return self.register_many([{"token_id": token_id, "category": category, "value": value}])[0]

    def register_many(self, tokens: Iterable[dict[str, str]]) -> list[dict[str, str]]:
        built: list[tuple[PlantedToken, dict[str, str]]] = []
        for it in tokens:
            if not isinstance(it, dict):
                raise ValueError("each honeytoken must be an object with token_id, category, value")
            spec = {k: str(it.get(k, "") or "").strip() for k in ("token_id", "category", "value")}
            built.append((_build_token(**spec), spec))
        for token, spec in built:
            self._state.put(("honeytokens", token.token_id), spec)
        return [token.metadata() for token, _ in built]

    def list_metadata(self) -> list[dict[str, str]]:
        return [t.metadata() for t in self.snapshot_tokens()]

    def snapshot_tokens(self) -> list[PlantedToken]:
        return list(self._view.load()[0].values())

    def has_tokens(self) -> bool:
        return bool(self._view.load()[0])

    def scan(self, args: dict[str, Any], session_window_candidates: Sequence[str] = ()) -> list[dict[str, str]]:
        """Report each token found in a call, or that a part of the call could not be searched. Never the value."""
        tokens, known = self._view.load()
        described = {token_id: token.metadata() for token_id, token in tokens.items()}
        return [
            {**described.get(hit.name, _NOT_SEARCHED), "field": hit.field, "via": hit.via}
            for hit in known.scan(args, session_window_candidates)
        ]


def default_honeytoken_registry() -> HoneytokenRegistry:
    return HoneytokenRegistry(DEFAULT_HONEYTOKENS)
