"""Signed single-use HMAC-SHA256 escalation warrants (TTL <= 5 min). Stdlib + Pydantic only, fail-closed."""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import secrets
import threading
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from enforcer.types import ToolCall

if TYPE_CHECKING:
    from enforcer.store import RuntimeStateStore

MAX_WARRANT_TTL_S = 300.0
_CLOCK_SKEW_S = 5.0
_DOMAIN = b"warrant:v1:"


class WarrantError(Exception):
    """Typed fail-closed error raised when warrant verification or consumption fails."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


class Warrant(BaseModel):
    """Single-use, call-bound, time-limited HMAC-SHA256 approval warrant."""
    model_config = ConfigDict(extra="forbid")

    warrant_id: str = Field(min_length=1, max_length=128)
    escalation_id: str = Field(min_length=1, max_length=128)
    call_hash: str = Field(min_length=64, max_length=64)
    tool: str = Field(min_length=1, max_length=128)
    session_id: str = Field(min_length=1, max_length=128)
    law_ids: list[str] = Field(default_factory=list)
    issued_at: float
    expires_at: float
    hmac_sha256: str = Field(min_length=64, max_length=64)


class WarrantAuthority:
    """Issues, verifies, and atomically consumes single-use HMAC warrants (optionally backed by RuntimeStateStore)."""

    def __init__(self, hmac_key: bytes, runtime_store: RuntimeStateStore | None = None):
        if not hmac_key:
            raise ValueError("empty HMAC key")
        self._key = hmac_key
        self._store = runtime_store
        self._lock = threading.Lock()
        self._spent: dict[str, float] = {}

    def _sign(self, payload: dict) -> str:
        msg = _DOMAIN + json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        return hmac.new(self._key, msg, hashlib.sha256).hexdigest()

    def issue(self, call: ToolCall, call_hash: str, law_ids: list[str], escalation_id: str,
              now_ts: float, ttl_s: float = MAX_WARRANT_TTL_S) -> Warrant:
        if not isinstance(ttl_s, (int, float)) or isinstance(ttl_s, bool) or not math.isfinite(ttl_s):
            raise ValueError("warrant ttl_s must be a finite number")
        if ttl_s <= 0 or ttl_s > MAX_WARRANT_TTL_S:
            raise ValueError(f"warrant ttl_s must be in (0, {MAX_WARRANT_TTL_S}], got {ttl_s}")
        issued_at = float(now_ts)
        payload = {
            "warrant_id": f"W-{secrets.token_hex(12)}",
            "escalation_id": escalation_id,
            "call_hash": call_hash,
            "tool": call.tool,
            "session_id": call.session_id,
            "law_ids": list(law_ids),
            "issued_at": issued_at,
            "expires_at": issued_at + float(ttl_s),
        }
        return Warrant(**payload, hmac_sha256=self._sign(payload))

    def verify_and_consume(self, warrant: Warrant | dict | None, expected_call_hash: str, now_ts: float) -> Warrant:
        """Verify HMAC, TTL/expiry, call_hash binding, and single-use replay protection atomically."""
        if isinstance(warrant, Warrant):
            w = warrant
        elif isinstance(warrant, dict):
            try:
                w = Warrant.model_validate(warrant)
            except ValidationError:
                raise WarrantError("warrant_invalid", "malformed warrant") from None
        else:
            raise WarrantError("warrant_invalid", "missing warrant")

        if not hmac.compare_digest(w.hmac_sha256, self._sign(w.model_dump(mode="json", exclude={"hmac_sha256"}))):
            raise WarrantError("warrant_invalid", "warrant signature mismatch")
        ttl = w.expires_at - w.issued_at
        if not (math.isfinite(w.issued_at) and math.isfinite(w.expires_at)) or ttl <= 0 or ttl > MAX_WARRANT_TTL_S + 1e-6:
            raise WarrantError("warrant_invalid", "warrant TTL out of bounds")
        now_f = float(now_ts)
        if now_f > w.expires_at or now_f < w.issued_at - _CLOCK_SKEW_S:
            raise WarrantError("warrant_expired", "warrant expired or not yet valid")
        if not hmac.compare_digest(w.call_hash, expected_call_hash):
            raise WarrantError("warrant_call_mismatch", "warrant call_hash does not match call")

        cutoff = now_f - _CLOCK_SKEW_S
        with self._lock:
            if self._store is not None:
                state = self._store.load()
                spent = {wid: float(exp) for wid, exp in state["spent_warrants"].items()}
                if w.warrant_id in spent:
                    raise WarrantError("warrant_replayed", "warrant already used")
                state["spent_warrants"] = {**{wid: exp for wid, exp in spent.items() if exp >= cutoff},
                                           w.warrant_id: w.expires_at}
                self._store.save(state)
            else:
                if w.warrant_id in self._spent:
                    raise WarrantError("warrant_replayed", "warrant already used")
                self._spent = {**{wid: exp for wid, exp in self._spent.items() if exp >= cutoff},
                               w.warrant_id: w.expires_at}
        return w
