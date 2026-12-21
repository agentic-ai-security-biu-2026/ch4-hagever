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
        self.code = code
        self.message = message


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
    session_generation: int = 0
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

    def issue(
        self,
        call: ToolCall,
        call_hash: str,
        law_ids: list[str],
        escalation_id: str,
        now_ts: float,
        ttl_s: float = MAX_WARRANT_TTL_S,
        *,
        session_generation: int = 0,
    ) -> Warrant:
        if isinstance(now_ts, bool) or not isinstance(now_ts, (int, float)) or not math.isfinite(now_ts):
            raise ValueError("warrant now_ts must be a finite number")
        if isinstance(ttl_s, bool) or not isinstance(ttl_s, (int, float)) or not math.isfinite(ttl_s):
            raise ValueError("warrant ttl_s must be a finite number")
        if not (0 < ttl_s <= MAX_WARRANT_TTL_S):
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
            "session_generation": int(session_generation),
        }
        return Warrant(**payload, hmac_sha256=self._sign(payload))

    @staticmethod
    def _parse_warrant(warrant: Warrant | dict | None) -> Warrant:
        try:
            if isinstance(warrant, Warrant):
                return warrant
            if isinstance(warrant, dict):
                return Warrant.model_validate(warrant)
        except ValidationError:
            raise WarrantError("warrant_invalid", "malformed warrant") from None
        raise WarrantError("warrant_invalid", "missing warrant")

    @staticmethod
    def _check_revocation(
        w: Warrant,
        session_revoked_before: float,
        session_revoked_generation: int,
    ) -> None:
        if not math.isfinite(session_revoked_before):
            raise WarrantError("warrant_session_revoked", "invalid session revocation watermark")
        revoked_gen = session_revoked_generation
        revoked_ts = session_revoked_before
        revoked_by_gen = revoked_gen > 0 and (
            w.session_generation <= revoked_gen or (revoked_ts > 0 and w.issued_at < revoked_ts)
        )
        revoked_by_ts = revoked_gen <= 0 and revoked_ts > 0 and w.issued_at <= revoked_ts
        if revoked_by_gen or revoked_by_ts:
            raise WarrantError("warrant_session_revoked", "warrant was issued before session revocation")

    def _consume_id(self, warrant_id: str, expires_at: float, cutoff: float) -> None:
        with self._lock:
            state = self._store.load() if self._store is not None else None
            raw_spent = state["spent_warrants"] if state is not None else self._spent
            spent = {wid: float(exp) for wid, exp in raw_spent.items()}
            if warrant_id in spent:
                raise WarrantError("warrant_replayed", "warrant already used")
            pruned = {wid: exp for wid, exp in spent.items() if exp >= cutoff}
            pruned[warrant_id] = expires_at
            if state is not None and self._store is not None:
                state["spent_warrants"] = pruned
                self._store.save(state)
            else:
                self._spent = pruned

    def verify_and_consume(
        self,
        warrant: Warrant | dict | None,
        expected_call_hash: str,
        now_ts: float,
        session_revoked_before: float = 0.0,
        session_revoked_generation: int = 0,
    ) -> Warrant:
        """Verify HMAC, TTL/expiry, call_hash binding, revocation watermark, and single-use replay protection."""
        w = self._parse_warrant(warrant)
        if isinstance(now_ts, bool) or not isinstance(now_ts, (int, float)) or not math.isfinite(now_ts):
            raise WarrantError("warrant_invalid", "invalid timestamp")

        sig_payload = w.model_dump(mode="json", exclude={"hmac_sha256"})
        if not hmac.compare_digest(w.hmac_sha256, self._sign(sig_payload)):
            raise WarrantError("warrant_invalid", "warrant signature mismatch")

        ttl = w.expires_at - w.issued_at
        now_f = float(now_ts)
        finite_ts = math.isfinite(w.issued_at) and math.isfinite(w.expires_at)
        if not finite_ts or not (0 < ttl <= MAX_WARRANT_TTL_S + 1e-6):
            raise WarrantError("warrant_invalid", "warrant TTL out of bounds")
        if now_f > w.expires_at or now_f < w.issued_at - _CLOCK_SKEW_S:
            raise WarrantError("warrant_expired", "warrant expired or not yet valid")
        if not hmac.compare_digest(w.call_hash, expected_call_hash):
            raise WarrantError("warrant_call_mismatch", "warrant call_hash does not match call")

        self._check_revocation(w, session_revoked_before, session_revoked_generation)
        self._consume_id(w.warrant_id, w.expires_at, now_f - _CLOCK_SKEW_S)
        return w
