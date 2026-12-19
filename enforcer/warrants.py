"""Signed single-use HMAC-SHA256 escalation warrants (TTL <= 5 min). Stdlib + Pydantic only, fail-closed."""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import secrets
import threading
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from enforcer.store import TamperError, _canon as _store_canon, _write_atomic
from enforcer.types import ToolCall

MAX_WARRANT_TTL_S = 300.0
_CLOCK_SKEW_S = 5.0
_DOMAIN = b"warrant:v1:"
_SPENT_DOMAIN = b"warrants-spent:v1:"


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
    hmac_sha256: str = Field(min_length=64, max_length=64)


def _canon(obj: dict) -> bytes:
    return _DOMAIN + json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


class WarrantAuthority:
    """Issues, verifies, and atomically consumes single-use HMAC warrants (optionally persisted to disk)."""

    def __init__(self, hmac_key: bytes, path: Path | None = None):
        if not hmac_key:
            raise ValueError("empty HMAC key")
        self._key = hmac_key
        self._path = Path(path) if path is not None else None
        self._lock = threading.Lock()
        self._spent: dict[str, float] = {}
        self._sig: str = ""
        if self._path is not None and self._path.exists():
            self._sync_locked()

    def _sign_spent(self, spent: dict[str, float]) -> str:
        msg = _SPENT_DOMAIN + _store_canon({"version": 1, "spent": spent}).encode("utf-8")
        return hmac.new(self._key, msg, hashlib.sha256).hexdigest()

    def _sync_locked(self) -> None:
        if self._path is None:
            return
        if not self._path.exists():
            if self._sig:
                raise TamperError("warrants file deleted")
            return
        try:
            raw = self._path.read_text(encoding="utf-8")
            doc = json.loads(raw)
            if not isinstance(doc, dict) or set(doc) != {"version", "spent", "hmac_sha256"} or doc.get("version") != 1:
                raise ValueError("bad version or extra keys")
            spent_raw = doc["spent"]
            sig = str(doc["hmac_sha256"])
            if not isinstance(spent_raw, dict):
                raise ValueError("bad spent map")
            spent = {str(k): float(v) for k, v in sorted(spent_raw.items())}
            if not hmac.compare_digest(sig, self._sign_spent(spent)):
                raise ValueError("bad signature")
            if raw != _store_canon({"version": 1, "spent": spent, "hmac_sha256": sig}):
                raise ValueError("non-canonical warrants file")
            if sig != self._sig:
                self._spent = spent
                self._sig = sig
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise TamperError(f"warrants file failed verification: {type(e).__name__}") from None

    def current_hmac(self) -> str:
        """Verified HMAC of warrants_spent.json, or '' when absent (raises TamperError if tampered/deleted)."""
        with self._lock:
            self._sync_locked()
            return self._sig if (self._path is not None and self._path.exists()) else ""

    def _save_locked(self) -> None:
        if self._path is None:
            return
        ordered = {k: self._spent[k] for k in sorted(self._spent)}
        sig = self._sign_spent(ordered)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        _write_atomic(self._path, _store_canon({"version": 1, "spent": ordered, "hmac_sha256": sig}))
        self._sig = sig

    def _sign(self, payload: dict) -> str:
        return hmac.new(self._key, _canon(payload), hashlib.sha256).hexdigest()

    def issue(
        self,
        call: ToolCall,
        call_hash: str,
        law_ids: list[str],
        escalation_id: str,
        now_ts: float,
        ttl_s: float = MAX_WARRANT_TTL_S,
    ) -> Warrant:
        if not isinstance(ttl_s, (int, float)) or isinstance(ttl_s, bool) or not math.isfinite(ttl_s):
            raise ValueError("warrant ttl_s must be a finite number")
        if ttl_s <= 0 or ttl_s > MAX_WARRANT_TTL_S:
            raise ValueError(f"warrant ttl_s must be in (0, {MAX_WARRANT_TTL_S}], got {ttl_s}")
        issued_at = float(now_ts)
        expires_at = issued_at + float(ttl_s)
        payload = {
            "warrant_id": f"W-{secrets.token_hex(12)}",
            "escalation_id": escalation_id,
            "call_hash": call_hash,
            "tool": call.tool,
            "session_id": call.session_id,
            "law_ids": list(law_ids),
            "issued_at": issued_at,
            "expires_at": expires_at,
        }
        return Warrant(**payload, hmac_sha256=self._sign(payload))

    def verify_and_consume(
        self,
        warrant: Warrant | dict | None,
        expected_call_hash: str,
        now_ts: float,
    ) -> Warrant:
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

        payload = w.model_dump(mode="json", exclude={"hmac_sha256"})
        expected_sig = self._sign(payload)
        if not hmac.compare_digest(w.hmac_sha256, expected_sig):
            raise WarrantError("warrant_invalid", "warrant signature mismatch")

        ttl = w.expires_at - w.issued_at
        if not (math.isfinite(w.issued_at) and math.isfinite(w.expires_at)) or ttl <= 0 or ttl > MAX_WARRANT_TTL_S + 1e-6:
            raise WarrantError("warrant_invalid", "warrant TTL out of bounds")

        now_f = float(now_ts)
        if now_f > w.expires_at or now_f < w.issued_at - _CLOCK_SKEW_S:
            raise WarrantError("warrant_expired", "warrant expired or not yet valid")

        if not hmac.compare_digest(w.call_hash, expected_call_hash):
            raise WarrantError("warrant_call_mismatch", "warrant call_hash does not match call")

        with self._lock:
            self._sync_locked()
            if w.warrant_id in self._spent:
                raise WarrantError("warrant_replayed", "warrant already used")
            # Prune warrants well past expiry so the spent ledger stays compact
            cutoff = now_f - _CLOCK_SKEW_S
            self._spent = {wid: exp for wid, exp in self._spent.items() if exp >= cutoff}
            self._spent[w.warrant_id] = w.expires_at
            self._save_locked()
        return w

    def reset(self) -> None:
        with self._lock:
            self._spent.clear()
            self._save_locked()
