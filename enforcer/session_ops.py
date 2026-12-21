"""Session records: status, grants, tokens, idle lease and revocation, all read from the event log."""
from __future__ import annotations

import time
from typing import Any

from enforcer.store import State
from enforcer.types import Decision, Finding, RuleMatch, SessionState
from enforcer.window import APPROVED

SESSION_FIELDS = {
    "human_approval", "approved_tools", "expires_in_s", "approval_flag", "reviewed_tools", "step_up_auth",
}
_GRANT_KEYS = ("approved_tools", "last_step_up_ts", "approval_flag", "reviewed_tools")
DEFAULT_APPROVAL_S, MAX_APPROVAL_S = 900.0, 8 * 3600.0
_CLOCK_SKEW_S = 5.0
_APPROVAL_HINT = 'name the tools, for example {"approved_tools": ["send_mail"], "expires_in_s": 900}'
_HT_LIMIT_TOKEN_ID = "HT-TRUNCATED"


class SessionError(Exception):
    """A session operation that the current session status does not allow."""

    def __init__(self, status: int, error: str, detail: str = ""):
        super().__init__(error)
        self.status, self.error, self.detail = status, error, detail


def is_active(record: dict[str, Any]) -> bool:
    return record.get("status", "active") == "active" and record.get("ended_at") is None


def _approval(fields: dict[str, Any], now_ts: float) -> dict[str, Any]:
    """Read the approval part of a grant. An approval always names its tools and always ends by itself."""
    approve, tools, lifetime = (fields.get(key) for key in ("human_approval", "approved_tools", "expires_in_s"))
    if approve is False:
        tools = []
    elif not tools and (approve is not None or lifetime is not None):
        raise SessionError(400, "approval_needs_tools", _APPROVAL_HINT)
    if tools is None:
        return {}
    seconds = DEFAULT_APPROVAL_S if lifetime is None else lifetime
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not 0 < seconds <= MAX_APPROVAL_S:
        raise SessionError(400, "invalid_expiry", f"expires_in_s must be above 0 and at most {MAX_APPROVAL_S:.0f}")
    return {"approved_tools": tools, "approved_until": now_ts + seconds if tools else None}


def session_revoke_window(rules: list) -> float | None:
    """Return the shortest idle time that any `session_revoke` law allows."""
    windows = [
        float(rule.within_s) for rule in rules
        if rule.type == "action" and rule.require == "session_revoke" and rule.within_s is not None
    ]
    return min(windows, default=None)


class Sessions:
    """Reads and stages session records. The caller owns the transaction and the audit event."""

    def __init__(self, state: State):
        self._state = state
        self._activity: dict[str, tuple[float, float]] = {}  # sid -> (wall, monotonic) of the last call

    def record(self, sid: str) -> dict[str, Any]:
        return self._state.get("sessions", sid) or {}

    def generation(self, sid: str) -> int:
        return int(self.record(sid).get("generation", 0))

    def compromised(self) -> list[str]:
        records = self._state.section("sessions")
        return sorted(sid for sid, record in records.items() if record["status"] == "compromised")

    def blocked(self, sid: str) -> tuple[str, str] | None:
        """Return (error code, reason) when the session may no longer call tools."""
        record = self.record(sid)
        if is_active(record):
            return None
        if record["status"] == "compromised":
            return "session_revoked", "session_revoked: compromised by honeytoken trip"
        if record["status"] == "revoked":
            return "session_revoked", "session_revoked: session revoked"
        return "session_ended", "session_ended: session has ended"

    def view(self, sid: str, now_ts: float) -> SessionState:
        """Return the session attributes that the engine evaluates, without approvals that have ended."""
        record = self.record(sid)
        active = is_active(record)
        wall, mono = self._activity.get(sid, (None, None))
        walls = [seen for seen in (record.get("last_active_wall") if active else None, wall) if seen is not None]
        grants = dict(record.get("grants", {})) if active else {}
        until, latest = grants.pop("approved_until", None), max([now_ts, *walls])
        if until is None or not latest - _CLOCK_SKEW_S <= now_ts < until:
            grants.pop("approved_tools", None)
        return SessionState(
            session_id=sid, **grants, status=record.get("status", "active"),
            ended_at=record.get("ended_at"), revoked_before_ts=record.get("revoked_before_ts", 0.0),
            lease_until_ts=record.get("lease_until_ts"), last_active_wall=max(walls, default=None),
            last_active_mono=mono,
        )

    def touch(self, sid: str, now_ts: float) -> None:
        """Remember activity. A clock that runs backwards never lowers the high-water mark."""
        with self._state.lock:
            previous = self._activity.get(sid)
            if previous is None or now_ts >= previous[0]:
                self._activity[sid] = (now_ts, time.monotonic())

    def forget(self, sid: str) -> None:
        with self._state.lock:
            self._activity.pop(sid, None)

    def _store(self, sid: str, now_ts: float, **changes: Any) -> dict[str, Any]:
        fresh = {
            "status": "active", "generation": 1, "created_at": now_ts, "ended_at": None, "last_active_wall": now_ts,
            "revoked_before_ts": 0.0, "revoked_generation": 0, "lease_until_ts": None, "grants": {},
        }
        record = {**fresh, **self.record(sid), **changes}
        self._state.put(("sessions", sid), record)
        return record

    def keep_alive(self, sid: str, now_ts: float, window: float | None) -> None:
        """Persist activity with the call that caused it, so an idle lease also expires after a restart."""
        record = self.record(sid)
        if not is_active(record) or (not record and window is None):
            return
        lease = record.get("lease_until_ts") if window is None else now_ts + window
        seen = max(now_ts, record.get("last_active_wall") or now_ts)
        self._store(sid, now_ts, lease_until_ts=lease, last_active_wall=seen)

    def grant(self, sid: str, fields: dict[str, Any], now_ts: float, window: float | None) -> dict[str, Any]:
        """Apply the administrator's grants to a session that is still active, and return them."""
        self._require_active(sid)
        grants = {**self.record(sid).get("grants", {}), **_approval(fields, now_ts)}
        grants.update({key: fields[key] for key in ("approval_flag", "reviewed_tools") if key in fields})
        if "step_up_auth" in fields:
            grants["last_step_up_ts"] = now_ts if fields["step_up_auth"] is True else None
        until = grants.pop("approved_until", None)
        session = SessionState.model_validate({**grants, "session_id": sid})
        grants = {**session.model_dump(include=set(_GRANT_KEYS)), "approved_until": until}
        self._store(sid, now_ts, grants=grants)
        self.keep_alive(sid, now_ts, window)
        return {**session.model_dump(mode="json"), "approved_until": until}

    def _require_active(self, sid: str) -> None:
        if not is_active(self.record(sid)):
            compromised = self.record(sid)["status"] == "compromised"
            raise SessionError(409, "session_compromised" if compromised else "session_ended")

    def issue_token(self, sid: str, token_hash: str, now_ts: float, window: float | None) -> None:
        """Replace the session's token. Warrants of earlier generations stay valid until the session ends."""
        self._require_active(sid)
        self._drop_tokens(sid)
        self._state.put(("tokens", token_hash), sid)
        self._store(sid, now_ts, generation=self.generation(sid) + 1)
        if window is not None:
            self.keep_alive(sid, now_ts, window)

    def end(self, sid: str, now_ts: float, status: str) -> dict[str, Any]:
        """Close the session: its tokens, grants and earlier warrants stop working."""
        previous = self.record(sid)
        self._drop_tokens(sid)
        self._state.put((APPROVED, sid), None)
        return self._store(
            sid, now_ts, status=status, ended_at=now_ts, grants={}, lease_until_ts=None, last_active_wall=now_ts,
            **self._revoke_earlier(previous), revoked_before_ts=max(previous.get("revoked_before_ts", 0.0), now_ts),
        )

    def reset(self, sid: str, now_ts: float, window: float | None) -> None:
        """Start over with a clean session. What was signed for the old one stays revoked."""
        previous = self.record(sid)
        self._drop_tokens(sid)
        for section in ("window", "taint", APPROVED):
            self._state.put((section, sid), None)
        for law_id, buckets in self._state.section("budgets", sid).items():
            if "session" in buckets:  # daily and hourly limits hold for the calendar, not for the session
                self._state.put(("budgets", sid, law_id, "session"), None)
        self._store(
            sid, now_ts, status="active", ended_at=None, grants={}, created_at=now_ts, last_active_wall=now_ts,
            lease_until_ts=None if window is None else now_ts + window, **self._revoke_earlier(previous),
        )

    @staticmethod
    def _revoke_earlier(previous: dict[str, Any]) -> dict[str, int]:
        generation = previous.get("generation", 1)
        revoked = max(previous.get("revoked_generation", 0), generation)
        return {"generation": generation + 1, "revoked_generation": revoked}

    def _drop_tokens(self, sid: str) -> None:
        for token_hash, owner in self._state.section("tokens").items():
            if owner == sid:
                self._state.put(("tokens", token_hash), None)


def decision_deny_meta(decision: Decision) -> tuple[str | None, str | None]:
    if decision.outcome != "deny":
        return None, None
    reasons = [match.reason for match in decision.matched]
    code_scan = any("requirement 'code_scan' not met" in reason for reason in reasons)
    for code in ("session_lease_expired", "session_clock_rollback", "session_ended"):
        if any(code in reason for reason in reasons):
            return ("code_scan_denied" if code_scan else None), code
    err = "code_scan_denied" if code_scan else None
    return err, err


def partition_honeytoken_hits(
    hits: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Separate real planted canary hits from synthetic HT-TRUNCATED capacity-limit hits."""
    real: list[dict[str, Any]] = []
    limits: list[dict[str, Any]] = []
    for hit in hits:
        if hit.get("token_id") == _HT_LIMIT_TOKEN_ID:
            limits.append(hit)
        else:
            real.append(hit)
    return real, limits


def limit_error_code(limit_hits: list[dict[str, Any]]) -> str:
    """Map HT-TRUNCATED hits to the specific capacity-limit denial error code."""
    if any(hit.get("via") == "decode_depth_exceeded" for hit in limit_hits):
        return "decode_depth_exceeded"
    return "payload_limit_exceeded"


def build_limit_match(limit_hits: list[dict[str, Any]]) -> tuple[str, RuleMatch]:
    """Build (error_code, RuleMatch) for a single-call capacity-limit denial without session compromise."""
    err_code = limit_error_code(limit_hits)
    findings = [
        Finding(
            entity=err_code.upper(),
            field=hit["field"],
            score=1.0,
            redacted=f"[{err_code.upper()}]",
            via=hit["via"],
        )
        for hit in limit_hits
    ]
    match = RuleMatch(
        law_id="LIMIT",
        rule_type="data",
        verdict="deny",
        nl="Scanner capacity limit",
        reason=f"scanner limit exceeded: {err_code}",
        findings=findings,
    )
    return err_code, match
