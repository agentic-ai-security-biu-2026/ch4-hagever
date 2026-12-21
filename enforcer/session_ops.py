"""Session lifecycle, honeytoken-limit partitioning, and RAM transaction helpers for Enforcer."""
from __future__ import annotations

from typing import Any

from enforcer.types import Decision, Finding, RuleMatch

SESSION_FIELDS = {"human_approval", "approved_tools", "approval_flag", "reviewed_tools", "step_up_auth"}
_GRANT_KEYS = ("human_approval", "approved_tools", "last_step_up_ts", "approval_flag", "reviewed_tools")
_HT_LIMIT_TOKEN_ID = "HT-TRUNCATED"


def _max_wall(prev: Any, ts: float) -> float:
    return float(ts) if prev is None else max(float(prev), float(ts))


def _default_grants() -> dict[str, Any]:
    return {
        "human_approval": False,
        "approved_tools": [],
        "last_step_up_ts": None,
        "approval_flag": False,
        "reviewed_tools": [],
    }


def _grants_from_dict(raw: dict[str, Any] | None) -> dict[str, Any]:
    defaults = _default_grants()
    if not isinstance(raw, dict):
        return defaults
    result: dict[str, Any] = {}
    for key, default in defaults.items():
        if key in raw:
            value = raw[key]
            result[key] = list(value) if isinstance(value, list) else value
        else:
            result[key] = default
    return result


def _session_rec(
    now_ts: float,
    *,
    status: str = "active",
    generation: int = 1,
    ended_at: float | None = None,
    revoked_before_ts: float = 0.0,
    revoked_generation: int = 0,
    lease_until_ts: float | None = None,
    grants: dict[str, Any] | None = None,
    last_active_wall: float | None = None,
    created_at: float | None = None,
) -> dict[str, Any]:
    return {
        "status": status,
        "generation": int(generation),
        "created_at": float(now_ts if created_at is None else created_at),
        "ended_at": ended_at,
        "last_active_wall": _max_wall(last_active_wall, now_ts),
        "revoked_before_ts": float(revoked_before_ts),
        "revoked_generation": int(revoked_generation),
        "lease_until_ts": None if lease_until_ts is None else float(lease_until_ts),
        "grants": _grants_from_dict(grants),
    }


def _min_session_revoke_window(rules: list) -> float | None:
    windows = [
        float(rule.within_s)
        for rule in rules
        if getattr(rule, "type", None) == "action"
        and getattr(rule, "require", None) == "session_revoke"
        and getattr(rule, "within_s", None) is not None
    ]
    return min(windows) if windows else None


def _decision_deny_meta(decision: Decision) -> tuple[str | None, str | None]:
    if decision.outcome != "deny":
        return None, None
    reasons = [match.reason for match in decision.matched]
    code_scan = any("requirement 'code_scan' not met" in reason for reason in reasons)
    for code in ("session_lease_expired", "session_clock_rollback", "session_ended"):
        if any(code in reason for reason in reasons):
            return ("code_scan_denied" if code_scan else None), code
    err = "code_scan_denied" if code_scan else None
    return err, err


def _strip_session_entries(state: dict[str, dict[str, Any]], sid: str, *, full_reset: bool) -> bool:
    """Revoke session tokens and vault handle metadata; erase security history only on full_reset=True."""
    changed = False
    kept_tokens = {k: v for k, v in state["session_token_hashes"].items() if v != sid}
    if len(kept_tokens) != len(state["session_token_hashes"]):
        changed = True
    state["session_token_hashes"] = kept_tokens
    kept_vault = {k: v for k, v in state["vault_meta"].items() if v.get("session_id") != sid}
    if len(kept_vault) != len(state["vault_meta"]):
        changed = True
    state["vault_meta"] = kept_vault
    if not full_reset:
        return changed
    for section in ("window", "session_taint"):
        if state[section].pop(sid, None) is not None:
            changed = True
    if state["budgets"].pop(sid, None) is not None:
        changed = True
    return changed


def session_block_info(rec: dict[str, Any] | None, is_comp: bool) -> tuple[str, str] | None:
    """Return (error_code, reason) when a session is compromised, revoked, or ended."""
    if is_comp:
        return "session_revoked", "session_revoked: compromised by honeytoken trip"
    if not rec:
        return None
    status = str(rec.get("status", "active"))
    if status == "compromised":
        return "session_revoked", "session_revoked: compromised by honeytoken trip"
    if status == "revoked":
        return "session_revoked", "session_revoked: session revoked"
    if status == "ended" or rec.get("ended_at") is not None:
        return "session_ended", "session_ended: session has ended"
    return None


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


def touch_activity(activity: dict[str, tuple[float, float]], sid: str, now_ts: float, mono_now: float) -> None:
    """Advance (wall, mono) strictly monotonically so clock rollback never lowers the high-water mark."""
    now_f = float(now_ts)
    prev = activity.get(sid)
    if prev is not None and now_f < prev[0]:
        return
    activity[sid] = (now_f, mono_now)


def clear_vault_handles(vault: Any, sid: str) -> None:
    """Drop RAM vault handle values and reverse-index entries for sid without erasing session_taint."""
    with vault._lock:
        for key in [k for k in vault._ram if k[0] == sid]:
            vault._ram.pop(key, None)
        for rev_key in [k for k in vault._rev if k[0] == sid]:
            vault._rev.pop(rev_key, None)


def snapshot_enforcer_ram(enforcer: Any) -> dict[str, Any]:
    """Capture mutable in-memory security state so failed transactions roll back RAM alongside disk."""
    with enforcer.lock:
        activity = dict(enforcer._session_activity)
        compromised = set(enforcer.compromised_sessions)
    with enforcer.vault._lock:
        ram = dict(enforcer.vault._ram)
        rev = {k: set(v) for k, v in enforcer.vault._rev.items()}
    return {
        "activity": activity,
        "compromised": compromised,
        "vault_ram": ram,
        "vault_rev": rev,
    }


def restore_enforcer_ram(enforcer: Any, snap: dict[str, Any]) -> None:
    """Restore mutable in-memory security state captured by snapshot_enforcer_ram()."""
    with enforcer.lock:
        enforcer._session_activity = dict(snap["activity"])
        enforcer.compromised_sessions = set(snap["compromised"])
    with enforcer.vault._lock:
        enforcer.vault._ram = dict(snap["vault_ram"])
        enforcer.vault._rev = {k: set(v) for k, v in snap["vault_rev"].items()}
