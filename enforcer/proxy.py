"""Police Proxy: local fail-closed HTTP server between the agent and its tools.

The agent token may only call POST /tools/call and POST /mcp. The admin token may only use /admin/*.
All 4 persistent stores, audit.jsonl, and optional WitnessHead are verified through StateManager.verify_all().
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sys
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from pydantic import ValidationError

from enforcer.budgets import BudgetLedger
from enforcer.detectors import Detector, SECRET_HINT_RE, _clean_text, decode_layers, has_secret_value
from enforcer.engine import (
    LawIndex,
    _is_code_exec_tool,
    _is_outbound,
    _is_write_file_tool,
    _match_key,
    evaluate,
    evaluate_response,
    matching_budget_rules,
)
from enforcer.honeytokens import HoneytokenRegistry, _build_token
from enforcer.mcp_plugin import _OPENER, UpstreamMCPClient, UpstreamMCPError, _validate_upstream_url, handle_jsonrpc
from enforcer.registry import DroppedSuggestedCategoriesError, resolve_tool
from enforcer.store import StateManager, TamperError
from enforcer.types import Decision, Finding, RuleMatch, SessionState, ToolCall
from enforcer.vault import DataVault
from enforcer.warrants import MAX_WARRANT_TTL_S, WarrantAuthority, WarrantError
from enforcer.window import SessionWindow, extract_outbound_texts
from parser import infer
from parser.export_openshell import to_openshell_yaml
from parser.readback import readback
from parser.schema import DataRule

NAME_PII = ("CREDIT_CARD", "IL_ID", "IBAN_CODE", "EMAIL_ADDRESS", "PHONE_NUMBER")
REDACTED_TOOL_LABEL = "[REDACTED:tool_name]"
MAX_BODY, MAX_PENDING_ESCALATIONS, MAX_PENDING_PER_SESSION, MAX_DRAFTS = 1 << 20, 64, 16, 256
SESSION_FIELDS = {"human_approval", "approved_tools", "approval_flag", "reviewed_tools", "step_up_auth"}
_GRANT_KEYS = ("human_approval", "approved_tools", "last_step_up_ts", "approval_flag", "reviewed_tools")
_WRITE_PATH_KEYS = ("path", "file", "filepath", "file_path", "target_path", "dest", "destination", "filename")
_WRITE_CONTENT_KEYS = (
    "content", "contents", "text", "data", "body",
    "code", "source", "script", "value", "replacement",
)
ESCALATION_TIMEOUT_S = 120.0
HIGH_RISK_CATEGORIES = frozenset({"financial", "outbound", "destructive", "code_execution", "identity_access", "agent_delegation", "bulk_export"})
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_DEV_DEFAULT_SECRETS = {"ADMIN_TOKEN": "admin-dev", "AGENT_TOKEN": "agent-dev", "ENFORCER_HMAC_KEY": "hmac-dev"}


def _check_non_loopback_dev_tokens(host: str, env: dict[str, str] | os._Environ[str]) -> None:
    if host.strip().strip("[]").lower() in _LOOPBACK_HOSTS or env.get("ENFORCER_ALLOW_DEV_TOKENS") == "1":
        return
    if weak := [k for k, v in _DEV_DEFAULT_SECRETS.items() if env.get(k, "") == v]:
        raise SystemExit(f"Refusing to bind non-loopback host {host!r} with default dev secret(s): {', '.join(weak)}. Set strong values or ENFORCER_ALLOW_DEV_TOKENS=1 for local development.")


def _hash_token(token: bytes) -> str: return hashlib.sha256(token).hexdigest()
def _tag(law_ids: list[str]) -> str: return f"[{', '.join(law_ids)}]"
def _deny_body(dec: Decision, error: str | None = None, **extra) -> dict: return {"ok": False, "decision": "deny", **({"error": error} if error else {}), **dec.model_dump(mode="json"), **extra}
def _warrant_fields(final: Decision, h: str, warrant) -> dict: return {**final.model_dump(mode="json"), "decision": "allow", "call_hash": h, "warrant_id": warrant.warrant_id, "warrant": warrant.model_dump(mode="json")}
def args_display(call: ToolCall) -> str: return f"{call.tool}({', '.join(f'{k}={json.dumps(v, ensure_ascii=False)}' for k, v in call.args.items())})"


def _require_sid(raw: str) -> str:
    if not (sid := raw.strip()) or len(sid) > 128:
        raise HttpError(400, {"error": "invalid_session_id"})
    return sid


def _tamper_error_code(e: Exception) -> str:
    if not isinstance(e, TamperError):
        return "enforcer_error"
    m = str(e).lower()
    return next((code for needle, code in (
        ("registry", "registry_tampered"), ("honeytoken", "honeytokens_tampered"), ("audit_wiped", "audit_wiped"),
        ("witness", "audit_wiped"), ("runtime", "state_tampered"), ("state root", "state_tampered"),
    ) if needle in m), "laws_tampered")


def call_hash(call: ToolCall) -> str:
    """SHA-256 of the exact call: an approval never covers other args, another session, or another channel."""
    body = {"tool": call.tool, "args": call.args, "channel": call.channel, "target_agent": call.target_agent, "session_id": call.session_id}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str).encode()).hexdigest()


def _default_grants() -> dict[str, Any]:
    return {
        "human_approval": False, "approved_tools": [], "last_step_up_ts": None,
        "approval_flag": False, "reviewed_tools": [],
    }


def _grants_from_dict(raw: dict[str, Any] | None) -> dict[str, Any]:
    base = _default_grants()
    if isinstance(raw, dict):
        for k in _GRANT_KEYS:
            if k in raw:
                val = raw[k]
                base[k] = list(val) if isinstance(val, list) else val
    return base


def _session_rec(now_ts: float, *, generation: int = 1, revoked_before_ts: float = 0.0,
                 revoked_generation: int = 0, lease_until_ts: float | None = None,
                 grants: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "status": "active",
        "generation": int(generation),
        "created_at": float(now_ts),
        "ended_at": None,
        "revoked_before_ts": float(revoked_before_ts),
        "revoked_generation": int(revoked_generation),
        "lease_until_ts": float(lease_until_ts) if lease_until_ts is not None else None,
        "grants": _grants_from_dict(grants),
    }


def _min_session_revoke_window(rules: list) -> float | None:
    ws = [
        float(r.within_s) for r in rules
        if getattr(r, "type", None) == "action"
        and getattr(r, "require", None) == "session_revoke"
        and getattr(r, "within_s", None) is not None
    ]
    return min(ws) if ws else None


def _decision_deny_meta(d: Decision) -> tuple[str | None, str | None]:
    if d.outcome != "deny":
        return None, None
    reasons = [m.reason for m in d.matched]
    code_scan_hit = any("requirement 'code_scan' not met" in r for r in reasons)
    audit_out = "code_scan_denied" if code_scan_hit else None
    for needle, err in (
        ("session_lease_expired", "session_lease_expired"),
        ("session_clock_rollback", "session_clock_rollback"),
        ("session_ended", "session_ended"),
    ):
        if any(needle in r for r in reasons):
            return audit_out, err
    return audit_out, ("code_scan_denied" if code_scan_hit else None)


def _extract_write_target_and_content(args: dict[str, Any]) -> tuple[str | None, str | bytes | None]:
    raw_path: str | None = None
    dir_val = next((v for k in ("dir", "directory") if isinstance((v := args.get(k)), str) and v.strip()), None)
    for k in _WRITE_PATH_KEYS:
        v = args.get(k)
        if isinstance(v, str) and v.strip():
            raw_path = (
                f"{dir_val.rstrip('/')}/{v}"
                if (k == "filename" and dir_val and "/" not in v and "\\" not in v)
                else v
            )
            break
    content: str | bytes | None = None
    for k in _WRITE_CONTENT_KEYS:
        v = args.get(k)
        if isinstance(v, (str, bytes)):
            content = v
            break
    return raw_path, content


def _strip_session_entries(st: dict[str, dict[str, Any]], sid: str, *, full_reset: bool) -> bool:
    changed = False
    for sec, keep in (("session_token_hashes", lambda v: v != sid),
                      ("vault_meta", lambda v: v.get("session_id") != sid)):
        filtered = {k: v for k, v in st[sec].items() if keep(v)}
        changed |= len(filtered) != len(st[sec])
        st[sec] = filtered
    changed |= any(st[sec].pop(sid, None) is not None for sec in ("window", "session_taint"))
    if laws_bud := st["budgets"].get(sid):
        changed |= full_reset or any(b.pop("session", None) is not None for b in laws_bud.values())
        st["budgets"][sid] = {lid: b for lid, b in laws_bud.items() if b}
        if full_reset or not st["budgets"][sid]:
            del st["budgets"][sid]
    return changed


class HttpError(Exception):
    def __init__(self, code: int, body: dict):
        self.code, self.body = code, body


class Enforcer:
    """Policy enforcement state backed by StateManager (4 signed stores + audit.jsonl + optional WitnessHead)."""

    def __init__(self, state_dir, admin_token, agent_token, hmac_key, upstream_url, upstream_token, clock, detector,
                 escalation_timeout_s: float | None = None, honeytokens: HoneytokenRegistry | None = None,
                 allow_escalation_hold: bool = True, upstream_mcp_cmd: str = "", upstream_mcp_url: str = "",
                 witness_path: str | Path | None = None):
        if not admin_token or not agent_token or admin_token == agent_token:
            raise ValueError("admin and agent tokens must be set and different")
        self.upstream, mcp_url = _validate_upstream_url(upstream_url), _validate_upstream_url(upstream_mcp_url)
        self.upstream_mcp = UpstreamMCPClient(cmd=upstream_mcp_cmd or "", url=mcp_url, token=upstream_token) if ((upstream_mcp_cmd or "").strip() or mcp_url) else None
        wp = witness_path if witness_path is not None else (os.environ.get("ENFORCER_WITNESS_PATH") or None)
        self.state = StateManager(Path(state_dir), hmac_key, honeytokens=honeytokens, witness_path=wp)
        self.laws, self.registry, self.honeytokens, self.runtime, self.audit = (
            self.state.laws, self.state.registry, self.state.honeytokens, self.state.runtime, self.state.audit)
        self.warrants = WarrantAuthority(hmac_key, runtime_store=self.runtime)
        self.window = SessionWindow(runtime_store=self.runtime)
        self.budgets, self.vault = BudgetLedger(runtime_store=self.runtime), DataVault(runtime_store=self.runtime)
        self.eval_lock, self.lock = threading.Lock(), threading.Lock()  # order: eval_lock -> state.tx_lock
        self.admin, self.agent, self.upstream_token = admin_token.encode(), agent_token.encode(), upstream_token
        self.clock, self.detector = clock or (lambda: datetime.now(timezone.utc)), detector or Detector()
        self.sessions: dict[str, SessionState] = {}
        self._session_activity: dict[str, tuple[float, float]] = {}
        try:
            self.compromised_sessions: set[str] = set(self.audit.compromised_sessions())
        except TamperError:
            self.compromised_sessions = set()
        self.drafts, self.escalations, self._index_cache = {}, {}, None
        self.escalation_timeout_s = float(os.environ.get("ESCALATION_TIMEOUT_S", ESCALATION_TIMEOUT_S) if escalation_timeout_s is None else escalation_timeout_s)
        self.allow_escalation_hold = bool(allow_escalation_hold)

    def now(self) -> datetime:
        t = self.clock()
        return t if isinstance(t, datetime) else datetime.fromtimestamp(t, timezone.utc)

    def auth(self, header: str) -> tuple[str | None, str | None]:
        """Return (role, bound_session_id). Session tokens are matched strictly by SHA-256 digest."""
        if not (token := header.removeprefix("Bearer ").encode() if header.startswith("Bearer ") else b""):
            return None, None
        for expected, role, sid in ((self.admin, "admin", None), (self.agent, "agent", "default")):
            if hmac.compare_digest(token, expected):
                return role, sid
        digest, matched_sid = _hash_token(token), None
        try:
            for stored_hash, sid in list(self.runtime.read()["session_token_hashes"].items()):
                if hmac.compare_digest(digest, stored_hash):
                    matched_sid = sid
        except TamperError:
            return None, None
        return ("agent", matched_sid) if matched_sid is not None else (None, None)

    def close(self) -> None:
        if self.upstream_mcp is not None:
            self.upstream_mcp.close()

    def _record(self, writer, *, advance_root: bool | None = None):
        return self.state.record_audit(writer, advance_root=self.state.verify_all().all_valid if advance_root is None else advance_root)

    @contextmanager
    def _admin_tx(self, *, lock_eval: bool = False, verify: bool = True):
        with (self.eval_lock if lock_eval else nullcontext()), self.state.tx_lock:
            try:
                yield self.state.verify_all(raise_on_error=verify).all_valid
            except TamperError as e:
                raise HttpError(403, {"ok": False, "error": _tamper_error_code(e)}) from None

    def _audit_admin(self, kind: str, sid: str, msg: str, ts: str | None = None, *, advance_root: bool | None = True, **kw) -> None:
        self._record(lambda root: self.audit.append_admin_event(kind, sid, msg, ts or self.now().isoformat(), state_root=root, **kw), advance_root=advance_root)

    def _safe_min_revoke_window(self) -> float | None:
        try:
            return _min_session_revoke_window(self.laws.load())
        except TamperError:
            return None

    def _hydrate_session(self, sid: str) -> SessionState:
        rec = self.runtime.read()["sessions"].get(sid)
        with self.lock:
            ram_s = self.sessions.get(sid)
            act = self._session_activity.get(sid)
            compromised = sid in self.compromised_sessions
        if rec is not None:
            status = "compromised" if compromised else rec.get("status", "active")
            ended_at = rec.get("ended_at")
            revoked_before = float(rec.get("revoked_before_ts", 0.0) or 0.0)
            lease_until = rec.get("lease_until_ts")
            if status != "active" or ended_at is not None:
                grants = _default_grants()
            elif ram_s is not None:
                grants = {k: list(v) if isinstance(v := getattr(ram_s, k), list) else v for k in _GRANT_KEYS}
            else:
                grants = _grants_from_dict(rec.get("grants"))
        else:
            status = "compromised" if compromised else "active"
            ended_at, revoked_before, lease_until = None, 0.0, None
            grants = (
                {k: list(v) if isinstance(v := getattr(ram_s, k), list) else v for k in _GRANT_KEYS}
                if (ram_s is not None and status == "active") else _default_grants()
            )
        wall_ts, mono_ts = act if act is not None else (None, None)
        return SessionState(
            session_id=sid,
            **grants,
            status=status,
            ended_at=ended_at,
            revoked_before_ts=revoked_before,
            lease_until_ts=lease_until,
            last_active_wall=wall_ts,
            last_active_mono=mono_ts,
        )

    def _session_generation(self, sid: str) -> int:
        rec = self.runtime.read()["sessions"].get(sid)
        return int(rec.get("generation", 1)) if rec is not None else 1

    def _session_revocation_watermarks(self, sid: str) -> tuple[float, int]:
        rec = self.runtime.read()["sessions"].get(sid)
        if rec is None:
            return 0.0, 0
        return float(rec.get("revoked_before_ts", 0.0) or 0.0), int(rec.get("revoked_generation", 0) or 0)

    def _session_gen_and_status(self, sid: str) -> tuple[int, str, bool]:
        rec = self.runtime.read()["sessions"].get(sid)
        with self.lock:
            compromised = sid in self.compromised_sessions
        if rec is None:
            return (0, "compromised" if compromised else "active", compromised)
        return (int(rec.get("generation", 1)), str(rec.get("status", "active")), compromised)

    def _maybe_checkpoint_lease(self, sid: str, rules: list, now_ts: float) -> None:
        if (min_w := _min_session_revoke_window(rules)) is None:
            return
        rec = self.runtime.read()["sessions"].get(sid)
        lease = rec.get("lease_until_ts") if rec is not None else None
        if (rec is not None and rec.get("status", "active") == "active" and rec.get("ended_at") is None
                and lease is not None and (min_w / 2.0) <= (float(lease) - now_ts) <= min_w):
            return
        st = self.runtime.load()
        cur = dict(st["sessions"].get(sid) or _session_rec(now_ts))
        if cur.get("status", "active") != "active" or cur.get("ended_at") is not None:
            return
        cur["lease_until_ts"] = float(now_ts + min_w)
        st["sessions"][sid] = cur
        self.runtime.save(st)

    def _record_code_provenance(self, call: ToolCall, rules: list) -> None:
        key = _match_key(call.tool)
        is_write = (key == "fs_write" or _is_write_file_tool(key)
                    or (self.registry.has_tools() and self.registry.fs_write_for(call.tool)))
        if not is_write:
            return
        raw_path, content = _extract_write_target_and_content(call.args)
        if not isinstance(raw_path, str) or not raw_path.strip() or "\x00" in raw_path:
            return
        real = os.path.realpath(raw_path)
        if content is None:
            st = self.runtime.read()
            if real in st["code_provenance"]:
                st_mut = self.runtime.load()
                if st_mut["code_provenance"].pop(real, None) is not None:
                    self.runtime.save(st_mut)
            return
        try:
            from enforcer.codescan import record_written_file
        except ModuleNotFoundError:
            if any(getattr(r, "require", None) == "code_scan" for r in rules):
                raise
            return
        entry = record_written_file(real, content, call.session_id)
        st_mut = self.runtime.load()
        st_mut["code_provenance"][real] = entry
        self.runtime.save(st_mut)

    def _end_session(self, sid: str, now_ts: float, *, status: str = "ended", reason: str = "session ended",
                     audit_outcome: str = "admin_session_end", full_reset: bool = False,
                     write_audit: bool = True, advance_root: bool | None = True) -> dict[str, Any]:
        with self.state.tx_lock:
            st = self.runtime.load()
            _strip_session_entries(st, sid, full_reset=full_reset)
            prev = st["sessions"].get(sid) or {}
            prev_revoked = float(prev.get("revoked_before_ts", 0.0) or 0.0)
            cur_gen = int(prev.get("generation", 1))
            prev_rev_gen = int(prev.get("revoked_generation", 0) or 0)
            now_f = float(now_ts)
            rec = {
                "status": status,
                "generation": cur_gen + 1,
                "created_at": float(prev.get("created_at", now_f)),
                "ended_at": now_f,
                "revoked_before_ts": max(prev_revoked, now_f),
                "revoked_generation": max(prev_rev_gen, cur_gen),
                "lease_until_ts": None,
                "grants": _default_grants(),
            }
            st["sessions"][sid] = rec
            self.runtime.save(st)
            self.vault.clear_session(sid)
            with self.lock:
                self.sessions.pop(sid, None)
                self._session_activity.pop(sid, None)
                if status == "compromised":
                    self.compromised_sessions.add(sid)
                elif full_reset:
                    self.compromised_sessions.discard(sid)
            if write_audit:
                ts_iso = datetime.fromtimestamp(now_f, timezone.utc).isoformat()
                self._audit_admin(audit_outcome, sid, reason, ts_iso, advance_root=advance_root)
            return rec

    def end_session(self, sid: str, *, reason: str = "agent_session_end") -> tuple[int, dict]:
        sid = _require_sid(sid)
        now_ts = self.now().timestamp()
        with self._admin_tx():
            rec = self._end_session(sid, now_ts, status="ended", reason=reason, audit_outcome="admin_session_end")
        self.cancel_escalations("session_ended", sid)
        return 200, {"ok": True, "session_id": sid, "ended": True,
                     "ended_at": rec["ended_at"], "revoked_before_ts": rec["revoked_before_ts"]}

    def _trip_honeytoken(self, sid: str, tool: str, tids: list[str], now: datetime, *, err: str = "honeytoken_tripped",
                         matched=(), call_hash_val: str | None = None, extra: dict | None = None) -> tuple[int, dict]:
        d = Decision(outcome="deny", tool=tool, session_id=sid, matched=list(matched),
                     reason=f"[HONEYTOKEN] {err}: {', '.join(tids)}", evaluated_at=now.isoformat())
        self._end_session(sid, now.timestamp(), status="compromised", reason=err, write_audit=False)
        self.state.record_audit(lambda root: self.audit.append(d, "honeytoken_tripped", call_hash=call_hash_val, state_root=root))
        return 403, _deny_body(d, err, honeytoken_ids=tids, session_revoked=True, **(extra or {}))

    def _policy_deny(self, call: ToolCall, now: datetime, err: str, reason: str, *,
                     law_id: str | None = None, nl: str = "", rule_reason: str = "",
                     findings=(), matched=None, outcome: str | None = None, call_hash_val: str | None = None,
                     extra: dict | None = None, status: int = 403, advance_root: bool | None = True) -> tuple[int, dict]:
        ms = list(matched) if matched is not None else (
            [RuleMatch(law_id=law_id, rule_type="data", verdict="deny", nl=nl, reason=rule_reason or reason, findings=list(findings))] if law_id else [])
        d = Decision(outcome="deny", tool=call.tool, session_id=call.session_id, matched=ms, reason=reason, evaluated_at=now.isoformat())
        self._record(lambda root: self.audit.append(d, outcome, call_hash=call_hash_val, state_root=root), advance_root=advance_root)
        return status, _deny_body(d, err, **(extra or {}))

    def _load_anchored(self, store, anchor_fn, label: str):
        with self.state.tx_lock:
            data, anchor = store.load(), anchor_fn()
            if anchor is not None and anchor != (len(data), store.current_hmac()):
                raise TamperError(f"{label} rollback or deletion detected")
            return data

    def load_laws(self) -> list:
        return self._load_anchored(self.laws, self.audit.latest_law_anchor, "laws")

    def load_registry(self) -> dict:
        return self._load_anchored(self.registry, self.audit.latest_registry_anchor, "registry")

    def _execute_and_inspect(self, call: ToolCall, rules: list, now: datetime, approved_ids: set[str] | None = None,
                             extra: dict | None = None, exec_call: ToolCall | None = None) -> tuple[int, dict]:
        try:
            start_gen, start_status, start_comp = self._session_gen_and_status(call.session_id)
        except Exception as e:
            return self._audit_error_deny(call, now, e)
        code, out = self.execute(exec_call or call)
        try:
            cur_gen, cur_status, cur_comp = self._session_gen_and_status(call.session_id)
        except Exception as e:
            return self._audit_error_deny(call, now, e)
        if (cur_gen != start_gen or (start_status == "active" and cur_status != "active")
                or (not start_comp and cur_comp)):
            drop_err = "session_revoked" if (cur_status in ("revoked", "compromised") or cur_comp) else "session_ended"
            return self._policy_deny(
                call, self.now(), drop_err,
                f"{drop_err}: upstream response dropped because session ended mid-flight",
                status=403, extra={"session_revoked": True},
            )
        if code == 200 and not (isinstance(out, dict) and out.get("executed") == "local_stub"):
            try:
                session = self._hydrate_session(call.session_id)
                resp_rules = [r for r in rules if not (r.verdict == "escalate" and r.id in (approved_ids or ()))]
                if resp_dec := evaluate_response(call, out, resp_rules, session, self.detector, now=now, registry=self.registry):
                    self._record(lambda root: self.audit.append(resp_dec, "response_denied", state_root=root))
                    return 403, _deny_body(resp_dec, "response_blocked")
                scoped = [r for r in rules if isinstance(r, DataRule) and r.scope in ("all_outbound", "target_agent", "logs")]
                custom_vals = [r.custom_value for r in scoped if r.custom_value]
                active_ents = {e for r in scoped for e in r.entities} | ({"SECRET"} if any(SECRET_HINT_RE.search(v) for v in custom_vals) else set())
                rec = self.registry.load().get(call.tool) if self.registry.is_approved(call.tool) else None
                is_unscrubbable = bool(rec and rec.unscrubbable_secret)
                if active_ents or custom_vals or self.honeytokens.has_tokens() or is_unscrubbable:
                    safe_tool = self.sanitize_tool_label(call.tool)
                    with self.eval_lock, self.state.tx_lock:
                        out, vinfo = self.vault.scrub_response(
                            call.session_id, safe_tool, out, active_entities=active_ents, custom_values=custom_vals,
                            honeytokens=self.honeytokens if self.honeytokens.has_tokens() else None, is_unscrubbable_tool=is_unscrubbable, ts=now.isoformat())
                        if vinfo["dirty"]:
                            msg = (f"session_tainted: tool={safe_tool}" if vinfo["tainted"]
                                   else f"response_vaulted: tool={safe_tool} entities={sorted({m['entity'] for m in vinfo['minted']})} handles={len(vinfo['minted'])}")
                            self._audit_admin("admin_session_update", call.session_id, msg, now.isoformat(), tool=safe_tool)
            except Exception as e:
                return self._audit_error_deny(call, now, e)
        return (code, {**(out if isinstance(out, dict) else {"result": out}), **extra}) if extra else (code, out)

    def execute(self, call: ToolCall) -> tuple[int, dict]:
        if self.upstream_mcp is not None:
            try:
                res = self.upstream_mcp.tools_call(call.tool, call.args)
                return 200, {"ok": not bool(res.get("isError")), "decision": "allow", "tool": call.tool, "executed": "upstream_mcp", "result": res}
            except UpstreamMCPError as e:
                return 502, {"ok": False, "error": e.code, "reason": e.reason}
        if not self.upstream:
            return 200, {"ok": True, "decision": "allow", "tool": call.tool, "args": call.args, "executed": "local_stub"}
        req = urllib.request.Request(f"{self.upstream}/tools/call", method="POST", data=json.dumps({"tool": call.tool, "args": call.args}).encode(),
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.upstream_token}"})
        try:
            with _OPENER.open(req, timeout=30) as r:
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            return e.code, {"ok": False, "error": "upstream_error", "status": e.code}
        except (urllib.error.URLError, OSError, ValueError):
            return 502, {"ok": False, "error": "upstream_unreachable"}

    def sync_tools(self, tools_list: list[dict]) -> dict:
        ts = self.now().isoformat()
        with self.state.tx_lock:
            self.load_registry()
            prev_mac = self.registry.current_hmac()
            out = self.registry.sync_from_mcp(tools_list, ts)
            reg_count, reg_hmac = len(out["tools"]), self.registry.current_hmac()
            events = [(self.sanitize_tool_label(n), msg) for key, msg in (
                ("quarantined", "new upstream tool quarantined"), ("re_quarantined", "tool schema changed: re-quarantined")) for n in out[key]]
            if not events and reg_hmac != prev_mac:
                events = [("__admin__", "tools_synced: registry updated")]
            for sn, msg in events:
                self.state.record_audit(lambda root, s=sn, m=msg: self.audit.append_tool_event(
                    "tool_quarantined", s, m, ts, registry_count=reg_count, registry_hmac=reg_hmac, state_root=root))
        return out

    def discover_upstream_tools(self) -> list[dict]:
        assert self.upstream_mcp is not None
        self.load_registry()
        self.sync_tools(self.upstream_mcp.tools_list())
        return self.registry.visible_tools()

    def check_tool_name(self, tool: str) -> tuple[str | None, list[str]]:
        if self.state.honeytokens_deleted:
            raise TamperError("honeytokens file deleted")
        if self.honeytokens.has_tokens() and (ht_hits := self.honeytokens.scan({"tool": tool})):
            return "honeytoken_in_tool_name", [h["token_id"] for h in ht_hits]
        if self.detector.scan({"tool": tool}, entities=list(NAME_PII)):
            return "pii_in_tool_name", []
        cleaned = _clean_text(tool)
        if has_secret_value(cleaned) or any(has_secret_value(dec) for dec, _ in decode_layers(cleaned)):
            return "secret_in_tool_name", []
        return None, []

    def sanitize_tool_label(self, tool: str) -> str:
        try:
            err, _ = self.check_tool_name(tool)
        except Exception:
            return REDACTED_TOOL_LABEL
        return REDACTED_TOOL_LABEL if err is not None else tool

    def _law_index(self, rules: list) -> LawIndex:
        sig = self.laws.current_hmac()
        if self._index_cache is not None and self._index_cache[0] == sig and self._index_cache[1] == len(rules):
            return self._index_cache[2]
        self._index_cache = (sig, len(rules), idx := LawIndex(rules))
        return idx

    def _outbound_texts(self, call: ToolCall) -> list[str]:
        out = extract_outbound_texts(call.args)
        return [*out, call.target_agent] if call.target_agent else out

    def _commit_allow(self, call: ToolCall, rules: list, now: datetime) -> None:
        idx = self._law_index(rules)
        if _is_outbound(call, self.registry.categories_for(call.tool)):
            self.window.record(call.session_id, self._outbound_texts(call), now.timestamp())
        if budget_rules := matching_budget_rules(call, rules, registry=self.registry, index=idx):
            self.budgets.commit(call.session_id, budget_rules, call, now)
        self._record_code_provenance(call, rules)
        self._maybe_checkpoint_lease(call.session_id, rules, now.timestamp())

    def _audit_error_deny(self, call: ToolCall, now: datetime, exc: Exception) -> tuple[int, dict]:
        err = _tamper_error_code(exc)
        if err != "audit_wiped":
            try:
                self.state.record_audit(lambda root: self.audit.append(
                    Decision(outcome="deny", tool=self.sanitize_tool_label(call.tool), session_id=call.session_id,
                             reason=err, evaluated_at=now.isoformat()), "error", state_root=root), advance_root=False)
            except Exception:
                err = "audit_tampered"
        return 403, {"ok": False, "decision": "deny", "error": err}

    def _evaluate_with_rules(self, call: ToolCall, now: datetime, *, verified: bool = False) -> tuple[Decision, list] | tuple[int, dict]:
        try:
            if not verified:
                self.state.verify_all(raise_on_error=True)
            name_err, ht_ids = self.check_tool_name(call.tool)
            if name_err is not None:
                return Decision(outcome="deny", tool=REDACTED_TOOL_LABEL, session_id=call.session_id, evaluated_at=now.isoformat(),
                                reason=f"[HONEYTOKEN] {name_err}: {', '.join(ht_ids)}" if ht_ids else name_err), []
            session = self._hydrate_session(call.session_id)
            code_prov = self.runtime.read()["code_provenance"] or None
            rules = self.laws.load()
            return evaluate(
                call, rules, session, self.detector, now=now, registry=self.registry,
                window=self.window, budget_ledger=self.budgets, index=self._law_index(rules),
                code_provenance=code_prov, live_mono=time.monotonic(),
            ), rules
        except Exception as e:
            return self._audit_error_deny(call, now, e)

    def decide(self, call: ToolCall) -> Decision | tuple[int, dict]:
        res = self._evaluate_with_rules(call, self.now())
        return res[0] if isinstance(res[0], Decision) else res

    def _check_session_and_honeytokens(self, call: ToolCall, now: datetime, *, revoked_outcome: str | None = None,
                                       call_hash_val: str | None = None, meta: dict | None = None) -> tuple[str, Any] | None:
        extra = meta or {}
        with self.lock:
            compromised = call.session_id in self.compromised_sessions
        if compromised:
            safe_call = call.model_copy(update={"tool": self.sanitize_tool_label(call.tool)})
            return "return", self._policy_deny(safe_call, now, "session_revoked", "session_revoked: compromised by honeytoken trip",
                                               outcome=revoked_outcome, call_hash_val=call_hash_val, extra=extra, advance_root=None)
        if not self.honeytokens.has_tokens() or not (_is_outbound(call, self.registry.categories_for(call.tool)) or call.channel == "outbound" or bool(call.target_agent)):
            return None
        try:
            hits = self.honeytokens.scan(call.args, session_window_candidates=self.window.candidates(call.session_id, self._outbound_texts(call), now.timestamp()))
            if call.target_agent:
                seen = {h["token_id"] for h in hits}
                hits.extend(h for h in self.honeytokens.scan({"target_agent": call.target_agent}) if h["token_id"] not in seen)
        except Exception as e:
            code, body = self._audit_error_deny(call, now, e)
            return "return", (code, {**body, **extra})
        if not hits:
            return None
        tids = [h["token_id"] for h in hits]
        findings = [Finding(entity=f"HONEYTOKEN:{h['category'].upper()}", field=h["field"], score=1.0, redacted=f"[REDACTED:HONEYTOKEN:{h['token_id']}]", via=h["via"]) for h in hits]
        match = RuleMatch(law_id="HONEYTOKEN", rule_type="data", verdict="deny", nl="Planted honeytoken tripwire", reason=f"honeytoken tripped: {', '.join(tids)}", findings=findings)
        return "honeytoken_deny", (call.session_id, self._trip_honeytoken(call.session_id, call.tool, tids, now, matched=[match], call_hash_val=call_hash_val, extra=extra))

    def _clear_session_state(self, sid: str, *, full_reset: bool = False, mark_compromised: bool = False) -> None:
        st = self.runtime.load()
        if _strip_session_entries(st, sid, full_reset=full_reset):
            self.runtime.save(st)
        self.vault.clear_session(sid)
        with self.lock:
            self.sessions.pop(sid, None)
            self._session_activity.pop(sid, None)
            if mark_compromised or full_reset:
                (self.compromised_sessions.add if mark_compromised else self.compromised_sessions.discard)(sid)

    def _consume_warrant_and_commit(self, call: ToolCall, d: Decision, rules: list, raw_warrant, h: str, now: datetime,
                                    reason_prefix: str, deny_prefix: str, meta: dict | None = None) -> tuple[bool, Any]:
        """Caller holds eval_lock + state.tx_lock. Returns (True, (warrant, approved)) or (False, (code, body))."""
        extra, tag = meta or {}, _tag([m.law_id for m in d.matched])
        try:
            rev_ts, rev_gen = self._session_revocation_watermarks(call.session_id)
            warrant = self.warrants.verify_and_consume(
                raw_warrant, h, now.timestamp(),
                session_revoked_before=rev_ts, session_revoked_generation=rev_gen,
            )
            self._commit_allow(call, rules, now)
            with self.lock:
                self._session_activity[call.session_id] = (now.timestamp(), time.monotonic())
        except WarrantError as e:
            return False, self._policy_deny(call, now, e.code, f"{deny_prefix}: {e.code} {tag}", matched=d.matched,
                                            outcome="escalate_denied", call_hash_val=h, extra={"call_hash": h, **extra})
        except Exception as e:
            ec, eb = self._audit_error_deny(call, now, e)
            return False, (ec, {**eb, **extra})
        approved = d.model_copy(update={"outcome": "allow", "reason": reason_prefix.format(wid=warrant.warrant_id, tag=tag), "evaluated_at": now.isoformat()})
        self.state.record_audit(lambda root: self.audit.append(approved, "escalate_approved", call_hash=h, warrant_id=warrant.warrant_id, state_root=root))
        return True, (warrant, approved)

    def _handle_warrant(self, call: ToolCall, d: Decision, rules: list, raw_warrant, now: datetime,
                        ok_msg: str, deny_msg: str, exec_call: ToolCall) -> tuple[str, Any]:
        h = call_hash(call)
        ok, val = self._consume_warrant_and_commit(call, d, rules, raw_warrant, h, now, ok_msg, deny_msg)
        return ("warrant_exec", (val[1], h, val[0], rules, now, exec_call)) if ok else ("deny", val)

    def tools_call(self, body: dict, bound_session: str = "default") -> tuple[int, dict]:
        payload, raw_warrant = {k: v for k, v in body.items() if k != "warrant"}, body.get("warrant")
        call = ToolCall.model_validate(payload)
        redacted_call = call.model_copy(update={"tool": REDACTED_TOOL_LABEL, "session_id": bound_session})
        with self.eval_lock, self.state.tx_lock:
            now = self.now()
            try:
                self.state.verify_all(raise_on_error=True)
                name_err, name_ht_ids = self.check_tool_name(call.tool)
                if name_err == "honeytoken_in_tool_name":
                    action: tuple[str, Any] = ("honeytoken_deny", (bound_session, self._trip_honeytoken(bound_session, REDACTED_TOOL_LABEL, name_ht_ids, now, err="honeytoken_in_tool_name")))
                elif name_err is not None or ("session_id" in payload and call.session_id != bound_session):
                    err = name_err or "session_mismatch"
                    action = ("deny", self._policy_deny(redacted_call if name_err else call.model_copy(update={"session_id": bound_session}), now, err, err))
                else:
                    call = call.model_copy(update={"session_id": bound_session})
                    action = self._check_session_and_honeytokens(call, now) or self._evaluate_locked(call, raw_warrant, now)
            except Exception as e:
                return self._audit_error_deny(redacted_call, now, e)
        kind, data = action
        if kind in ("return", "deny"):
            return data
        if kind == "honeytoken_deny":
            self.cancel_escalations("honeytoken_tripped", data[0])
            return data[1]
        if kind == "deny_cancel":
            self.cancel_escalations("session_ended", data[0])
            return data[1]
        if kind == "execute":
            return self._execute_and_inspect(call, data[0], data[1], exec_call=data[2])
        if kind == "warrant_exec":
            return self._execute_and_inspect(call, data[3], data[4], set(data[2].law_ids), _warrant_fields(data[0], data[1], data[2]), exec_call=data[5])
        return self._hold(call, data)

    def _check_vault_egress(self, call: ToolCall, d: Decision, now: datetime, *, allow_taint_warrant: bool = False,
                            outcome: str | None = None, call_hash_val: str | None = None, meta: dict | None = None) -> tuple[str, Any]:
        """Caller holds eval_lock + state.tx_lock. Shared vault, taint, and canary handle check."""
        extra, synced_reg, tool_cats = meta or {}, self.registry.has_tools(), self.registry.categories_for(call.tool)
        v_res = self.vault.check_and_detokenize(call.session_id, call, registry=self.registry,
                                                is_outbound=_is_outbound(call, tool_cats if synced_reg else None),
                                                is_code_exec=_is_code_exec_tool(call.tool, tool_cats, synced_reg))
        act = v_res["action"]
        if act == "honeytoken_tripped":
            tids = v_res["token_ids"]
            rm = RuleMatch(law_id="HONEYTOKEN", rule_type="data", verdict="deny", nl="Vault canary handle tripwire",
                           reason=f"honeytoken tripped: {', '.join(tids)}", findings=v_res["findings"])
            return "honeytoken_deny", (call.session_id, self._trip_honeytoken(call.session_id, call.tool, tids, now, matched=[rm], call_hash_val=call_hash_val, extra=extra))
        if act == "deny":
            return "deny", self._policy_deny(call, now, v_res["error"], f"[VAULT] {v_res['error']}: {v_res['reason']}", law_id="VAULT",
                                             nl="Handle-isolated vault detokenization boundary", rule_reason=v_res["reason"], findings=v_res["findings"], outcome=outcome, call_hash_val=call_hash_val, extra=extra)
        if act == "tainted" and d.outcome != "deny":
            if allow_taint_warrant:
                return "tainted_warrant", v_res["taint"]
            tinfo = v_res["taint"]
            return "deny", self._policy_deny(call, now, "tainted_session_outbound", f"[TAINT] tainted_session_outbound: {tinfo.get('tools', [])}", law_id="TAINT",
                                             nl="Data-driven dynamic session taint", rule_reason=f"session tainted by unscrubbable secret read ({', '.join(tinfo.get('tools', ()))})",
                                             outcome=outcome, call_hash_val=call_hash_val, extra={"taint": tinfo, **extra})
        return "ok", call.model_copy(update={"args": v_res["args"]}) if act == "detokenize" else call

    def _evaluate_locked(self, call: ToolCall, raw_warrant, now: datetime) -> tuple[str, Any]:
        res = self._evaluate_with_rules(call, now, verified=True)
        if not isinstance(res[0], Decision):
            return ("return", res)
        d, rules = res
        vk, vdata = self._check_vault_egress(call, d, now, allow_taint_warrant=raw_warrant is not None)
        if vk in ("honeytoken_deny", "deny"):
            return (vk, vdata)
        if vk == "tainted_warrant":
            return self._handle_warrant(call, d, rules, raw_warrant, now, "tainted session outbound approved by warrant {wid} {tag}", "tainted session warrant denied", call)
        exec_call = vdata
        if exec_call is not call and d.outcome != "deny":
            if not isinstance((r2 := self._evaluate_with_rules(exec_call, now, verified=True))[0], Decision):
                return ("return", r2)
            if r2[0].outcome == "deny" or d.outcome == "allow" or (r2[0].outcome == "escalate" and len(r2[0].matched) >= len(d.matched)):
                d, rules = r2
        if d.outcome == "allow":
            try:
                self._commit_allow(call, rules, now)
                with self.lock:
                    self._session_activity[call.session_id] = (now.timestamp(), time.monotonic())
            except Exception as e:
                return ("return", self._audit_error_deny(call, now, e))
            self.state.record_audit(lambda root: self.audit.append(d, state_root=root))
            return ("execute", (rules, now, exec_call))
        if d.outcome == "deny":
            audit_out, err_code = _decision_deny_meta(d)
            if err_code == "session_lease_expired":
                self._end_session(
                    call.session_id, now.timestamp(), status="ended",
                    reason="session_lease_expired", audit_outcome="admin_session_end",
                )
                self.state.record_audit(lambda root: self.audit.append(d, audit_out, state_root=root))
                return ("deny_cancel", (call.session_id, (403, _deny_body(d, err_code, session_revoked=True))))
            self.state.record_audit(lambda root: self.audit.append(d, audit_out, state_root=root))
            return ("deny", (403, _deny_body(d, err_code)))
        if raw_warrant is not None:
            return self._handle_warrant(call, d, rules, raw_warrant, now, "approved by warrant {wid} {tag}", "warrant denied", exec_call)
        if not self.allow_escalation_hold:
            h = call_hash(call)
            return ("deny", self._policy_deny(call, now, "no_admin_channel", f"escalation denied: no admin channel in standalone mode {_tag([m.law_id for m in d.matched])}",
                                              matched=d.matched, outcome="escalate_denied", call_hash_val=h, extra={"call_hash": h}))
        return ("hold", d)

    def _readback(self, law_ids: list[str]) -> str:
        try:
            rules = {r.id: r for r in self.load_laws()}
        except Exception:
            return ""
        return " ".join(readback(rules[i]) for i in law_ids if i in rules)

    def _recheck_approved(self, call: ToolCall, d: Decision, esc: dict, h: str, reason: str, meta: dict) -> tuple[str, Any]:
        with self.eval_lock, self.state.tx_lock:
            now = self.now()
            try:
                self.state.verify_all(raise_on_error=True)
            except Exception as e:
                ec, eb = self._audit_error_deny(call, now, e)
                return "done", (ec, {**eb, **meta})
            if (pre := self._check_session_and_honeytokens(call, now, revoked_outcome="escalate_denied", call_hash_val=h, meta=meta)) is not None:
                return ("done", pre[1]) if pre[0] == "return" else ("ht", pre[1][1])
            if not isinstance((res := self._evaluate_with_rules(call, now, verified=True))[0], Decision):
                return "done", (res[0], {**res[1], **meta})
            recheck, rules = res
            if recheck.outcome == "deny" or any(m.verdict == "deny" for m in recheck.matched):
                _, err_code = _decision_deny_meta(recheck)
                if err_code == "session_lease_expired":
                    self._end_session(
                        call.session_id, now.timestamp(), status="ended",
                        reason="session_lease_expired", audit_outcome="admin_session_end",
                    )
                deny_err = err_code or "blocked_by_policy"
                return "done", self._policy_deny(
                    call.model_copy(update={"tool": recheck.tool}), now, deny_err,
                    f"escalation denied: {recheck.reason}", matched=recheck.matched,
                    outcome="escalate_denied", call_hash_val=h, extra=meta,
                )
            vk, vdata = self._check_vault_egress(call, recheck, now, outcome="escalate_denied", call_hash_val=h, meta=meta)
            if vk in ("deny", "honeytoken_deny"):
                return ("done", vdata) if vk == "deny" else ("ht", vdata[1])
            if vdata is not call:
                if not isinstance((r2 := self._evaluate_with_rules(vdata, now, verified=True))[0], Decision):
                    return "done", (r2[0], {**r2[1], **meta})
                if r2[0].outcome == "deny" or any(m.verdict == "deny" for m in r2[0].matched):
                    return "done", self._policy_deny(call.model_copy(update={"tool": r2[0].tool}), now, "blocked_by_policy", f"escalation denied: {r2[0].reason}", matched=r2[0].matched, outcome="escalate_denied", call_hash_val=h, extra=meta)
            ok, val = self._consume_warrant_and_commit(call, d, rules, esc.get("warrant"), h, now, reason, "escalation denied", meta=meta)
            return ("exec", (rules, now, val[0], vdata)) if ok else ("done", val)

    def _hold(self, call: ToolCall, d: Decision) -> tuple[int, dict]:
        ids, esc_id, h = [m.law_id for m in d.matched], secrets.token_hex(8), call_hash(call)
        esc = {"escalation_id": esc_id, "call": call, "decision": d, "call_hash": h, "law_ids": ids, "readback": self._readback(ids),
               "created_at": self.now().isoformat(), "timeout_s": self.escalation_timeout_s, "event": threading.Event(), "result": None}
        with self.lock:
            over = len(self.escalations) >= MAX_PENDING_ESCALATIONS or sum(1 for e in self.escalations.values() if e["call"].session_id == call.session_id) >= MAX_PENDING_PER_SESSION
            if not over:
                self.escalations[esc_id] = esc
        if over:
            return self._policy_deny(call, self.now(), "escalation_queue_full", f"escalation denied: escalation queue full {_tag(ids)}",
                                     matched=d.matched, outcome="escalate_denied", call_hash_val=h, extra={"call_hash": h}, status=429, advance_root=None)
        self._record(lambda root: self.audit.append(d, "escalate_requested", call_hash=h, state_root=root))
        if not esc["event"].wait(self.escalation_timeout_s):
            with self.lock:
                timed_out = self.escalations.pop(esc_id, None) is not None
            if timed_out:
                self._resolve(esc, "timeout", f"escalation timed out {_tag(ids)}")
            elif not esc["event"].wait(30):
                esc["result"] = ("denied", f"escalation denied: no decision {_tag(ids)}", "enforcer_error")
        (outcome, reason, err), meta = esc["result"], {"escalation_id": esc_id, "call_hash": h}
        final = d.model_copy(update={"outcome": "allow" if outcome == "approved" else "deny", "reason": reason})
        if outcome != "approved":
            return 403, _deny_body(final, err, **meta)
        kind, payload = self._recheck_approved(call, d, esc, h, reason, meta)
        if kind == "done":
            return payload
        if kind == "ht":
            self.cancel_escalations("honeytoken_tripped", call.session_id)
            return payload
        rules, now, warrant, exec_call = payload
        return self._execute_and_inspect(call, rules, now, set(warrant.law_ids), {**_warrant_fields(final, h, warrant), "escalation_id": esc_id}, exec_call=exec_call)

    def _resolve(self, esc: dict, outcome: str, reason: str, err: str | None = None) -> None:
        d = esc["decision"].model_copy(update={"reason": reason, "evaluated_at": self.now().isoformat()})
        try:
            self._record(lambda root: self.audit.append(d, f"escalate_{outcome}", call_hash=esc["call_hash"], state_root=root))
        finally:
            esc["result"] = (outcome, reason, err)
            esc["event"].set()

    def decide_escalation(self, esc_id: str, approve: bool, expected_hash: str | None = None) -> tuple[int, dict]:
        with self.lock:
            if (esc := self.escalations.get(esc_id)) is None:
                raise HttpError(404, {"error": "unknown_escalation"})
            if expected_hash is not None and not hmac.compare_digest(str(expected_hash), esc["call_hash"]):
                raise HttpError(409, {"error": "call_hash_mismatch"})
            del self.escalations[esc_id]
        tag, meta = _tag(esc["law_ids"]), {"escalation_id": esc_id, "call_hash": esc["call_hash"]}
        if not approve:
            self._resolve(esc, "denied", f"escalation denied by human {tag}")
            return 200, {"ok": True, "decision": "deny", **meta}
        try:
            d = self.decide(esc["call"])
            err = d[1]["error"] if isinstance(d, tuple) else ("blocked_by_newer_law" if (d.outcome == "deny" or any(m.verdict == "deny" for m in d.matched)) else None)
        except BaseException:
            self._resolve(esc, "denied", f"escalation denied: enforcer_error {tag}", "enforcer_error")
            raise
        if err:
            self._resolve(esc, "denied", f"escalation denied: {err} {tag}", err)
            return 403, {"ok": False, "decision": "deny", "error": err, **meta}
        warrant = self.warrants.issue(
            esc["call"], esc["call_hash"], esc["law_ids"], esc_id, self.now().timestamp(),
            session_generation=self._session_generation(esc["call"].session_id),
        )
        esc["warrant"], esc["result"] = warrant, ("approved", f"approved by human {tag}", None)
        esc["event"].set()
        return 200, {"ok": True, "decision": "allow", **meta, "warrant": warrant.model_dump(mode="json")}

    def cancel_escalations(self, why: str, session_id: str | None = None) -> None:
        with self.lock:
            held = [self.escalations.pop(k) for k, v in list(self.escalations.items()) if session_id in (None, v["call"].session_id)]
        for esc in held:
            self._resolve(esc, "denied", f"escalation denied: {why} {_tag(esc['law_ids'])}", why)

    def pending_escalations(self) -> list[dict]:
        with self.lock:
            items = list(self.escalations.values())
        return [{**{k: e[k] for k in ("escalation_id", "law_ids", "readback", "call_hash", "created_at", "timeout_s")},
                 "tool": e["call"].tool, "args": e["call"].args, "args_display": args_display(e["call"]),
                 "session_id": e["call"].session_id, "call": e["call"].model_dump(mode="json"), "decision": e["decision"].model_dump(mode="json")} for e in items]

    def _compile_law(self, body: dict) -> tuple[int, dict]:
        res, route = infer.parse_hybrid(str(body.get("text", "")).strip().removeprefix("/law "))
        resolutions, extra_clars = {}, []
        try:
            for r_tool in (t for r in (res.rules if self.registry.has_tools() else ()) if (t := getattr(r, "tool", None))):
                resolutions[r_tool] = tres = resolve_tool(r_tool, self.registry)
                if tres.get("matched") in ("fuzzy", "embedding", "ambiguous") and tres.get("resolved") != r_tool:
                    cands = tres.get("candidates") or ([tres["resolved"]] if tres.get("resolved") else [])
                    extra_clars.append(f"Synced registry has similar tool(s) {cands} instead of `{r_tool}`; confirm to keep `{r_tool}` or re-enter using the registered tool name.")
            if extra_clars:
                res = res.model_copy(update={"clarifications": list(res.clarifications) + extra_clars})
        except TamperError:
            pass
        draft_id = secrets.token_hex(8)
        with self.lock:
            while len(self.drafts) >= MAX_DRAFTS:
                self.drafts.pop(next(iter(self.drafts)))
            self.drafts[draft_id] = res
        return 200, {"draft_id": draft_id, "route": route, "result": res.model_dump(mode="json"), **({"tool_resolutions": resolutions} if resolutions else {})}

    def _post_session(self, parts: list[str], body: dict) -> tuple[int, dict]:
        sid, action = parts[1], (parts[2] if len(parts) == 3 else None)
        if action == "end":
            return self.end_session(sid, reason="admin ended session")
        if action == "revoke":
            now_ts = self.now().timestamp()
            with self._admin_tx():
                self._end_session(sid, now_ts, status="revoked", reason="admin revoked session",
                                  audit_outcome="admin_session_revoke")
            self.cancel_escalations("session_revoked", sid)
            return 200, {"ok": True, "session_id": sid, "revoked": True}
        if action == "reset":
            now_ts = self.now().timestamp()
            with self._admin_tx():
                self._clear_session_state(sid, full_reset=True)
                min_w = self._safe_min_revoke_window()
                st = self.runtime.load()
                prev = st["sessions"].get(sid) or {}
                st["sessions"][sid] = _session_rec(
                    now_ts,
                    generation=int(prev.get("generation", 0)) + 1,
                    revoked_before_ts=float(prev.get("revoked_before_ts", 0.0) or 0.0),
                    revoked_generation=int(prev.get("revoked_generation", 0) or 0),
                    lease_until_ts=(now_ts + min_w) if min_w is not None else None,
                )
                self.runtime.save(st)
                with self.lock:
                    self._session_activity.pop(sid, None)
                self._audit_admin("admin_session_reset", sid, "admin reset session")
            self.cancel_escalations("session_reset", sid)
            return 200, {"ok": True, "session_id": sid, "reset": True}
        if action == "token":
            sid, tok = _require_sid(sid), secrets.token_urlsafe(32)
            now_ts = self.now().timestamp()
            with self._admin_tx(verify=False) as was_valid:
                min_w = self._safe_min_revoke_window()
                st = self.runtime.load()
                st["session_token_hashes"] = {
                    **{h: s for h, s in st["session_token_hashes"].items() if s != sid},
                    _hash_token(tok.encode()): sid,
                }
                prev = st["sessions"].get(sid) or {}
                was_active = prev.get("status", "active") == "active" and prev.get("ended_at") is None
                keep_grants = _grants_from_dict(prev.get("grants")) if was_active else _default_grants()
                st["sessions"][sid] = _session_rec(
                    now_ts,
                    generation=int(prev.get("generation", 0)) + 1,
                    revoked_before_ts=float(prev.get("revoked_before_ts", 0.0) or 0.0),
                    revoked_generation=int(prev.get("revoked_generation", 0) or 0),
                    lease_until_ts=(now_ts + min_w) if min_w is not None else None,
                    grants=keep_grants,
                )
                self.runtime.save(st)
                with self.lock:
                    self.compromised_sessions.discard(sid)
                    if was_active:
                        self.sessions.setdefault(sid, SessionState(session_id=sid, **keep_grants))
                        if min_w is not None and sid not in self._session_activity:
                            self._session_activity[sid] = (now_ts, time.monotonic())
                    else:
                        self.sessions[sid] = SessionState(session_id=sid)
                        if min_w is not None:
                            self._session_activity[sid] = (now_ts, time.monotonic())
                        else:
                            self._session_activity.pop(sid, None)
                self._audit_admin("admin_session_token", sid, "admin issued session token", advance_root=was_valid)
            return 200, {"session_id": sid, "token": tok}
        if action == "untaint":
            with self._admin_tx(lock_eval=True):
                was = self.vault.is_tainted(sid := _require_sid(sid))
                self.vault.untaint(sid)
                self._audit_admin("admin_session_update", sid, "admin untainted session")
            return 200, {"ok": True, "session_id": sid, "tainted": False, "cleared": was}
        if len(parts) != 2:
            raise HttpError(404, {"error": "not_found"})
        if extra := set(body) - SESSION_FIELDS:
            raise HttpError(400, {"error": "unknown_fields", "fields": sorted(extra)})
        now_ts = self.now().timestamp()
        with self._admin_tx(verify=False) as was_valid:
            min_w = self._safe_min_revoke_window()
            st = self.runtime.load()
            prev = st["sessions"].get(sid)
            if prev is not None and (prev.get("status", "active") != "active" or prev.get("ended_at") is not None):
                raise HttpError(409, {"ok": False, "error": "session_ended"})
            with self.lock:
                cur_state = self.sessions.get(sid) or SessionState(
                    session_id=sid, **_grants_from_dict((prev or {}).get("grants"))
                )
                upd = {k: v for k, v in body.items() if k != "step_up_auth"} | (
                    {"last_step_up_ts": now_ts if body["step_up_auth"] is True else None}
                    if "step_up_auth" in body else {}
                )
                self.sessions[sid] = s = SessionState.model_validate({**cur_state.model_dump(), **upd})
                if min_w is not None:
                    self._session_activity[sid] = (now_ts, time.monotonic())
            grants = {k: list(v) if isinstance(v := getattr(s, k), list) else v for k in _GRANT_KEYS}
            rec = dict(prev) if prev is not None else _session_rec(now_ts)
            rec["grants"] = grants
            if min_w is not None:
                rec["lease_until_ts"] = float(now_ts + min_w)
            st["sessions"][sid] = rec
            self.runtime.save(st)
            self._audit_admin(
                "admin_session_update", sid,
                f"admin updated session fields={','.join(sorted(body)) or 'none'}",
                advance_root=was_valid,
            )
        return 200, s.model_dump(mode="json")

    def admin_post(self, parts: list[str], body: dict) -> tuple[int, dict]:
        if parts in (["laws", "compile"], ["laws", "confirm"]):
            return (self._compile_law if parts[1] == "compile" else self._admin_confirm_law)(body)
        if parts and parts[0] == "sessions":
            return self._post_session(parts, body)
        if len(parts) == 3 and parts[0] == "tools" and parts[2] == "approve":
            return self._admin_approve_tool(parts[1], body)
        if parts in (["tools", "sync"], ["tools", "resolve"]):
            try:
                if parts[1] == "resolve":
                    self.load_registry()
                    return 200, resolve_tool(str(body.get("span") or ""), self.registry)
                if not isinstance(body.get("tools"), list):
                    raise HttpError(400, {"error": "tools must be a list"})
                return 200, {"ok": True, **self.sync_tools(body["tools"])}
            except TamperError:
                raise HttpError(403, {"ok": False, "error": "registry_tampered"}) from None
            except ValueError as e:
                raise HttpError(400, {"error": "invalid_tool", "detail": str(e)}) from None
        if len(parts) == 3 and parts[0] == "escalations" and parts[2] in ("approve", "deny", "decide"):
            if (choice := body.get("decision") if parts[2] == "decide" else parts[2]) not in ("approve", "deny"):
                raise HttpError(400, {"error": "decision must be 'approve' or 'deny'"})
            return self.decide_escalation(parts[1], choice == "approve", body.get("expected_call_hash"))
        if parts == ["warrants"]:
            call = ToolCall.model_validate({k: body.get(k, d) for k, d in (("tool", ""), ("args", {}), ("channel", "tool"), ("target_agent", None), ("session_id", "default"))})
            ttl, ch, ts = float(body.get("ttl_s", MAX_WARRANT_TTL_S)), call_hash(call), self.now()
            try:
                warrant = self.warrants.issue(
                    call, ch, [str(x) for x in (body.get("law_ids") or [])],
                    str(body.get("escalation_id") or f"warrant-{secrets.token_hex(6)}"),
                    ts.timestamp(), ttl_s=ttl,
                    session_generation=self._session_generation(call.session_id),
                )
            except (ValueError, TypeError) as e:
                raise HttpError(400, {"error": "invalid_warrant_request", "detail": str(e)}) from None
            self._audit_admin("warrant_issued", call.session_id, f"admin issued warrant ttl_s={ttl:g}", ts.isoformat(), advance_root=None, tool=self.sanitize_tool_label(call.tool), warrant_id=warrant.warrant_id, call_hash=ch)
            return 200, {"ok": True, "warrant": warrant.model_dump(mode="json")}
        if parts == ["honeytokens"]:
            with self._admin_tx():
                try:
                    raw_toks = body.get("tokens")
                    if "tokens" in body and (not isinstance(raw_toks, list) or not raw_toks):
                        raise ValueError("tokens must be a non-empty list")
                    added = self.honeytokens.register_many(raw_toks) if "tokens" in body else [self.honeytokens.register(str(body.get("token_id", "")), str(body.get("category", "")), str(body.get("value", "")))]
                except ValueError as e:
                    raise HttpError(400, {"error": "invalid_honeytoken", "detail": str(e)}) from None
                self._audit_admin("honeytoken_planted", "__admin__", f"planted honeytokens={','.join(a['token_id'] for a in added)}")
                return 200, {"ok": True, "added": added, "total": len(self.honeytokens.list_metadata())}
        raise HttpError(404, {"error": "not_found"})

    def _admin_confirm_law(self, body: dict) -> tuple[int, dict]:
        if (raw_secret := body.get("secret_value")) is not None:
            try:
                if not isinstance(raw_secret, str): raise ValueError("secret_value must be a string")
                _build_token("HT-SECRET-CHECK", "bound_secret", raw_secret)
            except ValueError as e:
                raise HttpError(400, {"error": "invalid_secret_value", "detail": str(e)}) from None
        with self.lock:
            if (res := self.drafts.get(draft_id := str(body.get("draft_id")))) is None:
                raise HttpError(404, {"error": "unknown_draft"})
            if res.rejected:
                raise HttpError(400, {"error": "rejected", "rejected": res.rejected.model_dump(mode="json")})
            if (needs_clar := bool(res.low_confidence or res.clarifications)) and body.get("override_low_confidence") is not True:
                raise HttpError(409, {"error": "clarifications_required", "clarifications": res.clarifications})
            skipped, _ = (len(res.clarifications) if needs_clar else 0), self.drafts.pop(draft_id)
        with self._admin_tx():
            added, total, ts, laws_mac = self.laws.append(res.rules), len(self.laws.load()), self.now().isoformat(), self.laws.current_hmac()
            reason = f"enacted {','.join(r.id for r in added)}" + (f" override_low_confidence=true skipped_clarifications={skipped}" if needs_clar else "")
            self.state.record_audit(lambda root: self.audit.append_law_anchor(total, laws_mac, reason, ts, state_root=root))
            bound_meta = self.honeytokens.register(f"HT-SECRET-{added[0].id}", "bound_secret", raw_secret) if raw_secret is not None else None
            if bound_meta is not None:
                self._audit_admin("honeytoken_planted", "__admin__", f"bound secret for {added[0].id} token={bound_meta['token_id']}", ts)
        return 200, {"ok": True, "added": [r.model_dump(mode="json") for r in added], "total": total, **({"bound_secret": bound_meta} if bound_meta is not None else {})}

    def _admin_approve_tool(self, name: str, body: dict) -> tuple[int, dict]:
        opt_bool = lambda v: v is None or isinstance(v, bool)  # noqa: E731
        for key, pred, err, detail in (
            ("categories", lambda v: isinstance(v, list), "categories must be a list", None),
            ("data_classes", lambda v: v is None or (isinstance(v, list) and all(isinstance(x, str) for x in v)), "data_classes must be a list of strings", None),
            ("fs_write", opt_bool, "invalid_tool_flags", "fs_write and unscrubbable_secret must be booleans"),
            ("unscrubbable_secret", opt_bool, "invalid_tool_flags", "fs_write and unscrubbable_secret must be booleans"),
            ("detokenize_sinks", lambda v: v is None or isinstance(v, dict), "invalid_detokenize_sinks", "detokenize_sinks must be an object"),
        ):
            if not pred(body.get(key)):
                raise HttpError(400, {"error": err, **({"detail": detail} if detail else {})})
        ack, ts = body.get("acknowledge_dropped_categories") is True, self.now().isoformat()
        with self._admin_tx():
            try:
                enacted = {c for r in self.laws.load() for c in getattr(r, "categories", ())}
                rec = self.registry.approve(name, [str(c) for c in body["categories"]], ts, data_classes=body.get("data_classes"), fs_write=body.get("fs_write"),
                                            unscrubbable_secret=body.get("unscrubbable_secret"), detokenize_sinks=body.get("detokenize_sinks"),
                                            protected_categories=enacted | HIGH_RISK_CATEGORIES, acknowledge_dropped_categories=ack)
            except KeyError:
                raise HttpError(404, {"error": "unknown_tool"}) from None
            except DroppedSuggestedCategoriesError as e:
                raise HttpError(409, {"ok": False, "error": "dropped_suggested_categories", "tool": e.tool, "suggested_categories": e.suggested_categories,
                                      "dropped_categories": e.dropped_categories, "hint": "Pass acknowledge_dropped_categories=true to confirm omitting suggested risk categories."}) from None
            except ValueError as e:
                raise HttpError(400, {"error": "invalid_categories", "detail": str(e)}) from None
            reg_count, reg_hmac = len(self.registry.load()), self.registry.current_hmac()
            dropped = [c for c in rec.suggested_categories if c not in rec.categories]
            reason = f"approved with categories={list(rec.categories)}" + (f" dropped_categories={dropped}" + (" acknowledge_dropped_categories=true" if ack else "") if dropped else "")
            self.state.record_audit(lambda root: self.audit.append_tool_event("tool_approved", self.sanitize_tool_label(rec.name), reason, ts, registry_count=reg_count, registry_hmac=reg_hmac, state_root=root))
        return 200, {"ok": True, "tool": rec.model_dump(mode="json")}

    def _export_tests(self) -> str:
        try:
            from enforcer.testgen import generate_pytest
        except ModuleNotFoundError:
            raise HttpError(501, {"error": "testgen_unavailable"}) from None
        return generate_pytest(self.load_laws())

    def _honeytokens_meta(self) -> list[dict]:
        if self.state.honeytokens_deleted:
            raise TamperError("deleted")
        return self.honeytokens.list_metadata()

    def admin_get(self, parts: list[str]) -> tuple[int, dict]:
        if parts == ["escalations"]:
            return 200, {"pending": self.pending_escalations()}
        if parts == ["audit"]:
            try:
                entries = [e.model_dump(mode="json") for e in self.audit.entries()]
            except TamperError:
                entries = []
            return 200, {"valid": self.audit.verify_chain(), "entries": entries}
        routes = {
            ("laws",): ("rules", [], lambda: [r.model_dump(mode="json") for r in self.load_laws()]),
            ("laws", "openshell"): ("yaml", "", lambda: to_openshell_yaml(self.load_laws())),
            ("laws", "export-tests"): ("pytest_code", "", self._export_tests),
            ("tools",): ("tools", {}, lambda: {k: v.model_dump(mode="json") for k, v in sorted(self.load_registry().items())}),
            ("honeytokens",): ("tokens", [], self._honeytokens_meta),
            ("taint",): ("sessions", {}, self.vault.all_tainted),
        }
        if (spec := routes.get(tuple(parts))) is None:
            raise HttpError(404, {"error": "not_found"})
        with (self.lock if parts == ["honeytokens"] else nullcontext()):
            extra = {"compromised_sessions": sorted(self.compromised_sessions)} if parts == ["honeytokens"] else {}
        try:
            return 200, {"valid": True, spec[0]: spec[2](), **extra}
        except TamperError:
            return 200, {"valid": False, spec[0]: spec[1], **extra}

    def healthz(self) -> dict:
        r = self.state.verify_all()
        return {"ok": r.all_valid, "laws_count": r.laws_count, "laws_valid": r.laws_valid, "audit_valid": r.audit_valid,
                "state_valid": r.state_valid, "witness_configured": r.witness_configured, "witness_valid": r.witness_valid}


class Handler(BaseHTTPRequestHandler):
    server: ThreadingHTTPServer

    def log_message(self, *args: object) -> None:
        return

    def do_GET(self) -> None:  # noqa: N802
        self._handle("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._handle("POST")

    def _send(self, code: int, obj: dict) -> None:
        raw = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _body(self) -> dict:
        try:
            n = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            raise HttpError(400, {"error": "bad_length"}) from None
        if not 0 <= n <= MAX_BODY:
            raise HttpError(413, {"error": "too_large"})
        try:
            if isinstance(body := json.loads(self.rfile.read(n) or b"{}"), dict):
                return body
        except (json.JSONDecodeError, UnicodeDecodeError):
            pass
        raise HttpError(400, {"error": "bad_json"})

    def _route(self, method: str) -> tuple[int, dict]:
        app, path = self.server.app, urlsplit(self.path).path
        if method == "GET" and path == "/healthz":
            return (200 if (hz := app.healthz())["ok"] else 503), hz
        role, bound = app.auth(self.headers.get("Authorization", ""))
        if path == "/session/end" and method == "POST":
            if role != "agent" or bound is None:
                raise HttpError(401, {"error": "unauthorized"})
            body = self._body()
            if "session_id" in body and body["session_id"] != bound:
                raise HttpError(403, {"error": "session_mismatch"})
            return app.end_session(bound, reason="agent ended session")
        if path in ("/tools/call", "/mcp") and method == "POST":
            if role != "agent" or bound is None:
                raise HttpError(401, {"error": "unauthorized"})
            if path == "/tools/call":
                return app.tools_call(self._body(), bound_session=bound)
            return (202, {}) if (reply := handle_jsonrpc(self._body(), app, bound_session=bound)) is None else (200, reply)
        if path.startswith("/admin/"):
            if role != "admin":
                raise HttpError(401 if role is None else 403, {"error": "unauthorized" if role is None else "forbidden"})
            parts = path.removeprefix("/admin/").strip("/").split("/")
            return app.admin_post(parts, self._body()) if method == "POST" else app.admin_get(parts)
        raise HttpError(404, {"error": "not_found"})

    def _handle(self, method: str) -> None:
        try:
            self._send(*self._route(method))
        except HttpError as e:
            self._send(e.code, e.body)
        except ValidationError as e:
            self._send(400, {"error": "invalid", "detail": e.errors(include_input=False, include_url=False)})
        except Exception:
            self._send(500, {"error": "internal"})


class _Server(ThreadingHTTPServer):
    request_queue_size, daemon_threads = 64, True

    def server_close(self) -> None:
        try:
            if hasattr(self, "app"):
                self.app.close()
        finally:
            super().server_close()


def create_server(state_dir, admin_token, agent_token, hmac_key, host="127.0.0.1", port=0,
                  upstream_url="", upstream_token="", clock=None, detector=None, escalation_timeout_s: float | None = None,
                  honeytokens: HoneytokenRegistry | None = None, upstream_mcp_cmd: str = "", upstream_mcp_url: str = "",
                  witness_path: str | Path | None = None) -> ThreadingHTTPServer:
    srv = _Server((host, port), Handler)
    srv.app = Enforcer(state_dir, admin_token, agent_token, hmac_key.encode() if isinstance(hmac_key, str) else hmac_key,
                       upstream_url, upstream_token, clock, detector, escalation_timeout_s, honeytokens=honeytokens,
                       upstream_mcp_cmd=upstream_mcp_cmd, upstream_mcp_url=upstream_mcp_url, witness_path=witness_path)
    return srv


def main() -> None:
    env, host = os.environ, os.environ.get("ENFORCER_HOST", "127.0.0.1")
    _check_non_loopback_dev_tokens(host, env)
    srv = create_server(env.get("ENFORCER_STATE_DIR", "enforcer_state"), env.get("ADMIN_TOKEN", ""), env.get("AGENT_TOKEN", ""),
                        env.get("ENFORCER_HMAC_KEY", ""), host=host, port=int(env.get("ENFORCER_PORT", "8095")),
                        upstream_url=env.get("UPSTREAM_URL", ""), upstream_token=env.get("UPSTREAM_TOKEN", ""),
                        upstream_mcp_cmd=env.get("UPSTREAM_MCP_CMD", ""), upstream_mcp_url=env.get("UPSTREAM_MCP_URL", ""),
                        witness_path=env.get("ENFORCER_WITNESS_PATH") or None)
    if srv.app.state.witness is None:
        print("WARNING: ENFORCER_WITNESS_PATH is unset; standalone runs cannot detect full state-directory wipes.", file=sys.stderr, flush=True)
    print(f"enforcer on http://{host}:{srv.server_address[1]}", flush=True)
    try:
        srv.serve_forever()
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
