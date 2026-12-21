"""Police Proxy: fail-closed HTTP server between agent and tools."""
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
from urllib.parse import unquote, urlsplit

from pydantic import ValidationError

from enforcer.budgets import BudgetLedger
from enforcer.detectors import Detector, SECRET_HINT_RE, _clean_text, decode_layers, has_secret_value
from enforcer.engine import (LawIndex, _is_code_exec_tool, _is_outbound, _is_write_file_tool,
                             _match_key, evaluate, evaluate_response, matching_budget_rules)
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
ESCALATION_TIMEOUT_S = 120.0
HIGH_RISK_CATEGORIES = frozenset({
    "financial", "outbound", "destructive", "code_execution", "identity_access", "agent_delegation", "bulk_export"})
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_DEV_DEFAULT_SECRETS = {"ADMIN_TOKEN": "admin-dev", "AGENT_TOKEN": "agent-dev", "ENFORCER_HMAC_KEY": "hmac-dev"}


class HttpError(Exception):
    def __init__(self, code: int, body: dict):
        self.code, self.body = code, body


def _dump(obj: Any) -> dict[str, Any]: return obj.model_dump(mode="json")
def _hash_token(token: bytes) -> str: return hashlib.sha256(token).hexdigest()
def _tag(law_ids: list[str]) -> str: return f"[{', '.join(law_ids)}]"
def _is_active(rec: dict[str, Any] | None) -> bool:
    return bool(rec) and rec.get("status", "active") == "active" and rec.get("ended_at") is None
def _max_wall(prev: Any, ts: float) -> float: return float(ts) if prev is None else max(float(prev), float(ts))


def _err(code: int, error: str, *, ok: bool | None = None, **extra: Any) -> HttpError:
    body: dict[str, Any] = {"error": error, **extra}
    return HttpError(code, {"ok": ok, **body} if ok is not None else body)


def _check_non_loopback_dev_tokens(host: str, env: dict[str, str] | os._Environ[str]) -> None:
    if host.strip().strip("[]").lower() in _LOOPBACK_HOSTS or env.get("ENFORCER_ALLOW_DEV_TOKENS") == "1":
        return
    if weak := [k for k, v in _DEV_DEFAULT_SECRETS.items() if env.get(k, "") == v]:
        raise SystemExit(f"Refusing non-loopback bind {host!r} with default dev secret(s): {', '.join(weak)}. "
                         "Set strong values or ENFORCER_ALLOW_DEV_TOKENS=1.")


def _deny_body(dec: Decision, error: str | None = None, **extra) -> dict:
    return {"ok": False, "decision": "deny", **({"error": error} if error else {}), **_dump(dec), **extra}


def _warrant_fields(final: Decision, h: str, w) -> dict:
    return {**_dump(final), "decision": "allow", "call_hash": h, "warrant_id": w.warrant_id, "warrant": _dump(w)}


def _ht_match(nl: str, tids: list[str], findings) -> RuleMatch:
    return RuleMatch(law_id="HONEYTOKEN", rule_type="data", verdict="deny", nl=nl,
                     reason=f"honeytoken tripped: {', '.join(tids)}", findings=list(findings))


def args_display(call: ToolCall) -> str:
    return f"{call.tool}({', '.join(f'{k}={json.dumps(v, ensure_ascii=False)}' for k, v in call.args.items())})"


def _require_sid(raw: str) -> str:
    sid = unquote(raw)
    if not sid.strip() or sid != sid.strip() or len(sid) > 128 or any(ord(c) < 32 or ord(c) == 127 for c in sid):
        raise _err(400, "invalid_session_id")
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
    body = {"tool": call.tool, "args": call.args, "channel": call.channel,
            "target_agent": call.target_agent, "session_id": call.session_id}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()


def _default_grants() -> dict[str, Any]:
    return dict(human_approval=False, approved_tools=[], last_step_up_ts=None, approval_flag=False, reviewed_tools=[])


def _grants_from_dict(raw: dict[str, Any] | None) -> dict[str, Any]:
    return {k: (list(v) if isinstance(v := raw[k], list) else v) if (isinstance(raw, dict) and k in raw) else d
            for k, d in _default_grants().items()}


def _session_rec(now_ts: float, *, status: str = "active", generation: int = 1, ended_at: float | None = None,
                 revoked_before_ts: float = 0.0, revoked_generation: int = 0, lease_until_ts: float | None = None,
                 grants: dict[str, Any] | None = None, last_active_wall: float | None = None,
                 created_at: float | None = None) -> dict[str, Any]:
    return dict(status=status, generation=int(generation),
                created_at=float(now_ts if created_at is None else created_at), ended_at=ended_at,
                last_active_wall=_max_wall(last_active_wall, now_ts), revoked_before_ts=float(revoked_before_ts),
                revoked_generation=int(revoked_generation),
                lease_until_ts=None if lease_until_ts is None else float(lease_until_ts),
                grants=_grants_from_dict(grants))


def _min_session_revoke_window(rules: list) -> float | None:
    ws = [float(r.within_s) for r in rules if getattr(r, "type", None) == "action"
          and getattr(r, "require", None) == "session_revoke" and getattr(r, "within_s", None) is not None]
    return min(ws) if ws else None


def _decision_deny_meta(d: Decision) -> tuple[str | None, str | None]:
    if d.outcome != "deny":
        return None, None
    reasons = [m.reason for m in d.matched]
    cs = any("requirement 'code_scan' not met" in r for r in reasons)
    err = next((e for e in ("session_lease_expired", "session_clock_rollback", "session_ended")
                if any(e in r for r in reasons)), "code_scan_denied" if cs else None)
    return ("code_scan_denied" if cs else None), err


def _strip_session_entries(st: dict[str, dict[str, Any]], sid: str, *, full_reset: bool) -> bool:
    changed = any(st[sec].pop(sid, None) is not None for sec in ("window", "session_taint"))
    for s, keep in (("session_token_hashes", lambda v: v != sid), ("vault_meta", lambda v: v.get("session_id") != sid)):
        changed |= len(f := {k: v for k, v in st[s].items() if keep(v)}) != len(st[s])
        st[s] = f
    if laws_bud := st["budgets"].get(sid):
        changed |= full_reset or any(b.pop("session", None) is not None for b in laws_bud.values())
        st["budgets"][sid] = {lid: b for lid, b in laws_bud.items() if b}
        if full_reset or not st["budgets"][sid]:
            del st["budgets"][sid]
    return changed


class Enforcer:
    """Policy enforcement state backed by StateManager (4 signed stores + audit.jsonl + optional WitnessHead)."""

    def __init__(self, state_dir, admin_token, agent_token, hmac_key, upstream_url, upstream_token, clock, detector,
                 escalation_timeout_s: float | None = None, honeytokens: HoneytokenRegistry | None = None,
                 allow_escalation_hold: bool = True, upstream_mcp_cmd: str = "", upstream_mcp_url: str = "",
                 witness_path: str | Path | None = None):
        if not admin_token or not agent_token or admin_token == agent_token:
            raise ValueError("admin and agent tokens must be set and different")
        self.upstream, mcp_url = _validate_upstream_url(upstream_url), _validate_upstream_url(upstream_mcp_url)
        mcp_on = bool((upstream_mcp_cmd or "").strip() or mcp_url)
        self.upstream_mcp = (
            UpstreamMCPClient(cmd=upstream_mcp_cmd or "", url=mcp_url, token=upstream_token) if mcp_on else None
        )
        wp = witness_path if witness_path is not None else (os.environ.get("ENFORCER_WITNESS_PATH") or None)
        self.state = StateManager(Path(state_dir), hmac_key, honeytokens=honeytokens, witness_path=wp)
        self.laws, self.registry, self.honeytokens = self.state.laws, self.state.registry, self.state.honeytokens
        self.runtime = rt = self.state.runtime
        self.audit, self.warrants = self.state.audit, WarrantAuthority(hmac_key, runtime_store=rt)
        self.window, self.budgets, self.vault = SessionWindow(runtime_store=rt), BudgetLedger(rt), DataVault(rt)
        self.eval_lock, self.lock = threading.Lock(), threading.Lock()
        self.admin, self.agent, self.upstream_token = admin_token.encode(), agent_token.encode(), upstream_token
        self.clock, self.detector = clock or (lambda: datetime.now(timezone.utc)), detector or Detector()
        self._session_activity: dict[str, tuple[float, float]] = {}
        try: self.compromised_sessions: set[str] = set(self.audit.compromised_sessions())
        except TamperError: self.compromised_sessions = set()
        self.drafts, self.escalations, self._index_cache = {}, {}, None
        self.escalation_timeout_s = float(escalation_timeout_s if escalation_timeout_s is not None
                                          else os.environ.get("ESCALATION_TIMEOUT_S", ESCALATION_TIMEOUT_S))
        self.allow_escalation_hold = bool(allow_escalation_hold)

    def now(self) -> datetime:
        t = self.clock()
        return t if isinstance(t, datetime) else datetime.fromtimestamp(t, timezone.utc)

    def _ts(self) -> str: return self.now().isoformat()

    def _is_comp(self, sid: str) -> bool:
        with self.lock:
            return sid in self.compromised_sessions

    def _touch(self, sid: str, now_ts: float) -> None:
        with self.lock:
            self._session_activity[sid] = (now_ts, time.monotonic())

    def auth(self, header: str) -> tuple[str | None, str | None]:
        if not (token := header.removeprefix("Bearer ").encode() if header.startswith("Bearer ") else b""):
            return None, None
        for expected, role, sid in ((self.admin, "admin", None), (self.agent, "agent", "default")):
            if hmac.compare_digest(token, expected):
                return role, sid
        try: hashes = list(self.runtime.read()["session_token_hashes"].items())
        except TamperError: return None, None
        digest = _hash_token(token)
        hits = [sid for sh, sid in hashes if hmac.compare_digest(digest, sh)]
        return ("agent", hits[-1]) if hits else (None, None)

    def close(self) -> None:
        if self.upstream_mcp is not None:
            self.upstream_mcp.close()

    def _record(self, writer, *, adv: bool | None = None):
        return self.state.record_audit(writer, advance_root=self.state.verify_all().all_valid if adv is None else adv)

    def _audit_dec(self, d: Decision, out: str | None = None, *, ch: str | None = None,
                   wid: str | None = None, adv: bool | None = True) -> None:
        self._record(lambda r: self.audit.append(d, out, call_hash=ch, warrant_id=wid, state_root=r), adv=adv)

    def _audit_tool(self, out: str, tool: str, reason: str, ts: str, cnt: int, mac: str) -> None:
        self.state.record_audit(lambda r: self.audit.append_tool_event(out, tool, reason, ts, cnt, mac, state_root=r))

    def _audit_admin(self, k: str, sid: str, m: str, ts: str | None = None, *, adv: bool | None = True, **kw) -> None:
        self._record(lambda r: self.audit.append_admin_event(k, sid, m, ts or self._ts(), state_root=r, **kw), adv=adv)

    @contextmanager
    def _admin_tx(self, *, lock_eval: bool = False):
        with (self.eval_lock if lock_eval else nullcontext()), self.state.tx_lock:
            try: yield self.state.verify_all(raise_on_error=True).all_valid
            except TamperError as e: raise _err(403, _tamper_error_code(e), ok=False) from None

    def _hydrate_session(self, sid: str) -> SessionState:
        rec = self.runtime.read()["sessions"].get(sid)
        with self.lock: act, comp = self._session_activity.get(sid), sid in self.compromised_sessions
        status = "compromised" if comp else (rec.get("status", "active") if rec else "active")
        ended_at = rec.get("ended_at") if rec else None
        active = status == "active" and ended_at is None
        walls = [float(v) for v in (rec.get("last_active_wall") if (rec and active) else None,
                                    act[0] if act else None) if v is not None]
        grants = _grants_from_dict(rec.get("grants")) if (rec and active) else _default_grants()
        return SessionState(session_id=sid, **grants, status=status, ended_at=ended_at,
                            revoked_before_ts=float(rec.get("revoked_before_ts", 0.0) or 0.0) if rec else 0.0,
                            lease_until_ts=rec.get("lease_until_ts") if rec else None,
                            last_active_wall=max(walls) if walls else None, last_active_mono=act[1] if act else None)

    def _session_meta(self, sid: str) -> tuple[int, str, bool, float, int]:
        rec, comp = self.runtime.read()["sessions"].get(sid), self._is_comp(sid)
        if rec is None:
            return 0, ("compromised" if comp else "active"), comp, 0.0, 0
        return (int(rec.get("generation", 1)), str(rec.get("status", "active")), comp,
                float(rec.get("revoked_before_ts", 0.0) or 0.0), int(rec.get("revoked_generation", 0) or 0))

    def _maybe_checkpoint_lease(self, sid: str, rules: list, now_ts: float) -> None:
        if (min_w := _min_session_revoke_window(rules)) is None:
            return
        rec = self.runtime.read()["sessions"].get(sid)
        lease = rec.get("lease_until_ts") if rec is not None else None
        if _is_active(rec) and lease is not None and (min_w / 2.0) <= (float(lease) - now_ts) <= min_w:
            return
        st = self.runtime.load()
        if not _is_active(cur := dict(st["sessions"].get(sid) or _session_rec(now_ts))):
            return
        cur["lease_until_ts"] = float(now_ts + min_w)
        cur["last_active_wall"] = _max_wall(cur.get("last_active_wall"), now_ts)
        st["sessions"][sid] = cur
        self.runtime.save(st)

    def _record_code_provenance(self, call: ToolCall, rules: list) -> None:
        key = _match_key(call.tool)
        if not (key == "fs_write" or _is_write_file_tool(key)
                or (self.registry.has_tools() and self.registry.fs_write_for(call.tool))):
            return
        try: from enforcer.codescan import extract_write_provenance, record_written_file
        except ModuleNotFoundError:
            if any(getattr(r, "require", None) == "code_scan" for r in rules):
                raise
            return
        if not (realpaths := (prov_t := extract_write_provenance(call.args))[0]):
            return
        _, content, ambiguous = prov_t
        if ambiguous or content is None:
            if any(p in self.runtime.read()["code_provenance"] for p in realpaths):
                mut = self.runtime.load()
                if any([mut["code_provenance"].pop(p, None) is not None for p in realpaths]):
                    self.runtime.save(mut)
            return
        mut = self.runtime.load()
        mut["code_provenance"][realpaths[0]] = record_written_file(realpaths[0], content, call.session_id)
        self.runtime.save(mut)

    def _end_session(self, sid: str, now_ts: float, *, status: str = "ended", reason: str = "session ended",
                     audit_outcome: str = "admin_session_end", full_reset: bool = False,
                     write_audit: bool = True, adv: bool | None = True) -> dict[str, Any]:
        with self.state.tx_lock:
            st = self.runtime.load()
            _strip_session_entries(st, sid, full_reset=full_reset)
            prev, now_f = st["sessions"].get(sid) or {}, float(now_ts)
            cur_gen = int(prev.get("generation", 1))
            rec = _session_rec(now_f, status=status, generation=cur_gen + 1, ended_at=now_f,
                               created_at=float(prev.get("created_at", now_f)),
                               revoked_before_ts=max(float(prev.get("revoked_before_ts", 0.0) or 0.0), now_f),
                               revoked_generation=max(int(prev.get("revoked_generation", 0) or 0), cur_gen))
            st["sessions"][sid] = rec
            self.runtime.save(st)
            self.vault.clear_session(sid)
            with self.lock:
                self._session_activity.pop(sid, None)
                self.compromised_sessions.add(sid) if status == "compromised" else (
                    self.compromised_sessions.discard(sid) if full_reset else None)
            if write_audit:
                ts_iso = datetime.fromtimestamp(now_f, timezone.utc).isoformat()
                self._audit_admin(audit_outcome, sid, reason, ts_iso, adv=adv)
            return rec

    def end_session(self, sid: str, *, reason: str = "agent_session_end") -> tuple[int, dict]:
        sid, now_ts = _require_sid(sid), self.now().timestamp()
        with self._admin_tx(): rec = self._end_session(sid, now_ts, status="ended", reason=reason)
        self.cancel_escalations("session_ended", sid)
        return 200, {"ok": True, "session_id": sid, "ended": True,
                     "ended_at": rec["ended_at"], "revoked_before_ts": rec["revoked_before_ts"]}

    def _trip_honeytoken(self, sid: str, tool: str, tids: list[str], now: datetime, *, err: str = "honeytoken_tripped",
                         matched=(), ch: str | None = None, extra: dict | None = None) -> tuple[int, dict]:
        d = Decision(outcome="deny", tool=tool, session_id=sid, matched=list(matched),
                     reason=f"[HONEYTOKEN] {err}: {', '.join(tids)}", evaluated_at=now.isoformat())
        self._end_session(sid, now.timestamp(), status="compromised", reason=err, write_audit=False)
        self._audit_dec(d, "honeytoken_tripped", ch=ch)
        return 403, _deny_body(d, err, honeytoken_ids=tids, session_revoked=True, **(extra or {}))

    def _policy_deny(self, call: ToolCall, now: datetime, err: str, reason: str, *, law_id: str | None = None,
                     nl: str = "", rule_reason: str = "", findings=(), matched=None, outcome: str | None = None,
                     ch: str | None = None, extra: dict | None = None, status: int = 403,
                     adv: bool | None = True) -> tuple[int, dict]:
        ms = list(matched) if matched is not None else [RuleMatch(law_id=law_id, rule_type="data", verdict="deny",
            nl=nl, reason=rule_reason or reason, findings=list(findings))] if law_id else []
        d = Decision(outcome="deny", tool=call.tool, session_id=call.session_id, matched=ms,
                     reason=reason, evaluated_at=now.isoformat())
        self._audit_dec(d, outcome, ch=ch, adv=adv)
        return status, _deny_body(d, err, **(extra or {}))

    def _anchored(self, store, anchor_fn, label: str):
        with self.state.tx_lock:
            data, anchor = store.load(), anchor_fn()
            if anchor is not None and anchor != (len(data), store.current_hmac()):
                raise TamperError(f"{label} rollback or deletion detected")
            return data

    def load_laws(self) -> list: return self._anchored(self.laws, self.audit.latest_law_anchor, "laws")
    def load_registry(self) -> dict: return self._anchored(self.registry, self.audit.latest_registry_anchor, "registry")

    def _execute_and_inspect(self, call: ToolCall, rules: list, now: datetime, approved_ids: set[str] | None = None,
                             extra: dict | None = None, exec_call: ToolCall | None = None) -> tuple[int, dict]:
        try:
            sg, ss, sc, _, _ = self._session_meta(call.session_id)
            code, out = self.execute(exec_call or call)
            cg, cs, cc, _, _ = self._session_meta(call.session_id)
        except Exception as e: return self._audit_error_deny(call, now, e)
        if cg != sg or (ss == "active" and cs != "active") or (not sc and cc):
            drop_err = "session_revoked" if (cs in ("revoked", "compromised") or cc) else "session_ended"
            msg = f"{drop_err}: upstream response dropped because session ended mid-flight"
            return self._policy_deny(call, self.now(), drop_err, msg, extra={"session_revoked": True})
        if code == 200 and not (isinstance(out, dict) and out.get("executed") == "local_stub"):
            try:
                sess = self._hydrate_session(call.session_id)
                rr = [r for r in rules if not (r.verdict == "escalate" and r.id in (approved_ids or ()))]
                if rd := evaluate_response(call, out, rr, sess, self.detector, now=now, registry=self.registry):
                    self._audit_dec(rd, "response_denied", adv=None)
                    return 403, _deny_body(rd, "response_blocked")
                sc_t = ("all_outbound", "target_agent", "logs")
                sc = [r for r in rules if isinstance(r, DataRule) and r.scope in sc_t]
                cvs = [r.custom_value for r in sc if r.custom_value]
                ents = {e for r in sc for e in r.entities} | (
                    {"SECRET"} if any(SECRET_HINT_RE.search(v) for v in cvs) else set())
                rec = self.registry.load().get(call.tool) if self.registry.is_approved(call.tool) else None
                unscrub = bool(rec and rec.unscrubbable_secret)
                if ents or cvs or self.honeytokens.has_tokens() or unscrub:
                    st, ht = self.sanitize_tool_label(call.tool), (
                        self.honeytokens if self.honeytokens.has_tokens() else None)
                    with self.eval_lock, self.state.tx_lock:
                        out, vi = self.vault.scrub_response(
                            call.session_id, st, out, active_entities=ents, custom_values=cvs,
                            honeytokens=ht, is_unscrubbable_tool=unscrub, ts=now.isoformat())
                        if vi["dirty"]:
                            es = sorted({m["entity"] for m in vi["minted"]})
                            msg = (f"session_tainted: tool={st}" if vi["tainted"] else
                                   f"response_vaulted: tool={st} entities={es} handles={len(vi['minted'])}")
                            self._audit_admin("admin_session_update", call.session_id, msg, now.isoformat(), tool=st)
            except Exception as e: return self._audit_error_deny(call, now, e)
        return (code, {**(out if isinstance(out, dict) else {"result": out}), **extra}) if extra else (code, out)

    def execute(self, call: ToolCall) -> tuple[int, dict]:
        c = call
        if self.upstream_mcp is not None:
            try:
                res = self.upstream_mcp.tools_call(c.tool, c.args)
                return 200, {"ok": not bool(res.get("isError")), "decision": "allow",
                             "tool": c.tool, "executed": "upstream_mcp", "result": res}
            except UpstreamMCPError as e: return 502, {"ok": False, "error": e.code, "reason": e.reason}
        if not self.upstream:
            return 200, {"ok": True, "decision": "allow", "tool": c.tool, "args": c.args, "executed": "local_stub"}
        hdrs = {"Content-Type": "application/json", "Authorization": f"Bearer {self.upstream_token}"}
        req = urllib.request.Request(f"{self.upstream}/tools/call", method="POST",
                                     data=json.dumps({"tool": c.tool, "args": c.args}).encode(), headers=hdrs)
        try:
            with _OPENER.open(req, timeout=30) as r: return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e: return e.code, {"ok": False, "error": "upstream_error", "status": e.code}
        except (urllib.error.URLError, OSError, ValueError): return 502, {"ok": False, "error": "upstream_unreachable"}

    def sync_tools(self, tools_list: list[dict]) -> dict:
        ts = self.now().isoformat()
        with self.state.tx_lock:
            self.load_registry()
            prev_mac, out = self.registry.current_hmac(), self.registry.sync_from_mcp(tools_list, ts)
            reg_count, reg_hmac = len(out["tools"]), self.registry.current_hmac()
            labels = (("quarantined", "new upstream tool quarantined"),
                      ("re_quarantined", "tool schema changed: re-quarantined"))
            events = [(self.sanitize_tool_label(n), msg) for key, msg in labels for n in out[key]] or (
                [("__admin__", "tools_synced: registry updated")] if reg_hmac != prev_mac else [])
            for sn, msg in events:
                self._audit_tool("tool_quarantined", sn, msg, ts, reg_count, reg_hmac)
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
        is_sec = has_secret_value(cleaned) or any(has_secret_value(dec) for dec, _ in decode_layers(cleaned))
        return ("secret_in_tool_name", []) if is_sec else (None, [])

    def sanitize_tool_label(self, tool: str) -> str:
        try: err, _ = self.check_tool_name(tool)
        except Exception: return REDACTED_TOOL_LABEL
        return REDACTED_TOOL_LABEL if err is not None else tool

    def _law_index(self, rules: list) -> LawIndex:
        sig = self.laws.current_hmac()
        if not (self._index_cache and self._index_cache[0] == sig and self._index_cache[1] == len(rules)):
            self._index_cache = (sig, len(rules), LawIndex(rules))
        return self._index_cache[2]

    def _outbound_texts(self, call: ToolCall) -> list[str]:
        out = extract_outbound_texts(call.args)
        return [*out, call.target_agent] if call.target_agent else out

    def _commit_allow(self, call: ToolCall, rules: list, now: datetime) -> None:
        if _is_outbound(call, self.registry.categories_for(call.tool)):
            self.window.record(call.session_id, self._outbound_texts(call), now.timestamp())
        if br := matching_budget_rules(call, rules, registry=self.registry, index=self._law_index(rules)):
            self.budgets.commit(call.session_id, br, call, now)
        self._record_code_provenance(call, rules), self._maybe_checkpoint_lease(call.session_id, rules, now.timestamp())

    def _audit_error_deny(self, call: ToolCall, now: datetime, exc: Exception) -> tuple[int, dict]:
        if (err := _tamper_error_code(exc)) != "audit_wiped":
            d = Decision(outcome="deny", tool=self.sanitize_tool_label(call.tool),
                         session_id=call.session_id, reason=err, evaluated_at=now.isoformat())
            try: self._audit_dec(d, "error", adv=False)
            except Exception: err = "audit_tampered"
        return 403, {"ok": False, "decision": "deny", "error": err}

    def _evaluate_with_rules(self, call: ToolCall, now: datetime, *,
                             verified: bool = False) -> tuple[Decision, list] | tuple[int, dict]:
        try:
            if not verified:
                self.state.verify_all(raise_on_error=True)
            name_err, ht_ids = self.check_tool_name(call.tool)
            if name_err is not None:
                reason = f"[HONEYTOKEN] {name_err}: {', '.join(ht_ids)}" if ht_ids else name_err
                return Decision(outcome="deny", tool=REDACTED_TOOL_LABEL, session_id=call.session_id,
                                evaluated_at=now.isoformat(), reason=reason), []
            prov, rules = self.runtime.read()["code_provenance"] or None, self.laws.load()
            return evaluate(call, rules, self._hydrate_session(call.session_id), self.detector, now=now,
                            registry=self.registry, window=self.window, budget_ledger=self.budgets,
                            index=self._law_index(rules), code_provenance=prov, live_mono=time.monotonic()), rules
        except Exception as e: return self._audit_error_deny(call, now, e)

    def decide(self, call: ToolCall) -> Decision | tuple[int, dict]:
        res = self._evaluate_with_rules(call, self.now())
        return res[0] if isinstance(res[0], Decision) else res

    def _check_session_and_honeytokens(self, call: ToolCall, now: datetime, *, rev_out: str | None = None,
                                       ch: str | None = None, meta: dict | None = None) -> tuple[str, Any] | None:
        extra = meta or {}
        if self._is_comp(call.session_id):
            c_red = call.model_copy(update={"tool": self.sanitize_tool_label(call.tool)})
            return "return", self._policy_deny(
                c_red, now, "session_revoked", "session_revoked: compromised by honeytoken trip",
                outcome=rev_out, ch=ch, extra=extra, adv=None)
        is_out = _is_outbound(call, self.registry.categories_for(call.tool)) or call.channel == "outbound"
        if not self.honeytokens.has_tokens() or not (is_out or call.target_agent):
            return None
        try:
            win = self.window.candidates(call.session_id, self._outbound_texts(call), now.timestamp())
            hits = (ht := self.honeytokens).scan(call.args, session_window_candidates=win)
            if call.target_agent:
                seen = {h["token_id"] for h in hits}
                hits.extend(h for h in ht.scan({"target_agent": call.target_agent}) if h["token_id"] not in seen)
        except Exception as e:
            code, body = self._audit_error_deny(call, now, e)
            return "return", (code, {**body, **extra})
        if not hits:
            return None
        tids = [h["token_id"] for h in hits]
        findings = [Finding(entity=f"HONEYTOKEN:{h['category'].upper()}", field=h["field"], score=1.0,
                            redacted=f"[REDACTED:HONEYTOKEN:{h['token_id']}]", via=h["via"]) for h in hits]
        rm = _ht_match("Planted honeytoken tripwire", tids, findings)
        return "honeytoken_deny", (call.session_id, self._trip_honeytoken(
            call.session_id, call.tool, tids, now, matched=[rm], ch=ch, extra=extra))

    def _consume_warrant_and_commit(self, call: ToolCall, d: Decision, rules: list, raw_warrant, h: str, now: datetime,
                                    reason_prefix: str, deny_prefix: str, meta: dict | None = None) -> tuple[bool, Any]:
        extra, tag = meta or {}, _tag([m.law_id for m in d.matched])
        try:
            _, _, _, rev_ts, rev_gen = self._session_meta(call.session_id)
            w = self.warrants.verify_and_consume(raw_warrant, h, now.timestamp(), rev_ts, rev_gen)
            self._commit_allow(call, rules, now)
            self._touch(call.session_id, now.timestamp())
        except WarrantError as e:
            return False, self._policy_deny(call, now, e.code, f"{deny_prefix}: {e.code} {tag}", matched=d.matched,
                                            outcome="escalate_denied", ch=h, extra={"call_hash": h, **extra})
        except Exception as e:
            ec, eb = self._audit_error_deny(call, now, e)
            return False, (ec, {**eb, **extra})
        approved = d.model_copy(update={"outcome": "allow", "evaluated_at": now.isoformat(),
                                        "reason": reason_prefix.format(wid=w.warrant_id, tag=tag)})
        self._audit_dec(approved, "escalate_approved", ch=h, wid=w.warrant_id)
        return True, (w, approved)

    def _handle_warrant(self, call: ToolCall, d: Decision, rules: list, raw_warrant, now: datetime,
                        ok_msg: str, deny_msg: str, exec_call: ToolCall) -> tuple[str, Any]:
        h = call_hash(call)
        ok, val = self._consume_warrant_and_commit(call, d, rules, raw_warrant, h, now, ok_msg, deny_msg)
        return ("warrant_exec", (val[1], h, val[0], rules, now, exec_call)) if ok else ("deny", val)

    def tools_call(self, body: dict, bound_session: str = "default") -> tuple[int, dict]:
        payload, rw = {k: v for k, v in body.items() if k != "warrant"}, body.get("warrant")
        call = ToolCall.model_validate(payload)
        redacted_call = call.model_copy(update={"tool": REDACTED_TOOL_LABEL, "session_id": bound_session})
        with self.eval_lock, self.state.tx_lock:
            now = self.now()
            try:
                self.state.verify_all(raise_on_error=True)
                name_err, name_ht_ids = self.check_tool_name(call.tool)
                if name_err == "honeytoken_in_tool_name":
                    action: tuple[str, Any] = ("honeytoken_deny", (bound_session, self._trip_honeytoken(
                        bound_session, REDACTED_TOOL_LABEL, name_ht_ids, now, err=name_err)))
                elif name_err is not None or ("session_id" in payload and call.session_id != bound_session):
                    err = name_err or "session_mismatch"
                    bad = redacted_call if name_err else call.model_copy(update={"session_id": bound_session})
                    action = ("deny", self._policy_deny(bad, now, err, err))
                else:
                    call = call.model_copy(update={"session_id": bound_session})
                    action = self._check_session_and_honeytokens(call, now) or self._evaluate_locked(call, rw, now)
            except Exception as e: return self._audit_error_deny(redacted_call, now, e)
        kind, data = action
        if kind in ("return", "deny", "honeytoken_deny", "deny_cancel"):
            if kind in ("honeytoken_deny", "deny_cancel"):
                self.cancel_escalations("honeytoken_tripped" if kind == "honeytoken_deny" else "session_ended", data[0])
                return data[1]
            return data
        if kind in ("execute", "warrant_exec"):
            if kind == "execute":
                return self._execute_and_inspect(call, data[0], data[1], exec_call=data[2])
            wf = _warrant_fields(data[0], data[1], data[2])
            return self._execute_and_inspect(call, data[3], data[4], set(data[2].law_ids), wf, exec_call=data[5])
        return self._hold(call, data)

    def _check_vault_egress(self, call: ToolCall, d: Decision, now: datetime, *, allow_taint_warrant: bool = False,
                            out: str | None = None, ch: str | None = None, meta: dict | None = None) -> tuple[str, Any]:
        extra, synced_reg, cats = meta or {}, self.registry.has_tools(), self.registry.categories_for(call.tool)
        v_res = self.vault.check_and_detokenize(
            call.session_id, call, registry=self.registry, is_outbound=_is_outbound(call, cats if synced_reg else None),
            is_code_exec=_is_code_exec_tool(call.tool, cats, synced_reg))
        act = v_res["action"]
        if act == "honeytoken_tripped":
            rm = _ht_match("Vault canary handle tripwire", tids := v_res["token_ids"], v_res["findings"])
            return "honeytoken_deny", (call.session_id, self._trip_honeytoken(
                call.session_id, call.tool, tids, now, matched=[rm], ch=ch, extra=extra))
        if act == "deny":
            return "deny", self._policy_deny(
                call, now, v_res["error"], f"[VAULT] {v_res['error']}: {v_res['reason']}", law_id="VAULT",
                nl="Handle-isolated vault detokenization boundary", rule_reason=v_res["reason"],
                findings=v_res["findings"], outcome=out, ch=ch, extra=extra)
        if act == "tainted" and d.outcome != "deny":
            ti = v_res["taint"]
            if allow_taint_warrant:
                return "tainted_warrant", ti
            tools = ti.get("tools", [])
            return "deny", self._policy_deny(
                call, now, "tainted_session_outbound", f"[TAINT] tainted_session_outbound: {tools}",
                law_id="TAINT", nl="Data-driven dynamic session taint",
                rule_reason=f"session tainted by unscrubbable secret read ({', '.join(tools)})",
                outcome=out, ch=ch, extra={"taint": ti, **extra})
        return "ok", call.model_copy(update={"args": v_res["args"]}) if act == "detokenize" else call

    def _eval_with_vault(self, call: ToolCall, now: datetime, *, allow_taint_warrant: bool = False,
                         out: str | None = None, ch: str | None = None, meta: dict | None = None) -> tuple[str, Any]:
        extra = meta or {}
        if not isinstance((res := self._evaluate_with_rules(call, now, verified=True))[0], Decision):
            return "return", (res[0], {**res[1], **extra})
        d, rules = res
        vk, vdata = self._check_vault_egress(call, d, now, allow_taint_warrant=allow_taint_warrant,
                                             out=out, ch=ch, meta=extra)
        if vk != "ok":
            return vk, (d, rules, vdata) if vk == "tainted_warrant" else vdata
        exec_call = vdata
        if exec_call is not call and d.outcome != "deny":
            if not isinstance((r2 := self._evaluate_with_rules(exec_call, now, verified=True))[0], Decision):
                return "return", (r2[0], {**r2[1], **extra})
            stricter = r2[0].outcome == "escalate" and len(r2[0].matched) >= len(d.matched)
            d, rules = r2 if (r2[0].outcome == "deny" or d.outcome == "allow" or stricter) else (d, rules)
        audit_out, err_code = _decision_deny_meta(d)
        if err_code == "session_lease_expired":
            self._end_session(call.session_id, now.timestamp(), status="ended", reason="session_lease_expired")
        return "ok", (d, rules, exec_call, audit_out, err_code)

    def _evaluate_locked(self, call: ToolCall, raw_warrant, now: datetime) -> tuple[str, Any]:
        kind, payload = self._eval_with_vault(call, now, allow_taint_warrant=raw_warrant is not None)
        if kind in ("return", "honeytoken_deny", "deny"):
            return kind, payload
        if kind == "tainted_warrant":
            ok_t = "tainted session outbound approved by warrant {wid} {tag}"
            return self._handle_warrant(call, payload[0], payload[1], raw_warrant, now,
                                        ok_t, "tainted session warrant denied", call)
        d, rules, exec_call, audit_out, err_code = payload
        if d.outcome == "allow":
            try:
                self._commit_allow(call, rules, now)
                self._touch(call.session_id, now.timestamp())
            except Exception as e: return "return", self._audit_error_deny(call, now, e)
            self._audit_dec(d)
            return "execute", (rules, now, exec_call)
        if d.outcome == "deny":
            self._audit_dec(d, audit_out)
            is_exp = err_code == "session_lease_expired"
            body = _deny_body(d, err_code, session_revoked=True) if is_exp else _deny_body(d, err_code)
            return ("deny_cancel", (call.session_id, (403, body))) if is_exp else ("deny", (403, body))
        if raw_warrant is not None:
            return self._handle_warrant(call, d, rules, raw_warrant, now, "approved by warrant {wid} {tag}",
                                        "warrant denied", exec_call)
        if not self.allow_escalation_hold:
            h = call_hash(call)
            msg = f"escalation denied: no admin channel in standalone mode {_tag([m.law_id for m in d.matched])}"
            return "deny", self._policy_deny(call, now, "no_admin_channel", msg, matched=d.matched,
                                            outcome="escalate_denied", ch=h, extra={"call_hash": h})
        return "hold", d

    def _readback(self, law_ids: list[str]) -> str:
        try: rules = {r.id: r for r in self.load_laws()}
        except Exception: return ""
        return " ".join(readback(rules[i]) for i in law_ids if i in rules)

    def _recheck_approved(self, call: ToolCall, d: Decision, esc: dict, h: str, rsn: str, meta: dict):
        with self.eval_lock, self.state.tx_lock:
            now = self.now()
            try: self.state.verify_all(raise_on_error=True)
            except Exception as e:
                ec, eb = self._audit_error_deny(call, now, e)
                return "done", (ec, {**eb, **meta})
            pre = self._check_session_and_honeytokens(call, now, rev_out="escalate_denied", ch=h, meta=meta)
            if pre is not None:
                return ("done", pre[1]) if pre[0] == "return" else ("ht", pre[1][1])
            kind, payload = self._eval_with_vault(call, now, out="escalate_denied", ch=h, meta=meta)
            if kind in ("return", "deny", "honeytoken_deny"):
                return ("ht", payload[1]) if kind == "honeytoken_deny" else ("done", payload)
            recheck, rules, exec_call, _, err_code = payload
            if recheck.outcome == "deny" or any(m.verdict == "deny" for m in recheck.matched):
                return "done", self._policy_deny(
                    call.model_copy(update={"tool": recheck.tool}), now, err_code or "blocked_by_policy",
                    f"escalation denied: {recheck.reason}", matched=recheck.matched,
                    outcome="escalate_denied", ch=h, extra=meta)
            ok, val = self._consume_warrant_and_commit(call, d, rules, esc.get("warrant"), h, now,
                                                       rsn, "escalation denied", meta=meta)
            return ("exec", (rules, now, val[0], exec_call)) if ok else ("done", val)

    def _hold(self, call: ToolCall, d: Decision) -> tuple[int, dict]:
        ids, esc_id, h = [m.law_id for m in d.matched], secrets.token_hex(8), call_hash(call)
        esc = {"escalation_id": esc_id, "call": call, "decision": d, "call_hash": h, "law_ids": ids,
               "readback": self._readback(ids), "created_at": self.now().isoformat(),
               "timeout_s": self.escalation_timeout_s, "event": threading.Event(), "result": None}
        with self.lock:
            sess_n = sum(1 for e in self.escalations.values() if e["call"].session_id == call.session_id)
            if not (over := len(self.escalations) >= MAX_PENDING_ESCALATIONS or sess_n >= MAX_PENDING_PER_SESSION):
                self.escalations[esc_id] = esc
        if over:
            return self._policy_deny(call, self.now(), "escalation_queue_full",
                                     f"escalation denied: escalation queue full {_tag(ids)}", matched=d.matched,
                                     outcome="escalate_denied", ch=h, extra={"call_hash": h}, status=429, adv=None)
        self._audit_dec(d, "escalate_requested", ch=h, adv=None)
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
        if kind != "exec":
            if kind == "ht":
                self.cancel_escalations("honeytoken_tripped", call.session_id)
            return payload
        rules, now, warrant, exec_call = payload
        wf = {**_warrant_fields(final, h, warrant), "escalation_id": esc_id}
        return self._execute_and_inspect(call, rules, now, set(warrant.law_ids), wf, exec_call=exec_call)

    def _resolve(self, esc: dict, outcome: str, reason: str, err: str | None = None) -> None:
        d = esc["decision"].model_copy(update={"reason": reason, "evaluated_at": self.now().isoformat()})
        try: self._audit_dec(d, f"escalate_{outcome}", ch=esc["call_hash"], adv=None)
        finally:
            esc["result"] = (outcome, reason, err)
            esc["event"].set()

    def decide_escalation(self, esc_id: str, approve: bool, expected_hash: str | None = None) -> tuple[int, dict]:
        with self.lock:
            if (esc := self.escalations.get(esc_id)) is None:
                raise _err(404, "unknown_escalation")
            if expected_hash is not None and not hmac.compare_digest(str(expected_hash), esc["call_hash"]):
                raise _err(409, "call_hash_mismatch")
            del self.escalations[esc_id]
        tag, meta = _tag(esc["law_ids"]), {"escalation_id": esc_id, "call_hash": esc["call_hash"]}
        if not approve:
            self._resolve(esc, "denied", f"escalation denied by human {tag}")
            return 200, {"ok": True, "decision": "deny", **meta}
        try:
            d = self.decide(esc["call"])
            err = (d[1]["error"] if isinstance(d, tuple) else "blocked_by_newer_law"
                   if (d.outcome == "deny" or any(m.verdict == "deny" for m in d.matched)) else None)
        except BaseException:
            self._resolve(esc, "denied", f"escalation denied: enforcer_error {tag}", "enforcer_error")
            raise
        if err:
            self._resolve(esc, "denied", f"escalation denied: {err} {tag}", err)
            return 403, {"ok": False, "decision": "deny", "error": err, **meta}
        warrant = self.warrants.issue(esc["call"], esc["call_hash"], esc["law_ids"], esc_id, self.now().timestamp(),
                                      session_generation=self._session_meta(esc["call"].session_id)[0] or 1)
        esc["warrant"], esc["result"] = warrant, ("approved", f"approved by human {tag}", None)
        esc["event"].set()
        return 200, {"ok": True, "decision": "allow", **meta, "warrant": _dump(warrant)}

    def cancel_escalations(self, why: str, session_id: str | None = None) -> None:
        with self.lock:
            held = [self.escalations.pop(k) for k, v in list(self.escalations.items())
                    if session_id in (None, v["call"].session_id)]
        for esc in held:
            self._resolve(esc, "denied", f"escalation denied: {why} {_tag(esc['law_ids'])}", why)

    def pending_escalations(self) -> list[dict]:
        with self.lock: items = list(self.escalations.values())
        keys = ("escalation_id", "law_ids", "readback", "call_hash", "created_at", "timeout_s")
        return [{**{k: e[k] for k in keys}, "tool": e["call"].tool, "args": e["call"].args,
                 "args_display": args_display(e["call"]), "session_id": e["call"].session_id,
                 "call": _dump(e["call"]), "decision": _dump(e["decision"])} for e in items]

    def _compile_law(self, body: dict) -> tuple[int, dict]:
        res, route = infer.parse_hybrid(str(body.get("text", "")).strip().removeprefix("/law "))
        resolutions, extra_clars = {}, []
        try:
            for rt in (t for r in (res.rules if self.registry.has_tools() else ()) if (t := getattr(r, "tool", None))):
                resolutions[rt] = tres = resolve_tool(rt, self.registry)
                if tres.get("matched") in ("fuzzy", "embedding", "ambiguous") and tres.get("resolved") != rt:
                    cands = tres.get("candidates") or ([tres["resolved"]] if tres.get("resolved") else [])
                    extra_clars.append(f"Synced registry has similar tool(s) {cands} instead of `{rt}`; "
                                       f"confirm to keep `{rt}` or re-enter using the registered tool name.")
            if extra_clars:
                res = res.model_copy(update={"clarifications": list(res.clarifications) + extra_clars})
        except TamperError: pass
        with self.lock:
            while len(self.drafts) >= MAX_DRAFTS:
                self.drafts.pop(next(iter(self.drafts)))
            self.drafts[did := secrets.token_hex(8)] = res
        out = {"draft_id": did, "route": route, "result": _dump(res)}
        return 200, (out | {"tool_resolutions": resolutions} if resolutions else out)

    def _upsert_session(self, sid: str, now_ts: float, *, mode: str, body: dict | None = None) -> dict:
        with self._admin_tx():
            min_w, st, b = _min_session_revoke_window(self.laws.load()), self.runtime.load(), body or {}
            if mode == "reset":
                _strip_session_entries(st, sid, full_reset=True)
            prev, was_active = st["sessions"].get(sid) or {}, _is_active(st["sessions"].get(sid))
            if mode in ("grants", "token") and ((is_comp := self._is_comp(sid)) or (prev and not was_active)):
                code_s = "session_compromised" if (is_comp or prev.get("status") == "compromised") else "session_ended"
                raise _err(409, code_s, ok=False)
            if mode == "grants":
                su = {"last_step_up_ts": now_ts if b["step_up_auth"] is True else None} if "step_up_auth" in b else {}
                cur_s = SessionState(session_id=sid, **_grants_from_dict(prev.get("grants")))
                upd = {k: v for k, v in b.items() if k != "step_up_auth"} | su
                s = SessionState.model_validate(cur_s.model_dump() | upd)
                rec = dict(prev) if prev else _session_rec(now_ts)
                rec["grants"] = _grants_from_dict({k: getattr(s, k) for k in _GRANT_KEYS})
                rec["last_active_wall"] = _max_wall(rec.get("last_active_wall"), now_ts)
                if min_w is not None:
                    rec["lease_until_ts"] = float(now_ts + min_w)
                msg = f"admin updated session fields={','.join(sorted(b)) or 'none'}"
                audit_args, resp = ("admin_session_update", msg), _dump(s)
            else:
                tok = secrets.token_urlsafe(32) if mode == "token" else None
                if tok is not None:
                    kept = {h: s_ for h, s_ in st["session_token_hashes"].items() if s_ != sid}
                    st["session_token_hashes"] = {**kept, _hash_token(tok.encode()): sid}
                keep, gen0 = (mode == "token" and was_active), int(prev.get("generation", 1 if mode == "reset" else 0))
                rg0 = int(prev.get("revoked_generation", 0) or 0)
                rec = _session_rec(now_ts, generation=gen0 + 1,
                                   revoked_before_ts=float(prev.get("revoked_before_ts", 0.0) or 0.0),
                                   revoked_generation=max(rg0, gen0) if mode == "reset" else rg0,
                                   lease_until_ts=(now_ts + min_w) if min_w is not None else None,
                                   grants=_grants_from_dict(prev.get("grants")) if keep else _default_grants(),
                                   last_active_wall=prev.get("last_active_wall") if keep else None)
                audit_args, resp = ((("admin_session_reset", "admin reset session"),
                                     {"ok": True, "session_id": sid, "reset": True}) if mode == "reset" else (
                    ("admin_session_token", "admin issued session token"), {"session_id": sid, "token": tok}))
            st["sessions"][sid] = rec
            self.runtime.save(st)
            if mode == "reset":
                self.vault.clear_session(sid)
            with self.lock:
                if mode == "reset":
                    self.compromised_sessions.discard(sid)
                if mode == "reset" or (mode == "token" and not was_active and min_w is None):
                    self._session_activity.pop(sid, None)
                elif min_w is not None and (mode == "grants" or not was_active or sid not in self._session_activity):
                    self._session_activity[sid] = (now_ts, time.monotonic())
            self._audit_admin(*audit_args[:1], sid, audit_args[1])
            return resp

    def _post_session(self, parts: list[str], body: dict) -> tuple[int, dict]:
        sid, action, now_ts = parts[1], (parts[2] if len(parts) == 3 else None), self.now().timestamp()
        if action == "end":
            return self.end_session(sid, reason="admin ended session")
        if action == "revoke":
            with self._admin_tx():
                self._end_session(sid := _require_sid(sid), now_ts, status="revoked",
                                  reason="admin revoked session", audit_outcome="admin_session_revoke")
            self.cancel_escalations("session_revoked", sid)
            return 200, {"ok": True, "session_id": sid, "revoked": True}
        if action in ("reset", "token"):
            out = self._upsert_session(sid := _require_sid(sid), now_ts, mode=action)
            if action == "reset":
                self.cancel_escalations("session_reset", sid)
            return 200, out
        if action == "untaint":
            with self._admin_tx(lock_eval=True):
                was = self.vault.is_tainted(sid := _require_sid(sid))
                self.vault.untaint(sid)
                self._audit_admin("admin_session_update", sid, "admin untainted session")
            return 200, {"ok": True, "session_id": sid, "tainted": False, "cleared": was}
        if len(parts) != 2:
            raise _err(404, "not_found")
        if extra := set(body) - SESSION_FIELDS:
            raise _err(400, "unknown_fields", fields=sorted(extra))
        return 200, self._upsert_session(_require_sid(sid), now_ts, mode="grants", body=body)

    def admin_post(self, parts: list[str], body: dict) -> tuple[int, dict]:
        if parts in (["laws", "compile"], ["laws", "confirm"]):
            return (self._compile_law if parts[1] == "compile" else self._admin_confirm_law)(body)
        if parts and parts[0] == "sessions":
            return self._post_session(parts, body)
        if len(p := parts) == 3 and p[0] == "tools" and p[2] == "approve":
            return self._admin_approve_tool(p[1], body)
        if parts == ["tools", "sync"] or parts == ["tools", "resolve"]:
            is_sync = parts[1] == "sync"
            with (self._admin_tx() if is_sync else nullcontext()):
                try:
                    if not is_sync:
                        self.load_registry()
                        return 200, resolve_tool(str(body.get("span") or ""), self.registry)
                    if not isinstance(body.get("tools"), list):
                        raise _err(400, "tools must be a list")
                    return 200, {"ok": True, **self.sync_tools(body["tools"])}
                except TamperError as e:
                    raise _err(403, _tamper_error_code(e) if is_sync else "registry_tampered", ok=False) from None
                except ValueError as e: raise _err(400, "invalid_tool", detail=str(e)) from None
        if len(parts) == 3 and parts[0] == "escalations" and parts[2] in ("approve", "deny", "decide"):
            if (choice := body.get("decision") if parts[2] == "decide" else parts[2]) not in ("approve", "deny"):
                raise _err(400, "decision must be 'approve' or 'deny'")
            return self.decide_escalation(parts[1], choice == "approve", body.get("expected_call_hash"))
        if parts == ["warrants"]:
            with self._admin_tx():
                if not isinstance(raw_sid := body.get("session_id", "default"), str):
                    raise _err(400, "invalid_session_id")
                sid = _require_sid(raw_sid)
                call = ToolCall.model_validate({
                    "tool": body.get("tool", ""), "args": body.get("args", {}),
                    "channel": body.get("channel", "tool"), "target_agent": body.get("target_agent"),
                    "session_id": sid})
                rec = self.runtime.read()["sessions"].get(sid)
                if self._is_comp(sid) or (rec and rec.get("status") in ("revoked", "compromised")):
                    raise _err(409, "session_revoked", ok=False)
                if rec is not None and not _is_active(rec):
                    raise _err(409, "session_ended", ok=False)
                ch, ts = call_hash(call), self.now()
                try:
                    ttl, gen = float(body.get("ttl_s", MAX_WARRANT_TTL_S)), self._session_meta(sid)[0] or 1
                    esc_id = str(body.get("escalation_id") or f"warrant-{secrets.token_hex(6)}")
                    lids = [str(x) for x in (body.get("law_ids") or [])]
                    w = self.warrants.issue(call, ch, lids, esc_id, ts.timestamp(), ttl_s=ttl, session_generation=gen)
                except (ValueError, TypeError) as e: raise _err(400, "invalid_warrant_request", detail=str(e)) from None
                self._audit_admin("warrant_issued", sid, f"admin issued warrant ttl_s={ttl:g}", ts.isoformat(),
                                  adv=None, tool=self.sanitize_tool_label(call.tool),
                                  warrant_id=w.warrant_id, call_hash=ch)
                return 200, {"ok": True, "warrant": _dump(w)}
        if parts == ["honeytokens"]:
            with self._admin_tx():
                try:
                    if "tokens" in body:
                        if not isinstance(rt := body.get("tokens"), list) or not rt:
                            raise ValueError("tokens must be a non-empty list")
                        added = self.honeytokens.register_many(rt)
                    else:
                        a = (str(body.get("token_id", "")), str(body.get("category", "")), str(body.get("value", "")))
                        added = [self.honeytokens.register(*a)]
                except ValueError as e: raise _err(400, "invalid_honeytoken", detail=str(e)) from None
                self._audit_admin("honeytoken_planted", "__admin__",
                                  f"planted honeytokens={','.join(a['token_id'] for a in added)}")
                return 200, {"ok": True, "added": added, "total": len(self.honeytokens.list_metadata())}
        raise _err(404, "not_found")

    def _admin_confirm_law(self, body: dict) -> tuple[int, dict]:
        if (raw_secret := body.get("secret_value")) is not None:
            try:
                if not isinstance(raw_secret, str):
                    raise ValueError("secret_value must be a string")
                _build_token("HT-SECRET-CHECK", "bound_secret", raw_secret)
            except ValueError as e: raise _err(400, "invalid_secret_value", detail=str(e)) from None
        with self.lock:
            if (res := self.drafts.get(draft_id := str(body.get("draft_id")))) is None:
                raise _err(404, "unknown_draft")
            if res.rejected:
                raise _err(400, "rejected", rejected=_dump(res.rejected))
            nc = bool(res.low_confidence or res.clarifications)
            if nc and body.get("override_low_confidence") is not True:
                raise _err(409, "clarifications_required", clarifications=res.clarifications)
            skipped, _ = (len(res.clarifications) if nc else 0), self.drafts.pop(draft_id)
        with self._admin_tx():
            added, ts = self.laws.append(res.rules), self._ts()
            total, mac = len(self.laws.load()), self.laws.current_hmac()
            extra_r = f" override_low_confidence=true skipped_clarifications={skipped}" if nc else ""
            reason = f"enacted {','.join(r.id for r in added)}{extra_r}"
            self.state.record_audit(lambda r: self.audit.append_law_anchor(total, mac, reason, ts, state_root=r))
            bm = (self.honeytokens.register(f"HT-SECRET-{added[0].id}", "bound_secret", raw_secret)
                  if raw_secret is not None else None)
            if bm is not None:
                self._audit_admin("honeytoken_planted", "__admin__",
                                  f"bound secret for {added[0].id} token={bm['token_id']}", ts)
        out = {"ok": True, "added": [_dump(r) for r in added], "total": total}
        return 200, (out | {"bound_secret": bm} if bm is not None else out)

    def _admin_approve_tool(self, name: str, body: dict) -> tuple[int, dict]:
        ob = lambda v: v is None or isinstance(v, bool)  # noqa: E731
        sl = lambda v: v is None or (isinstance(v, list) and all(isinstance(x, str) for x in v))  # noqa: E731
        fe = "fs_write and unscrubbable_secret must be booleans"
        for key, pred, err, detail in (
            ("categories", lambda v: isinstance(v, list), "categories must be a list", None),
            ("data_classes", sl, "data_classes must be a list of strings", None),
            ("fs_write", ob, "invalid_tool_flags", fe), ("unscrubbable_secret", ob, "invalid_tool_flags", fe),
            ("detokenize_sinks", lambda v: v is None or isinstance(v, dict),
             "invalid_detokenize_sinks", "detokenize_sinks must be an object")):
            if not pred(body.get(key)):
                raise _err(400, err, **({"detail": detail} if detail else {}))
        ack, ts = body.get("acknowledge_dropped_categories") is True, self.now().isoformat()
        with self._admin_tx():
            try:
                prot = {c for r in self.laws.load() for c in getattr(r, "categories", ())} | HIGH_RISK_CATEGORIES
                rec = self.registry.approve(
                    name, [str(c) for c in body["categories"]], ts, data_classes=body.get("data_classes"),
                    fs_write=body.get("fs_write"), unscrubbable_secret=body.get("unscrubbable_secret"),
                    detokenize_sinks=body.get("detokenize_sinks"), protected_categories=prot,
                    acknowledge_dropped_categories=ack)
            except KeyError: raise _err(404, "unknown_tool") from None
            except DroppedSuggestedCategoriesError as e:
                hint = "Pass acknowledge_dropped_categories=true to confirm omitting suggested risk categories."
                raise _err(409, "dropped_suggested_categories", ok=False, tool=e.tool,
                           suggested_categories=e.suggested_categories, dropped_categories=e.dropped_categories,
                           hint=hint) from None
            except ValueError as e: raise _err(400, "invalid_categories", detail=str(e)) from None
            drp = [c for c in rec.suggested_categories if c not in rec.categories]
            ds = f" dropped_categories={drp}{' acknowledge_dropped_categories=true' if ack else ''}" if drp else ""
            self._audit_tool("tool_approved", self.sanitize_tool_label(rec.name),
                             f"approved with categories={list(rec.categories)}{ds}", ts,
                             len(self.registry.load()), self.registry.current_hmac())
        return 200, {"ok": True, "tool": _dump(rec)}

    def admin_get(self, parts: list[str]) -> tuple[int, dict]:
        if parts == ["escalations"]:
            return 200, {"pending": self.pending_escalations()}
        if parts == ["audit"]:
            try: entries = [_dump(e) for e in self.audit.entries()]
            except TamperError: entries = []
            rep = self.state.verify_all()
            return 200, {"valid": rep.audit_valid and rep.witness_valid, "witness_valid": rep.witness_valid,
                         "state_valid": rep.all_valid, "entries": entries}

        def _export_tests():
            try: from enforcer.testgen import generate_pytest
            except ModuleNotFoundError: raise _err(501, "testgen_unavailable") from None
            return generate_pytest(self.load_laws())

        def _ht_meta():
            if self.state.honeytokens_deleted:
                raise TamperError("deleted")
            return self.honeytokens.list_metadata()

        routes = {("laws",): ("rules", [], lambda: [_dump(r) for r in self.load_laws()]),
            ("laws", "openshell"): ("yaml", "", lambda: to_openshell_yaml(self.load_laws())),
            ("laws", "export-tests"): ("pytest_code", "", _export_tests),
            ("tools",): ("tools", {}, lambda: {k: _dump(v) for k, v in sorted(self.load_registry().items())}),
            ("honeytokens",): ("tokens", [], _ht_meta), ("taint",): ("sessions", {}, self.vault.all_tainted)}
        if (spec := routes.get(tuple(parts))) is None:
            raise _err(404, "not_found")
        with (self.lock if parts == ["honeytokens"] else nullcontext()):
            extra = {"compromised_sessions": sorted(self.compromised_sessions)} if parts == ["honeytokens"] else {}
        try: return 200, {"valid": True, spec[0]: spec[2](), **extra}
        except TamperError: return 200, {"valid": False, spec[0]: spec[1], **extra}

    def healthz(self) -> dict:
        r = self.state.verify_all()
        return dict(ok=r.all_valid, laws_count=r.laws_count, laws_valid=r.laws_valid, audit_valid=r.audit_valid,
                    state_valid=r.state_valid, witness_configured=r.witness_configured, witness_valid=r.witness_valid)


class Handler(BaseHTTPRequestHandler):
    server: ThreadingHTTPServer

    def log_message(self, *args: object) -> None: return
    def do_GET(self) -> None: self._handle("GET")  # noqa: N802
    def do_POST(self) -> None: self._handle("POST")  # noqa: N802

    def _send(self, code: int, obj: dict) -> None:
        raw = json.dumps(obj).encode()
        self.send_response(code)
        for k, v in (("Content-Type", "application/json"), ("Content-Length", str(len(raw)))):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)

    def _body(self) -> dict:
        try: n = int(self.headers.get("Content-Length", "0"))
        except ValueError: raise _err(400, "bad_length") from None
        if not 0 <= n <= MAX_BODY:
            raise _err(413, "too_large")
        try: body = json.loads(self.rfile.read(n) or b"{}")
        except (json.JSONDecodeError, UnicodeDecodeError): body = None
        if isinstance(body, dict):
            return body
        raise _err(400, "bad_json")

    def _route(self, method: str) -> tuple[int, dict]:
        app, path = self.server.app, urlsplit(self.path).path
        if method == "GET" and path == "/healthz":
            return (200 if (hz := app.healthz())["ok"] else 503), hz
        role, bound = app.auth(self.headers.get("Authorization", ""))
        if path in ("/session/end", "/tools/call", "/mcp") and method == "POST":
            if role != "agent" or bound is None:
                raise _err(401, "unauthorized")
            if path == "/session/end":
                if "session_id" in (body := self._body()) and body["session_id"] != bound:
                    raise _err(403, "session_mismatch")
                return app.end_session(bound, reason="agent ended session")
            if path == "/tools/call":
                return app.tools_call(self._body(), bound_session=bound)
            r = handle_jsonrpc(self._body(), app, bound_session=bound)
            return (202, {}) if r is None else (200, r)
        if path.startswith("/admin/"):
            if role != "admin":
                raise _err(401 if role is None else 403, "unauthorized" if role is None else "forbidden")
            parts = path.removeprefix("/admin/").strip("/").split("/")
            return app.admin_post(parts, self._body()) if method == "POST" else app.admin_get(parts)
        raise _err(404, "not_found")

    def _handle(self, method: str) -> None:
        try: self._send(*self._route(method))
        except HttpError as e: self._send(e.code, e.body)
        except ValidationError as e:
            self._send(400, {"error": "invalid", "detail": json.loads(e.json(include_input=False, include_url=False))})
        except Exception: self._send(500, {"error": "internal"})


class _Server(ThreadingHTTPServer):
    request_queue_size, daemon_threads = 64, True

    def server_close(self) -> None:
        try:
            if hasattr(self, "app"):
                self.app.close()
        finally: super().server_close()


def create_server(state_dir, admin_token, agent_token, hmac_key, host="127.0.0.1", port=0,
                  upstream_url="", upstream_token="", clock=None, detector=None,
                  escalation_timeout_s: float | None = None, honeytokens: HoneytokenRegistry | None = None,
                  upstream_mcp_cmd: str = "", upstream_mcp_url: str = "",
                  witness_path: str | Path | None = None) -> ThreadingHTTPServer:
    srv = _Server((host, port), Handler)
    key = hmac_key.encode() if isinstance(hmac_key, str) else hmac_key
    srv.app = Enforcer(state_dir, admin_token, agent_token, key, upstream_url, upstream_token, clock, detector,
                       escalation_timeout_s, honeytokens=honeytokens, upstream_mcp_cmd=upstream_mcp_cmd,
                       upstream_mcp_url=upstream_mcp_url, witness_path=witness_path)
    return srv


def main() -> None:
    env, g = os.environ, os.environ.get
    _check_non_loopback_dev_tokens(host := g("ENFORCER_HOST", "127.0.0.1"), env)
    srv = create_server(
        g("ENFORCER_STATE_DIR", "enforcer_state"), g("ADMIN_TOKEN", ""), g("AGENT_TOKEN", ""),
        g("ENFORCER_HMAC_KEY", ""), host, int(g("ENFORCER_PORT", "8095")), g("UPSTREAM_URL", ""),
        g("UPSTREAM_TOKEN", ""), upstream_mcp_cmd=g("UPSTREAM_MCP_CMD", ""),
        upstream_mcp_url=g("UPSTREAM_MCP_URL", ""), witness_path=g("ENFORCER_WITNESS_PATH") or None)
    if srv.app.state.witness is None:
        print("WARNING: ENFORCER_WITNESS_PATH is unset; standalone runs cannot detect full state-directory wipes.",
              file=sys.stderr, flush=True)
    print(f"enforcer on http://{host}:{srv.server_address[1]}", flush=True)
    try: srv.serve_forever()
    finally: srv.server_close()


if __name__ == "__main__":
    main()
