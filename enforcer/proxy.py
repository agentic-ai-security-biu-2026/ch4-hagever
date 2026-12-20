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
import threading
import urllib.error
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import ValidationError

from enforcer.budgets import BudgetLedger
from enforcer.detectors import Detector, SECRET_HINT_RE, _clean_text, decode_layers, has_secret_value
from enforcer.engine import LawIndex, _is_code_exec_tool, _is_outbound, evaluate, evaluate_response, matching_budget_rules
from enforcer.honeytokens import HoneytokenRegistry, _build_token
from enforcer.mcp_plugin import _OPENER, UpstreamMCPClient, UpstreamMCPError, _validate_upstream_url, handle_jsonrpc
from enforcer.registry import DroppedSuggestedCategoriesError, resolve_tool
from enforcer.store import StateManager, TamperError
from enforcer.testgen import generate_pytest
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
ESCALATION_TIMEOUT_S = 120.0
HIGH_RISK_CATEGORIES = frozenset({
    "financial", "outbound", "destructive", "code_execution",
    "identity_access", "agent_delegation", "bulk_export",
})
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_DEV_DEFAULT_SECRETS = {"ADMIN_TOKEN": "admin-dev", "AGENT_TOKEN": "agent-dev", "ENFORCER_HMAC_KEY": "hmac-dev"}


def _check_non_loopback_dev_tokens(host: str, env: dict[str, str] | os._Environ[str]) -> None:
    if host.strip().strip("[]").lower() in _LOOPBACK_HOSTS or env.get("ENFORCER_ALLOW_DEV_TOKENS") == "1":
        return
    if weak := [k for k, v in _DEV_DEFAULT_SECRETS.items() if env.get(k, "") == v]:
        raise SystemExit(
            f"Refusing to bind non-loopback host {host!r} with default dev secret(s): {', '.join(weak)}. "
            "Set strong values or ENFORCER_ALLOW_DEV_TOKENS=1 for local development."
        )


def _hash_token(token: bytes) -> str:
    return hashlib.sha256(token).hexdigest()


def _tag(law_ids: list[str]) -> str:
    return f"[{', '.join(law_ids)}]"


def _deny_body(dec: Decision, error: str | None = None, **extra) -> dict:
    return {"ok": False, "decision": "deny", **({"error": error} if error else {}), **dec.model_dump(mode="json"), **extra}


def _tamper_error_code(e: Exception) -> str:
    if not isinstance(e, TamperError):
        return "enforcer_error"
    m = str(e).lower()
    for needle, code in (("registry", "registry_tampered"), ("honeytoken", "honeytokens_tampered"),
                         ("audit_wiped", "audit_wiped"), ("witness", "audit_wiped"),
                         ("runtime", "state_tampered"), ("state root", "state_tampered")):
        if needle in m:
            return code
    return "laws_tampered"


def call_hash(call: ToolCall) -> str:
    """SHA-256 of the exact call: an approval never covers other args, another session, or another channel."""
    body = {"tool": call.tool, "args": call.args, "channel": call.channel,
            "target_agent": call.target_agent, "session_id": call.session_id}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str).encode()).hexdigest()


def args_display(call: ToolCall) -> str:
    return f"{call.tool}({', '.join(f'{k}={json.dumps(v, ensure_ascii=False)}' for k, v in call.args.items())})"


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
        self.upstream_mcp = (UpstreamMCPClient(cmd=upstream_mcp_cmd or "", url=mcp_url, token=upstream_token)
                             if ((upstream_mcp_cmd or "").strip() or mcp_url) else None)
        wp = witness_path if witness_path is not None else (os.environ.get("ENFORCER_WITNESS_PATH") or None)
        self.state = StateManager(Path(state_dir), hmac_key, honeytokens=honeytokens, witness_path=wp)
        self.laws, self.registry, self.honeytokens = self.state.laws, self.state.registry, self.state.honeytokens
        self.runtime, self.audit = self.state.runtime, self.state.audit
        self.warrants = WarrantAuthority(hmac_key, runtime_store=self.runtime)
        self.window = SessionWindow(runtime_store=self.runtime)
        self.budgets = BudgetLedger(runtime_store=self.runtime)
        self.vault = DataVault(runtime_store=self.runtime)
        self.eval_lock = threading.Lock()  # lock order: eval_lock -> state.tx_lock (decide() never takes eval_lock)
        self.admin, self.agent, self.upstream_token = admin_token.encode(), agent_token.encode(), upstream_token
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.detector = detector or Detector()
        self.sessions: dict[str, SessionState] = {}
        try:
            self.compromised_sessions: set[str] = set(self.audit.compromised_sessions())
        except TamperError:
            self.compromised_sessions = set()
        self.drafts, self.escalations = {}, {}
        self.escalation_timeout_s = float(os.environ.get("ESCALATION_TIMEOUT_S", ESCALATION_TIMEOUT_S)
                                          if escalation_timeout_s is None else escalation_timeout_s)
        self.allow_escalation_hold = bool(allow_escalation_hold)
        self._index_cache: tuple[str, int, LawIndex] | None = None
        self.lock = threading.Lock()

    def now(self) -> datetime:
        t = self.clock()
        return t if isinstance(t, datetime) else datetime.fromtimestamp(t, timezone.utc)

    def auth(self, header: str) -> tuple[str | None, str | None]:
        """Return (role, bound_session_id). Session tokens are matched strictly by SHA-256 digest."""
        token = header.removeprefix("Bearer ").encode() if header.startswith("Bearer ") else b""
        if not token:
            return None, None
        if hmac.compare_digest(token, self.admin):
            return "admin", None
        if hmac.compare_digest(token, self.agent):
            return "agent", "default"
        digest = _hash_token(token)
        try:
            hashes = list(self.runtime.read()["session_token_hashes"].items())
        except TamperError:
            return None, None
        matched_sid = None
        for stored_hash, sid in hashes:
            if hmac.compare_digest(digest, stored_hash):
                matched_sid = sid
        return ("agent", matched_sid) if matched_sid is not None else (None, None)

    def close(self) -> None:
        if self.upstream_mcp is not None:
            self.upstream_mcp.close()

    def _record(self, writer, *, advance_root: bool | None = None):
        return self.state.record_audit(writer, advance_root=self.state.verify_all().all_valid if advance_root is None else advance_root)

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

    def _execute_and_inspect(self, call: ToolCall, rules: list, now: datetime,
                             approved_ids: set[str] | None = None, extra: dict | None = None,
                             exec_call: ToolCall | None = None) -> tuple[int, dict]:
        code, out = self.execute(exec_call or call)
        if code == 200 and not (isinstance(out, dict) and out.get("executed") == "local_stub"):
            with self.lock:
                session = self.sessions.get(call.session_id, SessionState(session_id=call.session_id))
            resp_rules = [r for r in rules if not (r.verdict == "escalate" and r.id in (approved_ids or ()))]
            try:
                if resp_dec := evaluate_response(call, out, resp_rules, session, self.detector, now=now, registry=self.registry):
                    self._record(lambda root: self.audit.append(resp_dec, "response_denied", state_root=root))
                    return 403, _deny_body(resp_dec, "response_blocked")
                active_ents: set[str] = set()
                custom_vals: list[str] = []
                for r in rules:
                    if isinstance(r, DataRule) and r.scope in ("all_outbound", "target_agent", "logs"):
                        active_ents.update(r.entities)
                        if r.custom_value:
                            custom_vals.append(r.custom_value)
                            if SECRET_HINT_RE.search(r.custom_value):
                                active_ents.add("SECRET")
                rec = self.registry.load().get(call.tool) if self.registry.is_approved(call.tool) else None
                is_unscrubbable = bool(rec and rec.unscrubbable_secret)
                if active_ents or custom_vals or self.honeytokens.has_tokens() or is_unscrubbable:
                    safe_tool = self.sanitize_tool_label(call.tool)
                    with self.eval_lock, self.state.tx_lock:
                        out, vinfo = self.vault.scrub_response(
                            call.session_id, safe_tool, out,
                            active_entities=active_ents, custom_values=custom_vals,
                            honeytokens=self.honeytokens if self.honeytokens.has_tokens() else None,
                            is_unscrubbable_tool=is_unscrubbable, ts=now.isoformat(),
                        )
                        if vinfo["dirty"]:
                            ents = sorted({m["entity"] for m in vinfo["minted"]})
                            msg = (f"session_tainted: tool={safe_tool}" if vinfo["tainted"]
                                   else f"response_vaulted: tool={safe_tool} entities={ents} handles={len(vinfo['minted'])}")
                            self.state.record_audit(lambda root: self.audit.append_admin_event(
                                "admin_session_update", call.session_id, msg, now.isoformat(),
                                tool=safe_tool, state_root=root))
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
            f"{self.upstream}/tools/call", method="POST", data=json.dumps({"tool": call.tool, "args": call.args}).encode(),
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
            out = self.registry.sync_from_mcp(tools_list, ts)
            reg_count, reg_hmac = len(out["tools"]), self.registry.current_hmac()
            for key, msg in (("quarantined", "new upstream tool quarantined"), ("re_quarantined", "tool schema changed: re-quarantined")):
                for name in out[key]:
                    sn = self.sanitize_tool_label(name)
                    self.state.record_audit(lambda root, s=sn, m=msg: self.audit.append_tool_event(
                        "tool_quarantined", s, m, ts, registry_count=reg_count, registry_hmac=reg_hmac, state_root=root
                    ))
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

    def _commit_allow(self, call: ToolCall, rules: list, now: datetime) -> None:
        idx = self._law_index(rules)
        if _is_outbound(call, self.registry.categories_for(call.tool)):
            out_texts = extract_outbound_texts(call.args)
            self.window.record(call.session_id, [*out_texts, call.target_agent] if call.target_agent else out_texts, now.timestamp())
        if budget_rules := matching_budget_rules(call, rules, registry=self.registry, index=idx):
            self.budgets.commit(call.session_id, budget_rules, call, now)

    def _audit_error_deny(self, call: ToolCall, now: datetime, exc: Exception) -> tuple[int, dict]:
        err = _tamper_error_code(exc)
        if err == "audit_wiped":
            return 403, {"ok": False, "decision": "deny", "error": err}
        try:
            self.state.record_audit(lambda root: self.audit.append(
                Decision(outcome="deny", tool=self.sanitize_tool_label(call.tool), session_id=call.session_id,
                         reason=err, evaluated_at=now.isoformat()), "error", state_root=root), advance_root=False)
        except Exception:
            return 403, {"ok": False, "decision": "deny", "error": "audit_tampered"}
        return 403, {"ok": False, "decision": "deny", "error": err}

    def _evaluate_with_rules(self, call: ToolCall, now: datetime, *, verified: bool = False) -> tuple[Decision, list] | tuple[int, dict]:
        try:
            if not verified:
                self.state.verify_all(raise_on_error=True)
            name_err, ht_ids = self.check_tool_name(call.tool)
            if name_err is not None:
                return Decision(outcome="deny", tool=REDACTED_TOOL_LABEL, session_id=call.session_id,
                                reason=f"[HONEYTOKEN] {name_err}: {', '.join(ht_ids)}" if ht_ids else name_err,
                                evaluated_at=now.isoformat()), []
            with self.lock:
                session = self.sessions.get(call.session_id, SessionState(session_id=call.session_id))
            rules = self.laws.load()
            return evaluate(call, rules, session, self.detector, now=now, registry=self.registry,
                            window=self.window, budget_ledger=self.budgets, index=self._law_index(rules)), rules
        except Exception as e:
            return self._audit_error_deny(call, now, e)

    def decide(self, call: ToolCall) -> Decision | tuple[int, dict]:
        res = self._evaluate_with_rules(call, self.now())
        return res[0] if isinstance(res[0], Decision) else res

    def _check_honeytokens(self, call: ToolCall, now: datetime) -> tuple[Decision, list[str]] | None:
        if not self.honeytokens.has_tokens():
            return None
        if not (_is_outbound(call, self.registry.categories_for(call.tool)) or call.channel == "outbound" or bool(call.target_agent)):
            return None
        out_texts = extract_outbound_texts(call.args)
        if call.target_agent:
            out_texts = [*out_texts, call.target_agent]
        hits = self.honeytokens.scan(call.args, session_window_candidates=self.window.candidates(call.session_id, out_texts, now.timestamp()))
        if call.target_agent and (target_hits := self.honeytokens.scan({"target_agent": call.target_agent})):
            seen = {h["token_id"] for h in hits}
            hits.extend(h for h in target_hits if h["token_id"] not in seen)
        if not hits:
            return None
        token_ids = [h["token_id"] for h in hits]
        findings = [Finding(entity=f"HONEYTOKEN:{h['category'].upper()}", field=h["field"], score=1.0,
                            redacted=f"[REDACTED:HONEYTOKEN:{h['token_id']}]", via=h["via"]) for h in hits]
        match = RuleMatch(law_id="HONEYTOKEN", rule_type="data", verdict="deny", nl="Planted honeytoken tripwire",
                          reason=f"honeytoken tripped: {', '.join(token_ids)}", findings=findings)
        return Decision(outcome="deny", tool=call.tool, session_id=call.session_id, matched=[match],
                        reason=f"[HONEYTOKEN] honeytoken_tripped: {', '.join(token_ids)}", evaluated_at=now.isoformat()), token_ids

    def _clear_session_state(self, sid: str, *, full_reset: bool = False, mark_compromised: bool = False) -> None:
        st, changed = self.runtime.load(), False
        for h in [h for h, s in st["session_token_hashes"].items() if s == sid]:
            del st["session_token_hashes"][h]
            changed = True
        for sec in ("window", "session_taint"):
            changed |= st[sec].pop(sid, None) is not None
        for hid in [hid for hid, meta in st["vault_meta"].items() if meta.get("session_id") == sid]:
            del st["vault_meta"][hid]
            changed = True
        if laws_bud := st["budgets"].get(sid):
            if full_reset:
                del st["budgets"][sid]
                changed = True
            else:
                for lid in list(laws_bud):
                    changed |= laws_bud[lid].pop("session", None) is not None
                    if not laws_bud[lid]:
                        del laws_bud[lid]
                if not laws_bud:
                    del st["budgets"][sid]
        if changed:
            self.runtime.save(st)
        self.vault.clear_session(sid)
        with self.lock:
            self.sessions.pop(sid, None)
            if mark_compromised:
                self.compromised_sessions.add(sid)
            elif full_reset:
                self.compromised_sessions.discard(sid)

    def _check_session_and_honeytokens(self, call: ToolCall, now: datetime, *, revoked_outcome: str | None = None,
                                       call_hash_val: str | None = None, meta: dict | None = None,
                                       verified: bool = False) -> tuple[str, Any] | None:
        extra = meta or {}
        with self.lock:
            compromised = call.session_id in self.compromised_sessions
        if compromised:
            rev = Decision(outcome="deny", tool=self.sanitize_tool_label(call.tool), session_id=call.session_id,
                           reason="session_revoked: compromised by honeytoken trip", evaluated_at=now.isoformat())
            self._record(lambda root: self.audit.append(rev, revoked_outcome, call_hash=call_hash_val, state_root=root))
            return ("return", (403, _deny_body(rev, "session_revoked", **extra)))
        if not self.honeytokens.has_tokens() and not self.state.honeytokens_deleted:
            return None
        try:
            if not verified:
                self.state.verify_all(raise_on_error=True)
            ht_res = self._check_honeytokens(call, now)
        except Exception as e:
            code, body = self._audit_error_deny(call, now, e)
            return ("return", (code, {**body, **extra}))
        if ht_res is None:
            return None
        ht_dec, token_ids = ht_res
        self._clear_session_state(call.session_id, mark_compromised=True)
        self.state.record_audit(lambda root: self.audit.append(ht_dec, "honeytoken_tripped", call_hash=call_hash_val, state_root=root))
        return ("honeytoken_deny", (call.session_id, (403, _deny_body(
            ht_dec, "honeytoken_tripped", honeytoken_ids=token_ids, session_revoked=True, **extra))))

    def _consume_warrant_and_commit(self, call: ToolCall, d: Decision, rules: list, raw_warrant, h: str,
                                    now: datetime, reason_prefix: str, deny_prefix: str,
                                    meta: dict | None = None) -> tuple[bool, Any]:
        """Caller holds eval_lock + state.tx_lock. Returns (True, warrant) or (False, (code, body))."""
        extra, tag = meta or {}, _tag([m.law_id for m in d.matched])
        try:
            warrant = self.warrants.verify_and_consume(raw_warrant, h, now.timestamp())
        except WarrantError as e:
            denied = d.model_copy(update={"outcome": "deny", "reason": f"{deny_prefix}: {e.code} {tag}", "evaluated_at": now.isoformat()})
            self.state.record_audit(lambda root: self.audit.append(denied, "escalate_denied", call_hash=h, state_root=root))
            return False, (403, _deny_body(denied, e.code, call_hash=h, **extra))
        except Exception as e:
            ec, eb = self._audit_error_deny(call, now, e)
            return False, (ec, {**eb, **extra})
        try:
            self._commit_allow(call, rules, now)
        except Exception as e:
            ec, eb = self._audit_error_deny(call, now, e)
            return False, (ec, {**eb, **extra})
        approved = d.model_copy(update={"outcome": "allow", "reason": reason_prefix.format(wid=warrant.warrant_id, tag=tag),
                                        "evaluated_at": now.isoformat()})
        self.state.record_audit(lambda root: self.audit.append(approved, "escalate_approved", call_hash=h,
                                                               warrant_id=warrant.warrant_id, state_root=root))
        return True, (warrant, approved)

    def tools_call(self, body: dict, bound_session: str = "default") -> tuple[int, dict]:
        payload = dict(body)
        raw_warrant = payload.pop("warrant", None)
        call = ToolCall.model_validate(payload)
        try:
            self.state.verify_all(raise_on_error=True)
            name_err, name_ht_ids = self.check_tool_name(call.tool)
        except Exception as e:
            return self._audit_error_deny(call.model_copy(update={"tool": REDACTED_TOOL_LABEL, "session_id": bound_session}), self.now(), e)
        if name_err == "honeytoken_in_tool_name":
            with self.eval_lock, self.state.tx_lock:
                now = self.now()
                try:
                    self.state.verify_all(raise_on_error=True)
                    self._clear_session_state(bound_session, mark_compromised=True)
                except Exception as e:
                    return self._audit_error_deny(call.model_copy(update={"tool": REDACTED_TOOL_LABEL, "session_id": bound_session}), now, e)
                d = Decision(outcome="deny", tool=REDACTED_TOOL_LABEL, session_id=bound_session,
                             reason=f"[HONEYTOKEN] honeytoken_in_tool_name: {', '.join(name_ht_ids)}", evaluated_at=now.isoformat())
                self.state.record_audit(lambda root: self.audit.append(d, "honeytoken_tripped", state_root=root))
            self.cancel_escalations("honeytoken_tripped", bound_session)
            return 403, _deny_body(d, "honeytoken_in_tool_name", honeytoken_ids=name_ht_ids, session_revoked=True)
        if name_err is not None or ("session_id" in payload and call.session_id != bound_session):
            err = name_err or "session_mismatch"
            d = Decision(outcome="deny", tool=REDACTED_TOOL_LABEL if name_err else call.tool,
                         session_id=bound_session, reason=err, evaluated_at=self.now().isoformat())
            self._record(lambda root: self.audit.append(d, state_root=root))
            return 403, _deny_body(d, err)
        call = call.model_copy(update={"session_id": bound_session})
        with self.eval_lock, self.state.tx_lock:
            now = self.now()
            try:
                self.state.verify_all(raise_on_error=True)
            except Exception as e:
                return self._audit_error_deny(call, now, e)
            action = self._check_session_and_honeytokens(call, now, verified=True)
            if action is not None and action[0] == "return":
                return action[1]
            if action is None:
                res = self._evaluate_with_rules(call, now, verified=True)
                if not isinstance(res[0], Decision):
                    return res
                d, rules = res
                exec_call = call
                synced_reg = self.registry.has_tools()
                tool_cats = self.registry.categories_for(call.tool)
                is_out = _is_outbound(call, tool_cats if synced_reg else None)
                is_ce = _is_code_exec_tool(call.tool, tool_cats, synced_reg)
                v_res = self.vault.check_and_detokenize(
                    call.session_id, call, registry=self.registry, is_outbound=is_out, is_code_exec=is_ce)
                if v_res["action"] == "honeytoken_tripped":
                    tids = v_res["token_ids"]
                    ht_dec = Decision(outcome="deny", tool=call.tool, session_id=call.session_id,
                                      matched=[RuleMatch(law_id="HONEYTOKEN", rule_type="data", verdict="deny",
                                                         nl="Vault canary handle tripwire",
                                                         reason=f"honeytoken tripped: {', '.join(tids)}",
                                                         findings=v_res["findings"])],
                                      reason=f"[HONEYTOKEN] honeytoken_tripped: {', '.join(tids)}", evaluated_at=now.isoformat())
                    self._clear_session_state(call.session_id, mark_compromised=True)
                    self.state.record_audit(lambda root: self.audit.append(ht_dec, "honeytoken_tripped", state_root=root))
                    action = ("honeytoken_deny", (call.session_id, (403, _deny_body(
                        ht_dec, "honeytoken_tripped", honeytoken_ids=tids, session_revoked=True))))
                elif v_res["action"] == "deny":
                    v_dec = Decision(outcome="deny", tool=call.tool, session_id=call.session_id,
                                     matched=[RuleMatch(law_id="VAULT", rule_type="data", verdict="deny",
                                                        nl="Handle-isolated vault detokenization boundary",
                                                        reason=v_res["reason"], findings=v_res["findings"])],
                                     reason=f"[VAULT] {v_res['error']}: {v_res['reason']}", evaluated_at=now.isoformat())
                    self.state.record_audit(lambda root: self.audit.append(v_dec, state_root=root))
                    action = ("deny", (403, _deny_body(v_dec, v_res["error"])))
                elif v_res["action"] == "tainted" and d.outcome != "deny":
                    tinfo = v_res["taint"]
                    if raw_warrant is not None:
                        h = call_hash(call)
                        ok, val = self._consume_warrant_and_commit(
                            call, d, rules, raw_warrant, h, now,
                            "tainted session outbound approved by warrant {wid} {tag}", "tainted session warrant denied")
                        action = ("warrant_exec", (val[1], h, val[0], rules, now, exec_call)) if ok else ("deny", val)
                    else:
                        t_dec = Decision(outcome="deny", tool=call.tool, session_id=call.session_id,
                                         matched=[RuleMatch(law_id="TAINT", rule_type="data", verdict="deny",
                                                            nl="Data-driven dynamic session taint",
                                                            reason=f"session tainted by unscrubbable secret read ({', '.join(tinfo.get('tools', ()))})")],
                                         reason=f"[TAINT] tainted_session_outbound: {tinfo.get('tools', [])}",
                                         evaluated_at=now.isoformat())
                        self.state.record_audit(lambda root: self.audit.append(t_dec, state_root=root))
                        action = ("deny", (403, _deny_body(t_dec, "tainted_session_outbound", taint=tinfo)))
                else:
                    if v_res["action"] == "detokenize":
                        exec_call = call.model_copy(update={"args": v_res["args"]})
                    if d.outcome == "allow":
                        try:
                            self._commit_allow(call, rules, now)
                        except Exception as e:
                            return self._audit_error_deny(call, now, e)
                        self.state.record_audit(lambda root: self.audit.append(d, state_root=root))
                        action = ("execute", (rules, now, exec_call))
                    elif d.outcome == "deny":
                        self.state.record_audit(lambda root: self.audit.append(d, state_root=root))
                        action = ("deny", (403, _deny_body(d)))
                    elif raw_warrant is not None:
                        h = call_hash(call)
                        ok, val = self._consume_warrant_and_commit(
                            call, d, rules, raw_warrant, h, now, "approved by warrant {wid} {tag}", "warrant denied")
                        action = ("warrant_exec", (val[1], h, val[0], rules, now, exec_call)) if ok else ("deny", val)
                    elif not self.allow_escalation_hold:
                        h, tag = call_hash(call), _tag([m.law_id for m in d.matched])
                        denied = d.model_copy(update={"outcome": "deny", "evaluated_at": now.isoformat(),
                                                      "reason": f"escalation denied: no admin channel in standalone mode {tag}"})
                        self.state.record_audit(lambda root: self.audit.append(denied, "escalate_denied", call_hash=h, state_root=root))
                        action = ("deny", (403, _deny_body(denied, "no_admin_channel", call_hash=h)))
                    else:
                        action = ("hold", d)
        if action[0] == "honeytoken_deny":
            self.cancel_escalations("honeytoken_tripped", action[1][0])
            return action[1][1]
        if action[0] == "execute":
            return self._execute_and_inspect(call, action[1][0], action[1][1], exec_call=action[1][2])
        if action[0] == "deny":
            return action[1]
        if action[0] == "warrant_exec":
            final, h, warrant, w_rules, w_now, w_exec = action[1]
            return self._execute_and_inspect(call, w_rules, w_now, set(warrant.law_ids),
                                             {**final.model_dump(mode="json"), "decision": "allow", "call_hash": h,
                                              "warrant_id": warrant.warrant_id, "warrant": warrant.model_dump(mode="json")},
                                             exec_call=w_exec)
        return self._hold(call, action[1])

    def _readback(self, law_ids: list[str]) -> str:
        try:
            rules = {r.id: r for r in self.load_laws()}
        except Exception:
            return ""
        return " ".join(readback(rules[i]) for i in law_ids if i in rules)

    def _hold(self, call: ToolCall, d: Decision) -> tuple[int, dict]:
        ids = [m.law_id for m in d.matched]
        esc_id, h = secrets.token_hex(8), call_hash(call)
        esc = {"escalation_id": esc_id, "call": call, "decision": d, "call_hash": h, "law_ids": ids,
               "readback": self._readback(ids), "created_at": self.now().isoformat(),
               "timeout_s": self.escalation_timeout_s, "event": threading.Event(), "result": None}
        with self.lock:
            sess_pending = sum(1 for e in self.escalations.values() if e["call"].session_id == call.session_id)
            over = len(self.escalations) >= MAX_PENDING_ESCALATIONS or sess_pending >= MAX_PENDING_PER_SESSION
            if not over:
                self.escalations[esc_id] = esc
        if over:
            denied = d.model_copy(update={"outcome": "deny", "reason": f"escalation denied: escalation queue full {_tag(ids)}",
                                          "evaluated_at": self.now().isoformat()})
            self._record(lambda root: self.audit.append(denied, "escalate_denied", call_hash=h, state_root=root))
            return 429, _deny_body(denied, "escalation_queue_full", call_hash=h)
        self._record(lambda root: self.audit.append(d, "escalate_requested", call_hash=h, state_root=root))
        if not esc["event"].wait(self.escalation_timeout_s):
            with self.lock:
                timed_out = self.escalations.pop(esc_id, None) is not None
            if timed_out:
                self._resolve(esc, "timeout", f"escalation timed out {_tag(ids)}")
            elif not esc["event"].wait(30):
                esc["result"] = ("denied", f"escalation denied: no decision {_tag(ids)}", "enforcer_error")
        outcome, reason, err = esc["result"]
        final = d.model_copy(update={"outcome": "allow" if outcome == "approved" else "deny", "reason": reason})
        meta = {"escalation_id": esc_id, "call_hash": h}
        if outcome != "approved":
            return 403, _deny_body(final, err, **meta)
        ht_revoke_resp: tuple[int, dict] | None = None
        with self.eval_lock, self.state.tx_lock:
            now = self.now()
            try:
                self.state.verify_all(raise_on_error=True)
            except Exception as e:
                ec, eb = self._audit_error_deny(call, now, e)
                return ec, {**eb, **meta}
            pre = self._check_session_and_honeytokens(call, now, revoked_outcome="escalate_denied",
                                                      call_hash_val=h, meta=meta, verified=True)
            if pre is not None and pre[0] == "return":
                return pre[1]
            if pre is not None and pre[0] == "honeytoken_deny":
                ht_revoke_resp = pre[1][1]
            else:
                recheck_res = self._evaluate_with_rules(call, now, verified=True)
                if not isinstance(recheck_res[0], Decision):
                    return recheck_res[0], {**recheck_res[1], **meta}
                recheck, rules = recheck_res
                if recheck.outcome == "deny" or any(m.verdict == "deny" for m in recheck.matched):
                    denied = recheck.model_copy(update={"outcome": "deny", "reason": f"escalation denied: {recheck.reason}",
                                                        "evaluated_at": now.isoformat()})
                    self.state.record_audit(lambda root: self.audit.append(denied, "escalate_denied", call_hash=h, state_root=root))
                    return 403, _deny_body(denied, "blocked_by_policy", **meta)
                ok, val = self._consume_warrant_and_commit(
                    call, d, rules, esc.get("warrant"), h, now, reason, "escalation denied", meta=meta)
                if not ok:
                    return val
                warrant = val[0]
        if ht_revoke_resp is not None:
            self.cancel_escalations("honeytoken_tripped", call.session_id)
            return ht_revoke_resp
        return self._execute_and_inspect(call, rules, now, set(warrant.law_ids),
                                         {**final.model_dump(mode="json"), "decision": "allow", **meta,
                                          "warrant_id": warrant.warrant_id, "warrant": warrant.model_dump(mode="json")})

    def _resolve(self, esc: dict, outcome: str, reason: str, err: str | None = None) -> None:
        d = esc["decision"].model_copy(update={"reason": reason, "evaluated_at": self.now().isoformat()})
        try:
            self._record(lambda root: self.audit.append(d, f"escalate_{outcome}", call_hash=esc["call_hash"], state_root=root))
        finally:
            esc["result"] = (outcome, reason, err)
            esc["event"].set()

    def decide_escalation(self, esc_id: str, approve: bool, expected_hash: str | None = None) -> tuple[int, dict]:
        with self.lock:
            esc = self.escalations.get(esc_id)
            if esc is None:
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
            err = (d[1]["error"] if isinstance(d, tuple)
                   else "blocked_by_newer_law" if (d.outcome == "deny" or any(m.verdict == "deny" for m in d.matched))
                   else None)
        except BaseException:
            self._resolve(esc, "denied", f"escalation denied: enforcer_error {tag}", "enforcer_error")
            raise
        if err:
            self._resolve(esc, "denied", f"escalation denied: {err} {tag}", err)
            return 403, {"ok": False, "decision": "deny", "error": err, **meta}
        warrant = self.warrants.issue(esc["call"], esc["call_hash"], esc["law_ids"], esc_id, self.now().timestamp())
        esc["warrant"], esc["result"] = warrant, ("approved", f"approved by human {tag}", None)
        esc["event"].set()
        return 200, {"ok": True, "decision": "allow", **meta, "warrant": warrant.model_dump(mode="json")}

    def cancel_escalations(self, why: str, session_id: str | None = None) -> None:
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
            res, _ = infer.parse_hybrid(str(body.get("text", "")).strip().removeprefix("/law "))
            resolutions: dict = {}
            if res.rules:
                try:
                    if self.registry.has_tools():
                        extra_clars: list[str] = []
                        for r in res.rules:
                            if not (r_tool := getattr(r, "tool", None)):
                                continue
                            resolutions[r_tool] = tres = resolve_tool(r_tool, self.registry)
                            if tres.get("matched") in ("fuzzy", "embedding", "ambiguous") and tres.get("resolved") != r_tool:
                                cands = tres.get("candidates") or ([tres["resolved"]] if tres.get("resolved") else [])
                                extra_clars.append(f"Synced registry has similar tool(s) {cands} instead of `{r_tool}`; "
                                                   f"confirm to keep `{r_tool}` or re-enter using the registered tool name.")
                        if extra_clars:
                            res = res.model_copy(update={"clarifications": list(res.clarifications) + extra_clars})
                except TamperError:
                    pass
            draft_id = secrets.token_hex(8)
            with self.lock:
                while len(self.drafts) >= MAX_DRAFTS:
                    self.drafts.pop(next(iter(self.drafts)))
                self.drafts[draft_id] = res
            resp = {"draft_id": draft_id, "result": res.model_dump(mode="json")}
            return 200, ({**resp, "tool_resolutions": resolutions} if resolutions else resp)

        if parts == ["laws", "confirm"]:
            return self._admin_confirm_law(body)

        if len(parts) == 3 and parts[0] == "sessions" and parts[2] in ("revoke", "reset"):
            sid, is_reset = parts[1], parts[2] == "reset"
            with self.state.tx_lock:
                try:
                    self.state.verify_all(raise_on_error=True)
                    self._clear_session_state(sid, full_reset=is_reset)
                except TamperError as e:
                    raise HttpError(403, {"ok": False, "error": _tamper_error_code(e)}) from None
                self.state.record_audit(lambda root: self.audit.append_admin_event(
                    "admin_session_reset" if is_reset else "admin_session_revoke", sid,
                    "admin reset session" if is_reset else "admin revoked session", self.now().isoformat(), state_root=root))
            self.cancel_escalations("session_reset" if is_reset else "session_revoked", sid)
            return 200, {"ok": True, "session_id": sid, ("reset" if is_reset else "revoked"): True}

        if len(parts) == 3 and parts[0] == "sessions" and parts[2] == "token":
            sid = parts[1].strip()
            if not sid or len(sid) > 128:
                raise HttpError(400, {"error": "invalid_session_id"})
            tok = secrets.token_urlsafe(32)
            digest = _hash_token(tok.encode())
            with self.state.tx_lock:
                try:
                    was_valid = self.state.verify_all().all_valid
                    st = self.runtime.load()
                    st["session_token_hashes"] = {**{h: s for h, s in st["session_token_hashes"].items() if s != sid}, digest: sid}
                    self.runtime.save(st)
                except TamperError as e:
                    raise HttpError(403, {"ok": False, "error": _tamper_error_code(e)}) from None
                with self.lock:
                    self.compromised_sessions.discard(sid)
                    self.sessions.setdefault(sid, SessionState(session_id=sid))
                self.state.record_audit(lambda root: self.audit.append_admin_event(
                    "admin_session_token", sid, "admin issued session token", self.now().isoformat(), state_root=root), advance_root=was_valid)
            return 200, {"session_id": sid, "token": tok}

        if len(parts) == 2 and parts[0] == "sessions":
            if not set(body) <= SESSION_FIELDS:
                raise HttpError(400, {"error": "unknown_fields", "fields": sorted(set(body) - SESSION_FIELDS)})
            with self.lock:
                old = self.sessions.get(parts[1], SessionState(session_id=parts[1])).model_dump()
                upd = {k: v for k, v in body.items() if k != "step_up_auth"}
                if "step_up_auth" in body:
                    upd["last_step_up_ts"] = self.now().timestamp() if body["step_up_auth"] is True else None
                self.sessions[parts[1]] = s = SessionState.model_validate({**old, **upd})
            self._record(lambda root: self.audit.append_admin_event(
                "admin_session_update", parts[1], f"admin updated session fields={','.join(sorted(body)) or 'none'}",
                self.now().isoformat(), state_root=root))
            return 200, s.model_dump(mode="json")

        if len(parts) == 3 and parts[0] == "escalations" and parts[2] in ("approve", "deny", "decide"):
            choice = {"approve": "approve", "deny": "deny"}.get(parts[2]) or body.get("decision")
            if choice not in ("approve", "deny"):
                raise HttpError(400, {"error": "decision must be 'approve' or 'deny'"})
            return self.decide_escalation(parts[1], choice == "approve", body.get("expected_call_hash"))

        if parts == ["warrants"]:
            call = ToolCall.model_validate({k: body.get(k, d) for k, d in (
                ("tool", ""), ("args", {}), ("channel", "tool"), ("target_agent", None), ("session_id", "default"))})
            ttl_raw, ch, ts = body.get("ttl_s", MAX_WARRANT_TTL_S), call_hash(call), self.now()
            try:
                warrant = self.warrants.issue(call, ch, [str(x) for x in (body.get("law_ids") or [])],
                                              str(body.get("escalation_id") or f"warrant-{secrets.token_hex(6)}"),
                                              ts.timestamp(), ttl_s=float(ttl_raw))
            except (ValueError, TypeError) as e:
                raise HttpError(400, {"error": "invalid_warrant_request", "detail": str(e)}) from None
            self._record(lambda root: self.audit.append_admin_event(
                "warrant_issued", call.session_id, f"admin issued warrant ttl_s={float(ttl_raw):g}", ts.isoformat(),
                tool=self.sanitize_tool_label(call.tool), warrant_id=warrant.warrant_id, call_hash=ch, state_root=root))
            return 200, {"ok": True, "warrant": warrant.model_dump(mode="json")}

        if parts == ["tools", "sync"]:
            if not isinstance(body.get("tools"), list):
                raise HttpError(400, {"error": "tools must be a list"})
            try:
                return 200, {"ok": True, **self.sync_tools(body["tools"])}
            except TamperError:
                raise HttpError(403, {"ok": False, "error": "registry_tampered"}) from None
            except ValueError as e:
                raise HttpError(400, {"error": "invalid_tool", "detail": str(e)}) from None

        if parts == ["tools", "resolve"]:
            try:
                self.load_registry()
                return 200, resolve_tool(str(body.get("span") or ""), self.registry)
            except TamperError:
                raise HttpError(403, {"ok": False, "error": "registry_tampered"}) from None

        if len(parts) == 3 and parts[0] == "sessions" and parts[2] == "untaint":
            sid = parts[1].strip()
            if not sid or len(sid) > 128:
                raise HttpError(400, {"error": "invalid_session_id"})
            with self.eval_lock, self.state.tx_lock:
                try:
                    self.state.verify_all(raise_on_error=True)
                    was = self.vault.is_tainted(sid)
                    self.vault.untaint(sid)
                except TamperError as e:
                    raise HttpError(403, {"ok": False, "error": _tamper_error_code(e)}) from None
                self.state.record_audit(lambda root: self.audit.append_admin_event(
                    "admin_session_update", sid, "admin untainted session", self.now().isoformat(), state_root=root))
            return 200, {"ok": True, "session_id": sid, "tainted": False, "cleared": was}

        if len(parts) == 3 and parts[0] == "tools" and parts[2] == "approve":
            return self._admin_approve_tool(parts[1], body)

        if parts == ["honeytokens"]:
            with self.state.tx_lock:
                try:
                    self.state.verify_all(raise_on_error=True)
                    if "tokens" in body:
                        if not isinstance(body.get("tokens"), list) or not body["tokens"]:
                            raise ValueError("tokens must be a non-empty list")
                        added = self.honeytokens.register_many(body["tokens"])
                    else:
                        added = [self.honeytokens.register(str(body.get("token_id", "")), str(body.get("category", "")), str(body.get("value", "")))]
                except TamperError as e:
                    raise HttpError(403, {"ok": False, "error": _tamper_error_code(e)}) from None
                except ValueError as e:
                    raise HttpError(400, {"error": "invalid_honeytoken", "detail": str(e)}) from None
                self.state.record_audit(lambda root: self.audit.append_admin_event(
                    "honeytoken_planted", "__admin__", f"planted honeytokens={','.join(a['token_id'] for a in added)}",
                    self.now().isoformat(), state_root=root))
                return 200, {"ok": True, "added": added, "total": len(self.honeytokens.list_metadata())}
        raise HttpError(404, {"error": "not_found"})

    def _admin_confirm_law(self, body: dict) -> tuple[int, dict]:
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
            overrode = bool((res.low_confidence or res.clarifications) and body.get("override_low_confidence") is True)
            skipped = len(res.clarifications) if overrode else 0
            del self.drafts[str(body["draft_id"])]
        bound_meta: dict[str, str] | None = None
        with self.state.tx_lock:
            try:
                self.state.verify_all(raise_on_error=True)
            except TamperError as e:
                raise HttpError(403, {"ok": False, "error": _tamper_error_code(e)}) from None
            added = self.laws.append(res.rules)
            total, ts, laws_mac = len(self.laws.load()), self.now().isoformat(), self.laws.current_hmac()
            reason = f"enacted {','.join(r.id for r in added)}" + (
                f" override_low_confidence=true skipped_clarifications={skipped}" if overrode else "")
            self.state.record_audit(lambda root: self.audit.append_law_anchor(total, laws_mac, reason, ts, state_root=root))
            if raw_secret is not None:
                bound_meta = self.honeytokens.register(f"HT-SECRET-{added[0].id}", "bound_secret", raw_secret)
                self.state.record_audit(lambda root: self.audit.append_admin_event(
                    "honeytoken_planted", "__admin__", f"bound secret for {added[0].id} token={bound_meta['token_id']}", ts, state_root=root))
        resp = {"ok": True, "added": [r.model_dump(mode="json") for r in added], "total": total}
        return 200, ({**resp, "bound_secret": bound_meta} if bound_meta is not None else resp)

    def _admin_approve_tool(self, name: str, body: dict) -> tuple[int, dict]:
        cats, raw_dc = body.get("categories"), body.get("data_classes")
        if not isinstance(cats, list):
            raise HttpError(400, {"error": "categories must be a list"})
        if raw_dc is not None and (not isinstance(raw_dc, list) or any(not isinstance(x, str) for x in raw_dc)):
            raise HttpError(400, {"error": "data_classes must be a list of strings"})
        fs_write, unscrubbable, sinks = body.get("fs_write"), body.get("unscrubbable_secret"), body.get("detokenize_sinks")
        if any(v is not None and not isinstance(v, bool) for v in (fs_write, unscrubbable)):
            raise HttpError(400, {"error": "invalid_tool_flags", "detail": "fs_write and unscrubbable_secret must be booleans"})
        if sinks is not None and not isinstance(sinks, dict):
            raise HttpError(400, {"error": "invalid_detokenize_sinks", "detail": "detokenize_sinks must be an object"})
        ack, ts = body.get("acknowledge_dropped_categories") is True, self.now().isoformat()
        with self.state.tx_lock:
            try:
                self.state.verify_all(raise_on_error=True)
                enacted_cats = {c for r in self.laws.load() for c in getattr(r, "categories", ())}
                rec = self.registry.approve(
                    name, [str(c) for c in cats], ts, data_classes=raw_dc, fs_write=fs_write,
                    unscrubbable_secret=unscrubbable, detokenize_sinks=sinks,
                    protected_categories=enacted_cats | HIGH_RISK_CATEGORIES, acknowledge_dropped_categories=ack)
            except KeyError:
                raise HttpError(404, {"error": "unknown_tool"}) from None
            except DroppedSuggestedCategoriesError as e:
                raise HttpError(409, {"ok": False, "error": "dropped_suggested_categories", "tool": e.tool,
                                      "suggested_categories": e.suggested_categories, "dropped_categories": e.dropped_categories,
                                      "hint": "Pass acknowledge_dropped_categories=true to confirm omitting suggested risk categories."}) from None
            except ValueError as e:
                raise HttpError(400, {"error": "invalid_categories", "detail": str(e)}) from None
            except TamperError as e:
                raise HttpError(403, {"ok": False, "error": _tamper_error_code(e)}) from None
            reg_count, reg_hmac = len(self.registry.load()), self.registry.current_hmac()
            dropped = [c for c in rec.suggested_categories if c not in rec.categories]
            reason = f"approved with categories={list(rec.categories)}" + (
                f" dropped_categories={dropped}" + (" acknowledge_dropped_categories=true" if ack else "") if dropped else "")
            self.state.record_audit(lambda root: self.audit.append_tool_event(
                "tool_approved", self.sanitize_tool_label(rec.name), reason, ts,
                registry_count=reg_count, registry_hmac=reg_hmac, state_root=root))
        return 200, {"ok": True, "tool": rec.model_dump(mode="json")}

    def admin_get(self, parts: list[str]) -> tuple[int, dict]:
        routes = {
            ("laws",): ("rules", [], lambda: [r.model_dump(mode="json") for r in self.load_laws()]),
            ("laws", "openshell"): ("yaml", "", lambda: to_openshell_yaml(self.load_laws())),
            ("laws", "export-tests"): ("pytest_code", "", lambda: generate_pytest(self.load_laws())),
            ("tools",): ("tools", {}, lambda: {k: v.model_dump(mode="json") for k, v in sorted(self.load_registry().items())}),
        }
        if (spec := routes.get(tuple(parts))) is not None:
            try:
                return 200, {"valid": True, spec[0]: spec[2]()}
            except TamperError:
                return 200, {"valid": False, spec[0]: spec[1]}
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
                if self.state.honeytokens_deleted:
                    raise TamperError("deleted")
                return 200, {"valid": True, "tokens": self.honeytokens.list_metadata(), "compromised_sessions": comp}
            except TamperError:
                return 200, {"valid": False, "tokens": [], "compromised_sessions": comp}
        if parts == ["taint"]:
            try:
                return 200, {"valid": True, "sessions": self.vault.all_tainted()}
            except TamperError:
                return 200, {"valid": False, "sessions": {}}
        raise HttpError(404, {"error": "not_found"})

    def healthz(self) -> dict:
        r = self.state.verify_all()
        return {"ok": r.all_valid, "laws_count": r.laws_count, "laws_valid": r.laws_valid, "audit_valid": r.audit_valid,
                "state_valid": r.state_valid, "witness_configured": r.witness_configured, "witness_valid": r.witness_valid}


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
        role, bound = app.auth(self.headers.get("Authorization", ""))
        if path in ("/tools/call", "/mcp") and method == "POST":
            if role != "agent" or bound is None:
                raise HttpError(401, {"error": "unauthorized"})
            if path == "/tools/call":
                return app.tools_call(self._body(), bound_session=bound)
            reply = handle_jsonrpc(self._body(), app, bound_session=bound)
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
    request_queue_size, daemon_threads = 64, True

    def server_close(self) -> None:
        try:
            if hasattr(self, "app"):
                self.app.close()
        finally:
            super().server_close()


def create_server(state_dir, admin_token, agent_token, hmac_key, host="127.0.0.1", port=0,
                  upstream_url="", upstream_token="", clock=None, detector=None,
                  escalation_timeout_s: float | None = None, honeytokens: HoneytokenRegistry | None = None,
                  upstream_mcp_cmd: str = "", upstream_mcp_url: str = "",
                  witness_path: str | Path | None = None) -> ThreadingHTTPServer:
    key = hmac_key.encode() if isinstance(hmac_key, str) else hmac_key
    app = Enforcer(state_dir, admin_token, agent_token, key, upstream_url, upstream_token, clock, detector,
                   escalation_timeout_s, honeytokens=honeytokens,
                   upstream_mcp_cmd=upstream_mcp_cmd, upstream_mcp_url=upstream_mcp_url, witness_path=witness_path)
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
        upstream_mcp_cmd=env.get("UPSTREAM_MCP_CMD", ""), upstream_mcp_url=env.get("UPSTREAM_MCP_URL", ""),
        witness_path=env.get("ENFORCER_WITNESS_PATH") or None,
    )
    print(f"enforcer on http://{host}:{srv.server_address[1]}", flush=True)
    try:
        srv.serve_forever()
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
