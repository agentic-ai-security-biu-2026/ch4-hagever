"""The proxy between an agent and its tools: judge each call under the signed laws, log it, then forward it."""
from __future__ import annotations

import hmac
import os
import secrets
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from enforcer.budgets import BudgetLedger
from enforcer.codescan import CodeRejected
from enforcer.detectors import Detector, SECRET_HINT_RE, _clean_text, decode_layers, has_secret_value
from enforcer.engine import (
    InvalidArgumentError, LawIndex, _is_code_exec_tool, _is_outbound,
    canonicalize_args, code_to_sandbox, evaluate, evaluate_response, matching_budget_rules,
)
from enforcer.honeytokens import HoneytokenRegistry, starting_honeytokens
from enforcer.http_server import (
    _deny_body, _dump, _err, _hash_token, _ht_match, _require_sid, _tag, _warrant_fields, args_display, call_hash,
    create_server, dispatch_admin_get, dispatch_admin_post, error_code, forward_upstream_http, main, mask_text,
)
from enforcer.mcp_plugin import UpstreamMCPClient, UpstreamMCPError, _validate_upstream_url
from enforcer.registry import ToolRegistry
from enforcer.runner import RunnerUnavailable, run_code
from enforcer.session_ops import (
    SessionError, Sessions, build_limit_match, decision_deny_meta, limit_error_code, partition_honeytoken_hits,
    session_revoke_window,
)
from enforcer.store import EventLog, Laws, TamperError
from enforcer.types import AuditEntry, Decision, Finding, RuleMatch, ToolCall
from enforcer.vault import DataVault
from enforcer.warrants import WarrantAuthority, WarrantError
from enforcer.window import SessionWindow, extract_outbound_texts
from parser.readback import readback
from parser.schema import DataRule

NAME_PII = ("CREDIT_CARD", "IL_ID", "IBAN_CODE", "EMAIL_ADDRESS", "PHONE_NUMBER")
REDACTED_TOOL_LABEL = "[REDACTED:tool_name]"
MAX_PENDING_ESCALATIONS, MAX_PENDING_PER_SESSION, MAX_DRAFTS = 64, 16, 256
ESCALATION_TIMEOUT_S = 120.0
HIGH_RISK_CATEGORIES = frozenset({
    "financial", "outbound", "destructive", "code_execution", "identity_access", "agent_delegation", "bulk_export",
})


def _utc_now() -> datetime:
    return datetime.now(UTC)


@lru_cache(maxsize=1024)
def _masked_law(text: str) -> str:
    return mask_text(text)


class Enforcer:
    """Judges and forwards tool calls. All lasting state is in one signed event log."""

    def __init__(
        self, state_dir, admin_token, agent_token, hmac_key, upstream_url, upstream_token, clock, detector,
        escalation_timeout_s: float | None = None, honeytokens: HoneytokenRegistry | None = None,
        allow_escalation_hold: bool = True, upstream_mcp_cmd: str = "", upstream_mcp_url: str = "",
        witness_path: str | Path | None = None,
    ):
        if not admin_token or not agent_token or admin_token == agent_token:
            raise ValueError("admin and agent tokens must be set and different")
        self.upstream, mcp_url = _validate_upstream_url(upstream_url), _validate_upstream_url(upstream_mcp_url)
        mcp_on = bool((upstream_mcp_cmd or "").strip() or mcp_url)
        self.upstream_mcp = (
            UpstreamMCPClient(cmd=upstream_mcp_cmd or "", url=mcp_url, token=upstream_token) if mcp_on else None
        )
        self.admin, self.agent, self.upstream_token = admin_token.encode(), agent_token.encode(), upstream_token
        self.clock, self.detector = clock or _utc_now, detector or Detector()
        self.state = EventLog(
            state_dir, hmac_key, witness_path or os.environ.get("ENFORCER_WITNESS_PATH", "").strip() or None
        )
        self.laws, self.registry, self.sessions = Laws(self.state), ToolRegistry(self.state), Sessions(self.state)
        self.warrants = WarrantAuthority(hmac_key, self.state)
        self.window = SessionWindow(state=self.state, hmac_key=hmac_key)
        self.budgets, self.vault = BudgetLedger(self.state), DataVault(self.state, hmac_key=hmac_key)
        self.honeytokens = honeytokens or HoneytokenRegistry(state=self.state)
        self.lock = threading.Lock()  # guards drafts and escalations, which live only in memory
        self.drafts: dict[str, Any] = {}
        self.escalations: dict[str, dict[str, Any]] = {}
        self._index: tuple[list, LawIndex] | None = None
        default_timeout = os.environ.get("ESCALATION_TIMEOUT_S", ESCALATION_TIMEOUT_S)
        self.escalation_timeout_s = float(default_timeout if escalation_timeout_s is None else escalation_timeout_s)
        self.allow_escalation_hold = bool(allow_escalation_hold)
        if honeytokens is None:
            self._plant_starting_honeytokens()

    def _plant_starting_honeytokens(self) -> None:
        try:
            with self.state.transaction():
                if not self.honeytokens.has_tokens():
                    planted = self.honeytokens.register_many(starting_honeytokens())
                    ids = ",".join(token["token_id"] for token in planted)
                    self.log_admin("honeytoken_planted", f"planted honeytokens={ids}")
        except TamperError:
            return  # every later call reports the tampering

    def now(self) -> datetime:
        current = self.clock()
        return current if isinstance(current, datetime) else datetime.fromtimestamp(current, UTC)

    def _ts(self) -> str:
        return self.now().isoformat()

    @contextmanager
    def admin_change(self):
        """A transaction for an administrator's request: refused while the state cannot be trusted."""
        try:
            with self.state.transaction():
                yield
        except TamperError:
            raise _err(403, "state_tampered", ok=False) from None
        except SessionError as exc:
            raise _err(exc.status, exc.error, ok=False, **({"detail": exc.detail} if exc.detail else {})) from None

    def auth(self, header: str) -> tuple[str | None, str | None]:
        token = header.removeprefix("Bearer ").encode() if header.startswith("Bearer ") else b""
        if not token:
            return None, None
        for expected, role, sid in ((self.admin, "admin", None), (self.agent, "agent", "default")):
            if hmac.compare_digest(token, expected):
                return role, sid
        with self.state.transaction():
            sid = self.state.get("tokens", _hash_token(token))
        return ("agent", sid) if sid is not None else (None, None)

    def close(self) -> None:
        if self.upstream_mcp is not None:
            self.upstream_mcp.close()

    def mask(self, text: str) -> str:
        """Hide personal data, secrets and planted honeytokens in law text that goes into the audit trail."""
        return mask_text(_masked_law(text), lambda part: bool(self.honeytokens.scan({"law": part})))

    def log_decision(
        self, dec: Decision, outcome: str | None = None, *, ch: str | None = None, wid: str | None = None,
    ) -> AuditEntry:
        """Write a decision, together with every state change staged for it."""
        return self.state.append(
            ts=dec.evaluated_at, tool=dec.tool, session_id=dec.session_id, outcome=outcome or dec.outcome,
            reason=dec.reason, call_hash=ch, warrant_id=wid,
            matched_law_ids=[match.law_id for match in dec.matched],
            matched_nl=[self.mask(match.nl) for match in dec.matched],
            detected_entities=sorted({finding.entity for match in dec.matched for finding in match.findings}),
        )

    def log_admin(
        self, outcome: str, reason: str, *, sid: str = "__admin__", tool: str = "__admin__", **extra: Any,
    ) -> AuditEntry:
        """Write an administrator's action, together with every state change staged for it."""
        return self.state.append(
            ts=self._ts(), tool=tool, session_id=sid, outcome=outcome, reason=reason, **extra
        )

    def close_session(self, sid: str, status: str, log: Callable[[], Any]) -> dict[str, Any]:
        """End a session in the same append as the event that ends it, then clear what is only in memory."""
        with self.state.transaction():
            record = self.sessions.end(sid, self.now().timestamp(), status)
            self.vault.drop_handles(sid)
            log()
        self.sessions.forget(sid)
        self.vault.forget(sid)
        return record

    def end_session(
        self, sid: str, *, reason: str = "agent_session_end", status: str = "ended",
        outcome: str = "admin_session_end",
    ) -> tuple[int, dict]:
        sid = _require_sid(sid)
        with self.admin_change():
            rec = self.close_session(sid, status, lambda: self.log_admin(outcome, reason, sid=sid))
        self.cancel_escalations(f"session_{status}", sid)
        out = {"ok": True, "session_id": sid, status: True}
        return 200, out if status == "revoked" else {
            **out, "ended_at": rec["ended_at"], "revoked_before_ts": rec["revoked_before_ts"],
        }

    def _trip_honeytoken(
        self, sid: str, tool: str, token_ids: list[str], now: datetime, *,
        err: str = "honeytoken_tripped", matched=(), ch: str | None = None, extra: dict | None = None,
    ) -> tuple[int, dict]:
        dec = Decision(
            outcome="deny", tool=tool, session_id=sid, matched=list(matched),
            reason=f"[HONEYTOKEN] {err}: {', '.join(token_ids)}", evaluated_at=now.isoformat(),
        )
        self.close_session(sid, "compromised", lambda: self.log_decision(dec, "honeytoken_tripped", ch=ch))
        return 403, _deny_body(dec, err, honeytoken_ids=token_ids, session_revoked=True, **(extra or {}))

    def _policy_deny(
        self, call: ToolCall, now: datetime, err: str, reason: str, *, matched=(), outcome: str | None = None,
        ch: str | None = None, extra: dict | None = None, status: int = 403,
    ) -> tuple[int, dict]:
        dec = Decision(outcome="deny", tool=call.tool, session_id=call.session_id,
                       matched=list(matched), reason=reason, evaluated_at=now.isoformat())
        self.log_decision(dec, outcome, ch=ch)
        return status, _deny_body(dec, err, **(extra or {}))

    def load_laws(self) -> list:
        with self.state.transaction():
            return self.laws.load()

    def load_registry(self) -> dict:
        with self.state.transaction():
            return self.registry.load()

    def _scrub_and_audit_response(self, call: ToolCall, out: Any, rules: list, now: datetime) -> Any:
        scopes = ("all_outbound", "target_agent", "logs")
        scoped = [rule for rule in rules if isinstance(rule, DataRule) and rule.scope in scopes]
        custom_vals = [rule.custom_value for rule in scoped if rule.custom_value]
        entities = {ent for rule in scoped for ent in rule.entities}
        if any(SECRET_HINT_RE.search(val) for val in custom_vals):
            entities.add("SECRET")
        rec = self.registry.load().get(call.tool) if self.registry.is_approved(call.tool) else None
        unscrub = bool(rec and rec.unscrubbable_secret)
        if not (entities or custom_vals or self.honeytokens.has_tokens() or unscrub):
            return out
        safe_tool = self.sanitize_tool_label(call.tool)
        ht_ref = self.honeytokens if self.honeytokens.has_tokens() else None
        with self.state.transaction():
            scrubbed, info = self.vault.scrub_response(
                call.session_id, safe_tool, out, active_entities=entities, custom_values=custom_vals,
                honeytokens=ht_ref, is_unscrubbable_tool=unscrub, ts=now.isoformat(),
            )
            if info["dirty"]:
                minted_entities = sorted({item["entity"] for item in info["minted"]})
                if info["tainted"]:
                    msg = f"session_tainted: tool={safe_tool}"
                else:
                    msg = f"response_vaulted: tool={safe_tool} entities={minted_entities} handles={len(info['minted'])}"
                self.log_admin("admin_session_update", msg, sid=call.session_id, tool=safe_tool)
        return scrubbed

    def _execute_and_inspect(
        self, call: ToolCall, rules: list, now: datetime, approved_ids: set[str] | None = None,
        extra: dict | None = None, exec_call: ToolCall | None = None,
    ) -> tuple[int, dict]:
        try:
            before = self._session_mark(call.session_id)
            code, out = self.execute(exec_call or call)
            after = self._session_mark(call.session_id)
        except Exception as exc:
            return self._error_deny(call, now, exc)
        if after != before:
            drop_err = after[1][0] if after[1] else "session_ended"
            msg = f"{drop_err}: upstream response dropped because session ended mid-flight"
            return self._policy_deny(call, self.now(), drop_err, msg, extra={"session_revoked": True})
        if code == 200 and not (isinstance(out, dict) and out.get("executed") == "local_stub"):
            try:
                sess = self.sessions.view(call.session_id, now.timestamp())
                skip = approved_ids or set()
                resp_rules = [rule for rule in rules if not (rule.verdict == "escalate" and rule.id in skip)]
                resp_dec = evaluate_response(
                    call, out, resp_rules, sess, self.detector, now=now, registry=self.registry
                )
                if resp_dec:
                    self.log_decision(resp_dec, "response_denied")
                    return 403, _deny_body(resp_dec, "response_blocked")
                out = self._scrub_and_audit_response(call, out, rules, now)
            except Exception as exc:
                return self._error_deny(call, now, exc)
        return (code, {**(out if isinstance(out, dict) else {"result": out}), **extra}) if extra else (code, out)

    def _session_mark(self, sid: str) -> tuple[int, tuple[str, str] | None]:
        """What changes when a session ends, is revoked or gets a new token while a tool call is running."""
        with self.state.transaction():
            return self.sessions.generation(sid) or 1, self.sessions.blocked(sid)

    def execute(self, call: ToolCall) -> tuple[int, dict]:
        try:
            source = code_to_sandbox(call, self.laws.load(), self.registry)
            if source is not None:
                result = run_code(source)
                return 200, {"ok": result["exit_code"] == 0, "decision": "allow", "tool": call.tool,
                             "executed": "sandbox", "result": result}
        except CodeRejected as exc:
            return self._policy_deny(call, self.now(), "code_not_runnable", f"code_not_runnable: {exc}")
        except RunnerUnavailable as exc:
            return self._policy_deny(call, self.now(), "no_code_runner", f"no_code_runner: {exc}")
        if self.upstream_mcp is not None:
            try:
                res = self.upstream_mcp.tools_call(call.tool, call.args)
                return 200, {"ok": not bool(res.get("isError")), "decision": "allow",
                             "tool": call.tool, "executed": "upstream_mcp", "result": res}
            except UpstreamMCPError as exc:
                return 502, {"ok": False, "error": exc.code, "reason": exc.reason}
        if not self.upstream:
            return 200, {"ok": True, "decision": "allow", "tool": call.tool,
                         "args": call.args, "executed": "local_stub"}
        return forward_upstream_http(self.upstream, self.upstream_token, call)

    def sync_tools(self, tools_list: list[dict]) -> dict:
        with self.state.transaction():
            out = self.registry.sync_from_mcp(tools_list, self._ts())
            for key, reason in (("quarantined", "new upstream tool quarantined"),
                                ("re_quarantined", "tool schema changed: re-quarantined")):
                for name in out[key]:
                    self.log_admin("tool_quarantined", reason, tool=self.sanitize_tool_label(name))
        return out

    def discover_upstream_tools(self) -> list[dict]:
        if self.upstream_mcp is None:
            raise RuntimeError("upstream MCP client not configured")
        self.sync_tools(self.upstream_mcp.tools_list())
        return self.registry.visible_tools()

    def check_tool_name(self, tool: str) -> tuple[str | None, list[str]]:
        if self.honeytokens.has_tokens():
            ht_hits = self.honeytokens.scan({"tool": tool})
            real_hits, limit_hits = partition_honeytoken_hits(ht_hits)
            if real_hits:
                return "honeytoken_in_tool_name", [hit["token_id"] for hit in real_hits]
            if limit_hits:
                return limit_error_code(limit_hits), []
        if self.detector.scan({"tool": tool}, entities=list(NAME_PII)):
            return "pii_in_tool_name", []
        cleaned = _clean_text(tool)
        is_secret = has_secret_value(cleaned) or any(has_secret_value(dec) for dec, _ in decode_layers(cleaned))
        return ("secret_in_tool_name", []) if is_secret else (None, [])

    def sanitize_tool_label(self, tool: str) -> str:
        try:
            err, _ = self.check_tool_name(tool)
        except Exception:
            return REDACTED_TOOL_LABEL
        return REDACTED_TOOL_LABEL if err is not None else tool

    def _law_index(self, rules: list) -> LawIndex:
        if self._index is None or self._index[0] is not rules:
            self._index = (rules, LawIndex(rules))
        return self._index[1]

    def _outbound_texts(self, call: ToolCall) -> list[str]:
        out = extract_outbound_texts(call.args)
        return [*out, call.target_agent] if call.target_agent else out

    def _stage_allow(self, call: ToolCall, rules: list, now: datetime) -> None:
        """Stage everything an allowed call changes. The next logged decision makes it durable."""
        now_ts = now.timestamp()
        if _is_outbound(call, self.registry.categories_for(call.tool)):
            self.window.record(call.session_id, self._outbound_texts(call), now_ts)
        budget_rules = matching_budget_rules(call, rules, registry=self.registry, index=self._law_index(rules))
        self.budgets.commit(call.session_id, budget_rules, call, now, arg_roles=self.registry.arg_roles_for(call.tool))
        self.sessions.keep_alive(call.session_id, now_ts, session_revoke_window(rules))

    def _error_deny(self, call: ToolCall, now: datetime, exc: Exception) -> tuple[int, dict]:
        """Refuse a call because the enforcer itself failed. A log that was tampered with is never written to."""
        err = error_code(exc)
        if err != "state_tampered":
            dec = Decision(outcome="deny", tool=self.sanitize_tool_label(call.tool),
                           session_id=call.session_id, reason=err, evaluated_at=now.isoformat())
            try:
                self.log_decision(dec, "error")
            except Exception as again:
                err = error_code(again)
        return 403, {"ok": False, "decision": "deny", "error": err}

    def _evaluate_with_rules(self, call: ToolCall, now: datetime) -> tuple[Decision, list[Any]]:
        name_err, ht_ids = self.check_tool_name(call.tool)
        if name_err is not None:
            reason = f"[HONEYTOKEN] {name_err}: {', '.join(ht_ids)}" if ht_ids else name_err
            denied = Decision(outcome="deny", tool=REDACTED_TOOL_LABEL, session_id=call.session_id,
                              evaluated_at=now.isoformat(), reason=reason)
            return denied, []
        rules = self.laws.load()
        decision = evaluate(
            call, rules, self.sessions.view(call.session_id, now.timestamp()), self.detector, now=now,
            registry=self.registry, window=self.window, budget_ledger=self.budgets, index=self._law_index(rules),
            live_mono=time.monotonic(),
        )
        return decision, rules

    def _canonical_call(self, call: ToolCall) -> ToolCall:
        roles = self.registry.arg_roles_for(call.tool)
        host_keys = {k for k, role in roles.items() if role == "host"}
        return call.model_copy(update={"args": canonicalize_args(call.args, host_keys=host_keys)})

    def decide(self, call: ToolCall) -> Decision:
        """Judge a call without logging or forwarding it."""
        with self.state.transaction():
            now = self.now()
            try:
                call = self._canonical_call(call)
            except InvalidArgumentError as exc:
                return Decision(outcome="deny", tool=self.sanitize_tool_label(call.tool),
                                session_id=call.session_id, evaluated_at=now.isoformat(), reason=str(exc))
            return self._evaluate_with_rules(call, now)[0]

    def _check_session_and_honeytokens(
        self, call: ToolCall, now: datetime, *,
        rev_out: str | None = None, ch: str | None = None, meta: dict | None = None,
    ) -> tuple[str, Any] | None:
        extra = meta or {}
        blocked = self.sessions.blocked(call.session_id)
        if blocked is not None:
            err_code, reason = blocked
            redacted = call.model_copy(update={"tool": self.sanitize_tool_label(call.tool)})
            return "deny", self._policy_deny(
                redacted, now, err_code, reason,
                outcome=rev_out, ch=ch, extra={**extra, "session_revoked": True},
            )
        is_out = _is_outbound(call, self.registry.categories_for(call.tool)) or call.channel == "outbound"
        if not self.honeytokens.has_tokens() or not (is_out or call.target_agent):
            return None
        win = self.window.candidates(call.session_id, self._outbound_texts(call), now.timestamp())
        hits = self.honeytokens.scan(call.args, session_window_candidates=win)
        if call.target_agent:
            seen = {hit["token_id"] for hit in hits}
            more = self.honeytokens.scan({"target_agent": call.target_agent})
            hits.extend(hit for hit in more if hit["token_id"] not in seen)
        if not hits:
            return None
        real_hits, limit_hits = partition_honeytoken_hits(hits)
        if not real_hits:
            err_code, match = build_limit_match(limit_hits)
            return "deny", self._policy_deny(
                call, now, err_code, f"scanner limit exceeded: {err_code}",
                matched=[match], outcome=rev_out, ch=ch, extra=extra,
            )
        token_ids = [hit["token_id"] for hit in real_hits]
        findings = [
            Finding(entity=f"HONEYTOKEN:{hit['category'].upper()}", field=hit["field"], score=1.0,
                    redacted=f"[REDACTED:HONEYTOKEN:{hit['token_id']}]", via=hit["via"], evidence="known")
            for hit in real_hits
        ]
        match = _ht_match("Planted honeytoken tripwire", token_ids, findings)
        result = self._trip_honeytoken(call.session_id, call.tool, token_ids, now, matched=[match], ch=ch, extra=extra)
        return "honeytoken_deny", (call.session_id, result)

    def _consume_warrant_and_commit(
        self, call: ToolCall, dec: Decision, rules: list, raw_warrant, call_digest: str, now: datetime,
        reason_prefix: str, deny_prefix: str, meta: dict | None = None,
    ) -> tuple[bool, Any]:
        tag = _tag([match.law_id for match in dec.matched])
        session = self.sessions.record(call.session_id)
        try:
            with self.state.transaction():
                warrant = self.warrants.verify_and_consume(
                    raw_warrant, call_digest, now.timestamp(), session.get("revoked_before_ts", 0.0),
                    session.get("revoked_generation", 0),
                )
                self._stage_allow(call, rules, now)
                self.window.approve(call.session_id, [finding for match in dec.matched for finding in match.findings])
                approved = dec.model_copy(update={
                    "outcome": "allow", "evaluated_at": now.isoformat(),
                    "reason": reason_prefix.format(wid=warrant.warrant_id, tag=tag),
                })
                self.log_decision(approved, "escalate_approved", ch=call_digest, wid=warrant.warrant_id)
        except WarrantError as exc:
            self.sessions.touch(call.session_id, now.timestamp())
            return False, self._policy_deny(
                call, now, exc.code, f"{deny_prefix}: {exc.code} {tag}", matched=dec.matched,
                outcome="escalate_denied", ch=call_digest, extra={"call_hash": call_digest, **(meta or {})},
            )
        self.sessions.touch(call.session_id, now.timestamp())
        return True, (warrant, approved)

    def _handle_warrant(
        self, call: ToolCall, dec: Decision, rules: list, raw_warrant, now: datetime,
        ok_msg: str, deny_msg: str, exec_call: ToolCall,
    ) -> tuple[str, Any]:
        digest = call_hash(call)
        ok, val = self._consume_warrant_and_commit(call, dec, rules, raw_warrant, digest, now, ok_msg, deny_msg)
        return ("warrant_exec", (val[1], digest, val[0], rules, now, exec_call)) if ok else ("deny", val)

    def tools_call(self, body: dict, bound_session: str = "default") -> tuple[int, dict]:
        payload = {k: v for k, v in body.items() if k != "warrant"}
        raw_warrant = body.get("warrant")
        call = ToolCall.model_validate(payload)
        bound = call.model_copy(update={"session_id": bound_session})
        now = self.now()
        try:
            with self.state.transaction():
                now = self.now()
                try:
                    bound = self._canonical_call(bound)
                except InvalidArgumentError as exc:
                    return self._policy_deny(
                        bound.model_copy(update={"tool": self.sanitize_tool_label(bound.tool)}),
                        now, "invalid_url", str(exc),
                    )
                spoofed = "session_id" in payload and call.session_id != bound_session
                kind, data = self._judge(bound, raw_warrant, spoofed, now)
            return self._carry_out(bound, kind, data)
        except Exception as exc:
            return self._error_deny(bound, now, exc)

    def _carry_out(self, call: ToolCall, kind: str, data: Any) -> tuple[int, dict]:
        """Forward, hold or refuse a call that was judged. Runs without the state lock."""
        if kind in ("honeytoken_deny", "deny_cancel"):
            self.cancel_escalations("honeytoken_tripped" if kind == "honeytoken_deny" else "session_ended", data[0])
            return data[1]
        if kind == "execute":
            return self._execute_and_inspect(call, data[0], data[1], exec_call=data[2])
        if kind == "warrant_exec":
            fields = _warrant_fields(data[0], data[1], data[2])
            return self._execute_and_inspect(call, data[3], data[4], set(data[2].law_ids), fields, exec_call=data[5])
        return self._hold(call, data) if kind == "hold" else data

    def _judge(self, call: ToolCall, raw_warrant: Any, spoofed: bool, now: datetime) -> tuple[str, Any]:
        """Decide what to do with a call. Runs inside one transaction, so no other call can come between."""
        name_err, token_ids = self.check_tool_name(call.tool)
        if name_err == "honeytoken_in_tool_name":
            tripped = self._trip_honeytoken(call.session_id, REDACTED_TOOL_LABEL, token_ids, now, err=name_err)
            return "honeytoken_deny", (call.session_id, tripped)
        if name_err is not None:
            redacted = call.model_copy(update={"tool": REDACTED_TOOL_LABEL})
            return "deny", self._policy_deny(redacted, now, name_err, name_err)
        if spoofed:
            return "deny", self._policy_deny(call, now, "session_mismatch", "session_mismatch")
        return self._check_session_and_honeytokens(call, now) or self._evaluate_locked(call, raw_warrant, now)

    def _check_vault_egress(
        self, call: ToolCall, dec: Decision, now: datetime, *, allow_taint_warrant: bool = False,
        out: str | None = None, ch: str | None = None, meta: dict | None = None,
    ) -> tuple[str, Any]:
        extra = meta or {}
        synced_reg, cats = self.registry.has_tools(), self.registry.categories_for(call.tool)
        v_res = self.vault.check_and_detokenize(
            call.session_id, call, registry=self.registry,
            is_outbound=_is_outbound(call, cats if synced_reg else None),
            is_code_exec=_is_code_exec_tool(call.tool, cats, synced_reg),
        )
        act = v_res["action"]
        if act == "honeytoken_tripped":
            token_ids = [tid for tid in v_res["token_ids"] if tid != "HT-TRUNCATED"]
            if not token_ids:
                return "deny", self._policy_deny(
                    call, now, "payload_limit_exceeded", "scanner limit exceeded: payload_limit_exceeded",
                    outcome=out, ch=ch, extra=extra,
                )
            match = _ht_match("Vault canary handle tripwire", token_ids, v_res["findings"])
            tripped = self._trip_honeytoken(
                call.session_id, call.tool, token_ids, now, matched=[match], ch=ch, extra=extra
            )
            return "honeytoken_deny", (call.session_id, tripped)
        if act == "deny":
            match = RuleMatch(
                law_id="VAULT", rule_type="data", verdict="deny", reason=v_res["reason"],
                nl="Handle-isolated vault detokenization boundary", findings=v_res["findings"],
            )
            return "deny", self._policy_deny(
                call, now, v_res["error"], f"[VAULT] {v_res['error']}: {v_res['reason']}",
                matched=[match], outcome=out, ch=ch, extra=extra,
            )
        if act == "tainted" and dec.outcome != "deny":
            taint_info = v_res["taint"]
            if allow_taint_warrant:
                return "tainted_warrant", taint_info
            tools = taint_info.get("tools", [])
            match = RuleMatch(
                law_id="TAINT", rule_type="data", verdict="deny", nl="Data-driven dynamic session taint",
                reason=f"session tainted by unscrubbable secret read ({', '.join(tools)})",
            )
            return "deny", self._policy_deny(
                call, now, "tainted_session_outbound", f"[TAINT] tainted_session_outbound: {tools}",
                matched=[match], outcome=out, ch=ch, extra={"taint": taint_info, **extra},
            )
        return "ok", call.model_copy(update={"args": v_res["args"]}) if act == "detokenize" else call

    def _eval_with_vault(
        self, call: ToolCall, now: datetime, *, allow_taint_warrant: bool = False,
        out: str | None = None, ch: str | None = None, meta: dict | None = None,
    ) -> tuple[str, Any]:
        extra = meta or {}
        dec, rules = self._evaluate_with_rules(call, now)
        vk, vdata = self._check_vault_egress(
            call, dec, now, allow_taint_warrant=allow_taint_warrant, out=out, ch=ch, meta=meta
        )
        if vk != "ok":
            return vk, (dec, rules, vdata) if vk == "tainted_warrant" else vdata
        exec_call = vdata
        if exec_call is not call and dec.outcome != "deny":
            second, second_rules = self._evaluate_with_rules(exec_call, now)
            stricter = second.outcome == "escalate" and len(second.matched) >= len(dec.matched)
            if second.outcome == "deny" or dec.outcome == "allow" or stricter:
                dec, rules = second, second_rules
        audit_out, err_code = decision_deny_meta(dec)
        if err_code == "session_lease_expired":
            self.close_session(
                call.session_id, "ended",
                lambda: self.log_admin("admin_session_end", "session_lease_expired", sid=call.session_id),
            )
        return "ok", (dec, rules, exec_call, audit_out, err_code)

    def _evaluate_locked(self, call: ToolCall, raw_warrant, now: datetime) -> tuple[str, Any]:
        kind, payload = self._eval_with_vault(call, now, allow_taint_warrant=raw_warrant is not None)
        if kind in ("honeytoken_deny", "deny"):
            if kind == "deny":
                self.sessions.touch(call.session_id, now.timestamp())
            return kind, payload
        if kind == "tainted_warrant":
            ok_msg = "tainted session outbound approved by warrant {wid} {tag}"
            return self._handle_warrant(
                call, payload[0], payload[1], raw_warrant, now, ok_msg, "tainted session warrant denied", call
            )
        dec, rules, exec_call, audit_out, err_code = payload
        if dec.outcome == "allow":
            self._stage_allow(call, rules, now)
            self.log_decision(dec)
            self.sessions.touch(call.session_id, now.timestamp())
            return "execute", (rules, now, exec_call)
        if dec.outcome == "deny":
            self.log_decision(dec, audit_out)
            if err_code == "session_lease_expired":
                return "deny_cancel", (call.session_id, (403, _deny_body(dec, err_code, session_revoked=True)))
            self.sessions.touch(call.session_id, now.timestamp())
            return "deny", (403, _deny_body(dec, err_code))
        if raw_warrant is not None:
            return self._handle_warrant(
                call, dec, rules, raw_warrant, now, "approved by warrant {wid} {tag}", "warrant denied", exec_call
            )
        self.sessions.touch(call.session_id, now.timestamp())
        if not self.allow_escalation_hold:
            digest, tag = call_hash(call), _tag([match.law_id for match in dec.matched])
            msg = f"escalation denied: no admin channel in standalone mode {tag}"
            return "deny", self._policy_deny(
                call, now, "no_admin_channel", msg, matched=dec.matched,
                outcome="escalate_denied", ch=digest, extra={"call_hash": digest},
            )
        return "hold", dec

    def _readback(self, law_ids: list[str]) -> str:
        try:
            rules = {rule.id: rule for rule in self.load_laws()}
        except Exception:
            return ""
        return " ".join(readback(rules[law_id]) for law_id in law_ids if law_id in rules)

    def _recheck_approved(self, call: ToolCall, dec: Decision, esc: dict, digest: str, rsn: str, meta: dict):
        with self.state.transaction():
            now = self.now()
            pre = self._check_session_and_honeytokens(call, now, rev_out="escalate_denied", ch=digest, meta=meta)
            if pre is not None:
                return ("done", pre[1]) if pre[0] == "deny" else ("ht", pre[1][1])
            kind, payload = self._eval_with_vault(call, now, out="escalate_denied", ch=digest, meta=meta)
            if kind in ("deny", "honeytoken_deny"):
                return ("ht", payload[1]) if kind == "honeytoken_deny" else ("done", payload)
            recheck, rules, exec_call, _, err_code = payload
            if recheck.outcome == "deny" or any(match.verdict == "deny" for match in recheck.matched):
                return "done", self._policy_deny(
                    call.model_copy(update={"tool": recheck.tool}), now, err_code or "blocked_by_policy",
                    f"escalation denied: {recheck.reason}", matched=recheck.matched,
                    outcome="escalate_denied", ch=digest, extra=meta,
                )
            ok, val = self._consume_warrant_and_commit(
                call, dec, rules, esc.get("warrant"), digest, now, rsn, "escalation denied", meta=meta
            )
            return ("exec", (rules, now, val[0], exec_call)) if ok else ("done", val)

    def _hold(self, call: ToolCall, dec: Decision) -> tuple[int, dict]:
        ids = [match.law_id for match in dec.matched]
        esc_id, digest = secrets.token_hex(8), call_hash(call)
        event = threading.Event()
        esc: dict[str, Any] = {
            "escalation_id": esc_id, "call": call, "decision": dec, "call_hash": digest, "law_ids": ids,
            "readback": self._readback(ids), "created_at": self.now().isoformat(),
            "timeout_s": self.escalation_timeout_s, "event": event, "result": None,
        }
        with self.lock:
            sess_n = sum(1 for item in self.escalations.values() if item["call"].session_id == call.session_id)
            over = len(self.escalations) >= MAX_PENDING_ESCALATIONS or sess_n >= MAX_PENDING_PER_SESSION
            if not over:
                self.escalations[esc_id] = esc
        if over:
            return self._policy_deny(
                call, self.now(), "escalation_queue_full", f"escalation denied: escalation queue full {_tag(ids)}",
                matched=dec.matched, outcome="escalate_denied", ch=digest, extra={"call_hash": digest},
                status=429,
            )
        try:
            self.log_decision(dec, "escalate_requested", ch=digest)
        except Exception:
            with self.lock:
                self.escalations.pop(esc_id, None)
            raise
        if not event.wait(self.escalation_timeout_s):
            with self.lock:
                timed_out = self.escalations.pop(esc_id, None) is not None
            if timed_out:
                self._resolve(esc, "timeout", f"escalation timed out {_tag(ids)}")
            elif not event.wait(30):
                esc["result"] = ("denied", f"escalation denied: no decision {_tag(ids)}", "enforcer_error")
        outcome, reason, err = esc["result"]
        meta = {"escalation_id": esc_id, "call_hash": digest}
        final = dec.model_copy(update={"outcome": "allow" if outcome == "approved" else "deny", "reason": reason})
        if outcome != "approved":
            return 403, _deny_body(final, err, **meta)
        try:
            kind, payload = self._recheck_approved(call, dec, esc, digest, reason, meta)
        except Exception as exc:
            status, body = self._error_deny(call, self.now(), exc)
            return status, {**body, **meta}
        if kind != "exec":
            if kind == "ht":
                self.cancel_escalations("honeytoken_tripped", call.session_id)
            return payload
        rules, now, warrant, exec_call = payload
        warrant_fields = {**_warrant_fields(final, digest, warrant), "escalation_id": esc_id}
        return self._execute_and_inspect(call, rules, now, set(warrant.law_ids), warrant_fields, exec_call=exec_call)

    def _resolve(self, esc: dict, outcome: str, reason: str, err: str | None = None) -> None:
        dec = esc["decision"].model_copy(update={"reason": reason, "evaluated_at": self.now().isoformat()})
        try:
            self.log_decision(dec, f"escalate_{outcome}", ch=esc["call_hash"])
        except Exception as exc:
            err = error_code(exc)  # the call is refused either way
        esc["result"] = (outcome, reason, err)
        esc["event"].set()

    def decide_escalation(self, esc_id: str, approve: bool, expected_hash: str | None = None) -> tuple[int, dict]:
        with self.lock:
            esc = self.escalations.get(esc_id)
            if esc is None:
                raise _err(404, "unknown_escalation")
            if expected_hash is not None and not hmac.compare_digest(str(expected_hash), esc["call_hash"]):
                raise _err(409, "call_hash_mismatch")
            del self.escalations[esc_id]
        tag, meta = _tag(esc["law_ids"]), {"escalation_id": esc_id, "call_hash": esc["call_hash"]}
        if not approve:
            self._resolve(esc, "denied", f"escalation denied by human {tag}")
            return 200, {"ok": True, "decision": "deny", **meta}
        sid = esc["call"].session_id
        err, extra = None, {}
        try:
            with self.state.transaction():
                dec, blocked = self.decide(esc["call"]), self.sessions.blocked(sid)
                if dec.outcome == "deny" or any(match.verdict == "deny" for match in dec.matched):
                    err = "blocked_by_newer_law"
                elif blocked is not None:
                    err, extra = blocked[0], {"session_revoked": True}
                warrant = self.warrants.issue(
                    esc["call"], esc["call_hash"], esc["law_ids"], esc_id, self.now().timestamp(),
                    session_generation=self.sessions.generation(sid) or 1,
                )
        except Exception as exc:
            err = error_code(exc)
        if err:
            self._resolve(esc, "denied", f"escalation denied: {err} {tag}", err)
            return 403, {"ok": False, "decision": "deny", "error": err, **extra, **meta}
        esc["warrant"], esc["result"] = warrant, ("approved", f"approved by human {tag}", None)
        esc["event"].set()
        return 200, {"ok": True, "decision": "allow", **meta, "warrant": _dump(warrant)}

    def cancel_escalations(self, why: str, session_id: str | None = None) -> None:
        with self.lock:
            held = [
                self.escalations.pop(key) for key, val in list(self.escalations.items())
                if session_id in (None, val["call"].session_id)
            ]
        for esc in held:
            self._resolve(esc, "denied", f"escalation denied: {why} {_tag(esc['law_ids'])}", why)

    def pending_escalations(self) -> list[dict]:
        with self.lock:
            items = list(self.escalations.values())
        keys = ("escalation_id", "law_ids", "readback", "call_hash", "created_at", "timeout_s")
        return [{**{k: e[k] for k in keys}, "tool": e["call"].tool, "args": e["call"].args,
                 "args_display": args_display(e["call"]), "session_id": e["call"].session_id,
                 "call": _dump(e["call"]), "decision": _dump(e["decision"])} for e in items]

    def admin_post(self, parts: list[str], body: dict) -> tuple[int, dict]:
        return dispatch_admin_post(self, parts, body)

    def admin_get(self, parts: list[str]) -> tuple[int, dict]:
        return dispatch_admin_get(self, parts)

    def healthz(self) -> dict:
        valid = self.state.fault() is None
        return {
            "ok": valid, "laws_count": len(self.laws.load()) if valid else 0, "laws_valid": valid,
            "audit_valid": valid, "state_valid": valid, "witness_valid": valid,
            "witness_configured": self.state.has_external_witness,
        }


if __name__ == "__main__":
    main()
