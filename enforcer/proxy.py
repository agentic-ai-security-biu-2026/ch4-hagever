"""Police Proxy: fail-closed policy enforcement orchestration between agent and tools."""
from __future__ import annotations

import hmac
import os
import secrets
import threading
import time
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from enforcer.budgets import BudgetLedger
from enforcer.detectors import Detector, SECRET_HINT_RE, _clean_text, decode_layers, has_secret_value
from enforcer.engine import (
    LawIndex, _is_code_exec_tool, _is_outbound, _is_write_file_tool,
    _match_key, evaluate, evaluate_response, matching_budget_rules,
)
from enforcer.honeytokens import HoneytokenRegistry
from enforcer.http_server import (
    Handler, HttpError, MAX_BODY, _Server, _check_non_loopback_dev_tokens, _deny_body, _dump, _err,
    _hash_token, _ht_match, _is_active_session as _is_active, _require_sid, _tag, _tamper_error_code,
    _warrant_fields, args_display, call_hash, create_server, dispatch_admin_get, dispatch_admin_post,
    forward_upstream_http, main, run,
)
from enforcer.mcp_plugin import UpstreamMCPClient, UpstreamMCPError, _validate_upstream_url
from enforcer.session_ops import (
    SESSION_FIELDS, _GRANT_KEYS, _decision_deny_meta, _default_grants, _grants_from_dict,
    _max_wall, _min_session_revoke_window, _session_rec, _strip_session_entries,
    build_limit_match, clear_vault_handles, limit_error_code, partition_honeytoken_hits,
    restore_enforcer_ram, session_block_info, snapshot_enforcer_ram, touch_activity,
)
from enforcer.store import StateManager, TamperError
from enforcer.types import Decision, Finding, RuleMatch, SessionState, ToolCall
from enforcer.vault import DataVault
from enforcer.warrants import WarrantAuthority, WarrantError
from enforcer.window import SessionWindow, extract_outbound_texts
from parser import infer as infer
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


class Enforcer:
    """Policy enforcement state backed by StateManager (4 signed stores + audit.jsonl + optional WitnessHead)."""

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
        wp = witness_path if witness_path is not None else (os.environ.get("ENFORCER_WITNESS_PATH") or None)
        self.state = StateManager(Path(state_dir), hmac_key, honeytokens=honeytokens, witness_path=wp)
        self.laws, self.registry, self.honeytokens = self.state.laws, self.state.registry, self.state.honeytokens
        self.runtime, self.audit = self.state.runtime, self.state.audit
        self.warrants = WarrantAuthority(hmac_key, runtime_store=self.runtime)
        self.window = SessionWindow(runtime_store=self.runtime)
        self.budgets, self.vault = BudgetLedger(self.runtime), DataVault(self.runtime)
        self.eval_lock, self.lock = threading.Lock(), threading.Lock()
        self.admin, self.agent, self.upstream_token = admin_token.encode(), agent_token.encode(), upstream_token
        self.clock, self.detector = clock or _utc_now, detector or Detector()
        self._session_activity: dict[str, tuple[float, float]] = {}
        try:
            self.compromised_sessions: set[str] = set(self.audit.compromised_sessions())
        except TamperError:
            self.compromised_sessions = set()
        self.drafts: dict[str, Any] = {}
        self.escalations: dict[str, dict[str, Any]] = {}
        self._index_cache: tuple[str, int, LawIndex] | None = None
        default_timeout = os.environ.get("ESCALATION_TIMEOUT_S", ESCALATION_TIMEOUT_S)
        self.escalation_timeout_s = float(default_timeout if escalation_timeout_s is None else escalation_timeout_s)
        self.allow_escalation_hold = bool(allow_escalation_hold)

    def now(self) -> datetime:
        current = self.clock()
        return current if isinstance(current, datetime) else datetime.fromtimestamp(current, UTC)

    def _ts(self) -> str:
        return self.now().isoformat()

    def _is_comp(self, sid: str) -> bool:
        with self.lock:
            return sid in self.compromised_sessions

    def _touch(self, sid: str, now_ts: float) -> None:
        with self.lock:
            touch_activity(self._session_activity, sid, now_ts, time.monotonic())

    def _snap_ram(self) -> dict[str, Any]:
        return snapshot_enforcer_ram(self)

    def _restore_ram(self, snap: dict[str, Any]) -> None:
        restore_enforcer_ram(self, snap)

    def _atomic_tx(self):
        return self.state.atomic_transaction(on_snapshot=self._snap_ram, on_restore=self._restore_ram)

    def auth(self, header: str) -> tuple[str | None, str | None]:
        token = header.removeprefix("Bearer ").encode() if header.startswith("Bearer ") else b""
        if not token:
            return None, None
        for expected, role, sid in ((self.admin, "admin", None), (self.agent, "agent", "default")):
            if hmac.compare_digest(token, expected):
                return role, sid
        try:
            hashes = list(self.runtime.read()["session_token_hashes"].items())
        except TamperError:
            return None, None
        digest = _hash_token(token)
        hits = [sid for stored_hash, sid in hashes if hmac.compare_digest(digest, stored_hash)]
        return ("agent", hits[-1]) if hits else (None, None)

    def close(self) -> None:
        if self.upstream_mcp is not None:
            self.upstream_mcp.close()

    def _record(self, writer, *, adv: bool | None = None):
        advance = self.state.verify_all().all_valid if adv is None else adv
        return self.state.record_audit(writer, advance_root=advance)

    def _audit_dec(
        self, dec: Decision, out: str | None = None, *,
        ch: str | None = None, wid: str | None = None, adv: bool | None = True,
    ) -> None:
        self._record(lambda r: self.audit.append(dec, out, call_hash=ch, warrant_id=wid, state_root=r), adv=adv)

    def _audit_tool(self, out: str, tool: str, reason: str, ts: str, cnt: int, mac: str) -> None:
        self.state.record_audit(lambda r: self.audit.append_tool_event(out, tool, reason, ts, cnt, mac, state_root=r))

    def _audit_admin(self, kind: str, sid: str, msg: str, ts: str | None = None, *, adv: bool | None = True, **kw):
        stamp = ts or self._ts()
        self._record(lambda r: self.audit.append_admin_event(kind, sid, msg, stamp, state_root=r, **kw), adv=adv)

    @contextmanager
    def _admin_tx(self, *, lock_eval: bool = False):
        eval_guard = self.eval_lock if lock_eval else nullcontext()
        with eval_guard, self.state.tx_lock:
            try:
                all_valid = self.state.verify_all(raise_on_error=True).all_valid
            except TamperError as exc:
                raise _err(403, _tamper_error_code(exc), ok=False) from None
            with self._atomic_tx():
                yield all_valid

    def _hydrate_session(self, sid: str) -> SessionState:
        rec = self.runtime.read()["sessions"].get(sid)
        with self.lock:
            act = self._session_activity.get(sid)
            comp = sid in self.compromised_sessions
        status = "compromised" if comp else (rec.get("status", "active") if rec else "active")
        ended_at = rec.get("ended_at") if rec else None
        active = status == "active" and ended_at is None
        candidates = (rec.get("last_active_wall") if (rec and active) else None, act[0] if act else None)
        walls = [float(val) for val in candidates if val is not None]
        grants = _grants_from_dict(rec.get("grants")) if (rec and active) else _default_grants()
        revoked_before = float(rec.get("revoked_before_ts", 0.0) or 0.0) if rec else 0.0
        return SessionState(
            session_id=sid, **grants, status=status, ended_at=ended_at, revoked_before_ts=revoked_before,
            lease_until_ts=rec.get("lease_until_ts") if rec else None,
            last_active_wall=max(walls) if walls else None, last_active_mono=act[1] if act else None,
        )

    def _session_meta(self, sid: str) -> tuple[int, str, bool, float, int]:
        rec = self.runtime.read()["sessions"].get(sid)
        comp = self._is_comp(sid)
        if rec is None:
            return 0, ("compromised" if comp else "active"), comp, 0.0, 0
        return (int(rec.get("generation", 1)), str(rec.get("status", "active")), comp,
                float(rec.get("revoked_before_ts", 0.0) or 0.0), int(rec.get("revoked_generation", 0) or 0))

    def _maybe_checkpoint_lease(self, sid: str, rules: list, now_ts: float) -> None:
        min_w = _min_session_revoke_window(rules)
        if min_w is None:
            return
        rec = self.runtime.read()["sessions"].get(sid)
        lease = rec.get("lease_until_ts") if rec is not None else None
        if _is_active(rec) and lease is not None and (min_w / 2.0) <= (float(lease) - now_ts) <= min_w:
            return
        state = self.runtime.load()
        cur = dict(state["sessions"].get(sid) or _session_rec(now_ts))
        if not _is_active(cur):
            return
        cur["lease_until_ts"] = float(now_ts + min_w)
        cur["last_active_wall"] = _max_wall(cur.get("last_active_wall"), now_ts)
        state["sessions"][sid] = cur
        self.runtime.save(state)

    def _record_code_provenance(self, call: ToolCall, rules: list) -> None:
        key = _match_key(call.tool)
        is_write = (key == "fs_write" or _is_write_file_tool(key)
                    or (self.registry.has_tools() and self.registry.fs_write_for(call.tool)))
        if not is_write:
            return
        try:
            from enforcer.codescan import extract_write_provenance, record_written_file
        except ModuleNotFoundError:
            if any(getattr(rule, "require", None) == "code_scan" for rule in rules):
                raise
            return
        realpaths, content, ambiguous = extract_write_provenance(call.args)
        if not realpaths:
            return
        if ambiguous or content is None:
            mut = self.runtime.load()
            stale = [path for path in realpaths if mut["code_provenance"].pop(path, None) is not None]
            if stale:
                self.runtime.save(mut)
            return
        mut = self.runtime.load()
        mut["code_provenance"][realpaths[0]] = record_written_file(realpaths[0], content, call.session_id)
        self.runtime.save(mut)

    def _end_session(
        self, sid: str, now_ts: float, *, status: str = "ended", reason: str = "session ended",
        audit_outcome: str = "admin_session_end", full_reset: bool = False,
        write_audit: bool = True, adv: bool | None = True,
    ) -> dict[str, Any]:
        with self._atomic_tx():
            state = self.runtime.load()
            _strip_session_entries(state, sid, full_reset=full_reset)
            prev = state["sessions"].get(sid) or {}
            now_f = float(now_ts)
            cur_gen = int(prev.get("generation", 1))
            rec = _session_rec(
                now_f, status=status, generation=cur_gen + 1, ended_at=now_f,
                created_at=float(prev.get("created_at", now_f)),
                revoked_before_ts=max(float(prev.get("revoked_before_ts", 0.0) or 0.0), now_f),
                revoked_generation=max(int(prev.get("revoked_generation", 0) or 0), cur_gen),
            )
            state["sessions"][sid] = rec
            self.runtime.save(state)
            if full_reset:
                self.vault.clear_session(sid)
            else:
                clear_vault_handles(self.vault, sid)
            with self.lock:
                self._session_activity.pop(sid, None)
                if status == "compromised":
                    self.compromised_sessions.add(sid)
                elif full_reset:
                    self.compromised_sessions.discard(sid)
            if write_audit:
                ts_iso = datetime.fromtimestamp(now_f, UTC).isoformat()
                self._audit_admin(audit_outcome, sid, reason, ts_iso, adv=adv)
            return rec

    def end_session(self, sid: str, *, reason: str = "agent_session_end") -> tuple[int, dict]:
        sid = _require_sid(sid)
        now_ts = self.now().timestamp()
        with self._admin_tx():
            rec = self._end_session(sid, now_ts, status="ended", reason=reason)
        self.cancel_escalations("session_ended", sid)
        return 200, {"ok": True, "session_id": sid, "ended": True,
                     "ended_at": rec["ended_at"], "revoked_before_ts": rec["revoked_before_ts"]}

    def _trip_honeytoken(
        self, sid: str, tool: str, token_ids: list[str], now: datetime, *,
        err: str = "honeytoken_tripped", matched=(), ch: str | None = None, extra: dict | None = None,
    ) -> tuple[int, dict]:
        dec = Decision(
            outcome="deny", tool=tool, session_id=sid, matched=list(matched),
            reason=f"[HONEYTOKEN] {err}: {', '.join(token_ids)}", evaluated_at=now.isoformat(),
        )
        with self._atomic_tx():
            self._end_session(sid, now.timestamp(), status="compromised", reason=err, write_audit=False)
            self._audit_dec(dec, "honeytoken_tripped", ch=ch)
        return 403, _deny_body(dec, err, honeytoken_ids=token_ids, session_revoked=True, **(extra or {}))

    def _policy_deny(
        self, call: ToolCall, now: datetime, err: str, reason: str, *, law_id: str | None = None,
        nl: str = "", rule_reason: str = "", findings=(), matched=None, outcome: str | None = None,
        ch: str | None = None, extra: dict | None = None, status: int = 403, adv: bool | None = True,
    ) -> tuple[int, dict]:
        if matched is not None:
            matches = list(matched)
        elif law_id:
            matches = [RuleMatch(law_id=law_id, rule_type="data", verdict="deny", nl=nl,
                                 reason=rule_reason or reason, findings=list(findings))]
        else:
            matches = []
        dec = Decision(outcome="deny", tool=call.tool, session_id=call.session_id,
                       matched=matches, reason=reason, evaluated_at=now.isoformat())
        self._audit_dec(dec, outcome, ch=ch, adv=adv)
        return status, _deny_body(dec, err, **(extra or {}))

    def _anchored(self, store, anchor_fn, label: str):
        with self.state.tx_lock:
            data = store.load()
            anchor = anchor_fn()
            if anchor is not None and anchor != (len(data), store.current_hmac()):
                raise TamperError(f"{label} rollback or deletion detected")
            return data

    def load_laws(self) -> list:
        return self._anchored(self.laws, self.audit.latest_law_anchor, "laws")

    def load_registry(self) -> dict:
        return self._anchored(self.registry, self.audit.latest_registry_anchor, "registry")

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
        with self.eval_lock, self._atomic_tx():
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
                self._audit_admin("admin_session_update", call.session_id, msg, now.isoformat(), tool=safe_tool)
        return scrubbed

    def _execute_and_inspect(
        self, call: ToolCall, rules: list, now: datetime, approved_ids: set[str] | None = None,
        extra: dict | None = None, exec_call: ToolCall | None = None,
    ) -> tuple[int, dict]:
        try:
            start_gen, start_status, start_comp, _, _ = self._session_meta(call.session_id)
            code, out = self.execute(exec_call or call)
            end_gen, end_status, end_comp, _, _ = self._session_meta(call.session_id)
        except Exception as exc:
            return self._audit_error_deny(call, now, exc)
        ended_mid_flight = (
            end_gen != start_gen or (start_status == "active" and end_status != "active")
            or (not start_comp and end_comp)
        )
        if ended_mid_flight:
            drop_err = "session_revoked" if (end_status in ("revoked", "compromised") or end_comp) else "session_ended"
            msg = f"{drop_err}: upstream response dropped because session ended mid-flight"
            return self._policy_deny(call, self.now(), drop_err, msg, extra={"session_revoked": True})
        if code == 200 and not (isinstance(out, dict) and out.get("executed") == "local_stub"):
            try:
                sess = self._hydrate_session(call.session_id)
                skip = approved_ids or set()
                resp_rules = [rule for rule in rules if not (rule.verdict == "escalate" and rule.id in skip)]
                resp_dec = evaluate_response(
                    call, out, resp_rules, sess, self.detector, now=now, registry=self.registry
                )
                if resp_dec:
                    self._audit_dec(resp_dec, "response_denied", adv=None)
                    return 403, _deny_body(resp_dec, "response_blocked")
                out = self._scrub_and_audit_response(call, out, rules, now)
            except Exception as exc:
                return self._audit_error_deny(call, now, exc)
        return (code, {**(out if isinstance(out, dict) else {"result": out}), **extra}) if extra else (code, out)

    def execute(self, call: ToolCall) -> tuple[int, dict]:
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
        ts = self.now().isoformat()
        with self._atomic_tx():
            self.load_registry()
            prev_mac = self.registry.current_hmac()
            out = self.registry.sync_from_mcp(tools_list, ts)
            reg_count, reg_hmac = len(out["tools"]), self.registry.current_hmac()
            labels = (("quarantined", "new upstream tool quarantined"),
                      ("re_quarantined", "tool schema changed: re-quarantined"))
            events = [(self.sanitize_tool_label(name), msg) for key, msg in labels for name in out[key]]
            if not events and reg_hmac != prev_mac:
                events = [("__admin__", "tools_synced: registry updated")]
            for safe_name, msg in events:
                self._audit_tool("tool_quarantined", safe_name, msg, ts, reg_count, reg_hmac)
        return out

    def discover_upstream_tools(self) -> list[dict]:
        if self.upstream_mcp is None:
            raise RuntimeError("upstream MCP client not configured")
        self.load_registry()
        self.sync_tools(self.upstream_mcp.tools_list())
        return self.registry.visible_tools()

    def check_tool_name(self, tool: str) -> tuple[str | None, list[str]]:
        if self.state.honeytokens_deleted:
            raise TamperError("honeytokens file deleted")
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
        sig = self.laws.current_hmac()
        if not (self._index_cache and self._index_cache[0] == sig and self._index_cache[1] == len(rules)):
            self._index_cache = (sig, len(rules), LawIndex(rules))
        return self._index_cache[2]

    def _outbound_texts(self, call: ToolCall) -> list[str]:
        out = extract_outbound_texts(call.args)
        return [*out, call.target_agent] if call.target_agent else out

    def _commit_allow(self, call: ToolCall, rules: list, now: datetime) -> None:
        now_ts = now.timestamp()
        rt_mac_before = self.runtime.current_hmac()
        min_w = _min_session_revoke_window(rules)
        if _is_outbound(call, self.registry.categories_for(call.tool)):
            self.window.record(call.session_id, self._outbound_texts(call), now_ts)
        budget_rules = matching_budget_rules(call, rules, registry=self.registry, index=self._law_index(rules))
        if budget_rules:
            self.budgets.commit(call.session_id, budget_rules, call, now)
        self._record_code_provenance(call, rules)
        self._maybe_checkpoint_lease(call.session_id, rules, now_ts)
        rec = self.runtime.read()["sessions"].get(call.session_id)
        if (rec is not None and _is_active(rec) and now_ts > float(rec.get("last_active_wall") or 0.0)
                and (min_w is None or self.runtime.current_hmac() != rt_mac_before)):
            state = self.runtime.load()
            cur = dict(state["sessions"][call.session_id])
            cur["last_active_wall"] = _max_wall(cur.get("last_active_wall"), now_ts)
            state["sessions"][call.session_id] = cur
            self.runtime.save(state)

    def _audit_error_deny(self, call: ToolCall, now: datetime, exc: Exception) -> tuple[int, dict]:
        err = _tamper_error_code(exc)
        if err != "audit_wiped":
            dec = Decision(outcome="deny", tool=self.sanitize_tool_label(call.tool),
                           session_id=call.session_id, reason=err, evaluated_at=now.isoformat())
            try:
                self._audit_dec(dec, "error", adv=False)
            except Exception:
                err = "audit_tampered"
        return 403, {"ok": False, "decision": "deny", "error": err}

    def _evaluate_with_rules(
        self, call: ToolCall, now: datetime, *, verified: bool = False,
    ) -> tuple[Decision, list[Any]] | tuple[int, dict[str, Any]]:
        try:
            if not verified:
                self.state.verify_all(raise_on_error=True)
            name_err, ht_ids = self.check_tool_name(call.tool)
            if name_err is not None:
                reason = f"[HONEYTOKEN] {name_err}: {', '.join(ht_ids)}" if ht_ids else name_err
                denied = Decision(outcome="deny", tool=REDACTED_TOOL_LABEL, session_id=call.session_id,
                                  evaluated_at=now.isoformat(), reason=reason)
                return denied, []
            prov = self.runtime.read()["code_provenance"] or None
            rules = self.laws.load()
            decision = evaluate(
                call, rules, self._hydrate_session(call.session_id), self.detector, now=now,
                registry=self.registry, window=self.window, budget_ledger=self.budgets,
                index=self._law_index(rules), code_provenance=prov, live_mono=time.monotonic(),
            )
            return decision, rules
        except Exception as exc:
            return self._audit_error_deny(call, now, exc)

    def decide(self, call: ToolCall) -> Decision | tuple[int, dict[str, Any]]:
        first, second = self._evaluate_with_rules(call, self.now())
        if isinstance(first, Decision):
            return first
        return first, second if isinstance(second, dict) else {}

    def _check_session_and_honeytokens(
        self, call: ToolCall, now: datetime, *,
        rev_out: str | None = None, ch: str | None = None, meta: dict | None = None,
    ) -> tuple[str, Any] | None:
        extra = meta or {}
        rec = self.runtime.read()["sessions"].get(call.session_id)
        blocked = session_block_info(rec, self._is_comp(call.session_id))
        if blocked is not None:
            err_code, reason = blocked
            redacted = call.model_copy(update={"tool": self.sanitize_tool_label(call.tool)})
            return "return", self._policy_deny(
                redacted, now, err_code, reason,
                outcome=rev_out, ch=ch, extra={**extra, "session_revoked": True}, adv=None,
            )
        is_out = _is_outbound(call, self.registry.categories_for(call.tool)) or call.channel == "outbound"
        if not self.honeytokens.has_tokens() or not (is_out or call.target_agent):
            return None
        try:
            win = self.window.candidates(call.session_id, self._outbound_texts(call), now.timestamp())
            ht_reg = self.honeytokens
            hits = ht_reg.scan(call.args, session_window_candidates=win)
            if call.target_agent:
                seen = {hit["token_id"] for hit in hits}
                hits.extend(h for h in ht_reg.scan({"target_agent": call.target_agent}) if h["token_id"] not in seen)
        except Exception as exc:
            code, body = self._audit_error_deny(call, now, exc)
            return "return", (code, {**body, **extra})
        if not hits:
            return None
        real_hits, limit_hits = partition_honeytoken_hits(hits)
        if not real_hits:
            err_code, match = build_limit_match(limit_hits)
            return "return", self._policy_deny(
                call, now, err_code, f"scanner limit exceeded: {err_code}",
                matched=[match], outcome=rev_out, ch=ch, extra=extra, adv=None,
            )
        token_ids = [hit["token_id"] for hit in real_hits]
        findings = [
            Finding(entity=f"HONEYTOKEN:{hit['category'].upper()}", field=hit["field"], score=1.0,
                    redacted=f"[REDACTED:HONEYTOKEN:{hit['token_id']}]", via=hit["via"])
            for hit in real_hits
        ]
        match = _ht_match("Planted honeytoken tripwire", token_ids, findings)
        result = self._trip_honeytoken(call.session_id, call.tool, token_ids, now, matched=[match], ch=ch, extra=extra)
        return "honeytoken_deny", (call.session_id, result)

    def _consume_warrant_and_commit(
        self, call: ToolCall, dec: Decision, rules: list, raw_warrant, call_digest: str, now: datetime,
        reason_prefix: str, deny_prefix: str, meta: dict | None = None,
    ) -> tuple[bool, Any]:
        extra = meta or {}
        tag = _tag([match.law_id for match in dec.matched])
        try:
            with self._atomic_tx():
                _, _, _, rev_ts, rev_gen = self._session_meta(call.session_id)
                warrant = self.warrants.verify_and_consume(raw_warrant, call_digest, now.timestamp(), rev_ts, rev_gen)
                self._commit_allow(call, rules, now)
                self._touch(call.session_id, now.timestamp())
                approved = dec.model_copy(update={
                    "outcome": "allow", "evaluated_at": now.isoformat(),
                    "reason": reason_prefix.format(wid=warrant.warrant_id, tag=tag),
                })
                self._audit_dec(approved, "escalate_approved", ch=call_digest, wid=warrant.warrant_id)
        except WarrantError as exc:
            self._touch(call.session_id, now.timestamp())
            denied = self._policy_deny(
                call, now, exc.code, f"{deny_prefix}: {exc.code} {tag}", matched=dec.matched,
                outcome="escalate_denied", ch=call_digest, extra={"call_hash": call_digest, **extra},
            )
            return False, denied
        except Exception as exc:
            err_code, err_body = self._audit_error_deny(call, now, exc)
            return False, (err_code, {**err_body, **extra})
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
        redacted_call = call.model_copy(update={"tool": REDACTED_TOOL_LABEL, "session_id": bound_session})
        with self.eval_lock, self.state.tx_lock:
            now = self.now()
            try:
                self.state.verify_all(raise_on_error=True)
                name_err, name_ht_ids = self.check_tool_name(call.tool)
                if name_err == "honeytoken_in_tool_name":
                    tripped = self._trip_honeytoken(bound_session, REDACTED_TOOL_LABEL, name_ht_ids, now, err=name_err)
                    action: tuple[str, Any] = ("honeytoken_deny", (bound_session, tripped))
                elif name_err is not None or ("session_id" in payload and call.session_id != bound_session):
                    err = name_err or "session_mismatch"
                    bad = redacted_call if name_err else call.model_copy(update={"session_id": bound_session})
                    action = ("deny", self._policy_deny(bad, now, err, err))
                else:
                    call = call.model_copy(update={"session_id": bound_session})
                    action = self._check_session_and_honeytokens(call, now) or self._evaluate_locked(
                        call, raw_warrant, now
                    )
            except Exception as exc:
                return self._audit_error_deny(redacted_call, now, exc)
        kind, data = action
        if kind in ("return", "deny", "honeytoken_deny", "deny_cancel"):
            if kind in ("honeytoken_deny", "deny_cancel"):
                why = "honeytoken_tripped" if kind == "honeytoken_deny" else "session_ended"
                self.cancel_escalations(why, data[0])
                return data[1]
            return data
        if kind == "execute":
            return self._execute_and_inspect(call, data[0], data[1], exec_call=data[2])
        if kind == "warrant_exec":
            wf = _warrant_fields(data[0], data[1], data[2])
            return self._execute_and_inspect(call, data[3], data[4], set(data[2].law_ids), wf, exec_call=data[5])
        return self._hold(call, data)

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
                    outcome=out, ch=ch, extra=extra, adv=None,
                )
            match = _ht_match("Vault canary handle tripwire", token_ids, v_res["findings"])
            tripped = self._trip_honeytoken(
                call.session_id, call.tool, token_ids, now, matched=[match], ch=ch, extra=extra
            )
            return "honeytoken_deny", (call.session_id, tripped)
        if act == "deny":
            return "deny", self._policy_deny(
                call, now, v_res["error"], f"[VAULT] {v_res['error']}: {v_res['reason']}", law_id="VAULT",
                nl="Handle-isolated vault detokenization boundary", rule_reason=v_res["reason"],
                findings=v_res["findings"], outcome=out, ch=ch, extra=extra,
            )
        if act == "tainted" and dec.outcome != "deny":
            taint_info = v_res["taint"]
            if allow_taint_warrant:
                return "tainted_warrant", taint_info
            tools = taint_info.get("tools", [])
            return "deny", self._policy_deny(
                call, now, "tainted_session_outbound", f"[TAINT] tainted_session_outbound: {tools}",
                law_id="TAINT", nl="Data-driven dynamic session taint",
                rule_reason=f"session tainted by unscrubbable secret read ({', '.join(tools)})",
                outcome=out, ch=ch, extra={"taint": taint_info, **extra},
            )
        return "ok", call.model_copy(update={"args": v_res["args"]}) if act == "detokenize" else call

    def _err_pair(self, code: int | Decision, body: Any, extra: dict[str, Any]) -> tuple[str, tuple[int, dict]]:
        if isinstance(code, Decision):
            return "return", (500, {**extra})
        return "return", (code, {**(body if isinstance(body, dict) else {}), **extra})

    def _eval_with_vault(
        self, call: ToolCall, now: datetime, *, allow_taint_warrant: bool = False,
        out: str | None = None, ch: str | None = None, meta: dict | None = None,
    ) -> tuple[str, Any]:
        extra = meta or {}
        first, fdata = self._evaluate_with_rules(call, now, verified=True)
        if not isinstance(first, Decision):
            return self._err_pair(first, fdata, extra)
        dec, rules = first, fdata
        vk, vdata = self._check_vault_egress(
            call, dec, now, allow_taint_warrant=allow_taint_warrant, out=out, ch=ch, meta=extra
        )
        if vk != "ok":
            return vk, (dec, rules, vdata) if vk == "tainted_warrant" else vdata
        exec_call = vdata
        if exec_call is not call and dec.outcome != "deny":
            second, sdata = self._evaluate_with_rules(exec_call, now, verified=True)
            if not isinstance(second, Decision):
                return self._err_pair(second, sdata, extra)
            stricter = second.outcome == "escalate" and len(second.matched) >= len(dec.matched)
            if second.outcome == "deny" or dec.outcome == "allow" or stricter:
                dec, rules = second, sdata
        audit_out, err_code = _decision_deny_meta(dec)
        if err_code == "session_lease_expired":
            self._end_session(call.session_id, now.timestamp(), status="ended", reason="session_lease_expired")
        return "ok", (dec, rules, exec_call, audit_out, err_code)

    def _evaluate_locked(self, call: ToolCall, raw_warrant, now: datetime) -> tuple[str, Any]:
        kind, payload = self._eval_with_vault(call, now, allow_taint_warrant=raw_warrant is not None)
        if kind in ("return", "honeytoken_deny", "deny"):
            if kind == "deny":
                self._touch(call.session_id, now.timestamp())
            return kind, payload
        if kind == "tainted_warrant":
            ok_msg = "tainted session outbound approved by warrant {wid} {tag}"
            return self._handle_warrant(
                call, payload[0], payload[1], raw_warrant, now, ok_msg, "tainted session warrant denied", call
            )
        dec, rules, exec_call, audit_out, err_code = payload
        if dec.outcome == "allow":
            try:
                with self._atomic_tx():
                    self._commit_allow(call, rules, now)
                    self._touch(call.session_id, now.timestamp())
                    self._audit_dec(dec)
            except Exception as exc:
                return "return", self._audit_error_deny(call, now, exc)
            return "execute", (rules, now, exec_call)
        if dec.outcome == "deny":
            is_expired = err_code == "session_lease_expired"
            if not is_expired:
                self._touch(call.session_id, now.timestamp())
            self._audit_dec(dec, audit_out)
            body = _deny_body(dec, err_code, session_revoked=True) if is_expired else _deny_body(dec, err_code)
            return ("deny_cancel", (call.session_id, (403, body))) if is_expired else ("deny", (403, body))
        if raw_warrant is not None:
            return self._handle_warrant(
                call, dec, rules, raw_warrant, now, "approved by warrant {wid} {tag}", "warrant denied", exec_call
            )
        self._touch(call.session_id, now.timestamp())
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
        with self.eval_lock, self.state.tx_lock:
            now = self.now()
            try:
                self.state.verify_all(raise_on_error=True)
            except Exception as exc:
                err_code, err_body = self._audit_error_deny(call, now, exc)
                return "done", (err_code, {**err_body, **meta})
            pre = self._check_session_and_honeytokens(call, now, rev_out="escalate_denied", ch=digest, meta=meta)
            if pre is not None:
                return ("done", pre[1]) if pre[0] == "return" else ("ht", pre[1][1])
            kind, payload = self._eval_with_vault(call, now, out="escalate_denied", ch=digest, meta=meta)
            if kind in ("return", "deny", "honeytoken_deny"):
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
                status=429, adv=None,
            )
        self._audit_dec(dec, "escalate_requested", ch=digest, adv=None)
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
        kind, payload = self._recheck_approved(call, dec, esc, digest, reason, meta)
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
            self._audit_dec(dec, f"escalate_{outcome}", ch=esc["call_hash"], adv=None)
        finally:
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
        try:
            dec = self.decide(esc["call"])
            if isinstance(dec, tuple):
                err = dec[1]["error"]
            elif dec.outcome == "deny" or any(match.verdict == "deny" for match in dec.matched):
                err = "blocked_by_newer_law"
            else:
                err = None
        except BaseException:
            self._resolve(esc, "denied", f"escalation denied: enforcer_error {tag}", "enforcer_error")
            raise
        if err:
            self._resolve(esc, "denied", f"escalation denied: {err} {tag}", err)
            return 403, {"ok": False, "decision": "deny", "error": err, **meta}
        with self.state.tx_lock:
            sid = esc["call"].session_id
            try:
                rec = self.runtime.read()["sessions"].get(sid)
                blocked = session_block_info(rec, self._is_comp(sid))
            except Exception as exc:
                err_code = _tamper_error_code(exc)
                self._resolve(esc, "denied", f"escalation denied: {err_code} {tag}", err_code)
                return 403, {"ok": False, "decision": "deny", "error": err_code, **meta}
            if blocked is not None:
                err_code, reason = blocked
                self._resolve(esc, "denied", f"escalation denied: {reason} {tag}", err_code)
                return 403, {"ok": False, "decision": "deny", "error": err_code, "session_revoked": True, **meta}
            warrant = self.warrants.issue(
                esc["call"], esc["call_hash"], esc["law_ids"], esc_id, self.now().timestamp(),
                session_generation=self._session_meta(sid)[0] or 1,
            )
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

    def _record_session_upsert(self, sid: str, now_ts: float, *, mode: str, was_active: bool, min_w: float | None):
        with self.lock:
            if mode == "reset":
                self.compromised_sessions.discard(sid)
                self._session_activity.pop(sid, None)
            elif mode == "token" and not was_active and min_w is None:
                self._session_activity.pop(sid, None)
            elif mode == "grants" or (min_w is not None and (not was_active or sid not in self._session_activity)):
                touch_activity(self._session_activity, sid, now_ts, time.monotonic())

    def admin_post(self, parts: list[str], body: dict) -> tuple[int, dict]:
        return dispatch_admin_post(self, parts, body)

    def admin_get(self, parts: list[str]) -> tuple[int, dict]:
        return dispatch_admin_get(self, parts)

    def _export_tests(self) -> str:
        try:
            from enforcer.testgen import generate_pytest
        except ModuleNotFoundError:
            raise _err(501, "testgen_unavailable") from None
        return generate_pytest(self.load_laws())

    def healthz(self) -> dict:
        rep = self.state.verify_all()
        return {
            "ok": rep.all_valid, "laws_count": rep.laws_count, "laws_valid": rep.laws_valid,
            "audit_valid": rep.audit_valid, "state_valid": rep.all_valid,
            "witness_configured": rep.witness_configured, "witness_valid": rep.witness_valid,
        }


if __name__ == "__main__":
    main()
