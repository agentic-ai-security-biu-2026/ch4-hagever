"""HTTP transport, request guards, serialization, and admin route dispatch for the Police Proxy."""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import sys
import unicodedata
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from pydantic import ValidationError

from enforcer.honeytokens import HoneytokenRegistry, _build_token
from enforcer.mcp_plugin import _OPENER, handle_jsonrpc
from enforcer.registry import DroppedSuggestedCategoriesError, resolve_tool
from enforcer.store import TamperError
from enforcer.types import Decision, RuleMatch, SessionState, ToolCall
from enforcer.warrants import MAX_WARRANT_TTL_S
from parser import infer
from parser.export_openshell import to_openshell_yaml

MAX_BODY = 1 << 20
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_DEV_DEFAULT_SECRETS = {
    "ADMIN_TOKEN": "admin-dev",
    "AGENT_TOKEN": "agent-dev",
    "ENFORCER_HMAC_KEY": "hmac-dev",
}
_TAMPER_ERROR_NEEDLES = (
    ("registry", "registry_tampered"),
    ("honeytoken", "honeytokens_tampered"),
    ("audit_wiped", "audit_wiped"),
    ("witness", "audit_wiped"),
    ("runtime", "state_tampered"),
    ("state root", "state_tampered"),
)


class HttpError(Exception):
    """Structured HTTP error carrying a status code and JSON body."""

    def __init__(self, code: int, body: dict[str, Any]) -> None:
        self.code = code
        self.body = body


def _dump(obj: Any) -> dict[str, Any]:
    return obj.model_dump(mode="json")


def _hash_token(token: bytes) -> str:
    return hashlib.sha256(token).hexdigest()


def _tag(law_ids: list[str]) -> str:
    return f"[{', '.join(law_ids)}]"


def _err(code: int, error: str, *, ok: bool | None = None, **extra: Any) -> HttpError:
    body: dict[str, Any] = {"error": error, **extra}
    if ok is not None:
        body = {"ok": ok, **body}
    return HttpError(code, body)


def _check_non_loopback_dev_tokens(host: str, env: dict[str, str] | os._Environ[str]) -> None:
    normalized_host = host.strip().strip("[]").lower()
    if normalized_host in _LOOPBACK_HOSTS or env.get("ENFORCER_ALLOW_DEV_TOKENS") == "1":
        return
    weak = [key for key, default in _DEV_DEFAULT_SECRETS.items() if env.get(key, "") == default]
    if weak:
        raise SystemExit(
            f"Refusing non-loopback bind {host!r} with default dev secret(s): {', '.join(weak)}. "
            "Set strong values or ENFORCER_ALLOW_DEV_TOKENS=1."
        )


def _deny_body(dec: Decision, error: str | None = None, **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {"ok": False, "decision": "deny"}
    if error:
        payload["error"] = error
    payload.update(_dump(dec))
    payload.update(extra)
    return payload


def _warrant_fields(final: Decision, call_digest: str, warrant: Any) -> dict[str, Any]:
    return {
        **_dump(final),
        "decision": "allow",
        "call_hash": call_digest,
        "warrant_id": warrant.warrant_id,
        "warrant": _dump(warrant),
    }


def _ht_match(nl: str, token_ids: list[str], findings: Any) -> RuleMatch:
    return RuleMatch(
        law_id="HONEYTOKEN",
        rule_type="data",
        verdict="deny",
        nl=nl,
        reason=f"honeytoken tripped: {', '.join(token_ids)}",
        findings=list(findings),
    )


def args_display(call: ToolCall) -> str:
    rendered = ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in call.args.items())
    return f"{call.tool}({rendered})"


def _require_sid(raw: str) -> str:
    sid = unquote(raw)
    has_bad = any(
        ord(ch) < 32
        or ord(ch) == 127
        or ch == "/"
        or unicodedata.category(ch) in {"Cc", "Cf", "Zl", "Zp"}
        for ch in sid
    )
    if not sid.strip() or sid != sid.strip() or len(sid) > 128 or has_bad:
        raise _err(400, "invalid_session_id")
    return sid


def _tamper_error_code(exc: Exception) -> str:
    if not isinstance(exc, TamperError):
        return "enforcer_error"
    msg = str(exc).lower()
    for needle, code in _TAMPER_ERROR_NEEDLES:
        if needle in msg:
            return code
    return "laws_tampered"


def call_hash(call: ToolCall) -> str:
    """SHA-256 of the exact call: an approval never covers other args, another session, or another channel."""
    body = {
        "tool": call.tool,
        "args": call.args,
        "channel": call.channel,
        "target_agent": call.target_agent,
        "session_id": call.session_id,
    }
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()


def _is_active_session(rec: dict[str, Any] | None) -> bool:
    return bool(rec) and rec.get("status", "active") == "active" and rec.get("ended_at") is None


def forward_upstream_http(upstream_url: str, upstream_token: str, call: ToolCall) -> tuple[int, dict[str, Any]]:
    """Forward an allowed tool call to an HTTP upstream server."""
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {upstream_token}",
    }
    payload = json.dumps({"tool": call.tool, "args": call.args}).encode()
    req = urllib.request.Request(f"{upstream_url}/tools/call", method="POST", data=payload, headers=headers)
    try:
        with _OPENER.open(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as exc:
        return exc.code, {"ok": False, "error": "upstream_error", "status": exc.code}
    except (urllib.error.URLError, OSError, ValueError):
        return 502, {"ok": False, "error": "upstream_unreachable"}


def _is_optional_bool(value: Any) -> bool:
    return value is None or isinstance(value, bool)


def _is_optional_str_list(value: Any) -> bool:
    return value is None or (isinstance(value, list) and all(isinstance(item, str) for item in value))


def _is_list(value: Any) -> bool:
    return isinstance(value, list)


def _is_optional_dict(value: Any) -> bool:
    return value is None or isinstance(value, dict)


def _validate_approve_tool_body(body: dict[str, Any]) -> None:
    """Validate request payload fields for POST /admin/tools/<name>/approve."""
    flags_err = "fs_write and unscrubbable_secret must be booleans"
    checks = (
        ("categories", _is_list, "categories must be a list", None),
        ("data_classes", _is_optional_str_list, "data_classes must be a list of strings", None),
        ("fs_write", _is_optional_bool, "invalid_tool_flags", flags_err),
        ("unscrubbable_secret", _is_optional_bool, "invalid_tool_flags", flags_err),
        ("detokenize_sinks", _is_optional_dict, "invalid_detokenize_sinks", "detokenize_sinks must be an object"),
    )
    for key, predicate, err_code, detail in checks:
        if not predicate(body.get(key)):
            extra = {"detail": detail} if detail else {}
            raise _err(400, err_code, **extra)


def _post_compile_law(app: Any, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    from enforcer.proxy import MAX_DRAFTS

    res, route = infer.parse_hybrid(str(body.get("text", "")).strip().removeprefix("/law "))
    resolutions: dict[str, Any] = {}
    extra_clars: list[str] = []
    try:
        rules = res.rules if app.registry.has_tools() else ()
        for rule in rules:
            tool_name = getattr(rule, "tool", None)
            if not tool_name:
                continue
            tres = resolve_tool(tool_name, app.registry)
            resolutions[tool_name] = tres
            if tres.get("matched") in ("fuzzy", "embedding", "ambiguous") and tres.get("resolved") != tool_name:
                cands = tres.get("candidates") or ([tres["resolved"]] if tres.get("resolved") else [])
                extra_clars.append(
                    f"Synced registry has similar tool(s) {cands} instead of `{tool_name}`; "
                    f"confirm to keep `{tool_name}` or re-enter using the registered tool name."
                )
        if extra_clars:
            res = res.model_copy(update={"clarifications": list(res.clarifications) + extra_clars})
    except TamperError:
        pass
    with app.lock:
        while len(app.drafts) >= MAX_DRAFTS:
            app.drafts.pop(next(iter(app.drafts)))
        draft_id = secrets.token_hex(8)
        app.drafts[draft_id] = res
    out: dict[str, Any] = {"draft_id": draft_id, "route": route, "result": _dump(res)}
    if resolutions:
        out["tool_resolutions"] = resolutions
    return 200, out


def _post_confirm_law(app: Any, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    raw_secret = body.get("secret_value")
    if raw_secret is not None:
        try:
            if not isinstance(raw_secret, str):
                raise ValueError("secret_value must be a string")
            _build_token("HT-SECRET-CHECK", "bound_secret", raw_secret)
        except ValueError as exc:
            raise _err(400, "invalid_secret_value", detail=str(exc)) from None
    with app.lock:
        draft_id = str(body.get("draft_id"))
        res = app.drafts.get(draft_id)
        if res is None:
            raise _err(404, "unknown_draft")
        if res.rejected:
            raise _err(400, "rejected", rejected=_dump(res.rejected))
        needs_confirm = bool(res.low_confidence or res.clarifications)
        if needs_confirm and body.get("override_low_confidence") is not True:
            raise _err(409, "clarifications_required", clarifications=res.clarifications)
        skipped = len(res.clarifications) if needs_confirm else 0
        app.drafts.pop(draft_id)
    with app._admin_tx():
        added = app.laws.append(res.rules)
        ts = app._ts()
        total = len(app.laws.load())
        mac = app.laws.current_hmac()
        extra_r = f" override_low_confidence=true skipped_clarifications={skipped}" if needs_confirm else ""
        reason = f"enacted {','.join(rule.id for rule in added)}{extra_r}"

        def _write_anchor(state_root: str) -> Any:
            return app.audit.append_law_anchor(total, mac, reason, ts, state_root=state_root)

        app.state.record_audit(_write_anchor)
        bound = None
        if raw_secret is not None:
            bound = app.honeytokens.register(f"HT-SECRET-{added[0].id}", "bound_secret", raw_secret)
            app._audit_admin(
                "honeytoken_planted", "__admin__", f"bound secret for {added[0].id} token={bound['token_id']}", ts
            )
    out: dict[str, Any] = {"ok": True, "added": [_dump(rule) for rule in added], "total": total}
    if bound is not None:
        out["bound_secret"] = bound
    return 200, out


def _post_approve_tool(app: Any, name: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    from enforcer.proxy import HIGH_RISK_CATEGORIES

    ack = body.get("acknowledge_dropped_categories") is True
    ts = app.now().isoformat()
    with app._admin_tx():
        try:
            prot = {c for rule in app.laws.load() for c in getattr(rule, "categories", ())} | HIGH_RISK_CATEGORIES
            rec = app.registry.approve(
                name,
                [str(cat) for cat in body["categories"]],
                ts,
                data_classes=body.get("data_classes"),
                fs_write=body.get("fs_write"),
                unscrubbable_secret=body.get("unscrubbable_secret"),
                detokenize_sinks=body.get("detokenize_sinks"),
                protected_categories=prot,
                acknowledge_dropped_categories=ack,
            )
        except KeyError:
            raise _err(404, "unknown_tool") from None
        except DroppedSuggestedCategoriesError as exc:
            hint = "Pass acknowledge_dropped_categories=true to confirm omitting suggested risk categories."
            raise _err(
                409,
                "dropped_suggested_categories",
                ok=False,
                tool=exc.tool,
                suggested_categories=exc.suggested_categories,
                dropped_categories=exc.dropped_categories,
                hint=hint,
            ) from None
        except ValueError as exc:
            raise _err(400, "invalid_categories", detail=str(exc)) from None
        dropped = [cat for cat in rec.suggested_categories if cat not in rec.categories]
        suffix = ""
        if dropped:
            ack_note = " acknowledge_dropped_categories=true" if ack else ""
            suffix = f" dropped_categories={dropped}{ack_note}"
        app._audit_tool(
            "tool_approved",
            app.sanitize_tool_label(rec.name),
            f"approved with categories={list(rec.categories)}{suffix}",
            ts,
            len(app.registry.load()),
            app.registry.current_hmac(),
        )
    return 200, {"ok": True, "tool": _dump(rec)}


def _upsert_session(
    app: Any, sid: str, now_ts: float, *, mode: str, body: dict[str, Any] | None = None
) -> dict[str, Any]:
    from enforcer.proxy import (
        _GRANT_KEYS, _default_grants, _grants_from_dict, _max_wall,
        _min_session_revoke_window, _session_rec, _strip_session_entries,
    )

    with app._admin_tx():
        min_w = _min_session_revoke_window(app.laws.load())
        state = app.runtime.load()
        payload = body or {}
        if mode == "reset":
            _strip_session_entries(state, sid, full_reset=True)
        prev = state["sessions"].get(sid) or {}
        was_active = _is_active_session(state["sessions"].get(sid))
        is_comp = app._is_comp(sid)
        if mode in ("grants", "token") and (is_comp or (prev and not was_active)):
            code_s = "session_compromised" if (is_comp or prev.get("status") == "compromised") else "session_ended"
            raise _err(409, code_s, ok=False)
        if mode == "grants":
            step_up: dict[str, Any] = {}
            if "step_up_auth" in payload:
                step_up["last_step_up_ts"] = now_ts if payload["step_up_auth"] is True else None
            cur_state = SessionState(session_id=sid, **_grants_from_dict(prev.get("grants")))
            updates = {k: v for k, v in payload.items() if k != "step_up_auth"} | step_up
            session = SessionState.model_validate(cur_state.model_dump() | updates)
            rec = dict(prev) if prev else _session_rec(now_ts)
            rec["grants"] = _grants_from_dict({k: getattr(session, k) for k in _GRANT_KEYS})
            rec["last_active_wall"] = _max_wall(rec.get("last_active_wall"), now_ts)
            if min_w is not None:
                rec["lease_until_ts"] = float(now_ts + min_w)
            audit_outcome = "admin_session_update"
            audit_msg = f"admin updated session fields={','.join(sorted(payload)) or 'none'}"
            resp = _dump(session)
        else:
            tok = secrets.token_urlsafe(32) if mode == "token" else None
            if tok is not None:
                kept = {h: s_id for h, s_id in state["session_token_hashes"].items() if s_id != sid}
                state["session_token_hashes"] = {**kept, _hash_token(tok.encode()): sid}
            keep_state = mode == "token" and was_active
            gen0 = int(prev.get("generation", 1 if mode == "reset" else 0))
            rev_gen0 = int(prev.get("revoked_generation", 0) or 0)
            rec = _session_rec(
                now_ts,
                generation=gen0 + 1,
                revoked_before_ts=float(prev.get("revoked_before_ts", 0.0) or 0.0),
                revoked_generation=max(rev_gen0, gen0) if mode == "reset" else rev_gen0,
                lease_until_ts=(now_ts + min_w) if min_w is not None else None,
                grants=_grants_from_dict(prev.get("grants")) if keep_state else _default_grants(),
                last_active_wall=prev.get("last_active_wall") if keep_state else None,
            )
            if mode == "reset":
                audit_outcome, audit_msg = "admin_session_reset", "admin reset session"
                resp = {"ok": True, "session_id": sid, "reset": True}
            else:
                audit_outcome, audit_msg = "admin_session_token", "admin issued session token"
                resp = {"session_id": sid, "token": tok}
        state["sessions"][sid] = rec
        app.runtime.save(state)
        if mode == "reset":
            app.vault.clear_session(sid)
        app._record_session_upsert(sid, now_ts, mode=mode, was_active=was_active, min_w=min_w)
        app._audit_admin(audit_outcome, sid, audit_msg)
        return resp


def _post_session(app: Any, parts: list[str], body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Dispatch POST /admin/sessions/<sid>[/<action>] routes."""
    from enforcer.proxy import SESSION_FIELDS

    raw_sid = parts[1]
    action = parts[2] if len(parts) == 3 else None
    now_ts = app.now().timestamp()
    if action == "end":
        return app.end_session(raw_sid, reason="admin ended session")
    if action == "revoke":
        sid = _require_sid(raw_sid)
        with app._admin_tx():
            app._end_session(
                sid,
                now_ts,
                status="revoked",
                reason="admin revoked session",
                audit_outcome="admin_session_revoke",
            )
        app.cancel_escalations("session_revoked", sid)
        return 200, {"ok": True, "session_id": sid, "revoked": True}
    if action in ("reset", "token"):
        sid = _require_sid(raw_sid)
        out = _upsert_session(app, sid, now_ts, mode=action)
        if action == "reset":
            app.cancel_escalations("session_reset", sid)
        return 200, out
    if action == "untaint":
        sid = _require_sid(raw_sid)
        with app._admin_tx(lock_eval=True):
            was_tainted = app.vault.is_tainted(sid)
            app.vault.untaint(sid)
            app._audit_admin("admin_session_update", sid, "admin untainted session")
        return 200, {"ok": True, "session_id": sid, "tainted": False, "cleared": was_tainted}
    if len(parts) != 2:
        raise _err(404, "not_found")
    extra_fields = set(body) - SESSION_FIELDS
    if extra_fields:
        raise _err(400, "unknown_fields", fields=sorted(extra_fields))
    return 200, _upsert_session(app, _require_sid(raw_sid), now_ts, mode="grants", body=body)


def _post_tools_route(app: Any, action: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    if action == "resolve":
        try:
            app.load_registry()
            rep = app.state.verify_all()
            resolved = resolve_tool(str(body.get("span") or ""), app.registry)
            return 200, {**resolved, "state_valid": rep.all_valid}
        except TamperError:
            raise _err(403, "registry_tampered", ok=False) from None
        except ValueError as exc:
            raise _err(400, "invalid_tool", detail=str(exc)) from None
    with app._admin_tx():
        try:
            tools = body.get("tools")
            if not isinstance(tools, list):
                raise _err(400, "tools must be a list")
            return 200, {"ok": True, **app.sync_tools(tools)}
        except TamperError as exc:
            raise _err(403, _tamper_error_code(exc), ok=False) from None
        except ValueError as exc:
            raise _err(400, "invalid_tool", detail=str(exc)) from None


def _post_warrant(app: Any, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    with app._admin_tx():
        raw_sid = body.get("session_id", "default")
        if not isinstance(raw_sid, str):
            raise _err(400, "invalid_session_id")
        sid = _require_sid(raw_sid)
        call = ToolCall.model_validate(
            {
                "tool": body.get("tool", ""),
                "args": body.get("args", {}),
                "channel": body.get("channel", "tool"),
                "target_agent": body.get("target_agent"),
                "session_id": sid,
            }
        )
        rec = app.runtime.read()["sessions"].get(sid)
        if app._is_comp(sid) or (rec and rec.get("status") in ("revoked", "compromised")):
            raise _err(409, "session_revoked", ok=False)
        if rec is not None and not _is_active_session(rec):
            raise _err(409, "session_ended", ok=False)
        digest = call_hash(call)
        ts = app.now()
        try:
            ttl = float(body.get("ttl_s", MAX_WARRANT_TTL_S))
            gen = app._session_meta(sid)[0] or 1
            esc_id = str(body.get("escalation_id") or f"warrant-{secrets.token_hex(6)}")
            law_ids = [str(item) for item in (body.get("law_ids") or [])]
            warrant = app.warrants.issue(
                call, digest, law_ids, esc_id, ts.timestamp(), ttl_s=ttl, session_generation=gen
            )
        except (ValueError, TypeError) as exc:
            raise _err(400, "invalid_warrant_request", detail=str(exc)) from None
        app._audit_admin(
            "warrant_issued",
            sid,
            f"admin issued warrant ttl_s={ttl:g}",
            ts.isoformat(),
            adv=None,
            tool=app.sanitize_tool_label(call.tool),
            warrant_id=warrant.warrant_id,
            call_hash=digest,
        )
        return 200, {"ok": True, "warrant": _dump(warrant)}


def _post_honeytokens(app: Any, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    with app._admin_tx():
        try:
            if "tokens" in body:
                raw_tokens = body.get("tokens")
                if not isinstance(raw_tokens, list) or not raw_tokens:
                    raise ValueError("tokens must be a non-empty list")
                added = app.honeytokens.register_many(raw_tokens)
            else:
                token_id = str(body.get("token_id", ""))
                category = str(body.get("category", ""))
                value = str(body.get("value", ""))
                added = [app.honeytokens.register(token_id, category, value)]
        except ValueError as exc:
            raise _err(400, "invalid_honeytoken", detail=str(exc)) from None
        planted_ids = ",".join(item["token_id"] for item in added)
        app._audit_admin("honeytoken_planted", "__admin__", f"planted honeytokens={planted_ids}")
        return 200, {"ok": True, "added": added, "total": len(app.honeytokens.list_metadata())}


def dispatch_admin_post(app: Any, parts: list[str], body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Dispatch POST /admin/* routes to Enforcer operations."""
    if parts == ["laws", "compile"]:
        return _post_compile_law(app, body)
    if parts == ["laws", "confirm"]:
        return _post_confirm_law(app, body)
    if parts and parts[0] == "sessions":
        return _post_session(app, parts, body)
    if len(parts) == 3 and parts[0] == "tools" and parts[2] == "approve":
        _validate_approve_tool_body(body)
        return _post_approve_tool(app, parts[1], body)
    if parts == ["tools", "sync"] or parts == ["tools", "resolve"]:
        return _post_tools_route(app, parts[1], body)
    if len(parts) == 3 and parts[0] == "escalations" and parts[2] in ("approve", "deny", "decide"):
        choice = body.get("decision") if parts[2] == "decide" else parts[2]
        if choice not in ("approve", "deny"):
            raise _err(400, "decision must be 'approve' or 'deny'")
        return app.decide_escalation(parts[1], choice == "approve", body.get("expected_call_hash"))
    if parts == ["warrants"]:
        return _post_warrant(app, body)
    if parts == ["honeytokens"]:
        return _post_honeytokens(app, body)
    raise _err(404, "not_found")


def _load_honeytoken_meta(app: Any) -> list[dict[str, Any]]:
    if app.state.honeytokens_deleted:
        raise TamperError("deleted")
    return app.honeytokens.list_metadata()


def dispatch_admin_get(app: Any, parts: list[str]) -> tuple[int, dict[str, Any]]:
    """Dispatch read-only GET /admin/* routes with uniform global state_valid."""
    key = tuple(parts)
    if key == ("escalations",):
        pending = app.pending_escalations()
        rep = app.state.verify_all()
        return 200, {"state_valid": rep.all_valid, "pending": pending}
    if key == ("audit",):
        try:
            entries = [_dump(entry) for entry in app.audit.entries()]
        except TamperError:
            entries = []
        rep = app.state.verify_all()
        return 200, {
            "valid": rep.audit_valid and rep.witness_valid,
            "witness_valid": rep.witness_valid,
            "state_valid": rep.all_valid,
            "entries": entries,
        }

    def _load_laws() -> list[dict[str, Any]]:
        return [_dump(rule) for rule in app.load_laws()]

    def _load_openshell() -> str:
        return to_openshell_yaml(app.load_laws())

    def _load_tools() -> dict[str, dict[str, Any]]:
        return {name: _dump(tool) for name, tool in sorted(app.load_registry().items())}

    def _load_honeytokens() -> list[dict[str, Any]]:
        return _load_honeytoken_meta(app)

    routes: dict[tuple[str, ...], tuple[str, Any, Any]] = {
        ("laws",): ("rules", [], _load_laws),
        ("laws", "openshell"): ("yaml", "", _load_openshell),
        ("laws", "export-tests"): ("pytest_code", "", app._export_tests),
        ("tools",): ("tools", {}, _load_tools),
        ("honeytokens",): ("tokens", [], _load_honeytokens),
        ("taint",): ("sessions", {}, app.vault.all_tainted),
    }
    spec = routes.get(key)
    if spec is None:
        raise _err(404, "not_found")
    field, empty_value, loader = spec
    extra: dict[str, Any] = {}
    if key == ("honeytokens",):
        with app.lock:
            extra["compromised_sessions"] = sorted(app.compromised_sessions)
    try:
        data = loader()
        valid = True
    except TamperError:
        data = empty_value
        valid = False
    rep = app.state.verify_all()
    return 200, {"valid": valid, "state_valid": rep.all_valid, field: data, **extra}


class Handler(BaseHTTPRequestHandler):
    """Fail-closed HTTP request handler for the Police Proxy."""

    server: ThreadingHTTPServer

    def log_message(self, *args: object) -> None:
        return

    def do_GET(self) -> None:
        self._handle("GET")

    def do_POST(self) -> None:
        self._handle("POST")

    def _send(self, code: int, obj: dict[str, Any]) -> None:
        raw = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _body(self) -> dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            raise _err(400, "bad_length") from None
        if not 0 <= length <= MAX_BODY:
            raise _err(413, "too_large")
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except (json.JSONDecodeError, UnicodeDecodeError):
            body = None
        if isinstance(body, dict):
            return body
        raise _err(400, "bad_json")

    def _route(self, method: str) -> tuple[int, dict[str, Any]]:
        app = self.server.app
        path = urlsplit(self.path).path
        if method == "GET" and path == "/healthz":
            health = app.healthz()
            return (200 if health["ok"] else 503), health
        role, bound = app.auth(self.headers.get("Authorization", ""))
        if path in ("/session/end", "/tools/call", "/mcp") and method == "POST":
            if role != "agent" or bound is None:
                raise _err(401, "unauthorized")
            if path == "/session/end":
                body = self._body()
                if "session_id" in body and body["session_id"] != bound:
                    raise _err(403, "session_mismatch")
                return app.end_session(bound, reason="agent ended session")
            if path == "/tools/call":
                return app.tools_call(self._body(), bound_session=bound)
            rpc_resp = handle_jsonrpc(self._body(), app, bound_session=bound)
            return (202, {}) if rpc_resp is None else (200, rpc_resp)
        if path.startswith("/admin/"):
            if role != "admin":
                err_code = 401 if role is None else 403
                err_msg = "unauthorized" if role is None else "forbidden"
                raise _err(err_code, err_msg)
            parts = path.removeprefix("/admin/").strip("/").split("/")
            if method == "POST":
                return app.admin_post(parts, self._body())
            return app.admin_get(parts)
        raise _err(404, "not_found")

    def _handle(self, method: str) -> None:
        try:
            code, payload = self._route(method)
            self._send(code, payload)
        except HttpError as exc:
            self._send(exc.code, exc.body)
        except ValidationError as exc:
            detail = json.loads(exc.json(include_input=False, include_url=False))
            self._send(400, {"error": "invalid", "detail": detail})
        except Exception:
            self._send(500, {"error": "internal"})


class _Server(ThreadingHTTPServer):
    request_queue_size = 64
    daemon_threads = True

    def server_close(self) -> None:
        try:
            if hasattr(self, "app"):
                self.app.close()
        finally:
            super().server_close()


def create_server(
    state_dir,
    admin_token,
    agent_token,
    hmac_key,
    host="127.0.0.1",
    port=0,
    upstream_url="",
    upstream_token="",
    clock=None,
    detector=None,
    escalation_timeout_s: float | None = None,
    honeytokens: HoneytokenRegistry | None = None,
    upstream_mcp_cmd: str = "",
    upstream_mcp_url: str = "",
    witness_path: str | Path | None = None,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer backed by Enforcer."""
    from enforcer.proxy import Enforcer

    srv = _Server((host, port), Handler)
    key = hmac_key.encode() if isinstance(hmac_key, str) else hmac_key
    srv.app = Enforcer(
        state_dir,
        admin_token,
        agent_token,
        key,
        upstream_url,
        upstream_token,
        clock,
        detector,
        escalation_timeout_s,
        honeytokens=honeytokens,
        upstream_mcp_cmd=upstream_mcp_cmd,
        upstream_mcp_url=upstream_mcp_url,
        witness_path=witness_path,
    )
    return srv


def run(srv: ThreadingHTTPServer) -> None:
    """Serve requests until interrupted, always closing the server cleanly."""
    try:
        srv.serve_forever()
    finally:
        srv.server_close()


def main() -> None:
    env = os.environ
    host = env.get("ENFORCER_HOST", "127.0.0.1")
    _check_non_loopback_dev_tokens(host, env)
    srv = create_server(
        env.get("ENFORCER_STATE_DIR", "enforcer_state"),
        env.get("ADMIN_TOKEN", ""),
        env.get("AGENT_TOKEN", ""),
        env.get("ENFORCER_HMAC_KEY", ""),
        host,
        int(env.get("ENFORCER_PORT", "8095")),
        env.get("UPSTREAM_URL", ""),
        env.get("UPSTREAM_TOKEN", ""),
        upstream_mcp_cmd=env.get("UPSTREAM_MCP_CMD", ""),
        upstream_mcp_url=env.get("UPSTREAM_MCP_URL", ""),
        witness_path=env.get("ENFORCER_WITNESS_PATH") or None,
    )
    if srv.app.state.witness is None:
        print(
            "WARNING: ENFORCER_WITNESS_PATH is unset; standalone runs cannot detect full state-directory wipes.",
            file=sys.stderr,
            flush=True,
        )
    print(f"enforcer on http://{host}:{srv.server_address[1]}", flush=True)
    run(srv)
