"""HTTP transport, request guards, serialization, and admin route dispatch for the Police Proxy."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import secrets
import sys
import threading
import unicodedata
import urllib.error
import urllib.request
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, NamedTuple
from urllib.parse import unquote, urlsplit

from pydantic import ValidationError

from enforcer.budgets import _SAFE_KEY_RE
from enforcer.detectors import Detector, _clean_text, decode_layers, has_secret_value
from enforcer.engine import InvalidArgumentError, build_preview, canonicalize_args
from enforcer.honeytokens import HoneytokenRegistry, _build_token
from enforcer.mcp_plugin import _OPENER, handle_jsonrpc
from enforcer.registry import DroppedSuggestedCategoriesError, LawBindingRequiredError, resolve_tool
from enforcer.session_ops import SESSION_FIELDS, session_revoke_window
from enforcer.store import LegacyStateError, TamperError
from enforcer.types import Decision, Receipt, ReceiptClause, RuleMatch, ToolCall
from enforcer.warrants import MAX_WARRANT_TTL_S
from parser import infer
from parser.export_openshell import to_openshell_yaml
from parser.lang_packs import PackTamperError
from parser.schema import ParseResult

MAX_BODY = 1 << 20
DEFAULT_HTTP_TIMEOUT_S = 15.0
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_WILDCARD_HOSTS = frozenset({"", "0.0.0.0", "::"})
_SID_PII_ENTITIES = ("CREDIT_CARD", "IL_ID", "IBAN_CODE", "EMAIL_ADDRESS", "PHONE_NUMBER")
_HONEYTOKEN_MIN_LEN_RE = re.compile(r"^honeytoken (?:normalized )?value must be at least \d+ characters$")
_SAFE_VALUE_ERRORS = frozenset({
    "data_classes must be a list of strings",
    "detokenize_sinks must be an object mapping arg keys to entity lists",
    "detokenize_sinks keys must be non-empty strings",
    "fs_write must be a boolean",
    "unscrubbable_secret must be a boolean",
    "detokenize_sinks forbidden on dangerous or fs_write tool",
    "arg_roles must be an object mapping argument names to roles",
    "arg_roles keys must be non-empty strings",
    "law_binding must be an object mapping law tool names to 'same' or 'different'",
    "law_binding keys must be non-empty strings",
    "each tool descriptor must have a non-empty string 'name'",
    "invalid honeytoken token_id",
    "invalid honeytoken category",
    "each honeytoken must be an object with token_id, category, value",
    "warrant ttl_s must be a finite number",
    "law_ids must be a list of strings",
    "tokens must be a non-empty list",
    "secret_value must be a string",
})
_DEV_DEFAULT_SECRETS = {"ADMIN_TOKEN": "admin-dev", "AGENT_TOKEN": "agent-dev", "ENFORCER_HMAC_KEY": "hmac-dev"}
_SID_DETECTOR_LOCK = threading.Lock()
_SID_DETECTOR: Detector | None = None


class HttpError(Exception):
    """Structured HTTP error carrying a status code and JSON body."""

    def __init__(self, code: int, body: dict[str, Any]) -> None:
        super().__init__(code, body)
        self.code = code
        self.body = body


def _dump(obj: Any) -> dict[str, Any]:
    return obj.model_dump(mode="json")


def _hash_token(token: bytes) -> str:
    return hashlib.sha256(token).hexdigest()


def _tag(law_ids: list[str]) -> str:
    return f"[{', '.join(law_ids)}]"


def _err(code: int, error: str, *, ok: bool | None = None, **extra: Any) -> HttpError:
    return HttpError(code, {**({} if ok is None else {"ok": ok}), "error": error, **extra})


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
    return {"ok": False, "decision": "deny", **({"error": error} if error else {}), **_dump(dec), **extra}


def _warrant_fields(final: Decision, call_digest: str, warrant: Any) -> dict[str, Any]:
    return {
        **_dump(final), "decision": "allow", "call_hash": call_digest,
        "warrant_id": warrant.warrant_id, "warrant": _dump(warrant),
    }


def _ht_match(nl: str, token_ids: list[str], findings: Any) -> RuleMatch:
    reason = f"honeytoken tripped: {', '.join(token_ids)}"
    return RuleMatch(
        law_id="HONEYTOKEN", rule_type="data", verdict="deny", nl=nl, reason=reason, findings=list(findings)
    )


def args_display(call: ToolCall) -> str:
    rendered = ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in call.args.items())
    return f"{call.tool}({rendered})"


def _get_sid_detector() -> Detector:
    global _SID_DETECTOR
    if _SID_DETECTOR is None:
        with _SID_DETECTOR_LOCK:
            if _SID_DETECTOR is None:
                _SID_DETECTOR = Detector(use_ner=False)
    return _SID_DETECTOR


def _has_sensitive_identifier(text: str) -> bool:
    if _get_sid_detector().scan({"id": text}, entities=list(_SID_PII_ENTITIES)):
        return True
    cleaned = _clean_text(text)
    if has_secret_value(cleaned):
        return True
    return any(has_secret_value(dec) for dec, _ in decode_layers(cleaned))


def mask_text(text: str, is_sensitive: Callable[[str], bool] = _has_sensitive_identifier) -> str:
    """Hide each word that looks like personal data or a secret. The rest stays readable for the audit trail."""
    if not is_sensitive(text):
        return text
    masked = re.sub(r"\S+", lambda word: "[REDACTED]" if is_sensitive(word[0]) else word[0], text)
    return "[REDACTED]" if is_sensitive(masked) else masked


class Draft(NamedTuple):
    """A compiled law text that waits for the administrator to confirm it."""

    result: ParseResult
    source: str
    route: str
    preview: list[dict[str, str]] = []


def build_receipt(
    draft: Draft, law_ids: list[str], overridden: bool, mask: Callable[[str], str],
    law_bindings: list[dict[str, str]] | None = None,
) -> Receipt:
    """Record what the administrator signed: the text, the laws it became, preview, bindings, and how it was compiled."""
    result, source, route, preview = draft
    parts = [(clause.text, clause.rules) for clause in getattr(result, "clauses", None) or ()]
    meta = {} if route.startswith("rule_based") else infer._model_meta()
    return Receipt(
        source=mask(source), readback=mask(result.readback), route=route, overridden=overridden,
        clauses=[
            ReceiptClause(text=mask(text), rule_ids=[law_ids[index] for index in indexes])
            for text, indexes in parts or [(source, range(len(law_ids)))]
        ],
        model=meta.get("core_sha256") or meta.get("model_sha256"),
        questions=[mask(question) for question in result.clarifications],
        preview=list(preview),
        law_bindings=list(law_bindings or ()),
    )


def _safe_field_label(key: Any) -> str:
    plain = isinstance(key, str) and _SAFE_KEY_RE.fullmatch(key) and sum(ch.isdigit() for ch in key) < 6
    return key if plain and not _has_sensitive_identifier(key) else "<redacted_field>"


def _safe_error_detail(exc: ValueError, fallback: str) -> str:
    msg = str(exc)
    if msg in _SAFE_VALUE_ERRORS or _HONEYTOKEN_MIN_LEN_RE.fullmatch(msg):
        return msg
    return fallback


def _http_timeout_s(*candidates: Any) -> float:
    """Return the first usable number of seconds, or the default."""
    for raw in candidates:
        try:
            seconds = float(raw)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(seconds) and seconds > 0:
            return seconds
    return DEFAULT_HTTP_TIMEOUT_S


def _allowed_hosts(bind_host: str, env: dict[str, str] | os._Environ[str]) -> frozenset[str]:
    norm = bind_host.strip().strip("[]").lower()
    allowed = set(_LOOPBACK_HOSTS) if norm in _LOOPBACK_HOSTS or norm in _WILDCARD_HOSTS else {norm}
    if norm and norm not in _WILDCARD_HOSTS:
        allowed.add(norm)
    extra = {item.strip().strip("[]").lower() for item in env.get("ENFORCER_ALLOWED_HOSTS", "").split(",")}
    return frozenset(allowed | (extra - {""}))


def _parse_host_header(raw: str) -> str | None:
    value = raw.strip()
    if not value or any(ch.isspace() or ch in "/\\@" or ord(ch) < 32 or ord(ch) == 127 for ch in value):
        return None
    port_str: str | None = None
    if value.startswith("["):
        end = value.find("]")
        if end <= 1:
            return None
        host = value[1:end].lower()
        rest = value[end + 1:]
        if rest:
            if not rest.startswith(":"):
                return None
            port_str = rest[1:]
    else:
        if value.count(":") > 1:
            return None
        if ":" in value:
            host, port_str = value.rsplit(":", 1)
            host = host.lower()
        else:
            host = value.lower()
    if not host:
        return None
    if port_str is not None:
        if not port_str or not port_str.isascii() or not port_str.isdigit():
            return None
        if not 1 <= int(port_str) <= 65535:
            return None
    return host


def _reject_json_constant(_value: str) -> Any:
    raise ValueError("non-standard JSON constant")


def _require_sid(raw: str) -> str:
    sid = unquote(raw)
    has_bad = any(ch == "/" or unicodedata.category(ch) in {"Cc", "Cf", "Zl", "Zp"} for ch in sid)
    if not sid.strip() or sid != sid.strip() or len(sid) > 128 or has_bad or _has_sensitive_identifier(sid):
        raise _err(400, "invalid_session_id")
    return sid


def error_code(exc: Exception) -> str:
    return "state_tampered" if isinstance(exc, TamperError) else "enforcer_error"


def call_hash(call: ToolCall) -> str:
    """SHA-256 of the exact call: an approval never covers other args, another session, or another channel."""
    body = {key: getattr(call, key) for key in ("tool", "args", "channel", "target_agent", "session_id")}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()


def forward_upstream_http(upstream_url: str, upstream_token: str, call: ToolCall) -> tuple[int, dict[str, Any]]:
    """Forward an allowed tool call to an HTTP upstream server."""
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {upstream_token}"}
    payload = json.dumps({"tool": call.tool, "args": call.args}).encode()
    req = urllib.request.Request(f"{upstream_url}/tools/call", method="POST", data=payload, headers=headers)
    try:
        with _OPENER.open(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as exc:
        return exc.code, {"ok": False, "error": "upstream_error", "status": exc.code}
    except (urllib.error.URLError, OSError, ValueError):
        return 502, {"ok": False, "error": "upstream_unreachable"}


def _validate_approve_tool_body(body: dict[str, Any]) -> None:
    """Validate request payload fields for POST /admin/tools/<name>/approve."""
    flags_err = "fs_write and unscrubbable_secret must be booleans"
    if not isinstance(body.get("categories"), list):
        raise _err(400, "categories must be a list")
    dc = body.get("data_classes")
    if dc is not None and not (isinstance(dc, list) and all(isinstance(item, str) for item in dc)):
        raise _err(400, "data_classes must be a list of strings")
    for flag in ("fs_write", "unscrubbable_secret"):
        val = body.get(flag)
        if val is not None and not isinstance(val, bool):
            raise _err(400, "invalid_tool_flags", detail=flags_err)
    sinks = body.get("detokenize_sinks")
    if sinks is not None and not isinstance(sinks, dict):
        raise _err(400, "invalid_detokenize_sinks", detail="detokenize_sinks must be an object")
    roles = body.get("arg_roles")
    if roles is not None and not isinstance(roles, dict):
        raise _err(400, "invalid_arg_roles", detail="arg_roles must be an object")
    binding = body.get("law_binding")
    if binding is not None and not isinstance(binding, dict):
        raise _err(400, "invalid_law_binding", detail="law_binding must be an object")


def _post_compile_law(app: Any, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    from enforcer.proxy import MAX_DRAFTS

    source = str(body.get("text", "")).strip().removeprefix("/law ")
    try:
        res, route = infer.parse_hybrid(source)
    except PackTamperError:
        raise _err(403, "model_tampered", ok=False, detail="model checkpoint integrity check failed") from None
    resolutions: dict[str, Any] = {}
    extra_clars: list[str] = []
    try:
        rules = (res.rules or ()) if app.load_registry() else ()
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
    preview: list[dict[str, str]] = []
    try:
        if res.rules:
            with app.state.transaction():
                preview = build_preview(list(res.rules), app.registry, app.detector, app.now())
    except TamperError:
        preview = []
    with app.lock:
        while len(app.drafts) >= MAX_DRAFTS:
            app.drafts.pop(next(iter(app.drafts)))
        draft_id = secrets.token_hex(8)
        app.drafts[draft_id] = Draft(res, source, route, preview)
    out: dict[str, Any] = {"draft_id": draft_id, "route": route, "result": _dump(res), "preview": preview}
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
            raise _err(400, "invalid_secret_value", detail=_safe_error_detail(exc, "invalid secret value")) from None
    with app.lock:
        draft_id = str(body.get("draft_id"))
        draft = app.drafts.get(draft_id)
        if draft is None:
            raise _err(404, "unknown_draft")
        res = draft.result
        if res.rejected:
            raise _err(400, "rejected", rejected=_dump(res.rejected))
        needs_confirm = bool(res.low_confidence or res.clarifications)
        if needs_confirm and body.get("override_low_confidence") is not True:
            raise _err(409, "clarifications_required", clarifications=res.clarifications)
        skipped = len(res.clarifications) if needs_confirm else 0
    with app.admin_change():
        with app.lock:
            if draft_id not in app.drafts:  # another request confirmed it while this one waited
                raise _err(404, "unknown_draft")
        added, bound = app.laws.append(res.rules), None
        if raw_secret is not None and added:
            bound = app.honeytokens.register(f"HT-SECRET-{added[0].id}", "bound_secret", raw_secret)
        law_tools = [getattr(rule, "tool", None) for rule in added if getattr(rule, "tool", None)]
        law_bindings = app.registry.bind_law_tools(law_tools, app._ts())
        extra_r = f" override_low_confidence=true skipped_clarifications={skipped}" if needs_confirm else ""
        law_ids = [rule.id for rule in added]
        receipt = build_receipt(draft, law_ids, needs_confirm, app.mask, law_bindings=law_bindings)
        app.log_admin("law_change", f"enacted {','.join(law_ids)}{extra_r}", receipt=receipt)
        total = len(app.laws.load())
        with app.lock:
            app.drafts.pop(draft_id, None)
        if bound is not None:
            app.log_admin("honeytoken_planted", f"bound secret for {added[0].id} token={bound['token_id']}")
    out: dict[str, Any] = {"ok": True, "added": [_dump(rule) for rule in added], "total": total}
    if bound is not None:
        out["bound_secret"] = bound
    return 200, out


def _post_approve_tool(app: Any, name: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    from enforcer.proxy import HIGH_RISK_CATEGORIES

    ack = body.get("acknowledge_dropped_categories") is True
    ts = app.now().isoformat()
    with app.admin_change():
        try:
            active_laws = app.laws.load()
            prot = {c for rule in active_laws for c in getattr(rule, "categories", ())} | HIGH_RISK_CATEGORIES
            law_tools = [getattr(rule, "tool", None) for rule in active_laws if getattr(rule, "tool", None)]
            rec = app.registry.approve(
                name, [str(cat) for cat in body["categories"]], ts,
                data_classes=body.get("data_classes"), fs_write=body.get("fs_write"),
                unscrubbable_secret=body.get("unscrubbable_secret"), detokenize_sinks=body.get("detokenize_sinks"),
                arg_roles=body.get("arg_roles"), law_binding=body.get("law_binding"),
                enacted_law_tools=law_tools, protected_categories=prot, acknowledge_dropped_categories=ack,
            )
        except KeyError:
            raise _err(404, "unknown_tool") from None
        except LawBindingRequiredError as exc:
            hint = 'Pass "law_binding": {<law_tool>: "same" | "different"} to declare whether this tool is governed.'
            raise _err(
                409, "law_binding_required", ok=False, tool=app.sanitize_tool_label(exc.tool),
                candidates=exc.candidates, hint=hint,
            ) from None
        except DroppedSuggestedCategoriesError as exc:
            hint = "Pass acknowledge_dropped_categories=true to confirm omitting suggested risk categories."
            raise _err(
                409, "dropped_suggested_categories", ok=False, tool=app.sanitize_tool_label(exc.tool),
                suggested_categories=exc.suggested_categories, dropped_categories=exc.dropped_categories, hint=hint,
            ) from None
        except ValueError as exc:
            detail = _safe_error_detail(exc, "invalid categories or tool approval parameters")
            raise _err(400, "invalid_categories", detail=detail) from None
        dropped = [cat for cat in rec.suggested_categories if cat not in rec.categories]
        ack_note = " acknowledge_dropped_categories=true" if ack else ""
        suffix = f" dropped_categories={dropped}{ack_note}" if dropped else ""
        app.log_admin(
            "tool_approved", f"approved with categories={list(rec.categories)}{suffix}",
            tool=app.sanitize_tool_label(rec.name),
        )
    return 200, {"ok": True, "tool": _dump(rec)}


def _post_session(app: Any, parts: list[str], body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Dispatch POST /admin/sessions/<sid>[/<action>] routes."""
    action = parts[2] if len(parts) == 3 else None
    if action == "end":
        return app.end_session(parts[1], reason="admin ended session")
    if action == "revoke":
        return app.end_session(
            parts[1], reason="admin revoked session", status="revoked", outcome="admin_session_revoke"
        )
    if action == "reset":
        return _reset_session(app, _require_sid(parts[1]))
    if action == "token":
        return _issue_session_token(app, _require_sid(parts[1]))
    if action == "untaint":
        sid = _require_sid(parts[1])
        with app.admin_change():
            was_tainted = app.vault.is_tainted(sid)
            app.vault.untaint(sid)
            app.log_admin("admin_session_update", "admin untainted session", sid=sid)
        return 200, {"ok": True, "session_id": sid, "tainted": False, "cleared": was_tainted}
    if len(parts) != 2:
        raise _err(404, "not_found")
    return _grant_session(app, parts[1], body)


def _grant_session(app: Any, raw_sid: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    extra_fields = set(body) - SESSION_FIELDS
    if extra_fields:
        raise _err(400, "unknown_fields", fields=sorted(_safe_field_label(k) for k in extra_fields))
    sid, now_ts = _require_sid(raw_sid), app.now().timestamp()
    with app.admin_change():
        session = app.sessions.grant(sid, body, now_ts, session_revoke_window(app.laws.load()))
        fields = ",".join(sorted(body)) or "none"
        app.log_admin("admin_session_update", f"admin updated session fields={fields}", sid=sid)
    app.sessions.touch(sid, now_ts)
    return 200, session


def _reset_session(app: Any, sid: str) -> tuple[int, dict[str, Any]]:
    with app.admin_change():
        app.sessions.reset(sid, app.now().timestamp(), session_revoke_window(app.laws.load()))
        app.vault.drop_handles(sid)
        app.log_admin("admin_session_reset", "admin reset session", sid=sid)
    app.vault.forget(sid)
    app.sessions.forget(sid)
    app.cancel_escalations("session_reset", sid)
    return 200, {"ok": True, "session_id": sid, "reset": True}


def _issue_session_token(app: Any, sid: str) -> tuple[int, dict[str, Any]]:
    token, now_ts = secrets.token_urlsafe(32), app.now().timestamp()
    with app.admin_change():
        window = session_revoke_window(app.laws.load())
        app.sessions.issue_token(sid, _hash_token(token.encode()), now_ts, window)
        app.log_admin("admin_session_token", "admin issued session token", sid=sid)
    if window is not None:
        app.sessions.touch(sid, now_ts)
    return 200, {"session_id": sid, "token": token}


def _post_tools_route(app: Any, action: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    with app.admin_change():
        try:
            if action == "resolve":
                return 200, {**resolve_tool(str(body.get("span") or ""), app.registry), "state_valid": True}
            tools = body.get("tools")
            if not isinstance(tools, list):
                raise _err(400, "tools must be a list")
            return 200, {"ok": True, **app.sync_tools(tools)}
        except ValueError as exc:
            raise _err(400, "invalid_tool", detail=_safe_error_detail(exc, "invalid tool descriptor")) from None


def _post_warrant(app: Any, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    with app.admin_change():
        raw_sid = body.get("session_id", "default")
        if not isinstance(raw_sid, str):
            raise _err(400, "invalid_session_id")
        sid = _require_sid(raw_sid)
        call = ToolCall.model_validate({
            "tool": body.get("tool", ""), "args": body.get("args", {}),
            "channel": body.get("channel", "tool"), "target_agent": body.get("target_agent"), "session_id": sid,
        })
        try:
            call = call.model_copy(update={"args": canonicalize_args(call.args)})
        except InvalidArgumentError as exc:
            raise _err(400, "invalid_warrant_request", detail=str(exc)) from None
        blocked = app.sessions.blocked(sid)
        if blocked is not None:
            raise _err(409, blocked[0], ok=False)
        digest = call_hash(call)
        ts = app.now()
        try:
            ttl = body.get("ttl_s", MAX_WARRANT_TTL_S)
            if isinstance(ttl, bool) or not isinstance(ttl, (int, float)) or not math.isfinite(ttl):
                raise ValueError("warrant ttl_s must be a finite number")
            gen = app.sessions.generation(sid) or 1
            esc_id = str(body.get("escalation_id") or f"warrant-{secrets.token_hex(6)}")
            law_ids = [] if body.get("law_ids") is None else body["law_ids"]
            if not isinstance(law_ids, list) or not all(isinstance(item, str) for item in law_ids):
                raise ValueError("law_ids must be a list of strings")
            warrant = app.warrants.issue(
                call, digest, law_ids, esc_id, ts.timestamp(), ttl_s=float(ttl), session_generation=gen
            )
        except (ValueError, TypeError, OverflowError) as exc:
            detail = _safe_error_detail(exc, "invalid warrant parameters") if isinstance(exc, ValueError) else (
                "invalid warrant parameters"
            )
            raise _err(400, "invalid_warrant_request", detail=detail) from None
        app.log_admin(
            "warrant_issued", f"admin issued warrant ttl_s={ttl:g}", sid=sid,
            tool=app.sanitize_tool_label(call.tool), warrant_id=warrant.warrant_id, call_hash=digest,
        )
        return 200, {"ok": True, "warrant": _dump(warrant)}


def _post_honeytokens(app: Any, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    with app.admin_change():
        try:
            if "tokens" in body:
                raw_tokens = body.get("tokens")
                if not isinstance(raw_tokens, list) or not raw_tokens:
                    raise ValueError("tokens must be a non-empty list")
                added = app.honeytokens.register_many(raw_tokens)
            else:
                fields = (str(body.get(key, "")) for key in ("token_id", "category", "value"))
                added = [app.honeytokens.register(*fields)]
        except ValueError as exc:
            detail = _safe_error_detail(exc, "invalid honeytoken parameters")
            raise _err(400, "invalid_honeytoken", detail=detail) from None
        planted_ids = ",".join(
            "<redacted_token_id>" if _has_sensitive_identifier(item["token_id"]) else item["token_id"]
            for item in added
        )
        app.log_admin("honeytoken_planted", f"planted honeytokens={planted_ids}")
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


def _export_tests(app: Any) -> str:
    try:
        from enforcer.testgen import generate_pytest
    except ModuleNotFoundError:
        raise _err(501, "testgen_unavailable") from None
    return generate_pytest(app.load_laws())


# route -> (response field, value when the state cannot be trusted, reader)
_ADMIN_READS: dict[tuple[str, ...], tuple[str, Any, Callable[[Any], Any]]] = {
    ("laws",): ("rules", [], lambda app: [_dump(rule) for rule in app.laws.load()]),
    ("laws", "openshell"): ("yaml", "", lambda app: to_openshell_yaml(app.laws.load())),
    ("laws", "export-tests"): ("pytest_code", "", _export_tests),
    ("tools",): ("tools", {}, lambda app: {name: _dump(tool) for name, tool in sorted(app.registry.load().items())}),
    ("honeytokens",): ("tokens", [], lambda app: app.honeytokens.list_metadata()),
    ("taint",): ("sessions", {}, lambda app: app.vault.all_tainted()),
    ("audit",): ("entries", [], lambda app: [_dump(entry) for entry in app.state.entries()]),
    ("escalations",): ("pending", [], lambda app: app.pending_escalations()),
}


def dispatch_admin_get(app: Any, parts: list[str]) -> tuple[int, dict[str, Any]]:
    """Dispatch read-only GET /admin/* routes. State that fails verification is reported, never shown."""
    if tuple(parts) not in _ADMIN_READS:
        raise _err(404, "not_found")
    field, data, read = _ADMIN_READS[tuple(parts)]
    compromised: list[str] = []
    try:
        with app.state.transaction():
            data, compromised, valid = read(app), app.sessions.compromised(), True
    except TamperError:
        valid = False
    out = {"valid": valid, "state_valid": valid, field: data}
    if parts == ["audit"]:
        out["witness_valid"] = valid
    if parts == ["honeytokens"]:
        out["compromised_sessions"] = compromised
    return 200, out


class Handler(BaseHTTPRequestHandler):
    """Fail-closed HTTP request handler for the Police Proxy."""

    server: _Server
    timeout = DEFAULT_HTTP_TIMEOUT_S

    def setup(self) -> None:
        self.timeout = getattr(self.server, "request_timeout_s", DEFAULT_HTTP_TIMEOUT_S)
        super().setup()

    def log_message(self, *args: object) -> None:
        return

    def do_GET(self) -> None:
        self._handle("GET")

    def do_POST(self) -> None:
        self._handle("POST")

    def _send(self, code: int, obj: dict[str, Any]) -> None:
        raw = json.dumps(obj).encode()
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        except OSError:
            self.close_connection = True

    def _check_transport_headers(self) -> None:
        if self.headers.get_all("Transfer-Encoding"):
            self.close_connection = True
            raise _err(400, "unsupported_transfer_encoding")
        origins = self.headers.get_all("Origin") or []
        if len(origins) > 1 or any(val.strip() for val in origins):
            raise _err(403, "forbidden_origin")
        hosts = self.headers.get_all("Host") or []
        if len(hosts) > 1:
            raise _err(403, "invalid_host")
        if not hosts:
            if self.request_version == "HTTP/1.1":
                raise _err(403, "invalid_host")
            return
        parsed_host = _parse_host_header(hosts[0])
        allowed = getattr(self.server, "allowed_hosts", _LOOPBACK_HOSTS)
        if parsed_host is None or parsed_host not in allowed:
            raise _err(403, "invalid_host")

    def _body(self) -> dict[str, Any]:
        raw_lengths = [value.strip() for value in self.headers.get_all("Content-Length") or ["0"]]
        if len(raw_lengths) > 1 or not raw_lengths[0].isascii() or not raw_lengths[0].isdigit():
            self.close_connection = True
            raise _err(400, "bad_length")
        length = int(raw_lengths[0])
        if length > MAX_BODY:
            self.close_connection = True
            raise _err(413, "too_large")
        try:
            raw = self.rfile.read(length) if length else b""
        except TimeoutError:
            self.close_connection = True
            raise _err(408, "request_timeout") from None
        if len(raw) != length:
            self.close_connection = True
            raise _err(400, "bad_json")
        try:
            body = json.loads(raw or b"{}", parse_constant=_reject_json_constant)
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError, RecursionError):
            body = None
        if isinstance(body, dict):
            return body
        raise _err(400, "bad_json")

    def _route(self, method: str) -> tuple[int, dict[str, Any]]:
        self._check_transport_headers()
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
                raise _err(401, "unauthorized") if role is None else _err(403, "forbidden")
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
        except TamperError:
            self._send(403, {"ok": False, "decision": "deny", "error": "state_tampered"})
        except TimeoutError:
            self.close_connection = True
            self._send(408, {"error": "request_timeout"})
        except ValidationError as exc:
            detail = json.loads(exc.json(include_input=False, include_url=False))
            self._send(400, {"error": "invalid", "detail": detail})
        except Exception:
            self._send(500, {"error": "internal"})


class _Server(ThreadingHTTPServer):
    request_queue_size = 64
    daemon_threads = True
    allowed_hosts: frozenset[str] = _LOOPBACK_HOSTS
    request_timeout_s: float = DEFAULT_HTTP_TIMEOUT_S
    app: Any

    def server_close(self) -> None:
        try:
            if hasattr(self, "app"):
                self.app.close()
        finally:
            super().server_close()


def create_server(
    state_dir, admin_token, agent_token, hmac_key, host="127.0.0.1", port=0, upstream_url="", upstream_token="",
    clock=None, detector=None, escalation_timeout_s: float | None = None,
    honeytokens: HoneytokenRegistry | None = None, upstream_mcp_cmd: str = "", upstream_mcp_url: str = "",
    witness_path: str | Path | None = None, http_timeout_s: float | None = None,
    allowed_hosts: frozenset[str] | None = None,
) -> _Server:
    """Create a configured ThreadingHTTPServer backed by Enforcer."""
    from enforcer.proxy import Enforcer

    key = hmac_key.encode() if isinstance(hmac_key, str) else hmac_key
    app = Enforcer(
        state_dir, admin_token, agent_token, key, upstream_url, upstream_token, clock, detector,
        escalation_timeout_s, honeytokens=honeytokens, upstream_mcp_cmd=upstream_mcp_cmd,
        upstream_mcp_url=upstream_mcp_url, witness_path=witness_path,
    )
    srv = _Server((host, port), Handler)
    srv.app = app
    srv.request_timeout_s = _http_timeout_s(http_timeout_s, os.environ.get("ENFORCER_HTTP_TIMEOUT_S"))
    srv.allowed_hosts = allowed_hosts if allowed_hosts is not None else _allowed_hosts(host, os.environ)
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
    try:
        srv = create_server(
            env.get("ENFORCER_STATE_DIR", "enforcer_state"), env.get("ADMIN_TOKEN", ""), env.get("AGENT_TOKEN", ""),
            env.get("ENFORCER_HMAC_KEY", ""), host, int(env.get("ENFORCER_PORT", "8095")),
            env.get("UPSTREAM_URL", ""), env.get("UPSTREAM_TOKEN", ""),
            upstream_mcp_cmd=env.get("UPSTREAM_MCP_CMD", ""), upstream_mcp_url=env.get("UPSTREAM_MCP_URL", ""),
        )
    except LegacyStateError as exc:
        raise SystemExit(str(exc)) from None
    if not srv.app.state.has_external_witness:
        print(
            "WARNING: ENFORCER_WITNESS_PATH is unset; standalone runs cannot detect full state-directory wipes.",
            file=sys.stderr, flush=True,
        )
    print(f"enforcer on http://{host}:{srv.server_address[1]}", flush=True)
    run(srv)
