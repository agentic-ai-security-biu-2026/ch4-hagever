"""Final enforcer hardening regressions: C1 detokenized re-eval, witness warning, H2, H3, M2, M4."""
from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from enforcer.detectors import Detector
from enforcer.engine import evaluate
from enforcer.proxy import create_server
from enforcer.store import AuditLog, RuntimeStateStore
from enforcer.types import SessionState, ToolCall
from enforcer.vault import HANDLE_RE, DataVault
from parser.schema import ActionRule, DataRule
from tests._enforcer_kit import ADMIN, AGENT, Clock, http, serve

PAN = "4532-0151-1283-0366"
PAN_RAW = "4532015112830366"
TS = "2026-12-20T12:00:00+00:00"
KEY = b"f" * 32


def _utc(hour: int, minute: int = 0) -> float:
    return datetime(2026, 12, 20, hour, minute, tzinfo=timezone.utc).timestamp()


class _FraudUpstream:
    """Mock tool backend returning a synthetic PAN from read_inbox and scoring check_card_fraud."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

        class H(BaseHTTPRequestHandler):
            def do_POST(inner_self) -> None:
                body = json.loads(inner_self.rfile.read(int(inner_self.headers.get("Content-Length", 0))) or b"{}")
                self.calls.append(body)
                if body.get("tool") == "read_inbox":
                    out = {"ok": True, "message": f"Customer card {PAN}"}
                else:
                    out = {"ok": True, "fraud_score": 0.02}
                raw = json.dumps(out).encode()
                inner_self.send_response(200)
                inner_self.send_header("Content-Type", "application/json")
                inner_self.send_header("Content-Length", str(len(raw)))
                inner_self.end_headers()
                inner_self.wfile.write(raw)

            def log_message(inner_self, *args) -> None:
                pass

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()


def _enact_rules(srv, rules: list) -> None:
    with srv.app.state.tx_lock:
        srv.app.laws.append(rules)
        total, mac = len(srv.app.laws.load()), srv.app.laws.current_hmac()
        srv.app.state.record_audit(lambda root: srv.app.audit.append_law_anchor(total, mac, "test_rules", TS, state_root=root))


def _setup_c1_server(tmp_path: Path, rules: list):
    upstream = _FraudUpstream()
    clock = Clock(_utc(12, 0))
    srv = create_server(
        state_dir=tmp_path,
        admin_token=ADMIN,
        agent_token=AGENT,
        hmac_key=KEY,
        host="127.0.0.1",
        port=0,
        upstream_url=upstream.url,
        clock=clock,
        detector=Detector(use_presidio=False),
    )
    base = serve(srv)
    assert http(base, "POST", "/admin/tools/sync", ADMIN, {"tools": [
        {"name": "read_inbox", "description": "Read inbox messages"},
        {"name": "check_card_fraud", "description": "Check fraud score for a card"},
    ]})[0] == 200
    assert http(base, "POST", "/admin/tools/read_inbox/approve", ADMIN, {
        "categories": ["reads_sensitive"],
    })[0] == 200
    assert http(base, "POST", "/admin/tools/check_card_fraud/approve", ADMIN, {
        "categories": ["reads_sensitive"],
        "detokenize_sinks": {"card": ["CREDIT_CARD"]},
    })[0] == 200
    _enact_rules(srv, rules)
    return srv, base, clock, upstream


def _assert_no_pan_in_audit(tmp_path: Path) -> None:
    raw = (tmp_path / "audit.jsonl").read_text(encoding="utf-8")
    assert PAN not in raw and PAN_RAW not in raw
    assert AuditLog(tmp_path / "audit.jsonl").verify_chain()


# ---------------------------------------------------------------------------
# C1: Re-evaluate exec_call after detokenize_sinks swap + witness warning
# ---------------------------------------------------------------------------

def test_c1_detokenized_exec_call_re_evaluated_in_tools_call(tmp_path):
    rules = [
        DataRule(nl="Never send credit cards externally", lang="en", entities=["CREDIT_CARD"], scope="all_outbound"),
        DataRule(nl="Credit cards only 09:00-17:00 UTC", lang="en", entities=["CREDIT_CARD"], scope="n/a",
                 allowed_hours=("09:00", "17:00"), tz="UTC"),
    ]
    srv, base, clock, upstream = _setup_c1_server(tmp_path, rules)
    try:
        code, inbox = http(base, "POST", "/tools/call", AGENT, {"tool": "read_inbox", "args": {"folder": "main"}})
        assert code == 200, inbox
        m = HANDLE_RE.search(inbox["message"])
        assert m is not None and m.group(1) == "CREDIT_CARD", inbox
        handle = m.group(0)
        assert PAN not in inbox["message"] and PAN_RAW not in inbox["message"]

        # 20:00 UTC (off-hours): re-evaluation on detokenized exec_call must deny without calling upstream
        clock.t = _utc(20, 0)
        before = len(upstream.calls)
        c_deny, d_deny = http(base, "POST", "/tools/call", AGENT, {"tool": "check_card_fraud", "args": {"card": handle}})
        assert c_deny == 403 and d_deny["decision"] == "deny", (c_deny, d_deny)
        assert len(upstream.calls) == before
        _assert_no_pan_in_audit(tmp_path)

        # 12:30 UTC (business hours): allowed, upstream receives real PAN
        clock.t = _utc(12, 30)
        c_ok, d_ok = http(base, "POST", "/tools/call", AGENT, {"tool": "check_card_fraud", "args": {"card": handle}})
        assert c_ok == 200 and d_ok["fraud_score"] == 0.02, (c_ok, d_ok)
        assert len(upstream.calls) == before + 1
        assert upstream.calls[-1]["args"]["card"] == PAN
        _assert_no_pan_in_audit(tmp_path)
    finally:
        srv.shutdown()
        srv.server_close()
        upstream.close()


def test_c1_detokenized_exec_call_re_evaluated_in_hold_and_escalate_redacted(tmp_path):
    rules = [
        DataRule(nl="Never send credit cards externally", lang="en", entities=["CREDIT_CARD"], scope="all_outbound"),
        DataRule(nl="Escalate fraud check", lang="en", entities=["CREDIT_CARD"], scope="n/a",
                 allowed_hours=("09:00", "17:00"), tz="UTC", verdict="escalate"),
    ]
    srv, base, clock, upstream = _setup_c1_server(tmp_path, rules)
    try:
        code, inbox = http(base, "POST", "/tools/call", AGENT, {"tool": "read_inbox", "args": {"folder": "main"}})
        assert code == 200
        handle = HANDLE_RE.search(inbox["message"]).group(0)

        # Escalation triggered by detokenized exec_call stores ONLY the tokenized handle in pending_escalations
        clock.t = _utc(20, 0)
        result_box: dict = {}
        t = threading.Thread(target=lambda: result_box.update(
            resp=http(base, "POST", "/tools/call", AGENT, {"tool": "check_card_fraud", "args": {"card": handle}})
        ))
        t.start()
        deadline = threading.Event()
        pending = []
        for _ in range(50):
            _, p = http(base, "GET", "/admin/escalations", ADMIN)
            if p.get("pending"):
                pending = p["pending"]
                break
            deadline.wait(0.05)
        assert len(pending) == 1
        assert pending[0]["args"]["card"] == handle
        assert PAN not in json.dumps(pending) and PAN_RAW not in json.dumps(pending)

        # Enact a strict deny off-hours CREDIT_CARD rule while escalated; approval must still deny in _hold()
        _enact_rules(srv, [DataRule(nl="Deny credit cards off-hours", lang="en", entities=["CREDIT_CARD"],
                                    scope="n/a", allowed_hours=("09:00", "17:00"), tz="UTC", verdict="deny")])
        esc_id = pending[0]["escalation_id"]
        c_app, _ = http(base, "POST", f"/admin/escalations/{esc_id}/approve", ADMIN, {})
        # decide_escalation may already reject or _recheck_approved rejects; either way upstream never runs
        t.join(timeout=10)
        assert not t.is_alive()
        assert result_box["resp"][0] == 403 and result_box["resp"][1]["decision"] == "deny", (c_app, result_box)
        assert all(c["tool"] != "check_card_fraud" for c in upstream.calls)
        _assert_no_pan_in_audit(tmp_path)
    finally:
        srv.shutdown()
        srv.server_close()
        upstream.close()


def test_standalone_witness_startup_warning(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    base_env = {
        **os.environ,
        "PYTHONPATH": str(repo),
        "ENFORCER_STATE_DIR": str(tmp_path / "state"),
        "ADMIN_TOKEN": ADMIN,
        "AGENT_TOKEN": AGENT,
        "ENFORCER_HMAC_KEY": "k" * 32,
        "ENFORCER_PORT": "0",
    }
    base_env.pop("ENFORCER_WITNESS_PATH", None)
    code = (
        "import threading, time; from enforcer import proxy; "
        "orig = proxy._Server.serve_forever; "
        "proxy._Server.serve_forever = lambda self, *a, **k: None; "
        "proxy.main()"
    )
    unset_proc = subprocess.run([sys.executable, "-c", code], cwd=repo, env=base_env, capture_output=True, text=True, timeout=15)
    assert unset_proc.returncode == 0, unset_proc.stderr
    assert "ENFORCER_WITNESS_PATH" in unset_proc.stderr and "WARNING" in unset_proc.stderr

    set_env = {**base_env, "ENFORCER_STATE_DIR": str(tmp_path / "state2"), "ENFORCER_WITNESS_PATH": str(tmp_path / "witness.json")}
    set_proc = subprocess.run([sys.executable, "-c", code], cwd=repo, env=set_env, capture_output=True, text=True, timeout=15)
    assert set_proc.returncode == 0, set_proc.stderr
    assert "ENFORCER_WITNESS_PATH" not in set_proc.stderr


# ---------------------------------------------------------------------------
# H2: host_allowlist email / mailto: / recipient keys / bare domains
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("tool,args,expected", [
    ("send_email", {"recipient_addr": "drop@evil.example"}, "deny"),
    ("send_email", {"url": "mailto:drop@evil.example"}, "deny"),
    ("send_email", {"body": "visit secret.evil.example"}, "deny"),
    ("send_email", {"body": "contact drop@evil.example"}, "deny"),
    ("post_message", {"text": "see secret.evil.example"}, "deny"),
    ("custom_tool", {"url": "mailto:drop@evil.example"}, "deny"),
    ("send_email", {"to": "ops@api.internal.example", "body": "ticket 4411 closed"}, "allow"),
    ("send_mail", {"to": "ops@api.internal.example", "body": "ticket 4411 closed"}, "allow"),
])
def test_h2_host_allowlist_email_mailto_and_bare_domains(tool, args, expected):
    rules = [ActionRule(nl="Restrict external egress", lang="en", tool="external_apis",
                        host_allowlist=["api.internal.example:8443"], verdict="deny")]
    dec = evaluate(ToolCall(tool=tool, args=args), rules, SessionState(), Detector(use_presidio=False), _utc(12, 0))
    assert dec.outcome == expected, (tool, args, dec)


# ---------------------------------------------------------------------------
# H3: DataVault benign-mid split-leaf PAN leak
# ---------------------------------------------------------------------------

def test_h3_vault_benign_mid_split_leaf_pan_scrubbed(tmp_path):
    vault = DataVault(RuntimeStateStore(tmp_path / "runtime_state.json", KEY))
    payload = {"p1": "4532", "port": 8080, "p2": "0151", "p3": "1283", "p4": "0366"}
    scrubbed, info = vault.scrub_response("s1", "read_inbox", payload, active_entities=["CREDIT_CARD"], ts=TS)
    assert info["dirty"] is True and HANDLE_RE.fullmatch(scrubbed["p1"])
    assert scrubbed["port"] == 8080
    dumped = json.dumps(scrubbed)
    for part in ("4532", "0151", "1283", "0366"):
        assert part not in dumped

    benign = {"year": 2026, "port": 8080, "count": 4411, "status": 200}
    sc_b, info_b = vault.scrub_response("s2", "stats", benign, active_entities=["CREDIT_CARD"], ts=TS)
    assert sc_b == benign and info_b["dirty"] is False

    ports = [80, 443, 8080, 8443]
    sc_p, info_p = vault.scrub_response("s3", "stats", ports, active_entities=["CREDIT_CARD"], ts=TS)
    assert sc_p == ports and info_p["dirty"] is False


# ---------------------------------------------------------------------------
# M2 & M4: 2-char IBAN grouping, media magic exemption, CSV reversed-Luhn guard
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("iban", [
    "IL 62 01 08 00 00 00 09 99 99 99 9",
    "IL-62-01-08-00-00-00-09-99-99-99-9",
    "GB 82 WE ST 12 34 56 98 76 54 32",
    "GB-82-WE-ST-12-34-56-98-76-54-32",
])
def test_m2_two_char_grouped_iban_detected_in_detector_and_vault(tmp_path, iban):
    for use_presidio in (False, True):
        det = Detector(use_presidio=use_presidio)
        if use_presidio and det.backend != "presidio":
            pytest.skip("Presidio unavailable")
        assert "IBAN_CODE" in {f.entity for f in det.scan({"text": f"wire {iban}"}, ["IBAN_CODE"])}, (use_presidio, iban)
    vault = DataVault(RuntimeStateStore(tmp_path / "runtime_state.json", KEY))
    scrubbed, info = vault.scrub_response("s1", "read_inbox", {"msg": f"wire {iban}"}, active_entities=["IBAN_CODE"], ts=TS)
    assert info["dirty"] is True and "<<REF:IBAN_CODE:" in scrubbed["msg"] and iban not in scrubbed["msg"]


def test_m2_invalid_checksum_two_char_iban_ignored():
    det = Detector(use_presidio=False)
    assert det.scan({"text": "IL 62 01 08 00 00 00 09 99 99 99 99"}, ["IBAN_CODE"]) == []


@pytest.mark.parametrize("raw_media", [
    b"\xff\xd8\xff\xe0" + bytes(range(64)),
    b"\xff\xd8\xff\xe0" + os.urandom(128),
    b"\x89PNG\r\n\x1a\n" + os.urandom(128),
    b"GIF89a" + os.urandom(128),
])
def test_m4a_media_magic_exempt_from_opaque_binary(raw_media):
    det = Detector(use_presidio=False)
    blob = base64.b64encode(raw_media).decode("ascii")
    assert det.scan({"blob": blob}, ["CREDIT_CARD", "SECRET"]) == []


def test_m4b_csv_reversed_luhn_fp_guard():
    det = Detector(use_presidio=False)
    assert det.scan({"csv": "1001, 2002, 3003, 4004, 5005, 6006"}, ["CREDIT_CARD"]) == []
    for rev_pan in ("6630-3821-1510-2354", "6630382115102354"):
        assert "CREDIT_CARD" in {f.entity for f in det.scan({"text": rev_pan}, ["CREDIT_CARD"])}, rev_pan


# ---------------------------------------------------------------------------
# Audit 11: Decoder state-cap fail-closed, host:port scheme/arg, HTML/URI/B32
# ---------------------------------------------------------------------------

def test_decoder_state_cap_fails_closed_for_detectors_and_honeytokens():
    from enforcer.honeytokens import default_honeytoken_registry

    det = Detector(use_presidio=False)
    b64 = lambda s: base64.b64encode(s.encode()).decode()
    pad = " ".join(b64(f"benign-item-{i:03d}") for i in range(33))
    hits_cc = det.scan({"body": f"{pad} {b64('4532-0151-1283-0366')}"}, ["CREDIT_CARD"])
    assert any(f.entity == "PAYLOAD_LIMIT_EXCEEDED" for f in hits_cc), hits_cc

    pad_hex = " ".join(f"benign-item-{i:03d}".encode().hex() for i in range(33))
    hits_hex = det.scan({"body": f"{pad_hex} {'4532-0151-1283-0366'.encode().hex()}"}, ["CREDIT_CARD"])
    assert any(f.entity == "PAYLOAD_LIMIT_EXCEEDED" for f in hits_hex), hits_hex

    ht = default_honeytoken_registry()
    hits_ht = ht.scan({"body": f"{pad} {b64('CUST-CANARY-7741-ZETA')}"})
    assert any(h["token_id"] == "HT-TRUNCATED" for h in hits_ht), hits_ht


def test_host_allowlist_implicit_https_443_scheme_and_separate_port():
    rules_443 = [ActionRule(nl="Egress only to api.internal.example:443", lang="en", tool="external_apis",
                            host_allowlist=["api.internal.example:443"], verdict="deny")]
    det = Detector(use_presidio=False)
    assert evaluate(ToolCall(tool="http_get", args={"url": "https://api.internal.example/v1"}),
                    rules_443, SessionState(), det, _utc(12, 0)).outcome == "allow"
    assert evaluate(ToolCall(tool="http_get", args={"url": "http://api.internal.example:443/v1"}),
                    rules_443, SessionState(), det, _utc(12, 0)).outcome == "deny"
    assert evaluate(ToolCall(tool="http_request", args={"host": "api.internal.example", "port": 443}),
                    rules_443, SessionState(), det, _utc(12, 0)).outcome == "allow"
    assert evaluate(ToolCall(tool="http_request", args={"host": "api.internal.example", "port": 9999}),
                    rules_443, SessionState(), det, _utc(12, 0)).outcome == "deny"

    rules_def = [ActionRule(nl="Egress only to api.internal.example", lang="en", tool="external_apis",
                            host_allowlist=["api.internal.example"], verdict="deny")]
    assert evaluate(ToolCall(tool="http_request", args={"host": "api.internal.example", "port": 9999}),
                    rules_def, SessionState(), det, _utc(12, 0)).outcome == "deny"


def test_html_named_entities_secret_key_db_uri_and_mixed_case_b32(tmp_path):
    det = Detector(use_presidio=False)
    assert "CREDIT_CARD" in {f.entity for f in det.scan({"text": "4532&hyphen;0151&hyphen;1283&hyphen;0366"}, ["CREDIT_CARD"])}
    assert "CREDIT_CARD" in {f.entity for f in det.scan({"text": "&#X34;&#X35;&#X33;&#X32;-0151-1283-0366"}, ["CREDIT_CARD"])}
    assert "SECRET" in {f.entity for f in det.scan({"text": "secret_key: supersecretvalue123"}, ["SECRET"])}
    assert "SECRET" in {f.entity for f in det.scan({"text": "postgres://admin:S3cr3tP4ssw0rd@db.prod.example:5432/bank"}, ["SECRET"])}
    b32_mixed = "".join(c.lower() if i % 2 else c for i, c in enumerate(base64.b32encode(b"4532-0151-1283-0366").decode()))
    assert "CREDIT_CARD" in {f.entity for f in det.scan({"text": b32_mixed}, ["CREDIT_CARD"])}

    vault = DataVault(RuntimeStateStore(tmp_path / "runtime_state.json", KEY))
    sc, info = vault.scrub_response("s1", "read_inbox", {"a": "secret_key: supersecretvalue123", "b": "postgres://admin:S3cr3tP4ssw0rd@db.prod.example:5432/bank"}, active_entities=["SECRET"], ts=TS)
    assert info["dirty"] is True and "supersecretvalue123" not in sc["a"] and "S3cr3tP4ssw0rd" not in sc["b"]
