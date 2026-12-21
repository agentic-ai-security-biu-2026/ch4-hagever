"""Invariant tests for PII/secret redaction, budget clock-rollback, tamper error mapping, and HTTP hardening."""
from __future__ import annotations

import base64
import json
import socket
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from enforcer.budgets import BudgetLedger, _check_currency, extract_amount
from enforcer.detectors import Detector
from enforcer.honeytokens import HoneytokenRegistry
from enforcer.http_server import (
    _allowed_hosts,
    _parse_host_header,
    _require_sid,
    _tamper_error_code,
    create_server,
)
from enforcer.store import TamperError
from enforcer.types import ToolCall
from parser.schema import ActionRule, Budget, DataRule
from tests._enforcer_kit import ADMIN, AGENT, CARD, IL_ID, Clock, Upstream, http, serve

KEY = b"w" * 32
SECRET_TOK = "sk-live-abcdef1234567890"
EMAIL = "victim@bank.example"
IBAN = "IL620108000000099999999"
PHONE = "+972-50-123-4567"
JLM = ZoneInfo("Asia/Jerusalem")


def _spawn(
    state_dir: Path,
    clock: Clock | None = None,
    *,
    http_timeout_s: float | None = None,
    allowed_hosts: frozenset[str] | None = None,
    witness_path: Path | None = None,
):
    up = Upstream()
    srv = create_server(
        state_dir,
        ADMIN,
        AGENT,
        KEY,
        upstream_url=up.url,
        upstream_token="u",
        clock=clock or Clock(datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc).timestamp()),
        detector=Detector(use_ner=False),
        witness_path=witness_path,
        http_timeout_s=http_timeout_s,
        allowed_hosts=allowed_hosts,
    )
    base = serve(srv)
    return srv, base, up


def _stop(srv, up) -> None:
    srv.shutdown()
    srv.server_close()
    up.close()


def _enact_direct(srv, rules) -> None:
    added = srv.app.laws.append(list(rules))
    total = len(srv.app.laws.load())
    mac = srv.app.laws.current_hmac()
    ts = srv.app.now().isoformat()
    srv.app.state.record_audit(
        lambda root: srv.app.audit.append_law_anchor(total, mac, "test init", ts, state_root=root)
    )
    return added


def _raw_http(base: str, payload: bytes, timeout: float = 3.0) -> tuple[bytes, int]:
    host_port = base.removeprefix("http://")
    host, port_s = host_port.rsplit(":", 1)
    chunks: list[bytes] = []
    with socket.create_connection((host, int(port_s)), timeout=timeout) as sock:
        sock.settimeout(timeout)
        sock.sendall(payload)
        while True:
            try:
                part = sock.recv(4096)
            except socket.timeout:
                break
            if not part:
                break
            chunks.append(part)
    data = b"".join(chunks)
    if not data:
        return b"", 0
    first_line = data.split(b"\r\n", 1)[0].decode("ascii", errors="replace")
    parts = first_line.split(" ", 2)
    status = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0
    return data, status


def _http_with_headers(base: str, method: str, path: str, headers: dict[str, str], body=None) -> tuple[int, dict]:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, method=method)
    for k, v in headers.items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            status, raw = resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        status, raw = exc.code, exc.read()
    return status, json.loads(raw or b"{}")


# --- Bug Class 1: Zero raw PII / secrets in audit.jsonl and error bodies (Finding #3) ---

@pytest.mark.parametrize("bad_val", [CARD, SECRET_TOK, EMAIL, f"EUR_{CARD}", f"${CARD}"])
def test_currency_mismatch_never_leaks_untrusted_value(tmp_path: Path, bad_val: str) -> None:
    err = _check_currency({"amount": 10, "currency": bad_val}, "ILS")
    assert err is not None and "currency mismatch" in err
    assert "<redacted>" in err
    assert bad_val not in err

    srv, base, up = _spawn(tmp_path / "state")
    try:
        _enact_direct(
            srv,
            [ActionRule(nl="wire <= 1000 ILS/day", lang="en", tool="wire",
                        budget=Budget(max_amount=1000.0, currency="ILS", window="day"))],
        )
        code, body = http(base, "POST", "/tools/call", AGENT, {"tool": "wire", "args": {"amount": 10, "currency": bad_val}})
        assert code == 403 and up.calls == []
        assert bad_val not in json.dumps(body)
        audit_text = (tmp_path / "state" / "audit.jsonl").read_text(encoding="utf-8")
        assert bad_val not in audit_text
    finally:
        _stop(srv, up)


def test_currency_mismatch_keeps_allowlisted_codes() -> None:
    err_iso = _check_currency({"amount": 10, "currency": "EUR"}, "ILS")
    assert err_iso == "currency mismatch: call currency 'EUR' != law currency 'ILS'"
    err_he = _check_currency({"amount": 10, "currency": "דולר"}, "ILS")
    assert err_he is not None and "'דולר'" in err_he


@pytest.mark.parametrize("bad_key", [
    f"{CARD}_amount",
    f"{SECRET_TOK}_amount",
    "victim@bank.example_amount",
    "sk-abc12345_amount",
    "very_long_" + "a" * 30 + "_amount",
])
def test_ambiguous_amount_keys_never_leak_untrusted_key_names(tmp_path: Path, bad_key: str) -> None:
    val, err = extract_amount({"amount": 10, bad_key: 20})
    assert val is None and err is not None and "ambiguous multiple amount fields rejected" in err
    assert "<redacted_key>" in err
    assert bad_key not in err
    assert CARD not in err and SECRET_TOK not in err and EMAIL not in err

    srv, base, up = _spawn(tmp_path / "state")
    try:
        _enact_direct(
            srv,
            [ActionRule(nl="wire <= 1000 ILS/day", lang="en", tool="wire",
                        budget=Budget(max_amount=1000.0, currency="ILS", window="day"))],
        )
        code, body = http(base, "POST", "/tools/call", AGENT, {"tool": "wire", "args": {"amount": 10, bad_key: 20}})
        assert code == 403 and up.calls == []
        assert bad_key not in json.dumps(body)
        audit_text = (tmp_path / "state" / "audit.jsonl").read_text(encoding="utf-8")
        assert bad_key not in audit_text
    finally:
        _stop(srv, up)


def test_amount_field_error_sanitized() -> None:
    val, err = extract_amount({}, amount_field=f"{CARD}_amt")
    assert val is None and err == "missing numeric amount field ('<redacted_key>')"


@pytest.mark.parametrize("bad_sid", [
    CARD,
    "4000-0012-3456-7899",
    IL_ID,
    IBAN,
    EMAIL,
    PHONE,
    SECRET_TOK,
    base64.b64encode(CARD.encode()).decode(),
    base64.b64encode(SECRET_TOK.encode()).decode(),
    f"sess_{CARD}",
])
def test_session_id_rejects_pii_and_secrets_with_zero_audit_leak(tmp_path: Path, bad_sid: str) -> None:
    srv, base, up = _spawn(tmp_path / "state")
    try:
        encoded = urllib.request.quote(bad_sid, safe="")
        for suffix in ("/token", "/revoke", "/reset", "/end", "/untaint", ""):
            code, body = http(base, "POST", f"/admin/sessions/{encoded}{suffix}", ADMIN, {})
            assert code == 400 and body["error"] == "invalid_session_id", (bad_sid, suffix, code, body)
            assert bad_sid not in json.dumps(body)
        audit_path = tmp_path / "state" / "audit.jsonl"
        audit_text = audit_path.read_text(encoding="utf-8") if audit_path.exists() else ""
        assert bad_sid not in audit_text and CARD not in audit_text and SECRET_TOK not in audit_text

        # Spoofed session_id in /tools/call never lands in audit.jsonl either
        c_call, b_call = http(base, "POST", "/tools/call", AGENT, {"tool": "ping", "args": {}, "session_id": bad_sid})
        assert c_call == 403 and b_call["error"] == "session_mismatch"
        audit_text2 = audit_path.read_text(encoding="utf-8")
        assert bad_sid not in audit_text2
    finally:
        _stop(srv, up)


@pytest.mark.parametrize("good_sid", [
    "s1",
    "default",
    "sess-abc-123",
    "user_42",
    "550e8400-e29b-41d4-a716-446655440000",
    "a1b2c3d4e5f60718293a4b5c6d7e8f90",
    "mcp-s",
])
def test_benign_session_ids_allowed(good_sid: str) -> None:
    assert _require_sid(good_sid) == good_sid


def test_adjacent_http_error_details_never_leak_pii_or_secrets(tmp_path: Path) -> None:
    srv, base, up = _spawn(tmp_path / "state")
    try:
        # 1. unknown_fields in POST /admin/sessions/<sid>
        code_u, body_u = http(base, "POST", "/admin/sessions/s1", ADMIN, {CARD: True, SECRET_TOK: 1})
        assert code_u == 400 and body_u["error"] == "unknown_fields"
        assert CARD not in json.dumps(body_u) and SECRET_TOK not in json.dumps(body_u)

        # 2. invalid_warrant_request with non-numeric ttl_s carrying PII/secret
        for bad_ttl in (CARD, SECRET_TOK, "NaN"):
            code_w, body_w = http(base, "POST", "/admin/warrants", ADMIN, {"tool": "ping", "args": {}, "ttl_s": bad_ttl})
            assert code_w == 400 and body_w["error"] == "invalid_warrant_request"
            assert bad_ttl not in json.dumps(body_w)

        # 3. invalid_tool with tool name containing PII in bad inputSchema
        code_t, body_t = http(
            base, "POST", "/admin/tools/sync", ADMIN, {"tools": [{"name": CARD, "inputSchema": "not-a-dict"}]},
        )
        assert code_t == 400 and body_t["error"] == "invalid_tool"
        assert CARD not in json.dumps(body_t)

        # 4. invalid_categories with PAN category and PAN detokenize_sinks key
        assert http(base, "POST", "/admin/tools/sync", ADMIN, {"tools": [{"name": "ping", "description": "p"}]})[0] == 200
        code_c, body_c = http(base, "POST", "/admin/tools/ping/approve", ADMIN, {"categories": [CARD]})
        assert code_c == 400 and body_c["error"] == "invalid_categories"
        assert CARD not in json.dumps(body_c)

        code_s, body_s = http(
            base, "POST", "/admin/tools/ping/approve", ADMIN,
            {"categories": [], "detokenize_sinks": {CARD: []}},
        )
        assert code_s == 400 and body_s["error"] == "invalid_categories"
        assert CARD not in json.dumps(body_s)

        # 5. DroppedSuggestedCategoriesError sanitizes tool name
        assert http(
            base, "POST", "/admin/tools/sync", ADMIN,
            {"tools": [{"name": f"send_{CARD}", "description": "send email"}]},
        )[0] == 200
        _enact_direct(srv, [DataRule(nl="no cards", lang="en", categories=["outbound"], entities=["CREDIT_CARD"])])
        code_d, body_d = http(base, "POST", f"/admin/tools/send_{CARD}/approve", ADMIN, {"categories": []})
        assert code_d == 409 and body_d["error"] == "dropped_suggested_categories"
        assert CARD not in json.dumps(body_d)

        # 6. Honeytoken token_id containing PII is redacted in audit.jsonl
        code_ht, _ = http(
            base, "POST", "/admin/honeytokens", ADMIN,
            {"token_id": f"HT-{CARD}", "category": "custom", "value": "CANARY-SUPER-SECRET-9999"},
        )
        assert code_ht == 200
        audit_text = (tmp_path / "state" / "audit.jsonl").read_text(encoding="utf-8")
        assert CARD not in audit_text
        assert "<redacted_token_id>" in audit_text
    finally:
        _stop(srv, up)


# --- Adjacent numeric parsing bugs in budgets.py ---

@pytest.mark.parametrize("bad_args", [
    {"amount": "1_000"},
    {"amount": "1e309"},
    {"amount": 10**400},
    {"amount": "1,0,0"},
    {"amount": "١٠٠"},
    {"amount": 100, "tax_amount": "-0.0"},
    {"amount": 100, "tax_amount": "1_0"},
])
def test_adjacent_numeric_smuggling_rejected(bad_args: dict) -> None:
    val, err = extract_amount(bad_args)
    assert val is None and err is not None, (bad_args, val, err)


# --- Bug Class 2: Clock-rollback immunity on day/hour budgets (Finding #5b) ---

def test_day_budget_clock_rollback_fails_closed(tmp_path: Path) -> None:
    day1 = datetime(2026, 12, 21, 12, 0, tzinfo=JLM)
    day0 = datetime(2026, 12, 20, 12, 0, tzinfo=JLM)
    clock = Clock(day1.timestamp())
    srv, base, up = _spawn(tmp_path / "state", clock)
    try:
        rule = ActionRule(
            id="B-DAY", nl="wire <= 100 ILS/day", lang="en", tool="wire",
            budget=Budget(max_amount=100.0, currency="ILS", window="day"),
        )
        _enact_direct(srv, [rule])
        assert http(base, "POST", "/tools/call", AGENT, {"tool": "wire", "args": {"amount": 100}})[0] == 200
        # Exhausted on day 2026-12-21
        assert http(base, "POST", "/tools/call", AGENT, {"tool": "wire", "args": {"amount": 1}})[0] == 403
        # Roll clock back 1 day -> MUST fail closed with clock rollback detected
        clock.t = day0.timestamp()
        code, body = http(base, "POST", "/tools/call", AGENT, {"tool": "wire", "args": {"amount": 1}})
        assert code == 403 and "clock rollback detected" in body["reason"]
        assert len(up.calls) == 1
    finally:
        _stop(srv, up)


def test_hour_budget_clock_rollback_and_dst_fallback() -> None:
    ledger = BudgetLedger()
    rule = ActionRule(
        id="B-HR", nl="wire <= 100/hour", lang="en", tool="wire",
        tz="Asia/Jerusalem", budget=Budget(max_amount=100.0, window="hour"),
    )
    t_15 = datetime(2026, 12, 21, 15, 10, tzinfo=JLM)
    t_14 = datetime(2026, 12, 21, 14, 59, tzinfo=JLM)
    call_full = ToolCall(tool="wire", args={"amount": 100})
    call_one = ToolCall(tool="wire", args={"amount": 1})

    assert ledger.check("s1", rule, call_full, t_15) is None
    ledger.commit("s1", [rule], call_full, t_15)
    assert ledger.check("s1", rule, call_one, t_15) is not None
    err = ledger.check("s1", rule, call_one, t_14)
    assert err == "budget check failed: clock rollback detected"

    # DST fallback in Asia/Jerusalem (2026-10-25): 01:30+03:00 -> 01:30+02:00 shares bucket;
    # rolling back from 02:10+02:00 to 01:59+03:00 is caught!
    dst_ledger = BudgetLedger()
    t_pre = datetime(2026, 10, 25, 1, 30, tzinfo=ZoneInfo("UTC"))  # 03:30+02:00 local
    t_dst_first = datetime(2026, 10, 24, 22, 30, tzinfo=timezone.utc)  # 01:30+03:00 local
    t_dst_second = datetime(2026, 10, 24, 23, 30, tzinfo=timezone.utc)  # 01:30+02:00 local
    t_dst_after = datetime(2026, 10, 25, 0, 10, tzinfo=timezone.utc)  # 02:10+02:00 local

    assert dst_ledger.check("s_dst", rule, call_full, t_dst_first) is None
    dst_ledger.commit("s_dst", [rule], call_full, t_dst_first)
    # One real hour later during fallback hour still shares 2026-10-25T01 bucket -> denied!
    assert dst_ledger.check("s_dst", rule, call_one, t_dst_second) is not None
    # Next hour (02:10 local) is fresh -> allowed and committed
    assert dst_ledger.check("s_dst", rule, call_one, t_dst_after) is None
    dst_ledger.commit("s_dst", [rule], call_one, t_dst_after)
    # Roll back from 02:10 local to 01:30+02:00 or 01:30+03:00 -> clock rollback detected!
    assert dst_ledger.check("s_dst", rule, call_one, t_dst_second) == "budget check failed: clock rollback detected"
    assert dst_ledger.check("s_dst", rule, call_one, t_dst_first) == "budget check failed: clock rollback detected"
    # Forward time works normally
    assert dst_ledger.check("s_dst", rule, call_one, t_pre) is None


# --- Bug Class 3: Accurate tamper error classification (Finding #14a) ---

@pytest.mark.parametrize("msg,expected", [
    ("audit chain broken", "audit_tampered"),
    ("unreadable audit log: JSONDecodeError", "audit_tampered"),
    ("audit_wiped: witness head missing", "audit_wiped"),
    ("audit_wiped: audit log behind witness head", "audit_wiped"),
    ("audit_wiped: witness tail hash mismatch", "audit_wiped"),
    ("witness rollback refused", "audit_wiped"),
    ("invalid witness head", "audit_wiped"),
    ("witness state root mismatch", "state_tampered"),
    ("invalid law file structure", "laws_tampered"),
    ("bad law signature", "laws_tampered"),
    ("law file deleted", "laws_tampered"),
    ("laws rollback or deletion detected", "laws_tampered"),
    ("laws.json does not match audit law_change anchor", "laws_tampered"),
    ("invalid registry file structure", "registry_tampered"),
    ("unreadable registry file: ValidationError", "registry_tampered"),
    ("registry rollback or deletion detected", "registry_tampered"),
    ("honeytokens file deleted", "honeytokens_tampered"),
    ("bad honeytokens structure", "honeytokens_tampered"),
    ("canary removed", "honeytokens_tampered"),
    ("honeytokens file failed verification: ValueError", "honeytokens_tampered"),
    ("invalid runtime state structure", "state_tampered"),
    ("runtime state root mismatch", "state_tampered"),
    ("state verification failed", "state_tampered"),
])
def test_tamper_error_code_mapping_complete(msg: str, expected: str) -> None:
    assert _tamper_error_code(TamperError(msg)) == expected


def test_corrupt_audit_jsonl_returns_audit_tampered_over_http(tmp_path: Path) -> None:
    srv, base, up = _spawn(tmp_path / "state")
    try:
        _enact_direct(srv, [DataRule(nl="no cards", lang="en", entities=["CREDIT_CARD"])])
        (tmp_path / "state" / "audit.jsonl").write_text("{corrupt\n", encoding="utf-8")
        code, body = http(base, "POST", "/tools/call", AGENT, {"tool": "ping", "args": {}})
        assert code == 403 and body["error"] == "audit_tampered" and up.calls == []
    finally:
        _stop(srv, up)


# --- Bug Class 4: HTTP transport hardening (Finding #15) + smuggling probes ---

def test_slowloris_headers_and_body_timeout_cleanly(tmp_path: Path) -> None:
    srv, base, up = _spawn(tmp_path / "state", http_timeout_s=0.25)
    try:
        # 1. Partial headers without terminating CRLF -> closes promptly
        t0 = time.monotonic()
        raw, _ = _raw_http(base, b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\n", timeout=2.0)
        elapsed = time.monotonic() - t0
        assert elapsed < 1.5
        assert raw == b""

        # 2. Full headers declaring Content-Length: 50, body stalls -> 408 request_timeout
        t1 = time.monotonic()
        req = (
            f"POST /tools/call HTTP/1.1\r\n"
            f"Host: {base.removeprefix('http://')}\r\n"
            f"Authorization: Bearer {AGENT}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: 50\r\n\r\n"
            f"{{\"tool\":"
        ).encode()
        raw_b, status_b = _raw_http(base, req, timeout=2.0)
        elapsed_b = time.monotonic() - t1
        assert elapsed_b < 1.5
        assert status_b == 408 and b"request_timeout" in raw_b

        # Server remains completely healthy afterwards
        assert http(base, "GET", "/healthz")[0] == 200
    finally:
        _stop(srv, up)


def test_origin_and_host_validation_blocks_csrf_and_dns_rebinding(tmp_path: Path) -> None:
    srv, base, up = _spawn(tmp_path / "state")
    try:
        # Cross-origin browser Origin rejected (including null)
        for bad_origin in ("https://evil.example", "http://127.0.0.1:8095", "null"):
            code, body = _http_with_headers(base, "GET", "/healthz", {"Origin": bad_origin})
            assert code == 403 and body["error"] == "forbidden_origin", (bad_origin, code, body)

        # DNS-rebinding & malformed Host headers rejected
        for bad_host in (
            "evil.example:8095",
            "evil.example",
            "127.0.0.1@evil.example",
            "127.0.0.1:99999",
            "localhost/foo",
            "[::1]:bad",
        ):
            code, body = _http_with_headers(base, "GET", "/healthz", {"Host": bad_host})
            assert code == 403 and body["error"] == "invalid_host", (bad_host, code, body)

        # Duplicate Host header rejected
        dup_host_req = (
            b"GET /healthz HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Host: evil.example\r\n\r\n"
        )
        _, dup_status = _raw_http(base, dup_host_req)
        assert dup_status == 403

        # HTTP/1.1 missing Host header rejected
        _, no_host_status = _raw_http(base, b"GET /healthz HTTP/1.1\r\n\r\n")
        assert no_host_status == 403

        # Legitimate loopback Hosts pass
        for good_host in ("127.0.0.1:8095", "localhost:8095", "[::1]:8095", "localhost"):
            code, body = _http_with_headers(base, "GET", "/healthz", {"Host": good_host})
            assert code == 200 and body["ok"] is True, (good_host, code, body)
            assert set(body) == {
                "ok", "laws_count", "laws_valid", "audit_valid",
                "state_valid", "witness_configured", "witness_valid",
            }
    finally:
        _stop(srv, up)


def test_allowed_hosts_and_parse_host_header_helpers() -> None:
    assert _allowed_hosts("0.0.0.0", {"ENFORCER_ALLOWED_HOSTS": "police-proxy, [::1]"}) >= {
        "127.0.0.1", "localhost", "::1", "police-proxy",
    }
    assert _allowed_hosts("10.0.0.5", {}) == frozenset({"10.0.0.5"})
    assert _parse_host_header("[::1]:8095") == "::1"
    assert _parse_host_header("127.0.0.1:8095") == "127.0.0.1"
    assert _parse_host_header("127.0.0.1:0") is None
    assert _parse_host_header("127.0.0.1:65536") is None


def test_http_request_smuggling_and_malformed_json_guards(tmp_path: Path) -> None:
    srv, base, up = _spawn(tmp_path / "state")
    host_hdr = base.removeprefix("http://")
    try:
        # Transfer-Encoding: chunked rejected
        te_req = (
            f"POST /tools/call HTTP/1.1\r\nHost: {host_hdr}\r\nAuthorization: Bearer {AGENT}\r\n"
            f"Transfer-Encoding: chunked\r\n\r\n0\r\n\r\n"
        ).encode()
        raw_te, status_te = _raw_http(base, te_req)
        assert status_te == 400 and b"unsupported_transfer_encoding" in raw_te

        # Duplicate Content-Length rejected
        cl_dup_req = (
            f"POST /tools/call HTTP/1.1\r\nHost: {host_hdr}\r\nAuthorization: Bearer {AGENT}\r\n"
            f"Content-Length: 2\r\nContent-Length: 5\r\n\r\n{{}}"
        ).encode()
        raw_dup, status_dup = _raw_http(base, cl_dup_req)
        assert status_dup == 400 and b"bad_length" in raw_dup

        # Negative / underscore / plus Content-Length rejected with 400 bad_length
        for bad_cl in ("-5", "+2", "1_0"):
            bad_cl_req = (
                f"POST /tools/call HTTP/1.1\r\nHost: {host_hdr}\r\nAuthorization: Bearer {AGENT}\r\n"
                f"Content-Length: {bad_cl}\r\n\r\n"
            ).encode()
            raw_bad, status_bad = _raw_http(base, bad_cl_req)
            assert status_bad == 400 and b"bad_length" in raw_bad, (bad_cl, status_bad, raw_bad)

        # NaN constant & deeply nested JSON rejected with 400 bad_json (never 500)
        for bad_body in (b'{"tool":"ping","args":{"x":NaN}}', b'{"a":' * 20000 + b"1" + b"}" * 20000):
            req = (
                f"POST /tools/call HTTP/1.1\r\nHost: {host_hdr}\r\nAuthorization: Bearer {AGENT}\r\n"
                f"Content-Length: {len(bad_body)}\r\n\r\n"
            ).encode() + bad_body
            raw_j, status_j = _raw_http(base, req)
            assert status_j == 400 and b"bad_json" in raw_j, (status_j, raw_j)
    finally:
        _stop(srv, up)


def test_held_escalation_unaffected_by_http_socket_timeout(tmp_path: Path) -> None:
    srv, base, up = _spawn(tmp_path / "state", http_timeout_s=0.2)
    try:
        _enact_direct(
            srv,
            [ActionRule(nl="wire needs approval", lang="en", tool="wire", verdict="escalate", require="human_approval")],
        )
        result: dict = {}

        def _worker() -> None:
            result["res"] = http(base, "POST", "/tools/call", AGENT, {"tool": "wire", "args": {"amount": 5}})

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        # Hold longer than http_timeout_s (0.2s) before approving
        time.sleep(0.45)
        pend_code, pend = http(base, "GET", "/admin/escalations", ADMIN)
        assert pend_code == 200 and len(pend["pending"]) == 1
        esc_id = pend["pending"][0]["escalation_id"]
        assert http(base, "POST", f"/admin/escalations/{esc_id}/approve", ADMIN, {})[0] == 200
        t.join(timeout=5)
        assert not t.is_alive()
        assert result["res"][0] == 200 and result["res"][1]["decision"] == "allow"
    finally:
        _stop(srv, up)
