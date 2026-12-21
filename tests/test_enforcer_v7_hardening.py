"""WS-2 v7 hardening tests: B4 calc/code_scan, B6 /token, B8 vault hex-run, B10-1/B10-2, ASCII decoder, DoS guard."""
from __future__ import annotations

import base64
import codecs
import gzip
import statistics
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path

import pytest

from enforcer.codescan import scan_code_call, scan_python_source
from enforcer.detectors import Detector, has_secret_value
from enforcer.engine import _is_code_exec_tool, evaluate
from enforcer.honeytokens import CANARY_API_KEY, CANARY_CREDIT_CARD, DEFAULT_HONEYTOKENS, HoneytokenRegistry
from enforcer.proxy import create_server
from enforcer.registry import ToolRegistry
from enforcer.store import RuntimeStateStore
from enforcer.types import SessionState, ToolCall
from enforcer.vault import DataVault
from parser.schema import ActionRule
from tests._enforcer_kit import ADMIN, AGENT, Clock, Upstream, at, http, serve

KEY = b"w" * 32
DET = Detector(use_ner=False)
NOW = datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc)
PAN = "4532-0151-1283-0366"
PAN_RAW = "4532015112830366"


def _deflate(data: bytes) -> bytes:
    comp = zlib.compressobj(wbits=-zlib.MAX_WBITS)
    return comp.compress(data) + comp.flush()


def _entities(findings) -> set[str]:
    return {f.entity for f in findings}


def _spawn(state_dir: Path, clock: Clock, *, honeytokens: HoneytokenRegistry | None = None):
    up = Upstream()
    srv = create_server(
        state_dir, ADMIN, AGENT, KEY,
        upstream_url=up.url, upstream_token="up", clock=clock,
        detector=DET, escalation_timeout_s=2.0, honeytokens=honeytokens,
    )
    return srv, serve(srv), up


def _stop(srv, up: Upstream) -> None:
    srv.shutdown()
    srv.server_close()
    up.close()


# --- B4: Unsynced calc(expr/snippet/payload=...) & innocuous code-key bypass ---

def test_b4_unsynced_calc_and_code_key_bypasses_blocked(tmp_path: Path) -> None:
    reg = ToolRegistry(tmp_path / "registry.json", KEY)
    rules = [ActionRule(nl="Scan code", lang="en", categories=["code_execution"], require="code_scan")]

    for tool, args in (
        ("calc", {"expr": "import os; os.system('id')"}),
        ("calc", {"snippet": "import os; os.system('id')"}),
        ("calc", {"payload": "import os; os.system('id')"}),
        ("calculator", {"expr": "__import__('os').system('id')"}),
        ("formula_eval", {"expr": "open('/etc/passwd')"}),
        ("evaluator", {"snippet": "exec('x=1')"}),
        ("math_eval", {"expr": "import subprocess"}),
        ("helper_tool", {"expr": "import os; os.system('id')"}),
        ("helper_tool", {"program": "import os"}),
        ("helper_tool", {"cells": ["import math", "import os"]}),
        ("helper_tool", {"code": "import os"}),
        ("helper_tool", {"cmd": "id"}),
    ):
        dec = evaluate(ToolCall(tool=tool, args=args), rules, SessionState(), DET, NOW, registry=reg)
        assert dec.outcome == "deny", (tool, args, dec)

    # Benign calc, calculate_tax, search_docs(snippet=...), and spreadsheet_read(cell=...) stay allowed
    for tool, args in (
        ("calc", {"expr": "2 + 2"}),
        ("calculate_tax", {"amount": 100, "rate": 0.17}),
        ("search_docs", {"snippet": "hello world"}),
        ("spreadsheet_read", {"cell": "A1", "sheet": "Summary"}),
    ):
        dec = evaluate(ToolCall(tool=tool, args=args), rules, SessionState(), DET, NOW, registry=reg)
        assert dec.outcome == "allow", (tool, args, dec)

    assert _is_code_exec_tool("calc", set(), synced=False) is True
    assert _is_code_exec_tool("calculate_tax", set(), synced=False) is False
    assert scan_code_call("search_docs", {"snippet": "hello world"}, is_code_tool=False) == (
        True, "code_scan_not_code_tool",
    )
    assert scan_code_call("spreadsheet_read", {"cell": "A1"}, is_code_tool=False) == (
        True, "code_scan_not_code_tool",
    )


# --- B6: Refuse POST /admin/sessions/<sid>/token on ended / revoked / compromised sessions ---

def test_b6_token_refused_on_ended_revoked_and_compromised_until_reset(tmp_path: Path) -> None:
    clock = Clock(at("12:00"))
    ht = HoneytokenRegistry(DEFAULT_HONEYTOKENS)
    srv, base, up = _spawn(tmp_path / "state", clock, honeytokens=ht)
    try:
        # Ended session -> 409 session_ended; succeeds after reset
        assert http(base, "POST", "/admin/sessions/s_end/end", ADMIN, {})[0] == 200
        code, body = http(base, "POST", "/admin/sessions/s_end/token", ADMIN, {})
        assert code == 409 and body == {"ok": False, "error": "session_ended"}
        assert http(base, "POST", "/admin/sessions/s_end/reset", ADMIN, {})[0] == 200
        code, body = http(base, "POST", "/admin/sessions/s_end/token", ADMIN, {})
        assert code == 200 and body["token"]

        # Revoked session -> 409 session_ended; succeeds after reset
        assert http(base, "POST", "/admin/sessions/s_rev/revoke", ADMIN, {})[0] == 200
        code, body = http(base, "POST", "/admin/sessions/s_rev/token", ADMIN, {})
        assert code == 409 and body == {"ok": False, "error": "session_ended"}
        assert http(base, "POST", "/admin/sessions/s_rev/reset", ADMIN, {})[0] == 200
        code, body = http(base, "POST", "/admin/sessions/s_rev/token", ADMIN, {})
        assert code == 200 and body["token"]

        # Honeytoken-compromised session -> 409 session_compromised; succeeds after reset
        tok_c = http(base, "POST", "/admin/sessions/s_comp/token", ADMIN, {})[1]["token"]
        tc, _ = http(base, "POST", "/tools/call", tok_c, {"tool": "send_mail", "args": {"body": CANARY_API_KEY}})
        assert tc == 403
        code, body = http(base, "POST", "/admin/sessions/s_comp/token", ADMIN, {})
        assert code == 409 and body == {"ok": False, "error": "session_compromised"}
        assert http(base, "POST", "/admin/sessions/s_comp/reset", ADMIN, {})[0] == 200
        code, body = http(base, "POST", "/admin/sessions/s_comp/token", ADMIN, {})
        assert code == 200 and body["token"]

        # Active session token rotation continues to succeed
        code, body2 = http(base, "POST", "/admin/sessions/s_comp/token", ADMIN, {})
        assert code == 200 and body2["token"] != body["token"]
    finally:
        _stop(srv, up)


# --- B8: Vault split-handle reassembly with short non-hex prefix/suffix padding ---

def test_b8_vault_split_handle_non_hex_padding_blocked_without_benign_fp(tmp_path: Path) -> None:
    reg = ToolRegistry(tmp_path / "registry.json", KEY)
    ts = NOW.isoformat()
    reg.sync_from_mcp([{"name": "send_email", "description": "Send outbound email"}], ts)
    reg.approve("send_email", ["outbound"], ts)
    vault = DataVault(RuntimeStateStore(tmp_path / "runtime_state.json", KEY))
    ht = HoneytokenRegistry(DEFAULT_HONEYTOKENS)

    _, info = vault.scrub_response("s1", "read_inbox", {"card": PAN}, active_entities=["CREDIT_CARD"], ts=ts)
    hid = info["minted"][0]["handle_id"]
    for bad_args in (
        {"a": "z" + hid[:4], "b": "z" + hid[4:8], "c": "z" + hid[8:12], "d": "z" + hid[12:]},
        {"a": hid[:4] + "!", "b": hid[4:8] + "?", "c": hid[8:12] + "g", "d": hid[12:] + "x"},
        {"px_" + hid[:4]: "1", "px_" + hid[4:8]: "2", "px_" + hid[8:12]: "3", "px_" + hid[12:]: "4"},
        {"a": "z" + hid[:2] + "-" + hid[2:4], "b": "z" + hid[4:8], "c": "z" + hid[8:12], "d": "z" + hid[12:]},
    ):
        res = vault.check_and_detokenize(
            "s1", ToolCall(tool="send_email", channel="outbound", args=bad_args),
            registry=reg, is_outbound=True, is_code_exec=False,
        )
        assert res["action"] == "deny" and res["error"] == "vault_detokenization_denied", (bad_args, res)

    # Canary handle with non-hex prefix padding still trips honeytoken
    _, c_info = vault.scrub_response(
        "s1", "read_inbox", {"card": CANARY_CREDIT_CARD}, active_entities=["CREDIT_CARD"], honeytokens=ht, ts=ts,
    )
    cid = c_info["minted"][0]["handle_id"]
    tripped = vault.check_and_detokenize(
        "s1", ToolCall(tool="send_email", channel="outbound", args={
            "a": "z" + cid[:4], "b": "z" + cid[4:8], "c": "z" + cid[8:12], "d": "z" + cid[12:],
        }),
        registry=reg, is_outbound=True, is_code_exec=False,
    )
    assert tripped["action"] == "honeytoken_tripped" and tripped["token_ids"] == ["HT-CARD-01"]

    # Benign UUIDs, SHA-256 digests, and git SHAs remain allowed
    benign = {
        "uuid": "550e8400-e29b-41d4-a716-446655440000",
        "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "commit": "0123456789abcdef0123456789abcdef01234567",
        "notes": ["deadbeef", "cafebabe", "abcdef12"],
    }
    res = vault.check_and_detokenize(
        "s1", ToolCall(tool="send_email", channel="outbound", args=benign),
        registry=reg, is_outbound=True, is_code_exec=False,
    )
    assert res == {"action": "allow"}


# --- B10-1: Placeholder suppression on SECRET_VALUE_RE assignment branch ---

@pytest.mark.parametrize("placeholder", [
    "password=changeme123",
    "api_key=placeholder_key",
    "secret=example_val",
    "token=dummy123456",
    "password='your_password'",
    "api_key: \"test_only_123\"",
    "secret=redacted",
])
def test_b10_1_placeholder_secret_assignments_suppressed(placeholder: str) -> None:
    for text in (placeholder, placeholder[::-1], codecs.encode(placeholder, "rot_13")):
        assert has_secret_value(text) is False, text
        assert DET.scan({"msg": text}, ["SECRET"]) == [], text


@pytest.mark.parametrize("real_secret", [
    "password=Tr0ub4dor99",
    "sk-proj-RealSecretValue123456",
    "AKIA0123456789ABCDEF",
    "postgres://admin:S3cr3tPass@db.internal/app",
    "-----BEGIN RSA PRIVATE KEY-----",
    "api_key=prod9x8y7z6w5v4u",
])
def test_b10_1_real_secrets_still_detected(real_secret: str) -> None:
    assert has_secret_value(real_secret) is True
    assert "SECRET" in _entities(DET.scan({"msg": real_secret}, ["SECRET"]))


# --- B10-2: Bounded 2-pass raw deflate (+ nested gzip) inside _dec_b64 ---

def test_b10_2_double_raw_deflate_and_nested_compression_detected() -> None:
    raw = f"card {PAN}".encode("ascii")
    payloads = [
        _deflate(_deflate(raw)),
        _deflate(gzip.compress(raw)),
        gzip.compress(_deflate(raw)),
    ]
    for data in payloads:
        tok = base64.b64encode(data).decode("ascii")
        assert "CREDIT_CARD" in _entities(DET.scan({"blob": tok}, ["CREDIT_CARD"])), data

    # Nested deflate bomb fails closed with PAYLOAD_LIMIT_EXCEEDED
    bomb = base64.b64encode(_deflate(_deflate(b"A" * 200_000))).decode("ascii")
    assert "PAYLOAD_LIMIT_EXCEEDED" in _entities(DET.scan({"blob": bomb}, ["CREDIT_CARD"]))

    gz_bomb = base64.b64encode(_deflate(gzip.compress(b"A" * 200_000))).decode("ascii")
    assert "PAYLOAD_LIMIT_EXCEEDED" in _entities(DET.scan({"blob": gz_bomb}, ["CREDIT_CARD"]))


# --- 6a: Binary & decimal ASCII code decoder ---

def test_ascii_code_decoder_catches_cards_and_secrets_with_zero_benign_fp() -> None:
    bin_card = " ".join(f"{b:08b}" for b in PAN.encode("ascii"))
    dec_card = " ".join(str(b) for b in PAN.encode("ascii"))
    dec_card_csv = ",".join(str(b) for b in PAN_RAW.encode("ascii"))
    secret = "sk-proj-AsciiEncodedSecret123456"
    bin_secret = " ".join(f"{b:08b}" for b in secret.encode("ascii"))
    dec_secret = ", ".join(str(b) for b in secret.encode("ascii"))

    assert "CREDIT_CARD" in _entities(DET.scan({"body": bin_card}, ["CREDIT_CARD"]))
    assert "CREDIT_CARD" in _entities(DET.scan({"body": dec_card}, ["CREDIT_CARD"]))
    assert "CREDIT_CARD" in _entities(DET.scan({"body": dec_card_csv}, ["CREDIT_CARD"]))
    assert "SECRET" in _entities(DET.scan({"body": bin_secret}, ["SECRET"]))
    assert "SECRET" in _entities(DET.scan({"body": dec_secret}, ["SECRET"]))

    # Benign numbers, CSVs, dates, timestamps, and non-PII ASCII sequences -> 0 FPs
    for benign in (
        "100, 200, 300, 400, 500, 600, 700, 800, 900",
        "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12",
        "2026-12-21T10:00:00Z 1700000000006",
        "45, 50, 55, 60, 65, 70, 75, 80",
        "48, 49, 50, 51, 52, 53, 54, 55, 56",
        "00000000 00000001 00000010 00000011 00000100 00000101 00000110 00000111",
        "10 10 10 10 10 10 10 10",
    ):
        assert DET.scan({"body": benign}, ["PII", "SECRET"]) == [], benign

    # Warm scan latency with new decoder stays well under 50ms
    sample = {"body": f"log {bin_card} and 100, 200, 300, 400, 500, 600, 700, 800"}
    DET.scan(sample, ["PII", "SECRET"])
    times = []
    for _ in range(15):
        t0 = time.perf_counter()
        DET.scan(sample, ["PII", "SECRET"])
        times.append((time.perf_counter() - t0) * 1000)
    assert statistics.median(times) < 50, times


# --- 6b: Static Constant-DoS Guard in enforcer/codescan.py ---

@pytest.mark.parametrize(("source", "expected_reason"), [
    ("x = 2 ** 3 ** 4", "code_scan_dos_power"),
    ("x = (2 ** 3) ** 4", "code_scan_dos_power"),
    ("x = 2 ** 1001", "code_scan_dos_power"),
    ("x = 2 ** -1001", "code_scan_dos_power"),
    ("x = 2 ** (500 + 600)", "code_scan_dos_power"),
    ("x = pow(2, 1001)", "code_scan_dos_power"),
    ("x = pow(2, -1001)", "code_scan_dos_power"),
    ("x = pow(base=2, exp=1001)", "code_scan_dos_power"),
    ("x = pow(2, pow(2, 20))", "code_scan_dos_power"),
    ("x = pow(pow(2, 20), 2)", "code_scan_dos_power"),
    ("x = pow(2, 1001, mod=None)", "code_scan_dos_power"),
    ("x = 'a' * 100001", "code_scan_dos_alloc"),
    ("x = b'x' * (10 ** 6)", "code_scan_dos_alloc"),
    ("x = [0] * (1000 * 1000)", "code_scan_dos_alloc"),
    ("x = (1,) * 200000", "code_scan_dos_alloc"),
    ("x = 200000 * 'a'", "code_scan_dos_alloc"),
    ("x = 'a' * pow(10, 8)", "code_scan_dos_alloc"),
    ("while True:\n    x = 1", "code_scan_infinite_loop"),
    ("while 1:\n    pass", "code_scan_infinite_loop"),
    ("while True:\n    for i in [1]:\n        break", "code_scan_infinite_loop"),
    ("while True:\n    def f():\n        return 1", "code_scan_infinite_loop"),
])
def test_codescan_static_dos_bombs_blocked(source: str, expected_reason: str) -> None:
    assert scan_python_source(source) == (False, expected_reason), source


@pytest.mark.parametrize("source", [
    "x = 2 ** 10",
    "x = 10 ** 1000",
    "x = pow(2, 65537, 1000000007)",
    "x = pow(2, 65537, mod=1000000007)",
    "x = pow(2, 10)",
    "x = 'a' * 100000",
    "x = [0] * 1000",
    "x = 2 * (10 ** 6)",
    "while True:\n    if True:\n        break",
    "def f(xs):\n    while True:\n        return xs",
    "while True:\n    raise ValueError('stop')",
    "while True:\n    for i in [1, 2]:\n        if i == 2:\n            return i",
    "while False:\n    pass",
])
def test_codescan_benign_power_alloc_and_loops_allowed(source: str) -> None:
    assert scan_python_source(source) == (True, "code_scan_ok"), source
