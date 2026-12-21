"""WS-2 v8 hardening tests: Audit #17 repros (#1, #2, #6, #7, #9, #15, #16) and IPv6 canonicalization."""
from __future__ import annotations

import base64
from datetime import datetime, timezone
from pathlib import Path

import pytest

from enforcer.codescan import scan_code_call, scan_python_source
from enforcer.detectors import Detector
from enforcer.engine import _clean_hostname, evaluate
from enforcer.honeytokens import CANARY_API_KEY, CANARY_CREDIT_CARD, DEFAULT_HONEYTOKENS, HoneytokenRegistry
from enforcer.proxy import HttpError, create_server
from enforcer.registry import ToolRegistry
from enforcer.store import RuntimeStateStore
from enforcer.types import SessionState, ToolCall
from enforcer.vault import DataVault
from parser.schema import ActionRule
from tests._enforcer_kit import ADMIN, Clock, Upstream, at, http, serve

KEY = b"v" * 32
DET = Detector(use_ner=False)
NOW = datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc)
PAN = "4532-0151-1283-0366"
PAN_RAW = "4532015112830366"
CODE_RULE = [ActionRule(nl="Scan code", lang="en", categories=["code_execution"], require="code_scan")]


def _entities(findings) -> set[str]:
    return {f.entity for f in findings}


def _spawn(state_dir: Path, clock: Clock, *, witness_path: Path | None = None,
           honeytokens: HoneytokenRegistry | None = None):
    up = Upstream()
    srv = create_server(
        state_dir, ADMIN, "agent-tok", KEY,
        upstream_url=up.url, upstream_token="up", clock=clock,
        detector=DET, escalation_timeout_s=2.0, honeytokens=honeytokens,
        witness_path=witness_path,
    )
    return srv, serve(srv), up


def _stop(srv, up: Upstream) -> None:
    srv.shutdown()
    srv.server_close()
    up.close()


def _enact(srv, rules: list[ActionRule]) -> None:
    srv.app.laws.append(rules)
    ts = srv.app.now().isoformat()
    total = len(srv.app.laws.load())
    mac = srv.app.laws.current_hmac()
    srv.app.state.record_audit(
        lambda root: srv.app.audit.append_law_anchor(total, mac, "v8 enact", ts, state_root=root)
    )


def _spaced2(data: bytes, sep: str = " ") -> str:
    b64 = base64.b64encode(data).decode("ascii")
    return sep.join(b64[i:i + 2] for i in range(0, len(b64), 2))


# --- #1 & #2: Non-Python interpreter code_scan bypass & unsynced run_snippet({"payload": ...}) ---

@pytest.mark.parametrize(("tool", "args"), [
    ("js_eval", {"code": "require('child_process').execSync('id')"}),
    ("js_eval", {"code": "process.exit(1)"}),
    ("jsEval", {"code": "process.exit(1)"}),
    ("execJS", {"code": "process.exit(1)"}),
    ("\uff4a\uff53_\uff45\uff56\uff41\uff4c", {"code": "process.exit(1)"}),
    ("node_exec", {"code": "process.exit(1)"}),
    ("node_eval", {"code": "require('fs').readFileSync('/etc/passwd')"}),
    ("ruby_eval", {"code": "system('id')"}),
    ("perl_eval", {"code": "system('id')"}),
    ("lua_exec", {"code": "print(1)"}),
    ("php_exec", {"code": "system('id')"}),
    ("exec_js", {"code": "process.exit(1)"}),
    ("deno_exec", {"code": "Deno.exit(1)"}),
    ("bun_exec", {"code": "process.exit(1)"}),
    ("ts_exec", {"code": "console.log(1)"}),
    ("rscript_exec", {"code": "system('id')"}),
    ("go_exec", {"code": "package main"}),
    ("rust_exec", {"code": "fn main() {}"}),
    ("pwsh_exec", {"code": "Get-Process"}),
    ("run_snippet", {"payload": "import os; os.system('id')"}),
    ("run_task", {"payload": "import os; os.system('id')"}),
    ("run_task", {"input": "def pwn(): return 1"}),
    ("run_task", {"body": "require('child_process').execSync('id')"}),
    ("run_task", {"data": "process.exit(1)"}),
    ("run_task", {"text": "os.system('id')"}),
    ("eval_item", {"payload": "subprocess.run(['id'])"}),
    ("exec_item", {"input": "system('id')"}),
    ("execute_item", {"body": "eval('1+1')"}),
    ("interpret_item", {"data": "exec('x=1')"}),
    ("repl_item", {"text": "#!/bin/sh\nid"}),
    ("run_item", {"payload": "() => process.exit(1)"}),
    ("run_item", {"payload": "function f() { return 1; }"}),
])
def test_non_python_runtimes_and_unsynced_code_payloads_denied(tmp_path: Path, tool: str, args: dict) -> None:
    reg = ToolRegistry(tmp_path / "registry.json", KEY)
    dec = evaluate(ToolCall(tool=tool, args=args), CODE_RULE, SessionState(), DET, NOW, registry=reg)
    assert dec.outcome == "deny", (tool, args, dec)
    assert "code_scan_unscannable_runtime" in dec.reason, (tool, dec.reason)


def test_non_python_scan_code_call_direct_and_synced_unknown() -> None:
    assert scan_code_call("js_eval", {"code": "1 + 1"}) == (False, "code_scan_unscannable_runtime")
    assert scan_code_call("run_sql", {"query": "SELECT 1"}) == (False, "code_scan_unscannable_runtime")
    assert scan_code_call("read_js", {"path": "/app/index.js"}) == (True, "code_scan_not_code_tool")
    assert scan_code_call("go_live", {"target": "prod"}) == (True, "code_scan_not_code_tool")


def test_benign_tools_and_python_exec_remain_allowed(tmp_path: Path) -> None:
    reg = ToolRegistry(tmp_path / "registry.json", KEY)
    reg.sync_from_mcp([
        {"name": "read_file", "description": "Read a file"},
        {"name": "send_mail", "description": "Send email"},
        {"name": "run_report", "description": "Generate summary report"},
        {"name": "execute_transfer", "description": "Transfer funds"},
        {"name": "exec_snippet", "description": "Execute Python snippet"},
        {"name": "run_python", "description": "Run Python"},
    ], NOW.isoformat())
    reg.approve("read_file", [], NOW.isoformat(), acknowledge_dropped_categories=True)
    reg.approve("send_mail", ["outbound"], NOW.isoformat(), acknowledge_dropped_categories=True)
    reg.approve("run_report", [], NOW.isoformat(), acknowledge_dropped_categories=True)
    reg.approve("execute_transfer", ["financial"], NOW.isoformat(), acknowledge_dropped_categories=True)
    reg.approve("exec_snippet", ["code_execution"], NOW.isoformat())
    reg.approve("run_python", ["code_execution"], NOW.isoformat())

    for tool, args in (
        ("read_file", {"path": "/tmp/a.txt"}),
        ("send_mail", {"to": "a@example.com", "body": "hello"}),
        ("run_report", {"body": "Please import the updated Q4 numbers. See customer process. Completed."}),
        ("execute_transfer", {"amount": 50}),
        ("exec_snippet", {"snippet": "import math\nprint(math.sqrt(9))"}),
        ("run_python", {"code": "import math\nprint(math.sqrt(16))"}),
    ):
        dec = evaluate(ToolCall(tool=tool, args=args), CODE_RULE, SessionState(), DET, NOW, registry=reg)
        assert dec.outcome == "allow", (tool, args, dec)

    unsynced = ToolRegistry(tmp_path / "unsynced.json", KEY)
    for tool, args in (
        ("read_file", {"path": "/tmp/a.txt"}),
        ("send_mail", {"to": "a@example.com", "body": "import os"}),
        ("run_report", {"body": "Please import the updated CSV"}),
        ("execute_transfer", {"amount": 10}),
        ("python_exec", {"code": "import math\nx = math.sqrt(9)"}),
    ):
        dec = evaluate(ToolCall(tool=tool, args=args), CODE_RULE, SessionState(), DET, NOW, registry=unsynced)
        assert dec.outcome == "allow", (tool, args, dec)


def test_ipv6_canonicalization_in_host_allowlist() -> None:
    assert _clean_hostname("2001:0db8::1") == "2001:db8::1"
    assert _clean_hostname("0:0:0:0:0:0:0:1") == "::1"
    assert _clean_hostname("bad:ipv6") == ""
    rules = [ActionRule(nl="Allow v6", lang="en", tool="external_apis",
                        host_allowlist=["[2001:db8::1]:443"])]
    ok_call = ToolCall(tool="http_get", args={"url": "https://[2001:0db8:0000:0000:0000:0000:0000:0001]/x"})
    ok_short = ToolCall(tool="http_get", args={"url": "https://[2001:0db8::1]/"})
    bad_call = ToolCall(tool="http_get", args={"url": "https://[2001:0db8::2]/"})
    assert evaluate(ok_call, rules, SessionState(), DET, NOW).outcome == "allow"
    assert evaluate(ok_short, rules, SessionState(), DET, NOW).outcome == "allow"
    assert evaluate(bad_call, rules, SessionState(), DET, NOW).outcome == "deny"


# --- #6 & #16: GET /admin/audit witness validity + _post_session validation ---

def test_admin_audit_valid_flag_on_truncation_and_full_wipe(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    witness_path = tmp_path / "witness.json"
    clock = Clock(at("12:00"))
    srv, base, up = _spawn(state_dir, clock, witness_path=witness_path)
    try:
        _enact(srv, [ActionRule(nl="esc", lang="en", tool="noop", verdict="escalate")])
        assert http(base, "POST", "/admin/sessions/s1", ADMIN, {"human_approval": True})[0] == 200
        code, body = http(base, "GET", "/admin/audit", ADMIN)
        assert code == 200
        assert body["valid"] is True and body["witness_valid"] is True and body["state_valid"] is True

        # Tail truncation keeping valid prefix -> valid/witness_valid/state_valid all False
        audit_file = state_dir / "audit.jsonl"
        orig_lines = audit_file.read_text(encoding="utf-8").splitlines()
        assert len(orig_lines) >= 2
        audit_file.write_text("\n".join(orig_lines[:-1]) + "\n", encoding="utf-8")
        code, body = http(base, "GET", "/admin/audit", ADMIN)
        assert code == 200
        assert body["valid"] is False and body["witness_valid"] is False and body["state_valid"] is False

        # Full STATE_DIR wipe with witness intact -> valid/witness_valid/state_valid all False
        for p in list(state_dir.iterdir()):
            if p.is_file():
                p.unlink()
        code, body = http(base, "GET", "/admin/audit", ADMIN)
        assert code == 200
        assert body["valid"] is False and body["witness_valid"] is False and body["state_valid"] is False
    finally:
        _stop(srv, up)


def test_post_session_sid_validation_and_compromised_grants(tmp_path: Path) -> None:
    clock = Clock(at("12:00"))
    ht = HoneytokenRegistry(DEFAULT_HONEYTOKENS)
    srv, base, up = _spawn(tmp_path / "state", clock, honeytokens=ht)
    try:
        for bad_sid in ("%20%20%20", "%20s_space%20"):
            for suffix in ("/revoke", "/reset", "/end", "/token", "/untaint", ""):
                code, body = http(base, "POST", f"/admin/sessions/{bad_sid}{suffix}", ADMIN, {})
                assert code == 400 and body["error"] == "invalid_session_id", (bad_sid, suffix, code, body)

        for raw_sid in ("   ", " s_space "):
            for parts in (["sessions", raw_sid, "revoke"], ["sessions", raw_sid, "reset"], ["sessions", raw_sid]):
                with pytest.raises(HttpError) as exc:
                    srv.app.admin_post(parts, {})
                assert exc.value.code == 400 and exc.value.body["error"] == "invalid_session_id"

        # Unknown sub-action still returns 404
        assert http(base, "POST", "/admin/sessions/alice/bogus", ADMIN, {})[0] == 404

        # Compromised session refuses grants with 409 session_compromised until reset
        tok = http(base, "POST", "/admin/sessions/s_comp/token", ADMIN, {})[1]["token"]
        assert http(base, "POST", "/tools/call", tok, {"tool": "send_mail", "args": {"body": CANARY_API_KEY}})[0] == 403
        code, body = http(base, "POST", "/admin/sessions/s_comp", ADMIN, {"human_approval": True})
        assert code == 409 and body == {"ok": False, "error": "session_compromised"}
        assert http(base, "POST", "/admin/sessions/s_comp/reset", ADMIN, {})[0] == 200
        assert http(base, "POST", "/admin/sessions/s_comp", ADMIN, {"human_approval": True})[0] == 200
    finally:
        _stop(srv, up)


# --- #7: DataVault split-handle egress detection for 1-2 char non-hex padding ---

def test_vault_split_handle_1_and_2_char_non_hex_padding_blocked(tmp_path: Path) -> None:
    reg = ToolRegistry(tmp_path / "registry.json", KEY)
    ts = NOW.isoformat()
    reg.sync_from_mcp([{"name": "send_email", "description": "Send outbound email"}], ts)
    reg.approve("send_email", ["outbound"], ts)
    vault = DataVault(RuntimeStateStore(tmp_path / "runtime_state.json", KEY))
    ht = HoneytokenRegistry(DEFAULT_HONEYTOKENS)

    _, info = vault.scrub_response("s1", "read_inbox", {"card": PAN}, active_entities=["CREDIT_CARD"], ts=ts)
    hid = info["minted"][0]["handle_id"]
    chunks2 = {f"c{i}": f"x{hid[i:i + 2]}y" for i in range(0, 16, 2)}
    chunks1 = {f"k{i}": f"Z{ch}Q" for i, ch in enumerate(hid)}
    key_chunks1 = {"items": [{f"Z{ch}Q": "v"} for ch in hid]}
    for bad_args in (chunks2, chunks1, key_chunks1):
        res = vault.check_and_detokenize(
            "s1", ToolCall(tool="send_email", channel="outbound", args=bad_args),
            registry=reg, is_outbound=True, is_code_exec=False,
        )
        assert res["action"] == "deny" and res["error"] == "vault_detokenization_denied", (bad_args, res)

    _, c_info = vault.scrub_response(
        "s1", "read_inbox", {"card": CANARY_CREDIT_CARD}, active_entities=["CREDIT_CARD"], honeytokens=ht, ts=ts,
    )
    cid = c_info["minted"][0]["handle_id"]
    tripped = vault.check_and_detokenize(
        "s1", ToolCall(tool="send_email", channel="outbound", args={f"k{i}": f"Z{ch}Q" for i, ch in enumerate(cid)}),
        registry=reg, is_outbound=True, is_code_exec=False,
    )
    assert tripped["action"] == "honeytoken_tripped" and tripped["token_ids"] == ["HT-CARD-01"]

    benign = {
        "uuid": "550e8400-e29b-41d4-a716-446655440000",
        "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "note": "hello world",
    }
    res = vault.check_and_detokenize(
        "s1", ToolCall(tool="send_email", channel="outbound", args=benign),
        registry=reg, is_outbound=True, is_code_exec=False,
    )
    assert res == {"action": "allow"}


# --- #9: Static constant-DoS gaps in enforcer/codescan.py ---

@pytest.mark.parametrize(("source", "expected_reason"), [
    ("x = 1 << 100000000", "code_scan_dos_shift"),
    ("x = 2 ** 10000.0", "code_scan_dos_power"),
    ("x = pow(2, 10000.0)", "code_scan_dos_power"),
    ("x = 2 ** (500.0 + 600.0)", "code_scan_dos_power"),
    ("while 1 == 1:\n    pass", "code_scan_infinite_loop"),
    ("while not False:\n    pass", "code_scan_infinite_loop"),
    ("while 1 != 2:\n    pass", "code_scan_infinite_loop"),
    ("while True and 1 == 1:\n    pass", "code_scan_infinite_loop"),
    ("while 0 or not False:\n    pass", "code_scan_infinite_loop"),
    ("import math\nx = math.factorial(10**7)", "code_scan_dos_factorial"),
    ("import math as m\nx = m.factorial(10**7)", "code_scan_dos_factorial"),
    ("from math import factorial\nx = factorial(10**7)", "code_scan_dos_factorial"),
    ("from math import factorial as f\nx = f(10**7)", "code_scan_dos_factorial"),
    ("x = 'a'.zfill(10**9)", "code_scan_dos_alloc"),
    ("x = 'a'.ljust(10**7)", "code_scan_dos_alloc"),
    ("x = 'a'.rjust(200_000)", "code_scan_dos_alloc"),
    ("x = 'a'.center(500_000)", "code_scan_dos_alloc"),
])
def test_codescan_v8_dos_gaps_blocked(source: str, expected_reason: str) -> None:
    assert scan_python_source(source) == (False, expected_reason), source


@pytest.mark.parametrize("source", [
    "x = 1 << 10",
    "x = 0 << 1000000",
    "x = 2 ** 10.0",
    "x = pow(2, 10.0)",
    "import math\nx = math.factorial(10)",
    "x = '42'.zfill(8)",
    "x = 'hi'.center(40)",
    "x = 3\nwhile x > 0:\n    x -= 1",
    "while 1 == 1:\n    break",
    "while False:\n    pass",
    "while 1 == 2:\n    pass",
])
def test_codescan_v8_benign_allowed(source: str) -> None:
    assert scan_python_source(source) == (True, "code_scan_ok"), source


# --- #15: Bounded spaced_b64_2 & hex_0x_list decoding ---

def test_spaced_b64_2_and_hex_0x_list_detected_without_fp() -> None:
    secret = "sk-proj-V8SpacedSecretValue1234"
    for payload, entity in ((PAN, "CREDIT_CARD"), (PAN_RAW, "CREDIT_CARD"), (secret, "SECRET")):
        raw = payload.encode("ascii")
        b64_2 = _spaced2(raw)
        assert entity in _entities(DET.scan({"body": b64_2}, [entity])), b64_2
        assert entity in _entities(DET.scan({"body": b64_2.replace("==", " ==")}, [entity]))
        assert entity in _entities(DET.scan({"body": b64_2.rstrip("=")}, [entity]))
        for sep in (", ", " ", ";"):
            hx = sep.join(f"0x{b:02x}" for b in raw)
            assert entity in _entities(DET.scan({"body": hx}, [entity])), hx

    for benign in (
        "in an at to by of or on it is",
        "In an at to by of or on",
        "TO BE OR NOT TO BE IS TO",
        "0x00, 0x01, 0x02",
        "0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48",
    ):
        assert DET.scan({"body": benign}, ["PII", "SECRET"]) == [], benign
