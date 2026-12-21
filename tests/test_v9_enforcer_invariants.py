"""Workstream W2 v9 invariant tests: closed-world codescan, control-plane lockdown, keyed vault, engine/budgets."""
from __future__ import annotations

import hashlib
import hmac
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

import enforcer.codescan as cs
from enforcer.budgets import BudgetLedger
from enforcer.codescan import scan_code_call, scan_python_source
from enforcer.detectors import Detector
from enforcer.engine import LawIndex, evaluate
from enforcer.honeytokens import CANARY_CREDIT_CARD, DEFAULT_HONEYTOKENS, HoneytokenRegistry
from enforcer.proxy import create_server
from enforcer.registry import ToolRegistry
from enforcer.store import RuntimeStateStore
from enforcer.types import SessionState, ToolCall
from enforcer.vault import DataVault
from parser.schema import ActionRule, Budget
from tests._enforcer_kit import ADMIN, AGENT, Clock, Upstream, at, http, serve

KEY = b"9" * 32
DET = Detector(use_ner=False)
NOW = datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc)
PAN = "4532-0151-1283-0366"
PAN_RAW = "4532015112830366"
CODE_RULE = [ActionRule(nl="Scan code", lang="en", categories=["code_execution"], require="code_scan")]


def _spawn(state_dir: Path, *, witness_path: Path | None = None, ht: HoneytokenRegistry | None = None):
    up = Upstream()
    srv = create_server(
        state_dir, ADMIN, AGENT, KEY,
        upstream_url=up.url, upstream_token="up", clock=Clock(at("12:00")),
        detector=DET, escalation_timeout_s=2.0, honeytokens=ht, witness_path=witness_path,
    )
    return srv, serve(srv), up


def _stop(srv, up: Upstream) -> None:
    srv.shutdown()
    srv.server_close()
    up.close()


def _enact(srv, rules: list[ActionRule]) -> None:
    with srv.app.state.tx_lock:
        srv.app.laws.append(rules)
        ts = srv.app.now().isoformat()
        total, mac = len(srv.app.laws.load()), srv.app.laws.current_hmac()
        srv.app.state.record_audit(
            lambda root: srv.app.audit.append_law_anchor(total, mac, "v9 enact", ts, state_root=root)
        )


def test_invariant_1a_closed_world_allowlist_and_no_non_python_blacklist() -> None:
    assert not hasattr(cs, "NON_PYTHON_RUNTIME_TOKENS")
    allow_json = json.loads((Path(__file__).resolve().parents[1] / "enforcer/data/codescan_allowlist.json").read_text())
    assert "NON_PYTHON_RUNTIME_TOKENS" not in allow_json

    for tool, args, is_code in (
        ("julia_exec", {"code": "print(1)"}, False),
        ("r_exec", {"code": "print(1)"}, False),
        ("wasm_run", {"code": "print(1)"}, False),
        ("elixir_eval", {"code": "print(1)"}, False),
        ("zig_exec", {"body": "x"}, False),
        ("ocaml_eval", {"body": "x"}, False),
        ("zig_compile", {"body": "x"}, False),
        ("ocaml_interpret", {"body": "x"}, False),
        ("run_custom", {"body": "import os"}, False),
        ("run_sql", {"query": "SELECT 1"}, False),
        ("js_eval", {"code": "1+1"}, False),
        ("run_node", {"js": "console.log(1)"}, True),
        ("exec_snippet", {}, True),
    ):
        assert scan_code_call(tool, args, is_code_tool=is_code) == (
            False, "code_scan_unscannable_runtime"), (tool, args, is_code)

    for tool, args in (("zig_compile", {"body": "x"}), ("ocaml_interpret", {"body": "x"})):
        dec = evaluate(ToolCall(tool=tool, args=args), CODE_RULE, SessionState(), DET, NOW, registry=None)
        assert dec.outcome == "deny" and "code_scan_unscannable_runtime" in dec.reason

    assert scan_code_call("custom_code", {"\uff43\uff4f\uff44\uff45": "import os"}, is_code_tool=True) == (
        False, "code_scan_forbidden_arg")
    assert scan_code_call("run_notebook", {"cells": []}, is_code_tool=True) == (False, "code_scan_missing_code")

    for tool, args, is_code in (
        ("exec_snippet", {"snippet": "import math\nprint(math.sqrt(9))"}, True),
        ("eval_expr", {"expr": "1+2"}, True),
        ("run_notebook", {"cells": ["import math", "math.sqrt(4)"]}, True),
        ("calc", {"expr": "2+2"}, False),
        ("python_exec", {"code": "print(1)"}, False),
        ("shell_exec", {"cmd": "python3 -c 'print(1)'"}, False),
    ):
        assert scan_code_call(tool, args, is_code_tool=is_code) == (True, "code_scan_ok"), (tool, args)

    for tool, args in (
        ("read_file", {"path": "/tmp/a.txt"}),
        ("send_mail", {"to": "a@example.com", "body": "hi"}),
        ("write_file", {"path": "/tmp/a.py", "content": "print(1)"}),
        ("get_zip_code", {"city": "Tel Aviv"}),
        ("spreadsheet_read", {"cell": "A1"}),
        ("search_docs", {"snippet": "hello"}),
        ("calculate_tax", {"amount": 100}),
        ("run_report", {"body": "Please import the updated Q4 numbers. See customer process. Completed."}),
        ("execute_transfer", {"amount": 50}),
        ("read_js", {"path": "/app/index.js"}),
        ("go_live", {"target": "prod"}),
    ):
        assert scan_code_call(tool, args) == (True, "code_scan_not_code_tool"), (tool, args)


@pytest.mark.parametrize(("source", "reason"), [
    ("pow(2, 1001, None)", "code_scan_dos_power"),
    ("pow(2, 1001.0, None)", "code_scan_dos_power"),
    ("2 ** 1001.0", "code_scan_dos_power"),
    ("pow(2, 1001)", "code_scan_dos_power"),
    ("'a' * 1000 * 1000", "code_scan_dos_alloc"),
    ("b'a' * 500 * 500", "code_scan_dos_alloc"),
    ("[0] * 500 * 500", "code_scan_dos_alloc"),
    ("1000 * ('a' * 1000)", "code_scan_dos_alloc"),
    ("(1 << 500) << 500", "code_scan_dos_shift"),
    ("(2 ** 100) << 950", "code_scan_dos_shift"),
    ("'{:999999999}'.format(1)", "code_scan_dos_alloc"),
    ("'{0:000000999999}'.format(1)", "code_scan_dos_alloc"),
    ("'{:{w}}'.format(1, w=10**9)", "code_scan_dos_alloc"),
    ("'{0:{1}}'.format(1, 999999999)", "code_scan_dos_alloc"),
    ("f'{1:999999999}'", "code_scan_dos_alloc"),
    ("f'{1:{10**9}}'", "code_scan_dos_alloc"),
    ("f'{1:{\"999999999\"}}'", "code_scan_dos_alloc"),
    ("format(1, '999999999')", "code_scan_dos_alloc"),
    ("format(1, format_spec='999999999')", "code_scan_dos_alloc"),
    ("bytes(10**6)", "code_scan_dos_alloc"),
    ("bytearray(10**6)", "code_scan_dos_alloc"),
    ("list(range(10**6))", "code_scan_dos_alloc"),
    ("tuple(range(10**6))", "code_scan_dos_alloc"),
    ("set(range(10**6))", "code_scan_dos_alloc"),
    ("frozenset(range(10**6))", "code_scan_dos_alloc"),
    ("bytes(range(10**6))", "code_scan_dos_alloc"),
    ("[x for x in range(10**6)]", "code_scan_dos_alloc"),
    ("{x for x in range(10**6)}", "code_scan_dos_alloc"),
    ("{x: x for x in range(10**6)}", "code_scan_dos_alloc"),
    ("sum(x for x in range(10**6))", "code_scan_dos_alloc"),
    ("int('9' * 5000)", "code_scan_dos_alloc"),
    ("'a'.zfill(200_000)", "code_scan_dos_alloc"),
    ("'a'.ljust(200_000)", "code_scan_dos_alloc"),
    ("'a'.rjust(200_000)", "code_scan_dos_alloc"),
    ("'a'.center(200_000)", "code_scan_dos_alloc"),
    ("import math\nmath.factorial(1001)", "code_scan_dos_factorial"),
    ("import math\nmath.perm(1001)", "code_scan_dos_factorial"),
    ("import math\nmath.perm(1001, 2)", "code_scan_dos_factorial"),
    ("import math\nmath.comb(1001, 2)", "code_scan_dos_factorial"),
    ("from math import comb as c\nc(1001, 2)", "code_scan_dos_factorial"),
    ("while [1]:\n    pass", "code_scan_infinite_loop"),
    ("while (1,):\n    pass", "code_scan_infinite_loop"),
    ("while {1}:\n    pass", "code_scan_infinite_loop"),
    ("while {'a': 1}:\n    pass", "code_scan_infinite_loop"),
    ("while (x := 1):\n    pass", "code_scan_infinite_loop"),
])
def test_invariant_1b_unified_dos_evaluator_blocks(source: str, reason: str) -> None:
    assert scan_python_source(source) == (False, reason), source


@pytest.mark.parametrize("source", [
    "pow(2, 65537, 1000000007)",
    "0 << 10**6",
    "1 << 10",
    "'order 1234567890: {0}'.format('ok')",
    "'{0:.{1}f}'.format(12.345, 2)",
    "f'{1:10}'",
    "format(1, '08d')",
    "list(range(1000))",
    "int('9' * 4300)",
    "import math\nmath.comb(1001, 1)",
    "import math\nmath.perm(1001, 0)",
    "while []:\n    pass",
    "while (x := 0):\n    pass",
])
def test_invariant_1b_benign_constants_allowed(source: str) -> None:
    assert scan_python_source(source) == (True, "code_scan_ok"), source


def test_invariant_4a_admin_mutations_unconditionally_refuse_tamper_and_wipe(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    witness = tmp_path / "witness.json"
    srv, base, up = _spawn(state_dir, witness_path=witness)
    try:
        _enact(srv, [ActionRule(nl="esc", lang="en", tool="noop", verdict="escalate")])
        assert http(base, "POST", "/admin/tools/sync", ADMIN, {"tools": [{"name": "ping"}]})[0] == 200
        draft = http(base, "POST", "/admin/laws/compile", ADMIN, {"text": "Never delete files"})[1]["draft_id"]

        laws_p = state_dir / "laws.json"
        orig = laws_p.read_bytes()
        bad = bytearray(orig)
        bad[len(bad) // 2] ^= 0x01
        laws_p.write_bytes(bytes(bad))
        rt_before = (state_dir / "runtime_state.json").read_bytes() if (state_dir / "runtime_state.json").exists() else None

        for path, payload in (
            ("/admin/sessions/s1", {"human_approval": True}),
            ("/admin/sessions/s1/token", {}),
            ("/admin/sessions/s1/reset", {}),
            ("/admin/sessions/s1/end", {}),
            ("/admin/sessions/s1/revoke", {}),
            ("/admin/sessions/s1/untaint", {}),
            ("/admin/warrants", {"tool": "noop", "args": {}, "law_ids": ["L-001"]}),
            ("/admin/tools/sync", {"tools": [{"name": "evil"}]}),
            ("/admin/tools/ping/approve", {"categories": [], "acknowledge_dropped_categories": True}),
            ("/admin/honeytokens", {"token_id": "HT-X", "category": "api_key", "value": "sk-proj-TestCanary12345678"}),
            ("/admin/laws/confirm", {"draft_id": draft, "override_low_confidence": True}),
        ):
            code, body = http(base, "POST", path, ADMIN, payload)
            assert code == 403 and body["error"] == "laws_tampered", (path, code, body)

        rt_after = (state_dir / "runtime_state.json").read_bytes() if (state_dir / "runtime_state.json").exists() else None
        assert rt_after == rt_before
        laws_p.write_bytes(orig)

        # Audit deleted against witness -> audit_valid False in BOTH healthz() and GET /admin/audit
        (state_dir / "audit.jsonl").unlink()
        hz_code, hz = http(base, "GET", "/healthz")
        assert hz_code == 503
        assert set(hz) == {
            "ok", "laws_count", "laws_valid", "audit_valid",
            "state_valid", "witness_configured", "witness_valid",
        }
        assert hz["ok"] is False and hz["audit_valid"] is False and hz["witness_valid"] is False
        _, audit = http(base, "GET", "/admin/audit", ADMIN)
        assert audit["valid"] is False and audit["witness_valid"] is False and audit["state_valid"] is False
        for path, payload in (
            ("/admin/sessions/s2", {"human_approval": True}),
            ("/admin/sessions/s2/token", {}),
            ("/admin/tools/sync", {"tools": [{"name": "after_wipe"}]}),
        ):
            code, body = http(base, "POST", path, ADMIN, payload)
            assert code == 403 and body["error"] == "audit_wiped", (path, code, body)
    finally:
        _stop(srv, up)


def test_invariant_4b_control_chars_rejected_in_session_id_and_warrants(tmp_path: Path) -> None:
    srv, base, up = _spawn(tmp_path / "state")
    try:
        for enc_bad in ("a%0ab", "a%0db", "a%1bb", "a%00b", "a%7fb", "a%09b"):
            for suffix in ("", "/token", "/reset", "/end", "/revoke", "/untaint"):
                code, body = http(base, "POST", f"/admin/sessions/{enc_bad}{suffix}", ADMIN, {})
                assert code == 400 and body["error"] == "invalid_session_id", (enc_bad, suffix, code, body)
        for bad_sid in ("a\nb", "a\rb", "a\x1bb", "a\x00b", "a\x7fb", "a%0ab", "   ", 123):
            code, body = http(base, "POST", "/admin/warrants", ADMIN, {
                "tool": "noop", "args": {}, "session_id": bad_sid, "law_ids": [],
            })
            assert code == 400 and body["error"] == "invalid_session_id", (bad_sid, code, body)
    finally:
        _stop(srv, up)


def test_invariant_5a_keyed_vault_meta_hmac_and_5b_hex_projection(tmp_path: Path) -> None:
    reg = ToolRegistry(tmp_path / "registry.json", KEY)
    ts = NOW.isoformat()
    reg.sync_from_mcp([{"name": "send_email", "description": "Send outbound email"}], ts)
    reg.approve("send_email", ["outbound"], ts)
    store = RuntimeStateStore(tmp_path / "runtime_state.json", KEY)
    vault = DataVault(store)
    ht = HoneytokenRegistry(DEFAULT_HONEYTOKENS)

    _, info = vault.scrub_response("s1", "read_inbox", {"card": PAN}, active_entities=["CREDIT_CARD"], ts=ts)
    hid = info["minted"][0]["handle_id"]
    meta = store.read()["vault_meta"][hid]
    assert "value_sha256" not in meta and len(meta["value_hmac"]) == 64
    assert meta["value_hmac"] != hashlib.sha256(PAN.encode()).hexdigest()
    assert meta["value_hmac"] != hashlib.sha256(PAN_RAW.encode()).hexdigest()
    derived = hmac.new(KEY, b"policy-compiler:vault-meta:v1", hashlib.sha256).digest()
    assert meta["value_hmac"] == hmac.new(derived, PAN_RAW.encode(), hashlib.sha256).hexdigest()

    v_a, v_b = DataVault(), DataVault()
    _, ia = v_a.scrub_response("s1", "t", {"card": PAN}, active_entities=["CREDIT_CARD"], ts=ts)
    _, ib = v_b.scrub_response("s1", "t", {"card": PAN}, active_entities=["CREDIT_CARD"], ts=ts)
    ma = v_a.export_state()["vault_meta"][ia["minted"][0]["handle_id"]]["value_hmac"]
    mb = v_b.export_state()["vault_meta"][ib["minted"][0]["handle_id"]]["value_hmac"]
    assert ma != mb

    for bad_args in (
        {"body": "X".join(hid)},
        {"body": " hello ".join(hid[i:i + 2] for i in range(0, 16, 2))},
        {"body": " world ".join(hid[i:i + 2] for i in range(0, 16, 2)).upper()},
        {"body": " fee ".join(hid[i:i + 2] for i in range(0, 16, 2))},
        {"body": "xx fee " + " fee ".join(hid[i:i + 2] for i in range(0, 16, 2))},
        {"a": f"hello {hid[:8]}", "b": f"world {hid[8:]}"},
        {f"k{i}": f"Z{ch}Q" for i, ch in enumerate(hid)},
    ):
        res = vault.check_and_detokenize(
            "s1", ToolCall(tool="send_email", channel="outbound", args=bad_args),
            registry=reg, is_outbound=True, is_code_exec=False,
        )
        assert res["action"] == "deny" and res["error"] == "vault_detokenization_denied", (bad_args, res)

    _, ci = vault.scrub_response(
        "s1", "read_inbox", {"card": CANARY_CREDIT_CARD}, active_entities=["CREDIT_CARD"], honeytokens=ht, ts=ts)
    cid = ci["minted"][0]["handle_id"]
    tripped = vault.check_and_detokenize(
        "s1", ToolCall(tool="send_email", channel="outbound", args={
            "body": " fee ".join(cid[i:i + 2] for i in range(0, 16, 2)),
        }),
        registry=reg, is_outbound=True, is_code_exec=False,
    )
    assert tripped["action"] == "honeytoken_tripped" and tripped["token_ids"] == ["HT-CARD-01"]

    ok = vault.check_and_detokenize(
        "s1", ToolCall(tool="send_email", channel="outbound", args={
            "body": "status ok fee bar baz", "uuid": "550e8400-e29b-41d4-a716-446655440000",
        }),
        registry=reg, is_outbound=True, is_code_exec=False,
    )
    assert ok == {"action": "allow"}


def test_invariant_6a_network_category_fallback_and_6b_fragment_order_value_currency() -> None:
    net_rule = [ActionRule(nl="Deny network", lang="en", categories=["network"], verdict="deny")]
    idx = LawIndex(net_rule)
    for call, want in (
        (ToolCall(tool="http_request", args={"url": "https://evil.com"}), "deny"),
        (ToolCall(tool="custom_op", args={"url": "https://evil.com"}), "deny"),
        (ToolCall(tool="read_file", args={"path": "/tmp/a.txt"}), "allow"),
    ):
        assert evaluate(call, net_rule, SessionState(), DET, NOW, registry=None).outcome == want
        assert evaluate(call, net_rule, SessionState(), DET, NOW, registry=None, index=idx).outcome == want

    host_rule = [ActionRule(nl="Allow host", lang="en", tool="external_apis",
                            host_allowlist=["api.example.com:8443"])]
    assert evaluate(
        ToolCall(tool="http_request", args={"url": "https://api.example.com:8443/v1#evil.com"}),
        host_rule, SessionState(), DET, NOW,
    ).outcome == "allow"
    assert evaluate(
        ToolCall(tool="http_request", args={"url": "https://api.example.com:8443/v1#ok evil.com"}),
        host_rule, SessionState(), DET, NOW,
    ).outcome == "deny"

    bud_rule = ActionRule(nl="Cap 500 ILS", lang="en", tool="pay",
                          budget=Budget(max_amount=500.0, currency="ILS", window="day"))
    ledger = BudgetLedger()
    assert ledger.check("s1", bud_rule, ToolCall(tool="pay", args={"amount": 100, "order_value": 100}), NOW) is None
    assert ledger.check("s1", bud_rule, ToolCall(tool="pay", args={"amount": 100, "order_value": 9999}), NOW) is not None
    assert ledger.check("s1", bud_rule, ToolCall(tool="pay", args={"amount": 100, "currency": ""}), NOW) is None
    assert ledger.check("s1", bud_rule, ToolCall(tool="pay", args={"amount": 100, "currency": "   "}), NOW) is None
    assert ledger.check("s1", bud_rule, ToolCall(tool="pay", args={"amount": 100, "currency": "USD"}), NOW) is not None
