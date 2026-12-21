"""Regression invariants for OpenShell export, module input guards, and static style gates.

Uses only Python stdlib and pytest (no optional third-party parsing or fuzzing libraries).
"""
from __future__ import annotations

import ast
import io
import json
import math
import tokenize
from pathlib import Path

import pytest

import chat_ui
from enforcer import mcp_plugin, registry, types, warrants, window
from parser import export_openshell as eo
from parser import lang_packs
from parser.schema import ActionRule, Budget

ROOT = Path(__file__).resolve().parent.parent
OWNED_FILES = (
    "parser/export_openshell.py",
    "parser/lang_packs.py",
    "parser/lang_router.py",
    "parser/categories.py",
    "parser/model_pins.py",
    "enforcer/mcp_plugin.py",
    "enforcer/registry.py",
    "enforcer/warrants.py",
    "enforcer/window.py",
    "enforcer/types.py",
    "chat_ui.py",
)


def test_openshell_ipv6_always_bracketed_in_allowlists_and_yaml():
    rules = [
        ActionRule(
            id="L-001",
            nl="Allow IPv6 loopback",
            lang="en",
            tool="external_apis",
            host_allowlist=["::1", "[2001:0db8::1]"],
        ),
        ActionRule(
            id="L-002",
            nl="Also allow IPv6 loopback",
            lang="en",
            tool="external_apis",
            host_allowlist=["[::1]", "2001:db8::1"],
        ),
    ]
    doc = eo.build(rules)["sandbox"]["egress"]
    assert doc["allow_hosts"] == ["[2001:db8::1]", "[::1]"]
    assert doc["rules"][0]["host_allowlist"] == ["[2001:db8::1]", "[::1]"]
    yml = eo.to_openshell_yaml(rules)
    assert 'allow_hosts: ["[2001:db8::1]", "[::1]"]' in yml

    cond_rules = [
        ActionRule(
            id="L-003",
            nl="IPv6 during business hours",
            lang="en",
            tool="external_apis",
            host_allowlist=["2001:db8::1", "[::1]:8443"],
            require="time_window",
            allowed_hours=("08:00", "18:00"),
        ),
    ]
    cond_doc = eo.build(cond_rules)["sandbox"]["egress"]
    assert cond_doc["allow_hosts"] == []
    assert cond_doc["conditional_allow_hosts"] == ["[2001:db8::1]", "[::1]:8443"]


def test_openshell_disjoint_unconditional_host_and_path_conflicts():
    host_rules = [
        ActionRule(id="L-001", nl="Only a", lang="en", tool="external_apis", host_allowlist=["a.example"]),
        ActionRule(id="L-002", nl="Only b", lang="en", tool="external_apis", host_allowlist=["b.example"]),
    ]
    egress = eo.build(host_rules)["sandbox"]["egress"]
    assert egress["allow_hosts"] == []
    assert egress["egress_conflicts"] == [{
        "law_ids": ["L-001", "L-002"],
        "hosts": ["a.example", "b.example"],
        "reason": "unsatisfiable: empty intersection across unconditional host_allowlist rules",
    }]

    path_rules = [
        ActionRule(id="L-003", nl="Write out", lang="en", tool="write_file", path_prefixes=["/workspace/out"]),
        ActionRule(id="L-004", nl="Write out2", lang="en", tool="write_file", path_prefixes=["/workspace/out2"]),
        ActionRule(id="L-005", nl="Read in", lang="en", tool="read_file", path_prefixes=["/workspace/in"]),
        ActionRule(id="L-006", nl="Read tmp", lang="en", tool="read_file", path_prefixes=["/tmp"]),
    ]
    fs = eo.build(path_rules)["sandbox"]["filesystem"]
    assert fs["write"]["allow_prefixes"] == []
    assert fs["write"]["path_conflicts"] == [{
        "law_ids": ["L-003", "L-004"],
        "prefixes": ["/workspace/out", "/workspace/out2"],
        "reason": "unsatisfiable: empty intersection across unconditional path_prefixes rules",
    }]
    assert fs["read"]["allow_prefixes"] == []
    assert fs["read"]["path_conflicts"] == [{
        "law_ids": ["L-005", "L-006"],
        "prefixes": ["/tmp", "/workspace/in"],
        "reason": "unsatisfiable: empty intersection across unconditional path_prefixes rules",
    }]


def test_openshell_mixed_disjoint_unconditional_records_both_conflicts():
    rules = [
        ActionRule(id="L-001", nl="Only a", lang="en", tool="external_apis", host_allowlist=["a.example"]),
        ActionRule(id="L-002", nl="Only b", lang="en", tool="external_apis", host_allowlist=["b.example"]),
        ActionRule(
            id="L-003",
            nl="Conditional a",
            lang="en",
            tool="external_apis",
            host_allowlist=["a.example"],
            require="human_approval",
        ),
    ]
    egress = eo.build(rules)["sandbox"]["egress"]
    assert egress["allow_hosts"] == []
    assert "conditional_allow_hosts" not in egress
    reasons = [c["reason"] for c in egress["egress_conflicts"]]
    assert "unsatisfiable: empty intersection across unconditional host_allowlist rules" in reasons
    assert "unsatisfiable: empty intersection with unconditional host_allowlist" in reasons


def test_openshell_scalar_non_finite_and_budget_floats():
    assert eo._scalar(float("nan")) == '"nan"'
    assert eo._scalar(float("inf")) == '"inf"'
    assert eo._scalar(float("-inf")) == '"-inf"'
    assert eo._scalar(1e16) == "1.0e+16"
    assert eo._scalar(-1e-5) == "-1.0e-05"
    assert eo._scalar(0.5) == "0.5"
    rule = ActionRule(
        id="L-001",
        nl="Budget: 1e309 # comment\n---",
        lang="en",
        tool="wire_transfer",
        budget=Budget(max_amount=1e16, currency="USD", window="day"),
    )
    yml = eo.to_openshell_yaml([rule])
    assert "max_amount: 1.0e+16" in yml
    assert "Budget: 1e309 # comment\\u000a---" in yml


def test_warrants_reject_non_finite_timestamps():
    auth = warrants.WarrantAuthority(b"k" * 32)
    call = types.ToolCall(tool="wire_transfer", args={"amount": 1}, session_id="s1")
    digest = "a" * 64
    for bad_ts in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite"):
            auth.issue(call, digest, ["L-1"], "E-1", now_ts=bad_ts, ttl_s=60.0)

    first = auth.issue(call, digest, ["L-1"], "E-1", now_ts=1000.0, ttl_s=60.0)
    auth.verify_and_consume(first, digest, now_ts=1010.0)
    second = auth.issue(call, digest, ["L-1"], "E-2", now_ts=1000.0, ttl_s=60.0)
    for bad_ts in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(warrants.WarrantError) as exc_info:
            auth.verify_and_consume(second, digest, now_ts=bad_ts)
        assert exc_info.value.code == "warrant_invalid"
    # Previous spent warrant must remain recorded after rejected non-finite verify attempts.
    with pytest.raises(warrants.WarrantError) as replay_exc:
        auth.verify_and_consume(first, digest, now_ts=1015.0)
    assert replay_exc.value.code == "warrant_replayed"


def test_window_ignores_non_finite_timestamps():
    sw = window.SessionWindow()
    sw.record("s1", ["4111 1111 1111 1111"], 100.0)
    sw.record("s1", ["5555 5555"], float("nan"))
    assert sw.candidates("s1", ["2222 2222"], float("nan")) == []
    assert sw.candidates("s1", ["2222 2222"], float("inf")) == []
    assert sw.candidates("s1", ["2222 2222"], 101.0)


def test_mcp_plugin_strict_jsonrpc_and_missing_proc_error():
    class StubHandler:
        def tools_call(self, body, bound_session="default"):
            return 200, {"decision": "allow", "tool": body["tool"], "session_id": bound_session}

    handler = StubHandler()
    bool_resp = mcp_plugin.handle_jsonrpc({"jsonrpc": "2.0", "id": True, "method": "ping"}, handler)
    assert bool_resp is not None and bool_resp["error"]["code"] == -32600

    for bad_args in ("bad", [1, 2], 42):
        resp = mcp_plugin.handle_jsonrpc(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "read_file", "arguments": bad_args}},
            handler,
        )
        assert resp is not None and resp["error"]["code"] == -32602

    for bad_meta in ([], "", 0):
        resp = mcp_plugin.handle_jsonrpc(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "read_file", "_meta": bad_meta}},
            handler,
        )
        assert resp is not None and resp["error"]["code"] == -32602

    client = mcp_plugin.UpstreamMCPClient(cmd="echo ok")
    with pytest.raises(mcp_plugin.UpstreamMCPError) as send_exc:
        client._send_locked({"jsonrpc": "2.0", "method": "ping"})
    assert send_exc.value.code == "upstream_unreachable"
    with pytest.raises(mcp_plugin.UpstreamMCPError) as ex_exc:
        client._exchange_locked("ping", {})
    assert ex_exc.value.code == "upstream_unreachable"


def test_registry_rejects_falsy_non_dict_schema_and_annotations(tmp_path: Path):
    reg = registry.ToolRegistry(tmp_path / "reg.json", b"k" * 32)
    with pytest.raises(ValueError, match="objects"):
        reg.sync_from_mcp([{"name": "ok", "annotations": []}], "2026-12-21T00:00:00Z")
    with pytest.raises(ValueError, match="objects"):
        reg.sync_from_mcp([{"name": "ok", "input_schema": []}], "2026-12-21T00:00:00Z")
    with pytest.raises(ValueError, match="objects"):
        reg.sync_from_mcp([{"name": "ok", "inputSchema": ""}], "2026-12-21T00:00:00Z")


def test_lang_packs_rejects_non_string_and_unhashable_enabled(tmp_path: Path):
    cfg = tmp_path / "lang_config.json"
    for payload in ({"enabled": [{}]}, {"enabled": [123]}, {"enabled": "en"}):
        cfg.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError):
            lang_packs.load_config(cfg)


def test_tool_call_control_char_policy_preserved():
    assert types.ToolCall(tool="read\tfile").tool == "read\tfile"
    assert types.ToolCall(tool="read\u200bfile").tool == "read\u200bfile"
    for ch in ("\n", "\r", "\x00", "\x7f", "\u2028", "\u2029", "\ufeff"):
        with pytest.raises(ValueError):
            types.ToolCall(tool=f"a{ch}b")
    for ch in ("\t", "\u200b", "/", "\n", "\r", "\x00", "\x7f", "\u2028", "\u2029"):
        with pytest.raises(ValueError):
            types.ToolCall(tool="read_file", session_id=f"s{ch}1")


def test_chat_ui_probe_proxy_rejects_non_http_schemes():
    assert chat_ui._probe_proxy("file:///etc/passwd") is False
    assert chat_ui._probe_proxy("ftp://127.0.0.1:8095") is False
    assert chat_ui._probe_proxy("not-a-url") is False


def test_owned_files_readability_gate():
    compound = (
        ast.FunctionDef,
        ast.AsyncFunctionDef,
        ast.ClassDef,
        ast.If,
        ast.For,
        ast.AsyncFor,
        ast.While,
        ast.With,
        ast.AsyncWith,
        ast.Try,
        ast.ExceptHandler,
    )
    violations: list[str] = []
    for rel in OWNED_FILES:
        path = ROOT / rel
        src = path.read_text(encoding="utf-8")
        for idx, line in enumerate(src.splitlines(), 1):
            if "# noqa" in line:
                violations.append(f"{rel}:{idx}: # noqa")
            if len(line) > 120:
                violations.append(f"{rel}:{idx}: len={len(line)} > 120")
        if "globals().update" in src:
            violations.append(f"{rel}: globals().update")
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.OP and tok.string == ";":
                violations.append(f"{rel}:{tok.start[0]}: semicolon")
        tree = ast.parse(src, str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import) and len(node.names) > 1:
                violations.append(f"{rel}:{node.lineno}: comma import")
            if isinstance(node, compound) and node.body and node.body[0].lineno == node.lineno:
                violations.append(f"{rel}:{node.lineno}: one-line compound block")
            if isinstance(node, ast.NamedExpr):
                violations.append(f"{rel}:{node.lineno}: walrus")
            if rel.startswith("parser/") and isinstance(node, ast.Lambda):
                violations.append(f"{rel}:{node.lineno}: lambda")
    assert not violations, "\n".join(violations)
    assert math.isfinite(1.0)


def test_openshell_export_deny_always_beats_escalate() -> None:
    from parser import export_openshell
    from parser.schema import ActionRule

    r_deny = ActionRule(
        id="L-2", nl="deny ext api w/o flag", lang="en",
        tool="external_apis", require="approval_flag", verdict="deny",
    )
    for r_esc in (
        ActionRule(id="L-1", nl="escalate upload", lang="en", tool="upload_files", scope="all_outbound", verdict="escalate"),
        ActionRule(
            id="L-1", nl="escalate api", lang="en",
            tool="external_apis", host_allowlist=["api.internal.example"], verdict="escalate",
        ),
    ):
        doc = export_openshell.build([r_esc, r_deny])
        assert doc["sandbox"]["egress"]["default"] == "deny_without_approval"

