"""Targeted v3 minimalism & lazy-testgen tests for Workstream C."""
from __future__ import annotations

import ast
import json
import sys
import threading
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pytest

from enforcer import budgets, engine
from enforcer.proxy import create_server
from enforcer.types import ToolCall
from parser import normalize, schema

REPO = Path(__file__).resolve().parent.parent
ADMIN = "admin-v3-tok"
AGENT = "agent-v3-tok"
KEY = b"v3-test-hmac-key"


def _get(port: int, path: str, token: str = ADMIN) -> tuple[int, dict]:
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers={"Authorization": f"Bearer {token}"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def test_server_has_no_top_level_testgen_import():
    src = (REPO / "enforcer" / "http_server.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Import):
            assert all(alias.name != "enforcer.testgen" for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "enforcer.testgen"
    nested = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module == "enforcer.testgen"
    ]
    assert len(nested) == 1
    assert any(
        isinstance(fn, ast.FunctionDef) and fn.name == "_export_tests" and nested[0] in list(ast.walk(fn))
        for fn in ast.walk(tree)
    )


def test_export_tests_200_and_501_when_testgen_absent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    srv = create_server(tmp_path, ADMIN, AGENT, KEY)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        port = srv.server_address[1]
        code, body = _get(port, "/admin/laws/export-tests")
        assert code == 200
        assert body["valid"] is True
        assert isinstance(body["pytest_code"], str) and body["pytest_code"]

        monkeypatch.setitem(sys.modules, "enforcer.testgen", None)
        code, body = _get(port, "/admin/laws/export-tests")
        assert code == 501
        assert body == {"error": "testgen_unavailable"}
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5)


def test_budgets_reuses_parser_curr_map_for_hebrew_shekel():
    assert budgets._CURR_MAP is normalize._CURR_MAP
    assert budgets._check_currency({"currency": "שקל"}, "ILS") is None
    assert budgets._check_currency({"currency": "שקלים"}, "ILS") is None
    err = budgets._check_currency({"currency": "דולר"}, "ILS")
    assert err is not None and "currency mismatch" in err
    rule = schema.ActionRule(
        id="L-BUD", nl="Max 500 ILS per session", lang="en", tool="wire_transfer",
        budget=schema.Budget(max_amount=500, currency="ILS", window="session"),
    )
    ledger = budgets.BudgetLedger()
    now = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
    assert ledger.check("s1", rule, ToolCall(tool="wire_transfer", args={"amount": 100, "currency": "שקל"}), now) is None
    assert ledger.check("s1", rule, ToolCall(tool="wire_transfer", args={"amount": 100, "currency": "דולר"}), now) is not None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("api.example.com", ("api.example.com", "default")),
        ("API.Example.COM.:443", ("api.example.com", 443)),
        ("api.example.com:*", ("api.example.com", "*")),
        ("[::1]", ("::1", "default")),
        ("[::1]:8080", ("::1", 8080)),
        ("localhost:80", ("localhost", 80)),
    ],
)
def test_engine_allow_entry_matches_schema_norm_host_entry(raw: str, expected: tuple[str, str | int]):
    norm = schema._norm_host_entry(raw)
    assert isinstance(norm, str) and norm
    assert engine._parse_allow_entry(raw) == expected


@pytest.mark.parametrize("raw", ["", "   ", "api.example.com:0", "api.example.com:70000", "api.example.com:abc", "bad host"])
def test_engine_allow_entry_rejects_what_schema_rejects(raw: str):
    with pytest.raises(ValueError):
        schema._norm_host_entry(raw)
    assert engine._parse_allow_entry(raw) is None
