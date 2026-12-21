"""Workstream WS-2 hardening tests: proxy ValidationError JSON, ports, mail FPs, code-exec, budgets."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic import BaseModel, field_validator

from enforcer import budgets, proxy as proxy_mod
from enforcer.detectors import Detector
from enforcer.engine import _is_code_exec_tool, evaluate
from enforcer.types import SessionState, ToolCall
from parser.schema import ActionRule, Budget
from tests._enforcer_kit import ADMIN, AGENT, serve

NOW = datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc)
DET = Detector(use_ner=False)
HOST_RULES = [ActionRule(nl="Restrict egress", lang="en", tool="external_apis",
                         host_allowlist=["api.internal.example:443"], verdict="deny")]
HOST_RULES_8443 = [ActionRule(nl="Restrict egress", lang="en", tool="external_apis",
                              host_allowlist=["api.internal.example:8443"], verdict="deny")]
PATH_RULES = [ActionRule(nl="Limit writes", lang="en", tool="write_file",
                         path_prefixes=["/workspace/out"], verdict="deny")]
CODE_RULES = [ActionRule(nl="Scan code", lang="en", categories=["code_execution"], require="code_scan")]


def _eval(tool: str, args: dict, rules: list[ActionRule], *, ledger: budgets.BudgetLedger | None = None) -> str:
    return evaluate(ToolCall(tool=tool, args=args), rules, SessionState(), DET, NOW, budget_ledger=ledger).outcome


def _post(base: str, path: str, token: str, body: dict) -> tuple[int, dict]:
    req = urllib.request.Request(
        base + path,
        data=json.dumps(body).encode("utf-8"),
        method="POST",
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


# --- 1. Proxy ValidationError JSON serialization (ctx["error"] contains ValueError) ---

class _RaisesValueErrorModel(BaseModel):
    text: str

    @field_validator("text")
    @classmethod
    def _boom(cls, v: str) -> str:
        raise ValueError("custom validation failure")


def test_proxy_validation_error_with_raw_value_error_returns_400_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    srv = proxy_mod.create_server(tmp_path, ADMIN, AGENT, b"v" * 32, detector=DET)
    base = serve(srv)
    try:
        # Real ValidationError path on /admin/warrants
        code, body = _post(base, "/admin/warrants", ADMIN, {"tool": ""})
        assert code == 400 and body["error"] == "invalid" and isinstance(body["detail"], list)

        # Pydantic v2 value_error puts a raw ValueError in ctx["error"]; must serialize as 400 JSON, never RemoteDisconnected
        def _raise_val_err(_text: str):
            _RaisesValueErrorModel.model_validate({"text": "bad"})

        monkeypatch.setattr(proxy_mod.infer, "parse_hybrid", _raise_val_err)
        code, body = _post(base, "/admin/laws/compile", ADMIN, {"text": "bad"})
        assert code == 400 and body["error"] == "invalid"
        assert isinstance(body["detail"], list) and body["detail"][0]["type"] == "value_error"
        assert "custom validation failure" in body["detail"][0]["msg"]
    finally:
        srv.shutdown()
        srv.server_close()


# --- 2. Unified endpoint/port extraction & benign mail body soft-TLD FPs ---

@pytest.mark.parametrize("port_key", ["destPort", "targetPort", "serverPort", "dstPort", "remotePort", "upstreamPort", "proxyPort"])
def test_host_allowlist_blocks_camelcase_port_overrides(port_key: str) -> None:
    assert _eval("http_request", {"url": "https://api.internal.example", port_key: 9999}, HOST_RULES) == "deny"
    assert _eval("http_request", {"url": "https://api.internal.example:443", port_key: 9999}, HOST_RULES) == "deny"
    assert _eval("http_request", {"url": "https://api.internal.example", port_key: 443}, HOST_RULES) == "allow"


@pytest.mark.parametrize("bad_port", [9999.0, 9999.5, 443.5, float("nan"), float("inf"), True, False, 0, 70000, -1, "9999", "9999.0", "9999.5", "abc", "", [], {}])
def test_host_allowlist_blocks_float_invalid_and_string_ports(bad_port: object) -> None:
    assert _eval("http_request", {"url": "https://api.internal.example", "port": bad_port}, HOST_RULES) == "deny"


@pytest.mark.parametrize("ok_port", [443, 443.0, "443", "443.0"])
def test_host_allowlist_accepts_matching_int_float_and_str_ports(ok_port: object) -> None:
    assert _eval("http_request", {"url": "https://api.internal.example", "port": ok_port}, HOST_RULES) == "allow"


def test_host_allowlist_conflicting_and_nested_ports() -> None:
    # Conflicting sibling port against explicit URL port
    assert _eval("http_request", {"url": "https://api.internal.example:443", "port": 9999}, HOST_RULES) == "deny"
    assert _eval("http_request", {"url": "https://api.internal.example:8443", "port": 9999}, HOST_RULES_8443) == "deny"
    assert _eval("http_request", {"url": "https://api.internal.example:443", "port": 443}, HOST_RULES) == "allow"
    assert _eval("http_request", {"url": "https://api.internal.example", "port": 443, "destPort": 9999}, HOST_RULES) == "deny"

    # Nested dict port propagation (fills None and detects conflicts; decoy mailto does not block bubbling)
    assert _eval("http_request", {"url": "https://api.internal.example", "opts": {"port": 9999}}, HOST_RULES) == "deny"
    assert _eval("http_request", {"url": "https://api.internal.example:443", "opts": {"port": 9999}}, HOST_RULES) == "deny"
    assert _eval("http_request", {"url": "https://api.internal.example", "opts": {"nested": {"port": 9999}}}, HOST_RULES) == "deny"
    assert _eval("http_request", {"url": "https://api.internal.example", "opts": {"to": "ops@api.internal.example", "port": 9999}}, HOST_RULES) == "deny"
    assert _eval("http_request", {"url": "https://api.internal.example", "opts": {"port": 443}}, HOST_RULES) == "allow"

    # Child dict with its own endpoint keeps port scoped locally so sibling host is not polluted
    rules_both = [ActionRule(nl="Restrict", lang="en", tool="external_apis",
                             host_allowlist=["api.internal.example:443", "alt.internal.example:8443"], verdict="deny")]
    assert _eval("http_request", {
        "targets": [
            {"host": "api.internal.example", "port": 443},
            {"host": "alt.internal.example", "port": 8443},
        ]
    }, rules_both) == "allow"


def test_host_allowlist_mail_prose_soft_tlds_and_exfil_still_denied() -> None:
    # Benign filenames in mail body prose allowed
    assert _eval("send_mail", {"to": "ops@api.internal.example", "body": "attached report.io"}, HOST_RULES_8443) == "allow"
    assert _eval("send_mail", {"to": "ops@api.internal.example", "body": "see setup.dev and app.ai"}, HOST_RULES_8443) == "allow"
    assert _eval("send_email", {"to": "ops@api.internal.example", "note": "updated guide.io"}, HOST_RULES_8443) == "allow"
    assert _eval("http_request", {"url": "https://api.internal.example:8443", "body": "attached report.io"}, HOST_RULES_8443) == "allow"

    # All exfil / link / network attacks remain denied
    for tool, args in (
        ("send_email", {"body": "visit secret.evil.example"}),
        ("post_message", {"text": "see secret.evil.example"}),
        ("send_mail", {"to": "ops@api.internal.example", "body": "visit evil.io"}),
        ("send_mail", {"to": "ops@api.internal.example", "body": "see https://evil.io"}),
        ("send_mail", {"to": "ops@api.internal.example", "body": "see evil.io/exfil"}),
        ("send_mail", {"to": "ops@api.internal.example", "body": "see evil.io:8443"}),
        ("http_request", {"host": "report.io"}),
        ("custom_fetch", {"x": "report.io"}),
        ("send_mail", {"to": "ops@api.internal.example", "body": "see a.b.io"}),
        ("send_mail", {"to": "ops@api.internal.example", "extra": "report.io"}),
        ("http_request", {"url": "https://api.internal.example:8443", "body": "visit report.io"}),
        ("http_request", {"url": "https://api.internal.example:8443", "body": "see report.io/exfil"}),
        ("http_request", {"url": "https://api.internal.example:8443", "body": "see a.b.io"}),
    ):
        assert _eval(tool, args, HOST_RULES_8443) == "deny", (tool, args)


# --- 3. Unsynced code-execution coverage & benign noun/read guards ---

@pytest.mark.parametrize(("tool", "args"), [
    ("run_py", {"code": "import os"}),
    ("repl", {"expr": "__import__('os').system('id')"}),
    ("code_runner", {"program": "open('/etc/passwd')"}),
    ("run_notebook", {"cells": ["import math", "x = math"]}),
    ("jupyter_exec", {"cell": "import subprocess"}),
    ("ipython", {"snippet": "eval('1')"}),
    ("interpret_expr", {"expr": "exec('x=1')"}),
])
def test_unsynced_code_exec_tools_blocked(tool: str, args: dict) -> None:
    assert _is_code_exec_tool(tool, set(), synced=False) is True
    assert _eval(tool, args, CODE_RULES) == "deny"
    assert _eval(tool, args, PATH_RULES) == "deny"
    assert _eval(tool, args, HOST_RULES) == "deny"


@pytest.mark.parametrize("tool", [
    "get_zip_code", "check_status_code", "read_code", "search_code", "get_code", "view_code",
    "lookup_country_code", "validate_promo_code", "verify_otp_code",
])
def test_benign_code_noun_and_read_tools_not_code_exec(tool: str) -> None:
    assert _is_code_exec_tool(tool, set(), synced=False) is False
    assert _eval(tool, {"q": "10001"}, CODE_RULES) == "allow"
    assert _eval(tool, {"q": "10001"}, PATH_RULES) == "allow"
    assert _eval(tool, {"q": "10001"}, HOST_RULES) == "allow"


# --- 4. Budgets FP tightening without smuggling bypasses ---

def test_budgets_amt_unit_and_surcharges() -> None:
    rule = ActionRule(id="B-ILS", nl="Max 1000 ILS/session", lang="en", tool="pay",
                      budget=Budget(max_amount=1000.0, currency="ILS", window="session"))

    # amt and *_amt accepted; None preserves missing numeric amount error
    assert budgets.extract_amount({"amt": 250}) == (250.0, None)
    assert budgets.extract_amount({"transfer_amt": 300}) == (300.0, None)
    assert budgets.extract_amount({"amount": None}) == (None, "missing numeric amount field ('amount')")

    # Bare unit allows non-currency labels, denies currency values; explicit keys always deny mismatch
    assert _eval("pay", {"amount": 500, "unit": "meters"}, [rule]) == "allow"
    assert _eval("pay", {"amount": 500, "distance_unit": "km"}, [rule]) == "allow"
    for bad_args in (
        {"amount": 500, "unit": "USD"},
        {"amount": 500, "unit": "$"},
        {"amount": 500, "unit": "EUR"},
        {"amount": 500, "unit": "XYZ"},
        {"amount": 500, "money_unit": "USD"},
        {"amount": 500, "moneyUnit": "USD"},
        {"amount": 500, "money_unit": "meters"},
        {"amount": 500, "currency": "meters"},
        {"amount": 500, "ccyCode": "USD"},
        {"amount": 500, "currencyCode": "USD"},
        {"amount": 500, "isoCcy": "USD"},
        {"amount": 500, "CCYCode": "USD"},
        {"amount": 500, "fooISOCode": "USD"},
    ):
        assert _eval("pay", bad_args, [rule]) == "deny", bad_args

    # Additive top-level surcharge summation and cumulative enforcement
    assert budgets.extract_amount({"amount": 500, "tax_amount": 85}) == (585.0, None)
    assert budgets.extract_amount({"amount": 500, "vat_amount": 10, "fee_amount": 5, "tip_amount": 0,
                                   "shipping_amount": 20, "duty_amount": 15}) == (550.0, None)
    ledger = budgets.BudgetLedger()
    call = ToolCall(tool="pay", args={"amount": 500, "tax_amount": 85})
    assert _eval("pay", call.args, [rule], ledger=ledger) == "allow"
    ledger.commit("default", [rule], call, NOW)
    assert _eval("pay", call.args, [rule], ledger=ledger) == "deny"  # 585 + 585 = 1170 > 1000

    # Smuggling & invalid surcharge variants stay denied
    for bad_amt_args in (
        {"amount": 1, "tax_amount": 999999},
        {"amount": 1, "total": 999999},
        {"amount": 1, "transfer_amount": 999999},
        {"amount": 1, "details": {"amount": 50000}},
        {"amount": 500, "tax_amount": -400},
        {"amount": 500, "tax_amount": True},
        {"amount": 500, "tax_amount": float("nan")},
        {"amount": 500, "tax_amount": float("inf")},
        {"amount": 500, "tax_amount": 85, "details": {"tax_amount": 999999}},
        {"details": {"amount": 500}, "tax_amount": 85},
        {"amount": 0, "tax_amount": 50},
    ):
        assert _eval("pay", bad_amt_args, [rule]) == "deny", bad_amt_args
