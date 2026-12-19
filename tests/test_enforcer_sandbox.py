"""Headless tests for the Enforcer Sandbox controller (enforcer/sandbox.py) and Admin CLI (chat_ui.py)."""
from __future__ import annotations

import json
import os
import re
import threading
import time

import pytest

import chat_ui
from enforcer.sandbox import PRESETS, SandboxClient


@pytest.fixture
def sandbox():
    c = SandboxClient(use_presidio=False)
    yield c
    c.close()


def test_sandbox_embedded_lifecycle_and_clock(sandbox: SandboxClient):
    s, hz, _ = sandbox.healthz()
    assert s == 200 and hz["ok"] is True and hz["laws_valid"] is True

    # Compile + confirm time-window upload rule
    s, comp, _ = sandbox.compile_law("dont upload files to 3rd party websites in between 14:00 to 16:00")
    assert s == 200 and comp["result"]["rules"]
    s, cf, _ = sandbox.confirm_law(comp["draft_id"], override_low_confidence=True)
    assert s == 200 and cf["total"] == 1

    # Simulated clock inside blocked window -> deny; outside -> allow
    upload = next(p for name, p in PRESETS if "upload" in name.lower())
    assert sandbox.set_time_hhmm("15:00") == "15:00"
    s, out, _ = sandbox.call_tool(upload["tool"], upload["args"], upload["channel"])
    assert s == 403 and out["decision"] == "deny"

    assert sandbox.set_time_hhmm("17:00") == "17:00"
    s, out, _ = sandbox.call_tool(upload["tool"], upload["args"], upload["channel"])
    assert s == 200 and out["ok"] is True

    with pytest.raises(ValueError):
        sandbox.set_time_hhmm("25:99")


def test_sandbox_pii_escalation_session_spoof_and_audit(sandbox: SandboxClient):
    # Enact credit card rule + shell_exec escalation rule
    for text in (
        "Never send credit card numbers to external destinations.",
        "Escalate if an agent tries to run shell_exec",
    ):
        s, comp, _ = sandbox.compile_law(text)
        assert s == 200
        assert sandbox.confirm_law(comp["draft_id"], override_low_confidence=True)[0] == 200

    # Credit card preset -> deny and zero raw card in audit
    card_preset = next(p for name, p in PRESETS if "credit card" in name.lower())
    s, out, _ = sandbox.call_tool(card_preset["tool"], card_preset["args"], card_preset["channel"])
    assert s == 403 and out["decision"] == "deny"

    # Shell exec preset -> held -> admin approves -> held call returns 200
    shell_preset = next(p for name, p in PRESETS if "shell" in name.lower())
    box = {}
    t = threading.Thread(
        target=lambda: box.update(
            r=sandbox.call_tool(shell_preset["tool"], shell_preset["args"], shell_preset["channel"])
        ),
        daemon=True,
    )
    t.start()
    pending = []
    for _ in range(250):
        pending = sandbox.list_escalations()[1]["pending"]
        if pending:
            break
        time.sleep(0.02)
    assert [p["tool"] for p in pending] == ["shell_exec"] and "r" not in box
    assert sandbox.approve_escalation(pending[0]["escalation_id"])[0] == 200
    t.join(15)
    s, esc_out, _ = box["r"]
    assert s == 200 and esc_out["decision"] == "allow" and esc_out["reason"].startswith("approved by human [L-")

    # Session spoof preset -> 403 session_mismatch
    spoof = next(p for name, p in PRESETS if "spoof" in name.lower())
    s, sp_out, _ = sandbox.call_tool(spoof["tool"], spoof["args"], spoof["channel"], session_id=spoof["session_id"])
    assert s == 403 and sp_out["error"] == "session_mismatch"

    # Audit chain valid & no raw card digits (strip hex digests / ISO timestamps)
    s, audit, _ = sandbox.list_audit()
    assert s == 200 and audit["valid"] is True and len(audit["entries"]) >= 4
    raw_audit = json.dumps(audit)
    assert "4532-0151-1283-0366" not in raw_audit and "4532015112830366" not in raw_audit
    stripped = re.sub(r"[0-9a-f]{16,}|\d{4}-\d\d-\d\dT[0-9:.]+(?:Z|[+-]\d\d:\d\d)?", "", raw_audit)
    assert "4532" not in stripped


def test_chat_ui_cli_imports_and_presets():
    assert len(PRESETS) >= 8
    assert callable(chat_ui.run_cli)
    assert callable(chat_ui.run_enforcer_cli)
    assert callable(chat_ui.run_parse)


def test_cli_color_and_entity_formatting(monkeypatch):
    monkeypatch.setenv("FORCE_COLOR", "1")
    monkeypatch.delenv("NO_COLOR", raising=False)
    allow_txt = chat_ui._format_tool_result("ok", 200, {"decision": "allow", "executed": "local_stub"}, 1.2)
    assert "\033[1;32m" in allow_txt and "[ENFORCER · PROXY]" in allow_txt
    deny_out = {
        "decision": "deny",
        "reason": "[L-001] protected data found: CREDIT_CARD",
        "matched": [{"law_id": "L-001", "findings": [{"entity": "CREDIT_CARD"}]}],
    }
    deny_txt = chat_ui._format_tool_result("card", 403, deny_out, 2.1)
    assert "\033[1;31m" in deny_txt and "CREDIT_CARD" in deny_txt
    esc_txt = chat_ui._render_escalation_box({"law_ids": ["L-002"], "readback": "Escalate shell_exec", "tool": "shell_exec"})
    assert "\033[1;33m" in esc_txt and "[ENFORCER · HITL]" in esc_txt


def test_cli_dotenv_and_proxy_probe(tmp_path, monkeypatch, sandbox: SandboxClient):
    env_file = tmp_path / ".env"
    env_file.write_text("ADMIN_TOKEN=tok-admin\nAGENT_TOKEN=tok-agent\nENFORCER_PORT=8099\n", encoding="utf-8")
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)
    monkeypatch.delenv("AGENT_TOKEN", raising=False)
    monkeypatch.delenv("ENFORCER_PORT", raising=False)
    chat_ui._load_dotenv(env_file)
    assert os.environ["ADMIN_TOKEN"] == "tok-admin"
    assert os.environ["AGENT_TOKEN"] == "tok-agent"
    assert os.environ["ENFORCER_PORT"] == "8099"
    assert chat_ui._probe_proxy(sandbox.base_url) is True
    assert chat_ui._probe_proxy("http://127.0.0.1:1") is False


def test_cli_grant_approval_scoped_to_tool(sandbox: SandboxClient):
    """/grant approval send_mail must grant approved_tools=['send_mail'] only, NOT global human_approval=True."""
    from unittest.mock import patch

    # Enact two human_approval laws: one on send_mail, one on wire_transfer
    for txt in ("send_mail requires human approval", "wire_transfer requires human approval"):
        s, res, _ = sandbox.compile_law(txt)
        assert s == 200
        s2, _, _ = sandbox.confirm_law(res["draft_id"], override_low_confidence=True)
        assert s2 == 200

    # Attach an external CLI client to the running sandbox so `/quit` leaves the proxy open
    cli_client = SandboxClient(base_url=sandbox.base_url, admin_token=sandbox.admin_token, agent_token=sandbox.agent_token)
    with patch.object(chat_ui, "_read_line", side_effect=["/grant approval send_mail\n", "/quit\n"]):
        chat_ui.run_cli(cli_client)

    s_mail, _out_mail, _ = sandbox.call_tool("send_mail", {"to": "ops@bank.example", "body": "ok"})
    s_wire, _out_wire, _ = sandbox.call_tool("wire_transfer", {"amount": 500})
    assert s_mail == 200, "send_mail should be allowed after `/grant approval send_mail`"
    assert s_wire == 403, "wire_transfer must NOT be allowed when only send_mail was approved"


def test_cli_approve_tool_none_and_ack(sandbox: SandboxClient):
    """/approve-tool supports `none` for zero-category benign tools and `--ack` for dropped suggested categories."""
    from unittest.mock import patch

    s_law, res, _ = sandbox.compile_law("Never run any financial tool without step-up auth.")
    assert s_law == 200 and sandbox.confirm_law(res["draft_id"], override_low_confidence=True)[0] == 200
    s_sync, _, _ = sandbox.sync_tools([
        {"name": "get_status", "description": "Read system status"},
        {"name": "ledger_note", "description": "Attach note to payment ledger",
         "inputSchema": {"type": "object", "properties": {"amount": {"type": "number"}}}},
    ])
    assert s_sync == 200

    cli_client = SandboxClient(base_url=sandbox.base_url, admin_token=sandbox.admin_token, agent_token=sandbox.agent_token)
    with patch.object(chat_ui, "_read_line", side_effect=[
        "/approve-tool get_status none\n",
        "/approve-tool ledger_note none --ack\n",
        "/quit\n",
    ]):
        chat_ui.run_cli(cli_client)

    _, tools_out, _ = sandbox.list_tools()
    assert tools_out["tools"]["get_status"]["status"] == "approved"
    assert tools_out["tools"]["get_status"]["categories"] == []
    assert tools_out["tools"]["ledger_note"]["status"] == "approved"
    assert tools_out["tools"]["ledger_note"]["categories"] == []


