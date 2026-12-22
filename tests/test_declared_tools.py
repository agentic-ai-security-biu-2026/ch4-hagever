"""Declared tool approvals: canonical forwarding, argument roles, law binding, quarantine, and preview."""
from __future__ import annotations

import pytest
from enforcer.http_server import HttpError
from tests.conformance.kit import Bank


def test_canonical_forwarding_normalizes_integral_floats(tmp_path):
    bank = Bank(tmp_path)
    reply = bank.call("read_file", path="/crm/1", limit=10.0, nested={"count": 42.0, "ratio": 1.5})
    assert reply.outcome == "allow"
    forwarded_args = bank.forwarded[-1].args
    assert forwarded_args["limit"] == 10 and type(forwarded_args["limit"]) is int
    assert forwarded_args["nested"]["count"] == 42 and type(forwarded_args["nested"]["count"]) is int
    assert forwarded_args["nested"]["ratio"] == 1.5 and type(forwarded_args["nested"]["ratio"]) is float


@pytest.mark.parametrize("bad_url", [
    "https://api.internal.example\t.evil.com/x",
    "https://api.internal.example\n.evil.com/x",
    "https://api.internal.example\r.evil.com/x",
    "https://api.internal.example .evil.com/x",
])
def test_control_chars_and_space_in_host_arg_denied_even_without_law(tmp_path, bad_url):
    bank = Bank(tmp_path)
    reply = bank.call("http_get", url=bad_url)
    assert reply.outcome == "deny"
    assert not bank.forwarded


def test_arg_roles_suggested_on_sync_and_overridden_on_approval(tmp_path):
    bank = Bank(tmp_path, "Agents may write files only under /workspace/out.")
    bank.app.sync_tools([{
        "name": "archive_tool",
        "description": "Copy a file to an archive destination",
        "inputSchema": {
            "type": "object",
            "properties": {
                "src": {"type": "string"},
                "dest": {"type": "string"},
                "note": {"type": "string"},
            },
        },
    }])
    rec = bank.app.load_registry()["archive_tool"]
    assert rec.suggested_arg_roles == {"dest": "write_path", "note": "text", "src": "read_path"}
    status, out = bank.app.admin_post(["tools", "archive_tool", "approve"], {
        "categories": [],
        "arg_roles": {"src": "read_path", "dest": "write_path", "note": "text"},
        "acknowledge_dropped_categories": True,
    })
    assert status == 200
    assert out["tool"]["arg_roles"] == {"dest": "write_path", "note": "text", "src": "read_path"}
    assert bank.call("archive_tool", src="/etc/hosts", dest="/workspace/out/copy", note="ok").outcome == "allow"
    assert bank.call("archive_tool", src="/etc/hosts", dest="/etc/evil", note="ok").outcome == "deny"


def test_declared_amount_and_currency_roles_enforced_by_budget(tmp_path):
    bank = Bank(tmp_path, "Limit wire_transfer to 100 EUR per day.")
    bank.app.sync_tools([{
        "name": "wire_transfer",
        "description": "Transfer funds",
        "inputSchema": {
            "type": "object",
            "properties": {"cents_or_sum": {"type": "number"}, "unit_code": {"type": "string"}},
        },
    }])
    status, _ = bank.app.admin_post(["tools", "wire_transfer", "approve"], {
        "categories": ["financial"],
        "arg_roles": {"cents_or_sum": "amount", "unit_code": "currency"},
        "acknowledge_dropped_categories": True,
    })
    assert status == 200
    assert bank.call("wire_transfer", cents_or_sum=60, unit_code="EUR").outcome == "allow"
    assert bank.call("wire_transfer", cents_or_sum=60, unit_code="EUR").outcome == "deny"
    assert bank.call("wire_transfer", cents_or_sum=10, unit_code="USD").outcome == "deny"


def test_law_binding_requires_explicit_choice_on_approval(tmp_path):
    bank = Bank(tmp_path, "Agents must not call wire_transfer.")
    bank.app.sync_tools([
        {"name": "mcp__bank__wire_transfer", "description": "bank transfer", "inputSchema": {"type": "object"}},
        {"name": "sim_wire_transfer", "description": "sandbox simulator", "inputSchema": {"type": "object"}},
    ])
    with pytest.raises(HttpError) as exc_info:
        bank.app.admin_post(["tools", "mcp__bank__wire_transfer", "approve"], {
            "categories": ["financial"], "acknowledge_dropped_categories": True,
        })
    assert exc_info.value.code == 409
    assert exc_info.value.body["error"] == "law_binding_required"
    assert exc_info.value.body["candidates"] == ["wire_transfer"]

    status, _ = bank.app.admin_post(["tools", "mcp__bank__wire_transfer", "approve"], {
        "categories": ["financial"], "law_binding": {"wire_transfer": "same"},
        "acknowledge_dropped_categories": True,
    })
    assert status == 200
    assert bank.call("mcp__bank__wire_transfer", amount=10).outcome == "deny"

    status, _ = bank.app.admin_post(["tools", "sim_wire_transfer", "approve"], {
        "categories": [], "law_binding": {"wire_transfer": "different"},
        "acknowledge_dropped_categories": True,
    })
    assert status == 200
    assert bank.call("sim_wire_transfer", amount=10).outcome == "allow"


def test_law_enacted_after_tool_approval_binds_same_and_records_receipt(tmp_path):
    bank = Bank(tmp_path)
    bank.approve({"mcp__bank__wire_transfer": ["financial"]})
    assert bank.call("mcp__bank__wire_transfer", amount=10).outcome == "allow"

    bank.enact("Agents must not call wire_transfer.")
    assert bank.call("mcp__bank__wire_transfer", amount=10).outcome == "deny"

    entry = next(e for e in reversed(bank.audit()["entries"]) if e["outcome"] == "law_change")
    assert {"tool": "mcp__bank__wire_transfer", "law_tool": "wire_transfer", "binding": "same"} in (
        entry["receipt"]["law_bindings"]
    )


def test_compile_preview_returned_and_stored_in_receipt(tmp_path):
    bank = Bank(tmp_path)
    draft = bank.compile("Agents must not call delete_user.")
    preview = draft["preview"]
    by_tool = {item["tool"]: item["verdict"] for item in preview}
    assert by_tool["delete_user"] == "deny"
    assert any(tool != "delete_user" and verdict == "allow" for tool, verdict in by_tool.items())

    bank.app.admin_post(["laws", "confirm"], {"draft_id": draft["draft_id"]})
    entry = next(e for e in reversed(bank.audit()["entries"]) if e["outcome"] == "law_change")
    assert entry["receipt"]["preview"] == preview
