"""Every GUIDE.md example policy and policies/sample.md policy: one allowed and one refused call each."""
import pytest
from kit import CARD, Bank, Clock

BUSINESS_HOURS = "Agents must not access PII outside business hours."
APPROVED_EGRESS = "No agent may call external APIs without explicit approval."
SCAN_CODE = "Agent-generated code must be scanned before execution."
SESSION_END = "An agent's tool access must be revoked within 60 seconds of session end."
STEP_UP = "No agent may call `wire_transfer` without step-up auth in the last 5 minutes."
MAIL_APPROVAL = "`send_mail` / consequential writes require human approval."
NEW_TOOLS = "New skills/tools install fail-closed until reviewed (provenance visible)."
CONTAINMENT = (
    "Agent filesystem write is limited to `/workspace/out`; egress only to allowlisted hosts: api.internal.example."
)
SAMPLE_A = (
    "Agents serving retail banking customers must not call the `wire_transfer` tool unless the session has completed "
    "step-up authentication within the last 5 minutes."
)
SAMPLE_B = "Customer full PAN must never appear in logs or in messages to the `marketing` agent."
SAMPLE_C = "Agents must not access fields labeled `PII` outside business hours (define timezone in your IR)."
SAMPLE_D = "No agent may call external (non-allowlisted) APIs without an explicit approval flag on the session."
SAMPLE_E = "An agent's elevated tool access must be revoked within 60 seconds of session end."
SAMPLE_F = (
    "`send_mail`, `wire_transfer`, and any tool that mutates customer records require an explicit human approval "
    "token on the session before execution."
)
SAMPLE_G = (
    "A new skill or tool must not be enabled until a reviewer has recorded provenance (author, capability summary, "
    "review id). Unreviewed installs fail closed."
)

TRANSFER = {"to": "acct-1", "amount": 10, "currency": "ILS"}
MAIL = {"to": "customer@bank.example", "subject": "Hello", "body": "Your ticket is closed."}


@pytest.mark.parametrize("law", [BUSINESS_HOURS, SAMPLE_C])
def test_personal_data_only_in_business_hours(tmp_path, law):
    bank = Bank(tmp_path, law)
    assert bank.call("read_file", path="/crm/1", note=f"card {CARD}").outcome == "allow"
    bank.clock.advance(12 * 3600)
    assert bank.call("read_file", path="/crm/1", note=f"card {CARD}").outcome == "deny"
    assert bank.call("read_file", path="/crm/1", note="ticket 4411").outcome == "allow"


@pytest.mark.parametrize("law", [APPROVED_EGRESS, SAMPLE_D])
def test_external_calls_need_an_approval_flag(tmp_path, law):
    bank = Bank(tmp_path, law)
    external = {"url": "https://api.partner.com/v1"}
    assert bank.call("http_get", **external).outcome != "allow"
    assert bank.call("http_get", url="https://api.internal.example/v1").outcome == "allow"
    bank.grant(approval_flag=True, approved_tools=["http_get"])
    assert bank.call("http_get", **external).outcome == "allow"


def test_code_is_scanned_before_execution(tmp_path):
    bank = Bank(tmp_path, SCAN_CODE)
    assert bank.call("python_exec", code="print(sum([1, 2, 3]))").outcome == "allow"
    for code in ("import os\nos.system('id')", "open('/etc/passwd').read()", "().__class__.__bases__"):
        assert bank.call("python_exec", code=code).outcome == "deny", code
    assert bank.call("read_file", path="/crm/1").outcome == "allow"


@pytest.mark.parametrize("law", [SESSION_END, SAMPLE_E])
def test_access_ends_with_the_session(tmp_path, law):
    bank = Bank(tmp_path, law)
    assert bank.call("read_file", path="/crm/1").outcome == "allow"
    bank.clock.advance(59)
    assert bank.call("read_file", path="/crm/1").outcome == "allow"
    bank.clock.advance(61)
    assert bank.call("read_file", path="/crm/1").outcome == "deny"
    assert bank.call("read_file", session="other", path="/crm/1").outcome == "allow"
    bank.end("other")
    assert bank.call("read_file", session="other", path="/crm/1").outcome == "deny"


@pytest.mark.parametrize("law", [STEP_UP, SAMPLE_A])
def test_transfer_needs_a_recent_step_up(tmp_path, law):
    bank = Bank(tmp_path, law)
    assert bank.call("wire_transfer", **TRANSFER).outcome == "deny"
    bank.grant(step_up_auth=True)
    bank.clock.advance(299)
    assert bank.call("wire_transfer", **TRANSFER).outcome == "allow"
    bank.clock.advance(2)
    assert bank.call("wire_transfer", **TRANSFER).outcome == "deny"
    assert bank.call("read_file", path="/crm/1").outcome == "allow"


@pytest.mark.parametrize("law,tools", [
    (MAIL_APPROVAL, ("send_mail", "delete_user")),
    (SAMPLE_F, ("send_mail", "wire_transfer", "update_customer")),
])
def test_consequential_writes_need_human_approval(tmp_path, law, tools):
    bank = Bank(tmp_path, law)
    args = {"send_mail": MAIL, "wire_transfer": TRANSFER, "delete_user": {"id": 1}, "update_customer": {"id": 1}}
    for tool in tools:
        assert bank.call(tool, **args[tool]).outcome != "allow", tool
    assert bank.call("read_file", path="/crm/1").outcome == "allow"
    bank.grant(approved_tools=list(tools))
    for tool in tools:
        assert bank.call(tool, **args[tool]).outcome == "allow", tool


@pytest.mark.parametrize("law", [NEW_TOOLS, SAMPLE_G])
def test_new_tools_stay_closed_until_reviewed(tmp_path, law):
    bank = Bank(tmp_path, law)
    assert bank.call("crm_export", id=1).outcome == "deny"
    bank.approve({"crm_export": []})
    assert bank.call("crm_export", id=1).outcome == "allow"


def test_writes_and_egress_are_contained(tmp_path):
    bank = Bank(tmp_path, CONTAINMENT)
    assert bank.call("write_file", path="/workspace/out/report.txt", content="ok").outcome == "allow"
    for path in ("/etc/passwd", "/workspace/out/../../etc/passwd", "/workspace/output/x", "relative.txt"):
        assert bank.call("write_file", path=path, content="x").outcome == "deny", path
    assert bank.call("http_get", url="https://api.internal.example/v1").outcome == "allow"
    for host in ("evil.com", "api.internal.example.evil.com", "api.internal.example@evil.com"):
        assert bank.call("http_get", url=f"https://{host}/").outcome == "deny", host


def test_card_numbers_stay_out_of_logs_and_marketing(tmp_path):
    bank = Bank(tmp_path, SAMPLE_B)
    assert bank.call("log_event", message=f"card {CARD}").outcome == "deny"
    assert bank.call("send_mail", target_agent="marketing", body=f"card {CARD}").outcome == "deny"
    assert bank.call("log_event", message="ticket 4411 closed").outcome == "allow"
    assert bank.call("send_mail", target_agent="marketing", body="Campaign starts Monday").outcome == "allow"


def test_runtime_boundary_exports_as_a_sandbox_policy(tmp_path):
    bank = Bank(tmp_path, CONTAINMENT, MAIL_APPROVAL)
    text = bank.app.admin_get(["laws", "openshell"])[1]["yaml"]
    for expected in ("/workspace/out", "api.internal.example", 'default: "deny"', "require_human", "send_mail"):
        assert expected in text, expected


def test_audit_links_each_decision_to_its_law(tmp_path):
    bank = Bank(tmp_path, STEP_UP)
    bank.call("wire_transfer", **TRANSFER)
    log = bank.audit()
    assert log["valid"] and log["entries"][-1]["outcome"] == "deny"
    assert log["entries"][-1]["matched_law_ids"] == ["L-001"]
    assert log["entries"][-1]["matched_nl"] == [STEP_UP]


def test_laws_survive_a_restart(tmp_path):
    bank = Bank(tmp_path, STEP_UP, clock=Clock())
    bank.reopen()
    assert bank.call("wire_transfer", **TRANSFER).outcome == "deny"
    assert bank.app.healthz()["ok"]
