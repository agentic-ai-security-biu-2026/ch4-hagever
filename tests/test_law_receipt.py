"""Every law change leaves a receipt, and `enforcer.trace` follows a law from its text to its audit entries."""
import json
import sys

import pytest

from enforcer import trace
from enforcer.detectors import Detector
from enforcer.http_server import Draft, build_receipt
from enforcer.proxy import create_server
from parser.schema import ActionRule, ParseResult
from tests._enforcer_kit import (
    ADMIN, AGENT, CARD, LOG, Clock, Upstream, approve_test_tools, at, enact, flip_byte, http, serve,
)

KEY = "receipt-key"
LAW = "Agents must not call wire_transfer."
SECRET = "LT-9f8a7b6c5d4e"


@pytest.fixture
def proxy(tmp_path):
    up = Upstream()
    srv = create_server(tmp_path / "state", ADMIN, AGENT, KEY, upstream_url=up.url, upstream_token="u",
                        clock=Clock(at("12:00")), detector=Detector(use_ner=False))
    yield srv.app, serve(srv), tmp_path / "state"
    srv.shutdown()
    srv.server_close()
    up.close()


def _enact_text(base, text, **confirm):
    draft = http(base, "POST", "/admin/laws/compile", ADMIN, {"text": text})[1]
    body = {"draft_id": draft["draft_id"], "override_low_confidence": True, **confirm}
    code, out = http(base, "POST", "/admin/laws/confirm", ADMIN, body)
    assert code == 200, out
    entries = http(base, "GET", "/admin/audit", ADMIN)[1]["entries"]
    return draft, next(entry["receipt"] for entry in reversed(entries) if entry["outcome"] == "law_change")


def test_receipt_holds_the_text_the_meaning_and_the_route(proxy):
    draft, receipt = _enact_text(proxy[1], LAW)
    assert receipt["source"] == LAW and receipt["route"] == draft["route"]
    assert receipt["readback"] == draft["result"]["readback"]
    assert receipt["clauses"] == [{"text": LAW, "rule_ids": ["L-001"]}]
    assert receipt["overridden"] is False and receipt["questions"] == []
    assert receipt["model"] is None or len(receipt["model"]) == 64


def test_receipt_keeps_the_questions_that_were_skipped(proxy):
    draft, receipt = _enact_text(proxy[1], "dont upload files to 3rd party websites in between 2 to 4")
    assert receipt["overridden"] is True
    assert receipt["questions"] == draft["result"]["clarifications"] != []


def test_receipt_maps_each_clause_to_its_laws():
    class Clause:
        def __init__(self, text, rules):
            self.text, self.rules = text, rules

    class Compiled(ParseResult):
        clauses: list = []

    rules = [ActionRule(nl=tool, lang="en", tool=tool) for tool in ("a_tool", "b_tool", "c_tool")]
    clauses = [Clause("no a", [0]), Clause("no b, no c", [1, 2])]
    result = Compiled(rules=rules, readback="r", clauses=clauses)
    receipt = build_receipt(Draft(result, "no a. no b, no c", "rule_based"), ["L-004", "L-005", "L-006"], False, str)
    assert [clause.rule_ids for clause in receipt.clauses] == [["L-004"], ["L-005", "L-006"]]
    assert receipt.model is None


def test_receipt_of_a_compiled_law_lists_every_clause(proxy):
    _, receipt = _enact_text(proxy[1], "Block shell_exec. Block delete_user and wire_transfer. Be polite.")
    assert receipt["clauses"] == [
        {"text": "Block shell_exec.", "rule_ids": ["L-001"]},
        {"text": "Block delete_user and wire_transfer.", "rule_ids": ["L-002", "L-003"]},
        {"text": "Be polite.", "rule_ids": []},
    ]
    assert receipt["questions"] == ['No rule for: "Be polite."']


def test_sensitive_words_in_a_law_never_reach_the_file(proxy):
    _, base, folder = proxy
    law = f"Never share our internal API key {SECRET} or card {CARD} with anyone."
    _, receipt = _enact_text(base, law, secret_value=SECRET)
    assert "[REDACTED]" in receipt["source"] and "Never share our internal API key" in receipt["source"]
    for text in (f"key {SECRET}", f"card {CARD}"):
        call = {"tool": "send_email", "args": {"body": text}}
        assert http(base, "POST", "/tools/call", AGENT, call)[0] == 403
        http(base, "POST", "/admin/sessions/default/reset", ADMIN, {})
    audit = json.dumps(http(base, "GET", "/admin/audit", ADMIN)[1]) + (folder / LOG).read_text()
    assert SECRET not in audit and CARD not in audit


def _trace(folder, monkeypatch, capsys, law_id="L-001"):
    monkeypatch.setenv("ENFORCER_HMAC_KEY", KEY)
    trace.main([law_id, "--state-dir", str(folder)])
    return capsys.readouterr().out


def test_trace_shows_clause_rule_proofs_and_audit_entries(proxy, monkeypatch, capsys):
    app, base, folder = proxy
    approve_test_tools(app, {"wire_transfer": ["financial"], "read_file": []})
    _enact_text(base, LAW)
    assert http(base, "POST", "/tools/call", AGENT, {"tool": "wire_transfer", "args": {"amount": 1}})[0] == 403
    assert http(base, "POST", "/tools/call", AGENT, {"tool": "read_file", "args": {}})[0] == 200
    out = _trace(folder, monkeypatch, capsys)
    assert f"clause:    {LAW}" in out and '"tool":"wire_transfer"' in out
    assert "failed: 0" in out and "passed     test_L001_wire_transfer_forbidden" in out
    assert "Audit entries: 1" in out and " deny " in out and "read_file" not in out


@pytest.mark.parametrize("missing", ["pytest", "tools.testgen"])
def test_trace_without_the_offline_tools_says_that_proofs_did_not_run(proxy, monkeypatch, capsys, missing):
    """The runtime image holds neither tools/ nor pytest."""
    _enact_text(proxy[1], LAW)
    monkeypatch.setitem(sys.modules, missing, None)
    out = _trace(proxy[2], monkeypatch, capsys)
    assert "Proof tests: not run" in out
    assert "Audit entries:" in out and "read back:" in out


def test_trace_of_a_law_without_text(proxy, monkeypatch, capsys):
    app, _, folder = proxy
    enact(app, [ActionRule(nl="no shell", lang="en", tool="shell_exec")])
    assert "no receipt" in _trace(folder, monkeypatch, capsys)


def test_trace_reports_a_proof_that_fails(monkeypatch):
    rule = ActionRule(id="L-001", nl="no shell", lang="en", tool="shell_exec")
    weaker = rule.model_copy(update={"tool": "other_tool"})
    monkeypatch.setattr("tools.testgen._named_cases", lambda rules, real=trace_cases(rule): real)
    assert any(result.startswith("FAILED") for _, result in trace.run_proofs(weaker))


def trace_cases(rule):
    from tools.testgen import _named_cases
    return _named_cases([rule])


@pytest.mark.parametrize("problem", ["unknown law", "tampered", "wrong key"])
def test_trace_refuses(proxy, monkeypatch, capsys, problem):
    _, base, folder = proxy
    _enact_text(base, LAW)
    monkeypatch.setenv("ENFORCER_HMAC_KEY", "other" if problem == "wrong key" else KEY)
    if problem == "tampered":
        flip_byte(folder)
    with pytest.raises(SystemExit, match="error: "):
        trace.main(["L-001" if problem != "unknown law" else "L-999", "--state-dir", str(folder)])
    assert capsys.readouterr().out == ""
