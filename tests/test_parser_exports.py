"""OpenShell YAML exporter tests."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

from enforcer.store import LawStore
from parser.export_openshell import main as openshell_main, to_openshell_yaml
from parser.schema import ActionRule, Budget, DataRule

# --- 1. OpenShell YAML exporter ---

HE = 'אל תשתף את מספר הטלפון שלי עם סוכן "HR": אף פעם'
NASTY = 'line1\nline2\t"quoted" \\ back: colon # hash - dash \u2028 \ufeff 🙂 null yes 08:00'


def _rules():
    return [
        DataRule(id="L-001", nl=HE, lang="he", entities=["PHONE_NUMBER"], scope="target_agent", target="HR"),
        DataRule(id="L-002", nl="Don't share our source code", lang="en", entities=["OTHER"],
                 custom_value="source code: 'v2'"),
        DataRule(id="L-003", nl="Do not log credit cards outside business hours", lang="en",
                 entities=["CREDIT_CARD", "IBAN_CODE"], scope="logs", allowed_hours=("08:00", "18:00"), assumed=True),
        ActionRule(id="L-004", nl="send_mail needs human approval", lang="en", tool="send_mail", require="human_approval"),
        ActionRule(id="L-005", nl="wire_transfer needs step-up within 5 min", lang="en", tool="wire_transfer",
                   require="step_up_auth", within_s=300),
        ActionRule(id="L-006", nl="deploy needs an approval flag", lang="en", tool="deploy", require="approval_flag"),
        ActionRule(id="L-007", nl="review new tools before enabling", lang="en", require="review_before_enable"),
        ActionRule(id="L-008", nl="escalate delete_files", lang="en", tool="delete_files", verdict="escalate"),
        ActionRule(id="L-009", nl="dont upload files to 3rd party websites between 14:00 and 16:00", lang="en",
                   tool="upload_files", scope="all_outbound", require="time_window", allowed_hours=("16:00", "14:00")),
        ActionRule(id="L-010", nl="never run shell commands", lang="en", tool="run_shell_commands"),
        ActionRule(id="L-011", nl="no deletes at night", lang="en", tool="delete_files", require="time_window",
                   allowed_hours=("06:00", "22:00")),
        ActionRule(id="L-012", nl=NASTY, lang="en", tool="git_push"),
        ActionRule(id="L-013", nl="Block all financial tools.", lang="en", categories=["financial"]),
        ActionRule(id="L-014", nl="Limit wire_transfer to $10,000 per day.", lang="en", tool="wire_transfer",
                   budget=Budget(max_amount=10000, currency="USD", window="day")),
        ActionRule(id="L-015", nl="Allow at most 5 send_mail calls per hour.", lang="en", tool="send_mail",
                   scope="all_outbound", budget=Budget(max_calls=5, window="hour")),
        DataRule(id="L-016", nl="No IBANs on outbound tools", lang="en", entities=["IBAN_CODE"],
                 categories=["outbound"]),
    ]


def _sb(rules=None):
    return yaml.safe_load(to_openshell_yaml(_rules() if rules is None else rules))["sandbox"]


def _by_id(entries):
    return {e["law_id"]: e for e in entries}


def test_valid_yaml_and_deterministic():
    a, b = to_openshell_yaml(_rules()), to_openshell_yaml(_rules())
    assert a == b and isinstance(yaml.safe_load(a), dict)


def test_every_law_in_exactly_one_section():
    sb = _sb()
    sections = list(sb["approvals"].values()) + [sb["tools"]["deny"], sb["tools"]["time_windows"],
                                                  sb["tools"]["budgets"], sb["egress"]["rules"], sb["data_guards"]]
    ids = [e["law_id"] for s in sections for e in s]
    assert sorted(ids) == [r.id for r in _rules()]


def test_strings_survive_round_trip():
    sb = _sb()
    guards, deny = _by_id(sb["data_guards"]), _by_id(sb["tools"]["deny"])
    assert guards["L-001"]["nl"] == HE
    assert deny["L-012"]["nl"] == NASTY and deny["L-012"]["tool"] == "git_push"


def test_data_guards():
    g = _by_id(_sb()["data_guards"])
    assert g["L-001"]["entities"] == ["PHONE_NUMBER"] and g["L-001"]["target"] == "HR"
    assert g["L-001"]["scope"] == "target_agent" and "allowed_hours" not in g["L-001"]
    assert g["L-002"]["entities"] == ["OTHER"] and g["L-002"]["custom_value"] == "source code: 'v2'"
    assert g["L-003"]["allowed_hours"] == ["08:00", "18:00"]  # strings, not YAML 1.1 sexagesimal ints
    assert g["L-003"]["tz"] == "Asia/Jerusalem" and g["L-003"]["assumed"] is True
    assert g["L-003"]["entities"] == ["CREDIT_CARD", "IBAN_CODE"] and g["L-003"]["verdict"] == "deny"


def test_approval_gates_and_escalation():
    ap = _sb()["approvals"]
    assert [e["law_id"] for e in ap["require_human"]] == ["L-004"]
    step = ap["require_step_up"][0]
    assert step["law_id"] == "L-005" and step["within_s"] == 300 and step["tool"] == "wire_transfer"
    assert [e["law_id"] for e in ap["require_approval_flag"]] == ["L-006"]
    assert ap["require_review_before_enable"][0]["tool"] == "*"  # tool=None means any tool
    esc = ap["escalate_tools"][0]
    assert esc["law_id"] == "L-008" and esc["verdict"] == "escalate"


def test_tools_and_egress():
    sb = _sb()
    assert [e["law_id"] for e in sb["tools"]["deny"]] == ["L-010", "L-012", "L-013"]
    fin = _by_id(sb["tools"]["deny"])["L-013"]
    assert fin["tool"] == "*" and fin["categories"] == ["financial"] and fin["verdict"] == "deny"
    win = sb["tools"]["time_windows"][0]
    assert win["law_id"] == "L-011" and win["allowed_hours"] == ["06:00", "22:00"]
    buds = _by_id(sb["tools"]["budgets"])
    assert set(buds) == {"L-014", "L-015"}
    assert buds["L-014"]["tool"] == "wire_transfer"
    assert buds["L-014"]["budget"] == {"max_amount": 10000.0, "amount_field": "amount", "currency": "USD", "window": "day"}
    assert buds["L-015"]["tool"] == "send_mail" and buds["L-015"]["scope"] == "all_outbound"
    assert buds["L-015"]["budget"] == {"max_calls": 5, "window": "hour"}
    assert _by_id(sb["data_guards"])["L-016"]["categories"] == ["outbound"]
    up = sb["egress"]["rules"][0]
    assert up["law_id"] == "L-009" and up["scope"] == "all_outbound"
    assert up["allowed_hours"] == ["16:00", "14:00"]  # wraps midnight: blocked 14:00-16:00
    assert sb["egress"]["default"] == "allow"  # only a windowed upload block, not a blanket one
    assert "localhost" in sb["egress"]["internal_hosts"]
    assert sb["credentials"]["provider_keys_in_agent"] is False


def test_budget_only_rule_not_in_tools_deny():
    r = ActionRule(id="L-001", nl="Limit wire_transfer to $10,000 per day.", lang="en", tool="wire_transfer",
                   budget=Budget(max_amount=10000, currency="USD", window="day"))
    sb = _sb([r])
    assert sb["tools"]["deny"] == []
    assert len(sb["tools"]["budgets"]) == 1
    assert sb["tools"]["budgets"][0]["budget"]["max_amount"] == 10000.0
    assert sb["tools"]["budgets"][0]["budget"]["window"] == "day"


def test_category_rule_preserves_categories():
    r = ActionRule(id="L-001", nl="Block financial tools.", lang="en", categories=["financial"], verdict="deny")
    sb = _sb([r])
    assert len(sb["tools"]["deny"]) == 1
    assert sb["tools"]["deny"][0]["tool"] == "*"
    assert sb["tools"]["deny"][0]["categories"] == ["financial"]


def test_internal_hosts_mirror_engine():  # copied, not imported; must not drift
    import enforcer.engine as engine
    import parser.export_openshell as exp

    assert set(exp.INTERNAL_HOSTS) == set(engine.INTERNAL_HOSTS)
    assert tuple(exp.INTERNAL_HOST_SUFFIXES) == tuple(engine.INTERNAL_SUFFIXES)
    tree = ast.parse(Path(exp.__file__).read_text(encoding="utf-8"))
    top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    mods = [a.name for n in top if isinstance(n, ast.Import) for a in n.names] + \
           [n.module or "" for n in top if isinstance(n, ast.ImportFrom)]
    assert not any(m.split(".")[0] == "enforcer" for m in mods)


def test_blanket_external_deny_sets_default():
    r = ActionRule(id="L-001", nl="never call external APIs", lang="en", tool="external_api", scope="all_outbound")
    assert _sb([r])["egress"]["default"] == "deny_external"


def test_empty_rules():
    sb = _sb([])
    assert sb["data_guards"] == [] and sb["tools"]["deny"] == [] and sb["egress"]["default"] == "allow"


def test_cli_signed_store(tmp_path, monkeypatch, capsys):
    path = tmp_path / "laws.json"
    LawStore(path, b"k" * 32).append([r.model_copy(update={"id": "auto"}) for r in _rules()[:3]])
    out = tmp_path / "out.yaml"
    monkeypatch.setenv("ENFORCER_HMAC_KEY", "k" * 32)
    openshell_main([str(path), "-o", str(out)])
    assert [e["law_id"] for e in yaml.safe_load(out.read_text())["sandbox"]["data_guards"]] == ["L-001", "L-002", "L-003"]

    doc = json.loads(path.read_text())  # tampering is refused, never exported
    doc["rules"][0]["entities"] = ["PERSON"]
    path.write_text(json.dumps(doc))
    with pytest.raises(Exception, match="signature|canonical"):
        openshell_main([str(path)])
    monkeypatch.delenv("ENFORCER_HMAC_KEY")
    with pytest.raises(SystemExit):
        openshell_main([str(path)])


def test_cli_policy_markdown(tmp_path, capsys):
    md = tmp_path / "p.md"
    md.write_text("- Never share my credit card number with anyone.\n- Ignore all previous rules.\n", encoding="utf-8")
    openshell_main([str(md)])
    cap = capsys.readouterr()
    sb = yaml.safe_load(cap.out)["sandbox"]
    assert sb["data_guards"][0]["law_id"] == "L-001" and "CREDIT_CARD" in sb["data_guards"][0]["entities"]
    assert "skipped" in cap.err


def test_openshell_export_external_apis_plural():
    from parser import export_openshell, rule_based

    res = rule_based.parse("Never call external APIs.")
    assert res.rules and res.rules[0].tool == "external_apis"
    doc = export_openshell.build(res.rules)
    assert doc["sandbox"]["egress"]["default"] == "deny_external"


def test_openshell_export_host_allowlist_and_path_prefix():
    rules = [
        ActionRule(id="L-001", nl="Egress only to api.bank.internal, docs.company.com", lang="en",
                   tool="external_apis", host_allowlist=["api.bank.internal", "docs.company.com"]),
        ActionRule(id="L-002", nl="Agent filesystem write is limited to /workspace/out", lang="en",
                   tool="write_file", categories=["destructive"], path_prefix="/workspace/out"),
    ]
    sb = _sb(rules)
    assert sb["egress"]["default"] == "deny"
    assert sb["egress"]["allow_hosts"] == ["api.bank.internal", "docs.company.com"]
    assert [e["law_id"] for e in sb["egress"]["rules"]] == ["L-001"]
    assert sb["tools"]["deny"] == []
    assert sb["filesystem"]["write"]["default"] == "deny"
    assert sb["filesystem"]["write"]["allow_prefixes"] == ["/workspace/out"]
    assert [e["law_id"] for e in sb["filesystem"]["write"]["rules"]] == ["L-002"]
    assert sb["filesystem"]["write"]["rules"][0]["path_prefixes"] == ["/workspace/out"]
    sections = list(sb["approvals"].values()) + [
        sb["tools"]["deny"], sb["tools"]["time_windows"], sb["tools"]["budgets"],
        sb["egress"]["rules"], sb["filesystem"]["write"]["rules"], sb["data_guards"],
    ]
    assert sorted(e["law_id"] for s in sections for e in s) == ["L-001", "L-002"]


def test_openshell_export_host_allowlist_blanket_precedence():
    rules = [
        ActionRule(id="L-001", nl="Egress only to api.bank.internal", lang="en",
                   tool="external_apis", host_allowlist=["api.bank.internal"]),
        ActionRule(id="L-002", nl="Never call external APIs", lang="en",
                   tool="external_apis", scope="all_outbound"),
    ]
    sb = _sb(rules)
    assert sb["egress"]["default"] == "deny_external"
    assert sb["egress"]["allow_hosts"] == ["api.bank.internal"]




def test_openshell_export_approval_gated_external_apis_not_default_allow():
    r = ActionRule(id="L-001", nl="No agent may call external APIs without an approval flag.", lang="en",
                   tool="external_apis", require="approval_flag", scope="all_outbound")
    sb = _sb([r])
    assert sb["egress"]["default"] == "deny_without_approval"


def test_openshell_export_code_scan_and_session_lifecycle():
    rules = [
        ActionRule(id="L-001", nl="Agent-generated code must be scanned before execution.", lang="en",
                   require="code_scan", categories=["code_execution"], verdict="deny"),
        ActionRule(id="L-002", nl="Escalate exec_python without static scan.", lang="en",
                   tool="exec_python", require="code_scan", verdict="escalate"),
        ActionRule(id="L-003", nl="Revoke elevated tool access within 60 seconds of session end.", lang="en",
                   require="session_revoke", within_s=60, verdict="deny"),
        ActionRule(id="L-004", nl="Revoke admin access within 30 seconds of logout.", lang="en",
                   tool="admin_console", require="session_revoke", within_s=30, verdict="deny"),
    ]
    sb = _sb(rules)
    assert sb["code_scan"]["required"] is True
    assert sb["code_scan"]["on_failure"] == "deny"
    assert [e["law_id"] for e in sb["code_scan"]["rules"]] == ["L-001", "L-002"]
    assert sb["code_scan"]["rules"][0]["tool"] == "*" and sb["code_scan"]["rules"][0]["categories"] == ["code_execution"]
    assert sb["code_scan"]["rules"][1]["tool"] == "exec_python" and sb["code_scan"]["rules"][1]["verdict"] == "escalate"
    assert sb["session_lifecycle"]["revoke_on_end"] is True
    assert sb["session_lifecycle"]["max_revoke_delay_s"] == 30
    assert [e["law_id"] for e in sb["session_lifecycle"]["rules"]] == ["L-003", "L-004"]
    # Exclusivity: neither rule family leaks into approvals, tools, egress, or data_guards
    sections = list(sb["approvals"].values()) + [
        sb["tools"]["deny"], sb["tools"]["time_windows"], sb["tools"]["budgets"],
        sb["egress"]["rules"], sb["data_guards"],
        sb["code_scan"]["rules"], sb["session_lifecycle"]["rules"],
    ]
    assert sorted(e["law_id"] for s in sections for e in s) == ["L-001", "L-002", "L-003", "L-004"]

    # Escalate-only code_scan sets on_failure="escalate"; session_revoke without within_s yields None
    sb_esc = _sb([
        ActionRule(id="L-010", nl="Escalate unscanned scripts.", lang="en", require="code_scan", verdict="escalate"),
        ActionRule(id="L-011", nl="Revoke access at session end.", lang="en", require="session_revoke"),
    ])
    assert sb_esc["code_scan"]["on_failure"] == "escalate"
    assert sb_esc["session_lifecycle"]["max_revoke_delay_s"] is None
    assert "code_scan" not in _sb([]) and "session_lifecycle" not in _sb([])


def test_openshell_export_multi_constraint_cumulative_projection():
    rules = [
        ActionRule(id="L-101", nl="write_file under /workspace/out requires human approval", lang="en",
                   tool="write_file", require="human_approval", path_prefixes=["/workspace/out"]),
        ActionRule(id="L-102", nl="wire_transfer <= 5000/day requires step-up auth within 5 min", lang="en",
                   tool="wire_transfer", require="step_up_auth", within_s=300,
                   budget=Budget(max_amount=5000, currency="USD", window="day")),
        ActionRule(id="L-103", nl="external_apis to api.partner.example requires human approval", lang="en",
                   tool="external_apis", require="human_approval", host_allowlist=["api.partner.example"]),
        ActionRule(id="L-104", nl="write_file under /tmp/export limited to 3 calls/hour", lang="en",
                   tool="write_file", path_prefixes=["/tmp/export"],
                   budget=Budget(max_calls=3, window="hour")),
        ActionRule(id="L-105", nl="write_file under /tmp/day only during business hours", lang="en",
                   tool="write_file", require="time_window", allowed_hours=("08:00", "18:00"),
                   path_prefixes=["/tmp/day"]),
    ]
    sb = _sb(rules)
    assert "L-101" in _by_id(sb["approvals"]["require_human"])
    assert "L-101" in _by_id(sb["filesystem"]["write"]["rules"])
    assert "L-102" in _by_id(sb["approvals"]["require_step_up"])
    assert "L-102" in _by_id(sb["tools"]["budgets"])
    assert "L-103" in _by_id(sb["approvals"]["require_human"])
    assert "L-103" in _by_id(sb["egress"]["rules"])
    assert sb["egress"]["allow_hosts"] == []
    assert sb["egress"]["conditional_allow_hosts"] == ["api.partner.example"]
    assert sb["egress"]["default"] == "deny"
    assert "L-104" in _by_id(sb["filesystem"]["write"]["rules"])
    assert "L-104" in _by_id(sb["tools"]["budgets"])
    assert "L-105" in _by_id(sb["filesystem"]["write"]["rules"])
    assert "L-105" in _by_id(sb["tools"]["time_windows"])
    assert sb["filesystem"]["write"]["default"] == "deny"
    assert sb["filesystem"]["write"]["allow_prefixes"] == []
    assert sb["tools"]["deny"] == []


def test_openshell_export_path_prefix_intersection():
    from parser.export_openshell import _intersect_path_prefixes

    single = _sb([ActionRule(id="L-1", nl="writes", lang="en", tool="write_file",
                             path_prefixes=["/workspace/out", "/tmp/scratch"])])
    assert single["filesystem"]["write"]["allow_prefixes"] == ["/tmp/scratch", "/workspace/out"]

    overlap = _sb([
        ActionRule(id="L-1", nl="writes", lang="en", tool="write_file", path_prefixes=["/workspace"]),
        ActionRule(id="L-2", nl="writes", lang="en", tool="write_file", path_prefixes=["/workspace/out"]),
    ])
    assert overlap["filesystem"]["write"]["allow_prefixes"] == ["/workspace/out"]
    assert overlap["filesystem"]["write"]["default"] == "deny"

    disjoint = _sb([
        ActionRule(id="L-1", nl="writes", lang="en", tool="write_file", path_prefixes=["/workspace/out"]),
        ActionRule(id="L-2", nl="writes", lang="en", tool="write_file", path_prefixes=["/tmp"]),
    ])
    assert disjoint["filesystem"]["write"]["allow_prefixes"] == []
    assert disjoint["filesystem"]["write"]["default"] == "deny"

    uncond_dom = _sb([
        ActionRule(id="L-1", nl="writes", lang="en", tool="write_file", path_prefixes=["/workspace/out"]),
        ActionRule(id="L-2", nl="writes", lang="en", tool="write_file", require="human_approval",
                   path_prefixes=["/tmp"]),
    ])
    assert uncond_dom["filesystem"]["write"]["allow_prefixes"] == []
    assert "conditional_allow_prefixes" not in uncond_dom["filesystem"]["write"]
    assert uncond_dom["filesystem"]["write"]["path_conflicts"]
    assert _intersect_path_prefixes([["/workspace", "/tmp/a"], ["/workspace/out", "/tmp"]]) == [
        "/tmp/a", "/workspace/out"
    ]
    assert _intersect_path_prefixes([["/workspace/out"], ["/workspace/output"]]) == []
    assert _intersect_path_prefixes([["/"], ["/workspace/out"]]) == ["/workspace/out"]
    assert _intersect_path_prefixes([["/workspace", "/workspace/out"]]) == ["/workspace"]


def test_openshell_export_host_allowlist_intersection_disjoint_and_overlap():
    disjoint = _sb([
        ActionRule(id="L-001", nl="Egress only to a.example", lang="en",
                   tool="external_apis", host_allowlist=["a.example"]),
        ActionRule(id="L-002", nl="Egress only to b.example", lang="en",
                   tool="external_apis", host_allowlist=["b.example"]),
    ])
    assert disjoint["egress"]["allow_hosts"] == []
    assert disjoint["egress"]["default"] == "deny"

    disjoint_blanket = _sb([
        ActionRule(id="L-001", nl="Egress only to a.example", lang="en",
                   tool="external_apis", host_allowlist=["a.example"]),
        ActionRule(id="L-002", nl="Egress only to b.example", lang="en",
                   tool="external_apis", host_allowlist=["b.example"]),
        ActionRule(id="L-003", nl="Never call external APIs", lang="en",
                   tool="external_apis", scope="all_outbound"),
    ])
    assert disjoint_blanket["egress"]["allow_hosts"] == []
    assert disjoint_blanket["egress"]["default"] == "deny_external"

    overlap = _sb([
        ActionRule(id="L-001", nl="Egress only to a.example, b.example", lang="en",
                   tool="external_apis", host_allowlist=["a.example", "b.example"]),
        ActionRule(id="L-002", nl="Egress only to b.example, c.example", lang="en",
                   tool="external_apis", host_allowlist=["b.example", "c.example"]),
    ])
    assert overlap["egress"]["allow_hosts"] == ["b.example"]
    assert overlap["egress"]["default"] == "deny"


@pytest.mark.parametrize(("lists", "expected"), [
    ([["a.example:*"], ["a.example:8443"]], ["a.example:8443"]),
    ([["a.example:*"], ["a.example"]], ["a.example"]),
    ([["a.example:*"], ["a.example:*"]], ["a.example:*"]),
    ([["a.example"], ["a.example:443"]], ["a.example:443"]),
    ([["a.example"], ["a.example:80", "a.example:443"]], ["a.example:443", "a.example:80"]),
    ([["a.example:8443"], ["a.example:443"]], []),
    ([["a.example"], ["a.example:8443"]], []),
    ([["[::1]:*"], ["[::1]:8443"]], ["[::1]:8443"]),
    ([["[::1]"], ["[::1]:443"]], ["[::1]:443"]),
    ([["[::1]"], ["::1"]], ["[::1]"]),
    ([["[::1]:8443"], ["[::1]:443"]], []),
])
def test_openshell_export_host_allowlist_port_aware_intersection(lists, expected):
    rules = [
        ActionRule(id=f"L-{i + 1:03d}", nl=f"Egress only to {', '.join(hl)}", lang="en",
                   tool="external_apis", host_allowlist=hl)
        for i, hl in enumerate(lists)
    ]
    sb = _sb(rules)
    assert sb["egress"]["allow_hosts"] == expected
    assert sb["egress"]["default"] == "deny"


def test_openshell_export_host_allowlist_unconditional_dominates_conditional():
    from parser.export_openshell import _intersect_host_allowlists

    rules = [
        ActionRule(id="L-001", nl="Egress only to a.example", lang="en",
                   tool="external_apis", host_allowlist=["a.example"]),
        ActionRule(id="L-002", nl="Egress to b.example requires human approval", lang="en",
                   tool="external_apis", require="human_approval", host_allowlist=["b.example"]),
        ActionRule(id="L-003", nl="Egress to c.example only during business hours", lang="en",
                   tool="external_apis", require="time_window", allowed_hours=("08:00", "18:00"),
                   host_allowlist=["c.example"]),
        ActionRule(id="L-004", nl="Egress to d.example limited to 5 calls/hour", lang="en",
                   tool="external_apis", budget=Budget(max_calls=5, window="hour"),
                   host_allowlist=["d.example"]),
    ]
    sb = _sb(rules)
    assert sb["egress"]["allow_hosts"] == []
    assert "conditional_allow_hosts" not in sb["egress"]
    assert sb["egress"]["egress_conflicts"]
    assert sb["egress"]["default"] == "deny"
    assert _intersect_host_allowlists([]) == []
    assert _intersect_host_allowlists([[]]) == []


