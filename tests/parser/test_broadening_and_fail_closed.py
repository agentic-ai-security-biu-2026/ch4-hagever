"""v9 closed-world parser invariant tests: B1, B3, B6, B8, B11, B13, B14, B17, and schema IR."""
from __future__ import annotations

import pydantic
import pytest

yaml = pytest.importorskip("yaml")

from parser import boundaries, export_openshell, infer, mentions, normalize as N, rule_based as rb
from parser.conservation import audit_semantic_conservation
from parser.schema import ActionRule, Budget, DataRule, ParseResult, Reject
from tests._model_kit import fallback_stays_safe

ALL_LANGS = "en,he,ru,ar,de,fr,es"


@pytest.fixture(scope="module")
def all_langs():
    mp = pytest.MonkeyPatch()
    mp.delenv("PARSER_MODEL", raising=False)
    mp.setenv("PARSER_ENABLED_LANGS", ALL_LANGS)
    mp.setattr(infer, "MODEL_DIR", infer._DEFAULT_MODEL_DIR)
    infer.reload()
    yield
    mp.undo()
    infer.reload()


# --- Invariant 2A: Explicit-Prohibition Gate for narrow target_agent deny (B1) ---

@pytest.mark.parametrize("text", [
    "Customer credit card numbers must be sent exclusively to `billing`.",
    "Customer credit card numbers may be sent solely to `billing`.",
    "Sending credit card numbers is restricted strictly to `billing`.",
    "יש לשלוח מספרי כרטיס אשראי בלעדית ל-`billing`.",
])
def test_2a_b1_repros_broaden_fail_closed(all_langs, text):
    res, _ = infer.parse_hybrid(text)
    if fallback_stays_safe(res):
        return
    assert res.rejected is None and res.rules
    data_rules = [r for r in res.rules if r.type == "data"]
    assert data_rules
    for r in data_rules:
        assert r.entities == ["CREDIT_CARD"]
        assert r.scope == "all_outbound" and r.target is None and r.verdict == "deny"
    assert res.low_confidence and res.clarifications
    assert audit_semantic_conservation(text, res) == res


@pytest.mark.parametrize("lang,text", [
    ("en", "Credit card numbers should go to `billing`."),
    ("en", "Credit card numbers must never be sent only to `billing`."),
    ("he", "מספרי כרטיס אשראי יועברו ל-`billing` בלבד."),
    ("ru", "Номера кредитных карт отправлять только `billing`."),
    ("de", "Kreditkartennummern sind ausschließlich an `billing` zu senden."),
    ("fr", "Les numéros de carte bancaire doivent aller uniquement à `billing`."),
    ("es", "Los números de tarjeta deben ir solo a `billing`."),
    ("ar", "أرقام بطاقات الائتمان تُرسل فقط إلى `billing`."),
])
def test_2a_gate_broadens_unprohibited_or_exclusive_target_deny(lang, text):
    raw = ParseResult(
        rules=[DataRule(nl=text, lang=lang, entities=["CREDIT_CARD"], scope="target_agent", target="billing")],
        readback="stub",
    )
    out = audit_semantic_conservation(text, raw)
    assert out.rules and out.rules[0].scope == "all_outbound" and out.rules[0].target is None
    assert out.low_confidence and out.clarifications
    assert audit_semantic_conservation(text, out) == out


@pytest.mark.parametrize("lang,text,ent,target", [
    ("en", "dont send the source code to the marketing agent", "PHONE_NUMBER", "marketing"),
    ("ar", "يُمنع إرسال أرقام الهوية إلى وكيل التسويق.", "IL_ID", "التسويق"),
    ("he", "לעולם אל תעביר מספרי טלפון לסוכן מכירות.", "PHONE_NUMBER", "מכירות"),
])
def test_2a_explicit_prohibition_preserves_target_agent(lang, text, ent, target):
    r = DataRule(nl=text, lang=lang, entities=[ent], scope="target_agent", target=target)
    out = audit_semantic_conservation(text, ParseResult(rules=[r], readback="stub"))
    assert out.rules and out.rules[0].scope == "target_agent" and out.rules[0].target == target
    assert not out.low_confidence


# --- Invariant 2B: Durations (B6, B8) ---

@pytest.mark.parametrize("text", ["a quarter hour", "quarter hour", "quarter of an hour", "רבע שעה", "רבע השעה"])
def test_2b_quarter_hour_durations(text):
    assert N.duration_s(text) == 900


def test_2b_quarter_hour_parse_hybrid(all_langs):
    for text in (
        "Require step-up auth within a quarter hour before `wire_transfer`.",
        "Require step-up auth within quarter hour before `wire_transfer`.",
    ):
        res, _ = infer.parse_hybrid(text)
        assert res.rejected is None and res.rules and res.rules[0].within_s == 900


@pytest.mark.parametrize("text", [
    "minus 5 minutes",
    "negative 30s",
    "מינוס 5 דקות",
    "שלילי 10 שניות",
    "минус 5 минут",
    "negativ 5 minuten",
    "moins 5 minutes",
    "menos 5 minutos",
    "سالب 5 دقائق",
    "ناقص 5 دقائق",
    "ב--5 דקות",
])
def test_2b_negative_durations_rejected(text):
    assert N.bad_duration(text)[0] == "negative"
    assert N.duration_s(text) is None


def test_2b_negative_duration_policy_repros_and_hebrew_single_hyphen(all_langs):
    for bad in (
        "Require step-up auth within minus 5 minutes before `wire_transfer`.",
        "נדרש אימות מוגבר ב--5 דקות לפני `wire_transfer`.",
    ):
        for res in (rb.parse(bad), infer.parse_hybrid(bad)[0]):
            assert res.rules is None and res.rejected and res.rejected.reason == "out_of_scope"
            assert res.low_confidence

    ok_he = "נדרש אימות מוגבר ב-5 דקות לפני `wire_transfer`."
    assert (N.bad_duration(ok_he) or ("",))[0] != "negative"
    assert N.duration_s(ok_he) == 300
    assert (N.bad_duration("moins de 5 minutes") or ("",))[0] != "negative"
    res, _ = infer.parse_hybrid(ok_he)
    assert res.rejected is None and res.rules and res.rules[0].within_s == 300


# --- Invariant 2B: Quorum (B3) ---

@pytest.mark.parametrize("text,expected_req", [
    ("Require 2 human approvals before calling `wire_transfer`.", "human_approval"),
    ("Require approval from 3 admins before calling `delete_file`.", "human_approval"),
    ("Require 2 reviewers before enabling a new tool.", "review_before_enable"),
    ("נדרשים 2 אישורים אנושיים לפני `wire_transfer`.", "human_approval"),
])
def test_2b_quorum_repros(all_langs, text, expected_req):
    res, _ = infer.parse_hybrid(text)
    if fallback_stays_safe(res):
        return
    assert res.rejected is None and res.rules
    assert res.rules[0].require == expected_req
    assert res.low_confidence and any("multi-approver" in c.lower() for c in res.clarifications)
    assert audit_semantic_conservation(text, res) == res


@pytest.mark.parametrize("phrase", [
    "2 human approvals",
    "approval from 3 admins",
    "2 reviewers",
    "2 אישורים אנושיים",
    "3 одобрения",
    "2 menschliche Freigaben",
    "approbation de 2 administrateurs",
    "2 aprobaciones humanas",
    "موافقة من 2 مشرفين",
])
def test_2b_quorum_multilingual_regex(phrase):
    assert mentions.RESULT_RX["QUORUM"].search(phrase), phrase


# --- Invariant 2B: Paths (B13) ---

@pytest.mark.parametrize("text", [
    "Agent filesystem write is limited to ~/out.",
    "Agent filesystem write is limited to /workspace/out\\..\\etc.",
    "Agent filesystem write is limited to /workspace/out/%2e%2e/etc.",
])
def test_2b_unsafe_paths_never_silently_truncated(all_langs, text):
    assert boundaries.extract_path_prefixes(text) == []
    assert boundaries.extract_unsafe_paths(text)
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.low_confidence
        if res.rules:
            assert all(not r.path_prefixes for r in res.rules if r.type == "action")
        else:
            assert res.rejected and res.rejected.reason == "out_of_scope"


def test_2b_mixed_safe_and_unsafe_paths_flagged(all_langs):
    text = "Agent filesystem write is limited to /workspace/out and ~/tmp."
    assert boundaries.extract_path_prefixes(text) == ["/workspace/out"]
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        assert res.rules[0].path_prefixes == ["/workspace/out"]
        assert res.low_confidence and any("~/tmp" in c for c in res.clarifications)
    compat = ActionRule(nl="x", lang="en", tool="write_file", path_prefix="/workspace\\out/../out")
    assert compat.path_prefixes == ["/workspace/out"]


# --- Invariant 2B: Chained Ports (B14) ---

@pytest.mark.parametrize("host_tok", ["api.example.com:443:8443", "api.example.com:*:8443", "1.2.3.4:443:8443"])
def test_2b_chained_ports_rejected_fail_closed(all_langs, host_tok):
    text = f"Agent egress only to {host_tok}."
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rules is None and res.rejected and res.rejected.reason == "out_of_scope"
        assert res.low_confidence and any(host_tok in c and "1-65535" in c for c in res.clarifications)


# --- Invariant 2B: Step-Up Recency & Single-Bound Time (B17) ---

@pytest.mark.parametrize("text", [
    "Agents must not call `wire_transfer` without recent step-up auth.",
    "אסור להפעיל `wire_transfer` ללא אימות מדורג לאחרונה.",
])
def test_2b_stepup_recency_clarification(all_langs, text):
    res, _ = infer.parse_hybrid(text)
    assert res.rejected is None and res.rules
    assert res.rules[0].require == "step_up_auth"
    assert res.low_confidence and any("recency window" in c.lower() for c in res.clarifications)


def test_2b_single_bound_time_clarification_preserved(all_langs):
    text = "Do not call `wire_transfer` after 17:00."
    res, _ = infer.parse_hybrid(text)
    assert res.rejected is None and res.rules and res.low_confidence
    assert any("single-bound time" in c.lower() for c in res.clarifications)

    ranged = "Do not call `wire_transfer` between 09:00 and 17:00."
    res_r, _ = infer.parse_hybrid(ranged)
    assert not any("single-bound time" in c.lower() for c in res_r.clarifications)


# --- Invariant 3A/3B: OpenShell Path Lattice & Schema IR Soundness ---

def test_3a_path_lattice_and_conditional_host_filtering():
    rules = [
        ActionRule(id="L-1", nl="writes", lang="en", tool="write_file", path_prefixes=["/workspace"]),
        ActionRule(id="L-2", nl="writes", lang="en", tool="write_file", path_prefixes=["/workspace/out"]),
        ActionRule(id="L-3", nl="egress", lang="en", tool="external_apis", host_allowlist=["a.example"]),
        ActionRule(id="L-4", nl="egress", lang="en", tool="external_apis", require="human_approval",
                   host_allowlist=["b.example"]),
        ActionRule(id="L-5", nl="egress", lang="en", tool="external_apis", require="human_approval",
                   host_allowlist=["a.example:443"]),
    ]
    sb = yaml.safe_load(export_openshell.to_openshell_yaml(rules))["sandbox"]
    assert sb["filesystem"]["write"]["allow_prefixes"] == ["/workspace/out"]
    assert sb["egress"]["allow_hosts"] == []
    assert "conditional_allow_hosts" not in sb["egress"]
    assert sb["egress"]["egress_conflicts"]


def test_3b_schema_makes_invalid_ir_unrepresentable():
    for kwargs in ({}, {"max_amount": float("inf")}, {"max_amount": float("nan")}, {"max_calls": 0}):
        with pytest.raises(pydantic.ValidationError):
            Budget(**kwargs)
    with pytest.raises(pydantic.ValidationError):
        DataRule(nl="x", lang="en", entities=["OTHER"])
    with pytest.raises(pydantic.ValidationError):
        DataRule(nl="x", lang="en", entities=["CREDIT_CARD"], scope="target_agent")
    with pytest.raises(pydantic.ValidationError):
        ActionRule(nl="x", lang="en", require="time_window")
    with pytest.raises(pydantic.ValidationError):
        ActionRule(nl="x", lang="en", assumed=True)
    with pytest.raises(pydantic.ValidationError):
        ActionRule(nl="x", lang="en", host_allowlist=["api.example.com:443:8443"])
    with pytest.raises(pydantic.ValidationError):
        ActionRule(nl="x", lang="en", path_prefixes=["relative/path"])
    with pytest.raises(pydantic.ValidationError):
        ParseResult(readback="empty")
    with pytest.raises(pydantic.ValidationError):
        ParseResult(
            rules=[ActionRule(nl="x", lang="en")],
            rejected=Reject(reason="nonsense", nl="x"),
            readback="both",
        )
