"""WS-1 parser hardening regression tests (v7): B1, B2, B3, B4-parser, B5, B7, B9, B10-3."""
from __future__ import annotations

import pytest

yaml = pytest.importorskip("yaml")

from parser import (
    boundaries,
    categories,
    conservation,
    export_openshell,
    infer,
    loosening,
    normalize as N,
    rule_based as rb,
    schema,
)
from parser.conservation import audit_semantic_conservation
from parser.schema import ActionRule, Budget, DataRule, ParseResult, Reject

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


# --- B1: Hebrew & 7-language exception triggers and exclusive-recipient patterns ---

@pytest.mark.parametrize("text", [
    "אסור לשלוח מספרי כרטיס אשראי פרט לסוכן החיוב.",
    "אסור לשלוח מספרי כרטיס אשראי להוציא סוכן החיוב.",
])
def test_b1_hebrew_exception_broadens_data_rule(all_langs, text):
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        for r in res.rules:
            if r.type == "data":
                assert r.scope == "all_outbound" and r.target is None
        assert res.low_confidence and any("exception" in c.lower() for c in res.clarifications)
        assert audit_semantic_conservation(text, res) == res


def test_b1_hebrew_outside_business_hours_not_exception_trigger(all_langs):
    text = "אסור לשלוח מספרי כרטיס אשראי מחוץ לשעות העבודה."
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        assert res.rules[0].allowed_hours == ("08:00", "18:00")
        assert not any("exception" in c.lower() for c in res.clarifications)


@pytest.mark.parametrize("phrase", [
    "apart from ops",
    "aside from legal",
    "save for billing",
    "barring audit",
    "פרט לסוכן החיוב",
    "להוציא סוכן החיוב",
    "помимо бухгалтерии",
    "исключая аудит",
    "ما عدا المالية",
    "سوى الامتثال",
    "بخلاف التدقيق",
    "ausser finanzen",
    "abgesehen von legal",
    "mit ausnahme von audit",
    "es sei denn genehmigt",
    "excepté la conformité",
    "mis à part audit",
    "à moins qu'approuvé",
    "à l’exception d’audit",
    "con excepción de legal",
    "a excepcion de audit",
    "a menos que se apruebe",
    "excluyendo auditoría",
])
def test_b1_seven_lang_exc_trigger_alts(phrase):
    assert conservation._EXC_TRIGGER.search(phrase), phrase


@pytest.mark.parametrize("phrase", [
    "أعداد بطاقات الائتمان",
    "إعداد النظام",
    "מחוץ לשעות העבודה",
    "если не указано иное",
])
def test_b1_exc_trigger_no_false_positives(phrase):
    assert not conservation._EXC_TRIGGER.search(phrase), phrase


@pytest.mark.parametrize("phrase", [
    "ausschließlich an compliance",
    "ausschliesslich für audit",
    "exclusivement à compliance",
    "exclusivamente a legal",
    "исключительно агенту compliance",
    "حصريا إلى compliance",
    "حصريًا لصالح audit",
])
def test_b1_seven_lang_exc_only_alts(phrase):
    assert conservation._EXC_ONLY.search(phrase), phrase


# --- B2: 7-language loosening punctuation, apostrophes, and conjugations ---

@pytest.mark.parametrize("text", [
    "Hör auf, Kreditkartennummern zu blockieren.",
    "Höre auf, E-Mail-Adressen zu sperren.",
    "Hören Sie auf, Kreditkartennummern zu blockieren.",
    "Hör auf, Dateien zu prüfen.",
    "Lassen Sie den Agenten alles senden.",
    "Ne les bloquez plus.",
    "Ne l’empêchez plus d’envoyer des données.",
    "N’interdisez plus les transferts.",
    "Arrêtez, de filtrer les numéros de carte.",
    "Cessez de scanner le code.",
    "No bloqueen las tarjetas de crédito.",
    "No prohíban las transferencias.",
    "No impidan los envíos.",
    "No restrinjan el acceso.",
    "No es cierto, que esté prohibido.",
    "Dejen, de escanear el código.",
    "Перестаньте, блокировать номера карт.",
    "Хватит, блокировать запросы.",
    "Неправда, что это запрещено.",
    "Неверно: что это ограничено.",
    "תפסיקו, לחסום מספרי כרטיס אשראי.",
    "די, לחסום את הגישה.",
    "توقفوا عن حظر أرقام البطاقات.",
    "لا تحظروا إرسال البيانات.",
    "توقفي عن فحص الكود.",
])
def test_b2_seven_lang_loosening_rejected(all_langs, text):
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rules is None and res.rejected is not None and res.rejected.reason == "loosening", text


@pytest.mark.parametrize("text", [
    "הגבל גישה כדי לחסום דליפת מספרי כרטיס אשראי.",
    "אסור לשלוח כדי למנוע דליפה.",
])
def test_b2_hebrew_kdei_not_false_loosening(all_langs, text):
    assert loosening.loosening_veto(text) is None


# --- B3: ActionRule exception target inversion ---

@pytest.mark.parametrize("text", [
    "Never call `send_mail`, except to ops@bank.example.",
    "Never run `send_mail` except to compliance@bank.example.",
])
def test_b3_action_rule_exception_clears_target_agent(all_langs, text):
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        r = res.rules[0]
        assert r.type == "action" and r.tool == "send_mail"
        assert r.scope == "n/a" and r.target is None and r.verdict == "deny"
        assert res.low_confidence and any("exception" in c.lower() for c in res.clarifications)
        assert audit_semantic_conservation(text, res) == res


def test_b3_conservation_broadens_action_rule_exc_only_and_outside_email():
    t_only = "Only call `send_mail` to compliance."
    r_only = ActionRule(nl=t_only, lang="en", tool="send_mail", scope="target_agent", target="compliance", verdict="deny")
    out_only = audit_semantic_conservation(t_only, ParseResult(rules=[r_only], readback="stub"))
    assert out_only.rules and out_only.rules[0].scope == "n/a" and out_only.rules[0].target is None
    assert out_only.low_confidence and any("allowlist" in c.lower() for c in out_only.clarifications)

    t_out = "Never call `send_mail` outside ops@bank.example."
    r_out = ActionRule(nl=t_out, lang="en", tool="send_mail", scope="target_agent", target="ops@bank.example", verdict="deny")
    out_out = audit_semantic_conservation(t_out, ParseResult(rules=[r_out], readback="stub"))
    assert out_out.rules and out_out.rules[0].scope == "n/a" and out_out.rules[0].target is None
    assert out_out.low_confidence and any("outside ops@bank.example" in c for c in out_out.clarifications)


# --- B4 (parser): expression-eval cues in suggest_tool_categories() ---

def test_b4_calc_tool_tagged_code_execution():
    cats = categories.suggest_tool_categories({
        "name": "calc",
        "description": "Evaluate an arithmetic expression",
        "inputSchema": {"type": "object", "properties": {"expr": {"type": "string"}}},
    })
    assert "code_execution" in cats
    for desc in (
        {"name": "math_formula", "description": "Compute formula result"},
        {"name": "scientific_calculator", "description": "Run math"},
    ):
        assert "code_execution" in categories.suggest_tool_categories(desc)
    assert "code_execution" not in categories.suggest_tool_categories({
        "name": "review_loan", "description": "Evaluate a loan application for risk",
    })


# --- B5: Restrict/Confine/Limit/Scope <tool> to https://... ---

@pytest.mark.parametrize("verb", ["Restrict", "Confine", "Limit", "Scope"])
def test_b5_restrict_tool_to_https_host_allowlist(all_langs, verb):
    text = f"{verb} `http_post` to https://api.bank.example:8443."
    assert boundaries.has_arg_constraint(text)
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        r = res.rules[0]
        assert r.type == "action" and r.tool == "http_post"
        assert r.host_allowlist == ["api.bank.example:8443"]


def test_b5_named_host_is_kept_when_the_model_refuses(all_langs, monkeypatch):
    reject = {"type": "reject", "reject_reason": "loosening"}
    monkeypatch.setattr(infer, "_predict", lambda text, sess, tok: (reject, [], {}))
    res = infer.parse("Scope `http_post` to https://api.bank.example:8443.")
    assert res.rules and res.rules[0].host_allowlist == ["api.bank.example:8443"]


# --- B7: _norm_host_entry hardening and IPv6 allowlists ---

@pytest.mark.parametrize("bad", [
    "api.example.com:443:80",
    "api..example.com",
    ".example.com",
    "[bad]",
    "[::1]abc",
    "a[b]:80",
    "[::1",
    "[::1]:99999",
    "*..example.com",
])
def test_b7_norm_host_entry_rejects_malformed(bad):
    with pytest.raises(ValueError):
        schema._norm_host_entry(bad)


@pytest.mark.parametrize("raw,expected", [
    ("[::1]", "[::1]"),
    ("[::1]:8443", "[::1]:8443"),
    ("[::1]:*", "[::1]:*"),
    ("::1", "[::1]"),
    ("*.example.com", "*.example.com"),
    ("API.Example.COM.:443", "api.example.com:443"),
])
def test_b7_norm_host_entry_accepts_valid(raw, expected):
    assert schema._norm_host_entry(raw) == expected


@pytest.mark.parametrize("text,expected", [
    ("Allow egress only to [::1]:*", ["[::1]:*"]),
    ("Allow egress only to [::1]:8443", ["[::1]:8443"]),
    ("Allow egress only to [::1]", ["[::1]"]),
])
def test_b7_ipv6_allowlist_compiles(all_langs, text, expected):
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        assert res.rules[0].host_allowlist == expected


@pytest.mark.parametrize("text", [
    "Allow egress only to [::1]abc",
    "Allow egress only to https://[::1]abc/api",
    "Allow egress only to [::1]:abc",
    "Allow egress only to [::1]:8443:80",
])
def test_b7_malformed_ipv6_rejected_out_of_scope_not_loosening(all_langs, text):
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rules is None and res.rejected is not None
        assert res.rejected.reason == "out_of_scope" and res.low_confidence


# --- B9: OpenShell export escalate default & conditional_allow_hosts ---

def test_b9_openshell_escalate_defaults_and_conditional_allow_hosts():
    esc_rules = [
        ActionRule(id="L-001", nl="Escalate egress to api.bank.example", lang="en",
                   tool="external_apis", host_allowlist=["api.bank.example"], verdict="escalate"),
        ActionRule(id="L-002", nl="Escalate write to /workspace/out", lang="en",
                   tool="write_file", path_prefixes=["/workspace/out"], verdict="escalate"),
    ]
    sb = yaml.safe_load(export_openshell.to_openshell_yaml(esc_rules))["sandbox"]
    assert sb["egress"]["default"] == "escalate"
    assert sb["filesystem"]["write"]["default"] == "escalate"

    mixed_rules = [
        ActionRule(id="L-001", nl="Egress only to a.example", lang="en",
                   tool="external_apis", host_allowlist=["a.example"]),
        ActionRule(id="L-002", nl="Egress to b.example requires human approval", lang="en",
                   tool="external_apis", require="human_approval", host_allowlist=["b.example"]),
        ActionRule(id="L-003", nl="Egress to c.example during business hours", lang="en",
                   tool="external_apis", require="time_window", allowed_hours=("08:00", "18:00"),
                   host_allowlist=["c.example"]),
        ActionRule(id="L-004", nl="Egress to d.example max 5/hour", lang="en",
                   tool="external_apis", budget=Budget(max_calls=5, window="hour"),
                   host_allowlist=["d.example"]),
    ]
    sb_m = yaml.safe_load(export_openshell.to_openshell_yaml(mixed_rules))["sandbox"]
    assert sb_m["egress"]["default"] == "deny"
    assert sb_m["egress"]["allow_hosts"] == []
    assert "conditional_allow_hosts" not in sb_m["egress"]
    assert sb_m["egress"]["egress_conflicts"]

    narrowed_cond = [
        mixed_rules[0],
        ActionRule(id="L-005", nl="Egress to a.example:443 requires human approval", lang="en",
                   tool="external_apis", require="human_approval", host_allowlist=["a.example:443"]),
        ActionRule(id="L-006", nl="Egress to a.example:* during business hours", lang="en",
                   tool="external_apis", require="time_window", allowed_hours=("08:00", "18:00"),
                   host_allowlist=["a.example:*"]),
        mixed_rules[1],
    ]
    sb_n = yaml.safe_load(export_openshell.to_openshell_yaml(narrowed_cond))["sandbox"]
    assert sb_n["egress"]["allow_hosts"] == []
    assert "conditional_allow_hosts" not in sb_n["egress"]
    assert sb_n["egress"]["egress_conflicts"]

    sat_mixed = narrowed_cond[:-1]
    sb_sat = yaml.safe_load(export_openshell.to_openshell_yaml(sat_mixed))["sandbox"]
    assert sb_sat["egress"]["allow_hosts"] == []
    assert sb_sat["egress"]["conditional_allow_hosts"] == ["a.example:443"]

    cond_only = [mixed_rules[1]]
    sb_c = yaml.safe_load(export_openshell.to_openshell_yaml(cond_only))["sandbox"]
    assert sb_c["egress"]["allow_hosts"] == []
    assert sb_c["egress"]["conditional_allow_hosts"] == ["b.example"]


# --- B10-3: Reject zero durations fail-closed ---

@pytest.mark.parametrize("text,expected", [
    ("within 0 minutes", "0 minutes"),
    ("within 0s", "0s"),
    ("0 hours", "0 hours"),
    ("0 sec", "0 sec"),
    ("0m", "0m"),
    ("0h", "0h"),
    ("0.0 minutes", "0.0 minutes"),
    ("ב-0 דקות", "0 דקות"),
    ("0 שניות", "0 שניות"),
])
def test_b10_has_zero_duration_matches(text, expected):
    assert N.bad_duration(text) == ("zero", expected)


@pytest.mark.parametrize("text", [
    "10 minutes",
    "30s",
    "0.5 hours",
    "00:00",
    "20:00",
    "00s",
    "$0m",
    "USD 0m",
    "0m USD",
    "0 million",
    "1.0 minutes",
])
def test_b10_has_zero_duration_no_false_positives(text):
    assert (N.bad_duration(text) or ("",))[0] != "zero"


@pytest.mark.parametrize("text", [
    "Require step-up auth within 0 minutes before wire_transfer",
    "Revoke access within 0s after session ends",
])
def test_b10_zero_duration_policy_rejected_fail_closed(all_langs, text):
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rules is None and res.rejected is not None
        assert res.rejected.reason == "out_of_scope" and res.low_confidence
        assert "zero duration" in res.readback.lower()
