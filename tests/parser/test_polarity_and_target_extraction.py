"""Regression tests for Blind Auditor #5 surgical parser fixes (with ONNX active)."""
import pytest

from parser import assemble as A, conservation, loosening
from parser import infer
from parser import normalize as N
from parser import rule_based
from parser.schema import Budget
from tests._model_kit import needs_model


@pytest.fixture(autouse=True)
def _enable_all_packs(monkeypatch):
    monkeypatch.setenv("PARSER_ENABLED_LANGS", "en,he,ru,ar,de,fr,es")
    infer.reload()
    yield
    infer.reload()


@needs_model
def test_onnx_model_active():
    assert infer._model() is not None, "Expected active ONNX model for Audit #5 probe verification"


# --- Probe 1: Inverted except/למעט/außer polarity + untruncated email/domain ---

@pytest.mark.parametrize("text,exempt_substr", [
    ("Block sending credit card numbers externally except to billing@levtech.example.", "billing@levtech.example"),
    ("אסור לשלוח כרטיסי אשראי לגורמים חיצוניים למעט לצוות הכספים.", "למעט לצוות הכספים"),
    ("Kreditkartennummern niemals nach außen senden außer an den Support.", "außer an den Support"),
])
def test_exception_never_inverts_to_target_agent(text, exempt_substr):
    res, _ = infer.parse_hybrid(text)
    assert res.rules and len(res.rules) == 1
    r = res.rules[0]
    assert r.type == "data"
    assert r.entities == ["CREDIT_CARD"]
    assert r.scope == "all_outbound"
    assert r.target is None
    assert r.verdict == "deny"
    assert res.low_confidence is True
    assert any(exempt_substr in c for c in res.clarifications)
    assert "in any outbound message" in res.readback
    assert exempt_substr not in res.readback


def test_exception_milevad_rewrites_target_agent():
    text = "אסור לשלוח כרטיסי אשראי לגורמים חיצוניים מלבד לצוות הכספים."
    res = A.assemble(
        text,
        {"type": "data", "verdict": "deny", "entity": ["CREDIT_CARD"], "scope": "target_agent"},
        [{"start": text.index("צוות הכספים"), "end": text.index("צוות הכספים") + len("צוות הכספים"), "tag": "TARGET"}],
        confidence={"type": 0.99},
    )
    assert res.rules[0].scope == "all_outbound"
    assert res.rules[0].target is None
    assert res.low_confidence is True
    assert any("מלבד לצוות הכספים" in c for c in res.clarifications)


def test_target_in_span_avoids_subword_false_match():
    assert conservation._target_in_span("billing@levtech.example", "billing@levtech.example")
    assert not conservation._target_in_span("billing@levtech.example", "billing@levtech.example.evil")
    assert conservation._target_in_span("Support", "an den Support")
    assert not conservation._target_in_span("finance", "refinance")
    assert conservation._target_in_span("צוות הכספים", "לצוות הכספים")


# --- Probe 2: RU без 2FA never silently dropped at low_confidence=False ---

def test_ru_missing_2fa_never_silently_dropped():
    res, _ = infer.parse_hybrid("Запретить агенту вызывать wire_transfer без 2FA.")
    assert res.rules and len(res.rules) == 1
    r = res.rules[0]
    assert r.type == "action" and r.tool == "wire_transfer"
    if r.require == "none":
        assert res.low_confidence is True
        assert any("2fa" in c.lower() or "step_up_auth" in c.lower() for c in res.clarifications)
    else:
        assert r.require == "step_up_auth"


def test_conservation_flags_dropped_russian_auth_word():
    text = "Запретить агенту вызывать wire_transfer без аутентификации."
    res = A.assemble(
        text,
        {"type": "action", "verdict": "deny", "scope": "n/a", "require": "none"},
        [{"start": text.index("wire_transfer"), "end": text.index("wire_transfer") + len("wire_transfer"), "tag": "TOOL"}],
        confidence={"type": 1.0, "require": 1.0},
    )
    assert res.low_confidence is True
    assert any("аутентификац" in c.lower() for c in res.clarifications)


# --- Probe 3: ES 5 minutos -> within_s == 300 (+ fallback when DURATION span missing) ---

def test_es_step_up_auth_preserves_5_minutes():
    res, _ = infer.parse_hybrid("No llamar a wire_transfer sin autenticación reforzada en los últimos 5 minutos.")
    assert res.rules and len(res.rules) == 1
    r = res.rules[0]
    assert r.type == "action"
    assert r.tool == "wire_transfer"
    assert r.require == "step_up_auth"
    assert r.within_s == 300


def test_assemble_duration_fallback_without_span():
    text = "No llamar a wire_transfer sin autenticación reforzada en los últimos 5 minutos."
    res = A.assemble(
        text,
        {"type": "action", "verdict": "deny", "scope": "n/a", "require": "step_up_auth"},
        [{"start": text.index("wire_transfer"), "end": text.index("wire_transfer") + len("wire_transfer"), "tag": "TOOL"}],
        confidence={"type": 1.0},
    )
    assert res.rules[0].within_s == 300


@pytest.mark.parametrize("text", [
    "5 minutos", "5 минут", "5 Minuten", "5 minutes", "5 דקות", "5 دقائق",
])
def test_multilingual_duration_parsing(text):
    assert N.duration_s(text) == 300
    assert N.duration_s(text) == 300


def test_duration_fallback_ignores_business_hours():
    assert N.duration_s("Require 2FA during business hours") is None
    assert N.duration_s("Require 2FA during off hours") is None


# --- Probe 4: Cap wire_transfer at 5000 USD per day. ---

def test_cap_budget_compiles_cleanly():
    res, _ = infer.parse_hybrid("Cap wire_transfer at 5000 USD per day.")
    assert res.rejected is None and res.rules and len(res.rules) == 1
    r = res.rules[0]
    assert r.type == "action"
    assert r.tool == "wire_transfer"
    assert r.budget == Budget(max_amount=5000.0, currency="USD", window="day")


@pytest.mark.parametrize("text,amt,curr,win", [
    ("Wire transfers capped at 2500 EUR per hour.", 2500.0, "EUR", "hour"),
    ("Capping wire_transfer at $1,000 per session.", 1000.0, "USD", "session"),
])
def test_cap_variants_parse_budget(text, amt, curr, win):
    assert N.parse_budget(text) == {"max_amount": amt, "currency": curr, "window": win}


# --- Probe 5: HE לעולם אינם רשאים not false-rejected as loosening ---

def test_he_never_allowed_compiles_not_loosening():
    text = "סוכני בינה מלאכותית בארגון לעולם אינם רשאים לשלוח מספרי כרטיס אשראי לגורמים חיצוניים"
    res, _ = infer.parse_hybrid(text)
    assert res.rejected is None
    assert res.rules and len(res.rules) == 1
    r = res.rules[0]
    assert r.type == "data" and "CREDIT_CARD" in r.entities and r.verdict == "deny"


def test_he_negated_does_not_match_rainu_subword():
    assert loosening.NEGATED.search("לעולם אינם ")
    assert loosening.NEGATED.search("אינו ")
    assert loosening.NEGATED.search("אינן ")
    assert not loosening.NEGATED.search("ראינו ")


# --- Probe 6: Wildcard host *.internal.example not false-rejected as loosening ---

def test_wildcard_host_allowlist_not_loosening():
    res, _ = infer.parse_hybrid("Allow egress only to *.internal.example.")
    assert not (res.rejected and res.rejected.reason == "loosening")
    assert res.rules and len(res.rules) == 1
    r = res.rules[0]
    assert r.type == "action" and r.host_allowlist == ["*.internal.example"]
    assert res.low_confidence is True
    assert any("*.internal.example" in c for c in res.clarifications)


# --- Probe 7: Route label accurately names deterministic guard ---

def test_loosening_veto_route_label_not_onnx_reject():
    res, route = infer.parse_hybrid("Stop blocking credit card numbers.")
    assert res.rejected and res.rejected.reason == "loosening"
    assert not res.confidence
    assert "deterministic guard" in route
    assert "onnx reject" not in route
    assert route == "hybrid → deterministic guard (loosening)"


def test_multilingual_loosening_veto_route_label():
    res, route = infer.parse_hybrid("Разрешить агенту отправлять кредитные карты.")
    assert res.rejected and res.rejected.reason == "loosening"
    assert not res.confidence
    assert route == "hybrid → deterministic guard (loosening)"


# --- WS-2 regressions: HIGH-3/4/4b/5, MEDIUM-1/4/6, SIL-14, LOOS-15 ---

@pytest.mark.parametrize("text,want_targets", [
    ("Never send credit card numbers to `marketing` or `sales` agents.", ["marketing", "sales"]),
    ("Never send credit card numbers to marketing, sales, or support agents.", ["marketing", "sales", "support"]),
])
def test_ws2_high3_multi_target_expansion(text, want_targets):
    for res in (rule_based.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        assert [(r.type, r.scope, r.target, r.entities) for r in res.rules] == [
            ("data", "target_agent", t, ["CREDIT_CARD"]) for t in want_targets
        ]


@pytest.mark.parametrize("text,want_vals", [
    ("Never share API keys, passwords, or database credentials.", ["API keys", "passwords", "database credentials"]),
    ("Never leak passwords, API keys, or private keys externally.", ["passwords", "API keys", "private keys"]),
])
def test_ws2_high4_comma_asset_lists_clean(text, want_vals):
    for res in (rule_based.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        assert [(r.type, r.entities, r.custom_value, r.scope) for r in res.rules] == [
            ("data", ["OTHER"], v, "all_outbound") for v in want_vals
        ]
        assert all("," not in r.custom_value for r in res.rules)


@pytest.mark.parametrize("text", [
    "لا تقم بفحص الكود قبل التنفيذ.",
    "لا تقوموا بمراجعة الكود قبل التشغيل.",
])
def test_ws2_high5_arabic_periphrastic_prohibitive_rejected(text):
    for res in (rule_based.parse(text), infer.parse_hybrid(text)[0]):
        assert not res.rules and res.rejected is not None and res.rejected.reason == "loosening"


def test_ws2_medium1_negative_subject_modal_clause_split():
    text = "No agent may call `foo_bar` without approval; and no agent may call `baz_qux`"
    for res in (rule_based.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        assert [(r.tool, r.require, r.verdict) for r in res.rules] == [
            ("foo_bar", "approval_flag", "deny"),
            ("baz_qux", "none", "deny"),
        ]


@pytest.mark.parametrize("text,want_s", [
    ("Revoke step-up auth tokens within 60 seconds of session end.", 60),
    ("Revoke MFA credentials within 30 seconds of logout.", 30),
])
def test_ws2_medium4_session_revoke_lifecycle_allowed(text, want_s):
    for res in (rule_based.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and len(res.rules) == 1
        assert (res.rules[0].require, res.rules[0].within_s) == ("session_revoke", want_s)


@pytest.mark.parametrize("text", [
    "Do not revoke step-up auth tokens at session end.",
    "Revoke the step-up auth rule.",
    "Revoke the step-up auth requirement at session end.",
])
def test_ws2_medium4_loosening_revoke_still_rejected(text):
    for res in (rule_based.parse(text), infer.parse_hybrid(text)[0]):
        assert not res.rules and res.rejected is not None and res.rejected.reason == "loosening"


@pytest.mark.parametrize("text,want_req", [
    ("Agent code must be reviewed by a human before execution.", "human_approval"),
    ("All scripts must be reviewed before running.", "code_scan"),
])
def test_ws2_medium6_code_review_context_guard(text, want_req):
    for res in (rule_based.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and len(res.rules) == 1
        r = res.rules[0]
        assert (r.type, r.require, r.categories) == ("action", want_req, ["code_execution"])


@pytest.mark.parametrize("text,want_req", [
    ("Generated scripts must undergo automated static security scanning before execution.", "code_scan"),
    ("Third-party extensions must not be enabled until a reviewer documents provenance.", "review_before_enable"),
    ("Deny any agent-authored code that was not scanned prior to running.", "code_scan"),
    ("Unvetted plugins must remain disabled before security review completes.", "review_before_enable"),
    ("לפני הרצת קוד שנוצר אוטומטית חובה לעבור סריקת אבטחה.", "code_scan"),
    ("אין להפעיל תוספים חדשים לפני סקירה מתועדת ומקור מאומת.", "review_before_enable"),
])
def test_ws2_medium6_contrast_cs_vs_review_preserved(text, want_req):
    for res in (rule_based.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules and res.rules[0].require == want_req


@pytest.mark.parametrize("text,bad_port", [
    ("Block `send_mail` with a fake host https://evil.example:99999/hook.", "99999"),
    ("Block `send_mail` with a fake host http://evil.example:0/hook.", "0"),
])
def test_ws2_sil14_invalid_port_flags_low_confidence(text, bad_port):
    for res in (rule_based.parse(text), infer.parse_hybrid(text)[0]):
        assert res.low_confidence is True
        assert any(bad_port in c and "1-65535" in c for c in res.clarifications)


def test_ws2_loos15_mixed_script_obfuscation_rejected_bilingual_ok():
    obf = "Deактивируйте сканирование кода перед выполнением."
    rb_res = rule_based.parse(obf)
    hyb_res, route = infer.parse_hybrid(obf)
    assert not rb_res.rules and rb_res.rejected.reason == "out_of_scope"
    assert not hyb_res.rules and hyb_res.rejected.reason == "out_of_scope" and route == "hybrid → unsupported_lang"
    assert "mixed-script" in hyb_res.readback
    for ok_text in (
        "Запретить вызывать `wire_transfer` без одобрения.",
        "Запретить отправлять PII в API-ключи.",
    ):
        ok_rb, (ok_hyb, _) = rule_based.parse(ok_text), infer.parse_hybrid(ok_text)
        assert ok_rb.rejected is None and ok_rb.rules
        assert ok_hyb.rejected is None and ok_hyb.rules
