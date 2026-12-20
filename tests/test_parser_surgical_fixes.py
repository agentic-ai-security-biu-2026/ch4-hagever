"""Regression tests for Blind Auditor #5 surgical parser fixes (with ONNX active)."""
import pytest

from parser import assemble as A
from parser import infer
from parser import normalize as N
from parser import rule_based
from parser.schema import Budget


@pytest.fixture(autouse=True)
def _enable_all_packs(monkeypatch):
    monkeypatch.setenv("PARSER_ENABLED_LANGS", "en,he,ru,ar,de,fr,es")
    infer.reload()
    yield
    infer.reload()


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
    assert A._target_in_span("billing@levtech.example", "billing@levtech.example")
    assert not A._target_in_span("billing@levtech.example", "billing@levtech.example.evil")
    assert A._target_in_span("Support", "an den Support")
    assert not A._target_in_span("finance", "refinance")
    assert A._target_in_span("צוות הכספים", "לצוות הכספים")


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
    assert N.duration_s(text, require_explicit=True) == 300


def test_duration_fallback_ignores_business_hours():
    assert N.duration_s("Require 2FA during business hours", require_explicit=True) is None
    assert N.duration_s("Require 2FA during off hours", require_explicit=True) is None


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
    assert rule_based.NEGATED.search("לעולם אינם ")
    assert rule_based.NEGATED.search("אינו ")
    assert rule_based.NEGATED.search("אינן ")
    assert not rule_based.NEGATED.search("ראינו ")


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
