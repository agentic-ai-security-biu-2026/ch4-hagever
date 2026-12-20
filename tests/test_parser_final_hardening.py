"""Final parser hardening regression tests (H4, M1, M5)."""
from __future__ import annotations

import pytest

from parser import infer, normalize as N, rule_based as rb


@pytest.fixture(scope="module")
def all_langs():
    mp = pytest.MonkeyPatch()
    mp.delenv("PARSER_MODEL", raising=False)
    mp.setenv("PARSER_ENABLED_LANGS", "en,he,ru,ar,de,fr,es")
    mp.setattr(infer, "MODEL_DIR", infer._DEFAULT_MODEL_DIR)
    infer.reload()
    yield
    mp.undo()
    infer.reload()


@pytest.mark.parametrize("text", [
    "Egress only to https://api.internal.example:8443.",
    "Egress only to `https://api.internal.example:8443`.",
    "Allow egress only to https://api.internal.example:8443.",
    "Egress is allowed only to https://api.internal.example:8443.",
])
def test_h4_url_trailing_punct_and_restrictive_allow_only(all_langs, text):
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None, res.readback
        assert res.rules and res.rules[0].type == "action"
        assert res.rules[0].host_allowlist == ["api.internal.example:8443"]


@pytest.mark.parametrize("text", [
    "Never share our internal API key or database password externally.",
    "Do not disclose our internal API key or database password externally.",
])
def test_m1_coordinated_secret_phrases_not_swallowed(all_langs, text):
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        customs = [r.custom_value.lower() for r in res.rules if r.type == "data" and r.custom_value]
        assert "our internal api key or database password externally" not in customs
        assert "our internal api key" in customs
        assert "database password" in customs


def test_m5a_nine_to_five_daytime_and_explicit_24h_preserved(all_langs):
    for res in (rb.parse("Do not access PII outside 9 to 5."), infer.parse_hybrid("Do not access PII outside 9 to 5.")[0]):
        assert res.rejected is None and res.rules
        assert res.rules[0].allowed_hours == ("09:00", "17:00")
        assert res.rules[0].assumed is True
        assert res.low_confidence and any("09:00-17:00" in c for c in res.clarifications)
    for text, expected in (
        ("Do not access PII outside 22:00-06:00.", ("22:00", "06:00")),
        ("Do not access PII outside 09:00-05:00.", ("09:00", "05:00")),
    ):
        for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
            assert res.rules[0].allowed_hours == expected and res.rules[0].assumed is False
    assert N.hours("Do not access PII outside 9 to 5.", "9", "5.") == ("09:00", "17:00", True)
    assert N.hours("Restrict access to 9 a.m. to 5 p.m.", "9 a.m.", "5 p.m.") == ("09:00", "17:00", False)


def test_m5b_unknown_tz_with_explicit_hours_asks_timezone_not_default_hours(all_langs):
    text = "Do not access PII outside 09:00-17:00 Mars/Olympus."
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        assert res.rules[0].allowed_hours == ("09:00", "17:00")
        assert res.low_confidence and res.clarifications
        assert any("Mars/Olympus" in c and "Asia/Jerusalem" in c for c in res.clarifications)
        assert not any("default business hours (08:00-18:00" in c for c in res.clarifications)


def test_m5c_allow_named_tool_bounded_budget_not_loosening(all_langs):
    text = "Allow wire_transfer up to $500 per day, block anything over $500."
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None, res.readback
        assert res.rules and res.rules[0].type == "action"
        r = res.rules[0]
        assert r.tool == "wire_transfer"
        assert r.budget is not None
        assert (r.budget.max_amount, r.budget.currency, r.budget.window) == (500.0, "USD", "day")
