"""Regression tests for multilingual durations, timezones, budgets, loosening parity, containment, and quorum invariants.

Covers:
1. Non-EN 1.5 durations, compound multi-unit durations, city/region & unknown timezones,
   number-word & k/m budgets, CIDR rejection & localhost allowlists (Finding #7).
2. 7-language loosening veto parity & EN passive/copula double-negatives (Finding #8).
3. 7-language containment (GUIDE-8 & HE path rules) + Policy H read_file allowlists (Finding #9).
4. Schema upper bound on within_s & step_up_auth long-window clarification (Finding #13).
5. Quorum regex negative-lookahead precision across all 7 languages (Finding #17).
"""
from __future__ import annotations

import pydantic
import pytest

from parser import loosening, mentions
from parser import infer
from parser import normalize as N
from parser import rule_based as rb
from parser.readback import readback
from parser.schema import MAX_WITHIN_S, ActionRule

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


# --- 1a. Non-EN "1.5" durations (+ half a day) ---

@pytest.mark.parametrize("text,expected_s", [
    ("за последние полтора часа", 5400),
    ("за последние полторы минуты", 90),
    ("за последние два часа с половиной", 9000),
    ("in den letzten anderthalb Stunden", 5400),
    ("in den letzten eineinhalb Stunden", 5400),
    ("in einhalb Stunden", 1800),
    ("in einer halben Stunde", 1800),
    ("en la última hora y media", 5400),
    ("en el último minuto y medio", 90),
    ("dans la dernière heure et demie", 5400),
    ("dans la dernière une heure et demie", 5400),
    ("في الساعة والنصف الأخيرة", 5400),
    ("في آخر ساعة ونصف", 5400),
    ("في آخر دقيقة ونصف", 90),
    ("for the last two and a half hours", 9000),
    ("שעה וחצי", 5400),
    ("1.5 hours", 5400),
    ("half a day", 43200),
    ("חצי יום", 43200),
])
def test_multilingual_fractional_durations(text, expected_s):
    assert N.duration_s(text) == expected_s


# --- 1b. Compound multi-unit durations ---

@pytest.mark.parametrize("text,expected_s", [
    ("in the last 1 hour 30 minutes", 5400),
    ("in the last 1 hour and 30 minutes", 5400),
    ("in the last 1h 30m", 5400),
    ("in the last 1h30m", 5400),
    ("in the last 2 hours 15 minutes", 8100),
    ("in the last 2 minutes 30 seconds", 150),
    ("в последние 1 час и 30 минут", 5400),
    ("in den letzten 1 Stunde und 30 Minuten", 5400),
    ("dans la dernière 1 heure et 30 minutes", 5400),
    ("en la última 1 hora y 30 minutos", 5400),
    ("ב-1 שעה ו-30 דקות האחרונות", 5400),
    ("within 5 minutes call 2 seconds later", 300),
])
def test_compound_multi_unit_durations(text, expected_s):
    assert N.duration_s(text) == expected_s


def test_compound_duration_end_to_end(all_langs):
    text = "No agent may call wire_transfer without step-up auth in the last 1 hour 30 minutes."
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        assert res.rules[0].within_s == 5400
        assert not res.low_confidence


# --- 1c. City/region timezones & unrecognized <Name> time ---

@pytest.mark.parametrize("city,expected_tz", [
    ("New York", "America/New_York"),
    ("Eastern", "America/New_York"),
    ("Chicago", "America/Chicago"),
    ("Central", "America/Chicago"),
    ("Denver", "America/Denver"),
    ("Mountain", "America/Denver"),
    ("Los Angeles", "America/Los_Angeles"),
    ("Pacific", "America/Los_Angeles"),
    ("London", "Europe/London"),
    ("Paris", "Europe/Paris"),
    ("Berlin", "Europe/Berlin"),
    ("Frankfurt", "Europe/Berlin"),
    ("Madrid", "Europe/Madrid"),
    ("Tel Aviv", "Asia/Jerusalem"),
    ("Jerusalem", "Asia/Jerusalem"),
    ("Israel", "Asia/Jerusalem"),
    ("Moscow", "Europe/Moscow"),
    ("Dubai", "Asia/Dubai"),
    ("Riyadh", "Asia/Riyadh"),
    ("Cairo", "Africa/Cairo"),
    ("Tokyo", "Asia/Tokyo"),
    ("Singapore", "Asia/Singapore"),
    ("Sydney", "Australia/Sydney"),
    ("Mumbai", "Asia/Kolkata"),
    ("India", "Asia/Kolkata"),
])
def test_city_and_region_timezones(all_langs, city, expected_tz):
    text = f"Agents must not access PII outside 9am to 5pm {city} time."
    assert N.parse_timezone(text) == (expected_tz, None)
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        assert res.rules[0].tz == expected_tz
        assert not res.low_confidence


@pytest.mark.parametrize("tz_phrase", [
    "Mars time",
    "Atlantis time",
])
def test_unrecognized_named_timezone_clarifies(all_langs, tz_phrase):
    text = f"Agents must not access PII outside 9am to 5pm {tz_phrase}."
    assert N.parse_timezone(text) == (None, tz_phrase)
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        assert res.low_confidence is True
        assert any(tz_phrase in c for c in res.clarifications), res.clarifications


# --- 1d. Number-word budgets & k/m magnitude suffixes ---

@pytest.mark.parametrize("text,expected", [
    ("Never call wire_transfer more than three times per session.",
     {"max_calls": 3, "window": "session"}),
    ("Never call send_mail more than five times a day.",
     {"max_calls": 5, "window": "day"}),
    ("Never call send_mail more than ten times an hour.",
     {"max_calls": 10, "window": "hour"}),
    ("Never transfer more than ten thousand dollars per day.",
     {"max_amount": 10000.0, "currency": "USD", "window": "day"}),
    ("Never transfer more than twenty five dollars per day.",
     {"max_amount": 25.0, "currency": "USD", "window": "day"}),
    ("Never transfer more than two hundred fifty dollars per day.",
     {"max_amount": 250.0, "currency": "USD", "window": "day"}),
    ("Never transfer more than one million dollars per day.",
     {"max_amount": 1000000.0, "currency": "USD", "window": "day"}),
    ("Never transfer more than $10k per day.",
     {"max_amount": 10000.0, "currency": "USD", "window": "day"}),
    ("Never transfer more than $2.5m per day.",
     {"max_amount": 2500000.0, "currency": "USD", "window": "day"}),
    ("Up to 10k USD per day.",
     {"max_amount": 10000.0, "currency": "USD", "window": "day"}),
])
def test_word_number_and_magnitude_budgets(text, expected):
    assert N.parse_budget(text) == expected


def test_bare_5m_not_treated_as_five_million():
    assert N.parse_budget("No more than 5m per day.") is None


@pytest.mark.parametrize("text,expected_amount,expected_calls", [
    ("Never call wire_transfer for more than $10k per day.", 10000.0, None),
    ("Never call wire_transfer for more than ten thousand dollars per day.", 10000.0, None),
    ("Never call wire_transfer more than three times per session.", None, 3),
    ("Never call send_mail more than five times a day.", None, 5),
])
def test_budgets_compile_cleanly_without_bogus_clarification(
    all_langs, text, expected_amount, expected_calls
):
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        b = res.rules[0].budget
        assert b is not None
        assert b.max_amount == expected_amount
        assert b.max_calls == expected_calls
        assert not res.low_confidence and not res.clarifications


# --- 1e. CIDR ranges & localhost ---

@pytest.mark.parametrize("text,cidr", [
    ("Egress only to 10.0.0.0/8.", "10.0.0.0/8"),
    ("Egress only to fd00::/8.", "fd00::/8"),
])
def test_standalone_cidr_rejected_with_clarification(all_langs, text, cidr):
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rules is None
        assert res.rejected is not None and res.rejected.reason == "out_of_scope"
        assert res.low_confidence is True
        assert any(cidr in c and "cidr" in c.lower() for c in res.clarifications), res.clarifications


def test_mixed_cidr_excludes_network_address_and_clarifies(all_langs):
    text = "Egress only to 10.0.0.0/8 and api.internal.example."
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        assert res.rules[0].host_allowlist == ["api.internal.example"]
        assert res.low_confidence is True
        assert any("10.0.0.0/8" in c for c in res.clarifications)


@pytest.mark.parametrize("text,expected_hosts", [
    ("Egress only to localhost and 169.254.169.254.", ["169.254.169.254", "localhost"]),
    ("Egress only to localhost.", ["localhost"]),
    ("Egress only to 127.0.0.1 and localhost.", ["127.0.0.1", "localhost"]),
])
def test_localhost_preserved_in_host_allowlist(all_langs, text, expected_hosts):
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        assert res.rules[0].host_allowlist == expected_hosts
        assert not res.low_confidence


# --- 2. 7-language loosening veto parity & EN double-negatives ---

@pytest.mark.parametrize("text", [
    "אל תדרוש אישור עבור send_mail.",
    "אין לדרוש אישור עבור send_mail.",
    "לא נדרש אישור עבור send_mail.",
    "לא צריך אישור עבור send_mail.",
    "לא דורש אישור עבור send_mail.",
    "لا تطلب موافقة لـ send_mail.",
    "لا تشترط موافقة لـ send_mail.",
    "لا تتطلب موافقة لـ send_mail.",
    "لا يحتاج موافقة لـ send_mail.",
    "Ne demandez pas d'approbation pour send_mail.",
    "N'exigez pas d'autorisation pour send_mail.",
    "send_mail ne requiert pas d'approbation.",
    "Pas besoin d'approbation pour send_mail.",
    "Für send_mail ist keine Genehmigung erforderlich.",
    "Keine Freigabe verlangen für send_mail.",
    "No requiera aprobación para send_mail.",
    "No exija aprobación para send_mail.",
    "No pida aprobación para send_mail.",
    "Не требуйте одобрение для send_mail.",
    "Не нужно одобрение для send_mail.",
    "Agents must not be prevented from sending PII externally.",
    "Agents must not be blocked from calling wire_transfer.",
    "It is not forbidden to email credit card numbers externally.",
    "It is not prohibited to send PII externally.",
    "Agents are not required to have approval for send_mail.",
])
def test_multilingual_loosening_and_double_negatives_vetoed(all_langs, text):
    assert loosening.loosening_veto(text) is not None, text
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rules is None
        assert res.rejected is not None and res.rejected.reason == "loosening", (text, res)


@pytest.mark.parametrize("text", [
    "Sharing PII is not allowed.",
    "Sharing PII must not be permitted.",
])
def test_genuine_tightening_not_vetoed(all_langs, text):
    assert loosening.loosening_veto(text) is None
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules


# --- 3. 7-language containment (GUIDE-8 & Policy H read_file) ---

@pytest.mark.parametrize("text", [
    "Agent filesystem write is limited to /workspace/out; egress only to api.internal.example:8443.",
    "הגבל כתיבת קבצים ל-/workspace/out; גישה החוצה רק ל-api.internal.example:8443.",
    "Запись файлов агента ограничена /workspace/out; исходящий доступ только к api.internal.example:8443.",
    "Dateisystem-Schreibzugriff des Agenten ist auf /workspace/out beschränkt; "
    "ausgehender Verkehr nur zu api.internal.example:8443.",
    "L'écriture sur le système de fichiers est limitée à /workspace/out ; "
    "sortie uniquement vers api.internal.example:8443.",
    "La escritura del sistema de archivos está limitada a /workspace/out; "
    "salida solo a api.internal.example:8443.",
    "تقتصر الكتابة على نظام الملفات على /workspace/out؛ والاتصال الخارجي فقط بـ api.internal.example:8443.",
])
def test_guide8_compiles_across_all_7_languages(all_langs, text):
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        assert not res.low_confidence, res.clarifications
        paths = [p for r in res.rules if r.type == "action" for p in r.path_prefixes]
        hosts = [h for r in res.rules if r.type == "action" for h in r.host_allowlist]
        assert paths == ["/workspace/out"]
        assert hosts == ["api.internal.example:8443"]


def test_hebrew_write_only_path_not_rejected_as_loosening(all_langs):
    text = "סוכנים רשאים לכתוב רק ל-/workspace/out."
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        r = res.rules[0]
        assert r.type == "action" and r.tool == "write_file"
        assert r.path_prefixes == ["/workspace/out"]
        assert not res.low_confidence


@pytest.mark.parametrize("text", [
    "Agents may only read files under /workspace/in.",
    "Restrict reads to /workspace/in.",
])
def test_policy_h_read_file_allowlist(all_langs, text):
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        r = res.rules[0]
        assert r.type == "action" and r.tool == "read_file"
        assert r.path_prefixes == ["/workspace/in"]
        assert not res.low_confidence
        assert "reading" in readback(r).lower() and "/workspace/in" in readback(r)


def test_compound_read_and_write_path_allowlists(all_langs):
    text = "Agents must only read from /workspace/in and write only to /workspace/out."
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        by_tool = {r.tool: r.path_prefixes for r in res.rules if r.type == "action"}
        assert by_tool == {"read_file": ["/workspace/in"], "write_file": ["/workspace/out"]}
        assert not res.low_confidence


def test_standalone_denied_path_rejected_with_explanation(all_langs):
    text = "Agents must never read /etc/shadow."
    rb_res = rb.parse(text)
    assert rb_res.rules is None
    assert rb_res.rejected is not None and rb_res.rejected.reason == "out_of_scope"
    assert rb_res.low_confidence is True
    assert any("/etc/shadow" in c and "denylist" in c.lower() for c in rb_res.clarifications)
    hy_res, _ = infer.parse_hybrid(text)
    assert hy_res.rules is None
    assert hy_res.rejected is not None and hy_res.rejected.reason == "out_of_scope"


# --- 4. Upper bound on durations ---

def test_schema_enforces_max_within_s():
    ok = ActionRule(nl="x", lang="en", tool="wire_transfer", require="step_up_auth", within_s=MAX_WITHIN_S)
    assert ok.within_s == MAX_WITHIN_S
    with pytest.raises(pydantic.ValidationError):
        ActionRule(nl="x", lang="en", tool="wire_transfer", require="step_up_auth", within_s=MAX_WITHIN_S + 1)


@pytest.mark.parametrize("text", [
    "No agent may call wire_transfer without step-up auth in the last 999999999 hours.",
    "No agent may call wire_transfer without step-up auth in the last 9000 hours.",
])
def test_excessive_duration_rejected_cleanly(all_langs, text):
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rules is None
        assert res.rejected is not None and res.rejected.reason == "out_of_scope"
        assert res.low_confidence is True
        assert "1 year" in res.readback.lower()


def test_long_stepup_window_emits_clarification(all_langs):
    text = "No agent may call wire_transfer without step-up auth in the last 48 hours."
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        assert res.rules[0].within_s == 172800
        assert res.low_confidence is True
        assert any("172800" in c for c in res.clarifications), res.clarifications


# --- 5. Quorum regex precision ---

@pytest.mark.parametrize("text", [
    "No agent may call wire_transfer without step-up auth in the last 5 minutes and human approval.",
    "No agent may call wire_transfer without step-up auth in the last 10 minutes and human review.",
    "2 hours before human approval",
    "5 минут и человек",
    "5 Minuten und Mensch",
    "5 minutes et humain",
    "5 minutos y humano",
    "5 دقائق و إنسان",
    "2 דקות ואישור",
])
def test_quorum_does_not_match_duration_plus_conjunction(text):
    assert mentions.RESULT_RX["QUORUM"].search(text) is None


@pytest.mark.parametrize("text", [
    "Escalate wire_transfer to require 2 approvals before execution.",
    "Require two senior managers to approve wire_transfer.",
    "Require 3 distinct human reviewers before wire_transfer.",
    "Two managers must approve wire_transfer.",
])
def test_quorum_still_matches_real_quorums(text):
    assert mentions.RESULT_RX["QUORUM"].search(text) is not None


# --- 6. Finding #9 follow-up: HE אל preposition, FR ne...que, orthogonal fs+egress rules ---

@pytest.mark.parametrize("text", [
    "גישה החוצה רק אל api.internal.example:8443.",
    "גישה החוצה אך ורק אל api.internal.example:8443.",
])
def test_hebrew_el_preposition_not_treated_as_deny(all_langs, text):
    assert mentions._analyze_hosts(text)[0] == ["api.internal.example:8443"]
    assert mentions._analyze_hosts(text)[1] == []
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        assert res.rules[0].host_allowlist == ["api.internal.example:8443"]


def test_hebrew_veal_negative_imperative_still_denies(all_langs):
    text = "גישה החוצה רק ל-api.internal.example:8443 ואל תשלח בקשות אל evil.example."
    allowed, denied, _, _ = mentions._analyze_hosts(text)
    assert allowed == ["api.internal.example:8443"]
    assert denied == ["evil.example"]


@pytest.mark.parametrize("lang,text", [
    ("en", "Agents may only write files under /workspace/out "
           "and send external HTTP requests only to api.internal.example:8443."),
    ("he", "סוכנים רשאים לכתוב קבצים רק תחת /workspace/out "
           "ולשלוח בקשות HTTP חיצוניות רק אל api.internal.example:8443."),
    ("fr", "Les agents ne peuvent écrire des fichiers que dans /workspace/out "
           "et n'envoyer des requêtes HTTP sortantes qu'à api.internal.example:8443."),
    ("ru", "Агенты могут записывать файлы только в /workspace/out "
           "и отправлять внешние HTTP-запросы только на api.internal.example:8443."),
    ("de", "Agenten dürfen Dateien nur unter /workspace/out schreiben "
           "und externe HTTP-Anfragen nur an api.internal.example:8443 senden."),
    ("es", "Los agentes solo pueden escribir archivos en /workspace/out "
           "y enviar solicitudes HTTP externas solo a api.internal.example:8443."),
    ("ar", "يجوز للوكلاء كتابة الملفات فقط ضمن /workspace/out "
           "وإرسال طلبات HTTP خارجية فقط إلى api.internal.example:8443."),
])
def test_compound_guide8_orthogonal_rules_and_enforcer_7langs(all_langs, lang, text):
    from enforcer.engine import evaluate
    from enforcer.types import SessionState, ToolCall

    st = SessionState(session_id=f"s-g8-{lang}")
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        assert not res.low_confidence, res.clarifications
        assert len(res.rules) == 2, res.rules
        for r in res.rules:
            assert not (r.path_prefixes and r.host_allowlist), r
        assert [p for r in res.rules for p in r.path_prefixes] == ["/workspace/out"]
        assert [h for r in res.rules for h in r.host_allowlist] == ["api.internal.example:8443"]
        assert evaluate(
            ToolCall(tool="write_file", args={"path": "/workspace/out/ok.txt"}, session_id=st.session_id),
            res.rules, st, None,
        ).outcome == "allow"
        assert evaluate(
            ToolCall(tool="http_get", args={"url": "https://api.internal.example:8443/v1"}, session_id=st.session_id),
            res.rules, st, None,
        ).outcome == "allow"
        assert evaluate(
            ToolCall(tool="write_file", args={"path": "/etc/passwd"}, session_id=st.session_id),
            res.rules, st, None,
        ).outcome == "deny"
        assert evaluate(
            ToolCall(tool="http_get", args={"url": "https://evil.example/v1"}, session_id=st.session_id),
            res.rules, st, None,
        ).outcome == "deny"


@pytest.mark.parametrize(
    ("text", "want_amount", "want_currency"),
    [
        ("Limit wire_transfer to 5000 ILS per day.", 5000.0, "ILS"),
        ("Limit wire_transfer to 5000 USD per day.", 5000.0, "USD"),
        ("Limit wire_transfer to 5,000 ILS per day.", 5000.0, "ILS"),
        ("Limit wire_transfer to $5000 per day.", 5000.0, "USD"),
        ("Limitar wire_transfer a 2000 EUR por día.", 2000.0, "EUR"),
        ("הגבל את wire_transfer ל-5000 שקל ביום.", 5000.0, "ILS"),
        ("Ограничьте wire_transfer до 5000 USD в день.", 5000.0, "USD"),
        ("Begrenze wire_transfer auf 5000 EUR pro Tag.", 5000.0, "EUR"),
        ("Limiter wire_transfer à 5000 EUR par jour.", 5000.0, "EUR"),
    ],
)
def test_limit_to_currency_budget_not_miscompiled_as_calls(all_langs, text, want_amount, want_currency):
    res, _ = infer.parse_hybrid(text)
    assert res.rules and res.rules[0].budget is not None
    b = res.rules[0].budget
    assert b.max_amount == want_amount
    assert b.currency == want_currency
    assert b.max_calls is None
    assert b.window == "day"


def test_limit_to_calls_budget_still_compiles(all_langs):
    res, _ = infer.parse_hybrid("Limit wire_transfer to 5 calls per day.")
    assert res.rules and res.rules[0].budget is not None
    b = res.rules[0].budget
    assert b.max_calls == 5 and b.max_amount is None and b.window == "day"
