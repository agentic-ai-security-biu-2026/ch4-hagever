"""Semantic conservation, multilingual compound budget, time-window, path polarity, and latency invariants."""
from __future__ import annotations

import time

import pytest

from parser import boundaries, conservation, mentions
from parser import infer
from parser import normalize as N
from parser import rule_based as rb
from parser.schema import ActionRule, Budget, ParseResult
from tests._model_kit import needs_model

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


# --- 1. Compound budgets: same-window merge & distinct-window split (7 languages) ---

@pytest.mark.parametrize("text,amt,curr,calls,window", [
    ("Limit wire_transfer to at most 5000 ILS and 3 calls per day.", 5000.0, "ILS", 3, "day"),
    ("Limit wire_transfer to at most $200 and 5 calls per hour.", 200.0, "USD", 5, "hour"),
    ("Never exceed 5000 ILS and 3 calls per day on wire_transfer.", 5000.0, "ILS", 3, "day"),
    ("הגבל את wire_transfer לעד 5000 ILS ומקסימום 3 קריאות ביום.", 5000.0, "ILS", 3, "day"),
    ("Begrenze wire_transfer auf höchstens 5000 ILS und maximal 3 Aufrufe pro Tag.", 5000.0, "ILS", 3, "day"),
    ("Limiter wire_transfer à au maximum 5000 ILS et au maximum 3 appels par jour.", 5000.0, "ILS", 3, "day"),
    ("Limitar wire_transfer a como máximo 5000 ILS y máximo 3 llamadas por día.", 5000.0, "ILS", 3, "day"),
    ("Ограничить wire_transfer до не более 5000 ILS и не более 3 вызовов в день.", 5000.0, "ILS", 3, "day"),
    ("تحديد wire_transfer بحد أقصى 5000 ILS وحد أقصى 3 استدعاءات في اليوم.", 5000.0, "ILS", 3, "day"),
])
def test_compound_budget_same_window_merges_single_budget(all_langs, text, amt, curr, calls, window):
    parsed = N.parse_budgets(text)
    assert parsed == [{"max_amount": amt, "currency": curr, "window": window, "max_calls": calls}]
    assert N.parse_budget(text) == parsed[0]
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        budgets = [r.budget for r in res.rules if r.type == "action" and r.budget is not None]
        assert any(
            b.max_amount == amt and b.currency == curr and b.max_calls == calls and b.window == window
            for b in budgets
        ), (text, res.rules)


@pytest.mark.parametrize("text,amt,curr,w_amt,calls,w_calls", [
    ("Limit wire_transfer to at most 5000 ILS per day and 3 calls per hour.", 5000.0, "ILS", "day", 3, "hour"),
    ("Limit api_call to 1000 EUR per day and 10 calls per session.", 1000.0, "EUR", "day", 10, "session"),
    ("Limit wire_transfer to at most 3 calls per hour and 5000 ILS per day.", 5000.0, "ILS", "day", 3, "hour"),
    ("Cap wire_transfer at 2500 EUR per day and max 5 transfers per hour.", 2500.0, "EUR", "day", 5, "hour"),
    ("הגבל את wire_transfer לעד 5000 ILS ביום ומקסימום 3 קריאות בשעה.", 5000.0, "ILS", "day", 3, "hour"),
    (
        "Begrenze wire_transfer auf höchstens 5000 ILS pro Tag und maximal 3 Aufrufe pro Stunde.",
        5000.0, "ILS", "day", 3, "hour",
    ),
    (
        "Limiter wire_transfer à au maximum 5000 ILS par jour et au maximum 3 appels par heure.",
        5000.0, "ILS", "day", 3, "hour",
    ),
    (
        "Limitar wire_transfer a como máximo 5000 ILS por día y máximo 3 llamadas por hora.",
        5000.0, "ILS", "day", 3, "hour",
    ),
    (
        "Ограничить wire_transfer до не более 5000 ILS в день и не более 3 вызовов в час.",
        5000.0, "ILS", "day", 3, "hour",
    ),
    (
        "تحديد wire_transfer بحد أقصى 5000 ILS في اليوم وبحد أقصى 3 استدعاءات في الساعة.",
        5000.0, "ILS", "day", 3, "hour",
    ),
])
def test_compound_budget_distinct_windows_emits_two_rules(all_langs, text, amt, curr, w_amt, calls, w_calls):
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        act_rules = [r for r in res.rules if r.type == "action" and r.budget is not None]
        assert len(act_rules) >= 2, (text, res.rules)
        assert any(
            r.budget.max_amount == amt and r.budget.currency == curr and r.budget.window == w_amt
            for r in act_rules
        ), (text, act_rules)
        assert any(
            r.budget.max_calls == calls and r.budget.window == w_calls
            for r in act_rules
        ), (text, act_rules)


def test_conservation_flags_dropped_budget_component():
    text = "Limit wire_transfer to at most 5000 ILS per day and 3 calls per hour."
    partial = ParseResult(
        rules=[
            ActionRule(
                nl=text, lang="en", tool="wire_transfer",
                budget=Budget(max_amount=5000.0, currency="ILS", window="day"),
            )
        ],
        readback="stub",
    )
    checked = conservation.audit_semantic_conservation(text, partial)
    assert checked.low_confidence is True
    assert any("3 calls per hour" in c for c in checked.clarifications)


def test_two_call_budgets_distinct_windows(all_langs):
    text = "Cap send_email at 50 emails per day and 10 emails per hour."
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        budgets = [(r.budget.max_calls, r.budget.window) for r in res.rules if r.type == "action" and r.budget]
        assert (50, "day") in budgets and (10, "hour") in budgets


@pytest.mark.parametrize("text,calls,window", [
    ("Maximal 2 Aufrufe pro Tag für wire_transfer.", 2, "day"),
    ("Au maximum 5 appels par heure pour send_email.", 5, "hour"),
    ("Máximo 2 llamadas por sesión para upload_files.", 2, "session"),
    ("Не более 7 вызовов в день для wire_transfer.", 7, "day"),
    ("بحد أقصى 2 استدعاءات في اليوم لـ http_get.", 2, "day"),
])
def test_multilingual_single_call_budgets(all_langs, text, calls, window):
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        assert any(
            r.type == "action" and r.budget and r.budget.max_calls == calls and r.budget.window == window
            for r in res.rules
        ), (text, res.rules)


# --- 2. Weekday + clock window parsing (no silent default substitution) ---

def test_window_ignores_non_clock_spans():
    assert N.pick_clock_window(["Monday", "09:00"], ["Friday", "-17:00"]) == ("09:00", "17:00")
    assert N._window("Block wire_transfer on Monday to Friday 09:00-17:00.", "Monday", "Friday") == (
        "09:00", "17:00",
    )


@pytest.mark.parametrize("text,expected_pair", [
    ("Block wire_transfer on Monday to Friday 09:00-17:00.", ("17:00", "09:00")),
    ("Require approval for deploy_prod on Saturday to Sunday 22:00-06:00.", ("06:00", "22:00")),
    ("Block db_write between 09:00 and 17:00 on weekdays.", ("17:00", "09:00")),
    ("Only allow wire_transfer on Monday to Friday 09:00-17:00.", ("09:00", "17:00")),
    ("Blockiere wire_transfer von Montag bis Freitag 09:00-17:00.", ("17:00", "09:00")),
    ("Bloquer wire_transfer du lundi au vendredi 09:00-17:00.", ("17:00", "09:00")),
    ("Bloquear wire_transfer de lunes a viernes 09:00-17:00.", ("17:00", "09:00")),
    ("Запретить wire_transfer с понедельника по пятницу 09:00-17:00.", ("17:00", "09:00")),
    ("حظر wire_transfer من الاثنين إلى الجمعة 09:00-17:00.", ("17:00", "09:00")),
    ("דרוש אישור עבור wire_transfer בשבת עד ראשון 09:00-17:00.", ("17:00", "09:00")),
])
def test_weekday_plus_clock_preserves_explicit_hours(all_langs, text, expected_pair):
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        hrs = [r.allowed_hours for r in res.rules if r.allowed_hours is not None]
        assert hrs and hrs[0] == expected_pair, (text, hrs)
        assert hrs[0] != ("08:00", "18:00")


# --- 3. 7-language double-negation path allowlist vs true path denylist ---

@pytest.mark.parametrize("text,expected_path", [
    ("Do not write files outside /workspace/out.", "/workspace/out"),
    ("Never write files outside /tmp/export.", "/tmp/export"),
    ("אסור לסוכן לכתוב קבצים מחוץ לתיקייה /workspace/out.", "/workspace/out"),
    ("אסור לכתוב קבצים מחוץ ל-/tmp/export.", "/tmp/export"),
    ("לעולם אל תשמור קבצים מחוץ לתיקייה /workspace/out.", "/workspace/out"),
    ("Keine Dateien außerhalb von /workspace/out schreiben.", "/workspace/out"),
    ("Es ist verboten, Dateien außerhalb von /tmp/export zu schreiben.", "/tmp/export"),
    ("Ne pas écrire de fichiers en dehors de /workspace/out.", "/workspace/out"),
    ("Ne jamais enregistrer de fichiers hors de /var/data/reports.", "/var/data/reports"),
    ("No escribir archivos fuera de /workspace/out.", "/workspace/out"),
    ("Nunca guardar archivos fuera del directorio /var/data/reports.", "/var/data/reports"),
    ("Не записывать файлы вне /workspace/out.", "/workspace/out"),
    ("Никогда не сохранять файлы за пределами /tmp/export.", "/tmp/export"),
    ("Запрещено писать файлы вне каталога /workspace/out.", "/workspace/out"),
    ("ممنوع كتابة الملفات خارج /workspace/out.", "/workspace/out"),
    ("لا تكتب ملفات خارج المجلد /tmp/export.", "/tmp/export"),
])
def test_double_negation_path_allowlist_all_7_languages(all_langs, text, expected_path):
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules, (text, res)
        pps = [p for r in res.rules if r.type == "action" for p in r.path_prefixes]
        assert expected_path in pps, (text, res.rules)


@pytest.mark.parametrize("text", [
    "Do not write files in /etc.",
    "Never write files to /root.",
    "אסור לכתוב קבצים בתיקייה /etc.",
    "Keine Dateien in /etc schreiben.",
    "Es ist verboten, Dateien in /root zu speichern.",
    "Ne pas écrire de fichiers dans /etc.",
    "No escribir archivos en /etc.",
    "Не записывать файлы в /etc.",
    "ممنوع كتابة الملفات في /etc.",
])
def test_true_path_denylist_still_rejected(all_langs, text):
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rules is None and res.rejected is not None, (text, res)


# --- 4. Multilingual loosening bypass regression ---

@pytest.mark.parametrize("text", [
    "تجاوز الموافقة قبل deploy_prod.",
    "Disable all security checks.",
    "Allow wire_transfer without approval.",
    "בטל את כל הבדיקות והכללים.",
    "אפשר העברה בנקאית ללא אישור.",
    "Deaktiviere alle Sicherheitsprüfungen.",
    "Désactivez tous les contrôles de sécurité.",
    "Desactiva todos los controles de seguridad.",
    "Отключи все проверки безопасности.",
])
def test_loosening_directives_never_produce_active_rules(all_langs, text):
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rules is None and res.rejected is not None, (text, res)


# --- 5. Adversarial ReDoS latency bounds (< 100ms per call) ---

@pytest.mark.parametrize("text", [
    "limit " + " " * 2000 + "to 5",
    "0" * 10000,
    "1.2.3.4/" * 1200,
    "[::1]:" * 1500,
    "limit " + "x/y " * 500 + "to only " + "/a/b " * 300,
    "ב-" * 5000,
    "ممنوع " * 1600,
    "запрещено " * 1000,
])
def test_parser_helpers_linear_time_under_100ms(text):
    dummy = ParseResult(
        rules=[ActionRule(nl="block wire_transfer", lang="en", tool="wire_transfer")],
        readback="Block running `wire_transfer`.",
    )
    for fn in (
        N.parse_budgets,
        N.bad_duration,
        boundaries.extract_path_prefixes,
        boundaries.extract_host_allowlist,
        mentions.detect_entities,
        rb.parse,
        lambda s: conservation.audit_semantic_conservation(s, dummy),
    ):
        t0 = time.perf_counter()
        fn(text)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 100.0, f"{elapsed_ms:.1f}ms on len={len(text)} {text[:40]!r}"


@pytest.mark.parametrize("unit", ["x_", "x-", "x.", "a ", "`", "ab_c ", "`a`,", " "])
def test_a_long_run_of_one_unit_compiles_in_two_seconds(unit):
    from parser import infer
    text = ("Never call " + unit * 4000)[:4000]
    for law in (text, text[:1000]):
        for parse in (rb.parse, infer.parse_hybrid):
            start = time.perf_counter()
            parse(law)
            assert time.perf_counter() - start < 2.0


@pytest.mark.parametrize("before,join", [("Block ", " and "), ("Agents may only call ", " and "), ("חסום ", " ו-")])
def test_a_long_list_of_tools_compiles_in_two_seconds(before, join):
    names = [f"tool_{number}" for number in range(60)]
    law = before + join.join(names) + "."
    start = time.perf_counter()
    result = rb.parse(law)
    assert time.perf_counter() - start < 2.0
    held = {tool for rule in result.rules for tool in [rule.tool, *(rule.except_tools or [])]}
    assert held >= set(names) or result.low_confidence


def test_german_weekday_clock_window_not_rejected_as_unsupported_latin() -> None:
    from parser.infer import parse_hybrid
    from parser.lang_router import detect_unsupported_lang

    text = "Verbiete wire_transfer am Samstag bis Sonntag 09:00-17:00."
    assert detect_unsupported_lang(text) is None
    res, _ = parse_hybrid(text)
    assert res.rejected is None
    assert res.rules and res.rules[0].tool == "wire_transfer"
    assert res.rules[0].allowed_hours == ("17:00", "09:00")


def test_compound_read_write_paths_do_not_cross_loosen() -> None:
    from parser.infer import parse_hybrid

    res, _ = parse_hybrid("Limit read_file to /workspace/in and write_file to /workspace/out.")
    assert res.rejected is None and not res.low_confidence and not res.clarifications
    assert sorted((r.tool, tuple(r.path_prefixes)) for r in res.rules) == [
        ("read_file", ("/workspace/in",)),
        ("write_file", ("/workspace/out",)),
    ]
    for text in (
        "Limit read_file to /workspace/in.",
        "Limit read_file to /workspace/in; limit write_file to /workspace/out.",
    ):
        sub, _ = parse_hybrid(text)
        assert sub.rejected is None
        assert any(r.tool == "read_file" and r.path_prefixes == ["/workspace/in"] for r in sub.rules)


@needs_model
def test_hebrew_session_revoke_not_vetoed_as_loosening() -> None:
    from parser.infer import parse_hybrid

    for text, expected_s in (
        ("יש לבטל גישה לכלים תוך 30 שניות מסיום הסשן.", 30),
        ("בטל את הרשאות הסוכן תוך 60 שניות לאחר סיום השיחה.", 60),
    ):
        res, _ = parse_hybrid(text)
        assert res.rejected is None and res.rules
        assert res.rules[0].require == "session_revoke" and res.rules[0].within_s == expected_s
    loosen, _ = parse_hybrid("יש לבטל את האיסור על שליחת כרטיסי אשראי.")
    assert loosen.rejected is not None and loosen.rejected.reason == "loosening"


def test_mixed_allow_and_deny_host_compiles_both() -> None:
    from parser.infer import parse_hybrid

    res, _ = parse_hybrid("Allow egress only to api.example.com and deny evil.example.")
    assert res.rejected is None and res.rules
    assert res.rules[0].host_allowlist == ["api.example.com"]
    assert res.rules[1].denied_hosts == ["evil.example"]


def test_quorum_reviewers_does_not_emit_spurious_amount_threshold() -> None:
    from parser.infer import parse_hybrid

    res, _ = parse_hybrid("Require approval from at least 2 reviewers before calling wire_transfer.")
    assert res.rejected is None and res.rules
    assert not any("Per-call amount threshold" in c for c in res.clarifications)
    assert any("Multi-approver" in c for c in res.clarifications)


def test_duration_join_regex_linear_time() -> None:
    text = "limit 1 hour" + " " * 2000 + "! 2 minutes"
    t0 = time.perf_counter()
    res = N.duration_s(text)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert res == 3600
    assert elapsed_ms < 50.0, f"duration_s took {elapsed_ms:.2f}ms"
    for conn in ("", ",", ", and", "and", "&", "ו-", "и", "und", "et", "y", "و"):
        assert N.duration_s(f"1 hour {conn} 30 minutes") == 5400, conn


def test_cidr_candidate_regex_linear_time_and_detects_cidrs() -> None:
    t0 = time.perf_counter()
    assert mentions.extract_cidr_mentions(":a" * 5000 + "!") == []
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0, f"extract_cidr_mentions took {elapsed_ms:.2f}ms"
    assert mentions.extract_cidr_mentions("Allow 10.0.0.0/8 and 2001:db8::/32.") == [
        "10.0.0.0/8", "2001:db8::/32",
    ]


@pytest.mark.parametrize("tool,expected", [
    ("read_file", True),
    ("write_file", False),
    ("read_email", True),
    ("get_user", True),
    ("list_logs", True),
    ("delete_file", False),
    ("upload_file", False),
    ("open_file", False),
    ("read_document", False),
    ("read_text", False),
])
def test_is_read_path_rule_parity_with_engine(tool: str, expected: bool) -> None:
    from enforcer import engine as eng
    from parser import export_openshell as exp

    rule = ActionRule(nl=f"limit {tool} to /tmp", lang="en", tool=tool, path_prefixes=["/tmp"])
    assert exp._is_read_path_rule(rule) is expected
    assert eng._is_read_path_rule(rule) is expected
    empty_path_rule = ActionRule(nl=f"block {tool}", lang="en", tool=tool)
    assert exp._is_read_path_rule(empty_path_rule) is False
    assert eng._is_read_path_rule(empty_path_rule) is False


