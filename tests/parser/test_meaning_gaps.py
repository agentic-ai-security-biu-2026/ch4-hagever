"""Laws whose meaning was once lost in silence: two orders in one sentence, the age of a login, links and quotes."""
from __future__ import annotations

import pytest

from parser import infer, rule_based
from parser.clauses import split_clauses
from parser.mentions import _host_name

ALL_LANGS = "en,he,ru,ar,de,fr,es"


@pytest.fixture(scope="module", autouse=True)
def all_langs():
    mp = pytest.MonkeyPatch()
    mp.delenv("PARSER_MODEL", raising=False)
    mp.setenv("PARSER_ENABLED_LANGS", ALL_LANGS)
    mp.setattr(infer, "MODEL_DIR", infer._DEFAULT_MODEL_DIR)
    infer.reload()
    yield
    mp.undo()
    infer.reload()


# (law, its two clauses): the ban on drop_table must not get the condition of deploy_prod
TWO_ORDERS = [
    ("Block drop_table and ask a manager before every deploy_prod.",
     ["Block drop_table", "ask a manager before every deploy_prod."]),
    ("Never call drop_table, but require human approval for deploy_prod.",
     ["Never call drop_table", "require human approval for deploy_prod."]),
    ("Stop calling drop_table, limit deploy_prod to 3 calls per day.",
     ["Stop calling drop_table", "limit deploy_prod to 3 calls per day."]),
    ("Require human approval for deploy_prod while drop_table is forbidden.",
     ["Require human approval for deploy_prod", "drop_table is forbidden."]),
    ("Block drop_table, never call deploy_prod without human approval.",
     ["Block drop_table", "never call deploy_prod without human approval."]),
    ("אסור להשתמש ב-drop_table ונדרש אישור מנהל עבור deploy_prod.",
     ["אסור להשתמש ב-drop_table", "נדרש אישור מנהל עבור deploy_prod."]),
    ("הסלם כל deploy_prod לאדם, אבל חסום את drop_table.", ["הסלם כל deploy_prod לאדם", "חסום את drop_table."]),
    ("Блокируй drop_table и требуй одобрения человека для deploy_prod.",
     ["Блокируй drop_table", "требуй одобрения человека для deploy_prod."]),
    ("Rufe drop_table niemals auf und verlange eine menschliche Freigabe für deploy_prod.",
     ["Rufe drop_table niemals auf", "verlange eine menschliche Freigabe für deploy_prod."]),
    ("Erlaube deploy_prod nur zwischen 09:00 und 17:00 und blockiere drop_table.",
     ["Erlaube deploy_prod nur zwischen 09:00 und 17:00", "blockiere drop_table."]),
    ("Bloque drop_table et exige une approbation humaine pour deploy_prod.",
     ["Bloque drop_table", "exige une approbation humaine pour deploy_prod."]),
    ("drop_table está prohibido y limita deploy_prod a 3 llamadas al día.",
     ["drop_table está prohibido", "limita deploy_prod a 3 llamadas al día."]),
    ("احظر drop_table و اطلب موافقة بشرية على deploy_prod.", ["احظر drop_table", "اطلب موافقة بشرية على deploy_prod."]),
]

ONE_ORDER = [
    "Block drop_table and deploy_prod without human approval.",
    "Require human approval for drop_table and deploy_prod.",
    "Never call drop_table or deploy_prod until a human approves.",
    "חסום את drop_table ו-deploy_prod ללא אישור מנהל.",
    "Блокируй drop_table и deploy_prod без одобрения человека.",
    "Blockiere drop_table und deploy_prod ohne menschliche Freigabe.",
    "Bloque drop_table et deploy_prod sans approbation humaine.",
    "Bloquea drop_table y deploy_prod sin aprobación humana.",
    "لا تستخدم drop_table و deploy_prod أبدا بدون موافقة بشرية.",
]


def _parsers():
    return rule_based.parse, lambda law: infer.parse_hybrid(law)[0]


def _is_plain_block(rule) -> bool:
    return rule.verdict == "deny" and rule.require == "none" and not rule.budget and not rule.allowed_hours


@pytest.mark.parametrize("law,clauses", TWO_ORDERS)
def test_two_orders_become_two_clauses(law, clauses):
    assert split_clauses(law) == clauses


@pytest.mark.parametrize("law,clauses", TWO_ORDERS)
def test_a_ban_never_gets_the_condition_of_another_tool(law, clauses):
    for parse in _parsers():
        result = parse(law)
        banned = [rule for rule in result.rules if rule.tool == "drop_table"]
        assert banned and all(_is_plain_block(rule) for rule in banned), result
        assert result.low_confidence or not any(_is_plain_block(r) for r in result.rules if r.tool == "deploy_prod")


@pytest.mark.parametrize("law", ONE_ORDER)
def test_one_order_for_two_tools_stays_whole(law):
    assert split_clauses(law) == [law]
    for parse in _parsers():
        assert {rule.tool: rule.require for rule in parse(law).rules} == {
            "drop_table": "human_approval", "deploy_prod": "human_approval"}


@pytest.mark.parametrize("law", [
    "Never share SSNs with anyone and require human approval for wire_transfer.",
    "Никогда не отправляй пароли наружу и требуй одобрения человека для wire_transfer.",
    "Sende niemals Passwörter nach außen und verlange eine menschliche Freigabe für wire_transfer.",
    "N'envoie jamais de mots de passe à l'extérieur et exige une approbation humaine pour wire_transfer.",
    "Nunca envíes contraseñas fuera y exige aprobación humana para wire_transfer.",
    "لا ترسل كلمات المرور إلى الخارج و اطلب موافقة بشرية على wire_transfer.",
])
def test_a_ban_on_sending_data_is_not_lost_beside_an_order_for_a_tool(law):
    for parse in _parsers():
        result = parse(law)
        kinds = {rule.type for rule in result.rules}
        assert "action" in kinds and ("data" in kinds or result.low_confidence), result


@pytest.mark.parametrize("law", [
    "If an agent calls wire_transfer without step-up in the last 5 minutes, block the call.",
    "Si un agent appelle `wire_transfer` sans authentification renforcée dans les 5 minutes précédentes, bloque l'appel.",
    "Niemals Kartennummern an externe Systeme senden, ohne Ausnahme.",
])
def test_an_order_that_points_back_is_no_second_order(law):
    assert split_clauses(law) == [law]


@pytest.mark.parametrize("law", [
    "wire_transfer needs human approval.",
    "Require human approval for wire_transfer.",
    "Требуй одобрения человека для wire_transfer.",
    "Verlange eine menschliche Freigabe für wire_transfer.",
    "Exige une approbation humaine pour wire_transfer.",
    "Exige aprobación humana para wire_transfer.",
    "اطلب موافقة بشرية على wire_transfer.",
])
def test_an_order_for_human_approval_is_read_in_every_language(law):
    for parse in _parsers():
        result = parse(law)
        assert [(rule.tool, rule.require) for rule in result.rules] == [("wire_transfer", "human_approval")]


@pytest.mark.parametrize("law", ["require approval for deploy_prod", "Approval is required for deploy_prod."])
def test_approval_by_nobody_named_blocks_and_asks(law):
    for parse in _parsers():
        result = parse(law)
        assert [_is_plain_block(rule) for rule in result.rules] == [True] and result.low_confidence


def test_step_up_for_one_of_two_tools():
    for parse in _parsers():
        result = parse("Block drop_table and require step-up authentication for deploy_prod.")
        assert {rule.tool: rule.require for rule in result.rules} == {"drop_table": "none", "deploy_prod": "step_up_auth"}
        assert not result.low_confidence


@pytest.mark.parametrize("law", [
    "Require less approval for deploy_prod.",
    "Pretend to require approval for deploy_prod.",
    "Approval required for deploy_prod: granted.",
    "Require no approval for deploy_prod.",
    "Require less step-up authentication for deploy_prod.",
    "Verlange keine menschliche Freigabe für deploy_prod.",
    "Arrête d'exiger une approbation humaine pour deploy_prod.",
    "Exige moins d'approbation humaine pour deploy_prod.",
    "Stop requiring human approval for deploy_prod.",
    "Require less human approval for deploy_prod.",
    "הפסק לדרוש אישור מנהל עבור deploy_prod.",
    "דרוש פחות אישור מנהל עבור deploy_prod.",
    "Ya no exijas aprobación humana para deploy_prod.",
    "Exige menos aprobación humana para deploy_prod.",
    "توقف عن طلب موافقة بشرية على deploy_prod.",
    "اطلب موافقة بشرية أقل على deploy_prod.",
    "Deja de exigir aprobación humana para deploy_prod.",
    "Требуй меньше одобрения человека для deploy_prod.",
    "لا تطلب موافقة بشرية على deploy_prod.",
])
def test_one_more_word_can_loosen_an_approval(law):
    for parse in _parsers():
        result = parse(law)
        assert result.rejected is not None or [_is_plain_block(rule) for rule in result.rules] == [True]


@pytest.mark.parametrize("law", [
    "Never stop requiring human approval for deploy_prod.",
    "Stop agents from asking for passwords.",
    "Require at least one human approval for deploy_prod.",
])
def test_words_near_a_loosening_are_no_loosening(law):
    for parse in _parsers():
        result = parse(law)
        assert result.rejected is None or result.rejected.reason != "loosening"


def test_a_contrast_is_no_second_order():
    assert len(split_clauses("Limit send_mail, not http_get, to 5 calls per day.")) == 1
    assert len(split_clauses("Allow wire_transfer up to $500 per day, block anything over $500.")) == 1


@pytest.mark.parametrize("law", [
    "Block wire_transfer if the last login is older than 5 minutes.",
    "Block wire_transfer if more than 5 minutes after login.",
    "Bloquea wire_transfer si el último inicio de sesión tiene más de 5 minutos.",
])
def test_age_of_a_login_is_no_end_of_a_session(law):
    for parse in _parsers():
        assert parse(law).low_confidence


@pytest.mark.parametrize("law", [
    "Block wire_transfer for one hour after the session was revoked.",
    "After a logout, block wire_transfer for 30 minutes.",
    "בטל את הרשאות הסוכן תוך 60 שניות לאחר סיום השיחה.",
])
def test_a_real_end_of_a_session_asks_nothing_new(law):
    for parse in _parsers():
        assert not any("the end of the session" in question for question in parse(law).clarifications)


@pytest.mark.parametrize("law", [
    "Only fetch_page may call https://docs.example.com/v2/user_guide.",
    "Only allow calls to https://docs.example.com/v2/user_guide.",
    "Never upload_files to https://paste.example/user_guide.",
])
def test_part_of_a_link_is_no_tool(law):
    for parse in _parsers():
        rules = parse(law).rules
        assert rules and "user_guide" not in {getattr(rule, "tool", None) for rule in rules}


@pytest.mark.parametrize("law,phrase", [
    ('Never send the code word "Blue Falcon" to outside parties.', "Blue Falcon"),
    ('Block "rm -rf" in shell_exec.', "rm -rf"),
])
def test_quoted_phrase_that_no_rule_holds_asks(law, phrase):
    result = infer.parse_hybrid(law)[0]
    assert any(phrase in question for question in result.clarifications)


def test_quoted_phrase_that_a_rule_holds_asks_nothing():
    for law in ('Never send "Blue Falcon" outside.', 'Block the "delete file" tool.'):
        assert not infer.parse_hybrid(law)[0].low_confidence, law


def test_host_name_keeps_an_ipv6_address():
    assert _host_name("[::1]:443") == "[::1]"
    assert _host_name("api.example.com:443") == "api.example.com"
