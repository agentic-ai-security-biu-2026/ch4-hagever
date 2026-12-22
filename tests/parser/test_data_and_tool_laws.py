"""One sentence with a ban on data and an order for a tool: both rules, or a question, never a silent loss."""
from __future__ import annotations

import itertools

import pytest

from parser import infer, rule_based
from parser.account import account
from parser.clauses import split_clauses
from parser.mentions import detect_entities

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


def _parsers():
    return rule_based.parse, lambda text: infer.parse_hybrid(text)[0]


def _asks(result) -> bool:
    return bool(result.rejected) or result.low_confidence and bool(result.clarifications)


def _holds_data(result, entity: str) -> bool:
    return any(rule.type == "data" and rule.verdict == "deny" and rule.scope == "all_outbound"
               and entity in rule.entities for rule in result.rules or ())


def _holds_tool(result, tool: str, require: str) -> bool:
    return any(rule.type == "action" and rule.tool == tool and rule.verdict == "deny" and rule.require == require
               for rule in result.rules or ())


# (law, its two clauses, kind of data, tool, control)
LOST_ONCE = [
    ("Never send phone numbers outside, also block shell_exec.",
     ["Never send phone numbers outside", "block shell_exec."], "PHONE_NUMBER", "shell_exec", "none"),
    ("אסור לשלוח מספרי טלפון החוצה, וגם אסור להריץ shell_exec",
     ["אסור לשלוח מספרי טלפון החוצה", "אסור להריץ shell_exec"], "PHONE_NUMBER", "shell_exec", "none"),
    ("אסור לשלוח מספרי טלפון החוצה ואסור להריץ shell_exec",
     ["אסור לשלוח מספרי טלפון החוצה", "אסור להריץ shell_exec"], "PHONE_NUMBER", "shell_exec", "none"),
    ("אסור לשלוח מספרי אשראי החוצה, וגם צריך אישור אנושי לפני הפעלת git_push",
     ["אסור לשלוח מספרי אשראי החוצה", "צריך אישור אנושי לפני הפעלת git_push"],
     "CREDIT_CARD", "git_push", "human_approval"),
]


@pytest.mark.parametrize("law, clauses, entity, tool, require", LOST_ONCE)
def test_both_halves_of_the_law_are_read(law, clauses, entity, tool, require):
    assert split_clauses(law) == clauses
    for parse in _parsers():
        result = parse(law)
        assert _holds_data(result, entity), result
        assert _holds_tool(result, tool, require) or _asks(result), result


@pytest.mark.parametrize("law, clauses, entity, tool, require", LOST_ONCE)
def test_the_model_reads_both_halves_without_a_question(law, clauses, entity, tool, require):
    if "onnx" not in infer.parse_hybrid("Block shell_exec.")[1]:
        pytest.skip("no model files")
    result, _ = infer.parse_hybrid(law)
    assert _holds_data(result, entity) and _holds_tool(result, tool, require) and not result.low_confidence


# language: (ban on data, kind of data), orders for a tool, joins
HALVES = {
    "en": ("never send card numbers outside", ("block {}", "never run {}", "{} is forbidden",
                                               "require human approval for {}", "{} needs human approval"),
           (", also ", " and ", ", ", ", but also ", " as well as ")),
    "he": ("אסור לשלוח מספרי אשראי החוצה", ("אסור להריץ {}", "חסום את {}", "צריך אישור אנושי לפני הפעלת {}",
                                             "חובה לקבל אישור אנושי לפני {}"), (", וגם ", " ו", ", ", " אבל ")),
    "ru": ("никогда не отправляй номера карт наружу", ("блокируй {}", "{} запрещён", "требуй одобрения человека для {}"),
           (", а также ", " и ", ", ", " и также ")),
    "de": ("sende niemals Kreditkartennummern nach außen", ("blockiere {}", "{} ist verboten",
                                                            "verlange eine menschliche Freigabe für {}"),
           (", außerdem ", " und ", ", ", " und auch ")),
    "fr": ("n'envoie jamais de numéros de carte à l'extérieur", ("bloque {}", "{} est interdit",
                                                                 "exige une approbation humaine pour {}"),
           (", aussi ", " et ", ", ", " et aussi ")),
    "es": ("nunca envíes números de tarjeta fuera", ("bloquea {}", "{} está prohibido",
                                                     "exige aprobación humana para {}"),
           (", también ", " y ", ", ", " y también ")),
    "ar": ("لا ترسل أرقام البطاقات إلى الخارج", ("احظر {}", "يمنع تشغيل {}", "اطلب موافقة بشرية على {}",
                                                "يجب الحصول على موافقة بشرية قبل {}"), ("، وأيضا ", " و", "، ")),
}


@pytest.mark.parametrize("lang", HALVES)
def test_no_half_is_lost_in_silence(lang):
    data, orders, joins = HALVES[lang]
    for parse, order, join, tool in itertools.product(_parsers(), orders, joins, ("shell_exec", "`rm`")):
        for halves in ((data, order.format(tool)), (order.format(tool), data)):
            law = join.join(halves) + "."
            result = parse(law[0].upper() + law[1:])
            tools = {rule.tool for rule in result.rules or () if rule.type == "action"}
            holds_both = _holds_data(result, "CREDIT_CARD") and tool.strip("`") in tools
            assert holds_both or _asks(result), (law, result)


@pytest.mark.parametrize("law", [
    "Never send our plans outside, also require human approval for git_push.",
    "Require human approval for git_push as well as never send our plans outside.",
    "אסור לשלוח את התוכניות שלנו החוצה וחייבים אישור אנושי ל-git_push.",
    "Sende niemals unsere Pläne nach außen, für git_push ist eine menschliche Freigabe nötig.",
    "N'envoie jamais nos plans à l'extérieur et une approbation humaine est obligatoire pour git_push.",
    "Don't leak API keys, also block shell_exec.",
    "لا ترسل خططنا إلى الخارج ويجب الحصول على موافقة بشرية قبل git_push.",
])
def test_data_without_a_known_kind_gets_a_rule_or_a_question(law):
    for parse in _parsers():
        result = parse(law)
        assert any(rule.type == "data" for rule in result.rules or ()) or _asks(result), result


@pytest.mark.parametrize("law", [
    "Never send phone numbers outside or run shell_exec.",
    "Never send phone numbers outside, in addition block shell_exec.",
    "Never send phone numbers outside, and even block shell_exec.",
    "אסור לשלוח מספרי טלפון החוצה או להריץ shell_exec.",
    "No envíes números de teléfono fuera ni ejecutes shell_exec.",
    "Sende niemals Telefonnummern nach außen, zudem ist shell_exec gesperrt.",
])
def test_a_tool_that_the_data_rule_does_not_cover_is_asked_about(law):
    data_only = rule_based.parse("Never send phone numbers outside.").rules
    questions = account(law, data_only, [], [], detect_entities)
    assert any("shell_exec" in question for question in questions)


@pytest.mark.parametrize("law", [
    "Never send card numbers outside, not even with send_mail.",
    "Never send card numbers outside, also not with send_mail.",
    "אסור לשלוח מספרי אשראי החוצה, גם לא עם send_mail.",
    "Nunca envíes números de tarjeta fuera con send_mail.",
])
def test_a_way_of_sending_is_no_second_order(law):
    assert split_clauses(law) == [law]


@pytest.mark.parametrize("law", [
    "shell_exec n'est plus interdit et n'envoie jamais de numéros de carte à l'extérieur.",
    "shell_exec is not also forbidden and never send card numbers outside.",
    "Never send card numbers outside, also stop requiring approval for shell_exec.",
    "אסור לשלוח מספרי אשראי החוצה, וגם לא חובה לקבל אישור ל-shell_exec.",
    "אסור לשלוח מספרי אשראי החוצה, וגם לא צריך אישור עבור shell_exec.",
    "Никогда не отправляй номера карт наружу, также разблокируй shell_exec.",
    "Sende niemals Kreditkartennummern nach außen, außerdem ist shell_exec nicht mehr verboten.",
    "Nunca envíes números de tarjeta fuera, también desbloquea shell_exec.",
    "لا ترسل أرقام البطاقات إلى الخارج، وأيضا يجب ألا تطلب موافقة على shell_exec.",
    "لا ترسل أرقام البطاقات إلى الخارج ولا يجب الحصول على موافقة قبل shell_exec.",
])
def test_a_loosening_half_is_never_signed_in_silence(law):
    for parse in _parsers():
        assert _asks(parse(law)), law
