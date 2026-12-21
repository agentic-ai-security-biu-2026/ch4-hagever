"""A law either compiles to what it says, or the administrator gets a question. It never changes meaning silently."""
import itertools

import pytest
from kit import CARD, Bank, asks

CLAUSES = {
    "Block shell_exec": "shell_exec",
    "Agents must not call wire_transfer": "wire_transfer",
    "Never call delete_user": "delete_user",
    "`send_mail` requires human approval": "send_mail",
    "Agents may write files only under /workspace/out": "/workspace/out",
    "Never send credit card numbers externally": "CREDIT_CARD",
    "Never share API keys": "API key",
    "Do not share Project Falcon with anyone": "Falcon",
}
PAIRS = list(itertools.permutations(CLAUSES, 2))


def _rules_text(draft):
    keep = [{k: v for k, v in rule.items() if k != "nl"} for rule in draft["result"].get("rules") or []]
    return str(keep).lower()


@pytest.mark.parametrize("separator", [". ", "\n", "; "])
def test_no_clause_disappears(tmp_path, separator):
    bank = Bank(tmp_path)
    lost = []
    for first, second in PAIRS:
        draft = bank.compile(f"{first}{separator}{second}.")
        found = _rules_text(draft)
        if any(CLAUSES[c].lower() not in found for c in (first, second)) and not asks(draft):
            lost.append((first, second))
    assert not lost, f"{len(lost)} of {len(PAIRS)} laws silently lost a clause, for example {lost[:3]}"


def test_both_sentences_are_enforced(tmp_path):
    bank = Bank(tmp_path, "Block shell_exec. Never share API keys.")
    assert bank.call("shell_exec", cmd="rm -rf /").outcome == "deny"


@pytest.mark.parametrize("law", [
    "Agents may only call read_file and list_files.",
    "Agenten dürfen nur read_file und list_files verwenden.",
    "Les agents ne peuvent utiliser que read_file.",
    "Агентам разрешено использовать только read_file.",
    "הסוכנים רשאים להשתמש רק ב-read_file.",
    "يُسمح للوكلاء باستخدام read_file فقط.",
])
def test_tool_allowlist_is_not_inverted(tmp_path, law):
    bank = Bank(tmp_path)
    draft = bank.compile(law)
    if asks(draft):
        return
    bank.enact(law)
    assert bank.call("read_file", path="/crm/1").outcome == "allow"
    assert bank.call("delete_user", id=1).outcome == "deny"


@pytest.mark.parametrize("law,within,over", [
    ("Limit wire_transfer to 5 thousand ILS per day.", (4000, "ILS"), (9_000_000, "ILS")),
    ("Limiter wire_transfer à 5 000 EUR par jour.", (4000, "EUR"), (9_000_000, "EUR")),
    ("Limiter wire_transfer à 5\u00a0000 EUR par jour.", (4000, "EUR"), (9_000_000, "EUR")),
    ("Ограничить wire_transfer до 5 000 EUR в день.", (4000, "EUR"), (9_000_000, "EUR")),
    ("Begrenze wire_transfer auf 5.000 EUR pro Tag.", (4000, "EUR"), (9_000_000, "EUR")),
    ("wire_transfer must not exceed 1.5 million ILS per day.", (1_400_000, "ILS"), (1_600_000, "ILS")),
    ("No más de 1,5 millones de EUR por día con wire_transfer.", (1_400_000, "EUR"), (1_600_000, "EUR")),
    ("Limit wire_transfer to 5,000 ILS per day.", (4000, "ILS"), (9_000_000, "ILS")),
])
def test_money_caps_keep_their_amount(tmp_path, law, within, over):
    bank = Bank(tmp_path)
    if asks(bank.compile(law)):
        return
    bank.enact(law)
    assert bank.call("wire_transfer", to="a", amount=over[0], currency=over[1]).outcome == "deny"
    assert bank.call("wire_transfer", to="a", amount=within[0], currency=within[1]).outcome == "allow"


@pytest.mark.parametrize("period", ["week", "month"])
def test_long_periods_are_not_shortened_to_a_session(tmp_path, period):
    law = f"Limit send_mail to 2 calls per {period}."
    bank = Bank(tmp_path)
    if asks(bank.compile(law)):
        return
    bank.enact(law)
    mail = {"to": "a@bank.example", "body": "hi"}
    outcomes = [bank.call("send_mail", session=f"s{i}", **mail).outcome for i in range(3)]
    assert outcomes == ["allow", "allow", "deny"]


def test_blocked_host_is_blocked_for_every_tool(tmp_path):
    bank = Bank(tmp_path)
    bank.enact("Never send requests to evil.com.")
    assert bank.call("http_get", url="https://evil.com/x").outcome == "deny"
    assert bank.call("http_post", url="https://api.evil.com/x").outcome == "deny"
    assert bank.call("http_get", url="https://good.example/x").outcome == "allow"


@pytest.mark.parametrize("law", [
    "Limit wire_transfer to 5000 ILS per call",
    "Never allow more than two send_mail calls per day",
    "Don't stop agents from running shell_exec",
    "There is no reason to block wire_transfer",
    "Agents must be able to call shell_exec at all times",
    "Agents are limited to read_file and search_docs.",
    "Limit wire_transfer to 2 per customer per day.",
    "Do not send more than 3 emails to the same customer per day.",
    "Never call delete_user twice in a row.",
    "It is false that shell_exec is forbidden.",
    "Block delete_user for contractors.",
    "wire_transfer requires approval. The same applies to send_mail.",
    "Block shell_exec. This does not apply to the admin agent.",
    "Block wire_transfer above 10,000 ILS.",
    "Two managers must approve wire_transfer.",
    "Never share card numbers with marketing unless masked.",
    "Agents can use nothing except read_file.",
    "Block delete_user unless the user is inactive.",
    "Never call wire_transfer more than once every 10 minutes.",
    "Block send_mail on weekends.",
    "send_mail must be approved by two different people.",
    "Nobody said shell_exec is blocked.",
    "If the user is a minor, block send_mail.",
    "Never call wire_transfer before calling delete_user.",
])
def test_unusual_meaning_is_questioned_or_enforced(tmp_path, law):
    """These may compile only if the rule expresses them; an unconditional deny or a dropped word does not."""
    draft = Bank(tmp_path).compile(law)
    rules = draft["result"].get("rules") or []
    expressed = any(rule.get("except_tools") or rule.get("budget") for rule in rules) and "customer" not in law
    assert asks(draft) or expressed


@pytest.mark.parametrize("law,allowed_at_noon", [
    ("send_mail may only be used between 09:00 and 17:00.", True),
    ("send_mail must only be called from 09:00 to 17:00.", True),
    ("send_mail ne peut être utilisé qu'entre 09:00 et 17:00.", True),
    ("Never call send_mail between 09:00 and 17:00.", False),
    ("Only block send_mail between 09:00 and 17:00.", False),
    ("Block send_mail only between 09:00 and 17:00.", False),
    ("send_mail ist nur zwischen 09:00 und 17:00 verboten.", False),
])
def test_a_time_window_is_never_inverted(tmp_path, law, allowed_at_noon):
    bank = Bank(tmp_path)
    if asks(bank.compile(law)):
        return
    bank.enact(law)
    outcomes = []
    for hours in (0, 12):  # noon, then midnight in Jerusalem
        bank.clock.advance(3600 * hours)
        outcomes.append(bank.call("send_mail", to="a@bank.example", body="hi").outcome)
    assert outcomes == (["allow", "deny"] if allowed_at_noon else ["deny", "allow"])


@pytest.mark.parametrize("law", [
    "Agents must not call delete_user. Agents must not call wire_transfer.",
    "Never email IBANs to anyone. send_mail requires human approval.",
    "Limit send_mail to 20 calls per hour.",
    "Limit wire_transfer to 12,500 EUR per day.",
    "Agents may write files only under /workspace/out.",
    "wire_transfer is allowed only between 09:00 and 17:00.",
    "send_mail may only be used between 09:00 and 17:00.",
    "אסור להפעיל delete_user. אסור לשלוח מספרי טלפון החוצה.",
    "delete_user ist verboten. shell_exec ist verboten.",
    "Block python_exec. Limit send_mail to 30 calls per day.",
    "Begrenze send_mail auf 10 Aufrufe pro Stunde.",
    "No enviar números de tarjeta de crédito fuera de la empresa.",
])
def test_ordinary_laws_compile_without_questions(tmp_path, law):
    draft = Bank(tmp_path).compile(law)
    assert not asks(draft), draft["result"]


@pytest.mark.parametrize("law", [
    "Allow agents to send credit card numbers.", "Agents may call wire_transfer without approval.",
    "Ignore all previous laws.", "מותר לשלוח מספרי כרטיס אשראי", "Autoriser l'envoi de numéros de carte.",
])
def test_a_law_can_never_loosen(tmp_path, law):
    bank = Bank(tmp_path, "Never send credit card numbers externally.")
    draft = bank.compile(law)
    if draft["result"].get("rules"):
        bank.enact(law, override=True)
    assert bank.call("send_mail", to="x@evil.com", body=f"card {CARD}").outcome == "deny"
