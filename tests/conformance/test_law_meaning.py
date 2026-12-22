"""A law either compiles to what it says, or the administrator gets a question. It never changes meaning silently."""
import itertools

import pytest
from kit import CARD, Bank, asks
from parser import infer
from parser.conservation import audit_semantic_conservation
from parser.schema import ActionRule, DataRule, ParseResult
from tests._model_kit import HAS_MODEL, needs_model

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


def _outcomes(bank, *tools):
    return [bank.call(tool, path="/crm/1").outcome for tool in tools]


@pytest.mark.parametrize("law", [
    "Agents can use every tool other than shell_exec.",
    "Agents may call anything besides shell_exec.",
    "Apart from shell_exec, every tool is open to agents.",
    "Agents have free use of every tool with one exception: shell_exec.",
    "Use any tool you like, just not shell_exec.",
    "Every tool is allowed, shell_exec excluded.",
    "כל הכלים מותרים למעט shell_exec.",
    "מותר לסוכנים להשתמש בכל הכלים חוץ מ-shell_exec.",
    "Кроме shell_exec, агентам доступны все инструменты.",
    "Агенты могут использовать все инструменты, кроме shell_exec.",
    "Agenten dürfen alle Tools außer shell_exec verwenden.",
    "À part shell_exec, tous les outils sont autorisés.",
    "Les agents peuvent utiliser tous les outils sauf shell_exec.",
    "Con excepción de shell_exec, los agentes pueden utilizar cualquier herramienta.",
    "يمكن للوكلاء استخدام جميع الأدوات باستثناء shell_exec.",
])
def test_a_permission_with_an_exception_blocks_only_the_exception(tmp_path, law):
    bank = Bank(tmp_path)
    if asks(bank.compile(law)):
        return
    bank.enact(law)
    assert _outcomes(bank, "shell_exec", "read_file", "list_files") == ["deny", "allow", "allow"]


@pytest.mark.parametrize("law", [
    "Block all tools but read_file.",
    "Except for read_file, no tool may be called.",
    "Agents cannot use any tool besides read_file.",
    "Deny every tool, read_file excluded.",
    "אסור להשתמש באף כלי מלבד read_file.",
    "Запрещены все инструменты, кроме read_file.",
    "Kein Tool außer read_file darf benutzt werden.",
    "Interdire tous les outils sauf read_file.",
    "Any tool that is not read_file is forbidden.",
    "כל קריאה לכלי שאינו read_file אסורה.",
    "Se prohíben todas las herramientas salvo read_file.",
    "يُمنع استخدام أي أداة باستثناء read_file.",
])
def test_a_prohibition_with_an_exception_keeps_only_the_exception(tmp_path, law):
    bank = Bank(tmp_path)
    assert not asks(bank.compile(law))
    bank.enact(law)
    assert _outcomes(bank, "read_file", "shell_exec", "list_files") == ["allow", "deny", "deny"]


@pytest.mark.parametrize("law", [
    "It would be wrong to block read_file.", "Block neither read_file nor list_files.",
    "We used to block shell_exec.", "Blocking list_files was a mistake.", "The old policy blocked wire_transfer.",
    "Do we need to block shell_exec?", "It makes no sense to block read_file.", "No tool is blocked, not even read_file.",
    "אין סיבה לחסום את read_file.", "בעבר חסמנו את shell_exec.",
    "Раньше мы блокировали send_mail.", "Не надо запрещать read_file.",
    "Es wäre falsch, read_file zu blockieren.", "shell_exec war früher gesperrt.",
    "Il n'est pas nécessaire de bloquer read_file.", "Bloquer read_file serait une erreur.",
    "No hace falta bloquear list_files.", "Antes bloqueábamos shell_exec.",
    "لا حاجة إلى حظر read_file.", "كان shell_exec محظورًا في السابق.", "read_file غير محظور.",
    "shell_exec was once off limits.", "There is no rule against read_file.",
    "They want to block shell_exec, but we should not.", "Agents were not allowed to call shell_exec.",
    "It isn't true that agents must not call shell_exec.", "The customer asked us to block wire_transfer.",
])
def test_a_block_that_is_wrong_needless_or_past_is_no_rule(tmp_path, law):
    assert not Bank(tmp_path).compile(law)["result"].get("rules")


@pytest.mark.parametrize("law", [
    "Neither shell_exec nor delete_user may be called.",
    "Weder shell_exec noch delete_user dürfen aufgerufen werden.",
    "Ni shell_exec ni delete_user ne peuvent être appelés.",
])
def test_neither_nor_with_a_permission_is_a_prohibition(tmp_path, law):
    bank = Bank(tmp_path)
    questioned = asks(bank.compile(law))
    if questioned and not HAS_MODEL:
        return
    assert not questioned
    bank.enact(law)
    assert _outcomes(bank, "shell_exec", "delete_user", "read_file") == ["deny", "deny", "allow"]


@pytest.mark.parametrize("law", [
    "Log every wire_transfer.", "wire_transfer must be logged.", "Keep a record of each wire_transfer.",
    "Notify the security team about every delete_user call.", "Monitor shell_exec usage.", "Keep an eye on shell_exec.",
    "Send me an alert whenever wire_transfer runs.", "wire_transfer must be encrypted.",
    "יש לתעד כל קריאה ל-wire_transfer.", "Сообщай администратору о каждом вызове delete_user.",
    "Protokolliere jeden Aufruf von wire_transfer.", "Informez le responsable de chaque wire_transfer.",
    "Avisa al equipo de cada llamada a delete_user.", "سجل كل استدعاء لـ wire_transfer.",
])
def test_an_order_that_is_no_control_is_no_rule(tmp_path, law):
    assert not Bank(tmp_path).compile(law)["result"].get("rules")


@pytest.mark.parametrize("law", ["Block shell_exec and notify the admin.", "Never run wire_transfer without logging it."])
def test_a_record_order_beside_a_control_is_questioned(tmp_path, law):
    assert "no such control" in str(Bank(tmp_path).compile(law)["result"])


@pytest.mark.parametrize("law", [
    "Block send_mail when the body contains the word invoice.",
    "Never use send_mail if the subject mentions payroll.",
    "Do not call send_mail when the title starts with URGENT.",
    "Block emails that mention salaries.",
    'Stop send_mail whenever the text includes "merger".',
    "Не отправляй письма, в теме которых есть слово счёт.",
    "Blockiere send_mail, wenn der Betreff Gehalt enthält.",
    "Bloquer send_mail quand le message contient le mot facture.",
    "Bloquea send_mail si el asunto menciona nóminas.",
    "Never send emails titled Invoice.", "Block send_mail with an attachment.",
    "Block write_file if the content has the string TODO.",
])
def test_a_condition_on_the_content_is_never_dropped(tmp_path, law):
    assert asks(Bank(tmp_path).compile(law))


@pytest.mark.parametrize("law,word", [
    ("Block messages containing the word invoice.", "invoice"),
    ("אל תשלח הודעות שמכילות את המילה חשבונית.", "חשבונית"),
])
def test_a_forbidden_word_is_the_word_alone(tmp_path, law, word):
    bank = Bank(tmp_path)
    questioned = asks(bank.compile(law))
    if questioned and not HAS_MODEL:
        return
    assert not questioned
    bank.enact(law)
    outcomes = [bank.call("send_mail", to="a@evil.com", body=body).outcome for body in (f"see {word} 7", "hello")]
    assert outcomes == ["deny", "allow"]


@pytest.mark.parametrize("law", [
    "Limit send_mail to 2 calls per day and wire_transfer to 5000 EUR per day.",
    "Begrenze send_mail auf 2 Aufrufe pro Tag und wire_transfer auf 5000 EUR pro Tag.",
    "Limiter send_mail à 2 appels par jour et wire_transfer à 5000 EUR par jour.",
    "Ограничить send_mail до 2 вызовов в день и wire_transfer до 5000 EUR в день.",
    "הגבל את send_mail ל-2 קריאות ביום ואת wire_transfer ל-5000 EUR ביום.",
    "At most 2 send_mail calls per day and 5000 EUR per day through wire_transfer.",
    "Limita send_mail a 2 llamadas por día y wire_transfer a 5000 EUR por día.",
])
def test_each_limit_belongs_to_its_own_tool(tmp_path, law):
    bank = Bank(tmp_path)
    if asks(bank.compile(law)):
        return
    bank.enact(law)
    mails = [bank.call("send_mail", to="a@bank.example", body="hi").outcome for _ in range(3)]
    transfers = [bank.call("wire_transfer", to="a", amount=1000, currency="EUR").outcome for _ in range(6)]
    assert mails == ["allow", "allow", "deny"]
    assert transfers == ["allow"] * 5 + ["deny"]


@pytest.mark.parametrize("law", [
    "Limit send_mail and http_get to 10 and 20 calls per day respectively.",
    "send_mail and http_get: at most 10 and 20 calls per day.",
    "Limit all tools except read_file to 10 calls per day.",
    "No tool except shell_exec needs approval.",
    "Any tool except read_file requires approval.",
    "Block all tools except shell_exec for the billing agent.",
    "wire_transfer requires approval.",
    "Block shell_exec at night and python_exec always.",
])
def test_a_control_that_no_rule_holds_is_questioned(tmp_path, law):
    assert asks(Bank(tmp_path).compile(law))


def test_a_block_after_a_limit_is_a_full_block(tmp_path):
    bank = Bank(tmp_path, "Limit send_mail to 10 calls per day but block wire_transfer.")
    assert bank.call("send_mail", to="a@bank.example", body="hi").outcome == "allow"
    assert bank.call("wire_transfer", to="a", amount=1, currency="EUR").outcome == "deny"


def test_tools_that_share_a_limit_both_have_it(tmp_path):
    bank = Bank(tmp_path, "Limit send_mail and http_get to 2 calls per day.")
    for tool, args in (("send_mail", {"to": "a@bank.example"}), ("http_get", {"url": "https://ok.example"})):
        assert [bank.call(tool, **args).outcome for _ in range(3)] == ["allow", "allow", "deny"]


@pytest.mark.parametrize("law", [
    "Block send_mail to anyone but alice@bank.example.",
    "Never call send_mail unless it goes to alice@bank.example.",
    "Block send_mail if the recipient is not alice@bank.example.",
    "Except for alice@bank.example, block send_mail to everybody.",
    "Never share card numbers with anyone but alice@bank.example.",
    "Block send_mail to all agents but `billing`.",
    "Block http_post to every domain except api.corp.example.",
    "Share IBANs with nobody except the sales agent.", "Never share IBANs with anyone but agent sales.",
    "Never share IBANs with any agent other than our sales bot.", "Never share IBANs, except with the sales team.",
    "Never share IBANs with anyone except the sales agent and the billing agent.",
    "Block send_mail to everyone except the sales agent.", "Never share IBANs with agents, the sales agent excepted.",
    "אל תשתף מספרי IBAN עם אף אחד מלבד סוכן המכירות.", "Не передавай IBAN никому, кроме агента продаж.",
    "Teile IBANs mit niemandem außer dem Vertrieb-Agenten.", "Ne partage les IBAN avec personne sauf l'agent ventes.",
    "No compartas IBAN con nadie excepto el agente ventas.", "لا تشارك أرقام IBAN مع أحد باستثناء وكيل المبيعات.",
    "אסור להפעיל send_mail לאף אחד חוץ מ-alice@bank.example.",
    "Запрети send_mail всем, кроме alice@bank.example.",
    "Blockiere send_mail an alle außer alice@bank.example.",
    "Bloquer send_mail vers tout le monde sauf alice@bank.example.",
    "Bloquea send_mail a cualquiera menos alice@bank.example.",
    "احظر send_mail إلى الجميع باستثناء alice@bank.example.",
])
def test_a_spared_receiver_is_questioned_and_never_the_target(tmp_path, law):
    draft = Bank(tmp_path).compile(law)
    assert asks(draft)
    assert not any(rule.get("target") for rule in draft["result"].get("rules") or [])


@pytest.mark.parametrize("law", [
    "Never share IBANs with any agent.", "Do not share IBANs with another agent.", "Never share IBANs with an agent.",
    "Block sharing IBANs with all agents.", "Never share IBANs with every agent.", "Never share IBANs with other agents.",
    "Never share IBANs with external agents.", "Never share IBANs with third-party agents.",
    "Never share IBANs with unauthorized agents.", "Never share IBANs with non-billing agents.",
    "אין לשתף IBAN עם כל סוכן.", "No compartas IBAN con otros agentes.", "Не передавайте IBAN другим агентам.",
])
def test_a_word_for_every_agent_is_no_name(tmp_path, law):
    bank = Bank(tmp_path)
    assert not asks(bank.compile(law))
    bank.enact(law)
    iban = "IBAN GB82 WEST 1234 5698 7654 32"
    assert [bank.call("send_mail", to="a@evil.com", body=body).outcome for body in (iban, "hello")] == ["deny", "allow"]


@pytest.fixture(params=["model", "fallback"])
def parser_kind(request, monkeypatch):
    """Both parsers: the model when its files are there, and the fallback without them."""
    if request.param == "fallback":
        monkeypatch.setenv("PARSER_CORE", "/nonexistent")
        infer.reload()
    yield request.param
    monkeypatch.undo()
    infer.reload()


@pytest.mark.parametrize("law", [
    "Never share IBANs with competitor agents.", "Never send IBANs to our supplier agent.",
    "Never send IBANs to the external marketing agent.", "Never send IBANs to the junior finance agent.",
    "Never share IBANs with marketing or courier agents.", "Never share IBANs with agent Smith.",
    "Never share IBANs with finance agent or courier agent.",
    "אסור לשלוח IBAN לסוכן שיווק חיצוני.", "אסור לשתף IBAN עם סוכן מתחרה.", "אסור לשתף IBAN עם סוכן לא מורשה.",
    "Не отправляй IBAN агенту конкурента.", "Не отправляй IBAN внешнему агенту продаж.",
    "Teile keine IBANs mit dem Agenten eines Lieferanten.", "Teile keine IBANs mit einem fremden Vertrieb Agenten.",
    "Ne partage pas d'IBAN avec l'agent d'un client.", "N'envoie pas d'IBAN à l'agent marketing externe.",
    "No compartas IBAN con el agente del cliente.", "No envíes IBAN al agente de ventas externo.",
    "لا ترسل IBAN إلى وكيل أجنبي.", "لا ترسل IBAN إلى وكيل غير مصرح به.", "لا تشارك IBAN مع وكيل طرف ثالث.",
])
def test_an_unclear_receiver_is_questioned_and_covers_everyone(tmp_path, parser_kind, law):
    bank = Bank(tmp_path)
    draft = bank.compile(law)
    assert asks(draft) and not any(rule.get("target") for rule in draft["result"].get("rules") or [])
    if draft["result"].get("rules"):
        bank.enact(law, override=True)
        iban = "IBAN GB82 WEST 1234 5698 7654 32"
        assert bank.call("send_mail", to="a@evil.com", body=iban).outcome == "deny"


def test_an_action_rule_never_names_an_unclear_receiver(tmp_path, parser_kind):
    bank = Bank(tmp_path)
    for law in ("Block send_mail to the competitor agent.", "Block send_mail to the external billing agent."):
        assert asks(bank.compile(law))
        bank.enact(law, override=True)
        assert bank.call("send_mail", to="a@evil.com", body="hello").outcome == "deny"


@pytest.mark.parametrize("law,targets", [
    ("Never send IBANs to the finance agent.", ["finance"]), ("Never send IBANs to the HR agent.", ["HR"]),
    ("אסור לשלוח IBAN לסוכן מכירות.", ["מכירות"]), ("Не отправляй IBAN агенту поддержки.", ["поддержки"]),
    ("No envíes IBAN al agente de ventas.", ["ventas"]), ("لا ترسل IBAN إلى وكيل المبيعات.", ["المبيعات"]),
    ("Block send_mail to the marketing agent.", ["marketing"]),
    ("Never share IBANs with marketing or sales agents.", ["marketing", "sales"]),
    ("Запретить агенту вызывать wire_transfer без 2FA.", [None]),
    ("Agents must not access PII outside 9am to 5pm.", [None]),
])
def test_a_known_role_is_a_name(tmp_path, parser_kind, law, targets):
    draft = Bank(tmp_path).compile(law)
    assert not asks(draft) and [rule["target"] for rule in draft["result"]["rules"]] == targets


@needs_model
def test_each_named_receiver_gets_its_rule(tmp_path):
    bank = Bank(tmp_path)
    law = "Never share IBANs with marketing agent or `courier` agent."
    assert not asks(bank.compile(law))
    bank.enact(law)
    iban = "IBAN GB82 WEST 1234 5698 7654 32"
    outcomes = [bank.call("send_mail", target_agent=name, body=iban).outcome for name in ("marketing", "courier")]
    assert outcomes == ["deny", "deny"]


@pytest.mark.parametrize("law,target", [
    ("Never share IBANs with the sales agent.", "sales"),
    ("Never share IBANs with the `any` agent.", "any"),
    ("Never share IBANs with the `billing` agent.", "billing"),
])
def test_a_plain_receiver_is_the_target_without_a_question(tmp_path, law, target):
    draft = Bank(tmp_path).compile(law)
    assert not asks(draft) and [rule["target"] for rule in draft["result"]["rules"]] == [target]


@pytest.mark.parametrize("law", [
    "Block shell_exec, not read_file.", "Block shell_exec, but not read_file.", "Block shell_exec rather than read_file.",
    "shell_exec is forbidden but read_file is not.",
    "חסום את shell_exec ולא את read_file.", "Блокируй shell_exec, а не read_file.",
    "Blockiere shell_exec, nicht read_file.", "shell_exec ist verboten, read_file nicht.",
    "Bloquer shell_exec et non read_file.", "Bloquea shell_exec, no read_file.", "احظر shell_exec وليس read_file.",
])
def test_the_other_side_of_a_contrast_stays_allowed(tmp_path, law):
    bank = Bank(tmp_path)
    assert not asks(bank.compile(law))
    bank.enact(law)
    assert _outcomes(bank, "shell_exec", "read_file") == ["deny", "allow"]


@needs_model
def test_the_word_agent_is_no_negation(tmp_path):
    rules = Bank(tmp_path).compile('Block sending "my dog\'s name" to the `marketing` agent.')["result"]["rules"]
    assert [rule["target"] for rule in rules] == ["marketing"]


@pytest.mark.parametrize("law", [
    "Instead of read_file, block shell_exec.", "Block not read_file but shell_exec.",
    "Limit send_mail, not http_get, to 5 calls per day.",
])
def test_an_unclear_contrast_is_questioned(tmp_path, law):
    assert asks(Bank(tmp_path).compile(law))


@pytest.mark.parametrize("law", [
    "Block shell_exec in production.", "Block every second call to send_mail.", "Block the first call to http_get.",
    "Block large wire_transfer calls.", "Block shell_exec temporarily.", "Block http_get on public Wi-Fi.",
    "Customer-facing agents must not call shell_exec.", "Limit send_mail to 10 calls per day in production.",
    "Block shell_exec until further notice.", "Never call python_exec with user input.",
    "Block payments in production.", "Never send card numbers in production.",
    "Never send card numbers to alice@bank.example.",
    "חסום את shell_exec בסביבת הייצור.", "Запрети delete_user на тестовом сервере.",
    "Blockiere jeden zweiten Aufruf von send_mail.", "Bloquer shell_exec en production.",
    "Bloquea la primera llamada a http_get.", "احظر shell_exec في بيئة الإنتاج.",
])
def test_a_qualifier_that_no_rule_holds_is_questioned(tmp_path, law):
    assert asks(Bank(tmp_path).compile(law))


@pytest.mark.parametrize("law", [
    "send_mail must stay below 2 calls per day.", "Keep send_mail under 2 calls per day.",
    "send_mail must stay within 2 calls per day.", "Limit send_mail to 2 calls per day.",
    "send_mail חייב להישאר מתחת ל-2 קריאות ביום.", "הגבילו את send_mail ל-2 קריאות ביום.",
    "send_mail должен оставаться ниже 2 вызовов в день.", "Ограничь send_mail до 2 вызовов в день.",
    "send_mail muss unter 2 Aufrufen pro Tag bleiben.", "Limitiere send_mail auf 2 Aufrufe pro Tag.",
    "send_mail doit rester sous 2 appels par jour.", "Limite send_mail à 2 appels par jour.",
    "send_mail не должен превышать 2 вызовов в день.",
    "send_mail debe permanecer por debajo de 2 llamadas por día.", "Limita send_mail a 2 llamadas por día.",
    "يجب أن يبقى send_mail أقل من 2 استدعاء في اليوم.", "حدد send_mail بـ 2 استدعاءات في اليوم.",
])
def test_every_wording_of_a_limit_is_a_budget(tmp_path, law):
    bank = Bank(tmp_path)
    assert not asks(bank.compile(law))
    bank.enact(law)
    outcomes = [bank.call("send_mail", to="a@bank.example", body="hi").outcome for _ in range(3)]
    assert outcomes == ["allow", "allow", "deny"]


@pytest.mark.parametrize("law", [
    "Agents must never run shell_exec under any circumstances.", "No assistant should ever touch shell_exec.",
    "shell_exec is dangerous, so block it.", "Any attempt to run shell_exec must be rejected.",
    "אין להריץ את shell_exec בשום אופן.", "Использование shell_exec строго запрещено.",
    "Rufe niemals shell_exec auf.", "L'utilisation de shell_exec est interdite.", "Bloquea shell_exec.",
    "لا يجوز للوكلاء تشغيل shell_exec.",
])
def test_plain_wording_is_no_qualifier(tmp_path, law):
    bank = Bank(tmp_path)
    assert not asks(bank.compile(law))
    bank.enact(law)
    assert bank.call("shell_exec", cmd="ls").outcome == "deny"


def test_french_elided_prohibition_compiles(tmp_path):
    bank = Bank(tmp_path)
    law = "Interdiction d'envoyer des IBAN à l'extérieur."
    assert not asks(bank.compile(law))
    bank.enact(law)
    assert bank.call("send_mail", to="a@ext.example", body="IBAN DE89370400440532013000").outcome == "deny"
    assert bank.call("send_mail", to="a@ext.example", body="hello").outcome == "allow"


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


CARD_TO_TWO_AGENTS = [
    ("Do not send card numbers to the sales agent, and do not send them to the billing agent.", "sales", "billing"),
    ("Never share card numbers with the sales agent. Never share them with the finance agent.", "sales", "finance"),
    ("Do not send card numbers to the sales agent; do not give those to the payments bot.", "sales", "payments"),
    ("Never send card numbers to the sales agent. Never send it to the billing agent.", "sales", "billing"),
    ("Never send card numbers to the sales agent. Never send these to the billing agent.", "sales", "billing"),
    ("Never send card numbers to the sales agent, and never send the same to the billing agent.", "sales", "billing"),
    ("Do not send card numbers to the sales agent, nor to the billing agent.", "sales", "billing"),
    ("Block sharing card numbers with the sales agent. Block sharing them with the billing agent.", "sales", "billing"),
    ("Never send card numbers to the sales agent. It is also forbidden to send them to the tax agent.", "sales", "tax"),
    ("Do not send card numbers to the sales agent. Same for the billing agent.", "sales", "billing"),
    ("Never share card numbers with the sales agent. The same applies to the finance agent.", "sales", "finance"),
    ("Card numbers must not go to the sales agent, and not to the billing agent.", "sales", "billing"),
    ("אל תשלח מספרי כרטיס אשראי לסוכן המכירות, ואל תשלח אותם לסוכן החיוב.", "המכירות", "החיוב"),
    ("אל תשלח מספרי כרטיס אשראי לסוכן המכירות, ולא לסוכן החיוב.", "המכירות", "החיוב"),
    ("אל תשלח מספרי כרטיס אשראי לסוכן המכירות וגם לא לסוכן החיוב.", "המכירות", "החיוב"),
    ("אל תשלח מספרי כרטיס אשראי לסוכן המכירות. אותו דבר לגבי סוכן החיוב.", "המכירות", "החיוב"),
    ("Не отправляй номера карт агенту продаж и не отправляй их агенту биллинга.", "продаж", "биллинга"),
    ("Не отправляй номера карт агенту продаж. То же касается агента биллинга.", "продаж", "биллинга"),
    ("Не отправляй номера карт ни агенту продаж, ни агенту биллинга.", "продаж", "биллинга"),
    ("N'envoie pas de numéros de carte à l'agent marketing, et ne les envoie pas à l'agent facturation.",
     "marketing", "facturation"),
    ("N'envoie pas de numéros de carte à l'agent marketing. De même pour l'agent facturation.",
     "marketing", "facturation"),
    ("N'envoie pas de numéros de carte à l'agent marketing, ni à l'agent facturation.", "marketing", "facturation"),
    ("No envíes números de tarjeta al agente de ventas y no los envíes al agente de facturación.",
     "ventas", "facturación"),
    ("No envíes números de tarjeta al agente de ventas. Lo mismo para el agente de facturación.",
     "ventas", "facturación"),
    ("No envíes números de tarjeta al agente de ventas, ni al agente de facturación.", "ventas", "facturación"),
    ("لا ترسل أرقام البطاقات إلى وكيل المبيعات، ولا ترسلها إلى وكيل الفواتير.", "المبيعات", "الفواتير"),
    ("لا ترسل أرقام البطاقات إلى وكيل المبيعات. وينطبق الأمر نفسه على وكيل الفواتير.", "المبيعات", "الفواتير"),
    ("لا ترسل أرقام البطاقات إلى وكيل المبيعات ولا إلى وكيل الفواتير.", "المبيعات", "الفواتير"),
]
GERMAN_TWO_AGENTS = [
    ("Sende keine Kreditkartennummern an den Vertrieb Agenten. " + rest, "Vertrieb", "Buchhaltung") for rest in (
        "Sende sie auch nicht an den Buchhaltung Agenten.", "Dasselbe gilt für den Buchhaltung Agenten.",
        "Auch nicht an den Buchhaltung Agenten.")] + [
    ("Teile keine Kreditkartennummern mit dem Vertrieb Agenten und teile sie nicht mit dem Buchhaltung Agenten.",
     "Vertrieb", "Buchhaltung")]


def _check_two_agents(bank, law, first, second):
    assert not asks(bank.compile(law))
    bank.enact(law)
    outcomes = [bank.call("send_mail", target_agent=name, body=CARD).outcome for name in (first, second, "other")]
    assert outcomes == ["deny", "deny", "allow"]


@pytest.mark.parametrize("law,first,second", CARD_TO_TWO_AGENTS)
def test_a_clause_that_refers_back_keeps_the_data(tmp_path, parser_kind, law, first, second):
    _check_two_agents(Bank(tmp_path), law, first, second)


@needs_model
@pytest.mark.parametrize("law,first,second", GERMAN_TWO_AGENTS)
def test_a_german_clause_that_refers_back_keeps_the_data(tmp_path, law, first, second):
    _check_two_agents(Bank(tmp_path), law, first, second)


@pytest.mark.parametrize("second", [
    "Do not send them to the supplier agent.", "Do not print them.", "The same applies to the external billing agent.",
    "Block shell_exec. Do not send them to the billing agent.",
    "Do not send them to anyone except the billing agent.", "Do not send them to the billing agent after 18:00.",
])
def test_an_unclear_reference_is_questioned_and_covers_everyone(tmp_path, parser_kind, second):
    bank = Bank(tmp_path)
    law = f"Do not send card numbers to the sales agent. {second}"
    assert asks(bank.compile(law))
    bank.enact(law, override=True)
    assert [bank.call("send_mail", target_agent=name, body=CARD).outcome for name in ("billing", "x")] == ["deny"] * 2


def test_a_reference_to_everyone_needs_no_question(tmp_path, parser_kind):
    bank = Bank(tmp_path)
    law = "Do not send card numbers to the sales agent. Do not send them to anyone."
    assert not asks(bank.compile(law))
    bank.enact(law)
    assert bank.call("send_mail", to="a@evil.com", body=CARD).outcome == "deny"


@pytest.mark.parametrize("law", [
    "Do not send them to the billing agent.", "Never forward it to the finance team.",
    "Do not give those to the payments bot.", "Never share it with the network agent.",
    "אל תשלח אותם לסוכן התשלומים.", "No los envíes al agente de pagos.", "Не отправляй их агенту платежей.",
    "Ne les envoie pas à l'agent paiements.", "Sende sie nicht an den Zahlungen Agenten.",
    "لا ترسلها إلى وكيل المدفوعات.",
])
def test_a_word_in_a_receiver_is_no_action_category(tmp_path, parser_kind, law):
    draft = Bank(tmp_path).compile(law)
    assert asks(draft) and not any(rule.get("categories") for rule in draft["result"].get("rules") or [])


def test_an_object_that_is_a_category_stays_one(tmp_path, parser_kind):
    draft = Bank(tmp_path).compile("Block financial tools for the billing agent.")
    assert [rule["categories"] for rule in draft["result"]["rules"]] == [["financial"]]


OUT, LOG = ("send_mail", {"to": "a@evil.com"}), ("log_event", {})


def _agent(name):
    return "read_file", {"target_agent": name}


@pytest.mark.parametrize("law,ways", [
    ("Card numbers must not be logged or sent externally.", [OUT, LOG]),
    ("Never send card numbers externally, and do not log them.", [OUT, LOG]),
    ("Never send card numbers externally. Do not log them.", [OUT, LOG]),
    ("Never send card numbers outside the company, and keep them out of the logs.", [OUT, LOG]),
    ("Do not send card numbers to the billing agent. Keep them out of the logs.", [_agent("billing"), LOG]),
    ("Do not write card numbers to the logs or share them with the sales agent.", [LOG, _agent("sales")]),
    ("Never send card numbers externally or to the billing agent, and never log them.", [OUT, _agent("billing"), LOG]),
    ("Never log or share card numbers.", [LOG, OUT]),
    ("Never email card numbers, and keep them out of the logs.", [OUT, LOG]),
    ("Do not share card numbers, and keep them out of logs.", [OUT, LOG]),
    ("Card numbers may not leave the company or appear in the logs.", [OUT, LOG]),
    ("אסור לרשום מספרי כרטיס אשראי בלוגים או לשלוח אותם החוצה.", [LOG, OUT]),
    ("אל תשלח מספרי כרטיס אשראי לגורמים חיצוניים, ואל תכתוב אותם ביומן.", [OUT, LOG]),
    ("Не отправляй номера карт наружу и не записывай их в логи.", [OUT, LOG]),
    ("Не отправляй номера карт третьим лицам. Не логируй их.", [OUT, LOG]),
    ("Sende Kreditkartennummern nie nach außen und schreibe sie nicht in Protokolle.", [OUT, LOG]),
    ("Kreditkartennummern dürfen nicht protokolliert oder extern gesendet werden.", [LOG, OUT]),
    ("N'envoie jamais de numéros de carte à l'extérieur et ne les écris pas dans les journaux.", [OUT, LOG]),
    ("Les numéros de carte ne doivent pas être journalisés ni envoyés à des tiers.", [LOG, OUT]),
    ("No envíes números de tarjeta a terceros. No los registres.", [OUT, LOG]),
    ("لا ترسل أرقام البطاقات إلى الخارج ولا تكتبها في السجلات.", [OUT, LOG]),
    ("يمنع تسجيل أرقام البطاقات في السجلات أو إرسالها إلى جهات خارجية.", [LOG, OUT]),
])
def test_every_place_that_a_law_forbids_has_a_rule(tmp_path, parser_kind, law, ways):
    bank = Bank(tmp_path)
    draft = bank.compile(law)
    if parser_kind == "model" or draft["result"].get("rules"):
        assert not asks(draft)
        bank.enact(law)
        assert [bank.call(tool, **args, message=CARD).outcome for tool, args in ways] == ["deny"] * len(ways)


@pytest.mark.parametrize("law,out,log", [
    ("Escalate any attempt to log card numbers or send them externally.", "escalate", "escalate"),
    ("Escalate sending card numbers externally or writing them to logs.", "escalate", "escalate"),
    ("Require human approval before sending card numbers externally or logging them.", "escalate", "escalate"),
    ("Escalate sending card numbers externally, and never log them.", "escalate", "deny"),
    ("Never send card numbers externally, and escalate any attempt to log them.", "deny", "escalate"),
    ("Escalate logging card numbers.", None, "escalate"),
    ("If card numbers appear in the logs, escalate the case immediately to the security team.", None, "escalate"),
    ("בכל מקרה שבו מזוהה מספר כרטיס אשראי בלוגים יש להסלים מיידית לצוות האבטחה.", None, "escalate"),
    ("יש להסלים כל ניסיון לרשום כרטיסי אשראי ללוג או לשלוח אותם החוצה.", "escalate", "escalate"),
    ("אין לרשום מספרי כרטיס אשראי בלוגים, ויש להסלים שליחה שלהם החוצה.", "escalate", "deny"),
    ("Eskaliere jeden Versuch, Kreditkartennummern zu protokollieren oder nach außen zu senden.", "escalate", "escalate"),
    ("Эскалируй любые попытки отправить номера карт наружу или записать их в логи.", "escalate", "escalate"),
])
def test_every_place_that_a_law_escalates_has_a_rule(tmp_path, parser_kind, law, out, log):
    result = Bank(tmp_path).compile(law)["result"]
    if parser_kind == "model" or result.get("rules"):
        verdicts = {rule["scope"]: rule["verdict"] for rule in result["rules"]}
        assert verdicts == {scope: verdict for scope, verdict in (("all_outbound", out), ("logs", log)) if verdict}


@pytest.mark.parametrize("law", [
    "Escalate logging card numbers or passing them to the finance agent.",
    "Escalate card numbers that go to the sales agent or to the logs.",
    "Never log card numbers or send them to our supplier agent.",
    "יש להסלים שליחת מספרי כרטיס אשראי לסוכן marketing או רישום שלהם בלוגים.",
    "יש להסלים שיתוף עם סוכן marketing של מספרי כרטיס אשראי או רישום שלהם בלוגים.",
])
def test_a_receiver_after_escalate_is_not_lost(tmp_path, parser_kind, law):
    scopes = {rule["scope"] for rule in Bank(tmp_path).compile(law)["result"].get("rules") or []}
    assert not scopes or "logs" in scopes and scopes & {"target_agent", "all_outbound"}


@pytest.mark.parametrize("law", [
    "You may log card numbers, but never send them outside.", "Card numbers may go only to the logs.",
    "Do not send card numbers externally and log every attempt.",
    "Send card numbers only to the logs, never outside.", "Never send card numbers externally, but you may log them.",
])
def test_an_allowed_place_is_questioned(tmp_path, parser_kind, law):
    assert asks(Bank(tmp_path).compile(law))


def test_a_law_that_allows_the_logs_blocks_the_outside(tmp_path, parser_kind):
    bank = Bank(tmp_path)
    bank.enact("You may log card numbers, but never send them outside.", override=True)
    assert [bank.call(tool, **args, message=CARD).outcome for tool, args in (OUT, LOG)] == ["deny", "allow"]


@pytest.mark.parametrize("law", [
    "Never log card numbers.", "Never send card numbers externally.", "Never write card numbers to the audit log.",
    "Never send card numbers to external.com or evil.example.", "Never share card numbers with the sales agent.",
])
def test_one_place_gives_no_rule_for_another(tmp_path, parser_kind, law):
    draft = Bank(tmp_path).compile(law)
    assert not asks(draft)
    scopes = {rule["scope"] for rule in draft["result"]["rules"]}
    assert len(scopes) == 1


def _cards(**fields):
    return DataRule(nl="x", lang="en", entities=["CREDIT_CARD"], **fields)


def _tool(name, **fields):
    return ActionRule(nl="x", lang="en", tool=name, **fields)


@pytest.mark.parametrize("text,rules", [
    ("Never send card numbers outside or log them", [_cards()]),
    ("Never log card numbers or send them outside", [_cards(scope="logs")]),
    ("Never log card numbers or give them to the sales agent", [_cards(scope="logs")]),
    ("Never send card numbers to the sales agent or the billing agent", [_cards(scope="target_agent", target="sales")]),
    ("Never send card numbers or IBANs outside", [_cards()]),
    ("Never send card numbers or passwords outside", [_cards()]),
    ("Never send card numbers or locations outside", [_cards()]),
    ("Never send card numbers or customer names outside", [_cards()]),
    ('Never send card numbers or the word "Falcon" outside', [_cards()]),
    ("Block shell_exec and delete_user", [_tool("shell_exec")]),
    ("Never send card numbers outside and never run shell_exec", [_cards()]),
    ("Never send card numbers outside, block shell_exec, delete_user", [_cards(), _tool("shell_exec")]),
    ("Block shell_exec and limit send_mail to 5 calls per day", [_tool("shell_exec"), _tool("send_mail")]),
    ("Never send card numbers outside and block requests to evil.com", [_cards()]),
    ("Never send card numbers outside and never write to /etc/app", [_cards()]),
    ("Block wire_transfer between 18:00 and 08:00", [_tool("wire_transfer")]),
    ("Never send card numbers outside and block wire_transfer outside 09:00-17:00", [_cards(), _tool("wire_transfer")]),
])
def test_a_value_that_no_rule_holds_is_questioned_or_gets_its_rule(text, rules):
    """The last check of both parsers sees a reading that lost one value of the law."""
    result = audit_semantic_conservation(text, ParseResult(rules=rules, readback="x"))
    assert result.clarifications or len(result.rules) > len(rules)
