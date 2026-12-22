"""The accounting gate: what a clause names must be held by a rule field, or the administrator gets a question.

It covers quantities, periods, comparisons, hosts, tool identifiers, words like "only", groups of people,
conditions and call order.
It never changes a rule. A clause that negates its own prohibition ("don't stop agents from ...") is a loosening.
"""
import re

from parser import normalize as N
from parser.lexicon import LEXICON
from parser.mentions import _REQ_CUES, _SECRET_ASSET_RE, _host_name
from parser.predicate import NAME as _NAME
from parser.predicate import (
    contrast,
    excepted_receivers,
    excepted_tools,
    forbids_sending,
    hands_out,
    own_order,
    places,
    receivers,
    record_order,
    unexplained,
    without_receivers,
    words,
)
from parser.quantity import Quantity, with_comparison

_WORDS = LEXICON["account_words"]
_ASK: dict[str, str] = LEXICON["account_questions"]["QUESTIONS"]
_I = re.IGNORECASE


def _any(words) -> str:
    return r"(?<![^\W\d_])(?:" + "|".join(words) + r")(?!\w)"


_EXCLUSIVE, _COMPARISON = (re.compile(_any(_WORDS[key]), _I) for key in ("EXCLUSIVE", "COMPARISON"))
_OPPOSITE = re.compile(r"(?<![^\W\d_])(?:" + "|".join(_WORDS["OPPOSITE"]) + ")", _I)
_SAFE_STOP = re.compile(LEXICON["account_patterns"]["SAFE_STOP"], _I)
_ASIDES = [(key.lower(), re.compile(_any(_WORDS[key]), _I)) for key in ("GROUP", "SEQUENCE", "CONDITION")]
_ORDER_WORD = re.compile("|".join(map(words, ("NEGATED", "BLOCK_ORDER", "BLOCK_STATE", "CONTROL_ORDER"))), _I)
_PART_START = re.compile(rf"[,;:\u060c]|{_any(_WORDS['LIST_JOIN'])}", _I)
_LISTED = re.compile(r"`[^`]*`|[\w-]+(?:\.[\w-]+)+")
_QUOTED = re.compile(r"[\"\u201c\u201e\u00ab]([^\"\u201c-\u201e\u00ab\u00bb]+)[\"\u201c\u201d\u00bb]")
_ONLY, _PROHIBITED = (re.compile(_any(_WORDS[key]), _I) for key in ("ONLY_WORD", "PROHIBITED"))
_ORDER = re.compile(_any(_WORDS["ORDER"]), _I)
_CONTENT = re.compile(
    rf"{words('CONTENT_LINK')}\s+(?:[^\s.,;!?]+\s+){{0,4}}?{words('CONTENT_VERB')}\s+(?P<object>[^,;!?]+)", _I)
_FIELD, _CONTENT_PART, _APPROVAL, _FOR_AGENT = (
    re.compile(words(key), _I) for key in ("CONTENT_FIELD", "CONTENT_PART", "APPROVAL", "FOR_AGENT"))
_OUTWARD, _SITUATION, _CONTROL, _WITHOUT = (
    re.compile(words(key), _I) for key in ("OUTWARD", "SITUATION", "CONTROL", "WITHOUT"))
_STEP_UP = dict(_REQ_CUES)["step_up_auth"]
_SESSION_END = re.compile(f"{dict(_REQ_CUES)['session_revoke'].pattern}|{words('SESSION_END')}", _I)
_ADDRESS = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# Arabic and Hebrew write "with" as a part of the name that follows.
_FILLER = rf"(?:\s*{_any(_WORDS['ALLOWLIST_FILLER'])})*\s*(?:\u0628|\u05d1-?)?\s*"
_NAMES = rf"(?P<names>{_NAME}(?:\s*,?\s*(?:{_any(_WORDS['LIST_JOIN'])}|,|,?\s*ו-?|،)\s*(?:the\s+)?{_NAME})*+)"
_AFTER = rf"(?:\s*{_any(_WORDS['ALLOWLIST_AFTER'])})*\s*[.!]*\s*$"
_ALLOWLIST = re.compile(rf"{_any(_WORDS['ALLOWLIST_BEFORE'])}{_FILLER}{_NAMES}{_AFTER}", _I)
_ALLOWLIST_LAST_WORD = re.compile(rf"{_NAMES}\s*(?:{_any(['only', 'בלבד', 'فقط'])})\s*[.!]*\s*$", _I)
_INVOKES = re.compile(_any(_WORDS["INVOKES"]), _I)
_NOT_ONLY = re.compile(r"(?:not|לא|не|nicht|pas|no|ليس)\s*$", _I)


def question(kind: str, text: str) -> str:
    return _ASK[kind].format(text=text)


def is_opposite(text: str) -> bool:
    """True for a clause that takes a prohibition back: "it is false that X is forbidden", "never block agents"."""
    return bool(_OPPOSITE.search(_SAFE_STOP.sub(" ", text)))


def allowed_tools(text: str) -> list[str]:
    """The tools of "agents may only call A and B", else []. Any further condition in the clause gives []."""
    exception = excepted_tools(text)
    if exception:
        return exception[0] if exception[1] == "kept" else []
    match = _ALLOWLIST.search(text) or _ALLOWLIST_LAST_WORD.search(text)
    if match is None or N.TOOL_ID.search(text[:match.start()]) or _NOT_ONLY.search(text[:match.start()]):
        return []
    names = re.findall(_NAME, match["names"])
    if not all("_" in name for name in names) and not _INVOKES.search(text):
        return []  # "send it only to `billing`" names a receiver, not a tool
    return sorted({N.tool_name(name) for name in names})


def _held_words(rules: list) -> str:
    """Every name that some rule field holds, as one lower-case text."""
    held: list[str] = []
    for rule in rules:
        held += [rule.target or "", *rule.categories]
        if rule.type == "data":
            held += [rule.custom_value or "", *rule.entities]
        else:
            held += [rule.tool or "", *rule.except_tools, *rule.denied_hosts, *rule.host_allowlist, *rule.path_prefixes]
    return " ".join(held).lower()


def _quantity_held(q: Quantity, rules: list, words: str) -> bool:
    actions = [rule for rule in rules if rule.type == "action"]
    budgets = [rule.budget for rule in actions if rule.budget]
    if q.kind == "duration":
        implied = not q.exact and " " not in q.text.strip()  # "hour" without a number
        return implied or q.value is None or any(rule.within_s == int(q.value) for rule in actions)
    if q.kind == "period":
        return any(budget.window == q.unit for budget in budgets)
    if q.kind == "number" and (not q.text[0].isdigit() or q.text.lower() in words):
        return True
    return any(q.value in (budget.max_amount, budget.max_calls) for budget in budgets)


def _unheld_limits(limits: list[dict], rules: list) -> list[str]:
    """Each limit needs one budget with both its number and its window."""
    budgets = [rule.budget for rule in rules if rule.type == "action" and rule.budget]
    missing = []
    for limit in limits:
        for field in ("max_amount", "max_calls"):
            if field in limit and not any(getattr(budget, field) == limit[field] and budget.window == limit["window"]
                                          for budget in budgets):
                unit = "calls" if field == "max_calls" else limit["currency"] or ""
                missing.append(question("quantity", f"{limit[field]:.12g} {unit} per {limit['window']}"))
    return missing


def _unheld_quantities(text: str, plain: str, rules: list, words: str) -> list[str]:
    limits, limit_questions = N.limits(text)
    questions, found = limit_questions + _unheld_limits(limits, rules), N.quantities(plain)
    asked = " ".join(questions)
    found = [q for q in found if q.kind != "period" or not asked]  # the question about the limit covers its period
    for q in found:
        if " ".join(q.text.split()) not in asked and not _quantity_held(q, rules, words):
            questions.append(question("period" if q.kind == "period" else "quantity", with_comparison(plain, q)))
    for match in _COMPARISON.finditer(plain):
        if not any(match.end() <= q.start <= match.end() + 3 for q in found):
            questions.append(question("comparison", match[0].strip()))
    return questions


def _unheld_content(text: str, rules: list, entities_in) -> list[str]:
    """Conditions on the words of a message ("when the subject mentions X"). A data rule can hold only the words X."""
    match, field = _CONTENT.search(text), _FIELD.search(text)
    if field is None and any(rule.type == "action" for rule in rules):
        field = _CONTENT_PART.search(text)
    if field:
        return [question("content", (match or field)[0].strip())]
    if match is None:
        return []
    found = entities_in(match["object"])
    held = all(
        rule.type == "data" and (rule.custom_value or "").lower() in match["object"].lower()
        and set(rule.entities) <= {*found, "OTHER"} for rule in rules)
    return [] if held and not N.TOOL_ID.search(text) else [question("content", match[0].strip())]


def _holds_exception(tools: list[str], role: str, rules: list) -> bool:
    """"all tools except A": either every rule spares exactly A, or the rules block exactly A."""
    if any(rule.type != "action" for rule in rules):
        return False
    if role == "kept":
        return all(sorted(rule.except_tools) == tools for rule in rules)
    return role == "blocked" and sorted(rule.tool or "" for rule in rules) == tools


def _unheld_receivers(text: str, rules: list, names_exception: bool) -> list[str]:
    """An exception for a receiver needs a host allowlist with exactly that host. A target is the opposite."""
    held = {host for rule in rules if rule.type == "action" for host in rule.host_allowlist}
    kept = {tool for rule in rules if rule.type == "action" for tool in rule.except_tools}
    blocked = {rule.tool for rule in rules if rule.type == "action"} if names_exception else set()
    return [question("receiver", name) for name in excepted_receivers(text)
            if name not in held and N.tool_name(name) not in kept | blocked]


def _unheld_places(text: str, rules: list) -> list[str]:
    """Each place that a data law forbids needs a data rule for it. A rule for "outside" does not cover the logs."""
    held = {rule.scope for rule in rules if rule.type == "data"}
    if not held or "n/a" in held:
        return []
    named = places(text, escalates=any(rule.verdict == "escalate" for rule in rules if rule.type == "data"))
    return [question("place", scope.replace("all_outbound", "outside")) for scope, state in named.items()
            if state in ("forbidden", "escalated") and scope not in held]


def _unheld_data_orders(plain: str, rules: list) -> list[str]:
    """"Never send our plans outside" beside an order for a tool, when every rule is about the tool."""
    if any(rule.type == "data" for rule in rules) or not N.TOOL_ID.search(plain):
        return []
    parts = []
    for part in _PART_START.split(plain):  # beside a tool, "A must run and never send B" has two orders in one part
        cuts = [match.start() for match in _ORDER_WORD.finditer(part)] if N.TOOL_ID.search(part) else []
        starts = sorted({0, *cuts})
        parts += [part[start:end] for start, end in zip(starts, [*starts[1:], len(part)], strict=True)]
    return [question("data", part.strip(" .\u060c")) for part in parts
            if forbids_sending(part) and not N.TOOL_ID.search(part)]


def _unheld_quotes(text: str, held: str) -> list[str]:
    """Each quoted phrase that no rule holds: `never send the code word "Blue Falcon"` protects that phrase."""
    phrases = [phrase.strip(" .,\u00a0") for phrase in _QUOTED.findall(text)]
    known = {*receivers(text), text.strip(" .\"\u201c\u201d")}  # quotes around the whole law name nothing
    return [phrase for phrase in phrases
            if phrase.lower() not in held and N.tool_name(phrase) not in held and phrase not in known]


def _unheld_data(text: str, plain: str, rules: list, held: str, entities_in) -> list[str]:
    """Each quoted phrase, and in a data law each kind of data and each secret, when no rule holds it."""
    quoted = _unheld_quotes(text, held)
    if not any(rule.type == "data" for rule in rules):
        return [question("data", phrase) for phrase in quoted]
    kinds = [kind for kind in entities_in(without_receivers(plain)) if kind in ("PERSON", "LOCATION")]
    named = [kind for kind in kinds if kind.lower() not in held and "pii" not in held and kind not in entities_in(held)]
    named += [match[0] for match in _SECRET_ASSET_RE.finditer(plain) if match[0].lower().rstrip("s") not in held]
    return [question("data", name) for name in named + quoted]


def _has_own_order(plain: str, start: int) -> bool:
    """True when the name at `start` follows an order of its own, and not "send it to" or "with" the name.

    Only the words after the last order count: in "never send it outside and never run B", B follows "run".
    """
    begin = max((match.end() for match in _PART_START.finditer(plain, 0, start)), default=0)
    if not plain[begin:start].strip(" `") and own_order(plain[begin:], is_first=False):
        return True  # "..., B is forbidden"
    parts = [_LISTED.sub(" ", part) for part in _PART_START.split(plain[:start])]
    part = next((part for part in reversed(parts) if part.strip()), "")  # "block A, B": B has the order of A
    return not hands_out(_ORDER_WORD.split(part)[-1])


def _without_quantities(text: str) -> str:
    for q in N.quantities(text):
        text = text[:q.start] + " " * (q.end - q.start) + text[q.end:]
    return text


def _unexplained(plain: str, rules: list, held: str) -> list[str]:
    """Words that narrow the law ("in production", "every second call") and that no rule holds.

    Only a plain block or limit of a named tool is checked: a control such as "unless approved" brings its own words.
    """
    is_plain = all(
        rule.type == "action" and rule.tool and rule.verdict == "deny" and rule.require == "none"
        and not (rule.allowed_hours or rule.path_prefixes or rule.host_allowlist or rule.denied_hosts
                 or rule.target) for rule in rules)
    if any(rule.scope != "n/a" for rule in rules):
        plain = _OUTWARD.sub(" ", plain)
    left = unexplained(plain, held) if is_plain and N.TOOL_ID.search(plain) else ""
    return [question("unexplained", left)] if left else []


def _shared_limits(rules: list) -> bool:
    """One tool with two amounts for the same period: "A and B to 10 and 20 calls" gave both limits to both tools."""
    seen: dict[tuple, float] = {}
    for rule in rules:
        budget = rule.budget if rule.type == "action" else None
        for field in ("max_calls", "max_amount") if budget else ():
            value = getattr(budget, field)
            key = (rule.tool, budget.window, field, budget.currency)
            if value is not None and seen.setdefault(key, value) != value:
                return True
    return False


def _holds_exclusivity(rule) -> bool:
    if rule.allowed_hours is not None:
        return True
    return rule.type == "action" and bool(
        rule.except_tools or rule.host_allowlist or rule.path_prefixes or rule.budget or rule.require != "none")


def _unheld_context(text: str, plain: str, rules: list, held: str) -> list[str]:
    """What stands around the order: a spared tool or receiver, a condition, an address, a contrast, a record."""
    questions, exception = [], excepted_tools(text)
    if exception and not _holds_exception(*exception, rules):
        questions.append(question("exception", text.strip()))
    questions += _unheld_receivers(text, rules, bool(exception))
    if any(rule.type == "data" or rule.require == "none" for rule in rules):  # a review names the place it guards
        questions += [question("condition", match[0].strip()) for match in _SITUATION.finditer(plain)]
    questions += [question("address", match[0]) for match in _ADDRESS.finditer(text) if match[0].lower() not in held]
    if any(rule.type == "action" for rule in rules):
        named = (("contrast", contrast(text)), ("record", record_order(text)))
        questions += [question(kind, found) for kind, found in named if found]
    return questions


def _unheld_only(text: str, plain: str, rules: list) -> list[str]:
    """The word "only", when no rule limits anything or when it can turn the hours of a rule around."""
    questions, only = [], _EXCLUSIVE.search(plain)
    if only and not excepted_tools(text) and not any(_holds_exclusivity(rule) for rule in rules):
        questions.append(question("exclusive", only[0].strip()))
    only, prohibited = _ONLY.search(plain), _PROHIBITED.search(plain)
    if only and prohibited and any(rule.allowed_hours for rule in rules):
        questions.append(question("window", f"{prohibited[0].strip()} ... {only[0].strip()}"))
    return questions


def _unheld_names(text: str, plain: str, rules: list, hosts: list[str], held: str) -> list[str]:
    """Each tool and host that no rule holds."""
    questions = []
    blocks_all_receivers = any(r.type == "data" and r.scope == "all_outbound" and r.verdict == "deny" for r in rules)
    if blocks_all_receivers:
        hosts = [host for host in hosts if host in text and _has_own_order(text, text.index(host))]
    for match in N.TOOL_ID.finditer(plain):
        name = match[0].strip("`").strip()
        if blocks_all_receivers and not _has_own_order(plain, match.start()):
            continue  # "send no card numbers with send_mail": the rule for every receiver covers this way too
        if name and N.tool_name(name) not in held and name.lower() not in held:
            questions.append(question("tool", name))
    return questions + [question("host", host) for host in hosts if _host_name(host) not in held]


def _unmatched_controls(text: str, plain: str, actions: list) -> list[str]:
    """A limit or a control that the clause and the action rules do not agree on."""
    questions = [question("which_limit", text.strip())] if _shared_limits(actions) else []
    if any(rule.verdict == "deny" and rule.require == "none" and not rule.budget for rule in actions):
        asks_approval = _APPROVAL.search(plain)
        questions += [question("approval", asks_approval[0].strip())] if asks_approval else []
    approvals = [rule.require for rule in actions if rule.require in ("human_approval", "approval_flag")]
    if approvals and not any(cue.search(text) for cue in (N.HANDOFF, _CONTROL, _WITHOUT)):
        questions.append(question("requirement", approvals[0].replace("_", " ")))  # the model saw one that is not there
    if any(rule.require == "step_up_auth" for rule in actions) and not _STEP_UP.search(text):
        questions.append(question("requirement", "step-up authentication"))  # "if the session is older than 5 minutes"
    if any(rule.require == "session_revoke" for rule in actions) and not _SESSION_END.search(text):
        questions.append(question("requirement", "the end of the session"))  # "if the last login is older than ..."
    return questions


def _unheld_asides(plain: str, actions: list) -> list[str]:
    """A group of agents, a sequence, a condition or a call order beside the action rules."""
    if not actions:
        return []
    questions, agent = [], _FOR_AGENT.search(plain)
    if agent and not any(rule.target and rule.target.lower() in agent[0].lower() for rule in actions):
        questions.append(question("group", agent[0].strip()))
    asides = [(key, pattern.search(plain)) for key, pattern in _ASIDES]
    if any(rule.verdict == "deny" and rule.require == "none" for rule in actions):
        asides.append(("order", _ORDER.search(plain)))  # with a control, "before calling X" names the guarded tool
    return questions + [question(key, match[0].strip()) for key, match in asides if match]


def account(text: str, rules: list, hosts: list[str], covered: list[re.Pattern[str]],
            entities_in) -> list[str]:
    """Questions for everything the clause names and no rule holds. `covered` finds words other checks handle."""
    held, plain = _held_words(rules), text
    for pattern in covered:
        plain = pattern.sub(N._blank_match, plain)
    actions = [rule for rule in rules if rule.type == "action"]
    questions = [
        *_unheld_quantities(text, plain, rules, held),
        *_unheld_content(text, rules, entities_in),
        *_unheld_context(text, plain, rules, held),
        *_unheld_only(text, plain, rules),
        *_unheld_places(text, rules),
        *_unheld_data_orders(plain, rules),
        *_unheld_data(text, plain, rules, held, entities_in),
        *_unheld_names(text, plain, rules, hosts, held),
        *_unmatched_controls(text, plain, actions),
        *_unheld_asides(plain, actions),
    ]
    return list(dict.fromkeys(questions or _unexplained(_without_quantities(plain), rules, held)))
