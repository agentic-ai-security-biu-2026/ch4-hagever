"""What a clause orders: a control ("block", "never", "needs approval"), or something else.

A tool name beside the word "block" is not a rule yet. "We used to block it", "there is no need to block it" and
"log every call" name a tool and order no control. Only a clause that states a control may become a rule.
"""
import itertools
import re

from parser import normalize as N
from parser.lexicon import LEXICON, alternatives

_WORDS = LEXICON["predicate_words"]
_I = re.IGNORECASE


_KNOWN_WORDS = ("BLOCK_ORDER", "BLOCK_STATE", "BLOCK_BARE", "BLOCK_ANY", "NEGATED", "NONE_AFTER", "CONTROL",
                "PERMIT", "ALL_TOOLS", "EXCEPT", "EXCEPTED", "START", "RECORD", "TOOL_FILLER", "PLAIN")


def words(key: str) -> str:
    """The word list `key` in all languages, as whole words. Hebrew and Arabic write "and" as the first letter."""
    return r"(?<!\w)[\u05d5\u0648\u0641]?(?:" + "|".join(_WORDS[key]) + r")(?!(?<=\w)\w)"


_FIRST = rf"(?:^|[,:;\u060c\u061b\u2013\u2014]|(?<=\s)-\s|{words('START')})\s*"
_LITERAL = re.compile(r"`[^`]*`|\"[^\"]*\"|\u201c[^\u201d]*\u201d|https?://\S+")
_ORDERS_BLOCK = re.compile(rf"{_FIRST}(?P<order>{words('BLOCK_ORDER')})|(?P<state>{words('BLOCK_STATE')})", _I)
_BLOCK_AT_EDGE = re.compile(rf"(?:^|\s){words('BLOCK_BARE')}[\s.!]*$|^\s*{words('BLOCK_BARE')}", _I)
_BLOCK, _NEGATED, _UNDONE, _CONTROL = (
    re.compile(words(key), _I) for key in ("BLOCK_ANY", "NEGATED", "UNDONE", "CONTROL"))
_EXCLUSIVE = re.compile(LEXICON["result_patterns_any_case"]["EXCLUSIVITY_CUE"], _I)
_BLOCK_NOTHING = re.compile(rf"{words('BLOCK_ANY')}\s+{words('NONE_AFTER')}", _I)
_SUBORDINATE = re.compile(rf"{words('SUBORDINATE')}[^,;:\u060c]*$", _I)
_RECORD = re.compile(rf"(?:{_FIRST}|{words('RECORD_LEAD')}\s+)(?P<verb>{words('RECORD')})", _I)
_PERMIT, _ALL_TOOLS, _NEED = (re.compile(words(key), _I) for key in ("PERMIT", "ALL_TOOLS", "NEED"))
_LITERAL_TEXT = re.compile(r"\"[^\"]*\"")
# A word with "_" is read once from its first letter to its end (possessive), so "x_x_x_..." takes linear time.
NAME = r"(?:`[A-Za-z][\w.-]*+`|(?<![A-Za-z_])[A-Za-z](?=\w*_\w)\w*+)"
_LINK = rf"\s*(?:,|\u060c|(?:,\s*)?(?<![^\W\d_])(?:{alternatives('account_words', 'LIST_JOIN')})(?![^\W\d_-]))\s*"
_LIST = rf"{NAME}(?:{_LINK}(?:{words('TOOL_FILLER')}\s+)*{NAME})*"
_EXCEPTED = re.compile(
    rf"{words('EXCEPT')}\s*(?:{words('TOOL_FILLER')}\s*)*-?(?P<after>{_LIST})"
    rf"|(?P<before>{_LIST})\s+{words('EXCEPTED')}", _I)
_CONTRAST = re.compile(
    rf"(?:(?P<instead>{words('INSTEAD')})|{words('CONTRAST')})\s*"
    rf"(?:{words('ARTICLE')}\s*)*-?{_LIST}", _I)
_LAST_IS_NOT = re.compile(  # "A is blocked but B is not"
    rf"(?<=\s){NAME}\s+(?:[^\s,;]+\s+){{0,2}}?(?:{words('PLAIN_NOT')}|{words('IS_NOT')})\s*[.!]*$", _I)
_EXCEPTED_RECEIVER = re.compile(
    rf"(?:{words('EXCEPT')}|{words('EXCEPT_RECEIVER')})[^,;!?`@.]{{0,40}}?"
    r"(?P<name>[\w.+-]+@[\w-]+(?:\.[\w-]+)+|`[^`]+`|(?<![\w.])(?:[a-z0-9-]+\.)+[a-z]{2,}(?!\w))", _I)
_BLOCK_FIRST = re.compile(rf"{_FIRST}{words('BLOCK_ORDER')}(?=.*\u25a1)", _I)
_AGENTS_NEXT = re.compile(r"\s+(?:agents?|bots?|assistants?)(?!\w)", _I)
_EXCEPTION = re.compile(rf"{words('EXCEPT')}|{words('EXCEPT_RECEIVER')}", _I)
_EXCEPTED_LAST = re.compile(rf"`?(?:\s+\w+)?,?\s+{words('EXCEPTED')}", _I)
_EXCEPTED_AGENT = re.compile(
    rf"(?:{words('EXCEPT')}|{words('EXCEPT_RECEIVER')})[^,;!?`@.]{{0,30}}?"
    rf"(?P<name>\w+\s+{words('AGENT_NOUN')}|{words('AGENT_NOUN')}\s+\w+|{words('AGENT_NOUN')})", _I)
_AGENT_EXCEPTED = re.compile(rf"(?P<name>\w+\s+{words('AGENT_NOUN')}),?\s+{words('EXCEPTED')}", _I)
_NO_NAME = re.compile(rf"(?:{words('NO_NAME')}[\s-]*)+", _I)
_AGENT_NOUN, _AGENT_PLURAL, _RECEIVER_NOUN, _TOWARD, _RECEIVER_SKIP, _ADJECTIVE, _RECEIVER_NOT, _INFINITIVE = (
    re.compile(words(key), _I) for key in (
        "AGENT_NOUN", "AGENT_PLURAL", "RECEIVER_NOUN", "TOWARD", "RECEIVER_SKIP", "RECEIVER_ADJECTIVE",
        "RECEIVER_NOT", "INFINITIVE"))
_PRONOUN, _TRANSFER, _TRANSFER_FILLER, _INFORM_FILLER, _WAY = (
    re.compile(words(key), _I) for key in ("PRONOUN", "TRANSFER", "TRANSFER_FILLER", "INFORM_FILLER", "WAY"))
_SAME = re.compile(rf"{words('SAME')}(?:\s+{words('SAME_FOR')})*", _I)
_TO_EVERYONE = re.compile(rf"{words('TOWARD')}\s+(?!(?:the|a|an)\s){words('NO_NAME')}(?!\.\w)", _I)
_NOR_TO = re.compile(
    rf"\W*(?:{words('RECEIVER_SKIP')}\s+)?(?:{words('ALSO')}\s+)?(?:{words('NEGATED')}|{words('NOR')})\s+"
    rf"(?:{words('ALSO')}\s+)?(?:{words('TOWARD')}|{words('RECEIVER_NOUN')})", _I)
_ROLE = re.compile(rf"[\u05d5\u05dc]?\u05d4?(?:\u0627\u0644|\u0644\u0644)?(?:{'|'.join(_WORDS['ROLE'])})", _I)
_EN_NOUN = re.compile(r"(?:agent|bot|assistant|team|department)s?", _I)
_QUOTES = "`\"'\u201c\u201d"
_TOKEN = re.compile(  # a path, "do not" + verb, "to-" before a name, a quoted name, a word, a sign
    r"[\w.]*/[\w./-]+|\u05d0\u05dc\s+\u05ea\w+|\u05dc-?(?=[`A-Za-z])|`[^`]*`|\"[^\"]*\"|\u201c[^\u201d]*\u201d"
    r"|\w+(?:-\w+)*|[^\w\s'\u2019]")
_KEEP_OUT, _STORE, _LOG_VERB, _HANDS_OUT, _TIME_OUTSIDE = (
    re.compile(words(key), _I) for key in ("KEEP_OUT", "STORE", "LOG_VERB", "HANDS_OUT", "TIME_OUTSIDE"))
_PLACES = (("all_outbound", re.compile(words("OUTSIDE") + r"(?!\.\w)", _I)),
           ("logs", re.compile("|".join([words("LOG_VERB"), *LEXICON["log_words"]]), _I)))
_LOG_ORDER = re.compile(rf"\s*(?:{words('START')}\s*)?{words('RECORD')}\s+(?!{words('PRONOUN')})", _I)
_ONLY_WORD = re.compile(r"(?<![^\W\d_])(?:" + alternatives("account_words", "ONLY_WORD") + r")(?!\w)", _I)
_PART_JOIN = re.compile(
    rf"[,;:\u060c]|(?<!\w)(?:{alternatives('account_words', 'LIST_JOIN')}|\u05d5(?=\u05d0\u05dc|\u05dc\u05d0))(?!\w)"
    rf"|(?={words('NOR')})|{words('BUT')}", _I)
_BUT_ORDER = re.compile(
    rf"{words('BUT')}(?=\s+(?:\w+\s+){{0,2}}?(?:{words('NEGATED')}|{words('PERMIT')}))", _I)
_REASON = re.compile(words("REASON"), _I)
_KNOWN = re.compile("|".join(words(key) for key in _KNOWN_WORDS), _I)
_NUMBER = re.compile(r"[\w.,]*\d[\w.,]*")
_PLAIN_NOT, _WITHOUT = (re.compile(words(key), _I) for key in ("PLAIN_NOT", "WITHOUT"))
_CONDITION = re.compile(rf"{words('WITHOUT')}|{words('UNTIL')}", _I)
_FINITE_BE = re.compile(rf"{words('FINITE_BE')}\s+(?:\S+\s+)?$", _I)
_DO_NOT = re.compile(rf"{words('PLAIN_NOT')}\s+(?:be\s+)?$", _I)
_KEEPS_BLOCK, _CONTROL_ORDER = (re.compile(words(key), _I) for key in ("KEEPS_BLOCK", "CONTROL_ORDER"))
_BLOCKED_AFTER = re.compile(rf"{words('BLOCK_STATE')}|{words('NEVER_AFTER')}", _I)  # "B is forbidden", "B never"
_PART = re.compile(r"[^,;:\u060c\u061b\u2013\u2014]+")


def without_names(text: str) -> str:
    """The clause with a mark for each letter of a tool name, quote or link: `block_user` is not the verb "block"."""
    return N.TOOL_ID.sub(_mark, _LITERAL.sub(_mark, text))


def _mark(match: re.Match[str]) -> str:
    return "\u25a1" * len(match[0])


def _takes_block_back(plain: str) -> re.Match[str] | None:
    """"never block", "no tool is blocked", "block neither A nor B". But "a tool not approved is blocked" is a block."""
    for part in _PART.finditer(plain):
        blocks = list(_BLOCK.finditer(part[0]))
        for negated in _NEGATED.finditer(part[0]) if blocks else ():
            block = next((b for b in blocks if b.start() >= negated.end()), None)
            if block is None:
                break
            is_state = _PLAIN_NOT.fullmatch(negated[0]) and _FINITE_BE.search(part[0], negated.end(), block.start())
            if not is_state and not _WITHOUT.fullmatch(negated[0]):
                return block
    return _BLOCK_NOTHING.search(plain)


def orders_block(plain: str) -> bool:
    """True for "block X" and "X is blocked", not for "blocking X", "to block X" or "if X is blocked"."""
    return bool(_BLOCK_AT_EDGE.search(plain)) or any(
        not _SUBORDINATE.search(plain[:match.start(match.lastgroup)]) for match in _ORDERS_BLOCK.finditer(plain))


def _has_condition(part: str, plain: str) -> bool:
    """True when a part lets some calls through: "without approval", "unless", "only", an hour or a limit."""
    is_timed = N.RANGE.search(part) or N.BUSINESS.search(part)
    words_found = (_CONDITION, _EXCEPTION, _ONLY_WORD, N.ESCALATE)
    return bool(is_timed) or any(pattern.search(plain) for pattern in words_found) or any(N.limits(part))


def forbids_sending(part: str) -> bool:
    """True for "never send our plans outside" and "do not leak API keys"."""
    return bool(_TRANSFER.search(part)) and (is_negated(part) or orders_block(part))


def hands_out(before: str) -> bool:
    """True when the words before a name say "send it to" or "with": the name is a receiver or a way, not a target."""
    return bool(_TRANSFER.search(before) or _WAY.search(before))


def orders_tool(part: str) -> bool:
    """True for "block A" and "A is forbidden", not for "never send them with A" or "no card numbers in A"."""
    tool = N.TOOL_ID.search(part)
    return bool(tool) and not (hands_out(part[:tool.start()]) or places(part) or refers_back(part))


def own_order(part: str, *, is_first: bool) -> str:
    """The order that a part of a law gives for the tool or data in it: "block", "control" or "".

    A control lets some calls through: after an approval or a scan, in certain hours, up to a limit, or by escalation.
    A later part must start with its order. In "block A and B unless a manager approves", B has no order of its own.
    """
    tool, plain = N.TOOL_ID.search(part), without_names(part)
    head, after = (plain[:tool.start()], plain[tool.end():].lstrip()) if tool else (plain, "")
    order = plain if is_first else head
    is_blocked_after = _BLOCKED_AFTER.match(after) and not _SUBORDINATE.search(head)
    if orders_block(order) or (_NEGATED.search(order) and not _DO_NOT.search(order)) or is_blocked_after:
        return "control" if _has_condition(part, plain) or _CONTROL_ORDER.search(after) else "block"
    has_control = tool and (_CONTROL_ORDER.search(head) or N.ESCALATE.search(head) or _CONTROL_ORDER.match(after))
    return "control" if has_control else ""


def record_order(text: str) -> str:
    """The verb of an order to record, report or watch ("log every call"), else an empty string."""
    plain = without_names(text)
    match = _RECORD.search(plain)
    if match is None or _DO_NOT.search(plain[:match.start("verb")]):
        return ""
    return match["verb"]


def excepted_tools(text: str) -> tuple[list[str], str] | None:
    """(tools, "blocked" or "kept" or "unclear") for "all tools except A and B", in any word order, else None.

    A permission for all tools with an exception blocks the exception. A control on all tools with an exception
    keeps the exception.
    """
    everything = _ALL_TOOLS.search(_LITERAL_TEXT.sub(N._blank_match, text))
    match = next((m for m in _EXCEPTED.finditer(text)), None)
    if not (everything and match):
        return None
    tools = sorted({N.tool_name(name) for name in re.findall(NAME, match["before"] or match["after"])})
    rest = without_names(text[:match.start()] + " , " + text[match.end():])
    negated = _NEGATED.search(rest)
    if negated and _NEED.search(rest) and not orders_block(rest):
        role = "unclear"  # "no tool except A needs approval" frees the others and orders a control for A
    elif orders_block(rest) or negated or _CONTROL.search(rest):
        role = "kept"
    else:
        role = "blocked" if _PERMIT.search(rest) else "unclear"
    has_more = N.TOOL_ID.search(text[:match.start()]) or N.TOOL_ID.search(text[match.end():])
    return tools, "unclear" if has_more else role


def _contrast(text: str) -> re.Match[str] | None:
    """"not B" is a contrast after a tool or a block verb ("block A, not B"), and a plain negation elsewhere."""
    for match in _CONTRAST.finditer(text):
        head = text[:match.start()]
        if match["instead"] or N.TOOL_ID.search(head) or orders_block(without_names(head)):
            return match
    last = _LAST_IS_NOT.search(text)
    return last if last and orders_block(without_names(text[:last.start()])) else None


def without_contrast(text: str) -> str:
    """"Block A, not B" without ", not B": the law blocks A and says nothing about B. Any other contrast stays."""
    match = _contrast(text)
    if match is None or text[match.end():].strip(" .!\u3002"):
        return text
    kept = text[:match.start()].rstrip(" ,\u060c\u2013\u2014-")
    head = without_names(kept)
    is_control = orders_block(head) or _CONTROL.search(head) or any(N.limits(kept))
    return kept + "." if is_control and not _NEGATED.search(head) else text


def contrast(text: str) -> str:
    """The first "not B" or "rather than B" with a tool name B, else an empty string."""
    match = _contrast(text)
    return match[0].strip(" ,") if match else ""


def excepted_receivers(text: str) -> list[str]:
    """Addresses, hosts and named agents that an exception spares: "to anyone but alice@bank.example"."""
    shapes = (_EXCEPTED_RECEIVER, _EXCEPTED_AGENT, _AGENT_EXCEPTED)
    return [match["name"].strip("`.") for shape in shapes for match in shape.finditer(text)]


def is_spared(name: str, text: str) -> bool:
    """True when an exception stands before `name` ("nobody except the sales agent") or right after its noun."""
    at = text.lower().find(name.lower())
    if at < 0:
        return False
    before = _BUT_ORDER.sub(N._blank_match, text)[:at]  # "but never send them to X" spares nobody
    return bool(_EXCEPTION.search(before) or _EXCEPTED_LAST.match(text, at + len(name)))


def is_no_name(target: str, text: str) -> bool:
    """True when `target` is a word such as "any", "other" or "external", so the law means more than one agent."""
    word = target.strip()
    is_verb = _INFINITIVE.fullmatch(word) and not _ROLE.fullmatch(word)  # "forbidden for the agent to call X"
    return f"`{target}`" not in text and bool(_NO_NAME.fullmatch(word) or is_verb)


def _is_name(word: str, text: str) -> bool:
    """A name has quotes, a digit, "_" or "-", or is a host. Any other name must be a known role such as "sales"."""
    is_marked = re.search(rf"[`\"'\u201c]{re.escape(word)}[`\"'\u201d]", text) or re.search(r"\w[\d_-]|\d|\w\.\w", word)
    return bool(is_marked or _ROLE.fullmatch(word))


def _receiver_words(tokens: list[str], at: int, step: int) -> tuple[list[int], bool]:
    """(places of the content words beside `at`, True when a word such as "to" or "with" starts the phrase)."""
    found: list[int] = []
    for place in range(at + step, max(at - 9, -1) if step < 0 else min(at + 9, len(tokens)), step):
        token = tokens[place]
        word = token.strip(_QUOTES)
        if step < 0 and (_TOWARD.fullmatch(token) or _RECEIVER_NOUN.fullmatch(token)):
            return found, True
        if token == word and (_RECEIVER_SKIP.fullmatch(word) or _AGENT_NOUN.fullmatch(word)):
            continue
        is_not = step > 0 and not found and _RECEIVER_NOT.fullmatch(word)  # "an agent not authorized"
        is_content = is_not or token != word or _ROLE.fullmatch(word) or _NO_NAME.fullmatch(word)
        ends = _KNOWN.fullmatch(word) or not re.match(r"\w", word) or step > 0 and _INFINITIVE.fullmatch(word)
        if not is_content and ends:
            break
        found.append(place)
    return found, False


def _receiver_phrases(tokens: list[str], names: list[str]) -> list[tuple[int, list[int]]]:
    """(place of the agent noun or of a name in `names`, places of the words beside it) for each receiver."""
    phrases = []
    for at, token in enumerate(tokens):
        is_noun = _AGENT_NOUN.fullmatch(token)
        if not is_noun and token.strip(_QUOTES).lower() not in names:
            continue
        if _RECEIVER_NOUN.fullmatch(token):  # the noun itself says "to"
            found = [at - 1] if at and _ADJECTIVE.fullmatch(tokens[at - 1]) else []
        else:
            found, is_receiver = _receiver_words(tokens, at, -1)
            found.reverse()
            if not is_receiver:
                continue
        if is_noun and not (_EN_NOUN.fullmatch(token) and (found or _AGENT_PLURAL.fullmatch(token))):
            found += _receiver_words(tokens, at, 1)[0]
        phrases.append((at, found))
    return phrases


def unclear_receiver(targets: list[str], text: str) -> str:
    """The receiver words that do not name one agent each ("our supplier agent"), else an empty string.

    No list of words that are no name can be complete, so a receiver has to prove that it is one. A describing word
    beside a name, one name before a plural, and a name that no target holds are unclear too.
    """
    held = " ".join(targets).lower()
    for target in targets:
        if not all(_is_name(word, text) for word in ([target] if f"`{target}`" in text else target.split())):
            return target
    tokens = _TOKEN.findall(text)
    for at, places in _receiver_phrases(tokens, held.split()):
        found = [tokens[place].strip(_QUOTES) for place in places]
        names = [word for word in found if not _NO_NAME.fullmatch(word)]
        unnamed = [word for word in names if not _is_name(word, text)]
        dropped = [word for word in names if held and word.lower() not in held]
        is_plural = _AGENT_PLURAL.fullmatch(tokens[at])
        group = is_plural and len(names) == 1 and f"`{names[0]}`" not in text  # "sales agents", not "A or B agents"
        if names and (unnamed or dropped or group or len(names) < len(found)):
            return " ".join(found)
    return ""


def _receiver_places(text: str) -> tuple[list[re.Match[str]], set[int]]:
    """The tokens of `text` and the places of the words that name a receiver, with or without an agent noun."""
    matches = list(_TOKEN.finditer(text))
    tokens = [match[0] for match in matches]
    marked = [token for token, after in itertools.zip_longest(tokens, tokens[1:], fillvalue="")
              if token.strip(_QUOTES) != token or _ROLE.fullmatch(token) and not _PLACES[1][1].fullmatch(after)]
    places: set[int] = set()
    for at, found in _receiver_phrases(tokens, [name.strip(_QUOTES).lower() for name in marked]):
        places |= {*found, *([] if _AGENT_NOUN.fullmatch(tokens[at]) else [at])}
    return matches, {place for place in places if not _NO_NAME.fullmatch(tokens[place])}


def receivers(text: str) -> list[str]:
    """The names of the receivers in a clause. Role words side by side are one name ("customer support")."""
    matches, places = _receiver_places(text)
    names: list[str] = []
    last = None
    for place in sorted(places):
        word = matches[place][0]
        if last == place - 1 and word.strip(_QUOTES) == word:
            names[-1] += " " + word
        else:
            names.append(word.strip(_QUOTES))
        last = place
    return list(dict.fromkeys(names))


def is_informed(name: str, text: str) -> bool:
    """True when `name` receives the escalation, not the data: "escalate at once to the security team".

    Any other word between the order and the name ("escalate sending them to X") makes `name` a receiver of the data.
    """
    at = text.lower().find(name.lower())
    orders = [match for match in N.ESCALATE.finditer(text) if match.end() <= at]
    between = text[orders[-1].end():at] if orders else "none"
    for shape in (_INFORM_FILLER, _PRONOUN, _TOWARD, _RECEIVER_NOUN, _AGENT_NOUN, _RECEIVER_SKIP):
        between = shape.sub(N._blank_match, between)
    return not re.search(r"\w{2}", between)


def without_receivers(text: str) -> str:
    """The text with blanks for the words before or after an agent noun: "the billing agent" is no financial tool."""
    tokens = _TOKEN.findall(text)
    if not any(_AGENT_NOUN.fullmatch(token) for token in tokens):
        return text
    matches = list(_TOKEN.finditer(text))
    for _, places in _receiver_phrases(tokens, []):
        for place in places:
            text = text[:matches[place].start()] + " " * len(matches[place][0]) + text[matches[place].end():]
    return text


def refers_back(text: str) -> str:
    """"same" for "the same for X" or "nor to X", "pronoun" for "do not send them to X", else an empty string."""
    if _SAME.search(text) or _NOR_TO.match(text):
        return "same"
    is_order = _NEGATED.search(text) or _KEEP_OUT.search(text) or orders_block(without_names(text))
    return "pronoun" if is_order and _PRONOUN.search(text) else ""


def _order_of_part(part: str, before: str, escalates: bool) -> str:
    """The order that one part of a clause gives, or `before`, the order of the part before it, when it gives none."""
    is_log_order = _LOG_ORDER.match(part) and not _PRONOUN.search(part)
    if escalates and N.ESCALATE.search(part):
        return "escalated"
    if _NEGATED.search(part) or orders_block(part):
        return "forbidden"
    return "allowed" if _PERMIT.search(part) or is_log_order else before


def _places_of_part(part: str, has_log_order: bool) -> list[str]:
    """The scopes that one part names. "Anyone" without a name means outside, and so does "hand out" beside a log."""
    named = [scope for scope, shape in _PLACES if shape.search(part)]
    is_open = not named and "\u25a1" not in part and not receivers(part)
    if is_open and (names_everyone(part) or _HANDS_OUT.search(part) and has_log_order):
        return ["all_outbound"]
    return named


def places(text: str, *, escalates: bool = False) -> dict[str, str]:
    """{scope: "forbidden", "escalated", "allowed" or "unclear"} for "outside" and "the logs" in a clause about data.

    `escalates` is True for a clause that sends calls to a human. Only such a clause has an "escalated" place.

    Each part of the clause is read alone, because one clause can allow one place and forbid the other: "you may log
    them, but never send them outside". A part without its own order continues the part before it.
    """
    plain = _KEEP_OUT.sub(" never in ", _TIME_OUTSIDE.sub(N._blank_match, without_names(text)))
    # A second order beside the log order: "send" keeps its own place
    has_log_order = bool(_LOG_VERB.search(plain) or _KEEP_OUT.search(text))
    found: dict[str, str] = {}
    order = "forbidden" if _NEGATED.search(plain) or orders_block(plain) else "unclear"
    order = "escalated" if escalates else order
    starts = [0, *(match.end() for match in _PART_JOIN.finditer(plain))]
    for start, end in zip(starts, [*starts[1:], len(plain)], strict=True):
        part = plain[start:end]
        order = _order_of_part(part, order, escalates)
        for scope in _places_of_part(part, has_log_order):
            is_limit = _ONLY_WORD.search(plain) or _EXCEPTION.search(_BUT_ORDER.sub(N._blank_match, plain)[:end])
            state = "unclear" if is_limit else order
            found[scope] = state if found.get(scope, state) == state else "unclear"
    return found


def is_negated(text: str) -> bool:
    return bool(_NEGATED.search(text))


def names_everyone(text: str) -> bool:
    """True for "to anyone" and "with other agents": no exact name is missing there."""
    return bool(_TO_EVERYONE.search(text)) and not _EXCEPTION.search(text) and not receivers(text)


def without_reference(text: str) -> str:
    """"The same goes for X" as "to X", so that X reads as a receiver."""
    return _SAME.sub(" to ", text)


def unread_words(text: str) -> str:
    """The words of a clause that refers back which are no receiver, pronoun, transfer verb or function word."""
    matches, places = _receiver_places(text)
    for place in places:
        text = text[:matches[place].start()] + " " * len(matches[place][0]) + text[matches[place].end():]
    places_and_verbs = (_KEEP_OUT, _PLACES[0][1], _PLACES[1][1], _LOG_VERB, _STORE)
    others = (_SAME, _PRONOUN, _TRANSFER, _TRANSFER_FILLER, _TOWARD, _AGENT_NOUN, _NO_NAME, _KNOWN, _RECEIVER_SKIP)
    for shape in (*places_and_verbs, *others):
        text = shape.sub(N._blank_match, text)
    return " ".join(re.findall(r"[^\W_]{2,}", text))


def unexplained(text: str, held: str) -> str:
    """The words of a clause that are no name, control or function word, up to a reason ("because ...").

    `held` has the names that the rule fields hold. What is left narrows the law and is in no rule. Only words after
    a block verb or a tool name count, and words right before "agents": elsewhere a new verb is no condition.
    """
    plain = _REASON.split(without_names(text), maxsplit=1)[0]
    order = _BLOCK_FIRST.search(plain)
    start = order.end() if order else plain.find("\u25a1")
    names = set(re.split(r"[\W_]+", held))
    blanked = _NUMBER.sub(N._blank_match, _KNOWN.sub(N._blank_match, plain))
    left = [word[0] for word in re.finditer(r"[^\W\d_]{2,}", blanked)
            if word[0].lower() not in names and (word.start() >= start or _AGENTS_NEXT.match(plain, word.end()))]
    return " ".join(left)


def missing_control(text: str) -> tuple[str, str] | None:
    """(question key, words) when the clause orders no control that a rule can hold, else None."""
    plain = without_names(text)
    if _KEEPS_BLOCK.search(plain):
        return None
    undone = _UNDONE.search(plain) or _takes_block_back(plain)
    if undone or plain.rstrip().endswith(("?", "\u061f")):
        return "undone", undone[0].strip() if undone else text.strip()
    exception = excepted_tools(text)
    if exception and exception[1] == "blocked":
        return None
    controls = (_CONTROL, _NEGATED, _EXCLUSIVE)
    if orders_block(plain) or any(control.search(plain) for control in controls) or any(N.limits(text)):
        return None
    block, record = _BLOCK.search(plain), record_order(text)
    if block:
        return "undone", block[0]
    return ("record", record) if record else ("no_control", text.strip()[:120])
