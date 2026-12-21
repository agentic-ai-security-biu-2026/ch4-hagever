"""What a clause orders: a control ("block", "never", "needs approval"), or something else.

A tool name beside the word "block" is not a rule yet. "We used to block it", "there is no need to block it" and
"log every call" name a tool and order no control. Only a clause that states a control may become a rule.
"""
import re

from parser import normalize as N
from parser.lang_router import _LEX

_P = _LEX["PREDICATE"]
_I = re.IGNORECASE


def words(key: str) -> str:
    """The word list `key` in all languages, as whole words. Hebrew and Arabic write "and" as the first letter."""
    return r"(?<!\w)[\u05d5\u0648\u0641]?(?:" + "|".join(_P[key]) + r")(?!(?<=\w)\w)"


_FIRST = rf"(?:^|[,:;\u060c\u061b\u2013\u2014]|(?<=\s)-\s|{words('START')})\s*"
_LITERAL = re.compile(r"`[^`]*`|\"[^\"]*\"|\u201c[^\u201d]*\u201d|https?://\S+")
_ORDERS_BLOCK = re.compile(rf"{_FIRST}(?P<order>{words('BLOCK_ORDER')})|(?P<state>{words('BLOCK_STATE')})", _I)
_BLOCK_AT_EDGE = re.compile(rf"(?:^|\s){words('BLOCK_BARE')}[\s.!]*$|^\s*{words('BLOCK_BARE')}", _I)
_BLOCK, _NEGATED, _UNDONE, _CONTROL = (
    re.compile(words(key), _I) for key in ("BLOCK_ANY", "NEGATED", "UNDONE", "CONTROL"))
_EXCLUSIVE = re.compile(_LEX["ASM_RX_CI"]["EXCLUSIVITY_CUE"], _I)
_BLOCK_NOTHING = re.compile(rf"{words('BLOCK_ANY')}\s+{words('NONE_AFTER')}", _I)
_SUBORDINATE = re.compile(rf"{words('SUBORDINATE')}[^,;:\u060c]*$", _I)
_RECORD = re.compile(rf"(?:{_FIRST}|{words('RECORD_LEAD')}\s+)(?P<verb>{words('RECORD')})", _I)
_PERMIT, _ALL_TOOLS, _NEED = (re.compile(words(key), _I) for key in ("PERMIT", "ALL_TOOLS", "NEED"))
_LITERAL_TEXT = re.compile(r"\"[^\"]*\"")
NAME = r"(?:`[A-Za-z][\w.-]*`|[A-Za-z]\w*_\w+)"
_LINK = rf"\s*(?:,|\u060c|(?:,\s*)?(?<![^\W\d_])(?:{'|'.join(_LEX['ACCOUNT']['LIST_JOIN'])})(?![^\W\d_-]))\s*"
_LIST = rf"{NAME}(?:{_LINK}(?:{words('TOOL_FILLER')}\s+)*{NAME})*"
_EXCEPTED = re.compile(
    rf"{words('EXCEPT')}\s*(?:{words('TOOL_FILLER')}\s*)*-?(?P<after>{_LIST})"
    rf"|(?P<before>{_LIST})\s+{words('EXCEPTED')}", _I)
_PLAIN_NOT, _WITHOUT = (re.compile(words(key), _I) for key in ("PLAIN_NOT", "WITHOUT"))
_FINITE_BE = re.compile(rf"{words('FINITE_BE')}\s+(?:\S+\s+)?$", _I)
_DO_NOT = re.compile(rf"{words('PLAIN_NOT')}\s+(?:be\s+)?$", _I)
_KEEPS_BLOCK = re.compile(words("KEEPS_BLOCK"), _I)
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
