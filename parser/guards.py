"""The rejects for a text that no rule may come from: unsafe identifiers and lengths of time that make no sense.

assemble.py asks before it builds rules, and conservation.py asks again for rules from any other source.
"""
import re

from parser import normalize as N
from parser.lexicon import LEXICON
from parser.mentions import RESULT_RX
from parser.schema import MAX_TEXT, ParseResult, Reject

_MSG: dict[str, str] = LEXICON["result_messages"]
_QUOTED_CMD = re.compile(LEXICON["result_patterns"]["QUOTED_CMD"], re.IGNORECASE)


def has_shell_metachar_identifier(text: str) -> bool:
    """True if a backticked identifier or quoted command argument contains shell metacharacters."""
    pats = (RESULT_RX["BT_SPAN"], _QUOTED_CMD)
    return any(RESULT_RX["SHELL_META"].search(m.group(1)) for pat in pats for m in pat.finditer(text or ""))


def _oos_reject(text: str, msg: str, reason: str = "out_of_scope", low: bool = True, clars=()) -> ParseResult:
    rej = Reject(reason=reason, nl=(text.strip() or "<empty>")[:MAX_TEXT])
    return ParseResult(rejected=rej, low_confidence=low or bool(clars), readback=msg, clarifications=list(clars))


def _shell_meta_reject(text: str) -> ParseResult:
    return _oos_reject(text, _MSG["shell_meta"])


def _guard_reject(nl: str) -> ParseResult | None:
    if has_shell_metachar_identifier(nl):
        return _shell_meta_reject(nl)
    bad = N.bad_duration(nl)
    if bad is None:
        return None
    kind, duration = bad
    return _oos_reject(nl, _MSG["bad_dur_max" if kind == "excessive" else "bad_dur"].format(kind=kind, dur=duration))
