"""Fixed English templates: rule JSON -> one sentence the user confirms. No model involved."""
from parser.lexicon import LEXICON
from parser.normalize import BUSINESS_HOURS
from parser.schema import ActionRule, DataRule, Reject

_PHRASES = LEXICON["readback"]
ENTITY, REJECT, REQUIRE = _PHRASES["ENTITY"], _PHRASES["REJECT"], _PHRASES["REQUIRE"]
WHERE, ACTION_WHERE = _PHRASES["WHERE"], _PHRASES["ACTION_WHERE"]


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " or " + items[-1]


def _duration(s: int) -> str:
    n, unit = next((s // d, u) for d, u in ((3600, "hour"), (60, "minute"), (1, "second")) if s % d == 0)
    return f"{n} {unit}{'s' if n != 1 else ''}"


def _hours(r) -> str:
    if not r.allowed_hours:
        return ""
    a, b = r.allowed_hours
    guess = ("" if not r.assumed else ", business hours assumed" if {a, b} == set(BUSINESS_HOURS)
             else ", AM/PM assumed" if a.endswith(":00") and b.endswith(":00") else ", timezone assumed")
    if a == b:
        return f" at all hours ({a}-{b} is an empty allowed window, {r.tz}{guess})"
    return f" {'outside ' + a + '-' + b if a < b else 'between ' + b + ' and ' + a} ({r.tz}{guess})"


def _budget(r) -> str:
    b = getattr(r, "budget", None)
    if not b:
        return ""
    parts = ([f"max {b.max_calls} call{'s' if b.max_calls != 1 else ''}"] if b.max_calls is not None else [])
    if b.max_amount is not None:
        amt = f"{b.max_amount:,.0f}" if b.max_amount.is_integer() else f"{b.max_amount:,.2f}"
        parts.append(f"max {b.currency + ' ' if b.currency else ''}{amt}")
    return f" (budget: {', '.join(parts)} per {b.window})"


def _data_readback(rule: DataRule) -> str:
    what = _join([f'"{rule.custom_value}"' if e == "OTHER" else ENTITY[e] for e in rule.entities])
    where = f" to the `{rule.target}` agent" if rule.target else WHERE[rule.scope]
    cats = f" on {', '.join(rule.categories)} tools" if rule.categories else ""
    verb = "accessing or sending" if rule.scope == "n/a" else "sending"
    lead = "Block" if rule.verdict == "deny" else "Escalate before allowing"
    return f"{lead} {verb} {what}{where}{cats}{_hours(rule)}."


_UNNAMED = {"review_before_enable": "any unreviewed tool", "code_scan": "agent-generated code",
            "session_revoke": "any elevated tool"}


def _tools_text(rule: ActionRule) -> str:
    if rule.except_tools:
        return f"any tool other than {_join([f'`{t}`' for t in rule.except_tools])}"
    if rule.tool:
        return f"`{rule.tool}`"
    return f"any {', '.join(rule.categories)} tool" if rule.categories else _UNNAMED.get(rule.require, "any tool")


def _limits_text(rule: ActionRule) -> str:
    """The receiver, paths and hosts that an action rule names."""
    where = f" toward the `{rule.target}` agent" if rule.target else ACTION_WHERE[rule.scope]
    if rule.path_prefixes:
        where += f" outside path prefix{'es' if len(rule.path_prefixes) > 1 else ''} "
        where += ", ".join(f"`{p}`" for p in rule.path_prefixes)
    if rule.denied_hosts:
        return f"{where} with a destination on {_join(rule.denied_hosts)} (subdomains included)"
    return where + (f" to hosts outside allowlist [{', '.join(rule.host_allowlist)}]" if rule.host_allowlist else "")


def _control_text(rule: ActionRule) -> str:
    """The control that lets a call through, and for how long it counts."""
    if not rule.within_s:
        return REQUIRE[rule.require]
    if rule.require == "session_revoke":
        return f" (revoked within {_duration(rule.within_s)} of session end)"
    return f"{REQUIRE[rule.require]} within the last {_duration(rule.within_s)}"


def readback(item: DataRule | ActionRule | Reject) -> str:
    if isinstance(item, Reject):
        return REJECT[item.reason]
    if isinstance(item, DataRule):
        return _data_readback(item)
    is_read_limit = item.tool == "read_file" and bool(item.path_prefixes)
    verb = "enabling" if item.require == "review_before_enable" else "reading via" if is_read_limit else "running"
    lead = f"Block {verb}" if item.verdict == "deny" else f"Escalate before {verb}"
    return f"{lead} {_tools_text(item)}{_limits_text(item)}{_control_text(item)}{_hours(item)}{_budget(item)}."
