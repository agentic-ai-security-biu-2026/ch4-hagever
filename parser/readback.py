"""Fixed English templates: rule JSON -> one sentence the user confirms. No model involved."""
from parser.lang_router import _LEX
from parser.normalize import BUSINESS_HOURS
from parser.schema import ActionRule, DataRule, Reject

_RB = _LEX["READBACK"]
ENTITY, REJECT, REQUIRE = _RB["ENTITY"], _RB["REJECT"], _RB["REQUIRE"]
WHERE, ACTION_WHERE = _RB["WHERE"], _RB["ACTION_WHERE"]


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


def readback(item: DataRule | ActionRule | Reject) -> str:
    if isinstance(item, Reject):
        return REJECT[item.reason]
    if isinstance(item, DataRule):
        what = _join([f'"{item.custom_value}"' if e == "OTHER" else ENTITY[e] for e in item.entities])
        where = f" to the `{item.target}` agent" if item.target else WHERE[item.scope]
        cats = f" on {', '.join(item.categories)} tools" if item.categories else ""
        verb = "accessing or sending" if item.scope == "n/a" else "sending"
        lead = "Block" if item.verdict == "deny" else "Escalate before allowing"
        return f"{lead} {verb} {what}{where}{cats}{_hours(item)}."
    tool = (f"`{item.tool}`" if item.tool else f"any {', '.join(item.categories)} tool" if item.categories
            else "any unreviewed tool" if item.require == "review_before_enable"
            else "agent-generated code" if item.require == "code_scan"
            else "any elevated tool" if item.require == "session_revoke" else "any tool")
    if item.except_tools:
        tool = f"any tool other than {_join([f'`{t}`' for t in item.except_tools])}"
    is_read_allow = item.tool == "read_file" and bool(item.path_prefixes)
    verb = "enabling" if item.require == "review_before_enable" else ("reading via" if is_read_allow else "running")
    lead = f"Block {verb}" if item.verdict == "deny" else f"Escalate before {verb}"
    req_txt = "" if (item.require == "session_revoke" and item.within_s) else REQUIRE[item.require]
    within = (f" (revoked within {_duration(item.within_s)} of session end)" if item.require == "session_revoke"
              else f" within the last {_duration(item.within_s)}") if item.within_s else ""
    where = f" toward the `{item.target}` agent" if item.target else ACTION_WHERE[item.scope]
    path = (
        f" outside path prefix{'es' if len(item.path_prefixes) > 1 else ''} "
        + ", ".join(f"`{p}`" for p in item.path_prefixes)
        if item.path_prefixes else ""
    )
    hosts = f" to hosts outside allowlist [{', '.join(item.host_allowlist)}]" if item.host_allowlist else ""
    if item.denied_hosts:
        hosts = f" with a destination on {_join(item.denied_hosts)} (subdomains included)"
    return f"{lead} {tool}{where}{path}{hosts}{req_txt}{within}{_hours(item)}{_budget(item)}."
