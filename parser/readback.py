"""Fixed English templates: rule JSON -> one sentence the user confirms. No model involved."""
from parser.normalize import BUSINESS_HOURS
from parser.schema import ActionRule, DataRule, Reject

ENTITY = {
    "CREDIT_CARD": "credit card numbers", "PHONE_NUMBER": "phone numbers", "EMAIL_ADDRESS": "email addresses",
    "PERSON": "people's names", "LOCATION": "locations", "HOME_ADDRESS": "home addresses",
    "IL_ID": "Israeli ID numbers", "IBAN_CODE": "IBAN codes", "PII": "personal data (PII)",
}
REJECT = {
    "loosening": "Rejected: laws may only tighten the rules, and this would loosen them.",
    "out_of_scope": "Rejected: this is not a rule the policy proxy can enforce.",
    "nonsense": "Rejected: this could not be understood as a rule.",
}
REQUIRE = {
    "none": "",
    "human_approval": " unless a human approved it in this session",
    "step_up_auth": " unless step-up authentication was completed",
    "approval_flag": " unless the session has an explicit approval flag",
    "review_before_enable": " until a reviewer has recorded provenance",
    "code_scan": " unless agent-generated code passed security scanning",
    "session_revoke": " after session end",
    "time_window": "",
}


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
    return f" {'outside ' + a + '-' + b if a < b else 'between ' + b + ' and ' + a} ({r.tz}{guess})"


WHERE = {"all_outbound": " in any outbound message", "logs": " in logs", "n/a": ""}
ACTION_WHERE = {"all_outbound": " to external or third-party destinations", "logs": " in logs", "n/a": ""}


def _budget(r) -> str:
    if not (b := getattr(r, "budget", None)):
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
    verb = "enabling" if item.require == "review_before_enable" else "running"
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
    return f"{lead} {tool}{where}{path}{hosts}{req_txt}{within}{_hours(item)}{_budget(item)}."
