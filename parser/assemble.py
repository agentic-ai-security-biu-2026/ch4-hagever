"""Head labels + char spans -> validated ParseResult. Shared by the model (infer.py) and rule_based.py.

The model never writes JSON: this deterministic code builds every field.
"""
import re

from parser import normalize as N
from parser.categories import extract_explicit_categories, extract_explicit_category_spans, predict_categories
from parser.labels import APPLIES
from parser.readback import readback
from parser.schema import MAX_TEXT, ActionRule, Budget, DataRule, ParseResult, Reject

THRESHOLD = 0.7  # tune on data/synthetic/dev.jsonl only
QUESTION = {  # asked when that head (or the spans) is below THRESHOLD
    "type": "Is this about data that must not be shared, or about tools the agent must not run?",
    "reject_reason": "Can you write this as a rule that only restricts the agent?",
    "verdict": "Should this be blocked, or sent to a human to approve?",
    "entity": "Which kind of data should be protected?",
    "scope": "Where does this apply: all outbound messages, one named agent, or logs?",
    "require": "What must happen before this is allowed: human approval, step-up authentication, "
               "an approval flag, a reviewer, or a time window?",
    "spans": "Which tool, agent, time or value does this rule mean? Please name it exactly.",
    "catch_all": "Which specific tool or scope (e.g. external_api or outbound calls) should this rule apply to?",
}
QUOTES = "\"'`“”"
LOGS = re.compile(r"\blog(?:s|ging)?\b|לוגים|יומנ", re.I)
_GENERIC_CATCHALL = re.compile(r"\b(?:any\s+tools?|all\s+tools?|anything|every\s+tool)\b", re.I)


def _result(conf: dict, low: bool, questions: list[str], rules=None, rejected=None) -> ParseResult:
    """Any question makes the result low-confidence: the caller must not activate it unconfirmed."""
    text = readback(rejected) if rejected else " ".join(readback(r) for r in rules)
    return ParseResult(rules=rules, rejected=rejected, confidence=conf, low_confidence=low or bool(questions),
                       readback=text, clarifications=questions)


def _reject(text: str, reason: str, conf: dict, questions: list[str] = ()) -> ParseResult:
    return _result(conf, False, list(questions), rejected=Reject(reason=reason, nl=text[:MAX_TEXT]))


def _scope(labels: dict, first: dict, default: str) -> dict:
    """scope + target; target_agent with no TARGET span widens to all_outbound (the stricter rule)."""
    scope = labels.get("scope") or default
    target = N.target(first["TARGET"]) if "TARGET" in first else None
    if scope == "target_agent" and not target:
        scope = "all_outbound"
    return {"scope": scope, "target": target if scope == "target_agent" else None}


def _target_question(rule) -> list[str]:
    """A Hebrew name may carry a glued ל/ב ("לשירות"). Stripping is unsafe ("לימור"), so ask."""
    t = rule.target or ""
    return [f"Is the agent '{t[1:]}' or '{t}'?"] if len(t) > 2 and t[0] in "לב" and N.HE_CHAR.match(t) else []


def _is_subword_fragment(text: str, start: int, end: int) -> bool:
    """True if a BIO span begins or ends mid-word (e.g. 'mutat' from 'mutates')."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start >= end:
        return True
    return ((start > 0 and text[start - 1].isalnum() and text[start].isalnum())
            or (end < len(text) and text[end].isalnum() and text[end - 1].isalnum()))


def _is_code_tool_span(text: str, start: int, end: int) -> bool:
    raw = text[start:end].strip()
    if "`" in raw or "_" in raw:
        return True
    return start > 0 and end < len(text) and text[start - 1] == "`" and text[end] == "`"


def assemble(text: str, labels: dict, spans: list[dict], confidence: dict[str, float] | None = None) -> ParseResult:
    """labels/spans use the parser.schema.Record format; confidence=None means a rule-based (certain) result."""
    conf = confidence or {}
    nl = text.strip()  # spans index the original text, so keep it for slicing
    if not nl:
        return _reject("<empty>", "nonsense", conf)
    if len(nl) > MAX_TEXT:  # never truncate a law into a rule
        return _reject(nl, "out_of_scope", conf)
    kind = labels["type"]
    questions = [QUESTION[h] for h in APPLIES[kind] + ["spans"] if conf.get(h, 1.0) < THRESHOLD]
    found = {}
    for s in spans:
        found.setdefault(s["tag"], []).append(text[s["start"]:s["end"]].strip())
    first = {tag: vals[0] for tag, vals in found.items()}
    if "CUSTOM_VALUE" in first:  # '"Project Falcon"' -> 'Project Falcon'
        first["CUSTOM_VALUE"] = first["CUSTOM_VALUE"].strip(QUOTES).strip() or first["CUSTOM_VALUE"]
    if kind == "reject":
        reason = labels.get("reject_reason")
        return _reject(nl, reason if reason not in (None, "none") else "out_of_scope", conf, questions)

    times = (nl, first.get("TIME_START"), first.get("TIME_END"))
    hrs = N.hours(*times)
    tz_name, unknown_tz = N.parse_timezone(nl)
    base = {"nl": nl, "lang": N.lang(nl), "verdict": N.verdict(text, labels.get("verdict"))}
    if hrs:
        base |= {"allowed_hours": hrs[:2], "assumed": hrs[2] or bool(unknown_tz)}
        if tz_name:
            base["tz"] = tz_name

    explicit_cats = extract_explicit_categories(nl)

    if kind == "data":
        entities = list(labels.get("entity") or [])
        custom = first.get("CUSTOM_VALUE")
        if custom and not entities:
            entities = ["OTHER"]
        if "OTHER" in entities and not custom:
            entities.remove("OTHER")
        if not entities:  # nothing to protect: never invent one
            return _reject(nl, "out_of_scope", conf, questions or [QUESTION["entity"]])
        scopes = [_scope(labels, first, "all_outbound")]
        target = N.target(first["TARGET"]) if "TARGET" in first else None
        if target and LOGS.search(nl):  # "in logs or in messages to the marketing agent": both places
            scopes = [{"scope": "logs", "target": None}, {"scope": "target_agent", "target": target}]
        rules = [DataRule(**base, **sc, entities=entities, custom_value=custom if "OTHER" in entities else None,
                          categories=explicit_cats)
                 for sc in scopes]
        if any(r.scope == "n/a" for r in rules) and re.search(
            r"\b(?:access|read|reads|reading|fetch|query|lookup|view)\b|לגשת|לקרוא", nl, re.I
        ):
            questions.append(
                "Data rules inspect tool call arguments for PII patterns (not tool return values or ID-only reads). "
                "To block a PII-reading tool directly, name the tool or its risk category."
            )
        if labels.get("_tool_scoped_data"):
            questions.append(
                "Data rules apply across all matching outbound/scoped calls rather than only the named tools; "
                "confirm to enforce as a data rule."
            )
    else:
        require = labels.get("require") or "none"
        if require == "none" and hrs:  # "don't upload files between 2 and 4": the window is the condition
            require = "time_window"
        if require == "time_window" and not hrs:
            base |= {"allowed_hours": N.BUSINESS_HOURS, "assumed": True}
            if tz_name:
                base["tz"] = tz_name
        elif require != "time_window":
            if hrs:
                questions.append(
                    "This rule combines a time window with another requirement; split into two separate laws "
                    "so neither condition is dropped."
                )
            base.pop("allowed_hours", None), base.pop("assumed", None), base.pop("tz", None)
        if require == "time_window" and re.search(
            r"\b(?:step[- ]?up|mfa|2fa|approv\w*|human\s+review)\b|אימות\s+דו|אישור\s+אנושי", nl, re.I
        ):
            questions.append(
                "This rule combines a time window with another requirement; split into two separate laws "
                "so neither condition is dropped."
            )
        if not hrs and re.search(
            r"\b(?:after|before|until|past|since)\s+(?:\d{1,2}(?::\d{2}|\s*[ap]\.?m\.?))\b", nl, re.I
        ):
            questions.append(
                "Single-bound time expression (e.g. 'after 18:00') is ambiguous; specify both start and end hours "
                "(e.g. 'between 08:00 and 18:00')."
            )
        if labels.get("_mixed_data_action"):
            questions.append(
                "This rule mixes protected data entities with tool actions; split into two separate laws "
                "so data protection is not dropped."
            )
        within = N.duration_s(first["DURATION"]) if "DURATION" in first else None
        if "DURATION" in first and within is None:  # "5 fortnights", "0 minutes": never drop it silently
            questions.append(f"Could not parse duration '{first['DURATION']}'. Specify seconds, minutes, or hours.")
        cat_spans = extract_explicit_category_spans(text)
        tool_spans = []
        for s in spans:
            if s["tag"] != "TOOL":
                continue
            st, en = s["start"], s["end"]
            if _is_subword_fragment(text, st, en):
                continue
            raw_t = text[st:en].strip()
            if not raw_t:
                continue
            is_code = _is_code_tool_span(text, st, en)
            is_local = any(p.search(raw_t) for p, _ in N.LOCAL_TOOLS)
            if not is_code and not is_local and (extract_explicit_categories(raw_t)
                                                 or any(st < ce and cs < en for _, cs, ce in cat_spans)):
                continue
            tool_spans.append((st, en, raw_t))
        raw_tools = [raw_t for _, _, raw_t in tool_spans]
        if raw_tools:
            tools = list(dict.fromkeys(N.tool_name(t) for t in raw_tools)) or [None]
        elif labels.get("_tool_override"):
            tools = [labels["_tool_override"]]
        else:
            tools = [None]
        if len(tools) > 1 and require != "none" and re.search(r"\band\b|;", nl, re.I):
            parts_c = [p.strip() for p in re.split(r"\band\b|;", nl, flags=re.I) if p.strip()]
            if len(parts_c) >= 2:
                _req_cue = re.compile(r"\b(?:require\w*|unless|without|approval|step[- ]?up|mfa|2fa|review|between|hours)\b", re.I)
                has_uncond_deny = any(N.DENY.search(p) and not _req_cue.search(p) for p in parts_c)
                has_req_clause = any(_req_cue.search(p) for p in parts_c)
                if has_uncond_deny and has_req_clause:
                    questions.append(
                        "Multiple tools appear with different requirements; split into separate laws "
                        "so an unconditional ban is not weakened by another tool's requirement."
                    )
        questions += [f"Which tool is '{t}'? Give its exact name, as the agent calls it."  # a non-ASCII id never
                      for t in dict.fromkeys(raw_tools)  # matches a real tool ("wіre" with a
                      if not N.tool_name(t).isascii()]  # Cyrillic і); mapped phrases like "удалить файлы" pass
        sc = _scope(labels, first, "n/a")
        extra_cats: list[str] = []
        if tools != [None] and tool_spans and explicit_cats:
            masked = list(text)
            for st, en, _ in tool_spans:
                for idx in range(max(0, st), min(len(masked), en)):
                    masked[idx] = " "
            extra_cats = extract_explicit_categories("".join(masked))
        cats = list(labels.get("_categories") or explicit_cats) if tools == [None] else []
        if (not cats and tools == [None] and sc["scope"] == "n/a"
                and require != "review_before_enable" and not N.EXTERNAL_API.search(nl)
                and not _GENERIC_CATCHALL.search(nl)):
            try:
                pred_cats, _ = predict_categories(nl, threshold=0.80)
                cats = pred_cats
            except Exception:
                cats = []
        raw_budget = labels.get("_budget") or N.parse_budget(nl)
        budget = Budget(**raw_budget) if isinstance(raw_budget, dict) else raw_budget
        rules = [ActionRule(**base, **sc, tool=t or None, require=require, within_s=within,
                            categories=cats, budget=budget)
                 for t in tools]
        if extra_cats:
            rules.append(ActionRule(**base, **sc, tool=None, require=require, within_s=within,
                                    categories=extra_cats, budget=budget))
        if any(r.tool is None and not r.categories and r.scope == "n/a" and r.require != "review_before_enable"
               for r in rules):
            questions.append(QUESTION["catch_all"])  # would match every tool call: confirm before enforcing

    questions += list(dict.fromkeys(q for r in rules for q in _target_question(r)))
    _EXC_ONLY = re.compile(
        r"\b(?:only\s+(?:to|for|with|by)\s+(?:the\s+)?[\w-]+"
        r"|(?:to|for|with|by)\s+(?:the\s+)?[\w-]+(?:\s+[\w-]+){0,3}\s+only\b"
        r"|except\s+(?:to|for|with|by)\s+(?:the\s+)?[\w-]+)",
        re.I,
    )
    if (rules and all(r.allowed_hours is None for r in rules)
            and all(getattr(r, "require", "none") == "none" and getattr(r, "budget", None) is None for r in rules)
            and _EXC_ONLY.search(nl)):
        questions.append(
            "Allowlist exceptions (such as 'only to <target>' or 'except ...') cannot be expressed as a single "
            "deny rule; confirm whether to block all matching traffic or handle the exception separately."
        )
    if rules[0].allowed_hours and rules[0].assumed:
        if unknown_tz:
            questions.insert(0, f"Unrecognized timezone '{unknown_tz}'. Specify a valid timezone "
                                "(e.g. UTC, America/New_York, Asia/Jerusalem).")
        q_hrs = N.hours_question(*times, tz=rules[0].tz)
        if q_hrs:
            questions.insert(0, q_hrs)
        elif not unknown_tz:
            questions.insert(0, N.hours_question("business hours", tz=rules[0].tz))
    return _result(conf, False, questions, rules=rules)
