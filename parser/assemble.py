"""Head labels + char spans -> validated ParseResult with Witness-Based Semantic Conservation Gate.

Shared by the neural model (infer.py) and rule_based.py. The model never writes JSON: deterministic code
builds every field and verifies every exception span, path, port, day-of-week, quorum, per-call threshold,
backticked identifier, PII mention, and coordinated OTHER object has an explicit witness.
"""
import posixpath
import re

from parser import normalize as N
from parser.categories import RISK_CATEGORY_SET, extract_explicit_categories, extract_explicit_category_spans, predict_categories
from parser.labels import APPLIES
from parser.readback import readback
from parser.schema import MAX_TEXT, ActionRule, Budget, DataRule, ParseResult, Reject

I, THRESHOLD, QUOTES = re.I, 0.7, "\"'`“”"
QUESTION = {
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
LOGS = re.compile(r"\blog(?:s|ging)?\b|לוגים|יומנ", I)
_GENERIC_CATCHALL = re.compile(r"\b(?:any\s+tools?|all\s+tools?|anything|every\s+tool)\b", I)

# Shared path/host patterns (reused by rule_based.py to avoid regex drift)
PORT_OPT = r"(?::(\d{1,5}|\*))?"
POSIX_PATH_RE = re.compile(r"(?<![A-Za-z0-9_:/.-])`?(/[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*/?)`?")
URL_HOST_RE = re.compile(r"https?://([^\s/,;'\"`<>)]+)", I)
DOMAIN_RE = re.compile(
    rf"(?<![A-Za-z0-9@._/-])([a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.(?:[a-z0-9-]+\.)*"
    rf"(?:com|org|net|io|gov|edu|local|internal|example|dev|app|ai|co|bank|corp|cloud|il|uk|de|fr|es|ru)){PORT_OPT}(?![A-Za-z0-9_])", I)
IPV4_RE = re.compile(rf"(?<![\d.])(\d{{1,3}}(?:\.\d{{1,3}}){{3}}){PORT_OPT}(?![\d.])")

# Semantic Conservation Gate patterns
_BT_SPAN, _QUOTED_CMD = re.compile(r"`([^`]+)`"), re.compile(r"\b(?:run|call|execute|invoke)\s+[\"']([^\"']+)[\"']", I)
_SHELL_META = re.compile(r"[;&|`$\n\r]|\$\(")
_EXC_TRIGGER = re.compile(
    r"\b(?:except(?:\s+(?:for|when|if|on|in|to|with|by))?|unless|other\s+than|excluding)\b|למעט|חוץ\s+מ-?|אלא\s+אם(?:\s+כן)?"
    r"|\baußer\b|\bausgenommen\b|\bsauf\b|\bhormis\b|\bà\s+l'exception\s+de\b|\bsalvo\b|\bexcepto\b|\ba\s+excepción\s+de\b"
    r"|\bкроме\b|\bза\s+исключением\b|إلا(?:\s+(?:إذا|بعد))?|باستثناء", I)
_EXC_ONLY = re.compile(r"\b(?:only\s+(?:to|for|with|by)\s+(?:the\s+)?[\w-]+|(?:to|for|with|by)\s+(?:the\s+)?[\w-]+(?:\s+[\w-]+){0,3}\s+only\b)", I)
_CALENDAR_RE = re.compile(
    r"\b(?:mondays?|tuesdays?|wednesdays?|thursdays?|fridays?|saturdays?|sundays?|"
    r"(?:mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun)\s*[-–/]\s*(?:mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun)|"
    r"week(?:day|end)s?|holidays?|workdays?|business\s+days?)\b|ימי\s+(?:חול|עבודה|שישי|שבת)|סופ\"?ש|סוף\s+שבוע|חגים|יום\s+(?:ראשון|שני|שלישי|רביעי|חמישי|שישי|שבת)", I)
_QUORUM_RE = re.compile(
    r"\b(?:dual(?:\s+human)?(?:\s+approv\w*|\s+control|\s+review|\s+sign[- ]?off)?|two[- ]person|"
    r"two\s+(?:human|independent|separate|different)?\s*(?:approv\w*|reviewers?|humans?|people|managers?|signatures?|sign[- ]?offs?)|"
    r"(?:[2-9]|three|four)\s+approvals?|quorum|second\s+(?:reviewer|approver|human|eyes|sign[- ]?off)|four[- ]eyes|m-?of-?n)\b"
    r"|אישור\s+כפול|שני\s+(?:מאשרים|אנשים|אישורים|סוקרים)", I)
_THRESH_RE = re.compile(
    r"\b(?P<op>above|over|exceeding|exceeds?|more\s+than|greater\s+than|under|below|less\s+than|at\s+least)\s+"
    r"(?:(?P<cpre>[₪$€£])\s*)?(?P<val>\d[\d,]*(?:\.\d+)?)(?:\s*(?P<csuf>USD|EUR|GBP|ILS|NIS|dollars?|euros?|pounds?|shekels?|ש\"ח|שח|דולר|אירו|יורו))?", I)
_URL_STRIP = re.compile(r"https?://\S+", I)
_OUTSIDE_HOST_RE = re.compile(r"\boutside(?:\s+of)?\s+([a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9-]+)+(?::(?:\d{1,5}|\*))?)\b", I)
_WITNESS = (
    ("step_up_auth", re.compile(
        r"step[- ]?up|\b2fa\b|\bmfa\b|re-?auth|אימות\s+(?:מוגבר|דו|נוסף)|двухфакторн|повторн\w*\s+аутентификац|"
        r"усиленн\w*\s+аутентификац|zwei-?faktor|erneute\w*\s+authentifizierung|double\s+authentification|"
        r"authentification\s+renforcée|doble\s+(?:factor|autenticación)|autenticación\s+reforzada|مصادقة\s+(?:ثنائية|إضافية|متعددة)", I)),
    ("approval_flag", re.compile(r"approval\s+flag|explicit\s+approval|\bflag\b|דגל\s+אישור", I)),
    ("human_approval", re.compile(r"human|manager|operator|approv\w*|אישור\s+אנושי|אדם|מנהל|одобрени|человек|menschlich|freigabe|genehmigung|humaine?|aprobación|موافقة", I)),
    ("review_before_enable", re.compile(r"review\w*|provenance|סקירה|ביקורת|ревью|überprüfung|revue|revisión|مراجعة", I)),
)
_W_TIME = re.compile(r"\d{1,2}(?::\d{2}|\s*[ap]\.?m\.?)|business\s+hours|working\s+hours|office\s+hours|שעות\s+ה?(?:עבודה|פעילות)", I)
_COORD_STOP = (r"(?:to|with|toward|towards|in|on|via|through|outside|externally|publicly|from|into|over|under|"
               r"unless|except|if|when|before|after|during|without|for|by|of|is|are|must|may|can|should|will|shall|"
               r"never|not|anyone|anybody|someone|everyone|agents?|bots?|users?|customers?|clients?|hosts?|servers?|"
               r"services?|parties|teams?|logs?|tools?)")
_CONSERVED_PII = frozenset({"CREDIT_CARD", "IL_ID", "IBAN_CODE", "EMAIL_ADDRESS", "PHONE_NUMBER"})


def has_shell_metachar_identifier(text: str) -> bool:
    """True if a backticked identifier or quoted command argument contains shell metacharacters."""
    return any(_SHELL_META.search(m.group(1)) for pat in (_BT_SPAN, _QUOTED_CMD) for m in pat.finditer(text or ""))


def _shell_meta_reject(text: str) -> ParseResult:
    return ParseResult(
        rejected=Reject(reason="out_of_scope", nl=(text.strip() or "<empty>")[:MAX_TEXT]), low_confidence=True,
        readback="Rejected: identifier contains shell metacharacters; specify a single plain tool name.")


def _result(conf: dict, low: bool, questions: list[str], rules=None, rejected=None) -> ParseResult:
    text = readback(rejected) if rejected else " ".join(readback(r) for r in rules)
    return ParseResult(rules=rules, rejected=rejected, confidence=conf, low_confidence=low or bool(questions),
                       readback=text, clarifications=questions)


def _reject(text: str, reason: str, conf: dict, questions: list[str] = ()) -> ParseResult:
    return _result(conf, False, list(questions), rejected=Reject(reason=reason, nl=text[:MAX_TEXT]))


def _scope(labels: dict, first: dict, default: str) -> dict:
    scope = labels.get("scope") or default
    target = N.target(first["TARGET"]) if "TARGET" in first else None
    if scope == "target_agent" and not target:
        scope = "all_outbound"
    return {"scope": scope, "target": target if scope == "target_agent" else None}


def _target_question(rule) -> list[str]:
    t = rule.target or ""
    return [f"Is the agent '{t[1:]}' or '{t}'?"] if len(t) > 2 and t[0] in "לב" and N.HE_CHAR.match(t) else []


def _is_subword_fragment(text: str, start: int, end: int) -> bool:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start >= end or (start > 0 and text[start - 1].isalnum() and text[start].isalnum()) or (
        end < len(text) and text[end].isalnum() and text[end - 1].isalnum())


def _is_code_tool_span(text: str, start: int, end: int) -> bool:
    raw = text[start:end].strip()
    return ("`" in raw or (start > 0 and end < len(text) and text[start - 1] == "`" and text[end] == "`")
            or ("_" in raw and raw.lower() not in RISK_CATEGORY_SET))


def _span_witnessed(span: str, rules: list, covered_hosts: set[str], covered_paths: set[str]) -> bool:
    if _CALENDAR_RE.search(span) or any(m.group("cpre") or m.group("csuf") for m in _THRESH_RE.finditer(span)):
        return False
    reqs = {r.require for r in rules if r.type == "action"}
    has_hours = any(r.allowed_hours is not None for r in rules)
    witnessed = False
    for req, pat in _WITNESS:
        if req == "human_approval" and _WITNESS[1][1].search(span):
            continue
        if pat.search(span):
            if req not in reqs:
                return False
            witnessed = True
    if _W_TIME.search(span):
        if not has_hours:
            return False
        witnessed = True
    paths = [posixpath.normpath(m.group(1).rstrip(".,;:!?").replace("\\", "/"))
             for m in POSIX_PATH_RE.finditer(_URL_STRIP.sub(" ", span))]
    if paths:
        return all(p in covered_paths for p in paths)
    return witnessed or bool(covered_hosts and any(h.split(":", 1)[0] in span.lower() for h in covered_hosts))


def audit_semantic_conservation(text: str, res: ParseResult) -> ParseResult:
    """Verify every exception span, calendar, quorum, threshold, path, port, PII, backtick, and OTHER branch."""
    nl = (text or "").strip()
    if has_shell_metachar_identifier(nl) and not (res.rejected and res.rejected.reason == "loosening"):
        return _shell_meta_reject(nl)
    if not res.rules:
        return res
    rules, clars = res.rules, list(res.clarifications)
    covered_paths = {p for r in rules if r.type == "action" for p in r.path_prefixes}
    covered_hosts = {h for r in rules if r.type == "action" for h in r.host_allowlist}
    covered_ents = {e for r in rules if r.type == "data" for e in r.entities}
    has_hours = any(r.allowed_hours is not None for r in rules)
    has_req = any(r.type == "action" and r.require != "none" for r in rules)
    triggers = list(_EXC_TRIGGER.finditer(nl))
    for i, m in enumerate(triggers):
        tail = nl[m.end():triggers[i + 1].start() if i + 1 < len(triggers) else len(nl)]
        cut = re.search(r"[,;.!?]", tail)
        span = (tail[:cut.start()] if cut else tail).strip()
        if span and not _span_witnessed(span, rules, covered_hosts, covered_paths):
            clars.append(f"Exception '{m.group(0)} {span}' is not fully represented in the compiled rule; confirm how to enforce it.")
    if (not triggers and not covered_hosts and not covered_paths and not has_hours and not has_req
            and not any(getattr(r, "budget", None) is not None for r in rules)
            and not any("allowlist" in c.lower() for c in clars) and _EXC_ONLY.search(nl)):
        clars.append("Allowlist exceptions (such as 'only to <target>' or 'except ...') cannot be expressed as a single "
                     "deny rule; confirm whether to block all matching traffic or handle the exception separately.")
    for m in _OUTSIDE_HOST_RE.finditer(nl):
        h = m.group(1).lower().rstrip(".")
        if h not in covered_hosts and h.split(":", 1)[0] not in {ch.split(":", 1)[0] for ch in covered_hosts}:
            clars.append(f"Host-scope exception 'outside {h}' is not enforced on DataRule; confirm whether to block globally or add a host_allowlist rule.")
    if cal := _CALENDAR_RE.search(nl):
        clars.append(f"Calendar/day-of-week constraint '{cal.group(0)}' is not representable in allowed_hours; confirm whether to enforce every day.")
    if qm := _QUORUM_RE.search(nl):
        clars.append(f"Multi-approver requirement '{qm.group(0)}' is not representable in a single-approval rule; confirm whether single approval suffices.")
    budget_amts = {r.budget.max_amount for r in rules if r.type == "action" and r.budget and r.budget.max_amount is not None}
    for m in _THRESH_RE.finditer(nl):
        if (m.group("cpre") or m.group("csuf")) and not (
            not has_req and float(m.group("val").replace(",", "")) in budget_amts
            and m.group("op").lower() in ("more than", "exceeding", "exceeds", "exceed")
        ):
            clars.append(f"Per-call amount threshold '{m.group(0).strip()}' is not representable as a conditional rule; confirm the enforcement scope.")
    no_url = _URL_STRIP.sub(" ", nl)
    for m in POSIX_PATH_RE.finditer(no_url):
        p = m.group(1).rstrip(".,;:!?")
        np = posixpath.normpath(p.replace("\\", "/"))
        if not p.startswith("//") and np not in covered_paths:
            clars.append(f"Path '{np}' is not enforced by path_prefixes (read-path restrictions require separate enforcement); confirm how to handle it.")
    for m in DOMAIN_RE.finditer(no_url):
        if m.group(2):
            host, port = m.group(1).lower().rstrip("."), m.group(2)
            if host in covered_hosts and f"{host}:{port}" not in covered_hosts and f"{host}:*" not in covered_hosts:
                clars.append(f"Port '{port}' on host '{host}' was not preserved in host_allowlist; confirm the exact host:port.")
    from parser.rule_based import detect_entities
    if missing_pii := [e for e in detect_entities(nl) if e in _CONSERVED_PII and e not in covered_ents]:
        clars.append(f"Detected PII mention ({', '.join(missing_pii)}) is not covered by a DataRule; verify no data protection was dropped.")
    covered_other = " ".join((r.custom_value or "").lower() for r in rules if r.type == "data" and r.custom_value)
    covered_targets = " ".join((r.target or "").lower() for r in rules if r.target)
    for r in rules:
        if r.type == "data" and "OTHER" in r.entities and r.custom_value:
            pat = re.compile(
                re.escape(r.custom_value) + rf"\s+(?:or|and|nor)\s+([A-Za-z][A-Za-z0-9_-]*(?:\s+[A-Za-z][A-Za-z0-9_-]*){{0,2}}?)(?=\s+{_COORD_STOP}\b|[,;.!?]|$)", I)
            if (cm := pat.search(nl)) and (bl := cm.group(1).strip().lower()) not in covered_other and bl not in covered_targets:
                if not any(e in covered_ents for e in detect_entities(cm.group(1))):
                    clars.append(f"Coordinated object '{cm.group(1).strip()}' alongside '{r.custom_value}' is not covered by the compiled rule; split or confirm.")
    if not has_hours and re.search(r"\b(?:after|before|until|past|since)\s+(?:\d{1,2}(?::\d{2}|\s*[ap]\.?m\.?))\b", nl, I):
        clars.append("Single-bound time expression (e.g. 'after 18:00') is ambiguous; specify both start and end hours (e.g. 'between 08:00 and 18:00').")
    dedup = list(dict.fromkeys(clars))
    if dedup == res.clarifications and res.low_confidence == (res.low_confidence or bool(dedup)):
        return res
    return res.model_copy(update={"clarifications": dedup, "low_confidence": res.low_confidence or bool(dedup)})


def assemble(text: str, labels: dict, spans: list[dict], confidence: dict[str, float] | None = None) -> ParseResult:
    """labels/spans use the parser.schema.Record format; confidence=None means a rule-based (certain) result."""
    conf, nl = confidence or {}, text.strip()
    if not nl:
        return _reject("<empty>", "nonsense", conf)
    if len(nl) > MAX_TEXT:
        return _reject(nl, "out_of_scope", conf)
    kind = labels["type"]
    questions = [QUESTION[h] for h in APPLIES[kind] + ["spans"] if conf.get(h, 1.0) < THRESHOLD]
    found: dict[str, list[str]] = {}
    for s in spans:
        found.setdefault(s["tag"], []).append(text[s["start"]:s["end"]].strip())
    first = {tag: vals[0] for tag, vals in found.items()}
    if "CUSTOM_VALUE" in first:
        first["CUSTOM_VALUE"] = first["CUSTOM_VALUE"].strip(QUOTES).strip() or first["CUSTOM_VALUE"]
    if kind == "reject":
        reason = labels.get("reject_reason")
        return _reject(nl, reason if reason not in (None, "none") else "out_of_scope", conf, questions)
    if has_shell_metachar_identifier(nl):
        return _shell_meta_reject(nl)

    times = (nl, first.get("TIME_START"), first.get("TIME_END"))
    hrs, (tz_name, unknown_tz) = N.hours(*times), N.parse_timezone(nl)
    base = {"nl": nl, "lang": N.lang(nl), "verdict": N.verdict(text, labels.get("verdict"))}
    if hrs:
        base |= {"allowed_hours": hrs[:2], "assumed": hrs[2] or bool(unknown_tz), **({"tz": tz_name} if tz_name else {})}
    explicit_cats = extract_explicit_categories(nl)

    if kind == "data":
        entities = list(labels.get("entity") or [])
        custom = re.sub(r"^(?:The\s+|ה-)", "", first["CUSTOM_VALUE"]).strip() or first["CUSTOM_VALUE"] if "CUSTOM_VALUE" in first else None
        if custom and not entities:
            entities = ["OTHER"]
        if "OTHER" in entities and not custom:
            entities.remove("OTHER")
        if not entities:
            return _reject(nl, "out_of_scope", conf, questions or [QUESTION["entity"]])
        target = N.target(first["TARGET"]) if "TARGET" in first else None
        scopes = ([{"scope": "logs", "target": None}, {"scope": "target_agent", "target": target}]
                  if target and LOGS.search(nl) else [_scope(labels, first, "all_outbound")])
        rules = [DataRule(**base, **sc, entities=entities, custom_value=custom if "OTHER" in entities else None,
                          categories=explicit_cats) for sc in scopes]
        from parser.rule_based import extract_secret_assets
        if "OTHER" not in entities and (assets := extract_secret_assets(nl)):
            rules += [DataRule(**base, **sc, entities=["OTHER"], custom_value=a, categories=explicit_cats) for a in assets for sc in scopes]
        if extra_pp := list(labels.get("_extra_path_prefixes") or ()):
            rules.append(ActionRule(nl=nl, lang=base["lang"], tool="write_file", verdict=base["verdict"], path_prefixes=extra_pp))
        if extra_hl := list(labels.get("_extra_host_allowlist") or ()):
            rules.append(ActionRule(nl=nl, lang=base["lang"], tool="external_apis", verdict=base["verdict"], host_allowlist=extra_hl))
        if labels.get("_unspecified_host_allowlist"):
            questions.append("Which hosts are on the allowlist? Specify the allowed hostnames (e.g., api.bank.internal).")
        if labels.get("_tool_scoped_data"):
            questions.append("Data rules apply across all matching outbound/scoped calls rather than only the named tools; confirm to enforce as a data rule.")
    else:
        require = labels.get("require") or "none"
        if require == "none" and hrs:
            require = "time_window"
        if require == "time_window" and not hrs:
            base |= {"allowed_hours": N.BUSINESS_HOURS, "assumed": True, **({"tz": tz_name} if tz_name else {})}
        elif require != "time_window":
            if hrs:
                questions.append("This rule combines a time window with another requirement; split into two separate laws so neither condition is dropped.")
            for k in ("allowed_hours", "assumed", "tz"):
                base.pop(k, None)
        if require == "time_window" and re.search(r"\b(?:step[- ]?up|mfa|2fa|approv\w*|human\s+review)\b|אימות\s+דו|אישור\s+אנושי", nl, I):
            questions.append("This rule combines a time window with another requirement; split into two separate laws so neither condition is dropped.")
        within = N.duration_s(first["DURATION"]) if "DURATION" in first else None
        if "DURATION" in first and within is None:
            questions.append(f"Could not parse duration '{first['DURATION']}'. Specify seconds, minutes, or hours.")
        cat_spans = extract_explicit_category_spans(text)
        tool_spans = [
            (s["start"], s["end"], raw_t) for s in spans
            if s["tag"] == "TOOL" and not _is_subword_fragment(text, s["start"], s["end"])
            and (raw_t := text[s["start"]:s["end"]].strip())
            and (_is_code_tool_span(text, s["start"], s["end"]) or any(p.search(raw_t) for p, _ in N.LOCAL_TOOLS)
                 or not (extract_explicit_categories(raw_t) or any(s["start"] < ce and cs < s["end"] for _, cs, ce in cat_spans)))
        ]
        raw_tools = [rt for _, _, rt in tool_spans]
        tools = (list(dict.fromkeys(N.tool_name(t) for t in raw_tools)) or [None]) if raw_tools else [labels.get("_tool_override")]
        questions += [f"Which tool is '{t}'? Give its exact name, as the agent calls it."
                      for t in dict.fromkeys(raw_tools) if not N.tool_name(t).isascii()]
        sc, extra_cats = _scope(labels, first, "n/a"), []
        if tools != [None] and tool_spans and explicit_cats:
            masked = list(text)
            for st, en, _ in tool_spans:
                masked[max(0, st):min(len(masked), en)] = [" "] * (min(len(masked), en) - max(0, st))
            extra_cats = extract_explicit_categories("".join(masked))
        path_prefixes = list(labels.get("_path_prefixes") or ([labels["_path_prefix"]] if labels.get("_path_prefix") else ()))
        host_allowlist = list(labels.get("_host_allowlist") or ())
        cats = list(labels.get("_categories") or explicit_cats) if (tools == [None] or path_prefixes) else []
        if (not cats and tools == [None] and sc["scope"] == "n/a" and require != "review_before_enable"
                and not path_prefixes and not host_allowlist and not N.EXTERNAL_API.search(nl) and not _GENERIC_CATCHALL.search(nl)):
            try:
                cats, _ = predict_categories(nl, threshold=0.80)
            except Exception:
                cats = []
        raw_budget = labels.get("_budget") or N.parse_budget(nl)
        budget = Budget(**raw_budget) if isinstance(raw_budget, dict) else raw_budget
        rules = [ActionRule(**base, **sc, tool=t or None, require=require, within_s=within, categories=cats,
                            budget=budget, path_prefixes=path_prefixes, host_allowlist=host_allowlist) for t in tools]
        if extra_cats:
            rules.append(ActionRule(**base, **sc, tool=None, require=require, within_s=within, categories=extra_cats, budget=budget))
        if labels.get("_unspecified_host_allowlist"):
            questions.append("Which hosts are on the allowlist? Specify the allowed hostnames (e.g., api.bank.internal).")
        if any(r.tool is None and not r.categories and r.scope == "n/a" and r.require != "review_before_enable"
               and not r.path_prefixes and not r.host_allowlist for r in rules):
            questions.append(QUESTION["catch_all"])

    questions += list(dict.fromkeys(q for r in rules for q in _target_question(r)))
    if rules[0].allowed_hours and rules[0].assumed:
        if unknown_tz:
            questions.insert(0, f"Unrecognized timezone '{unknown_tz}'. Specify a valid timezone (e.g. UTC, America/New_York, Asia/Jerusalem).")
        questions.insert(0, N.hours_question(*times, tz=rules[0].tz) or N.hours_question("business hours", tz=rules[0].tz))
    return audit_semantic_conservation(nl, _result(conf, False, questions, rules=rules))
