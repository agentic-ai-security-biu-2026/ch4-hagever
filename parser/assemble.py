"""Head labels + char spans -> validated ParseResult with Witness-Based Semantic Conservation Gate.

Shared by the neural model (infer.py) and rule_based.py. The model never writes JSON: deterministic code
builds every field and verifies every exception span, path, port, day-of-week, quorum, per-call threshold,
backticked identifier, PII mention, and coordinated OTHER object has an explicit witness.
"""
import posixpath
import re

from parser import normalize as N
from parser.categories import RISK_CATEGORY_SET, extract_explicit_categories, extract_explicit_category_spans, predict_categories
from parser.labels import APPLIES, HEADS
from parser.readback import readback
from parser.schema import MAX_TEXT, ActionRule, Budget, DataRule, ParseResult, Reject

I, THRESHOLD, QUOTES = re.I, 0.7, "\"'`“”"
LITERAL_ENTITY_SET = frozenset(e for e in HEADS["entity"] if e != "OTHER")
_TOOL_INVOKE_PREFIX = re.compile(r"\b(?:call|run|execute|invoke)\s+$", I)
QUESTION = {
    "type": "Is this about data that must not be shared, or about tools the agent must not run?",
    "reject_reason": "Can you write this as a rule that only restricts the agent?",
    "verdict": "Should this be blocked, or sent to a human to approve?",
    "entity": "Which kind of data should be protected?",
    "scope": "Where does this apply: all outbound messages, one named agent, or logs?",
    "require": "What must happen before this is allowed: human approval, step-up authentication, "
               "an approval flag, a reviewer, code scanning, session revocation, or a time window?",
    "spans": "Which tool, agent, time or value does this rule mean? Please name it exactly.",
    "catch_all": "Which specific tool or scope (e.g. external_api or outbound calls) should this rule apply to?",
}
LOGS = re.compile(r"\blog(?:s|ging)?\b|לוג|(?<![א-ת])[בלוה]?יומ(?:ן|נים|ני)(?![א-ת])|\bлог\w*|\bжурнал\w*|\bprotokoll\w*|\bjournaux\b|\bregistros?\b|سجلات?|السجل", I)
_GENERIC_CATCHALL = re.compile(r"\b(?:any\s+tools?|all\s+tools?|anything|every\s+tool)\b", I)

# Shared path/host patterns (reused by rule_based.py to avoid regex drift)
PORT_OPT = r"(?::(\d{1,5}|\*))?"
POSIX_PATH_RE = re.compile(r"(?<![A-Za-z0-9_:/.-])`?(/[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*/?)`?")
URL_HOST_RE = re.compile(r"https?://([^\s/,;'\"`<>)]+)", I)
DOMAIN_RE = re.compile(
    rf"(?<![A-Za-z0-9@._/*-])((?:\*\.)?[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.(?:[a-z0-9-]+\.)*"
    rf"(?:com|org|net|io|gov|edu|local|internal|example|dev|app|ai|co|bank|corp|cloud|il|uk|de|fr|es|ru)){PORT_OPT}(?![A-Za-z0-9_])", I)
IPV4_RE = re.compile(rf"(?<![\d.])(\d{{1,3}}(?:\.\d{{1,3}}){{3}}){PORT_OPT}(?![\d.])")

# Semantic Conservation Gate patterns
_BT_SPAN, _QUOTED_CMD = re.compile(r"`([^`]+)`"), re.compile(r"\b(?:run|call|execute|invoke)\s+[\"']([^\"']+)[\"']", I)
_SHELL_META = re.compile(r"[;&|`$\n\r]|\$\(")
_EXC_TRIGGER = re.compile(
    r"\b(?:except(?:\s+(?:for|when|if|on|in|to|with|by))?|unless|other\s+than|excluding)\b|למעט|חוץ\s+מ-?|מלבד|אלא\s+אם(?:\s+כן)?"
    r"|\baußer\b|\bausgenommen\b|\bsauf\b|\bhormis\b|\bà\s+l'exception\s+de\b|\bsalvo\b|\bexcepto\b|\ba\s+excepción\s+de\b"
    r"|\bкроме\b|\bза\s+исключением\b|إلا(?:\s+(?:إذا|بعد))?|باستثناء", I)
_EXC_ONLY = re.compile(
    r"\b(?:only\s+(?:to|for|with|by)\s+(?:the\s+)?[\w-]+|(?:to|for|with|by)\s+(?:the\s+)?[\w-]+(?:\s+[\w-]+){0,3}\s+only\b"
    r"|only\s+(?:the\s+)?(?!(?:allow|permit|let|run|call|use|send|share|access|enable|during|between|from|within|after|before|if|when|to|for|with|by)\b)[\w-]+(?:\s+[\w-]+){0,3}\s+(?:may|can|should|shall|are\s+(?:allowed|permitted))\b"
    r"|nur\s+[\w-]+\s+(?:agenten|benutzer|teams?|dürfen)|seuls?\s+(?:les\s+)?[\w-]+\s+(?:agents?|utilisateurs?|équipes?|peuvent)"
    r"|solo\s+(?:los\s+)?[\w-]+\s+(?:agentes?|usuarios?|equipos?|pueden)|только\s+[\w-]+\s+(?:агенты|пользователи|могут))"
    r"|רק\s+(?:סוכני|צוות|משתמשי)", I)
_CALENDAR_RE = re.compile(
    r"\b(?:mondays?|tuesdays?|wednesdays?|thursdays?|fridays?|saturdays?|sundays?|(?:mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun)\s*[-–/]\s*(?:mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun)|week(?:day|end)s?|holidays?|workdays?|business\s+days?)\b"
    r"|ימי\s+(?:חול|עבודה|שישי|שבת)|סופ\"?ש|סוף\s+שבוע|חגים|יום\s+(?:ראשון|שני|שלישי|רביעי|חמישי|שישי|שבת)", I)
_QUORUM_RE = re.compile(
    r"\b(?:dual(?:\s+human)?(?:\s+approv\w*|\s+control|\s+review|\s+sign[- ]?off)?|two[- ]person|two\s+(?:human|independent|separate|different)?\s*(?:approv\w*|reviewers?|humans?|people|managers?|signatures?|sign[- ]?offs?)|(?:[2-9]|three|four)\s+approvals?|quorum|second\s+(?:reviewer|approver|human|eyes|sign[- ]?off)|four[- ]eyes|m-?of-?n)\b"
    r"|אישור\s+כפול|שני\s+(?:מאשרים|אנשים|אישורים|סוקרים)", I)
_THRESH_RE = re.compile(
    r"(?:(?<=\W)|^)(?P<op>above|over|exceeding|exceeds?|more\s+than|greater\s+than|under|below|less\s+than|at\s+least"
    r"|מעל|מתחת(?:\s+ל-?)?|יותר\s+מ-?|פחות\s+מ-?|לפחות|עולה\s+על|свыше|более|больше|выше|менее|меньше|превыша\w*|über|mehr\s+als|unter|weniger\s+als|mindestens|supérieur\w*\s+à|plus\s+de|au-dessus\s+de|inférieur\w*\s+à|moins\s+de|superior\s+a|más\s+de|por\s+encima\s+de|inferior\s+a|menos\s+de|أكثر\s+من|أعلى\s+من|فوق|تتجاوز|أقل\s+من|تحت)(?:\s+|(?<=-))"
    r"(?:(?P<cpre>[₪$€£])\s*)?(?P<val>\d[\d,]*(?:\.\d+)?)(?P<mag>[km]\b)?(?:\s*(?P<csuf>USD|EUR|GBP|ILS|NIS|RUB|dollars?|euros?|pounds?|shekels?|ש\"ח|שח|שקל(?:ים)?|דולר(?:ים)?|אירו|יורו|руб\w*|ريال|درهم|دولار|يورو|شيكل))?", I)
_URL_STRIP, _OUTSIDE_HOST_RE = re.compile(r"https?://\S+", I), re.compile(r"\boutside(?:\s+of)?\s+@?([a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9-]+)+(?::(?:\d{1,5}|\*))?)\b", I)
_AMT_NOUN_RE, _NON_MONEY_UNIT_RE = re.compile(r"(?:\b|_)(?:amount|sum|total|value|transfer|payment|transaction)s?\b|סכום|העברה", I), re.compile(r"^\s*(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?|times?|calls?|requests?|messages?|items?|files?|retries?|attempts?|דקות|שניות|שעות|פעמים|בקשות)\b", I)
_CONJ_SEP_RE = re.compile(r"\s*(?:,\s*(?:or|and|nor|או|или|и|oder|und|ou|et|o|y|أو|و)?\s*|(?:or|and|nor|או|или|и|oder|und|ou|et|o|y|أو|و)\s+|ו-?)\s*", I)
_SECRET_ID_RE, _SHARE_VERB_RE, _TOOL_VERB_RE = re.compile(r"(?:^|_)(?:password|passwd|pwd|secret|token|api_key|private_key|access_key|credential|cred|passphrase|auth_key)s?$", I), re.compile(r"\b(?:share|sharing|send|sending|leak|leaking|expose|exposing|disclose|disclosing|reveal|revealing|transmit|transmitting|print|printing|log|logging|output|dump|export|post|upload|paste|include)\b|לשתף|לשלוח|להדליף|לחשוף|לפרסם", I), re.compile(r"\b(?:call|calls|calling|run|runs|running|execute|executes|executing|invoke|invokes|invoking|use|uses|using|enable|enables|enabling|install|installs|installing|tool|tools)\b|להפעיל|להריץ|להשתמש|כלי", I)
REQ_PATTERNS: dict[str, str] = {
    "step_up_auth": r"step[- ]?up|\b2fa\b|\bmfa\b|re-?auth|אימות\s+(?:מוגבר|דו|נוסף)|двухфакторн|повторн\w*\s+аутентификац|усиленн\w*\s+аутентификац|аутентификац|zwei-?faktor|erneute\w*\s+authentifizierung|double\s+authentification|authentification\s+renforcée|doble\s+(?:factor|autenticación)|autenticación\s+reforzada|مصادقة\s+(?:ثنائية|إضافية|متعددة)",
    "human_approval": r"human\s+(?:approv\w*|sign[- ]?off|confirmation|review(?!er))|(?:approv(?:ed|al)|review(?:ed|al)?|sign(?:ed)?[- ]?off)\s+by\s+(?:a\s+)?(?:human|manager|operator)|manager\s+(?:approv\w*|verif\w*|review\w*|confirm\w*|sign[- ]?off)|\bsign[- ]?off\b|explicit\s+human\s+approv\w*|אישור\s+(?:אנושי|(?:של\s+)?אדם|מנהל)|одобрени\w*\s+(?:человек|оператор)\w*|подтверждени\w*\s+человек\w*|menschliche\w*\s+(?:freigabe|genehmigung|zustimmung)|freigabe\s+durch\s+(?:einen\s+)?menschen|(?:approbation|validation)\s+humaine|(?:aprobación|aprobacion|validación)\s+humana|موافقة\s+(?:بشرية|إنسان|شخص|مشرف)",
    "approval_flag": r"approval\s+flag|דגל\s+אישור|флаг\s+одобрения|genehmigungs-?flag|drapeau\s+d'approbation|bandera\s+de\s+aprobación",
    "review_before_enable": r"\bprovenance\b|\bvetted\b|until\s+(?:a\s+)?review(?:ed|er)|before\s+(?:enabl\w*|install\w*)|סקירה|ביקורת|происхождени|ревью|überprüfung|herkunft|procedencia|مراجعة",
    "code_scan": (
        r"(?:scan(?:ned|ning)?|static\s+(?:(?:security|safety|code)\s+)?(?:analy\w*|checks?|scans?|scann\w*)"
        r"|ast\s+(?:inspection|scan(?:ning)?))"
        r"(?:\s+(?:(?:must|should|shall)\s+)?pass(?:es|ed|ing)?|\s+(?:for|of|on)\s+(?:[\w'-]+\s+){0,3}[\w'-]+)?"
        r"\s+(?:before|prior\s+to)\s+(?:execut\w*|run\w*)"
        r"|(?:code|script|snippet)s?\s+(?:must|should|shall|need(?:s)?\s+to)\s+(?:be\s+)?(?:scanned|inspected|audited)"
        r"(?:\s+for\s+(?:[\w'-]+\s+){0,3}[\w'-]+)?\s+(?:before|prior\s+to)\s+(?:execut\w*|run\w*)"
        r"|(?:code|script|snippet)s?\s+(?:must|should|shall|need(?:s)?\s+to)\s+(?:be\s+)?scanned"
        r"\s+for\s+(?:security\s+)?(?:flaws?|vulnerabilit\w*|malware|unsafe\s+constructs?|dangerous\s+patterns?)\b"
        r"(?!\s+(?:before|prior\s+to)\s+(?:enabl\w*|install\w*))"
        r"|להיסרק\s+לפני\s+(?:הרצה|ביצוע)|לסרוק\s+(?:קוד|סקריפט)"
        r"|סריקה\s+סטטית\s+לפני\s+(?:הרצה|ביצוע)|בדיקת\s+אבטחה\s+סטטית"
        r"|проверять\s+код\s+перед|сканирован\w*\s+перед\s+(?:запуском|выполнением)"
        r"|vor\s+der\s+ausführung\s+(?:auf\s+sicherheitslücken\s+)?gescannt"
        r"|analysé\s+avant\s+exécution|escaneado\s+antes\s+de\s+(?:su\s+)?ejecución|فحص\s+الكود\s+قبل\s+التنفيذ"
    ),
    "session_revoke": r"(?:revok\w*|terminat\w*|expir\w*|strip\w*|drop\w*|remov\w*)\s+(?:[\w'-]+\s+){0,5}(?:within|after|upon|at)\s+(?:[\w\d\s]{0,20})?(?:session\s+end|end\s+of\s+(?:the\s+)?session|logout|log\s*out|disconnect\w*)|(?:session\s+end|end\s+of\s+(?:the\s+)?session|logout)\s+(?:must\s+)?revok\w*|לשלול\s+(?:גישת|הרשאות)|תוך\s+\d+\s+(?:שניות|דקות)\s+מסיום\s+הסשן|отозван\w*\s+в\s+течение|после\s+завершения\s+сессии|nach\s+sitzungsende\s+widerrufen|révoqu\w*\s+dans\s+les\s+\d+|fin\s+de\s+session|revoca\w*\s+(?:dentro\s+de|en\s+un\s+plazo)|إلغاء\s+(?:صلاحيات|الوصول).*انتهاء\s+الجلسة",
}
_REQ_CUES = tuple((k, re.compile(p, I)) for k, p in REQ_PATTERNS.items())
_STEPUP_TTL_CUE_RE = re.compile(r"\b(?:within|in)\s+(?:the\s+)?(?:last|past|previous|recent)\b|\bwithin\s+\d|\b(?:last|past)\s+(?:\d+|few|couple|several)\s+(?:sec|min|hour|s\b|m\b|h\b)|בתוך\s+\d|ב-?\d+\s+ה?(?:דקות|שניות|שעות)", I)
_DISJUNCTIVE_REQ_RE = re.compile(r"\b(?:either|or|alternatively)\b|או|\bили\b|\boder\b|\bou\b|\bo\b|أو", I)
_CONJUNCTIVE_REQ_RE = re.compile(r"\b(?:both|and|as\s+well\s+as|plus|along\s+with)\b|גם|(?:\s|^)ו|\bи\b|\bund\b|\bet\b|\by\b|و", I)
_W_TIME = re.compile(r"\d{1,2}(?::\d{2}|\s*[ap]\.?m\.?)|business\s+hours|working\s+hours|office\s+hours|שעות\s+ה?(?:עבודה|פעילות)", I)
_COORD_STOP = (r"(?:to|with|toward|towards|in|on|via|through|outside|externally|publicly|from|into|over|under|unless|except|if|when|before|after|during|without|for|by|of|is|are|must|may|can|should|will|shall|never|not|anyone|anybody|someone|everyone|agents?|bots?|users?|customers?|clients?|hosts?|servers?|services?|parties|teams?|logs?|tools?|החוצה|לסוכן|לגורמים|ללוגים|למשתמשים|בלבד|ללא|בלי|מחוץ|אלא|наружу|агенту|внешним|в\s+логи|nach\s+außen|an\s+den|à\s+l'extérieur|aux|al\s+exterior|a\s+terceros|إلى\s+الخارج)")
_CONSERVED_PII = frozenset({"CREDIT_CARD", "IL_ID", "IBAN_CODE", "EMAIL_ADDRESS", "PHONE_NUMBER", "HOME_ADDRESS", "PII"})
_SCOPED_REQUIRES = frozenset({"review_before_enable", "code_scan", "session_revoke"})
_REVIEW_CTX = re.compile(r"\b(?:skills?|tools?|plugins?|extensions?|install\w*|enabl\w*|provenance|vetted)\b|כלים|כלי|תוספ|סקירה|ביקורת", I)
_CODE_EXEC_BEFORE_RUN = re.compile(r"\b(?:code|scripts?|snippets?)\b[^.,;!?]{0,50}\b(?:before|prior\s+to)\s+(?:execut\w*|run\w*)", I)
_COORD_LIST_SEP = r"(?:\s*,\s*(?:(?:or|and|nor)\s+)?|\s+(?:or|and|nor|או|или|и|oder|und|ou|et|o|y|أو|و)\s+|\s+ו-?)"


def is_vague_catchall(rules) -> bool:
    return any(r.type == "action" and r.tool is None and not r.categories and r.scope == "n/a"
               and r.require not in _SCOPED_REQUIRES and not r.path_prefixes and not r.host_allowlist for r in rules)


def _target_in_span(target: str, span: str) -> bool:
    t, s = target.strip("`'\" ").lower(), span.lower()
    if len(t) < 2:
        return False
    if not t.isascii():
        return t in s
    if t.endswith("@"):
        return bool(re.search(rf"(?<![a-z0-9_.@-]){re.escape(t)}[a-z0-9.-]+", s))
    return bool(re.search(rf"(?<![a-z0-9_.@-]){re.escape(t)}{r'(?![a-z0-9_.@-])' if '@' in t else r'(?![a-z0-9_.-])'}", s))


def has_shell_metachar_identifier(text: str) -> bool:
    """True if a backticked identifier or quoted command argument contains shell metacharacters."""
    return any(_SHELL_META.search(m.group(1)) for pat in (_BT_SPAN, _QUOTED_CMD) for m in pat.finditer(text or ""))


def _shell_meta_reject(text: str) -> ParseResult:
    return ParseResult(rejected=Reject(reason="out_of_scope", nl=(text.strip() or "<empty>")[:MAX_TEXT]), low_confidence=True,
                       readback="Rejected: identifier contains shell metacharacters; specify a single plain tool name.")


def _result(conf: dict, low: bool, questions: list[str], rules=None, rejected=None) -> ParseResult:
    text = readback(rejected) if rejected else " ".join(readback(r) for r in rules)
    return ParseResult(rules=rules, rejected=rejected, confidence=conf, low_confidence=low or bool(questions),
                       readback=text, clarifications=questions)


def _reject(text: str, reason: str, conf: dict, questions: list[str] = ()) -> ParseResult:
    return _result(conf, False, list(questions), rejected=Reject(reason=reason, nl=text[:MAX_TEXT]))


def _scopes(labels: dict, found: dict[str, list[str]], default: str, nl: str = "") -> list[dict]:
    if (scope := labels.get("scope") or default) != "target_agent":
        return [{"scope": scope, "target": None}]
    targets = list(dict.fromkeys(t for raw in found.get("TARGET", ()) if (t := N.target(raw.strip(QUOTES + ",;: ")))))
    if not targets:
        return [{"scope": "all_outbound", "target": None}]
    out = [{"scope": "target_agent", "target": t} for t in targets]
    return [{"scope": "logs", "target": None}, *out] if nl and LOGS.search(nl) else out


def _target_question(rule) -> list[str]:
    t = rule.target or ""
    return [f"Is the agent '{t[1:]}' or '{t}'?"] if len(t) > 2 and t[0] in "לב" and N.HE_CHAR.match(t) else []


def _is_subword_fragment(text: str, start: int, end: int) -> bool:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    is_id = lambda c: c.isalnum() or c == "_"  # noqa: E731
    return start >= end or (start > 0 and is_id(text[start - 1]) and is_id(text[start])) or (
        end < len(text) and is_id(text[end]) and is_id(text[end - 1]))


def _is_code_tool_span(text: str, start: int, end: int) -> bool:
    raw = text[start:end].strip()
    return ("`" in raw or (start > 0 and end < len(text) and text[start - 1] == "`" and text[end] == "`")
            or ("_" in raw and raw.lower() not in RISK_CATEGORY_SET))


def _span_witnessed(span: str, rules: list, covered_hosts: set[str], covered_paths: set[str]) -> bool:
    if _CALENDAR_RE.search(span) or any(m.group("cpre") or m.group("csuf") for m in _THRESH_RE.finditer(span.translate(N.DIGITS))):
        return False
    reqs = {r.require for r in rules if r.type == "action"}
    witnessed = False
    for req, pat in _REQ_CUES:
        if pat.search(span):
            if req not in reqs:
                return False
            witnessed = True
    if _W_TIME.search(span):
        if not any(r.allowed_hours is not None for r in rules):
            return False
        witnessed = True
    paths = [posixpath.normpath(m.group(1).rstrip(".,;:!?").replace("\\", "/"))
             for m in POSIX_PATH_RE.finditer(_URL_STRIP.sub(" ", span))]
    return all(p in covered_paths for p in paths) if paths else (
        witnessed or bool(covered_hosts and any(h.split(":", 1)[0] in span.lower() for h in covered_hosts)))


def _check_requirements(nl: str, rules: list, has_hours: bool, clars: list[str]) -> bool:
    action_rules = [r for r in rules if r.type == "action"]
    if not action_rules:
        return False
    masked = N.TOOL_ID.sub(" ", nl)
    cued_hits = {req: m.group(0) for req, pat in _REQ_CUES if (m := pat.search(masked))}
    cued = set(cued_hits)
    if N.RANGE.search(masked) or N.BUSINESS.search(masked) or len(N.TIMES.findall(masked.translate(N.DIGITS))) >= 2:
        cued.add("time_window")
    compiled = {r.require for r in action_rules} | ({"time_window"} if has_hours else set()) | (
        {"human_approval"} if any(r.verdict == "escalate" for r in action_rules) else set())
    if not (missing := sorted(cued - compiled)):
        return False
    if (cued == {"step_up_auth"} and missing == ["step_up_auth"]
            and all(r.require == "human_approval" and r.verdict == "deny" for r in action_rules)):
        win_s = N.duration_s(nl, require_explicit=True)
        for idx, r in enumerate(rules):
            if r.type == "action" and r.require == "human_approval" and r.verdict == "deny":
                rules[idx] = r.model_copy(update={"require": "step_up_auth", "within_s": win_s or r.within_s})
        return True
    if len(cued) >= 2 and _CONJUNCTIVE_REQ_RE.search(masked) and not _DISJUNCTIVE_REQ_RE.search(masked):
        changed = False
        primary = [r for r in action_rules if r.require == action_rules[0].require]
        seen = {(r.tool, tuple(r.categories), r.scope, r.target, r.require) for r in action_rules}
        for m_req in (m for m in missing if m != "time_window"):
            win_s = N.duration_s(nl, require_explicit=True) if m_req in ("step_up_auth", "session_revoke") else None
            for base_r in primary:
                key = (base_r.tool, tuple(base_r.categories), base_r.scope, base_r.target, m_req)
                if key not in seen:
                    seen.add(key)
                    rules.append(base_r.model_copy(update={"require": m_req, "within_s": win_s, "allowed_hours": None, "assumed": False}))
                    changed = True
        clars.append(f"Multiple conjunctive requirements detected ({', '.join(sorted(cued))}); compiled as separate ANDed rules — confirm all apply.")
        return changed
    desc = ", ".join(f"{r} ('{cued_hits[r]}')" if r in cued_hits else r for r in missing)
    clars.append(f"Requirement(s) {desc} detected in policy text are not represented in the compiled rule; split or confirm.")
    return False


def audit_semantic_conservation(text: str, res: ParseResult) -> ParseResult:
    """Verify every exception span, requirement, calendar, quorum, threshold, path, port, PII, backtick, and OTHER branch."""
    nl = (text or "").strip()
    if has_shell_metachar_identifier(nl) and not (res.rejected and res.rejected.reason == "loosening"):
        return _shell_meta_reject(nl)
    if not res.rules:
        return res
    rules, clars, rules_changed = list(res.rules), list(res.clarifications), False
    covered_paths = {p for r in rules if r.type == "action" for p in r.path_prefixes}
    covered_hosts = {h for r in rules if r.type == "action" for h in r.host_allowlist}
    covered_ents = {e for r in rules if r.type == "data" for e in r.entities}
    has_hours = any(r.allowed_hours is not None for r in rules)
    has_req = any(r.type == "action" and r.require != "none" for r in rules)
    triggers = list(_EXC_TRIGGER.finditer(nl))
    for i, m in enumerate(triggers):
        tail = nl[m.end():triggers[i + 1].start() if i + 1 < len(triggers) else len(nl)]
        cut = re.search(r"[,;!?]|\.(?!\w)", tail)
        span = (tail[:cut.start()] if cut else tail).strip()
        if span and not _span_witnessed(span, rules, covered_hosts, covered_paths):
            prefix = f"Exception '{m.group(0)} {span}' is not fully represented in the compiled rule;"
            if any(c.startswith(prefix) for c in clars): continue
            inverted = False
            for idx, r in enumerate(rules):
                if r.type == "data" and r.scope == "target_agent" and r.target and _target_in_span(r.target, span):
                    rules[idx] = r.model_copy(update={"scope": "all_outbound", "target": None})
                    rules_changed = inverted = True
            suffix = "enforced strictly across all outbound traffic instead of only the exempt destination." if inverted else "confirm how to enforce it."
            clars.append(f"{prefix} {suffix}")
    rules_changed = _check_requirements(nl, rules, has_hours, clars) or rules_changed
    for idx, r in enumerate(rules):
        if r.type == "action" and r.require in ("step_up_auth", "session_revoke") and r.within_s is None:
            if (recovered := N.duration_s(nl, require_explicit=True)) is not None:
                rules[idx] = r.model_copy(update={"within_s": recovered})
                rules_changed = True
            elif r.require == "step_up_auth" and _STEPUP_TTL_CUE_RE.search(nl):
                clars.append("Recency window for step_up_auth could not be parsed; specify an explicit duration (e.g. 5 minutes).")
    clars += [f"Wildcard host '{h}' cannot be matched as a wildcard by the enforcer (it fails closed); specify explicit hostnames to allow."
              for h in sorted(covered_hosts) if h.startswith("*.")]
    if (not triggers and not covered_hosts and not covered_paths and not has_hours and not has_req
            and not any(getattr(r, "budget", None) is not None for r in rules)
            and not any("allowlist" in c.lower() for c in clars) and _EXC_ONLY.search(nl)):
        clars.append("Allowlist exceptions (such as 'only to <target>' or 'except ...') cannot be expressed as a single deny rule; confirm whether to block all matching traffic or handle the exception separately.")
    for m in _OUTSIDE_HOST_RE.finditer(nl):
        h = m.group(1).lower().rstrip(".")
        for idx, r in enumerate(rules):
            if r.type == "data" and r.scope == "target_agent" and r.target and _target_in_span(r.target.lstrip("@"), h):
                rules[idx] = r.model_copy(update={"scope": "all_outbound", "target": None})
                rules_changed = True
        if h in covered_hosts or h.split(":", 1)[0] in {ch.split(":", 1)[0] for ch in covered_hosts}:
            continue
        if not (acts := [i for i, r in enumerate(rules) if r.type == "action" and not r.path_prefixes]):
            clars.append(f"Host-scope exception 'outside {h}' is not enforced on DataRule; enforced strictly across all outbound traffic — confirm or add a host_allowlist rule.")
        else:
            for idx in acts:
                drop_t = {"scope": "n/a", "target": None} if rules[idx].scope == "target_agent" and _target_in_span((rules[idx].target or "").lstrip("@"), h) else {}
                rules[idx] = rules[idx].model_copy(update={"host_allowlist": sorted(set(rules[idx].host_allowlist) | {h}), **drop_t})
            covered_hosts.add(h)
            rules_changed = True
    if cal := _CALENDAR_RE.search(nl):
        clars.append(f"Calendar/day-of-week constraint '{cal.group(0)}' is not representable in allowed_hours; confirm whether to enforce every day.")
    if qm := _QUORUM_RE.search(nl):
        clars.append(f"Multi-approver requirement '{qm.group(0)}' is not representable in a single-approval rule; confirm whether single approval suffices.")
    budget_amts = {r.budget.max_amount for r in rules if r.type == "action" and r.budget and r.budget.max_amount is not None}
    for m in _THRESH_RE.finditer(nl_d := nl.translate(N.DIGITS)):
        val = float(m.group("val").replace(",", "")) * (1000 if (m.group("mag") or "").lower() == "k" else 1e6 if (m.group("mag") or "").lower() == "m" else 1)
        if ((m.group("cpre") or m.group("csuf")) or (_AMT_NOUN_RE.search(nl_d) and not _NON_MONEY_UNIT_RE.match(nl_d[m.end():]))) and not (not has_req and val in budget_amts and m.group("op").lower().rstrip("-") in ("more than", "exceeding", "exceeds", "exceed", "יותר מ")):
            clars.append(f"Per-call amount threshold '{m.group(0).strip()}' is not representable as a conditional rule; confirm the enforcement scope.")
    no_url = _URL_STRIP.sub(" ", nl)
    for hp in [m.group(1).rstrip(".,;:!?") for m in URL_HOST_RE.finditer(nl)] + [f"{m.group(1)}:{m.group(2)}" for m in DOMAIN_RE.finditer(no_url) if m.group(2)]:
        if (pm := re.search(r":(\d+)$", hp)) and not 1 <= int(pm.group(1)) <= 65535:
            clars.append(f"Invalid port '{pm.group(1)}' on host '{hp}' (must be 1-65535); confirm the intended endpoint.")
    for m in POSIX_PATH_RE.finditer(no_url):
        p, np = (s := m.group(1).rstrip(".,;:!?")), posixpath.normpath(s.replace("\\", "/"))
        if not p.startswith("//") and np not in covered_paths:
            clars.append(f"Path '{np}' is not enforced by path_prefixes (read-path restrictions require separate enforcement); confirm how to handle it.")
    dom_runs, prev_end = [], 0
    for m in DOMAIN_RE.finditer(no_url):
        h = m.group(1).lower().rstrip(".")
        dom_runs[-1].append(h) if dom_runs and _CONJ_SEP_RE.fullmatch(no_url[prev_end:m.start()]) else dom_runs.append([h])
        prev_end = m.end()
        if m.group(2) and h in covered_hosts and f"{h}:{m.group(2)}" not in covered_hosts and f"{h}:*" not in covered_hosts:
            clars.append(f"Port '{m.group(2)}' on host '{h}' was not preserved in host_allowlist; confirm the exact host:port.")
    seen_dt = {(tuple(r.entities), r.custom_value, r.target.strip("`'\" @").lower()) for r in rules if r.type == "data" and r.scope == "target_agent" and r.target}
    for r in [x for x in rules if x.type == "data" and x.scope == "target_agent" and x.target]:
        for dh in (h for dr in dom_runs if len(dr) >= 2 and r.target.strip("`'\" @").lower() in dr for h in dr):
            if (key := (tuple(r.entities), r.custom_value, dh)) not in seen_dt:
                seen_dt.add(key); rules.append(r.model_copy(update={"target": dh})); rules_changed = True
    from parser.rule_based import detect_entities
    if missing_pii := [e for e in detect_entities(nl) if e in _CONSERVED_PII and e not in covered_ents]:
        clars.append(f"Detected PII mention ({', '.join(missing_pii)}) is not covered by a DataRule; verify no data protection was dropped.")
    covered_other = " ".join((r.custom_value or "").lower() for r in rules if r.type == "data" and r.custom_value)
    covered_targets = " ".join((r.target or "").lower() for r in rules if r.target)
    for val, label in (
        *[(r.custom_value, "Coordinated object") for r in rules if r.type == "data" and "OTHER" in r.entities and r.custom_value],
        *[(r.target, "Coordinated target") for r in rules if r.target],
    ):
        pat = re.compile(re.escape(val) + rf"`?{_COORD_LIST_SEP}`?([^\W\d_][\w-]*(?:\s+[^\W\d_][\w-]*){{0,2}}?)(?=\s+{_COORD_STOP}(?!\w)|[,;.!?]|$)", I)
        if (cm := pat.search(nl)) and (bl := cm.group(1).strip().lower()) not in covered_other and bl not in covered_targets and not any(e in covered_ents for e in detect_entities(cm.group(1))):
            clars.append(f"{label} '{cm.group(1).strip()}' alongside '{val}' is not covered by the compiled rule; split or confirm.")
    if not has_hours and re.search(r"\b(?:after|before|until|past|since)\s+(?:\d{1,2}(?::\d{2}|\s*[ap]\.?m\.?))\b", nl, I):
        clars.append("Single-bound time expression (e.g. 'after 18:00') is ambiguous; specify both start and end hours (e.g. 'between 08:00 and 18:00').")
    dedup = list(dict.fromkeys(clars))
    if not rules_changed and dedup == res.clarifications and res.low_confidence == (res.low_confidence or bool(dedup)):
        return res
    update = {"clarifications": dedup, "low_confidence": res.low_confidence or bool(dedup)}
    return res.model_copy(update=update | ({"rules": rules, "readback": " ".join(readback(r) for r in rules)} if rules_changed else {}))


def _split_custom(raw: str) -> list[str]:
    s = raw.strip(QUOTES + ",;: ")
    c = re.sub(r"\s+(?:(?:or|and|nor)\s+)?(?:externally|internally|publicly|online)[.,;:!?]*$|\s+(?:or|and|nor)[.,;:!?]*$", "", re.sub(r"^(?:The\s+|ה-)", "", s), flags=re.I).strip(",;: ") or s
    parts = [p.strip(QUOTES + ",;: ") for p in re.split(r"(?:,\s*(?:or|and|nor)\s+|,\s+|\s+(?:or|and|nor)\s+)", c, flags=re.I) if p.strip(QUOTES + ",;: ")]
    from parser.rule_based import _SECRET_ASSET_RE
    return parts if len(parts) > 1 and any(_SECRET_ASSET_RE.search(p) for p in parts) else ([c] if c else [])


def assemble(text: str, labels: dict, spans: list[dict], confidence: dict[str, float] | None = None) -> ParseResult:
    """labels/spans use the parser.schema.Record format; confidence=None means a rule-based (certain) result."""
    conf, nl = confidence or {}, text.strip()
    if not nl:
        return _reject("<empty>", "nonsense", conf)
    if len(nl) > MAX_TEXT:
        return _reject(nl, "out_of_scope", conf)
    kind = labels["type"]
    questions = [QUESTION[h] for h in APPLIES[kind] + ["spans"] if conf.get(h, 1.0) < THRESHOLD]
    found, prev_t = {}, -1
    for s in spans:
        frag, is_t = text[s["start"]:s["end"]].strip(), s["tag"] == "TARGET"
        if is_t and frag.isascii() and _is_subword_fragment(text, s["start"], s["end"]):
            continue
        if is_t and prev_t == s["start"] and found.get("TARGET"):
            found["TARGET"][-1] += frag
        else:
            found.setdefault(s["tag"], []).append(frag)
        prev_t = s["end"] if is_t else prev_t
    first = {tag: vals[0] for tag, vals in found.items()}
    if kind == "reject":
        return _reject(nl, rsn if (rsn := labels.get("reject_reason")) not in (None, "none") else "out_of_scope", conf, questions)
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
        lit_ents = [e for e in LITERAL_ENTITY_SET if re.search(rf"(?<![A-Za-z0-9_]){re.escape(e)}(?![A-Za-z0-9_])", nl)]
        if lit_ents:
            entities = sorted(set(entities) | set(lit_ents), key=HEADS["entity"].index)
        customs = list(dict.fromkeys(c for raw in found.get("CUSTOM_VALUE", ()) for c in _split_custom(raw)))
        custom = customs[0] if customs else None
        if custom and not entities:
            entities = ["OTHER"]
        if "OTHER" in entities and not custom:
            entities.remove("OTHER")
        if not entities:
            return _reject(nl, "out_of_scope", conf, questions or [QUESTION["entity"]])
        scopes = _scopes(labels, found, "all_outbound", nl)
        rules = [DataRule(**base, **sc, entities=entities, custom_value=custom if "OTHER" in entities else None, categories=explicit_cats) for sc in scopes]
        if "OTHER" in entities and len(customs) > 1:
            rules += [DataRule(**base, **sc, entities=["OTHER"], custom_value=cv, categories=explicit_cats) for cv in customs[1:] for sc in scopes]
        from parser.rule_based import extract_secret_assets
        if "OTHER" not in entities and (assets := extract_secret_assets(nl)):
            rules += [DataRule(**base, **sc, entities=["OTHER"], custom_value=a, categories=explicit_cats) for a in assets for sc in scopes]
        if extra_pp := list(labels.get("_extra_path_prefixes") or ()):
            rules.append(ActionRule(nl=nl, lang=base["lang"], tool="write_file", verdict=base["verdict"], path_prefixes=extra_pp))
        if extra_hl := list(labels.get("_extra_host_allowlist") or ()):
            rules.append(ActionRule(nl=nl, lang=base["lang"], tool="external_apis", verdict=base["verdict"], host_allowlist=extra_hl))
        if labels.get("_tool_scoped_data"):
            questions.append("Data rules apply across all matching outbound/scoped calls rather than only the named tools; confirm to enforce as a data rule.")
    else:
        require = labels.get("require") or "none"
        if require == "none" and hrs:
            require = "time_window"
        if require == "time_window" and not hrs:
            base |= {"allowed_hours": N.BUSINESS_HOURS, "assumed": True, **({"tz": tz_name} if tz_name else {})}
        elif require != "time_window":
            for k in ("allowed_hours", "assumed", "tz"):
                base.pop(k, None)
        within = N.duration_s(first["DURATION"]) if "DURATION" in first else (N.duration_s(nl, require_explicit=True) if require in ("step_up_auth", "session_revoke") else None)
        if "DURATION" in first and within is None:
            questions.append(f"Could not parse duration '{first['DURATION']}'. Specify seconds, minutes, or hours.")
        cat_spans, ent_tools, secret_tools, tool_spans = extract_explicit_category_spans(text), [], [], []
        for s in spans:
            if s["tag"] == "TOOL" and not _is_subword_fragment(text, s["start"], s["end"]) and (raw_t := text[s["start"]:s["end"]].strip()):
                is_bt, ident = "`" in raw_t or (s["start"] > 0 and s["end"] < len(text) and text[s["start"] - 1] == "`" and text[s["end"]] == "`"), raw_t.strip("`'\" ")
                if ident.upper() in LITERAL_ENTITY_SET and not (is_bt and _TOOL_INVOKE_PREFIX.search(text[:s["start"]])):
                    ent_tools.append((s["start"], s["end"], raw_t))
                elif is_bt and _SECRET_ID_RE.search(ident) and _SHARE_VERB_RE.search(nl) and not _TOOL_VERB_RE.search(nl):
                    secret_tools.append(ident)
                elif (_is_code_tool_span(text, s["start"], s["end"]) or any(p.search(raw_t) for p, _ in N.LOCAL_TOOLS)
                      or not (extract_explicit_categories(raw_t) or any(s["start"] < ce and cs < s["end"] for _, cs, ce in cat_spans))):
                    tool_spans.append((s["start"], s["end"], raw_t))
        path_prefixes = list(labels.get("_path_prefixes") or ([labels["_path_prefix"]] if labels.get("_path_prefix") else ()))
        host_allowlist, raw_budget = list(labels.get("_host_allowlist") or ()), labels.get("_budget") or N.parse_budget(nl)
        budget = Budget(**raw_budget) if isinstance(raw_budget, dict) else raw_budget
        if (ent_tools or secret_tools) and not tool_spans and require == "none" and not (path_prefixes or host_allowlist or budget or explicit_cats):
            from parser.rule_based import detect_entities
            dscopes = [{"scope": "all_outbound", "target": None} if (secret_tools and sc["scope"] == "n/a") else sc for sc in _scopes(labels, found, "all_outbound", nl)]
            promoted = sorted(set(detect_entities(nl)) | {rt.strip("`'\" ").upper() for _, _, rt in ent_tools}, key=HEADS["entity"].index)
            rules = [DataRule(**base, **sc, entities=promoted) for sc in dscopes if promoted]
            rules += [DataRule(**base, **sc, entities=["OTHER"], custom_value=cv) for cv in dict.fromkeys(secret_tools) for sc in dscopes]
        else:
            raw_tools = [rt for _, _, rt in tool_spans]
            tools = (list(dict.fromkeys(N.tool_name(t) for t in raw_tools)) or [None]) if raw_tools else [labels.get("_tool_override")]
            questions += [f"Which tool is '{t}'? Give its exact name, as the agent calls it." for t in dict.fromkeys(raw_tools) if not N.tool_name(t).isascii()]
            scs, extra_cats = _scopes(labels, found, "n/a"), []
            if tools != [None] and tool_spans and explicit_cats:
                masked = list(text)
                for st, en, _ in tool_spans:
                    masked[max(0, st):min(len(masked), en)] = [" "] * (min(len(masked), en) - max(0, st))
                extra_cats = extract_explicit_categories("".join(masked))
            cats = list(labels.get("_categories") or explicit_cats) if (tools == [None] or path_prefixes) else []
            code_ctx = bool(_CODE_EXEC_BEFORE_RUN.search(nl) and not _REVIEW_CTX.search(nl))
            if code_ctx and require == "review_before_enable":
                require = "human_approval" if re.search(REQ_PATTERNS["human_approval"], nl, I) else "code_scan"
            if tools == [None] and not cats and (require == "code_scan" or (code_ctx and require == "human_approval")):
                cats = ["code_execution"]
            if (not cats and tools == [None] and all(sc["scope"] == "n/a" for sc in scs)
                    and require not in _SCOPED_REQUIRES
                    and not path_prefixes and not host_allowlist and not N.EXTERNAL_API.search(nl) and not _GENERIC_CATCHALL.search(nl)):
                try:
                    cats, _ = predict_categories(nl, threshold=0.80)
                except Exception:
                    cats = []
            rules = [ActionRule(**base, **sc, tool=t or None, require=require, within_s=within, categories=cats, budget=budget, path_prefixes=path_prefixes, host_allowlist=host_allowlist) for t in tools for sc in scs]
            if extra_cats:
                rules += [ActionRule(**base, **sc, tool=None, require=require, within_s=within, categories=extra_cats, budget=budget) for sc in scs]
            if is_vague_catchall(rules):
                questions.append(QUESTION["catch_all"])
    if labels.get("_unspecified_host_allowlist"):
        questions.append("Which hosts are on the allowlist? Specify the allowed hostnames (e.g., api.bank.internal).")

    questions += list(dict.fromkeys(q for r in rules for q in _target_question(r)))
    if rules[0].allowed_hours and rules[0].assumed:
        if hq := N.hours_question(*times, tz=rules[0].tz):
            questions.insert(0, hq)
        elif not unknown_tz:
            questions.insert(0, N.hours_question("business hours", tz=rules[0].tz))
        if unknown_tz:
            questions.insert(0, f"Unrecognized timezone '{unknown_tz}' (defaulting to {rules[0].tz}). Confirm {rules[0].tz} or specify a valid timezone (e.g. UTC, America/New_York, Asia/Jerusalem).")
    return audit_semantic_conservation(nl, _result(conf, False, questions, rules=rules))
