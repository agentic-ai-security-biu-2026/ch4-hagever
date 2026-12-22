"""From a law to its clauses and back: cut the text, compile each clause alone, and join the results.

compile_law() is the way for every proposer. It takes the function that compiles one clause as a parameter, so the
word rules and the neural model share the veto, the cuts and the join. No clause can hide behind another: one that
loosens refuses the law, and one that gives no rule becomes a question to the administrator.

The cuts need to know which words name a tool, so the span patterns are here too, and rule_based.py uses them.
"""
import re

from parser import normalize as N
from parser.account import account, question
from parser.boundaries import _drop_tools_in_paths, extract_path_prefixes, has_arg_constraint
from parser.categories import RISK_CATEGORY_SET, category_cues
from parser.conservation import _COVERED
from parser.guards import _oos_reject, _shell_meta_reject, has_shell_metachar_identifier
from parser.lexicon import LEXICON, alternatives
from parser.loosening import REQUIRE, affirmative_directive_reject, loosening_veto
from parser.mentions import (
    _SECRET_ASSET_RE,
    CLAUSE_RX,
    DOMAIN_RE,
    ENTITY,
    IPV4_RE,
    POSIX_PATH_RE,
    URL_HOST_RE,
    _analyze_hosts,
    detect_entities,
)
from parser.normalize import sanitize
from parser.predicate import (
    excepted_receivers,
    is_negated,
    missing_control,
    names_everyone,
    orders_tool,
    own_order,
    places,
    receivers,
    refers_back,
    unclear_receiver,
    unread_words,
    without_contrast,
    without_receivers,
    without_reference,
    words,
)
from parser.readback import REJECT, readback
from parser.schema import MAX_TEXT, Clause, ParseResult, Reject

I = re.IGNORECASE
_CLAUSE_PATTERNS, _MSG = LEXICON["clause_patterns"], LEXICON["clause_messages"]
_RAW_SPANS = [tuple(x) for x in LEXICON["span_patterns"]]
_RAW_SPANS.insert(LEXICON["external_api_span_position"], ("TOOL", "(?i)" + N.EXTERNAL_API.pattern, 0))
SPANS = [(tag, re.compile(p), g) for tag, p, g in _RAW_SPANS]  # case-sensitive: tools are lowercase
CUSTOM = [re.compile(_CLAUSE_PATTERNS["CUSTOM_EN"], I), re.compile(_CLAUSE_PATTERNS["CUSTOM_HE"])]


def _span_start(span: dict) -> int:
    return span["start"]


def _coordinated_target_spans(text: str, taken: set[int]) -> list[dict]:
    """The names in a list of receivers ("agents A, B or C"). Adds their characters to `taken`."""
    found = []
    for m in CLAUSE_RX["COORD_TARGET"].finditer(text):
        for im in re.finditer(r"`?([\w-]+)`?", m.group(1)):
            if im.group(1).lower() not in ("or", "and"):
                taken.update(range(m.start(1) + im.start(0), m.start(1) + im.end(0)))
                found.append({"start": m.start(1) + im.start(1), "end": m.start(1) + im.end(1), "tag": "TARGET"})
    return found


def _pattern_spans(text: str, taken: set[int]) -> list[dict]:
    """What the span patterns find, in their order: the first pattern that takes a character keeps it."""
    found = []
    for tag, pat, g in SPANS:
        for m in pat.finditer(text):
            s, e = m.span(g)
            raw_t = text[s:e].strip()
            bt = s > 0 and e < len(text) and text[s - 1] == "`" and text[e] == "`"
            if not taken.isdisjoint(range(s, e)) or (tag == "TOOL" and not bt and raw_t.lower() in RISK_CATEGORY_SET):
                continue
            taken.update(range(s, e))
            found.append({"start": s, "end": e, "tag": tag})
    return found


def _tool_phrase_span(text: str, taken: set[int]) -> dict | None:
    """The first phrase that means a known tool ("send an email"), widened to whole words."""
    for pat, _ in N.LOCAL_TOOLS:
        m = pat.search(text)
        if not m:
            continue
        st, en = m.start(), m.end()
        while st > 0 and text[st - 1].isalnum():
            st -= 1
        while en < len(text) and text[en].isalnum():
            en += 1
        if taken.isdisjoint(range(st, en)):
            return {"start": st, "end": en, "tag": "TOOL"}
    return None


def _spans(text):
    """Where the text names a receiver, a tool, a time or a duration. A tool phrase counts when no tool has a name."""
    taken: set[int] = set()
    found = _coordinated_target_spans(text, taken)
    found += _pattern_spans(text, taken)
    if not any(x["tag"] == "TOOL" for x in found) and not N.HE_CHAR.search(text):
        phrase = _tool_phrase_span(text, taken)
        found += [phrase] if phrase else []
    _drop_tools_in_paths(text, found)
    return sorted(found, key=_span_start)


_CLAUSE_END = re.compile(r"`[^`]*`|(?P<stop>(?<!\s)[.!?]+(?=\s)|[;؛\n]+)")
_ABBREVIATION = re.compile(r"(?:\b(?:e\.g|i\.e|a\.m|p\.m|vs|approx|incl|z\.\s?b|p\.\s?ej|т\.\s?е)|\d)\.$", I)
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_LIMIT_JOIN = re.compile(rf"\s*(?:[,;\u060c]\s*)?(?:{alternatives('account_words', 'LIST_JOIN')})?\s*`?$", I)
_JOIN = rf"(?<!\w)(?:{alternatives('account_words', 'LIST_JOIN')})(?!\w)\s*(?:{words('ALSO')}\s+)?"
_BACKTICKS = re.compile(r"`[^`]*`")
_ORDER_ADVERBS = rf"(?:[\u05d5\u0648]?(?:{alternatives('predicate_words', 'ORDER_ADVERB')})(?!\w)\s*)*"
_ORDER_JOIN = re.compile(  # ", but also", a comma alone, or the "and" that Hebrew and Arabic write before a word
    rf"(?:[,\u060c]\s*)?(?:{words('ORDER_JOIN')}(?!\w)\s*)+{_ORDER_ADVERBS}|[,\u060c]\s*{_ORDER_ADVERBS}"
    rf"|(?<!\w)[\u05d5\u0648]-?(?=\w){_ORDER_ADVERBS}", I)
_ORDER_REACH = 200  # an order starts within so many characters of its clause; this keeps a long list fast
_CUT = re.compile(rf"(?:[,\u060c]\s*)?(?:{_JOIN}"
                  rf"|(?:{words('ALSO')}\s+)?(?={words('NEGATED')}|{words('NOR')}|{words('SAME')}))", I)


def split_laws(raw: str) -> list[str]:
    """One law per sentence or bullet; skips headings and fenced code blocks."""
    raw = re.sub(r"```.*?```", "", raw, flags=re.DOTALL)
    laws = []
    for line in raw.splitlines():
        line = re.sub(r"^\s*(?:[-*+]|\d+[.)])\s+", "", line).strip()
        if not line or line.startswith("#"):
            continue
        laws += [s for s in re.split(r"(?<=[.!?])\s+", line) if s.strip()]
    return laws


def _sentences(text: str) -> list[tuple[str, bool]]:
    """(sentence, ends with ';') pairs, cut at sentence ends, new lines and semicolons outside backticks."""
    parts, start = [], 0
    for m in _CLAUSE_END.finditer(text):
        inside_number = _ABBREVIATION.search(text[:m.end()]) and text[m.end():m.end() + 2].strip()[:1].islower()
        if m["stop"] is None or (m["stop"] == "." and inside_number):
            continue
        parts.append((text[start:m.start()] + m["stop"].strip(";؛\n"), m["stop"][0] in ";؛"))
        start = m.end()
    parts.append((text[start:], False))
    return [(_BULLET.sub("", part).strip(), semi) for part, semi in parts if part.strip(" \t.!?-*•")]


def _is_policy_clause(seg: str) -> bool:
    if not CLAUSE_RX["CLAUSE_DIRECTIVE"].search(seg):
        return False
    return bool(
        any(s["tag"] == "TOOL" for s in _spans(seg))
        or any(p.search(seg) for p, _ in N.LOCAL_TOOLS) or any(p.search(seg) for _, p in ENTITY)
        or any(p.search(seg) for p in CUSTOM) or category_cues(seg) or has_arg_constraint(seg)
        or N.parse_budget(seg) is not None or CLAUSE_RX["REVIEW_SUBJ"].search(seg)
        or URL_HOST_RE.search(seg) or DOMAIN_RE.search(seg) or IPV4_RE.search(seg)
        or CLAUSE_RX["PATH_WRITE_CTX"].search(seg) or CLAUSE_RX["READ_PATH_LIMIT"].search(seg)
        or POSIX_PATH_RE.search(seg)
    )


def _only_modifies(sentence: str, after_semicolon: bool) -> bool:
    """A sentence that completes the one before it: "Unreviewed installs fail closed.", "; however, ..."."""
    if after_semicolon and (CLAUSE_RX["CONTRAST_SEMI"].match(sentence) or CLAUSE_RX["LIST_SEMI"].match(sentence)):
        return True
    names_target = any(s["tag"] == "TOOL" for s in _spans(sentence)) or detect_entities(sentence)
    fails_closed = CLAUSE_RX["FAIL_CLOSED"].search(sentence) and not names_target
    return bool(CLAUSE_RX["CONTINUES"].match(sentence) or fails_closed)


def _name_the_tool(sentence: str, previous: str) -> str:
    """'...; it requires approval': put the one tool of the clause before in place of "it"."""
    names = [previous[s["start"]:s["end"]].strip("`") for s in _spans(previous) if s["tag"] == "TOOL"]
    if len(names) == 1 and not _is_policy_clause(sentence) and any(pat.search(sentence) for _, pat in REQUIRE):
        return CLAUSE_RX["ANAPHOR_IT"].sub(names[0], sentence, count=1)
    return sentence


def split_clauses(text: str) -> list[str]:
    """Cut a law into clauses. Each one is compiled alone, so no clause can hide behind another."""
    clean = (text or "").strip()
    if not clean or len(clean) > MAX_TEXT:
        return [clean] if clean else []
    joined: list[str] = []
    after_semicolon = False
    for sentence, semicolon in _sentences(clean):
        if joined and _only_modifies(sentence, after_semicolon):
            joined[-1] += ("; " if after_semicolon else " ") + sentence
        else:
            sentence = re.sub(r"^(?:and|or)\s+", "", sentence, flags=I) if after_semicolon else sentence
            joined.append(_name_the_tool(sentence, joined[-1]) if after_semicolon and joined else sentence)
        after_semicolon = semicolon
    parts = [part for sentence in joined for clause in _split_and_clauses(sentence) for part in _split_orders(clause)]
    return [clause for part in parts for clause in _split_limits(part)] or [clean]


def _joins(pattern: re.Pattern[str], text: str) -> list[re.Match[str]]:
    """The places where the text can be cut: not inside "between 9:00 and 17:00", and not inside backticks."""
    whole = [m.span() for p in (N.RANGE, _BACKTICKS) for m in p.finditer(text)]
    return [m for m in pattern.finditer(text) if not any(a <= m.start() < b for a, b in whole)]


def _split_and_clauses(seg: str) -> list[str]:
    if not CLAUSE_RX["AND_SEP"].search(seg):
        return [seg]
    cuts = _joins(CLAUSE_RX["AND_SEP"], seg)
    if not cuts:
        return [seg]
    pts = [0, *(x for m in cuts for x in m.span()), len(seg)]
    groups = [[pts[0], pts[1]]]
    for st, en in zip(pts[2::2], pts[3::2], strict=False):
        left, right = seg[groups[-1][0]:groups[-1][1]].strip(), seg[st:en].strip()
        paired = bool(CLAUSE_RX["READ_ALLOW_CLAUSE"].match(left) and extract_path_prefixes(right))
        if _is_policy_clause(left) and _is_policy_clause(right) and not paired:
            groups.append([st, en])
        else:
            groups[-1][1] = en
    return [seg[a:b].strip() for a, b in groups if seg[a:b].strip()]


def _is_about_something(part: str) -> bool:
    """True when a part has an object of its own. "Never send our plans outside" has one that no word list knows."""
    return _names_own_object(part) or bool(places(part) or receivers(part))


def _is_about_data(part: str) -> bool:
    return bool(places(part) or detect_entities(part)) and not orders_tool(part)


def _are_two_orders(head: str, tail: str) -> bool:
    """True for a ban beside a control, and for a ban on data beside a ban on a tool."""
    orders = {own_order(head, is_first=True), own_order(tail, is_first=False)}
    if orders == {"block"}:
        return _is_about_data(head) and orders_tool(tail) or orders_tool(head) and _is_about_data(tail)
    return orders == {"block", "control"} and _is_about_something(head) and _is_about_something(tail)


def _split_orders(clause: str) -> list[str]:
    """Cut "forbid A and require approval for B" into two clauses, so that A does not get the approval of B.

    "Block A and B without approval" stays whole: one order covers both tools.
    """
    for join in _joins(_ORDER_JOIN, clause):
        head, tail = clause[:join.start()], clause[join.end():]
        if own_order(tail[:_ORDER_REACH], is_first=False) and _are_two_orders(head, tail):
            return [head.rstrip(" ,\u060c"), *_split_orders(tail)]
    return [clause]


def _split_limits(clause: str) -> list[str]:
    """"Limit A to 10 calls per day and B to 5000 ILS per day": one clause for each tool with its own limit.

    Tools that share all limits ("A and B to 10 calls per day") stay in one clause.
    """
    tools = [(s["start"], "tool") for s in _spans(clause) if s["tag"] == "TOOL"]
    marks = sorted(tools + [(q.start, "limit") for q in N.quantities(clause) if q.kind in ("money", "number", "calls")])
    kinds = "".join(kind[0] for _, kind in marks)
    if not re.fullmatch(r"(?:t+l+){2,}|(?:l+t+){2,}", kinds) or not any(N.limits(clause)):
        return [clause]
    starts = [marks[m.start()][0] for m in re.finditer(r"t+l+" if kinds[0] == "t" else r"l+t+", kinds)]
    lead, ends = clause[:starts[0]], [*starts[1:], len(clause)]
    parts = [_LIMIT_JOIN.sub("", clause[start:end]) for start, end in zip(starts, ends, strict=True)]
    return [lead + part for part in parts]


def _names_own_object(clause: str) -> bool:
    plain = without_receivers(clause)
    for name in receivers(clause):
        plain = plain.replace(f"`{name}`", " ")
    return bool(detect_entities(plain) or N.TOOL_ID.search(plain) or _SECRET_ASSET_RE.search(plain)
                or any(p.search(plain) for p in CUSTOM))


def _split_reference(clause: str) -> list[str]:
    """Cut before "and do not send them to B" when the words before it forbid some data and name a receiver."""
    for cut in _CUT.finditer(clause) if _CUT.search(clause) and detect_entities(clause) else ():
        head, tail = clause[:cut.start()].rstrip(" ,\u060c"), clause[cut.end():]
        if (refers_back(tail[:200]) and detect_entities(head) and is_negated(head) and receivers(head)
                and receivers(without_reference(tail)) and not _names_own_object(tail)):
            return [head, *_split_reference(tail)]
    return [clause]


def _reference_questions(clause: str, plain: str, names: list[str], named: dict[str, str], is_near: bool) -> list[str]:
    """What is not certain in a clause that refers back. `plain` is the clause without "the same goes for".

    `names` are its receivers, `named` its places, and `is_near` is True when the clause right before it is about data.
    """
    unread = unread_words(plain)
    unclear = unclear_receiver(names, plain) or ("" if names or named or names_everyone(plain) else clause.strip())
    questions = [question("agent_name", unclear)] if unclear else []
    questions += [question("refers", clause.strip())] if not is_near else []
    questions += [question("unexplained", unread)] if unread else []
    questions += [question("place", clause.strip())] if set(named.values()) - {"forbidden"} else []
    return questions


def _reference_receivers(names: list[str], named: dict[str, str], is_wide: bool) -> list[tuple[str, str | None]]:
    """(scope, target) for each forbidden place and each receiver. A wide reference covers every receiver."""
    where = [(scope, None) for scope, state in named.items() if state == "forbidden"]
    where += [("target_agent", name) for name in names if not is_wide]
    return where + ([("all_outbound", None)] if is_wide or not where else [])


def _referring_clause(clause: str, before: list[ParseResult]) -> ParseResult | None:
    """"Do not send them to B", "the same for B": the data rules of the clause before it, with the receiver B.

    What is not certain is a question, and the rule then covers every receiver. None when the clause has an object
    of its own, or when no clause before it is about data.
    """
    data = [[rule for rule in result.rules or () if rule.type == "data"] for result in before]
    earlier = next((rules for rules in reversed(data) if rules), None)
    kind = refers_back(clause) if earlier else ""
    if not kind or _names_own_object(clause):
        return None
    plain = without_reference(clause)
    names, named = receivers(plain), places(clause)
    is_near = bool(data[-1]) and len(data[-1]) == len(before[-1].rules or ())
    questions = _reference_questions(clause, plain, names, named, is_near)
    where = _reference_receivers(names, named, is_wide=bool(questions or excepted_receivers(clause)))
    rules = []
    for rule in earlier:
        change = {} if kind == "same" else {"verdict": "deny", "allowed_hours": None, "tz": None}
        for scope, name in where:
            new = rule.model_copy(update={**change, "nl": clause, "scope": scope, "target": name})
            rules += [] if new in rules else [new]
    questions += account(clause, rules, [], _COVERED, detect_entities)
    return ParseResult(rules=rules, clarifications=list(dict.fromkeys(questions)), low_confidence=bool(questions),
                       readback=" ".join(readback(rule) for rule in rules))


def _with_control(clause: str, result: ParseResult) -> ParseResult:
    """The result, or a refusal with a question when the proposer made a rule of a clause that orders no control."""
    missing = missing_control(clause) if result.rules else None
    return _oos_reject(clause, REJECT["out_of_scope"], clars=[question(*missing)]) if missing else result


def _all_rejected(nl: str, results: list[ParseResult]) -> ParseResult:
    """One refusal for a law in which no clause gave a rule. The most specific message wins."""
    oos = any(r.rejected.reason == "out_of_scope" for r in results)
    clars = list(dict.fromkeys(c for r in results for c in r.clarifications))
    specific = ("invalid port", "conflicting", "cidr", "denylist")
    message = next((r.readback for r in results if any(k in r.readback.lower() for k in specific)), None)
    reason = "out_of_scope" if oos else "nonsense"
    return _oos_reject(nl, message or REJECT[reason], reason=reason, low=any(r.low_confidence for r in results),
                       clars=clars)


def _host_conflict_reject(nl: str, text: str, rules: list) -> ParseResult | None:
    """Refuse a law that allows a host in one clause and forbids the same host in another."""
    allowed = {host for rule in rules if rule.type == "action" for host in rule.host_allowlist}
    conflicts = [host for host in _analyze_hosts(text)[3] if host in allowed]
    if not conflicts:
        return None
    return _oos_reject(nl, _MSG["conflict_rej"].format(hosts=", ".join(conflicts)),
                       clars=[_MSG["conflict_clar"].format(h=host) for host in conflicts])


def merge_clause_results(text: str, clauses: list[str], results: list[ParseResult]) -> ParseResult:
    """Join the clause results. One loosening clause refuses the law; a clause with no rule is a question."""
    nl = (text.strip() or "<empty>")[:MAX_TEXT]
    if any(r.rejected and r.rejected.reason == "loosening" for r in results):
        return ParseResult(rejected=Reject(reason="loosening", nl=nl), readback=REJECT["loosening"])
    if not any(r.rules for r in results):
        return results[0] if len(results) == 1 else _all_rejected(nl, results)
    rules, questions, held, confidence = [], [], [], {}
    for clause, result in zip(clauses, results, strict=True):
        new = [rule.model_copy(update={"nl": nl}) for rule in result.rules or ()]
        held.append(Clause(text=clause, rules=list(range(len(rules), len(rules) + len(new)))))
        rules += new
        questions += [*([] if new else [question("no_rule", clause)]), *result.clarifications]
        for head, value in result.confidence.items():
            confidence[head] = min(value, confidence.get(head, value))
    conflict = _host_conflict_reject(nl, text, rules)
    if conflict:
        return conflict
    questions = list(dict.fromkeys(questions))
    return ParseResult(rules=rules, confidence=confidence, clarifications=questions, clauses=held,
                       low_confidence=bool(questions) or any(r.low_confidence for r in results),
                       readback=" ".join(readback(rule) for rule in rules))


def compile_law(text: str, compile_clause) -> ParseResult:
    """The way from a law to its rules, for every proposer: refuse a loosening, cut into clauses, compile, join."""
    text = sanitize(text or "")
    veto = loosening_veto(text) or affirmative_directive_reject(text)
    if veto or has_shell_metachar_identifier(text):
        return veto or _shell_meta_reject(text)
    clauses = [part for clause in split_clauses(text) or [text] for part in _split_reference(clause)]
    results: list[ParseResult] = []
    for clause in map(without_contrast, clauses):
        results.append(_referring_clause(clause, results) or _with_control(clause, compile_clause(clause)))
    return merge_clause_results(text, clauses, results)
