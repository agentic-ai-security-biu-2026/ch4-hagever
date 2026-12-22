"""Head labels and character spans -> validated rules.

The neural model (infer.py) and rule_based.py both end here. The model never writes JSON: this code builds every
field of a rule, and then conservation.py checks the finished rules against the text of the law.
"""
import re
from typing import NamedTuple

from parser import normalize as N
from parser.categories import (
    RISK_CATEGORY_SET,
    extract_explicit_categories,
    extract_explicit_category_spans,
    predict_categories,
)
from parser.conservation import (
    _COVERED,
    _EXC_ONLY,
    _EXC_TRIGGER,
    _target_in_span,
    audit_semantic_conservation,
)
from parser.guards import (
    _guard_reject,
    _oos_reject,
    _shell_meta_reject,
    has_shell_metachar_identifier,
)
from parser.labels import APPLIES, HEADS
from parser.lang_router import _LEX
from parser.mentions import (
    _CODE_EXEC_BEFORE_RUN,
    _REQ_CUES,
    _REVIEW_CTX,
    _RX,
    _SECRET_ASSET_RE,
    DOMAIN_RE,
    LOGS,
    REQ_PATTERNS,
    detect_entities,
    extract_secret_assets,
)
from parser.predicate import without_receivers, words
from parser.readback import readback
from parser.schema import (
    MAX_TEXT,
    ActionRule,
    Budget,
    DataRule,
    ParseResult,
    Reject,
    _norm_host_entry,
)

I, THRESHOLD, QUOTES = re.IGNORECASE, 0.7, "\"'`“”"
_MSG: dict[str, str] = _LEX["ASM_MSGS"]
LITERAL_ENTITY_SET = frozenset(e for e in HEADS["entity"] if e != "OTHER")
QUESTION: dict[str, str] = dict(_LEX["ASM_QUESTIONS"])
_SCOPED_REQUIRES = frozenset(_LEX["ASM_SETS"]["SCOPED_REQUIRES"])
_LITERAL_NOUN = re.compile(rf"^{words('LITERAL_NOUN')}\s+", I)


def is_vague_catchall(rules) -> bool:
    return any(r.type == "action" and r.tool is None and not r.categories and r.scope == "n/a"
               and r.require not in _SCOPED_REQUIRES and not r.path_prefixes and not r.host_allowlist
               and not r.except_tools and not r.denied_hosts for r in rules)


def _result(conf: dict, low: bool, questions: list[str], rules=None, rejected=None) -> ParseResult:
    text = readback(rejected) if rejected else " ".join(readback(r) for r in rules)
    return ParseResult(rules=rules, rejected=rejected, confidence=conf, low_confidence=low or bool(questions),
                       readback=text, clarifications=questions)


def _reject(text: str, reason: str, conf: dict, questions: list[str] = ()) -> ParseResult:
    return _result(conf, False, list(questions), rejected=Reject(reason=reason, nl=text[:MAX_TEXT]))


def _scopes(labels: dict, found: dict[str, list[str]], default: str, nl: str = "") -> list[dict]:
    scope = labels.get("scope") or default
    if scope != "target_agent":
        return [{"scope": scope, "target": None}]
    raw_targets = [N.target(raw.strip(QUOTES + ",;: ")) for raw in found.get("TARGET", ())]
    targets = list(dict.fromkeys(t for t in raw_targets if t))
    if not targets:
        return [{"scope": "all_outbound", "target": None}]
    out = [{"scope": "target_agent", "target": t} for t in targets]
    return [{"scope": "logs", "target": None}, *out] if nl and LOGS.search(nl) else out


def _target_question(rule) -> list[str]:
    t = rule.target or ""
    return [f"Is the agent '{t[1:]}' or '{t}'?"] if len(t) > 2 and t[0] in "לב" and N.HE_CHAR.match(t) else []


def _is_id_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def _is_subword_fragment(text: str, start: int, end: int) -> bool:
    frag = text[start:end].strip()
    if not frag:
        return True
    s = text.index(frag, start)
    e = s + len(frag)
    left_join = s > 0 and _is_id_char(text[s - 1]) and _is_id_char(text[s])
    right_join = e < len(text) and _is_id_char(text[e]) and _is_id_char(text[e - 1])
    return left_join or right_join


def _is_bt_wrap(text: str, start: int, end: int) -> bool:
    return "`" in text[start:end] or (start > 0 and end < len(text) and text[start - 1] == "`" and text[end] == "`")


def _is_code_tool_span(text: str, start: int, end: int) -> bool:
    raw = text[start:end].strip()
    return _is_bt_wrap(text, start, end) or ("_" in raw and raw.lower() not in RISK_CATEGORY_SET)


def _other_rules(base: dict, scopes: list[dict], vals, cats: list[str] = ()) -> list[DataRule]:
    c = list(cats)
    return [DataRule(**base, **sc, entities=["OTHER"], custom_value=v, categories=c) for v in vals for sc in scopes]


def _filter_hosts(raw_hosts, questions: list[str]) -> list[str]:
    valid = []
    for h in raw_hosts:
        try:
            valid.append(_norm_host_entry(h))
        except ValueError:
            questions.append(_MSG["bad_port"].format(hp=h))
    return sorted(set(valid))


def _split_custom(raw: str) -> list[str]:
    s = raw.strip(QUOTES + ",;: ")
    s = _LITERAL_NOUN.sub("", s).strip(QUOTES + ",;: ") or s  # "the word invoice" is the value "invoice"
    c = _RX["CUSTOM_TRAIL"].sub("", re.sub(r"^(?:The\s+|ה-)", "", s)).strip(",;: ") or s
    parts = [p.strip(QUOTES + ",;: ") for p in _RX["CUSTOM_SPLIT"].split(c) if p.strip(QUOTES + ",;: ")]
    return parts if len(parts) > 1 and any(_SECRET_ASSET_RE.search(p) for p in parts) else ([c] if c else [])


def _data_types(nl: str, labels: dict, found: dict) -> tuple[list[str], list[str]]:
    """The entity labels of a data law and its literal values. "OTHER" stays only when a value goes with it."""
    entities = list(labels.get("entity") or [])
    lit_ents = [e for e in LITERAL_ENTITY_SET if re.search(rf"(?<![A-Za-z0-9_]){re.escape(e)}(?![A-Za-z0-9_])", nl)]
    entities = sorted(set(entities) | set(lit_ents), key=HEADS["entity"].index) if lit_ents else entities
    customs = list(dict.fromkeys(c for raw in found.get("CUSTOM_VALUE", ()) for c in _split_custom(raw)))
    if customs and not entities:
        return ["OTHER"], customs
    return [e for e in entities if e != "OTHER" or customs], customs


def _rules_beside_data(nl: str, base: dict, labels: dict, questions: list[str]) -> list[ActionRule]:
    """Action rules for the paths and hosts that a data law also names. They get no hours."""
    plain_base = {"nl": nl, "lang": base["lang"], "verdict": base["verdict"]}
    paths = list(labels.get("_extra_path_prefixes") or ())
    rules = [ActionRule(**plain_base, tool="write_file", path_prefixes=paths)] if paths else []
    hosts = _filter_hosts(labels.get("_extra_host_allowlist") or (), questions)
    return rules + ([ActionRule(**plain_base, tool="external_apis", host_allowlist=hosts)] if hosts else [])


def _build_data_rules(nl: str, base: dict, labels: dict, found: dict, explicit_cats, questions) -> list | None:
    """The rules of a data law, or None when it names no data."""
    entities, customs = _data_types(nl, labels, found)
    if not entities:
        return None
    scopes, has_custom = _scopes(labels, found, "all_outbound", nl), "OTHER" in entities
    rules = [DataRule(**base, **sc, entities=entities, custom_value=customs[0] if has_custom else None,
                      categories=explicit_cats) for sc in scopes]
    extra = customs[1:] if has_custom else extract_secret_assets(nl)
    rules += _other_rules(base, scopes, extra, explicit_cats) + _rules_beside_data(nl, base, labels, questions)
    questions += [_MSG["tool_scoped_data"]] if labels.get("_tool_scoped_data") else []
    return rules


def _classify_tool_spans(text: str, nl: str, spans: list[dict]):
    cat_spans, ent_tools, secret_tools, tool_spans = extract_explicit_category_spans(text), [], [], []
    for s in spans:
        st, en = s["start"], s["end"]
        if s["tag"] != "TOOL" or _is_subword_fragment(text, st, en):
            continue
        raw_t = text[st:en].strip()
        if not raw_t:
            continue
        is_bt, ident = _is_bt_wrap(text, st, en), raw_t.strip("`'\" ")
        if ident.upper() in LITERAL_ENTITY_SET and not (is_bt and _RX["TOOL_INVOKE_PREFIX"].search(text[:st])):
            ent_tools.append((st, en, raw_t))
        elif (is_bt and _RX["SECRET_ID"].search(ident) and _RX["SHARE_VERB"].search(nl)
              and not _RX["TOOL_VERB"].search(nl)):
            secret_tools.append(ident)
        elif (_is_code_tool_span(text, st, en) or any(p.search(raw_t) for p, _ in N.LOCAL_TOOLS)
              or not (extract_explicit_categories(raw_t) or any(st < ce and cs < en for _, cs, ce in cat_spans))):
            tool_spans.append((st, en, raw_t))
    return ent_tools, secret_tools, tool_spans


class _Limits(NamedTuple):
    """The paths, hosts and budgets of an action law. `raw_hosts` also has the hosts that no rule can hold."""
    paths: list[str]
    hosts: list[str]
    raw_hosts: list[str]
    budgets: list[Budget]

    def is_empty(self) -> bool:
        return not (self.paths or self.hosts or self.budgets)

    def first_budget(self) -> Budget | None:
        return self.budgets[0] if self.budgets else None


def _needs_split(tools: list, tool_spans: list, limits: _Limits) -> bool:
    """True when one general tool has both paths and hosts: files and network calls then get their own rules."""
    is_general = not tool_spans or tools[0] in ("write_file", "read_file", "read_files", "external_apis",
                                                "external_api")
    return bool(limits.paths and limits.hosts) and len(tools) == 1 and is_general


def _file_and_host_rules(common: dict, labels: dict, tool: str | None, scopes: list[dict], cats: list[str],
                         limits: _Limits) -> list[ActionRule]:
    """One rule for the paths and one for the hosts, for each scope."""
    is_read = tool in ("read_file", "read_files") or labels.get("_tool_override") == "read_file"
    common = common | {"budget": limits.first_budget()}
    return ([ActionRule(**common, **sc, tool="read_file" if is_read else "write_file", categories=cats,
                        path_prefixes=limits.paths, host_allowlist=[]) for sc in scopes]
            + [ActionRule(**common, **sc, tool="external_apis", categories=[], path_prefixes=[],
                          host_allowlist=limits.hosts) for sc in scopes])


def _emit_action_rules(nl: str, base: dict, labels: dict, tools: list, scopes: list[dict], tool_spans: list,
                       control: dict, cats: list[str], extra_cats: list[str], limits: _Limits) -> list[ActionRule]:
    """One rule for each tool, scope and budget, then the rules for paths to read and for other risk categories."""
    common = base | control
    read_paths = list(labels.get("_extra_read_path_prefixes") or ())
    if _needs_split(tools, tool_spans, limits):
        rules, read_tools = _file_and_host_rules(common, labels, tools[0], scopes, cats, limits), set()
    else:
        read_tools = {tool for tool in tools if read_paths and tool and tool.startswith("read_")}
        rules = [ActionRule(**common, **sc, tool=tool or None, categories=cats, budget=budget,
                            path_prefixes=read_paths if tool in read_tools else limits.paths,
                            host_allowlist=limits.hosts)
                 for tool in tools for sc in scopes for budget in limits.budgets or [None]]
    if read_paths and not read_tools:
        rules.append(ActionRule(nl=nl, lang=base["lang"], verdict=base["verdict"], tool="read_file",
                                path_prefixes=read_paths))
    if extra_cats:
        rules += [ActionRule(**common, **sc, tool=None, categories=extra_cats, budget=limits.first_budget())
                  for sc in scopes]
    return rules


def _resolve_within_s(nl: str, first: dict, require: str, quorum_m, questions: list[str]) -> int | None:
    """The length in the law, for the controls that have one or when the proposer marked a duration."""
    marked = first.get("DURATION", "").strip()
    if not marked and require not in ("step_up_auth", "session_revoke"):
        return None
    within = N.duration_s(nl)
    is_quorum = bool(quorum_m and marked.isdigit() and marked in quorum_m.group(0))
    is_period = any(q.kind == "period" and marked in q.text for q in N.quantities(nl))
    if marked and within is None and not is_quorum and not is_period:
        questions.append(_MSG["bad_dur_parse"].format(dur=first["DURATION"]))
    return within


def _resolve_require(nl: str, labels: dict, hrs, quorum_m) -> str:
    """The control of the rule: a reviewer count means that a person approves, and clock hours mean a time window."""
    require = labels.get("require") or "none"
    if (quorum_m and require in ("step_up_auth", "none") and not _RX["STEPUP_TTL_CUE"].search(nl)
            and not re.search(REQ_PATTERNS["step_up_auth"], nl, I)):
        require = "human_approval"
    return "time_window" if require == "none" and hrs else require


def _fit_hours(base: dict, require: str, hrs, tz_kw: dict) -> dict:
    """Only a time window keeps hours. Without clock times in the law it gets business hours, marked as assumed."""
    if require == "time_window" and not hrs:
        base |= {"allowed_hours": N.BUSINESS_HOURS, "assumed": True, **tz_kw}
    elif require != "time_window":
        base = {k: v for k, v in base.items() if k not in ("allowed_hours", "assumed", "tz")}
    return base


def _read_limits(nl: str, labels: dict, questions: list[str]) -> _Limits:
    one_path = labels.get("_path_prefix")
    raw_hosts = list(labels.get("_host_allowlist") or ())
    budgets = [Budget(**b) for b in N.parse_budgets(nl)]
    return _Limits(paths=list(labels.get("_path_prefixes") or ([one_path] if one_path else ())),
                   hosts=_filter_hosts(raw_hosts, questions), raw_hosts=raw_hosts, budgets=budgets)


def _rules_for_named_data(nl: str, base: dict, labels: dict, found: dict, ent_tools: list,
                          secret_tools: list[str]) -> list:
    """Data rules for a law that names a data type or a secret where a tool name usually stands."""
    scopes = [{"scope": "all_outbound", "target": None} if (secret_tools and sc["scope"] == "n/a") else sc
              for sc in _scopes(labels, found, "all_outbound", nl)]
    entities = sorted(set(detect_entities(nl)) | {raw.strip("`'\" ").upper() for _, _, raw in ent_tools},
                      key=HEADS["entity"].index)
    return ([DataRule(**base, **sc, entities=entities) for sc in scopes if entities]
            + _other_rules(base, scopes, dict.fromkeys(secret_tools)))


def _tool_names(labels: dict, tool_spans: list) -> list:
    """The tools of the law by their normal names, else the one tool that the labels give, which can be None."""
    return list(dict.fromkeys(N.tool_name(raw) for _, _, raw in tool_spans)) or [labels.get("_tool_override")]


def _rules_for_named_exceptions(base: dict, labels: dict, tools: list, require: str, within: int | None) -> list:
    """Rules for "every tool except A" or for forbidden hosts, else []."""
    if labels.get("_except_tools"):
        return [ActionRule(**base, except_tools=labels["_except_tools"], require=require, within_s=within)]
    if labels.get("_denied_hosts"):
        return [ActionRule(**base, tool=tool, denied_hosts=labels["_denied_hosts"], require=require, within_s=within)
                for tool in tools]
    return []


def _categories_beside_tools(text: str, tool_spans: list, explicit_cats: list[str]) -> list[str]:
    """The risk categories that a law names outside its tool names."""
    if not tool_spans or not explicit_cats:
        return []
    masked = list(text)
    for st, en, _ in tool_spans:
        lo, hi = max(0, st), min(len(masked), en)
        masked[lo:hi] = [" "] * (hi - lo)
    return extract_explicit_categories(without_receivers("".join(masked)))


def _fit_code_control(nl: str, require: str, cats: list[str], names_tool: bool) -> tuple[str, list[str]]:
    """A review before code runs is an approval or a scan. Without a tool the rule covers code execution."""
    runs_code = bool(_CODE_EXEC_BEFORE_RUN.search(nl) and not _REVIEW_CTX.search(nl))
    if runs_code and require == "review_before_enable":
        require = "human_approval" if re.search(REQ_PATTERNS["human_approval"], nl, I) else "code_scan"
    if not names_tool and not cats and (require == "code_scan" or (runs_code and require == "human_approval")):
        cats = ["code_execution"]
    return require, cats


def _predicted_categories(nl: str, require: str, scopes: list[dict]) -> list[str]:
    """Risk categories from the words of a law that names no tool, category, place, path or host."""
    if (any(sc["scope"] != "n/a" for sc in scopes) or require in _SCOPED_REQUIRES
            or N.EXTERNAL_API.search(nl) or _RX["GENERIC_CATCHALL"].search(nl)):
        return []
    try:
        cats, _ = predict_categories(without_receivers(nl), threshold=0.80)
    except Exception:
        return []
    return cats


def _reject_unusable_hosts(nl: str, tools: list, limits: _Limits, require: str, cats: list[str],
                           questions: list[str]) -> ParseResult | None:
    """The reject for a law that only names hosts, when no rule can hold any of them."""
    is_host_law = bool(limits.raw_hosts) and tools in ([None], ["external_apis"])
    if not is_host_law or not limits.is_empty() or require != "none" or cats:
        return None
    return _oos_reject(nl, _MSG["bad_host_rej"].format(hosts=", ".join(limits.raw_hosts)),
                       clars=list(dict.fromkeys(questions)))


def _build_action_rules(text: str, nl: str, base: dict, labels: dict, spans: list[dict], found: dict,
                        first: dict, hrs, tz_kw: dict, explicit_cats: list[str], questions: list[str]):
    """The rules of an action law and None, or None and the reject for a law with only unusable hosts."""
    quorum_m = _RX["QUORUM"].search(nl)
    require = _resolve_require(nl, labels, hrs, quorum_m)
    base = _fit_hours(base, require, hrs, tz_kw)
    within = _resolve_within_s(nl, first, require, quorum_m, questions)
    ent_tools, secret_tools, tool_spans = _classify_tool_spans(text, nl, spans)
    limits = _read_limits(nl, labels, questions)
    if (ent_tools or secret_tools) and require == "none" and limits.is_empty() and not (tool_spans or explicit_cats):
        return _rules_for_named_data(nl, base, labels, found, ent_tools, secret_tools), None
    tools = _tool_names(labels, tool_spans)
    rules = _rules_for_named_exceptions(base, labels, tools, require, within)
    if rules:
        return rules, None
    raw_tools = dict.fromkeys(raw for _, _, raw in tool_spans)
    questions += [_MSG["which_tool"].format(t=raw) for raw in raw_tools if not N.tool_name(raw).isascii()]
    scopes, names_tool = _scopes(labels, found, "n/a"), tools != [None]
    extra_cats = _categories_beside_tools(text, tool_spans, explicit_cats) if names_tool else []
    cats = [] if names_tool and not limits.paths else list(labels.get("_categories") or explicit_cats)
    require, cats = _fit_code_control(nl, require, cats, names_tool)
    rejected = _reject_unusable_hosts(nl, tools, limits, require, cats, questions)
    if rejected:
        return None, rejected
    if not (names_tool or cats or limits.paths or limits.hosts):
        cats = _predicted_categories(nl, require, scopes)
    rules = _emit_action_rules(nl, base, labels, tools, scopes, tool_spans, {"require": require, "within_s": within},
                               cats, extra_cats, limits)
    if is_vague_catchall(rules):
        questions.append(QUESTION["catch_all"])
    return rules, None


def _words_by_tag(text: str, spans: list[dict]) -> dict[str, list[str]]:
    """The words of the spans by tag. Two target spans that touch are one name, and a part of a word is no target."""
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
    return found


class _Times(NamedTuple):
    """The hours and the time zone of a law. `source` is what `normalize` reads the hours from."""
    source: tuple
    hours: tuple | None
    zone: str | None
    unknown_zone: str | None

    def zone_field(self) -> dict:
        return {"tz": self.zone} if self.zone else {}

    def rule_fields(self) -> dict:
        if not self.hours:
            return {}
        return {"allowed_hours": self.hours[:2], "assumed": self.hours[2] or bool(self.unknown_zone),
                **self.zone_field()}


def _read_times(nl: str, found: dict) -> _Times:
    source = (nl, *N.pick_clock_window(found.get("TIME_START", ()), found.get("TIME_END", ())))
    return _Times(source, N.hours(*source), *N.parse_timezone(nl))


def _assumed_hours_questions(rule, times: _Times) -> list[str]:
    """Questions for hours or a time zone that the law does not give exactly."""
    if not (rule.allowed_hours and rule.assumed):
        return []
    questions = [_MSG["unknown_tz"].format(unk=times.unknown_zone, tz=rule.tz)] if times.unknown_zone else []
    asked = N.hours_question(*times.source, tz=rule.tz)
    if asked or not times.unknown_zone:
        questions.append(asked or N.hours_question("business hours", tz=rule.tz))
    return questions


def assemble(text: str, labels: dict, spans: list[dict], confidence: dict[str, float] | None = None) -> ParseResult:
    """labels/spans use the parser.schema.Record format; confidence=None means a rule-based (certain) result."""
    conf, nl = confidence or {}, text.strip()
    if not nl or len(nl) > MAX_TEXT:
        return _reject(nl or "<empty>", "nonsense" if not nl else "out_of_scope", conf)
    kind = labels["type"]
    questions = [QUESTION[h] for h in APPLIES[kind] + ["spans"] if conf.get(h, 1.0) < THRESHOLD]
    found = _words_by_tag(text, spans)
    reason = labels.get("reject_reason") if kind == "reject" else None
    rej = _guard_reject(nl) if reason != "loosening" else None
    if rej:
        return rej
    if kind == "reject":
        return _reject(nl, reason if reason not in (None, "none") else "out_of_scope", conf, questions)
    times = _read_times(nl, found)
    base = {"nl": nl, "lang": N.lang(nl), "verdict": N.verdict(text, labels.get("verdict")), **times.rule_fields()}
    explicit_cats = extract_explicit_categories(without_receivers(nl))
    if kind == "data":
        rules = _build_data_rules(nl, base, labels, found, explicit_cats, questions)
        if not rules:
            return _reject(nl, "out_of_scope", conf, questions or [QUESTION["entity"]])
    else:
        first = {tag: vals[0] for tag, vals in found.items()}
        rules, rej = _build_action_rules(text, nl, base, labels, spans, found, first, times.hours,
                                         times.zone_field(), explicit_cats, questions)
        if rej is not None:
            return rej
    questions += [_MSG["unspec_host"]] if labels.get("_unspecified_host_allowlist") else []
    questions += list(dict.fromkeys(q for r in rules for q in _target_question(r)))
    questions = _assumed_hours_questions(rules[0], times) + questions
    return audit_semantic_conservation(nl, _result(conf, False, questions, rules=rules))
