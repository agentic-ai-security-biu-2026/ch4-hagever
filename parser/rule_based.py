"""Rule-based parser: the words of one clause -> head labels + char spans -> shared assemble().

Deterministic baseline and offline fallback when neural ONNX weights are absent. No ML dependencies.
clauses.py cuts a law into clauses, loosening.py refuses a loosening, and boundaries.py reads path and host limits.
"""
import re
from typing import NamedTuple

from parser import normalize as N
from parser.account import allowed_tools
from parser.assemble import assemble
from parser.boundaries import (
    _drop_tools_in_hosts,
    _drop_tools_in_paths,
    _host_allowlist_reject,
    _is_generic_data_share,
    _path_reject,
    extract_denied_hosts,
    extract_host_allowlist,
    extract_path_prefixes,
    extract_read_path_prefixes,
    has_arg_constraint,
)
from parser.categories import category_cues, extract_explicit_categories
from parser.clauses import CUSTOM, _span_start, _spans, compile_law, split_laws
from parser.guards import _oos_reject
from parser.labels import APPLIES
from parser.lang_router import (
    SUPPORTED_DISPLAY,
    SUPPORTED_PACKS,
    detect_lang,
    detect_unsupported_lang,
)
from parser.lexicon import LEXICON, alternatives
from parser.loosening import REQUIRE, _has_loosening, _has_time_window, loosening_veto
from parser.mentions import (
    _CODE_EXEC_BEFORE_RUN,
    _REVIEW_CTX,
    CLAUSE_RX,
    ENTITY,
    LOGS,
    RESULT_RX,
    TOOL_NOUN,
    detect_entities,
)
from parser.normalize import sanitize
from parser.predicate import excepted_tools, without_receivers
from parser.schema import MAX_TEXT, ParseResult

I = re.IGNORECASE
_CLAUSE_PATTERNS, _MSG = LEXICON["clause_patterns"], LEXICON["clause_messages"]
TIGHTEN, OUT_OF_SCOPE = re.compile(_CLAUSE_PATTERNS["TIGHTEN"], I), re.compile(_CLAUSE_PATTERNS["OUT_OF_SCOPE"], I)
COMMON = re.compile(_CLAUSE_PATTERNS["COMMON"], I)
ACTION, OUTBOUND = re.compile(_CLAUSE_PATTERNS["ACTION"], I), re.compile(alternatives("outbound_words"), I)
TOOL_WORD = re.compile(alternatives("tool_words"), I)
UNSUPPORTED_PII = re.compile(alternatives("unsupported_personal_data"), I)
_ACTION_VERB_HEADS = frozenset(_CLAUSE_PATTERNS["VERB"].split("|")) | set(N.GERUND.values())
_BARE_TOOL_IDS = frozenset(LEXICON["clause_tool_names"]["BARE_TOOL_IDS"])


def has_slash_tool(text: str) -> bool:
    return bool(CLAUSE_RX["BACKTICK_TOOL"].search(text or ""))


def has_typed_slot(text: str) -> bool:
    """True when words alone fix a field that the model has no label for: a limit, path, host, tool list or category."""
    limits, limit_questions = N.limits(text)
    if limits or limit_questions or has_arg_constraint(text) or _host_allowlist_reject(text):
        return True
    return bool(not detect_entities(text) and (category_law(text) or _path_reject(text)))


def unsupported_pii_reject(text: str) -> ParseResult | None:
    """Reject unrecognized PII/regulated data nouns honestly rather than hijacking into a blanket tool ban."""
    clean = sanitize(text or "")
    head = clean[:MAX_TEXT + 1]
    matches = list(dict.fromkeys(m.group(0).strip() for m in UNSUPPORTED_PII.finditer(head)))
    is_tool_only = TOOL_NOUN.search(head) and not CLAUSE_RX["CONTAINS_WORD"].search(head)
    if not matches or loosening_veto(head) or is_tool_only:
        return None
    return _oos_reject(clean, _MSG["unsup_pii"].format(matches=", ".join(matches)))


def is_review_before_enable_law(text: str) -> bool:
    """True for Policy G style provenance/review-before-enable laws (keeps ONNX/rule-based parity)."""
    head = sanitize(text or "")[:MAX_TEXT + 1]
    if loosening_veto(head) or OUT_OF_SCOPE.search(head) or has_arg_constraint(head):
        return False
    has_action = TIGHTEN.search(head) or N.DENY.search(head) or CLAUSE_RX["FAIL_CLOSED"].search(head)
    return bool(CLAUSE_RX["REVIEW_SUBJ"].search(head) and CLAUSE_RX["REVIEW_GATE"].search(head) and has_action)


def category_law(text: str, force: bool = False) -> list[str]:
    """Categories of a whole-category law ('never run anything that moves money'), else []."""
    if has_arg_constraint(text) or UNSUPPORTED_PII.search(text):
        return []
    cats = category_cues(without_receivers(text))
    if (not cats or not (force or TOOL_WORD.search(text)) or N.parse_budget(text) is not None
            or any(s["tag"] == "TOOL" for s in _spans(text)) or any(p.search(text) for p, _ in N.LOCAL_TOOLS)
            or detect_entities(text) or any(p.search(text) for p in CUSTOM)):
        return []
    is_data_share = (
        cats == ["outbound"] and not force and not CLAUSE_RX["ACTION_CLASS_WORD"].search(text)
        and CLAUSE_RX["DATA_SHARE_VERB"].search(text) and not _is_generic_data_share(text)
    )
    return [] if is_data_share else cats


def _pseudo_unnamed_invalid(t: str, low: str) -> bool:
    if category_cues(t.replace("_", " ")):
        return True
    if "_" not in t:
        return not re.search(rf"\b{re.escape(t)}\b", low) or (f"`{t}`" not in low and t not in _BARE_TOOL_IDS)
    return t not in low and t.split("_", 1)[0] not in _ACTION_VERB_HEADS


def pseudo_tool(text: str, res) -> bool:
    """The model named a tool the law never names: in EN/HE a category phrase ("initiate payments") or
    hallucinated subword/noun span ("mutat", "customer_records"); in RU/DE/FR/ES/AR any unnamed tool
    ("finanzwerkzeuge") or "tools" as protected data. It would bind nothing real."""
    if not res.rules:
        return False
    named = ({N.tool_name(text[s["start"]:s["end"]]) for s in _spans(text) if s["tag"] == "TOOL"}
             | {name for p, name in N.LOCAL_TOOLS if p.search(text)})
    unnamed = [r.tool for r in res.rules if r.type == "action" and r.tool is not None and r.tool not in named]
    if detect_lang(text) not in SUPPORTED_PACKS:
        low = text.lower()
        return any(_pseudo_unnamed_invalid(t, low) for t in unnamed)
    return bool(unnamed) or any(
        r.type == "data" and r.entities == ["OTHER"] and TOOL_NOUN.search(r.custom_value or "") for r in res.rules
    )


_BUDGET_TOOLS = tuple((re.compile(p, I), t) for p, t in LEXICON["clause_tool_names"]["BUDGET_TOOLS"])


def _infer_require(text: str) -> str:
    require = next((label for label, pat in REQUIRE if pat.search(text)), "none")
    if require != "none":
        return require
    if _has_time_window(text):
        return "time_window"
    if is_review_before_enable_law(text):
        return "review_before_enable"
    return "code_scan" if _CODE_EXEC_BEFORE_RUN.search(text) and not _REVIEW_CTX.search(text) else "none"


def only_asks_control(clause: str) -> bool:
    """True for "require human approval for A" and nothing more: one more word can loosen it ("less approval")."""
    return bool(CLAUSE_RX["ONLY_ASKS_CONTROL"].fullmatch(N.TOOL_ID.sub("<tool>", clause).strip(" .")))


class _Cues(NamedTuple):
    """What the words of one clause say, before they become labels."""
    tags: set[str]
    category_law: list[str]
    entities: list[str]
    require: str
    verdict: str
    budget: dict | None
    categories: list[str]
    tightens: bool


def _read_cues(text: str, spans: list[dict], force: bool) -> _Cues:
    category_words = extract_explicit_categories(without_receivers(text))
    cat_law, require = category_law(text, force), _infer_require(text)
    if require == "session_revoke" and cat_law and not category_words:
        cat_law = []
    entities = [] if cat_law else [label for label, pat in ENTITY if pat.search(text)]
    verdict, budget = N.lexical_verdict(text), N.parse_budget(text)  # same deny/escalate words in all 7 languages
    tightens = bool(
        TIGHTEN.search(text) or N.ESCALATE.search(text) or N.DENY.search(text) or verdict == "escalate"
        or budget is not None or (require != "none" and (cat_law or only_asks_control(text)))
        or (require == "time_window" and N.ALLOWED_WINDOW.search(text))
    )
    return _Cues({s["tag"] for s in spans}, cat_law, entities, require, verdict, budget, cat_law or category_words,
                 tightens)


def _reject_labels(reason: str) -> dict:
    return {"type": "reject", "reject_reason": reason, "verdict": "deny", "entity": [], "scope": "n/a", "require": None}


def _rule_labels(cues: _Cues, kind: str, scope: str = "n/a", **kw) -> dict:
    """Labels of a data or action rule. A data rule takes the data types of the clause."""
    entity = cues.entities if kind == "data" else kw.pop("entity", [])
    verdict = kw.pop("verdict", cues.verdict)
    return {**_reject_labels("none"), "type": kind, "verdict": verdict, "entity": entity, "scope": scope, **kw}


def _has_signal(text: str, cues: _Cues) -> bool:
    """False for a text that says nothing about data, tools, limits or controls."""
    return bool(COMMON.search(text) or cues.entities or cues.require != "none" or "TOOL" in cues.tags
                or cues.budget is not None or cues.categories or has_arg_constraint(text))


def _action_scope(text: str, tags: set[str]) -> str:
    return _scope(text, tags, "all_outbound" if OUTBOUND.search(text) else "n/a")


def _labels_for_budget(text: str, cues: _Cues) -> dict:
    extra: dict = {}
    if "TOOL" not in cues.tags and not cues.categories:
        tool = next((t for pat, t in _BUDGET_TOOLS if pat.search(text)), None)
        found_cues = [] if tool else category_cues(without_receivers(text))
        extra = {"_tool_override": tool} if tool else {"_categories": found_cues} if found_cues else {}
    return _rule_labels(cues, "action", _action_scope(text, cues.tags), require=cues.require, **extra)


def _labels_for_names(text: str, spans: list[dict], cues: _Cues) -> dict | None:
    """Labels of a law that spares or allows named tools, or forbids named hosts. Edits `spans` for the hosts."""
    if cues.entities:
        return None
    exception = excepted_tools(text)
    if exception and exception[1] == "blocked":
        return _rule_labels(cues, "action", require="none")
    if allowed_tools(text):
        return _rule_labels(cues, "action", require=cues.require, _except_tools=allowed_tools(text))
    if extract_denied_hosts(text):
        spans[:] = [s for s in spans if s["tag"] != "TOOL" or "." not in text[s["start"]:s["end"]]]
        return _rule_labels(cues, "action", require=cues.require, _denied_hosts=extract_denied_hosts(text))
    return None


def _limits_beside_data(path_prefixes: list[str], host_spec: tuple[list[str], bool] | None) -> dict:
    """The slots of a data law that also limits paths or hosts: assemble() adds a second rule for them."""
    extra: dict = {"_extra_path_prefixes": path_prefixes} if path_prefixes else {}
    extra |= {"_extra_host_allowlist": host_spec[0]} if (host_spec and host_spec[0]) else {}
    extra |= {"_unspecified_host_allowlist": True} if (host_spec and host_spec[1]) else {}
    return extra


def _path_slots(path_prefixes: list[str], read_prefixes: list[str]) -> dict:
    """The slots of a path limit. A limit on writes comes first, and a limit on reads beside it is an extra one."""
    if not path_prefixes:
        return {"_path_prefixes": read_prefixes} if read_prefixes else {}
    extra = {"_path_prefixes": path_prefixes}
    if read_prefixes:
        extra["_extra_read_path_prefixes"] = read_prefixes
    return extra


def _labels_for_constraints(text: str, spans: list[dict], cues: _Cues) -> dict | None:
    """Labels of a law that limits paths or hosts. Removes each tool from `spans` that is part of a path or a host."""
    path_prefixes, read_prefixes = extract_path_prefixes(text), extract_read_path_prefixes(text)
    host_spec = extract_host_allowlist(text)
    if not (path_prefixes or read_prefixes or host_spec is not None):
        return None
    if cues.entities:
        extra = _limits_beside_data(path_prefixes, host_spec)
        return _rule_labels(cues, "data", _scope(text, cues.tags, "all_outbound"), **extra)
    _drop_tools_in_paths(text, spans)
    extra = _path_slots(path_prefixes, read_prefixes)
    if host_spec is not None:
        _drop_tools_in_hosts(text, spans, host_spec[0])
        extra |= {"_host_allowlist": host_spec[0]} if host_spec[0] else {}
        extra |= {"_unspecified_host_allowlist": True} if host_spec[1] else {}
    if not any(s["tag"] == "TOOL" for s in spans):
        extra["_tool_override"] = "write_file" if path_prefixes else ("read_file" if read_prefixes else "external_apis")
    return _rule_labels(cues, "action", require=cues.require, **extra)


def _labels_for_data(text: str, cues: _Cues) -> dict | None:
    """Labels of a law about data that also names an approval, a time or the tool that carries the data."""
    if not cues.entities:
        return None
    names_tool = "TOOL" in cues.tags
    if (cues.require == "human_approval" and not names_tool
            and not cues.category_law and not CLAUSE_RX["TOOL_OR_VERB"].search(text)):
        return _rule_labels(cues, "data", _scope(text, cues.tags, "all_outbound"), verdict="escalate")
    if not names_tool and (cues.require == "time_window"
                           or (RESULT_RX["SINGLE_BOUND_TIME"].search(text) and not OUTBOUND.search(text))):
        return _rule_labels(cues, "data", _scope(text, cues.tags, "n/a"))
    if names_tool and cues.require == "none" and CLAUSE_RX["VIA_PREP"].search(text):
        return _rule_labels(cues, "data", _scope(text, cues.tags, "all_outbound"), _tool_scoped_data=True)
    return None


def _is_action(text: str, cues: _Cues) -> bool:
    return ("TOOL" in cues.tags or cues.require != "none" or ("DURATION" in cues.tags and bool(ACTION.search(text)))
            or (bool(cues.categories) and not cues.entities))


def _labels_from_words(text: str, spans: list[dict], cues: _Cues) -> dict:
    """Labels of any other law. Adds a span for the quoted or named object of a law without a known data type."""
    if ("TOOL" not in cues.tags and not cues.entities and not cues.category_law and cues.tightens
            and CLAUSE_RX["HE_WIRE"].search(text)):
        return _rule_labels(cues, "action", require=cues.require, _tool_override="wire_transfer")
    is_action = _is_action(text, cues)
    if not is_action and not cues.entities and cues.tightens:
        custom = next((m for m in (p.search(text) for p in CUSTOM) if m), None)
        if custom:
            spans.append({"start": custom.start(1), "end": custom.end(1), "tag": "CUSTOM_VALUE"})
            cues = cues._replace(entities=["OTHER"])
    if OUT_OF_SCOPE.search(text) or not cues.tightens or not (is_action or cues.entities):
        return _reject_labels("out_of_scope")
    if not is_action:
        return _rule_labels(cues, "data", _scope(text, cues.tags, "all_outbound"))
    if cues.category_law:
        return _rule_labels(cues, "action", entity=cues.entities, require=cues.require, _categories=cues.category_law)
    return _rule_labels(cues, "action", _action_scope(text, cues.tags), entity=cues.entities, require=cues.require)


def _labels(text: str, spans: list[dict], force: bool = False) -> dict:
    """The labels of one clause: the first kind of law that fits decides. Some kinds also edit `spans` in place."""
    cues = _read_cues(text, spans, force)
    if _has_loosening(text, cues.require):
        return _reject_labels("loosening")
    if not _has_signal(text, cues):
        return _reject_labels("nonsense")
    if cues.budget is not None:
        return _labels_for_budget(text, cues)
    labels = _labels_for_names(text, spans, cues) or _labels_for_constraints(text, spans, cues)
    if labels:
        return labels
    if cues.require == "review_before_enable" and cues.entities and not _REVIEW_CTX.search(text):
        cues = cues._replace(require="none")  # "until reviewed" beside a data type is no review of a tool
    return _labels_for_data(text, cues) or _labels_from_words(text, spans, cues)


def _scope(text, tags, default):
    return "target_agent" if "TARGET" in tags else "logs" if LOGS.search(text) else default


def propose(text: str, force_categories: bool = False) -> tuple[dict, list[dict]]:
    """Labels and spans for one clause, from words alone."""
    spans = _spans(text)
    labels = _labels(text, spans, force_categories)
    labels = {h: v if h.startswith("_") or h in APPLIES[labels["type"]] else None for h, v in labels.items()}
    if labels["type"] != "action":
        spans = [s for s in spans if s["tag"] not in ("TOOL", "DURATION")]
    return labels, sorted(spans, key=_span_start)


def compile_clause(text: str, force_categories: bool = False) -> ParseResult:
    head = text[:MAX_TEXT + 1]
    rej = unsupported_pii_reject(head)
    if rej:
        return rej
    unsup = detect_unsupported_lang(head)
    if unsup:
        return _oos_reject(text, _MSG["unsup_lang"].format(unsup=unsup, display=SUPPORTED_DISPLAY))
    rej = _host_allowlist_reject(head) or _path_reject(head)
    return rej or assemble(text, *propose(head, force_categories))


def parse(text: str) -> ParseResult:
    return compile_law(text, compile_clause)


def parse_file(path) -> list:
    with open(path, encoding="utf-8") as f:
        return [parse(law) for law in split_laws(f.read())]
