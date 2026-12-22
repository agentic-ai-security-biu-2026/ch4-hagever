"""Head labels + char spans -> validated ParseResult with Witness-Based Semantic Conservation Gate.

Shared by the neural model (infer.py) and rule_based.py. The model never writes JSON: deterministic code
builds every field and verifies every exception span, path, port, day-of-week, quorum, per-call threshold,
backticked identifier, PII mention, and coordinated OTHER object has an explicit witness.
"""
import posixpath
import re
from typing import NamedTuple

from parser import normalize as N
from parser.account import account, question
from parser.categories import (
    RISK_CATEGORY_SET,
    extract_explicit_categories,
    extract_explicit_category_spans,
    predict_categories,
)
from parser.labels import APPLIES, HEADS
from parser.lang_router import _LEX, compile_rx
from parser.mentions import (
    _SECRET_ASSET_RE,
    DOMAIN_RE,
    IPV4_RE,
    POSIX_PATH_RE,
    UNSAFE_PATH_RE,
    _analyze_hosts,
    _IoVerbIndex,
    detect_entities,
    extract_cidr_mentions,
    extract_secret_assets,
)
from parser.predicate import (
    excepted_tools,
    is_informed,
    is_no_name,
    is_spared,
    places,
    receivers,
    unclear_receiver,
    without_receivers,
    words,
)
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
_AP: dict[str, str] = _LEX["ASM_PATTERNS"]
_MSG: dict[str, str] = _LEX["ASM_MSGS"]
LITERAL_ENTITY_SET = frozenset(e for e in HEADS["entity"] if e != "OTHER")
QUESTION: dict[str, str] = dict(_LEX["ASM_QUESTIONS"])
LOGS = re.compile("|".join(_LEX["LOGS_ALTS"]), I)

# Semantic Conservation Gate patterns (exported/tested symbols explicit; internal compiled in _RX)
_QUOTED_CMD = re.compile(_AP["QUOTED_CMD"], I)
_EXC_TRIGGER = re.compile("|".join(_LEX["EXC_TRIGGER_ALTS"]), I)
_EXC_ONLY = re.compile("|".join(_LEX["EXC_ONLY_ALTS"]), I)
_OUTSIDE_HOST_RE = re.compile(_AP["OUTSIDE_HOST"], I)
_REVIEW_CTX = re.compile(_AP["REVIEW_CTX"], I)
_CODE_EXEC_BEFORE_RUN = re.compile(_AP["CODE_EXEC_BEFORE_RUN"], I)
REQ_PATTERNS: dict[str, str] = {k: "|".join(v) for k, v in _LEX["REQ_PATTERNS"].items()}
_REQ_CUES = tuple((k, re.compile(p, I)) for k, p in REQ_PATTERNS.items())
_RX = compile_rx("ASM_RX")
_COORD_STOP, _COORD_LIST_SEP = "(?:" + "|".join(_LEX["COORD_STOP_ALTS"]) + ")", _AP["COORD_LIST_SEP"]
_COORD_STOP_RE = re.compile(_COORD_STOP, I)
_SETS = _LEX["ASM_SETS"]
_CONSERVED_PII, _SCOPED_REQUIRES = frozenset(_SETS["CONSERVED_PII"]), frozenset(_SETS["SCOPED_REQUIRES"])


# Words that another check already reads: identifiers inside URLs and paths, reviewer counts and control names
_LITERAL_NOUN = re.compile(rf"^{words('LITERAL_NOUN')}\s+", I)
_COVERED = [_RX["URL_STRIP"], POSIX_PATH_RE, DOMAIN_RE, IPV4_RE, _RX["QUORUM"],
            N.IANA_ZONE, *(pat for _, pat in _REQ_CUES)]


def is_vague_catchall(rules) -> bool:
    return any(r.type == "action" and r.tool is None and not r.categories and r.scope == "n/a"
               and r.require not in _SCOPED_REQUIRES and not r.path_prefixes and not r.host_allowlist
               and not r.except_tools and not r.denied_hosts for r in rules)


def _is_net_action(r) -> bool:
    if r.type != "action" or r.path_prefixes:
        return False
    return (r.tool in (None, "external_api", "external_apis") or "network" in r.categories
            or bool(r.host_allowlist) or bool(_RX["NET_TOOL_CUE"].search(r.tool or "")))


def _target_in_span(target: str, span: str) -> bool:
    t, s = target.strip("`'\" ").lower(), span.lower()
    if len(t) < 2:
        return False
    end = r"[a-z0-9.-]+" if t.endswith("@") else (r"(?![a-z0-9_.@-])" if "@" in t else r"(?![a-z0-9_.-])")
    return bool(re.search(rf"(?<![a-z0-9_.@-]){re.escape(t)}{end}", s)) if t.isascii() else (t in s)


def has_shell_metachar_identifier(text: str) -> bool:
    """True if a backticked identifier or quoted command argument contains shell metacharacters."""
    pats = (_RX["BT_SPAN"], _QUOTED_CMD)
    return any(_RX["SHELL_META"].search(m.group(1)) for pat in pats for m in pat.finditer(text or ""))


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
    kind, words = bad
    return _oos_reject(nl, _MSG["bad_dur_max" if kind == "excessive" else "bad_dur"].format(kind=kind, dur=words))


def _broaden_target(rules: list, pred) -> bool:
    changed = False
    for idx, r in enumerate(rules):
        if r.scope == "target_agent" and pred(r):
            new_sc = "all_outbound" if r.type == "data" else "n/a"
            rules[idx] = r.model_copy(update={"scope": new_sc, "target": None})
            changed = True
    return changed


def _drop_targets(rules: list, nl: str, clars: list[str]) -> bool:
    """A spared or unclear receiver, or an address, is no target: the rule then covers every receiver."""
    names = list(dict.fromkeys(rule.target for rule in rules if rule.target and not is_no_name(rule.target, nl)))
    spared = [name for name in names if is_spared(name, nl)]
    kept = [name for name in names if name not in spared and not re.search(r"\S@\S", name)]
    has_receiver = any(rule.type == "data" or rule.target or rule.verdict == "deny" and rule.require == "none"
                       for rule in rules)  # "escalate to the security team" names no receiver of a call
    unclear = unclear_receiver(kept, nl) if has_receiver and not spared else ""
    clars += [question("receiver", name) for name in spared] + ([question("agent_name", unclear)] if unclear else [])

    def _is_no_target(rule) -> bool:
        return bool(unclear) or rule.target not in kept
    return _broaden_target(rules, _is_no_target)


def _wanted_places(nl: str, named: dict[str, str], forbidden: list[str]) -> list[tuple[str, str | None]]:
    """The scope and the target of each place and each receiver that the clause forbids."""
    agents = [name for name in receivers(nl) if forbidden and not is_informed(name, nl)]
    clear = [name for name in agents if not unclear_receiver([name], nl)]
    is_wide = len(clear) < len(agents) and named.get("all_outbound") != "allowed"  # the question for a name says so
    scopes = dict.fromkeys([*forbidden, *(["all_outbound"] if is_wide else [])])
    return [(scope, None) for scope in scopes] + [("target_agent", name) for name in clear]


def _unsure_places(named: dict[str, str], data: list, has_wrong_place: bool) -> list[str]:
    """The question about places that the clause names without a clear order, or that a rule had wrong."""
    held = {rule.scope for rule in data}
    unsure = [scope for scope, state in named.items()
              if state == "unclear" and (len(named) > 1 or scope not in held) or state == "allowed" and has_wrong_place]
    return [question("place", " and ".join(PLACE_NAME[scope] for scope in unsure))] if unsure else []


def _add_places(rules: list, nl: str, clars: list[str]) -> bool:
    """Give each data rule for every place that the clause controls: a rule for "outside" does not cover logs.

    A rule for a place that the clause allows moves to the place that it forbids, with a question. When the clause
    forbids one place and escalates the other, each place gets its own verdict.
    """
    data = [rule for rule in rules if rule.type == "data" and rule.scope != "n/a"]
    named = places(nl, escalates=any(rule.verdict == "escalate" for rule in data))
    if not named or not data:
        return False
    before = list(rules)
    verdicts = {scope: "deny" if state == "forbidden" else "escalate" for scope, state in named.items()
                if state in ("forbidden", "escalated")}
    own_verdicts = verdicts if len(set(verdicts.values())) > 1 else {}
    wanted = _wanted_places(nl, named, list(verdicts))
    for rule in data:
        for scope, target in wanted:
            verdict = own_verdicts.get(scope, rule.verdict)
            new = rule.model_copy(update={"scope": scope, "target": target, "verdict": verdict})
            rules += [] if new in rules else [new]
    wrong = [rule for rule in data if verdicts and named.get(rule.scope) == "allowed"
             or own_verdicts.get(rule.scope, rule.verdict) != rule.verdict]
    rules[:] = [rule for rule in rules if rule not in wrong]
    clars += _unsure_places(named, data, bool(wrong))
    return rules != before


PLACE_NAME = {"all_outbound": "outside", "logs": "logs"}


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


def _names_held_tools(span: str, rules: list) -> bool:
    """True when the tools of an exception are exactly the tools that the rules block or spare."""
    named = {N.tool_name(m[0]) for m in N.TOOL_ID.finditer(span)}
    if named and named == {r.tool for r in rules if r.type == "action"} and excepted_tools(rules[0].nl):
        return True
    kept_tools = {tool for r in rules if r.type == "action" for tool in r.except_tools}
    return bool(kept_tools) and named == kept_tools


def _span_witnessed(span: str, rules: list, covered_hosts: set[str], covered_paths: set[str]) -> bool:
    """True when the rules hold what an exception names: its tools, controls, hours, and its paths or hosts."""
    if _names_held_tools(span, rules):
        return True
    if _RX["CALENDAR"].search(span) or any(q.kind == "money" for q in N.quantities(span)):
        return False
    controls, names_time = {req for req, pat in _REQ_CUES if pat.search(span)}, bool(_RX["W_TIME"].search(span))
    if not controls <= {r.require for r in rules if r.type == "action"}:
        return False
    if names_time and not any(r.allowed_hours is not None for r in rules):
        return False
    paths = [posixpath.normpath(m.group(1).rstrip(".,;:!?").replace("\\", "/"))
             for m in POSIX_PATH_RE.finditer(_RX["URL_STRIP"].sub(" ", span))]
    if paths:
        return all(p in covered_paths for p in paths)
    return bool(controls) or names_time or any(h.split(":", 1)[0] in span.lower() for h in covered_hosts)


def _apply_req_swap(rules: list, act: list, nl: str, cued: set[str], missing: list[str]) -> bool:
    swap = (("human_approval", "step_up_auth", True) if cued == {"step_up_auth"} and missing == ["step_up_auth"]
            else ("step_up_auth", "human_approval", False)
            if cued == {"human_approval"} and missing == ["human_approval"] else None)
    if not swap or not all(r.require == swap[0] and (not swap[2] or r.verdict == "deny") for r in act):
        return False
    win_s = N.duration_s(nl) if swap[2] else None
    for idx, r in enumerate(rules):
        if r.type == "action" and r.require == swap[0]:
            upd = {"require": swap[1], "within_s": (win_s or r.within_s) if swap[2] else None}
            rules[idx] = r.model_copy(update=upd)
    return True


def _names_window(text: str) -> bool:
    """True for a range of hours or for two clock times."""
    return bool(N.RANGE.search(text)) or len(N.TIMES.findall(text.translate(N.DIGITS))) >= 2


def _named_controls(masked: str) -> dict[str, str]:
    """Each control that the clause names, with its words. A time window that only clock times show has no words."""
    named = {req: m.group(0) for req, pat in _REQ_CUES for m in (pat.search(masked),) if m}
    if N.BUSINESS.search(masked) or _names_window(masked):
        named.setdefault("time_window", "")
    return named


def _add_joined_controls(nl: str, rules: list, act: list, missing: list[str]) -> bool:
    """"Approval and step-up": copy the rules of the first control for each control that no rule has yet."""
    changed, primary = False, [r for r in act if r.require == act[0].require]
    seen = {(r.tool, tuple(r.categories), r.scope, r.target, r.require) for r in act}
    for m_req in (x for x in missing if x != "time_window"):
        win_s = N.duration_s(nl) if m_req in ("step_up_auth", "session_revoke") else None
        for b in primary:
            key = (b.tool, tuple(b.categories), b.scope, b.target, m_req)
            if key not in seen:
                seen.add(key)
                upd = {"require": m_req, "within_s": win_s, "allowed_hours": None, "assumed": False}
                rules.append(b.model_copy(update=upd))
                changed = True
    return changed


def _check_requirements(nl: str, rules: list, has_hours: bool, clars: list[str]) -> bool:
    """Every control that the clause names needs a rule: correct or add one where that is safe, else ask."""
    act = [r for r in rules if r.type == "action"]
    if not act:
        return False
    masked = N.TOOL_ID.sub(" ", nl)
    named = _named_controls(masked)
    compiled = {r.require for r in act} | ({"time_window"} if has_hours else set())
    if any(r.verdict == "escalate" for r in act):
        compiled.add("human_approval")
    missing = sorted(set(named) - compiled)
    if not missing:
        return False
    if _apply_req_swap(rules, act, nl, set(named), missing):
        return True
    if len(named) >= 2 and _RX["CONJUNCTIVE_REQ"].search(masked) and not _RX["DISJUNCTIVE_REQ"].search(masked):
        changed = _add_joined_controls(nl, rules, act, missing)
        clars.append(_MSG["req_conj"].format(reqs=", ".join(sorted(named))))
        return changed
    desc = ", ".join(f"{req} ('{named[req]}')" if named[req] else req for req in missing)
    clars.append(_MSG["req_missing"].format(desc=desc))
    return False


def _filter_hosts(raw_hosts, questions: list[str]) -> list[str]:
    valid = []
    for h in raw_hosts:
        try:
            valid.append(_norm_host_entry(h))
        except ValueError:
            questions.append(_MSG["bad_port"].format(hp=h))
    return sorted(set(valid))


def _audit_exceptions(nl: str, rules: list, chosts: set[str], cpaths: set[str], clars: list[str]):
    triggers = list(_EXC_TRIGGER.finditer(nl))
    changed = False
    for i, m in enumerate(triggers):
        end_pos = triggers[i + 1].start() if i + 1 < len(triggers) else len(nl)
        tail = nl[m.end():end_pos]
        cut = re.search(r"[,;!?]|\.(?!\w)", tail)
        span = (tail[:cut.start()] if cut else tail).strip()
        if span and not _span_witnessed(span, rules, chosts, cpaths):
            prefix = f"Exception '{m.group(0)} {span}' is not fully represented in the compiled rule;"
            if not any(c.startswith(prefix) for c in clars):
                def _in_exc_span(r, s=span):
                    return bool(r.target and _target_in_span(r.target, s))

                inv = _broaden_target(rules, _in_exc_span)
                changed = changed or inv
                clars.append(f"{prefix} {_MSG['exc_broadened' if inv else 'exc_confirm']}")
    return triggers, changed


def _denies_data_to(scope: str, rules: list) -> bool:
    return any(r.type == "data" and r.scope == scope and r.verdict == "deny" for r in rules)


def _audit_target_polarity(nl: str, rules: list, scoped: bool, triggers: list, clars: list[str]):
    """"Only to X" allows X, so a rule that denies X is the wrong way around: deny every receiver, and ask."""
    plain = re.sub(r"[\u064b-\u0652]", "", nl)
    no_prohib = not _RX["EXPLICIT_PROHIB"].search(plain)
    has_excl = bool(_RX["EXCLUSIVITY_CUE"].search(plain))
    is_unscoped = not triggers and not scoped and not any("allowlist" in c.lower() for c in clars)
    only_hit = is_unscoped and bool(_EXC_ONLY.search(plain))
    fail_gate = _denies_data_to("target_agent", rules) and (no_prohib or has_excl)
    excl_data_hit = is_unscoped and no_prohib and has_excl and _denies_data_to("all_outbound", rules)
    if not (fail_gate or only_hit or excl_data_hit):
        return rules, False

    def _should_broaden(r) -> bool:
        return r.verdict == "deny" and (only_hit or r.type == "data")

    changed = _broaden_target(rules, _should_broaden)
    rules = list({r.model_dump_json(): r for r in rules}.values()) if changed else rules
    clars.append(_MSG["excl_broadened" if changed else "excl_confirm"])
    return rules, changed


def _allow_host(host: str, rules: list, chosts: set[str], clars: list[str]) -> bool:
    """Put a host on the allowlist of each rule for network calls, or ask when there is no such rule."""
    acts = [i for i, r in enumerate(rules) if _is_net_action(r)]
    if not acts:
        tools = ", ".join(dict.fromkeys(r.tool for r in rules
                                        if r.type == "action" and not r.path_prefixes and r.tool))
        clars.append(_MSG["outside_non_net" if tools else "outside_data"].format(h=host, tool=tools))
        return False
    for idx in acts:
        merged_hl = sorted(set(rules[idx].host_allowlist) | {host})
        rules[idx] = rules[idx].model_copy(update={"host_allowlist": merged_hl})
    chosts.add(host)
    return True


def _allow_outside_hosts(nl: str, rules: list, chosts: set[str], clars: list[str]) -> bool:
    """"Outside corp.example" allows that host: it is no target, and the rules for network calls must allow it."""
    changed = False
    for m in _OUTSIDE_HOST_RE.finditer(nl):
        h = m.group(1).lower().rstrip(".")

        def _matches_outside(r, host=h) -> bool:
            return bool(r.target and _target_in_span(r.target.lstrip("@"), host))

        changed = _broaden_target(rules, _matches_outside) or changed
        if h in chosts or h.split(":", 1)[0] in {ch.split(":", 1)[0] for ch in chosts}:
            continue
        if "@" in h:
            clars.append(_MSG["outside_email"].format(h=h))
            continue
        changed = _allow_host(h, rules, chosts, clars) or changed
    return changed


def _unheld_denied_hosts(rules: list, denied: list[str], clars: list[str]) -> list[str]:
    """Questions for forbidden hosts beside an allowlist, when no rule and no earlier question names them."""
    held = {h for r in rules if r.type == "action" for h in r.denied_hosts}
    return [_MSG["denied_host"].format(dh=dh) for dh in denied if dh not in held
            and not any(dh in c or dh.split(":", 1)[0] in c for c in clars)]


def _dropped_ports(no_url: str, chosts: set[str]) -> list[str]:
    """Questions for a port in the law when the rules hold only its host."""
    questions = []
    for m in DOMAIN_RE.finditer(no_url):
        h, port = m.group(1).lower().rstrip("."), m.group(2)
        if port and h in chosts and f"{h}:{port}" not in chosts and f"{h}:*" not in chosts:
            questions.append(_MSG["port_drop"].format(port=port, h=h))
    return questions


def _domain_lists(no_url: str) -> list[list[str]]:
    """The domains of the text in groups: "a.com, b.com and c.com" is one group."""
    groups, prev_end = [], 0
    for m in DOMAIN_RE.finditer(no_url):
        h = m.group(1).lower().rstrip(".")
        if groups and _RX["CONJ_SEP"].fullmatch(no_url[prev_end:m.start()]):
            groups[-1].append(h)
        else:
            groups.append([h])
        prev_end = m.end()
    return groups


def _add_listed_targets(no_url: str, rules: list) -> bool:
    """A data rule for one domain of a list needs a copy for each other domain of that list."""
    changed, groups = False, _domain_lists(no_url)
    targets = [r for r in rules if r.type == "data" and r.scope == "target_agent" and r.target]
    seen_dt = {(tuple(r.entities), r.custom_value, r.target.strip("`'\" @").lower()) for r in targets}
    for r in targets:
        tgt = r.target.strip("`'\" @").lower()
        for dh in (h for group in groups if len(group) >= 2 and tgt in group for h in group):
            key = (tuple(r.entities), r.custom_value, dh)
            if key not in seen_dt:
                seen_dt.add(key)
                rules.append(r.model_copy(update={"target": dh}))
                changed = True
    return changed


def _audit_outside(nl: str, no_url: str, rules: list, chosts: set[str], denied: list[str], inv: list[str], clars):
    """Check allowed and forbidden hosts, their ports, and lists of domains. True when a rule changed."""
    changed = _allow_outside_hosts(nl, rules, chosts, clars)
    clars += [_MSG["bad_host"].format(hp=hp) for hp in inv]
    clars += _unheld_denied_hosts(rules, denied, clars) if chosts else []
    clars += _dropped_ports(no_url, chosts)
    return _add_listed_targets(no_url, rules) or changed


def _audit_paths(no_url: str, cpaths: set[str], is_read_gov, clars) -> None:
    bad_m = list(UNSAFE_PATH_RE.finditer(no_url))
    bad_spans = [m.span() for m in bad_m]
    clars += [_MSG["path_unsafe"].format(p=m.group(0).rstrip(".,;:!?")) for m in bad_m]
    for m in POSIX_PATH_RE.finditer(no_url):
        p = m.group(1).rstrip(".,;:!?")
        if p.startswith("//") or any(m.start() < be and bs < m.end() for bs, be in bad_spans):
            continue
        np = posixpath.normpath(p.replace("\\", "/"))
        if ".." in p.replace("\\", "/").split("/"):
            clars.append(_MSG["path_trav"].format(p=p, np=np))
        if p not in cpaths:
            why = _MSG["path_read" if is_read_gov(m.start()) else "path_deny"]
            clars.append(_MSG["path_unenf"].format(np=np, why=why))


def _missing_personal_data(nl: str, rules: list, cents: set[str]) -> list[str]:
    """The kinds of personal data in the law that no rule holds. The name of a blocked tool is not data."""
    tnames = {r.tool for r in rules if r.type == "action" and r.tool}

    def _mask_tool_bt(m: re.Match[str]) -> str:
        ok = N.tool_name(m.group(1)) in tnames and _RX["TOOL_INVOKE_PREFIX"].search(nl[:m.start()])
        return " " * len(m.group(0)) if ok else m.group(0)

    pii_nl = re.sub(r"`([^`]+)`", _mask_tool_bt, nl) if tnames else nl
    return [e for e in detect_entities(pii_nl) if e in _CONSERVED_PII and e not in cents]


def _missing_list_items(nl: str, rules: list, cents: set[str]) -> list[str]:
    """Questions for "X and Y" when a rule holds the object or the target X and no rule holds Y."""
    questions = []
    cov = " ".join(x.lower() for r in rules for x in ((r.custom_value if r.type == "data" else None), r.target) if x)
    coords = ([(r.custom_value, "Coordinated object") for r in rules
               if r.type == "data" and "OTHER" in r.entities and r.custom_value]
              + [(r.target, "Coordinated target") for r in rules if r.target])
    for val, label in coords:
        pat = re.compile(re.escape(val) + rf"`?{_COORD_LIST_SEP}`?([^\W\d_][\w-]*(?:\s+[^\W\d_][\w-]*){{0,2}}?)"
                         rf"(?=\s+{_COORD_STOP}(?!\w)|[,;.!?]|$)", I)
        cm = pat.search(nl)
        bl = cm.group(1).strip().lower() if cm else ""
        if cm and bl not in cov and not (_COORD_STOP_RE.fullmatch(bl)
                                         or any(e in cents for e in detect_entities(cm.group(1)))):
            questions.append(_MSG["coord_miss"].format(label=label, found=cm.group(1).strip(), val=val))
    return questions


def _audit_pii_coord(nl: str, rules: list, cents: set[str], clars: list[str]) -> None:
    """Ask about personal data and list items that no rule holds."""
    missing_pii = _missing_personal_data(nl, rules, cents)
    clars += [_MSG["missing_pii"].format(ents=", ".join(missing_pii))] if missing_pii else []
    clars += _missing_list_items(nl, rules, cents)


def _check_action_ttls(nl: str, rules: list, clars: list[str]) -> bool:
    changed = False
    for idx, r in enumerate(rules):
        if r.type != "action":
            continue
        if r.require == "session_revoke" and r.within_s is not None and r.within_s > 3600:
            clars.append(_MSG["revoke_long"].format(within_s=r.within_s))
        if r.require == "step_up_auth" and r.within_s is not None and r.within_s > 86400:
            clars.append(_MSG["stepup_long"].format(within_s=r.within_s))
        if r.require in ("step_up_auth", "session_revoke") and r.within_s is None:
            recovered = N.duration_s(nl)
            if recovered is not None:
                rules[idx] = r.model_copy(update={"within_s": recovered})
                changed = True
            elif r.require == "step_up_auth" and _RX["STEPUP_TTL_CUE"].search(nl):
                clars.append(_MSG["stepup_ttl"])
    return changed


class _Held(NamedTuple):
    """What the rules hold before the checks change them. `_audit_outside` adds each host that it gives to a rule."""
    paths: set[str]
    hosts: set[str]
    entities: set[str]
    has_hours: bool
    has_control: bool


def _held_fields(rules: list) -> _Held:
    actions = [r for r in rules if r.type == "action"]
    return _Held(
        paths={p for r in actions for p in r.path_prefixes},
        hosts={h for r in actions for h in r.host_allowlist},
        entities={e for r in rules if r.type == "data" for e in r.entities},
        has_hours=any(r.allowed_hours is not None for r in rules),
        has_control=any(r.require != "none" for r in actions))


def _guard_text(nl: str, res: ParseResult) -> ParseResult | None:
    """The reject for a text that no rule may come from. A loosening keeps its own reject."""
    if res.rejected and res.rejected.reason == "loosening":
        return None
    if len(nl) > MAX_TEXT:
        return _oos_reject(nl, f"Input exceeds maximum policy length ({MAX_TEXT} characters).")
    return _guard_reject(nl)


def _audit_controls(nl: str, rules: list, held: _Held, clars: list[str]) -> tuple[list, bool]:
    """Check exceptions, controls, their durations and the direction of "only". Returns the rules to go on with."""
    triggers, exc_changed = _audit_exceptions(nl, rules, held.hosts, held.paths, clars)
    req_changed = _check_requirements(nl, rules, held.has_hours, clars)
    ttl_changed = _check_action_ttls(nl, rules, clars)
    clars += [_MSG["wildcard_host"].format(h=h) for h in sorted(held.hosts) if h.startswith("*.")]
    is_scoped = bool(held.hosts or held.paths or held.has_hours or held.has_control
                     or any(r.type == "action" and (r.budget or r.except_tools) for r in rules))
    rules, pol_changed = _audit_target_polarity(nl, rules, is_scoped, triggers, clars)
    return rules, exc_changed or req_changed or ttl_changed or pol_changed


def _unheld_calendar(nl: str) -> list[str]:
    """Days and reviewer counts, which no rule field can hold."""
    found = {"calendar": _RX["CALENDAR"].search(nl), "quorum": _RX["QUORUM"].search(nl)}
    return [_MSG[message].format(val=match.group(0)) for message, match in found.items() if match]


def _unclear_hours(nl: str, rules: list) -> list[str]:
    """Hours that start when they end, and a single clock time where a window needs two."""
    questions = [_MSG["empty_hours"].format(a=r.allowed_hours[0], b=r.allowed_hours[1])
                 for r in rules if r.allowed_hours and r.allowed_hours[0] == r.allowed_hours[1]]
    is_single = _RX["SINGLE_BOUND_TIME"].search(nl) and not _names_window(nl)
    return questions + ([_MSG["single_time"]] if is_single else [])


def _with_findings(res: ParseResult, rules: list, clars: list[str], changed: bool) -> ParseResult:
    """The result with the checked rules and questions, or the same object when the checks found nothing."""
    questions = list(dict.fromkeys(clars))
    low = res.low_confidence or bool(questions)
    if not changed and questions == res.clarifications and res.low_confidence == low:
        return res
    update = {"clarifications": questions, "low_confidence": low}
    update |= {"rules": rules, "readback": " ".join(readback(r) for r in rules)} if changed else {}
    return res.model_copy(update=update)


def audit_semantic_conservation(text: str, res: ParseResult) -> ParseResult:
    """Verify exception spans, requirements, calendar, quorum, thresholds, paths, ports, PII, and OTHER."""
    nl = (text or "").strip()
    rej = _guard_text(nl, res)
    if rej:
        return rej
    if not res.rules:
        return res
    rules, clars = list(res.rules), list(res.clarifications)
    clars += [f"CIDR range '{c}' is not representable as a single host_allowlist entry; "
              f"specify explicit hostnames or IP addresses." for c in extract_cidr_mentions(nl)]
    _, denied, invalid, _ = _analyze_hosts(nl)
    held, no_url = _held_fields(rules), _RX["URL_STRIP"].sub(" ", nl)
    rules, changed = _audit_controls(nl, rules, held, clars)
    changed = changed or _audit_outside(nl, no_url, rules, held.hosts, denied, invalid, clars)
    clars += _unheld_calendar(nl)
    _audit_paths(no_url, held.paths, _IoVerbIndex(no_url).is_read_governed, clars)
    _audit_pii_coord(nl, rules, held.entities, clars)
    clars += _unclear_hours(nl, rules)
    hosts = [h for h in denied if not any(h in c for c in clars)]
    changed = _add_places(rules, nl, clars) or changed
    changed = _drop_targets(rules, nl, clars) or changed
    clars += account(nl, rules, hosts, _COVERED, detect_entities)
    return _with_findings(res, rules, clars, changed)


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
