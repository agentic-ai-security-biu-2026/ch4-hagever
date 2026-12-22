"""The conservation check: finished rules must hold everything that the law says.

It reads the law again and compares it with the rules: exceptions, controls, hosts, paths, personal data, hours and
places. Where a rule says too little, the check makes it stricter or asks the administrator. The accounting check in
account.py runs last, over what is left.
"""
import posixpath
import re
from typing import NamedTuple

from parser import normalize as N
from parser.account import account, question
from parser.guards import _guard_reject, _oos_reject
from parser.lexicon import LEXICON, alternatives
from parser.mentions import (
    _REQ_CUES,
    DOMAIN_RE,
    IPV4_RE,
    POSIX_PATH_RE,
    RESULT_RX,
    UNSAFE_PATH_RE,
    _IoVerbIndex,
    _analyze_hosts,
    _host_name,
    detect_entities,
    extract_cidr_mentions,
)
from parser.predicate import (
    excepted_tools,
    is_informed,
    is_no_name,
    is_spared,
    places,
    receivers,
    unclear_receiver,
)
from parser.readback import readback
from parser.schema import MAX_TEXT, ParseResult

I = re.IGNORECASE
_RESULT_PATTERNS: dict[str, str] = LEXICON["result_patterns"]
_MSG: dict[str, str] = LEXICON["result_messages"]
PLACE_NAME = {"all_outbound": "outside", "logs": "logs"}
_EXC_TRIGGER = re.compile(alternatives("exception_words"), I)
_EXC_ONLY = re.compile(alternatives("only_to_receiver"), I)
_OUTSIDE_HOST_RE = re.compile(_RESULT_PATTERNS["OUTSIDE_HOST"], I)
_COORD_STOP, _COORD_LIST_SEP = "(?:" + alternatives("target_list_stop") + ")", _RESULT_PATTERNS["COORD_LIST_SEP"]
_COORD_STOP_RE = re.compile(_COORD_STOP, I)
_CONSERVED_PII = frozenset(LEXICON["result_checks"]["CONSERVED_PII"])
# Words that another check already reads: identifiers inside URLs and paths, reviewer counts and control names
_COVERED = [RESULT_RX["URL_STRIP"], POSIX_PATH_RE, DOMAIN_RE, IPV4_RE, RESULT_RX["QUORUM"],
            N.IANA_ZONE, *(pat for _, pat in _REQ_CUES)]


def _is_net_action(r) -> bool:
    if r.type != "action" or r.path_prefixes:
        return False
    return (r.tool in (None, "external_api", "external_apis") or "network" in r.categories
            or bool(r.host_allowlist) or bool(RESULT_RX["NET_TOOL_CUE"].search(r.tool or "")))


def _target_in_span(target: str, span: str) -> bool:
    t, s = target.strip("`'\" ").lower(), span.lower()
    if len(t) < 2:
        return False
    end = r"[a-z0-9.-]+" if t.endswith("@") else (r"(?![a-z0-9_.@-])" if "@" in t else r"(?![a-z0-9_.-])")
    return bool(re.search(rf"(?<![a-z0-9_.@-]){re.escape(t)}{end}", s)) if t.isascii() else (t in s)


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


def _normal_path(path: str) -> str:
    """The path as the rules write it: forward slashes, and no "." or ".." parts."""
    return posixpath.normpath(path.replace("\\", "/"))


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
    if RESULT_RX["CALENDAR"].search(span) or any(q.kind == "money" for q in N.quantities(span)):
        return False
    controls, names_time = {req for req, pat in _REQ_CUES if pat.search(span)}, bool(RESULT_RX["W_TIME"].search(span))
    if not controls <= {r.require for r in rules if r.type == "action"}:
        return False
    if names_time and not any(r.allowed_hours is not None for r in rules):
        return False
    paths = [_normal_path(m.group(1).rstrip(".,;:!?"))
             for m in POSIX_PATH_RE.finditer(RESULT_RX["URL_STRIP"].sub(" ", span))]
    if paths:
        return all(p in covered_paths for p in paths)
    return bool(controls) or names_time or any(_host_name(h) in span.lower() for h in covered_hosts)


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
    has_and, has_or = RESULT_RX["CONJUNCTIVE_REQ"].search(masked), RESULT_RX["DISJUNCTIVE_REQ"].search(masked)
    if len(named) >= 2 and has_and and not has_or:
        changed = _add_joined_controls(nl, rules, act, missing)
        clars.append(_MSG["req_conj"].format(reqs=", ".join(sorted(named))))
        return changed
    desc = ", ".join(f"{req} ('{named[req]}')" if named[req] else req for req in missing)
    clars.append(_MSG["req_missing"].format(desc=desc))
    return False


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
    no_prohib = not RESULT_RX["EXPLICIT_PROHIB"].search(plain)
    has_excl = bool(RESULT_RX["EXCLUSIVITY_CUE"].search(plain))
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
        if h in chosts or _host_name(h) in {_host_name(held) for held in chosts}:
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
            and not any(dh in c or _host_name(dh) in c for c in clars)]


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
        if groups and RESULT_RX["CONJ_SEP"].fullmatch(no_url[prev_end:m.start()]):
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
        np = _normal_path(p)
        if ".." in p.replace("\\", "/").split("/"):
            clars.append(_MSG["path_trav"].format(p=p, np=np))
        if p not in cpaths:
            why = _MSG["path_read" if is_read_gov(m.start()) else "path_deny"]
            clars.append(_MSG["path_unenf"].format(np=np, why=why))


def _missing_personal_data(nl: str, rules: list, cents: set[str]) -> list[str]:
    """The kinds of personal data in the law that no rule holds. The name of a blocked tool is not data."""
    tnames = {r.tool for r in rules if r.type == "action" and r.tool}

    def _mask_tool_bt(m: re.Match[str]) -> str:
        ok = N.tool_name(m.group(1)) in tnames and RESULT_RX["TOOL_INVOKE_PREFIX"].search(nl[:m.start()])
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
            elif r.require == "step_up_auth" and RESULT_RX["STEPUP_TTL_CUE"].search(nl):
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
    found = {"calendar": RESULT_RX["CALENDAR"].search(nl), "quorum": RESULT_RX["QUORUM"].search(nl)}
    return [_MSG[message].format(val=match.group(0)) for message, match in found.items() if match]


def _unclear_hours(nl: str, rules: list) -> list[str]:
    """Hours that start when they end, and a single clock time where a window needs two."""
    questions = [_MSG["empty_hours"].format(a=r.allowed_hours[0], b=r.allowed_hours[1])
                 for r in rules if r.allowed_hours and r.allowed_hours[0] == r.allowed_hours[1]]
    is_single = RESULT_RX["SINGLE_BOUND_TIME"].search(nl) and not _names_window(nl)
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
    held, no_url = _held_fields(rules), RESULT_RX["URL_STRIP"].sub(" ", nl)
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
