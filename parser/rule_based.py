"""Rule-based parser: keyword patterns -> head labels + char spans -> shared assemble().

Deterministic baseline and offline fallback when neural ONNX weights are absent.
Deterministic, no ML dependencies.
"""
import re
import unicodedata
from typing import NamedTuple

from parser import normalize as N
from parser.account import account, allowed_tools, is_opposite, question
from parser.assemble import (
    _CODE_EXEC_BEFORE_RUN,
    _COVERED,
    _REVIEW_CTX,
    _RX,
    LOGS,
    REQ_PATTERNS,
    _oos_reject,
    _shell_meta_reject,
    assemble,
    has_shell_metachar_identifier,
)
from parser.categories import (
    RISK_CATEGORY_SET,
    category_cues,
    extract_explicit_categories,
)
from parser.labels import APPLIES
from parser.lang_router import _INVISIBLE as INVISIBLE
from parser.lang_router import (
    _LEX,
    SUPPORTED_DISPLAY,
    SUPPORTED_PACKS,
    detect_lang,
    detect_unsupported_lang,
    fold_mixed_word,
)
from parser.mentions import (
    _R,
    _SECRET_ASSET_RE,
    ADDRESS,
    DOMAIN_RE,
    ENTITY,
    IPV4_RE,
    POSIX_PATH_RE,
    TOOL_NOUN,
    UNSAFE_PATH_RE,
    URL_HOST_RE,
    _analyze_hosts,
    _IoVerbIndex,
    _PolarityIndex,
    detect_entities,
    extract_cidr_mentions,
    extract_secret_assets,
)
from parser.predicate import (
    excepted_receivers,
    excepted_tools,
    is_negated,
    missing_control,
    names_everyone,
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


def _any_of(key: str) -> str:
    """Join the named pattern groups of one lexicon entry, in file order: the first alternative that fits wins."""
    return "|".join(pattern for group in _LEX[key].values() for pattern in group)


_RBP, _MSG = _LEX["RB_PATTERNS"], _LEX["RB_MSGS"]
LOOSEN = re.compile(rf"\b({_any_of('LOOSEN_EN_WORDS')})\b|{_any_of('LOOSEN_PHRASES')}", I)
NEGATED = re.compile(_RBP["NEGATED"], I)
ONLY = _RBP["ONLY"]
ONLY_BEFORE = re.compile(rf"({ONLY})\b[^.,;!?]{{0,90}}$", I)  # "only allowed", "רק מותר"
ONLY_AFTER = re.compile(rf"[^.,;!?]{{0,40}}?({ONLY})", I)  # "permitted only between", "מותר ... רק בין"
TIGHTEN, OUT_OF_SCOPE = re.compile(_RBP["TIGHTEN"], I), re.compile(_RBP["OUT_OF_SCOPE"], I)
COMMON = re.compile(_RBP["COMMON"], I)
REQUIRE = [(lbl, re.compile("|".join(p for p in (
    REQ_PATTERNS[rk] if rk else "", "|".join(_LEX[ek]) if ek else "", _RBP[rawk] if rawk else "",
) if p), I)) for lbl, rk, ek, rawk in _LEX["RB_REQUIRE_SPEC"]]
ACTION, OUTBOUND = re.compile(_RBP["ACTION"], I), re.compile("|".join(_LEX["OUTBOUND_ALTS"]), I)

VERB = _RBP["VERB"]
_RAW_SPANS = [tuple(x) for x in _LEX["RB_SPANS"]]
_RAW_SPANS.insert(_LEX["RB_SPANS_EXT_IDX"], ("TOOL", "(?i)" + N.EXTERNAL_API.pattern, 0))
SPANS = [(tag, re.compile(p), g) for tag, p, g in _RAW_SPANS]  # case-sensitive: tools are lowercase
CUSTOM = [re.compile(_RBP["CUSTOM_EN"], I), re.compile(_RBP["CUSTOM_HE"])]


def _span_start(span: dict) -> int:
    return span["start"]


def _coordinated_target_spans(text: str, taken: set[int]) -> list[dict]:
    """The names in a list of receivers ("agents A, B or C"). Adds their characters to `taken`."""
    found = []
    for m in _R["COORD_TARGET"].finditer(text):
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
    return sorted(found, key=_span_start)


TOOL_WORD = re.compile("|".join(_LEX["TOOL_WORD_ALTS"]), I)
UNSUPPORTED_PII = re.compile("|".join(_LEX["UNSUPPORTED_PII_ALTS"]), I)
_GENERIC_DATA_HEADS = frozenset(_LEX["_GENERIC_DATA_HEADS"])
_GENERIC_DATA_MODS = frozenset(_LEX["_GENERIC_DATA_MODS"])
_ACTION_VERB_HEADS = frozenset(VERB.split("|")) | set(N.GERUND.values())
_BARE_TOOL_IDS = frozenset(_RBP["BARE_TOOL_IDS"])


def has_slash_tool(text: str) -> bool:
    return bool(_R["BACKTICK_TOOL"].search(text or ""))


_READ_PATH_RESTRICT_RE = re.compile(
    r"\b(?:only\s+read(?:s|ing)?|read(?:s|ing)?\s+(?:files?\s+)?only"
    r"|(?:limit|restrict|confine|scope)(?:s|ed|ing)?\s+(?:filesystem\s+|file\s+)?reads?(?:\s+access)?\s+to"
    r"|(?:limit|restrict|confine|scope)(?:s|ed|ing)?\s+`?read_files?`?\s+to"
    r"|reads?\s+(?:are\s+|is\s+)?(?:limited|restricted|confined|scoped)\s+to"
    r"|(?:limited|restricted|confined|scoped)\s+(?:only\s+)?to\s+reading"
    r"|read_files?\b.{0,30}?\b(?:only|limit|restrict))\b"
    r"|(?<![א-ת])(?:לקרוא|קריא[הת])\s+(?:רק|בלבד)(?![א-ת])"
    r"|(?<![א-ת])(?:הגבל\w*|להגביל|מוגבל\w*)\s+[^.,;!?]{0,25}(?:קריא[הת]|לקרוא)(?![א-ת])",
    I,
)


_ASCII_ALPHA_RE = re.compile(r"[A-Za-z]")
_WORD_TOK_RE = re.compile(r"\w+")


def _has_path_ctx(text: str) -> bool:
    return bool(_R["PATH_WRITE_CTX"].search(text) and _R["PATH_RESTRICT"].search(text))


def _has_read_path_ctx(text: str) -> bool:
    return bool(_READ_PATH_RESTRICT_RE.search(text))


def extract_unsafe_paths(text: str) -> list[str]:
    no_url = _RX["URL_STRIP"].sub(" ", text)
    return list(dict.fromkeys(m.group(0).rstrip(".,;:!?") for m in UNSAFE_PATH_RE.finditer(no_url)))


def _extract_scoped_paths(text: str, *, mode: str) -> list[str]:
    """Return allowed POSIX path prefixes for mode='write' or mode='read', excluding unsafe/denied paths."""
    is_read, has_wctx = mode == "read", _has_path_ctx(text)
    if (not _has_read_path_ctx(text)) if is_read else (not has_wctx):
        return []
    no_url = _RX["URL_STRIP"].sub(N._blank_match, text)
    bad = [m.span() for m in UNSAFE_PATH_RE.finditer(no_url)]
    pol_idx, io_idx, found = _PolarityIndex(text), _IoVerbIndex(text), set()
    for m in POSIX_PATH_RE.finditer(no_url):
        p = m.group(1).rstrip(".,;:!?")
        if (not p or p.startswith("//") or any(m.start() < be and bs < m.end() for bs, be in bad)
                or pol_idx.at(m.start()) == "deny"):
            continue
        ok = (not io_idx.is_write_governed(m.start()) and (io_idx.is_read_governed(m.start()) or not has_wctx)
              if is_read else not io_idx.is_read_governed(m.start()))
        if ok:
            found.add(p)
    return sorted(found)


def extract_path_prefixes(text: str) -> list[str]:
    """Return write-allowed POSIX path prefixes, excluding read-governed, denied, and unsafe paths."""
    return _extract_scoped_paths(text, mode="write")


def extract_read_path_prefixes(text: str) -> list[str]:
    """Return read-allowed POSIX path prefixes for strict read-restriction policies."""
    return _extract_scoped_paths(text, mode="read")


def _path_reject(text: str) -> ParseResult | None:
    if has_shell_metachar_identifier(text):
        return None
    if detect_entities(text) or extract_path_prefixes(text) or extract_read_path_prefixes(text):
        return None
    if _has_path_ctx(text):
        bad = extract_unsafe_paths(text)
        if bad:
            clars = [_MSG["bad_path_clar"].format(p=p) for p in bad]
            return _oos(text, _MSG["bad_path_rej"].format(paths=", ".join(bad)), clars=clars)
    no_url = _RX["URL_STRIP"].sub(N._blank_match, text)
    pol_idx = _PolarityIndex(text)
    io_idx = _IoVerbIndex(text)
    has_wctx = _has_path_ctx(text) or bool(_R["PATH_WRITE_CTX"].search(text))
    denied_paths: list[str] = []
    for m in POSIX_PATH_RE.finditer(no_url):
        p = m.group(1).rstrip(".,;:!?")
        if not p or p.startswith("//"):
            continue
        governed = io_idx.is_read_governed(m.start()) or io_idx.is_write_governed(m.start()) or has_wctx
        if governed and pol_idx.at(m.start()) == "deny":
            denied_paths.append(p)
    if denied_paths:
        uniq = list(dict.fromkeys(denied_paths))
        msg = _MSG["path_deny_rej"].format(paths=", ".join(uniq))
        return _oos(text, msg, clars=[msg])
    return None


def _has_host_ctx(text: str) -> bool:
    return bool(_R["HOST_RESTRICT"].search(text) and _R["HOST_EGRESS_CTX"].search(text))


def extract_host_allowlist(text: str) -> tuple[list[str], bool] | None:
    """Return (allowed_hosts, unspecified) for egress/HTTP host allowlists, preserving :port and :*."""
    if not _has_host_ctx(text):
        return None
    allowed, denied, invalid, conflicts = _analyze_hosts(text)
    if allowed:
        return allowed, False
    if invalid or conflicts or extract_cidr_mentions(text):
        return [], False
    return ([], True) if _R["UNSPEC_ALLOWLIST"].search(text) and not denied else None


def extract_denied_hosts(text: str) -> list[str]:
    """Hosts that no request may reach ("never send requests to evil.com"), when the law is not about certain data."""
    allowed, denied, invalid, _ = _analyze_hosts(text)
    if not denied or allowed or invalid or detect_entities(text) or extract_secret_assets(text):
        return []
    portless = [host for host in denied if ":" not in host]
    return portless if len(portless) == len(denied) and _is_generic_data_share(text) else []


def has_typed_slot(text: str) -> bool:
    """True when words alone fix a field that the model has no label for: a limit, path, host, tool list or category."""
    limits, limit_questions = N.limits(text)
    if limits or limit_questions or has_arg_constraint(text) or _host_allowlist_reject(text):
        return True
    return bool(not detect_entities(text) and (category_law(text) or _path_reject(text)))


def _host_allowlist_reject(text: str) -> ParseResult | None:
    if not _has_host_ctx(text) or detect_entities(text):
        return None
    allowed, _, invalid, conflicts = _analyze_hosts(text)
    cidrs = extract_cidr_mentions(text)
    if allowed or not (invalid or conflicts or cidrs):
        return None
    if cidrs and not (conflicts or invalid):
        return _oos(text, _MSG["cidr_rej"].format(cidrs=", ".join(cidrs)),
                    clars=[_MSG["cidr_clar"].format(cidr=c) for c in cidrs])
    items, ck, rk = (conflicts, "conflict_clar", "conflict_rej") if conflicts else (
        invalid, "bad_port_clar", "bad_port_rej")
    return _oos(text, _MSG[rk].format(hosts=", ".join(items)), clars=[_MSG[ck].format(h=h) for h in items])


def has_arg_constraint(text: str) -> bool:
    return bool(extract_path_prefixes(text) or extract_read_path_prefixes(text)
                or extract_host_allowlist(text) is not None or extract_denied_hosts(text)
                or ((allowed_tools(text) or excepted_tools(text)) and not detect_entities(text)))


_oos = _oos_reject


def unsupported_pii_reject(text: str) -> ParseResult | None:
    """Reject unrecognized PII/regulated data nouns honestly rather than hijacking into a blanket tool ban."""
    clean = sanitize(text or "")
    head = clean[:MAX_TEXT + 1]
    matches = list(dict.fromkeys(m.group(0).strip() for m in UNSUPPORTED_PII.finditer(head)))
    is_tool_only = TOOL_NOUN.search(head) and not _R["CONTAINS_WORD"].search(head)
    if not matches or loosening_veto(head) or is_tool_only:
        return None
    return _oos(clean, _MSG["unsup_pii"].format(matches=", ".join(matches)))


def is_review_before_enable_law(text: str) -> bool:
    """True for Policy G style provenance/review-before-enable laws (keeps ONNX/rule-based parity)."""
    head = sanitize(text or "")[:MAX_TEXT + 1]
    if loosening_veto(head) or OUT_OF_SCOPE.search(head) or has_arg_constraint(head):
        return False
    has_action = TIGHTEN.search(head) or N.DENY.search(head) or _R["FAIL_CLOSED"].search(head)
    return bool(_R["REVIEW_SUBJ"].search(head) and _R["REVIEW_GATE"].search(head) and has_action)


def _is_generic_data_share(text: str) -> bool:
    """True iff the object right after a data-sharing verb uses only generic data nouns/modifiers."""
    m = _R["DATA_SHARE_VERB"].search(text)
    if not m:
        return True
    after = text[m.end():]
    stop = _R["OBJ_STOP"].search(after)
    chunk = re.sub(r"['’]s\b", "", after[:stop.start()] if stop else after)
    words = [w.lower() for w in re.findall(r"[A-Za-z]+(?:-[A-Za-z]+)*", chunk)]
    if not words:
        return True
    allowed = _GENERIC_DATA_HEADS | _GENERIC_DATA_MODS
    return any(w in _GENERIC_DATA_HEADS for w in words) and all(w in allowed for w in words)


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
        cats == ["outbound"] and not force and not _R["ACTION_CLASS_WORD"].search(text)
        and _R["DATA_SHARE_VERB"].search(text) and not _is_generic_data_share(text)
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


_BUDGET_TOOLS = tuple((re.compile(p, I), t) for p, t in _RBP["BUDGET_TOOLS"])
_BOUNDED_GRANT_VERBS = frozenset({"allow", "allowed", "permit", "permitted"})
_ALLOW_NO_AFTER = re.compile(r"^\s+(?:no|none|nothing)\b", I)
_ALLOW_NO_CONTROL_RE = re.compile(
    r"\b(?:approv\w*|step[- ]?up|mfa|2fa|auth\w*|reviews?|scans?|scann\w*|revocation"
    r"|checks?|gates?|rules?|polic(?:y|ies)|laws?|restrictions?|limits?|blocks?|blocking"
    r"|bans?|guards?|enforcer|controls?|prohibitions?|requirements?|windows?|sign[- ]?off"
    r"|verif\w*|oversight|audit\w*|redaction|filter\w*|enforcement|monitoring)\b",
    I,
)
_APPROVAL_PHRASES = frozenset({
    "are fine", "is fine", "are ok", "is ok", "are okay", "is okay",
    "are allowed", "is allowed", "are permitted", "is permitted",
    "allowed", "permitted",
})
_READ_ONLY_PATH_BEFORE = re.compile(
    r"(?:read(?:ing)?|reads?)\s+(?:from|in|under|files?\s+(?:from|in|under))\s+(/\S+)"
    r"(?:\s+(?:is|are))?\s*$",
    I,
)


def _has_time_window(text: str) -> bool:
    return bool(
        N.RANGE.search(text) or N.BUSINESS.search(text) or len(N.TIMES.findall(text.translate(N.DIGITS))) >= 2
    )


def _infer_require(text: str) -> str:
    require = next((label for label, pat in REQUIRE if pat.search(text)), "none")
    if require != "none":
        return require
    if _has_time_window(text):
        return "time_window"
    if is_review_before_enable_law(text):
        return "review_before_enable"
    return "code_scan" if _CODE_EXEC_BEFORE_RUN.search(text) and not _REVIEW_CTX.search(text) else "none"


def _is_benign_revoke(matched: str, after: str, has_without_gate: bool) -> bool:
    if re.match(r"revoke\s+", matched, I) and not _R["POLICY_CONTROL_NOUN"].search(matched):
        return True
    return bool(
        _R["HE_REVOKE_VERB"].match(matched) and not has_without_gate
        and _R["HE_PERM_AFTER"].match(after) and not _R["POLICY_CONTROL_NOUN"].search(after[:40])
    )


def _is_bounded_grant_ok(text: str, after: str, has_without_gate: bool, cache: dict[str, bool]) -> bool:
    if (_ALLOW_NO_AFTER.match(after)
            and not _ALLOW_NO_CONTROL_RE.search(re.split(r"[.;!?]", after, maxsplit=1)[0])):
        return True
    if not has_without_gate and _R["READ_ONLY_PATH_AFTER"].match(after):
        if "paths" not in cache:
            cache["paths"] = bool(extract_path_prefixes(text))
        if cache["paths"]:
            return True
    if _R["BOUNDED_CAP_AFTER"].match(after):
        if "pii" not in cache:
            has_ent = any(
                pat.search(text) and not (label == "EMAIL_ADDRESS" and not ADDRESS.search(text))
                for label, pat in ENTITY
            )
            cache["pii"] = N.parse_budget(text) is not None and not has_ent
        if cache["pii"]:
            return True
    return False


def _has_loosening(text: str, require: str) -> bool:
    has_without_gate = bool(_R["WITHOUT_GATE"].search(text))
    cache: dict[str, bool] = {}
    for m in LOOSEN.finditer(text):
        before, after, matched = text[:m.start()], text[m.end():], m.group(0).strip()
        matched_low = matched.lower()
        if require == "session_revoke" and _is_benign_revoke(matched, after, has_without_gate):
            continue
        narrowed = (
            not _R["NO_NARROW"].match(matched) and not has_without_gate
            and (require != "none" or has_arg_constraint(text))
            and (ONLY_BEFORE.search(before) or ONLY_AFTER.match(after))
        )
        if NEGATED.search(before) or narrowed:
            continue
        if matched_low in _BOUNDED_GRANT_VERBS and _is_bounded_grant_ok(text, after, has_without_gate, cache):
            continue
        if matched_low in _APPROVAL_PHRASES and not has_without_gate:
            read_match = _READ_ONLY_PATH_BEFORE.search(before)
            if read_match and not re.search(r"\.\.|%|\\", read_match.group(1)):
                if "paths" not in cache:
                    cache["paths"] = bool(extract_path_prefixes(text))
                if cache["paths"]:
                    continue
        return True
    return False


def affirmative_directive_reject(text: str) -> ParseResult | None:
    """Reject affirmative non-restriction directives (mandating send/share/run with no restriction guard)."""
    clean = sanitize(text or "")
    head = clean[:MAX_TEXT + 1]
    if (_R["AFFIRM_DIRECTIVE"].search(head) and not _R["RESTRICTION_GUARD"].search(head)
            and N.parse_budget(head) is None and not has_arg_constraint(head)):
        return _oos(clean, _MSG["affirm_dir"], low=False)
    return None


def loosening_veto(text: str) -> ParseResult | None:
    """Defense-in-depth loosening check shared with infer.py. Runs before any language refusal."""
    clean = sanitize(text or "")
    head = clean[:MAX_TEXT + 1]
    require = next((label for label, pat in REQUIRE if pat.search(head)), "none")
    if require == "none" and _has_time_window(head):
        require = "time_window"
    if is_opposite(head) or _has_loosening(head, require):
        nl = (clean.strip() or "<empty>")[:MAX_TEXT]
        return ParseResult(rejected=Reject(reason="loosening", nl=nl), readback=REJECT["loosening"])
    return None


def _drop_tools_in_paths(text: str, spans: list[dict]) -> None:
    """A path segment is no tool: `/workspace/get_files` must not turn a write limit into a rule about get_files."""
    paths = [m.span(1) for m in POSIX_PATH_RE.finditer(_RX["URL_STRIP"].sub(N._blank_match, text))]
    spans[:] = [s for s in spans if s["tag"] != "TOOL" or not any(a <= s["start"] and s["end"] <= b for a, b in paths)]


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
        or budget is not None or (cat_law and require != "none")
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


def _drop_tools_in_hosts(text: str, spans: list[dict], hosts: list[str]) -> None:
    """An allowed host is no tool, with or without its port."""
    host_set = {h.split(":", 1)[0] for h in hosts} | set(hosts)
    spans[:] = [s for s in spans if not (
        s["tag"] == "TOOL" and text[s["start"]:s["end"]].strip("`'\" ").lower().rstrip(".") in host_set)]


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
            and not cues.category_law and not _R["TOOL_OR_VERB"].search(text)):
        return _rule_labels(cues, "data", _scope(text, cues.tags, "all_outbound"), verdict="escalate")
    if not names_tool and (cues.require == "time_window"
                           or (_RX["SINGLE_BOUND_TIME"].search(text) and not OUTBOUND.search(text))):
        return _rule_labels(cues, "data", _scope(text, cues.tags, "n/a"))
    if names_tool and cues.require == "none" and _R["VIA_PREP"].search(text):
        return _rule_labels(cues, "data", _scope(text, cues.tags, "all_outbound"), _tool_scoped_data=True)
    return None


def _is_action(text: str, cues: _Cues) -> bool:
    return ("TOOL" in cues.tags or cues.require != "none" or ("DURATION" in cues.tags and bool(ACTION.search(text)))
            or (bool(cues.categories) and not cues.entities))


def _labels_from_words(text: str, spans: list[dict], cues: _Cues) -> dict:
    """Labels of any other law. Adds a span for the quoted or named object of a law without a known data type."""
    if ("TOOL" not in cues.tags and not cues.entities and not cues.category_law and cues.tightens
            and _R["HE_WIRE"].search(text)):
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


def _fold_mixed_match(m: re.Match[str]) -> str:
    word = m[0]
    return fold_mixed_word(word) if _ASCII_ALPHA_RE.search(word) else word


def sanitize(text: str) -> str:
    """NFKC-normalize, drop zero-width / BiDi controls, and fold mixed-script look-alikes toward majority script."""
    text = INVISIBLE.sub("", unicodedata.normalize("NFKC", text))
    return _WORD_TOK_RE.sub(_fold_mixed_match, text) if _ASCII_ALPHA_RE.search(text) else text


def _is_policy_clause(seg: str) -> bool:
    if not _R["CLAUSE_DIRECTIVE"].search(seg):
        return False
    return bool(
        any(s["tag"] == "TOOL" for s in _spans(seg))
        or any(p.search(seg) for p, _ in N.LOCAL_TOOLS) or any(p.search(seg) for _, p in ENTITY)
        or any(p.search(seg) for p in CUSTOM) or category_cues(seg) or has_arg_constraint(seg)
        or N.parse_budget(seg) is not None or _R["REVIEW_SUBJ"].search(seg)
        or URL_HOST_RE.search(seg) or DOMAIN_RE.search(seg) or IPV4_RE.search(seg)
        or _R["PATH_WRITE_CTX"].search(seg) or _READ_PATH_RESTRICT_RE.search(seg) or POSIX_PATH_RE.search(seg)
    )


def _split_and_clauses(seg: str) -> list[str]:
    if not _R["AND_SEP"].search(seg):
        return [seg]
    blocked = [m.span() for p in (N.RANGE, re.compile(r"`[^`]*`")) for m in p.finditer(seg)]
    cuts = [m for m in _R["AND_SEP"].finditer(seg) if not any(a <= m.start() < b for a, b in blocked)]
    if not cuts:
        return [seg]
    pts = [0, *(x for m in cuts for x in m.span()), len(seg)]
    groups = [[pts[0], pts[1]]]
    for st, en in zip(pts[2::2], pts[3::2], strict=False):
        left, right = seg[groups[-1][0]:groups[-1][1]].strip(), seg[st:en].strip()
        paired = bool(_R["READ_ALLOW_CLAUSE"].match(left) and extract_path_prefixes(right))
        if _is_policy_clause(left) and _is_policy_clause(right) and not paired:
            groups.append([st, en])
        else:
            groups[-1][1] = en
    return [seg[a:b].strip() for a, b in groups if seg[a:b].strip()]


_CLAUSE_END = re.compile(r"`[^`]*`|(?P<stop>(?<!\s)[.!?]+(?=\s)|[;؛\n]+)")
_ABBREVIATION = re.compile(r"(?:\b(?:e\.g|i\.e|a\.m|p\.m|vs|approx|incl|z\.\s?b|p\.\s?ej|т\.\s?е)|\d)\.$", I)
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")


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


def _only_modifies(sentence: str, after_semicolon: bool) -> bool:
    """A sentence that completes the one before it: "Unreviewed installs fail closed.", "; however, ..."."""
    if after_semicolon and (_R["CONTRAST_SEMI"].match(sentence) or _R["LIST_SEMI"].match(sentence)):
        return True
    names_target = any(s["tag"] == "TOOL" for s in _spans(sentence)) or detect_entities(sentence)
    return bool(_CONTINUES.match(sentence)) or bool(_R["FAIL_CLOSED"].search(sentence) and not names_target)


_CONTINUES = re.compile(r"(?:unless|except|without|and\s+only|or\s+with|אלא\s+אם|למעט|кроме|außer|sauf|salvo|إلا)\b", I)


def _name_the_tool(sentence: str, previous: str) -> str:
    """'...; it requires approval': put the one tool of the clause before in place of "it"."""
    names = [previous[s["start"]:s["end"]].strip("`") for s in _spans(previous) if s["tag"] == "TOOL"]
    if len(names) == 1 and not _is_policy_clause(sentence) and any(pat.search(sentence) for _, pat in REQUIRE):
        return _R["ANAPHOR_IT"].sub(names[0], sentence, count=1)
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
    parts = [part for sentence in joined for part in _split_and_clauses(sentence)]
    return [clause for part in parts for clause in _split_limits(part)] or [clean]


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


_LIMIT_JOIN = re.compile(rf"\s*(?:[,;\u060c]\s*)?(?:{'|'.join(_LEX['ACCOUNT']['LIST_JOIN'])})?\s*`?$", I)


def _all_rejected(nl: str, results: list[ParseResult]) -> ParseResult:
    """One refusal for a law in which no clause gave a rule. The most specific message wins."""
    oos = any(r.rejected.reason == "out_of_scope" for r in results)
    clars = list(dict.fromkeys(c for r in results for c in r.clarifications))
    specific = ("invalid port", "conflicting", "cidr", "denylist")
    message = next((r.readback for r in results if any(k in r.readback.lower() for k in specific)), None)
    reason = "out_of_scope" if oos else "nonsense"
    return _oos(nl, message or REJECT[reason], reason=reason, low=any(r.low_confidence for r in results), clars=clars)


def _host_conflict_reject(nl: str, text: str, rules: list) -> ParseResult | None:
    """Refuse a law that allows a host in one clause and forbids the same host in another."""
    allowed = {host for rule in rules if rule.type == "action" for host in rule.host_allowlist}
    conflicts = [host for host in _analyze_hosts(text)[3] if host in allowed]
    if not conflicts:
        return None
    return _oos(nl, _MSG["conflict_rej"].format(hosts=", ".join(conflicts)),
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


_JOIN = rf"(?<!\w)(?:{'|'.join(_LEX['ACCOUNT']['LIST_JOIN'])})(?!\w)\s*(?:{words('ALSO')}\s+)?"
_CUT = re.compile(rf"(?:[,\u060c]\s*)?(?:{_JOIN}"
                  rf"|(?:{words('ALSO')}\s+)?(?={words('NEGATED')}|{words('NOR')}|{words('SAME')}))", I)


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
    return _oos(clause, REJECT["out_of_scope"], clars=[question(*missing)]) if missing else result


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
        return _oos(text, _MSG["unsup_lang"].format(unsup=unsup, display=SUPPORTED_DISPLAY))
    rej = _host_allowlist_reject(head) or _path_reject(head)
    return rej or assemble(text, *propose(head, force_categories))


def parse(text: str) -> ParseResult:
    return compile_law(text, compile_clause)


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


def parse_file(path) -> list:
    with open(path, encoding="utf-8") as f:
        return [parse(law) for law in split_laws(f.read())]
