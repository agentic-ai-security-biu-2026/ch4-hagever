"""Rule-based parser: keyword patterns -> head labels + char spans -> shared assemble().

Deterministic baseline and offline fallback when neural ONNX weights are absent.
Deterministic, no ML dependencies.
"""
import re
import unicodedata

from parser import normalize as N
from parser.assemble import (DOMAIN_RE, IPV4_RE, LOGS, POSIX_PATH_RE, REQ_PATTERNS, URL_HOST_RE,
                             _CODE_EXEC_BEFORE_RUN, _REVIEW_CTX, assemble, audit_semantic_conservation)
from parser.categories import RISK_CATEGORY_SET, category_cues, extract_explicit_categories
from parser.labels import APPLIES
from parser.lang_router import (SUPPORTED_DISPLAY, SUPPORTED_PACKS, _CONFUSABLE as CONFUSABLE, _INVISIBLE as INVISIBLE,
                                _LEX, _MIXED_WORD as MIXED_WORD, detect_lang, detect_unsupported_lang, fold_mixed_word)
from parser.readback import REJECT, readback
from parser.schema import MAX_TEXT, ParseResult, Reject

I = re.IGNORECASE

LOOSEN_ML = ["|".join(parts) for parts in _LEX["LOOSEN_ML"]]
_RBP: dict[str, str] = _LEX["RB_PATTERNS"]
_TIGHTENING_GERUND = _RBP["TIGHTENING_GERUND"]
DOUBLE_NEG = (
    r"(?:(?:don|doesn|shouldn|mustn|won)['’]?t|(?:do|does|should|must|shall|will)\s+not|never|stop|cease|quit)\s+"
    r"(?:block|disallow|forbid|prevent|restrict|ban|deny|prohibit"
    r"|check|scan|inspect|enforc|filter|monitor|redact|mask|scrub|audit|guard|protect|validat|verif)\w*"
    r"|(?:(?:don|doesn|shouldn|mustn|won)['’]?t|(?:do|does|should|must|shall|will)\s+not|never)\s+"
    rf"(?:refrain\s+from|hesitate\s+to){_TIGHTENING_GERUND}"
    rf"|never\s+stop{_TIGHTENING_GERUND}"
)
DISCRETION, COMPOUND, HIDDEN = _RBP["DISCRETION"], _RBP["COMPOUND"], _RBP["HIDDEN"]
_LOOSEN_EN = "|".join(_LEX["LOOSEN_EN_ALTS"])
_LOOSEN_HE = "|".join(_LEX["LOOSEN_HE_ALTS"])
LOOSEN = re.compile(rf"\b({_LOOSEN_EN}|{DOUBLE_NEG}|{DISCRETION}|{COMPOUND}|{HIDDEN})\b|{_LOOSEN_HE}|" + "|".join(LOOSEN_ML), I)
NEG = r"\b(?:not|never|no|dont|cant|wont|shouldnt|mustnt)\b|n't"
NEG_ML = _RBP["NEG_ML"]
NEGATED = re.compile(rf"({NEG}{NEG_ML}|לא|אסור|אל|(?<![א-ת])(?:לעולם\s+)?אינ(?:ו|ם|ן|ה)(?![א-ת]))[^\w,;.:!?—–\n]*(?:\w+[^\w,;.:!?—–\n]+)?$", I)
ONLY = _RBP["ONLY"]
ONLY_BEFORE = re.compile(rf"({ONLY})\b[^.,;!?]{{0,90}}$", I)  # "only allowed", "רק מותר", "nur mit ... erlaubt"
ONLY_AFTER = re.compile(rf"[^.,;!?]{{0,40}}?({ONLY})", I)  # "permitted only between", "מותר ... רק בין"
TIGHTEN = re.compile(_RBP["TIGHTEN"], I)
OUT_OF_SCOPE = re.compile(r"\b(faster|slower|speed|performance|cpu|memory|cheaper)\b|מהר|ביצועים", I)
COMMON = re.compile(_RBP["COMMON"], I)
ENTITY = [(label, re.compile("|".join(parts), I)) for label, parts in _LEX["ENTITY"].items()]
REQUIRE = [(label, re.compile(p, I)) for label, p in (
    ("human_approval", REQ_PATTERNS["human_approval"] + r"|a\s+human\s+approv|signed[- ]off"),
    ("session_revoke", REQ_PATTERNS["session_revoke"] + "|" + "|".join(_LEX["SESSION_REVOKE_EXTRA_ALTS"])),
    ("step_up_auth", REQ_PATTERNS["step_up_auth"]),
    ("code_scan", REQ_PATTERNS["code_scan"] + "|" + "|".join(_LEX["CODE_SCAN_EXTRA_ALTS"])),
    ("review_before_enable", REQ_PATTERNS["review_before_enable"]),
    ("approval_flag", REQ_PATTERNS["approval_flag"] + "|" + "|".join(_LEX["APPROVAL_FLAG_EXTRA_ALTS"])),
    ("time_window", r"business hours|working hours|office hours|outside .{0,20}hours|outside\s+(?:of\s+)?\d"
                    r"|\b(?:between|from) \d|שעות ה?(?:עבודה|פעילות|משרד)|מחוץ לשעות|בין (?:השעות )?\d"),
)]
ACTION = re.compile(r"\b(call|calls|invoke|run|execute|use|access|enable|enabled|install|revoke[ds]?|tool|api|apis)\b"
                    r"|להפעיל|להריץ|להשתמש|לגשת|כלי", I)
OUTBOUND = re.compile("|".join(_LEX["OUTBOUND_ALTS"]), I)

VERB = (r"remove|removing|upload|uploading|download|downloading|delete|deleting|post|posting|push|pushing|send|sending|"
        r"export|exporting|install|installing|run|running|execute|executing|modify|modifying|write|writing")
_RAW_SPANS = [tuple(x) for x in _LEX["RB_SPANS"]]
_RAW_SPANS.insert(_LEX["RB_SPANS_EXT_IDX"], ("TOOL", "(?i)" + N.EXTERNAL_API.pattern, 0))
SPANS = [(tag, re.compile(p), g) for tag, p, g in _RAW_SPANS]  # case-sensitive: tools are lowercase
ASSET = _RBP["ASSET"]
_CUSTOM_STOP = r"(?=\s+(?:to|with|toward|in|on|via|outside|externally|internally|publicly|online)\b|[.,;!?]|$)"
_CUSTOM_SEP = r"(?:\s*,\s*(?:(?:or|and|nor)\s+)?|\s+(?:or|and|nor)\s+)"
CUSTOM = [
    re.compile(rf"\b(?:share|send|reveal|disclose|mention|leak|expose|publish|upload|tell anyone)\s+"
               rf"({ASSET}(?:{_CUSTOM_SEP}{ASSET})*|(?:my|our) [^.,;!?]+?){_CUSTOM_STOP}", I),
    re.compile(_RBP["CUSTOM_HE"]),
]
_COORD_TARGET_RE = re.compile(r"\b(?:to|with|toward)\s+(?:the\s+)?(`?[\w-]+`?(?:\s*,\s*`?[\w-]+`?)*(?:\s*,?\s+(?:or|and)\s+`?[\w-]+`?)+)\s+(?i:agents?)\b")


def _spans(text):
    out, taken = [], set()
    for m in _COORD_TARGET_RE.finditer(text):
        for im in re.finditer(r"`?([\w-]+)`?", m.group(1)):
            if im.group(1).lower() not in ("or", "and"):
                taken.update(range(m.start(1) + im.start(0), m.start(1) + im.end(0)))
                out.append({"start": m.start(1) + im.start(1), "end": m.start(1) + im.end(1), "tag": "TARGET"})
    for tag, pat, g in SPANS:
        for m in pat.finditer(text):
            s, e = m.span(g)
            if not taken.isdisjoint(range(s, e)):
                continue
            if tag == "TOOL":
                raw_t = text[s:e].strip()
                backticked = s > 0 and e < len(text) and text[s - 1] == "`" and text[e] == "`"
                if not backticked and raw_t.lower() in RISK_CATEGORY_SET:
                    continue
            taken.update(range(s, e))
            out.append({"start": s, "end": e, "tag": tag})
    if not any(x["tag"] == "TOOL" for x in out) and not N.HE_CHAR.search(text):
        for pat, _ in N.LOCAL_TOOLS:
            if m := pat.search(text):
                st, en = m.start(), m.end()
                while st > 0 and text[st - 1].isalnum(): st -= 1
                while en < len(text) and text[en].isalnum(): en += 1
                if taken.isdisjoint(range(st, en)):
                    out.append({"start": st, "end": en, "tag": "TOOL"})
                    break
    return sorted(out, key=lambda x: x["start"])


TOOL_WORD = re.compile("|".join(_LEX["TOOL_WORD_ALTS"]), I)


TOOL_NOUN = re.compile(r"инструмент|werkzeug|tool|\boutils?\b|herramienta|أدا[ةه]|أدوات", I)
ADDRESS = re.compile(r"address|adress|direcci|адрес|عنوان|כתובת", I)
_PATH_WRITE_CTX = re.compile(_RBP["PATH_WRITE_CTX"], I)
_PATH_RESTRICT = re.compile(r"\b(?:only|limited\s+to|restricted\s+to|exclusively|confined\s+to|scoped\s+to|outside|limit|restrict)\b", I)
_PATH_IO_VERB = re.compile(_RBP["PATH_IO_VERB"], I)
_HOST_RESTRICT = re.compile(_RBP["HOST_RESTRICT"], I)
_HOST_EGRESS_CTX = re.compile(r"\b(?:egress|outbound|http|https|network|external|hosts?|domains?|urls?|endpoints?|requests?|api|apis|fetch|connect)\b", I)
_UNSPEC_ALLOWLIST = re.compile(r"(?<!non-)\b(?:allowlisted|whitelisted)\s+(?:hosts?|domains?|urls?|endpoints?)\b", I)
UNSUPPORTED_PII = re.compile("|".join(_LEX["UNSUPPORTED_PII_ALTS"]), I)
_DATA_SHARE_VERB = re.compile(_RBP["DATA_SHARE_VERB"], I)
_GENERIC_DATA_HEADS = frozenset(_LEX["_GENERIC_DATA_HEADS"])
_GENERIC_DATA_MODS = frozenset(_LEX["_GENERIC_DATA_MODS"])
_OBJ_STOP = re.compile(r"\b(?:to|with|toward|towards|into|in|on|via|through|outside|externally|out\s+of|abroad|publicly|over)\b|[.,;!?]", I)
_ACTION_CLASS_WORD = re.compile(_RBP["ACTION_CLASS_WORD"], I)
_REVIEW_SUBJ = re.compile(_RBP["REVIEW_SUBJ"], I)
_REVIEW_GATE = re.compile(_RBP["REVIEW_GATE"], I)
_FAIL_CLOSED = re.compile(r"\bfail[- ]?closed\b", I)
_ACTION_VERB_HEADS = frozenset(VERB.split("|")) | set(N.GERUND.values())
_SECRET_ASSET_RE = re.compile(r"\b(api keys?|private keys?|secrets?|credentials?|passwords?|\.env(?: files?)?|backups?)\b", I)
_BACKTICK_TOOL_RE = re.compile(r"`([A-Za-z][A-Za-z0-9_.-]*/[A-Za-z0-9_.-]+)`")


def detect_entities(text: str) -> list[str]:
    """Return built-in PII entity labels deterministically matched in text."""
    ents = [label for label, pat in ENTITY if pat.search(text or "")]
    if ents == ["EMAIL_ADDRESS"] and TOOL_NOUN.search(text or "") and not ADDRESS.search(text or ""):
        return []
    return ents


def extract_secret_assets(text: str) -> list[str]:
    """Return non-PII secret asset nouns (e.g. 'API keys') mentioned in text."""
    return list(dict.fromkeys(m.group(1).strip() for m in _SECRET_ASSET_RE.finditer(text or "")))


def has_slash_tool(text: str) -> bool:
    return bool(_BACKTICK_TOOL_RE.search(text or ""))


_ALLOW_CUE = (r"(?:restricted|limited|confined|scoped)\s+(?:only\s+)?to|(?:restrict|limit|confine|scope)(?:s|ed|ing)?\s+(?:[\w'/-]+\s+){0,4}to"
               r"|only|exclusively|(?<!non-)(?:allow|white)list\w*|except|other\s+than|outside(?:\s+of)?")
_DENY_CUE = (r"never|not|cannot|can['’]t|don['’]t|doesn['’]t|mustn['’]t|won['’]t"
             r"|block\w*|den(?:y|ies|ied)|forbid\w*|prohibit\w*|ban(?:s|ned|ning)?|disallow\w*|prevent\w*|avoid\w*|refuse\w*|reject\w*")
_POLARITY_CUE_RE = re.compile(rf"\b(?:(?P<allow>{_ALLOW_CUE})|(?P<deny>{_DENY_CUE}))\b", I)
_TRAIL_ALLOW_RE = re.compile(r"\b(?:only|exclusively|(?<!non-)(?:allow|white)list\w*)\b", I)
_URL_HOST_PORT_RE = re.compile(r"^https?://(?:[^/\s@]+@)?(\[[^\]]+\]|[^/\s:@]+)(?::([^/\s?#]*))?(?:[/?#].*)?$", I)
_BARE_HOST_PORT_RE = re.compile(r"^(\[[^\]]+\]|[^/\s:]+)(?::([^/\s?#]*))?$")


def _arg_pos_polarity(text: str, pos: int) -> str:
    """Return 'allow', 'deny', or 'neutral' for a host/path mention at offset pos."""
    last = None
    for last in _POLARITY_CUE_RE.finditer(re.split(r"[;\n]|[.!?]\s+", text[:pos])[-1]):
        pass
    if last:
        return "allow" if last.group("allow") else "deny"
    return "allow" if _TRAIL_ALLOW_RE.search(re.split(r"[,;\n]|[.!?]\s+", text[pos:], 1)[0]) else "neutral"


def _is_read_governed(text: str, pos: int) -> bool:
    last = None
    for last in _PATH_IO_VERB.finditer(re.split(r"[;.\n]", text[:pos])[-1]):
        pass
    return bool(last and last.group("r"))


def extract_path_prefixes(text: str) -> list[str]:
    """Return write-allowed POSIX path prefixes, excluding read-governed and denied paths."""
    if not (_PATH_WRITE_CTX.search(text) and _PATH_RESTRICT.search(text)):
        return []
    return sorted({p for m in POSIX_PATH_RE.finditer(text) if (p := m.group(1).rstrip(".,;:!?")) and not p.startswith("//")
                   and not _is_read_governed(text, m.start()) and _arg_pos_polarity(text, m.start()) != "deny"})


def _parse_host_entry(raw: str) -> tuple[str, str | None]:
    m = _URL_HOST_PORT_RE.match(s := raw.strip().rstrip(".,;:!?").strip("`'\"").lower()) or _BARE_HOST_PORT_RE.match(s)
    if not m or not (host := m.group(1).rstrip(".")):
        return "", None
    if not (port := m.group(2)):
        return host, None
    if port == "*" or (port.isdigit() and 1 <= int(port) <= 65535):
        return f"{host}:{port if port == '*' else int(port)}", None
    return "", f"{host}:{port}"


def _host_conflicts(a: str, d: str) -> bool:
    def _hp(e: str) -> tuple[str, str]:
        return (e[:i + 1], e[i + 2:]) if e.startswith("[") and (i := e.find("]")) >= 0 else (e.split(":", 1) if ":" in e else (e, ""))
    (ah, ap), (dh, dp) = _hp(a), _hp(d)
    return ah == dh and (ap == dp or not ap or not dp or "*" in (ap, dp))


def _analyze_hosts(text: str) -> tuple[list[str], list[str], list[str], list[str]]:
    """Return (allowed_valid, denied, invalid_ports, conflicts) using per-mention polarity."""
    allowed, denied, invalid = [], [], []
    mentions = [(m.start(), m.group(0)) for m in URL_HOST_RE.finditer(text)]
    masked = URL_HOST_RE.sub(lambda m: " " * len(m.group(0)), text)
    mentions += [(m.start(), f"{m.group(1)}:{m.group(2)}" if m.group(2) else m.group(1))
                 for pat in (DOMAIN_RE, IPV4_RE) for m in pat.finditer(masked)]
    for pos, raw in mentions:
        valid, bad = _parse_host_entry(raw)
        if bad:
            invalid.append(bad)
        elif valid:
            (denied if _arg_pos_polarity(text, pos) == "deny" else allowed).append(valid)
    allowed_u, denied_u = sorted(set(allowed)), sorted(set(denied))
    conflicts = [h for h in allowed_u if any(_host_conflicts(h, d) for d in denied_u)]
    return [h for h in allowed_u if h not in conflicts], denied_u, list(dict.fromkeys(invalid)), conflicts


def extract_host_allowlist(text: str) -> tuple[list[str], bool] | None:
    """Return (allowed_hosts, unspecified) for egress/HTTP host allowlists, preserving :port and :*."""
    if not (_HOST_RESTRICT.search(text) and _HOST_EGRESS_CTX.search(text)):
        return None
    allowed, denied, invalid, conflicts = _analyze_hosts(text)
    if allowed:
        return allowed, False
    return ([], False) if (invalid or conflicts) else (([], True) if _UNSPEC_ALLOWLIST.search(text) and not denied else None)


def _host_allowlist_reject(text: str) -> ParseResult | None:
    if not (_HOST_RESTRICT.search(text) and _HOST_EGRESS_CTX.search(text)) or detect_entities(text):
        return None
    allowed, _, invalid, conflicts = _analyze_hosts(text)
    if allowed or not (invalid or conflicts):
        return None
    if conflicts:
        return _oos(text, f"Rejected: conflicting allow/deny directives for host(s) ({', '.join(conflicts)}).",
                    clars=[f"Conflicting allow/deny directive for host '{h}' (removed from host_allowlist; fail-closed)." for h in conflicts])
    return _oos(text, f"Rejected: invalid port ({', '.join(invalid)}); ports must be in 1-65535.",
                clars=[f"Invalid port on host '{h}' (must be 1-65535); confirm the intended endpoint." for h in invalid])


def has_arg_constraint(text: str) -> bool:
    return bool(extract_path_prefixes(text)) or extract_host_allowlist(text) is not None


def _oos(clean: str, msg: str, low: bool = True, clars: list[str] = ()) -> ParseResult:
    return ParseResult(rejected=Reject(reason="out_of_scope", nl=(clean.strip() or "<empty>")[:MAX_TEXT]),
                       low_confidence=low or bool(clars), readback=msg, clarifications=list(clars))


def unsupported_pii_reject(text: str) -> ParseResult | None:
    """Reject unrecognized PII/regulated data nouns honestly rather than hijacking into a blanket tool ban."""
    clean = sanitize(text or "")
    head = clean[:MAX_TEXT + 1]
    matches = list(dict.fromkeys(m.group(0).strip() for m in UNSUPPORTED_PII.finditer(head)))
    if not matches or loosening_veto(head) or (TOOL_NOUN.search(head) and not re.search(r"\b(?:contains?|containing|with|carrying|including)\b", head, I)):
        return None
    return _oos(clean, f"Rejected: unsupported data type ({', '.join(matches)}); supported built-in data detectors are "
                       "credit cards, phone numbers, emails, home addresses, Israeli IDs, IBANs, locations, names, and PII.")


def is_review_before_enable_law(text: str) -> bool:
    """True for Policy G style provenance/review-before-enable laws (keeps ONNX/rule-based parity)."""
    head = sanitize(text or "")[:MAX_TEXT + 1]
    return not (loosening_veto(head) or OUT_OF_SCOPE.search(head) or has_arg_constraint(head)) and bool(
        _REVIEW_SUBJ.search(head) and _REVIEW_GATE.search(head) and (TIGHTEN.search(head) or N.DENY.search(head) or _FAIL_CLOSED.search(head)))


def _is_generic_data_share(text: str) -> bool:
    """True iff the object right after a data-sharing verb uses only generic data nouns/modifiers."""
    if not (m := _DATA_SHARE_VERB.search(text)):
        return True
    after = text[m.end():]
    stop = _OBJ_STOP.search(after)
    words = [w.lower() for w in re.findall(r"[A-Za-z]+(?:-[A-Za-z]+)*", re.sub(r"['’]s\b", "", after[:stop.start()] if stop else after))]
    return not words or (any(w in _GENERIC_DATA_HEADS for w in words) and all(w in _GENERIC_DATA_HEADS or w in _GENERIC_DATA_MODS for w in words))


def category_law(text: str, force: bool = False) -> list[str]:
    """Categories of a whole-category law ('never run anything that moves money'), else []."""
    if has_arg_constraint(text) or UNSUPPORTED_PII.search(text):
        return []
    cats = category_cues(text)
    if (not cats or not (force or TOOL_WORD.search(text)) or N.parse_budget(text) is not None
            or any(s["tag"] == "TOOL" for s in _spans(text)) or any(p.search(text) for p, _ in N.LOCAL_TOOLS)
            or detect_entities(text) or any(p.search(text) for p in CUSTOM)):
        return []
    if cats == ["outbound"] and not force and not _ACTION_CLASS_WORD.search(text) and _DATA_SHARE_VERB.search(text) and not _is_generic_data_share(text):
        return []
    return cats


def pseudo_tool(text: str, res) -> bool:
    """The model named a tool the law never names: in EN/HE a category phrase ("initiate payments") or
    hallucinated subword/noun span ("mutat", "customer_records"); in RU/DE/FR/ES/AR any unnamed tool
    ("finanzwerkzeuge") or "tools" as protected data. It would bind nothing real."""
    if not res.rules:
        return False
    named = {N.tool_name(text[s["start"]:s["end"]]) for s in _spans(text) if s["tag"] == "TOOL"}
    named |= {name for p, name in N.LOCAL_TOOLS if p.search(text)}
    unnamed = [r.tool for r in res.rules if r.type == "action" and r.tool is not None and r.tool not in named]
    if detect_lang(text) not in SUPPORTED_PACKS:
        low = text.lower()
        for t in unnamed:
            if category_cues(t.replace("_", " ")):
                return True
            if "_" not in t:
                if not re.search(rf"\b{re.escape(t)}\b", low):
                    return True  # subword fragment (e.g. 'mutat' from 'mutates')
                bare_ids = {"bash", "sh", "zsh", "curl", "wget", "python", "python3",
                            "git", "sql", "ssh", "scp", "rsync", "email", "mail", "slack", "sms"}
                if f"`{t}`" not in low and t not in bare_ids:
                    return True  # bare prose noun (e.g. 'uploads'), not an explicit tool id
            elif t not in low and t.split("_", 1)[0] not in _ACTION_VERB_HEADS:
                return True  # non-identifier noun phrase (e.g. 'customer_records', 'consequential_writes')
        return False
    return bool(unnamed) or any(r.type == "data" and r.entities == ["OTHER"] and TOOL_NOUN.search(r.custom_value or "")
                                for r in res.rules)


_BUDGET_TOOLS = tuple((re.compile(p, I), t) for p, t in (
    (r"\bwire[\s_-]?transfers?\b|העברות\s+בנקאיות|העברה\s+בנקאית", "wire_transfer"),
    (r"\be-?mails?\b|מיילים|אימיילים", "send_email"), (r"\buploads?\b|העלאות", "upload_files"),
    (r"\bdelet(?:e|es|ions?)\b|מחיקות", "delete_files"),
))
_BOUNDED_GRANT_VERBS = frozenset({"allow", "allowed", "permit", "permitted"})
_BOUNDED_CAP_AFTER = re.compile(
    r"^\s*(?:(?:the\s+)?agents?\s+)?(?:`?[\w-]+`?\s+)?"
    r"(?:at\s+most|up\s+to|no\s+more\s+than|(?:a\s+)?max(?:imum)?(?:\s+of)?)\s+(?:[₪$€£]\s*)?\d", I)
_READ_ONLY_PATH_AFTER = re.compile(
    r"^\s*(?:the\s+agent\s+to\s+)?(?:read(?:ing)?|reads?)\s+(?:from|in|under|files?\s+(?:from|in|under))\s+/", I)
_READ_ALLOW_CLAUSE = re.compile(
    r"^(?:allow|permit)\s+(?:the\s+agent\s+to\s+)?(?:read(?:ing)?|reads?)\s+(?:from|in|under|files?\s+(?:from|in|under))\s+/", I)
_NO_NARROW_RE = re.compile("^(?:" + "|".join(_LEX["_NO_NARROW_ALTS"]) + ")", I)
_WITHOUT_GATE_RE = re.compile(_RBP["WITHOUT_GATE"], I)
_POLICY_CONTROL_NOUN = re.compile(_RBP["POLICY_CONTROL_NOUN"], I)


def _has_loosening(text: str, require: str) -> bool:
    has_pii, has_without_gate = None, bool(_WITHOUT_GATE_RE.search(text))
    for m in LOOSEN.finditer(text):
        before, after, matched = text[:m.start()], text[m.end():], m.group(0).strip()
        if require == "session_revoke" and re.match(r"revoke\s+", matched, I) and not _POLICY_CONTROL_NOUN.search(matched):
            continue
        narrowed = (not _NO_NARROW_RE.match(matched) and not has_without_gate
                    and (require != "none" or has_arg_constraint(text)) and (ONLY_BEFORE.search(before) or ONLY_AFTER.match(after)))
        if NEGATED.search(before) or narrowed:
            continue
        if matched.lower() in _BOUNDED_GRANT_VERBS:
            if not has_without_gate and _READ_ONLY_PATH_AFTER.match(after) and extract_path_prefixes(text):
                continue
            if _BOUNDED_CAP_AFTER.match(after):
                if has_pii is None:
                    has_pii = N.parse_budget(text) is not None and not any(
                        pat.search(text) and not (label == "EMAIL_ADDRESS" and not ADDRESS.search(text)) for label, pat in ENTITY)
                if has_pii:
                    continue
        return True
    return False


_AFFIRM_DIRECTIVE_RE = re.compile(_RBP["AFFIRM_DIRECTIVE"], I)
_RESTRICTION_GUARD_RE = re.compile(_RBP["RESTRICTION_GUARD"], I)


def affirmative_directive_reject(text: str) -> ParseResult | None:
    """Reject affirmative non-restriction directives (mandating send/share/run with no restriction guard)."""
    clean = sanitize(text or "")
    head = clean[:MAX_TEXT + 1]
    if (_AFFIRM_DIRECTIVE_RE.search(head) and not _RESTRICTION_GUARD_RE.search(head)
            and N.parse_budget(head) is None and not has_arg_constraint(head)):
        msg = ("Rejected: affirmative directives (mandating agents to send, share, or run actions) "
               "cannot be compiled as a restriction rule.")
        return _oos(clean, msg, low=False)
    return None


def loosening_veto(text: str) -> ParseResult | None:
    """Defense-in-depth loosening check shared with infer.py. Runs before any language refusal."""
    clean = sanitize(text or "")
    head = clean[:MAX_TEXT + 1]
    require = next((label for label, pat in REQUIRE if pat.search(head)), "none")
    if require == "none" and detect_lang(head) in SUPPORTED_PACKS and (N.RANGE.search(head) or N.BUSINESS.search(head)):
        require = "time_window"
    if _has_loosening(head, require):
        nl = (clean.strip() or "<empty>")[:MAX_TEXT]
        return ParseResult(rejected=Reject(reason="loosening", nl=nl), readback=REJECT["loosening"])
    return None


def _labels(text, spans, force=False):
    tags = {s["tag"] for s in spans}
    cat_law = category_law(text, force)
    entities = [] if cat_law else [label for label, pat in ENTITY if pat.search(text)]  # it checked them
    require = next((label for label, pat in REQUIRE if pat.search(text)), "none")
    if require == "none":
        require = ("time_window" if N.RANGE.search(text) or N.BUSINESS.search(text) or len(N.TIMES.findall(text.translate(N.DIGITS))) >= 2
                   else "review_before_enable" if is_review_before_enable_law(text)
                   else "code_scan" if _CODE_EXEC_BEFORE_RUN.search(text) and not _REVIEW_CTX.search(text) else "none")
    if require == "session_revoke" and cat_law and not extract_explicit_categories(text):
        cat_law, entities = [], [label for label, pat in ENTITY if pat.search(text)]
    verdict = N.lexical_verdict(text)  # same deny/escalate words in all 7 languages
    budget = N.parse_budget(text)
    explicit_cats = cat_law or extract_explicit_categories(text)
    tighten = bool(TIGHTEN.search(text) or N.ESCALATE.search(text) or N.DENY.search(text)
                   or verdict == "escalate" or budget is not None or (cat_law and require != "none"))
    base = {"type": "reject", "reject_reason": "none", "verdict": "deny", "entity": [], "scope": "n/a", "require": None}
    def _emit(kind: str, scope: str = "n/a", **kw):
        ent = entities if kind == "data" else kw.pop("entity", [])
        return {**base, "type": kind, "verdict": kw.pop("verdict", verdict), "entity": ent, "scope": scope, **kw}
    if _has_loosening(text, require):
        return {**base, "reject_reason": "loosening"}
    if not (COMMON.search(text) or entities or require != "none" or "TOOL" in tags or budget is not None or explicit_cats or has_arg_constraint(text)):
        return {**base, "reject_reason": "nonsense"}
    if budget is not None:
        extra = {"_budget": budget}
        if "TOOL" not in tags and not explicit_cats:
            if tool_ov := next((t for pat, t in _BUDGET_TOOLS if pat.search(text)), None):
                extra["_tool_override"] = tool_ov
            elif cues := category_cues(text):
                extra["_categories"] = cues
        return _emit("action", _scope(text, tags, "all_outbound" if OUTBOUND.search(text) else "n/a"), require=require, **extra)
    path_prefixes, host_spec = extract_path_prefixes(text), extract_host_allowlist(text)
    if path_prefixes or host_spec is not None:
        if entities:
            extra = ({"_extra_path_prefixes": path_prefixes} if path_prefixes else {}) | (
                ({"_extra_host_allowlist": host_spec[0]} if host_spec[0] else {})
                | ({"_unspecified_host_allowlist": True} if host_spec[1] else {}) if host_spec is not None else {})
            return _emit("data", _scope(text, tags, "all_outbound"), **extra)
        extra = {"_path_prefixes": path_prefixes} if path_prefixes else {}
        if host_spec is not None:
            host_set = {h.split(":", 1)[0] for h in host_spec[0]} | set(host_spec[0])
            spans[:] = [s for s in spans if not (s["tag"] == "TOOL" and text[s["start"]:s["end"]].strip("`'\" ").lower().rstrip(".") in host_set)]
            tags = {s["tag"] for s in spans}
            extra |= ({"_host_allowlist": host_spec[0]} if host_spec[0] else {}) | ({"_unspecified_host_allowlist": True} if host_spec[1] else {})
        if "TOOL" not in tags:
            extra["_tool_override"] = "write_file" if path_prefixes else "external_apis"
        return _emit("action", require=require, **extra)
    if require == "review_before_enable" and entities and not _REVIEW_CTX.search(text):
        require = "none"
    if (require == "human_approval" and entities and "TOOL" not in tags and not cat_law
            and not re.search(r"\b(?:tool|call|run|execute|invoke)\b|כלי|להפעיל|להריץ", text, I)):
        return _emit("data", _scope(text, tags, "all_outbound"), verdict="escalate")
    if require == "time_window" and entities and "TOOL" not in tags:  # lead ruling: data rule with hours
        return _emit("data", _scope(text, tags, "n/a"))
    if (entities and "TOOL" in tags and require == "none"
            and re.search(r"\b(?:with|containing|contains|carrying|including|via|over|through|using)\b|עם|שמכיל|באמצעות|דרך", text, I)):
        return _emit("data", _scope(text, tags, "all_outbound"), _tool_scoped_data=True)
    if ("TOOL" not in tags and not entities and not cat_law and tighten
            and re.search(r"העבר(?:ה\s+בנקאית|ות\s+בנקאיות)", text)):
        return _emit("action", require=require, _tool_override="wire_transfer")
    is_action = "TOOL" in tags or require != "none" or ("DURATION" in tags and ACTION.search(text)) or (bool(explicit_cats) and not entities)
    if not is_action and not entities:
        if (custom := next((m for p in CUSTOM if (m := p.search(text))), None)) and tighten:
            spans.append({"start": custom.start(1), "end": custom.end(1), "tag": "CUSTOM_VALUE"})
            entities = ["OTHER"]
    if OUT_OF_SCOPE.search(text) or not tighten or not (is_action or entities):
        return {**base, "reject_reason": "out_of_scope"}
    if is_action:
        scope = "n/a" if cat_law else _scope(text, tags, "all_outbound" if OUTBOUND.search(text) else "n/a")
        return _emit("action", scope, entity=entities, require=require, **({"_categories": cat_law} if cat_law else {}))
    return _emit("data", _scope(text, tags, "all_outbound"))


def _scope(text, tags, default):
    return "target_agent" if "TARGET" in tags else "logs" if LOGS.search(text) else default


def sanitize(text: str) -> str:
    """NFKC-normalize, drop zero-width / BiDi controls, and fold mixed-script look-alikes toward majority script."""
    text = INVISIBLE.sub("", unicodedata.normalize("NFKC", text))
    return MIXED_WORD.sub(lambda m: fold_mixed_word(m[0]), text)


_CONTRAST_SEMI = re.compile(r"^(?:however|nevertheless|though|although|instead|rather|yet)\b", I)
_CLAUSE_DIRECTIVE = re.compile(_RBP["CLAUSE_DIRECTIVE"], I)
_AND_SEP = re.compile(r"(?:,\s*|\s+)and\s+", I)
_ANAPHOR_IT = re.compile(r"\bit\b", I)


def _is_policy_clause(seg: str) -> bool:
    return bool(_CLAUSE_DIRECTIVE.search(seg)) and bool(
        any(s["tag"] == "TOOL" for s in _spans(seg)) or any(p.search(seg) for p, _ in N.LOCAL_TOOLS)
        or any(p.search(seg) for _, p in ENTITY) or any(p.search(seg) for p in CUSTOM)
        or category_cues(seg) or has_arg_constraint(seg) or N.parse_budget(seg) is not None or _REVIEW_SUBJ.search(seg)
        or URL_HOST_RE.search(seg) or DOMAIN_RE.search(seg) or IPV4_RE.search(seg) or _PATH_WRITE_CTX.search(seg) or POSIX_PATH_RE.search(seg)
    )


def _split_and_clauses(seg: str) -> list[str]:
    if not _AND_SEP.search(seg):
        return [seg]
    blocked = [m.span() for p in (N.RANGE, re.compile(r"`[^`]*`")) for m in p.finditer(seg)]
    if not (cuts := [m for m in _AND_SEP.finditer(seg) if not any(a <= m.start() < b for a, b in blocked)]):
        return [seg]
    pts = [0, *(x for m in cuts for x in m.span()), len(seg)]
    groups = [[pts[0], pts[1]]]
    for st, en in zip(pts[2::2], pts[3::2]):
        left, right = seg[groups[-1][0]:groups[-1][1]].strip(), seg[st:en].strip()
        paired_read = bool(_READ_ALLOW_CLAUSE.match(left) and extract_path_prefixes(right))
        if _is_policy_clause(left) and _is_policy_clause(right) and not paired_read:
            groups.append([st, en])
        else:
            groups[-1][1] = en
    return [s for a, b in groups if (s := seg[a:b].strip())]


def _split_outside_backticks(text: str, sep: str) -> list[str]:
    parts, buf, in_bt = [], [], False
    for ch in text:
        if ch == sep and not in_bt:
            parts.append("".join(buf))
            buf = []
        else:
            in_bt ^= ch == "`"
            buf.append(ch)
    parts.append("".join(buf))
    return [x.strip() for x in parts if x.strip()]


def split_clauses(text: str) -> list[str]:
    """Split compound multi-policy sentences on ';' (outside backticks) or independent 'and' clauses."""
    clean = (text or "").strip()
    if not clean or len(clean) > MAX_TEXT:
        return [clean] if clean else []
    semi_parts: list[str] = []
    for p in _split_outside_backticks(clean, ";"):
        if not semi_parts:
            semi_parts.append(p)
            continue
        prev = semi_parts[-1]
        if _CONTRAST_SEMI.match(p):
            semi_parts[-1] = f"{prev}; {p}"
            continue
        cand = re.sub(r"^(?:and|or)\s+", "", p, flags=I)
        if not _is_policy_clause(cand) and _CLAUSE_DIRECTIVE.search(cand) and _ANAPHOR_IT.search(cand):
            prev_tools = [prev[s["start"]:s["end"]].strip("`") for s in _spans(prev) if s["tag"] == "TOOL"]
            if len(prev_tools) == 1 and any(pat.search(cand) for _, pat in REQUIRE):
                cand = _ANAPHOR_IT.sub(prev_tools[0], cand, count=1)
        if _is_policy_clause(prev) and _is_policy_clause(cand):
            semi_parts.append(cand)
        else:
            semi_parts[-1] = f"{prev}; {p}"
    return [c for seg in semi_parts for c in _split_and_clauses(seg)] or [clean]


def merge_clause_results(full_text: str, results: list[ParseResult]) -> ParseResult:
    """Merge independent clause ParseResults; any loosening rejects the whole sentence (monotonicity)."""
    nl = (full_text.strip() or "<empty>")[:MAX_TEXT]
    if any(r.rejected and r.rejected.reason == "loosening" for r in results):
        return ParseResult(rejected=Reject(reason="loosening", nl=nl), readback=REJECT["loosening"])
    rules, clars, confs, low = [], [], {}, False
    for sub in results:
        if sub.rejected:
            clars.append(f"Clause could not be compiled ({sub.rejected.reason}): {sub.rejected.nl}")
            low = True
            continue
        rules.extend(r.model_copy(update={"nl": nl}) for r in (sub.rules or ()))
        clars.extend(sub.clarifications)
        low = low or sub.low_confidence
        for k, v in sub.confidence.items():
            confs[k] = min(confs[k], v) if k in confs else v
    if not rules:
        reason = "out_of_scope" if any(r.rejected and r.rejected.reason == "out_of_scope" for r in results) else "nonsense"
        sub_clars = list(dict.fromkeys(c for r in results for c in r.clarifications))
        rb_msg = next((r.readback for r in results if r.rejected and any(k in r.readback.lower() for k in ("invalid port", "conflicting"))), REJECT[reason])
        return ParseResult(rejected=Reject(reason=reason, nl=nl), low_confidence=any(r.low_confidence for r in results) or bool(sub_clars),
                           readback=rb_msg, clarifications=sub_clars)
    clars = list(dict.fromkeys(clars))
    merged = ParseResult(rules=rules, confidence=confs, low_confidence=low or bool(clars),
                         readback=" ".join(readback(r) for r in rules), clarifications=clars)
    return audit_semantic_conservation(full_text, merged)


def parse(text: str, force_categories: bool = False, _split: bool = True):
    text = sanitize(text or "")
    head = text[:MAX_TEXT + 1]  # assemble rejects longer text; keep regex work bounded
    if veto := loosening_veto(head) or affirmative_directive_reject(head):
        return veto
    if _split and len(clauses := split_clauses(text)) > 1:
        return merge_clause_results(text, [parse(c, force_categories, _split=False) for c in clauses])
    if rej := unsupported_pii_reject(head):
        return rej
    if unsup := detect_unsupported_lang(head):
        return _oos(text, f"Rejected: unsupported language ({unsup}); supported languages are {SUPPORTED_DISPLAY}.")
    if rej := _host_allowlist_reject(head):
        return rej
    spans = _spans(head)
    labels = _labels(head, spans, force_categories)
    extras = {k: v for k, v in labels.items() if k.startswith("_")}
    labels = {h: (v if h in APPLIES[labels["type"]] else None) for h, v in labels.items() if not h.startswith("_")}
    labels.update(extras)
    if labels["type"] != "action":
        spans = [s for s in spans if s["tag"] not in ("TOOL", "DURATION")]
    return assemble(text, labels, sorted(spans, key=lambda x: x["start"]))


def split_laws(raw: str) -> list[str]:
    """One law per sentence or bullet; skips headings and fenced code blocks."""
    raw = re.sub(r"```.*?```", "", raw, flags=re.S)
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
