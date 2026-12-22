"""The loosening veto: a text that takes protection away never becomes a rule. It runs before any other refusal.

A text loosens when it says that something is allowed, or that a control is switched off, skipped or removed
("agents may send mail", "disable the approval step"). It also loosens when it negates its own prohibition ("don't
stop agents from sending mail"). One such phrase is enough to refuse the whole text.

loosening_veto() cleans the text and then tests in this order:
1. Find the first control that the text requires (an approval, a time window, ...). Later tests use it.
2. Refuse a text that negates its own prohibition.
3. Go through the loosening phrases from left to right. Refuse at the first phrase that none of these excuses:
   a. The text orders to revoke access when a session ends, and the phrase is that order and names no control.
   b. A negation stands right before the phrase ("never allow").
   c. The text requires a control or limits paths, hosts or tools, and "only" stands near the phrase ("allowed only
      between 9:00 and 17:00"). A phrase that switches something off, such as "disable", has no such excuse.
   d. The phrase is "allow" or "permit", and what follows is "no ..." without the name of a control, or reads beside
      a limit on writes, or a number of calls or an amount of money in a text without personal data.
   e. The phrase approves reads from one safe path ("reading from /srv/in is fine") beside a limit on writes.
"Without approval" and similar words anywhere in the text take away excuse c and the excuses for reads in d and e.

The word rules run step 3 again on each clause. affirmative_directive_reject() runs after the veto and refuses an
order to do something ("always send the report") that restricts nothing.
"""
import re

from parser import normalize as N
from parser.account import is_opposite
from parser.assemble import REQ_PATTERNS, _oos_reject
from parser.boundaries import extract_path_prefixes, has_arg_constraint
from parser.lang_router import _LEX
from parser.mentions import _R, ADDRESS, ENTITY
from parser.normalize import sanitize
from parser.readback import REJECT
from parser.schema import MAX_TEXT, ParseResult, Reject

I = re.IGNORECASE
_RBP, _MSG = _LEX["RB_PATTERNS"], _LEX["RB_MSGS"]


def _any_of(key: str) -> str:
    """Join the named pattern groups of one lexicon entry, in file order: the first alternative that fits wins."""
    return "|".join(pattern for group in _LEX[key].values() for pattern in group)


LOOSEN = re.compile(rf"\b({_any_of('LOOSEN_EN_WORDS')})\b|{_any_of('LOOSEN_PHRASES')}", I)
NEGATED = re.compile(_RBP["NEGATED"], I)
ONLY = _RBP["ONLY"]
ONLY_BEFORE = re.compile(rf"({ONLY})\b[^.,;!?]{{0,90}}$", I)  # "only allowed", "רק מותר"
ONLY_AFTER = re.compile(rf"[^.,;!?]{{0,40}}?({ONLY})", I)  # "permitted only between", "מותר ... רק בין"
REQUIRE = [(lbl, re.compile("|".join(p for p in (
    REQ_PATTERNS[rk] if rk else "", "|".join(_LEX[ek]) if ek else "", _RBP[rawk] if rawk else "",
) if p), I)) for lbl, rk, ek, rawk in _LEX["RB_REQUIRE_SPEC"]]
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


def affirmative_directive_reject(text: str) -> ParseResult | None:
    """Reject affirmative non-restriction directives (mandating send/share/run with no restriction guard)."""
    clean = sanitize(text or "")
    head = clean[:MAX_TEXT + 1]
    if (_R["AFFIRM_DIRECTIVE"].search(head) and not _R["RESTRICTION_GUARD"].search(head)
            and N.parse_budget(head) is None and not has_arg_constraint(head)):
        return _oos_reject(clean, _MSG["affirm_dir"], low=False)
    return None
