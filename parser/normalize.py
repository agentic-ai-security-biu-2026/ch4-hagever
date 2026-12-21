"""Deterministic normalizers: identifiers, durations, clock times, language. EN + HE (+ RU/AR/DE/FR/ES packs).
No translation: only common localized tool phrases map to their ASCII tool ids."""
import re
import unicodedata
from functools import cache
from zoneinfo import available_timezones

from parser.lang_router import _LEX, compile_rx, detect_lang
from parser.schema import MAX_WITHIN_S

HE = "א-ת"
BUSINESS_HOURS = ("08:00", "18:00")
HE_CHAR = re.compile(f"[{HE}]")

NUM: dict[str, int] = dict(_LEX["NUM"])
# "the 5 last minutes": one adjective may sit between the number and the unit
UNIT_ADJ: set[str] = set(_LEX["UNIT_ADJ"])
AR = "؀-ۿ"
DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "0123456789" * 2)  # Arabic-Indic and Persian digits
UNIT_S = {"s": 1, "m": 60, "h": 3600}
_NP: dict[str, str] = _LEX["NORM_PATTERNS"]
_NX = compile_rx("NORM_RX")
UNIT = re.compile(_NP["UNIT"], re.IGNORECASE)
SPECIAL = [(re.compile(p, re.IGNORECASE), s) for p, s in _LEX["SPECIAL"]]
BUSINESS = re.compile("|".join(_LEX["BUSINESS_ALTS"]), re.IGNORECASE)
ALLOWED_WINDOW = re.compile(_NP["ALLOWED_WINDOW"], re.IGNORECASE)
CLOCK = re.compile(_NP["CLOCK"], re.IGNORECASE)
TIMES = re.compile(_NP["TIMES"], re.IGNORECASE)
RANGE = re.compile(_NP["RANGE"], re.IGNORECASE)
BARE = re.compile(_NP["BARE"])
H24 = re.compile(_NP["H24"], re.IGNORECASE)


def _bare(text: str) -> str:
    t = text.strip().strip("`'\"").strip()
    return re.sub(r"^the\s+|(?:\s+|-)(?:tool|agent(?:en)?)$", "", t, flags=re.IGNORECASE).strip("`'\"")


GERUND: dict[str, str] = dict(_LEX["GERUND"])
DETERMINER: set[str] = set(_LEX["DETERMINER"])
EXTERNAL_API = re.compile(_NP["EXTERNAL_API"], re.IGNORECASE)


def external_api(text: str) -> str | None:
    """'external (non-allowlisted) APIs' -> 'external_apis' (plural kept, as tool_name gives for 'external APIs')."""
    m = EXTERNAL_API.search(text)
    return None if not m else "external_apis" if m[1].lower() == "is" else "external_api"


LOCAL_TOOLS = [(re.compile(p, re.IGNORECASE), name) for p, name in _LEX["LOCAL_TOOLS"]]


ESCALATE = re.compile("|".join(_LEX["ESCALATE_ALTS"]), re.IGNORECASE)
HANDOFF = re.compile(ESCALATE.pattern + "|" + "|".join(_LEX["HANDOFF_EXTRA_ALTS"]), re.IGNORECASE)
DENY = re.compile("|".join(_LEX["DENY_ALTS"]), re.IGNORECASE)
NOT_BEFORE = re.compile(_NP["NOT_BEFORE"], re.IGNORECASE)
TOOL_ID = re.compile(r"`[^`]*`|\b\w*_\w*\b")  # tool names are not cue words ("approve_loan", "`escalate_ticket`")

COND = re.compile(_NP["COND"], re.IGNORECASE)
ALWAYS = re.compile(_NP["ALWAYS"], re.IGNORECASE)
NARROW = re.compile(_NP["NARROW"], re.IGNORECASE)


def _blank_match(m: re.Match[str]) -> str:
    return " " * len(m[0])


def _mask_tool_ids(text: str) -> str:
    return TOOL_ID.sub(_blank_match, text)


def lexical_verdict(text: str) -> str:
    """deny or escalate from words alone, the same way in all 7 languages (rule_based uses this)."""
    masked = _mask_tool_ids(text)
    if any(not NOT_BEFORE.search(masked[:m.start()]) for m in ESCALATE.finditer(masked)):
        return "escalate"  # an explicit escalation word that is not negated
    has_cue = HANDOFF.search(masked) and not DENY.search(masked) and not NARROW.search(masked)
    if has_cue and (COND.search(masked) or ALWAYS.search(masked)):
        return "escalate"  # "if agent X calls Y, human approval is needed"; "Y always to a human"
    return "deny"


def verdict(text: str, label: str | None) -> str:
    """Same deny/escalate meaning in all 7 languages, whatever the model said.

    An explicit prohibition with no hand-off word is deny (the stricter verdict); an explicit, non-negated
    escalation word is escalate. Both cues hold with 100% precision on every synthetic and pack label set.
    """
    label = label or "deny"
    masked = _mask_tool_ids(text)
    if label == "escalate" and DENY.search(masked) and not HANDOFF.search(masked):
        return "deny"
    if label == "deny" and any(not NOT_BEFORE.search(masked[:m.start()]) for m in ESCALATE.finditer(masked)):
        return "escalate"
    return label


def canon(text: str) -> str:
    """NFKC, without format characters (zero-width, BiDi): how identifiers from the agent are compared."""
    return "".join(c for c in unicodedata.normalize("NFKC", text) if unicodedata.category(c) != "Cf")


def tool_name(text: str) -> str:
    """'the `send mail` tool' -> 'send_mail'; 'Uploading any files' -> 'upload_files'; 'my.custom/tool' kept intact.
    canon() + casefold: fullwidth 'ＳＥＮＤ_ｍａｉｌ' and a zero-width-split 'send_mail' are 'send_mail'."""
    text = canon(text)
    if not HE_CHAR.search(text):  # RU/AR/DE/FR/ES phrases only; Hebrew is kept as written
        name = next((n for p, n in LOCAL_TOOLS if p.search(text)), None)
        if name:
            return name
    bare = _bare(text)
    if EXTERNAL_API.fullmatch(bare):
        return external_api(text) or bare.casefold()
    if _NX["SLASH_TOOL_ID"].fullmatch(bare) and ".." not in bare:
        return bare.casefold()
    words = [w for w in re.split(r"\W+", bare.casefold()) if w and w not in DETERMINER]
    return "_".join([GERUND.get(words[0], words[0]), *words[1:]] if words else [])


def target(text: str) -> str:
    """'the `marketing` agent' -> 'marketing'. Kept as written otherwise (lead: no translation, Hebrew intact)."""
    return _bare(text)


def _num(word: str) -> float | None:
    for w in (word, word[1:], word[2:]):  # Hebrew prefixes ב/ל/ו/ה/מ/ש/כ, up to two ("ב-5": "-" splits words)
        if w and (w in NUM or re.fullmatch(r"\d+(?:\.\d+)?", w)):
            return NUM.get(w) or float(w)
        if not word or word[0] not in "בלוהמשכ":
            break
    return None


HALF = re.compile(_NP["HALF"], re.IGNORECASE)
_BARE_PLURAL_UNIT = re.compile("^(?:" + "|".join(_LEX["BARE_PLURAL_UNIT_ALTS"]) + ")$", re.IGNORECASE)
NEGATIVE_DUR_RE = re.compile(_NP["NEGATIVE_DUR"], re.IGNORECASE)
ZERO_DUR_RE = re.compile(_NP["ZERO_DUR"], re.IGNORECASE)

_NEG_PREFIX_RE = re.compile(r"(?:(?:^|(?<=[\s(]))[-−]|[-−]{2,})\s*$")
_NUM_BEFORE_UNIT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:[\w.]+\s+)?$")
_SUBSECOND_PHRASE_RE = re.compile(
    r"(?:half\s+(?:a\s+)?second|חצי\s+שני[הי]|(?<![\d.])(?:\d+(?:\.\d+)?)\s*"
    r"(?:ms|msec|milliseconds?|microseconds?|µs))\b",
    re.IGNORECASE,
)
_HALF_CUE_RE = re.compile(r"half|וחצי|половиной|halb|einhalb|medi[oa]|demi|نصف", re.IGNORECASE)
_DUR_JOIN_WORDS = r"(?:and|&|ו-?|и|und|et|y|و)"
_DUR_JOIN_RE = re.compile(
    rf"^\s*(?:{_DUR_JOIN_WORDS}\s*|,\s*(?:{_DUR_JOIN_WORDS}\s*)?)?$",
    re.IGNORECASE,
)
_COMPACT_CHAIN_RE = re.compile(
    r"(?<![$€£₪A-Za-z0-9_.])((?:\d+(?:\.\d+)?[hms]){2,3})"
    r"\b(?!\s*(?:usd|eur|gbp|ils|nis|rub|dollars?|euros?|pounds?|shekels?)\b)",
    re.IGNORECASE,
)
_COMPACT_PART_RE = re.compile(r"(\d+(?:\.\d+)?)([hms])", re.IGNORECASE)
_AR_DEFINITE_PREFIX_RE = re.compile(r"^[وبل]?(?:ال)?")


def _strip_half(text: str) -> tuple[str, int]:
    return HALF.subn("", text) if _HALF_CUE_RE.search(text) else (text, 0)


def _unit_key(match: re.Match[str]) -> str:
    return next(k for k, v in match.groupdict().items() if v)[-1]


def _consume_leading_number(prefix: str) -> tuple[float | None, bool, int]:
    """Return (numeric_value, has_adj, consume_start_idx) reading backwards from the end of prefix."""
    tokens = list(re.finditer(r"[\w.]+", prefix.lower()))
    has_adj = bool(tokens and tokens[-1].group(0) in UNIT_ADJ)
    if has_adj:
        tokens.pop()
    total = 0.0
    found_num = False
    start_idx = len(prefix)
    for tok in reversed(tokens):
        v = _num(tok.group(0))
        if v is None:
            break
        total += v
        found_num = True
        start_idx = tok.start()
    return (total if found_num else None), has_adj, start_idx


def _extract_leading_number(prefix: str) -> tuple[float | None, bool]:
    val, has_adj, _ = _consume_leading_number(prefix)
    return val, has_adj


def _duration_tokens(t: str) -> list[tuple[int, int, str, str]]:
    """Return non-overlapping (start, end, kind, raw) for UNIT, COMPACT_CHAIN, and COMPACT_DUR tokens."""
    spans: list[tuple[int, int, str, str]] = []
    taken: list[tuple[int, int]] = []
    specs = (
        ("chain", _COMPACT_CHAIN_RE, True, 1),
        ("unit", UNIT, False, 0),
        ("compact", _NX["COMPACT_DUR"], False, 0),
    )
    for kind, pat, check_neg, grp in specs:
        for m in pat.finditer(t):
            st, en = m.start(), m.end()
            if kind != "unit":
                prefix = t[:st]
                if _NX["CURR_BEFORE"].search(prefix) or (check_neg and _NEG_PREFIX_RE.search(prefix)):
                    continue
            if all(en <= a or b <= st for a, b in taken):
                spans.append((st, en, kind, m.group(grp)))
                taken.append((st, en))
    spans.sort()
    return spans


def _token_duration(t: str, start: int, kind: str, raw: str,
                    prev_end: int | None, require_explicit: bool) -> tuple[float | None, str | None, bool]:
    """Return (seconds, last_unit, is_adjacent_continuation) for a single duration token."""
    if prev_end is not None and kind != "unit" and not _DUR_JOIN_RE.fullmatch(t[prev_end:start]):
        return None, None, False
    if kind == "chain":
        parts = _COMPACT_PART_RE.findall(raw)
        total = sum(float(n) * UNIT_S[u.lower()] for n, u in parts)
        return (total, parts[-1][1].lower(), True) if total > 0 else (None, None, False)
    if kind == "compact":
        cm = _COMPACT_PART_RE.fullmatch(raw)
        val = float(cm.group(1)) if cm else 0.0
        if not cm or val <= 0:
            return None, None, False
        u = cm.group(2).lower()
        return val * UNIT_S[u], u, True
    um = UNIT.fullmatch(raw)
    if not um:
        return None, None, False
    u = _unit_key(um)
    prefix = t[:start] if prev_end is None else t[prev_end:start]
    n, has_adj, consume_idx = _consume_leading_number(prefix)
    if prev_end is not None:
        if n is None or n <= 0 or not _DUR_JOIN_RE.fullmatch(prefix[:consume_idx]):
            return None, None, False
        return n * UNIT_S[u], u, True
    stripped = _AR_DEFINITE_PREFIX_RE.sub("", raw.lstrip("בלוה"))
    if n is None and require_explicit and not has_adj and _BARE_PLURAL_UNIT.match(stripped):
        return None, None, False
    if n is not None and n <= 0:
        return None, None, False
    return (n if n is not None else 1.0) * UNIT_S[u], u, True


def _sum_duration(t: str, *, require_explicit: bool = False) -> tuple[float | None, str | None, str | None]:
    """Return (total_seconds, last_unit, matched_snippet) summing adjacent compound duration clauses."""
    total, last_unit, first_start, prev_end = 0.0, None, None, None
    for st, en, kind, raw in _duration_tokens(t):
        sec, u, ok = _token_duration(t, st, kind, raw, prev_end, require_explicit)
        if prev_end is None:
            if not ok or sec is None:
                continue
            total, last_unit, prev_end = sec, u, en
            first_start = _consume_leading_number(t[:st])[2] if kind == "unit" else st
        else:
            if not ok or sec is None:
                break
            total += sec
            last_unit, prev_end = u, en
    if last_unit is None or first_start is None or prev_end is None:
        return None, None, None
    return total, last_unit, t[first_start:prev_end].strip()


def has_excessive_duration(text: str) -> str | None:
    """Return matched duration snippet if it exceeds MAX_WITHIN_S (1 year), else None."""
    t = (text or "").lower().translate(DIGITS)
    if has_negative_duration(t):
        return None
    t_no_half, half = _strip_half(t)
    total, last_unit, snippet = _sum_duration(t_no_half, require_explicit=True)
    if total is not None and last_unit is not None:
        raw_s = total + (0.5 * UNIT_S[last_unit] if half else 0.0)
        if raw_s > MAX_WITHIN_S:
            return snippet
    return None


def has_negative_duration(text: str) -> str | None:
    """Return matched negative-signed duration (e.g. '-5 minutes', '-30s'), else None."""
    m = NEGATIVE_DUR_RE.search((text or "").translate(DIGITS))
    return m.group(0).strip() if m else None


def has_zero_duration(text: str) -> str | None:
    """Return matched explicit zero duration (e.g. '0 minutes', '0s', '0 דקות'), else None."""
    t = (text or "").translate(DIGITS)
    hits = (m.group(0).strip() for m in ZERO_DUR_RE.finditer(t) if not _NX["CURR_BEFORE"].search(t[:m.start()]))
    return next(hits, None)


def has_subsecond_duration(text: str) -> str | None:
    """Return matched positive sub-second duration (0 < raw_s < 1), preserving currency guards."""
    t = (text or "").translate(DIGITS)
    phrase_m = _SUBSECOND_PHRASE_RE.search(t)
    if phrase_m and not _NX["CURR_BEFORE"].search(t[:phrase_m.start()]):
        return phrase_m.group(0).strip()
    for cm in _NX["COMPACT_DUR"].finditer(t):
        prefix = t[:cm.start()]
        if _NX["CURR_BEFORE"].search(prefix) or _NEG_PREFIX_RE.search(prefix):
            continue
        raw_s = float(cm.group("cn")) * UNIT_S[cm.group("cu").lower()]
        if 0 < raw_s < 1:
            return cm.group(0).strip()
    for m in UNIT.finditer(t):
        prefix = t[:m.start()]
        if _NX["CURR_BEFORE"].search(prefix):
            continue
        val, _ = _extract_leading_number(prefix)
        if val is None:
            continue
        num_m = _NUM_BEFORE_UNIT_RE.search(prefix)
        if num_m:
            num_prefix = prefix[:num_m.start()]
            if _NX["CURR_BEFORE"].search(num_prefix) or _NEG_PREFIX_RE.search(num_prefix):
                continue
        unit = _unit_key(m)
        raw_s = val * UNIT_S[unit]
        if 0 < raw_s < 1:
            return f"{num_m.group(1)} {m.group(0).strip()}" if num_m else m.group(0).strip()
    return None


def _prep_duration_text(text: str, require_explicit: bool) -> str | None:
    t = (text or "").lower().translate(DIGITS)
    if has_negative_duration(t) or has_subsecond_duration(t):
        return None
    return re.sub(r"\boff[- ]hours\b", " ", BUSINESS.sub(" ", t), flags=re.IGNORECASE) if require_explicit else t


def _finalize_duration(total: float | None, last_unit: str | None, half: int) -> int | None:
    if total is None or last_unit is None:
        return None
    raw_s = total + (0.5 * UNIT_S[last_unit] if half else 0.0)
    return int(raw_s) if 1 <= raw_s <= MAX_WITHIN_S else None


def duration_snippet_s(text: str, *, require_explicit: bool = False) -> tuple[int | None, str | None]:
    """Return (seconds, matched_snippet) using compound duration summation."""
    t = _prep_duration_text(text, require_explicit)
    if t is None:
        return None, None
    t_no_half, half = _strip_half(t)
    total, last_unit, snippet = _sum_duration(t_no_half, require_explicit=require_explicit)
    secs = _finalize_duration(total, last_unit, half)
    return (secs, snippet) if secs is not None else (None, None)


def duration_s(text: str, *, require_explicit: bool = False) -> int | None:
    """'5 minutes' -> 300, '1 hour 30 minutes' -> 5400, 'полтора часа' -> 5400, 'שעה וחצי' -> 5400.
    None for no unit, zero/negative/sub-second lengths, or durations exceeding MAX_WITHIN_S."""
    t = _prep_duration_text(text, require_explicit)
    if t is None:
        return None
    t, half = _strip_half(t)  # before SPECIAL: "a half hours" must not read as "half hour"
    special_s = next((s for pat, s in SPECIAL if pat.search(t)), None)
    if special_s is not None:
        return special_s if special_s <= MAX_WITHIN_S else None
    total, last_unit, _ = _sum_duration(t, require_explicit=require_explicit)
    return _finalize_duration(total, last_unit, half)


def clock(text: str) -> str | None:
    """'8am' -> '08:00', '18:00' -> '18:00', '6 pm' -> '18:00', '14h30' -> '14:30', '17 Uhr' -> '17:00',
    '١٤:٠٠' -> '14:00'. None if not a valid time."""
    m = CLOCK.search(text.translate(DIGITS))
    if not m:
        return None
    h, mins, ampm = int(m[1]), int(m[2] or m[3] or 0), (m[4] or "").lower()
    if ampm.startswith("p") and h < 12:
        h += 12
    elif ampm.startswith("a") and h == 12:
        h = 0
    return f"{h:02}:{mins:02}" if h < 24 and mins < 60 else None


def _strip_end_punct(raw: str) -> str:
    def _keep_ampm(m: re.Match[str]) -> str:
        return m.group(1) or ""

    cleaned = raw.strip().lstrip("-–— ")
    return _NX["END_PUNCT"].sub(_keep_ampm, cleaned)


def pick_clock_window(starts: list[str] | tuple[str, ...],
                      ends: list[str] | tuple[str, ...]) -> tuple[str | None, str | None]:
    """Return the first (start, end) span pair that both parse as valid clock times."""
    valid_starts = [s for s in (_strip_end_punct(x) for x in starts) if s and clock(s)]
    valid_ends = [e for e in (_strip_end_punct(x) for x in ends) if e and clock(e)]
    if valid_starts and valid_ends:
        return valid_starts[0], valid_ends[0]
    return None, None


def _window(text: str, start: str | None, end: str | None) -> tuple[str, str] | None:
    """Raw time strings of the window: valid clock spans, else a range phrase, else two explicit times."""
    if start and end:
        s = _strip_end_punct(start)
        e = _strip_end_punct(end)
        if s and e and clock(s) and clock(e):
            return s, e
    text = text.translate(DIGITS)
    m = RANGE.search(text)
    if m:
        return m[1], m[2]
    found = TIMES.findall(text)
    return (found[0], found[1]) if len(found) >= 2 else None


def _no_ampm(raw: str) -> bool:
    """A bare hour 1-12 ('2') could be 02:00 or 14:00. '14', '0', '2:30', '2pm' are not ambiguous."""
    m = BARE.fullmatch(raw)
    return bool(m) and 1 <= int(m[1]) <= 12


def _guessed(raw: tuple[str, str]) -> bool:
    """AM/PM is a guess unless the other end is clearly 24-hour ('between 9 and 17')."""
    clear24 = any(
        (m and (int(m[1]) == 0 or int(m[1]) >= 13)) or H24.search(r)
        for r in raw for m in (BARE.fullmatch(r),)
    )
    return (_no_ampm(raw[0]) or _no_ampm(raw[1])) and not clear24


def _readings(raw: tuple[str, str]) -> list[tuple[str, str]]:
    """Possible (start, end) for a written window, most likely first: '2 to 4' -> 02-04, 14-16; '9 to 5' -> 09-17."""
    am = (clock(raw[0]), clock(raw[1]))
    pm = tuple(clock(r + " pm") if _no_ampm(r) else clock(r) for r in raw)
    out = [w for w in (am, pm) if w[0] < w[1]] or [(am[0], pm[1])]
    return list(dict.fromkeys(out))


_BLOCKED_BUSINESS = re.compile(_LEX["NORM_PATTERNS"]["BLOCKED_BUSINESS"], re.IGNORECASE)


def _time_clause(text: str, raw: tuple[str, str] | None) -> str:
    """Return the clause holding the time window so 'only' in an unrelated clause does not invert it."""
    clauses = [c.strip() for c in re.split(r"[.;!?\n]+", text) if c.strip()]
    if len(clauses) <= 1:
        return text
    return next(
        (c for c in clauses if (raw and (raw[0].strip() in c or raw[1].strip() in c or RANGE.search(c)))
         or BUSINESS.search(c)),
        text,
    )


def hours(text: str, start: str | None = None, end: str | None = None) -> tuple[str, str, bool] | None:
    """Allowed window (start, end, assumed). Explicit times win over 'business hours' (08:00-18:00, assumed).
    'outside/only/except A-B' allows A-B; a bare 'not between A and B' or 'never ... during business hours'
    blocks that window, so A-B is inverted to (B, A).
    Bare hours with no AM/PM ('2 to 4') are read as written (02:00-04:00) with assumed=True."""
    raw = _window(text, start, end)
    clause = _time_clause(text, raw)
    if raw and clock(raw[0]) and clock(raw[1]):
        guessed = _guessed(raw)
        a, b = _readings(raw)[0] if guessed else (clock(raw[0]), clock(raw[1]))
        return (a, b, guessed) if ALLOWED_WINDOW.search(clause) else (b, a, guessed)
    if BUSINESS.search(text):
        if _BLOCKED_BUSINESS.search(clause) and DENY.search(clause) and not ALLOWED_WINDOW.search(clause):
            return (BUSINESS_HOURS[1], BUSINESS_HOURS[0], True)
        return (*BUSINESS_HOURS, True)
    return None


TZ_ABBREV: dict[str, str] = dict(_LEX["TZ_ABBREV"])
_TZ_ABBREV_RE = re.compile(r"\b(" + "|".join(sorted(TZ_ABBREV, key=len, reverse=True)) + r")\b")
_NON_TZ_CAPS = frozenset(_LEX["NON_TZ_CAPS"])
TZ_CITY_MAP: dict[str, str] = dict(_LEX["TZ_CITY_MAP"])
_TZ_CITY_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(TZ_CITY_MAP, key=len, reverse=True)) + r")"
    r"\s+(?:(?:local|standard|daylight|summer|winter)\s+)?time\b",
    re.IGNORECASE,
)
_NON_TZ_TIME_NAMES = frozenset(_LEX["NON_TZ_TIME_NAMES"])
_UNKNOWN_TZ_TIME_RE = re.compile(
    r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+(?:(?:local|standard|daylight|summer|winter)\s+)?time\b"
)


@cache
def _iana_map() -> dict[str, str]:
    return {z.lower(): z for z in available_timezones()}


def parse_timezone(text: str) -> tuple[str | None, str | None]:
    """Return (valid_iana_tz, unknown_tz_token) from explicit timezone cues in text."""
    t = text or ""
    iana = _iana_map()
    for m in _NX["IANA_CAND"].finditer(t):
        cand = m.group(1).lower()
        if cand in iana:
            return iana[cand], None
    m_city = _TZ_CITY_RE.search(t)
    if m_city:
        return TZ_CITY_MAP[m_city.group(1).lower()], None
    m = _TZ_ABBREV_RE.search(t)
    if m:
        return TZ_ABBREV[m.group(1)], None
    if _NX["TZ_Z"].search(t):
        return "UTC", None
    m_utc = _NX["TZ_LOWER_UTC"].search(t)
    if m_utc:
        return TZ_ABBREV[m_utc.group(1).upper()], None
    for m in _NX["IANA_FAKE"].finditer(t):
        if m.group(1).lower() not in iana:
            return None, m.group(1)
    for pat in (_NX["TZ_AFTER_TIME"], _NX["TZ_EXPLICIT_KW"]):
        for m in pat.finditer(t):
            tok = m.group(1)
            if tok in TZ_ABBREV:
                return TZ_ABBREV[tok], None
            if tok.lower() in iana:
                return iana[tok.lower()], None
            if tok not in _NON_TZ_CAPS:
                return None, tok
    if _window(t, None, None) or BUSINESS.search(t):
        for m in _UNKNOWN_TZ_TIME_RE.finditer(t):
            name = m.group(1)
            words = name.lower().split()
            if words[0] in _NON_TZ_TIME_NAMES and len(words) > 1:
                words = words[1:]
                name = name.split(None, 1)[1]
            if any(w in _NON_TZ_TIME_NAMES for w in words):
                continue
            return None, m.group(0) if name == m.group(1) else f"{name} time"
    return None, None


def hours_question(text: str, start: str | None = None, end: str | None = None,
                   tz: str | None = None) -> str | None:
    """The question to ask when hours() had to guess, else None."""
    raw = _window(text, start, end)
    if raw and clock(raw[0]) and clock(raw[1]):
        if not _guessed(raw):
            return None
        options = " or ".join(f"{a}-{b}" for a, b in _readings(raw))
        return f"The time range '{raw[0].strip()} to {raw[1].strip()}' has no AM/PM. Did you mean {options}?"
    if BUSINESS.search(text):
        return (f"Confirm the default business hours ({BUSINESS_HOURS[0]}-{BUSINESS_HOURS[1]} "
                f"{tz or 'Asia/Jerusalem'}), or give the exact hours.")
    return None


def lang(text: str) -> str:
    return detect_lang(text)


# --- Cumulative budgets: deterministic EN + HE parsing ---

_CURR_MAP: dict[str, str] = dict(_LEX["_CURR_MAP"])
_BUDGET_WINS = tuple((w, re.compile("|".join(alts), re.IGNORECASE)) for w, alts in _LEX["BUDGET_WINS"])
_HAS_BUDGET_WINDOW = re.compile("|".join(p.pattern for _, p in _BUDGET_WINS), re.IGNORECASE)


_WORD_NUMS: dict[str, int] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_WORD_NUM_TOK = "(?:" + "|".join([*_WORD_NUMS, "hundred", "thousand", "million"]) + ")"
_BUDGET_WORD_RE = re.compile(
    rf"(\b(?:more\s+than|at\s+most|no\s+more\s+than|up\s+to|max|maximum|exceed(?:ing|s)?"
    rf"|cap(?:ped|ping|s)?\b[^.,;!?]{{0,30}}?\bat|limit\b[^.,;!?]{{0,30}}?\bto)\s+)"
    rf"({_WORD_NUM_TOK}(?:[\s-]+(?:and[\s-]+)?{_WORD_NUM_TOK})*)"
    rf"(?=\s+(?:times?|calls?|emails?|messages?|uploads?|requests?|transfers?"
    rf"|dollars?|euros?|pounds?|shekels?|usd|eur|gbp|ils|nis)\b)",
    re.IGNORECASE,
)


def parse_word_number(raw: str) -> float | None:
    """Parse English cardinal number words (1-99 + hundred/thousand/million) to float."""
    tokens = [tok for tok in re.split(r"[\s-]+", (raw or "").strip().lower()) if tok]
    if not tokens:
        return None
    total, current, seen = 0.0, 0.0, False
    for tok in tokens:
        if tok == "and":
            continue
        if tok in _WORD_NUMS:
            current += _WORD_NUMS[tok]
        elif tok == "hundred":
            current = (current or 1.0) * 100.0
        elif tok in ("thousand", "million"):
            total += (current or 1.0) * (1000.0 if tok == "thousand" else 1_000_000.0)
            current = 0.0
        else:
            return None
        seen = True
    return (total + current) if seen else None


def _replace_budget_word_num(m: re.Match[str]) -> str:
    val = parse_word_number(m.group(2))
    if val is None or val <= 0:
        return m.group(0)
    return f"{m.group(1)}{int(val) if val.is_integer() else val}"


def _parse_float(raw: str, mag: str = "") -> float | None:
    try:
        v = float(raw.replace(",", ""))
    except ValueError:
        return None
    v *= 1000.0 if mag == "k" else (1_000_000.0 if mag == "m" else 1.0)
    return v if v > 0 else None


_BUDGET_COORD_SEP_RE = re.compile(
    r"^\s*(?:,?\s*(?:and|or|&|ו-?|ו|und|oder|et|ou|y|o|и|или|و|أو)|,|;)\s*",
    re.IGNORECASE,
)
_BUDGET_BARE_NEXT_RE = re.compile(
    r"(?:(?P<cpre>[₪$€£])\s*)?"
    r"(?P<val>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"(?P<mag>[km]\b)?"
    r"(?:\s*(?P<csuf>" + _NP["CURR_SUFFIX"].removeprefix("(?P<csuf>").removesuffix(")") + r"))?",
    re.IGNORECASE,
)
_BUDGET_WIN_ONLY_RE = re.compile(
    r"^\s*(?:(?:" + "|".join(p.pattern for _, p in _BUDGET_WINS) + r")(?:\s*,)?\s*)",
    re.IGNORECASE,
)


def _match_budget_window(seg: str) -> str | None:
    hits: list[tuple[int, str]] = []
    for w, pat in _BUDGET_WINS:
        m = pat.search(seg)
        if m:
            hits.append((m.start(), w))
    return min(hits)[1] if hits else None


def _overlaps_any(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    return any(start < b and a < end for a, b in spans)


def _item_start(item: dict) -> int:
    return item["start"]


def _budget_entry(kind: str, val: float, curr: str | None, st: int, en: int, explicit: bool) -> dict:
    return {"kind": kind, "val": val, "curr": curr, "start": st, "end": en, "explicit": explicit}


def _match_val_curr(m: re.Match[str]) -> tuple[float | None, str | None]:
    curr = _CURR_MAP.get((m.group("cpre") or m.group("csuf") or "").lower())
    mag = (m.groupdict().get("mag") or "").lower()
    if mag == "m" and curr is None:
        return None, None  # avoid reading bare '5m' (5 minutes) as 5 million
    return _parse_float(m.group("val"), mag), curr


def _extract_raw_budget_items(t: str) -> list[dict]:
    """Extract all (amount | calls) budget clauses with (start, end) spans in text order."""
    items: list[dict] = []
    taken: list[tuple[int, int]] = []
    for pat, is_amt_op in ((_NX["AMT_OP"], True), (_NX["NEG_MORE_THAN_AMT"], False)):
        for m in pat.finditer(t):
            st, en = m.start(), m.end()
            val, curr = (None, None) if _overlaps_any(st, en, taken) else _match_val_curr(m)
            if val is None:
                continue
            unit_m = _NX["CALL_UNIT_AFTER"].match(t[en:en + 35])
            if curr is not None or (is_amt_op and not unit_m and _NX["EXPLICIT_CMP"].match(m.group(0))):
                items.append(_budget_entry("amount", val, curr, st, en, True))
                taken.append((st, en))
            elif unit_m:
                u_end = en + unit_m.end()
                items.append(_budget_entry("calls", int(val), None, st, u_end, not is_amt_op))
                taken.append((st, u_end))
    for mc in _NX["CALLS_PAT"].finditer(t):
        st, en, n = mc.start(), mc.end(), int(mc.group("n"))
        if n <= 0 or _overlaps_any(st, en, taken):
            continue
        unit_m = _NX["CALL_UNIT_AFTER"].match(t[en:en + 35])
        u_end = en + unit_m.end() if unit_m else en
        items.append(_budget_entry("calls", n, None, st, u_end, False))
        taken.append((st, u_end))
    if not items and _HAS_BUDGET_WINDOW.search(t):
        mc = _NX["HE_UPTO_CALLS"].search(t)
        if mc and int(mc.group("n")) > 0:
            items.append(_budget_entry("calls", int(mc.group("n")), None, mc.start(), mc.end(), False))
            taken.append((mc.start(), mc.end()))
    items.sort(key=_item_start)
    # Pick up coordinated trailing limits sharing the preceding comparator.
    idx = 0
    while idx < len(items):
        pos = items[idx]["end"]
        wm = _BUDGET_WIN_ONLY_RE.match(t[pos:])
        pos += wm.end() if wm else 0
        sep_m = _BUDGET_COORD_SEP_RE.match(t[pos:])
        cand_pos = pos + sep_m.end() if sep_m else -1
        bm = _BUDGET_BARE_NEXT_RE.match(t[cand_pos:]) if sep_m else None
        idx += 1
        if not bm:
            continue
        b_start, b_end = cand_pos + bm.start(), cand_pos + bm.end()
        val, curr = (None, None) if _overlaps_any(b_start, b_end, taken) else _match_val_curr(bm)
        if val is None:
            continue
        unit_m = _NX["CALL_UNIT_AFTER"].match(t[b_end:b_end + 35])
        if curr is not None:
            items.insert(idx, _budget_entry("amount", val, curr, b_start, b_end, True))
            taken.append((b_start, b_end))
        elif unit_m and not _overlaps_any(b_start, b_end + unit_m.end(), taken):
            u_end = b_end + unit_m.end()
            items.insert(idx, _budget_entry("calls", int(val), None, b_start, u_end, True))
            taken.append((b_start, u_end))
    items.sort(key=_item_start)
    return items


def parse_budgets(text: str) -> list[dict]:
    """Parse all cumulative call-count and amount budgets (7 languages).

    Same-window amount + call limits merge into one dict; distinct windows emit separate dicts.
    """
    t = _BUDGET_WORD_RE.sub(_replace_budget_word_num, (text or "").translate(DIGITS))
    has_win = bool(_HAS_BUDGET_WINDOW.search(t))
    if not has_win and _NX["PER_CALL_GATE"].search(t):
        return []
    raw_items = _extract_raw_budget_items(t)
    if not raw_items:
        return []
    has_call_ctx = bool(_NX["CALL_CTX"].search(t))
    filtered = [it for it in raw_items if it["kind"] == "amount" or has_win or has_call_ctx]
    if not filtered:
        return []
    for idx, it in enumerate(filtered):
        next_start = filtered[idx + 1]["start"] if idx + 1 < len(filtered) else len(t)
        it["window"] = _match_budget_window(t[it["end"]:next_start])
    fallback_win = _match_budget_window(t) or "session"
    for idx in range(len(filtered) - 1, -1, -1):
        if filtered[idx]["window"] is None:
            nxt = filtered[idx + 1]["window"] if idx + 1 < len(filtered) else None
            filtered[idx]["window"] = nxt or fallback_win
    merged: list[dict] = []
    for it in filtered:
        win, key = it["window"], "max_amount" if it["kind"] == "amount" else "max_calls"
        fields = {"max_amount": it["val"], "currency": it["curr"]} if key == "max_amount" else {"max_calls": it["val"]}
        slot = next((entry for entry in merged if entry["window"] == win and key not in entry), None)
        if slot is not None:
            slot.update(fields)
        else:
            merged.append({**fields, "window": win})
    return merged


def parse_budget(text: str) -> dict | None:
    """Parse cumulative call-count or amount budgets (EN/HE/DE/FR/ES/RU/AR). Returns None for per-call thresholds."""
    budgets = parse_budgets(text)
    return budgets[0] if budgets else None
