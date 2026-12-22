"""Deterministic normalizers: identifiers, durations, clock times, language. EN + HE (+ RU/AR/DE/FR/ES packs).
No translation: only common localized tool phrases map to their ASCII tool ids."""
import re
import unicodedata
from functools import cache
from zoneinfo import available_timezones

from parser.lang_router import _INVISIBLE, detect_lang, fold_mixed_word
from parser.lexicon import LEXICON, alternatives, compile_rx
from parser.quantity import DIGITS, bad_duration, duration, duration_s, limits, parse_budget, parse_budgets, quantities

HE = "א-ת"
BUSINESS_HOURS = ("08:00", "18:00")
HE_CHAR = re.compile(f"[{HE}]")

_PATTERNS: dict[str, str] = LEXICON["text_patterns"]
TEXT_RX = compile_rx("text_patterns")
IANA_ZONE = TEXT_RX["IANA_CAND"]
BUSINESS = re.compile(alternatives("business_hours"), re.IGNORECASE)
ALLOWED_WINDOW = re.compile(_PATTERNS["ALLOWED_WINDOW"], re.IGNORECASE)
CLOCK = re.compile(_PATTERNS["CLOCK"], re.IGNORECASE)
TIMES = re.compile(_PATTERNS["TIMES"], re.IGNORECASE)
RANGE = re.compile(_PATTERNS["RANGE"], re.IGNORECASE)
BARE = re.compile(_PATTERNS["BARE"])
H24 = re.compile(_PATTERNS["H24"], re.IGNORECASE)


def _bare(text: str) -> str:
    t = text.strip().strip("`'\"").strip()
    return re.sub(r"^the\s+|(?:\s+|-)(?:tool|agent(?:en)?)$", "", t, flags=re.IGNORECASE).strip("`'\"")


GERUND: dict[str, str] = dict(LEXICON["verb_stems"])
DETERMINER: set[str] = set(LEXICON["determiners"])
EXTERNAL_API = re.compile(_PATTERNS["EXTERNAL_API"], re.IGNORECASE)


def external_api(text: str) -> str | None:
    """'external (non-allowlisted) APIs' -> 'external_apis' (plural kept, as tool_name gives for 'external APIs')."""
    m = EXTERNAL_API.search(text)
    return None if not m else "external_apis" if m[1].lower() == "is" else "external_api"


LOCAL_TOOLS = [(re.compile(p, re.IGNORECASE), name) for p, name in LEXICON["local_tools"]]


ESCALATE = re.compile(alternatives("escalate_words"), re.IGNORECASE)
HANDOFF = re.compile(ESCALATE.pattern + "|" + alternatives("handoff_extra"), re.IGNORECASE)
DENY = re.compile(alternatives("deny_words"), re.IGNORECASE)
NOT_BEFORE = re.compile(_PATTERNS["NOT_BEFORE"], re.IGNORECASE)
TOOL_ID = re.compile(r"`[^`]*`|\b\w*_\w*\b")  # tool names are not cue words ("approve_loan", "`escalate_ticket`")

COND = re.compile(_PATTERNS["COND"], re.IGNORECASE)
ALWAYS = re.compile(_PATTERNS["ALWAYS"], re.IGNORECASE)
NARROW = re.compile(_PATTERNS["NARROW"], re.IGNORECASE)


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


_ASCII_ALPHA_RE = re.compile(r"[A-Za-z]")
_WORD_TOK_RE = re.compile(r"\w+")


def _fold_mixed_match(m: re.Match[str]) -> str:
    word = m[0]
    return fold_mixed_word(word) if _ASCII_ALPHA_RE.search(word) else word


def sanitize(text: str) -> str:
    """NFKC-normalize, drop zero-width / BiDi controls, and fold mixed-script look-alikes toward majority script."""
    text = _INVISIBLE.sub("", unicodedata.normalize("NFKC", text))
    return _WORD_TOK_RE.sub(_fold_mixed_match, text) if _ASCII_ALPHA_RE.search(text) else text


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
    if TEXT_RX["SLASH_TOOL_ID"].fullmatch(bare) and ".." not in bare:
        return bare.casefold()
    words = [w for w in re.split(r"\W+", bare.casefold()) if w and w not in DETERMINER]
    words = [GERUND.get(words[0], words[0]), *words[1:]] if words else []
    if "_" not in bare and words in (["write", "files"], ["read", "files"]):
        return words[0] + "_file"  # the action in plain words; the identifier `read_files` is another tool
    return "_".join(words)


def target(text: str) -> str:
    """'the `marketing` agent' -> 'marketing'. Kept as written otherwise (lead: no translation, Hebrew intact)."""
    return _bare(text)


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
    return TEXT_RX["END_PUNCT"].sub(_keep_ampm, cleaned)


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


_BLOCKED_BUSINESS = re.compile(LEXICON["text_patterns"]["BLOCKED_BUSINESS"], re.IGNORECASE)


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


# Names that other modules read from here
_CURR_MAP: dict[str, str] = dict(LEXICON["currencies"])
__all__ = ["bad_duration", "duration", "duration_s", "limits", "parse_budget", "parse_budgets", "quantities"]

TZ_ABBREV: dict[str, str] = dict(LEXICON["time_zone_short_names"])
_TZ_ABBREV_RE = re.compile(r"\b(" + "|".join(sorted(TZ_ABBREV, key=len, reverse=True)) + r")\b")
_NON_TZ_CAPS = frozenset(LEXICON["capitals_not_time_zones"])
TZ_CITY_MAP: dict[str, str] = dict(LEXICON["time_zone_cities"])
_TZ_CITY_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(TZ_CITY_MAP, key=len, reverse=True)) + r")"
    r"\s+(?:(?:local|standard|daylight|summer|winter)\s+)?time\b",
    re.IGNORECASE,
)
_NON_TZ_TIME_NAMES = frozenset(LEXICON["words_not_time_zones"])
_UNKNOWN_TZ_TIME_RE = re.compile(
    r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+(?:(?:local|standard|daylight|summer|winter)\s+)?time\b"
)


@cache
def _iana_map() -> dict[str, str]:
    return {z.lower(): z for z in available_timezones()}


def _written_timezone(text: str) -> str | None:
    """The zone that the text writes in a known form: IANA name, "Paris time", abbreviation, "Z", then "utc"."""
    iana = _iana_map()
    for m in TEXT_RX["IANA_CAND"].finditer(text):
        cand = m.group(1).lower()
        if cand in iana:
            return iana[cand]
    m_city = _TZ_CITY_RE.search(text)
    if m_city:
        return TZ_CITY_MAP[m_city.group(1).lower()]
    m = _TZ_ABBREV_RE.search(text)
    if m:
        return TZ_ABBREV[m.group(1)]
    if TEXT_RX["TZ_Z"].search(text):
        return "UTC"
    m_utc = TEXT_RX["TZ_LOWER_UTC"].search(text)
    return TZ_ABBREV[m_utc.group(1).upper()] if m_utc else None


def _timezone_token(text: str) -> tuple[str | None, str | None]:
    """(zone, unknown token) from a word where a zone must stand: "Area/City", after a time, or after "timezone"."""
    iana = _iana_map()
    for m in TEXT_RX["IANA_FAKE"].finditer(text):
        if m.group(1).lower() not in iana:
            return None, m.group(1)
    for pat in (TEXT_RX["TZ_AFTER_TIME"], TEXT_RX["TZ_EXPLICIT_KW"]):
        for m in pat.finditer(text):
            tok = m.group(1)
            if tok in TZ_ABBREV:
                return TZ_ABBREV[tok], None
            if tok.lower() in iana:
                return iana[tok.lower()], None
            if tok not in _NON_TZ_CAPS:
                return None, tok
    return None, None


def _unknown_place_time(text: str) -> str | None:
    """"Springfield time" in a law with a time window: a place that no zone is known for."""
    if not (_window(text, None, None) or BUSINESS.search(text)):
        return None
    for m in _UNKNOWN_TZ_TIME_RE.finditer(text):
        name = m.group(1)
        words = name.lower().split()
        if words[0] in _NON_TZ_TIME_NAMES and len(words) > 1:
            words = words[1:]
            name = name.split(None, 1)[1]
        if any(w in _NON_TZ_TIME_NAMES for w in words):
            continue
        return m.group(0) if name == m.group(1) else f"{name} time"
    return None


def parse_timezone(text: str) -> tuple[str | None, str | None]:
    """Return (valid_iana_tz, unknown_tz_token) from explicit timezone cues in text."""
    t = text or ""
    written = _written_timezone(t)
    if written:
        return written, None
    zone, unknown = _timezone_token(t)
    if zone or unknown:
        return zone, unknown
    return None, _unknown_place_time(t)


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
