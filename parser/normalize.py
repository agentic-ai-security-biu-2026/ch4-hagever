"""Deterministic normalizers: identifiers, durations, clock times, language. EN + HE (+ RU/AR/DE/FR/ES packs).
No translation: only common localized tool phrases map to their ASCII tool ids."""
import re
import unicodedata
from functools import cache
from zoneinfo import available_timezones

from parser.lang_router import _LEX, detect_lang

HE = "א-ת"
BUSINESS_HOURS = ("08:00", "18:00")
HE_CHAR = re.compile(f"[{HE}]")

NUM: dict[str, int] = dict(_LEX["NUM"])
# "the 5 last minutes": one adjective may sit between the number and the unit
UNIT_ADJ: set[str] = set(_LEX["UNIT_ADJ"])
AR = "؀-ۿ"
DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "0123456789" * 2)  # Arabic-Indic and Persian digits
UNIT_S = {"s": 1, "m": 60, "h": 3600}
_ORD_SECOND_AFTER = (r"(?!\s+(?:reviewer|approver|factor|human|person|eyes|approval|sign[- ]?off|"
                     r"manager|check|party|opinion|step|stage|layer|agent|tool|rule|call|time)\b)")
UNIT = re.compile(rf"\b(?:(?P<s>seconds|second{_ORD_SECOND_AFTER}|secs?|sekunden?|secondes?|segundos?|секунд[ауы]?)"
                  rf"|(?P<m>minutes?|mins?|minuten?|minutos?|минут[ауы]?)"
                  rf"|(?P<h>hours?|hrs?|stunden?|heures?|horas?|час(?:а|ов|у)?))\b"
                  rf"|(?<![{HE}])[בלוה]?(?:(?P<hs>שניות|שנייה|שניה)|(?P<hm>דקות|דקה)|(?P<hh>שעות|שעה))(?![{HE}])"
                  rf"|(?<![{AR}])[وبل]?(?:(?P<as>ثوان[يٍ]?|ثاني[ةه])|(?P<am>دقائق|دقيق[ةه])|(?P<ah>ساعات|ساع[ةه]))(?![{AR}])",
                  re.I)
_COMPACT_DUR = re.compile(
    r"(?<![$€£₪A-Za-z0-9_.])(?P<cn>\d+(?:\.\d+)?)(?P<cu>[smh])\b"
    r"(?!\s*(?:usd|eur|gbp|ils|nis|rub|dollars?|euros?|pounds?|shekels?)\b)", re.I)
_CURR_BEFORE_RE = re.compile(r"(?:[$€£₪]|\b(?:usd|eur|gbp|ils|nis|rub))\s*$", re.I)
SPECIAL = [(re.compile(p, re.I), s) for p, s in _LEX["SPECIAL"]]
BUSINESS = re.compile("|".join(_LEX["BUSINESS_ALTS"]), re.I)
ALLOWED_WINDOW = re.compile(_LEX["NORM_PATTERNS"]["ALLOWED_WINDOW"], re.I)
CLOCK = re.compile(
    r"\b(?<![:.])(\d{1,2})(?:[:.](\d{2})(?!\d)|h(\d{2})?(?!\d))?(?![:.]\d)\s*(am|pm|a\.m\.|p\.m\.|uhr)?(?!\w)",
    re.I,
)
TIMES = re.compile(r"\b\d{1,2}:\d{2}\b|\b\d{1,2}(?::\d{2})?\s*(?:am|pm)\b|\b\d{1,2}h\d{2}\b|\b\d{1,2}\s*uhr\b", re.I)
_T = r"(\d{1,2}(?::\d{2}|h(?:\d{2})?(?![a-zа-я]))?(?:\s*(?:am|pm|uhr))?)"
_FROM = (rf"\bbetween|\bfrom|\boutside(?:\s+of)?|בין(?:\s+השעות)?|(?<![{HE}])מ-?"
         rf"|\bс|\bмежду|(?<![{AR}])(?:من|بين)|\bzwischen|\bvon|\bentre(?:\s+las?)?|\bde(?:\s+las?)?|\bdesde(?:\s+las?)?")
_TO = (r"to|and|until|till|-|–|עד|ל-?|до|и|إلى|الى|حتى|و|und|bis|et|à"
       r"|y(?:\s+las?)?|a(?:\s+las?)?|hasta(?:\s+las?)?")
RANGE = re.compile(  # bare hours need a range phrase: "between 2 to 4", "from 9 to 5", "בין 2 ל-4", "с 9 до 18"
    rf"(?:{_FROM})\s*{_T}\s*(?:{_TO})\s*{_T}"
    rf"(?![\d:])(?!\s*(?:sec|min|hour|hr|day|דק|שני|שעות|ימים))", re.I)
BARE = re.compile(r"\s*(\d{1,2})\s*")
H24 = re.compile(r"\d\s*(?:h|uhr)\b|\dh\d", re.I)


def _bare(text: str) -> str:
    t = text.strip().strip("`'\"").strip()
    return re.sub(r"^the\s+|(?:\s+|-)(?:tool|agent(?:en)?)$", "", t, flags=re.I).strip("`'\"")


GERUND: dict[str, str] = dict(_LEX["GERUND"])
DETERMINER: set[str] = set(_LEX["DETERMINER"])
# "external (non-allowlisted) APIs", "external third-party API": the engine's external_api(s) tool
EXTERNAL_API = re.compile(r"\b(?:external\s*(?:\([^()]{0,40}\)\s*)?(?:[\w-]+\s+)?|non-allowlisted\s+)ap(is?)\b", re.I)


def external_api(text: str) -> str | None:
    """'external (non-allowlisted) APIs' -> 'external_apis' (plural kept, as tool_name gives for 'external APIs')."""
    m = EXTERNAL_API.search(text)
    return None if not m else "external_apis" if m[1].lower() == "is" else "external_api"


LOCAL_TOOLS = [(re.compile(p, re.I), name) for p, name in _LEX["LOCAL_TOOLS"]]


ESCALATE = re.compile("|".join(_LEX["ESCALATE_ALTS"]), re.I)
HANDOFF = re.compile(ESCALATE.pattern + "|" + "|".join(_LEX["HANDOFF_EXTRA_ALTS"]), re.I)
NOT_BEFORE = re.compile(
    r"(?:\b(?:not|never|no|don't|dont)|(?<![א-ת])(?:לא|אל)|\bне|\bnicht|\bne|\bpas|(?<!\w)لا)\W+$",
    re.I,
)
TOOL_ID = re.compile(r"`[^`]*`|\b\w*_\w*\b")  # tool names are not cue words ("approve_loan", "`escalate_ticket`")

COND = re.compile(
    r"\b(?:if|whenever|when|si|если|когда|wenn|sobald|cuando|siempre\s+que|cada\s+vez\s+que|lorsque|quand)\b"
    rf"|(?<![{HE}])(?:אם|כאשר|כש)|(?<![{AR}])(?:إذا|اذا|عندما|كلما)",
    re.I,
)
ALWAYS = re.compile(r"\b(?:always|siempre|immer|toujours|всегда)\b|תמיד|دائمً?ا|دايمً?ا", re.I)
NARROW = re.compile(
    r"\b(?:only|before|prior\s+to|vor|bevor|avant|antes|перед|до\s+того|erst|nur|solo|sólo|únicamente"
    r"|que\s+si|только|seulement|uniquement)\b|ne\s+peut\s+\S+\s+\S+\s+que"
    rf"|(?<![{HE}])(?:רק|לפני)|(?<![{AR}])(?:فقط|قبل)|إلا",
    re.I,
)


def lexical_verdict(text: str) -> str:
    """deny or escalate from words alone, the same way in all 7 languages (rule_based uses this)."""
    text = TOOL_ID.sub(lambda m: " " * len(m[0]), text)
    if any(not NOT_BEFORE.search(text[:m.start()]) for m in ESCALATE.finditer(text)):
        return "escalate"  # an explicit escalation word that is not negated
    if HANDOFF.search(text) and not DENY.search(text) and not NARROW.search(text) and (COND.search(text) or ALWAYS.search(text)):
        return "escalate"  # "if agent X calls Y, human approval is needed"; "Y always to a human"
    return "deny"


def verdict(text: str, label: str | None) -> str:
    """Same deny/escalate meaning in all 7 languages, whatever the model said.

    An explicit prohibition with no hand-off word is deny (the stricter verdict); an explicit, non-negated
    escalation word is escalate. Both cues hold with 100% precision on every synthetic and pack label set.
    """
    label = label or "deny"
    text = TOOL_ID.sub(lambda m: " " * len(m[0]), text)
    if label == "escalate" and DENY.search(text) and not HANDOFF.search(text):
        return "deny"
    if label == "deny" and any(not NOT_BEFORE.search(text[:m.start()]) for m in ESCALATE.finditer(text)):
        return "escalate"
    return label
DENY = re.compile("|".join(_LEX["DENY_ALTS"]), re.I)


def canon(text: str) -> str:
    """NFKC, without format characters (zero-width, BiDi): how identifiers from the agent are compared."""
    return "".join(c for c in unicodedata.normalize("NFKC", text) if unicodedata.category(c) != "Cf")


_SLASH_TOOL_ID = re.compile(r"[A-Za-z][A-Za-z0-9_.-]*/[A-Za-z0-9_.-]+")


def tool_name(text: str) -> str:
    """'the `send mail` tool' -> 'send_mail'; 'Uploading any files' -> 'upload_files'; 'my.custom/tool' kept intact.
    canon() + casefold: fullwidth 'ＳＥＮＤ_ｍａｉｌ' and a zero-width-split 'send_mail' are 'send_mail'."""
    text = canon(text)
    if not HE_CHAR.search(text):  # RU/AR/DE/FR/ES phrases only; Hebrew is kept as written
        if name := next((n for p, n in LOCAL_TOOLS if p.search(text)), None):
            return name
    bare = _bare(text)
    if EXTERNAL_API.fullmatch(bare):
        return external_api(text)
    if _SLASH_TOOL_ID.fullmatch(bare) and ".." not in bare:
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


HALF = re.compile(rf"\s*\band a half\b|(?<![{HE}])וחצי(?![{HE}])")


_BARE_PLURAL_UNIT = re.compile("^(?:" + "|".join(_LEX["BARE_PLURAL_UNIT_ALTS"]) + ")$", re.I)
NEGATIVE_DUR_RE = re.compile(
    r"(?:^|(?<=[\s(]))[-−]\s*\d+(?:\.\d+)?\s*(?:" + "|".join(_LEX["NEG_DUR_UNITS"]) + ")", re.I
)


def has_negative_duration(text: str) -> str | None:
    """Return matched negative-signed duration (e.g. '-5 minutes', '-30s'), else None."""
    m = NEGATIVE_DUR_RE.search((text or "").translate(DIGITS))
    return m.group(0).strip() if m else None


def duration_s(text: str, *, require_explicit: bool = False) -> int | None:
    """'5 minutes' -> 300, 'בחמש הדקות' -> 300, 'half an hour' -> 1800, 'שעתיים' -> 7200, 'דקה' -> 60,
    'two and a half hours' -> 9000, 'שעה וחצי' -> 5400. None for no unit or a zero/negative length."""
    t = text.lower().translate(DIGITS)
    if has_negative_duration(t):
        return None
    if require_explicit:
        t = re.sub(r"\boff[- ]hours\b", " ", BUSINESS.sub(" ", t), flags=re.I)
    t, half = HALF.subn("", t)  # before SPECIAL: "a half hours" must not read as "half hour"
    if (s := next((s for pat, s in SPECIAL if pat.search(t)), None)) is not None:
        return s
    m = UNIT.search(t)
    if not m:
        cm = next((c for c in _COMPACT_DUR.finditer(t) if not _CURR_BEFORE_RE.search(t[:c.start()])), None)
        if not cm or float(cm.group("cn")) <= 0:
            return None
        return int((float(cm.group("cn")) + 0.5 * bool(half)) * UNIT_S[cm.group("cu").lower()])
    n, found_num = 0.0, False
    words = re.findall(rf"[\w.]+", t[:m.start()])
    has_adj = bool(words and words[-1] in UNIT_ADJ)
    if has_adj:  # "les 5 dernières minutes"
        words.pop()
    for w in reversed(words):
        v = _num(w)
        if v is None:
            break
        n, found_num = n + v, True
    if require_explicit and not found_num and not has_adj and _BARE_PLURAL_UNIT.match(m.group(0).lstrip("בלוהوبل")):
        return None
    if found_num and n <= 0:  # "0 minutes" is no window at all
        return None
    unit = next(k for k, v in m.groupdict().items() if v)[-1]
    return int(((n if found_num else 1) + 0.5 * bool(half)) * UNIT_S[unit])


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


_END_PUNCT = re.compile(r"([ap]\.m\.)[.,;:!?]*$|[.,;:!?]+$", re.I)


def _window(text: str, start: str | None, end: str | None) -> tuple[str, str] | None:
    """Raw time strings of the window: given spans, else a range phrase, else two explicit times."""
    if start and end:
        s, e = (_END_PUNCT.sub(lambda m: m.group(1) or "", x.strip()) for x in (start, end))
        if s and e:
            return s, e
    text = text.translate(DIGITS)
    if m := RANGE.search(text):
        return m[1], m[2]
    found = TIMES.findall(text)
    return (found[0], found[1]) if len(found) >= 2 else None


def _no_ampm(raw: str) -> bool:
    """A bare hour 1-12 ('2') could be 02:00 or 14:00. '14', '0', '2:30', '2pm' are not ambiguous."""
    m = BARE.fullmatch(raw)
    return bool(m) and 1 <= int(m[1]) <= 12


def _guessed(raw: tuple[str, str]) -> bool:
    """AM/PM is a guess unless the other end is clearly 24-hour ('between 9 and 17')."""
    clear24 = any((m := BARE.fullmatch(r)) and (int(m[1]) == 0 or int(m[1]) >= 13) for r in raw)
    clear24 = clear24 or any(H24.search(r) for r in raw)  # '9h', '17 Uhr': always a 24-hour clock
    return (_no_ampm(raw[0]) or _no_ampm(raw[1])) and not clear24


def _readings(raw: tuple[str, str]) -> list[tuple[str, str]]:
    """Possible (start, end) for a written window, most likely first: '2 to 4' -> 02-04, 14-16; '9 to 5' -> 09-17."""
    am = (clock(raw[0]), clock(raw[1]))
    pm = tuple(clock(r + " pm") if _no_ampm(r) else clock(r) for r in raw)
    out = [w for w in (am, pm) if w[0] < w[1]] or [(am[0], pm[1])]
    return list(dict.fromkeys(out))


_BLOCKED_BUSINESS = re.compile(_LEX["NORM_PATTERNS"]["BLOCKED_BUSINESS"], re.I)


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
_IANA_CAND = re.compile(
    r"(?<![A-Za-z0-9_./-])([A-Za-z][A-Za-z_+-]*/[A-Za-z0-9_+-]+(?:/[A-Za-z0-9_+-]+)?)(?![A-Za-z0-9_/-]|\.[A-Za-z0-9])"
)
_IANA_FAKE = re.compile(
    r"(?<![A-Za-z0-9_./-])([A-Z][a-z]+/[A-Z][A-Za-z0-9_+-]+(?:/[A-Z][A-Za-z0-9_+-]+)?)(?![A-Za-z0-9_/-]|\.[A-Za-z0-9])"
)
_TZ_ABBREV_RE = re.compile(r"\b(" + "|".join(sorted(TZ_ABBREV, key=len, reverse=True)) + r")\b")
_TZ_Z_RE = re.compile(r"\b\d{1,2}:\d{2}Z\b")
_TZ_LOWER_UTC = re.compile(r"\b\d{1,2}(?::\d{2}|\s*[ap]\.?m\.?)\s+(utc|gmt)\b", re.I)
_TZ_AFTER_TIME = re.compile(
    r"(?:\b\d{1,2}:\d{2}\b|\b\d{1,2}(?::\d{2})?\s*(?:am|pm|a\.m\.|p\.m\.)\b"
    r"|\b(?:business|working|office|work)\s+hours\b)\s*(?:\(\s*|(?:in\s+)?)([A-Z]{2,5})\b"
)
_TZ_EXPLICIT_KW = re.compile(r"\b(?:time\s*zone|tz)\s*(?:[:=]|is\s+)?\s*([A-Z]{2,5}|[A-Z][a-z]+/[A-Z][A-Za-z0-9_+-]+)\b")
_NON_TZ_CAPS = frozenset(_LEX["NON_TZ_CAPS"])


@cache
def _iana_map() -> dict[str, str]:
    return {z.lower(): z for z in available_timezones()}


def parse_timezone(text: str) -> tuple[str | None, str | None]:
    """Return (valid_iana_tz, unknown_tz_token) from explicit timezone cues in text."""
    t, iana = text or "", _iana_map()
    if z := next((iana[m.group(1).lower()] for m in _IANA_CAND.finditer(t) if m.group(1).lower() in iana), None):
        return z, None
    if m := _TZ_ABBREV_RE.search(t):
        return TZ_ABBREV[m.group(1)], None
    if _TZ_Z_RE.search(t) or (m := _TZ_LOWER_UTC.search(t)):
        return TZ_ABBREV[m.group(1).upper()] if m else "UTC", None
    if fake := next((m.group(1) for m in _IANA_FAKE.finditer(t) if m.group(1).lower() not in iana), None):
        return None, fake
    for tok in (m.group(1) for pat in (_TZ_AFTER_TIME, _TZ_EXPLICIT_KW) for m in pat.finditer(t)):
        if tok in TZ_ABBREV:
            return TZ_ABBREV[tok], None
        if tok.lower() in iana:
            return iana[tok.lower()], None
        if tok not in _NON_TZ_CAPS:
            return None, tok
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
_BUDGET_WINS = tuple((w, re.compile("|".join(alts), re.I)) for w, alts in _LEX["BUDGET_WINS"])
_HAS_BUDGET_WINDOW = re.compile("|".join(p.pattern for _, p in _BUDGET_WINS), re.I)
_EXPLICIT_CMP_RE = re.compile(r"^(?:<=|≤|must\s+not\s+exceed|not\s+exceed|exceed|cap(?:ped|ping|s)?\b)", re.I)
_CALL_UNIT_AFTER = re.compile(r"^\s*(?:calls?|times?|emails?|messages?|uploads?|requests?|קריאות|מיילים)\b", re.I)
_AMT_OP = re.compile(_LEX["NORM_PATTERNS"]["AMT_OP"], re.I)
_NEG_MORE_THAN_AMT = re.compile(_LEX["NORM_PATTERNS"]["NEG_MORE_THAN_AMT"], re.I)
_CALLS_PAT = re.compile(_LEX["NORM_PATTERNS"]["CALLS_PAT"], re.I)
_HE_UPTO_CALLS = re.compile(r"עד\s+(?P<n>\d+)\s+(?:מיילים|אימיילים|הודעות|קריאות|פעולות|העלאות|העברות)", re.I)
_PER_CALL_GATE = re.compile(_LEX["NORM_PATTERNS"]["PER_CALL_GATE"], re.I)
_CALL_CTX_RE = re.compile(r"\b(?:calls?|emails?|messages?|uploads?|transfers?|requests?|times?)\b|מיילים|קריאות|פעולות", re.I)


def _parse_float(raw: str) -> float | None:
    try:
        return v if (v := float(raw.replace(",", ""))) > 0 else None
    except ValueError:
        return None


def parse_budget(text: str) -> dict | None:
    """Parse cumulative call-count or amount budgets (EN/HE/DE/FR/ES/RU/AR). Returns None for per-call thresholds."""
    t = (text or "").translate(DIGITS)
    has_win = bool(_HAS_BUDGET_WINDOW.search(t))
    if not has_win and _PER_CALL_GATE.search(t):
        return None
    window = next((w for w, p in _BUDGET_WINS if p.search(t)), "session")
    for pat, is_amt_op in ((_AMT_OP, True), (_NEG_MORE_THAN_AMT, False)):
        for m in pat.finditer(t):
            curr = _CURR_MAP.get((m.group("cpre") or m.group("csuf") or "").lower())
            if (val := _parse_float(m.group("val"))) is None:
                continue
            is_call = bool(_CALL_UNIT_AFTER.match(t[m.end():m.end() + 25]))
            if curr is not None or (is_amt_op and not is_call and _EXPLICIT_CMP_RE.match(m.group(0))):
                return {"max_amount": val, "currency": curr, "window": window}
            if not is_amt_op and is_call:
                return {"max_calls": int(val), "window": window}
    if (mc := _CALLS_PAT.search(t) or (_HE_UPTO_CALLS.search(t) if has_win else None)) and (n := int(mc.group("n"))) > 0:
        if has_win or _CALL_CTX_RE.search(t):
            return {"max_calls": n, "window": window}
    return None
