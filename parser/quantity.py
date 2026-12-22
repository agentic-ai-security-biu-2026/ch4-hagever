"""One grammar for the quantities in a law, in all seven languages: money, call counts, durations and periods.

Every number becomes a typed Quantity. A number that can be read in two ways, such as "5,000 EUR" in a German
law, gets value None ("not understood"). Callers must then ask; nothing here guesses.
"""
from dataclasses import dataclass, replace
import re

from parser.lang_router import TOOL_ID, detect_lang
from parser.lexicon import LEXICON, alternatives
from parser.schema import MAX_WITHIN_S

_WORDS, _TABLES = LEXICON["quantity_words"], LEXICON["quantity_tables"]
_I = re.IGNORECASE
DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "0123456789" * 2)  # Arabic-Indic and Persian digits
CURRENCIES: dict[str, str] = dict(LEXICON["currencies"])
WINDOWS = ("session", "day", "hour")  # the periods a Budget can enforce
COMPACT_S = {"s": 1, "m": 60, "h": 3600, "d": 86400}
DECIMAL_POINT = ("en", "he", "mixed", "ar")  # in the other languages the decimal mark is a comma

WORD_VALUE: dict[str, float] = {**LEXICON["number_words"], **_TABLES["NUMBER_WORDS"]}
MAGNITUDE = {word: float(value) for value, words in _TABLES["MAGNITUDE"].items() for word in words}
HUNDRED = frozenset(_WORDS["HUNDRED"])
ARTICLES, JOINERS = frozenset(_WORDS["ARTICLES"]), frozenset(_WORDS["NUMBER_JOINERS"])


def _words(alternatives, *, before: str = r"(?<![^\W\d])", after: str = r"(?!\w)") -> str:
    return before + "(?:" + "|".join(alternatives) + ")" + after


_GAP = r"\s{0,80}"  # bounded, so a long run of blanks stays linear; a hidden tool name fits in it
_UNIT_GAP = re.compile(rf"{_GAP}-?{_GAP}")
_PREFIX = r"(?:[ובלהכמש]{1,2}(?=[א-ת])|[وبل]?ال(?=[؀-ۿ]))?"  # Hebrew and Arabic one-letter words join the noun
_UNIT = re.compile("|".join(
    rf"(?P<u{seconds}>{_words(words, before=r'(?<![^\W\d])' + _PREFIX)})"
    for seconds, words in _TABLES["UNITS"].items()), _I)
_ORDINAL_SECOND = re.compile(LEXICON["quantity_patterns"]["UNIT_NOT_AFTER_SECOND"], _I)
_PLURAL_ALONE = re.compile(_words(LEXICON["plural_units"], before="^" + _PREFIX), _I)
_PHRASES = [(re.compile(rf"(?:{pattern})(?!\w)", _I), seconds) for pattern, seconds in LEXICON["fixed_durations"]]
_AND_A_HALF = re.compile(_GAP + r"(?:" + LEXICON["text_patterns"]["HALF"] + ")", _I)
_ADJECTIVE = re.compile(_GAP + _words(LEXICON["unit_adjectives"]), _I)
_CALLS = re.compile(_GAP + _words(_WORDS["CALLS"]), _I)
_CURRENCY = "|".join(re.escape(word) for word in sorted(CURRENCIES, key=len, reverse=True))
_CURRENCY_BEFORE = re.compile(rf"(?<!\w)({_CURRENCY})\s*$", _I)
_CURRENCY_AFTER = re.compile(rf"{_GAP}({_CURRENCY})(?!\w)", _I)
_UNKNOWN_CURRENCY = re.compile(_GAP + r"[A-Z]{3}(?!\w)")
_TIMES_WORD = re.compile(_words(_WORDS["TIMES_PATTERNS"]), _I)
_SIGN = r"(?:(?:^|(?<=[\s(])|(?<=[-−]))[-−]\s*|(?:" + "|".join(_WORDS["MINUS"]) + r")\s+)?"
_NUMERAL = re.compile(
    rf"(?P<sign>{_SIGN})(?<![\w.,:/@])"
    r"(?P<digits>\d{1,3}(?P<sep>[ \u00a0\u202f\u2009,.'])\d{3}(?:(?P=sep)\d{3})*(?:[.,]\d+)?"
    r"|\d+(?:[.,]\d+)?)(?P<suffix>k|mn|bn|[mhsd])?"
    rf"(?:(?![\w%]|[.,:]\d)|(?=(?:{_CURRENCY})(?!\w)))", _I)
_COMPACT_CHAIN = re.compile(r"(?<![\w.,$€£₪])(?:\d+(?:\.\d+)?[hms]){2,3}(?!\w)", _I)
_WORD = re.compile(r"[^\W\d_]+")
_WORD_GAP = re.compile(r"\s+|\s*-\s*")
_MAGNITUDE_AFTER = re.compile(_GAP + _words(map(re.escape, MAGNITUDE)) + r"\.?", _I)
_DURATION_JOIN = re.compile(r"\s*(?:,\s*)?(?:(?:and|&|и|und|et|y)\s|ו-?|و)?\s*", _I)
_SUBSECOND = re.compile(
    r"half\s+(?:a\s+)?second|חצי\s+שני[הי]"
    r"|(?<![\d.])\d+(?:\.\d+)?\s{0,3}(?:ms|msec|milliseconds?|µs|microseconds?)\b", _I)
_EACH = rf"(?:{_words(_WORDS['EACH'])}\s+|/\s?|(?<![א-ת])(?:{'|'.join(_WORDS['EACH_PREFIX'])}))"
_EACH_WEAK = rf"(?:{_words(_WORDS['EACH_WEAK'])}\s+|(?<![א-ת])(?:{'|'.join(_WORDS['EACH_PREFIX_WEAK'])}))"
_PERIOD_NOUN = "|".join(rf"(?P<{name}>{'|'.join(nouns)})" for name, nouns in _TABLES["PERIOD_NOUNS"].items())
_PERIOD = re.compile(rf"{_EACH}(?:{_PERIOD_NOUN})(?!\w)", _I)
_PERIOD_AFTER_COUNT = re.compile(rf"{_EACH_WEAK}(?:{_PERIOD_NOUN})(?!\w)", _I)  # "3 times a day", not "within a day"
_PERIOD_ADVERB = re.compile("|".join(
    rf"(?P<{name}>{_words(words)})" for name, words in _TABLES["PERIOD_ADVERBS"].items()), _I)
_COMMA_DECIMAL = re.compile(_words(_WORDS["COMMA_DECIMAL_WORDS"]), _I)
_CAP_BEFORE = re.compile(rf"{_words(_WORDS['CAP'], after='')}(?:\s+only)?\s*$", _I)
_OVER_BEFORE = re.compile(rf"{_words(_WORDS['OVER'], after='')}\s*$", _I)
_FORBIDS = re.compile("|".join([*LEXICON["deny_words"], _words(_WORDS["NOT_MORE"]), r"n't\b"]), _I)
_PER_OTHER = re.compile(rf"{_words(_WORDS['PER_OTHER'])}\s[^\W\d]\w*", _I)
_AND_LIMIT = re.compile(r"\s*(?:,\s*)?(?:(?:and|or|&|und|oder|et|ou|y|o|и|или|و|أو|ו-?)\s*)?", _I)
_NOT_QUANTITY = [TOOL_ID, re.compile(r"https?://\S+"), re.compile(LEXICON["text_patterns"]["RANGE"], _I),
                 re.compile(LEXICON["text_patterns"]["TIMES"], _I), re.compile(alternatives("business_hours"), _I),
                 re.compile(r"\boff[- ]hours\b", _I)]


@dataclass(frozen=True)
class Quantity:
    """kind: money, calls, duration, period or number. value None means the text was not understood."""
    kind: str
    value: float | None
    start: int
    end: int
    text: str
    unit: str | None = None  # the currency, or the name of the period
    exact: bool = True  # False for "an hour" and other mentions without a written number


def _blank(match: re.Match[str]) -> str:
    return " " * len(match[0])


def _masked(text: str) -> str:
    """The text with Western digits, and with identifiers, URLs and clock times blanked out. Offsets stay the same."""
    out = text.translate(DIGITS)
    for pattern in _NOT_QUANTITY:
        out = pattern.sub(_blank, out)
    return out


def _numeral_value(digits: str, sep: str | None, lang: str) -> float | None:
    """'5 000', '5,000' and '5.000' by the habits of the language; None when both readings are possible."""
    if sep is None:
        return float(digits.replace(",", "."))
    whole, decimals = re.fullmatch(rf"(\d+(?:{re.escape(sep)}\d{{3}})+)(?:[.,](\d+))?", digits).groups()
    decimal_mark = "." if lang in DECIMAL_POINT else ","
    if whole.count(sep) == 1 and sep == decimal_mark:
        return None
    return float(whole.replace(sep, "") + "." + (decimals or "0"))


def _word_value(word: str) -> float | None:
    """Value of a number word. Hebrew and Arabic may carry one or two prefix letters."""
    low = word.lower()
    for cut in range(3 if low[0] in "בלוהמשכو" else 1):
        if low[cut:] in WORD_VALUE:
            return WORD_VALUE[low[cut:]]
    return None


def _continues(run: list[tuple[re.Match[str], str]], value: float) -> bool:
    """'twenty' + 'five' and 'خمس' + 'عشرة' (five + ten) are one number; 'three' + 'five' are two."""
    last = next((word for _, word in reversed(run) if word not in JOINERS), None)
    if last is None or last in HUNDRED or last in MAGNITUDE:
        return True
    before = _word_value(last) or 0
    return (before >= 20 and value < 10) or (0 < before < 10 and value == 10)


def _spelled(run: list[tuple[re.Match[str], str]], text: str) -> Quantity:
    total = current = 0.0
    for _, word in run:
        if word in HUNDRED:
            current = (current or 1.0) * 100
        elif word in MAGNITUDE:
            total, current = total + (current or 1.0) * MAGNITUDE[word], 0.0
        elif word not in JOINERS:
            current += _word_value(word)
    start, end = run[0][0].start(), run[-1][0].end()
    exact = len(run) > 1 or run[0][1] not in ARTICLES
    return Quantity("number", total + current, start, end, text[start:end], exact=exact)


def _spelled_numbers(text: str) -> list[Quantity]:
    """'twenty five', 'two hundred and fifty thousand', 'עשרים וחמש'. A lone article counts, but is not exact."""
    runs: list[list[tuple[re.Match[str], str]]] = [[]]
    for match in _WORD.finditer(text):
        word, run = match[0].lower(), runs[-1]
        if run and not _WORD_GAP.fullmatch(text, run[-1][0].end(), match.start()):
            run = []
            runs.append(run)
        value = _word_value(word)
        if word in HUNDRED or (run and (word in MAGNITUDE or word in JOINERS)):
            run.append((match, word))
        elif value is not None:
            if run and not _continues(run, value):
                run = []
                runs.append(run)
            run.append((match, word))
        elif run:
            runs.append([])
    for run in runs:
        while run and run[-1][1] in JOINERS:
            run.pop()
    return [_spelled(run, text) for run in runs if run]


def _numbers(text: str, lang: str) -> list[tuple[Quantity, str]]:
    """Every number with its compact suffix ('5k', '30s'), in text order."""
    out = []
    for m in _NUMERAL.finditer(text):
        value, end, suffix = _numeral_value(m["digits"], m["sep"], lang), m.end(), (m["suffix"] or "").lower()
        magnitude = None if suffix else _MAGNITUDE_AFTER.match(text, end)
        if suffix in MAGNITUDE:
            factor, suffix = MAGNITUDE[suffix], ""
        else:
            factor = MAGNITUDE[magnitude[0].strip().rstrip(".").lower()] if magnitude else 1.0
        end = magnitude.end() if magnitude else end
        value = None if value is None else value * factor * (-1 if m["sign"] else 1)
        out.append((Quantity("number", value, m.start(), end, text[m.start():end]), suffix))
    taken = [(q.start, q.end) for q, _ in out]
    spelled = [q for q in _spelled_numbers(text) if not any(q.start < e and s < q.end for s, e in taken)]
    return sorted([*out, *((q, "") for q in spelled)], key=_number_start)


def _number_start(item: tuple[Quantity, str]) -> int:
    return item[0].start


def _start(quantity: Quantity) -> int:
    return quantity.start


def _typed(q: Quantity, suffix: str, text: str) -> Quantity:
    """Give a number its kind from the currency, unit or call noun next to it."""
    before, after = _CURRENCY_BEFORE.search(text[:q.start], max(0, q.start - 12)), _CURRENCY_AFTER.match(text, q.end)
    money = before or after
    if money and suffix in ("", "m"):
        start, end = (before.start() if before else q.start), (after.end() if after else q.end)
        value = q.value * 1e6 if suffix and q.value is not None else q.value
        return replace(q, kind="money", value=value, start=start, end=end, text=text[start:end],
                       unit=CURRENCIES[money[1].lower()])
    if suffix:
        value = None if q.value is None else q.value * COMPACT_S[suffix]
        return replace(q, kind="duration", value=value)
    half = _AND_A_HALF.match(text, q.end)
    if half and q.value is not None:
        q = replace(q, value=q.value + 0.5, end=half.end(), text=text[q.start:half.end()])
    adjective = _ADJECTIVE.match(text, q.end)
    gap = _UNIT_GAP.match(text, adjective.end() if adjective else q.end)
    unit = _UNIT.match(text, gap.end())
    if unit and not _ORDINAL_SECOND.match(text, unit.start()):
        value = None if q.value is None else q.value * int(unit.lastgroup[1:])
        return replace(q, kind="duration", value=value, end=unit.end(), text=text[q.start:unit.end()], exact=q.exact)
    calls = _CALLS.match(text, q.end)
    if calls:
        return replace(q, kind="calls", end=calls.end(), text=text[q.start:calls.end()])
    if _UNKNOWN_CURRENCY.match(text, q.end) and q.exact:
        return replace(q, kind="money", value=None)
    return q


def _phrase_durations(text: str) -> list[Quantity]:
    """Fixed phrases ('half an hour', 'שעתיים') and chains ('1h30m')."""
    out = [Quantity("duration", float(seconds), m.start(), m.end(), m[0]) for pattern, seconds in _PHRASES
           for m in pattern.finditer(text)]
    for m in _COMPACT_CHAIN.finditer(text):
        parts = re.findall(r"(\d+(?:\.\d+)?)([hms])", m[0], _I)
        seconds = sum(float(n) * COMPACT_S[u.lower()] for n, u in parts)
        out.append(Quantity("duration", seconds, m.start(), m.end(), m[0]))
    return out


def _join_durations(items: list[Quantity], text: str) -> list[Quantity]:
    """'1 hour and 30 minutes' is one duration, and so is 'an hour and a half'."""
    out: list[Quantity] = []
    for q in items:
        half = _AND_A_HALF.match(text, q.end) if q.kind == "duration" else None
        unit = _UNIT.search(q.text) if half else None
        if unit and q.value is not None:
            q = replace(q, value=q.value + int(unit.lastgroup[1:]) / 2, end=half.end(), text=text[q.start:half.end()])
        last = out[-1] if out else None
        both = last is not None and last.kind == q.kind == "duration" and None not in (last.value, q.value)
        if both and q.exact and q.value > 0 and _DURATION_JOIN.fullmatch(text, last.end, q.start):
            out[-1] = replace(last, value=last.value + q.value, end=q.end, text=text[last.start:q.end])
        else:
            out.append(q)
    return out


def _periods(text: str, counts: list[Quantity]) -> list[Quantity]:
    """'per day', 'daily', and 'a day' when a count or an amount comes before it."""
    first = min((q.end for q in counts if q.kind != "duration"), default=len(text))
    matches = [*_PERIOD.finditer(text), *_PERIOD_ADVERB.finditer(text), *_PERIOD_AFTER_COUNT.finditer(text, first)]
    return [Quantity("period", None, m.start(), m.end(), m[0], unit=m.lastgroup) for m in matches]


def _bare_units(masked: str) -> list[Quantity]:
    """Units up to an hour that may stand without a number: "within the hour" is one hour, "minutes" has no value."""
    found = []
    for m in _UNIT.finditer(masked):
        seconds = int(m.lastgroup[1:])
        if seconds <= 3600 and not _ORDINAL_SECOND.match(masked, m.start()):
            value = None if _PLURAL_ALONE.match(m[0]) else float(seconds)
            found.append(Quantity("duration", value, m.start(), m.end(), m[0], exact=False))
    return found


def quantities(text: str) -> list[Quantity]:
    """Every quantity in the text, in order. Offsets refer to the text as given."""
    masked, lang = _masked(text or ""), detect_lang(text or "")
    lang = "de" if lang == "en" and _COMMA_DECIMAL.search(masked) else lang  # too short to detect: "auf 5.000 EUR"
    found = _phrase_durations(masked)

    def add(item: Quantity) -> None:
        if not any(item.start < q.end and q.start < item.end for q in found):
            found.append(item)

    for m in _TIMES_WORD.finditer(masked):
        add(Quantity("calls", float(_TABLES["TIMES"][m[0].lower()]), m.start(), m.end(), m[0]))
    for number, suffix in _numbers(masked, lang):
        typed = _typed(number, suffix, masked)
        if typed.exact or typed.kind == "duration":
            add(typed)
    for unit in _bare_units(masked):
        add(unit)
    found = _join_durations(sorted(found, key=_start), masked)
    periods = _periods(masked, [q for q in found if q.exact])
    kept = [q for q in found if q.kind != "duration" or not any(q.start < p.end and p.start < q.end for p in periods)]
    return sorted([*kept, *periods], key=_start)


# --- Durations ---

def _durations(text: str) -> list[Quantity]:
    return [q for q in quantities(text) if q.kind == "duration" and q.value is not None]


def duration(text: str) -> tuple[int | None, str | None]:
    """(seconds, the words) of the first duration, or (None, None) when there is none that a rule can hold."""
    found = _durations(text)
    if any(q.value < 1 for q in found) or _SUBSECOND.search(text or "") or not found:
        return None, None
    first = found[0]
    return (int(first.value), first.text) if first.value <= MAX_WITHIN_S else (None, None)


def duration_s(text: str) -> int | None:
    """'5 minutes' -> 300, '1 hour 30 minutes' -> 5400, 'полтора часа' -> 5400, 'שעה וחצי' -> 5400."""
    return duration(text)[0]


def bad_duration(text: str) -> tuple[str, str] | None:
    """A length no rule can hold, as (kind, the words): negative, zero, sub-second or excessive (over a year)."""
    for q in _durations(text):
        for kind, bad in (("negative", q.value < 0), ("zero", q.value == 0 and not q.text.startswith("00")),
                          ("sub-second", 0 < q.value < 1), ("excessive", q.value > MAX_WITHIN_S)):
            if bad:
                return kind, q.text.strip()
    phrase = _SUBSECOND.search((text or "").translate(DIGITS))
    return ("sub-second", phrase[0]) if phrase else None


# --- Budgets ---

def _is_cap(text: str, q: Quantity, previous: Quantity | None, previous_is_cap: bool) -> bool:
    """'at most N', 'never more than N', 'block X above N'. 'and M' after a cap is a cap too."""
    before = text[max(0, q.start - 90):q.start]
    if _CAP_BEFORE.search(before):
        return True
    if _OVER_BEFORE.search(before):
        return bool(_FORBIDS.search(text, 0, q.start))
    return previous_is_cap and bool(_AND_LIMIT.fullmatch(text, previous.end, q.start))


def with_comparison(text: str, q: Quantity) -> str:
    """The quantity with the comparison before it: "over 10000"."""
    match = _OVER_BEFORE.search(text, max(0, q.start - 40), q.start)
    return " ".join(text[match.start() if match else q.start:q.end].split())


def _window_of(items: list[Quantity], index: int) -> Quantity | None:
    """The period after this limit, else the one after a later limit, else any period in the law ('daily limit')."""
    later = [q for q in items[index + 1:] if q.kind == "period"]
    return next(iter(later), None) or next((q for q in items if q.kind == "period"), None)


def _limit_question(q: Quantity, period: Quantity | None, group: re.Match[str] | None) -> str | None:
    """Why this limit cannot be a budget, as a question, or None when it can."""
    if q.value is None:
        key = "unread"
    elif group:
        key = "group"
    elif period is None:
        key = "no_period"
    elif period.unit not in WINDOWS:
        key = "period"
    elif q.kind == "number" and q.value >= 1000:
        key = "unit"
    else:
        return None
    return LEXICON["quantity_questions"]["QUESTIONS"][key].format(
        text=" ".join(q.text.split()), period=period and period.text.strip(), group=group and group[0])


def limits(text: str) -> tuple[list[dict], list[str]]:
    """(budgets, questions). An amount and a call count with the same period share one budget.

    A limit without a period, or with one the engine cannot count, is a question and never a guessed window.
    """
    masked, items = _masked(text or ""), quantities(text)
    budgets: list[dict] = []
    questions: list[str] = []
    previous, was_cap = None, False
    for index, q in enumerate(items):
        if q.kind == "period":
            previous = q
            continue
        was_cap = q.kind != "duration" and (q.value is None or q.value > 0) and _is_cap(masked, q, previous, was_cap)
        previous = q
        if not was_cap:
            continue
        following = next((n for n in items[index + 1:] if n.kind != "period"), None)
        periods = [(p.start, p.end) for p in items if p.kind == "period"]
        group = next((m for m in _PER_OTHER.finditer(masked, q.end, following.start if following else len(masked))
                      if not any(m.start() < end and start < m.end() for start, end in periods)), None)
        period = _window_of(items, index)
        question = _limit_question(q, period, group)
        if question:
            questions.append(question)
            continue
        fields = ({"max_amount": q.value, "currency": q.unit} if q.kind == "money" else {"max_calls": int(q.value)})
        key = next(iter(fields))
        same = next((b for b in budgets if b["window"] == period.unit and b.get(key, fields[key]) == fields[key]), None)
        if same:
            same.update(fields)
        else:
            budgets.append({**fields, "window": period.unit})
    return budgets, questions


def parse_budgets(text: str) -> list[dict]:
    return limits(text)[0]


def parse_budget(text: str) -> dict | None:
    return next(iter(parse_budgets(text)), None)
