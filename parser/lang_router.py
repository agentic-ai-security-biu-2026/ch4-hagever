"""Closed-world allowlist language gate and LoRA-pack router. Pure stdlib, deterministic, microseconds per law.

Supported set is strictly {en, he, ru, ar, de, fr, es} (+ mixed Hebrew/Latin). Step 1 enforces exact per-script
allowed alphabets; Step 2 enforces a Latin prose coverage floor plus distinctive unsupported-language signals.
"""
import re

from parser.lexicon import LEXICON as _LEX

SUPPORTED_PACKS, SUPPORTED_DISPLAY = ("ru", "ar", "de", "fr", "es"), "EN, HE, RU, AR, DE, FR, ES"
HEBREW, LATIN = re.compile(r"[א-ת]"), re.compile(r"[A-Za-z]")
CYRILLIC, ARABIC = re.compile(r"[\u0400-\u052f]"), re.compile(r"[\u0600-\u06ff]")
WORD = re.compile(r"[a-zà-öø-ÿœß]+(?:'[a-zà-öø-ÿ]+)?")
TOOL_ID = re.compile(r"`[^`]*`|\b\w*_\w*\b")
LETTERS = {"de": set("äöüß"), "fr": set("çœàèêëîïôûùâ"), "es": set("ñ¿¡")}
SHARED = {w: ("fr", "es") for w in ("la", "de", "en", "que", "entre", "si", "un", "le", "ni", "responsable", "partir")}
MIN_SCORE = 2

_LRP: dict[str, str] = _LEX["LR_PATTERNS"]


def compile_rx(prefix: str) -> dict[str, re.Pattern[str]]:
    """Compile pre-grouped case-sensitive and case-insensitive regex dicts of one part of the lexicon."""
    out = {k: re.compile(v) for k, v in _LEX.get(f"{prefix}_CS", {}).items()}
    out.update({k: re.compile(v, re.I) for k, v in _LEX.get(f"{prefix}_CI", {}).items()})
    return out


_LRX = compile_rx("LR_RX")
_INVISIBLE, _MIXED_WORD = _LRX["INVISIBLE"], _LRX["MIXED_WORD"]
_CONFUSABLE = str.maketrans(_LRP["CONFUSABLE_FROM"], _LRP["CONFUSABLE_TO"])
_LATIN_TO_CYR = str.maketrans(_LRP["LATIN_TO_CYR_FROM"], _LRP["LATIN_TO_CYR_TO"])
_ALLOWED_LATIN_EXTRA = frozenset(_LRP["ALLOWED_LATIN_EXTRA"])


def fold_mixed_word(word: str) -> str:
    """Fold Cyrillic/Greek/Latin homoglyphs toward the word's majority script."""
    is_cyr = len(CYRILLIC.findall(word)) > len(LATIN.findall(word))
    return word.translate(_LATIN_TO_CYR if is_cyr else _CONFUSABLE)


WORDS = {k: set(v) for k, v in _LEX["WORDS"].items()}
_CORE_EXTRA = {k: set(v) for k, v in _LEX["_CORE_EXTRA"].items()}
CORE_WORDS = {
    lang: WORDS[lang] | _CORE_EXTRA[lang] | {w for w, ls in SHARED.items() if lang in ls}
    for lang in ("en", "de", "fr", "es")
}
ALL_CORE_WORDS = frozenset().union(*CORE_WORDS.values())
_UNSUP_RAW = {k: " ".join(v) for k, v in _LEX["_UNSUP_RAW"].items()}
UNSUP_WORDS = {name: frozenset(words.split()) - ALL_CORE_WORDS for name, words in _UNSUP_RAW.items()}
_UNSUP_CYR = {k: frozenset(v) for k, v in _LEX["_UNSUP_CYR"].items()}
_RU_ANCHORS, _UNSUP_ARAB_PERSIAN = frozenset(_LEX["_RU_ANCHORS"]), frozenset(_LEX["_UNSUP_ARAB_PERSIAN"])
_PERSIAN_STRONG = _UNSUP_ARAB_PERSIAN - {"همه", "را"}


def detect_lang(text: str) -> str:
    """'en', 'he', 'mixed', 'ru', 'ar', 'de', 'fr' or 'es'."""
    text = text or ""
    if HEBREW.search(text):
        return "mixed" if LATIN.search(text) else "he"
    prose = TOOL_ID.sub(" ", text)
    n_lat = len(LATIN.findall(prose))
    n_cyr, n_arab = len(CYRILLIC.findall(prose)), len(ARABIC.findall(prose))
    if n_cyr >= 2 and n_cyr / (n_cyr + n_lat) >= 0.15:
        return "ru"
    if n_arab >= 2 and n_arab / (n_arab + n_lat) >= 0.15:
        return "ar"
    low = text.lower()
    score = {lang: 2 * sum(ch in letters for ch in set(low)) for lang, letters in LETTERS.items()}
    score["en"] = 0
    for w in WORD.findall(TOOL_ID.sub(" ", low.replace("’", "'"))):
        for lang, words in WORDS.items():
            score[lang] += w in words
        for lang in SHARED.get(w, ()):
            score[lang] += 1
    def _score_key(lang: str) -> tuple[int, int]:
        return (score[lang], -SUPPORTED_PACKS.index(lang))

    best = max(SUPPORTED_PACKS[2:], key=_score_key)
    return best if score[best] >= MIN_SCORE and score[best] > score["en"] else "en"


_DISALLOWED_SCRIPTS = [
    (label, [tuple(r) for r in ranges], frozenset(_LRP[ck]) if ck else frozenset())
    for label, ranges, ck in _LEX["LR_DISALLOWED_RANGES"]
]


def _script_profile(clean: str) -> tuple[str | None, int, int, int, int]:
    """Full-string script histogram: (disallowed_label, latin, heb, cyr, arab)."""
    flags, latin, heb, cyr, arab, other = set(), 0, 0, 0, 0, 0
    for ch in clean:
        if not ch.isalpha():
            continue
        o = ord(ch)
        if o < 128 or ch in _ALLOWED_LATIN_EXTRA:
            latin += 1
        elif 0x05D0 <= o <= 0x05EA:
            heb += 1
        elif 0x0410 <= o <= 0x044F or o in (0x0401, 0x0451):
            cyr += 1
        elif 0x0621 <= o <= 0x063A or 0x0640 <= o <= 0x064A or o == 0x0671:
            arab += 1
        else:
            label = next(
                (k for k, rs, cs in _DISALLOWED_SCRIPTS if ch in cs or any(lo <= o <= hi for lo, hi in rs)),
                None,
            )
            if label:
                flags.add(label)
            else:
                other += 1
    bad = next((k for k, _, _ in _DISALLOWED_SCRIPTS if k in flags), "unsupported script" if other >= 2 else None)
    return bad, latin, heb, cyr, arab


def _check_non_latin_unsup(clean: str, cyr: int, arab: int) -> str | None:
    low_c = clean.lower()
    if cyr >= arab:
        if _LRX["BG_HARD_SIGN"].search(low_c):
            return "non-Russian Cyrillic (Bulgarian)"
        cwords = _LRX["CYR_WORD"].findall(low_c)
        hits = {name: sum(w in vocab for w in cwords) for name, vocab in _UNSUP_CYR.items()}
        top = max(hits, key=hits.get)
        need_ru = len(cwords) <= 3 or not any(w in _RU_ANCHORS for w in cwords)
        return f"non-Russian Cyrillic ({top})" if hits[top] >= 2 or (hits[top] >= 1 and need_ru) else None
    awords = _LRX["ARAB_WORD"].findall(_LRX["ARAB_DIACRITIC"].sub("", low_c))
    phits = sum(w in _UNSUP_ARAB_PERSIAN for w in awords)
    return "Persian/Urdu" if phits >= 2 or (phits >= 1 and any(w in _PERSIAN_STRONG for w in awords)) else None


def _fold_match(m: re.Match[str]) -> str:
    return fold_mixed_word(m[0])


def _prose_words(clean: str) -> list[str]:
    """The Latin words of a law in lower case, without abbreviations in capitals."""
    return [t.lower() for t in _LRX["PROSE_TOKEN"].findall(clean.replace("’", "'"))
            if not (len(t) >= 2 and t.isupper() and t.lower() not in ALL_CORE_WORDS)]


def _check_latin_unsup(words: list[str], mostly_hebrew: bool) -> str | None:
    """The unsupported language of the Latin words: few words of a supported language and some of another one."""
    best_rate = max(sum(w in CORE_WORDS[lang] for w in words) for lang in CORE_WORDS) / len(words)
    unsup_hits = {name: sum(w in vocab for w in words) for name, vocab in UNSUP_WORDS.items()}
    top_unsup = max(unsup_hits, key=unsup_hits.get)
    hits, is_long = unsup_hits[top_unsup], len(words) >= 4
    if mostly_hebrew:
        return top_unsup if is_long and hits >= 2 and best_rate < 0.50 else None
    if is_long and best_rate < 0.25:
        return top_unsup if hits >= 1 else "unsupported Latin"
    if is_long:
        return top_unsup if hits >= 2 and best_rate < 0.85 else None
    return top_unsup if best_rate == 0.0 and (hits >= 2 or (len(words) == 3 and hits >= 1)) else None


def detect_unsupported_lang(text: str) -> str | None:
    """Closed-world allowlist language gate over {en, he, ru, ar, de, fr, es}."""
    stripped = _LRX["NON_PROSE"].sub(" ", _INVISIBLE.sub("", text or ""))
    clean = _MIXED_WORD.sub(_fold_match, stripped)
    if any(LATIN.search(tok) and CYRILLIC.search(tok) for tok in re.findall(r"[^\W_]+", clean)):
        return "mixed-script obfuscation"
    bad, latin, heb, cyr, arab = _script_profile(clean)
    if bad:
        return bad
    non_lat = heb + cyr + arab
    dom_non_lat = non_lat >= 4 and non_lat / (non_lat + latin) >= 0.15
    if dom_non_lat and heb == 0:
        return _check_non_latin_unsup(clean, cyr, arab)
    words = _prose_words(clean)
    return _check_latin_unsup(words, mostly_hebrew=dom_non_lat) if len(words) >= 2 else None


def route_adapter(text: str, enabled_packs) -> str | None:
    """The pack to load for this law, or None: run the frozen v6 core with no adapter."""
    lang = detect_lang(text)
    return lang if lang in SUPPORTED_PACKS and lang in set(enabled_packs or ()) else None
