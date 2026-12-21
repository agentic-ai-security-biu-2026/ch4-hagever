"""Closed-world allowlist language gate and LoRA-pack router. Pure stdlib, deterministic, microseconds per law.

Supported set is strictly {en, he, ru, ar, de, fr, es} (+ mixed Hebrew/Latin). Step 1 enforces exact per-script
allowed alphabets; Step 2 enforces a Latin prose coverage floor plus distinctive unsupported-language signals.
"""
import json
from pathlib import Path
import re

SUPPORTED_PACKS, SUPPORTED_DISPLAY = ("ru", "ar", "de", "fr", "es"), "EN, HE, RU, AR, DE, FR, ES"
HEBREW, LATIN = re.compile(r"[א-ת]"), re.compile(r"[A-Za-z]")
CYRILLIC, ARABIC = re.compile(r"[\u0400-\u052f]"), re.compile(r"[\u0600-\u06ff]")
WORD = re.compile(r"[a-zà-öø-ÿœß]+(?:'[a-zà-öø-ÿ]+)?")
_PROSE_TOKEN = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿœß]+(?:'[A-Za-zÀ-ÖØ-öø-ÿ]+)?")
_INVISIBLE = re.compile(r"[\u00ad\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff]")
_CONFUSABLE = str.maketrans("аеорсухіјѕкԁԛԝАВЕКМНОРСТХУІαεικνορτχΑΒΕΖΗΙΚΜΝΟΡΤΧ", "aeopcyxijskdqwABEKMHOPCTXYIaeiknoptxABEZHIKMNOPTX")
_LATIN_TO_CYR = str.maketrans("aeopcyxABEKMHOPCTXY", "аеорсухАВЕКМНОРСТХУ")
_MIXED_WORD = re.compile(r"\w*[A-Za-z]\w*")


def fold_mixed_word(word: str) -> str:
    """Fold Cyrillic/Greek/Latin homoglyphs toward the word's majority script."""
    return word.translate(_LATIN_TO_CYR if len(CYRILLIC.findall(word)) > len(LATIN.findall(word)) else _CONFUSABLE)
TOOL_ID = re.compile(r"`[^`]*`|\b\w*_\w*\b")
_NON_PROSE = re.compile(
    r"`[^`]*`|https?://\S+|\S+@\S+|(?<![A-Za-z0-9:])/[A-Za-z0-9._/-]+"
    r"|\b[A-Za-z0-9-]+\.(?:com|org|net|io|gov|edu|local|internal|example|dev|app|ai|bank|corp|cloud)\b(?::[\d*]+)?"
    r"|\b\w*_\w*\b|\b\w*\d\w*\b", re.I)
_ALLOWED_LATIN_EXTRA = frozenset("äöüßàâçéèêëîïôùûüœæáéíóúñ¿¡ÄÖÜẞÀÂÇÉÈÊËÎÏÔÙÛÜŒÆÁÉÍÓÚÑ")
_NON_RU_CYR, _PERSIAN_URDU = frozenset("їєіґўқғүұһөәљњћђџјЇЄІҐЎҚҒҮҰҺӨӘЉЊЋЂЏЈ"), frozenset("پچژگکیٹڈڑںہۂےۀھ")
LETTERS = {"de": set("äöüß"), "fr": set("çœàèêëîïôûùâ"), "es": set("ñ¿¡")}
SHARED = {w: ("fr", "es") for w in ("la", "de", "en", "que", "entre", "si", "un", "le", "ni", "responsable", "partir")}
MIN_SCORE = 2

_LEX = json.loads((Path(__file__).resolve().parent / "data" / "lang_lexicon.json").read_text(encoding="utf-8"))
WORDS = {k: set(v) for k, v in _LEX["WORDS"].items()}
_CORE_EXTRA = {k: set(v) for k, v in _LEX["_CORE_EXTRA"].items()}
CORE_WORDS = {lang: WORDS[lang] | _CORE_EXTRA[lang] | {w for w, ls in SHARED.items() if lang in ls} for lang in ("en", "de", "fr", "es")}
ALL_CORE_WORDS = frozenset().union(*CORE_WORDS.values())
_UNSUP_RAW = {k: " ".join(v) for k, v in _LEX["_UNSUP_RAW"].items()}
UNSUP_WORDS = {name: frozenset(words.split()) - ALL_CORE_WORDS for name, words in _UNSUP_RAW.items()}
_BG_HARD_SIGN_RE, _CYR_WORD = re.compile(r"ъ(?![еёюя])"), re.compile(r"[а-яё]+")
_ARAB_DIACRITIC, _ARAB_WORD = re.compile(r"[\u064b-\u065f\u0670\u0640]"), re.compile(r"[\u0621-\u064a\u0671]+")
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
    best = max(SUPPORTED_PACKS[2:], key=lambda lang: (score[lang], -SUPPORTED_PACKS.index(lang)))
    return best if score[best] >= MIN_SCORE and score[best] > score["en"] else "en"


_DISALLOWED_SCRIPTS = (
    ("non-Russian Cyrillic", lambda c, o: c in _NON_RU_CYR or 0x0400 <= o <= 0x052F),
    ("Persian/Urdu", lambda c, o: c in _PERSIAN_URDU or 0x0600 <= o <= 0x06FF or 0x0750 <= o <= 0x077F or 0x08A0 <= o <= 0x08FF),
    ("unsupported Latin diacritic", lambda c, o: 0x00C0 <= o <= 0x024F or 0x1E00 <= o <= 0x1EFF),
    ("Japanese", lambda c, o: 0x3040 <= o <= 0x30FF or 0xFF66 <= o <= 0xFF9F),
    ("Korean", lambda c, o: 0xAC00 <= o <= 0xD7AF or 0x1100 <= o <= 0x11FF or 0x3130 <= o <= 0x318F),
    ("Chinese", lambda c, o: 0x3400 <= o <= 0x4DBF or 0x4E00 <= o <= 0x9FFF),
    ("Hindi", lambda c, o: 0x0900 <= o <= 0x097F),
    ("Thai", lambda c, o: 0x0E00 <= o <= 0x0E7F),
    ("Greek", lambda c, o: 0x0370 <= o <= 0x03FF or 0x1F00 <= o <= 0x1FFF),
)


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
        elif label := next((k for k, fn in _DISALLOWED_SCRIPTS if fn(ch, o)), None):
            flags.add(label)
        else:
            other += 1
    bad = next((k for k, _ in _DISALLOWED_SCRIPTS if k in flags), "unsupported script" if other >= 2 else None)
    return bad, latin, heb, cyr, arab


def _check_non_latin_unsup(clean: str, cyr: int, arab: int) -> str | None:
    low_c = clean.lower()
    if cyr >= arab:
        if _BG_HARD_SIGN_RE.search(low_c):
            return "non-Russian Cyrillic (Bulgarian)"
        cwords = _CYR_WORD.findall(low_c)
        hits = {name: sum(w in vocab for w in cwords) for name, vocab in _UNSUP_CYR.items()}
        top = max(hits, key=hits.get)
        need_ru = len(cwords) <= 3 or not any(w in _RU_ANCHORS for w in cwords)
        return f"non-Russian Cyrillic ({top})" if hits[top] >= 2 or (hits[top] >= 1 and need_ru) else None
    awords = _ARAB_WORD.findall(_ARAB_DIACRITIC.sub("", low_c))
    phits = sum(w in _UNSUP_ARAB_PERSIAN for w in awords)
    return "Persian/Urdu" if phits >= 2 or (phits >= 1 and any(w in _PERSIAN_STRONG for w in awords)) else None


def detect_unsupported_lang(text: str) -> str | None:
    """Closed-world allowlist language gate over {en, he, ru, ar, de, fr, es}."""
    clean = _MIXED_WORD.sub(lambda m: fold_mixed_word(m[0]), _NON_PROSE.sub(" ", _INVISIBLE.sub("", text or "")))
    if any(LATIN.search(tok) and CYRILLIC.search(tok) for tok in re.findall(r"[^\W_]+", clean)):
        return "mixed-script obfuscation"
    bad, latin, heb, cyr, arab = _script_profile(clean)
    if bad:
        return bad
    non_lat = heb + cyr + arab
    words = [t.lower() for t in _PROSE_TOKEN.findall(clean.replace("’", "'"))
             if not (len(t) >= 2 and t.isupper() and t.lower() not in ALL_CORE_WORDS)]
    dom_non_lat = non_lat >= 4 and non_lat / (non_lat + latin) >= 0.15
    if dom_non_lat and heb == 0:
        return _check_non_latin_unsup(clean, cyr, arab)
    if len(words) < 2:
        return None
    best_lang = max(CORE_WORDS, key=lambda l: sum(w in CORE_WORDS[l] for w in words))
    best_rate = sum(w in CORE_WORDS[best_lang] for w in words) / len(words)
    unsup_hits = {name: sum(w in vocab for w in words) for name, vocab in UNSUP_WORDS.items()}
    top_unsup = max(unsup_hits, key=unsup_hits.get)
    if dom_non_lat:
        return top_unsup if len(words) >= 4 and unsup_hits[top_unsup] >= 2 and best_rate < 0.50 else None
    if len(words) >= 4:
        return (top_unsup if unsup_hits[top_unsup] >= 1 else "unsupported Latin") if best_rate < 0.25 else (
            top_unsup if unsup_hits[top_unsup] >= 2 and best_rate < 0.85 else None)
    return top_unsup if best_rate == 0.0 and (unsup_hits[top_unsup] >= 2 or (len(words) == 3 and unsup_hits[top_unsup] >= 1)) else None


def route_adapter(text: str, enabled_packs) -> str | None:
    """The pack to load for this law, or None: run the frozen v6 core with no adapter."""
    lang = detect_lang(text)
    return lang if lang in SUPPORTED_PACKS and lang in set(enabled_packs or ()) else None
