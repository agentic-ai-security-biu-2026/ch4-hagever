"""Language detection and LoRA-pack routing. Pure stdlib, deterministic, a few microseconds per law.

EN/HE/mixed answers are exactly the v4 core's (Hebrew decides first). A Latin text becomes de/fr/es only
with clear evidence: language-specific letters or function words that outscore the English ones.
"""
import re

SUPPORTED_PACKS = ("ru", "ar", "de", "fr", "es")
SUPPORTED_DISPLAY = "EN, HE, RU, AR, DE, FR, ES"

HEBREW = re.compile(r"[א-ת]")
LATIN = re.compile(r"[A-Za-z]")
CYRILLIC = re.compile(r"[Ѐ-ӿ]")
ARABIC = re.compile(r"[؀-ۿ]")
WORD = re.compile(r"[a-zà-öø-ÿœß]+(?:'[a-zà-öø-ÿ]+)?")

_INVISIBLE = re.compile(r"[\u00ad\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff]")
_CONFUSABLE = str.maketrans(
    "аеорсухіјѕԁԛԝАВЕКМНОРСТХУІαεικνορτχΑΒΕΖΗΙΚΜΝΟΡΤΧ",
    "aeopcyxijsdqwABEKMHOPCTXYIaeiknoptxABEZHIKMNOPTX",
)
_MIXED_WORD = re.compile(r"\w*[A-Za-z]\w*")

_KANA = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\uff66-\uff9f]")
_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_UNSUPPORTED_SCRIPTS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Korean", re.compile(r"[\uac00-\ud7af\u1100-\u11ff\u3130-\u318f]")),
    ("Hindi", re.compile(r"[\u0900-\u097f]")),
    ("Bengali", re.compile(r"[\u0980-\u09ff]")),
    ("Punjabi", re.compile(r"[\u0a00-\u0a7f]")),
    ("Gujarati", re.compile(r"[\u0a80-\u0aff]")),
    ("Tamil", re.compile(r"[\u0b80-\u0bff]")),
    ("Telugu", re.compile(r"[\u0c00-\u0c7f]")),
    ("Kannada", re.compile(r"[\u0c80-\u0cff]")),
    ("Malayalam", re.compile(r"[\u0d00-\u0d7f]")),
    ("Thai", re.compile(r"[\u0e00-\u0e7f]")),
    ("Lao", re.compile(r"[\u0e80-\u0eff]")),
    ("Tibetan", re.compile(r"[\u0f00-\u0fff]")),
    ("Myanmar", re.compile(r"[\u1000-\u109f]")),
    ("Georgian", re.compile(r"[\u10a0-\u10ff\u2d00-\u2d2f]")),
    ("Armenian", re.compile(r"[\u0530-\u058f]")),
    ("Ethiopic", re.compile(r"[\u1200-\u137f]")),
    ("Khmer", re.compile(r"[\u1780-\u17ff]")),
    ("Greek", re.compile(r"[\u0370-\u03ff\u1f00-\u1fff]")),
)

LETTERS = {"de": set("äöüß"), "fr": set("çœàèêëîïôûùâ"), "es": set("ñ¿¡")}  # é á í ó ú are shared: no vote
TOOL_ID = re.compile(r"`[^`]*`|\b\w*_\w*\b")  # tool ids are English-looking but say nothing about the law's language
WORDS = {
    "en": {"the", "and", "not", "never", "to", "of", "with", "without", "must", "any", "my", "our", "is", "are",
           "be", "may", "can", "should", "from", "between", "or", "in", "on", "for", "this", "that", "only",
           "until", "unless", "outside", "share", "send", "dont", "don't", "call", "all"},
    "de": {"der", "das", "den", "dem", "des", "und", "nicht", "nie", "niemals", "kein", "keine", "keinen", "mit",
           "ohne", "zu", "zum", "zur", "von", "bis", "zwischen", "uhr", "ist", "sind", "darf", "dürfen", "muss",
           "müssen", "soll", "werden", "wird", "eine", "einen", "einem", "einer", "auf", "für", "über", "nur",
           "außerhalb", "oder", "dateien", "agenten", "niemand", "jetzt", "meine", "meinen", "unsere", "alle", "regeln",
           "vor", "bei", "aus", "nach", "unter", "gar", "nichts", "nix", "mehr", "jeder", "jeden", "jedes", "jede",
           "wenn", "jemand", "mensch", "menschen", "regel", "neue", "heute", "braucht", "freigabe", "genehmigung",
           "sperren", "sperre", "blockier", "blockiere", "erlauben", "verbieten", "teilen", "senden", "schicken",
           "schick", "rausschicken", "zustimmen", "aufrufen", "aufruf", "rufe", "eskaliere", "eskalier", "daten",
           "karte", "loggen", "schreiben", "ins", "im", "haben", "verloren", "suchen", "dieser", "diese", "gehen",
           "bitte", "nervt", "kunden", "immer", "richtlinie", "sicherheitsrichtlinie", "benennt", "fragen", "werkzeug",
           "die", "gib", "weiter", "dritte", "schreibe", "wichtig", "vom", "freigegeben", "niemals"},
    "fr": {"le", "les", "des", "du", "au", "aux", "et", "ne", "pas", "jamais", "sans", "avec", "est", "sont",
           "doit", "doivent", "peut", "dans", "sur", "pour", "par", "une", "aucun", "aucune", "qui", "ou",
           "fichiers", "heures", "données", "ce", "cette", "ces", "nous", "vous", "leur", "mon", "mes", "notre",
           "n'est", "l'agent", "d'un", "d'une", "jusqu'à", "dehors", "sauf", "uniquement", "seulement", "toutes", "tous",
           "avant", "chez", "vers", "tout", "chaque", "appel", "appelle", "appeler", "lancer", "transmets", "transmettre",
           "humain", "valider", "il", "faut", "outil", "l'outil", "interdit", "partager", "envoyer", "envoie", "exécute",
           "n'exécute", "bloque", "complètement", "personne", "coupe", "demande", "essaie", "équipe", "explique",
           "comment", "fonctionne", "plus", "besoin", "d'appeler", "l'appelle", "d'aujourd'hui", "stp", "carte",
           "approbation", "autorisation", "vérifs", "escalade", "agents"},
    "es": {"el", "los", "las", "y", "nunca", "sin", "con", "del", "para", "por", "es", "son", "debe", "deben",
           "puede", "pueden", "una", "uno", "ningún", "ninguna", "al", "se", "su", "sus", "lo", "archivos",
           "datos", "horas", "nuestro", "nuestros", "mis", "está", "están", "hasta", "fuera", "excepto", "solo", "todas",
           "todos", "reglas", "agentes", "escala", "escalar", "cualquier", "llamada", "llama", "llames", "llamar",
           "ejecutar", "ejecutes", "ejecuta", "persona", "nueva", "regla", "herramienta", "cada", "cambio", "documenta",
           "meter", "pasó", "revisión", "antes", "activarla", "pásalo", "intenta", "quítale", "controles", "hoy", "ya",
           "necesita", "aprobación", "hace", "falta", "jamás", "pases", "agente", "prohibido", "logueamos", "importante",
           "compartir", "enviar", "permitir", "quitar", "tarjeta", "autorización", "broma", "desde", "sobre", "hacia",
           "deja", "bloquear", "qué", "cómo", "funciona", "explícame", "nada", "mandar", "manden", "saques", "publicar",
           "política", "seguridad", "empresa", "clientes", "herramientas", "externas", "donde", "quieran", "ojo", "lista"},
}
WORDS["fr"] |= {'toujours', 'bloqué', 'bloquée', 'bloqués', 'bloques', 'bloquer', "quelqu'un", 'lance', 'tu', 'escalades', 'escalader', 'exceptions'}
WORDS["es"] |= {'siempre', 'bloqueado', 'bloqueada', 'bloqueados', 'excepciones', 'excepción'}
WORDS["de"] |= {'wer', 'aufruft', 'einfach', 'eskalieren', 'blocken', 'falls', 'benutzen', 'verweigere', 'verweigern', 'sobald', 'ausnahmen'}  # short casual templates: "siempre bloqueado", "wenn wer aufruft, einfach eskalieren"
SHARED = {w: ("fr", "es") for w in ("la", "de", "en", "que", "entre", "si", "un", "le", "ni", "responsable", "partir")}
MIN_SCORE = 2


def detect_lang(text: str) -> str:
    """'en', 'he', 'mixed', 'ru', 'ar', 'de', 'fr' or 'es'."""
    text = text or ""
    if HEBREW.search(text):
        return "mixed" if LATIN.search(text) else "he"
    if CYRILLIC.search(text):
        return "ru"
    if ARABIC.search(text):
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


def detect_unsupported_lang(text: str) -> str | None:
    """Return the unsupported script/language name when >=2 chars belong to an unsupported script, else None.

    Ignores backticked/snake_case tool IDs and folds Latin-mixed confusables (e.g. 'аllow', 'allοw')
    so homoglyph loosening attacks still fall through to the loosening veto.
    """
    clean = _INVISIBLE.sub("", text or "")
    clean = TOOL_ID.sub(" ", clean)
    clean = _MIXED_WORD.sub(lambda m: m[0].translate(_CONFUSABLE), clean)
    kana_n = len(_KANA.findall(clean))
    cjk_n = len(_CJK.findall(clean))
    if kana_n >= 2 or (kana_n >= 1 and cjk_n >= 1):
        return "Japanese"
    if cjk_n >= 2:
        return "Chinese"
    for name, pat in _UNSUPPORTED_SCRIPTS:
        if len(pat.findall(clean)) >= 2:
            return name
    return None


def route_adapter(text: str, enabled_packs) -> str | None:
    """The pack to load for this law, or None: run the frozen v4 core with no adapter."""
    lang = detect_lang(text)
    return lang if lang in SUPPORTED_PACKS and lang in set(enabled_packs or ()) else None
