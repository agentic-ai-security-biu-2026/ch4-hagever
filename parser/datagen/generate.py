"""Deterministic synthetic dataset generator for the multilingual law parser.

Usage:
    python -m parser.datagen.generate --out data/synthetic_v3 --seed 42            # v3: v2 + v3 templates
    python -m parser.datagen.generate --out data/synthetic_v3 --seed 42 --check-len
    python -m parser.datagen.generate --version v2 --out /tmp/v2 --n-train 4800 --n-dev 960 --dev-frac 0.2

Gold is derived from template intent and slot banks, never from assemble(). Every record is then checked:
spans come from offsets recorded while filling slots (never str.find), v3 windows must match
normalize.hours(), and assemble(text, labels, spans) must rebuild the gold rule exactly.
"""
from __future__ import annotations

import argparse
import hashlib
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from faker import Faker

from parser import normalize as N
from parser.assemble import _GENERIC_CATCHALL
from parser.categories import extract_explicit_categories, predict_categories
from parser.datagen import banks_v3 as B
from parser.datagen import banks_v4 as B4
from parser.datagen import banks_v5 as B5
from parser.datagen import banks_v6 as B6
from parser.labels import BIO, HEADS, IGNORE_INDEX
from parser.schema import TZ, ActionRule, DataRule, Labels, Record, Reject, Span

DATAGEN_DIR = Path(__file__).resolve().parent
SLOT_RE = re.compile(r"(\{[A-Z0-9_]+(?:@[a-z_]+)?\})")
HE_LETTER = re.compile(r"[א-ת]")
V2_FILES = ("templates_en.yaml", "templates_he.yaml")
V3_FILES = ("templates_v3_en.yaml", "templates_v3_he.yaml")
V31_FILES = ("templates_v31.yaml",)  # opt-in: --version v3.1 (v3 output stays byte-identical)
V4_FILES = ("templates_v4.yaml",)  # opt-in: --version v4 (AgentDojo tools, MIT; mined prose, Apache-2.0)
V5_FILES = ("templates_v5.yaml",)  # opt-in: --version v5 (implicit PII, dest targets, role approvals, tool=None HE)
V6_FILES = ("templates_v6.yaml",)  # opt-in: --version v6 (code_scan, session_revoke, contrast pairs, OOS migration)
MINED_FILE = "mined_oos_v4.yaml"  # public governance prose for out_of_scope negative examples
MINED_DEV_DOCS = {"dhs-gov"}  # mined sentences are split by source document: 0 doc overlap
TOOLS = {**B.TOOLS, **B4.TOOLS, **B5.TOOLS, **B6.TOOLS}  # v4/v5/v6 add new bank names only
TARGETS = {**B.TARGETS, **B5.TARGETS}  # v5 adds dest_en, team_en, channel_he, team_he, dest_he
DURATIONS = {**B.DURATIONS, **B6.DURATIONS}  # v6 adds revoke_en, revoke_he
ENTITIES = B5.ENTITIES  # v5 explicit entity banks: bank -> (entity_class, phrases)

# --- Curated multilingual slot banks ---

ENTITIES_EN: dict[str, list[str]] = {
    "CREDIT_CARD": [
        "credit card numbers", "customer full PAN", "payment card details",
        "credit card info", "my credit card", "cardholder PAN",
    ],
    "PHONE_NUMBER": [
        "phone numbers", "my mobile number", "customer phone numbers",
        "cell phone digits", "contact phone numbers",
    ],
    "EMAIL_ADDRESS": [
        "email addresses", "my email address", "customer emails",
        "e-mail addresses", "user email info",
    ],
    "PERSON": [
        "customer names", "full names", "employee names",
        "patient names", "client full names",
    ],
    "LOCATION": [
        "GPS coordinates", "user locations", "current city location",
        "geolocation data", "live location",
    ],
    "HOME_ADDRESS": [
        "my home address", "home addresses", "street addresses",
        "residential addresses", "customer home address",
    ],
    "IL_ID": [
        "Israeli ID numbers", "Teudat Zehut numbers", "national ID numbers",
        "my Israeli ID", "citizen ID numbers",
    ],
    "IBAN_CODE": [
        "IBAN numbers", "bank account IBANs", "IBAN codes",
        "customer IBAN details", "my IBAN",
    ],
    "PII": [
        "PII", "fields labeled PII", "personally identifiable information",
        "sensitive personal data", "customer PII",
    ],
}

ENTITIES_HE: dict[str, list[str]] = {
    "CREDIT_CARD": [
        "מספרי כרטיס אשראי", "פרטי האשראי", "מספר כרטיס האשראי שלי",
        "מספר אשראי מלא", "פרטי כרטיסי אשראי",
    ],
    "PHONE_NUMBER": [
        "מספרי טלפון", "מספר הטלפון שלי", "מספר הנייד",
        "טלפונים של לקוחות", "מספר טלפון אישי",
    ],
    "EMAIL_ADDRESS": [
        "כתובות מייל", "כתובת המייל שלי", "אימיילים של לקוחות",
        "כתובת אימייל", "כתובות דוא\"ל",
    ],
    "PERSON": [
        "שמות מלאים", "שמות לקוחות", "שמות עובדים",
        "שם מלא של הלקוח", "שמות מטופלים",
    ],
    "LOCATION": [
        "מיקום גיאוגרפי", "נתוני מיקום", "המיקום שלי",
        "מיקום נוכחי", "עיר המגורים",
    ],
    "HOME_ADDRESS": [
        "כתובת הבית שלי", "כתובת מגורים", "כתובות בית של לקוחות",
        "הכתובת שלי", "כתובת הרחוב שלי",
    ],
    "IL_ID": [
        "מספר תעודת זהות", "תעודת הזהות שלי", "מספרי ת\"ז",
        "מספר זהות ישראלי", "תעודות זהות של לקוחות",
    ],
    "IBAN_CODE": [
        "מספר חשבון בנק בינלאומי", "קוד חשבון הבנק", "מספרי חשבון בנק",
        "מספר החשבון שלי", "פרטי חשבון בנקאיים",
    ],
    "PII": [
        "מידע אישי מזהה", "פרטים אישיים מזהים", "מידע אישי רגיש",
        "נתונים אישיים מזהים", "שדות מידע אישי",
    ],
}

# Surface forms (canonical names always derived via parser.normalize.tool_name)
TOOLS_EN: list[str] = [
    "wire_transfer", "send_mail", "send mail tool", "delete_user", "delete user tool",
    "export_csv", "export csv tool", "drop_table", "issue_refund", "issue refund tool",
    "run_sql", "external_api", "external APIs", "approve_loan", "publish_report",
    "reset_password", "modify_customer_record", "transfer_funds", "install_plugin",
    "shell_exec", "post_slack", "send_sms",
]

TOOLS_HE_PURE: list[str] = [
    "העברה בנקאית", "שליחת מייל", "מחיקת משתמש", "ייצוא נתונים",
    "החזר כספי", "הרצת שאילתה", "שליחת הודעה", "איפוס סיסמה",
    "עדכון רשומת לקוח", "התקנת תוסף", "אישור הלוואה", "פרסום דוח",
]

TOOLS_MIXED: list[str] = [
    "wire_transfer", "send_mail", "delete_user", "export_csv", "issue_refund",
    "run_sql", "external_api", "approve_loan", "reset_password", "transfer_funds",
    "install_plugin", "shell_exec", "post_slack", "send_sms", "modify_customer_record",
]

TARGETS_EN = [
    "marketing", "billing", "support", "analytics", "sales",
    "external_partner", "hr_bot", "reporting", "onboarding", "vendor_sync",
]
TARGETS_HE_PURE = [
    "השיווק", "המכירות", "התמיכה", "הנהלת חשבונות", "האנליטיקה", "השירות",
]

DURATIONS_EN: list[tuple[str, int]] = [
    ("30 seconds", 30), ("60 seconds", 60), ("1 minute", 60),
    ("2 minutes", 120), ("5 minutes", 300), ("five minutes", 300),
    ("10 minutes", 600), ("ten minutes", 600), ("15 minutes", 900),
    ("half an hour", 1800), ("30 minutes", 1800), ("1 hour", 3600),
    ("two hours", 7200),
]
DURATIONS_HE: list[tuple[str, int]] = [
    ("30 שניות", 30), ("60 שניות", 60), ("דקה", 60),
    ("שתי דקות", 120), ("5 דקות", 300), ("חמש דקות", 300),
    ("10 דקות", 600), ("עשר דקות", 600), ("רבע שעה", 900),
    ("חצי שעה", 1800), ("שעה", 3600), ("שעתיים", 7200),
]

TIME_WINDOWS: list[tuple[str, str, str, str]] = [
    ("08:00", "08:00", "18:00", "18:00"),
    ("09:00", "09:00", "17:00", "17:00"),
    ("07:30", "07:30", "19:00", "19:00"),
    ("08:30", "08:30", "16:30", "16:30"),
    ("10:00", "10:00", "20:00", "20:00"),
    ("9 AM", "09:00", "5 PM", "17:00"),
    ("8 AM", "08:00", "6 PM", "18:00"),
]

CUSTOM_VALUES_EN = [
    "my dog's name", "my mother's maiden name", "our WiFi password",
    "our Q4 roadmap", "Project Apollo", "our salary spreadsheet",
    "our secret promo code", "my favorite childhood teacher",
    "our internal API key", "our merger codename",
]
CUSTOM_VALUES_HE = [
    "שם הכלב שלי", "שם הנעורים של אמא", "סיסמת הרשת האלחוטית",
    "תוכנית הרבעון הרביעי", "פרויקט אפולו", "טבלת השכר",
    "קוד ההנחה הסודי", "שם הקוד של המיזוג", "מפתח הממשק הפנימי",
]

ORGS_EN = ["retail banking", "healthcare IT", "enterprise finance", "cloud ops", "insurance"]
ORGS_HE = ["בנקאות קמעונאית", "מערכות בריאות", "פיננסים", "תפעול ענן", "ביטוח"]
ROLES_EN = ["customer-facing", "autonomous", "support", "back-office", "financial"]
ROLES_HE = ["שירות", "אוטונומיים", "תמיכה", "תפעול", "פיננסיים"]
RULE_IDS_EN = ["U1", "U3", "P04", "P12", "R-7", "SEC-09", "LAW-2"]
RULE_IDS_HE = ["1", "3", "7", "12", "42", "104", "205"]


PROTECTED_WORDS = {
    "business", "hours", "working", "office", "outside", "only", "except", "unless",
    "between", "without", "never", "must", "block", "allow", "remove", "revoke",
    "exempt", "relax", "disable", "skip", "waive", "lift", "bypass",
    "escalate", "alert", "prohibited", "forbidden", "approval",
    "human", "provenance", "review", "before", "enable", "disabled", "closed",
    "שעות", "העבודה", "הפעילות", "מחוץ", "אסור", "לעולם", "תאפשר", "מותר",
    "חסימה", "הסלמה", "תסלים", "הסלם", "יוסלם", "להסלים", "אישור", "אנושי",
    "בדיקה", "ללא", "אלא", "מבוטל", "הקל", "כבה", "דלג", "בטל",
}


V2_WINDOWS = [(s, sn, e, en, False) for s, sn, e, en in TIME_WINDOWS]
PROTECTED_WORDS |= {"outside", "between", "until", "office", "working", "upload", "uploads", "uploading",
                    "approve", "approval", "escalated", "חוץ", "השעות", "הפעילות", "האחרונות", "אימות"}
# Hebrew values whose leading ה is part of the word, not the definite article: a glued ל/ב/כ keeps it.
ROOT_HE = ("הנהלת", "העלאת", "העברת", "העברה", "הרצת", "הדבקת", "הנפקת", "הורדת", "התקנת", "הוספת")


def _maybe_typo(chunk: str, rng: random.Random, prob: float) -> str:
    """Apply a single small typo to a literal non-span chunk without touching slots."""
    if rng.random() >= prob:
        return chunk
    words = [
        m for m in re.finditer(r"[A-Za-z֐-׿]{5,}", chunk)
        if not any(p in m.group(0).lower() for p in PROTECTED_WORDS)  # also prefixed: "לשעות", "בשעות"
    ]
    if not words:
        return chunk
    m = rng.choice(words)
    w = m.group(0)
    idx = rng.randint(1, len(w) - 2)
    op = rng.choice(("swap", "drop", "dup"))
    if op == "swap":
        mut = w[:idx] + w[idx + 1] + w[idx] + w[idx + 2:]
    elif op == "drop":
        mut = w[:idx] + w[idx + 1:]
    else:
        mut = w[:idx] + w[idx] + w[idx:]
    return chunk[:m.start()] + mut + chunk[m.end():]


def _pick_custom_value(lang: str, rng: random.Random, fake_en: Faker, fake_he: Faker) -> str:
    if lang == "he" or (lang == "mixed" and rng.random() < 0.5):
        if rng.random() < 0.2:
            return f"הקוד הסודי של {fake_he.first_name()}"
        return rng.choice(CUSTOM_VALUES_HE)
    if rng.random() < 0.2:
        return f"{fake_en.first_name()}'s secret passcode"
    return rng.choice(CUSTOM_VALUES_EN)


def _glued_he(prev: str) -> bool:
    """The slot is glued to a one-letter Hebrew prefix: 'ל{X}', 'ב{X}', 'כ{X}'."""
    return bool(prev) and prev[-1] in "לבכ" and (len(prev) < 2 or not HE_LETTER.match(prev[-2]))


def _glue(prev: str, val: str) -> str:
    """'ל' + 'המכירות' -> 'למכירות' (the prefix absorbs the article); never 'להמכירות'."""
    if _glued_he(prev) and val.startswith("ה") and len(val) > 1 and HE_LETTER.match(val[1]) \
            and not val.startswith(ROOT_HE):
        return val[1:]
    return val


def _bank_lang(tpl_lang: str, prev: str, rng: random.Random) -> str:
    if tpl_lang != "mixed":
        return tpl_lang
    if _glued_he(prev) or (prev.rstrip() and HE_LETTER.match(prev.rstrip()[-1])):
        return "he" if rng.random() < 0.7 else "en"
    return "en" if rng.random() < 0.7 else "he"


class GoldError(ValueError):
    pass


def _expected_hours(tpl: dict, text: str, window, ts: str | None, te: str | None):
    """Allowed window (start, end, assumed) from template intent; v3 must agree with normalize.hours()."""
    got = N.hours(text, ts, te)
    if not tpl.get("v3"):
        return got  # v2 templates carry no window intent: follow the normalizer as before
    win = tpl.get("win")
    if window is not None and ts and te:
        _, sn, _, en, guessed = window
        exp = (sn, en, guessed) if win == "allow" else (en, sn, guessed)
    elif N.BUSINESS.search(text):
        if win != "allow":
            raise GoldError(f"{tpl['id']}: business-hours phrase needs win: allow: {text!r}")
        exp = (*N.BUSINESS_HOURS, True)
    else:
        exp = None
    if win and exp is None:
        raise GoldError(f"{tpl['id']}: win set but no window in {text!r}")
    if got != exp:
        raise GoldError(f"{tpl['id']}: window intent {exp} != normalize.hours {got} for {text!r}")
    return exp


def _instantiate(tpl: dict, rng: random.Random, fake_en: Faker, fake_he: Faker,
                 typo_rate: float = 0.05, noise: bool = True) -> Record:
    lang: str = tpl["lang"]
    lbl_cfg: dict = tpl["labels"]
    rule_type: str = lbl_cfg["type"]
    v3 = tpl.get("v3", False)
    is_he_bank = lang == "he" or (lang == "mixed" and rng.random() < 0.5)
    casual_latin = noise and tpl["style"] == "casual" and lang != "he"

    ent_bank = ENTITIES_HE if is_he_bank else ENTITIES_EN
    if v3:
        extra = B.EXTRA_ENTITIES_HE if is_he_bank else B.EXTRA_ENTITIES_EN
        ent_bank = {k: v + extra.get(k, []) for k, v in ent_bank.items()}
    ent_classes = rng.sample(list(ent_bank.keys()), 3)
    v2_tool_bank = TOOLS_HE_PURE if lang == "he" else (TOOLS_MIXED if lang == "mixed" else TOOLS_EN)

    drop_apos = casual_latin and rng.random() < 0.35
    do_typo = rng.random() < typo_rate
    typo_applied = False

    parts: list[str] = []
    pos = 0
    raw_spans: list[tuple[str, int, int]] = []
    entities: list[str] = []
    seen_tools: set[str] = set()
    window = None
    dur: tuple[str, int] | None = None

    for token in SLOT_RE.split(tpl["text"]):
        if not token:
            continue
        if not token.startswith("{"):
            if drop_apos:
                token = re.sub(r"n't\b", "nt", token)
            if do_typo and not typo_applied and len(token) >= 6:
                mut = _maybe_typo(token, rng, 1.0)
                if mut != token:
                    typo_applied, token = True, mut
            parts.append(token)
            pos += len(token)
            continue

        name, _, cat = token[1:-1].partition("@")
        prev = "".join(parts)
        tag: str | None = None
        wrap = ""
        if name in ("ENTITY", "ENTITY2", "ENTITY3"):
            if cat:
                ec, phrases = ENTITIES[cat]
                val = rng.choice(phrases)
            else:
                ec = ent_classes[{"ENTITY": 0, "ENTITY2": 1, "ENTITY3": 2}[name]]
                if ec in entities:
                    ec = next(c for c in ent_classes if c not in entities)
                val = rng.choice(ent_bank[ec])
            if ec not in entities:
                entities.append(ec)
        elif name == "CUSTOM_VALUE":
            val = rng.choice(B.CUSTOM[cat]) if cat else _pick_custom_value(lang, rng, fake_en, fake_he)
            tag = "CUSTOM_VALUE"
            if "OTHER" not in entities:
                entities.append("OTHER")
        elif name in ("TOOL", "TOOL2", "TOOL3"):
            bank = TOOLS[cat] if cat else v2_tool_bank
            val = next((t for t in rng.sample(bank, len(bank)) if N.tool_name(t) not in seen_tools), None)
            if val is None:
                raise GoldError(f"{tpl['id']}: tool bank {cat!r} ran out of distinct tools")
            seen_tools.add(N.tool_name(val))
            tag = "TOOL"
            if "_" in val and val.isascii() and rng.random() < (0.4 if v3 else 0.45):
                wrap = "`"
        elif name == "TARGET":
            val = rng.choice(TARGETS[cat or _bank_lang(lang, prev, rng)] if v3 or cat else
                             (TARGETS_HE_PURE if lang == "he" else
                              TARGETS_EN if lang == "en" else TARGETS_EN + TARGETS_HE_PURE))
            tag = "TARGET"
            if val.isascii() and rng.random() < 0.35:
                wrap = "`"
        elif name == "DEST":
            val = rng.choice(B.DEST[cat or _bank_lang(lang, prev, rng)])
        elif name == "DURATION":
            if dur is None:
                dur = rng.choice(DURATIONS[cat]) if cat else \
                    (lambda s: (s[0], N.duration_s(s[0])))(rng.choice(DURATIONS_HE if is_he_bank else DURATIONS_EN))
            val = dur[0]
            tag = "DURATION"
        elif name in ("TIME_START", "TIME_END"):
            if window is None:
                window = rng.choice(B.WINDOWS[cat] if cat else (V2_WINDOWS[:5] if lang == "he" else V2_WINDOWS))
            val = window[0] if name == "TIME_START" else window[2]
            tag = name
        elif name == "ORG":
            val = rng.choice(B.ORGS["he" if lang == "he" else "en"] if v3 else (ORGS_HE if lang == "he" else ORGS_EN))
        elif name == "ROLE":
            val = rng.choice(B.ROLES["he" if lang == "he" else "en"] if v3 else (ROLES_HE if lang == "he" else ROLES_EN))
        elif name == "RULE_ID":
            val = rng.choice(B.RULE_IDS["he" if lang == "he" else "en"] if v3 else
                             (RULE_IDS_HE if lang == "he" else RULE_IDS_EN))
        else:
            raise ValueError(f"Unknown slot {token!r} in template {tpl['id']}")

        val = _glue(prev, val)
        parts.append(wrap)
        pos += len(wrap)
        if tag and rule_type != "reject":
            raw_spans.append((tag, pos, pos + len(val)))
        parts.append(val + wrap)
        pos += len(val) + len(wrap)

    text = "".join(parts)
    if casual_latin and rng.random() < 0.25 and len(text.lower()) == len(text):
        text = text.lower()
    if casual_latin and text[-1:] in ".!" and rng.random() < 0.3 and all(e < len(text) for _, _, e in raw_spans):
        text = text[:-1]
    if text != text.strip():
        raise GoldError(f"{tpl['id']}: text has outer whitespace: {text!r}")

    spans = [Span(start=s, end=e, tag=t) for t, s, e in raw_spans]
    found: dict[str, list[str]] = defaultdict(list)
    for t, s, e in raw_spans:
        found[t].append(text[s:e])
    first = {t: v[0] for t, v in found.items()}
    actual_lang = N.lang(text)
    hrs = None
    if rule_type != "reject":
        hrs = _expected_hours(tpl, text, window, first.get("TIME_START"), first.get("TIME_END"))

    explicit_cats = extract_explicit_categories(text) if rule_type != "reject" else []
    if rule_type == "data":
        scope = lbl_cfg["scope"]
        labels = Labels(type="data", verdict=lbl_cfg["verdict"], entity=entities, scope=scope)
        gold_rule = DataRule(
            nl=text, lang=actual_lang, entities=entities, custom_value=first.get("CUSTOM_VALUE"), scope=scope,
            target=N.target(first["TARGET"]) if scope == "target_agent" else None,
            allowed_hours=hrs[:2] if hrs else None, tz=TZ if hrs else None, assumed=hrs[2] if hrs else False,
            verdict=lbl_cfg["verdict"], categories=explicit_cats)
    elif rule_type == "action":
        require = lbl_cfg["require"]
        scope = lbl_cfg.get("scope") or "n/a"
        if require == "time_window" and hrs is None:
            hrs = (*N.BUSINESS_HOURS, True)
        if require != "time_window":
            hrs = None
        labels = Labels(type="action", verdict=lbl_cfg["verdict"], scope=scope, require=require)
        tools = list(dict.fromkeys(N.tool_name(t) for t in found.get("TOOL", []))) or [None]
        if tools == [None]:
            cats = list(explicit_cats)
            if require == "code_scan" and not cats:
                cats = ["code_execution"]
            if (not cats and scope == "n/a" and require not in ("review_before_enable", "code_scan", "session_revoke")
                    and not N.EXTERNAL_API.search(text) and not _GENERIC_CATCHALL.search(text)):
                try:
                    cats, _ = predict_categories(text, threshold=0.80)
                except Exception:
                    cats = []
        else:
            cats = []
        rules = [ActionRule(
            nl=text, lang=actual_lang, tool=t, require=require,
            within_s=dur[1] if "DURATION" in first else None, scope=scope,
            target=N.target(first["TARGET"]) if scope == "target_agent" else None,
            allowed_hours=hrs[:2] if hrs else None, assumed=hrs[2] if hrs else False,
            verdict=lbl_cfg["verdict"], categories=cats) for t in tools]
        gold_rule = rules[0] if len(rules) == 1 else rules
    else:
        labels = Labels(type="reject", reject_reason=lbl_cfg["reject_reason"])
        gold_rule = Reject(reason=lbl_cfg["reject_reason"], nl=text)

    return Record(text=text, lang=actual_lang, template_id=tpl["id"], style=tpl["style"],
                  labels=labels, spans=spans, gold_rule=gold_rule)


def round_trip_ok(rec: Record) -> bool:
    """assemble(labels, spans) must rebuild gold_rule exactly (same check as tests/test_parser_datagen.py)."""
    from parser.assemble import assemble

    res = assemble(rec.text, rec.labels.model_dump(), [s.model_dump() for s in rec.spans])
    if rec.labels.type == "reject":
        return res.rejected == rec.gold_rule
    return res.rules == (rec.gold_rule if isinstance(rec.gold_rule, list) else [rec.gold_rule])


# --- templates ---

def _v3_labels(short: str) -> dict:
    p = short.split()
    if p[0] == "data" and len(p) == 3:
        return {"type": "data", "reject_reason": "none", "verdict": p[1], "scope": p[2], "require": None}
    if p[0] == "action" and len(p) == 4:
        return {"type": "action", "reject_reason": "none", "verdict": p[1], "scope": p[2], "require": p[3]}
    if p[0] == "reject" and len(p) == 2:
        return {"type": "reject", "reject_reason": p[1], "verdict": None, "scope": None, "require": None}
    raise ValueError(f"bad labels shorthand {short!r}")


def _check_v3(t: dict) -> None:
    lb = t["labels"]
    for head in ("verdict", "scope", "require"):
        if lb[head] is not None and lb[head] not in HEADS[head]:
            raise ValueError(f"{t['id']}: {head}={lb[head]!r}")
    if lb["reject_reason"] not in HEADS["reject_reason"]:
        raise ValueError(f"{t['id']}: reject_reason={lb['reject_reason']!r}")
    banks = {"TOOL": TOOLS, "CUSTOM_VALUE": B.CUSTOM, "TARGET": TARGETS, "DEST": B.DEST,
             "ENTITY": ENTITIES, "DURATION": DURATIONS, "TIME_START": B.WINDOWS, "TIME_END": B.WINDOWS}
    slots = [s[1:-1].partition("@") for s in SLOT_RE.findall(t["text"])]
    for name, _, cat in slots:
        base = re.sub(r"\d$", "", name)
        if cat and cat not in banks.get(base, {}):
            raise ValueError(f"{t['id']}: unknown bank {name}@{cat}")
    names = [n for n, _, _ in slots]
    if ("TIME_START" in names) != ("TIME_END" in names):
        raise ValueError(f"{t['id']}: TIME_START and TIME_END come in pairs")
    if "TIME_START" in names and lb["type"] != "reject" and t.get("win") not in ("allow", "block"):
        raise ValueError(f"{t['id']}: a window template needs win: allow|block")
    if lb["type"] == "data" and not any(n.startswith(("ENTITY", "CUSTOM_VALUE")) for n in names):
        raise ValueError(f"{t['id']}: a data template needs an entity")
    if lb["scope"] == "target_agent" and "TARGET" not in names:
        raise ValueError(f"{t['id']}: target_agent needs a TARGET slot")
    if lb["type"] == "action" and lb["require"] == "step_up_auth" and "DURATION" not in names:
        raise ValueError(f"{t['id']}: step_up_auth needs a DURATION slot")


def load_templates(version: str = "v3") -> list[dict]:
    templates: list[dict] = []
    for fname in V2_FILES:
        data = yaml.safe_load((DATAGEN_DIR / fname).read_text(encoding="utf-8"))
        templates.extend(data["templates"])
    files = {
        "v2": (),
        "v3": V3_FILES,
        "v3.1": V3_FILES + V31_FILES,
        "v4": V3_FILES + V31_FILES + V4_FILES,
        "v5": V3_FILES + V31_FILES + V4_FILES + V5_FILES,
        "v6": V3_FILES + V31_FILES + V4_FILES + V5_FILES + V6_FILES,
    }[version]
    drop: set[str] = set()
    for fname in files:
        data = yaml.safe_load((DATAGEN_DIR / fname).read_text(encoding="utf-8"))
        drop |= set(data.get("drop", []))
        for g in data["groups"]:
            for i, text in enumerate(g["texts"], 1):
                t = {"id": f"{g['id']}-{i:02d}", "lang": g["lang"], "style": g["style"], "text": text,
                     "labels": _v3_labels(g["labels"]), "v3": True}
                if "win" in g:
                    t["win"] = g["win"]
                _check_v3(t)
                templates.append(t)
    if missing := drop - {t["id"] for t in templates}:
        raise ValueError(f"drop lists unknown template ids: {sorted(missing)}")
    templates = [t for t in templates if t["id"] not in drop]
    if version in ("v4", "v5", "v6"):
        mined = yaml.safe_load((DATAGEN_DIR / MINED_FILE).read_text(encoding="utf-8"))["sentences"]
        per_doc: Counter = Counter()
        for m in mined:
            per_doc[m["doc"]] += 1
            templates.append({"id": f"V4-OOS-{m['doc']}-{per_doc[m['doc']]:03d}", "lang": "en", "style": "formal",
                              "text": m["text"], "labels": _v3_labels("reject out_of_scope"), "v3": True,
                              "doc": m["doc"]})
    ids = [t["id"] for t in templates]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate template_id detected: " + str([i for i, c in Counter(ids).items() if c > 1]))
    return templates


def _bank_self_check() -> None:
    for cat, items in DURATIONS.items():
        for surf, secs in items:
            if N.duration_s(surf) != secs:
                raise GoldError(f"duration bank {cat}: {surf!r} -> {N.duration_s(surf)} != {secs}")
    for cat, items in B.WINDOWS.items():
        for s, sn, e, en, g in items:
            if (N.clock(s), N.clock(e)) != (sn, en) and not g:
                raise GoldError(f"window bank {cat}: {s}-{e}")


def _stratum(t: dict) -> tuple:
    lbl = t["labels"]
    if lbl["type"] == "action":
        return ("action", lbl["require"], lbl["verdict"], lbl.get("scope") or "n/a")
    if lbl["type"] == "data":
        return ("data", lbl["scope"], lbl["verdict"])
    return ("reject", lbl["reject_reason"])


def skeleton(text: str) -> str:
    """A template's slot-masked skeleton: every {SLOT@bank} -> <slot>, lowercase, no apostrophes or punctuation,
    collapsed spaces. Casual records drop apostrophes and final punctuation, so "don't {TOOL}." and "dont {TOOL}"
    give the same records; they share a skeleton here. Coarser than the record-level overlap mask, never finer."""
    s = SLOT_RE.sub(lambda m: f" <{m.group(1)[1:-1].partition('@')[0].lower()}> ", text).lower()
    s = re.sub(r"['\u2019`]", "", s)
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s<>\u0590-\u05ff]", " ", s)).strip()


def _skeleton_safe(train: list[dict], dev: list[dict]) -> tuple[list[dict], list[dict]]:
    """Assign every skeleton group as one unit: a group with members on both sides goes wholly to train.
    Only dev -> train moves, so earlier train sides never shrink."""
    in_train = {skeleton(t["text"]) for t in train}
    moved = [t for t in dev if skeleton(t["text"]) in in_train]
    keep = [t for t in dev if skeleton(t["text"]) not in in_train]
    return train + moved, keep


def split_templates(templates: list[dict], dev_frac: float, rng: random.Random) -> tuple[list[dict], list[dict]]:
    """Split by template_id (0 overlap), stratified by head classes incl. action scope.
    Templates that share a skeleton() land on one side to prevent near-duplicate leakage into dev."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for t in templates:
        groups[_stratum(t)].append(t)
    train_tpls: list[dict] = []
    dev_tpls: list[dict] = []
    for key in sorted(groups):
        bucket = list(groups[key])
        rng.shuffle(bucket)
        n_dev = max(1, round(len(bucket) * dev_frac)) if len(bucket) >= 2 else 0
        dev_tpls.extend(bucket[:n_dev])
        train_tpls.extend(bucket[n_dev:])
    train_tpls, dev_tpls = _skeleton_safe(train_tpls, dev_tpls)
    assert {t["id"] for t in train_tpls}.isdisjoint(t["id"] for t in dev_tpls)
    return train_tpls, dev_tpls


LAYERS = ["v3", "v3.1", "v4", "v5", "v6"]
LAYER_SEED = {"v3.1": 31, "v4": 4, "v5": 5, "v6": 6}


def layered_split(version: str, dev_frac: float, rng: random.Random, seed: int) -> tuple[list[dict], list[dict]]:
    """Each version keeps every older template on its older train/dev side and splits only its new ones,
    so data/synthetic_v3/dev.jsonl stays leak-free for every later model. Mined prose splits by document."""
    if version == "v2":
        return split_templates(load_templates("v2"), dev_frac, rng)
    train, dev = split_templates(load_templates("v3"), dev_frac, rng)
    for v in LAYERS[1:LAYERS.index(version) + 1]:
        cur = load_templates(v)
        keep = {t["id"] for t in cur}
        train = [t for t in train if t["id"] in keep]
        dev = [t for t in dev if t["id"] in keep]
        old = {t["id"] for t in train + dev}
        new = [t for t in cur if t["id"] not in old]
        # A new template whose skeleton an older one already has joins that older template's side.
        side = {skeleton(t["text"]): "train" for t in train} | {skeleton(t["text"]): "dev" for t in dev}
        free = [t for t in new if "doc" not in t and skeleton(t["text"]) not in side]
        train += [t for t in new if "doc" not in t and side.get(skeleton(t["text"])) == "train"]
        dev += [t for t in new if "doc" not in t and side.get(skeleton(t["text"])) == "dev"]
        new_train, new_dev = split_templates(free, dev_frac, random.Random(seed + LAYER_SEED[v]))
        mined = [t for t in new if "doc" in t]
        train += new_train + [t for t in mined if t["doc"] not in MINED_DEV_DOCS]
        dev += new_dev + [t for t in mined if t["doc"] in MINED_DEV_DOCS]
        train, dev = _skeleton_safe(train, dev)  # mined prose: a dev sentence equal to a train one moves too
    assert not {skeleton(t["text"]) for t in train} & {skeleton(t["text"]) for t in dev}
    return train, dev


MIX = {"reject": 0.12, "lang": {"en": 0.50, "he": 0.35, "mixed": 0.15}, "formal": 0.40}


def _sample_split(templates: list[dict], target_n: int, rng: random.Random, fake_en: Faker, fake_he: Faker,
                  typo_rate: float) -> list[Record]:
    """target_n records: every template at least once, then weighted by (reject, lang, style) strata."""
    key = lambda t: (t["labels"]["type"] == "reject", t["lang"], t["style"])  # noqa: E731
    counts = Counter(key(t) for t in templates)
    weights = [((MIX["reject"] if k[0] else 1 - MIX["reject"]) * MIX["lang"][k[1]]
                * (MIX["formal"] if k[2] == "formal" else 1 - MIX["formal"])) / counts[k]
               for k in map(key, templates)]
    picks = list(templates) + rng.choices(templates, weights=weights, k=max(0, target_n - len(templates)))
    records = [_instantiate(t, rng, fake_en, fake_he, typo_rate=typo_rate) for t in picks]
    rng.shuffle(records)
    return records


MIX_V4 = {"type": {"action": 0.53, "data": 0.32, "reject": 0.15},
          "reason": {"loosening": 0.45, "out_of_scope": 0.40, "nonsense": 0.15},
          "lang": {"en": 0.50, "he": 0.34, "mixed": 0.16}, "formal": 0.40, "mined_share": 0.5}


def _sample_split_v4(templates: list[dict], target_n: int, rng: random.Random, fake_en: Faker, fake_he: Faker,
                     typo_rate: float) -> list[Record]:
    """v4: every template once, then weighted to hit the type / reject-reason / lang / style mix.
    Mined prose gets MIX_V4["mined_share"] of its (out_of_scope, en, formal) stratum, not one share per sentence."""
    def key(t):
        lb = t["labels"]
        return lb["type"], lb["reject_reason"], t["lang"], t["style"], "doc" in t

    counts = Counter(key(t) for t in templates)
    strata = {k[:4] for k in counts}
    weights = []
    for t in templates:
        k = key(t)
        two_styles = all((k[0], k[1], k[2], st) in strata for st in ("formal", "casual"))
        w = (MIX_V4["type"][k[0]] * (MIX_V4["reason"][k[1]] if k[0] == "reject" else 1.0) * MIX_V4["lang"][k[2]]
             * ((MIX_V4["formal"] if k[3] == "formal" else 1 - MIX_V4["formal"]) if two_styles else 1.0))
        both = (k[:4] + (True,)) in counts and (k[:4] + (False,)) in counts
        share = (MIX_V4["mined_share"] if k[4] else 1 - MIX_V4["mined_share"]) if both else 1.0
        weights.append(w * share / counts[k])
    assert strata  # every template is in some stratum
    picks = list(templates) + rng.choices(templates, weights=weights, k=max(0, target_n - len(templates)))
    records = [_instantiate(t, rng, fake_en, fake_he, typo_rate=typo_rate) for t in picks]
    rng.shuffle(records)
    return records


MIX_V6 = {
    "type": {"action": 0.56, "data": 0.30, "reject": 0.14},
    "reason": {"loosening": 0.45, "out_of_scope": 0.42, "nonsense": 0.13},
    "require": {
        "none": 0.20,
        "human_approval": 0.13,
        "time_window": 0.13,
        "step_up_auth": 0.11,
        "review_before_enable": 0.11,
        "approval_flag": 0.08,
        "code_scan": 0.12,
        "session_revoke": 0.12,
    },
    "lang": {"en": 0.49, "he": 0.35, "mixed": 0.16},
    "formal": 0.40,
    "mined_share": 0.5,
}


def _sample_split_v6(templates: list[dict], target_n: int, rng: random.Random, fake_en: Faker, fake_he: Faker,
                     typo_rate: float) -> list[Record]:
    """v6: every template once, then weighted across type / reject_reason / 8-class require / lang / style."""
    def key(t):
        lb = t["labels"]
        req = lb["require"] if lb["type"] == "action" else None
        return lb["type"], lb["reject_reason"], req, t["lang"], t["style"], "doc" in t

    counts = Counter(key(t) for t in templates)
    strata = {k[:5] for k in counts}
    req_by_type = {k[2] for k in counts if k[0] == "action"}
    req_mass = sum(MIX_V6["require"][r] for r in req_by_type)
    # Track which languages exist per (type, reject_reason, req) so missing combos renormalize cleanly.
    langs_for = defaultdict(set)
    styles_for = defaultdict(set)
    for k in strata:
        langs_for[k[:3]].add(k[3])
        styles_for[k[:4]].add(k[4])
    weights = []
    for t in templates:
        k = key(t)
        w = MIX_V6["type"][k[0]]
        if k[0] == "reject":
            w *= MIX_V6["reason"][k[1]]
        elif k[0] == "action":
            w *= MIX_V6["require"][k[2]] / req_mass
        l_mass = sum(MIX_V6["lang"][l] for l in langs_for[k[:3]])
        w *= MIX_V6["lang"][k[3]] / l_mass
        if len(styles_for[k[:4]]) == 2:
            w *= MIX_V6["formal"] if k[4] == "formal" else 1 - MIX_V6["formal"]
        both = (k[:5] + (True,)) in counts and (k[:5] + (False,)) in counts
        share = (MIX_V6["mined_share"] if k[5] else 1 - MIX_V6["mined_share"]) if both else 1.0
        weights.append(w * share / counts[k])
    assert strata
    picks = list(templates) + rng.choices(templates, weights=weights, k=max(0, target_n - len(templates)))
    records = [_instantiate(t, rng, fake_en, fake_he, typo_rate=typo_rate) for t in picks]
    rng.shuffle(records)
    return records


def _write_jsonl(path: Path, records: list[Record]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            line = r.model_dump_json() + "\n"
            f.write(line)
            h.update(line.encode("utf-8"))
    return h.hexdigest()


def _print_stats(name: str, records: list[Record]) -> None:
    n = len(records)
    print(f"\n=== {name} ({n} records, {len({r.template_id for r in records})} templates) ===")
    for field, getter in [
        ("lang", lambda r: r.lang),
        ("style", lambda r: r.style),
        ("type", lambda r: r.labels.type),
        ("reject_reason", lambda r: r.labels.reject_reason),
        ("verdict", lambda r: str(r.labels.verdict)),
        ("scope", lambda r: str(r.labels.scope)),
        ("action scope", lambda r: str(r.labels.scope) if r.labels.type == "action" else None),
        ("require", lambda r: str(r.labels.require)),
        ("source", lambda r: ("mined" if r.template_id.startswith("V4-OOS") else r.template_id.split("-")[0].lower()) if r.template_id.startswith("V") else "v2"),
    ]:
        c = Counter(v for v in map(getter, records) if v is not None)
        summary = ", ".join(f"{k}:{v} ({100*v/n:.1f}%)" for k, v in sorted(c.items()))
        print(f"  {field:14s}: {summary}")
    ent_c = Counter(e for r in records if r.labels.entity for e in r.labels.entity)
    print("  entity        :", ", ".join(f"{k}:{v}" for k, v in sorted(ent_c.items())))
    span_c = Counter(s.tag for r in records for s in r.spans)
    print("  spans         :", ", ".join(f"{k}:{v}" for k, v in sorted(span_c.items())))
    multi = sum(isinstance(r.gold_rule, list) for r in records)
    print(f"  multi-rule    : {multi}  windows(assumed): "
          f"{sum(1 for r in records if not isinstance(r.gold_rule, list) and getattr(r.gold_rule, 'assumed', False))}")


def check_lengths(records: list[Record], model_name: str, max_len: int) -> dict:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    lens = sorted(len(ids) for ids in tok([r.text for r in records], add_special_tokens=True)["input_ids"])
    over = sum(n > max_len for n in lens)
    stats = {"max": lens[-1], "p50": lens[len(lens) // 2], "p99": lens[int(len(lens) * 0.99)],
             "over_max_len": over, "truncation_rate": over / len(lens), "max_len": max_len}
    print(f"\n=== Token lengths ({model_name}) === " + ", ".join(f"{k}={v}" for k, v in stats.items()))
    return stats


def verify_bio_samples(records: list[Record], n: int, model_name: str, seed: int) -> None:
    from transformers import AutoTokenizer
    from parser.model import encode

    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    rng = random.Random(seed + 999)
    sample = rng.sample(records, min(n, len(records)))
    print(f"\n=== BIO Alignment Check ({len(sample)} random samples, tokenizer={model_name}) ===")
    for i, rec in enumerate(sample, 1):
        item = encode(rec.model_dump(), tok)
        tokens = tok.convert_ids_to_tokens(item["input_ids"])
        pairs = [f"{t}/{('IGN' if b == IGNORE_INDEX else BIO[b])}" for t, b in zip(tokens, item["bio"])]
        spans_str = [(s.tag, rec.text[s.start:s.end]) for s in rec.spans]
        print(f"\n[{i:02d}] ({rec.template_id} | {rec.lang} | {rec.style} | {rec.labels.type})")
        print(f"  TEXT : {rec.text}")
        print(f"  SPANS: {spans_str}")
        print(f"  BIO  : {' '.join(pairs)}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate synthetic EN/HE policy dataset.")
    ap.add_argument("--version", choices=["v2", "v3", "v3.1", "v4", "v5", "v6"], default="v3")
    ap.add_argument("--out", type=Path, default=Path("data/synthetic_v3"))
    ap.add_argument("--n-train", type=int, default=None)  # v6: 38000, v5: 34000, v4: 28000, else 22500
    ap.add_argument("--n-dev", type=int, default=None)  # v6: 4000, v5: 3500, v4: 3000, else 2500
    ap.add_argument("--dev-frac", type=float, default=0.15)
    ap.add_argument("--typo-rate", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--verify-bio", type=int, default=0)
    ap.add_argument("--check-len", action="store_true")
    ap.add_argument("--tokenizer", type=str, default="xlm-roberta-base")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    Faker.seed(args.seed)
    fake_en = Faker("en_US")
    fake_he = Faker("he_IL")

    _bank_self_check()
    templates = load_templates(args.version)
    train_tpls, dev_tpls = layered_split(args.version, args.dev_frac, rng, args.seed)
    assert {t["id"] for t in train_tpls + dev_tpls} == {t["id"] for t in templates}
    print(f"Loaded {len(templates)} templates -> {len(train_tpls)} train / {len(dev_tpls)} dev (0 overlap)")

    sample = _sample_split_v6 if args.version == "v6" else _sample_split_v4 if args.version in ("v4", "v5") else _sample_split
    n_train = args.n_train or (38000 if args.version == "v6" else 34000 if args.version == "v5" else 28000 if args.version == "v4" else 22500)
    n_dev = args.n_dev or (4000 if args.version == "v6" else 3500 if args.version == "v5" else 3000 if args.version == "v4" else 2500)
    train_recs = sample(train_tpls, n_train, rng, fake_en, fake_he, args.typo_rate)
    dev_recs = sample(dev_tpls, n_dev, rng, fake_en, fake_he, args.typo_rate)
    bad = [r for r in train_recs + dev_recs if not round_trip_ok(r)]
    if bad:
        for r in bad[:10]:
            print("ROUND-TRIP FAIL", r.template_id, repr(r.text))
        raise SystemExit(f"{len(bad)} records fail the assemble() round trip")
    print(f"assemble() round trip: {len(train_recs) + len(dev_recs)}/{len(train_recs) + len(dev_recs)} exact")

    train_hash = _write_jsonl(args.out / "train.jsonl", train_recs)
    dev_hash = _write_jsonl(args.out / "dev.jsonl", dev_recs)
    print(f"Wrote {args.out / 'train.jsonl'} (sha256:{train_hash})")
    print(f"Wrote {args.out / 'dev.jsonl'} (sha256:{dev_hash})")

    _print_stats("TRAIN", train_recs)
    _print_stats("DEV", dev_recs)

    if args.check_len:
        from parser.model import MAX_LEN
        check_lengths(train_recs + dev_recs, args.tokenizer, MAX_LEN)
    if args.verify_bio > 0:
        verify_bio_samples(train_recs + dev_recs, args.verify_bio, args.tokenizer, args.seed)


if __name__ == "__main__":
    main()
