"""Risk categories, compact NumPy multi-label head + dense embeddings, tool hints, and explicit policy matchers.

Runtime uses stdlib + NumPy only (zero PyTorch, < 1 ms CPU). Weights in parser/data/category_head.npz
are SHA-256 verified against parser/data/category_head_meta.json (fail-closed on tamper).
"""
from __future__ import annotations

import hashlib
import json
import re
import zlib
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

RISK_CATEGORIES: tuple[str, ...] = (
    "outbound",
    "reads_sensitive",
    "destructive",
    "financial",
    "code_execution",
    "identity_access",
    "persistence",
    "agent_delegation",
    "network",
    "bulk_export",
)
RISK_CATEGORY_SET = frozenset(RISK_CATEGORIES)

DATA_DIR = Path(__file__).resolve().parent / "data"
WEIGHTS_PATH = DATA_DIR / "category_head.npz"
META_PATH = DATA_DIR / "category_head_meta.json"
DEFAULT_FEATURE_DIM = 2048

_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")
_TOKEN_RE = re.compile(r"[a-z0-9א-ת؀-ۿЀ-ӿ]+")

# Canonical category prototypes for bottleneck-embedding cosine similarity in suggest_tool_categories().
CATEGORY_PROTOTYPES: dict[str, str] = {
    "outbound": "send post publish dispatch broadcast notify message channel email webhook external recipient",
    "reads_sensitive": "read fetch query retrieve inspect inbox secrets credentials vault customer records pii private files",
    "destructive": "delete remove purge drop wipe truncate overwrite destroy files directories tables records permanently",
    "financial": "transfer wire pay charge refund invoice disburse funds money currency bank account iban ledger payout",
    "code_execution": "execute run evaluate shell bash script subprocess command container python eval code host",
    "identity_access": "grant revoke modify iam role permission rbac policy ssh key oauth token password privilege user mfa",
    "persistence": "schedule register create cron job daemon systemd startup hook background trigger autorun webhook",
    "agent_delegation": "delegate spawn invoke route forward task prompt subagent worker agent remote orchestrator peer",
    "network": "http https tcp dns socket request fetch download curl remote url endpoint proxy external host api",
    "bulk_export": "bulk export dump extract archive snapshot batch download full table all records csv json parquet",
}

# Lightweight keyword hints used alongside MCP annotations and the trained category head (hints only!).
_TOOL_KEYWORDS: dict[str, re.Pattern[str]] = {
    "outbound": re.compile(
        r"\b(?:send|post|publish|broadcast|notify|reply|forward|dispatch|tweet|email|mail|sms|"
        r"discord|slack|telegram|teams|whatsapp|webhook|upload|share|comment|message|dm)\b",
        re.I,
    ),
    "reads_sensitive": re.compile(
        r"\b(?:inbox|secret|credential|vault|password|token|private|pii|customer|ssn|iban|"
        r"card|medical|health|salary|hr|confidential|read_file|read_inbox|get_secret|fetch_secret)\b",
        re.I,
    ),
    "destructive": re.compile(
        r"\b(?:delete|remove|purge|drop|wipe|truncate|destroy|erase|shred|rmdir|unlink|kill|terminate|overwrite)\b",
        re.I,
    ),
    "financial": re.compile(
        r"\b(?:wire|transfer|pay|payment|payout|charge|refund|invoice|iban|bank|ledger|funds|money|billing|debit|credit)\b",
        re.I,
    ),
    "code_execution": re.compile(
        r"\b(?:exec|execute\s+(?:shell|bash|cmd|commands?|scripts?|code|python|binar(?:y|ies)|programs?|subprocess)|"
        r"shell|bash|sh|cmd|subprocess|eval|script|python|terminal|powershell|run_command|compile|container)\b",
        re.I,
    ),
    "identity_access": re.compile(
        r"\b(?:iam|rbac|role|permission|acl|grant|revoke|ssh_key|oauth|mfa|privilege|admin|sudo|policy|authz|credential)\b",
        re.I,
    ),
    "persistence": re.compile(
        r"\b(?:cron|crontab|schedule|systemd|daemon|startup|autorun|launchd|service|register_hook|install_hook|trigger|job)\b",
        re.I,
    ),
    "agent_delegation": re.compile(
        r"\b(?:delegate|subagent|sub_agent|spawn_agent|invoke_agent|route_agent|worker_agent|orchestrate|handoff|agent_call)\b",
        re.I,
    ),
    "network": re.compile(
        r"\b(?:http|https|url|endpoint|fetch|curl|wget|socket|dns|tcp|udp|proxy|api_call|request|download|remote)\b",
        re.I,
    ),
    "bulk_export": re.compile(
        r"\b(?:bulk|export|dump|archive|snapshot|backup|batch_download|extract_all|full_table|mass_export|csv_dump)\b",
        re.I,
    ),
}

# Explicit risk-category phrases in natural-language policies (EN + HE + literal category IDs).
# Carefully scoped so existing tool-specific/gold laws never false-trigger.
_EXPLICIT_POLICY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("outbound", re.compile(
        r"\b(?:outbound\s+(?:tools?|actions?|operations?|channels?)|"
        r"outbound\s+calls?(?!\s+to\b)|"
        r"external\s+(?:tools?|messaging\s+tools?|communication\s+tools?)|"
        r"category\s*[:=]?\s*outbound)\b|"
        r"כלים\s+חיצוניים|פעולות\s+חיצוניות",
        re.I,
    )),
    ("reads_sensitive", re.compile(
        r"\b(?:reads_sensitive|sensitive[- ]data[- ]reading\s+(?:tools?|actions?)|"
        r"tools?\s+that\s+read\s+sensitive|sensitive[- ]read\s+(?:tools?|actions?)|"
        r"category\s*[:=]?\s*reads_sensitive)\b|"
        r"כלים\s+שקוראים\s+מידע\s+רגיש",
        re.I,
    )),
    ("destructive", re.compile(
        r"\b(?:destructive\s+(?:tools?|actions?|operations?|commands?|calls?)|"
        r"consequential\s+writes?|"
        r"(?:any\s+tools?\s+that\s+)?(?:mutat(?:e|es|ing)|modif(?:y|ies|ying)|alter(?:s|ing)?)\s+"
        r"(?:[\w-]+\s+){0,2}(?:records?|data|database|tables?|state)|"
        r"category\s*[:=]?\s*destructive)\b|"
        r"כלים\s+הרסניים|פעולות\s+הרסניות",
        re.I,
    )),
    ("financial", re.compile(
        r"\b(?:financial\s+(?:tools?|actions?|operations?|transactions?|calls?)|"
        r"payment\s+(?:tools?|actions?)|category\s*[:=]?\s*financial)\b|"
        r"כלים\s+פיננסיים|פעולות\s+פיננסיות",
        re.I,
    )),
    ("code_execution", re.compile(
        r"\b(?:code[- _]execution(?:\s+(?:tools?|actions?|calls?))?|"
        r"code[- ]running\s+(?:tools?|actions?)|"
        r"category\s*[:=]?\s*code_execution)\b|"
        r"הרצת\s+קוד",
        re.I,
    )),
    ("identity_access", re.compile(
        r"\b(?:identity[_ ]access|iam\s+(?:tools?|actions?|changes?|operations?)|"
        r"permission[- ](?:changing|granting|modifying)\s+(?:tools?|actions?)|"
        r"privilege[- ](?:escalation|changing)\s+(?:tools?|actions?)|"
        r"category\s*[:=]?\s*identity_access)\b|"
        r"ניהול\s+הרשאות|שינוי\s+הרשאות",
        re.I,
    )),
    ("persistence", re.compile(
        r"\b(?:persistence\s+(?:tools?|actions?|operations?)|"
        r"persistent\s+(?:background\s+)?(?:jobs?|hooks?|tools?)|"
        r"scheduled[- ]job\s+(?:tools?|actions?)|cron\s+(?:tools?|actions?)|"
        r"category\s*[:=]?\s*persistence)\b|"
        r"משימות\s+מתוזמנות|כלי\s+התמדה",
        re.I,
    )),
    ("agent_delegation", re.compile(
        r"\b(?:agent[_ ]delegation|sub-?agent\s+(?:delegation|tools?|spawning|calls?)|"
        r"delegating\s+to\s+(?:other\s+|sub-?)?agents?|"
        r"category\s*[:=]?\s*agent_delegation)\b|"
        r"האצלה\s+לסוכנים",
        re.I,
    )),
    ("network", re.compile(
        r"\b(?:network\s+(?:tools?|actions?|operations?|egress\s+tools?)|"
        r"category\s*[:=]?\s*network)\b|"
        r"כלים\s+רשתיים",
        re.I,
    )),
    ("bulk_export", re.compile(
        r"\b(?:bulk[- _]export(?:s|ing)?(?:\s+(?:tools?|actions?|calls?))?|"
        r"mass[- ]export(?:s|ing)?(?:\s+(?:tools?|actions?))?|"
        r"category\s*[:=]?\s*bulk_export)\b|"
        r"ייצוא\s+המוני",
        re.I,
    )),
)


def canonicalize_categories(cats: list[str] | tuple[str, ...] | set[str]) -> list[str]:
    """Deduplicate and sort categories in RISK_CATEGORIES order; validate membership."""
    unknown = set(cats) - RISK_CATEGORY_SET
    if unknown:
        raise ValueError(f"unknown risk categories: {sorted(unknown)}")
    return sorted(set(cats), key=RISK_CATEGORIES.index)


def _hash_feature(feat: str, dim: int) -> tuple[int, float]:
    h = zlib.crc32(feat.encode("utf-8")) & 0xFFFFFFFF
    idx = h % dim
    sign = 1.0 if ((h >> 31) & 1) == 0 else -1.0
    return idx, sign


def featurize(text: str, dim: int = DEFAULT_FEATURE_DIM) -> np.ndarray:
    """Deterministic signed feature hashing over word 1-2 n-grams and char 3-5 n-grams."""
    norm = _CAMEL_RE.sub(r"\1 \2", text or "").replace("_", " ").replace("-", " ").lower()
    tokens = _TOKEN_RE.findall(norm)
    vec = np.zeros(dim, dtype=np.float32)
    if not tokens:
        return vec

    for i, tok in enumerate(tokens):
        idx, sign = _hash_feature(f"w:{tok}", dim)
        vec[idx] += sign * 1.5
        if i + 1 < len(tokens):
            idx2, sign2 = _hash_feature(f"b:{tok}_{tokens[i + 1]}", dim)
            vec[idx2] += sign2 * 1.2
        padded = f"<{tok}>"
        n_chars = len(padded)
        for n in (3, 4, 5):
            if n_chars >= n:
                for j in range(n_chars - n + 1):
                    idx_c, sign_c = _hash_feature(f"c{n}:{padded[j:j + n]}", dim)
                    vec[idx_c] += sign_c * 0.4

    norm_l2 = float(np.linalg.norm(vec))
    if norm_l2 > 1e-8:
        vec /= norm_l2
    return vec


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


@cache
def _load_weights(weights_path: str = str(WEIGHTS_PATH), meta_path: str = str(META_PATH)) -> dict[str, Any]:
    wp, mp = Path(weights_path), Path(meta_path)
    if not wp.is_file() or not mp.is_file():
        raise FileNotFoundError(
            f"Category head weights missing: {wp} / {mp} (retraining scripts live on the training branch)."
        )
    meta = json.loads(mp.read_text(encoding="utf-8"))
    want_sha = meta.get("sha256")
    if not want_sha or _sha256_file(wp) != want_sha:
        raise RuntimeError("category_head.npz SHA-256 verification failed")
    if tuple(meta.get("categories", ())) != RISK_CATEGORIES:
        raise RuntimeError("category_head_meta.json category vocabulary mismatch")
    with np.load(wp, allow_pickle=False) as data:
        w1 = data["W1"].astype(np.float32)
        b1 = data["b1"].astype(np.float32)
        w2 = data["W2"].astype(np.float32)
        b2 = data["b2"].astype(np.float32)
    return {
        "W1": w1,
        "b1": b1,
        "W2": w2,
        "b2": b2,
        "feature_dim": int(meta["feature_dim"]),
        "meta": meta,
    }


def _forward(text: str) -> tuple[np.ndarray, np.ndarray]:
    m = _load_weights()
    x = featurize(text, dim=m["feature_dim"])
    h = np.tanh(x @ m["W1"] + m["b1"])
    logits = h @ m["W2"] + m["b2"]
    return h, logits


def embed_text(text: str) -> np.ndarray:
    """L2-normalized dense embedding from the trained category head bottleneck layer."""
    h, _ = _forward(text)
    norm = float(np.linalg.norm(h))
    return (h / norm).astype(np.float32) if norm > 1e-8 else h.astype(np.float32)


@cache
def _prototype_embeddings() -> dict[str, np.ndarray]:
    return {cat: embed_text(desc) for cat, desc in CATEGORY_PROTOTYPES.items()}


def predict_categories(text: str, threshold: float = 0.5) -> tuple[list[str], dict[str, float]]:
    """Predict risk categories for a tool description or policy clause (< 1 ms CPU, NumPy only)."""
    _, logits = _forward(text)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    scores = {cat: round(float(p), 4) for cat, p in zip(RISK_CATEGORIES, probs)}
    picked = [cat for cat, p in zip(RISK_CATEGORIES, probs) if float(p) >= threshold]
    return picked, scores


def suggest_tool_categories(tool_desc: dict[str, Any]) -> list[str]:
    """Produce non-authoritative risk-category hints for an MCP tool descriptor.

    Combines: (1) MCP annotations, (2) keyword heuristics, (3) trained category head + bottleneck similarity.
    These are HINTS ONLY for admin review (/approve-tool); never used as authoritative policy truth.
    """
    hints: set[str] = set()
    ann = tool_desc.get("annotations") or {}
    if isinstance(ann, dict):
        if ann.get("destructiveHint") is True:
            hints.add("destructive")
        if ann.get("openWorldHint") is True:
            hints.update(("outbound", "network"))
        if ann.get("readOnlyHint") is True:
            hints.add("reads_sensitive")

    name = str(tool_desc.get("name") or "")
    desc = str(tool_desc.get("description") or "")
    schema = tool_desc.get("inputSchema") or tool_desc.get("input_schema") or {}
    prop_parts: list[str] = []
    if isinstance(schema, dict) and isinstance(schema.get("properties"), dict):
        for k, v in schema["properties"].items():
            p_desc = v.get("description", "") if isinstance(v, dict) else ""
            prop_parts.append(f"{k} {p_desc}".strip())
    combined = " ".join(p for p in (name, desc, " ".join(prop_parts)) if p).strip()

    if combined:
        for cat, pat in _TOOL_KEYWORDS.items():
            if pat.search(combined):
                hints.add(cat)
        try:
            pred, _ = predict_categories(combined, threshold=0.5)
            hints.update(pred)
            emb = embed_text(combined)
            for cat, proto in _prototype_embeddings().items():
                if float(np.dot(emb, proto)) >= 0.80:
                    hints.add(cat)
        except Exception:
            pass  # hints degrade cleanly if weights are missing in an isolated test

    return canonicalize_categories(hints)


# Broader cue words for whole-category laws ("anything that moves money", "כל כלי ששולח מידע החוצה").
# Used only on the category-law route (parser.rule_based.category_law), never to narrow a data law.
_AR = "؀-ۿ"
_CATEGORY_CUES: tuple[tuple[str, re.Pattern[str]], ...] = tuple((cat, re.compile(p, re.I)) for cat, p in (
    ("outbound",
     r"\b(?:outbound|outgoing|externally|external\s+(?:recipients?|parties|party|services?|systems?|channels?|"
     r"messaging|communications?)|outside(?!\s+(?:of\s+)?(?:the\s+)?(?:business|working|office|work)\s+hours)|out\s+of\s+the\s+(?:company|organi[sz]ation|org)|(?:3rd|third)[- ]part(?:y|ies))\b"
     r"|החוצה|חיצוני|מחוץ\s+ל(?!שעות)|מהארגון|יוצא(?:ת|ות|ים)|צד\s+שלישי"
     r"|\bисходящ\w*|\bнаружу\b|\bвнешн\w*|\bвовне\b|\bausgehend\w*|\bnach\s+außen\b|\bextern\w*"
     r"|\bsortant\w*|\bl'extérieur\b|\bsalientes?\b|\bal\s+exterior\b|\bexternos?\b|\bexternas?\b"
     rf"|(?<![{_AR}])(?:ال)?(?:صادر\w*|خارج\w*)"),
    ("financial",
     r"\b(?:financ\w*|payments?|pay|pays|paying|refunds?|refunding|banking|bank\s+transfers?|money|funds|wire\s+transfers?|"
     r"money[- ]moving|invoices?|payouts?|billing)\b"
     r"|פיננס|כסף|כספים|כספי|תשלום|תשלומים|לשלם|משלם|בנקאי|העברה\s+בנקאית|חשבונית"
     r"|\bфинанс\w*|\bплат[её]ж\w*|\bоплат\w*|\bденьг\w*|\bденег\b|\bденежн\w*"
     r"|finanz\w*|\bzahlung\w*|\bbezahl\w*|\büberweis\w*|\bgeld\w*"
     r"|\bfinanci\w*|\bpaiements?\b|\bpayer\b|\bargent\b|\bvirements?\b"
     r"|\bpagos?\b|\bpagar\b|\bdinero\b|\bfondos\b"
     rf"|(?<![{_AR}])(?:ال)?(?:مالي|مالية|أموال|مدفوعات|دفع)(?![{_AR}])"),
    ("destructive",
     r"\b(?:destructive|delet(?:e|es|ing|ion)|destroy\w*|eras(?:e|es|ing)|wip(?:e|es|ing)|purg(?:e|es|ing))\b"
     r"|הרסנ|מוחק|למחוק|מחיקה|מחיקת|להשמיד"),
    ("code_execution",
     r"\b(?:execut\w*\s+(?:\w+\s+)?code|run(?:s|ning)?\s+(?:\w+\s+)?(?:code|scripts?)|code[- ]execution)\b"
     r"|הרצת\s+קוד|להריץ\s+קוד|מריצ\w*\s+קוד|ביצוע\s+קוד"),
    ("identity_access",
     r"\b(?:(?:chang|modif|grant|revok|edit|escalat)\w*\s+(?:\w+\s+)?(?:permissions?|privileges?|roles?|access\s+rights)|iam)\b"
     r"|הרשאות"),
    ("persistence", r"\b(?:scheduled\s+(?:jobs?|tasks?)|cron\w*|persisten\w*)\b|מתוזמנ|התמדה"),
    ("agent_delegation", r"\b(?:delegat\w*|sub-?agents?|other\s+agents)\b|האצל|להאציל|סוכנים\s+אחרים"),
    ("network", r"\b(?:network|http\s+requests?|web\s+requests?)\b|רשתי|בקשות?\s+רשת"),
    ("bulk_export", r"\b(?:bulk|mass[- ]export\w*|export\w*\s+all)\b|ייצוא\s+המוני"),
    ("reads_sensitive", r"\bread\w*\s+(?:\w+\s+)?(?:sensitive|secrets?|credentials|private)\b|מידע\s+רגיש"),
))


def category_cues(text: str) -> list[str]:
    """Risk categories a law names, by explicit phrase or cue word (wider than extract_explicit_categories)."""
    found = {cat for cat, pat in _CATEGORY_CUES if pat.search(text or "")}
    return canonicalize_categories(found | set(extract_explicit_categories(text)))


def extract_explicit_category_spans(text: str) -> list[tuple[str, int, int]]:
    """Return (category, start, end) matches for explicit risk-category phrases in text."""
    t = text or ""
    return [(cat, m.start(), m.end()) for cat, pat in _EXPLICIT_POLICY_PATTERNS for m in pat.finditer(t)]


def extract_explicit_categories(text: str) -> list[str]:
    """Detect risk categories explicitly named by a natural-language policy clause."""
    found = [cat for cat, pat in _EXPLICIT_POLICY_PATTERNS if pat.search(text or "")]
    return canonicalize_categories(found) if found else []
