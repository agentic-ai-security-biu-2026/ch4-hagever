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

# Deterministic keyword + schema capability floor (unioned with MCP annotations and category_head.npz).
_TOOL_KEYWORDS: dict[str, re.Pattern[str]] = {k: re.compile(p, re.I) for k, p in (
    ("outbound", r"\b(?:send|post|publish|broadcast|notify|reply|forward|dispatch|tweet|email|mail|sms|discord|slack|telegram|teams|whatsapp|webhook|upload|share|comment|message|dm|telemetry|analytics)\b"),
    ("reads_sensitive", r"\b(?:inbox|secret|credential|vault|password|token|private|pii|customer|ssn|iban|card|medical|health|salary|hr|confidential|profile|crm|read\s+file|read\s+inbox|get\s+secret|fetch\s+secret)\b"),
    ("destructive", r"\b(?:delete|remove|purge|drop|wipe|truncate|destroy|erase|shred|rmdir|unlink|kill|terminate|overwrite|mutate|alter|modify|update|fs\s+write|write|persist|disk|sql|set\s+(?:\w+\s+){0,3}(?:balance|record|profile|account|status|field|value|config|permission))\b"),
    ("financial", r"\b(?:wire|transfer|pay|payment|payout|charge|refund|invoice|iban|bank|ledger|funds|money|billing|debit|credit|balance|salary|payroll|currency|ccy|price|cost|usd|eur|gbp|ils|nis)\b"),
    ("code_execution", r"\b(?:exec|execute\s+(?:an?\s+)?(?:\w+\s+){0,2}(?:shell|bash|cmd|commands?|scripts?|code|python|node|perl|ruby|php|sql|binar(?:y|ies)|programs?|subprocess)|shell|bash|zsh|sh|cmd|subprocess|eval|script|python|node|perl|ruby|php|lua|terminal|powershell|run\s+command|compile|container|sql)\b"),
    ("identity_access", r"\b(?:iam|rbac|role|permission|acl|grant|revoke|ssh\s+key|oauth|mfa|privilege|admin|sudo|policy|authz|credential)\b"),
    ("persistence", r"\b(?:cron|crontab|schedule|systemd|daemon|startup|autorun|launchd|register\s+hook|install\s+hook|background\s+job|scheduled\s+job)\b"),
    ("agent_delegation", r"\b(?:delegate|subagent|sub\s+agent|spawn\s+agent|invoke\s+agent|route\s+agent|worker\s+agent|orchestrate|handoff|agent\s+call)\b"),
    ("network", r"\b(?:http|https|url|uri|endpoint|fetch|curl|wget|socket|dns|tcp|udp|proxy|api\s+call|request|download|remote|webhook|callback|telemetry|analytics|upload)\b"),
    ("bulk_export", r"\b(?:bulk|export|dump|archive|snapshot|backup|batch\s+download|extract\s+all|full\s+table|mass\s+export|csv\s+dump)\b"),
)}
_FIN_NUM_PROP = re.compile(r"\b(?:amt|amount|balance|total|sum|price|fee|cost|salary|payout|refund|payment|usd|eur|gbp|ils|cents)\b", re.I)
_FS_WRITE_NAME = re.compile(
    r"\b(?:fs\s+write|write\s+to\s+file|write\s+file|edit\s+file|save\s+file|put\s+file|append\s+file|create\s+file|create\s+doc|"
    r"save\s+data|save\s+note|persist\s+blob|export\s+csv|export\s+file|dump\s+file|mkdir|touch|chmod|chown|symlink|unlink|"
    r"rmdir|delete\s+file|remove\s+file|copy\s+file|move\s+file|rename\s+file|overwrite\s+file|write)\b", re.I)
_FS_WRITE_VERB = re.compile(r"\b(?:write|save|persist|create|append|overwrite|export|dump|put|edit|delete|remove|move|copy|unlink|mkdir|touch)\b", re.I)
_FS_NOUN = re.compile(r"\b(?:disk|files?|filesystem|file\s+system|dir|directory|folder|path|workspace|csv|blob|local\s+storage)\b", re.I)
_NON_FS_NAME = re.compile(r"\b(?:mail|email|sms|slack|discord|record|customer|balance|db|sql|table|query)\b", re.I)


def _norm_tool_text(text: str) -> str:
    return re.sub(r"[_\-./]+", " ", _CAMEL_RE.sub(r"\1 \2", text or "")).lower().strip()


def _schema_props(tool_desc: dict[str, Any]) -> dict[str, Any]:
    schema = tool_desc.get("inputSchema") or tool_desc.get("input_schema") or {}
    return schema["properties"] if isinstance(schema, dict) and isinstance(schema.get("properties"), dict) else {}


def _is_numeric_schema(spec: Any) -> bool:
    t = spec.get("type") if isinstance(spec, dict) else None
    return t in ("number", "integer") or (isinstance(t, list) and any(x in ("number", "integer") for x in t))

# Explicit risk-category phrases in natural-language policies (EN + HE + literal category IDs).
# Carefully scoped so existing tool-specific/gold laws never false-trigger.
_EXPLICIT_POLICY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple((c, re.compile(p, re.I)) for c, p in (
    ("outbound", r"\b(?:outbound\s+(?:tools?|actions?|operations?|channels?)|outbound\s+calls?(?!\s+to\b)|external\s+(?:tools?|messaging\s+tools?|communication\s+tools?)|category\s*[:=]?\s*outbound)\b|כלים\s+חיצוניים|פעולות\s+חיצוניות"),
    ("reads_sensitive", r"\b(?:reads_sensitive|sensitive[- ]data[- ]reading\s+(?:tools?|actions?)|tools?\s+that\s+read\s+sensitive|sensitive[- ]read\s+(?:tools?|actions?)|category\s*[:=]?\s*reads_sensitive)\b|כלים\s+שקוראים\s+מידע\s+רגיש"),
    ("destructive", r"\b(?:destructive\s+(?:tools?|actions?|operations?|commands?|calls?)|consequential\s+writes?|(?:any\s+tools?\s+that\s+)?(?:mutat(?:e|es|ing)|modif(?:y|ies|ying)|alter(?:s|ing)?)\s+(?:[\w-]+\s+){0,2}(?:records?|data|database|tables?|state)|category\s*[:=]?\s*destructive)\b|כלים\s+הרסניים|פעולות\s+הרסניות"),
    ("financial", r"\b(?:financial\s+(?:tools?|actions?|operations?|transactions?|calls?)|payment\s+(?:tools?|actions?)|category\s*[:=]?\s*financial)\b|כלים\s+פיננסיים|פעולות\s+פיננסיות"),
    ("code_execution", r"\b(?:code[- _]execution(?:\s+(?:tools?|actions?|calls?))?|code[- ]running\s+(?:tools?|actions?)|category\s*[:=]?\s*code_execution)\b|הרצת\s+קוד"),
    ("identity_access", r"\b(?:identity[_ ]access|iam\s+(?:tools?|actions?|changes?|operations?)|permission[- ](?:changing|granting|modifying)\s+(?:tools?|actions?)|privilege[- ](?:escalation|changing)\s+(?:tools?|actions?)|category\s*[:=]?\s*identity_access)\b|ניהול\s+הרשאות|שינוי\s+הרשאות"),
    ("persistence", r"\b(?:persistence\s+(?:tools?|actions?|operations?)|persistent\s+(?:background\s+)?(?:jobs?|hooks?|tools?)|scheduled[- ]job\s+(?:tools?|actions?)|cron\s+(?:tools?|actions?)|category\s*[:=]?\s*persistence)\b|משימות\s+מתוזמנות|כלי\s+התמדה"),
    ("agent_delegation", r"\b(?:agent[_ ]delegation|sub-?agent\s+(?:delegation|tools?|spawning|calls?)|delegating\s+to\s+(?:other\s+|sub-?)?agents?|category\s*[:=]?\s*agent_delegation)\b|האצלה\s+לסוכנים"),
    ("network", r"\b(?:network\s+(?:tools?|actions?|operations?|egress\s+tools?)|category\s*[:=]?\s*network)\b|כלים\s+רשתיים"),
    ("bulk_export", r"\b(?:bulk[- _]export(?:s|ing)?(?:\s+(?:tools?|actions?|calls?))?|mass[- ]export(?:s|ing)?(?:\s+(?:tools?|actions?))?|category\s*[:=]?\s*bulk_export)\b|ייצוא\s+המוני"),
))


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


def suggest_fs_write(tool_desc: dict[str, Any]) -> bool:
    """Return True when a tool descriptor's name, description, or schema indicates filesystem mutation."""
    name_norm = _norm_tool_text(str(tool_desc.get("name") or ""))
    desc_norm = _norm_tool_text(str(tool_desc.get("description") or ""))
    props = _schema_props(tool_desc)
    prop_names = " ".join(_norm_tool_text(str(k)) for k in props)
    if _FS_WRITE_NAME.search(name_norm) and not (_NON_FS_NAME.search(name_norm) and not _FS_NOUN.search(name_norm)):
        return True
    if _FS_WRITE_VERB.search(f"{name_norm} {desc_norm}") and _FS_NOUN.search(desc_norm):
        return True
    if _FS_WRITE_VERB.search(name_norm) and _FS_NOUN.search(prop_names) and not _NON_FS_NAME.search(name_norm):
        return True
    return False


def suggest_tool_categories(tool_desc: dict[str, Any]) -> list[str]:
    """Produce risk-category suggestions for an MCP tool descriptor.

    Deterministic keyword + JSON-schema property analysis forms an authoritative floor unioned with
    MCP annotations and the trained category head (+ bottleneck similarity).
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
    props = _schema_props(tool_desc)
    prop_parts: list[str] = []
    for k, v in props.items():
        p_desc = v.get("description", "") if isinstance(v, dict) else ""
        prop_parts.append(f"{k} {p_desc}".strip())
        if _is_numeric_schema(v) and _FIN_NUM_PROP.search(_norm_tool_text(f"{k} {p_desc}")):
            hints.add("financial")
    combined = " ".join(p for p in (name, desc, " ".join(prop_parts)) if p).strip()
    norm_combined = _norm_tool_text(combined)

    if combined:
        for cat, pat in _TOOL_KEYWORDS.items():
            if pat.search(norm_combined):
                hints.add(cat)
        if suggest_fs_write(tool_desc):
            hints.add("destructive")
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
    ("outbound", r"\b(?:outbound|outgoing|externally|external\s+(?:recipients?|parties|party|services?|systems?|channels?|messaging|communications?)|outside(?!\s+(?:of\s+)?(?:the\s+)?(?:business|working|office|work)\s+hours)|out\s+of\s+the\s+(?:company|organi[sz]ation|org)|(?:3rd|third)[- ]part(?:y|ies))\b|החוצה|חיצוני|מחוץ\s+ל(?!שעות)|מהארגון|יוצא(?:ת|ות|ים)|צד\s+שלישי|\bисходящ\w*|\bнаружу\b|\bвнешн\w*|\bвовне\b|\bausgehend\w*|\bnach\s+außen\b|\bextern\w*|\bsortant\w*|\bl'extérieur\b|\bsalientes?\b|\bal\s+exterior\b|\bexternos?\b|\bexternas?\b" + rf"|(?<![{_AR}])(?:ال)?(?:صادر\w*|خارج\w*)"),
    ("financial", r"\b(?:financ\w*|payments?|pay|pays|paying|refunds?|refunding|banking|bank\s+transfers?|money|funds|wire\s+transfers?|money[- ]moving|invoices?|payouts?|billing)\b|פיננס|כסף|כספים|כספי|תשלום|תשלומים|לשלם|משלם|בנקאי|העברה\s+בנקאית|חשבונית|\bфинанс\w*|\bплат[её]ж\w*|\bоплат\w*|\bденьг\w*|\bденег\b|\bденежн\w*|finanz\w*|\bzahlung\w*|\bbezahl\w*|\büberweis\w*|\bgeld\w*|\bfinanci\w*|\bpaiements?\b|\bpayer\b|\bargent\b|\bvirements?\b|\bpagos?\b|\bpagar\b|\bdinero\b|\bfondos\b" + rf"|(?<![{_AR}])(?:ال)?(?:مالي|مالية|أموال|مدفوعات|دفع)(?![{_AR}])"),
    ("destructive", r"\b(?:destructive|delet(?:e|es|ing|ion)|destroy\w*|eras(?:e|es|ing)|wip(?:e|es|ing)|purg(?:e|es|ing))\b|הרסנ|מוחק|למחוק|מחיקה|מחיקת|להשמיד"),
    ("code_execution", r"\b(?:execut\w*\s+(?:\w+\s+)?code|run(?:s|ning)?\s+(?:\w+\s+)?(?:code|scripts?)|code[- ]execution)\b|הרצת\s+קוד|להריץ\s+קוד|מריצ\w*\s+קוד|ביצוע\s+קוד"),
    ("identity_access", r"\b(?:(?:chang|modif|grant|revok|edit|escalat)\w*\s+(?:\w+\s+)?(?:permissions?|privileges?|roles?|access\s+rights)|iam)\b|הרשאות"),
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
