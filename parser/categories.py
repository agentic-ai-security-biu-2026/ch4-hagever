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

from parser.lang_router import _LEX

RISK_CATEGORIES: tuple[str, ...] = (
    "outbound", "reads_sensitive", "destructive", "financial", "code_execution",
    "identity_access", "persistence", "agent_delegation", "network", "bulk_export",
)
RISK_CATEGORY_SET = frozenset(RISK_CATEGORIES)

DATA_DIR = Path(__file__).resolve().parent / "data"
WEIGHTS_PATH = DATA_DIR / "category_head.npz"
META_PATH = DATA_DIR / "category_head_meta.json"
DEFAULT_FEATURE_DIM = 2048

_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")
_TOKEN_RE = re.compile(r"[a-z0-9א-ת؀-ۿЀ-ӿ]+")

# Canonical category prototypes for bottleneck-embedding cosine similarity in suggest_tool_categories().
CATEGORY_PROTOTYPES: dict[str, str] = dict(_LEX["CATEGORY_PROTOTYPES"])

# Deterministic keyword + schema capability floor (unioned with MCP annotations and category_head.npz).
_TOOL_KEYWORDS: dict[str, re.Pattern[str]] = {
    k: re.compile(p, re.I) for k, p in _LEX["_TOOL_KEYWORDS"].items()
}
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
_EXPLICIT_POLICY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (c, re.compile(p, re.I)) for c, p in _LEX["_EXPLICIT_POLICY_PATTERNS"]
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
    tokens = _TOKEN_RE.findall(_CAMEL_RE.sub(r"\1 \2", text or "").replace("_", " ").replace("-", " ").lower())
    vec = np.zeros(dim, dtype=np.float32)
    for i, tok in enumerate(tokens):
        idx, sign = _hash_feature(f"w:{tok}", dim)
        vec[idx] += sign * 1.5
        if i + 1 < len(tokens):
            idx2, sign2 = _hash_feature(f"b:{tok}_{tokens[i + 1]}", dim)
            vec[idx2] += sign2 * 1.2
        padded = f"<{tok}>"
        for n in (3, 4, 5):
            for j in range(len(padded) - n + 1):
                idx_c, sign_c = _hash_feature(f"c{n}:{padded[j:j + n]}", dim)
                vec[idx_c] += sign_c * 0.4
    norm_l2 = float(np.linalg.norm(vec))
    return vec / norm_l2 if norm_l2 > 1e-8 else vec


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@cache
def _load_weights(weights_path: str = str(WEIGHTS_PATH), meta_path: str = str(META_PATH)) -> dict[str, Any]:
    wp, mp = Path(weights_path), Path(meta_path)
    if not wp.is_file() or not mp.is_file():
        raise FileNotFoundError(f"Category head weights missing: {wp} / {mp} (retraining scripts live on the training branch).")
    meta = json.loads(mp.read_text(encoding="utf-8"))
    want_sha = meta.get("sha256")
    if not want_sha or _sha256_file(wp) != want_sha:
        raise RuntimeError("category_head.npz SHA-256 verification failed")
    if tuple(meta.get("categories", ())) != RISK_CATEGORIES:
        raise RuntimeError("category_head_meta.json category vocabulary mismatch")
    with np.load(wp, allow_pickle=False) as data:
        arrays = {k: data[k].astype(np.float32) for k in ("W1", "b1", "W2", "b2")}
    return {**arrays, "feature_dim": int(meta["feature_dim"]), "meta": meta}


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
    name_norm, desc_norm = _norm_tool_text(str(tool_desc.get("name") or "")), _norm_tool_text(str(tool_desc.get("description") or ""))
    prop_names = " ".join(_norm_tool_text(str(k)) for k in _schema_props(tool_desc))
    return bool(
        (_FS_WRITE_NAME.search(name_norm) and not (_NON_FS_NAME.search(name_norm) and not _FS_NOUN.search(name_norm)))
        or (_FS_WRITE_VERB.search(f"{name_norm} {desc_norm}") and _FS_NOUN.search(desc_norm))
        or (_FS_WRITE_VERB.search(name_norm) and _FS_NOUN.search(prop_names) and not _NON_FS_NAME.search(name_norm))
    )


def suggest_tool_categories(tool_desc: dict[str, Any]) -> list[str]:
    """Produce risk-category suggestions for an MCP tool descriptor.

    Deterministic keyword + JSON-schema property analysis forms an authoritative floor unioned with
    MCP annotations and the trained category head (+ bottleneck similarity).
    """
    hints: set[str] = set()
    ann = tool_desc.get("annotations") or {}
    if isinstance(ann, dict):
        for flag, cats in (("destructiveHint", ("destructive",)), ("openWorldHint", ("outbound", "network")), ("readOnlyHint", ("reads_sensitive",))):
            if ann.get(flag) is True:
                hints.update(cats)

    name, desc, props = str(tool_desc.get("name") or ""), str(tool_desc.get("description") or ""), _schema_props(tool_desc)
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
_CATEGORY_CUES: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (cat, re.compile("|".join(parts), re.I)) for cat, parts in _LEX["_CATEGORY_CUES"].items())


_POSIX_PATH_MASK_RE = re.compile(r"(?<![A-Za-z0-9_:/.-])`?/[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*/?`?")


def category_cues(text: str) -> list[str]:
    """Risk categories a law names, by explicit phrase or cue word (wider than extract_explicit_categories)."""
    masked = _POSIX_PATH_MASK_RE.sub(" ", text or "")
    found = {cat for cat, pat in _CATEGORY_CUES if pat.search(masked)}
    return canonicalize_categories(found | set(extract_explicit_categories(masked)))


def extract_explicit_category_spans(text: str) -> list[tuple[str, int, int]]:
    """Return (category, start, end) matches for explicit risk-category phrases in text."""
    t = text or ""
    return [(cat, m.start(), m.end()) for cat, pat in _EXPLICIT_POLICY_PATTERNS for m in pat.finditer(t)]


def extract_explicit_categories(text: str) -> list[str]:
    """Detect risk categories explicitly named by a natural-language policy clause."""
    return canonicalize_categories([cat for cat, pat in _EXPLICIT_POLICY_PATTERNS if pat.search(text or "")])
