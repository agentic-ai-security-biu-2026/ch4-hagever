"""Signed MCP tool provenance registry (registry.json), quarantine, /approve-tool, and tool resolver.

Fail-closed invariants:
  - Any newly discovered MCP tool starts status="quarantined" with ALL 10 risk categories and is hidden from agents.
  - Any schema/description/annotations change upstream changes schema_hash and immediately RE-QUARANTINES the tool.
  - registry.json is canonical JSON signed with domain-separated HMAC-SHA256; any byte tamper raises TamperError.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import threading
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from enforcer.store import TamperError, _canon, _write_atomic
from parser.categories import (
    RISK_CATEGORIES,
    canonicalize_categories,
    embed_text,
    featurize,
    suggest_tool_categories,
)
from parser.normalize import tool_name
from parser.schema import RiskCategory

_DOMAIN = b"registry:v1:"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


def canonicalize_data_classes(values: list[str] | None) -> list[str]:
    if values is None:
        return []
    if not isinstance(values, list) or any(not isinstance(v, str) for v in values):
        raise ValueError("data_classes must be a list of strings")
    return sorted({v.strip().upper() for v in values if v.strip()})


class ToolRecord(_Model):
    name: str = Field(min_length=1, max_length=128)
    description: str = ""
    input_schema: dict[str, Any] = Field(default_factory=dict)
    annotations: dict[str, Any] = Field(default_factory=dict)
    schema_hash: str = Field(min_length=64, max_length=64)
    status: Literal["quarantined", "approved"] = "quarantined"
    categories: list[RiskCategory] = Field(default_factory=list)
    suggested_categories: list[RiskCategory] = Field(default_factory=list)
    data_classes: list[str] = Field(default_factory=list)
    updated_at: str

    @field_validator("data_classes", mode="before")
    @classmethod
    def _canon_data_classes(cls, v: Any) -> list[str]:
        return canonicalize_data_classes(v)


class SignedRegistry(_Model):
    version: int = 1
    tools: dict[str, ToolRecord] = Field(default_factory=dict)
    hmac_sha256: str


def compute_schema_hash(tool_desc: dict[str, Any]) -> str:
    """Canonical SHA-256 over the tool's upstream MCP contract (name, description, inputSchema, annotations)."""
    body = {
        "name": str(tool_desc.get("name") or "").strip(),
        "description": str(tool_desc.get("description") or ""),
        "inputSchema": tool_desc.get("inputSchema") if "inputSchema" in tool_desc else (tool_desc.get("input_schema") or {}),
        "annotations": tool_desc.get("annotations") or {},
    }
    return hashlib.sha256(_canon(body).encode("utf-8")).hexdigest()


class DroppedSuggestedCategoriesError(Exception):
    """Raised when an approval omits suggested risk categories guarded by an enacted law without acknowledgement."""

    def __init__(self, tool: str, suggested_categories: list[str], dropped_categories: list[str]):
        self.tool = tool
        self.suggested_categories = list(suggested_categories)
        self.dropped_categories = list(dropped_categories)
        super().__init__(
            f"tool '{tool}' approval omits suggested categories {self.dropped_categories} without acknowledgement"
        )


class ToolRegistry:
    """HMAC-SHA256 signed tool provenance store with quarantine & re-quarantine on drift."""

    def __init__(self, path: Path, hmac_key: bytes):
        if not hmac_key:
            raise ValueError("empty HMAC key")
        self.path, self._key, self._lock = Path(path), hmac_key, threading.Lock()
        self._cache_sig: tuple[int, int, int, int, int] | None = None
        self._cache_tools: dict[str, ToolRecord] = {}
        self._cache_hmac: str = ""

    def _sign(self, version: int, tools_dict: dict[str, dict]) -> str:
        msg = _DOMAIN + _canon({"version": version, "tools": tools_dict}).encode("utf-8")
        return hmac.new(self._key, msg, hashlib.sha256).hexdigest()

    def _render(self, tools: dict[str, ToolRecord]) -> str:
        ordered = {k: tools[k].model_dump(mode="json") for k in sorted(tools)}
        return _canon({"version": 1, "tools": ordered, "hmac_sha256": self._sign(1, ordered)})

    def load(self) -> dict[str, ToolRecord]:
        try:
            st = os.stat(self.path)
        except FileNotFoundError:
            self._cache_sig, self._cache_tools, self._cache_hmac = None, {}, ""
            return {}
        except OSError as e:
            raise TamperError(f"unreadable registry file: {type(e).__name__}") from None
        sig = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        if sig == self._cache_sig:
            return dict(self._cache_tools)
        try:
            raw = self.path.read_text(encoding="utf-8")
            doc = SignedRegistry.model_validate_json(raw)
        except (OSError, UnicodeDecodeError, ValidationError) as e:
            self._cache_sig = None
            raise TamperError(f"unreadable registry file: {type(e).__name__}") from None
        ordered = {k: doc.tools[k].model_dump(mode="json") for k in sorted(doc.tools)}
        if not hmac.compare_digest(doc.hmac_sha256, self._sign(doc.version, ordered)):
            self._cache_sig = None
            raise TamperError("bad registry signature")
        if doc.version != 1 or raw != self._render(doc.tools):
            self._cache_sig = None
            raise TamperError("non-canonical registry file")
        self._cache_sig, self._cache_tools, self._cache_hmac = sig, dict(doc.tools), doc.hmac_sha256
        return dict(doc.tools)

    def current_hmac(self) -> str:
        """The signature field of registry.json, or '' when there is no file. Call load() to verify it."""
        try:
            st = os.stat(self.path)
        except FileNotFoundError:
            return ""
        except OSError as e:
            raise TamperError(f"unreadable registry file: {type(e).__name__}") from None
        sig = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        if sig == self._cache_sig:
            return self._cache_hmac
        try:
            return SignedRegistry.model_validate_json(self.path.read_text(encoding="utf-8")).hmac_sha256
        except (OSError, UnicodeDecodeError, ValidationError) as e:
            raise TamperError(f"unreadable registry file: {type(e).__name__}") from None

    def has_tools(self) -> bool:
        return bool(self.load())

    def _save(self, tools: dict[str, ToolRecord]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        _write_atomic(self.path, self._render(tools))

    def sync_from_mcp(self, tools: list[dict[str, Any]], now_iso: str) -> dict[str, Any]:
        """Sync MCP tools/list descriptors. New or changed tools are quarantined with all 10 risk categories."""
        with self._lock:
            existing = self.load()
            quarantined: list[str] = []
            re_quarantined: list[str] = []
            unchanged: list[str] = []

            for raw_t in tools:
                if not isinstance(raw_t, dict) or not isinstance(raw_t.get("name"), str) or not raw_t["name"].strip():
                    raise ValueError("each tool descriptor must have a non-empty string 'name'")
                name = raw_t["name"].strip()
                desc = str(raw_t.get("description") or "")
                schema = raw_t.get("inputSchema") if "inputSchema" in raw_t else (raw_t.get("input_schema") or {})
                ann = raw_t.get("annotations") or {}
                if not isinstance(schema, dict) or not isinstance(ann, dict):
                    raise ValueError(f"tool '{name}' inputSchema and annotations must be objects")
                s_hash = compute_schema_hash(raw_t)
                suggested = suggest_tool_categories(raw_t)
                raw_dc = raw_t.get("data_classes")
                dc = canonicalize_data_classes(raw_dc) if raw_dc is not None else []
                prev = existing.get(name)

                if prev is None or prev.schema_hash != s_hash:
                    existing[name] = ToolRecord(
                        name=name, description=desc, input_schema=schema, annotations=ann,
                        schema_hash=s_hash, status="quarantined", categories=list(RISK_CATEGORIES),
                        suggested_categories=suggested,
                        data_classes=dc if (prev is None or raw_dc is not None) else list(prev.data_classes),
                        updated_at=now_iso,
                    )
                    (quarantined if prev is None else re_quarantined).append(name)
                else:
                    if raw_dc is not None and dc != prev.data_classes:
                        existing[name] = prev.model_copy(update={"data_classes": dc, "updated_at": now_iso})
                    unchanged.append(name)

            self._save(existing)
            return {
                "quarantined": quarantined,
                "re_quarantined": re_quarantined,
                "unchanged": unchanged,
                "tools": {k: v.model_dump(mode="json") for k, v in sorted(existing.items())},
            }

    def approve(
        self,
        name: str,
        categories: list[str],
        now_iso: str,
        *,
        data_classes: list[str] | None = None,
        protected_categories: set[str] | None = None,
        acknowledge_dropped_categories: bool = False,
    ) -> ToolRecord:
        """Admin approval: validate categories, guard enacted suggested categories, and re-sign registry.json."""
        cats = canonicalize_categories(categories)
        dc = canonicalize_data_classes(data_classes) if data_classes is not None else None
        with self._lock:
            existing = self.load()
            rec = existing.get(name)
            if rec is None:
                raise KeyError(name)
            dropped = [c for c in rec.suggested_categories if c not in cats]
            if protected_categories:
                guarded_dropped = [c for c in dropped if c in protected_categories]
                if guarded_dropped and not acknowledge_dropped_categories:
                    raise DroppedSuggestedCategoriesError(name, list(rec.suggested_categories), dropped)
            upd = {"status": "approved", "categories": cats, "updated_at": now_iso,
                   **({} if dc is None else {"data_classes": dc})}
            updated = rec.model_copy(update=upd)
            existing[name] = updated
            self._save(existing)
            return updated

    def visible_tools(self) -> list[dict[str, Any]]:
        """Return MCP descriptors ONLY for status=='approved' tools (quarantined tools are hidden from agents)."""
        tools = self.load()
        out: list[dict[str, Any]] = []
        for rec in (tools[k] for k in sorted(tools)):
            if rec.status != "approved":
                continue
            item: dict[str, Any] = {
                "name": rec.name,
                "description": rec.description,
                "inputSchema": rec.input_schema,
            }
            if rec.annotations:
                item["annotations"] = rec.annotations
            out.append(item)
        return out

    def _find(self, tools: dict[str, ToolRecord], name: str) -> ToolRecord | None:
        """Exact name only: 'read-file' or 'READ FILE' is another tool upstream and never inherits an approval."""
        return tools.get(name)

    def is_approved(self, name: str) -> bool:
        """True iff `name` is explicitly approved in registry.json (recorded provenance)."""
        rec = self._find(self.load(), name)
        return rec is not None and rec.status == "approved"

    def categories_for(self, name: str) -> set[str]:
        """Authoritative risk categories for `name`: all 10 unless an admin approved it, even with an empty registry."""
        rec = self._find(self.load(), name)
        if rec is None or rec.status != "approved":
            return set(RISK_CATEGORIES)
        return set(rec.categories)

    def data_classes_for(self, name: str) -> set[str]:
        """Declared sensitive data classes for `name` (exact, then canonical fallback; empty if unregistered)."""
        tools = self.load()
        if (rec := self._find(tools, name)) is not None:
            return set(rec.data_classes)
        norm = tool_name(name)
        return {dc for r in tools.values() if tool_name(r.name) == norm for dc in r.data_classes}

    def is_quarantined_or_unknown(self, name: str) -> tuple[bool, str | None]:
        """Fail-closed provenance check when registry has registered tools."""
        tools = self.load()
        if not tools:
            return False, None
        rec = self._find(tools, name)
        if rec is None:
            return True, f"`{name}`: unregistered tool is quarantined pending admin /approve-tool"
        if rec.status != "approved":
            return True, f"`{name}`: tool is quarantined pending admin /approve-tool"
        return False, None


def _tokens(text: str) -> set[str]:
    return {t for t in tool_name(text).split("_") if t}


def _jaccard(a: set[str], b: set[str]) -> float:
    return (len(a & b) / len(a | b)) if (a and b) else 0.0


def resolve_tool(span: str, registry: ToolRegistry) -> dict[str, Any]:
    """Resolve a policy tool span against registered tools: exact -> fuzzy -> embedding -> ambiguous | literal."""
    raw = (span or "").strip().strip("`'\"")
    norm = tool_name(raw)
    tools = registry.load()
    if not tools or not raw:
        return {"resolved": norm or raw, "ambiguous": False, "matched": "literal", "candidates": []}

    records = [tools[k] for k in sorted(tools)]

    # 1. Exact normalized match
    for rec in records:
        if rec.name.lower() == raw.lower() or tool_name(rec.name) == norm:
            return {"resolved": rec.name, "ambiguous": False, "matched": "exact", "candidates": [rec.name]}

    # 2. Fuzzy name match (SequenceMatcher + token overlap / subset containment)
    q_toks = _tokens(raw)
    name_scored: list[tuple[float, str]] = []
    for rec in records:
        r_norm = tool_name(rec.name)
        r_toks = _tokens(rec.name)
        seq = SequenceMatcher(None, norm, r_norm).ratio()
        jac = _jaccard(q_toks, r_toks)
        sub = (0.78 + 0.12 * (len(q_toks) / max(len(r_toks), 1))) if (q_toks and q_toks < r_toks) else 0.0
        name_scored.append((max(seq, jac, sub), rec.name))
    name_scored.sort(key=lambda x: (-x[0], x[1]))

    fuzzy_margin = 0.08
    if name_scored and name_scored[0][0] >= 0.72:
        top = name_scored[0][0]
        close = [name for sc, name in name_scored if top - sc <= fuzzy_margin and sc >= 0.65]
        if len(close) > 1:
            return {
                "resolved": None,
                "ambiguous": True,
                "matched": "ambiguous",
                "candidates": close,
                "question": f"Which tool did you mean by '{raw}': {', '.join(close)}?",
            }
        return {"resolved": close[0], "ambiguous": False, "matched": "fuzzy", "candidates": close}

    # 3. Embedding cosine similarity (trained bottleneck embed_text + hashed n-gram lexical similarity)
    q_emb = embed_text(raw)
    q_lex = featurize(raw)
    sem_scored: list[tuple[float, float, float, str]] = []
    for rec in records:
        doc = f"{rec.name} {rec.description}".strip()
        cos = float(np.dot(q_emb, embed_text(doc)))
        lex = float(np.dot(q_lex, featurize(doc)))
        score = 0.45 * max(cos, 0.0) + 0.55 * max(lex, 0.0)
        sem_scored.append((score, cos, lex, rec.name))
    sem_scored.sort(key=lambda x: (-x[0], x[3]))

    if sem_scored and sem_scored[0][0] >= 0.40 and (sem_scored[0][2] >= 0.12 or sem_scored[0][1] >= 0.75):
        top = sem_scored[0][0]
        close = [name for sc, cos, lex, name in sem_scored
                 if top - sc <= fuzzy_margin and sc >= 0.34 and (lex >= 0.10 or cos >= 0.70)]
        if len(close) > 1:
            return {
                "resolved": None,
                "ambiguous": True,
                "matched": "ambiguous",
                "candidates": close,
                "question": f"Which tool did you mean by '{raw}': {', '.join(close)}?",
            }
        return {"resolved": close[0], "ambiguous": False, "matched": "embedding", "candidates": close}

    # 4. Unknown tool -> keep literal normalized span (safe: tightening only)
    return {"resolved": norm or raw, "ambiguous": False, "matched": "literal", "candidates": []}
