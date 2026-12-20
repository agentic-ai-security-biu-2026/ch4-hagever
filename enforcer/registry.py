"""Signed MCP tool provenance registry (registry.json), quarantine, capability invariants, and tool resolver."""
from __future__ import annotations

import hashlib
import threading
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from enforcer.store import SignedDocument, TamperError, _canon
from parser.categories import RISK_CATEGORIES, canonicalize_categories, embed_text, featurize, suggest_fs_write, suggest_tool_categories
from parser.normalize import tool_name
from parser.schema import RiskCategory

_DOMAIN = b"registry:v1:"
FORBIDDEN_DETOKENIZE_CATS = frozenset({
    "code_execution", "outbound", "network", "destructive",
    "persistence", "agent_delegation", "bulk_export",
})


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


def canonicalize_data_classes(values: list[str] | None) -> list[str]:
    if values is None:
        return []
    if not isinstance(values, list) or any(not isinstance(v, str) for v in values):
        raise ValueError("data_classes must be a list of strings")
    return sorted({v.strip().upper() for v in values if v.strip()})


def canonicalize_detokenize_sinks(values: dict[str, Any] | None) -> dict[str, list[str]]:
    if values is None:
        return {}
    if not isinstance(values, dict):
        raise ValueError("detokenize_sinks must be an object mapping arg keys to entity lists")
    out: dict[str, list[str]] = {}
    for k, ents in values.items():
        if not isinstance(k, str) or not k.strip():
            raise ValueError("detokenize_sinks keys must be non-empty strings")
        if not isinstance(ents, list) or not ents or any(not isinstance(e, str) or not e.strip() for e in ents):
            raise ValueError(f"detokenize_sinks['{k}'] must be a non-empty list of entity strings")
        out[k.strip()] = sorted({e.strip().upper() for e in ents})
    return {k: out[k] for k in sorted(out)}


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
    fs_write: bool = False
    unscrubbable_secret: bool = False
    detokenize_sinks: dict[str, list[str]] = Field(default_factory=dict)
    updated_at: str

    @field_validator("data_classes", mode="before")
    @classmethod
    def _canon_data_classes(cls, v: Any) -> list[str]:
        return canonicalize_data_classes(v)

    @field_validator("detokenize_sinks", mode="before")
    @classmethod
    def _canon_detokenize_sinks(cls, v: Any) -> dict[str, list[str]]:
        return canonicalize_detokenize_sinks(v)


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
        self.tool, self.suggested_categories, self.dropped_categories = tool, list(suggested_categories), list(dropped_categories)
        super().__init__(f"tool '{tool}' approval omits suggested categories {self.dropped_categories} without acknowledgement")


class ToolRegistry:
    """HMAC-SHA256 signed tool provenance store backed by SignedDocument."""

    def __init__(self, path: Path, hmac_key: bytes):
        self._doc = SignedDocument(path, hmac_key, _DOMAIN, version=1, label="registry")
        self.path, self._lock = self._doc.path, threading.Lock()
        self._tools_cache: tuple[str, dict[str, ToolRecord]] | None = None

    def load(self) -> dict[str, ToolRecord]:
        payload = self._doc.load()
        if payload is None:
            self._tools_cache = None
            return {}
        if set(payload) != {"tools"} or not isinstance(payload["tools"], dict):
            raise TamperError("invalid registry file structure")
        mac = self._doc._cache_hmac
        if self._tools_cache is not None and self._tools_cache[0] == mac:
            return dict(self._tools_cache[1])
        try:
            tools = {k: ToolRecord.model_validate(v) for k, v in payload["tools"].items()}
        except ValidationError as e:
            raise TamperError(f"unreadable registry file: {type(e).__name__}") from None
        self._tools_cache = (mac, dict(tools))
        return dict(tools)

    def current_hmac(self) -> str:
        return self._doc.current_hmac()

    def has_tools(self) -> bool:
        return bool(self.load())

    def _save(self, tools: dict[str, ToolRecord]) -> None:
        ordered = {k: tools[k].model_dump(mode="json") for k in sorted(tools)}
        mac = self._doc.save({"tools": ordered})
        self._tools_cache = (mac, dict(tools))

    def sync_from_mcp(self, tools: list[dict[str, Any]], now_iso: str) -> dict[str, Any]:
        """Sync MCP tools/list descriptors. New or changed tools are quarantined with all 10 risk categories."""
        with self._lock:
            existing = self.load()
            quarantined, re_quarantined, unchanged = [], [], []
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
                fs_w = bool(suggest_fs_write(raw_t))
                raw_dc = raw_t.get("data_classes")
                dc = canonicalize_data_classes(raw_dc) if raw_dc is not None else []
                prev = existing.get(name)
                if prev is None or prev.schema_hash != s_hash:
                    existing[name] = ToolRecord(
                        name=name, description=desc, input_schema=schema, annotations=ann,
                        schema_hash=s_hash, status="quarantined", categories=list(RISK_CATEGORIES),
                        suggested_categories=suggested,
                        data_classes=dc if (prev is None or raw_dc is not None) else list(prev.data_classes),
                        fs_write=fs_w,
                        updated_at=now_iso,
                    )
                    (quarantined if prev is None else re_quarantined).append(name)
                else:
                    if raw_dc is not None and dc != prev.data_classes:
                        existing[name] = prev.model_copy(update={"data_classes": dc, "updated_at": now_iso})
                    unchanged.append(name)
            self._save(existing)
            return {
                "quarantined": quarantined, "re_quarantined": re_quarantined, "unchanged": unchanged,
                "tools": {k: v.model_dump(mode="json") for k, v in sorted(existing.items())},
            }

    def approve(
        self, name: str, categories: list[str], now_iso: str, *,
        data_classes: list[str] | None = None,
        fs_write: bool | None = None,
        unscrubbable_secret: bool | None = None,
        detokenize_sinks: dict[str, list[str]] | None = None,
        protected_categories: set[str] | None = None,
        acknowledge_dropped_categories: bool = False,
    ) -> ToolRecord:
        """Admin approval with hard detokenize_sinks invariant and enacted-category drop guard."""
        cats = canonicalize_categories(categories)
        dc = canonicalize_data_classes(data_classes) if data_classes is not None else None
        sinks = canonicalize_detokenize_sinks(detokenize_sinks) if detokenize_sinks is not None else None
        if fs_write is not None and not isinstance(fs_write, bool):
            raise ValueError("fs_write must be a boolean")
        if unscrubbable_secret is not None and not isinstance(unscrubbable_secret, bool):
            raise ValueError("unscrubbable_secret must be a boolean")
        with self._lock:
            existing = self.load()
            rec = existing.get(name)
            if rec is None:
                raise KeyError(name)
            eff_fs_write = rec.fs_write if fs_write is None else fs_write
            eff_sinks = rec.detokenize_sinks if sinks is None else sinks
            if eff_sinks and (bool(set(cats) & FORBIDDEN_DETOKENIZE_CATS) or eff_fs_write):
                raise ValueError("detokenize_sinks forbidden on dangerous or fs_write tool")
            dropped = [c for c in rec.suggested_categories if c not in cats]
            if protected_categories and any(c in protected_categories for c in dropped) and not acknowledge_dropped_categories:
                raise DroppedSuggestedCategoriesError(name, list(rec.suggested_categories), dropped)
            upd: dict[str, Any] = {"status": "approved", "categories": cats, "updated_at": now_iso,
                                   "fs_write": eff_fs_write, "detokenize_sinks": eff_sinks}
            if dc is not None:
                upd["data_classes"] = dc
            if unscrubbable_secret is not None:
                upd["unscrubbable_secret"] = unscrubbable_secret
            existing[name] = updated = rec.model_copy(update=upd)
            self._save(existing)
            return updated

    def visible_tools(self) -> list[dict[str, Any]]:
        out = []
        for rec in (v for _, v in sorted(self.load().items()) if v.status == "approved"):
            item: dict[str, Any] = {"name": rec.name, "description": rec.description, "inputSchema": rec.input_schema}
            if rec.annotations:
                item["annotations"] = rec.annotations
            out.append(item)
        return out

    def is_approved(self, name: str) -> bool:
        rec = self.load().get(name)
        return rec is not None and rec.status == "approved"

    def categories_for(self, name: str) -> set[str]:
        rec = self.load().get(name)
        return set(RISK_CATEGORIES) if (rec is None or rec.status != "approved") else set(rec.categories)

    def fs_write_for(self, name: str) -> bool:
        rec = self.load().get(name)
        return True if (rec is None or rec.status != "approved") else bool(rec.fs_write)

    def data_classes_for(self, name: str) -> set[str]:
        tools = self.load()
        if (rec := tools.get(name)) is not None:
            return set(rec.data_classes)
        norm = tool_name(name)
        return {dc for r in tools.values() if tool_name(r.name) == norm for dc in r.data_classes}

    def is_quarantined_or_unknown(self, name: str) -> tuple[bool, str | None]:
        tools = self.load()
        if not tools:
            return False, None
        rec = tools.get(name)
        if rec is None:
            return True, f"`{name}`: unregistered tool is quarantined pending admin /approve-tool"
        if rec.status != "approved":
            return True, f"`{name}`: tool is quarantined pending admin /approve-tool"
        return False, None


def _tokens(text: str) -> set[str]:
    return {t for t in tool_name(text).split("_") if t}


def _ambiguous(raw: str, close: list[str]) -> dict[str, Any]:
    return {"resolved": None, "ambiguous": True, "matched": "ambiguous", "candidates": close,
            "question": f"Which tool did you mean by '{raw}': {', '.join(close)}?"}


def resolve_tool(span: str, registry: ToolRegistry) -> dict[str, Any]:
    """Resolve a policy tool span against registered tools: exact -> fuzzy -> embedding -> ambiguous | literal."""
    raw = (span or "").strip().strip("`'\"")
    norm = tool_name(raw)
    tools = registry.load()
    if not tools or not raw:
        return {"resolved": norm or raw, "ambiguous": False, "matched": "literal", "candidates": []}
    records = [tools[k] for k in sorted(tools)]
    for rec in records:
        if rec.name.lower() == raw.lower() or tool_name(rec.name) == norm:
            return {"resolved": rec.name, "ambiguous": False, "matched": "exact", "candidates": [rec.name]}
    q_toks = _tokens(raw)
    name_scored = []
    for rec in records:
        r_toks = _tokens(rec.name)
        jac = (len(q_toks & r_toks) / len(q_toks | r_toks)) if (q_toks and r_toks) else 0.0
        sub = (0.78 + 0.12 * (len(q_toks) / max(len(r_toks), 1))) if (q_toks and q_toks < r_toks) else 0.0
        name_scored.append((max(SequenceMatcher(None, norm, tool_name(rec.name)).ratio(), jac, sub), rec.name))
    name_scored.sort(key=lambda x: (-x[0], x[1]))
    if name_scored and name_scored[0][0] >= 0.72:
        close = [n for sc, n in name_scored if name_scored[0][0] - sc <= 0.08 and sc >= 0.65]
        return _ambiguous(raw, close) if len(close) > 1 else {"resolved": close[0], "ambiguous": False, "matched": "fuzzy", "candidates": close}
    q_emb, q_lex = embed_text(raw), featurize(raw)
    sem_scored = []
    for rec in records:
        doc = f"{rec.name} {rec.description}".strip()
        cos, lex = float(np.dot(q_emb, embed_text(doc))), float(np.dot(q_lex, featurize(doc)))
        sem_scored.append((0.45 * max(cos, 0.0) + 0.55 * max(lex, 0.0), cos, lex, rec.name))
    sem_scored.sort(key=lambda x: (-x[0], x[3]))
    if sem_scored and sem_scored[0][0] >= 0.40 and (sem_scored[0][2] >= 0.12 or sem_scored[0][1] >= 0.75):
        close = [n for sc, cos, lex, n in sem_scored
                 if sem_scored[0][0] - sc <= 0.08 and sc >= 0.34 and (lex >= 0.10 or cos >= 0.70)]
        return _ambiguous(raw, close) if len(close) > 1 else {"resolved": close[0], "ambiguous": False, "matched": "embedding", "candidates": close}
    return {"resolved": norm or raw, "ambiguous": False, "matched": "literal", "candidates": []}
