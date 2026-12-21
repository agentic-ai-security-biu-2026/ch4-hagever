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
from parser.categories import (
    RISK_CATEGORIES,
    canonicalize_categories,
    embed_text,
    featurize,
    suggest_fs_write,
    suggest_tool_categories,
)
from parser.normalize import tool_name
from parser.schema import RiskCategory

_DOMAIN = b"registry:v1:"
FORBIDDEN_DETOKENIZE_CATS = frozenset({
    "code_execution",
    "outbound",
    "network",
    "destructive",
    "persistence",
    "agent_delegation",
    "bulk_export",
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


def _input_schema(tool_desc: dict[str, Any]) -> Any:
    if "inputSchema" in tool_desc:
        return tool_desc["inputSchema"]
    return tool_desc.get("input_schema") or {}


def compute_schema_hash(tool_desc: dict[str, Any]) -> str:
    """Canonical SHA-256 over the tool's upstream MCP contract (name, description, inputSchema, annotations)."""
    body = {
        "name": str(tool_desc.get("name") or "").strip(),
        "description": str(tool_desc.get("description") or ""),
        "inputSchema": _input_schema(tool_desc),
        "annotations": tool_desc.get("annotations") or {},
    }
    return hashlib.sha256(_canon(body).encode("utf-8")).hexdigest()


class DroppedSuggestedCategoriesError(Exception):
    """Raised when an approval omits suggested risk categories guarded by an enacted law without acknowledgement."""

    def __init__(self, tool: str, suggested: list[str], dropped: list[str]):
        self.tool = tool
        self.suggested_categories = list(suggested)
        self.dropped_categories = list(dropped)
        super().__init__(f"tool '{tool}' approval omits suggested categories {dropped} without acknowledgement")


class ToolRegistry:
    """HMAC-SHA256 signed tool provenance store backed by SignedDocument."""

    def __init__(self, path: Path, hmac_key: bytes):
        self._doc = SignedDocument(path, hmac_key, _DOMAIN, version=1, label="registry")
        self.path = self._doc.path
        self._lock = threading.Lock()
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
        mac = self._doc.save({"tools": {k: tools[k].model_dump(mode="json") for k in sorted(tools)}})
        self._tools_cache = (mac, dict(tools))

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
                schema = _input_schema(raw_t)
                ann = raw_t.get("annotations") or {}
                if not isinstance(schema, dict) or not isinstance(ann, dict):
                    raise ValueError(f"tool '{name}' inputSchema and annotations must be objects")
                s_hash = compute_schema_hash(raw_t)
                raw_dc = raw_t.get("data_classes")
                prev = existing.get(name)
                dc = canonicalize_data_classes(raw_dc) if raw_dc is not None else []
                if prev is None or prev.schema_hash != s_hash or (raw_dc is not None and dc != prev.data_classes):
                    data_classes = dc if (prev is None or raw_dc is not None) else list(prev.data_classes)
                    existing[name] = ToolRecord(
                        name=name,
                        description=str(raw_t.get("description") or ""),
                        input_schema=schema,
                        annotations=ann,
                        schema_hash=s_hash,
                        status="quarantined",
                        categories=list(RISK_CATEGORIES),
                        suggested_categories=suggest_tool_categories(raw_t),
                        data_classes=data_classes,
                        fs_write=bool(suggest_fs_write(raw_t)),
                        updated_at=now_iso,
                    )
                    if prev is None:
                        quarantined.append(name)
                    else:
                        re_quarantined.append(name)
                else:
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
        for flag_name, flag_val in (("fs_write", fs_write), ("unscrubbable_secret", unscrubbable_secret)):
            if flag_val is not None and not isinstance(flag_val, bool):
                raise ValueError(f"{flag_name} must be a boolean")
        with self._lock:
            existing = self.load()
            rec = existing.get(name)
            if rec is None:
                raise KeyError(name)
            eff_fs_write = rec.fs_write if fs_write is None else fs_write
            eff_sinks = rec.detokenize_sinks if sinks is None else sinks
            if eff_sinks and ((set(cats) & FORBIDDEN_DETOKENIZE_CATS) or eff_fs_write):
                raise ValueError("detokenize_sinks forbidden on dangerous or fs_write tool")
            dropped = [c for c in rec.suggested_categories if c not in cats]
            if (
                protected_categories
                and any(c in protected_categories for c in dropped)
                and not acknowledge_dropped_categories
            ):
                raise DroppedSuggestedCategoriesError(name, list(rec.suggested_categories), dropped)
            upd: dict[str, Any] = {
                "status": "approved",
                "categories": cats,
                "updated_at": now_iso,
                "fs_write": eff_fs_write,
                "detokenize_sinks": eff_sinks,
            }
            if dc is not None:
                upd["data_classes"] = dc
            if unscrubbable_secret is not None:
                upd["unscrubbable_secret"] = unscrubbable_secret
            updated = rec.model_copy(update=upd)
            existing[name] = updated
            self._save(existing)
            return updated

    def visible_tools(self) -> list[dict[str, Any]]:
        visible: list[dict[str, Any]] = []
        for _, r in sorted(self.load().items()):
            if r.status != "approved":
                continue
            item: dict[str, Any] = {"name": r.name, "description": r.description, "inputSchema": r.input_schema}
            if r.annotations:
                item["annotations"] = r.annotations
            visible.append(item)
        return visible

    def _approved(self, name: str) -> ToolRecord | None:
        rec = self.load().get(name)
        if rec is not None and rec.status == "approved":
            return rec
        return None

    def is_approved(self, name: str) -> bool:
        return self._approved(name) is not None

    def fs_write_for(self, name: str) -> bool:
        rec = self._approved(name)
        return bool(rec.fs_write) if rec else True

    def categories_for(self, name: str) -> set[str]:
        rec = self._approved(name)
        return set(rec.categories) if rec else set(RISK_CATEGORIES)

    def data_classes_for(self, name: str) -> set[str]:
        tools = self.load()
        rec = tools.get(name)
        if rec is not None:
            return set(rec.data_classes)
        target = tool_name(name)
        return {dc for r in tools.values() if tool_name(r.name) == target for dc in r.data_classes}

    def is_quarantined_or_unknown(self, name: str) -> tuple[bool, str | None]:
        tools = self.load()
        if not tools:
            return False, None
        rec = tools.get(name)
        if rec is not None and rec.status == "approved":
            return False, None
        prefix = "unregistered " if not rec else ""
        return True, f"`{name}`: {prefix}tool is quarantined pending admin /approve-tool"


def _tokens(text: str) -> set[str]:
    return {t for t in tool_name(text).split("_") if t}


def _pick(raw: str, close: list[str], matched: str) -> dict[str, Any]:
    if len(close) > 1:
        return {
            "resolved": None,
            "ambiguous": True,
            "matched": "ambiguous",
            "candidates": close,
            "question": f"Which tool did you mean by '{raw}': {', '.join(close)}?",
        }
    return {"resolved": close[0], "ambiguous": False, "matched": matched, "candidates": close}


def resolve_tool(span: str, registry: ToolRegistry) -> dict[str, Any]:
    """Resolve a policy tool span against registered tools: exact -> fuzzy -> embedding -> ambiguous | literal."""
    raw = (span or "").strip().strip("`'\"")
    tools = registry.load()
    norm = tool_name(raw)
    if not tools or not raw:
        return {"resolved": norm or raw, "ambiguous": False, "matched": "literal", "candidates": []}
    records = [tools[k] for k in sorted(tools)]
    for rec in records:
        if rec.name.lower() == raw.lower() or tool_name(rec.name) == norm:
            return {"resolved": rec.name, "ambiguous": False, "matched": "exact", "candidates": [rec.name]}

    q_toks = _tokens(raw)
    name_scored: list[tuple[float, str]] = []
    for rec in records:
        rt = _tokens(rec.name)
        ratio = SequenceMatcher(None, norm, tool_name(rec.name)).ratio()
        jaccard = (len(q_toks & rt) / len(q_toks | rt)) if (q_toks and rt) else 0.0
        subset_score = (0.78 + 0.12 * (len(q_toks) / max(len(rt), 1))) if (q_toks and q_toks < rt) else 0.0
        name_scored.append((max(ratio, jaccard, subset_score), rec.name))
    name_scored.sort(key=lambda x: (-x[0], x[1]))
    if name_scored and name_scored[0][0] >= 0.72:
        close = [n for sc, n in name_scored if name_scored[0][0] - sc <= 0.08 and sc >= 0.65]
        return _pick(raw, close, "fuzzy")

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
        close = [
            n
            for sc, cos, lex, n in sem_scored
            if sem_scored[0][0] - sc <= 0.08 and sc >= 0.34 and (lex >= 0.10 or cos >= 0.70)
        ]
        return _pick(raw, close, "embedding")
    return {"resolved": norm or raw, "ambiguous": False, "matched": "literal", "candidates": []}
