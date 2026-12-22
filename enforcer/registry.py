"""Tool approvals: quarantine for new or changed tools, capability limits, and the tool-name resolver."""
from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from difflib import SequenceMatcher
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from enforcer.store import Parsed, State, _canon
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

FORBIDDEN_DETOKENIZE_CATS = frozenset({
    "code_execution", "outbound", "network", "destructive", "persistence", "agent_delegation", "bulk_export",
})
ARG_ROLES: tuple[str, ...] = ("read_path", "write_path", "host", "recipient", "amount", "currency", "code", "text")
ARG_ROLE_SET = frozenset(ARG_ROLES)
ArgRole = Literal["read_path", "write_path", "host", "recipient", "amount", "currency", "code", "text"]
LawBindingChoice = Literal["same", "different"]
_READER_PREFIXES = ("read_", "list_", "get_", "search_")
_READER_TOOLS = frozenset({"read_file", "list_files", "search_docs", "cat", "head", "tail", "ls", "dir", "stat"})
_CODE_ROLE_KEYS = frozenset({"code", "python_code", "script", "program", "cmd", "command", "shell", "shell_cmd"})
_HOST_ROLE_KEYS = frozenset({
    "url", "uri", "href", "endpoint", "host", "hostname", "domain", "webhook", "server", "base_url", "target_url",
    "remote_url", "api_url",
})
_HOST_ROLE_SUFFIXES = ("_url", "_uri", "_host", "_hostname", "_endpoint", "_domain", "_webhook")
_RECIPIENT_ROLE_KEYS = frozenset({"to", "cc", "bcc", "recipient", "recipients", "to_email", "recipient_email"})
_WRITE_PATH_KEYS = frozenset({
    "dest", "destination", "into", "output", "output_path", "out", "out_path", "save_to", "write_to",
})
_PATH_ROLE_KEYS = _WRITE_PATH_KEYS | {
    "path", "filepath", "file_path", "filename", "file", "files", "dir", "directory", "target_path", "src",
    "source", "src_path", "local_path",
}
_CURR_ROLE_KEYS = frozenset({"currency", "ccy", "curr", "denom", "iso_currency"})
_AMT_ROLE_KEYS = frozenset({"amount", "amt", "total", "sum"})
_CAMEL_KEY = re.compile(r"([a-z0-9])([A-Z])")


def _snake(key: str) -> str:
    return _CAMEL_KEY.sub(r"\1_\2", key.strip()).lower()


def is_reader_tool_name(name: str) -> bool:
    """True for tools clearly named as readers (read_*, list_*, get_*, search_*)."""
    low = name.strip().lower()
    return low.startswith(_READER_PREFIXES) or tool_name(low) in _READER_TOOLS


def canonicalize_arg_roles(values: dict[str, Any] | None) -> dict[str, ArgRole]:
    if values is None:
        return {}
    if not isinstance(values, dict):
        raise ValueError("arg_roles must be an object mapping argument names to roles")
    out: dict[str, ArgRole] = {}
    for k, role in values.items():
        if not isinstance(k, str) or not k.strip():
            raise ValueError("arg_roles keys must be non-empty strings")
        if not isinstance(role, str) or role not in ARG_ROLE_SET:
            raise ValueError(f"arg_roles['{k}'] must be one of {list(ARG_ROLES)}")
        out[k.strip()] = role  # type: ignore[assignment]
    return {k: out[k] for k in sorted(out)}


def canonicalize_law_binding(values: dict[str, Any] | None) -> dict[str, LawBindingChoice]:
    if values is None:
        return {}
    if not isinstance(values, dict):
        raise ValueError("law_binding must be an object mapping law tool names to 'same' or 'different'")
    out: dict[str, LawBindingChoice] = {}
    for k, choice in values.items():
        if not isinstance(k, str) or not k.strip():
            raise ValueError("law_binding keys must be non-empty strings")
        if choice not in ("same", "different"):
            raise ValueError(f"law_binding['{k}'] must be 'same' or 'different'")
        out[k.strip()] = choice
    return {k: out[k] for k in sorted(out)}


def suggest_arg_roles(tool_desc: dict[str, Any], *, fs_write: bool = False) -> dict[str, ArgRole]:
    """Suggest argument roles from an MCP tool's inputSchema properties and name."""
    schema = _input_schema(tool_desc)
    props = schema.get("properties") if isinstance(schema, dict) else None
    if not isinstance(props, dict):
        return {}
    reader = is_reader_tool_name(str(tool_desc.get("name") or "")) and not fs_write
    out: dict[str, ArgRole] = {}
    for raw_k, spec in sorted(props.items()):
        if not isinstance(raw_k, str) or not raw_k.strip():
            continue
        k = raw_k.strip()
        nk = _snake(k)
        fmt = str(spec.get("format") or "").lower() if isinstance(spec, dict) else ""
        ptype = spec.get("type") if isinstance(spec, dict) else None
        if nk in _CODE_ROLE_KEYS:
            role: ArgRole = "code"
        elif fmt in ("uri", "hostname") or nk in _HOST_ROLE_KEYS or nk.endswith(_HOST_ROLE_SUFFIXES):
            role = "host"
        elif fmt == "email" or nk in _RECIPIENT_ROLE_KEYS or nk.endswith(("_recipient", "_recipients")):
            role = "recipient"
        elif nk in _PATH_ROLE_KEYS or nk.endswith(("_path", "_file", "_dir")):
            is_write = nk in _WRITE_PATH_KEYS or (fs_write and nk not in ("src", "source", "src_path"))
            role = "write_path" if is_write else "read_path"
        elif nk in _CURR_ROLE_KEYS or nk.endswith(("_currency", "_ccy")):
            role = "currency"
        elif (
            nk in _AMT_ROLE_KEYS or nk.endswith(("_amount", "_total", "_amt"))
            or (ptype in ("number", "integer") and nk.startswith(("amount_", "amt_", "total_")))
        ):
            role = "amount"
        else:
            role = "text"
        out[k] = role
    return out


def namespaced_law_matches(name: str, law_tools: Iterable[str]) -> list[str]:
    """Law tool names that `name` ends with after a separator (e.g. mcp__bank__wire_transfer -> wire_transfer)."""
    raw = name.strip().casefold()
    norm = tool_name(raw)
    hits: list[str] = []
    for lt in sorted({t.strip() for t in law_tools if t and t.strip()}):
        lt_low, lt_norm = lt.casefold(), tool_name(lt)
        if raw == lt_low or norm == lt_norm or lt_norm in ("external_api", "external_apis"):
            continue
        if any(raw.endswith(sep + lt_low) and len(raw) > len(sep) + len(lt_low) for sep in ("__", "_", ".", ":", "/", "-")):
            hits.append(lt)
        elif norm.endswith("_" + lt_norm) and len(norm) > 1 + len(lt_norm):
            hits.append(lt)
    return hits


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
    arg_roles: dict[str, ArgRole] = Field(default_factory=dict)
    suggested_arg_roles: dict[str, ArgRole] = Field(default_factory=dict)
    law_bindings: dict[str, LawBindingChoice] = Field(default_factory=dict)
    updated_at: str

    @field_validator("data_classes", mode="before")
    @classmethod
    def _canon_data_classes(cls, v: Any) -> list[str]:
        return canonicalize_data_classes(v)

    @field_validator("detokenize_sinks", mode="before")
    @classmethod
    def _canon_detokenize_sinks(cls, v: Any) -> dict[str, list[str]]:
        return canonicalize_detokenize_sinks(v)

    @field_validator("arg_roles", "suggested_arg_roles", mode="before")
    @classmethod
    def _canon_arg_roles(cls, v: Any) -> dict[str, ArgRole]:
        return canonicalize_arg_roles(v)

    @field_validator("law_bindings", mode="before")
    @classmethod
    def _canon_law_bindings(cls, v: Any) -> dict[str, LawBindingChoice]:
        return canonicalize_law_binding(v)


def _input_schema(tool_desc: dict[str, Any]) -> Any:
    for key in ("inputSchema", "input_schema"):
        if key in tool_desc:
            return {} if tool_desc[key] is None else tool_desc[key]
    return {}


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


class LawBindingRequiredError(Exception):
    """Raised when approving a namespaced tool that matches enacted law tool name(s) without an explicit binding."""

    def __init__(self, tool: str, candidates: list[str]):
        self.tool = tool
        self.candidates = list(candidates)
        super().__init__(f"tool '{tool}' requires law_binding for {candidates}")


def _parse_tools(raw_tools: dict[str, Any]) -> dict[str, ToolRecord]:
    return {k: ToolRecord.model_validate(v) for k, v in raw_tools.items()}


class ToolRegistry:
    """Known tools and their approval status."""

    def __init__(self, state: State | None = None):
        self._state = state or State()
        self._view = Parsed(self._state, "tools", _parse_tools)

    def load(self) -> dict[str, ToolRecord]:
        """Return the shared mapping of known tools. Callers must not change it."""
        return self._view.load()

    def has_tools(self) -> bool:
        return bool(self.load())

    def _put(self, record: ToolRecord) -> None:
        self._state.put(("tools", record.name), record.model_dump(mode="json"))

    def _build_quarantined_record(
        self, raw_t: dict[str, Any], name: str, schema: dict[str, Any], ann: dict[str, Any],
        s_hash: str, data_classes: list[str], now_iso: str,
    ) -> ToolRecord:
        fs_w = bool(suggest_fs_write(raw_t))
        return ToolRecord(
            name=name, description=str(raw_t.get("description") or ""), input_schema=schema, annotations=ann,
            schema_hash=s_hash, status="quarantined", categories=list(RISK_CATEGORIES),
            suggested_categories=suggest_tool_categories(raw_t), data_classes=data_classes,
            fs_write=fs_w, suggested_arg_roles=suggest_arg_roles(raw_t, fs_write=fs_w), updated_at=now_iso,
        )

    def sync_from_mcp(self, tools: list[dict[str, Any]], now_iso: str) -> dict[str, Any]:
        """Sync MCP tools/list descriptors. New or changed tools are quarantined with all 10 risk categories."""
        with self._state.lock:
            existing = dict(self.load())
            quarantined: list[str] = []
            re_quarantined: list[str] = []
            unchanged: list[str] = []
            for raw_t in tools:
                if not isinstance(raw_t, dict) or not isinstance(raw_t.get("name"), str) or not raw_t["name"].strip():
                    raise ValueError("each tool descriptor must have a non-empty string 'name'")
                name = raw_t["name"].strip()
                schema = _input_schema(raw_t)
                ann = {} if raw_t.get("annotations") is None else raw_t.get("annotations")
                if not isinstance(schema, dict) or not isinstance(ann, dict):
                    raise ValueError(f"tool '{name}' inputSchema and annotations must be objects")
                s_hash = compute_schema_hash(raw_t)
                raw_dc = raw_t.get("data_classes")
                prev = existing.get(name)
                dc = canonicalize_data_classes(raw_dc) if raw_dc is not None else []
                changed = prev is None or prev.schema_hash != s_hash or (raw_dc is not None and dc != prev.data_classes)
                if not changed:
                    unchanged.append(name)
                    continue
                data_classes = dc if (prev is None or raw_dc is not None) else list(prev.data_classes)
                existing[name] = self._build_quarantined_record(raw_t, name, schema, ann, s_hash, data_classes, now_iso)
                (quarantined if prev is None else re_quarantined).append(name)
            for name in dict.fromkeys([*quarantined, *re_quarantined]):
                self._put(existing[name])
            return {
                "quarantined": quarantined, "re_quarantined": re_quarantined, "unchanged": unchanged,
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
        arg_roles: dict[str, Any] | None = None,
        law_binding: dict[str, Any] | None = None,
        enacted_law_tools: Iterable[str] | None = None,
        protected_categories: set[str] | None = None,
        acknowledge_dropped_categories: bool = False,
    ) -> ToolRecord:
        """Admin approval with detokenize_sinks invariant, law binding check, and enacted-category drop guard."""
        cats = canonicalize_categories(categories)
        dc = canonicalize_data_classes(data_classes) if data_classes is not None else None
        sinks = canonicalize_detokenize_sinks(detokenize_sinks) if detokenize_sinks is not None else None
        roles = canonicalize_arg_roles(arg_roles) if arg_roles is not None else None
        bindings = canonicalize_law_binding(law_binding) if law_binding is not None else None
        for flag_name, flag_val in (("fs_write", fs_write), ("unscrubbable_secret", unscrubbable_secret)):
            if flag_val is not None and not isinstance(flag_val, bool):
                raise ValueError(f"{flag_name} must be a boolean")
        with self._state.lock:
            rec = self.load().get(name)
            if rec is None:
                raise KeyError(name)
            eff_fs_write = rec.fs_write if fs_write is None else fs_write
            eff_sinks = rec.detokenize_sinks if sinks is None else sinks
            if eff_sinks and ((set(cats) & FORBIDDEN_DETOKENIZE_CATS) or eff_fs_write):
                raise ValueError("detokenize_sinks forbidden on dangerous or fs_write tool")
            eff_bindings = {**rec.law_bindings, **(bindings or {})}
            missing = [c for c in namespaced_law_matches(name, enacted_law_tools or ()) if c not in eff_bindings]
            if missing:
                raise LawBindingRequiredError(name, missing)
            dropped = [c for c in rec.suggested_categories if c not in cats]
            if (
                protected_categories
                and any(c in protected_categories for c in dropped)
                and not acknowledge_dropped_categories
            ):
                raise DroppedSuggestedCategoriesError(name, list(rec.suggested_categories), dropped)
            eff_roles = dict(rec.suggested_arg_roles) if roles is None else roles
            upd: dict[str, Any] = {
                "status": "approved", "categories": cats, "updated_at": now_iso,
                "fs_write": eff_fs_write, "detokenize_sinks": eff_sinks,
                "arg_roles": eff_roles, "law_bindings": eff_bindings,
            }
            if dc is not None:
                upd["data_classes"] = dc
            if unscrubbable_secret is not None:
                upd["unscrubbable_secret"] = unscrubbable_secret
            updated = rec.model_copy(update=upd)
            self._put(updated)
            return updated

    def bind_law_tools(self, law_tools: Iterable[str], now_iso: str) -> list[dict[str, str]]:
        """Bind already-approved namespaced tools as 'same' when a law naming their suffix tool is enacted."""
        names = [t for t in law_tools if t]
        if not names:
            return []
        bound: list[dict[str, str]] = []
        with self._state.lock:
            for rec in sorted(self.load().values(), key=lambda r: r.name):
                if rec.status != "approved":
                    continue
                new_bindings = dict(rec.law_bindings)
                changed = False
                for lt in namespaced_law_matches(rec.name, names):
                    if lt not in new_bindings:
                        new_bindings[lt] = "same"
                        changed = True
                        bound.append({"tool": rec.name, "law_tool": lt, "binding": "same"})
                if changed:
                    self._put(rec.model_copy(update={"law_bindings": new_bindings, "updated_at": now_iso}))
        return bound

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

    def record_for(self, name: str) -> ToolRecord | None:
        return self._approved(name)

    def arg_roles_for(self, name: str) -> dict[str, ArgRole]:
        rec = self._approved(name)
        return dict(rec.arg_roles) if rec else {}

    def law_bindings_for(self, name: str) -> dict[str, LawBindingChoice]:
        rec = self._approved(name)
        return dict(rec.law_bindings) if rec else {}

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


def _score_by_name(raw: str, norm: str, records: list[ToolRecord]) -> dict[str, Any] | None:
    q_toks = _tokens(raw)
    scored: list[tuple[float, str]] = []
    for rec in records:
        rt = _tokens(rec.name)
        ratio = SequenceMatcher(None, norm, tool_name(rec.name)).ratio()
        jaccard = (len(q_toks & rt) / len(q_toks | rt)) if (q_toks and rt) else 0.0
        subset_score = (0.78 + 0.12 * (len(q_toks) / max(len(rt), 1))) if (q_toks and q_toks < rt) else 0.0
        scored.append((max(ratio, jaccard, subset_score), rec.name))
    scored.sort(key=lambda x: (-x[0], x[1]))
    if scored and scored[0][0] >= 0.72:
        close = [n for sc, n in scored if scored[0][0] - sc <= 0.08 and sc >= 0.65]
        return _pick(raw, close, "fuzzy")
    return None


def _score_by_embedding(raw: str, records: list[ToolRecord]) -> dict[str, Any] | None:
    q_emb = embed_text(raw)
    q_lex = featurize(raw)
    scored: list[tuple[float, float, float, str]] = []
    for rec in records:
        doc = f"{rec.name} {rec.description}".strip()
        cos = float(np.dot(q_emb, embed_text(doc)))
        lex = float(np.dot(q_lex, featurize(doc)))
        score = 0.45 * max(cos, 0.0) + 0.55 * max(lex, 0.0)
        scored.append((score, cos, lex, rec.name))
    scored.sort(key=lambda x: (-x[0], x[3]))
    if scored and scored[0][0] >= 0.40 and (scored[0][2] >= 0.12 or scored[0][1] >= 0.75):
        close = [
            n
            for sc, cos, lex, n in scored
            if scored[0][0] - sc <= 0.08 and sc >= 0.34 and (lex >= 0.10 or cos >= 0.70)
        ]
        return _pick(raw, close, "embedding")
    return None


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
    fuzzy = _score_by_name(raw, norm, records)
    if fuzzy is not None:
        return fuzzy
    semantic = _score_by_embedding(raw, records)
    if semantic is not None:
        return semantic
    return {"resolved": norm or raw, "ambiguous": False, "matched": "literal", "candidates": []}
