"""Shared Enforcer contract (Pydantic v2). Imported by store, detectors, engine, proxy, and tests."""
from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal
import unicodedata

from pydantic import BaseModel, ConfigDict, Field, field_validator

from parser.schema import Verdict


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ToolCall(_Model):
    """Intercepted agent tool invocation sent to POST /tools/call."""
    tool: str = Field(min_length=1, max_length=128)
    args: dict[str, Any] = Field(default_factory=dict)
    session_id: str = Field(default="default", min_length=1, max_length=128)
    target_agent: str | None = None
    channel: Literal["tool", "outbound", "logs", "internal"] = "tool"

    @field_validator("tool", "session_id")
    @classmethod
    def _reject_control_and_separator_chars(cls, val: str, info: Any) -> str:
        is_sid = info.field_name == "session_id"
        for ch in val:
            if not is_sid and ch in ("\t", "\u200b"):
                continue
            cat = unicodedata.category(ch)
            if ord(ch) < 32 or ord(ch) == 127 or cat in {"Cc", "Cf", "Zl", "Zp"} or (is_sid and ch == "/"):
                raise ValueError(f"invalid characters in {info.field_name}")
        if not val.strip():
            raise ValueError(f"invalid characters in {info.field_name}")
        return val


class SessionState(_Model):
    """Admin-controlled session security attributes (never writable by the agent)."""
    session_id: str = "default"
    human_approval: bool = False
    approved_tools: list[str] = Field(default_factory=list)
    last_step_up_ts: float | None = None  # Unix epoch seconds, set by admin only
    approval_flag: bool = False
    reviewed_tools: list[str] = Field(default_factory=list)
    status: Literal["active", "ended", "revoked", "compromised"] = "active"
    ended_at: float | None = None
    revoked_before_ts: float = 0.0
    lease_until_ts: float | None = None
    last_active_wall: float | None = None
    last_active_mono: float | None = None


class Finding(_Model):
    """Redacted detector hit — NEVER stores raw PII values."""
    entity: str
    field: str
    score: float = Field(ge=0.0, le=1.0)
    redacted: str  # e.g. "[REDACTED:CREDIT_CARD]" or "****1234"
    via: str = "spacy:en"  # "spacy:en" | "spacy:home_location" | "regex" | "custom" | "base64" | "spacy:<lang>"
    # known: a vault value or a honeytoken; strong: a real format or a cue word; weak: only a checksum or raw bytes
    evidence: Literal["known", "strong", "weak"] = "strong"
    # keyed hashes of the doubtful numbers behind a weak finding, for `SessionWindow.approve`; never written out
    number_tags: frozenset[str] = Field(default=frozenset(), exclude=True, repr=False)


class RuleMatch(_Model):
    """One law that triggered during evaluation."""
    law_id: str
    rule_type: Literal["data", "action"]
    verdict: Verdict
    nl: str
    reason: str
    findings: list[Finding] = Field(default_factory=list)


class Decision(_Model):
    """Deterministic enforcement verdict returned by engine.evaluate()."""
    outcome: Literal["allow", "deny", "escalate"]
    tool: str
    session_id: str
    matched: list[RuleMatch] = Field(default_factory=list)
    reason: str
    evaluated_at: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )


class ReceiptClause(_Model):
    """One clause of the law text and the laws it became."""
    text: str
    rule_ids: list[str] = Field(default_factory=list)


class Receipt(_Model):
    """What the administrator compiled and signed. All text is masked before it gets here."""
    source: str
    clauses: list[ReceiptClause]
    readback: str
    route: str
    model: str | None = None  # SHA-256 of the parser model, or None when no model was used
    questions: list[str] = Field(default_factory=list)
    overridden: bool = False
    preview: list[dict[str, str]] = Field(default_factory=list)
    law_bindings: list[dict[str, str]] = Field(default_factory=list)


class AuditEntry(_Model):
    """One readable event of the log. It names entity types, laws and hashes, never raw values."""
    seq: int = Field(ge=1)
    ts: str
    tool: str
    session_id: str
    outcome: Literal["allow", "deny", "escalate", "error", "law_change",
                     "escalate_requested", "escalate_approved", "escalate_denied", "escalate_timeout",
                     "tool_quarantined", "tool_approved", "honeytoken_tripped",
                     "admin_session_update", "admin_session_token", "admin_session_revoke",
                     "admin_session_reset", "admin_session_end", "warrant_issued", "honeytoken_planted",
                     "response_denied", "code_scan_denied"]
    matched_law_ids: list[str] = Field(default_factory=list)
    matched_nl: list[str] = Field(default_factory=list)
    detected_entities: list[str] = Field(default_factory=list)  # entity types only
    reason: str
    prev_hash: str
    entry_hash: str  # HMAC-SHA256 over the previous entry_hash and this event
    call_hash: str | None = None  # SHA-256 of a held call, never the call itself
    warrant_id: str | None = None
    receipt: Receipt | None = None  # set on "law_change"
