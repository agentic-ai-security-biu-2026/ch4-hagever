"""Output and training-record Pydantic v2 schemas. Closed vocabularies come from labels.py."""
import ipaddress
import posixpath
import re
from typing import Annotated, Literal
import zoneinfo

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_serializer, model_validator

from parser.categories import RISK_CATEGORIES
from parser.labels import HEADS, SPAN_TAGS

MAX_TEXT = 1000  # input is untrusted: cap its length
MAX_WITHIN_S = 86400 * 365  # cap recency/grace windows at 1 year
TZ = "Asia/Jerusalem"
_VALID_TZS = frozenset(zoneinfo.available_timezones()) | {"UTC"}

Lang = Literal["en", "he", "mixed", "ru", "ar", "de", "fr", "es"]
Verdict = Literal[tuple(HEADS["verdict"])]
Entity = Literal[tuple(HEADS["entity"])]
Scope = Literal[tuple(HEADS["scope"])]
Require = Literal[tuple(HEADS["require"])]
Reason = Literal[tuple(r for r in HEADS["reject_reason"] if r != "none")]
RiskCategory = Literal[tuple(RISK_CATEGORIES)]
HHMM = Annotated[str, Field(pattern=r"^([01]\d|2[0-3]):[0-5]\d$")]
Text = Annotated[str, Field(min_length=1, max_length=MAX_TEXT)]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Budget(_Model):
    """Cumulative rate/amount cap over a session, hour, or day window."""
    max_calls: int | None = Field(default=None, gt=0)
    max_amount: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    amount_field: str = "amount"
    currency: str | None = None
    window: Literal["session", "day", "hour"] = "session"

    @model_validator(mode="after")
    def _has_limit(self):
        if self.max_calls is None and self.max_amount is None:
            raise ValueError("budget requires at least one of max_calls or max_amount")
        return self


def _check(rule):
    """Shared by DataRule and ActionRule. assumed = the hours were guessed (business-hours default, or no AM/PM)."""
    if rule.assumed and rule.allowed_hours is None:
        raise ValueError("assumed needs allowed_hours")
    if (rule.scope == "target_agent") != (rule.target is not None):
        raise ValueError("target is required exactly when scope is target_agent")
    if rule.tz is not None and rule.tz not in _VALID_TZS:
        raise ValueError(f"invalid timezone: {rule.tz!r}")


class DataRule(_Model):
    id: str = "auto"
    type: Literal["data"] = "data"
    nl: Text
    lang: Lang
    entities: list[Entity] = Field(min_length=1)
    custom_value: str | None = None
    scope: Scope = "all_outbound"
    target: str | None = None
    allowed_hours: tuple[HHMM, HHMM] | None = None
    tz: str | None = None  # set to TZ when allowed_hours is set
    assumed: bool = False
    verdict: Verdict = "deny"
    categories: list[RiskCategory] = Field(default_factory=list)

    @field_validator("entities")
    @classmethod
    def _canonical(cls, v):  # one order (labels.py), so equal sets give equal JSON
        return sorted(set(v), key=HEADS["entity"].index)

    @field_validator("categories")
    @classmethod
    def _canonical_categories(cls, v):
        return sorted(set(v), key=RISK_CATEGORIES.index)

    @model_validator(mode="after")
    def _consistent(self):
        _check(self)
        if self.allowed_hours and self.tz is None:
            self.tz = TZ
        if ("OTHER" in self.entities) != (self.custom_value is not None):
            raise ValueError("custom_value is required exactly when entities has OTHER")
        return self


_HOST_PORT = re.compile(r"(?:^[^\[:]+|\]):")


def _ipv6_in_brackets(address: str, error: str) -> str:
    try:
        return f"[{ipaddress.IPv6Address(address)}]"
    except ValueError:
        raise ValueError(error) from None


def _split_host_port(entry: str, error: str, ipv6_error: str) -> tuple[str, str]:
    """(host, ":port" or "") of an entry in lower case. An IPv6 address gets brackets: it has colons of its own."""
    if entry.startswith("[") and "]" in entry:
        inner, rest = entry[1:].split("]", 1)
        return _ipv6_in_brackets(inner, ipv6_error), rest
    if "[" in entry or "]" in entry:
        raise ValueError(error)
    if entry.count(":") > 1:
        return _ipv6_in_brackets(entry, error), ""
    name, colon, port = entry.partition(":")
    host = name.rstrip(".")
    if not host or host.startswith(".") or ".." in host:
        raise ValueError(error)
    return host, colon + port


def _norm_host_entry(raw: str) -> str:
    s, error = raw.strip().strip("`'\"").lower(), f"invalid host_allowlist entry: {raw!r}"
    if not s or any(ch.isspace() or ch in "@/\\?#" for ch in s):
        raise ValueError(error)
    host, rest = _split_host_port(s, error, f"invalid IPv6 host_allowlist entry: {raw!r}")
    if not rest:
        return host
    port_s = rest[1:] if rest.startswith(":") else ""
    if port_s != "*" and (not port_s.isdigit() or not (1 <= int(port_s) <= 65535)):
        raise ValueError(f"invalid port in host_allowlist entry: {raw!r}")
    return f"{host}:{port_s if port_s == '*' else int(port_s)}"


class ActionRule(_Model):
    id: str = "auto"
    type: Literal["action"] = "action"
    nl: Text
    lang: Lang
    tool: str | None = None  # None = any tool / unnamed tool class
    require: Require = "none"
    within_s: int | None = Field(default=None, gt=0, le=MAX_WITHIN_S)
    scope: Scope = "n/a"  # v3: where the action sends to ("upload files to 3rd party websites")
    target: str | None = None
    allowed_hours: tuple[HHMM, HHMM] | None = None
    tz: str = TZ
    assumed: bool = False
    verdict: Verdict = "deny"
    categories: list[RiskCategory] = Field(default_factory=list)
    budget: Budget | None = None
    path_prefixes: list[str] = Field(default_factory=list)
    host_allowlist: list[str] = Field(default_factory=list)
    except_tools: list[str] = Field(default_factory=list)  # the rule covers every tool that is not listed here
    denied_hosts: list[str] = Field(default_factory=list)  # the rule covers calls to these hosts and their subdomains

    @property
    def path_prefix(self) -> str | None:
        return self.path_prefixes[0] if self.path_prefixes else None

    @model_validator(mode="before")
    @classmethod
    def _compat_path_prefix(cls, data):
        if isinstance(data, dict) and "path_prefix" in data:
            data = dict(data)
            pp = data.pop("path_prefix")
            if pp is not None and not data.get("path_prefixes"):
                data["path_prefixes"] = [pp]
        return data

    @field_validator("categories")
    @classmethod
    def _canonical_categories(cls, v):
        return sorted(set(v), key=RISK_CATEGORIES.index)

    @field_validator("path_prefixes")
    @classmethod
    def _norm_path_prefixes(cls, v):
        out: set[str] = set()
        for raw in v:
            p = raw.strip().strip("`'\"").replace("\\", "/")
            if not p or "\x00" in p or not p.startswith("/") or p.startswith("//"):
                raise ValueError("path_prefixes entries must be absolute single-slash paths without NUL bytes")
            np = posixpath.normpath(p)
            if not np.startswith("/") or np.startswith("//"):
                raise ValueError("path_prefixes entries must normalize to an absolute single-slash path")
            out.add(np)
        return sorted(out)

    @field_validator("host_allowlist")
    @classmethod
    def _canonical_hosts(cls, v):
        return sorted({_norm_host_entry(h) for h in v if h and h.strip()})

    @field_validator("except_tools")
    @classmethod
    def _canonical_tools(cls, v):
        names = {t.strip().strip("`'\"").casefold() for t in v}
        if not all(re.fullmatch(r"[\w./-]+", name) for name in names):
            raise ValueError("except_tools entries must be plain tool names")
        return sorted(names)

    @field_validator("denied_hosts")
    @classmethod
    def _canonical_denied_hosts(cls, v):
        hosts = {_norm_host_entry(h.strip().removeprefix("*.")) for h in v}
        if any(_HOST_PORT.search(h) for h in hosts):
            raise ValueError("denied_hosts entries cover the whole host and cannot name a port")
        return sorted(hosts)

    @model_validator(mode="after")
    def _consistent(self):
        _check(self)
        narrowed = self.categories or self.path_prefixes or self.host_allowlist or self.budget
        if self.except_tools and (self.tool is not None or narrowed or self.denied_hosts):
            raise ValueError("except_tools covers all other tools, so it cannot be combined with another target")
        if self.denied_hosts and narrowed:
            raise ValueError("denied_hosts cannot be combined with categories, budget, path_prefixes or host_allowlist")
        if (self.require == "time_window") != (self.allowed_hours is not None):
            raise ValueError("allowed_hours is required exactly when require is time_window")
        return self

    @model_serializer(mode="wrap")
    def _omit_unused_targets(self, dump):
        """Leave the two newest fields out when empty, so stored laws that do not use them keep their old form."""
        out = dump(self)
        return {k: v for k, v in out.items() if v or k not in ("except_tools", "denied_hosts")}


class Reject(_Model):
    type: Literal["reject"] = "reject"
    reason: Reason
    nl: Text


Rule = Annotated[DataRule | ActionRule, Field(discriminator="type")]
Output = Annotated[DataRule | ActionRule | Reject, Field(discriminator="type")]


class Clause(_Model):
    """One clause of the law as written, and the positions in ParseResult.rules that came from it."""
    text: str
    rules: list[int] = []


class ParseResult(_Model):
    rules: list[Rule] | None = None
    rejected: Reject | None = None
    confidence: dict[str, float] = {}
    low_confidence: bool = False
    readback: str
    clarifications: list[str] = []  # v3: questions for the user; non-empty forces low_confidence
    clauses: list[Clause] = []

    @model_validator(mode="after")
    def _one_outcome(self):
        if bool(self.rules) == (self.rejected is not None):
            raise ValueError("exactly one of rules (non-empty) or rejected must be set")
        return self


# --- training data record ---

class Span(_Model):
    start: int = Field(ge=0)
    end: int
    tag: Literal[tuple(SPAN_TAGS)]


class Labels(_Model):
    """Sentence-head labels; None = head does not apply (masked in training)."""
    type: Literal[tuple(HEADS["type"])]
    reject_reason: Literal[tuple(HEADS["reject_reason"])] = "none"
    verdict: Verdict | None = None
    entity: list[Entity] | None = None
    scope: Literal[tuple(HEADS["scope"])] | None = None
    require: Require | None = None


class Record(_Model):
    text: Text
    lang: Lang
    template_id: str
    style: Literal["casual", "formal"]
    labels: Labels
    spans: list[Span] = []
    gold_rule: Output | list[Rule]  # list when one law yields several rules (multi-tool)

    @model_validator(mode="after")
    def _spans_in_text(self):
        for s in self.spans:
            if not s.start < s.end <= len(self.text):
                raise ValueError(f"span {s} out of range")
        return self
