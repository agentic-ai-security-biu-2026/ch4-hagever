"""Keep secrets of tool responses in memory, and give the agent a handle in place of each one.

A handle goes back to the real value only as a whole argument of a tool that an administrator approved for it.
A session that read a secret which cannot be replaced by a handle is marked as tainted.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
import secrets
import threading
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from enforcer.detectors import (
    _AWS_SECRET_KEY_RE, _B64_SPACED2_RE, _HEX_0X_LIST_RE, B32_TOKEN_RE, B64_TOKEN_RE, B64_WRAPPED_RE, HEX_PAIRS_RE,
    HEX_TOKEN_RE, IBAN_RE, NER_TARGETS, PII_ENTITIES, REV_B64_TOKEN_RE, SECRET_VALUE_RE, SPACY_LABELS,
    SPAN_ENTITY_RULES, DecodeMeta, _is_benign_rot13_sk_slug, _is_secret_value, _rule_hits_text, _rule_match_spans,
    canonicalize_text, canonicalize_with_map, custom_value_spans, get_en_ner, iter_decoded_texts, load_tables,
    valid_card_number, valid_iban, valid_il_id, view_spans,
)
from enforcer.honeytokens import HoneytokenRegistry, PlantedToken
from enforcer.known_values import LIMIT, KnownValue, KnownValues
from enforcer.registry import FORBIDDEN_DETOKENIZE_CATS
from enforcer.store import Parsed, State
from enforcer.types import Finding, ToolCall

HANDLE_RE = re.compile(r"<<REF:([A-Z_]+):([0-9a-f]{16})>>")
_KEEP_HANDLES_RE = re.compile(r"(<<REF:[A-Z_]+:[0-9a-f]{16}>>)")
_UNINSPECTABLE = "[REDACTED:UNINSPECTABLE_PAYLOAD]"
_CANARY_MAP = load_tables("vault")["canary_map"]
_BENIGN_SPLIT_KEYS = frozenset(load_tables("vault")["benign_split_keys"])
_ENCODED_RES = (
    re.compile(r"[^\s\"'<>]*&#(?:\d{2,7}|[xX][0-9a-fA-F]{2,6});[^\s\"'<>]*"),
    re.compile(r"[^\s\"'<>]*(?:\\u[0-9a-fA-F]{4}|\\x[0-9a-fA-F]{2}|\\[0-3][0-7]{2})[^\s\"'<>]*"),
    re.compile(r"[^\s\"'<>]*%[0-9A-Fa-f]{2}[^\s\"'<>]*"),
    REV_B64_TOKEN_RE, B64_TOKEN_RE, B64_WRAPPED_RE, _B64_SPACED2_RE, HEX_TOKEN_RE, HEX_PAIRS_RE, _HEX_0X_LIST_RE,
    B32_TOKEN_RE,
)
_ESCAPED_CHAR_RE = re.compile(
    r"\\u([0-9a-fA-F]{4})|\\x([0-9a-fA-F]{2})|&#[xX]([0-9a-fA-F]{2,6});|%([0-9A-Fa-f]{2})"
    r"|\\([0-3][0-7]{2})|&#(\d{2,7});"
)
_ESCAPE_BASE = {5: 8, 6: 10}  # by group number; the other groups are hexadecimal
_OPENING_TAG_RE = re.compile(r"<([A-Za-z][A-Za-z0-9]*)[^<>]*>")
_CLOSING_TAG_RE = re.compile(r"</([A-Za-z][A-Za-z0-9]*)\s*>")
_META_DOMAIN = b"policy-compiler:vault-meta:v1"
_LABELED_DIGITS_RE = re.compile(r"(?:([A-Za-z_][A-Za-z0-9_\-]{0,11})\s*[:=#]\s*|#\s*)?([\d\s.\-/,_:|]+)")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{1,2}-\d{1,2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:?\d{2})?)?")
_MAX_JSON_DEPTH = 8
_MAX_PIECES = 256


class _Uninspectable(Exception):
    """A text is packed too deeply or too large to be searched."""


class _Secret(NamedTuple):
    entity: str
    token_id: str | None = None  # set for a honeytoken


class _Span(NamedTuple):
    start: int
    end: int
    priority: int
    secret: _Secret


@dataclass
class _Scrub:
    """What one tool response is searched for, and the handles that replaced something in it."""
    session_id: str
    targets: set[str]
    custom_values: list[str]
    tokens: dict[str, PlantedToken]
    meta: dict[str, dict[str, Any]]
    minted: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.known = KnownValues(token.value for token in self.tokens.values())

    def canary(self, token_id: str) -> _Secret:
        category = self.tokens[token_id].category
        fallback = re.sub(r"[^A-Z_]", "_", category.upper()).strip("_") or "CANARY"
        return _Secret(_CANARY_MAP.get(category.lower(), fallback), token_id)


@dataclass
class _Leaf:
    """One value of a response, which may hold a piece of a secret that was split over several values."""
    parent: dict[Any, Any] | list[Any]
    key: Any
    raw: str
    text: str
    digits: str | None
    is_benign: bool


def _canonical(entity: str, raw: str) -> str:
    """One spelling for equal values, so that a value always gets the same handle."""
    cleaned = canonicalize_text(raw, strip_html=True)
    if entity in ("CREDIT_CARD", "IL_ID"):
        return re.sub(r"\D", "", cleaned)
    if entity == "IBAN_CODE":
        return re.sub(r"[\s.\-/_:|]+", "", cleaned).upper()
    if entity == "EMAIL_ADDRESS":
        return cleaned.lower()
    return re.sub(r"[^\d+]", "", cleaned) if entity == "PHONE_NUMBER" else cleaned


def _is_mirrored_secret(text: str) -> bool:
    return _is_secret_value(text) and not _is_benign_rot13_sk_slug(text)


def _decoded(text: str) -> list[str]:
    meta = DecodeMeta()
    found = [layer for layer, _, is_dec in iter_decoded_texts(text, allow_opaque_binary=False, meta=meta) if is_dec]
    if meta.oversize or meta.depth_exceeded:
        raise _Uninspectable
    return found


def _find_secret(text: str, ctx: _Scrub) -> _Secret | None:
    """First secret in a text that was decoded from a response."""
    for token_id in ctx.known.match(text):
        return ctx.canary(token_id)
    for entity, _, patterns, check in SPAN_ENTITY_RULES:
        if entity in ctx.targets and _rule_hits_text(text, entity, patterns, check):
            return _Secret(entity)
    if any(custom_value_spans(text, value) for value in ctx.custom_values):
        return _Secret("OTHER")
    return None


def _find_encoded_secret(text: str, ctx: _Scrub) -> _Secret | None:
    return next(filter(None, (_find_secret(layer, ctx) for layer in _decoded(text))), None)


def _encoded_spans(text: str, ctx: _Scrub) -> Iterator[_Span]:
    for pattern in _ENCODED_RES:
        for match in pattern.finditer(text):
            secret = _find_encoded_secret(match.group(0), ctx)
            if secret is not None:
                yield _Span(match.start(), match.end(), 0, secret)


def _unescaped_char(match: re.Match[str]) -> str:
    code = int(match.group(match.lastindex), _ESCAPE_BASE.get(match.lastindex, 16))
    return chr(code) if code <= 0x10FFFF and not 0xD800 <= code <= 0xDFFF else "\ufffd"


def _readable(text: str) -> tuple[str, list[tuple[int, int]]]:
    """`text` without escapes, HTML and look-alike letters, and for each character its place in `text`."""
    chars: list[str] = []
    places: list[tuple[int, int]] = []
    pos = 0
    for match in _ESCAPED_CHAR_RE.finditer(text):
        chars += [*text[pos:match.start()], _unescaped_char(match)]
        places += [*((i, i + 1) for i in range(pos, match.start())), match.span()]
        pos = match.end()
    chars += text[pos:]
    places += ((i, i + 1) for i in range(pos, len(text)))
    readable, index = canonicalize_with_map("".join(chars), strip_html=True)
    return readable, [places[i] for i in index]


def _ner_spans(text: str, targets: set[str]) -> Iterator[_Span]:
    wanted = targets & NER_TARGETS
    nlp = get_en_ner() if wanted and any(map(str.isalpha, text)) else None
    for offset in range(0, len(text) if nlp is not None else 0, 4000):
        for ent in nlp(text[offset:offset + 4200]).ents:
            entity = SPACY_LABELS.get(ent.label_)
            if entity in wanted:
                yield _Span(offset + ent.start_char, offset + ent.end_char, 9, _Secret(entity))


def _readable_spans(text: str, ctx: _Scrub, allow_ner: bool) -> Iterator[_Span]:
    for token_id, token in ctx.tokens.items():
        for start, end in view_spans(text, token.value.pattern):
            yield _Span(start, end, 0, ctx.canary(token_id))
    for entity, priority, patterns, check in SPAN_ENTITY_RULES:
        if entity in ctx.targets:
            for start, end in _rule_match_spans(text, entity, patterns, check):
                yield _Span(start, end, priority, _Secret(entity))
    mirrored = (("SECRET", 1, SECRET_VALUE_RE, _is_mirrored_secret), ("IBAN_CODE", 3, IBAN_RE, valid_iban))
    for entity, priority, pattern, check in mirrored:
        if entity in ctx.targets:
            for start, end in view_spans(text, pattern, check):
                yield _Span(start, end, priority, _Secret(entity))
    for value in ctx.custom_values:
        for start, end in custom_value_spans(text, value):
            yield _Span(start, end, 8, _Secret("OTHER"))
    if allow_ner:
        yield from _ner_spans(text, ctx.targets)


def _with_tag_pair(text: str, start: int, end: int) -> tuple[int, int]:
    """Widen a span that holds one tag of an HTML element, so that no single tag stays behind."""
    opening = _OPENING_TAG_RE.fullmatch(text, max(0, text.rfind("<", 0, start)), start)
    if opening and f"</{opening.group(1)}" in text[start:end]:
        start = opening.start()
    closing = _CLOSING_TAG_RE.match(text, end)
    if closing and f"<{closing.group(1)}" in text[start:end]:
        end = closing.end()
    return start, end


def _plain_spans(text: str, ctx: _Scrub, allow_ner: bool) -> Iterator[_Span]:
    """Spans in `text` of the secrets that its readable form contains."""
    readable, places = _readable(text)
    for start, end, priority, secret in _readable_spans(readable, ctx, allow_ner):
        if start < end:
            yield _Span(*_with_tag_pair(text, places[start][0], places[end - 1][1]), priority, secret)


def _span_order(span: _Span) -> tuple[int, int, int]:
    return span.start, span.priority, span.start - span.end


def _split_digits(text: str, key: Any) -> tuple[str | None, bool]:
    """Return (digits of a value such as "4111" or "part: 4111", is it an ordinary number such as a page or a port)."""
    match = _LABELED_DIGITS_RE.fullmatch(text) if len(text) <= 32 else None
    digits = re.sub(r"\D", "", match.group(2)) if match and not _ISO_DATE_RE.fullmatch(match.group(2).strip()) else ""
    label = (match.group(1) or "").lower() if match else ""
    is_benign = label in _BENIGN_SPLIT_KEYS or (isinstance(key, str) and key.lower() in _BENIGN_SPLIT_KEYS)
    return (digits if 0 < len(digits) <= 16 else None), is_benign


def _leaves(node: Any) -> Iterator[_Leaf]:
    for key, value in list(node.items() if isinstance(node, dict) else enumerate(node)):
        if isinstance(value, (dict, list)):
            yield from _leaves(value)
            continue
        if isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 99_999_999:
            value = str(value)
        if not isinstance(value, str) or HANDLE_RE.search(value) or "[REDACTED:" in value:
            continue
        text = canonicalize_text(value, strip_html=True).strip()
        if text and not _ISO_DATE_RE.fullmatch(text):
            yield _Leaf(node, key, value, text, *_split_digits(text, key))


def _split_number(leaves: list[_Leaf], ctx: _Scrub, any_distance: bool) -> tuple[_Secret, str] | None:
    """A card, ID or honeytoken whose digits are cut over `leaves`, and those digits."""
    parts = [leaf.digits for leaf in leaves if leaf.digits]
    if len(parts) < len(leaves) or sum(not leaf.is_benign for leaf in leaves) < 2:
        return None
    digits = "".join(parts)
    for token_id, token in ctx.tokens.items():
        if token.value.digits == digits:
            return ctx.canary(token_id), digits
    is_cut_evenly = sum(len(part) >= 3 for part in parts) >= 2 or (len(parts) >= 9 and len(digits) == len(parts))
    if not is_cut_evenly:
        return None
    if "CREDIT_CARD" in ctx.targets and valid_card_number(digits):
        return _Secret("CREDIT_CARD"), digits
    is_id = not any_distance and "IL_ID" in ctx.targets and valid_il_id(digits)
    return (_Secret("IL_ID"), digits) if is_id else None


def _split_text(leaves: list[_Leaf], ctx: _Scrub) -> tuple[_Secret, str] | None:
    """A honeytoken, secret or IBAN that starts in the first of `leaves` and ends in the last, and their text."""
    texts = [leaf.text for leaf in leaves]
    if any(len(text) > 32 or re.search(r"\s", text) for text in texts):
        return None
    joined = "".join(texts)
    rules = [(ctx.canary(token_id), token.value.pattern, None) for token_id, token in ctx.tokens.items()]
    if "SECRET" in ctx.targets:
        rules += [(_Secret("SECRET"), SECRET_VALUE_RE, None), (_Secret("SECRET"), _AWS_SECRET_KEY_RE, None)]
    if "IBAN_CODE" in ctx.targets:
        rules.append((_Secret("IBAN_CODE"), IBAN_RE, valid_iban))
    first_end, last_start = len(texts[0]), len(joined) - len(texts[-1])
    for secret, pattern, check in rules:
        for match in pattern.finditer(joined):
            if match.start() < first_end and match.end() > last_start and (check is None or check(match.group(0))):
                return secret, "".join(leaf.raw for leaf in leaves)
    return None


def _continues_secret(raw: str, leaf: _Leaf) -> bool:
    """True when `leaf` looks like one more piece of the secret `raw`, not like an ordinary word after it."""
    return (
        6 <= len(leaf.text) <= 32 and bool(re.search(r"[\dA-Z_-]", leaf.text))
        and bool(SECRET_VALUE_RE.fullmatch(raw + leaf.raw))
    )


def _split_at(leaves: list[_Leaf], ctx: _Scrub, any_distance: bool) -> tuple[_Secret, str, int] | None:
    """The longest secret that starts in the first of `leaves`: (what it is, its value, number of pieces)."""
    short = next((i for i, leaf in enumerate(leaves[:19]) if not leaf.digits or len(leaf.digits) > 4), len(leaves[:19]))
    for size in range(max(short, len(leaves[:8])), 1, -1):
        found = _split_number(leaves[:size], ctx, any_distance)
        if found is None and not any_distance:
            found = _split_text(leaves[:size], ctx)
        if found is None:
            continue
        secret, raw = found
        while secret == _Secret("SECRET") and size < len(leaves) and _continues_secret(raw, leaves[size]):
            raw += leaves[size].raw
            size += 1
        return secret, raw, size
    return None


def _known_finding(entity: str, via: str) -> Finding:
    return Finding(entity=entity, field="args", score=1.0, redacted=f"[REDACTED:{entity}]", via=via, evidence="known")


def _deny_detokenize(found: dict[str, str | None], reason: str) -> dict[str, Any]:
    entities = sorted({entity or "VAULT_HANDLE" for entity in found.values()})
    findings = [_known_finding(entity, "vault_handle") for entity in entities]
    return {"action": "deny", "error": "vault_detokenization_denied", "reason": reason, "findings": findings}


def _known_handles(meta: dict[str, dict[str, Any]]) -> KnownValues:
    return KnownValues((KnownValue(handle_id, handle_id, is_handle=True) for handle_id in meta), HANDLE_RE)


class DataVault:
    """The secret values themselves are only in memory. The state holds what a handle is, never its value."""

    def __init__(self, state: State | None = None, *, hmac_key: bytes | None = None) -> None:
        self._state = state or State()
        self._lock = threading.RLock()
        key = hmac_key if hmac_key is not None else secrets.token_bytes(32)
        self._meta_key = hmac.new(key, _META_DOMAIN, hashlib.sha256).digest()
        self._handles = Parsed(self._state, "vault_meta", _known_handles)
        self._ram: dict[tuple[str, str], str] = {}
        self._rev: dict[tuple[str, str, str], str] = {}

    def _mint(self, ctx: _Scrub, secret: _Secret, raw: str) -> str:
        """Return the handle for `raw`, a new one unless this session already has one for the same value."""
        entity, token_id = secret
        canonical = _canonical(entity, raw)
        handle_id = self._rev.get((ctx.session_id, entity, canonical))
        if handle_id is None or handle_id not in ctx.meta:
            handle_id = secrets.token_hex(8)
            self._ram[(ctx.session_id, handle_id)] = raw
            self._rev[(ctx.session_id, entity, canonical)] = handle_id
            ctx.meta[handle_id] = {
                "session_id": ctx.session_id, "entity": entity, "is_canary": token_id is not None, "token_id": token_id,
                "value_hmac": hmac.new(self._meta_key, canonical.encode("utf-8"), hashlib.sha256).hexdigest(),
            }
            ctx.minted.append({
                "handle": f"<<REF:{entity}:{handle_id}>>", "handle_id": handle_id, "entity": entity,
                "is_canary": token_id is not None, "token_id": token_id,
            })
        return f"<<REF:{entity}:{handle_id}>>"

    def _replace(self, text: str, spans: Iterable[_Span], ctx: _Scrub) -> str:
        """Put handles in place of `spans`. Where two overlap, the first and most specific one wins."""
        handles = [match.span() for match in HANDLE_RE.finditer(text)]
        parts: list[str] = []
        done = 0
        for start, end, _, secret in sorted(spans, key=_span_order):
            if start >= done and not any(start < last and first < end for first, last in handles):
                parts += (text[done:start], self._mint(ctx, secret, text[start:end]))
                done = end
        return "".join([*parts, text[done:]])

    def _replace_undecoded(self, text: str, ctx: _Scrub) -> str:
        """Replace whole stretches between handles that still decode to a secret whose place is not clear."""
        parts = _KEEP_HANDLES_RE.split(text)
        for i in range(0, len(parts), 2):
            stretch = parts[i].strip()
            secret = _find_encoded_secret(stretch, ctx)
            if secret is not None:
                parts[i] = parts[i].replace(stretch, self._mint(ctx, secret, stretch))
        return "".join(parts)

    def _scrub_text(self, text: str, ctx: _Scrub, *, allow_ner: bool = True) -> str:
        try:
            is_encoded = bool(_decoded(text))
            if is_encoded:
                text = self._replace(text, _encoded_spans(text, ctx), ctx)
            text = self._replace(text, _plain_spans(text, ctx, allow_ner), ctx)
            return self._replace_undecoded(text, ctx) if is_encoded else text
        except _Uninspectable:
            return _UNINSPECTABLE

    def _scrub_json(self, text: str, ctx: _Scrub, depth: int) -> str | None:
        """Scrub JSON that is inside a string. Return None when `text` is not JSON."""
        stripped = text.strip()
        if not (2 <= len(stripped) <= 65536 and stripped[0] in "{["):
            return None
        try:
            parsed = json.loads(stripped)
        except (ValueError, RecursionError):
            return None
        if depth >= _MAX_JSON_DEPTH:
            return _UNINSPECTABLE
        scrubbed = self._scrub_tree(parsed, ctx, depth + 1)
        return text if scrubbed == parsed else json.dumps(scrubbed, ensure_ascii=False)

    def _scrub(self, value: Any, ctx: _Scrub, depth: int) -> Any:
        """Copy `value` with handles in place of the secrets that are whole in one string or number."""
        if isinstance(value, str):
            as_json = self._scrub_json(value, ctx, depth)
            return self._scrub_text(value, ctx) if as_json is None else as_json
        if isinstance(value, dict):
            return {
                self._scrub_text(key, ctx, allow_ner=False) if isinstance(key, str) else key:
                self._scrub(item, ctx, depth) for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [self._scrub(item, ctx, depth) for item in value]
        is_number = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        if is_number and value == int(value) and abs(value) >= 10**8:
            text = str(int(value))
            scrubbed = self._scrub_text(text, ctx)
            return value if scrubbed == text else scrubbed
        return value

    def _scrub_tree(self, value: Any, ctx: _Scrub, depth: int = 0) -> Any:
        """Scrub `value`, then the secrets that are split over several of its values."""
        copy = self._scrub(value, ctx, depth)
        if isinstance(copy, (dict, list)):
            leaves = self._scrub_split(list(_leaves(copy)), ctx, any_distance=False)
            numbers = self._scrub_split([leaf for leaf in leaves if leaf.digits], ctx, any_distance=True)
            self._scrub_split([leaf for leaf in numbers if not leaf.is_benign], ctx, any_distance=True)
        return copy

    def _scrub_split(self, leaves: list[_Leaf], ctx: _Scrub, *, any_distance: bool) -> list[_Leaf]:
        """Replace secrets that are cut over neighbours in `leaves`. Return the leaves that held no piece."""
        rest: list[_Leaf] = []
        pos = 0
        while pos < len(leaves):
            found = _split_at(leaves[pos:pos + _MAX_PIECES], ctx, any_distance)
            if found is None:
                rest.append(leaves[pos])
                pos += 1
                continue
            secret, raw, size = found
            for leaf in leaves[pos:pos + size]:
                leaf.parent[leaf.key] = f"[REDACTED:{secret.entity}_PART]"
            leaves[pos].parent[leaves[pos].key] = self._mint(ctx, secret, raw)
            pos += size
        return rest

    def scrub_response(
        self, session_id: str, tool: str, result: Any, *, active_entities: Iterable[str],
        custom_values: Iterable[str] = (), honeytokens: HoneytokenRegistry | None = None,
        is_unscrubbable_tool: bool = False, ts: str = "",
    ) -> tuple[Any, dict[str, Any]]:
        """Return the response with a handle in place of each secret, and what was done."""
        targets = {str(entity).strip().upper() for entity in active_entities} - {""}
        if "PII" in targets:
            targets = targets - {"PII"} | set(PII_ENTITIES)
        values = {canonicalize_text(value).strip() for value in custom_values if value} - {""}
        tokens = {token.token_id: token for token in honeytokens.snapshot_tokens()} if honeytokens is not None else {}
        with self._lock:
            meta = self._state.section("vault_meta")
            ctx = _Scrub(session_id, targets, sorted(values, key=len, reverse=True), tokens, meta)
            scrubbed = self._scrub_tree(result, ctx)
            for item in ctx.minted:
                self._state.put(("vault_meta", item["handle_id"]), meta[item["handle_id"]])
            if is_unscrubbable_tool:
                self._taint(session_id, tool, targets | ({"OTHER"} if values else set()) or {"SECRET"}, ts)
            is_changed = bool(ctx.minted) or is_unscrubbable_tool
            return scrubbed, {"minted": ctx.minted, "tainted": is_unscrubbable_tool, "dirty": is_changed}

    def _taint(self, session_id: str, tool: str, entities: set[str], ts: str) -> None:
        record = self.get_taint(session_id) or {}
        self._state.put(("taint", session_id), {
            "tools": sorted({*record.get("tools", []), tool}),
            "entities": sorted({*record.get("entities", []), *entities}),
            "tainted_at": ts or record.get("tainted_at", ""),
        })

    def check_and_detokenize(
        self, session_id: str, call: ToolCall, *, registry: Any, is_outbound: bool, is_code_exec: bool
    ) -> dict[str, Any]:
        """Decide what the handles in a call mean: allow, deny, a tripped honeytoken, a taint, or the real values."""
        is_egress = bool(is_outbound or is_code_exec or call.channel == "outbound" or call.target_agent)
        whole = {str(key): HANDLE_RE.fullmatch(value) for key, value in call.args.items() if isinstance(value, str)}
        sinks = {key: (match.group(1), match.group(2)) for key, match in whole.items() if match}
        others = {str(key): None if str(key) in sinks else value for key, value in call.args.items()}
        with self._lock:
            meta = self._state.section("vault_meta")
            hidden = {hit.name for hit in self._handles.load().scan([others, call.target_agent])} - {LIMIT}
            found = {handle_id: meta.get(handle_id, {}).get("entity") for handle_id in hidden}
            found.update((handle_id, entity) for entity, handle_id in sinks.values())
            if not found:
                taint = self.get_taint(session_id) if is_egress else None
                return {"action": "allow"} if taint is None else {"action": "tainted", "taint": taint}
            canaries = {str(meta[h].get("token_id") or h) for h in found if meta.get(h, {}).get("is_canary")}
            if canaries and is_egress:
                findings = [_known_finding("HONEYTOKEN:CANARY", "vault_canary_handle") for _ in canaries]
                return {"action": "honeytoken_tripped", "token_ids": sorted(canaries), "findings": findings}
            if is_egress:
                return _deny_detokenize(found, "vault handle forbidden on outbound/code_execution/delegated call")
            return self._detokenize(session_id, call, registry, sinks, found, is_hidden=bool(hidden))

    def _detokenize(
        self, session_id: str, call: ToolCall, registry: Any, sinks: dict[str, tuple[str, str]],
        found: dict[str, str | None], is_hidden: bool,
    ) -> dict[str, Any]:
        """Put the real values into the arguments that an administrator approved for them, or deny."""
        tool = registry.load().get(call.tool) if registry is not None and registry.is_approved(call.tool) else None
        if tool is None:
            return _deny_detokenize(found, "vault handle forbidden on unapproved tool")
        if set(tool.categories) & FORBIDDEN_DETOKENIZE_CATS or tool.fs_write:
            return _deny_detokenize(found, "vault handle forbidden on dangerous or fs_write tool")
        if is_hidden:
            return _deny_detokenize(found, "vault handle must appear verbatim as an explicit detokenize sink parameter")
        args = dict(call.args)
        for key, (label, handle_id) in sinks.items():
            record = self._state.get("vault_meta", handle_id)
            if record is None or record["session_id"] != session_id:
                return _deny_detokenize(found, "vault handle does not belong to this session")
            if record["entity"] != label or label not in (tool.detokenize_sinks or {}).get(key, ()):
                message = f"parameter '{key}' is not an authorized detokenize sink for {record['entity']}"
                return _deny_detokenize(found, message)
            if (session_id, handle_id) not in self._ram:
                return _deny_detokenize(found, "vault handle unavailable in RAM (fail-closed)")
            args[key] = self._ram[(session_id, handle_id)]
        return {"action": "detokenize", "args": args, "entities": sorted({label for label, _ in sinks.values()})}

    def is_tainted(self, session_id: str) -> bool:
        return self.get_taint(session_id) is not None

    def get_taint(self, session_id: str) -> dict[str, Any] | None:
        return self._state.get("taint", session_id)

    def all_tainted(self) -> dict[str, dict[str, Any]]:
        return self._state.section("taint")

    def untaint(self, session_id: str) -> None:
        self._state.put(("taint", session_id), None)

    def drop_handles(self, session_id: str) -> None:
        """Stage the removal of every handle of a session. `forget` then clears the values from memory."""
        for hid, meta in self._state.section("vault_meta").items():
            if meta["session_id"] == session_id:
                self._state.put(("vault_meta", hid), None)

    def forget(self, session_id: str) -> None:
        with self._lock:
            self._ram = {key: raw for key, raw in self._ram.items() if key[0] != session_id}
            self._rev = {key: hid for key, hid in self._rev.items() if key[0] != session_id}
