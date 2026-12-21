"""Recent outbound messages of each session, to find a secret that was split across several messages."""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
import secrets
from collections.abc import Callable, Iterable, Iterator
from itertools import chain, islice
from typing import Any

from enforcer.detectors import BENIGN_LABEL_NUM_RE, BENIGN_LABEL_WORD_RE, _extract_strings, canonicalize_text
from enforcer.store import State
from enforcer.types import Finding

APPROVED = "approved_numbers"  # state section, by session
_APPROVED_DOMAIN = b"policy-compiler:approved-number:v1"
_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{1,2}-\d{1,2}\b")
_DIGIT_GROUP_RE = re.compile(r"(?<![A-Za-z0-9:])\d{4}(?![A-Za-z0-9:])")
_SHORT_DIGIT_RE = re.compile(r"(?<![A-Za-z0-9:])\d{3,8}(?![A-Za-z0-9:])")
_MAX_SNIPPET_CHARS = 4096
_MAX_OUTBOUND_ITEMS = 1024
_MAX_GROUPS_PER_MSG = 64
_MAX_HISTORY_GROUPS = 16
_MAX_SHORT_PER_MSG = 2
_MAX_LONG_PER_MSG = 8
_MAX_SHORT_CANDIDATES = 16


def _extract_four_digits(text: str) -> list[str]:
    """Groups of four digits, with the word in front when it is a label: "ticket 4411" gives "ticket:4411"."""
    cleaned = _ISO_DATE_RE.sub(" ", text)
    groups: list[str] = []
    for match in _DIGIT_GROUP_RE.finditer(cleaned):
        label = BENIGN_LABEL_WORD_RE.search(cleaned[max(0, match.start() - 16):match.start()])
        groups.append(f"{label.group(1).lower()}:{match.group(0)}" if label else match.group(0))
    return groups[-_MAX_GROUPS_PER_MSG:]


def _unlabeled_digits(text: str) -> list[str]:
    return _SHORT_DIGIT_RE.findall(BENIGN_LABEL_NUM_RE.sub(" ", _ISO_DATE_RE.sub(" ", text)))


def _extract_short_chunks(text: str) -> list[str]:
    chunks = _unlabeled_digits(text)
    if len(chunks) <= _MAX_SHORT_PER_MSG:
        return chunks
    return [chunk for chunk in chunks if len(chunk) >= 5][-_MAX_LONG_PER_MSG:]


def _keep_head_and_tail(text: str) -> str:
    """Shorten a long text to its start, its end, and the digit groups between them."""
    if len(text) <= _MAX_SNIPPET_CHARS:
        return text
    side = _MAX_SNIPPET_CHARS // 2
    middle = " ".join(_unlabeled_digits(text[side:-side])[-_MAX_GROUPS_PER_MSG:])
    side = (_MAX_SNIPPET_CHARS - 2 - len(middle)) // 2
    return f"{text[:side]} {middle} {text[-side:]}"


def _clean_texts(texts: list[str]) -> list[str]:
    return [cleaned for cleaned in (canonicalize_text(text).strip() for text in texts) if cleaned]


def _split_texts(texts: list[str]) -> tuple[list[str], list[str]]:
    """The values and the keys of an outgoing call. They are kept apart, because each may carry its own pieces."""
    return _clean_texts(texts), _clean_texts(getattr(texts, "keys", ()))


def _join_fours(history: list[str], current: list[str]) -> list[str]:
    """Numbers of four groups that start in an earlier message and end in this one.

    Four groups with the same label are ordinary references, such as four ticket numbers.
    """
    def runs(earlier: list[str], now: list[str]) -> Iterator[list[list[str]]]:
        tail = earlier[-_MAX_HISTORY_GROUPS:]
        both = [group.rpartition(":") for group in tail + now]
        for start in range(max(0, len(tail) - 3), min(len(tail), len(both) - 3)):
            yield both[start:start + 4]

    plain = [[group for group in groups if ":" not in group] for groups in (history, current)]
    mixed = (run for run in runs(history, current) if len({label for label, _, _ in run}) > 1)
    return list(dict.fromkeys("".join(digits for _, _, digits in run) for run in chain(runs(*plain), mixed)))


def _join_shorts(history: list[str], current: list[str]) -> list[str]:
    """Numbers as long as an ID or a card that start in an earlier message and end in this one."""
    tail = history[-_MAX_HISTORY_GROUPS:]
    both = tail + current
    numbers = ("".join(both[start:end]) for start in range(len(tail)) for end in range(len(tail) + 1, len(both) + 1))
    return list(islice(dict.fromkeys(n for n in numbers if len(n) == 9 or 13 <= len(n) <= 19), _MAX_SHORT_CANDIDATES))


def _join_short_choices(history: list[list[str]], current: list[str]) -> list[str]:
    """Join all short groups, and also only the first or only the last long group of each message."""
    found = _join_shorts([group for groups in history for group in groups], current)
    for pick in (-1, 0):
        chosen = [groups[pick] for groups in [*history, current] if groups]
        if current and len(current[pick]) >= 5:
            found += _join_shorts([group for group in chosen[:-1] if len(group) >= 5], chosen[-1:])
    return list(dict.fromkeys(found))


class OutboundTexts(list):
    """Normalized outbound value texts with dict keys tracked separately (prevents key/value mixing)."""

    def __init__(self, values: list[str] = (), keys: list[str] = ()):
        super().__init__(values)
        self.keys: list[str] = list(keys)


def extract_outbound_texts(args: Any) -> OutboundTexts:
    vals: list[str] = []
    keys: list[str] = []
    items, _ = _extract_strings(args, max_items=2 * _MAX_OUTBOUND_ITEMS, limit_chunks_per_field=False)
    for _, text, is_key in items:
        cleaned = text.strip()
        if not cleaned:
            continue
        target = keys if is_key else vals
        if len(target) < _MAX_OUTBOUND_ITEMS:
            target.append(_keep_head_and_tail(cleaned))
    return OutboundTexts(vals, keys)


class SessionWindow:
    """Sliding window of outbound messages. Each message is one state entry, so an append stays small.

    It also remembers which doubtful numbers a human let through in a session, as keyed hashes. Without that, an
    approved number would stay in the window and hold every later message for as long as it is there.
    """

    def __init__(
        self, max_messages: int = 16, max_chars: int = 4096, ttl_s: float = 600.0,
        state: State | None = None, hmac_key: bytes | None = None,
    ):
        self.max_messages = max_messages
        self.max_chars = max_chars
        self.ttl_s = ttl_s
        self._state = state or State()
        self._number_key = hmac.new(hmac_key or secrets.token_bytes(32), _APPROVED_DOMAIN, hashlib.sha256).digest()

    def number_tag(self, session_id: str) -> Callable[[str], str | None]:
        """Return a function that gives the keyed hash of a number, or None when a human approved it in this session."""
        approved = self._state.section(APPROVED, session_id)

        def tag(digits: str) -> str | None:
            message = json.dumps([session_id, digits]).encode()
            digest = hmac.new(self._number_key, message, hashlib.sha256).hexdigest()
            return None if digest in approved else digest

        return tag

    def approve(self, session_id: str, findings: Iterable[Finding]) -> None:
        """Stage that a human saw these findings and let the call through."""
        for tag in {tag for finding in findings for tag in finding.number_tags}:
            self._state.put((APPROVED, session_id, tag), True)

    def _recent(self, session_id: str, now_ts: float) -> list[tuple[str, list[Any]]]:
        """Return the messages that still count, oldest first, with their entry numbers."""
        stored = self._state.section("window", session_id)
        ordered = [(number, stored[number]) for number in sorted(stored, key=int)]
        return [item for item in ordered if now_ts - self.ttl_s <= item[1][0] <= now_ts + 5.0][-self.max_messages:]

    def _joined_with_history(self, history: list[tuple[str, list[str], list[str]]], current: list[str]) -> list[str]:
        """Join the values (or the keys) of earlier messages with those of this one, in several ways."""
        earlier = [text for text, _, _ in history if text]
        if not (earlier and current):
            return []
        now = " ".join(current)
        texts = [*earlier, now]
        found = [" ".join(texts), "".join(texts).replace(" ", "")]
        if sum(map(len, texts)) > self.max_chars:
            keep = max(64, self.max_chars // len(texts))
            found.append(" ".join(text[-keep:] for text in texts))
        fours = _join_fours([group for _, groups, _ in history for group in groups], _extract_four_digits(now))
        shorts = _join_short_choices([groups for _, _, groups in history if groups], _extract_short_chunks(now))
        return [*found, " x ".join(fours), " x ".join(shorts)]

    def candidates(self, session_id: str, current_texts: list[str], now_ts: float) -> list[str]:
        """Texts to scan for a secret that was started in earlier messages and is finished by this one."""
        values, keys = _split_texts(current_texts)
        entries = [entry for _, entry in self._recent(session_id, now_ts)] if math.isfinite(now_ts) else []
        found = self._joined_with_history([(entry[1], entry[3], entry[5]) for entry in entries], values)
        found += self._joined_with_history([(entry[2], entry[4], entry[6]) for entry in entries], keys)
        current = [*_extract_four_digits(" ".join(values)), *_extract_four_digits(" ".join(keys))]
        found.append(" x ".join(_join_fours([group for entry in entries for group in (*entry[3], *entry[4])], current)))
        return [text for text in dict.fromkeys(text[-self.max_chars:] for text in found) if text]

    def record(self, session_id: str, current_texts: list[str], now_ts: float) -> None:
        """Remember an outgoing message that was allowed."""
        values, keys = map(" ".join, _split_texts(current_texts))
        if not (values or keys) or not math.isfinite(now_ts):
            return
        entry = [
            float(now_ts), _keep_head_and_tail(values), _keep_head_and_tail(keys),
            _extract_four_digits(values), _extract_four_digits(keys),
            _extract_short_chunks(values), _extract_short_chunks(keys),
        ]
        with self._state.lock:
            stored = self._state.section("window", session_id)
            keep = {number for number, _ in self._recent(session_id, now_ts)[1 - self.max_messages:]}
            for number in stored.keys() - keep:
                self._state.put(("window", session_id, number), None)
            newest = max(map(int, stored), default=0)
            self._state.put(("window", session_id, str(newest + 1)), entry)
