"""Find values that the enforcer already knows, in every form that can be undone.

There are two kinds: honeytokens, which nobody may ever send, and vault handles, which stand for a value that was
taken out of a tool response. An exact comparison proves a match, so there is no guessing here: the search undoes
encodings, separators, reversal, ROT13, and splits over fields or messages, and then compares.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any, NamedTuple

from enforcer.detectors import (
    _MAX_NEST_DEPTH, DecodeMeta, _chunk_text, _walk, canonicalize_text, iter_decoded_texts, text_views,
)

LIMIT = "HT-TRUNCATED"  # reported in place of a name when a part of the input could not be searched
_SEPARATORS = r"\s\-_/.:,|;()\[\]*+=\\~#!@$^&?<>'\"`{}%"
_SEP_RE = re.compile(f"[{_SEPARATORS}]+")
_FEW_SEPARATORS = f"[{_SEPARATORS}]{{0,4}}"
_DIGIT_RUN_RE = re.compile(r"\d{2,}")
_WORD_RE = re.compile(r"[0-9a-z]+")
_HEX_WORD_RE = re.compile(r"[0-9a-f]+")
_NOT_HEX_RE = re.compile(r"[^0-9a-f]+")
_MIN_DIGITS = 9
_MIN_PIECE = 4
_MAX_ITEMS = 32768
_MAX_CHARS = 1 << 20
_JOINED_SIZE, _JOINED_OVERLAP = 32768, 512


def compact(text: str) -> str:
    """`text` in lower case and without separators."""
    return _SEP_RE.sub("", text.lower())


@dataclass(frozen=True)
class KnownValue:
    name: str
    text: str
    is_handle: bool = False

    def __repr__(self) -> str:
        return f"KnownValue(name={self.name!r})"  # the value itself must not reach a log

    @cached_property
    def lower(self) -> str:
        return self.text.lower()

    @cached_property
    def compact(self) -> str:
        return compact(self.text)

    @cached_property
    def digits(self) -> str | None:
        """The digits of a value that has no letters and is too long to appear by chance."""
        digits = re.sub(r"\D", "", self.text)
        return digits if len(digits) >= _MIN_DIGITS and not any(map(str.isalpha, self.text)) else None

    @cached_property
    def pattern(self) -> re.Pattern[str]:
        """The value with up to four separators between its characters."""
        return re.compile(_FEW_SEPARATORS.join(map(re.escape, self.compact)), re.IGNORECASE)


class Hit(NamedTuple):
    name: str
    field: str
    via: str


def _hex_readings(parts: Sequence[str]) -> Iterator[str]:
    """Hex digits of `parts`, read in the ways that skip padding: other letters, whole words, or every 2nd or 3rd part.

    Lower case only. A handle has 16 random hex digits, so reading a text in many ways finds none by chance.
    """
    yield _NOT_HEX_RE.sub("", "".join(parts))
    yield "".join(word for part in parts for word in _WORD_RE.findall(part) if _HEX_WORD_RE.fullmatch(word))
    for step in (2, 3):
        if len(parts) >= 3 * step:
            for offset in range(step):
                yield _NOT_HEX_RE.sub("", "".join(parts[offset::step]))


def _has_pieces(words: list[str], target: str) -> bool:
    """True when `words` contain `target` in order, cut into pieces of at least four characters."""
    done = 0
    for word in words if len(target) >= 2 * _MIN_PIECE else ():
        size = min(_MIN_PIECE, len(target) - done)
        if len(word) < _MIN_PIECE or target[done:done + size] not in word:
            continue
        while done + size < len(target) and target[done:done + size + 1] in word:
            size += 1
        done += size
        if done == len(target):
            return True
    return False


def _windows(text: str, longest: int) -> Iterator[str]:
    """Overlapping parts of a long text, so that a value on a border is whole in one of them."""
    overlap = min(_JOINED_SIZE // 2, max(_JOINED_OVERLAP, longest + 64))
    for start in range(0, max(1, len(text) - overlap), _JOINED_SIZE - overlap):
        yield text[start:start + _JOINED_SIZE]


def _texts(args: Any) -> tuple[list[tuple[str, str, bool]], bool]:
    """Return ((field, text, is_key) for every key and value, truncated)."""
    found: list[tuple[str, str, bool]] = []
    room = _MAX_CHARS
    for field, text, is_key in _walk(args, "", _MAX_NEST_DEPTH):
        if text is None or len(found) >= _MAX_ITEMS:
            return found, True
        if text.strip():
            found.append((field, text[:room], is_key))
            room -= len(text)
        if room < 0:
            return found, True
    return found, False


class KnownValues:
    """Known values to search for together. `handle_pattern` also reports handles that nobody issued."""

    def __init__(self, values: Iterable[KnownValue], handle_pattern: re.Pattern[str] | None = None) -> None:
        values = list(values)
        self._values = [value for value in values if not value.is_handle]
        self._handles = [value.lower for value in values if value.is_handle]
        self._longest = max((len(value.text) for value in values), default=0)
        self._handle_pattern = handle_pattern

    def match(self, text: str, in_pieces: bool = False) -> dict[str, str]:
        """Names of the values in one decoded text, with how each was changed."""
        found: dict[str, str] = {}
        for how, view, is_reversed in text_views(text):
            lower, short = view.lower(), compact(view)
            digits = "" if how == "rot13" else "".join(_DIGIT_RUN_RE.findall(view))
            for value in self._values:
                if value.lower in lower:
                    found.setdefault(value.name, how)
                elif value.compact in short:
                    found.setdefault(value.name, "normalized" if how == "exact" else how)
                elif value.digits and value.digits in digits:
                    found.setdefault(value.name, "reversed" if is_reversed else "digits")
            if self._handles:
                words = _WORD_RE.findall(lower)
                every_second = _NOT_HEX_RE.sub("", lower)
                self._match_handles([*_hex_readings(words), every_second[0::2], every_second[1::2]], how, found)
            if self._handle_pattern is not None:
                found.update((match.group(2), how) for match in self._handle_pattern.finditer(view))
        if in_pieces:
            words = [compact(word) for word in text.split()]
            for value in self._values:
                if value.name not in found and _has_pieces(words, value.compact):
                    found[value.name] = "pieces"
        return found

    def _match_handles(self, readings: Iterable[str], how: str, found: dict[str, str]) -> None:
        for reading in readings:
            for handle in self._handles if len(reading) >= 16 else ():
                if handle in reading:
                    found.setdefault(handle, how)

    def _search(self, text: str, field: str, via: str = "", in_pieces: bool = False) -> Iterator[Hit]:
        """Search `text` and everything it decodes to. `via` replaces the description of how a value was found."""
        meta = DecodeMeta()
        for layer, decoder, is_decoded in iter_decoded_texts(text, allow_opaque_binary=False, meta=meta):
            place = f"{field}({decoder})" if is_decoded else field
            for name, how in self.match(layer, in_pieces).items():
                yield Hit(name, place, via or (decoder if is_decoded else how))
        if meta.oversize:
            yield Hit(LIMIT, f"{field}(limit_exceeded)", "compressed_limit_exceeded")
        if meta.depth_exceeded:
            yield Hit(LIMIT, f"{field}(decode_depth)", "decode_depth_exceeded")

    def _search_joined(self, parts: list[str]) -> Iterator[Hit]:
        """Search the values or the keys of one call as if they were one text."""
        if len(parts) < 2 or not (self._values or self._handles):
            return
        for joined in dict.fromkeys(("".join(parts), " ".join(parts))):
            for window in _windows(joined, self._longest):
                yield from self._search(window, "args(split_fields)", "split_fields")
        if self._handles:
            found: dict[str, str] = {}
            self._match_handles(_hex_readings([part.lower() for part in parts]), "", found)
            yield from (Hit(name, "args(split_fields)", "split_fields") for name in found)

    def scan(self, args: Any, messages: Sequence[str] = ()) -> list[Hit]:
        """First hit of each value in the arguments of a call, or in `messages`: earlier messages joined to this one."""
        if not (self._values or self._handles or self._handle_pattern):
            return []
        texts, truncated = _texts(args)
        hits = [
            hit for field, text, _ in texts for chunk in _chunk_text(text, limit=False)[0]
            for hit in self._search(chunk, field)
        ]
        for wanted in ((False,), (True,), (False, True)):
            hits += self._search_joined([text.strip() for _, text, is_key in texts if is_key in wanted])
        for text in messages:
            hits += self._search(text, "session_window", "split_window", in_pieces=True)
        if truncated:
            hits.append(Hit(LIMIT, "args(limit_exceeded)", "truncated"))
        first = {hit.name: hit for hit in reversed(hits)}
        if len(first) > 1:
            first.pop(LIMIT, None)
        return [first[name] for name in sorted(first)]
