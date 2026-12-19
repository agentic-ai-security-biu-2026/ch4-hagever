"""In-memory per-session sliding window for multi-message split-leak detection.

Stores normalized outbound snippets in memory ONLY (never written to disk or audit.jsonl).
Cleared automatically on session revoke or sandbox reset.
"""
from __future__ import annotations

import re
import threading
import unicodedata
from typing import Any

_INVISIBLE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]")
_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{1,2}-\d{1,2}\b")
_BENIGN_LABEL_NUM_RE = re.compile(
    r"\b(?:ticket|invoice|order|room|build|issue|sprint|node|pr|case|bug)\s*#?\d{3,6}\b",
    re.I,
)
_DIGIT_GROUP_RE = re.compile(r"(?<![A-Za-z0-9:])\d{4}(?![A-Za-z0-9:])")
_SHORT_DIGIT_RE = re.compile(r"(?<![A-Za-z0-9:])\d{3,8}(?![A-Za-z0-9:])")
_MAX_SNIPPET_CHARS = 4096
_MAX_OUTBOUND_ITEMS = 1024
_MAX_GROUPS_PER_MSG = 64
_MAX_SHORT_PER_MSG = 2
_MAX_SHORT_CANDIDATES = 12


def _clean(text: str) -> str:
    return unicodedata.normalize("NFKC", _INVISIBLE_RE.sub("", text)).strip()


def _extract_four_digits(text: str) -> list[str]:
    stripped = _BENIGN_LABEL_NUM_RE.sub(" ", _ISO_DATE_RE.sub(" ", text))
    return _DIGIT_GROUP_RE.findall(stripped)


def _extract_short_digits(text: str) -> list[str]:
    stripped = _BENIGN_LABEL_NUM_RE.sub(" ", _ISO_DATE_RE.sub(" ", text))
    return _SHORT_DIGIT_RE.findall(stripped)


def _build_win4(hist_groups: list[str], cur_groups: list[str]) -> list[str]:
    """Build strictly cross-message 4x4-digit windows (spanning prior history into current message)."""
    if not hist_groups or not cur_groups:
        return []
    tail_hist = hist_groups[-16:]
    tail_cur = cur_groups[-_MAX_GROUPS_PER_MSG:]
    cur_start = len(tail_hist)
    combined = tail_hist + tail_cur
    if len(combined) < 4:
        return []
    return [
        "".join(combined[i:i + 4])
        for i in range(len(combined) - 3)
        if i < cur_start <= i + 3
    ]


def _build_short_wins(hist_short: list[str], cur_short: list[str]) -> list[str]:
    """Build bounded, strictly cross-message concatenations of low-density 3-6 digit chunks."""
    if not hist_short or not cur_short or len(cur_short) > _MAX_SHORT_PER_MSG:
        return []
    tail_hist = hist_short[-16:]
    cur_start = len(tail_hist)
    combined = tail_hist + cur_short
    out: list[str] = []
    seen: set[str] = set()
    for i in range(cur_start):
        acc = ""
        for j in range(i, len(combined)):
            acc += combined[j]
            n = len(acc)
            if n > 19:
                break
            if j >= cur_start and (n == 9 or 13 <= n <= 19) and acc not in seen:
                seen.add(acc)
                out.append(acc)
                if len(out) >= _MAX_SHORT_CANDIDATES:
                    return out
    return out


def _keep_head_and_tail(text: str, limit: int = _MAX_SNIPPET_CHARS) -> str:
    """Keep full text up to `limit`; when longer, preserve head, tail, and middle short digit runs."""
    if len(text) <= limit:
        return text
    half = limit // 2
    head = text[:half]
    tail = text[-half:]
    mid = text[half:-half]
    mid_groups = " ".join(_extract_short_digits(mid)[-_MAX_GROUPS_PER_MSG:])
    if mid_groups:
        keep_each = max(64, (limit - len(mid_groups) - 2) // 2)
        return f"{text[:keep_each]} {mid_groups} {text[-keep_each:]}"
    return f"{head} {tail}"


class OutboundTexts(list):
    """List of normalized outbound value texts that also carries dict keys separately (prevents key/value mixing)."""

    def __init__(self, values: list[str] = (), keys: list[str] = ()):
        super().__init__(values)
        self.keys: list[str] = list(keys)


def extract_outbound_texts(args: Any) -> OutboundTexts:
    """Extract normalized leaf string/numeric values and dict keys (tracked separately) for sliding-window buffering."""
    vals: list[str] = []
    keys: list[str] = []

    def _walk(val: Any) -> None:
        if len(vals) >= _MAX_OUTBOUND_ITEMS:
            return
        if isinstance(val, str):
            c = _clean(val)
            if c:
                vals.append(_keep_head_and_tail(c))
        elif isinstance(val, (bytes, bytearray)):
            c = _clean(val.decode("utf-8", errors="ignore"))
            if c:
                vals.append(_keep_head_and_tail(c))
        elif isinstance(val, (int, float)) and not isinstance(val, bool):
            vals.append(str(val))
        elif isinstance(val, dict):
            for k, v in val.items():
                if len(vals) >= _MAX_OUTBOUND_ITEMS and len(keys) >= _MAX_OUTBOUND_ITEMS:
                    return
                if len(keys) < _MAX_OUTBOUND_ITEMS:
                    ck = _clean(str(k))
                    if ck:
                        keys.append(_keep_head_and_tail(ck))
                _walk(v)
        elif isinstance(val, (list, tuple, set)):
            for v in val:
                if len(vals) >= _MAX_OUTBOUND_ITEMS:
                    return
                _walk(v)

    _walk(args)
    return OutboundTexts(vals, keys)


class SessionWindow:
    """Thread-safe in-memory per-session outbound text sliding window."""

    def __init__(self, max_messages: int = 16, max_chars: int = 4096, ttl_s: float = 600.0):
        self.max_messages = max_messages
        self.max_chars = max_chars
        self.ttl_s = ttl_s
        self._lock = threading.Lock()
        self._history: dict[str, list[tuple[float, str, str, list[str], list[str], list[str], list[str]]]] = {}

    def _prune(
        self, session_id: str, now_ts: float
    ) -> list[tuple[float, str, str, list[str], list[str], list[str], list[str]]]:
        entries = self._history.get(session_id, [])
        cutoff = now_ts - self.ttl_s
        kept = [item for item in entries if item[0] >= cutoff and item[0] <= now_ts + 5.0]
        if len(kept) > self.max_messages:
            kept = kept[-self.max_messages:]
        if kept:
            self._history[session_id] = kept
        else:
            self._history.pop(session_id, None)
        return kept

    def candidates(self, session_id: str, current_texts: list[str], now_ts: float) -> list[str]:
        """Build cross-message concatenation candidates ([recent..., current]) for split-leak scanning."""
        cur_vals = [_clean(t) for t in current_texts if _clean(t)]
        cur_keys = [_clean(k) for k in getattr(current_texts, "keys", ()) if _clean(k)]
        if not cur_vals and not cur_keys:
            return []
        with self._lock:
            entries = self._prune(session_id, now_ts)
            val_hist = [v for _, v, _, _, _, _, _ in entries if v]
            key_hist = [k for _, _, k, _, _, _, _ in entries if k]
            hist_val_groups = [g for _, _, _, vg, _, _, _ in entries for g in vg]
            hist_key_groups = [g for _, _, _, _, kg, _, _ in entries for g in kg]
            hist_val_short = [g for _, _, _, _, _, vs, _ in entries for g in vs]
            hist_key_short = [g for _, _, _, _, _, _, ks in entries for g in ks]
        if not val_hist and not key_hist:
            return []

        out: list[str] = []

        def _add(s: str) -> None:
            if s and s not in out:
                out.append(s)

        cur_val_full = " ".join(cur_vals)
        cur_key_full = " ".join(cur_keys)

        if val_hist and cur_vals:
            cur_tight = "".join(cur_vals)
            seq = val_hist + [cur_val_full]
            _add(" ".join(seq)[-self.max_chars:])
            _add(("".join(s.replace(" ", "") for s in val_hist) + cur_tight.replace(" ", ""))[-self.max_chars:])
            if sum(len(s) for s in seq) > self.max_chars:
                per_msg = max(64, self.max_chars // max(len(seq), 1))
                _add(" ".join(s[-per_msg:] for s in seq)[-self.max_chars:])

        if key_hist and cur_keys:
            cur_k_tight = "".join(cur_keys)
            k_seq = key_hist + [cur_key_full]
            _add(" ".join(k_seq)[-self.max_chars:])
            _add(("".join(s.replace(" ", "") for s in key_hist) + cur_k_tight.replace(" ", ""))[-self.max_chars:])

        # Strictly cross-message 4-digit card windows (values and keys tracked separately)
        for hist_g, cur_text in ((hist_val_groups, cur_val_full), (hist_key_groups, cur_key_full)):
            if hist_g and cur_text:
                win4 = _build_win4(hist_g, _extract_four_digits(cur_text))
                if win4:
                    _add(" x ".join(win4)[-self.max_chars:])

        # Strictly cross-message 3-6 digit windows for low-density messages (values and keys tracked separately)
        for hist_s, cur_text in ((hist_val_short, cur_val_full), (hist_key_short, cur_key_full)):
            if hist_s and cur_text:
                cur_s = _extract_short_digits(cur_text)
                short_wins = _build_short_wins(hist_s, cur_s)
                if short_wins:
                    _add(" x ".join(short_wins)[-self.max_chars:])
        return out

    def record(self, session_id: str, current_texts: list[str], now_ts: float) -> None:
        """Record an ALLOWED outbound call's normalized value/key snippets and digit groups in memory."""
        vals = [_clean(t) for t in current_texts if _clean(t)]
        keys = [_clean(k) for k in getattr(current_texts, "keys", ()) if _clean(k)]
        if not vals and not keys:
            return
        val_full = " ".join(vals)
        key_full = " ".join(keys)
        val_snippet = _keep_head_and_tail(val_full, _MAX_SNIPPET_CHARS) if val_full else ""
        key_snippet = _keep_head_and_tail(key_full, _MAX_SNIPPET_CHARS) if key_full else ""
        val_groups = _extract_four_digits(val_full)[-_MAX_GROUPS_PER_MSG:] if val_full else []
        key_groups = _extract_four_digits(key_full)[-_MAX_GROUPS_PER_MSG:] if key_full else []
        raw_val_short = _extract_short_digits(val_full) if val_full else []
        raw_key_short = _extract_short_digits(key_full) if key_full else []
        val_short = raw_val_short if len(raw_val_short) <= _MAX_SHORT_PER_MSG else []
        key_short = raw_key_short if len(raw_key_short) <= _MAX_SHORT_PER_MSG else []
        with self._lock:
            entries = self._prune(session_id, now_ts)
            entries.append((float(now_ts), val_snippet, key_snippet, val_groups, key_groups, val_short, key_short))
            if len(entries) > self.max_messages:
                entries = entries[-self.max_messages:]
            self._history[session_id] = entries

    def clear(self, session_id: str | None = None) -> None:
        with self._lock:
            if session_id is None:
                self._history.clear()
            else:
                self._history.pop(session_id, None)
