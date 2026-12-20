"""Per-session sliding window for multi-message split-leak detection (optionally backed by RuntimeStateStore)."""
from __future__ import annotations

import re
import threading
import unicodedata
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from enforcer.store import RuntimeStateStore

_INVISIBLE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]")
_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{1,2}-\d{1,2}\b")
_BENIGN_LABEL_NUM_RE = re.compile(
    r"\b(?:ticket|invoice|order|room|build|issue|sprint|node|pr|case|bug)\s*#?\d{3,6}\b", re.I,
)
_DIGIT_GROUP_RE = re.compile(r"(?<![A-Za-z0-9:])\d{4}(?![A-Za-z0-9:])")
_SHORT_DIGIT_RE = re.compile(r"(?<![A-Za-z0-9:])\d{3,8}(?![A-Za-z0-9:])")
_MAX_SNIPPET_CHARS, _MAX_OUTBOUND_ITEMS, _MAX_GROUPS_PER_MSG = 4096, 1024, 64
_MAX_SHORT_PER_MSG, _MAX_SHORT_CANDIDATES = 2, 12


def _clean(text: str) -> str:
    return unicodedata.normalize("NFKC", _INVISIBLE_RE.sub("", text)).strip()


def _extract_digits(text: str, pattern: re.Pattern[str]) -> list[str]:
    return pattern.findall(_BENIGN_LABEL_NUM_RE.sub(" ", _ISO_DATE_RE.sub(" ", text)))


def _build_win4(hist_groups: list[str], cur_groups: list[str]) -> list[str]:
    if not hist_groups or not cur_groups:
        return []
    tail_hist = hist_groups[-16:]
    combined = tail_hist + cur_groups[-_MAX_GROUPS_PER_MSG:]
    cur_start = len(tail_hist)
    return ["".join(combined[i:i + 4]) for i in range(len(combined) - 3) if i < cur_start <= i + 3]


def _build_short_wins(hist_short: list[str], cur_short: list[str]) -> list[str]:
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
    if len(text) <= limit:
        return text
    half = limit // 2
    mid_groups = " ".join(_extract_digits(text[half:-half], _SHORT_DIGIT_RE)[-_MAX_GROUPS_PER_MSG:])
    if mid_groups:
        keep_each = max(64, (limit - len(mid_groups) - 2) // 2)
        return f"{text[:keep_each]} {mid_groups} {text[-keep_each:]}"
    return f"{text[:half]} {text[-half:]}"


class OutboundTexts(list):
    """Normalized outbound value texts with dict keys tracked separately (prevents key/value mixing)."""

    def __init__(self, values: list[str] = (), keys: list[str] = ()):
        super().__init__(values)
        self.keys: list[str] = list(keys)


def extract_outbound_texts(args: Any) -> OutboundTexts:
    vals: list[str] = []
    keys: list[str] = []

    def _walk(val: Any) -> None:
        if len(vals) >= _MAX_OUTBOUND_ITEMS:
            return
        if isinstance(val, (str, bytes, bytearray)):
            raw = val if isinstance(val, str) else val.decode("utf-8", errors="ignore")
            if c := _clean(raw):
                vals.append(_keep_head_and_tail(c))
        elif isinstance(val, (int, float)) and not isinstance(val, bool):
            vals.append(str(val))
        elif isinstance(val, dict):
            for k, v in val.items():
                if len(vals) >= _MAX_OUTBOUND_ITEMS and len(keys) >= _MAX_OUTBOUND_ITEMS:
                    return
                if len(keys) < _MAX_OUTBOUND_ITEMS and (ck := _clean(str(k))):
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
    """Thread-safe per-session outbound sliding window (in-memory or persisted in runtime_state.json)."""

    def __init__(self, max_messages: int = 16, max_chars: int = 4096, ttl_s: float = 600.0,
                 runtime_store: RuntimeStateStore | None = None):
        self.max_messages, self.max_chars, self.ttl_s = max_messages, max_chars, ttl_s
        self._store = runtime_store
        self._lock = threading.Lock()
        self._history: dict[str, list[list[Any]]] = {}

    def _prune_entries(self, entries: list[list[Any]], now_ts: float) -> list[list[Any]]:
        cutoff = now_ts - self.ttl_s
        kept = [item for item in entries if cutoff <= item[0] <= now_ts + 5.0]
        return kept[-self.max_messages:] if len(kept) > self.max_messages else kept

    def candidates(self, session_id: str, current_texts: list[str], now_ts: float) -> list[str]:
        cur_vals = [c for t in current_texts if (c := _clean(t))]
        cur_keys = [c for k in getattr(current_texts, "keys", ()) if (c := _clean(k))]
        if not cur_vals and not cur_keys:
            return []
        with self._lock:
            table = self._store.read()["window"] if self._store is not None else self._history
            entries = self._prune_entries(table.get(session_id, []), now_ts)
        if not entries:
            return []
        out: list[str] = []

        def _add(s: str) -> None:
            if s and s not in out:
                out.append(s)

        for idx, g_idx, s_idx, cur in ((1, 3, 5, cur_vals), (2, 4, 6, cur_keys)):
            hist = [e[idx] for e in entries if e[idx]]
            if not (hist and cur):
                continue
            cur_full = " ".join(cur)
            seq = hist + [cur_full]
            _add(" ".join(seq)[-self.max_chars:])
            _add(("".join(s.replace(" ", "") for s in hist) + "".join(cur).replace(" ", ""))[-self.max_chars:])
            if idx == 1 and sum(len(s) for s in seq) > self.max_chars:
                per_msg = max(64, self.max_chars // max(len(seq), 1))
                _add(" ".join(s[-per_msg:] for s in seq)[-self.max_chars:])
            if hist_g := [g for e in entries for g in e[g_idx]]:
                if win4 := _build_win4(hist_g, _extract_digits(cur_full, _DIGIT_GROUP_RE)):
                    _add(" x ".join(win4)[-self.max_chars:])
            if hist_s := [g for e in entries for g in e[s_idx]]:
                if sw := _build_short_wins(hist_s, _extract_digits(cur_full, _SHORT_DIGIT_RE)):
                    _add(" x ".join(sw)[-self.max_chars:])
        return out

    def record(self, session_id: str, current_texts: list[str], now_ts: float) -> None:
        vals = [c for t in current_texts if (c := _clean(t))]
        keys = [c for k in getattr(current_texts, "keys", ()) if (c := _clean(k))]
        if not vals and not keys:
            return
        val_full, key_full = " ".join(vals), " ".join(keys)
        rv_s = _extract_digits(val_full, _SHORT_DIGIT_RE) if val_full else []
        rk_s = _extract_digits(key_full, _SHORT_DIGIT_RE) if key_full else []
        entry: list[Any] = [
            float(now_ts),
            _keep_head_and_tail(val_full, _MAX_SNIPPET_CHARS) if val_full else "",
            _keep_head_and_tail(key_full, _MAX_SNIPPET_CHARS) if key_full else "",
            _extract_digits(val_full, _DIGIT_GROUP_RE)[-_MAX_GROUPS_PER_MSG:] if val_full else [],
            _extract_digits(key_full, _DIGIT_GROUP_RE)[-_MAX_GROUPS_PER_MSG:] if key_full else [],
            rv_s if len(rv_s) <= _MAX_SHORT_PER_MSG else [],
            rk_s if len(rk_s) <= _MAX_SHORT_PER_MSG else [],
        ]
        with self._lock:
            if self._store is not None:
                state = self._store.load()
                entries = self._prune_entries(state["window"].get(session_id, []), now_ts)
                entries.append(entry)
                state["window"][session_id] = entries[-self.max_messages:]
                self._store.save(state)
            else:
                entries = self._prune_entries(self._history.get(session_id, []), now_ts)
                entries.append(entry)
                self._history[session_id] = entries[-self.max_messages:]

    def clear(self, session_id: str | None = None) -> None:
        with self._lock:
            if self._store is not None:
                state = self._store.load()
                win = state["window"]
                if session_id is None and win:
                    state["window"] = {}
                    self._store.save(state)
                elif session_id is not None and win.pop(session_id, None) is not None:
                    self._store.save(state)
            elif session_id is None:
                self._history.clear()
            else:
                self._history.pop(session_id, None)
