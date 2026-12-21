"""Per-session sliding window for multi-message split-leak detection (optionally backed by RuntimeStateStore)."""
from __future__ import annotations

import re
import threading
from typing import TYPE_CHECKING, Any

from enforcer.detectors import BENIGN_LABEL_NUM_RE, BENIGN_LABEL_WORD_RE, _extract_strings, canonicalize_text

if TYPE_CHECKING:
    from enforcer.store import RuntimeStateStore

_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{1,2}-\d{1,2}\b")
_DIGIT_GROUP_RE = re.compile(r"(?<![A-Za-z0-9:])\d{4}(?![A-Za-z0-9:])")
_SHORT_DIGIT_RE = re.compile(r"(?<![A-Za-z0-9:])\d{3,8}(?![A-Za-z0-9:])")
_MAX_SNIPPET_CHARS, _MAX_OUTBOUND_ITEMS, _MAX_GROUPS_PER_MSG = 4096, 1024, 64
_MAX_SHORT_PER_MSG, _MAX_LONG_PER_MSG, _MAX_SHORT_CANDIDATES = 2, 8, 16

def _clean(text: str) -> str:
    return canonicalize_text(text).strip()

def _extract_four_digits(text: str) -> list[str]:
    cleaned = _ISO_DATE_RE.sub(" ", text)
    return [f"{lm.group(1).lower()}:{m.group(0)}"
            if (lm := BENIGN_LABEL_WORD_RE.search(cleaned[max(0, m.start() - 16):m.start()]))
            else m.group(0) for m in _DIGIT_GROUP_RE.finditer(cleaned)]

def _split_tag(tok: str) -> tuple[str, str]:
    lbl, sep, digits = tok.rpartition(":")
    return (lbl, digits) if sep else ("", digits)

def _extract_digits(text: str, pattern: re.Pattern[str]) -> list[str]:
    return pattern.findall(BENIGN_LABEL_NUM_RE.sub(" ", _ISO_DATE_RE.sub(" ", text)))

def _extract_short_chunks(text: str) -> list[str]:
    chunks = _extract_digits(text, _SHORT_DIGIT_RE)
    return chunks if len(chunks) <= _MAX_SHORT_PER_MSG else [c for c in chunks if len(c) >= 5][-_MAX_LONG_PER_MSG:]

def _clean_pair(texts: list[str]) -> tuple[list[str], list[str]]:
    return [c for t in texts if (c := _clean(t))], [c for k in getattr(texts, "keys", ()) if (c := _clean(k))]

def _build_win4(hist_groups: list[str], cur_groups: list[str]) -> list[str]:
    out, seen = [], set()
    def _emit(hist: list[str], cur: list[str], *, mixed_only: bool) -> None:
        if not hist or not cur:
            return
        tail_hist = hist[-16:]
        combined, cur_start = tail_hist + cur[-_MAX_GROUPS_PER_MSG:], len(tail_hist)
        for i in range(len(combined) - 3):
            if not (i < cur_start <= i + 3):
                continue
            chunk = [_split_tag(t) for t in combined[i:i + 4]]
            if mixed_only and len(lbls := {lbl for lbl, _ in chunk}) == 1 and next(iter(lbls)):
                continue
            if (cand := "".join(d for _, d in chunk)) not in seen:
                seen.add(cand)
                out.append(cand)
    _emit([t for t in hist_groups if not _split_tag(t)[0]], [t for t in cur_groups if not _split_tag(t)[0]],
          mixed_only=False)
    _emit(hist_groups, cur_groups, mixed_only=True)
    return out

def _build_short_wins(hist_entries: list[list[str]], cur_short: list[str]) -> list[str]:
    if not hist_entries or not cur_short:
        return []
    out, seen = [], set()
    def _scan(hist: list[str], cur: list[str]) -> None:
        if not hist or not cur:
            return
        tail_hist = hist[-16:]
        cur_start, combined, added = len(tail_hist), tail_hist + cur, 0
        for i in range(cur_start):
            acc = ""
            for j in range(i, len(combined)):
                acc += combined[j]
                if len(acc) > 19:
                    break
                if j >= cur_start and (len(acc) == 9 or 13 <= len(acc) <= 19) and acc not in seen:
                    seen.add(acc)
                    out.append(acc)
                    added += 1
                    if added >= _MAX_SHORT_CANDIDATES:
                        return
    _scan([g for e in hist_entries for g in e], cur_short)
    if len(cur_short) > 1 or any(len(e) > 1 for e in hist_entries):
        for pick in (-1, 0):
            _scan([e[pick] for e in hist_entries if e and len(e[pick]) >= 5],
                  [cur_short[pick]] if len(cur_short[pick]) >= 5 else [])
    return out

def _keep_head_and_tail(text: str, limit: int = _MAX_SNIPPET_CHARS) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    if mid_groups := " ".join(_extract_digits(text[half:-half], _SHORT_DIGIT_RE)[-_MAX_GROUPS_PER_MSG:]):
        keep_each = max(64, (limit - len(mid_groups) - 2) // 2)
        return f"{text[:keep_each]} {mid_groups} {text[-keep_each:]}"
    return f"{text[:half]} {text[-half:]}"

class OutboundTexts(list):
    """Normalized outbound value texts with dict keys tracked separately (prevents key/value mixing)."""
    def __init__(self, values: list[str] = (), keys: list[str] = ()):
        super().__init__(values)
        self.keys: list[str] = list(keys)

def extract_outbound_texts(args: Any) -> OutboundTexts:
    vals, keys = [], []
    items, _ = _extract_strings(args, max_items=2 * _MAX_OUTBOUND_ITEMS, limit_chunks_per_field=False)
    for _, text, is_key in items:
        if not (c := text.strip()):
            continue
        target = keys if is_key else vals
        if len(target) < _MAX_OUTBOUND_ITEMS:
            target.append(_keep_head_and_tail(c))
    return OutboundTexts(vals, keys)

class SessionWindow:
    """Thread-safe per-session outbound sliding window (in-memory or persisted in runtime_state.json)."""
    def __init__(self, max_messages: int = 16, max_chars: int = 4096, ttl_s: float = 600.0, runtime_store: RuntimeStateStore | None = None):
        self.max_messages, self.max_chars, self.ttl_s = max_messages, max_chars, ttl_s
        self._store, self._lock, self._history = runtime_store, threading.Lock(), {}

    def _prune_entries(self, entries: list[list[Any]], now_ts: float) -> list[list[Any]]:
        return [item for item in entries if now_ts - self.ttl_s <= item[0] <= now_ts + 5.0][-self.max_messages:]

    def _update(self, session_id: str | None, now_ts: float = 0.0, entry: list[Any] | None = None) -> None:
        with self._lock:
            state = self._store.load() if self._store is not None else None
            win = state["window"] if state is not None else self._history
            changed = True
            if entry is not None:
                win[session_id] = (self._prune_entries(win.get(session_id, []), now_ts) + [entry])[-self.max_messages:]
            elif session_id is None:
                changed, _ = bool(win), win.clear()
            else:
                changed = win.pop(session_id, None) is not None
            if state is not None and changed:
                self._store.save(state)

    def candidates(self, session_id: str, current_texts: list[str], now_ts: float) -> list[str]:
        cur_vals, cur_keys = _clean_pair(current_texts)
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
        cur_vg4 = _extract_four_digits(" ".join(cur_vals)) if cur_vals else []
        cur_kg4 = _extract_four_digits(" ".join(cur_keys)) if cur_keys else []
        for idx, g_idx, s_idx, cur, cur_g4 in ((1, 3, 5, cur_vals, cur_vg4), (2, 4, 6, cur_keys, cur_kg4)):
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
            if (hist_g := [g for e in entries for g in e[g_idx]]) and (win4 := _build_win4(hist_g, cur_g4)):
                _add(" x ".join(win4)[-self.max_chars:])
            if (hist_s := [e[s_idx] for e in entries if e[s_idx]]) and (
                sw := _build_short_wins(hist_s, _extract_short_chunks(cur_full))):
                _add(" x ".join(sw)[-self.max_chars:])
        cur_comb = (cur_vg4 + cur_kg4)[-_MAX_GROUPS_PER_MSG:]
        hist_comb = [g for e in entries for g in (*e[3], *e[4])]
        if cur_comb and hist_comb and (w4 := _build_win4(hist_comb, cur_comb)):
            _add(" x ".join(w4)[-self.max_chars:])
        return out

    def record(self, session_id: str, current_texts: list[str], now_ts: float) -> None:
        vals, keys = _clean_pair(current_texts)
        if not vals and not keys:
            return
        pair = (" ".join(vals), " ".join(keys))
        entry: list[Any] = [float(now_ts), *(_keep_head_and_tail(s, _MAX_SNIPPET_CHARS) if s else "" for s in pair),
                            *(_extract_four_digits(s)[-_MAX_GROUPS_PER_MSG:] if s else [] for s in pair),
                            *(_extract_short_chunks(s) if s else [] for s in pair)]
        self._update(session_id, now_ts, entry)

    def clear(self, session_id: str | None = None) -> None:
        self._update(session_id)
