"""Per-session / per-hour / per-day cumulative budget ledger (fail-closed, optionally backed by RuntimeStateStore)."""
from __future__ import annotations

import math
import re
import threading
from datetime import datetime
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from enforcer.types import ToolCall
from parser.normalize import _CURR_MAP
from parser.schema import TZ, ActionRule

if TYPE_CHECKING:
    from enforcer.store import RuntimeStateStore

_CURRENCY_KEY_RE = re.compile(r"(?:^|_)(?:currency|ccy|curr|unit|denom|iso)(?:$|_)", re.I)
_CAMEL_KEY_RE = re.compile(r"([a-z0-9])([A-Z])")
_ACRONYM_KEY_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")
_AMOUNT_SUFFIXES = ("_amount", "_total", "_sum", "_value")
_WIN_FMT = {"day": "%Y-%m-%d", "hour": "%Y-%m-%dT%H"}


def bucket_key(window: str, tz_name: str | None, now: datetime) -> str:
    if window == "session":
        return "session"
    if (fmt := _WIN_FMT.get(window)) is None:
        raise ValueError(f"unknown budget window: {window}")
    return now.astimezone(ZoneInfo(tz_name or TZ)).strftime(fmt)


def _collect_keys(obj: Any, pred) -> list[tuple[str, Any]]:
    if isinstance(obj, dict):
        hits = [(k, v) for k, v in obj.items() if isinstance(k, str) and pred(k)]
        return hits + [h for v in obj.values() for h in _collect_keys(v, pred)]
    return [h for item in obj for h in _collect_keys(item, pred)] if isinstance(obj, (list, tuple)) else []


def _check_currency(args: dict[str, Any], want_currency: str | None) -> str | None:
    if not want_currency:
        return None
    want = want_currency.strip().upper()
    norm_key = lambda k: _CAMEL_KEY_RE.sub(r"\1_\2", _ACRONYM_KEY_RE.sub(r"\1_\2", k.strip())).lower()  # noqa: E731
    for _, val in _collect_keys(args, lambda k: bool(_CURRENCY_KEY_RE.search(norm_key(k)))):
        if val is not None and _CURR_MAP.get((raw := str(val).strip()).lower(), raw.upper()) != want:
            return f"currency mismatch: call currency {raw!r} != law currency {want!r}"
    return None


def extract_amount(args: dict[str, Any], amount_field: str = "amount") -> tuple[float | None, str | None]:
    """Fail-closed recursive numeric extraction (rejects missing, bool, NaN/Inf, <=0, and multi-key smuggling)."""
    low_primary = amount_field.lower()
    hits = _collect_keys(args, lambda k: (kl := k.strip().lower()) in {low_primary, "amount", "value", "sum", "total"}
                         or kl.endswith(_AMOUNT_SUFFIXES))
    if len(hits) > 1:
        return None, f"ambiguous multiple amount fields rejected ({', '.join(sorted({k for k, _ in hits}))})"
    if not hits or hits[0][1] is None:
        return None, f"missing numeric amount field ('{amount_field}')"
    raw = hits[0][1]
    if isinstance(raw, bool):
        return None, "boolean amount rejected (fail-closed)"
    if not isinstance(raw, (int, float, str)):
        return None, "non-numeric amount rejected (fail-closed)"
    if isinstance(raw, str) and not (raw := raw.strip().replace(",", "")):
        return None, "empty amount rejected (fail-closed)"
    try:
        val = float(raw)
    except ValueError:
        return None, "non-numeric amount rejected (fail-closed)"
    if not math.isfinite(val) or val <= 0:
        return None, f"non-{'positive' if math.isfinite(val) else 'finite'} amount rejected (fail-closed)"
    return val, None


class BudgetLedger:
    """Thread-safe cumulative usage tracker keyed by (session_id, law_id, bucket); optionally persisted in runtime_state."""

    def __init__(self, runtime_store: RuntimeStateStore | None = None) -> None:
        self._lock, self._store, self._usage = threading.Lock(), runtime_store, {}

    def _tree(self, *, write: bool = False) -> tuple[dict[str, Any] | None, dict[str, dict[str, dict[str, list[Any]]]]]:
        if self._store is None:
            return None, self._usage
        state = self._store.load() if write else self._store.read()
        return state, state["budgets"]

    def _get(self, tree: dict, sid: str, lid: str, bkt: str) -> tuple[int, float]:
        row = tree.get(sid, {}).get(lid, {}).get(bkt)
        return (int(row[0]), float(row[1])) if row else (0, 0.0)

    def check(self, session_id: str, rule: ActionRule, call: ToolCall, now: datetime) -> str | None:
        """Return violation reason if executing `call` would exceed `rule.budget`, else None (read-only)."""
        if (budget := rule.budget) is None:
            return None
        bkt = bucket_key(budget.window, rule.tz, now)
        with self._lock:
            used_calls, used_amount = self._get(self._tree()[1], session_id, rule.id, bkt)
        if budget.max_calls is not None and used_calls + 1 > budget.max_calls:
            return f"budget exceeded: calls {used_calls + 1} > max {budget.max_calls} per {budget.window}"
        if budget.max_amount is not None:
            if curr_err := _check_currency(call.args, budget.currency):
                return f"budget check failed: {curr_err}"
            amt, err = extract_amount(call.args, budget.amount_field)
            if err is not None:
                return f"budget check failed: {err}"
            if used_amount + amt > budget.max_amount + 1e-9:
                curr = f"{budget.currency} " if budget.currency else ""
                return (f"budget exceeded: amount {curr}{used_amount + amt:g} > "
                        f"max {curr}{budget.max_amount:g} per {budget.window}")
        return None

    def _save_if(self, state: dict[str, Any] | None, changed: bool) -> None:
        if changed and state is not None:
            self._store.save(state)

    def commit(self, session_id: str, rules: list[ActionRule], call: ToolCall, now: datetime) -> None:
        """Record usage for every applicable budget rule (called ONLY when a call is allowed/executed)."""
        with self._lock:
            state, tree = self._tree(write=True)
            changed = False
            for rule in (r for r in rules if r.budget is not None):
                b = rule.budget
                bkt = bucket_key(b.window, rule.tz, now)
                used_calls, used_amount = self._get(tree, session_id, rule.id, bkt)
                amt, err = extract_amount(call.args, b.amount_field) if b.max_amount is not None else (0.0, None)
                tree.setdefault(session_id, {}).setdefault(rule.id, {})[bkt] = [used_calls + 1, used_amount + (amt if (err is None and amt is not None) else 0.0)]
                changed = True
            self._save_if(state, changed)

    def snapshot(self, session_id: str, law_id: str, window: str, tz_name: str | None, now: datetime) -> tuple[int, float]:
        with self._lock:
            return self._get(self._tree()[1], session_id, law_id, bucket_key(window, tz_name, now))

    def clear(self, session_id: str | None = None, *, session_only: bool = False) -> None:
        with self._lock:
            state, tree = self._tree(write=True)
            changed = False
            for sid in ([session_id] if session_id is not None else list(tree)):
                if not (laws := tree.get(sid)):
                    continue
                if not session_only:
                    del tree[sid]
                    changed = True
                else:
                    for lid in list(laws):
                        changed |= laws[lid].pop("session", None) is not None
                        if not laws[lid]:
                            del laws[lid]
                    if not laws:
                        del tree[sid]
            self._save_if(state, changed)
