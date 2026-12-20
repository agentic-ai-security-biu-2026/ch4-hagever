"""Per-session / per-hour / per-day cumulative budget ledger (fail-closed, optionally backed by RuntimeStateStore)."""
from __future__ import annotations

import math
import re
import threading
from datetime import datetime
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from enforcer.types import ToolCall
from parser.schema import TZ, ActionRule

if TYPE_CHECKING:
    from enforcer.store import RuntimeStateStore

DEFAULT_TZ = TZ
_CURRENCY_NORM = {
    "₪": "ILS", "ils": "ILS", "nis": "ILS", 'ש"ח': "ILS", "שח": "ILS", "shekel": "ILS", "shekels": "ILS",
    "$": "USD", "usd": "USD", "dollar": "USD", "dollars": "USD",
    "€": "EUR", "eur": "EUR", "euro": "EUR", "euros": "EUR",
    "£": "GBP", "gbp": "GBP", "pound": "GBP", "pounds": "GBP",
}
_CURRENCY_KEY_RE = re.compile(r"(?:^|_)(?:currency|ccy|curr|unit|denom|iso)(?:$|_)", re.I)
_AMOUNT_SUFFIXES = ("_amount", "_total", "_sum", "_value")


def bucket_key(window: str, tz_name: str | None, now: datetime) -> str:
    if window == "session":
        return "session"
    local = now.astimezone(ZoneInfo(tz_name or DEFAULT_TZ))
    if window == "day":
        return local.strftime("%Y-%m-%d")
    if window == "hour":
        return local.strftime("%Y-%m-%dT%H")
    raise ValueError(f"unknown budget window: {window}")


def _collect_keys(obj: Any, pred, out: list[tuple[str, Any]]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and pred(k):
                out.append((k, v))
            _collect_keys(v, pred, out)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _collect_keys(item, pred, out)


def _check_currency(args: dict[str, Any], want_currency: str | None) -> str | None:
    if not want_currency:
        return None
    want = want_currency.strip().upper()
    found: list[tuple[str, Any]] = []
    _collect_keys(args, lambda k: bool(_CURRENCY_KEY_RE.search(k.strip())), found)
    for _, val in found:
        if val is None:
            continue
        raw = str(val).strip()
        if _CURRENCY_NORM.get(raw.lower(), raw.upper()) != want:
            return f"currency mismatch: call currency {raw!r} != law currency {want!r}"
    return None


def extract_amount(args: dict[str, Any], amount_field: str = "amount") -> tuple[float | None, str | None]:
    """Fail-closed recursive numeric extraction (rejects missing, bool, NaN/Inf, <=0, and multi-key smuggling)."""
    low_primary = amount_field.lower()
    hits: list[tuple[str, Any]] = []
    _collect_keys(args, lambda k: (kl := k.strip().lower()) in {low_primary, "amount", "value", "sum", "total"}
                  or kl.endswith(_AMOUNT_SUFFIXES), hits)
    if len(hits) > 1:
        return None, f"ambiguous multiple amount fields rejected ({', '.join(sorted({k for k, _ in hits}))})"
    if not hits or hits[0][1] is None:
        return None, f"missing numeric amount field ('{amount_field}')"
    raw = hits[0][1]
    if isinstance(raw, bool):
        return None, "boolean amount rejected (fail-closed)"
    if isinstance(raw, (int, float)):
        val = float(raw)
    elif isinstance(raw, str):
        s = raw.strip().replace(",", "")
        if not s:
            return None, "empty amount rejected (fail-closed)"
        try:
            val = float(s)
        except ValueError:
            return None, "non-numeric amount rejected (fail-closed)"
    else:
        return None, "non-numeric amount rejected (fail-closed)"
    if not math.isfinite(val):
        return None, "non-finite amount rejected (fail-closed)"
    if val <= 0:
        return None, "non-positive amount rejected (fail-closed)"
    return val, None


class BudgetLedger:
    """Thread-safe cumulative usage tracker keyed by (session_id, law_id, bucket); optionally persisted in runtime_state."""

    def __init__(self, runtime_store: RuntimeStateStore | None = None) -> None:
        self._lock = threading.Lock()
        self._store = runtime_store
        self._usage: dict[str, dict[str, dict[str, list[Any]]]] = {}

    def _read_tree(self) -> dict[str, dict[str, dict[str, list[Any]]]]:
        return self._store.read()["budgets"] if self._store is not None else self._usage

    def _load_tree(self) -> tuple[dict[str, Any] | None, dict[str, dict[str, dict[str, list[Any]]]]]:
        if self._store is None:
            return None, self._usage
        state = self._store.load()
        return state, state["budgets"]

    def _get(self, tree: dict, sid: str, lid: str, bkt: str) -> tuple[int, float]:
        row = tree.get(sid, {}).get(lid, {}).get(bkt)
        return (int(row[0]), float(row[1])) if row else (0, 0.0)

    def check(self, session_id: str, rule: ActionRule, call: ToolCall, now: datetime) -> str | None:
        """Return violation reason if executing `call` would exceed `rule.budget`, else None (read-only)."""
        budget = rule.budget
        if budget is None:
            return None
        bkt = bucket_key(budget.window, rule.tz, now)
        with self._lock:
            used_calls, used_amount = self._get(self._read_tree(), session_id, rule.id, bkt)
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

    def commit(self, session_id: str, rules: list[ActionRule], call: ToolCall, now: datetime) -> None:
        """Record usage for every applicable budget rule (called ONLY when a call is allowed/executed)."""
        with self._lock:
            state, tree = self._load_tree()
            changed = False
            for rule in rules:
                budget = rule.budget
                if budget is None:
                    continue
                bkt = bucket_key(budget.window, rule.tz, now)
                used_calls, used_amount = self._get(tree, session_id, rule.id, bkt)
                add_amt = 0.0
                if budget.max_amount is not None:
                    amt, err = extract_amount(call.args, budget.amount_field)
                    if err is None and amt is not None:
                        add_amt = amt
                tree.setdefault(session_id, {}).setdefault(rule.id, {})[bkt] = [used_calls + 1, used_amount + add_amt]
                changed = True
            if changed and state is not None and self._store is not None:
                self._store.save(state)

    def snapshot(self, session_id: str, law_id: str, window: str, tz_name: str | None, now: datetime) -> tuple[int, float]:
        bkt = bucket_key(window, tz_name, now)
        with self._lock:
            return self._get(self._read_tree(), session_id, law_id, bkt)

    def clear(self, session_id: str | None = None, *, session_only: bool = False) -> None:
        with self._lock:
            state, tree = self._load_tree()
            changed = False
            sids = [session_id] if session_id is not None else list(tree)
            for sid in sids:
                laws = tree.get(sid)
                if not laws:
                    continue
                if not session_only:
                    del tree[sid]
                    changed = True
                else:
                    for lid in list(laws):
                        if "session" in laws[lid]:
                            del laws[lid]["session"]
                            changed = True
                        if not laws[lid]:
                            del laws[lid]
                    if not laws:
                        del tree[sid]
            if changed and state is not None and self._store is not None:
                self._store.save(state)
