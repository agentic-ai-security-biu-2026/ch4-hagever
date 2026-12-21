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

_CURRENCY_KEY_RE = re.compile(
    r"(?:^|_)(?:currency|ccy|curr|denom|iso|(?:money|price|pay|currency|amount|cost|fund)_unit)(?:$|_)", re.I)
_UNIT_KEY_RE = re.compile(r"(?:^|_)unit(?:$|_)", re.I)
_ISO_CODE_RE, _CURR_SYM_RE = re.compile(r"^[A-Z]{3}$"), re.compile(r"[$€£₪¥₹₿]")
_CAMEL_KEY_RE, _ACRONYM_KEY_RE = re.compile(r"([a-z0-9])([A-Z])"), re.compile(r"([A-Z]+)([A-Z][a-z])")
_AMOUNT_SUFFIXES = ("_amount", "_total", "_sum", "_value", "_amt")
_METADATA_VALUE_KEYS = frozenset(
    {"account_value", "portfolio_value", "balance_value", "market_value", "net_worth_value"})
_ECHO_TOTAL_KEYS = frozenset({"invoice_total", "order_total", "order_value"})
_SURCHARGE_KEYS = frozenset({"tax_amount", "vat_amount", "fee_amount", "tip_amount", "shipping_amount", "duty_amount"})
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


def _norm_key(k: str) -> str:
    return _CAMEL_KEY_RE.sub(r"\1_\2", _ACRONYM_KEY_RE.sub(r"\1_\2", k.strip())).lower()


def _check_currency(args: dict[str, Any], want_currency: str | None) -> str | None:
    if not want_currency:
        return None
    want = want_currency.strip().upper()
    hits = _collect_keys(args, lambda k: bool(_CURRENCY_KEY_RE.search(nk := _norm_key(k)) or _UNIT_KEY_RE.search(nk)))
    for key, val in hits:
        raw = "" if val is None else str(val).strip()
        is_c = raw and (_CURRENCY_KEY_RE.search(_norm_key(key)) or raw.lower() in _CURR_MAP
                        or _ISO_CODE_RE.match(raw) or _CURR_SYM_RE.search(raw))
        if is_c and _CURR_MAP.get(raw.lower(), raw.upper()) != want:
            return f"currency mismatch: call currency {raw!r} != law currency {want!r}"
    return None


def _parse_num(raw: Any, label: str = "amount", *, allow_zero: bool = False) -> tuple[float | None, str | None]:
    if raw is None or isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
        return None, f"{'boolean' if isinstance(raw, bool) else 'non-numeric'} {label} rejected (fail-closed)"
    if isinstance(raw, str) and not (raw := raw.strip().replace(",", "")):
        return None, f"empty {label} rejected (fail-closed)"
    try: val = float(raw)
    except ValueError: return None, f"non-numeric {label} rejected (fail-closed)"
    if not math.isfinite(val) or ((val < 0) if allow_zero else (val <= 0)):
        return None, (f"non-finite {label} rejected (fail-closed)" if not math.isfinite(val)
                      else f"{'negative' if allow_zero else 'non-positive'} {label} rejected (fail-closed)")
    return val, None


def extract_amount(args: dict[str, Any], amount_field: str = "amount") -> tuple[float | None, str | None]:
    """Fail-closed recursive numeric extraction (rejects missing, bool, NaN/Inf, <=0, and multi-key smuggling)."""
    low_primary = amount_field.lower()
    is_amt = lambda k: (kl := k.strip().lower()) == low_primary or (kl not in _METADATA_VALUE_KEYS  # noqa: E731
                        and (kl in {"amount", "amt", "value", "sum", "total"} or kl.endswith(_AMOUNT_SUFFIXES)))
    top_surch = {k: v for k, v in args.items() if isinstance(k, str)
                 and (kl := k.strip().lower()) in _SURCHARGE_KEYS and kl != low_primary}
    no_nested = not any(_collect_keys(v, is_amt) for v in args.values())
    top_primary = ([(k, v) for k, v in args.items() if isinstance(k, str) and k not in top_surch and is_amt(k)]
                   if top_surch else [])
    use_surch = bool(top_surch) and len(top_primary) == 1 and no_nested
    hits = top_primary if use_surch else _collect_keys(args, is_amt)
    if len(hits) == 2 and not top_surch and no_nested:
        ks = {hits[0][0].strip().lower(), hits[1][0].strip().lower()}
        if (ks & {low_primary, "amount", "amt"}) and (ks & _ECHO_TOTAL_KEYS):
            p1, p2 = _parse_num(hits[0][1]), _parse_num(hits[1][1])
            hits = [hits[0]] if (p1[1] is None and p2[1] is None and abs(p1[0] - p2[0]) <= 1e-9) else hits
    if len(hits) > 1 or not hits or hits[0][1] is None:
        return None, (f"ambiguous multiple amount fields rejected ({', '.join(sorted({k for k, _ in hits}))})"
                      if len(hits) > 1 else f"missing numeric amount field ('{amount_field}')")
    if (res := _parse_num(hits[0][1]))[1] is not None:
        return res
    val = res[0]
    for k, sv in (top_surch.items() if use_surch else ()):
        if (sres := _parse_num(sv, k, allow_zero=True))[1] is not None:
            return sres
        val += sres[0]
    return (val, None) if math.isfinite(val) else (None, "non-finite amount rejected (fail-closed)")


class BudgetLedger:
    """Thread-safe usage tracker keyed by (session_id, law_id, bucket); optionally backed by runtime_state."""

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
                new_amt = used_amount + (amt if (err is None and amt is not None) else 0.0)
                tree.setdefault(session_id, {}).setdefault(rule.id, {})[bkt] = [used_calls + 1, new_amt]
                changed = True
            self._save_if(state, changed)

    def snapshot(self, sid: str, lid: str, window: str, tz_name: str | None, now: datetime) -> tuple[int, float]:
        with self._lock:
            return self._get(self._tree()[1], sid, lid, bucket_key(window, tz_name, now))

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
                    changed |= any(laws[lid].pop("session", None) is not None for lid in list(laws))
                    for lid in [lid for lid, b in laws.items() if not b]:
                        del laws[lid]
                    if not laws:
                        del tree[sid]
            self._save_if(state, changed)
