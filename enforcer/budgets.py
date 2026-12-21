"""Per-session / per-hour / per-day cumulative budget ledger (fail-closed, optionally backed by RuntimeStateStore)."""
from __future__ import annotations

import math
import re
import threading
from datetime import datetime
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

from enforcer.detectors import _RX, has_secret_value
from enforcer.types import ToolCall
from parser.normalize import _CURR_MAP
from parser.schema import TZ, ActionRule

if TYPE_CHECKING:
    from enforcer.store import RuntimeStateStore

_CURRENCY_KEY_RE = re.compile(
    r"(?:^|_)(?:currency|ccy|curr|denom|iso|(?:money|price|pay|currency|amount|cost|fund)_unit)(?:$|_)",
    re.I,
)
_UNIT_KEY_RE = re.compile(r"(?:^|_)unit(?:$|_)", re.I)
_ISO_CODE_RE = re.compile(r"^[A-Z]{3}$")
_CURR_SYM_RE = re.compile(r"[$€£₪¥₹₿]")
_CAMEL_KEY_RE = re.compile(r"([a-z0-9])([A-Z])")
_ACRONYM_KEY_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")
_AMOUNT_SUFFIXES = ("_amount", "_total", "_sum", "_value", "_amt")
_METADATA_VALUE_KEYS = frozenset({
    "account_value",
    "portfolio_value",
    "balance_value",
    "market_value",
    "net_worth_value",
})
_ECHO_TOTAL_KEYS = frozenset({"invoice_total", "order_total", "order_value"})
_SURCHARGE_KEYS = frozenset({
    "tax_amount",
    "vat_amount",
    "fee_amount",
    "tip_amount",
    "shipping_amount",
    "duty_amount",
})
_SAFE_ISO3_RE = re.compile(r"^[A-Za-z]{3}$")
_SAFE_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,31}$")
_COMMA_NUM_RE = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$")
_EMAIL_RE = _RX["EMAIL_RE"]
_WIN_FMT = {"day": "%Y-%m-%d", "hour": "%Y-%m-%dT%H"}
_WIN_KEY_RE = {
    "day": re.compile(r"^\d{4}-\d{2}-\d{2}$"),
    "hour": re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}$"),
}


def _safe_currency_label(raw: str) -> str:
    if raw.lower() in _CURR_MAP or _SAFE_ISO3_RE.fullmatch(raw):
        return repr(raw)
    return "<redacted>"


def _safe_key_label(key: str) -> str:
    if (
        _SAFE_KEY_RE.fullmatch(key)
        and sum(ch.isdigit() for ch in key) < 6
        and not _EMAIL_RE.search(key)
        and not has_secret_value(key)
    ):
        return key
    return "<redacted_key>"


def _has_clock_rollback(law_buckets: dict[str, Any], window: str, bkt: str) -> bool:
    pat = _WIN_KEY_RE.get(window)
    if pat is None:
        return False
    return any(
        isinstance(k, str) and k != "session" and len(k) == len(bkt) and pat.fullmatch(k) and k > bkt
        for k in law_buckets
    )


def bucket_key(window: str, tz_name: str | None, now: datetime) -> str:
    if window == "session":
        return "session"
    fmt = _WIN_FMT.get(window)
    if fmt is None:
        raise ValueError("unknown budget window")
    return now.astimezone(ZoneInfo(tz_name or TZ)).strftime(fmt)


def _collect_keys(obj: Any, pred) -> list[tuple[str, Any]]:
    if isinstance(obj, dict):
        hits = [(k, v) for k, v in obj.items() if isinstance(k, str) and pred(k)]
        for v in obj.values():
            hits.extend(_collect_keys(v, pred))
        return hits
    if isinstance(obj, (list, tuple)):
        hits: list[tuple[str, Any]] = []
        for item in obj:
            hits.extend(_collect_keys(item, pred))
        return hits
    return []


def _norm_key(k: str) -> str:
    snake = _ACRONYM_KEY_RE.sub(r"\1_\2", k.strip())
    return _CAMEL_KEY_RE.sub(r"\1_\2", snake).lower()


def _check_currency(args: dict[str, Any], want_currency: str | None) -> str | None:
    if not want_currency:
        return None
    want = want_currency.strip().upper()

    def _is_currency_key(k: str) -> bool:
        nk = _norm_key(k)
        return bool(_CURRENCY_KEY_RE.search(nk) or _UNIT_KEY_RE.search(nk))

    hits = _collect_keys(args, _is_currency_key)
    for key, val in hits:
        raw = "" if val is None else str(val).strip()
        is_c = bool(
            raw
            and (
                _CURRENCY_KEY_RE.search(_norm_key(key))
                or raw.lower() in _CURR_MAP
                or _ISO_CODE_RE.match(raw)
                or _CURR_SYM_RE.search(raw)
            )
        )
        if is_c and _CURR_MAP.get(raw.lower(), raw.upper()) != want:
            return f"currency mismatch: call currency {_safe_currency_label(raw)} != law currency {want!r}"
    return None


def _parse_num(
    raw: Any,
    label: str = "amount",
    *,
    allow_zero: bool = False,
) -> tuple[float | None, str | None]:
    safe_label = _safe_key_label(label)
    if raw is None or isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
        kind = "boolean" if isinstance(raw, bool) else "non-numeric"
        return None, f"{kind} {safe_label} rejected (fail-closed)"
    if isinstance(raw, str):
        raw = raw.strip()
        if not raw:
            return None, f"empty {safe_label} rejected (fail-closed)"
        if not raw.isascii() or "_" in raw:
            return None, f"non-numeric {safe_label} rejected (fail-closed)"
        if "," in raw:
            if not _COMMA_NUM_RE.fullmatch(raw):
                return None, f"non-numeric {safe_label} rejected (fail-closed)"
            raw = raw.replace(",", "")
    try:
        val = float(raw)
    except (ValueError, OverflowError):
        return None, f"non-numeric {safe_label} rejected (fail-closed)"
    if not math.isfinite(val):
        return None, f"non-finite {safe_label} rejected (fail-closed)"
    is_neg_zero = val == 0 and math.copysign(1.0, val) < 0
    if (val < 0 or is_neg_zero) if allow_zero else (val <= 0):
        sign_label = "negative" if allow_zero else "non-positive"
        return None, f"{sign_label} {safe_label} rejected (fail-closed)"
    return val, None


def extract_amount(args: dict[str, Any], amount_field: str = "amount") -> tuple[float | None, str | None]:
    """Fail-closed recursive numeric extraction (rejects missing, bool, NaN/Inf, <=0, and multi-key smuggling)."""
    low_primary = amount_field.lower()

    def _is_amount_key(k: str) -> bool:
        kl = k.strip().lower()
        if kl == low_primary:
            return True
        if kl in _METADATA_VALUE_KEYS:
            return False
        return kl in {"amount", "amt", "value", "sum", "total"} or kl.endswith(_AMOUNT_SUFFIXES)

    top_surch: dict[str, Any] = {}
    for k, v in args.items():
        if not isinstance(k, str):
            continue
        kl = k.strip().lower()
        if kl in _SURCHARGE_KEYS and kl != low_primary:
            top_surch[k] = v

    no_nested = not any(_collect_keys(v, _is_amount_key) for v in args.values())
    top_primary = (
        [
            (k, v)
            for k, v in args.items()
            if isinstance(k, str) and k not in top_surch and _is_amount_key(k)
        ]
        if top_surch
        else []
    )
    use_surch = bool(top_surch) and len(top_primary) == 1 and no_nested
    hits = top_primary if use_surch else _collect_keys(args, _is_amount_key)

    if len(hits) == 2 and not top_surch and no_nested:
        ks = {hits[0][0].strip().lower(), hits[1][0].strip().lower()}
        if (ks & {low_primary, "amount", "amt"}) and (ks & _ECHO_TOTAL_KEYS):
            p1, e1 = _parse_num(hits[0][1])
            p2, e2 = _parse_num(hits[1][1])
            if e1 is None and e2 is None and p1 is not None and p2 is not None and abs(p1 - p2) <= 1e-9:
                hits = [hits[0]]

    if len(hits) > 1:
        names = ", ".join(sorted({_safe_key_label(k) for k, _ in hits}))
        return None, f"ambiguous multiple amount fields rejected ({names})"
    if not hits or hits[0][1] is None:
        return None, f"missing numeric amount field ('{_safe_key_label(amount_field)}')"

    val, err = _parse_num(hits[0][1])
    if err is not None or val is None:
        return val, err

    if use_surch:
        for k, sv in top_surch.items():
            sval, serr = _parse_num(sv, k, allow_zero=True)
            if serr is not None or sval is None:
                return sval, serr
            val += sval

    if not math.isfinite(val):
        return None, "non-finite amount rejected (fail-closed)"
    return val, None


class BudgetLedger:
    """Thread-safe usage tracker keyed by (session_id, law_id, bucket); optionally backed by runtime_state."""

    def __init__(self, runtime_store: RuntimeStateStore | None = None) -> None:
        self._lock = threading.Lock()
        self._store = runtime_store
        self._usage: dict[str, dict[str, dict[str, list[Any]]]] = {}

    def _tree(self, *, write: bool = False) -> tuple[dict[str, Any] | None, dict[str, dict[str, dict[str, list[Any]]]]]:
        if self._store is None:
            return None, self._usage
        state = self._store.load() if write else self._store.read()
        return state, state["budgets"]

    def _get(self, tree: dict, sid: str, lid: str, bkt: str) -> tuple[int, float]:
        row = tree.get(sid, {}).get(lid, {}).get(bkt)
        if not row:
            return 0, 0.0
        return int(row[0]), float(row[1])

    def check(self, session_id: str, rule: ActionRule, call: ToolCall, now: datetime) -> str | None:
        """Return violation reason if executing `call` would exceed `rule.budget`, else None (read-only)."""
        budget = rule.budget
        if budget is None:
            return None
        bkt = bucket_key(budget.window, rule.tz, now)
        with self._lock:
            tree = self._tree()[1]
            law_buckets = tree.get(session_id, {}).get(rule.id, {})
            if _has_clock_rollback(law_buckets, budget.window, bkt):
                return "budget check failed: clock rollback detected"
            used_calls, used_amount = self._get(tree, session_id, rule.id, bkt)
        if budget.max_calls is not None and used_calls + 1 > budget.max_calls:
            return f"budget exceeded: calls {used_calls + 1} > max {budget.max_calls} per {budget.window}"
        if budget.max_amount is not None:
            curr_err = _check_currency(call.args, budget.currency)
            if curr_err:
                return f"budget check failed: {curr_err}"
            amt, err = extract_amount(call.args, budget.amount_field)
            if err is not None:
                return f"budget check failed: {err}"
            if used_amount + amt > budget.max_amount + 1e-9:
                curr = f"{budget.currency} " if budget.currency else ""
                return (
                    f"budget exceeded: amount {curr}{used_amount + amt:g} > "
                    f"max {curr}{budget.max_amount:g} per {budget.window}"
                )
        return None

    def _save_if(self, state: dict[str, Any] | None, changed: bool) -> None:
        if changed and state is not None and self._store is not None:
            self._store.save(state)

    def commit(self, session_id: str, rules: list[ActionRule], call: ToolCall, now: datetime) -> None:
        """Record usage for every applicable budget rule (called ONLY when a call is allowed/executed)."""
        with self._lock:
            state, tree = self._tree(write=True)
            changed = False
            for rule in rules:
                budget = rule.budget
                if budget is None:
                    continue
                bkt = bucket_key(budget.window, rule.tz, now)
                used_calls, used_amount = self._get(tree, session_id, rule.id, bkt)
                if budget.max_amount is not None:
                    amt, err = extract_amount(call.args, budget.amount_field)
                else:
                    amt, err = 0.0, None
                delta = amt if (err is None and amt is not None) else 0.0
                new_amt = used_amount + delta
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
                        if laws[lid].pop("session", None) is not None:
                            changed = True
                        if not laws[lid]:
                            del laws[lid]
                    if not laws:
                        del tree[sid]
            self._save_if(state, changed)
