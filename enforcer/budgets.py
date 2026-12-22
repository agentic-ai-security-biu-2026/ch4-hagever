"""Cumulative budgets per session, hour or day. An amount that cannot be read is a refusal."""
from __future__ import annotations

import math
import re
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from enforcer.detectors import _RX, has_secret_value
from enforcer.store import State
from enforcer.types import ToolCall
from parser.normalize import _CURR_MAP
from parser.schema import TZ, ActionRule

_CURRENCY_KEY_RE = re.compile(
    r"(?:^|_)(?:currency|ccy|curr|denom|iso|(?:money|price|pay|currency|amount|cost|fund)_unit)(?:$|_)",
    re.I,
)
_UNIT_KEY_RE = re.compile(r"(?:^|_)unit(?:$|_)", re.I)
_ISO_CODE_RE = re.compile(r"^[A-Z]{3}$")
_CURR_SYM_RE = re.compile(r"[$€£₪¥₹₿]")
_CAMEL_KEY_RE = re.compile(r"([a-z0-9])([A-Z])")
_ACRONYM_KEY_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")
_ALLCAPS_NET_RE = re.compile(r"([A-Z]{2,})(URL|URI|HOST)$")
_AMOUNT_PREFIXES = ("amount_", "amt_", "total_", "sum_")
_AMOUNT_SUFFIXES = ("_amount", "_total", "_sum", "_value", "_amt")
_NON_MONETARY_SUFFIXES = (
    "_id", "_key", "_ref", "_label", "_desc", "_description", "_note", "_memo", "_text",
    "_name", "_count", "_items", "_qty", "_quantity", "_format", "_mode", "_type", "_code",
    "_status", "_date", "_time", "_ts", "_field", "_currency", "_unit", "_hash",
)
_METADATA_VALUE_KEYS = frozenset({
    "account_value", "portfolio_value", "balance_value", "market_value", "net_worth_value",
})
_ECHO_TOTAL_KEYS = frozenset({"invoice_total", "order_total", "order_value"})
_SURCHARGE_KEYS = frozenset({
    "tax_amount", "vat_amount", "fee_amount", "tip_amount", "shipping_amount", "duty_amount",
})
_SAFE_ISO3_RE = re.compile(r"^[A-Za-z]{3}$")
_SAFE_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,31}$")
_COMMA_NUM_RE = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$")
_EMAIL_RE = _RX["EMAIL_RE"]
_WIN_FMT = {"day": "%Y-%m-%d", "hour": "%Y-%m-%dT%H"}
_WIN_KEY_RE = {"day": re.compile(r"^\d{4}-\d{2}-\d{2}$"), "hour": re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}$")}


def _safe_currency_label(raw: str) -> str:
    if raw.lower() in _CURR_MAP or _SAFE_ISO3_RE.fullmatch(raw):
        return repr(raw)
    return "<redacted>"


def _safe_key_label(key: str) -> str:
    ok = (
        _SAFE_KEY_RE.fullmatch(key) and sum(ch.isdigit() for ch in key) < 6
        and not _EMAIL_RE.search(key) and not has_secret_value(key)
    )
    return key if ok else "<redacted_key>"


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
        children: Any = obj.values()
    elif isinstance(obj, (list, tuple)):
        hits = []
        children = obj
    else:
        return []
    for item in children:
        hits.extend(_collect_keys(item, pred))
    return hits


def _norm_key(k: str) -> str:
    snake = _ACRONYM_KEY_RE.sub(r"\1_\2", k.strip())
    snake = _ALLCAPS_NET_RE.sub(r"\1_\2", snake)
    return _CAMEL_KEY_RE.sub(r"\1_\2", snake).lower()


def _check_currency(
    args: dict[str, Any], want_currency: str | None, currency_keys: frozenset[str] = frozenset(),
) -> str | None:
    if not want_currency:
        return None
    want = want_currency.strip().upper()

    def _is_currency_key(k: str) -> bool:
        if k in currency_keys:
            return True
        nk = _norm_key(k)
        return bool(_CURRENCY_KEY_RE.search(nk) or _UNIT_KEY_RE.search(nk))

    hits = _collect_keys(args, _is_currency_key)
    for key, val in hits:
        raw = "" if val is None else str(val).strip()
        is_c = bool(raw) and (
            key in currency_keys
            or bool(_CURRENCY_KEY_RE.search(_norm_key(key)))
            or raw.lower() in _CURR_MAP
            or bool(_ISO_CODE_RE.match(raw))
            or bool(_CURR_SYM_RE.search(raw))
        )
        if is_c and _CURR_MAP.get(raw.lower(), raw.upper()) != want:
            return f"currency mismatch: call currency {_safe_currency_label(raw)} != law currency {want!r}"
    return None


def _parse_num(raw: Any, label: str = "amount", *, allow_zero: bool = False) -> tuple[float | None, str | None]:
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


def extract_amount(
    args: dict[str, Any], amount_field: str = "amount", amount_keys: frozenset[str] = frozenset(),
) -> tuple[float | None, str | None]:
    """Fail-closed recursive numeric extraction (rejects missing, bool, NaN/Inf, <=0, and multi-key smuggling)."""
    low_primary = amount_field.lower()

    def _is_amount_key(k: str) -> bool:
        if k in amount_keys:
            return True
        kl = k.strip().lower()
        if kl == low_primary:
            return True
        if kl in _METADATA_VALUE_KEYS:
            return False
        if kl in {"amount", "amt", "value", "sum", "total"} or kl.endswith(_AMOUNT_SUFFIXES):
            return True
        if kl.startswith(_AMOUNT_PREFIXES) and not kl.endswith(_NON_MONETARY_SUFFIXES):
            nk = _norm_key(k)
            return not (_CURRENCY_KEY_RE.search(nk) or _UNIT_KEY_RE.search(nk))
        return False

    top_surch = {
        k: v for k, v in args.items() if isinstance(k, str) and k.strip().lower() in _SURCHARGE_KEYS - {low_primary}
    }
    no_nested = not any(_collect_keys(v, _is_amount_key) for v in args.values())
    top_primary = (
        [(k, v) for k, v in args.items() if isinstance(k, str) and k not in top_surch and _is_amount_key(k)]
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
    """Calls and amounts already used, stored under (session, law, time bucket)."""

    def __init__(self, state: State | None = None) -> None:
        self._state = state or State()

    def check(
        self, session_id: str, rule: ActionRule, call: ToolCall, now: datetime,
        *, arg_roles: dict[str, str] | None = None,
    ) -> str | None:
        """Return why `call` would exceed `rule.budget`, or None. Changes nothing."""
        budget = rule.budget
        if budget is None:
            return None
        bkt = bucket_key(budget.window, rule.tz, now)
        buckets = self._state.section("budgets", session_id, rule.id)
        if _has_clock_rollback(buckets, budget.window, bkt):
            return "budget check failed: clock rollback detected"
        used_calls, used_amount = buckets.get(bkt, (0, 0.0))
        if budget.max_calls is not None and used_calls + 1 > budget.max_calls:
            return f"budget exceeded: calls {used_calls + 1} > max {budget.max_calls} per {budget.window}"
        if budget.max_amount is not None:
            roles = arg_roles or {}
            curr_keys = frozenset(k for k, r in roles.items() if r == "currency")
            amt_keys = frozenset(k for k, r in roles.items() if r == "amount")
            curr_err = _check_currency(call.args, budget.currency, curr_keys)
            if curr_err:
                return f"budget check failed: {curr_err}"
            amt, err = extract_amount(call.args, budget.amount_field, amt_keys)
            if err is not None:
                return f"budget check failed: {err}"
            if used_amount + amt > budget.max_amount + 1e-9:
                curr = f"{budget.currency} " if budget.currency else ""
                total_s = f"{used_amount + amt:g}"
                return f"budget exceeded: amount {curr}{total_s} > max {curr}{budget.max_amount:g} per {budget.window}"
        return None

    def commit(
        self, session_id: str, rules: list[ActionRule], call: ToolCall, now: datetime,
        *, arg_roles: dict[str, str] | None = None,
    ) -> None:
        """Record the use of every budget that applies. Called only when a call is allowed."""
        amt_keys = frozenset(k for k, r in (arg_roles or {}).items() if r == "amount")
        for rule in rules:
            budget = rule.budget
            if budget is None:
                continue
            path = ("budgets", session_id, rule.id, bucket_key(budget.window, rule.tz, now))
            used_calls, used_amount = self._state.get(*path) or (0, 0.0)
            amount = (
                extract_amount(call.args, budget.amount_field, amt_keys)[0]
                if budget.max_amount is not None
                else None
            )
            self._state.put(path, [used_calls + 1, used_amount + (amount or 0.0)])

    def snapshot(self, sid: str, lid: str, window: str, tz_name: str | None, now: datetime) -> tuple[int, float]:
        """Return (calls, amount) used in the current bucket."""
        used_calls, used_amount = self._state.get("budgets", sid, lid, bucket_key(window, tz_name, now)) or (0, 0.0)
        return used_calls, used_amount
