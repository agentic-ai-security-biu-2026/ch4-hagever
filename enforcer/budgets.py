"""Per-session / per-hour / per-day cumulative budget ledger.

Fail-closed invariants:
  - Missing, non-numeric, boolean, NaN/Inf, or non-positive (<= 0) amounts are REJECTED (blocks refund bypass).
  - Denied calls NEVER consume budget.
  - Revoking a session clears its session-scoped ledger entries while preserving hour/day caps; explicit reset clears all.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
import threading
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from enforcer.store import TamperError, _canon, _write_atomic
from enforcer.types import ToolCall
from parser.schema import TZ, ActionRule

DEFAULT_TZ = TZ
_BUDGETS_DOMAIN = b"budgets:v1:"
_CURRENCY_NORM = {
    "₪": "ILS", "ils": "ILS", "nis": "ILS", 'ש"ח': "ILS", "שח": "ILS", "shekel": "ILS", "shekels": "ILS",
    "$": "USD", "usd": "USD", "dollar": "USD", "dollars": "USD",
    "€": "EUR", "eur": "EUR", "euro": "EUR", "euros": "EUR",
    "£": "GBP", "gbp": "GBP", "pound": "GBP", "pounds": "GBP",
}
_CURRENCY_KEY_RE = re.compile(r"(?:^|_)(?:currency|ccy|curr)(?:$|_)", re.I)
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


def _is_amount_key(key: str, primary: str) -> bool:
    low = key.strip().lower()
    return low in {primary.lower(), "amount", "value", "sum", "total"} or low.endswith(_AMOUNT_SUFFIXES)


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
        norm = _CURRENCY_NORM.get(raw.lower(), raw.upper())
        if norm != want:
            return f"currency mismatch: call currency {raw!r} != law currency {want!r}"
    return None


def extract_amount(args: dict[str, Any], amount_field: str = "amount") -> tuple[float | None, str | None]:
    """Fail-closed recursive numeric extraction for amount-capped budget laws (rejects multi-key/nested smuggling)."""
    amount_hits: list[tuple[str, Any]] = []
    _collect_keys(args, lambda k: _is_amount_key(k, amount_field), amount_hits)
    if len(amount_hits) > 1:
        names = ", ".join(sorted({k for k, _ in amount_hits}))
        return None, f"ambiguous multiple amount fields rejected ({names})"
    raw = amount_hits[0][1] if amount_hits else None
    found = bool(amount_hits)
    if not found or raw is None:
        return None, f"missing numeric amount field ('{amount_field}')"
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
    """Thread-safe cumulative usage tracker keyed by (session_id, law_id, bucket); optionally persisted & signed."""

    def __init__(self, path: Path | None = None, hmac_key: bytes = b"") -> None:
        self._lock = threading.Lock()
        self._usage: dict[tuple[str, str, str], tuple[int, float]] = {}
        self._path = Path(path) if path is not None else None
        self._key = hmac_key
        self._sig = ""
        if self._path is not None:
            if not hmac_key:
                raise ValueError("empty HMAC key")
            if self._path.exists():
                self._sync_locked()

    def _serialize_usage(self) -> list[list[Any]]:
        return [[k[0], k[1], k[2], int(v[0]), float(v[1])] for k, v in sorted(self._usage.items())]

    def _sign(self, rows: list[list[Any]]) -> str:
        msg = _BUDGETS_DOMAIN + _canon({"version": 1, "usage": rows}).encode("utf-8")
        return hmac.new(self._key, msg, hashlib.sha256).hexdigest()

    def _sync_locked(self) -> None:
        if self._path is None:
            return
        if not self._path.exists():
            if self._sig:
                raise TamperError("budgets file deleted")
            return
        try:
            raw = self._path.read_text(encoding="utf-8")
            doc = json.loads(raw)
            if not isinstance(doc, dict) or set(doc) != {"version", "usage", "hmac_sha256"} or doc.get("version") != 1:
                raise ValueError("bad version or extra keys")
            rows = doc["usage"]
            sig = str(doc["hmac_sha256"])
            if not isinstance(rows, list):
                raise ValueError("bad usage list")
            parsed: dict[tuple[str, str, str], tuple[int, float]] = {}
            norm_rows: list[list[Any]] = []
            for row in rows:
                if not isinstance(row, list) or len(row) != 5:
                    raise ValueError("bad usage row")
                sid, lid, bkt, calls, amt = str(row[0]), str(row[1]), str(row[2]), int(row[3]), float(row[4])
                parsed[(sid, lid, bkt)] = (calls, amt)
                norm_rows.append([sid, lid, bkt, calls, amt])
            if not hmac.compare_digest(sig, self._sign(norm_rows)):
                raise ValueError("bad signature")
            if raw != _canon({"version": 1, "usage": norm_rows, "hmac_sha256": sig}):
                raise ValueError("non-canonical budgets file")
            if sig != self._sig:
                self._usage = parsed
                self._sig = sig
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise TamperError(f"budgets file failed verification: {type(e).__name__}") from None

    def current_hmac(self) -> str:
        """Verified HMAC of budgets.json, or '' when absent (raises TamperError if tampered/deleted)."""
        with self._lock:
            self._sync_locked()
            return self._sig if (self._path is not None and self._path.exists()) else ""

    def _save_locked(self) -> None:
        if self._path is None:
            return
        rows = self._serialize_usage()
        sig = self._sign(rows)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        _write_atomic(self._path, _canon({"version": 1, "usage": rows, "hmac_sha256": sig}))
        self._sig = sig

    def check(self, session_id: str, rule: ActionRule, call: ToolCall, now: datetime) -> str | None:
        """Return violation reason if executing `call` would exceed `rule.budget`, else None (read-only)."""
        budget = rule.budget
        if budget is None:
            return None
        key = (session_id, rule.id, bucket_key(budget.window, rule.tz, now))
        with self._lock:
            self._sync_locked()
            used_calls, used_amount = self._usage.get(key, (0, 0.0))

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
            self._sync_locked()
            changed = False
            for rule in rules:
                budget = rule.budget
                if budget is None:
                    continue
                key = (session_id, rule.id, bucket_key(budget.window, rule.tz, now))
                used_calls, used_amount = self._usage.get(key, (0, 0.0))
                add_amt = 0.0
                if budget.max_amount is not None:
                    amt, err = extract_amount(call.args, budget.amount_field)
                    if err is None and amt is not None:
                        add_amt = amt
                self._usage[key] = (used_calls + 1, used_amount + add_amt)
                changed = True
            if changed:
                self._save_locked()

    def snapshot(self, session_id: str, law_id: str, window: str, tz_name: str | None, now: datetime) -> tuple[int, float]:
        key = (session_id, law_id, bucket_key(window, tz_name, now))
        with self._lock:
            self._sync_locked()
            return self._usage.get(key, (0, 0.0))

    def clear(self, session_id: str | None = None, *, session_only: bool = False) -> None:
        with self._lock:
            self._sync_locked()
            before = len(self._usage)
            if session_id is None:
                if session_only:
                    self._usage = {k: v for k, v in self._usage.items() if k[2] != "session"}
                else:
                    self._usage.clear()
            elif session_only:
                self._usage = {k: v for k, v in self._usage.items() if k[0] != session_id or k[2] != "session"}
            else:
                self._usage = {k: v for k, v in self._usage.items() if k[0] != session_id}
            if len(self._usage) != before:
                self._save_locked()
