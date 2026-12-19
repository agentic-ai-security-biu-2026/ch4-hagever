"""Signed append-only law store and hash-chained audit log. Stdlib only, fail-closed."""
from __future__ import annotations

try:
    import fcntl
except ImportError:  # Windows: in-process threading.Lock still serializes appends
    fcntl = None
import hashlib
import hmac
import json
import os
import secrets
import threading
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from enforcer.types import AuditEntry, Decision, SignedLaws
from parser.schema import Rule

GENESIS = "0" * 64
_RULES = TypeAdapter(list[Rule])


class TamperError(RuntimeError):
    """The law file or the audit chain failed verification."""


def _canon(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class LawStore:
    """laws.json = canonical JSON of {version, rules, hmac_sha256}. Rules are only ever added."""

    def __init__(self, path: Path, hmac_key: bytes):
        if not hmac_key:
            raise ValueError("empty HMAC key")
        self.path, self._key, self._lock = Path(path), hmac_key, threading.Lock()
        self._cache_sig: tuple[int, int, int, int, int] | None = None
        self._cache_rules: list[Rule] = []
        self._cache_hmac: str = ""

    def _sign(self, version: int, rules: list[dict]) -> str:
        msg = _canon({"version": version, "rules": rules}).encode()
        return hmac.new(self._key, msg, hashlib.sha256).hexdigest()

    def _render(self, rules: list) -> str:
        dumped = _RULES.dump_python(rules, mode="json")
        return _canon({"version": 1, "rules": dumped, "hmac_sha256": self._sign(1, dumped)})

    def load(self) -> list[Rule]:
        try:
            st = os.stat(self.path)
        except FileNotFoundError:
            self._cache_sig, self._cache_rules, self._cache_hmac = None, [], ""
            return []
        except OSError as e:
            raise TamperError(f"unreadable law file: {type(e).__name__}") from None
        sig = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        if sig == self._cache_sig:
            return list(self._cache_rules)
        try:
            raw = self.path.read_text(encoding="utf-8")
            doc = SignedLaws.model_validate_json(raw)
        except (OSError, UnicodeDecodeError, ValidationError) as e:
            self._cache_sig = None
            raise TamperError(f"unreadable law file: {type(e).__name__}") from None
        dumped = _RULES.dump_python(doc.rules, mode="json")
        if not hmac.compare_digest(doc.hmac_sha256, self._sign(doc.version, dumped)):
            self._cache_sig = None
            raise TamperError("bad law signature")
        if doc.version != 1 or raw != self._render(doc.rules):  # any byte change, even one JSON ignores
            self._cache_sig = None
            raise TamperError("non-canonical law file")
        self._cache_sig, self._cache_rules, self._cache_hmac = sig, list(doc.rules), doc.hmac_sha256
        return list(doc.rules)

    def append(self, new_rules: list[Rule]) -> list[Rule]:
        """Verify, give "auto" rules the next L-NNN ids, write atomically. Returns the added rules."""
        with self._lock:
            rules = self.load()
            used = {r.id for r in rules}
            added = []
            for r in new_rules:
                if r.id == "auto":
                    n = len(used) + 1
                    while f"L-{n:03d}" in used:
                        n += 1
                    r = r.model_copy(update={"id": f"L-{n:03d}"})
                if r.id in used:
                    raise ValueError(f"duplicate law id {r.id}")
                used.add(r.id)
                added.append(r)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            _write_atomic(self.path, self._render(rules + added))
            return added

    def current_hmac(self) -> str:
        """The signature field of laws.json, or "" when there is no file. Call load() to verify it."""
        try:
            st = os.stat(self.path)
        except FileNotFoundError:
            return ""
        except OSError as e:
            raise TamperError(f"unreadable law file: {type(e).__name__}") from None
        sig = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        if sig == self._cache_sig:
            return self._cache_hmac
        try:
            return SignedLaws.model_validate_json(self.path.read_text(encoding="utf-8")).hmac_sha256
        except (OSError, UnicodeDecodeError, ValidationError) as e:
            raise TamperError(f"unreadable law file: {type(e).__name__}") from None

    def verify(self) -> bool:
        try:
            self.load()
            return True
        except TamperError:
            return False


def _entry_hash(prev_hash: str, body: dict) -> str:
    return hashlib.sha256((prev_hash + _canon(body)).encode()).hexdigest()


def _entry_hmac(audit_key: bytes, entry_hash: str) -> str:
    return hmac.new(audit_key, b"audit-entry:v1:" + entry_hash.encode("ascii"), hashlib.sha256).hexdigest()


class AuditLog:
    """audit.jsonl: one AuditEntry per line, hash-chained and optionally HMAC-authenticated."""

    def __init__(self, path: Path, hmac_key: bytes = b""):
        self.path, self._lock = Path(path), threading.Lock()
        self._key: bytes = hmac.new(hmac_key, b"audit-chain:v1", hashlib.sha256).digest() if hmac_key else b""
        self._cache_sig: tuple[int, int, int, int, int] | None = None
        self._cache_valid: bool = True
        self._cache_seq: int = 0
        self._cache_tail_hash: str = GENESIS
        self._cache_law_anchor: tuple[int, str] | None = None
        self._cache_registry_anchor: tuple[int, str] | None = None
        self._cache_honeytokens_anchor: str | None = None
        self._cache_budgets_anchor: str | None = None
        self._cache_warrants_anchor: str | None = None
        self._cache_compromised: set[str] = set()

    @staticmethod
    def _stat_sig(st: os.stat_result) -> tuple[int, int, int, int, int]:
        return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)

    def _reset_empty(self) -> None:
        self._cache_sig = None
        self._cache_valid = True
        self._cache_seq = 0
        self._cache_tail_hash = GENESIS
        self._cache_law_anchor = None
        self._cache_registry_anchor = None
        self._cache_honeytokens_anchor = None
        self._cache_budgets_anchor = None
        self._cache_warrants_anchor = None
        self._cache_compromised = set()

    def _refresh_unlocked(self) -> bool:
        """Verify and cache chain state in a single pass; O(1) when file stat is unchanged."""
        try:
            st = os.stat(self.path)
        except FileNotFoundError:
            self._reset_empty()
            return True
        except OSError:
            self._cache_sig = None
            self._cache_valid = False
            return False
        sig = self._stat_sig(st)
        if sig == self._cache_sig:
            return self._cache_valid
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
            entries = [AuditEntry.model_validate_json(line) for line in lines]
        except (OSError, UnicodeDecodeError, ValidationError):
            self._cache_sig = sig
            self._cache_valid = False
            return False
        prev = GENESIS
        law_anchor: tuple[int, str] | None = None
        reg_anchor: tuple[int, str] | None = None
        ht_anchor: str | None = None
        bud_anchor: str | None = None
        war_anchor: str | None = None
        compromised: set[str] = set()
        for seq, e in enumerate(entries, 1):
            body = e.model_dump(mode="json", exclude={"entry_hash", "entry_hmac"}, exclude_none=True)
            if e.seq != seq or e.prev_hash != prev or e.entry_hash != _entry_hash(prev, body):
                self._cache_sig = sig
                self._cache_valid = False
                return False
            if self._key and (not e.entry_hmac or not hmac.compare_digest(e.entry_hmac, _entry_hmac(self._key, e.entry_hash))):
                self._cache_sig = sig
                self._cache_valid = False
                return False
            prev = e.entry_hash
            if e.outcome == "law_change":
                law_anchor = (e.laws_count, e.laws_hmac)
            if e.registry_count is not None and e.registry_hmac is not None:
                reg_anchor = (e.registry_count, e.registry_hmac)
            if e.honeytokens_hmac is not None:
                ht_anchor = e.honeytokens_hmac
            if e.budgets_hmac is not None:
                bud_anchor = e.budgets_hmac
            if e.warrants_hmac is not None:
                war_anchor = e.warrants_hmac
            if e.outcome == "honeytoken_tripped" and e.session_id not in ("__admin__", "<redacted_session>"):
                compromised.add(e.session_id)
            elif e.outcome in ("admin_session_reset", "admin_session_token"):
                compromised.discard(e.session_id)
        self._cache_sig = sig
        self._cache_valid = True
        self._cache_seq = len(entries)
        self._cache_tail_hash = prev
        self._cache_law_anchor = law_anchor
        self._cache_registry_anchor = reg_anchor
        self._cache_honeytokens_anchor = ht_anchor
        self._cache_budgets_anchor = bud_anchor
        self._cache_warrants_anchor = war_anchor
        self._cache_compromised = compromised
        return True

    def entries(self) -> list[AuditEntry]:
        if not self.path.exists():
            return []
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
            return [AuditEntry.model_validate_json(line) for line in lines]
        except (OSError, UnicodeDecodeError, ValidationError) as e:
            raise TamperError(f"unreadable audit log: {type(e).__name__}") from None

    def verify_chain(self) -> bool:
        with self._lock:
            return self._refresh_unlocked()

    def latest_law_anchor(self) -> tuple[int, str] | None:
        """(laws_count, laws_hmac) of the newest "law_change" entry. Raises TamperError on a broken chain."""
        with self._lock:
            if not self._refresh_unlocked():
                raise TamperError("audit chain broken")
            return self._cache_law_anchor

    def latest_registry_anchor(self) -> tuple[int, str] | None:
        """(registry_count, registry_hmac) of the newest registry anchor. Raises TamperError on a broken chain."""
        with self._lock:
            if not self._refresh_unlocked():
                raise TamperError("audit chain broken")
            return self._cache_registry_anchor

    def latest_honeytokens_anchor(self) -> str | None:
        """HMAC of the newest honeytokens anchor. Raises TamperError on a broken chain."""
        with self._lock:
            if not self._refresh_unlocked():
                raise TamperError("audit chain broken")
            return self._cache_honeytokens_anchor

    def latest_budgets_anchor(self) -> str | None:
        """HMAC of the newest budgets anchor. Raises TamperError on a broken chain."""
        with self._lock:
            if not self._refresh_unlocked():
                raise TamperError("audit chain broken")
            return self._cache_budgets_anchor

    def latest_warrants_anchor(self) -> str | None:
        """HMAC of the newest warrants anchor. Raises TamperError on a broken chain."""
        with self._lock:
            if not self._refresh_unlocked():
                raise TamperError("audit chain broken")
            return self._cache_warrants_anchor

    def compromised_sessions(self) -> frozenset[str]:
        """Sessions currently revoked by honeytoken_tripped in audit.jsonl (cleared on reset/token mint)."""
        with self._lock:
            if not self._refresh_unlocked():
                raise TamperError("audit chain broken")
            return frozenset(self._cache_compromised)

    def append_law_anchor(self, laws_count: int, laws_hmac: str, reason: str, ts: str) -> AuditEntry:
        """Record the law file's state, so a deleted or rolled-back laws.json no longer verifies."""
        return self._write({"ts": ts, "tool": "__admin__", "session_id": "__admin__", "outcome": "law_change",
                            "reason": reason, "laws_count": laws_count, "laws_hmac": laws_hmac})

    def append_tool_event(
        self,
        outcome: str,
        tool: str,
        reason: str,
        ts: str,
        registry_count: int | None = None,
        registry_hmac: str | None = None,
    ) -> AuditEntry:
        """Record a tool provenance event (tool_quarantined or tool_approved) with optional registry anchor."""
        return self._write({
            "ts": ts,
            "tool": tool,
            "session_id": "__admin__",
            "outcome": outcome,
            "reason": reason,
            "registry_count": registry_count,
            "registry_hmac": registry_hmac,
        })

    def append_admin_event(
        self,
        outcome: str,
        session_id: str,
        reason: str,
        ts: str,
        *,
        tool: str = "__admin__",
        warrant_id: str | None = None,
        call_hash: str | None = None,
        honeytokens_hmac: str | None = None,
        budgets_hmac: str | None = None,
        warrants_hmac: str | None = None,
    ) -> AuditEntry:
        """Record a hash-chained privileged admin action (zero raw tokens, secrets, or canary values)."""
        return self._write({
            "ts": ts,
            "tool": tool,
            "session_id": session_id,
            "outcome": outcome,
            "reason": reason,
            "warrant_id": warrant_id,
            "call_hash": call_hash,
            "honeytokens_hmac": honeytokens_hmac,
            "budgets_hmac": budgets_hmac,
            "warrants_hmac": warrants_hmac,
        })

    def append(self, decision: Decision, outcome_override: str | None = None,
               call_hash: str | None = None, warrant_id: str | None = None,
               budgets_hmac: str | None = None, warrants_hmac: str | None = None) -> AuditEntry:
        """Record a decision. Only entity type names are kept, never the detected values or call args."""
        return self._write({
            "call_hash": call_hash,
            "warrant_id": warrant_id,
            "budgets_hmac": budgets_hmac,
            "warrants_hmac": warrants_hmac,
            "ts": decision.evaluated_at,
            "tool": decision.tool,
            "session_id": decision.session_id,
            "outcome": outcome_override or decision.outcome,
            "matched_law_ids": [m.law_id for m in decision.matched],
            "matched_nl": [m.nl for m in decision.matched],
            "detected_entities": sorted({f.entity for m in decision.matched for f in m.findings}),
            "reason": decision.reason,
        })

    def _write(self, fields: dict) -> AuditEntry:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            if fcntl is not None:
                fcntl.flock(f, fcntl.LOCK_EX)  # the proxy and a stdio plugin may share one chain
            st_before = os.fstat(f.fileno())
            if st_before.st_size == 0:
                self._reset_empty()
                seq, prev = 1, GENESIS
            elif self._stat_sig(st_before) == self._cache_sig and self._cache_valid:
                seq, prev = self._cache_seq + 1, self._cache_tail_hash
            else:
                entries = self.entries()
                seq = len(entries) + 1
                prev = entries[-1].entry_hash if entries else GENESIS
                self._cache_sig = None  # force re-verify on next read if chain was modified externally
            entry = AuditEntry(**fields, seq=seq, prev_hash=prev, entry_hash="0" * 64)
            body = entry.model_dump(mode="json", exclude={"entry_hash", "entry_hmac"}, exclude_none=True)
            eh = _entry_hash(body["prev_hash"], body)
            upd: dict[str, str] = {"entry_hash": eh}
            if self._key:
                upd["entry_hmac"] = _entry_hmac(self._key, eh)
            entry = entry.model_copy(update=upd)
            f.write(entry.model_dump_json(exclude_none=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
            if self._cache_valid and (st_before.st_size == 0 or self._cache_sig is not None):
                self._cache_sig = self._stat_sig(os.fstat(f.fileno()))
                self._cache_seq = entry.seq
                self._cache_tail_hash = entry.entry_hash
                if entry.outcome == "law_change":
                    self._cache_law_anchor = (entry.laws_count, entry.laws_hmac)
                if entry.registry_count is not None and entry.registry_hmac is not None:
                    self._cache_registry_anchor = (entry.registry_count, entry.registry_hmac)
                if entry.honeytokens_hmac is not None:
                    self._cache_honeytokens_anchor = entry.honeytokens_hmac
                if entry.budgets_hmac is not None:
                    self._cache_budgets_anchor = entry.budgets_hmac
                if entry.warrants_hmac is not None:
                    self._cache_warrants_anchor = entry.warrants_hmac
                if entry.outcome == "honeytoken_tripped" and entry.session_id not in ("__admin__", "<redacted_session>"):
                    self._cache_compromised.add(entry.session_id)
                elif entry.outcome in ("admin_session_reset", "admin_session_token"):
                    self._cache_compromised.discard(entry.session_id)
            return entry
