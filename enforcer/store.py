"""SignedDocument, RuntimeStateStore, LawStore, AuditLog, WitnessHead, and StateManager. Fail-closed."""
from __future__ import annotations

import copy
import hashlib
import hmac
import json
import os
import secrets
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

try:
    import fcntl
except ImportError:
    fcntl = None

from pydantic import TypeAdapter, ValidationError

from enforcer.types import AuditEntry, Decision
from parser.schema import Rule

GENESIS = "0" * 64
_LAWS_DOMAIN = b"policy-compiler:laws:v1\n"
_RUNTIME_DOMAIN = b"policy-compiler:runtime:v2\n"
_WITNESS_DOMAIN = b"policy-compiler:witness:v1\n"
_ROOT_DOMAIN = b"pc:root:v2:"
_RUNTIME_KEYS = frozenset({
    "budgets",
    "spent_warrants",
    "window",
    "session_token_hashes",
    "session_taint",
    "vault_meta",
    "sessions",
    "code_provenance",
})
_RULES = TypeAdapter(list[Rule])
_StatSig = tuple[int, int, int, int, int]


class TamperError(RuntimeError):
    """A signed store, audit chain, or witness head failed verification."""


def _canon(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _stat_sig(st: os.stat_result) -> _StatSig:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _is_hex64(val: object) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(c in "0123456789abcdef" for c in val)


def _ok(fn: Callable[[], Any]) -> bool:
    try:
        fn()
        return True
    except TamperError:
        return False


def _strip_env(doc: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in doc.items() if k not in ("version", "hmac_sha256")}


class SignedDocument:
    """Canonical JSON + domain-separated HMAC-SHA256 store with stat-cache & post-load deletion detection."""

    def __init__(
        self,
        path: Path,
        hmac_key: bytes,
        domain: bytes,
        *,
        version: int = 1,
        legacy_domain: bytes | None = None,
        label: str = "state",
    ):
        if not hmac_key:
            raise ValueError("empty HMAC key")
        self.path = Path(path)
        self._key = hmac_key
        self._domain = domain
        self._version = version
        self._legacy_domain = legacy_domain
        self._label = label
        self._cache_sig: _StatSig | None = None
        self._cache_payload: dict[str, Any] | None = None
        self._cache_hmac = ""
        self._seen_file = False

    def _sign(self, version: int, payload: dict[str, Any], domain: bytes | None = None) -> str:
        dom = self._domain if domain is None else domain
        body = _canon({"version": version, **payload}).encode()
        return hmac.new(self._key, dom + body, hashlib.sha256).hexdigest()

    def _render(self, payload: dict[str, Any], *, sig: str | None = None) -> str:
        digest = sig or self._sign(self._version, payload)
        return _canon({"version": self._version, **payload, "hmac_sha256": digest})

    def _fail(self, msg: str) -> None:
        self._cache_sig = None
        self._cache_payload = None
        raise TamperError(msg) from None

    def load(self) -> dict[str, Any] | None:
        try:
            st = os.stat(self.path)
        except FileNotFoundError:
            self._cache_sig = None
            self._cache_payload = None
            self._cache_hmac = ""
            if self._seen_file:
                raise TamperError(f"{self._label} file deleted") from None
            return None
        except OSError as e:
            raise TamperError(f"unreadable {self._label} file: {type(e).__name__}") from None

        sig = _stat_sig(st)
        if sig == self._cache_sig and self._cache_payload is not None:
            return self._cache_payload

        try:
            raw = self.path.read_text(encoding="utf-8")
            doc = json.loads(raw)
        except (OSError, UnicodeDecodeError, ValueError) as e:
            self._fail(f"unreadable {self._label} file: {type(e).__name__}")

        if (
            not isinstance(doc, dict)
            or type(doc.get("version")) is not int
            or doc["version"] != self._version
            or not isinstance(doc.get("hmac_sha256"), str)
        ):
            self._fail(f"invalid {self._label} envelope")

        mac = doc["hmac_sha256"]
        payload = _strip_env(doc)
        expected = self._sign(self._version, payload)
        legacy = self._sign(self._version, payload, self._legacy_domain) if self._legacy_domain is not None else ""

        matched: str | None = None
        if hmac.compare_digest(mac, expected):
            matched = expected
        elif legacy and hmac.compare_digest(mac, legacy):
            matched = legacy

        if matched is None:
            self._fail(f"bad {self._label} signature")
        if raw != self._render(payload, sig=matched):
            self._fail(f"non-canonical {self._label} file")

        self._seen_file = True
        self._cache_sig = sig
        self._cache_payload = payload
        self._cache_hmac = matched
        return payload

    def save(self, payload: dict[str, Any]) -> str:
        mac = self._sign(self._version, payload)
        rendered = self._render(payload, sig=mac)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        _write_atomic(self.path, rendered)
        self._seen_file = True
        self._cache_sig = _stat_sig(os.stat(self.path))
        self._cache_hmac = mac
        self._cache_payload = _strip_env(json.loads(rendered))
        return mac

    def current_hmac(self) -> str:
        if self.load() is None:
            return ""
        return self._cache_hmac

    def verify(self) -> bool:
        return _ok(self.load)


class LawStore:
    """laws.json: canonical signed append-only list of Rules (legacy un-domained HMAC read-compatible)."""

    def __init__(self, path: Path, hmac_key: bytes):
        self._doc = SignedDocument(path, hmac_key, _LAWS_DOMAIN, version=1, legacy_domain=b"", label="law")
        self.path = self._doc.path
        self._lock = threading.Lock()
        self._rules_cache: tuple[str, list[Rule]] | None = None

    def load(self) -> list[Rule]:
        payload = self._doc.load()
        if payload is None:
            self._rules_cache = None
            return []
        if set(payload) != {"rules"} or not isinstance(payload["rules"], list):
            raise TamperError("invalid law file structure")
        mac = self._doc._cache_hmac
        if self._rules_cache is not None and self._rules_cache[0] == mac:
            return list(self._rules_cache[1])
        try:
            rules = _RULES.validate_python(payload["rules"])
        except ValidationError as e:
            raise TamperError(f"invalid law file: {type(e).__name__}") from None
        self._rules_cache = (mac, list(rules))
        return list(rules)

    def append(self, new_rules: list[Rule]) -> list[Rule]:
        with self._lock:
            existing = self.load()
            used = {r.id for r in existing}
            added: list[Rule] = []
            for r in new_rules:
                if r.id == "auto":
                    n = next(
                        i
                        for i in range(len(used) + 1, len(used) + len(new_rules) + 2)
                        if f"L-{i:03d}" not in used
                    )
                    r = r.model_copy(update={"id": f"L-{n:03d}"})
                if r.id in used:
                    raise ValueError(f"duplicate law id {r.id}")
                used.add(r.id)
                added.append(r)
            merged = existing + added
            mac = self._doc.save({"rules": _RULES.dump_python(merged, mode="json")})
            self._rules_cache = (mac, merged)
            return added

    def _sign(self, version: int, rules: list[dict]) -> str:
        return self._doc._sign(version, {"rules": rules})

    def _sign_legacy(self, version: int, rules: list[dict]) -> str:
        return self._doc._sign(version, {"rules": rules}, b"")

    def _render(self, rules: list, *, sig: str | None = None) -> str:
        return self._doc._render({"rules": _RULES.dump_python(rules, mode="json")}, sig=sig)

    def current_hmac(self) -> str:
        return self._doc.current_hmac()

    def verify(self) -> bool:
        return _ok(self.load)


class RuntimeStateStore:
    """Unified runtime_state.json: budgets, spent_warrants, window, tokens, taint, vault_meta, sessions, provenance."""

    def __init__(self, path: Path, hmac_key: bytes):
        self._doc = SignedDocument(path, hmac_key, _RUNTIME_DOMAIN, version=2, label="runtime state")
        self.path = self._doc.path

    @property
    def hmac_key(self) -> bytes:
        return self._doc._key

    def _check(self, state: dict[str, Any]) -> dict[str, dict[str, Any]]:
        if set(state) != _RUNTIME_KEYS or not all(isinstance(v, dict) for v in state.values()):
            raise TamperError("invalid runtime state structure")
        return state

    def read(self) -> dict[str, dict[str, Any]]:
        payload = self._doc.load()
        if payload is None:
            return {k: {} for k in sorted(_RUNTIME_KEYS)}
        return self._check(payload)

    def load(self) -> dict[str, dict[str, Any]]:
        return copy.deepcopy(self.read())

    def save(self, state: dict[str, dict[str, Any]]) -> str:
        return self._doc.save(self._check(state))

    def current_hmac(self) -> str:
        return self._doc.current_hmac()

    def verify(self) -> bool:
        return _ok(self.read)


class WitnessHead:
    """Out-of-directory HMAC-signed monotonic audit head {version: 1, seq, tail_hash, state_root, hmac_sha256}."""

    def __init__(self, path: Path, hmac_key: bytes):
        self._doc = SignedDocument(path, hmac_key, _WITNESS_DOMAIN, version=1, label="witness")
        self.path = self._doc.path

    def load(self) -> dict[str, Any] | None:
        p = self._doc.load()
        if p is not None:
            bad = (
                set(p) != {"seq", "tail_hash", "state_root"}
                or type(p["seq"]) is not int
                or p["seq"] < 0
                or not _is_hex64(p["tail_hash"])
                or not _is_hex64(p["state_root"])
            )
            if bad:
                raise TamperError("invalid witness head")
        return p

    def advance(self, seq: int, tail_hash: str, state_root: str) -> None:
        cur = self.load()
        if cur is not None and seq < cur["seq"]:
            raise TamperError("witness rollback refused")
        self._doc.save({"seq": int(seq), "tail_hash": tail_hash, "state_root": state_root})


def _entry_hash(prev_hash: str, body: dict) -> str:
    return hashlib.sha256((prev_hash + _canon(body)).encode()).hexdigest()


def _entry_hmac(audit_key: bytes, entry_hash: str) -> str:
    return hmac.new(audit_key, b"audit-entry:v1:" + entry_hash.encode("ascii"), hashlib.sha256).hexdigest()


def _entry_body(entry: AuditEntry) -> dict[str, Any]:
    return entry.model_dump(mode="json", exclude={"entry_hash", "entry_hmac"}, exclude_none=True)


class AuditLog:
    """audit.jsonl: one AuditEntry per line, hash-chained and optionally HMAC-authenticated."""

    def __init__(self, path: Path, hmac_key: bytes = b""):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._key = hmac.new(hmac_key, b"audit-chain:v1", hashlib.sha256).digest() if hmac_key else b""
        self._reset_empty()

    def _reset_empty(self) -> None:
        self._cache_sig: _StatSig | None = None
        self._cache_valid = True
        self._cache_seq = 0
        self._cache_tail_hash = GENESIS
        self._cache_hashes: list[str] = []
        self._cache_compromised: set[str] = set()
        self._cache_law_anchor: tuple[int, str] | None = None
        self._cache_registry_anchor: tuple[int, str] | None = None
        self._cache_state_root: str | None = None

    def _bad(self, sig: _StatSig | None = None) -> bool:
        self._cache_sig = sig
        self._cache_valid = False
        return False

    def _read_lines(self) -> list[AuditEntry]:
        raw = self.path.read_text(encoding="utf-8")
        return [AuditEntry.model_validate_json(line) for line in raw.split("\n") if line]

    def _refresh_unlocked(self) -> bool:
        try:
            st = os.stat(self.path)
        except FileNotFoundError:
            self._reset_empty()
            return True
        except OSError:
            return self._bad()

        sig = _stat_sig(st)
        if sig == self._cache_sig:
            return self._cache_valid

        try:
            entries = self._read_lines()
        except (OSError, UnicodeDecodeError, ValidationError):
            return self._bad(sig)

        self._reset_empty()
        prev = GENESIS
        for seq, e in enumerate(entries, 1):
            bad_mac = bool(
                self._key
                and (not e.entry_hmac or not hmac.compare_digest(e.entry_hmac, _entry_hmac(self._key, e.entry_hash)))
            )
            if e.seq != seq or e.prev_hash != prev or e.entry_hash != _entry_hash(prev, _entry_body(e)) or bad_mac:
                return self._bad(sig)
            prev = e.entry_hash
            self._apply_entry_unlocked(e)

        self._cache_sig = sig
        self._cache_valid = True
        self._cache_seq = len(entries)
        self._cache_tail_hash = prev
        return True

    def _apply_entry_unlocked(self, e: AuditEntry) -> None:
        self._cache_hashes.append(e.entry_hash)
        if e.outcome == "law_change":
            self._cache_law_anchor = (e.laws_count, e.laws_hmac)
        if e.registry_count is not None and e.registry_hmac is not None:
            self._cache_registry_anchor = (e.registry_count, e.registry_hmac)
        if e.state_root is not None:
            self._cache_state_root = e.state_root
        if e.outcome == "honeytoken_tripped" and e.session_id not in ("__admin__", "<redacted_session>"):
            self._cache_compromised.add(e.session_id)
        elif e.outcome in ("admin_session_reset", "admin_session_token"):
            self._cache_compromised.discard(e.session_id)

    def _verified(self, attr: str) -> Any:
        with self._lock:
            if not self._refresh_unlocked():
                raise TamperError("audit chain broken")
            val = getattr(self, attr)
            return frozenset(val) if attr == "_cache_compromised" else val

    def entries(self) -> list[AuditEntry]:
        if not self.path.exists():
            return []
        try:
            return self._read_lines()
        except (OSError, UnicodeDecodeError, ValidationError) as e:
            raise TamperError(f"unreadable audit log: {type(e).__name__}") from None

    def verify_chain(self) -> bool:
        with self._lock:
            return self._refresh_unlocked()

    def seq(self) -> int:
        return int(self._verified("_cache_seq"))

    def tail_hash(self) -> str:
        return str(self._verified("_cache_tail_hash"))

    def latest_law_anchor(self) -> tuple[int, str] | None:
        return self._verified("_cache_law_anchor")

    def latest_registry_anchor(self) -> tuple[int, str] | None:
        return self._verified("_cache_registry_anchor")

    def latest_state_root(self) -> str | None:
        return self._verified("_cache_state_root")

    def compromised_sessions(self) -> frozenset[str]:
        return self._verified("_cache_compromised")

    def entry_hash_at(self, seq: int) -> str | None:
        if seq <= 0:
            return GENESIS if seq == 0 else None
        hashes = self._verified("_cache_hashes")
        return hashes[seq - 1] if seq <= len(hashes) else None

    def _event(
        self,
        outcome: str,
        tool: str,
        sid: str,
        reason: str,
        ts: str,
        root: str | None = None,
        **kw: Any,
    ) -> AuditEntry:
        return self._write(
            dict(ts=ts, tool=tool, session_id=sid, outcome=outcome, reason=reason, state_root=root, **kw)
        )

    def append_law_anchor(self, cnt: int, mac: str, reason: str, ts: str, *, state_root: str | None = None):
        return self._event(
            "law_change",
            "__admin__",
            "__admin__",
            reason,
            ts,
            state_root,
            laws_count=cnt,
            laws_hmac=mac,
        )

    def append_tool_event(
        self,
        outcome: str,
        tool: str,
        reason: str,
        ts: str,
        registry_count: int | None = None,
        registry_hmac: str | None = None,
        *,
        state_root: str | None = None,
    ) -> AuditEntry:
        return self._event(
            outcome,
            tool,
            "__admin__",
            reason,
            ts,
            state_root,
            registry_count=registry_count,
            registry_hmac=registry_hmac,
        )

    def append_admin_event(
        self,
        outcome: str,
        sid: str,
        reason: str,
        ts: str,
        *,
        tool: str = "__admin__",
        warrant_id: str | None = None,
        call_hash: str | None = None,
        state_root: str | None = None,
    ) -> AuditEntry:
        return self._event(
            outcome,
            tool,
            sid,
            reason,
            ts,
            state_root,
            warrant_id=warrant_id,
            call_hash=call_hash,
        )

    def append(
        self,
        d: Decision,
        outcome_override: str | None = None,
        call_hash: str | None = None,
        warrant_id: str | None = None,
        *,
        state_root: str | None = None,
    ) -> AuditEntry:
        ents = sorted({f.entity for x in d.matched for f in x.findings})
        return self._event(
            outcome_override or d.outcome,
            d.tool,
            d.session_id,
            d.reason,
            d.evaluated_at,
            state_root,
            call_hash=call_hash,
            warrant_id=warrant_id,
            matched_law_ids=[x.law_id for x in d.matched],
            matched_nl=[x.nl for x in d.matched],
            detected_entities=ents,
        )

    def _write(self, fields: dict) -> AuditEntry:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            if fcntl is not None:
                fcntl.flock(f, fcntl.LOCK_EX)
            st_before = os.fstat(f.fileno())
            if st_before.st_size == 0:
                self._reset_empty()
                seq = 1
                prev = GENESIS
            elif _stat_sig(st_before) == self._cache_sig and self._cache_valid:
                seq = self._cache_seq + 1
                prev = self._cache_tail_hash
            else:
                entries = self.entries()
                seq = len(entries) + 1
                prev = entries[-1].entry_hash if entries else GENESIS
                self._cache_sig = None

            entry = AuditEntry(**fields, seq=seq, prev_hash=prev, entry_hash="0" * 64)
            eh = _entry_hash(prev, _entry_body(entry))
            updates: dict[str, str] = {"entry_hash": eh}
            if self._key:
                updates["entry_hmac"] = _entry_hmac(self._key, eh)
            entry = entry.model_copy(update=updates)

            serialized = json.dumps(
                entry.model_dump(mode="json", exclude_none=True),
                ensure_ascii=True,
                separators=(",", ":"),
            )
            f.write(serialized + "\n")
            f.flush()
            os.fsync(f.fileno())

            if self._cache_valid and (st_before.st_size == 0 or self._cache_sig is not None):
                self._cache_sig = _stat_sig(os.fstat(f.fileno()))
                self._cache_seq = seq
                self._cache_tail_hash = eh
                self._apply_entry_unlocked(entry)
            return entry


class _TxLock:
    """Reentrant RLock + per-directory fcntl.flock for multi-process state commits."""

    def __init__(self, lock_path: Path):
        self._path = lock_path
        self._rlock = threading.RLock()
        self._local = threading.local()

    def __enter__(self) -> None:
        self._rlock.acquire()
        depth = getattr(self._local, "depth", 0)
        if depth == 0:
            fh = None
            if fcntl is not None and self._path.parent.exists():
                try:
                    fh = open(self._path, "a+", encoding="utf-8")
                    fcntl.flock(fh, fcntl.LOCK_EX)
                except OSError:
                    if fh is not None:
                        fh.close()
                    fh = None
            self._local.fh = fh
        self._local.depth = depth + 1

    def __exit__(self, *_: object) -> None:
        depth = getattr(self._local, "depth", 1) - 1
        self._local.depth = depth
        fh = getattr(self._local, "fh", None)
        if depth == 0 and fh is not None:
            self._local.fh = None
            try:
                fcntl.flock(fh, fcntl.LOCK_UN)
            finally:
                fh.close()
        self._rlock.release()


@dataclass(frozen=True)
class StateReport:
    laws_count: int
    laws_valid: bool
    audit_valid: bool
    state_valid: bool
    witness_configured: bool
    witness_valid: bool
    error: str | None = None

    @property
    def all_valid(self) -> bool:
        return bool(self.laws_valid and self.audit_valid and self.state_valid and self.witness_valid)


def _compute_root(hmac_key: bytes, laws: str, registry: str, honeytokens: str, runtime: str) -> str:
    body = dict(laws=laws, registry=registry, honeytokens=honeytokens, runtime=runtime)
    return hmac.new(hmac_key, _ROOT_DOMAIN + _canon(body).encode("utf-8"), hashlib.sha256).hexdigest()


class StateManager:
    """Owns all 4 persistent stores, AuditLog, optional WitnessHead, and single-root verification."""

    def __init__(
        self,
        state_dir: Path,
        hmac_key: bytes,
        *,
        honeytokens: Any = None,
        witness_path: str | Path | None = None,
    ):
        from enforcer.honeytokens import HoneytokenRegistry
        from enforcer.registry import ToolRegistry

        if not hmac_key:
            raise ValueError("empty HMAC key")
        d = Path(state_dir)
        self.state_dir = d
        self.hmac_key = hmac_key
        self.tx_lock = _TxLock(d / ".state.lock")
        self.laws = LawStore(self.state_dir / "laws.json", hmac_key)
        self.registry = ToolRegistry(self.state_dir / "registry.json", hmac_key)
        self.runtime = RuntimeStateStore(self.state_dir / "runtime_state.json", hmac_key)
        self.audit = AuditLog(self.state_dir / "audit.jsonl", hmac_key=hmac_key)
        wp = str(witness_path or "").strip()
        self.witness = WitnessHead(Path(wp), hmac_key) if wp else None
        ht_path = self.state_dir / "honeytokens.json"
        if honeytokens is not None:
            self._ht_deleted = False
            self.honeytokens = honeytokens
        else:
            audit_has_root = self.audit.verify_chain() and self.audit.latest_state_root() is not None
            try:
                witness_doc = self.witness.load() if self.witness is not None else None
                witness_has_seq = witness_doc is not None and witness_doc["seq"] > 0
            except TamperError:
                witness_has_seq = True
            self._ht_deleted = not ht_path.exists() and (audit_has_root or witness_has_seq)
            if self._ht_deleted:
                self.honeytokens = HoneytokenRegistry()
            else:
                self.honeytokens = HoneytokenRegistry(path=ht_path, hmac_key=hmac_key)

    @property
    def honeytokens_deleted(self) -> bool:
        return self._ht_deleted

    def _ht_hmac(self) -> str:
        if self._ht_deleted:
            raise TamperError("honeytokens file deleted")
        return self.honeytokens.current_hmac()

    def state_root(self) -> str:
        return _compute_root(
            self.hmac_key,
            self.laws.current_hmac(),
            self.registry.current_hmac(),
            self._ht_hmac(),
            self.runtime.current_hmac(),
        )

    def record_audit(self, writer: Callable[[str | None], AuditEntry], *, advance_root: bool = True) -> AuditEntry:
        with self.tx_lock:
            root = self.state_root() if advance_root else None
            entry = writer(root)
            if self.witness is not None:
                if advance_root and root is not None:
                    self.witness.advance(entry.seq, entry.entry_hash, root)
                elif not advance_root and self.audit.verify_chain():
                    w = self.witness.load()
                    frozen_root = w["state_root"] if w is not None else self.audit.latest_state_root()
                    if frozen_root is not None:
                        self.witness.advance(entry.seq, entry.entry_hash, frozen_root)
            return entry

    def _check_anchored(self, store, anchor: tuple[int, str] | None, label: str) -> tuple[int, str | None, str | None]:
        try:
            count = len(store.load())
            mac = store.current_hmac()
            if anchor is not None and anchor != (count, mac):
                return count, None, f"{label} rollback or deletion detected"
            return count, mac, None
        except TamperError as e:
            return 0, None, str(e)

    def _verify_witness(
        self,
        audit_valid: bool,
        root_anchor: str | None,
        live_root: str | None,
    ) -> tuple[bool, bool, str | None]:
        try:
            w = self.witness.load()
            if w is None:
                if audit_valid and root_anchor is not None:
                    return False, True, "audit_wiped: witness head missing"
                return True, True, None
            if not audit_valid:
                return False, True, None
            aseq = self.audit.seq()
            if aseq < w["seq"]:
                return False, True, "audit_wiped: audit log behind witness head"
            if w["seq"] > 0 and self.audit.entry_hash_at(w["seq"]) != w["tail_hash"]:
                return False, True, "audit_wiped: witness tail hash mismatch"
            if aseq == w["seq"] and live_root is not None and live_root != w["state_root"]:
                return False, False, "witness state root mismatch"
            return True, True, None
        except TamperError as e:
            return False, True, str(e)

    def verify_all(self, *, raise_on_error: bool = False) -> StateReport:
        with self.tx_lock:
            av = self.audit.verify_chain()
            err: str | None = None if av else "audit chain broken"
            law_a = self.audit.latest_law_anchor() if av else None
            reg_a = self.audit.latest_registry_anchor() if av else None
            root_a = self.audit.latest_state_root() if av else None

            laws_cnt, laws_mac, l_err = self._check_anchored(self.laws, law_a, "laws")
            laws_ok = l_err is None
            err = err or l_err

            _, reg_mac, r_err = self._check_anchored(self.registry, reg_a, "registry")
            st_ok = r_err is None
            err = err or r_err

            ht_mac: str | None = None
            try:
                ht_mac = self._ht_hmac()
            except TamperError as e:
                st_ok = False
                err = err or str(e)

            rt_mac: str | None = None
            try:
                self.runtime.read()
                rt_mac = self.runtime.current_hmac()
            except TamperError as e:
                st_ok = False
                err = err or str(e)

            live: str | None = None
            if laws_mac is not None and reg_mac is not None and ht_mac is not None and rt_mac is not None:
                live = _compute_root(
                    self.hmac_key,
                    laws=laws_mac,
                    registry=reg_mac,
                    honeytokens=ht_mac,
                    runtime=rt_mac,
                )
            if live is not None and root_a is not None and live != root_a:
                st_ok = False
                err = err or "runtime state root mismatch"

            wv = True
            if self.witness is not None:
                wv, w_st, w_err = self._verify_witness(av, root_a, live)
                st_ok = st_ok and w_st
                if w_err and w_err.startswith("audit_wiped:"):
                    err = w_err
                else:
                    err = err or w_err

        rep = StateReport(laws_cnt, laws_ok, av and wv, st_ok, self.witness is not None, wv, err)
        if raise_on_error and not rep.all_valid:
            raise TamperError(rep.error or "state verification failed")
        return rep
