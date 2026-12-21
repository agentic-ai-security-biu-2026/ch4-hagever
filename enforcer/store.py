"""One signed, append-only event log is the only persistent state. Everything else is a fold over it.

Each line of `events.jsonl` is `<hmac(previous mac + body)> <json body>`. The body is a readable, masked audit
entry. When the event changes state, it also carries a sealed `patch`, so a decision and its effect are one
atomic append. A witness file remembers the sequence and the head, so a shorter but valid log is detected too.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import json
import os
import secrets
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter

from enforcer.types import AuditEntry
from parser.schema import Rule

try:
    import fcntl
except ImportError:  # Windows: one process per state folder
    fcntl = None  # type: ignore[assignment]

GENESIS = "0" * 64
LOG_NAME = "events.jsonl"
LEGACY_FILES = ("laws.json", "registry.json", "honeytokens.json", "runtime_state.json", "audit.jsonl")
_RULES = TypeAdapter(list[Rule])
_MISSING = object()


class TamperError(RuntimeError):
    """The event log or its witness is not what this enforcer wrote."""


class LegacyStateError(RuntimeError):
    """The state folder was written by a release that kept several signed files."""


def _canon(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _place(node: dict, path: tuple[str, ...], value: Any) -> tuple[dict, str, Any]:
    """Set the value at `path`, or remove it when the value is None. Return what is needed to undo it."""
    key, rest = path[0], path[1:]
    if rest and key in node:
        return _place(node[key], rest, value)
    undo = (node, key, node.get(key, _MISSING))
    if value is None:
        node.pop(key, None)
        return undo
    for step in reversed(rest):
        value = {step: value}
    node[key] = value
    return undo


def _signature(path: Path) -> tuple[int, ...] | None:
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _sync_folder(folder: Path) -> None:
    """Make a rename or a new file survive power loss, where the platform supports it."""
    with suppress(OSError):
        fd = os.open(folder, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


@contextmanager
def _file_lock(path: Path) -> Iterator[None]:
    """Keep other processes out of this state folder. Closing the file releases the lock."""
    with open(path, "a", encoding="utf-8") as handle:
        if fcntl is not None:
            fcntl.flock(handle, fcntl.LOCK_EX)
        yield


class State:
    """Current state as a tree of JSON values, in memory only. Values are replaced, never changed in place."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self._tree: dict[str, Any] = {}

    def get(self, *path: str) -> Any:
        """Return the value at `path`, or None."""
        with self.lock:
            node: Any = self._tree
            for step in path:
                if step not in node:
                    return None
                node = node[step]
            return node

    def section(self, *path: str) -> dict[str, Any]:
        """Return a copy of the mapping at `path`, which is safe to iterate while other threads write."""
        with self.lock:
            return dict(self.get(*path) or {})

    def put(self, path: tuple[str, ...], value: Any) -> None:
        with self.lock:
            _place(self._tree, path, value)


class Parsed:
    """Typed view of one state section, rebuilt only after the section changed."""

    def __init__(self, state: State, section: str, build: Callable[[dict[str, Any]], Any]):
        self._state, self._section, self._build = state, section, build
        self._raw: dict[str, Any] | None = None
        self._value: Any = None

    def load(self) -> Any:
        with self._state.lock:
            raw = self._state.section(self._section)
            if raw != self._raw:
                self._value, self._raw = self._build(raw), raw
            return self._value


class EventLog(State):
    """State that survives restarts. Every change is staged by `put` and becomes real in `append`."""

    def __init__(self, state_dir: str | Path, hmac_key: bytes, witness_path: str | Path | None = None):
        super().__init__()
        if not hmac_key:
            raise ValueError("empty HMAC key")
        self.folder = Path(state_dir)
        old = [name for name in LEGACY_FILES if (self.folder / name).exists()]
        if old:
            raise LegacyStateError(
                f"{self.folder} holds state from an older release ({', '.join(old)}). It is not converted. "
                "Move the folder away, start with an empty one, and enact the laws again."
            )
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path = self.folder / LOG_NAME
        self.has_external_witness = witness_path is not None
        self.witness_path = Path(witness_path) if witness_path is not None else self.folder / "witness.json"
        self._key, self._witness_key, self._seal_key = (
            hmac.new(hmac_key, label, hashlib.sha256).digest() for label in (b"events:v1", b"witness:v1", b"seal:v1")
        )
        self._held = False
        self._undo: list[tuple[dict, str, Any]] = []
        self._patch: list[list[Any]] = []
        self.seq, self.head, self._previous_head = 0, GENESIS, GENESIS
        self._size, self._digest = 0, hashlib.sha256()
        self._witnessed = 0
        self._seen: tuple[Any, Any] | None = None
        self._fault: str | None = None
        self.fault()  # load now; if the state cannot be trusted, every transaction reports it

    # Transactions

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Lock out other threads and processes, read their events, and undo staged changes on any error."""
        with self.lock:
            if self._held:
                with self._undo_on_error():
                    yield
                return
            with _file_lock(self.folder / ".lock"):
                self._held = True
                try:
                    self._refresh()
                    with self._undo_on_error():
                        yield
                        if self._patch:
                            raise RuntimeError("state changed without an audit event")
                finally:
                    self._held = False

    @contextmanager
    def _undo_on_error(self) -> Iterator[None]:
        try:
            yield
        except BaseException:
            self._roll_back()
            raise

    def _roll_back(self) -> None:
        for node, key, old in reversed(self._undo):
            if old is _MISSING:
                node.pop(key, None)
            else:
                node[key] = old
        self._undo.clear()
        self._patch.clear()

    def put(self, path: tuple[str, ...], value: Any) -> None:
        """Stage one change. The next `append` in this transaction makes it durable."""
        if not self._held:
            raise RuntimeError("state can change only inside a transaction")
        self._undo.append(_place(self._tree, path, value))
        self._patch.append([*path, value])

    # Reading

    def _refresh(self) -> None:
        """Accept what is on disk only if it is what was read before, plus new events with a valid signature."""
        seen = (_signature(self.path), _signature(self.witness_path))
        if seen == self._seen:
            if self._fault is not None:
                raise TamperError(self._fault)
            return
        self._fault = None
        try:
            self._read_new_events()
        except (TamperError, OSError) as exc:
            self._fault = str(exc) if isinstance(exc, TamperError) else f"state is unreadable: {type(exc).__name__}"
            raise TamperError(self._fault) from None
        finally:
            self._seen = seen

    def _read_new_events(self) -> None:
        raw = self.path.read_bytes() if self.path.exists() else b""
        if hashlib.sha256(raw[:self._size]).digest() != self._digest.digest():
            raise TamperError("events that were already read have changed")
        seq, head, previous = self.seq, self.head, self._previous_head
        fresh = raw[self._size:raw.rfind(b"\n") + 1]  # a torn last line was never acknowledged
        patch: list[list[Any]] = []
        for line in fresh.split(b"\n")[:-1]:
            mac, _, body = line.partition(b" ")
            if not hmac.compare_digest(mac, self._mac(head, body).encode()):
                raise TamperError(f"event {seq + 1} does not match its signature")
            seq, head, previous = seq + 1, mac.decode(), head
            patch += self._unseal(json.loads(body).get("patch"))
        self._check_witness(seq, head, previous)
        for *path, value in patch:
            _place(self._tree, tuple(path), value)
        self.seq, self.head, self._previous_head = seq, head, previous
        self._size += len(fresh)
        self._digest.update(fresh)

    def _check_witness(self, seq: int, head: str, previous: str) -> None:
        """The witness must name the last event, or the one before it if the writer crashed in between."""
        if not self.witness_path.exists():
            if seq or self._witnessed:
                raise TamperError("the witness is missing")
            return
        try:
            witness = json.loads(self.witness_path.read_bytes())
            known, known_head, mac = int(witness["seq"]), str(witness["head"]), str(witness["mac"])
        except (ValueError, KeyError, TypeError):
            raise TamperError("the witness is unreadable") from None
        if not hmac.compare_digest(mac.encode(), self._witness_mac(known, known_head).encode()):
            raise TamperError("the witness is forged")
        if known < self._witnessed or (known, known_head) not in ((seq, head), (seq - 1, previous)):
            raise TamperError("the log and the witness disagree: events were removed or rolled back")
        self._witnessed = known

    def fault(self) -> str | None:
        """Return why the state cannot be trusted, or None when it is valid."""
        try:
            with self.transaction():
                return None
        except (TamperError, OSError) as exc:
            return str(exc)

    def entries(self) -> list[AuditEntry]:
        """Return the whole audit trail, without the sealed state changes."""
        with self.transaction():
            raw = self.path.read_bytes()[:self._size] if self._size else b""
        out: list[AuditEntry] = []
        head = GENESIS
        for seq, line in enumerate(raw.split(b"\n")[:-1], 1):
            mac, _, body = line.partition(b" ")
            event = json.loads(body)
            event.pop("patch", None)
            out.append(AuditEntry(**event, seq=seq, prev_hash=head, entry_hash=mac.decode()))
            head = mac.decode()
        return out

    # Writing

    def append(self, **fields: Any) -> AuditEntry:
        """Write one audit event together with every staged change, or nothing at all."""
        with self.transaction():
            self._refresh()
            entry = AuditEntry(**fields, seq=self.seq + 1, prev_hash=self.head, entry_hash=GENESIS)
            event = entry.model_dump(
                mode="json", exclude={"seq", "prev_hash", "entry_hash"}, exclude_defaults=True,
            )
            if self._patch:
                event["patch"] = self._seal(self._patch)
            body = _canon(event).encode()
            mac = self._mac(self.head, body)
            line = f"{mac} ".encode() + body + b"\n"
            try:
                if self.seq == 0:
                    self._write_witness(0, GENESIS)
                self._write_line(line)
                self._write_witness(entry.seq, mac)
            except BaseException:
                self._seen = None
                with suppress(OSError):
                    os.truncate(self.path, self._size)
                raise
            self._undo.clear()
            self._patch.clear()
            self.seq, self.head, self._previous_head, self._witnessed = entry.seq, mac, self.head, entry.seq
            self._size += len(line)
            self._digest.update(line)
            self._seen = (_signature(self.path), _signature(self.witness_path))
            return entry.model_copy(update={"entry_hash": mac})

    def _write_line(self, line: bytes) -> None:
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with open(fd, "ab", buffering=0) as handle:
            if os.fstat(fd).st_size > self._size:  # the torn last line of a crashed writer
                handle.truncate(self._size)
            if handle.write(line) != len(line):
                raise OSError("short write to the event log")
            os.fsync(fd)
        if self._size == 0:
            _sync_folder(self.folder)

    def _write_witness(self, seq: int, head: str) -> None:
        folder = self.witness_path.parent
        folder.mkdir(parents=True, exist_ok=True)
        body = _canon({"seq": seq, "head": head, "mac": self._witness_mac(seq, head)})
        temporary = self.witness_path.with_name(f".{self.witness_path.name}.tmp")
        try:
            with open(temporary, "w", encoding="utf-8") as handle:
                handle.write(body)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.witness_path)
        except BaseException:
            with suppress(OSError):
                temporary.unlink()
            raise
        _sync_folder(folder)

    # Keys

    def _mac(self, previous: str, body: bytes) -> str:
        return hmac.new(self._key, previous.encode() + body, hashlib.sha256).hexdigest()

    def _witness_mac(self, seq: int, head: str) -> str:
        return hmac.new(self._witness_key, f"{seq}:{head}".encode(), hashlib.sha256).hexdigest()

    def _mask(self, nonce: bytes, data: bytes) -> bytes:
        """Add or remove a SHAKE-256 key stream. The line signature protects the result against changes."""
        stream = hashlib.shake_256(self._seal_key + nonce).digest(len(data))
        return (int.from_bytes(data) ^ int.from_bytes(stream)).to_bytes(len(data))

    def _seal(self, patch: list[list[Any]]) -> str:
        """Encrypt state changes: they can hold canary values, split-message fragments and secrets in law text."""
        nonce = secrets.token_bytes(16)
        return base64.b64encode(nonce + self._mask(nonce, _canon(patch).encode())).decode()

    def _unseal(self, sealed: str | None) -> list[list[Any]]:
        if sealed is None:
            return []
        raw = base64.b64decode(sealed)
        return json.loads(self._mask(raw[:16], raw[16:]))


class Laws:
    """The enacted laws, in the order in which they were signed."""

    def __init__(self, state: State):
        self._state = state
        self._view = Parsed(state, "laws", self._parse)

    @staticmethod
    def _parse(raw: dict[str, Any]) -> list[Rule]:
        return _RULES.validate_python(list(raw.values()))

    def load(self) -> list[Rule]:
        """Return the shared list of active laws. Callers must not change it."""
        return self._view.load()

    def append(self, new_rules: list[Rule]) -> list[Rule]:
        """Stage new laws. A rule without an ID gets the next free one."""
        used = set(self._state.section("laws"))
        added: list[Rule] = []
        for rule in new_rules:
            if rule.id == "auto":
                number = len(used) + 1
                while f"L-{number:03d}" in used:
                    number += 1
                rule = rule.model_copy(update={"id": f"L-{number:03d}"})
            if rule.id in used:
                raise ValueError(f"duplicate law id {rule.id}")
            used.add(rule.id)
            added.append(rule)
        for rule in added:
            self._state.put(("laws", rule.id), rule.model_dump(mode="json"))
        return added


def open_existing(state_dir: str | Path, hmac_key: str, witness_path: str | Path | None = None) -> EventLog:
    """Open a state folder for offline inspection. Raise instead of creating an empty one."""
    if not hmac_key:
        raise ValueError("ENFORCER_HMAC_KEY is not set: the event log cannot be verified without it")
    folder = Path(state_dir)
    if not folder.is_dir():
        raise FileNotFoundError(f"no state folder at {folder}")
    log = EventLog(folder, hmac_key.encode(), witness_path)
    fault = log.fault()
    if fault is not None:
        raise TamperError(fault)
    return log


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m enforcer.store", description="Check a state folder offline.")
    parser.add_argument("action", choices=["verify"])
    parser.add_argument("state_dir", help="folder that holds events.jsonl")
    parser.add_argument("--witness", default=os.environ.get("ENFORCER_WITNESS_PATH") or None)
    args = parser.parse_args(argv)
    try:
        log = open_existing(args.state_dir, os.environ.get("ENFORCER_HMAC_KEY", ""), args.witness)
    except (TamperError, LegacyStateError, ValueError, OSError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr)
        return 1
    print(json.dumps({
        "ok": True, "events": log.seq, "head": log.head, "laws": len(Laws(log).load()),
        "external_witness": log.has_external_witness,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
