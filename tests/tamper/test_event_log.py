"""The event log is the state: every change to its files is noticed, and no acknowledged event is lost."""
import json
import multiprocessing
import os
import threading

import pytest

from enforcer import store
from enforcer.store import EventLog, LegacyStateError, TamperError

KEY = b"event-log-test-key"
EVENT = {"ts": "2026-12-15T12:00:00+00:00", "tool": "t", "session_id": "s", "outcome": "allow", "reason": "ok"}


def open_log(folder):
    return EventLog(folder / "state", KEY, folder / "witness" / "head.json")


def spend(log, amount=1):
    with log.transaction():
        log.put(("spent", "s"), (log.get("spent", "s") or 0) + amount)
        log.append(**EVENT)


@pytest.fixture
def seeded(tmp_path):
    log = open_log(tmp_path)
    for _ in range(4):
        spend(log)
    return tmp_path, log


def _files(folder):
    return folder / "state" / "events.jsonl", folder / "witness" / "head.json"


def _rewrite(change):
    def attack(folder):
        path, _ = _files(folder)
        path.write_bytes(b"".join(change(path.read_bytes().splitlines(keepends=True))))
    return attack


def _flip(position):
    def attack(folder):
        path, _ = _files(folder)
        raw = bytearray(path.read_bytes())
        raw[int(len(raw) * position)] ^= 1
        path.write_bytes(bytes(raw))
    return attack


def _witness(change):
    def attack(folder):
        path = _files(folder)[1]
        path.write_text(json.dumps({**json.loads(path.read_text()), **change}))
    return attack


ATTACKS = {
    "flip the first byte": _flip(0),
    "flip a byte in the middle": _flip(0.5),
    "flip the last newline": _flip(0.99999),
    "delete the first line": _rewrite(lambda lines: lines[1:]),
    "delete a middle line": _rewrite(lambda lines: lines[:1] + lines[2:]),
    "delete the last line": _rewrite(lambda lines: lines[:-1]),
    "delete every line": _rewrite(lambda lines: []),
    "cut the last line in half": _rewrite(lambda lines: lines[:-1] + [lines[-1][:40]]),
    "swap two lines": _rewrite(lambda lines: [lines[1], lines[0], *lines[2:]]),
    "repeat the last line": _rewrite(lambda lines: lines + lines[-1:]),
    "insert a forged line": _rewrite(lambda lines: lines[:2] + [b"0" * 64 + b" {}\n"] + lines[2:]),
    "append a forged line": _rewrite(lambda lines: lines + [b"0" * 64 + b" {}\n"]),
    "remove the log": lambda folder: _files(folder)[0].unlink(),
    "remove the witness": lambda folder: _files(folder)[1].unlink(),
    "empty the witness": lambda folder: _files(folder)[1].write_text(""),
    "forge the witness sequence": _witness({"seq": 2}),
    "forge the witness head": _witness({"head": "0" * 64}),
}


@pytest.mark.parametrize("restart", [False, True], ids=["live", "after restart"])
@pytest.mark.parametrize("attack", ATTACKS.values(), ids=ATTACKS.keys())
def test_tampering_is_detected_and_blocks_every_change(seeded, attack, restart):
    folder, log = seeded
    attack(folder)
    before = [path.read_bytes() if path.exists() else None for path in _files(folder)]
    if restart:
        log = open_log(folder)
    assert log.fault()
    with pytest.raises(TamperError):
        spend(log)
    assert [path.read_bytes() if path.exists() else None for path in _files(folder)] == before


@pytest.mark.parametrize("restart", [False, True], ids=["live", "after restart"])
def test_rollback_to_an_older_valid_log_is_detected(seeded, restart):
    folder, log = seeded
    path, _ = _files(folder)
    old = path.read_bytes()
    spend(log)
    path.write_bytes(old)
    assert "rolled back" in open_log(folder).fault() if restart else log.fault()


def test_a_witness_that_goes_back_is_detected_while_running(seeded):
    folder, log = seeded
    witness = _files(folder)[1]
    old = witness.read_bytes()
    spend(log)
    witness.write_bytes(old)
    assert log.fault()


def test_a_witness_two_events_behind_is_detected_after_a_restart(seeded):
    folder, log = seeded
    witness = _files(folder)[1]
    old = witness.read_bytes()
    spend(log)
    spend(log)
    witness.write_bytes(old)
    assert open_log(folder).fault()


def test_a_change_of_any_single_byte_is_detected(seeded):
    folder, log = seeded
    path, _ = _files(folder)
    raw = path.read_bytes()
    for position in range(len(raw)):
        path.write_bytes(raw[:position] + bytes([raw[position] ^ 0x20]) + raw[position + 1:])
        assert log.fault() is not None, position
    path.write_bytes(raw)
    assert log.fault() is None


def test_an_unchanged_log_is_not_read_again(seeded, monkeypatch):
    _, log = seeded

    def forbidden(self):
        raise AssertionError(f"read {self}")

    monkeypatch.setattr(store.Path, "read_bytes", forbidden)
    assert log.fault() is None


def test_the_original_bytes_make_the_log_valid_again(seeded):
    folder, log = seeded
    path, _ = _files(folder)
    good = path.read_bytes()
    _flip(0.5)(folder)
    assert log.fault()
    path.write_bytes(good)
    spend(log)
    assert open_log(folder).get("spent", "s") == 5


def test_another_key_cannot_open_the_log(seeded):
    folder, _ = seeded
    assert EventLog(folder / "state", b"other", folder / "witness" / "head.json").fault()


def test_a_torn_last_line_is_dropped_and_the_next_event_repairs_the_file(seeded):
    folder, _ = seeded
    path, _ = _files(folder)
    whole = path.read_bytes()
    path.write_bytes(whole + b'deadbeef {"outcome": "al')
    log = open_log(folder)
    assert log.fault() is None and log.get("spent", "s") == 4
    spend(log)
    assert path.read_bytes().startswith(whole) and b"deadbeef" not in path.read_bytes()
    assert open_log(folder).get("spent", "s") == 5


def test_a_crash_between_log_and_witness_loses_nothing(seeded):
    folder, log = seeded
    witness = _files(folder)[1]
    old = witness.read_bytes()
    spend(log)
    witness.write_bytes(old)
    recovered = open_log(folder)
    assert recovered.fault() is None and recovered.get("spent", "s") == 5
    spend(recovered)
    assert open_log(folder).get("spent", "s") == 6


def test_a_crash_during_the_first_event_leaves_a_usable_folder(tmp_path, monkeypatch):
    log = open_log(tmp_path)
    monkeypatch.setattr(EventLog, "_write_line", _raise)
    with pytest.raises(OSError):
        spend(log)
    monkeypatch.undo()
    recovered = open_log(tmp_path)
    spend(recovered)
    assert recovered.entries()[0].seq == 1


def _raise(*_args, **_kwargs):
    raise OSError(28, "No space left on device")


@pytest.mark.parametrize("broken", ["write", "fsync", "replace"])
def test_a_failed_append_changes_nothing(seeded, monkeypatch, broken):
    folder, log = seeded
    before = [path.read_bytes() for path in _files(folder)]
    if broken == "write":
        def half(self, line):
            with open(self.path, "ab") as handle:
                handle.write(line[:30])
            _raise()
        monkeypatch.setattr(EventLog, "_write_line", half)
    else:
        monkeypatch.setattr(store.os, broken, _raise)
    with pytest.raises(OSError):
        spend(log, 100)
    assert log.get("spent", "s") == 4
    monkeypatch.undo()
    assert [path.read_bytes() for path in _files(folder)] == before
    spend(log)
    assert open_log(folder).get("spent", "s") == 5 and len(log.entries()) == 5


def test_an_error_inside_a_transaction_undoes_every_staged_change(seeded):
    _, log = seeded
    before = json.dumps(log.section("spent")), log.get("new")
    with pytest.raises(ValueError), log.transaction():
        log.put(("spent", "s"), None)
        log.put(("new", "a", "b"), 1)
        log.put(("new", "a", "c"), 2)
        raise ValueError
    assert (json.dumps(log.section("spent")), log.get("new")) == before


def test_state_cannot_change_without_an_audit_event(seeded):
    folder, log = seeded
    with pytest.raises(RuntimeError, match="transaction"):
        log.put(("spent", "s"), 0)
    with pytest.raises(RuntimeError, match="audit event"), log.transaction():
        log.put(("spent", "s"), 0)
    assert log.get("spent", "s") == open_log(folder).get("spent", "s") == 4


def test_replay_gives_the_state_that_was_live(tmp_path):
    log = open_log(tmp_path)
    changes = [(("a", "x", "1"), {"n": [1, 2]}), (("a", "x", "2"), "é\u2028"), (("a", "y"), 1.5), (("b",), True),
               (("a", "x", "1"), None), (("a", "z", "q"), None), (("a", "y"), {"deep": 1}), (("a", "y", "deep"), 2)]
    for path, value in changes:
        with log.transaction():
            log.put(path, value)
            log.append(**EVENT)
    copy = open_log(tmp_path)
    assert copy.fault() is None
    assert [copy.section(name) for name in "ab" if name == "a"] == [log.section("a")] and copy.get("b") is True
    assert log.section("a") == {"x": {"2": "é\u2028"}, "y": {"deep": 2}}


def test_threads_lose_no_event(tmp_path):
    log = open_log(tmp_path)
    threads = [threading.Thread(target=lambda: [spend(log) for _ in range(25)]) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert log.get("spent", "s") == open_log(tmp_path).get("spent", "s") == len(log.entries()) == 200


def _spend_up_to(folder, limit):
    log = open_log(folder)
    for _ in range(limit):
        with log.transaction():
            if (log.get("spent", "s") or 0) < limit:
                spend(log)


def test_two_processes_share_one_folder_and_one_limit(tmp_path):
    context = multiprocessing.get_context("spawn")
    workers = [context.Process(target=_spend_up_to, args=(tmp_path, 40)) for _ in range(2)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(60)
    assert [worker.exitcode for worker in workers] == [0, 0]
    log = open_log(tmp_path)
    assert log.fault() is None and log.get("spent", "s") == log.seq == 40


def test_state_changes_are_sealed_on_disk(tmp_path):
    log = open_log(tmp_path)
    with log.transaction():
        log.put(("window", "s"), "4532015112830366")
        log.append(**EVENT)
    raw = _files(tmp_path)[0].read_bytes()
    assert b"4532015112830366" not in raw and b"window" not in raw
    copy = open_log(tmp_path)
    assert copy.fault() is None and copy.get("window", "s") == "4532015112830366"


@pytest.mark.parametrize("name", ["laws.json", "runtime_state.json", "audit.jsonl"])
def test_an_older_state_folder_is_refused_with_an_explanation(tmp_path, name):
    (tmp_path / name).write_text("{}")
    with pytest.raises(LegacyStateError, match=f"older release.*{name}.*enact the laws again"):
        EventLog(tmp_path, KEY)


def test_without_an_external_witness_a_shortened_log_is_still_detected(tmp_path):
    log = EventLog(tmp_path, KEY)
    spend(log)
    spend(log)
    lines = log.path.read_bytes().splitlines(keepends=True)
    log.path.write_bytes(lines[0])
    assert EventLog(tmp_path, KEY).fault()


def test_verify_command(seeded, monkeypatch, capsys):
    folder, _ = seeded
    path, witness = _files(folder)
    argv = ["verify", str(folder / "state"), "--witness", str(witness)]
    monkeypatch.setenv("ENFORCER_HMAC_KEY", KEY.decode())
    assert store.main(argv) == 0 and json.loads(capsys.readouterr().out)["events"] == 4
    os.truncate(path, 10)
    assert store.main(argv) == 1 and json.loads(capsys.readouterr().err)["ok"] is False
    monkeypatch.delenv("ENFORCER_HMAC_KEY")
    assert store.main(argv) == 1 and "ENFORCER_HMAC_KEY" in capsys.readouterr().err
