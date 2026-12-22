"""What the proxy remembers across restarts, and what it does when its state is damaged or cannot be written."""
import json
import os
import threading

import pytest

from enforcer.detectors import Detector
from enforcer.proxy import create_server
from enforcer.store import LegacyStateError
from parser.schema import ActionRule, Budget, DataRule
from tests._enforcer_kit import (
    ADMIN, AGENT, CARD, LOG, Clock, Upstream, approve_test_tools, at, b64, enact, flip_byte, http, read_log, serve,
)

KEY = b"proxy-state-key"
CANARY = "ACME-CANARY-7731-OMEGA"
SECRET = "LT-9f8a7b6c5d4e"
LAWS = [
    DataRule(nl="no cards", lang="en", entities=["CREDIT_CARD"]),
    ActionRule(nl="wire cap", lang="en", tool="wire_transfer", budget=Budget(max_amount=1000.0, window="day")),
    ActionRule(nl="ask for shell", lang="en", tool="shell_exec", verdict="escalate"),
    ActionRule(nl="two pings", lang="en", tool="ping", budget=Budget(max_calls=2, window="day")),
]


class Bank:
    """A proxy with an external witness that can be restarted on the same folder."""

    def __init__(self, root):
        self.folder, self.witness = root / "state", root / "witness.json"
        self.up = Upstream()
        self.running = []
        self.start()

    def start(self):
        srv = create_server(self.folder, ADMIN, AGENT, KEY, upstream_url=self.up.url, upstream_token="u",
                            clock=Clock(at("12:00")), detector=Detector(use_ner=False), witness_path=self.witness)
        self.running.append(srv)
        self.app, self.base = srv.app, serve(srv)
        return self

    def call(self, tool, token=AGENT, **args):
        return http(self.base, "POST", "/tools/call", token, {"tool": tool, "args": args})

    def admin(self, path, body=None):
        return http(self.base, "GET" if body is None else "POST", f"/admin/{path}", ADMIN, body)

    def close(self):
        for srv in self.running:
            srv.shutdown()
            srv.server_close()
        self.up.close()


@pytest.fixture
def bank(tmp_path):
    bank = Bank(tmp_path)
    approve_test_tools(bank.app)
    enact(bank.app, LAWS)
    yield bank
    bank.close()


def test_tokens_budgets_warrants_and_split_messages_survive_a_restart(bank):
    token = bank.admin("sessions/alice/token", {})[1]["token"]
    assert bank.call("wire_transfer", amount=600)[0] == 200
    warrant = bank.admin("warrants", {"tool": "shell_exec", "args": {"cmd": "id"}, "law_ids": ["L-003"]})[1]["warrant"]
    shell = {"tool": "shell_exec", "args": {"cmd": "id"}, "warrant": warrant}
    assert http(bank.base, "POST", "/tools/call", AGENT, shell)[0] == 200
    for part in ("4532", "0151", "1283"):
        assert bank.call("send_email", body=part)[0] == 200
    sent = len(bank.up.calls)

    bank.start()
    assert bank.call("read_calendar", token=token)[0] == 200
    assert bank.call("wire_transfer", amount=500)[0] == 403
    assert http(bank.base, "POST", "/tools/call", AGENT, shell)[0] == 403
    code, out = bank.call("send_email", body="0366")
    assert code == 403 and any(f["via"] == "split_window" for m in out["matched"] for f in m["findings"])
    assert len(bank.up.calls) == sent + 1


def _shorten(bank):
    lines = (bank.folder / LOG).read_bytes().splitlines(keepends=True)
    (bank.folder / LOG).write_bytes(b"".join(lines[:-1]))


def _forge_witness(bank):
    bank.witness.write_text(json.dumps({**json.loads(bank.witness.read_text()), "mac": "0" * 64}))


@pytest.mark.parametrize("restart", [False, True], ids=["live", "after_restart"])
@pytest.mark.parametrize("damage", [
    pytest.param(lambda bank: flip_byte(bank.folder), id="edit"),
    pytest.param(_shorten, id="truncate"),
    pytest.param(lambda bank: (bank.folder / LOG).unlink(), id="delete_log"),
    pytest.param(lambda bank: [path.unlink() for path in bank.folder.iterdir()], id="wipe_folder"),
    pytest.param(lambda bank: bank.witness.unlink(), id="delete_witness"),
    pytest.param(_forge_witness, id="forge_witness"),
])
def test_a_damaged_state_denies_everything_until_it_is_restored(bank, damage, restart):
    assert bank.call("ping")[0] == 200
    log, witness = (bank.folder / LOG).read_bytes(), bank.witness.read_bytes()
    damage(bank)
    if restart:
        bank.start()
    code, out = bank.call("read_calendar")
    assert (code, out["decision"], out["error"]) == (403, "deny", "state_tampered")
    code, out = bank.admin("sessions/default", {"step_up_auth": True})
    assert (code, out["error"]) == (403, "state_tampered")
    code, health = http(bank.base, "GET", "/healthz")
    assert code == 503 and not health["ok"] and not health["state_valid"] and not health["witness_valid"]
    assert bank.admin("audit")[1]["valid"] is False
    assert len(bank.up.calls) == 1

    (bank.folder / LOG).write_bytes(log)
    bank.witness.write_bytes(witness)
    assert bank.call("ping")[0] == 200
    assert bank.call("ping")[0] == 403, "the budget from before the damage still counts"


@pytest.mark.parametrize(("path", "body", "code"), [
    ("/tools/call", {"tool": "ping", "args": {}}, 403),
    ("/tools/call", {"tool": "send_email", "args": {"body": CARD}}, 403),
    ("/tools/call", {"tool": "send_email", "args": {"body": CANARY}}, 403),
    ("/admin/sessions/default", {"step_up_auth": True}, 500),
    ("/admin/sessions/default/token", {}, 500),
    ("/admin/sessions/default/revoke", {}, 500),
    ("/admin/tools/calc/approve", {"categories": [], "acknowledge_dropped_categories": True}, 500),
    ("/admin/laws/confirm", {"override_low_confidence": True, "secret_value": SECRET}, 500),
])
def test_a_change_that_cannot_be_written_does_not_happen(bank, monkeypatch, path, body, code):
    bank.admin("honeytokens", {"token_id": "HT-NEW", "category": "customer_token", "value": CANARY})
    bank.admin("tools/sync", {"tools": [{"name": "calc", "description": "Add numbers"}, {"name": "ping"}]})
    bank.admin("tools/ping/approve", {"categories": [], "acknowledge_dropped_categories": True})
    if path.endswith("confirm"):
        draft = bank.admin("laws/compile", {"text": "Never share our internal API key."})[1]["draft_id"]
        body = {**body, "draft_id": draft}
    before = {name: bank.admin(name)[1] for name in ("laws", "tools", "honeytokens", "audit")}

    def broken(fd):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", broken)
        token = ADMIN if path.startswith("/admin") else AGENT
        got, out = http(bank.base, "POST", path, token, body)
    assert got == code and out.get("decision", "deny") == "deny" and bank.up.calls == []
    assert {name: bank.admin(name)[1] for name in before} == before
    assert http(bank.base, "GET", "/healthz")[0] == 200
    assert [bank.call("ping")[0] for _ in range(3)] == [200, 200, 403], "the failed call used no budget"


def test_the_files_hold_no_raw_sensitive_text(bank):
    bank.admin("honeytokens", {"token_id": "HT-NEW", "category": "customer_token", "value": CANARY})
    draft = bank.admin("laws/compile", {"text": "Never share our internal API key."})[1]["draft_id"]
    confirm = {"draft_id": draft, "secret_value": SECRET, "override_low_confidence": True}
    assert bank.admin("laws/confirm", confirm)[0] == 200
    token = bank.admin("sessions/alice/token", {})[1]["token"]
    parts = ["pinkfrag 4532", "0151 bluefrag"]
    for part in parts:
        assert bank.call("send_email", body=part)[0] == 200
    assert bank.call("send_email", body=f"card {CARD}")[0] == 403
    assert bank.call(f"mail_{CARD}", body="x")[0] == 403
    assert bank.call("send_email", token=token, body=SECRET)[0] == 403
    assert bank.call("send_email", body=CANARY)[0] == 403

    raw = b"".join(path.read_bytes() for path in (*bank.folder.iterdir(), bank.witness)).lower()
    leaks = [CARD, CARD.replace("-", ""), CANARY, SECRET, token, "pinkfrag", "bluefrag", ADMIN, AGENT, KEY.decode()]
    for leak in leaks:
        for form in (leak, b64(leak), leak.encode().hex()):
            assert form.lower().encode() not in raw, leak


def test_two_proxies_on_one_folder_share_a_budget(bank):
    first = bank.base
    second = bank.start().base
    codes = []

    def spend(base):
        for _ in range(4):
            codes.append(http(base, "POST", "/tools/call", AGENT, {"tool": "ping", "args": {}})[0])

    threads = [threading.Thread(target=spend, args=(base,)) for base in (first, second)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(codes) == [200] * 2 + [403] * 6
    assert sum(entry.outcome == "allow" for entry in _log(bank)) == 2


def _log(bank):
    return read_log(bank.folder, KEY)


def test_an_older_state_folder_stops_the_proxy(tmp_path):
    (tmp_path / "laws.json").write_text("{}")
    with pytest.raises(LegacyStateError, match="laws.json"):
        create_server(tmp_path, ADMIN, AGENT, KEY)
    assert [path.name for path in tmp_path.iterdir()] == ["laws.json"]
