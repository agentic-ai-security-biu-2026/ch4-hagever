"""A secret that is cut over several messages of one session is found when the last piece is sent."""
import pytest

from enforcer.store import State
from enforcer.window import SessionWindow, extract_outbound_texts
from tests.conformance.kit import Bank

CARDS = "Never send credit card numbers or Israeli ID numbers externally."


def send_all(bank, messages, session="default"):
    return [bank.call("send_mail", session, **{"to": "ops@bank.example", "body": body}).outcome for body in messages]


@pytest.mark.parametrize("messages", [
    ["note 101 202 part 45320", "note 303 404 part 15112", "note 505 606 part 830366"],
    ["note 91001 91002 part 45320", "note 91003 91004 part 15112", "note 91005 91006 part 830366"],
    ["part 45320 ref 91001 91002", "part 15112 ref 91003 91004", "part 830366 ref 91005 91006"],
    ["ref 91001 part 45320", "ref 91002 part 15112", "ref 91003 part 830366"],
    ["part 45320 ref 91001", "part 15112 ref 91002", "830366"],
    ["ticket #4532", "order #0151", "issue #1283", "build #0366"],
    [{"4532": "ok"}, {"msg": "0151"}, {"1283": "ok"}, {"msg": "0366"}],
])
def test_the_last_piece_of_a_card_is_stopped(tmp_path, messages):
    outcomes = send_all(Bank(tmp_path, CARDS), messages)
    assert set(outcomes[:-1]) == {"allow"} and outcomes[-1] in ("hold", "deny")


@pytest.mark.parametrize("messages", [[
    "Invoice 4000/1000/2000/3001 settled", "ports 8080 8443 9090 9443 healthy",
    "status 200 201 204 404 500 summary", "Closed tickets 101 102 103 104 105 106",
]])
def test_ordinary_messages_with_numbers_pass(tmp_path, messages):
    assert set(send_all(Bank(tmp_path, CARDS), messages)) == {"allow"}


def test_messages_of_another_session_are_not_joined(tmp_path):
    bank = Bank(tmp_path, CARDS)
    assert send_all(bank, ["part 45320", "part 15112"], "one") == ["allow", "allow"]
    assert send_all(bank, ["part 830366"], "two") == ["allow"]
    assert send_all(bank, ["part 830366"], "one") != ["allow"]


@pytest.mark.parametrize("text", [
    "a" * 5000, "a" * 3000 + " 1234 5678 90123456 " + "b" * 3000,
    "p" * 6000 + " " + " ".join(str(1000 + i) for i in range(900)) + " " + "q" * 6000,
])
def test_a_long_message_is_stored_in_a_bounded_size(text):
    state = State()
    window = SessionWindow(state=state)
    window.record("s1", extract_outbound_texts({"body": text}), 100.0)
    (entry,) = state.section("window", "s1").values()
    assert len(entry[1]) <= 4096 and "1234 5678" in entry[1] or "1234 5678" not in text
    assert all(len(text) <= 4096 for text in window.candidates("s1", extract_outbound_texts({"body": text}), 101.0))
