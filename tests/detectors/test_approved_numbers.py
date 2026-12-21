"""After a human lets a doubtful number through, the same number does not hold later calls of that session."""
import pytest

from tests.conformance.kit import CARD, IL_ID, Bank

CARDS = "Never send credit card numbers or Israeli ID numbers externally."
OTHER_ID = "123456782"
MAIL = {"to": "ops@bank.example"}


def send(bank, body, session="default"):
    return bank.call("send_mail", session, **MAIL, body=body).outcome


def approve(bank, body, session="default"):
    """Send `body` with a warrant: an administrator read exactly this call and signed it."""
    args = {**MAIL, "body": body}
    request = {"tool": "send_mail", "args": args, "session_id": session, "ttl_s": 60}
    warrant = bank.app.admin_post(["warrants"], request)[1]["warrant"]
    return bank.app.tools_call({"tool": "send_mail", "args": args, "warrant": warrant}, bound_session=session)[0]


@pytest.fixture
def bank(tmp_path):
    """A session in which a human approved one mail with a number that may be an ID."""
    bank = Bank(tmp_path, CARDS)
    assert send(bank, f"ref {IL_ID}") == "hold" and approve(bank, f"ref {IL_ID}") == 200
    return bank


def test_later_calls_and_the_same_number_pass(bank):
    assert [send(bank, body) for body in ("hello", "see you tomorrow", "ticket 4411", f"again {IL_ID}")] == ["allow"] * 4


def test_a_different_number_still_waits(bank):
    assert send(bank, f"ref {OTHER_ID}") == "hold"
    assert send(bank, f"refs {IL_ID} and {OTHER_ID}") == "hold"
    assert send(bank, "hello") == "allow"


@pytest.mark.parametrize("body", [f"Israeli ID {IL_ID}", f"ת.ז. {IL_ID}", f"card {CARD}", f"ref {IL_ID} card {CARD}"])
def test_a_strong_match_is_still_denied(bank, body):
    assert send(bank, body) == "deny"


def test_a_known_value_is_still_denied(bank):
    bank.app.admin_post(["honeytokens"], {"token_id": "HT-TEST", "category": "il_id", "value": OTHER_ID})
    assert send(bank, f"ref {OTHER_ID}") == "deny"


def test_every_number_of_an_approved_call_is_remembered(tmp_path):
    bank = Bank(tmp_path, CARDS)
    assert approve(bank, f"refs {IL_ID} and {OTHER_ID}") == 200
    assert send(bank, "hello") == "allow" and send(bank, f"ref {OTHER_ID}") == "allow"


def test_an_approved_strong_match_is_not_remembered(tmp_path):
    bank = Bank(tmp_path, "Ask me before sending credit card numbers externally.")
    assert approve(bank, f"card {CARD}") == 200
    assert send(bank, f"card {CARD}") == "hold"


def test_another_session_still_waits(bank):
    assert send(bank, f"ref {IL_ID}", "other") == "hold"


@pytest.mark.parametrize("action", ["reset", "end"])
def test_the_approval_ends_with_the_session(bank, action):
    bank.app.admin_post(["sessions", "default", action], {})
    bank.app.admin_post(["sessions", "default", "reset"], {})
    assert send(bank, f"ref {IL_ID}") == "hold"


def test_only_a_keyed_hash_is_stored_and_it_survives_a_restart(bank, tmp_path):
    stored = str(bank.app.state.section("approved_numbers"))
    assert "default" in stored and IL_ID not in stored and IL_ID not in str(bank.audit())
    assert all(IL_ID.encode() not in path.read_bytes() for path in (tmp_path / "state").iterdir() if path.is_file())
    bank.reopen()
    assert send(bank, f"ref {IL_ID}") == "allow"
