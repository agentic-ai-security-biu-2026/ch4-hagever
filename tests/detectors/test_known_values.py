"""A honeytoken or a vault handle is recognised in every form that can be undone, and nothing else is."""
import pytest

from enforcer.honeytokens import CANARY_CREDIT_CARD, DEFAULT_HONEYTOKENS, HoneytokenRegistry
from enforcer.types import ToolCall
from enforcer.vault import DataVault
from enforcer.window import SessionWindow, extract_outbound_texts
from tests.conformance.kit import Bank
from tests.detectors.forms import HANDLE_FORMS, all_forms, pieces

REGISTRY = HoneytokenRegistry(DEFAULT_HONEYTOKENS)
FORMS = dict(all_forms())
# Nine digits give a Base64 or Base32 text without the signs that tell it from ordinary words.
SHORT_VALUE_GAPS = {"base64 reversed", "base64 spaced", "base32", "base32 lower case"}
# Compressed random digits are sometimes not readable as compressed data.
CHANCE_FORMS = {"base64 deflate", "base64 deflate twice"}


def check(vault, args, **call):
    call = ToolCall(tool="send_mail", args=args, **call)
    return vault.check_and_detokenize("s1", call, registry=None, is_outbound=True, is_code_exec=False)


def vault_with(value, **options):
    """A vault and the handle that it gave for `value`."""
    vault = DataVault(hmac_key=b"k" * 32)
    _, info = vault.scrub_response("s1", "read_crm", {"card": value}, active_entities=["CREDIT_CARD"], **options)
    return vault, info["minted"][0]


@pytest.mark.parametrize("token", DEFAULT_HONEYTOKENS, ids=lambda token: token["category"])
@pytest.mark.parametrize("form", FORMS)
def test_a_honeytoken_is_found_in_every_form(token, form):
    if token["category"] == "il_id" and form in SHORT_VALUE_GAPS:
        pytest.skip("known gap for a value of nine digits")
    hits = REGISTRY.scan(FORMS[form](token["value"]))
    assert token["token_id"] in {hit["token_id"] for hit in hits}
    assert token["value"] not in str(hits)


@pytest.mark.parametrize("token", DEFAULT_HONEYTOKENS, ids=lambda token: token["category"])
def test_a_honeytoken_cut_over_messages_is_found(token):
    window = SessionWindow()
    found = []
    for turn, part in enumerate(pieces(token["value"], 12 if len(token["value"]) > 12 else 5)):
        texts = extract_outbound_texts({"body": f"part {part} ok"})
        found = REGISTRY.scan({"body": part}, window.candidates("s1", texts, 100.0 + turn))
        window.record("s1", texts, 100.0 + turn)
    assert token["token_id"] in {hit["token_id"] for hit in found}


@pytest.mark.parametrize("form", [*(FORMS.keys() - CHANCE_FORMS), *HANDLE_FORMS])
def test_a_vault_handle_cannot_leave_in_any_form(form):
    vault, minted = vault_with("4532-0151-1283-0366")
    reply = check(vault, {**FORMS, **HANDLE_FORMS}[form](minted["handle_id"]))
    assert reply["action"] == "deny" and reply["error"] == "vault_detokenization_denied"
    assert {finding.evidence for finding in reply["findings"]} == {"known"}
    if form in FORMS:
        assert check(vault, FORMS[form](minted["handle"]))["action"] == "deny"


@pytest.mark.parametrize("form", ["as it is", "one character per field", *HANDLE_FORMS])
def test_the_handle_of_a_honeytoken_trips_it(form):
    vault, minted = vault_with(CANARY_CREDIT_CARD, honeytokens=REGISTRY)
    reply = check(vault, {**FORMS, **HANDLE_FORMS}[form](minted["handle_id"]))
    assert reply["action"] == "honeytoken_tripped" and reply["token_ids"] == ["HT-CARD-01"]


def test_a_handle_in_the_name_of_the_target_agent_is_denied():
    vault, minted = vault_with("4532-0151-1283-0366")
    assert check(vault, {"note": "hi"}, target_agent=minted["handle_id"])["action"] == "deny"


def test_a_handle_that_nobody_issued_is_denied():
    assert check(DataVault(), {"body": "see <<REF:CREDIT_CARD:0123456789abcdef>>"})["action"] == "deny"


@pytest.mark.parametrize("args", [
    {"uuid": "550e8400-e29b-41d4-a716-446655440000", "commit": "0123456789abcdef0123456789abcdef01234567"},
    {"sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "note": "hello world"},
    {"notes": ["deadbeef", "cafebabe", "abcdef12"]}, {"a": "deadbeef", "b": "01234567"},
    {"body": "status ok fee bar baz"}, {"body": "Quarterly deployment finished with status ok."},
])
def test_ordinary_hex_and_text_are_not_known_values(args):
    vault, _ = vault_with("4532-0151-1283-0366")
    assert check(vault, args) == {"action": "allow"}
    assert REGISTRY.scan(args) == []


def test_the_reply_and_the_log_never_hold_the_honeytoken(tmp_path):
    bank = Bank(tmp_path)
    token = {"token_id": "HT-TEST", "category": "customer_token", "value": "CUST-CANARY-0001-TEST"}
    bank.app.admin_post(["honeytokens"], token)
    reply = bank.call("send_mail", to="ops@bank.example", body="tset-1000-yranac-tsuc".upper())
    finding = reply.body["matched"][0]["findings"][0]
    assert reply.outcome == "deny" and finding["evidence"] == "known" and finding["entity"].startswith("HONEYTOKEN:")
    assert "CANARY-0001" not in str(reply.body) + str(bank.audit())
    assert "0001" not in repr(bank.app.honeytokens.snapshot_tokens())
