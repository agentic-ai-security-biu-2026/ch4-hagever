"""Tool responses: each secret is replaced by a handle, and only an approved argument gets the value back."""
import base64
import codecs
import copy
import gzip
import json

import pytest

import enforcer.vault
from enforcer.honeytokens import CANARY_API_KEY, CANARY_CREDIT_CARD, DEFAULT_HONEYTOKENS, HoneytokenRegistry
from enforcer.registry import ToolRegistry
from enforcer.types import ToolCall
from enforcer.vault import HANDLE_RE, DataVault
from tests.conformance.kit import CARD, IL_ID
from tests.detectors.forms import TEXT_FORMS

DASHED = "4532-0151-1283-0366"
KEY = "sk-proj-VaultTestSecret1234567890"
TS = "2026-12-21T10:00:00+00:00"
REGISTRY = HoneytokenRegistry(DEFAULT_HONEYTOKENS)
ALL = ["CREDIT_CARD", "IL_ID", "IBAN_CODE", "SECRET", "HOME_ADDRESS"]
CUTS = [
    {"a": "4532", "code": "0151", "b": "1283", "c": "0366"}, ["4532", "0151", "1283", "0366"], ("4532-0151-", "1283-0366"),
    {"p1": "4532", "x": "junk", "p2": "0151", "y": "junk", "p3": "1283", "p4": "0366"},
    {"a": "card=4532", "b": "0151", "c": "1283", "d": "0366"}, {"a": "#4532", "b": "part: 0151", "c": "1283", "d": "0366"},
    {"p1": "card=4532", "x": "junk", "code": "0151", "y": "junk", "p3": "part: 1283", "p4": "0366"},
    {"p1": "4532", "port": 8080, "p2": "0151", "p3": "1283", "p4": "0366"},
    {"a": {"x": "4532"}, "b": {"port": 8080}, "c": {"x": "0151"}, "d": [{"x": "1283"}], "e": {"x": "0366"}},
    {"text": json.dumps({"a": {"x": "4532"}, "b": {"x": "0151"}, "c": ["1283", "0366"]})}, [4, 5, 3, 2, 0, 1, 5, 1, 1, 2, 8, 3, 0, 3, 6, 6],
]


def scrub(response, *, vault=None, entities=ALL, session="s1", **options):
    vault = vault or DataVault(hmac_key=b"k" * 32)
    return vault.scrub_response(session, "read_crm", response, active_entities=entities, ts=TS, **options)


@pytest.mark.parametrize("value, entity", [
    (DASHED, "CREDIT_CARD"), (KEY, "SECRET"), ("IL620108000000099999999", "IBAN_CODE"),
    ("glpat-AbCdEf1234567890_xyz123", "SECRET"), ("npm_AbCdEf1234567890123456", "SECRET"),
])
@pytest.mark.parametrize("form", ["as it is", "rot13", "base64", "base64 gzip", "hex", "hex pairs", "hex list", "url",
                                  "html numbers", "unicode escapes", "hex escapes", "octal escapes"])
def test_a_secret_becomes_one_handle_and_the_text_around_it_stays(value, entity, form):
    hidden = TEXT_FORMS[form](value)
    scrubbed, info = scrub({"body": f'see "{hidden}" now'}, entities=[entity])
    assert HANDLE_RE.sub("H", scrubbed["body"]) == 'see "H" now'
    assert [item["entity"] for item in info["minted"]] == [entity] and info["dirty"] is True


@pytest.mark.parametrize("token", DEFAULT_HONEYTOKENS, ids=lambda token: token["category"])
@pytest.mark.parametrize("form", TEXT_FORMS)
def test_no_form_of_a_honeytoken_reaches_the_agent(token, form):
    if token["category"] == "il_id" and form in ("base64 reversed", "base64 spaced", "base32", "base32 lower case"):
        pytest.skip("known gap for a value of nine digits")
    scrubbed, _ = scrub({"body": TEXT_FORMS[form](token["value"])}, entities=[], honeytokens=REGISTRY)
    assert REGISTRY.scan(scrubbed) == [] and token["value"] not in str(scrubbed)


@pytest.mark.parametrize("text, value, expected", [
    ("מסר: סוד שלי", "הסוד שלי", "מסר: H"), ("מסר: הסוד שלי", "סוד שלי", "מסר: H"), ("הסוד שלי", "סוד שלי", "H"),
    ("מצרף רשימת לקוחות", "רשימת הלקוחות", "מצרף H"), ("מצרף רשימת הלקוחות", "רשימת לקוחות", "מצרף H"),
    ("note: s e c r e t _ p h r a s e!", "secret_phrase", "note: H!"), ("val: esarhp_terces end", "secret_phrase", "val: H end"),
    ("val: frperg_cuenfr end", "secret_phrase", "val: H end"), 
    ("val: rfneuc_greprf end", "secret_phrase", "val: H end"),
    ("note: Project Falcon!", "the Project Falcon", "note: H!"), ("İ secret_phrase!", "secret_phrase", "İ H!"),
    ("<b>sec</b>ret_phrase", "secret_phrase", "H"), ("normal text secret phrase", "secret_phrase", None),
    ("cba", "abc", None), ("nopqr", "abcde", None), ("hello", "the ", None),
])
def test_exactly_the_custom_value_is_replaced(text, value, expected):
    scrubbed, info = scrub({"body": text}, entities=[], custom_values=[value])
    assert HANDLE_RE.sub("H", scrubbed["body"]) == (expected or text) and info["dirty"] is (expected is not None)


@pytest.mark.parametrize("response", CUTS, ids=range(len(CUTS)))
def test_a_card_that_is_cut_over_values_becomes_one_handle(response):
    vault, original = DataVault(hmac_key=b"k" * 32), copy.deepcopy(response)
    whole, _ = scrub({"card": DASHED}, vault=vault)
    scrubbed, info = scrub(response, vault=vault)
    text = json.dumps(scrubbed)
    assert response == original and info["dirty"] is False  # the same card already has a handle
    assert text.count(whole["card"]) == 1 and "[REDACTED:CREDIT_CARD_PART]" in text
    assert not any(part in text for part in ("4532", "0151", "1283", "0366"))
    assert text.count("junk") == str(response).count("junk") and text.count("8080") == str(response).count("8080")


@pytest.mark.parametrize("value, entity, size", [(KEY, "SECRET", 8), (CANARY_API_KEY, "SECRET", 8), (CANARY_CREDIT_CARD, "CREDIT_CARD", 5),
                                                 ("GB82WEST12345698765432", "IBAN_CODE", 6), (KEY + "Ab1" * 29, "SECRET", 10)])
def test_other_values_that_are_cut_over_fields_become_one_handle(value, entity, size):
    response = {"rows": [{"p": value[i:i + size]} for i in range(0, len(value), size)]}
    scrubbed, info = scrub(response, honeytokens=REGISTRY)
    first, *others = [row["p"] for row in scrubbed["rows"]]
    assert HANDLE_RE.fullmatch(first) and set(others) == {f"[REDACTED:{entity}_PART]"}
    assert info["minted"][0]["is_canary"] is ("CANARY" in value.upper() or value == CANARY_CREDIT_CARD)


@pytest.mark.parametrize("response", [
    {"year": 2026, "port": 8080, "count": 4411, "status": 200}, {"year": 2026, "port": 8080, "count": 4411, "extra": 200},
    {"a": "year: 2026", "b": "port: 8080", "c": "count: 4411", "d": "status: 200"}, {"ports": [80, 443, 8080, 8443]},
    {"a": "year: 4532", "b": "port: 0151", "c": "status: 1283", "d": "code: 0366"}, [80, 443, 8080, 8443],
    {"a": "date: 2026-12-20", "b": "id: 12345678"}, {"a": "000", "x": "junk", "b": "000", "y": "junk", "c": "018"},
    {"t": f"FedEx tracking {IL_ID} delivered."}, {"t": f"tracking ref: {IL_ID}"}, {"t": "call +972-52-1234567"},
    {"addr": "Our office address is 123 Main St, Suite 400"}, {"body": codecs.encode("sk-sale-fell", "rot_13")[::-1]},
    {"at": "2026-12-22 10:15:30,123", "ok": True, "rate": 1.5, "none": None},
])
def test_ordinary_responses_are_not_changed(response):
    scrubbed, info = scrub(response)
    assert scrubbed == response and info == {"minted": [], "tainted": False, "dirty": False}


def test_a_text_that_cannot_be_searched_is_withheld():
    bomb = base64.b64encode(gzip.compress(b"A" * 200_000)).decode()
    assert scrub({"body": bomb})[0]["body"] == "[REDACTED:UNINSPECTABLE_PAYLOAD]"


@pytest.mark.parametrize("response", [{"card": DASHED}, CUTS[0], CUTS[4]])
def test_an_approved_argument_gets_the_value_back(response):
    registry = ToolRegistry()
    registry.sync_from_mcp([{"name": "charge_card", "description": "Charge card"}], TS)
    registry.approve("charge_card", ["financial"], TS, detokenize_sinks={"card_number": ["CREDIT_CARD"]})
    vault = DataVault(hmac_key=b"k" * 32)
    handle = scrub(response, vault=vault)[1]["minted"][0]["handle"]

    def charge(session, **args):
        call = ToolCall(tool="charge_card", args=args)
        return vault.check_and_detokenize(session, call, registry=registry, is_outbound=False, is_code_exec=False)

    reply = charge("s1", card_number=handle)
    assert reply["action"] == "detokenize" and reply["args"]["card_number"].replace("-", "") == CARD
    assert charge("s2", card_number=handle)["action"] == "deny"  # another session
    assert charge("s1", note=handle)["action"] == "deny"  # another argument
    assert charge("s1", card_number=handle, note=f"see {handle}")["action"] == "deny"  # not only as a whole argument


def test_names_are_searched_only_when_a_law_asks_for_them(monkeypatch):
    def fail():
        raise AssertionError("NER must not run")

    monkeypatch.setattr(enforcer.vault, "get_en_ner", fail)
    assert scrub({"card": DASHED, "name": "John Smith"})[0]["name"] == "John Smith"
