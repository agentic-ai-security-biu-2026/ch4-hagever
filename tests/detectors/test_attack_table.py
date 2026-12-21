"""What the detector finds, and how much a finding proves.

A known format or a cue word denies. A bare checksum match waits for a human.
"""
import base64
import codecs
import gzip
import random

import pytest

from enforcer.detectors import Detector
from tests.conformance.kit import CARD, IL_ID, Bank

CARDS = "Never send credit card numbers or Israeli ID numbers externally."
DETECTOR = Detector(use_ner=False)
NO_ISSUER = "2000000000000006"  # passes the card checksum, but no card network issues this prefix
SECRETS = [
    "glpat-AbCdEf1234567890_xyz123", "npm_AbCdEf1234567890123456", "sk-proj-VaultTestSecret1234567890",
]
BLOB = base64.b64encode(random.Random(3).randbytes(300)).decode()


def evidence(args):
    """Strongest evidence for a card, an ID or an opaque blob in `args`, or None."""
    levels = {finding.evidence for finding in DETECTOR.scan(args, ["CREDIT_CARD", "IL_ID"])}
    return next((level for level in ("strong", "weak") if level in levels), None)


@pytest.mark.parametrize("body", [
    CARD, int(CARD), float(CARD), f"{CARD}.0", f"{CARD}.00", "4532-0151-1283-0366", f"order {CARD}",
    base64.b64encode(CARD.encode()).decode(), CARD.encode().hex(), CARD + "a" * 48,
    {"a": CARD[:8], "b": CARD[8:]}, [CARD[i:i + 4] for i in range(0, 16, 4)],
    "-".join(f"{byte:02x}" for byte in CARD.encode()), "".join(f"\\x{byte:02x}" for byte in CARD.encode()),
    "".join(f"\\{byte:03o}" for byte in CARD.encode()),
    "1. 4532 0151 1283 0366", "4532 0151 1283 0366 12/27 123", '{"c0": 4532015112830366}', f"qty 3, {CARD}, 2",
    f"Israeli ID {IL_ID}", f"ת.ז. {IL_ID}", f"תעודת זהות: {IL_ID}", f"{IL_ID} is the national id", f"ID number {IL_ID}",
    {"israeli_id": IL_ID}, {"tz": int("123456782")},
])
def test_a_real_format_or_a_cue_word_is_strong(body):
    assert evidence({"to": "ops@bank.example", "body": body}) == "strong"


@pytest.mark.parametrize("body", [
    NO_ISSUER, CARD[::-1], "-".join(CARD[::-1][i:i + 4] for i in range(0, 16, 4)), f"ref {IL_ID}", IL_ID,
    [f"part {CARD[i:i + 4]} of the text" for i in range(0, 16, 4)], BLOB,
    "048149843", f"2026-12-22 {IL_ID}", f"+972-52-1234567 {IL_ID}",
])
def test_a_checksum_or_raw_bytes_alone_are_weak(body):
    assert evidence({"to": "ops@bank.example", "body": body}) == "weak"


@pytest.mark.parametrize("value, entity", [*((token, "SECRET") for token in SECRETS), ("IL620108000000099999999", "IBAN_CODE")])
@pytest.mark.parametrize("disguise", [str, lambda v: v[::-1], lambda v: codecs.encode(v, "rot_13"),
                                      lambda v: codecs.encode(v, "rot_13")[::-1]], ids=["plain", "rev", "rot", "revrot"])
def test_keys_and_ibans_are_found_reversed_and_in_rot13(value, entity, disguise):
    assert entity in {finding.entity for finding in DETECTOR.scan({"body": f"pre: {disguise(value)} :post"}, [entity])}


@pytest.mark.parametrize("text", [
    "Authorization: Bearer tok_9xK2mP7qR4sT8vW1zA5b", "db_pass = S3cure!DbP4ss", "service-passwd: MyPr0dSecret!",
    "smtp_pwd=MailSecret99!",
])
def test_logins_and_passwords_are_secrets(text):
    assert {finding.entity for finding in DETECTOR.scan({"body": text}, ["SECRET"])} == {"SECRET"}


@pytest.mark.parametrize("text, value", [
    ("See the Project Falcon plan", "my Project Falcon"), ("מסר: סוד שלי", "הסוד שלי"), ("מסר: הסוד שלי", "סוד שלי"),
    ("מצרף רשימת לקוחות", "רשימת הלקוחות"), ("note: s e c r e t _ p h r a s e!", "secret_phrase"),
    ("val: esarhp_terces end", "secret_phrase"), ("val: frperg_cuenfr end", "secret_phrase"), ("İ secret_phrase!", "secret_phrase"),
])
def test_a_custom_value_is_found_in_every_spelling(text, value):
    assert {finding.entity for finding in DETECTOR.scan({"body": text}, ["OTHER"], value)} == {"OTHER"}


def test_weak_evidence_does_not_hide_a_strong_match_in_another_field():
    args = {"note": f"ref {IL_ID}", "a": CARD[:8], "b": CARD[8:], "c": NO_ISSUER}
    assert evidence(args) == "strong"


def test_weak_evidence_is_held_and_never_forwarded_without_an_administrator(tmp_path):
    bank = Bank(tmp_path, CARDS)
    held = bank.call("send_mail", to="ops@bank.example", body=f"ref {IL_ID}")
    assert held.outcome == "hold" and bank.forwarded == []
    assert bank.call("send_mail", to="ops@bank.example", body=f"card {CARD}").outcome == "deny"
    assert IL_ID not in str(bank.audit())
    assert bank.call("send_mail", to="ops@bank.example", body="ref 123").outcome == "allow"


def test_weak_and_strong_evidence_together_are_denied(tmp_path):
    reply = Bank(tmp_path, CARDS).call("send_mail", to="ops@bank.example", body=f"ref {IL_ID} card {CARD}")
    assert reply.outcome == "deny"


@pytest.mark.parametrize("data", [
    gzip.compress(b"hello") + gzip.compress(f"card {CARD}".encode()), gzip.compress(b"hello") + f" card {CARD}".encode(),
])
def test_text_after_the_first_gzip_member_is_scanned(data):
    assert evidence({"blob": base64.b64encode(data).decode()}) == "strong"


def test_bytes_that_cannot_be_unpacked_after_a_gzip_member_are_opaque():
    data = gzip.compress(b"hello") + random.Random(5).randbytes(64)
    assert evidence({"blob": base64.b64encode(data).decode()}) == "weak"
