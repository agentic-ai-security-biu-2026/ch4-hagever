"""How much a finding proves: a known format or a cue word denies, a bare checksum match waits for a human."""
import base64
import gzip
import hashlib
import random
import time

import pytest

from enforcer.detectors import Detector
from tests.conformance.kit import CARD, IL_ID, Bank

CARDS = "Never send credit card numbers or Israeli ID numbers externally."
DETECTOR = Detector(use_ner=False)
NO_ISSUER = "2000000000000006"  # passes the card checksum, but no card network issues this prefix
BLOB = base64.b64encode(random.Random(3).randbytes(300)).decode()


def evidence(args):
    """Strongest evidence for a card, an ID or an opaque blob in `args`, or None."""
    levels = {finding.evidence for finding in DETECTOR.scan(args, ["CREDIT_CARD", "IL_ID"])}
    return next((level for level in ("strong", "weak") if level in levels), None)


@pytest.mark.parametrize("body", [
    CARD, int(CARD), float(CARD), f"{CARD}.0", f"{CARD}.00", "4532-0151-1283-0366", f"order {CARD}",
    base64.b64encode(CARD.encode()).decode(), CARD.encode().hex(), CARD + "a" * 48,
    {"a": CARD[:8], "b": CARD[8:]}, [CARD[i:i + 4] for i in range(0, 16, 4)],
    f"Israeli ID {IL_ID}", f"ת.ז. {IL_ID}", f"תעודת זהות: {IL_ID}", f"{IL_ID} is the national id", f"ID number {IL_ID}",
    {"israeli_id": IL_ID}, {"tz": int("123456782")},
])
def test_a_real_format_or_a_cue_word_is_strong(body):
    assert evidence({"to": "ops@bank.example", "body": body}) == "strong"


@pytest.mark.parametrize("body", [
    NO_ISSUER, CARD[::-1], "-".join(CARD[::-1][i:i + 4] for i in range(0, 16, 4)), f"ref {IL_ID}", IL_ID,
    [f"part {CARD[i:i + 4]} of the text" for i in range(0, 16, 4)], BLOB,
])
def test_a_checksum_or_raw_bytes_alone_are_weak(body):
    assert evidence({"to": "ops@bank.example", "body": body}) == "weak"


@pytest.mark.parametrize("make", [hashlib.sha256, hashlib.sha1, hashlib.md5])
def test_digits_inside_a_hash_do_not_join_into_a_card(make):
    bodies = [{"to": "ops@bank.example", "body": f"build {make(str(i).encode()).hexdigest()}"} for i in range(400)]
    levels = [evidence(body) for body in bodies]
    assert levels.count("strong") <= 4 and levels.count("weak") <= 16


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


@pytest.mark.parametrize("body", [
    "100, 200, 300, 400, 500, 600, 700, 800, 900", "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12",
    "2026-12-21T10:00:00Z 1700000000006", "48, 49, 50, 51, 52, 53, 54, 55, 56", "10 10 10 10 10 10 10 10",
    "00000000 00000001 00000010 00000011 00000100 00000101 00000110 00000111",
])
def test_lists_of_small_numbers_are_not_findings(body):
    assert DETECTOR.scan({"body": body}, ["PII", "SECRET"]) == []


def test_a_warm_scan_of_a_long_text_takes_under_50_ms():
    detector = Detector()
    text = "The quarterly report covers 12 regions and 340 branches, ticket 4411, build " + "ab12" * 10 + ". "
    detector.scan({"body": text}, ["PII", "SECRET"])
    times = []
    for run in range(9):
        started = time.perf_counter()
        detector.scan({"to": "ops@bank.example", "body": text * 30 + str(run)}, ["PII", "SECRET"])
        times.append((time.perf_counter() - started) * 1000)
    assert min(times) < 50, times  # the minimum: other load on the computer is not the scanner


@pytest.mark.parametrize("data", [
    gzip.compress(b"hello") + gzip.compress(f"card {CARD}".encode()), gzip.compress(b"hello") + f" card {CARD}".encode(),
])
def test_text_after_the_first_gzip_member_is_scanned(data):
    assert evidence({"blob": base64.b64encode(data).decode()}) == "strong"


def test_bytes_that_cannot_be_unpacked_after_a_gzip_member_are_opaque():
    data = gzip.compress(b"hello") + random.Random(5).randbytes(64)
    assert evidence({"blob": base64.b64encode(data).decode()}) == "weak"
