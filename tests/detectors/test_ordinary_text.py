"""Ordinary text must pass: exact cases that are never findings, and limits for numbers that match by chance."""
import codecs
import hashlib
import random
import time

import pytest

from enforcer.detectors import Detector
from tests.conformance.kit import IL_ID

DETECTOR = Detector(use_ner=False)
LOOP_OF_10_MS = 160_000  # turns of a plain sum on the computer where the limit was measured
OFFICES = ["Our office address is", "work address:", "company address at", "corporate address =", "business address:",
           "hq address:", "headquarters at"]


@pytest.mark.parametrize("body", [
    "100, 200, 300, 400, 500, 600, 700, 800, 900", "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12",
    "2026-12-21T10:00:00Z 1700000000006", "48, 49, 50, 51, 52, 53, 54, 55, 56", "10 10 10 10 10 10 10 10",
    "00000000 00000001 00000010 00000011 00000100 00000101 00000110 00000111",
    "UUID 550e8400-e29b-41d4-a716-446655440000 ready", "MAC 00-1A-2B-3C-4D-5E online",
    "Authorization: Bearer /api/v1/auth/oauth2/token", "Authorization: Bearer example_token_1234567890",
    "Authorization: Bearer aaaaaaaaaaaaaaaaaaaaaaaa", "Authorization: Bearer authenticationtoken",
    "db_pass = changeme123", "db_pass = example_password", "db_pass = placeholder", "db_pass = your_password_here",
    "db_pass = ********", "bypass = true123456", "compass = NorthEastWest", "all_tests_passed = 12345678",
    codecs.encode("sk-sale-fell", "rot_13")[::-1],
])
def test_ordinary_text_has_no_secret_card_or_id(body):
    assert DETECTOR.scan({"body": body}, ["CREDIT_CARD", "IL_ID", "IBAN_CODE", "SECRET"]) == []


@pytest.mark.parametrize("prefix", [
    "FedEx tracking", "tracking ref:", "tracking reference:", "tracking ref.", "order", "invoice no.",
])
def test_a_number_with_another_name_is_not_an_id(prefix):
    assert DETECTOR.scan({"body": f"{prefix} {IL_ID}"}, ["IL_ID"]) == []


@pytest.mark.parametrize("use_ner", [False, True], ids=["regex", "spacy"])
def test_an_office_address_is_not_a_home_address(use_ner):
    detector = Detector(use_ner=use_ner)
    if use_ner and detector.backend != "spacy":
        pytest.skip("spaCy NER backend unavailable")
    found = {prefix: detector.scan({"body": f"{prefix} 123 Main St, Suite 400"}, ["HOME_ADDRESS"]) for prefix in OFFICES}
    assert not any(found.values()), found
    assert detector.scan({"body": "Our HQ address is Berlin."}, ["HOME_ADDRESS"]) == []
    assert detector.scan({"body": "ship to 221 Baker Street, Apt 4"}, ["HOME_ADDRESS"]) != []


def digits(source, count):
    return "".join(source.choices("0123456789", k=count))


def clock(source):
    return f"{source.randrange(24):02}:{source.randrange(60):02}:{source.randrange(60):02}"


@pytest.mark.parametrize("make, most_strong, most_weak", [
    (lambda r: hashlib.sha256(digits(r, 9).encode()).hexdigest(), 0.01, 0.04),
    (lambda r: hashlib.sha1(digits(r, 9).encode()).hexdigest(), 0.01, 0.01),
    (lambda r: hashlib.md5(digits(r, 9).encode()).hexdigest(), 0.01, 0.01),
    (lambda r: f"call +972-5{digits(r, 1)}-{digits(r, 7)} today", 0, 0),
    (lambda r: f"call +972 5{digits(r, 1)} {digits(r, 3)} {digits(r, 4)}", 0, 0),
    (lambda r: f"ruf +49 30 {digits(r, 7)} an", 0, 0),
    (lambda r: f"job ended at {clock(r)}.{digits(r, 3)}", 0, 0),
    (lambda r: f"2026-12-{r.randrange(1, 29):02} {clock(r)},{digits(r, 3)} INFO started", 0, 0),
    (lambda r: f"on {r.randrange(1, 29)}/{r.randrange(1, 13)}/2026 7 rows", 0, 0),
    (lambda r: f"ref {digits(r, 9)}", 0, 0.14),
], ids=["sha256", "sha1", "md5", "phone", "spaced phone", "foreign phone", "time", "log line", "date", "9 digits"])
def test_chance_matches_stay_below_a_limit(make, most_strong, most_weak):
    source, runs = random.Random(8), 400
    findings = [DETECTOR.scan({"to": "ops@bank.example", "body": make(source)}, ["CREDIT_CARD", "IL_ID"]) for _ in range(runs)]
    strong = sum(any(finding.evidence == "strong" for finding in found) for found in findings)
    assert strong <= most_strong * runs and sum(map(bool, findings)) - strong <= most_weak * runs


def cpu_ms(work):
    started = time.thread_time()
    work()
    return (time.thread_time() - started) * 1000


def test_a_warm_scan_of_a_long_text_takes_under_50_ms():
    """The limit is for a quiet computer. A fixed loop, timed in turn with the scan, shows how slow a busy one is."""
    detector = Detector()
    text = "The quarterly report covers 12 regions and 340 branches, ticket 4411, build " + "ab12" * 10 + ". "
    detector.scan({"body": text}, ["PII", "SECRET"])
    scans, loops = [], []
    for run in range(9):
        args = {"to": "ops@bank.example", "body": text * 30 + str(run)}
        scans.append(cpu_ms(lambda args=args: detector.scan(args, ["PII", "SECRET"])))
        loops.append(cpu_ms(lambda: sum(number * number for number in range(LOOP_OF_10_MS))))
    assert min(scans) < 5 * max(min(loops), 10), (scans, loops)
