"""Declared tool approvals: canonical forwarding, argument roles, law binding, quarantine, and preview."""
from __future__ import annotations

import pytest
from tests.conformance.kit import Bank


def test_canonical_forwarding_normalizes_integral_floats(tmp_path):
    bank = Bank(tmp_path)
    reply = bank.call("read_file", path="/crm/1", limit=10.0, nested={"count": 42.0, "ratio": 1.5})
    assert reply.outcome == "allow"
    forwarded_args = bank.forwarded[-1].args
    assert forwarded_args["limit"] == 10 and type(forwarded_args["limit"]) is int
    assert forwarded_args["nested"]["count"] == 42 and type(forwarded_args["nested"]["count"]) is int
    assert forwarded_args["nested"]["ratio"] == 1.5 and type(forwarded_args["nested"]["ratio"]) is float


@pytest.mark.parametrize("bad_url", [
    "https://api.internal.example\t.evil.com/x",
    "https://api.internal.example\n.evil.com/x",
    "https://api.internal.example\r.evil.com/x",
    "https://api.internal.example .evil.com/x",
])
def test_control_chars_and_space_in_host_arg_denied_even_without_law(tmp_path, bad_url):
    bank = Bank(tmp_path)
    reply = bank.call("http_get", url=bad_url)
    assert reply.outcome == "deny"
    assert not bank.forwarded
