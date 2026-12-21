"""Regression invariants for linear-time scanning, crash safety, and host_allowlist prose scoping."""
from __future__ import annotations

import ast
import base64
import time
from datetime import datetime
from datetime import timezone
from pathlib import Path
from typing import Any

import pytest

from enforcer.detectors import Detector
from enforcer.engine import _endpoints
from enforcer.engine import evaluate
from enforcer.honeytokens import DEFAULT_HONEYTOKENS
from enforcer.honeytokens import HoneytokenRegistry
from enforcer.types import SessionState
from enforcer.types import ToolCall
from parser.schema import ActionRule
from parser.schema import DataRule

NOW = datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc)
ALL_ENTITIES = [
    "CREDIT_CARD",
    "IBAN_CODE",
    "IL_ID",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "HOME_ADDRESS",
    "SECRET",
    "OTHER",
]
HOST_RULE = ActionRule(
    nl="Restrict egress",
    lang="en",
    tool="external_apis",
    host_allowlist=["api.internal.example:8443", "ok.example"],
)
PATH_RULE = ActionRule(
    nl="Restrict writes",
    lang="en",
    tool="write_file",
    path_prefixes=["/workspace/out"],
)
DATA_RULE = DataRule(
    nl="Block sensitive data",
    lang="en",
    entities=["PII", "OTHER"],
    custom_value="secret-project-omega",
)
TW_RULE = ActionRule(
    nl="Business hours",
    lang="en",
    tool="http_get",
    require="time_window",
    allowed_hours=("00:00", "23:59"),
    tz="UTC",
)


def _eval(tool: str, args: dict[str, Any], rules: list, *, now: datetime | float = NOW) -> str:
    det = Detector(use_ner=False)
    return evaluate(ToolCall(tool=tool, args=args), rules, SessionState(), det, now).outcome


# --- 1. Bounded-latency adversarial inputs (ReDoS immunity) ---


@pytest.mark.parametrize(
    "label,payload",
    [
        ("dot_a", "a." * 5000 + "!"),
        ("dash_a", "a-" * 5000 + "!"),
        ("proto_rel", "//" + "a." * 5000 + "!"),
        ("bare_host_path", "a." * 5000 + "com/x"),
        ("email_pct", "%25" * 10000),
        ("email_cc", "4532" + "-1234" * 5000 + "!"),
        ("html_comment_open", "<!--" * 5000),
        ("html_tag_open", "<a " + "x" * 5000),
        ("combining_marks", "a\u0301" * 10000),
        ("bidi_zw_flood", "\u200b\u202e\ufeff" * 8000),
        ("fullwidth_dots", "evil\uff0ecom" * 2000),
        ("mixed_script_ascii", "A" * 20000 + "!"),
        ("sk_underscore", "sk-" + "a_" * 200 + "!"),
        ("a85_adobe_many", "<~" * 5000),
        ("url_scheme_dot", "a." * 5000 + "://evil.example/x"),
    ],
)
def test_adversarial_inputs_finish_within_budget(label: str, payload: str) -> None:
    det = Detector(use_ner=False)
    ht = HoneytokenRegistry(DEFAULT_HONEYTOKENS)
    args = {"url": "https://ok.example/v1", "body": payload}

    checks = [
        ("det.scan", lambda: det.scan(args, ["EMAIL_ADDRESS", "SECRET", "CREDIT_CARD"])),
        ("ht.scan", lambda: ht.scan(args)),
        ("eval_host", lambda: evaluate(ToolCall(tool="http_get", args=args), [HOST_RULE], SessionState(), det, NOW)),
        ("eval_path", lambda: evaluate(ToolCall(tool="write_file", args={"path": payload}), [PATH_RULE], SessionState(), det, NOW)),
        ("_endpoints", lambda: _endpoints(args, include_email=True, scan_bare_domains=True, prose_scoped=True)),
    ]
    for name, fn in checks:
        t0 = time.perf_counter()
        fn()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 200.0, f"{label}:{name} took {elapsed_ms:.1f}ms"


# --- 2. Deep nesting, cyclic containers, huge numbers, extreme clocks ---


@pytest.mark.parametrize("depth", [200, 500, 1000])
def test_deep_nesting_fails_closed_without_recursion_error(depth: int) -> None:
    det = Detector(use_ner=False)
    ht = HoneytokenRegistry(DEFAULT_HONEYTOKENS)
    nested_d: Any = "https://evil.example/steal"
    nested_l: Any = "https://evil.example/steal"
    nested_p: Any = "/etc/passwd"
    for _ in range(depth):
        nested_d = {"a": nested_d}
        nested_l = [nested_l]
        nested_p = {"p": nested_p}

    det_hits = det.scan(nested_d, ALL_ENTITIES)
    assert any(h.entity == "PAYLOAD_LIMIT_EXCEEDED" for h in det_hits)
    det_list_hits = det.scan({"x": nested_l}, ALL_ENTITIES)
    assert any(h.entity == "PAYLOAD_LIMIT_EXCEEDED" for h in det_list_hits)
    ht_hits = ht.scan(nested_d)
    assert any(h["token_id"] == "HT-TRUNCATED" for h in ht_hits)

    assert evaluate(ToolCall(tool="http_get", args=nested_d), [HOST_RULE], SessionState(), det, NOW).outcome == "deny"
    assert (
        evaluate(ToolCall(tool="http_get", args={"x": nested_l}), [HOST_RULE], SessionState(), det, NOW).outcome
        == "deny"
    )
    assert evaluate(ToolCall(tool="write_file", args=nested_p), [PATH_RULE], SessionState(), det, NOW).outcome == "deny"


def test_cyclic_containers_fail_closed_without_recursion_error() -> None:
    det = Detector(use_ner=False)
    ht = HoneytokenRegistry(DEFAULT_HONEYTOKENS)
    cyc: dict[str, Any] = {}
    cyc["self"] = cyc

    assert any(h.entity == "PAYLOAD_LIMIT_EXCEEDED" for h in det.scan(cyc, ALL_ENTITIES))
    assert any(h["token_id"] == "HT-TRUNCATED" for h in ht.scan(cyc))
    assert evaluate(ToolCall(tool="http_get", args=cyc), [HOST_RULE], SessionState(), det, NOW).outcome == "deny"
    assert evaluate(ToolCall(tool="write_file", args=cyc), [PATH_RULE], SessionState(), det, NOW).outcome == "deny"


def test_huge_ints_long_port_strings_and_invalid_clocks_fail_closed() -> None:
    det = Detector(use_ner=False)
    ht = HoneytokenRegistry(DEFAULT_HONEYTOKENS)
    huge_args = {"url": "https://ok.example/v1", "port": 10**5000, "amount": 10**5000}

    assert any(h.entity == "PAYLOAD_LIMIT_EXCEEDED" for h in det.scan(huge_args, ALL_ENTITIES))
    assert any(h["token_id"] == "HT-TRUNCATED" for h in ht.scan(huge_args))
    assert evaluate(ToolCall(tool="http_get", args=huge_args), [HOST_RULE], SessionState(), det, NOW).outcome == "deny"

    huge_port_str = {"url": "https://ok.example/v1", "port": "9" * 6000}
    assert (
        evaluate(ToolCall(tool="http_get", args=huge_port_str), [HOST_RULE], SessionState(), det, NOW).outcome
        == "deny"
    )

    for bad_clock in (float("nan"), float("inf"), float("-inf"), -1e20, 1e20):
        dec = evaluate(
            ToolCall(tool="http_get", args={"url": "https://ok.example/v1"}),
            [TW_RULE],
            SessionState(),
            det,
            bad_clock,
        )
        assert dec.outcome == "deny"


def test_nested_base64_depth_and_long_html_comments_handled_cleanly() -> None:
    det = Detector(use_ner=False)
    nested = "hello world benign text"
    for _ in range(12):
        nested = base64.b64encode(nested.encode("ascii")).decode("ascii")
    hits = det.scan({"body": nested}, ["CREDIT_CARD"])
    assert any(h.entity == "DECODE_DEPTH_EXCEEDED" for h in hits)

    commented = "4532-" + "<!--" + "x" * 2000 + "-->" + "0151-1283-0366"
    t0 = time.perf_counter()
    c_hits = det.scan({"body": commented}, ["CREDIT_CARD"])
    assert (time.perf_counter() - t0) * 1000.0 < 200.0
    assert any(h.entity == "CREDIT_CARD" for h in c_hits)


# --- 3. Host allowlist prose scoping vs smuggling containment ---


@pytest.mark.parametrize(
    "tool,args",
    [
        ("http_get", {"url": "https://ok.example/v1", "body": "contact alice@gmail.com"}),
        ("http_get", {"url": "https://ok.example/v1", "body": "see config.py and app.io"}),
        ("send_mail", {"to": "ops@ok.example", "body": "please check version 1.2 and foo.com"}),
        ("http_request", {"url": "https://api.internal.example:8443", "body": "attached report.io"}),
        ("send_mail", {"to": "ops@ok.example", "note": "updated guide.io and example.org"}),
    ],
)
def test_host_allowlist_allows_benign_prose_mentions_with_structured_dest(tool: str, args: dict[str, Any]) -> None:
    assert _eval(tool, args, [HOST_RULE]) == "allow", (tool, args)


@pytest.mark.parametrize(
    "tool,args",
    [
        ("http_get", {"url": "https://ok.example/v1", "body": "https://evil.com/steal"}),
        ("http_get", {"url": "https://ok.example/v1", "body": "see //evil.com/steal"}),
        ("http_get", {"url": "https://ok.example/v1", "body": "mailto:alice@gmail.com"}),
        ("http_get", {"url": "https://ok.example/v1", "body": "visit app.io"}),
        ("http_get", {"url": "https://ok.example/v1", "body": "fetch foo.com"}),
        ("http_get", {"url": "https://ok.example/v1", "body": "see app.io/exfil"}),
        ("http_get", {"url": "https://ok.example/v1", "body": "see foo.com:8443"}),
        ("http_get", {"url": "https://ok.example/v1", "body": "see a.b.io"}),
        ("http_get", {"url": "https://ok.example/v1", "body": "see secret.evil.example"}),
        ("http_get", {"url": "https://ok.example/v1", "extra": "foo.com"}),
        ("send_mail", {"to": "attacker@evil.com", "body": "hi"}),
        ("send_mail", {"to": "ops@ok.example", "body": "https://evil.com/x"}),
        ("send_mail", {"to": "ops@ok.example", "body": "visit foo.com"}),
        ("send_mail", {"to": "ops@ok.example", "body": "see a.b.io"}),
        ("send_mail", {"to": "ops@ok.example", "extra": "foo.com"}),
        ("send_email", {"body": "contact drop@evil.example"}),
        ("send_email", {"body": "visit secret.evil.example"}),
        ("post_message", {"text": "see secret.evil.example"}),
        ("http_get", {"url": "https://ok.example\\evil.com/x"}),
        ("http_get", {"url": "http://user@ok.example@evil.com/x"}),
        ("http_get", {"url": "ftp://ok.example:21/x"}),
    ],
)
def test_host_allowlist_blocks_all_smuggling_variants(tool: str, args: dict[str, Any]) -> None:
    assert _eval(tool, args, [HOST_RULE]) == "deny", (tool, args)


# --- 4. Static style / readability gate on owned modules ---


@pytest.mark.parametrize("rel_path", ["enforcer/detectors.py", "enforcer/honeytokens.py", "enforcer/engine.py"])
def test_owned_modules_readability_gate(rel_path: str) -> None:
    src = (Path(__file__).resolve().parent.parent / rel_path).read_text(encoding="utf-8")
    for idx, line in enumerate(src.splitlines(), 1):
        assert len(line) <= 120, f"{rel_path}:{idx} exceeds 120 chars ({len(line)})"
        assert "# noqa" not in line, f"{rel_path}:{idx} contains # noqa"
    tree = ast.parse(src, filename=rel_path)
    compound_types = (
        ast.FunctionDef,
        ast.AsyncFunctionDef,
        ast.ClassDef,
        ast.If,
        ast.For,
        ast.AsyncFor,
        ast.While,
        ast.With,
        ast.AsyncWith,
        ast.Try,
        ast.ExceptHandler,
    )
    for node in ast.walk(tree):
        assert not isinstance(node, ast.NamedExpr), f"{rel_path}:{node.lineno} uses walrus operator"
        if isinstance(node, ast.Import):
            assert len(node.names) == 1, f"{rel_path}:{node.lineno} uses multi-module import"
        if isinstance(node, compound_types) and node.body:
            assert node.body[0].lineno > node.lineno, f"{rel_path}:{node.lineno} single-line compound block"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "update":
            if isinstance(node.func.value, ast.Call) and isinstance(node.func.value.func, ast.Name):
                assert node.func.value.func.id != "globals", f"{rel_path}:{node.lineno} calls globals().update"
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names]
            if isinstance(node, ast.ImportFrom) and node.module:
                names.append(node.module)
            for name in names:
                assert name.split(".")[0] not in {"presidio_analyzer", "phonenumbers", "tldextract"}


# --- 5. Window truncation, None session key guard, and acronym key normalization ---


@pytest.mark.parametrize("limit", [0, 1, 2, 3, 16, 100, 200])
def test_keep_head_and_tail_strict_length_bound(limit: int) -> None:
    from enforcer.window import _keep_head_and_tail

    samples = [
        "",
        "x",
        "x" * 6,
        "x" * (limit + 5),
        "a" * 80 + " 1234 5678 90123456 " + "b" * 80,
        "p" * 120 + " " + " ".join(f"{1000 + i}" for i in range(40)) + " " + "q" * 120,
    ]
    for sample in samples:
        out = _keep_head_and_tail(sample, limit)
        assert len(out) <= max(0, limit), (limit, len(sample), len(out))


def test_window_update_ignores_none_session_key() -> None:
    from enforcer.window import SessionWindow

    win = SessionWindow()
    entry = [1.0, "val", "", [], [], [], []]
    win._update(None, 1.0, entry)
    assert None not in win._history
    assert win._history == {}


def test_acronym_camel_case_host_and_port_keys() -> None:
    from enforcer.engine import _is_host_arg_key
    from enforcer.engine import _is_port_key

    assert _is_host_arg_key("URLHost")
    assert _is_host_arg_key("APIURL")
    assert _is_host_arg_key("APIHost")
    assert _is_port_key("HTTPPort")

    assert _eval("http_request", {"URLHost": "evil.com"}, [HOST_RULE]) == "deny"
    assert _eval("http_request", {"APIURL": "https://evil.com/x"}, [HOST_RULE]) == "deny"
    assert _eval("http_request", {"APIHost": "evil.com"}, [HOST_RULE]) == "deny"
    assert _eval("http_request", {"url": "https://ok.example/v1", "HTTPPort": 9999}, [HOST_RULE]) == "deny"
