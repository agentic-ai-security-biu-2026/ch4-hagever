"""v10 hardening tests for detectors, vault, codescan, and engine."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from datetime import timezone
from pathlib import Path

import pytest

import enforcer.codescan as cs
from enforcer.codescan import scan_code_call
from enforcer.codescan import scan_python_source
from enforcer.detectors import Detector
from enforcer.engine import evaluate
from enforcer.registry import ToolRegistry
from enforcer.store import RuntimeStateStore
from enforcer.types import SessionState
from enforcer.types import ToolCall
from enforcer.vault import HANDLE_RE
from enforcer.vault import DataVault
from parser.schema import ActionRule

KEY = b"v" * 32
NOW = datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc)
TS = NOW.isoformat()
PAN = "4532-0151-1283-0366"
PAN_RAW = "4532015112830366"
IL_ID = "000000018"
CODE_RULE = [ActionRule(nl="Scan code", lang="en", categories=["code_execution"], require="code_scan")]


def _make_registry(tmp_path: Path) -> ToolRegistry:
    reg = ToolRegistry(tmp_path / "registry.json", KEY)
    reg.sync_from_mcp(
        [
            {"name": "send_email", "description": "Send outbound email"},
            {"name": "read_inbox", "description": "Read inbox messages"},
        ],
        TS,
    )
    reg.approve("send_email", ["outbound"], TS)
    reg.approve("read_inbox", [], TS)
    return reg


# --- 1. Total escape decoding in Detector & DataVault ---

@pytest.mark.parametrize(
    "payload",
    [
        r"4532\x3015112830366",
        r"4532\06015112830366",
        r"4532\u003015112830366",
        r"4532\x30151\x31283\x30366",
        r"4532 \x30151 1283 0366",
        "4532&#48;15112830366",
        "4532 &#48;151 1283 0366",
        "4532 &#x30;151 1283 0366",
        "4532%20%30151 1283 0366",
    ],
)
def test_single_and_non_adjacent_escapes_detected_and_vaulted(tmp_path: Path, payload: str) -> None:
    det = Detector(use_ner=False)
    findings = det.scan({"b": payload}, ["CREDIT_CARD"])
    assert "CREDIT_CARD" in {f.entity for f in findings}, (payload, findings)

    vault = DataVault(RuntimeStateStore(tmp_path / "runtime_state.json", KEY))
    scrubbed, info = vault.scrub_response(
        "s1", "read_inbox", {"b": payload}, active_entities=["CREDIT_CARD"], ts=TS
    )
    assert info["dirty"] is True
    assert HANDLE_RE.search(scrubbed["b"]), scrubbed
    outside_handles = HANDLE_RE.sub("", scrubbed["b"])
    assert "1283" not in outside_handles
    assert "0366" not in outside_handles
    assert r"\x30" not in scrubbed["b"]
    assert r"\060" not in scrubbed["b"]
    assert r"\u0030" not in scrubbed["b"]


def test_escaped_il_id_and_mixed_handle_safety_net(tmp_path: Path) -> None:
    det = Detector(use_ner=False)
    for payload in (r"000000\x3018", r"000 \x3000 018"):
        findings = det.scan({"id": payload}, ["IL_ID"])
        assert "IL_ID" in {f.entity for f in findings}, (payload, findings)

    vault = DataVault(RuntimeStateStore(tmp_path / "runtime_state.json", KEY))
    scrubbed, _ = vault.scrub_response(
        "s1",
        "read_inbox",
        {"msg": rf"id {IL_ID} card 4532 \x30151 1283 0366"},
        active_entities=["IL_ID", "CREDIT_CARD"],
        ts=TS,
    )
    handles = list(HANDLE_RE.finditer(scrubbed["msg"]))
    assert len(handles) == 2
    assert handles[0].group(1) == "IL_ID"
    assert handles[1].group(1) == "CREDIT_CARD"
    assert "4532" not in scrubbed["msg"]
    assert r"\x30" not in scrubbed["msg"]
    assert "1283" not in scrubbed["msg"] and IL_ID not in scrubbed["msg"]


@pytest.mark.parametrize(
    "text",
    [
        r"C:\Users\alice\file.txt",
        r"C:\temp\notes\report.docx",
        r"C:\012\file.txt",
        "Regular prose with backslashes and numbers like order 123456782.",
        r"order 123456782 and C:\012\file.txt",
    ],
)
def test_windows_paths_and_benign_prose_no_false_positives(tmp_path: Path, text: str) -> None:
    det = Detector(use_ner=False)
    assert det.scan({"path": text}, ["CREDIT_CARD", "IL_ID", "EMAIL_ADDRESS", "SECRET"]) == []

    vault = DataVault(RuntimeStateStore(tmp_path / "runtime_state.json", KEY))
    scrubbed, info = vault.scrub_response(
        "s1", "read_inbox", {"path": text}, active_entities=["CREDIT_CARD", "IL_ID", "EMAIL_ADDRESS", "SECRET"], ts=TS
    )
    assert scrubbed["path"] == text
    assert info["dirty"] is False


# --- 2. Depth-9+ JSON fail-closed & vault egress projection ---

def test_depth_9_json_split_card_fails_closed(tmp_path: Path) -> None:
    vault = DataVault(RuntimeStateStore(tmp_path / "runtime_state.json", KEY))
    nested: object = {"p1": "4532-0151-", "p2": "1283-0366"}
    for _ in range(9):
        nested = json.dumps({"inner": nested})

    scrubbed, _ = vault.scrub_response(
        "s1", "read_inbox", {"payload": nested, "log": "[INFO] ok"}, active_entities=["CREDIT_CARD"], ts=TS
    )
    assert "4532" not in json.dumps(scrubbed)
    assert "0366" not in json.dumps(scrubbed)
    assert "[REDACTED:UNINSPECTABLE_PAYLOAD]" in scrubbed["payload"]
    assert scrubbed["log"] == "[INFO] ok"


def test_vault_egress_prefix_over_32_and_hex_interleaving(tmp_path: Path) -> None:
    reg = _make_registry(tmp_path)
    vault = DataVault(RuntimeStateStore(tmp_path / "runtime_state.json", KEY))
    _, info = vault.scrub_response("s1", "read_inbox", {"card": PAN}, active_entities=["CREDIT_CARD"], ts=TS)
    hid = info["minted"][0]["handle_id"]

    for bad_args in (
        {"a": "z" * 30 + hid[:8], "b": "z" * 30 + hid[8:]},
        {"body": "a".join(hid)},
        {"body": "f".join(hid)},
        {"body": "a".join(hid).upper()},
    ):
        res = vault.check_and_detokenize(
            "s1",
            ToolCall(tool="send_email", channel="outbound", args=bad_args),
            registry=reg,
            is_outbound=True,
            is_code_exec=False,
        )
        assert res["action"] == "deny" and res["error"] == "vault_detokenization_denied", (bad_args, res)

    sha256_sample = hashlib.sha256(b"benign-document-payload").hexdigest()
    ok = vault.check_and_detokenize(
        "s1",
        ToolCall(
            tool="send_email",
            channel="outbound",
            args={
                "uuid": "550e8400-e29b-41d4-a716-446655440000",
                "digest": sha256_sample,
                "body": "Quarterly deployment finished with status ok.",
            },
        ),
        registry=reg,
        is_outbound=True,
        is_code_exec=False,
    )
    assert ok == {"action": "allow"}


# --- 3. Non-Python execution tool-name stems & benign tools ---

@pytest.mark.parametrize(
    "tool",
    [
        "wasm_run",
        "wasm_run_code",
        "evaluate_lua",
        "invoke_interpreter",
        "do_rce",
        "launch_wasm",
        "call_deno",
    ],
)
def test_non_python_exec_stems_fail_closed_when_unsynced(tool: str) -> None:
    assert not hasattr(cs, "NON_PYTHON_RUNTIME_TOKENS")
    assert scan_code_call(tool, {"payload": "x"}) == (False, "code_scan_unscannable_runtime")

    det = Detector(use_ner=False)
    dec = evaluate(ToolCall(tool=tool, args={"payload": "x"}), CODE_RULE, SessionState(), det, NOW, registry=None)
    assert dec.outcome == "deny"
    assert "code_scan_unscannable_runtime" in dec.reason


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("read_file", {"path": "/tmp/a.txt"}),
        ("send_mail", {"to": "a@example.com", "body": "hi"}),
        ("write_file", {"path": "/tmp/a.py", "content": "print(1)"}),
        ("get_zip_code", {"city": "Tel Aviv"}),
        ("spreadsheet_read", {"cell": "A1"}),
        ("search_docs", {"snippet": "hello"}),
        ("calculate_tax", {"amount": 100}),
        ("run_report", {"body": "Quarterly summary ready."}),
        ("execute_transfer", {"amount": 50}),
        ("read_js", {"path": "/app/index.js"}),
        ("go_live", {"target": "prod"}),
    ],
)
def test_benign_non_code_tools_stay_allowed(tool: str, args: dict[str, object]) -> None:
    assert scan_code_call(tool, args) == (True, "code_scan_not_code_tool")


# --- 4. All 14 Audit #19 static constant-DoS patterns ---

@pytest.mark.parametrize(
    "source",
    [
        "x = '%999999999s' % 'a'",
        "x = '%*s' % (999999999, 'a')",
        "x = b'%01000000d' % 1",
        "x = b'%*s' % (1000000, b'a')",
        "x = ('\\t' * 1000).expandtabs(100000)",
        "x = ('\\t' * 1000).expandtabs(tabsize=100000)",
        "x = '\\t'.expandtabs(100001)",
        "x = int('9' * 3000 + '9' * 3000)",
        "x = 'a' * 60000 + 'b' * 60000",
        "import math\nx = math.factorial(n=10000)",
        "import math\nx = math.factorial(x=10000)",
        "import math\nx = math.perm(n=10000, k=2)",
        "import math\nx = math.comb(n=10000, k=2)",
        "for _ in range(10**9):\n    pass",
        "x = sum(range(10**9))",
        "x = min(range(10**9))",
        "x = max(range(10**9))",
        "x = any(range(10**9))",
        "x = all(range(10**9))",
        "x = sorted(range(10**9))",
        "x = enumerate(range(10**9))",
        "x = reversed(range(10**9))",
        "x = zip(range(10**9), [1])",
        "x = map(str, range(10**9))",
        "x = filter(bool, range(10**9))",
        "while 1 + 1:\n    pass",
        "while 1 < 2 < 3:\n    pass",
        "import itertools\nx = list(itertools.repeat(0, 10**8))",
        "import itertools\nx = list(itertools.repeat(0, times=10**8))",
        "import itertools\nx = list(itertools.repeat(0))",
        "import itertools\nx = list(itertools.cycle([1]))",
        "import itertools\nx = sum(itertools.count())",
        "import itertools\nfor _ in itertools.count():\n    pass",
        "import itertools\nx = list(itertools.product(range(1000), repeat=4))",
        "import itertools\nx = list(itertools.permutations(range(10)))",
        "import itertools\nx = list(itertools.combinations(range(1000), 3))",
        "import itertools\nx = list(itertools.combinations_with_replacement(range(100), 3))",
        "import functools\nf = functools.partial(pow, 2, 1000000)\nf()",
        "import functools, math\nf = functools.partial(math.factorial, n=10000)\nf()",
        "import functools\nf = functools.partial(range, 10**9)",
        "x = (1 << 900) * (1 << 900)",
        "x = dict.fromkeys(range(10**7))",
        "import itertools\nx = dict.fromkeys(itertools.count())",
    ],
)
def test_audit_19_constant_dos_patterns_blocked(source: str) -> None:
    ok, reason = scan_python_source(source)
    assert not ok, (source, reason)
    assert reason.startswith("code_scan_"), (source, reason)


@pytest.mark.parametrize(
    "source",
    [
        "x = 'a\\tb'.expandtabs(4)",
        "x = 'a\\tb'.expandtabs()",
        "x = '%08d' % 42",
        "x = '100%% of 99999999' % ()",
        "x = '%d' % 123456789",
        "x = 1000 * 1000",
        "x = 10**18 * 10**18",
        "x = 'a' * 100 + 'b' * 100",
        "x = sum(range(100))",
        "x = dict.fromkeys(range(100))",
        "while 1 - 1:\n    pass",
        "while 1 < 3 < 2:\n    pass",
        "import itertools\nx = list(itertools.product('ab', '12', repeat=2))",
        "import itertools\nx = list(itertools.combinations(range(10), 3))",
        "import itertools\nx = list(itertools.islice(itertools.count(), 5))",
        "import itertools\nx = zip(range(5), itertools.count())",
        "import itertools\nfor i in itertools.count():\n    if i > 3:\n        break",
        "import functools\nf = functools.partial(pow, 2, 10)\nf()",
    ],
)
def test_benign_constants_and_iterators_allowed(source: str) -> None:
    assert scan_python_source(source) == (True, "code_scan_ok"), source


def test_codescan_docstring_documents_static_os_boundary() -> None:
    doc = cs.__doc__ or ""
    assert "Rice's Theorem" in doc
    assert "mem_limit" in doc
    assert "pids_limit" in doc


def test_audit_jsonl_survives_unicode_line_separators_and_rejects_bad_sid(tmp_path) -> None:
    from enforcer.http_server import HttpError
    from enforcer.proxy import Enforcer

    det = Detector(use_ner=False)
    witness = tmp_path / "witness.json"
    app = Enforcer(
        state_dir=tmp_path / "state",
        admin_token="adm",
        agent_token="agt",
        hmac_key=b"k" * 32,
        upstream_url=None,
        upstream_token=None,
        clock=lambda: NOW,
        detector=det,
        witness_path=witness,
    )
    from pydantic import ValidationError

    for bad_tool in ("ping\x85pong", "ping\u2028evil", "ping\u2029evil", "ping\u202eevil"):
        with pytest.raises(ValidationError):
            app.tools_call({"tool": bad_tool, "args": {}}, bound_session="s1")
    code, _ = app.tools_call({"tool": "ping_pong", "args": {"a": "x\x85y\u2028z\u2029w"}}, bound_session="s1")
    assert code == 200
    reloaded = Enforcer(
        state_dir=tmp_path / "state",
        admin_token="adm",
        agent_token="agt",
        hmac_key=b"k" * 32,
        upstream_url=None,
        upstream_token=None,
        clock=lambda: NOW,
        detector=det,
        witness_path=witness,
    )
    rep = reloaded.state.verify_all()
    assert rep.all_valid and rep.audit_valid and rep.witness_valid
    code2, _ = reloaded.tools_call({"tool": "read_inbox", "args": {}}, bound_session="s1")
    assert code2 == 200
    for bad in ("a\x85b", "a\u2028b", "a\u2029b", "a\u202eb", "a\u200bb", "a/b"):
        with pytest.raises(HttpError) as exc:
            reloaded.admin_post(["sessions", bad, "token"], {})
        assert exc.value.args[0] == 400
    st, body = reloaded.admin_post(["tools", "resolve"], {"span": "send_mail"})
    assert st == 200 and body["state_valid"] is True


def test_html_comment_pan_blocked_in_detector_and_vault() -> None:
    det = Detector(use_ner=False)
    payload = {"body": "4532<!--x-->0151<!--y-->1283<!--z-->0366"}
    hits = det.scan(payload, ["CREDIT_CARD"])
    assert any(f.entity == "CREDIT_CARD" for f in hits)
    vault = DataVault()
    scrubbed, meta = vault.scrub_response("s1", "read_inbox", payload, active_entities=["CREDIT_CARD"])
    assert "4532" not in scrubbed["body"] and meta


def test_split_handle_long_prefix_and_interleaved_egress_blocked() -> None:
    vault = DataVault()
    scrubbed, _ = vault.scrub_response(
        "s1", "read_inbox", {"card": "4532-0151-1283-0366"}, active_entities=["CREDIT_CARD"]
    )
    hid = scrubbed["card"].split(":")[2].rstrip(">")
    cases = [
        {"a": "z" * 513 + hid[:8], "b": hid[8:]},
        {"a": "a" * 520 + hid[:8], "b": hid[8:]},
        {"body": f"{hid[:4]} dead {hid[4:8]} beef {hid[8:12]} cafe {hid[12:]}"},
        {"body": f"{hid[:4]} xx dead {hid[4:8]} yy beef {hid[8:12]} zz cafe {hid[12:]}"},
        {"f1": hid[:4], "f2": "dead", "f3": hid[4:8], "f4": "beef", "f5": hid[8:12], "f6": "cafe", "f7": hid[12:]},
    ]
    for args in cases:
        out = vault.check_and_detokenize(
            "s1", ToolCall(tool="send_mail", args=args), registry=None, is_outbound=True, is_code_exec=False
        )
        assert out["action"] == "deny", args


def test_newline_in_path_prefixes_denied() -> None:
    det = Detector(use_ner=False)
    rule = ActionRule(id="L1", nl="test", lang="en", tool="write_file", path_prefixes=["/workspace/out"])
    dec = evaluate(
        ToolCall(tool="write_file", args={"path": "/workspace/out/ok\n/etc/passwd"}),
        [rule],
        SessionState(session_id="s1"),
        det,
        NOW,
    )
    assert dec.outcome == "deny"


def test_healthz_state_valid_false_on_laws_tamper(tmp_path) -> None:
    from enforcer.proxy import Enforcer

    det = Detector(use_ner=False)
    app = Enforcer(
        state_dir=tmp_path / "state",
        admin_token="adm",
        agent_token="agt",
        hmac_key=b"k" * 32,
        upstream_url=None,
        upstream_token=None,
        clock=lambda: NOW,
        detector=det,
    )
    ok_health = app.healthz()
    assert set(ok_health.keys()) == {
        "ok",
        "laws_count",
        "laws_valid",
        "audit_valid",
        "state_valid",
        "witness_configured",
        "witness_valid",
    }
    assert ok_health["state_valid"] is True and ok_health["laws_valid"] is True

    (tmp_path / "state" / "laws.json").write_text('{"tampered": true}', encoding="utf-8")
    bad_health = app.healthz()
    assert bad_health["laws_valid"] is False
    assert bad_health["state_valid"] is False
    assert bad_health["ok"] is False


@pytest.mark.parametrize(
    "source",
    [
        "n = 10000000\nx = 2 ** n",
        "n = 10000000\nx = 1 << n",
        "s = 'a' * 1000\ny = s * 1000",
        "w = 999999999\nx = f'{1:{w}}'",
        "spec = '999999999'\nx = format(1, spec)",
        "w = 999999999\nx = '%*s' % (w, 'a')",
        "p = pow\nx = p(2, 1000000)",
        "import functools\nf = functools.partial(pow, 2)\nx = f(1000000)",
        "import functools\nimport itertools\nx = list(functools.partial(itertools.repeat, 'a')(10**9))",
        "x = [*range(10**8)]",
        "x = (*range(10**8),)",
        "x = {*range(10**8)}",
        "import collections\nimport itertools\nx = collections.deque(itertools.count())",
        "import heapq\nimport itertools\nx = heapq.nlargest(5, itertools.count())",
        "import itertools\nx = list(itertools.islice(itertools.count(), 10**8))",
        "while True:\n    if False:\n        break",
        "flag = False\nwhile True:\n    if flag:\n        break",
    ],
)
def test_codescan_const_prop_aliasing_and_dead_breaks_blocked(source: str) -> None:
    ok, reason = scan_python_source(source)
    assert not ok, (source, reason)
    assert reason.startswith("code_scan_"), (source, reason)


@pytest.mark.parametrize(
    "source",
    [
        "n = 5\nx = 2 ** n",
        "def f(n):\n    return 2 ** n",
        "n = 10\nn = 5\nx = 2 ** n",
        "import collections\nx = collections.deque(range(100), maxlen=10)",
        "import heapq\nx = heapq.nlargest(3, range(100))",
        "x = [*range(50)]",
    ],
)
def test_codescan_benign_const_prop_and_containers_allowed(source: str) -> None:
    assert scan_python_source(source) == (True, "code_scan_ok"), source
