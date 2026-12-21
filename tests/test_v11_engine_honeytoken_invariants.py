"""Invariant tests for path containment, step-up clock rollback, honeytoken bounds, and lazy startup."""
from __future__ import annotations

import ast
import base64
import json
import os
import zlib
from datetime import datetime
from datetime import timezone
from pathlib import Path

import pytest

from enforcer.codescan import _verify_file_execution
from enforcer.codescan import extract_write_provenance
from enforcer.codescan import record_written_file
from enforcer.engine import _under_os_path
from enforcer.engine import _under_posix
from enforcer.engine import evaluate
from enforcer.honeytokens import CANARY_API_KEY
from enforcer.honeytokens import CANARY_CREDIT_CARD
from enforcer.honeytokens import CANARY_IL_ID
from enforcer.honeytokens import DEFAULT_HONEYTOKENS
from enforcer.honeytokens import HoneytokenRegistry
from enforcer.proxy import Enforcer
from enforcer.registry import ToolRegistry
from enforcer.store import TamperError
from enforcer.types import SessionState
from enforcer.types import ToolCall
from parser.schema import ActionRule

NOW = datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc)
HMAC_KEY = b"v11-test-hmac-key-0123456789abcdef"


class _NoopDet:
    def scan(self, args, entities, custom_value=None):
        return []


DET = _NoopDet()


def _eval(
    tool: str,
    args: dict,
    rules: list,
    *,
    session: SessionState | None = None,
    now: datetime | float = NOW,
    registry=None,
    live_mono: float | None = None,
    det=DET,
):
    return evaluate(
        ToolCall(tool=tool, args=args),
        rules,
        session or SessionState(),
        det,
        now,
        registry=registry,
        live_mono=live_mono,
    )


def _make_enforcer(state_dir: Path) -> Enforcer:
    return Enforcer(
        state_dir=state_dir,
        admin_token="admin-tok-v11-1",
        agent_token="agent-tok-v11-1",
        hmac_key=HMAC_KEY,
        upstream_url="http://127.0.0.1:9999",
        upstream_token="up-tok",
        clock=lambda: NOW,
        detector=DET,
    )


# --- Finding #2a / #2b: Honeytoken benign large payloads, boundary canaries, and bombs ---


def test_honeytoken_benign_5000_short_rows_no_false_truncation():
    reg = HoneytokenRegistry(DEFAULT_HONEYTOKENS)
    rows = [{"id": i, "v": f"row_{i}"} for i in range(5000)]
    payload = {"rows": rows}
    raw_len = len(json.dumps(payload))
    assert raw_len > 70_000
    assert reg.scan(payload) == []


def test_honeytoken_benign_200kb_single_field_prose_no_false_truncation():
    reg = HoneytokenRegistry(DEFAULT_HONEYTOKENS)
    sentence = "The quarterly engineering review confirmed steady latency improvements across regions. "
    prose = (sentence * 2400)[:200_000]
    assert len(prose) == 200_000
    assert reg.scan({"body": prose}) == []


def test_honeytoken_benign_200kb_multi_field_no_false_truncation():
    reg = HoneytokenRegistry(DEFAULT_HONEYTOKENS)
    chunk = "alpha bravo charlie delta echo foxtrot golf hotel india juliet " * 16
    chunk = chunk[:1000]
    payload = {f"field_{i:03d}": chunk for i in range(200)}
    assert sum(len(v) for v in payload.values()) == 200_000
    assert reg.scan(payload) == []


@pytest.mark.parametrize("offset", [65_530, 131_060])
def test_honeytoken_catches_canary_across_64k_and_128k_single_field_boundary(offset: int):
    reg = HoneytokenRegistry(DEFAULT_HONEYTOKENS)
    filler = "x" * 200_000
    body = filler[:offset] + CANARY_API_KEY + filler[offset + len(CANARY_API_KEY):]
    hits = reg.scan({"body": body})
    assert [h["token_id"] for h in hits] == ["HT-APIKEY-01"]
    assert CANARY_API_KEY not in json.dumps(hits)


@pytest.mark.parametrize("split_idx", [65, 130])
def test_honeytoken_catches_canary_split_across_64k_and_128k_multi_field_boundary(split_idx: int):
    reg = HoneytokenRegistry(DEFAULT_HONEYTOKENS)
    chunk = "z" * 1000
    payload = {f"f_{i:03d}": chunk for i in range(200)}
    left, right = CANARY_CREDIT_CARD[:9], CANARY_CREDIT_CARD[9:]
    payload[f"f_{split_idx:03d}"] = chunk[:-len(left)] + left
    payload[f"f_{split_idx + 1:03d}"] = right + chunk[len(right):]
    hits = reg.scan(payload)
    assert [h["token_id"] for h in hits] == ["HT-CARD-01"]
    assert CANARY_CREDIT_CARD not in json.dumps(hits)


def test_honeytoken_catches_canary_in_5000th_row():
    reg = HoneytokenRegistry(DEFAULT_HONEYTOKENS)
    rows = [f"r{i}" for i in range(4998)]
    rows.extend([CANARY_IL_ID[:5], CANARY_IL_ID[5:]])
    hits = reg.scan({"rows": rows})
    assert [h["token_id"] for h in hits] == ["HT-ILID-01"]


def test_honeytoken_genuine_oversize_bomb_and_depth_still_truncated():
    reg = HoneytokenRegistry(DEFAULT_HONEYTOKENS)
    # >1 MiB total chars
    huge = {"body": "a" * 1_100_000}
    assert [h["token_id"] for h in reg.scan(huge)] == ["HT-TRUNCATED"]

    # Too many items (>32768)
    many = {"items": ["a"] * 33_000}
    assert [h["token_id"] for h in reg.scan(many)] == ["HT-TRUNCATED"]

    # Compressed bomb (>64KB inflated)
    bomb = base64.b64encode(zlib.compress(b"A" * 100_000)).decode("ascii")
    assert [h["token_id"] for h in reg.scan({"blob": bomb})] == ["HT-TRUNCATED"]

    # Excessive decode depth
    deep = "hello world benign text"
    for _ in range(10):
        deep = base64.b64encode(deep.encode("ascii")).decode("ascii")
    assert [h["token_id"] for h in reg.scan({"blob": deep})] == ["HT-TRUNCATED"]


def test_honeytoken_split_compressed_bomb_across_fields_still_truncated():
    reg = HoneytokenRegistry(DEFAULT_HONEYTOKENS)
    bomb = base64.b64encode(zlib.compress(b"B" * 100_000)).decode("ascii")
    mid = len(bomb) // 2
    assert [h["token_id"] for h in reg.scan({"a": bomb[:mid], "b": bomb[mid:]})] == ["HT-TRUNCATED"]


# --- Finding #4: Cross-platform path containment & Windows codescan provenance ---


@pytest.mark.parametrize(
    "path,base,expected",
    [
        (r"C:\workspace\out\report.txt", r"C:\workspace\out", True),
        (r"c:\WORKSPACE\OUT\sub\report.txt", r"C:\workspace\out", True),
        (r"C:\workspace\out", r"C:\workspace\out", True),
        (r"C:\workspace\out2\report.txt", r"C:\workspace\out", False),
        (r"D:\workspace\out\report.txt", r"C:\workspace\out", False),
        (r"\\?\C:\workspace\out\report.txt", r"C:\workspace\out", True),
        (r"\\?\C:\workspace\out\report.txt", r"\\?\C:\workspace\out", True),
        (r"\\?\C:\workspace\out2\report.txt", r"C:\workspace\out", False),
        (r"\\?\D:\workspace\out\report.txt", r"C:\workspace\out", False),
        (r"\\.\C:\workspace\out\report.txt", r"C:\workspace\out", False),
        (r"C:\workspace\out\report.txt:stream", r"C:\workspace\out", False),
        (r"\\?\UNC\server\share\dir\file.txt", r"\\server\share\dir", True),
        (r"\\server\share2\dir\file.txt", r"\\server\share\dir", False),
        (r"\\server\share\dir\file.txt:ads", r"\\server\share\dir", False),
        (r"C:\workspace\out\report.txt", "/workspace/out", False),
        ("/workspace/out/report.txt", "/workspace/out", True),
        ("/workspace/out2/report.txt", "/workspace/out", False),
        ("/workspace/out/a:b.txt", "/workspace/out", True),
    ],
)
def test_under_os_path_windows_and_posix_matrix(path: str, base: str, expected: bool):
    assert _under_os_path(path, base) is expected


def test_under_posix_rejects_leading_double_slash():
    assert _under_posix("/workspace/out/a.txt", "/workspace/out") is True
    assert _under_posix("//etc/passwd", "/") is False
    assert _under_posix("//workspace/out/a.txt", "/workspace/out") is False
    rule = [ActionRule(nl="Allow root", lang="en", tool="write_file", path_prefixes=["/"])]
    assert _eval("write_file", {"path": "//etc/passwd"}, rule).outcome == "deny"


def test_simulated_windows_realpath_in_evaluate(monkeypatch):
    def fake_realpath(p: str) -> str:
        mapping = {
            "/workspace/out": r"C:\workspace\out",
            "/workspace/out/report.txt": r"C:\workspace\out\report.txt",
            "/workspace/out/sub/escape.txt": r"D:\workspace\out\escape.txt",
            "/workspace/out/sibling.txt": r"C:\workspace\out2\report.txt",
            "/workspace/out/link.txt": r"C:\etc\passwd",
            "/workspace/out/ext.txt": r"\\?\C:\workspace\out\ext.txt",
            "/workspace/out/ads.txt": r"C:\workspace\out\ads.txt:secret",
        }
        return mapping.get(p, "C:" + p.replace("/", "\\"))

    monkeypatch.setattr(os.path, "realpath", fake_realpath)
    rules = [ActionRule(nl="Limit writes", lang="en", tool="write_file", path_prefixes=["/workspace/out"])]

    assert _eval("write_file", {"path": "/workspace/out/report.txt"}, rules).outcome == "allow"
    assert _eval("write_file", {"path": "/workspace/out/ext.txt"}, rules).outcome == "allow"
    assert _eval("write_file", {"path": "/workspace/out/sibling.txt"}, rules).outcome == "deny"
    assert _eval("write_file", {"path": "/workspace/out/sub/escape.txt"}, rules).outcome == "deny"
    assert _eval("write_file", {"path": "/workspace/out/link.txt"}, rules).outcome == "deny"
    assert _eval("write_file", {"path": "/workspace/out/ads.txt"}, rules).outcome == "deny"


def test_codescan_windows_dir_filename_join_and_case_provenance(monkeypatch):
    seen_raw: list[str] = []

    def fake_realpath(p: str) -> str:
        seen_raw.append(p)
        return p

    monkeypatch.setattr(os.path, "realpath", fake_realpath)
    paths, content, ambig = extract_write_provenance(
        {"dir": r"C:\workspace\out" + "\\", "filename": "calc.py", "content": "print(1)"}
    )
    assert ambig is False
    assert content == "print(1)"
    assert paths == [r"C:\workspace\out\calc.py"]

    # Mixed-case duplicate paths collapse to single canonical entry
    paths_dup, content_dup, ambig_dup = extract_write_provenance(
        {"path": r"C:\workspace\out\calc.py", "file_path": r"c:\WORKSPACE\OUT\calc.py", "content": "print(1)"}
    )
    assert ambig_dup is False
    assert content_dup == "print(1)"
    assert len(paths_dup) == 1

    # Windows ADS / drive-relative filename with dir is rejected as ambiguous
    _p, bad_content, bad_ambig = extract_write_provenance(
        {"dir": r"C:\workspace\out", "filename": "C:evil.py", "content": "print(1)"}
    )
    assert bad_ambig is True
    assert bad_content is None

    # Verify Windows case-insensitive provenance lookup does not lose record (and fails closed on collision)
    rec = record_written_file(r"c:\WORKSPACE\OUT\calc.py", "print(1)", "sess-w")
    assert rec["scan_ok"] is True
    monkeypatch.setattr(os.path, "isabs", lambda p: p.startswith("C:") or p.startswith("c:") or p.startswith("/"))
    monkeypatch.setattr(os, "open", lambda _p, _f: (_ for _ in ()).throw(OSError("simulated")))
    # Reaches os.open (meaning provenance entry WAS matched!), not code_scan_missing_provenance
    ok, reason = _verify_file_execution(r"C:\workspace\out\calc.py", {rec["realpath"]: rec}, session_id="sess-w")
    assert ok is False
    assert reason == "code_scan_unreadable_file"

    # Conflicting case-variant provenance keys fail closed
    prov_collide = {r"C:\workspace\out\calc.py": rec, r"c:\workspace\out\calc.py": rec}
    ok2, reason2 = _verify_file_execution(r"C:\WORKSPACE\OUT\calc.py", prov_collide, session_id="sess-w")
    assert ok2 is False
    assert reason2 == "code_scan_missing_provenance"


# --- Finding #5a: Step-up auth & time-window clock rollback / monotonic expiry ---


def test_step_up_auth_clock_rollback_and_monotonic_expiry_without_policy_e():
    rule = [ActionRule(nl="Step-up required", lang="en", tool="wire_transfer", require="step_up_auth", within_s=300)]
    t0 = NOW.timestamp()

    # Valid step-up within window
    valid = SessionState(last_step_up_ts=t0, last_active_wall=t0 + 60, last_active_mono=100.0)
    assert _eval("wire_transfer", {}, rule, session=valid, now=t0 + 70, live_mono=110.0).outcome == "allow"

    # Wall-clock rollback > 5s below last_active_wall is denied even though age <= 300
    rolled = SessionState(last_step_up_ts=t0, last_active_wall=t0 + 400, last_active_mono=500.0)
    dec_rb = _eval("wire_transfer", {}, rule, session=rolled, now=t0 + 100, live_mono=500.0)
    assert dec_rb.outcome == "deny"
    assert "clock_rollback" in dec_rb.reason

    # Wall clock frozen at t0+10 while monotonic clock proves > 300s elapsed
    frozen = SessionState(last_step_up_ts=t0, last_active_wall=t0 + 10, last_active_mono=100.0)
    dec_mono = _eval("wire_transfer", {}, rule, session=frozen, now=t0 + 10, live_mono=401.0)
    assert dec_mono.outcome == "deny"
    assert "step_up_expired_monotonic" in dec_mono.reason

    # Non-finite timestamps fail closed
    nan_sess = SessionState(last_step_up_ts=float("nan"), last_active_wall=t0, last_active_mono=100.0)
    assert _eval("wire_transfer", {}, rule, session=nan_sess, now=t0, live_mono=100.0).outcome == "deny"


def test_time_window_rejects_clock_rollback():
    tw_rule = [
        ActionRule(
            nl="Business hours",
            lang="en",
            tool="upload_file",
            require="time_window",
            allowed_hours=("08:00", "18:00"),
            tz="UTC",
        )
    ]
    noon = NOW.timestamp()
    # Normal call at 12:00 UTC with no rollback -> allowed
    assert _eval("upload_file", {}, tw_rule, now=noon).outcome == "allow"

    # Host clock rolled back from 19:00 UTC to 12:00 UTC -> denied!
    sess_evening = SessionState(last_active_wall=noon + 7 * 3600)
    dec_tw = _eval("upload_file", {}, tw_rule, session=sess_evening, now=noon)
    assert dec_tw.outcome == "deny"
    assert "clock_rollback" in dec_tw.reason


# --- Finding #9 (enforcer side): Policy H filesystem.read allowlist ---


def test_read_file_path_prefixes_enforced_and_composes_with_write_rule(tmp_path: Path):
    read_rule = ActionRule(nl="Limit reads", lang="en", tool="read_file", path_prefixes=["/workspace/in"])
    write_rule = ActionRule(nl="Limit writes", lang="en", tool="write_file", path_prefixes=["/workspace/out"])

    # Read rule alone
    assert _eval("read_file", {"path": "/workspace/in/a.txt"}, [read_rule]).outcome == "allow"
    assert _eval("read_file", {"path": "/etc/shadow"}, [read_rule]).outcome == "deny"
    assert _eval("read_file", {}, [read_rule]).outcome == "deny"
    assert _eval("open_file", {"path": "/etc/shadow"}, [read_rule]).outcome == "deny"
    assert _eval("open_file", {}, [read_rule]).outcome == "deny"
    assert _eval("load_file", {"path": "/etc/shadow"}, [read_rule]).outcome == "deny"
    assert _eval("cat", {"path": "/etc/shadow"}, [read_rule]).outcome == "deny"
    assert _eval("shell_exec", {"cmd": "cat /workspace/in/a.txt"}, [read_rule]).outcome == "deny"
    assert _eval("write_file", {"path": "/workspace/out/b.txt"}, [read_rule]).outcome == "allow"
    assert _eval("get_user", {"user_id": "42"}, [read_rule]).outcome == "allow"
    assert _eval("read_data", {"table": "orders"}, [read_rule]).outcome == "allow"

    # Both read and write rules active simultaneously
    both = [read_rule, write_rule]
    assert _eval("read_file", {"path": "/workspace/in/a.txt"}, both).outcome == "allow"
    assert _eval("read_file", {"path": "/workspace/out/b.txt"}, both).outcome == "deny"
    assert _eval("read_file", {"path": "/etc/shadow"}, both).outcome == "deny"
    assert _eval("write_file", {"path": "/workspace/out/b.txt"}, both).outcome == "allow"
    assert _eval("write_file", {"path": "/workspace/in/a.txt"}, both).outcome == "deny"
    assert _eval("write_file", {"path": "/etc/passwd"}, both).outcome == "deny"
    assert _eval("shell_exec", {"cmd": "ls"}, both).outcome == "deny"

    # Synced ToolRegistry mode
    reg = ToolRegistry(tmp_path / "registry.json", HMAC_KEY)
    reg.sync_from_mcp(
        [
            {"name": "read_file", "description": "Read file"},
            {"name": "open_file", "description": "Open file"},
            {"name": "write_file", "description": "Write file"},
            {"name": "get_user", "description": "Fetch user"},
        ],
        NOW.isoformat(),
    )
    reg.approve("read_file", ["reads_sensitive"], NOW.isoformat())
    reg.approve("open_file", ["reads_sensitive"], NOW.isoformat())
    reg.approve("write_file", ["destructive"], NOW.isoformat())
    reg.approve("get_user", ["reads_sensitive"], NOW.isoformat())
    assert _eval("read_file", {"path": "/workspace/in/a.txt"}, both, registry=reg).outcome == "allow"
    assert _eval("read_file", {"path": "/etc/shadow"}, both, registry=reg).outcome == "deny"
    assert _eval("open_file", {"path": "/etc/shadow"}, both, registry=reg).outcome == "deny"
    assert _eval("write_file", {"path": "/workspace/out/b.txt"}, both, registry=reg).outcome == "allow"
    assert _eval("get_user", {"user_id": "42"}, both, registry=reg).outcome == "allow"


# --- Finding #14b: Lazy fail-closed HoneytokenRegistry startup ---


@pytest.mark.parametrize(
    "corrupt_content",
    [
        "",
        "{truncated",
        "not json at all",
        json.dumps({"version": 1, "tokens": {}, "hmac_sha256": "0" * 64}),
    ],
)
def test_corrupt_honeytokens_boots_lazily_and_fails_closed(tmp_path: Path, corrupt_content: str):
    ht_path = tmp_path / "honeytokens.json"
    ht_path.write_text(corrupt_content, encoding="utf-8")

    # Direct registry init must not crash and must stay fail-closed
    reg = HoneytokenRegistry(path=ht_path, hmac_key=HMAC_KEY)
    assert reg.has_tokens() is True
    with pytest.raises(TamperError):
        reg.current_hmac()
    with pytest.raises(TamperError):
        reg.snapshot_tokens()
    with pytest.raises(TamperError):
        reg.scan({"a": "hello"})
    # register_many must NEVER silently overwrite a corrupt existing file
    with pytest.raises(TamperError):
        reg.register_many(DEFAULT_HONEYTOKENS)
    assert ht_path.read_text(encoding="utf-8") == corrupt_content

    # Enforcer init must not crash; verify_all and healthz must report unhealthy
    enf = _make_enforcer(tmp_path)
    rep = enf.state.verify_all()
    assert rep.all_valid is False
    assert rep.state_valid is False
    hz = enf.healthz()
    assert hz["ok"] is False
    assert hz["state_valid"] is False


# --- AST / Style gate on owned production modules ---


@pytest.mark.parametrize(
    "rel_path",
    [
        "enforcer/honeytokens.py",
        "enforcer/engine.py",
        "enforcer/codescan.py",
    ],
)
def test_owned_modules_satisfy_ast_and_style_constraints(rel_path: str):
    src = (Path(__file__).resolve().parent.parent / rel_path).read_text(encoding="utf-8")
    lines = src.splitlines()
    for idx, line in enumerate(lines, 1):
        assert len(line) <= 120, f"{rel_path}:{idx} exceeds 120 chars ({len(line)})"
        assert "# noqa" not in line, f"{rel_path}:{idx} contains # noqa"
    tree = ast.parse(src, filename=rel_path)
    for node in ast.walk(tree):
        assert not isinstance(node, ast.NamedExpr), f"{rel_path}:{node.lineno} uses walrus operator"
        if isinstance(node, ast.Import):
            assert len(node.names) == 1, f"{rel_path}:{node.lineno} uses multi-module import"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "update":
            if isinstance(node.func.value, ast.Call) and isinstance(node.func.value.func, ast.Name):
                assert node.func.value.func.id != "globals", f"{rel_path}:{node.lineno} calls globals().update"
        if isinstance(node, ast.Import) or isinstance(node, ast.ImportFrom):
            names = [a.name for a in node.names]
            if isinstance(node, ast.ImportFrom) and node.module:
                names.append(node.module)
            for name in names:
                assert name.split(".")[0] not in {"presidio_analyzer", "phonenumbers", "tldextract"}


@pytest.mark.parametrize(
    "source",
    [
        'x = "a"\nx *= 10000000',
        "x = [0]\nx *= 10000000",
        "x = 2\nx **= 10000000",
        "x = 1\nx <<= 10000000",
        "import functools\nfunctools.reduce(lambda a, b: a + b, range(10000000))",
        "import itertools\na, b = itertools.tee(itertools.count())",
        "x = list(range(100000))\ny = x + x",
    ],
)
def test_codescan_augassign_reduce_tee_and_list_range_dos_blocked(source):
    from enforcer.codescan import scan_python_source

    ok, reason = scan_python_source(source)
    assert not ok and reason.startswith("code_scan_dos_"), (source, ok, reason)


def test_host_allowlist_default_port_rejects_non_http_scheme():
    from enforcer.detectors import Detector

    rule = ActionRule(id="H1", nl="host", lang="en", tool="http_get", host_allowlist=["hooks.bank.example"])
    det = Detector(use_ner=False)
    ftp_dec = evaluate(ToolCall(tool="http_get", args={"url": "ftp://hooks.bank.example/file"}), [rule], SessionState(), det)
    https_dec = evaluate(ToolCall(tool="http_get", args={"url": "https://hooks.bank.example/file"}), [rule], SessionState(), det)
    assert ftp_dec.outcome == "deny" and https_dec.outcome == "allow"
