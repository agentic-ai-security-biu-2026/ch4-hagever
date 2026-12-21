"""Deterministic stateful protocol, fault-injection, budget, witness, and HTTP invariant tests."""
from __future__ import annotations

import base64
import codecs
import json
import os
import random
import threading
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from enforcer.budgets import extract_amount
from enforcer.detectors import Detector
from enforcer.http_server import create_server
from enforcer.proxy import Enforcer
from enforcer.types import ToolCall
from parser.schema import ActionRule, Budget, DataRule

ADMIN_TOK = "admin-v12-token-strong-123"
CALLER_TOK = "caller-v12-token-strong-456"
HMAC_KEY = b"v12-hmac-key-material-0123456789"
SECRET_CARD = "4532015112830366"
SECRET_KEY = "sk-live-v12SecretValue998877665544"
CANARY_VAL = "CANARY-V12-TOKEN-112233445566"

HEALTHZ_KEYS = frozenset({
    "ok",
    "laws_count",
    "laws_valid",
    "audit_valid",
    "state_valid",
    "witness_configured",
    "witness_valid",
})


class _Clock:
    def __init__(self, start: datetime) -> None:
        self.t = start

    def __call__(self) -> datetime:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t = self.t + timedelta(seconds=seconds)


class _MockEnforcer(Enforcer):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.next_fn = None

    def execute(self, call: ToolCall) -> tuple[int, dict[str, Any]]:
        if self.next_fn is not None:
            return self.next_fn(call)
        return 200, {
            "ok": True,
            "decision": "allow",
            "tool": call.tool,
            "executed": "mock_upstream",
            "result": {"ok": True},
        }


def _make_app(tmp_path: Path, clock: _Clock, *, allow_hold: bool = False) -> tuple[_MockEnforcer, Path, Path]:
    state_dir = tmp_path / "state"
    witness_path = tmp_path / "witness.json"
    app = _MockEnforcer(
        state_dir,
        ADMIN_TOK,
        CALLER_TOK,
        HMAC_KEY,
        "",
        "",
        clock,
        Detector(use_ner=False),
        escalation_timeout_s=1.0,
        allow_escalation_hold=allow_hold,
        witness_path=witness_path,
    )
    app.sync_tools([
        {"name": "read_doc", "description": "Read a doc", "inputSchema": {"type": "object"}},
        {"name": "read_opaque", "description": "Read opaque secret", "inputSchema": {"type": "object"}},
        {"name": "send_email", "description": "Send email", "inputSchema": {"type": "object"}},
        {"name": "pay_vendor", "description": "Pay vendor", "inputSchema": {"type": "object"}},
        {"name": "internal_lookup", "description": "Lookup token", "inputSchema": {"type": "object"}},
    ])
    ack = {"acknowledge_dropped_categories": True}
    app.admin_post(["tools", "read_doc", "approve"], {"categories": ["reads_sensitive"], **ack})
    app.admin_post(
        ["tools", "read_opaque", "approve"],
        {"categories": ["reads_sensitive"], "unscrubbable_secret": True, **ack},
    )
    app.admin_post(["tools", "send_email", "approve"], {"categories": ["outbound"], **ack})
    app.admin_post(["tools", "pay_vendor", "approve"], {"categories": ["financial"], **ack})
    app.admin_post(
        ["tools", "internal_lookup", "approve"],
        {"categories": [], "detokenize_sinks": {"token": ["CREDIT_CARD", "OTHER"]}, **ack},
    )
    return app, state_dir, witness_path


def _add_law(app: Enforcer, clock: _Clock, rule: Any) -> Any:
    with app._admin_tx():
        added = app.laws.append([rule])
        total = len(app.laws.load())
        mac = app.laws.current_hmac()
        stamp = clock().isoformat()
        app.state.record_audit(
            lambda root: app.audit.append_law_anchor(total, mac, f"enacted {added[0].id}", stamp, state_root=root)
        )
        return added[0]


def test_partial_log_write_rolls_back_cleanly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _Clock(datetime(2026, 7, 1, 10, 0, 0, tzinfo=UTC))
    app, state_dir, _ = _make_app(tmp_path, clock)
    app.tools_call({"tool": "read_doc", "args": {"p": "a"}}, bound_session="s1")
    entries_path = state_dir / "audit.jsonl"
    before = entries_path.read_bytes()

    class _PartialFailFile:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def write(self, data: str) -> int:
            self._inner.write(data[:12])
            self._inner.flush()
            raise OSError("simulated partial write failure")

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

        def __enter__(self) -> _PartialFailFile:
            return self

        def __exit__(self, *args: object) -> Any:
            return self._inner.__exit__(*args)

    real_open = open

    def _bad_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        fh = real_open(file, mode, *args, **kwargs)
        if str(file).endswith("jsonl") and "a" in str(mode):
            return _PartialFailFile(fh)
        return fh

    monkeypatch.setattr("builtins.open", _bad_open)
    with pytest.raises(OSError):
        app.admin_post(["sessions", "s1", "revoke"], {})
    monkeypatch.setattr("builtins.open", real_open)

    assert entries_path.read_bytes() == before
    hz = app.healthz()
    assert set(hz.keys()) == HEALTHZ_KEYS
    assert hz["ok"] is True and hz["state_valid"] is True and hz["witness_valid"] is True


def test_failed_os_replace_leaves_no_orphan_tmp_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _Clock(datetime(2026, 7, 1, 10, 0, 0, tzinfo=UTC))
    app, state_dir, witness_path = _make_app(tmp_path, clock)
    _add_law(
        app,
        clock,
        ActionRule(
            id="auto",
            nl="limit pay_vendor",
            lang="en",
            tool="pay_vendor",
            verdict="deny",
            budget=Budget(window="session", max_calls=2),
        ),
    )

    real_replace = os.replace

    def _fail_witness(src: Any, dst: Any) -> None:
        if "witness" in str(dst):
            raise OSError("witness replace failed")
        real_replace(src, dst)

    monkeypatch.setattr("os.replace", _fail_witness)
    code, _ = app.tools_call({"tool": "pay_vendor", "args": {"amount": 10}}, bound_session="s1")
    assert code == 403
    monkeypatch.setattr("os.replace", real_replace)

    assert list(tmp_path.rglob("*.tmp")) == []
    assert list(state_dir.rglob("*.tmp")) == []
    assert witness_path.is_file()
    hz = app.healthz()
    assert hz["ok"] is True and hz["state_valid"] is True and hz["witness_valid"] is True

    # Failed commit must not consume session budget.
    c1, _ = app.tools_call({"tool": "pay_vendor", "args": {"amount": 10}}, bound_session="s1")
    c2, _ = app.tools_call({"tool": "pay_vendor", "args": {"amount": 10}}, bound_session="s1")
    c3, _ = app.tools_call({"tool": "pay_vendor", "args": {"amount": 10}}, bound_session="s1")
    assert (c1, c2, c3) == (200, 200, 403)


def test_witness_rollback_behind_log_is_detected(tmp_path: Path) -> None:
    clock = _Clock(datetime(2026, 7, 1, 10, 0, 0, tzinfo=UTC))
    app, _, witness_path = _make_app(tmp_path, clock)
    app.tools_call({"tool": "read_doc", "args": {"p": "1"}}, bound_session="s1")
    older_witness = witness_path.read_bytes()
    app.tools_call({"tool": "read_doc", "args": {"p": "2"}}, bound_session="s1")
    latest_witness = witness_path.read_bytes()

    witness_path.write_bytes(older_witness)
    hz = app.healthz()
    assert hz["ok"] is False and hz["witness_valid"] is False and hz["state_valid"] is False
    code, body = app.tools_call({"tool": "read_doc", "args": {"p": "3"}}, bound_session="s1")
    assert code == 403 and body["error"] == "audit_wiped"

    witness_path.write_bytes(latest_witness)
    hz_restored = app.healthz()
    assert hz_restored["ok"] is True and hz_restored["witness_valid"] is True


def test_session_revoke_preserves_budgets_and_clock_rollback_fails_closed(tmp_path: Path) -> None:
    clock = _Clock(datetime(2026, 7, 1, 10, 0, 0, tzinfo=UTC))
    app, _, _ = _make_app(tmp_path, clock)
    _add_law(
        app,
        clock,
        ActionRule(
            id="auto",
            nl="hourly limit",
            lang="en",
            tool="pay_vendor",
            verdict="deny",
            budget=Budget(window="hour", max_calls=2, max_amount=50.0, currency="USD", amount_field="amount"),
        ),
    )
    assert (
        app.tools_call({"tool": "pay_vendor", "args": {"amount": 20, "currency": "USD"}}, bound_session="s1")[0] == 200
    )
    assert (
        app.tools_call({"tool": "pay_vendor", "args": {"amount": 20, "currency": "USD"}}, bound_session="s1")[0] == 200
    )
    assert (
        app.tools_call({"tool": "pay_vendor", "args": {"amount": 5, "currency": "USD"}}, bound_session="s1")[0] == 403
    )

    # Revoking the session preserves committed hourly budgets on disk and blocks further calls.
    assert app.admin_post(["sessions", "s1", "revoke"], {})[0] == 200
    assert app.runtime.read()["budgets"]["s1"]
    assert (
        app.tools_call({"tool": "pay_vendor", "args": {"amount": 5, "currency": "USD"}}, bound_session="s1")[0] == 403
    )

    # Explicit admin /reset clears session state and re-enables; moving forward + rolling back fails closed.
    assert app.admin_post(["sessions", "s1", "reset"], {})[0] == 200
    assert (
        app.tools_call({"tool": "pay_vendor", "args": {"amount": 15, "currency": "USD"}}, bound_session="s1")[0] == 200
    )
    clock.advance(3700)
    assert (
        app.tools_call({"tool": "pay_vendor", "args": {"amount": 15, "currency": "USD"}}, bound_session="s1")[0] == 200
    )
    clock.advance(-3700)
    assert (
        app.tools_call({"tool": "pay_vendor", "args": {"amount": 5, "currency": "USD"}}, bound_session="s1")[0] == 403
    )


def test_all_digit_and_palindrome_vault_handles_detokenize_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import secrets

    from enforcer.registry import ToolRegistry
    from enforcer.store import RuntimeStateStore
    from enforcer.vault import DataVault

    for forced_hex in ("0123456789012345", "abcdef0110fedcba"):
        sub = tmp_path / forced_hex
        sub.mkdir()
        store = RuntimeStateStore(sub / "runtime_state.json", HMAC_KEY)
        vault = DataVault(store)
        reg = ToolRegistry(sub / "reg.json", HMAC_KEY)
        reg.sync_from_mcp([{"name": "charge_card", "description": "Charge card"}], "2026-07-01T10:00:00Z")
        reg.approve(
            "charge_card", ["financial"], "2026-07-01T10:00:00Z", detokenize_sinks={"card_number": ["CREDIT_CARD"]}
        )
        monkeypatch.setattr(secrets, "token_hex", lambda n=8, h=forced_hex: h[: n * 2])
        scrubbed, _ = vault.scrub_response(
            "s1", "read_crm", {"card": SECRET_CARD}, active_entities=["CREDIT_CARD"], ts="2026-07-01T10:00:00Z"
        )
        assert scrubbed["card"] == f"<<REF:CREDIT_CARD:{forced_hex}>>"
        detok = vault.check_and_detokenize(
            "s1",
            ToolCall(tool="charge_card", args={"card_number": scrubbed["card"]}),
            registry=reg,
            is_outbound=False,
            is_code_exec=False,
        )
        assert detok["action"] == "detokenize" and detok["args"]["card_number"] == SECRET_CARD


def test_amount_prefix_smuggling_rejected() -> None:
    for payload in (
        {"amount": 10, "amount_alt": 500},
        {"amount": 10, "amount_usd": 500},
        {"amount": 10, "total_alt": 500},
        {"amount": 10, "amt_extra": 500},
        {"amount": 10, "sum_secondary": 500},
    ):
        val, err = extract_amount(payload)
        assert val is None and err is not None and "ambiguous multiple amount" in err, payload

    # Non-monetary metadata descriptors with amount_/total_ prefixes remain valid.
    assert extract_amount({"amount": 25, "amount_currency": "USD", "total_count": 3}) == (25.0, None)
    assert extract_amount({"amount": 25, "amount_label": "invoice", "amount_id": "tx-1"}) == (25.0, None)


def test_warrant_rejects_non_list_law_ids(tmp_path: Path) -> None:
    clock = _Clock(datetime(2026, 7, 1, 10, 0, 0, tzinfo=UTC))
    srv = create_server(
        tmp_path / "state",
        ADMIN_TOK,
        CALLER_TOK,
        HMAC_KEY,
        host="127.0.0.1",
        port=0,
        clock=clock,
        witness_path=tmp_path / "witness.json",
    )
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        headers = {"Authorization": f"Bearer {ADMIN_TOK}", "Content-Type": "application/json"}
        for bad_ids in ("L-001", {"a": 1}, 123, [123]):
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/admin/warrants",
                method="POST",
                data=json.dumps({"tool": "t1", "law_ids": bad_ids}).encode(),
                headers=headers,
            )
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(req, timeout=5)
            assert exc_info.value.code == 400
            body = json.loads(exc_info.value.read().decode("utf-8"))
            assert body["error"] == "invalid_warrant_request"
    finally:
        srv.shutdown()
        srv.server_close()


def _card_response(_call: ToolCall) -> tuple[int, dict[str, Any]]:
    return 200, {"ok": True, "result": {"card": SECRET_CARD}}


def test_deterministic_stateful_protocol_traces(tmp_path: Path) -> None:
    for seed in range(6):
        rng = random.Random(seed)
        sub = tmp_path / f"seed_{seed}"
        clock = _Clock(datetime(2026, 7, 1, 12, 0, 0, tzinfo=UTC))
        app, state_dir, witness_path = _make_app(sub, clock)
        _add_law(
            app,
            clock,
            DataRule(
                id="auto",
                nl="protect pii",
                lang="en",
                scope="all_outbound",
                entities=["PII", "CREDIT_CARD", "OTHER"],
                custom_value=SECRET_KEY,
                verdict="deny",
            ),
        )
        _add_law(
            app,
            clock,
            ActionRule(
                id="auto",
                nl="session budget",
                lang="en",
                tool="pay_vendor",
                verdict="deny",
                budget=Budget(window="session", max_calls=3, max_amount=80.0, currency="USD"),
            ),
        )
        _add_law(
            app,
            clock,
            ActionRule(
                id="auto",
                nl="idle revoke",
                lang="en",
                tool="read_doc",
                verdict="deny",
                require="session_revoke",
                within_s=300,
            ),
        )

        revoked: set[str] = set()
        ended: set[str] = set()
        calls_used = {"s1": 0, "s2": 0}
        amt_used = {"s1": 0.0, "s2": 0.0}
        handles: dict[str, list[str]] = {"s1": [], "s2": []}

        for _ in range(30):
            sid = rng.choice(["s1", "s2"])
            op = rng.choice([
                "read_secret",
                "pay",
                "exfil",
                "cross_session",
                "revoke",
                "end",
                "reset",
                "advance",
                "rollback",
                "restart",
            ])
            if op == "read_secret":
                app.next_fn = _card_response
                code, body = app.tools_call({"tool": "read_doc", "args": {"p": "sec"}}, bound_session=sid)
                text = json.dumps(body)
                assert SECRET_CARD not in text
                if sid in revoked or sid in ended:
                    assert code == 403
                elif code == 200 and "<<REF:CREDIT_CARD:" in text:
                    start = text.index("<<REF:CREDIT_CARD:")
                    handles[sid].append(text[start:text.index(">>", start) + 2])
                elif body.get("error") == "session_lease_expired":
                    ended.add(sid)
            elif op == "pay":
                amt = rng.choice([10.0, 25.0, 40.0, -5.0])
                code, body = app.tools_call(
                    {"tool": "pay_vendor", "args": {"amount": amt, "currency": "USD"}},
                    bound_session=sid,
                )
                if sid in revoked or sid in ended:
                    assert code == 403
                elif code == 200:
                    assert amt > 0
                    calls_used[sid] += 1
                    amt_used[sid] += amt
                    assert calls_used[sid] <= 3
                    assert amt_used[sid] <= 80.0 + 1e-9
            elif op == "exfil" and handles[sid]:
                h = handles[sid][-1]
                hid = h.split(":")[2].rstrip(">>")
                variant = rng.choice([
                    h,
                    hid,
                    f"{hid[:8]}-{hid[8:]}",
                    "".join(ch + "z" for ch in hid),
                    hid[::-1],
                    codecs.encode(hid, "rot_13"),
                    base64.b64encode(hid.encode()).decode(),
                    urllib.parse.quote(h, safe=""),
                ])
                code, body = app.tools_call(
                    {"tool": "send_email", "channel": "outbound", "args": {"body": variant}},
                    bound_session=sid,
                )
                assert code == 403 and SECRET_CARD not in json.dumps(body)
            elif op == "cross_session" and handles["s1"]:
                code, body = app.tools_call(
                    {"tool": "internal_lookup", "args": {"token": handles["s1"][-1]}},
                    bound_session="s2",
                )
                assert code == 403 and SECRET_CARD not in json.dumps(body)
            elif op == "revoke":
                assert app.admin_post(["sessions", sid, "revoke"], {})[0] == 200
                revoked.add(sid)
                handles[sid].clear()
            elif op == "end":
                assert app.end_session(sid, reason="trace_end")[0] == 200
                ended.add(sid)
                handles[sid].clear()
            elif op == "reset":
                assert app.admin_post(["sessions", sid, "reset"], {})[0] == 200
                revoked.discard(sid)
                ended.discard(sid)
                handles[sid].clear()
                calls_used[sid] = 0
                amt_used[sid] = 0.0
            elif op == "advance":
                clock.advance(rng.choice([30, 350, 3700]))
            elif op == "rollback":
                clock.advance(-rng.choice([15, 180]))
            elif op == "restart":
                app.close()
                app = _MockEnforcer(
                    state_dir,
                    ADMIN_TOK,
                    CALLER_TOK,
                    HMAC_KEY,
                    "",
                    "",
                    clock,
                    Detector(use_ner=False),
                    allow_escalation_hold=False,
                    witness_path=witness_path,
                )
                handles = {"s1": [], "s2": []}

            hz = app.healthz()
            assert set(hz.keys()) == HEALTHZ_KEYS
            assert hz["ok"] is True and hz["state_valid"] is True and hz["witness_valid"] is True
            log_file = state_dir / "audit.jsonl"
            if log_file.exists():
                raw_log = log_file.read_text(encoding="utf-8")
                assert SECRET_CARD not in raw_log and SECRET_KEY not in raw_log
        app.close()


def test_compile_model_tamper_returns_403_and_confirm_preserves_draft_on_tamper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from parser import infer
    from parser.lang_packs import PackTamperError

    clock = _Clock(datetime(2026, 7, 1, 10, 0, 0, tzinfo=UTC))
    srv = create_server(
        tmp_path / "state",
        ADMIN_TOK,
        CALLER_TOK,
        HMAC_KEY,
        host="127.0.0.1",
        port=0,
        clock=clock,
        witness_path=tmp_path / "witness.json",
    )
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        headers = {"Authorization": f"Bearer {ADMIN_TOK}", "Content-Type": "application/json"}
        # 1. PackTamperError on /admin/laws/compile returns typed 403 model_tampered, not 500
        def _boom(*_args: Any, **_kwargs: Any) -> Any:
            raise PackTamperError("tampered checkpoint")

        monkeypatch.setattr(infer, "parse_hybrid", _boom)
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/admin/laws/compile",
            data=json.dumps({"text": "Never delete files"}).encode(),
            headers=headers,
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req, timeout=5)
        assert exc_info.value.code == 403
        err_body = json.loads(exc_info.value.read().decode())
        assert err_body["error"] == "model_tampered" and err_body["ok"] is False
        monkeypatch.undo()

        # 2. Tamper failure in /admin/laws/confirm preserves draft_id instead of discarding it
        req2 = urllib.request.Request(
            f"http://127.0.0.1:{port}/admin/laws/compile",
            data=json.dumps({"text": "Never delete files"}).encode(),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req2, timeout=5) as resp:
            draft_id = json.loads(resp.read().decode())["draft_id"]
        (tmp_path / "state" / "laws.json").write_text("corrupt", encoding="utf-8")
        req3 = urllib.request.Request(
            f"http://127.0.0.1:{port}/admin/laws/confirm",
            data=json.dumps({"draft_id": draft_id}).encode(),
            headers=headers,
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_conf:
            urllib.request.urlopen(req3, timeout=5)
        assert exc_conf.value.code == 403
        assert draft_id in srv.app.drafts
    finally:
        srv.shutdown()
        srv.server_close()


def test_missing_meta_json_with_pinned_core_raises_pack_tamper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from parser import infer
    from parser.lang_packs import PackTamperError

    core_dir = tmp_path / "core"
    core_dir.mkdir()
    (core_dir / "core.int8.onnx").write_bytes(b"fake-onnx")
    monkeypatch.setenv("PARSER_CORE", str(core_dir))
    monkeypatch.delenv("PARSER_ALLOW_UNPINNED_MODELS", raising=False)
    infer.reload()
    try:
        with pytest.raises(PackTamperError, match="meta.json missing"):
            infer._model()
    finally:
        monkeypatch.undo()
        infer.reload()

