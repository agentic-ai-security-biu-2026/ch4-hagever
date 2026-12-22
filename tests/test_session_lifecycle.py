"""How a session starts, ends, is revoked and is reset, and what each of these keeps."""
from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path

import pytest


from enforcer.detectors import Detector
from enforcer.honeytokens import CANARY_CREDIT_CARD, HoneytokenRegistry
from enforcer.proxy import create_server
from parser.schema import ActionRule
from tests._enforcer_kit import (
    ADMIN, AGENT, Clock, Upstream, approve_test_tools, at, enact, http, saved_state, serve,
)

KEY = b"w" * 32
DET = Detector(use_ner=False)


def _spawn(state_dir: Path, clock: Clock, witness_path: Path | None = None,
           honeytokens: HoneytokenRegistry | None = None, timeout_s: float = 5.0):
    up = Upstream()
    srv = create_server(
        state_dir, ADMIN, AGENT, KEY,
        upstream_url=up.url, upstream_token="up", clock=clock,
        detector=DET, escalation_timeout_s=timeout_s,
        honeytokens=honeytokens, witness_path=witness_path,
    )
    if not srv.app.registry.has_tools():
        approve_test_tools(srv.app)
    base = serve(srv)
    return srv, base, up


def _stop(srv, up: Upstream) -> None:
    srv.shutdown()
    srv.server_close()
    up.close()


def _seed_session_history(srv, sid: str) -> None:
    state = srv.app.state
    with state.transaction():
        state.put(("window", sid, "1"), {"seen": "chunk"})
        state.put(("taint", sid), {"tools": ["read_secret"], "ts": srv.app.now().isoformat()})
        state.put(("budgets", sid, "L-001", "session"), [3, 150.0])
        state.put(("vault_meta", "VH-1"), {"session_id": sid, "entity": "CREDIT_CARD", "is_canary": False})
        srv.app.log_admin("admin_session_update", "seed", sid=sid)


# ---------------------------------------------------------------------------
# Unconditional session lifecycle enforcement & non-wiping end
# ---------------------------------------------------------------------------

def test_zero_laws_agent_session_end_and_admin_revoke_block_calls_and_warrants(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    clock = Clock(at("12:00"))
    srv, base, up = _spawn(state_dir, clock)
    try:
        # Mint warrant before ending default session (ZERO enacted laws)
        wc, wb = http(base, "POST", "/admin/warrants", ADMIN, {
            "tool": "read_file", "args": {"path": "a"}, "channel": "tool", "session_id": "default", "ttl_s": 300,
        })
        assert wc == 200
        warrant = wb["warrant"]

        # Agent calls POST /session/end -> subsequent /tools/call, warrant replay, and /mcp ALL blocked
        ec, eb = http(base, "POST", "/session/end", AGENT, {})
        assert ec == 200 and eb["ended"] is True

        c1, b1 = http(base, "POST", "/tools/call", AGENT, {"tool": "read_file", "args": {"path": "a"}})
        assert c1 == 403 and b1["error"] == "session_ended" and b1["session_revoked"] is True
        c2, b2 = http(base, "POST", "/tools/call", AGENT, {
            "tool": "read_file", "args": {"path": "a"}, "warrant": warrant,
        })
        assert c2 == 403 and b2["error"] == "session_ended" and b2["session_revoked"] is True
        c3, b3 = http(base, "POST", "/mcp", AGENT, {
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "read_file", "arguments": {"path": "a"}},
        })
        assert c3 == 200 and b3["result"]["isError"] is True
        assert "session_ended" in json.dumps(b3)
        assert up.calls == []

        # Admin reset then admin revoke (still ZERO enacted laws) -> blocked with session_revoked
        assert http(base, "POST", "/admin/sessions/default/reset", ADMIN, {})[0] == 200
        assert http(base, "POST", "/admin/sessions/default/revoke", ADMIN, {})[0] == 200
        c4, b4 = http(base, "POST", "/tools/call", AGENT, {"tool": "read_file", "args": {"path": "a"}})
        assert c4 == 403 and b4["error"] == "session_revoked" and b4["session_revoked"] is True
        assert up.calls == []
    finally:
        _stop(srv, up)


def test_non_reset_end_and_revoke_preserve_taint_window_and_session_budget(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    clock = Clock(at("12:00"))
    srv, base, up = _spawn(state_dir, clock)
    try:
        tok = http(base, "POST", "/admin/sessions/alice/token", ADMIN, {})[1]["token"]
        _seed_session_history(srv, "alice")
        assert saved_state(state_dir, KEY)["tokens"]

        # Non-reset /session/end MUST revoke token & vault handles but KEEP taint, window, and session budget
        assert http(base, "POST", "/session/end", tok, {})[0] == 200
        rt = saved_state(state_dir, KEY)
        assert "alice" not in rt["tokens"].values()
        assert "VH-1" not in rt["vault_meta"]
        assert "alice" in rt["taint"]
        assert "alice" in rt["window"]
        assert rt["budgets"]["alice"]["L-001"]["session"] == [3, 150.0]
        assert http(base, "GET", "/healthz", "")[0] == 200

        # Same check for default session ended via /admin/sessions/default/revoke
        _seed_session_history(srv, "default")
        assert http(base, "POST", "/admin/sessions/default/revoke", ADMIN, {})[0] == 200
        rt2 = saved_state(state_dir, KEY)
        assert "default" in rt2["taint"]
        assert "default" in rt2["window"]
        assert rt2["budgets"]["default"]["L-001"]["session"] == [3, 150.0]

        # Admin /reset (full_reset=True) DOES clear taint, window, and session budget
        assert http(base, "POST", "/admin/sessions/alice/reset", ADMIN, {})[0] == 200
        rt3 = saved_state(state_dir, KEY)
        assert "alice" not in rt3["taint"]
        assert "alice" not in rt3["window"]
        assert rt3["budgets"]["alice"] == {"L-001": {}}
        assert http(base, "GET", "/healthz", "")[0] == 200
    finally:
        _stop(srv, up)


def test_decide_escalation_refuses_ended_and_revoked_session_without_policy_e(tmp_path: Path) -> None:
    """Adjacent bug: decide_escalation must never issue a warrant for an ended/revoked session."""
    from tests.test_escalation_hitl import held

    state_dir = tmp_path / "state"
    clock = Clock(at("12:00"))
    srv, base, up = _spawn(state_dir, clock)
    try:
        enact(srv.app, [ActionRule(nl="esc delete", lang="en", tool="delete_file", verdict="escalate")])
        wait_esc, esc = held(base, {"tool": "delete_file", "args": {"path": "/tmp/x"}}, token=AGENT)
        esc_id = esc["escalation_id"]
        # The session has ended, but the held calls are not cancelled yet
        srv.app.close_session("default", "ended", lambda: srv.app.log_admin("admin_session_end", "race", sid="default"))
        dc, db = srv.app.decide_escalation(esc_id, approve=True)
        assert dc == 403 and db["error"] == "session_ended" and "warrant" not in db
        ec, eb = wait_esc()
        assert ec == 403 and eb["error"] == "session_ended"
        assert up.calls == []
    finally:
        _stop(srv, up)


# ---------------------------------------------------------------------------
# Scanner capacity limits MUST NOT compromise the session
# ---------------------------------------------------------------------------

def test_ht_truncated_denies_single_call_without_compromising_session(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    clock = Clock(at("12:00"))
    ht = HoneytokenRegistry(initial=[{"token_id": "HT-CARD-01", "category": "credit_card", "value": CANARY_CREDIT_CARD}])
    srv, base, up = _spawn(state_dir, clock, honeytokens=ht)
    try:
        # 1. Decode depth exceeded on outbound call
        deep = "harmless-text"
        for _ in range(9):
            deep = base64.b64encode(deep.encode("ascii")).decode("ascii")
        c_d, b_d = http(base, "POST", "/tools/call", AGENT, {"tool": "send_email", "args": {"body": deep}})
        assert c_d == 403 and b_d["error"] == "decode_depth_exceeded"
        assert not b_d.get("session_revoked")
        assert "default" not in srv.app.sessions.compromised()
        assert http(base, "POST", "/tools/call", AGENT, {"tool": "send_email", "args": {"body": "ok"}})[0] == 200

        # 2. Compressed bomb payload limit exceeded on outbound call
        gz_bomb = base64.b64encode(gzip.compress(b"A" * 200_000)).decode("ascii")
        c_p, b_p = http(base, "POST", "/tools/call", AGENT, {"tool": "send_email", "args": {"body": gz_bomb}})
        assert c_p == 403 and b_p["error"] == "payload_limit_exceeded"
        assert not b_p.get("session_revoked")
        assert "default" not in srv.app.sessions.compromised()
        assert http(base, "POST", "/tools/call", AGENT, {"tool": "send_email", "args": {"body": "ok2"}})[0] == 200

        # 3. Adjacent bug: HT-TRUNCATED via tool name must NOT compromise session
        err, ids = srv.app.check_tool_name(deep)
        assert err == "decode_depth_exceeded" and ids == []
        orig_scan = srv.app.honeytokens.scan
        srv.app.honeytokens.scan = lambda args, **kw: (
            [{"token_id": "HT-TRUNCATED", "category": "limit_exceeded", "sha256": "0" * 64,
              "field": "tool(decode_depth)", "via": "decode_depth_exceeded"}]
            if "tool" in args else orig_scan(args, **kw)
        )
        try:
            c_t, b_t = http(base, "POST", "/tools/call", AGENT, {"tool": "send_email", "args": {}})
            assert c_t == 403 and b_t["error"] == "decode_depth_exceeded"
            assert not b_t.get("session_revoked")
        finally:
            srv.app.honeytokens.scan = orig_scan
        assert "default" not in srv.app.sessions.compromised()
        assert http(base, "POST", "/tools/call", AGENT, {"tool": "send_email", "args": {"body": "ok3"}})[0] == 200

        # 4. Real canary mixed with HT-TRUNCATED -> real canary wins and compromises session
        orig_scan = srv.app.honeytokens.scan
        srv.app.honeytokens.scan = lambda args, **kw: (
            [
                {"token_id": "HT-TRUNCATED", "category": "limit_exceeded", "sha256": "0" * 64,
                 "field": "body(decode_depth)", "via": "decode_depth_exceeded"},
                {"token_id": "HT-CARD-01", "category": "credit_card", "sha256": "1" * 64,
                 "field": "body", "via": "exact"},
            ]
            if "body" in args else []
        )
        try:
            c_mix, b_mix = http(base, "POST", "/tools/call", AGENT, {"tool": "send_email", "args": {"body": "mix"}})
            assert c_mix == 403 and b_mix["error"] == "honeytoken_tripped" and b_mix["session_revoked"] is True
            assert b_mix["honeytoken_ids"] == ["HT-CARD-01"]
        finally:
            srv.app.honeytokens.scan = orig_scan
        assert "default" in srv.app.sessions.compromised()
        c_after, b_after = http(base, "POST", "/tools/call", AGENT, {"tool": "send_email", "args": {"body": "hi"}})
        assert c_after == 403 and b_after["error"] == "session_revoked"
    finally:
        _stop(srv, up)


def test_vault_egress_ignores_synthetic_ht_truncated_token_id(tmp_path: Path, monkeypatch) -> None:
    state_dir = tmp_path / "state"
    clock = Clock(at("12:00"))
    srv, base, up = _spawn(state_dir, clock)
    try:
        orig = srv.app.vault.check_and_detokenize
        monkeypatch.setattr(
            srv.app.vault,
            "check_and_detokenize",
            lambda *a, **kw: {"action": "honeytoken_tripped", "token_ids": ["HT-TRUNCATED"], "findings": []},
        )
        c, b = http(base, "POST", "/tools/call", AGENT, {"tool": "send_email", "args": {"body": "x"}})
        assert c == 403 and b["error"] == "payload_limit_exceeded"
        assert "default" not in srv.app.sessions.compromised()
        monkeypatch.setattr(srv.app.vault, "check_and_detokenize", orig)
        assert http(base, "POST", "/tools/call", AGENT, {"tool": "send_email", "args": {"body": "ok"}})[0] == 200
    finally:
        _stop(srv, up)


# ---------------------------------------------------------------------------
# Monotonic high-water clock mark without Policy E
# ---------------------------------------------------------------------------

def test_the_latest_time_seen_never_moves_back(tmp_path: Path) -> None:
    t0 = at("12:00")
    clock = Clock(t0)
    srv, base, up = _spawn(tmp_path / "state", clock)

    def latest() -> float:
        return srv.app.sessions.view("default", clock.t).last_active_wall

    try:
        enact(srv.app, [
            ActionRule(nl="wire needs step up", lang="en", tool="wire_transfer", require="step_up_auth", within_s=300),
        ])
        assert http(base, "POST", "/admin/sessions/default", ADMIN, {"step_up_auth": True})[0] == 200
        assert latest() == t0
        clock.t = t0 - 50.0
        assert http(base, "POST", "/admin/sessions/default", ADMIN, {"approved_tools": ["read_file"]})[0] == 200
        assert latest() == t0
        clock.t = t0 + 301.0  # the step-up is too old: the denied call still counts as activity
        assert http(base, "POST", "/tools/call", AGENT, {"tool": "wire_transfer", "args": {"amount": 1}})[0] == 403
        assert latest() == t0 + 301.0
        clock.t = t0 + 101.0  # turning the clock back does not make the old step-up fresh again
        assert http(base, "POST", "/tools/call", AGENT, {"tool": "wire_transfer", "args": {"amount": 1}})[0] == 403
        assert latest() == t0 + 301.0
    finally:
        _stop(srv, up)


def test_commit_allow_persists_last_active_wall_without_policy_e(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    t0 = at("12:00")
    clock = Clock(t0)
    srv, base, up = _spawn(state_dir, clock)
    try:
        assert http(base, "POST", "/admin/sessions/default", ADMIN, {"approved_tools": ["read_file"]})[0] == 200
        assert saved_state(state_dir, KEY)["sessions"]["default"]["last_active_wall"] == t0
        clock.t = t0 + 45.0
        assert http(base, "POST", "/tools/call", AGENT, {"tool": "read_file", "args": {"path": "a"}})[0] == 200
        assert saved_state(state_dir, KEY)["sessions"]["default"]["last_active_wall"] == t0 + 45.0
    finally:
        _stop(srv, up)


@pytest.fixture
def mail_law(tmp_path: Path):
    clock = Clock(at("12:00"))
    srv, base, up = _spawn(tmp_path / "state", clock)
    enact(srv.app, [ActionRule(nl="mail needs approval", lang="en", tool="send_mail", require="human_approval")])

    def grant(**fields):
        return http(base, "POST", "/admin/sessions/default", ADMIN, fields)

    def mail() -> int:
        return http(base, "POST", "/tools/call", AGENT, {"tool": "send_mail", "args": {"body": "hi"}})[0]

    yield clock, grant, mail
    _stop(srv, up)


@pytest.mark.parametrize(("fields", "seconds"), [({}, 900), ({"expires_in_s": 60}, 60), ({"expires_in_s": 28800}, 28800)])
def test_an_approval_ends_by_itself(mail_law, fields: dict, seconds: int) -> None:
    clock, grant, mail = mail_law
    code, out = grant(approved_tools=["send_mail"], human_approval=True, **fields)
    assert code == 200 and out["approved_until"] == clock.t + seconds
    clock.t += seconds - 1
    assert mail() == 200
    clock.t += 1
    assert mail() == 403
    clock.t -= seconds  # turning the clock back does not bring the approval back
    assert mail() == 403


@pytest.mark.parametrize(("fields", "error"), [
    ({"human_approval": True}, "approval_needs_tools"),
    ({"human_approval": 1}, "approval_needs_tools"),
    ({"human_approval": True, "approved_tools": []}, "approval_needs_tools"),
    ({"expires_in_s": 60}, "approval_needs_tools"),
    *[({"approved_tools": ["send_mail"], "expires_in_s": bad}, "invalid_expiry") for bad in (0, -1, 28801, True, "60")],
])
def test_an_approval_without_tools_or_with_a_bad_lifetime_is_refused(mail_law, fields: dict, error: str) -> None:
    _, grant, mail = mail_law
    code, out = grant(**fields)
    assert (code, out["error"]) == (400, error) and out["detail"]
    assert mail() == 403


def test_an_approval_covers_only_its_tools_and_can_be_withdrawn(mail_law) -> None:
    _, grant, mail = mail_law
    grant(approved_tools=["read_file"])
    assert mail() == 403
    grant(approved_tools=["send_mail"])
    grant(step_up_auth=True)  # another grant leaves the approval alone
    assert mail() == 200
    assert grant(human_approval=False)[0] == 200
    assert mail() == 403
