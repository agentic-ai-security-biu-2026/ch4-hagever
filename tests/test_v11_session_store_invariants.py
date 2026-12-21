"""Invariant tests for session lifecycle enforcement, HT-TRUNCATED isolation, monotonic clocks, and atomic store commits."""
from __future__ import annotations

import base64
import gzip
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from enforcer.detectors import Detector
from enforcer.honeytokens import CANARY_CREDIT_CARD, HoneytokenRegistry
from enforcer.proxy import create_server
from enforcer.store import AuditLog, StateManager, TamperError, WitnessHead
from enforcer.types import ToolCall
from parser.schema import ActionRule, Budget, DataRule
from tests._enforcer_kit import ADMIN, AGENT, Clock, Upstream, at, http, serve

KEY = b"w" * 32
DET = Detector(use_ner=False)
REPO_ROOT = Path(__file__).resolve().parent.parent


def _spawn(state_dir: Path, clock: Clock, witness_path: Path | None = None,
           honeytokens: HoneytokenRegistry | None = None, timeout_s: float = 5.0):
    up = Upstream()
    srv = create_server(
        state_dir, ADMIN, AGENT, KEY,
        upstream_url=up.url, upstream_token="up", clock=clock,
        detector=DET, escalation_timeout_s=timeout_s,
        honeytokens=honeytokens, witness_path=witness_path,
    )
    base = serve(srv)
    return srv, base, up


def _stop(srv, up: Upstream) -> None:
    srv.shutdown()
    srv.server_close()
    up.close()


def _enact_rules(srv, rules: list) -> list:
    added = srv.app.laws.append(rules)
    ts = srv.app.now().isoformat()
    total = len(srv.app.laws.load())
    mac = srv.app.laws.current_hmac()
    srv.app.state.record_audit(
        lambda root: srv.app.audit.append_law_anchor(total, mac, "test enact", ts, state_root=root)
    )
    return added


def _rt(state_dir: Path) -> dict:
    return json.loads((state_dir / "runtime_state.json").read_text(encoding="utf-8"))


def _seed_session_history(srv, sid: str) -> None:
    state = srv.app.runtime.load()
    state["window"][sid] = [{"text": "chunk-secret", "ts": srv.app.now().timestamp()}]
    state["session_taint"][sid] = {"tools": ["read_secret"], "ts": srv.app.now().isoformat()}
    state["budgets"][sid] = {"L-001": {"session": {"count": 3, "sum": 150.0}}}
    state["vault_meta"]["VH-1"] = {"session_id": sid, "entity": "CREDIT_CARD", "is_canary": False}
    srv.app.runtime.save(state)
    with srv.app.vault._lock:
        srv.app.vault._ram[(sid, "VH-1")] = "4532-0151-1283-0366"
        srv.app.vault._rev[(sid, "hash1")] = {"VH-1"}
    ts = srv.app.now().isoformat()
    srv.app.state.record_audit(
        lambda root: srv.app.audit.append_admin_event("admin_session_update", sid, "seed", ts, state_root=root)
    )


# ---------------------------------------------------------------------------
# Finding #1: Unconditional session lifecycle enforcement & non-wiping end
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
        assert _rt(state_dir)["session_token_hashes"]

        # Non-reset /session/end MUST revoke token & vault handles but KEEP taint, window, and session budget
        assert http(base, "POST", "/session/end", tok, {})[0] == 200
        rt = _rt(state_dir)
        assert "alice" not in rt["session_token_hashes"].values()
        assert "VH-1" not in rt["vault_meta"]
        assert ("alice", "VH-1") not in srv.app.vault._ram
        assert ("alice", "hash1") not in srv.app.vault._rev
        assert "alice" in rt["session_taint"]
        assert "alice" in rt["window"]
        assert rt["budgets"]["alice"]["L-001"]["session"]["count"] == 3
        assert http(base, "GET", "/healthz", "")[0] == 200

        # Same check for default session ended via /admin/sessions/default/revoke
        _seed_session_history(srv, "default")
        assert http(base, "POST", "/admin/sessions/default/revoke", ADMIN, {})[0] == 200
        rt2 = _rt(state_dir)
        assert "default" in rt2["session_taint"]
        assert "default" in rt2["window"]
        assert rt2["budgets"]["default"]["L-001"]["session"]["count"] == 3

        # Admin /reset (full_reset=True) DOES clear taint, window, and session budget
        assert http(base, "POST", "/admin/sessions/alice/reset", ADMIN, {})[0] == 200
        rt3 = _rt(state_dir)
        assert "alice" not in rt3["session_taint"]
        assert "alice" not in rt3["window"]
        assert "alice" not in rt3["budgets"]
        assert http(base, "GET", "/healthz", "")[0] == 200
    finally:
        _stop(srv, up)


def test_decide_escalation_refuses_ended_and_revoked_session_without_policy_e(tmp_path: Path) -> None:
    """Adjacent bug: decide_escalation must never issue a warrant for an ended/revoked session."""
    import threading
    from tests.test_escalation_hitl import held

    state_dir = tmp_path / "state"
    clock = Clock(at("12:00"))
    srv, base, up = _spawn(state_dir, clock)
    try:
        _enact_rules(srv, [ActionRule(nl="esc delete", lang="en", tool="delete_file", verdict="escalate")])
        wait_esc, esc = held(base, {"tool": "delete_file", "args": {"path": "/tmp/x"}}, token=AGENT)
        esc_id = esc["escalation_id"]
        # Mark session ended directly in runtime state (simulating race before cancel_escalations completes)
        state = srv.app.runtime.load()
        state["sessions"]["default"] = {
            "status": "ended", "generation": 2, "created_at": clock.t, "ended_at": clock.t,
            "last_active_wall": clock.t, "revoked_before_ts": clock.t, "revoked_generation": 1,
            "lease_until_ts": None,
            "grants": {"human_approval": False, "approved_tools": [], "last_step_up_ts": None,
                       "approval_flag": False, "reviewed_tools": []},
        }
        srv.app.runtime.save(state)
        ts = srv.app.now().isoformat()
        srv.app.state.record_audit(
            lambda r: srv.app.audit.append_admin_event("admin_session_end", "default", "race", ts, state_root=r)
        )
        dc, db = srv.app.decide_escalation(esc_id, approve=True)
        assert dc == 403 and db["error"] == "session_ended" and "warrant" not in db
        ec, eb = wait_esc()
        assert ec == 403 and eb["error"] == "session_ended"
        assert up.calls == []
    finally:
        _stop(srv, up)


# ---------------------------------------------------------------------------
# Finding #2c: Scanner capacity limits MUST NOT compromise the session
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
        assert "default" not in srv.app.compromised_sessions
        assert http(base, "POST", "/tools/call", AGENT, {"tool": "send_email", "args": {"body": "ok"}})[0] == 200

        # 2. Compressed bomb payload limit exceeded on outbound call
        gz_bomb = base64.b64encode(gzip.compress(b"A" * 200_000)).decode("ascii")
        c_p, b_p = http(base, "POST", "/tools/call", AGENT, {"tool": "send_email", "args": {"body": gz_bomb}})
        assert c_p == 403 and b_p["error"] == "payload_limit_exceeded"
        assert not b_p.get("session_revoked")
        assert "default" not in srv.app.compromised_sessions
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
        assert "default" not in srv.app.compromised_sessions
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
        assert "default" in srv.app.compromised_sessions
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
        assert "default" not in srv.app.compromised_sessions
        monkeypatch.setattr(srv.app.vault, "check_and_detokenize", orig)
        assert http(base, "POST", "/tools/call", AGENT, {"tool": "send_email", "args": {"body": "ok"}})[0] == 200
    finally:
        _stop(srv, up)


# ---------------------------------------------------------------------------
# Finding #5 (proxy side): Monotonic high-water clock mark without Policy E
# ---------------------------------------------------------------------------

def test_touch_monotonic_and_denied_call_advances_high_water_without_policy_e(tmp_path: Path, monkeypatch) -> None:
    state_dir = tmp_path / "state"
    t0 = at("12:00")
    clock = Clock(t0)
    mono = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: mono[0])
    srv, base, up = _spawn(state_dir, clock)
    try:
        _enact_rules(srv, [
            ActionRule(nl="wire needs step up", lang="en", tool="wire_transfer", require="step_up_auth", within_s=300),
        ])
        # Grant step-up without Policy E -> _record_session_upsert must record activity
        assert http(base, "POST", "/admin/sessions/default", ADMIN, {"step_up_auth": True})[0] == 200
        assert srv.app._session_activity["default"] == (t0, 100.0)

        # Grant with backward clock must NOT lower high-water wall or advance mono
        clock.t = t0 - 50.0
        mono[0] = 200.0
        assert http(base, "POST", "/admin/sessions/default", ADMIN, {"human_approval": True})[0] == 200
        assert srv.app._session_activity["default"] == (t0, 100.0)

        # Denied call at t0 + 301 advances high-water wall mark
        clock.t = t0 + 301.0
        mono[0] = 401.0
        dc, _ = http(base, "POST", "/tools/call", AGENT, {"tool": "wire_transfer", "args": {"amount": 1}})
        assert dc == 403
        assert srv.app._session_activity["default"] == (t0 + 301.0, 401.0)

        # Backward _touch must NOT overwrite (wall, mono)
        mono[0] = 999.0
        srv.app._touch("default", t0 + 101.0)
        assert srv.app._session_activity["default"] == (t0 + 301.0, 401.0)

        # Hydrated session retains high-water wall mark
        sess = srv.app._hydrate_session("default")
        assert sess.last_active_wall == t0 + 301.0
    finally:
        _stop(srv, up)


def test_commit_allow_persists_last_active_wall_without_policy_e(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    t0 = at("12:00")
    clock = Clock(t0)
    srv, base, up = _spawn(state_dir, clock)
    try:
        assert http(base, "POST", "/admin/sessions/default", ADMIN, {"human_approval": True})[0] == 200
        assert _rt(state_dir)["sessions"]["default"]["last_active_wall"] == t0
        clock.t = t0 + 45.0
        assert http(base, "POST", "/tools/call", AGENT, {"tool": "read_file", "args": {"path": "a"}})[0] == 200
        assert _rt(state_dir)["sessions"]["default"]["last_active_wall"] == t0 + 45.0
    finally:
        _stop(srv, up)


# ---------------------------------------------------------------------------
# Finding #6: Atomic store+audit transactions & offline CLI --reconcile
# ---------------------------------------------------------------------------

def test_audit_oserror_rolls_back_allow_session_law_and_tool_commits(tmp_path: Path, monkeypatch) -> None:
    state_dir = tmp_path / "state"
    witness = tmp_path / "witness.json"
    clock = Clock(at("12:00"))
    srv, base, up = _spawn(state_dir, clock, witness_path=witness)
    try:
        _enact_rules(srv, [
            ActionRule(
                nl="limit 2", lang="en", tool="send_email",
                budget=Budget(max_calls=2, window="session"), verdict="deny",
            ),
        ])
        assert http(base, "POST", "/admin/tools/sync", ADMIN, {
            "tools": [{"name": "send_email", "description": "Send email"}],
        })[0] == 200
        assert http(base, "POST", "/admin/tools/send_email/approve", ADMIN, {
            "categories": ["outbound"], "acknowledge_dropped_categories": True,
        })[0] == 200
        assert http(base, "POST", "/admin/sessions/default", ADMIN, {"human_approval": True})[0] == 200
        assert http(base, "GET", "/healthz", "")[0] == 200

        # 1. Fail audit.append during ALLOW commit (budget + window update)
        rt_before = (state_dir / "runtime_state.json").read_bytes()
        orig_append = srv.app.audit.append

        def _boom(*a, **kw):
            raise OSError("disk full")

        monkeypatch.setattr(srv.app.audit, "append", _boom)
        c1, b1 = http(base, "POST", "/tools/call", AGENT, {"tool": "send_email", "args": {"body": "hi"}})
        assert c1 == 403 and b1["decision"] == "deny" and up.calls == []
        monkeypatch.setattr(srv.app.audit, "append", orig_append)
        assert (state_dir / "runtime_state.json").read_bytes() == rt_before
        assert http(base, "GET", "/healthz", "")[0] == 200
        assert http(base, "POST", "/tools/call", AGENT, {"tool": "send_email", "args": {"body": "ok"}})[0] == 200

        # 2. Fail audit.append_admin_event during session update / reset (checks RAM rollback too)
        orig_admin = srv.app.audit.append_admin_event
        srv.app.compromised_sessions.add("ghost")
        monkeypatch.setattr(srv.app.audit, "append_admin_event", _boom)
        c2, _ = http(base, "POST", "/admin/sessions/ghost/reset", ADMIN, {})
        assert c2 == 500
        monkeypatch.setattr(srv.app.audit, "append_admin_event", orig_admin)
        assert "ghost" in srv.app.compromised_sessions
        assert http(base, "GET", "/healthz", "")[0] == 200

        # 3. Fail audit.append_law_anchor during law confirm
        laws_before = (state_dir / "laws.json").read_bytes()
        draft = http(base, "POST", "/admin/laws/compile", ADMIN, {"text": "Never delete files"})[1]
        orig_law = srv.app.audit.append_law_anchor
        monkeypatch.setattr(srv.app.audit, "append_law_anchor", _boom)
        c3, _ = http(base, "POST", "/admin/laws/confirm", ADMIN, {
            "draft_id": draft["draft_id"], "override_low_confidence": True,
        })
        assert c3 == 500
        monkeypatch.setattr(srv.app.audit, "append_law_anchor", orig_law)
        assert (state_dir / "laws.json").read_bytes() == laws_before
        assert len(srv.app.laws.load()) == 1
        assert http(base, "GET", "/healthz", "")[0] == 200

        # 4. Fail audit.append_tool_event during tool approve
        reg_before = (state_dir / "registry.json").read_bytes()
        assert http(base, "POST", "/admin/tools/sync", ADMIN, {
            "tools": [{"name": "send_email", "description": "Send email"}, {"name": "calc", "description": "Math"}],
        })[0] == 200
        reg_before = (state_dir / "registry.json").read_bytes()
        orig_tool = srv.app.audit.append_tool_event
        monkeypatch.setattr(srv.app.audit, "append_tool_event", _boom)
        c4, _ = http(base, "POST", "/admin/tools/calc/approve", ADMIN, {
            "categories": [], "acknowledge_dropped_categories": True,
        })
        assert c4 == 500
        monkeypatch.setattr(srv.app.audit, "append_tool_event", orig_tool)
        assert (state_dir / "registry.json").read_bytes() == reg_before
        assert not srv.app.registry.is_approved("calc")
        assert http(base, "GET", "/healthz", "")[0] == 200
    finally:
        _stop(srv, up)

    # Full restart stays healthy
    srv2, base2, up2 = _spawn(state_dir, clock, witness_path=witness)
    try:
        assert http(base2, "GET", "/healthz", "")[0] == 200
        assert http(base2, "POST", "/tools/call", AGENT, {"tool": "send_email", "args": {"body": "after"}})[0] == 200
    finally:
        _stop(srv2, up2)


def test_witness_advance_oserror_rolls_back_audit_and_store(tmp_path: Path, monkeypatch) -> None:
    """Adjacent bug: witness.advance failure must roll back the just-appended audit line and store write."""
    state_dir = tmp_path / "state"
    witness = tmp_path / "witness.json"
    clock = Clock(at("12:00"))
    srv, base, up = _spawn(state_dir, clock, witness_path=witness)
    try:
        assert http(base, "POST", "/admin/sessions/default", ADMIN, {"human_approval": True})[0] == 200
        rt_before = (state_dir / "runtime_state.json").read_bytes()
        audit_before = (state_dir / "audit.jsonl").read_bytes()
        witness_before = witness.read_bytes()

        orig_adv = srv.app.state.witness.advance

        def _boom_w(*a, **kw):
            raise OSError("witness disk full")

        monkeypatch.setattr(srv.app.state.witness, "advance", _boom_w)
        c, _ = http(base, "POST", "/admin/sessions/default", ADMIN, {"approval_flag": True})
        assert c == 500
        monkeypatch.setattr(srv.app.state.witness, "advance", orig_adv)

        assert (state_dir / "runtime_state.json").read_bytes() == rt_before
        assert (state_dir / "audit.jsonl").read_bytes() == audit_before
        assert witness.read_bytes() == witness_before
        assert http(base, "GET", "/healthz", "")[0] == 200
    finally:
        _stop(srv, up)


def test_cli_reconcile_recovers_crash_divergence_and_refuses_tampering(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    witness = tmp_path / "witness.json"
    clock = Clock(at("12:00"))
    srv, base, up = _spawn(state_dir, clock, witness_path=witness)
    try:
        assert http(base, "POST", "/admin/sessions/default", ADMIN, {"human_approval": True})[0] == 200
        assert http(base, "GET", "/healthz", "")[0] == 200
        # Simulate crash right after valid HMAC runtime_state.save(), before audit.append()
        st = srv.app.runtime.load()
        st["sessions"]["default"]["grants"]["approval_flag"] = True
        srv.app.runtime.save(st)
        assert http(base, "GET", "/healthz", "")[0] == 503
    finally:
        _stop(srv, up)

    def _run_cli(env_extra: dict[str, str]):
        env = {k: v for k, v in os.environ.items() if k != "ENFORCER_HMAC_KEY"}
        env.update(env_extra)
        return subprocess.run(
            [sys.executable, "-m", "enforcer.store", "--reconcile",
             "--state-dir", str(state_dir), "--witness", str(witness)],
            capture_output=True, text=True, timeout=30, env=env, cwd=str(REPO_ROOT),
        )

    # Missing key -> refused
    r_nokey = _run_cli({})
    assert r_nokey.returncode != 0

    # Valid key -> reconciles cleanly
    r_ok = _run_cli({"ENFORCER_HMAC_KEY": KEY.decode("utf-8")})
    assert r_ok.returncode == 0, r_ok.stderr
    assert json.loads(r_ok.stdout)["reconciled"] is True
    assert StateManager(state_dir, KEY, witness_path=witness).verify_all().all_valid is True

    # Unsigned tampering -> refused
    rt_path = state_dir / "runtime_state.json"
    tampered = json.loads(rt_path.read_text(encoding="utf-8"))
    tampered["sessions"]["default"]["status"] = "active"
    tampered["sessions"]["default"]["grants"]["human_approval"] = False
    rt_path.write_text(json.dumps(tampered, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    r_bad = _run_cli({"ENFORCER_HMAC_KEY": KEY.decode("utf-8")})
    assert r_bad.returncode != 0

    # Truncated audit behind witness -> refused even with valid stores
    sm_clean = tmp_path / "clean"
    w_clean = tmp_path / "w_clean.json"
    srv2, base2, up2 = _spawn(sm_clean, clock, witness_path=w_clean)
    try:
        assert http(base2, "POST", "/admin/sessions/default", ADMIN, {"human_approval": True})[0] == 200
        assert http(base2, "POST", "/admin/sessions/default", ADMIN, {"approval_flag": True})[0] == 200
    finally:
        _stop(srv2, up2)
    lines = (sm_clean / "audit.jsonl").read_text(encoding="utf-8").splitlines()
    (sm_clean / "audit.jsonl").write_text(lines[0] + "\n", encoding="utf-8")
    env = {**os.environ, "ENFORCER_HMAC_KEY": KEY.decode("utf-8")}
    r_trunc = subprocess.run(
        [sys.executable, "-m", "enforcer.store", "--reconcile",
         "--state-dir", str(sm_clean), "--witness", str(w_clean)],
        capture_output=True, text=True, timeout=30, env=env, cwd=str(REPO_ROOT),
    )
    assert r_trunc.returncode != 0


def test_law_confirm_with_secret_checkpoints_after_first_audit(tmp_path: Path, monkeypatch) -> None:
    """When first audit succeeds and second fails, laws.json stays synced with audit while honeytokens rolls back."""
    state_dir = tmp_path / "state"
    witness = tmp_path / "witness.json"
    clock = Clock(at("12:00"))
    srv, base, up = _spawn(state_dir, clock, witness_path=witness)
    try:
        draft = http(base, "POST", "/admin/laws/compile", ADMIN, {"text": "Never leak internal secrets"})[1]
        ht_before = (state_dir / "honeytokens.json").read_bytes()
        orig_admin = srv.app.audit.append_admin_event

        def _boom_admin(*a, **kw):
            raise OSError("disk full on second audit")

        monkeypatch.setattr(srv.app.audit, "append_admin_event", _boom_admin)
        c, _ = http(base, "POST", "/admin/laws/confirm", ADMIN, {
            "draft_id": draft["draft_id"], "override_low_confidence": True,
            "secret_value": "SUPER-SECRET-TOKEN-99999",
        })
        assert c == 500
        monkeypatch.setattr(srv.app.audit, "append_admin_event", orig_admin)
        assert (state_dir / "honeytokens.json").read_bytes() == ht_before
        assert http(base, "GET", "/healthz", "")[0] == 200
    finally:
        _stop(srv, up)


def test_trip_honeytoken_audit_failure_rolls_back_disk_and_ram(tmp_path: Path, monkeypatch) -> None:
    """Adjacent bug: _trip_honeytoken audit failure must roll back runtime_state AND compromised_sessions."""
    state_dir = tmp_path / "state"
    witness = tmp_path / "witness.json"
    clock = Clock(at("12:00"))
    ht = HoneytokenRegistry(initial=[{"token_id": "HT-CARD-01", "category": "credit_card", "value": CANARY_CREDIT_CARD}])
    srv, base, up = _spawn(state_dir, clock, witness_path=witness, honeytokens=ht)
    try:
        assert http(base, "POST", "/admin/sessions/default", ADMIN, {"human_approval": True})[0] == 200
        rt_before = (state_dir / "runtime_state.json").read_bytes()
        orig_append = srv.app.audit.append

        def _boom(*a, **kw):
            raise OSError("disk full on honeytoken audit")

        monkeypatch.setattr(srv.app.audit, "append", _boom)
        c, b = http(base, "POST", "/tools/call", AGENT, {"tool": "send_email", "args": {"body": CANARY_CREDIT_CARD}})
        assert c == 403 and b["decision"] == "deny" and up.calls == []
        monkeypatch.setattr(srv.app.audit, "append", orig_append)

        assert (state_dir / "runtime_state.json").read_bytes() == rt_before
        assert "default" not in srv.app.compromised_sessions
        assert http(base, "GET", "/healthz", "")[0] == 200
        assert http(base, "POST", "/tools/call", AGENT, {"tool": "send_email", "args": {"body": "benign"}})[0] == 200
    finally:
        _stop(srv, up)


def test_cli_reconcile_syncs_laws_and_registry_anchors(tmp_path: Path) -> None:
    """Offline --reconcile also recovers crashes between laws/registry save and their audit anchors."""
    state_dir = tmp_path / "state"
    witness = tmp_path / "witness.json"
    clock = Clock(at("12:00"))
    srv, base, up = _spawn(state_dir, clock, witness_path=witness)
    try:
        assert http(base, "POST", "/admin/sessions/default", ADMIN, {"human_approval": True})[0] == 200
        _enact_rules(srv, [ActionRule(nl="rule 1", lang="en", tool="delete_file", verdict="deny")])
        srv.app.sync_tools([{"name": "calc", "description": "Math"}])
        # Simulate crash right after laws.append + registry.sync_from_mcp (before audit anchors)
        srv.app.laws.append([ActionRule(nl="rule 2", lang="en", tool="shell_exec", verdict="deny")])
        srv.app.registry.sync_from_mcp([
            {"name": "calc", "description": "Math"},
            {"name": "fetch", "description": "HTTP fetch"},
        ], srv.app.now().isoformat())
        assert http(base, "GET", "/healthz", "")[0] == 503
    finally:
        _stop(srv, up)

    env = {**os.environ, "ENFORCER_HMAC_KEY": KEY.decode("utf-8")}
    res = subprocess.run(
        [sys.executable, "-m", "enforcer.store", "--reconcile",
         "--state-dir", str(state_dir), "--witness", str(witness)],
        capture_output=True, text=True, timeout=30, env=env, cwd=str(REPO_ROOT),
    )
    assert res.returncode == 0, res.stderr
    info = json.loads(res.stdout)
    assert info["reconciled"] is True and info["synced_laws"] is True and info["synced_registry"] is True
    assert StateManager(state_dir, KEY, witness_path=witness).verify_all().all_valid is True
