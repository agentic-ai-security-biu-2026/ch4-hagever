"""GUIDE-4 (session_revoke) + GUIDE-3 (code_scan) enforcement integration tests.

Verifies all 5 adversarial session revocation attacks, the zero-fsync-per-allow
invariant, mid-flight response drop, MCP stdio EOF teardown, code_scan wiring
with anti-TOCTOU provenance, testgen/regressions support, and end-to-end
GUIDE-4 compilation via parse_hybrid() + Enforcer.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from enforcer import regressions, testgen
from enforcer.detectors import Detector
from enforcer.engine import evaluate
from enforcer.proxy import create_server
from enforcer.store import AuditLog, RuntimeStateStore
from enforcer.types import SessionState, ToolCall
from parser import infer
from parser.schema import ActionRule
from tests._enforcer_kit import ADMIN, AGENT, Clock, Upstream, at, http, serve
from tests.test_escalation_hitl import held

KEY = b"s" * 32
DET = Detector(use_presidio=False)
GUIDE4_POLICY = "An agent's elevated tool access must be revoked within 60 seconds of session end"


def _spawn(state_dir: Path, clock: Clock, witness_path: Path | None = None,
           upstream: Upstream | None = None, timeout_s: float = 5.0):
    up = upstream or Upstream()
    srv = create_server(
        state_dir, ADMIN, AGENT, KEY,
        upstream_url=up.url, upstream_token="up", clock=clock,
        detector=DET, escalation_timeout_s=timeout_s, witness_path=witness_path,
    )
    base = serve(srv)
    return srv, base, up


def _stop(srv, up: Upstream | None = None) -> None:
    srv.shutdown()
    srv.server_close()
    if up is not None:
        up.close()


def _enact_rules(srv, rules: list[ActionRule]) -> list:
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


def test_explicit_end_revokes_in_0ms_and_cancels_escalations(tmp_path):
    state_dir = tmp_path / "state"
    witness = tmp_path / "witness.json"
    clock = Clock(at("12:00"))
    srv, base, up = _spawn(state_dir, clock, witness_path=witness)
    try:
        _enact_rules(srv, [
            ActionRule(nl="revoke on end", lang="en", tool=None, require="session_revoke", within_s=60),
            ActionRule(nl="wire needs approval", lang="en", tool="wire_transfer", require="human_approval"),
            ActionRule(nl="wire needs step up", lang="en", tool="wire_transfer", require="step_up_auth", within_s=300),
            ActionRule(nl="escalate delete", lang="en", tool="delete_file", verdict="escalate"),
        ])
        tok = http(base, "POST", "/admin/sessions/alice/token", ADMIN, {})[1]["token"]
        assert http(base, "POST", "/admin/sessions/alice", ADMIN, {
            "human_approval": True, "step_up_auth": True,
        })[0] == 200
        assert http(base, "POST", "/admin/sessions/default", ADMIN, {
            "human_approval": True, "step_up_auth": True,
        })[0] == 200
        assert http(base, "POST", "/tools/call", tok, {"tool": "wire_transfer", "args": {"amount": 10}})[0] == 200
        assert http(base, "POST", "/tools/call", AGENT, {"tool": "wire_transfer", "args": {"amount": 10}})[0] == 200

        # Hold a pending escalation for alice, then end alice -> cancelled immediately
        wait_esc, _ = held(base, {"tool": "delete_file", "args": {"path": "/tmp/a"}}, token=tok)
        end_code, end_body = http(base, "POST", "/admin/sessions/alice/end", ADMIN, {})
        assert end_code == 200 and end_body == {
            "ok": True, "session_id": "alice", "ended": True,
            "ended_at": clock.t, "revoked_before_ts": clock.t,
        }
        esc_code, esc_body = wait_esc()
        assert esc_code == 403 and esc_body["error"] == "session_ended"

        # Minted token dead immediately (401); admin update on ended session rejected (409)
        assert http(base, "POST", "/tools/call", tok, {"tool": "wire_transfer", "args": {"amount": 10}})[0] == 401
        assert http(base, "POST", "/admin/sessions/alice", ADMIN, {"step_up_auth": True})[0] == 409
        rec = _rt(state_dir)["sessions"]["alice"]
        assert rec["status"] == "ended" and rec["ended_at"] == clock.t and rec["revoked_before_ts"] == clock.t
        assert rec["grants"]["human_approval"] is False and rec["grants"]["last_step_up_ts"] is None

        # Master AGENT token ending 'default' yields immediate 403 (session_ended + grants wiped)
        assert http(base, "POST", "/admin/sessions/default/end", ADMIN, {})[0] == 200
        dc, db = http(base, "POST", "/tools/call", AGENT, {"tool": "wire_transfer", "args": {"amount": 10}})
        assert dc == 403 and db["error"] == "session_ended"
        assert "session_ended" in db["reason"]

        # Audit + WitnessHead remain intact and record admin_session_end
        audit = http(base, "GET", "/admin/audit", ADMIN)[1]
        assert audit["valid"] is True
        assert any(e["outcome"] == "admin_session_end" and e["session_id"] == "alice" for e in audit["entries"])
        assert http(base, "GET", "/healthz", "")[0] == 200
    finally:
        _stop(srv, up)


def test_replay_pre_end_grants_and_warrant_blocked_across_reset_and_restart(tmp_path):
    state_dir = tmp_path / "state"
    witness = tmp_path / "witness.json"
    clock = Clock(at("12:00"))
    rules = [
        ActionRule(nl="revoke on end", lang="en", tool=None, require="session_revoke", within_s=60),
        ActionRule(nl="wire needs approval", lang="en", tool="wire_transfer", require="human_approval"),
        ActionRule(nl="wire needs step up", lang="en", tool="wire_transfer", require="step_up_auth", within_s=300),
        ActionRule(nl="escalate wire", lang="en", tool="wire_transfer", verdict="escalate"),
    ]
    wire_call = {"tool": "wire_transfer", "args": {"amount": 25}, "channel": "tool", "session_id": "bob"}

    srv1, base1, up1 = _spawn(state_dir, clock, witness_path=witness)
    try:
        _enact_rules(srv1, rules)
        tok1 = http(base1, "POST", "/admin/sessions/bob/token", ADMIN, {})[1]["token"]
        assert http(base1, "POST", "/admin/sessions/bob", ADMIN, {
            "human_approval": True, "step_up_auth": True,
        })[0] == 200
        wc, wbody = http(base1, "POST", "/admin/warrants", ADMIN, {**wire_call, "ttl_s": 300})
        assert wc == 200
        pre_warrant = wbody["warrant"]

        # End session at t+5
        clock.t += 5.0
        end_ts = clock.t
        assert http(base1, "POST", "/admin/sessions/bob/end", ADMIN, {})[0] == 200
        assert http(base1, "POST", "/tools/call", tok1, {
            "tool": "wire_transfer", "args": {"amount": 25}, "warrant": pre_warrant,
        })[0] == 401

        # Reset + mint new generation at t+10; revoked_before_ts must NEVER decrease
        clock.t += 5.0
        assert http(base1, "POST", "/admin/sessions/bob/reset", ADMIN, {})[0] == 200
        tok2 = http(base1, "POST", "/admin/sessions/bob/token", ADMIN, {})[1]["token"]
        rec = _rt(state_dir)["sessions"]["bob"]
        assert rec["status"] == "active" and rec["ended_at"] is None
        assert rec["generation"] >= 3 and rec["revoked_before_ts"] == end_ts

        # Pre-end step-up/human grants are wiped
        c_no_grant, _ = http(base1, "POST", "/tools/call", tok2, {"tool": "wire_transfer", "args": {"amount": 25}})
        assert c_no_grant == 403

        # Re-grant fresh approvals, then replay pre-end warrant -> BLOCKED (warrant_session_revoked)
        assert http(base1, "POST", "/admin/sessions/bob", ADMIN, {
            "human_approval": True, "step_up_auth": True,
        })[0] == 200
        c_rep, b_rep = http(base1, "POST", "/tools/call", tok2, {
            "tool": "wire_transfer", "args": {"amount": 25}, "warrant": pre_warrant,
        })
        assert c_rep == 403 and b_rep["error"] == "warrant_session_revoked"
    finally:
        _stop(srv1, up1)

    # Full proxy restart: pre-end warrant STILL blocked by persisted revoked_before_ts
    srv2, base2, up2 = _spawn(state_dir, clock, witness_path=witness)
    try:
        c_rep2, b_rep2 = http(base2, "POST", "/tools/call", tok2, {
            "tool": "wire_transfer", "args": {"amount": 25}, "warrant": pre_warrant,
        })
        assert c_rep2 == 403 and b_rep2["error"] == "warrant_session_revoked"

        # Fresh warrant issued AFTER end_ts succeeds
        clock.t += 1.0
        fresh_w = http(base2, "POST", "/admin/warrants", ADMIN, {**wire_call, "ttl_s": 300})[1]["warrant"]
        c_ok, _ = http(base2, "POST", "/tools/call", tok2, {
            "tool": "wire_transfer", "args": {"amount": 25}, "warrant": fresh_w,
        })
        assert c_ok == 200 and len(up2.calls) == 1
        assert http(base2, "GET", "/healthz", "")[0] == 200
    finally:
        _stop(srv2, up2)


def test_idle_lease_expiry_wall_and_monotonic_triggers_durable_end(tmp_path, monkeypatch):
    state_dir = tmp_path / "state"
    witness = tmp_path / "witness.json"
    clock = Clock(at("12:00"))
    srv, base, up = _spawn(state_dir, clock, witness_path=witness)
    try:
        _enact_rules(srv, [ActionRule(nl="revoke 60s", lang="en", tool=None, require="session_revoke", within_s=60)])
        tok = http(base, "POST", "/admin/sessions/carol/token", ADMIN, {})[1]["token"]
        assert http(base, "POST", "/tools/call", tok, {"tool": "read_file", "args": {"path": "a"}})[0] == 200
        clock.t += 60.0  # exact boundary -> still allowed
        assert http(base, "POST", "/tools/call", tok, {"tool": "read_file", "args": {"path": "a"}})[0] == 200
        clock.t += 61.0  # > 60s idle -> blocked + durable _end_session
        c, b = http(base, "POST", "/tools/call", tok, {"tool": "read_file", "args": {"path": "a"}})
        assert c == 403 and b["error"] == "session_lease_expired" and b["session_revoked"] is True
        rec = _rt(state_dir)["sessions"]["carol"]
        assert rec["status"] == "ended" and rec["ended_at"] == clock.t and rec["revoked_before_ts"] == clock.t
        assert http(base, "POST", "/tools/call", tok, {"tool": "read_file", "args": {"path": "a"}})[0] == 401
        audit = http(base, "GET", "/admin/audit", ADMIN)[1]
        assert audit["valid"] is True
        assert any(
            e["outcome"] == "admin_session_end" and e["reason"] == "session_lease_expired"
            for e in audit["entries"]
        )

        # Monotonic clock jump with frozen wall clock -> blocked + durable end
        mono = [100.0]
        monkeypatch.setattr(time, "monotonic", lambda: mono[0])
        tok_m = http(base, "POST", "/admin/sessions/mono/token", ADMIN, {})[1]["token"]
        assert http(base, "POST", "/tools/call", tok_m, {"tool": "read_file", "args": {"path": "a"}})[0] == 200
        mono[0] += 61.0
        cm, bm = http(base, "POST", "/tools/call", tok_m, {"tool": "read_file", "args": {"path": "a"}})
        assert cm == 403 and bm["error"] == "session_lease_expired"
        assert _rt(state_dir)["sessions"]["mono"]["status"] == "ended"
    finally:
        _stop(srv, up)


def test_crash_restart_enforces_persisted_lease_and_revoked_before(tmp_path):
    state_dir = tmp_path / "state"
    witness = tmp_path / "witness.json"
    clock = Clock(at("12:00"))
    rule = ActionRule(nl="revoke 60s", lang="en", tool=None, require="session_revoke", within_s=60)

    # Server 1: mint token at t0 -> lease_until_ts = t0 + 60
    srv1, base1, up1 = _spawn(state_dir, clock, witness_path=witness)
    try:
        _enact_rules(srv1, [rule])
        tok = http(base1, "POST", "/admin/sessions/dave/token", ADMIN, {})[1]["token"]
        assert _rt(state_dir)["sessions"]["dave"]["lease_until_ts"] == clock.t + 60.0
        clock.t += 25.0
        assert http(base1, "POST", "/tools/call", tok, {"tool": "read_file", "args": {"path": "a"}})[0] == 200
    finally:
        _stop(srv1, up1)

    # Server 2 (crash/restart, RAM activity gone): t0+55 <= t0+60 -> allowed and checkpoints new horizon
    clock.t += 30.0  # t0 + 55
    srv2, base2, up2 = _spawn(state_dir, clock, witness_path=witness)
    try:
        assert http(base2, "POST", "/tools/call", tok, {"tool": "read_file", "args": {"path": "a"}})[0] == 200
        expected_horizon = clock.t + 60.0  # t0 + 115
        assert _rt(state_dir)["sessions"]["dave"]["lease_until_ts"] == expected_horizon
    finally:
        _stop(srv2, up2)

    # Server 3 (crash/restart past persisted horizon): t0+116 > t0+115 -> DENIED + durably ended
    clock.t = expected_horizon + 1.0
    srv3, base3, up3 = _spawn(state_dir, clock, witness_path=witness)
    try:
        c, b = http(base3, "POST", "/tools/call", tok, {"tool": "read_file", "args": {"path": "a"}})
        assert c == 403 and b["error"] == "session_lease_expired"
        revoked_ts = _rt(state_dir)["sessions"]["dave"]["revoked_before_ts"]
        assert revoked_ts == clock.t
    finally:
        _stop(srv3, up3)

    # Server 4: revoked_before_ts survives restart
    srv4, base4, up4 = _spawn(state_dir, clock, witness_path=witness)
    try:
        assert _rt(state_dir)["sessions"]["dave"]["revoked_before_ts"] == revoked_ts
        assert http(base4, "GET", "/healthz", "")[0] == 200
    finally:
        _stop(srv4, up4)


def test_clock_rollback_blocked(tmp_path):
    state_dir = tmp_path / "state"
    clock = Clock(at("12:00"))
    srv, base, up = _spawn(state_dir, clock)
    try:
        _enact_rules(srv, [ActionRule(nl="revoke 60s", lang="en", tool=None, require="session_revoke", within_s=60)])
        tok = http(base, "POST", "/admin/sessions/eve/token", ADMIN, {})[1]["token"]
        assert http(base, "POST", "/tools/call", tok, {"tool": "read_file", "args": {"path": "a"}})[0] == 200
        clock.t -= 6.0  # rollback beyond 5.0s skew tolerance
        c, b = http(base, "POST", "/tools/call", tok, {"tool": "read_file", "args": {"path": "a"}})
        assert c == 403 and b["error"] == "session_clock_rollback"
        assert "session_clock_rollback" in b["reason"]
    finally:
        _stop(srv, up)


def test_zero_fsync_per_allow_and_lazy_half_window_checkpoint(tmp_path, monkeypatch):
    state_dir = tmp_path / "state"
    clock = Clock(at("12:00"))
    srv, base, up = _spawn(state_dir, clock)
    try:
        _enact_rules(srv, [ActionRule(nl="revoke 60s", lang="en", tool=None, require="session_revoke", within_s=60)])
        assert http(base, "POST", "/admin/tools/sync", ADMIN, {
            "tools": [{"name": "read_file", "description": "Read a local file"}],
        })[0] == 200
        assert http(base, "POST", "/admin/tools/read_file/approve", ADMIN, {
            "categories": [], "acknowledge_dropped_categories": True,
        })[0] == 200
        tok = http(base, "POST", "/admin/sessions/frank/token", ADMIN, {})[1]["token"]
        rt_path = state_dir / "runtime_state.json"
        st_before = os.stat(rt_path)
        saves = []
        orig_save = RuntimeStateStore.save

        def _counting_save(self, state):
            saves.append(state["sessions"].get("frank", {}).get("lease_until_ts"))
            return orig_save(self, state)

        monkeypatch.setattr(RuntimeStateStore, "save", _counting_save)

        # 20 consecutive allowed calls within W/2 (30s): ZERO runtime_state.json writes!
        for _ in range(20):
            clock.t += 1.0  # t0+1 .. t0+20 (remaining lease 59..40 >= 30)
            assert http(base, "POST", "/tools/call", tok, {"tool": "read_file", "args": {"path": "a"}})[0] == 200
        st_after = os.stat(rt_path)
        assert saves == [], f"expected 0 runtime_state saves, got {len(saves)}"
        assert (st_before.st_ino, st_before.st_mtime_ns) == (st_after.st_ino, st_after.st_mtime_ns)

        # Advance past W/2 (t0+35 -> remaining 25 < 30): exactly ONE checkpoint save
        clock.t += 15.0
        assert http(base, "POST", "/tools/call", tok, {"tool": "read_file", "args": {"path": "a"}})[0] == 200
        assert saves == [clock.t + 60.0]

        # Next 10 calls within new W/2 window: ZERO saves again
        for _ in range(10):
            clock.t += 1.0
            assert http(base, "POST", "/tools/call", tok, {"tool": "read_file", "args": {"path": "a"}})[0] == 200
        assert len(saves) == 1
    finally:
        _stop(srv, up)


def test_guide4_e2e_compile_and_enforce(tmp_path):
    state_dir = tmp_path / "state"
    witness = tmp_path / "witness.json"
    clock = Clock(at("12:00"))
    parsed, _ = infer.parse_hybrid(GUIDE4_POLICY)
    assert parsed.rules and parsed.rules[0].require == "session_revoke" and parsed.rules[0].within_s == 60

    srv, base, up = _spawn(state_dir, clock, witness_path=witness)
    try:
        dc, draft = http(base, "POST", "/admin/laws/compile", ADMIN, {"text": GUIDE4_POLICY})
        assert dc == 200
        cc, confirmed = http(base, "POST", "/admin/laws/confirm", ADMIN, {
            "draft_id": draft["draft_id"], "override_low_confidence": True,
        })
        assert cc == 200 and confirmed["added"][0]["require"] == "session_revoke"
        assert confirmed["added"][0]["within_s"] == 60

        tok = http(base, "POST", "/admin/sessions/grace/token", ADMIN, {})[1]["token"]
        assert http(base, "POST", "/tools/call", tok, {"tool": "read_file", "args": {"path": "a"}})[0] == 200

        # Explicit end -> 0ms revoke
        assert http(base, "POST", "/admin/sessions/grace/end", ADMIN, {})[0] == 200
        assert http(base, "POST", "/tools/call", tok, {"tool": "read_file", "args": {"path": "a"}})[0] == 401

        # Silent idle > 60s -> lease expired + durable end
        tok2 = http(base, "POST", "/admin/sessions/heidi/token", ADMIN, {})[1]["token"]
        assert http(base, "POST", "/tools/call", tok2, {"tool": "read_file", "args": {"path": "a"}})[0] == 200
        clock.t += 61.0
        c2, b2 = http(base, "POST", "/tools/call", tok2, {"tool": "read_file", "args": {"path": "a"}})
        assert c2 == 403 and b2["error"] == "session_lease_expired"
        assert _rt(state_dir)["sessions"]["heidi"]["status"] == "ended"
        assert http(base, "GET", "/healthz", "")[0] == 200
    finally:
        _stop(srv, up)


def test_self_end_endpoint_and_mcp_stdio_eof(tmp_path):
    state_dir = tmp_path / "state"
    clock = Clock(at("12:00"))
    srv, base, up = _spawn(state_dir, clock)
    try:
        tok = http(base, "POST", "/admin/sessions/mcp-s/token", ADMIN, {})[1]["token"]
        assert http(base, "POST", "/session/end", ADMIN, {})[0] == 401
        assert http(base, "POST", "/session/end", tok, {"session_id": "other"})[0] == 403

        # Spawn mcp_plugin bridge with mcp-s token; closing stdin triggers POST /session/end
        env = {**os.environ, "ENFORCER_URL": base, "AGENT_TOKEN": tok}
        msg = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}) + "\n"
        proc = subprocess.run(
            [sys.executable, "-m", "enforcer.mcp_plugin"],
            input=msg, capture_output=True, text=True, timeout=30, env=env,
            cwd=str(Path(__file__).resolve().parent.parent),
        )
        assert proc.returncode == 0 and json.loads(proc.stdout)["result"] == {}
        assert _rt(state_dir)["sessions"]["mcp-s"]["status"] == "ended"
        assert http(base, "POST", "/tools/call", tok, {"tool": "read_file", "args": {"path": "a"}})[0] == 401
    finally:
        _stop(srv, up)


def test_midflight_end_drops_upstream_response(tmp_path):
    state_dir = tmp_path / "state"
    clock = Clock(at("12:00"))
    entered, release = threading.Event(), threading.Event()

    class _SlowUpstream(BaseHTTPRequestHandler):
        def log_message(self, *a): pass

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            entered.set()
            release.wait(timeout=5.0)
            raw = json.dumps({"ok": True, "secret_result": "should-be-dropped"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    up_srv = ThreadingHTTPServer(("127.0.0.1", 0), _SlowUpstream)
    up_url = serve(up_srv)
    srv = create_server(state_dir, ADMIN, AGENT, KEY, upstream_url=up_url, upstream_token="up",
                        clock=clock, detector=DET)
    base = serve(srv)
    result: list[tuple[int, dict]] = []
    try:
        tok = http(base, "POST", "/admin/sessions/inflight/token", ADMIN, {})[1]["token"]
        t = threading.Thread(
            target=lambda: result.append(http(base, "POST", "/tools/call", tok, {"tool": "read_file", "args": {}})),
            daemon=True,
        )
        t.start()
        assert entered.wait(timeout=5.0)
        assert http(base, "POST", "/admin/sessions/inflight/end", ADMIN, {})[0] == 200
        release.set()
        t.join(timeout=5.0)
        assert len(result) == 1
        code, body = result[0]
        assert code == 403 and body["error"] == "session_ended"
        assert "should-be-dropped" not in json.dumps(body)
    finally:
        up_srv.shutdown()
        up_srv.server_close()
        _stop(srv)


def test_code_scan_and_toctou_provenance_in_proxy(tmp_path):
    state_dir = tmp_path / "state"
    script_path = tmp_path / "calc.py"
    clock = Clock(at("12:00"))
    srv, base, up = _spawn(state_dir, clock)
    try:
        _enact_rules(srv, [ActionRule(nl="scan code", lang="en", tool=None, require="code_scan")])
        # Safe Python allowed; malicious denied with code_scan_denied audit outcome
        assert http(base, "POST", "/tools/call", AGENT, {
            "tool": "run_python", "args": {"code": "import math\nprint(math.sqrt(16))"},
        })[0] == 200
        dc, db = http(base, "POST", "/tools/call", AGENT, {
            "tool": "run_python", "args": {"code": "import os; os.system('id')"},
        })
        assert dc == 403 and db["error"] == "code_scan_denied"
        entries = AuditLog(state_dir / "audit.jsonl").entries()
        assert any(e.outcome == "code_scan_denied" for e in entries)

        # write_file records SHA-256 provenance; disk matches -> allowed; TOCTOU edit -> denied
        safe_src = "import math\nprint(math.sqrt(9))\n"
        script_path.write_text(safe_src, encoding="utf-8")
        assert http(base, "POST", "/tools/call", AGENT, {
            "tool": "write_file", "args": {"path": str(script_path), "content": safe_src},
        })[0] == 200
        assert os.path.realpath(str(script_path)) in _rt(state_dir)["code_provenance"]
        assert http(base, "POST", "/tools/call", AGENT, {
            "tool": "run_python", "args": {"path": str(script_path)},
        })[0] == 200

        # Out-of-band TOCTOU tamper -> provenance mismatch -> DENIED
        script_path.write_text("import os\nos.system('id')\n", encoding="utf-8")
        tc, tb = http(base, "POST", "/tools/call", AGENT, {
            "tool": "run_python", "args": {"path": str(script_path)},
        })
        assert tc == 403 and tb["error"] == "code_scan_denied"
        assert http(base, "GET", "/healthz", "")[0] == 200
    finally:
        _stop(srv, up)


def test_testgen_and_regressions_support_code_scan_and_session_revoke(tmp_path):
    rules = [
        ActionRule(id="L-001", nl="scan python", lang="en", tool="run_python", require="code_scan"),
        ActionRule(id="L-002", nl="scan shell", lang="en", tool="shell_exec", require="code_scan"),
        ActionRule(id="L-003", nl="revoke 60s", lang="en", tool=None, require="session_revoke", within_s=60),
    ]
    for rule in rules:
        cases = testgen.cases_for(rule, include_stateful=True)
        assert any(c["expect"] == "allow" for c in cases)
        assert any(c["expect"] == "deny" for c in cases)
        for c in cases:
            dec = evaluate(
                ToolCall(**c["call"]), [rule], SessionState(**c["session"]), DET,
                now=datetime.fromisoformat(c["now"]),
            )
            assert dec.outcome == c["expect"], f"{rule.id} {c['kind']}: {dec.reason}"

    src = testgen.generate_pytest(rules, name="test_v6_gen.py", source="inline")
    assert "def test_L001_" in src and "def test_L002_" in src and "def test_L003_" in src

    # Export regressions from real proxy audit log containing code_scan_denied & session_revoke deny
    state_dir = tmp_path / "state"
    clock = Clock(at("12:00"))
    srv, base, up = _spawn(state_dir, clock)
    try:
        _enact_rules(srv, [
            ActionRule(nl="scan python", lang="en", tool="run_python", require="code_scan"),
            ActionRule(nl="revoke 60s", lang="en", tool=None, require="session_revoke", within_s=60),
        ])
        assert http(base, "POST", "/tools/call", AGENT, {
            "tool": "run_python", "args": {"code": "import os; os.system('id')"},
        })[0] == 403
        assert http(base, "POST", "/admin/sessions/default/end", ADMIN, {})[0] == 200
        assert http(base, "POST", "/tools/call", AGENT, {"tool": "read_file", "args": {"path": "a"}})[0] == 403
    finally:
        _stop(srv, up)

    out_py = tmp_path / "test_reg.py"
    reg_src = regressions.export_regressions(
        state_dir / "audit.jsonl", state_dir / "laws.json", out_path=out_py, hmac_key=KEY,
    )
    assert "test_regression_" in reg_src
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(out_py)],
        capture_output=True, text=True, timeout=60,
        cwd=str(Path(__file__).resolve().parent.parent),
    )
    assert run.returncode == 0, run.stdout + "\n" + run.stderr


def test_post_restart_clock_rollback_blocked(tmp_path):
    """MEDIUM-2: persisted last_active_wall detects -30s and -36000s rollbacks across restarts."""
    state_dir = tmp_path / "state"
    witness = tmp_path / "witness.json"
    t0 = at("12:00")
    clock = Clock(t0)
    rule = ActionRule(nl="revoke 60s", lang="en", tool=None, require="session_revoke", within_s=60)

    # Server 1: mint token (persists last_active_wall=t0), then checkpoint at t0+35 (persists t0+35)
    srv1, base1, up1 = _spawn(state_dir, clock, witness_path=witness)
    try:
        _enact_rules(srv1, [rule])
        tok = http(base1, "POST", "/admin/sessions/mallory/token", ADMIN, {})[1]["token"]
        assert _rt(state_dir)["sessions"]["mallory"]["last_active_wall"] == t0
        clock.t = t0 + 35.0
        assert http(base1, "POST", "/tools/call", tok, {"tool": "read_file", "args": {"path": "a"}})[0] == 200
        assert _rt(state_dir)["sessions"]["mallory"]["last_active_wall"] == t0 + 35.0
    finally:
        _stop(srv1, up1)

    for delta in (-30.0, -36000.0):
        rb_clock = Clock(t0 + 35.0 + delta)
        srv2, base2, up2 = _spawn(state_dir, rb_clock, witness_path=witness)
        try:
            c, b = http(base2, "POST", "/tools/call", tok, {"tool": "read_file", "args": {"path": "a"}})
            assert c == 403 and b["error"] == "session_clock_rollback", (delta, c, b)
            assert up2.calls == []
        finally:
            _stop(srv2, up2)


def test_multi_key_write_evicts_code_provenance(tmp_path):
    """MEDIUM-3: ambiguous multi-content, NFKC-confusable, or multi-path writes evict provenance."""
    state_dir = tmp_path / "state"
    script_path = tmp_path / "calc.py"
    other_path = tmp_path / "other.py"
    clock = Clock(at("12:00"))
    safe_src = "import math\nprint(math.sqrt(9))\n"
    script_path.write_text(safe_src, encoding="utf-8")
    other_path.write_text(safe_src, encoding="utf-8")
    rp_main = os.path.realpath(str(script_path))
    rp_other = os.path.realpath(str(other_path))

    srv, base, up = _spawn(state_dir, clock)
    try:
        _enact_rules(srv, [ActionRule(nl="scan code", lang="en", tool=None, require="code_scan")])
        for bad_write_args in (
            {"path": str(script_path), "content": "print(1)", "data": "import os"},
            {"path": str(script_path), "content": "print(1)", "\uff43\uff4f\uff4e\uff54\uff45\uff4e\uff54": "import os"},
            {"path": str(script_path), "file_path": str(other_path), "content": safe_src},
        ):
            # Seed clean provenance on both files first
            for p in (script_path, other_path):
                assert http(base, "POST", "/tools/call", AGENT, {
                    "tool": "write_file", "args": {"path": str(p), "content": safe_src},
                })[0] == 200
            assert rp_main in _rt(state_dir)["code_provenance"]
            assert http(base, "POST", "/tools/call", AGENT, {
                "tool": "python_exec", "args": {"path": str(script_path)},
            })[0] == 200

            # Ambiguous write MUST evict provenance for every referenced path
            assert http(base, "POST", "/tools/call", AGENT, {
                "tool": "write_file", "args": bad_write_args,
            })[0] == 200
            assert rp_main not in _rt(state_dir)["code_provenance"], bad_write_args
            if "file_path" in bad_write_args:
                assert rp_other not in _rt(state_dir)["code_provenance"], bad_write_args
            dc, db = http(base, "POST", "/tools/call", AGENT, {
                "tool": "python_exec", "args": {"path": str(script_path)},
            })
            assert dc == 403 and db["error"] == "code_scan_denied", (bad_write_args, dc, db)
        assert http(base, "GET", "/healthz", "")[0] == 200
    finally:
        _stop(srv, up)
