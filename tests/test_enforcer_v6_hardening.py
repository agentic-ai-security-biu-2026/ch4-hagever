"""WS-2 v6 hardening tests: B2 warrants/reset, B5 synced python_exec, B11 multi-unquote, B12 lease checkpoint, B14 polish."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from enforcer import budgets
from enforcer.detectors import Detector
from enforcer.engine import evaluate
from enforcer.honeytokens import CANARY_API_KEY, DEFAULT_HONEYTOKENS, HoneytokenRegistry
from enforcer.proxy import call_hash, create_server
from enforcer.registry import ToolRegistry
from enforcer.store import RuntimeStateStore
from enforcer.types import SessionState, ToolCall
from parser.schema import ActionRule, Budget
from tests._enforcer_kit import ADMIN, AGENT, Clock, Upstream, at, http, serve

KEY = b"q" * 32
DET = Detector(use_presidio=False)
NOW = datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc)


def _spawn(state_dir: Path, clock: Clock, *, honeytokens: HoneytokenRegistry | None = None):
    up = Upstream()
    srv = create_server(
        state_dir, ADMIN, AGENT, KEY,
        upstream_url=up.url, upstream_token="up", clock=clock,
        detector=DET, escalation_timeout_s=2.0, honeytokens=honeytokens,
    )
    return srv, serve(srv), up


def _stop(srv, up: Upstream) -> None:
    srv.shutdown()
    srv.server_close()
    up.close()


def _enact(srv, rules: list[ActionRule]) -> None:
    srv.app.laws.append(rules)
    ts = srv.app.now().isoformat()
    total = len(srv.app.laws.load())
    mac = srv.app.laws.current_hmac()
    srv.app.state.record_audit(
        lambda root: srv.app.audit.append_law_anchor(total, mac, "v6 enact", ts, state_root=root)
    )


def _rt(state_dir: Path) -> dict:
    return json.loads((state_dir / "runtime_state.json").read_text(encoding="utf-8"))


# --- B2: POST /admin/warrants state checks + reset advances revocation watermark ---

def test_b2_warrants_rejected_on_ended_revoked_compromised_and_tampered(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    clock = Clock(at("12:00"))
    ht = HoneytokenRegistry(DEFAULT_HONEYTOKENS)
    srv, base, up = _spawn(state_dir, clock, honeytokens=ht)
    try:
        call = {"tool": "wire_transfer", "args": {"amount": 10}, "session_id": "s_end"}
        # Ended session -> 409 session_ended
        assert http(base, "POST", "/admin/sessions/s_end/end", ADMIN, {})[0] == 200
        code, body = http(base, "POST", "/admin/warrants", ADMIN, call)
        assert code == 409 and body["error"] == "session_ended"

        # Revoked session -> 409 session_revoked
        assert http(base, "POST", "/admin/sessions/s_rev/revoke", ADMIN, {})[0] == 200
        code, body = http(base, "POST", "/admin/warrants", ADMIN, {**call, "session_id": "s_rev"})
        assert code == 409 and body["error"] == "session_revoked"

        # Compromised session via honeytoken trip -> 409 session_revoked
        tok_c = http(base, "POST", "/admin/sessions/s_comp/token", ADMIN, {})[1]["token"]
        tc, _ = http(base, "POST", "/tools/call", tok_c, {"tool": "send_mail", "args": {"body": CANARY_API_KEY}})
        assert tc == 403
        code, body = http(base, "POST", "/admin/warrants", ADMIN, {**call, "session_id": "s_comp"})
        assert code == 409 and body["error"] == "session_revoked"

        # Tampered laws.json -> 403 fail-closed
        (state_dir / "laws.json").write_text("corrupt", encoding="utf-8")
        code, body = http(base, "POST", "/admin/warrants", ADMIN, {**call, "session_id": "s_ok"})
        assert code == 403 and body["error"] == "laws_tampered"
    finally:
        _stop(srv, up)


def test_b2_reset_advances_revoked_generation_and_token_rotation_preserves_warrant(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    clock = Clock(at("12:00"))
    srv, base, up = _spawn(state_dir, clock)
    try:
        _enact(srv, [ActionRule(nl="escalate wire", lang="en", tool="wire_transfer", verdict="escalate")])

        # 1. Empty session reset -> cur_gen=1, rev_gen=1, gen=2 (blocks pre-record gen=1 warrants!)
        tc_pre = ToolCall(tool="wire_transfer", args={"amount": 4}, session_id="fresh")
        pre_record_w = srv.app.warrants.issue(tc_pre, call_hash(tc_pre), [], "pre-rec", clock.t, session_generation=1).model_dump(mode="json")
        assert http(base, "POST", "/admin/sessions/fresh/reset", ADMIN, {})[0] == 200
        rec_f = _rt(state_dir)["sessions"]["fresh"]
        assert rec_f["generation"] == 2 and rec_f["revoked_generation"] == 1
        tok_f = http(base, "POST", "/admin/sessions/fresh/token", ADMIN, {})[1]["token"]
        assert http(base, "POST", "/tools/call", tok_f, {
            "tool": "wire_transfer", "args": {"amount": 4}, "warrant": pre_record_w,
        })[0] == 403
        gen_after_tok = _rt(state_dir)["sessions"]["fresh"]["generation"]
        wc, wb = http(base, "POST", "/admin/warrants", ADMIN, {
            "tool": "wire_transfer", "args": {"amount": 5}, "session_id": "fresh",
        })
        assert wc == 200 and wb["warrant"]["session_generation"] == gen_after_tok
        # Token rotation on active session preserves revoked_generation and keeps warrant valid
        tok_f2 = http(base, "POST", "/admin/sessions/fresh/token", ADMIN, {})[1]["token"]
        assert _rt(state_dir)["sessions"]["fresh"]["revoked_generation"] == 1
        assert http(base, "POST", "/tools/call", tok_f, {"tool": "wire_transfer", "args": {"amount": 5}})[0] == 401
        assert http(base, "POST", "/tools/call", tok_f2, {
            "tool": "wire_transfer", "args": {"amount": 5}, "warrant": wb["warrant"],
        })[0] == 200

        # 2. Active session reset -> advances revoked_generation, blocks pre-reset warrant
        wc2, wb2 = http(base, "POST", "/admin/warrants", ADMIN, {
            "tool": "wire_transfer", "args": {"amount": 6}, "session_id": "fresh",
        })
        assert wc2 == 200
        pre_gen = _rt(state_dir)["sessions"]["fresh"]["generation"]
        clock.t += 10.0
        assert http(base, "POST", "/admin/sessions/fresh/reset", ADMIN, {})[0] == 200
        rec_r = _rt(state_dir)["sessions"]["fresh"]
        assert rec_r["revoked_generation"] == pre_gen and rec_r["generation"] == pre_gen + 1
        tok_f3 = http(base, "POST", "/admin/sessions/fresh/token", ADMIN, {})[1]["token"]
        c_rep, b_rep = http(base, "POST", "/tools/call", tok_f3, {
            "tool": "wire_transfer", "args": {"amount": 6}, "warrant": wb2["warrant"],
        })
        assert c_rep == 403 and b_rep["error"] == "warrant_session_revoked"

        # 3. Ended session reset -> blocks even a legacy gen=revoked+1 warrant minted before reset
        tok_e = http(base, "POST", "/admin/sessions/ended_s/token", ADMIN, {})[1]["token"]
        assert tok_e
        clock.t += 5.0
        end_ts = clock.t
        assert http(base, "POST", "/admin/sessions/ended_s/end", ADMIN, {})[0] == 200
        ended_rec = _rt(state_dir)["sessions"]["ended_s"]
        tc = ToolCall(tool="wire_transfer", args={"amount": 7}, session_id="ended_s")
        forged_legacy = srv.app.warrants.issue(
            tc, call_hash(tc), [], "legacy", end_ts + 1.0, session_generation=ended_rec["generation"],
        ).model_dump(mode="json")
        clock.t += 5.0
        assert http(base, "POST", "/admin/sessions/ended_s/reset", ADMIN, {})[0] == 200
        post_rec = _rt(state_dir)["sessions"]["ended_s"]
        assert post_rec["revoked_generation"] == ended_rec["generation"]
        assert post_rec["generation"] == ended_rec["generation"] + 1
        assert post_rec["revoked_before_ts"] == end_ts
        tok_e2 = http(base, "POST", "/admin/sessions/ended_s/token", ADMIN, {})[1]["token"]
        c_leg, b_leg = http(base, "POST", "/tools/call", tok_e2, {
            "tool": "wire_transfer", "args": {"amount": 7}, "warrant": forged_legacy,
        })
        assert c_leg == 403 and b_leg["error"] == "warrant_session_revoked"
        clock.t += 1.0
        wf = http(base, "POST", "/admin/warrants", ADMIN, {
            "tool": "wire_transfer", "args": {"amount": 7}, "session_id": "ended_s",
        })[1]["warrant"]
        assert http(base, "POST", "/tools/call", tok_e2, {
            "tool": "wire_transfer", "args": {"amount": 7}, "warrant": wf,
        })[0] == 200
    finally:
        _stop(srv, up)


# --- B5: Synced python_exec approved with categories=[] still treated as code_exec ---

def test_b5_synced_python_exec_empty_categories_still_contained(tmp_path: Path) -> None:
    reg = ToolRegistry(tmp_path / "registry.json", KEY)
    reg.sync_from_mcp([
        {"name": "python_exec", "description": "Execute Python snippet"},
        {"name": "run_python", "description": "Run Python source"},
    ], NOW.isoformat())
    reg.approve("python_exec", [], NOW.isoformat(), acknowledge_dropped_categories=True)
    reg.approve("run_python", [], NOW.isoformat(), acknowledge_dropped_categories=True)

    code_rule = [ActionRule(nl="Scan code", lang="en", categories=["code_execution"], require="code_scan")]
    path_rule = [ActionRule(nl="Limit writes", lang="en", tool="write_file", path_prefixes=["/workspace/out"])]
    host_rule = [ActionRule(nl="Limit egress", lang="en", tool="external_apis",
                            host_allowlist=["api.internal.example:443"])]

    for tool in ("python_exec", "run_python"):
        bad = ToolCall(tool=tool, args={"code": "import os\nos.system('id')"})
        safe = ToolCall(tool=tool, args={"code": "import math\nx = math.sqrt(9)"})
        assert evaluate(bad, code_rule, SessionState(), DET, NOW, registry=reg).outcome == "deny"
        assert evaluate(safe, code_rule, SessionState(), DET, NOW, registry=reg).outcome == "allow"
        assert evaluate(safe, path_rule, SessionState(), DET, NOW, registry=reg).outcome == "deny"
        assert evaluate(safe, host_rule, SessionState(), DET, NOW, registry=reg).outcome == "deny"


# --- B11: Bounded multi-pass unquote() catches 3x/4x/6x traversal, nul, backslash ---

@pytest.mark.parametrize(("path", "expected"), [
    ("/workspace/out/%25252e%25252e/etc/passwd", "deny"),
    ("/workspace/out/%2525252e%2525252e/etc/passwd", "deny"),
    ("/workspace/out/%25252525252e%25252525252e/etc/passwd", "deny"),
    ("/workspace/out/%252500/foo.txt", "deny"),
    ("/workspace/out/%25255c../etc/passwd", "deny"),
    ("/workspace/out/a\\b.txt", "deny"),
    ("/workspace/out/../etc/passwd", "deny"),
    ("/workspace/out/report%20v1.txt", "allow"),
    ("/workspace/out/100%25.txt", "allow"),
    ("/workspace/out/report..v2.txt", "allow"),
    ("/workspace/out/a%25252520b.txt", "allow"),
])
def test_b11_multi_pass_unquote_path_prefixes(path: str, expected: str) -> None:
    rules = [ActionRule(nl="Limit writes", lang="en", tool="write_file", path_prefixes=["/workspace/out"])]
    assert evaluate(ToolCall(tool="write_file", args={"path": path}), rules, SessionState(), DET, NOW).outcome == expected


# --- B12: W/2 lazy lease checkpointing preserved and fails closed past horizon ---

def test_b12_lazy_half_window_checkpoint_and_fail_closed_expiry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    state_dir = tmp_path / "state"
    t0 = at("12:00")
    clock = Clock(t0)
    rule = ActionRule(nl="revoke 60s", lang="en", tool=None, require="session_revoke", within_s=60)

    srv1, base1, up1 = _spawn(state_dir, clock)
    try:
        _enact(srv1, [rule])
        assert http(base1, "POST", "/admin/tools/sync", ADMIN, {
            "tools": [{"name": "read_file", "description": "Read a local file"}],
        })[0] == 200
        assert http(base1, "POST", "/admin/tools/read_file/approve", ADMIN, {
            "categories": [], "acknowledge_dropped_categories": True,
        })[0] == 200
        tok = http(base1, "POST", "/admin/sessions/lease_u/token", ADMIN, {})[1]["token"]
        saves: list[float | None] = []
        orig_save = RuntimeStateStore.save

        def _count_save(self, state):
            saves.append(state["sessions"].get("lease_u", {}).get("lease_until_ts"))
            return orig_save(self, state)

        monkeypatch.setattr(RuntimeStateStore, "save", _count_save)
        # Calls inside W/2 (t0+1..t0+20) skip redundant disk writes
        for dt in (1.0, 10.0, 20.0):
            clock.t = t0 + dt
            assert http(base1, "POST", "/tools/call", tok, {"tool": "read_file", "args": {"path": "a"}})[0] == 200
        assert saves == []
        # Call past W/2 (t0+35) checkpoints horizon t0+95
        clock.t = t0 + 35.0
        assert http(base1, "POST", "/tools/call", tok, {"tool": "read_file", "args": {"path": "a"}})[0] == 200
        assert saves == [t0 + 95.0]
    finally:
        _stop(srv1, up1)

    # Restart past persisted horizon (t0+96 > t0+95) fails closed with session_lease_expired
    clock.t = t0 + 96.0
    srv2, base2, up2 = _spawn(state_dir, clock)
    try:
        c_exp, b_exp = http(base2, "POST", "/tools/call", tok, {"tool": "read_file", "args": {"path": "a"}})
        assert c_exp == 403 and b_exp["error"] == "session_lease_expired"
    finally:
        _stop(srv2, up2)


# --- B14: /admin/audit state_valid + budgets metadata/echo-total polish ---

def test_b14_admin_audit_exposes_state_valid_on_laws_tamper(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    clock = Clock(at("12:00"))
    srv, base, up = _spawn(state_dir, clock)
    try:
        _enact(srv, [ActionRule(nl="allow test", lang="en", tool="noop", verdict="escalate")])
        code, body = http(base, "GET", "/admin/audit", ADMIN)
        assert code == 200 and body["valid"] is True and body["state_valid"] is True
        (state_dir / "laws.json").write_text("tampered", encoding="utf-8")
        code, body = http(base, "GET", "/admin/audit", ADMIN)
        assert code == 200 and body["valid"] is True and body["state_valid"] is False
    finally:
        _stop(srv, up)


def test_b14_budgets_metadata_values_and_equal_echo_totals() -> None:
    rule = ActionRule(id="B-100", nl="Max 100/session", lang="en", tool="pay",
                      budget=Budget(max_amount=100.0, window="session"))

    # Non-transfer valuation metadata excluded unless explicitly set as amount_field
    assert budgets.extract_amount({"amount": 50, "account_value": 10000}) == (50.0, None)
    assert budgets.extract_amount({
        "amount": 50, "portfolio_value": 50000, "balance_value": 1200,
        "market_value": 300, "net_worth_value": 99000,
    }) == (50.0, None)
    assert budgets.extract_amount({"account_value": 10000}, amount_field="account_value") == (10000.0, None)
    assert evaluate(ToolCall(tool="pay", args={"amount": 50, "account_value": 10000}),
                    [rule], SessionState(), DET, NOW).outcome == "allow"

    # Equal echo total accepted; unequal or nested or conflicting denied
    assert budgets.extract_amount({"amount": 50, "invoice_total": 50}) == (50.0, None)
    assert budgets.extract_amount({"amount": 50, "order_total": "50.0"}) == (50.0, None)
    assert evaluate(ToolCall(tool="pay", args={"amount": 50, "invoice_total": 50}),
                    [rule], SessionState(), DET, NOW).outcome == "allow"

    for bad_args in (
        {"amount": 50, "transfer_value": 10000},
        {"amount": 50, "invoice_total": 5000},
        {"amount": 50, "order_total": 51},
        {"amount": 50, "invoice_total": 50, "details": {"amount": 50}},
        {"amount": 50, "invoice_total": True},
        {"invoice_total": 50, "order_total": 50},
    ):
        val, err = budgets.extract_amount(bad_args)
        assert val is None and err is not None and "ambiguous multiple amount" in err, bad_args
        assert evaluate(ToolCall(tool="pay", args=bad_args), [rule], SessionState(), DET, NOW).outcome == "deny"
