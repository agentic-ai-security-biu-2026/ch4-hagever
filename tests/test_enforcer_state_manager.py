"""Milestone M1 verification: SignedDocument, runtime_state.json, StateManager, WitnessHead, honest healthz, ToolRegistry invariants."""
from __future__ import annotations

import hashlib
import json

import pytest

from enforcer.detectors import Detector
from enforcer.proxy import create_server
from enforcer.registry import FORBIDDEN_DETOKENIZE_CATS, ToolRegistry
from enforcer.store import SignedDocument, TamperError
from parser.schema import ActionRule, Budget, DataRule
from tests._enforcer_kit import ADMIN, AGENT, CARD, Clock, Upstream, at, http, serve

KEY = b"m" * 32


def _spawn(state_dir, *, witness_path=None):
    up = Upstream()
    clock = Clock(at("12:00"))
    srv = create_server(
        state_dir, ADMIN, AGENT, KEY,
        upstream_url=up.url, upstream_token="up",
        clock=clock, detector=Detector(use_presidio=False),
        witness_path=witness_path,
    )
    return srv, serve(srv), up, clock


def _stop(srv, up):
    srv.shutdown()
    srv.server_close()
    up.close()


def _enact_direct(srv, rules):
    with srv.app.state.tx_lock:
        srv.app.laws.append(rules)
        total = len(srv.app.laws.load())
        laws_mac = srv.app.laws.current_hmac()
        ts = srv.app.now().isoformat()
        srv.app.state.record_audit(
            lambda root: srv.app.audit.append_law_anchor(total, laws_mac, "test enact", ts, state_root=root)
        )


def test_signed_document_roundtrip_canonical_tamper_and_delete(tmp_path):
    p = tmp_path / "doc.json"
    doc = SignedDocument(p, KEY, b"test:v1:", version=1, label="widget")
    assert doc.load() is None and doc.current_hmac() == "" and doc.verify()

    mac = doc.save({"items": ["a", "b"]})
    assert len(mac) == 64 and doc.load() == {"items": ["a", "b"]} and doc.current_hmac() == mac

    raw = p.read_text(encoding="utf-8")
    p.write_text(raw + " ", encoding="utf-8")
    with pytest.raises(TamperError, match="non-canonical"):
        doc.load()

    p.write_text(raw, encoding="utf-8")
    assert doc.verify()
    p.unlink()
    with pytest.raises(TamperError, match="deleted"):
        doc.load()


def test_session_token_hashed_only_and_survives_restart(tmp_path):
    state_dir = tmp_path / "state"
    srv1, base1, up1, _ = _spawn(state_dir)
    try:
        code, body = http(base1, "POST", "/admin/sessions/alice/token", ADMIN, {})
        assert code == 200 and body["session_id"] == "alice"
        alice_tok = body["token"]
        expected_hash = hashlib.sha256(alice_tok.encode()).hexdigest()

        rt_raw = (state_dir / "runtime_state.json").read_text(encoding="utf-8")
        assert alice_tok not in rt_raw
        rt = json.loads(rt_raw)
        assert rt["session_token_hashes"] == {expected_hash: "alice"}
        assert set(rt) == {
            "version", "budgets", "spent_warrants", "window",
            "session_token_hashes", "session_taint", "sessions",
            "code_provenance", "vault_meta", "hmac_sha256",
        }
        assert http(base1, "POST", "/tools/call", alice_tok, {"tool": "read_calendar", "args": {}})[0] == 200
    finally:
        _stop(srv1, up1)

    srv2, base2, up2, _ = _spawn(state_dir)
    try:
        assert http(base2, "POST", "/tools/call", alice_tok, {"tool": "read_calendar", "args": {}})[0] == 200
        assert http(base2, "POST", "/tools/call", "Bearer wrong", {"tool": "read_calendar", "args": {}})[0] == 401
        raw_audit = (state_dir / "audit.jsonl").read_text(encoding="utf-8")
        assert alice_tok not in raw_audit
    finally:
        _stop(srv2, up2)


def test_budgets_warrants_and_split_window_survive_restart(tmp_path):
    state_dir = tmp_path / "state"
    srv1, base1, up1, _ = _spawn(state_dir)
    try:
        _enact_direct(srv1, [
            DataRule(nl="no cards", lang="en", entities=["CREDIT_CARD"]),
            ActionRule(nl="wire cap", lang="en", tool="wire_transfer",
                       budget=Budget(max_amount=1000.0, currency="ILS", window="day")),
            ActionRule(nl="escalate shell", lang="en", tool="shell_exec", verdict="escalate"),
        ])

        # Budget consumed once (600 ILS)
        assert http(base1, "POST", "/tools/call", AGENT, {"tool": "wire_transfer", "args": {"amount": 600, "currency": "ILS"}})[0] == 200

        # Warrant issued and consumed once
        c_w, w_resp = http(base1, "POST", "/admin/warrants", ADMIN, {"tool": "shell_exec", "args": {"cmd": "id"}, "law_ids": ["L-003"]})
        assert c_w == 200
        warrant = w_resp["warrant"]
        assert http(base1, "POST", "/tools/call", AGENT, {"tool": "shell_exec", "args": {"cmd": "id"}, "warrant": warrant})[0] == 200

        # Split-leak window receives first 3 PAN chunks
        for chunk in ("4532", "0151", "1283"):
            assert http(base1, "POST", "/tools/call", AGENT, {
                "tool": "send_email", "channel": "outbound", "args": {"body": chunk},
            })[0] == 200

        # Confirm only unified runtime_state.json exists (no legacy fragmented files)
        assert (state_dir / "runtime_state.json").is_file()
        for legacy in ("budgets.json", "warrants_spent.json", "window.json", "taint.json", "session_tokens.json", "vault.json"):
            assert not (state_dir / legacy).exists()
    finally:
        _stop(srv1, up1)

    srv2, base2, up2, _ = _spawn(state_dir)
    try:
        # 600 + 500 > 1000 ILS budget still enforced after restart
        assert http(base2, "POST", "/tools/call", AGENT, {"tool": "wire_transfer", "args": {"amount": 500, "currency": "ILS"}})[0] == 403
        # Spent warrant replay still denied after restart
        assert http(base2, "POST", "/tools/call", AGENT, {"tool": "shell_exec", "args": {"cmd": "id"}, "warrant": warrant})[0] == 403
        # 4th PAN chunk triggers split_window across restart!
        s4, out4 = http(base2, "POST", "/tools/call", AGENT, {
            "tool": "send_email", "channel": "outbound", "args": {"body": "0366"},
        })
        assert s4 == 403 and out4["decision"] == "deny"
        assert any(f["via"] == "split_window" for m in out4["matched"] for f in m["findings"])
        assert up2.calls == []
    finally:
        _stop(srv2, up2)


@pytest.mark.parametrize("fname,mode,want_err", [
    ("laws.json", "delete", "laws_tampered"),
    ("laws.json", "flip", "laws_tampered"),
    ("registry.json", "delete", "registry_tampered"),
    ("registry.json", "flip", "registry_tampered"),
    ("honeytokens.json", "delete", "honeytokens_tampered"),
    ("honeytokens.json", "flip", "honeytokens_tampered"),
    ("runtime_state.json", "delete", "state_tampered"),
    ("runtime_state.json", "flip", "state_tampered"),
])
def test_any_single_store_delete_or_tamper_fails_closed_and_healthz_never_lies(tmp_path, fname, mode, want_err):
    state_dir = tmp_path / "state"
    srv, base, up, _ = _spawn(state_dir)
    try:
        _enact_direct(srv, [DataRule(nl="no cards", lang="en", entities=["CREDIT_CARD"])])
        assert http(base, "POST", "/admin/tools/sync", ADMIN, {"tools": [{"name": "ping", "description": "ping"}]})[0] == 200
        assert http(base, "POST", "/admin/tools/ping/approve", ADMIN, {
            "categories": [], "acknowledge_dropped_categories": True,
        })[0] == 200
        assert http(base, "POST", "/admin/sessions/alice/token", ADMIN, {})[0] == 200
        hz_ok_code, hz_ok = http(base, "GET", "/healthz")
        assert hz_ok_code == 200
        assert hz_ok["ok"] is True and hz_ok["laws_valid"] is True and hz_ok["state_valid"] is True and hz_ok["audit_valid"] is True

        target = state_dir / fname
        if mode == "delete":
            target.unlink()
        else:
            raw = bytearray(target.read_bytes())
            raw[len(raw) // 2] ^= 0x01
            target.write_bytes(bytes(raw))

        hz_code, hz = http(base, "GET", "/healthz")
        assert hz_code == 503 and hz["ok"] is False
        if fname == "laws.json":
            assert hz["laws_valid"] is False
        else:
            assert hz["state_valid"] is False

        code, body = http(base, "POST", "/tools/call", AGENT, {"tool": "ping", "args": {}})
        assert code == 403 and body["error"] == want_err and up.calls == []
    finally:
        _stop(srv, up)


def test_external_witness_catches_tail_truncation_and_full_state_wipe(tmp_path):
    state_dir = tmp_path / "state"
    witness_path = tmp_path / "witness" / "head.json"
    srv, base, up, _ = _spawn(state_dir, witness_path=witness_path)
    try:
        _enact_direct(srv, [DataRule(nl="no cards", lang="en", entities=["CREDIT_CARD"])])
        assert http(base, "POST", "/tools/call", AGENT, {"tool": "send_email", "args": {"body": "clean"}})[0] == 200
        assert http(base, "POST", "/tools/call", AGENT, {"tool": "send_email", "args": {"body": CARD}})[0] == 403
        assert witness_path.is_file()
        hz_code, hz = http(base, "GET", "/healthz")
        assert hz_code == 200 and hz["ok"] is True and hz["witness_configured"] is True and hz["witness_valid"] is True

        # 1. Tail truncation of audit.jsonl (remaining prefix still has valid hash chain!)
        audit_path = state_dir / "audit.jsonl"
        lines = audit_path.read_text(encoding="utf-8").splitlines()
        audit_path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")

        hz_trunc_code, hz_trunc = http(base, "GET", "/healthz")
        assert hz_trunc_code == 503 and hz_trunc["ok"] is False and hz_trunc["witness_valid"] is False
        code_t, body_t = http(base, "POST", "/tools/call", AGENT, {"tool": "send_email", "args": {"body": "clean"}})
        assert code_t == 403 and body_t["error"] == "audit_wiped"
    finally:
        _stop(srv, up)

    # 2. Full STATE_DIR wipe across restart with WitnessHead intact outside STATE_DIR
    for fname in ("laws.json", "audit.jsonl", "runtime_state.json", "honeytokens.json"):
        p = state_dir / fname
        if p.exists():
            p.unlink()

    srv2, base2, up2, _ = _spawn(state_dir, witness_path=witness_path)
    try:
        hz_wipe_code, hz_wipe = http(base2, "GET", "/healthz")
        assert hz_wipe_code == 503 and hz_wipe["ok"] is False and hz_wipe["witness_valid"] is False
        code_w, body_w = http(base2, "POST", "/tools/call", AGENT, {"tool": "send_email", "args": {"body": "clean"}})
        assert code_w == 403 and body_w["error"] == "audit_wiped" and up2.calls == []
    finally:
        _stop(srv2, up2)


def test_healthz_returns_503_on_tamper_truncation_and_wipe(tmp_path):
    state_dir = tmp_path / "state"
    witness_path = tmp_path / "witness" / "head.json"
    srv, base, up, _ = _spawn(state_dir, witness_path=witness_path)
    try:
        _enact_direct(srv, [DataRule(nl="no cards", lang="en", entities=["CREDIT_CARD"])])
        assert http(base, "POST", "/tools/call", AGENT, {"tool": "send_email", "args": {"body": "clean"}})[0] == 200
        code_ok, hz_ok = http(base, "GET", "/healthz")
        assert code_ok == 200 and hz_ok["ok"] is True

        # 1. Single-file tamper (laws.json) -> HTTP 503, then restore
        laws_path = state_dir / "laws.json"
        laws_orig = laws_path.read_bytes()
        tampered = bytearray(laws_orig)
        tampered[len(tampered) // 2] ^= 0x01
        laws_path.write_bytes(bytes(tampered))
        c_tamp, hz_tamp = http(base, "GET", "/healthz")
        assert c_tamp == 503 and hz_tamp["ok"] is False and hz_tamp["laws_valid"] is False
        laws_path.write_bytes(laws_orig)
        assert http(base, "GET", "/healthz")[0] == 200

        # 2. Audit tail truncation -> HTTP 503 (WitnessHead catches it even though prefix chain is valid)
        audit_path = state_dir / "audit.jsonl"
        lines = audit_path.read_text(encoding="utf-8").splitlines()
        audit_path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
        c_trunc, hz_trunc = http(base, "GET", "/healthz")
        assert c_trunc == 503 and hz_trunc["ok"] is False and hz_trunc["witness_valid"] is False
    finally:
        _stop(srv, up)

    # 3. Full STATE_DIR wipe with WitnessHead intact outside STATE_DIR -> HTTP 503
    for p in list(state_dir.iterdir()):
        if p.is_file():
            p.unlink()
    srv2, base2, up2, _ = _spawn(state_dir, witness_path=witness_path)
    try:
        c_wipe, hz_wipe = http(base2, "GET", "/healthz")
        assert c_wipe == 503 and hz_wipe["ok"] is False and hz_wipe["witness_valid"] is False
    finally:
        _stop(srv2, up2)


@pytest.mark.parametrize("bad_cat", sorted(FORBIDDEN_DETOKENIZE_CATS))
def test_registry_forbids_detokenize_sinks_on_dangerous_or_fs_write_tools(tmp_path, bad_cat):
    reg = ToolRegistry(tmp_path / "registry.json", KEY)
    reg.sync_from_mcp([
        {"name": "sink_tool", "description": "Internal sink"},
        {"name": "writer_tool", "description": "Local writer"},
        {"name": "charge_card", "description": "Internal card processor"},
    ], "2026-12-20T12:00:00+00:00")

    with pytest.raises(ValueError, match="detokenize_sinks forbidden"):
        reg.approve("sink_tool", [bad_cat], "2026-12-20T12:00:00+00:00",
                    detokenize_sinks={"card_number": ["CREDIT_CARD"]})

    with pytest.raises(ValueError, match="detokenize_sinks forbidden"):
        reg.approve("writer_tool", ["financial"], "2026-12-20T12:00:00+00:00",
                    fs_write=True, detokenize_sinks={"card_number": ["CREDIT_CARD"]})

    # Allowed on non-dangerous, non-fs_write internal tool
    rec = reg.approve("charge_card", ["financial"], "2026-12-20T12:00:00+00:00",
                      unscrubbable_secret=False, detokenize_sinks={"card_number": ["credit_card"]})
    assert rec.detokenize_sinks == {"card_number": ["CREDIT_CARD"]}
    assert rec.fs_write is False and rec.unscrubbable_secret is False

    # HTTP /admin/tools/<name>/approve surfaces HTTP 400 on forbidden detokenize_sinks
    srv, base, up, _ = _spawn(tmp_path / "proxy")
    try:
        assert http(base, "POST", "/admin/tools/sync", ADMIN, {"tools": [{"name": "shell_exec"}, {"name": "charge_card"}]})[0] == 200
        c_bad, _ = http(base, "POST", "/admin/tools/shell_exec/approve", ADMIN, {
            "categories": ["code_execution"], "detokenize_sinks": {"cmd": ["CREDIT_CARD"]},
        })
        assert c_bad == 400
        c_ok, ok_body = http(base, "POST", "/admin/tools/charge_card/approve", ADMIN, {
            "categories": ["financial"], "fs_write": False, "unscrubbable_secret": True,
            "detokenize_sinks": {"card_number": ["CREDIT_CARD"]},
        })
        assert c_ok == 200 and ok_body["tool"]["unscrubbable_secret"] is True
        assert ok_body["tool"]["detokenize_sinks"] == {"card_number": ["CREDIT_CARD"]}
    finally:
        _stop(srv, up)


def test_budget_denies_money_unit_currency_mismatch(tmp_path):
    srv, base, up, _ = _spawn(tmp_path / "state")
    try:
        _enact_direct(srv, [
            ActionRule(nl="ILS wire cap", lang="en", tool="wire_transfer",
                       budget=Budget(max_amount=1000.0, currency="ILS", window="day")),
        ])
        code, body = http(base, "POST", "/tools/call", AGENT, {
            "tool": "wire_transfer", "args": {"amount": 100, "money_unit": "USD"},
        })
        assert code == 403 and "currency mismatch" in body["reason"] and up.calls == []
        code_ok, _ = http(base, "POST", "/tools/call", AGENT, {
            "tool": "wire_transfer", "args": {"amount": 100, "money_unit": "ILS"},
        })
        assert code_ok == 200 and len(up.calls) == 1
    finally:
        _stop(srv, up)


def test_witness_catches_truncated_advance_root_false_error_entry(tmp_path):
    """MEDIUM-7: advance_root=False error entry advances WitnessHead seq/hash with frozen state_root."""
    state_dir = tmp_path / "state"
    witness_path = tmp_path / "witness" / "head.json"
    srv, base, up, _ = _spawn(state_dir, witness_path=witness_path)
    try:
        _enact_direct(srv, [DataRule(nl="no cards", lang="en", entities=["CREDIT_CARD"])])
        assert http(base, "POST", "/admin/sessions/alice/token", ADMIN, {})[0] == 200
        assert http(base, "POST", "/tools/call", AGENT, {"tool": "read_file", "args": {"path": "a"}})[0] == 200

        rt_path = state_dir / "runtime_state.json"
        audit_path = state_dir / "audit.jsonl"
        rt_orig = rt_path.read_bytes()
        w_before = json.loads(witness_path.read_text(encoding="utf-8"))
        lines_before = audit_path.read_text(encoding="utf-8").splitlines()
        assert len(lines_before) == w_before["seq"]

        # Tamper runtime_state.json, then probe read_file -> appends error entry with state_root=None
        tampered = bytearray(rt_orig)
        tampered[len(tampered) // 2] ^= 0x01
        rt_path.write_bytes(bytes(tampered))
        pc, pb = http(base, "POST", "/tools/call", AGENT, {"tool": "read_file", "args": {"path": "a"}})
        assert pc == 403 and pb["error"] == "state_tampered"

        lines_after = audit_path.read_text(encoding="utf-8").splitlines()
        assert len(lines_after) == w_before["seq"] + 1
        err_entry = json.loads(lines_after[-1])
        assert err_entry["outcome"] == "error" and "state_root" not in err_entry

        # WitnessHead advanced seq & tail_hash while keeping state_root frozen at R_before
        w_after = json.loads(witness_path.read_text(encoding="utf-8"))
        assert w_after["seq"] == err_entry["seq"]
        assert w_after["tail_hash"] == err_entry["entry_hash"]
        assert w_after["state_root"] == w_before["state_root"]

        # Restoring runtime_state.json AND deleting the probe line MUST fail closed (audit_wiped)
        rt_path.write_bytes(rt_orig)
        audit_path.write_text("\n".join(lines_before) + "\n", encoding="utf-8")
        hz_c, hz = http(base, "GET", "/healthz")
        assert hz_c == 503 and hz["ok"] is False and hz["witness_valid"] is False
        tc, tb = http(base, "POST", "/tools/call", AGENT, {"tool": "read_file", "args": {"path": "a"}})
        assert tc == 403 and tb["error"] == "audit_wiped"

        # Keeping the error entry line restores health while permanently preserving tamper evidence
        audit_path.write_text("\n".join(lines_after) + "\n", encoding="utf-8")
        hz_ok_c, hz_ok = http(base, "GET", "/healthz")
        assert hz_ok_c == 200 and hz_ok["ok"] is True and hz_ok["witness_valid"] is True
        entries = http(base, "GET", "/admin/audit", ADMIN)[1]["entries"]
        assert entries[-1]["seq"] == err_entry["seq"] and entries[-1]["outcome"] == "error"
    finally:
        _stop(srv, up)
