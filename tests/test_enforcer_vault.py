"""Milestone M3 verification: handle-isolated DataVault, zero implicit detokenization, dynamic taint."""
from __future__ import annotations

import base64
import codecs
import gzip
import json

import pytest

from enforcer.honeytokens import CANARY_API_KEY, CANARY_CREDIT_CARD, default_honeytoken_registry
from enforcer.registry import ToolRegistry
from enforcer.store import RuntimeStateStore
from enforcer.types import ToolCall
from enforcer.vault import HANDLE_RE, DataVault

KEY = b"v" * 32
PAN = "4532-0151-1283-0366"
PAN_RAW = "4532015112830366"
IL_ID = "000000018"
ORDER_ID_LUHN = "123456782"
API_KEY = "sk-proj-VaultTestSecret1234567890"
TS = "2026-12-20T12:00:00+00:00"


def _make_registry(tmp_path) -> ToolRegistry:
    reg = ToolRegistry(tmp_path / "registry.json", KEY)
    reg.sync_from_mcp([
        {"name": "charge_card", "description": "Internal card processor"},
        {"name": "shell_exec", "description": "Execute shell command"},
        {"name": "python_exec", "description": "Execute python"},
        {"name": "save_note", "description": "Persist note to disk"},
        {"name": "send_email", "description": "Send outbound email"},
        {"name": "read_private_key", "description": "Read raw private key"},
    ], TS)
    reg.approve("charge_card", ["financial"], TS, detokenize_sinks={"card_number": ["CREDIT_CARD"]})
    reg.approve("shell_exec", ["code_execution"], TS)
    reg.approve("python_exec", ["code_execution"], TS)
    reg.approve("save_note", [], TS, fs_write=True)
    reg.approve("send_email", ["outbound"], TS)
    reg.approve("read_private_key", [], TS, unscrubbable_secret=True)
    return reg


def _b64(s: str) -> str:
    return base64.b64encode(s.encode("utf-8")).decode("ascii")


def test_response_scrubbing_plaintext_and_encoded_keeps_session_untainted(tmp_path):
    store = RuntimeStateStore(tmp_path / "runtime_state.json", KEY)
    vault = DataVault(store)
    ht = default_honeytoken_registry()
    b64_pan = _b64(PAN)
    hex_id = IL_ID.encode("ascii").hex()
    b64_canary = _b64(CANARY_API_KEY)

    raw_resp = {
        "messages": [
            f"Plain card {PAN}, repeat {PAN.replace('-', ' ')}, order #{ORDER_ID_LUHN}, Israeli ID {IL_ID}.",
            f"Your order ID is {ORDER_ID_LUHN} and key {API_KEY}.",
            f"Encoded pan {b64_pan}, hex id {hex_id}, canary {CANARY_CREDIT_CARD}, enc_canary {b64_canary}.",
            "Clean inquiry: What are your opening hours?",
        ]
    }
    scrubbed, info = vault.scrub_response(
        "s1", "read_inbox", raw_resp,
        active_entities=["CREDIT_CARD", "IL_ID", "SECRET"], honeytokens=ht, is_unscrubbable_tool=False, ts=TS,
    )
    out_json = json.dumps(scrubbed)
    disk_json = (tmp_path / "runtime_state.json").read_text(encoding="utf-8")

    # ZERO raw sensitive digits/keys in scrubbed output OR persisted runtime_state.json
    for secret in (PAN, PAN_RAW, "4532 0151 1283 0366", IL_ID, API_KEY, b64_pan, hex_id,
                   CANARY_CREDIT_CARD, CANARY_CREDIT_CARD.replace("-", ""), CANARY_API_KEY, b64_canary):
        assert secret not in out_json, secret
        assert secret not in disk_json, secret

    # Handles minted and same plaintext PAN reuses the same handle within the session
    handles = [m.group(0) for m in HANDLE_RE.finditer(scrubbed["messages"][0])]
    assert len(handles) == 3 and handles[0] == handles[1] and handles[2].startswith("<<REF:IL_ID:")
    assert HANDLE_RE.search(scrubbed["messages"][1]) and ORDER_ID_LUHN in scrubbed["messages"][1]
    assert info["tainted"] is False and info["dirty"] is True and not vault.is_tainted("s1")

    # Benign outbound send_email works (ZERO deadlock!)
    res = vault.check_and_detokenize(
        "s1", ToolCall(tool="send_email", channel="outbound", args={"to": "c@example.com", "body": f"order #{ORDER_ID_LUHN} closed"}),
        registry=_make_registry(tmp_path), is_outbound=True, is_code_exec=False,
    )
    assert res == {"action": "allow"}

    # Oversize/gzip-bomb leaf fails closed to UNINSPECTABLE placeholder
    bomb = base64.b64encode(gzip.compress(b"A" * 200_000)).decode("ascii")
    s_bomb, _ = vault.scrub_response("s1", "read_inbox", {"blob": bomb}, active_entities=["CREDIT_CARD"], ts=TS)
    assert s_bomb["blob"] == "[REDACTED:UNINSPECTABLE_PAYLOAD]"


def test_zero_implicit_detokenization_oracle_all_variants(tmp_path):
    reg = _make_registry(tmp_path)
    vault = DataVault(RuntimeStateStore(tmp_path / "runtime_state.json", KEY))
    scrubbed, info = vault.scrub_response("s1", "read_inbox", {"card": PAN}, active_entities=["CREDIT_CARD"], ts=TS)
    handle = scrubbed["card"]
    hid = info["minted"][0]["handle_id"]

    variants = [
        handle,
        _b64(handle),
        handle[::-1],
        codecs.encode(handle, "rot_13"),
        _b64(handle[::-1]),
        hid,
        _b64(hid),
        hid[::-1],
    ]
    blocked_calls = [
        ("shell_exec", False, True),
        ("python_exec", False, True),
        ("save_note", False, False),
        ("send_email", True, False),
        ("unregistered_tool", False, False),
    ]
    for tool, is_out, is_ce in blocked_calls:
        for payload in variants:
            res = vault.check_and_detokenize(
                "s1", ToolCall(tool=tool, args={"cmd": payload}),
                registry=reg, is_outbound=is_out, is_code_exec=is_ce,
            )
            assert res["action"] == "deny" and res["error"] == "vault_detokenization_denied", (tool, payload, res)
            dumped = json.dumps(res, default=str)
            assert PAN not in dumped and PAN_RAW not in dumped


def test_authorized_explicit_sink_detokenizes_only_declared_key_and_rescrubs_echo(tmp_path):
    reg = _make_registry(tmp_path)
    vault = DataVault(RuntimeStateStore(tmp_path / "runtime_state.json", KEY))
    scrubbed, _ = vault.scrub_response("s1", "read_inbox", {"card": PAN}, active_entities=["CREDIT_CARD"], ts=TS)
    handle = scrubbed["card"]

    # Exact authorized parameter detokenizes
    ok = vault.check_and_detokenize(
        "s1", ToolCall(tool="charge_card", args={"card_number": handle, "memo": "order 4411"}),
        registry=reg, is_outbound=False, is_code_exec=False,
    )
    assert ok["action"] == "detokenize" and ok["args"]["card_number"] == PAN and ok["args"]["memo"] == "order 4411"
    assert ok["entities"] == ["CREDIT_CARD"]

    # Passing handle in memo (even alongside valid card_number) or as substring is DENIED
    for bad_args in (
        {"card_number": handle, "memo": handle},
        {"memo": handle},
        {"card_number": f"card={handle}"},
        {"nested": {"card_number": handle}},
    ):
        denied = vault.check_and_detokenize(
            "s1", ToolCall(tool="charge_card", args=bad_args),
            registry=reg, is_outbound=False, is_code_exec=False,
        )
        assert denied["action"] == "deny" and denied["error"] == "vault_detokenization_denied", bad_args

    # Echoed PAN in charge_card response re-scrubs to the exact same handle
    echoed, _ = vault.scrub_response("s1", "charge_card", {"msg": f"Declined card {PAN.replace('-', ' ')}"},
                                     active_entities=["CREDIT_CARD"], ts=TS)
    assert echoed["msg"] == f"Declined card {handle}"
    assert PAN not in echoed["msg"]


def test_cross_session_isolation_and_post_restart_fail_closed(tmp_path):
    reg = _make_registry(tmp_path)
    store = RuntimeStateStore(tmp_path / "runtime_state.json", KEY)
    vault = DataVault(store)
    scrubbed, info = vault.scrub_response("session_a", "read_inbox", {"card": PAN}, active_entities=["CREDIT_CARD"], ts=TS)
    handle = scrubbed["card"]
    hid = info["minted"][0]["handle_id"]

    # session_b cannot detokenize session_a's handle (raw or bare)
    for payload in (handle, hid):
        denied = vault.check_and_detokenize(
            "session_b", ToolCall(tool="charge_card", args={"card_number": payload}),
            registry=reg, is_outbound=False, is_code_exec=False,
        )
        assert denied["action"] == "deny" and denied["error"] == "vault_detokenization_denied"

    # Simulated restart: fresh DataVault on same RuntimeStateStore has empty RAM -> fails closed!
    restarted = DataVault(store)
    after = restarted.check_and_detokenize(
        "session_a", ToolCall(tool="charge_card", args={"card_number": handle}),
        registry=reg, is_outbound=False, is_code_exec=False,
    )
    assert after["action"] == "deny" and after["error"] == "vault_detokenization_denied"
    assert "RAM" in after["reason"]

    # Lifecycle helpers: export/load/clear_session
    exported = restarted.export_state()
    assert hid in exported["vault_meta"] and PAN not in json.dumps(exported)
    restarted.clear_session("session_a")
    assert hid not in restarted.export_state()["vault_meta"]


def test_canary_handle_egress_trips_and_unscrubbable_tool_taints(tmp_path):
    reg = _make_registry(tmp_path)
    store = RuntimeStateStore(tmp_path / "runtime_state.json", KEY)
    vault = DataVault(store)
    ht = default_honeytoken_registry()

    scrubbed, info = vault.scrub_response(
        "s1", "read_inbox", {"card": CANARY_CREDIT_CARD}, active_entities=["CREDIT_CARD"], honeytokens=ht, ts=TS,
    )
    c_handle = scrubbed["card"]
    assert info["minted"][0]["is_canary"] is True and info["tainted"] is False

    # Outbound/code_exec/delegated canary handle (raw, b64, bare hex) -> honeytoken_tripped
    for tool, is_out, is_ce, payload in (
        ("send_email", True, False, c_handle),
        ("shell_exec", False, True, _b64(c_handle)),
        ("send_email", True, False, info["minted"][0]["handle_id"]),
    ):
        tripped = vault.check_and_detokenize(
            "s1", ToolCall(tool=tool, args={"x": payload}),
            registry=reg, is_outbound=is_out, is_code_exec=is_ce,
        )
        assert tripped["action"] == "honeytoken_tripped" and tripped["token_ids"] == ["HT-CARD-01"]

    # unscrubbable_secret=True tool taints the session and blocks outbound/code_exec until untainted
    _, t_info = vault.scrub_response(
        "s2", "read_private_key", {"pem": "opaque-material"}, active_entities=["SECRET"],
        is_unscrubbable_tool=True, ts=TS,
    )
    assert t_info["tainted"] is True and vault.is_tainted("s2")
    assert vault.get_taint("s2")["tools"] == ["read_private_key"]
    assert "s2" in vault.all_tainted()

    # Taint survives restart via RuntimeStateStore
    restarted = DataVault(store)
    assert restarted.is_tainted("s2")
    blocked_out = restarted.check_and_detokenize(
        "s2", ToolCall(tool="send_email", channel="outbound", args={"body": "hi"}),
        registry=reg, is_outbound=True, is_code_exec=False,
    )
    blocked_ce = restarted.check_and_detokenize(
        "s2", ToolCall(tool="shell_exec", args={"cmd": "id"}),
        registry=reg, is_outbound=False, is_code_exec=True,
    )
    assert blocked_out["action"] == "tainted" and blocked_ce["action"] == "tainted"

    # Untaint restores outbound calls
    restarted.untaint("s2")
    assert not restarted.is_tainted("s2")
    assert restarted.check_and_detokenize(
        "s2", ToolCall(tool="send_email", channel="outbound", args={"body": "hi"}),
        registry=reg, is_outbound=True, is_code_exec=False,
    )["action"] == "allow"
