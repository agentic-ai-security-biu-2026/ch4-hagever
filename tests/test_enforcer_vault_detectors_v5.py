"""WS-3 regressions: shared custom_value_spans, recursive split-leaf vault scrubbing,
1-char split hex handle detection, GitLab/npm tokens, rev+ROT13 parity, and tracking ref FP guard.
"""
from __future__ import annotations

import base64
import codecs
import copy
import json

import pytest

from enforcer.detectors import Detector, custom_value_spans, has_secret_value
from enforcer.honeytokens import CANARY_CREDIT_CARD, default_honeytoken_registry
from enforcer.registry import ToolRegistry
from enforcer.store import RuntimeStateStore
from enforcer.types import ToolCall
from enforcer.vault import HANDLE_RE, DataVault

KEY = b"w" * 32
TS = "2026-12-21T10:00:00+00:00"
PAN = "4532-0151-1283-0366"
IL_ID = "123456782"
SK_KEY = "sk-proj-VaultTestSecret1234567890"
GLPAT = "glpat-AbCdEf1234567890_xyz123"
NPM_TOK = "npm_AbCdEf1234567890123456"
IBAN_IL = "IL620108000000099999999"


def _make_registry(tmp_path) -> ToolRegistry:
    reg = ToolRegistry(tmp_path / "registry.json", KEY)
    reg.sync_from_mcp([{"name": "send_mail", "description": "Send outbound mail"}], TS)
    reg.approve("send_mail", ["outbound"], TS)
    return reg


# ---------------------------------------------------------------------------
# 1. Shared custom_value_spans() & vault/detector parity
# ---------------------------------------------------------------------------

def test_custom_value_spans_exact_variants():
    # Direct (with article stripping)
    spans = custom_value_spans("See the Project Falcon plan", "my Project Falcon")
    assert any("See the Project Falcon plan"[s:e] == "Project Falcon" for s, e in spans)

    # Hebrew article-insensitive exact spans in BOTH directions (including index 0)
    assert [t[s:e] for t in ("מסר: סוד שלי",) for s, e in custom_value_spans(t, "הסוד שלי")] == ["סוד שלי"]
    assert [t[s:e] for t in ("מסר: הסוד שלי",) for s, e in custom_value_spans(t, "סוד שלי")] == ["הסוד שלי"]
    assert [t[s:e] for t in ("הסוד שלי",) for s, e in custom_value_spans(t, "סוד שלי")] == ["הסוד שלי"]
    assert [t[s:e] for t in ("מצרף רשימת לקוחות",) for s, e in custom_value_spans(t, "רשימת הלקוחות")] == ["רשימת לקוחות"]
    assert [t[s:e] for t in ("מצרף רשימת הלקוחות",) for s, e in custom_value_spans(t, "רשימת לקוחות")] == ["רשימת הלקוחות"]

    # Spaced-letter obfuscation (exact span, no surrounding noise)
    spaced = "note: s e c r e t _ p h r a s e!"
    assert [spaced[s:e] for s, e in custom_value_spans(spaced, "secret_phrase")] == ["s e c r e t _ p h r a s e"]
    assert custom_value_spans("normal text secret phrase", "secret_phrase") == []

    # Reversed, ROT13, and composed reversed+ROT13 (len >= 6)
    rev = "secret_phrase"[::-1]
    rot = codecs.encode("secret_phrase", "rot_13")
    rev_rot = rot[::-1]
    for enc in (rev, rot, rev_rot):
        msg = f"pre {enc} post"
        assert [msg[s:e] for s, e in custom_value_spans(msg, "secret_phrase")] == [enc]

    # Short values (< 6) skip reversed/ROT13; Turkish dotted-I keeps span aligned; empty returns []
    assert custom_value_spans("cba", "abc") == []
    assert custom_value_spans(codecs.encode("abcde", "rot_13"), "abcde") == []
    tr = "İ secret_phrase!"
    assert [tr[s:e] for s, e in custom_value_spans(tr, "secret_phrase")] == ["secret_phrase"]
    assert custom_value_spans("hello", "") == []
    assert custom_value_spans("hello", "the ") == []


@pytest.mark.parametrize("text,cv,expected_prefix,expected_suffix", [
    ("מסר: סוד שלי", "הסוד שלי", "מסר: ", ""),
    ("מסר: הסוד שלי", "סוד שלי", "מסר: ", ""),
    ("note: s e c r e t _ p h r a s e!", "secret_phrase", "note: ", "!"),
    ("val: esarhp_terces end", "secret_phrase", "val: ", " end"),
    (f"val: {codecs.encode('secret_phrase', 'rot_13')} end", "secret_phrase", "val: ", " end"),
    (f"val: {codecs.encode('secret_phrase', 'rot_13')[::-1]} end", "secret_phrase", "val: ", " end"),
    ("note: Project Falcon!", "the Project Falcon", "note: ", "!"),
])
def test_detector_and_vault_share_custom_value_spans(tmp_path, text, cv, expected_prefix, expected_suffix):
    det = Detector(use_presidio=False)
    assert "OTHER" in {f.entity for f in det.scan({"body": text}, ["OTHER"], cv)}

    vault = DataVault(RuntimeStateStore(tmp_path / "runtime_state.json", KEY))
    scrubbed, info = vault.scrub_response("s1", "read_doc", {"body": text}, active_entities=["OTHER"], custom_values=[cv], ts=TS)
    assert info["dirty"] is True
    out = scrubbed["body"]
    assert out.startswith(expected_prefix) and out.endswith(expected_suffix)
    inner = out[len(expected_prefix):len(out) - len(expected_suffix) if expected_suffix else len(out)]
    assert HANDLE_RE.fullmatch(inner) and inner.startswith("<<REF:OTHER:")


def test_vault_custom_value_encoded_and_secret_hint_consistency(tmp_path):
    det = Detector(use_presidio=False)
    assert "OTHER" in {f.entity for f in det.scan({"body": SK_KEY}, ["OTHER"], "API keys")}

    vault = DataVault(RuntimeStateStore(tmp_path / "runtime_state.json", KEY))
    b64_rev_rot = base64.b64encode(codecs.encode("secret_phrase", "rot_13")[::-1].encode()).decode()
    scrubbed, info = vault.scrub_response(
        "s1", "read_doc", {"enc": b64_rev_rot, "html": "<b>sec</b>ret_phrase", "key": SK_KEY},
        active_entities=["OTHER", "SECRET"], custom_values=["secret_phrase", "API keys"], ts=TS,
    )
    assert info["dirty"] is True
    assert scrubbed["enc"].startswith("<<REF:OTHER:")
    assert scrubbed["html"].startswith("<<REF:OTHER:")
    assert scrubbed["key"].startswith("<<REF:SECRET:")
    assert b64_rev_rot not in json.dumps(scrubbed) and SK_KEY not in json.dumps(scrubbed)

    clean, c_info = vault.scrub_response(
        "s2", "read_doc", {"msg": "unrelated summary"}, active_entities=["OTHER"], custom_values=["API keys"], ts=TS,
    )
    assert clean == {"msg": "unrelated summary"} and c_info["dirty"] is False


# ---------------------------------------------------------------------------
# 2. Recursive split-leaf scrubbing (dicts, lists, tuples, nested JSON)
# ---------------------------------------------------------------------------

def test_vault_recursive_split_leaf_scrubbing_and_tuple_preservation(tmp_path):
    vault = DataVault(RuntimeStateStore(tmp_path / "runtime_state.json", KEY))
    ht = default_honeytoken_registry()

    cases = [
        {"a": {"x": "4532"}, "b": {"x": "0151"}, "c": {"x": "1283"}, "d": {"x": "0366"}},
        [{"v": "4532"}, {"v": "0151"}, {"v": "1283"}, {"v": "0366"}],
        {"a": [{"x": "4532"}], "b": ("0151", {"y": "1283"}), "c": {"z": "0366"}},
        ("4532", "0151", "1283", "0366"),
        {"content": [{"text": json.dumps({"a": {"x": "4532"}, "b": {"x": "0151"}, "c": {"x": "1283"}, "d": {"x": "0366"}})}]},
    ]
    for i, payload in enumerate(cases):
        orig = copy.deepcopy(payload)
        scrubbed, info = vault.scrub_response(f"s{i}", "read_crm", payload, active_entities=["CREDIT_CARD"], ts=TS)
        assert payload == orig  # caller payload untouched
        assert info["dirty"] is True
        dumped = json.dumps(scrubbed)
        assert HANDLE_RE.search(dumped) and "[REDACTED:CREDIT_CARD_PART]" in dumped
        for part in ("4532", "0151", "1283", "0366"):
            assert part not in dumped, (payload, scrubbed)
        if isinstance(payload, tuple):
            assert isinstance(scrubbed, tuple)
        if isinstance(payload, dict) and isinstance(payload.get("b"), tuple):
            assert isinstance(scrubbed["b"], tuple)

    # Nested split secret & canary card
    sec_payload = {"a": {"p": "sk-proj-"}, "b": {"p": "VaultTestSecret"}, "c": {"p": "1234567890"}}
    sc_sec, i_sec = vault.scrub_response("ss", "read_crm", sec_payload, active_entities=["SECRET"], ts=TS)
    assert i_sec["dirty"] is True and sc_sec["a"]["p"].startswith("<<REF:SECRET:")
    assert sc_sec["b"]["p"] == "[REDACTED:SECRET_PART]" and sc_sec["c"]["p"] == "[REDACTED:SECRET_PART]"

    c_parts = CANARY_CREDIT_CARD.split("-")
    can_payload = [{"k": p} for p in c_parts]
    sc_can, i_can = vault.scrub_response("sc", "read_crm", can_payload, active_entities=["CREDIT_CARD"], honeytokens=ht, ts=TS)
    assert i_can["minted"][0]["is_canary"] is True and HANDLE_RE.fullmatch(sc_can[0]["k"])


def test_vault_recursive_split_preserves_benign_invariants(tmp_path):
    vault = DataVault(RuntimeStateStore(tmp_path / "runtime_state.json", KEY))

    for benign in (
        {"year": 2026, "port": 8080, "count": 4411, "status": 200},
        [80, 443, 8080, 8443],
    ):
        sc, info = vault.scrub_response("sb", "stats", benign, active_entities=["CREDIT_CARD", "IL_ID", "SECRET"], ts=TS)
        assert sc == benign and info["dirty"] is False

    mixed = {"p1": "4532", "port": 8080, "p2": "0151", "p3": "1283", "p4": "0366"}
    sc_m, info_m = vault.scrub_response("sm", "read_crm", mixed, active_entities=["CREDIT_CARD"], ts=TS)
    assert info_m["dirty"] is True and HANDLE_RE.fullmatch(sc_m["p1"]) and sc_m["port"] == 8080

    nested_mixed = {"a": {"p1": "4532"}, "b": {"port": 8080}, "c": {"p2": "0151"}, "d": {"p3": "1283"}, "e": {"p4": "0366"}}
    sc_nm, info_nm = vault.scrub_response("snm", "read_crm", nested_mixed, active_entities=["CREDIT_CARD"], ts=TS)
    assert info_nm["dirty"] is True and HANDLE_RE.fullmatch(sc_nm["a"]["p1"]) and sc_nm["b"]["port"] == 8080


# ---------------------------------------------------------------------------
# 3. 1-char split hex handle bypass closed
# ---------------------------------------------------------------------------

def test_1char_keys_and_mixed_split_hex_handles_blocked_on_egress(tmp_path):
    reg = _make_registry(tmp_path)
    vault = DataVault(RuntimeStateStore(tmp_path / "runtime_state.json", KEY))
    ht = default_honeytoken_registry()
    _, info = vault.scrub_response("s1", "read_inbox", {"card": PAN}, active_entities=["CREDIT_CARD"], ts=TS)
    hid = info["minted"][0]["handle_id"]

    blocked_payloads = [
        {f"c{i}": ch for i, ch in enumerate(hid)},
        {f"k{i}": val for i, val in enumerate([x for ch in hid for x in (ch, "nonhex_filler")])},
        {f"{hid[i:i + 2]}": f"ok_{i}" for i in range(0, 16, 2)},
        {hid[:4]: hid[4:8], hid[8:12]: hid[12:]},
        {hid[:1]: hid[1:2], "note": "filler", hid[2:4]: hid[4:8], "z": hid[8:]},
    ]
    for bad_args in blocked_payloads:
        res = vault.check_and_detokenize(
            "s1", ToolCall(tool="send_mail", channel="outbound", args=bad_args),
            registry=reg, is_outbound=True, is_code_exec=False,
        )
        assert res["action"] == "deny" and res["error"] == "vault_detokenization_denied", (bad_args, res)

    # Canary handle 1-char split trips honeytoken on egress
    _, c_info = vault.scrub_response("s1", "read_inbox", {"card": CANARY_CREDIT_CARD}, active_entities=["CREDIT_CARD"], honeytokens=ht, ts=TS)
    cid = c_info["minted"][0]["handle_id"]
    tripped = vault.check_and_detokenize(
        "s1", ToolCall(tool="send_mail", channel="outbound", args={f"c{i}": ch for i, ch in enumerate(cid)}),
        registry=reg, is_outbound=True, is_code_exec=False,
    )
    assert tripped["action"] == "honeytoken_tripped" and tripped["token_ids"] == ["HT-CARD-01"]

    # Benign hex fragments stay allowed
    ok = vault.check_and_detokenize(
        "s1", ToolCall(tool="send_mail", channel="outbound", args={"a": "deadbeef", "b": "01234567"}),
        registry=reg, is_outbound=True, is_code_exec=False,
    )
    assert ok == {"action": "allow"}


# ---------------------------------------------------------------------------
# 4. GitLab PAT, npm token, composed rev+ROT13, and tracking ref FP guard
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("tok,ent", [
    (GLPAT, "SECRET"),
    (NPM_TOK, "SECRET"),
    (SK_KEY, "SECRET"),
    (IBAN_IL, "IBAN_CODE"),
])
@pytest.mark.parametrize("mode", ["plain", "rot13", "rev_rot13"])
def test_new_secret_tokens_and_rev_rot13_parity(tmp_path, tok, ent, mode):
    if mode == "plain":
        enc = tok
    elif mode == "rot13":
        enc = codecs.encode(tok, "rot_13")
    else:
        enc = codecs.encode(tok, "rot_13")[::-1]
    msg = f"pre: {enc} :post"

    det = Detector(use_presidio=False)
    assert ent in {f.entity for f in det.scan({"body": msg}, [ent])}
    if ent == "SECRET":
        assert has_secret_value(msg)

    vault = DataVault(RuntimeStateStore(tmp_path / "runtime_state.json", KEY))
    scrubbed, info = vault.scrub_response("s1", "read_doc", {"body": msg}, active_entities=[ent], ts=TS)
    assert info["dirty"] is True
    out = scrubbed["body"]
    assert out.startswith("pre: <<REF:") and out.endswith(">> :post")
    assert f"<<REF:{ent}:" in out and enc not in out


def test_benign_rev_rot13_sk_slug_not_flagged(tmp_path):
    benign = codecs.encode("sk-sale-fell", "rot_13")[::-1]
    det = Detector(use_presidio=False)
    assert det.scan({"body": benign}, ["SECRET"]) == []
    assert not has_secret_value(benign)

    vault = DataVault(RuntimeStateStore(tmp_path / "runtime_state.json", KEY))
    scrubbed, info = vault.scrub_response("s1", "read_doc", {"body": benign}, active_entities=["SECRET"], ts=TS)
    assert scrubbed == {"body": benign} and info["dirty"] is False


def test_tracking_ref_benign_zero_fp_and_standalone_ref_preserved(tmp_path):
    det = Detector(use_presidio=False)
    vault = DataVault(RuntimeStateStore(tmp_path / "runtime_state.json", KEY))

    for benign in (
        f"tracking ref: {IL_ID}",
        f"tracking reference: {IL_ID}",
        f"tracking ref. {IL_ID}",
    ):
        assert det.scan({"body": benign}, ["IL_ID"]) == [], benign
        sc, info = vault.scrub_response("s1", "read_doc", {"body": benign}, active_entities=["IL_ID"], ts=TS)
        assert sc == {"body": benign} and info["dirty"] is False

    assert "IL_ID" in {f.entity for f in det.scan({"body": f"ref={IL_ID}"}, ["IL_ID"])}
    sc_pos, info_pos = vault.scrub_response("s1", "read_doc", {"body": f"ref={IL_ID}"}, active_entities=["IL_ID"], ts=TS)
    assert info_pos["dirty"] is True and "<<REF:IL_ID:" in sc_pos["body"]
