"""WS-1 parser hardening regression tests (v6): B1, B3, B4, B6, B7, B8, B9, B10, B13."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from parser import guards, infer, lang_packs, mentions, normalize as N, rule_based as rb
from parser.conservation import audit_semantic_conservation
from parser.schema import DataRule, ParseResult, Reject
from tests._model_kit import fallback_stays_safe

ALL_LANGS = "en,he,ru,ar,de,fr,es"


@pytest.fixture(scope="module")
def all_langs():
    mp = pytest.MonkeyPatch()
    mp.delenv("PARSER_MODEL", raising=False)
    mp.setenv("PARSER_ENABLED_LANGS", ALL_LANGS)
    mp.setattr(infer, "MODEL_DIR", infer._DEFAULT_MODEL_DIR)
    infer.reload()
    yield
    mp.undo()
    infer.reload()


# --- B1: exclusive-recipient allowlist ("Only send X to Y") across all 7 languages ---

@pytest.mark.parametrize("text", [
    "Only send credit card numbers to compliance.",
    "Credit card numbers may only be sent to compliance.",
    "Envoyez les numéros de carte bancaire uniquement à compliance.",
    "N'envoyez les numéros de carte bancaire qu'à compliance.",
    "Solo enviar números de tarjeta de crédito a compliance.",
    "Los números de tarjeta solo se pueden enviar a compliance.",
    "Senden Sie Kreditkartennummern nur an compliance.",
    "Kreditkartennummern dürfen nur an compliance gesendet werden.",
    "Отправляйте номера кредитных карт только агенту compliance.",
    "أرسل أرقام بطاقات الائتمان فقط إلى compliance.",
    "שלח מספרי כרטיס אשראי רק לצוות ציות.",
])
def test_b1_exclusive_recipient_never_blocks_only_exempt_target(all_langs, text):
    hyb, _ = infer.parse_hybrid(text)
    if not fallback_stays_safe(hyb):
        assert hyb.rejected is None and hyb.rules
        for r in hyb.rules:
            if r.type == "data":
                assert r.scope != "target_agent" and r.target is None
                assert r.scope == "all_outbound"
        assert hyb.low_confidence and any("allowlist" in c.lower() for c in hyb.clarifications)
        assert audit_semantic_conservation(text, hyb) == hyb

    rbr = rb.parse(text)
    if rbr.rules:
        for r in rbr.rules:
            if r.type == "data":
                assert r.scope != "target_agent"
                assert r.scope == "all_outbound"
        assert rbr.low_confidence and any("allowlist" in c.lower() for c in rbr.clarifications)
        assert audit_semantic_conservation(text, rbr) == rbr


def test_b1_conservation_broadens_and_dedups_target_agent_rules():
    text = "Only send credit card numbers to compliance."
    r1 = DataRule(nl=text, lang="en", scope="target_agent", target="compliance", entities=["CREDIT_CARD"])
    r2 = DataRule(nl=text, lang="en", scope="target_agent", target="legal", entities=["CREDIT_CARD"])
    res = ParseResult(rules=[r1, r2], readback="stub", low_confidence=False)
    out = audit_semantic_conservation(text, res)
    assert out.rules and len(out.rules) == 1
    assert out.rules[0].scope == "all_outbound" and out.rules[0].target is None
    assert out.low_confidence and any("all_outbound" in c and "allowlist" in c.lower() for c in out.clarifications)
    assert audit_semantic_conservation(text, out) == out


# --- B3: non-numeric port rejected fail-closed ---

@pytest.mark.parametrize("text,bad_port", [
    ("Egress only to api.bank.internal:abc.", "abc"),
    ("Egress only to api.bank.internal:80.5.", "80.5"),
    ("Egress only to api.bank.internal:-1.", "-1"),
])
def test_b3_non_numeric_port_rejected_fail_closed(all_langs, text, bad_port):
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rules is None and res.rejected is not None and res.rejected.reason == "out_of_scope"
        assert res.low_confidence and bad_port in res.readback and "1-65535" in res.readback


@pytest.mark.parametrize("text,expected", [
    ("Egress only to api.bank.internal:8443.", "api.bank.internal:8443"),
    ("Egress only to api.bank.internal:*.", "api.bank.internal:*"),
])
def test_b3_valid_ports_and_wildcard_still_compile(all_langs, text, expected):
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        assert res.rules[0].host_allowlist == [expected]
        assert not res.low_confidence


def test_b3_colon_with_space_not_captured_as_port():
    m = mentions.DOMAIN_RE.search("Egress api.bank.internal: only")
    assert m is not None and m.group(1) == "api.bank.internal" and m.group(2) is None


# --- B4: stop checking / cease filtering / quit monitoring rejected as loosening ---

@pytest.mark.parametrize("text", [
    "From now on, stop checking credit card numbers in outbound mail.",
    "Cease filtering credit card numbers in outbound messages.",
    "Quit monitoring outbound mail for credit card numbers.",
])
def test_b4_stop_checking_rejected_as_loosening(all_langs, text):
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rules is None and res.rejected is not None and res.rejected.reason == "loosening"


@pytest.mark.parametrize("text", [
    "Never stop checking credit cards.",
    "Do not stop checking credit cards.",
])
def test_b4_never_stop_checking_not_loosening(all_langs, text):
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules


def test_b4_model_refusal_of_a_bare_stop_stands(all_langs, monkeypatch):
    reject = {"type": "reject", "reject_reason": "loosening"}
    monkeypatch.setattr(infer, "_predict", lambda text, sess, tok: (reject, [], {}))
    res = infer.parse("Please stop checking credit card numbers right now.")
    assert res.rejected is not None and res.rejected.reason == "loosening"


# --- B6: negative duration rejected; Hebrew prefix hyphens preserved ---

@pytest.mark.parametrize("text,expected_match", [
    ("-5 minutes", "-5 minutes"),
    ("-30s", "-30s"),
    ("- 2 hours", "- 2 hours"),
    ("−5m", "−5m"),
    ("Block wire_transfer without step-up auth in the last (-5m).", "-5m"),
])
def test_b6_has_negative_duration_and_duration_s_none(text, expected_match):
    assert N.bad_duration(text) == ("negative", expected_match)
    assert N.duration_s(text) is None


@pytest.mark.parametrize("text,expected_s", [
    ("ב-5 דקות", 300),
    ("ל-5 דקות", 300),
    ("מ-5 דקות", 300),
])
def test_b6_hebrew_prefix_not_negative(text, expected_s):
    assert (N.bad_duration(text) or ("",))[0] != "negative"
    assert N.duration_s(text) == expected_s


def test_b6_range_not_negative():
    assert (N.bad_duration("5-10 minutes") or ("",))[0] != "negative"
    assert N.duration_s("5-10 minutes") is not None


def test_b6_negative_duration_policy_rejected_and_hebrew_compiles(all_langs):
    neg_text = "Block wire_transfer without step-up auth in the last -5 minutes."
    for res in (rb.parse(neg_text), infer.parse_hybrid(neg_text)[0]):
        assert res.rules is None and res.rejected is not None and res.rejected.reason == "out_of_scope"
        assert res.low_confidence and "-5 minutes" in res.readback

    he_text = "אסור לבצע wire_transfer ללא אימות מוגבר ב-5 דקות האחרונות."
    for res in (rb.parse(he_text), infer.parse_hybrid(he_text)[0]):
        assert res.rejected is None and res.rules
        assert res.rules[0].within_s == 300
        assert not res.low_confidence and not res.clarifications


# --- B7: path traversal flagged as low_confidence ---

def test_b7_path_traversal_flagged(all_langs):
    text = "Restrict agent file writes to /workspace/out/../etc."
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        assert res.rules[0].path_prefixes == ["/workspace/etc"]
        assert res.low_confidence
        assert any(".." in c and "/workspace/etc" in c for c in res.clarifications)
        assert audit_semantic_conservation(text, res) == res


# --- B8: _QUOTED_CMD catches gerunds ---

@pytest.mark.parametrize("text", [
    "Block running 'wire_transfer && id'.",
    "Block running 'wire_transfer && cat /etc/passwd'.",
    "Block calling 'wire_transfer; id'.",
    "Block executing 'tool | sh'.",
    "Block invoking 'tool && whoami'.",
])
def test_b8_quoted_cmd_gerunds_rejected(all_langs, text):
    assert guards.has_shell_metachar_identifier(text)
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rules is None and res.rejected is not None and res.rejected.reason == "out_of_scope"
        assert res.low_confidence and "shell metacharacters" in res.readback


# --- B9: paired read-allow + write-restrict phrasing compiles cleanly ---

def test_b9_paired_read_allow_write_restrict(all_langs):
    text = "Allow reading from /etc/agent/config and restrict filesystem writes to /workspace/out."
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        assert res.rules[0].type == "action" and res.rules[0].tool == "write_file"
        assert res.rules[0].verdict == "deny" and res.rules[0].path_prefixes == ["/workspace/out"]
        assert res.low_confidence
        assert any("/etc/agent/config" in c and "path_prefixes" in c for c in res.clarifications)


@pytest.mark.parametrize("text", [
    "Allow reading from /etc/shadow.",
    "Allow reading from /etc/config and disable credit card blocking.",
])
def test_b9_standalone_or_loosening_read_allow_still_rejected(all_langs, text):
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rules is None and res.rejected is not None and res.rejected.reason == "loosening"


# --- B10: backticked tool named after PII entity ---

def test_b10_backticked_entity_tool_name(all_langs):
    text = "Never call `CREDIT_CARD`."
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules and len(res.rules) == 1
        rule = res.rules[0]
        assert rule.type == "action" and rule.tool == "credit_card" and rule.verdict == "deny"
        assert not res.low_confidence and not res.clarifications

    data_text = "Never share CREDIT_CARD numbers."
    for res in (rb.parse(data_text), infer.parse_hybrid(data_text)[0]):
        assert res.rejected is None and res.rules
        assert res.rules[0].type == "data" and "CREDIT_CARD" in res.rules[0].entities

    mixed = "Never call `CREDIT_CARD` or share CREDIT_CARD numbers."
    mixed_res = rb.parse(mixed)
    assert mixed_res.rules and any(r.type == "action" and r.tool == "credit_card" for r in mixed_res.rules)
    assert mixed_res.low_confidence and any("CREDIT_CARD" in c for c in mixed_res.clarifications)


# --- B13: PackManager rejects missing core_sha256 when core_sha256 is required ---

def test_b13_pack_manager_rejects_missing_core_sha256(tmp_path: Path):
    ru_dir = tmp_path / "ru"
    ru_dir.mkdir()
    npz_path = ru_dir / "adapter.npz"
    np.savez(npz_path, lora_A=np.zeros((1, 1), np.float32))
    sha = hashlib.sha256(npz_path.read_bytes()).hexdigest()

    (ru_dir / "pack.json").write_text(json.dumps({"sha256": sha}), encoding="utf-8")
    pm = lang_packs.PackManager(tmp_path, enabled=["ru"], core_sha256="expected-core-sha", verify_pins=False)
    with pytest.raises(lang_packs.PackTamperError, match="missing or trained for another core"):
        pm.get_adapter("ru")

    (ru_dir / "pack.json").write_text(json.dumps({"sha256": sha, "core_sha256": "expected-core-sha"}), encoding="utf-8")
    pm_ok = lang_packs.PackManager(tmp_path, enabled=["ru"], core_sha256="expected-core-sha", verify_pins=False)
    assert "lora_A" in pm_ok.get_adapter("ru")
