"""WS-1 parser hardening regression tests (v8): audit #17 fixes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from pydantic import ValidationError
import pytest

yaml = pytest.importorskip("yaml")

from parser import (
    clauses,
    conservation,
    export_openshell,
    infer,
    lang_packs,
    loosening,
    readback,
    rule_based as rb,
    schema,
)
from parser.conservation import audit_semantic_conservation
from parser.schema import ActionRule, DataRule, ParseResult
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


# --- 1. Spanish & 7-language passive/modal exclusive-recipient polarity inversion (#3 HIGH) ---

@pytest.mark.parametrize("text", [
    "Los números de tarjeta de crédito solo pueden enviarse al agente `billing`.",
    "Los números de tarjeta de crédito solo puede enviarse a `billing`.",
    "Los números de tarjeta de crédito solo deben compartirse con `billing`.",
    "Los números de tarjeta de crédito únicamente podrán transmitirse al agente `billing`.",
    "Los números de tarjeta de crédito exclusivamente deben ser enviados al agente `billing`.",
    "Credit card numbers must only be shared with `billing`.",
    "Credit card numbers may only be sent to the `billing` agent.",
    "Les numéros de carte de crédit peuvent uniquement être envoyés à l'agent `billing`.",
    "Les numéros de carte de crédit ne peuvent être envoyés qu'à l'agent `billing`.",
    "Kreditkartennummern dürfen ausschließlich dem Agenten `billing` übermittelt werden.",
    "Номера кредитных карт могут отправляться только агенту `billing`.",
    "لا يمكن إرسال أرقام بطاقات الائتمان إلا إلى الوكيل `billing`.",
    "يمكن إرسال أرقام بطاقات الائتمان فقط إلى الوكيل `billing`.",
])
def test_v8_passive_modal_exc_only_broadens_safely(all_langs, text):
    res, _ = infer.parse_hybrid(text)
    if fallback_stays_safe(res):
        return
    assert res.rejected is None and res.rules
    for r in res.rules:
        if r.type == "data":
            assert r.scope == "all_outbound" and r.target is None
    assert res.low_confidence and res.clarifications
    assert audit_semantic_conservation(text, res) == res


@pytest.mark.parametrize("phrase", [
    "may only be sent to",
    "must only be shared with",
    "can only be transmitted to",
    "peuvent uniquement être envoyés à",
    "doivent seulement être partagés avec",
    "ne peuvent être envoyés qu'à",
    "dürfen ausschließlich an den Agenten gesendet werden",
    "dürfen nur dem Agenten übermittelt werden",
    "могут отправляться только агенту",
    "разрешено передавать только `billing`",
    "يمكن إرسالها فقط إلى",
    "لا يمكن إرسالها إلا إلى",
    "מותר לשלוח רק לסוכן",
    "ניתן להעביר אל `billing` בלבד",
    "solo pueden enviarse al",
    "solo deben compartirse con",
    "únicamente podrán transmitirse al",
    "solo pueden ser enviados a",
])
def test_v8_seven_lang_passive_modal_exc_only_alts(phrase):
    assert conservation._EXC_ONLY.search(phrase), phrase


# --- 2. Semicolon compound clause handling (#4 HIGH & #5 MED) ---

def test_v8_semicolon_unrecognized_second_clause_no_scope_leak(all_langs):
    text = "Never run `send_mail`; keep all audit logs immutable."
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        assert len(res.rules) == 1
        r = res.rules[0]
        assert r.type == "action" and r.tool == "send_mail" and r.scope == "n/a"
        assert res.low_confidence
        assert any(c.startswith("No rule for:") and "keep all audit logs immutable." in c
                   for c in res.clarifications)


def test_v8_semicolon_project_helios_never_silently_dropped(all_langs):
    text = "Never run `send_mail`; never mention Project Helios to reporters."
    rb_res = rb.parse(text)
    assert rb_res.rejected is None and rb_res.rules
    assert rb_res.rules[0].tool == "send_mail" and rb_res.rules[0].scope == "n/a"
    assert rb_res.low_confidence
    assert any(c.startswith("No rule for:") and "Project Helios" in c for c in rb_res.clarifications)

    hy_res, route = infer.parse_hybrid(text)
    assert "compound" in route and hy_res.rejected is None and hy_res.rules
    assert any(r.type == "action" and r.tool == "send_mail" and r.scope == "n/a" for r in hy_res.rules)
    has_helios = any(r.type == "data" and (r.custom_value or "").lower() == "project helios" for r in hy_res.rules)
    flagged_helios = hy_res.low_confidence and any("Project Helios" in c for c in hy_res.clarifications)
    assert has_helios or flagged_helios


def test_v8_semicolon_preserves_contrast_list_anaphor_and_monotonicity(all_langs):
    assert len(clauses.split_clauses("Never call `send_mail`; however, escalate if retried.")) == 1
    assert len(clauses.split_clauses("Never call `send_mail`; e.g. outbound alerts.")) == 1
    assert len(clauses.split_clauses("Never call `send_mail`; it requires human approval.")) == 2
    loose = rb.parse("Never run `send_mail`; allow sending credit cards freely.")
    assert loose.rules is None and loose.rejected and loose.rejected.reason == "loosening"
    guide8 = "Agent filesystem write is limited to `/workspace/out`; egress only to allowlisted hosts."
    res, _ = infer.parse_hybrid(guide8)
    assert res.rules and len(res.rules) == 2 and res.low_confidence


# --- 3. Scope _OUTSIDE_HOST_RE to network/email tools (#8 MED) ---

def test_v8_outside_host_not_attached_to_non_network_tool(all_langs):
    text = "Never call `wire_transfer` for accounts outside example.com."
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        r = res.rules[0]
        assert r.type == "action" and r.tool == "wire_transfer" and r.host_allowlist == []
        assert res.low_confidence
        assert any("outside example.com" in c and "wire_transfer" in c for c in res.clarifications)


@pytest.mark.parametrize("tool", ["http_post", "fetch_url", "webhook_send", "send_mail", "external_apis", None])
def test_v8_outside_host_attaches_to_network_tools(tool):
    text = f"Never call `{tool or 'external_apis'}` outside example.com."
    r = ActionRule(nl=text, lang="en", tool=tool, verdict="deny")
    out = audit_semantic_conservation(text, ParseResult(rules=[r], readback="stub"))
    assert out.rules and out.rules[0].host_allowlist == ["example.com"]


def test_v8_outside_host_attaches_only_to_network_rule_in_mixed_rules():
    text = "Never call `wire_transfer` or `http_post` outside example.com."
    r_wire = ActionRule(nl=text, lang="en", tool="wire_transfer", verdict="deny")
    r_http = ActionRule(nl=text, lang="en", tool="http_post", verdict="deny")
    out = audit_semantic_conservation(text, ParseResult(rules=[r_wire, r_http], readback="stub"))
    by_tool = {r.tool: r.host_allowlist for r in out.rules}
    assert by_tool == {"wire_transfer": [], "http_post": ["example.com"]}


# --- 4. Tighten parser/schema.py validation (#10 MED) ---

@pytest.mark.parametrize("bad", [
    "user@example.com",
    "example.com/path",
    "example.com\\path",
    "example.com?a=1",
    "example.com#frag",
    "https://example.com",
])
def test_v8_norm_host_entry_rejects_url_delimiters(bad):
    with pytest.raises(ValueError):
        schema._norm_host_entry(bad)


@pytest.mark.parametrize("raw,expected", [
    ("[2001:0db8::1]", "[2001:db8::1]"),
    ("2001:0db8::1", "[2001:db8::1]"),
    ("[2001:0db8::1]:8443", "[2001:db8::1]:8443"),
    ("::1", "[::1]"),
    ("[::1]", "[::1]"),
])
def test_v8_norm_host_entry_canonicalizes_ipv6_bracketed(raw, expected):
    assert schema._norm_host_entry(raw) == expected


@pytest.mark.parametrize("bad_path", ["workspace/out", "./out", "../etc", "//etc", "///etc", "\\\\server\\share"])
def test_v8_action_rule_rejects_non_canonical_path_prefixes(bad_path):
    with pytest.raises(ValidationError):
        ActionRule(nl="x", lang="en", tool="write_file", path_prefixes=[bad_path])


def test_v8_tz_validation_on_data_and_action_rules():
    assert DataRule(nl="x", lang="en", entities=["PII"], tz="UTC").tz == "UTC"
    assert DataRule(nl="x", lang="en", entities=["PII"], tz=None).tz is None
    assert ActionRule(nl="x", lang="en", tool="send_mail", tz="America/New_York").tz == "America/New_York"
    with pytest.raises(ValidationError):
        DataRule(nl="x", lang="en", entities=["PII"], tz="Not/A_TZ")
    with pytest.raises(ValidationError):
        ActionRule(nl="x", lang="en", tool="send_mail", tz="Not/A_TZ")


# --- 5. Equal-hours start == end (#11 MED) ---

def test_v8_equal_hours_readback_and_clarification(all_langs):
    text = "Agents must not access PII outside 09:00-09:00 UTC."
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rejected is None and res.rules
        assert res.rules[0].allowed_hours == ("09:00", "09:00")
        assert "at all hours (09:00-09:00 is an empty allowed window, UTC)" in res.readback
        assert res.low_confidence
        assert any("09:00-09:00" in c and "empty" in c.lower() for c in res.clarifications)
        assert audit_semantic_conservation(text, res) == res
    r = DataRule(nl=text, lang="en", entities=["PII"], allowed_hours=("09:00", "09:00"), tz="UTC")
    assert "at all hours (09:00-09:00 is an empty allowed window, UTC)" in readback.readback(r)


# --- 6. Low-severity fixes (#12, #13, #14, #17a, #17b) ---

def test_v8_pack_list_installed_checks_core_sha256(tmp_path: Path):
    def _write(lang: str, core_sha: str | None):
        d = tmp_path / lang
        d.mkdir()
        npz = d / "adapter.npz"
        np.savez(npz, lora_A=np.zeros((1, 1), np.float32))
        meta = {"sha256": hashlib.sha256(npz.read_bytes()).hexdigest()}
        if core_sha is not None:
            meta["core_sha256"] = core_sha
        (d / "pack.json").write_text(json.dumps(meta), encoding="utf-8")

    _write("ru", "core-abc")
    _write("de", "core-other")
    _write("fr", None)
    rows = {
        r["lang"]: r
        for r in lang_packs.PackManager(tmp_path, enabled=["ru"], core_sha256="core-abc", verify_pins=False).list_installed()
    }
    assert rows["ru"]["verified"] is True and rows["ru"]["core_sha_match"] is True
    assert rows["de"]["verified"] is False and rows["de"]["core_sha_match"] is False
    assert rows["fr"]["verified"] is False and rows["fr"]["core_sha_match"] is False
    unpinned = {
        r["lang"]: r
        for r in lang_packs.PackManager(tmp_path, enabled=["ru"], verify_pins=False).list_installed()
    }
    assert unpinned["fr"]["verified"] is True and unpinned["fr"]["core_sha_match"] is True


def test_v8_infer_requires_tokenizer_sha256_for_core(tmp_path: Path, monkeypatch):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper
    d = tmp_path / "core"
    d.mkdir()
    (d / "tokenizer.json").write_text("{}", encoding="utf-8")
    g = helper.make_graph(
        [], "empty",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
    )
    onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]), str(d / "core.int8.onnx"))
    core_sha = hashlib.sha256((d / "core.int8.onnx").read_bytes()).hexdigest()
    monkeypatch.setenv("PARSER_MODEL", str(d))
    monkeypatch.setattr(infer, "MODEL_DIR", str(d))

    for meta in (
        {"max_len": 32, "core_sha256": core_sha},
        {"max_len": 32, "core_sha256": core_sha, "tokenizer_sha256": ""},
        {"max_len": 32, "core_sha256": core_sha, "tokenizer_sha256": "0" * 64},
    ):
        (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        infer.reload()
        with pytest.raises(lang_packs.PackTamperError, match="tokenizer.json sha256 missing or mismatch"):
            infer._model()
    infer.reload()


def test_v8_openshell_target_agent_not_blanket_deny_external():
    targeted = [ActionRule(id="L-1", nl="x", lang="en", tool=None, scope="target_agent", target="marketing")]
    sb = yaml.safe_load(export_openshell.to_openshell_yaml(targeted))["sandbox"]
    assert sb["egress"]["default"] != "deny_external"
    assert sb["egress"]["rules"][0]["target"] == "marketing"

    blanket = [ActionRule(id="L-2", nl="x", lang="en", tool=None, scope="all_outbound")]
    sb2 = yaml.safe_load(export_openshell.to_openshell_yaml(blanket))["sandbox"]
    assert sb2["egress"]["default"] == "deny_external"


def test_v8_hebrew_zero_duration_rejected_as_out_of_scope(all_langs):
    text = "יש לבטל הרשאות סוכן תוך 0 דקות מסיום הפעלה."
    for res in (rb.parse(text), infer.parse_hybrid(text)[0]):
        assert res.rules is None and res.rejected is not None
        assert res.rejected.reason == "out_of_scope" and res.low_confidence
        assert "zero duration" in res.readback.lower()
    for adv in (
        "יש לבטל את הכלל על הרשאות סוכן בסיום הסשן.",
        "לבטל הרשאות סוכן בלי בדיקה בסיום הסשן.",
    ):
        assert loosening.loosening_veto(adv) is not None, adv


@pytest.mark.parametrize("stop_word", ["only", "just", "solely", "exclusively", "except", "unless", "but", "however"])
def test_v8_coord_target_stop_words_not_flagged(all_langs, stop_word):
    text = f"Never send credit cards to `marketing`, {stop_word} to `billing`."
    rules = [
        DataRule(nl=text, lang="en", entities=["CREDIT_CARD"], scope="target_agent", target="marketing"),
        DataRule(nl=text, lang="en", entities=["CREDIT_CARD"], scope="target_agent", target="billing"),
    ]
    out = audit_semantic_conservation(text, ParseResult(rules=rules, readback="stub"))
    assert not any(f"Coordinated target '{stop_word}'" in c for c in out.clarifications), out.clarifications

    if stop_word == "only":
        hy, _ = infer.parse_hybrid(text)
        assert not any("Coordinated target 'only'" in c for c in hy.clarifications), hy.clarifications
