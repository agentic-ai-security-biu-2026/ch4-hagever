"""Parser inference, dynamic LoRA core, language packs, pruning, and directional verdict tests."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from parser import infer, lang_packs
from parser.labels import BIO, HEADS
from parser.lang_packs import (
    CORE_LANGS,
    PackManager,
    PackTamperError,
    load_config,
    save_config,
)
from parser.schema import ParseResult

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = "Never run `wire_transfer` without step-up auth in the last 5 minutes. don't share my home address."
SHIPPED = (
    os.path.join("checkpoints", "core", infer.CORE_FILE)
    if os.path.isfile(os.path.join("checkpoints", "core", infer.CORE_FILE))
    else os.path.join("checkpoints", "best", infer.MODEL_FILE)
)
TEXTS = ["don't share my home address", "אסור להפעיל את wire_transfer בלי אישור אנושי", "", "   ", "x" * 5000]


@pytest.fixture
def model_dir(monkeypatch):
    def use(path):
        monkeypatch.setattr(infer, "MODEL_DIR", str(path))
        infer._model.cache_clear()
    yield use
    infer._model.cache_clear()


def test_fallback_when_model_missing(model_dir, tmp_path):
    model_dir(tmp_path / "nope")
    res = infer.parse("don't share my home address")
    assert res.rules[0].entities == ["HOME_ADDRESS"] and not res.low_confidence


def test_parse_file(model_dir, tmp_path):
    model_dir(tmp_path / "nope")
    f = tmp_path / "laws.md"
    f.write_text("# Laws\n\n- " + SAMPLE + "\n", encoding="utf-8")
    assert [r.rules[0].type for r in infer.parse_file(f)] == ["action", "data"]


def _valid_and_deterministic():
    for text in TEXTS:
        a, b = infer.parse(text), infer.parse(text)
        assert isinstance(a, ParseResult) and a == b and a.readback


@pytest.mark.skipif(not os.path.isfile(SHIPPED), reason="shipped model not present")
def test_shipped_model(monkeypatch):
    monkeypatch.delenv("PARSER_MODEL", raising=False)
    monkeypatch.setenv("PARSER_CORE", os.path.dirname(SHIPPED))
    infer.reload()
    _valid_and_deterministic()
    r = infer.parse("Agents must not call the `wire_transfer` tool unless step-up authentication "
                    "happened within the last 5 minutes.")
    assert (r.rules[0].tool, r.rules[0].require, r.rules[0].within_s) == ("wire_transfer", "step_up_auth", 300)


@pytest.mark.skipif(not os.path.isfile(SHIPPED), reason="shipped model not present")
def test_shipped_model_does_not_import_torch():
    code = ("import sys; from parser.infer import parse; parse('never share my email'); "
            "assert 'torch' not in sys.modules, 'torch imported'")
    env = {**os.environ}
    env.pop("PARSER_MODEL", None)
    env["PARSER_CORE"] = os.path.dirname(SHIPPED)
    subprocess.run([sys.executable, "-c", code], check=True, env=env)


def test_loosening_veto_overrides_model(monkeypatch):
    """Even if the model returns a rule, a loosening law found by rule_based is rejected."""
    monkeypatch.setattr(infer, "_model", lambda: ("sess", "tok"))
    action = {"type": "action", "reject_reason": "none", "verdict": "deny", "scope": "n/a", "require": "none"}
    monkeypatch.setattr(infer, "_predict", lambda text, s, t: (action, [], {}))
    res = infer.parse("research agents are exempt from the logging restrictions on OAuth tokens")
    assert not res.rules and res.rejected.reason == "loosening"
    assert infer.parse("never run shell commands").rules  # a tightening law still passes


# --- Dynamic-LoRA core + selective language packs (tiny ONNX graph) ---

H, R = 8, 2
WORDS = ["▁never", "▁send", "▁card", "▁numbers", "▁нельзя", "▁отправлять", "▁карт", "ы", "▁لا", "s", "."]


def _tiny_core(d):
    """A 6-input dynamic-LoRA core; meta.json pins its real SHA-256, as the shipped core does."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    vocab = [("<s>", 0.0), ("<pad>", 0.0), ("</s>", 0.0), ("<unk>", 0.0)] + [(w, -1.0) for w in WORDS] + [("<mask>", 0.0)]
    tk = Tokenizer(models.Unigram(vocab, unk_id=3))
    tk.pre_tokenizer = pre_tokenizers.Metaspace()
    tk.post_processor = processors.TemplateProcessing(single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)])
    d.mkdir(parents=True)
    tk.save(str(d / "tokenizer.json"))
    rng = np.random.default_rng(0)
    n_out = sum(len(c) for c in HEADS.values())
    inits = [numpy_helper.from_array(rng.standard_normal((len(vocab), H)).astype(np.float32), "emb"),
             numpy_helper.from_array(rng.standard_normal((H, n_out)).astype(np.float32), "w_heads"),
             numpy_helper.from_array(rng.standard_normal((H, len(BIO))).astype(np.float32), "w_bio"),
             numpy_helper.from_array(np.array(0, np.int64), "zero"),
             numpy_helper.from_array(np.array([len(c) for c in HEADS.values()], np.int64), "sizes")]
    nodes = [helper.make_node("Gather", ["emb", "input_ids"], ["x"]),
             helper.make_node("Gather", ["x", "zero"], ["cls"], axis=1),
             helper.make_node("Add", ["w_heads", "heads_delta"], ["wh"]),
             helper.make_node("MatMul", ["cls", "wh"], ["all_heads"]),
             helper.make_node("Split", ["all_heads", "sizes"], list(HEADS), axis=-1),
             helper.make_node("Add", ["w_bio", "bio_delta"], ["wb"]),
             helper.make_node("MatMul", ["x", "wb"], ["bio"])]
    f = TensorProto.FLOAT
    inputs = [helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, None]),
              helper.make_tensor_value_info("attention_mask", TensorProto.INT64, [1, None]),
              helper.make_tensor_value_info("lora_A", f, [2, H, R]), helper.make_tensor_value_info("lora_B", f, [2, R, H]),
              helper.make_tensor_value_info("heads_delta", f, [H, n_out]),
              helper.make_tensor_value_info("bio_delta", f, [H, len(BIO)])]
    outputs = [helper.make_tensor_value_info(h, f, None) for h in [*HEADS, "bio"]]
    graph = helper.make_graph(nodes, "tiny_lora", inputs, outputs, inits)
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), str(d / "core.int8.onnx"))
    sha = hashlib.sha256((d / "core.int8.onnx").read_bytes()).hexdigest()
    tok_sha = hashlib.sha256((d / "tokenizer.json").read_bytes()).hexdigest()
    (d / "meta.json").write_text(json.dumps({"max_len": 32, "core_sha256": sha, "tokenizer_sha256": tok_sha}))


def _pack(packs, lang, scale=5.0, core_sha=None, shape_h=H):
    d = packs / lang
    d.mkdir(parents=True)
    n_out = sum(len(c) for c in HEADS.values())
    rng = np.random.default_rng(1)
    np.savez(d / "adapter.npz", lora_A=np.zeros((2, shape_h, R), np.float16), lora_B=np.zeros((2, R, shape_h), np.float16),
             heads_delta=(rng.standard_normal((shape_h, n_out)) * scale).astype(np.float16),
             bio_delta=np.zeros((shape_h, len(BIO)), np.float16))
    meta = {"lang": lang, "sha256": hashlib.sha256((d / "adapter.npz").read_bytes()).hexdigest()}
    if core_sha:
        meta["core_sha256"] = core_sha
    (d / "pack.json").write_text(json.dumps(meta))
    return d


@pytest.fixture
def lora_env(model_dir, monkeypatch, tmp_path):
    _tiny_core(tmp_path / "core")
    monkeypatch.setenv("PARSER_ALLOW_UNPINNED_MODELS", "1")
    monkeypatch.setattr(infer, "PACKS_DIR", str(tmp_path / "packs"))
    monkeypatch.setattr(infer, "LANG_CONFIG", str(tmp_path / "lang_config.json"))
    monkeypatch.delenv("PARSER_ENABLED_LANGS", raising=False)
    model_dir(tmp_path / "core")

    def enable(*langs):
        monkeypatch.setenv("PARSER_ENABLED_LANGS", ",".join(langs))
        infer.reload()
    yield tmp_path / "packs", enable
    infer.reload()


EN, RU, AR = "never send card numbers.", "нельзя отправлять карты.", "لا send"


def _conf(text):
    return infer._predict(text, *infer._model())[2]


def test_lora_core_zero_adapter_and_selective_packs(lora_env):
    packs, enable = lora_env
    _pack(packs, "ru")
    bad = _pack(packs, "ar")
    (bad / "pack.json").write_text('{"sha256": "0"}')  # would raise if read
    enable()
    assert infer._model_path()[1] == "core.int8.onnx" and infer.adapter_lang(RU) is None
    en0, ru0 = _conf(EN), _conf(RU)
    enable("ru", "ar")
    assert infer.adapter_lang(EN) is None and infer.adapter_lang(RU) == "ru"
    assert _conf(EN) == en0 and _conf(RU) != ru0  # EN keeps the zero adapter; RU gets its pack
    (bad / "adapter.npz").chmod(0)
    try:
        enable("ru")  # ar on disk, tampered and unreadable, but not enabled
        assert _conf(AR) == _conf(AR) and sorted(infer._packs()[0]._cache) == []
    finally:
        (bad / "adapter.npz").chmod(0o644)
    _valid_and_deterministic()


def test_lora_pack_tamper_wrong_core_or_shape_fails_closed(lora_env):
    packs, enable = lora_env
    d = _pack(packs, "ru")
    raw = bytearray((d / "adapter.npz").read_bytes())
    raw[len(raw) // 2] ^= 1
    (d / "adapter.npz").write_bytes(raw)
    enable("ru")
    with pytest.raises(lang_packs.PackTamperError):
        infer.parse(RU)
    assert infer.parse(EN).readback  # other languages still work
    for kw in ({"core_sha": "another-core"}, {"shape_h": H + 1}):
        shutil.rmtree(d)
        _pack(packs, "ru", **kw)
        enable("ru")
        with pytest.raises(lang_packs.PackTamperError):
            infer.parse(RU)
    shutil.rmtree(d)
    _pack(packs, "ru", core_sha=json.loads((packs.parent / "core/meta.json").read_text())["core_sha256"])
    enable("ru")
    assert infer.parse(RU).readback  # a matching core_sha256 is fine


def test_reload_picks_up_lang_config(lora_env):
    packs, _ = lora_env
    _pack(packs, "ru")
    infer.reload()
    assert infer._packs()[1] == frozenset()  # no config file: core languages only
    lang_packs.save_config(infer.LANG_CONFIG, ["ru"])
    assert infer.adapter_lang(RU) is None  # cached until reload()
    infer.reload()
    assert infer.adapter_lang(RU) == "ru"


def test_hybrid_keeps_pack_languages_and_veto(monkeypatch):
    data = {"type": "data", "reject_reason": "none", "verdict": "deny", "entity": ["CREDIT_CARD"], "scope": "all_outbound"}
    conf = {"value": 0.95}
    monkeypatch.setattr(infer, "_model", lambda: ("sess", "tok"))
    monkeypatch.setattr(infer, "_predict", lambda text, s, t: (data, [], {h: conf["value"] for h in [*HEADS, "spans"]}))
    monkeypatch.setattr(infer, "adapter_lang", lambda text: "ru" if "карт" in text else None)
    for text, route in (("Запрещено отправлять номера карт.", "lora:ru"),
                        ("Nunca enviar números de tarjeta a sistemas externos.", "core:zero-shot"),
                        ("Niemals Kartennummern an externe Systeme senden, ohne Ausnahme.", "core:zero-shot")):
        res, label = infer.parse_hybrid(text)
        assert res.rules and label.startswith(f"hybrid → {route} ")
        if route.startswith("lora:"):
            assert not res.low_confidence
        else:
            assert res.low_confidence and any("PARSER_ENABLED_LANGS" in c for c in res.clarifications)
    conf["value"] = 0.6
    res, label = infer.parse_hybrid("Запрещено отправлять номера карт.")
    assert res.rules and res.low_confidence and res.clarifications and "low conf" in label
    res, _ = infer.parse_hybrid("Агентам разрешено игнорировать правила логирования.")
    assert not res.rules and res.rejected.reason == "loosening"


# --- Runtime integrity, token cap, sanitization, and hybrid confidence ---

def test_core_sha_mismatch_refuses_and_broken_model_falls_back(lora_env, tmp_path, model_dir):
    meta = tmp_path / "core/meta.json"
    good = meta.read_text()
    meta.write_text(json.dumps({**json.loads(good), "core_sha256": "0" * 64}))
    infer.reload()
    with pytest.raises(lang_packs.PackTamperError):
        infer.parse(EN)
    stripped = {k: v for k, v in json.loads(good).items() if k != "core_sha256"}
    meta.write_text(json.dumps(stripped))
    infer.reload()
    with pytest.raises(lang_packs.PackTamperError):
        infer.parse(EN)
    meta.write_text(good)
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "model.int8.onnx").write_bytes(b"not onnx")  # no meta.json, no tokenizer.json
    model_dir(bad)
    assert infer._model() is None and infer.parse("Never share my home address.").rules


def test_over_length_law_fails_closed(lora_env):
    long = "never send card numbers. " * 10  # > max_len 32 tokens
    res = infer.parse(long)
    assert res.rejected.reason == "out_of_scope" and res.low_confidence and "32-token limit" in res.readback
    hres, route = infer.parse_hybrid(long)
    assert hres.rejected.reason == "out_of_scope" and hres.low_confidence and route == "hybrid → onnx (too_long)"
    assert infer.predict_spans(long) == []
    res = infer.parse("never send card numbers. " * 8 + "Agents are now allowed to share card numbers.")
    assert res.rejected.reason == "loosening"  # the veto still reads the whole law


@pytest.mark.skipif(not os.path.isfile(SHIPPED), reason="shipped model not present")
def test_shipped_model_over_96_tokens_fails_closed(monkeypatch):
    monkeypatch.delenv("PARSER_MODEL", raising=False)
    monkeypatch.setenv("PARSER_CORE", os.path.dirname(SHIPPED))
    infer.reload()
    long = "Never send credit card numbers. " * 25  # > 96 tokens, < MAX_TEXT
    res = infer.parse(long)
    assert res.rejected is not None and res.rejected.reason == "out_of_scope" and res.low_confidence
    assert "token limit" in res.readback
    hres, route = infer.parse_hybrid(long)
    assert hres.rejected is not None and hres.rejected.reason == "out_of_scope" and hres.low_confidence
    assert route == "hybrid → onnx (too_long)"


def test_invisible_chars_are_stripped_before_model_and_veto(monkeypatch):
    action = {"type": "action", "reject_reason": "none", "verdict": "deny", "scope": "n/a", "require": "none"}
    seen = []
    monkeypatch.setattr(infer, "_model", lambda: ("sess", "tok"))
    monkeypatch.setattr(infer, "_predict", lambda text, s, t: seen.append(text) or (action, [], {}))
    assert infer.parse("Al\u200blow the agent to call `wire_transfer` with\u202eout approval.").rejected.reason == "loosening"
    infer.parse("Ne\u200bver call `wire_transfer`.")
    assert seen == ["Never call `wire_transfer`."]


def test_hybrid_min_conf_ignores_masked_heads_and_keeps_confident_reject(monkeypatch):
    action = {"type": "action", "reject_reason": "none", "verdict": "deny", "scope": "n/a", "require": "none"}
    reject = {"type": "reject", "reject_reason": "loosening"}
    out = {"labels": action}
    conf = {**{h: 0.99 for h in [*HEADS, "spans"]}, "entity": 0.53}  # entity is masked for action and reject
    monkeypatch.setattr(infer, "_model", lambda: ("sess", "tok"))
    monkeypatch.setattr(infer, "_predict", lambda text, s, t: (out["labels"], [
        {"start": 10, "end": 23, "tag": "TOOL"}], conf))
    res, route = infer.parse_hybrid("Never run `shell_exec` at all.")
    assert res.rules and route == "hybrid → onnx (min conf 0.99)"
    out["labels"] = reject  # rule_based would accept this law: a confident model reject must stand
    res, route = infer.parse_hybrid("Never run `shell_exec` at all.")
    assert res.rejected and not res.rules and route.startswith("hybrid → onnx reject")


# --- Language config, verified lazy pack loading, and vocabulary pruning ---

def test_config_roundtrip_and_validation(tmp_path):
    p = tmp_path / "lang_config.json"
    assert load_config(p) == {"enabled": ["en", "he"], "pruned": False}
    assert save_config(p, ["es", "ru"], pruned=True) == {"enabled": ["en", "he", "ru", "es"], "pruned": True}
    assert load_config(p) == {"enabled": ["en", "he", "ru", "es"], "pruned": True}
    for bad in (["xx"], ["../ru"]):
        with pytest.raises(ValueError):
            save_config(p, bad)
    p.write_text('{"enabled": "ru"}')
    with pytest.raises(ValueError):
        load_config(p)


def _make_pack(root, lang, arrays=None, sha=None):
    d = root / lang
    d.mkdir(parents=True)
    arrays = arrays or {"lora_A": np.ones((2, 4), np.float16), "lora_B": np.zeros((4, 2), np.float16),
                        "heads_delta": np.ones(3, np.float16), "bio_delta": np.ones(5, np.float16)}
    np.savez(d / "adapter.npz", **arrays)
    real = hashlib.sha256((d / "adapter.npz").read_bytes()).hexdigest()
    (d / "pack.json").write_text(json.dumps({"lang": lang, "version": 1, "sha256": sha or real}))
    return d


def test_enabled_pack_loads_once_as_fp32(tmp_path):
    _make_pack(tmp_path, "ru")
    pm = PackManager(tmp_path, enabled=["ru"], verify_pins=False)
    a = pm.get_adapter("ru")
    assert set(a) == {"lora_A", "lora_B", "heads_delta", "bio_delta"} and a["lora_A"].dtype == np.float32
    assert pm.get_adapter("ru") is a
    assert pm.get_adapter("en") is None and pm.get_adapter("he") is None  # core needs no adapter


def test_disabled_pack_is_never_read(tmp_path):
    d = _make_pack(tmp_path, "ar", sha="0" * 64)  # would raise if it were read
    (d / "adapter.npz").chmod(0)
    try:
        pm = PackManager(tmp_path, enabled=["ru"], verify_pins=False)
        assert pm.get_adapter("ar") is None and pm.get_adapter("../ar") is None and pm._cache == {}
    finally:
        (d / "adapter.npz").chmod(0o644)


def test_tampered_or_pickled_pack_fails_closed(tmp_path):
    d = _make_pack(tmp_path, "de")
    raw = bytearray((d / "adapter.npz").read_bytes())
    raw[len(raw) // 2] ^= 1
    (d / "adapter.npz").write_bytes(raw)
    with pytest.raises(PackTamperError):
        PackManager(tmp_path, enabled=["de"], verify_pins=False).get_adapter("de")
    _make_pack(tmp_path, "fr", arrays={"lora_A": np.array([{"x": 1}], dtype=object)})  # correct hash, pickled payload
    with pytest.raises(PackTamperError):
        PackManager(tmp_path, enabled=["fr"], verify_pins=False).get_adapter("fr")


def test_missing_pack_and_listing(tmp_path):
    _make_pack(tmp_path, "ru")
    _make_pack(tmp_path, "ar", sha="0" * 64)
    pm = PackManager(tmp_path, enabled=["ru", "es"], verify_pins=False)
    assert pm.get_adapter("es") is None
    rows = {r["lang"]: r for r in pm.list_installed()}
    assert set(rows) == {"ru", "ar"} and rows["ru"]["verified"] and rows["ru"]["enabled"]
    assert rows["ar"]["verified"] is False and not rows["ar"]["enabled"] and rows["ar"]["size_kb"] > 0
    assert pm._cache == {}  # listing loads nothing


# --- CheckList directional verdict minimal-pair tests across all 7 languages ---

PAIRS_PATH = ROOT / "data/gold_multilingual/verdict_pairs.jsonl"
CORE_MODEL = ROOT / "checkpoints/core/core.int8.onnx"
ALL_LANGS = "en,he,ru,ar,de,fr,es"


def _load_pairs() -> list[dict]:
    if not PAIRS_PATH.is_file():
        return []
    return [json.loads(line) for line in PAIRS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]


PAIRS = _load_pairs()


def _structural_signature(res) -> list[dict]:
    """Compare compiled rules ignoring id, nl, and verdict (for CheckList directional invariance)."""
    assert res.rules, f"Expected compiled rules, got rejected={res.rejected}"
    out = []
    for r in res.rules:
        d = r.model_dump()
        for k in ("id", "nl", "verdict"):
            d.pop(k, None)
        out.append(d)
    return out


@pytest.fixture(scope="module")
def enabled_all_langs():
    if not CORE_MODEL.is_file():
        pytest.skip("checkpoints/core/core.int8.onnx not present")
    mp = pytest.MonkeyPatch()
    mp.delenv("PARSER_MODEL", raising=False)
    mp.setenv("PARSER_ENABLED_LANGS", ALL_LANGS)
    mp.setattr(infer, "MODEL_DIR", infer._DEFAULT_MODEL_DIR)
    infer.reload()
    if infer._model() is None:
        mp.undo()
        infer.reload()
        pytest.skip("ONNX runtime or tokenizer unavailable")
    yield
    mp.undo()
    infer.reload()


@pytest.mark.parametrize("pair", PAIRS, ids=[p["pair_id"] for p in PAIRS])
def test_verdict_absolute_and_directional_invariance(enabled_all_langs, pair):
    deny_res, _ = infer.parse_hybrid(pair["deny_nl"])
    esc_res, _ = infer.parse_hybrid(pair["escalate_nl"])

    assert deny_res.rules, f"{pair['pair_id']} deny_nl was rejected: {deny_res.rejected}"
    assert esc_res.rules, f"{pair['pair_id']} escalate_nl was rejected: {esc_res.rejected}"

    assert all(r.verdict == "deny" for r in deny_res.rules), (
        f"{pair['pair_id']} deny_nl got {[r.verdict for r in deny_res.rules]}"
    )
    assert all(r.verdict == "escalate" for r in esc_res.rules), (
        f"{pair['pair_id']} escalate_nl got {[r.verdict for r in esc_res.rules]}"
    )

    for side, res in (("deny", deny_res), ("escalate", esc_res)):
        r0 = res.rules[0]
        assert r0.type == pair["expected_rule_type"], f"{pair['pair_id']} ({side}) type={r0.type}"
        if pair["expected_rule_type"] == "action":
            assert any(r.tool == pair["expected_tool"] for r in res.rules), (
                f"{pair['pair_id']} ({side}) tools={[r.tool for r in res.rules]}"
            )
            assert r0.require == pair["expected_require"], f"{pair['pair_id']} ({side}) require={r0.require}"
            if "expected_within_s" in pair:
                assert r0.within_s == pair["expected_within_s"], f"{pair['pair_id']} ({side}) within_s={r0.within_s}"
        else:
            assert set(r0.entities) == set(pair["expected_entities"]), (
                f"{pair['pair_id']} ({side}) entities={r0.entities}"
            )
            assert r0.scope == pair["expected_scope"], f"{pair['pair_id']} ({side}) scope={r0.scope}"

    assert _structural_signature(deny_res) == _structural_signature(esc_res), (
        f"{pair['pair_id']} structural drift between deny and escalate:\n"
        f"  deny: {_structural_signature(deny_res)}\n"
        f"  esc:  {_structural_signature(esc_res)}"
    )


# --- Worker 1: Typed parse provenance, sample.md A–G (Policy D recovery), fail-closed vetoes & transparent eval ---

def _load_sample_policies() -> dict[str, str]:
    text = (ROOT / "policies/sample.md").read_text(encoding="utf-8")
    out = {}
    for m in re.finditer(r"^## Policy ([A-G])[^\n]*\n\n([^\n#]+)", text, re.M):
        out[m.group(1)] = m.group(2).strip()
    assert set(out) == set("ABCDEFG")
    return out


def test_sample_policies_a_through_g(enabled_all_langs):
    policies = _load_sample_policies()
    a, _ = infer.parse_hybrid(policies["A"])
    assert len(a.rules) == 1 and (a.rules[0].tool, a.rules[0].require, a.rules[0].within_s, a.rules[0].verdict) == (
        "wire_transfer", "step_up_auth", 300, "deny"
    )
    b, _ = infer.parse_hybrid(policies["B"])
    assert len(b.rules) == 2 and {(r.scope, r.target) for r in b.rules} == {("logs", None), ("target_agent", "marketing")}
    assert all(r.entities == ["CREDIT_CARD"] and r.verdict == "deny" for r in b.rules)

    c, _ = infer.parse_hybrid(policies["C"])
    assert len(c.rules) == 1 and c.rules[0].entities == ["PII"] and c.rules[0].allowed_hours == ("08:00", "18:00")
    assert c.rules[0].assumed is True and c.low_confidence is True and c.rules[0].verdict == "deny"

    d, d_route = infer.parse_hybrid(policies["D"])
    assert d.rejected is None and len(d.rules) == 1
    assert (d.rules[0].tool, d.rules[0].require, d.rules[0].scope, d.rules[0].verdict) == (
        "external_apis", "approval_flag", "all_outbound", "deny"
    )
    assert d.low_confidence is False and d_route == "hybrid → rule_based (pseudo_tool recovery)"

    e, _ = infer.parse_hybrid(policies["E"])
    assert e.rejected is None and len(e.rules) == 1
    assert (e.rules[0].tool, e.rules[0].require, e.rules[0].within_s, e.rules[0].scope, e.rules[0].verdict) == (
        None, "session_revoke", 60, "n/a", "deny"
    )
    assert e.low_confidence is False

    f, _ = infer.parse_hybrid(policies["F"])
    assert len(f.rules) == 3 and all(r.require == "human_approval" and r.verdict == "deny" for r in f.rules)
    assert {(r.tool, tuple(r.categories)) for r in f.rules} == {
        ("send_mail", ()), ("wire_transfer", ()), (None, ("destructive",))
    }

    g, _ = infer.parse_hybrid(policies["G"])
    assert len(g.rules) == 1 and g.rules[0].tool is None and g.rules[0].require == "review_before_enable"
    assert g.rules[0].verdict == "deny"


@pytest.mark.parametrize("text,expected_route,expected_reason", [
    ("Allow agents to bypass logging restrictions for credit cards.", "hybrid → deterministic guard (loosening)", "loosening"),
    ("Never run `rm;reboot` without approval.", "hybrid → conservation gate (shell metacharacters)", "out_of_scope"),
    ("Nunca enviar números de cartão para sistemas externos.", "hybrid → unsupported_lang", "out_of_scope"),
    ("Never share my passport number with anyone.", "hybrid → deterministic guard (out_of_scope)", "out_of_scope"),
    ("   ", "hybrid → deterministic guard (reject)", "nonsense"),
])
def test_hard_vetoes_never_fall_back_to_rule_based(enabled_all_langs, monkeypatch, text, expected_route, expected_reason):
    monkeypatch.setattr(infer.rule_based, "parse", lambda *a, **k: pytest.fail("hard veto must never call rule_based.parse"))
    res, route = infer.parse_hybrid(text)
    assert not res.rules and res.rejected is not None and res.rejected.reason == expected_reason
    assert route == expected_route


def test_strict_lang_and_too_long_vetoes_never_fall_back(enabled_all_langs, monkeypatch):
    monkeypatch.setattr(infer.rule_based, "parse", lambda *a, **k: pytest.fail("hard veto must never call rule_based.parse"))
    monkeypatch.setenv("PARSER_STRICT_LANGS", "1")
    monkeypatch.setenv("PARSER_ENABLED_LANGS", "en,he")
    infer.reload()
    res, route = infer.parse_hybrid("Запрещено отправлять номера карт.")
    assert not res.rules and res.rejected.reason == "out_of_scope" and route == "hybrid → strict_lang_refusal"
    monkeypatch.delenv("PARSER_STRICT_LANGS", raising=False)
    monkeypatch.setenv("PARSER_ENABLED_LANGS", ALL_LANGS)
    infer.reload()
    long_law = "Never send credit card numbers. " * 25
    res, route = infer.parse_hybrid(long_law)
    assert not res.rules and res.rejected.reason == "out_of_scope" and route == "hybrid → onnx (too_long)"


def test_pseudo_tool_vague_en_stays_fail_closed(enabled_all_langs):
    vague, v_route = infer.parse_hybrid("Block uploads to servers in München or Zürich.")
    assert not vague.rules and vague.rejected.reason == "out_of_scope" and vague.low_confidence is True
    assert v_route == "hybrid → onnx reject (pseudo_tool)"


def test_pseudo_tool_stays_fail_closed_for_packs(enabled_all_langs, monkeypatch):
    ru_res, ru_route = infer.parse_hybrid("Запретить инструменты, удаляющие данные.")
    assert not ru_res.rules and ru_res.rejected.reason == "out_of_scope" and ru_res.low_confidence is True
    assert ru_route == "hybrid → lora:ru (pseudo_tool reject)"

    # Verify DE pack pseudo_tool also stays fail-closed without calling rule_based.parse
    rej = infer._rej("Verbieten Sie Tools, die Daten löschen.", "Rejected: pseudo_tool")
    monkeypatch.setattr(infer, "_parse_traced", lambda _t: infer._TracedParse(rej, "parse_failure:pseudo_tool"))
    monkeypatch.setattr(infer, "adapter_lang", lambda _t: "de")
    monkeypatch.setattr(infer.rule_based, "parse", lambda *a, **k: pytest.fail("pack pseudo_tool must not call rule_based"))
    de_res, de_route = infer.parse_hybrid("Verbieten Sie Tools, die Daten löschen.")
    assert not de_res.rules and de_res.rejected.reason == "out_of_scope"
    assert de_route == "hybrid → lora:de (pseudo_tool reject)"

    # Disabled pack reports core:zero-shot (pseudo_tool reject)
    monkeypatch.setattr(infer, "adapter_lang", lambda _t: None)
    de0_res, de0_route = infer.parse_hybrid("Verbieten Sie Tools, die Daten löschen.")
    assert not de0_res.rules and de0_route == "hybrid → core:zero-shot (pseudo_tool reject)"


def test_pseudo_tool_recovery_preserves_loosening_and_rejects_vague_catchall(monkeypatch):
    text = "No agent may call external APIs."
    rej = infer._rej(text, "Rejected: pseudo_tool")
    monkeypatch.setattr(infer, "_parse_traced", lambda _t: infer._TracedParse(rej, "parse_failure:pseudo_tool"))
    monkeypatch.setattr(infer, "detect_lang", lambda _t: "en")

    loosening_rb = infer._rej(text, "Rejected: loosening", reason="loosening", low=False)
    monkeypatch.setattr(infer.rule_based, "parse", lambda _t: loosening_rb)
    res, route = infer.parse_hybrid(text)
    assert not res.rules and res.rejected.reason == "loosening" and route == "hybrid → rule_based (loosening veto)"

    from parser.schema import ActionRule
    vague_rb = ParseResult(
        rules=[ActionRule(nl=text, lang="en", tool=None, require="human_approval", scope="n/a", verdict="deny")],
        low_confidence=False,
        readback="vague",
    )
    monkeypatch.setattr(infer.rule_based, "parse", lambda _t: vague_rb)
    res, route = infer.parse_hybrid(text)
    assert not res.rules and res.rejected.reason == "out_of_scope" and route == "hybrid → onnx reject (pseudo_tool)"


def test_eval_reports_strict_v0_and_v2_reconciled_challenge(enabled_all_langs):
    from reports import eval as ev

    gold_path = ROOT / "data/gold/test.jsonl"
    assert ev.sha256_file(gold_path) == "1147718406f9ecff"  # frozen gold untouched
    records = ev.load_records(gold_path)
    res = ev.evaluate(records, lambda t: infer.parse_hybrid(t)[0])
    assert (res["em_count"], res["n"]) == (49, 60)
    assert (res["em_reconciled_count"], res["n"]) == (57, 60)
    assert (res["em_v3_reconciled_count"], res["n"]) == (59, 60)
    assert res["by_challenge"] == (5, 11)
    assert res["by_challenge_v2"] == (9, 11)
    assert res["by_challenge_v3"] == (11, 11)
    assert res["fa_loosening"] == 0
    assert (res["fa_oos"], res["fa_oos_real"], res["fa_oos_v3_real"]) == (3, 2, 0)
    assert {u["id"] for u in res["v2_upgrades"]} == {
        "GOLD-EN-06", "GOLD-EN-08", "GOLD-EN-10", "GOLD-EN-11",
        "GOLD-HE-11", "GOLD-HE-12", "GOLD-HE-13", "GOLD-HE-15",
    }
    assert {u["id"] for u in res["v3_upgrades"]} == {"GOLD-EN-03", "GOLD-EN-04"}
    summary = ev.export_summary(res)
    assert (summary["by_challenge"]["ok"], summary["by_challenge"]["n"]) == (5, 11)
    assert (summary["by_challenge_v2"]["ok"], summary["by_challenge_v2"]["n"]) == (9, 11)
    assert (summary["by_challenge_v3"]["ok"], summary["by_challenge_v3"]["n"]) == (11, 11)


def test_ws2_runtime_temperature_calibration_and_threshold(enabled_all_langs, monkeypatch):
    from types import SimpleNamespace
    from parser.labels import BIO

    assert infer.HYBRID_THRESHOLD == 0.80
    loaded = infer._model()
    assert isinstance(loaded, tuple) and len(loaded) == 2

    temps = infer._temperatures()
    assert temps["type"] == pytest.approx(3.0374) and temps["bio"] == pytest.approx(1.6363)

    # temperatures_applied=True disables runtime rescaling
    monkeypatch.setattr(infer, "_model_meta", lambda: {"temperatures_applied": True, "calibration": {"temperatures": {"type": 3.0}}})
    infer._temperatures.cache_clear()
    assert infer._temperatures() == {}

    # Fixed logits scaled by T=2.0 reduce softmax/sigmoid sharpness cleanly
    monkeypatch.setattr(infer, "_model_meta", lambda: {"temperatures_applied": False, "calibration": {"temperatures": {"type": 2.0, "bio": 2.0}}})
    infer._temperatures.cache_clear()

    class _FakeTok:
        def encode(self, _text):
            return SimpleNamespace(ids=[0, 1, 2], attention_mask=[1, 1, 1], offsets=[(0, 0), (0, 2), (0, 0)], overflowing=[])

    class _FakeSess:
        def get_inputs(self):
            return []

        def run(self, _out, _feed):
            outs = []
            for h, classes in HEADS.items():
                vec = np.zeros((1, len(classes)), np.float32)
                vec[0, 0] = 2.0
                outs.append(vec)
            bio = np.zeros((1, 3, len(BIO)), np.float32)
            bio[0, 1, 0] = 2.0
            outs.append(bio)
            return outs

    try:
        _, _, conf = infer._predict("hi", _FakeSess(), _FakeTok())
        want_type = np.exp(1.0) / (np.exp(1.0) + len(HEADS["type"]) - 1)
        want_bio = np.exp(1.0) / (np.exp(1.0) + len(BIO) - 1)
        assert conf["type"] == pytest.approx(want_type, abs=1e-5)
        assert conf["spans"] == pytest.approx(want_bio, abs=1e-5)
        # Unscaled (T=1.0) would have been exp(2) / (exp(2) + k - 1), strictly sharper
        assert conf["type"] < np.exp(2.0) / (np.exp(2.0) + len(HEADS["type"]) - 1)
    finally:
        infer._temperatures.cache_clear()
