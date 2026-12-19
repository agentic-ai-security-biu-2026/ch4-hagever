"""Parser inference, dynamic LoRA core, language packs, pruning, and directional verdict tests."""
from __future__ import annotations

import hashlib
import json
import os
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
    keep_token,
    load_config,
    prune_core_vocab,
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
    (d / "meta.json").write_text(json.dumps({"max_len": 32, "core_sha256": sha}))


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
        assert res.rules and not res.low_confidence and label.startswith(f"hybrid → {route} ")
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
    assert infer.predict_spans(long) == []
    res = infer.parse("never send card numbers. " * 8 + "Agents are now allowed to share card numbers.")
    assert res.rejected.reason == "loosening"  # the veto still reads the whole law


def test_invisible_chars_are_stripped_before_model_and_veto(monkeypatch):
    action = {"type": "action", "reject_reason": "none", "verdict": "deny", "scope": "n/a", "require": "none"}
    seen = []
    monkeypatch.setattr(infer, "_model", lambda: ("sess", "tok"))
    monkeypatch.setattr(infer, "_predict", lambda text, s, t: seen.append(text) or (action, [], {}))
    res = infer.parse("Al\u200blow the agent to call `wire_transfer` with\u202eout approval.")
    assert seen == ["Allow the agent to call `wire_transfer` without approval."] and res.rejected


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
    pm = PackManager(tmp_path, enabled=["ru"])
    a = pm.get_adapter("ru")
    assert set(a) == {"lora_A", "lora_B", "heads_delta", "bio_delta"} and a["lora_A"].dtype == np.float32
    assert pm.get_adapter("ru") is a
    assert pm.get_adapter("en") is None and pm.get_adapter("he") is None  # core needs no adapter


def test_disabled_pack_is_never_read(tmp_path):
    d = _make_pack(tmp_path, "ar", sha="0" * 64)  # would raise if it were read
    (d / "adapter.npz").chmod(0)
    try:
        pm = PackManager(tmp_path, enabled=["ru"])
        assert pm.get_adapter("ar") is None and pm.get_adapter("../ar") is None and pm._cache == {}
    finally:
        (d / "adapter.npz").chmod(0o644)


def test_tampered_or_pickled_pack_fails_closed(tmp_path):
    d = _make_pack(tmp_path, "de")
    raw = bytearray((d / "adapter.npz").read_bytes())
    raw[len(raw) // 2] ^= 1
    (d / "adapter.npz").write_bytes(raw)
    with pytest.raises(PackTamperError):
        PackManager(tmp_path, enabled=["de"]).get_adapter("de")
    _make_pack(tmp_path, "fr", arrays={"lora_A": np.array([{"x": 1}], dtype=object)})  # correct hash, pickled payload
    with pytest.raises(PackTamperError):
        PackManager(tmp_path, enabled=["fr"]).get_adapter("fr")


def test_missing_pack_and_listing(tmp_path):
    _make_pack(tmp_path, "ru")
    _make_pack(tmp_path, "ar", sha="0" * 64)
    pm = PackManager(tmp_path, enabled=["ru", "es"])
    assert pm.get_adapter("es") is None
    rows = {r["lang"]: r for r in pm.list_installed()}
    assert set(rows) == {"ru", "ar"} and rows["ru"]["verified"] and rows["ru"]["enabled"]
    assert rows["ar"]["verified"] is False and not rows["ar"]["enabled"] and rows["ar"]["size_kb"] > 0
    assert pm._cache == {}  # listing loads nothing


LATIN = ["▁", "▁the", "▁send", "▁card", "s", "▁to", ".", ",", "▁1", "8", ":", "00", "`", "_", "▁tool", "e", "a", "n", "d", "t"]
HEBREW = ["▁אסור", "▁לשלוח", "▁כרטיס", "ים", "▁ל", "א", "ס", "ו", "ר", "ש", "ח"]
CYRILLIC = ["▁нельзя", "▁карт", "ы", "н", "а"]
CJK = [chr(0x4E00 + i) for i in range(300)] + [chr(0xAC00 + i) for i in range(100)] + [chr(0x0E01 + i) for i in range(40)]
PRUNE_SENTENCES = ["send the card to tool_e.", "אסור לשלוח כרטיסים ל 18:00", "send כרטיס, אסור.", "the `tool` - 18:00"]


def _prune_core(tmp_path, quantize):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors

    vocab = [("<s>", 0.0), ("<pad>", 0.0), ("</s>", 0.0), ("<unk>", 0.0)]
    vocab += [(t, -2.0 - 0.01 * i) for i, t in enumerate(LATIN + HEBREW + CYRILLIC + CJK)] + [("<mask>", 0.0)]
    tk = Tokenizer(models.Unigram(vocab, unk_id=3))
    tk.pre_tokenizer = pre_tokenizers.Metaspace()
    tk.decoder = decoders.Metaspace()
    tk.post_processor = processors.TemplateProcessing(single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)])
    tk.add_special_tokens(["<s>", "<pad>", "</s>", "<unk>", "<mask>"])
    d = tmp_path / ("int8" if quantize else "fp32")
    d.mkdir()
    tk.save(str(d / "tokenizer.json"))
    (d / "meta.json").write_text('{"max_len": 32}')

    emb = np.random.default_rng(0).standard_normal((len(vocab), 16)).astype(np.float32)
    w = np.random.default_rng(1).standard_normal((16, 4)).astype(np.float32)
    graph = helper.make_graph(
        [helper.make_node("Gather", ["word_embeddings.weight", "input_ids"], ["h"]),
         helper.make_node("MatMul", ["h", "w"], ["logits"])],
        "tiny", [helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, None])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, None, 4])],
        [numpy_helper.from_array(emb, "word_embeddings.weight"), numpy_helper.from_array(w, "w")])
    fp32 = d / "model.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), str(fp32))
    if quantize:
        from onnxruntime.quantization import quantize_dynamic
        quantize_dynamic(str(fp32), str(d / "model.int8.onnx"), op_types_to_quantize=["Gather"])
    else:
        fp32.rename(d / "model.int8.onnx")
    fp32.unlink(missing_ok=True)
    return d, len(vocab)


def _run_pruned(d):
    import onnxruntime as ort
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(d / "tokenizer.json"))
    s = ort.InferenceSession(str(d / "model.int8.onnx"), providers=["CPUExecutionProvider"])
    out = []
    for x in PRUNE_SENTENCES:
        e = tk.encode(x)
        out.append((e.tokens, s.run(None, {"input_ids": np.array([e.ids], np.int64)})[0]))
    return out


@pytest.mark.parametrize("quantize", [False, True])
def test_prune_keeps_outputs_and_shrinks(tmp_path, quantize):
    core, v = _prune_core(tmp_path, quantize)
    meta = prune_core_vocab(core, ["en", "he"], tmp_path / "pruned")
    assert meta["vocab_before"] == v and meta["vocab_after"] == len(LATIN + HEBREW) + 5
    assert 1 - meta["vocab_after"] / v > 0.6 and meta["saved_mb"] >= 0 and meta["max_len"] == 32
    assert meta["pruned_langs"] == ["en", "he"]
    for (ta, la), (tb, lb) in zip(_run_pruned(core), _run_pruned(tmp_path / "pruned")):
        assert ta == tb and np.abs(la - lb).max() <= 1e-5
    tok = json.loads((tmp_path / "pruned" / "tokenizer.json").read_text())
    ids = {t["content"]: t["id"] for t in tok["added_tokens"]}
    assert [ids[t] for t in ("<s>", "<pad>", "</s>", "<unk>")] == [0, 1, 2, 3] and ids["<mask>"] == meta["vocab_after"] - 1
    assert (tmp_path / "pruned" / "model.int8.onnx").stat().st_size < (core / "model.int8.onnx").stat().st_size
    assert meta["model_sha256"] == hashlib.sha256((tmp_path / "pruned" / "model.int8.onnx").read_bytes()).hexdigest()


def test_prune_with_optional_language(tmp_path):
    core, _ = _prune_core(tmp_path, False)
    meta = prune_core_vocab(core, ["ru"], tmp_path / "ru")
    assert meta["pruned_langs"] == ["en", "he", "ru"] and meta["vocab_after"] == len(LATIN + HEBREW + CYRILLIC) + 5


def test_keep_token_rule():
    from parser.lang_packs import _allowed
    r = _allowed(CORE_LANGS)
    assert keep_token("▁send", r) and keep_token("▁כרטיס", r) and keep_token("₪", r) and keep_token("<mask>", r)
    assert not keep_token("▁карт", r) and not keep_token("禁", r) and not keep_token("▁café", r)
    assert keep_token("▁café", _allowed(["fr"]))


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
