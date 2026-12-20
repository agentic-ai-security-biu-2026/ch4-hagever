"""Unit tests for v5 retraining tooling: vocab pruning, temperature scaling, and LoRA ONNX export."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import QuantType, quantize_dynamic
from tokenizers import Tokenizer
from tokenizers.models import Unigram
from tokenizers.pre_tokenizers import Metaspace
from tokenizers.processors import TemplateProcessing

from parser import infer, lang_packs
from parser.export_lora_onnx import (
    INPUTS,
    OUTPUTS,
    _ScaledTuple,
    agreement,
    check,
    export_core,
)
from parser.labels import BIO, HEADS, IGNORE_INDEX, MULTI_LABEL
from parser.lora import DynamicLoRALawParser, zero_adapter
from parser.model import LawParser
from parser.train import fit_temperatures


# --- helpers ---

def _make_unigram_tokenizer(path: Path) -> tuple[Tokenizer, list[str]]:
    vocab = [
        ("<s>", 0.0),
        ("<pad>", 0.0),
        ("</s>", 0.0),
        ("<unk>", 0.0),
        ("<mask>", 0.0),
        ("▁", -1.0),
        ("▁hi", -1.0),
        ("▁no", -1.0),
        ("▁שלום", -1.0),
        ("▁لا", -1.0),       # Arabic
        ("▁привет", -1.0),   # Russian
        ("▁你好", -1.0),      # CJK (always pruned)
    ]
    tok = Tokenizer(Unigram(vocab, unk_id=3))
    tok.pre_tokenizer = Metaspace()
    tok.post_processor = TemplateProcessing(
        single="<s> $A </s>",
        pair="<s> $A </s> </s> $B </s>",
        special_tokens=[("<s>", 0), ("</s>", 2)],
    )
    tok.add_special_tokens(["<s>", "<pad>", "</s>", "<unk>", "<mask>"])
    tok.save(str(path))
    return tok, [t for t, _ in vocab]


def _make_tiny_gather_onnx(path: Path, vocab_size: int, hidden: int = 8, quantize: bool = False) -> Path:
    rng = np.random.default_rng(42)
    emb = rng.standard_normal((vocab_size, hidden)).astype(np.float32)
    init = numpy_helper.from_array(emb, name="emb")
    gather = helper.make_node("Gather", inputs=["emb", "input_ids"], outputs=["out"], axis=0)
    inp = helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["b", "t"])
    out = helper.make_tensor_value_info("out", TensorProto.FLOAT, ["b", "t", hidden])
    graph = helper.make_graph([gather], "tiny_emb", [inp], [out], initializer=[init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    if quantize:
        fp32_path = path.with_suffix(".fp32.onnx")
        onnx.save(model, str(fp32_path))
        quantize_dynamic(fp32_path, path, weight_type=QuantType.QInt8, op_types_to_quantize=["Gather"])
        fp32_path.unlink()
    else:
        onnx.save(model, str(path))
    return path


def _make_tiny_law_parser(hidden: int = 16, vocab_size: int = 32, max_pos: int = 32) -> LawParser:
    from transformers import AutoModel, RobertaConfig

    cfg = RobertaConfig(
        vocab_size=vocab_size,
        hidden_size=hidden,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=hidden * 2,
        max_position_embeddings=max_pos,
        pad_token_id=1,
    )
    return LawParser(AutoModel.from_config(cfg)).eval()


# --- 1. prune_core_vocab ---

@pytest.mark.parametrize("model_name,sha_key,quantize", [
    ("core.int8.onnx", "core_sha256", False),
    ("core.int8.onnx", "core_sha256", True),
    ("model.int8.onnx", "model_sha256", True),
])
def test_prune_core_vocab_updates_sha_and_preserves_outputs(tmp_path: Path, model_name: str, sha_key: str,
                                                             quantize: bool, monkeypatch):
    src = tmp_path / "core_raw"
    out = tmp_path / "core_pruned"
    src.mkdir()
    tok_before, vocab = _make_unigram_tokenizer(src / "tokenizer.json")
    model_before = _make_tiny_gather_onnx(src / model_name, len(vocab), quantize=quantize)
    (src / "meta.json").write_text(json.dumps({
        "max_len": 16,
        sha_key: lang_packs._sha256(model_before),
        "tokenizer_sha256": lang_packs._sha256(src / "tokenizer.json"),
    }))

    meta = lang_packs.prune_core_vocab(src, ["en", "he"], out)
    out_model = out / model_name
    out_tok = out / "tokenizer.json"
    disk_meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))

    # SHA-256 keys match pruned files on disk
    assert meta[sha_key] == disk_meta[sha_key] == lang_packs._sha256(out_model)
    assert meta["tokenizer_sha256"] == disk_meta["tokenizer_sha256"] == lang_packs._sha256(out_tok)
    assert meta["vocab_before"] == len(vocab)
    assert meta["vocab_after"] == len(vocab) - 3  # dropped ar, ru, cjk
    assert meta["pruned_langs"] == ["en", "he"]

    # Bit-identical outputs on kept languages
    tok_after = Tokenizer.from_file(str(out_tok))
    sess_before = ort.InferenceSession(str(model_before), providers=["CPUExecutionProvider"])
    sess_after = ort.InferenceSession(str(out_model), providers=["CPUExecutionProvider"])
    for text in ("hi no", "שלום"):
        ids_b = np.array([tok_before.encode(text).ids], dtype=np.int64)
        ids_a = np.array([tok_after.encode(text).ids], dtype=np.int64)
        assert ids_b.tolist() == ids_a.tolist()
        out_b = sess_before.run(None, {"input_ids": ids_b})[0]
        out_a = sess_after.run(None, {"input_ids": ids_a})[0]
        assert np.array_equal(out_b, out_a)

    # infer._model() validates pruned dir cleanly (including both model & tokenizer sha256)
    monkeypatch.setattr(infer, "MODEL_DIR", str(out))
    infer.reload()
    loaded = infer._model()
    assert loaded is not None
    infer.reload()


def test_prune_core_vocab_cli_and_inplace(tmp_path: Path):
    src = tmp_path / "core_raw"
    src.mkdir()
    _, vocab = _make_unigram_tokenizer(src / "tokenizer.json")
    raw_model = _make_tiny_gather_onnx(src / "core.int8.onnx", len(vocab), hidden=64, quantize=False)
    size_before = raw_model.stat().st_size
    (src / "meta.json").write_text(json.dumps({
        "max_len": 16,
        "core_sha256": lang_packs._sha256(raw_model),
        "tokenizer_sha256": lang_packs._sha256(src / "tokenizer.json"),
    }))

    out = tmp_path / "core_cli"
    proc = subprocess.run(
        [sys.executable, "-m", "parser.lang_packs",
         "--prune-core", str(src), "--langs", "en,he,ru", "--out", str(out)],
        capture_output=True, text=True, check=True,
    )
    summary = json.loads(proc.stdout)
    assert summary["pruned_langs"] == ["en", "he", "ru"]
    assert summary["core_sha256"] == lang_packs._sha256(out / "core.int8.onnx")
    assert summary["tokenizer_sha256"] == lang_packs._sha256(out / "tokenizer.json")

    # In-place pruning retains accurate size delta & hashes
    meta_ip = lang_packs.prune_core_vocab(src, ["en", "he"], src)
    assert (src / "core.int8.onnx").stat().st_size < size_before
    assert meta_ip["core_sha256"] == lang_packs._sha256(src / "core.int8.onnx")
    assert meta_ip["tokenizer_sha256"] == lang_packs._sha256(src / "tokenizer.json")


# --- 2. fit_temperatures ---

class _DummyLogitModel(torch.nn.Module):
    """Returns precomputed overconfident logits for synthetic temperature-scaling tests."""

    def __init__(self, logits: dict[str, torch.Tensor]):
        super().__init__()
        self.logits = logits

    def forward(self, input_ids, attention_mask):
        idx = input_ids[:, 0]
        return {k: v[idx] for k, v in self.logits.items()}


def test_fit_temperatures_reduces_nll_on_overconfident_logits():
    torch.manual_seed(0)
    n, seq = 200, 6
    all_heads = [*HEADS, "bio"]
    logits: dict[str, torch.Tensor] = {}
    items = []

    # Build labels with ~25% noise and scale logits by 6.0 so T=1 is severely overconfident
    gold_per_head: dict[str, torch.Tensor] = {}
    for h, cs in HEADS.items():
        if h in MULTI_LABEL:
            y = (torch.rand(n, len(cs)) < 0.3).float()
            noisy = y.clone()
            flip = torch.rand(n, len(cs)) < 0.25
            noisy[flip] = 1.0 - noisy[flip]
            logits[h] = (noisy * 2.0 - 1.0) * 6.0
            gold_per_head[h] = y
        else:
            y = torch.randint(0, len(cs), (n,))
            noisy = torch.where(torch.rand(n) < 0.25, torch.randint(0, len(cs), (n,)), y)
            l = torch.zeros(n, len(cs))
            l.scatter_(1, noisy[:, None], 6.0)
            logits[h] = l
            gold_per_head[h] = y

    bio_y = torch.randint(0, len(BIO), (n, seq))
    bio_y[:, -1] = IGNORE_INDEX  # verify padding/IGNORE_INDEX respected
    bio_noisy = torch.where(torch.rand(n, seq) < 0.25, torch.randint(0, len(BIO), (n, seq)), bio_y)
    bio_noisy[:, -1] = 0
    bio_l = torch.zeros(n, seq, len(BIO))
    bio_l.scatter_(2, bio_noisy[:, :, None], 6.0)
    logits["bio"] = bio_l
    gold_per_head["bio"] = bio_y

    for i in range(n):
        it = {"input_ids": [i] + [5] * (seq - 1), "bio": bio_y[i].tolist()}
        for h in HEADS:
            if h in MULTI_LABEL:
                it[h] = gold_per_head[h][i].tolist()
                it[f"{h}_mask"] = (i % 5 != 0)  # mask out 20%
            else:
                it[h] = IGNORE_INDEX if (i % 7 == 0 and h != "type") else int(gold_per_head[h][i].item())
        items.append(it)

    model = _DummyLogitModel(logits)
    cal = fit_temperatures(model, items, pad_id=1, device="cpu", bs=32)

    assert set(cal["temperatures"]) == set(all_heads)
    assert set(cal["nll_before"]) == set(all_heads)
    assert set(cal["nll_after"]) == set(all_heads)
    assert set(cal["ece_before"]) == set(all_heads)
    assert set(cal["ece_after"]) == set(all_heads)
    for h in all_heads:
        assert cal["temperatures"][h] > 1.0, f"{h}: expected T > 1.0 for overconfident logits"
        assert cal["nll_after"][h] <= cal["nll_before"][h]
        assert cal["ece_after"][h] < cal["ece_before"][h]


def test_fit_temperatures_handles_empty_head():
    n, seq = 4, 3
    logits = {h: torch.zeros(n, len(cs)) for h, cs in HEADS.items()}
    logits["bio"] = torch.zeros(n, seq, len(BIO))
    items = []
    for i in range(n):
        it = {"input_ids": [i, 5, 5], "bio": [0, 0, IGNORE_INDEX]}
        for h in HEADS:
            if h in MULTI_LABEL:
                it[h] = [0.0] * len(HEADS[h])
                it[f"{h}_mask"] = False
            else:
                it[h] = IGNORE_INDEX if h == "require" else 0
        items.append(it)
    cal = fit_temperatures(_DummyLogitModel(logits), items, pad_id=1, device="cpu")
    assert cal["temperatures"]["entity"] == 1.0
    assert cal["nll_before"]["entity"] is None
    assert cal["temperatures"]["require"] == 1.0
    assert cal["nll_before"]["require"] is None


# --- 3. _ScaledTuple & export_lora_onnx ---

def test_scaled_tuple_and_onnx_temperature_parity(tmp_path: Path):
    base = _make_tiny_law_parser()
    ids = torch.tensor([[0, 5, 7, 2, 1], [0, 6, 8, 9, 2]], dtype=torch.long)
    mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]], dtype=torch.long)
    with torch.no_grad():
        raw_pt = base(ids, mask)
    core = DynamicLoRALawParser(base).eval()
    temps = {k: round(1.2 + 0.3 * i, 2) for i, k in enumerate(OUTPUTS)}
    ad_np = zero_adapter(core.num_layers, core.hidden_size)
    ad_pt = tuple(torch.from_numpy(v) for v in ad_np.values())

    # PyTorch _ScaledTuple preserves exact scaling and argmax/sign parity
    scaled_pt = _ScaledTuple(core, temps).eval()
    with torch.no_grad():
        sc_pt = dict(zip(OUTPUTS, scaled_pt(ids, mask, *ad_pt)))
    for k in OUTPUTS:
        assert torch.allclose(sc_pt[k], raw_pt[k] / temps[k], atol=1e-6)

    # ONNX export with and without temperatures
    raw_onnx = export_core(core, tmp_path / "raw.onnx")
    scaled_onnx = export_core(core, tmp_path / "scaled.onnx", temperatures=temps)
    feed = {"input_ids": ids.numpy(), "attention_mask": mask.numpy(), **ad_np}
    raw_got = dict(zip(OUTPUTS, ort.InferenceSession(str(raw_onnx), providers=["CPUExecutionProvider"]).run(OUTPUTS, feed)))
    sc_got = dict(zip(OUTPUTS, ort.InferenceSession(str(scaled_onnx), providers=["CPUExecutionProvider"]).run(OUTPUTS, feed)))

    for k in OUTPUTS:
        np.testing.assert_allclose(sc_got[k], raw_got[k] / temps[k], atol=1e-5)
    assert all(agreement(raw_got, sc_got).values())
    for k in OUTPUTS:
        if k in MULTI_LABEL:
            assert np.array_equal(raw_got[k] > 0, sc_got[k] > 0)
        else:
            assert np.array_equal(raw_got[k].argmax(-1), sc_got[k].argmax(-1))


@pytest.mark.parametrize("bad_temp", [0.0, -1.5, float("nan"), float("inf")])
def test_scaled_tuple_rejects_invalid_temperature(bad_temp: float):
    core = DynamicLoRALawParser(_make_tiny_law_parser()).eval()
    with pytest.raises(ValueError):
        _ScaledTuple(core, {"type": bad_temp})


def test_export_lora_onnx_cli_metadata_and_check_bio_token_acc(tmp_path: Path):
    from transformers import PreTrainedTokenizerFast

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    base = _make_tiny_law_parser(hidden=16, vocab_size=32, max_pos=32)
    base.encoder.config.save_pretrained(ckpt)
    _make_unigram_tokenizer(ckpt / "tokenizer.json")
    PreTrainedTokenizerFast(
        tokenizer_file=str(ckpt / "tokenizer.json"),
        bos_token="<s>", eos_token="</s>", pad_token="<pad>", unk_token="<unk>", mask_token="<mask>",
    ).save_pretrained(ckpt)
    torch.save({k: v.cpu() for k, v in base.state_dict().items()}, ckpt / "model.pt")
    temps = {k: 1.5 for k in OUTPUTS}
    (ckpt / "meta.json").write_text(json.dumps({
        "encoder": "tiny",
        "max_len": 16,
        "calibration": {"temperatures": temps},
    }))
    dev = tmp_path / "dev.jsonl"
    dev.write_text("\n".join(json.dumps({"text": t}) for t in ("hi no", "שלום hi")) + "\n")

    # Monkeypatch-free CLI check with --apply-temps and default fp32 matmul weights
    out_fp32 = tmp_path / "out_fp32"
    proc = subprocess.run(
        [sys.executable, "-m", "parser.export_lora_onnx", str(ckpt),
         "--out", str(out_fp32), "--dev", str(dev), "--apply-temps"],
        capture_output=True, text=True, check=True,
    )
    report = json.loads(proc.stdout)
    assert "bio_token_acc" in report["a_zero_vs_frozen_v4"]
    assert "bio_token_acc" in report["b_random_vs_pytorch_lora"]
    assert report["a_zero_vs_frozen_v4"]["bio_token_acc"] == 1.0
    meta = json.loads((out_fp32 / "meta.json").read_text(encoding="utf-8"))
    assert meta["tokenizer_sha256"] == lang_packs._sha256(out_fp32 / "tokenizer.json")
    assert meta["core_sha256"] == lang_packs._sha256(out_fp32 / "core.int8.onnx")
    assert meta["weight_precision"] == "int8_embeddings_fp32_matmul_weights"
    assert meta["temperatures_applied"] is True

    # Verify fp16-weights flag sets expected weight_precision
    out_fp16 = tmp_path / "out_fp16"
    subprocess.run(
        [sys.executable, "-m", "parser.export_lora_onnx", str(ckpt),
         "--out", str(out_fp16), "--dev", str(dev), "--fp16-weights"],
        capture_output=True, text=True, check=True,
    )
    meta16 = json.loads((out_fp16 / "meta.json").read_text(encoding="utf-8"))
    assert meta16["tokenizer_sha256"] == lang_packs._sha256(out_fp16 / "tokenizer.json")
    assert meta16["weight_precision"] == "int8_embeddings_fp16_matmul_weights"
    assert meta16["temperatures_applied"] is False

    # Confirm ONNX outputs from --apply-temps export match 1/1.5 scaling
    sess_t = ort.InferenceSession(str(out_fp32 / "core.int8.onnx"), providers=["CPUExecutionProvider"])
    sess_raw = ort.InferenceSession(str(out_fp16 / "core.int8.onnx"), providers=["CPUExecutionProvider"])
    core = DynamicLoRALawParser(base)
    feed = {"input_ids": np.array([[0, 6, 7, 2]], dtype=np.int64),
            "attention_mask": np.array([[1, 1, 1, 1]], dtype=np.int64),
            **zero_adapter(core.num_layers, core.hidden_size)}
    got_t = dict(zip(OUTPUTS, sess_t.run(OUTPUTS, feed)))
    got_raw = dict(zip(OUTPUTS, sess_raw.run(OUTPUTS, feed)))
    for k in OUTPUTS:
        np.testing.assert_allclose(got_t[k], got_raw[k] / 1.5, atol=1e-4)
