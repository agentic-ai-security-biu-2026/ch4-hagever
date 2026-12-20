"""Export the frozen core with runtime-LoRA inputs to ONNX (+ embedding-only int8) and check it.

  python -m parser.export_lora_onnx checkpoints/v4 --out checkpoints/core [--dev data/synthetic_v4/dev.jsonl]
Writes core.onnx, core.int8.onnx, tokenizer/config files and meta.json (with core_sha256). Prints:
(a) zero adapter, int8 core vs the frozen PyTorch checkpoint; (b) random adapter, int8 core vs PyTorch
DynamicLoRALawParser; (c) size and CPU latency.
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from parser.labels import HEADS, MULTI_LABEL
from parser.lora import KEYS, LORA_ALPHA, LORA_RANK, Bound, DynamicLoRALawParser, _Tuple, sha256, zero_adapter
from parser.model import MAX_LEN, load

OUTPUTS = [*HEADS, "bio"]
INPUTS = ["input_ids", "attention_mask", *KEYS]


class _ScaledTuple(torch.nn.Module):
    """Wraps _Tuple to divide each output head logit tensor by its positive scalar temperature."""

    def __init__(self, core: DynamicLoRALawParser, temperatures: dict[str, float]):
        super().__init__()
        self.inner = _Tuple(core)
        self.temps = []
        for k in OUTPUTS:
            t = float(temperatures.get(k, 1.0))
            if not (t > 0 and np.isfinite(t)):
                raise ValueError(f"temperature for {k} must be finite and > 0, got {t}")
            self.temps.append(t)

    def forward(self, input_ids, attention_mask, lora_A, lora_B, heads_delta, bio_delta):
        outs = self.inner(input_ids, attention_mask, lora_A, lora_B, heads_delta, bio_delta)
        return tuple(o / t if t != 1.0 else o for o, t in zip(outs, self.temps))


def export_core(core: DynamicLoRALawParser, path: Path, seq: int = 8,
                temperatures: dict[str, float] | None = None) -> Path:
    """Trace with a zero adapter; batch and sequence axes are dynamic, adapter shapes are fixed."""
    ids = torch.full((2, seq), 5, dtype=torch.long)
    ad = tuple(torch.from_numpy(v) for v in zero_adapter(core.num_layers, core.hidden_size).values())
    axes = {"input_ids": {0: "b", 1: "t"}, "attention_mask": {0: "b", 1: "t"}, "bio": {0: "b", 1: "t"}}
    axes |= {h: {0: "b"} for h in HEADS}
    wrapper = _ScaledTuple(core, temperatures) if temperatures else _Tuple(core)
    # eval() the wrapper: the exporter restores the wrapper's mode recursively, and a fresh wrapper is in train mode
    torch.onnx.export(wrapper.eval(), (ids, torch.ones_like(ids), *ad), str(path), dynamo=False,
                      input_names=INPUTS, output_names=OUTPUTS, dynamic_axes=axes, opset_version=17)
    return Path(path)


def compress_matmul_weights_fp16(in_onnx: Path, out_onnx: Path) -> Path:
    """Store large 2D FP32 MatMul weights as FP16 with inline Cast(FLOAT) so compute stays FP32 (0% accuracy drop)."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(in_onnx))
    graph = model.graph
    new_inits, cast_nodes, replaced = [], [], {}
    for init in graph.initializer:
        if init.data_type == TensorProto.FLOAT and len(init.dims) == 2 and (init.dims[0] * init.dims[1] >= 65536):
            arr = numpy_helper.to_array(init).astype(np.float16)
            fp16_name, cast_out = f"{init.name}_fp16", f"{init.name}_fp32_cast"
            new_inits.append(numpy_helper.from_array(arr, name=fp16_name))
            cast_nodes.append(helper.make_node("Cast", inputs=[fp16_name], outputs=[cast_out], to=TensorProto.FLOAT))
            replaced[init.name] = cast_out
        else:
            new_inits.append(init)
    for node in graph.node:
        for i, inp in enumerate(node.input):
            if inp in replaced:
                node.input[i] = replaced[inp]
    del graph.initializer[:]
    graph.initializer.extend(new_inits)
    for idx, node in enumerate(cast_nodes):
        graph.node.insert(idx, node)
    onnx.save(model, str(out_onnx))
    return Path(out_onnx)


def agreement(ref: dict, got: dict) -> dict[str, bool]:
    return {k: bool(((ref[k] > 0) == (got[k] > 0)).all() if k in MULTI_LABEL
                    else (ref[k].argmax(-1) == got[k].argmax(-1)).all()) for k in OUTPUTS}


def random_adapter(core, seed=0) -> dict[str, np.ndarray]:
    """A plausible trained-size adapter (not all zeros), for parity checks."""
    rng = np.random.default_rng(seed)
    z = zero_adapter(core.num_layers, core.hidden_size)
    bound = 1 / core.hidden_size ** 0.5
    return {"lora_A": rng.uniform(-bound, bound, z["lora_A"].shape).astype(np.float32),
            **{k: (rng.standard_normal(z[k].shape) * 0.02).astype(np.float32) for k in KEYS[1:]}}


def check(ckpt: Path, onnx_path: Path, texts: list[str]) -> dict:
    base, tok = load(ckpt)
    core = DynamicLoRALawParser(load(ckpt)[0]).eval()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    zero, rnd = zero_adapter(core.num_layers, core.hidden_size), random_adapter(core)
    rnd_ref = Bound(core, {k: torch.from_numpy(v) for k, v in rnd.items()})
    res, lat = {}, []
    for name, ad, ref_model in (("a_zero_vs_frozen_v4", zero, base), ("b_random_vs_pytorch_lora", rnd, rnd_ref)):
        agree = dict.fromkeys(OUTPUTS, 0)
        bio_tok_hit = bio_tok_total = 0
        for t in texts:
            enc = tok(t, truncation=True, max_length=MAX_LEN, return_tensors="np")
            feed = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], **ad}
            t0 = time.perf_counter()
            got = dict(zip(OUTPUTS, sess.run(OUTPUTS, feed)))
            lat.append(time.perf_counter() - t0)
            with torch.no_grad():
                ref = {k: v.numpy() for k, v in ref_model(torch.from_numpy(enc["input_ids"]),
                                                          torch.from_numpy(enc["attention_mask"])).items()}
            for k, ok in agreement(ref, got).items():
                agree[k] += ok
            mask = enc["attention_mask"].astype(bool)
            bio_tok_hit += int((ref["bio"].argmax(-1)[mask] == got["bio"].argmax(-1)[mask]).sum())
            bio_tok_total += int(mask.sum())
        res[name] = {**{k: round(v / len(texts), 4) for k, v in agree.items()},
                     "bio_token_acc": round(bio_tok_hit / bio_tok_total, 4) if bio_tok_total else 0.0}
    ms = np.array(lat[5:] if len(lat) > 5 else lat) * 1000
    res["c"] = {"size_mb": round(onnx_path.stat().st_size / 2**20, 1), "n": len(texts),
                "latency_ms": {"p50": round(float(np.median(ms)), 1), "p95": round(float(np.percentile(ms, 95)), 1)}}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--out", type=Path, default=Path("checkpoints/core"))
    ap.add_argument("--dev", default="data/synthetic_v4/dev.jsonl", help="texts for the parity checks")
    ap.add_argument("-n", type=int, default=300)
    ap.add_argument("--fp16-weights", action="store_true",
                    help="store 2D FP32 MatMul weights as FP16 with inline FP32 Cast (~2x smaller encoder, 0% accuracy loss)")
    ap.add_argument("--apply-temps", action="store_true",
                    help="bake calibration.temperatures from source meta.json into the exported ONNX outputs")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    src = json.loads((a.ckpt / "meta.json").read_text(encoding="utf-8"))
    raw_temps = (src.get("calibration") or {}).get("temperatures") if a.apply_temps else None
    temps = {k: float(raw_temps[k]) for k in OUTPUTS if k in raw_temps} if raw_temps else None
    core = DynamicLoRALawParser(load(a.ckpt)[0])
    fp32 = export_core(core, a.out / "core.onnx", temperatures=temps)
    int8 = a.out / "core.int8.onnx"
    # embedding-only int8, as in export_onnx.py. Gather on graph inputs (the adapter) is not quantized.
    quantize_dynamic(fp32, int8, weight_type=QuantType.QInt8, op_types_to_quantize=["Gather"])
    if a.fp16_weights:
        compress_matmul_weights_fp16(int8, int8)
    for f in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        shutil.copy2(a.ckpt / f, a.out / f)
    meta = {**src, "source_ckpt": str(a.ckpt), "source_model_sha256": sha256(a.ckpt / "model.pt"),
            "core_sha256": sha256(int8), "core_fp32_sha256": sha256(fp32),
            "tokenizer_sha256": sha256(a.out / "tokenizer.json"),
            "weight_precision": ("int8_embeddings_fp16_matmul_weights" if a.fp16_weights
                                 else "int8_embeddings_fp32_matmul_weights"),
            "temperatures_applied": bool(temps),
            "inputs": INPUTS, "outputs": OUTPUTS,
            "lora": {"rank": LORA_RANK, "alpha": LORA_ALPHA, "targets": ["attention.self.query", "attention.self.value"],
                     "num_layers": core.num_layers, "hidden_size": core.hidden_size}}
    (a.out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    with open(a.dev, encoding="utf-8") as f:
        texts = [json.loads(line)["text"] for line in f if line.strip()][:a.n]
    print(json.dumps({"core_sha256": meta["core_sha256"], **check(a.ckpt, int8, texts)}, indent=2))


if __name__ == "__main__":
    main()
