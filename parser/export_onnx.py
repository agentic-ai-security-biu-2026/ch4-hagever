"""Export a checkpoint to ONNX, quantize to int8, and check it against PyTorch.

  python -m parser.export_onnx checkpoints/best --dev data/synthetic/dev.jsonl
Writes <ckpt>/model.onnx and <ckpt>/model.int8.onnx (int8 embeddings, fp32 encoder); prints agreement, size and CPU latency.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from parser.labels import HEADS, MULTI_LABEL
from parser.model import MAX_LEN, load

OUTPUTS = [*HEADS, "bio"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def max_len(ckpt: Path) -> int:
    """The max_len the checkpoint was trained with (meta.json), else the model default."""
    try:
        return int(json.loads((ckpt / "meta.json").read_text()).get("max_len", MAX_LEN))
    except (OSError, ValueError, AttributeError):
        return MAX_LEN


def stamp_sha(ckpt: Path, int8: Path) -> str:
    """Write model_sha256 (of the int8 ONNX that infer loads) into meta.json, keeping other keys."""
    path = ckpt / "meta.json"
    meta = json.loads(path.read_text()) if path.exists() else {}
    meta["model_sha256"] = sha256(int8)
    path.write_text(json.dumps(meta, indent=2))
    return meta["model_sha256"]


class _Tuple(torch.nn.Module):
    """ONNX needs positional outputs: same order as OUTPUTS."""
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask):
        out = self.m(input_ids, attention_mask)
        return tuple(out[k] for k in OUTPUTS)


def export(ckpt: Path) -> Path:
    model, tok = load(ckpt)
    ex = tok("export sample", return_tensors="pt")
    fp32, int8 = ckpt / "model.onnx", ckpt / "model.int8.onnx"
    axes = {"input_ids": {0: "b", 1: "t"}, "attention_mask": {0: "b", 1: "t"}, "bio": {0: "b", 1: "t"}}
    axes |= {h: {0: "b"} for h in HEADS}
    torch.onnx.export(_Tuple(model), (ex["input_ids"], ex["attention_mask"]), fp32, dynamo=False,
                      input_names=["input_ids", "attention_mask"], output_names=OUTPUTS,
                      dynamic_axes=axes, opset_version=17)
    # int8 only for the 250k-token embedding table (~3/4 of the weights). Measured on dev:
    # int8 MatMuls cost ~7 macro points (span F1 .97 -> .78); embedding-only int8 loses nothing.
    quantize_dynamic(fp32, int8, weight_type=QuantType.QInt8, op_types_to_quantize=["Gather"])
    stamp_sha(ckpt, int8)
    return int8


def check(ckpt: Path, onnx_path: Path, dev: str | None, n: int = 300):
    model, tok = load(ckpt)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    texts = [json.loads(line)["text"] for line in open(dev, encoding="utf-8")][:n] if dev else ["Never call wire_transfer."]
    agree = {k: 0 for k in OUTPUTS}
    lat, n_tok = [], max_len(ckpt)
    for t in texts:
        enc = tok(t, truncation=True, max_length=n_tok, return_tensors="np")
        feed = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}
        t0 = time.perf_counter()
        got = dict(zip(OUTPUTS, sess.run(OUTPUTS, feed)))
        lat.append(time.perf_counter() - t0)
        with torch.no_grad():
            ref = model(torch.from_numpy(feed["input_ids"]), torch.from_numpy(feed["attention_mask"]))
        for k in OUTPUTS:
            r = ref[k].numpy()
            same = ((r > 0) == (got[k] > 0)).all() if k in MULTI_LABEL else (r.argmax(-1) == got[k].argmax(-1)).all()
            agree[k] += bool(same)
    lat = np.array(lat[5:] or lat) * 1000  # drop warm-up runs
    print(json.dumps({"onnx": onnx_path.name, "size_mb": round(onnx_path.stat().st_size / 2**20, 1),
                      "n": len(texts), "agreement": {k: round(v / len(texts), 4) for k, v in agree.items()},
                      "latency_ms": {"p50": round(float(np.median(lat)), 1), "p95": round(float(np.percentile(lat, 95)), 1)}},
                     indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("--dev", help="jsonl used to compare ONNX vs PyTorch predictions")
    ap.add_argument("--stamp-only", action="store_true", help="only write model_sha256 of the existing model.int8.onnx")
    a = ap.parse_args()
    if a.stamp_only:
        print(json.dumps({"ckpt": str(a.ckpt), "model_sha256": stamp_sha(a.ckpt, a.ckpt / "model.int8.onnx")}))
        return
    check(a.ckpt, export(a.ckpt), a.dev)


if __name__ == "__main__":
    main()
