"""Frozen v4 core + runtime LoRA language packs.

The adapter is plain data, passed into forward() as 4 tensors, so one ONNX session serves every language:
  lora_A [2L, H, r], lora_B [2L, r, H]: low-rank deltas on attention.self.query / .value of all L layers
  heads_delta [H, sum(heads)], bio_delta [H, len(BIO)]: linear residuals on the two output layers
With an all-zero adapter the output equals the frozen core exactly (every delta adds exact zeros).
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from parser.labels import BIO, HEADS
from parser.model import LawParser

LORA_RANK, LORA_ALPHA = 8, 16.0
LORA_SCALE = LORA_ALPHA / LORA_RANK
N_HEAD_OUT = sum(len(cs) for cs in HEADS.values())
KEYS = ("lora_A", "lora_B", "heads_delta", "bio_delta")
MAX_PACK_BYTES = 64 * 2**20  # an adapter.npz is ~0.7 MB; refuse anything absurd before parsing


def adapter_shapes(num_layers: int = 12, hidden_size: int = 768, rank: int = LORA_RANK) -> dict[str, tuple]:
    n = 2 * num_layers
    return {"lora_A": (n, hidden_size, rank), "lora_B": (n, rank, hidden_size),
            "heads_delta": (hidden_size, N_HEAD_OUT), "bio_delta": (hidden_size, len(BIO))}


def zero_adapter(num_layers: int = 12, hidden_size: int = 768) -> dict[str, np.ndarray]:
    return {k: np.zeros(s, np.float32) for k, s in adapter_shapes(num_layers, hidden_size).items()}


class _LoRALinear(nn.Module):
    """Frozen Linear + scale * (x @ A[i]) @ B[i], with A and B read from the owner's current adapter."""

    def __init__(self, base: nn.Linear, idx: int, ctx: dict):
        super().__init__()
        self.base, self.idx, self.ctx = base, idx, ctx

    def forward(self, x):
        a, b = self.ctx["lora_A"][self.idx], self.ctx["lora_B"][self.idx]
        return self.base(x) + LORA_SCALE * ((x @ a) @ b)


class DynamicLoRALawParser(nn.Module):
    def __init__(self, base: LawParser):
        super().__init__()
        for p in base.parameters():
            p.requires_grad_(False)
        self.base, self._ctx = base, {}
        cfg = base.encoder.config
        self.num_layers, self.hidden_size = cfg.num_hidden_layers, cfg.hidden_size
        for i, layer in enumerate(base.encoder.encoder.layer):
            att = layer.attention.self
            att.query = _LoRALinear(att.query, 2 * i, self._ctx)
            att.value = _LoRALinear(att.value, 2 * i + 1, self._ctx)

    def forward(self, input_ids, attention_mask, lora_A, lora_B, heads_delta, bio_delta) -> dict:
        self._ctx.update(lora_A=lora_A, lora_B=lora_B)
        try:
            b = self.base
            x = b.drop(b.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state)
        finally:
            self._ctx.clear()  # never keep an adapter (or its autograd graph) alive between calls
        cls = x[:, 0]
        parts = (b.heads(cls) + cls @ heads_delta).split([len(cs) for cs in HEADS.values()], dim=-1)
        out = dict(zip(HEADS, parts))
        out["bio"] = b.bio(x) + x @ bio_delta
        return out


class Adapter(nn.Module):
    """Trainable adapter tensors (training only; inference passes plain arrays)."""

    def __init__(self, num_layers: int, hidden_size: int, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        z = {k: torch.zeros(s) for k, s in adapter_shapes(num_layers, hidden_size).items()}
        bound = 1 / hidden_size ** 0.5  # same scale as PEFT's kaiming_uniform(a=sqrt(5)) init of A
        z["lora_A"] = (torch.rand(z["lora_A"].shape, generator=g) * 2 - 1) * bound
        self.p = nn.ParameterDict({k: nn.Parameter(v) for k, v in z.items()})  # B and deltas start at zero

    def tensors(self, fp16_round: bool = False) -> dict[str, torch.Tensor]:
        """fp16_round=True gives exactly what save_adapter ships (for honest dev numbers)."""
        return {k: (self.p[k].detach().half().float() if fp16_round else self.p[k]) for k in KEYS}


class Bound(nn.Module):
    """core + fixed adapter -> the 2-input LawParser interface (for train.evaluate and parity checks)."""

    def __init__(self, core: DynamicLoRALawParser, adapter: dict):
        super().__init__()
        self.core, self.adapter = core, adapter

    def forward(self, input_ids, attention_mask):
        return self.core(input_ids, attention_mask, *(self.adapter[k] for k in KEYS))


class _Tuple(nn.Module):
    """ONNX needs positional outputs, in OUTPUTS order."""

    def __init__(self, core: DynamicLoRALawParser):
        super().__init__()
        self.core = core

    def forward(self, input_ids, attention_mask, lora_A, lora_B, heads_delta, bio_delta):
        out = self.core(input_ids, attention_mask, lora_A, lora_B, heads_delta, bio_delta)
        return tuple(out[k] for k in [*HEADS, "bio"])


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_adapter(path, lora_A, lora_B, heads_delta, bio_delta, meta: dict) -> dict:
    """Write <path>/adapter.npz (float16) and <path>/pack.json (with the npz sha256). Returns pack.json."""
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    arrs = dict(zip(KEYS, (lora_A, lora_B, heads_delta, bio_delta)))
    arrs = {k: (v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v)).astype(np.float16) for k, v in arrs.items()}
    np.savez(out / "adapter.npz", **arrs)
    n2, hid, rank = arrs["lora_A"].shape
    pack = {**meta, "num_layers": n2 // 2, "hidden_size": hid, "rank": rank, "alpha": LORA_ALPHA,
            "dtype": "float16", "sha256": sha256(out / "adapter.npz")}
    pack["adapter_sha256"] = pack["sha256"]  # explicit name; lang_packs and load_adapter check "sha256"
    (out / "pack.json").write_text(json.dumps(pack, indent=2, ensure_ascii=False))
    return pack


def load_adapter(pack_dir, verify_sha: bool = True) -> tuple[dict[str, np.ndarray], dict]:
    """Load a pack as fp32 arrays. Raises ValueError on a sha mismatch, wrong keys/shapes or non-finite values."""
    d = Path(pack_dir)
    meta = json.loads((d / "pack.json").read_text(encoding="utf-8"))
    npz = d / "adapter.npz"
    if npz.stat().st_size > MAX_PACK_BYTES:
        raise ValueError("adapter.npz too large")
    if verify_sha and sha256(npz) != meta.get("sha256"):
        raise ValueError(f"adapter sha256 mismatch in {d}")
    with np.load(npz, allow_pickle=False) as z:
        if set(z.files) != set(KEYS):
            raise ValueError(f"adapter keys {sorted(z.files)} != {sorted(KEYS)}")
        arrs = {k: z[k].astype(np.float32) for k in KEYS}
    want = adapter_shapes(int(meta["num_layers"]), int(meta["hidden_size"]), int(meta["rank"]))
    for k, a in arrs.items():
        if a.shape != want[k] or not np.isfinite(a).all():
            raise ValueError(f"bad adapter array {k}: shape {a.shape}, want {want[k]}")
    if float(meta.get("alpha", LORA_ALPHA)) != LORA_ALPHA or int(meta["rank"]) != LORA_RANK:
        raise ValueError("pack rank/alpha differ from the core's fixed LoRA scale")
    return arrs, meta
