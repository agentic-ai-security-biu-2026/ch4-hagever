"""Train one runtime-LoRA language pack on a frozen core. Only the 4 adapter tensors train.

  python -m parser.train_lora --core checkpoints/v4 --lang ru --train data/lang_packs/ru/train.jsonl \
      --dev data/lang_packs/ru/dev.jsonl --out checkpoints/packs/ru --epochs 6 --bf16
Dev metrics are measured with the fp16-rounded adapter, which is exactly what save_adapter ships.

No-regression gate: an epoch is saved only if its dev type and verdict accuracy are at least the frozen
core's (zero adapter). If no epoch passes, nothing is written and the exit code is 2.
--kl adds lam * KL(core || core+adapter) on the sentence heads, which keeps the pack near the core's decisions.
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import get_cosine_schedule_with_warmup

from parser.labels import HEADS, MULTI_LABEL
from parser.lora import Adapter, Bound, DynamicLoRALawParser, save_adapter, sha256, zero_adapter
from parser.model import MAX_LEN, encode, load, loss_fn
from parser.train import batches, evaluate, read_jsonl
from parser.train import sha256 as short_sha


def core_sha(core_dir: Path, ckpt: Path) -> str | None:
    """sha256 of the exported core.int8.onnx, if that export was made from this exact checkpoint."""
    meta = core_dir / "meta.json"
    if not meta.exists():
        return None
    m = json.loads(meta.read_text())
    return m.get("core_sha256") if m.get("source_model_sha256") == sha256(ckpt / "model.pt") else None


GATED = ("type_acc", "verdict_acc")
KL_HEADS = [h for h in HEADS if h not in MULTI_LABEL]


def gate(m: dict, zero: dict) -> dict:
    """Per gated metric: (pack, zero adapter, passed). A pack may not be worse than the frozen core."""
    return {k: (m[k], zero[k], m[k] >= zero[k]) for k in GATED if k in m and k in zero}


def kl_to_core(out: dict, ref: dict) -> torch.Tensor:
    """Mean KL(core || core+adapter) over the single-label sentence heads."""
    return sum(F.kl_div(F.log_softmax(out[h].float(), -1), F.log_softmax(ref[h].float(), -1),
                        log_target=True, reduction="batchmean") for h in KL_HEADS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", type=Path, default=Path("checkpoints/v4"), help="frozen LawParser checkpoint")
    ap.add_argument("--core-onnx", type=Path, default=Path("checkpoints/core"), help="export dir, for core_sha256")
    ap.add_argument("--lang", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-4, help="LoRA A/B learning rate")
    ap.add_argument("--delta-lr", type=float, default=1e-3, help="heads_delta / bio_delta learning rate")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--bf16", action="store_true", help="bf16 autocast for training steps on GPU (eval stays fp32)")
    ap.add_argument("--kl", type=float, default=0.0, help="weight of KL to the frozen core on sentence heads")
    a = ap.parse_args()

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    base, tok = load(a.core)
    core = DynamicLoRALawParser(base).to(device)
    ad = Adapter(core.num_layers, core.hidden_size, seed=a.seed).to(device)
    train = [encode(r, tok, MAX_LEN) for r in read_jsonl(a.train, a.limit)]
    dev = [encode(r, tok, MAX_LEN) for r in read_jsonl(a.dev)]
    n_train = sum(p.numel() for p in ad.parameters())
    n_frozen = sum(p.numel() for p in core.parameters())
    print(f"device={device} lang={a.lang} train={len(train)} dev={len(dev)} "
          f"trainable={n_train:,} frozen={n_frozen:,} ({100 * n_train / n_frozen:.2f}%)", flush=True)

    zero_dev = evaluate(Bound(core, ad.tensors(fp16_round=True)), dev, tok.pad_token_id, device)
    print(json.dumps({"epoch": 0, "note": "frozen core, zero adapter", **zero_dev}), flush=True)

    opt = torch.optim.AdamW([{"params": [ad.p["lora_A"], ad.p["lora_B"]], "lr": a.lr},
                             {"params": [ad.p["heads_delta"], ad.p["bio_delta"]], "lr": a.delta_lr}],
                            weight_decay=0.01)
    steps = a.epochs * -(-len(train) // a.bs)
    sched = get_cosine_schedule_with_warmup(opt, int(0.06 * steps), steps)
    zero_t = {k: torch.from_numpy(v).to(device) for k, v in zero_adapter(core.num_layers, core.hidden_size).items()}
    best, best_m, t_start = -1.0, None, time.time()
    for ep in range(1, a.epochs + 1):
        core.train()
        t0, tot, nb = time.time(), 0.0, 0
        for b in batches(train, a.bs, tok.pad_token_id, shuffle=True):
            b = {k: v.to(device) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.bf16 and device == "cuda"):
                out = core(b["input_ids"], b["attention_mask"], *ad.tensors().values())
                loss = loss_fn(out, b)
                if a.kl:
                    with torch.no_grad():
                        ref = core(b["input_ids"], b["attention_mask"], *zero_t.values())
                    loss = loss + a.kl * kl_to_core(out, ref)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ad.parameters(), 1.0)
            opt.step()
            sched.step()
            tot, nb = tot + loss.item(), nb + 1
        m = evaluate(Bound(core, ad.tensors(fp16_round=True)), dev, tok.pad_token_id, device)
        g = gate(m, zero_dev)
        ok = all(p for *_, p in g.values())
        print(json.dumps({"epoch": ep, "loss": round(tot / nb, 4), "sec": round(time.time() - t0), "gate": ok, **m}), flush=True)
        if ok and m["macro"] > best:
            best, best_m = m["macro"], m
            meta = {"lang": a.lang, "epoch": ep, "dev": m, "dev_zero_adapter": zero_dev, "seed": a.seed,
                    "train_sha": short_sha(a.train), "dev_sha": short_sha(a.dev), "n_train": len(train),
                    "core_ckpt": str(a.core), "core_model_sha256": sha256(a.core / "model.pt"),
                    "core_sha256": core_sha(a.core_onnx, a.core), "trainable_params": n_train,
                    "hparams": {"epochs": a.epochs, "lr": a.lr, "delta_lr": a.delta_lr, "bs": a.bs, "kl": a.kl},
                    "gate": {k: {"pack": v[0], "zero": v[1]} for k, v in g.items()}}
            save_adapter(a.out, *ad.tensors().values(), meta=meta)
    if best_m is None:
        print(json.dumps({"lang": a.lang, "error": "no epoch passed the no-regression gate; pack not written",
                          "zero_adapter": {k: zero_dev[k] for k in GATED if k in zero_dev}}), flush=True)
        raise SystemExit(2)
    size_kb = (a.out / "adapter.npz").stat().st_size / 1024
    print(json.dumps({"lang": a.lang, "best_macro": best, "train_sec": round(time.time() - t_start),
                      "adapter_kb": round(size_kb), "per_head": best_m, "out": str(a.out)}), flush=True)


if __name__ == "__main__":
    main()
