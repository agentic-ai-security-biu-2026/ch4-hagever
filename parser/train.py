"""Train the law parser. CPU works; GPU (CUDA/ROCm) is used if present.

  python -m parser.train --train data/synthetic/train.jsonl --dev data/synthetic/dev.jsonl --out checkpoints/best
  python -m parser.train --train data/synthetic/train.jsonl --limit 50 --epochs 30 --lr 1e-4   # quick overfit sanity check
"""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import get_linear_schedule_with_warmup

from parser.labels import HEADS, IGNORE_INDEX, MULTI_LABEL, bio_spans
from parser.model import ENCODER, MAX_LEN, encode, load, loss_fn, pretrained, save
from parser.schema import Record


def read_jsonl(path: str, limit: int | None = None) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        recs = [json.loads(line) for line in f if line.strip()]
    for r in recs:
        Record.model_validate(r)  # fail fast on contract violations
    return recs[:limit]


def collate(items: list[dict], pad_id: int) -> dict:
    n = max(len(i["input_ids"]) for i in items)
    pad = lambda seq, v: seq + [v] * (n - len(seq))
    b = {"input_ids": torch.tensor([pad(i["input_ids"], pad_id) for i in items]),
         "attention_mask": torch.tensor([pad([1] * len(i["input_ids"]), 0) for i in items]),
         "bio": torch.tensor([pad(i["bio"], IGNORE_INDEX) for i in items])}
    for h in HEADS:
        b[h] = torch.tensor([i[h] for i in items])
        if h in MULTI_LABEL:
            b[f"{h}_mask"] = torch.tensor([i[f"{h}_mask"] for i in items])
    return b


def batches(items, size, pad_id, shuffle=False):
    order = list(range(len(items)))
    if shuffle:
        random.shuffle(order)
    for i in range(0, len(order), size):
        yield collate([items[j] for j in order[i:i + size]], pad_id)


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if tp else float(not (fp or fn))


@torch.no_grad()
def evaluate(model, items, pad_id, device, bs=64) -> dict:
    """Per-head accuracy on applicable examples, entity micro-F1, BIO exact-span F1."""
    model.eval()
    hit = {h: 0 for h in HEADS}
    n = {h: 0 for h in HEADS}
    ent, span = [0, 0, 0], [0, 0, 0]  # tp, fp, fn
    for b in batches(items, bs, pad_id):
        out = model(b["input_ids"].to(device), b["attention_mask"].to(device))
        for h in HEADS:
            if h in MULTI_LABEL:
                m = b[f"{h}_mask"]
                pred, gold = (out[h].cpu()[m] > 0), b[h][m].bool()
                ent[0] += (pred & gold).sum().item()
                ent[1] += (pred & ~gold).sum().item()
                ent[2] += (~pred & gold).sum().item()
                hit[h] += (pred == gold).all(1).sum().item()
                n[h] += m.sum().item()
            else:
                m = b[h] != IGNORE_INDEX
                hit[h] += (out[h].argmax(-1).cpu()[m] == b[h][m]).sum().item()
                n[h] += m.sum().item()
        pred_bio = out["bio"].argmax(-1).cpu()
        for p, g in zip(pred_bio, b["bio"]):
            keep = g != IGNORE_INDEX
            ps, gs = bio_spans(p[keep].tolist()), bio_spans(g[keep].tolist())
            span[0] += len(ps & gs)
            span[1] += len(ps - gs)
            span[2] += len(gs - ps)
    m = {f"{h}_acc": hit[h] / n[h] for h in HEADS if n[h]}
    m["entity_f1"] = f1(*ent)
    m["span_f1"] = f1(*span)
    m["macro"] = sum(m.values()) / len(m)
    return {k: round(v, 4) for k, v in m.items()}


def _ece(probs: torch.Tensor, correct: torch.Tensor, bins: int = 15) -> float:
    edges = torch.linspace(0.0, 1.0, bins + 1)
    n, ece = probs.numel(), 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (probs >= lo) & (probs <= hi) if lo == 0 else (probs > lo) & (probs <= hi)
        if m.any():
            ece += (m.sum().item() / n) * abs(correct[m].mean().item() - probs[m].mean().item())
    return ece


@torch.no_grad()
def fit_temperatures(model, items, pad_id, device, bs=64) -> dict:
    """Fit per-head scalar temperature T in [1.0, 5.0] minimizing dev NLL, with 15-bin ECE before/after."""
    from scipy.optimize import minimize_scalar

    model.eval()
    all_heads = [*HEADS, "bio"]
    lbuf, gbuf = {h: [] for h in all_heads}, {h: [] for h in all_heads}
    for b in batches(items, bs, pad_id):
        out = model(b["input_ids"].to(device), b["attention_mask"].to(device))
        for h in all_heads:
            m = b[f"{h}_mask"] if h in MULTI_LABEL else b[h] != IGNORE_INDEX
            if m.any():
                lbuf[h].append(out[h].cpu().float()[m])
                gbuf[h].append(b[h][m])

    temps, nll_b, nll_a, ece_b, ece_a = {}, {}, {}, {}, {}
    for h in all_heads:
        if not lbuf[h]:
            temps[h], nll_b[h], nll_a[h], ece_b[h], ece_a[h] = 1.0, None, None, None, None
            continue
        logits, gold = torch.cat(lbuf[h]), torch.cat(gbuf[h])
        multi = h in MULTI_LABEL

        def nll(t: float) -> float:
            s = logits / t
            return (F.binary_cross_entropy_with_logits(s, gold) if multi else F.cross_entropy(s, gold)).item()

        def ece(t: float) -> float:
            if multi:
                p = torch.sigmoid(logits / t).reshape(-1)
                conf = torch.where(p >= 0.5, p, 1.0 - p)
                corr = ((p >= 0.5) == gold.bool().reshape(-1)).float()
            else:
                conf, pred = F.softmax(logits / t, dim=-1).max(dim=-1)
                corr = (pred == gold).float()
            return _ece(conf, corr)

        nb = nll(1.0)
        res = minimize_scalar(nll, bounds=(1.0, 5.0), method="bounded")
        t_opt = float(res.x) if float(res.fun) <= nb else 1.0
        temps[h] = round(t_opt, 4)
        nll_b[h], nll_a[h] = round(nb, 4), round(nll(t_opt), 4)
        ece_b[h], ece_a[h] = round(ece(1.0), 4), round(ece(t_opt), 4)
    return {"temperatures": temps, "nll_before": nll_b, "nll_after": nll_a,
            "ece_before": ece_b, "ece_after": ece_a}


def sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", help="default: score on the training set (overfit check)")
    ap.add_argument("--out", default="checkpoints/best")
    ap.add_argument("--encoder", default=ENCODER)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5, help="encoder learning rate")
    ap.add_argument("--head-lr", type=float, default=1e-3, help="learning rate of the freshly initialised heads")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=MAX_LEN)
    ap.add_argument("--limit", type=int, help="use only the first N training records")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--bf16", action="store_true", help="bf16 autocast for training steps on GPU (eval stays fp32)")
    ap.add_argument("--no-calibrate", action="store_true", help="skip post-training temperature scaling on dev")
    a = ap.parse_args()

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    model, tok = pretrained(a.encoder)
    model.to(device)
    train = [encode(r, tok, a.max_len) for r in read_jsonl(a.train, a.limit)]
    dev = [encode(r, tok, a.max_len) for r in read_jsonl(a.dev)] if a.dev else train
    print(f"device={device} train={len(train)} dev={len(dev)}", flush=True)

    heads = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": model.encoder.parameters(), "lr": a.lr},
                             {"params": heads, "lr": a.head_lr}], weight_decay=0.01)
    steps = a.epochs * -(-len(train) // a.bs)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    best = -1.0
    for ep in range(1, a.epochs + 1):
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        for b in batches(train, a.bs, tok.pad_token_id, shuffle=True):
            b = {k: v.to(device) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.bf16 and device == "cuda"):
                loss = loss_fn(model(b["input_ids"], b["attention_mask"]), b)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot, nb = tot + loss.item(), nb + 1
        m = evaluate(model, dev, tok.pad_token_id, device)
        print(json.dumps({"epoch": ep, "loss": round(tot / nb, 4), "sec": round(time.time() - t0), **m}), flush=True)
        if m["macro"] > best:
            best = m["macro"]
            meta = {"encoder": a.encoder, "max_len": a.max_len, "epoch": ep, "dev": m, "seed": a.seed,
                    "train_sha": sha256(a.train), "dev_sha": sha256(a.dev) if a.dev else None}
            save(model, tok, a.out, meta)
    print(f"best macro={best} saved to {a.out}")
    if a.dev and not a.no_calibrate and (Path(a.out) / "model.pt").exists():
        best_model, _ = load(a.out)
        best_model.to(device)
        cal = fit_temperatures(best_model, dev, tok.pad_token_id, device)
        meta_path = Path(a.out) / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["calibration"] = cal
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(json.dumps({"calibration": cal}), flush=True)


if __name__ == "__main__":
    main()
