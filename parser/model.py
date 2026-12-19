"""Multilingual encoder + classification heads + token BIO head."""
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

from parser.labels import APPLIES, BIO, BIO2ID, HEAD2ID, HEADS, IGNORE_INDEX, MULTI_LABEL

ENCODER = "xlm-roberta-base"
MAX_LEN = 96


class LawParser(nn.Module):
    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.encoder = encoder
        hid = encoder.config.hidden_size
        self.drop = nn.Dropout(0.1)
        self.heads = nn.Linear(hid, sum(len(cs) for cs in HEADS.values()))  # all sentence heads, split below
        self.bio = nn.Linear(hid, len(BIO))

    def forward(self, input_ids, attention_mask):
        x = self.drop(self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state)
        parts = self.heads(x[:, 0]).split([len(cs) for cs in HEADS.values()], dim=-1)  # <s> token
        out = dict(zip(HEADS, parts))
        out["bio"] = self.bio(x)
        return out


def loss_fn(logits: dict, batch: dict) -> torch.Tensor:
    """Sum of head losses; masked labels (-100 / mask 0) contribute nothing."""
    total = logits["bio"].sum() * 0.0  # keeps the graph; an all-IGNORE BIO batch must give 0, not NaN
    if (batch["bio"] != IGNORE_INDEX).any():
        total = total + F.cross_entropy(logits["bio"].flatten(0, 1), batch["bio"].flatten(), ignore_index=IGNORE_INDEX)
    for h in HEADS:
        if h in MULTI_LABEL:
            m = batch[f"{h}_mask"]
            if m.any():
                bce = F.binary_cross_entropy_with_logits(logits[h], batch[h], reduction="none")
                total = total + bce[m].sum(-1).mean()  # sum over labels: same scale as one CE head
        elif (batch[h] != IGNORE_INDEX).any():
            total = total + F.cross_entropy(logits[h], batch[h], ignore_index=IGNORE_INDEX)
    return total


def encode(rec: dict, tok, max_len: int = MAX_LEN) -> dict:
    """One jsonl record -> token ids, BIO ids (from char spans via offset_mapping) and head targets."""
    enc = tok(rec["text"], truncation=True, max_length=max_len, return_offsets_mapping=True)
    bio, prev = [], None
    for s, e in enc["offset_mapping"]:
        hit = None if s == e else next((i for i, sp in enumerate(rec["spans"]) if s < sp["end"] and e > sp["start"]), None)
        bio.append(IGNORE_INDEX if s == e else BIO2ID["O"] if hit is None
                   else BIO2ID[f"{'I' if hit == prev else 'B'}-{rec['spans'][hit]['tag']}"])
        prev = hit
    item = {"input_ids": enc["input_ids"], "bio": bio}
    lab = rec["labels"]
    for h, cs in HEADS.items():
        v = lab.get(h) if h in APPLIES[lab["type"]] else None
        if h in MULTI_LABEL:
            item[h] = [float(c in (v or [])) for c in cs]
            item[f"{h}_mask"] = v is not None
        else:
            item[h] = IGNORE_INDEX if v is None else HEAD2ID[h][v]
    return item


def save(model: LawParser, tok, out: str | Path, meta: dict):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model.encoder.config.save_pretrained(out)
    tok.save_pretrained(out)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out / "model.pt")
    (out / "meta.json").write_text(json.dumps(meta, indent=2))


def load(path: str | Path) -> tuple[LawParser, object]:
    """Offline load from a saved checkpoint dir; weights_only=True (no pickle code execution)."""
    path = Path(path)
    model = LawParser(AutoModel.from_config(AutoConfig.from_pretrained(path)))
    model.load_state_dict(torch.load(path / "model.pt", map_location="cpu", weights_only=True))
    return model.eval(), AutoTokenizer.from_pretrained(path)


def pretrained(name: str = ENCODER) -> tuple[LawParser, object]:
    return LawParser(AutoModel.from_pretrained(name)), AutoTokenizer.from_pretrained(name)
