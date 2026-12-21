"""Offline core vocabulary pruning CLI (extracted from parser/lang_packs.py at 02503a4).

Needs stdlib + numpy + onnx. No torch, no transformers.
Keeps runtime parser/lang_packs.py free of offline ONNX pruning dependencies.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

CORE_LANGS = ("en", "he")
OPTIONAL_LANGS = {
    "ru": "Russian (Русский)",
    "ar": "Arabic (العربية)",
    "de": "German (Deutsch)",
    "fr": "French (Français)",
    "es": "Spanish (Español)",
}
SPECIAL = ("<s>", "<pad>", "</s>", "<unk>", "<mask>")

# Characters every language needs: ASCII, Latin-1 punctuation, general punctuation, currency (₪), the "▁" word mark.
_COMMON = ((0x20, 0x7E), (0xA0, 0xBF), (0x2000, 0x206F), (0x20A0, 0x20CF), (0x2581, 0x2581))
_LATIN = ((0xC0, 0x24F), (0x1E00, 0x1EFF))
SCRIPTS = {
    "en": (),
    "he": ((0x590, 0x5FF), (0xFB1D, 0xFB4F)),
    "ru": ((0x400, 0x52F),),
    "ar": ((0x600, 0x6FF), (0x750, 0x77F), (0x8A0, 0x8FF), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)),
    "de": _LATIN,
    "fr": _LATIN,
    "es": _LATIN,
}


def _langs(enabled) -> list[str]:
    bad = set(enabled) - set(CORE_LANGS) - set(OPTIONAL_LANGS)
    if bad:
        raise ValueError(f"unknown language codes: {sorted(bad)}")
    return [*CORE_LANGS, *(c for c in OPTIONAL_LANGS if c in set(enabled))]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _allowed(keep_langs) -> list[tuple[int, int]]:
    return [*_COMMON, *(r for lang in _langs(keep_langs) for r in SCRIPTS[lang])]


def keep_token(token: str, ranges) -> bool:
    """Keep a token only if every character is allowed, so kept-language text tokenizes exactly as before."""
    return token in SPECIAL or all(any(a <= ord(c) <= b for a, b in ranges) for c in token)


def prune_core_vocab(core_dir: Path, keep_langs, out_dir: Path) -> dict:
    """Write a copy of the core with only the tokens of keep_langs. Returns the new meta.json."""
    import onnx
    from onnx import numpy_helper

    core_dir, out_dir = Path(core_dir), Path(out_dir)
    model_path = next(p for p in (core_dir / "core.int8.onnx", core_dir / "model.int8.onnx") if p.exists())
    size_before = model_path.stat().st_size
    tok = json.loads((core_dir / "tokenizer.json").read_text(encoding="utf-8"))
    vocab = tok["model"]["vocab"]
    ranges = _allowed(keep_langs)
    keep = [i for i, (t, _) in enumerate(vocab) if keep_token(t, ranges)]
    new_id = {old: new for new, old in enumerate(keep)}
    if any(new_id.get(i) != i for i, (t, _) in enumerate(vocab) if t in SPECIAL[:4]):
        raise ValueError("special tokens must keep ids 0-3 (the graph compares against pad id)")

    tok["model"]["vocab"] = [vocab[i] for i in keep]
    tok["model"]["unk_id"] = new_id[tok["model"]["unk_id"]]
    for t in tok.get("added_tokens", []):
        t["id"] = new_id[t["id"]]
    for sp in ((tok.get("post_processor") or {}).get("special_tokens") or {}).values():
        sp["ids"] = [new_id[i] for i in sp["ids"]]
    if tok.get("padding"):
        tok["padding"]["pad_id"] = new_id[tok["padding"]["pad_id"]]

    model = onnx.load(str(model_path))
    rows = np.array(keep, dtype=np.int64)
    sliced = 0
    for init in model.graph.initializer:
        if init.dims and init.dims[0] == len(vocab):  # the word-embedding table (fp32, or int8 with per-row scales)
            init.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(init)[rows], init.name))
            sliced += 1
    if not sliced:
        raise ValueError("no embedding table with the vocab size found")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_model = out_dir / model_path.name
    out_tok = out_dir / "tokenizer.json"
    onnx.save(model, str(out_model))
    out_tok.write_text(json.dumps(tok, ensure_ascii=False), encoding="utf-8")
    meta_in = core_dir / "meta.json"
    meta = json.loads(meta_in.read_text(encoding="utf-8")) if meta_in.exists() else {}
    saved = size_before - out_model.stat().st_size
    sha_key = "core_sha256" if model_path.name == "core.int8.onnx" else "model_sha256"
    meta.update(
        pruned_langs=_langs(keep_langs),
        vocab_before=len(vocab),
        vocab_after=len(keep),
        saved_mb=round(saved / 2**20, 1),
        **{sha_key: _sha256(out_model), "tokenizer_sha256": _sha256(out_tok)},
    )
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    if out_dir.resolve() != core_dir.resolve():
        for extra in ("config.json", "tokenizer_config.json"):
            if (core_dir / extra).exists():
                shutil.copy2(core_dir / extra, out_dir / extra)
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Language pack utilities (offline core vocabulary pruning).")
    ap.add_argument("--prune-core", type=Path, required=True, help="source core checkpoint directory")
    ap.add_argument("--langs", default="en,he,ru,ar,de,fr,es", help="comma-separated language codes to keep")
    ap.add_argument("--out", type=Path, required=True, help="output directory for pruned core")
    a = ap.parse_args(argv)
    langs = [c.strip() for c in a.langs.split(",") if c.strip()]
    meta = prune_core_vocab(a.prune_core, langs, a.out)
    keys = ("pruned_langs", "vocab_before", "vocab_after", "saved_mb", "core_sha256", "model_sha256", "tokenizer_sha256")
    print(json.dumps({k: meta[k] for k in keys if k in meta}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
