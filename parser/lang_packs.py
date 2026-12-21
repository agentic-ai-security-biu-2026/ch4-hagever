"""Language packs: which languages are on and verified lazy loading of their dynamic LoRA adapters.

Runtime needs only stdlib + numpy. No torch, no onnx, no transformers.
(Offline ONNX vocabulary pruning lives on the `training` branch.)
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

CORE_LANGS = ("en", "he")
OPTIONAL_LANGS = {"ru": "Russian (Русский)", "ar": "Arabic (العربية)", "de": "German (Deutsch)",
                  "fr": "French (Français)", "es": "Spanish (Español)"}
DEFAULT_CONFIG = Path(os.environ.get("PARSER_LANG_CONFIG", "checkpoints/lang_config.json"))
MAX_ADAPTER = 256 << 20


class PackTamperError(RuntimeError):
    """A pack file failed its SHA-256 check or could not be read safely."""


def _langs(enabled) -> list[str]:
    bad = set(enabled) - set(CORE_LANGS) - set(OPTIONAL_LANGS)
    if bad:
        raise ValueError(f"unknown language codes: {sorted(bad)}")
    return [*CORE_LANGS, *(c for c in OPTIONAL_LANGS if c in set(enabled))]


def load_config(path: Path = DEFAULT_CONFIG) -> dict:
    """{"enabled": [...], "pruned": bool}. A missing file means core languages only."""
    path = Path(path)
    if not path.exists():
        return {"enabled": list(CORE_LANGS), "pruned": False}
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(cfg, dict)
        or not isinstance(cfg.get("enabled"), list)
        or not isinstance(cfg.get("pruned", False), bool)
    ):
        raise ValueError("bad lang_config.json")
    return {"enabled": _langs(cfg["enabled"]), "pruned": cfg.get("pruned", False)}


def save_config(path: Path = DEFAULT_CONFIG, enabled: list[str] = (), pruned: bool = False) -> dict:
    cfg = {"enabled": _langs(enabled), "pruned": bool(pruned)}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return cfg


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(1 << 20)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


class PackManager:
    """Loads a language's adapter only when the language is enabled, and only after its SHA-256 matches."""

    def __init__(self, packs_dir: Path = Path("checkpoints/packs"), enabled=CORE_LANGS, core_sha256: str | None = None):
        self.packs_dir, self.enabled, self.core_sha256 = Path(packs_dir), set(_langs(enabled)), core_sha256
        self._cache: dict[str, dict[str, np.ndarray]] = {}

    def _meta(self, lang: str) -> dict:
        try:
            meta = json.loads((self.packs_dir / lang / "pack.json").read_text(encoding="utf-8"))
            assert isinstance(meta, dict) and isinstance(meta.get("sha256"), str)
            return meta
        except (OSError, ValueError, AssertionError):
            raise PackTamperError(f"{lang}: unreadable pack.json") from None

    def get_adapter(self, lang: str) -> dict[str, np.ndarray] | None:
        """fp32 adapter arrays, or None for core, disabled or missing packs. Raises PackTamperError on a bad hash."""
        if lang not in OPTIONAL_LANGS or lang not in self.enabled:
            return None
        if lang in self._cache:
            return self._cache[lang]
        npz = self.packs_dir / lang / "adapter.npz"
        if not npz.exists() or not (self.packs_dir / lang / "pack.json").exists():
            return None
        meta = self._meta(lang)
        if npz.stat().st_size > MAX_ADAPTER or _sha256(npz) != meta["sha256"]:
            raise PackTamperError(f"{lang}: adapter.npz does not match pack.json")
        if self.core_sha256 and meta.get("core_sha256") != self.core_sha256:
            raise PackTamperError(f"{lang}: pack core_sha256 missing or trained for another core")
        try:
            with np.load(npz, allow_pickle=False) as z:
                self._cache[lang] = {k: z[k].astype(np.float32) for k in z.files}
        except (OSError, ValueError) as e:
            raise PackTamperError(f"{lang}: bad adapter.npz ({type(e).__name__})") from None
        return self._cache[lang]

    def list_installed(self) -> list[dict]:
        """One row per pack on disk, with verification metadata. Hashes each file; loads none."""
        rows = []
        for lang, name in OPTIONAL_LANGS.items():
            npz = self.packs_dir / lang / "adapter.npz"
            if not npz.exists():
                continue
            try:
                meta = self._meta(lang)
                core_ok = (not self.core_sha256) or (meta.get("core_sha256") == self.core_sha256)
                verified = (_sha256(npz) == meta["sha256"]) and core_ok
            except PackTamperError:
                meta, verified, core_ok = {}, False, False
            rows.append({**meta, "lang": lang, "name": name, "size_kb": round(npz.stat().st_size / 1024, 1),
                         "enabled": lang in self.enabled, "verified": verified, "core_sha_match": core_ok})
        return rows
