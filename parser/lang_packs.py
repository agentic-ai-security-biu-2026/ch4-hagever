"""Language packs: which languages are on and verified lazy loading of their dynamic LoRA adapters.

Runtime needs only stdlib + numpy. No torch, no onnx, no transformers.
(Offline ONNX vocabulary pruning lives on the `training` branch.)
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
from pathlib import Path
import zipfile
import zlib

import numpy as np

from parser.model_pins import DEFAULT_PACKS_DIR, PINNED_PACK_SHA256

CORE_LANGS = ("en", "he")
OPTIONAL_LANGS = {"ru": "Russian (Русский)", "ar": "Arabic (العربية)", "de": "German (Deutsch)",
                  "fr": "French (Français)", "es": "Spanish (Español)"}
DEFAULT_CONFIG = Path(os.environ.get("PARSER_LANG_CONFIG", "checkpoints/lang_config.json"))
MAX_ADAPTER = 256 << 20


class PackTamperError(RuntimeError):
    """A pack file failed its SHA-256 check or could not be read safely."""


def _langs(enabled) -> list[str]:
    if not isinstance(enabled, (list, tuple, set, frozenset)):
        raise ValueError("enabled languages must be a list of strings")
    if any(not isinstance(item, str) for item in enabled):
        raise ValueError("language codes must be strings")
    enabled_set = set(enabled)
    bad = enabled_set - set(CORE_LANGS) - set(OPTIONAL_LANGS)
    if bad:
        raise ValueError(f"unknown language codes: {sorted(bad)}")
    return [*CORE_LANGS, *(c for c in OPTIONAL_LANGS if c in enabled_set)]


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


def _allow_unpinned() -> bool:
    return os.environ.get("PARSER_ALLOW_UNPINNED_MODELS", "").strip().lower() in ("1", "true", "yes", "on")


def _digest_ok(got: str | None, expected: str | None) -> bool:
    if not isinstance(got, str) or not isinstance(expected, str):
        return False
    exp = expected.strip()
    if not exp or not got.isascii() or not exp.isascii():
        return False
    return hmac.compare_digest(got, exp)


def _should_verify_pins(pinned_hashes: dict[str, str] | None, verify_pins: bool | None) -> bool:
    if verify_pins is not None:
        return verify_pins
    if pinned_hashes is not None:
        return True
    return not _allow_unpinned()


class PackManager:
    """Loads a language's adapter only when the language is enabled, and only after integrity checks pass."""

    def __init__(
        self,
        packs_dir: Path = Path(DEFAULT_PACKS_DIR),
        enabled=CORE_LANGS,
        core_sha256: str | None = None,
        *,
        pinned_hashes: dict[str, str] | None = None,
        verify_pins: bool | None = None,
    ):
        self.packs_dir, self.enabled, self.core_sha256 = Path(packs_dir), set(_langs(enabled)), core_sha256
        self._verify_pins = _should_verify_pins(pinned_hashes, verify_pins)
        self._pinned_hashes = dict(PINNED_PACK_SHA256 if pinned_hashes is None else pinned_hashes)
        self._cache: dict[str, dict[str, np.ndarray]] = {}

    def _meta(self, lang: str) -> dict:
        try:
            meta = json.loads((self.packs_dir / lang / "pack.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise PackTamperError(f"{lang}: unreadable pack.json") from None
        if not isinstance(meta, dict) or not isinstance(meta.get("sha256"), str):
            raise PackTamperError(f"{lang}: unreadable pack.json")
        return meta

    def _load_arrays(self, lang: str, npz: Path) -> dict[str, np.ndarray]:
        if not zipfile.is_zipfile(npz):
            raise PackTamperError(f"{lang}: bad adapter.npz (not a zip archive)")
        try:
            z = np.load(npz, allow_pickle=False)
            if not hasattr(z, "files"):
                raise PackTamperError(f"{lang}: bad adapter.npz (missing archive index)")
            try:
                keys = list(z.files)
                if not keys:
                    raise PackTamperError(f"{lang}: adapter.npz is empty")
                arrays: dict[str, np.ndarray] = {}
                for k in keys:
                    raw = z[k]
                    if not isinstance(raw, np.ndarray) or raw.dtype.kind not in ("f", "i", "u"):
                        raise PackTamperError(f"{lang}: adapter tensor {k!r} must be numeric")
                    with np.errstate(over="ignore"):
                        arr = raw.astype(np.float32)
                    if not np.isfinite(arr).all():
                        raise PackTamperError(f"{lang}: adapter tensor {k!r} contains non-finite values")
                    arrays[k] = arr
            finally:
                if hasattr(z, "close"):
                    z.close()
        except PackTamperError:
            raise
        except (OSError, ValueError, zipfile.BadZipFile, KeyError, EOFError, zlib.error) as e:
            raise PackTamperError(f"{lang}: bad adapter.npz ({type(e).__name__})") from None
        return arrays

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
        if npz.stat().st_size > MAX_ADAPTER:
            raise PackTamperError(f"{lang}: adapter.npz exceeds size limit")
        digest = _sha256(npz)
        if not _digest_ok(digest, meta["sha256"]):
            raise PackTamperError(f"{lang}: adapter.npz does not match pack.json")
        if self._verify_pins:
            pinned = self._pinned_hashes.get(lang)
            if not _digest_ok(digest, pinned):
                raise PackTamperError(f"{lang}: adapter.npz does not match independent pin")
        if self.core_sha256 and not _digest_ok(meta.get("core_sha256"), self.core_sha256):
            raise PackTamperError(f"{lang}: pack core_sha256 missing or trained for another core")
        self._cache[lang] = self._load_arrays(lang, npz)
        return self._cache[lang]

    def list_installed(self) -> list[dict]:
        """One row per pack on disk, with verification metadata. Hashes each file; loads none."""
        rows = []
        for lang, name in OPTIONAL_LANGS.items():
            npz = self.packs_dir / lang / "adapter.npz"
            if not npz.exists():
                continue
            size_bytes = npz.stat().st_size
            try:
                meta = self._meta(lang)
                if size_bytes > MAX_ADAPTER:
                    verified, core_ok, pin_ok = False, False, False
                else:
                    digest = _sha256(npz)
                    meta_ok = _digest_ok(digest, meta["sha256"])
                    core_ok = (not self.core_sha256) or _digest_ok(meta.get("core_sha256"), self.core_sha256)
                    pin_ok = (not self._verify_pins) or _digest_ok(digest, self._pinned_hashes.get(lang))
                    verified = meta_ok and core_ok and pin_ok
            except PackTamperError:
                meta, verified, core_ok, pin_ok = {}, False, False, False
            rows.append({**meta, "lang": lang, "name": name, "size_kb": round(size_bytes / 1024, 1),
                         "enabled": lang in self.enabled, "verified": verified, "core_sha_match": core_ok,
                         "pin_match": pin_ok})
        return rows
