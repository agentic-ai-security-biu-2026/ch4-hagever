"""Regression tests for independent model pins & safe unpacking,
#11 (OpenShell conditional separation, YAML 1.1 floats, filesystem.read), and #9 (route label).
"""
from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

yaml = pytest.importorskip("yaml")

from enforcer.detectors import Detector
from enforcer.engine import evaluate
from enforcer.types import SessionState, ToolCall
from parser import export_openshell as eo
from parser import infer
from parser import lang_packs
from parser import model_pins
from parser.schema import ActionRule, Budget, ParseResult, Reject

ROOT = Path(__file__).resolve().parent.parent
CORE_SRC = ROOT / "checkpoints" / "core"
PACKS_SRC = ROOT / "checkpoints" / "packs"
DET = Detector(use_ner=False)
IN_WINDOW = datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc)
OUT_OF_WINDOW = datetime(2026, 12, 21, 21, 0, tzinfo=timezone.utc)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _flip_one_byte(path: Path) -> None:
    buf = bytearray(path.read_bytes())
    buf[len(buf) // 2] ^= 0x01
    path.write_bytes(buf)


def _copy_checkpoints(tmp_path: Path) -> tuple[Path, Path]:
    core_dst = tmp_path / "core"
    packs_dst = tmp_path / "packs"
    shutil.copytree(CORE_SRC, core_dst)
    shutil.copytree(PACKS_SRC, packs_dst)
    return core_dst, packs_dst


# --- Finding #12: Independent Model & Adapter Pinning + Safe Unpacking ---

def test_model_pins_match_shipped_checkpoints():
    assert _sha256(CORE_SRC / "core.int8.onnx") == model_pins.PINNED_CORE_SHA256
    assert _sha256(CORE_SRC / "tokenizer.json") == model_pins.PINNED_TOKENIZER_SHA256
    for lang, want in model_pins.PINNED_PACK_SHA256.items():
        assert _sha256(PACKS_SRC / lang / "adapter.npz") == want, lang


@pytest.mark.skipif(not (CORE_SRC / "core.int8.onnx").is_file(), reason="shipped checkpoints not present")
def test_tampered_core_with_rewritten_meta_and_pack_json_rejected(tmp_path: Path, monkeypatch):
    core_dst, packs_dst = _copy_checkpoints(tmp_path)
    _flip_one_byte(core_dst / "core.int8.onnx")
    new_core_sha = _sha256(core_dst / "core.int8.onnx")

    meta_path = core_dst / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["core_sha256"] = new_core_sha
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    for pack_json in packs_dst.glob("*/pack.json"):
        pm = json.loads(pack_json.read_text(encoding="utf-8"))
        pm["core_sha256"] = new_core_sha
        pack_json.write_text(json.dumps(pm), encoding="utf-8")

    monkeypatch.delenv("PARSER_MODEL", raising=False)
    monkeypatch.setenv("PARSER_CORE", str(core_dst))
    monkeypatch.setenv("PARSER_PACKS", str(packs_dst))
    monkeypatch.setenv("PARSER_ENABLED_LANGS", "en,he,ru,ar,de,fr,es")
    infer.reload()
    try:
        with pytest.raises(lang_packs.PackTamperError, match="independent pin"):
            infer._model()
        # Direct PackManager against PARSER_PACKS copy also rejects rewritten core_sha256.
        pm_obj = lang_packs.PackManager(packs_dst, enabled=["ru"], core_sha256=model_pins.PINNED_CORE_SHA256)
        with pytest.raises(lang_packs.PackTamperError, match="core_sha256"):
            pm_obj.get_adapter("ru")
    finally:
        monkeypatch.undo()
        infer.reload()


@pytest.mark.skipif(not (CORE_SRC / "tokenizer.json").is_file(), reason="shipped checkpoints not present")
def test_tampered_tokenizer_with_rewritten_meta_rejected(tmp_path: Path, monkeypatch):
    core_dst, packs_dst = _copy_checkpoints(tmp_path)
    _flip_one_byte(core_dst / "tokenizer.json")
    meta_path = core_dst / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["tokenizer_sha256"] = _sha256(core_dst / "tokenizer.json")
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    monkeypatch.delenv("PARSER_MODEL", raising=False)
    monkeypatch.setenv("PARSER_CORE", str(core_dst))
    monkeypatch.setenv("PARSER_PACKS", str(packs_dst))
    infer.reload()
    try:
        with pytest.raises(lang_packs.PackTamperError, match="tokenizer.json.*independent pin"):
            infer._model()
    finally:
        monkeypatch.undo()
        infer.reload()


@pytest.mark.skipif(not (PACKS_SRC / "ru" / "adapter.npz").is_file(), reason="shipped packs not present")
def test_tampered_adapter_with_rewritten_pack_json_rejected(tmp_path: Path, monkeypatch):
    core_dst, packs_dst = _copy_checkpoints(tmp_path)
    ru_npz = packs_dst / "ru" / "adapter.npz"
    _flip_one_byte(ru_npz)
    new_sha = _sha256(ru_npz)
    ru_meta_path = packs_dst / "ru" / "pack.json"
    ru_meta = json.loads(ru_meta_path.read_text(encoding="utf-8"))
    ru_meta["sha256"] = new_sha
    ru_meta["adapter_sha256"] = new_sha
    ru_meta_path.write_text(json.dumps(ru_meta), encoding="utf-8")

    monkeypatch.delenv("PARSER_MODEL", raising=False)
    monkeypatch.setenv("PARSER_CORE", str(core_dst))
    monkeypatch.setenv("PARSER_PACKS", str(packs_dst))
    monkeypatch.setenv("PARSER_ENABLED_LANGS", "en,he,ru")
    infer.reload()
    try:
        pm_obj, _ = infer._packs()
        with pytest.raises(lang_packs.PackTamperError, match="independent pin"):
            pm_obj.get_adapter("ru")
        rows = {r["lang"]: r for r in pm_obj.list_installed()}
        assert rows["ru"]["verified"] is False
        assert rows["ru"]["pin_match"] is False
        assert rows["ar"]["verified"] is True
        assert rows["ar"]["pin_match"] is True
    finally:
        monkeypatch.undo()
        infer.reload()


def test_corrupt_non_zip_adapter_with_rewritten_hash_raises_pack_tamper_error(tmp_path: Path):
    ru_dir = tmp_path / "ru"
    ru_dir.mkdir()
    npz = ru_dir / "adapter.npz"
    npz.write_bytes(b"definitely not a zip file" * 10)
    sha = _sha256(npz)
    (ru_dir / "pack.json").write_text(json.dumps({"sha256": sha}), encoding="utf-8")

    pm = lang_packs.PackManager(tmp_path, enabled=["ru"], verify_pins=False)
    with pytest.raises(lang_packs.PackTamperError):
        pm.get_adapter("ru")

    # Also test valid .npy bytes renamed to .npz (would return ndarray without .files).
    np.save(ru_dir / "raw.npy", np.zeros((2, 2), np.float32))
    (ru_dir / "raw.npy").replace(npz)
    (ru_dir / "pack.json").write_text(json.dumps({"sha256": _sha256(npz)}), encoding="utf-8")
    pm2 = lang_packs.PackManager(tmp_path, enabled=["ru"], verify_pins=False)
    with pytest.raises(lang_packs.PackTamperError):
        pm2.get_adapter("ru")


def test_corrupt_zip_crc_and_missing_keys_and_non_finite_rejected(tmp_path: Path):
    # Corrupt deflate payload inside a valid zip header -> BadZipFile/zlib.error wrapped as PackTamperError.
    ru_dir = tmp_path / "ru"
    ru_dir.mkdir()
    npz = ru_dir / "adapter.npz"
    with zipfile.ZipFile(npz, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("lora_A.npy", b"corrupt npy payload")
    (ru_dir / "pack.json").write_text(json.dumps({"sha256": _sha256(npz)}), encoding="utf-8")
    pm = lang_packs.PackManager(tmp_path, enabled=["ru"], verify_pins=False)
    with pytest.raises(lang_packs.PackTamperError):
        pm.get_adapter("ru")

    # Empty zip archive -> PackTamperError.
    de_dir = tmp_path / "de"
    de_dir.mkdir()
    de_npz = de_dir / "adapter.npz"
    with zipfile.ZipFile(de_npz, "w", compression=zipfile.ZIP_DEFLATED):
        pass
    (de_dir / "pack.json").write_text(json.dumps({"sha256": _sha256(de_npz)}), encoding="utf-8")
    pm_empty = lang_packs.PackManager(tmp_path, enabled=["de"], verify_pins=False)
    with pytest.raises(lang_packs.PackTamperError, match="empty"):
        pm_empty.get_adapter("de")

    # Non-finite values (NaN / Inf) inside adapter tensor -> PackTamperError.
    fr_dir = tmp_path / "fr"
    fr_dir.mkdir()
    fr_npz = fr_dir / "adapter.npz"
    np.savez(
        fr_npz,
        lora_A=np.array([np.nan], np.float32),
        lora_B=np.zeros((1,), np.float32),
        heads_delta=np.zeros((1,), np.float32),
        bio_delta=np.zeros((1,), np.float32),
    )
    (fr_dir / "pack.json").write_text(json.dumps({"sha256": _sha256(fr_npz)}), encoding="utf-8")
    pm_nan = lang_packs.PackManager(tmp_path, enabled=["fr"], verify_pins=False)
    with pytest.raises(lang_packs.PackTamperError, match="non-finite"):
        pm_nan.get_adapter("fr")

    # Float64 value that overflows float32 -> inf -> PackTamperError.
    ar_dir = tmp_path / "ar"
    ar_dir.mkdir()
    ar_npz = ar_dir / "adapter.npz"
    np.savez(ar_npz, lora_A=np.array([1e300], np.float64))
    (ar_dir / "pack.json").write_text(json.dumps({"sha256": _sha256(ar_npz)}), encoding="utf-8")
    pm_ovf = lang_packs.PackManager(tmp_path, enabled=["ar"], verify_pins=False)
    with pytest.raises(lang_packs.PackTamperError, match="non-finite"):
        pm_ovf.get_adapter("ar")


def test_direct_pack_manager_and_monkeypatched_model_dir_enforce_pins(tmp_path: Path, monkeypatch):
    core_dst, packs_dst = _copy_checkpoints(tmp_path)
    ru_npz = packs_dst / "ru" / "adapter.npz"
    _flip_one_byte(ru_npz)
    ru_meta_path = packs_dst / "ru" / "pack.json"
    ru_meta = json.loads(ru_meta_path.read_text(encoding="utf-8"))
    ru_meta["sha256"] = _sha256(ru_npz)
    ru_meta_path.write_text(json.dumps(ru_meta), encoding="utf-8")

    # Direct PackManager(tmp_copy) with no env var and no verify_pins arg MUST enforce pin.
    monkeypatch.delenv("PARSER_PACKS", raising=False)
    monkeypatch.delenv("PARSER_ALLOW_UNPINNED_MODELS", raising=False)
    pm_direct = lang_packs.PackManager(packs_dst, enabled=["ru"])
    with pytest.raises(lang_packs.PackTamperError, match="independent pin"):
        pm_direct.get_adapter("ru")

    # Monkeypatching infer.MODEL_DIR to a tampered core copy MUST also enforce pin.
    _flip_one_byte(core_dst / "core.int8.onnx")
    meta_path = core_dst / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["core_sha256"] = _sha256(core_dst / "core.int8.onnx")
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.delenv("PARSER_MODEL", raising=False)
    monkeypatch.delenv("PARSER_CORE", raising=False)
    monkeypatch.setattr(infer, "MODEL_DIR", str(core_dst))
    infer.reload()
    try:
        with pytest.raises(lang_packs.PackTamperError, match="independent pin"):
            infer._model()
    finally:
        monkeypatch.undo()
        infer.reload()


def test_infer_adapter_enforces_exact_4_keys_shapes_and_finiteness(monkeypatch):
    class _Input:
        def __init__(self, name: str, shape: tuple[int, ...]):
            self.name = name
            self.shape = shape

    class _Sess:
        def get_inputs(self):
            return [
                _Input("lora_A", (2, 2)),
                _Input("lora_B", (2, 2)),
                _Input("heads_delta", (2,)),
                _Input("bio_delta", (2,)),
            ]

    class _FakePM:
        def __init__(self, arrays):
            self._arrays = arrays

        def get_adapter(self, lang):
            return self._arrays

    good = {
        "lora_A": np.zeros((2, 2), np.float32),
        "lora_B": np.zeros((2, 2), np.float32),
        "heads_delta": np.zeros((2,), np.float32),
        "bio_delta": np.zeros((2,), np.float32),
    }
    monkeypatch.setattr(infer, "route_adapter", lambda text, enabled: "ru")

    # Missing key
    monkeypatch.setattr(infer, "_packs", lambda: (_FakePM({"lora_A": good["lora_A"]}), frozenset({"ru"})))
    with pytest.raises(lang_packs.PackTamperError, match="keys or shapes"):
        infer._adapter("test", _Sess())

    # Extra unexpected key
    extra = {**good, "unexpected": np.zeros((1,), np.float32)}
    monkeypatch.setattr(infer, "_packs", lambda: (_FakePM(extra), frozenset({"ru"})))
    with pytest.raises(lang_packs.PackTamperError, match="keys or shapes"):
        infer._adapter("test", _Sess())

    # Non-finite tensor
    bad_nan = {**good, "lora_A": np.array([[np.nan, 0.0], [0.0, 0.0]], np.float32)}
    monkeypatch.setattr(infer, "_packs", lambda: (_FakePM(bad_nan), frozenset({"ru"})))
    with pytest.raises(lang_packs.PackTamperError, match="non-finite"):
        infer._adapter("test", _Sess())


def test_pack_meta_non_dict_rejected_without_assert(tmp_path: Path):
    ru_dir = tmp_path / "ru"
    ru_dir.mkdir()
    npz = ru_dir / "adapter.npz"
    np.savez(npz, lora_A=np.zeros((1,), np.float32))
    (ru_dir / "pack.json").write_text("[]", encoding="utf-8")
    pm = lang_packs.PackManager(tmp_path, enabled=["ru"], verify_pins=False)
    with pytest.raises(lang_packs.PackTamperError, match="unreadable pack.json"):
        pm.get_adapter("ru")


# --- Finding #11: OpenShell Conditional Separation, YAML 1.1 Floats, filesystem.read ---

def test_openshell_conditional_only_host_and_path_leave_unconditional_empty():
    rules = [
        ActionRule(
            id="L-1", nl="api during work hours", lang="en", tool="http_get",
            host_allowlist=["api.example.com"], require="time_window", allowed_hours=("09:00", "17:00"),
        ),
        ActionRule(
            id="L-2", nl="write with approval", lang="en", tool="write_file",
            path_prefixes=["/workspace/out"], require="human_approval",
        ),
    ]
    sb = yaml.safe_load(eo.to_openshell_yaml(rules))["sandbox"]
    assert sb["egress"]["allow_hosts"] == []
    assert sb["egress"]["conditional_allow_hosts"] == ["api.example.com"]
    assert sb["egress"]["conditional_constraints"][0]["law_id"] == "L-1"

    assert sb["filesystem"]["write"]["allow_prefixes"] == []
    assert sb["filesystem"]["write"]["conditional_allow_prefixes"] == ["/workspace/out"]
    assert sb["filesystem"]["write"]["conditional_constraints"][0]["law_id"] == "L-2"

    ungranted = SessionState(session_id="s1")
    d_host = evaluate(
        ToolCall(tool="http_get", args={"url": "https://api.example.com/v1"}, session_id="s1"),
        rules, ungranted, DET, OUT_OF_WINDOW,
    )
    assert d_host.outcome == "deny"
    d_path = evaluate(
        ToolCall(tool="write_file", args={"path": "/workspace/out/a.txt"}, session_id="s1"),
        rules, ungranted, DET, OUT_OF_WINDOW,
    )
    assert d_path.outcome == "deny"


def test_openshell_mixed_uncond_and_cond_host_sound_on_both_sessions():
    rules = [
        ActionRule(id="L-1", nl="uncond a", lang="en", tool="http_get", host_allowlist=["a.example"]),
        ActionRule(
            id="L-2", nl="cond a hours", lang="en", tool="http_get",
            host_allowlist=["a.example"], require="time_window", allowed_hours=("08:00", "18:00"),
        ),
    ]
    sb = yaml.safe_load(eo.to_openshell_yaml(rules))["sandbox"]
    assert sb["egress"]["allow_hosts"] == []
    assert sb["egress"]["conditional_allow_hosts"] == ["a.example"]

    call = ToolCall(tool="http_get", args={"url": "https://a.example/v1"}, session_id="s1")
    ungranted = SessionState(session_id="s1")
    granted = SessionState(session_id="s1", human_approval=True, approval_flag=True)
    assert evaluate(call, rules, ungranted, DET, OUT_OF_WINDOW).outcome == "deny"
    assert evaluate(call, rules, granted, DET, IN_WINDOW).outcome == "allow"


@pytest.mark.parametrize("val", [1e16, -1e16, 1e-5, -1e-5, 1e-7, 1e20, 0.5, 10000.0])
def test_openshell_yaml_float_roundtrip_is_exact_float(val: float):
    rule = ActionRule(
        id="L-1", nl="budget", lang="en", tool="wire_transfer",
        budget=Budget(max_amount=abs(val), currency="USD", window="day"),
    )
    yml = eo.to_openshell_yaml([rule])
    loaded = yaml.safe_load(yml)["sandbox"]["tools"]["budgets"][0]["budget"]["max_amount"]
    assert type(loaded) is float and loaded == abs(val)

    # Direct formatter check including negative scientific notation.
    formatted = eo._scalar(val)
    direct = yaml.safe_load(f"v: {formatted}")["v"]
    assert type(direct) is float and direct == val


def test_openshell_filesystem_read_export_and_conditional_separation():
    rules = [
        ActionRule(id="L-R1", nl="read only from /workspace/in", lang="en",
                   tool="read_file", path_prefixes=["/workspace/in"]),
        ActionRule(id="L-W1", nl="write only to /workspace/out", lang="en",
                   tool="write_file", path_prefixes=["/workspace/out"]),
    ]
    sb = yaml.safe_load(eo.to_openshell_yaml(rules))["sandbox"]
    assert sb["filesystem"]["read"]["default"] == "deny"
    assert sb["filesystem"]["read"]["allow_prefixes"] == ["/workspace/in"]
    assert [e["law_id"] for e in sb["filesystem"]["read"]["rules"]] == ["L-R1"]
    assert sb["filesystem"]["write"]["allow_prefixes"] == ["/workspace/out"]
    assert [e["law_id"] for e in sb["filesystem"]["write"]["rules"]] == ["L-W1"]

    cond_read = [
        ActionRule(id="L-R2", nl="read with approval", lang="en", tool="read_file",
                   path_prefixes=["/data/private"], require="human_approval"),
    ]
    sb_c = yaml.safe_load(eo.to_openshell_yaml(cond_read))["sandbox"]
    assert "write" not in sb_c["filesystem"]
    assert sb_c["filesystem"]["read"]["allow_prefixes"] == []
    assert sb_c["filesystem"]["read"]["conditional_allow_prefixes"] == ["/data/private"]


# --- Finding #9: Accurate parse_hybrid reconciled rejection route label ---

def test_parse_hybrid_reconciled_rejection_route_label_accurate(monkeypatch):
    oos = ParseResult(
        rejected=Reject(reason="out_of_scope", nl="test"),
        readback="Rejected: sub-second duration is not supported.",
    )
    monkeypatch.setattr(infer, "_parse_traced", lambda text: infer._TracedParse(oos, "rule_based:reconciled"))
    res, route = infer.parse_hybrid("test law")
    assert res.rejected is not None and res.rejected.reason == "out_of_scope"
    assert "invalid host/port" not in route
    assert route == "hybrid → rule_based (out_of_scope)"

    bad_port = ParseResult(
        rejected=Reject(reason="out_of_scope", nl="test"),
        readback="Rejected: invalid port 99999.",
    )
    monkeypatch.setattr(infer, "_parse_traced", lambda text: infer._TracedParse(bad_port, "rule_based:reconciled"))
    _, route_port = infer.parse_hybrid("test law")
    assert route_port == "hybrid → rule_based (invalid host/port)"


def test_tampered_meta_json_rejected_by_independent_pin(tmp_path, monkeypatch):
    cp = tmp_path / "checkpoints"
    shutil.copytree(Path("checkpoints"), cp)
    mp = cp / "core" / "meta.json"
    meta = json.loads(mp.read_text(encoding="utf-8"))
    meta["max_len"] = 8
    mp.write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setenv("PARSER_CORE", str(cp / "core"))
    monkeypatch.setenv("PARSER_PACKS", str(cp / "packs"))
    monkeypatch.delenv("PARSER_ALLOW_UNPINNED_MODELS", raising=False)
    infer.reload()
    try:
        with pytest.raises(lang_packs.PackTamperError, match="meta.json"):
            infer._model()
    finally:
        infer.reload()
