"""Cross-platform reproducibility, Python 3.12+ alignment, and README clarity tests."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import os
import re
import shutil
import subprocess
import tarfile
import tokenize
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
EXPECTED_MODEL_SHA256 = "335ed1421b14289b3de76d5d810ebbdb8de5887afcfb1d9eedd01acebee2b854"


def _load_download_models_module():
    path = ROOT / "scripts" / "download_models.py"
    spec = importlib.util.spec_from_file_location("download_models", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_tar_gz(dest: Path, entries: list[tuple[tarfile.TarInfo, bytes | None]]) -> Path:
    with tarfile.open(dest, "w:gz") as tf:
        for info, payload in entries:
            if payload is None:
                tf.addfile(info)
            else:
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))
    return dest


def test_makefile_cross_platform_python_and_no_posix_traps():
    text = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert "ifeq ($(OS),Windows_NT)" in text
    assert "PYTHON ?= .venv/Scripts/python.exe" in text
    assert "PYTHON ?= .venv/bin/python" in text
    assert f"MODEL_SHA256 := {EXPECTED_MODEL_SHA256}" in text
    assert "scripts/download_models.py" in text

    for forbidden in ("mkdir -p", "mktemp", "trap ", "curl ", "tar -xzf", "python3 "):
        assert forbidden not in text, f"POSIX-only fragment found in Makefile: {forbidden!r}"

    if shutil.which("make"):
        for target in ("demo", "test", "export-regressions", "download-models"):
            posix = subprocess.run(
                ["make", "-n", target],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            assert posix.returncode == 0, f"make -n {target} failed: {posix.stderr}"
            assert ".venv/bin/python" in posix.stdout

            win = subprocess.run(
                ["make", "-n", "OS=Windows_NT", target],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            assert win.returncode == 0, f"make -n OS=Windows_NT {target} failed: {win.stderr}"
            assert ".venv/Scripts/python.exe" in win.stdout


def test_launchers_enforce_python_312_to_314_and_drop_311():
    launch_sh = ROOT / "launch.sh"
    launch_bat = ROOT / "launch.bat"

    sh_text = launch_sh.read_text(encoding="utf-8")
    assert "3.11" not in sh_text
    assert "python3.12" in sh_text
    assert "python3.13" in sh_text
    assert "(3, 12) <= sys.version_info[:2] < (3, 15)" in sh_text
    assert os.access(launch_sh, os.X_OK), "launch.sh must remain executable"

    bash_check = subprocess.run(["bash", "-n", str(launch_sh)], capture_output=True, text=True, check=False)
    assert bash_check.returncode == 0, f"bash -n launch.sh failed: {bash_check.stderr}"

    bat_bytes = launch_bat.read_bytes()
    assert b"\r\n" in bat_bytes, "launch.bat must use CRLF line endings"
    assert b"\n" not in bat_bytes.replace(b"\r\n", b""), "launch.bat contains bare LF line endings"

    bat_text = bat_bytes.decode("ascii")
    assert "3.11" not in bat_text
    assert "py -3.12" in bat_text
    assert "py -3.13" in bat_text
    assert "(3, 12) <= sys.version_info[:2] < (3, 15)" in bat_text
    assert "usebackq" in bat_text


def test_readme_python_prereqs_crisp_opening_and_tcb_table():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    lines = readme.splitlines()
    opening = "\n".join(lines[:30])

    for field in ("**Challenge:**", "**Team:**", "**Members:**", "**Demo / Presentation:**", "**License:**"):
        assert field in opening, f"Missing metadata field in README opening: {field}"
    assert "make demo" in opening
    assert "python demo.py --compare --no-color" in opening
    assert "submission-v1" not in readme

    prereq_match = re.search(r"### Prerequisites\s+(.*?)(?=\n### |\n## )", readme, flags=re.S)
    assert prereq_match is not None
    prereq = prereq_match.group(1)
    assert "Python 3.12 or 3.13" in prereq
    assert "numpy==2.5.5" in prereq
    assert "python:3.12-slim" in prereq
    assert "Python 3.11 or 3.12" not in readme

    tcb_match = re.search(
        r"#### Trusted Computing Base \(TCB\) Breakdown\s+\|.*?\n\|.*?\n((?:\|.*?\n)+)",
        readme,
    )
    assert tcb_match is not None, "TCB Breakdown table missing from README.md"
    tcb_rows = [row for row in tcb_match.group(1).strip().splitlines() if row.startswith("|")]
    assert len(tcb_rows) == 3, f"Expected 3 TCB rows, found {len(tcb_rows)}"


def test_download_models_sha256_config_and_style():
    mod = _load_download_models_module()
    cfg = mod._read_makefile_vars()
    assert cfg["MODEL_SHA256"] == EXPECTED_MODEL_SHA256
    assert cfg["MODEL_REPO"] == "OrenChakon/ch4-hagever"
    assert cfg["MODEL_TAG"] == "v1.0-models"

    args = mod._parse_args(["--repo", "org/repo", "--tag", "v2-test"])
    assert args.repo == "org/repo"
    assert args.tag == "v2-test"

    src = (ROOT / "scripts" / "download_models.py").read_text(encoding="utf-8")
    for lineno, line in enumerate(src.splitlines(), start=1):
        assert len(line) <= 120, f"scripts/download_models.py:{lineno} exceeds 120 chars ({len(line)})"
        assert "# noqa" not in line, f"scripts/download_models.py:{lineno} contains '# noqa'"
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type == tokenize.OP and tok.string == ";":
            raise AssertionError(f"scripts/download_models.py:{tok.start[0]} contains semicolon operator")


def test_download_models_safe_extract_rejects_null_byte_name(tmp_path: Path):
    mod = _load_download_models_module()
    tar_path = tmp_path / "null.tar.gz"
    target = tmp_path / "out"
    target.mkdir()

    # PAX headers can carry embedded NUL bytes that ustar truncates on read.
    info = tarfile.TarInfo(name="checkpoints/bad\x00name.txt")
    info.pax_headers = {"path": "checkpoints/bad\x00name.txt"}
    with tarfile.open(tar_path, "w:gz", format=tarfile.PAX_FORMAT) as tf:
        payload = b"boom"
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))

    with pytest.raises(ValueError, match="Null byte"):
        mod._safe_extract(tar_path, target)


@pytest.mark.parametrize(
    "bad_name,kind",
    [
        ("../escape.txt", "file"),
        ("checkpoints/../../escape.txt", "file"),
        ("/etc/passwd", "file"),
        ("..\\windows_escape.txt", "file"),
        ("C:\\windows\\system32\\evil.dll", "file"),
        ("checkpoints/link", "symlink"),
        ("checkpoints/hardlink", "hardlink"),
        ("checkpoints/pipe", "fifo"),
    ],
)
def test_download_models_safe_extract_rejects_unsafe_members(tmp_path: Path, bad_name: str, kind: str):
    mod = _load_download_models_module()
    tar_path = tmp_path / "bad.tar.gz"
    target = tmp_path / "out"
    target.mkdir()

    info = tarfile.TarInfo(name=bad_name)
    payload: bytes | None = b"boom"
    if kind == "symlink":
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        payload = None
    elif kind == "hardlink":
        info.type = tarfile.LNKTYPE
        info.linkname = "checkpoints/core/core.int8.onnx"
        payload = None
    elif kind == "fifo":
        info.type = tarfile.FIFOTYPE
        payload = None

    _build_tar_gz(tar_path, [(info, payload)])
    with pytest.raises(ValueError):
        mod._safe_extract(tar_path, target)


def test_download_models_safe_extract_and_sha_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    mod = _load_download_models_module()
    tar_path = tmp_path / "good.tar.gz"
    target = tmp_path / "out"
    target.mkdir()

    info = tarfile.TarInfo(name="checkpoints/core/meta.json")
    _build_tar_gz(tar_path, [(info, b'{"ok": true}')])

    mod._safe_extract(tar_path, target)
    assert (target / "checkpoints" / "core" / "meta.json").read_text(encoding="utf-8") == '{"ok": true}'

    wrong_sha = "0" * 64
    real_sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
    assert real_sha != wrong_sha

    def fake_public(repo: str, tag: str, asset: str, dest: Path) -> bool:
        dest.write_bytes(tar_path.read_bytes())
        return True

    monkeypatch.setattr(mod, "_download_public", fake_public)
    dest_dir = tmp_path / "fresh"
    dest_dir.mkdir()
    rc = mod.main(["--dest", str(dest_dir), "--sha256", wrong_sha])
    err = capsys.readouterr().err
    assert rc == 1
    assert "SHA-256 mismatch" in err
    assert not (dest_dir / "checkpoints").exists()
