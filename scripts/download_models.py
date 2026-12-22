#!/usr/bin/env python3
"""Download, SHA-256 verify, and extract the ONNX model bundle into checkpoints/.

Reads MODEL_REPO, MODEL_TAG, MODEL_ASSET, and MODEL_SHA256 from Makefile so
the launcher and `make download-models` stay in lockstep.

Works for both public releases (unauthenticated HTTPS) and private collaborator
repositories (via `gh`, `GH_TOKEN`/`GITHUB_TOKEN`, or cached HTTPS `git credential`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
MAKEFILE = ROOT / "Makefile"


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip GitHub auth headers when redirecting to signed storage URLs."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None:
            old_host = urllib.parse.urlparse(req.full_url).hostname
            new_host = urllib.parse.urlparse(newurl).hostname
            if old_host != new_host:
                for h in ("Authorization", "Accept"):
                    new_req.remove_header(h)
        return new_req


_OPENER = urllib.request.build_opener(_SafeRedirectHandler)


def _read_makefile_vars() -> dict[str, str]:
    out = {
        "MODEL_REPO": "agentic-ai-security-biu-2026/ch4-hagever",
        "MODEL_TAG": "v1.0-models",
        "MODEL_ASSET": "policy-compiler-models-int8.tar.gz",
        "MODEL_SHA256": "",
    }
    if MAKEFILE.is_file():
        for line in MAKEFILE.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^(MODEL_(?:REPO|TAG|ASSET|SHA256))\s*(?:\?=|:=|=)\s*(\S+)", line.strip())
            if m:
                out[m.group(1)] = m.group(2)
    for k in list(out):
        if os.environ.get(k):
            out[k] = os.environ[k].strip()
    return out


def _discover_github_token() -> tuple[str | None, str]:
    for var in ("GH_TOKEN", "GITHUB_TOKEN"):
        val = os.environ.get(var, "").strip()
        if val:
            return val, var

    if shutil.which("gh"):
        try:
            p = subprocess.run(["gh", "auth", "token"], text=True, capture_output=True, timeout=10)
            if p.returncode == 0 and p.stdout.strip():
                return p.stdout.strip(), "gh auth"
        except (OSError, subprocess.TimeoutExpired):
            pass

    if shutil.which("git"):
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
        try:
            p = subprocess.run(
                ["git", "credential", "fill"],
                input="protocol=https\nhost=github.com\n\n",
                text=True,
                capture_output=True,
                env=env,
                timeout=10,
            )
            if p.returncode == 0:
                for line in p.stdout.splitlines():
                    if line.startswith("password=") and line.split("=", 1)[1].strip():
                        return line.split("=", 1)[1].strip(), "git credential"
        except (OSError, subprocess.TimeoutExpired):
            pass

    return None, "none"


def _stream_to_file(req: urllib.request.Request, dest: Path, label: str) -> None:
    with _OPENER.open(req, timeout=60) as resp, dest.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        last_pct = -10
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total > 0:
                pct = int(done * 100 / total)
                if pct >= last_pct + 10:
                    done_mib = done / (1024 * 1024)
                    total_mib = total / (1024 * 1024)
                    print(f"[setup] {label}: {pct}% ({done_mib:.1f}/{total_mib:.1f} MiB)", flush=True)
                    last_pct = pct


def _download_public(repo: str, tag: str, asset: str, dest: Path) -> bool:
    url = f"https://github.com/{repo}/releases/download/{tag}/{asset}"
    req = urllib.request.Request(url, headers={"User-Agent": "policy-compiler-launcher"})
    try:
        _stream_to_file(req, dest, f"Downloading {asset}")
        return True
    except urllib.error.HTTPError as e:
        if e.code in (401, 403, 404):
            return False
        raise


def _download_via_gh(repo: str, tag: str, asset: str, dest: Path) -> bool:
    if not shutil.which("gh"):
        return False
    try:
        p = subprocess.run(
            ["gh", "release", "download", tag, "-R", repo, "-p", asset, "-O", str(dest), "--clobber"],
            capture_output=True,
            text=True,
            timeout=600,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return p.returncode == 0 and dest.is_file() and dest.stat().st_size > 0


def _download_via_api(repo: str, tag: str, asset: str, token: str, dest: Path) -> bool:
    rel_url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
    req = urllib.request.Request(
        rel_url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "User-Agent": "policy-compiler-launcher",
        },
    )
    with _OPENER.open(req, timeout=30) as resp:
        rel = json.loads(resp.read().decode("utf-8"))
    hit = next((a for a in rel.get("assets", []) if a.get("name") == asset), None)
    if not hit or not hit.get("url"):
        return False
    asset_req = urllib.request.Request(
        hit["url"],
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/octet-stream",
            "User-Agent": "policy-compiler-launcher",
        },
    )
    _stream_to_file(asset_req, dest, f"Downloading {asset} (authenticated)")
    return True


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_extract(tar_path: Path, target_dir: Path) -> None:
    target_resolved = target_dir.resolve()
    with tarfile.open(tar_path, "r:gz") as tf:
        members = tf.getmembers()
        for m in members:
            raw_name = m.name
            if "\x00" in raw_name:
                raise ValueError(f"Null byte in archive member path: {raw_name!r}")
            if "\\" in raw_name:
                raise ValueError(f"Backslash path separator not allowed in archive: {raw_name}")
            if re.match(r"^[A-Za-z]:", raw_name):
                raise ValueError(f"Drive-prefixed path not allowed in archive: {raw_name}")
            posix_path = PurePosixPath(raw_name)
            if posix_path.is_absolute():
                raise ValueError(f"Absolute path not allowed in archive: {raw_name}")
            if ".." in posix_path.parts:
                raise ValueError(f"Parent directory traversal not allowed in archive: {raw_name}")
            dest = (target_resolved / Path(*posix_path.parts)).resolve()
            if not dest.is_relative_to(target_resolved):
                raise ValueError(f"Unsafe path in archive: {raw_name}")
            if m.issym() or m.islnk():
                raise ValueError(f"Refusing link entry in model archive: {raw_name}")
            if not (m.isfile() or m.isdir()):
                raise ValueError(f"Refusing special archive entry: {raw_name}")
        if sys.version_info >= (3, 12):
            tf.extractall(target_resolved, members=members, filter="data")
        else:
            tf.extractall(target_resolved, members=members)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download, SHA-256 verify, and safely extract the ONNX model bundle."
    )
    parser.add_argument("--repo", default="", help="GitHub repository (owner/name), overrides MODEL_REPO.")
    parser.add_argument("--tag", default="", help="Release tag, overrides MODEL_TAG.")
    parser.add_argument("--asset", default="", help="Release archive filename, overrides MODEL_ASSET.")
    parser.add_argument("--sha256", default="", help="Expected SHA-256 hex digest, overrides MODEL_SHA256.")
    parser.add_argument("--dest", default="", help="Extraction root directory, overrides MODEL_DEST_DIR.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    dest_root = Path(args.dest or os.environ.get("MODEL_DEST_DIR") or str(ROOT)).resolve()
    core = dest_root / "checkpoints" / "core" / "core.int8.onnx"
    legacy = dest_root / "checkpoints" / "best" / "model.int8.onnx"
    if core.is_file() or legacy.is_file():
        return 0

    if os.environ.get("SKIP_MODEL_DOWNLOAD") == "1" or os.environ.get("OFFLINE") == "1":
        return 0

    cfg = _read_makefile_vars()
    repo = args.repo.strip() or cfg["MODEL_REPO"]
    tag = args.tag.strip() or cfg["MODEL_TAG"]
    asset = args.asset.strip() or cfg["MODEL_ASSET"]
    want_sha = (args.sha256.strip() or cfg["MODEL_SHA256"]).lower()
    if not want_sha or not re.fullmatch(r"[0-9a-f]{64}", want_sha):
        print("[warn] MODEL_SHA256 missing or invalid; skipping automatic model download.", file=sys.stderr)
        return 1

    print(f"[setup] ONNX model not found locally - downloading {asset} from {repo}@{tag}...", flush=True)
    with tempfile.TemporaryDirectory(prefix="policy-models-") as tmpdir:
        tar_path = Path(tmpdir) / asset
        downloaded = False
        method = ""
        last_error: Exception | None = None

        try:
            if _download_public(repo, tag, asset, tar_path):
                downloaded = True
                method = "public HTTPS"
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
            tar_path.unlink(missing_ok=True)

        if not downloaded:
            token, tok_src = _discover_github_token()
            if token:
                try:
                    if _download_via_api(repo, tag, asset, token, tar_path):
                        downloaded = True
                        method = f"GitHub API ({tok_src})"
                except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, ValueError) as exc:
                    last_error = exc
                    tar_path.unlink(missing_ok=True)

        if not downloaded:
            tar_path.unlink(missing_ok=True)
            if _download_via_gh(repo, tag, asset, tar_path):
                downloaded = True
                method = "gh CLI"

        if not downloaded:
            if last_error is not None:
                print(
                    f"[warn] Model download failed ({type(last_error).__name__}: {last_error}).",
                    file=sys.stderr,
                )
            print(
                f"[warn] Could not download {asset} from {repo}@{tag} "
                "(check network access, release tag, or GitHub auth if the repo is private).\n"
                "[warn] If auth is required, run 'gh auth login' or set GITHUB_TOKEN, then re-run.",
                file=sys.stderr,
            )
            return 1

        got_sha = _sha256(tar_path)
        if got_sha != want_sha:
            print(f"[warn] SHA-256 mismatch for {asset}: got {got_sha}, expected {want_sha}.", file=sys.stderr)
            return 1

        _safe_extract(tar_path, dest_root)
        print(f"[setup] Verified SHA-256 ({got_sha[:16]}...) via {method} and installed checkpoints/.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
