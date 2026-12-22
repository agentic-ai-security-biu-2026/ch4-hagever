"""Run accepted Python source in a sandbox with hard limits enforced by the operating system.

The capability gate decides what code may name. This module bounds what the code can do and use, whatever the gate
missed. A backend is a container service behind a Unix socket (`ENFORCER_RUNNER_SOCKET`) or bubblewrap on this host.
Without a working backend there is no execution: code never runs unsandboxed and never goes to an upstream tool.
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import socketserver
import subprocess
import sys
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

from enforcer.codescan import MAX_SOURCE_BYTES

MEMORY_BYTES = 256 << 20
CPU_SECONDS = 2
WALL_SECONDS = 4.0
OUTPUT_BYTES = 64 << 10
TMPFS_BYTES = 8 << 20
MAX_PARALLEL = 2
QUEUE_SECONDS = 20.0
KILLED = 137  # shell convention for SIGKILL; bubblewrap reports a killed child the same way
_STREAM_BYTES = OUTPUT_BYTES // 2
_MAX_REPLY = 16 * OUTPUT_BYTES
_SLOTS = threading.BoundedSemaphore(MAX_PARALLEL)

# Runs inside the sandbox. It lowers its own limits for good before it reads the agent's source, and compiles text
# rather than bytes, so an encoding comment cannot make the source mean something the gate did not see.
_BOOTSTRAP = f"""
import os, resource, sys
for name, value in {{
    "AS": {MEMORY_BYTES}, "CPU": {CPU_SECONDS}, "FSIZE": {_STREAM_BYTES}, "NPROC": 0, "NOFILE": 32, "CORE": 0,
    "MSGQUEUE": 0,
}}.items():
    resource.setrlimit(getattr(resource, "RLIMIT_" + name), (value, value))
source = sys.stdin.buffer.read().decode()
try:
    exec(compile(source, "<agent>", "exec"), {{"__name__": "__main__"}})
except MemoryError:
    os._exit({KILLED})
"""
_PROBE = "import os\ntry:\n    os.fork()\nexcept OSError:\n    print('contained', os.path.exists('/home'))"


class RunnerUnavailable(RuntimeError):
    """No sandbox can run the code now."""


def _run_limited(prefix: list[str], python: str, source: str) -> dict[str, Any]:
    """Run one fresh child process. Its output goes to memory files, which the file size limit also bounds."""
    if not _SLOTS.acquire(timeout=QUEUE_SECONDS):
        raise RunnerUnavailable("all sandbox slots are busy")
    try:
        with os.fdopen(os.memfd_create("out"), "rb") as out, os.fdopen(os.memfd_create("err"), "rb") as err:
            child = subprocess.Popen(
                [*prefix, python, "-I", "-S", "-B", "-c", _BOOTSTRAP],
                stdin=subprocess.PIPE, stdout=out, stderr=err, env={}, cwd="/",
            )
            try:
                child.communicate(source.encode(), timeout=WALL_SECONDS)
            except subprocess.TimeoutExpired:
                child.kill()
                child.communicate()
            streams = [os.pread(stream.fileno(), _STREAM_BYTES, 0) for stream in (out, err)]
    finally:
        _SLOTS.release()
    code = child.returncode if child.returncode >= 0 else 128 - child.returncode
    stdout, stderr = (data.decode("utf-8", errors="replace") for data in streams)
    stopped = code > 128 or any(len(data) >= _STREAM_BYTES for data in streams)
    return {"exit_code": code, "stdout": stdout, "stderr": stderr, "stopped": stopped}


@lru_cache(maxsize=1)
def _bubblewrap() -> tuple[list[str], str]:
    """Return the sandbox command and its interpreter after a real run proved both. A failure is not cached."""
    program = shutil.which("bwrap")
    if program is None or not hasattr(os, "memfd_create"):
        raise RunnerUnavailable("bubblewrap is not installed")
    base = Path(sys.base_prefix).resolve()
    python = Path("/python") / Path(sys.executable).resolve().relative_to(base)
    prefix = [
        program, "--unshare-all", "--die-with-parent", "--new-session", "--clearenv", "--cap-drop", "ALL",
        "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
        "--ro-bind", str(base), "/python", "--size", str(TMPFS_BYTES), "--tmpfs", "/tmp", "--chdir", "/tmp",
        "--remount-ro", "/", "--",
    ]
    probe = _run_limited(prefix, str(python), _PROBE)
    if probe["exit_code"] != 0 or probe["stdout"] != "contained False\n":
        raise RunnerUnavailable("bubblewrap cannot build a sandbox on this host")
    return prefix, str(python)


def _ask_service(path: str, source: str) -> dict[str, Any]:
    """Send the source to the runner service and check the shape of its reply. One deadline covers the exchange."""
    deadline = time.monotonic() + QUEUE_SECONDS + 2 * WALL_SECONDS
    reply = bytearray()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(WALL_SECONDS)
        conn.connect(path)
        conn.sendall(source.encode())
        conn.shutdown(socket.SHUT_WR)
        while len(reply) <= _MAX_REPLY:
            conn.settimeout(max(0.01, deadline - time.monotonic()))
            chunk = conn.recv(65536)
            if not chunk:
                break
            reply += chunk
    result = json.loads(reply)
    expected = {"exit_code": int, "stdout": str, "stderr": str, "stopped": bool}
    if not isinstance(result, dict) or {key: type(value) for key, value in result.items()} != expected:
        raise RunnerUnavailable("the runner service sent an invalid reply")
    return result


def run_code(source: str) -> dict[str, Any]:
    """Run the source and return exit_code, stdout, stderr and stopped, or raise RunnerUnavailable."""
    service = os.environ.get("ENFORCER_RUNNER_SOCKET")
    try:
        if service:
            return _ask_service(service, source)
        prefix, python = _bubblewrap()
        return _run_limited(prefix, python, source)
    except (OSError, ValueError, AttributeError) as exc:
        raise RunnerUnavailable(f"the sandbox failed ({type(exc).__name__})") from exc


_SIOCGIFFLAGS = 0x8913
_IFF_UP = 0x1
_IFF_LOOPBACK = 0x8


def _has_no_network() -> bool:
    """True when no non-loopback interface is UP and no non-loopback route exists.

    Linux kernels with built-in tunneling drivers (e.g. Docker Desktop LinuxKit, WSL2) create
    dormant DOWN fallback devices (tunl0, gre0, sit0, ...) even in network_mode: none namespaces;
    with CapBnd=0 and NoNewPrivs=1 the container cannot bring them up.
    """
    import fcntl
    import struct

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        for _, name in socket.if_nameindex():
            raw = name.encode("utf-8")
            if len(raw) >= 16:
                return False
            req = struct.pack("16sH22s", raw, 0, b"")
            flags = struct.unpack("16sH22s", fcntl.ioctl(sock.fileno(), _SIOCGIFFLAGS, req))[1]
            if (flags & _IFF_UP) and not (flags & _IFF_LOOPBACK):
                return False
    for line in Path("/proc/net/route").read_text().splitlines()[1:]:
        parts = line.split()
        if parts and parts[0] != "lo":
            return False
    v6_route_file = Path("/proc/net/ipv6_route")
    if v6_route_file.exists():
        for line in v6_route_file.read_text().splitlines():
            parts = line.split()
            if parts and parts[-1] != "lo":
                return False
    return True


def _is_contained() -> bool:
    """True inside a container without network, privileges or a writable root: the only place the service may run."""
    try:
        status = dict(
            line.split(":\t", 1) for line in Path("/proc/self/status").read_text().splitlines() if ":\t" in line
        )
        return (
            os.getuid() != 0 and _has_no_network() and bool(os.statvfs("/").f_flag & os.ST_RDONLY)
            and status["NoNewPrivs"] == "1" and int(status["CapBnd"], 16) == 0
        )
    except (OSError, ImportError, KeyError, ValueError):
        return False


class _Request(socketserver.StreamRequestHandler):
    timeout = WALL_SECONDS

    def handle(self) -> None:
        source = self.rfile.read(MAX_SOURCE_BYTES + 1)
        if len(source) <= MAX_SOURCE_BYTES:
            self.wfile.write(json.dumps(_run_limited([], sys.executable, source.decode())).encode())


class _Service(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True

    def service_actions(self) -> None:
        """Exit when the socket file is gone, so that the container restarts instead of staying unreachable."""
        if not os.path.exists(self.server_address):
            raise SystemExit("the runner socket was removed")


def main() -> None:
    """Serve run requests on ENFORCER_RUNNER_SOCKET, each in a fresh limited child process."""
    path = Path(os.environ["ENFORCER_RUNNER_SOCKET"])
    if not _is_contained():
        raise SystemExit("refusing to run code: this process is not in a locked-down container")
    path.unlink(missing_ok=True)
    with _Service(str(path), _Request) as service:
        service.serve_forever()


if __name__ == "__main__":
    main()
