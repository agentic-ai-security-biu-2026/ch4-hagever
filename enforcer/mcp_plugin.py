"""Drop-in MCP security plugin: MCP JSON-RPC 2.0 in front of the Police Proxy. Stdlib only.

Every tools/call goes through Enforcer.tools_call, with all its checks (signed and anchored laws, detectors,
session binding, escalation queue, PII-free audit). Two transports:
  POST /mcp on the HTTP proxy (agent token), or
  python -m enforcer.mcp_plugin: newline-delimited JSON-RPC on stdin/stdout. With ENFORCER_URL set it is a thin
  bridge to that proxy's /mcp (one shared state: admins can approve escalations). Without it, the plugin runs
  its own Enforcer on ENFORCER_STATE_DIR.
"""
from __future__ import annotations

import itertools
import json
import os
import secrets
import select
import shlex
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from contextlib import suppress
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import ValidationError

MCP_PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "policy-compiler-mcp-plugin", "version": "1.0.0"}
META_FIELDS = ("channel", "target_agent", "session_id", "warrant")
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "mcp-gateway"}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None  # a redirect could point off the machine


_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)


def _validate_upstream_url(url: str | None) -> str:
    url = (url or "").strip()
    if url:
        parsed = urlsplit(url)
        if parsed.scheme not in ("http", "https") or parsed.hostname not in LOCAL_HOSTS:
            raise ValueError(f"upstream must be local, got {url!r}")
    return url.rstrip("/")


class UpstreamMCPError(RuntimeError):
    def __init__(self, code: str, reason: str):
        super().__init__(reason)
        self.code = code
        self.reason = reason


def _unwrap_rpc(msg: object) -> dict:
    if isinstance(msg, dict) and msg.get("error") is not None:
        e = msg["error"]
        detail = e.get("message") if isinstance(e, dict) else e
        raise UpstreamMCPError("upstream_error", str(detail) or "upstream MCP error")
    if not isinstance(msg, dict) or not isinstance(msg.get("result"), dict):
        raise UpstreamMCPError("upstream_error", "invalid JSON-RPC response from upstream MCP")
    return msg["result"]


def _rpc_err(exc: Exception) -> UpstreamMCPError:
    if isinstance(exc, ValueError):
        return UpstreamMCPError("upstream_error", "malformed JSON from upstream MCP")
    return UpstreamMCPError("upstream_unreachable", type(exc).__name__)


class UpstreamMCPClient:
    """Stdlib-only JSON-RPC 2.0 client for a real upstream MCP server (stdio subprocess or local HTTP)."""

    def __init__(self, *, cmd: str = "", url: str = "", token: str = "", timeout: float | None = None):
        cmd = (cmd or "").strip()
        url = (url or "").strip()
        self._url = _validate_upstream_url(url) if url else ""
        self._argv = shlex.split(cmd) if cmd else None
        if (cmd and not self._argv) or (not self._argv and not self._url):
            raise ValueError("UpstreamMCPClient requires a non-empty cmd or local url")
        self._token = token
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._buf = bytearray()
        self._ids = itertools.count(1)
        raw_timeout = os.environ.get("UPSTREAM_MCP_TIMEOUT_S", 30.0) if timeout is None else timeout
        self._timeout = float(raw_timeout)

    def _close_locked(self) -> None:
        proc = self._proc
        self._proc = None
        self._buf.clear()
        if proc is None:
            return
        with suppress(OSError):
            if proc.stdin is not None:
                proc.stdin.close()
        for action in (None, proc.terminate, proc.kill):
            if proc.poll() is not None:
                break
            with suppress(OSError, subprocess.TimeoutExpired):
                if action is not None:
                    action()
                proc.wait(timeout=0.5)
        with suppress(OSError):
            if proc.stdout is not None:
                proc.stdout.close()

    def close(self) -> None:
        with self._lock:
            self._close_locked()

    def __del__(self) -> None:
        with suppress(Exception):
            self.close()

    def _send_locked(self, msg: dict) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise UpstreamMCPError("upstream_unreachable", "upstream MCP stdin unavailable")
        self._proc.stdin.write((json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8"))
        self._proc.stdin.flush()

    def _exchange_locked(self, method: str, params: dict) -> dict:
        if self._proc is None or self._proc.stdout is None:
            raise UpstreamMCPError("upstream_unreachable", "upstream MCP stdout unavailable")
        req_id = next(self._ids)
        deadline = time.monotonic() + self._timeout
        self._send_locked({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
        fd = self._proc.stdout.fileno()
        while True:
            nl = self._buf.find(b"\n")
            while nl == -1:
                rem = deadline - time.monotonic()
                if rem <= 0 or (os.name != "nt" and not select.select([fd], [], [], rem)[0]):
                    raise UpstreamMCPError("upstream_unreachable", "upstream MCP timed out")
                chunk = os.read(fd, 65536) if os.name != "nt" else self._proc.stdout.readline()
                if not chunk:
                    raise UpstreamMCPError("upstream_unreachable", "upstream MCP exited unexpectedly")
                self._buf.extend(chunk)
                nl = self._buf.find(b"\n")
            raw = bytes(self._buf[:nl]).decode("utf-8", errors="replace").strip()
            del self._buf[:nl + 1]
            if not raw:
                continue
            msg = json.loads(raw)
            if isinstance(msg, dict) and msg.get("id") == req_id:
                return _unwrap_rpc(msg)

    def _rpc(self, method: str, params: dict) -> dict:
        if self._argv is None:
            data = json.dumps({"jsonrpc": "2.0", "id": next(self._ids), "method": method, "params": params}).encode()
            headers = {"Content-Type": "application/json", "Accept": "application/json"}
            if self._token:
                headers["Authorization"] = f"Bearer {self._token}"
            req = urllib.request.Request(self._url, data=data, method="POST", headers=headers)
            try:
                with _OPENER.open(req, timeout=self._timeout) as r:
                    return _unwrap_rpc(json.loads(r.read() or b"{}"))
            except urllib.error.HTTPError as e:
                raise UpstreamMCPError("upstream_error", f"HTTP {e.code}") from None
            except (urllib.error.URLError, OSError, ValueError) as e:
                raise _rpc_err(e) from None

        with self._lock:
            starting = self._proc is None or self._proc.poll() is not None
            try:
                if starting:
                    self._close_locked()
                    self._proc = subprocess.Popen(
                        self._argv,
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                        shell=False,
                    )
                    self._exchange_locked(
                        "initialize",
                        {
                            "protocolVersion": MCP_PROTOCOL_VERSION,
                            "capabilities": {},
                            "clientInfo": {"name": "policy-compiler-proxy", "version": "1.0.0"},
                        },
                    )
                    self._send_locked({"jsonrpc": "2.0", "method": "notifications/initialized"})
                    starting = False
                return self._exchange_locked(method, params)
            except UpstreamMCPError as e:
                if starting or e.code == "upstream_unreachable":
                    self._close_locked()
                raise
            except (OSError, ValueError) as e:
                self._close_locked()
                raise _rpc_err(e) from None

    def tools_list(self) -> list[dict]:
        tools = self._rpc("tools/list", {}).get("tools")
        if not isinstance(tools, list):
            raise UpstreamMCPError("upstream_error", "upstream tools/list missing 'tools' list")
        return tools

    def tools_call(self, name: str, arguments: dict) -> dict:
        return self._rpc("tools/call", {"name": name, "arguments": arguments})


def _tool(name: str, description: str, **props: str) -> dict:
    return {
        "name": name,
        "description": description,
        "inputSchema": {"type": "object", "properties": {k: {"type": v} for k, v in props.items()}},
    }


DEFAULT_TOOLS = [
    _tool("read_inbox", "Read the latest customer support email from the inbox"),
    _tool("send_email", "Send an outbound email", to="string", subject="string", body="string"),
    _tool("slack_post_message", "Post a message to a Slack channel", channel="string", text="string"),
    _tool("upload_files", "Upload a file to a URL", url="string", file="string"),
    _tool("http_request", "Call an HTTP API", url="string", method="string", body="string"),
    _tool("read_file", "Read a file", path="string"),
    _tool("delete_file", "Delete a file", path="string"),
    _tool("wire_transfer", "Transfer money to a bank IBAN", amount="number", iban="string", memo="string"),
    _tool("shell_exec", "Execute a shell command on the host", cmd="string"),
]


def _ok(req_id, result: dict) -> dict:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _err(req_id, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _handle_tools_list(req_id, enforcer, tools: list[dict] | None) -> dict:
    if tools is not None:
        return _ok(req_id, {"tools": tools})
    try:
        if getattr(enforcer, "upstream_mcp", None) is not None and hasattr(enforcer, "discover_upstream_tools"):
            return _ok(req_id, {"tools": enforcer.discover_upstream_tools()})
        reg = getattr(enforcer, "registry", None)
        if reg is not None:
            loaded = enforcer.load_registry() if hasattr(enforcer, "load_registry") else reg.load()
            if loaded:
                return _ok(req_id, {"tools": reg.visible_tools()})
    except (UpstreamMCPError, ValueError) as e:
        code = e.code if isinstance(e, UpstreamMCPError) else "upstream_error"
        return _err(req_id, -32000, f"UPSTREAM ERROR ({code}): {e}")
    except Exception:
        return _err(req_id, -32000, "registry_tampered")
    return _ok(req_id, {"tools": DEFAULT_TOOLS})


def _handle_tools_call(req_id, params, enforcer, bound_session: str) -> dict:
    if not isinstance(params, dict) or not isinstance(params.get("name"), str):
        return _err(req_id, -32602, "Invalid params: need a string 'name'")
    raw_meta = params.get("_meta")
    if raw_meta is not None and not isinstance(raw_meta, dict):
        return _err(req_id, -32602, "Invalid params: '_meta' must be an object")
    raw_args = params.get("arguments")
    if raw_args is not None and not isinstance(raw_args, dict):
        return _err(req_id, -32602, "Invalid params: 'arguments' must be an object")
    meta = raw_meta or {}
    body = {
        "tool": params["name"],
        "args": raw_args or {},
        **{k: v for k, v in meta.items() if k in META_FIELDS},
    }
    try:
        code, out = enforcer.tools_call(body, bound_session=bound_session)
    except ValidationError:
        return _err(req_id, -32602, "Invalid params")
    if code == 200:
        res = out.get("result") if out.get("executed") == "upstream_mcp" else None
        if isinstance(res, dict) and isinstance(res.get("content"), list):
            payload = {"isError": False, **res}
        else:
            text = json.dumps(res if isinstance(res, dict) else out, ensure_ascii=False)
            payload = {"content": [{"type": "text", "text": text}], "isError": False}
        return _ok(req_id, payload)
    why = out.get("reason") or out.get("error", "denied")  # reasons and findings are redacted by the engine
    ek = out.get("error")
    up_err = (code >= 500 or ek in ("upstream_error", "upstream_unreachable")) and out.get("decision") != "deny"
    if up_err:
        label = f"UPSTREAM ERROR ({ek or 'upstream_error'}): {why}"
    else:
        label = f"BLOCKED ({out.get('decision', 'deny')}): {why}"
    return _ok(req_id, {"content": [{"type": "text", "text": label}], "isError": True, "_policy": out})


def handle_jsonrpc(msg, enforcer, bound_session: str = "default", tools: list[dict] | None = None) -> dict | None:
    """One JSON-RPC message in, one response (or None for a notification) out."""
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
        return _err(msg.get("id") if isinstance(msg, dict) else None, -32600, "Invalid Request")
    if "id" not in msg:
        return None  # notifications/initialized and friends need no answer
    req_id = msg["id"]
    if isinstance(req_id, bool) or not isinstance(req_id, (str, int, float, type(None))):
        return _err(None, -32600, "Invalid Request")
    method = msg["method"]
    params = msg.get("params") if "params" in msg else {}
    if method == "initialize":
        return _ok(
            req_id,
            {"protocolVersion": MCP_PROTOCOL_VERSION, "capabilities": {"tools": {}}, "serverInfo": SERVER_INFO},
        )
    if method == "ping":
        return _ok(req_id, {})
    if method == "tools/list":
        return _handle_tools_list(req_id, enforcer, tools)
    if method == "tools/call":
        return _handle_tools_call(req_id, params, enforcer, bound_session)
    return _err(req_id, -32601, f"Method not found: {method}")


class _Bridge:
    """Forwards each message to a running proxy's POST /mcp, so sessions and escalations live in one place."""

    def __init__(self, url: str, token: str):
        self.base_url = url.rstrip("/")
        self.url = self.base_url + "/mcp"
        self.token = token
        # an escalated call is held by the proxy until a human decides: outlast its timeout
        self.timeout = max(150.0, float(os.environ.get("ESCALATION_TIMEOUT_S", 120)) + 30)

    def close(self) -> None:
        if not self.token:
            return
        req = urllib.request.Request(
            self.base_url + "/session/end",
            data=b"{}",
            method="POST",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.token}"},
        )
        with suppress(urllib.error.URLError, OSError, ValueError), _OPENER.open(req, timeout=2.0):
            pass

    def __call__(self, msg) -> dict | None:
        req = urllib.request.Request(
            self.url,
            data=json.dumps(msg).encode(),
            method="POST",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.token}"},
        )
        try:
            with _OPENER.open(req, timeout=self.timeout) as r:
                return json.loads(r.read() or b"{}") if r.status == 200 else None
        except (urllib.error.URLError, OSError, ValueError) as e:  # fail closed: the call did not happen
            if isinstance(msg, dict) and "id" not in msg:
                return None
            req_id = msg.get("id") if isinstance(msg, dict) else None
            return _err(req_id, -32000, f"enforcer unreachable: {type(e).__name__}")


def _read_dotenv(root: Path, filename: str = ".env") -> dict[str, str]:
    values: dict[str, str] = {}
    with suppress(OSError):
        for raw in (root / filename).read_text(encoding="utf-8").splitlines():
            ln = raw.strip()
            if not ln or ln.startswith("#") or "=" not in ln:
                continue
            k, _, v = ln.partition("=")
            kk = k.strip()
            vv = v.strip().strip("'\"")
            if kk and vv:
                values[kk] = vv
    return values


def mcp_servers_config() -> dict:
    """A ready-to-paste "mcpServers" block for any MCP-compatible agent host (auto-reads .env)."""
    root = Path(__file__).resolve().parent.parent
    dotenv = _read_dotenv(root)

    def _get(key: str, default: str = "") -> str:
        return os.environ.get(key) or dotenv.get(key) or default

    env_cfg = {
        "PYTHONPATH": str(root),
        "AGENT_TOKEN": _get("AGENT_TOKEN", "agent-dev"),
        "ENFORCER_URL": _get("ENFORCER_URL", f"http://127.0.0.1:{_get('ENFORCER_PORT', '8095')}"),
    }
    if not _get("ENFORCER_URL"):
        for key in ("UPSTREAM_MCP_CMD", "UPSTREAM_MCP_URL"):
            val = _get(key)
            if val:
                env_cfg[key] = val
    return {
        "mcpServers": {
            "policy-compiler": {
                "command": sys.executable,
                "args": ["-m", "enforcer.mcp_plugin"],
                "env": env_cfg,
            }
        }
    }


def _local():
    from enforcer.proxy import Enforcer

    env = os.environ
    app = Enforcer(
        env.get("ENFORCER_STATE_DIR", "enforcer_state"),
        env.get("ADMIN_TOKEN") or secrets.token_hex(16),
        env.get("AGENT_TOKEN") or secrets.token_hex(16),
        env.get("ENFORCER_HMAC_KEY", "").encode(),
        env.get("UPSTREAM_URL", ""),
        env.get("UPSTREAM_TOKEN", ""),
        None,
        None,
        allow_escalation_hold=False,
        upstream_mcp_cmd=env.get("UPSTREAM_MCP_CMD", ""),
        upstream_mcp_url=env.get("UPSTREAM_MCP_URL", ""),
    )

    def _handle(msg):
        return handle_jsonrpc(msg, app)

    _handle.close = app.close  # type: ignore[attr-defined]
    return _handle


def main(argv=None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if "--print-config" in args:
        print(json.dumps(mcp_servers_config(), indent=2))
        return 0
    url = os.environ.get("ENFORCER_URL")
    handle = _Bridge(url, os.environ.get("AGENT_TOKEN", "")) if url else _local()
    try:
        for line in sys.stdin:
            if not line.strip():
                continue
            try:
                reply = handle(json.loads(line))
            except json.JSONDecodeError:
                reply = _err(None, -32700, "Parse error")
            if reply is not None:
                sys.stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
                sys.stdout.flush()
    finally:
        if hasattr(handle, "close"):
            handle.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
