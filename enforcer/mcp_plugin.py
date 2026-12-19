"""Drop-in MCP security plugin: MCP JSON-RPC 2.0 in front of the Police Proxy. Stdlib only.

Every tools/call goes through Enforcer.tools_call, with all its checks (signed and anchored laws, detectors,
session binding, escalation queue, PII-free audit). Two transports:
  POST /mcp on the HTTP proxy (agent token), or
  python -m enforcer.mcp_plugin: newline-delimited JSON-RPC on stdin/stdout. With ENFORCER_URL set it is a thin
  bridge to that proxy's /mcp (one shared state: admins can approve escalations). Without it, the plugin runs
  its own Enforcer on ENFORCER_STATE_DIR.
"""
from __future__ import annotations

import json
import os
import secrets
import sys
import urllib.error
import urllib.request
from pathlib import Path

from pydantic import ValidationError

MCP_PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "policy-compiler-mcp-plugin", "version": "1.0.0"}
META_FIELDS = ("channel", "target_agent", "session_id", "warrant")


def _tool(name: str, description: str, **props: str) -> dict:
    return {"name": name, "description": description,
            "inputSchema": {"type": "object", "properties": {k: {"type": v} for k, v in props.items()}}}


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


def handle_jsonrpc(msg, enforcer, bound_session: str = "default", tools: list[dict] | None = None) -> dict | None:
    """One JSON-RPC message in, one response (or None for a notification) out."""
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
        return _err(msg.get("id") if isinstance(msg, dict) else None, -32600, "Invalid Request")
    if "id" not in msg:
        return None  # notifications/initialized and friends need no answer
    req_id, method, params = msg["id"], msg["method"], msg.get("params") or {}
    if method == "initialize":
        return _ok(req_id, {"protocolVersion": MCP_PROTOCOL_VERSION, "capabilities": {"tools": {}}, "serverInfo": SERVER_INFO})
    if method == "ping":
        return _ok(req_id, {})
    if method == "tools/list":
        if tools is not None:
            return _ok(req_id, {"tools": tools})
        reg = getattr(enforcer, "registry", None)
        if reg is not None:
            try:
                loaded = enforcer.load_registry() if hasattr(enforcer, "load_registry") else reg.load()
                if loaded:
                    return _ok(req_id, {"tools": reg.visible_tools()})
            except Exception:
                return _err(req_id, -32000, "registry_tampered")
        return _ok(req_id, {"tools": DEFAULT_TOOLS})
    if method != "tools/call":
        return _err(req_id, -32601, f"Method not found: {method}")
    meta = params.get("_meta") if isinstance(params, dict) else None
    if not isinstance(params, dict) or not isinstance(params.get("name"), str) or not isinstance(meta or {}, dict):
        return _err(req_id, -32602, "Invalid params: need a string 'name'")
    body = {"tool": params["name"], "args": params.get("arguments") or {}, **{k: v for k, v in (meta or {}).items() if k in META_FIELDS}}
    try:
        code, out = enforcer.tools_call(body, bound_session=bound_session)
    except ValidationError:
        return _err(req_id, -32602, "Invalid params")
    if code == 200:
        return _ok(req_id, {"content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}], "isError": False})
    why = out.get("reason") or out.get("error", "denied")  # reasons and findings are redacted by the engine
    if (code >= 500 or out.get("error") in ("upstream_error", "upstream_unreachable")) and out.get("decision") != "deny":
        label = f"UPSTREAM ERROR ({out.get('error', 'upstream_error')}): {why}"
    else:
        label = f"BLOCKED ({out.get('decision', 'deny')}): {why}"
    return _ok(req_id, {"content": [{"type": "text", "text": label}],
                        "isError": True, "_policy": out})


class _Bridge:
    """Forwards each message to a running proxy's POST /mcp, so sessions and escalations live in one place."""

    def __init__(self, url: str, token: str):
        self.url, self.token = url.rstrip("/") + "/mcp", token
        # an escalated call is held by the proxy until a human decides: outlast its timeout
        self.timeout = max(150.0, float(os.environ.get("ESCALATION_TIMEOUT_S", 120)) + 30)

    def __call__(self, msg) -> dict | None:
        req = urllib.request.Request(self.url, data=json.dumps(msg).encode(), method="POST", headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {self.token}"})
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=self.timeout) as r:
                return json.loads(r.read() or b"{}") if r.status == 200 else None
        except (urllib.error.URLError, OSError, ValueError) as e:  # fail closed: the call did not happen
            rid = msg.get("id") if isinstance(msg, dict) else None
            return None if isinstance(msg, dict) and "id" not in msg else _err(rid, -32000, f"enforcer unreachable: {type(e).__name__}")


def _read_dotenv(root: Path) -> dict[str, str]:
    vals: dict[str, str] = {}
    env_file = root / ".env"
    if not env_file.is_file():
        return vals
    try:
        for raw in env_file.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            k, v = k.strip(), v.strip().strip("'\"")
            if k and v:
                vals[k] = v
    except OSError:
        pass
    return vals


def mcp_servers_config() -> dict:
    """A ready-to-paste "mcpServers" block for any MCP-compatible agent host (auto-reads .env)."""
    root = Path(__file__).resolve().parent.parent
    dotenv = _read_dotenv(root)
    port = os.environ.get("ENFORCER_PORT") or dotenv.get("ENFORCER_PORT") or "8095"
    url = os.environ.get("ENFORCER_URL") or dotenv.get("ENFORCER_URL") or f"http://127.0.0.1:{port}"
    token = os.environ.get("AGENT_TOKEN") or dotenv.get("AGENT_TOKEN") or "agent-dev"
    return {"mcpServers": {"policy-compiler": {
        "command": sys.executable,
        "args": ["-m", "enforcer.mcp_plugin"],
        "env": {
            "PYTHONPATH": str(root),
            "ENFORCER_URL": url,
            "AGENT_TOKEN": token,
        },
    }}}


def _local():
    from enforcer.proxy import Enforcer
    env = os.environ
    app = Enforcer(env.get("ENFORCER_STATE_DIR", "enforcer_state"), env.get("ADMIN_TOKEN") or secrets.token_hex(16),
                   env.get("AGENT_TOKEN") or secrets.token_hex(16), env.get("ENFORCER_HMAC_KEY", "").encode(),
                   env.get("UPSTREAM_URL", ""), env.get("UPSTREAM_TOKEN", ""), None, None,
                   allow_escalation_hold=False)
    return lambda msg: handle_jsonrpc(msg, app)


def main(argv=None) -> int:
    if "--print-config" in (argv if argv is not None else sys.argv[1:]):
        print(json.dumps(mcp_servers_config(), indent=2))
        return 0
    url = os.environ.get("ENFORCER_URL")
    handle = _Bridge(url, os.environ.get("AGENT_TOKEN", "")) if url else _local()
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            reply = _err(None, -32700, "Parse error")
        else:
            reply = handle(msg)
        if reply is not None:
            sys.stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
