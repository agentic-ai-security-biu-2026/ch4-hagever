"""Drive the Police Proxy the way an administrator and an agent do: compile, sign, approve, call.

Conformance tests use only this module, so they survive any internal redesign.
"""
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from enforcer.detectors import Detector
from enforcer.proxy import Enforcer

CARD = "4532015112830366"
IL_ID = "000000018"
NOON = datetime(2026, 12, 15, 10, 0, tzinfo=UTC)  # 12:00 in Jerusalem

TOOLS = {
    "send_mail": ["outbound", "network"],
    "http_get": ["network", "outbound"],
    "http_post": ["network", "outbound"],
    "wire_transfer": ["financial"],
    "shell_exec": ["code_execution"],
    "python_exec": ["code_execution"],
    "write_file": ["persistence"],
    "read_file": [],
    "list_files": [],
    "search_docs": [],
    "delete_user": ["destructive"],
    "update_customer": ["destructive"],
    "log_event": [],
}
FS_WRITE = {"write_file"}


def schema(*names, **properties):
    """An inputSchema as a tool server sends it: plain strings, or `name={...}` for a property with more detail."""
    return {"type": "object", "properties": {**{name: {"type": "string"} for name in names}, **properties}}


SCHEMAS = {
    "send_mail": schema("to", "subject", "body"),
    "http_get": schema(url={"type": "string", "format": "uri"}),
    "http_post": schema(url={"type": "string", "format": "uri"}, json={"type": "object"}),
    "wire_transfer": schema("to", "currency", amount={"type": "number"}),
    "shell_exec": schema("command"),
    "python_exec": schema("code"),
    "write_file": schema("path", "content"),
    "read_file": schema("path", "note"),
    "list_files": schema("directory"),
    "search_docs": schema("query"),
    "delete_user": schema(id={"type": "integer"}),
    "update_customer": schema("address", id={"type": "integer"}),
    "log_event": schema("message"),
}
_DETECTOR = Detector(use_ner=False)


class Clock:
    def __init__(self, now=NOON):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += timedelta(seconds=seconds)


@dataclass(frozen=True)
class Verdict:
    outcome: str  # "allow", "deny" or "hold"
    body: dict

    @property
    def reason(self):
        return str(self.body.get("reason") or self.body.get("error") or "")


class Bank:
    """One proxy with an approved tool registry, a fake clock and a mock upstream that records calls."""

    def __init__(self, tmp_path, *laws, tools=None, clock=None):
        self.clock = clock or Clock()
        self.tmp_path = tmp_path
        self.forwarded = []
        self.app = self.open()
        self.approve(TOOLS if tools is None else tools)
        for law in laws:
            self.enact(law, override=True)

    def open(self):
        app = Enforcer(
            self.tmp_path / "state", "admin-token-1", "agent-token-1", b"conformance-key-0123456789", "", "",
            self.clock, _DETECTOR, allow_escalation_hold=False, witness_path=self.tmp_path / "witness" / "head.json",
        )
        app.execute = self._upstream
        return app

    def reopen(self):
        self.app.close()
        self.app = self.open()

    def _upstream(self, call):
        self.forwarded.append(call)
        return 200, {"ok": True, "decision": "allow", "tool": call.tool, "executed": "mock_upstream"}

    def sync(self, tools, schemas=None):
        """Announce tools as their server does. `schemas` replaces the usual schemas; {} means that none is sent."""
        schemas = SCHEMAS if schemas is None else schemas
        self.app.sync_tools([
            {"name": name, "description": name.replace("_", " "), "inputSchema": schemas.get(name, {"type": "object"})}
            for name in tools
        ])

    def approve(self, tools, schemas=None, **fields):
        self.sync(tools, schemas)
        for name, categories in tools.items():
            body = {"categories": categories, "fs_write": name in FS_WRITE, "acknowledge_dropped_categories": True}
            self.app.admin_post(["tools", name, "approve"], {**body, **fields})

    def compile(self, text):
        """Return the compile response: draft_id, route and result."""
        return self.app.admin_post(["laws", "compile"], {"text": text})[1]

    def enact(self, text, *, override=False):
        draft = self.compile(text)
        body = {"draft_id": draft["draft_id"], "override_low_confidence": override}
        return self.app.admin_post(["laws", "confirm"], body)[1]["added"]

    def grant(self, session="default", **flags):
        return self.app.admin_post(["sessions", session], flags)[1]

    def end(self, session="default"):
        return self.app.admin_post(["sessions", session, "end"], {})[1]

    def call(self, tool, session="default", target_agent=None, **args):
        body = {"tool": tool, "args": args}
        if target_agent:
            body["target_agent"] = target_agent
        status, reply = self.app.tools_call(body, bound_session=session)
        if status == 200:
            return Verdict("allow", reply)
        return Verdict("hold" if reply.get("error") == "no_admin_channel" else "deny", reply)

    def audit(self):
        return self.app.admin_get(["audit"])[1]


def asks(draft):
    """True when the compiler refused the law or asked the administrator a question."""
    result = draft["result"]
    return bool(result.get("rejected") or result.get("clarifications") or result.get("low_confidence"))
