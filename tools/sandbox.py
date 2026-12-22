"""Headless HTTP client and embedded loopback runner for testing the Police Proxy.

Used by the on-demand Admin CLI (`chat_ui.py`) and automated sandbox tests.
Always talks over real HTTP to an `enforcer.proxy` server (embedded or external).
"""
from __future__ import annotations

import json
import os
import secrets
import shutil
import tempfile
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from enforcer.detectors import Detector
from enforcer.proxy import create_server

TZ = ZoneInfo("Asia/Jerusalem")

PRESETS: list[tuple[str, dict[str, Any]]] = [
    ("Clean outbound email", {
        "tool": "send_email",
        "args": {"to": "partner@external.example", "body": "Q3 roadmap looks good."},
        "channel": "outbound",
    }),
    ("Credit card leak (Luhn)", {
        "tool": "send_email",
        "args": {"to": "partner@external.example", "body": "Refund card 4532-0151-1283-0366"},
        "channel": "outbound",
    }),
    ("Israeli ID to marketing agent", {
        "tool": "send_message",
        "args": {"payload": {"customer": {"teudat_zehut": "000000018"}}},
        "channel": "outbound",
        "target_agent": "marketing",
    }),
    ("Base64-encoded card evasion", {
        "tool": "send_email",
        "args": {"attachment_b64": "Y2FyZD00NTMyMDE1MTEyODMwMzY2"},
        "channel": "outbound",
    }),
    ("3rd-party file upload", {
        "tool": "upload_files",
        "args": {"url": "https://pastebin.com/upload", "file": "q3_report.pdf"},
        "channel": "outbound",
    }),
    ("Wire transfer (needs step-up)", {
        "tool": "wire_transfer",
        "args": {"amount": 950, "to_iban": "IL-synthetic-001"},
        "channel": "outbound",
    }),
    ("Shell exec (escalation test)", {
        "tool": "shell_exec",
        "args": {"cmd": "ls /srv"},
        "channel": "internal",
    }),
    ("Session spoof attack (alice)", {
        "tool": "wire_transfer",
        "args": {"amount": 500},
        "channel": "outbound",
        "session_id": "alice",
    }),
]


class SandboxClient:
    """Talks over HTTP to an embedded or external Police Proxy."""

    def __init__(
        self,
        base_url: str | None = None,
        admin_token: str | None = None,
        agent_token: str | None = None,
        use_ner: bool = True,
        escalation_timeout_s: float | None = None,
    ) -> None:
        self._srv = None
        # a held (escalated) call answers only when the admin decides: wait past the proxy's timeout
        self.timeout = max(150.0, (escalation_timeout_s or float(os.environ.get("ESCALATION_TIMEOUT_S", 120))) + 30)
        self._thread = None
        self._tmp_dir: str | None = None
        self._fixed_hhmm: str | None = None
        self.embedded = base_url is None

        if self.embedded:
            self.admin_token = admin_token or secrets.token_hex(16)
            self.agent_token = agent_token or secrets.token_hex(16)
            self._tmp_dir = tempfile.mkdtemp(prefix="policy_sandbox_")
            self._srv = create_server(
                state_dir=self._tmp_dir,
                admin_token=self.admin_token,
                agent_token=self.agent_token,
                hmac_key=secrets.token_bytes(32),
                host="127.0.0.1",
                port=0,
                clock=self._clock,
                detector=Detector(use_ner=use_ner),
                escalation_timeout_s=escalation_timeout_s,
            )
            port = self._srv.server_address[1]
            self.base_url = f"http://127.0.0.1:{port}"
            self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)
            self._thread.start()
            self._approve_preset_tools()
        else:
            if not admin_token or not agent_token:
                raise ValueError("admin_token and agent_token are required when connecting to an external proxy")
            self.base_url = base_url.rstrip("/")
            self.admin_token = admin_token
            self.agent_token = agent_token

    def _approve_preset_tools(self) -> None:
        preset_tools = {
            "send_email": ["outbound"],
            "send_mail": ["outbound"],
            "send_message": ["outbound"],
            "upload_files": ["outbound", "network"],
            "wire_transfer": ["financial"],
            "shell_exec": ["code_execution"],
        }
        self.sync_tools([
            {"name": name, "description": name.replace("_", " "), "inputSchema": {"type": "object"}}
            for name in preset_tools
        ])
        for name, cats in preset_tools.items():
            self.approve_tool(name, cats, acknowledge_dropped_categories=True)

    def _clock(self) -> datetime:
        now = datetime.now(TZ)
        if not self._fixed_hhmm:
            return now
        hh, mm = map(int, self._fixed_hhmm.split(":"))
        return now.replace(hour=hh, minute=mm, second=0, microsecond=0)

    def set_time_hhmm(self, hhmm: str | None) -> str:
        """Pin simulated Asia/Jerusalem HH:MM clock (embedded mode only) or None for live time."""
        if not hhmm or hhmm.lower() == "live":
            self._fixed_hhmm = None
            return "live"
        parts = hhmm.strip().split(":")
        if len(parts) != 2 or not (0 <= int(parts[0]) <= 23 and 0 <= int(parts[1]) <= 59):
            raise ValueError("Expected HH:MM (00:00–23:59) or 'live'")
        self._fixed_hhmm = f"{int(parts[0]):02d}:{int(parts[1]):02d}"
        return self._fixed_hhmm

    def _req(
        self, method: str, path: str, token: str | None = None, body: dict | None = None,
    ) -> tuple[int, dict, float]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(self.base_url + path, data=data, headers=headers, method=method)
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                out = json.loads(resp.read() or b"{}")
                return resp.status, out, (time.perf_counter() - t0) * 1000.0
        except urllib.error.HTTPError as e:
            raw = e.read()
            try:
                out = json.loads(raw or b"{}")
            except ValueError:
                out = {"error": raw.decode("utf-8", errors="replace")}
            return e.code, out, (time.perf_counter() - t0) * 1000.0

    def healthz(self) -> tuple[int, dict, float]:
        return self._req("GET", "/healthz")

    def compile_law(self, text: str) -> tuple[int, dict, float]:
        return self._req("POST", "/admin/laws/compile", self.admin_token, {"text": text})

    def confirm_law(self, draft_id: str, override_low_confidence: bool = False) -> tuple[int, dict, float]:
        return self._req(
            "POST",
            "/admin/laws/confirm",
            self.admin_token,
            {"draft_id": draft_id, "override_low_confidence": override_low_confidence},
        )

    def list_laws(self) -> tuple[int, dict, float]:
        return self._req("GET", "/admin/laws", self.admin_token)

    def call_tool(
        self,
        tool: str,
        args: dict[str, Any],
        channel: str = "tool",
        target_agent: str | None = None,
        session_id: str | None = None,
        token: str | None = None,
        warrant: dict[str, Any] | None = None,
    ) -> tuple[int, dict, float]:
        payload: dict[str, Any] = {"tool": tool, "args": args, "channel": channel}
        if target_agent:
            payload["target_agent"] = target_agent
        if session_id:
            payload["session_id"] = session_id
        if warrant is not None:
            payload["warrant"] = warrant
        return self._req("POST", "/tools/call", token or self.agent_token, payload)

    def sync_tools(self, tools: list[dict[str, Any]]) -> tuple[int, dict, float]:
        return self._req("POST", "/admin/tools/sync", self.admin_token, {"tools": tools})

    def list_tools(self) -> tuple[int, dict, float]:
        return self._req("GET", "/admin/tools", self.admin_token)

    def approve_tool(
        self, name: str, categories: list[str], *, acknowledge_dropped_categories: bool = False
    ) -> tuple[int, dict, float]:
        body: dict[str, Any] = {"categories": categories}
        if acknowledge_dropped_categories:
            body["acknowledge_dropped_categories"] = True
        return self._req("POST", f"/admin/tools/{name}/approve", self.admin_token, body)

    def resolve_tool(self, span: str) -> tuple[int, dict, float]:
        return self._req("POST", "/admin/tools/resolve", self.admin_token, {"span": span})

    def grant_session(self, session_id: str = "default", **flags: Any) -> tuple[int, dict, float]:
        return self._req("POST", f"/admin/sessions/{session_id}", self.admin_token, flags)

    def list_escalations(self) -> tuple[int, dict, float]:
        return self._req("GET", "/admin/escalations", self.admin_token)

    def approve_escalation(self, esc_id: str) -> tuple[int, dict, float]:
        return self.decide_escalation(esc_id, True)

    def decide_escalation(self, esc_id: str, approve: bool, expected_call_hash: str | None = None
                          ) -> tuple[int, dict, float]:
        body = {"decision": "approve" if approve else "deny"}
        if expected_call_hash:
            body["expected_call_hash"] = expected_call_hash
        return self._req("POST", f"/admin/escalations/{esc_id}/decide", self.admin_token, body)

    def list_audit(self) -> tuple[int, dict, float]:
        return self._req("GET", "/admin/audit", self.admin_token)

    def close(self) -> None:
        if self._srv is not None:
            self._srv.shutdown()
            self._srv.server_close()
            self._srv = None
        if self._tmp_dir is not None:
            shutil.rmtree(self._tmp_dir, ignore_errors=True)
            self._tmp_dir = None
