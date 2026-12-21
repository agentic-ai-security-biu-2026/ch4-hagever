"""Tests for the proxy/http_server split and for state_valid on every admin read."""
from __future__ import annotations

import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from enforcer import proxy
from tests._enforcer_kit import flip_byte

REPO = Path(__file__).resolve().parent.parent
ADMIN = "admin-v10-token"
AGENT = "agent-v10-token"
KEY = b"v10-hmac-key-material-0123456789"

ALL_ADMIN_GET_ENDPOINTS = (
    "/admin/laws",
    "/admin/laws/openshell",
    "/admin/laws/export-tests",
    "/admin/tools",
    "/admin/taint",
    "/admin/honeytokens",
    "/admin/audit",
    "/admin/escalations",
)


def _get(port: int, path: str, token: str = ADMIN) -> tuple[int, dict]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        headers={"Authorization": f"Bearer {token}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _post(port: int, path: str, payload: dict, token: str = ADMIN) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        method="POST",
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_split_module_exists_and_proxy_line_budget() -> None:
    http_path = REPO / "enforcer" / "http_server.py"
    proxy_path = REPO / "enforcer" / "proxy.py"
    assert http_path.is_file()
    proxy_lines = proxy_path.read_text(encoding="utf-8").splitlines()
    assert len(proxy_lines) <= 950, f"enforcer/proxy.py has {len(proxy_lines)} lines (limit 950)"


def test_uniform_state_valid_across_all_admin_get_endpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_dir = tmp_path / "state"
    srv = proxy.create_server(state_dir, ADMIN, AGENT, KEY)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        port = srv.server_address[1]
        # Enact one law, so that there is something to tamper with.
        code, draft = _post(port, "/admin/laws/compile", {"text": "Never call wire_transfer."})
        assert code == 200
        code, confirmed = _post(
            port,
            "/admin/laws/confirm",
            {"draft_id": draft["draft_id"], "override_low_confidence": True},
        )
        assert code == 200 and confirmed["ok"] is True

        # Healthy state: every read-only /admin/* endpoint reports state_valid=True.
        for endpoint in ALL_ADMIN_GET_ENDPOINTS:
            code, body = _get(port, endpoint)
            assert code == 200, (endpoint, code, body)
            assert body.get("state_valid") is True, (endpoint, body)
            if endpoint != "/admin/escalations":
                assert body.get("valid") is True, (endpoint, body)

        # Missing testgen still returns 501.
        monkeypatch.setitem(sys.modules, "enforcer.testgen", None)
        code, body = _get(port, "/admin/laws/export-tests")
        assert code == 501 and body == {"error": "testgen_unavailable"}

        # Flip 1 byte and verify that every endpoint reports it.
        flip_byte(state_dir)
        for endpoint in ALL_ADMIN_GET_ENDPOINTS:
            code, body = _get(port, endpoint)
            assert code == 200, (endpoint, code, body)
            assert body.get("state_valid") is False, (endpoint, body)
            assert body.get("valid") is False or endpoint == "/admin/escalations", (endpoint, body)
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5)
