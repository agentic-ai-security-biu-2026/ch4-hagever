"""Tests for v10 proxy/http_server split, backward-compat exports, and uniform state_valid."""
from __future__ import annotations

import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from enforcer import http_server, proxy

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


def test_proxy_reexports_backward_compatible_symbols() -> None:
    expected = (
        "Enforcer",
        "Handler",
        "_Server",
        "create_server",
        "run",
        "main",
        "HttpError",
        "MAX_BODY",
        "_check_non_loopback_dev_tokens",
        "call_hash",
        "args_display",
        "MAX_PENDING_ESCALATIONS",
        "MAX_PENDING_PER_SESSION",
        "MAX_DRAFTS",
        "ESCALATION_TIMEOUT_S",
        "NAME_PII",
        "REDACTED_TOOL_LABEL",
        "SESSION_FIELDS",
        "HIGH_RISK_CATEGORIES",
    )
    for name in expected:
        assert hasattr(proxy, name), f"Missing re-export enforcer.proxy.{name}"
    assert proxy.Handler is http_server.Handler
    assert proxy._Server is http_server._Server
    assert proxy.create_server is http_server.create_server
    assert proxy.run is http_server.run
    assert proxy.main is http_server.main
    assert proxy.HttpError is http_server.HttpError
    assert proxy.call_hash is http_server.call_hash
    assert proxy.args_display is http_server.args_display
    assert proxy._check_non_loopback_dev_tokens is http_server._check_non_loopback_dev_tokens


def test_uniform_state_valid_across_all_admin_get_endpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state_dir = tmp_path / "state"
    srv = proxy.create_server(state_dir, ADMIN, AGENT, KEY)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        port = srv.server_address[1]
        # Enact one law so laws.json exists on disk and can be tampered by 1 byte.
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

        # Flip 1 byte in laws.json and verify state_valid=False uniformly on every endpoint.
        laws_path = state_dir / "laws.json"
        raw = bytearray(laws_path.read_bytes())
        assert raw
        raw[0] = ord("X") if raw[0] != ord("X") else ord("Y")
        laws_path.write_bytes(bytes(raw))

        law_endpoints = {"/admin/laws", "/admin/laws/openshell", "/admin/laws/export-tests"}
        other_store_endpoints = {"/admin/tools", "/admin/taint", "/admin/honeytokens", "/admin/audit"}
        for endpoint in ALL_ADMIN_GET_ENDPOINTS:
            code, body = _get(port, endpoint)
            assert code == 200, (endpoint, code, body)
            assert body.get("state_valid") is False, (endpoint, body)
            if endpoint in law_endpoints:
                assert body.get("valid") is False, (endpoint, body)
            elif endpoint in other_store_endpoints:
                assert body.get("valid") is True, (endpoint, body)
            else:
                assert endpoint == "/admin/escalations" and "pending" in body

        # Missing testgen still returns 501.
        monkeypatch.setitem(sys.modules, "enforcer.testgen", None)
        code, body = _get(port, "/admin/laws/export-tests")
        assert code == 501 and body == {"error": "testgen_unavailable"}
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5)
