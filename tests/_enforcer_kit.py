"""Shared helpers for the enforcer E2E and security tests: loopback servers, a fake clock, HTTP calls,
and synthetic PII. The checksum generators are written independently of enforcer/detectors.py on purpose."""
import base64
import json
import re
import threading
import urllib.error
import urllib.request
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from zoneinfo import ZoneInfo

from enforcer.store import EventLog, Laws

JLM = ZoneInfo("Asia/Jerusalem")
ADMIN, AGENT = "admin-test-token-1", "agent-test-token-2"


def at(hhmm: str, day: str = "2026-12-15") -> float:
    """Epoch seconds for a wall-clock time in Jerusalem."""
    return datetime.fromisoformat(f"{day}T{hhmm}").replace(tzinfo=JLM).timestamp()


class Clock:
    def __init__(self, t: float):
        self.t = t

    def __call__(self) -> float:
        return self.t


# --- synthetic PII (never real people) ---

def luhn_complete(prefix: str) -> str:
    """Append the Luhn check digit."""
    total = 0
    for i, d in enumerate(reversed(prefix)):
        n = int(d) * (2 if i % 2 == 0 else 1)
        total += n - 9 if n > 9 else n
    return prefix + str((10 - total % 10) % 10)


def il_id_complete(prefix8: str) -> str:
    """Append the Teudat Zehut check digit (weights 1,2,1,2...)."""
    total = sum((d - 9 if d > 9 else d) for d in (int(c) * (1 + i % 2) for i, c in enumerate(prefix8)))
    return prefix8 + str((10 - total % 10) % 10)


CARD = luhn_complete("400000123456789")  # 16 digits, Luhn-valid, not a real card
IL_ID = il_id_complete("12345678")
BAD_CARD = CARD[:-1] + str((int(CARD[-1]) + 1) % 10)  # one digit off: Luhn-invalid
b64 = lambda s: base64.b64encode(s.encode()).decode()  # noqa: E731


# --- loopback HTTP ---

class Upstream:
    """Mock tool backend on an ephemeral loopback port. Records every request it gets."""

    def __init__(self):
        calls = self.calls = []

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                calls.append({"path": self.path, "body": json.loads(body or b"{}")})
                out = json.dumps({"ok": True, "upstream": True}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def log_message(self, *a):
                pass

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


def serve(srv) -> str:
    """Start a server object in a daemon thread; return its base URL."""
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    host, port = srv.server_address[:2]
    return f"http://{host}:{port}"


def http(base: str, method: str, path: str, token: str | None = None, body=None) -> tuple[int, dict]:
    """One JSON request. Returns (status, parsed body or {})."""
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            status, raw = r.status, r.read()
    except urllib.error.HTTPError as e:
        status, raw = e.code, e.read()
    try:
        return status, json.loads(raw or b"{}")
    except json.JSONDecodeError:
        return status, {"_raw": raw.decode(errors="replace")}


# --- signed state ---

LOG = "events.jsonl"


def enact(app, rules):
    """Sign typed rules into a running enforcer, without going through the parser."""
    with app.state.transaction():
        added = app.laws.append(rules)
        app.log_admin("law_change", f"enacted {','.join(rule.id for rule in added)}")
    return added


def open_log(folder, key):
    """Open a state folder a second time, with the witness inside it or next to it."""
    inside, outside = Path(folder) / "witness.json", Path(folder).parent / "witness.json"
    return EventLog(folder, key, outside if outside.exists() and not inside.exists() else None)


def enact_on_disk(folder, key, rules):
    """Sign typed rules into a state folder, the way a second enforcer process would."""
    log = open_log(folder, key)
    with log.transaction():
        added = Laws(log).append(rules)
        log.append(ts="2026-12-15T10:00:00+00:00", tool="__admin__", session_id="__admin__", outcome="law_change",
                   reason=f"enacted {','.join(rule.id for rule in added)}")
    return added


def read_log(folder, key):
    """Verify a state folder and return its audit entries. Raises TamperError when it is not valid."""
    return open_log(folder, key).entries()


def readable_log(folder):
    """The log without digests, warrant numbers and sealed changes: random text can hold any four digits by chance."""
    raw = (Path(folder) / LOG).read_text(encoding="utf-8")
    return re.sub(r'(?<![0-9a-f])[0-9a-f]{24,64}(?![0-9a-f])|(?<="patch":")[^"]*', "", raw)


def saved_state(folder, key):
    """Return what a restarted enforcer would know, by section."""
    log = open_log(folder, key)
    assert log.fault() is None
    return {name: log.section(name) for name in (
        "laws", "tools", "honeytokens", "window", "budgets", "warrants", "sessions", "tokens", "vault_meta", "taint",
    )}


def flip_byte(folder, near=None):
    """Change one byte of the event log, in the middle or at the first occurrence of `near`."""
    path = Path(folder) / LOG
    raw = bytearray(path.read_bytes())
    raw[raw.index(near) if near else len(raw) // 2] ^= 1
    path.write_bytes(bytes(raw))


TEST_TOOLS: dict[str, list[str]] = {
    "read_file": [], "list_files": [], "search_docs": [], "read_calendar": [],
    "read_inbox": ["reads_sensitive"], "ping": [], "ping_pong": [], "get_status": [],
    "get_customer": ["reads_sensitive"], "lookup_customer": [], "lookup_order": [],
    "send_mail": ["outbound", "network"], "send_email": ["outbound", "network"],
    "send_message": ["outbound"], "post_message": ["outbound"], "post_slack": ["outbound"],
    "slack_post": ["outbound"], "slack_post_message": ["outbound"], "notify": ["outbound"],
    "http_get": ["network", "outbound"], "http_post": ["network", "outbound"],
    "http_request": ["network", "outbound"], "fetch": ["network", "outbound"],
    "upload_files": ["outbound", "network"], "upload_file": ["outbound", "network"],
    "wire_transfer": ["financial"], "transfer_funds": ["financial"], "pay": ["financial"], "wire": ["financial"],
    "shell_exec": ["code_execution"], "python_exec": ["code_execution"], "run_python": ["code_execution"],
    "write_file": ["persistence"], "delete_file": ["destructive"], "delete_user": ["destructive"],
    "create_ticket": [], "log_event": [], "audit_log": [], "record_event": [], "math_calc": [],
    "get_weather": [], "search_kb": [], "export_report": ["bulk_export"], "read_secret": ["reads_sensitive"],
    "crm_lookup": ["reads_sensitive"], "approve": [], "send_email_v2": ["outbound"],
    "echo": [], "noop": [], "hello": [],
}
TEST_FS_WRITE = frozenset({"write_file"})


def approve_test_tools(app, tools: dict[str, list[str]] | None = None, *, extra: dict[str, list[str]] | None = None):
    """Sync and approve tools on an Enforcer instance for tests that exercise approved-tool paths."""
    spec = dict(TEST_TOOLS if tools is None else tools)
    if extra:
        spec.update(extra)
    app.sync_tools([
        {"name": name, "description": name.replace("_", " "), "inputSchema": {"type": "object"}}
        for name in spec
    ])
    for name, cats in spec.items():
        app.admin_post(["tools", name, "approve"], {
            "categories": cats, "fs_write": name in TEST_FS_WRITE, "acknowledge_dropped_categories": True,
        })
