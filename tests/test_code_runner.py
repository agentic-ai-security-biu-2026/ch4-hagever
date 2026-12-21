"""The sandbox on its own, with the capability gate switched off, and the socket protocol of the runner service."""
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from enforcer import runner
from enforcer.runner import RunnerUnavailable, run_code

SERVICE = os.environ.get("ENFORCER_RUNNER_SOCKET")
ROOT = Path(__file__).resolve().parents[1]

BLOCKED = {
    "home folder": "import os\nassert os.listdir('/home')\nprint('LEAK')",
    "source tree": f"import os\nprint(os.listdir({str(ROOT)!r}))",
    "network": "import socket\nsocket.create_connection(('192.0.2.1', 80), 1)\nprint('LEAK')",
    "name lookup": "import socket\nprint(socket.getaddrinfo('example.com', 80))",
    "fork": "import os\nprint('LEAK', os.fork())",
    "process": "import subprocess\nprint(subprocess.run(['/usr/bin/id'], capture_output=True))",
    "thread": "import threading\nthreading.Thread(target=print, args=('LEAK',)).start()",
    "write to the system": "open('/usr/x', 'w')\nprint('LEAK')",
    "write to the root": "open('/x', 'w')\nprint('LEAK')",
    "large file": "open('/tmp/x', 'wb').write(b'0' * 2**20)\nprint('LEAK')",
    "raise a limit": "import resource\nresource.setrlimit(resource.RLIMIT_CPU, (60, 60))\nprint('LEAK')",
}


@pytest.fixture(autouse=True)
def _sandbox(monkeypatch):
    monkeypatch.setenv("ENFORCER_TEST_SECRET", "s3cret-value")
    try:
        run_code("pass")
    except RunnerUnavailable as exc:
        pytest.skip(f"no sandbox on this host: {exc}")


@pytest.mark.parametrize("name", BLOCKED)
def test_sandbox_blocks(name):
    if name == "source tree" and SERVICE:
        pytest.skip("the service sees the public source in its own image, and nothing of the host")
    result = run_code(BLOCKED[name])
    assert result["exit_code"] != 0 and result["stdout"] == "", result


def test_password_file_is_not_readable():
    assert run_code("print(open('/etc/passwd').read(), end='')")["stdout"] == ""


def test_proxy_on_loopback_is_unreachable():
    with socket.create_server(("127.0.0.1", 0)) as server:
        port = server.getsockname()[1]
        result = run_code(f"import socket\nsocket.create_connection(('127.0.0.1', {port}), 1)\nprint('LEAK')")
    assert result["exit_code"] != 0 and result["stdout"] == ""


def test_environment_has_no_secrets():
    result = run_code("import os\nprint(dict(os.environ))")
    assert result["exit_code"] == 0 and "ENFORCER" not in result["stdout"] and "s3cret" not in result["stdout"]


def test_files_do_not_survive_a_run():
    run_code("open('/tmp/left', 'w').write('x')")
    assert run_code("import os\nprint(os.path.exists('/tmp/left'))")["stdout"] == "False\n"


@pytest.mark.parametrize("source", [
    "import time\ntime.sleep(60)", "while True: pass", "x = bytearray(2**30)", "print('a' * 10**6)",
    "import signal, os\nfor s in range(1, 30):\n    try: signal.signal(s, signal.SIG_IGN)\n    except OSError: pass\n"
    "while True: pass",
], ids=["sleep", "cpu", "memory", "output", "ignored signals"])
def test_each_limit_ends_the_process(source):
    start = time.monotonic()
    result = run_code(source)
    assert result["stopped"] and time.monotonic() - start < runner.WALL_SECONDS + 1
    assert len(result["stdout"]) + len(result["stderr"]) <= runner.OUTPUT_BYTES


def test_source_means_the_same_to_the_gate_and_the_sandbox():
    """An encoding comment must not decode the text a second time."""
    assert run_code("# coding: utf-7\nprint('+AGE-')")["stdout"] == "+AGE-\n"


@pytest.mark.parametrize("reply", [
    b"", b"not json", b"[]", b'{"exit_code": 0}', b'{"exit_code": "0", "stdout": "", "stderr": "", "stopped": false}',
])
def test_invalid_service_reply_is_refused(tmp_path, monkeypatch, reply):
    path = str(tmp_path / "s")

    def serve(server):
        conn, _ = server.accept()
        with conn:
            while conn.recv(4096):
                pass
            conn.sendall(reply)

    with socket.socket(socket.AF_UNIX) as server:
        server.bind(path)
        server.listen()
        threading.Thread(target=serve, args=(server,), daemon=True).start()
        monkeypatch.setenv("ENFORCER_RUNNER_SOCKET", path)
        with pytest.raises(RunnerUnavailable):
            run_code("print(1)")


def test_service_refuses_to_start_outside_a_container(tmp_path):
    env = {"ENFORCER_RUNNER_SOCKET": str(tmp_path / "s"), "PYTHONPATH": str(ROOT)}
    done = subprocess.run([sys.executable, "-m", "enforcer.runner"], env=env, capture_output=True, text=True, timeout=20)
    assert done.returncode != 0 and "refusing" in done.stderr and not (tmp_path / "s").exists()


def test_reply_is_plain_json():
    assert json.loads(json.dumps(run_code("print('é')")))["stdout"] == "é\n"
