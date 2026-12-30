"""Taking over the user's own llama-server with their consent (upstream/handover.py)."""

import asyncio
import os
import socket
import subprocess
import sys
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

from songe.config import Config
from songe.upstream import handover

SERVER = """
import http.server, json, sys
port = int(sys.argv[sys.argv.index('--port') + 1])
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({'status': 'ok', 'data': []}).encode()
        self.send_response(200); self.send_header('content-type', 'application/json')
        self.end_headers(); self.wfile.write(body)
    def log_message(self, *a): pass
http.server.HTTPServer(('127.0.0.1', port), H).serve_forever()
"""

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX process handling")
# GitHub's macOS runners do not let one process read another's sockets
# (listening_server finds nothing there, while it does on a Mac and on Linux
# CI): the tests that start a real server run on Linux CI and locally.
real_process = pytest.mark.skipif(
    sys.platform == "darwin" and bool(os.environ.get("GITHUB_ACTIONS")),
    reason="macOS CI runners hide other processes' sockets",
)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(check, seconds=10):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if check():
            return True
        time.sleep(0.1)
    return False


REAL_POPEN = subprocess.Popen


@pytest.fixture
def users_server(tmp_path, monkeypatch):
    """A process named llama-server, started by "the user" in their own folder.

    Its argv[0] is a path named llama-server (what Songe recognises) while
    the real interpreter runs it: started through a symlink, a relocatable
    Python cannot always find its standard library (macOS CI). Songe starting
    the same command again (give_back, a failed takeover) is run the same way."""
    binary = tmp_path / "bin" / "llama-server"
    binary.parent.mkdir()
    binary.symlink_to(sys.executable)

    def popen(command, *args, **kwargs):
        if command and command[0] == str(binary):
            kwargs.setdefault("executable", sys.executable)
        return REAL_POPEN(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", popen)
    folder = tmp_path / "models"
    folder.mkdir()
    port = free_port()
    command = [str(binary), "-c", SERVER, "-m", "./model.gguf", "--port", str(port)]
    env = os.environ | {"USERS_OWN_SETTING": "kept"}
    log = tmp_path / "server.log"
    with log.open("wb") as out:
        process = popen(command, cwd=folder, env=env, start_new_session=True, stdout=out, stderr=subprocess.STDOUT)
    # A cold Python on a CI macOS runner took over 10 s to listen.
    assert wait_for(lambda: handover.port_taken(port), 60), (
        f"fake server exit={process.poll()}: {log.read_text(errors='replace')[-2000:]}"
    )
    yield SimpleNamespace(process=process, port=port, command=command, folder=folder)
    for p in [process]:
        if p.poll() is None:
            p.kill()
            p.wait()


@pytest.fixture
def config(tmp_path, users_server):
    return Config(
        upstream="llamacpp",
        upstream_url="http://127.0.0.1:1/v1",  # Songe's own copy, private port
        server_source_url=f"http://127.0.0.1:{users_server.port}/v1",
        server_owned=True,
        server_command=users_server.command,
    )


@real_process
def test_it_finds_the_users_server_as_they_started_it(config, users_server):
    found = handover.inspect(config)
    assert found.pid == users_server.process.pid
    assert found.command == users_server.command
    assert os.path.realpath(found.cwd) == os.path.realpath(users_server.folder)
    assert found.env["USERS_OWN_SETTING"] == "kept"
    assert found.blocker is None
    assert "USERS_OWN_SETTING" not in str(found.summary())  # never on the page


@real_process
def test_a_yes_stops_it_and_songe_runs_the_same_command_on_the_same_port(config, users_server, tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    store = SimpleStore()
    restarted = []
    result = asyncio.run(handover.take_over(config, store, root, restart_service=lambda: restarted.append(1)))
    assert result["state"] == "done" and restarted == [1]
    assert users_server.process.wait(10) is not None  # stopped, gracefully
    assert not handover.port_taken(users_server.port)  # free for Songe's copy
    saved = Config.load(root)
    assert saved.upstream_url == f"http://127.0.0.1:{users_server.port}/v1"
    assert saved.server_source_url == "" and saved.server_command == users_server.command
    assert os.path.realpath(saved.server_handover["cwd"]) == os.path.realpath(users_server.folder)
    env = root / handover.ENV_FILE
    assert oct(env.stat().st_mode & 0o777) == "0o600"
    assert handover.load_env(root)["USERS_OWN_SETTING"] == "kept"
    assert store.data["handover"]["state"] == "done"
    assert not handover.candidate(saved)  # asked once; never offered again

    # Uninstall gives it back: started again as it was.
    process = handover.give_back(saved, root, tmp_path / "back.log")
    try:
        assert wait_for(lambda: handover.port_taken(users_server.port), 60)
        assert process.args == users_server.command
    finally:
        process.kill()
        process.wait()


@real_process
def test_if_the_takeover_fails_the_users_server_is_started_again(config, users_server, tmp_path, monkeypatch):
    root = tmp_path / "data"
    root.mkdir()
    store = SimpleStore()

    def broken(*args):
        raise OSError("disk full")

    monkeypatch.setattr(handover, "taken_over", broken)
    result = asyncio.run(handover.take_over(config, store, root, restart_service=lambda: None))
    assert "started again" in result["error"]
    assert wait_for(lambda: handover.port_taken(users_server.port), 60)  # theirs again
    assert store.data["handover"]["state"] == "failed"
    assert Config.load(root).server_handover == {}
    found = handover.inspect(config)
    if found:
        os.kill(found.pid, 9)


@real_process
def test_nothing_is_stopped_while_a_request_is_answered(config, users_server, tmp_path):
    busy = SimpleNamespace(in_flight={"base": 1})
    result = asyncio.run(handover.take_over(config, SimpleStore(), tmp_path, busy, restart_service=lambda: None))
    assert "try again" in result["error"]
    assert users_server.process.poll() is None


@real_process
def test_the_offer_appears_only_while_a_dream_waits_for_memory(config, users_server):
    store = SimpleStore()
    handover._FOUND.update(at=0.0, value=None)
    assert handover.offer(config, store, "Will sleep when idle") is None
    offered = handover.offer(config, store, "Waiting for free memory: available=1 bytes")
    assert offered["state"] == "offered" and offered["server"] == "llama-server"
    assert offered["command"].endswith(f"--port {users_server.port}")
    store.set("handover_declined", 1.0)  # Not now: the Dream waits, saying why
    waiting = handover.offer(config, store, "Waiting for free memory")
    assert waiting["state"] == "declined" and waiting["server"] == "llama-server"
    assert handover.offer(config, store, "Will sleep when idle") is None
    handover.asked_again(store)  # a pressed Dream asks again
    assert handover.offer(config, store, "Waiting for free memory")["state"] == "offered"
    handover._FOUND.update(at=0.0, value=None)


class FakeProcess(SimpleNamespace):
    def ppid(self):
        return self.parent


@pytest.mark.parametrize("cgroup,reason,fix", [
    ("0::/system.slice/docker-" + "a" * 64 + ".scope\n", "container", "docker stop aaaaaaaaaaaa"),
    ("0::/system.slice/llama.service\n", "systemd", "sudo systemctl disable --now llama.service"),
    ("0::/user.slice/user-1000.slice/user@1000.service/app.slice/llama.service\n", "systemd",
     "systemctl --user disable --now llama.service"),
    ("0::/user.slice/user-1000.slice/session-3.scope\n", None, None),
])
def test_servers_that_would_come_back_or_are_not_songes_to_stop(tmp_path, cgroup, reason, fix):
    (tmp_path / "42").mkdir()
    (tmp_path / "42" / "cgroup").write_text(cgroup)
    main = lambda *a, **k: SimpleNamespace(stdout="42\n")  # noqa: E731 - the unit's own process
    why, how = handover.blocker(FakeProcess(pid=42, parent=7), None, run=main, proc=tmp_path)
    assert (reason is None and why is None) or reason in why
    assert how == fix


def test_a_launchd_job_is_named_with_the_command_that_stops_it(tmp_path, monkeypatch):
    monkeypatch.setattr(handover, "_darwin", lambda: True)
    listing = "PID\tStatus\tLabel\n42\t0\tcom.me.llama\n99\t0\tother\n"
    run = lambda *a, **k: SimpleNamespace(stdout=listing)  # noqa: E731
    why, how = handover.blocker(FakeProcess(pid=42, parent=1), None, run=run, proc=tmp_path)
    assert "launchd" in why and how.endswith("/com.me.llama")
    assert handover.blocker(FakeProcess(pid=43, parent=1), None, run=run, proc=tmp_path) == (None, None)


def test_another_users_server_is_theirs_to_stop(tmp_path):
    why, how = handover.blocker(FakeProcess(pid=5, parent=2), os.getuid() + 1, proc=tmp_path)
    assert "another user" in why and "process 5" in how


def test_songes_server_starts_where_and_as_the_user_started_theirs(tmp_path):
    from songe.upstream.supervisor import LlamaServer

    handover.save_env(tmp_path, {"USERS_OWN_SETTING": "kept"})
    config = Config(upstream="llamacpp", server_handover={"command": ["llama-server"], "cwd": str(tmp_path)})
    launch = LlamaServer(config, tmp_path).launch()
    assert launch == {"cwd": str(tmp_path), "env": {"USERS_OWN_SETTING": "kept"}}
    assert LlamaServer(replace(config, server_handover={}), tmp_path).launch() == {}


class SimpleStore:
    def __init__(self):
        self.data = {}

    def get(self, key, default=None):
        return self.data.get(key, default)

    def set(self, key, value):
        self.data[key] = value


def test_a_server_only_started_from_inside_a_service_is_the_users(tmp_path):
    """A CI runner or a terminal a service opened: systemd restarts the
    service's own process, not the server started from it."""
    (tmp_path / "42").mkdir()
    (tmp_path / "42" / "cgroup").write_text("0::/system.slice/actions.runner.service\n")
    runner = lambda *a, **k: SimpleNamespace(stdout="7\n")  # noqa: E731
    assert handover.blocker(FakeProcess(pid=42, parent=7), None, run=runner, proc=tmp_path) == (None, None)
