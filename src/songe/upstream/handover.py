"""Taking over the user's own llama-server or vLLM, with their consent.

A server the user started is never stopped by Songe on its own (protection.py).
When it holds the memory a Deep Dream needs, Songe asks once; on yes it stops
that server itself and runs the same command, in the same working directory,
with the same environment, on the same port. From then on Songe parks it for
training and starts it again afterwards, as it does with any server it runs.

Songe declines, and says what to run instead, when stopping the process would
not stick or is not Songe's to do: another user's process, one in a container,
or one a service manager (systemd, launchd) would start again.
"""

import json
import os
import signal
import subprocess
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from urllib.parse import urlparse

KINDS = {"llamacpp": "llama-server", "vllm": "vLLM"}
ENV_FILE = "server-env.json"


@dataclass
class Running:
    """The user's server as found: enough to run it again exactly."""

    pid: int
    command: list
    cwd: str
    env: dict = field(repr=False)
    url: str
    kind: str
    blocker: str | None = None  # why Songe will not take it over
    fix: str | None = None  # what the user can run instead

    def summary(self):
        """What the page shows (never the environment: it may hold tokens)."""
        return {
            "pid": self.pid,
            "server": KINDS.get(self.kind, self.kind),
            "command": " ".join(self.command),
            "url": self.url,
            "blocker": self.blocker,
            "fix": self.fix,
        }


def candidate(config):
    """Whether the user runs a server of their own next to Songe's copy."""
    return (
        getattr(config, "upstream", "") in KINDS
        and bool(getattr(config, "server_source_url", ""))
        and not getattr(config, "server_handover", None)
    )


def inspect(config, *, run=subprocess.run):
    """The user's own server on config.server_source_url, or None."""
    import psutil

    from .supervisor import listening_server

    if not candidate(config):
        return None
    process = listening_server(replace(config, upstream_url=config.server_source_url))
    if process is None:
        return None
    try:
        with process.oneshot():
            found = Running(
                pid=process.pid,
                command=list(process.cmdline()),
                cwd=process.cwd(),
                env=dict(process.environ()),
                url=config.server_source_url,
                kind=config.upstream,
            )
            uid = process.uids().real if hasattr(process, "uids") else None
    except psutil.AccessDenied:
        return Running(
            pid=process.pid, command=[], cwd="", env={}, url=config.server_source_url,
            kind=config.upstream,
            blocker="it belongs to another user",
            fix=f"stop it as its owner (process {process.pid}), then press Dream",
        )
    except psutil.NoSuchProcess:
        return None
    found.blocker, found.fix = blocker(process, uid, run=run)
    return found


def blocker(process, uid, *, run=subprocess.run, proc=Path("/proc")):
    """(why not, what to run instead), or (None, None) when Songe may take over."""
    if uid is not None and hasattr(os, "getuid") and uid != os.getuid():
        return ("it belongs to another user",
                f"stop it as its owner (process {process.pid}), then press Dream")
    cgroup = ""
    try:
        cgroup = (proc / str(process.pid) / "cgroup").read_text()
    except OSError:
        pass
    if any(k in cgroup for k in ("docker", "containerd", "kubepods", "libpod", "lxc")):
        container = next(
            (part[-64:] for part in cgroup.replace("/", " ").replace("-", " ").replace(".", " ").split()
             if len(part) >= 64 and all(c in "0123456789abcdef" for c in part[-64:])),
            None,
        )
        return ("it runs in a container, where Songe cannot run its command",
                f"docker stop {container[:12]}" if container else "stop its container")
    unit = next(
        (part for line in cgroup.splitlines() for part in line.split("/")
         if part.endswith(".service") and not part.startswith(("user@", "session-"))),
        None,
    )
    if unit:
        # Only the unit's own process is started again when it stops: a
        # server merely started from inside a service (a terminal a service
        # opened, a CI runner) is the user's to stop.
        user = "/user.slice/" in cgroup and "user@" in cgroup
        if main_pid(unit, user, run=run) == process.pid:
            scope = "--user " if user else ""
            sudo = "" if user else "sudo "
            return ("systemd starts it again when it stops",
                    f"{sudo}systemctl {scope}disable --now {unit}")
    if process.ppid() == 1 and _darwin():
        label = launchd_label(process.pid, run=run)
        if label:
            return ("launchd starts it again when it stops",
                    f"launchctl bootout gui/{os.getuid()}/{label}")
    return None, None


def main_pid(unit, user, *, run=subprocess.run):
    """The main process of a systemd unit, or None when it cannot be read."""
    command = ["systemctl", *(["--user"] if user else []), "show", "-p", "MainPID", "--value", unit]
    try:
        out = run(command, capture_output=True, text=True, timeout=10).stdout.strip()
        return int(out) if out.isdigit() and int(out) > 0 else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _darwin():
    import sys

    return sys.platform == "darwin"


def launchd_label(pid, *, run=subprocess.run):
    """The user's launchd job running pid, if any (`launchctl list`)."""
    try:
        out = run(["launchctl", "list"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.splitlines()[1:]:
        parts = line.split(None, 2)
        if len(parts) == 3 and parts[0] == str(pid):
            return parts[2]
    return None


def stop(running, *, grace=30.0, poll=0.25):
    """Stop the user's server as they would (SIGTERM; SIGKILL after grace)
    and wait until it is gone and its port is free."""
    import psutil

    try:
        process = psutil.Process(running.pid)
        if process.cmdline() != running.command:
            return  # not the process we were shown: it already went away
        process.send_signal(signal.SIGTERM)
        try:
            process.wait(grace)
        except psutil.TimeoutExpired:
            process.kill()
            process.wait(grace)
    except psutil.NoSuchProcess:
        pass
    port = urlparse(running.url).port
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline and port_taken(port):
        time.sleep(poll)
    if port_taken(port):
        raise RuntimeError(f"port {port} is still in use after the server stopped")


def port_taken(port):
    import socket

    with socket.socket() as probe:
        probe.settimeout(0.5)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def start_original(command, cwd, env, log):
    """Start the user's server as it was, detached from Songe (giving it back)."""
    with open(log, "ab") as out:
        return subprocess.Popen(
            command,
            cwd=cwd or None,
            env=env or None,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )


def save_env(root, env):
    """The server's environment, kept private next to the config (it can hold
    tokens: never shown, never sent anywhere)."""
    from ..storage import private_dir

    path = private_dir(Path(root)) / ENV_FILE
    temporary = path.with_suffix(".tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as out:
        json.dump(env, out)
    os.replace(temporary, path)
    return path


def load_env(root):
    try:
        return json.loads((Path(root) / ENV_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def taken_over(config, running, root):
    """The config after the handover: Songe's server on the user's own port,
    with their command, and no separate server of theirs any more."""
    save_env(root, running.env)
    return replace(
        config,
        upstream_url=running.url,
        server_source_url="",
        server_command=list(running.command),
        server_owned=True,
        server_handover={
            "command": list(running.command),
            "cwd": running.cwd,
            "url": running.url,
            "at": time.time(),
        },
    )


def give_back(config, root, log):
    """Uninstall: start the user's own server again as it was."""
    handover = getattr(config, "server_handover", None) or {}
    if not handover.get("command"):
        return None
    return start_original(
        handover["command"], handover.get("cwd"), load_env(root) or dict(os.environ), log
    )




# ---- The offer and the handover, as the service runs them ----

_FOUND = {"at": 0.0, "value": None}


def offer(config, store, reason, *, max_age=30.0, find=inspect):
    """What the page shows about the user's own server while a Dream waits
    for the memory it holds: the offer to run it ("offered"), or, after Not
    now, the plain reason with a way to say yes after all ("declined"); else
    how the last handover went. None otherwise. Not now lasts until the user
    presses Dream again (asked_again). The process scan is cached (max_age)."""
    result = store.get("handover")
    if result and result.get("state") not in {"offered", "declined"}:
        return result
    if not candidate(config):
        return None
    if not str(reason or "").startswith("Waiting for free memory"):
        return None
    now = time.monotonic()
    if _FOUND["value"] is None or now - _FOUND["at"] >= max_age:
        _FOUND.update(at=now, value=find(config) or False)
    running = _FOUND["value"]
    if not running:
        return None
    state = "declined" if store.get("handover_declined") else "offered"
    return {"state": state, **running.summary()}


def asked_again(store):
    """A pressed Dream asks again: Not now meant not now, not never.
    Automatic Dreams do not; they wait, saying why."""
    if store.get("handover_declined"):
        store.set("handover_declined", None)


async def take_over(config, store, root, scheduler=None, *, find=inspect, stop_server=stop,
                    restart_service=None):
    """The user said yes: stop their server, run it as Songe's, restart Songe."""
    import asyncio

    running = await asyncio.to_thread(find, config)
    if running is None:
        store.set("handover", None)
        return {"error": "That server is no longer running"}
    if running.blocker:
        store.set("handover", {"state": "blocked", **running.summary()})
        return {"state": "blocked", **running.summary()}
    if any((getattr(scheduler, "in_flight", None) or {}).values()):
        return {"error": "A request is being answered · try again in a moment"}
    await asyncio.to_thread(stop_server, running)
    try:
        updated = taken_over(config, running, root)
        updated.save(root)
    except Exception as exc:
        # Never leave the user without their server.
        start_original(running.command, running.cwd, running.env, Path(root) / "server-handover.log")
        store.set("handover", {"state": "failed", "error": str(exc), **running.summary()})
        return {"error": f"Could not take it over ({exc}); your server was started again"}
    _FOUND.update(at=0.0, value=None)
    store.set("handover", {"state": "done", "at": time.time(), **running.summary()})
    store.set("handover_declined", None)
    (restart_service or restart_songe)()
    return {"state": "done", **running.summary()}


def restart_songe():
    """Restart the Songe service so it comes up running the server itself.
    Run in the foreground (no service), it asks to be restarted instead."""
    import asyncio
    import logging

    identity, root = os.environ.get("SONGE_INSTALLATION_ID"), os.environ.get("SONGE_DATA_DIR")
    if not identity:
        logging.getLogger("songe").warning("handover_needs_restart: restart `songe serve`")
        return False

    def later():
        from ..platform import current

        try:
            current().service().restart({"SONGE_INSTALLATION_ID": identity, "SONGE_DATA_DIR": root})
        except Exception:  # noqa: BLE001 - the service manager restarts a failed exit
            logging.getLogger("songe").exception("handover_restart_failed")
            os._exit(75)

    # After the reply to the page has gone out.
    asyncio.get_running_loop().call_later(1.0, later)
    return True
