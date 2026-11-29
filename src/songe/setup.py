"""One setup request, POST /api/v2/setup, for a client such as a coding agent
that runs Songe for its user.

The client names an existing model file or folder on this computer and an
engine Songe runs itself (vLLM, llama.cpp or mlx-lm). Songe configures itself
as `songe init` does, leaving agent settings and the login service alone,
and registers the client's project as a learner on that model. A Songe that
already serves that model on that engine only adds the project (no second
copy of the model is loaded); any other model or engine is a conflict.
"""

import asyncio
import os
import subprocess
import sys
from pathlib import Path

ENGINES = ("vllm", "llamacpp", "mlx")
FIELDS = {"model_path", "engine", "project_id", "label", "exclusive"}


class SetupConflict(RuntimeError):
    code = "setup_conflict"


def parse(payload):
    """(path, engine, project, label) of a setup request, or ValueError."""
    from .models.registry import valid_project

    if unknown := set(payload) - FIELDS:
        raise ValueError(f"Unknown setup fields: {', '.join(sorted(unknown))}")
    if not isinstance(payload.get("model_path"), str) or not payload["model_path"].strip():
        raise ValueError("model_path: a model file or folder on this computer")
    path = Path(payload["model_path"]).expanduser()
    if not path.exists():
        raise ValueError(f"model_path: nothing at {path}")
    engine = payload.get("engine")
    if engine not in ENGINES:
        raise ValueError("engine: vllm | llamacpp | mlx")
    if payload.get("exclusive", True) is not True:
        raise ValueError("exclusive: Songe runs the engine itself (true)")
    label = payload.get("label")
    if label is not None and not isinstance(label, str):
        raise ValueError("label: a short model name")
    return path.resolve(), engine, valid_project(payload.get("project_id")), label


def serves(config, path, engine):
    """Whether this configured Songe serves `path` on `engine`."""
    if config.upstream != engine:
        return False
    known = {config.model, (config.model_ref or {}).get("path")}
    return any(p and Path(p).expanduser().resolve() == path for p in known)


def answer(config, project, label, status):
    return {
        "schema": 2,
        "model": config.public_model,
        "project": {"id": project, "label": label or project},
        "engine": {"name": config.upstream, "owned": bool(config.server_owned), "state": status},
        "status": status,
    }


def add_to_configured(config, store, payload):
    """A configured Songe: the same model and engine add the project; anything
    else is refused (SetupConflict) and nothing changes."""
    from .models import registry

    path, engine, project, label = parse(payload)
    if not serves(config, path, engine):
        raise SetupConflict(
            f"Songe serves {config.model or config.public_model} on {config.upstream}"
            " · one model at a time"
        )
    model = store.get("primary_model") or registry.resolve(store)
    registry.add_project(store, model, project)
    return answer(config, project, label, "ready")


# vLLM answers a coding agent's tool calls only with a parser for the model's
# format (live: pi's first request, "auto tool choice requires
# --enable-auto-tool-choice and --tool-call-parser"). By config.json model_type.
TOOL_PARSERS = (("qwen3", "qwen3_xml", "qwen3"), ("inkling", "inkling", "inkling"))


def vllm_tool_flags(path):
    """The flags Songe's own vLLM needs to serve tool calls for these weights."""
    import json

    try:
        kind = json.loads((Path(path) / "config.json").read_text()).get("model_type") or ""
    except (OSError, ValueError):
        kind = ""
    for prefix, tools, reasoning in TOOL_PARSERS:
        if kind.startswith(prefix):
            return ["--enable-auto-tool-choice", "--tool-call-parser", tools, "--reasoning-parser", reasoning]
    return ["--enable-auto-tool-choice", "--tool-call-parser", "hermes"]


def init_command(root, path, engine):
    # The label names the client's project, not the model: the model keeps its own name.
    return [
        sys.executable, "-m", "songe", "--data-dir", str(root), "init", "--yes",
        "--for-client", "--model", str(path), "--upstream", engine,
    ]


def first_setup(root, payload, run=subprocess.run):
    """An unconfigured Songe: run `songe init` for this client, then keep the
    project to register once the configured service starts (pending_projects)."""
    from .config import Config
    from .log import Store

    path, engine, project, label = parse(payload)
    done = run(init_command(root, path, engine), capture_output=True, text=True)
    if done.returncode:
        why = (done.stderr or done.stdout or "").strip().splitlines()
        raise RuntimeError(why[-1] if why else f"songe init exited {done.returncode}")
    store = Store(root)
    store.set("pending_projects", [*(store.get("pending_projects") or []), project])
    return answer(Config.load(root), project, label, "starting")


def register_pending(store):
    """Projects a first setup asked for, registered once the model is."""
    from .models import registry

    pending = store.get("pending_projects") or []
    if not pending:
        return
    try:
        model = store.get("primary_model") or registry.resolve(store)
    except ValueError:
        return  # several models and none primary: wait for the client's next setup
    if not model:
        return
    for project in pending:
        registry.add_project(store, model, project)
    store.set("pending_projects", None)


def restart():
    """The service again, configured this time (same arguments)."""
    os.execv(sys.executable, [sys.executable, "-m", "songe", *sys.argv[1:]])


def setup_app(root, restart=restart, run=subprocess.run):
    """What `songe serve` runs before any setup: service state and the setup
    request only. After a setup it restarts as the configured service."""
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    from . import __version__
    from .api import FEATURES, guard, json_object

    lock = asyncio.Lock()

    async def state(request):
        if rejected := guard(request):
            return rejected
        return JSONResponse(
            {
                "schema": 1,
                "service_running": True,
                "configured": False,
                "setup_required": True,
                "model": None,
                "service_version": __version__,
                "features": dict(FEATURES),
            },
            headers={"Cache-Control": "no-store"},
        )

    async def setup(request):
        if rejected := guard(request, True):
            return rejected
        try:
            payload = await json_object(request)
            async with lock:
                result = await asyncio.to_thread(first_setup, root, payload, run)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, 400)
        except RuntimeError as exc:
            return JSONResponse({"error": str(exc), "code": "setup_failed"}, 409)
        asyncio.get_running_loop().call_later(0.5, restart)
        return JSONResponse(result, 202)

    async def unconfigured(request):
        return JSONResponse(
            {"error": "Songe is not set up · POST /api/v2/setup", "code": "setup_required"}, 503
        )

    return Starlette(
        routes=[
            Route("/api/state", state),
            Route("/api/v2/setup", setup, methods=["POST"]),
            Route("/{path:path}", unconfigured, methods=["GET", "POST", "PATCH"]),
        ]
    )
