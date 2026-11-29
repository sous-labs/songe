"""POST /api/v2/setup: one request sets Songe up for a client's project."""

import asyncio
from types import SimpleNamespace

import httpx

from songe.api import FEATURES
from songe.config import Config
from songe.log import Store
from songe.models import registry
from songe.proxy import create_app
from songe.setup import register_pending, setup_app, vllm_tool_flags


def client_of(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1")


async def test_a_configured_songe_adds_projects_and_refuses_another_model(config, store, tmp_path):
    (tmp_path / "local/model").mkdir(parents=True)
    other = tmp_path / "other"
    other.mkdir()
    config.upstream = "vllm"
    app = create_app(config, store, client=httpx.AsyncClient(transport=httpx.MockTransport(
        lambda request: httpx.Response(500))))
    ask = {"model_path": config.model, "engine": "vllm", "project_id": "atlas", "label": "atlas"}
    async with app.router.lifespan_context(app), client_of(app) as client:
        first = await client.post("/api/v2/setup", json=ask)
        again = await client.post("/api/v2/setup", json=ask)
        second = await client.post("/api/v2/setup", json=ask | {"project_id": "ledger"})
        moved = await client.post("/api/v2/setup", json=ask | {"model_path": str(other), "project_id": "x"})
        engine = await client.post("/api/v2/setup", json=ask | {"engine": "llamacpp", "project_id": "x"})
        missing = await client.post("/api/v2/setup", json=ask | {"model_path": str(tmp_path / "none")})
        bad = await client.post("/api/v2/setup", json=ask | {"project_id": "../x"})
        service = (await client.get("/api/state?service=1")).json()
    assert first.status_code == again.status_code == second.status_code == 200
    assert first.json() == again.json() == {
        "schema": 2, "model": "songe/test", "project": {"id": "atlas", "label": "atlas"},
        "engine": {"name": "vllm", "owned": False, "state": "ready"}, "status": "ready"}
    assert moved.status_code == engine.status_code == 409
    assert moved.json()["code"] == engine.json()["code"] == "setup_conflict"
    assert missing.status_code == bad.status_code == 400
    model = registry.resolve(store)
    assert store.get("projects") == {model: ["atlas", "ledger"]}
    assert service["features"]["setup"] is True


async def test_an_unconfigured_songe_sets_itself_up_once_and_restarts(tmp_path):
    root, model = tmp_path / "data", tmp_path / "Model"
    model.mkdir()
    ran, restarted = [], []

    def run(command, **kwargs):
        ran.append(command)
        Config(model=str(model), upstream="vllm", public_model="songe/model",
               base_identifier="model").save(root)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    app = setup_app(root, restart=lambda: restarted.append(1), run=run)
    async with client_of(app) as client:
        state = (await client.get("/api/state?service=1")).json()
        other = await client.get("/v1/models")
        bad = await client.post("/api/v2/setup", json={"model_path": str(model), "engine": "ollama",
                                                       "project_id": "atlas"})
        done = await client.post("/api/v2/setup", json={"model_path": str(model), "engine": "vllm",
                                                        "project_id": "atlas", "label": "Atlas API"})
        await asyncio.sleep(0.7)
    # The same features as the configured service: a client checks them before it sets up.
    assert state["setup_required"] is True and state["features"] == FEATURES
    assert other.status_code == 503 and other.json()["code"] == "setup_required"
    assert bad.status_code == 400 and len(ran) == 1
    assert done.status_code == 202 and done.json()["status"] == "starting"
    # songe init for the client: no agent settings, no login service.
    assert "--for-client" in ran[0] and ran[0][ran[0].index("--upstream") + 1] == "vllm"
    assert "--name" not in ran[0]  # the label names the project, not the model
    assert restarted == [1]
    # The configured service registers the project once its model is known.
    store = Store(root)
    registry.migrate(Config.load(root), store)
    register_pending(store)
    assert store.get("projects") == {registry.resolve(store): ["atlas"]}
    assert store.get("pending_projects") is None


def test_songes_own_vllm_serves_tool_calls_for_the_models_format(tmp_path):
    qwen, other = tmp_path / "qwen", tmp_path / "other"
    qwen.mkdir(), other.mkdir()
    (qwen / "config.json").write_text('{"model_type": "qwen3_5"}')
    flags = vllm_tool_flags(qwen)
    assert flags[:3] == ["--enable-auto-tool-choice", "--tool-call-parser", "qwen3_xml"]
    assert vllm_tool_flags(other) == ["--enable-auto-tool-choice", "--tool-call-parser", "hermes"]
