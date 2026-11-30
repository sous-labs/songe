"""Two projects on one model (X-Songe-Project): each keeps its own notes,
versions, reading and Dreams; both are served by the same engine and base."""

import json

import httpx

from songe import quick
from songe.log import Store, config_learner
from songe.models import registry
from songe.proxy import create_app
from songe.reading import store as reading
from tests.test_proxy import Chunks
from tests.test_store import version

MODEL = "publisher/Model"


def add_signal(learner, sid, rule, session):
    payload = {"id": sid, "session": session, "type": "correction", "source": "user",
               "lesson": rule, "generality": "kind", "revision": 1, "text": rule}
    with learner.connect() as db:
        db.execute("INSERT INTO signals VALUES (?,?,?,?,?,NULL)",
                   (sid, learner.model_id, session, 1, json.dumps(payload)))


def two_projects(config, store):
    registry.register(config, store, MODEL)
    physical = store.scoped(MODEL)
    physical.add_version(version("base-m") | {"identifier": MODEL, "kind": "base"})
    physical.swap("base-m", None)
    atlas = store.scoped(registry.add_project(store, MODEL, "atlas"))
    ledger = store.scoped(registry.add_project(store, MODEL, "ledger"))
    add_signal(atlas, "a1", "Use pnpm in this project, not npm.", "sa")
    add_signal(ledger, "b1", "Use npm in this project, not pnpm.", "sb")
    quick.quick_dream(atlas, config, now=100.0)
    quick.quick_dream(ledger, config, now=100.0)
    # atlas has adopted an adapter; ledger still serves the original weights.
    atlas.add_version(version("night-7", 7) | {"identifier": "songe/model:night-7"})
    atlas.swap("night-7", atlas.get("current"))
    return physical, atlas, ledger


def test_each_project_has_its_own_learner_on_one_physical_model(config, store):
    physical, atlas, ledger = two_projects(config, store)
    assert (atlas.model_key, atlas.project) == (MODEL, "atlas")
    assert [n["text"] for n in quick.active(atlas)] == ["Use pnpm in this project, not npm."]
    assert [n["text"] for n in quick.active(ledger)] == ["Use npm in this project, not pnpm."]
    assert quick.active(physical) == []
    # Versions and undo pointers stay in their learner.
    assert {v["id"] for v in atlas.versions()} >= {"night-7"}
    assert "night-7" not in {v["id"] for v in ledger.versions() + physical.versions()}
    assert ledger.version()["identifier"] == physical.version()["identifier"] == MODEL
    assert atlas.get("previous") and not ledger.get("previous")
    # What the physical model measured (memory fit) is shared, not per project.
    physical.set("calibration", {"rows": [1]})
    assert atlas.get("calibration") == {"rows": [1]}
    atlas.set("auto_dream", False)
    assert physical.get("auto_dream") is None and ledger.get("auto_dream") is None
    # The scheduler sees three learners; each resolves the same physical config.
    ids = [row["id"] for row in registry.learners(store)]
    assert ids == [MODEL, f"{MODEL}@@atlas", f"{MODEL}@@ledger"]
    cfg = registry.model_config(config, store, f"{MODEL}@@atlas")
    assert (cfg.model_key, cfg.project, config_learner(cfg)) == (MODEL, "atlas", f"{MODEL}@@atlas")
    learners = registry.summaries(config, store, every_learner=True)
    assert [m["id"] for m in learners] == ids
    assert [m["id"] for m in registry.summaries(config, store)] == [MODEL]
    # A second registration changes nothing; a restart reads the same.
    assert registry.add_project(store, MODEL, "atlas") == f"{MODEL}@@atlas"
    again = Store(store.root).scoped(f"{MODEL}@@atlas")
    assert again.version()["id"] == "night-7"


async def test_requests_are_served_and_recorded_per_project(config, store, monkeypatch):
    from types import SimpleNamespace

    from songe.experience import refresh

    # The serving process rebuilds steps in a child; here, in-process below.
    monkeypatch.setattr("songe.memory.guarded_run", lambda *a, **k: SimpleNamespace(returncode=0))
    physical, atlas, ledger = two_projects(config, store)
    seen = []

    async def handler(request):
        seen.append((json.loads(request.content), dict(request.headers)))
        body = json.dumps({"id": "x", "model": "m", "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]}).encode()
        return httpx.Response(200, stream=Chunks([body]), headers={"content-type": "application/json"})

    upstream = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = create_app(config, store, client=upstream)

    def ask(text, project=None, session="s"):
        headers = {"x-session-affinity": session}
        if project:
            headers["x-songe-project"] = project
        return client.post("/v1/chat/completions", headers=headers, json={
            "model": MODEL, "messages": [{"role": "system", "content": "You code."},
                                         {"role": "user", "content": text}]})

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client,
    ):
        assert (await ask("add a test for the parser", "atlas", "s1")).status_code == 200
        assert (await ask("bump the lockfile", "ledger", "s2")).status_code == 200
        assert (await ask("what does this regex do", None, "s3")).status_code == 200
        bad = await ask("hi", "../etc", "s4")
        assert bad.status_code == 400 and bad.json()["error"]["code"] == "unknown_project"
        state = (await client.get(f"/api/state?model={MODEL}&project=atlas")).json()
        unknown = await client.post("/api/control", json={
            "action": "remove_lesson", "model": MODEL, "project": "ghost", "id": "x"})
        night = atlas.night(None, status="rejected")
        own = await client.get(f"/api/cycles/c-{night}?project=atlas")
        cross = await client.get(f"/api/cycles/c-{night}?project=ledger")
    await upstream.aclose()
    refresh(config, store)

    (a, a_headers), (b, b_headers), (c, c_headers) = seen
    system = [m["messages"][0]["content"] for m in (a, b, c)]
    # One engine, one base: atlas gets its adapter, ledger and the plain
    # request the base, each with only its own notes.
    assert (a["model"], b["model"], c["model"]) == ("songe/model:night-7", MODEL, MODEL)
    assert "pnpm in this project, not npm" in system[0] and "npm in this project, not pnpm" not in system[0]
    assert "npm in this project, not pnpm" in system[1] and "pnpm in this project, not npm" not in system[1]
    assert system[2] == "You code."
    assert all("x-songe-project" not in h for h in (a_headers, b_headers, c_headers))
    assert state["learner"]["project"] == "atlas"
    assert [v["id"] for v in state["learner"]["versions"] if v["current"]] == ["night-7"]
    assert [n["rule"] for n in state["notes"]] == ["Use pnpm in this project, not npm."]
    assert unknown.status_code == 409 and unknown.json()["code"] == "unknown_project"
    assert own.status_code == 200
    assert cross.status_code == 404 and cross.json()["code"] == "scope_mismatch"
    # Each request is recorded with its project; only that project's learner reads it.
    with store.connect() as db:
        projects = [r[0] for r in db.execute("SELECT project FROM exchanges ORDER BY id")]
    assert projects == ["atlas", "ledger", None]
    ids = lambda learner: sorted(i for _, found in reading.pending(learner) for i in found)  # noqa: E731
    assert len(ids(atlas)) == len(ids(ledger)) == len(ids(physical)) == 1
    assert len(set(ids(atlas) + ids(ledger) + ids(physical))) == 3
