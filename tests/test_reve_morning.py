"""What a client's morning view reads: each note's evidence in the session
entries it sent, the learner's newest cycle, and the cycle a press is for."""

import httpx

from songe.models import registry
from songe.proxy import create_app
from tests.test_project_learner import MODEL, two_projects
from tests.test_session_entries import ASK, CALL, CORRECT, EXIT, HEADER, NAV, RESULT


class Scheduler:
    in_flight = {}
    reading_activity = {}
    active_model = None
    calibrating = False

    def __init__(self):
        self.pressed = []

    async def start(self):
        pass

    async def close(self):
        pass

    async def dream(self, model, kind):
        self.pressed.append(model)
        if len(self.pressed) > 1:
            return {"started": False, "already_running": True, "message": "A Deep Dream is already running · x"}
        return {"started": True, "message": "Dream started · reading"}


async def test_notes_name_their_entries_and_a_press_names_its_cycle(config, store):
    _, atlas, _ = two_projects(config, store)
    scheduler = Scheduler()
    app = create_app(config, store, client=httpx.AsyncClient(transport=httpx.MockTransport(
        lambda request: httpx.Response(500))), scheduler=scheduler)
    said = CORRECT | {"message": CORRECT["message"] | {"content": "Use pnpm in this project, not npm."}}
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
    ) as client:
        sent = (await client.post("/api/v2/session-entries", json={
            "schema": 2, "model": MODEL, "project": "atlas", "session": "s1",
            "entries": [HEADER, ASK, CALL, RESULT, EXIT, said, NAV]})).json()
        assert sent["accepted_ids"][-2:] == ["e4", "f3"]
        before = (await client.get(f"/api/state?model={MODEL}&project=atlas")).json()
        night = atlas.night(None, status="rejected")
        state = (await client.get(f"/api/state?model={MODEL}&project=atlas")).json()
        other = (await client.get(f"/api/state?model={MODEL}&project=ledger")).json()
        first = (await client.post("/api/control", json={
            "action": "dream", "kind": "deep", "model": MODEL, "project": "atlas"})).json()
        again = (await client.post("/api/control", json={
            "action": "dream", "kind": "deep", "model": MODEL, "project": "atlas"})).json()
    note = state["notes"][0]
    assert note["source_entries"] == ["e4"]
    assert "pnpm" in note["why"] and note["modified_at"]
    # The other project sent nothing: its note names no entry of atlas's.
    assert other["notes"][0]["source_entries"] == [] and other["notes"][0]["why"] is None
    # atlas's newest cycle: none, then its finished night; a press is for the next one.
    assert before["cycle"] is None and state["cycle"]["id"] == f"c-{night:04d}"
    assert first["cycle"] == again["cycle"] == f"c-{night + 1:04d}"
    assert first["already_running"] is False and again["already_running"] is True
    assert scheduler.pressed == [registry.learner_key(MODEL, "atlas")] * 2
