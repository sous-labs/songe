"""POST /api/v2/session-entries: a pi session's entries, kept once per project."""

import httpx

from songe.entries import facts
from songe.log import Store
from songe.models import registry
from songe.proxy import create_app

MODEL = "publisher/Model"


def message(eid, parent, role, content, **extra):
    return {"type": "message", "id": eid, "parentId": parent, "timestamp": "2026-11-29T10:00:00.000Z",
            "message": {"role": role, "content": content, "timestamp": 1, **extra}}


HEADER = {"type": "session", "version": 3, "id": "s1", "timestamp": "2026-11-29T10:00:00.000Z", "cwd": "/w/atlas"}
ASK = message("e1", None, "user", "run the api tests")
CALL = message("e2", "e1", "assistant", [{"type": "toolCall", "id": "call_1", "name": "bash",
                                          "arguments": {"command": "npm test"}}])
RESULT = message("e3", "e2", "toolResult", [{"type": "text", "text": "1 failed"}],
                 toolCallId="call_1", toolName="bash", isError=True)
CORRECT = message("e4", "e3", "user", "we use pnpm here, not npm")
EXIT = {"type": "custom", "id": "f1", "parentId": "e3", "timestamp": "2026-11-29T10:00:01.000Z",
        "customType": "reve.fact", "data": {"v": 1, "kind": "bash_outcome", "tool_call_id": "call_1",
                                            "command": "npm test", "exit_code": 1, "truncated": False,
                                            "status": "error"}}
WRITE = {"type": "custom", "id": "f2", "parentId": "e3", "timestamp": "2026-11-29T10:00:02.000Z",
         "customType": "reve.fact",
         "data": {"v": 1, "kind": "write_hash", "tool_call_id": "call_9", "tool": "edit", "path": "package.json",
                  "before": "a1", "after": "b2"}}
NAV = {"type": "custom", "id": "f3", "parentId": "e4", "timestamp": "2026-11-29T10:00:03.000Z",
       "customType": "reve.fact", "data": {"v": 1, "kind": "navigation", "old_leaf": "e4", "new_leaf": "e1",
                                           "common_ancestor": "e1"}}


async def test_entries_are_kept_once_and_wait_for_their_parents(config, store):
    registry.register(config, store, MODEL)
    registry.add_project(store, MODEL, "atlas")
    registry.add_project(store, MODEL, "ledger")
    app = create_app(config, store, client=httpx.AsyncClient(transport=httpx.MockTransport(
        lambda request: httpx.Response(500))))

    def send(entries, project="atlas", session="s1"):
        return client.post("/api/v2/session-entries", json={
            "schema": 2, "model": MODEL, "project": project, "session": session, "entries": entries})

    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
    ) as client:
        # A batch whose start is missing: what follows it waits.
        early = (await send([CORRECT, NAV])).json()
        first = (await send([HEADER, ASK, CALL, RESULT, EXIT, WRITE])).json()
        # Sent again after a lost reply, plus what waited: once each.
        again = (await send([HEADER, ASK, CALL, RESULT, EXIT, CORRECT, NAV])).json()
        changed = await send([ASK | {"message": {"role": "user", "content": "other", "timestamp": 1}}])
        other = (await send([ASK], project="ledger")).json()
        unknown = await send([ASK], project="ghost")
        future = (await send([HEADER | {"id": "s2", "version": 4}], session="s2")).json()
        big = await send([ASK] * 257)
    assert early == {"accepted_ids": [], "duplicate_ids": [],
                     "rejected": [{"id": "e4", "code": "parent_missing"}, {"id": "f3", "code": "parent_missing"}]}
    assert first["accepted_ids"] == ["s1", "e1", "e2", "e3", "f1"]
    # A write fact for a tool call never sent waits too.
    assert first["rejected"] == [{"id": "f2", "code": "fact_target_missing"}]
    assert again["accepted_ids"] == ["e4", "f3"]
    assert again["duplicate_ids"] == ["s1", "e1", "e2", "e3", "f1"] and again["rejected"] == []
    assert changed.status_code == 409 and changed.json()["code"] == "entry_conflict"
    assert changed.json()["conflict_ids"] == ["e1"]
    # Another project's learner keeps its own copy; an unknown project none.
    assert other["accepted_ids"] == ["e1"]
    assert unknown.status_code == 409 and unknown.json()["code"] == "unknown_project"
    assert future["rejected"] == [{"id": "s2", "code": "session_version"}]
    assert big.status_code == 400
    # Durable: a restarted service reads the same entries and facts.
    atlas = Store(store.root).scoped(MODEL, "atlas")
    with atlas.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM session_entries WHERE model_id=?",
                          (atlas.model_id,)).fetchone()[0] == 7
    assert facts(atlas) == [("bash_outcome", EXIT["data"]), ("navigation", NAV["data"])]
