"""A note becomes general only when two projects on the same model each asked
for it; until then it stays in its project."""

import json

from songe import quick
from songe.models import registry
from tests.test_store import version

MODEL = "publisher/Model"


def said(learner, sid, rule):
    payload = {"id": sid, "session": sid, "type": "correction", "source": "user", "lesson": rule,
               "generality": "always", "revision": 1, "text": rule, "turn_kind": "lasting"}
    with learner.connect() as db:
        db.execute("INSERT INTO signals VALUES (?,?,?,?,?,NULL)",
                   (sid, learner.model_id, sid, 1, json.dumps(payload)))


def test_a_wish_from_two_projects_is_served_in_every_project(config, store):
    registry.register(config, store, MODEL)
    store.scoped(MODEL).add_version(version("base-m") | {"kind": "base"})
    store.scoped(MODEL).swap("base-m", None)
    a, b, c = (store.scoped(registry.add_project(store, MODEL, p)) for p in ("atlas", "ledger", "notes"))
    said(a, "a1", "Write dates as YYYY-MM-DD.")
    said(a, "a2", "Use pnpm, never npm.")
    said(a, "a3", "Run ./scripts/check.sh before every commit.")
    quick.quick_dream(a, config, now=100.0)

    def texts(learner):
        return [n["text"] for n in quick.served(learner)]

    # One project only: nothing is shared.
    assert texts(b) == texts(c) == []
    said(b, "b1", "Write dates as YYYY-MM-DD.")
    said(b, "b2", "Run ./scripts/check.sh before every commit.")
    quick.quick_dream(b, config, now=100.0)
    # Two projects asked for the date format: every project gets it, once.
    # The script path belongs to each project and is never shared; pnpm stays atlas's.
    assert texts(c) == ["Write dates as YYYY-MM-DD."]
    assert sorted(texts(a)) == sorted(["Write dates as YYYY-MM-DD.", "Use pnpm, never npm.",
                                       "Run ./scripts/check.sh before every commit."])
    assert [g["projects"] for g in quick.general_notes(c)] == [["atlas", "ledger"]]
    # A project that removed it does not get it back; the model alone gets none.
    c.set(quick.KEY, quick.state(c) | {"removed": ["Write dates as YYYY-MM-DD."]})
    assert texts(c) == []
    assert quick.general_notes(store.scoped(MODEL)) == []
