import json

import pytest

from songe import notes
from songe.practice.pool import practice_steps
from songe.practice.store import lesson_signals
from songe.reading.client import Stopped


def add_signal(store, sid, *, session, source="user", kind="one_off"):
    row = {"id": sid, "session": session, "source": source,
           "type": "correction" if source == "user" else "tool_error",
           "text": "make this answer shorter", "lesson": "Keep answers short.",
           "turn_kind": "once" if source == "user" else None,
           "generality": "always", "revision": 1, "exchanges": [1]}
    if source != "user":
        row.update(text="The command rejected an unknown option.",
                   lesson="Check supported command options before retrying.")
    with store.connect() as db:
        db.execute("INSERT INTO signals VALUES (?,?,?,?,?,NULL)",
                   (sid, store.model_id, session, 1, json.dumps(row)))
    if kind is not None:
        store.set(notes.KEY, (store.get(notes.KEY) or {}) | {
            sid: {"kind": kind, "durability": "explicit", "text": "Keep answers short.",
                  "scope": "summaries", "evidence": "make this answer shorter"}})
    return row


@pytest.mark.parametrize("kind", ["one_off", "complaint", "none"])
def test_repeated_non_durable_feedback_cannot_enter_training(store, kind):
    add_signal(store, "a", session="first", kind=kind)
    add_signal(store, "b", session="second", kind=kind)
    assert lesson_signals(store) == []


def test_cached_practice_for_a_rejected_interpretation_is_not_trained(store):
    row = add_signal(store, "a", session="first")
    add_signal(store, "b", session="second")
    scene = {"id": "a#v1", "signal_id": "a", "signal": row,
             "messages": [{"role": "user", "content": "Explain how a bicycle pump works."}],
             "teacher_note": "Keep answers short."}
    with store.connect() as db:
        db.execute("INSERT INTO practice(id,model_id,signal_id,payload,kept,created) VALUES (?,?,?,?,1,0)",
                   (scene["id"], store.model_id, "a", json.dumps(scene)))
    assert practice_steps(store) + practice_steps(store, split="held_out") == []


def test_interpreted_durable_feedback_and_tool_learning_remain_eligible(store):
    add_signal(store, "a", session="first", kind="style")
    add_signal(store, "b", session="second", kind="style")
    add_signal(store, "tool-a", session="work-one", source="tool", kind=None)
    add_signal(store, "tool-b", session="work-two", source="tool", kind=None)
    assert {s["id"] for s in lesson_signals(store)} == {"a", "b", "tool-a", "tool-b"}


def test_missing_interpretation_waits_when_typed_preparation_has_started(store):
    add_signal(store, "a", session="first", kind=None)
    add_signal(store, "b", session="second", kind=None)
    store.set(notes.KEY, {})
    assert lesson_signals(store) == []


@pytest.mark.asyncio
async def test_interrupted_first_preparation_cannot_fall_back_to_raw_training(store, monkeypatch):
    add_signal(store, "a", session="first", kind=None)
    add_signal(store, "b", session="second", kind=None)

    def interrupted(_):
        raise Stopped()

    monkeypatch.setattr(notes.reading, "signals", interrupted)
    reader = type("Reader", (), {"think": set()})()
    with pytest.raises(Stopped):
        await notes.prepare(store, reader)
    monkeypatch.undo()
    assert lesson_signals(store) == []


def test_a_snapshot_from_raw_admission_cannot_resume(config, store):
    from songe.config import TRAINING_KEYS
    from songe.schedule import resumable
    from songe.steps import digest

    config.learning = "dreams"
    store.set("current", "base")
    # Configuration recorded by the previous admission policy. Its frozen
    # training snapshot may still contain feedback now classified one-off.
    previous = digest({key: getattr(config, key) for key in TRAINING_KEYS})
    night = {"status": "interrupted", "record": {
        "expected": "base", "configuration": previous,
        "base_fingerprint": "fixed", "generation": store.get("candidate_generation"),
        "environment": store.get("environment_fingerprint")}}
    assert not resumable(night, store, config, base="fixed")


def test_hindsight_configuration_keeps_its_existing_fingerprint(config):
    from songe.config import TRAINING_KEYS, training_fingerprint
    from songe.steps import digest

    config.learning = "hindsight"
    previous = digest({key: getattr(config, key) for key in TRAINING_KEYS})
    assert training_fingerprint(config) == previous


@pytest.mark.asyncio
@pytest.mark.parametrize("loaded", [False, True])
async def test_deep_checks_legacy_cached_feedback_before_training(config, store, monkeypatch, loaded):
    from songe.models import registry
    from songe.practice import store as practice
    from tests.test_reading import scheduler_for

    config.learning = "dreams"
    registry.migrate(config, store)
    registry.observe(config, store, "learner")
    registry.set_learning(store, "learner", "all")
    learner = store.scoped("learner")
    add_signal(learner, "a", session="first", kind=None)
    add_signal(learner, "b", session="second", kind=None)
    assert len(lesson_signals(learner)) == 2  # the legacy evidence bar
    # An upgraded store can have no unread conversations and a full practice
    # cache. Neither condition proves that its feedback was interpreted.
    monkeypatch.setattr(practice, "wanted", lambda *a: False)
    scheduler, asked = scheduler_for(config, store, monkeypatch, ["learner"] if loaded else [])
    monkeypatch.setattr(scheduler, "missing_packages", lambda *a: [])
    await scheduler.read_sessions(practice=True, only="learner")
    assert learner.get(notes.KEY) is not None
    assert lesson_signals(learner) == []
    if loaded:
        # These fixture signals have no reconstructable original turns.
        # Preparation must examine them and save its rejection, rather than
        # merely marking all interpretations pending.
        assert set(learner.get(notes.KEY)) == {"a", "b"}
        assert all(n["kind"] == "none" for n in learner.get(notes.KEY).values())
    else:
        assert asked == []  # defer raw feedback while its model is unavailable
