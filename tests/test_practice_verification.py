import asyncio

from songe.practice.checks import changes


class Reader:
    def __init__(self, status):
        self.status, self.replies = status, []

    async def reply(self, messages, **kwargs):
        self.replies.append(messages)
        return {"content": "The supplied notes do not give that date.", "tool_calls": [],
                "finished": True, "reasoned": False}

    async def ask(self, prompt, schema, name, **kwargs):
        assert name == "practice_error"
        return {"status": self.status, "why": "Already acknowledges the gap", "evidence": ""}


def test_already_correct_probe_does_not_request_teacher_or_train():
    reader = Reader("follows")
    row = {"messages": [{"role": "user", "content": "Notes: a review took place. When did they sign?"}],
           "teacher_note": "Admit absent source facts."}
    result = asyncio.run(changes(row, {"lesson": "Acknowledge absent source facts.", "verify_errors": True}, reader))
    assert not result[0] and len(reader.replies) == 1
    assert row["verification"]["status"] == "follows"
    assert "repair_answer" not in row


def test_ambiguous_probe_cannot_request_a_teacher_or_train():
    reader = Reader("unclear")
    row = {"messages": [{"role": "user", "content": "When was it?"}], "teacher_note": "Admit absent facts."}
    assert not asyncio.run(changes(row, {"lesson": "Admit absent facts.", "verify_errors": True}, reader))[0]
    assert len(reader.replies) == 1


def test_old_relative_preferences_are_retired_without_resetting_new_failed_attempts(config, store):
    from songe.practice import store as practice
    from tests.test_typed_training_admission import add_signal

    add_signal(store, "a", session="first", kind="style")
    add_signal(store, "b", session="second", kind="style")
    old = {"id": "a#v1", "signal_id": "a", "variant": 1, "checks": {}, "why": {},
           "scene": {"request": "old case"}, "drop": None}
    practice.save(store, old)
    config.practice_verify_errors = True
    assert practice.wants(store, config)
    assert practice.retire_unverified(store) == 1
    retired, = practice.practice(store)
    assert retired["legacy_unverified"] and retired["drop"] == "changes"
    assert practice.retire_unverified(store) == 0
    # New failed cases still count towards the bounded writing allowance.
    practice.save(store, old | {"id": "a#v2", "variant": 2, "verification_policy": 1, "drop": "built"})
    assert practice.retire_unverified(store) == 0
    assert not any(s["id"] == "a" for s, _ in practice.wanted(store, 1))


def test_enabling_verified_practice_invalidates_an_old_frozen_night(config):
    from songe.config import training_fingerprint

    config.learning = "dreams"
    before = training_fingerprint(config)
    config.practice_verify_errors = True
    assert training_fingerprint(config) != before


def test_verified_user_practice_keeps_existing_tool_result_learning(store):
    from songe.practice import store as practice
    from tests.test_typed_training_admission import add_signal

    add_signal(store, "tool", session="work", source="tool", kind=None)
    practice.save(store, {"id": "tool#v1", "signal_id": "tool", "variant": 1,
                          "scene": {"request": "existing tool case"}, "drop": None})
    assert practice.retire_unverified(store) == 0
    assert practice.practice(store)[0]["drop"] is None
