"""Recorded in-scope replies must not be hidden by unrelated lesson wins."""
from collections import Counter

from songe.sleep import gate, judged, preservation, worker
from tests import test_dreams_cycle

dreams = test_dreams_cycle.dreams
REAL_CHOOSE_SCALE = gate.choose_scale


def states(n=4):
    return [{"id": f"keep{i}", "conversation": f"chat{i}", "preservation": True,
             "context": [{"role": "user", "content": "Source: project log. Budget: 80. What is the budget?"}],
             "hindsight": [], "tools": [], "teacher_answer": {"content": "80 (from: project log)", "finished": True}}
            for i in range(n)]


def test_preservation_losses_are_independent_of_new_lesson_wins():
    loss = [{"conversation": f"c{i}", "outcome": "loss", "by": "judge"} for i in range(4)]
    assert preservation.check(loss) is not None
    assert preservation.check(loss[:1]) is None
    assert preservation.check([r | {"conversation": "one"} for r in loss]) is None
    assert preservation.check([r | {"outcome": "tie", "by": "both"} for r in loss]) is None
    assert preservation.check([loss[0] | {"by": "unclear"}]) is not None


def test_the_preservation_question_checks_sources_and_the_full_client_context():
    step = states(1)[0]
    prompt = judged.prompt_for(step, {"text": "80", "tool_calls": []})
    assert step["context"][0]["content"] in prompt
    assert step["teacher_answer"]["content"] in prompt
    assert "source identifier" in prompt and "qualifications" in prompt
    assert "not whether the answer is long, complete" not in prompt


def test_native_gate_rejects_losses_even_when_every_new_lesson_moment_wins(dreams, monkeypatch):
    config, store = dreams
    monkeypatch.setattr(gate, "choose_scale", REAL_CHOOSE_SCALE)
    monkeypatch.setattr(preservation, "recorded", lambda *a, **kw: states())
    answered = []

    def answers(backend, journal, steps, name, check, **kw):
        answered.append((name, kw.get("notes", "")))
        return {s["id"]: {"text": "80", "tool_calls": [], "valid": True} for s in steps}

    monkeypatch.setattr(judged, "answers", answers)
    monkeypatch.setattr(judged, "learned_lessons", lambda *a, **kw: [])

    def verdicts(backend, journal, steps, before, after, name, check, **kw):
        return [{"id": s["id"], "conversation": s["conversation"], "by": "judge",
                 "outcome": "loss" if s.get("preservation") else "win"} for s in steps]

    monkeypatch.setattr(judged, "judge", verdicts)
    worker.run(config, store)
    record = store.nights()[-1]["record"]
    assert not any(row["accepted"] for row in record["scale_evaluations"].values()), "Adopted despite existing behavior losses"
    assert record["preservation"]
    assert ("preservation-before", "") in answered
    assert ("preservation-scale-1.0", "") in answered
    assert all("Existing behavior lost" in row["reason"] for row in record["scale_evaluations"].values())


def test_recorded_states_keep_wrappers_and_separate_whole_conversations(store, monkeypatch):
    from songe.reading import store as reading

    steps = []
    binding = f"{store.model_key}:base"
    for i in range(50):
        context = [{"role": "system", "content": "The client's exact instructions."},
                   {"role": "user", "content": "Notes supplied by the client: " + str(i) * 90}]
        text = f"Budget 80 (from: project log {i})"
        response = {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}
        exchange = store.record("/v1/chat/completions", {"messages": context}, response, binding=binding)
        steps.append({"id": str(i), "conversation": f"c{i // 3}", "source_id": exchange,
                      "context": context, "hindsight": [], "tools": [], "action": response["choices"][0]["message"]})
    monkeypatch.setattr(store, "active_steps", lambda: steps)
    monkeypatch.setattr(reading, "signals", lambda *a, **kw: [{"exchanges": {"1": steps[0]["source_id"]}}])
    checked, replay = preservation.recorded(store), preservation.recorded(store, checking=False)
    assert checked and replay
    assert len(checked) <= 8 and max(Counter(s["conversation"] for s in checked).values()) <= 2
    assert not {s["conversation"] for s in checked} & {s["conversation"] for s in replay}
    for s in checked + replay:
        original = steps[int(s["id"].removeprefix("preserve:"))]
        assert s["context"] == original["context"]
        assert s["teacher_answer"]["content"] == original["action"]["content"]
        assert s["source_id"] != steps[0]["source_id"]
    # A later Dream cannot teach or test replies from another served version.
    with store.connect() as db:
        db.execute("UPDATE exchanges SET binding='another-version'")
    assert preservation.recorded(store) == []


def test_recorded_selection_covers_cited_sources_before_unrelated_replies(store, monkeypatch):
    from songe.reading import store as reading

    steps = []
    for i in range(40):
        source = "[[shipment log]]\n# shipment log\nBudget80, deliveryFriday. " + "source detail " * 8
        context = [{"role": "user", "content": source + "What is the budget?"}]
        text = "80 (from: shipment log)" if i == 39 else "80."
        message = {"role": "assistant", "content": text}
        exchange = store.record("/v1/chat/completions", {"messages": context},
                                {"choices": [{"message": message, "finish_reason": "stop"}]},
                                binding=f"{store.model_key}:base")
        steps.append({"id": str(i), "conversation": "one", "source_id": exchange,
                      "context": context, "tools": [], "action": message})
    monkeypatch.setattr(store, "active_steps", lambda: steps)
    monkeypatch.setattr(reading, "signals", lambda *a, **kw: [])
    monkeypatch.setattr(preservation, "sessions", lambda _: {})
    monkeypatch.setattr(preservation, "for_check", lambda _: True)
    monkeypatch.setattr(preservation, "digest", lambda identity: identity)
    selected, = preservation.recorded(store, limit=1)
    assert selected["source_id"] == steps[-1]["source_id"]
    assert preservation.cited_source(selected)
    assert not preservation.cited_source(selected | {"context": [{"role": "assistant", "content": "[[shipment log]]"}]})
    assert not preservation.cited_source(selected | {"teacher_answer": {"content": "(from: another log)"}})


def test_old_note_titles_do_not_turn_a_later_unrelated_reply_into_preserved_qa():
    step = {"context": [{"role": "user", "content": "[[shipment log]] Budget80."},
                        {"role": "assistant", "content": "80."},
                        {"role": "user", "content": "Please use that citation format from now on."}],
            "teacher_answer": {"content": "Understood: (from: shipment log)"}}
    assert not preservation.cited_source(step)
