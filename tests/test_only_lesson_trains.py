"""A learner's only lesson trains even when the one-in-five share would hold
it out; with another lesson to train on, the share holds as before."""

from songe.practice import pool
from songe.practice.store import save


def lesson(i, hashed_out):
    """A signal id the one-in-five share holds out (or not)."""
    while pool.held_out(f"sig{i}") != hashed_out:
        i += 1
    return f"sig{i}", i + 1


def scene(store, signal, n):
    save(store, {"id": f"{signal}#v{n}", "signal_id": signal, "tools": [], "teacher_note": "note",
                 "messages": [{"role": "user", "content": f"scene {n}"}], "drop": None})


def test_the_only_lesson_trains_and_a_later_one_is_held_out(store):
    only, i = lesson(0, True)
    for n in range(1, 13):
        scene(store, only, n)
    # Held out whole it left nothing to train (live: 12 kept, 0 to train).
    assert pool.held_out(only)
    assert len(pool.practice_steps(store)) == 12
    assert pool.practice_steps(store, split="held_out") == []
    # A second lesson in the held-out share: there is one to train now, so it tests.
    later, _ = lesson(i, True)
    scene(store, later, 1)
    assert store.get(pool.RELEASED) == [only]
    assert {s["signal_id"] for s in pool.practice_steps(store, split="held_out")} >= {later}
    assert later not in {s["signal_id"] for s in pool.practice_steps(store)}


def test_a_lesson_is_not_released_when_another_trains(store):
    trains, i = lesson(0, False)
    scene(store, trains, 1)
    out, _ = lesson(i, True)
    scene(store, out, 1)
    assert store.get(pool.RELEASED) is None
    assert [s["signal_id"] for s in pool.practice_steps(store)] == [trains]
