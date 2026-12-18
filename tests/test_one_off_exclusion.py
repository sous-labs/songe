"""A one-off is never learned: not as a note, not as practice, not as replay,
however often it comes up. A standing correction said once is learned both
ways at once. One labelled corpus, every path."""

import json

from songe import quick
from songe.practice import pool
from songe.practice import store as practice

# (id, session, turn as reading judged it, generality, source, lesson, the user's words, learned?)
CORPUS = [
    ("pnpm", "s1", "lasting", "always", "user", "Use pnpm in this repo, never npm.",
     "no, we use pnpm in this repo, always pnpm here", True),
    ("short1", "s2", "once", "always", "user", "Keep answers under five lines.", "shorter pls", False),
    ("short2", "s3", "once", "always", "user", "Keep answers under five lines.", "too long again, shorter", False),
    ("short3", "s4", "once", "always", "user", "Keep answers under five lines.", "make it shorter", False),
    ("today", "s5", "once", "always", "user", "Skip the tests.", "skip the tests today, ci is down", False),
    ("vent", "s6", "reaction", "always", "user", "Be faster.", "ugh this is so slow", False),
    ("ask", "s7", "task", "kind", "user", "Add a retry to the fetch helper.", "now add a retry to fetch", False),
    ("file", "s8", "lasting", "task", "user", "Use tabs in Makefile.", "in this makefile use tabs", False),
    ("repair", "s9", None, "kind", "songe", "Activate the venv before running pytest.",
     "ModuleNotFoundError: No module named 'pytest'", True),
]


def load(store):
    for sid, session, turn, generality, source, lesson, text, _ in CORPUS:
        payload = {"id": sid, "session": session, "type": "correction" if source == "user" else "tool_error",
                   "source": source, "lesson": lesson, "generality": generality, "revision": 1, "text": text,
                   "exchanges": {"1": 1}, **({"turn_kind": turn} if turn else {})}
        with store.connect() as db:
            db.execute("INSERT INTO signals VALUES (?,?,?,?,?,NULL)",
                       (sid, store.model_id, session, 1, json.dumps(payload)))
        # A scene an earlier version wrote for each: only the learned ones train.
        with store.connect() as db:
            db.execute('INSERT INTO practice(id,model_id,signal_id,payload,kept,"drop",created) VALUES (?,?,?,?,1,NULL,0)',
                       (f"{sid}#v1", store.model_id, sid, json.dumps(
                           {"id": f"{sid}#v1", "signal_id": sid, "messages": [{"role": "user", "content": "x"}],
                            "teacher_note": "n"})))


def test_one_offs_are_excluded_on_every_path_and_a_standing_correction_is_learned_once(config, store):
    load(store)
    learned = sorted(c[0] for c in CORPUS if c[-1])
    notes = sorted(i for c in quick.candidates(store, 10, 1) for i in c["signals"])
    practised = sorted(s["id"] for s in practice.lesson_signals(store))
    wanted = sorted(s["id"] for s, _ in practice.wanted(store, 3))
    trained = sorted(s["signal_id"] for s in pool.practice_steps(store) + pool.practice_steps(store, split="held_out"))
    # Only the user's standing correction is a note; it and the verified tool
    # repair are practised; every one-off stays out, even said three times.
    assert notes == ["pnpm"]
    assert practised == wanted == trained == learned
    assert {c[0]: quick.excluded(next(s for s in quick.reading.signals(store) if s["id"] == c[0]))
            for c in CORPUS} == {
        "pnpm": None, "short1": "one_off", "short2": "one_off", "short3": "one_off", "today": "one_off",
        "vent": "not_a_wish", "ask": "not_a_wish", "file": "task_scoped", "repair": None}
    # Quick with the usual two-conversation bar still publishes nothing else.
    quick.quick_dream(store, config, now=100.0)
    assert [n["text"] for n in quick.active(store)] == ["Use pnpm in this repo, never npm."]
