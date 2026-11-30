import asyncio
import copy
import re

from songe.config import Config
from songe.practice import store as practice
from songe.reading import store as reading

SIGNAL = {"id": "b" * 64, "session": "notes", "type": "correction", "source": "user",
          "lesson": "Put the source title at the end of the answer.", "text": "source title at the end please",
          "exchanges": {"1": 1}}


def message(n=0):
    return (f"Context from the user's notes:\n\n[[museum - room {n}]]\n# museum - room {n}\n"
            f"- The violet badge is stored in cabinet {40+n}.\n- The cabinet key is held by the evening curator.\n\n"
            "---\n\nQuestion: where is the violet badge kept")


def request():
    return {"messages": [{"role": "system", "content": "Answer using the supplied source context."},
                         {"role": "user", "content": message()}]}


class ContextWriter:
    def __init__(self):
        self.asks, self.calls, self.number = [], [], 0

    async def ask(self, prompt, schema, name, **how):
        self.asks.append((name, prompt, how))
        if name == "dream":
            n = int(re.search(r"Write (\d+) new messages", prompt)[1])
            texts = [message(10+self.number+i) for i in range(n)]
            self.number += n
            return {"messages": texts}
        assert name == "changes"
        first = prompt.split("Answer A:\n", 1)[1].split("\n\nAnswer B:", 1)[0]
        return {"follows": "A" if "(from:" in first else "B"}

    async def reply(self, messages, **how):
        self.calls.append(copy.deepcopy(messages))
        source = next(m["content"] for m in messages if m["role"] == "user" and practice.has_source_context(m["content"]))
        title = re.search(r"\[\[(.*?)\]\]", source)[1]
        cabinet = re.search(r"cabinet (\d+)", source)[1]
        noted = "Not part of the conversation" in messages[-1]["content"]
        return {"content": f"The violet badge is in cabinet {cabinet}." + (f" (from: {title})" if noted else ""),
                "finished": True, "reasoned": False}


def setup(store, monkeypatch):
    monkeypatch.setattr(practice, "lesson_signals", lambda store: [SIGNAL])
    monkeypatch.setattr(reading, "signals", lambda store: [SIGNAL])
    monkeypatch.setattr(practice, "request_for", lambda store, signal: request())
    monkeypatch.setattr(practice, "source", lambda store, signal: (request(), []))


def test_source_dependent_messages_include_new_evidence_and_use_smaller_batches():
    writer = ContextWriter()
    rows = asyncio.run(practice.like_messages(writer, request(), 6))
    assert len(rows) == 6 and all(practice.has_source_context(t) for t in rows)
    prompts = [p for name,p,_ in writer.asks if name == "dream"]
    assert len(prompts) == 2 and "Write 4 new messages" in prompts[0] and "Write 2 new messages" in prompts[1]
    assert SIGNAL["lesson"] not in prompts[0] and "invented source excerpt" in prompts[0]
    assert "Do not copy real source facts" in prompts[0] and "same language" in prompts[0]
    assert "fully answerable" in prompts[0] and "does NOT state" in prompts[1]
    assert '"Context:" on its own line' in prompts[0] and '"Question:"' in prompts[0]


def test_contextless_new_scene_fails_before_any_teacher_query(store):
    class NoCalls:
        asks, calls = [], []

        async def reply(self, *args, **kwargs):
            raise AssertionError("Do not ask a teacher a source question without its source")

    writer = NoCalls()
    row = asyncio.run(practice.write_like(store, writer, SIGNAL, 1, request(), [], [], "where is my badge"))
    assert row["drop"] == "built" and row["checks"]["built"] is False
    assert not writer.calls and not writer.asks
    assert row["context_mode"] == "inline"


def test_a_complete_source_scene_keeps_the_teacher_answer_from_its_own_facts(store):
    writer = ContextWriter()
    row = asyncio.run(practice.write_like(store, writer, SIGNAL, 1, request(), [], [], message(7)))
    assert row["drop"] is None
    assert "cabinet 47" in row["teacher_answer"]["content"]
    assert "museum - room 7" in row["teacher_answer"]["content"]
    assert "museum - room 0" not in row["teacher_answer"]["content"]
    assert row["messages"][0] == request()["messages"][0]


def test_a_source_citation_in_the_question_is_rejected_before_teaching(store):
    class NoCalls:
        async def reply(self, *args, **kwargs):
            raise AssertionError("The question already contains the citation to be learned")

    row = asyncio.run(practice.write_like(store, NoCalls(), SIGNAL, 1, request(), [], [],
                                         message(7) + " (from: museum - room 7)"))
    assert row["drop"] == "built" and row["checks"]["built"] is False
    assert "source citation included in the question" in row["problems"]


def test_retired_legacy_attempts_get_one_bounded_retry_without_reusing_ids(store, monkeypatch):
    setup(store, monkeypatch)
    for variant in range(1,5):
        practice.save(store, {"id": SIGNAL["id"]+f"#v{variant}", "signal_id": SIGNAL["id"], "variant": variant,
                              "scene": {"request": "what badge did I choose"}, "messages": [{"role":"user","content":"what badge"}],
                              "teacher_note": SIGNAL["lesson"], "drop": None, "checks": {"built": True}})
    config = Config(practice_per_signal=4, practice_kept=3, practice_written_max=4, practice_contrast=0)
    assert practice.wanted(store,4,3,4) == []
    assert practice.wants(store,config)  # the old writer has exhausted its cap with invalid inputs
    assert practice.retire_contextless(store) == 4
    assert practice.wanted(store,4,3,4)[0][1] == [5,6,7,8]
    assert all(r["drop"] == "built" and r["legacy_missing_context"] for r in practice.practice(store))
    # Failed new-format rows still consume the new budget and are never refunded again.
    for variant in range(5,9):
        practice.save(store, {"id": SIGNAL["id"]+f"#v{variant}", "signal_id": SIGNAL["id"], "variant": variant,
                              "context_mode": "inline", "scene": {"request": "bare query"}, "drop": "built"})
    assert practice.retire_contextless(store) == 0
    assert practice.wanted(store,4,3,4) == []
    assert not practice.wants(store,config)


def test_context_detection_needs_an_excerpt_and_a_question():
    assert practice.has_source_context(message())
    assert not practice.has_source_context("what did my notes say")
    assert not practice.has_source_context("Context:\n\nQuestion: where is it")


def test_a_title_alone_is_not_source_evidence_but_a_short_fact_is():
    assert not practice.has_source_context("Context:\n[[a very long title with no source facts at all]]\n# a very long title\n\nQuestion: which colour")
    assert practice.has_source_context("Context:\n[[key]]\n# key\nCabinet: blue.\n\nQuestion: which colour")
    assert not practice.has_source_context(None)
