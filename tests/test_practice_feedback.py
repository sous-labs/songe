import asyncio

from songe.practice.store import like_messages


class Writer:
    def __init__(self):
        self.prompts = []

    async def ask(self, prompt, schema, name, **how):
        self.prompts.append(prompt)
        # A last-turn fragment does not contain the lesson or the failure.
        return {"messages": ["rota has N/D shifts; show each person's night total and flag heavy rotas"]}


def test_failure_evidence_reaches_the_writer_but_not_the_new_request():
    writer = Writer()
    focus = "Original request: count N across B:AF. Feedback: over12 red. Last check: both already correct."
    got = asyncio.run(like_messages(writer, {"messages": [{"role": "user", "content": "dates B to AF"}]},
                                   1, focus=focus))
    assert focus in writer.prompts[0]
    assert "over12 red" not in got[0]


def test_unselected_writer_does_not_receive_private_failure_evidence():
    writer = Writer()
    asyncio.run(like_messages(writer, {"messages": [{"role": "user", "content": "dates B to AF"}]}, 1))
    assert "Private evidence" not in writer.prompts[0]


def test_targeted_writer_keeps_the_unchanged_change_check(store, monkeypatch):
    from songe.practice import store as practice
    from tests.test_practice import CHAT_ITEMS, CHAT_REQUEST, CHAT_SIGNAL, ChatWriter

    monkeypatch.setattr(practice, "wanted", lambda store, per_signal: [(CHAT_SIGNAL, [1])])
    monkeypatch.setattr(practice, "source", lambda store, signal: (CHAT_REQUEST, CHAT_ITEMS))
    monkeypatch.setattr(practice, "answered", lambda store, signal: "old answer")
    writer = ChatWriter(plain="already follows", taught="already follows")
    asyncio.run(practice.write(store, writer, 1, target_failures=True))
    row, = practice.practice(store)
    assert row["drop"] == "changes" and row["why"]["changes"] == "same"
    assert "teacher_answer" not in row
    assert any("Private evidence" in p for p in writer.prompts)
    assert all("Private evidence" not in m["content"] for m in row["messages"])
