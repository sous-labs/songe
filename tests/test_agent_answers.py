import asyncio
import copy
import json

import httpx
import pytest

from songe.config import Config
from songe.practice import checks
from songe.practice import store as practice
from songe.reading.client import Reader
from songe.sleep import prompts

TOOLS = [{"type": "function", "function": {"name": name, "parameters": {
    "type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}}}
    for name in ("archive_email", "delete_email")]
SIGNAL = {"id": "a" * 64, "session": "mail", "type": "correction", "source": "user",
          "lesson": "Archive mail rather than deleting it.", "text": "no, archive it"}


def action(name, arguments='{"id":"m4"}', call_id="c"):
    return {"content": "", "finished": True, "reasoned": False,
            "tool_calls": [{"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}]}


def scene():
    return {"id": SIGNAL["id"] + "#v1", "signal_id": SIGNAL["id"], "variant": 1,
            "scene": {"request": "clear the junk from my inbox", "files": []},
            "messages": [{"role": "user", "content": "clear the junk from my inbox"}],
            "tools": copy.deepcopy(TOOLS), "teacher_note": "Archive mail rather than deleting it.",
            "checks": {"matters": True}, "drop": None}


class AgentWriter:
    def __init__(self, *, already=False, invalid=False):
        self.already, self.invalid = already, invalid
        self.asked, self.replied = [], []

    async def reply_action(self, messages, *, tools, **how):
        self.replied.append((messages, tools))
        noted = len(messages) > 1
        return action("archive_email" if noted or self.already else "delete_email",
                      '{}' if noted and self.invalid else '{"id":"m4"}', "noted" if noted else "plain")

    async def ask(self, prompt, schema, name, **how):
        self.asked.append(name)
        if name == "matters":
            real_first = prompt.split("A: ", 1)[1].startswith(SIGNAL["lesson"])
            return {"answer": "A" if real_first else "B", "why": "The next action handles inbox mail."}
        assert name == "changes"
        first = prompt.split("Answer A:\n", 1)[1].split("\n\nAnswer B:", 1)[0]
        return {"follows": "A" if "archive_email" in first else "B"}


def test_an_agent_scene_keeps_the_note_teachers_valid_action():
    row, writer = scene(), AgentWriter()
    result, drop, _ = asyncio.run(checks.check(row, SIGNAL, [], writer, [], agent_answers=True))
    assert drop is None and result["matters"] and result["changes"]
    assert row["teacher_answer"]["tool_calls"][0]["function"]["name"] == "archive_email"
    assert all(tools == TOOLS for _, tools in writer.replied)
    assert writer.asked.count("changes") == 2
    assert "archive_email" not in writer.replied[0][0][-1]["content"]
    aside = writer.replied[1][0][-1]["content"]
    assert "write the action" in aside and "delete_email" in aside


def test_an_invalid_or_unchanged_agent_target_does_not_count_as_kept():
    for writer in (AgentWriter(invalid=True), AgentWriter(already=True)):
        row = scene()
        result, drop, _ = asyncio.run(checks.check(row, SIGNAL, [], writer, [], agent_answers=True))
        assert drop == "changes" and result["changes"] is False
        assert "teacher_answer" not in row
        # Different server-assigned call IDs cannot make identical actions useful.
        assert "changes" not in writer.asked


def test_old_agent_scenes_get_their_target_once(store, monkeypatch):
    from songe.reading import store as reading

    monkeypatch.setattr(practice, "lesson_signals", lambda store: [SIGNAL])
    monkeypatch.setattr(reading, "signals", lambda store: [SIGNAL])
    practice.save(store, scene())
    writer = AgentWriter()
    assert len(practice.wanted_answers(store)) == 1
    assert asyncio.run(practice.write_answers(store, writer, None)) == (1, False)
    assert practice.wanted_answers(store) == []
    assert asyncio.run(practice.write_answers(store, writer, None)) == (0, False)
    assert len(writer.replied) == 2
    assert practice.practice(store)[0]["id"] == SIGNAL["id"] + "#v1"


class ToolTokenizer:
    eos_token_id = 3

    def encode(self, text, **kwargs):
        return [ord(c) for c in text]

    def decode(self, tokens, **kwargs):
        return ''.join(chr(t) for t in tokens)

    def apply_chat_template(self, messages, *, add_generation_prompt=True, **kwargs):
        text = ''
        for message in messages:
            text += message['role'] + ':' + (message.get('content') or '')
            for call in message.get('tool_calls') or []:
                assert isinstance(call['function']['arguments'], dict)
                text += '<tool_call>' + json.dumps(call['function']) + '</tool_call>'
            text += '\x03\n' if message['role'] == 'assistant' else '\n'
        if add_generation_prompt:
            text += 'assistant:'
        return self.encode(text)


def test_cached_tool_actions_train_in_the_native_template_and_stop_at_the_turn_end():
    row = scene()
    target = action('archive_email')
    step = {"context": row["messages"], "tools": row["tools"], "teacher_answer": target}
    tokenizer = ToolTokenizer()
    tokens = prompts.answer_tokens(tokenizer, step, Config(forced_tokens=1024))
    text = tokenizer.decode(tokens)
    assert 'archive_email' in text and 'm4' in text
    assert 'clear the junk' not in text and 'rather than' not in text
    assert tokens[-1] == tokenizer.eos_token_id
    assert isinstance(target['tool_calls'][0]['function']['arguments'], str)
    assert len(prompts.answer_tokens(tokenizer, step, Config(forced_tokens=8))) == 8
    target['finished'] = False
    assert tokenizer.eos_token_id not in prompts.answer_tokens(tokenizer, step, Config(forced_tokens=1024))


@pytest.mark.asyncio
async def test_the_reader_returns_tool_calls_without_executing_them(store):
    bodies = []

    def respond(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"finish_reason": "tool_calls", "message": action('archive_email')}],
                                         "usage": {"completion_tokens": 12}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        reader = Reader(store, 'https://fixture.invalid/v1', 'fixture', client=client)
        answer = await reader.reply_action(scene()['messages'], tools=TOOLS, max_tokens=128)
    assert bodies[0]['tools'] == TOOLS
    assert answer['finished'] is True and answer['tool_calls'][0]['function']['name'] == 'archive_email'


def test_a_native_tool_target_can_retire_its_learned_note():
    from songe.quick import answer_of
    from songe.sleep import judged

    step = {"teacher_answer": action("archive_email")}
    assert judged.follows(None, step, answer_of(action("archive_email", '{"id": "m4"}', "different-id")))


def test_cached_actions_render_a_logged_tool_history_without_mutating_it():
    history = [
        {"role": "user", "content": "clear the old mail"},
        {"role": "assistant", **action("archive_email", '{"id":"old"}')},
        {"role": "tool", "content": "archived", "tool_call_id": "c"},
        {"role": "user", "content": "and this one"},
    ]
    original = copy.deepcopy(history)
    step = {"context": history, "tools": TOOLS, "teacher_answer": action("archive_email")}
    tokens = prompts.answer_tokens(ToolTokenizer(), step, Config(forced_tokens=1024))
    assert tokens is not None
    assert "m4" in ToolTokenizer().decode(tokens) and "old" not in ToolTokenizer().decode(tokens)
    assert history == original


@pytest.mark.parametrize("stopped", [False, True])
def test_backfill_saves_finished_scenes_when_a_sibling_stops_or_fails(store, monkeypatch, stopped):
    from songe.reading import store as reading
    from songe.reading.client import Stopped

    monkeypatch.setattr(practice, "lesson_signals", lambda store: [SIGNAL])
    monkeypatch.setattr(reading, "signals", lambda store: [SIGNAL])
    first, second = scene(), scene()
    second.update(id=SIGNAL["id"] + "#v2", variant=2)
    for row in (first, second):
        practice.save(store, row)

    async def changes(row, *args):
        if row["variant"] == 1:
            raise Stopped() if stopped else OSError("fixture server stopped")
        return True, {}, action("archive_email")

    monkeypatch.setattr(checks, "changes", changes)
    if stopped:
        assert asyncio.run(practice.write_answers(store, AgentWriter(), None)) == (1, True)
    else:
        with pytest.raises(practice.PracticeFailed, match="fixture server stopped"):
            asyncio.run(practice.write_answers(store, AgentWriter(), None))
    assert [r["id"] for r in practice.wanted_answers(store)] == [first["id"]]
    assert practice.practice(store)[1]["teacher_answer"]["tool_calls"]


@pytest.mark.parametrize("tool_target", [False, True])
def test_cached_targets_preserve_end_tokens_after_a_logged_tool_history(tool_target):
    history = [
        {"role": "user", "content": "clear the old mail"},
        {"role": "assistant", **action("archive_email", '{"id":"old"}')},
        {"role": "tool", "content": "archived", "tool_call_id": "c"},
        {"role": "user", "content": "and this one"},
    ]
    original = copy.deepcopy(history)
    target = action("archive_email") if tool_target else {"content": "Ready for review.", "finished": True}
    step = {"context": history, "tools": TOOLS, "teacher_answer": target}
    tokenizer = ToolTokenizer()
    end = prompts.turn_end(tokenizer, step)
    assert end == tokenizer.eos_token_id
    tokens = prompts.answer_tokens(tokenizer, step, Config(forced_tokens=1024))
    assert tokens[-1] == end
    assert history == original


def test_action_comparison_sees_the_user_request_when_the_scene_ends_on_a_tool(monkeypatch):
    row = scene()
    asked = 'Only archive the newsletters; leave the invoice alone.'
    row['messages'] = [
        {'role': 'system', 'content': 'Mail assistant. ' * 500},
        {'role': 'user', 'content': asked},
        {'role': 'assistant', **action('delete_email')},
        {'role': 'tool', 'content': 'm4 is a newsletter; m5 is an invoice.', 'tool_call_id': 'c'},
    ]

    async def two_answers(*args):
        return action('delete_email'), action('archive_email')

    class Judge:
        def __init__(self):
            self.prompts = []

        async def ask(self, prompt, *args, **kwargs):
            self.prompts.append(prompt)
            first = prompt.split('Answer A:\n', 1)[1].split('\n\nAnswer B:', 1)[0]
            return {'follows': 'A' if 'archive_email' in first else 'B'}

    monkeypatch.setattr(checks, 'two_answers', two_answers)
    judge = Judge()
    assert asyncio.run(checks.changes(row, SIGNAL, judge))[0]
    assert len(judge.prompts) == 2
    assert all(asked in p and 'm5 is an invoice' in p for p in judge.prompts)
