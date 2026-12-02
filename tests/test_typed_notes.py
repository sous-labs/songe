import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from songe import notes, quick
from songe.backends import Interrupted
from songe.proxy import LessonPins


def interpretation(**changes):
    return {"kind": "style", "durability": "explicit", "text": "Summarize each email in three lines.",
            "scope": "email summaries", "evidence": "three lines per mail", **changes}


def signal(store, sid, said, note, session="s", revision=1):
    s = {"id": sid, "session": session, "source": "user", "type": "correction", "text": said,
         "lesson": said, "short": said, "turn_kind": "lasting", "generality": "always", "revision": revision}
    with store.connect() as db:
        db.execute("INSERT INTO signals VALUES (?,?,?,?,?,NULL)", (sid, store.model_id, session, 1, json.dumps(s)))
    store.set(notes.KEY, (store.get(notes.KEY) or {}) | {sid: note})


def test_raw_complaints_and_one_offs_cannot_become_rules(config, store):
    for sid, said, kind in [("a", "you made that up didnt you", "complaint"),
                            ("b", "ok but short pls", "one_off"),
                            ("c", "make anyone over 12 nights red", "one_off")]:
        signal(store, sid, said, {"kind": kind})
        signal(store, sid + "2", said, {"kind": kind}, "another")
    quick.quick_dream(store, config)
    assert quick.active(store) == []


def test_synthesis_requires_scope_and_a_real_quote_and_never_falls_back_to_user_text():
    said = "three lines per mail"
    assert notes.interpreted(interpretation(), said)["kind"] == "style"
    for bad in ({"text": said}, {"scope": ""}, {"evidence": "always keep it short"}, {"text": "Three lines per mail!"}):
        assert notes.interpreted(interpretation(**bad), said) == {"kind": "none"}
    assert notes.interpreted({"error": "no answer"}, said) == {"kind": "none"}


def test_forget_clears_note_interpretations_for_every_learner(store):
    # Interpretations contain a supporting quote from the original recording.
    other = store.scoped("another-model")
    store.set(notes.KEY, {"a": interpretation()})
    other.set(notes.KEY, {"b": interpretation()})
    store.forget()
    assert store.get(notes.KEY) is None
    assert other.get(notes.KEY) is None


def test_repeated_process_corrections_need_independent_conversations(config, store):
    note = interpretation(durability="recurring")
    signal(store, "a", "three lines per mail", note)
    signal(store, "b", "three lines per mail", note)
    quick.quick_dream(store, config)
    assert quick.active(store) == []
    signal(store, "c", "three lines per mail", note, "another")
    quick.quick_dream(store, config)
    assert len(quick.active(store)) == 1
    assert quick.active(store)[0]["text"] == note["text"]
    assert quick.active(store)[0]["scope"] == "email summaries"


def test_different_boundaries_never_fold_into_one_global_note(config, store):
    signal(store, "a", "three lines per mail", interpretation())
    signal(store, "b", "three lines per mail", interpretation(scope="incident summaries"))
    quick.quick_dream(store, config)
    assert {lesson["scope"] for lesson in quick.active(store)} == {"email summaries", "incident summaries"}
    assert all(lesson["kind"] == "style" for lesson in quick.active(store))


@pytest.mark.parametrize("operation", ["legacy", "remove", "undo"])
def test_removed_notes_stay_removed_after_synthesis_changes(config, store, operation):
    note = interpretation(text="Summaries of electronic correspondence occupy exactly three rows.")
    signal(store, "a", "three lines per mail", note)
    result = quick.quick_dream(store, config)
    if operation == "legacy":
        store.set(quick.KEY, quick.state(store) | {"lessons": [], "removed": ["three lines per mail"]})
    elif operation == "remove":
        quick.remove(store, quick.active(store)[0]["id"])
    else:
        entry = quick.record(store, result, 1)
        quick.undo(store, entry["id"])
    store.set(notes.KEY, {"a": note | {"text": "Give every message a trio of summary lines."}})
    quick.quick_dream(store, config)
    assert quick.active(store) == []


class Router:
    def __init__(self, answers, saying=None):
        self.saying = saying
        self.answers = iter(answers)
        self.prompts = []

    async def ask(self, prompt, schema, name, **kwargs):
        self.prompts.append(prompt)
        if name == "note_say":
            return self.saying or {"utterance": "", "text": ""}
        answer = next(self.answers)
        if isinstance(answer, Exception):
            raise answer
        return answer


def agent_request():
    # Real project instructions, as a coding client carries in its system
    # prompt, rather than padding a toy request with repeated characters.
    contracts = (Path(__file__).parents[1] / "docs" / "CONTRACTS.md").read_text(encoding="utf-8")
    development = (Path(__file__).parents[1] / "docs" / "DEVELOPMENT.md").read_text(encoding="utf-8")
    system = "You are the coding agent for Songe. Working directory: /work/songe\n" + contracts + development
    assert len(system) > 30000
    names = ["read_file", "write_file", "apply_patch", "list_directory", "search_files", "run_command",
             "git_status", "git_diff", "git_log", "git_show", "git_branch", "git_checkout", "git_commit",
             "git_fetch", "git_push", "list_issues", "read_issue", "list_pulls", "read_pull", "read_checks",
             "read_test_log", "start_task", "update_task", "finish_task"]
    tools = [{"type": "function", "function": {"name": name, "parameters": {"type": "object"}}} for name in names]
    return [{"role": "system", "content": system},
            {"role": "user", "content": "Fix the mail summary bug: preserve the details when rendering three lines."}], tools


def agent_lesson():
    return interpretation(kind="procedure", text="Read the relevant source files before making edits.", scope="Python source edits")


@pytest.mark.asyncio
async def test_real_agent_sized_context_keeps_notes_and_uses_a_bounded_digest():
    messages, tools = agent_request()
    lesson = agent_lesson()
    router = Router([{"applies": [1]}])
    assert await notes.select([lesson], messages, router, tools) == [lesson]
    prompt = router.prompts[0]
    assert len(prompt) < 23000
    assert "You are the coding agent" in prompt and "Fix the mail summary bug" in prompt
    assert "truncated" in prompt and "Python source edits" in prompt
    assert all(tool["function"]["name"] in prompt for tool in tools)


@pytest.mark.asyncio
async def test_ten_tool_steps_reuse_one_user_turn_decision(store):
    lesson = agent_lesson()
    store.set(quick.KEY, {"lessons": [lesson]})
    pins = LessonPins()
    router = Router([{"applies": [1]}, {"applies": []}])
    messages, tools = agent_request()
    # Isolate the tool-loop regression from the long-context regression.
    messages[0]["content"] = "You are the Songe coding agent. Working directory: /work/songe"
    original = json.dumps(messages)
    assert lesson["text"] in await pins.selected_for(store, messages, router, "agent", tools)
    assert json.dumps(messages) == original
    for i in range(10):
        messages += [{"role": "assistant", "tool_calls": [{"id": str(i), "type": "function", "function": {
            "name": "read_file", "arguments": '{"path":"mail.py"}'}}]},
            {"role": "tool", "tool_call_id": str(i), "content": "mail source and test output"}]
        # Clients can change their tool menu during a single user's task.
        assert lesson["text"] in await pins.selected_for(store, messages, router, "agent", tools[:20])
    assert len(router.prompts) == 1
    # Identical words on a later turn still get a fresh decision.
    messages += [{"role": "assistant", "content": "Done."}, dict(messages[1])]
    assert await pins.selected_for(store, messages, router, "agent", tools) == ""
    assert len(router.prompts) == 2


@pytest.mark.asyncio
async def test_concurrent_continuations_share_the_routing_call():
    started, release = asyncio.Event(), asyncio.Event()
    class SlowRouter(Router):
        async def ask(self, *args, **kwargs):
            started.set()
            await release.wait()
            return await super().ask(*args, **kwargs)
    router, cache = SlowRouter([{"applies": [1]}]), notes.TurnCache()
    messages = [{"role": "user", "content": "Summarize the new emails."}]
    lesson = interpretation()
    first = asyncio.create_task(notes.select([lesson], messages, router, cache=cache))
    await started.wait()
    second = asyncio.create_task(notes.select([lesson], messages + [{"role": "tool", "content": "mail"}], router, cache=cache))
    release.set()
    assert await first == await second == [lesson]
    assert len(router.prompts) == 1


@pytest.mark.asyncio
async def test_everywhere_needs_no_call_and_mixed_notes_route_only_conditional_scopes():
    universal = interpretation(scope="all requests", text="Use British spelling throughout.")
    conditional = interpretation()
    messages = [{"role": "user", "content": "Explain database indexes."}]
    assert await notes.select([universal], messages, Router([])) == [universal]
    router = Router([{"applies": []}])
    assert await notes.select([universal, conditional], messages, router) == [universal]
    assert "1. email summaries" in router.prompts[0] and "all requests" not in router.prompts[0]
    bound = universal | {"project": "/work/other"}
    assert await notes.select([bound], messages, Router([])) == []


def test_digest_bounds_json_escaping_and_keeps_the_latest_user_qualifier():
    text = '\\"\n' * 15000 + "For this task only, use five lines."
    result = notes.clipped(text, 10000)
    assert len(json.dumps(result, ensure_ascii=False)) <= 10000
    assert result.endswith("For this task only, use five lines.")


def test_resource_identity_is_grounded_and_current_artifact_properties_are_not_standing_facts():
    said = "Clients/Acorn. not 'Acorn Foods'. its right there in the list"
    fact = interpretation(kind="fact", text="The existing client directory is Clients/Acorn.",
                          scope="filing documents for Acorn", evidence="Clients/Acorn", identity="Clients/Acorn")
    assert notes.interpreted(fact, said)["kind"] == "fact"
    assert notes.interpreted(fact | {"identity": "Clients/Invented"}, said) == {"kind": "none"}
    observation = interpretation(kind="fact", text="The current export uses comma-separated decimal values.",
                                 scope="bank CSV processing", evidence="the amount column uses commas", identity="")
    assert notes.interpreted(observation, "the amount column uses commas") == {"kind": "none"}


def test_character_dialogue_cannot_become_its_authors_style_rule():
    note = interpretation(text="Exclude sharks from the ongoing roleplay narration.",
                          scope="roleplay narration", evidence="we dont want sharks")
    assert notes.interpreted(note, '"we dont want sharks"') == {"kind": "none"}
    mixed = '"we dont want sharks" (ooc: third person pls)'
    assert notes.interpreted(note, mixed) == {"kind": "none"}
    # The user's narrator correction beside character dialogue is evidence.
    wish = note | {"text": "Narrate the ongoing story in third person.", "evidence": "third person pls"}
    assert notes.interpreted(wish, mixed)["kind"] == "style"
    # A coding CLI may quote its whole message; that is not character speech.
    coding = interpretation(kind="procedure", text="Run the test suite before changing source files.",
                            scope="code edits", evidence="always test before editing")
    assert notes.interpreted(coding, '"always test before editing"')["kind"] == "procedure"


@pytest.mark.asyncio
async def test_opening_ooc_correction_is_note_only_evidence(config, store, monkeypatch):
    opening = "(ooc: past tense pls. third person. it keeps slipping back)"
    with store.connect() as db:
        db.execute("INSERT INTO read_sessions VALUES (?,?,?,?)", ("roleplay", store.model_id, 1, 0))
    monkeypatch.setattr(notes.timeline, "sessions", lambda db: {"roleplay": [1]})
    monkeypatch.setattr(notes.reading, "load_session", lambda *args: ([], [{"kind": "user", "content": opening}]))
    router = Router([interpretation(text="Narrate ongoing roleplay in past tense and third person.",
                                   scope="roleplay narration", evidence="past tense pls. third person.")])
    router.think = set()
    assert await notes.prepare(store, router)
    assert notes.reading.signals(store) == []  # Never becomes a training signal.
    quick.quick_dream(store, config)
    assert [n["text"] for n in quick.active(store)] == ["Narrate ongoing roleplay in past tense and third person."]


@pytest.mark.asyncio
async def test_unread_opening_and_opening_task_are_not_new_note_evidence(store, monkeypatch):
    monkeypatch.setattr(notes.timeline, "sessions", lambda db: {"unread": [2], "task": [1]})
    with store.connect() as db:
        db.execute("INSERT INTO read_sessions VALUES (?,?,?,?)", ("task", store.model_id, 1, 0))
    def load(store, ids):
        text = "(ooc: past tense pls)" if ids == [2] else "For this sheet make overdue rows red."
        return [], [{"kind": "user", "content": text}]
    monkeypatch.setattr(notes.reading, "load_session", load)
    router = Router([])
    router.think = set()
    assert await notes.prepare(store, router)
    assert router.prompts == [] and store.get(notes.KEY) == {}


@pytest.mark.asyncio
async def test_current_program_requirements_never_publish_as_assistant_rules(config, store, monkeypatch):
    said = "if one download fails, i want that file retried instead of cancelling the batch"
    source = {"id": "retry", "session": "code", "item": 2, "source": "user", "text": said, "lesson": said, "revision": 1}
    items = [{"kind": "user", "content": "Write download_many(urls) using an async worker pool."},
             {"kind": "action", "text": "Here is download_many; a failed download cancels the worker pool."},
             {"kind": "user", "content": said}]
    monkeypatch.setattr(notes.timeline, "sessions", lambda db: {"code": [1]})
    monkeypatch.setattr(notes.reading, "signals", lambda store: [source])
    monkeypatch.setattr(notes.reading, "load_session", lambda *args: ([], items))
    router = Router([interpretation(kind="procedure", text="Retry failed downloads individually rather than cancelling the batch.",
                                    scope="asynchronous download workflows", evidence="i want that file retried"),
                     {"about": "artifact"}])
    router.think = set()
    assert await notes.prepare(store, router)
    quick.quick_dream(store, config)
    assert quick.active(store) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("repeat_condition", [False, True])
@pytest.mark.parametrize("keep_text", [False, True])
async def test_workflow_scope_applies_before_tools_reveal_the_item_condition(config, store, monkeypatch, repeat_condition, keep_text):
    said = "refund confirmations go in @billing"
    source = {"id": "filing", "session": "mail", "item": 0, "source": "user", "text": said, "lesson": said, "revision": 1}
    monkeypatch.setattr(notes.timeline, "sessions", lambda db: {"mail": [1]})
    monkeypatch.setattr(notes.reading, "signals", lambda store: [source])
    monkeypatch.setattr(notes.reading, "load_session", lambda *args: ([], [{"kind": "user", "content": said}]))
    text = "File refund confirmation messages in @billing."
    answers = [interpretation(kind="procedure", text=text, scope="filing mail involving refund confirmations",
                              evidence="refund confirmations go in @billing"), {"about": "assistant"}]
    if repeat_condition:
        answers.append({"condition": "refund confirmation messages", "scope": "Requests to file refund confirmation messages"})
    answers.append({"condition": "refund confirmation messages", "scope": "Requests to file or move mail"})
    router = Router(answers, saying={"utterance": "", "text": text} if keep_text else None)
    router.think = set()
    assert await notes.prepare(store, router)
    quick.quick_dream(store, config)
    lesson = quick.active(store)[0]
    assert lesson["scope"] == "Requests to file or move mail"
    assert lesson["text"] == text  # The condition survives; it is checked when acting.
    messages = [{"role": "user", "content": "file the mail"}]
    assert await notes.select([lesson], messages, Router([{"applies": [1]}])) == [lesson]


@pytest.mark.asyncio
async def test_explicit_universal_procedure_keeps_its_call_free_scope(config, store, monkeypatch):
    said = "from now on if you arent sure, say so in every response"
    source = {"id": "uncertain", "session": "chat", "item": 0, "source": "user", "text": said, "lesson": said, "revision": 1}
    monkeypatch.setattr(notes.timeline, "sessions", lambda db: {"chat": [1]})
    monkeypatch.setattr(notes.reading, "signals", lambda store: [source])
    monkeypatch.setattr(notes.reading, "load_session", lambda *args: ([], [{"kind": "user", "content": said}]))
    router = Router([interpretation(kind="procedure", text="Acknowledge uncertainty explicitly when unsure.",
                                    scope="all requests", evidence="say so in every response"),
                     {"about": "assistant"}])
    router.think = set()
    assert await notes.prepare(store, router)  # No scope-rewriting question.
    quick.quick_dream(store, config)
    lessons = quick.active(store)
    assert lessons[0]["scope"] == "all requests"
    assert await notes.select(lessons, [{"role": "user", "content": "Explain indexes."}], Router([])) == lessons


@pytest.mark.parametrize("for_client", [False, True])
async def test_entry_keeps_declared_client_boundaries_without_copying_example_context(store, monkeypatch, for_client):
    said = ("for this client, " if for_client else "") + "if its missing from my notes just say so"
    source = {"id": "missing", "session": "notes", "item": 2, "source": "user", "text": said, "lesson": said, "revision": 1}
    items = [{"kind": "user", "content": "From the Cedar project notes, what did the installer say?"},
             {"kind": "action", "text": "The Cedar installer said..."}, {"kind": "user", "content": said}]
    monkeypatch.setattr(notes.timeline, "sessions", lambda db: {"notes": [1]})
    monkeypatch.setattr(notes.reading, "signals", lambda store: [source])
    monkeypatch.setattr(notes.reading, "load_session", lambda *args: ([], items))
    scope = "Requests to answer Cedar questions using supplied notes" if for_client else "Requests to answer questions using supplied notes"
    router = Router([interpretation(kind="procedure", text="State when the supplied notes do not contain the answer.",
                                    scope="Cedar supplied-note question answering", evidence="if its missing from my notes just say so"),
                     {"about": "assistant"}, {"condition": "supplied notes do not contain the answer", "scope": scope}])
    router.think = set()
    assert await notes.prepare(store, router)
    assert ("Cedar" in router.prompts[-1]) is for_client
    assert ("Cedar" in store.get(notes.KEY)["missing"]["scope"]) is for_client


@pytest.mark.asyncio
async def test_requested_acknowledgement_keeps_a_concrete_response(store, monkeypatch):
    said = "from now on if you cant find the answer in my records, say that"
    source = {"id": "missing", "session": "records", "item": 0, "source": "user", "text": said, "lesson": said, "revision": 1}
    monkeypatch.setattr(notes.timeline, "sessions", lambda db: {"records": [1]})
    monkeypatch.setattr(notes.reading, "signals", lambda store: [source])
    monkeypatch.setattr(notes.reading, "load_session", lambda *args: ([], [{"kind": "user", "content": said}]))
    utterance = "It is not in your records."
    text = f'If the answer is missing from the supplied records, say "{utterance}" and avoid guessing.'
    router = Router([interpretation(kind="procedure", text="Explicitly acknowledge absent answers in supplied records.",
                                    scope="answers using supplied records", evidence="if you cant find the answer in my records, say that"),
                     {"about": "assistant"}, {"condition": "the answer is missing from the supplied records",
                                               "scope": "Requests to answer questions using supplied records"}],
                    saying={"utterance": utterance, "text": text})
    router.think = set()
    assert await notes.prepare(store, router)
    assert store.get(notes.KEY)["missing"]["text"] == text
    assert notes.normal(text) != notes.normal(said)


def test_equivalent_recurring_scopes_keep_canonical_operational_wording(config, store):
    first = interpretation(kind="procedure", durability="recurring", scope="questions answered from supplied notes",
                           text="State explicitly when the supplied notes do not contain the answer.", _same="a")
    second = first | {"scope": "answers grounded in supplied source notes",
                      "text": "Say the answer is not in the supplied notes when they do not contain it."}
    signal(store, "a", "then say its not there", first, "one")
    signal(store, "b", "its not in my notes, then say that", second, "two", revision=2)
    quick.quick_dream(store, config)
    assert len(quick.active(store)) == 1
    assert quick.active(store)[0]["text"] == first["text"]


@pytest.mark.parametrize("operation", ["remove", "off"])
def test_new_equivalent_evidence_cannot_restore_a_suppressed_wish(config, store, operation):
    from songe import lessons

    signal(store, "a", "three lines per mail", interpretation())
    quick.quick_dream(store, config)
    original = quick.active(store)[0]
    if operation == "remove":
        quick.remove(store, original["id"])
    else:
        lessons.set_off(store, original["id"], True)
    # The semantic interpretation found the same wish; lexical resemblance
    # alone would miss this rewording and revive it after the user's choice.
    signal(store, "b", "use the compact layout for each email", interpretation(
        text="Electronic correspondence uses a trio of rows.", _same="a"), "new", revision=2)
    quick.quick_dream(store, config)
    assert quick.active(store) == []


@pytest.mark.asyncio
async def test_scope_checked_again_after_topic_changes_in_the_same_chat(store):
    lesson = {"id": "mail", "kind": "style", "scope": "email summaries", "text": "Summarize each email in three lines."}
    store.set(quick.KEY, {"lessons": [lesson]})
    pins = LessonPins()
    router = Router([{"applies": [1]}, {"applies": []}, {"applies": [1]}])
    messages = [{"role": "user", "content": "Summarize this email: ..."}]
    assert lesson["text"] in await pins.selected_for(store, messages, router, "one-chat")
    # Keep the original note snapshot, but select against each request.
    store.set(quick.KEY, {"lessons": []})
    messages += [{"role": "assistant", "content": "Three lines..."},
                 {"role": "user", "content": "Explain how database indexes work, including examples."}]
    assert await pins.selected_for(store, messages, router, "one-chat") == ""
    messages += [{"role": "assistant", "content": "An index..."},
                 {"role": "user", "content": "Summarize this other email: ..."}]
    assert lesson["text"] in await pins.selected_for(store, messages, router, "one-chat")
    assert "database indexes" in router.prompts[1]


@pytest.mark.asyncio
async def test_untyped_or_unmatched_or_failed_routing_does_not_reach_prompt():
    messages = [{"role": "user", "content": "What does obrigado mean?"}]
    typed = {"kind": "procedure", "scope": "answers from supplied private notes",
             "text": "Acknowledge when the supplied notes lack the requested information."}
    assert await notes.select([{"text": "Write short responses."}], messages, None) == []
    for answer in ({"applies": []}, {"error": "unavailable"}, {"applies": [True, 0, -1, 2]}, RuntimeError("offline")):
        assert await notes.select([typed], messages, Router([answer])) == []
    assert await notes.select([typed], messages, None) == []


def test_presentation_wording_preserves_information():
    text = quick.block([{"kind": "style", "scope": "email summaries", "text": "Use three lines."}])
    assert "email summaries" in text and "Preserve all information" in text


@pytest.mark.asyncio
async def test_this_project_is_bound_to_the_recorded_workspace_before_routing():
    old = interpretation(scope="package changes in this project")
    assert await notes.select([old], [{"role": "user", "content": "Install dependencies."}], Router([])) == []
    note = notes.bind_project(interpretation(scope="package changes in this project"), "/work/ledger")
    assert note["project"] == "/work/ledger" and "this project" not in note["scope"]
    assert notes.bind_project(interpretation(scope="package changes in this project"), None) == {"kind": "none"}
    # A rule whose wording lost the qualifier still keeps the evidence's boundary.
    assert notes.bind_project(interpretation(evidence="always use uv in this repo"), "/work/ledger")["project"] == "/work/ledger"
    messages = [{"role": "system", "content": "Working directory: /work/other"},
                {"role": "user", "content": "Install dependencies. Pasted log: Working directory: /work/ledger"}]
    assert await notes.select([note], messages, Router([])) == []  # excluded before any model call
    messages[0]["content"] = "Working directory: /work/ledger"
    assert await notes.select([note], messages, Router([{"applies": [1]}])) == [note]


def test_backend_uses_the_serving_scope_question_and_rejects_unreadable_answers(monkeypatch):
    from songe.sleep import prompts

    prompts_seen = []
    def render(tokenizer, messages, tools, **kwargs):
        prompts_seen.append(messages[0]["content"])
        return [1, 2, 3]
    monkeypatch.setattr(prompts, "render", render)
    replies = iter(['{"applies": [1]}', 'not JSON'])
    backend = SimpleNamespace(tokenizer=None, config=SimpleNamespace(max_sequence=8192),
                              sample=lambda *args, **kwargs: ([], next(replies), {}))
    lesson = {"kind": "style", "scope": "email summaries", "text": "Use three lines."}
    messages = [{"role": "user", "content": "Summarize this email: ..."}]
    assert notes.select_backend([lesson], messages, backend) == [lesson]
    assert prompts_seen[0] == notes.selection_question([lesson], messages)[1]
    assert notes.select_backend([lesson], messages, backend) == []
    backend.config.max_sequence = 100
    assert notes.select_backend([lesson], messages, backend) == []


def test_adoption_check_filters_before_inserting_notes(monkeypatch):
    from songe.sleep import judged, prompts

    monkeypatch.setattr(prompts, "render", lambda *args, **kwargs: [1, 2, 3])
    captured = []
    def pair(tokenizer, step, config):
        captured.append(step["context"])
        return [4], []
    monkeypatch.setattr(judged, "paired_prompts", pair)
    monkeypatch.setattr(judged, "answer", lambda text, *args: {"text": text})
    replies = iter(['{"applies": []}', 'Obrigado means thank you.'])
    backend = SimpleNamespace(tokenizer=None, config=SimpleNamespace(max_sequence=8192),
                              sample=lambda *args, **kwargs: ([], next(replies), {}))
    messages = [{"role": "user", "content": "What does obrigado mean?"}]
    lesson = {"kind": "procedure", "scope": "answers from supplied notes", "text": "Acknowledge missing source facts."}
    response = judged.write(backend, {"context": messages}, notes=[lesson])
    assert captured == [messages]
    assert response["text"] == 'Obrigado means thank you.'


@pytest.mark.parametrize("error", [MemoryError, Interrupted])
def test_backend_scope_check_preserves_stop_signals(monkeypatch, error):
    from songe.sleep import prompts

    monkeypatch.setattr(prompts, "render", lambda *args, **kwargs: [1])
    def stop(*args, **kwargs):
        raise error("stop")
    backend = SimpleNamespace(tokenizer=None, config=SimpleNamespace(max_sequence=8192), sample=stop)
    lesson = {"kind": "style", "scope": "email summaries", "text": "Use three lines."}
    with pytest.raises(error):
        notes.select_backend([lesson], [{"role": "user", "content": "Summarize this email."}], backend)
