from songe.practice.reply_cases import eligible, render


def test_reply_cases_preserve_the_real_tool_wrapper_and_replace_only_case_data():
    request = {"tools": [{"type": "function", "function": {"name": "read_mail"}}], "messages": [
        {"role": "system", "content": "Help with mail."},
        {"role": "user", "content": "old task"},
        {"role": "assistant", "content": "old answer"},
        {"role": "user", "content": "summarize the original thread"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call-1", "function": {
            "name": "read_mail", "arguments": '{"id":"mail-1"}'}}]},
        {"role": "tool", "tool_call_id": "call-1", "content": "original body"}]}
    assert eligible(request, {"kind": "style"})
    messages = render(request, "what did the supplier change?", ["From: supplier\nPrice revised to 700."])
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool"]
    assert messages[2:] == [request["messages"][-2], request["messages"][-1] | {
        "content": "From: supplier\nPrice revised to 700."}]
    assert messages[1]["content"] == "what did the supplier change?"
    assert request["messages"][-1]["content"] == "original body"
    assert render(request, "new task", []) == []
    assert not eligible(request, {"kind": "one_off"})


def mail_request():
    return {"tools": [{"type": "function", "function": {"name": "read_email"}}], "messages": [
        {"role": "user", "content": "summarize this thread"},
        {"role": "assistant", "tool_calls": [{"id": "list", "function": {
            "name": "list_inbox", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "list", "content": "m1 | supplier | shipment"},
        {"role": "assistant", "tool_calls": [{"id": "read", "function": {
            "name": "read_email", "arguments": '{"id":"m1"}'}}]},
        {"role": "tool", "tool_call_id": "read", "content": "Shipment moved to Friday."}]}


def test_rewritten_inbox_must_bind_the_existing_read_ids():
    from songe.practice.reply_cases import binding_problems

    request = mail_request()
    assert not binding_problems(render(request, "shipment update?", ["m1 | supplier", "New body"]))
    assert binding_problems(render(request, "shipment update?", ["p1 | supplier", "New body"]))
    assert binding_problems(render(request, "shipment update?", ["m10 | supplier", "New body"]))
    assert binding_problems(render(request, "shipment update?", ["p1 | supplier | mentions m1", "New body"]))
    assert not binding_problems(render(request, "shipment update?", ['[{"id":"m1","subject":"shipment"}]', "New body"]))


def test_reply_batches_have_distinct_cache_keys_and_duplicate_full_states_fail(store, monkeypatch):
    import asyncio

    from songe.practice import reply_cases
    from songe.practice.store import practice

    prompts, checked = [], []

    class Reader:
        async def ask(self, prompt, *args, **kwargs):
            prompts.append(prompt)
            # Even a noncompliant writer returning repeats cannot fill the pool.
            return {"cases": [{"request": "shipment update?", "results": ["m1 | supplier", "New body"]}] * 2}

    async def check(row, *args):
        checked.append(row["problems"])
        return {}, "built" if row["problems"] else "changes", {}

    monkeypatch.setattr(reply_cases, "check", check)
    signal = {"id": "mail", "type": "correction", "source": "user", "lesson": "Three lines per mail."}
    asyncio.run(reply_cases.write(store, Reader(), signal, [1, 2, 3, 4], mail_request(), [], {}, ""))
    assert len(prompts) == len(set(prompts)) == 2
    assert sum("duplicate full request state" in problems for problems in checked) == 3
    assert len(practice(store)) == 4
    # A later round shares the same complete-state index.
    asyncio.run(reply_cases.write(store, Reader(), signal, [5], mail_request(), [], {}, ""))
    assert "duplicate full request state" in checked[-1]
