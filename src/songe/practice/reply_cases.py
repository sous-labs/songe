"""Vary source results at a recorded agent reply point, without running tools."""

import asyncio
import copy
import hashlib
import json
import re

from . import prompts
from .checks import check

SCHEMA = {"type": "object", "properties": {"cases": {"type": "array", "items": {
    "type": "object", "properties": {"request": {"type": "string"},
    "results": {"type": "array", "items": {"type": "string"}}},
    "required": ["request", "results"], "additionalProperties": False}}},
    "required": ["cases"], "additionalProperties": False}


def template(request):
    messages = request.get("messages") or []
    latest = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
    if latest < 0 or not messages or messages[-1].get("role") != "tool":
        return []
    prefix = [m for m in messages[:latest] if m.get("role") in {"system", "developer"}]
    return copy.deepcopy(prefix + messages[latest:])


def eligible(request, note):
    return note.get("kind") == "style" and bool(request.get("tools")) and bool(template(request))


def render(request, question, results):
    messages = template(request)
    positions = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    if not question or len(results) != len(positions) or not all(isinstance(s, str) and s.strip() for s in results):
        return []
    user = next(m for m in messages if m.get("role") == "user")
    user["content"] = question
    for i, text in zip(positions, results, strict=True):
        messages[i]["content"] = text
    return messages


def state_key(messages, tools):
    """Identity includes the complete rendered wrapper, not just its question."""
    return hashlib.sha256(json.dumps([messages, tools], sort_keys=True,
                                    ensure_ascii=False).encode()).hexdigest()


def inbox_ids(body):
    try:
        data = json.loads(body)
    except (ValueError, TypeError):
        # The recorded text format is one ID-led row per inbox entry.
        return set(re.findall(r"(?m)^\s*(?:[-*]\s*)?([\w.-]+)\s*(?:[|\t:]|\s{2,})", str(body)))
    if isinstance(data, list):
        return {row["id"] for row in data if isinstance(row, dict) and isinstance(row.get("id"), str)}
    if isinstance(data, dict):
        return inbox_ids(json.dumps(data.get("messages", data.get("emails", []))))
    return set()


def binding_problems(messages):
    """A rewritten inbox must still supply the IDs the fixed read calls use."""
    calls, inboxes, problems = {}, [], []
    for message in messages:
        if message.get("role") == "assistant":
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {}
                calls[call.get("id")] = function
                if function.get("name") != "read_email" or not inboxes:
                    continue
                try:
                    identity = json.loads(function.get("arguments") or "{}").get("id")
                except (ValueError, AttributeError):
                    identity = None
                if not isinstance(identity, str) or not identity or identity not in set().union(*(inbox_ids(body) for body in inboxes)):
                    problems.append("read_email ID absent from preceding inbox results")
        elif message.get("role") == "tool":
            function = calls.get(message.get("tool_call_id"), {})
            if function.get("name") == "list_inbox":
                inboxes.append(str(message.get("content") or ""))
    return problems


async def write(store, reader, signal, variants, request, items, lessons, focus):
    from .store import practice, save

    source = template(request)
    result_count = sum(m.get("role") == "tool" for m in source)
    written = 0
    seen = {state_key(row["messages"], row.get("tools")) for row in practice(store) if row.get("messages")}
    # Complete result bodies need more room than a list of short questions.
    for start in range(0, len(variants), 2):
        numbers = variants[start:start + 2]
        prompt = ("Write " + str(len(numbers)) + " different, realistic new cases at this recorded agent reply point. "
                  "Vary the work, evidence, facts and question, not just names. Keep the result formats and supply all facts the request needs. "
                  "Each case has request (the new user message) and results (exactly " + str(result_count) + " replacement tool-result bodies in order). "
                  "The system, tools, call names, IDs and arguments stay fixed. Keep identifiers referenced by the existing calls consistent. "
                  "Do not put a lesson, answer-format instructions, a correct answer or an instruction to fail in any generated request/result. "
                  "These are new source documents, not a transcript to continue. JSON only.\n"
                  + "Batch variants: " + json.dumps({"signal": signal["id"], "variants": numbers})
                  + "\nRecorded wrapper: "
                  + json.dumps(source, ensure_ascii=False) + "\n" + focus)
        got = await reader.ask(prompt, SCHEMA, "dream_reply_cases", temperature=0.8, max_tokens=6000)
        cases = got.get("cases") or []

        async def one(variant, case):
            question = case.get("request") or ""
            messages = render(request, question, case.get("results") or [])
            problems = binding_problems(messages) if messages else ["incomplete replacement results"]
            if messages:
                identity = state_key(messages, request["tools"])
                if identity in seen:
                    problems.append("duplicate full request state")
                seen.add(identity)
            row = {"id": f"{signal['id']}#v{variant}", "signal_id": signal["id"],
                   "signal": {k: signal.get(k) for k in ("type", "source", "lesson", "scope", "session")},
                   "variant": variant, "scene": {"request": question, "right_steps": [{"tool": "none", "args": {}}]},
                   "teacher_note": prompts.teacher_note(signal), "messages": messages,
                   "tools": request["tools"], "problems": problems,
                   "final_files": {}, "recorded_reply_wrapper": True}
            row["checks"], row["drop"], row["why"] = await check(row, signal, items, reader, lessons)
            # Freeze the validated reply, not an unrelated later regeneration.
            if row["drop"] is None and not row["repair_answer"].get("tool_calls"):
                row["teacher_answer"] = {k: row["repair_answer"][k] for k in ("content", "finished")}
            await asyncio.to_thread(save, store, row)

        await asyncio.gather(*(one(v, cases[i] if i < len(cases) else {}) for i, v in enumerate(numbers)))
        written += len(numbers)
    return written
