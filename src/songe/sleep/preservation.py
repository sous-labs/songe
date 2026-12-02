"""Bounded, recorded client states for checking existing plain-chat behavior.

The fixed conversation partition also leaves separate states available for
replay. Recorded replies are references, not proof of correctness: the judge
only requires their facts and source identifiers when the context supports them.
"""

import json
import re

from ..steps import digest

LIMIT = 8
PER_CONVERSATION = 2


def for_check(conversation):
    return int(digest(conversation)[:8], 16) % 3 == 0


def sessions(store):
    from ..reading.timeline import sessions as linked

    with store.connect() as db:
        return {exchange: session for session, ids in linked(db).items() for exchange in ids}


def cited_source(step):
    """Prefer references actually present in both source context and reply."""
    source = next((m.get("content") or "" for m in reversed(step.get("context", []))
                   if m.get("role") == "user"), "")
    titles = re.findall(r"\[\[([^]\n]+)\]\]", source)
    answer = step["teacher_answer"]["content"].casefold()
    return any(title.strip().casefold() in answer for title in titles if title.strip())


def recorded(store, *, checking=True, limit=LIMIT):
    """Complete replies from this learner's incumbent, with the exact client
    context. Negative feedback, tools, unlinked and non-text states are out.
    No newly written lesson is added to either side of this comparison."""
    from ..reading.store import signals

    blamed = {
        exchange
        for signal in signals(store, types=("correction", "retry", "failure"))
        for exchange in (signal.get("exchanges") or {}).values()
    }
    version = store.version()
    binding = version["id"] if version else f"{store.model_key}:base"
    with store.connect() as db:
        rows = db.execute(
            "SELECT id,response FROM exchanges WHERE binding=? AND status=200 AND complete=1",
            (binding,),
        ).fetchall()
    complete = set()
    for exchange, response in rows:
        try:
            choices = json.loads(response).get("choices") or []
            if len(choices) == 1 and choices[0].get("finish_reason") == "stop":
                complete.add(exchange)
        except (ValueError, TypeError, AttributeError):
            continue
    linked = sessions(store)
    candidates = []
    for step in store.active_steps():
        if step.get("source_id") not in complete or step.get("source_id") in blamed:
            continue
        conversation = linked.get(step.get("source_id"), step["conversation"])
        if for_check(conversation) != checking or step.get("tools"):
            continue
        action = step.get("action") or {}
        context = step.get("context") or []
        text = action.get("content")
        if action.get("tool_calls") or not isinstance(text, str) or not text.strip():
            continue
        if not context or any(not isinstance(m.get("content"), str) for m in context):
            continue
        last_user = next((m["content"] for m in reversed(context) if m.get("role") == "user"), "")
        if len(last_user) < 80:
            continue
        # Bound the complete comparison instead of clipping off an answer's
        # source references, or the part of its context that supports them.
        if not 80 <= sum(len(m["content"]) for m in context) <= 12000 or len(text) > 6000:
            continue
        candidates.append(step | {
            "id": "preserve:" + step["id"], "split": "preservation",
            "conversation": conversation,
            "hindsight": [], "preservation": True,
            "teacher_answer": {"content": text, "finished": True},
        })
    counts, selected = {}, []
    for step in sorted(candidates, key=lambda s: (not cited_source(s), digest(s["id"]))):
        conversation = step["conversation"]
        if counts.get(conversation, 0) >= PER_CONVERSATION:
            continue
        selected.append(step)
        counts[conversation] = counts.get(conversation, 0) + 1
        if len(selected) >= limit:
            break
    return selected


def reference(step):
    return {"text": step["teacher_answer"]["content"], "tool_calls": [], "valid": True}


def replay(store, tokenizer, config):
    """A bounded new pool unit; complete answers only, disjoint conversations
    from the preservation test. Neither new hindsight nor a lesson note."""
    return [s | {"split": "train", "signal_id": "preservation", "practice": False}
            for s in recorded(store, checking=False, limit=config.preservation_replay)
            if len(tokenizer.encode(s["teacher_answer"]["content"], add_special_tokens=False))
            + 8 < config.forced_tokens] if config.preservation_replay else []


def check(rows):
    """A separate veto: new-lesson wins cannot offset existing behavior loss.
    Reuse the judged gate's noise allowance, with independent conversations
    required so one reply (or its near-duplicate) cannot decide the Night."""
    import math

    from .gate import WORSE_Z, Decision

    if any(r.get("by") == "unclear" for r in rows):
        return Decision(False, "Existing-behavior check could not be read")
    wins = sum(r["outcome"] == "win" for r in rows)
    losses = [r for r in rows if r["outcome"] == "loss"]
    if (len({r["conversation"] for r in losses}) >= 2
            and len(losses) - wins > WORSE_Z * math.sqrt(len(losses) + wins)):
        return Decision(False, f"Existing behavior lost: better on {wins}, worse on {len(losses)}")
    return None
