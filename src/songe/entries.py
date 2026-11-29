"""A client's session entries (POST /api/v2/session-entries).

A coding agent built on pi keeps each session as a tree of entries (pi's
session format v3: `id`, `parentId`, `type`). It sends new entries in
batches, and again when it does not know whether a batch arrived, so the
store keeps each entry once per learner, by its id: the same entry again is
a duplicate, a different entry under a known id is a conflict. An entry
whose parent has not arrived yet waits for a later batch.

Facts that are not in the session file travel as custom entries of type
"reve.fact" (data.v 1), by data.kind:
  navigation     {old_leaf, new_leaf, common_ancestor}: the user moved to
                 another branch (completed)
  write_hash     {tool_call_id, path, before, after}: file hashes around an
                 agent's write or edit
  bash_outcome   {tool_call_id, command, exit_code, status}: how a shell
                 command ended
  external_edit  {path, expected, actual}: a file changed outside the agent
                 (diagnostic only)
They name an entry or tool call already sent; otherwise they wait too.
"""

import hashlib
import json
import time

MAX_ENTRIES = 256
MAX_BYTES = 4 * 1024 * 1024
SESSION_VERSION = 3
TYPES = {
    "session", "message", "model_change", "thinking_level_change", "usage",
    "compaction", "context_edit", "branch_summary", "custom", "custom_message",
    "label", "session_info",
}
FACT_TYPE = "reve.fact"
FACTS = {
    "navigation": ("old_leaf", "new_leaf"),
    "write_hash": ("tool_call_id", "path"),
    "bash_outcome": ("tool_call_id", "exit_code"),
    "external_edit": ("path",),
}


class EntryConflict(RuntimeError):
    code = "entry_conflict"

    def __init__(self, ids):
        super().__init__("Entries already received with other content: " + ", ".join(ids))
        self.conflict_ids = ids


def digest(entry):
    return hashlib.sha256(
        json.dumps(entry, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def tool_calls(entry):
    """Tool call ids an entry introduces (an assistant's calls, a result's)."""
    message = entry.get("message") if entry.get("type") == "message" else None
    if not isinstance(message, dict):
        return set()
    found = {message["toolCallId"]} if isinstance(message.get("toolCallId"), str) else set()
    content = message.get("content")
    for part in content if isinstance(content, list) else ():
        if isinstance(part, dict) and part.get("type") == "toolCall" and isinstance(part.get("id"), str):
            found.add(part["id"])
    return found


def shape(entry):
    """Why an entry cannot be stored at all, or None."""
    if not isinstance(entry, dict):
        return "not_an_object"
    if not isinstance(entry.get("id"), str) or not entry["id"] or len(entry["id"]) > 128:
        return "missing_id"
    if entry.get("type") not in TYPES:
        return "unknown_type"
    if entry["type"] == "session" and entry.get("version") != SESSION_VERSION:
        return "session_version"
    parent = entry.get("parentId")
    if parent is not None and not isinstance(parent, str):
        return "bad_parent"
    if entry["type"] == "custom" and entry.get("customType") == FACT_TYPE:
        data = entry.get("data")
        if not isinstance(data, dict) or data.get("kind") not in FACTS or any(
            k not in data for k in FACTS[data["kind"]]
        ):
            return "bad_fact"
    return None


def ingest(learner, session, entries, now=None):
    """Store new entries for this learner (Store.scoped with its project).
    Returns {"accepted_ids", "duplicate_ids", "rejected": [{id, code}]};
    raises EntryConflict, storing nothing, when a known id has other content."""
    if not isinstance(session, str) or not session or len(session) > 128:
        raise ValueError("session: the session's id")
    if not isinstance(entries, list):
        raise ValueError("entries: a list of session entries")
    if len(entries) > MAX_ENTRIES:
        raise ValueError(f"entries: at most {MAX_ENTRIES} per request · split the batch")
    now = time.time() if now is None else now
    rejected, fresh = [], {}
    for entry in entries:
        if why := shape(entry):
            rejected.append({"id": entry.get("id") if isinstance(entry, dict) else None, "code": why})
        else:
            fresh[entry["id"]] = entry
    with learner.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        stored = dict(
            db.execute(
                "SELECT entry_id, digest FROM session_entries WHERE model_id=? AND entry_id IN (%s)"
                % ",".join("?" * len(fresh)),
                (learner.model_id, *fresh),
            ).fetchall()
        ) if fresh else {}
        conflicts = sorted(i for i, e in fresh.items() if i in stored and stored[i] != digest(e))
        if conflicts:
            db.execute("ROLLBACK")
            raise EntryConflict(conflicts)
        duplicates = [i for i in fresh if i in stored]
        waiting = {i: e for i, e in fresh.items() if i not in stored}
        known = set(stored)
        calls = set()
        for (payload,) in db.execute(
            "SELECT payload FROM session_entries WHERE model_id=? AND session=? AND type='message'",
            (learner.model_id, session),
        ):
            calls |= tool_calls(json.loads(payload))
        placed = []

        def stored_entry(entry_id):
            return entry_id in known or db.execute(
                "SELECT 1 FROM session_entries WHERE model_id=? AND entry_id=?",
                (learner.model_id, entry_id),
            ).fetchone() is not None

        def waits(entry):
            """Why an entry waits for a later batch, or None."""
            parent = entry.get("parentId")
            if parent is not None and not stored_entry(parent):
                return "parent_missing"
            fact = entry["data"]["kind"] if entry["type"] == "custom" and entry.get("customType") == FACT_TYPE else None
            if fact == "navigation" and not all(
                stored_entry(entry["data"][k]) for k in ("old_leaf", "new_leaf") if entry["data"][k] is not None
            ):
                return "fact_target_missing"
            if fact in ("write_hash", "bash_outcome") and entry["data"]["tool_call_id"] not in calls:
                return "fact_target_missing"
            return None

        progress = True
        while waiting and progress:
            progress = False
            for i, entry in list(waiting.items()):
                if waits(entry) is None:
                    placed.append(entry)
                    known.add(i)
                    calls |= tool_calls(entry)
                    del waiting[i]
                    progress = True
        rejected += [{"id": i, "code": waits(e)} for i, e in waiting.items()]
        db.executemany(
            "INSERT INTO session_entries VALUES (?,?,?,?,?,?,?,?)",
            [
                (learner.model_id, e["id"], session, e.get("parentId"), e["type"], digest(e),
                 json.dumps(e, ensure_ascii=False), now)
                for e in placed
            ],
        )
    return {
        "accepted_ids": [e["id"] for e in placed],
        "duplicate_ids": duplicates,
        "rejected": rejected,
    }


def facts(learner, session=None):
    """The facts this learner received, oldest first: [(kind, data)]."""
    with learner.connect() as db:
        rows = db.execute(
            "SELECT payload FROM session_entries WHERE model_id=? AND type='custom'"
            + (" AND session=?" if session else "") + " ORDER BY received, rowid",
            (learner.model_id, *([session] if session else [])),
        ).fetchall()
    out = []
    for (payload,) in rows:
        entry = json.loads(payload)
        if entry.get("customType") == FACT_TYPE:
            out.append((entry["data"]["kind"], entry["data"]))
    return out


def text_of(entry):
    """A user message entry's text, or None."""
    message = entry.get("message") if entry.get("type") == "message" else None
    if not isinstance(message, dict) or message.get("role") != "user":
        return None
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return None


def plain(text):
    return " ".join(str(text or "").lower().split())


def user_turns(learner):
    """[(entry id, received, text)] of the user's own turns this learner
    received, oldest first."""
    with learner.connect() as db:
        rows = db.execute(
            "SELECT entry_id, received, payload FROM session_entries WHERE model_id=? AND type='message'"
            " ORDER BY received, rowid",
            (learner.model_id,),
        ).fetchall()
    out = []
    for entry_id, received, payload in rows:
        text = text_of(json.loads(payload))
        if text and text.strip():
            out.append((entry_id, received, text))
    return out


def sources(turns, said):
    """The entries where the user said one of `said` (their words as read):
    the same words, or a turn holding them. [(entry id, received, text)]."""
    wanted = [plain(t) for t in said if len(plain(t)) >= 8]
    return [
        (entry_id, received, text)
        for entry_id, received, text in turns
        if any(w == plain(text) or w in plain(text) for w in wanted)
    ]
