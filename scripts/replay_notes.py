"""Replay Quick Dream notes from a recorded store on an already served model.

No new conversation is recorded and no model is started. The input database
is copied using SQLite backup, including committed WAL contents.
"""

import argparse
import asyncio
import json
import sqlite3
from pathlib import Path

from songe import notes, quick
from songe.config import Config
from songe.log import Store
from songe.reading.client import Reader


async def replay(args):
    args.output.mkdir(parents=True, exist_ok=False)
    copied = args.output / "store"
    copied.mkdir()
    source_uri = (args.store / "experience.sqlite3").resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(source_uri, uri=True) as source:
        with sqlite3.connect(copied / "experience.sqlite3") as destination:
            source.backup(destination)
    store = Store(copied)
    if args.learner:
        store = store.scoped(args.learner)
    reader = Reader(store, args.url, args.model, server=args.server)
    try:
        if not await notes.prepare(store, reader):
            raise RuntimeError("Note interpretation failed; no valid replay result")
        result = quick.quick_dream(store, Config())
        published = quick.active(store)
        (args.output / "notes.json").write_text(
            json.dumps({"result": result, "notes": published, "interpretations": store.get(notes.KEY)},
                       ensure_ascii=False, indent=2), encoding="utf-8",
        )
        # Probe JSON: [{id, messages, session_id?, tools?, seed?, temperature?, max_tokens?}].
        # Tool continuations share session_id and retain their user history.
        # These are requests only, never inserted into the recorded store.
        rows = []
        turns = notes.TurnCache()
        probes = json.loads(args.probes.read_text(encoding="utf-8")) if args.probes else []
        for probe in probes:
            calls, seconds, hits = reader.calls, reader.seconds, turns.hits
            selected = await notes.select(published, probe["messages"], reader, probe.get("tools"), cache=turns,
                                          namespace=probe.get("session_id", probe["id"]))
            if getattr(reader, "errors", 0):
                raise RuntimeError("Scope selection failed; no valid probe result")
            from songe.proxy import with_lessons

            body = {k: v for k, v in probe.items() if k not in {"id", "session_id"}}
            body.update(model=args.model, stream=False)
            if selected:
                body["messages"] = with_lessons(body["messages"], quick.block(selected))
            response = await reader.client.post(args.url.rstrip("/") + "/chat/completions", json=body)
            response.raise_for_status()
            message = response.json()["choices"][0]["message"]
            rows.append({"id": probe["id"], "message": message, "words": len((message.get("content") or "").split()),
                         "selected": [note["id"] for note in selected], "routing_calls": reader.calls - calls,
                         "routing_seconds": reader.seconds - seconds, "turn_cache_hit": turns.hits - hits})
        (args.output / "probes.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"notes": len(published), "probes": len(rows), "output": str(args.output)}))
    finally:
        await reader.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", required=True, type=Path)
    parser.add_argument("--url", required=True, help="Already running OpenAI-compatible server, including /v1")
    parser.add_argument("--model", required=True, help="Already served model identifier")
    parser.add_argument("--server", default="vllm")
    parser.add_argument("--learner", help="Model key when the recording has several learners")
    parser.add_argument("--probes", type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    asyncio.run(replay(parser.parse_args()))


if __name__ == "__main__":
    main()
