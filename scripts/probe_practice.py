"""Probe live practice on an already served model; never train or execute tools.

Uses an independent SQLite backup. Counts are unique checked candidates,
not proof of useful corrections: inspect candidates.json before any training.
"""

import argparse
import asyncio
import hashlib
import json
import sqlite3
import sys
import time
from pathlib import Path

from songe import notes
from songe.log import Store
from songe.practice import store as practice
from songe.reading.client import Reader


def unique(rows):
    return len({hashlib.sha256(json.dumps(row["messages"], sort_keys=True).encode()).digest()
                for row in rows if row.get("drop") is None})


async def probe(args):
    args.output.mkdir(parents=True, exist_ok=False)
    root = args.output / "store"
    root.mkdir()
    uri = (args.store / "experience.sqlite3").resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as source, sqlite3.connect(root / "experience.sqlite3") as target:
        source.backup(target)
    store = Store(root).scoped(args.learner)
    # Only the disposable copy is cleared; original recordings stay untouched.
    with store.connect() as db:
        db.execute("DELETE FROM practice WHERE model_id=?", (store.model_id,))
        db.execute("DELETE FROM reading_cache")
    reader = Reader(store, args.url, args.model, server=args.server)
    try:
        if not await notes.prepare(store, reader):
            raise RuntimeError("Typed admission did not complete")
        signals = [s for s in practice.lesson_signals(store)
                   if s.get("source") == "user" and (not args.lesson or s["id"].startswith(args.lesson))]
        (args.output / "admission.json").write_text(json.dumps(
            {"signals": signals, "interpretations": store.get(notes.KEY)}, indent=2), encoding="utf-8")
        reports = []
        for signal in signals:
            start = time.monotonic()
            deadline = start + args.seconds
            rows = []
            while unique(rows) < args.target and time.monotonic() < deadline:
                variants = list(range(len(rows) + 1, len(rows) + 9))
                try:
                    n, stopped = await asyncio.wait_for(practice.write_round(
                        store, reader, [(signal, variants)], [(signal["session"], signal["lesson"])],
                        deadline, {"on": False}, target_failures=True, verify_errors=True),
                        timeout=max(0.01, deadline - time.monotonic()))
                except asyncio.TimeoutError:
                    break
                rows = [r for r in practice.practice(store) if r["signal_id"] == signal["id"]]
                (args.output / "candidates.json").write_text(json.dumps(practice.practice(store), indent=2), encoding="utf-8")
                if not n or stopped:
                    break
            rows = [r for r in practice.practice(store) if r["signal_id"] == signal["id"]]
            (args.output / "candidates.json").write_text(json.dumps(practice.practice(store), indent=2), encoding="utf-8")
            reports.append({"signal": signal["id"], "written": len(rows), "checked_unique": unique(rows),
                            "seconds": time.monotonic() - start, "audit_required": True, "training_calls": 0})
        (args.output / "report.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
        print(json.dumps(reports))
    finally:
        await reader.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", required=True, type=Path)
    parser.add_argument("--url", required=True, help="Already served OpenAI-compatible endpoint, including /v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--learner", default="")
    parser.add_argument("--lesson", help="Admitted signal ID prefix")
    parser.add_argument("--server", default="vllm")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--target", type=int, default=16)
    parser.add_argument("--seconds", type=float, default=2700)
    args = parser.parse_args()
    if sys.platform != "linux" or args.target < 1 or args.seconds <= 0:
        parser.error("Use a Linux test host and positive target/seconds")
    asyncio.run(probe(args))


if __name__ == "__main__":
    main()
