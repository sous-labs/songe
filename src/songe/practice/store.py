"""Write practice scenes for a learner's signals, check them, and keep them.

Each signal with a lesson gets `practice_per_signal` scenes, written by the
learner's own loaded model (sampled, so variants differ) in idle gaps, the
same way reading runs. A scene is framed on the logged request at the
signal's responsible step: its real system prompt and tool schemas, with the
working directory moved to a sibling folder. A plain chat (a request with no
tools) gets new conversations instead: each opens with a message of the same
kind as the one the user sent there. Scenes are stored with their
check results; only kept ones are trained on. A signal that is replaced (its
session was read again) takes its scenes with it.
"""

import asyncio
import json
import logging
import re
import time

from ..reading import timeline
from ..reading.client import Stopped
from ..reading.views import shorten_paths
from . import prompts as P
from .checks import check
from .frame import build, frame_from_request

logger = logging.getLogger(__name__)

# A scene that fails (the model server reloading after calibration, a
# timeout) is tried again after these waits, then skipped; this many failed
# scenes in a row stop the run.
RETRY_WAITS = (10, 30)
FAILED_IN_A_ROW = 3
AT_ONCE = 8  # scenes of one plain-chat lesson answered at the same time


class PracticeFailed(RuntimeError):
    """Practice writing stopped after repeated failures."""

# Signals that teach something. Approvals confirm work; successes are the
# drift set (never trained on).
LESSON_TYPES = ("correction", "retry", "tool_error", "failed_result", "outcome")


def clusters(signals, have=None):
    """Signals that teach the same thing, as lists (the one practised first).

    A rule the user stated groups only with the same sentence of theirs;
    other lessons group by word overlap, as Quick Dream's candidates do. The
    signal practised for a cluster is the one that already has the most
    scenes (so a newer look-alike does not start over), else the newest."""
    from ..quick import normal, similar
    from ..reading.rules import stated_sentence

    have = have or {}
    groups = []
    for s in sorted(signals, key=lambda s: s.get("revision") or 0, reverse=True):
        rule = stated_sentence(s) if s.get("from") == "rules" and s.get("source") == "user" else None
        text = rule or s["lesson"].strip()
        if rule:
            home = next((g for g in groups if g["rule"] and normal(g["text"]) == normal(rule)), None)
        else:
            home = next((g for g in groups if not g["rule"] and similar(text, g["text"])), None)
        if home:
            home["members"].append(s)
        else:
            groups.append({"text": text, "rule": bool(rule), "members": [s]})
    out = []
    for g in groups:
        first = max(g["members"], key=lambda s: (have.get(s["id"], 0), s.get("revision") or 0))
        out.append([first] + [s for s in g["members"] if s is not first])
    return out


def lesson_signals(store):
    """The signals Deep Dream practises: those of LESSON_TYPES with the
    evidence a note needs, and no others (quick.admitted, one bar for both).
    A lesson that does not fit the prompt (one kind of task) is practised
    all the same."""
    from ..quick import admitted, evidenced
    from ..reading.store import signals

    allowed = {i for cluster in admitted(store, fits=evidenced) for i in cluster["signals"]}
    return [
        s for s in signals(store, types=LESSON_TYPES)
        if s.get("lesson") and s.get("exchanges") and s["id"] in allowed
    ]


def cluster_of(store):
    """{signal id: ids of every signal in its cluster}: training one
    cluster's scenes covers all of them (quick.absorb, trained bookkeeping)."""
    out = {}
    for group in clusters(lesson_signals(store)):
        ids = [s["id"] for s in group]
        for i in ids:
            out[i] = ids
    return out


# A contrast scene's row: an everyday message where its lesson must not
# change the answer (write_contrast). Never a lesson's own scene.
NOT_CONTRAST = "json_extract(payload,'$.contrast') IS NULL"
CONTRAST_REVISION = 3


def wanted(store, per_signal, kept=0, most=0):
    """[(signal, variants still to write)] for this learner, oldest first:
    one set of scenes per cluster of signals that teach the same thing (live:
    six identical corrections wrote up to 18 scenes on one rule).

    kept: a lesson with fewer kept scenes than this gets per_signal more,
    round after round, until `most` are written (Config.practice_kept)."""
    with store.connect() as db:
        have, held, offsets = {}, {}, {}
        for signal_id, n, k, offset in db.execute(
            "SELECT signal_id, SUM(COALESCE(json_extract(payload,'$.legacy_missing_context'),0)=0), SUM(kept),"
            " MAX(CASE WHEN json_extract(payload,'$.legacy_missing_context') THEN json_extract(payload,'$.variant') ELSE 0 END)"
            " FROM practice WHERE model_id=? AND "
            + NOT_CONTRAST + " GROUP BY signal_id",
            (store.model_id,),
        ):
            have[signal_id], held[signal_id], offsets[signal_id] = n, k or 0, offset or 0
    out = []
    for group in clusters(lesson_signals(store), have):
        s = group[0]
        written = max(have.get(m["id"], 0) for m in group)
        top = min(per_signal, most) if kept and most > 0 else per_signal
        if kept and written >= per_signal and held.get(s["id"], 0) < kept:
            top = min(most or per_signal, written + per_signal)
        offset = offsets.get(s["id"], 0)
        missing = [offset + v for v in range(1, top + 1) if v > written]
        if missing:
            out.append((s, missing))
    # The user's own rules first: a capped Dream must not leave them out.
    out.sort(key=lambda pair: pair[0].get("from") != "rules")
    return out


def wants(store, config):
    """Whether a Deep Dream has practice to write: scenes (wanted) or
    contrast scenes (wanted_contrast), as config sets their numbers."""
    return bool(
        wanted(store, config.practice_per_signal, config.practice_kept, config.practice_written_max)
        or wanted_contrast(store, config.practice_contrast)
        or legacy_context(store)
    )


def wanted_contrast(store, per_lesson):
    """[(signal, contrast numbers still to write)]: per_lesson for each
    lesson that has a kept scene to train on."""
    if per_lesson <= 0:
        return []
    have, contrast, last, kept = {}, {}, {}, set()
    with store.connect() as db:
        for sig, own, good, current, highest in db.execute(
            "SELECT signal_id, SUM(c IS NULL), SUM(kept AND c IS NULL),"
            " SUM(c IS NOT NULL AND revision=?),"
            " MAX(CASE WHEN c IS NOT NULL THEN COALESCE(variant, CAST(substr(id,instr(id,'#c')+2) AS INTEGER)) ELSE 0 END)"
            " FROM (SELECT id,signal_id,kept,json_extract(payload,'$.contrast') AS c,"
            " json_extract(payload,'$.contrast_revision') AS revision,json_extract(payload,'$.variant') AS variant"
            " FROM practice WHERE model_id=?) GROUP BY signal_id",
            (CONTRAST_REVISION, store.model_id),
        ):
            have[sig], contrast[sig], last[sig] = own or 0, current or 0, highest or 0
            if good:
                kept.add(sig)
    out = []
    for group in clusters(lesson_signals(store), have):
        signal = group[0]
        start = last.get(signal["id"], 0) + 1
        remaining = max(0, per_lesson - sum(contrast.get(member["id"], 0) for member in group))
        if signal["id"] in kept and remaining:
            out.append((signal, list(range(start, start + remaining))))
    return out


def retire_legacy_contrast(store):
    """Preserve earlier rows for audit; refresh their limited task coverage once."""
    for row in practice(store):
        if row.get("contrast") and row.get("contrast_revision") != CONTRAST_REVISION and row.get("drop") != "legacy_contrast_coverage":
            save(store, row | {"drop": "legacy_contrast_coverage"})


def practice(store, *, kept=None):
    with store.connect() as db:
        rows = db.execute(
            "SELECT payload FROM practice WHERE model_id=?"
            + ("" if kept is None else " AND kept=?")
            + " ORDER BY created",
            (store.model_id,) if kept is None else (store.model_id, int(kept)),
        ).fetchall()
    return [json.loads(r[0]) for r in rows]


def counts(store):
    with store.connect() as db:
        rows = db.execute(
            "SELECT kept, \"drop\", COUNT(*) FROM practice WHERE model_id=? GROUP BY kept, \"drop\"",
            (store.model_id,),
        ).fetchall()
    written = sum(n for _, _, n in rows)
    kept = sum(n for k, _, n in rows if k)
    dropped_by = {d: n for k, d, n in rows if not k and d}
    return {"written": written, "kept": kept, "dropped": written - kept, "dropped_by": dropped_by}


def save(store, row):
    with store.connect() as db:
        db.execute(
            "INSERT OR REPLACE INTO practice(id,model_id,signal_id,payload,kept,\"drop\",created) VALUES (?,?,?,?,?,?,?)",
            (
                row["id"],
                store.model_id,
                row["signal_id"],
                json.dumps(row, ensure_ascii=False),
                int(row["drop"] is None),
                row["drop"],
                time.time(),
            ),
        )


def has_source_context(text):
    """A labelled source excerpt followed by its question, not a bare lookup."""
    if not isinstance(text, str):
        return False
    heading = re.search(r"(?im)^\s*(?:context|notes?|documents?|sources?)[^\n]{0,100}:\s*\n", text)
    question = re.search(r"(?im)^\s*question\s*:", text[heading.end():]) if heading else None
    if not question:
        return False
    excerpt = text[heading.end():heading.end() + question.start()]
    material = re.sub(r"(?m)^\s*(?:\[\[.*?\]\]|#+[^\n]*|---)\s*$", "", excerpt).strip()
    return bool(material)


def request_for(store, signal):
    from ..parts import request_of

    step = min(int(n) for n in signal["exchanges"])
    with store.connect() as db:
        return request_of(db, signal["exchanges"][str(step)])


def legacy_context(store):
    """Old context-dependent scenes that lost their source. Never mark a
    failed new-format attempt as legacy: it still counts against the cap."""
    by_id = {s["id"]: s for s in lesson_signals(store)}
    required, rows = {}, []
    for row in practice(store):
        signal = row["signal_id"]
        if row.get("contrast") or row.get("context_mode") or row.get("legacy_missing_context") or signal not in by_id:
            continue
        if signal not in required:
            try:
                request = request_for(store, by_id[signal])
                required[signal] = bool(request and not request.get("tools") and has_source_context(asked(request)))
            except (LookupError, TypeError, ValueError):
                required[signal] = False
        if required[signal] and not has_source_context((row.get("scene") or {}).get("request")):
            rows.append(row)
    return rows


def retire_contextless(store):
    """Keep the audit and identifiers, retire unusable old practice, and
    give the fixed writer a fresh bounded allowance beyond those ids."""
    rows = legacy_context(store)
    for row in rows:
        row["legacy_missing_context"] = True
        row.setdefault("checks", {})["built"] = False
        row.setdefault("why", {})["missing_context"] = True
        row["drop"] = "built"
        save(store, row)
    return len(rows)


def source(store, signal):
    """The logged request at the earliest responsible step, and the session's
    timeline (for the copy check)."""
    step = min(int(n) for n in signal["exchanges"])
    exchange = signal["exchanges"][str(step)]
    from ..parts import request_of

    with store.connect() as db:
        request = request_of(db, exchange)
        ids = timeline.sessions(db).get(signal["session"], [])
        rows = timeline.load(db, ids) if ids else []
    return request, timeline.build(rows)


def project_name(scene):
    name = re.sub(r"[^a-z0-9-]+", "-", str(scene.get("project") or "").lower()).strip("-")
    return name[:40] or "project"


async def write_one(store, reader, signal, variant, request, items, lessons, workdir):
    # Stable across runs (str hash() is salted per process).
    topic = P.TOPICS[(int(signal["id"][:8], 16) + variant) % len(P.TOPICS)]
    tools = [
        t for t in request.get("tools") or [] if t.get("function", {}).get("name") in P.DREAM_TOOLS
    ]
    prompt = P.DREAM.format(
        lesson=signal["lesson"],
        instance=timeline.clip(shorten_paths(signal.get("instance") or "", workdir), 600),
        distance=P.DISTANCE.get(signal.get("generality"), P.DISTANCE["kind"]).format(topic=topic),
        variant=variant,
        tools=P.tools_section(request.get("tools"), tools),
        examples=json.dumps(P.TEMPLATE),
    )
    scene = await reader.ask(prompt, P.DREAM_SCHEMA, "dream", temperature=0.8, max_tokens=4000)
    row = {
        "id": f"{signal['id']}#v{variant}",
        "signal_id": signal["id"],
        "signal": {k: signal.get(k) for k in ("type", "source", "lesson", "generality", "session", "from")},
        "variant": variant,
        "topic": topic if signal.get("generality") == "always" else None,
        "scene": scene,
        "teacher_note": P.teacher_note(signal),
    }
    if "error" in scene:
        row["problems"] = [scene["error"]]
    else:
        frame = frame_from_request(request, project_name(scene))
        messages, problems, files = build(scene, frame)
        row.update(messages=messages, tools=frame["tools"], problems=problems, final_files=files)
    row["checks"], row["drop"], row["why"] = await check(row, signal, items, reader, lessons)
    return row


def asked(request):
    """The user's last message in a logged request: what they asked for
    right before the answer their feedback is about."""
    from ..steps import CONTINUED

    for message in reversed(request.get("messages") or []):
        said = timeline.text(message.get("content")).strip()
        if message.get("role") == "user" and said and not said.startswith(CONTINUED):
            return said
    return ""


LIKE_BATCH = 12


def answered(store, signal):
    """The answer the user's feedback was about: the logged response at the
    earliest responsible step ("" when it is gone or has no text)."""
    from ..parts import request_of

    step = min(int(n) for n in signal["exchanges"])
    with store.connect() as db:
        row = request_of(db, signal["exchanges"][str(step)], "*")
    try:
        response = json.loads((row or {}).get("response") or "null")
    except (TypeError, ValueError):
        return ""
    message = timeline.response_message(response) or {}
    return timeline.text(message.get("content")).strip()


async def like_messages(reader, request, count, answer="", written=()):
    """`count` new user messages of the same kind as the one a plain chat's
    lesson came from, asked for twelve at a time (fewer when the model wrote
    fewer). With the answer the feedback was about, the writer sees it too.
    written: messages of earlier rounds, which the writer is told not to
    repeat."""
    contextual = has_source_context(asked(request))
    batch = 4 if contextual else LIKE_BATCH
    earlier = [t for t in written if t]
    seen, messages = {" ".join(t.lower().split()) for t in earlier}, []
    for _ in range(-(-count // batch) + 1):
        n = min(batch, count - len(messages))
        if n <= 0:
            break
        said = timeline.clip(asked(request), 1200)
        if contextual:
            raw = asked(request)
            said = raw if len(raw) <= 4000 else raw[:2500] + " … " + raw[-1500:]
            missing = ((len(earlier) + len(messages)) // batch) % 2
            coverage = (
                "In EVERY message, the question asks one specific detail the excerpt does NOT state. "
                "Give related concrete facts, but omit that detail. Do not tell the assistant it is missing."
                if missing else
                "In EVERY message, the question is fully answerable from the excerpt. Include all facts needed to answer."
            )
            prompt = P.CONTEXT_LIKE.format(asked=said, count=n, coverage=coverage)
        else:
            prompt = (
                P.LIKE_ANSWER.format(asked=said, answer=answer[:1200], count=n)
                if answer
                else P.LIKE.format(asked=said, count=n)
            )
        if messages or earlier:
            # A second call with the same words would get the first call's
            # answer back (the reader caches by question): it is told what
            # is written already.
            prompt = prompt.replace(
                "\n\nAnswer with JSON only",
                "\n\nAlready written, write different ones:\n"
                + "\n".join(f"- {timeline.clip(m, 200)}" for m in earlier[-LIKE_BATCH * 2:] + messages)
                + "\n\nAnswer with JSON only",
            )
        got = await reader.ask(
            prompt, P.LIKE_SCHEMA, "dream", temperature=0.8, max_tokens=300 + (800 if contextual else 150) * n
        )
        for text in got.get("messages") or []:
            text = text.strip() if isinstance(text, str) else ""
            key = " ".join(text.lower().split())
            placeholder = re.search(r"(?<!\w)\[(?:code|paste (?:code|data)|insert (?:code|data|text)(?: here)?)\]", text, re.I)
            if text and key not in seen and not placeholder:
                seen.add(key)
                messages.append(text)
    return messages[:count]


async def write_like(store, reader, signal, variant, request, items, lessons, text):
    """One scene of a plain chat: a new conversation that opens with `text`,
    under the logged system prompt if there was one. An empty text (the
    model wrote fewer messages than asked) is a scene that did not build."""
    row = {
        "id": f"{signal['id']}#v{variant}",
        "signal_id": signal["id"],
        "signal": {k: signal.get(k) for k in ("type", "source", "lesson", "generality", "session", "from")},
        "variant": variant,
        "topic": None,
        "scene": {"request": text} if text else {"error": "no message written"},
        "teacher_note": P.teacher_note(signal),
        "context_mode": "inline" if has_source_context(asked(request)) else "question",
    }
    if text:
        frame = frame_from_request(request, "chat")
        system = [{"role": "system", "content": frame["system"]}] if frame["system"] else []
        row.update(
            messages=system + [{"role": "user", "content": text}],
            tools=[],
            problems=[],
            final_files={},
        )
        if row["context_mode"] == "inline" and not has_source_context(text):
            row["problems"] = ["source context missing from the new request"]
        if row["context_mode"] == "inline":
            question = re.search(r"(?ims)^\s*question\s*:(.*)", text)
            if question and re.search(r"(?i)\((?:from|source)\s*:", question[1]):
                row["problems"].append("source citation included in the question")
    else:
        row["problems"] = [row["scene"]["error"]]
    row["checks"], row["drop"], row["why"] = await check(
        row, signal, items, reader, lessons, plain=True
    )
    return row


async def scene_row(store, reader, signal, v, request, items, lessons, workdir, text):
    """One scene with its retries, as (row, None); (None, the last error)
    after the last retry; or (Stopped, None), returned and not raised so the
    scenes answered beside it are still saved. `text` is the new message of a
    plain chat's scene, None for a scene with tools."""
    for wait in (*RETRY_WAITS, None):
        try:
            if text is not None:
                return await write_like(store, reader, signal, v, request, items, lessons, text), None
            return await write_one(store, reader, signal, v, request, items, lessons, workdir), None
        except Stopped as stop:
            return stop, None
        except Exception as exc:
            logger.warning("practice_scene_failed %s#v%s: %s: %s", signal["id"], v, type(exc).__name__, exc)
            if wait is None:
                return None, exc
            await asyncio.sleep(wait)


def written_requests(store, signal_id, replacing=()):
    """The opening messages of a lesson's scenes written so far."""
    with store.connect() as db:
        rows = db.execute(
            "SELECT json_extract(payload,'$.scene.request'), json_extract(payload,'$.variant') FROM practice"
            " WHERE model_id=? AND signal_id=? AND " + NOT_CONTRAST + " AND COALESCE(json_extract(payload,'$.legacy_missing_context'),0)=0 ORDER BY created",
            (store.model_id, signal_id),
        ).fetchall()
    return [text for text, variant in rows if isinstance(text, str) and variant not in replacing]


async def write(store, reader, per_signal, *, limit=None, kept=0, most=0, contrast=0, seconds=None):
    """Write missing scenes until done, the user returns or `seconds` pass.
    With kept, rounds go on while a lesson is short of kept scenes (wanted);
    then each lesson's contrast scenes. Returns how many scenes were written
    (kept or not)."""
    from ..reading.store import signals

    deadline = time.monotonic() + seconds if seconds else None
    await asyncio.to_thread(retire_contextless, store)
    if contrast > 0:
        await asyncio.to_thread(retire_legacy_contrast, store)
    lessons = [(s["session"], s["lesson"]) for s in await asyncio.to_thread(signals, store) if s.get("lesson")]
    done = 0
    while True:
        todo = await asyncio.to_thread(
            *((wanted, store, per_signal, kept, most) if kept else (wanted, store, per_signal))
        )
        if not todo:
            break
        n, stopped = await write_round(store, reader, todo[:limit] if limit else todo, lessons, deadline)
        done += n
        if stopped:
            return done
        if not n or not kept:
            break
    todo = await asyncio.to_thread(wanted_contrast, store, contrast)
    n, _ = await write_contrast(store, reader, todo[:limit] if limit else todo, deadline)
    return done + n


def past(deadline):
    return deadline is not None and time.monotonic() > deadline


async def write_round(store, reader, todo, lessons, deadline):
    """One round of scenes: (how many were written, stopped early)."""
    from ..reading.extract import workdir_of

    done = 0
    failed, last = 0, None
    for signal, variants in todo:
        if past(deadline):
            return done, True
        request, items = await asyncio.to_thread(source, store, signal)
        if not request:
            continue
        workdir = workdir_of([(None, request, None, None)])
        # A plain chat (no tools): every missing scene is a new message of the
        # kind the user sent, all written in one answer.
        plain = not request.get("tools") and bool(asked(request))
        texts = None
        if plain:
            for wait in (*RETRY_WAITS, None):
                try:
                    texts = await like_messages(
                        reader, request, len(variants),
                        await asyncio.to_thread(answered, store, signal),
                        await asyncio.to_thread(written_requests, store, signal["id"], variants),
                    )
                    break
                except Stopped:
                    return done, True
                except Exception as exc:
                    logger.warning("practice_scene_failed %s: %s: %s", signal["id"], type(exc).__name__, exc)
                    last = exc
                    if wait is None:
                        break
                    await asyncio.sleep(wait)
            if texts is None:
                failed += 1
                if failed >= FAILED_IN_A_ROW:
                    raise PracticeFailed(f"{type(last).__name__}: {last}") from last
                continue

        # Scenes do not share a workspace (each builds its own from its
        # files): AT_ONCE of them are written and checked at the same time.
        for start in range(0, len(variants), AT_ONCE):
            got = await asyncio.gather(
                *(
                    scene_row(
                        store, reader, signal, v, request, items, lessons, workdir,
                        (texts[variants.index(v)] if variants.index(v) < len(texts) else "") if plain else None,
                    )
                    for v in variants[start : start + AT_ONCE]
                )
            )
            stopped = False
            for row, error in got:
                if isinstance(row, Stopped):
                    stopped = True
                elif row is None:
                    failed += 1
                    last = error
                else:
                    failed = 0
                    await asyncio.to_thread(save, store, row)
                    done += 1
            if stopped or past(deadline):
                return done, True
            if failed >= FAILED_IN_A_ROW:
                raise PracticeFailed(f"{type(last).__name__}: {last}") from last
    return done, False


async def write_contrast(store, reader, todo, deadline):
    """Each lesson's contrast scenes (Config.practice_contrast): everyday
    messages to an assistant with no system prompt where the lesson has
    nothing to do with a good answer, and the served model's own answer to
    each, without any note. Trained along that answer, they keep the base's
    behaviour where the lesson does not belong. (written, stopped early)."""
    from .checks import plain_answer

    done = 0
    for signal, numbers in todo:
        if past(deadline):
            return done, True
        try:
            texts = await contrast_messages(reader, signal, len(numbers))
        except Stopped:
            return done, True
        except Exception as exc:  # noqa: BLE001 - contrast is optional; the lesson still trains
            logger.warning("contrast_failed %s: %s: %s", signal["id"], type(exc).__name__, exc)
            continue

        async def one(n, text, signal=signal):
            row = {
                "id": f"{signal['id']}#c{n}",
                "signal_id": signal["id"],
                "signal": {k: signal.get(k) for k in ("type", "source", "lesson", "generality", "session", "from")},
                "contrast": True,
                "contrast_revision": CONTRAST_REVISION,
                "variant": n,
                "scene": {"request": text},
                "teacher_note": "",
                "messages": [{"role": "user", "content": text}] if text else [],
                "tools": [],
                "checks": {},
                "drop": None if text else "built",
                "why": {},
            }
            if text:
                answer = await plain_answer(reader, row["messages"])
                if answer:
                    row["teacher_answer"] = answer
                else:
                    row["drop"] = "changes"
            return row

        padded = texts + [""] * (len(numbers) - len(texts))
        for start in range(0, len(numbers), AT_ONCE):
            try:
                rows = await asyncio.gather(
                    *(one(n, t) for n, t in zip(numbers[start : start + AT_ONCE], padded[start : start + AT_ONCE], strict=True))
                )
            except Stopped:
                return done, True
            for row in rows:
                await asyncio.to_thread(save, store, row)
                done += 1
            if past(deadline):
                return done, True
    return done, False


CONTRAST_FAMILIES = (
    ("code", "Ask for code and an explanation, or show a complete failing code example with its input and ask for a reasoned fix."),
    ("explanation", "Ask for a detailed technical or factual explanation of how or why something works. No email drafts, poems or plans."),
    ("creative", "Ask for a developed story, scene or detailed character profile, not a short poem, a list of names or an email."),
    ("planning", "Ask for a multi-step plan with reasons and concrete constraints. No standalone letter or email drafts."),
)


async def contrast_messages(reader, signal, count):
    """Different task families, not eight short everyday questions."""
    guide = timeline.clip(signal.get("text") or "", 400).strip()
    groups = [("everyday", "", count)] if count < len(CONTRAST_FAMILIES) else [
        (kind, instruction, count // len(CONTRAST_FAMILIES) + (i < count % len(CONTRAST_FAMILIES)))
        for i, (kind, instruction) in enumerate(CONTRAST_FAMILIES)
    ]
    out, seen = [], set()
    for kind, instruction, number in groups:
        template = P.CONTRAST_FAMILY if instruction else P.CONTRAST
        prompt = template.format(lesson=signal["lesson"], feedback=guide or signal["lesson"],
                                 count=number, family=kind, instruction=instruction)
        got = await reader.ask(prompt, P.LIKE_SCHEMA, "dream", temperature=0.8, max_tokens=300 + 150 * number)
        added = 0
        for text in got.get("messages") or []:
            text = text.strip() if isinstance(text, str) else ""
            key = " ".join(text.lower().split())
            placeholder = re.search(r"(?<!\w)\[(?:code|paste (?:code|data)|insert (?:code|data|text)(?: here)?)\]", text, re.I)
            if text and key not in seen and not placeholder:
                seen.add(key)
                out.append(text)
                added += 1
                if added >= number:
                    break
    return out[:count]
