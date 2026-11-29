"""Local interface contract shared by the browser, terminal and CLI.

Optional v2 tables are read as recorded. This module never derives scoreboard
values from training metrics and never migrates the worker's database.
"""

import asyncio
import hashlib
import ipaddress
import json
import logging
import math
import shutil
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import fields, replace
from pathlib import Path
from urllib.parse import urlparse

import httpx
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from . import NAME, __version__
from .config import Config
from .interface_copy import terse
from .log import SCHEMA, Store


def interface_data_dir():
    from .platform import data_dir

    return data_dir()


class ReadOnlyStore(Store):
    """No mkdir, chmod, schema migration, journal change or disk write."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.path = self.root / "experience.sqlite3"

    @contextmanager
    def connect(self):
        if self.path.exists():
            db = sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)
        else:
            # An uninitialized installation has an empty in-memory view only.
            db = sqlite3.connect(":memory:")
            db.executescript(SCHEMA)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        try:
            yield db
        finally:
            db.close()


def rows(store, table, order):
    # All identifiers are internal constants. Missing v2 tables mean waiting,
    # not zero measured errors or zero drift.
    with store.connect() as db:
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
        ).fetchone():
            return []
        return [
            dict(row) for row in db.execute(f"SELECT * FROM {table} ORDER BY {order}")
        ]


def model_scope(store, model, project=None):
    """The UI names models by their served id (songe/...); work is stored
    under the registry key (publisher/...). Both resolve to the same scope.
    A project (or a learner key naming one) selects that project's learner."""
    if not model:
        return store
    from .log import split_learner
    from .models.registry import find

    model, named = split_learner(model)
    row = find(store, model)
    return store.scoped(row["id"] if row else model, project or named)


class UnknownVersion(ValueError):
    code = "unknown_version"


class UnknownProject(LookupError):
    code, status = "unknown_project", 409


class ScopeMismatch(UnknownProject):
    code, status = "scope_mismatch", 404


def learner_of(store, model, project):
    """The learner key for a resolved model and a request's project field;
    None keeps the model's own learner. A project must have been registered
    on that model (a request with X-Songe-Project, or setup)."""
    if project is None:
        return model
    from .log import learner_key, split_learner
    from .models.registry import valid_project

    valid_project(project)
    model = split_learner(model)[0]
    if not model or project not in (store.get("projects") or {}).get(model, []):
        raise UnknownProject(f"Unknown project {project} for model {model}")
    return learner_key(model, project)


def note_sources(learner, notes):
    """Each note's evidence in the client's session entries: {note id:
    (entry ids, newest received, the user's words)}. A note's signals carry
    the user's words; the entries are matched on them."""
    from . import entries
    from .reading.store import signals

    said = {s["id"]: s.get("text") or "" for s in signals(learner)}
    turns = entries.user_turns(learner)
    out = {}
    for note in notes:
        found = entries.sources(turns, [said.get(i, "") for i in note.get("signals") or []]) if turns else []
        out[note.get("id")] = (
            [e for e, _, _ in found],
            max((r for _, r, _ in found), default=None),
            found[0][2] if found else None,
        )
    return out


def latest_cycle(config, store, key, scheduler):
    """The learner's cycle under way, else its newest finished one, else None."""
    from .cycle import cycles, upcoming
    from .log import split_learner
    from .models.registry import model_config

    model = split_learner(key)[0]
    learner = store.scoped(key)
    activity = dream_activity(store, scheduler).get(key) if scheduler else None
    learner_config = model_config(config, store, key)
    if activity:
        return upcoming(learner_config, learner, model, activity)
    running = [n for n in learner.nights() if n["status"] in {"running", "interrupted", "waiting"}]
    if running:
        from .cycle import night_cycle

        return night_cycle(learner_config, learner, running[-1], model)
    found = cycles(learner_config, learner, model, 1)
    return found[0] if found else None


def press_cycle(store, key):
    """The cycle a Deep Dream press is for: the learner's night under way, or
    the next night's id."""
    from .cycle import cycle_id

    learner = store.scoped(key)
    under_way = [n for n in learner.nights() if n["status"] in {"running", "interrupted", "ready", "waiting"}]
    if under_way:
        return cycle_id(under_way[-1]["id"])
    with store.connect() as db:
        last = db.execute("SELECT MAX(id) FROM nights").fetchone()[0] or 0
    return cycle_id(last + 1)


def learner_state(store, key, scheduler=None, config=None):
    """One project learner's state (GET /api/state?model=M&project=P): its
    served version, its notes, its Dreams. Nothing of another project's."""
    from datetime import datetime, timezone

    from . import quick
    from .log import split_learner
    from .models.registry import auto_dream, find

    def when(t):
        return datetime.fromtimestamp(t, timezone.utc).isoformat() if t else None

    model, project = split_learner(key)
    learner = store.scoped(key)
    current = learner.get("current")
    versions = learner.versions()
    adapter = next(
        (v for v in versions if v["id"] == current and not (v["id"] == "base" or v["id"].startswith("base-"))),
        None,
    )
    notes = quick.active(learner)
    found = note_sources(learner, notes)
    return {
        "schema": 2,
        "status": {
            "paused": bool(store.get("paused")),
            "requests_in_flight": sum(scheduler.in_flight.values()) if scheduler else 0,
        },
        "learner": {
            "model": model,
            "project": project,
            "auto_dream": auto_dream(store, find(store, model) | {"id": key}),
            "adapter": {"version": adapter["id"], "adopted_at": when(adapter["created"])} if adapter else None,
            "versions": [
                {"id": v["id"], "created_at": when(v["created"]), "retained": True,
                 "current": v["id"] == current}
                for v in versions
            ],
        },
        "notes": [
            {"id": n.get("id"), "rule": n["text"], "scope": "project", "state": "active",
             "source_kind": "user", "source_entries": found[n.get("id")][0],
             # Changed when written or reworded; the newest evidence when later.
             "modified_at": when(max(t for t in (n.get("added_at"), found[n.get("id")][1]) if t)
                                 if n.get("added_at") or found[n.get("id")][1] else None),
             # Why it applies here: the user's own words, when an entry holds them.
             "why": f"you said: {' '.join(found[n.get('id')][2].split())[:200]}" if found[n.get("id")][2] else None}
            for n in notes
        ],
        "cycle": latest_cycle(config, store, key, scheduler) if config is not None else None,
        "nights": [
            {"id": n["id"], "status": n["status"], "reason": (n.get("record") or {}).get("reason")}
            for n in learner.nights()
        ],
    }


def recordings_note(config, store):
    """A plain note when the recordings are over their size limit: what is
    over it has not been learned from yet, so it is kept (recordings.py)."""
    from .recordings import over_limit
    from .wording import recordings_note as note

    path = getattr(store, "path", None)
    over = over_limit(config, store) if path is not None and path.exists() else None
    return note(*over) if over else None


def restoring(store):
    """A version being rebuilt for a return: which one and how far along."""
    current = store.get("restoring")
    if not current:
        return None
    from .models.library import model_name
    from .sleep.fuse import PROGRESS

    try:
        fraction = json.loads((store.root / PROGRESS).read_text(encoding="utf-8"))[
            "fraction"
        ]
    except (OSError, ValueError, KeyError, TypeError):
        fraction = 0.0
    return {
        "version": current.get("version"),
        "model": model_name(current["model"]) if current.get("model") else "",
        "fraction": fraction,
    }


def settings(config, store):
    from .cloud import summary as cloud_summary

    return {
        "model": config.model,
        "upstream": config.upstream,
        "schedule_default_seconds": config.idle_default_seconds,
        "replace_loaded_model": config.replace_loaded_model,
        # Learn with a cloud model: what it uses, never the key itself.
        "cloud": cloud_summary(store),
    }


def original_download_plan(store, model):
    """What downloading a GGUF model's original weights would fetch, where
    to, and whether there is room: asked before anything is downloaded."""
    from .models.convert import download_plan
    from .models.registry import model_config, resolve

    model = resolve(store, model)
    config = model_config(Config.load(store.root), store, model)
    return download_plan((config.model_ref or {}).get("path") or "")


def snapshot(config, store, scheduler=None, *, live=False, release=None, lean=False):
    from .learning_summary import summaries as learning_summaries
    from .models import library, registry
    from .status import activity
    from .upgrade import RUNNING_INSTALL, install_token, notice

    release = release or {
        "service_version": __version__,
        "service_install": RUNNING_INSTALL,
    }

    def deleted(model):
        # Deleted from the model library, never trained and Off: that is
        # history, not a choice, so it is not listed.
        row = registry.find(store, model["id"])
        recorded = ((row or {}).get("config") or {}).get("model_ref") or {}
        library_dir = Path(config.models_dir) if config.models_dir else None
        return (
            bool(recorded.get("path"))
            and library_dir is not None
            and Path(recorded["path"]).is_relative_to(library_dir)
            and not Path(recorded["path"]).exists()
            and model.get("learning_level") == "off"
            and not model.get("last_trained")
        )

    # An embedding model can never chat, learn or be picked in an agent:
    # it is not listed at all (#72), not listed as "Not supported yet".
    models = [
        m
        for m in library.summaries(config, store, scheduler)
        if not deleted(m) and not library.embedding_row(m)
    ]
    nights = store.nights()
    scoreboard = rows(store, "scoreboard", "day, model_version")
    # lean: the learning page reads only status, cycle and models; the
    # classic dashboard's learning summary and pipeline metrics are skipped.
    learning = {} if lean else learning_summaries(store, models, nights, scoreboard)
    models = [
        m
        | {
            "learning": learning.get(m["id"]),
            "pipeline": {} if lean else model_scope(store, m["id"]).pipeline(),
        }
        for m in models
    ]
    for model in models:
        for key in ("reason", "last_result"):
            if model.get(key):
                model[key] = terse(model[key])
    from .models.names import catalog

    aliases = catalog(config, store)
    current = store.version()
    previous = store.version(store.get("previous")) if store.get("previous") else None
    for night in nights:
        if night.get("record", {}).get("reason"):
            night["reason_label"] = terse(night["record"]["reason"])
        model = night.get("model_id") or store.get("primary_model")
        scoped = store.scoped(model) if model else store
        serving = scoped.version()
        if model:
            night["model"] = aliases.get(model, model)
        night["can_return"] = bool(
            night["status"] == "accepted"
            and any(
                v["night"] == night["id"]
                for v in (
                    scoped.versions() if model else rows(store, "versions", "created")
                )
            )
            and (not serving or night["id"] != serving["night"])
        )
    slices = rows(store, "slices", "started")
    active_slice = next((s for s in reversed(slices) if s["ended"] is None), None)
    active_night = next(
        (n for n in reversed(nights) if n["status"] in {"running", "ready"}), None
    )
    training_model = getattr(scheduler, "active_model", None) if live else None
    training = None
    if live and (active_night or getattr(scheduler, "process", None)):
        training_model = training_model or (active_night or {}).get("model")
        training = {
            "model": training_model,
            "phase": "calibrate"
            if getattr(scheduler, "calibrating", False)
            else (active_night or {}).get("phase", "record"),
            "progress": (active_night or {}).get("progress", 0),
            "data_progress": ((active_night or {}).get("record") or {}).get(
                "data_progress"
            ),
        }
        if training["phase"] == "calibrate":
            scoped = store.scoped(training_model) if training_model else store
            training["data_progress"] = scoped.get("calibration_progress")
        progress = training["data_progress"]
        if (
            progress
            and progress.get("phase") == "train"
            and training["phase"] in {"train", "distill"}
        ):
            accumulation = (
                registry.model_config(config, store, training_model).accumulation
                if training_model
                else config.accumulation
            )
            training["step"] = progress.get(
                "step", math.ceil(progress["completed"] / accumulation)
            )
            training["total_steps"] = progress.get(
                "total_steps", math.ceil(progress["total"] / accumulation)
            )
    if training_model:
        training_model = aliases.get(training_model, training_model)
        if training:
            training["model"] = training_model
    paused = store.get("paused", False)
    state = "awake"
    if live and not paused:
        if active_night and active_night["status"] == "ready":
            state = "ready"
        elif active_slice or active_night or training:
            state = "settling"
    reason = (
        getattr(scheduler, "reason", "experience pending")
        if live
        else "service stopped"
    )
    if paused:
        reason = "Paused" if live else "paused · service stopped"
    status = activity(
        config,
        store,
        scheduler,
        training,
        models,
        live=live,
        ready=active_night
        if active_night and active_night["status"] == "ready"
        else None,
    )
    status["model"] = aliases.get(status["model"], status["model"])
    # Order by registry ids before aliasing; grouping keeps first appearance.
    models = library.order_models(models, store.get(registry.ORDER_KEY, []))
    models = [m | {"id": aliases.get(m["id"], m["id"])} for m in models]
    pipelines = {m["id"]: m["pipeline"] for m in models}
    models = library.group_models(models)
    return {
        "schema": 1,
        "installation_id": store.get("installation_id"),
        "product": NAME,
        **(release if live else {}),
        "service_replaced": live and release["service_install"] != install_token(),
        "upgrade_notice": notice(
            store.root,
            version=release["service_version"] if live else None,
            token=release["service_install"] if live else None,
        ),
        "recordings_note": recordings_note(config, store),
        "model": config.public_model
        if config.model
        else "models"
        if config.exposed_models
        else "uninitialized",
        "models": models,
        "pipeline": pipelines,
        "training_model": training_model,
        "training": training,
        "state": state,
        "service_running": live,
        "idle_seconds": int(max(0, time.monotonic() - scheduler.last_traffic))
        if live and scheduler and hasattr(scheduler, "last_traffic")
        else None,
        "version": current,
        "paused": paused,
        "reason": terse(reason),
        "activity": status,
        # While a Dream trains or measures: how busy the GPU is (one line).
        "gpu": gpu_line(scheduler) if live else None,
        # The training device and, roughly, the largest model it can train.
        "machine": machine_line(config),
        "restoring": restoring(store),
        "slice": active_slice,
        "data_progress": training["data_progress"]
        if training
        else (nights[-1].get("record") or {}).get("data_progress")
        if nights
        else None,
        "nights": nights,
        "scoreboard": scoreboard,
        "settings": settings(config, store),
        "can_undo": previous is not None and len(models) <= 1,
        "teacher_gain": store.get("teacher_gain"),
        "calibration": store.get("calibration"),
        "cycle": {"models": cycle_section(config, store, models, scheduler)},
    }


def dream_activity(store, scheduler):
    """In-progress Dream work by registry key (the UI uses the served id):
    reading and practice, or calibrating before the first training."""
    activity = dict(getattr(scheduler, "reading_activity", None) or {})
    measuring = getattr(scheduler, "active_model", None)
    if getattr(scheduler, "calibrating", False) and measuring and measuring not in activity:
        # Calibrating before the first training: part of this Dream.
        activity[measuring] = {
            "stage": "train",
            "started_at": getattr(scheduler, "calibration_started", None),
            "trigger": "idle",
            "calibration": store.scoped(measuring).get("calibration_progress"),
        }
    return activity


def gpu_line(scheduler):
    if not (scheduler and getattr(scheduler, "process", None)):
        return None
    from .platform.common import gpu_usage

    return gpu_usage()


def machine_line(config):
    from .capacity import machine
    from .platform import current

    try:
        return machine(current(), config)
    except Exception:  # noqa: BLE001 - optional information only
        return None


def cycle_section(config, store, models, scheduler=None):
    """The Learning cycle per model (docs/CONTRACTS.md); a model whose record
    cannot be built is null rather than taking the dashboard down."""
    from .cycle import model_learning
    from .models.registry import find, model_config

    activity = dream_activity(store, scheduler)
    out = {}
    for m in models:
        row = find(store, m["id"])
        if row is None:
            # Listed by the model server but never registered (live: LM
            # Studio's embedding model): nothing to learn, no record, and no
            # error logged every refresh.
            continue
        try:
            out[m["id"]] = model_learning(
                model_config(config, store, m["id"]),
                model_scope(store, m["id"]),
                m["id"],
                activity.get(row["id"] if row else m["id"]),
            )
        except Exception:  # noqa: BLE001 - one model's record never hides the rest
            logging.getLogger("songe").exception("cycle_record_failed")
            out[m["id"]] = None
    return out


def state_sections(data):
    """Independent revision domains, also used for the browser's first paint."""
    models = data["models"]

    def inventory(model):
        result = {
            k: v
            for k, v in model.items()
            if k
            not in {
                "learning",
                "pipeline",
                "versions",
                "version",
                "last_result",
                "last_update",
                "last_status",
            }
        }
        if "files" in result:
            result["files"] = [
                {k: v for k, v in f.items() if k != "pipeline"} for f in result["files"]
            ]
        return result

    from .wording import status_lines

    return {
        "status": {
            k: v
            for k, v in data.items()
            if k
            not in {
                "models",
                "nights",
                "scoreboard",
                "teacher_gain",
                "calibration",
                "cycle",
            }
        }
        # The Now and Next lines in the words `songe status` prints, so the
        # page and the terminal say the same thing for the same state.
        | {"lines": dict(status_lines(data))},
        "cycle": data.get("cycle", {"models": {}}),
        "models": {"models": [inventory(m) for m in models]},
        "learning": {
            "models": [
                {
                    "id": m["id"],
                    "name": m.get("name"),
                    "learning": m.get("learning"),
                }
                for m in models
            ],
            "scoreboard": data["scoreboard"],
            "teacher_gain": data["teacher_gain"],
        },
        "versions": {
            "models": [
                {
                    "id": m["id"],
                    "name": m.get("name"),
                    "versions": m.get("pipeline", {}).get(
                        "versions", m.get("versions", [])
                    ),
                }
                for m in models
            ],
            "nights": [
                n for n in data["nights"] if n["status"] not in {"running", "ready"}
            ],
        },
    }


def section_revisions(sections):
    return {
        key: hashlib.sha256(
            json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()[:20]
        for key, value in sections.items()
    }


def progress_text(progress):
    if not progress:
        return ""
    label = "Scoring" if progress["phase"] == "score" else "Learning"
    text = f"{label}: {progress['completed']}/{progress['total']} {progress['unit']}"
    eta = progress.get("eta_seconds")
    if eta is not None and eta > 0:
        text += f" · ETA {eta:.0f}s"
    return text


def set_model_learning(store, payload):
    from .models import registry
    from .models.library import materialize

    if "level" in payload:
        if payload["level"] not in registry.LEARNING_LEVELS:
            raise ValueError("Learning level: off | new | all")
    elif not isinstance(payload.get("enabled"), bool):
        raise ValueError("enabled: true | false")
    materialize(Config.load(store.root), store, payload.get("model"))
    if "level" in payload:
        changed = registry.set_learning(store, payload.get("model"), payload["level"])
    else:
        changed = registry.enable(store, payload.get("model"), payload.get("enabled"))
    registry.mark_chosen(store, payload.get("model"))
    return changed


def forget_experience(store):
    from .cli import require_stopped_worker

    store.set("paused", True)
    store.set("requested_sleep", False)
    store.set("requested_model", None)
    with require_stopped_worker(store.root):
        store.forget()
        with store.connect() as db:
            retained = [dict(r) for r in db.execute("SELECT * FROM versions")]
        keep = {
            Path(v[k]).resolve()
            for v in retained
            for k in ("adapter", "artifact", "training_adapter")
            if v.get(k)
        }
        from .models.convert import forget_derived

        configured_base = Config.load(store.root).model
        if configured_base:
            keep.add(Path(configured_base).resolve())
        from .artifacts.storage import artifact_roots, collect_scratch, prune_roots
        from .models import registry
        from .sleep.calibrate import collect_calibration

        for model in registry.entries(store):
            base = model["config"].get("model")
            if base:
                keep.add(Path(base).resolve())
        forget_derived(store.root, keep)
        collect_calibration(store.root, store, leased=True)
        collect_scratch(store)
        for path in (
            path
            for directory in artifact_roots(store.root)
            for path in (directory / "versions").glob("night-*/*")
        ):
            if path.name != "songe_work.json" and not any(
                k == path.resolve() or k.is_relative_to(path.resolve()) for k in keep
            ):
                shutil.rmtree(path) if path.is_dir() else path.unlink()
        store.set("deep_rebuild_requested", True)
        # Cached gate references are prompts from recorded conversations.
        shutil.rmtree(store.root / "gate-references", ignore_errors=True)
        from .sleep.cleanup import collect_work

        collect_work(store, Config.load(store.root))
        prune_roots(store)


def return_target(store, payload):
    if payload.get("version"):
        target = store.version(payload["version"])
    elif "night" in payload:
        target = next(
            (v for v in store.versions() if v["night"] == payload["night"]), None
        )
    else:
        if not store.get("previous"):
            # Nothing to go back to is the normal state before a Deep Dream.
            raise ValueError(
                "No earlier version yet · a Deep Dream that passes its checks adds one"
            )
        target = store.version(store.get("previous"))
    if not target:
        raise UnknownVersion("Version not retained")
    if target["id"] == store.get("current"):
        raise RuntimeError("Version already current")
    return target


def local_host(host):
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def guard(request, mutation=False):
    origin = request.headers.get("origin")
    if origin and (
        origin != str(request.base_url).rstrip("/")
        or not local_host(urlparse(origin).hostname)
    ):
        return JSONResponse({"error": "Origin rejected"}, 403)
    if (
        mutation
        and request.headers.get("content-type", "").split(";")[0].strip().lower()
        != "application/json"
    ):
        return JSONResponse({"error": "JSON required"}, 415)
    if (
        not local_host(request.url.hostname)
        or not request.client
        or not local_host(request.client.host)
    ):
        return JSONResponse({"error": "Loopback required"}, 403)
    return None


async def json_object(request):
    value = await request.json()
    if not isinstance(value, dict):
        raise ValueError("JSON object required")
    return value


def api_routes(config, store, scheduler=None, *, release=None):
    from .upgrade import RUNNING_INSTALL, install_token

    release = release or {
        "service_version": __version__,
        "service_install": RUNNING_INSTALL,
    }
    lock = asyncio.Lock()

    async def read(request):
        if rejected := guard(request):
            return rejected
        # CLI catch-up and restart health checks must not scan model libraries.
        if (
            request.url.path == "/api/state"
            and request.query_params.get("service") == "1"
        ):
            return JSONResponse(
                {
                    "schema": 1,
                    "installation_id": store.get("installation_id"),
                    "service_running": True,
                    "service_replaced": release["service_install"] != install_token(),
                    "requests_in_flight": sum(scheduler.in_flight.values())
                    if scheduler
                    else 0,
                    "features": {"project_scope": True, "session_entries": True},
                    **release,
                },
                headers={"Cache-Control": "no-store"},
            )
        if request.url.path == "/api/state" and "project" in request.query_params:
            from .models.registry import resolve

            try:
                key = learner_of(
                    store,
                    await asyncio.to_thread(resolve, store, request.query_params.get("model")),
                    request.query_params["project"],
                )
                data = await asyncio.to_thread(learner_state, store, key, scheduler, config)
            except UnknownProject as exc:
                return JSONResponse({"error": terse(exc), "code": exc.code}, exc.status)
            except ValueError as exc:
                return JSONResponse({"error": terse(exc)}, 400)
            return JSONResponse(data, headers={"Cache-Control": "no-store"})
        # ?view=cycle: only what the learning page shows (status, cycle, models).
        lean = request.query_params.get("view") == "cycle"
        try:
            data = await asyncio.to_thread(
                snapshot, config, store, scheduler, live=True, release=release, lean=lean
            )
        except sqlite3.Error as exc:
            return JSONResponse({"error": f"Local store unavailable: {exc}"}, 503)
        path = request.url.path
        if path == "/api/state":
            sections = state_sections(data)
            if lean:
                sections = {k: sections[k] for k in ("status", "cycle", "models")}
            revisions = section_revisions(sections)
            etag = '"' + section_revisions({"state": data})["state"] + '"'
            headers = {"ETag": etag, "Cache-Control": "private, no-cache"}
            if etag in [
                tag.strip()
                for tag in request.headers.get("if-none-match", "").split(",")
            ]:
                return Response(status_code=304, headers=headers)
            if "revisions" in request.query_params:
                try:
                    known = json.loads(request.query_params["revisions"])
                    if not isinstance(known, dict):
                        raise ValueError
                except (ValueError, TypeError):
                    return JSONResponse(
                        {"error": "revisions must be a JSON object"}, 400
                    )
                changed = {
                    key: value
                    for key, value in sections.items()
                    if known.get(key) != revisions[key]
                }
                if not changed:
                    return Response(status_code=304, headers=headers)
                return JSONResponse(
                    {"revisions": revisions, "sections": changed}, headers=headers
                )
            return JSONResponse(data | {"revisions": revisions}, headers=headers)
        if path == "/api/nights":
            data = data["nights"]
        elif "id" in request.path_params:
            data = next(
                (n for n in data["nights"] if n["id"] == request.path_params["id"]),
                None,
            )
            if data is None:
                return JSONResponse({"error": "Night not found"}, 404)
        elif path == "/api/scoreboard":
            data = data["scoreboard"]
        elif path == "/api/settings":
            data = data["settings"]
        return JSONResponse(data, headers={"Cache-Control": "no-store"})

    async def control(request):
        if rejected := guard(request, True):
            return rejected
        identity = request.headers.get("x-songe-installation")
        if identity is not None and identity != store.get("installation_id"):
            return JSONResponse({"error": "Songe installation mismatch"}, 409)
        try:
            payload = await json_object(request)
            action = payload.get("action")
            if request.url.path == "/api/return":
                action = "undo"
            if action not in {
                "pause",
                "resume",
                "sleep_now",
                "dream",
                "undo",
                "forget",
                "shutdown",
                "model",
                "auto_dream",
                "download_original",
                "download_plan",
                "remove_lesson",
                "undo_quick",
                "cancel",
                "seen",
            }:
                raise ValueError("Unknown control action")
            if action == "forget" and payload.get("confirm") is not True:
                raise ValueError("Forget: confirm=true required")
            async with lock:
                if action == "shutdown":
                    if identity != store.get("installation_id"):
                        return JSONResponse(
                            {"error": "Songe installation ID required"}, 409
                        )
                    if not scheduler or not getattr(scheduler, "shutdown", None):
                        raise RuntimeError(
                            "Shutdown unavailable · stop service before uninstall"
                        )
                    scheduler.shutdown()
                elif action == "model":
                    from .models.registry import resolve

                    changed = await asyncio.to_thread(
                        set_model_learning, store, payload
                    )
                    model = resolve(store, payload.get("model"))
                    if (
                        changed
                        and scheduler
                        and getattr(scheduler, "active_model", None) == model
                    ):
                        scheduler.interrupt("learning level changed")
                elif action == "seen":
                    # The user looked at this Dream's report.
                    from .cycle import mark_seen
                    from .models.registry import resolve

                    model = learner_of(store, resolve(store, payload.get("model")), payload.get("project"))
                    if not isinstance(payload.get("id"), str):
                        raise ValueError("id: the Dream's id")
                    if payload["id"] == "stopped":  # the "Deep Dream stopped" note, closed
                        await asyncio.to_thread(model_scope(store, model).set, "dream_stopped", None)
                        return JSONResponse({"ok": True})
                    if payload["id"] == "measured":  # the "measured this machine" note, closed
                        await asyncio.to_thread(model_scope(store, model).set, "machine_measured", None)
                        return JSONResponse({"ok": True})
                    await asyncio.to_thread(mark_seen, model_scope(store, model), payload["id"])
                    return JSONResponse({"ok": True})
                elif action == "cancel":
                    # Throw the Dream under way away (pause only suspends it).
                    if not hasattr(scheduler, "cancel"):
                        return JSONResponse({"error": "Scheduler unavailable"}, 503)
                    from .models.registry import resolve

                    model = learner_of(store, resolve(store, payload.get("model")), payload.get("project"))
                    discarded = await scheduler.cancel(model)
                    if discarded or getattr(scheduler, "cancel_requested", False):
                        # Cancelling ends it all: a pause that held this Dream
                        # (also one still getting ready) goes too, so the
                        # button is back to Dream. A stopped reading alone
                        # leaves a pause as it was.
                        await asyncio.to_thread(store.set, "paused", False)
                    # Work under way with no Dream yet (a measurement, a
                    # reading) is stopped too: say so, not "No Dream".
                    stopped = getattr(scheduler, "cancel_stopped", False)
                    return JSONResponse({
                        "ok": True,
                        "message": "Dream cancelled · what it practised waits for the next Deep Dream"
                        if discarded
                        else "Stopped · no Dream had started yet"
                        if stopped
                        else "No Dream to cancel",
                    })
                elif action == "remove_lesson":
                    # Out of the prompt for new sessions, and never back.
                    from . import quick
                    from .models.registry import resolve

                    model = learner_of(store, resolve(store, payload.get("model")), payload.get("project"))
                    await asyncio.to_thread(
                        quick.remove, model_scope(store, model), payload.get("id")
                    )
                    return JSONResponse({"ok": True, "message": "Preference removed · new sessions no longer get it"})
                elif action == "undo_quick":
                    # Undo a Quick Dream: what it added leaves the prompt.
                    from . import quick
                    from .models.registry import resolve

                    model = learner_of(store, resolve(store, payload.get("model")), payload.get("project"))
                    gone = await asyncio.to_thread(
                        quick.undo, model_scope(store, model), payload.get("id")
                    )
                    return JSONResponse({"ok": True, "message": f"Quick Dream undone · {gone} preference{'s' if gone != 1 else ''} removed from new sessions"})
                elif action == "download_plan":
                    # What songe models <model> download would fetch, shown
                    # before the user says yes; read from the file alone.
                    from .models.library import materialize

                    await asyncio.to_thread(
                        materialize, Config.load(store.root), store, payload.get("model")
                    )
                    return JSONResponse(
                        await asyncio.to_thread(
                            original_download_plan, store, payload.get("model")
                        )
                    )
                elif action == "download_original":
                    # The user's yes to training from a GGUF's original
                    # weights; the next Deep Dream downloads them.
                    from .models.library import materialize
                    from .models.registry import find, resolve, support

                    await asyncio.to_thread(
                        materialize, Config.load(store.root), store, payload.get("model")
                    )
                    model = resolve(store, payload.get("model"))
                    await asyncio.to_thread(
                        model_scope(store, model).set, "download_original", True
                    )
                    row = await asyncio.to_thread(find, store, model)
                    if row and row.get("support") == "unsupported":
                        await asyncio.to_thread(support, store, model, "pending")
                    return JSONResponse({"ok": True, "download_original": True})
                elif action == "auto_dream":
                    # A Dream already under way finishes either way.
                    from .models.library import materialize
                    from .models.registry import resolve, set_auto_dream
                    from .wording import auto_dream_message

                    on = payload.get("on")
                    if not isinstance(on, bool):
                        raise ValueError("on: true | false")
                    await asyncio.to_thread(
                        materialize, Config.load(store.root), store, payload.get("model")
                    )
                    model = learner_of(store, resolve(store, payload.get("model")), payload.get("project"))
                    await asyncio.to_thread(set_auto_dream, store, model, on)
                    return JSONResponse(
                        {"ok": True, "auto_dream": on, "message": auto_dream_message(config, on)}
                    )
                elif action in {"pause", "resume"}:
                    await asyncio.to_thread(store.set, "paused", action == "pause")
                    if action == "pause" and scheduler:
                        scheduler.interrupt("paused")
                elif action == "sleep_now":
                    await asyncio.to_thread(store.set, "requested_sleep", True)
                    # What it waits on, if it cannot start now (never a
                    # request that silently does nothing).
                    waiting = (
                        await scheduler.sleep_wait()
                        if hasattr(scheduler, "sleep_wait")
                        else None
                    )
                    return JSONResponse({"ok": True, "waiting": waiting})
                elif action == "dream":
                    # One model, now: read its new replies whatever the
                    # amount; train too when everything that waits on is met.
                    if not hasattr(scheduler, "dream"):
                        return JSONResponse({"error": "Scheduler unavailable"}, 503)
                    from .models.registry import resolve

                    model = learner_of(store, resolve(store, payload.get("model")), payload.get("project"))
                    kind = payload.get("kind", "deep")
                    if kind not in {"quick", "deep"}:
                        raise ValueError("kind: quick | deep")
                    result = await scheduler.dream(model, kind)
                    already = bool(result.pop("already_running", False))
                    # The cycle a press started or joined, for the client to follow.
                    cycle = (
                        await asyncio.to_thread(press_cycle, store, model)
                        if kind == "deep" and (result.get("started") or already)
                        else None
                    )
                    return JSONResponse(
                        {"ok": True, "kind": kind} | result | {"cycle": cycle, "already_running": already}
                    )
                elif action == "forget":
                    await asyncio.to_thread(store.set, "paused", True)
                    if scheduler:
                        scheduler.interrupt()
                    await asyncio.to_thread(forget_experience, store)
                else:
                    if not scheduler:
                        return JSONResponse({"error": "Scheduler unavailable"}, 503)
                    from .models.registry import resolve

                    model = learner_of(store, resolve(store, payload.get("model")), payload.get("project"))
                    selected = store.scoped(model) if model else store
                    target = return_target(selected, payload)
                    before = selected.get("current")
                    await scheduler.return_to(
                        target["night"], **({"model": model} if model else {})
                    )
                    if payload.get("project") is not None:
                        # A project's undo also stops its Dreams starting on
                        # their own until the user turns them on again.
                        from .models.registry import set_auto_dream

                        await asyncio.to_thread(set_auto_dream, store, model, False)
                        return JSONResponse(
                            {"ok": True, "from": before, "to": target["id"], "auto_dream": False}
                        )
        except UnknownProject as exc:
            return JSONResponse({"error": terse(exc), "code": exc.code}, exc.status)
        except UnknownVersion as exc:
            return JSONResponse({"error": terse(exc), "code": exc.code}, 404)
        except (ValueError, TypeError, KeyError) as exc:
            return JSONResponse({"error": terse(exc)}, 400)
        except (RuntimeError, OSError, sqlite3.Error, httpx.HTTPError) as exc:
            return JSONResponse({"error": terse(exc)}, 409)
        return JSONResponse({"ok": True})

    async def patch(request):
        if rejected := guard(request, True):
            return rejected
        try:
            payload = await json_object(request)
            if not payload or set(payload) - {
                "model",
                "upstream",
                "schedule_default_seconds",
                "replace_loaded_model",
                "cloud",
            }:
                raise ValueError(
                    "Settings: model, upstream, schedule_default_seconds, replace_loaded_model, cloud"
                )
            if "cloud" in payload:
                # Learn with a cloud model: its own store entry, the key goes
                # to the keychain. Turning it on runs the probe first.
                from . import cloud

                async with lock:
                    await asyncio.to_thread(cloud.update, store, payload.pop("cloud"))
                if not payload:
                    return JSONResponse(settings(config, store))
            async with lock:
                changes = {
                    k: v
                    for k, v in payload.items()
                    if k not in {"schedule_default_seconds", "replace_loaded_model"}
                }
                if any(
                    not isinstance(v, str) or not v.strip() for v in changes.values()
                ):
                    raise ValueError("Model and upstream: nonempty strings required")
                if any(v != getattr(config, k) for k, v in changes.items()) and (
                    store.version() or store.nights()
                ):
                    return JSONResponse(
                        {
                            "error": "Model/upstream change: fresh data directory required"
                        },
                        409,
                    )
                if scheduler and any(
                    v != getattr(config, k) for k, v in changes.items()
                ):
                    return JSONResponse(
                        {
                            "error": "Serving binding: stopped service + initialization required"
                        },
                        409,
                    )
                if "replace_loaded_model" in payload:
                    if not isinstance(payload["replace_loaded_model"], bool):
                        raise ValueError("replace_loaded_model: true | false")
                    changes["replace_loaded_model"] = payload["replace_loaded_model"]
                candidate = replace(config, **changes)
                candidate.validate()
                saved = store.get("interface_settings", {})
                if "schedule_default_seconds" in payload:
                    seconds = payload["schedule_default_seconds"]
                    if (
                        isinstance(seconds, bool)
                        or not isinstance(seconds, (float, int))
                        or not math.isfinite(seconds)
                        or seconds <= 0
                    ):
                        raise ValueError(
                            "Schedule default: positive finite seconds required"
                        )
                    candidate.idle_default_seconds = seconds
                await asyncio.to_thread(candidate.save, store.root)
                if candidate != config:
                    await asyncio.to_thread(store.invalidate_pending)
                    if scheduler:
                        scheduler.interrupt()
                await asyncio.to_thread(store.set, "interface_settings", saved)
                for field in fields(config):
                    setattr(config, field.name, getattr(candidate, field.name))
        except (ValueError, TypeError, KeyError) as exc:
            return JSONResponse({"error": terse(exc)}, 400)
        except (OSError, sqlite3.Error) as exc:
            return JSONResponse({"error": terse(exc)}, 409)
        return JSONResponse(settings(config, store))

    async def session_entries(request):
        """A client's new session entries for one project (entries.py)."""
        from .entries import MAX_BYTES, EntryConflict, ingest
        from .models.registry import resolve

        if rejected := guard(request, True):
            return rejected
        if int(request.headers.get("content-length") or 0) > MAX_BYTES:
            return JSONResponse({"error": "At most 4 MiB per request · split the batch",
                                 "code": "batch_too_large"}, 413)
        try:
            payload = await json_object(request)
            if payload.get("schema") != 2:
                raise ValueError("schema: 2")
            if not isinstance(payload.get("project"), str):
                raise ValueError("project: required")
            key = learner_of(
                store,
                await asyncio.to_thread(resolve, store, payload.get("model")),
                payload["project"],
            )
            result = await asyncio.to_thread(
                ingest, store.scoped(key), payload.get("session"), payload.get("entries")
            )
        except UnknownProject as exc:
            return JSONResponse({"error": terse(exc), "code": exc.code}, exc.status)
        except EntryConflict as exc:
            return JSONResponse({"error": str(exc), "code": exc.code, "conflict_ids": exc.conflict_ids}, 409)
        except (ValueError, TypeError) as exc:
            return JSONResponse({"error": terse(exc)}, 400)
        return JSONResponse(result)

    async def flow_read(request):
        if rejected := guard(request):
            return rejected
        from .flow import flow

        model = request.query_params.get("model")
        try:
            data = await asyncio.to_thread(
                flow, model_scope(store, model), every_model=not model
            )
        except sqlite3.Error as exc:
            return JSONResponse({"error": f"Local store unavailable: {exc}"}, 503)
        return JSONResponse(data, headers={"Cache-Control": "no-store"})

    async def cycles_read(request):
        if rejected := guard(request):
            return rejected
        from .cycle import cycles, full_cycle, night_of
        from .models.registry import model_config

        def reading_cycle(wanted):
            # Reading, practice or calibration in progress: the cycle has
            # its id before its night exists.
            from .cycle import upcoming
            from .models.registry import find

            for key, activity in dream_activity(store, scheduler).items():
                row = find(store, key)
                model = (row or {}).get("config", {}).get("public_model") or key
                scoped = store.scoped(key)
                record = upcoming(
                    model_config(config, store, key), scoped, model, activity, every=True
                )
                if record["id"] == wanted:
                    return record
            return None

        project = request.query_params.get("project")

        def load():
            from .log import split_learner
            from .models.registry import resolve

            wanted = request.path_params.get("id")
            if wanted is not None:
                night = night_of(wanted)
                with store.connect() as db:
                    row = db.execute(
                        "SELECT model_id FROM nights WHERE id=?", (night,)
                    ).fetchone()
                if row is None:
                    return None if project is not None else reading_cycle(wanted)
                key = row[0] or store.get("primary_model")
                if project is not None and split_learner(key)[1] != project:
                    raise ScopeMismatch("No such cycle in this project")
                model = split_learner(key)[0]
                scoped = model_scope(store, key)
                return full_cycle(model_config(config, store, key), scoped, model, wanted)
            model = request.query_params.get("model") or store.get("primary_model")
            limit = max(1, min(int(request.query_params.get("limit", 20)), 200))
            key = (
                learner_of(store, resolve(store, model), project)
                if project is not None
                else model
            )
            return cycles(
                model_config(config, store, key), model_scope(store, key), model, limit
            )

        try:
            found = await asyncio.to_thread(load)
        except UnknownProject as exc:
            return JSONResponse({"error": terse(exc), "code": exc.code}, exc.status)
        except ValueError:
            return JSONResponse({"error": "limit must be a number"}, 400)
        if found is None:
            return JSONResponse({"error": "no such cycle"}, 404)
        return JSONResponse(found, headers={"Cache-Control": "no-store"})

    async def cloud_read(request):
        if rejected := guard(request):
            return rejected
        from . import cloud

        try:
            data = await asyncio.to_thread(cloud.details, store)
        except sqlite3.Error as exc:
            return JSONResponse({"error": f"Local store unavailable: {exc}"}, 503)
        return JSONResponse(data, headers={"Cache-Control": "no-store"})

    async def cloud_test(request):
        if rejected := guard(request, True):
            return rejected
        from dataclasses import asdict

        from . import cloud

        async with lock:
            found = await asyncio.to_thread(cloud.test, store)
        return JSONResponse(asdict(found) | {"settings": cloud.summary(store)})

    return (
        [Route("/api/flow", flow_read)]
        + [Route("/api/cloud", cloud_read), Route("/api/cloud/test", cloud_test, methods=["POST"])]
        + [Route("/api/cycles", cycles_read), Route("/api/cycles/{id}", cycles_read)]
        + [
            Route(path, read)
            for path in (
                "/api/state",
                "/api/nights",
                "/api/nights/{id:int}",
                "/api/scoreboard",
                "/api/settings",
            )
        ]
        + [
            Route("/api/control", control, methods=["POST"]),
            Route("/api/v2/session-entries", session_entries, methods=["POST"]),
            Route("/api/return", control, methods=["POST"]),
            Route("/api/settings", patch, methods=["PATCH"]),
        ]
    )


class LocalClient:
    """Use the service when reachable; only connection failures mean offline."""

    def __init__(self, root, config=None):
        self.root = Path(root)
        self.config = config or Config.load(self.root)
        self.url = f"http://127.0.0.1:{self.config.port}"

    def snapshot(self):
        try:
            # A cold library scan can outlast connection admission (lms has
            # two bounded metadata commands); keep the read deadline separate.
            with httpx.Client(
                trust_env=False, timeout=httpx.Timeout(30, connect=1)
            ) as client:
                response = client.get(self.url + "/api/state")
                response.raise_for_status()
                data = response.json()
                if data.get("schema") != 1:
                    raise ValueError("Unsupported local API schema")
                self.verify(data)
                from .upgrade import notice

                data["upgrade_notice"] = notice(
                    self.root,
                    version=data.get("service_version"),
                    token=data.get("service_install"),
                ) or data.get("upgrade_notice")
                if (
                    not data["upgrade_notice"]
                    and data.get("service_version") is not None
                    and data["service_version"] != __version__
                ):
                    data["upgrade_notice"] = (
                        f"Service {data['service_version']} differs from CLI {__version__}"
                        " · fix: songe doctor"
                    )
                return data
        except (httpx.ConnectError, httpx.ConnectTimeout):
            return snapshot(self.config, ReadOnlyStore(self.root))

    def running(self):
        """Whether this installation's service answers: the cheap health
        check, not the whole state (#71: `songe open` waited on a full
        snapshot before the page even opened, which then loads it again)."""
        try:
            with httpx.Client(
                trust_env=False, timeout=httpx.Timeout(10, connect=1)
            ) as client:
                response = client.get(self.url + "/api/state?service=1")
                response.raise_for_status()
                data = response.json()
        except (httpx.ConnectError, httpx.ConnectTimeout):
            return False
        self.verify(data)
        return data.get("service_running") is True

    def verify(self, data):
        identity = ReadOnlyStore(self.root).get("installation_id")
        if not identity or data.get("installation_id") != identity:
            raise RuntimeError(
                "Songe installation mismatch · data directory / service port"
            )
        return identity

    def control(self, action, **payload):
        try:
            with httpx.Client(trust_env=False, timeout=180) as client:
                state = client.get(self.url + "/api/state")
                state.raise_for_status()
                identity = self.verify(state.json())
                response = client.post(
                    self.url + "/api/control",
                    json={"action": action, **payload},
                    headers={"x-songe-installation": identity},
                )
                if not response.is_success:
                    raise RuntimeError(
                        response.json().get("error", response.reason_phrase)
                    )
                return response.json()
        except (httpx.ConnectError, httpx.ConnectTimeout):
            pass
        store = Store(self.root)
        if action == "shutdown":
            return
        elif action in {"pause", "resume"}:
            store.set("paused", action == "pause")
        elif action == "sleep_now":
            store.set("requested_sleep", True)
        elif action == "model":
            from .models import registry

            registry.migrate(self.config, store)
            set_model_learning(store, payload)
        elif action == "undo":
            from .models import registry

            registry.migrate(self.config, store)
            model = registry.resolve(store, payload.get("model"))
            store = store.scoped(model) if model else store
            target = return_target(store, payload)
            from .cli import require_stopped_worker
            from .platform import Rooted, current
            from .sleep.retention import restore_artifact

            selected = (
                registry.model_config(self.config, store, model)
                if model
                else self.config
            )
            with require_stopped_worker(self.root):
                restore_artifact(store, selected, target, Rooted(current(), self.root))
                store.swap(target["id"], store.get("current"))
                from .sleep.swap import collect
                from .upstream import create

                asyncio.run(collect(store, create(selected, self.root), {}))
            store.invalidate_pending()
        elif action == "forget" and payload.get("confirm") is True:
            forget_experience(store)
        elif action == "download_plan":
            return original_download_plan(store, payload.get("model"))
        elif action == "download_original":
            from .models import registry

            registry.migrate(self.config, store)
            model = registry.resolve(store, payload.get("model"))
            store.scoped(model).set("download_original", True)
            row = registry.find(store, model)
            if row and row.get("support") == "unsupported":
                registry.support(store, model, "pending")
            return {"ok": True, "download_original": True}
        else:
            raise ValueError("Unknown or unconfirmed control action")
