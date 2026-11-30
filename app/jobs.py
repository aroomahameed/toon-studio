"""Background job manager shared by the web API and the MCP server.

Rendering takes minutes, so callers get a job id immediately and either stream events
(web UI, via SSE) or poll a status snapshot (MCP clients)."""
from __future__ import annotations

import asyncio
import json
import time
import uuid

from .config import DATA_DIR, settings
from .pipeline import Pipeline, StoryPlan
from .schemas import StoryRequest

LIB = DATA_DIR / "cartoons"
LIB.mkdir(parents=True, exist_ok=True)


class Job:
    def __init__(self, req: StoryRequest):
        self.id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        self.req = req
        self.events: list[dict] = []
        self.finished = False
        self.cond = asyncio.Condition()
        self.task: asyncio.Task | None = None

    async def emit(self, event: dict) -> None:
        event.setdefault("ts", round(time.time(), 3))
        async with self.cond:
            self.events.append(event)
            if event["type"] in ("done", "error"):
                self.finished = True
            self.cond.notify_all()

    def status(self) -> dict:
        """Compact snapshot for polling clients (e.g. an LLM calling an MCP tool)."""
        stage = next((e["label"] for e in reversed(self.events) if e["type"] == "stage"), "queued")
        done = {e["index"] for e in self.events if e["type"] == "scene" and e.get("status") == "done"}
        cost = next((e["cost"] for e in reversed(self.events) if e["type"] == "cost"), {})
        out = {"id": self.id, "finished": self.finished, "stage": stage,
               "scenes_done": len(done), "scenes_total": self.req.num_scenes,
               "cost_usd": cost.get("total_usd", 0.0),
               "warnings": [e["message"] for e in self.events if e["type"] == "warn"][-5:]}
        last = self.events[-1] if self.events else {}
        if last.get("type") == "error":
            out["error"] = last["message"]
        if last.get("type") == "done" and "plan" in last:   # a plan_cartoon job
            out["plan"] = last["plan"]
        elif last.get("type") == "done":
            c = last["cartoon"]
            out.update(title=c["title"], duration_s=c["duration"], video_url=c["video_url"],
                       video_file=str((LIB / self.id / "cartoon.mp4").resolve()))
        return out


JOBS: dict[str, Job] = {}


async def _run(job: Job, plan: StoryPlan | None = None) -> None:
    try:
        cartoon = await Pipeline(settings, job.emit, job.id).run(job.req, plan=plan)
        (LIB / job.id / "cartoon.json").write_text(cartoon.model_dump_json(indent=2), encoding="utf-8")
        await job.emit({"type": "done", "cartoon": cartoon.model_dump()})
    except Exception as e:  # surface any failure to the client
        await job.emit({"type": "error", "message": f"{type(e).__name__}: {e}"})


def plan_summary(p, cost_usd: float) -> dict:
    """The storyboard in a compact shape an LLM can show to the user."""
    return {
        "title": p.draft.title, "logline": p.draft.logline, "moral": p.draft.moral,
        "characters": [{"name": c.name, "look": c.visual, "voice": c.voice} for c in p.sheet.characters],
        "scenes": [{"index": s.index, "setting": s.setting, "action": s.action, "camera": s.camera,
                    "lines": [f"{ln.speaker}: {ln.text}" for ln in s.lines]} for s in p.board.scenes],
        "critic": p.critique.model_dump() if p.critique else None,
        "revisions": p.revisions,
        "timings_s": p.timings,
        "cost_usd": cost_usd,
    }


async def _run_plan(job: Job) -> None:
    try:
        pipe = Pipeline(settings, job.emit, job.id)
        req = await pipe.prepare(job.req)       # write for the film that will actually be made
        job.req = req
        plan = await pipe.plan(req)
        summary = plan_summary(plan, pipe.tracker.report.total_usd)
        summary.update(quality=req.quality, film_seconds=req.film_seconds if req.native else None)
        (LIB / job.id).mkdir(parents=True, exist_ok=True)
        (LIB / job.id / "plan.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (LIB / job.id / "plan_full.json").write_text(json.dumps(plan.to_dict(req), indent=2, ensure_ascii=False),
                                                     encoding="utf-8")
        await job.emit({"type": "done", "plan": summary})
    except Exception as e:
        await job.emit({"type": "error", "message": f"{type(e).__name__}: {e}"})


def start_plan_job(req: StoryRequest) -> Job:
    """Planning runs several LLM calls (writer, designer, director, critic rounds) and can take
    longer than an MCP client's tool-call timeout, so it is a background job as well."""
    job = Job(req)
    job.id = "plan-" + job.id
    JOBS[job.id] = job
    job.task = asyncio.create_task(_run_plan(job))
    return job


def load_plan(job_id: str) -> dict | None:
    f = LIB / job_id / "plan.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def load_full_plan(job_id: str) -> tuple[StoryRequest, StoryPlan] | None:
    """The complete approved plan, ready for Pipeline.run(req, plan=...)."""
    f = LIB / job_id / "plan_full.json"
    return StoryPlan.from_dict(json.loads(f.read_text(encoding="utf-8"))) if f.exists() else None


def start_job(req: StoryRequest, plan: StoryPlan | None = None) -> Job:
    job = Job(req)
    JOBS[job.id] = job
    job.task = asyncio.create_task(_run(job, plan))
    return job


def load_cartoon(job_id: str) -> dict | None:
    f = LIB / job_id / "cartoon.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def list_cartoons(limit: int = 50) -> list[dict]:
    items = []
    for f in sorted(LIB.glob("*/cartoon.json"), reverse=True)[:limit]:
        c = json.loads(f.read_text(encoding="utf-8"))
        items.append({"id": c["id"], "title": c["title"], "logline": c["logline"],
                      "thumbnail_url": c["thumbnail_url"], "video_url": c["video_url"],
                      "duration": c["duration"], "quality": c.get("quality"),
                      "cost": (c.get("cost") or {}).get("total_usd")})
    return items
