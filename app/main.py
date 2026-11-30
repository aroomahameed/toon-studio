"""FastAPI app: REST + Server-Sent Events + static UI."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

from .config import ROOT, settings
from .jobs import JOBS, LIB, list_cartoons, load_cartoon, start_job
from .render.video import PRESETS
from .schemas import StoryRequest

app = FastAPI(title="Toon Studio", version="1.1.0")


@app.get("/api/config")
def config():
    return {
        "demo": settings.is_demo,
        "llm": settings.llm_provider,
        "models": {k: v.model for k, v in settings.models.items()},
        "images": settings.image_provider,
        "voice": settings.tts_provider,
        "animation_ready": bool(settings.fal_key),
        "default_quality": settings.video_quality if settings.fal_key else "preview",
        "presets": {k: {"label": p.label, "price_per_clip": p.price_per_clip, "native": p.native,
                        "price_per_sec": p.price_per_sec, "durations": p.durations}
                    for k, p in PRESETS.items()},
        "image_per_scene": (settings.kontext_price if settings.image_consistency == "reference"
                            else settings.image_price) if settings.image_provider == "fal" else 0.0,
        "shots_per_scene": [settings.min_shots_per_scene, settings.max_shots_per_scene],
        "consistency": settings.image_consistency,
    }


@app.post("/api/cartoons")
async def create(req: StoryRequest):
    return {"id": start_job(req).id}


@app.get("/api/cartoons/{job_id}/events")
async def events(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "unknown job")

    async def stream():
        i = 0
        while True:
            async with job.cond:
                await job.cond.wait_for(lambda: len(job.events) > i or job.finished)
                batch, finished = job.events[i:], job.finished
                i = len(job.events)
            for e in batch:
                yield f"data: {json.dumps(e)}\n\n"
            if finished and i == len(job.events):
                break

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/cartoons")
def gallery():
    return list_cartoons()


@app.get("/api/cartoons/{job_id}")
def get_cartoon(job_id: str):
    c = load_cartoon(job_id)
    if c is None:
        raise HTTPException(404, "not found")
    return c


app.mount("/media", StaticFiles(directory=LIB), name="media")
app.mount("/", StaticFiles(directory=Path(ROOT / "web"), html=True), name="web")
