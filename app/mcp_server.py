"""Toon Studio as an MCP server.

MCP (Model Context Protocol) is an open standard that lets AI applications (Claude Desktop,
Claude Code, Cursor, your own agent…) discover and call external capabilities. A server
exposes three kinds of things:

  * Tools     – functions the MODEL decides to call   (plan_cartoon, make_cartoon, …)
  * Resources – read-only data the APP can attach      (cartoon://{id})
  * Prompts   – reusable templates the USER can pick   (cartoon_brief)

Run it over stdio (how desktop clients launch local servers):

    python -m app.mcp_server

See docs/LEARNING_GUIDE.md for the Claude Desktop config and a walkthrough.
"""
from __future__ import annotations

import json
from typing import Annotated, Literal

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
from pydantic import Field

from .config import settings
from .jobs import (JOBS, list_cartoons, load_cartoon, load_full_plan, load_plan, start_job,
                   start_plan_job)
from .render.video import PRESETS
from .schemas import DEFAULT_STYLE, StoryRequest

mcp = MCPServer(
    name="toon-studio",
    instructions=(
        "Toon Studio turns a one-line idea into an animated cartoon video using a team of AI agents. "
        "Recommended flow: call plan_cartoon first (cheap, ~1 cent, a few minutes; poll get_cartoon_status for the result) and show the user the story; after they approve, call make_cartoon(plan_id=...) so exactly that story is animated; "
        "only call make_cartoon after the user is happy, because animation costs real money and takes "
        "minutes. Then poll get_cartoon_status every ~30 seconds until finished."
    ),
)

Quality = Literal["heygen", "film", "native", "preview", "budget", "standard", "hd", "premium"]
Premise = Annotated[str, Field(min_length=5, max_length=500, description="One-line story idea")]
Scenes = Annotated[int, Field(ge=4, le=8, description="Number of scenes (classic modes only; in film "
                                                    "modes the film length decides: 10/15/20 s = 3/4/5)")]
FilmSeconds = Annotated[Literal[10, 15, 20], Field(description="Film length in seconds (film modes)")]
STYLE = DEFAULT_STYLE


def estimate_cost(quality: str, num_scenes: int, film_seconds: int = 15) -> float:
    """Upper-bound estimate: every scene uses the maximum number of dialogue shots."""
    p = PRESETS.get(quality)
    if p and p.native:  # one film: 1 generation + 1 opening picture + character sheets
        secs = p.durations.get(film_seconds) or p.durations[max(p.durations)]
        return round(p.price_per_sec * float(secs) + settings.kontext_price
                     + 3 * settings.image_price + 0.01, 3)
    clips = num_scenes * settings.max_shots_per_scene  # 1 action shot + one per dialogue line
    per_image = settings.kontext_price if settings.image_consistency == "reference" else settings.image_price
    return round((clips * p.price_per_clip if p else 0) + num_scenes * per_image + 4 * settings.image_price
                 + 0.01, 3)


# ----------------------------------------------------------------------------- tools
@mcp.tool(annotations=ToolAnnotations(title="Plan a cartoon (story + storyboard)", read_only_hint=True,
                                      open_world_hint=True))
async def plan_cartoon(premise: Premise, quality: Quality | None = None, film_seconds: FilmSeconds = 15,
                       num_scenes: Scenes = 5, audience: str = "kids 6-10", style: str = STYLE) -> dict:
    """Start writing a story, designing characters and storyboarding every scene WITHOUT video.

    Cheap (about one cent of LLM usage) but takes 1-3 minutes, so it returns a job id at once.
    Poll get_cartoon_status(id) every ~20 seconds; when finished=true its "plan" field holds the
    title, characters, per-scene setting, action, camera move and dialogue, and the critic's score.
    Use this to preview a story with the user before spending money on animation. Pass the same
    quality and film_seconds you will render with (default: the server's default quality), because
    the story is written to fit them. Once the user approves, call make_cartoon(plan_id=id)."""
    req = StoryRequest(premise=premise, num_scenes=num_scenes, audience=audience, style=style,
                       quality=quality or settings.video_quality, film_seconds=film_seconds)
    job = start_plan_job(req)
    return {"started": True, "id": job.id,
            "next": "Call get_cartoon_status with this id every ~20 seconds; the plan arrives when finished."}


@mcp.tool(annotations=ToolAnnotations(title="Render an animated cartoon", read_only_hint=False,
                                      destructive_hint=False, idempotent_hint=False, open_world_hint=True))
async def make_cartoon(premise: Premise | None = None, plan_id: str | None = None,
                       quality: Quality | None = None, film_seconds: FilmSeconds = 15,
                       num_scenes: Scenes = 5, audience: str = "kids 6-10", style: str = STYLE,
                       max_budget_usd: Annotated[float, Field(gt=0, le=20)] = 1.0) -> dict:
    """Start rendering a full animated cartoon video (MP4). SPENDS MONEY and takes minutes.

    Returns a job id immediately; poll get_cartoon_status(id) until finished=true.
    Preferred: plan_id = the id from plan_cartoon that the user approved. The approved story is
    animated exactly as planned (its quality and length are used; premise/quality are ignored).
    Without plan_id, a premise is required and a new story is written first.
    quality: heygen (default: one film with sound, HeyGen Video 768p, $0.02/s) | native (Wan 2.6
    Flash, better lip-sync, $0.05/s) | film (same with
    LTX-2.3 Fast 1080p) | preview (free, no
    animation) | budget | standard | hd | premium (classic shot-by-shot modes with TTS voices).
    The job is refused if the worst-case cost estimate exceeds max_budget_usd."""
    plan = None
    if plan_id:
        loaded = load_full_plan(plan_id)
        if not loaded:
            return {"started": False, "reason": f"No saved plan with id {plan_id}. Plans made before this "
                    "feature existed can't be rendered; call plan_cartoon again."}
        req, plan = loaded
        quality, film_seconds, num_scenes = req.quality or settings.video_quality, req.film_seconds, req.num_scenes
    elif not premise:
        return {"started": False, "reason": "Give plan_id (an approved plan) or a premise."}
    quality = quality or settings.video_quality
    if quality != "preview" and not settings.fal_key:
        quality = "preview"
    est = estimate_cost(quality, num_scenes, film_seconds)
    if est > max_budget_usd:
        return {"started": False, "estimated_max_cost_usd": est,
                "reason": f"Estimate ${est} exceeds max_budget_usd ${max_budget_usd}. "
                          "Ask the user to raise the budget, lower quality, or use fewer scenes."}
    if plan is None:
        req = StoryRequest(premise=premise, num_scenes=num_scenes, audience=audience, style=style,
                           quality=quality, film_seconds=film_seconds)
    else:
        req = req.model_copy(update={"quality": quality})
    job = start_job(req, plan)
    return {"started": True, "id": job.id, "quality": quality, "from_plan": plan_id,
            "estimated_max_cost_usd": est,
            "next": "Call get_cartoon_status with this id every ~30 seconds."}


@mcp.tool(annotations=ToolAnnotations(title="Check render progress", read_only_hint=True))
async def get_cartoon_status(cartoon_id: str) -> dict:
    """Progress of a plan_cartoon or make_cartoon job: current stage, cost so far, and when
    finished the storyboard ("plan") or the video file path/URL, or an error message."""
    job = JOBS.get(cartoon_id)
    if job:
        return job.status()
    plan = load_plan(cartoon_id)       # finished plan from an earlier server session
    if plan:
        return {"id": cartoon_id, "finished": True, "plan": plan}
    c = load_cartoon(cartoon_id)
    if c:
        return {"id": cartoon_id, "finished": True, "title": c["title"], "video_url": c["video_url"]}
    return {"error": f"No cartoon with id {cartoon_id}"}


@mcp.tool(annotations=ToolAnnotations(title="List finished cartoons", read_only_hint=True))
async def list_finished_cartoons(limit: Annotated[int, Field(ge=1, le=50)] = 10) -> list[dict]:
    """List previously rendered cartoons (newest first) with title, duration and cost."""
    return list_cartoons(limit)


# ------------------------------------------------------------------------- resources
@mcp.resource("cartoon://{cartoon_id}", mime_type="application/json",
              description="Full record of a finished cartoon: story, cast, scenes, prompts, cost.")
def cartoon_resource(cartoon_id: str) -> str:
    c = load_cartoon(cartoon_id)
    return json.dumps(c if c else {"error": "not found"}, indent=2)


@mcp.resource("toon://presets", mime_type="application/json",
              description="Animation quality presets with model ids and price per clip.")
def presets_resource() -> str:
    return json.dumps({k: {"label": p.label, "model": p.model, "price_per_clip": p.price_per_clip}
                       for k, p in PRESETS.items()}, indent=2)


# --------------------------------------------------------------------------- prompts
@mcp.prompt(title="Cartoon brief")
def cartoon_brief(topic: str, audience: str = "kids 6-10") -> str:
    """Brainstorm three cartoon premises about a topic, then plan the best one."""
    return (f"Brainstorm three short, funny, original cartoon premises about '{topic}' for {audience}. "
            "Each should have a clear problem and a heartwarming payoff, with no copyrighted characters. "
            "Pick the strongest, explain why in one sentence, then call plan_cartoon with it and show me "
            "the storyboard. Don't call make_cartoon until I approve.")


def main() -> None:
    mcp.run("stdio")


if __name__ == "__main__":
    main()
