"""Typed contracts between agents. Every LLM output is validated against one of these,
so a malformed answer is caught and repaired instead of crashing the pipeline."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field, field_validator

CameraMove = Literal["zoom_in", "zoom_out", "pan_left", "pan_right", "static"]


# ---------- Request ---------------------------------------------------------
DEFAULT_STYLE = ("modern 3D animated movie style, soft cinematic lighting, rounded appealing shapes, "
                 "big expressive eyes, rich textures, vibrant colors, shallow depth of field")

class StoryRequest(BaseModel):
    premise: str = Field(min_length=5, max_length=500)
    style: str = Field(default=DEFAULT_STYLE)
    audience: str = Field(default="kids 6-10")
    num_scenes: int = Field(default=5, ge=4, le=8)  # <4 scenes can't fit setup→problem→turn→payoff
    quality: Literal["heygen", "film", "native", "preview", "budget", "standard", "hd", "premium"] | None = None
    film_seconds: Literal[10, 15, 20] = 10  # film modes: total length (3 / 4 / 5 scenes)

    @property
    def native(self) -> bool:
        return self.quality in ("heygen", "film", "native")

    @property
    def film_scenes(self) -> int:
        return {10: 3, 15: 4, 20: 5}[self.film_seconds]

    @property
    def film_max_lines(self) -> int:
        return {10: 4, 15: 6, 20: 8}[self.film_seconds]

    @property
    def film_max_words(self) -> int:
        return int(self.film_seconds * 2.1)  # ~2.1 spoken words per second leaves room to breathe


# ---------- Writer ----------------------------------------------------------
Gender = Literal["male", "female", "neutral"]
Age = Literal["child", "adult", "elder"]


class CharacterSeed(BaseModel):
    name: str
    species: str = Field(description="What the character IS, e.g. 'baby dragon', 'girl', 'robot'")
    gender: Gender = "neutral"
    age: Age = "child"
    role: str = ""
    personality: str = ""


class StoryDraft(BaseModel):
    title: str
    logline: str
    # structural thinking fields, filled BEFORE the beats (the model plans, then writes)
    hero_want: str = Field(default="", description="What the hero wants, in one sentence")
    obstacle: str = Field(default="", description="What stands in the way")
    turning_point: str = Field(default="", description="The hero's own choice/idea that changes things")
    characters: list[CharacterSeed] = Field(min_length=1, max_length=4)
    beats: list[str] = Field(min_length=2)
    moral: str = ""


# ---------- Character designer ---------------------------------------------
class Character(BaseModel):
    name: str
    species: str = ""
    gender: Gender = "neutral"
    age: Age = "child"
    visual: str = Field(description="Locked visual description reused in every prompt; starts with the species")
    voice: str = Field(default="", description="TTS voice id")
    voice_pitch: str = Field(default="+0Hz", description="TTS pitch shift, e.g. +25Hz for a young boy")
    personality: str = ""
    ref_image: str | None = None  # character model sheet (filled by the renderer)


class CharacterSheet(BaseModel):
    characters: list[Character] = Field(min_length=1)


# ---------- Director ---------------------------------------------------------
class Line(BaseModel):
    speaker: str  # a character name or "Narrator"
    text: str
    emotion: str = Field(default="cheerful", description="How it is said/acted, e.g. excited, scared, grumpy")
    to: str = Field(default="", description="Who the line is said to (a character name), if anyone")

    @field_validator("text")
    @classmethod
    def _short(cls, v: str) -> str:
        v = v.strip()
        words = v.split()
        return " ".join(words[:30])  # hard cap keeps scenes short & TTS cheap


class Location(BaseModel):
    name: str = Field(description="Short id, e.g. 'festival arena'")
    description: str = Field(description="Fixed visual description reused in every scene set there")


class Scene(BaseModel):
    index: int
    location: str = Field(default="", description="Name of a location from the storyboard's location list")
    setting: str = Field(default="", description="What is specific about this shot within the location")
    action: str = Field(description="ONE visible action that a 5-second clip can show")
    characters: list[str] = []
    camera: CameraMove = "zoom_in"
    lines: list[Line] = Field(default_factory=list, max_length=4)

    # filled later by the art director / renderer
    image_prompt: str = ""
    motion_prompt: str = ""       # how the scene's physical action moves (used by the first shot)
    image_path: str | None = None
    shots: list["Shot"] = []
    duration: float = 0.0
    ai_clips: int = 0


class Shot(BaseModel):
    """One animated clip. Every dialogue line gets its own shot, timed to the line, with the
    speaker talking throughout ("mouth flaps"); the camera cuts between shots like a TV cartoon."""
    index: int
    speaker: str = ""          # "" = no dialogue (pure action shot); "Narrator" = voice-over
    text: str = ""
    prompt: str = ""
    duration: float = 0.0


Scene.model_rebuild()


class Storyboard(BaseModel):
    locations: list[Location] = Field(default_factory=list, max_length=4)
    scenes: list[Scene] = Field(min_length=1)


# ---------- Critic -----------------------------------------------------------
class Critique(BaseModel):
    approved: bool
    score: int = Field(ge=1, le=10)
    issues: list[str] = []
    revision_notes: str = ""


# ---------- Art director -----------------------------------------------------
class ShotPrompt(BaseModel):
    index: int
    composition: str
    motion: str = ""


class ShotList(BaseModel):
    shots: list[ShotPrompt]


# ---------- Result -----------------------------------------------------------
class CostReport(BaseModel):
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    llm_usd: float = 0.0
    images: int = 0
    image_usd: float = 0.0
    video_clips: int = 0
    video_usd: float = 0.0
    by_agent: dict[str, float] = {}

    @property
    def total_usd(self) -> float:
        return round(self.llm_usd + self.image_usd + self.video_usd, 5)

    def model_dump_public(self) -> dict:
        d = self.model_dump()
        d["total_usd"] = self.total_usd
        return d


class Cartoon(BaseModel):
    id: str
    request: StoryRequest
    title: str
    logline: str
    moral: str = ""
    characters: list[Character]
    locations: list[Location] = []
    scenes: list[Scene]
    critique: Critique | None = None
    quality: str = "preview"
    film_prompt: str = ""          # native mode: the exact prompt sent to the video model
    film_prompt_expanded: str = "" # native mode: the model's own rewrite of it (if any)
    video_url: str | None = None
    thumbnail_url: str | None = None
    duration: float = 0.0
    cost: dict = {}
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
