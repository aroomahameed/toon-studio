"""Central configuration. Everything is driven by environment variables (see .env.example).

Cost-aware design: every agent can be routed to a different model, so cheap/simple jobs
(critique, prompt-writing) use the cheapest model while the creative writer can use a
slightly better one.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # dotenv is optional
    pass

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))


def _f(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class ModelConfig:
    model: str
    price_in: float  # USD per 1M input tokens
    price_out: float  # USD per 1M output tokens

    def cost(self, tokens_in: int, tokens_out: int) -> float:
        return tokens_in / 1e6 * self.price_in + tokens_out / 1e6 * self.price_out


def _model_for(agent: str) -> ModelConfig:
    """Per-agent override, e.g. WRITER_MODEL, falling back to LLM_MODEL."""
    key = agent.upper()
    return ModelConfig(
        model=os.getenv(f"{key}_MODEL", os.getenv("LLM_MODEL", "mock-model")),
        price_in=_f(f"{key}_PRICE_IN", _f("LLM_PRICE_IN", 0.10)),
        price_out=_f(f"{key}_PRICE_OUT", _f("LLM_PRICE_OUT", 0.40)),
    )


AGENTS = ("writer", "designer", "director", "critic", "art_director", "judge")  # judge = eval grader


@dataclass
class Settings:
    # --- LLM -------------------------------------------------------------
    llm_provider: str = os.getenv("LLM_PROVIDER", "mock")  # mock | openai_compatible
    llm_base_url: str = os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
    llm_api_key: str = os.getenv("LLM_API_KEY", "")
    llm_json_mode: bool = os.getenv("LLM_JSON_MODE", "true").lower() == "true"
    llm_timeout: float = _f("LLM_TIMEOUT", 180)  # seconds per request; thinking models can be slow
    # optional: none | minimal | low | medium | high. "low" makes thinking models (newer Gemini) faster
    llm_reasoning_effort: str = os.getenv("LLM_REASONING_EFFORT", "")
    # used when the main model stays busy (5xx) or hits its daily limit (429)
    llm_fallback_model: str = os.getenv("LLM_FALLBACK_MODEL", "")
    models: dict[str, ModelConfig] = field(default_factory=lambda: {a: _model_for(a) for a in AGENTS})

    # --- Images (keyframes for each scene) --------------------------------
    fal_key: str = os.getenv("FAL_KEY", "")
    # placeholder | pollinations | fal   (defaults to fal when a FAL_KEY is present)
    image_provider: str = os.getenv("IMAGE_PROVIDER", "fal" if os.getenv("FAL_KEY") else "placeholder")
    fal_image_model: str = os.getenv("FAL_IMAGE_MODEL", "fal-ai/flux-1/schnell")
    image_price: float = _f("IMAGE_PRICE", 0.003)
    # reference = character model sheets + FLUX Kontext multi keyframes (consistent, ~$0.04/scene)
    # text      = text-only FLUX keyframes (cheaper, characters/places drift between scenes)
    image_consistency: str = os.getenv("IMAGE_CONSISTENCY", "reference")
    fal_kontext_model: str = os.getenv("FAL_KONTEXT_MODEL", "fal-ai/flux-pro/kontext/multi")
    kontext_price: float = _f("KONTEXT_PRICE", 0.04)

    # --- Animation (AI image-to-video) -----------------------------------
    # preview | budget | standard | hd | premium   (see app/render/video.py PRESETS)
    video_quality: str = os.getenv("VIDEO_QUALITY", "heygen")  # heygen = cheapest film with voices; native = Wan 2.6 Flash
    film_model: str = os.getenv("FILM_MODEL", "")  # optional override of the film model's fal id
    # per scene: 1 action shot + one shot per dialogue line (2-3) = 3-4 AI clips
    min_shots_per_scene: int = 3
    max_shots_per_scene: int = 4

    # --- Voice -------------------------------------------------------------
    tts_provider: str = os.getenv("TTS_PROVIDER", "silent")  # silent | edge
    narrator_voice: str = os.getenv("NARRATOR_VOICE", "en-US-AndrewNeural")
    speech_rate: int = int(_f("SPEECH_RATE", 0))  # % faster (+) / slower (-) than normal speech

    # --- Pacing & music ----------------------------------------------------
    action_shot_secs: float = _f("ACTION_SHOT_SECS", 2.2)  # each scene opens with its action, no dialogue
    line_pause: float = _f("LINE_PAUSE", 0.12)              # small gap before/after each line
    music: str = os.getenv("MUSIC", "on")                   # on | off
    music_file: str = os.getenv("MUSIC_FILE", "")           # your own royalty-free track (optional)
    music_volume: float = _f("MUSIC_VOLUME", 0.22)

    # --- Pipeline ----------------------------------------------------------
    critic_rounds: int = int(_f("CRITIC_ROUNDS", 2))
    # block = refuse to spend money rendering a storyboard the critic still rejects; warn = render anyway
    quality_gate: str = os.getenv("QUALITY_GATE", "block")
    max_concurrency: int = int(_f("MAX_CONCURRENCY", 3))
    width: int = int(_f("VIDEO_WIDTH", 1280))
    height: int = int(_f("VIDEO_HEIGHT", 720))
    fps: int = int(_f("VIDEO_FPS", 24))

    @property
    def is_demo(self) -> bool:
        return self.llm_provider == "mock"


settings = Settings()
