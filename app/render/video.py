"""Animation engine.

Each scene's keyframe is animated by an AI image-to-video model, so characters actually
move, gesture and emote. Starting every clip from the scene's keyframe (which carries the
locked character bible) keeps characters consistent between scenes.

AI clips are ~5 s. When a scene's dialogue runs longer, clips are CHAINED: the last frame
of clip 1 becomes the first frame of clip 2, so the motion continues seamlessly.

Quality presets (fal.ai prices checked Nov 2026):
  budget   LTX Video                  ~$0.02 / clip
  standard Wan 2.2 Turbo 480p         ~$0.05 / clip
  hd       Wan 2.2 Turbo 720p         ~$0.10 / clip
  premium  Kling 2.5 Turbo Pro        ~$0.35 / 5 s clip
  preview  local camera moves only     $0 (no API — for demos/tests)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Awaitable, Callable

from ..config import Settings
from ..schemas import Scene
from . import fal
from .audio import Cue
from .ff import duration, ffmpeg
from .overlays import subtitle_png

X264 = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"]
MAX_STRETCH = 1.35  # slow AI motion by at most 35% to cover slightly longer dialogue
NEGATIVE = "static image, still frame, blurry, distorted face, extra limbs, text, watermark, low quality"


@dataclass(frozen=True)
class Preset:
    label: str
    model: str
    price_per_clip: float
    clip_secs: float = 5.0
    extra: dict = field(default_factory=dict)
    native: bool = False  # True = ONE generation makes the whole film, with voices + lip-sync + sound
    price_per_sec: float = 0.0          # native films are billed per second of output
    durations: dict = field(default_factory=dict)  # requested film length (s) -> model's duration value


NATIVE_NEGATIVE = ("subtitles, captions, text, letters, words, watermark, logo, distorted faces, extra limbs, "
                   "morphing characters, characters changing appearance, flickering, blurry")

PRESETS: dict[str, Preset] = {
    # HeyGen Video (built on MiniMax): the cheapest film model with built-in sound found (Nov 2026):
    # $0.02/s at 768p, 5-30 s per request. Sound is always on (no generate_audio flag).
    # prompt_enhancement is off so the model speaks our exact dialogue lines.
    "heygen": Preset("Film with voices · HeyGen Video 768p (cheapest, up to 20 s)",
                     "heygen/heygen-video/image-to-video", 0.0, native=True, price_per_sec=0.02,
                     durations={10: 10, 15: 15, 20: 20},
                     extra={"resolution": "768p", "prompt_enhancement": "disabled"}),
    # Native: Wan 2.6 Flash generates the whole 10 s film in one go, dialogue voices and lip-sync
    # included (the same model family as the user's reference clip). $0.05/s at 720p with audio.
    # Wan 2.6 Flash: the cheapest model with built-in voices that is available (Nov 2026):
    # $0.05/s at 720p with audio, 5/10/15 s, multi-shot. Same family as the user's reference clip.
    "native": Preset("Film with voices · Wan 2.6 Flash 720p (best lip-sync)", "wan/v2.6/image-to-video/flash",
                     0.0, native=True, price_per_sec=0.05, durations={10: "10", 15: "15"},
                     extra={"resolution": "720p", "generate_audio": True, "enable_prompt_expansion": True,
                            "multi_shots": True, "negative_prompt": NATIVE_NEGATIVE}),
    # LTX-2.3 Fast: 1080p, up to 20 s, $0.06/s. (The older LTX-2 ids "fal-ai/ltx-2/..." and
    # "fal-ai/ltxv-2/..." returned 'Application not found' in real runs.)
    "film": Preset("Film with voices · LTX-2.3 Fast 1080p (sharper, up to 20 s)",
                   "fal-ai/ltx-2.3/image-to-video/fast", 0.0, native=True, price_per_sec=0.06,
                   durations={10: 10, 15: 14, 20: 20},
                   extra={"resolution": "1080p", "fps": 25, "aspect_ratio": "16:9", "generate_audio": True}),
    "budget": Preset("Budget · LTX Video", "fal-ai/ltx-video/image-to-video", 0.02),
    "standard": Preset("Standard · Wan 2.2 Turbo 480p", "fal-ai/wan/v2.2-a14b/image-to-video/turbo", 0.05,
                       extra={"resolution": "480p", "aspect_ratio": "16:9"}),
    "hd": Preset("HD · Wan 2.2 Turbo 720p", "fal-ai/wan/v2.2-a14b/image-to-video/turbo", 0.10,
                 extra={"resolution": "720p", "aspect_ratio": "16:9"}),
    "premium": Preset("Premium · Kling 2.5 Turbo Pro", "fal-ai/kling-video/v2.5-turbo/pro/image-to-video", 0.35,
                      extra={"duration": "5", "negative_prompt": NEGATIVE}),
}


def _normalize_vf(s: Settings) -> str:
    return (f"scale={s.width}:{s.height}:force_original_aspect_ratio=increase,"
            f"crop={s.width}:{s.height},fps={s.fps},setsar=1")


# ------------------------------------------------------------------ AI animation
async def animate_shot(s: Settings, preset: Preset, prompt: str, image: Path, image_url: str | None,
                       secs: float, workdir: Path, tag: str, seed: int) -> tuple[Path, float, Path]:
    """One AI clip for one shot, trimmed to the line it carries.

    Returns (silent clip, shot duration, last frame). The last frame lets the next shot of the same
    scene continue from where this one ended, so cuts inside a scene stay continuous."""
    payload = {"prompt": prompt, "image_url": image_url or fal.data_uri(image), **preset.extra}
    if "wan" in preset.model:
        payload["seed"] = seed
    body = await fal.fal_run(preset.model, payload, s.fal_key)
    raw = await fal.download(fal.video_url_from(body), workdir / f"{tag}_raw.mp4")
    norm = workdir / f"{tag}_norm.mp4"
    await ffmpeg("-i", str(raw), "-vf", _normalize_vf(s), *X264, "-an", str(norm))
    raw.unlink(missing_ok=True)
    anim_secs = await duration(norm)
    # The shot lasts as long as its line. Longer clips are cut (the talking starts at frame 1);
    # if the line is longer, the motion is slowed a little (≤ MAX_STRETCH), then the last frame held.
    shot_secs = secs
    stretch = min(MAX_STRETCH, shot_secs / anim_secs) if 0 < anim_secs < shot_secs else 1.0
    out = workdir / f"{tag}_clip.mp4"
    await ffmpeg("-i", str(norm), "-vf",
                 f"setpts={stretch:.4f}*PTS,fps={s.fps},tpad=stop_mode=clone:stop_duration={shot_secs:.2f}",
                 "-t", f"{shot_secs:.3f}", *X264, "-an", str(out))
    last = workdir / f"{tag}_last.jpg"
    await ffmpeg("-sseof", "-0.1", "-i", str(out), "-frames:v", "1", "-q:v", "2", str(last))
    norm.unlink(missing_ok=True)
    return out, shot_secs, last


# ------------------------------------------------------------- preview (no API)
def _zoompan(camera: str, n: int, s: Settings) -> str:
    z0 = 0.15
    cx, cy = "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"
    z, x, y = {
        "zoom_in": (f"1+{z0}*on/{n}", cx, cy),
        "zoom_out": (f"{1 + z0}-{z0}*on/{n}", cx, cy),
        "pan_left": (f"{1 + z0}", f"(iw-iw/zoom)*(1-on/{n})", cy),
        "pan_right": (f"{1 + z0}", f"(iw-iw/zoom)*on/{n}", cy),
        "static": (f"1.04+0.02*sin(on/{s.fps})", cx, cy),
    }.get(camera, (f"1+{z0}*on/{n}", cx, cy))
    W2, H2 = s.width * 2, s.height * 2
    return (f"scale={W2}:{H2}:force_original_aspect_ratio=increase,crop={W2}:{H2},"
            f"zoompan=z='{z}':x='{x}':y='{y}':d={n}:s={s.width}x{s.height}:fps={s.fps}")


async def camera_move_clip(s: Settings, image: Path, camera: str, dur: float, out: Path) -> Path:
    n = max(1, round(dur * s.fps))
    await ffmpeg("-i", str(image), "-vf", _zoompan(camera, n, s), "-frames:v", str(n), *X264, "-an", str(out))
    return out


# ------------------------------------------------------------- compose / concat
async def compose_scene(s: Settings, clip: Path, audio: Path, cues: list[Cue], dur: float,
                        accents: dict[str, tuple], workdir: Path, tag: str, out: Path,
                        subtitles: bool = True, fade_in: bool = True, fade_out: bool = True) -> Path:
    inputs = ["-i", str(clip), "-i", str(audio)]
    chain, last = [], "0:v"
    if subtitles:
        for i, cue in enumerate(cues):
            png = subtitle_png(workdir / f"{tag}_sub{i}.png", s.width, s.height, cue.speaker, cue.text,
                               accents.get(cue.speaker, (240, 120, 60)))
            inputs += ["-i", str(png)]
            chain.append(f"[{last}][{i + 2}:v]overlay=0:0:enable='between(t,{cue.start:.2f},{cue.end + 0.25:.2f})'[v{i}]")
            last = f"v{i}"
    fades = ([f"fade=t=in:st=0:d=0.25"] if fade_in else []) + \
            ([f"fade=t=out:st={max(0.0, dur - 0.3):.2f}:d=0.3"] if fade_out else [])
    chain.append(f"[{last}]{','.join(fades + ['format=yuv420p'])}[vout]")
    await ffmpeg(*inputs, "-filter_complex", ";".join(chain), "-map", "[vout]", "-map", "1:a",
                 "-af", "apad", *X264, "-r", str(s.fps), "-c:a", "aac", "-b:a", "128k", "-ar", "48000",
                 "-ac", "2", "-t", f"{dur:.3f}", str(out))
    return out


async def concat(parts: list[Path], out: Path, reencode: bool = False) -> Path:
    lst = out.with_suffix(".txt")
    lst.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in parts), encoding="utf-8")
    codec = X264 if reencode else ["-c", "copy"]
    await ffmpeg("-f", "concat", "-safe", "0", "-i", str(lst), *codec, "-movflags", "+faststart", str(out))
    lst.unlink(missing_ok=True)
    return out


async def mix_music(video: Path, music: Path, out: Path, secs: float, volume: float) -> Path:
    """Lay music under the dialogue. `sidechaincompress` turns the music down whenever the dialogue
    is loud ("ducking"), then lets it swell back in the pauses: the music bridges the cuts."""
    fade_out = max(0.0, secs - 2.5)
    graph = (
        f"[1:a]aformat=sample_rates=48000:channel_layouts=stereo,volume={volume},"
        f"afade=t=in:d=1.5,afade=t=out:st={fade_out:.2f}:d=2.5[bg];"
        f"[0:a]aformat=sample_rates=48000:channel_layouts=stereo,asplit=2[d1][d2];"
        f"[bg][d1]sidechaincompress=threshold=0.015:ratio=8:attack=20:release=450[duck];"
        f"[d2][duck]amix=inputs=2:duration=first:normalize=0[a]"
    )
    await ffmpeg("-i", str(video), "-i", str(music), "-filter_complex", graph, "-map", "0:v", "-map", "[a]",
                 "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-t", f"{secs:.3f}",
                 "-movflags", "+faststart", str(out))
    return out


def native_film_prompt(title: str, style: str, characters: list, scenes: list, max_chars: int = 1500) -> str:
    """One prompt for the whole film: who is who, how each voice sounds, and shot by shot what happens
    and who says what. Native-audio models speak quoted dialogue in the matching character's voice."""
    voices = {"child": "a young child's", "adult": "an adult", "elder": "an older"}
    cast = " ".join(
        f"{c.name} is a {c.species} ({c.visual.split(',')[0][:80]}) with {voices.get(c.age, 'a')} "
        f"{'' if c.gender == 'neutral' else c.gender + ' '}voice, {c.personality.split(',')[0] or 'friendly'}."
        for c in characters)
    shots = []
    for i, sc in enumerate(scenes, 1):
        said = " ".join(f'{l.speaker} says {("(" + l.emotion + ") ") if l.emotion else ""}"{l.text}"'
                        for l in sc.lines if l.speaker != "Narrator")
        shots.append(f"Shot {i}: {sc.action.rstrip('. ')}. {said}".strip())
    tail = ("Gentle, smooth, natural motion; expressive faces; each character's mouth moves only while "
            "they speak; clear child-friendly voices; soft ambient nature sound and light background music. "
            "Same characters, same look and same place in every shot. No subtitles, no text on screen.")
    head = f"{style}. A short, warm animated film for children. {cast} "
    body = " ".join(shots)
    room = max_chars - len(head) - len(tail) - 2
    return f"{head}{body[:room]} {tail}"


async def normalize_with_audio(s: Settings, raw: Path, out: Path) -> Path:
    """Resize/re-time a natively voiced clip but KEEP its audio (voices, lip-sync, ambience)."""
    await ffmpeg("-i", str(raw), "-vf", _normalize_vf(s), *X264, "-c:a", "aac", "-b:a", "160k", "-ar", "48000",
                 "-ac", "2", "-af", "aresample=async=1", "-movflags", "+faststart", str(out))
    return out
