"""Voice track per scene.

* edge   – Microsoft Edge neural voices via `edge-tts` (free, no API key)
* silent – timed silence sized to reading speed (offline demo / tests)

Each scene's lines are voiced separately and stitched with small pauses; the exact start/end
time of every line is returned so subtitles can be synced precisely.
"""
from __future__ import annotations

import logging
import wave
from dataclasses import dataclass
from pathlib import Path

from ..config import Settings
from ..schemas import Line
from .ff import ffmpeg

log = logging.getLogger("toon.audio")
RATE = 24000
LEAD_IN, GAP, TAIL = 0.4, 0.35, 0.7


@dataclass
class Cue:
    speaker: str
    text: str
    start: float
    end: float


# Emotion → (rate %, pitch Hz, volume %) added on top of the voice's base settings. Free TTS has no
# "acting" controls, but speed, pitch and loudness alone make 'scared' and 'sleepy' sound different.
PROSODY: dict[str, tuple[int, int, int]] = {
    "excited": (8, 12, 5), "happy": (4, 8, 0), "cheerful": (3, 6, 0), "giggling": (6, 14, 0),
    "proud": (-4, -2, 5), "determined": (-2, -4, 5), "angry": (4, -6, 10), "grumpy": (-8, -10, 0),
    "scared": (10, 16, -5), "worried": (2, 8, -5), "nervous": (6, 10, -10), "surprised": (4, 18, 5),
    "amazed": (0, 10, 0), "sad": (-8, -8, -10), "sleepy": (-10, -10, -10), "calm": (-3, -2, 0),
    "warm": (-3, -2, 0), "whispering": (-4, 0, -35), "shouting": (6, 4, 15), "smug": (-3, -6, 0),
    "pleading": (2, 10, -5), "hopeful": (-2, 6, 0), "encouraging": (-4, 2, 0), "curious": (0, 8, 0),
}


def prosody(line: Line, base_pitch: str, base_rate: int) -> tuple[str, str, str]:
    """Combine the global speech rate, the character's pitch and the line's emotion."""
    emo = (line.emotion or "").lower().strip()
    r, p, v = PROSODY.get(emo, next((val for k, val in PROSODY.items() if k in emo), (0, 0, 0)))
    if line.speaker == "Narrator":
        r, p, v = 0, 0, 0
    pitch_hz = int(base_pitch.replace("Hz", "") or 0) + p
    return f"{base_rate + r:+d}%", f"{pitch_hz:+d}Hz", f"{v:+d}%"


async def _tts_line(s: Settings, line: Line, voice: str, pitch: str, out_wav: Path) -> None:
    if s.tts_provider == "edge":
        try:
            import edge_tts

            mp3 = out_wav.with_suffix(".mp3")
            rate, pitch_, volume = prosody(line, pitch, s.speech_rate)
            await edge_tts.Communicate(line.text, voice, rate=rate, pitch=pitch_, volume=volume).save(str(mp3))
            await ffmpeg("-i", str(mp3), "-ac", "1", "-ar", str(RATE), "-sample_fmt", "s16", str(out_wav))
            mp3.unlink(missing_ok=True)
            return
        except Exception as e:  # offline / rate-limited → keep rendering with timed silence
            log.warning("TTS failed for %r (%s); using silence", line.text[:40], e)
    secs = max(1.4, len(line.text.split()) * 0.36)
    _write_silence(out_wav, secs)


def _write_silence(path: Path, secs: float) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(RATE)
        w.writeframes(b"\x00\x00" * int(secs * RATE))


async def build_scene_audio(s: Settings, lines: list[Line], voices: dict[str, tuple[str, str]],
                            workdir: Path, tag: str, min_len: float = 3.0, lead_in: float = LEAD_IN,
                            tail: float = TAIL) -> tuple[Path, list[Cue], float]:
    pcm = bytearray(b"\x00\x00" * int(lead_in * RATE))
    cues: list[Cue] = []
    for i, ln in enumerate(lines):
        part = workdir / f"{tag}_line{i}.wav"
        voice, pitch = voices.get(ln.speaker, (s.narrator_voice, "+0Hz"))
        await _tts_line(s, ln, voice, pitch, part)
        with wave.open(str(part), "rb") as w:
            frames = w.readframes(w.getnframes())
        part.unlink(missing_ok=True)
        start = len(pcm) / 2 / RATE
        pcm += frames
        cues.append(Cue(ln.speaker, ln.text, start, len(pcm) / 2 / RATE))
        pcm += b"\x00\x00" * int(GAP * RATE)
    if lines:
        pcm = pcm[: len(pcm) - int(GAP * RATE) * 2]  # no gap after the last line
    total = max(min_len, len(pcm) / 2 / RATE + tail)
    pcm += b"\x00\x00" * max(0, int(total * RATE) - len(pcm) // 2)
    out = workdir / f"{tag}.wav"
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(RATE)
        w.writeframes(bytes(pcm))
    return out, cues, total
