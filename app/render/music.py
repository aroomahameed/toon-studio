"""Background music: the glue between shots.

Without a music bed, every cut between dialogue shots falls into silence and the film feels like
separate clips. A soft score under the whole cartoon, ducked automatically while someone speaks,
makes it feel like one continuous film.

By default a gentle score is synthesized here in pure Python (no extra libraries, no licensing
questions): a I–V–vi–IV progression with warm pads, a soft arpeggio and a bass note. Set
MUSIC_FILE to use your own royalty-free track instead, or MUSIC=off to disable.
"""
from __future__ import annotations

import math
import random
import struct
import wave
from pathlib import Path

RATE = 24000
CHORD_SECS = 4.0
XFADE = 0.8  # seconds of cross-fade between chords

# I–V–vi–IV, each a triad (Hz). Keys are picked per cartoon so scores vary a little.
_SEMITONE = 2 ** (1 / 12)
_PROGRESSION = [(0, 4, 7), (-5, -1, 2), (-3, 0, 4), (-7, -3, 0)]  # C, G, Am, F relative to C4
_KEYS = [0, 2, -3, 5, -2]  # C, D, A, F, Bb


def _freq(semis_from_c4: float) -> float:
    return 261.63 * _SEMITONE ** semis_from_c4


def _loop(seed: int) -> list[float]:
    """One seamless 16-second loop (4 chords)."""
    rnd = random.Random(seed)
    key = rnd.choice(_KEYS)
    chords = [[_freq(n + key) for n in triad] for triad in _PROGRESSION]
    n_total = int(RATE * CHORD_SECS * len(chords))
    out = [0.0] * n_total
    two_pi = 2 * math.pi

    # pads: each chord fades in/out with a raised-cosine envelope that overlaps its neighbours
    # (computed cyclically, so the loop joins seamlessly)
    for ci, chord in enumerate(chords):
        start = ci * CHORD_SECS - XFADE / 2
        length = CHORD_SECS + XFADE
        n0, n_len = int(start * RATE), int(length * RATE)
        for k in range(n_len):
            t = k / RATE
            if t < XFADE:
                env = 0.5 - 0.5 * math.cos(math.pi * t / XFADE)
            elif t > length - XFADE:
                env = 0.5 - 0.5 * math.cos(math.pi * (length - t) / XFADE)
            else:
                env = 1.0
            abs_t = (n0 + k) / RATE
            v = 0.0
            for f in chord:  # two slightly detuned sines per note = warm chorus
                v += math.sin(two_pi * f * abs_t) + 0.6 * math.sin(two_pi * (f * 1.003) * abs_t)
            v += 0.8 * math.sin(two_pi * chord[0] / 2 * abs_t)  # bass: root an octave down
            out[(n0 + k) % n_total] += 0.05 * env * v

    # arpeggio: soft bell-like notes every half second, chord tones an octave up
    step = 0.5
    pattern = [0, 1, 2, 1, 0, 2, 1, 2]
    note_len = int(1.2 * RATE)
    for i in range(int(len(chords) * CHORD_SECS / step)):
        t0 = i * step
        chord = chords[int(t0 // CHORD_SECS)]
        f = chord[pattern[i % len(pattern)]] * 2
        n0 = int(t0 * RATE)
        for k in range(note_len):
            t = k / RATE
            env = math.exp(-4.0 * t) * min(1.0, t / 0.03)  # soft attack: no clicks
            out[(n0 + k) % n_total] += 0.09 * env * math.sin(two_pi * f * t)

    peak = max(abs(x) for x in out) or 1.0
    return [0.7 * x / peak for x in out]


def synth_music(path: Path, secs: float, seed: int = 0) -> Path:
    """Write a mono WAV of at least `secs` seconds (the 16 s loop repeated)."""
    loop = _loop(seed)
    n_needed = int(secs * RATE) + RATE
    frames = bytearray()
    i = 0
    while i < n_needed:
        chunk = loop[: min(len(loop), n_needed - i)]
        frames += b"".join(struct.pack("<h", int(max(-1.0, min(1.0, x)) * 32767)) for x in chunk)
        i += len(chunk)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(RATE)
        w.writeframes(bytes(frames))
    return path
