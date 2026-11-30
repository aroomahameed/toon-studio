"""Tiny async wrappers around ffmpeg/ffprobe + font lookup."""
from __future__ import annotations

import asyncio
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

from PIL import ImageFont


class RenderError(RuntimeError):
    pass


def require_ffmpeg() -> None:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RenderError("ffmpeg/ffprobe not found on PATH — install ffmpeg (https://ffmpeg.org/download.html)")


async def run(*args: str) -> str:
    # Run in a worker thread with plain subprocess instead of asyncio.create_subprocess_exec:
    # on Windows, uvicorn may use a SelectorEventLoop, which raises NotImplementedError
    # for asyncio subprocesses. This works on every OS and event loop.
    proc = await asyncio.to_thread(subprocess.run, list(args), capture_output=True)
    if proc.returncode != 0:
        raise RenderError(f"{args[0]} failed: {proc.stderr.decode(errors='ignore')[-1200:]}")
    return proc.stdout.decode(errors="ignore")


async def ffmpeg(*args: str) -> None:
    await run("ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args)


async def duration(path: Path) -> float:
    out = await run("ffprobe", "-v", "error", "-show_entries", "format=duration",
                    "-of", "default=nw=1:nk=1", str(path))
    return float(out.strip() or 0)


_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
]


@lru_cache(maxsize=32)
def font(size: int) -> ImageFont.FreeTypeFont:
    for p in _FONT_CANDIDATES:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size=size)  # Pillow >= 10.1
