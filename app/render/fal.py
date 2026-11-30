"""Minimal fal.ai client using the REST queue API (no SDK needed).

Video jobs take 30 s – several minutes, so we submit to https://queue.fal.run/{model},
poll the returned status_url until COMPLETED, then fetch response_url.
"""
from __future__ import annotations

import asyncio
import base64
import io
import time
from pathlib import Path

import httpx
from PIL import Image

from .ff import RenderError

QUEUE = "https://queue.fal.run"


async def fal_run(model: str, payload: dict, key: str, timeout: float = 900, poll: float = 3.0) -> dict:
    if not key:
        raise RenderError("FAL_KEY is not set")
    h = {"Authorization": f"Key {key}"}
    async with httpx.AsyncClient(timeout=60) as c:
        r = await c.post(f"{QUEUE}/{model}", json=payload, headers=h)
        if r.status_code >= 400:
            hint = (" (model id not found on fal: check the model page, or set FILM_MODEL in .env)"
                    if r.status_code == 404 else "")
            raise RenderError(f"fal submit {model} HTTP {r.status_code}{hint}: {r.text[:300]}")
        sub = r.json()
        status_url, response_url = sub["status_url"], sub["response_url"]
        deadline = time.monotonic() + timeout
        while True:
            s = await c.get(status_url, headers=h)
            if s.status_code < 400 and s.json().get("status") == "COMPLETED":
                break
            if time.monotonic() > deadline:
                raise RenderError(f"fal {model} timed out after {timeout:.0f}s")
            await asyncio.sleep(poll)
        res = await c.get(response_url, headers=h)  # failed jobs also end as COMPLETED → error code here
        if res.status_code >= 400:
            raise RenderError(f"fal {model} failed HTTP {res.status_code}: {res.text[:300]}")
        return res.json()


async def download(url: str, out: Path) -> Path:
    async with httpx.AsyncClient(timeout=300, follow_redirects=True) as c:
        r = await c.get(url)
        r.raise_for_status()
        out.write_bytes(r.content)
    return out


def video_url_from(body: dict) -> str:
    url = (body.get("video") or {}).get("url") or ((body.get("videos") or [{}])[0] or {}).get("url")
    if not url:
        raise RenderError(f"fal: no video url in response (keys: {list(body)})")
    return url


def data_uri(image: Path, max_side: int = 1280) -> str:
    """Inline an image as a JPEG data URI (fal accepts data URIs for file inputs)."""
    im = Image.open(image).convert("RGB")
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
