"""Cartoon-style subtitle / title cards rendered as transparent PNGs with Pillow.
Rendering text ourselves (instead of ffmpeg drawtext) works with every ffmpeg build."""
from __future__ import annotations

import math
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw

from .ff import font

INK = (25, 25, 30)


def subtitle_png(path: Path, W: int, H: int, speaker: str, text: str, accent: tuple) -> Path:
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    f = font(max(22, H // 24))
    wrapped = textwrap.wrap(text, width=56)[:3]
    lh = f.size + 10
    box_h = lh * len(wrapped) + 36
    x0, x1 = W * 0.08, W * 0.92
    y1 = H - H * 0.05
    y0 = y1 - box_h
    narrator = speaker == "Narrator"
    fill = (255, 248, 220, 235) if narrator else (255, 255, 255, 240)
    d.rounded_rectangle([x0 + 6, y0 + 6, x1 + 6, y1 + 6], 26, fill=(0, 0, 0, 90))  # drop shadow
    d.rounded_rectangle([x0, y0, x1, y1], 26, fill=fill, outline=INK, width=5)
    if not narrator:  # name tag
        nf = font(max(18, H // 32))
        nw = d.textlength(speaker, font=nf)
        d.rounded_rectangle([x0 + 24, y0 - nf.size - 18, x0 + 48 + nw, y0 + 8], 14, fill=accent, outline=INK, width=4)
        d.text((x0 + 36, y0 - nf.size - 10), speaker, font=nf, fill="white", stroke_width=2, stroke_fill=INK)
    for i, ln in enumerate(wrapped):
        tw = d.textlength(ln, font=f)
        style = {"fill": (90, 60, 20)} if narrator else {"fill": INK}
        d.text(((W - tw) / 2, y0 + 18 + i * lh), ln, font=f, **style)
    im.save(path)
    return path


def title_card(path: Path, W: int, H: int, title: str, subtitle: str, colors=((255, 200, 87), (255, 120, 120))) -> Path:
    im = Image.new("RGB", (W, H))
    d = ImageDraw.Draw(im)
    a, b = colors
    for y in range(H):
        t = y / H
        d.line([(0, y), (W, y)], fill=tuple(int(a[i] * (1 - t) + b[i] * t) for i in range(3)))
    cx, cy, R = W / 2, H / 2, W + H  # sunburst wedges
    for k in range(0, 24, 2):
        a0, a1 = math.radians(k * 15), math.radians((k + 1) * 15)
        d.polygon([(cx, cy), (cx + R * math.cos(a0), cy + R * math.sin(a0)),
                   (cx + R * math.cos(a1), cy + R * math.sin(a1))], fill=(255, 235, 170))
    tf = font(max(40, H // 9))
    lines = textwrap.wrap(title, width=22)[:3]
    total = len(lines) * (tf.size + 14)
    y = H / 2 - total / 2 - 30
    for ln in lines:
        tw = d.textlength(ln, font=tf)
        d.text(((W - tw) / 2, y), ln, font=tf, fill="white", stroke_width=8, stroke_fill=INK)
        y += tf.size + 14
    if subtitle:
        sf = font(max(20, H // 26))
        for ln in textwrap.wrap(subtitle, width=60)[:2]:
            tw = d.textlength(ln, font=sf)
            d.text(((W - tw) / 2, y + 20), ln, font=sf, fill=INK)
            y += sf.size + 8
    im.save(path)
    return path
