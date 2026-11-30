"""Film mode: one native-audio generation makes the whole 10 s film (voices + lip-sync + sound)."""
import asyncio
import io
import json
import subprocess

from PIL import Image

from app.config import Settings
from app.schemas import StoryRequest


import pytest


@pytest.mark.parametrize("quality,seconds,model,duration,price,scenes,max_lines", [
    ("heygen", 15, "heygen/heygen-video/image-to-video", 15, 0.02 * 15, 4, 6),  # cheapest: HeyGen Video
    ("heygen", 20, "heygen/heygen-video/image-to-video", 20, 0.02 * 20, 5, 8),
    ("native", 10, "wan/v2.6/image-to-video/flash", "10", 0.05 * 10, 3, 4),  # default: Wan 2.6 Flash
    ("native", 15, "wan/v2.6/image-to-video/flash", "15", 0.05 * 15, 4, 6),
    ("native", 20, "wan/v2.6/image-to-video/flash", "15", 0.05 * 15, 4, 6),  # clamped to Wan's 15 s max
    ("film", 20, "fal-ai/ltx-2.3/image-to-video/fast", 20, 0.06 * 20, 5, 8),  # LTX-2.3 Fast 1080p
])
def test_native_film_one_generation_with_voices(tmp_path, monkeypatch, quality, seconds, model, duration,
                                                price, scenes, max_lines):
    monkeypatch.setattr("app.pipeline.DATA_DIR", tmp_path)
    from app.pipeline import Pipeline
    from app.render import fal, images

    async def fake_sheet(s, prompt, seed, out, size="landscape_16_9", fit=True):
        Image.new("RGB", (64, 64), "white").save(out)
        return images.ImageResult(out, f"https://fake/{out.stem}.png", s.image_price)

    calls = []

    async def fake_run(model, payload, key, **_):
        calls.append((model, payload))
        if "kontext" in model:
            return {"images": [{"url": "https://fake/opening.png"}]}
        return {"video": {"url": "https://fake/film.mp4"}, "actual_prompt": "expanded by the model"}

    async def fake_download(url, out):
        if url.endswith(".png"):
            buf = io.BytesIO()
            Image.new("RGB", (160, 90), "skyblue").save(buf, "PNG")
            out.write_bytes(buf.getvalue())
        else:  # a clip WITH audio, like the native-audio models return
            d = float(duration)
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                            f"testsrc2=size=1280x720:rate=24:duration={d}", "-f", "lavfi", "-i",
                            f"sine=frequency=440:duration={d}", "-pix_fmt", "yuv420p", "-shortest", str(out)],
                           check=True)
        return out

    monkeypatch.setattr(images, "_fal", fake_sheet)
    monkeypatch.setattr(fal, "fal_run", fake_run)
    monkeypatch.setattr(fal, "download", fake_download)

    async def emit(_):
        pass

    s = Settings(fal_key="x", image_provider="fal", tts_provider="silent", width=320, height=180, fps=12)
    c = asyncio.run(Pipeline(s, emit, "film").run(StoryRequest(premise="A bunny and a puddle", quality=quality,
                                                               film_seconds=seconds)))

    gen = [(m, p) for m, p in calls if m == model]
    assert len(gen) == 1                                                   # ONE generation for the film
    _, p = gen[0]
    assert p["duration"] == duration
    if "heygen" in model:                                                  # sound is always on
        assert p["resolution"] == "768p" and p["prompt_enhancement"] == "disabled" and "seed" in p
    else:
        assert p["generate_audio"] is True
    if "heygen" in model:
        pass
    elif "wan" in model:
        assert p["multi_shots"] is True and "seed" in p
    else:
        assert "seed" not in p and p["resolution"] == "1080p"             # LTX-2 has no seed field
    assert p["image_url"] == "https://fake/opening.png"                    # starts from the opening shot
    assert len(p["prompt"]) <= 1500 and "Shot 1:" in p["prompt"] and "No subtitles" in p["prompt"]
    lines = [l for sc in c.scenes for l in sc.lines]
    assert len(c.scenes) == scenes and 1 <= len(lines) <= max_lines
    assert all(l.speaker != "Narrator" for l in lines)
    assert all(f'"{l.text}"' in p["prompt"] for l in lines)               # the model speaks the lines
    assert c.film_prompt == p["prompt"] and c.film_prompt_expanded == "expanded by the model"
    assert abs(c.cost["video_usd"] - price) < 1e-9 and c.cost["video_clips"] == 1
    # the final video keeps the generated audio (voices), between title and end cards
    mp4 = tmp_path / "cartoons" / "film" / "cartoon.mp4"
    info = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-show_format",
                                               "-of", "json", str(mp4)]))
    assert {st["codec_type"] for st in info["streams"]} == {"video", "audio"}
    assert float(info["format"]["duration"]) > float(duration)
    vol = subprocess.run(["ffmpeg", "-hide_banner", "-ss", "6", "-t", "3", "-i", str(mp4), "-af", "volumedetect",
                          "-f", "null", "-"], capture_output=True, text=True).stderr
    assert float(vol.split("mean_volume:")[1].split("dB")[0]) > -40          # the film's own sound is there


def test_film_retries_without_optional_fields_on_422(tmp_path, monkeypatch):
    monkeypatch.setattr("app.pipeline.DATA_DIR", tmp_path)
    from app.pipeline import Pipeline
    from app.render import fal, images
    from app.render.ff import RenderError

    async def fake_sheet(s, prompt, seed, out, size="landscape_16_9", fit=True):
        Image.new("RGB", (64, 64), "white").save(out)
        return images.ImageResult(out, f"https://fake/{out.stem}.png", s.image_price)

    sent = []

    async def fake_run(model, payload, key, **_):
        if "kontext" in model:
            return {"images": [{"url": "https://fake/opening.png"}]}
        sent.append(payload)
        if "generate_audio" in payload:
            raise RenderError(f"fal submit {model} HTTP 422: unknown field generate_audio")
        return {"video": {"url": "https://fake/film.mp4"}}

    async def fake_download(url, out):
        if url.endswith(".png"):
            buf = io.BytesIO(); Image.new("RGB", (160, 90), "skyblue").save(buf, "PNG"); out.write_bytes(buf.getvalue())
        else:
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                            "testsrc2=size=1280x720:rate=24:duration=10", "-f", "lavfi", "-i",
                            "sine=frequency=440:duration=10", "-pix_fmt", "yuv420p", "-shortest", str(out)], check=True)
        return out

    monkeypatch.setattr(images, "_fal", fake_sheet)
    monkeypatch.setattr(fal, "fal_run", fake_run)
    monkeypatch.setattr(fal, "download", fake_download)

    async def emit(_):
        pass

    s = Settings(fal_key="x", image_provider="fal", tts_provider="silent", width=320, height=180, fps=12)
    asyncio.run(Pipeline(s, emit, "r").run(StoryRequest(premise="A bunny", quality="film", film_seconds=10)))
    assert len(sent) == 2 and "generate_audio" not in sent[1] and sent[1]["duration"] == 10


def test_render_from_approved_plan_skips_rewriting(tmp_path, monkeypatch):
    """Human-in-the-loop: the storyboard the user approved is animated as-is."""
    monkeypatch.setattr("app.pipeline.DATA_DIR", tmp_path)
    from app.pipeline import Pipeline, StoryPlan
    from app.render import fal, images

    async def fake_sheet(s, prompt, seed, out, size="landscape_16_9", fit=True):
        Image.new("RGB", (64, 64), "white").save(out)
        return images.ImageResult(out, f"https://fake/{out.stem}.png", s.image_price)

    prompts = []

    async def fake_run(model, payload, key, **_):
        if "kontext" in model:
            return {"images": [{"url": "https://fake/opening.png"}]}
        prompts.append(payload["prompt"])
        return {"video": {"url": "https://fake/film.mp4"}}

    async def fake_download(url, out):
        if url.endswith(".png"):
            Image.new("RGB", (160, 90), "skyblue").save(out, "PNG")
        else:
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                            "testsrc2=size=1280x720:rate=24:duration=15", "-f", "lavfi", "-i",
                            "sine=frequency=440:duration=15", "-pix_fmt", "yuv420p", "-shortest", str(out)],
                           check=True)
        return out

    monkeypatch.setattr(images, "_fal", fake_sheet)
    monkeypatch.setattr(fal, "fal_run", fake_run)
    monkeypatch.setattr(fal, "download", fake_download)
    s = Settings(fal_key="x", image_provider="fal", tts_provider="silent", width=320, height=180, fps=12)

    async def quiet(_):
        pass

    async def plan_then_render():
        pipe = Pipeline(s, quiet, "p1")
        req = await pipe.prepare(StoryRequest(premise="A bunny and a puddle", quality="heygen", film_seconds=15))
        plan = await pipe.plan(req)
        plan.board.scenes[0].lines[0].text = "Hop hop, here I come!"     # a line only the plan has
        req2, plan2 = StoryPlan.from_dict(json.loads(json.dumps(plan.to_dict(req))))  # save + load
        stages = []

        async def emit(e):
            if e["type"] == "stage":
                stages.append(e["label"])
        c = await Pipeline(s, emit, "r1").run(req2, plan=plan2)
        return stages, c

    stages, c = asyncio.run(plan_then_render())
    assert "Writing the story" not in stages and any("approved plan" in x for x in stages)
    assert '"Hop hop, here I come!"' in prompts[0] and len(c.scenes) == 4
