"""Tests for the story-quality and visual-consistency fixes."""
import asyncio
import io
import subprocess

import pytest
from PIL import Image

from app.agents.designer import VOICES, cast_voice
from app.config import Settings
from app.schemas import Character, Critique, StoryRequest


def test_voices_match_gender_and_age():
    used: set[str] = set()
    boy = Character(name="Ember", species="baby dragon", gender="male", age="child", visual="x")
    girl = Character(name="Lia", species="girl", gender="female", age="child", visual="x")
    grandpa = Character(name="Opa", species="old owl", gender="male", age="elder", visual="x")
    for ch in (boy, girl, grandpa):
        cast_voice(ch, used, "en-US-AndrewNeural")
    assert boy.voice == "en-US-AnaNeural" and boy.voice_pitch == "-10Hz"   # boy: child voice pitched down
    assert VOICES[girl.voice][0] == "female" and girl.voice_pitch == "+25Hz"  # 2nd child: young female
    assert VOICES[grandpa.voice][0] == "male" and grandpa.voice_pitch == "-6Hz"
    assert len({boy.voice, girl.voice, grandpa.voice}) == 3                 # everyone sounds different


def test_designer_keeps_writers_species(tmp_path, monkeypatch):
    """The designer may not turn the premise's dragon into a fox."""
    monkeypatch.setattr("app.pipeline.DATA_DIR", tmp_path)
    from app.agents import designer as d
    monkeypatch.setattr(d, "_mock", lambda draft: {"characters": [
        {"name": c.name, "visual": f"{c.name}: small orange fox with a teal vest"} for c in draft.characters]})
    from app.pipeline import Pipeline

    async def emit(_):
        pass

    plan = asyncio.run(Pipeline(Settings(), emit, "sp").plan(StoryRequest(premise="A tiny dragon", num_scenes=4)))
    for ch in plan.sheet.characters:
        assert ch.species.split()[-1] in ch.visual.lower()     # species forced into the look
        assert not ch.visual.startswith(ch.name)                # "Ember: Ember: …" prefix removed


def test_quality_gate_blocks_paid_render(tmp_path, monkeypatch):
    monkeypatch.setattr("app.pipeline.DATA_DIR", tmp_path)
    from app.agents.critic import Critic
    from app.pipeline import Pipeline, QualityGateError
    from app.render import fal

    async def always_reject(self, *a, **k):
        return Critique(approved=False, score=4, issues=["rescue happens off-screen"], revision_notes="show it")

    async def must_not_call(*a, **k):
        raise AssertionError("no paid API call may happen when the gate blocks")

    monkeypatch.setattr(Critic, "run", always_reject)
    monkeypatch.setattr(fal, "fal_run", must_not_call)

    async def emit(_):
        pass

    s = Settings(fal_key="x", image_provider="fal", quality_gate="block", critic_rounds=1)
    with pytest.raises(QualityGateError, match="nothing was rendered"):
        asyncio.run(Pipeline(s, emit, "gate").run(StoryRequest(premise="A tiny dragon", num_scenes=4,
                                                                 quality="budget")))
    saved = tmp_path / "cartoons" / "gate" / "plan_rejected.json"
    assert saved.exists() and "off-screen" in saved.read_text(encoding="utf-8")


def test_revision_loop_keeps_best_storyboard(tmp_path, monkeypatch):
    """If revisions make the plan worse (6 → 4 → 3), the best one (6) is kept."""
    monkeypatch.setattr("app.pipeline.DATA_DIR", tmp_path)
    from app.agents.critic import Critic
    from app.pipeline import Pipeline
    scores = iter([6, 4, 3])
    seen_prompts = []

    async def worsening(self, draft, board, sheet=None, req=None):
        seen_prompts.append(req.num_scenes)
        return Critique(approved=False, score=next(scores), issues=["meh"])

    monkeypatch.setattr(Critic, "run", worsening)

    async def emit(_):
        pass

    plan = asyncio.run(Pipeline(Settings(critic_rounds=2), emit, "best").plan(
        StoryRequest(premise="A tiny dragon", num_scenes=5)))
    assert plan.critique.score == 6 and plan.revisions == 2
    assert len(plan.board.scenes) == 5


def test_reference_images_flow_between_scenes(tmp_path, monkeypatch):
    """Character sheets feed every keyframe; a scene at a known location also gets that location's
    first keyframe as a reference."""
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
            return {"images": [{"url": f"https://fake/key{len(calls)}.png"}]}
        return {"video": {"url": "https://fake/clip.mp4"}}

    async def fake_download(url, out):
        if url.endswith(".png"):
            buf = io.BytesIO()
            Image.new("RGB", (160, 90), "skyblue").save(buf, "PNG")
            out.write_bytes(buf.getvalue())
        else:
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                            "testsrc2=size=832x480:rate=16:duration=5", "-pix_fmt", "yuv420p", str(out)], check=True)
        return out

    monkeypatch.setattr(images, "_fal", fake_sheet)
    monkeypatch.setattr(fal, "fal_run", fake_run)
    monkeypatch.setattr(fal, "download", fake_download)

    async def emit(_):
        pass

    s = Settings(fal_key="x", image_provider="fal", image_consistency="reference", tts_provider="silent",
                 width=320, height=180, fps=12)
    c = asyncio.run(Pipeline(s, emit, "ref").run(StoryRequest(premise="A fox and a map", num_scenes=5,
                                                               quality="budget")))
    kontext = [p for m, p in calls if "kontext" in m]
    assert len(kontext) == len(c.scenes)
    assert all(ch.ref_image and ch.ref_image.endswith(".png") for ch in c.characters)
    assert all(any(u.startswith("https://fake/char_") for u in p["image_urls"]) for p in kontext)
    # only character sheets are references (a location image made scenes copy scene 1's layout)
    assert all(all(u.startswith("https://fake/char_") for u in p["image_urls"]) for p in kontext)
    assert c.scenes[0].action in kontext[0]["prompt"]                # the action leads the prompt
    # action shots start from the clean keyframe; talking shots from the action shot's last frame
    videos = [p for m, p in calls if "kontext" not in m]
    action = [p for p in videos if "mouths stay closed" in p["prompt"]]
    talking = [p for p in videos if "talks the whole time" in p["prompt"]]
    assert len(action) == len(c.scenes) and all(p["image_url"].startswith("https://fake/key") for p in action)
    assert talking and all(p["image_url"].startswith("data:image/jpeg") for p in talking)
    assert all("action is already over" in p["prompt"] for p in talking)
    assert all(sc.ai_clips == 1 + sum(l.speaker != "Narrator" for l in sc.lines) for sc in c.scenes)
    assert abs(c.cost["image_usd"] - (len(c.characters) * 0.003 + len(c.scenes) * 0.04)) < 1e-9


def test_director_drops_extra_narration():
    """Narration beyond one line in scene 1 is removed: characters must carry the story."""
    from app.agents.director import Director
    from app.schemas import CharacterSheet, Storyboard
    sheet = CharacterSheet(characters=[Character(name="A", visual="fox"), Character(name="B", visual="frog")])
    board = Storyboard(scenes=[
        {"index": 1, "action": "x", "characters": ["A", "B"], "lines": [
            {"speaker": "Narrator", "text": "Once upon a time."}, {"speaker": "A", "text": "Hi!"},
            {"speaker": "Narrator", "text": "A said hi."}]},
        {"index": 2, "action": "y", "characters": ["A", "B"], "lines": [
            {"speaker": "Narrator", "text": "The path is blocked."}, {"speaker": "B", "text": "Uh oh."}]},
        {"index": 3, "action": "z", "characters": ["A"], "lines": [{"speaker": "A", "text": "Yay"}]},
        {"index": 4, "action": "w", "characters": ["A"], "lines": [{"speaker": "A", "text": "Bye"}]},
    ])
    Director.normalize(board, sheet, StoryRequest(premise="A fox", num_scenes=4))
    narr = [(sc.index, l.text) for sc in board.scenes for l in sc.lines if l.speaker == "Narrator"]
    assert narr == [(1, "Once upon a time.")]
