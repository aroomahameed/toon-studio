import asyncio
import json
import subprocess

import pytest

from app.agents.base import Agent
from app.config import Settings
from app.llm import CostTracker, LLMResult, extract_json
from app.schemas import Critique, StoryRequest


def test_extract_json_handles_fences_and_chatter():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! Here you go: {"a": {"b": 2}} hope it helps') == {"a": {"b": 2}}
    with pytest.raises(ValueError):
        extract_json("no json here")


class FlakyLLM:
    """Returns garbage first, then a valid answer — the agent must self-repair."""

    def __init__(self):
        self.calls = 0

    async def chat(self, agent, cfg, messages, mock=None):
        self.calls += 1
        text = "oops not json" if self.calls == 1 else json.dumps({"approved": True, "score": 9})
        return LLMResult(text, 100, 20)


def test_agent_repairs_invalid_output():
    s = Settings(llm_provider="mock")
    llm, tracker = FlakyLLM(), CostTracker()

    async def emit(_):
        pass

    class Probe(Agent):
        name = "critic"

    out = asyncio.run(Probe(llm, s, tracker, emit).ask("review", Critique))
    assert out.score == 9 and llm.calls == 2
    assert tracker.report.llm_calls == 2 and tracker.report.llm_usd > 0


def test_full_pipeline_produces_video(tmp_path, monkeypatch):
    monkeypatch.setattr("app.pipeline.DATA_DIR", tmp_path)
    from app.pipeline import Pipeline

    events = []

    async def emit(e):
        events.append(e)

    s = Settings(llm_provider="mock", image_provider="placeholder", video_quality="preview",
                 tts_provider="silent", width=320, height=180, fps=12)
    cartoon = asyncio.run(Pipeline(s, emit, "t").run(StoryRequest(premise="A fox and a map", num_scenes=4)))

    assert len(cartoon.scenes) == 4
    # character bible is injected verbatim into every image prompt → visual consistency
    pip = next(c for c in cartoon.characters if c.name == "Pip")
    assert all(pip.visual in sc.image_prompt for sc in cartoon.scenes if "Pip" in sc.characters)
    mp4 = tmp_path / "cartoons" / "t" / "cartoon.mp4"
    dur = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                         "-of", "default=nw=1:nk=1", str(mp4)]))
    assert dur > sum(sc.duration for sc in cartoon.scenes)  # scenes + intro/outro cards
    stages = [e["stage"] for e in events if e["type"] == "stage"]
    assert stages == ["story", "design", "board", "art", "sheets", "keyframes", "render", "assemble"]


def test_one_talking_shot_per_line(tmp_path, monkeypatch):
    """Every dialogue line becomes one AI clip ("mouth flaps"), timed to the line. Shots in a scene
    continue from the previous shot's last frame, and no prompt contains the spoken words."""
    from app.render import fal, video
    from app.pipeline import Pipeline

    monkeypatch.setattr("app.pipeline.DATA_DIR", tmp_path)
    monkeypatch.setitem(video.PRESETS, "standard", video.Preset("test", "fake/model", 0.05))
    submitted = []

    async def fake_run(model, payload, key, **_):
        submitted.append(payload)
        return {"video": {"url": "https://fake/clip.mp4"}}

    async def fake_download(url, out):  # 5 s, 832x480 @16fps, like a Wan 480p clip
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                        "testsrc2=size=832x480:rate=16:duration=5", "-pix_fmt", "yuv420p", str(out)], check=True)
        return out

    monkeypatch.setattr(fal, "fal_run", fake_run)
    monkeypatch.setattr(fal, "download", fake_download)

    async def emit(_):
        pass

    s = Settings(llm_provider="mock", image_provider="placeholder", tts_provider="silent", fal_key="x",
                 width=320, height=180, fps=12)
    c = asyncio.run(Pipeline(s, emit, "ai").run(StoryRequest(premise="A fox and a map", num_scenes=4,
                                                             quality="standard")))
    assert c.quality == "standard"
    talk = lambda sc: [l for l in sc.lines if l.speaker != "Narrator"]
    # every scene = 1 action shot (no dialogue; narration plays over it) + 1 talking shot per line
    assert all(sc.ai_clips == len(sc.shots) == 1 + len(talk(sc)) for sc in c.scenes)
    assert all(sc.shots[0].speaker in ("", "Narrator") for sc in c.scenes)
    clips = sum(sc.ai_clips for sc in c.scenes)
    assert len(submitted) == clips and abs(c.cost["video_usd"] - clips * 0.05) < 1e-9
    assert "mouths stay closed" in c.scenes[1].shots[0].prompt     # action shot: nobody talks
    # talking shots are timed to their line (plus pauses), not to the 5 s clip
    assert all(sh.duration < 5 for sc in c.scenes for sh in sc.shots[1:])
    # every line's words stay OUT of the video prompt (video models paint quoted text)
    for sc in c.scenes:
        for sh in sc.shots:
            assert not sh.text or sh.text not in sh.prompt
            if sh.speaker and sh.speaker != "Narrator":
                assert "talks the whole time" in sh.prompt
    # narrator at most once, in scene 1
    narr = [(sc.index, l) for sc in c.scenes for l in sc.lines if l.speaker == "Narrator"]
    assert len(narr) <= 1 and all(i == 1 for i, _ in narr)


def test_music_bed_is_mixed_under_dialogue(tmp_path):
    from pathlib import Path
    from app.render.music import synth_music
    out = synth_music(Path(tmp_path) / "m.wav", 20, seed=3)
    dur = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                         "-of", "default=nw=1:nk=1", str(out)]))
    assert dur >= 20
    # the generated score is audible but not clipping
    stats = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(out), "-af", "volumedetect", "-f", "null", "-"],
                           capture_output=True, text=True).stderr
    peak = float(stats.split("max_volume:")[1].split("dB")[0])
    assert -6 < peak < 0


def test_no_fal_key_falls_back_to_preview(tmp_path, monkeypatch):
    monkeypatch.setattr("app.pipeline.DATA_DIR", tmp_path)
    from app.pipeline import Pipeline

    warns = []

    async def emit(e):
        if e["type"] == "warn":
            warns.append(e["message"])

    s = Settings(llm_provider="mock", image_provider="placeholder", tts_provider="silent", fal_key="",
                 width=320, height=180, fps=12)
    c = asyncio.run(Pipeline(s, emit, "p").run(StoryRequest(premise="A fox", num_scenes=4, quality="hd")))
    assert c.quality == "preview" and any("FAL_KEY" in w for w in warns)
