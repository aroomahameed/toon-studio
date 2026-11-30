"""The orchestrator: a linear multi-agent pipeline with one feedback loop.

  Writer → Character Designer → Director ⇄ Critic → [quality gate] → Art Director
        → character sheets → keyframes (in order, reference-conditioned) → animate (parallel)

Every step emits events, which the web UI streams live (Server-Sent Events)."""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from .agents import ArtDirector, CharacterDesigner, Critic, Director, StoryWriter
from .agents.base import Emit
from .config import DATA_DIR, Settings
from .llm import CostTracker, make_llm
from .render import audio as aud
from .render import fal
from .render import images as img
from .render import video as vid
from .render.ff import duration as ffprobe_duration
from .render.ff import RenderError, require_ffmpeg
from .render.music import synth_music
from .render.overlays import title_card
from .agents.art_director import talk_prompt
from .schemas import (Cartoon, CharacterSheet, Critique, Line, Scene, Shot, StoryDraft, Storyboard,
                      StoryRequest)


class QualityGateError(RuntimeError):
    pass


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "character"


@dataclass
class StoryPlan:
    draft: StoryDraft
    sheet: CharacterSheet
    board: Storyboard
    critique: Critique | None
    revisions: int
    timings: dict = field(default_factory=dict)   # seconds spent per agent stage

    def to_dict(self, req: StoryRequest) -> dict:
        """Everything needed to render this plan later (same layout as plan_rejected.json)."""
        return {"request": req.model_dump(), "draft": self.draft.model_dump(),
                "characters": self.sheet.model_dump(), "storyboard": self.board.model_dump(),
                "critique": self.critique.model_dump() if self.critique else None,
                "revisions": self.revisions, "timings_s": self.timings}

    @staticmethod
    def from_dict(d: dict) -> tuple[StoryRequest, "StoryPlan"]:
        # model_construct: a film request may hold 3 scenes, below the 4 a user may ask for
        req = StoryRequest.model_construct(**d["request"])
        return req, StoryPlan(StoryDraft.model_validate(d["draft"]),
                              CharacterSheet.model_validate(d["characters"]),
                              Storyboard.model_validate(d["storyboard"]),
                              Critique.model_validate(d["critique"]) if d.get("critique") else None,
                              d.get("revisions", 0), d.get("timings_s", {}))


class Pipeline:
    def __init__(self, settings: Settings, emit: Emit, job_id: str):
        self.s, self.emit, self.id = settings, emit, job_id
        self.tracker = CostTracker()
        self.quality, self.preset = "preview", None
        self.out_dir = DATA_DIR / "cartoons" / job_id
        self.work = self.out_dir / "work"
        self.frames = self.out_dir / "frames"

    async def _resolve_quality(self, req: StoryRequest) -> None:
        q = req.quality or self.s.video_quality
        if q not in vid.PRESETS:
            q = "preview"
        if q != "preview" and not self.s.fal_key:
            await self.emit({"type": "warn", "message": "No FAL_KEY set: rendering a free PREVIEW (camera moves "
                                                        "on stills). Add FAL_KEY for real AI animation."})
            q = "preview"
        self.quality = q
        self.preset = vid.PRESETS.get(q)
        await self.emit({"type": "quality", "quality": q,
                         "label": self.preset.label if self.preset else "Preview · no AI animation"})

    async def stage(self, name: str, label: str) -> None:
        await self.emit({"type": "stage", "stage": name, "label": label})

    async def prepare(self, req: StoryRequest) -> StoryRequest:
        """Pick the quality preset and fit the request to it (film modes: length decides scenes).
        Done BEFORE planning, so the writer and director write for the film that will be made."""
        await self._resolve_quality(req)
        req = req.model_copy(update={"quality": self.quality})
        if self.preset and self.preset.native:
            if req.film_seconds not in self.preset.durations:  # clamp to the model's longest film
                req = req.model_copy(update={"film_seconds": max(self.preset.durations)})
            req = req.model_copy(update={"num_scenes": req.film_scenes})  # 10/15/20 s → 3/4/5 shots
        return req

    async def cost(self) -> None:
        await self.emit({"type": "cost", "cost": self.tracker.report.model_dump_public()})

    async def plan(self, req: StoryRequest) -> StoryPlan:
        """Creative phase: text-only, cheap (~1 cent), no rendering.
        Reused by the web app, the MCP `plan_cartoon` tool and the eval harness."""
        llm = make_llm(self.s)
        args = (llm, self.s, self.tracker, self.emit)
        writer, designer, director, critic, art = (StoryWriter(*args), CharacterDesigner(*args),
                                                   Director(*args), Critic(*args), ArtDirector(*args))
        timings: dict[str, float] = {}
        clock = [time.perf_counter()]

        async def lap(name: str) -> None:  # observability: how long did each agent take?
            now = time.perf_counter()
            timings[name] = round(timings.get(name, 0.0) + now - clock[0], 1)
            clock[0] = now
            await self.emit({"type": "timing", "stage": name, "secs": timings[name]})

        await self.stage("story", "Writing the story")
        draft = await writer.run(req)
        await lap("writer")
        await self.cost()

        await self.stage("design", "Designing characters")
        sheet = await designer.run(draft, req)
        await lap("designer")
        await self.cost()

        await self.stage("board", "Storyboarding")
        board = await director.run(draft, sheet, req)
        await lap("director")
        critique, revisions = None, 0
        best: tuple[Storyboard, Critique] | None = None
        for rnd in range(self.s.critic_rounds + 1):  # evaluator-optimizer loop
            critique = await critic.run(draft, board, sheet, req)
            await lap("critic")
            await self.cost()
            if best is None or critique.score > best[1].score:
                best = (board, critique)
            if critique.approved or rnd == self.s.critic_rounds:
                break
            notes = critique.revision_notes or "\n".join(critique.issues)
            await self.stage("board", f"Revising the storyboard (round {rnd + 1})")
            board = await director.run(draft, sheet, req, notes=notes, previous=board)
            await lap("director")
            revisions += 1
        if best and not critique.approved and best[1].score > critique.score:
            # a revision can make things worse: keep the best-scoring storyboard, not the last one
            board, critique = best
            await self.emit({"type": "warn", "message": f"Keeping the best storyboard (score {critique.score}/10)"})

        await self.stage("art", "Art direction")
        board = await art.run(board, sheet, req)
        await lap("art_director")
        await self.cost()
        timings["total"] = round(sum(v for k, v in timings.items()), 1)
        return StoryPlan(draft, sheet, board, critique, revisions, timings)

    async def run(self, req: StoryRequest, plan: StoryPlan | None = None) -> Cartoon:
        """Plan (or reuse an approved plan) and render. With `plan`, the story the user approved is
        animated as-is: no new writing, no surprise changes (human-in-the-loop)."""
        require_ffmpeg()
        self.work.mkdir(parents=True, exist_ok=True)
        self.frames.mkdir(parents=True, exist_ok=True)
        req = await self.prepare(req)
        if plan is not None:
            if len(plan.board.scenes) != req.num_scenes and self.preset and self.preset.native:
                raise ValueError(f"This plan has {len(plan.board.scenes)} scenes but a {req.film_seconds} s "
                                 f"film needs {req.num_scenes}. Plan again with the same quality and length.")
            await self.stage("story", "Using the approved plan (no re-writing)")
        p = plan or await self.plan(req)
        draft, sheet, board, critique = p.draft, p.sheet, p.board, p.critique

        # ---------------- quality gate: don't pay to render a plan we know is weak ----------
        if critique and not critique.approved:
            notes = critique.revision_notes or "; ".join(critique.issues)
            if self.preset and self.s.quality_gate == "block":
                # save the rejected plan so it can be inspected and turned into an eval case
                (self.out_dir / "plan_rejected.json").write_text(json.dumps({
                    "request": req.model_dump(), "draft": draft.model_dump(), "characters": sheet.model_dump(),
                    "storyboard": board.model_dump(), "critique": critique.model_dump(),
                    "revisions": p.revisions}, indent=2, ensure_ascii=False), encoding="utf-8")
                raise QualityGateError(
                    f"The critic still rejects the storyboard after {p.revisions} revision(s) "
                    f"(score {critique.score}/10), so nothing was rendered and no image/video money was "
                    f"spent. The plan was saved to {self.out_dir / 'plan_rejected.json'}. Try again, use a "
                    f"stronger LLM for the director, or set QUALITY_GATE=warn. "
                    f"Critic notes: {notes}")
            await self.emit({"type": "warn", "message": f"Rendering although the critic rejected the plan "
                                                        f"(score {critique.score}/10): {notes}"})

        if self.preset and self.preset.native:
            return await self._run_native(req, draft, sheet, board, critique)

        # ---------------- production phase (images, voice, motion) ----------
        voices = {c.name: (c.voice, c.voice_pitch) for c in sheet.characters}
        accents = {c.name: img.color_for(c.name) for c in sheet.characters}
        seed = int(hashlib.md5(self.id.encode()).hexdigest()[:7], 16)
        sem = asyncio.Semaphore(self.s.max_concurrency)

        # 1) character model sheets → the visual "truth" every scene is drawn from
        await self.stage("sheets", "Drawing character sheets")
        char_refs = await self._character_sheets(sheet, req, seed, accents, sem)

        # 2) scene keyframes, IN ORDER: a scene reuses the first keyframe drawn at its location
        await self.stage("keyframes", "Drawing scenes")
        key_urls = await self._keyframes(board, sheet, char_refs, seed, accents)

        # 3) voice + animation + assembly per scene, in parallel
        await self.stage("render", "Animating scenes")

        chars = {c.name: c for c in sheet.characters}

        async def render(sc: Scene) -> list[Path]:
            async with sem:
                return await self._animate_scene(sc, key_urls.get(sc.index), seed, voices, accents, chars,
                                                 req.style)

        async def card(tag: str, title: str, sub: str, text: str) -> list[Path]:
            async with sem:
                return [await self._render_card(tag, title, sub, text)]

        tasks = [card("intro", draft.title, draft.logline, draft.title)]
        tasks += [render(sc) for sc in board.scenes]
        tasks.append(card("outro", "The End", draft.moral, f"The end. {draft.moral}".strip()))
        parts = [p for group in await asyncio.gather(*tasks) for p in group]

        await self.stage("assemble", "Assembling final cut")
        if self.s.music == "off":
            final = await vid.concat(parts, self.out_dir / "cartoon.mp4", reencode=True)
        else:
            raw = await vid.concat(parts, self.work / "cartoon_dialogue.mp4", reencode=True)
            final = await self._add_music(raw, self.out_dir / "cartoon.mp4", seed)
        first = self.frames / "scene_1.png"
        Image.open(first).convert("RGB").save(self.out_dir / "thumb.jpg", quality=85)
        total = sum(sc.duration for sc in board.scenes)
        shutil.rmtree(self.work, ignore_errors=True)
        await self.cost()

        return Cartoon(
            id=self.id, request=req, title=draft.title, logline=draft.logline, moral=draft.moral,
            characters=sheet.characters, locations=board.locations, scenes=board.scenes,
            critique=critique, quality=self.quality,
            video_url=f"/media/{self.id}/{final.name}", thumbnail_url=f"/media/{self.id}/thumb.jpg",
            duration=round(total, 1), cost=self.tracker.report.model_dump_public(),
        )

    async def _character_sheets(self, sheet: CharacterSheet, req: StoryRequest, seed: int,
                                accents: dict, sem: asyncio.Semaphore) -> dict[str, str | None]:
        async def one(ch) -> tuple[str, str | None]:
            out = self.frames / f"char_{_slug(ch.name)}.png"
            async with sem:
                try:
                    res = await img.generate_character_sheet(self.s, ch, req.style, seed, out, accents[ch.name])
                except Exception as e:
                    await self.emit({"type": "warn", "message": f"Character sheet for {ch.name} failed ({e}); "
                                                                f"using placeholder"})
                    img._placeholder_character(ch.name, accents[ch.name], out)
                    res = img.ImageResult(out, None, 0.0)
            self.tracker.add_image(res.cost)
            ch.ref_image = f"/media/{self.id}/frames/{out.name}"
            await self.emit({"type": "character", "name": ch.name, "image": ch.ref_image})
            return ch.name, res.url

        refs = dict(await asyncio.gather(*(one(ch) for ch in sheet.characters)))
        await self.cost()
        return refs

    async def _keyframes(self, board: Storyboard, sheet: CharacterSheet, char_refs: dict[str, str | None],
                         seed: int, accents: dict) -> dict[int, str | None]:
        chars = {c.name: c for c in sheet.characters}
        loc_ref: dict[str, str] = {}
        urls: dict[int, str | None] = {}
        for sc in board.scenes:
            refs = [(f"{n}, the {chars[n].species}", char_refs[n]) for n in sc.characters
                    if char_refs.get(n)][:3]
            # NOTE: no location-image reference. Passing scene 1's picture made every later scene copy
            # its layout (same lineup, no visible action). Locations stay consistent via the text bible.
            frame = self.frames / f"scene_{sc.index}.png"
            try:
                res = await img.generate_keyframe(self.s, sc, seed, frame, accents, refs=refs)
            except Exception as e:  # never lose the whole cartoon to one bad image call
                await self.emit({"type": "warn", "message": f"Scene {sc.index} keyframe failed ({e}); "
                                                            f"using placeholder"})
                img._placeholder(self.s, sc, frame, accents)
                res = img.ImageResult(frame, None, 0.0)
            self.tracker.add_image(res.cost)
            if res.url and sc.location not in loc_ref:
                loc_ref[sc.location] = res.url
            urls[sc.index] = res.url
            sc.image_path = f"/media/{self.id}/frames/{frame.name}"
            await self.emit({"type": "scene", "index": sc.index, "status": "keyframe", "image": sc.image_path})
            await self.cost()
        return urls

    async def _animate_scene(self, sc: Scene, key_url: str | None, seed: int, voices: dict, accents: dict,
                             chars: dict, style: str) -> list[Path]:
        """A scene = an ACTION shot (the scene's physical action, no dialogue, ~3 s; the narrator's
        one line, if any, plays over it) followed by one TALKING shot per dialogue line ("mouth flaps":
        the speaker talks for the whole shot). The action shot gives the story room to breathe and
        makes it readable even without dialogue.

        The action shot starts from the clean scene picture. Every talking shot then starts from the
        action shot's LAST frame (the state after the action), so cuts don't rewind the action. They
        all share that one anchor; chaining shot-to-shot made cheap models drift (a lion and a mouse
        turned into a bear and a leopard)."""
        frame = self.frames / f"scene_{sc.index}.png"
        narration = [l for l in sc.lines if l.speaker == "Narrator" and l.text]
        talk = [l for l in sc.lines if l.speaker != "Narrator" and l.text]
        # (lines spoken in the shot, motion prompt, minimum seconds)
        plan = [(narration, talk_prompt(sc, Line(speaker="Narrator", text=""), chars, style, first=True),
                 self.s.action_shot_secs)]
        plan += [([l], talk_prompt(sc, l, chars, style, first=False), 1.4) for l in talk]
        parts: list[Path] = []
        sc.shots, sc.ai_clips = [], 0
        moves = [sc.camera, "static", "zoom_in", "static"]
        start_img, start_url = frame, key_url  # becomes the after-action frame once shot 1 is done
        for k, (spoken, prompt, min_len) in enumerate(plan):
            tag = f"scene_{sc.index}_shot_{k + 1}"
            audio, cues, secs = await aud.build_scene_audio(
                self.s, spoken, voices, self.work, tag, min_len=min_len,
                lead_in=self.s.line_pause if spoken else 0.0, tail=self.s.line_pause + 0.1)
            await self.emit({"type": "scene", "index": sc.index, "status": f"shot {k + 1}/{len(plan)}"})
            clip = None
            if self.preset:
                try:
                    clip, secs, last = await vid.animate_shot(self.s, self.preset, prompt, start_img,
                                                              start_url, secs, self.work, tag, seed + k)
                    self.tracker.add_video(self.preset.price_per_clip)
                    sc.ai_clips += 1
                    if k == 0:  # talking shots continue from where the action ended
                        start_img, start_url = last, None
                    await self.cost()
                except Exception as e:
                    await self.emit({"type": "warn", "message": f"Scene {sc.index} shot {k + 1} animation failed "
                                                               f"({e}); using camera motion"})
            if clip is None:
                clip = await vid.camera_move_clip(self.s, start_img, moves[k % len(moves)], secs,
                                                  self.work / f"{tag}_clip.mp4")
            out = self.work / f"{tag}.mp4"
            await vid.compose_scene(self.s, clip, audio, cues, secs, accents, self.work, tag, out,
                                    subtitles=bool(spoken), fade_in=(k == 0), fade_out=(k == len(plan) - 1))
            line = spoken[0] if spoken else None
            sc.shots.append(Shot(index=k + 1, speaker=line.speaker if line else "", text=line.text if line else "",
                                 prompt=prompt, duration=round(secs, 2)))
            parts.append(out)
        sc.duration = round(sum(sh.duration for sh in sc.shots), 2)
        await self.emit({"type": "scene", "index": sc.index, "status": "done"})
        await self.cost()
        return parts

    async def _run_native(self, req: StoryRequest, draft: StoryDraft, sheet: CharacterSheet,
                          board: Storyboard, critique: Critique | None) -> Cartoon:
        """Film mode: ONE native-audio generation makes the whole film (shots, voices, lip-sync,
        ambience), starting from one reference-based opening picture with the whole cast."""
        accents = {c.name: img.color_for(c.name) for c in sheet.characters}
        seed = int(hashlib.md5(self.id.encode()).hexdigest()[:7], 16)
        sem = asyncio.Semaphore(self.s.max_concurrency)

        await self.stage("sheets", "Drawing character sheets")
        char_refs = await self._character_sheets(sheet, req, seed, accents, sem)

        await self.stage("keyframes", "Drawing the opening shot")
        opening = board.scenes[0].model_copy(deep=True)
        opening.characters = [c.name for c in sheet.characters]  # whole cast in the first frame
        opening.action = f"{opening.action}. All characters are clearly visible, faces readable"
        urls = await self._keyframes(Storyboard(locations=board.locations, scenes=[opening]), sheet,
                                     char_refs, seed, accents)
        board.scenes[0].image_path = opening.image_path
        frame = self.frames / "scene_1.png"

        await self.stage("render", "Animating the film with voices (takes a few minutes)")
        prompt = vid.native_film_prompt(draft.title, req.style, sheet.characters, board.scenes)
        if req.film_seconds not in self.preset.durations:  # e.g. 20 s asked, Wan's maximum is 15 s
            longest = max(self.preset.durations)
            await self.emit({"type": "warn", "message": f"This model's maximum is {longest} s; making a "
                                                        f"{longest} s film"})
        duration = self.preset.durations.get(req.film_seconds) or self.preset.durations[max(self.preset.durations)]
        payload = {"prompt": prompt, "image_url": urls.get(1) or fal.data_uri(frame), "duration": duration,
                   **self.preset.extra}
        if "wan" in self.preset.model or "heygen" in self.preset.model:
            payload["seed"] = seed
        model = self.s.film_model or self.preset.model
        try:
            body = await fal.fal_run(model, payload, self.s.fal_key, timeout=1200)
        except RenderError as e:
            if "HTTP 422" not in str(e):
                raise
            # the model rejected an optional field: retry with only the documented essentials
            await self.emit({"type": "warn", "message": "Video model rejected an optional setting; retrying "
                                                        "with basic settings"})
            basic = {k: payload[k] for k in ("prompt", "image_url", "duration", "resolution") if k in payload}
            body = await fal.fal_run(model, basic, self.s.fal_key, timeout=1200)
        self.tracker.add_video(self.preset.price_per_sec * float(duration))
        await self.cost()
        raw = await fal.download(fal.video_url_from(body), self.work / "film_raw.mp4")
        film = await vid.normalize_with_audio(self.s, raw, self.work / "film.mp4")
        film_secs = await ffprobe_duration(film)
        for sc in board.scenes:
            sc.duration = round(film_secs / len(board.scenes), 2)
            sc.ai_clips = 0
        board.scenes[0].ai_clips = 1
        await self.emit({"type": "scene", "index": 1, "status": "done"})

        await self.stage("assemble", "Assembling final cut")
        intro = await self._render_card("intro", draft.title, draft.logline, draft.title)
        outro = await self._render_card("outro", "The End", draft.moral, f"The end. {draft.moral}".strip())
        final = await vid.concat([intro, film, outro], self.out_dir / "cartoon.mp4", reencode=True)
        Image.open(frame).convert("RGB").save(self.out_dir / "thumb.jpg", quality=85)
        shutil.rmtree(self.work, ignore_errors=True)
        await self.cost()
        return Cartoon(
            id=self.id, request=req, title=draft.title, logline=draft.logline, moral=draft.moral,
            characters=sheet.characters, locations=board.locations, scenes=board.scenes,
            critique=critique, quality=self.quality, film_prompt=prompt,
            film_prompt_expanded=str(body.get("actual_prompt") or ""),
            video_url=f"/media/{self.id}/{final.name}", thumbnail_url=f"/media/{self.id}/thumb.jpg",
            duration=round(film_secs, 1), cost=self.tracker.report.model_dump_public(),
        )

    async def _add_music(self, video: Path, out: Path, seed: int) -> Path:
        """Mix a soft score under the whole film; it ducks automatically while anyone speaks."""
        secs = await ffprobe_duration(video)
        music = Path(self.s.music_file) if self.s.music_file else None
        if not music or not music.exists():
            if self.s.music_file:
                await self.emit({"type": "warn", "message": f"MUSIC_FILE not found ({self.s.music_file}); "
                                                            f"using the generated score"})
            music = synth_music(self.work / "score.wav", secs, seed)
        try:
            await vid.mix_music(video, music, out, secs, self.s.music_volume)
        except Exception as e:  # music is a nice-to-have: never lose the cartoon over it
            await self.emit({"type": "warn", "message": f"Adding music failed ({e}); keeping dialogue only"})
            shutil.copy(video, out)
        return out

    async def _render_card(self, tag: str, title: str, sub: str, narration: str) -> Path:
        frame = title_card(self.work / f"{tag}.png", self.s.width, self.s.height, title, sub)
        audio, cues, dur = await aud.build_scene_audio(self.s, [Line(speaker="Narrator", text=narration)],
                                                       {}, self.work, tag, min_len=3.0)
        clip = await vid.camera_move_clip(self.s, frame, "zoom_in", dur, self.work / f"{tag}_clip.mp4")
        return await vid.compose_scene(self.s, clip, audio, cues, dur, {}, self.work, tag,
                                       self.work / f"{tag}.mp4", subtitles=False)
