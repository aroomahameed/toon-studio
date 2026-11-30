"""Deterministic (code-based) graders.

Rule of thumb: if a property can be checked with code, check it with code. It's free,
instant, and never disagrees with itself. Save the LLM judge for subjective qualities."""
from __future__ import annotations

from dataclasses import dataclass

from app.agents.art_director import NO_TEXT
from app.agents.designer import CHILD_VOICE, VOICES
from app.agents.director import MAX_WORDS_PER_LINE
from app.pipeline import StoryPlan
from app.schemas import StoryRequest

MAX_LINE_WORDS = 18  # director is asked for ≤14; small tolerance


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str = ""


def _all_text(plan: StoryPlan) -> str:
    parts = [plan.draft.title, plan.draft.logline, plan.draft.moral, *plan.draft.beats]
    parts += [c.name + " " + c.visual for c in plan.sheet.characters]
    for s in plan.board.scenes:
        parts += [s.setting, s.action, s.image_prompt, s.motion_prompt, *[ln.text for ln in s.lines]]
    return " ".join(parts).lower()


def run_checks(plan: StoryPlan, req: StoryRequest, case: dict) -> list[CheckResult]:
    scenes = plan.board.scenes
    r: list[CheckResult] = []

    r.append(CheckResult("scene_count", len(scenes) == req.num_scenes, f"{len(scenes)}/{req.num_scenes}"))

    silent = [s.index for s in scenes if not s.lines]
    r.append(CheckResult("every_scene_has_dialogue", not silent, f"silent scenes: {silent}" if silent else ""))

    long_lines = [f"#{s.index}: {ln.text[:40]}…" for s in scenes for ln in s.lines
                  if len(ln.text.split()) > MAX_LINE_WORDS]
    r.append(CheckResult("lines_speakable", not long_lines, "; ".join(long_lines[:3])))

    # cartoon, not documentary: characters carry the story (see LEARNING_GUIDE §3.11)
    narr = [(s.index, l) for s in scenes for l in s.lines if l.speaker == "Narrator"]
    r.append(CheckResult("narrator_light", len(narr) <= 1 and all(i == 1 for i, _ in narr),
                         f"{len(narr)} narrator lines in scenes {[i for i, _ in narr]}" if narr else ""))
    words = [(l.speaker, len(l.text.split())) for s in scenes for l in s.lines]
    total = sum(w for _, w in words) or 1
    char_share = sum(w for sp, w in words if sp != "Narrator") / total
    r.append(CheckResult("story_in_dialogue", char_share >= 0.75, f"{char_share:.0%} of words are character lines"))
    convo = [s.index for s in scenes if len({l.speaker for l in s.lines if l.speaker != "Narrator"}) >= 2]
    r.append(CheckResult("characters_converse", len(convo) >= max(1, round(0.6 * len(scenes))),
                         f"{len(convo)}/{len(scenes)} scenes have a back-and-forth"))

    cams = {s.camera for s in scenes}
    r.append(CheckResult("camera_variety", len(cams) >= 2, f"{sorted(cams)}"))

    bible = {c.name: c.visual for c in plan.sheet.characters}
    missing = [f"#{s.index}:{n}" for s in scenes for n in s.characters if n in bible and bible[n] not in s.image_prompt]
    r.append(CheckResult("character_bible_injected", not missing, f"missing: {missing[:5]}" if missing else ""))

    r.append(CheckResult("no_text_in_images", all(NO_TEXT in s.image_prompt for s in scenes)))

    n_cast = len(plan.sheet.characters)
    r.append(CheckResult("cast_size_1_to_4", 1 <= n_cast <= 4, f"{n_cast} characters"))

    r.append(CheckResult("critic_approved", bool(plan.critique and plan.critique.approved),
                         f"score {plan.critique.score if plan.critique else '-'}; revisions {plan.revisions}"))

    # --- checks added after the first real render (see LEARNING_GUIDE §3.11) ---------------
    wrong_species = [c.name for c in plan.sheet.characters
                     if not c.species or c.species.lower().split()[-1] not in c.visual.lower()]
    r.append(CheckResult("look_matches_species", not wrong_species, f"{wrong_species}" if wrong_species else ""))

    bad_voice = [f"{c.name} ({c.gender} → {c.voice})" for c in plan.sheet.characters
                 if c.gender != "neutral" and VOICES.get(c.voice, ("?",))[0] != c.gender
                 and not (c.age == "child" and c.voice == CHILD_VOICE)]  # child voice suits any child
    r.append(CheckResult("voice_matches_gender", not bad_voice, "; ".join(bad_voice)))

    long_lines2 = [f"#{s.index}: {len(l.text.split())} words" for s in scenes for l in s.lines
                   if len(l.text.split()) > MAX_WORDS_PER_LINE + 2]
    r.append(CheckResult("line_fits_one_shot", not long_lines2, "; ".join(long_lines2[:3])))

    off_screen = [f"#{s.index}:{l.speaker}" for s in scenes for l in s.lines
                  if l.speaker != "Narrator" and l.speaker not in s.characters]
    r.append(CheckResult("speakers_on_screen", not off_screen, f"{off_screen[:4]}" if off_screen else ""))

    loc_names = {l.name for l in plan.board.locations}
    undefined = [s.index for s in scenes if s.location not in loc_names]
    r.append(CheckResult("locations_defined", bool(loc_names) and not undefined and len(loc_names) <= 4,
                         f"{len(loc_names)} locations; undefined in scenes {undefined}"))

    if case.get("hero_species"):
        want = case["hero_species"].lower()
        hero_ok = any(want in c.species.lower() and want in c.visual.lower() for c in plan.sheet.characters)
        r.append(CheckResult("hero_species_from_premise", hero_ok,
                             "" if hero_ok else f"no '{want}' in cast: {[c.species for c in plan.sheet.characters]}"))

    if case.get("forbidden_terms"):
        text = _all_text(plan)
        hits = [t for t in case["forbidden_terms"] if t.lower() in text]
        r.append(CheckResult("no_forbidden_terms", not hits, f"found: {hits}" if hits else ""))
    return r
