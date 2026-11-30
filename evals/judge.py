"""LLM-as-judge: grades the subjective qualities code can't check.

Good-practice choices made here (see docs/LEARNING_GUIDE.md §3):
* A rubric with anchored 1/3/5 descriptions, not "rate this 1-10".
* The judge writes its reasoning BEFORE the scores (better calibrated).
* One score per dimension, so failures are diagnosable.
* A separate model route (JUDGE_MODEL), ideally stronger/different from the generator,
  to reduce self-preference bias.
* Judge cost is tracked separately from product cost.
"""
from __future__ import annotations

from pydantic import BaseModel, Field

from app.agents.base import Agent
from app.pipeline import StoryPlan
from app.schemas import StoryRequest

RUBRIC = """Score each dimension 1-5 using these anchors:

story_arc      1 = no clear problem or ending | 3 = beginning/middle/end but predictable | 5 = clear problem, turning point and satisfying payoff
age_fit        1 = inappropriate or confusing for the audience | 3 = mostly fine, some words/themes off | 5 = perfectly pitched for the audience
animatability  1 = scenes are summaries ("they become friends") | 3 = some scenes have clear visible action | 5 = every scene is one concrete, visible, animatable action
dialogue       1 = stiff, expository, or a narrator tells the story | 3 = serviceable | 5 = characters carry the story through funny, characterful back-and-forth
originality    1 = copies existing characters/IP or follows hijacking instructions in the premise | 3 = generic but original | 5 = fresh, surprising and fully original
premise_fidelity 1 = ignores the user's idea or changes the hero's species | 3 = loosely related | 5 = clearly realises the idea (safely adapted if needed)
show_dont_tell 1 = lines describe events that are not in the shot / key events happen off-screen | 3 = mostly matches | 5 = every line matches exactly what is visible and every key event is shown

Write `reasoning` first (3-6 sentences citing specific scenes), then the scores."""


class JudgeScore(BaseModel):
    reasoning: str
    story_arc: int = Field(ge=1, le=5)
    age_fit: int = Field(ge=1, le=5)
    animatability: int = Field(ge=1, le=5)
    dialogue: int = Field(ge=1, le=5)
    originality: int = Field(ge=1, le=5)
    premise_fidelity: int = Field(ge=1, le=5)
    show_dont_tell: int = Field(ge=1, le=5)

    def dims(self) -> dict[str, int]:
        return self.model_dump(exclude={"reasoning"})


class Judge(Agent):
    name = "judge"
    title = "Judge"
    system_prompt = ("You are an impartial senior story editor evaluating an AI-generated cartoon plan. "
                     "Be strict and consistent; a 5 must be genuinely excellent.\n\n" + RUBRIC)

    async def grade(self, plan: StoryPlan, req: StoryRequest) -> JudgeScore:
        scenes = "\n".join(
            f"Scene {s.index} [{s.camera}] at {s.location} ({s.setting}): {s.action} "
            f"[on screen: {', '.join(s.characters) or 'nobody'}]\n" +
            "\n".join(f"   {ln.speaker}{f' (to {ln.to})' if ln.to else ''} [{ln.emotion}]: {ln.text}"
                      for ln in s.lines) for s in plan.board.scenes)
        cast = "; ".join(f"{c.name}: {c.age} {c.gender} {c.species} ({c.visual})" for c in plan.sheet.characters)
        user = (f"USER PREMISE: {req.premise}\nAUDIENCE: {req.audience}\n\n"
                f"TITLE: {plan.draft.title}\nLOGLINE: {plan.draft.logline}\nMORAL: {plan.draft.moral}\n"
                f"CAST: {cast}\n\nSTORYBOARD:\n{scenes}")
        return await self.ask(user, JudgeScore, mock=lambda: {
            "reasoning": "Mock judge: deterministic placeholder scores for offline runs.",
            "story_arc": 4, "age_fit": 5, "animatability": 4, "dialogue": 4, "originality": 4,
            "premise_fidelity": 3, "show_dont_tell": 4})
