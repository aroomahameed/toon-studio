from ..schemas import CharacterSheet, Critique, StoryDraft, StoryRequest, Storyboard
from .base import Agent


class Critic(Agent):
    """Reviews the storyboard before any money is spent on images/video.
    Catching problems at the text stage is ~100x cheaper than re-rendering, so the pipeline
    refuses to render a storyboard the critic still rejects (see QUALITY_GATE)."""

    name = "critic"
    title = "Critic"
    system_prompt = (
        "You are a strict story editor for AI-animated kids' TV cartoons. Each dialogue line becomes "
        "a short shot of the speaker talking. Check, scene by scene:\n"
        "1. Premise fidelity: the hero is what the premise describes (species and key trait).\n"
        "2. Cartoon, not documentary: the story is told through the characters talking TO each other; "
        "reading only the character lines (ignoring the narrator), is the whole story clear? The "
        "narrator may speak at most once, in scene 1.\n"
        "3. Show, don't tell: lines match what is visible in that scene; key events happen on screen; "
        "each scene has ONE physical action.\n"
        "4. Continuity: characters, objects and places are introduced before they matter, and nothing "
        "important vanishes without explanation.\n"
        "5. Complete and focused: the hero wants something, faces an obstacle, fails at least once, "
        "earns the turning point, and the last scene clearly resolves the problem on screen. Every "
        "object, line and scene serves the main plot; a 6-year-old could retell it in two sentences.\n"
        "6. Fun and character: distinct personalities, some humor or charm, a satisfying payoff that "
        "shows the moral.\n"
        "7. Kid-friendly dialogue: short, simple, everyday words a 5-year-old knows, no idioms or "
        "sarcasm, no forced catchphrases; each line reacts to the one before.\n"
        "Be harsh: most first drafts deserve 5-7. Score 1-10. Approve only if score >= 7 and rules 1-5 hold. If not approved, give concrete, "
        "numbered revision notes that reference scene indexes."
    )

    async def run(self, draft: StoryDraft, board: Storyboard, sheet: CharacterSheet | None = None,
                  req: StoryRequest | None = None) -> Critique:
        await self.say("Reviewing storyboard…")
        cast = "\n".join(f"- {c.name}: {c.visual}" for c in sheet.characters) if sheet else ""
        premise = f"Premise: {req.premise}\n" if req else ""
        if req:
            premise += (f"The cartoon has EXACTLY {req.num_scenes} scenes. This is fixed: never ask to add or "
                        f"remove scenes. If something is missing, say which scene's content to replace or "
                        f"merge.\n")
        user = (f"{premise}Story: {draft.title} — {draft.logline}\nMoral: {draft.moral}\nCast:\n{cast}\n\n"
                f"Storyboard:\n{board.model_dump_json(include={'locations', 'scenes'})}")
        c = await self.ask(user, Critique, mock=lambda: {
            "approved": True, "score": 8, "issues": ["Scene 3 could use more tension"],
            "revision_notes": ""})
        verdict = "Approved" if c.approved else "Needs revision"
        await self.say(f"{verdict} — score {c.score}/10", data=c.model_dump(),
                       level="info" if c.approved else "warn")
        return c
