from ..schemas import CharacterSheet, Location, StoryDraft, StoryRequest, Storyboard
from .base import Agent

MAX_WORDS_PER_LINE = 12  # ≈ 4-5 s of speech → fits one ~5 s AI clip (each line = one shot)
MAX_WORDS_PER_SCENE = 3 * MAX_WORDS_PER_LINE
NATIVE_MAX_WORDS = 22      # ≈ 9 s of speech: fits a 10 s native-audio film
NATIVE_MAX_LINE_WORDS = 8


class Director(Agent):
    name = "director"
    title = "Director"
    # NOTE: no example character names in this prompt. Models copy names from examples
    # (an earlier version said "Pip leaps…" and stories started featuring a "Pip").
    system_prompt = (
        "You are the director and dialogue writer of a short animated film that will be AI-animated. "
        "This is a CARTOON, not a documentary: the story is told through the characters talking to "
        "each other and reacting. Each scene opens with a ~2 second shot of its action with no "
        "dialogue, then every dialogue line becomes its own shot of the speaker talking (the camera "
        "cuts between speakers). The pacing is lively and easy to follow. Rules:\n"
        "1. One scene per story beat, in order. `action` is the ONE visible physical action of the "
        "scene (e.g. '<hero> tries to jump the gap and lands with a splash'); the first line's shot "
        "shows it.\n"
        "2. DIALOGUE CARRIES THE STORY: 2 lines per scene (3 at most) of back-and-forth between "
        "characters who are both on screen. A child must understand the whole story from the dialogue.\n"
        "3. Write dialogue for YOUNG CHILDREN, like a good preschool or kids' TV show:\n"
        "   - short, simple sentences with everyday words a 5-year-old knows (no idioms, no puns that "
        "need explaining, no sarcasm);\n"
        "   - say plainly what is happening and how they feel ('Oh no, it's too far!', 'I'm scared.', "
        "'You can do it!');\n"
        "   - each line answers or reacts to the line before it;\n"
        "   - one small joke or funny reaction per scene at most;\n"
        "   - warm and kind: the friends encourage each other.\n"
        f"4. Each line: at most {MAX_WORDS_PER_LINE} words, easy to say aloud, with an `emotion` "
        "(happy, excited, scared, worried, surprised, sad, proud, giggling, calm…).\n"
        "5. The Narrator speaks AT MOST ONCE in the whole cartoon: one short line (max 10 words) in "
        "scene 1 only, or not at all. Never use the Narrator to explain what happens.\n"
        "6. SHOW, DON'T TELL: lines only refer to what is visible in that scene. Key events (the "
        "problem, the clever idea, the solution) must happen on screen.\n"
        "7. Define 1-3 locations ONCE in `locations`, each with a fixed visual description. Every "
        "scene names one in `location`; `setting` adds only what is specific to this scene.\n"
        "8. List in `characters` everyone visible. Anything that matters later must be visible earlier.\n"
        "9. Camera moves: zoom_in, zoom_out, pan_left, pan_right, static. End on a funny or warm "
        "payoff line from a character, not the narrator."
    )

    async def run(self, draft: StoryDraft, sheet: CharacterSheet, req: StoryRequest, notes: str = "",
                  previous: Storyboard | None = None) -> Storyboard:
        await self.say("Revising the storyboard from critic notes…" if notes else "Blocking out scenes…")
        cast = "\n".join(f"- {c.name}: {c.visual}" for c in sheet.characters)
        beats = "\n".join(f"{i + 1}. {b}" for i, b in enumerate(draft.beats))
        user = (
            f"Title: {draft.title}\nLogline: {draft.logline}\nMoral: {draft.moral}\n"
            f"Cast:\n{cast}\nBeats:\n{beats}\n\n"
            f"Create exactly {req.num_scenes} scenes (one per beat), index starting at 1."
        )
        if req.native:
            user += (f"\n\nIMPORTANT: this is ONE continuous {req.film_seconds}-second film ({req.film_scenes} "
                     f"shots in one place), and the video model speaks the dialogue itself. Write AT MOST "
                     f"{req.film_max_lines} lines in total (1-2 per shot), each 2-{NATIVE_MAX_LINE_WORDS} words, "
                     f"at most {req.film_max_words} words altogether. No Narrator. Use exactly one location. "
                     f"Actions must be small and gentle (a look, a hop, a smile), not big chases.")
        if notes and previous:
            user += (f"\n\nYour previous storyboard:\n{previous.model_dump_json(include={'locations', 'scenes'})}"
                     f"\n\nThe critic rejected it. Fix ALL of these notes:\n{notes}\n\n"
                     f"When revising you may change the story events of any scene (you are no longer bound "
                     f"to the beats one-to-one), but you MUST keep exactly {req.num_scenes} scenes. If a note "
                     f"asks for an extra scene, merge or replace weaker scene content instead.")
        board = await self.ask(user, Storyboard, mock=lambda: _mock(draft, sheet, req))
        self.normalize(board, sheet, req)
        await self.say(f"Storyboard ready: {len(board.scenes)} scenes, "
                       f"{len(board.locations)} locations", data=board.model_dump())
        return board

    @staticmethod
    def normalize(board: Storyboard, sheet: CharacterSheet, req: StoryRequest) -> None:
        """Deterministic clean-up: exact scene count, valid speakers, every location defined,
        and the narrator limited to one line in scene 1 (cartoon, not documentary)."""
        names = {c.name for c in sheet.characters}
        board.scenes = board.scenes[: req.num_scenes]
        known = {loc.name.lower(): loc for loc in board.locations}
        narrator_used = req.native  # native films: no narrator at all
        for i, sc in enumerate(board.scenes, 1):
            sc.index = i
            sc.characters = [c for c in sc.characters if c in names]
            kept = []
            for ln in sc.lines:
                is_narr = ln.speaker not in names
                if is_narr and (i != 1 or narrator_used):
                    continue  # drop extra narration: the characters must carry the story
                narrator_used = narrator_used or is_narr
                kept.append(ln)
            sc.lines = kept
            if req.native:  # hard budget: the video model only has ~10 s to say everything
                sc.lines = sc.lines[:2]
            for ln in sc.lines:
                if ln.speaker not in names:
                    ln.speaker = "Narrator"
                elif ln.speaker not in sc.characters:  # whoever speaks must be on screen
                    sc.characters.append(ln.speaker)
            if not sc.location or sc.location.lower() not in known:
                loc = Location(name=sc.location or f"place {i}", description=sc.setting or sc.action)
                board.locations.append(loc)
                known[loc.name.lower()] = loc
                sc.location = loc.name
            else:
                sc.location = known[sc.location.lower()].name
        if req.native:  # line budget for the film length: trim second lines, middle shots first
            order = sorted(range(len(board.scenes)), key=lambda j: (j == 0, j == len(board.scenes) - 1))
            while sum(len(sc.lines) for sc in board.scenes) > req.film_max_lines:
                j = next((j for j in order if len(board.scenes[j].lines) > 1), None)
                if j is None:
                    break
                board.scenes[j].lines.pop()


def _mock(draft: StoryDraft, sheet: CharacterSheet, req: StoryRequest) -> dict:
    moves = ["zoom_in", "pan_right", "zoom_out", "pan_left", "zoom_in", "static", "pan_right", "zoom_out"]
    names = [c.name for c in sheet.characters]
    a, b = names[0], names[1 % len(names)]
    talk = [
        [(a, b, "Whoa! A map, inside an acorn!", "amazed"), (b, a, "Mm? Wake me when it's lunch.", "sleepy")],
        [(a, b, "Please, Momo, it's an adventure!", "pleading"), (b, a, "Fine. But slowly.", "grumpy")],
        [(a, b, "That bridge is wobbling. I'm not going!", "scared"), (b, a, "Wobbly is just fun-shaped.", "calm")],
        [(b, a, "See? One step. Then another.", "encouraging"), (a, b, "Okay… one tiny step.", "nervous")],
        [(a, b, "I did it! I'm a bridge hero!", "proud"), (b, a, "Told you. Slow and steady.", "smug")],
        [(a, b, "The treasure is… the sunrise?", "surprised"), (b, a, "Best treasure there is.", "warm")],
        [(a, b, "Let's draw a map for everyone!", "excited"), (b, a, "After a nap.", "sleepy")],
        [(a, b, "Same time tomorrow?", "hopeful"), (b, a, "Bring snacks.", "giggling")],
    ]
    locs = ["sunny forest", "rope-bridge canyon", "hilltop"]
    scenes = []
    for i, beat in enumerate(draft.beats[: req.num_scenes]):
        lines = [{"speaker": "Narrator", "text": "Deep in the forest, a fox finds something odd."}] if i == 0 else []
        lines += [{"speaker": sp, "to": to, "text": t, "emotion": e} for sp, to, t, e in talk[i % 8]]
        scenes.append({
            "index": i + 1,
            "location": locs[min(2, i * 3 // max(1, req.num_scenes))],
            "setting": "close on the characters",
            "action": beat,
            "characters": [a, b],
            "camera": moves[i % len(moves)],
            "lines": lines,
        })
    return {
        "locations": [
            {"name": "sunny forest", "description": "bright green forest clearing, tall oaks, mushrooms, dappled light"},
            {"name": "rope-bridge canyon", "description": "misty canyon with a rickety rope bridge, orange rock walls"},
            {"name": "hilltop", "description": "grassy hilltop above the clouds, wildflowers, wide sky"},
        ],
        "scenes": scenes,
    }
