import re

from ..schemas import Character, CharacterSheet, StoryDraft, StoryRequest
from .base import Agent

# Free Microsoft Edge neural voices (edge-tts): id -> (gender, age, description).
# Edge has no English boy voice. As in real cartoons (where boys are usually voiced by women), a
# young boy gets the girl's voice pitched slightly DOWN, which sounds far more natural than a man's
# voice pitched up (that sounded like a chipmunk in a real render).
VOICES: dict[str, tuple[str, str, str]] = {
    "en-US-AnaNeural": ("female", "child", "young girl, bright"),
    "en-US-JennyNeural": ("female", "adult", "adult woman, warm"),
    "en-US-AriaNeural": ("female", "adult", "adult woman, expressive"),
    "en-AU-NatashaNeural": ("female", "adult", "Australian woman, upbeat"),
    "en-GB-SoniaNeural": ("female", "elder", "British woman, crisp, grandmotherly when slowed"),
    "en-US-GuyNeural": ("male", "adult", "adult man, friendly"),
    "en-GB-RyanNeural": ("male", "adult", "British man, cheerful"),
    "en-US-ChristopherNeural": ("male", "elder", "adult man, deep, calm"),
}
CHILD_VOICE = "en-US-AnaNeural"
PITCH = {("male", "child"): "-10Hz", ("female", "child"): "+5Hz", ("male", "elder"): "-6Hz",
         ("female", "elder"): "-6Hz"}


def cast_voice(ch: Character, used: set[str], narrator: str) -> None:
    """Pick a voice whose gender (and ideally age) matches the character. Deterministic code,
    not the LLM, makes this decision, so a boy can never end up with a girl's voice."""
    gender = ch.gender if ch.gender != "neutral" else "female"
    if ch.age == "child" and CHILD_VOICE not in used:  # any child: the child voice first
        ch.voice, ch.voice_pitch = CHILD_VOICE, PITCH.get((ch.gender, "child"), "+0Hz")
        used.add(CHILD_VOICE)
        return
    pool = [v for v, (g, _, _) in VOICES.items() if g == gender and v != narrator] or list(VOICES)
    if ch.age == "child":  # second child: a young-sounding adult voice of the right gender, pitched up
        ch.voice = next((v for v in pool if v not in used), pool[0])
        ch.voice_pitch = "+25Hz" if gender == "female" else "+15Hz"
        used.add(ch.voice)
        return
    if ch.voice in pool and ch.voice not in used:
        choice = ch.voice
    else:
        by_age = [v for v in pool if VOICES[v][1] == ch.age and v not in used]
        free = [v for v in pool if v not in used]
        choice = (by_age or free or pool)[0]
    ch.voice = choice
    ch.voice_pitch = PITCH.get((ch.gender, ch.age), "+0Hz")
    used.add(choice)


class CharacterDesigner(Agent):
    """Produces a 'character bible'. Its locked visual descriptions are injected into every
    image prompt and used to draw each character's model sheet."""

    name = "designer"
    title = "Character Designer"
    system_prompt = (
        "You are a character designer for 2D animation. For each character write a precise, "
        "reusable visual description (25-40 words) that STARTS with the character's species exactly "
        "as given (e.g. 'tiny baby dragon with…'), then body shape, colors with exact names, "
        "clothing, and one or two signature features. Do not put the character's name in the "
        "description. Make characters visually distinct from each other (different species, "
        "silhouettes and colors). Avoid anything resembling existing copyrighted characters."
    )

    async def run(self, draft: StoryDraft, req: StoryRequest) -> CharacterSheet:
        await self.say("Designing characters and casting voices…")
        cast = "\n".join(f"- {c.name}: a {c.age} {c.gender} {c.species}; {c.role}; {c.personality}"
                         for c in draft.characters)
        beats = "\n".join(f"{i + 1}. {b}" for i, b in enumerate(draft.beats))
        user = (f"Story: {draft.title} — {draft.logline}\nBeats:\n{beats}\n\nStyle: {req.style}\n"
                f"Characters (species, gender and age are FIXED, do not change them):\n{cast}")
        sheet = await self.ask(user, CharacterSheet, mock=lambda: _mock(draft))

        # The writer's species/gender/age are authoritative; the designer only adds the look.
        seeds = {c.name: c for c in draft.characters}
        designed = {c.name: c for c in sheet.characters}
        final: list[Character] = []
        used: set[str] = set()
        for seed in draft.characters:
            ch = designed.get(seed.name) or Character(name=seed.name, visual=seed.species)
            ch.species, ch.gender, ch.age = seed.species, seed.gender, seed.age
            ch.personality = ch.personality or seed.personality
            ch.visual = re.sub(rf"^\s*{re.escape(seed.name)}\s*[:,-]\s*", "", ch.visual).strip()
            if seed.species.lower().split()[-1] not in ch.visual.lower():
                ch.visual = f"{seed.species}, {ch.visual}"
            cast_voice(ch, used, self.s.narrator_voice)
            final.append(ch)
        sheet.characters = final
        await self.say(
            "Cast: " + ", ".join(f"{c.name} the {c.species} ({c.age} {c.gender} voice)"
                                 for c in sheet.characters),
            data=sheet.model_dump(),
        )
        return sheet


def _mock(draft: StoryDraft) -> dict:
    looks = [
        "small orange fox with a white-tipped bushy tail, big green eyes, wearing a teal scarf and a tiny brown satchel",
        "round sea-green turtle with a dark green patterned shell, droopy sleepy eyelids, and a red knitted beanie",
        "plump purple owl with oversized round glasses and a yellow bow tie",
    ]
    return {"characters": [{"name": c.name, "visual": looks[i % 3], "personality": c.personality}
                           for i, c in enumerate(draft.characters)]}
