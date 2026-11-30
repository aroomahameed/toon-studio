import re

from ..schemas import Character, CharacterSheet, Line, Scene, ShotList, Storyboard, StoryRequest
from .base import Agent

NO_TEXT = "no text, no letters, no speech bubbles, no watermark"
# a quote opens after start/space/colon and closes before space/punctuation/end, so apostrophes
# inside words ("I’ll", "it's") are not mistaken for quotes
_QUOTED = re.compile(r"(?:(?<=^)|(?<=[\s:(]))[\"“‘'][^\n]*?[\"”’'](?=[\s.,!?;)]|$)")


def strip_quotes(text: str) -> str:
    """Remove quoted dialogue from a video prompt: video models try to PAINT quoted words
    (an earlier render showed garbled 'Oops wet an paws!' text in the frame)."""
    text = _QUOTED.sub("", text)
    text = re.sub(r"\b(mouth|says?|saying|said)\s*:\s*", "", text, flags=re.I)
    text = re.sub(r"\b[A-Z][a-z]+\s*:\s*(?=[A-Z]|$)", "", text)  # dangling "Bunny:" labels
    return re.sub(r"\s{2,}", " ", text).strip()


def talk_prompt(scene: Scene, line: Line, chars: dict[str, Character], style: str, first: bool) -> str:
    """Motion prompt for one dialogue shot: the speaker talks for the whole clip ("mouth flaps"),
    the listener reacts. Built in code so it never contains the words being said."""
    who = {n: f"the {chars[n].species}" for n in scene.characters if n in chars}
    if line.speaker in who:
        listener = who.get(line.to) or next((w for n, w in who.items() if n != line.speaker), "")
        acting = (f"{who[line.speaker]} talks the whole time, mouth opening and closing continuously as if "
                  f"speaking, with a {line.emotion} expression and lively cartoon gestures"
                  f"{f', facing {listener}' if listener else ''}.")
        if listener:
            acting += f" {listener[0].upper() + listener[1:]} listens and reacts with small expressive movements."
        acting += " The action is already over: everyone stays where they are; only faces, mouths and hands move."
    else:  # narrator voice-over: no one talks on screen
        acting = "Nobody is talking; the characters' mouths stay closed."
    action = f" {scene.motion_prompt}" if first and scene.motion_prompt else ""
    cast = ", ".join(who.values())
    return (f"{acting}{action} Only the characters already in the frame{f' ({cast})' if cast else ''}; keep "
            f"their designs, colors and the background unchanged. Slow, smooth, natural motion. {style}, "
            f"high-quality fluid animation, expressive faces, {NO_TEXT}, no subtitles.")


class ArtDirector(Agent):
    """Writes the composition + motion for each shot. The final prompts are then assembled in
    code from the locked character bible and location bible: keeping those descriptions
    deterministic (not re-paraphrased by the LLM) is what keeps scenes consistent."""

    name = "art_director"
    title = "Art Director"
    system_prompt = (
        "You are an art director for an AI-animated cartoon. For each scene write:\n"
        "(a) `composition` (max 40 words): the scene's key frame, showing the ACTION happening: each "
        "character's pose and position while doing it, the props it involves (a net, ropes, a "
        "puddle…), camera angle (low/high/over-the-shoulder/close) and lighting. Vary the framing "
        "from scene to scene. Faces must stay readable because the characters talk. Never a lineup "
        "of characters standing side by side facing the viewer. Keep the bottom fifth of the frame "
        "free of important detail (subtitles go there). Refer to characters as 'the <species> <name>' "
        "(e.g. 'the baby dragon <name>').\n"
        "(b) `motion` (20-35 words): direction for an image-to-video model: ONLY the scene's one "
        "physical action, with strong verbs, calm readable timing (not frantic) and secondary motion "
        "(tail, ears, clothes, hair). Refer to characters by species, because the video model does not know names. "
        "Do NOT describe talking or include any dialogue words. Never add new characters or text."
    )

    async def run(self, board: Storyboard, sheet: CharacterSheet, req: StoryRequest) -> Storyboard:
        await self.say("Composing shots…")
        chars = {c.name: c for c in sheet.characters}
        locs = {l.name: l.description for l in board.locations}
        cast = "\n".join(f"- {c.name}: {c.species}" for c in sheet.characters)
        user = f"Style: {req.style}\nCast:\n{cast}\nScenes:\n" + "\n".join(
            f"{s.index}. [{s.camera}] at {s.location} ({s.setting}): {s.action} "
            f"(on screen: {', '.join(s.characters) or 'nobody'}; lines: "
            f"{' / '.join(f'{l.speaker}: {l.text}' for l in s.lines)})"
            for s in board.scenes
        )
        shots = await self.ask(user, ShotList, mock=lambda: {"shots": [
            {"index": s.index,
             "composition": f"medium wide shot at {s.location}, {s.action.lower()}, expressive faces, soft light",
             "motion": "the fox bounces excitedly, tail swishing, leaves drift down"} for s in board.scenes]})

        by_idx = {sh.index: sh for sh in shots.shots}
        for s in board.scenes:
            sh = by_idx.get(s.index)
            comp = sh.composition if sh else f"{s.setting}, {s.action}"
            place = locs.get(s.location, s.setting)
            cast_desc = "; ".join(f"{n}: {chars[n].visual}" for n in s.characters if n in chars)
            s.image_prompt = (f"{req.style}. {comp}. Location: {place}. "
                              f"Characters — {cast_desc or 'none, scenery only'}. {NO_TEXT}.")
            # scene-level physical action; per-shot talking prompts are added by talk_prompt()
            s.motion_prompt = (f"{strip_quotes(sh.motion if sh and sh.motion else s.action)} "
                               f"Camera: {s.camera.replace('_', ' ')}.")
        await self.say("Shot prompts locked with character + location bibles",
                       data=[s.image_prompt for s in board.scenes])
        return board
