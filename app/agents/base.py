from __future__ import annotations

import json
from typing import Awaitable, Callable, TypeVar

from pydantic import BaseModel, ValidationError

from ..config import Settings
from ..llm import LLM, CostTracker, LLMError, extract_json

T = TypeVar("T", bound=BaseModel)
Emit = Callable[[dict], Awaitable[None]]


class AgentError(RuntimeError):
    pass


class Agent:
    """A role with a system prompt, a model route, and a typed output.

    `ask()` validates the reply against a Pydantic schema; if the model returns broken JSON
    or misses fields, the validation error is fed back so the model can self-repair.
    """

    name: str = "agent"
    title: str = "Agent"
    system_prompt: str = ""
    max_attempts: int = 3

    def __init__(self, llm: LLM, settings: Settings, tracker: CostTracker, emit: Emit):
        self.llm, self.s, self.tracker, self.emit = llm, settings, tracker, emit
        self.cfg = settings.models[self.name]

    async def say(self, message: str, **extra) -> None:
        await self.emit({"type": "agent", "agent": self.name, "title": self.title, "message": message, **extra})

    async def ask(self, user: str, schema: type[T], mock: Callable[[], dict] | None = None) -> T:
        sys = (
            f"{self.system_prompt}\n\nRespond with ONLY one JSON object matching this JSON schema:\n"
            f"{json.dumps(schema.model_json_schema())}"
        )
        messages = [{"role": "system", "content": sys}, {"role": "user", "content": user}]
        last_err: Exception | None = None
        for _ in range(self.max_attempts):
            try:
                res = await self.llm.chat(self.name, self.cfg, messages, mock=mock)
            except LLMError as e:
                raise AgentError(str(e)) from e
            self.tracker.add_llm(self.name, self.cfg, res.input_tokens, res.output_tokens)
            try:
                return schema.model_validate(extract_json(res.text))
            except (ValueError, ValidationError) as e:
                last_err = e
                await self.say("Output didn't match the schema, asking for a fix…", level="warn")
                messages += [
                    {"role": "assistant", "content": res.text[:4000]},
                    {"role": "user", "content": f"That was invalid: {str(e)[:800]}\nReturn ONLY corrected JSON."},
                ]
        raise AgentError(f"{self.title} failed after {self.max_attempts} attempts: {last_err}")
