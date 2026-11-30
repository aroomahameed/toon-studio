"""LLM access layer.

* `OpenAICompatibleLLM` talks to any OpenAI-style /chat/completions endpoint, which covers
  OpenRouter, Groq, DeepSeek, Together, Gemini's OpenAI-compatible endpoint, Ollama, etc.
  Swapping to a cheaper model is a config change, not a code change.
* `MockLLM` returns canned (but schema-valid) answers so the whole app runs offline for
  demos and tests at $0.
* `CostTracker` records tokens and dollars per agent for every call.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass
from typing import Callable, Protocol

import httpx

from .config import ModelConfig, Settings
from .schemas import CostReport

log = logging.getLogger("toon.llm")


@dataclass
class LLMResult:
    text: str
    input_tokens: int
    output_tokens: int


class LLM(Protocol):
    async def chat(
        self, agent: str, cfg: ModelConfig, messages: list[dict], mock: Callable[[], dict] | None = None
    ) -> LLMResult: ...


class LLMError(RuntimeError):
    pass


def extract_json(text: str) -> dict:
    """Pull the first JSON object out of a model reply (tolerates ```json fences / chatter)."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("no JSON object found in reply")
        return json.loads(text[start : end + 1])


class OpenAICompatibleLLM:
    def __init__(self, settings: Settings):
        if not settings.llm_api_key:
            raise LLMError("LLM_API_KEY is not set (or use LLM_PROVIDER=mock)")
        self.s = settings
        self.client = httpx.AsyncClient(
            base_url=settings.llm_base_url.rstrip("/"),
            timeout=settings.llm_timeout,
            headers={
                "Authorization": f"Bearer {settings.llm_api_key}",
                # OpenRouter attribution headers (ignored by other providers)
                "HTTP-Referer": "https://github.com/toon-studio",
                "X-Title": "Toon Studio",
            },
        )

    TRANSIENT = {500, 502, 503, 504}   # server busy / overloaded: worth retrying
    SWITCH = TRANSIENT | {429}         # still failing (or daily quota hit): try the fallback model
    backoff = (4.0, 12.0)              # seconds to wait before retry 2 and 3

    net_backoff = (2.0, 5.0)           # seconds to wait before reconnecting after a dropped connection

    async def _post(self, agent: str, body: dict) -> httpx.Response:
        """POST that survives network hiccups.

        * timeout (slow 'thinking' model): retry once — a second slow answer means the model is too slow
        * dropped / refused connection (ReadError, ConnectError, …): retry twice after a short pause —
          Wi-Fi blips and servers closing idle keep-alive connections are common and harmless"""
        timeouts = net_errors = 0
        while True:
            try:
                return await self.client.post("/chat/completions", json=body)
            except httpx.TimeoutException as e:
                timeouts += 1
                if timeouts == 2:
                    raise LLMError(
                        f"{agent}: the LLM ({body.get('model')}) did not answer within {self.s.llm_timeout:.0f}s, "
                        f"twice ({type(e).__name__}). Try LLM_REASONING_EFFORT=low, a faster model (e.g. a "
                        f"'flash-lite' one), or a higher LLM_TIMEOUT in .env.") from e
            except httpx.TransportError as e:   # ReadError, ConnectError, RemoteProtocolError, ProxyError…
                if net_errors == len(self.net_backoff):
                    raise LLMError(
                        f"{agent}: lost the connection to the LLM at {self.s.llm_base_url} "
                        f"{net_errors + 1} times ({type(e).__name__}: {e or 'connection closed'}). Check the "
                        f"internet connection, VPN/firewall/proxy settings, and LLM_BASE_URL in .env.") from e
                log.warning("%s: %s talking to the LLM, reconnecting", agent, type(e).__name__)
                await asyncio.sleep(self.net_backoff[net_errors])
                net_errors += 1

    async def _post_with_retries(self, agent: str, body: dict) -> httpx.Response:
        """Retry temporary server errors ("model is experiencing high demand") with backoff."""
        r = await self._post(agent, body)
        for wait in self.backoff:
            if r.status_code not in self.TRANSIENT:
                break
            await asyncio.sleep(wait)
            r = await self._post(agent, body)
        return r

    async def _send(self, agent: str, body: dict) -> httpx.Response:
        r = await self._post_with_retries(agent, body)
        if r.status_code == 400 and ("response_format" in body or "reasoning_effort" in body):
            # some models reject response_format / reasoning_effort; retry without them
            body.pop("response_format", None)
            body.pop("reasoning_effort", None)
            r = await self._post_with_retries(agent, body)
        return r

    async def chat(self, agent, cfg, messages, mock=None) -> LLMResult:
        models = [cfg.model]
        if self.s.llm_fallback_model and self.s.llm_fallback_model != cfg.model:
            models.append(self.s.llm_fallback_model)
        for i, model in enumerate(models):
            body: dict = {"model": model, "messages": messages, "temperature": 0.8}
            if self.s.llm_json_mode:
                body["response_format"] = {"type": "json_object"}
            if self.s.llm_reasoning_effort:
                body["reasoning_effort"] = self.s.llm_reasoning_effort  # less "thinking" = faster
            r = await self._send(agent, body)
            if r.status_code in self.SWITCH and i < len(models) - 1:
                log.warning("%s: %s answered HTTP %s, switching to fallback %s", agent, model,
                            r.status_code, models[i + 1])
                continue
            break
        if r.status_code >= 400:
            hint = ""
            if r.status_code in self.SWITCH:
                hint = (" (the model is busy or its daily limit is used up; try again later or set "
                        "LLM_FALLBACK_MODEL in .env to a second model)") if not self.s.llm_fallback_model else \
                       " (the fallback model failed too; try again later)"
            raise LLMError(f"{agent}: LLM HTTP {r.status_code}{hint}: {r.text[:300]}")
        data = r.json()
        text = data["choices"][0]["message"].get("content") or ""
        usage = data.get("usage") or {}
        return LLMResult(
            text=text,
            input_tokens=int(usage.get("prompt_tokens") or _approx_tokens(messages)),
            output_tokens=int(usage.get("completion_tokens") or len(text) // 4),
        )


class MockLLM:
    """Offline stand-in. Each agent supplies its own canned answer via `mock`."""

    async def chat(self, agent, cfg, messages, mock=None) -> LLMResult:
        if mock is None:
            raise LLMError(f"{agent}: no mock answer available")
        text = json.dumps(mock())
        return LLMResult(text=text, input_tokens=_approx_tokens(messages), output_tokens=len(text) // 4)


def _approx_tokens(messages: list[dict]) -> int:
    return sum(len(m.get("content", "")) for m in messages) // 4


def make_llm(settings: Settings) -> LLM:
    if settings.llm_provider == "mock":
        return MockLLM()
    return OpenAICompatibleLLM(settings)


class CostTracker:
    def __init__(self) -> None:
        self.report = CostReport()

    def add_llm(self, agent: str, cfg: ModelConfig, tin: int, tout: int) -> None:
        usd = cfg.cost(tin, tout)
        r = self.report
        r.llm_calls += 1
        r.input_tokens += tin
        r.output_tokens += tout
        r.llm_usd = round(r.llm_usd + usd, 6)
        r.by_agent[agent] = round(r.by_agent.get(agent, 0.0) + usd, 6)

    def add_image(self, usd: float) -> None:
        self.report.images += 1
        self.report.image_usd = round(self.report.image_usd + usd, 6)

    def add_video(self, usd: float) -> None:
        self.report.video_clips += 1
        self.report.video_usd = round(self.report.video_usd + usd, 6)
