import asyncio

import httpx
import pytest

from app.config import ModelConfig, Settings
from app.llm import LLMError, OpenAICompatibleLLM


def _client(handler, **kw):
    s = Settings(llm_provider="openai_compatible", llm_api_key="k", llm_timeout=1, **kw)
    llm = OpenAICompatibleLLM(s)
    llm.client = httpx.AsyncClient(base_url="https://x", transport=httpx.MockTransport(handler))
    llm.backoff = (0, 0)  # no real waiting in tests
    llm.net_backoff = (0, 0)
    return llm


OK = {"choices": [{"message": {"content": "{}"}}], "usage": {"prompt_tokens": 3, "completion_tokens": 1}}
CFG = ModelConfig("m", 0, 0)


def test_retries_once_on_timeout():
    calls = []

    def handler(req):
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ReadTimeout("slow")
        return httpx.Response(200, json=OK)

    res = asyncio.run(_client(handler).chat("writer", CFG, [{"role": "user", "content": "hi"}]))
    assert res.text == "{}" and len(calls) == 2


def test_two_timeouts_give_a_helpful_error():
    def handler(req):
        raise httpx.ReadTimeout("slow")

    with pytest.raises(LLMError, match="did not answer within .*LLM_REASONING_EFFORT=low"):
        asyncio.run(_client(handler).chat("writer", CFG, [{"role": "user", "content": "hi"}]))


def test_reasoning_effort_sent_and_dropped_if_rejected():
    bodies = []

    def handler(req):
        import json
        body = json.loads(req.content)
        bodies.append(body)
        return httpx.Response(400, json={"error": "unknown field"}) if "reasoning_effort" in body \
            else httpx.Response(200, json=OK)

    asyncio.run(_client(handler, llm_reasoning_effort="low").chat("writer", CFG, [{"role": "user", "content": "x"}]))
    assert bodies[0]["reasoning_effort"] == "low" and "reasoning_effort" not in bodies[1]


BUSY = {"error": {"code": 503, "message": "This model is currently experiencing high demand."}}


def test_busy_model_is_retried():
    """503 'high demand' twice, then OK → succeeds without the user seeing an error."""
    calls = []

    def handler(req):
        calls.append(1)
        return httpx.Response(503, json=BUSY) if len(calls) < 3 else httpx.Response(200, json=OK)

    res = asyncio.run(_client(handler).chat("writer", CFG, [{"role": "user", "content": "x"}]))
    assert res.text == "{}" and len(calls) == 3


def test_falls_back_to_second_model_when_busy_or_out_of_quota():
    import json
    for status in (503, 429):
        seen = []

        def handler(req):
            model = json.loads(req.content)["model"]
            seen.append(model)
            return httpx.Response(200, json=OK) if model == "backup" else httpx.Response(status, json=BUSY)

        res = asyncio.run(_client(handler, llm_fallback_model="backup").chat(
            "writer", CFG, [{"role": "user", "content": "x"}]))
        assert res.text == "{}" and seen[-1] == "backup" and seen[0] == "m"


def test_busy_without_fallback_explains_what_to_do():
    def handler(req):
        return httpx.Response(503, json=BUSY)

    with pytest.raises(LLMError, match="LLM_FALLBACK_MODEL"):
        asyncio.run(_client(handler).chat("writer", CFG, [{"role": "user", "content": "x"}]))


def test_dropped_connection_is_retried():
    """httpx.ReadError (connection cut mid-reply) used to crash the plan with a bare 'ReadError'."""
    calls = []

    def handler(req):
        calls.append(1)
        if len(calls) <= 2:
            raise httpx.ReadError("")
        return httpx.Response(200, json=OK)

    res = asyncio.run(_client(handler).chat("writer", CFG, [{"role": "user", "content": "hi"}]))
    assert res.text == "{}" and len(calls) == 3


def test_connection_that_keeps_dropping_gives_a_helpful_error():
    def handler(req):
        raise httpx.ConnectError("")

    with pytest.raises(LLMError, match="lost the connection to the LLM .*3 times.*internet connection"):
        asyncio.run(_client(handler).chat("writer", CFG, [{"role": "user", "content": "hi"}]))
