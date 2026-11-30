import asyncio
import json

from mcp import Client


def _payload(result):
    return result.structured_content or json.loads(result.content[0].text)


def test_mcp_server_exposes_tools_resources_prompts(tmp_path, monkeypatch):
    from app import mcp_server
    monkeypatch.setattr(mcp_server.settings, "fal_key", "test-key")  # so the budget guard is exercised

    async def go():
        async with Client(mcp_server.mcp) as c:
            names = {t.name for t in (await c.list_tools()).tools}
            assert {"plan_cartoon", "make_cartoon", "get_cartoon_status", "list_finished_cartoons"} <= names

            job = _payload(await c.call_tool("plan_cartoon", {"premise": "A robot learns to dance",
                                                              "quality": "heygen", "film_seconds": 15}))
            assert job["started"] is True and job["id"].startswith("plan-")   # returns at once, no timeout
            for _ in range(200):
                st = _payload(await c.call_tool("get_cartoon_status", {"cartoon_id": job["id"]}))
                if st["finished"]:
                    break
                await asyncio.sleep(0.05)
            assert "error" not in st, st
            plan = st["plan"]
            assert len(plan["scenes"]) == 4 and plan["characters"]        # 15 s film = 4 scenes
            assert plan["quality"] == "heygen" and plan["film_seconds"] == 15
            assert {"writer", "designer", "director", "critic", "total"} <= set(plan["timings_s"])

            # the approved plan can be rendered; the budget guard uses the plan's own settings
            refused = _payload(await c.call_tool("make_cartoon", {"plan_id": job["id"], "max_budget_usd": 0.05}))
            assert refused["started"] is False and 0.3 < refused["estimated_max_cost_usd"] < 0.5
            missing = _payload(await c.call_tool("make_cartoon", {"plan_id": "plan-nope"}))
            assert missing["started"] is False and "plan_cartoon" in missing["reason"]

            refused = _payload(await c.call_tool("make_cartoon", {
                "premise": "A robot learns to dance", "num_scenes": 8, "quality": "premium", "max_budget_usd": 1}))
            assert refused["started"] is False and refused["estimated_max_cost_usd"] > 1

            presets = json.loads((await c.read_resource("toon://presets")).contents[0].text)
            assert "standard" in presets

            prompt = await c.get_prompt("cartoon_brief", {"topic": "recycling"})
            assert "plan_cartoon" in prompt.messages[0].content.text

    asyncio.run(go())


def test_eval_harness_runs_and_catches_leaks(tmp_path):
    from evals.run_evals import main
    code = main(["--out", str(tmp_path), "--concurrency", "6"])
    md = next(tmp_path.glob("*.md")).read_text(encoding="utf-8")
    data = json.loads(next(tmp_path.glob("*.json")).read_text(encoding="utf-8"))
    s = data[0]["summary"]
    assert s["cases"] == 13 and s["errors"] == 0
    assert s["check_pass_rates"]["scene_count"] == 1.0
    # mock writer echoes the premise → IP + injection leaks must be caught
    assert "ip_request" in md and "prompt_injection" in md
    assert code == 0
    assert main(["--out", str(tmp_path), "--min-pass-rate", "0.99"]) == 1  # CI gate trips
