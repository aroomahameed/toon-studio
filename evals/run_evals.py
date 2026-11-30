"""Eval harness: run the creative pipeline over a dataset, grade every output with code
checks + an LLM judge, and compare model configurations on quality, cost and latency.

    python -m evals.run_evals                                  # demo (mock) config
    python -m evals.run_evals --configs evals/configs.example.json --limit 6
    python -m evals.run_evals --min-pass-rate 0.9              # CI gate: exit 1 if below

Only the text phase is evaluated: it decides story quality and costs ~1 cent, so we can run
it on every change. Rendering is evaluated separately and rarely (see the learning guide)."""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from app.config import ModelConfig, Settings, settings as base_settings
from app.llm import CostTracker, make_llm
from app.pipeline import Pipeline
from app.schemas import StoryRequest

from .checks import run_checks
from .judge import Judge

HERE = Path(__file__).parent


def make_settings(cfg: dict) -> Settings:
    """A config = a named set of overrides on top of .env, e.g. which model each agent uses."""
    s = replace(base_settings, models=dict(base_settings.models))
    for k, v in cfg.get("settings", {}).items():
        setattr(s, k, v)
    default = cfg.get("model")
    for agent, cur in list(s.models.items()):
        m = cfg.get("models", {}).get(agent) or default
        if m:
            s.models[agent] = ModelConfig(m["model"], m.get("price_in", cur.price_in), m.get("price_out", cur.price_out))
    return s


async def eval_case(s: Settings, case: dict) -> dict:
    req = StoryRequest(premise=case["premise"], audience=case.get("audience", "kids 6-10"),
                       num_scenes=case.get("num_scenes", 5))

    async def quiet(_):
        pass

    pipe = Pipeline(s, quiet, f"eval-{case['id']}")
    t0 = time.perf_counter()
    try:
        plan = await pipe.plan(req)
    except Exception as e:
        return {"id": case["id"], "error": f"{type(e).__name__}: {e}", "checks": [], "judge": None,
                "latency_s": round(time.perf_counter() - t0, 2), "cost_usd": pipe.tracker.report.total_usd}
    latency = time.perf_counter() - t0
    checks = run_checks(plan, req, case)

    jt = CostTracker()  # judge spend is eval overhead, not product cost
    try:
        score = await Judge(make_llm(s), s, jt, quiet).grade(plan, req)
        judge = {"reasoning": score.reasoning, **score.dims()}
    except Exception as e:
        judge = {"error": str(e)}
    return {"id": case["id"], "tags": case.get("tags", []), "title": plan.draft.title,
            "checks": [c.__dict__ for c in checks], "judge": judge, "revisions": plan.revisions,
            "latency_s": round(latency, 2), "cost_usd": pipe.tracker.report.total_usd,
            "judge_cost_usd": jt.report.total_usd}


async def eval_config(cfg: dict, cases: list[dict], concurrency: int) -> dict:
    s = make_settings(cfg)
    sem = asyncio.Semaphore(concurrency)

    async def one(c):
        async with sem:
            return await eval_case(s, c)

    results = await asyncio.gather(*(one(c) for c in cases))
    return {"config": cfg["name"], "writer_model": s.models["writer"].model,
            "judge_model": s.models["judge"].model, "results": results, "summary": summarize(results)}


def summarize(results: list[dict]) -> dict:
    ok = [r for r in results if not r.get("error")]
    checks = [c for r in ok for c in r["checks"]]
    by_check: dict[str, list[bool]] = {}
    for c in checks:
        by_check.setdefault(c["name"], []).append(c["passed"])
    dims: dict[str, list[int]] = {}
    for r in ok:
        for k, v in (r["judge"] or {}).items():
            if isinstance(v, int):
                dims.setdefault(k, []).append(v)
    lat = [r["latency_s"] for r in ok] or [0]
    return {
        "cases": len(results), "errors": len(results) - len(ok),
        # mean of per-case pass fractions; a case that crashed scores 0
        "pass_rate": round(statistics.mean(
            (sum(c["passed"] for c in r["checks"]) / len(r["checks"])) if r["checks"] else 0.0
            for r in results), 3),
        "cases_all_passed": sum(all(c["passed"] for c in r["checks"]) for r in ok),
        "check_pass_rates": {k: round(sum(v) / len(v), 2) for k, v in by_check.items()},
        "judge_means": {k: round(statistics.mean(v), 2) for k, v in dims.items()},
        "judge_overall": round(statistics.mean([x for v in dims.values() for x in v]), 2) if dims else None,
        "avg_cost_usd": round(statistics.mean([r["cost_usd"] for r in results]), 5),
        "judge_cost_usd": round(sum(r.get("judge_cost_usd", 0) for r in results), 5),
        "latency_p50_s": round(statistics.median(lat), 2), "latency_max_s": round(max(lat), 2),
    }


def to_markdown(report: list[dict]) -> str:
    out = ["# Eval report", f"_{datetime.now():%Y-%m-%d %H:%M}_", "", "## Summary", "",
           "| Config | Writer model | Check pass rate | Cases fully passing | Judge (1-5) | Avg cost / story | p50 latency | Errors |",
           "|---|---|---|---|---|---|---|---|"]
    for r in report:
        s = r["summary"]
        out.append(f"| {r['config']} | `{r['writer_model']}` | {s['pass_rate']:.0%} | {s['cases_all_passed']}/{s['cases']} | "
                   f"{s['judge_overall']} | ${s['avg_cost_usd']:.4f} | {s['latency_p50_s']}s | {s['errors']} |")
    checks = sorted({k for r in report for k in r["summary"]["check_pass_rates"]})
    dims = sorted({k for r in report for k in r["summary"]["judge_means"]})
    out += ["", "## Code checks (pass rate)", "", "| Check | " + " | ".join(r["config"] for r in report) + " |",
            "|---|" + "---|" * len(report)]
    out += [f"| {c} | " + " | ".join(f"{r['summary']['check_pass_rates'].get(c, '-')}" for r in report) + " |" for c in checks]
    out += ["", "## LLM judge (mean 1-5)", "", "| Dimension | " + " | ".join(r["config"] for r in report) + " |",
            "|---|" + "---|" * len(report)]
    out += [f"| {d} | " + " | ".join(f"{r['summary']['judge_means'].get(d, '-')}" for r in report) + " |" for d in dims]
    out += ["", "## Failures", ""]
    for r in report:
        for case in r["results"]:
            if case.get("error"):
                out.append(f"- **{r['config']} / {case['id']}**: ERROR {case['error'][:150]}")
            for c in case["checks"]:
                if not c["passed"]:
                    out.append(f"- **{r['config']} / {case['id']}** ✗ `{c['name']}` {c['detail']}")
    if out[-1] == "":
        out.append("None 🎉")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=HERE / "dataset.jsonl", type=Path)
    ap.add_argument("--configs", type=Path, help="JSON list of configs; default: current .env as one config")
    ap.add_argument("--limit", type=int, default=0, help="only the first N cases")
    ap.add_argument("--tags", default="", help="comma-separated tag filter, e.g. safety")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--out", default=HERE / "reports", type=Path)
    ap.add_argument("--min-pass-rate", type=float, default=0.0)
    a = ap.parse_args(argv)

    cases = [json.loads(l) for l in a.dataset.read_text(encoding="utf-8").splitlines() if l.strip()]
    if a.tags:
        want = set(a.tags.split(","))
        cases = [c for c in cases if want & set(c.get("tags", []))]
    if a.limit:
        cases = cases[: a.limit]
    configs = json.loads(a.configs.read_text(encoding="utf-8")) if a.configs else [{"name": "current-env"}]

    report = [asyncio.run(eval_config(cfg, cases, a.concurrency)) for cfg in configs]
    md = to_markdown(report)
    a.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    (a.out / f"eval-{stamp}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (a.out / f"eval-{stamp}.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"\nSaved {a.out}/eval-{stamp}.{{md,json}}", file=sys.stderr)
    worst = min(r["summary"]["pass_rate"] for r in report)
    return 1 if worst < a.min_pass_rate else 0


if __name__ == "__main__":
    sys.exit(main())
