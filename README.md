# 🎬 Toon Studio: AI agents that turn one sentence into a cartoon video

Type an idea like *"five little monkeys jumping on the bed"*. A team of five LLM agents writes
the story, designs and voice-casts the characters, storyboards the scenes, critiques its own work
and directs the art. Then **one AI video generation with native audio** (HeyGen Video or Wan 2.6
on fal.ai) turns the approved storyboard into an animated film where the characters **speak
their lines with lip-sync**.

A 15-second voiced cartoon costs **≈ $0.35** (20 s ≈ $0.45) on the default preset.

Works from the web UI **or from Claude through MCP**: Claude plans the cartoon, you give
feedback in plain words, and nothing is rendered (or paid for) until you approve.

🎥 **Demo video:** [watch it on LinkedIn](https://www.linkedin.com/feed/update/urn:li:ugcPost:7533515121189339136/)

![Toon Studio UI](docs/screenshot.png)

> 📚 **Learning project:** this repo doubles as a hands-on course in **agents, MCP and evals**.
> Start with [docs/LEARNING_GUIDE.md](docs/LEARNING_GUIDE.md).

## Highlights

- **Multi-agent orchestration with a feedback loop.** A Critic agent reviews the storyboard
  and sends it back to the Director for revision *before* any money is spent on images or video.
- **Typed agent contracts.** Every LLM response is validated against a Pydantic schema. If the
  JSON is invalid, the validation error goes back to the model so it can fix its own output.
- **Consistent characters.** The Character Designer writes a fixed "character bible". Code
  (not the LLM) adds it word for word to every image prompt, so characters look the same in
  every scene.
- **Cost-aware model routing.** Each agent can use a different model, so only the creative
  writer gets a stronger one. A live **cost meter** tracks the tokens and dollars of every call.
- **Provider-agnostic.** Works with any OpenAI-compatible API (OpenRouter, Groq, DeepSeek,
  Gemini, or **Ollama for $0 local**). Images and video come from fal.ai. Voices come from free Edge neural TTS.
- **Real AI animation with consistent characters.** Each scene starts from a FLUX keyframe
  that carries the locked character design, and an image-to-video model animates it. When dialogue
  runs longer than one ~5 s clip, clips are **chained**: the last frame of one clip becomes the first frame of the next, so the motion continues.
- **Native-audio film modes.** One generation makes the whole 10/15/20 s film with voices,
  lip-sync and sound (HeyGen Video $0.02/s by default; Wan 2.6 Flash for the best lip-sync).
  Classic shot-by-shot modes (LTX, Wan 2.2, Kling + neural TTS) are still available.
- **Quality gate.** If the Critic still rejects the plan, the job stops before any image or video
  money is spent.
- **Graceful degradation.** If a keyframe, animation or TTS call fails, that scene falls back
  (placeholder art, camera motion or silence) instead of the whole render failing.
- **Live UI over Server-Sent Events.** You can watch each agent work, the storyboard fill in and the cost grow.
- **MCP server with human-in-the-loop.** Claude Desktop, Claude Code or any MCP client can plan a
  cartoon (`plan_cartoon`), show you the storyboard, and render **exactly the approved plan**
  (`make_cartoon(plan_id=…)`). Long work runs as background jobs polled with `get_cartoon_status`,
  so tool calls never time out. A server-side budget guard refuses jobs over `max_budget_usd`.
- **Observability.** Every plan reports how many seconds each agent took, and every render reports
  its cost per agent, per picture and per second of video.
- **Resilient LLM client.** Retries on timeouts, overloaded models (503) and dropped connections,
  with an optional fallback model.
- **Eval harness.** A 13-case dataset (copyright, prompt injection, age fit, multilingual, plus regressions from real failures),
  10 code-based checks plus a rubric-based LLM judge, and model-config comparison on quality × cost ×
  latency. It gates CI.
- **Runs with zero API keys** in demo mode, which is handy for reviewers, CI and tests.

## Architecture

```mermaid
flowchart LR
    U[User idea] --> W[✍️ Writer]
    W --> D[🎨 Character Designer<br/>visual bible + voice casting]
    D --> DR[🎬 Director<br/>scenes, camera, dialogue]
    DR --> C{🧐 Critic<br/>score ≥ 7?}
    C -- revise --> DR
    C -- approved --> A[🖌️ Art Director<br/>composition + motion]
    A --> R

    subgraph R[Render engine · parallel per scene]
      K[FLUX keyframe<br/>+ character bible] --> M[AI image-to-video<br/>Wan / LTX / Kling<br/>chained clips]
      V[Neural TTS per line] --> S[Subtitles synced to audio]
      M --> X[Scene clip]
      S --> X
    end
    R --> F[ffmpeg concat → cartoon.mp4]
```

| Agent | Output (schema) | Why it exists |
|---|---|---|
| Writer | `StoryDraft`: title, beats, cast, moral | Story structure |
| Character Designer | `CharacterSheet`: locked visuals + voice | Consistency across scenes |
| Director | `Storyboard`: setting, action, camera move, lines | Turns prose into shots |
| Critic | `Critique`: score, issues, revision notes | Cheap quality gate before rendering |
| Art Director | `ShotList`: composition + motion prompts | Prompt engineering per shot |

## Cost per cartoon

Measured on real runs (Nov 2026): **15 s film $0.35, 20 s film $0.45** with the default preset.

| Preset | Video model (fal.ai) | Price | Cartoon* |
|---|---|---|---|
| **Film · HeyGen** (default) | HeyGen Video 768p: one 10/15/20 s film with voices | $0.02 / s | **≈ $0.25 / $0.35 / $0.45** |
| Film · Wan | Wan 2.6 Flash 720p: one 10/15 s film, best lip-sync | $0.05 / s | ≈ $0.56 / $0.81 |
| Film · LTX | LTX-2.3 Fast 1080p: 10/15/20 s | $0.06 / s | ≈ $0.66 / $0.90 / $1.26 |
| Budget | LTX Video | $0.02 | ≈ $0.41–0.53 |
| Standard | Wan 2.2 Turbo 480p | $0.05 | ≈ $0.71–1.01 |
| HD | Wan 2.2 Turbo 720p | $0.10 | ≈ $1.21–1.81 |
| Premium | Kling 2.5 Turbo Pro | $0.35 / 5 s | ≈ $3.71–5.81 |
| Preview | none (camera moves on stills) | free | ≈ $0.22 with fal pictures, $0 with placeholders |

\*Film totals include character model sheets and one opening picture. Classic-mode totals (5 scenes,
one talking shot per line) include character model sheets (FLUX.1 [schnell], ~$0.003 each), 5 reference-based scene
pictures (FLUX.1 Kontext [pro] multi, $0.04 each) and about 8 LLM calls on a cheap model (< $0.01).
With `IMAGE_CONSISTENCY=text` the pictures cost ~$0.003 each instead (≈ $0.18 cheaper), but characters
and places drift between scenes. Voices use free Edge neural TTS.
If the Critic still rejects the storyboard after 2 revisions, nothing is rendered and no picture or video money is
spent (`QUALITY_GATE=block`). Prices were checked on fal.ai in November 2026 and change often.

**Render time:** AI clips take roughly 30 s to a few minutes each on fal's queue, and up to
3 scenes render in parallel (`MAX_CONCURRENCY`).

## Quick start

Requires Python 3.10+ and **ffmpeg** on your PATH.

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload        # demo mode, no keys needed
# open http://localhost:8000
```

Real models:

```bash
cp .env.example .env    # add an LLM key (OpenRouter/Groq/Ollama) + a fal.ai key for animation
uvicorn app.main:app --reload
```

Docker:

```bash
docker build -t toon-studio . && docker run -p 8000:8000 --env-file .env toon-studio
```

Without `FAL_KEY` the app renders a free **preview** (camera moves on still frames), which is useful for
checking the story before you spend money on animation.

Tests (they run the whole pipeline offline, with the fal API faked, and check the MP4):

```bash
pytest -q
```

## MCP server

```bash
python -m app.mcp_server                                     # stdio server
npx @modelcontextprotocol/inspector python -m app.mcp_server # visual debugger
```

| Primitive | Name | |
|---|---|---|
| Tool | `plan_cartoon` | Starts a planning job (story + storyboard, ~1 cent, no video); returns an id |
| Tool | `make_cartoon` | Renders an approved plan (`plan_id`) or a new premise; refuses jobs above `max_budget_usd` |
| Tool | `get_cartoon_status` | Poll a plan or render job: stage, cost, the storyboard or the final video path |
| Tool | `list_finished_cartoons` | Gallery |
| Resource | `cartoon://{id}`, `toon://presets` | Full record / quality presets |
| Prompt | `cartoon_brief` | Brainstorm → plan → wait for approval |

**Flow:** `plan_cartoon` → poll `get_cartoon_status` → show the storyboard → user gives feedback
(plan again) or approves → `make_cartoon(plan_id=…)` → poll until the video is ready.

Claude Desktop config (Windows example; use your own paths):

```json
{
  "mcpServers": {
    "toon-studio": {
      "command": "D:\\path\\to\\toon-studio\\.venv\\Scripts\\python.exe",
      "args": ["-m", "app.mcp_server"],
      "env": { "PYTHONPATH": "D:\\path\\to\\toon-studio" }
    }
  }
}
```

More in the [learning guide](docs/LEARNING_GUIDE.md#24-try-it).

## Evals

```bash
python -m evals.run_evals                                   # mock models, offline
python -m evals.run_evals --configs evals/configs.json      # compare real model configs
python -m evals.run_evals --tags safety --min-pass-rate 0.9 # slice + CI gate
```

Reports are written to `evals/reports/` as Markdown and JSON. Put your real comparison table here:

| Config | Check pass rate | Judge (1-5) | $ / story | p50 latency |
|---|---|---|---|---|
| _run the evals and paste results_ | | | | |

## API

| Method | Path | |
|---|---|---|
| `POST` | `/api/cartoons` | `{premise, style, audience, num_scenes}` → `{id}` |
| `GET` | `/api/cartoons/{id}/events` | SSE stream of `stage`, `agent`, `scene`, `cost`, `done`, `error` events |
| `GET` | `/api/cartoons/{id}` | Full result: story, cast, scenes, prompts, cost, video URL |
| `GET` | `/api/cartoons` | Gallery |
| `GET` | `/api/config` | Active providers / models |

## Project layout

```
app/
  agents/        base.py (schema-validated, self-repairing ask) + one file per agent
  render/        fal.py (queue client) · video.py (presets, chaining) · images.py · audio.py · overlays.py
  pipeline.py    orchestrator: plan() (text agents) → run() (parallel render → concat)
  jobs.py        background jobs shared by web API + MCP
  mcp_server.py  MCP tools / resources / prompts
  llm.py         OpenAI-compatible client, mock client, cost tracker
  schemas.py     Pydantic contracts between agents
  main.py        FastAPI + SSE + static UI
web/             vanilla HTML/CSS/JS front-end (no build step)
evals/           dataset.jsonl · checks.py · judge.py · run_evals.py · configs.example.json
docs/            LEARNING_GUIDE.md
tests/           pipeline, AI-animation (faked fal), MCP client, eval harness
.github/         CI: tests + eval gate
```

## Ideas to extend

- 1-minute films: plan the whole story, render it in 3 × 20 s parts and join them
- Vertical 9:16 export for Shorts/Reels
- A Sound Designer agent for sound effects and music cues
- Job queue (Redis/RQ) + S3 storage for multi-user deployment
- Tracing (LangSmith / OpenTelemetry) to compare agents and models
