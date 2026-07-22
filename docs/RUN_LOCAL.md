# Running it locally, step by step

Everything below is Windows-friendly (PowerShell or Git Bash). On Mac/Linux the
only difference is `.venv/bin/python` instead of `.venv/Scripts/python.exe`.

## What you need before starting

- Python 3.12 or newer (`python --version`)
- A LiveKit Cloud project — free at <https://cloud.livekit.io>. From its
  settings page you need the URL and an API key/secret pair.
- API keys for Deepgram, OpenAI and Cartesia.

## 1. Install

From the project root:

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install -U pip
.venv/Scripts/python.exe -m pip install -e ".[api,dev]"
```

(`[api]` pulls in FastAPI/uvicorn for the mock reservation API, `[dev]` adds
pytest and ruff. If `make` is available, `make install` does the same thing.)

## 2. Configure

```bash
cp .env.example .env
```

Open `.env` and fill in:

```
LIVEKIT_URL=wss://<your-project>.livekit.cloud
LIVEKIT_API_KEY=...
LIVEKIT_API_SECRET=...
DEEPGRAM_API_KEY=...
OPENAI_API_KEY=...
CARTESIA_API_KEY=...
RESERVATION_API_URL=http://localhost:8000
```

Leave the model settings alone unless you want to experiment — the defaults are
the tested configuration. `.env` is gitignored; never commit it.

## 3. Start the mock reservation API

Terminal 1:

```bash
.venv/Scripts/python.exe -m uvicorn app:app --host 0.0.0.0 --port 8000
```

Check it's up: <http://localhost:8000/docs> shows the Swagger UI.
`GET /health` should return `{"status":"ok"}`.

## 4. Talk to the agent

Two ways.

### 4a. Terminal only (quickest sanity check)

Terminal 2:

```bash
.venv/Scripts/python.exe main.py console
```

This runs the agent with your microphone and speakers directly — no browser, no
room. Say "I'd like a table for four on Friday the fourteenth at six PM" and go
from there. Ctrl+C to stop.

### 4b. Browser (what the demo video uses)

Terminal 2:

```bash
.venv/Scripts/python.exe main.py dev
```

Wait for the log line `registered worker` — that means it's connected to your
LiveKit project and waiting for rooms.

Then open <https://agents-playground.livekit.io>, sign in with the same LiveKit
Cloud account, pick your project, and hit **Connect**. The agent joins the room
and greets you.

If the agent doesn't join: make sure `AGENT_NAME` is **not** set in `.env`.
Setting it switches LiveKit to explicit dispatch and the playground's rooms
won't reach the agent.

## 5. Run the standard test scenarios

With the API from step 3 still running:

```bash
.venv/Scripts/python.exe evals/run_evals.py          # all seven
.venv/Scripts/python.exe evals/run_evals.py T3 T6    # a subset
```

The full run takes a few minutes (it drives the real LLM through every scripted
turn) and rewrites `EVALUATION_TEMPLATE.md` plus `evals/results/results.json`.
Expected output ends with `7/7 scenarios passed`.

## 6. Where to look while it runs

- **Agent terminal** — every tool call logs as `tool_call <name> -> <outcome>`.
- **`logs/<room>.jsonl`** — per-turn latency and tool calls for live voice calls.
- **`logs/transcripts/<room>.json`** — the full record of a finished call.
- **`evals/results/results.json`** — transcript + tool sequence per scenario.

## 7. Resetting between demo takes

The API seeds a one-shot 503 on the first availability check for Sunday
2026-08-16 — that's the failure-recovery scenario. It only fires once per reset,
so between recording takes:

```bash
curl -X POST http://localhost:8000/admin/reset
```

This also restores the seeded reservation LUMA-4821 and all capacity.

## Everything through Docker instead

```bash
docker compose up --build
```

Brings up the mock API (with a healthcheck) and the agent worker (waits for the
API to be healthy). The agent still reads `.env` for provider keys. Note the
agent container runs `main.py start` (production mode) — for the playground
workflow above, running `main.py dev` on the host is simpler.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `Permission denied: .venv\Scripts\python.exe` when creating the venv | The venv already exists and something is running from it (usually the API server or the agent). Windows locks a running .exe. Stop those processes first, or just skip step 1 — an existing working venv needs no rebuild. |
| `[Errno 48] Address already in use` on port 8000 | The mock API is already running. Find and stop it: `Get-NetTCPConnection -LocalPort 8000 -State Listen \| ForEach-Object { Stop-Process -Id $_.OwningProcess -Force }` |
| `ZoneInfoNotFoundError: America/Los_Angeles` | `pip install tzdata` (Windows has no system tz database; it's in the project deps, so this only happens outside the venv) |
| Agent never joins the playground room | `AGENT_NAME` is set in `.env` — remove it |
| `plugin imported from worker thread` | Don't import livekit plugins before `main.py` does — start via `main.py`, not by importing `worker.py` directly |
| Noisy OpenTelemetry errors on startup | You bypassed `main.py`; it sets `OTEL_*_EXPORTER=none` before importing livekit |
| 503 scenario doesn't fire | Something already hit 2026-08-16 since the last reset — `POST /admin/reset` and try again |
| Agent interrupts you too eagerly | Raise `INTERRUPTION_MIN_DURATION` in `.env` (default 0.5) |
| Agent cuts you off mid-sentence | Raise `ENDPOINTING_MAX_DELAY` in `.env` (default 2.5) |
| Console mode has no audio | Check the OS default microphone/speaker; console mode uses system defaults |
