# Luma Bistro voice reservations agent

A phone-style voice agent that takes, changes and cancels restaurant bookings
against the mock reservation API supplied with the assessment.

Built on LiveKit Agents 1.6.6 with Deepgram nova-3 for speech, gpt-5.4-mini for
reasoning, and Cartesia sonic-3.5 for voice.

```bash
make install
cp .env.example .env      # fill in your keys
make api                  # terminal 1: mock reservation API on :8000
make console              # terminal 2: talk to the agent
make evals                # run the seven standard scenarios
```

The original starter package README is kept at
[docs/starter_package_README.md](docs/starter_package_README.md).

---

## The idea behind it

A booking agent has one job it must not get wrong: it must not write something
the caller did not agree to, and it must not write it twice. Everything else is
conversation quality.

Language models are good at conversation and unreliable at discipline. So none
of the rules that matter live in the prompt. **Writes go through a two-phase
commit**, and the prompt is left to do what it is actually good at.

There is no `create_reservation` tool the model can call whenever it feels
ready. Instead:

1. `stage_booking` validates the request, checks availability itself, and
   returns a short-lived token plus the exact sentence to read back.
2. The agent reads that sentence and waits for a yes.
3. `commit_booking` accepts nothing but that token.

No token, no write. That single decision covers four of the assessment criteria
at once:

- **Confirmation before writing** is structural, not a prompt instruction the
  model might skip on turn nine.
- **Availability can never be invented**, because staging performs the check. A
  confirmed booking always traces back to a real API answer.
- **Corrections are safe.** The token is bound to a fingerprint of the details.
  If the caller changes the party size after the read-back has started, the old
  token stops matching and the agent is forced to re-stage and re-confirm. That
  is scenario T3, handled by construction rather than by luck.
- **Duplicates are prevented three deep**, below.

### Duplicate prevention

Three independent layers, because this is the failure the brief cares most about:

1. **The idempotency key is derived, not random.**
   `sha256(name|phone|date|time|party_size)`. The same logical booking produces
   the same key forever, so a retry, a reconnect, or a model that calls the tool
   twice all collapse onto one write. A random UUID per attempt would defeat the
   entire mechanism.
2. **In-session memoisation.** Committing an already-committed token returns the
   first result without touching the API.
3. **The server's own idempotency**, which the eval harness verifies directly by
   replaying the exact create call the agent made and asserting the same
   `reservation_id` comes back.

### Retry policy

Transport errors and 502/503/504 retry **exactly once**, honouring the server's
`retry_after_ms`. Every 4xx is treated as the server answering the question
rather than failing, so it surfaces immediately as guidance the agent can speak.

That is scenario T6: the API injects a one-shot 503 on the first availability
call for 2026-08-16, and the client absorbs it transparently.

---

## Architecture

```
caller ──▶ LiveKit room ──▶ AgentSession ──▶ Agent (10 tools)
                              │                    │
              Deepgram nova-3 │                    ▼
              gpt-5.4-mini    │            luma_agent/booking.py
              Cartesia sonic  │            (confirmation gate)
              Silero VAD      │                    │
              TurnDetector    │                    ▼
                              │            luma_agent/api_client.py
                              │            (retry + idempotency + E.164)
                              ▼                    │
                    logs/*.jsonl                   ▼
                 (per-turn latency)        mock reservation API
```

| File | What it owns |
|---|---|
| `luma_agent/session.py` | Providers and turn-taking. Swapping a vendor is a change to this one file. |
| `luma_agent/tools.py` | The ten function tools. |
| `luma_agent/booking.py` | Per-call state and the confirmation gate. |
| `luma_agent/api_client.py` | Retry policy, idempotency keys, phone canonicalisation. |
| `luma_agent/calendar.py` | Restaurant rules and weekday resolution, both API-driven. |
| `luma_agent/observability.py` | Per-turn latency, transcripts, tool-call log. |
| `prompts/persona.md` | Voice and behaviour only, no identity or domain facts. |
| `prompts/knowledge_base.md` | Restaurant facts and what is honestly unknown. |
| `luma_agent/worker.py` | Entrypoint, silence handling, shutdown. |
| `evals/run_evals.py` | The seven scenarios, judged on API state. |

### The API is the only source of truth

Opening hours, slot length and the party-size limit are fetched from
`GET /restaurant` at session start and injected into the prompt. Capacity comes
only from `GET /availability`. Nothing about which tables are free is hardcoded
in this repo or written into the prompt.

That creates one problem worth explaining, because it shows up in the test
scripts. The API can only answer a point query — "is this exact date and time
free?" — and has no endpoint listing which dates it holds. So when a caller says
"Friday" with no date, `find_bookable_date` walks that weekday forward week by
week and asks about each candidate until the API stops returning
`INVALID_SLOT`. Bounded to six weeks, cached per call, and the resolved date is
always spoken in the read-back so the caller can correct it.

It probes **only the requested weekday**, which matters more than it looks: a
naive "scan every date at startup" would consume the one-shot 503 the API
injects on 2026-08-16 and silently destroy the T6 failure-recovery test.

### A wrinkle in the supplied data

The stated hours are 17:00–22:00, which implies ten seatings. The API actually
holds six (17:30 through 20:00) and only for three dates. So 17:00 and 21:00
sound bookable and return `422 INVALID_SLOT`. The agent treats that as a normal
answer — "we don't seat then, here's what we do have" — rather than an error,
and discovers the real seating times for a day by probing, lazily, only after a
time has been rejected.

---

## Results

All seven scenarios pass. The full table with tool calls and per-scenario
latency is in [EVALUATION_TEMPLATE.md](EVALUATION_TEMPLATE.md), regenerated by
`make evals`.

| | |
|---|---|
| Task success | **7 / 7** |
| Duplicate or wrong writes | **0 / 7** |
| Retries on the injected 503 | exactly 1, never more |

The harness runs the real prompt, the real model and the real tools, replacing
only the audio layer via `AgentSession.run()`. Pass/fail is judged on the
reservation database afterwards, not on what the agent said — an agent that
sounds perfect and books the wrong table fails.

### Latency

Measured from this development machine, which is the honest but unflattering
number:

| Stage | p50 | Note |
|---|---:|---|
| LLM time-to-first-token | 1195 ms | includes the RTT below |
| TTS time-to-first-byte | 174 ms | Cartesia sonic-3.5 |
| Network RTT to OpenAI, warm | 682 ms | |
| **Model-side compute only** | **~513 ms** | TTFT minus RTT |

**Roughly 57% of the measured response time is round-trip network from a laptop
in South Asia to OpenAI in the US.** It is not the model — gpt-4.1-mini,
gpt-5.4-nano and gpt-5.4-mini all measured within 120 ms of each other, because
they are all sitting behind the same 682 ms of network. Co-located in a US
region alongside the providers, which is the highest-impact lever in LiveKit's
own latency guidance, end-of-speech to first audio should land near 900 ms–1.0 s:
roughly 300 ms endpointing, 550 ms LLM, 100 ms TTS.

Per-turn `e2e_latency` is recorded for every live call to `logs/<room>.jsonl`,
so the deployed number can be read off directly rather than estimated.

---

## Decisions worth defending

**LiveKit Agents over Pipecat or a hand-rolled pipeline.** Barge-in, turn
detection and telephony are the parts that are genuinely hard, and they are the
parts LiveKit has already solved. It also means the same code runs in a browser
and behind a SIP number unchanged.

**Pinned to 1.6.6 exactly, and that is not arbitrary.** Release 1.6.6 contains
PR #6349, "preserve completed tool results in chat context on interruption",
which closes issue #3702. That issue's own description is *creating multiple
restaurant reservation orders with identical parameters when users interrupt
mid-operation*. It is precisely the T3 failure mode, and on 1.6.4 or earlier no
amount of application-level care fully closes it.

**`parallel_tool_calls=False`.** With parallel calls enabled the model can emit
`check_availability` and a write in the same batch, losing the ordering
guarantee that availability was confirmed before booking. Costs a little
latency, buys correctness.

**Silero `min_silence_duration` lowered to 0.30 s.** The effective wait after a
caller stops speaking is `max(VAD silence, endpointing min_delay)`. Leaving
Silero's 0.55 s default would have quietly made the 0.3 s endpointing setting
dead config. 0.25 s is the floor — below it the audio turn detector refuses to
start.

**Deepgram `numerals=True`.** Off by default in the plugin, and this agent's
whole job is capturing phone numbers and party sizes.

**Phone numbers canonicalised to E.164 on write.** The supplied API strips a
number to digits without adding a country code, so `310-555-0199` and
`+13105550199` are stored as different keys and never match on search. Lookups
probe every stored spelling.

**`preemptive_generation` left on, `preemptive_tts` off.** Preemptive generation
is on by default in 1.6 and does not execute tools speculatively — the speech
handle is built with `schedule_speech=False`, so the tool loop cannot start
before the turn commits. Speculative *audio* is the risky half, so it stays off.

**Prompt split three ways.** `prompts/persona.md` holds voice and behaviour with
no identity or domain facts in it; `prompts/knowledge_base.md` holds restaurant
facts and, just as importantly, what the agent honestly does not know; the flow
rules stay in `prompts.py` because they are coupled to the tool contract and
must not drift from it silently. Whoever owns the restaurant's information can
edit the knowledge base without touching Python.

**A commit is refused until the caller has actually spoken.** Staging records
the caller-turn count; committing requires it to have gone up. If the caller has
said nothing since the read-back, the "yes" cannot exist, so the write is
refused. The first version of this compared speech handles instead, which was
too blunt — it also blocked legitimate commits and cost a turn — and the
caller-turn counter is the precise form of the same idea.

**Temperature pinned at 0.1.** The OpenAI plugin leaves temperature unset if you
don't pass it, and the API then defaults to **1.0**. An agent that reads booking
details back verbatim and picks between ten tools wants determinism; this was
silently running hot until it was set explicitly.

**Adaptive interruption over VAD-only, at a cost.** Adaptive mode uses
Deepgram's word-aligned transcript to tell a real correction from an "mhm".
Wrapping STT in `stt.FallbackAdapter` for provider redundancy silently drops the
`aligned_transcript` capability (livekit/agents #5436, still open), so provider
fallback and best-in-class barge-in are currently mutually exclusive. I took the
barge-in.

---

## Known limitations

- **Session state is in memory.** A worker restart mid-call loses the staged
  confirmation. Reservations themselves are safe, because they are already
  committed server-side and the idempotency key is reproducible from the booking
  details, so a reconnected call cannot double-book.
- **Weekday resolution is a workaround** for a missing endpoint. It costs up to
  six extra requests on the first bare weekday of a call. A
  `GET /availability/range` endpoint would delete that code.
- **Single-region.** Everything talks to US-hosted providers from wherever the
  worker runs, which is most of the measured latency.
- **`parallel_tool_calls=False` returns HTTP 400 if a request carries no tools.**
  Not reachable here because the agent always passes its tool set, but it would
  bite anyone reusing `build_llm()` for a plain completion.
- **The demo runs on LiveKit's hosted Agents Playground.** Production would put
  a real web client or a SIP number in front of it.
- **No authentication on the mock API**, so nothing here demonstrates
  service-to-service auth.
- **Latency numbers are from one machine on one network**, not a deployed
  benchmark.

---

## Setup

Requires Python 3.12+ and a LiveKit project.

```bash
make install
cp .env.example .env
```

Fill in `.env`:

```
LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET
DEEPGRAM_API_KEY, OPENAI_API_KEY, CARTESIA_API_KEY
RESERVATION_API_URL=http://localhost:8000
```

Credentials live only in `.env`, which is gitignored. Nothing in the code has a
secret as a default.

Then either talk to it in the terminal:

```bash
make api        # terminal 1
make console    # terminal 2
```

or in the browser — run `make agent`, open
[agents-playground.livekit.io](https://agents-playground.livekit.io), pick your
project and connect. `AGENT_NAME` is deliberately unset so any room reaches the
agent; set it to switch LiveKit to explicit dispatch, which is what you want in
production.

Everything in Docker:

```bash
docker compose up --build
```

### Resetting between demo takes

The API injects its 503 once per reset, so the failure-recovery scenario only
fires on the first availability call for 2026-08-16:

```bash
make reset
```

---

## Testing

```bash
make evals          # all seven, rewrites EVALUATION_TEMPLATE.md
make lint
```

`python evals/run_evals.py T2 T6` runs a subset. Adding a scenario means adding
a dict to `SCENARIOS` in `evals/run_evals.py` with the script and the expected
end state. The verifier reads the reservation database, so assertions are about
what happened rather than what was said.

---

## Scaling

**10 concurrent calls.** One worker process. LiveKit runs each call as a
separate job and the per-call state here is a plain object with no shared
mutation. Nothing needs to change.

**100.** Several workers behind LiveKit's dispatch, which already handles load
balancing and draining. Two things become real: provider rate limits, which need
per-provider concurrency caps and a queue rather than blind retries; and
compute-optimised instances, because the local turn-detector model runs on CPU
and burstable instances exhaust their credits and start timing out. Session
state moves to Redis so a call survives a worker restart.

**1000.** Multi-region, with workers co-located with the providers — at this
point the network RTT above is the dominant cost and the only real fix is
geography. The reservation API becomes the bottleneck long before the agent
does: it is single-process, in-memory and has no locking, so a real deployment
needs a database with row-level locking on the capacity table. Availability
reads get a short-TTL cache; writes never do.

The idempotency design is what makes horizontal scaling safe. Because the key is
derived from the booking rather than from the attempt, two workers racing on a
reconnected call converge on one reservation instead of two.

Answers to the twelve architecture questions are in
[ARCHITECTURE_QUESTIONS.md](ARCHITECTURE_QUESTIONS.md).

---

## AI assistance

Written with Claude Code. It was used for provider research — verifying model
availability against the live APIs, and reading LiveKit's changelog and issue
tracker for the version-specific findings cited above — for scaffolding the
modules, and for drafting this README.

Every model ID here was verified by calling the provider API rather than trusted
from memory. `sonic-3.5` is the useful example: it works, but it is absent from
the LiveKit plugin's `TTSModels` literal, which only a live check surfaces. The
design decisions above are mine and I can walk through or modify any part of it.
