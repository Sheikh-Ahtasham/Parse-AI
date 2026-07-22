# Architecture Questions

## 1. Why this voice framework, STT, LLM, TTS, and transport?

**LiveKit Agents 1.6.6.** Barge-in, semantic turn detection and telephony are
the genuinely hard parts of a voice agent, and LiveKit has solved them. The same
code runs in a browser room and behind a SIP number unchanged, and the worker
model gives horizontal scaling without my writing a scheduler.

The exact version is load-bearing. 1.6.6 is the first release containing PR
#6349, which preserves completed tool results in chat context when a turn is
interrupted. It closes issue #3702, whose description is *creating multiple
restaurant reservation orders with identical parameters when users interrupt
mid-operation*. That is this assessment's T3.

**Deepgram nova-3** for STT: streaming, word-aligned transcripts (which adaptive
interruption depends on), and `keyterm` support for domain vocabulary. I
considered Deepgram Flux, which is marketed at turn-taking, but LiveKit's own
benchmark puts their audio turn detector ahead of it on false cutoffs (9.9% vs
12.9% at a 300 ms budget), and the `turn_detection="stt"` path has noticeably
more open bugs in 1.5–1.6.

**gpt-5.4-mini** for the LLM: reliable tool calling, and fast enough not to be
the bottleneck. I measured gpt-4.1-mini, gpt-5.4-nano and gpt-5.4-mini within
120 ms of each other from here, because all three sit behind the same 682 ms of
network round-trip.

**Cartesia sonic-3.5** for TTS, pinned to the dated snapshot
`sonic-3.5-2026-05-04` on Cartesia's own production advice, so a silent model
update cannot change the agent's voice mid-quarter. Measured 174 ms
time-to-first-byte. Worth knowing: `sonic-3.5` is absent from the LiveKit
plugin's `TTSModels` literal, so it passes through as a raw string. I verified
it synthesizes through the plugin rather than assuming.

**Transport** is WebRTC via LiveKit, which handles jitter, packet loss and echo
cancellation. For a real restaurant line, SIP into the same agent.

## 2. How is session and reservation state stored?

Two different lifetimes, deliberately separated.

**Session state** is one `BookingSession` object per call, in memory: what the
caller has said, which slots the API has confirmed available, what is staged
awaiting confirmation, and what has been committed. It never outlives the call
and is never shared between calls, so there is no cross-call contamination.

**Reservation state** belongs to the reservation API. The agent keeps no
authoritative copy — anything it says about a booking came from a tool response
in the current call.

The consequence is that losing a worker mid-call loses a pending confirmation but
cannot lose or duplicate a reservation, because the idempotency key is
reproducible from the booking details alone (Q5). At scale, session state moves
to Redis keyed by room name.

## 3. How do you cancel generation during barge-in?

LiveKit's `AgentSession` owns this. Interruption is configured in
`luma_agent/session.py` as `mode: "adaptive"`, which uses Deepgram's word-aligned
transcript to tell a real correction from a backchannel — "mhm" while the agent
reads a confirmation back is not an interruption. On a genuine barge-in the
session cancels the in-flight LLM stream, stops TTS, clears the output audio
buffer, and truncates the agent's chat-context entry to the words actually
spoken.

That truncation is why `word_timestamps=True` on the TTS matters. Without it the
transcript claims the agent read out the whole confirmation when the caller only
heard half of it, and every later turn reasons from a false premise.

`resume_false_interruption` is on with a 1.0 s timeout, so if the agent stops for
something that turns out not to be speech, it picks up where it left off.
`backchannel_boundary` is `(0.5, 2.0)`: a short window at the start of a turn so
a caller can jump in immediately, and a long one at the end to catch "no wait,
make it four" landing on the tail of a read-back.

The application-level half is that a barge-in during confirmation *invalidates*
the staged action, because the confirmation token is bound to a fingerprint of
the details (Q5).

## 4. How are tool arguments validated?

Three layers.

The **schema** comes from the Python type annotations on each `@function_tool`,
so the model cannot put a string where an integer belongs.

**Domain validation** runs inside each tool before any network call:
`validate_party_size`, `validate_phone`, `validate_name`. These return a spoken
instruction rather than raising, so a bad argument becomes "ask the caller to
repeat the number digit by digit" instead of an error the model has to
interpret. Party sizes over the house limit never reach the API at all — they
route to handoff, since the API would answer with a 422 that tells the caller
nothing useful.

**The API's own 422** is the backstop, treated as a normal answer rather than a
failure. `INVALID_SLOT` in particular is expected: it is how the agent discovers
that the restaurant does not seat at a requested time.

## 5. How are duplicate writes prevented?

Four mechanisms, three of them mine.

1. **A derived idempotency key**, `sha256(name|phone|date|time|party_size)`. The
   same logical booking yields the same key permanently. A random UUID per
   attempt would satisfy the API's requirement while defeating its purpose.
2. **The confirmation gate.** A write needs a token that only staging issues, so
   a model that decides to "just book it" cannot.
3. **In-session memoisation.** Re-committing a spent token returns the first
   result without touching the network.
4. **The server's idempotency table**, which the eval harness verifies directly
   by replaying the agent's exact create call and asserting the same
   `reservation_id` comes back.

Layer 1 is what makes this safe across *processes*, which is the case the others
miss: two workers handling a reconnected call converge on one reservation.

## 6. Which failures are retried?

Retried, exactly once, honouring `retry_after_ms`: connection errors, timeouts,
502, 503, 504 — anything where the request never got a considered answer.

Never retried: every 4xx. A 409 means the table went, a 422 means the request was
wrong, a 404 means it does not exist. Retrying any of those wastes a second of
the caller's time and produces the same answer.

The cap is one because T6 asks for it, but it is also right for a live call — a
caller tolerates one "let me check that again", not three. Once exhausted, the
tool returns an explicit instruction to hand off rather than guess.

`POST /reservations` is safe to retry only because the derived idempotency key
makes it idempotent.

## 7. How is context preserved during handoff?

`transfer_to_human` posts to `/handoff` with a summary the model writes, which
the tool enriches from session state before sending: the caller's name and number
as captured, any pending confirmation with its exact read-back wording, and the
confirmation codes of anything already completed on the call.

The enrichment matters because the model's summary is the least reliable part.
Session state knows what was actually collected; the model knows what the caller
wanted. Sending both means the colleague picking up does not have to make the
caller repeat themselves, which is the whole point of a warm handoff.

Handoff triggers: party over the house limit, an explicit request for a person, a
request outside bookings, or an upstream failure that survived its retry.

## 8. Which production metrics and logs matter?

**Conversational latency**, per turn and split rather than blended:
end-of-turn detection, LLM time-to-first-token, TTS time-to-first-byte, and the
`e2e_latency` the caller actually feels. Bucketed by turn type, because
tool-calling turns are structurally slower and one blended p50 hides them.

**Task outcome** per call — booked, modified, cancelled, handed off, abandoned.
This is the number the restaurant cares about.

**Tool-call accuracy**: how often the model called the right tool, and how often
it hit a guard (a stale token, a write attempted without staging). Guard hits are
the early warning that a prompt or model change has degraded discipline.

**Duplicate-write rate**, which should be zero and is the alarm when it is not.

**Upstream health**: reservation API latency p50/p95, error rate by status, and
how often a retry was needed.

All of it lands in `logs/<room>.jsonl` as newline-delimited JSON, with phone
numbers truncated to the last four digits before they touch disk.

## 9. How would the system change at 10, 100, and 1,000 concurrent calls?

**10.** One worker. Nothing changes. Each call is an isolated job with no shared
mutable state.

**100.** Several workers behind LiveKit's dispatch, which already handles load
balancing and graceful draining. Provider rate limits become the real constraint
and need per-provider concurrency caps with a queue, rather than retries that
amplify the problem. Instances must be compute-optimised rather than burstable —
the local turn-detector model runs on CPU, and credit exhaustion shows up as turn
detection quietly timing out. Session state moves to Redis.

**1000.** Multi-region, workers co-located with the model providers, because by
then the network round-trip documented in the README is the dominant cost and
geography is the only fix. The supplied reservation API breaks long before the
agent does: single-process, in-memory, no locking, so it needs a real database
with row-level locking on the capacity row. Availability reads get a short-TTL
cache; writes never do. Per-caller rate limiting becomes necessary, because at
that volume the abuse surface is real.

## 10. What would you improve in the supplied API?

**A bookable-window endpoint.** `GET /availability/range?from=&to=` would delete
my weekday-probing code outright. Today the only way to learn which dates exist
is to guess and read the 422.

**Scope the idempotency key to the payload.** The key is checked before the body,
so reusing a key with different details silently returns the original
reservation. It should hash the body and return 422 on mismatch — otherwise a
client bug becomes a silently wrong booking.

**Canonicalise phone numbers.** `phone()` strips to digits without adding a
country code, so `310-555-0199` and `+13105550199` are different keys and never
match on search. I canonicalise to E.164 on write and probe every spelling on
read, which is a client-side patch for a server-side bug.

**Filter cancelled bookings from search**, or at least flag them, rather than
making every client remember to.

**Give PATCH and cancel idempotency keys too.** Only create has one.

**Return alternatives on 422 as well as 409.** When a time does not exist, the
caller still needs to hear what does.

Smaller things: `datetime.utcnow()` is deprecated; there is no auth, pagination
or request ID; and capacity mutation is not atomic, so check-then-create is a
race under concurrency.

## 11. How would you protect PII, recordings, transcripts, and secrets?

**Secrets** live only in `.env`, which is gitignored, and nothing in the code
carries a secret as a default. In production they come from a secret manager
injected at runtime, never baked into an image, and rotated on a schedule.

**PII.** Name and phone number are the sensitive fields. Phone numbers are
truncated to the last four digits before anything is written to disk. They are
still spoken aloud in read-backs, because a caller has to be able to correct
them — a deliberate accepted risk, not an oversight.

**Transcripts and recordings** are the real exposure, since a full transcript
contains everything. They need a retention window measured in days, encryption at
rest, access logging, and a deletion path that satisfies a caller asking to be
forgotten. This implementation writes them unencrypted to local disk, which is
fine for an assessment and not fine for production.

**In transit** everything is TLS: WebRTC is encrypted end to end and provider
calls are HTTPS.

**Providers matter too.** Audio goes to Deepgram and Cartesia, text goes to
OpenAI, so the vendor agreements need zero-retention terms. Deepgram's
`mip_opt_out` is the flag for opting out of model improvement.

For card payments, the answer is not to take them on this channel at all.

## 12. Estimate cost per five-minute call.

A five-minute call is roughly 2.5 minutes of caller audio, about 20 turns, and
around 2 minutes of synthesized speech.

| Component | Basis | Estimate |
|---|---|---|
| Deepgram nova-3 streaming | ~5 min audio | $0.02–0.03 |
| gpt-5.4-mini | ~20 turns, growing context, tool schemas | $0.02–0.05 |
| Cartesia sonic-3.5 | ~2 min synthesized | $0.05–0.09 |
| LiveKit Cloud | connection minutes | $0.01–0.02 |
| **Total** | | **~$0.10–0.19** |

Call it **15 cents**, with TTS the largest single line.

I would not present these as firm numbers without a billing period to check them
against. Published rates move, and the LLM figure depends heavily on how long the
call runs, since context grows every turn. The reliable way to get this is to
record token and audio-second counts per call — which the metrics layer already
collects — and divide the actual invoice by the call count.

The obvious lever if it matters: prompt caching on the system prompt, which is
static and by far the largest constant input on every single turn.
