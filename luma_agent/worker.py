"""LiveKit worker entrypoint."""

from __future__ import annotations

import asyncio
import logging
import os
from datetime import datetime

from livekit.agents import (
    Agent,
    JobContext,
    JobProcess,
    UserStateChangedEvent,
    WorkerOptions,
    get_job_context,
)

from .api_client import LumaReservationClient
from .booking import BookingSession
from .calendar import DateResolver, load_rules
from .config import RESTAURANT_TZ, turns
from .observability import (
    CallRecorder,
    attach_session_metrics,
    attach_turn_counter,
    setup_logging,
)
from .prompts import (
    GREETING,
    SILENCE_CLOSE_GRACE_S,
    SILENCE_FAREWELL,
    SILENCE_NUDGES,
    build_instructions,
)
from .session import build_session, build_vad
from .tools import build_tools

logger = logging.getLogger("luma.worker")

PLUGIN_MODULES = (
    "livekit.plugins.deepgram",
    "livekit.plugins.openai",
    "livekit.plugins.cartesia",
    "livekit.plugins.elevenlabs",
    "livekit.plugins.silero",
)


def pre_register_plugins() -> None:
    """Import plugins on the main thread.

    LiveKit raises "plugin imported from worker thread" if a plugin is first
    imported inside a job.
    """
    import importlib

    for module in PLUGIN_MODULES:
        try:
            importlib.import_module(module)
        except Exception as exc:
            logger.warning("plugin %s unavailable: %s", module, exc)


def prewarm(proc: JobProcess) -> None:
    try:
        proc.userdata["vad"] = build_vad()
    except Exception as exc:
        logger.warning("VAD preload failed, loading per call instead: %s", exc)
        proc.userdata["vad"] = None


async def entrypoint(ctx: JobContext) -> None:
    setup_logging()
    # Console mode reports the same room name every time, so without a stamp
    # each call overwrites the last one's transcript.
    room = ctx.room.name or "console"
    session_id = f"{room}-{datetime.now(tz=RESTAURANT_TZ):%Y%m%d-%H%M%S}"
    logger.info("=" * 68)
    logger.info("CALL START  room=%s  session=%s", room, session_id)
    logger.info("=" * 68)

    client = LumaReservationClient()
    rules = await load_rules(client)
    dates = DateResolver(client)
    state = BookingSession(session_id=session_id, max_party_size=rules.max_party_size)
    recorder = CallRecorder(session_id=session_id)
    tools = build_tools(client, state, recorder, rules, dates)

    session = build_session(vad=ctx.proc.userdata.get("vad"))
    attach_session_metrics(session, recorder)
    attach_turn_counter(session, state)
    _attach_silence_handling(session, recorder, state)

    async def shutdown() -> None:
        summary = recorder.finalize(
            outcome="handoff" if state.handoff else "completed",
            extra={
                "reservations": sorted(
                    {
                        r["confirmation_code"]
                        for r in state.committed.values()
                        if r.get("confirmation_code")
                    }
                ),
                "handoff": state.handoff,
                "api_latency": client.latency_summary(),
            },
        )
        lat = summary["latency"]
        logger.info("=" * 68)
        logger.info(
            "CALL END    outcome=%s  duration=%ss  turns=%s",
            summary["outcome"], summary["duration_s"], lat.get("turns"),
        )
        if lat.get("p50_ms"):
            logger.info(
                "LATENCY     end-of-speech to first audio: p50 %sms  p95 %sms"
                "   (llm %sms | tts %sms)",
                lat["p50_ms"], lat["p95_ms"],
                lat.get("median_llm_ttft_ms"), lat.get("median_tts_ttfb_ms"),
            )
        if summary.get("reservations"):
            logger.info("RESERVATIONS %s", ", ".join(c for c in summary["reservations"] if c))
        logger.info("TRANSCRIPT  logs/transcripts/%s.json", summary["session_id"])
        logger.info("=" * 68)
        await client.aclose()

    ctx.add_shutdown_callback(shutdown)

    await ctx.connect()
    agent = Agent(instructions=build_instructions(rules), tools=tools)
    await session.start(room=ctx.room, agent=agent)
    await session.say(GREETING, allow_interruptions=True)


def _attach_silence_handling(session, recorder: CallRecorder, state) -> None:
    """Nudge a silent caller, then let the call end rather than hanging open.

    The brief lists silence alongside API failures as something to handle, and
    on a phone line a dead-air agent is indistinguishable from a dropped call.
    Once end_call has fired, silence is the expected state, not a problem --
    the first live test calls all ended with the agent asking "are you still
    there?" straight after the caller's goodbye.
    """
    nudges = {"count": 0}
    # Held so the close task is not garbage collected mid-flight.
    closing: set[asyncio.Task] = set()

    @session.on("user_state_changed")
    def _on_user_state(event: UserStateChangedEvent) -> None:
        if state.ending:
            return
        if event.new_state != "away":
            nudges["count"] = 0
            return

        index = nudges["count"]
        nudges["count"] += 1

        if index < turns.max_silence_prompts:
            recorder.record_tool_call("silence_prompt", {"attempt": nudges["count"]}, "spoken")
            session.say(SILENCE_NUDGES[min(index, len(SILENCE_NUDGES) - 1)])
            return

        # Still nothing after the last prompt. A phone line that stays open on
        # dead air looks identical to a dropped call, so close it deliberately.
        logger.info("caller silent after %d prompts, closing the call", index)
        state.ending = True
        recorder.record_tool_call("silence_timeout", {"prompts": index}, "closing")
        session.say(SILENCE_FAREWELL, allow_interruptions=False)
        task = asyncio.create_task(_close_after_farewell(session))
        closing.add(task)
        task.add_done_callback(closing.discard)


async def _close_after_farewell(session) -> None:
    """Let the goodbye play out, then end the session."""
    await asyncio.sleep(SILENCE_CLOSE_GRACE_S)
    try:
        job = get_job_context(required=False)
        if job is not None and getattr(job, "room", None) is not None:
            await job.delete_room()
    except Exception as exc:
        logger.info("delete_room unavailable (%s); shutting the session down", exc)
    try:
        session.shutdown(drain=False)
    except Exception as exc:
        logger.warning("session shutdown failed: %s", exc)


def worker_options() -> WorkerOptions:
    """Worker registration.

    Setting agent_name switches LiveKit to explicit dispatch, so the worker only
    picks up rooms it has been dispatched to by name. That is what you want in
    production, where one project runs several agents and telephony routes by
    name. It is not what you want for a browser demo, where the room is created
    by whoever hits connect. Left unset by default so any room reaches the
    agent; set AGENT_NAME to opt into explicit dispatch.
    """
    options = WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm)
    if agent_name := os.getenv("AGENT_NAME", "").strip():
        options.agent_name = agent_name
        logger.info("explicit dispatch enabled as %r", agent_name)
    return options
