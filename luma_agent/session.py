"""Builds the AgentSession: providers, turn-taking, and interruption behaviour.

Everything provider-specific is here so swapping a vendor is a change to one
file. The tuning values are not defaults; each one is here for a reason noted
inline, because most of them are load-bearing and a few of them silently cancel
each other out if you get them wrong.

Verified against livekit-agents 1.6.6.
"""

from __future__ import annotations

import logging

from livekit.agents import AgentSession, inference
from livekit.agents.types import APIConnectOptions
from livekit.agents.voice.agent_session import SessionConnectOptions
from livekit.plugins import deepgram, openai, silero

from .config import providers, timeouts, turns

logger = logging.getLogger("luma.session")


def build_stt() -> deepgram.STT:
    return deepgram.STT(
        model=providers.stt_model,
        language=providers.stt_language,
        interim_results=True,
        # Deepgram's own endpointer stays fast and lets the turn detector decide
        # when the caller is actually done. Raising it fights the turn detector.
        endpointing_ms=25,
        no_delay=True,
        # Both of these exist to help turn detection, not to prettify the text.
        punctuate=True,
        filler_words=True,
        # Off by default in the plugin, and the single most important flag here:
        # this agent's whole job is capturing phone numbers and party sizes.
        numerals=True,
        keyterm=["Luma Bistro", "reservation", "confirmation code", "party of"],
    )


def build_llm() -> openai.LLM:
    return openai.LLM(
        model=providers.llm_model,
        # Unset means the API default of 1.0. This agent reads details back
        # verbatim and picks tools; it wants determinism, not creativity.
        temperature=providers.llm_temperature,
        # A write must never be issued in the same batch as the availability
        # check that justifies it. Costs a little latency, buys ordering.
        parallel_tool_calls=False,
        # The system prompt is ~7.5k characters and identical on every turn of
        # every call. A stable key keeps it on OpenAI's prompt cache, which cuts
        # time-to-first-token as well as cost.
        prompt_cache_key="luma-bistro-reservations-v1",
    )


def build_tts():
    if providers.tts_provider == "elevenlabs":
        from livekit.plugins import elevenlabs

        return elevenlabs.TTS(model=providers.tts_model, voice_id=providers.tts_voice)

    from livekit.plugins import cartesia

    return cartesia.TTS(
        model=providers.tts_model,
        voice=providers.tts_voice,
        language="en",
        # Lets the framework trim the agent's transcript to the words actually
        # heard when a read-back gets interrupted, so the model does not later
        # believe it read out details the caller never got.
        word_timestamps=True,
    )


def build_vad() -> silero.VAD:
    return silero.VAD.load(
        min_speech_duration=0.05,
        # The effective wait after a caller stops is max(this, endpointing
        # min_delay). Silero's 0.55 default would quietly override our 0.3.
        # 0.25 is the floor; below it the audio turn detector refuses to start.
        min_silence_duration=turns.vad_min_silence,
        prefix_padding_duration=0.5,
        activation_threshold=turns.vad_activation_threshold,
    )


def build_turn_detection():
    """Audio turn detector, bundled with the SDK since 1.6.1.

    Picks the full model when LiveKit Cloud credentials are present and the
    local quantised one otherwise. The old turn_detector plugin is deprecated
    for removal in 2.0 and waits on a transcript before it can decide.
    """
    try:
        return inference.TurnDetector()
    except Exception as exc:
        logger.warning("turn detector unavailable, falling back to VAD endpointing: %s", exc)
        return None


def build_session(vad: silero.VAD | None = None) -> AgentSession:
    return AgentSession(
        stt=build_stt(),
        llm=build_llm(),
        tts=build_tts(),
        vad=vad or build_vad(),
        turn_handling={
            "turn_detection": build_turn_detection(),
            # Callers pause mid-way through phone numbers and party sizes.
            # Dynamic endpointing adapts the wait to how this caller speaks.
            "endpointing": {
                "mode": "dynamic",
                "min_delay": turns.endpointing_min_delay,
                "max_delay": turns.endpointing_max_delay,
                "alpha": 0.9,
            },
            "interruption": {
                "enabled": True,
                # Uses Deepgram's word-aligned transcript to tell a real
                # correction from "mhm". Falls back to VAD if unavailable.
                "mode": "adaptive",
                "min_duration": turns.interruption_min_duration,
                "min_words": 0,
                "resume_false_interruption": True,
                "false_interruption_timeout": turns.false_interruption_timeout,
                # Short window at the start of a turn so a caller can jump in
                # immediately, long one at the end to catch "no wait, make it
                # four" landing on the tail of a read-back.
                "backchannel_boundary": (0.5, 2.0),
            },
            # Speculative LLM *and* TTS: the documented lowest-latency setting.
            # Tools are never executed speculatively, so a write cannot
            # double-fire; the cost is synthesis thrown away when a speculative
            # reply is discarded.
            "preemptive_generation": {
                "enabled": True,
                "preemptive_tts": turns.preemptive_tts,
                "max_retries": 3,
            },
        },
        # find_bookable_date -> check_availability -> stage -> commit is four,
        # and hitting the cap ends the turn without speaking.
        max_tool_steps=8,
        user_away_timeout=turns.silence_prompt_after_s,
        # No artificial gap between consecutive agent utterances.
        min_consecutive_speech_delay=0.0,
        # Nothing to warm up: this agent is not doing local echo cancellation.
        aec_warmup_duration=0.0,
        # Cartesia returns word timings, so the transcript can be trimmed to
        # what was actually spoken when a read-back gets cut off.
        use_tts_aligned_transcript=True,
        conn_options=SessionConnectOptions(
            llm_conn_options=APIConnectOptions(timeout=timeouts.llm_s),
            stt_conn_options=APIConnectOptions(timeout=timeouts.stt_s),
            tts_conn_options=APIConnectOptions(timeout=timeouts.tts_s),
        ),
    )
