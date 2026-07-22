"""Runtime configuration.

Everything tunable is env-driven so the same build runs in console mode, in a
browser room, and behind SIP without a code change. Credentials live only in
.env -- nothing here has a secret as a default.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

load_dotenv()

RESTAURANT_TZ = ZoneInfo("America/Los_Angeles")


def _env(name: str, default: str) -> str:
    return os.getenv(name) or default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ[name])
    except (KeyError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ[name])
    except (KeyError, ValueError):
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    return default if raw is None else raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class ProviderConfig:
    stt_model: str = field(default_factory=lambda: _env("STT_MODEL", "nova-3"))
    stt_language: str = field(default_factory=lambda: _env("STT_LANGUAGE", "en-US"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "gpt-5.4-mini"))
    # The OpenAI plugin leaves temperature NOT_GIVEN when unset and the API then
    # defaults to 1.0, so an unset value runs far hotter than intended. This is a
    # tool-calling agent reading details back verbatim -- it wants determinism.
    llm_temperature: float = field(default_factory=lambda: _env_float("LLM_TEMPERATURE", 0.1))
    tts_provider: str = field(default_factory=lambda: _env("TTS_PROVIDER", "cartesia"))
    tts_model: str = field(default_factory=lambda: _env("TTS_MODEL", "sonic-3.5-2026-05-04"))
    tts_voice: str = field(
        default_factory=lambda: _env("TTS_VOICE", "794f9389-aac1-45b6-b726-9d9369183238")
    )


@dataclass(frozen=True)
class TurnConfig:
    """Turn-taking tuning.

    The defaults follow LiveKit's current guidance for a telephony agent. The
    one non-obvious value is vad_min_silence: the effective wait after a caller
    stops is max(VAD silence, endpointing min_delay), so leaving the Silero
    default of 0.55 would quietly make min_delay=0.3 meaningless. 0.25 is the
    hard floor -- below it the audio turn detector refuses to start.
    """

    vad_min_silence: float = field(default_factory=lambda: _env_float("VAD_MIN_SILENCE", 0.30))
    vad_activation_threshold: float = field(
        default_factory=lambda: _env_float("VAD_ACTIVATION_THRESHOLD", 0.6)
    )
    endpointing_min_delay: float = field(
        default_factory=lambda: _env_float("ENDPOINTING_MIN_DELAY", 0.3)
    )
    # Ceiling on how long to wait when the turn detector is unsure. Measured on
    # a real call, low-confidence turns sat at this value and it dominated the
    # response time. 1.5 is what a comparable production worker uses; 2.0 keeps
    # some room for callers pausing mid-way through a phone number.
    endpointing_max_delay: float = field(
        default_factory=lambda: _env_float("ENDPOINTING_MAX_DELAY", 2.0)
    )
    interruption_min_duration: float = field(
        default_factory=lambda: _env_float("INTERRUPTION_MIN_DURATION", 0.5)
    )
    false_interruption_timeout: float = field(
        default_factory=lambda: _env_float("FALSE_INTERRUPTION_TIMEOUT", 1.0)
    )
    # Runs TTS speculatively too, not just the LLM. Documented as the lowest
    # latency setting; the cost is wasted synthesis when a speculative reply is
    # discarded. Safe for writes because tools are never executed speculatively.
    preemptive_tts: bool = field(default_factory=lambda: _env_bool("PREEMPTIVE_TTS", True))
    silence_prompt_after_s: float = field(
        default_factory=lambda: _env_float("SILENCE_PROMPT_AFTER_S", 10.0)
    )
    max_silence_prompts: int = field(default_factory=lambda: _env_int("MAX_SILENCE_PROMPTS", 2))


@dataclass(frozen=True)
class TimeoutConfig:
    """Per-provider connect timeouts.

    Without these a stalled provider socket holds the turn open until a far
    longer default fires, which on a phone call is dead air.
    """

    llm_s: float = field(default_factory=lambda: _env_float("LLM_TIMEOUT_S", 30.0))
    stt_s: float = field(default_factory=lambda: _env_float("STT_TIMEOUT_S", 15.0))
    tts_s: float = field(default_factory=lambda: _env_float("TTS_TIMEOUT_S", 10.0))


@dataclass(frozen=True)
class APIConfig:
    base_url: str = field(
        default_factory=lambda: _env("RESERVATION_API_URL", "http://localhost:8000").rstrip("/")
    )
    # T6 requires retrying a transient failure at most once.
    max_retries: int = field(default_factory=lambda: _env_int("API_MAX_RETRIES", 1))
    timeout_s: float = field(default_factory=lambda: _env_float("API_TIMEOUT_S", 5.0))
    default_backoff_ms: int = field(default_factory=lambda: _env_int("API_BACKOFF_MS", 500))


@dataclass(frozen=True)
class ObservabilityConfig:
    log_dir: str = field(default_factory=lambda: _env("LOG_DIR", "./logs"))
    transcript_dir: str = field(
        default_factory=lambda: _env("TRANSCRIPT_DIR", "./logs/transcripts")
    )
    log_level: str = field(default_factory=lambda: _env("LOG_LEVEL", "INFO"))


def service_time_grid(hours: str, slot_minutes: int) -> list[str]:
    """Expand "Tue-Sun 17:00-22:00; Mon closed" into seating times.

    The API holds fewer times than the stated hours imply, so this is only a
    candidate list -- availability still decides what is real.
    """
    try:
        window = hours.split(";")[0]
        span = window.rsplit(" ", 1)[-1]
        start_raw, end_raw = span.split("-")
        start = datetime.strptime(start_raw.strip(), "%H:%M")
        end = datetime.strptime(end_raw.strip(), "%H:%M")
    except (ValueError, IndexError):
        return ["17:30", "18:00", "18:30", "19:00", "19:30", "20:00"]

    times, cursor = [], start
    while cursor < end:
        times.append(cursor.strftime("%H:%M"))
        cursor += timedelta(minutes=slot_minutes or 30)
    return times


providers = ProviderConfig()
turns = TurnConfig()
timeouts = TimeoutConfig()
api = APIConfig()
observability = ObservabilityConfig()
