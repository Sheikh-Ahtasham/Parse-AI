"""Structured logging and latency capture.

Two things are measured, because they answer different questions:

* **Conversational latency** — end of the caller's speech to the first byte of
  agent audio. This is what a caller actually feels. LiveKit reports it per
  turn as ``e2e_latency``, broken down into end-of-turn detection, LLM
  time-to-first-token, and TTS time-to-first-byte.
* **Upstream latency** — how long the reservation API took, tracked separately
  in ``api_client`` so a slow tool call is never mistaken for a slow model.

Everything lands in newline-delimited JSON so the evaluation harness can read
it back without parsing prose.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any

from .config import observability as obs_config

logger = logging.getLogger("luma.metrics")
tool_log = logging.getLogger("luma.tools")
turn_log = logging.getLogger("luma.turn")


def _brief(args: dict[str, Any]) -> str:
    """Compact one-line rendering of tool arguments for the console."""
    parts = []
    for key, value in args.items():
        if value in (None, "", []):
            continue
        text = str(value)
        parts.append(text if key in {"date", "time", "weekday"} else f"{key}={text}")
    return ", ".join(parts)


@dataclass
class TurnMetrics:
    turn: int
    role: str
    text: str = ""
    e2e_latency_ms: float | None = None
    end_of_turn_delay_ms: float | None = None
    transcription_delay_ms: float | None = None
    llm_ttft_ms: float | None = None
    tts_ttfb_ms: float | None = None
    at: str = field(default_factory=lambda: datetime.now(tz=UTC).isoformat())


class CallRecorder:
    """Collects transcript, per-turn latency and tool calls for one call."""

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.started_at = time.time()
        self.turns: list[TurnMetrics] = []
        self.transcript: list[dict[str, str]] = []
        self.tool_calls: list[dict[str, Any]] = []
        os.makedirs(obs_config.log_dir, exist_ok=True)
        os.makedirs(obs_config.transcript_dir, exist_ok=True)
        self._events_path = os.path.join(obs_config.log_dir, f"{session_id}.jsonl")

    # ------------------------------------------------------------- capture

    def record_turn(self, metrics: TurnMetrics) -> None:
        self.turns.append(metrics)
        self._append({"type": "turn", **asdict(metrics)})

    def record_message(self, role: str, text: str) -> None:
        self.transcript.append({"role": role, "text": text})

    def record_tool_call(
        self, name: str, args: dict[str, Any], outcome: str, latency_ms: float | None = None
    ) -> None:
        entry = {
            "type": "tool_call",
            "tool": name,
            "args": _redact(args),
            "outcome": outcome,
            "latency_ms": round(latency_ms, 1) if latency_ms is not None else None,
            "at": datetime.now(tz=UTC).isoformat(),
        }
        self.tool_calls.append(entry)
        self._append(entry)
        tool_log.info(
            "%-20s %-46s -> %s%s",
            name,
            _brief(entry["args"])[:46],
            outcome,
            f"  [{latency_ms:.0f}ms]" if latency_ms else "",
        )

    def _append(self, payload: dict[str, Any]) -> None:
        try:
            with open(self._events_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except OSError as exc:  # logging must never break a live call
            logger.warning("could not write event log: %s", exc)

    # ------------------------------------------------------------ reporting

    def latency_summary(self) -> dict[str, Any]:
        samples = [t.e2e_latency_ms for t in self.turns if t.e2e_latency_ms is not None]
        if not samples:
            return {"turns": len(self.turns)}
        ordered = sorted(samples)
        return {
            "turns": len(self.turns),
            "measured_turns": len(ordered),
            "p50_ms": round(_percentile(ordered, 50), 1),
            "p95_ms": round(_percentile(ordered, 95), 1),
            "max_ms": round(ordered[-1], 1),
            "median_llm_ttft_ms": _median([t.llm_ttft_ms for t in self.turns]),
            "median_tts_ttfb_ms": _median([t.tts_ttfb_ms for t in self.turns]),
        }

    def finalize(self, outcome: str = "completed", extra: dict[str, Any] | None = None) -> dict:
        summary = {
            "session_id": self.session_id,
            "outcome": outcome,
            "duration_s": round(time.time() - self.started_at, 1),
            "latency": self.latency_summary(),
            "tool_calls": self.tool_calls,
            "transcript": self.transcript,
            **(extra or {}),
        }
        path = os.path.join(obs_config.transcript_dir, f"{self.session_id}.json")
        try:
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(summary, handle, ensure_ascii=False, indent=2)
        except OSError as exc:
            logger.warning("could not write transcript: %s", exc)
        logger.info("call_summary %s", json.dumps(summary["latency"]))
        return summary


def attach_session_metrics(session: Any, recorder: CallRecorder) -> None:
    """Wire LiveKit's per-turn metrics into the recorder.

    In agents 1.6 the aggregated per-turn numbers arrive on the chat item
    itself; ``session.on("metrics_collected")`` is deprecated in favour of the
    component-level emitters, which we use only for raw logging.
    """
    from livekit.agents import ConversationItemAddedEvent
    from livekit.agents import metrics as lk_metrics
    from livekit.agents.llm import ChatMessage

    counter = {"n": 0}

    @session.on("conversation_item_added")
    def _on_item(event: ConversationItemAddedEvent) -> None:
        item = event.item
        if not isinstance(item, ChatMessage):
            return
        counter["n"] += 1
        raw = getattr(item, "metrics", None) or {}
        text = item.text_content or ""
        recorder.record_message(item.role, text)

        e2e = _ms(raw.get("e2e_latency"))
        timing = ""
        if item.role == "assistant" and e2e:
            timing = (
                f"   [e2e {e2e / 1000:.1f}s"
                f" | llm {_ms(raw.get('llm_node_ttft')) or 0:.0f}ms"
                f" | tts {_ms(raw.get('tts_node_ttfb')) or 0:.0f}ms]"
            )
        turn_log.info(
            "%-6s %s%s",
            "caller" if item.role == "user" else "agent",
            f'"{text.strip()[:110]}"' if text.strip() else "(no text)",
            timing,
        )
        recorder.record_turn(
            TurnMetrics(
                turn=counter["n"],
                role=item.role,
                text=text[:500],
                e2e_latency_ms=_ms(raw.get("e2e_latency")),
                end_of_turn_delay_ms=_ms(raw.get("end_of_turn_delay")),
                transcription_delay_ms=_ms(raw.get("transcription_delay")),
                llm_ttft_ms=_ms(raw.get("llm_node_ttft")),
                tts_ttfb_ms=_ms(raw.get("tts_node_ttfb")),
            )
        )

    def _log_component(event: object) -> None:
        # STT reports every audio chunk, so at INFO it prints a line every few
        # seconds whether or not anyone spoke and buries the tool calls. LLM and
        # TTS fire once per turn and are worth seeing.
        name = type(event).__name__
        level = logging.DEBUG if name.startswith(("STT", "VAD")) else logging.INFO
        if logger.isEnabledFor(level):
            lk_metrics.log_metrics(event, logger=logger)

    for name in ("stt", "llm", "tts", "vad"):
        component = getattr(session, name, None)
        if component is not None:
            component.on("metrics_collected", _log_component)


def attach_turn_counter(session: Any, state: Any) -> None:
    """Count caller turns so the write gate can tell a real yes from a guess."""
    from livekit.agents import ConversationItemAddedEvent
    from livekit.agents.llm import ChatMessage

    @session.on("conversation_item_added")
    def _count(event: ConversationItemAddedEvent) -> None:
        item = event.item
        if isinstance(item, ChatMessage) and item.role == "user":
            state.user_turns += 1


def setup_logging(level: int | None = None) -> None:
    resolved = level if level is not None else getattr(
        logging, obs_config.log_level.upper(), logging.INFO
    )
    logging.basicConfig(
        level=resolved,
        format="%(asctime)s %(levelname)-5s %(name)-12s %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy in ("httpx", "httpcore", "websockets", "urllib3", "numba", "numba.core"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    # The SDK's own debug stream is useful when tuning turn-taking and pure
    # noise the rest of the time.
    logging.getLogger("livekit.agents").setLevel(
        logging.DEBUG if resolved <= logging.DEBUG else logging.INFO
    )


def _ms(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return round(float(value) * 1000, 1)
    except (TypeError, ValueError):
        return None


def _median(values: list[float | None]) -> float | None:
    present = sorted(v for v in values if v is not None)
    if not present:
        return None
    mid = len(present) // 2
    if len(present) % 2:
        return round(present[mid], 1)
    return round((present[mid - 1] + present[mid]) / 2, 1)


def _percentile(sorted_samples: list[float], pct: float) -> float:
    if not sorted_samples:
        return 0.0
    index = min(len(sorted_samples) - 1, round((pct / 100) * (len(sorted_samples) - 1)))
    return sorted_samples[index]


_SENSITIVE = {"phone", "customer_phone"}


def _redact(args: dict[str, Any]) -> dict[str, Any]:
    """Keep the last four digits of a phone number; drop the rest from disk."""
    out = {}
    for key, value in args.items():
        if key in _SENSITIVE and isinstance(value, str) and len(value) > 4:
            out[key] = "***" + value[-4:]
        else:
            out[key] = value
    return out
