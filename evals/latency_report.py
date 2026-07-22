"""Summarise end-of-speech to first-audio latency from real voice calls.

LiveKit reports `e2e_latency` per assistant turn, which is exactly the number
the caller feels: the gap between them finishing a sentence and the first byte
of the agent's reply. It is written to logs/<room>.jsonl during every call.

Tool-calling turns are separated out because they are structurally slower --
they include one or more upstream API round trips -- and a single blended
figure hides that.

    python evals/latency_report.py            # every call in logs/
    python evals/latency_report.py console    # one room
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / "logs"


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, round((pct / 100) * (len(ordered) - 1)))
    return ordered[idx]


def summarise(paths: list[Path]) -> None:
    plain: list[float] = []
    with_tools: list[float] = []
    ttft: list[float] = []
    ttfb: list[float] = []
    calls = 0

    for path in paths:
        if path.stem.startswith(("eval-", "probe")):
            continue
        calls += 1
        pending_tool = False
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("type") == "tool_call":
                pending_tool = True
                continue
            if event.get("type") != "turn" or event.get("role") != "assistant":
                continue
            e2e = event.get("e2e_latency_ms")
            if e2e is not None:
                (with_tools if pending_tool else plain).append(e2e)
            if event.get("llm_ttft_ms"):
                ttft.append(event["llm_ttft_ms"])
            if event.get("tts_ttfb_ms"):
                ttfb.append(event["tts_ttfb_ms"])
            pending_tool = False

    everything = plain + with_tools
    if not everything:
        print("No voice-call turns found in logs/. Make a call first.")
        return

    print(f"Calls analysed: {calls}    measured turns: {len(everything)}\n")
    print("End of caller speech -> first agent audio (e2e_latency)")
    print(f"  overall      p50 {percentile(everything, 50):7.0f} ms   "
          f"p95 {percentile(everything, 95):7.0f} ms   n={len(everything)}")
    if plain:
        print(f"  no tool call p50 {percentile(plain, 50):7.0f} ms   "
              f"p95 {percentile(plain, 95):7.0f} ms   n={len(plain)}")
    if with_tools:
        print(f"  tool-calling p50 {percentile(with_tools, 50):7.0f} ms   "
              f"p95 {percentile(with_tools, 95):7.0f} ms   n={len(with_tools)}")
    if ttft:
        print(f"\n  LLM time-to-first-token   p50 {percentile(ttft, 50):7.0f} ms")
    if ttfb:
        print(f"  TTS time-to-first-byte    p50 {percentile(ttfb, 50):7.0f} ms")


if __name__ == "__main__":
    rooms = sys.argv[1:]
    files = (
        [LOG_DIR / f"{room}.jsonl" for room in rooms]
        if rooms
        else sorted(LOG_DIR.glob("*.jsonl"))
    )
    summarise([f for f in files if f.exists()])
