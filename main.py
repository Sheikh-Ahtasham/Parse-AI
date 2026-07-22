"""Run the Luma Bistro reservation agent.

    python main.py console   talk to it in the terminal, no LiveKit room needed
    python main.py dev       join a LiveKit room (use the Agents Playground)
    python main.py start     production worker

OpenTelemetry exporters are switched off before livekit is imported. The SDK
wires up OTLP export at import time and, with no collector listening, retries
noisily for the life of the process.
"""

from __future__ import annotations

import os

os.environ.setdefault("OTEL_TRACES_EXPORTER", "none")
os.environ.setdefault("OTEL_LOGS_EXPORTER", "none")
os.environ.setdefault("OTEL_METRICS_EXPORTER", "none")

from dotenv import load_dotenv

load_dotenv()

from livekit import agents  # noqa: E402

from luma_agent.worker import pre_register_plugins, worker_options  # noqa: E402

if __name__ == "__main__":
    pre_register_plugins()
    agents.cli.run_app(worker_options())
