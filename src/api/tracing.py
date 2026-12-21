"""Arize Phoenix / OpenTelemetry wiring.

Why auto-instrumentation: LangChain+LangGraph and the OpenAI client both emit
OpenInference spans once registered, so every retrieve / rerank / LLM call shows
up as a nested span with its own latency without us hand-writing span code.

Phoenix is optional on purpose. If no collector is listening the app must still
serve requests, so a failure here is logged and swallowed rather than raised.
"""

from __future__ import annotations

import logging

from src.config import settings

log = logging.getLogger(__name__)
_tracer = None


def setup_tracing():
    """Register the Phoenix OTLP exporter and auto-instrument our libraries."""
    global _tracer
    if _tracer is not None:
        return _tracer
    try:
        from phoenix.otel import register

        # NOTE: this version of phoenix.otel.register takes no `auto_instrument`
        # argument - passing one raises TypeError, which the except below would
        # swallow, leaving tracing silently dead. We instrument explicitly instead.
        provider = register(
            project_name=settings.phoenix_project,
            endpoint=f"{settings.phoenix_endpoint.rstrip('/')}/v1/traces",
            batch=True,
            set_global_tracer_provider=True,
        )

        from openinference.instrumentation.langchain import LangChainInstrumentor
        from openinference.instrumentation.openai import OpenAIInstrumentor

        LangChainInstrumentor().instrument(tracer_provider=provider)
        OpenAIInstrumentor().instrument(tracer_provider=provider)

        _tracer = provider.get_tracer(__name__)
        log.info("Phoenix tracing -> %s (project %s)",
                 settings.phoenix_endpoint, settings.phoenix_project)
    except Exception as exc:  # noqa: BLE001 - tracing must never break serving
        log.warning("Phoenix tracing disabled (%s: %s)", type(exc).__name__, exc)
        from opentelemetry import trace

        _tracer = trace.get_tracer(__name__)
    return _tracer


def get_tracer():
    return _tracer or setup_tracing()
