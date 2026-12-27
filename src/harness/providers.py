"""Model providers used for recording.

Recording needs a live chat model; replay never does. Groq is the app's
default. Cerebras serves the same open-weight model (Qwen3.8 27B) through an
OpenAI-compatible API with a larger free allowance, so most cassettes are
recorded there. The agent classifies provider errors by HTTP status and SDK
class name, so both SDKs take the same retry and failure branches.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Provider:
    name: str
    api_key_env: str
    default_model: str
    base_url: str | None = None


PROVIDERS = {
    "groq": Provider("groq", "GROQ_API_KEY", "qwen/qwen3.8-27b"),
    "cerebras": Provider("cerebras", "CEREBRAS_API_KEY", "qwen-3.8-27b", "https://api.cerebras.ai/v1"),
}
DEFAULT_PROVIDER = "groq"
# A bounded timeout stops one hung request from stalling a recording for minutes.
REQUEST_TIMEOUT_SECONDS = 120


def get_provider(name: str | None) -> Provider:
    try:
        return PROVIDERS[name or DEFAULT_PROVIDER]
    except KeyError:
        raise ValueError(f"unknown provider {name!r}; choose from {', '.join(PROVIDERS)}") from None


def model_label(provider: str | None, model: str | None = None) -> str:
    """Name recorded in cassettes and reports, e.g. ``cerebras:qwen-3.8-27b``."""

    spec = get_provider(provider)
    return f"{spec.name}:{model or spec.default_model}"


class Pacer:
    """Spaces calls evenly, at most ``rpm`` a minute (on average, if it is a fraction)."""

    MARGIN = 1.05  # network delay can bring two requests closer together at the provider

    def __init__(self, rpm: float, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        self.interval = 60 / rpm * self.MARGIN
        self._clock, self._sleep = clock, sleep
        self._next: float | None = None

    def wait(self) -> None:
        now = self._clock()
        if self._next is not None and now < self._next:
            self._sleep(self._next - now)
            now = max(self._clock(), self._next)
        self._next = now + self.interval


class PacedModel:
    """A chat model whose recorder must call ``pace`` before each request.

    Pacing is separate from ``invoke`` so that waiting is not recorded as model latency.
    """

    def __init__(self, inner: Any, pace: Callable[[], None]):
        self.inner, self.pace = inner, pace

    def bind_tools(self, tools: list[Any], **kwargs: Any) -> "PacedModel":
        return PacedModel(self.inner.bind_tools(tools, **kwargs), self.pace)

    def invoke(self, messages: list[Any], *args: Any, **kwargs: Any) -> Any:
        return self.inner.invoke(messages, *args, **kwargs)


def make_chat_model(provider: str | None, model: str | None = None, max_retries: int = 2):
    """Build a temperature-0 chat model for recording."""

    spec = get_provider(provider)
    model = model or spec.default_model
    if spec.name == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(model=model, temperature=0, timeout=REQUEST_TIMEOUT_SECONDS, max_retries=max_retries)
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=model,
        base_url=spec.base_url,
        api_key=os.environ[spec.api_key_env],
        temperature=0,
        timeout=REQUEST_TIMEOUT_SECONDS,
        max_retries=max_retries,
    )
