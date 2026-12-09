"""Model providers used for recording.

Recording needs a live chat model; replay never does. Groq is the app's
default. Cerebras serves the same open-weight model (Qwen3.8 27B) through an
OpenAI-compatible API with a larger free allowance, so most cassettes are
recorded there. The agent classifies provider errors by HTTP status and SDK
class name, so both SDKs take the same retry and failure branches.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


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


def make_chat_model(provider: str | None, model: str | None = None):
    """Build a temperature-0 chat model for recording."""

    spec = get_provider(provider)
    model = model or spec.default_model
    if spec.name == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(model=model, temperature=0, timeout=REQUEST_TIMEOUT_SECONDS, max_retries=2)
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=model,
        base_url=spec.base_url,
        api_key=os.environ[spec.api_key_env],
        temperature=0,
        timeout=REQUEST_TIMEOUT_SECONDS,
        max_retries=2,
    )
