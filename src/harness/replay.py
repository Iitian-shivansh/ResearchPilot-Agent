"""Record real model and tool I/O once, then replay it through the real graph.

Recording wraps the production model and tools and writes every interaction to
a cassette (JSON). Replay swaps in wrappers that answer from the cassette, so
the real LangGraph graph runs deterministically with no network and no keys.

Replay fails closed: any request the recording never saw (a changed prompt,
tool definition, question or graph path) raises ``CassetteMismatch`` instead of
returning a plausible answer, and a run that stops early is also a mismatch.

Model calls are strictly sequential in this graph, so they are replayed in
order and each is checked against a fingerprint of its request. Tool calls are
matched by (tool name, arguments) instead of order, because LangGraph's
ToolNode may execute several calls from one model turn concurrently.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

import groq
import httpx
from langchain_core.messages import messages_from_dict, messages_to_dict
from langchain_core.tools import StructuredTool
from langchain_core.utils.function_calling import convert_to_openai_tool

CASSETTE_SCHEMA_VERSION = "1.0"

# Values of these variables are replaced before anything is written to disk.
SECRET_ENV_VARS = (
    "GROQ_API_KEY",
    "CEREBRAS_API_KEY",
    "TAVILY_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "QDRANT_API_KEY",
    "QDRANT_URL",
    "LANGSMITH_API_KEY",
)
_MIN_SECRET_LENGTH = 8
# Account identifiers that providers echo in error messages (e.g. Groq rate-limit
# errors name the organisation). Not secrets, but they identify the account.
_ACCOUNT_ID_PATTERNS = (re.compile(r"\borg_[A-Za-z0-9]{8,}"),)


class CassetteMismatch(BaseException):
    """Replay saw behaviour the recording does not contain. Re-record the case.

    Deliberately a BaseException, like KeyboardInterrupt: every graph node and
    LangGraph's ToolNode catch ``Exception`` and turn it into a failure status,
    which would disguise drift as an ordinary failed run. This must abort the
    run instead.
    """


class ReplayedProviderError(Exception):
    """Stand-in for a recorded provider error whose class cannot be rebuilt."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


# --------------------------------------------------------------------------- #
# Fingerprints
# --------------------------------------------------------------------------- #

def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _content_text(content: Any) -> str:
    return content if isinstance(content, str) else _canonical_json(content)


def fingerprint(messages: list[Any]) -> str:
    """Stable hash of what the model was asked.

    Message IDs and tool-call IDs are excluded: they are random at record time,
    and on replay they come from the cassette anyway.
    """

    canon = []
    for message in messages:
        if isinstance(message, dict):
            role, content, calls, name = message.get("role"), message.get("content"), [], None
        else:
            role = getattr(message, "type", None)
            content = getattr(message, "content", None)
            name = getattr(message, "name", None) if role == "tool" else None
            calls = [
                [call.get("name"), _canonical_json(call.get("args", {}))]
                for call in (getattr(message, "tool_calls", None) or [])
            ]
        canon.append([role, name, _content_text(content), calls])
    return "sha256:" + hashlib.sha256(_canonical_json(canon).encode("utf-8")).hexdigest()


def tools_digest(tools: list[Any]) -> str:
    """Hash of the tool definitions the model is shown (name, description, schema)."""

    specs = sorted(
        (convert_to_openai_tool(tool) for tool in tools),
        key=lambda spec: spec.get("function", {}).get("name", ""),
    )
    return "sha256:" + hashlib.sha256(_canonical_json(specs).encode("utf-8")).hexdigest()


def _canonical_args(args: Any) -> Any:
    return json.loads(_canonical_json(args or {}))


# --------------------------------------------------------------------------- #
# Secret scrubbing
# --------------------------------------------------------------------------- #

def scrub(value: Any) -> Any:
    """Replace configured secret values anywhere inside a JSON-like value."""

    secrets = [
        (name, os.environ[name])
        for name in SECRET_ENV_VARS
        if len(os.environ.get(name, "")) >= _MIN_SECRET_LENGTH
    ]

    def walk(item: Any) -> Any:
        if isinstance(item, str):
            for name, secret in secrets:
                item = item.replace(secret, f"<{name}>")
            for pattern in _ACCOUNT_ID_PATTERNS:
                item = pattern.sub("org_<redacted>", item)
            return item
        if isinstance(item, list):
            return [walk(element) for element in item]
        if isinstance(item, dict):
            return {walk(key): walk(element) for key, element in item.items()}
        return item

    return walk(value)


# --------------------------------------------------------------------------- #
# Provider errors
# --------------------------------------------------------------------------- #

_STATUS_ERRORS = {
    cls.__name__: cls
    for cls in (
        groq.BadRequestError,
        groq.AuthenticationError,
        groq.PermissionDeniedError,
        groq.NotFoundError,
        groq.RateLimitError,
        groq.InternalServerError,
    )
}
_REQUEST_ERRORS = {cls.__name__: cls for cls in (groq.APIConnectionError, groq.APITimeoutError)}
_REPLAY_REQUEST = httpx.Request("POST", "https://replay.invalid/chat/completions")


def _serialize_error(error: Exception) -> dict[str, Any]:
    return {
        "type": type(error).__name__,
        "status_code": getattr(error, "status_code", None),
        "message": str(scrub(str(error))),
    }


def _rebuild_error(entry: dict[str, Any]) -> Exception:
    """Recreate a recorded error so the graph takes the same retry/failure branch."""

    name, message = entry.get("type", ""), entry.get("message", "")
    if name in _STATUS_ERRORS:
        status = int(entry.get("status_code") or 500)
        return _STATUS_ERRORS[name](
            message, response=httpx.Response(status, request=_REPLAY_REQUEST), body=None
        )
    if name in _REQUEST_ERRORS:
        return _REQUEST_ERRORS[name](request=_REPLAY_REQUEST)
    return ReplayedProviderError(f"{name}: {message}", entry.get("status_code"))


# --------------------------------------------------------------------------- #
# Cassette
# --------------------------------------------------------------------------- #

class Cassette:
    """Ordered model interactions plus a pool of tool interactions for one run."""

    def __init__(self, mode: str, meta: dict[str, Any] | None = None,
                 llm_calls: list[dict] | None = None, tool_calls: list[dict] | None = None):
        if mode not in {"record", "replay"}:
            raise ValueError(f"unknown cassette mode {mode!r}")
        self.mode = mode
        self.meta = dict(meta or {})
        self.llm_calls = list(llm_calls or [])
        self.tool_calls = list(tool_calls or [])
        self._llm_cursor = 0
        self._tool_used = [False] * len(self.tool_calls)
        self._lock = threading.Lock()

    @classmethod
    def for_recording(cls, **meta: Any) -> "Cassette":
        return cls("record", {"schema_version": CASSETTE_SCHEMA_VERSION, **meta})

    @classmethod
    def load(cls, path: str | Path) -> "Cassette":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("schema_version") != CASSETTE_SCHEMA_VERSION:
            raise CassetteMismatch(
                f"{path}: cassette schema {payload.get('schema_version')!r}, "
                f"expected {CASSETTE_SCHEMA_VERSION!r}"
            )
        meta = {k: v for k, v in payload.items() if k not in {"llm_calls", "tool_calls"}}
        return cls("replay", meta, payload.get("llm_calls"), payload.get("tool_calls"))

    def save(self, path: str | Path) -> None:
        payload = {**self.meta, "llm_calls": self.llm_calls, "tool_calls": self.tool_calls}
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Replace in one step, so an interrupted save cannot damage the existing recording.
        partial = path.with_name(path.name + ".tmp")
        partial.write_text(
            json.dumps(scrub(payload), ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        os.replace(partial, path)

    # -- recording ---------------------------------------------------------- #
    def add_llm(self, entry: dict[str, Any]) -> None:
        with self._lock:
            self.llm_calls.append(entry)

    def add_tool(self, entry: dict[str, Any]) -> None:
        with self._lock:
            self.tool_calls.append(entry)

    # -- replay ------------------------------------------------------------- #
    def next_llm(self, channel: str, request_fingerprint: str) -> dict[str, Any]:
        with self._lock:
            index = self._llm_cursor
            if index >= len(self.llm_calls):
                raise CassetteMismatch(
                    f"model call #{index} ({channel}) was never recorded "
                    f"({len(self.llm_calls)} recorded)"
                )
            entry = self.llm_calls[index]
            self._llm_cursor += 1
        if entry.get("channel") != channel:
            raise CassetteMismatch(
                f"model call #{index}: recorded channel {entry.get('channel')!r}, got {channel!r}"
            )
        if entry.get("fingerprint") != request_fingerprint:
            raise CassetteMismatch(
                f"model call #{index} ({channel}): the request differs from the recording "
                "(prompt, history or graph path changed)"
            )
        return entry

    def take_tool(self, name: str, args: Any) -> dict[str, Any]:
        wanted = _canonical_args(args)
        with self._lock:
            for index, entry in enumerate(self.tool_calls):
                if self._tool_used[index]:
                    continue
                if entry.get("name") == name and _canonical_args(entry.get("args")) == wanted:
                    self._tool_used[index] = True
                    return entry
        raise CassetteMismatch(f"tool call {name}({_canonical_json(wanted)}) was never recorded")

    def check_tools(self, digest: str) -> None:
        recorded = self.meta.get("tools_digest")
        if recorded and recorded != digest:
            raise CassetteMismatch("tool definitions changed since recording")

    def assert_exhausted(self) -> None:
        """A run that stops before using every recorded interaction is also drift."""

        if self.mode != "replay":
            return
        unused_llm = len(self.llm_calls) - self._llm_cursor
        unused_tools = self._tool_used.count(False)
        if unused_llm or unused_tools:
            raise CassetteMismatch(
                f"run ended with {unused_llm} model and {unused_tools} tool interactions unused"
            )

    # -- telemetry from the recording --------------------------------------- #
    def usage(self) -> dict[str, int]:
        totals = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        for entry in self.llm_calls:
            for key in totals:
                totals[key] += int((entry.get("usage") or {}).get(key, 0) or 0)
        return totals

    def recorded_latency_ms(self) -> float:
        """Sum of recorded model and tool latencies (concurrent tools are counted in full)."""

        return round(
            sum(float(e.get("latency_ms") or 0) for e in self.llm_calls + self.tool_calls), 1
        )


# --------------------------------------------------------------------------- #
# Model wrappers
# --------------------------------------------------------------------------- #

def _usage_of(response: Any) -> dict[str, int]:
    usage = getattr(response, "usage_metadata", None) or {}
    return {key: int(usage.get(key, 0) or 0) for key in ("input_tokens", "output_tokens", "total_tokens")}


class RecordingLLM:
    """Pass-through model wrapper that writes each call to the cassette."""

    def __init__(self, inner: Any, cassette: Cassette, channel: str = "plain"):
        self.inner, self.cassette, self.channel = inner, cassette, channel

    def bind_tools(self, tools: list[Any], **kwargs: Any) -> "RecordingLLM":
        self.cassette.meta["tools_digest"] = tools_digest(tools)
        return RecordingLLM(self.inner.bind_tools(tools, **kwargs), self.cassette, "tools")

    def invoke(self, messages: list[Any], *args: Any, **kwargs: Any) -> Any:
        request = fingerprint(messages)
        pace = getattr(self.inner, "pace", None)
        if pace:  # wait for the provider's rate limit before the latency clock starts
            pace()
        started = time.perf_counter()
        try:
            response = self.inner.invoke(messages, *args, **kwargs)
        except Exception as error:
            self.cassette.add_llm({
                "channel": self.channel, "fingerprint": request,
                "error": _serialize_error(error),
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            })
            raise
        self.cassette.add_llm({
            "channel": self.channel, "fingerprint": request,
            "response": messages_to_dict([response])[0],
            "usage": _usage_of(response),
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        })
        return response


class ReplayLLM:
    """Model stand-in that answers only from the cassette."""

    def __init__(self, cassette: Cassette, channel: str = "plain"):
        self.cassette, self.channel = cassette, channel

    def bind_tools(self, tools: list[Any], **kwargs: Any) -> "ReplayLLM":
        self.cassette.check_tools(tools_digest(tools))
        return ReplayLLM(self.cassette, "tools")

    def invoke(self, messages: list[Any], *args: Any, **kwargs: Any) -> Any:
        entry = self.cassette.next_llm(self.channel, fingerprint(messages))
        if "error" in entry:
            raise _rebuild_error(entry["error"])
        return messages_from_dict([entry["response"]])[0]


# --------------------------------------------------------------------------- #
# Tool wrappers
# --------------------------------------------------------------------------- #

def wrap_tools(tools: list[Any], cassette: Cassette) -> list[StructuredTool]:
    """Wrap tools for recording or replay, keeping name, description and schema.

    In replay mode the wrapped tool is never called; its definition is still
    needed so the graph binds exactly the tool specs the model saw when recorded.
    """

    def make(tool: Any) -> StructuredTool:
        def run(**args: Any) -> Any:
            if cassette.mode == "replay":
                return cassette.take_tool(tool.name, args)["output"]
            started = time.perf_counter()
            output = tool.invoke(args)
            cassette.add_tool({
                "name": tool.name, "args": _canonical_args(args), "output": output,
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            })
            return output

        return StructuredTool.from_function(
            func=run, name=tool.name, description=tool.description, args_schema=tool.args_schema,
        )

    return [make(tool) for tool in tools]
