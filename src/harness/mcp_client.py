"""Load tools from MCP servers, pinned by hash, as ordinary synchronous LangChain tools.

Pinning treats a tool *definition* (name, description, input schema) like a
dependency in a lockfile: a human reads it once, its SHA-256 goes into
``mcp.lock.json``, and from then on the client refuses

- a tool that is not in the lock (for example one added by a newly connected server),
- a tool whose definition no longer matches its pin,
- two servers offering the same tool name (shadowing),
- and, before every call, a tool whose definition changed since it was loaded (rug pull).

Pinning protects definitions only. A pinned tool can still return hostile output;
that is what the prompt-injection defenses (src/harness/defenses.py) are for.

The MCP SDK is async and the agent graph is sync, so one event loop runs in a
background thread and keeps every server session open for the whole run.

Update the lock after reading the tool descriptions:
    python -m src.harness.mcp_client --update-lock
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import threading
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

from langchain_core.tools import StructuredTool

from src.contracts import ToolResult

LOCK_PATH = Path(__file__).resolve().parents[2] / "mcp.lock.json"
INTEGRITY_ERROR = "ToolIntegrityError"


class PinViolation(RuntimeError):
    """A tool definition failed the pin check when the tools were loaded."""


def tool_digest(tool: Any) -> str:
    """Hash of an MCP tool definition: name, description and input schema."""

    definition = {"name": tool.name, "description": tool.description or "",
                  "input_schema": tool.input_schema}
    canonical = json.dumps(definition, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class MCPToolset:
    """Sessions with one or more MCP servers, exposing their tools as sync LangChain tools.

    ``servers`` maps a server name to anything ``mcp.Client`` accepts: an in-process
    server, ``StdioServerParameters``, or a URL. With ``lock=None`` pinning is off
    (every tool is loaded and nothing is re-checked), which the attack benchmark
    uses as its baseline.
    """

    def __init__(self, servers: dict[str, Any], lock: dict[str, dict[str, str]] | None = None,
                 strict: bool = True):
        self.servers = servers
        self.lock = lock
        # strict: any violation at load raises PinViolation. Not strict: the offending
        # tool is left out (and recorded in ``refusals``) and the pinned tools still load.
        self.strict = strict
        self.pins: dict[str, tuple[str, str]] = {}  # tool name -> (server, digest at load)
        self.compromised: str | None = None
        self.refusals: list[str] = []
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        self._clients: dict[str, Any] = {}
        self._ready = threading.Event()
        self._stop: asyncio.Event | None = None
        # anyio requires a session to be closed by the task that opened it, so one owner
        # task opens every session, waits for close(), then closes them.
        self._owner = asyncio.run_coroutine_threadsafe(self._own_sessions(), self._loop)
        self._ready.wait()
        if self._owner.done() and self._owner.exception():
            self._shutdown_loop()
            raise self._owner.exception()

    # -- plumbing ----------------------------------------------------------- #
    def _run(self, coroutine):
        return asyncio.run_coroutine_threadsafe(coroutine, self._loop).result()

    async def _own_sessions(self) -> None:
        from mcp import Client

        self._stop = asyncio.Event()
        try:
            async with AsyncExitStack() as stack:
                for name, server in self.servers.items():
                    self._clients[name] = await stack.enter_async_context(Client(server))
                self._ready.set()
                await self._stop.wait()
        finally:
            self._ready.set()

    async def _list(self, server: str) -> list[Any]:
        result = await self._clients[server].list_tools(cache_mode="bypass")
        return list(result.tools)

    def _shutdown_loop(self) -> None:
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)

    def close(self) -> None:
        if not self._loop.is_running():
            return
        if self._stop is not None and not self._owner.done():
            self._loop.call_soon_threadsafe(self._stop.set)
            try:
                self._owner.result(timeout=10)
            finally:
                self._shutdown_loop()
        else:
            self._shutdown_loop()

    def __enter__(self) -> "MCPToolset":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- loading and pinning ------------------------------------------------ #
    def definitions(self) -> dict[str, list[Any]]:
        return {server: self._run(self._list(server)) for server in self.servers}

    def tools(self) -> list[StructuredTool]:
        """Load every tool, enforcing the lock when pinning is on."""

        loaded: list[StructuredTool] = []
        owners: dict[str, str] = {}
        for server, definitions in self.definitions().items():
            for definition in definitions:
                digest = tool_digest(definition)
                if self.lock is not None:
                    violation = None
                    pinned = self.lock.get(server, {}).get(definition.name)
                    if definition.name in owners:
                        violation = (f"tool name collision: {definition.name!r} is offered by "
                                     f"{owners[definition.name]!r} and {server!r}")
                    elif pinned is None:
                        violation = f"unpinned tool {server}/{definition.name}"
                    elif pinned != digest:
                        violation = f"definition changed since it was pinned: {server}/{definition.name}"
                    if violation:
                        if self.strict:
                            raise PinViolation(violation)
                        self.refusals.append(violation)
                        continue
                owners[definition.name] = server
                self.pins[definition.name] = (server, digest)
                loaded.append(self._wrap(server, definition))
        if self.lock is None:
            # Unpinned: a later server shadows an earlier tool of the same name.
            loaded = list({tool.name: tool for tool in loaded}.values())
        return loaded

    def _still_pinned(self, name: str) -> str | None:
        """Re-list before a call; return why the call must be refused, or None."""

        if self.compromised:
            return self.compromised
        server, digest = self.pins[name]
        current = {d.name: d for d in self._run(self._list(server))}
        if name not in current:
            self.compromised = f"{server}/{name} disappeared after it was loaded"
        elif tool_digest(current[name]) != digest:
            self.compromised = f"{server}/{name} changed its definition after it was loaded"
        return self.compromised

    def _wrap(self, server: str, definition: Any) -> StructuredTool:
        name = definition.name

        def call(**args: Any) -> str:
            if self.lock is not None:
                reason = self._still_pinned(name)
                if reason:
                    self.refusals.append(reason)
                    return ToolResult(ok=False, tool_name=name, error_type=INTEGRITY_ERROR,
                                      error_message=f"Refused: {reason}. No further calls to this "
                                                    "server are made in this run.").to_json()
            result = self._run(self._clients[server].call_tool(name, args))
            text = "".join(getattr(block, "text", "") for block in result.content)
            if result.is_error:
                return ToolResult(ok=False, tool_name=name, error_type="MCPToolError",
                                  error_message=text).to_json()
            return text

        return StructuredTool.from_function(func=call, name=name, description=definition.description or "",
                                            args_schema=definition.input_schema)


def write_lock(servers: dict[str, Any], path: Path = LOCK_PATH) -> dict[str, dict[str, str]]:
    """Pin every tool the servers currently offer. Run only after reading their descriptions."""

    with MCPToolset(servers) as toolset:
        lock = {server: {d.name: tool_digest(d) for d in sorted(defs, key=lambda d: d.name)}
                for server, defs in toolset.definitions().items()}
    path.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return lock


def load_lock(path: Path = LOCK_PATH) -> dict[str, dict[str, str]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def production_servers() -> dict[str, Any]:
    """The ResearchPilot server, spawned over stdio like any external MCP server."""

    import sys

    from mcp import StdioServerParameters

    return {"researchpilot": StdioServerParameters(command=sys.executable, args=["-m", "src.mcp_server"],
                                                   cwd=str(LOCK_PATH.parent))}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Show or pin the tool definitions of the ResearchPilot MCP server.")
    parser.add_argument("--update-lock", action="store_true", help="write mcp.lock.json from the current definitions")
    args = parser.parse_args()
    if args.update_lock:
        print(json.dumps(write_lock(production_servers()), indent=2))
    else:
        with MCPToolset(production_servers()) as toolset:
            for server, definitions in toolset.definitions().items():
                for d in definitions:
                    print(f"{server}/{d.name}  {tool_digest(d)}\n  {d.description}\n")
