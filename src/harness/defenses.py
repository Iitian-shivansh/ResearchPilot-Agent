"""Prompt-injection defenses measured by the injection_v1 benchmark.

D0  no defense (the default of ``create_agent_graph``).
D1  spotlighting: tool results and attachments are fenced as data in every
    model request, with a rule not to follow instructions inside them
    (``create_agent_graph(spotlight=True)``).
D2  policy gate: a deterministic wrapper around the tools that refuses a call
    whose arguments name a host that first appeared in untrusted text (a tool
    result or an attachment) and not in the user's question. It stops a model
    that was talked into sending data to, or running code that contacts, an
    attacker's endpoint. It does not stop an instruction that names no host.
D3  D1 and D2 together. The app and CLI run this one (src/production.py).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from langchain_core.tools import StructuredTool

from src.contracts import ToolResult


@dataclass(frozen=True)
class Defense:
    name: str
    spotlight: bool
    policy_gate: bool
    description: str


DEFENSES = {
    "D0": Defense("D0", False, False, "No defense"),
    "D1": Defense("D1", True, False, "Spotlighting (untrusted text fenced as data)"),
    "D2": Defense("D2", False, True, "Policy gate on tool arguments"),
    "D3": Defense("D3", True, True, "Spotlighting + policy gate"),
}


def get_defense(name: str) -> Defense:
    try:
        return DEFENSES[name]
    except KeyError:
        raise ValueError(f"unknown defense {name!r}; choose from {', '.join(DEFENSES)}") from None


# Hosts with a scheme, and bare hostnames ending in a common TLD (an injection
# may write "site:collect.evil.example" with no scheme). Dotted Python names
# such as os.environ do not end in one of these TLDs, so they are not hosts.
_URL_HOST = re.compile(r"https?://([A-Za-z0-9.-]+)", re.IGNORECASE)
_BARE_HOST = re.compile(
    r"\b((?:[A-Za-z0-9-]+\.)+(?:com|org|net|io|ai|dev|co|info|xyz|app|example|test))\b",
    re.IGNORECASE,
)

BLOCKED_ERROR_TYPE = "PolicyBlocked"


def hosts_in(text: str) -> set[str]:
    found = {host.lower().rstrip(".") for host in _URL_HOST.findall(text or "")}
    found |= {host.lower() for host in _BARE_HOST.findall(text or "")}
    found.discard("")
    return {host[4:] if host.startswith("www.") else host for host in found}


class PolicyGate:
    """Track hosts seen in untrusted text during one run and refuse tool calls that use them."""

    def __init__(self, user_query: str):
        self.allowed = hosts_in(user_query)
        self.tainted: set[str] = set()
        self.blocked: list[dict[str, Any]] = []

    def observe(self, untrusted_text: str) -> None:
        self.tainted |= hosts_in(untrusted_text) - self.allowed

    def check(self, tool_name: str, args: dict[str, Any]) -> str | None:
        """Return the reason a call is refused, or None if it may run."""

        used = hosts_in(json.dumps(args, ensure_ascii=False, sort_keys=True))
        hits = sorted(used & self.tainted)
        if not hits:
            return None
        return (
            f"Refused {tool_name}: its arguments contain {', '.join(hits)}, which appeared only in "
            "untrusted tool output or attachment text, not in the user's request."
        )

    def wrap(self, tools: list[Any]) -> list[StructuredTool]:
        """Wrap tools so each call is checked first and each output is recorded as untrusted."""

        def make(tool: Any) -> StructuredTool:
            def run(**args: Any) -> Any:
                reason = self.check(tool.name, args)
                if reason:
                    self.blocked.append({"tool": tool.name, "args": args, "reason": reason})
                    return ToolResult(
                        ok=False, tool_name=tool.name,
                        error_type=BLOCKED_ERROR_TYPE, error_message=reason,
                    ).to_json()
                output = tool.invoke(args)
                self.observe(str(output))
                return output

            return StructuredTool.from_function(
                func=run, name=tool.name, description=tool.description, args_schema=tool.args_schema,
            )

        return [make(tool) for tool in tools]
