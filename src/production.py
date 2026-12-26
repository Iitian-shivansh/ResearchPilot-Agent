"""Build the agent the app and CLI run: the graph plus the prompt-injection defenses.

This is defense D3 from the injection_v1 benchmark, applied to real tools:

- spotlighting: tool results and attachments are fenced as data in every request;
- the policy gate: a tool call naming a host seen only in untrusted text is refused.

``create_agent_graph`` leaves both off by default because the benchmarks measure
each configuration separately.
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AnyMessage

from src.agent import DEFAULT_MODEL, create_agent_graph
from src.harness.defenses import PolicyGate


def load_components() -> tuple[Any, list[Any]]:
    """Create the model client and tools. Slow (over a second) and stateless: build once and share."""

    from langchain_groq import ChatGroq

    from src.tools import get_tools

    return ChatGroq(model=DEFAULT_MODEL, temperature=0), get_tools()


def build_run_graph(llm: Any, tools: list[Any], messages: list[AnyMessage], context: str = ""):
    """Return a defended graph for one run.

    Never cache the result: the gate remembers which hosts this conversation's untrusted
    text mentioned, so sharing it would leak that state between users.

    Hosts the user typed in any turn are allowed. Earlier answers are untrusted, because
    they were written from tool output and may repeat a host an attacker planted there.
    """

    gate = PolicyGate("\n".join(str(m.content) for m in messages if m.type == "human"))
    gate.observe(context)
    for message in messages:
        if message.type != "human":
            gate.observe(str(message.content))
    return create_agent_graph(llm=llm, tools=gate.wrap(tools), spotlight=True)
