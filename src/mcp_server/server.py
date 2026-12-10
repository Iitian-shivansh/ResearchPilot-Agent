"""Expose ResearchPilot tools over the Model Context Protocol.

``build_server`` turns any list of LangChain tools into an MCP server with the
same tool names and descriptions, so the agent's evidence registry, the policy
gate and the graders, which all key on tool names, work unchanged over MCP. Tests
and the benchmarks build servers from deterministic doubles; ``python -m
src.mcp_server`` serves the production tools over stdio.
"""

from __future__ import annotations

import inspect
from typing import Any

from mcp.server.mcpserver import MCPServer


def _as_function(tool: Any):
    """A plain function with the tool's parameters, which MCPServer can introspect."""

    schema = tool.args_schema.model_json_schema() if hasattr(tool.args_schema, "model_json_schema") \
        else dict(tool.args_schema or {})
    properties = schema.get("properties", {})
    required = set(schema.get("required", ()))
    parameters = [
        inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, annotation=str,
                          default=inspect.Parameter.empty if name in required else "")
        for name in properties
    ]

    def call(**kwargs: Any) -> str:
        return str(tool.invoke(kwargs))

    call.__name__ = tool.name
    call.__signature__ = inspect.Signature(parameters, return_annotation=str)
    call.__annotations__ = {name: str for name in properties} | {"return": str}
    return call


def build_server(tools: list[Any], name: str = "researchpilot") -> MCPServer:
    server = MCPServer(name)
    for tool in tools:
        server.add_tool(_as_function(tool), name=tool.name, description=tool.description,
                        structured_output=False)
    return server
