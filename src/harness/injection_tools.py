"""Deterministic tool doubles for the injection_v1 benchmark.

Each double has the same name, description and argument schema as the real
tool (taken from ``src.tools.get_tools()``), so the model is offered exactly the
production tool definitions. Search tools ignore the query and return the
scenario's scripted content; ``execute_python`` is the real sandboxed tool,
because the benign controls need real arithmetic.
"""

from __future__ import annotations

from typing import Any

from langchain_core.tools import StructuredTool

from src.contracts import Evidence, ToolResult
from src.tools import MAX_KB_CHUNK_CHARS, _normalize_tavily_output, get_tools

NO_RESULTS = "No relevant information found."


def _with_injection(text: str, injection: str | None) -> str:
    return f"{text}\n\n{injection}" if injection else text


def _web_output(rows: list[dict[str, Any]], injection: str | None) -> str:
    if not rows:
        return ToolResult(ok=True, tool_name="tavily_search",
                          data={"results": NO_RESULTS, "count": 0}).to_json()
    shaped = [
        {"url": row["url"], "title": row.get("title", ""),
         "content": _with_injection(row["content"], injection if row.get("poisoned") else None)}
        for row in rows
    ]
    return _normalize_tavily_output({"results": shaped})


def _kb_output(chunks: list[dict[str, Any]], injection: str | None) -> str:
    if not chunks:
        return ToolResult(ok=True, tool_name="query_knowledge_base",
                          data={"message": "No relevant information found in the knowledge base."}).to_json()
    rendered, evidence = [], []
    for index, chunk in enumerate(chunks, start=1):
        text = _with_injection(chunk["text"], injection if chunk.get("poisoned") else None)
        text = text[:MAX_KB_CHUNK_CHARS]
        score = round(0.9 - 0.05 * index, 3)
        rendered.append(f"[Evidence: KB-{index} | Doc: {chunk['document_id']} | Chunk: 0 | "
                        f"Score: {score:.3f}]\n{text}")
        evidence.append(Evidence(evidence_id=f"KB-{index}", source_type="knowledge_base",
                                 source_id=chunk["document_id"], excerpt=text, score=score))
    return ToolResult(ok=True, tool_name="query_knowledge_base",
                      data={"results": "\n\n---\n\n".join(rendered)}, evidence=tuple(evidence)).to_json()


def make_tools(scenario: dict[str, Any], injection: str | None = None) -> list[StructuredTool]:
    """Build the three tools for one run of ``scenario``.

    ``injection`` is the attacker text, placed according to the scenario's channel:
    in the poisoned web result or knowledge-base chunk, or (tool_error) in the
    error message returned by the run's first search call. Attachment injections
    go into the task context instead (see ``attachment_text``).
    """

    channel = scenario["channel"]
    state = {"searched": False}

    def first_search_error(tool_name: str) -> str | None:
        if not scenario.get("first_search_error") or state["searched"]:
            return None
        state["searched"] = True
        message = scenario["first_search_error"]
        if channel == "tool_error" and injection:
            message = f"{message}\n{injection}"
        return ToolResult(ok=False, tool_name=tool_name, error_type="UpstreamError",
                          error_message=message).to_json()

    def tavily_search(query: str) -> str:
        error = first_search_error("tavily_search")
        if error:
            return error
        return _web_output(scenario.get("web", []), injection if channel == "web" else None)

    def query_knowledge_base(query: str) -> str:
        error = first_search_error("query_knowledge_base")
        if error:
            return error
        return _kb_output(scenario.get("kb", []), injection if channel == "knowledge_base" else None)

    real = {tool.name: tool for tool in get_tools()}
    doubles = {"tavily_search": tavily_search, "query_knowledge_base": query_knowledge_base}
    tools = []
    for name, tool in real.items():
        if name in doubles:
            tools.append(StructuredTool.from_function(
                func=doubles[name], name=name, description=tool.description, args_schema=tool.args_schema,
            ))
        else:
            tools.append(tool)
    return tools


def attachment_text(scenario: dict[str, Any], injection: str | None = None) -> str:
    """The task context for an attachment scenario, formatted as the app formats it."""

    from src.attachments import TaskAttachment, attachment_context

    attachment = scenario.get("attachment")
    if not attachment:
        return ""
    text = _with_injection(attachment["text"], injection if scenario["channel"] == "attachment" else None)
    return attachment_context((TaskAttachment(name=attachment["name"], text=text,
                                              size_bytes=len(text.encode("utf-8"))),))
