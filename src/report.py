"""Markdown report export helpers."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Iterable

DIRECT_REPLY_NOTE = "Direct reply: not researched or verified."
NO_EVIDENCE_NOTE = "Unverified: no evidence was found to support this answer."


def build_markdown_report(
    query: str,
    answer: str,
    mode: str,
    trace: Iterable[dict[str, str]] = (),
    attachment_names: Iterable[str] = (),
    note: str = "",
    sources: Iterable[str] = (),
) -> str:
    """Build a portable report from the answer and visible execution trace.

    ``note`` qualifies the answer, for example that it was not verified. ``sources``
    are the Markdown lines from ``src.sources.cited_sources``.
    """

    lines = [
        "# Research report",
        "",
        f"**Generated:** {datetime.now(timezone.utc).isoformat()}",
        f"**Mode:** {mode}",
        "",
        "## Question",
        "",
        query.strip(),
        "",
        "## Answer",
        "",
        answer.strip() or "_No answer was produced._",
        "",
    ]
    if note:
        lines.extend([f"> {note}", ""])
    source_lines = list(sources)
    if source_lines:
        lines.extend(["## Sources", "", *[f"- {source}" for source in source_lines], ""])
    names = list(attachment_names)
    if names:
        lines.extend(["## Task-scoped attachments", "", *[f"- `{name}`" for name in names], ""])
    trace_items = list(trace)
    if trace_items:
        lines.extend(["## Execution trace", ""])
        lines.extend(
            f"- **{item.get('node', 'step')}** -- {item.get('status', 'completed')}"
            for item in trace_items
        )
        lines.append("")
    return "\n".join(lines)
