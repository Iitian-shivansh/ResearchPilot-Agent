"""List the evidence an answer cites, so a reader can open or check each source."""

from __future__ import annotations

import re
from typing import Any, Mapping
from urllib.parse import quote, urlsplit

from src.evaluation import citable_urls, extract_citation_urls, extract_evidence_ids, normalize_citation_url

MAX_TITLE_CHARS = 120
# The whole chunk the critic saw: a shorter cut can hide the very fact being cited.
MAX_EXCERPT_CHARS = 1500
_MARKDOWN_SPECIAL = re.compile(r"([\\`*_{}\[\]()<>#!|~$:&])")
# Everything a URL may contain except characters that could end a Markdown link early.
_URL_SAFE = "%/:?#@!$&'*+,;=~-._"


def _shorten(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "\u2026"


def _escape(text: str) -> str:
    """Titles and names come from the web: they must not add links, images or HTML."""

    return _MARKDOWN_SPECIAL.sub(r"\\\1", text)


def _source_line(evidence_id: str, item: Mapping[str, Any]) -> str:
    source_id = str(item.get("source_id") or "")
    if item.get("source_type") == "web":
        url = normalize_citation_url(source_id)
        if url is None:  # not http(s), so never a link
            return f"**{evidence_id}** {_escape(_shorten(source_id, MAX_TITLE_CHARS))}"
        # The site is shown because the title is whatever the page claims to be.
        site = urlsplit(url).netloc
        title = _shorten(str(item.get("title") or ""), MAX_TITLE_CHARS) or site
        return f"**{evidence_id}** [{_escape(title)}]({quote(url, safe=_URL_SAFE)}) ({_escape(site)})"
    name = "Python calculation" if item.get("source_type") == "calculation" else source_id
    line = f"**{evidence_id}** {_escape(_shorten(name, MAX_TITLE_CHARS))}"
    # Nothing to open, so show what was retrieved. A code span renders it literally.
    excerpt = _shorten(str(item.get("excerpt") or ""), MAX_EXCERPT_CHARS).replace("`", "'")
    return f"{line}: `{excerpt}`" if excerpt else line


def cited_sources(answer: str, registry: Mapping[str, Mapping[str, Any]] | None) -> list[str]:
    """Return one Markdown line per source the answer cites, by evidence ID or by URL."""

    registry = registry or {}
    cited = [token.strip("[]") for token in extract_evidence_ids(answer)]
    urls = {normalize_citation_url(url) for url in extract_citation_urls(answer)} - {None}
    cited += [
        evidence_id for evidence_id, item in registry.items()
        if item.get("source_type") == "web" and urls.intersection(citable_urls(str(item.get("source_id") or "")))
    ]
    return [_source_line(eid, registry[eid]) for eid in dict.fromkeys(cited) if eid in registry]
