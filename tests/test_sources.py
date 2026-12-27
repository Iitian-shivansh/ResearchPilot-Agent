"""The source list must match the citations and be safe to render as Markdown."""

from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import streamlit as st
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

import src.production
from src.report import NO_EVIDENCE_NOTE
from src.sources import cited_sources

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def web(url, title=""):
    return {"source_type": "web", "source_id": url, "title": title, "excerpt": "text"}


REGISTRY = {
    "WEB-1": web("https://a.example/page", "First page"),
    "WEB-2": web("https://b.example/page", "Second page"),
    "KB-1": {"source_type": "knowledge_base", "source_id": "notes/plan_v2.md", "excerpt": "Launch is\nin May."},
    "CALC-1": {"source_type": "calculation", "source_id": "execute_python", "excerpt": "42\n"},
}


class TestCitedSources(TestCase):
    def test_only_cited_sources_in_citation_order_without_repeats(self):
        lines = cited_sources("B [WEB-2]. A [KB-1]. Again [WEB-2].", REGISTRY)
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0], "**WEB-2** [Second page](https://b.example/page) (b.example)")
        self.assertTrue(lines[1].startswith("**KB-1**"))

    def test_documents_and_calculations_show_what_was_retrieved(self):
        lines = cited_sources("[KB-1] [CALC-1]", REGISTRY)
        self.assertEqual(lines, ["**KB-1** notes/plan\\_v2.md: `Launch is in May.`",
                                 "**CALC-1** Python calculation: `42`"])

    def test_a_fact_at_the_end_of_a_full_chunk_is_shown(self):
        from src.agent import CRITIC_EXCERPT_CHARS

        item = {"source_type": "knowledge_base", "source_id": "a.md", "excerpt": "x" * (CRITIC_EXCERPT_CHARS - 4) + "FACT"}
        self.assertIn("FACT", cited_sources("[KB-1]", {"KB-1": item})[0])

    def test_sources_cited_by_url_or_lenticular_brackets(self):
        self.assertIn("WEB-1", cited_sources("See https://a.example/page.", REGISTRY)[0])
        self.assertIn("WEB-2", cited_sources("Fact\u3010WEB-2\u3011", REGISTRY)[0])

    def test_source_cited_with_a_typographic_hyphen_or_without_its_section(self):
        self.assertIn("WEB-2", cited_sources("Fact [WEB\u20112]", REGISTRY)[0])
        registry = {"WEB-1": web("https://a.example/rfc#section-7", "RFC")}
        self.assertIn("rfc#section-7", cited_sources("See https://a.example/rfc", registry)[0])
        self.assertEqual(cited_sources("See https://a.example/rfc#section-8", registry), [])

    def test_nothing_to_list(self):
        self.assertEqual(cited_sources("No citations.", REGISTRY), [])
        self.assertEqual(cited_sources("[WEB-9]", REGISTRY), [])
        self.assertEqual(cited_sources("[WEB-1]", None), [])

    def test_hostile_title_cannot_add_links_images_or_html(self):
        title = "x](https://evil.example) ![p](https://evil.example/t.png) <img src=y>"
        line = cited_sources("[WEB-1]", {"WEB-1": web("https://a.example/", title)})[0]
        self.assertEqual(line.replace("\\]", "").count("]("), 1)  # only our own link
        self.assertTrue(line.endswith("](https://a.example/) (a.example)"))
        self.assertNotIn(" ![", line)
        self.assertNotIn(" <img", line)

    def test_url_cannot_close_the_link_and_other_schemes_are_not_linked(self):
        line = cited_sources("[WEB-1]", {"WEB-1": web("https://a.example/w_(x)?q=1#s", "T")})[0]
        self.assertIn("(https://a.example/w_%28x%29?q=1#s)", line)
        line = cited_sources("[WEB-1]", {"WEB-1": web("javascript:alert(1)", "T")})[0]
        self.assertNotIn("](", line)

    def test_excerpt_cannot_leave_its_code_span(self):
        item = {"source_type": "knowledge_base", "source_id": "a.md", "excerpt": "`[x](https://evil.example)`" + "y" * 5000}
        line = cited_sources("[KB-1]", {"KB-1": item})[0]
        self.assertEqual(line.count("`"), 2)
        self.assertLess(len(line), 1600)


class FakeGraph:
    def __init__(self, status="completed"):
        self.status, self.inputs = status, []

    def stream(self, state):
        self.inputs.append(state)
        yield {"executor": {"run_status": "executing", "evidence_registry": REGISTRY,
                            "messages": [AIMessage(content="Answer [WEB-1].")]}}
        yield {"critic": {"run_status": self.status, "critic_status": "approved"}}


class TestAppShowsSources(TestCase):
    def ask(self, graph, *questions):
        st.cache_resource.clear()
        with patch.object(src.production, "load_components", return_value=(None, [])), \
                patch.object(src.production, "build_run_graph", return_value=graph):
            app = AppTest.from_file(APP, default_timeout=30)
            app.run()
            for question in questions:
                app.chat_input[0].set_value(question).run()
        st.cache_resource.clear()
        self.assertFalse(app.exception)
        return app

    def test_sources_are_shown_and_not_sent_back_to_the_model(self):
        graph = FakeGraph()
        app = self.ask(graph, "First question?", "Second question?")
        self.assertEqual([e.label for e in app.expander if e.label.startswith("Sources")], ["Sources (1)"] * 2)
        self.assertIn("- **WEB-1** [First page](https://a.example/page) (a.example)", [m.value for m in app.markdown])
        self.assertEqual([m.content for m in graph.inputs[1]["messages"]],
                         ["First question?", "Answer [WEB-1].", "Second question?"])

    def test_answer_without_evidence_is_shown_as_unverified(self):
        app = self.ask(FakeGraph("completed_without_evidence"), "Question?")
        self.assertIn("Answer [WEB-1].", [m.value for m in app.markdown])
        self.assertIn(NO_EVIDENCE_NOTE, [c.value for c in app.caption])
        self.assertEqual(app.session_state.last_result["note"], NO_EVIDENCE_NOTE)
        self.assertFalse(app.error)

    def test_no_sources_for_an_unverified_answer(self):
        app = self.ask(FakeGraph("critic_rejected"), "Question?")
        self.assertFalse([e for e in app.expander if e.label.startswith("Sources")])
        self.assertEqual(app.session_state.last_result["sources"], [])
