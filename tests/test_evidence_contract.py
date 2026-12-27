"""Evidence labels, tool budget, critic parsing and answers that rest on no evidence."""

import json
import re
from unittest import TestCase

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from src.agent import _citation_status, _register_tool_evidence, create_agent_graph
from src.contracts import parse_critic_decision
from src.tools import _normalize_tavily_output

APPROVE = AIMessage(content='{"decision":"approved","feedback":""}')
PLAN = AIMessage(content="1. Answer")
LABEL = re.compile(r"\[Evidence: ([A-Z]+-\d+) \| URL: (\S+)\]")


class ScriptedLLM:
    def __init__(self, *responses):
        self.responses, self.requests = list(responses), []

    def bind_tools(self, tools, **kwargs):
        return self

    def invoke(self, messages, *args, **kwargs):
        self.requests.append(list(messages))
        return self.responses.pop(0)


def calls(*queries):
    return AIMessage(content="", tool_calls=[
        {"name": "tavily_search", "args": {"query": q}, "id": f"call-{q}"} for q in queries
    ])


def search_tool(executed, found=True):
    @tool
    def tavily_search(query: str) -> str:
        """Search."""
        executed.append(query)
        rows = [{"url": f"https://{query}.example/{i}", "content": f"{query} {i}"} for i in (1, 2)]
        return _normalize_tavily_output(rows if found else [])

    return tavily_search


def run(llm, *, found=True, mode="Deep", **state):
    executed = []
    graph = create_agent_graph(llm=llm, tools=[search_tool(executed, found)], rate_limit_delay=0)
    return graph.invoke({"messages": [HumanMessage(content="Question?")], "mode": mode, **state}), executed


class TestEvidenceLabels(TestCase):
    def assert_labels_match(self, content):
        result = json.loads(content)
        shown = dict(LABEL.findall(result["data"]["results"]))
        self.assertEqual(shown, {item["evidence_id"]: item["source_id"] for item in result["evidence"]})
        return shown

    def test_a_label_never_names_two_sources(self):
        llm = ScriptedLLM(PLAN, calls("alpha"), calls("beta", "gamma"), AIMessage(content="Fact [WEB-3]."), APPROVE)
        state, _ = run(llm)
        self.assertEqual(state["run_status"], "completed")
        seen = {}
        for message in llm.requests[-2]:  # what the executor read before drafting
            if message.type == "tool":
                for label, url in self.assert_labels_match(message.content).items():
                    self.assertNotIn(label, seen)
                    seen[label] = url
        self.assertEqual(len(seen), 6)
        self.assertEqual(seen, {eid: item["source_id"] for eid, item in state["evidence_registry"].items()})

    def test_overlapping_renames_are_applied_at_once(self):
        # New IDs overlap old ones (WEB-1 -> WEB-2 while WEB-2 -> WEB-3): renaming in turn would chain.
        first = _normalize_tavily_output([{"url": "https://a.example/", "content": "a"}])
        second = _normalize_tavily_output([{"url": f"https://b.example/{i}", "content": "b"} for i in (1, 2, 3)])
        messages = [ToolMessage(content=first, tool_call_id="1", id="m1"),
                    ToolMessage(content=second, tool_call_id="2", id="m2")]
        normalized, _, _ = _register_tool_evidence(messages, None, None)
        self.assertEqual(len(self.assert_labels_match(normalized[1].content)), 3)


class TestToolBudget(TestCase):
    def test_a_parallel_batch_is_cut_to_the_remaining_budget(self):
        llm = ScriptedLLM(PLAN, calls("a", "b", "c", "d", "e", "f"), AIMessage(content="Fact [WEB-1]."), APPROVE)
        state, executed = run(llm, mode="Quick")
        self.assertEqual(sorted(executed), ["a", "b"])
        self.assertEqual(state["run_status"], "completed")
        # Providers reject a history holding a tool call without a result.
        asked = {c["id"] for m in state["messages"] if m.type == "ai" for c in m.tool_calls}
        self.assertEqual(asked, {m.tool_call_id for m in state["messages"] if m.type == "tool"})

    def test_a_later_batch_gets_only_what_is_left(self):
        llm = ScriptedLLM(PLAN, calls("a", "b", "c"), calls("d", "e"), AIMessage(content="Fact [WEB-1]."), APPROVE)
        _, executed = run(llm, mode="Deep")
        self.assertEqual(sorted(executed), ["a", "b", "c", "d"])


class TestCriticParsing(TestCase):
    def test_json_in_a_code_fence_is_accepted(self):
        for text in ('```json\n{"decision":"approved","feedback":""}\n```', '```\n{"decision": "approved"}\n```\n'):
            with self.subTest(text=text):
                self.assertEqual(parse_critic_decision(text).decision, "approved")

    def test_anything_else_still_fails_closed(self):
        for text in ('Approved!\n```json\n{"decision":"approved"}\n```', '```json\n{"decision":"approved"}\n```\nBut wait.',
                     '```json\n{"decision":"approved"}', '```json\n{"decision":"maybe"}\n```', "```json\n```",
                     '```json\n{"decision":"rejected"}\n```\n```json\n{"decision":"approved"}\n```'):
            with self.subTest(text=text):
                self.assertIsNone(parse_critic_decision(text))


class TestAnswersWithoutEvidence(TestCase):
    def test_honest_nothing_found_answer_has_its_own_status(self):
        llm = ScriptedLLM(PLAN, calls("a"), AIMessage(content="I found no information about this."), APPROVE)
        state, _ = run(llm, found=False)
        self.assertEqual(state["run_status"], "completed_without_evidence")
        self.assertEqual(state["revision_count"], 0)  # not asked to cite evidence that does not exist

    def test_answer_from_memory_is_not_verified(self):
        state, executed = run(ScriptedLLM(PLAN, AIMessage(content="2 plus 2 is 4."), APPROVE))
        self.assertEqual((state["run_status"], executed), ("completed_without_evidence", []))

    def test_critic_is_told_there_is_no_evidence_only_then(self):
        llm = ScriptedLLM(PLAN, AIMessage(content="4."), APPROVE)
        run(llm)
        self.assertIn("No evidence was gathered", llm.requests[-1][-1].content)
        llm = ScriptedLLM(PLAN, calls("a"), AIMessage(content="Fact [WEB-1]."), APPROVE)
        run(llm)
        self.assertNotIn("No evidence was gathered", llm.requests[-1][-1].content)

    def test_critic_can_still_refuse(self):
        for decision, status in (("rejected", "critic_rejected"), ("nonsense", "critic_failed")):
            with self.subTest(decision=decision):
                reply = AIMessage(content=json.dumps({"decision": decision}))
                state, _ = run(ScriptedLLM(PLAN, AIMessage(content="Guess."), reply))
                self.assertEqual(state["run_status"], status)

    def test_attachment_answers_still_count_as_verified(self):
        for responses in ((AIMessage(content="Launch is in May."),),
                          (calls("a"), AIMessage(content="Launch is in May."))):
            with self.subTest(turns=len(responses)):
                state, _ = run(ScriptedLLM(PLAN, *responses, APPROVE), found=False, context="Launch: May")
                self.assertEqual(state["run_status"], "completed")

    def test_invented_citations_are_invalid_even_with_no_evidence(self):
        question = HumanMessage(content="q")
        self.assertEqual(_citation_status([question], "Fact [WEB-1]."), "invalid")
        self.assertEqual(_citation_status([question], "Requirement [REQ-12] applies."), "not_required")
        llm = ScriptedLLM(PLAN, AIMessage(content="Fact [WEB-1]."), APPROVE, AIMessage(content="Fact [WEB-1]."), APPROVE)
        self.assertEqual(run(llm)[0]["run_status"], "critic_failed")
