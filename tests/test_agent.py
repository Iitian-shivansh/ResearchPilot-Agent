"""Deterministic graph tests using fake LLM and tool dependencies."""

import json
from unittest import TestCase

from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from src.agent import _citation_status, _register_tool_evidence, create_agent_graph, is_fast_query


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def bind_tools(self, tools):
        self.tools = tools
        return self

    def invoke(self, messages):
        self.calls.append(messages)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def planner_response():
    return AIMessage(content="1. Answer the question")


@tool
def fake_research(query: str) -> str:
    """Return deterministic research evidence."""
    return json.dumps(
        {
            "ok": True,
            "tool_name": "fake_research",
            "data": {"answer": "evidence"},
            "evidence": [
                {
                    "evidence_id": "WEB-1",
                    "source_type": "web",
                    "source_id": "example.test",
                    "excerpt": "evidence",
                    "score": None,
                }
            ],
        }
    )


class TestAgentGraph(TestCase):
    def test_fast_query_uses_one_direct_model_call(self):
        llm = FakeLLM([AIMessage(content="I research questions.")])
        state = create_agent_graph(
            llm=llm, tools=[fake_research], rate_limit_delay=0
        ).invoke(
            {
                "messages": [{"role": "user", "content": "Hi, what can you do?"}],
                "fast_path": True,
            }
        )
        self.assertEqual(state["run_status"], "fast_completed")
        self.assertEqual(len(llm.calls), 1)
        self.assertEqual(state["critic_status"], "skipped")

    def test_only_small_talk_takes_the_fast_path(self):
        for query in ("Hi", "Hello there!", "hey, thanks", "Thank you so much.", "Good morning", "Bye!",
                      "Who are you?", "What can you do?", "Hi! What can you do?", "How do you work?", "help"):
            with self.subTest(query=query):
                self.assertTrue(is_fast_query(query))

    def test_questions_that_need_evidence_are_researched(self):
        for query in (
            "What is the current price of Bitcoin?", "Who won the match today?", "Who is the CEO of OpenAI?",
            "What is the capital of France?", "What is 2 plus 2?", "What is Halcyon's data retention period?",
            "What about its pricing?", "Why?", "yes", "continue",  # follow-ups: they need the conversation
            "Hi, who is the CEO of OpenAI?", "Thanks, and its revenue?", "What can you do about inflation?",
            "Who are you voting for?", "help me find a source", "", "   ", "?!", "hi " * 100,
        ):
            with self.subTest(query=query):
                self.assertFalse(is_fast_query(query))

    def test_graph_researches_a_short_factual_question(self):
        llm = FakeLLM([planner_response(), AIMessage(content="Draft"),
                       AIMessage(content='{"decision":"approved","feedback":""}')])
        state = create_agent_graph(llm=llm, tools=[fake_research], rate_limit_delay=0).invoke(
            {"messages": [{"role": "user", "content": "Who is the CEO of OpenAI?"}], "fast_path": True}
        )
        self.assertEqual([step["node"] for step in state["trace"]], ["planner", "executor", "critic"])

    def test_citations_are_exact_and_current_run_only(self):
        from langchain_core.messages import HumanMessage, ToolMessage
        old = ToolMessage(content=json.dumps({"ok": True, "tool_name": "x",
            "evidence": [{"evidence_id": "WEB-1", "source_type": "web", "source_id": "old"}]}),
            tool_call_id="old")
        current = ToolMessage(content=json.dumps({"ok": True, "tool_name": "x",
            "evidence": [{"evidence_id": "WEB-2", "source_type": "web", "source_id": "new"}]}),
            tool_call_id="new")
        messages = [HumanMessage(content="old"), old, HumanMessage(content="new"), current]
        self.assertEqual(_citation_status(messages, "Claim [WEB-1]."), "invalid")
        self.assertEqual(_citation_status(messages, "Claim [WEB-2]."), "present")
        self.assertEqual(_citation_status(messages, "Claim [WEB-99]."), "invalid")

    def test_url_citations_are_validated_against_current_run(self):
        from langchain_core.messages import HumanMessage, ToolMessage
        content = json.dumps({"ok": True, "tool_name": "web", "evidence": [
            {"evidence_id": "WEB-1", "source_type": "web",
             "source_id": "https://example.test/article?x=1", "excerpt": "text"}
        ]})
        messages = [HumanMessage(content="new"), ToolMessage(content=content, tool_call_id="new")]
        self.assertEqual(_citation_status(messages, "[Read](https://example.test/article?x=1)."), "present")
        self.assertEqual(_citation_status(messages, "https://example.test/fake"), "invalid")
        self.assertEqual(_citation_status(messages, "[Read](https://example.test/article?x=2)"), "invalid")
        self.assertEqual(_citation_status(messages, "[Read](https://example.test/article?x=1)."), "present")
        self.assertEqual(_citation_status(messages, "[Read](not-a-url)"), "invalid")

    def test_evidence_ids_are_unique_across_repeated_tool_calls(self):
        from langchain_core.messages import ToolMessage
        payload = json.dumps({"ok": True, "tool_name": "web", "evidence": [
            {"evidence_id": "WEB-1", "source_type": "web",
             "source_id": "https://example.test", "excerpt": "text"}
        ]})
        messages = [
            ToolMessage(content=payload, tool_call_id="call-1"),
            ToolMessage(content=payload, tool_call_id="call-2"),
        ]
        normalized, registry, bindings = _register_tool_evidence(messages, {}, {})
        ids = [json.loads(message.content)["evidence"][0]["evidence_id"] for message in normalized]
        self.assertEqual(ids, ["WEB-1", "WEB-2"])
        self.assertEqual(set(ids), set(registry))
        self.assertEqual(len(bindings), 2)

    def test_direct_answer_is_critic_approved(self):
        llm = FakeLLM(
            [
                planner_response(),
                AIMessage(content="Paris is the capital of France."),
                AIMessage(content='{"decision":"approve","feedback":""}'),
            ]
        )
        state = create_agent_graph(llm=llm, tools=[fake_research], rate_limit_delay=0).invoke(
            {"messages": [{"role": "user", "content": "What is the capital of France?"}]}
        )
        self.assertEqual(state["run_status"], "completed_without_evidence")
        self.assertEqual(state["critic_status"], "approved")
        self.assertEqual(state["citation_status"], "not_required")

    def test_tool_call_round_trips_then_requires_evidence_citation(self):
        tool_call = {
            "name": "fake_research",
            "args": {"query": "latest result"},
            "id": "call-1",
            "type": "tool_call",
        }
        llm = FakeLLM(
            [
                planner_response(),
                AIMessage(content="", tool_calls=[tool_call]),
                AIMessage(content="The evidence supports this conclusion [WEB-1]."),
                AIMessage(content='{"decision":"approve","feedback":""}'),
            ]
        )
        state = create_agent_graph(llm=llm, tools=[fake_research], rate_limit_delay=0).invoke(
            {"messages": [{"role": "user", "content": "Research the latest result."}]}
        )
        self.assertEqual(state["run_status"], "completed")
        self.assertEqual(state["citation_status"], "present")
        self.assertTrue(any(message.type == "tool" for message in state["messages"]))

    def test_critic_failure_is_not_reported_as_approval(self):
        llm = FakeLLM(
            [
                planner_response(),
                AIMessage(content="A draft answer."),
                RuntimeError("critic service unavailable"),
            ]
        )
        state = create_agent_graph(llm=llm, tools=[fake_research], rate_limit_delay=0).invoke(
            {"messages": [{"role": "user", "content": "Give me an answer."}]}
        )
        self.assertEqual(state["run_status"], "critic_failed")
        self.assertEqual(state["critic_status"], "unavailable")

    def test_tool_limit_forces_synthesis(self):
        tool_call = {
            "name": "fake_research",
            "args": {"query": "repeat"},
            "id": "call-1",
            "type": "tool_call",
        }
        responses = [planner_response()]
        responses.extend(
            [
                AIMessage(content="", tool_calls=[tool_call]),
                AIMessage(content="Final answer [WEB-1]."),
            ]
        )
        responses.extend([AIMessage(content='{"decision":"approve","feedback":""}')])
        llm = FakeLLM(responses)
        state = create_agent_graph(
            llm=llm,
            tools=[fake_research],
            rate_limit_delay=0,
            max_tool_rounds=1,
        ).invoke({"messages": [{"role": "user", "content": "Use the source."}]})
        self.assertEqual(state["run_status"], "completed")
        self.assertGreaterEqual(len(llm.calls), 4)
