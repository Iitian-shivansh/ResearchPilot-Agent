"""Regression tests for agent defects found in the repository audit."""

import json
from unittest import TestCase

import groq
import httpx
import openai
from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from src.agent import _is_rate_limit, create_agent_graph, describe_api_error

EXECUTED: list[str] = []


@tool
def colliding_research(query: str) -> str:
    """Return evidence that always uses WEB-1, like per-call provider numbering."""
    EXECUTED.append(query)
    return json.dumps({
        "ok": True, "tool_name": "colliding_research", "data": {},
        "evidence": [{
            "evidence_id": "WEB-1", "source_type": "web",
            "source_id": f"https://example.test/{query}", "excerpt": "text",
        }],
    })


class AlwaysResearchLLM:
    """Requests a new tool call on every executor turn until the budget forces synthesis."""

    def __init__(self):
        self.calls = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.calls.append(messages)
        system = str(messages[0].content)
        if "planning assistant" in system:
            return AIMessage(content="1. Research")
        if "strict research reviewer" in system:
            return AIMessage(content='{"decision":"approved","feedback":""}')
        if "forced synthesis" in system:
            return AIMessage(content="Synthesized answer [WEB-1].")
        n = len(self.calls)
        return AIMessage(content="", tool_calls=[{
            "name": "colliding_research", "args": {"query": f"q{n}"}, "id": f"call-{n}",
        }])


def _status_error(cls, status):
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    return cls("provider error", response=httpx.Response(status, request=request), body=None)


class TestToolMessageDeduplication(TestCase):
    def setUp(self):
        EXECUTED.clear()

    def test_renumbered_evidence_does_not_duplicate_tool_messages(self):
        state = create_agent_graph(
            llm=AlwaysResearchLLM(), tools=[colliding_research], rate_limit_delay=0,
        ).invoke({"messages": [{"role": "user", "content": "Research x"}], "mode": "Deep"})

        tool_messages = [m for m in state["messages"] if m.type == "tool"]
        call_ids = [m.tool_call_id for m in tool_messages]
        self.assertEqual(len(call_ids), len(set(call_ids)), f"duplicate tool messages: {call_ids}")
        self.assertEqual(len(tool_messages), len(EXECUTED))
        evidence_ids = [json.loads(m.content)["evidence"][0]["evidence_id"] for m in tool_messages]
        self.assertEqual(len(evidence_ids), len(set(evidence_ids)), evidence_ids)

    def test_mode_tool_budget_counts_real_executions(self):
        for mode, budget in (("Quick", 2), ("Analyze", 3), ("Deep", 4)):
            with self.subTest(mode=mode):
                EXECUTED.clear()
                create_agent_graph(
                    llm=AlwaysResearchLLM(), tools=[colliding_research], rate_limit_delay=0,
                ).invoke({"messages": [{"role": "user", "content": "Research x"}], "mode": mode})
                self.assertEqual(len(EXECUTED), budget)

    def test_llm_never_receives_duplicate_tool_results(self):
        llm = AlwaysResearchLLM()
        create_agent_graph(
            llm=llm, tools=[colliding_research], rate_limit_delay=0,
        ).invoke({"messages": [{"role": "user", "content": "Research x"}], "mode": "Deep"})
        for sent in llm.calls:
            ids = [m.tool_call_id for m in sent if getattr(m, "type", "") == "tool"]
            self.assertEqual(len(ids), len(set(ids)), ids)


class TestProviderErrorHandling(TestCase):
    def test_rate_limit_detection_is_specific(self):
        self.assertTrue(_is_rate_limit(_status_error(groq.RateLimitError, 429)))
        self.assertTrue(_is_rate_limit(RuntimeError("429 Too Many Requests")))
        self.assertTrue(_is_rate_limit(RuntimeError("Rate limit reached for model")))
        self.assertFalse(_is_rate_limit(RuntimeError("Failed to generate response")))
        self.assertFalse(_is_rate_limit(RuntimeError("separate validation error")))

    def test_error_descriptions_are_actionable_and_hide_raw_messages(self):
        auth = describe_api_error(_status_error(groq.AuthenticationError, 401))
        self.assertIn("GROQ_API_KEY", auth)
        self.assertIn("Rate limit", describe_api_error(_status_error(groq.RateLimitError, 429)))
        secretish = RuntimeError("upstream said: key=abc123 invalid")
        self.assertNotIn("abc123", describe_api_error(secretish))

    def test_executor_failure_message_explains_cause(self):
        class FailingExecutorLLM(AlwaysResearchLLM):
            def invoke(self, messages):
                if "research executor" in str(messages[0].content):
                    raise _status_error(groq.AuthenticationError, 401)
                return super().invoke(messages)

        state = create_agent_graph(
            llm=FailingExecutorLLM(), tools=[colliding_research], rate_limit_delay=0,
        ).invoke({"messages": [{"role": "user", "content": "Research x"}]})
        self.assertEqual(state["run_status"], "executor_failed")
        self.assertIn("GROQ_API_KEY", state["messages"][-1].content)

    def test_critic_rate_limit_retry_keeps_reviewer_instructions(self):
        class RateLimitedCriticLLM(AlwaysResearchLLM):
            critic_attempts = 0

            def invoke(self, messages):
                if "strict research reviewer" in str(messages[0].content):
                    self.critic_attempts += 1
                    if self.critic_attempts == 1:
                        raise _status_error(groq.RateLimitError, 429)
                if "research executor" in str(messages[0].content):
                    self.calls.append(messages)
                    return AIMessage(content="Direct answer with no tools.")
                return super().invoke(messages)

        llm = RateLimitedCriticLLM()
        state = create_agent_graph(llm=llm, tools=[colliding_research], rate_limit_delay=0).invoke(
            {"messages": [{"role": "user", "content": "Explain x"}]}
        )
        self.assertEqual(llm.critic_attempts, 2)
        self.assertEqual(state["critic_status"], "approved")


class MalformedSecondToolCallLLM:
    """Gathers evidence once, then every further tool call is rejected by the provider.

    Mirrors the 2026-12-06 agent_v1 recording, where the model's second-turn tool
    calls were unparseable (broken XML tags, a missing argument, an invented tool).
    """

    def __init__(self, gather_first=True, error_cls=groq.BadRequestError):
        self.gather_first = gather_first
        self.error_cls = error_cls
        self.executor_calls = 0

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        system = str(messages[0].content)
        if "planning assistant" in system:
            return AIMessage(content="1. Research")
        if "strict research reviewer" in system:
            return AIMessage(content='{"decision":"approved","feedback":""}')
        if "forced synthesis" in system:
            return AIMessage(content="Answer from gathered evidence [WEB-1].")
        self.executor_calls += 1
        if self.executor_calls == 1 and self.gather_first:
            return AIMessage(content="", tool_calls=[
                {"name": "colliding_research", "args": {"query": "x"}, "id": "call-1"}])
        raise _status_error(self.error_cls, 400)


class TestMalformedToolCallDegradation(TestCase):
    def run_graph(self, llm):
        return create_agent_graph(llm=llm, tools=[colliding_research], rate_limit_delay=0).invoke(
            {"messages": [{"role": "user", "content": "Research x"}], "mode": "Deep"})

    def test_malformed_call_after_evidence_answers_through_synthesis(self):
        state = self.run_graph(MalformedSecondToolCallLLM())
        self.assertEqual(state["run_status"], "completed")
        self.assertEqual(state["critic_status"], "approved")
        self.assertEqual(state["citation_status"], "present")
        nodes = [(t["node"], t["status"]) for t in state["trace"]]
        self.assertIn(("executor", "malformed_tool_call"), nodes)
        self.assertIn(("synthesis", "completed_with_limit"), nodes)
        self.assertEqual(state["messages"][-1].content, "Answer from gathered evidence [WEB-1].")

    def test_malformed_call_without_evidence_still_fails_closed(self):
        state = self.run_graph(MalformedSecondToolCallLLM(gather_first=False))
        self.assertEqual(state["run_status"], "executor_failed")
        self.assertNotIn("synthesis", [t["node"] for t in state["trace"]])


class TestOpenAICompatibleProviderErrors(TestCase):
    """Cerebras is reached through the openai SDK. Its errors share class names with
    groq's but are different types; the agent must take the same branches for both."""

    def test_classification_matches_groq(self):
        self.assertTrue(_is_rate_limit(_status_error(openai.RateLimitError, 429)))
        self.assertIn("CEREBRAS_API_KEY", describe_api_error(_status_error(openai.AuthenticationError, 401)))
        self.assertIn("rejected", describe_api_error(_status_error(openai.BadRequestError, 400)))
        self.assertIn("too large", describe_api_error(_status_error(openai.APIStatusError, 413)))
        connection = openai.APIConnectionError(request=httpx.Request("POST", "https://api.cerebras.ai/v1"))
        self.assertIn("Could not reach", describe_api_error(connection))

    def test_malformed_call_degrades_to_synthesis(self):
        state = create_agent_graph(
            llm=MalformedSecondToolCallLLM(error_cls=openai.BadRequestError),
            tools=[colliding_research], rate_limit_delay=0,
        ).invoke({"messages": [{"role": "user", "content": "Research x"}], "mode": "Deep"})
        self.assertEqual(state["run_status"], "completed")
        self.assertIn(("executor", "malformed_tool_call"), [(t["node"], t["status"]) for t in state["trace"]])

    def test_executor_rate_limit_is_retried(self):
        class RateLimitedOnce(AlwaysResearchLLM):
            failed = False

            def invoke(self, messages):
                if "research executor" in str(messages[0].content) and not self.failed:
                    self.failed = True
                    raise _status_error(openai.RateLimitError, 429)
                if "research executor" in str(messages[0].content):
                    return AIMessage(content="Direct answer with no tools.")
                return super().invoke(messages)

        llm = RateLimitedOnce()
        state = create_agent_graph(llm=llm, tools=[colliding_research], rate_limit_delay=0).invoke(
            {"messages": [{"role": "user", "content": "Explain x"}]})
        self.assertTrue(llm.failed)
        self.assertNotEqual(state["run_status"], "executor_failed")
