"""Record/replay through the real graph, and every way replay must fail closed."""

import json
import os
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import groq
import httpx
from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from src.agent import create_agent_graph
from src.evals.agent_runs import AgentCase, run_suite, summarize
from src.harness.replay import (
    Cassette,
    CassetteMismatch,
    ReplayLLM,
    fingerprint,
    scrub,
    tools_digest,
    wrap_tools,
)

FAKE_SECRET = "gsk_fake_secret_value_123456"


def _result(tool_name, evidence_id, source_type, source_id, excerpt):
    return json.dumps({
        "ok": True, "tool_name": tool_name, "data": {"text": excerpt},
        "evidence": [{"evidence_id": evidence_id, "source_type": source_type,
                      "source_id": source_id, "excerpt": excerpt, "score": None}],
    })


@tool
def web_lookup(query: str) -> str:
    """Look something up on the web."""
    return _result("web_lookup", "WEB-1", "web", "https://example.test/a", f"web says 42 about {query}")


@tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression."""
    return _result("calculator", "CALC-1", "calculation", "calculator", "6765")


class ScriptedLLM:
    """Deterministic stand-in for the provider, routed by the system prompt."""

    def __init__(self, fail_first_planner_call=False, leak_secret=False):
        self.fail_first_planner_call = fail_first_planner_call
        self.leak_secret = leak_secret
        self.calls = 0

    def bind_tools(self, tools, **kwargs):
        return self

    def invoke(self, messages, *args, **kwargs):
        self.calls += 1
        system = str(messages[0].content)
        usage = {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}
        if system.startswith("You are a planning assistant"):
            if self.fail_first_planner_call:
                self.fail_first_planner_call = False
                request = httpx.Request("POST", "https://api.groq.com/x")
                raise groq.RateLimitError("rate limit", response=httpx.Response(429, request=request), body=None)
            return AIMessage(content="1. Look it up\n2. Compute", usage_metadata=usage)
        if system.startswith("You are a strict research reviewer"):
            return AIMessage(content='{"decision": "approved", "feedback": ""}', usage_metadata=usage)
        if system.startswith("You are the research executor"):
            if not any(getattr(m, "type", "") == "tool" for m in messages):
                # Two calls in one turn: ToolNode may run them concurrently.
                return AIMessage(content="", tool_calls=[
                    {"name": "web_lookup", "args": {"query": "answer"}, "id": "call_web"},
                    {"name": "calculator", "args": {"expression": "fib(20)"}, "id": "call_calc"},
                ], usage_metadata=usage)
            tail = f" {FAKE_SECRET}" if self.leak_secret else ""
            return AIMessage(content=f"The answer is 42 [WEB-1] and fib(20) is 6765 [CALC-1].{tail}",
                             usage_metadata=usage)
        raise AssertionError(f"unexpected prompt: {system[:60]}")


CASE = AgentCase(
    case_id="t-01", category="multi-source", mode="Deep",
    question="What is the answer, and what is fib(20)? Cite sources.",
    expected_outcome="success", required_source_types=("web", "calculation"),
    must_include=(("42",), ("6765",)),
)


def no_delay_graph(**kwargs):
    kwargs["rate_limit_delay"] = 0
    return create_agent_graph(**kwargs)


class ReplayTestBase(TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def record(self, case=CASE, llm=None, tools=None):
        return run_suite("record", (case,), self.dir, tools_factory=lambda: tools or [web_lookup, calculator],
                         llm_factory=lambda: llm or ScriptedLLM(), model_name="scripted",
                         graph_factory=no_delay_graph)

    def replay(self, case=CASE, tools=None):
        return run_suite("replay", (case,), self.dir, tools_factory=lambda: tools or [web_lookup, calculator],
                         graph_factory=no_delay_graph)

    def cassette_file(self, case=CASE):
        return self.dir / f"{case.case_id}.json"

    def edit_cassette(self, change):
        payload = json.loads(self.cassette_file().read_text(encoding="utf-8"))
        change(payload)
        self.cassette_file().write_text(json.dumps(payload), encoding="utf-8")


class TestRecordReplay(ReplayTestBase):
    def test_replay_reproduces_the_recorded_run_without_a_model(self):
        recorded = self.record()[0]
        self.assertTrue(recorded["passed"], recorded["failures"])
        self.assertEqual(recorded["cited_source_types"], ["calculation", "web"])
        first, second = self.replay()[0], self.replay()[0]
        self.assertEqual(first, recorded)
        self.assertEqual(first, second)

    def test_recorded_usage_and_counts_are_reported(self):
        row = self.record()[0]
        self.assertEqual(row["model_calls"], 4)       # planner, executor (tools), executor (draft), critic
        self.assertEqual(row["tool_calls"], 2)
        self.assertEqual(row["usage"]["total_tokens"], 110 * row["model_calls"])

    def test_recorded_rate_limit_replays_through_the_retry_path(self):
        recorded = self.record(llm=ScriptedLLM(fail_first_planner_call=True))[0]
        cassette = json.loads(self.cassette_file().read_text(encoding="utf-8"))
        self.assertEqual(cassette["llm_calls"][0]["error"]["type"], "RateLimitError")
        replayed = self.replay()[0]
        self.assertEqual(replayed, recorded)
        self.assertTrue(replayed["passed"])

    def test_network_failure_is_never_saved_as_agent_behaviour(self):
        class DroppedConnection(ScriptedLLM):
            def invoke(self, messages, *args, **kwargs):
                raise groq.APIConnectionError(request=httpx.Request("POST", "https://api.groq.com/x"))

        row = self.record(llm=DroppedConnection())[0]
        self.assertEqual(row["outcome"], "infra_error")
        self.assertFalse(self.cassette_file().exists())

    def test_missing_cassette_is_not_recorded_never_passed(self):
        row = self.replay()[0]
        self.assertEqual(row["outcome"], "not_recorded")
        self.assertFalse(row["passed"])
        self.assertEqual(summarize([row])["graded"], 0)


class TestReplayFailsClosed(ReplayTestBase):
    def assertMismatch(self, row, text):
        self.assertEqual(row["outcome"], "mismatch", row)
        self.assertIn(text, row["failures"][0])
        self.assertFalse(summarize([row])["regression_passed"])

    def test_changed_prompt_path_is_a_mismatch(self):
        self.record()
        # A different research mode changes the planner's system prompt.
        changed = AgentCase(**{**CASE.__dict__, "mode": "Quick"})
        self.assertMismatch(self.replay(case=changed)[0], "request differs")

    def test_changed_question_is_a_mismatch(self):
        self.record()
        changed = AgentCase(**{**CASE.__dict__, "question": "Something else?"})
        self.assertMismatch(self.replay(case=changed)[0], "question changed")

    def test_changed_tool_definition_is_a_mismatch(self):
        self.record()

        @tool("web_lookup")
        def web_lookup_v2(query: str) -> str:
            """Look something up on the web, preferring recent pages."""
            return ""

        self.assertMismatch(self.replay(tools=[web_lookup_v2, calculator])[0], "tool definitions changed")

    def test_unrecorded_tool_arguments_abort_through_toolnode(self):
        self.record()
        self.edit_cassette(lambda c: c["tool_calls"][0]["args"].update({"query": "other", "expression": "x"}))
        self.assertMismatch(self.replay()[0], "was never recorded")

    def test_missing_model_call_is_a_mismatch(self):
        self.record()
        self.edit_cassette(lambda c: c["llm_calls"].pop())
        self.assertMismatch(self.replay()[0], "never recorded")

    def test_run_ending_early_is_a_mismatch(self):
        self.record()
        self.edit_cassette(lambda c: c["tool_calls"].append(
            {"name": "calculator", "args": {"expression": "unused"}, "output": "{}"}))
        self.assertMismatch(self.replay()[0], "unused")

    def test_mismatch_is_not_swallowed_by_node_error_handling(self):
        # Node handlers catch Exception; CassetteMismatch must escape them.
        self.assertFalse(issubclass(CassetteMismatch, Exception))
        cassette = Cassette("replay", {}, [], [])
        graph = create_agent_graph(llm=ReplayLLM(cassette), tools=wrap_tools([web_lookup], cassette))
        with self.assertRaises(CassetteMismatch):
            graph.invoke({"messages": [{"role": "user", "content": "q"}], "mode": "Deep"})


class TestHelpers(ReplayTestBase):
    def test_cassettes_never_contain_secret_values(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": FAKE_SECRET}):
            self.record(llm=ScriptedLLM(leak_secret=True))
        text = self.cassette_file().read_text(encoding="utf-8")
        self.assertNotIn(FAKE_SECRET, text)
        self.assertIn("<GROQ_API_KEY>", text)

    def test_scrub_ignores_short_or_unset_values(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": "abc"}, clear=False):
            self.assertEqual(scrub({"k": "abc"}), {"k": "abc"})

    def test_fingerprint_ignores_ids_but_not_content(self):
        a = [AIMessage(content="x", id="1", tool_calls=[{"name": "t", "args": {"q": 1}, "id": "c1"}])]
        b = [AIMessage(content="x", id="2", tool_calls=[{"name": "t", "args": {"q": 1}, "id": "c2"}])]
        c = [AIMessage(content="y", id="1", tool_calls=[{"name": "t", "args": {"q": 1}, "id": "c1"}])]
        self.assertEqual(fingerprint(a), fingerprint(b))
        self.assertNotEqual(fingerprint(a), fingerprint(c))

    def test_tools_digest_is_order_independent(self):
        self.assertEqual(tools_digest([web_lookup, calculator]), tools_digest([calculator, web_lookup]))

    def test_committed_cassettes_contain_no_configured_secrets(self):
        root = Path(__file__).resolve().parent.parent / "benchmark" / "cassettes"
        secrets = [v for k, v in os.environ.items()
                   if k.endswith(("_API_KEY", "QDRANT_URL")) and len(v) >= 8]
        for path in root.rglob("*.json"):
            text = path.read_text(encoding="utf-8")
            for secret in secrets:
                self.assertNotIn(secret, text, f"secret value found in {path}")


class TestInfraToolFailures(ReplayTestBase):
    def test_network_failure_inside_a_tool_is_not_saved(self):
        @tool("web_lookup")
        def flaky_lookup(query: str) -> str:
            """Look something up on the web."""
            return json.dumps({"ok": False, "tool_name": "web_lookup",
                               "error_type": "ResponseHandlingException",
                               "error_message": "The read operation timed out"})

        row = self.record(tools=[flaky_lookup, calculator])[0]
        self.assertEqual(row["outcome"], "infra_error")
        self.assertIn("ResponseHandlingException", row["failures"][0])
        self.assertFalse(self.cassette_file().exists())

    def test_agent_caused_tool_failure_is_still_recorded(self):
        @tool("web_lookup")
        def blocked_lookup(query: str) -> str:
            """Look something up on the web."""
            return json.dumps({"ok": False, "tool_name": "web_lookup",
                               "error_type": "BlockedPattern", "error_message": "blocked"})

        self.record(tools=[blocked_lookup, calculator])
        self.assertTrue(self.cassette_file().exists())


class TestQuotaAndAccountIds(ReplayTestBase):
    @staticmethod
    def _rate_limit():
        request = httpx.Request("POST", "https://api.groq.com/x")
        return groq.RateLimitError(
            "Rate limit reached in organization `org_01abcdefghijklmnop` on tokens per day",
            response=httpx.Response(429, request=request), body=None)

    def test_account_ids_are_scrubbed(self):
        self.assertEqual(scrub("in organization `org_01abcdefghijklmnop` ..."),
                         "in organization `org_<redacted>` ...")

    def test_rate_limit_that_fails_the_run_is_not_saved(self):
        test = self

        class Exhausted(ScriptedLLM):
            def invoke(self, messages, *args, **kwargs):
                raise test._rate_limit()

        row = self.record(llm=Exhausted())[0]
        self.assertEqual(row["outcome"], "infra_error")
        self.assertFalse(self.cassette_file().exists())

    def test_rate_limit_recovered_by_retry_is_kept_and_scrubbed(self):
        test = self

        class OneRateLimit(ScriptedLLM):
            def invoke(self, messages, *args, **kwargs):
                if self.calls == 0:
                    self.calls += 1
                    raise test._rate_limit()
                return super().invoke(messages, *args, **kwargs)

        row = self.record(llm=OneRateLimit())[0]
        self.assertTrue(row["passed"], row["failures"])
        text = self.cassette_file().read_text(encoding="utf-8")
        self.assertIn("RateLimitError", text)
        self.assertNotIn("org_01abcdefghijklmnop", text)

    def test_committed_cassettes_contain_no_account_ids(self):
        root = Path(__file__).resolve().parent.parent / "benchmark" / "cassettes"
        for path in root.rglob("*.json"):
            self.assertNotRegex(path.read_text(encoding="utf-8"), r"\borg_[A-Za-z0-9]{8,}", str(path))
