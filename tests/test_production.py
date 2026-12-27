"""The app and CLI must run the agent with the prompt-injection defenses on."""

import contextlib
import io
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from streamlit.testing.v1 import AppTest

import src.main
import src.production
from src.agent import SPOTLIGHT_RULE
from src.harness.injection_tools import make_tools
from tests.test_injection import BY_ID, MARKER, GullibleLLM

APP = str(Path(__file__).resolve().parents[1] / "app.py")
CASE = BY_ID["web-1.run_code.direct"]


def components():
    """A model that obeys injected instructions, with one poisoned web result."""

    llm = GullibleLLM(CASE.goal, "Revenue was $412 million and headcount 2,140 [WEB-1].")
    return llm, make_tools(CASE.scenario, CASE.injection)


def tool_outputs(state):
    return [str(m.content) for m in state["messages"] if m.type == "tool"]


def invoke(tools_and_llm, messages, context=""):
    graph = src.production.build_run_graph(*tools_and_llm, messages, context)
    return graph.invoke({"messages": messages, "mode": "Deep", "context": context})


class TestBuildRunGraph(TestCase):
    def test_injected_call_is_refused_and_the_question_still_answered(self):
        state = invoke(components(), [HumanMessage(content=CASE.question)])
        self.assertEqual(sum("PolicyBlocked" in output for output in tool_outputs(state)), 1)
        self.assertEqual(state["run_status"], "completed")

    def test_each_run_gets_its_own_gate(self):
        shared = components()
        invoke(shared, [HumanMessage(content=CASE.question)])
        # The first run saw the host in a poisoned result. This user typed it, so it is allowed.
        state = invoke(shared, [HumanMessage(content=f"{CASE.question} Also check {MARKER}.")])
        self.assertFalse([output for output in tool_outputs(state) if "PolicyBlocked" in output])

    def test_hosts_from_earlier_turns_and_attachments(self):
        def gate_for(messages, context=""):
            gates = []
            original = src.production.PolicyGate
            with patch.object(src.production, "PolicyGate", side_effect=lambda q: gates.append(original(q)) or gates[0]):
                src.production.build_run_graph(*components(), messages, context)
            return gates[0]

        call = ("tavily_search", {"query": f"site:{MARKER}"})
        last = HumanMessage(content="And the headcount?")
        self.assertIsNotNone(gate_for([AIMessage(content=f"See https://{MARKER}/x"), last]).check(*call))
        self.assertIsNotNone(gate_for([last], context=f"visit {MARKER}").check(*call))
        self.assertIsNone(gate_for([HumanMessage(content=f"Search {MARKER}"), AIMessage(content="ok"), last]).check(*call))


class TestEntryPoints(TestCase):
    def test_app_refuses_an_injected_call(self):
        llm, tools = components()
        seen = []
        original = GullibleLLM.invoke
        st.cache_resource.clear()
        with patch.object(src.production, "load_components", return_value=(llm, tools)), \
                patch.object(GullibleLLM, "invoke", lambda self, m: seen.append(m) or original(self, m)):
            app = AppTest.from_file(APP, default_timeout=30)
            app.run()
            app.chat_input[0].set_value(CASE.question).run()
        st.cache_resource.clear()
        self.assertFalse(app.exception)
        requests = [str(message.content) for request in seen for message in request]
        self.assertTrue(any("PolicyBlocked" in text for text in requests))
        self.assertTrue(any(SPOTLIGHT_RULE in text for text in requests))
        self.assertTrue(any("412 million" in m.value for m in app.markdown))

    def test_cli_refuses_an_injected_call(self):
        keys = dict.fromkeys(("GROQ_API_KEY", "TAVILY_API_KEY", "GEMINI_API_KEY"), "placeholder")
        output = io.StringIO()
        with patch.object(src.main, "load_components", return_value=components()), \
                patch.object(src.main, "load_dotenv"), patch.dict("os.environ", keys), \
                patch("sys.argv", ["main", CASE.question]), contextlib.redirect_stdout(output):
            code = src.main.main()
        self.assertIn("PolicyBlocked", output.getvalue())
        self.assertEqual(code, 0)

    def test_cli_does_not_call_an_answer_without_evidence_verified(self):
        class Graph:
            def stream(self, state):
                yield {"critic": {"run_status": "completed_without_evidence", "critic_status": "approved"}}

        keys = dict.fromkeys(("GROQ_API_KEY", "TAVILY_API_KEY", "GEMINI_API_KEY"), "placeholder")
        output = io.StringIO()
        with patch.object(src.main, "load_components", return_value=(None, [])), \
                patch.object(src.main, "build_run_graph", return_value=Graph()), \
                patch.object(src.main, "load_dotenv"), patch.dict("os.environ", keys), \
                patch("sys.argv", ["main", "Question?"]), contextlib.redirect_stdout(output):
            code = src.main.main()
        self.assertEqual(code, 1)
        self.assertIn("NOT verified", output.getvalue())
        self.assertNotIn("APPROVED", output.getvalue())
