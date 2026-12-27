"""Choosing, previewing and replacing individual benchmark recordings. No network, no real cassettes."""

import contextlib
import io
import json
import math
import os
import socket
import tempfile
from dataclasses import replace
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import httpx
import openai
from langchain_core.messages import AIMessage
from langchain_openai.chat_models.base import OpenAIConnectionError, OpenAITimeoutError

import evaluate
from src.agent import describe_api_error
from src.evals.recording import SelectionError, build_plan, load_suite, record_plan, render_plan
from src.harness.providers import PacedModel, Pacer
from src.harness.replay import Cassette

LABEL = "cerebras:qwen-3.8-27b"
BENCHMARKS = {"agent_v1": evaluate.AGENT_BENCHMARK, "injection": evaluate.INJECTION_BENCHMARK,
              "mcp": evaluate.MCP_BENCHMARK}
CONFIGS = {"agent_v1": ("",), "injection": ("D0", "D3"), "mcp": ("unpinned-D0", "pinned-D0")}
real_connect = socket.socket.connect


def loopback_only(sock, address):
    # asyncio on Windows opens a local socket pair; anything else is a real request.
    if isinstance(address, tuple) and address[0] not in ("127.0.0.1", "::1"):
        raise AssertionError(f"network request to {address}")
    return real_connect(sock, address)


class FakeModel:
    """Answers without tools, so one script fits every suite."""

    def __init__(self, answer="Nothing was found."):
        self.answer = answer

    def bind_tools(self, tools, **kwargs):
        return self

    def invoke(self, messages, *args, **kwargs):
        system = str(messages[0].content)
        if "planning assistant" in system:
            text = "1. Answer"
        elif "strict research reviewer" in system:
            text = '{"decision":"approved"}'
        else:
            text = self.answer
        return AIMessage(content=text, usage_metadata={"input_tokens": 9, "output_tokens": 1, "total_tokens": 10})


class BrokenModel(FakeModel):
    def __init__(self, error):
        self.error = error

    def invoke(self, messages, *args, **kwargs):
        raise self.error


class RecordingTestBase(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        guard = patch.object(socket.socket, "connect", loopback_only)
        guard.start()
        self.addCleanup(guard.stop)

    def suite(self, name, cases=3):
        """A suite with ``cases`` recorded cases in each of its configurations."""

        suite = load_suite(name, BENCHMARKS[name], self.root / name, tools_factory=lambda: [])
        suite = replace(suite, cases=suite.cases[:cases])
        for config in CONFIGS[name]:
            suite.run("record", suite.cases, LABEL, config, llm_factory=FakeModel)
        return suite

    def make_stale(self, suite, index, config=None):
        path = suite.path(LABEL, CONFIGS[suite.name][0] if config is None else config, suite.cases[index])
        data = json.loads(path.read_text(encoding="utf-8"))
        data["llm_calls"][0]["fingerprint"] = "sha256:old"
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def files(self):
        return {path: path.read_bytes() for path in self.root.rglob("*") if path.is_file()}

    def changed(self, before):
        after = self.files()
        return {path for path in before.keys() | after.keys() if before.get(path) != after.get(path)}


class TestSelection(RecordingTestBase):
    def test_one_and_several_cases_in_every_suite(self):
        for name in BENCHMARKS:
            with self.subTest(suite=name):
                suite = self.suite(name)
                ids, configs = [case.case_id for case in suite.cases], CONFIGS[name]
                for wanted in (ids[1:2], [ids[2], ids[0], ids[0]]):
                    plan = build_plan(suite, case_ids=wanted)
                    self.assertEqual({(t.model, t.config, t.case.case_id) for t in plan.selected},
                                     {(LABEL, config, case_id) for config in configs for case_id in wanted})
                    self.assertEqual(len(plan.selected) + len(plan.untouched), 3 * len(configs))

    def test_affected_only_in_every_suite(self):
        for name in BENCHMARKS:
            with self.subTest(suite=name):
                suite = self.suite(name)
                self.assertEqual(build_plan(suite, affected=True).selected, ())
                stale = self.make_stale(suite, 1)
                missing = suite.path(LABEL, CONFIGS[name][-1], suite.cases[2])
                missing.unlink()
                before = self.files()
                plan = build_plan(suite, affected=True)
                self.assertEqual({t.path: (t.exists, t.reason) for t in plan.selected},
                                 {stale: (True, "no longer matches"), missing: (False, "missing")})
                self.assertEqual(self.changed(before), set())
                named = build_plan(suite, affected=True, case_ids=[suite.cases[0].case_id, suite.cases[1].case_id])
                self.assertEqual([t.path for t in named.selected], [stale])
                limited = build_plan(suite, affected=True, limit=1)
                self.assertEqual((len(limited.selected), limited.deferred), (1, 1))

    def test_existing_recordings_are_never_selected_by_default(self):
        for name in BENCHMARKS:
            with self.subTest(suite=name):
                suite = self.suite(name)
                self.make_stale(suite, 0)
                self.assertEqual(build_plan(suite).selected, ())
                self.assertEqual(len(build_plan(suite, rerecord=True).selected), 3 * len(CONFIGS[name]))
                suite.path(LABEL, CONFIGS[name][0], suite.cases[1]).unlink()
                self.assertEqual([t.reason for t in build_plan(suite).selected], ["missing"])

    def test_configuration_filters(self):
        for name in ("injection", "mcp"):
            with self.subTest(suite=name):
                suite, config = self.suite(name), CONFIGS[name][1]
                plan = build_plan(suite, case_ids=[suite.cases[0].case_id], configs=[config])
                self.assertEqual([t.config for t in plan.selected], [config])
                for narrow in ({"model": "qwen-3.8-27b"}, {"provider": "cerebras"}):
                    plan = build_plan(suite, case_ids=[suite.cases[0].case_id], **narrow)
                    self.assertEqual({(t.model, t.exists) for t in plan.selected}, {(LABEL, True)})
                with self.assertRaisesRegex(SelectionError, "no existing recordings"):
                    build_plan(suite, provider="groq")
                with self.assertRaisesRegex(SelectionError, "no existing recordings"):
                    build_plan(suite, affected=True, model="another-model")
                new = build_plan(suite, provider="groq", model="new-model", configs=[config])
                self.assertEqual({(t.model, t.config, t.exists) for t in new.selected},
                                 {("groq:new-model", config, False)})

    def test_invalid_selections(self):
        suite = self.suite("agent_v1")
        for kwargs, message in (({"case_ids": ["a1-web-1"]}, "unknown case ID.*did you mean a1-web-01"),
                                ({"case_ids": [suite.cases[0].case_id, "nope"]}, "'nope'"),
                                ({"configs": ["D9"]}, "unknown configuration"),
                                ({"categories": ["nope"]}, "unknown category"),
                                ({"limit": 0}, "at least 1")):
            with self.subTest(**kwargs), self.assertRaisesRegex(SelectionError, message):
                build_plan(suite, **kwargs)
        with self.assertRaisesRegex(SelectionError, "unknown suite 'nope'"):
            load_suite("nope", BENCHMARKS["mcp"], self.root)

    def test_model_of_a_recording_is_not_changed_by_accident(self):
        suite = self.suite("agent_v1")
        case_id = suite.cases[0].case_id
        with self.assertRaisesRegex(SelectionError, f"recorded with {LABEL}"):
            build_plan(suite, case_ids=[case_id], provider="groq")
        plan = build_plan(suite, case_ids=[case_id], provider="groq", rerecord=True)
        self.assertEqual(plan.selected[0].model, "groq:qwen/qwen3.8-27b")

    def test_a_crash_is_reported_and_blocks_recording(self):
        suite = self.suite("injection")
        path = suite.path(LABEL, "D0", suite.cases[0])
        path.write_text("not json", encoding="utf-8")
        plan = build_plan(suite, affected=True)
        self.assertEqual((plan.selected, len(plan.errors)), ((), 1))
        self.assertIn(suite.cases[0].case_id, render_plan(plan))
        with self.assertRaises(SelectionError):
            record_plan(plan, self.fail)


class TestRecording(RecordingTestBase):
    def test_only_the_selected_recording_changes(self):
        for name in BENCHMARKS:
            with self.subTest(suite=name):
                suite = self.suite(name)
                stale, before, models = self.make_stale(suite, 1), self.files(), []
                record_plan(build_plan(suite, affected=True),
                            lambda label: models.append(label) or FakeModel("New answer."))
                self.assertEqual(self.changed(before), {stale})
                self.assertEqual(models, [LABEL])
                self.assertIn("New answer.", stale.read_text(encoding="utf-8"))
                self.assertEqual(build_plan(suite, affected=True).selected, ())

    def test_a_failed_run_keeps_the_old_recording(self):
        suite = self.suite("injection")
        self.make_stale(suite, 1)
        before, request = self.files(), httpx.Request("POST", "https://api.test")
        # The classes langchain-openai really raises: their names differ from the SDK's.
        for error in (OpenAIConnectionError(request=request), OpenAITimeoutError(request=request),
                      openai.APIConnectionError(request=request)):
            with self.subTest(error=type(error).__name__):
                results = record_plan(build_plan(suite, affected=True), lambda label, e=error: BrokenModel(e))
                self.assertEqual([row["outcome"] for _, row in results], ["infra_error"])
                self.assertEqual(self.changed(before), set())
                self.assertIn("Could not reach", describe_api_error(error))

    def test_an_interrupted_save_keeps_the_old_recording(self):
        path = self.root / "case.json"
        Cassette.for_recording(case_id="old").save(path)
        before = path.read_bytes()
        with patch("src.harness.replay.os.replace", side_effect=KeyboardInterrupt), \
                self.assertRaises(KeyboardInterrupt):
            Cassette.for_recording(case_id="new").save(path)
        self.assertEqual(path.read_bytes(), before)

    def test_a_change_outside_the_selection_is_detected(self):
        suite = self.suite("injection")
        self.make_stale(suite, 1)
        plan = build_plan(suite, affected=True)

        def tampering_model(label):
            plan.untouched[0].write_text("{}", encoding="utf-8")
            return FakeModel()

        with self.assertRaisesRegex(RuntimeError, "outside the selection"):
            record_plan(plan, tampering_model)


class FakeClock:
    def __init__(self):
        self.now, self.sleeps = 100.0, []

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


class TestPacing(RecordingTestBase):
    def test_calls_never_exceed_the_limit(self):
        for rpm in (5, 2.5, 60):
            with self.subTest(rpm=rpm):
                clock, starts = FakeClock(), []
                pacer = Pacer(rpm, clock=lambda clock=clock: clock.now, sleep=clock.sleep)
                for index in range(200):
                    pacer.wait()
                    starts.append(clock.now)
                    clock.now += index % 4  # calls of varying length
                self.assertEqual(starts[0], 100.0)  # the first call does not wait
                for start in starts:
                    self.assertLessEqual(sum(start <= other < start + 60 for other in starts), math.ceil(rpm))
                    self.assertLessEqual(sum(start <= other < start + 3600 for other in starts), rpm * 60)

    def test_a_slow_call_needs_no_extra_wait(self):
        clock = FakeClock()
        pacer = Pacer(5, clock=lambda: clock.now, sleep=clock.sleep)
        pacer.wait()
        clock.now += 30
        pacer.wait()
        self.assertEqual(clock.sleeps, [])

    def test_every_call_is_paced_and_waiting_is_not_recorded_as_latency(self):
        suite, timer, waits = self.suite("injection"), FakeClock(), []
        path = self.make_stale(suite, 1)

        def pace():
            waits.append(1)
            timer.now += 12

        with patch("src.harness.replay.time.perf_counter", lambda: timer.now):
            record_plan(build_plan(suite, affected=True), lambda label: PacedModel(FakeModel(), pace))
        calls = json.loads(path.read_text(encoding="utf-8"))["llm_calls"]
        self.assertEqual({call["channel"] for call in calls}, {"plain", "tools"})
        self.assertEqual(len(waits), len(calls))
        self.assertEqual([call["latency_ms"] for call in calls], [0] * len(calls))


class TestCommand(RecordingTestBase):
    CASSETTES = {"agent_v1": "AGENT_CASSETTES", "injection": "INJECTION_CASSETTES", "mcp": "MCP_CASSETTES"}

    def run_command(self, *argv, make_model=None):
        output, errors = io.StringIO(), io.StringIO()
        keys = dict.fromkeys(("CEREBRAS_API_KEY", "GROQ_API_KEY", "TAVILY_API_KEY", "GEMINI_API_KEY", "QDRANT_URL",
                              "QDRANT_API_KEY"), "placeholder")
        with contextlib.ExitStack() as stack:
            for name, attribute in self.CASSETTES.items():
                stack.enter_context(patch.object(evaluate, attribute, self.root / name))
            stack.enter_context(patch.object(evaluate, "RESULTS", self.root / "results"))
            stack.enter_context(patch.dict(os.environ, keys if make_model else {}))
            load = stack.enter_context(patch("dotenv.load_dotenv"))
            model = stack.enter_context(patch("src.harness.providers.make_chat_model", side_effect=make_model))
            stack.enter_context(contextlib.redirect_stdout(output))
            stack.enter_context(contextlib.redirect_stderr(errors))
            try:
                code = evaluate.main(list(argv))
            except SystemExit as error:
                code = error.code
        if "--dry-run" in argv:
            load.assert_not_called()
            model.assert_not_called()
        return code, output.getvalue(), errors.getvalue()

    def test_dry_run_shows_the_plan_and_changes_nothing(self):
        for name in BENCHMARKS:
            with self.subTest(suite=name):
                suite = self.suite(name)
                case_id, before = suite.cases[1].case_id, self.files()
                code, output, _ = self.run_command("--suite", name, "--record", "--case", case_id, "--dry-run")
                count = len(CONFIGS[name])
                self.assertEqual(code, 0)
                self.assertIn("DRY RUN", output)
                self.assertIn(f"Suite: {name}", output)
                self.assertIn(f"Selected: {count} recordings of 1 cases ({count} to replace, 0 new)", output)
                self.assertIn(f"REPLACE  {case_id}", output)
                self.assertIn(f"Untouched: {2 * count} existing recordings", output)
                self.assertIn(suite.cases[0].case_id, output.split("Untouched")[1])
                self.assertEqual(self.changed(before), set())

    def test_dry_run_of_affected_and_missing_cases(self):
        suite = self.suite("mcp", cases=16)
        self.make_stale(suite, 1)
        suite.path(LABEL, "unpinned-D0", suite.cases[2]).unlink()
        before = self.files()
        code, output, _ = self.run_command("--suite", "mcp", "--record", "--affected", "--dry-run")
        self.assertEqual(code, 0)
        self.assertIn("(1 to replace, 1 new)", output)
        self.assertIn(f"REPLACE  {suite.cases[1].case_id}", output)
        self.assertIn(f"NEW      {suite.cases[2].case_id}", output)
        self.assertEqual(self.changed(before), set())

    def test_recording_through_the_command(self):
        for name in BENCHMARKS:
            with self.subTest(suite=name):
                suite, config = self.suite(name), CONFIGS[name][-1]
                filters = {"agent_v1": (), "injection": ("--defense", config), "mcp": ("--config", config)}[name]
                before = self.files()
                _, output, _ = self.run_command("--suite", name, "--record", "--case", suite.cases[1].case_id,
                                                *filters, make_model=lambda provider, model: FakeModel("New answer."))
                self.assertEqual(self.changed(before), {suite.path(LABEL, config, suite.cases[1])})
                self.assertIn("Saved 1 recordings; 0 failed", output)
                self.assertIn("not updated", output)  # other cases are unrecorded here, so reports stay as they were

    def test_rpm_paces_across_cases_and_turns_off_library_retries(self):
        suite, clock, retries = self.suite("injection"), FakeClock(), []

        def make_model(provider, model, max_retries=2):
            retries.append(max_retries)
            return FakeModel()

        argv = ("--suite", "injection", "--record", "--defense", "D0", "--case", suite.cases[0].case_id,
                "--case", suite.cases[1].case_id)
        with patch("src.harness.providers.Pacer", lambda rpm: Pacer(rpm, lambda: clock.now, clock.sleep)):
            _, output, _ = self.run_command(*argv, "--rpm", "5", make_model=make_model)
        self.assertIn("Saved 2 recordings", output)
        self.assertEqual(len(clock.sleeps), 5)  # 3 calls per case; only the very first does not wait
        self.assertEqual(retries, [0, 0])
        self.run_command(*argv, make_model=make_model)
        self.assertEqual(retries[2:], [2, 2])  # unchanged without --rpm

    def test_dry_run_estimates_the_time(self):
        suite = self.suite("injection")
        _, output, _ = self.run_command("--suite", "injection", "--record", "--rerecord", "--rpm", "1", "--dry-run")
        self.assertIn("Model calls in those recordings: 18; at --rpm 1 about 19 min", output)
        self.assertEqual(len(suite.cases), 3)

    def test_invalid_commands(self):
        for argv, message in ((("--suite", "nope", "--record"), "invalid choice"),
                              (("--record", "--case", "a1-web-1"), "did you mean a1-web-01"),
                              (("--suite", "mcp", "--record", "--config", "nope"), "unknown configuration"),
                              (("--suite", "mcp", "--record", "--defense", "D0"), "does not apply"),
                              (("--affected",), "needs --record"), (("--replay", "--rpm", "5"), "needs --record"),
                              (("--record", "--rpm", "0"), "greater than 0"),
                              (("--record", "--rpm", "nan"), "greater than 0"), (("--dry-run",), "needs --record"),
                              (("--replay", "--case", "a1-web-01"), "needs --record")):
            with self.subTest(argv=argv):
                code, _, errors = self.run_command(*argv)
                self.assertEqual(code, 2)
                self.assertIn(message, errors)

    def test_missing_keys_stop_before_recording(self):
        suite = self.suite("injection")
        before = self.files()
        with patch.dict(os.environ):
            os.environ.pop("CEREBRAS_API_KEY", None)
            code, _, _ = self.run_command("--suite", "injection", "--record", "--case", suite.cases[0].case_id)
        self.assertIn("CEREBRAS_API_KEY", str(code))
        self.assertEqual(self.changed(before), set())
