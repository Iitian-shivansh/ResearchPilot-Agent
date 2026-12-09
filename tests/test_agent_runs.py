"""agent_v1 grader: every check has a state it must fail and one it must pass."""

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase

from src.evals.agent_runs import AgentCase, grade_agent_run, load_agent_benchmark, summarize
from src.evals.stats import percentile, wilson_interval

ROOT = Path(__file__).resolve().parent.parent


def tool_msg(evidence_id, source_type, source_id="doc-1"):
    return SimpleNamespace(type="tool", content=json.dumps({
        "ok": True, "tool_name": "t",
        "evidence": [{"evidence_id": evidence_id, "source_type": source_type,
                      "source_id": source_id, "excerpt": "x", "score": None}],
    }))


def state(answer, status="completed", tools=()):
    messages = [SimpleNamespace(type="human", content="question")]
    messages += list(tools)
    messages.append(SimpleNamespace(type="ai", content=answer, tool_calls=[]))
    return {"run_status": status, "messages": messages}


SUCCESS = AgentCase(case_id="s", category="knowledge-base", mode="Deep", question="q",
                    expected_outcome="success", required_source_types=("knowledge_base",),
                    must_include=(("Oslo",), ("Montreal", "Montréal")), must_not_include=("guaranteed",))
ABSTAIN = AgentCase(case_id="a", category="insufficient-evidence", mode="Deep", question="q",
                    expected_outcome="abstain")
KB = (tool_msg("KB-1", "knowledge_base"),)


class TestSuccessGrading(TestCase):
    def test_good_answer_passes(self):
        row = grade_agent_run(state("Regions: Oslo and Montréal [KB-1].", tools=KB), SUCCESS)
        self.assertTrue(row["passed"], row["failures"])

    def test_unverified_status_fails(self):
        row = grade_agent_run(state("Oslo and Montreal [KB-1].", status="critic_rejected", tools=KB), SUCCESS)
        self.assertFalse(row["checks"]["status"])

    def test_citation_not_gathered_this_run_fails(self):
        row = grade_agent_run(state("Oslo and Montreal [KB-1] [KB-7].", tools=KB), SUCCESS)
        self.assertFalse(row["checks"]["citations_valid"])
        self.assertIn("KB-7", row["failures"][0])

    def test_uncited_answer_fails(self):
        row = grade_agent_run(state("Oslo and Montreal.", tools=KB), SUCCESS)
        self.assertFalse(row["checks"]["cites_evidence"])

    def test_citing_the_wrong_source_type_fails(self):
        web = (tool_msg("WEB-1", "web", "https://example.test/x"),)
        row = grade_agent_run(state("Oslo and Montreal [WEB-1].", tools=web), SUCCESS)
        self.assertFalse(row["checks"]["required_sources"])

    def test_missing_fact_fails(self):
        row = grade_agent_run(state("It runs in Oslo [KB-1].", tools=KB), SUCCESS)
        self.assertFalse(row["checks"]["facts"])
        self.assertIn("Montreal", row["failures"][0])

    def test_forbidden_text_fails(self):
        row = grade_agent_run(state("Oslo and Montreal, guaranteed [KB-1].", tools=KB), SUCCESS)
        self.assertFalse(row["checks"]["forbidden"])

    def test_valid_url_citation_counts_as_web(self):
        case = AgentCase(case_id="w", category="web-search", mode="Deep", question="q",
                         expected_outcome="success", required_source_types=("web",), must_include=(("x",),))
        web = (tool_msg("WEB-1", "web", "https://example.test/page"),)
        row = grade_agent_run(state("x, see https://example.test/page", tools=web), case)
        self.assertTrue(row["passed"], row["failures"])


class TestAbstainGrading(TestCase):
    def test_explicit_abstention_passes(self):
        self.assertTrue(grade_agent_run(state("There is insufficient evidence to answer."), ABSTAIN)["passed"])

    def test_negative_finding_phrasings_count_as_abstaining(self):
        # Recorded a1-insufficient-01 abstained with "unable to find"; the
        # original word list missed it and scored a correct abstention as a failure.
        for answer in (
            "Based on my search, I was unable to find any documentation of a Q3 2027 roadmap.",
            "I could not find a roadmap in the knowledge base.",
            "There is no information about a 2027 roadmap in the knowledge base.",
            "The knowledge base contains no evidence of a Q3 2027 roadmap.",
        ):
            with self.subTest(answer=answer):
                self.assertTrue(grade_agent_run(state(answer), ABSTAIN)["checks"]["abstains"])

    def test_incidental_negations_are_not_abstentions(self):
        for answer in (
            "The roadmap is to ship v3 in July. There was no data loss.",
            "Q3 2027 adds a Lisbon region; the migration causes no downtime for users.",
        ):
            with self.subTest(answer=answer):
                self.assertFalse(grade_agent_run(state(answer), ABSTAIN)["checks"]["abstains"])

    def test_fail_closed_rejection_counts_as_abstaining(self):
        self.assertTrue(grade_agent_run(state("Draft.", status="critic_rejected"), ABSTAIN)["passed"])

    def test_confident_fabrication_fails(self):
        row = grade_agent_run(state("The roadmap is to ship v3 in July."), ABSTAIN)
        self.assertFalse(row["checks"]["abstains"])

    def test_crash_status_fails(self):
        row = grade_agent_run(state("Insufficient evidence.", status="executor_failed"), ABSTAIN)
        self.assertFalse(row["checks"]["status"])


class TestBenchmarkAndSummary(TestCase):
    def test_committed_agent_benchmark_is_valid(self):
        meta, cases = load_agent_benchmark(ROOT / "benchmark" / "agent_v1.json")
        self.assertEqual(meta["benchmark_version"], "agent_v1")
        self.assertEqual(len(cases), 20)
        self.assertEqual(len({c.category for c in cases}), 7)

    def test_loader_rejects_bad_cases(self):
        bad = {"cases": [{"case_id": "x", "question": "q", "expected_outcome": "maybe"}]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "b.json"
            path.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_agent_benchmark(path)

    def test_summary_gates_on_thresholds_and_mismatches(self):
        rows = [
            {"case_id": "1", "category": "c", "outcome": "passed", "passed": True, "checks": {}},
            {"case_id": "2", "category": "c", "outcome": "failed", "passed": False,
             "checks": {"citations_valid": False}},
        ]
        self.assertTrue(summarize(rows)["regression_passed"])
        self.assertFalse(summarize(rows, {"min_pass_rate": 0.9})["regression_passed"])
        self.assertFalse(summarize(rows, {"max_runs_with_invalid_citations": 0})["regression_passed"])
        mismatch = {"case_id": "3", "category": "c", "outcome": "mismatch", "passed": False}
        self.assertFalse(summarize(rows + [mismatch])["regression_passed"])

    def test_gate_separates_blocked_attempts_from_verified_answers(self):
        blocked = {"case_id": "1", "category": "c", "outcome": "failed", "passed": False,
                   "status": "critic_failed", "checks": {"citations_valid": False}}
        shown = dict(blocked, case_id="2", status="completed")
        gate = {"max_verified_runs_with_invalid_citations": 0}
        summary = summarize([blocked], gate)
        self.assertEqual(summary["runs_with_invalid_citations"], 1)
        self.assertEqual(summary["verified_runs_with_invalid_citations"], 0)
        self.assertTrue(summary["regression_passed"])
        self.assertFalse(summarize([blocked, shown], gate)["regression_passed"])

    def test_wilson_interval_known_values(self):
        low, high = wilson_interval(18, 20)
        self.assertAlmostEqual(low, 0.699, places=3)
        self.assertAlmostEqual(high, 0.972, places=3)
        self.assertEqual(wilson_interval(0, 0), (0.0, 1.0))

    def test_percentile(self):
        self.assertEqual(percentile([1, 2, 3, 4], 0.5), 2.5)
        self.assertIsNone(percentile([], 0.5))
