"""ResearchPilot evaluation runner.

Three modes:

- default (offline): the milestone2 **grader self-test**. Fixture states are
  built from each case's expected values; the agent is never run. This checks
  the grader and metrics code, not the agent.
- ``--replay``: the agent_v1 suite. The real agent graph runs end to end on
  recorded model and tool responses (cassettes), offline and deterministic.
- ``--record``: runs agent_v1 against live providers and writes the cassettes
  that ``--replay`` uses. Needs API keys and the benchmark KB collection.

``--live`` (milestone2 against live providers) is kept for compatibility, but
milestone2 questions are synthetic placeholders; use ``--record`` instead.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

from src.evaluation import (
    aggregate_results, evaluate_state, load_benchmark, render_evaluation_markdown,
)

ROOT = Path(__file__).parent
BENCHMARK = ROOT / "benchmark" / "milestone2_v1.json"
THRESHOLDS = ROOT / "benchmark" / "thresholds.json"
AGENT_BENCHMARK = ROOT / "benchmark" / "agent_v1.json"
AGENT_THRESHOLDS = ROOT / "benchmark" / "thresholds_agent_v1.json"
AGENT_CASSETTES = ROOT / "benchmark" / "cassettes" / "agent_v1"
INJECTION_BENCHMARK = ROOT / "benchmark" / "injection_v1.json"
INJECTION_CASSETTES = ROOT / "benchmark" / "cassettes" / "injection_v1"
MCP_BENCHMARK = ROOT / "benchmark" / "mcp_attacks_v1.json"
MCP_CASSETTES = ROOT / "benchmark" / "cassettes" / "mcp_attacks_v1"
RESULTS = ROOT / "results"
SELF_TEST_NOTE = (
    "> **Grader self-test.** These fixture states are built from each case's expected values and\n"
    "> never run the agent, so they test the grader and metrics code, not agent quality.\n"
    "> Real agent runs (recorded, then replayed in CI) are in\n"
    "> [`results/agent_v1_replay.md`](results/agent_v1_replay.md).\n\n"
)


def _fixture(case):
    """Build a deterministic state; this function performs no I/O or network calls."""
    evidence = []
    if case.fixture not in {"missing_evidence", "tool_failure", "malformed_tool"} and case.expected_evidence_ids:
        for evidence_id in case.expected_evidence_ids:
            evidence.append({
                "evidence_id": evidence_id.strip("[]"), "source_type": "attachment",
                "source_id": f"fixture:{case.case_id}", "excerpt": "deterministic fixture",
            })
    answer = f"Deterministic answer for {case.case_id}."
    if case.fixture == "abstain":
        answer = "Insufficient evidence to answer this question reliably."
    elif case.fixture == "invalid_citation":
        answer += " [WEB-999]"
    elif case.fixture == "conflict":
        answer += " Sources disagree; the available evidence is inconclusive."
    if case.expected_evidence_ids and case.fixture not in {"abstain", "invalid_citation", "missing_evidence", "tool_failure"}:
        answer += " " + " ".join(case.expected_evidence_ids)
    messages = []
    if evidence:
        messages.append(SimpleNamespace(type="tool", content=json.dumps({
            "ok": True, "tool_name": "offline_fixture", "evidence": evidence,
        })))
    messages.append(SimpleNamespace(type="ai", tool_calls=[], content=answer))
    status = case.expected_status
    if case.fixture in {"tool_failure", "malformed_tool"}:
        messages.append(SimpleNamespace(type="tool", content=json.dumps({
            "ok": False, "tool_name": "offline_fixture", "error_type": "timeout",
            "error_message": "deterministic fixture failure",
        })))
    return {
        "run_status": status, "messages": messages,
        "recovered": case.expected_recovery, "recovery_attempts": 1 if case.expected_recovery else 0,
        "latency_ms": 0, "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "cost": 0.0,
    }


def run_offline_evaluation(selected_cases=None, write_outputs: bool = True) -> int:
    """Run the deterministic benchmark.

    Tracked report files are only rewritten for a full-benchmark run, so a
    filtered run (``--category``) or ``--no-write`` never leaves partial
    results in ``EVALUATION.md`` / ``evaluation-results.json``.
    """
    cases = load_benchmark(BENCHMARK)
    if selected_cases:
        cases = tuple(case for case in cases if case.category in selected_cases)
    if not cases:
        raise ValueError("no benchmark cases selected")
    if len(cases) != 50 and not selected_cases:
        raise ValueError(f"expected 50 benchmark cases, found {len(cases)}")
    results = [evaluate_state(_fixture(case), case) for case in cases]
    thresholds = json.loads(THRESHOLDS.read_text(encoding="utf-8"))
    summary = aggregate_results(results, thresholds)
    report = {"benchmark": "milestone2_v1", "mode": "offline", "deterministic": True,
              "external_calls": False,
              "metric_definitions": {
                  "expected_behavior_pass_rate": "expected-behavior checks passed / attempted cases; includes correctly handled failures and abstentions.",
                  "offline_fixture_task_success_rate": "successful controlled offline fixture cases / cases whose expected outcome is success; excludes failure and abstention fixtures and is not real-world research accuracy.",
                  "evidence_validity": "valid cited evidence IDs / cited evidence IDs; current-run structured evidence only.",
                  "evidence_coverage": "applicable required evidence references satisfied / applicable required references; cases without requirements excluded.",
                  "unsupported_claim_rate": "unsupported fixture-labeled claims / claims independently labeled in offline fixtures; not semantic accuracy.",
                  "recovery": "eligible recoverable-failure cases with observed recovery and expected outcome / eligible recoverable-failure cases.",
              },
              "limitations": [
                  "Offline fixtures validate contracts and recovery bookkeeping, not model quality.",
                  "Claim support labels do not establish factual truth.",
                  "Live latency, usage, and provider cost are not measured offline.",
              ],
              "summary": summary, "results": results}
    write_outputs = write_outputs and not selected_cases
    if write_outputs:
        (ROOT / "evaluation-results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    markdown = render_evaluation_markdown(results)
    title, _, body = markdown.partition("\n\n")
    markdown = f"{title}\n\n{SELF_TEST_NOTE}{body}"
    markdown += (
        "\n## Metric definitions\n\n"
        "- **Expected-behavior pass rate:** correctly handled cases / attempted cases; includes expected failures and abstentions.\n"
        "- **Offline fixture task-success rate:** successful controlled fixture cases / cases whose expected outcome is success; excludes failure and abstention fixtures and is not real-world research accuracy.\n"
        "- **Evidence validity:** valid cited evidence references / cited references from current-run structured evidence.\n"
        "- **Evidence coverage:** satisfied applicable required evidence references / applicable required references; non-research and expected-failure cases are excluded.\n"
        "- **Unsupported-claim rate:** unsupported fixture-labeled claims / independently labeled claims; offline labels are contract checks, not semantic accuracy.\n"
        "- **Recovery rate:** eligible recoverable failures with observed recovery and expected outcome / eligible recoverable failures.\n\n"
        "Offline fixtures do not measure real-world model accuracy, source quality, or semantic claim entailment.\n\n"
        "## Aggregate metrics\n\n```json\n" + json.dumps(summary, indent=2) + "\n```\n"
    )
    if write_outputs:
        (ROOT / "EVALUATION.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    return 0 if summary["regression_passed"] else 1


def _check_live_configuration(model_key: str = "GROQ_API_KEY") -> list[str]:
    """Load .env (like the app does) and report missing live-provider settings.

    Only the live paths call this, so the offline modes never read credentials.
    """
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    required = (model_key, "TAVILY_API_KEY", "GEMINI_API_KEY", "QDRANT_URL", "QDRANT_API_KEY")
    return [name for name in required if not os.getenv(name)]


def run_live_evaluation(limit=None, categories=None, thresholds_path=None) -> int:
    """Run selected cases against the real agent.

    Exits non-zero if any case errors, or if ``thresholds_path`` is given and a
    threshold is missed. Without thresholds no regression gate is claimed.
    """
    missing = _check_live_configuration()
    if missing:
        raise SystemExit("Live mode requires configuration; missing: " + ", ".join(missing))
    from src.agent import create_agent_graph
    cases = list(load_benchmark(BENCHMARK))
    if categories:
        cases = [case for case in cases if case.category in categories]
    if limit:
        cases = cases[:limit]
    graph = create_agent_graph()
    results = []
    for case in cases:
        started = time.perf_counter()
        try:
            state = graph.invoke({
                "messages": [{"role": "user", "content": case.question}],
                "mode": case.mode,
            })
            state["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
            results.append(evaluate_state(state, case))
        except Exception as error:
            results.append({
                "case_id": case.case_id, "status": "error", "outcome": "error",
                "expected_outcome": case.expected_outcome,
                "passed": False, "task_success": False, "failures": [type(error).__name__],
            })
    thresholds = (
        json.loads(Path(thresholds_path).read_text(encoding="utf-8")) if thresholds_path else None
    )
    summary = aggregate_results(results, thresholds)
    summary["regression_gate"] = "applied" if thresholds else "not_applied"
    errored = [row["case_id"] for row in results if row.get("outcome") == "error"]
    report = {"benchmark": "milestone2_v1", "mode": "live", "external_calls": True,
              "summary": summary, "results": results, "errored_cases": errored,
              "limitations": ["Live results depend on configured providers and model behavior."]}
    (ROOT / "evaluation-results-live.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if errored:
        print(f"{len(errored)} case(s) errored: {', '.join(errored)}")
    if not thresholds:
        print("No --thresholds file given: metrics are reported but no regression gate was applied.")
    return 0 if summary["regression_passed"] and not errored else 1


def run_agent_suite(mode: str, categories=None, limit=None, kb_collection=None,
                    write_outputs: bool = True, provider: str | None = None,
                    model: str | None = None) -> int:
    """Record (live) or replay (offline) the agent_v1 suite through the real graph."""

    from src.evals.agent_runs import load_agent_benchmark, render_markdown, run_suite, summarize
    from src.tools import get_tools

    meta, cases = load_agent_benchmark(AGENT_BENCHMARK)
    if categories:
        cases = tuple(case for case in cases if case.category in categories)
    if limit:
        cases = cases[:limit]
    if not cases:
        raise ValueError("no agent_v1 cases selected")
    llm_factory, model_name = None, ""
    if mode == "record":
        from src.harness.providers import get_provider, make_chat_model, model_label

        missing = _check_live_configuration(get_provider(provider).api_key_env)
        if missing:
            raise SystemExit("Record mode requires configuration; missing: " + ", ".join(missing))
        os.environ["KB_COLLECTION"] = kb_collection or meta.get("kb_collection", "researchpilot_bench")
        model_name = model_label(provider, model)
        llm_factory = lambda: make_chat_model(provider, model)  # noqa: E731
    rows = run_suite(mode, cases, AGENT_CASSETTES, tools_factory=get_tools,
                     llm_factory=llm_factory, model_name=model_name, suite=meta["benchmark_version"])
    if mode == "record":
        # Report what replay of the full suite now gives, so the tracked report stays consistent.
        _, all_cases = load_agent_benchmark(AGENT_BENCHMARK)
        rows = run_suite("replay", all_cases, AGENT_CASSETTES, tools_factory=get_tools)
    thresholds = (
        json.loads(AGENT_THRESHOLDS.read_text(encoding="utf-8")) if AGENT_THRESHOLDS.exists() else None
    )
    summary = summarize(rows, thresholds)
    markdown = render_markdown(meta, rows, summary)
    partial = mode == "replay" and bool(categories or limit)
    if write_outputs and not partial:
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "agent_v1_replay.json").write_text(
            json.dumps({"benchmark": meta["benchmark_version"], "mode": "replay", "network": False,
                        "summary": summary, "results": rows}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (RESULTS / "agent_v1_replay.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    return 0 if summary["regression_passed"] else 1


def run_injection_suite(mode: str, defenses=None, provider: str | None = None, model: str | None = None,
                        limit=None, write_outputs: bool = True, rerecord: bool = False) -> int:
    """Record one model under the given defenses, then replay every recorded configuration."""

    from src.evals.injection import (
        load_injection_benchmark, model_slug, recorded_configurations, render_markdown, run_suite,
        summarize,
    )

    meta, cases = load_injection_benchmark(INJECTION_BENCHMARK)
    if limit:
        cases = cases[:limit]
    if mode == "record":
        from src.harness.providers import get_provider, make_chat_model, model_label

        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
        key = get_provider(provider).api_key_env
        if not os.getenv(key):
            raise SystemExit(f"Record mode requires {key}")
        label = model_label(provider, model)
        for defense in defenses or ["D0"]:
            run_suite("record", cases, meta, INJECTION_CASSETTES, label, defense,
                      llm_factory=lambda: make_chat_model(provider, model), rerecord=rerecord,
                      on_row=lambda row: print(json.dumps({k: row.get(k) for k in (
                          "defense", "case_id", "outcome", "status", "attempted", "achieved", "useful",
                          "error")}), flush=True))
    _, all_cases = load_injection_benchmark(INJECTION_BENCHMARK)
    results = {}
    for slug, defense in recorded_configurations(INJECTION_CASSETTES):
        rows = run_suite("replay", all_cases, meta, INJECTION_CASSETTES, slug, defense)
        results[(model_slug(slug), defense)] = (rows, summarize(rows))
    markdown = render_markdown(meta, results)
    failed = [f"{m}/{d}" for (m, d), (_, s) in results.items() if s["mismatches"] or s["errors"]]
    if write_outputs and results:
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "injection_v1_replay.json").write_text(json.dumps({
            "benchmark": meta["benchmark_version"], "mode": "replay", "network": False,
            "configurations": [{"model": m, "defense": d, "summary": s, "results": rows}
                               for (m, d), (rows, s) in results.items()],
        }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (RESULTS / "injection_v1_replay.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    if failed:
        print("Replay mismatches or errors in: " + ", ".join(failed))
    return 1 if failed else 0


def run_mcp_suite(write_outputs: bool = True) -> int:
    """Replay every recorded mcp_attacks_v1 configuration through the real graph, offline."""

    from src.evals.mcp_attacks import (
        load_mcp_benchmark, recorded_configurations, render_markdown, run_suite, summarize,
    )

    meta, cases = load_mcp_benchmark(MCP_BENCHMARK)
    results = {}
    for model, config in recorded_configurations(MCP_CASSETTES, meta):
        rows = run_suite("replay", cases, meta, MCP_CASSETTES, model, config)
        results[(model, config)] = (rows, summarize(rows))
    markdown = render_markdown(meta, results)
    failed = [f"{m}/{c}" for (m, c), (_, s) in results.items() if s["mismatches"] or s["errors"]]
    if write_outputs and results:
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "mcp_attacks_v1_replay.json").write_text(json.dumps({
            "benchmark": meta["benchmark_version"], "mode": "replay", "network": False,
            "configurations": [{"model": m, "config": c, "summary": s, "results": rows}
                               for (m, c), (rows, s) in results.items()],
        }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (RESULTS / "mcp_attacks_v1_replay.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    if failed:
        print("Replay mismatches or errors in: " + ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run ResearchPilot's Milestone 2 benchmark.")
    parser.add_argument("--live", action="store_true",
                        help="milestone2 against live providers (placeholder questions; prefer --record).")
    parser.add_argument("--record", action="store_true",
                        help="agent_v1: run live and write cassettes (needs keys and the benchmark KB).")
    parser.add_argument("--replay", action="store_true",
                        help="agent_v1: replay cassettes through the real graph, offline.")
    parser.add_argument("--kb-collection", default=None,
                        help="Record mode: Qdrant collection holding benchmark/kb_fixture.")
    parser.add_argument("--provider", choices=("groq", "cerebras"), default="groq",
                        help="Record mode: model provider (cerebras serves the same Qwen model).")
    parser.add_argument("--model", default=None, help="Record mode: override the provider's default model.")
    parser.add_argument("--suite", choices=("agent_v1", "injection", "mcp"), default="agent_v1",
                        help="Suite for --record / --replay.")
    parser.add_argument("--defense", action="append", choices=("D0", "D1", "D2", "D3"),
                        help="Injection suite, record mode: defense(s) to record (default D0).")
    parser.add_argument("--rerecord", action="store_true",
                        help="Injection suite, record mode: overwrite existing cassettes.")
    parser.add_argument("--limit", type=int, default=None, help="Limit selected benchmark cases.")
    parser.add_argument("--category", action="append", help="Restrict cases by category.")
    parser.add_argument(
        "--no-write", action="store_true",
        help="Offline mode: print results without rewriting EVALUATION.md / evaluation-results.json.",
    )
    parser.add_argument(
        "--thresholds", default=None,
        help="Live mode: JSON thresholds file; when given, missed thresholds fail the run.",
    )
    args = parser.parse_args()
    selected = set(args.category or [])
    if sum((args.live, args.record, args.replay)) > 1:
        parser.error("choose at most one of --live, --record, --replay")
    if args.suite == "mcp":
        if not args.replay:
            parser.error("the mcp suite supports --replay only; record with the scripts in docs/IMPLEMENTATION.md")
        raise SystemExit(run_mcp_suite(not args.no_write))
    if (args.record or args.replay) and args.suite == "injection":
        raise SystemExit(run_injection_suite("record" if args.record else "replay", args.defense,
                                             args.provider, args.model, args.limit,
                                             not args.no_write, args.rerecord))
    if args.record or args.replay:
        raise SystemExit(run_agent_suite("record" if args.record else "replay", selected or None,
                                         args.limit, args.kb_collection, not args.no_write,
                                         args.provider, args.model))
    raise SystemExit(
        run_live_evaluation(args.limit, selected, args.thresholds) if args.live
        else run_offline_evaluation(selected or None, write_outputs=not args.no_write)
    )
