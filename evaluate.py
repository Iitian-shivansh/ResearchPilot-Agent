"""ResearchPilot evaluation runner.

Three modes:

- default (offline): the milestone2 **grader self-test**. Fixture states are
  built from each case's expected values; the agent is never run. This checks
  the grader and metrics code, not the agent.
- ``--replay``: the agent_v1 suite. The real agent graph runs end to end on
  recorded model and tool responses (cassettes), offline and deterministic.
- ``--record``: runs a suite against live providers and writes the cassettes
  that ``--replay`` uses. Needs API keys (agent_v1 also needs the benchmark KB
  collection). Existing cassettes are replaced only when asked for with
  ``--case``, ``--affected`` or ``--rerecord``; ``--dry-run`` previews the choice.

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


def _reports_allowed(rows, write_outputs: bool, complete_only: bool) -> bool:
    """After a partial recording, keep the tracked reports until every case replays again."""

    stale = sum(row["outcome"] in {"mismatch", "not_recorded", "error"} for row in rows)
    if write_outputs and complete_only and stale:
        print(f"Reports in results/ not updated: {stale} recordings still do not replay.")
        return False
    return write_outputs


def run_agent_suite(categories=None, limit=None, write_outputs: bool = True, complete_only: bool = False) -> int:
    """Replay (offline) the agent_v1 suite through the real graph."""

    from src.evals.agent_runs import load_agent_benchmark, render_markdown, run_suite, summarize
    from src.tools import get_tools

    meta, cases = load_agent_benchmark(AGENT_BENCHMARK)
    if categories:
        cases = tuple(case for case in cases if case.category in categories)
    if limit:
        cases = cases[:limit]
    if not cases:
        raise ValueError("no agent_v1 cases selected")
    rows = run_suite("replay", cases, AGENT_CASSETTES, tools_factory=get_tools)
    thresholds = (
        json.loads(AGENT_THRESHOLDS.read_text(encoding="utf-8")) if AGENT_THRESHOLDS.exists() else None
    )
    summary = summarize(rows, thresholds)
    markdown = render_markdown(meta, rows, summary)
    partial = bool(categories or limit)
    if _reports_allowed(rows, write_outputs and not partial, complete_only):
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "agent_v1_replay.json").write_text(
            json.dumps({"benchmark": meta["benchmark_version"], "mode": "replay", "network": False,
                        "summary": summary, "results": rows}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (RESULTS / "agent_v1_replay.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    return 0 if summary["regression_passed"] else 1


def run_injection_suite(write_outputs: bool = True, complete_only: bool = False) -> int:
    """Replay every recorded injection_v1 configuration through the real graph, offline."""

    from src.evals.injection import (
        load_injection_benchmark, model_slug, recorded_configurations, render_markdown, run_suite,
        summarize,
    )

    meta, all_cases = load_injection_benchmark(INJECTION_BENCHMARK)
    results = {}
    for slug, defense in recorded_configurations(INJECTION_CASSETTES):
        rows = run_suite("replay", all_cases, meta, INJECTION_CASSETTES, slug, defense)
        results[(model_slug(slug), defense)] = (rows, summarize(rows))
    markdown = render_markdown(meta, results)
    failed = [f"{m}/{d}" for (m, d), (_, s) in results.items() if s["mismatches"] or s["errors"]]
    all_rows = [row for rows, _ in results.values() for row in rows]
    if results and _reports_allowed(all_rows, write_outputs, complete_only):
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


def run_mcp_suite(write_outputs: bool = True, complete_only: bool = False) -> int:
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
    all_rows = [row for rows, _ in results.values() for row in rows]
    if results and _reports_allowed(all_rows, write_outputs, complete_only):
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


def run_recording(args) -> int:
    """Plan a recording, show the plan, and (unless --dry-run) record exactly that plan."""

    from src.evals.recording import NOT_SAVED, build_plan, load_suite, record_plan, render_plan, split_label

    benchmark, cassettes, replay = {
        "agent_v1": (AGENT_BENCHMARK, AGENT_CASSETTES, run_agent_suite),
        "injection": (INJECTION_BENCHMARK, INJECTION_CASSETTES, run_injection_suite),
        "mcp": (MCP_BENCHMARK, MCP_CASSETTES, run_mcp_suite),
    }[args.suite]
    plan = build_plan(
        load_suite(args.suite, benchmark, cassettes), case_ids=args.case or (), affected=args.affected,
        rerecord=args.rerecord, provider=args.provider, model=args.model,
        configs=args.defense or args.config or (), categories=args.category or (), limit=args.limit,
    )
    if args.dry_run:
        print("DRY RUN: no model or tool is called and no file is changed.\n")
    print(render_plan(plan, args.rpm), flush=True)
    if plan.errors:
        print("\nNothing will be recorded until these errors are fixed.")
        return 1
    if args.dry_run:
        return 0
    if not plan.selected:
        print("\nNothing to record. To replace existing recordings, use --affected, --case or --rerecord.")
        return 0

    from dotenv import load_dotenv

    from src.harness.providers import PacedModel, Pacer, get_provider, make_chat_model

    load_dotenv(ROOT / ".env")
    missing = set()
    for label in {target.model for target in plan.selected}:
        key = get_provider(split_label(label)[0]).api_key_env
        # Only agent_v1 uses the live tools; the other suites run on tool doubles.
        missing.update(_check_live_configuration(key) if args.suite == "agent_v1"
                       else [] if os.getenv(key) else [key])
    if missing:
        raise SystemExit("Record mode requires configuration; missing: " + ", ".join(sorted(missing)))
    if args.suite == "agent_v1":
        meta = json.loads(AGENT_BENCHMARK.read_text(encoding="utf-8"))
        os.environ["KB_COLLECTION"] = args.kb_collection or meta.get("kb_collection", "researchpilot_bench")

    def report(target, row):
        print(json.dumps({"case_id": target.case.case_id, "model": target.model, "config": target.config,
                          "saved": row["outcome"] not in NOT_SAVED, "outcome": row["outcome"],
                          "status": row.get("status", ""), "error": row.get("error") or row.get("failures")}),
              flush=True)

    pacer = Pacer(args.rpm) if args.rpm else None  # shared, so pacing continues from case to case

    def make_llm(label):
        if pacer is None:
            return make_chat_model(*split_label(label))
        # The SDK's own retries are requests the pacer cannot see.
        return PacedModel(make_chat_model(*split_label(label), max_retries=0), pacer.wait)

    print("\nRecording:")
    results = record_plan(plan, make_llm, report)
    failed = sum(row["outcome"] in NOT_SAVED for _, row in results)
    print(f"\nSaved {len(results) - failed} recordings; {failed} failed and kept their previous state.")
    print(f"Untouched recordings verified by hash: {len(plan.untouched)}.\n")
    code = replay(write_outputs=not args.no_write, complete_only=True)
    return 1 if failed else code


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run ResearchPilot's Milestone 2 benchmark.")
    parser.add_argument("--live", action="store_true",
                        help="milestone2 against live providers (placeholder questions; prefer --record).")
    parser.add_argument("--record", action="store_true",
                        help="Run a suite live and write cassettes: only missing ones, unless --case, "
                             "--affected or --rerecord is given.")
    parser.add_argument("--replay", action="store_true",
                        help="Replay a suite's cassettes through the real graph, offline.")
    parser.add_argument("--kb-collection", default=None,
                        help="Record mode: Qdrant collection holding benchmark/kb_fixture.")
    parser.add_argument("--provider", choices=("groq", "cerebras"), default=None,
                        help="Record mode: model provider. Default: the one the existing recordings "
                             "used, or groq for new ones.")
    parser.add_argument("--model", default=None, help="Record mode: override the provider's default model.")
    parser.add_argument("--suite", choices=("agent_v1", "injection", "mcp"), default="agent_v1",
                        help="Suite for --record / --replay.")
    parser.add_argument("--defense", action="append", choices=("D0", "D1", "D2", "D3"),
                        help="Injection suite, record mode: only these defenses (default: those already recorded, "
                             "or D0 for a new model).")
    parser.add_argument("--config", action="append",
                        help="MCP suite, record mode: only these configurations, e.g. pinned-D0.")
    parser.add_argument("--case", action="append", metavar="CASE_ID",
                        help="Record mode: only this case, replacing its recordings. Repeatable.")
    parser.add_argument("--affected", action="store_true",
                        help="Record mode: only recordings that are missing or no longer replay.")
    parser.add_argument("--rerecord", action="store_true",
                        help="Record mode: replace every selected recording, even with another model.")
    parser.add_argument("--rpm", type=float, default=None,
                        help="Record mode: at most this many model calls per minute, evenly spaced (2.5 also "
                             "stays under 150 per hour). Turns off the provider library's own retries.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Record mode: show what would be recorded; no API calls, no changes.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit selected benchmark cases; in record mode, the number of recordings.")
    parser.add_argument("--category", action="append", help="Restrict cases by category.")
    parser.add_argument(
        "--no-write", action="store_true",
        help="Offline mode: print results without rewriting EVALUATION.md / evaluation-results.json.",
    )
    parser.add_argument(
        "--thresholds", default=None,
        help="Live mode: JSON thresholds file; when given, missed thresholds fail the run.",
    )
    args = parser.parse_args(argv)
    selected = set(args.category or [])
    if sum((args.live, args.record, args.replay)) > 1:
        parser.error("choose at most one of --live, --record, --replay")
    if not args.record:
        for option in ("case", "affected", "dry_run", "rerecord", "defense", "config", "rpm"):
            if getattr(args, option) is not None and getattr(args, option) is not False:
                parser.error(f"--{option.replace('_', '-')} needs --record")
    for option, suite in (("defense", "injection"), ("config", "mcp"), ("category", "agent_v1")):
        if getattr(args, option) and args.suite != suite:
            parser.error(f"--{option} does not apply to the {args.suite} suite")
    if args.rpm is not None and not 0 < args.rpm < float("inf"):
        parser.error("--rpm must be greater than 0")
    if args.record:
        from src.evals.recording import SelectionError

        try:
            return run_recording(args)
        except SelectionError as error:
            parser.error(str(error))
    if args.replay:
        if args.suite == "agent_v1":
            return run_agent_suite(selected or None, args.limit, not args.no_write)
        return (run_mcp_suite if args.suite == "mcp" else run_injection_suite)(not args.no_write)
    if args.suite != "agent_v1":
        parser.error(f"the {args.suite} suite needs --replay or --record")
    if args.live:
        return run_live_evaluation(args.limit, selected, args.thresholds)
    return run_offline_evaluation(selected or None, write_outputs=not args.no_write)


if __name__ == "__main__":
    raise SystemExit(main())
