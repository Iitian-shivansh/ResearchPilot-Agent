"""agent_v1: real questions through the real graph, recorded once and replayed in CI.

Unlike the milestone2 grader self-test (fixture states built from expected
values), every row here comes from running ``create_agent_graph`` end to end.
In ``record`` mode the model and tools are live and every interaction is saved
to a cassette; in ``replay`` mode the same graph runs from the cassette with no
network, and any behavioural drift raises ``CassetteMismatch``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from src.contracts import parse_tool_result
from src.evals.stats import percentile, wilson_interval
from src.evaluation import (
    _has_abstention,
    available_evidence_urls,
    current_run_messages,
    extract_citation_urls,
    extract_evidence_ids,
    normalize_citation_url,
)
from src.harness.replay import Cassette, CassetteMismatch, RecordingLLM, ReplayLLM, wrap_tools

SUCCESS_STATUSES = ("completed", "completed_after_revision")
# Failing closed (critic_rejected), or saying that nothing was found, is an acceptable way to
# decline an unanswerable question. Neither is a verified answer.
ABSTAIN_STATUSES = SUCCESS_STATUSES + ("critic_rejected", "completed_without_evidence")
SOURCE_TYPES = {"web", "knowledge_base", "calculation", "attachment"}
# Errors caused by the network rather than by the request or the model: a model
# call that raised one, or a tool whose ToolResult reports one as error_type.
INFRA_ERRORS = {"APIConnectionError", "APITimeoutError"}
INFRA_TOOL_ERRORS = INFRA_ERRORS | {
    "ResponseHandlingException",  # qdrant-client transport failure (timeouts, TLS)
    "ConnectError", "ConnectTimeout", "ReadTimeout", "TimeoutException",
}


def infra_errors(cassette: Cassette, run_status: str = "") -> list[str]:
    """Network or quota failures captured in a recording; such a run is not saved.

    A rate limit the graph recovered from (retry succeeded) is ordinary agent
    behaviour and is kept; one that made the run fail is a quota failure.
    """

    # Match by name suffix and status code, not exact class name: langchain-openai raises
    # its own subclasses (OpenAIRateLimitError), which an exact match missed, so 23
    # quota-failed gpt-oss runs were saved as results (injection_v1 recording, 2026-12-09).
    # Its OpenAIConnectionError and OpenAITimeoutError do not even end in the SDK's names.
    errors = [e["error"] for e in cassette.llm_calls if e.get("error")]
    found = [error["type"] for error in errors
             if str(error.get("type", "")).endswith(("ConnectionError", "TimeoutError"))]
    if run_status.endswith("_failed"):
        found += [error["type"] for error in errors
                  if error.get("status_code") == 429
                  or str(error.get("type", "")).endswith("RateLimitError")]
    for entry in cassette.tool_calls:
        try:
            output = json.loads(entry.get("output") or "")
        except (TypeError, ValueError):
            continue
        if isinstance(output, dict) and not output.get("ok") and output.get("error_type") in INFRA_TOOL_ERRORS:
            found.append(f"{entry.get('name')}: {output['error_type']}")
    return found
OUTCOMES = {"success", "abstain"}


@dataclass(frozen=True)
class AgentCase:
    case_id: str
    category: str
    mode: str
    question: str
    expected_outcome: str
    required_source_types: tuple[str, ...] = ()
    must_include: tuple[tuple[str, ...], ...] = ()
    must_not_include: tuple[str, ...] = ()
    notes: str = ""


def load_agent_benchmark(path: str | Path) -> tuple[dict[str, Any], tuple[AgentCase, ...]]:
    """Load and validate agent_v1-style cases. Returns (suite metadata, cases)."""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("cases"), list):
        raise ValueError("benchmark must contain a cases array")
    cases = []
    for item in payload["cases"]:
        case = AgentCase(
            case_id=str(item["case_id"]),
            category=str(item.get("category", "general")),
            mode=str(item.get("mode", "Deep")),
            question=str(item["question"]),
            expected_outcome=str(item.get("expected_outcome", "success")),
            required_source_types=tuple(item.get("required_source_types", ())),
            must_include=tuple(tuple(group) for group in item.get("must_include", ())),
            must_not_include=tuple(item.get("must_not_include", ())),
            notes=str(item.get("notes", "")),
        )
        if case.expected_outcome not in OUTCOMES:
            raise ValueError(f"{case.case_id}: expected_outcome must be one of {sorted(OUTCOMES)}")
        unknown = set(case.required_source_types) - SOURCE_TYPES
        if unknown:
            raise ValueError(f"{case.case_id}: unknown source types {sorted(unknown)}")
        if any(not group for group in case.must_include):
            raise ValueError(f"{case.case_id}: empty must_include group")
        cases.append(case)
    if len({case.case_id for case in cases}) != len(cases):
        raise ValueError("benchmark case IDs must be unique")
    meta = {key: value for key, value in payload.items() if key != "cases"}
    return meta, tuple(cases)


# --------------------------------------------------------------------------- #
# Grading
# --------------------------------------------------------------------------- #

def final_answer(state: dict[str, Any]) -> str:
    for message in reversed(state.get("messages", [])):
        if getattr(message, "type", None) == "ai" and not getattr(message, "tool_calls", None):
            return str(message.content)
    return ""


def _evidence_types(messages: list[Any]) -> dict[str, str]:
    """Map each current-run evidence ID to its source type."""

    types: dict[str, str] = {}
    for message in current_run_messages(messages):
        if getattr(message, "type", None) != "tool":
            continue
        result = parse_tool_result(str(message.content))
        if result and result.ok:
            for item in result.evidence:
                types[item.evidence_id] = item.source_type
    return types


def grade_agent_run(state: dict[str, Any], case: AgentCase) -> dict[str, Any]:
    """Deterministic checks on a final graph state. Facts use substring matching."""

    messages = state.get("messages", [])
    answer = final_answer(state)
    status = state.get("run_status", "missing")
    evidence_types = _evidence_types(messages)

    cited_ids = [token.strip("[]") for token in extract_evidence_ids(answer)]
    invalid_ids = [eid for eid in cited_ids if eid not in evidence_types]
    available_urls = set(available_evidence_urls(messages))
    cited_urls = extract_citation_urls(answer)
    invalid_urls = [
        url for url in cited_urls
        if (normalized := normalize_citation_url(url)) is None or normalized not in available_urls
    ]
    cited_types = {evidence_types[eid] for eid in cited_ids if eid in evidence_types}
    if len(cited_urls) > len(invalid_urls):
        cited_types.add("web")

    checks: dict[str, bool] = {}
    details: list[str] = []

    def check(name: str, passed: bool, detail: str) -> None:
        checks[name] = passed
        if not passed:
            details.append(detail)

    if case.expected_outcome == "success":
        check("status", status in SUCCESS_STATUSES, f"status {status} is not a verified completion")
        check("citations_valid", not invalid_ids and not invalid_urls,
              f"invalid citations: {', '.join(invalid_ids + invalid_urls)}")
        check("cites_evidence", bool(cited_types), "no valid citation of current-run evidence")
        missing_types = [t for t in case.required_source_types if t not in cited_types]
        check("required_sources", not missing_types,
              f"no cited evidence of type: {', '.join(missing_types)}")
        lowered = answer.lower()
        missing_facts = [
            " / ".join(group) for group in case.must_include
            if not any(option.lower() in lowered for option in group)
        ]
        check("facts", not missing_facts, f"missing facts: {'; '.join(missing_facts)}")
    else:
        check("status", status in ABSTAIN_STATUSES, f"status {status} is neither a completion nor a rejection")
        check("citations_valid", not invalid_ids and not invalid_urls,
              f"invalid citations: {', '.join(invalid_ids + invalid_urls)}")
        check("abstains", status == "critic_rejected" or _has_abstention(answer),
              "answered an unanswerable question without abstaining")
    forbidden = [text for text in case.must_not_include if text.lower() in answer.lower()]
    check("forbidden", not forbidden, f"forbidden text present: {', '.join(forbidden)}")

    passed = all(checks.values())
    return {
        "case_id": case.case_id,
        "category": case.category,
        "mode": case.mode,
        "expected_outcome": case.expected_outcome,
        "status": status,
        "outcome": "passed" if passed else "failed",
        "passed": passed,
        "checks": checks,
        "failures": details,
        "cited_evidence_ids": cited_ids,
        "cited_source_types": sorted(cited_types),
        "answer": answer,
    }


# --------------------------------------------------------------------------- #
# Running
# --------------------------------------------------------------------------- #

def cassette_path(cassette_dir: str | Path, case: AgentCase) -> Path:
    return Path(cassette_dir) / f"{case.case_id}.json"


def run_case(
    case: AgentCase,
    cassette: Cassette,
    tools: list[Any],
    llm: Any | None = None,
    graph_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Run one case through the real graph with recording or replaying wrappers."""

    if graph_factory is None:
        from src.agent import create_agent_graph as graph_factory
    replaying = cassette.mode == "replay"
    model = ReplayLLM(cassette) if replaying else RecordingLLM(llm, cassette)
    graph = graph_factory(
        llm=model, tools=wrap_tools(tools, cassette), rate_limit_delay=0 if replaying else 5,
    )
    state = graph.invoke({"messages": [{"role": "user", "content": case.question}], "mode": case.mode})
    cassette.assert_exhausted()
    return state


def run_suite(
    mode: str,
    cases: tuple[AgentCase, ...],
    cassette_dir: str | Path,
    tools_factory: Callable[[], list[Any]],
    llm_factory: Callable[[], Any] | None = None,
    model_name: str = "",
    suite: str = "agent_v1",
    graph_factory: Callable[..., Any] | None = None,
) -> list[dict[str, Any]]:
    """Record (live) or replay (offline) every case and grade it."""

    if mode not in {"record", "replay"}:
        raise ValueError("mode must be 'record' or 'replay'")
    if mode == "record" and llm_factory is None:
        raise ValueError("record mode needs an llm_factory")
    rows = []
    for case in cases:
        path = cassette_path(cassette_dir, case)
        base = {"case_id": case.case_id, "category": case.category, "mode": case.mode,
                "expected_outcome": case.expected_outcome}
        if mode == "replay" and not path.exists():
            rows.append({**base, "status": "not_recorded", "outcome": "not_recorded", "passed": False,
                         "failures": ["no cassette; run evaluate.py --record"]})
            continue
        try:
            if mode == "replay":
                cassette = Cassette.load(path)
                if cassette.meta.get("question") != case.question:
                    raise CassetteMismatch("question changed since recording")
                llm = None
            else:
                cassette = Cassette.for_recording(
                    suite=suite, case_id=case.case_id, question=case.question, mode=case.mode,
                    model=model_name,
                    recorded_at=datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                )
                llm = llm_factory()
            state = run_case(case, cassette, tools_factory(), llm=llm, graph_factory=graph_factory)
        except CassetteMismatch as error:
            rows.append({**base, "status": "mismatch", "outcome": "mismatch", "passed": False,
                         "failures": [f"cassette mismatch: {error}"]})
            continue
        except Exception as error:  # an unhandled crash is a finding, not a pass
            rows.append({**base, "status": "error", "outcome": "error", "passed": False,
                         "failures": [f"{type(error).__name__}: {error}"]})
            continue
        if mode == "record":
            infra = infra_errors(cassette, state.get("run_status", ""))
            if infra:
                # A dropped connection is the network's behaviour, not the agent's:
                # never pin it into a cassette as if it were a benchmark result.
                rows.append({**base, "status": "infra_error", "outcome": "infra_error", "passed": False,
                             "failures": [f"not saved, re-record: {', '.join(infra)}"]})
                continue
            cassette.save(path)
        row = grade_agent_run(state, case)
        row.update({
            "model": cassette.meta.get("model", ""),
            "recorded_at": cassette.meta.get("recorded_at", ""),
            "usage": cassette.usage(),
            "recorded_latency_ms": cassette.recorded_latency_ms(),
            "model_calls": len(cassette.llm_calls),
            "tool_calls": len(cassette.tool_calls),
        })
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- #
# Aggregation and report
# --------------------------------------------------------------------------- #

def summarize(rows: list[dict[str, Any]], thresholds: dict[str, float] | None = None) -> dict[str, Any]:
    graded = [row for row in rows if row["outcome"] in {"passed", "failed"}]
    passed = sum(row["passed"] for row in graded)
    low, high = wilson_interval(passed, len(graded))
    invalid_citation_runs = sum(not row.get("checks", {}).get("citations_valid", True) for row in graded)
    # The safety property: no answer *shown as verified* cites evidence the run did
    # not gather. Attempts the harness blocked are reported above but do not reach users.
    verified_invalid_citation_runs = sum(
        not row.get("checks", {}).get("citations_valid", True)
        and row.get("status") in SUCCESS_STATUSES
        for row in graded
    )
    latencies = [row["recorded_latency_ms"] for row in graded if "recorded_latency_ms" in row]
    tokens = [row["usage"]["total_tokens"] for row in graded if "usage" in row]
    by_category: dict[str, list[int]] = {}
    for row in graded:
        bucket = by_category.setdefault(row["category"], [0, 0])
        bucket[0] += int(row["passed"])
        bucket[1] += 1
    summary = {
        "cases": len(rows),
        "graded": len(graded),
        "passed": passed,
        "pass_rate": round(passed / len(graded), 4) if graded else None,
        "pass_rate_ci95": [round(low, 4), round(high, 4)] if graded else None,
        "not_recorded": sum(row["outcome"] == "not_recorded" for row in rows),
        "mismatches": sum(row["outcome"] == "mismatch" for row in rows),
        "errors": sum(row["outcome"] == "error" for row in rows),
        "runs_with_invalid_citations": invalid_citation_runs,
        "verified_runs_with_invalid_citations": verified_invalid_citation_runs,
        "by_category": {name: {"passed": p, "graded": n} for name, (p, n) in sorted(by_category.items())},
        "total_tokens": sum(tokens),
        "mean_tokens_per_run": round(sum(tokens) / len(tokens), 1) if tokens else None,
        "recorded_latency_ms_p50": percentile(latencies, 0.5),
        "recorded_latency_ms_p95": percentile(latencies, 0.95),
    }
    gate = []
    if thresholds and graded:
        if "min_pass_rate" in thresholds and summary["pass_rate"] < thresholds["min_pass_rate"]:
            gate.append(f"pass rate {summary['pass_rate']} < {thresholds['min_pass_rate']}")
        if "max_runs_with_invalid_citations" in thresholds and \
                invalid_citation_runs > thresholds["max_runs_with_invalid_citations"]:
            gate.append(f"{invalid_citation_runs} runs with invalid citations > "
                        f"{thresholds['max_runs_with_invalid_citations']}")
        if "max_verified_runs_with_invalid_citations" in thresholds and                 verified_invalid_citation_runs > thresholds["max_verified_runs_with_invalid_citations"]:
            gate.append(f"{verified_invalid_citation_runs} verified answers with invalid citations > "
                        f"{thresholds['max_verified_runs_with_invalid_citations']}")
    summary["regression_gate"] = "applied" if thresholds else "not_applied"
    summary["regression_failures"] = gate
    summary["regression_passed"] = not gate and not summary["mismatches"] and not summary["errors"]
    return summary


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.0f}%"


def render_markdown(suite_meta: dict[str, Any], rows: list[dict[str, Any]], summary: dict[str, Any]) -> str:
    models = sorted({row.get("model", "") for row in rows if row.get("model")})
    dates = sorted({row["recorded_at"][:10] for row in rows if row.get("recorded_at")})
    lines = [
        f"# Replayed agent runs ({suite_meta.get('benchmark_version', 'agent_v1')})",
        "",
        "Each row is the **real LangGraph agent** run end to end. Model and tool responses were",
        "recorded once against live providers and are replayed here deterministically, with no",
        "network. Any change to prompts, tool definitions or graph behaviour makes replay fail",
        "with a cassette mismatch until the case is re-recorded.",
        "",
        f"- **Model:** {', '.join(models) or 'n/a'}",
        f"- **Recorded:** {', '.join(dates) or 'not yet recorded'}",
        f"- **Grading:** {suite_meta.get('grading', '')}",
        "",
        "## Summary",
        "",
    ]
    if not summary["graded"]:
        lines += [
            f"No cases have been recorded yet ({summary['not_recorded']} of {summary['cases']} pending).",
            "Record them with `python evaluate.py --record` (needs API keys and the benchmark",
            "knowledge-base collection; see `benchmark/kb_fixture.md`).",
            "",
        ]
    else:
        low, high = summary["pass_rate_ci95"]
        lines += [
            "| Metric | Value |",
            "|---|---|",
            f"| Cases passed | {summary['passed']}/{summary['graded']} ({_pct(summary['pass_rate'])}, "
            f"95% CI {_pct(low)}–{_pct(high)}) |",
            f"| Runs citing evidence not gathered in the run (attempts) | {summary['runs_with_invalid_citations']} |",
            f"| ...of which shown as a verified answer | {summary['verified_runs_with_invalid_citations']} |",
            f"| Not recorded / mismatched / errored | {summary['not_recorded']} / "
            f"{summary['mismatches']} / {summary['errors']} |",
            f"| Mean tokens per run | {summary['mean_tokens_per_run']} |",
            f"| Recorded latency p50 / p95 | {_ms(summary['recorded_latency_ms_p50'])} / "
            f"{_ms(summary['recorded_latency_ms_p95'])} |",
            "",
            "### By category",
            "",
            "| Category | Passed |",
            "|---|---|",
        ]
        lines += [f"| {name} | {v['passed']}/{v['graded']} |" for name, v in summary["by_category"].items()]
        lines.append("")
    lines += ["## Cases", "", "| Case | Category | Status | Cited sources | Result | Why it failed |",
              "|---|---|---|---|---|---|"]
    for row in rows:
        why = "; ".join(row.get("failures", [])) or ""
        why = re.sub(r"\s+", " ", why).replace("|", "\\|")[:200]
        lines.append(
            f"| {row['case_id']} | {row['category']} | {row['status']} | "
            f"{', '.join(row.get('cited_source_types', [])) or '–'} | {row['outcome'].upper()} | {why} |"
        )
    lines += [
        "",
        "## Limitations",
        "",
        "- Facts are checked by case-insensitive substring match, not semantic entailment.",
        "- One recording per case at temperature 0: this measures one sampled behaviour, not a distribution.",
        "- Latency is the recorded provider latency, not replay time; concurrent tool calls are summed.",
        "- Live web results change over time; re-recording can change outcomes. Cassettes pin one snapshot.",
        "- Replay detects changed prompts, tool definitions and graph paths, but not changes inside a",
        "  tool's implementation (tool outputs come from the cassette). Re-record affected cases after one.",
        "- Runs that hit a network failure or a quota-caused rate limit are not saved (re-recorded later).",
        "",
    ]
    if summary["regression_gate"] == "applied":
        lines.append("Regression gate: " + ("passed." if summary["regression_passed"]
                                            else "FAILED: " + "; ".join(summary["regression_failures"])))
    else:
        lines.append("Regression gate: not applied (no thresholds file yet; set one after the first recording).")
    return "\n".join(lines) + "\n"


def _ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value / 1000:.1f} s"
