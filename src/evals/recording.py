"""Choose which benchmark recordings to replace, preview the choice, then record only those.

Planning is offline: "affected" recordings are found by replaying the existing ones
through the real graph, so no model or tool is called and no file is written. Recording
follows the plan exactly, and every other recording is checked by hash afterwards.
"""

from __future__ import annotations

import difflib
import hashlib
import json
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langsmith import tracing_context

from src.harness.providers import PROVIDERS, Pacer, model_label

SUITES = ("agent_v1", "injection", "mcp")
DEFAULT_DEFENSE = "D0"
# Replay outcomes that a new recording fixes. "error" is not one: the code crashed.
AFFECTED = {"mismatch": "no longer matches", "not_recorded": "missing"}
NOT_SAVED = {"infra_error", "error", "mismatch"}


class SelectionError(ValueError):
    """The requested selection is invalid or unsafe. Nothing has been recorded."""


@dataclass(frozen=True)
class Suite:
    """One interface over the three suites' own runners."""

    name: str
    root: Path
    cases: tuple[Any, ...]
    configs: tuple[str, ...]  # defenses or MCP configurations; () for agent_v1
    path: Callable[[str, str, Any], Path]  # (model, config, case)
    run: Callable[..., list[dict[str, Any]]]  # (mode, cases, model, config, llm_factory=None)
    recorded: Callable[[], list[tuple[str, str]]]  # (model directory, config) pairs on disk


@dataclass(frozen=True)
class Target:
    case: Any
    model: str
    config: str
    path: Path
    exists: bool
    reason: str
    tokens: int = 0
    calls: int = 0  # model calls in the existing recording

    @property
    def group(self) -> tuple[str, str]:
        return self.model, self.config


@dataclass(frozen=True)
class Plan:
    suite: Suite
    selected: tuple[Target, ...]
    untouched: tuple[Path, ...]
    deferred: int = 0  # matched the selection but were cut by --limit
    errors: tuple[str, ...] = field(default=())


def load_suite(name: str, benchmark: Path, root: Path, tools_factory: Callable[[], list[Any]] | None = None,
               graph_factory: Callable[..., Any] | None = None) -> Suite:
    root = Path(root)
    if name == "agent_v1":
        from src.evals import agent_runs as runs

        meta, cases = runs.load_agent_benchmark(benchmark)

        def run_agent(mode, cases, model, config, llm_factory=None):
            factory = tools_factory
            if factory is None:
                from src.tools import get_tools as factory
            return runs.run_suite(mode, cases, root, tools_factory=factory, llm_factory=llm_factory,
                                  model_name=model, suite=meta["benchmark_version"], graph_factory=graph_factory)

        return Suite(name, root, cases, (), lambda model, config, case: runs.cassette_path(root, case),
                     run_agent, lambda: [])
    if name == "injection":
        from src.evals import injection as runs
        from src.harness.defenses import DEFENSES

        meta, cases = runs.load_injection_benchmark(benchmark)
        configs = tuple(DEFENSES)
        recorded = lambda: runs.recorded_configurations(root)  # noqa: E731
    elif name == "mcp":
        from src.evals import mcp_attacks as runs

        meta, cases = runs.load_mcp_benchmark(benchmark)
        configs = tuple(meta["configurations"])
        recorded = lambda: runs.recorded_configurations(root, meta)  # noqa: E731
    else:
        raise SelectionError(f"unknown suite {name!r}; choose from {', '.join(SUITES)}")

    def run(mode, cases, model, config, llm_factory=None):
        # The plan has already decided what may be replaced, so the runner must not skip it.
        return runs.run_suite(mode, cases, meta, root, model, config, llm_factory=llm_factory,
                              rerecord=True, graph_factory=graph_factory)

    return Suite(name, root, cases, configs,
                 lambda model, config, case: runs.cassette_path(root, model, config, case), run, recorded)


# --------------------------------------------------------------------------- #
# Planning (offline, read-only)
# --------------------------------------------------------------------------- #

def _read(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _tokens(payload: dict[str, Any]) -> int:
    return sum(int((call.get("usage") or {}).get("total_tokens", 0) or 0) for call in payload.get("llm_calls") or [])


def _check_known(kind: str, wanted: Iterable[str], known: Iterable[str]) -> None:
    known = list(known)
    problems = []
    for value in wanted:
        if value not in known:
            close = difflib.get_close_matches(value, known, n=3)
            problems.append(f"{value!r}" + (f" (did you mean {', '.join(close)}?)" if close else ""))
    if problems:
        raise SelectionError(f"unknown {kind}: {'; '.join(problems)}")


def _common_model(paths: Iterable[Path]) -> str | None:
    found = Counter(filter(None, (_read(path).get("model") for path in paths)))
    return found.most_common(1)[0][0] if found else None


def _groups(suite: Suite, provider: str | None, model: str | None, configs: tuple[str, ...],
            existing_only: bool) -> list[tuple[str, str]]:
    """(model label, configuration) pairs to work on.

    Recordings keep the model they were made with unless the caller names another.
    """

    def wanted(label: str) -> bool:
        head, _, tail = label.partition(":")
        return (not provider or head == provider) and (not model or tail == model)

    if not suite.configs:
        label = _common_model(sorted(suite.root.glob("*.json")))
        return [(label if label and wanted(label) else model_label(provider, model), "")]

    on_disk = []
    for directory, config in suite.recorded():
        label = _common_model(sorted((suite.root / directory / config).glob("*.json")))
        if label and wanted(label):
            on_disk.append((label, config))
    matching = [pair for pair in on_disk if not configs or pair[1] in configs]
    if existing_only:
        if not matching:
            raise SelectionError("no existing recordings match this model and configuration; to record a new "
                                 "one, name it with --provider and --model")
        return matching
    label = model_label(provider, model)
    if not configs:
        recorded = tuple(config for known, config in on_disk if known == label)
        configs = recorded or ((DEFAULT_DEFENSE,) if suite.name == "injection" else suite.configs)
    return [(label, config) for config in configs]


def build_plan(suite: Suite, *, case_ids: Iterable[str] = (), affected: bool = False, rerecord: bool = False,
               provider: str | None = None, model: str | None = None, configs: Iterable[str] = (),
               categories: Iterable[str] = (), limit: int | None = None) -> Plan:
    """Decide which recordings to make. Existing ones are included only on explicit request:
    by case ID, because they are affected, or with ``rerecord``."""

    case_ids, configs, categories = tuple(dict.fromkeys(case_ids)), tuple(dict.fromkeys(configs)), set(categories)
    _check_known("case ID", case_ids, (case.case_id for case in suite.cases))
    _check_known("configuration", configs, suite.configs)
    if categories:
        _check_known("category", sorted(categories), sorted({getattr(c, "category", "") for c in suite.cases}))
    if limit is not None and limit < 1:
        raise SelectionError("--limit must be at least 1")
    cases = tuple(case for case in suite.cases
                  if (not case_ids or case.case_id in case_ids)
                  and (not categories or case.category in categories))
    if not cases:
        raise SelectionError("no cases match the selection")

    # Starting a new model or configuration costs a full set of runs, so it must be named in full.
    # One option alone only narrows the recorded ones.
    existing_only = affected or not (provider and model)
    selected, errors = [], []
    for label, config in _groups(suite, provider, model, configs, existing_only):
        outcomes = {}
        if affected:
            with tracing_context(enabled=False):  # LangSmith tracing would send the replay over the network
                rows = suite.run("replay", cases, label, config)
            outcomes = {row["case_id"]: row for row in rows}
        for case in cases:
            path = suite.path(label, config, case)
            exists = path.exists()
            if affected:
                outcome = outcomes[case.case_id]["outcome"]
                if outcome == "error":
                    row = outcomes[case.case_id]
                    errors.append(f"{path.relative_to(suite.root).as_posix()}: "
                                  f"{row.get('error') or '; '.join(row.get('failures', ()))}")
                if outcome not in AFFECTED:
                    continue
                reason = AFFECTED[outcome]
            elif exists and not (case_ids or rerecord):
                continue
            else:
                reason = "requested" if exists else "missing"
            payload = _read(path) if exists else {}
            recorded_with = payload.get("model")
            if recorded_with and recorded_with != label and not rerecord:
                raise SelectionError(
                    f"{case.case_id} was recorded with {recorded_with}, not {label}. Leave out --provider and "
                    "--model to keep its model, or add --rerecord to change it")
            selected.append(Target(case, label, config, path, exists, reason, _tokens(payload),
                                   len(payload.get("llm_calls") or [])))
    deferred = max(0, len(selected) - limit) if limit else 0
    selected = selected[:limit] if limit else selected
    chosen = {target.path for target in selected}
    untouched = tuple(path for path in sorted(suite.root.rglob("*.json")) if path not in chosen)
    return Plan(suite, tuple(selected), untouched, deferred, tuple(errors))


def _duration(seconds: float) -> str:
    minutes = max(1, round(seconds / 60))
    return f"{minutes} min" if minutes < 120 else f"{minutes / 60:.1f} hours"


def render_plan(plan: Plan, rpm: float | None = None) -> str:
    replace = [target for target in plan.selected if target.exists]
    lines = [f"Suite: {plan.suite.name}",
             f"Selected: {len(plan.selected)} recordings of "
             f"{len({target.case.case_id for target in plan.selected})} cases "
             f"({len(replace)} to replace, {len(plan.selected) - len(replace)} new)"]
    if replace:
        lines.append(f"Tokens used by the recordings to replace: {sum(t.tokens for t in replace):,} "
                     "(a guide only: new runs can differ)")
        calls = sum(target.calls for target in replace)
        pace = f"; at --rpm {rpm:g} about {_duration(calls * Pacer(rpm).interval)}" if rpm else ""
        lines.append(f"Model calls in those recordings: {calls:,}{pace}")
    for group in dict.fromkeys(target.group for target in plan.selected):
        targets = [target for target in plan.selected if target.group == group]
        lines += ["", f"{' / '.join(filter(None, group))}: {len(targets)}"]
        lines += [f"  {'REPLACE' if t.exists else 'NEW    '}  {t.case.case_id}  ({t.reason})" for t in targets]
    if plan.deferred:
        lines += ["", f"Left for a later run because of --limit: {plan.deferred}"]
    lines += ["", f"Untouched: {len(plan.untouched)} existing recordings"]
    folders: dict[str, list[str]] = {}
    for path in plan.untouched:
        folders.setdefault(path.parent.relative_to(plan.suite.root).as_posix(), []).append(path.stem)
    for folder, names in folders.items():
        lines.append(f"  {'' if folder == '.' else folder + ': '}{', '.join(names)}")
    if plan.errors:
        lines += ["", f"Could not be checked, so not selected: {len(plan.errors)}"]
        lines += [f"  {error}" for error in plan.errors]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Recording
# --------------------------------------------------------------------------- #

def split_label(label: str) -> tuple[str, str]:
    provider, _, model = label.partition(":")
    if provider not in PROVIDERS or not model:
        raise SelectionError(f"cannot tell the provider of model {label!r}; pass --provider, --model and --rerecord")
    return provider, model


def _digests(paths: Iterable[Path]) -> dict[Path, str | None]:
    return {path: hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None for path in paths}


def record_plan(plan: Plan, make_llm: Callable[[str], Any],
                on_row: Callable[[Target, dict[str, Any]], None] | None = None) -> list[tuple[Target, dict[str, Any]]]:
    """Record the selected cases one by one. A run that fails keeps the old recording."""

    if plan.errors:
        raise SelectionError("some recordings could not be checked; fix the errors above first")
    before = _digests(plan.untouched)
    results = []
    for target in plan.selected:
        rows = plan.suite.run("record", (target.case,), target.model, target.config,
                              llm_factory=lambda label=target.model: make_llm(label))
        results.append((target, rows[0]))
        if on_row:
            on_row(target, rows[0])
    changed = [str(path) for path, digest in _digests(plan.untouched).items() if digest != before[path]]
    if changed:
        raise RuntimeError("recordings outside the selection changed: " + ", ".join(changed))
    return results
