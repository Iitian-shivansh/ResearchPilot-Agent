# ResearchPilot-Agent: Interview Prep

> Personal prep notes. **Do not commit this file**: the repo is public and this file talks about the project's weak spots.
> Every claim here was checked against the code on 2026-12-02 (194 offline tests passing, 50/50 offline benchmark).

---

## 0. How to use this document

1. Learn the **30-second and 2-minute pitch** (Section 1) word for word, then say it in your own words.
2. Follow the **study flow** (Section 2) with the code open. Don't skip the self-check questions.
3. Read **Section 12 (weaknesses)** before every interview. Interviewers respect you naming a flaw yourself much more than them finding it.
4. Practise the **behavioural answers** (Section 10) out loud. Time them: 60–90 seconds each.
5. Use the **question bank** (Section 11) as flashcards.

---

## 1. The pitch

### 30 seconds
> "ResearchPilot is a tool-using research agent built so it can be tested. It plans a question, calls web search, a vector knowledge base, or a sandboxed Python tool, writes a cited draft, and then a critic has to approve it. The key design rule is that it **fails closed**: if the critic's output is malformed, or the draft cites evidence that wasn't produced in this run, the answer is never shown as verified. Around it I built a Python sandbox that I attacked myself and fixed, a 50-case versioned benchmark that CI regenerates on every push, and 194 offline tests that need no API keys."

### 2 minutes (add these to the 30s version)
- **Stack:** LangGraph state machine, Groq-hosted Qwen model, Tavily web search, Qdrant + Gemini embeddings for RAG, Streamlit UI, deployed on Streamlit Community Cloud.
- **Graph:** `planner → executor ⇄ tools → (synthesis) → critic → (one revision) → END`, plus a fast path for small talk.
- **Evidence contract:** every tool returns the same JSON envelope with evidence IDs like `[WEB-1]`, `[KB-2]`, `[CALC-1]`. The agent renumbers them so they are unique per run, and the critic checks that every cited ID or URL really exists in the current run.
- **Sandbox:** LLM-written Python runs in a separate process after AST validation, with an import allowlist, restricted builtins, env-var allowlist, timeouts, and Linux rlimits. Two audits are logged in `docs/SECURITY.md`, each fix with a regression test.
- **Honesty about evaluation:** the offline benchmark checks *contracts* (statuses, citation validity), not model quality, and the report says so explicitly. Live mode exists for real runs.

---

## 2. Study flow (do it in this order)

Total: about 8–10 focused hours. Keep the file open while reading each step.

| Step | Read | Time | What to understand | Self-check |
|---|---|---|---|---|
| 1 | [README.md](../README.md) | 30 min | What the project claims. Every claim here is fair game. | Can you list the 5 "What this project demonstrates" bullets from memory? |
| 2 | `git log --oneline` (see Section 9 timeline) | 15 min | How it evolved: ReAct → plan-execute → critic → evidence → eval. | Why did you move away from plain ReAct? |
| 3 | [src/contracts.py](../src/contracts.py) (88 lines) | 30 min | `Evidence`, `ToolResult`, `CriticDecision`, the two parsers. Everything else depends on this. | What does `parse_critic_decision` return for `"Looks good!"`? (None → fail) |
| 4 | [src/modes.py](../src/modes.py) | 10 min | Quick=2, Analyze=3, Deep/Compare=4 tool budget. Default is Deep. | Which mode does an unknown name map to? |
| 5 | [src/agent.py](../src/agent.py) (the heart, 561 lines) | 2–3 h | State, each node, routing functions, statuses. See Section 3. | Draw the graph on paper with every edge and every terminal status. |
| 6 | [src/tools.py](../src/tools.py) | 45 min | How Tavily, Qdrant and Python are wrapped into `ToolResult`. | Why does every Python result use `CALC-1`, and why is that OK? |
| 7 | [src/sandbox.py](../src/sandbox.py) + [src/_sandbox_worker.py](../src/_sandbox_worker.py) | 1.5 h | Parent-side checks vs worker-side checks. See Section 5. | Explain the `str.format` bypass and its fix. |
| 8 | [docs/SECURITY.md](SECURITY.md) | 30 min | Threat model, three tiers, what is NOT guaranteed, audit log. | Name 3 things the sandbox does not protect against. |
| 9 | [src/ingestion.py](../src/ingestion.py) + [ingest.py](../ingest.py) | 45 min | Chunking, deterministic point IDs, delete-then-upsert. | What happens if you edit a document and re-ingest? |
| 10 | [src/attachments.py](../src/attachments.py), [app.py](../app.py), [src/main.py](../src/main.py), [src/report.py](../src/report.py) | 45 min | UI flow, verified-only display, limits. | When does the UI show an answer vs an error? |
| 11 | [src/evaluation.py](../src/evaluation.py) + [evaluate.py](../evaluate.py) + [benchmark/](../benchmark/) + [EVALUATION.md](../EVALUATION.md) | 1.5 h | Metrics, fixtures, thresholds, live mode. See Section 7. | Why is "50/50" not a claim about model accuracy? |
| 12 | [tests/](../tests/) esp. `test_agent.py`, `test_agent_regressions.py`, `test_sandbox_regressions.py` | 1 h | Fake LLM / fake tool injection pattern. | How do you test a graph that calls an LLM without an API key? |
| 13 | [.github/workflows/ci.yml](../.github/workflows/ci.yml) | 15 min | Matrix 3.11/3.12, tests, benchmark, `git diff --exit-code`, ruff. | What breaks CI if someone hand-edits EVALUATION.md? |
| 14 | [demo_traces/plan_execute_self_correction_example.txt](../demo_traces/plan_execute_self_correction_example.txt) | 15 min | An **old** trace. Read Section 12 item 3: it shows a flaw. | What is wrong with the approved answer in this trace? |
| 15 | Run it: `python -m unittest discover -s tests -t . -v`, `python evaluate.py`, and the live demo | 30 min | Be able to demo live in an interview. | — |

---

## 3. Architecture deep dive (src/agent.py)

### 3.1 The real graph (more detailed than the README diagram)

```mermaid
flowchart TD
    START((START)) -->|fast_path flag AND is_fast_query| FA[fast_answer]
    START -->|otherwise| P[planner]
    FA --> END1((END: fast_completed / fast_path_failed))
    P -->|planner_failed| END2((END))
    P --> E[executor]
    E -->|executor_failed| END3((END))
    E -->|no tool calls| C[critic]
    E -->|tool budget hit OR 2 consecutive tool errors| S[synthesis]
    E -->|tool call| T[tools / ToolNode]
    T --> E
    S --> C
    C -->|revision_requested, only once| E
    C -->|approved / rejected / failed| END4((END))
```

### 3.2 State (`AgentState`, [agent.py:44](../src/agent.py#L44))
- `messages` uses LangGraph's `add_messages` reducer: appends, but **replaces** a message with the same `id`. This matters for evidence renumbering (3.4).
- `trace` uses `operator.add`, so each node appends `{node, status}` entries. That is what the UI progress and Markdown report show.
- `plan`, `revision_count`, `run_status`, `critic_status`, `citation_status`, `mode`, `context` (attachments), `fast_path`, `evidence_registry`, `evidence_bindings`.

### 3.3 Nodes
| Node | Line | What it does | Failure behaviour |
|---|---|---|---|
| `planner` | [248](../src/agent.py#L248) | One LLM call → numbered list of 1–4 sub-tasks, mode-aware | Retries once on rate limit (sleep 5s), else `planner_failed` → END |
| `fast_answer` | [291](../src/agent.py#L291) | One LLM call, no tools, no critic | `fast_path_failed` |
| `executor` | [320](../src/agent.py#L320) | Normalizes evidence IDs, calls LLM with tools bound | On Groq `BadRequestError` (malformed tool call) retries once with "use valid JSON" hint; on rate limit retries once; else `executor_failed` |
| `tools` | [542](../src/agent.py#L542) | LangGraph prebuilt `ToolNode` | Tools never raise: they return `ok=False` envelopes |
| `synthesis` | [387](../src/agent.py#L387) | Forced final answer when budget is hit; "do not request more tools" | `synthesis_failed` |
| `critic` | [426](../src/agent.py#L426) | Two-stage check (deterministic, then LLM). See 3.5 | Anything unexpected → `critic_failed` |

### 3.4 Evidence registry ([agent.py:59](../src/agent.py#L59) `_register_tool_evidence`)
**Problem it solves:** Tavily numbers its results `WEB-1..3` *per call*, so two searches both produce `WEB-1`. A citation `[WEB-1]` would then be ambiguous.

**Solution:** before each executor call, walk tool messages; for each evidence item, key = `tool_call_id:index`. If it already has a canonical ID (in `bindings`), reuse it; otherwise allocate the next free `PREFIX-n`. Store provenance in `registry`. Rewrite the `ToolMessage` **with the same message id**, so `add_messages` replaces it in place instead of duplicating it (a bug found in the Nov audit, test: `test_renumbered_evidence_does_not_duplicate_tool_messages`).

Result: IDs are stable across executor turns and unique within the run.

### 3.5 The critic: fail closed ([agent.py:426](../src/agent.py#L426))
1. **Deterministic gate first:** `_citation_status` ([203](../src/agent.py#L203)) returns one of:
   - `not_required`: no tools ran
   - `missing`: tools ran (or produced evidence) but the draft cites nothing valid
   - `invalid`: draft cites an ID or URL not in the current run's evidence, or a malformed URL
   - `present`: at least one valid citation and no invalid ones
2. If `missing` and no revision yet → send "Critic Feedback: cite the evidence IDs…" back to the executor **without spending an LLM call**.
3. Otherwise the LLM reviewer must return strict JSON `{"decision": "approved|revise|rejected", "feedback": "..."}`. `parse_critic_decision` returns `None` for prose, non-dicts, or unknown decisions → `critic_failed`. (Only aliases allowed: `approve`, `reject`.)
4. **Approval needs both:** LLM says `approved` **and** citation status is not `invalid`/`missing`. So an LLM approval cannot override a fabricated citation.
5. `revise` → one revision only (`revision_count` ≥ 1 → `critic_failed` with `revision_limit`).
6. `rejected` → `critic_rejected`.

**"Current run" scoping** ([evaluation.py:58](../src/evaluation.py#L58) `current_run_messages`): messages from the latest *real* user turn onward (critic feedback messages are excluded from the "user turn" search). So in a follow-up conversation, evidence from a previous question cannot be cited for the new one.

### 3.6 Terminal statuses (memorise)
- Verified (shown to user): `completed`, `completed_after_revision`, `fast_completed`
- Not verified: `planner_failed`, `executor_failed`, `synthesis_failed`, `fast_path_failed`, `critic_failed`, `critic_rejected`
- Intermediate: `planned`, `executing`, `synthesized_with_limit`

### 3.7 Loop guards
- `_tool_rounds` ([170](../src/agent.py#L170)) counts **distinct tool_call_ids in the current run**, not messages (the old version double-counted renumbered messages, so budgets were wrong; fixed in the Nov audit).
- `_recent_tool_errors` ([186](../src/agent.py#L186)) counts consecutive failing tool results; 2 → synthesis.
- One critic revision max. So the graph always terminates.
- **Malformed tool calls (added 2026-12-06, found by the agent_v1 recording):** if a tool call is rejected by the provider (`groq.BadRequestError`), the executor retries once; if that also fails **and** the run already has successful tool evidence, it routes to synthesis (`run_status="tool_call_malformed"` → synthesis → critic). With no evidence it still ends `executor_failed`. Story: *"The first live recording showed 2 of 3 runs dying because the model emitted broken XML tool calls on its second turn, right after saying it had enough evidence. The harness was throwing that evidence away. I routed that failure into the existing synthesis step, kept fail-closed when there's no evidence, and measured the pass rate before and after."*

### 3.8 Fast path ([agent.py:138](../src/agent.py#L138))
Query ≤120 chars, no research markers ("research", "compare", "latest", "source", "cite"…), no attachments → one model call, critic skipped, status `fast_completed`. Trade-off: keyword heuristic, so it can misroute (e.g., "who won yesterday's match?" has no marker and would get no web search). Be ready to say that.

### 3.9 Error messages
`describe_api_error` ([154](../src/agent.py#L154)) maps provider exceptions to safe categories (auth, rate limit, model not found, bad request, connection) and **never returns the raw error text**, to avoid leaking keys/internal details into the UI.

---

## 4. Tools ([src/tools.py](../src/tools.py))

All three return the `ToolResult` JSON envelope: `{ok, tool_name, data, error_type, error_message, evidence[]}`. Tools catch their own exceptions, so the graph never crashes on a tool failure; it sees `ok=false` and the error counter goes up.

| Tool | Evidence | Notes |
|---|---|---|
| `tavily_search` | `WEB-n`, `source_id` = URL | `max_results=3`; rows without a URL are dropped (can't be cited) |
| `query_knowledge_base` | `KB-n`, `source_id` = document_id, with score | Gemini embedding of query → Qdrant `query_points`; `KB_TOP_K` (5), `KB_SCORE_THRESHOLD` (0.0), output capped at 1200 chars |
| `execute_python` | `CALC-1` (stdout) | Calls the sandbox; renumbered by the registry, so `CALC-1` collisions are fine |

Design point to mention: **one envelope for every tool** means the critic, evaluator and UI only need one parser. Adding a tool = return a `ToolResult`.

---

## 5. Sandbox ([src/sandbox.py](../src/sandbox.py), [src/_sandbox_worker.py](../src/_sandbox_worker.py))

### Why it exists
The LLM writes Python (for counting, maths). LLM output is influenced by web pages and documents, which an attacker can control (indirect prompt injection). So treat the code as hostile.

### Pipeline in the parent (`run_code_in_subprocess`, [sandbox.py:418](../src/sandbox.py#L418))
1. Empty code → reject. Code > 50,000 chars → reject.
2. **Blocklist** (defense in depth): substrings like `subprocess`, `socket`, `open(`, `__subclasses__`. Since the Nov audit it first **blanks out string literals and comments** using `tokenize` (`_strip_literals`), so data like `'''10k requests per second'''` is not falsely blocked. If tokenizing fails, it scans the raw code (fail closed).
3. **AST validation** (primary, `_validate_ast` [274](../src/sandbox.py#L274)):
   - any attribute starting with `__` → reject
   - dangerous names: `exec eval compile getattr setattr hasattr delattr type globals locals vars open input __import__ __builtins__ breakpoint`
   - dangerous attrs: `load_module find_spec get_data vformat get_field …`
   - `.format()`/`.format_map()` only on a **literal** string without `__`
   - imports only from the allowlist: `math json time re collections statistics itertools functools string textwrap decimal fractions random datetime`
   - huge literal allocations like `"a" * 10**9` (>100M) → reject
4. Write code to a temp file; `subprocess.run([python, worker, file], timeout=10, env=clean_env, stdin=DEVNULL, close_fds=True)`.
5. Parse the result after a unique delimiter; truncate output to 10,000 chars; always delete the temp file; **never raise** (always returns `SandboxResult`).

### In the worker
- Removes env vars whose names look like secrets (second layer after the parent's **allowlist** env).
- Linux rlimits: CPU 30s, address space 512 MB, file size 10 MB, no core dumps.
- `exec(code, {"__builtins__": _SAFE_BUILTINS, ...})` with a small builtins dict and `_controlled_import` that only allows the allowlist.
- User stdout is captured in a `StringIO`; the real result is printed after the delimiter. User code can't reach the real stdout because `sys`, `__stdout__` etc. are blocked.

### The two audits (know these stories cold)
**Sep 2026:** `().__class__.__bases__[0].__subclasses__()` style escapes, `getattr`/`type` in builtins, string-blocklist bypass via concatenation, env blocklist → all fixed by making AST validation primary, removing those builtins, switching env to an allowlist, `close_fds=True`.

**Nov 2026 — `str.format` traversal:** `str.format` resolves `{0.attr}` using `getattr` internally. So
```python
print(('{0._' + '_class_' + '_}').format(1))
```
contains no `ast.Attribute` with a dunder name and no blocked substring, yet printed `<class 'int'>`. Impact was limited (read reprs only, no calls), but it is a real bypass of the "no dunders" invariant. Fix: allow `.format` only on literal strings without `__`; block `format_map`, `vformat`, `get_field`. Regression test: [tests/test_sandbox_regressions.py](../tests/test_sandbox_regressions.py).

**Also Nov — blocklist false positives:** retrieved text containing "requests" or "signal" was rejected, even though the tool's own docstring tells the model to embed retrieved text as string literals. That was a reliability bug, fixed with literal stripping.

### What it does NOT do (say this before they ask)
No container/VM, no seccomp, no network namespace (network is blocked only because you can't import `socket`), no filesystem isolation, no memory/CPU caps on Windows, not multi-tenant. Python-level sandboxes are known to be bypassable in principle; this is defense in depth, not a security boundary for hostile multi-user workloads. Production answer: Docker `--network=none`, read-only FS, cgroups, seccomp, or gVisor/Firecracker (or a managed service like E2B).

---

## 6. RAG ingestion ([src/ingestion.py](../src/ingestion.py))

- Input: `.txt`, `.md`, text PDFs (pypdf; no OCR), ≤10 MB each, discovered recursively in stable sorted order.
- Normalize whitespace → fixed-size **character** chunks: 1200 chars, 200 overlap (step = 1000).
- Embed first chunk to learn vector size → create collection (cosine) or check its size matches (catches "changed embedding model" bugs).
- For each document: **delete its old chunks** (filter on `document_id`) → upsert new chunks in batches of 64.
- Point ID = `sha256(document_id \0 chunk_index \0 text)[:32]` → deterministic, so re-running is idempotent.
- Payload: `text, document_id, chunk_index, source_hash, ingestion_run_id`.
- Small optimisation: `_EmbeddingWithFirstVector` avoids embedding chunk 0 twice.

Weak points to admit: character chunking ignores sentence/section boundaries; delete-then-upsert is **not atomic** (if embedding fails halfway, that document is missing until re-run); no hybrid (BM25) search or re-ranking.

---

## 7. Evaluation ([src/evaluation.py](../src/evaluation.py), [evaluate.py](../evaluate.py))

### What exists
- `benchmark/milestone2_v1.json`: 50 versioned cases. Categories: web-search 10, knowledge-base 10, multi-source 8, comparison 5, conflicting-evidence 5, insufficient-evidence 5, tool-failure 4, calculation 3. Fixture types: supported 35, tool_failure 6, abstain 5, invalid_citation 3, missing_evidence 1.
- Each case: `expected_outcome` (success / failure / abstain), `expected_status`, `expected_evidence_ids`, `fixture`, grading notes.
- `evaluate_state` grades a final graph state: status match, invalid cited IDs, invalid cited URLs, missing required IDs, abstention language.
- Metrics (with numerators/denominators published, not just ratios): expected-behaviour pass rate, offline fixture task-success rate, evidence validity (35/38 = 0.92), evidence coverage, unsupported-claim rate (3/38 = 0.079), recovery.
- Thresholds in `benchmark/thresholds.json` → regression gate (non-zero exit).
- CI runs `python evaluate.py` then `git diff --exit-code EVALUATION.md evaluation-results.json`: published numbers must be reproducible.
- `--live` mode runs the same cases against the real agent; never implicit; needs all keys; `--limit`, `--category`, `--thresholds`.

### The honest truth you MUST understand
The offline runner (`_fixture` in [evaluate.py:25](../evaluate.py#L25)) **builds the final state from the case's own expected values**. It does not run the LLM or even the graph. So the offline benchmark tests the **grader and the metrics code** (does an invalid citation get caught? does an expected failure count correctly?), not the agent. 50/50 is close to guaranteed by construction. The README and EVALUATION.md say "offline fixtures do not measure real-world model accuracy", which is correct. In an interview, **say this first**, then explain the value: the grader is itself tested, deterministic, versioned, and CI-gated; the next step is record/replay of real model responses through the real graph (README "next gaps" #2).

Also: `claim_support_labels` is a heuristic: a sentence with an ID is "supported" if the IDs exist; a sentence with verbs like "is/are/has" and no ID is "unsupported". It checks citation *presence*, not entailment.

---

## 8. UI, CLI, attachments, tests, CI

- **Streamlit [app.py](../app.py):** graph cached with `st.cache_resource`; streams node updates into `st.status`; shows an answer **only** if status is verified and an answer exists, else a safe reason. Result is saved in `session_state` before `st.rerun()` (Nov audit bug: errors vanished because rerun discarded them). Markdown report download.
- **Attachments [src/attachments.py](../src/attachments.py):** ≤5 files, `.txt/.md`, 1 MB each, 4 MB total, 120k chars, UTF-8. Wrapped as `--- Untrusted task attachment (reference only) ---` and put in the system prompt as context; never written to Qdrant (prevents a user poisoning the shared KB).
- **CLI [src/main.py](../src/main.py):** prints a trace; exit code 0 only when verified (scriptable).
- **Tests:** 194, all offline. Pattern: `create_agent_graph(llm=FakeLLM(), tools=[fake_tool])` dependency injection. Fake LLM decides its reply by looking at the system prompt ("planning assistant" / "strict research reviewer" / "forced synthesis"). Fake Qdrant/embeddings for ingestion; Streamlit `AppTest` with a fake graph.
- **CI:** Ubuntu, Python 3.11 & 3.12, import smoke test, unit tests, offline benchmark, reproducibility diff, ruff (E9 + F rules).

---

## 9. Project timeline (from git history — useful for "walk me through it")

| Date (2026) | Milestone |
|---|---|
| Jul 2 | Phase 1: ReAct agent, Tavily + Groq, tool selection |
| Jul 14–23 | Security hardening, error handling, licence, GitHub |
| Aug 31–Sep 1 | Cloud deployment (Streamlit Cloud, devcontainer), Qdrant Cloud |
| Sep 18–19 | Subprocess sandbox + first adversarial security audit + tests |
| Oct 3 | Qdrant ingestion pipeline, reliability (statuses, evidence envelopes), KB lifecycle |
| Oct 4 | Phase 3: modes, attachments, reports, follow-ups, PDF ingestion, eval harness, fast path |
| Oct 10 | Correctness gates (fail-closed critic, current-run citations), Milestone 2 benchmark |
| Nov 18 | Second audit: tool-budget bug, duplicate tool messages, `str.format` bypass, UI error loss, CI, README rewrite |

The story: **"It worked in demos but I couldn't trust it."** The old trace in `demo_traces/` shows the critic approving an answer whose claims weren't in the retrieved evidence. That pushed the move from "make it work" to "make it verifiable": structured evidence, fail-closed critic, then tests and evaluation.

---

## 10. Behavioural / big-picture answers

### 10.1 "What problem did you solve?"
> "LLM research assistants confidently give answers with citations that don't support them, or that were never retrieved at all, and the user can't tell. I wanted an agent where **an answer is only shown as verified if every citation maps to evidence it actually gathered in this run**, and where every failure (model down, malformed review, bad tool call, budget exhausted) ends in an explicit, honest status instead of a plausible-looking answer. The second problem was safety: the agent runs code the model writes, and the model reads untrusted web text, so I needed a sandbox I had actually tried to break."

Keep it about **trustworthiness**, not "I built a chatbot".

### 10.2 "How did you approach it?"
Use this structure: *start simple → observe failures → add contracts → test the contracts → measure*.
1. Started with a plain ReAct agent (Jul). Saw: loops, malformed Groq tool calls, unsupported answers.
2. Moved to **plan-and-execute** with a critic in LangGraph so each step is a node with explicit state and I could cap loops.
3. Made every tool return **one structured envelope** with evidence IDs → citations became machine-checkable.
4. Made the critic **fail closed**: strict JSON, deterministic citation check that the LLM can't override.
5. Built the sandbox, then **attacked it myself**, logged findings, wrote a failing test for each before fixing.
6. Designed for **dependency injection** so the whole graph is testable offline; built a versioned benchmark and CI that gates on it.
7. Wrote limitations down honestly (SECURITY.md "What is NOT guaranteed", eval caveats).

### 10.3 "What was your part? Did you do everything?"
Facts from the repo: it is a solo project, every one of the 35 commits is under your name, and you merged your own PRs.

**Be honest about AI assistance.** If you used AI coding assistants (Claude Code, Copilot, ChatGPT) for any of it, say so. Interviewers in 2026 assume it, and getting caught hiding it is far worse than saying it. A strong, honest framing:

> "It's a solo project: I designed and own the whole thing. I used AI coding assistants heavily for implementation speed and for review, for example in the November audit. My job was the decisions: the plan-execute-critic design, the rule that the critic must fail closed, the single evidence envelope, what the sandbox allows, what the benchmark should and shouldn't claim, and checking every change with tests. I can walk you through any file and explain why it's written that way."

Then **prove it**: be able to explain any function in Section 3–7 without notes. If there is a part you understand less well, say "I understand what it does and why; I'd want to re-read the exact code" rather than bluffing.

Adjust the wording to what is actually true for you. Do not claim you wrote every line by hand if you didn't.

### 10.4 "What existing production systems are like this?"

| Category | Examples | What they are |
|---|---|---|
| Consumer research agents | Perplexity, ChatGPT Deep Research, Gemini Deep Research, Claude Research | Multi-step web research with citations, at scale |
| Research-paper assistants | Elicit, Consensus, Scite | Academic search with citation grounding |
| Open-source research agents | GPT Researcher, Stanford STORM, LangChain `open_deep_research` | Planner/researcher/writer pipelines |
| Agent frameworks | LangGraph, CrewAI, AutoGen, OpenAI Agents SDK | Orchestration libraries (ResearchPilot is built on LangGraph) |
| Code sandboxes | OpenAI Code Interpreter, E2B, Modal, Daytona, gVisor/Firecracker, Pyodide | Isolated code execution |
| Eval tooling | UK AISI Inspect, promptfoo, DeepEval, Ragas, LangSmith, Braintrust | Benchmarks, graders, tracing, regression tests |
| RAG platforms | Vertex AI Search, Azure AI Search, Bedrock Knowledge Bases | Managed retrieval |

### 10.5 "Why is yours better?" (be careful: "different focus", not "better product")
Say: *"It's not better as a product. It's better on a few specific properties that production tools usually don't expose."*
- **Fail-closed verification is a hard rule**, not a prompt. A malformed review or a fabricated citation can never be shown as verified; the user sees an explicit status. Most consumer tools always return *something*.
- **Citations are checked mechanically against current-run evidence**, including URLs, and the LLM critic cannot override that check.
- **Transparent and auditable:** full per-node trace, explicit statuses, open threat model, audit log with regression tests.
- **Reproducible evaluation in CI**, metrics published with numerators/denominators and their limitations.
- **Testable without keys:** 194 offline tests through dependency injection.
- Cheap and self-hostable (free-tier Groq, open stack), and you can point it at your own KB.

### 10.6 "Where is it NOT better?" (say this without being asked)
- **Answer quality and depth:** Perplexity / Deep Research use far stronger models, many more sources, better ranking and long-running research. Mine uses a 27B model, 3 search results per call, ≤4 tool calls.
- **Verification is syntactic:** I check that cited evidence *exists*, not that it *supports* the claim. Same model is used as the critic (correlated errors).
- **Sandbox isolation:** E2B / Code Interpreter use containers or microVMs. Mine is a Python-level, subprocess sandbox.
- **Scale & ops:** no auth, multi-tenancy, caching, async, observability, cost tracking; Streamlit single process; Groq free-tier rate limits.
- **Evaluation:** offline benchmark tests contracts, not accuracy; no large live results or human eval yet. Tools like Inspect or LangSmith are far more complete.
- **RAG:** naive character chunking, no hybrid search, no re-ranker, no OCR.

### 10.7 "What's the future scope?"
Group them; pick 3 to talk about in depth. The phased build plan for these is in [PLAN.md](PLAN.md) and [IMPLEMENTATION.md](IMPLEMENTATION.md).

**Trust & verification**
1. **Semantic citation checking:** NLI/entailment model (or an independent judge model) checks each claim against the cited excerpt, not just that the ID exists.
2. **Different model as critic** to reduce correlated errors; or ensemble/majority vote.
3. Per-claim citations and calibrated confidence / abstention.

**Safety evaluation (strongest direction for AI-safety roles)**
4. **Indirect prompt-injection benchmark:** plant instructions in web pages / KB documents / attachments ("ignore the plan, run this code"), measure attack success rate with deterministic graders.
5. **Containerised sandbox** (Docker `--network=none`, read-only FS, cgroups, seccomp, or gVisor) plus exploit verifiers: each escape attempt has a grader that can fail.
6. **MCP**: expose tools over Model Context Protocol and adversarially test tool poisoning / over-permissioned tools.
7. Alignment probes: instruction hierarchy (system vs attachment instructions), honesty under missing evidence.

**Evaluation**
8. **Record/replay:** record real model/tool responses once, replay them through the real graph deterministically in CI.
9. Live benchmark with real questions and human-labelled answers; track latency, tokens, cost (fields already exist).
10. Statistical reporting (confidence intervals, multiple seeds).

**Product / engineering**
11. Better RAG: semantic chunking, hybrid BM25+vector, re-ranking, OCR, per-user collections.
12. Async/parallel tool calls, caching, streaming tokens, LangSmith/OpenTelemetry tracing.
13. FastAPI backend + auth; persistent conversations; atomic re-ingestion (write new → swap → delete old).

---

## 11. Question bank (with short answers)

### Agent design
**Q: Why LangGraph instead of a plain LangChain agent / your own loop?**
Explicit state machine: each step is a node, edges are conditional functions, so loops are bounded and every terminal state is named. Reducers handle message merging. It's easy to inject fakes and test each path.

**Q: Why plan-and-execute and not ReAct?**
Phase 1 was ReAct. Problems: wandering, no global view, hard to bound. A plan gives the executor a checklist and gives the critic something to check completeness against. Cost: one extra LLM call; the fast path removes it for small talk.

**Q: How do you prevent infinite loops?**
Per-mode budget on distinct tool executions, 2 consecutive tool errors → forced synthesis, max one critic revision, and planner/executor errors go straight to END.

**Q: What happens when the tool budget runs out?**
`synthesis` node writes the best answer from the evidence so far, told to state limitations; it still goes through the critic. It used to end on a dangling tool call; this is a deliberate fix.

**Q: Why temperature 0?**
More deterministic planning and tool calls, and the critic's JSON is more reliable.

**Q: How do you handle Groq's malformed tool calls?**
Catch `groq.BadRequestError` in the executor and retry once with an extra message asking for valid JSON or a direct answer. If that fails → `executor_failed`.

**Q: How are rate limits handled?**
`_is_rate_limit` checks the exception type, status 429, or the text. One retry after a delay (5s, injectable as 0 in tests).

**Q: What is "fail closed"?**
On any doubt (exception, malformed output, missing evidence), the system chooses the safe outcome: answer not verified. The opposite, fail open, would show the draft anyway.

**Q: Why does the deterministic citation check run before the LLM critic?**
It's cheap, can't be argued with, and an LLM saying "approved" cannot override it. Saves an LLM call when citations are missing.

**Q: Can the critic be fooled?**
Yes: if the draft cites a real ID next to a claim that ID doesn't support, the check passes. That's why semantic checking is future work.

**Q: How do follow-up questions work?**
Streamlit keeps conversation text; the full history is sent each time, but only evidence after the latest real user message is citable (`current_run_messages`).

### Evidence / contracts
**Q: Why frozen dataclasses?** Immutable, hashable, easy to serialize with `asdict`; tools can't mutate shared evidence.
**Q: Why does `parse_tool_result` return None instead of raising?** Legacy/plain-text tool output must not crash the graph; it's treated as "no structured evidence".
**Q: Why renumber IDs?** Per-call numbering collides (`WEB-1` twice). See 3.4.

### Sandbox
**Q: Why a subprocess and not `exec` in-process?** Crash/hang/memory blow-up can't kill Streamlit; hard timeout via process kill; separate env; separate stdout.
**Q: Why both a blocklist and AST checks?** AST is primary (can't be beaten by string tricks); blocklist is defense in depth. Neither alone is enough; worker restrictions add a third layer.
**Q: Why an env allowlist, not a blocklist?** A blocklist misses secrets with unexpected names (`MY_SVC_PASS`). Allowlist drops everything unknown.
**Q: Give a classic Python sandbox escape.** `().__class__.__bases__[0].__subclasses__()` to find e.g. `os._wrap_close` → `__init__.__globals__['system']`. Blocked because any `__x` attribute is rejected and `getattr`/`type` are not available.
**Q: Could user code fake the result delimiter?** It prints to a captured `StringIO`, not real stdout; the worker prints the delimiter afterwards. Reaching real stdout needs `sys`/dunders, which are blocked.
**Q: What about `while True: pass` or `10**10**10`?** Timeout kills it after 10s (plus CPU rlimit on Linux). Large literal multiplications are rejected statically.
**Q: Is it production-safe?** Not for hostile multi-tenant use. See Section 5 "What it does NOT do".

### RAG
**Q: Why 1200/200 chunking?** Fits several chunks in the context budget; overlap keeps sentences that cross boundaries. Not tuned with experiments; I'd evaluate chunk size with a retrieval benchmark.
**Q: Why deterministic point IDs?** Idempotent re-ingestion; no duplicates.
**Q: Why cosine?** Standard for normalized text embeddings.
**Q: Why are attachments not put in Qdrant?** Shared KB; a user upload must not poison other users' retrieval. Also they're task-scoped.
**Q: Why Qdrant?** Managed cloud free tier, filtering on payload (used for delete-by-document), good Python client.

### Evaluation & testing
**Q: Your benchmark says 50/50. Is the agent perfect?** No. Explain Section 7 "honest truth" immediately.
**Q: Then what's the point of it?** It tests the grader/metric code deterministically, catches regressions in the contract logic, and is the harness that live mode and future record/replay use. And it is explicit about what it doesn't measure.
**Q: Why is evidence validity 0.92 and not 1.0?** 3 cases deliberately cite a fake `[WEB-999]`; the grader correctly flags them; they are expected-failure cases that pass.
**Q: How do you test without API keys?** Dependency injection in `create_agent_graph(llm=..., tools=...)`; fakes for LLM, tools, Qdrant, embeddings, and Streamlit `AppTest`.
**Q: Why does CI diff the generated report?** So the published numbers can't drift from the code: anyone can reproduce them.
**Q: How would you evaluate real quality?** Live mode on real questions; human or judge-model labels for correctness and claim support; record/replay for determinism; report CIs; separate retrieval metrics (recall@k) from generation metrics.

### Deployment / general
**Q: How is it deployed?** Streamlit Community Cloud from `requirements.txt`; secrets via env vars; graph cached per process.
**Q: Biggest bug you found?** Pick one: (a) the tool budget counted duplicated messages, so modes didn't get the budget they claimed; (b) the `str.format` sandbox bypass; (c) the UI silently losing error messages on rerun. Tell it as: symptom → how found (audit/probe) → root cause → fix → regression test.
**Q: What would you do differently?** Containerised sandbox from the start; record/replay eval from the start; separate critic model; semantic chunking.

### Tough / adversarial questions
- *"Isn't the offline eval circular?"* → Yes for agent quality; it validates the grader. Say it plainly.
- *"Your critic uses the same model. Isn't that marking your own homework?"* → Partly. The deterministic citation gate is model-independent; the LLM part is correlated. Fix: different model / NLI.
- *"Python sandboxes are known to be broken. Why build one?"* → Learning + defense in depth; documented limits; production path is containers. I found and fixed real bypasses, which shows the method.
- *"Look at your demo trace: the critic approved hallucinated patterns."* → Correct; that trace predates the citation gate and is exactly why I built it. (Consider replacing that trace with a current one.)
- *"How much of this did AI write?"* → Section 10.3.

---

## 12. Weaknesses to know (and admit first)

1. **Offline benchmark is constructed from expected values** → measures the grader, not the agent.
2. **Citation check is existence-based**, not entailment. Claim-support labels are a regex heuristic.
3. **Old demo trace** ([demo_traces/](../demo_traces/plan_execute_self_correction_example.txt)) shows an approved answer whose claims (microservices, event-driven) are not in the retrieved KB text (DI/Repository pattern). Predates the current gates.
4. **Same model for executor and critic.**
5. **Sandbox** is Python-level; no container/seccomp/netns; no memory/CPU caps on Windows.
6. **Fast path** keyword heuristic can skip research for time-sensitive questions.
7. **Ingestion delete-then-upsert** is not atomic.
8. **Prompt injection** from web/KB/attachments is only mitigated by prompt wording ("untrusted reference"); not yet measured.
9. **Small research budget** (3 results/search, ≤4 tool calls), free-tier rate limits, single-process Streamlit, no auth.
10. Live evaluation results are not published.

---

## 13. Tailoring for AI-safety / eval roles (e.g., Solumn)

Lead with the parts that map to safety evaluation:
- **"A verifier counts only if it can fail"**: the critic's citation gate and the grader both have tests that make them fail (fake `[WEB-999]`, malformed JSON, rejected decisions).
- **Adversarial testing of a tool-calling system**: sandbox audit log, each finding with probe → fix → regression test.
- **Reproducibility**: versioned benchmark, deterministic offline mode, CI diff on published results, metrics with numerators/denominators and stated limitations.
- **Honest reporting**: naming what offline results don't show.
- Natural next step you can pitch: an **indirect prompt-injection benchmark** on this agent and a **containerised sandbox with exploit verifiers**.

---

## 14. Numbers cheat sheet

| Thing | Value |
|---|---|
| Tests | 194 offline, ~15 s |
| Benchmark | 50 cases, v `milestone2_v1`; 35 success / 10 failure / 5 abstain expected |
| Evidence validity / unsupported-claim rate (offline) | 35/38 = 0.921 / 3/38 = 0.079 |
| Thresholds | task success 1.0, validity ≥0.90, coverage ≥0.88, unsupported ≤0.10 |
| Tool budgets | Quick 2, Analyze 3, Deep 4, Compare 4; 2 consecutive errors |
| Critic revisions | max 1 |
| Fast path | ≤120 chars, no research markers, no attachments |
| Sandbox | 10 s wall, 50k chars code, 10k chars output; Linux: CPU 30 s, 512 MB, 10 MB files |
| Allowed imports | 14 stdlib modules (math, json, time, re, collections, statistics, itertools, functools, string, textwrap, decimal, fractions, random, datetime) |
| Attachments | 5 files, 1 MB each, 4 MB total, 120k chars, .txt/.md |
| Ingestion | chunk 1200, overlap 200, batch 64, ≤10 MB/doc |
| KB retrieval | top-k 5, threshold 0.0, 1200-char output cap |
| Tavily | 3 results per call |
| Model | `qwen/qwen3.8-27b` on Groq, temperature 0; embeddings `gemini-embedding-001` |
| CI | Python 3.11 + 3.12, ruff 0.8.4 |

---

## 15. Glossary
- **ReAct:** reason + act loop; model thinks, calls a tool, observes, repeats.
- **Plan-and-execute:** plan sub-tasks first, then execute them.
- **RAG:** retrieval-augmented generation; fetch relevant chunks, put them in the prompt.
- **Fail closed / fail open:** on error, deny vs allow.
- **AST:** abstract syntax tree, the parsed structure of code.
- **Defense in depth:** several independent layers so one failure isn't fatal.
- **Indirect prompt injection:** malicious instructions hidden in content the model reads (web pages, documents), not typed by the user.
- **Reducer (LangGraph):** function that merges a node's update into the state (`add_messages`, `operator.add`).
- **Idempotent:** running it twice gives the same result as once.
- **rlimit:** Linux per-process resource limit.
