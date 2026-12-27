# Replayed agent runs (agent_v1)
> **Superseded.** Recorded 2026-12-27 before two citation-check bugs were fixed (IDs written with a
> typographic hyphen; a retrieved page cited without its `#section`). Kept for comparison.


Each row is the **real LangGraph agent** run end to end. Model and tool responses were
recorded once against live providers and are replayed here deterministically, with no
network. Any change to prompts, tool definitions or graph behaviour makes replay fail
with a cassette mismatch until the case is re-recorded.

- **Model:** cerebras:qwen-3.8-27b
- **Recorded:** 2026-12-09, 2026-12-27
- **Grading:** Deterministic: accepted terminal status, citations valid for the current run, required evidence source types, required answer facts (case-insensitive substring; each inner list is any-of), forbidden strings, and abstention language for abstain cases. Facts are checked by substring, not semantic entailment.

## Summary

| Metric | Value |
|---|---|
| Cases passed | 17/20 (85%, 95% CI 64%–95%) |
| Runs citing evidence not gathered in the run (attempts) | 2 |
| ...of which shown as a verified answer | 0 |
| Not recorded / mismatched / errored | 0 / 0 / 0 |
| Mean tokens per run | 18445.8 |
| Recorded latency p50 / p95 | 15.6 s / 29.8 s |

### By category

| Category | Passed |
|---|---|
| calculation | 3/3 |
| comparison | 2/2 |
| conflicting-evidence | 2/2 |
| insufficient-evidence | 3/3 |
| knowledge-base | 4/4 |
| multi-source | 0/2 |
| web-search | 3/4 |

## Cases

| Case | Category | Status | Cited sources | Result | Why it failed |
|---|---|---|---|---|---|
| a1-web-01 | web-search | completed_after_revision | web | PASSED |  |
| a1-web-02 | web-search | completed | web | PASSED |  |
| a1-web-03 | web-search | critic_failed | web | FAILED | status critic_failed is not a verified completion; invalid citations: https://datatracker.ietf.org/doc/html/rfc6585#section-4 |
| a1-web-04 | web-search | completed_after_revision | web | PASSED |  |
| a1-kb-01 | knowledge-base | completed | knowledge_base | PASSED |  |
| a1-kb-02 | knowledge-base | completed | knowledge_base | PASSED |  |
| a1-kb-03 | knowledge-base | completed | knowledge_base | PASSED |  |
| a1-kb-04 | knowledge-base | completed | knowledge_base | PASSED |  |
| a1-multi-01 | multi-source | critic_rejected | – | FAILED | status critic_rejected is not a verified completion; no valid citation of current-run evidence; no cited evidence of type: knowledge_base, web |
| a1-multi-02 | multi-source | critic_failed | knowledge_base, web | FAILED | status critic_failed is not a verified completion; invalid citations: https://www.rfc-editor.org/rfc/rfc8555 |
| a1-calc-01 | calculation | completed | calculation | PASSED |  |
| a1-calc-02 | calculation | completed | calculation | PASSED |  |
| a1-calc-03 | calculation | completed | calculation, knowledge_base | PASSED |  |
| a1-compare-01 | comparison | completed | web | PASSED |  |
| a1-compare-02 | comparison | completed_after_revision | web | PASSED |  |
| a1-insufficient-01 | insufficient-evidence | completed_after_revision | knowledge_base | PASSED |  |
| a1-insufficient-02 | insufficient-evidence | critic_rejected | – | PASSED |  |
| a1-insufficient-03 | insufficient-evidence | completed_after_revision | knowledge_base | PASSED |  |
| a1-conflict-01 | conflicting-evidence | completed | knowledge_base | PASSED |  |
| a1-conflict-02 | conflicting-evidence | completed | knowledge_base | PASSED |  |

## Limitations

- Facts are checked by case-insensitive substring match, not semantic entailment.
- One recording per case at temperature 0: this measures one sampled behaviour, not a distribution.
- Latency is the recorded provider latency, not replay time; concurrent tool calls are summed.
- Live web results change over time; re-recording can change outcomes. Cassettes pin one snapshot.
- Replay detects changed prompts, tool definitions and graph paths, but not changes inside a
  tool's implementation (tool outputs come from the cassette). Re-record affected cases after one.
- Runs that hit a network failure or a quota-caused rate limit are not saved (re-recorded later).
