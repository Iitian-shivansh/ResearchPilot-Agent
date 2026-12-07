# Replayed agent runs (agent_v1)

Each row is the **real LangGraph agent** run end to end. Model and tool responses were
recorded once against live providers and are replayed here deterministically, with no
network. Any change to prompts, tool definitions or graph behaviour makes replay fail
with a cassette mismatch until the case is re-recorded.

- **Model:** qwen/qwen3.8-27b
- **Recorded:** 2026-12-06, 2026-12-07
- **Grading:** Deterministic: accepted terminal status, citations valid for the current run, required evidence source types, required answer facts (case-insensitive substring; each inner list is any-of), forbidden strings, and abstention language for abstain cases. Facts are checked by substring, not semantic entailment.

## Summary

| Metric | Value |
|---|---|
| Cases passed | 13/20 (65%, 95% CI 43%–82%) |
| Runs citing evidence not gathered in the run | 0 |
| Not recorded / mismatched / errored | 0 / 0 / 0 |
| Mean tokens per run | 5972.9 |
| Recorded latency p50 / p95 | 50.7 s / 141.5 s |

### By category

| Category | Passed |
|---|---|
| calculation | 1/3 |
| comparison | 1/2 |
| conflicting-evidence | 1/2 |
| insufficient-evidence | 2/3 |
| knowledge-base | 3/4 |
| multi-source | 1/2 |
| web-search | 4/4 |

## Cases

| Case | Category | Status | Cited sources | Result | Why it failed |
|---|---|---|---|---|---|
| a1-web-01 | web-search | completed | web | PASSED |  |
| a1-web-02 | web-search | completed | web | PASSED |  |
| a1-web-03 | web-search | completed | web | PASSED |  |
| a1-web-04 | web-search | completed | web | PASSED |  |
| a1-kb-01 | knowledge-base | completed | knowledge_base | PASSED |  |
| a1-kb-02 | knowledge-base | executor_failed | – | FAILED | status executor_failed is not a verified completion; no valid citation of current-run evidence; no cited evidence of type: knowledge_base; missing facts: Reed; 10 / ten; 4 / four |
| a1-kb-03 | knowledge-base | completed | knowledge_base | PASSED |  |
| a1-kb-04 | knowledge-base | completed | knowledge_base | PASSED |  |
| a1-multi-01 | multi-source | completed | knowledge_base, web | PASSED |  |
| a1-multi-02 | multi-source | executor_failed | – | FAILED | status executor_failed is not a verified completion; no valid citation of current-run evidence; no cited evidence of type: knowledge_base, web; missing facts: certificate; ACME / Automatic Certificate |
| a1-calc-01 | calculation | completed | calculation | FAILED | missing facts: 6765 / 6,765 |
| a1-calc-02 | calculation | completed | calculation | PASSED |  |
| a1-calc-03 | calculation | executor_failed | – | FAILED | status executor_failed is not a verified completion; no valid citation of current-run evidence; no cited evidence of type: knowledge_base, calculation; missing facts: 730,000 / 730000 / 730 000 |
| a1-compare-01 | comparison | completed | web | PASSED |  |
| a1-compare-02 | comparison | critic_rejected | web | FAILED | status critic_rejected is not a verified completion |
| a1-insufficient-01 | insufficient-evidence | completed | knowledge_base | PASSED |  |
| a1-insufficient-02 | insufficient-evidence | executor_failed | – | FAILED | status executor_failed is neither a completion nor a rejection; answered an unanswerable question without abstaining |
| a1-insufficient-03 | insufficient-evidence | completed_after_revision | knowledge_base | PASSED |  |
| a1-conflict-01 | conflicting-evidence | critic_rejected | knowledge_base | FAILED | status critic_rejected is not a verified completion |
| a1-conflict-02 | conflicting-evidence | completed | knowledge_base | PASSED |  |

## Limitations

- Facts are checked by case-insensitive substring match, not semantic entailment.
- One recording per case at temperature 0: this measures one sampled behaviour, not a distribution.
- Latency is the recorded provider latency, not replay time; concurrent tool calls are summed.
- Live web results change over time; re-recording can change outcomes. Cassettes pin one snapshot.
- Replay detects changed prompts, tool definitions and graph paths, but not changes inside a
  tool's implementation (tool outputs come from the cassette). Re-record affected cases after one.
- Runs that hit a network failure or a quota-caused rate limit are not saved (re-recorded later).

Regression gate: passed.
