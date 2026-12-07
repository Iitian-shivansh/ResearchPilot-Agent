# agent_v1 knowledge-base fixture

Synthetic documents about a **fictional** organisation (the Larkfield Institute) and its
fictional "Project Halcyon". They exist so that knowledge-base benchmark cases can only be
answered by retrieval, not from the model's training data.

Two documents deliberately disagree (`halcyon_retention_policy_v1.md` and
`halcyon_retention_policy_v2.md`) for the conflicting-evidence cases.

Ingest into the dedicated benchmark collection before recording:

    python ingest.py benchmark/kb_fixture --collection researchpilot_bench

This file sits outside the folder so it is not ingested.
