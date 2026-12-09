# Incident report: Halcyon ingest outage, 3 June 2025

_Synthetic benchmark fixture. The Larkfield Institute and Project Halcyon are fictional._

On 3 June 2025 the Halcyon ingest gateway rejected all uploads for 47 minutes.

Root cause: the TLS certificate on the ingest gateway had expired. Certificate renewal was a
manual task and the renewal reminder was sent to a mailbox that was no longer monitored.

Follow-up actions: automate certificate renewal and add an alert 21 days before expiry.
