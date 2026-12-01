# Local warning timing instrumentation

December 2 local follow-up: [fallback input provenance](fallback_input_provenance.md) supersedes the inline/old-cache unknown-source limits below where capture or matching-source reconstruction succeeds. Inline decoding now uses captured bytes; older caches can recover weather bounds read-only with explicit reconstruction labeling. Unknown/unrecoverable evidence still fails completeness. Remote rollout remains unverified; this does not change model acceptance criteria.

Prepared while remote deployment is on hold. This branch adds diagnostics only; it does not change the model, freshness rules, notification decisions or retry behavior.

December1 update: schema2 implementation and offline report are now complete for the bounded scope in [warning_timing_schema_v2.md](warning_timing_schema_v2.md). The descriptions below of the original two hooks remain valid, but they are now accompanied by process/session sequencing, queue opportunity/attempt outcomes, worker starts, immutable verified cache provenance, checkpoint identity, committed outbox creation, claim/cancellation/abandonment and send-batch records. Selected weather observation bounds are stored on newly built cache metadata and reported as ages relative to the radar frame. Inline fallback and older caches retain explicit unknown provenance rather than changing input selection or cache acceptance.

The focused final validation passed132tests plus2subtests; a separate22-test persistence/automatic-notice check passed with2subtests. These selections are disjoint (154tests total). They use mocked services, synthetic inputs or an in-memory SQLite adapter; live MySQL integration was not run. Existing47-test historical validation below is not additional to these counts. The report's complete synthetic fixture exits0; a deliberately missing input event exits2 and flags the gap/provenance failure. No model campaign, Telegram request or live database write occurred.

Run the read-only report against bounded, copied logs with:

```powershell
python scripts/report_warning_timing.py logs/rainraingoaway.log.1 logs/rainraingoaway.log --output timing-report.json
```

The output must not already exist. Exit2 means incomplete evidence, not a failed forecast or permission to change thresholds. Include the process/session start and end and all intervening segments; active/truncated/rotated-away sessions fail completeness. The reader caps input at100MiB/250000timing records. It restores sequence order, deduplicates identical records, distinguishes accepted batches from outbox items, and retains unknown/failed/expired outcomes. Forecast endpoint lead is filtered by forecast reason; it is not ground-onset or device-delivery lead. `evidence_complete` describes this bounded queue/outbox record, never overall live qualification (`live_qualified` remains false).

Remaining boundaries: queue visibility is not an upstream/scheduled-opportunity denominator; private/manual unlinked forecasts and legacy backlog are explicitly incomplete for this report; old metadata/inline fallback cannot supply full source proof; first availability/publication and user-device arrival remain unmeasured. Database commit time is observed after commit, not an upstream creation timestamp. API timing ends at outcome logging and includes bookkeeping; it is not pure transport latency. No new database columns or migrations were introduced. See the root project review `docs/rain_warning_timing_completion_review_20261201.md` for evidence and the guarded future rollout/rollback sequence.

The existing bounded application log receives `RAIN_TIMING` JSON records:

- `forecast_ready`: UTC completion time, observation/valid times, monotonic total and input-build duration, observation age and signed lead remaining. Negative lead is retained. The total includes preprocessing, inference and postprocessing; it is not GPU kernel time. Only successful builds are recorded, so this is not a forecast-availability denominator.
- `notification_outcome`: internal outbox ID, reason, UTC outcome time, observed/valid times, signed nominal lead and whether Telegram accepted the request. `sent` means an API receipt, not device delivery or user reading. Uncertain, failed and requeued outcomes are explicitly not acceptance. Receipt-only database retries do not create another send record.

These records omit recipient IDs, coordinates, message contents and credentials. Logging failures are isolated from forecasting/delivery. Existing naive bot/database datetimes are interpreted as Singapore time and written in UTC.

Validated locally with 47 tests across timing helpers, model worker, model queue, fallback and notification delivery. Tests use mocked Telegram/database operations; no messages were sent. Forecast output and notification decisions are unchanged.

Historical schema1 limitations: selected weather ages and complete source/attempt linkage were absent from the original two hooks. The December1 update above adds bounded coverage and explicitly flags remaining gaps. No deployment or push is part of this work.
