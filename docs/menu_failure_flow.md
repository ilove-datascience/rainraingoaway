# Forecast freshness and menu failure handling

December 2 local review traced the persistent keyboard through successful and failed forecast requests. The six home buttons and navigation remain unchanged. New locations still default to alerts on; saved locations can independently turn alerts off without losing manual forecasts.

Three gaps were repaired:

- Manual radar and forecast-fallback replies now show the observation age at send preparation. At the existing ten-minute observation-alert freshness boundary they prominently say `OLDER RADAR` and explain that conditions may have changed. Future-dated frames say `RADAR TIME UNVERIFIED`. The original dated observation remains available; no source, forecast threshold or automatic-alert eligibility rule changes.
- Location/settings lookup failures now produce a short retry message without removing the keyboard, replacing saved settings or silently showing a generic map. Help, Back and Close remain available from the previous menu. Failed alert writes retain the previous selection and can be retried; this was verified against the existing explicit, idempotent setting operation.
- Current forecast rechecks the daily outlook's existing validity/issue-age rules after hourly fetching. An expired outlook is withheld with a retry message. If refreshing crosses Singapore midnight, the prior day's hourly percentages are omitted rather than relabeled as today's forecast. Validity and issue time remain visible in the daily-bulletin format. A provider outage never silently reuses the scheduled-bulletin cache for this action.

Validation: 163 tests and 25 subtests passed in 5.97 seconds. Eighteen opt-in MySQL temporary-table tests were skipped; they are not included as passes. Tests use mocked Telegram/weather endpoints and isolated SQLite persistence. Existing SQLite datetime and Telegram retry-duration deprecation warnings remain. Windows asyncio checks required normal permissions for its local socket-pair initialization. No real messages, provider downloads, MySQL writes, model run or protected-data access occurred.

The selected suite covers keyboard toggling/persistence, unavailable settings and recovery, old/future radar captions, stale forecast fallback, expiry during hourly fetching, midnight rollover, missing hourly data, bounded request timeout/cancellation, per-location subscription isolation, default-on behavior, pending-alert cancellation and send-time eligibility. This validates handler output and state, not a visual inspection of a Telegram client or deployed performance.

Next release work: publish this change together with the completed captured-input provenance follow-up; pin the guarded deployment to the published revision; when remote access returns, preserve the old image/logs and validate assets/schema/startup before measuring live timing. Do not infer improved model accuracy from UI or provenance correctness.
