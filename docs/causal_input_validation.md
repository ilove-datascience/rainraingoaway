# Causal input fixes and release checks

The production loader now validates source contents when reading cached frames, rejects mixed cache generations, restricts weather selection to current/earlier filenames and observations, and falls back to earlier usable weather. Live input construction respects its caller's radar directory.

Follow-up fault tests exposed two additional cases: a source replaced during a cache read, and non-finite observations accepted by the uncached fallback. The reader now rechecks source identity before returning; weather construction excludes non-finite rows for both paths. No checkpoint, normalization, alert threshold or trained objective changes.

## Validation on 29 November 2026

- 59 targeted tests and 2 subtests passed. Includes actual synchronous bot input construction, changed source files, cache write failures and future-only weather rejection.
- All 1,992 previously reviewed November 15–21 input frames have valid causal weather selections matching the frozen research loader.
- All 44 fallback frames plus seven daily controls match the research inputs exactly at full resolution; all 51 cache round trips repeat exactly.
- The old cache builder accepted 1,948 frames, but its inline fallback recovered the other 44. This is not 44 newly available forecasts.
- The cold live selection changes on four frames. Old fallback chose a later filename whose observations were two minutes old; fixed selection chooses earlier files with 12–17-minute-old observations. No future observation rows were found in these four cases. First-seen availability is unknown.
- The local full-resolution sample had median cold build 1.00 seconds and cache hit 0.047 seconds. These are preprocessing timings on this machine, not production delivery latency.

This is correctness and parity evidence, not measured forecast-skill improvement. Historical cache contents were not reconstructed. The research reference already used causal weather selection, so its reported scores do not change.

## Remaining release checks

On 30 November the remaining async suite completed with normal Windows permissions: **42 tests passed in 2.63 seconds**. This resolves the previous sandbox and approval-service validation blocker. The earlier timeout remains historical evidence, not a test failure in the bot.

The passing async selection was:

```powershell
python -m pytest tests/test_model_queue.py tests/test_forecast_fallback.py tests/test_notification_delivery.py -q
```

The passing synchronous selection was:

```powershell
python -m pytest tests/test_causal_input_integration.py tests/test_causal_frame_cache.py tests/test_radar_codec.py tests/test_overlapping_windows.py tests/test_weather_retry.py tests/test_forecast_policy.py tests/test_notification_replay.py tests/test_notification_delivery.py::ClaimTests tests/test_scraper_coordination.py tests/test_bot_service.py -q
```

Before production qualification, verify the deployed revision, mounted checkpoint/normalization contract, actual source availability times, weather ages and forecast completion/delivery times. Preserve the existing freshness and missing-input fallback behavior. Old cache metadata is rejected and rebuilt lazily, so allow for initial rebuild latency. Do not infer live accuracy or usable warning lead time from a successful restart.
