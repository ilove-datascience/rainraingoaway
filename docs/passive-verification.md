# Passive bot verification

The existing bot service starts a background worker automatically. No new network feeds, reminders, MySQL migrations, model runs or alert rules are introduced. The production forecast currently targets the next five-minute tick. This is an operational log, separate from the +10 research evaluation.

## Reading the report

From the deployment directory run

    docker compose -f compose.bot.yaml exec -T bot python -m verification_report

This prints aggregate JSON from the live verification database and existing feedback store. It sends no Telegram messages and writes no data. A missing verification database is an error. A missing feedback database is flagged in the output. Use the existing notification outbox for failed or uncertain sends.

- Per processed radar tick, each grid cell with at least one automatic, alerts-enabled saved location is recorded once. This includes suppressed notifications, dry predictions and radar-only ticks. Radar-only ticks can gain a forecast later. The first available forecast wins. Gaps in processing remain gaps.
- The SQLite verification view joins radar observations at the actual target and the neighboring five-minute ticks, across midnight. It never substitutes the closest available timestamp. The operational radar value covers a one-pixel cross. The center value distinguishes a wet neighbor from a wet center. These are radar intensities, not rainfall amounts.
- The worker checks for completed gauge archives after startup and hourly. It uses the existing rainfall parser and the nearest station to the grid cell center. Distance in km, station ID and five-minute mm totals are stored. A missing reading stays unknown even if a farther station reported. The report excludes gauges beyond 5 km and requires the same station for timing comparisons. Measurements remain proxies for the saved point.
- The report compares forecasts separately with radar, gauges, and matching user reports for the same cell and target time. A hit or false alarm describes agreement with that particular source. A wet tick following a dry target does not erase a false alarm. Onset and clearance describe consecutive observation ticks only. Pending forecasts and forecasts generated too late are excluded from the comparison. Today's gauges generally arrive tomorrow.
- Successful automatic sends count once per Telegram message and once per location item. Offered locations count unique feedback button pairs. Current reports open for one hour from Telegram message time. The old five-minute target window applies only to legacy offers. Attempts include manual and automatic taps, including repeats. The answered count deduplicates by automatic offer. Mixed votes remain conflicts. Unanswered offers are unknown. Telegram acceptance does not prove phone receipt.
- Forecast offer observations cover matched positive predictions with forecast buttons. Only legacy votes label forecast targets. New reports appear separately in current_reports and count toward answered offers. The broader same-cell summary can include manual reports and reports from another person in the cell. No inference about unreported locations is justified.
- Weather file publication times are logged with their archive ticks, independently of the measurements inside each file. These timestamps do not establish upstream publication time.

## Storage and limitations

The worker stores data in the mounted data/verification.sqlite3 file. It prunes rows older than 90 days hourly. Backups have their own retention. Grid cells reveal approximate locations. Protect this database and backups like other private bot data. No chat IDs, names, raw coordinates, callback tokens or reporter IDs are copied into it. The receipt link is a digest of the random feedback token. See [feedback storage](forecast-feedback.md) for the separate current-condition events table.

The in-memory queue is bounded and writes are best effort. Process shutdown, overflow or storage errors can lose observations. Check logs for verification warnings. If rolling back the image, leave the new file intact. Earlier versions ignore it. This feature collects prospective evidence only.

## Raw outputs and input quality

The same database retains three additional tables for 90 days. The report includes a diagnostics section. No network access is used for verification.

- `model_outputs` stores the center and valid axial neighbors of each automatic forecast location in native model coordinates, before the vertical display flip. Join to `points` on site, observed and generated. The pixels JSON contains native offsets, last input radar, predicted delta, unclamped intensity, nonnegative intensity (raw), rain logit, sigmoid score, probability pass, component mask and final gated intensity. These are model values, not millimeters or calibrated rain probabilities. A spatial veto means a pixel passed the probability and intensity rules but no pixel in the cross remained above the alert intensity after component filtering. No national output maps or additional user identifiers are archived.
- `model_inputs` links by generated timestamp. It includes the loaded checkpoint filename, stable SHA-256 if available, gate settings, and chronological input frame records. Frame details include input paths reduced to basenames, source hashes, array hash, decoder, cache path type, frame lag, weather fallback lag, selected row count and observation time bounds where known. Frame age and observation ages use the recorded forecast generation time. A reused frame is counted once per use. The oldest history frame is expected to be older than the issue tick.
- Weather fields are audited on the background worker against the exact selected CSV hash. A missing or replaced file yields unknown or changed-source status. Missing or nonfinite fields count across time-eligible source rows before dropping partial rows. They do not imply those rows entered the model. Wind offsets are checked where available because a merged row timestamp can differ from a wind measurement. The collector never changes which rows are fed to the model.
- `input_attempts` records queue outcomes such as waiting for history, expired, failed or usable. Retries can produce multiple outcomes per tick. Missing-output counts include prior records without diagnostics. These counters do not measure delivery or skill.

For a deployment check, verify that a fresh processed tick has one stable checkpoint, three chronological frames and one output per eligible cell. Compare the maximum final value across that cell's pixels with the stored point forecast. Inspect missing outputs, weather fallback, unverified sources and late wind offsets before interpreting any comparison.

## Passive weather archive added December 27, 2026

The bot runs a background worker writing to `/app/data/observations.sqlite3` with 90 days of retention by receipt time. Run `docker compose -f compose.bot.yaml exec -T bot python -m scraping.observations` to check successful polls, gaps, latest observation and receipt times. Older images ignore the file.

- [NEA lightning](https://data.gov.sg/datasets/d_08238953fe0f6dd13f10714ebfbcb9f9/view) is polled every two minutes using overlapping pages. Each interval contains its update time and a list of strike times, types, latitudes and longitudes. Empty lists are valid observations. Missing intervals remain unknown. See the [source review](weather-source-review-20261226.md) for limitations.
- [NOAA Aviation Weather Center METAR](https://aviationweather.gov/data/api/) is checked every five minutes for the previous two hours at WSSS and WSSL. The archive keeps QNH in hPa, provider receipt time and the raw report. A poll does not imply a new airport observation.
- Existing NEA requests supply wind direction in degrees and speed in knots before station matching. Each retained value includes coordinates and its own source time. No extra wind requests are made. The bounded queue may lose records during shutdown, storage failures or overload.

The observations table keeps changed versions in UTC. For replay, filter by both observed and received times at or before issue, then take the last received version per source, station and observed time. The latest_observations view includes later corrections and is only for current inspection. The polls table records outcomes including failures and decoded response bytes where available. Wind logs one outcome after request retries. A successful response can still contain stale observations. Neither lightning nor pressure affects predictions or alerts.

## Upper-level wind forecasts

The passive worker requests [DWD ICON Global via Open-Meteo](https://open-meteo.com/en/docs/dwd-api) once an hour with fixed coordinates around Singapore. Data by DWD and Open-Meteo under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), reorganized by valid hour. Use the [free service](https://open-meteo.com/en/terms) only for non-commercial operation. No user locations are sent.

These are 13 km model forecasts with new model runs every six hours. Repeated snapshots may contain identical forecasts. Neither the model initialization time nor publication time can be inferred from the response. The standard API combines forecast runs. Use actual local receipt as the availability boundary.

The worker saves all six hourly fields per successful poll to wind_forecasts in observations.sqlite3 and retains them for 90 days. Each cells array contains 19 grid centers, including offshore cells, with speed in m/s and direction in degrees at 10 m, 925, 850 and 700 hPa (10 m is above ground). The 19 cells are a regional sample, not independent sensors. Partial or invalid responses count as unsuccessful. In the status command, latest_valid_utc is the forecast horizon, last_success_utc is receipt and latest_utc is reserved for observations. The read-only scraping.icon_wind.available(db, issued) returns the current and next UTC hour from a single snapshot received by the supplied timezone-aware issue time. It returns an empty list if both hours are unavailable together.

On December 27, a live in-memory check returned all 19 unique cells at four levels across six hours. An earlier 15-point query resolved to only 12 unique grid centers. The fixed coordinates now request the distinct cells identified from a denser regional query. No forecast decisions or thresholds use these fields. The [station coverage audit](wind-coverage-20261227.md) remains separate. A future approved test should compare radar motion with and without these wind forecasts on the same issues and hold out independent rain episodes.
