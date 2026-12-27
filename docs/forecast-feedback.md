# Forecast and radar feedback

Report what you see at the named location **right now**. The buttons open
immediately and close one hour after Telegram sends the message, even when the
radar image is older or the forecast is for later. Request a fresh update after expiry.

Each tap records a separate observation. Only the reporter sees the confirmation,
for example "Main · raining · 12:14:03 SGT ✓". Buttons stay available to the group.
Older messages that asked about a specific weather time require a fresh update.

Saved and shared locations, actual radar, radar fallbacks and automatic notices
support feedback when a location is available. The original message context stays
fixed even if the user moves a saved location.

## Storage and deployment

No new dependencies or MySQL migration are required. The bot creates
`data/forecast_feedback.sqlite3` on first use. The existing Docker `data/` mount
persists it across container rebuilds. Keep this database with your private data
backups; it includes location coordinates, chat IDs, and reporter IDs. It is ignored
by Git and should not be published.

On the machine running the bot:

```sh
git pull
docker compose -f compose.bot.yaml up -d --build bot
```

The bot adds `feedback_events` on first use. Join its token to
`feedback_snapshots.token` for immutable location and message context. Use
`feedback_events.reported_at` for the observation, never the snapshot's
`observed_at` or `target_at`. Telegram provides no phone tap timestamp. The bot
timestamps callbacks in UTC on entry to the polling queue, before waiting for
handlers or storage. Network and polling delays remain possible. A duplicate
callback ID cannot insert another observation.

The legacy `feedback_reports` table retains original target-time votes unchanged.
Current events count toward participation and are summarized separately from
target-time votes. For analysis, keep distinct times, account for repeated reports
by the same person and retain disagreement between people. A value of 1 for
`raining` means rain and 0 means dry.

These are unverified, point-location human observations. They do not change the
live model, suppress alerts, or enter training automatically. Compare them with
rain gauges and account for radar neighbourhood size and reporting delay before
using them for evaluation or training.

If feedback storage is unavailable, weather messages still send. Failed report
writes show a retry message rather than claiming the report was saved.
