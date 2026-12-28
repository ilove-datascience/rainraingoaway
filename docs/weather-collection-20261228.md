# Weather archive maintenance, 28 December 2026

The homelab audit covers 443 five-minute ticks from Dec 27 11:00 to Dec 28 23:50 SGT. Both radar archives passed PNG integrity checks at every tick. There were 23 absent weather CSVs. All 443 inferences and 1,772 point outputs were recorded. The latest input used an older CSV 118 times, including cases where a CSV arrived later. Treat fallback at generation and permanent file loss separately.

Humidity and temperature feeds sometimes returned different minutes for the same request. At 23:30 the last live retry received 23:29 humidity and 23:28 temperature. The same date query later returned 23:29 and 23:30. Asking for 23:28 returned all four fields at 23:28. The collector now requests newer fields again at the oldest minute when the original batches cannot align. This is bounded to ten minutes of source age and does not widen the existing two-minute wind tolerance. Missing station values remain unknown.

Use `python -m scraping.recover_weather YYYYMMDDHHMM ...` inside the bot image with explicit Singapore ticks and the mounted data directory. This tool requires a matching radar file and creates only absent CSVs. Check the matching SHA-256 receipt in `data/environment/recovery`. Never assume recovered rows were available in a live forecast. For issue-time reconstruction use the actual model input and original receipt logs. The recovery tool does not enqueue live work or write to the forecast and observation databases.

Audit scope is operational coverage only. Preserve historic model inputs and the research hold.
