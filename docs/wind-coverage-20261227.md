# Wind coverage check, 27 December 2026

Read-only maintenance check on the homelab. Run `PYTHONPATH=src python -m wind_coverage data` from the release tree with both SQLite archives and the environment CSVs. The default window is the last 12 inferences. Output includes independent paired wind readings and candidate matches, with both station IDs preserved. The command never fills a model input.

The 11:00 SGT file had 13 complete rows of 16. The first archive receipt came after this forecast. For 11:05 through 11:50 inclusive, all ten latest frames matched their recorded CSV hashes. Every forecast had 17 paired wind sites observed within ten minutes of its tick and received by generation. These include repeated observations. The ten latest frames had 127 complete rows out of 157, with S23, S24 and S80 missing both wind fields each time.

S199 and S24 have identical published coordinates. A unique coordinate match within two minutes of the weather row offers nine more pairs (136/157). At 11:15 the forecast used the 11:10 file with 11:03 measurements, too early for the 11:14 wind. Do not infer sensor identity or use a later revision. The nearest wind sites to S23 and S80 were S121 and S104, approximately 1.7 and 4.4 km away. Keep them independent.

The collector already retains wind-only sites. If research resumes, evaluate independent wind vector interpolation against the existing complete-row input using paired forecasts before changing production. This short sample cannot establish typical coverage or forecast skill.
