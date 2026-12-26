# Singapore weather feeds reviewed December 26, 2026

This was a documentation and public endpoint check only. No operational feed, scheduled download, subscription or model input was added. The checks used no keys and did not store observation payloads.

## First choice for a future collection pilot — lightning

The [NEA Lightning Observation API](https://data.gov.sg/datasets/d_08238953fe0f6dd13f10714ebfbcb9f9/view) offers cloud-to-ground and cloud-to-cloud detections under the Singapore Open Data Licence. The current page lists two-minute updates and a typical delay of several minutes. The [older launch notes](https://guide.data.gov.sg/whats-new/release-notes-february-2025) give 2.5 to 3 minutes. Do not infer arrival time from either cadence. The [public query](https://api-open.data.gov.sg/v2/real-time/api/weather?api=lightning) returned HTTP 200 with a records container. That checks accessibility only. The provider reports possible missed and false detections, with average location errors up to about 2 km. Treat this as storm context, never as point rainfall or a safety warning.

## Second choice — pressure

The [NOAA Aviation Weather Center API](https://aviationweather.gov/data/api/) returned HTTP 200 for a [two-airport METAR request](https://aviationweather.gov/api/data/metar?ids=WSSS,WSSL&format=json). Both Singapore Changi and Seletar had an altimeter field and Q group. This is airport altimeter setting (QNH), distinct from unadjusted surface pressure. See [AWC product guidance](https://aviationweather.gov/help/data/) and [NWS terms](https://www.weather.gov/index.php/disclaimer). [Singapore AIP GEN 3.5](https://aim-sg.caas.gov.sg/aim-content/uploads/aip/12-JAN-2026/AIP/2025-11-27-000000/pdf/SG-amdt.pdf) lists half-hourly plus special observations at Changi. Do not expect a new pressure measurement every five minutes. Use a custom user agent, respect rate limits and deduplicate by station and actual report time while retaining corrections.

## Defer routine satellite downloads

The [JMA Himawari-9 AWS Open Data registry](https://registry.opendata.aws/noaa-himawari/) permits unsigned access to NOAA's public bucket. The live listing returned HTTP 200 with the AHI-L1b-FLDK prefix. The full-disk cadence is ten minutes. No imagery was downloaded. Credit JMA and NOAA and distinguish transformations from original data. Cloud processing and storage may incur separate costs.

Our December 4 timing pilot found a median 481.90 seconds from the latest band observation end to readiness across 12 three-band bundles (B08/B13/B15), or 787.62 seconds from nominal filename time. This is local pilot evidence only. Do not equate native AHI channels with the generic V2.30 composite fields investigated December 5. The channel mapping remains unresolved.

## Conditions before adoption

Keep any future collector separate from bot delivery and model inputs. Store measurement time, first successful receipt, revisions and failures separately. Track gaps between successful responses. Mark missing and delayed observations unknown. Assess coverage before making a training decision. No evidence here establishes an accuracy improvement.
