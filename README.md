# Flight Delay Risk Predictor

Predicts, **before departure**, the probability that a flight arrives more than
15 minutes late, plus the expected arrival delay in minutes — from
schedule-known inputs only (airline, origin, destination, date, scheduled
departure/arrival times, distance, scheduled duration).

Built by **Vivek Ghodekar** as an aviation-data portfolio project for Air India
Data Analyst / AI-ML / Technology Intern roles. The same pipeline retrains
directly on Indian operations data (DGCA / airline AODB extracts) when
available; the feature contract and evaluation design carry over unchanged.

**Live demo:** https://flight-delay-predictor.vercel.app *(pending deploy)*
**Code:** https://github.com/vivekghodekar001/flight-delay-predictor *(pending publish)*

## Results (held-out month, never seen in training)

| Task | Model | Baseline |
|---|---|---|
| Delayed >15 min — ROC-AUC | **0.693** | 0.500 (always train rate) |
| Delayed >15 min — Brier score | **0.188** | 0.205 |
| Delayed >15 min — accuracy @0.5 | 0.719 | 0.717 (always "on time") |
| Arrival delay minutes — MAE | 30.1 min | **29.8 min** (train median) |
| Arrival delay minutes — RMSE | **66.2 min** | 69.8 min |

The probability model is the useful output: it ranks and calibrates risk well
above baseline. The minutes regression only beats the median baseline on RMSE,
not MAE — reported honestly rather than hidden. June 2025 base rate of
>15 min arrival delay was 28.3%.

## Dataset card

- **Source:** U.S. Bureau of Transportation Statistics (BTS), Reporting
  Carrier On-Time Performance, via TranStats PREZIP monthly archives.
- **Exact files:**
  - Train: https://transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2025_5.zip
  - Test: https://transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2025_6.zip
- **Licence:** U.S. Government open data (public domain). No Kaggle login or
  scraping involved; files download directly from the official portal.
- **Rows:** 605,648 raw (May 2025) + 611,575 raw (June 2025);
  597,574 train / 599,472 test after excluding cancelled and diverted flights
  and rows missing arrival delay or schedule fields.
- **Period:** 2025-05-01 to 2025-06-30. **Split:** temporal — train on May,
  evaluate on June, so no future information leaks into training.
- **Target:** `ArrDel15` (arrival delay >15 min) and `ArrDelay` (minutes).
- **Limits:** U.S. domestic network, two months, no weather, aircraft-rotation
  or live-operations features. Absolute probabilities will not transfer to
  Indian routes without retraining; the method does.

## Feature timing (leakage control)

Prediction point is booking/schedule time. Used: airline, origin, destination,
month, day of week, weekend flag, scheduled departure/arrival times (cyclical
encoding), distance, scheduled duration, and historical >15-min delay rates
for airline / origin / destination / route / departure hour computed **from
the training month only**.

Deliberately excluded as unknown before departure: actual departure delay,
taxi-out/in, wheels-off/on, airborne time, and all delay-cause columns
(carrier/weather/NAS/security/late-aircraft). A test asserts none of these
appear in the feature set.

## Architecture

```
BTS PREZIP zips ──> train.py ──> model.json ──┬─> index.html (browser demo, same math)
 (May+Jun 2025)     (sklearn)    metrics.json └─> predict.py (CLI, stdlib only)
```

- `train.py` — loads both months, builds features, fits logistic regression
  (delay probability) and ridge regression (delay minutes, target clipped to
  [-30, 180] while fitting so rare multi-hour outliers do not dominate;
  evaluation uses raw delays), exports coefficients + lookup tables to
  `model.json` (184 KB) and held-out metrics to `metrics.json`.
- `predict.py` — standard-library inference from `model.json`; identical
  arithmetic to the browser demo, so web and CLI predictions match exactly.
- `index.html` — static demo; every output is computed live from the entered
  flight (no pre-baked results). Route distance/duration auto-fill from
  training-data medians and stay editable.
- `test_predict.py` — 6 unit tests: probability range, evening-vs-morning
  risk ordering on the same route, changed inputs change output, unknown
  airport fallback, no-leakage feature assertion, metrics sanity.

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
# download the two BTS zips into data/ (URLs above), then:
.venv/bin/python train.py
.venv/bin/python -m unittest -v
.venv/bin/python predict.py --airline NK --origin ORD --dest MCO \
  --date 2025-06-20 --dep 19:45 --arr 23:30 --distance 1005 --duration 165
python3 -m http.server 8000   # then open http://localhost:8000
```

Example output (evening Spirit ORD→MCO): 39.3% delay risk, expected +20.7 min.
Morning American JFK→LAX the same week: 9.4% risk, expected −12.9 min (early).

## Next steps for an Air India version

1. Retrain on Indian domestic operations data with the same feature contract.
2. Add weather (IMD/METAR), airport congestion banks, and aircraft-rotation
   (inbound delay) features for a day-of-operations model.
3. Calibrate probabilities per route and monitor drift monthly
   (PSI/KS, as in the author's DriftWatch ML project).
