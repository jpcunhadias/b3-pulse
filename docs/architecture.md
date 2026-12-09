# Architecture & rebuild plan

## Origin

Three separate postgrad (Pós Tech / FIAP MLET) capstone briefs, done as
sequential term projects, all against B3/Bovespa-style stock data:

- **Fase 2** — batch pipeline: scrape B3, land raw Parquet in S3, S3-event
  triggers a Lambda that starts a *visual-mode* Glue ETL job (required
  transforms: numeric aggregation, renaming two columns, a date calculation),
  refined output partitioned by date+ticker, auto-cataloged in Glue Catalog,
  queryable in Athena.
- **Fase 3** — an API ingesting data into a DB/DW/Data Lake (explicitly
  allowed to reuse Fase 2's source), a trained ML model, GitHub + docs, a
  storytelling video, served via a simple app/dashboard.
- **Fase 4** — an LSTM forecasting a chosen stock's closing price, full
  pipeline from `yfinance` data through training/evaluation (MAE/RMSE/MAPE)
  to a Dockerized FastAPI/Flask `/predict` endpoint with basic production
  monitoring.

Original brief PDFs are kept locally outside this repo (they're
course-issued material from a currently-running program, not published
here or anywhere in git history) — ask if you need the source documents.

## Why rebuild as one project instead of three

The three briefs are stages of one maturity ladder — batch ingestion →
served ML → deep learning with MLOps — on the same domain, and Fase 3
explicitly permits reusing Fase 2's data source. Treating them as one
pipeline (rather than three unrelated repos) makes both the engineering and
the resulting case-study narrative stronger.

## Decisions made

- **Scope**: single ticker to start (`PETR4.SA` by default, swappable via
  `.env`), not a basket — a fully working single-ticker pipeline is a
  stronger, more finishable story than five shallow ones. Scaling to a
  small Ibovespa basket is a plausible future chapter once the core works.
- **Infra**: local-first. MinIO stands in for S3, DuckDB stands in for
  Glue/Athena — same architectural shape (bronze/silver lakehouse, SQL
  transforms, a queryable catalog) as the original AWS design, zero cloud
  cost, fully runnable offline.
- **Transforms as code**: DuckDB SQL replaces Glue's visual/no-code job —
  same three required transformation types (aggregate, rename, date-calc),
  but reviewable in a diff and unit-testable.
- **Build in parts, not one massive commit**: each part below should land
  as its own reviewable slice.

## Parts

### Part 1 — Ingestion + lakehouse (done)

`src/b3_pulse/ingestion/`, `src/b3_pulse/transform/`, `src/b3_pulse/lake.py`.

- `ingestion/fetch.py`: pulls daily OHLCV via `yfinance`, writes one Parquet
  file per trading day to `s3://bronze/<ticker>/dt=<date>/data.parquet`.
- `transform/refine.py`: DuckDB SQL bronze → silver. Implements the three
  required transform types from Fase 2's brief:
  - **A** (aggregation): `sum(volume)`, `max(high)`, `min(low)` grouped by
    ticker + trading day.
  - **B** (rename): `close` → `closing_price`, `volume` → `trade_volume`.
  - **C** (date calc): `days_since_last_session`, a lag-based gap in
    trading days (surfaces weekends/holidays; useful as a model feature
    later).

  Since 2026-12-09 silver also carries `adjusted_close` (the close with
  later dividends and splits taken out), and ingestion leaves out a
  session that is still trading.
  - Output: `s3://silver/`, partitioned by `(ticker, dt)`.
- `transform/catalog.py`: registers the silver Parquet as a view
  (`warehouse.refined_quotes`) in a persisted DuckDB file
  (`data/processed/warehouse.duckdb`) — the local analog of
  Glue Catalog + Athena. **Must be opened via `open_warehouse()`**, not a
  bare `duckdb.connect(path)` — DuckDB's S3 credentials are session-scoped
  and aren't stored in the `.duckdb` file itself.
- `infra/docker-compose.yml`: MinIO + an `mc` init container that creates
  the `bronze`/`silver` buckets on first boot.

Not built in Part 1 (deliberately out of scope): the optional streaming
Bitcoin pipeline from the original Fase 2 brief. Worth a "bonus" section in
the writeup, not core path.

### Part 2 — Feature store + served baseline model (done)

`src/b3_pulse/features/`, `src/b3_pulse/models/baseline/`, `src/b3_pulse/api/`,
`src/b3_pulse/dashboard/`.

- **2a (done)** — `features/build.py`: DuckDB window functions turn
  `refined_quotes` into a gold-layer feature table: `daily_return`, `ma_5`,
  `ma_10`, `volatility_5`, and `target_next_close` (the one deliberately
  forward-looking column — the supervised label). Written to
  `s3://features/`, registered as `warehouse.features`. Since 2026-12-09
  the returns, averages and volatility come from `adjusted_close`, so a
  payout is not read as a loss, and `target_next_return` is the payout-free
  label that return models train on.
- **2b (done)** — `models/baseline/train.py`: `GradientBoostingRegressor`
  predicting `target_next_close` from the feature set, with a strictly
  chronological train/test split (never shuffle time series — the LSTM
  in Part 3 must use the same discipline). Evaluated with MAE/RMSE/MAPE
  (Fase 4's required metrics). It is **not** a strong baseline: on the
  champion's 234-day test split (2025-09-26 → 2026-09-03) its MAE is
  1.677 BRL against 0.537 for persistence (tomorrow's close = today's) and
  0.847 for a 5-day moving average, so it loses to the naive forecasts.
  Training now logs both naive MAEs next to the model's. Runs are
  tracked and registered (`b3-pulse-baseline`) via MLflow with a local
  SQLite backend (`mlflow.db` — MLflow's plain file store is deprecated as
  of 3.x). Run it with `uv run python -m b3_pulse.models.baseline.train`,
  inspect runs with `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`.
  Each training run is registered under the `b3-pulse-baseline` model name
  and tagged with a `champion` alias (MLflow's modern replacement for the
  deprecated stage-based registry) pointing at the newest version — the API
  always loads `models:/b3-pulse-baseline@champion` rather than a hardcoded
  version number.
- **2c (done)** — `api/app.py` (+ `service.py`, `schemas.py`): FastAPI
  service fulfilling Fase 3's "API that collects data" and Fase 4's
  "RESTful API serving the model" requirements at once.
  - `POST /ingest` — runs the full ingest → refine → build-features
    pipeline for a ticker.
  - `GET /quotes` — recent refined quotes, for charting.
  - `GET /predict` — loads the champion model and predicts next-day close
    from the latest feature row.
  - `GET /model/metrics` — the latest training run's MAE/RMSE/MAPE.
  - Run with `uv run b3-pulse-api` (serves on `:8000`).
- **2d (done)** — `dashboard/app.py`: Streamlit dashboard that is the
  "productive surface" Fase 3's brief requires — a closing-price chart, the
  live next-day prediction with delta vs. last close, and the baseline's
  metrics on the held-out last 20% of days (a single chronological
  holdout, not a rolling backtest). Deliberately talks to the FastAPI service over HTTP
  rather than importing pipeline internals, so it's a real client of the
  API, not a shortcut around it. Run with
  `uv run streamlit run src/b3_pulse/dashboard/app.py` (needs the API
  running separately).

**Known limitation found while verifying 2c/2d live**: the baseline
can't predict above the prices it was trained on. It is trained on
2022-01-04 → 2025-09-25, and because the target is a price *level*,
gradient-boosted trees cap their predictions near the training maximum
(about 42.5 BRL). Once PETR4 traded in the mid-40s, every prediction sat
at that cap — an ~11% under-prediction against a 2026 close near 47. On
the 66 test days above the training maximum, MAE is 4.77 against 0.81 for
persistence. The fix is a modelling one, not more data: predict the
next-day return (or change) and add the last close back, with
persistence as the reference to beat.

### Part 3 — Deep learning + MLOps (in progress)

Started 2026-12-09 with the serving side: the API follows the registry's
`champion` alias in the background, the lake code runs against a
single-bucket store, and the home-server image and compose file exist
([`deploy.md`](deploy.md)). Not deployed yet, and the LSTM is not written.
The list below is the plan as first written; the deploy target became the
home server.

**The LSTM** (`models/lstm/`) applies the baseline's lesson: it is fed
returns and ratios, predicts the next day's return, and the last close is
multiplied back in, so no price level is baked in. It is scored the way
the evaluation review asked for: persistence on the same held-out days
with a block-bootstrap interval on the difference, five seeds, and the
same recipe from three earlier cutoffs. Hyperparameters are fixed and
were not tuned on the test rows.

Result, from the run on the home server's GPU on 2026-12-09 (PETR4.SA,
version 2 of `b3-pulse-lstm` in the server's registry, held-out days
2025-02-25 to 2026-12-07, after the three fixes below):

| Predictor | MAE on the last 444 trading days (BRL) |
|---|---|
| LSTM (served seed; five seeds give 0.532 ± 0.001) | 0.533 |
| Persistence: tomorrow's close = today's close | 0.535 |
| 5-day moving average | 0.883 |
| Gradient-boosting baseline, retrained on the same split | 2.193 |

The LSTM does not beat persistence beyond the noise: the difference is
−0.003 BRL a day with a 95% interval of −0.006 to +0.001, and it beat
persistence in one of the three earlier cutoffs. The seed chosen on
validation loss stopped after its first epoch, which is to say the best
thing it found was to predict roughly "no change". That is the expected
outcome for next-day prices from price history alone. The promotion rule
registered the version, tagged it with that sentence, and left the
`champion` alias alone. The alias was then set by hand, and the version
tagged to say so: the API had been serving the baseline, which is four
times worse than "no change", and an honest "no change" is the better
thing to serve.

Is that the data or the pipeline? Checked on 2026-12-09, before the fixes:

- **The pipeline finds a pattern when there is one.** Fed made-up price
  series where tomorrow's return is a known fraction of today's, it
  recovered most of the possible gain (2.2% of a possible 2.0%, 4.3% of
  4.6%, 10.4% of 13.4%) and reported nothing when the fraction was zero.
- **The test can see an improvement of about 2% in MAE** (the interval's
  half-width on 444 days was 1.7%). Anything smaller is invisible to it.
- **The real returns carry no stable pattern.** The day-to-day correlation
  of returns is −0.08 in the training years and +0.09 in the test window;
  a linear regression on the same inputs also ties with persistence
  (+0.0003 BRL), and the LSTM called the direction right on 50.9% of days,
  where "always up" is right on 53.8%.

Three gaps the first server run exposed, all fixed the same day:

- **The promotion rule could be passed by luck.** It compared point
  values, so the first run (version 1) was promoted for a 0.002 BRL win
  well inside the interval; a run on the Mac a day earlier had lost by the
  same margin. A candidate now has to win on the whole 95% interval of the
  day-by-day difference, against persistence and against the champion.
  Version 1's alias was removed by hand and the version tagged with why.
- **An in-progress trading day was ingested as if it had closed.** That
  run happened during B3's trading hours, so the last training label and
  the API's `as_of_date` used a partial bar. Ingestion now keeps a day
  only once 19:00 has passed in São Paulo.
- **Returns came from unadjusted prices.** On 31 of 2,219 days a dividend
  or interest-on-equity payout made the raw close fall while the adjusted
  price did not (2022-08-12: −12.5% raw, +7.4% adjusted), and the model
  trained on those as crashes. Returns, moving averages and volatility
  now come from the adjusted close; quoted closes are unchanged. The score
  is still taken against the next quoted close, so on the eight ex-payout
  days of the test window the model and persistence miss alike.

What the fixes changed in the result: the gap went from −0.002 (interval
−0.009 to +0.005) to −0.003 (−0.006 to +0.001). Narrower, same verdict.

## Content plan

A 3-part Medium series mirroring the parts above, plus a "revisiting my
postgrad capstones as an ML engineer" LinkedIn hook post tying it together.
