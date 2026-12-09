# b3-pulse

A local-first B3 (Bovespa) market-data platform: batch ingestion into a
medallion lakehouse, a feature store, a baseline ML model (an LSTM
forecaster is planned for Part 3) — served through a FastAPI service and a
Streamlit dashboard. Runs entirely offline against MinIO (S3-compatible)
and DuckDB, no cloud account required.

Design rationale and the part-by-part build log live in
[`docs/architecture.md`](docs/architecture.md). Course-issued source
material this project was originally scoped from is kept locally, outside
version control — not published in this repo.

## Status

| Part | Scope | Status |
|---|---|---|
| 1 | Ingestion + lakehouse (bronze/silver) | Done |
| 2 | Feature store + baseline model + API + dashboard | Done |
| 3 | LSTM forecaster + MLOps | In progress: LSTM, promotion rule and retrain job written and running on the home server; the LSTM does not beat the naive forecast beyond the noise, so the promotion rule does not serve it (see the build log) |

## Architecture

```
yfinance ──▶ bronze (MinIO, raw parquet, daily partition)
              │  transform/refine.py  (DuckDB SQL: aggregate, rename, date-calc)
              ▼
            silver (MinIO, refined parquet, partitioned by ticker+date)
              │  features/build.py  (DuckDB window functions)
              ▼
            features (MinIO, gold layer: returns, moving averages, volatility, label)
              │
              ├─▶ models/baseline/train.py ──▶ MLflow (tracking + registry, sqlite)
              │
     warehouse.duckdb  (local catalog: refined_quotes / features views)
              │
              ▼
       api/app.py (FastAPI)  ──▶  dashboard/app.py (Streamlit)
```

## Project layout

```
src/b3_pulse/
  config.py     Settings (ticker, object store, MLflow) via pydantic-settings + .env
  lake.py       Shared DuckDB connection wired to the S3-compatible store; path helpers
  smoke.py      Checks the device, the feature store and MLflow without training
  retrain.py    Job: refresh the lake, train the LSTM, promote it if it earns it
  ingestion/    fetch.py        -- yfinance -> bronze parquet
  transform/    refine.py       -- bronze -> silver (DuckDB SQL)
                catalog.py      -- registers views in the local warehouse
  features/     build.py        -- silver -> gold feature store
  models/
    baseline/   train.py        -- GradientBoostingRegressor, MLflow-tracked
    lstm/       model.py        -- return-predicting LSTM and the wrapper MLflow serves
                train.py        -- training, backtest, comparison with persistence, registration
    registry.py                 -- serving contract and the rule for promoting a model
    device.py                   -- picks cuda / mps / cpu after proving it works
  api/          app.py, service.py, schemas.py -- FastAPI service
                model_store.py  -- loads the champion in the background and follows the alias
  dashboard/    app.py          -- Streamlit UI, consumes the API over HTTP
infra/          docker-compose.yml -- local MinIO + bucket bootstrap
Dockerfile, compose.server.yaml, deploy/ -- the home-server deploy and its weekly retrain (docs/deploy.md)
tests/          SQL-logic and API unit tests (no live infra required)
```

## Setup

```bash
cp .env.example .env                        # defaults to ticker PETR4.SA
docker compose -f infra/docker-compose.yml up -d
```

MinIO console: http://localhost:9001 (`b3pulse` / `b3pulse123`).

## Running the pipeline

```bash
uv run b3-pulse                              # ingest -> refine -> build features -> register warehouse views
uv run python -m b3_pulse.models.baseline.train
uv run python -m b3_pulse.retrain            # LSTM: refresh, train, register, promote only if it earns it
```

## Running the service

```bash
uv run b3-pulse-api                                     # http://localhost:8000
uv run streamlit run src/b3_pulse/dashboard/app.py      # http://localhost:8501
```

### API endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Liveness check, plus the model version being served |
| POST | `/ingest` | Runs ingest → refine → build-features for a ticker |
| GET | `/quotes` | Recent refined quotes (for charting) |
| GET | `/predict` | Next-day close prediction from the current champion model |
| GET | `/model/metrics` | MAE / RMSE / MAPE of the training run behind the served model |

The API loads the `champion` version of the registered model in the
background and reloads it when the alias moves; `/predict` answers 503
until a model is loaded.

## Running on the home server

Part 3 trains on a GPU and serves from a private home server, reachable
over a VPN only. The image, the compose file and the commands are in
[`docs/deploy.md`](docs/deploy.md). Deployed on 2026-12-09.

## Inspecting data and model runs

```bash
uv run python -c "
from b3_pulse.transform.catalog import open_warehouse
print(open_warehouse().sql('select * from warehouse.features order by trade_date').df())
"

uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Development

```bash
uv run pytest
uv run ruff check .
uv run mypy src
```
