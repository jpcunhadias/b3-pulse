"""Business logic behind the API routes -- kept separate from FastAPI wiring
so it stays testable/importable without spinning up an HTTP server.
"""

import mlflow
import pandas as pd

from b3_pulse.api.model_store import ServedModel, store
from b3_pulse.config import settings
from b3_pulse.features.build import build_features
from b3_pulse.ingestion.fetch import run as ingest_run
from b3_pulse.models.registry import predict_next
from b3_pulse.transform.catalog import open_warehouse, register_features, register_refined_quotes
from b3_pulse.transform.refine import refine


class ModelNotReady(RuntimeError):
    """No model is loaded yet (the registry is unreachable, or has no champion)."""


def run_ingestion_pipeline(
    ticker: str | None, start_date: str | None, end_date: str | None
) -> dict:
    ticker = ticker or settings.ticker
    paths = ingest_run(ticker=ticker, start_date=start_date, end_date=end_date)
    refine(ticker)
    register_refined_quotes()
    build_features(ticker)
    register_features()

    con = open_warehouse()
    count_row = con.sql(
        f"select count(*) from warehouse.features where ticker = '{ticker}'"
    ).fetchone()
    con.close()
    feature_rows = count_row[0] if count_row else 0
    return {"ticker": ticker, "bronze_partitions": len(paths), "feature_rows": feature_rows}


def get_recent_quotes(ticker: str, limit: int = 90) -> pd.DataFrame:
    con = open_warehouse()
    df = con.sql(f"""
        select trade_date, closing_price, trade_volume
        from warehouse.refined_quotes
        where ticker = '{ticker}'
        order by trade_date desc
        limit {limit}
    """).df()
    con.close()
    return df.sort_values("trade_date").reset_index(drop=True)


def _latest_feature_rows(ticker: str, rows: int) -> pd.DataFrame:
    """The last `rows` trading days of features, oldest first."""
    con = open_warehouse()
    df = con.sql(f"""
        select * from warehouse.features
        where ticker = '{ticker}'
        order by trade_date desc
        limit {int(rows)}
    """).df()
    con.close()
    if df.empty:
        raise ValueError(f"no features found for {ticker!r} -- run /ingest first")
    return df.sort_values("trade_date").reset_index(drop=True)


def _served_model_for(ticker: str) -> ServedModel:
    served = store.current()
    if served is None:
        reason = store.status()["error"] or "still loading"
        raise ModelNotReady(f"no model loaded yet for {store.name}@{store.alias}: {reason}")
    if served.spec.ticker and served.spec.ticker != ticker:
        raise ValueError(
            f"the served model ({served.uri}) was trained on {served.spec.ticker!r}, not {ticker!r}"
        )
    return served


def predict_next_close(ticker: str) -> dict:
    served = _served_model_for(ticker)
    window = _latest_feature_rows(ticker, served.spec.lookback)
    if len(window) < served.spec.lookback:
        raise ValueError(
            f"{served.uri} needs {served.spec.lookback} trading days of features, "
            f"{ticker!r} has {len(window)}"
        )

    prediction = predict_next(served.model, window[served.spec.feature_columns])
    latest = window.iloc[-1]
    return {
        "ticker": ticker,
        "as_of_date": str(latest["trade_date"]),
        "last_close": float(latest["closing_price"]),
        "predicted_next_close": prediction,
        "model_version": served.uri,
    }


def get_served_metrics(ticker: str) -> dict:
    """Test metrics of the run behind the model being served, not of the newest run."""
    served = _served_model_for(ticker)
    if served.run_id is None:
        raise ValueError(f"{served.uri} has no training run attached")

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    metrics = mlflow.MlflowClient().get_run(served.run_id).data.metrics
    missing = {"mae", "rmse", "mape"} - metrics.keys()
    if missing:
        raise ValueError(f"run {served.run_id} did not log {sorted(missing)}")
    return {
        "run_id": served.run_id,
        "mae": metrics["mae"],
        "rmse": metrics["rmse"],
        "mape": metrics["mape"],
    }
