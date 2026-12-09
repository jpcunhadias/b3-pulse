"""Check what training depends on, without training anything.

    python -m b3_pulse.smoke                 # device, feature store, MLflow
    python -m b3_pulse.smoke --require-gpu   # fail if there is no working GPU
    python -m b3_pulse.smoke --device-only   # the device alone, no services

Meant for a machine the project has just been deployed to: it proves the
GPU runs an LSTM step, that the feature store can be read, and that a run
and an artifact make the round trip through MLflow (model files travel
the same road).
"""

import argparse
import logging
from collections.abc import Sequence

import duckdb
import mlflow

from b3_pulse.config import settings
from b3_pulse.logging_config import configure_logging
from b3_pulse.models.baseline.train import load_dataset
from b3_pulse.models.device import describe_device

logger = logging.getLogger(__name__)

EXPERIMENT = "b3-pulse-smoke"


def check_feature_store(ticker: str) -> dict[str, str | int]:
    try:
        df = load_dataset(ticker)
    except duckdb.CatalogException as exc:
        raise RuntimeError(
            "the feature store is empty: run the pipeline first (`b3-pulse`)"
        ) from exc
    if df.empty:
        raise RuntimeError(f"the feature store has no rows for {ticker!r}")
    return {
        "n_rows": len(df),
        "data_start": str(df["trade_date"].min().date()),
        "data_end": str(df["trade_date"].max().date()),
    }


def check_mlflow(params: dict[str, str | int]) -> str:
    """Log a run tagged `smoke` with one small artifact and read it back."""
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="smoke") as run:
        mlflow.set_tag("smoke", "true")
        mlflow.log_params(params)
        mlflow.log_dict({"ok": True}, "smoke.json")
        echoed = mlflow.artifacts.load_dict(f"{run.info.artifact_uri}/smoke.json")
    if echoed != {"ok": True}:
        raise RuntimeError("the artifact read back from MLflow is not the one written")
    return run.info.run_id


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the device, the feature store and MLflow.")
    parser.add_argument("--ticker", default=settings.ticker)
    parser.add_argument("--require-gpu", action="store_true", help="fail without a working GPU")
    parser.add_argument("--device-only", action="store_true", help="skip the services")
    args = parser.parse_args(argv)
    configure_logging()

    device = describe_device(args.require_gpu)
    logger.info("Device: %s", device)
    if args.device_only:
        return 0

    data = check_feature_store(args.ticker)
    logger.info("Feature store: %s", data)

    run_id = check_mlflow({"ticker": args.ticker, **data, **device})
    logger.info("MLflow: run %s logged and its artifact read back", run_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
