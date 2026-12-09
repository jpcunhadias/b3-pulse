"""The contract between a registered model and the API that serves it.

A model registered for serving is an MLflow pyfunc that:

- takes a DataFrame holding the last `lookback` trading days of one
  ticker, oldest first, with the columns `feature_columns`;
- returns one number: the next trading day's close, in BRL. Any scaling
  or differencing happens inside the model, in both directions;
- says so in the metadata it is logged with:
  `metadata={"lookback": 60, "feature_columns": [...], "ticker": "PETR4.SA"}`.

A model logged without that metadata is read as the baseline's shape: one
row of the baseline's feature columns, any ticker.
"""

from dataclasses import dataclass
from typing import Any

import pandas as pd

from b3_pulse.models.baseline.train import FEATURE_COLUMNS


@dataclass(frozen=True)
class ServingSpec:
    lookback: int
    feature_columns: list[str]
    ticker: str | None


def serving_spec(model: Any) -> ServingSpec:
    """Read the serving contract from a loaded pyfunc model's metadata."""
    meta = getattr(model.metadata, "metadata", None) or {}
    return ServingSpec(
        lookback=int(meta.get("lookback", 1)),
        feature_columns=list(meta.get("feature_columns", FEATURE_COLUMNS)),
        ticker=meta.get("ticker"),
    )


def predict_next(model: Any, window: pd.DataFrame) -> float:
    """One next-day close from one window, whatever container it comes back in."""
    return float(pd.DataFrame(model.predict(window)).to_numpy().ravel()[-1])
