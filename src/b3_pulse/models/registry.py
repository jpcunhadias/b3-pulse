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

Promotion. `champion` is what the API serves, and a scheduled retrain runs
with nobody watching, so the newest model is not promoted for being the
newest, nor for a lucky draw. It has to beat persistence (tomorrow's close
= today's) and the current champion on the candidate's own test days, and
"beat" means the whole 95% interval of the day-by-day difference lies on
the winning side. A point win inside the noise is not a win: the first
server run would have been promoted for 0.002 BRL.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from mlflow.exceptions import MlflowException

from b3_pulse.config import settings
from b3_pulse.models.baseline.train import FEATURE_COLUMNS, TARGET_COLUMN
from b3_pulse.models.stats import block_bootstrap_mean

logger = logging.getLogger(__name__)

CHAMPION_ALIAS = "champion"
# What MLflow answers when the alias (or the whole registered model) is missing.
_NO_SUCH_ALIAS = {"INVALID_PARAMETER_VALUE", "RESOURCE_DOES_NOT_EXIST"}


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


def window_errors(
    model: Any,
    df: pd.DataFrame,
    n_test: int,
    lookback: int,
    feature_columns: Sequence[str],
    target_column: str = TARGET_COLUMN,
) -> np.ndarray:
    """Absolute errors on the last `n_test` rows of `df`, predicting the way the API does.

    `df` is one ticker, oldest first, with no gaps in the features or the
    target. Each test day is predicted from the `lookback` rows ending on
    it, so a model is scored through the same door it is served through.
    Test days without `lookback` rows behind them are left out.
    """
    columns = list(feature_columns)
    errors = []
    for end in range(max(len(df) - n_test, lookback - 1), len(df)):
        window = df.iloc[end + 1 - lookback : end + 1][columns]
        errors.append(abs(predict_next(model, window) - float(df[target_column].iloc[end])))
    if not errors:
        raise ValueError(f"no test day has {lookback} rows of history behind it")
    return np.asarray(errors, dtype=np.float64)


def window_mae(
    model: Any,
    df: pd.DataFrame,
    n_test: int,
    lookback: int,
    feature_columns: Sequence[str],
    target_column: str = TARGET_COLUMN,
) -> float:
    """MAE on the last `n_test` rows of `df`, predicting the way the API does."""
    return float(window_errors(model, df, n_test, lookback, feature_columns, target_column).mean())


def persistence_errors(df: pd.DataFrame, n_test: int) -> np.ndarray:
    """Absolute errors of "tomorrow's close = today's" on the last `n_test` rows."""
    rows = df.iloc[-n_test:]
    errors: np.ndarray = (rows[TARGET_COLUMN] - rows["closing_price"]).abs().to_numpy()
    return errors


def _gap(errors: np.ndarray, reference: np.ndarray) -> tuple[float, float, float]:
    """Mean and 95% interval of `errors - reference`, day by day, on the days both cover."""
    days = min(len(errors), len(reference))
    difference = errors[-days:] - reference[-days:]
    low, high = block_bootstrap_mean(difference)
    return float(difference.mean()), low, high


def should_promote(
    candidate: np.ndarray, persistence: np.ndarray, champion: np.ndarray | None = None
) -> tuple[bool, str]:
    """Decide from each predictor's daily absolute errors, most recent days last.

    The arrays end on the same day. Returns the decision and the reason.
    """
    if not np.isfinite(candidate).all():
        return False, "the candidate's errors are not all finite numbers"

    for name, reference in (("persistence", persistence), ("the champion", champion)):
        if reference is None:
            continue
        mean, low, high = _gap(candidate, reference)
        measured = f"{mean:+.3f} BRL a day, 95% interval {low:+.3f} to {high:+.3f}"
        if high >= 0:
            return False, f"does not beat {name} beyond the noise ({measured})"
        if reference is persistence:
            won = f"beats persistence ({measured})"
        else:
            won += f" and the champion ({measured})"
    return True, won


def promote_if_better(
    model_name: str, candidate_version: str, dataset: pd.DataFrame, n_test: int
) -> tuple[bool, str]:
    """Move `champion` to the candidate if it earns it; record why either way.

    `dataset` and `n_test` are the candidate's own: the candidate, the
    current champion and persistence are all scored on those same last
    `n_test` rows, each through the API's door. That is fair as long as no
    model has been fitted on those days.
    """
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    client = mlflow.MlflowClient()

    def errors_of(version: str) -> np.ndarray:
        model = mlflow.pyfunc.load_model(f"models:/{model_name}/{version}")
        spec = serving_spec(model)
        return window_errors(model, dataset, n_test, spec.lookback, spec.feature_columns)

    try:
        champion = client.get_model_version_by_alias(model_name, CHAMPION_ALIAS)
    except MlflowException as exc:
        # Only "there is no such alias" means "no champion yet". A registry
        # that can't be reached must stop the promotion, not wave it through.
        if exc.error_code not in _NO_SUCH_ALIAS:
            raise
        champion = None

    promote, reason = should_promote(
        errors_of(candidate_version),
        persistence_errors(dataset, n_test),
        errors_of(champion.version) if champion is not None else None,
    )
    client.set_model_version_tag(model_name, candidate_version, "promotion", reason)
    if promote:
        client.set_registered_model_alias(model_name, CHAMPION_ALIAS, candidate_version)
    logger.info(
        "%s v%s %s: %s",
        model_name,
        candidate_version,
        "promoted to champion" if promote else "not promoted",
        reason,
    )
    return promote, reason
