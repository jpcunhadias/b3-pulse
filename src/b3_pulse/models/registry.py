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
newest. It has to beat persistence (tomorrow's close = today's) and the
current champion, both scored on the candidate's own test days.
"""

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import mlflow
import pandas as pd
from mlflow.exceptions import MlflowException

from b3_pulse.config import settings
from b3_pulse.models.baseline.train import FEATURE_COLUMNS, TARGET_COLUMN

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


def window_mae(
    model: Any,
    df: pd.DataFrame,
    n_test: int,
    lookback: int,
    feature_columns: Sequence[str],
    target_column: str = TARGET_COLUMN,
) -> float:
    """MAE on the last `n_test` rows of `df`, predicting the way the API does.

    `df` is one ticker, oldest first, with no gaps in the features or the
    target. Each test day is predicted from the `lookback` rows ending on
    it, so a model is scored through the same door it is served through.
    """
    columns = list(feature_columns)
    errors = []
    for end in range(max(len(df) - n_test, lookback - 1), len(df)):
        window = df.iloc[end + 1 - lookback : end + 1][columns]
        errors.append(abs(predict_next(model, window) - float(df[target_column].iloc[end])))
    if not errors:
        raise ValueError(f"no test day has {lookback} rows of history behind it")
    return sum(errors) / len(errors)


def should_promote(
    candidate_mae: float, persistence_mae: float, champion_mae: float | None
) -> tuple[bool, str]:
    """Decide, from MAEs measured on the same days. Returns the reason too."""
    if not math.isfinite(candidate_mae):
        return False, "candidate MAE is not a finite number"
    if candidate_mae >= persistence_mae:
        return False, (
            f"does not beat persistence ({candidate_mae:.3f} vs {persistence_mae:.3f} BRL)"
        )
    if champion_mae is None:
        return True, f"beats persistence ({candidate_mae:.3f} vs {persistence_mae:.3f} BRL)"
    if candidate_mae >= champion_mae:
        return False, (
            f"does not beat the champion on the same days "
            f"({candidate_mae:.3f} vs {champion_mae:.3f} BRL)"
        )
    return True, (
        f"beats persistence ({persistence_mae:.3f}) and the champion "
        f"({champion_mae:.3f}) with {candidate_mae:.3f} BRL"
    )


def promote_if_better(
    model_name: str,
    candidate_version: str,
    candidate_mae: float,
    persistence_mae: float,
    dataset: pd.DataFrame,
    n_test: int,
) -> tuple[bool, str]:
    """Move `champion` to the candidate if it earns it; record why either way.

    `dataset` and `n_test` are the candidate's own: the current champion is
    scored on those same last `n_test` rows. That is fair as long as no
    model has been fitted on its test days.
    """
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    client = mlflow.MlflowClient()

    champion_mae: float | None = None
    try:
        champion = client.get_model_version_by_alias(model_name, CHAMPION_ALIAS)
    except MlflowException as exc:
        # Only "there is no such alias" means "no champion yet". A registry
        # that can't be reached must stop the promotion, not wave it through.
        if exc.error_code not in _NO_SUCH_ALIAS:
            raise
        champion = None
    if champion is not None:
        model = mlflow.pyfunc.load_model(f"models:/{model_name}/{champion.version}")
        spec = serving_spec(model)
        champion_mae = window_mae(model, dataset, n_test, spec.lookback, spec.feature_columns)

    promote, reason = should_promote(candidate_mae, persistence_mae, champion_mae)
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
