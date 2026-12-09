import mlflow
import numpy as np
import pandas as pd
import pytest

from b3_pulse.models.baseline.train import FEATURE_COLUMNS, RETURN_COLUMN, TARGET_COLUMN
from b3_pulse.models.lstm import train as lstm
from b3_pulse.models.lstm.model import INPUT_NAMES, Config, LSTMForecaster, stationary_inputs
from b3_pulse.models.registry import predict_next, serving_spec, window_mae

# Small and quick: these tests check the plumbing, not the forecast.
CONFIG = Config(lookback=5, hidden_size=4, batch_size=16, max_epochs=3, patience=2)


def make_dataset(n: int = 160, start_price: float = 10.0) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    close = start_price * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    series = pd.Series(close)
    df = pd.DataFrame(
        {
            "trade_date": pd.date_range("2024-01-01", periods=n, freq="B"),
            "closing_price": close,
            "trade_volume": rng.integers(1000, 5000, n).astype(float),
            "daily_return": series.pct_change(),
            "ma_5": series.rolling(5, min_periods=1).mean(),
            "ma_10": series.rolling(10, min_periods=1).mean(),
            "volatility_5": series.rolling(5, min_periods=2).std(),
        }
    )
    df[TARGET_COLUMN] = df["closing_price"].shift(-1)
    df[RETURN_COLUMN] = df[TARGET_COLUMN] / df["closing_price"] - 1
    return df.dropna(subset=[*FEATURE_COLUMNS, TARGET_COLUMN]).reset_index(drop=True)


class AsServed:
    """Calls the forecaster the way a model loaded from the registry is called."""

    def __init__(self, forecaster: LSTMForecaster) -> None:
        self.forecaster = forecaster

    def predict(self, window: pd.DataFrame) -> np.ndarray:
        return self.forecaster.predict(None, window)


@pytest.fixture(scope="module")
def dataset() -> pd.DataFrame:
    return make_dataset()


@pytest.fixture(scope="module")
def fitted(dataset: pd.DataFrame) -> lstm.Fitted:
    return lstm.fit(dataset.iloc[:120], CONFIG, seed=0)


def test_inputs_do_not_depend_on_the_price_level(dataset):
    doubled = dataset.assign(**{c: dataset[c] * 2 for c in ("closing_price", "ma_5", "ma_10")})
    doubled["volatility_5"] = dataset["volatility_5"] * 2

    assert stationary_inputs(dataset).shape == (len(dataset), len(INPUT_NAMES))
    assert np.allclose(stationary_inputs(doubled), stationary_inputs(dataset))


def test_training_windows_are_the_windows_built_at_serving_time(dataset):
    positions = np.array([10, 57])

    windows = lstm.build_windows(dataset, positions, lookback=5)

    for window, end in zip(windows, positions, strict=True):
        served = stationary_inputs(dataset.iloc[end - 4 : end + 1])
        assert np.allclose(window, served)


def test_a_window_needs_its_full_history(dataset):
    with pytest.raises(ValueError, match="5 rows of history"):
        lstm.build_windows(dataset, np.array([3]), lookback=5)


def test_scaling_never_sees_the_validation_rows(dataset):
    """Of 120 training rows the last 17 windows are validation (rows 103 to 119).

    Changing their labels, and the features of the days only they look at,
    must leave the scaling statistics untouched.
    """
    changed = dataset.iloc[:120].copy()
    changed.loc[103:, [TARGET_COLUMN, RETURN_COLUMN]] *= 3
    changed.loc[104:, ["daily_return", "trade_volume", "volatility_5"]] *= 3

    first = lstm.fit(dataset.iloc[:120], CONFIG, seed=0).forecaster
    second = lstm.fit(changed, CONFIG, seed=0).forecaster

    assert first.scaler == second.scaler


def test_fit_repeats_exactly_for_a_seed(dataset, fitted):
    again = lstm.fit(dataset.iloc[:120], CONFIG, seed=0)
    positions = np.arange(120, len(dataset))

    assert again.validation_loss == fitted.validation_loss
    assert np.array_equal(
        lstm.predict_closes(again.forecaster, dataset, positions),
        lstm.predict_closes(fitted.forecaster, dataset, positions),
    )


def test_the_served_prediction_is_the_evaluated_prediction(dataset, fitted):
    """The API's door (pyfunc predict on one window) and the batch evaluation agree."""
    positions = np.arange(120, len(dataset))

    through_the_api_door = window_mae(
        AsServed(fitted.forecaster), dataset, len(positions), CONFIG.lookback, FEATURE_COLUMNS
    )

    assert through_the_api_door == pytest.approx(
        lstm.evaluate(fitted.forecaster, dataset, positions)["mae"]
    )


def test_predict_refuses_a_window_of_the_wrong_length(dataset, fitted):
    with pytest.raises(ValueError, match="expected 5 rows"):
        fitted.forecaster.predict(None, dataset.iloc[:3])


def test_predictions_scale_with_the_price_level(dataset, fitted):
    """Ten times the prices gives ten times the prediction: no level is baked in."""
    window = dataset.iloc[100:105]
    scaled = window.assign(
        **{c: window[c] * 10 for c in ("closing_price", "ma_5", "ma_10", "volatility_5")}
    )

    assert fitted.forecaster.predict(None, scaled)[0] == pytest.approx(
        fitted.forecaster.predict(None, window)[0] * 10
    )


def test_evaluate_scores_persistence_on_the_same_rows(dataset, fitted):
    positions = np.arange(120, len(dataset))

    metrics = lstm.evaluate(fitted.forecaster, dataset, positions)

    rows = dataset.iloc[positions]
    assert metrics["persistence_mae"] == pytest.approx(
        (rows[TARGET_COLUMN] - rows["closing_price"]).abs().mean()
    )
    assert metrics["mae_minus_persistence"] == pytest.approx(
        metrics["mae"] - metrics["persistence_mae"]
    )
    assert metrics["mae_minus_persistence_low"] <= metrics["mae_minus_persistence"]
    assert metrics["mae_minus_persistence"] <= metrics["mae_minus_persistence_high"]


def test_block_bootstrap_brackets_the_mean_and_repeats():
    values = np.random.default_rng(1).normal(0.5, 1.0, 300)

    low, high = lstm.block_bootstrap_mean(values)

    assert low < values.mean() < high
    assert (low, high) == lstm.block_bootstrap_mean(values)


def test_backtest_reports_every_fold(dataset):
    metrics = lstm.backtest(dataset, CONFIG)

    assert {f"backtest_{n}_mae" for n in (1, 2, 3)} <= metrics.keys()
    assert 0 <= metrics["backtest_folds_beating_persistence"] <= 3


def test_run_registers_a_model_the_api_can_serve(dataset, tmp_path, monkeypatch):
    """Train, log and register against a throwaway MLflow, then load it back."""
    previous = mlflow.get_tracking_uri()
    monkeypatch.setattr(lstm.settings, "mlflow_tracking_uri", f"sqlite:///{tmp_path}/mlflow.db")
    monkeypatch.setattr(lstm, "load_dataset", lambda ticker: dataset)
    monkeypatch.setattr(lstm, "SEEDS", (0, 1))
    monkeypatch.chdir(tmp_path)  # a local store writes its artifacts under the cwd
    try:
        result = lstm.run("TEST3.SA", config=CONFIG)
        model = mlflow.pyfunc.load_model(f"models:/{lstm.MODEL_NAME}/{result.model_version}")
        logged = mlflow.MlflowClient().get_run(result.run_id).data
    finally:
        mlflow.set_tracking_uri(previous)

    spec = serving_spec(model)
    assert (spec.lookback, spec.ticker) == (CONFIG.lookback, "TEST3.SA")
    assert spec.feature_columns == FEATURE_COLUMNS
    prediction = predict_next(model, dataset.iloc[-CONFIG.lookback :][spec.feature_columns])
    assert prediction == pytest.approx(dataset["closing_price"].iloc[-1], rel=0.2)
    assert {"mae", "rmse", "mape", "persistence_mae", "mae_seed_std"} <= logged.metrics.keys()
    assert logged.params["test_start"] > logged.params["train_end"]
    assert result.n_test == len(dataset) - int(len(dataset) * 0.8)
    assert logged.metrics["mae"] == pytest.approx(result.mae)
