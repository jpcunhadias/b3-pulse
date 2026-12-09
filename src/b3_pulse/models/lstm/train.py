"""Train the LSTM forecaster, score it honestly, and register it.

What "honestly" means here, each point answering a finding of
docs/eval-review-2026-10-20.md:

- The test rows are the most recent 20%, never shuffled, and nothing is
  fitted on them: scaling statistics, early stopping and the choice among
  seeds all use training rows only (the last 15% of them as validation).
- Persistence ("tomorrow = today") is scored on the same rows, with a
  block-bootstrap interval on the difference, so "better" or "worse" comes
  with its uncertainty.
- One split is one draw, so the same recipe is also run from three earlier
  cutoffs (a rolling-origin backtest), and the spread across seeds is
  logged.
- Hyperparameters are fixed in `Config`; none was tuned on the test rows.

`run()` registers a new version of `b3-pulse-lstm` and does not touch the
`champion` alias. Promotion is the caller's decision (`b3_pulse.retrain`).
"""

import logging
from dataclasses import asdict, dataclass

import mlflow
import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view
from torch import nn

from b3_pulse.config import settings
from b3_pulse.logging_config import configure_logging
from b3_pulse.models.baseline.train import (
    FEATURE_COLUMNS,
    RETURN_COLUMN,
    TARGET_COLUMN,
    load_dataset,
    naive_baseline_maes,
    split_params,
)
from b3_pulse.models.device import describe_device
from b3_pulse.models.lstm.model import (
    INPUT_NAMES,
    Config,
    LSTMForecaster,
    ReturnLSTM,
    Scaler,
    stationary_inputs,
)

logger = logging.getLogger(__name__)

MODEL_NAME = "b3-pulse-lstm"
EXPERIMENT = "b3-pulse-lstm"
SEEDS = (0, 1, 2, 3, 4)
# Earlier (train until, test until) cutoffs, as shares of the dataset.
BACKTEST_FOLDS = ((0.5, 0.6), (0.6, 0.7), (0.7, 0.8))
_VOLUME_CHANGE = INPUT_NAMES.index("volume_change")


@dataclass(frozen=True)
class Fitted:
    forecaster: LSTMForecaster
    validation_loss: float
    epochs: int


@dataclass(frozen=True)
class TrainResult:
    run_id: str
    model_version: str
    mae: float  # on the test rows, BRL
    persistence_mae: float  # on the same rows
    n_test: int  # how many rows at the end of the dataset were held out


def build_windows(df: pd.DataFrame, positions: np.ndarray, lookback: int) -> np.ndarray:
    """Raw input windows ending on each of `positions` (row numbers of `df`).

    Shape (len(positions), lookback, inputs). Each window is exactly what
    `LSTMForecaster.predict` builds from the same rows at serving time,
    including the 0 for the first day's volume change.
    """
    if positions.min() < lookback - 1:
        raise ValueError(f"a window needs {lookback} rows of history")
    inputs = stationary_inputs(df)
    all_windows = sliding_window_view(inputs, lookback, axis=0).transpose(0, 2, 1)
    windows = all_windows[positions - (lookback - 1)].copy()
    windows[:, 0, _VOLUME_CHANGE] = 0.0
    return windows


def next_day_returns(df: pd.DataFrame) -> np.ndarray:
    """The training label: tomorrow's return with payouts taken out.

    The score is still taken against tomorrow's quoted close
    (`TARGET_COLUMN`). On the few ex-payout days that close drops by the
    payout, which the model and persistence miss alike.
    """
    return df[RETURN_COLUMN].to_numpy(dtype=np.float64)


def fit(train_df: pd.DataFrame, config: Config, seed: int, device: str = "cpu") -> Fitted:
    """Train on `train_df` only; its most recent rows are the validation set."""
    positions = np.arange(config.lookback - 1, len(train_df))
    n_validation = max(1, int(len(positions) * config.validation_share))
    fit_positions, validation_positions = positions[:-n_validation], positions[-n_validation:]
    if len(fit_positions) < config.batch_size:
        raise ValueError(f"{len(train_df)} training rows are too few to fit on")

    windows = build_windows(train_df, positions, config.lookback)
    returns = next_day_returns(train_df)[positions]
    fit_windows, fit_returns = windows[:-n_validation], returns[:-n_validation]

    input_std = fit_windows.std(axis=(0, 1))
    scaler = Scaler(
        input_mean=fit_windows.mean(axis=(0, 1)).tolist(),
        input_std=np.where(input_std > 0, input_std, 1.0).tolist(),
        return_mean=float(fit_returns.mean()),
        return_std=float(fit_returns.std()) or 1.0,
    )

    def scaled(part: slice) -> tuple[torch.Tensor, torch.Tensor]:
        x = (windows[part] - np.asarray(scaler.input_mean)) / np.asarray(scaler.input_std)
        y = (returns[part] - scaler.return_mean) / scaler.return_std
        return (
            torch.as_tensor(x, dtype=torch.float32, device=device),
            torch.as_tensor(y, dtype=torch.float32, device=device),
        )

    x_fit, y_fit = scaled(slice(None, len(fit_positions)))
    x_validation, y_validation = scaled(slice(len(fit_positions), None))
    assert len(x_validation) == len(validation_positions)

    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    network = ReturnLSTM(config.hidden_size).to(device)
    optimizer = torch.optim.Adam(
        network.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    loss_fn = nn.MSELoss()

    best_loss, best_state, best_epoch = float("inf"), network.state_dict(), 0
    for epoch in range(1, config.max_epochs + 1):
        network.train()
        order = torch.randperm(len(x_fit), generator=shuffle).to(device)
        for start in range(0, len(order), config.batch_size):
            batch = order[start : start + config.batch_size]
            optimizer.zero_grad()
            loss_fn(network(x_fit[batch]), y_fit[batch]).backward()
            optimizer.step()

        network.eval()
        with torch.no_grad():
            validation_loss = float(loss_fn(network(x_validation), y_validation))
        if validation_loss < best_loss:
            best_loss, best_epoch = validation_loss, epoch
            best_state = {
                name: t.detach().cpu().clone() for name, t in network.state_dict().items()
            }
        elif epoch - best_epoch >= config.patience:
            break

    return Fitted(LSTMForecaster(config, scaler, best_state), best_loss, best_epoch)


def predict_closes(
    forecaster: LSTMForecaster, df: pd.DataFrame, positions: np.ndarray
) -> np.ndarray:
    """Predicted next-day closes for the rows `positions` of `df`."""
    lookback = forecaster.config["lookback"]
    predicted_returns = forecaster.predict_returns(build_windows(df, positions, lookback))
    closes = df["closing_price"].to_numpy(dtype=np.float64)[positions]
    predicted: np.ndarray = closes * (1.0 + predicted_returns)
    return predicted


def block_bootstrap_mean(
    values: np.ndarray, block: int = 5, resamples: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """95% interval for the mean of a daily series, resampling runs of days.

    Neighbouring days are not independent, so whole blocks are drawn
    (moving-block bootstrap) instead of single days.
    """
    rng = np.random.default_rng(seed)
    n = len(values)
    block = min(block, n)
    starts = rng.integers(0, n - block + 1, size=(resamples, -(-n // block)))
    index = (starts[:, :, None] + np.arange(block)).reshape(resamples, -1)[:, :n]
    means = values[index].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def evaluate(
    forecaster: LSTMForecaster, df: pd.DataFrame, positions: np.ndarray
) -> dict[str, float]:
    """The model and the naive forecasts on the same rows, with the gap's interval."""
    rows = df.iloc[positions]
    actual = rows[TARGET_COLUMN].to_numpy(dtype=np.float64)
    model_error = np.abs(predict_closes(forecaster, df, positions) - actual)
    persistence_error = np.abs(rows["closing_price"].to_numpy(dtype=np.float64) - actual)
    gap_low, gap_high = block_bootstrap_mean(model_error - persistence_error)
    return {
        "mae": float(model_error.mean()),
        "rmse": float(np.sqrt((model_error**2).mean())),
        "mape": float((model_error / np.abs(actual)).mean()),
        **naive_baseline_maes(rows),
        # Negative means the model beats persistence; an interval that
        # includes 0 means the data cannot tell them apart.
        "mae_minus_persistence": float((model_error - persistence_error).mean()),
        "mae_minus_persistence_low": gap_low,
        "mae_minus_persistence_high": gap_high,
    }


def backtest(df: pd.DataFrame, config: Config, device: str = "cpu") -> dict[str, float]:
    """The same recipe from earlier cutoffs: train until one, test until the next."""
    metrics: dict[str, float] = {}
    wins = 0
    for number, (train_until, test_until) in enumerate(BACKTEST_FOLDS, start=1):
        start, stop = int(len(df) * train_until), int(len(df) * test_until)
        fitted = fit(df.iloc[:start], config, SEEDS[0], device)
        fold = evaluate(fitted.forecaster, df, np.arange(start, stop))
        metrics[f"backtest_{number}_mae"] = fold["mae"]
        metrics[f"backtest_{number}_persistence_mae"] = fold["persistence_mae"]
        wins += fold["mae"] < fold["persistence_mae"]
    metrics["backtest_folds_beating_persistence"] = float(wins)
    return metrics


def run(
    ticker: str | None = None,
    require_gpu: bool = False,
    test_size: float = 0.2,
    config: Config | None = None,
) -> TrainResult:
    ticker = ticker or settings.ticker
    config = config or Config()
    described = describe_device(require_gpu)
    # Apple's MPS is left out: the model is small enough for the CPU, and
    # CPU runs repeat exactly.
    device = "cuda" if described["device"] == "cuda" else "cpu"
    logger.info("Training on %s (%s)", device, described)

    df = load_dataset(ticker)
    split_at = int(len(df) * (1 - test_size))
    train_df, test_df = df.iloc[:split_at], df.iloc[split_at:]
    test_positions = np.arange(split_at, len(df))

    fits = [fit(train_df, config, seed, device) for seed in SEEDS]
    seed_maes = [evaluate(f.forecaster, df, test_positions)["mae"] for f in fits]
    # The served seed is picked on validation loss, never on the test rows.
    chosen = min(range(len(fits)), key=lambda i: fits[i].validation_loss)
    forecaster = fits[chosen].forecaster
    metrics = {
        **evaluate(forecaster, df, test_positions),
        "mae_seed_mean": float(np.mean(seed_maes)),
        "mae_seed_std": float(np.std(seed_maes)),
        "validation_loss": fits[chosen].validation_loss,
        **backtest(df, config, device),
    }
    logger.info(
        "Test MAE: model %.3f (seeds %.3f ± %.3f), persistence %.3f, gap %.3f [%.3f, %.3f]",
        metrics["mae"],
        metrics["mae_seed_mean"],
        metrics["mae_seed_std"],
        metrics["persistence_mae"],
        metrics["mae_minus_persistence"],
        metrics["mae_minus_persistence_low"],
        metrics["mae_minus_persistence_high"],
    )

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run() as active_run:
        mlflow.log_params(
            {
                "ticker": ticker,
                "n_train": len(train_df),
                "n_test": len(test_df),
                **split_params(train_df, test_df),
                **asdict(config),
                "seeds": ",".join(map(str, SEEDS)),
                "chosen_seed": SEEDS[chosen],
                "epochs": fits[chosen].epochs,
                "device": device,
                "torch": described["torch"],
            }
        )
        mlflow.log_metrics(metrics)
        model_info = mlflow.pyfunc.log_model(
            name="model",
            python_model=forecaster,
            registered_model_name=MODEL_NAME,
            metadata={
                "lookback": config.lookback,
                "feature_columns": FEATURE_COLUMNS,
                "ticker": ticker,
            },
            pip_requirements=[f"torch=={torch.__version__.split('+')[0]}", "numpy", "pandas"],
        )

    return TrainResult(
        run_id=active_run.info.run_id,
        model_version=str(model_info.registered_model_version),
        mae=metrics["mae"],
        persistence_mae=metrics["persistence_mae"],
        n_test=len(test_df),
    )


if __name__ == "__main__":
    configure_logging()
    result = run()
    logger.info("Registered %s v%s (run %s)", MODEL_NAME, result.model_version, result.run_id)
