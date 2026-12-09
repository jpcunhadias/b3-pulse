"""The LSTM forecaster: what it is fed, the network, and the wrapper MLflow serves.

The baseline's lesson (docs/eval-review-2026-10-20.md, finding 4) is built
in here: the network never sees a price level and never predicts one. It
is fed ratios and returns, predicts tomorrow's return, and the last close
is multiplied back in afterwards. A price outside the training range is
then nothing special.
"""

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from mlflow.pyfunc import PythonModel
from torch import nn

from b3_pulse.models.baseline.train import FEATURE_COLUMNS

# What the network sees for each day, derived from FEATURE_COLUMNS.
INPUT_NAMES = ["daily_return", "volume_change", "ma_5_gap", "ma_10_gap", "volatility_ratio"]


@dataclass(frozen=True)
class Config:
    lookback: int = 20  # trading days of history per prediction
    hidden_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    max_epochs: int = 200
    patience: int = 15  # epochs without a better validation loss before stopping
    validation_share: float = 0.15  # of the training rows, the most recent ones


@dataclass(frozen=True)
class Scaler:
    """Means and standard deviations, taken from training rows only."""

    input_mean: list[float]
    input_std: list[float]
    return_mean: float
    return_std: float


def stationary_inputs(df: pd.DataFrame) -> np.ndarray:
    """One row of INPUT_NAMES per day of `df` (FEATURE_COLUMNS, oldest first).

    Every column is a return or a ratio to the day's own close, so none of
    them grows with the price level. The first day's volume change has no
    previous day inside `df` and is 0.
    """
    close = df["closing_price"].to_numpy(dtype=np.float64)
    log_volume = np.log(df["trade_volume"].to_numpy(dtype=np.float64).clip(min=1.0))
    volume_change = np.diff(log_volume, prepend=log_volume[:1])
    return np.column_stack(
        [
            df["daily_return"].to_numpy(dtype=np.float64),
            volume_change,
            df["ma_5"].to_numpy(dtype=np.float64) / close - 1.0,
            df["ma_10"].to_numpy(dtype=np.float64) / close - 1.0,
            df["volatility_5"].to_numpy(dtype=np.float64) / close,
        ]
    )


class ReturnLSTM(nn.Module):
    """A window of scaled inputs in, tomorrow's scaled return out."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size=len(INPUT_NAMES), hidden_size=hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(x)
        prediction: torch.Tensor = self.head(output[:, -1, :]).squeeze(-1)
        return prediction


class LSTMForecaster(PythonModel):
    """The trained network with its scaler, in the shape the API serves.

    Follows the serving contract in `b3_pulse.models.registry`: `predict`
    takes the last `lookback` trading days of one ticker (FEATURE_COLUMNS,
    oldest first) and returns the next day's close in BRL. The weights are
    kept on the CPU, so a model trained on a GPU loads anywhere.
    """

    def __init__(self, config: Config, scaler: Scaler, state_dict: dict[str, Any]) -> None:
        self.config = asdict(config)
        self.scaler = asdict(scaler)
        self.state_dict = {name: tensor.detach().cpu() for name, tensor in state_dict.items()}
        self._network: ReturnLSTM | None = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_network"] = None  # rebuilt from state_dict wherever it is loaded
        return state

    def network(self) -> ReturnLSTM:
        if self._network is None:
            network = ReturnLSTM(self.config["hidden_size"])
            network.load_state_dict(self.state_dict)
            network.eval()
            self._network = network
        return self._network

    def predict_returns(self, inputs: np.ndarray) -> np.ndarray:
        """Next-day returns for a batch of windows of raw (unscaled) inputs.

        `inputs` has the shape (windows, lookback, len(INPUT_NAMES)).
        """
        mean = np.asarray(self.scaler["input_mean"])
        std = np.asarray(self.scaler["input_std"])
        scaled = torch.as_tensor((inputs - mean) / std, dtype=torch.float32)
        with torch.no_grad():
            output = self.network()(scaled).numpy().astype(np.float64)
        returns: np.ndarray = output * self.scaler["return_std"] + self.scaler["return_mean"]
        return returns

    def predict(self, context: Any, model_input: pd.DataFrame, params: Any = None) -> np.ndarray:
        lookback = self.config["lookback"]
        if len(model_input) != lookback:
            raise ValueError(f"expected {lookback} rows of history, got {len(model_input)}")
        window = model_input[FEATURE_COLUMNS]
        predicted_return = self.predict_returns(stationary_inputs(window)[np.newaxis])[0]
        last_close = float(window["closing_price"].iloc[-1])
        return np.array([last_close * (1.0 + predicted_return)])
