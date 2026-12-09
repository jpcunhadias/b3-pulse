import pandas as pd
import pytest

from b3_pulse.models.registry import (
    predict_next,
    serving_spec,
    should_promote,
    window_mae,
)


class FakeModel:
    """Predicts the last close it is shown, plus a fixed offset."""

    def __init__(self, offset: float = 0.0, metadata: dict | None = None) -> None:
        self.offset = offset
        self.metadata = type("Meta", (), {"metadata": metadata})()
        self.window_lengths: list[int] = []

    def predict(self, window: pd.DataFrame) -> pd.Series:
        self.window_lengths.append(len(window))
        return pd.Series([window["closing_price"].iloc[-1] + self.offset])


def make_dataset() -> pd.DataFrame:
    close = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0]
    return pd.DataFrame({"closing_price": close, "target_next_close": [c + 1.0 for c in close]})


def test_serving_spec_defaults_to_the_baseline_shape():
    spec = serving_spec(FakeModel(metadata=None))

    assert spec.lookback == 1
    assert "closing_price" in spec.feature_columns
    assert spec.ticker is None


def test_serving_spec_reads_what_the_model_was_logged_with():
    spec = serving_spec(
        FakeModel(metadata={"lookback": 60, "feature_columns": ["a", "b"], "ticker": "PETR4.SA"})
    )

    assert (spec.lookback, spec.feature_columns, spec.ticker) == (60, ["a", "b"], "PETR4.SA")


def test_predict_next_returns_one_float():
    window = make_dataset()[["closing_price"]].tail(2)

    assert predict_next(FakeModel(offset=0.5), window) == 15.5


def test_window_mae_scores_only_the_test_rows_with_full_windows():
    model = FakeModel()  # persistence: off by exactly 1.0 every day

    mae = window_mae(model, make_dataset(), n_test=2, lookback=3, feature_columns=["closing_price"])

    assert mae == pytest.approx(1.0)
    assert model.window_lengths == [3, 3]


def test_window_mae_skips_test_rows_without_enough_history():
    model = FakeModel()

    window_mae(model, make_dataset(), n_test=6, lookback=4, feature_columns=["closing_price"])

    assert model.window_lengths == [4, 4, 4]


@pytest.mark.parametrize(
    ("candidate", "persistence", "champion", "expected"),
    [
        (0.50, 0.54, None, True),  # first model: beating persistence is enough
        (0.60, 0.54, None, False),  # loses to "tomorrow = today"
        (0.50, 0.54, 0.52, True),  # beats both
        (0.53, 0.54, 0.52, False),  # beats persistence, not the champion
        (0.52, 0.54, 0.52, False),  # a tie keeps the champion
        (float("nan"), 0.54, None, False),  # a diverged run
    ],
)
def test_should_promote(candidate, persistence, champion, expected):
    promote, reason = should_promote(candidate, persistence, champion)

    assert promote is expected
    assert reason
