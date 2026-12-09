import numpy as np
import pandas as pd
import pytest

from b3_pulse.models.registry import (
    persistence_errors,
    predict_next,
    serving_spec,
    should_promote,
    window_errors,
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


def daily_errors(n: int = 300) -> np.ndarray:
    """A persistence-like series of daily absolute errors."""
    return np.abs(np.random.default_rng(3).normal(0.0, 0.7, n))


def test_window_errors_are_what_window_mae_averages():
    errors = window_errors(
        FakeModel(offset=0.5),
        make_dataset(),
        n_test=2,
        lookback=3,
        feature_columns=["closing_price"],
    )

    assert errors.tolist() == [0.5, 0.5]


def test_persistence_errors_cover_the_last_rows():
    assert persistence_errors(make_dataset(), n_test=2).tolist() == [1.0, 1.0]


def test_a_clear_win_over_persistence_promotes_the_first_model():
    persistence = daily_errors()

    promote, reason = should_promote(persistence * 0.9, persistence)

    assert promote
    assert "beats persistence" in reason


def test_a_win_inside_the_noise_does_not_promote():
    """The first server run: better by 0.002 BRL, interval well across zero."""
    persistence = daily_errors()
    noise = np.random.default_rng(4).normal(-0.002, 0.08, len(persistence))

    promote, reason = should_promote(persistence + noise, persistence)

    assert not promote
    assert "does not beat persistence beyond the noise" in reason


def test_a_loss_does_not_promote():
    persistence = daily_errors()

    promote, _ = should_promote(persistence * 1.1, persistence)

    assert not promote


def test_the_champion_has_to_be_beaten_too():
    persistence = daily_errors()
    champion = persistence * 0.8

    tie, reason = should_promote(champion.copy(), persistence, champion)
    better, why = should_promote(persistence * 0.7, persistence, champion)

    assert not tie
    assert "does not beat the champion" in reason
    assert better
    assert "and the champion" in why


def test_a_diverged_candidate_does_not_promote():
    persistence = daily_errors()
    candidate = persistence * 0.5
    candidate[10] = np.nan

    promote, reason = should_promote(candidate, persistence)

    assert not promote
    assert "finite" in reason


def test_series_of_different_length_are_compared_on_their_common_days():
    persistence = daily_errors()

    promote, _ = should_promote(persistence[40:] * 0.9, persistence)

    assert promote
