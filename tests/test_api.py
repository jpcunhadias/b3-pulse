import pandas as pd
import pytest
from fastapi.testclient import TestClient

from b3_pulse.api import service
from b3_pulse.api.app import app
from b3_pulse.api.model_store import ModelStore
from b3_pulse.models.baseline.train import FEATURE_COLUMNS

# Without a `with` block the lifespan never runs, so no background thread
# starts and nothing here talks to MLflow.
client = TestClient(app)


class LastClosePlusOne:
    """Stands in for a registered pyfunc model: predicts the last close + 1."""

    def __init__(self, metadata: dict | None = None) -> None:
        self.metadata = type("Meta", (), {"metadata": metadata})()

    def predict(self, window: pd.DataFrame) -> list[float]:
        return [float(window["closing_price"].iloc[-1]) + 1.0]


def make_features(n: int = 5) -> pd.DataFrame:
    df = pd.DataFrame({column: [float(i) for i in range(n)] for column in FEATURE_COLUMNS})
    df["trade_date"] = pd.date_range("2024-01-01", periods=n, freq="B")
    return df


@pytest.fixture
def serve(monkeypatch):
    """Put a fake model in the store and fake feature rows in the warehouse."""

    def _serve(metadata: dict | None = None, features: pd.DataFrame | None = None) -> None:
        store = ModelStore(
            "b3-pulse-test",
            "champion",
            poll_seconds=60,
            resolve=lambda name, alias: ("3", "run-abc"),
            load=lambda name, version: LastClosePlusOne(metadata),
        )
        store.refresh()
        monkeypatch.setattr(service, "store", store)
        rows = make_features() if features is None else features
        monkeypatch.setattr(service, "_latest_feature_rows", lambda ticker, n: rows.tail(n))

    return _serve


def test_health_answers_without_a_model():
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model"]["version"] is None


def test_request_is_logged(caplog):
    with caplog.at_level("INFO", logger="b3_pulse.api.app"):
        client.get("/health")

    assert "GET /health -> 200" in caplog.text


def test_predict_is_503_until_a_model_is_loaded():
    response = client.get("/predict", params={"ticker": "PETR4.SA"})

    assert response.status_code == 503


def test_predict_uses_the_loaded_version_and_names_it(serve):
    serve()

    body = client.get("/predict", params={"ticker": "PETR4.SA"}).json()

    assert body["predicted_next_close"] == 5.0  # last close is 4.0
    assert body["last_close"] == 4.0
    assert body["model_version"] == "models:/b3-pulse-test/3"


def test_predict_passes_the_window_the_model_asks_for(serve):
    serve(metadata={"lookback": 3, "feature_columns": ["closing_price"], "ticker": "PETR4.SA"})

    assert client.get("/predict", params={"ticker": "PETR4.SA"}).status_code == 200


def test_predict_refuses_a_ticker_the_model_was_not_trained_on(serve):
    serve(metadata={"lookback": 1, "ticker": "PETR4.SA"})

    response = client.get("/predict", params={"ticker": "VALE3.SA"})

    assert response.status_code == 404
    assert "PETR4.SA" in response.json()["detail"]


def test_predict_refuses_a_history_shorter_than_the_lookback(serve):
    serve(metadata={"lookback": 60}, features=make_features(5))

    response = client.get("/predict", params={"ticker": "PETR4.SA"})

    assert response.status_code == 404
    assert "60" in response.json()["detail"]
