import pandas as pd

from b3_pulse import retrain
from b3_pulse.models.lstm.train import TrainResult


def run_job(monkeypatch, argv: list[str]) -> dict:
    """Run the job with every heavy step replaced by a recorder."""
    calls: dict = {"refreshed": [], "promotion": None}
    dataset = pd.DataFrame({"closing_price": [1.0]})
    result = TrainResult("run-1", "7", mae=0.5, persistence_mae=0.6, n_test=40)

    monkeypatch.setattr(retrain, "refresh_lake", lambda ticker: calls["refreshed"].append(ticker))
    monkeypatch.setattr(retrain.lstm, "run", lambda ticker, require_gpu: result)
    monkeypatch.setattr(retrain, "load_dataset", lambda ticker: dataset)
    monkeypatch.setattr(
        retrain.registry,
        "promote_if_better",
        lambda *args: calls.update(promotion=args) or (True, "test"),
    )

    assert retrain.main(argv) == 0
    calls["dataset"] = dataset
    return calls


def test_the_job_refreshes_trains_and_hands_the_result_to_the_promotion_rule(monkeypatch):
    calls = run_job(monkeypatch, ["--ticker", "PETR4.SA"])

    assert calls["refreshed"] == ["PETR4.SA"]
    name, version, mae, persistence_mae, dataset, n_test = calls["promotion"]
    assert (name, version, mae, persistence_mae, n_test) == ("b3-pulse-lstm", "7", 0.5, 0.6, 40)
    assert dataset is calls["dataset"]


def test_skip_ingest_leaves_the_lake_alone(monkeypatch):
    calls = run_job(monkeypatch, ["--skip-ingest"])

    assert calls["refreshed"] == []
    assert calls["promotion"] is not None
