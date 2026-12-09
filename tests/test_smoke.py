import duckdb
import mlflow
import pandas as pd
import pytest
import torch

from b3_pulse import smoke
from b3_pulse.models import device


def test_device_is_described_on_a_machine_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    info = device.describe_device()

    assert info["device"] in {"cpu", "mps"}
    assert info["torch"] == torch.__version__


def test_requiring_a_gpu_fails_when_there_is_none(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="GPU is required"):
        device.describe_device(require_gpu=True)


def test_an_empty_feature_store_says_what_to_run(monkeypatch):
    def no_view(ticker: str) -> pd.DataFrame:
        raise duckdb.CatalogException("Table with name features does not exist!")

    monkeypatch.setattr(smoke, "load_dataset", no_view)

    with pytest.raises(RuntimeError, match="run the pipeline first"):
        smoke.check_feature_store("PETR4.SA")


def test_feature_store_summary(monkeypatch):
    df = pd.DataFrame({"trade_date": pd.date_range("2024-01-01", periods=3, freq="B")})
    monkeypatch.setattr(smoke, "load_dataset", lambda ticker: df)

    assert smoke.check_feature_store("PETR4.SA") == {
        "n_rows": 3,
        "data_start": "2024-01-01",
        "data_end": "2024-01-03",
    }


def test_a_run_and_its_artifact_make_the_round_trip(tmp_path, monkeypatch):
    previous = mlflow.get_tracking_uri()
    monkeypatch.setattr(smoke.settings, "mlflow_tracking_uri", f"sqlite:///{tmp_path}/mlflow.db")
    monkeypatch.chdir(tmp_path)  # a local store writes its artifacts under the cwd
    try:
        run_id = smoke.check_mlflow({"ticker": "PETR4.SA", "n_rows": 3})
        run = mlflow.MlflowClient().get_run(run_id)
    finally:
        mlflow.set_tracking_uri(previous)

    assert run.data.tags["smoke"] == "true"
    assert run.data.params["n_rows"] == "3"
