import duckdb
import pandas as pd
import pytest
import s3fs

from b3_pulse import lake
from b3_pulse.transform import catalog


def test_each_layer_has_its_own_bucket_by_default(monkeypatch):
    monkeypatch.setattr(lake.settings, "lake_bucket", None)

    assert lake.bronze_path("PETR4.SA") == "s3://bronze/PETR4.SA/*/*.parquet"
    assert lake.silver_root() == "s3://silver"
    assert lake.features_glob() == "s3://features/**/*.parquet"


def test_layers_become_prefixes_of_a_single_bucket(monkeypatch):
    monkeypatch.setattr(lake.settings, "lake_bucket", "b3-pulse")

    assert lake.bronze_path("PETR4.SA") == "s3://b3-pulse/bronze/PETR4.SA/*/*.parquet"
    assert lake.silver_root() == "s3://b3-pulse/silver"
    assert lake.features_glob() == "s3://b3-pulse/features/**/*.parquet"


def test_storage_options_carry_region_and_path_style(monkeypatch):
    monkeypatch.setattr(lake.settings, "s3_region", "garage")
    monkeypatch.setattr(lake.settings, "minio_endpoint", "http://garage:3900")

    options = lake.s3_storage_options()

    assert options["client_kwargs"] == {
        "endpoint_url": "http://garage:3900",
        "region_name": "garage",
    }
    assert options["config_kwargs"] == {"s3": {"addressing_style": "path"}}
    # s3fs accepts them as they are (constructing a filesystem opens no connection).
    s3fs.S3FileSystem(**options, skip_instance_cache=True)


@pytest.fixture
def warehouse(tmp_path, monkeypatch):
    """An attached, empty warehouse whose layers are local folders."""
    monkeypatch.setattr(catalog, "silver_glob", lambda: f"{tmp_path}/silver/*.parquet")
    monkeypatch.setattr(catalog, "features_glob", lambda: f"{tmp_path}/features/*.parquet")
    (tmp_path / "silver").mkdir()
    (tmp_path / "features").mkdir()
    con = duckdb.connect()
    con.execute("ATTACH ':memory:' AS warehouse")
    return con, tmp_path


def test_a_fresh_warehouse_gets_its_views(warehouse):
    con, root = warehouse
    pd.DataFrame({"ticker": ["PETR4.SA"]}).to_parquet(root / "silver" / "a.parquet")
    pd.DataFrame({"ticker": ["PETR4.SA"]}).to_parquet(root / "features" / "a.parquet")

    catalog.register_missing_views(con)

    assert con.sql("select count(*) from warehouse.refined_quotes").fetchone() == (1,)
    assert con.sql("select count(*) from warehouse.features").fetchone() == (1,)


def test_an_empty_layer_is_skipped_not_fatal(warehouse, caplog):
    con, root = warehouse
    pd.DataFrame({"ticker": ["PETR4.SA"]}).to_parquet(root / "silver" / "a.parquet")

    with caplog.at_level("WARNING", logger="b3_pulse.transform.catalog"):
        catalog.register_missing_views(con)

    assert con.sql("select count(*) from warehouse.refined_quotes").fetchone() == (1,)
    assert "warehouse.features not registered" in caplog.text
