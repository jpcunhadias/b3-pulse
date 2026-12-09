from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    ticker: str = "PETR4.SA"
    start_date: str = "2018-01-01"
    end_date: str | None = None
    # A trading day counts as finished once this hour has passed in the
    # exchange's timezone (B3's after-market ends before 19:00). Until
    # then the day's bar is still moving and is not ingested.
    market_timezone: str = "America/Sao_Paulo"
    market_close_hour: int = 19

    # Object store. The names say MinIO because that is what runs locally,
    # but any S3-compatible store works.
    minio_endpoint: str = "http://localhost:9000"
    minio_access_key: str = "b3pulse"
    minio_secret_key: str = "b3pulse123"
    # MinIO accepts any region. Other stores (Garage) reject every region
    # but their own.
    s3_region: str = "us-east-1"

    # Locally each layer has its own bucket. Where the project is given a
    # single bucket, set LAKE_BUCKET and the layers become prefixes of it
    # (s3://<LAKE_BUCKET>/bronze, .../silver, .../features).
    bronze_bucket: str = "bronze"
    silver_bucket: str = "silver"
    features_bucket: str = "features"
    lake_bucket: str | None = None

    # DuckDB file holding only views over the lake, so it can always be
    # rebuilt. In a container it goes somewhere writable (/tmp).
    warehouse_path: str = "data/processed/warehouse.duckdb"

    mlflow_tracking_uri: str = "sqlite:///mlflow.db"
    mlflow_experiment: str = "b3-pulse-baseline"

    # What the API serves: a registered model and the alias to follow.
    served_model: str = "b3-pulse-baseline"
    served_alias: str = "champion"
    # How often the API asks the registry whether the alias has moved.
    registry_poll_seconds: float = 300.0


settings = Settings()
