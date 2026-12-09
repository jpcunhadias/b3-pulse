"""Shared DuckDB connection wired to the S3-compatible lakehouse.

Locally that is MinIO with one bucket per layer. On the home server it is
Garage with a single bucket, where the layers are prefixes (LAKE_BUCKET).
"""

from typing import Any
from urllib.parse import urlparse

import duckdb

from b3_pulse.config import settings


def connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs;")

    parsed = urlparse(settings.minio_endpoint)
    con.execute(f"""
        SET s3_endpoint = '{parsed.netloc}';
        SET s3_region = '{settings.s3_region}';
        SET s3_access_key_id = '{settings.minio_access_key}';
        SET s3_secret_access_key = '{settings.minio_secret_key}';
        SET s3_use_ssl = {"true" if parsed.scheme == "https" else "false"};
        SET s3_url_style = 'path';
    """)
    return con


def s3_storage_options() -> dict[str, Any]:
    """The same store, for pandas/s3fs (which DuckDB's settings don't reach)."""
    return {
        "key": settings.minio_access_key,
        "secret": settings.minio_secret_key,
        "client_kwargs": {
            "endpoint_url": settings.minio_endpoint,
            "region_name": settings.s3_region,
        },
        "config_kwargs": {"s3": {"addressing_style": "path"}},
    }


def _layer_root(layer: str, own_bucket: str) -> str:
    if settings.lake_bucket:
        return f"s3://{settings.lake_bucket}/{layer}"
    return f"s3://{own_bucket}"


def bronze_root() -> str:
    return _layer_root("bronze", settings.bronze_bucket)


def bronze_path(ticker: str) -> str:
    return f"{bronze_root()}/{ticker}/*/*.parquet"


def silver_root() -> str:
    return _layer_root("silver", settings.silver_bucket)


def silver_glob() -> str:
    return f"{silver_root()}/**/*.parquet"


def features_root() -> str:
    return _layer_root("features", settings.features_bucket)


def features_glob() -> str:
    return f"{features_root()}/**/*.parquet"
