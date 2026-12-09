"""Local stand-in for Glue Catalog + Athena: a persisted DuckDB file with
views over the lake's Parquet datasets, queryable with plain SQL.

The file holds views only, never data, so losing it costs nothing: a fresh
one (a new container, a new clone) gets its views back the first time it
is opened.
"""

import logging
from pathlib import Path

import duckdb

from b3_pulse.config import settings
from b3_pulse.lake import connect, features_glob, silver_glob
from b3_pulse.logging_config import configure_logging

logger = logging.getLogger(__name__)

WAREHOUSE_PATH = Path(settings.warehouse_path)


def open_warehouse() -> duckdb.DuckDBPyConnection:
    """Return a connection with S3 credentials set and the views attached.

    DuckDB's S3 settings are session-scoped, not stored in the .duckdb file,
    so the warehouse must always be opened through here (not a bare
    `duckdb.connect(WAREHOUSE_PATH)`) for the views to resolve.
    """
    con = _attach()
    register_missing_views(con)
    return con


def _attach() -> duckdb.DuckDBPyConnection:
    WAREHOUSE_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = connect()
    con.execute(f"ATTACH '{WAREHOUSE_PATH}' AS warehouse")
    return con


def register_view(con: duckdb.DuckDBPyConnection, name: str, glob: str) -> None:
    con.execute(f"""
        CREATE OR REPLACE VIEW warehouse.{name} AS
        SELECT * FROM read_parquet('{glob}', hive_partitioning = true)
    """)


def register_missing_views(con: duckdb.DuckDBPyConnection) -> None:
    """Create the views a fresh warehouse file doesn't have yet.

    A view can't be created over a layer with no files in it, so an empty
    lake is logged and left alone. The next open tries again, and the
    pipeline registers each view itself right after writing its layer.
    """
    rows = con.execute(
        "select view_name from duckdb_views() where database_name = 'warehouse'"
    ).fetchall()
    existing = {row[0] for row in rows}
    for name, glob in (("refined_quotes", silver_glob()), ("features", features_glob())):
        if name in existing:
            continue
        try:
            register_view(con, name, glob)
        except duckdb.IOException as exc:
            logger.warning("warehouse.%s not registered (is the layer empty?): %s", name, exc)


def register_refined_quotes() -> Path:
    con = _attach()
    register_view(con, "refined_quotes", silver_glob())
    con.close()
    return WAREHOUSE_PATH


def register_features() -> Path:
    con = _attach()
    register_view(con, "features", features_glob())
    con.close()
    return WAREHOUSE_PATH


if __name__ == "__main__":
    configure_logging()
    path = register_refined_quotes()
    logger.info("Registered warehouse.refined_quotes in %s", path)
