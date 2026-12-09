"""Pull daily OHLCV history for one ticker and land it as raw (bronze) Parquet."""

import logging
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

from b3_pulse.config import settings
from b3_pulse.lake import bronze_root, s3_storage_options
from b3_pulse.logging_config import configure_logging

logger = logging.getLogger(__name__)


def last_closed_session(now: datetime | None = None) -> pd.Timestamp:
    """The most recent calendar day whose trading session is certainly over.

    During trading hours the source returns a bar for today that is still
    moving: its "close" is the latest trade. Ingested as it is, that price
    becomes a training label and the API's "last close".
    """
    now = now or datetime.now(ZoneInfo(settings.market_timezone))
    local = now.astimezone(ZoneInfo(settings.market_timezone))
    day = local.date() if local.hour >= settings.market_close_hour else local.date() - timedelta(1)
    return pd.Timestamp(day)


def drop_unfinished_sessions(df: pd.DataFrame, now: datetime | None = None) -> pd.DataFrame:
    """Keep only the rows of `df` (a `date` column) whose session has closed."""
    closed = df[df["date"] <= last_closed_session(now)]
    if len(closed) < len(df):
        logger.info("Left out %d session(s) still in progress", len(df) - len(closed))
    return closed.reset_index(drop=True)


def fetch_history(ticker: str, start_date: str, end_date: str | None) -> pd.DataFrame:
    df = yf.download(ticker, start=start_date, end=end_date, auto_adjust=False, progress=False)
    if df.empty:
        raise ValueError(f"yfinance returned no rows for {ticker!r} in [{start_date}, {end_date}]")

    df.columns = df.columns.get_level_values(0) if df.columns.nlevels > 1 else df.columns
    df = df.reset_index().rename(columns=str.lower)
    df = drop_unfinished_sessions(df)
    df["ticker"] = ticker
    df["dt"] = df["date"].dt.strftime("%Y-%m-%d")
    return df


def write_bronze(df: pd.DataFrame, ticker: str) -> list[str]:
    storage_options = s3_storage_options()
    written = []
    for dt, day_df in df.groupby("dt"):
        path = f"{bronze_root()}/{ticker}/dt={dt}/data.parquet"
        day_df.to_parquet(path, index=False, storage_options=storage_options)
        written.append(path)
    return written


def run(
    ticker: str | None = None, start_date: str | None = None, end_date: str | None = None
) -> list[str]:
    ticker = ticker or settings.ticker
    start_date = start_date or settings.start_date
    end_date = end_date or settings.end_date
    df = fetch_history(ticker, start_date, end_date)
    return write_bronze(df, ticker)


if __name__ == "__main__":
    configure_logging()
    paths = run()
    logger.info("Wrote %d daily partitions to bronze.", len(paths))
