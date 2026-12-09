import duckdb
import pandas as pd
import pytest

from b3_pulse.features.build import FEATURES_SQL

# Five consecutive trading days, closing prices chosen so the math is easy
# to check by hand: 10, 11, 12, 13, 14 (a flat +1 step each day).
SILVER_ROWS = """
values
    ('PETR4.SA', '2024-01-02', date '2024-01-02', 10.0, 10.0, 1000),
    ('PETR4.SA', '2024-01-03', date '2024-01-03', 11.0, 11.0, 1000),
    ('PETR4.SA', '2024-01-04', date '2024-01-04', 12.0, 12.0, 1000),
    ('PETR4.SA', '2024-01-05', date '2024-01-05', 13.0, 13.0, 1000),
    ('PETR4.SA', '2024-01-08', date '2024-01-08', 14.0, 14.0, 1000)
"""
# A flat stock that pays 2 BRL between the second and the third day: the
# raw close drops from 10 to 8, the adjusted close stays at 8 throughout.
PAYOUT_ROWS = """
values
    ('PETR4.SA', '2024-01-02', date '2024-01-02', 10.0, 8.0, 1000),
    ('PETR4.SA', '2024-01-03', date '2024-01-03', 10.0, 8.0, 1000),
    ('PETR4.SA', '2024-01-04', date '2024-01-04', 8.0, 8.0, 1000),
    ('PETR4.SA', '2024-01-05', date '2024-01-05', 8.0, 8.0, 1000)
"""
SILVER_COLUMNS = "(ticker, dt, trade_date, closing_price, adjusted_close, trade_volume)"


def build_in_memory(rows: str = SILVER_ROWS) -> pd.DataFrame:
    con = duckdb.connect()
    silver_source = f"({rows}) as silver{SILVER_COLUMNS}"
    sql = FEATURES_SQL.format(silver_source=silver_source)
    return con.sql(sql).df().sort_values("trade_date").reset_index(drop=True)


def test_daily_return_is_pct_change_from_previous_close():
    df = build_in_memory()
    assert pd.isna(df.loc[0, "daily_return"])
    assert df.loc[1, "daily_return"] == pytest.approx(0.1)


def test_moving_average_only_looks_backward():
    df = build_in_memory()
    # 3rd row (12.0): average of the 3 rows seen so far (10, 11, 12)
    assert df.loc[2, "ma_5"] == pytest.approx(11.0)


def test_target_is_next_days_close_and_last_row_has_no_label():
    df = build_in_memory()
    assert df.loc[0, "target_next_close"] == 11.0
    assert df.loc[3, "target_next_close"] == 14.0
    assert pd.isna(df.loc[4, "target_next_close"])


def test_target_return_matches_the_price_change_when_nothing_is_paid():
    df = build_in_memory()
    assert df.loc[0, "target_next_return"] == pytest.approx(0.1)
    assert pd.isna(df.loc[4, "target_next_return"])


def test_a_payout_is_not_a_loss():
    df = build_in_memory(PAYOUT_ROWS)

    # The day the raw close falls from 10 to 8, nothing was lost.
    assert df.loc[2, "daily_return"] == pytest.approx(0.0)
    assert df.loc[1, "target_next_return"] == pytest.approx(0.0)
    # The quoted close is still what it is.
    assert df.loc[1, "target_next_close"] == 8.0


def test_moving_average_stays_in_the_days_own_prices_across_a_payout():
    df = build_in_memory(PAYOUT_ROWS)

    assert df.loc[1, "ma_5"] == pytest.approx(10.0)  # before the payout: quoted at 10
    assert df.loc[2, "ma_5"] == pytest.approx(8.0)  # after: 8, not the raw mean of 9.33
    assert df.loc[2, "volatility_5"] == pytest.approx(0.0)
