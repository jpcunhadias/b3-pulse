from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from b3_pulse.ingestion.fetch import drop_unfinished_sessions, last_closed_session

SAO_PAULO = ZoneInfo("America/Sao_Paulo")
BARS = pd.DataFrame({"date": pd.to_datetime(["2026-12-07", "2026-12-08", "2026-12-09"])})


def test_during_trading_hours_today_is_not_a_closed_session():
    now = datetime(2026, 12, 9, 10, 34, tzinfo=SAO_PAULO)

    assert last_closed_session(now) == pd.Timestamp("2026-12-08")
    assert list(drop_unfinished_sessions(BARS, now)["date"].dt.day) == [7, 8]


def test_after_the_close_today_counts():
    now = datetime(2026, 12, 9, 19, 5, tzinfo=SAO_PAULO)

    assert list(drop_unfinished_sessions(BARS, now)["date"].dt.day) == [7, 8, 9]


def test_the_clock_is_read_in_the_exchange_timezone():
    # 21:30 UTC on the 9th is 18:30 in São Paulo: the session is not over yet.
    now = datetime(2026, 12, 9, 21, 30, tzinfo=ZoneInfo("UTC"))

    assert last_closed_session(now) == pd.Timestamp("2026-12-08")


def test_history_alone_is_left_untouched():
    now = datetime(2026, 12, 13, 4, 0, tzinfo=SAO_PAULO)  # a Sunday, 04:00

    assert len(drop_unfinished_sessions(BARS, now)) == 3
