"""Silver -> features (gold): engineer model-ready features from refined quotes.

Every feature is computed purely from past values (window frames look
backward, `lag`/no forward peeking) except the two `target_*` columns,
which are deliberately forward-looking: the supervised labels.

Returns, moving averages and volatility are computed from the adjusted
close, so a dividend payout does not show up as a price drop. The moving
averages and the volatility are then rescaled to the day's own raw close
(`* closing_price / adjusted_close`): they stay in the BRL a reader sees
that day, and their ratio to `closing_price` is free of payouts.
"""

import logging

from b3_pulse.lake import connect, features_root, silver_glob
from b3_pulse.logging_config import configure_logging

logger = logging.getLogger(__name__)

FEATURES_SQL = """
with silver as (
    select * from {silver_source}
)
select
    ticker,
    dt,
    trade_date,
    closing_price,
    trade_volume,
    (adjusted_close / lag(adjusted_close) over w) - 1
        as daily_return,
    avg(adjusted_close) over (
        partition by ticker order by trade_date
        rows between 4 preceding and current row
    ) * closing_price / adjusted_close as ma_5,
    avg(adjusted_close) over (
        partition by ticker order by trade_date
        rows between 9 preceding and current row
    ) * closing_price / adjusted_close as ma_10,
    stddev_samp(adjusted_close) over (
        partition by ticker order by trade_date
        rows between 4 preceding and current row
    ) * closing_price / adjusted_close as volatility_5,
    -- What will be quoted tomorrow, and what was really earned by then.
    lead(closing_price) over w as target_next_close,
    (lead(adjusted_close) over w / adjusted_close) - 1 as target_next_return
from silver
window w as (partition by ticker order by trade_date)
"""


def build_features(ticker: str) -> str:
    con = connect()
    silver_source = f"""(
        select * from read_parquet('{silver_glob()}', hive_partitioning = true)
        where ticker = '{ticker}'
    )"""
    sql = FEATURES_SQL.format(silver_source=silver_source)
    dest = features_root()
    con.execute(f"""
        copy ({sql})
        to '{dest}'
        (format parquet, partition_by (ticker, dt), overwrite_or_ignore 1)
    """)
    return dest


if __name__ == "__main__":
    from b3_pulse.config import settings

    configure_logging()
    path = build_features(settings.ticker)
    logger.info("Features written under %s", path)
