"""The retrain job: refresh the lake, train the LSTM, promote it if it earns it.

    python -m b3_pulse.retrain                 # refresh, train, decide on promotion
    python -m b3_pulse.retrain --skip-ingest   # use the lake as it is

It runs to the end and exits; nothing here stays up. On the home server it
is the `train` service of compose.server.yaml (see docs/deploy.md). The API
is not told about a new champion: it follows the alias on its own.
"""

import argparse
import logging
from collections.abc import Sequence

from b3_pulse.config import settings
from b3_pulse.features.build import build_features
from b3_pulse.ingestion.fetch import run as ingest
from b3_pulse.logging_config import configure_logging
from b3_pulse.models import registry
from b3_pulse.models.baseline.train import load_dataset
from b3_pulse.models.lstm import train as lstm
from b3_pulse.transform.catalog import register_features, register_refined_quotes
from b3_pulse.transform.refine import refine

logger = logging.getLogger(__name__)


def refresh_lake(ticker: str) -> None:
    """Pull the history again and rebuild silver and the feature store."""
    paths = ingest(ticker=ticker)
    logger.info("Bronze: %d daily partitions for %s", len(paths), ticker)
    refine(ticker)
    register_refined_quotes()
    build_features(ticker)
    register_features()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Refresh the lake, train the LSTM, promote it.")
    parser.add_argument("--ticker", default=settings.ticker)
    parser.add_argument(
        "--require-gpu", action="store_true", help="fail instead of training on the CPU"
    )
    parser.add_argument(
        "--skip-ingest", action="store_true", help="use the lake as it is, download nothing"
    )
    args = parser.parse_args(argv)
    configure_logging()

    if not args.skip_ingest:
        refresh_lake(args.ticker)

    result = lstm.run(args.ticker, args.require_gpu)
    registry.promote_if_better(
        lstm.MODEL_NAME,
        result.model_version,
        result.mae,
        result.persistence_mae,
        load_dataset(args.ticker),
        result.n_test,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
