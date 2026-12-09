"""Small statistics shared by training and promotion."""

import numpy as np


def block_bootstrap_mean(
    values: np.ndarray, block: int = 5, resamples: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """95% interval for the mean of a daily series, resampling runs of days.

    Neighbouring days are not independent, so whole blocks are drawn
    (moving-block bootstrap) instead of single days.
    """
    rng = np.random.default_rng(seed)
    n = len(values)
    block = min(block, n)
    starts = rng.integers(0, n - block + 1, size=(resamples, -(-n // block)))
    index = (starts[:, :, None] + np.arange(block)).reshape(resamples, -1)[:, :n]
    means = values[index].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))
