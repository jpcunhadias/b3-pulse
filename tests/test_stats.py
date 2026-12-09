import numpy as np

from b3_pulse.models.stats import block_bootstrap_mean


def test_block_bootstrap_brackets_the_mean_and_repeats():
    values = np.random.default_rng(1).normal(0.5, 1.0, 300)

    low, high = block_bootstrap_mean(values)

    assert low < values.mean() < high
    assert (low, high) == block_bootstrap_mean(values)


def test_a_series_shorter_than_a_block_still_gets_an_interval():
    low, high = block_bootstrap_mean(np.array([1.0, 2.0, 3.0]))

    assert 1.0 <= low <= high <= 3.0
