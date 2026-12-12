import numpy as np

from beyond_signal.stats import bootstrap_ci, holm, mcnemar_exact


def test_bootstrap_contains_mean():
    values = np.arange(100, dtype=float)
    mean, low, high = bootstrap_ci(values)
    assert low < mean < high and np.isclose(mean, 49.5)


def test_holm_is_monotone():
    adjusted = holm([0.01, 0.04, 0.03])
    assert np.allclose(adjusted, [0.03, 0.06, 0.06])


def test_mcnemar_counts():
    only_a, only_b, p_value = mcnemar_exact([1, 1, 0, 1], [0, 1, 0, 0])
    assert (only_a, only_b) == (2, 0) and 0 < p_value <= 1
