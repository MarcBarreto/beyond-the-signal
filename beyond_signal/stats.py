from itertools import combinations

import numpy as np
from scipy.stats import binomtest, friedmanchisquare, wilcoxon


def bootstrap_ci(values, n_boot=10000, seed=0):
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (n_boot, len(values)))].mean(1)
    return values.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def holm(p_values):
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def mcnemar_exact(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    p_value = binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return only_a, only_b, p_value


def paired_tests(table, groups, metric, tost_margin=None):
    data = table[groups].dropna()
    friedman_p = friedmanchisquare(*[data[g] for g in groups]).pvalue if len(groups) >= 3 else np.nan
    pairs = list(combinations(groups, 2))
    raw = [wilcoxon(data[a], data[b]).pvalue for a, b in pairs]
    rows = []
    for (a, b), p_raw, p_adj in zip(pairs, raw, holm(raw)):
        mean, low, high = bootstrap_ci(data[a] - data[b])
        row = {"metric": metric, "group_a": a, "group_b": b, "n": len(data), "friedman_p": friedman_p,
               "wilcoxon_p": p_raw, "wilcoxon_p_holm": p_adj, "mean_diff": mean, "diff_ci_low": low,
               "diff_ci_high": high}
        if tost_margin is not None:
            row["equivalent_within_margin"] = bool(-tost_margin < low and high < tost_margin)
        rows.append(row)
    return rows


def half_width(mean, low, high):
    return max(mean - low, high - mean)


def latex_cell(mean, low, high, scale=1.0, decimals=3):
    return f"{mean * scale:.{decimals}f} {{\\scriptsize $\\pm${half_width(mean, low, high) * scale:.{decimals}f}}}"
