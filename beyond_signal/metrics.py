from itertools import combinations

import numpy as np
from scipy.stats import spearmanr

TOPK_FRACTION = 0.20


def iou(mask, ground_truth):
    mask, ground_truth = np.asarray(mask, bool), np.asarray(ground_truth, bool)
    union = np.logical_or(mask, ground_truth).sum()
    return np.logical_and(mask, ground_truth).sum() / union if union else np.nan


def object_precision(mask, ground_truth):
    mask, ground_truth = np.asarray(mask, bool), np.asarray(ground_truth, bool)
    total = mask.sum()
    return np.logical_and(mask, ground_truth).sum() / total if total else np.nan


def object_coverage(mask, ground_truth):
    mask, ground_truth = np.asarray(mask, bool), np.asarray(ground_truth, bool)
    total = ground_truth.sum()
    return np.logical_and(mask, ground_truth).sum() / total if total else np.nan


def region_metrics(mask, ground_truth, prefix):
    return {f"iou_{prefix}": float(iou(mask, ground_truth)),
            f"op_{prefix}": float(object_precision(mask, ground_truth)),
            f"coverage_{prefix}": float(object_coverage(mask, ground_truth)),
            f"area_{prefix}": float(np.asarray(mask, bool).mean())}


def jaccard_dissimilarity(mask1, mask2):
    intersection = np.sum((mask1 == 1) & (mask2 == 1))
    union = np.sum((mask1 == 1) | (mask2 == 1))
    if union == 0:
        return 0.0
    return 1.0 - intersection / union


def spearman(a, b):
    a, b = np.ravel(a), np.ravel(b)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan
    return float(spearmanr(a, b).correlation)


def topk_set(values, fraction=TOPK_FRACTION):
    flat = np.ravel(values) + np.random.default_rng(0).uniform(0, 1e-9, np.size(values))
    k = max(1, int(round(fraction * flat.size)))
    return set(np.argpartition(flat, -k)[-k:].tolist())


def topk_intersection(a, b, fraction=TOPK_FRACTION):
    set_a, set_b = topk_set(a, fraction), topk_set(b, fraction)
    return len(set_a & set_b) / len(set_a)


def mean_pairwise(maps_a, maps_b, function):
    if maps_b is None:
        pairs = combinations(maps_a, 2)
    else:
        pairs = ((x, y) for i, x in enumerate(maps_a) for j, y in enumerate(maps_b) if i != j)
    values = [function(x, y) for x, y in pairs]
    values = [v for v in values if not np.isnan(v)]
    return float(np.mean(values)) if values else np.nan
