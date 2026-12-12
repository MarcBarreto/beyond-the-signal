import numpy as np

from beyond_signal.metrics import iou, jaccard_dissimilarity, mean_pairwise, object_precision, spearman, \
    topk_intersection


def test_region_metrics():
    region = np.zeros((10, 10), bool)
    region[:5] = True
    obj = np.zeros((10, 10), bool)
    obj[:, :5] = True
    assert np.isclose(iou(region, obj), 25 / 75)
    assert np.isclose(object_precision(region, obj), 0.5)
    assert np.isclose(jaccard_dissimilarity(region.astype(int), obj.astype(int)), 1 - 25 / 75)


def test_map_similarity():
    rng = np.random.default_rng(0)
    a = rng.random((8, 8))
    assert np.isclose(spearman(a, a), 1.0)
    assert np.isnan(spearman(a, np.zeros((8, 8))))
    assert topk_intersection(a, a) == 1.0


def test_pairwise_excludes_same_seed():
    maps = [np.full((2, 2), i, float) for i in range(3)]
    calls = []
    mean_pairwise(maps, maps, lambda x, y: calls.append((x[0, 0], y[0, 0])) or 0.0)
    assert all(x != y for x, y in calls) and len(calls) == 6
