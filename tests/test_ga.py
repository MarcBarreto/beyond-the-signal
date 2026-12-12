import numpy as np

from beyond_signal.ga.interpreter import RegionInterpreter
from beyond_signal.ga.least_important import RegionSearch


class CenterScorer:
    size = (64, 64)

    def __init__(self):
        weights = np.zeros(self.size)
        weights[16:48, 16:48] = 1.0
        self.weights = weights

    def score_image(self):
        return 0.5

    def score_masks(self, masks):
        return np.array([(np.asarray(m) * self.weights).sum() / np.asarray(m).sum() for m in masks])


def test_interpreter_prefers_center():
    np.random.seed(0)
    interpreter = RegionInterpreter(CenterScorer(), num_iterations=30, num_individuals=20, select=10, shape=(40, 40))
    best_fitness, best_mask, _, _ = interpreter.explain()
    assert best_fitness > 0.6 and interpreter.constraint(np.asarray(best_mask))
    assert interpreter.relevance_map.sum() > 0


def test_least_important_avoids_center():
    np.random.seed(0)
    score, mask, _ = RegionSearch(CenterScorer(), mode="min", num_iterations=30, num_individuals=20, select=10,
                                  shape=(40, 40)).search()
    assert score < 0.5 and mask.dtype == bool
