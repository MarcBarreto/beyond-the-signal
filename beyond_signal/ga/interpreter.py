import numpy as np

from .base import GeneticAlgorithm
from .regions import create_box_mask, create_point_mask, get_box_coordinates, mutate_point_coordinate


class RegionInterpreter(GeneticAlgorithm):
    def __init__(self, scorer, num_iterations, num_individuals, select=2, pc=0.7, pm=None, delta=5,
                 shape=(10, 10), thresh=None, cf=0.001, patience=10, track_mean_map=False):
        super().__init__(num_iterations, num_individuals, select, pc, pm, thresh, cf, patience)
        self.scorer = scorer
        self.delta = delta
        self.shape = shape
        self.track_mean_map = track_mean_map
        self.height, self.width = scorer.size
        self.relevance_map = None
        self.sum_map = None
        self.count_map = None
        self.score = None

    def explain(self):
        size = (self.height, self.width)
        if self.track_mean_map:
            self.sum_map = np.zeros(size)
            self.count_map = np.zeros(size)
        self.relevance_map = np.zeros(size, dtype=int)
        self.score = self.scorer.score_image()
        best_fitness, best_mask, worst_fitness, worst_mask = self.run()
        return best_fitness, best_mask, worst_fitness, worst_mask

    def mean_map(self):
        return np.divide(self.sum_map, self.count_map, out=np.zeros_like(self.sum_map), where=self.count_map > 0)

    def generate_population(self, k):
        population = []
        for _ in range(k):
            x1 = np.random.randint(0, self.width)
            y1 = np.random.randint(0, self.height)
            shape_w = np.random.randint(self.shape[1] // 2, self.shape[1])
            shape_h = np.random.randint(self.shape[0] // 2, self.shape[0])
            population.append(create_point_mask((y1, x1), (shape_h, shape_w), (self.height, self.width)))
        return population

    def fitness(self, population):
        scores = self.scorer.score_masks(population)
        if self.track_mean_map:
            for mask, value in zip(population, np.atleast_1d(scores)):
                mask = np.asarray(mask, bool)
                self.sum_map[mask] += float(value)
                self.count_map[mask] += 1
        return scores

    def constraint(self, individual):
        target_area = (self.shape[0] + 1) * (self.shape[1] + 1)
        area = individual.sum()
        return area <= target_area and area >= 2 * target_area // 3

    def crossover(self, population, parents_idx, population_fitness, worst_mask, worst_fitness):
        parents = [population[idx] for idx in parents_idx]
        num_parents = len(parents)
        size = (self.height, self.width)

        for i in range(0, num_parents, 2):
            if np.random.rand() <= self.pc and i + 1 < num_parents:
                y1_a, x1_a, y2_a, x2_a = get_box_coordinates(parents[i].copy())
                y1_b, x1_b, y2_b, x2_b = get_box_coordinates(parents[i + 1].copy())
                child1 = create_box_mask([y1_a, x1_a, y2_b, x2_b], size=size)
                child2 = create_box_mask([y1_b, x1_b, y2_a, x2_a], size=size)
                population, population_fitness, parents_idx, worst_mask, worst_fitness = self.check_eval_offspring(
                    [child1, child2], [i, i + 1], population, population_fitness, worst_mask, worst_fitness)

        return population, population_fitness, parents_idx, worst_mask, worst_fitness

    def mutate(self, population, parents_idx, population_fitness, worst_mask, worst_fitness):
        offsprings = [population[idx] for idx in parents_idx]
        pm = self.pm if self.pm else 1 / 4
        size = (self.height, self.width)

        for idx in range(len(offsprings)):
            coords = list(get_box_coordinates(offsprings[idx]))
            for i in range(len(coords)):
                if np.random.rand() <= pm:
                    limit = self.width if i % 2 != 0 else self.height
                    coords[i] = mutate_point_coordinate(coords[i], self.delta, 0, limit)
            offsprings[idx] = create_box_mask(coords, size=size)

        return self.check_eval_offspring(offsprings, parents_idx, population, population_fitness, worst_mask,
                                         worst_fitness)

    def filter(self, population, population_fitness):
        kept_population, kept_fitness = [], []
        for idx, individual in enumerate(population):
            if self.constraint(individual):
                kept_population.append(individual)
                kept_fitness.append(population_fitness[idx])
        population, population_fitness = kept_population, np.array(kept_fitness)

        k = self.num_individuals - len(population)
        if k <= 0:
            return population, population_fitness

        new_population = self.generate_population(k)
        new_fitness = self.fitness(new_population)

        if k == self.num_individuals:
            return new_population, new_fitness

        population = np.concatenate([np.array(population), np.array(new_population)])
        population_fitness = np.concatenate([np.array(population_fitness), np.atleast_1d(np.array(new_fitness))])
        return population, population_fitness

    def check_eval_offspring(self, offsprings, parents_idx, population, population_fitness, worst_mask,
                             worst_fitness):
        idx_sorted = np.argsort(population_fitness)[::-1]
        eval_idx = len(population_fitness) - 1
        offsprings_idx = []

        if worst_fitness > population_fitness[idx_sorted[-1]] and self.constraint(population[idx_sorted[-1]]):
            worst_fitness = population_fitness[idx_sorted[-1]]
            worst_mask = population[idx_sorted[-1]]

        offsprings_score = self.fitness(offsprings)

        for idx, offspring in enumerate(offsprings):
            individual_idx = idx_sorted[eval_idx]
            if offsprings_score[idx] > population_fitness[individual_idx]:
                population[individual_idx] = offspring
                population_fitness[individual_idx] = offsprings_score[idx]
                offsprings_idx.append(individual_idx)
                eval_idx -= 1

            if offsprings_score[idx] < worst_fitness:
                worst_fitness = offsprings_score[idx]
                worst_mask = offspring

            if self.score < offsprings_score[idx]:
                self.relevance_map += offspring

        missing = len(offsprings) - len(offsprings_idx)
        if missing > 0:
            sorted_parents = sorted(parents_idx, key=lambda i: population_fitness[i], reverse=True)
            offsprings_idx.extend(sorted_parents[:missing])

        return population, population_fitness, offsprings_idx, worst_mask, worst_fitness
