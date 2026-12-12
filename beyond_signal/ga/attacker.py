import numpy as np

from .base import GeneticAlgorithm


class SparsePerturbationAttacker(GeneticAlgorithm):
    def __init__(self, image, support, epsilon, max_values, predict, explain, reference_map, similarity,
                 num_iterations, num_individuals, select=2, pc=0.7, pm=None, thresh=None, cf=0.001, patience=10,
                 project=None):
        super().__init__(num_iterations, num_individuals, select, pc, pm, thresh, cf, patience)
        self.image = image
        self.epsilon = epsilon
        self.max_values = max_values
        self.predict = predict
        self.explain = explain
        self.reference_map = reference_map
        self.similarity = similarity
        self.project = project if project is not None else (lambda x: x)
        support = np.asarray(support)
        self.support = (support[None] if support.ndim == 2 else support).astype(np.float32)
        self.original_prediction = None

    def attack(self):
        self.original_prediction = self.predict(self.image)[0]
        best_fitness, best_delta, _, _ = self.run()
        return best_fitness, best_delta

    def enforce_constraints(self, delta):
        delta = (delta * self.support).astype(np.float32)
        flat = delta.reshape(-1)
        if self.max_values and flat.size > self.max_values:
            keep = np.argpartition(np.abs(flat), -self.max_values)[-self.max_values:]
            sparse = np.zeros_like(flat)
            sparse[keep] = flat[keep]
            delta = sparse.reshape(delta.shape)
        return np.clip(delta, -self.epsilon, self.epsilon)

    def generate_population(self, k):
        population = []
        for _ in range(k):
            delta = np.random.uniform(-self.epsilon, self.epsilon, size=self.image.shape).astype(np.float32)
            population.append(self.enforce_constraints(delta))
        return population

    def fitness(self, population):
        scores = []
        for delta in population:
            perturbed = self.project(self.image + delta)
            if self.predict(perturbed)[0] != self.original_prediction:
                scores.append(0.0)
                continue
            value = self.similarity(self.reference_map, self.explain(perturbed))
            scores.append(1.0 if np.isnan(value) else 1.0 - value)
        return scores

    def crossover(self, population, parents_idx, population_fitness, worst_individual, worst_fitness):
        parents = [population[idx] for idx in parents_idx]
        num_parents = len(parents)
        for i in range(0, num_parents, 2):
            if np.random.rand() <= self.pc and i + 1 < num_parents:
                child = self.enforce_constraints((parents[i] + parents[i + 1]) / 2.0)
                population, population_fitness, _, worst_individual, worst_fitness = self.check_eval_offspring(
                    [child], population, population_fitness)
        return population, population_fitness, parents_idx, worst_individual, worst_fitness

    def mutate(self, population, parents_idx, population_fitness, worst_individual, worst_fitness):
        pm = self.pm if self.pm is not None else 0.1
        offsprings = []
        for idx in parents_idx:
            delta = population[idx].copy()
            if np.random.rand() < 0.5:
                noise = np.random.normal(0, self.epsilon / 3, size=delta.shape)
                selected = np.random.rand(*delta.shape) < pm
                delta[selected] += noise[selected]
                delta = self.enforce_constraints(delta)
            offsprings.append(delta)
        return self.check_eval_offspring(offsprings, population, population_fitness)

    def check_eval_offspring(self, offsprings, population, population_fitness):
        scores = self.fitness(offsprings)
        sorted_indices = np.argsort(population_fitness)
        for i, score in enumerate(scores):
            if score > population_fitness[sorted_indices[i]]:
                population[sorted_indices[i]] = offsprings[i]
                population_fitness[sorted_indices[i]] = score
        return population, population_fitness, [], None, float("inf")
