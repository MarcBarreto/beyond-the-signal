from abc import ABC, abstractmethod

import numpy as np


class GeneticAlgorithm(ABC):
    def __init__(self, num_iterations, num_individuals, select=2, pc=0.7, pm=None, thresh=None, cf=0.001,
                 patience=10):
        self.num_iterations = num_iterations
        self.num_individuals = num_individuals
        self.select = select
        self.pc = pc
        self.pm = pm
        self.thresh = num_iterations // 2 if thresh is None else thresh
        self.cf = cf
        self.patience = patience
        self.history = {}

    def run(self):
        best_per_iteration = []
        mean_per_iteration = []
        early_stopping = 0
        best_fitness = float("-inf")
        best_individual = None
        worst_fitness = float("inf")
        worst_individual = None

        population = self.generate_population(self.num_individuals)
        population_fitness = self.fitness(population)

        iteration = 0
        for iteration in range(1, self.num_iterations + 1):
            parents_idx = self.get_parents_idx(population_fitness, self.select)

            population, population_fitness, offsprings_idx, worst_individual, worst_fitness = self.crossover(
                population, parents_idx, population_fitness, worst_individual, worst_fitness)

            population, population_fitness, _, worst_individual, worst_fitness = self.mutate(
                population, offsprings_idx, population_fitness, worst_individual, worst_fitness)

            population, population_fitness = self.filter(population, population_fitness)

            new_fitness, _, idx = self.get_max(population_fitness)

            if iteration >= self.thresh:
                if new_fitness - best_fitness < self.cf:
                    early_stopping += 1
                else:
                    early_stopping = 0

                if early_stopping >= self.patience:
                    best_fitness = new_fitness
                    break

            best_fitness = new_fitness
            best_individual = population[idx]
            best_per_iteration.append(best_fitness)
            mean_per_iteration.append(sum(population_fitness) / len(population))

        self.history = {"last_iteration": iteration, "best_fitness": best_fitness,
                        "best_per_iteration": best_per_iteration, "mean_per_iteration": mean_per_iteration}
        return best_fitness, best_individual, worst_fitness, worst_individual

    @abstractmethod
    def generate_population(self, k):
        pass

    @abstractmethod
    def fitness(self, population):
        pass

    @abstractmethod
    def crossover(self, population, parents_idx, population_fitness, worst_individual, worst_fitness):
        pass

    @abstractmethod
    def mutate(self, population, parents_idx, population_fitness, worst_individual, worst_fitness):
        pass

    def filter(self, population, population_fitness):
        return population, population_fitness

    @staticmethod
    def get_parents_idx(scores, num_parents):
        return np.argsort(scores)[::-1][:num_parents]

    @staticmethod
    def get_max(population_fitness):
        best = -np.inf
        best_idx = 0
        count_best = 0
        for idx, value in enumerate(population_fitness):
            if value > best:
                best = value
                best_idx = idx
            if value == 1.0:
                count_best += 1
        return best, count_best, best_idx
