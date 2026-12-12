import numpy as np

from .regions import create_box_mask, create_point_mask, get_box_coordinates, mutate_point_coordinate


class RegionSearch:
    def __init__(self, scorer, mode="min", num_iterations=1000, num_individuals=50, select=10, pc=0.7, pm=None,
                 delta=5, shape=(158, 158), thresh=None, cf=0.001, patience=10):
        if mode not in ("max", "min"):
            raise ValueError("mode must be 'max' or 'min'")
        self.scorer = scorer
        self.sign = 1.0 if mode == "max" else -1.0
        self.num_iterations = num_iterations
        self.num_individuals = num_individuals
        self.select = select
        self.pc = pc
        self.pm = pm
        self.delta = delta
        self.shape = shape
        self.thresh = num_iterations // 2 if thresh is None else thresh
        self.cf = cf
        self.patience = patience
        self.height, self.width = scorer.size

    def constraint(self, individual):
        target = (self.shape[0] + 1) * (self.shape[1] + 1)
        return 2 * target // 3 <= individual.sum() <= target

    def raw_score(self, masks):
        return np.atleast_1d(np.asarray(self.scorer.score_masks(masks), dtype=float))

    def fitness(self, masks):
        return self.sign * self.raw_score(masks)

    def generate_population(self, k):
        population = []
        for _ in range(k):
            x1, y1 = np.random.randint(0, self.width), np.random.randint(0, self.height)
            shape_w = np.random.randint(self.shape[1] // 2, self.shape[1])
            shape_h = np.random.randint(self.shape[0] // 2, self.shape[0])
            population.append(create_point_mask((y1, x1), (shape_h, shape_w), (self.height, self.width)))
        return population

    def replace_worst(self, offsprings, population, population_fitness):
        order = np.argsort(population_fitness)[::-1]
        position = len(population_fitness) - 1
        scores = self.fitness(offsprings)
        for j, child in enumerate(offsprings):
            k = order[position]
            if scores[j] > population_fitness[k]:
                population[k], population_fitness[k] = child, scores[j]
                position -= 1
        return population, population_fitness

    def crossover(self, population, population_fitness, parents_idx):
        parents = [population[i] for i in parents_idx]
        size = (self.height, self.width)
        for i in range(0, len(parents), 2):
            if np.random.rand() <= self.pc and i + 1 < len(parents):
                a, b = get_box_coordinates(parents[i]), get_box_coordinates(parents[i + 1])
                child1 = create_box_mask([a[0], a[1], b[2], b[3]], size=size)
                child2 = create_box_mask([b[0], b[1], a[2], a[3]], size=size)
                population, population_fitness = self.replace_worst([child1, child2], population,
                                                                    population_fitness)
        return population, population_fitness

    def mutate(self, population, population_fitness, parents_idx):
        pm = self.pm or 1 / 4
        size = (self.height, self.width)
        offsprings = []
        for i in parents_idx:
            coords = list(get_box_coordinates(population[i]))
            for j in range(4):
                if np.random.rand() <= pm:
                    coords[j] = mutate_point_coordinate(coords[j], self.delta, 0, self.width if j % 2 else self.height)
            offsprings.append(create_box_mask(coords, size=size))
        return self.replace_worst(offsprings, population, population_fitness)

    def filter(self, population, population_fitness):
        keep = [i for i, individual in enumerate(population) if self.constraint(individual)]
        population, population_fitness = [population[i] for i in keep], np.asarray(population_fitness)[keep]
        k = self.num_individuals - len(population)
        if k > 0:
            new_population = self.generate_population(k)
            population = population + new_population
            population_fitness = np.concatenate([population_fitness, self.fitness(new_population)])
        return population, population_fitness

    def search(self):
        population = self.generate_population(self.num_individuals)
        population_fitness = self.fitness(population)
        best_fitness, best_mask, stall, iteration = -np.inf, None, 0, 0
        for iteration in range(1, self.num_iterations + 1):
            parents_idx = list(np.argsort(population_fitness)[::-1][:self.select])
            population, population_fitness = self.crossover(population, population_fitness, parents_idx)
            population, population_fitness = self.mutate(population, population_fitness, parents_idx)
            population, population_fitness = self.filter(population, population_fitness)
            k = int(np.argmax(population_fitness))
            new_fitness = population_fitness[k]
            if iteration >= self.thresh:
                stall = stall + 1 if new_fitness - best_fitness < self.cf else 0
                if stall >= self.patience:
                    break
            best_fitness, best_mask = new_fitness, population[k]
        valid = [i for i, individual in enumerate(population) if self.constraint(individual)]
        k = max(valid, key=lambda i: population_fitness[i])
        if best_mask is None or not self.constraint(best_mask) or population_fitness[k] > best_fitness:
            best_fitness, best_mask = population_fitness[k], population[k]
        score = float(self.raw_score([best_mask])[0])
        return score, np.asarray(best_mask, bool), iteration
