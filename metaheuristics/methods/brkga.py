"""Random keys, one elite and one non-elite parent, plus fresh mutants."""
from dataclasses import dataclass
from math import floor

import numpy as np


@dataclass
class Solution:
    genes: np.ndarray
    objective: float


def decode(genes, space, fixed=False):
    keys = genes if fixed else genes[:-1]
    if len(keys) != len(space.slots):
        raise ValueError('Wrong number of random keys')
    k = space.capacity if fixed else min(space.capacity, int(genes[-1] * (space.capacity + 1)))
    if not k:
        return space.empty()
    # Keep the original argsort convention including ties, vectorize the scatter.
    return space.plan(space.slots[np.argsort(keys)[-k:]])


def search(ev, rng, size=100, iterations=600, elite_size=.15, mutant_size=.10,
           inheritance=.50, fixed=False, legacy_parents=False):
    elite = floor(size * elite_size)
    normal = size - floor(size * mutant_size)
    if not (0 < elite < normal <= size and 0 <= inheritance <= 1 and iterations >= 0):
        raise ValueError('Invalid BRKGA population or inheritance')
    if fixed and ev.space.capacity < ev.space.budget:
        raise ValueError('Insufficient slots for fixed allocation')
    universe = len(ev.space.slots) + int(not fixed)

    def individual(phase, genes=None):
        ev.check()
        if genes is None:
            with ev.measure('random_keys'):
                genes = rng.random(universe)
        with ev.measure('decode'):
            x = decode(genes, ev.space, fixed)
        return Solution(genes, ev.evaluate(x, phase))

    def rank(population):
        with ev.measure('sort'):
            population.sort(key=lambda x: x.objective, reverse=True)

    with ev.measure('initialization'):
        population = [individual('initial') for _ in range(size)]
        rank(population)
    for ev.iteration in range(1, iterations + 1):
        ev.check()
        with ev.measure('copy_elite'):
            # Offspring always own new arrays, so elites can keep their genes.
            next_population = population[:elite]
        for _ in range(elite, normal):
            ev.check()
            with ev.measure('crossover'):
                parent1 = rng.integers(0, elite)
                parent2 = rng.integers(elite, normal if legacy_parents else size)
                mask = rng.random(universe) <= inheritance
                child = np.where(mask, population[parent1].genes, population[parent2].genes)
            next_population.append(individual('child', child))
        for _ in range(normal, size):
            next_population.append(individual('mutant'))
        with ev.measure('update_population'):
            population = next_population
        rank(population)


def run_brkga(context, mode=1, size=100, iterations=600, elite_size=.15,
              mutant_size=.10, inheritance=.50, **parameters):
    from ..experiments import run_context
    return run_context(context, 'BRKGA', dict(size=size, iterations=iterations, elite_size=elite_size,
                       mutant_size=mutant_size, inheritance=inheritance, **parameters), mode)
