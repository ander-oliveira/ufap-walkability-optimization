import numpy as np

from dataclasses import dataclass
from math import floor
from numpy.random import Generator

@dataclass
class Particle():
    """
    Represents a particle in the swarm, containing essential and auxiliary attributes.

    Attributes:
        x (set[int]): Selected POIs.
        objective (float): Value of the objective function.
        number (int): Number of selected POIs.
        pbest (set[int]): Best POIs found.
        pbest_obj (float): Value of the objective function for the best POIs.
    """
    
    x:         set[int]
    objective: float
    number:    int
    pbest:     set[int]
    pbest_obj: float

def scalar_multiplication(
    scalar: float,
    velocity: set[tuple[str, int]],
    rng: Generator
) -> set[tuple[str, int]]:
    """
    Multiplies a velocity by a scalar value.

    Selects `floor(scalar * |velocity|)` random elements from `velocity` and returns them.

    Args:
        scalar (float): Scaling factor in [0, 1].
        velocity (set[tuple[str, int]]): Set of (operator, POI) operations.
        rng (Generator): Random number generator.
    
    Returns:
        subset (set[tuple[str, int]]): Randomly sampled subset of the velocity.
    """

    # `scalar` is guaranteed to be in [0.0, 1.0] by the caller.
    if scalar < 0 or scalar > 1:
        return set()
    
    k = floor(scalar * len(velocity))
    
    samples = sorted(velocity)
    indexes = rng.choice(len(samples), size = k, replace = False)
    
    return {samples[i] for i in indexes}

def difference_in_positions(
    target: set[int],
    current: set[int]
) -> set[tuple[str, int]]:
    """
    Computes the velocity needed to transform `current` into `target`.

    Elements only in `target` become additions (`"+"`);
    elements only in `current` become removals (`"-"`).

    Args:
        target (set[int]): Desired position.
        current (set[int]): Position to be transformed.

    Returns:
        velocity (set[tuple[str, int]]): Set of (operator, POI) operations. 
    """
    
    additions = {("+", poi) for poi in target  - current}
    removals  = {("-", poi) for poi in current - target}
    return additions | removals

def number_of_elements(
    beta: float,
    positions: set[int],
    rng: Generator
) -> int:
    """
    Returns the number of elements to operate on in a velocity update step.

    Uses stochastic rounding on `beta`: the result is `floor(beta)` with a probability of `fractional part of beta` of rounding 
    up to `ceil(beta)`.

    The result is clamped to `len(set)`.

    Args:
        beta (float): Expected number of elements.
        set (set[int]): Set whose size serves as the upper bound.
        rng (Generator): Random number generator.
    
    Returns:
        n_elements (int): Number of elements to operate on.
    """
    
    count = floor(beta)
    if rng.random() < beta - count:
        count += 1
    
    length = len(positions)
    if count < length:
        return count
    return length

def removal_of_elements(
    consensus: set[int],
    n_to_remove: int,
    rng: Generator
) -> set[tuple[str, int]]:
    """
    Randomly selects `n_to_remove` POIs from the `consensus` to remove.
    
    Args:
        consensus (set[int]): POIs present in `x intersect pbest intersect gbest`.
        n_ro_remove (int): Number of POIs to remove.
        rng (Generator): Random number generator.
    
    Returns:
        removals (set[tuple[str, int]]): Removal operations for the selected POIs.
    """

    samples = sorted(consensus)
    indexes = rng.choice(len(samples), size = n_to_remove, replace = False)

    return {("-", samples[i]) for i in indexes}

def k_tournament_selection(candidates, n_to_add, k, particle, ev, rng):
    additions = set()
    remaining = sorted(candidates)
    running = ev.space.plan(particle.x)
    for _ in range(n_to_add):
        ev.check()
        indexes = rng.choice(len(remaining), size=min(k, len(remaining)), replace=False)
        best_poi, best_score = None, -np.inf
        for i in indexes:
            poi = remaining[i]
            running.flat[poi] = 1
            try:
                score = ev.evaluate(running, 'tournament')
            except ValueError:
                if int(running.sum()) <= ev.space.budget:
                    raise
                score = 0.0  # historical penalty, no full evaluation
            running.flat[poi] = 0
            if score > best_score:
                best_poi, best_score = poi, score
        additions.add(('+', best_poi))
        remaining.remove(best_poi)
        running.flat[best_poi] = 1
    return additions


def search(ev, rng, size=50, iterations=600, c1=.9297, c2=.2266, c3=1.3086,
           c4=2.1526, k=7, legacy_initial=False):
    if not (size > 0 and iterations >= 0 and 0 <= c1 <= 1 and 0 <= c2 <= 1
            and c3 >= 0 and c4 >= 0 and k > 0):
        raise ValueError("Invalid PSO parameters")
    space = ev.space
    universe = set(map(int, space.slots))
    swarm = []
    # Empty is a feasible swarm reference and counts against the same budget.
    gbest = set()
    gbest_obj = ev.evaluate(space.empty(), 'reference')

    def score(position, phase):
        try:
            return ev.evaluate(space.plan(position), phase)
        except ValueError:
            if len(position) <= space.budget:
                raise
            return 0.0

    for _ in range(size):
        if legacy_initial:
            x = {int(poi) for poi in space.slots if rng.random() <= .5}
        else:
            count = rng.integers(space.capacity + 1)
            x = set(map(int, rng.choice(space.slots, count, replace=False)))
        value = score(x, 'initial')
        swarm.append(Particle(x, value, len(x), x.copy(), value))
        if len(x) <= space.budget and value >= gbest_obj:
            gbest, gbest_obj = x.copy(), value

    for ev.iteration in range(1, iterations + 1):
        # Synchronous velocities use the same previous global best.
        for particle in swarm:
            ev.check()
            cognitive = scalar_multiplication(c1 * rng.random(),
                difference_in_positions(particle.pbest, particle.x), rng)
            social = scalar_multiplication(c2 * rng.random(),
                difference_in_positions(gbest, particle.x), rng)
            external = universe - (particle.x | particle.pbest | gbest)
            additions = k_tournament_selection(external,
                number_of_elements(c3 * rng.random(), external, rng), k, particle, ev, rng)
            consensus = particle.x & particle.pbest & gbest
            removals = removal_of_elements(consensus,
                number_of_elements(c4 * rng.random(), consensus, rng), rng)
            for op, poi in cognitive | social | additions | removals:
                if op == '+':
                    particle.x.add(poi)
                else:
                    particle.x.remove(poi)
            particle.number = len(particle.x)
            particle.objective = score(particle.x, 'movement')
        for particle in swarm:
            if particle.number > space.budget:
                continue
            if particle.objective >= particle.pbest_obj:
                particle.pbest = particle.x.copy()
                particle.pbest_obj = particle.objective
            if particle.objective >= gbest_obj:
                gbest = particle.x.copy()
                gbest_obj = particle.objective


def run_pso(context, mode=1, size=50, iterations=600, c1=.9297, c2=.2266,
            c3=1.3086, c4=2.1526, k=7, **parameters):
    from ..experiments import run_context
    return run_context(context, 'PSO', dict(size=size, iterations=iterations,
                       c1=c1, c2=c2, c3=c3, c4=c4, k=k, **parameters), mode)
