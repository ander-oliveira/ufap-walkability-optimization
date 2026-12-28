"""Reference plans evaluated once using the full WQI."""
import numpy as np

from ..core.evaluation import objective_function


def random_allocation(ev, rng):
    space = ev.space
    k = int(rng.integers(space.capacity + 1))
    ev.evaluate(space.plan(rng.choice(space.slots, size=k, replace=False)), 'random')
    ev.stop = 'reference'


def lowest(ev, rng, type_order=None):
    """Priority by baseline WQI. Type order must be supplied by the study author."""
    space = ev.space
    names = space.state.candidate_dimensions
    if not type_order or sorted(type_order) != sorted(names):
        raise ValueError("LOWEST requires an explicit, complete type_order")
    baseline = objective_function(final_indicator_matrix=space.state.baseline_matrix)['iqc_values']
    rows = sorted(space.rows, key=lambda i: (baseline[i], space.state.h3_ids[i]))
    slots = [int(i) * len(names) + names.index(d) for i in rows for d in type_order]
    ev.evaluate(space.plan(slots[:space.capacity]), 'lowest')
    ev.stop = 'reference'


def coefficients(state):
    ix = state.candidate_to_indicator_indices
    ranges = np.ptp(state.baseline_matrix, axis=0)[ix]
    if (ranges <= 0).any():
        raise ValueError("Linear reference requires positive ranges for all installable dimensions")
    weights = objective_function(final_indicator_matrix=state.baseline_matrix)['critic_weights'][ix]
    reach = np.bincount(state.target_indices, weights=state.alpha_values, minlength=len(state.h3_ids))
    return reach[:, None] * (weights / ranges)


def linear(ev, rng):
    space = ev.space
    values = coefficients(space.state).ravel()[space.slots]
    order = np.argsort(-values, kind='stable')
    selected = space.slots[order[values[order] > 0][:space.capacity]]
    ev.evaluate(space.plan(selected), 'linear')
    ev.stop = 'reference'
