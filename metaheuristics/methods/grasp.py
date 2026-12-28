"""GRASP with fixed baseline weights and a range-adjusted greedy score."""
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from ..core.evaluation import _compute_critic_weights_numpy
from ..core.types import ObjectiveStateND
from .ils import local_search


@dataclass(frozen=True)
class _ConstructionSurrogate:
    """Precompiled constants for the fast greedy-randomized construction."""
    base_weights: np.ndarray                       # CRITIC weight per candidate dimension
    reach_row: np.ndarray                          # sum of alpha impact arriving at each site
    candidate_to_indicator_indices: np.ndarray     # candidate dim -> indicator column index
    origins_by_site: Dict[int, np.ndarray]          # site -> origin rows
    alphas_by_site: Dict[int, np.ndarray]           # site -> alpha per origin


def _build_construction_surrogate(objective_state: ObjectiveStateND) -> _ConstructionSurrogate:
    baseline = objective_state.baseline_matrix
    n_hex = baseline.shape[0]

    # CRITIC weights of the empty solution (every GRASP construction starts empty),
    # restricted to candidate dimensions. This is a fast NumPy computation, not an
    # objective evaluation, so it is not counted against max_evaluations.
    full_weights = _compute_critic_weights_numpy(baseline)
    base_weights = full_weights[objective_state.candidate_to_indicator_indices].astype(np.float64, copy=True)

    reach_row = np.zeros(n_hex, dtype=np.float64)
    np.add.at(reach_row, objective_state.target_indices, objective_state.alpha_values)

    # Group impact rows by facility site (pairs are already unique per source-target).
    order = np.argsort(objective_state.target_indices, kind="stable")
    sorted_sites = objective_state.target_indices[order]
    sorted_origins = objective_state.source_indices[order]
    sorted_alphas = objective_state.alpha_values[order]

    origins_by_site: Dict[int, np.ndarray] = {}
    alphas_by_site: Dict[int, np.ndarray] = {}
    if sorted_sites.size > 0:
        unique_sites, start_positions = np.unique(sorted_sites, return_index=True)
        boundaries = list(start_positions) + [sorted_sites.size]
        for i, site_row in enumerate(unique_sites):
            lo = int(boundaries[i])
            hi = int(boundaries[i + 1])
            origins_by_site[int(site_row)] = sorted_origins[lo:hi].astype(np.int64, copy=True)
            alphas_by_site[int(site_row)] = sorted_alphas[lo:hi].astype(np.float64, copy=True)

    return _ConstructionSurrogate(
        base_weights=base_weights,
        reach_row=reach_row,
        candidate_to_indicator_indices=objective_state.candidate_to_indicator_indices.astype(np.int64, copy=True),
        origins_by_site=origins_by_site,
        alphas_by_site=alphas_by_site,
    )


def _greedy_randomized_construction(objective_state: ObjectiveStateND,
                                    surrogate: _ConstructionSurrogate,
                                    random_generator: np.random.Generator,
                                    allowed_site_rows: np.ndarray,
                                    budget: int,
                                    alpha: float,
                                    range_epsilon: float,
                                    binary_allocation: bool = True, ev=None) -> Tuple[np.ndarray, float]:
    """Build one solution with the GRASP greedy randomized construction (Fig. 6).

    Returns the candidate matrix and the mean RCL size over the construction steps.
    """
    n_hex = objective_state.baseline_matrix.shape[0]
    n_dims = len(objective_state.candidate_dimensions)
    indicator_cols = surrogate.candidate_to_indicator_indices

    final_matrix = objective_state.baseline_matrix.copy()
    candidate_matrix = np.zeros((n_hex, n_dims), dtype=np.float64)

    allowed_rows = allowed_site_rows.astype(np.int64, copy=False)
    reach_allowed = surrogate.reach_row[allowed_rows]  # (n_allowed,)

    rcl_sizes: List[int] = []
    for _ in range(int(budget)):
        if ev is not None:
            ev.check()
        # Recompute ranges after each selected slot.
        sub_matrix = final_matrix[:, indicator_cols]
        col_min = sub_matrix.min(axis=0)
        col_max = sub_matrix.max(axis=0)
        col_range = col_max - col_min
        range_safe = np.where(col_range > range_epsilon, col_range, range_epsilon)
        col_factor = surrogate.base_weights / range_safe  # (n_dims,)

        # Separable surrogate greedy score over (allowed site row, dimension).
        score_grid = reach_allowed[:, None] * col_factor[None, :]  # (n_allowed, n_dims)

        if binary_allocation:
            # Only pairs without a new POI yet are candidates.
            available = candidate_matrix[allowed_rows, :] < 1.0
            if not available.any():
                raise ValueError("GRASP: no free (hexagon, dimension) pair left for binary allocation.")
            available_scores = score_grid[available]
            score_max = float(available_scores.max())
            score_min = float(available_scores.min())
        else:
            available = None
            score_max = float(score_grid.max())
            score_min = float(score_grid.min())
        if ev is not None:
            ev.counts['approximate'] += int(available.sum()) if binary_allocation else score_grid.size
            ev.counts['greedy_steps'] += 1
            ev.counts['score_products'] += int(score_grid.size)
        threshold = score_max - alpha * (score_max - score_min)
        rcl_mask = score_grid >= (threshold - 1e-15)
        if available is not None:
            rcl_mask &= available
        rcl_positions = np.argwhere(rcl_mask)
        rcl_sizes.append(int(rcl_positions.shape[0]))

        chosen = int(random_generator.integers(0, rcl_positions.shape[0]))
        local_row = int(rcl_positions[chosen, 0])
        dim_idx = int(rcl_positions[chosen, 1])
        site_row = int(allowed_rows[local_row])

        candidate_matrix[site_row, dim_idx] += 1.0
        origin_rows = surrogate.origins_by_site.get(site_row)
        if origin_rows is not None and origin_rows.size > 0:
            final_matrix[origin_rows, int(indicator_cols[dim_idx])] += surrogate.alphas_by_site[site_row]

    mean_rcl_size = float(np.mean(rcl_sizes)) if rcl_sizes else 0.0
    return candidate_matrix, mean_rcl_size


def search(ev, rng, iterations=500, max_no_improve=80, sample=64, steps=25,
           alpha_mode='random', alpha_fixed=.2, fixed=False, range_epsilon=1e-9, epsilon=1e-12):
    if min(iterations, max_no_improve, sample, steps) < 1 or range_epsilon <= 0:
        raise ValueError("Invalid GRASP parameters")
    if alpha_mode not in ('random', 'fixed') or not 0 <= alpha_fixed <= 1:
        raise ValueError("Invalid RCL rule")
    space = ev.space
    if fixed and space.capacity < space.budget:
        raise ValueError("Insufficient slots for fixed allocation")
    surrogate = _build_construction_surrogate(space.state)
    best, stale = -np.inf, 0
    for ev.iteration in range(1, iterations + 1):
        ev.check()
        alpha = rng.random() if alpha_mode == 'random' else alpha_fixed
        size = space.capacity if fixed else rng.integers(space.capacity + 1)
        with ev.measure('construction'):
            x, mean_rcl = _greedy_randomized_construction(
                space.state, surrogate, rng, space.rows, size, alpha, range_epsilon, True, ev)
        score = ev.evaluate(x, 'construction')
        _, score = local_search(ev, rng, x, score, sample, steps, fixed, epsilon)
        if score > best + epsilon:
            best, stale = score, 0
        else:
            stale += 1
            if stale >= max_no_improve:
                ev.stop = 'stagnation'
                break


def run_grasp(context, **parameters):
    from ..experiments import run_context
    return run_context(context, 'GRASP', parameters)
