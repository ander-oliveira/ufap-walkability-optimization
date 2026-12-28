"""ILS with sampled first improvement and adaptive block perturbations."""
from typing import Optional, Tuple

import numpy as np


def _sample_feasible_relocation_move(candidate_matrix: np.ndarray,
                                     random_generator: np.random.Generator,
                                     allowed_source_rows: np.ndarray,
                                     preserve_dimension: bool = False,
                                     binary_allocation: bool = False) -> Optional[Tuple[int, int, int, int]]:
    if allowed_source_rows.size == 0:
        return None

    source_positions = np.argwhere(candidate_matrix[allowed_source_rows, :] > 0)
    if source_positions.size == 0:
        return None

    n_cols = candidate_matrix.shape[1]
    n_allowed_rows = int(allowed_source_rows.shape[0])
    for _ in range(12):
        source_idx = int(random_generator.integers(0, len(source_positions)))
        source_row_local, source_col = source_positions[source_idx]
        source_row = int(allowed_source_rows[int(source_row_local)])
        target_row = int(allowed_source_rows[int(random_generator.integers(0, n_allowed_rows))])
        target_col = int(source_col) if preserve_dimension else int(random_generator.integers(0, n_cols))
        if source_row == target_row and source_col == target_col:
            continue
        if binary_allocation and candidate_matrix[target_row, target_col] >= 1.0:
            continue  # target pair already has a new facility
        return int(source_row), int(source_col), target_row, target_col
    return None


def _apply_relocation_move(candidate_matrix: np.ndarray,
                           source_row: int,
                           source_col: int,
                           target_row: int,
                           target_col: int) -> None:
    candidate_matrix[source_row, source_col] -= 1
    candidate_matrix[target_row, target_col] += 1


def _apply_dimension_preserving_block_perturbation(candidate_matrix: np.ndarray,
                                                    random_generator: np.random.Generator,
                                                    perturbation_strength: int,
                                                    allowed_source_rows: np.ndarray,
                                                    block_size: int = 2,
                                                    binary_allocation: bool = False) -> int:
    n_blocks = max(0, int(perturbation_strength))
    block_moves = max(1, int(block_size))
    applied_moves = 0
    last_move: Optional[Tuple[int, int, int, int]] = None

    for _ in range(n_blocks):
        block_applied = 0
        block_attempts_limit = max(12, block_moves * 12)
        block_attempts = 0
        while block_applied < block_moves and block_attempts < block_attempts_limit:
            block_attempts += 1
            relocation_move = _sample_feasible_relocation_move(
                candidate_matrix=candidate_matrix,
                random_generator=random_generator,
                allowed_source_rows=allowed_source_rows,
                preserve_dimension=True,
                binary_allocation=binary_allocation,
            )
            if relocation_move is None:
                break

            source_row, source_col, target_row, target_col = relocation_move
            # Avoid trivial immediate inverse move inside the perturbation block.
            if (
                last_move is not None
                and source_row == last_move[2]
                and target_row == last_move[0]
                and source_col == last_move[1]
                and target_col == last_move[3]
            ):
                continue

            _apply_relocation_move(candidate_matrix, source_row, source_col, target_row, target_col)
            applied_moves += 1
            block_applied += 1
            last_move = relocation_move

        if block_applied == 0:
            break

    return applied_moves


def move(x, space, rng, fixed=False):
    """Sample a feasible neighbour. Only the historical option locks type totals."""
    if fixed:
        change = _sample_feasible_relocation_move(x, rng, space.rows, True, True)
        if change is None:
            return False
        _apply_relocation_move(x, *change)
        return True
    slots = space.slots
    used = x.ravel()[slots].astype(bool)
    occupied, free = slots[used], slots[~used]
    choices = []
    if len(occupied) < space.capacity:
        choices.append('insert')
    if len(occupied):
        choices.append('remove')
        if len(free):
            choices.append('relocate')
    if not choices:
        return False
    operation = rng.choice(choices)
    if operation != 'insert':
        x.flat[rng.choice(occupied)] = 0
    if operation != 'remove':
        # The new slot may also change the type at the same cell.
        x.flat[rng.choice(free)] = 1
    return True


def local_search(ev, rng, x, value, sample, steps, fixed, epsilon):
    with ev.measure('local_search'):
        for _ in range(steps):
            for _ in range(sample):
                ev.check()
                trial = x.copy()
                if not move(trial, ev.space, rng, fixed):
                    return x, value
                score = ev.evaluate(trial, 'local')
                if score > value + epsilon:
                    x, value = trial, score
                    break
            else:
                break
    return x, value


def search(ev, rng, iterations=500, max_no_improve=80, sample=64, steps=25,
           strength=5, block=2, adaptive=True, adapt_every=10, fixed=False,
           epsilon=1e-12, minimum=1, maximum=None):
    space = ev.space
    if min(iterations, max_no_improve, sample, steps, strength, block, adapt_every, minimum) < 1:
        raise ValueError('Invalid ILS parameters')
    if fixed and space.capacity < space.budget:
        raise ValueError('Insufficient slots for fixed allocation')
    size = space.capacity if fixed else rng.integers(space.capacity + 1)
    x = space.plan(rng.choice(space.slots, size=size, replace=False))
    value = ev.evaluate(x, 'initial')
    x, value = local_search(ev, rng, x, value, sample, steps, fixed, epsilon)
    ceiling = min(space.capacity, maximum if maximum is not None else space.capacity)
    base = min(max(minimum, strength), ceiling)
    current, stale = base, 0
    for ev.iteration in range(1, iterations + 1):
        ev.check()
        trial = x.copy()
        with ev.measure('perturbation'):
            if fixed:
                _apply_dimension_preserving_block_perturbation(trial, rng, current, space.rows, block, True)
            else:
                for _ in range(current * block):
                    move(trial, space, rng)
        score = ev.evaluate(trial, 'perturbation')
        trial, score = local_search(ev, rng, trial, score, sample, steps, fixed, epsilon)
        if score > value + epsilon:
            x, value = trial, score
            current, stale = base, 0
        else:
            stale += 1
            if adaptive and stale % adapt_every == 0:
                current = min(current + 1, ceiling)
            if stale >= max_no_improve:
                ev.stop = 'stagnation'
                break


def run_ils(context, **parameters):
    from ..experiments import run_context
    return run_context(context, 'ILS', parameters)
