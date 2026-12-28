"""Binary UFAP plans use full cell rows and an explicit subset of eligible slots."""
from dataclasses import dataclass

import numpy as np

from .types import ObjectiveStateND


@dataclass(frozen=True)
class Space:
    state: ObjectiveStateND
    budget: int
    rows: np.ndarray
    slots: np.ndarray
    allowed: np.ndarray

    @classmethod
    def build(cls, state, budget, cells=None):
        if type(budget) is not int or budget < 0:
            raise ValueError("Budget must be a nonnegative integer")
        rows = np.unique(state.target_indices)
        if cells is not None:
            ids = [str(i) for i in cells]
            if len(set(ids)) != len(ids) or not set(ids) <= {state.h3_ids[i] for i in rows}:
                raise ValueError("Duplicate or unavailable candidate")
            rows = np.array(sorted(state.h3_to_index[i] for i in ids), dtype=int)
        allowed = np.zeros((len(state.h3_ids), len(state.candidate_dimensions)), dtype=bool)
        allowed[rows] = True
        return cls(state, budget, rows, np.flatnonzero(allowed), allowed)

    @property
    def capacity(self):
        return min(len(self.slots), self.budget)

    def empty(self):
        return np.zeros(self.allowed.shape, dtype=np.uint8)

    def plan(self, positions):
        plan = self.empty()
        positions = list(positions)
        if any(i < 0 or i >= plan.size for i in positions):
            raise ValueError('Position outside full matrix')
        plan.flat[positions] = 1
        return plan

    def validate(self, plan):
        x = np.asarray(plan)
        if x.shape != self.allowed.shape or not np.all((x == 0) | (x == 1)):
            raise ValueError("Invalid binary allocation shape or entries")
        if np.any(x[~self.allowed]) or np.count_nonzero(x) > self.budget:
            raise ValueError("Ineligible slot or exceeded budget")
        return x

    def items(self, plan):
        return [dict(h3_id=self.state.h3_ids[i], dimension=self.state.candidate_dimensions[j],
                     quantity=1) for i, j in np.argwhere(self.validate(plan))]

    def counts(self, plan):
        return dict(zip(self.state.candidate_dimensions, map(int, self.validate(plan).sum(axis=0))))
