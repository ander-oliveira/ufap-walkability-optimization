"""A complete small UFAP instance with asymmetric walking times."""
from itertools import combinations
import json

import numpy as np
import pandas as pd

from metaheuristics.core import (build_objective_state_nd, build_final_indicator_matrix_nd,
                                 objective_function, POI_DIMENSION_COLUMNS)
from metaheuristics.core.solution import Space
from .scenarios import scenarios


def instance():
    df = pd.DataFrame(dict(h3_id=['90','4','31'], latitude=0., longitude=0.,
                           S_saude=[0., 2., 1.], S_lazer=[1., 0., 1.]))
    travel = pd.DataFrame(dict(source_h3_id=['90','4','4'], target_h3_id=['4','90','4'],
                               time_min=[10., 5., 0.]))
    return Space.build(build_objective_state_nd(df, travel, POI_DIMENSION_COLUMNS), 2)


def enumerate_plans(space):
    if len(space.slots) > 16:
        raise ValueError("Exhaustion is restricted to small instances")
    scores = {}
    rows = []
    for k in range(space.capacity + 1):
        for comb in combinations(map(int, space.slots), k):
            plan = space.plan(comb)
            final = build_final_indicator_matrix_nd(plan, space.state)
            result = objective_function(final_indicator_matrix=final)
            scores[frozenset(comb)] = result['objective_value']
            rows.append(dict(slots=comb, allocation=space.items(plan), indicators=final.tolist(),
                             wqi=result['iqc_values'].tolist(), objective=result['objective_value'],
                             scenarios=scenarios(space.state.baseline_matrix, final)))
    examples = {}
    for a, value in scores.items():
        for i in map(int, space.slots):
            if i in a or len(a) >= space.capacity:
                continue
            gain = scores[a | {i}] - value
            if gain < -1e-12:
                examples.setdefault('decrease', dict(A=sorted(a), i=i, gain=gain))
            if len(a) + 2 > space.capacity:
                continue
            for j in map(int, space.slots):
                if j in a or i == j:
                    continue
                gain2 = scores[a | {i, j}] - scores[a | {j}]
                example = dict(A=sorted(a), i=i, j=j, gain=gain, gain_with_j=gain2)
                if gain2 > gain + 1e-12:
                    examples.setdefault('submodularity_violation', example)
                if abs(gain2 - gain) > 1e-12:
                    examples.setdefault('additive_separability_violation', example)
    return dict(cells=space.state.h3_ids, dimensions=space.state.candidate_dimensions,
                alpha=space.state.impact.tolist(), budget=space.budget, plans=rows,
                optimum=max(scores.values()), fixed_optimum=max(v for s,v in scores.items()
                if len(s) == space.capacity), examples=examples)


if __name__ == '__main__':
    print(json.dumps(enumerate_plans(instance()), indent=2))
