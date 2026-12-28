"""Post-hoc sensitivity and spatial distributions on the same stored plan."""
import numpy as np

from metaheuristics.core.evaluation import objective_function


def scenarios(base, final):
    """A/B/C/D cross adaptive/fixed weights and adaptive/fixed scaling."""
    fixed = objective_function(final_indicator_matrix=base)['critic_weights']
    adaptive = objective_function(final_indicator_matrix=final)['critic_weights']
    result = {}
    for name, scale, weights in [('A', final, adaptive), ('B', final, fixed),
                                 ('C', base, adaptive), ('D', base, fixed)]:
        width = np.ptp(scale, axis=0)
        normalized = np.divide(final - scale.min(axis=0), width,
                               out=np.full_like(final, .5, dtype=float), where=width > 0)
        values = np.round(normalized @ weights, 4)
        result[name] = dict(wqi=float(values.sum()), outside=int(((normalized < 0) | (normalized > 1)).sum()),
                            weights=weights.tolist(), minimum=scale.min(axis=0).tolist(),
                            maximum=scale.max(axis=0).tolist())
    return result


def spatial(initial, after, plan):
    totals = plan.sum(axis=1)
    quantity = totals.sum()
    delta = after - initial
    low = initial <= np.quantile(initial, .25)
    return dict(cells_used=int((totals > 0).sum()),
                hhi=float(np.square(totals / quantity).sum()) if quantity else None,
                benefited=float(np.mean(delta > 0)), decreased=float(np.mean(delta < 0)),
                unchanged=float(np.mean(delta == 0)), lower_quartile_gain=float(delta[low].mean()),
                p10=float(np.quantile(delta, .1)), median_cell_gain=float(np.median(delta)),
                p90=float(np.quantile(delta, .9)))
