"""Exploratory area-level contrasts. No seed-level pairing across algorithms."""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats

from .ea_stats import adjust_NxN


def grouped(frame):
    methods = ['ILS', 'GRASP', 'BRKGA', 'PSO']
    subset = frame[frame.method.isin(methods)]
    rows, effects = [], []
    for budget, group in subset.groupby('budget'):
        by_profile = group.groupby(['area','profile','method']).rpd.mean().unstack()
        sets = group.groupby('area').profile.apply(lambda x: tuple(sorted(x.unique())))
        if (len(sets) < 2 or sets.nunique() != 1 or set(by_profile) != set(methods)
                or by_profile.isna().any().any()):
            continue
        areas = by_profile[methods].groupby(level='area').mean()
        n, k = areas.shape
        if (areas.nunique(axis=1) == 1).all():
            chi, prob = 0., 1.
        else:
            chi, prob = stats.friedmanchisquare(*areas.values.T)
        den = n * (k-1) - chi
        f = (n-1)*chi/den if den > 1e-12 else np.inf
        rows.append(dict(budget=budget, areas=n, friedman=chi, p_chi2=prob, iman_davenport=f,
                         p_F=stats.f.sf(f, k-1, (k-1)*(n-1)), exploratory=True))
        comparisons, p = {}, {}
        for i, j in combinations(range(k), 2):
            d = areas.iloc[:,i] - areas.iloc[:,j]
            wins, losses = int((d < 0).sum()), int((d > 0).sum())
            m = wins + losses
            p[i,j] = stats.binomtest(wins, m, .5).pvalue if m else 1.
            comparisons[i,j] = dict(budget=budget, first=methods[i], second=methods[j], areas=n,
                                    wins=wins, losses=losses, ties=n-m, median_rpd_difference=d.median(),
                                    net_win_fraction=(wins-losses)/n, p_sign=p[i,j])
        holm = adjust_NxN(p, k)['holm']
        effects.extend(dict(row, p_holm=holm[key]) for key, row in comparisons.items())
    return pd.DataFrame(rows), pd.DataFrame(effects)


def describe(frame):
    rng = np.random.default_rng(234)
    records = []
    for keys, g in frame.groupby(['area','profile','budget','method']):
        x = g.best_wqi.to_numpy()
        lo, hi = (np.quantile(rng.choice(x, (2000, len(x))).mean(axis=1), [.025, .975])
                  if len(x) > 1 else (np.nan, np.nan))
        records.append(dict(zip(['area','profile','budget','method'], keys),
            n=len(x), mean=x.mean(), median=np.median(x), sd=g.best_wqi.std(),
            iqr=np.ptp(np.quantile(x,[.25,.75])), minimum=x.min(), maximum=x.max(),
            ci_low=lo, ci_high=hi, mean_rpd=g.rpd.mean(), mean_gain=g.gain.mean(),
            mean_relative_gain=g.relative_gain.mean(), mean_used=g.quantity.mean(),
            mean_gain_per_facility=g.gain_per_facility.mean(), hit_rate=g.hit.mean(),
            mean_evaluations=g.evaluations.mean(), mean_seconds=g.search_s.mean()))
    return pd.DataFrame(records)


def target(curve, threshold, n, seconds):
    hits = curve[curve.best_wqi >= threshold - 1e-12]
    if hits.empty:
        return dict(hit=False, hit_eval=None, hit_time=None, censor_eval=n, censor_time=seconds)
    return dict(hit=True, hit_eval=int(hits.evaluations.iloc[0]), hit_time=hits.seconds.iloc[0],
                censor_eval=None, censor_time=None)


def profiles(frame):
    result = []
    for budget, g in frame.groupby('budget'):
        # Failures rank as infinity. The upper median needs at least half plus one hits.
        values = g.assign(cost=g.hit_eval.fillna(np.inf)).groupby(['area','profile','method']).cost
        perf = values.apply(lambda x: np.sort(x)[len(x)//2]).unstack()
        best = perf.min(axis=1).replace(np.inf, np.nan)
        ratios = perf.div(best, axis=0)
        for method, r in ratios.items():
            for tau in np.geomspace(1, 128, 50):
                result.append(dict(budget=budget, method=method, ratio=tau, fraction=(r <= tau).mean()))
    return pd.DataFrame(result)
