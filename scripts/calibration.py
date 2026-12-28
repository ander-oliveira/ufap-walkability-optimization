"""Expand proposed within-method grids and summarize approved tuning runs only."""
import argparse
from pathlib import Path

import pandas as pd
from metaheuristics.experiments import read, run, write
from experimental_analysis.report import validated


def expand(cfg):
    if {a for a,p in cfg['instances']} & set(cfg['test_areas']):
        raise ValueError("Training and test areas overlap")
    for method, candidates in cfg['candidates'].items():
        for index, params in enumerate(candidates):
            yield dict(id=f"{cfg['id']}-{method}-{index}", stage=cfg['stage'],
                       methods=[method], instances=cfg['instances'], seeds=cfg['seeds'],
                       budgets=cfg['budgets'], limit=cfg['limit'], parameters={method:params})


def choose(records):
    df = pd.DataFrame(records)
    best = df.groupby(['method','area','profile','budget']).best_wqi.transform('max')
    if (best <= 0).any():
        raise ValueError('Undefined calibration RPD')
    df['rpd'] = 100 * (best-df.best_wqi)/best
    scores = df.groupby(['method','candidate','area']).rpd.mean().groupby(level=[0,1]).mean()
    return {method:int(group.droplevel(0).idxmin()) for method,group in scores.groupby(level=0)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/calibration.json')
    parser.add_argument('--approved', action='store_true')
    parser.add_argument('--workers', type=int)
    args = parser.parse_args()
    cfg = read(args.config)
    designs = list(expand(cfg))
    print(len(designs), 'candidate settings')
    if not args.approved:
        return
    records = []
    for design in designs:
        run(design, args.workers)
        for row in validated(Path('experiments') / design['id']):
            records.append(dict(candidate=int(design['id'].split('-')[-1]), **row))
    selected = choose(records)
    write(Path('experiments') / (cfg['id']+'-selection.json'), dict(
          protocol=cfg, selected={m:cfg['candidates'][m][i] for m,i in selected.items()},
          experiments=[d['id'] for d in designs]))


if __name__ == '__main__':
    main()
