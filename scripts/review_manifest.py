"""Build an audit index and exact examples from local files and validated pilots."""
from pathlib import Path
from collections import Counter
import hashlib
import json

import numpy as np
import pandas as pd

from experimental_analysis.enumeration import enumerate_plans, instance
from experimental_analysis.report import validated
from metaheuristics.experiments import inputs, read, write, load_space


def file_hash(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    out = Path('reports')
    out.mkdir(exist_ok=True)
    write(out / 'enumeration.json', enumerate_plans(instance()))
    datasets = []
    for path in sorted(Path('data/location').rglob('*_walkability_index_*.csv')):
        area, profile = path.parts[2:4]
        state, _, files = inputs(area,profile)
        matrix = state.impact
        datasets.append(dict(area=area, profile=profile, files=files, directory=path.parent.as_posix(),
              cells=len(state.h3_ids), capacity=len(np.unique(state.target_indices))*len(state.candidate_dimensions),
              one_way_positive=int(((matrix>0)&(matrix.T==0)).sum()), pairs=len(state.alpha_values),
              asymmetric_both=int(((matrix>0)&(matrix.T>0)&(matrix!=matrix.T)).sum()//2)))
    pilots = []
    for root in sorted(Path('experiments').glob('pilot-*')):
        if not (root / 'manifest.json').exists():
            continue
        records = validated(root)
        pilots.append(dict(id=root.name, manifest=(root/'manifest.json').as_posix(),
              manifest_sha256=file_hash(root/'manifest.json'), config=read(root/'configuration.json'),
              environment=read(root/'environment.json'), verified=len(records),
              evaluations=sum(r['counts']['evaluations'] for r in records),
              terminations=Counter(r['stop'] for r in records),
              run_bytes=sum(p.stat().st_size for p in (root/'runs').rglob('*') if p.is_file()),
              summaries={r['run_id']:file_hash(root/'runs'/r['run_id']/'summary.json') for r in records}))
    load_space.cache_clear()
    files = [Path('seeds.txt'), Path('results.zip'), Path('data/csv/locations.csv'), *Path('data/dem').glob('*.tif')]
    write(Path('EXPERIMENT_MANIFEST.json'), dict(approved=False, spatial_discretization='Hexagonal mesh',
        technology='H3 resolution 9', distance_m=2000, walking_limit_min=20,
        acquisition_date=None, source='Local snapshot. Collection date and raw POIs unavailable.',
        inputs={p.as_posix():file_hash(p) for p in files}, instances=datasets, pilots=pilots,
        configurations={p.as_posix():file_hash(p) for p in sorted(Path('configs').glob('*.json'))}))
    print(len(datasets), 'instances,', sum(p['verified'] for p in pilots), 'verified runs,',
          sum(p['evaluations'] for p in pilots), 'full evaluations')


if __name__ == '__main__':
    main()
