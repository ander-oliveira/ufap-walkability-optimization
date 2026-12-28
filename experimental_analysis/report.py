"""Regenerate CEUS tables and figures from a single validated manifest."""
import argparse
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from metaheuristics.core.evaluation import objective_function
from metaheuristics.storage import (digest, load_space, read, signature, solution_from_file,
                                    verify, write)
from .inference import describe, grouped, profiles, target
from .scenarios import scenarios, spatial

MAP_SELECTION = 'best_wqi'


def validated(root):
    manifest = read(root / 'manifest.json')
    cfg = read(root / 'configuration.json')
    design = manifest['design']
    if design['configuration'] != cfg:
        raise ValueError("Configuration mismatch")
    expected = {f'{a}/{p}/B{b}/{m}/{s}' for (a,p), b, m in
                product(cfg['instances'], cfg['budgets'], cfg['methods'])
                for s in (['deterministic'] if m in ('LOWEST','LINEAR') else cfg['seeds'])}
    ids = [job['run_id'] for job in manifest['runs']]
    actual = {path.relative_to(root / 'runs').as_posix()
              for path in (root / 'runs').glob('*/*/*/*/*') if not path.name.startswith('.')}
    if set(ids) != expected or len(ids) != len(expected) or actual != expected:
        raise ValueError("Missing, duplicate or unexpected run")
    for key, inst in manifest['instances'].items():
        for name, sha in inst['arrays'].items():
            if digest((root / 'inputs' / key / name).read_bytes()) != sha:
                raise ValueError('Corrupt input snapshot')
    records = []
    for task in manifest['runs']:
        key = task['area'] + '/' + task['profile']
        suffix = str(task['seed']) if task['seed'] is not None else 'deterministic'
        if (task['protocol'] != signature(design) or task['code'] != design['code']
                or task['data'] != signature(manifest['instances'][key])
                or task['run_id'] != f"{key}/B{task['budget']}/{task['method']}/{suffix}"
                or task['parameters'] != design['parameters'][task['method']]
                or task['limit'] != cfg['limit'] or task['seconds'] != cfg.get('seconds')):
            raise ValueError('Inconsistent protocol')
        space = load_space(root / 'inputs' / key, task['budget'])
        folder = root / 'runs' / task['run_id']
        records.append(verify(folder, task, space))
    return records


def save_figure(fig, stem):
    for suffix in ('pdf', 'svg', 'png'):
        fig.savefig(stem.with_suffix('.' + suffix), bbox_inches='tight', dpi=320)
    plt.close(fig)


def figures(table, curves, ratios, out, stage):
    for budget, group in table.groupby('budget'):
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout='constrained')
        fig.suptitle(f'{stage}  /  B = {budget}  /  {group.area.nunique()} study area(s)', x=.05, ha='left')
        for method, m in group.groupby('method'):
            label = method.title() if method in ('RANDOM', 'LINEAR', 'LOWEST') else method
            values = np.sort(m.rpd)
            axes[0,0].step(values, np.arange(1, len(m)+1)/len(m), where='post', label=label, marker='.')
            prof = ratios[(ratios.budget == budget) & (ratios.method == method)]
            axes[0,1].step(prof.ratio, prof.fraction, where='post', label=label)
            axes[1,1].scatter(m.search_s, m.evaluations, label=label, alpha=.7)
            c = curves[(curves.budget == budget) & (curves.method == method)]
            t = c.groupby('checkpoint').rpd.mean()
            axes[1,0].plot(t.index, t, label=label)
        for ax, (xlabel,ylabel) in zip(axes.flat, [('RPD (%)','Cumulative fraction'),
                ('Evaluation ratio to fastest target hit','Fraction of instances'),
                ('Completed evaluations','Mean RPD (%)'), ('Search time (s)','Full evaluations')]):
            ax.set(xlabel=xlabel, ylabel=ylabel)
            ax.grid(alpha=.2)
            ax.spines[['right','top']].set_visible(False)
        axes[0,1].set_xscale('log', base=2)
        axes[1,0].set_xscale('log')
        axes[0,0].legend(fontsize=8)
        save_figure(fig, out / f'performance_B{budget}')
    if table.budget.nunique() > 1:
        fig, ax = plt.subplots(figsize=(7,4))
        for method,g in table.groupby('method'):
            means = g.groupby('budget').relative_gain.mean()
            ax.plot(means.index, means, marker='o', label=method)
        ax.set(title=stage, xlabel='Facility limit', ylabel='Mean WQI gain (%)')
        ax.legend()
        save_figure(fig, out / 'sensitivity')


def generate(root, out, maps=False, existing=None, checkpoints=(10000,30000,50000,100000)):
    root, out = Path(root), Path(out)
    with threadpool_limits(limits=1):
        records = validated(root)
    cfg = read(root / 'configuration.json')
    stage = 'Pilot study' if cfg.get('stage') == 'pilot' else cfg['id']
    bks = {}
    for r in records:
        key = r['area'], r['profile'], r['budget']
        bks[key] = max(r['best_wqi'], bks.get(key, -np.inf))
    rows, curves, spatial_rows, scenarios_rows, allocation_rows, supply = [], [], [], [], [], []
    for r in records:
        area, profile, b = key = r['area'], r['profile'], r['budget']
        best = bks[key]
        folder = root / 'runs' / r['run_id']
        space = load_space(root / 'inputs' / area / profile, b)
        plan = solution_from_file(folder / 'allocation.csv', space)
        table = pd.read_csv(folder / 'final_indicators.csv', float_precision='round_trip')
        base = space.state.baseline_matrix
        initial = objective_function(final_indicator_matrix=base)['iqc_values']
        if not np.isclose(initial.sum(), r['baseline'], rtol=0, atol=1e-10):
            raise ValueError("Initial WQI mismatch")
        header = {k: r[k] for k in ('run_id','area','profile','method','budget','seed')}
        final = table[space.state.indicator_columns].to_numpy(float)
        for name, data in scenarios(base, final).items():
            scenarios_rows.append(dict(**header, scenario=name, **data))
        for j,d in enumerate(space.state.indicator_columns):
            supply.append(dict(**header, indicator=d, initial=base[:,j].sum(), final=final[:,j].sum()))
        spatial_rows.append(dict(**header, **spatial(initial, table.WQI.to_numpy(), plan)))
        allocation_rows.append(dict(**header, **r['by_type']))
        curve = pd.read_csv(folder / 'convergence.csv', float_precision='round_trip')
        gain = r['best_wqi'] - r['baseline']
        threshold = r['baseline'] + .95 * (best-r['baseline']) if best > r['baseline'] else best
        n = r['counts']['evaluations']
        rows.append(dict(**header, baseline=r['baseline'], best_wqi=r['best_wqi'], bks=best,
                         rpd=100*(best-r['best_wqi'])/best if best else np.nan,
                         quantity=r['quantity'], gain=gain, target=threshold,
                         relative_gain=100*gain/r['baseline'] if r['baseline'] else None,
                         gain_per_facility=gain/r['quantity'] if r['quantity'] else None,
                         **r['counts'], **{k:r[k] for k in ('stop','search_s','cpu_s','write_s','prep_s','run_s')},
                         **target(curve, threshold, n, r['search_s'])))
        grid = sorted(set(np.geomspace(1, r['limit'], 60).astype(int)) | set(checkpoints) | {r['limit']})
        for q in grid:
            if 0 < q <= n:
                pos = np.searchsorted(curve.evaluations.values, q, side='right')-1
                if pos >= 0:
                    score = curve.best_wqi.iloc[pos]
                    curves.append(dict(**header, checkpoint=int(q), best_wqi=score,
                                       rpd=100*(best-score)/best if best else np.nan))
    frame = pd.DataFrame(rows)
    checkpoints = pd.DataFrame(curves)
    ratios = profiles(frame)
    omnibus, effects = grouped(frame)
    out.mkdir(parents=True, exist_ok=True)
    write(out / 'source.json', dict(experiment=cfg['id'], stage=stage, map_selection=MAP_SELECTION if maps else None,
          manifest=digest((root / 'manifest.json').read_bytes()), runs=len(frame)))
    manifest = read(root / 'manifest.json')
    parameters = [{'method':m, 'parameter':k, 'value':v}
                  for m, params in manifest['design']['parameters'].items() for k,v in params.items()]
    instances = [dict(instance=k, **{c:v[c] for c in ('n_cells','pairs','baseline')})
                 for k,v in manifest['instances'].items()]
    tables = dict(runs=frame, convergence=checkpoints, performance_profiles=ratios,
                  descriptive=describe(frame), spatial=spatial_rows, allocations=allocation_rows,
                  scenarios=scenarios_rows, raw_supply=supply, parameters=parameters, instances=instances)
    if not omnibus.empty:
        tables.update(omnibus=omnibus, effects=effects)
    else:
        write(out / 'inference.json', dict(reason='Insufficient complete independent area blocks'))
    for name, data in tables.items():
        pd.DataFrame(data).to_csv(out / (name + '.csv'), index=False)
    figures(frame, checkpoints, ratios, out, stage)
    if maps:
        from .maps import render
        render(root, out, frame, stage, existing)
    load_space.cache_clear()
    return frame


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', nargs='?', type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--maps', action='store_true')
    parser.add_argument('--existing', type=Path, help='Local GeoJSON by area')
    args = parser.parse_args()
    options = read(args.config) if args.config else {}
    root = args.root or Path('experiments') / options['source']
    if options and (options['scenarios'] != list('ABCD') or options['selection'] != MAP_SELECTION):
        parser.error('Expected scenarios A–D and map selection by best_wqi')
    existing = args.existing or (Path(options['existing']) if options.get('existing') else None)
    generate(root, args.out or root / 'report', args.maps or options.get('maps', False),
             existing, options.get('checkpoints', [10000,30000,50000,100000]))
