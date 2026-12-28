"""Validated run bundles. A directory becomes visible only after the round trip."""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter, sleep
from uuid import uuid4

import numpy as np
import pandas as pd
import psutil

from .core.evaluation import (allocation_items_to_candidate_matrix,
                              build_final_indicator_matrix_nd, objective_function)
from .core.solution import Space
from .core.types import ObjectiveStateND


def digest(data):
    return hashlib.sha256(data).hexdigest()


def signature(data):
    return digest(json.dumps(data, sort_keys=True, allow_nan=False).encode())


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def write(path, data):
    path = Path(path)
    tmp = path.with_name('.' + uuid4().hex)
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf8')
    os.replace(tmp, path)


def publish_run(temporary, destination):
    """Retry brief Windows file locks without re-running a completed search."""
    for delay in (.05, .1, .2, .4, .8, 1.6, None):
        try:
            temporary.rename(destination)
            return
        except PermissionError as exc:
            if (getattr(exc, 'winerror', None) not in (5, 32, 33)
                    or delay is None or destination.exists()):
                raise
            sleep(delay)


def snapshot(folder, state, cells):
    folder.mkdir(parents=True)
    header = dict(cells=cells, arrays=[], fields={})
    for name, value in vars(state).items():
        if isinstance(value, np.ndarray):
            header['arrays'].append(name)
            np.save(folder / name, value, allow_pickle=False)
        else:
            header['fields'][name] = value
    write(folder / 'state.json', header)
    return {p.name: digest(p.read_bytes()) for p in sorted(folder.iterdir())}


@lru_cache(maxsize=16)
def load_space(folder, budget):
    header = read(folder / 'state.json')
    arrays = {name: np.load(folder / (name + '.npy'), mmap_mode='r', allow_pickle=False)
              for name in header['arrays']}
    state = ObjectiveStateND(**header['fields'], **arrays)
    return Space.build(state, budget, header['cells'])


def solution_from_file(path, space):
    frame = pd.read_csv(path, dtype={'h3_id': str}, keep_default_na=False)
    if list(frame.columns) != ['h3_id', 'dimension', 'quantity'] or not frame.quantity.eq(1).all():
        raise ValueError("Invalid allocation file")
    return space.validate(allocation_items_to_candidate_matrix(frame.to_dict('records'), space.state))


def save_run(folder, task, ev, prep, started):
    space = ev.space
    t = perf_counter()
    plan = ev.best_solution
    pd.DataFrame(space.items(plan), columns=['h3_id', 'dimension', 'quantity']).to_csv(
        folder / 'allocation.csv', index=False)
    pd.DataFrame(ev.history, columns=['evaluations', 'seconds', 'best_wqi', 'quantity',
                                     'iteration', 'phase']).to_csv(folder / 'convergence.csv', index=False)
    io_time = perf_counter() - t
    t = perf_counter()
    saved = solution_from_file(folder / 'allocation.csv', space)
    final = build_final_indicator_matrix_nd(saved, space.state)
    checked = objective_function(final_indicator_matrix=final)
    if not np.array_equal(saved, plan) or checked['objective_value'] != ev.best_objective:
        raise ArithmeticError("Stored allocation and WQI disagree")
    validation = perf_counter() - t
    t = perf_counter()
    table = pd.DataFrame(final, columns=space.state.indicator_columns)
    table.insert(0, 'h3_id', space.state.h3_ids)
    table['WQI'] = checked['iqc_values']
    table.to_csv(folder / 'final_indicators.csv', index=False)
    files = {p.name: digest(p.read_bytes()) for p in folder.glob('*.csv')}
    summary = dict(**task, status='complete', best_wqi=ev.best_objective,
                   quantity=int(saved.sum()), by_type=space.counts(saved),
                   weights=checked['critic_weights'].tolist(), counts=dict(ev.counts),
                   timings=dict(ev.timings), iterations=ev.iteration, stop=ev.stop,
                   search_s=ev.wall, cpu_s=ev.cpu, prep_s=prep, validation_s=validation,
                   validation_evaluations=1, write_s=io_time + perf_counter() - t,
                   run_s=perf_counter() - started, pid=os.getpid(),
                   rss=psutil.Process().memory_info().rss, files=files)
    write(folder / 'summary.json', summary)
    write(folder / 'complete.json', signature(summary))
    return summary


def verify(folder, task, space):
    summary = read(folder / 'summary.json')
    if (read(folder / 'complete.json') != signature(summary) or summary['status'] != 'complete'
            or any(summary[k] != v for k, v in task.items())):
        raise ValueError(f"Wrong or incomplete run {folder}")
    counts = summary['counts']
    n = counts['evaluations']
    if (not 1 <= n <= task['limit'] or n + counts['invalid'] != counts['requested']
            or sum(v for k, v in counts.items() if k.startswith('full_')) != n
            or summary['validation_evaluations'] != 1):
        raise ValueError("Invalid evaluation accounting")
    for name in ['allocation.csv', 'final_indicators.csv', 'convergence.csv']:
        if digest((folder / name).read_bytes()) != summary['files'][name]:
            raise ValueError(f"Content mismatch in {name}")
    plan = solution_from_file(folder / 'allocation.csv', space)
    final = build_final_indicator_matrix_nd(plan, space.state)
    check = objective_function(final_indicator_matrix=final)
    table = pd.read_csv(folder / 'final_indicators.csv', dtype={'h3_id': str}, float_precision='round_trip')
    curve = pd.read_csv(folder / 'convergence.csv', float_precision='round_trip')
    if (summary['quantity'] != int(plan.sum()) or summary['by_type'] != space.counts(plan)
            or not np.isclose(check['objective_value'], summary['best_wqi'], atol=1e-10, rtol=0)
            or table.h3_id.tolist() != space.state.h3_ids
            or not np.allclose(table[space.state.indicator_columns], final, atol=1e-12, rtol=0)
            or not np.array_equal(table.WQI, check['iqc_values'])
            or curve.empty or curve.best_wqi.iloc[-1] != summary['best_wqi']
            or not np.isfinite(curve[['evaluations', 'seconds', 'best_wqi']]).all().all()
            or not curve.evaluations.between(1, n).all()
            or not curve.seconds.between(0, summary['search_s']).all()
            or not curve.seconds.is_monotonic_increasing
            or (curve[['evaluations', 'best_wqi']].diff().iloc[1:] <= 0).any().any()):
        raise ValueError(f"Inconsistent result {folder}")
    return summary
