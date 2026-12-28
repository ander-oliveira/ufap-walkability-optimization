"""Local UFAP experiments. Each task contains identifiers, never dataframes."""
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import version
import inspect
from itertools import product
import multiprocessing as mp
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import sys
from time import perf_counter
import traceback
from uuid import uuid4
import warnings

import numpy as np
import pandas as pd
import psutil
from threadpoolctl import threadpool_info, threadpool_limits

from .core import build_objective_state_nd, load_seeds, objective_function, POI_DIMENSION_COLUMNS
from .core.search import Evaluator, StopSearch
from .methods import brkga, grasp, ils, pso, references
from .storage import (digest, load_space, publish_run, read, save_run, signature, snapshot,
                      solution_from_file, verify, write)

ROOT = Path(__file__).resolve().parents[1]
METHODS = {'ILS': ils.search, 'GRASP': grasp.search, 'BRKGA': brkga.search, 'PSO': pso.search,
           'RANDOM': references.random_allocation, 'LINEAR': references.linear,
           'LOWEST': references.lowest}
THREADS = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
           'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')


def worker_count(workers=None):
    if workers is None:
        return max(1, (os.cpu_count() or 1) - 1)
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    return workers


@contextmanager
def one_thread():
    previous = {key: os.environ.get(key) for key in THREADS}
    try:
        os.environ.update(dict.fromkeys(THREADS, '1'))
        with threadpool_limits(limits=1):
            yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def environment(workers):
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    sources = {p.relative_to(ROOT).as_posix(): digest(p.read_bytes())
               for directory in ('metaheuristics', 'walkability')
               for p in sorted((ROOT / directory).rglob('*.py'))}
    return dict(commit=commit, code=signature(sources), sources=sources,
                timestamp=datetime.now(timezone.utc).isoformat(), platform=platform.platform(),
                python=sys.version, cpu=platform.processor(), physical=psutil.cpu_count(False),
                logical=os.cpu_count(), available=psutil.virtual_memory().available,
                memory=psutil.virtual_memory().total, workers=workers, threads=1,
                dependencies={pkg: version(pkg) for pkg in
                              'numpy pandas scipy matplotlib psutil threadpoolctl networkx osmnx h3 rasterio shapely geopandas'.split()})


def token(value):
    if not isinstance(value, str) or not re.fullmatch('[a-zA-Z0-9_-]+', value):
        raise ValueError(f'Invalid identifier {value!r}')
    return value


def inputs(area, profile, data_root='data/location'):
    base = Path(data_root) / token(area) / token(profile) / 'resolution_9/2000/csv/walkability_index'
    path, = base.glob(f'*_walkability_index_{profile}_res_9_dist2000.csv')
    times = path.with_name(path.name.replace('_walkability_index_', '_hex_time_matrix_'))
    df = pd.read_csv(path, dtype={'h3_id': str})
    travel = pd.read_csv(times, dtype={'source_h3_id': str, 'target_h3_id': str})
    if not travel.profile_key.eq(profile).all():
        raise ValueError("Mismatched profile")
    state = build_objective_state_nd(df, travel, POI_DIMENSION_COLUMNS)
    baseline = objective_function(final_indicator_matrix=state.baseline_matrix)
    if not np.allclose(df.IQC, baseline['iqc_values'], atol=1e-12, rtol=0):
        raise ValueError("Stored baseline does not match the WQI")
    return state, None, {p.name: digest(p.read_bytes()) for p in (path, times)}


def parameter_set(method, overrides):
    func = METHODS[method]
    params = inspect.signature(func).bind(None, None, **overrides)
    params.apply_defaults()
    return dict(list(params.arguments.items())[2:])


def seed_material(area, profile, method, seed):
    key = signature([area, profile, method, seed])
    return [int(key[i:i+8], 16) for i in range(0, 32, 8)]


def prepare(root, cfg, env, supplied=None):
    if not cfg['methods'] or not cfg['instances'] or not cfg['seeds']:
        raise ValueError("Empty design")
    for items in (cfg['methods'], cfg['seeds'], cfg['budgets'], cfg['instances']):
        if not items or len({str(i).casefold() for i in items}) != len(items):
            raise ValueError("Empty or duplicate design entries")
    if any(type(i) is not int or i < 0 for i in cfg['seeds'] + cfg['budgets']):
        raise ValueError("Invalid seeds or budgets")
    if set(cfg.get('parameters', {})) - set(cfg['methods']):
        raise ValueError("Unknown method parameters")
    params = {m: parameter_set(m, cfg.get('parameters', {}).get(m, {})) for m in cfg['methods']}
    identity = dict(configuration=cfg, code=env['code'], commit=env['commit'],
                    dependencies=env['dependencies'], python=env['python'], parameters=params)
    manifest_file = root / 'manifest.json'
    old = read(manifest_file) if manifest_file.exists() else None
    if not old and (root / 'runs').exists():
        raise ValueError('Missing manifest for existing runs')
    if not old and (root / 'inputs').exists():
        (root / 'inputs').rename(root / ('interrupted-inputs-' + uuid4().hex))
    if old and old['design'] != identity:
        raise ValueError("Incompatible experiment. Use a new identifier.")
    instances = {}
    runs = []
    for area, profile in cfg['instances']:
        key = f'{token(area)}/{token(profile)}'
        state, cells, files = supplied if supplied else inputs(area, profile, cfg.get('data_root', 'data/location'))
        folder = root / 'inputs' / key
        if old:
            known = old['instances'][key]
            if known['files'] != files:
                raise ValueError("Input hash changed")
            hashes = known['arrays']
            for name, sha in hashes.items():
                if digest((folder / name).read_bytes()) != sha:
                    raise ValueError("Snapshot corrupted")
        else:
            hashes = snapshot(folder, state, cells)
        baseline = objective_function(final_indicator_matrix=state.baseline_matrix)['objective_value']
        instances[key] = dict(files=files, arrays=hashes, baseline=baseline,
                              n_cells=len(state.h3_ids), pairs=len(state.alpha_values))
        for b, method in product(cfg['budgets'], cfg['methods']):
            deterministic = method in ('LINEAR', 'LOWEST')
            for seed in ([None] if deterministic else cfg['seeds']):
                run_id = f'{key}/B{b}/{method}/{seed if seed is not None else "deterministic"}'
                runs.append(dict(run_id=run_id, experiment=cfg['id'], area=area, profile=profile,
                    budget=b, method=method, seed=seed, parameters=params[method],
                    limit=cfg['limit'], seconds=cfg.get('seconds'), baseline=baseline,
                    commit=env['commit'], code=env['code'], data=signature(instances[key]),
                    protocol=signature(identity), rng=seed_material(area, profile, method, seed)))
    manifest = dict(design=identity, instances=instances, runs=runs)
    if old and old != manifest:
        raise ValueError("Manifest mismatch")
    if not old:
        write(root / 'configuration.json', cfg)
        write(root / 'environment.json', env)
        write(manifest_file, manifest)
    return runs


def execute(job):
    root, task = job
    started = perf_counter()
    destination = root / 'runs' / task['run_id']
    temporary = destination.with_name('.partial-' + uuid4().hex)
    temporary.mkdir(parents=True)
    try:
        space = load_space(root / 'inputs' / task['area'] / task['profile'], task['budget'])
        rng = np.random.default_rng(np.random.SeedSequence(task['rng']))
        with threadpool_limits(limits=1):
            active = [lib['num_threads'] for lib in threadpool_info()]
            if any(n > 1 for n in active):
                raise RuntimeError("Nested numerical threads")
            ev = Evaluator(space, task['limit'], task['seconds'])
            try:
                METHODS[task['method']](ev, rng, **task['parameters'])
            except StopSearch as exc:
                ev.stop = str(exc)
            ev.finish()
            summary = save_run(temporary, task, ev, ev.start - started, started)
        publish_run(temporary, destination)
        return dict(id=task['run_id'], rss=summary['rss'], pid=os.getpid(),
                    cpu=ev.cpu, threads=active)
    except Exception as exc:
        status = 'inconsistent' if isinstance(exc, ArithmeticError) else 'failed'
        write(temporary / 'error.json', dict(task=task, status=status, error=traceback.format_exc()))
        return dict(id=task['run_id'], error=str(exc), status=status)


def worker_init():
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def measure_memory(report):
    process = psutil.Process()
    rss = 0
    for p in [process, *process.children(recursive=True)]:
        try:
            rss += p.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    report['peak_sampled_rss'] = max(rss, report['peak_sampled_rss'])
    free = psutil.virtual_memory().available
    report['minimum_available'] = min(report['minimum_available'], free)
    if free < report['reserve'] and 'Low available memory' not in report['warnings']:
        warnings.warn("Low available memory")
        report['warnings'].append('Low available memory')


def dispatch(jobs, workers, report):
    if not jobs:
        return
    if workers == 1:
        for job in jobs:
            report['jobs'].append(execute(job))
            measure_memory(report)
        return
    if mp.parent_process() is not None:
        raise RuntimeError("Nested process pool")
    # One outstanding unit per queue item. Spawn makes the Windows path explicit on Linux.
    with mp.get_context('spawn').Pool(workers, initializer=worker_init) as pool:
        pending = pool.imap_unordered(execute, jobs, chunksize=1)
        while len(report['jobs']) < len(jobs):
            try:
                report['jobs'].append(pending.next(timeout=.5))
            except mp.TimeoutError:
                pass
            measure_memory(report)


def run(cfg, workers=None, base='experiments', supplied=None):
    cfg = dict(cfg)
    if 'seeds' not in cfg:
        cfg['seeds'] = load_seeds(cfg.pop('seed_file', 'seeds.txt'))
    workers = worker_count(workers)
    root = Path(base).resolve() / token(cfg['id'])
    root.mkdir(parents=True, exist_ok=True)
    # OS advisory lock is released even if the driver is killed.
    with (root / '.lock').open('a+b') as lock, one_thread():
        if os.name == 'nt':
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        started = perf_counter()
        env = environment(workers)
        tasks = prepare(root, cfg, env, supplied)
        jobs = []
        for task in tasks:
            folder = root / 'runs' / task['run_id']
            if folder.exists():
                space = load_space(root / 'inputs' / task['area'] / task['profile'], task['budget'])
                try:
                    verify(folder, task, space)
                    continue
                except (OSError, ValueError, KeyError, TypeError, IndexError):
                    quarantine = root / 'quarantine' / uuid4().hex
                    quarantine.parent.mkdir(exist_ok=True)
                    folder.rename(quarantine)
            jobs.append((root, task))
        report = dict(workers=workers, environment=env, expected=len(tasks), skipped=len(tasks)-len(jobs),
                      jobs=[], warnings=[], peak_sampled_rss=0, minimum_available=env['available'],
                      reserve=int(.1 * env['memory']), preparation_s=perf_counter()-started)
        estimate = workers * (psutil.Process().memory_info().rss + cfg['limit'] * 256)
        report['estimated_worker_bytes_total'] = estimate
        if estimate > env['available'] - report['reserve']:
            warnings.warn("Estimated memory exceeds available resources. Configure fewer workers.")
            report['warnings'].append("Estimated memory exceeds available resources")
        log = root / ('session-' + uuid4().hex + '.json')
        report['status'] = 'interrupted'
        try:
            dispatch(jobs, workers, report)
            if any('error' in r for r in report['jobs']):
                report['status'] = 'failed'
                raise RuntimeError([r for r in report['jobs'] if 'error' in r][:3])
            report['status'] = 'complete'
        finally:
            report['total_s'] = perf_counter() - started
            report['search_cpu_s'] = sum(r.get('cpu', 0) for r in report['jobs'])
            report['cpu_fraction'] = report['search_cpu_s'] / report['total_s'] / (os.cpu_count() or 1)
            write(log, report)
            load_space.cache_clear()
        return report


def run_context(context, method, parameters, mode=1):
    """Interactive compatibility adapter. Explicit mode 0 requires one seed."""
    if mode not in (0, 1) or (mode == 0 and len(context.seeds) != 1):
        raise ValueError("For a single run pass exactly one seed")
    workers = os.getenv('UFAP_WORKERS')
    limit = int(os.getenv('UFAP_LIMIT', os.getenv(method + '_MAX_EVALUATIONS', '30000')))
    if method in ('ILS', 'GRASP'):
        for key, suffix in dict(iterations='MAX_ITERATIONS', max_no_improve='MAX_NO_IMPROVE',
                               sample='LS_NEIGHBOR_SAMPLE', steps='LS_MAX_STEPS').items():
            value = os.getenv(method + '_' + suffix)
            if value is not None:
                parameters.setdefault(key, int(value))
    area, profile = context.location, context.walking_profile
    cfg = dict(id='interactive-' + uuid4().hex[:12], instances=[[area, profile]], methods=[method],
               budgets=[context.budget], seeds=context.seeds, limit=limit, parameters={method: parameters})
    files = {k: digest(df.to_csv(index=False).encode()) for k, df in
             [('base', context.df_walkability), ('travel', context.df_hex_time_matrix)]}
    report = run(cfg, int(workers) if workers else None, supplied=(context.objective_state_nd,
                 context.source_hex_ids, files))
    root = Path('experiments').resolve() / cfg['id']
    results = [read(root / 'runs' / job['run_id'] / 'summary.json') for job in read(root / 'manifest.json')['runs']]
    best = max(results, key=lambda item: item['best_wqi'])
    file = root / 'runs' / best['run_id'] / 'allocation.csv'
    from .core.solution import Space
    space = Space.build(context.objective_state_nd, context.budget, context.source_hex_ids)
    return dict(status='ok', method_code=context.method_code, method_name=context.method_name,
                n_runs=len(results), seed_parallel_workers=report['workers'], per_seed_results=results,
                global_best_seed=best['seed'], global_best_objective_value=best['best_wqi'],
                objective_value=best['best_wqi'], proposed_matrix=solution_from_file(file, space),
                global_best_allocation_file=str(file), output_dir=str(root), total_time=report['total_s'],
                message='Validated UFAP runs')


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--workers', type=int)
    parser.add_argument('--id')
    parser.add_argument('--instance', nargs=2, metavar=('AREA', 'PROFILE'))
    parser.add_argument('--method', choices=METHODS)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--approved', action='store_true', help='Only after approval of a definitive protocol')
    args = parser.parse_args()
    cfg = read(args.config)
    if cfg.get('stage') != 'pilot' and not args.approved:
        parser.error('Protocol approval required for non-pilot runs')
    if args.instance or args.method or args.seed is not None:
        if not args.id:
            parser.error('Specify a distinct --id for a subset')
        if args.instance:
            cfg['instances'] = [args.instance]
        if args.method:
            cfg['methods'] = [args.method]
            cfg['parameters'] = {args.method: cfg.get('parameters', {}).get(args.method, {})}
        if args.seed is not None:
            cfg.pop('seed_file', None)
            cfg['seeds'] = [args.seed]
    if args.id:
        cfg['id'] = args.id
    result = run(cfg, args.workers)
    print({k: v for k, v in result.items() if k not in ('jobs', 'environment')})


if __name__ == '__main__':
    main()
