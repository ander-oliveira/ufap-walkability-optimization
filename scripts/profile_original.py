"""Measure the historical BRKGA from a local Git snapshot, in a temporary directory."""
import cProfile
import json
import os
from pathlib import Path
import pstats
import subprocess
import sys
import tempfile
from time import perf_counter
import zipfile

BASE = "4fe829fbd1a2fd95ffd051830c1042d2684748f6"
ROOT = Path(__file__).resolve().parents[1]


def main():
    for name in ("OMP", "MKL", "OPENBLAS", "NUMEXPR"):
        os.environ[name + "_NUM_THREADS"] = "1"
    import psutil
    import pandas as pd
    with tempfile.TemporaryDirectory() as folder:
        archive = Path(folder) / "src.zip"
        subprocess.run(["git", "archive", "-o", str(archive), BASE, "walkability", "metaheuristics"],
                       cwd=ROOT, check=True)
        with zipfile.ZipFile(archive) as src:
            src.extractall(folder)
        sys.path.insert(0, folder)
        from metaheuristics import optimizer
        from metaheuristics.methods.brkga import run_brkga
        from functools import partial
        optimizer.METHOD_RUNNERS["C"] = partial(run_brkga, size=100, iterations=5, mode=1)
        path, = (ROOT / "data/location/av_paulista/average_adult").rglob("*_walkability_index_*.csv")
        start = perf_counter()
        data = pd.read_csv(path)
        times = pd.read_csv(str(path).replace("_walkability_index_", "_hex_time_matrix_"))
        prep = perf_counter() - start
        previous = os.getcwd()
        try:
            os.chdir(folder)
            with cProfile.Profile() as profile:
                optimizer.walk_meta_opt(data, times, 100, "C", [182, 57], "average_adult", "av_paulista")
        finally:
            os.chdir(previous)
        stats = pstats.Stats(profile)
        report = dict(commit=BASE, area="av_paulista", profile="average_adult", seeds=[182, 57],
                      size=100, generations=5, read_s=prep, profiled_s=stats.total_tt,
                      rss=psutil.Process().memory_info().rss, functions={})
        for (file, line, name), (cc, nc, tt, ct, _) in stats.stats.items():
            if name in {"decoder", "generate_initial_population", "objective_function",
                        "build_final_indicator_matrix_nd", "brkga", "export_matrix_result",
                        "build_objective_state_nd", "argsort"}:
                report["functions"][name] = dict(calls=nc, exclusive_s=tt, inclusive_s=ct)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
