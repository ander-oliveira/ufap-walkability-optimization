from typing import Dict, List, Optional
from time import perf_counter

import pandas as pd

from .core.budget import POI_DIMENSION_COLUMNS
from .core.evaluation import (
    build_objective_state_nd,
    compute_baseline_iqc_total,
    get_available_dimensions,
    validate_hex_time_matrix,
)
from .core.io import load_seeds
from .core.types import MetaheuristicContext
from .methods import METHOD_RUNNERS
from .results import export_matrix_result


METAHEURISTIC_METHODS = {
    'A': 'Iterated Local Search (ILS)',
    'B': 'Greedy Randomized Adaptive Search Procedure (GRASP)',
    'C': 'Biased Random-Key Genetic Algorithm (BRKGA)',
    'D': 'Particle Swarm Optimization (PSO)',
}

def ask_metaheuristic_method() -> str:
    """Prompt user to choose a metaheuristic method."""
    while True:
        print("\nSelect metaheuristic method:")
        for code, name in METAHEURISTIC_METHODS.items():
            print(f"{code}) {name}")
        choice = input("Enter method option [A-D]: ").strip().upper()
        if choice in METAHEURISTIC_METHODS:
            return choice
        print("Invalid option. Choose A, B, C or D.")


def walk_meta_opt(df_walkability: pd.DataFrame,
                  df_hex_time_matrix: pd.DataFrame,
                  budget: int,
                  method: str,
                  seeds: List[int],
                  walking_profile: str,
                  location: Optional[str] = None) -> Dict[str, object]:
    """
    Prepare the metaheuristic optimization scenario from:
    - df_walkability (base indicators by hexagon)
    - df_hex_time_matrix (source-target temporal impact matrix)
    """
    if df_walkability is None or df_walkability.empty:
        raise ValueError("df_walkability is empty.")
    if df_hex_time_matrix is None or df_hex_time_matrix.empty:
        raise ValueError("df_hex_time_matrix is empty.")
    if type(budget) is not int or budget < 0:
        raise ValueError("BUDGET must be a nonnegative integer.")
    if method not in METAHEURISTIC_METHODS:
        raise ValueError(f"Invalid method '{method}'.")
    if not seeds or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError("Expected explicit nonnegative integer seeds.")

    if 'h3_id' not in df_walkability.columns:
        raise ValueError("df_walkability is missing required column 'h3_id'.")

    if 'profile_key' in df_hex_time_matrix and not df_hex_time_matrix.profile_key.eq(walking_profile).all():
        raise ValueError('Mismatched travel profile')
    df_hex_time_matrix = validate_hex_time_matrix(df_hex_time_matrix)

    dimensions = get_available_dimensions(df_walkability, POI_DIMENSION_COLUMNS)
    if not dimensions:
        raise ValueError("No POI dimension columns were found in df_walkability.")

    walkability_hex_ids = set(df_walkability['h3_id'].dropna().astype(str).tolist())
    destinations = set(df_hex_time_matrix['target_h3_id'].dropna().astype(str).tolist())
    source_hex_ids = sorted(walkability_hex_ids.intersection(destinations))
    if not source_hex_ids:
        raise ValueError("No common destination hexagons between df_walkability and df_hex_time_matrix.")

    baseline_iqc_total = compute_baseline_iqc_total(df_walkability)
    objective_state_nd = build_objective_state_nd(
        df_walkability=df_walkability,
        df_hex_time_matrix=df_hex_time_matrix,
        candidate_dimensions=dimensions,
    )
    allocations = []  # Search-specific initialization happens inside each task.

    context = MetaheuristicContext(
        df_walkability=df_walkability,
        df_hex_time_matrix=df_hex_time_matrix,
        location=str(location) if location is not None else "unknown_location",
        budget=int(budget),
        method_code=method,
        method_name=METAHEURISTIC_METHODS[method],
        seeds=[int(s) for s in seeds],
        walking_profile=walking_profile,
        dimensions=dimensions,
        source_hex_ids=source_hex_ids,
        baseline_iqc_total=baseline_iqc_total,
        allocations=allocations,
        objective_state_nd=objective_state_nd,
    )

    method_runner = METHOD_RUNNERS.get(method)
    method_start = perf_counter()
    method_result = method_runner(context) if method_runner else {
        'method_code': method,
        'method_name': METAHEURISTIC_METHODS[method],
        'status': 'missing_runner',
        'message': 'No method runner is registered for this method.',
    }
    method_runtime_seconds = float(perf_counter() - method_start)
    result_artifacts = export_matrix_result(context, method_result, method_runtime_seconds)
    if result_artifacts:
        method_result['global_best_allocation_file'] = result_artifacts['global_best_allocation_file']

    print("\nMetaheuristic setup initialized.")
    print(f"Method: {METAHEURISTIC_METHODS[method]} ({method})")
    print(f"Location: {context.location}")
    print(f"Profile: {walking_profile}")
    print(f"BUDGET: {budget}")
    print(f"Seeds loaded: {len(seeds)}")
    print(f"POI dimensions: {', '.join(dimensions)}")
    print(f"Destination cells available for allocation: {len(source_hex_ids)}")
    print(f"Hex-time matrix rows: {len(df_hex_time_matrix)}")
    if baseline_iqc_total is not None:
        print(f"Baseline WQI total: {baseline_iqc_total:.4f}")
    print(f"Method module status: {method_result.get('status', 'unknown')}")

    return {
        'method_code': context.method_code,
        'method_name': context.method_name,
        'location': context.location,
        'profile_key': context.walking_profile,
        'budget': context.budget,
        'seeds': context.seeds,
        'dimensions': context.dimensions,
        'source_hex_ids': context.source_hex_ids,
        'baseline_iqc_total': context.baseline_iqc_total,
        'allocations': allocations,
        'method_result': method_result,
        'method_runtime_seconds': method_runtime_seconds,
        'result_artifacts': result_artifacts,
    }


def walk_meta_opt_multi_profile(profile_datasets: Dict[str, Dict[str, pd.DataFrame]],
                                budget: int,
                                method: str,
                                seeds: List[int],
                                location: Optional[str] = None) -> Dict[str, object]:
    """
    Backward-compatible helper to run `walk_meta_opt` for multiple walking profiles.

    Expected `profile_datasets` shape:
    {
        "average_adult": {
            "df_walkability": <pd.DataFrame>,
            "df_hex_time_matrix": <pd.DataFrame>,
        },
        ...
    }
    """
    if not profile_datasets:
        raise ValueError("profile_datasets is empty.")

    profile_results = {}
    for profile_key, profile_payload in profile_datasets.items():
        if not isinstance(profile_payload, dict):
            raise ValueError(
                f"Invalid payload for profile '{profile_key}'. Expected a dict with "
                "'df_walkability' and 'df_hex_time_matrix'."
            )

        df_walkability = profile_payload.get('df_walkability')
        df_hex_time_matrix = profile_payload.get('df_hex_time_matrix')
        profile_results[profile_key] = walk_meta_opt(
            df_walkability=df_walkability,
            df_hex_time_matrix=df_hex_time_matrix,
            budget=budget,
            method=method,
            seeds=seeds,
            walking_profile=profile_key,
            location=location,
        )

    return {
        'method_code': method,
        'method_name': METAHEURISTIC_METHODS.get(method, 'Unknown method'),
        'location': str(location) if location is not None else "unknown_location",
        'budget': int(budget),
        'seeds': [int(seed) for seed in seeds],
        'profile_results': profile_results,
    }
