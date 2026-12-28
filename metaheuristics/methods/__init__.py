from .brkga import run_brkga
from .grasp import run_grasp
from .ils import run_ils
from .pso import run_pso

METHOD_RUNNERS = {
    'A': run_ils,
    'B': run_grasp,
    'C': run_brkga,
    'D': run_pso,
}

__all__ = [
    'METHOD_RUNNERS',
    'run_brkga',
    'run_grasp',
    'run_ils',
    'run_pso',
]

