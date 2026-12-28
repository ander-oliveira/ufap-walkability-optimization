"""One budget and one incumbent for every full WQI call in a search."""
from collections import Counter
from contextlib import contextmanager
from time import perf_counter, process_time

import numpy as np

from .evaluation import build_final_indicator_matrix_nd, objective_function


class StopSearch(Exception):
    """A normal budget interruption, including inside local search or a tournament."""


class Evaluator:
    def __init__(self, space, limit, seconds=None):
        if type(limit) is not int or limit < 1:
            raise ValueError("A positive evaluation limit is required")
        if seconds is not None and (not np.isfinite(seconds) or seconds <= 0):
            raise ValueError("Invalid time limit")
        self.space, self.limit, self.seconds = space, limit, seconds
        self.counts = Counter(requested=0, invalid=0, evaluations=0, approximate=0,
                              greedy_steps=0, repeated=0, cache_queries=0)
        self.timings = Counter()
        self.seen = set()
        self.history = []
        self.best_solution = None
        self.best_objective = -np.inf
        self.iteration = 0
        self.stop = 'iterations'
        self.cpu_start = process_time()
        self.start = perf_counter()

    @property
    def evaluations(self):
        return self.counts['evaluations']

    @property
    def remaining_evaluations(self):
        return self.limit - self.evaluations

    @contextmanager
    def measure(self, label):
        start = perf_counter()
        try:
            yield
        finally:
            self.timings[label] += perf_counter() - start

    def check(self):
        if not self.remaining_evaluations:
            raise StopSearch("evaluations")
        if self.seconds is not None and perf_counter() - self.start >= self.seconds:
            raise StopSearch("time")

    def evaluate(self, x, phase):
        self.check()
        self.counts['requested'] += 1
        try:
            x = self.space.validate(x)
        except ValueError:
            self.counts['invalid'] += 1
            raise
        key = np.packbits(x.astype(bool, copy=False)).tobytes()
        self.counts['repeated'] += int(key in self.seen)
        self.seen.add(key)
        with self.measure("propagation"):
            final = build_final_indicator_matrix_nd(x, self.space.state)
        with self.measure("wqi"):
            score = objective_function(final_indicator_matrix=final)['objective_value']
        self.counts['evaluations'] += 1
        self.counts['full_' + phase] += 1
        if not np.isfinite(score):
            raise ValueError("Non-finite WQI")
        if score > self.best_objective:
            self.best_objective = score
            self.best_solution = x.copy()
            self.history.append((self.evaluations, perf_counter() - self.start, score,
                                 int(x.sum()), self.iteration, phase))
        return score

    def finish(self):
        self.wall = perf_counter() - self.start
        self.cpu = process_time() - self.cpu_start
        if self.remaining_evaluations == 0:
            self.stop = 'evaluations'
        elif self.seconds is not None and self.wall >= self.seconds:
            self.stop = 'time'
        if self.best_solution is None:
            raise ValueError("No complete evaluation within the limits")
        self.seen.clear()
