from typing import Optional, Tuple
import time

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.algorithm import Algorithm
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.optimize import minimize
from pymoo.termination import get_termination


def get_nsga2(pop_size: int = 100, n_offsprings: int = 100, sbx_prob: float = 0.9, sbx_eta: float = 15,
              pm_eta: float = 15, eliminate_duplicates: bool = True) -> Algorithm:
    """Convenience function to create an instance of an NSGA2 optimization algorithm with sensible defaults"""
    return NSGA2(
        pop_size=pop_size,
        n_offsprings=n_offsprings,
        sampling=FloatRandomSampling(),
        crossover=SBX(prob=sbx_prob, eta=sbx_eta),
        mutation=PM(eta=pm_eta),
        eliminate_duplicates=eliminate_duplicates
    )


def run_nsga2_iterations(checkpoint: NSGA2, n_iters: int) -> Tuple[np.ndarray, np.ndarray, Algorithm]:
    """Run an existing pymoo NSGA2 algorithm for another round of iterations.  Returns the updated Algorithm."""

    i = 0
    while checkpoint.has_next() and i < n_iters:
        checkpoint.next()
        i += 1

    return checkpoint.result().X, checkpoint.result().F, checkpoint


def run_nsga2(problem, pop_size: int = 100, n_offsprings: int = 100, sbx_prob: float = 0.9, sbx_eta: float = 15,
              pm_eta: float = 15, eliminate_duplicates: bool = True, n_gen: int = 50, seed: Optional[int] = None,
              save_history: bool = False, verbose: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Run the NSGA2 optimizer against the defined optimization problem."""

    algorithm = NSGA2(
        pop_size=pop_size,
        n_offsprings=n_offsprings,
        sampling=FloatRandomSampling(),
        crossover=SBX(prob=sbx_prob, eta=sbx_eta),
        mutation=PM(eta=pm_eta),
        eliminate_duplicates=eliminate_duplicates
    )
    termination = get_termination("n_gen", n_gen)

    start = time.time()

    if seed is None:
        res = minimize(problem, algorithm, termination, save_history=save_history, verbose=verbose)
    else:
        res = minimize(problem, algorithm, termination, save_history=save_history, verbose=verbose, seed=seed)

    if verbose:
        print(f"GA Run Time: {(time.time() - start)}")
    X = res.X
    F = res.F

    return X, F

