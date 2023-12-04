from typing import Optional

from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.optimize import minimize
from pymoo.termination import get_termination

import time


def run_nsga2(problem, pop_size: int = 100, n_offsprings: int = 100, sbx_prob: float = 0.9, sbx_eta: float = 15,
              pm_eta: float = 15, eliminate_duplicates: bool = True, n_gen: int = 400, seed: Optional[int] = None,
              save_history: bool = False, verbose: bool = False):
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

