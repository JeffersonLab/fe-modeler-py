from typing import Optional, Tuple, Dict, Any
import time

import numpy as np
import pandas as pd
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.algorithm import Algorithm
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.optimize import minimize
from pymoo.termination import get_termination

# from fe_modeler.model import FEProblem

# from model import FEProblem


def get_nsga2(pop_size: int = 100, n_offsprings: int = 100, sbx_prob: float = 0.9, sbx_eta: float = 15,
              pm_eta: float = 15, eliminate_duplicates: bool = True) -> Algorithm:
    """Convenience function to create an instance of an NSGA2 optimization algorithm with sensible defaults"""
    return NSGA2(
        pop_size=pop_size,
        n_offsprings=n_offsprings,
        sampling=FloatRandomSampling(),
        crossover=SBX(prob=sbx_prob, eta=sbx_eta),
        mutation=PM(eta=pm_eta),
        eliminate_duplicates=eliminate_duplicates,
        verbose=True
    )


def run_nsga2_iterations(checkpoint: NSGA2, n_iters: int) -> Tuple[np.ndarray, np.ndarray, Algorithm]:
    """Run an existing pymoo NSGA2 algorithm for another round of iterations.  Returns the updated Algorithm."""

    i = 0

    while checkpoint.has_next() and i < n_iters:
        checkpoint.next()
        i += 1
        print(f"Done iter {i}, X is {type(checkpoint.result().X)}")
        print(f"Done iter {i}, pop is {type(checkpoint.pop)}")

    return checkpoint.result().X, checkpoint.result().F, checkpoint


def run_nsga2(problem, pop_size: int = 50, n_offsprings: int = 10, sbx_prob: float = 0.9, sbx_eta: float = 15,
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


def run_greedy(problem, step_down: float, step_up: float, num_steps: int,
               checkpoint: Optional[Dict[str, Any]] = None):
    """Do a very simple greedy search.  Try turning down each cavity and keep the best.  Then turn some back up."""

    if checkpoint is None:
        x_init = problem.x_init.copy()
        x_opt = problem.x_init.copy()
        out_opt = {}
        problem._evaluate(x=x_opt, out=out_opt)
        X = np.array([x_opt])
        F = np.array([out_opt['F']])
        init_energy = problem.calculate_energy(x_opt)
        checkpoint = {'x_opt': x_opt, 'out_opt': out_opt, 'X': X, 'F': F, 'init_energy': init_energy, 'x_init': x_init}
    else:
        x_init = checkpoint['x_init']
        x_opt = checkpoint['x_opt']
        out_opt = checkpoint['out_opt']
        X = checkpoint['X']
        F = checkpoint['F']
        init_energy = checkpoint['init_energy']

    # Try walking cavities down.  At each round (of num_steps) check for the cavity that gives the best reward and turn
    # it down.
    for j in range(num_steps):
        print(f"Stepping down iteration {j}")
        best = None
        best_out = None
        best_idx = None
        for i in range(len(x_opt)):
            # Skip this cavity if it is already at its minimum value
            if x_opt[i] == problem.xl[i]:
                continue

            # Lower this cavity by step_down, as far as it's lower limit
            x = x_opt.copy()
            new = x[i] + step_down
            if new < problem.xl[i]:
                new = problem.xl[i]
            x[i] = new

            # Evaluate the solution.  Track the solution as a candidate if it is better than the last.
            # Since we start with best = None, this forces us to pick a cavity every round
            out = {}
            problem._evaluate(x, out)
            out['F'] = np.array(out['F'])
            if best is None:
                best = x
                best_out = out
                best_idx = i
            # Track F0 as this is total neutrons for the linac.  Other stuff is interesting, neutrons are king.
            elif out['F'][0] < best_out['F'][0]:
                best = x
                best_out = out
                best_idx = i

        x_opt = best
        out_opt = best_out
        X = np.append(X, x_opt.reshape(1, -1), axis=0)
        F = np.append(F, out_opt['F'].reshape(1, -1), axis=0)

        # print(f"Stepped down cavity {best_idx} ({problem.cavity_config['optimized_input_names'][best_idx]}) from {x_init[best_idx]} to {x_opt[best_idx]}")
        print(f"Cavity {best_idx} ({problem.cavity_config['optimized_input_names'][best_idx]}) {x_init[best_idx]} to {x_opt[best_idx]}")

    # Try to walk cavities up and recover lost energy
    energy_delta = problem.calculate_energy(x_opt) - init_energy
    j = 0
    while energy_delta < -0.1:
        print(f"Stepping up iteration {j}.  Energy delta = {energy_delta}")
        best = None
        best_out = None
        best_idx = None
        for i in range(len(x_opt)):
            # Skip this cavity if it is already at its maximum value
            if x_opt[i] == problem.xu[i]:
                continue

            # Raise the cavity by step_up, as far it's upper limit
            x = x_opt.copy()
            new = x[i] + step_up
            if new > problem.xu[i]:
                new = problem.xu[i]

            # Check that we haven't overshot the energy delta.  If so, only raise  the cavity enough to cover the delta.
            length = problem.all_cavities[problem.cavity_config['all_input_names'][i]].length
            if (new - x[i]) * length > np.fabs(energy_delta):
                new = np.fabs(energy_delta) / length + x[i]

            x[i] = new

            # Evaluate the solution.  Track the solution as a candidate if it is better than the last.
            # Since we start with best = None, this forces us to pick a cavity every round
            out = {}
            problem._evaluate(x, out)
            out['F'] = np.array(out['F'])
            if best is None:
                best = x
                best_out = out
                best_idx = i
            # Track F0 as this is total neutrons for the linac.  Other stuff is interesting, neutrons are king.
            elif out['F'][0] < best_out['F'][0]:
                best = x
                best_out = out
                best_idx = i

        j += 1
        x_opt = best
        out_opt = best_out
        X = np.append(X, x_opt.reshape(1, -1), axis=0)
        F = np.append(F, out_opt['F'].reshape(1, -1), axis=0)
        energy_delta = problem.calculate_energy(x_opt) - init_energy
        # print(f"Stepped up cavity {best_idx} ({problem.cavity_config['optimized_input_names'][best_idx]}) from {x_init[best_idx]} to {x_opt[best_idx]}")
        print(f"Cavity {best_idx} ({problem.cavity_config['optimized_input_names'][best_idx]}) {x_init[best_idx]} to {x_opt[best_idx]}")


    # Save the checkpoint in case we want to keep going
    checkpoint['x_opt'] = x_opt
    checkpoint['out_opt'] = out_opt
    checkpoint['X'] = X
    checkpoint['F'] = F

    save_data_to_file(r"C:\Users\adamc\Dropbox\jlab\ai-field-emission\beam-study-2023-12-20\greedy-solution-test\greedy-10steps-0_5MVm.csv",
                      problem=problem, X=X, F=F)

    return X, F, checkpoint


def save_data_to_file(filename: str, problem, X: np.ndarray, F: np.ndarray):
    # Write out solutions to a file
    out = []
    for i in range(X.shape[0]):
        x_all = problem.get_full_x(X[i, :]).reshape(1, -1)
        pred, uq = problem.model.predict(x_all)
        pred = pred.reshape(1, -1)
        uq = uq.reshape(1, -1)
        f = F[i, :].reshape(1, -1)
        temp = np.concatenate((x_all, pred, uq, f), axis=1)
        out.append(temp)

    columns = problem.model.input_names + problem.model.output_names + list(problem.obj_names)
    out = np.array(out).reshape(len(out), -1)
    print("out", out.shape)
    df = pd.DataFrame(out, columns=columns)

    df.to_csv(filename, index=False)
