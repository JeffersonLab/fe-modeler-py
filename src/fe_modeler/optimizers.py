from typing import Optional, Tuple, Dict, Any
import time

import numpy as np
import pandas as pd
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.algorithm import Algorithm
from pymoo.core.repair import Repair
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.optimize import minimize
from pymoo.termination import get_termination
from pymoo.core.problem import ElementwiseProblem


class ScaledRepair(Repair):
    """Fix a solution by scaling all unlocked inputs up or down to meet the energy constraint.

    The Repair class can be used by pymoo's GA algorithms to make generated solutions meet constraints.  Alternatively,
    this class can also be used to directly repair an initial population outside of the GA algorithm.  I found in
    external studies that using this repair function throughout the optimization process made everything go much
    slower.
    """

    @staticmethod
    def scale_up(x: np.ndarray, xu: np.ndarray, energy: float, energy_target: float, energy_max: float) -> np.ndarray:
        """Increase the gradients by a fraction of their headroom to meet the target energy.

        Note: If a cavity gradient is above its upper limit, then that cavity will be scaled down towards the limit.

        Args:
            x: The current gradients
            xu: The upper limit on cavity gradients
            energy: The current linac energy
            energy_target: The energy level to which we will scale up to meet
            energy_max: The maximum energy the linac can support

        Returns: The scaled up gradients
        """
        headroom_frac_needed = (energy_target - energy) / (energy_max - energy)
        if headroom_frac_needed > 1:
            print(f"WARNING: Can't turn cavities up far enough to repair solution. ({energy_target} > {energy_max})")
            headroom_frac_needed = 1
        return x + (xu - x) * headroom_frac_needed

    @staticmethod
    def scale_down(x: np.ndarray, xl: np.ndarray, energy: float, energy_target: float, energy_min: float) -> np.ndarray:
        """Decrease the gradients by a fraction of their "headroom" to meet the target energy.

        Note: If a cavity gradient is below its lower limit, then that cavity will be scaled up towards the limit.

        Args:
            x: The current gradients
            xl: The lower limit on cavity gradients
            energy: The current linac energy
            energy_target: The energy level to which we will scale up to meet
            energy_min: The minimum energy the linac can support

        Returns: The scaled up gradients
        """
        headroom_frac_needed = (energy - energy_target) / (energy - energy_min)
        if headroom_frac_needed > 1:
            print(f"WARNING: Can't turn cavities down far enough to repair solution. ({energy_target} < {energy_min})")
        return x - (x - xl) * headroom_frac_needed

    def _do(self, problem: ElementwiseProblem, X, energy_lb: float = 0.5, energy_ub: float = 0.5, **kwargs):
        for i in range(len(X)):

            # Fix variable bound violations
            too_low = np.argwhere(X[i, :] < problem.xl).flatten()
            X[i, too_low] = problem.xl[too_low]
            too_high = np.argwhere(X[i, :] > problem.xu).flatten()
            X[i, too_high] = problem.xu[too_high]

            # Calculate the energy of the entire linac, and also the energy that the unlocked cavities make
            # We can only adjust part of the linac and need to account for that in the scaling.
            energy_total = problem.calculate_energy(X[i, :], all_x=False)
            if (energy_total >= problem.energy_init - energy_lb) and (energy_total <= problem.energy_init + energy_ub):
                continue

            energy_unlocked = problem.calculate_energy(X[i, :], all_x=False, skip_locked=True)
            # How much energy must the unlocked cavities produce
            energy_target = problem.energy_init - (energy_total - energy_unlocked)

            if energy_total < problem.energy_init - energy_lb:
                energy_max = problem.calculate_energy(problem.xu, all_x=False, skip_locked=True)
                X[i, :] = ScaledRepair.scale_up(x=X[i, :], xu=problem.xu, energy=energy_unlocked,
                                                energy_target=energy_target, energy_max=energy_max)
            if energy_total > problem.energy_init + energy_ub:
                energy_min = problem.calculate_energy(problem.xl, all_x=False, skip_locked=True)
                X[i, :] = ScaledRepair.scale_down(x=X[i, :], xl=problem.xl, energy=energy_unlocked,
                                                  energy_target=energy_target, energy_min=energy_min)

        return X

    def scale(self, problem: ElementwiseProblem, X, energy_lb: float = 0.5, energy_ub: float = 0.5, **kwargs):
        """A public wrapper on the protected _do method."""
        return self._do(problem=problem, X=X, energy_lb=energy_lb, energy_ub=energy_ub, **kwargs)


def get_nsga2(pop_size: int = 1000, n_offsprings: int = 1000, sbx_prob: float = 0.9, sbx_eta: float = 15,
              pm_eta: float = 15, eliminate_duplicates: bool = True, sampling=FloatRandomSampling(), **kwargs) -> Algorithm:
    """Convenience function to create an instance of an NSGA2 optimization algorithm with sensible defaults"""
    return NSGA2(
        pop_size=pop_size,
        n_offsprings=n_offsprings,
        sampling=sampling,
        crossover=SBX(prob=sbx_prob, eta=sbx_eta),
        mutation=PM(eta=pm_eta),
        eliminate_duplicates=eliminate_duplicates,
        verbose=True,
        **kwargs
    )


def run_nsga2_iterations(checkpoint: Optional[Algorithm], n_iters: int, fe_problem: ElementwiseProblem)\
        -> Tuple[np.ndarray, np.ndarray, Algorithm]:
    """Run an existing pymoo NSGA2 algorithm for another round of iterations.  Returns the updated Algorithm."""

    if checkpoint is None:
        checkpoint = get_nsga2()
        checkpoint.setup(fe_problem)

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


def run_greedy(problem, step_down: float, step_up: float, num_steps: int,
               checkpoint: Optional[Dict[str, Any]] = None):
    """Do a very simple greedy search.  Try turning down each cavity and keep the best.  Then turn some back up."""

    if checkpoint is None:
        x_init = problem.x_init.copy()
        x_opt = problem.x_init.copy()
        out_opt = problem.evaluate_solution(x=x_opt)
        X = np.array([x_opt])
        F = np.array([out_opt['F']])
        init_energy = problem.calculate_energy(x_opt)
        checkpoint = {'x_opt': x_opt, 'out_opt': out_opt, 'X': X, 'F': F, 'init_energy': init_energy, 'x_init': x_init}
        n_iter = 0
    else:
        x_opt = checkpoint['x_opt']
        out_opt = checkpoint['out_opt']
        X = checkpoint['X']
        F = checkpoint['F']
        init_energy = checkpoint['init_energy']
        n_iter = checkpoint['n_iter']

    # Try walking cavities down.  At each round (of num_steps) check for the cavity that gives the best reward and turn
    # it down.
    for j in range(num_steps):
        n_iter += 1
        best = None
        best_out = None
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
            out = problem.evaluate_solution(x)
            out['F'] = np.array(out['F'])
            if best is None:
                best = x
                best_out = out
            # Track F0 as this is total neutrons for the linac.  Other stuff is interesting, neutrons are king.
            elif out['F'][0] < best_out['F'][0]:
                best = x
                best_out = out

        # At some point we will have turned everything down as far as it can go.  No point in continuing.
        if best is not None:
            x_opt = best
            out_opt = best_out
            X = np.append(X, x_opt.reshape(1, -1), axis=0)
            F = np.append(F, out_opt['F'].reshape(1, -1), axis=0)
        else:
            break

    # Try to walk cavities up and recover lost energy
    energy_delta = problem.calculate_energy(x_opt) - init_energy
    j = 0
    while energy_delta < -0.05:
        best = None
        best_out = None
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
            out = problem.evaluate_solution(x)
            out['F'] = np.array(out['F'])
            if best is None:
                best = x
                best_out = out
            # Track F0 as this is total neutrons for the linac.  Other stuff is interesting, neutrons are king.
            elif out['F'][0] < best_out['F'][0]:
                best = x
                best_out = out

        j += 1
        x_opt = best
        out_opt = best_out
        X = np.append(X, x_opt.reshape(1, -1), axis=0)
        F = np.append(F, out_opt['F'].reshape(1, -1), axis=0)
        energy_delta = problem.calculate_energy(x_opt) - init_energy

    # Save the checkpoint in case we want to keep going
    checkpoint['x_opt'] = x_opt
    checkpoint['out_opt'] = out_opt
    checkpoint['X'] = X
    checkpoint['F'] = F
    checkpoint['n_iter'] = n_iter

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
    df = pd.DataFrame(out, columns=columns)

    df.to_csv(filename, index=False)
